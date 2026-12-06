from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from config import ModelConfig, ModelDims
from contracts import CopulaDSFParams, FlowParams, ScaleStats, WindowBatch
from experiments.ric_clover.network import RICClover, RICConfig, _flow_var
from experiments.ric_dsf import VARIANTS, build_combined_model, run_combined
from model.decoders import DECODERS, TwoStageTransformerDecoder
from model.distribution import sample_coherent
from model.encoders import DilatedConvEncoder
from model.mixers import MIXERS, MLPGNNResidualMixer
from model.normalization import denormalize_params
from training.losses import crps

B, L, H = 2, 10, 3


@pytest.mark.parametrize(
    ("head", "expected_cls", "mode"),
    [
        ("normalizing_flow", FlowParams, "ric"),
        ("normalizing_flow", FlowParams, "hybrid"),
        ("copula_dsf", CopulaDSFParams, "ric"),
        ("copula_dsf", CopulaDSFParams, "hybrid"),
    ],
)
def test_ric_dsf_cnn_forward_coherence_and_gradients(
    S: np.ndarray, head: str, expected_cls: type, mode: str
) -> None:
    nb = S.shape[1]
    cfg = ModelConfig(
        encoder="dilated_conv",
        temp_conv_channels=6,
        dilations=(1, 2, 4),
        n_factors=3,
        head=head,
    )
    ric = RICConfig(
        source="diff",
        target="tree",
        shrink="analytic",
        mode=mode,
        attenuate=True,
        attenuate_init=0.8,
        attenuate_scale=0.0,
        match_flow_var=True,
    )
    model = RICClover(cfg, ModelDims(h=H, input_size=L), S, ric)
    assert isinstance(model.encoder, DilatedConvEncoder)

    scale = ScaleStats(
        loc=torch.rand(B, 1, nb) * 10.0,
        scale=torch.rand(B, 1, nb) * 5.0 + 1.0,
    )
    batch = WindowBatch(insample_y=torch.randn(B, L, nb), scale=scale)
    params = model(batch)
    assert type(params) is expected_cls

    denorm = denormalize_params(params, scale)
    draws = sample_coherent(denorm, model.S, num_samples=16)
    n_agg = model.n_agg
    implied = torch.einsum("ab,uhbn->uhan", model.S[:n_agg], torch.relu(draws.bottom))
    torch.testing.assert_close(draws.hierarchy[:, :, :n_agg, :], implied)

    target = torch.rand(B, H, model.n_hierarchy)
    loss = crps(target, draws.hierarchy)
    loss.backward()
    assert model.head.proj.net[-1].weight.grad is not None
    if mode == "hybrid":
        assert model.hybrid_gate.grad is not None


def test_ric_flow_variance_matching_preserves_marginal_variance(S: np.ndarray) -> None:
    nb = S.shape[1]
    cfg = ModelConfig(
        encoder="dilated_conv",
        temp_conv_channels=6,
        dilations=(1, 2, 4),
        n_factors=3,
        head="normalizing_flow",
    )
    ric = RICConfig(source="diff", target="tree", shrink="analytic", match_flow_var=True)
    model = RICClover(cfg, ModelDims(h=H, input_size=L), S, ric)
    batch = WindowBatch(insample_y=torch.randn(B, L, nb))
    with torch.no_grad():
        raw_params = (
            super(RICClover, model)._structure(
                model.head(model.decoder(torch.randn(B, nb, model.decoder.in_dim))),
                batch,
            )
            if False
            else None
        )
        del raw_params
        # Run CLOVER forward to get raw head params, then compare marginal variance
        # before and after RIC restructuring.
        y_hier = torch.einsum("ij,bjl->bil", model.S, batch.insample_y.permute(0, 2, 1))
        h_hist = model.mixer(model.encoder(y_hier))
        base_params = model.head(model.decoder(h_hist, None))
        ric_params = model._structure(base_params, batch)

    var_t = _flow_var(base_params.flow_w, base_params.flow_a, base_params.flow_b)
    var_before = base_params.sigma.pow(2) * var_t + base_params.F.pow(2).sum(-1)
    var_after = ric_params.sigma.pow(2) * var_t + ric_params.F.pow(2).sum(-1)
    torch.testing.assert_close(var_after, var_before, atol=1e-4, rtol=1e-4)


def test_ric_dsf_smoke_run_end_to_end() -> None:
    for name in (
        "dsf",
        "ric_dsf",
        "ric_hybrid_dsf",
        "ric_dsf_snap",
        "ric_hybrid_dsf_snap",
        "ric_hybrid_dsf_tf",
    ):
        assert name in VARIANTS
        assert "model.encoder=transformer" not in VARIANTS[name].overrides
    assert MIXERS.get("mlp_gnn_residual") is MLPGNNResidualMixer
    assert DECODERS.get("two_stage_transformer") is TwoStageTransformerDecoder
    res = run_combined(
        dataset="tourism_small",
        variant="ric_hybrid_dsf_snap",
        seed=0,
        extra_overrides=[
            "train.max_steps=8",
            "train.snapshot_count=2",
            "train.val_check_steps=4",
            "train.val_mc_samples=10",
            "eval.num_samples=20",
        ],
        verbose=False,
    )
    assert math.isfinite(res.scrps["Overall"])
    assert "snapshots_kept" in res.extras
    assert build_combined_model is not None


def test_horizon_transformer_and_mlp_gnn_mixer_preserve_gradients(
    S: np.ndarray,
) -> None:
    nb = S.shape[1]
    cfg = ModelConfig(
        encoder="dilated_conv",
        mixer="mlp_gnn_residual",
        decoder="two_stage_transformer",
        head="normalizing_flow",
        n_factors=3,
    )
    ric = RICConfig(
        source="diff",
        target="tree",
        shrink="analytic",
        mode="hybrid",
        attenuate=True,
        attenuate_init=0.8,
        attenuate_scale=5.0,
        match_flow_var=True,
        horizon_hybrid_gate=True,
    )
    model = RICClover(cfg, ModelDims(h=H, input_size=L), S, ric)
    assert isinstance(model.mixer, MLPGNNResidualMixer)
    assert isinstance(model.decoder, TwoStageTransformerDecoder)
    assert model.hybrid_gate.shape == (H,)
    scale = ScaleStats(torch.zeros(B, 1, nb), torch.ones(B, 1, nb))
    batch = WindowBatch(insample_y=torch.randn(B, L, nb), scale=scale)
    params = model(batch)
    draws = sample_coherent(denormalize_params(params, scale), model.S, num_samples=8)
    loss = crps(torch.rand(B, H, model.n_hierarchy), draws.hierarchy)
    loss.backward()
    assert model.decoder.gate.grad is not None
    assert model.mixer.gnn_alpha.grad is not None
    assert model.hybrid_gate.grad is not None
    assert model.attenuate_raw.grad is not None
