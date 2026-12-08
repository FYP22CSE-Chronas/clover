from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from config import ModelConfig, ModelDims
from contracts import FlowParams, ScaleStats, WindowBatch
from experiments.ec_clover.config import ECConfig
from experiments.ec_clover.factor_refiner import CrossSeriesFactorRefiner
from experiments.ec_clover.pi_branch import PiErrorCorrectionBranch
from experiments.pi_hsvp_dsf import PiHSVPDSFClover
from experiments.pi_hsvp_dsf.run import resolve_run_config, run
from model.distribution import sample_coherent
from model.normalization import denormalize_params
from training.losses import crps, energy_score

B, L, H, N_BOTTOM = 2, 12, 4, 4


def _S() -> np.ndarray:
    top = np.ones((1, N_BOTTOM), dtype=np.float32)
    pairs = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.float32)
    return np.vstack([top, pairs, np.eye(N_BOTTOM, dtype=np.float32)])


def _model_config() -> ModelConfig:
    return ModelConfig(
        temp_conv_channels=8,
        dilations=(1, 2),
        cross_series_hidden=16,
        static_encoder_dim=4,
        future_encoder_dim=4,
        horizon_specific_dim=4,
        horizon_agnostic_dim=4,
        n_factors=3,
        n_flow_components=6,
    )


def _batch() -> WindowBatch:
    return WindowBatch(
        insample_y=torch.randn(B, L, N_BOTTOM),
        scale=ScaleStats(
            loc=torch.zeros(B, 1, N_BOTTOM),
            scale=torch.ones(B, 1, N_BOTTOM) * 2.0,
        ),
    )


def test_default_construction_uses_pi_hsvp_and_normalizing_flow() -> None:
    dims = ModelDims(h=H, input_size=L)
    model = PiHSVPDSFClover(_model_config(), dims, _S())
    assert model.config.head == "normalizing_flow"
    assert isinstance(model.ec_branch, PiErrorCorrectionBranch)
    assert isinstance(model.factor_refiner, CrossSeriesFactorRefiner)
    assert model.ec_config.state_norm == "train_ref"
    assert model.ec_config.fusion == "gated_residual"
    assert model.ec_config.factor_refine is True


def test_forward_returns_valid_flow_params() -> None:
    dims = ModelDims(h=H, input_size=L)
    model = PiHSVPDSFClover(_model_config(), dims, _S())
    params = model(_batch())
    assert isinstance(params, FlowParams)
    assert params.mu.shape == (B, H, N_BOTTOM)
    assert params.sigma.shape == (B, H, N_BOTTOM)
    assert params.F.shape == (B, H, N_BOTTOM, 3)
    assert params.flow_w.shape == (B, H, N_BOTTOM, 6)
    assert params.flow_a.shape == (B, H, N_BOTTOM, 6)
    assert params.flow_b.shape == (B, H, N_BOTTOM, 6)
    assert (params.sigma > 0).all()
    assert (params.flow_a > 0).all()
    torch.testing.assert_close(params.flow_w.sum(dim=-1), torch.ones(B, H, N_BOTTOM))


def test_hs_vp_rotates_loadings_and_preserves_norm_and_flow_params() -> None:
    """With non-zero alphas, F rotates cross-series while ||F|| and flow_w/a/b stay exact."""
    dims = ModelDims(h=H, input_size=L)
    batch = _batch()

    torch.manual_seed(7)
    unrefined = PiHSVPDSFClover(
        _model_config(),
        dims,
        _S(),
        ec_config=replace(ECConfig.pi_hs_vp(), factor_refine=False),
    )
    torch.manual_seed(7)
    refined = PiHSVPDSFClover(_model_config(), dims, _S())

    with torch.no_grad():
        refined.factor_refiner.alphas.fill_(0.35)

    p_base = unrefined(batch)
    p_mix = refined(batch)

    assert not torch.allclose(p_base.F, p_mix.F)
    torch.testing.assert_close(
        p_base.F.norm(dim=-1), p_mix.F.norm(dim=-1), atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(p_base.mu, p_mix.mu)
    torch.testing.assert_close(p_base.sigma, p_mix.sigma)
    torch.testing.assert_close(p_base.flow_w, p_mix.flow_w)
    torch.testing.assert_close(p_base.flow_a, p_mix.flow_a)
    torch.testing.assert_close(p_base.flow_b, p_mix.flow_b)


@pytest.mark.parametrize("objective", ["crps", "energy"])
def test_gradients_reach_every_parameter_and_samples_are_coherent(objective: str) -> None:
    dims = ModelDims(h=H, input_size=L)
    model = PiHSVPDSFClover(_model_config(), dims, _S())
    batch = _batch()
    params = denormalize_params(model(batch), batch.scale)
    out = sample_coherent(params, model.S, num_samples=16)

    expected_hier = torch.einsum("ij,bhjn->bhin", model.S, torch.relu(out.bottom))
    torch.testing.assert_close(out.hierarchy, expected_hier)

    target = torch.rand(B, H, model.n_hierarchy)
    loss = (
        crps(target, out.hierarchy)
        if objective == "crps"
        else energy_score(target, out.hierarchy)
    )
    loss.backward()

    missing = [n for n, p in model.named_parameters() if p.grad is None]
    assert not missing, f"missing gradients for {missing}"
    assert torch.isfinite(loss)
    assert model.ec_branch.L.grad.abs().sum() > 0
    assert model.factor_refiner.alphas.grad.abs().sum() > 0


def test_resolve_run_config_objectives() -> None:
    cfg_energy = resolve_run_config("sim_groups", objective="auto")
    assert cfg_energy.model.head == "normalizing_flow"
    assert cfg_energy.train.objective == "energy"

    cfg_crps = resolve_run_config("aus_retail", objective="auto")
    assert cfg_crps.model.head == "normalizing_flow"
    assert cfg_crps.train.objective == "crps"

    cfg_forced = resolve_run_config("sim_groups", objective="crps", n_flow_components=4)
    assert cfg_forced.train.objective == "crps"
    assert cfg_forced.model.n_flow_components == 4


def test_end_to_end_smoke_run() -> None:
    cfg = resolve_run_config(
        "sim_groups",
        objective="auto",
        overrides=[
            "train.max_steps=4",
            "train.val_check_steps=2",
            "train.train_mc_samples=4",
            "train.val_mc_samples=8",
            "eval.num_samples=16",
        ],
    )
    res = run(cfg, seed=0, device="cpu", verbose=False)
    assert res.dataset == "sim_groups"
    assert res.extras["head"] == "normalizing_flow"
    assert res.extras["objective"] == "energy"
    assert all(np.isfinite(v) for v in res.scrps.values())
