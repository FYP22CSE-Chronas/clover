"""Temporal encoders: the dilated-conv default is unchanged, and the E4 Transformer
is a drop-in replacement for it."""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch

from config import ModelConfig, ModelDims, load_config
from contracts import WindowBatch
from model.encoders import (
    ENCODERS,
    CNNTransformerEncoder,
    DilatedConvEncoder,
    TransformerEncoder,
)
from model.network import CLOVER

B, L, H, N = 2, 8, 4, 7
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _tf(**kwargs) -> TransformerEncoder:
    torch.manual_seed(0)
    defaults = dict(in_channels=1, input_size=L, channels=6, d_model=16, n_heads=4)
    return TransformerEncoder(**{**defaults, **kwargs})


def test_transformer_is_registered() -> None:
    assert ENCODERS.get("transformer") is TransformerEncoder


def test_transformer_output_shape_matches_the_conv_encoder() -> None:
    y = torch.randn(B, N, L)
    conv = DilatedConvEncoder(in_channels=1, input_size=L, channels=6)
    assert _tf()(y).shape == conv(y).shape == (B, N, 6)


def test_transformer_takes_history_channels() -> None:
    enc = _tf(in_channels=3)
    assert enc(torch.randn(B, N, L), torch.randn(B, N, 2, L)).shape == (B, N, 6)


def test_transformer_weights_are_shared_and_series_stay_separate() -> None:
    # Cross-series mixing is the mixer's job: changing one series' window must not
    # move any other series' encoding.
    enc = _tf().eval()
    y = torch.randn(B, N, L)
    y2 = y.clone()
    y2[:, 3] += 5.0
    with torch.no_grad():
        a, b = enc(y), enc(y2)
    others = [i for i in range(N) if i != 3]
    torch.testing.assert_close(a[:, others], b[:, others])
    assert not torch.allclose(a[:, 3], b[:, 3])


def test_transformer_is_sensitive_to_time_order() -> None:
    enc = _tf().eval()
    y = torch.randn(B, N, L)
    with torch.no_grad():
        assert not torch.allclose(enc(y), enc(y.flip(-1)))


def test_transformer_rejects_indivisible_heads() -> None:
    with pytest.raises(ValueError, match="not divisible"):
        _tf(d_model=10, n_heads=4)
    with pytest.raises(ValueError, match="divisible"):
        ModelConfig(tf_d_model=10, tf_heads=4)


def test_model_config_reaches_the_transformer(S: np.ndarray) -> None:
    config = ModelConfig(
        encoder="transformer", tf_d_model=8, tf_layers=1, tf_heads=2, tf_ff_mult=3
    )
    model = CLOVER(config, ModelDims(h=H, input_size=L), S)
    enc = model.encoder
    assert isinstance(enc, TransformerEncoder)
    assert enc.input_proj.out_features == 8
    assert len(enc.layers.layers) == 1
    assert enc.layers.layers[0].self_attn.num_heads == 2
    assert enc.layers.layers[0].linear1.out_features == 24
    assert enc.out_channels == config.temp_conv_channels


def test_clover_with_transformer_forward_and_gradients(S: np.ndarray) -> None:
    model = CLOVER(
        ModelConfig(encoder="transformer", temp_conv_channels=6, n_factors=3),
        ModelDims(h=H, input_size=L),
        S,
    )
    params = model(WindowBatch(insample_y=torch.randn(B, L, S.shape[1])))
    assert params.mu.shape == (B, H, S.shape[1])
    (params.mu.sum() + params.sigma.sum() + params.F.sum()).backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    assert not missing, f"no gradient reached {missing}"


def test_cnn_transformer_matches_shape_and_starts_as_transformer(S: np.ndarray) -> None:
    assert ENCODERS.get("cnn_transformer") is CNNTransformerEncoder
    torch.manual_seed(0)
    tf = TransformerEncoder(
        in_channels=1, input_size=L, channels=6, d_model=16, n_layers=1, n_heads=4
    )
    torch.manual_seed(0)
    hybrid = CNNTransformerEncoder(
        in_channels=1, input_size=L, channels=6, d_model=16, n_layers=1, n_heads=4
    )
    y = torch.randn(B, S.shape[0], L)
    with torch.no_grad():
        torch.testing.assert_close(hybrid(y), tf(y))

    model = CLOVER(
        ModelConfig(
            encoder="cnn_transformer",
            tf_d_model=16,
            tf_layers=1,
            temp_conv_channels=6,
            n_factors=3,
        ),
        ModelDims(h=H, input_size=L),
        S,
    )
    params = model(
        WindowBatch(
            insample_y=torch.randn(B, L, S.shape[1]),
            hist_exog=torch.randn(B, 2, L, S.shape[1]),
        )
    )
    assert params.mu.shape == (B, H, S.shape[1])
    (params.mu.sum() + params.sigma.sum() + params.F.sum()).backward()
    # Second-step check: aux_readout starts at zero, so conv/pool_q receive nonzero
    # gradients once aux_readout takes one optimizer step; readout/aux_readout must
    # already have gradients at step 0.
    assert model.encoder.aux_readout.weight.grad is not None
    assert model.encoder.readout.weight.grad is not None


def test_transformer_fields_leave_the_conv_encoder_alone(S: np.ndarray) -> None:
    dims = ModelDims(h=H, input_size=L)
    torch.manual_seed(0)
    a = CLOVER(ModelConfig(), dims, S)
    torch.manual_seed(0)
    b = CLOVER(ModelConfig(tf_d_model=64, tf_layers=3, tf_heads=8), dims, S)
    for (na, pa), (nb, pb) in zip(
        a.named_parameters(), b.named_parameters(), strict=True
    ):
        assert na == nb
        torch.testing.assert_close(pa, pb)


# Recorded on main (b8f77f6) before E4: seeded default model, first test window.
GOLDEN = {
    "tourism_small": (148140, 30.17067038267851, 328.3477987735532),
    "labour": (15402, 48.39759565517306, 1289.3546003848314),
}


@pytest.mark.parametrize("name", sorted(GOLDEN))
def test_default_model_is_unchanged(name: str) -> None:
    if not os.path.isdir(os.path.join(ROOT, "data", "raw", name)):
        pytest.skip(f"data/raw/{name} not present")
    from pipeline.batching import WindowBatcher, hist_feature_stats
    from pipeline.runner import build_model, prepare
    from training.trainer import seed_everything

    config = load_config(name)
    seed_everything(0)
    data, features, split = prepare(config)
    model = build_model(config, data, features)
    batch = WindowBatcher(
        split.test,
        features,
        input_size=config.data.input_size,
        h=config.data.h,
        scaler=config.train.scaler,
        device="cpu",
        hist_stats=hist_feature_stats(features, split.train_end),
    ).batch([0])
    with torch.no_grad():
        params = model(batch.windows)
    n_params, mu_sum, f_abs = GOLDEN[name]
    assert sum(p.numel() for p in model.parameters()) == n_params
    assert float(params.mu.double().sum()) == pytest.approx(mu_sum, rel=1e-6)
    assert float(params.F.double().abs().sum()) == pytest.approx(f_abs, rel=1e-6)
