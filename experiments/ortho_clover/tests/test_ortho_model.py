from __future__ import annotations

import numpy as np
import torch

from config import ModelConfig, ModelDims
from contracts import ScaleStats, WindowBatch
from experiments.ortho_clover.basis import build_hierarchy_basis
from experiments.ortho_clover.losses import subspace_energy_score
from experiments.ortho_clover.network import OrthoCLOVER, OrthoConfig
from model.distribution import sample_coherent
from model.normalization import denormalize_params, standard_scaler


def _synthetic_hierarchy() -> tuple[np.ndarray, dict[str, tuple[int, int]]]:
    S = np.array(
        [
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 1.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    slices = {"Total": (0, 1), "Group": (1, 3), "Bottom": (3, 7)}
    return S, slices


def _make_batch(
    b: int, l_in: int, h: int, nb: int, n_futr: int = 2, seed: int = 0
) -> tuple[WindowBatch, Tensor_alias]:
    g = torch.Generator().manual_seed(seed)
    raw = 50.0 + torch.cumsum(torch.randn(b, l_in, nb, generator=g), dim=1)
    stats: ScaleStats = standard_scaler(raw)
    norm = (raw - stats.loc) / stats.scale
    futr = torch.randn(b, n_futr, l_in + h, nb, generator=g) if n_futr > 0 else None
    wb = WindowBatch(
        insample_y=norm,
        futr_exog=futr,
        hist_exog=None,
        stat_exog=None,
        scale=stats,
    )
    return wb, raw


Tensor_alias = torch.Tensor


def test_ortho_clover_forward_denorm_and_coherence() -> None:
    S, slices = _synthetic_hierarchy()
    basis = build_hierarchy_basis(S, level_slices=slices)
    cfg = ModelConfig(
        temp_conv_channels=8,
        dilations=(1, 2),
        cross_series_hidden=0,
        horizon_agnostic_dim=4,
        horizon_specific_dim=4,
        n_factors=4,
    )
    dims = ModelDims(h=4, input_size=12, n_stat_features=0, n_futr_features=2)
    ortho = OrthoConfig(subspace_factors=3, mode_hidden=16)
    model = OrthoCLOVER(cfg, dims, S, basis=basis, ortho=ortho)

    wb, _ = _make_batch(b=3, l_in=12, h=4, nb=4, n_futr=2)
    params_norm = model(wb)
    assert params_norm.mu.shape == (3, 4, 4)
    assert params_norm.sigma.shape == (3, 4, 4)
    assert params_norm.F.shape == (3, 4, 4, 4 + 3)

    params_raw = denormalize_params(params_norm, wb.scale)
    cov_from_f = torch.einsum("bhnk,bhpk->bhnp", params_raw.F, params_raw.F)
    cov_pred = model.predicted_covariance(wb)
    torch.testing.assert_close(cov_from_f, cov_pred, atol=1e-4, rtol=1e-4)

    drawn = sample_coherent(params_raw, model.S, num_samples=32)
    assert drawn.hierarchy.shape == (3, 4, 7, 32)
    # Exact structural coherence: S @ relu(bottom) == hierarchy.
    reagg = torch.einsum("ij,bhjn->bhin", model.S, torch.relu(drawn.bottom))
    torch.testing.assert_close(drawn.hierarchy, reagg, atol=1e-5, rtol=1e-5)


def test_ortho_clover_automatic_sign_recovery_at_init() -> None:
    """At step 0, OrthoCLOVER must already predict negative sibling correlation on a
    cointegrated substitution series and positive sibling correlation on a common-shock
    series, with zero dataset-specific gating.
    """
    S, slices = _synthetic_hierarchy()
    basis = build_hierarchy_basis(S, level_slices=slices)
    cfg = ModelConfig(
        temp_conv_channels=8,
        dilations=(1, 2),
        cross_series_hidden=0,
        horizon_agnostic_dim=4,
        horizon_specific_dim=4,
        n_factors=4,
    )
    dims = ModelDims(h=2, input_size=40, n_stat_features=0, n_futr_features=0)
    model = OrthoCLOVER(cfg, dims, S, basis=basis, ortho=OrthoConfig(subspace_factors=0))
    model.eval()

    g = torch.Generator().manual_seed(42)
    t_len = 40
    # Regime A: sibling substitution (b0 + b1 steady, b0 - b1 noisy).
    common_small = 0.2 * torch.randn(1, t_len, 1, generator=g)
    shift_01 = 2.0 * torch.randn(1, t_len, 1, generator=g)
    shift_23 = 2.0 * torch.randn(1, t_len, 1, generator=g)
    b_coint = torch.cat(
        [
            50.0 + common_small + shift_01,
            50.0 + common_small - shift_01,
            50.0 + common_small + shift_23,
            50.0 + common_small - shift_23,
        ],
        dim=-1,
    )
    stats_a = standard_scaler(b_coint)
    wb_a = WindowBatch(
        insample_y=(b_coint - stats_a.loc) / stats_a.scale,
        futr_exog=None,
        hist_exog=None,
        stat_exog=None,
        scale=stats_a,
    )
    corr_a = model.predicted_correlation(wb_a)[0, 0]
    assert float(corr_a[0, 1]) < -0.5
    assert float(corr_a[2, 3]) < -0.5

    # Regime B: positive common shock (all series surge together).
    common_big = 3.0 * torch.randn(1, t_len, 1, generator=g)
    idio = 0.2 * torch.randn(1, t_len, 4, generator=g)
    b_pos = 50.0 + common_big + idio
    stats_b = standard_scaler(b_pos)
    wb_b = WindowBatch(
        insample_y=(b_pos - stats_b.loc) / stats_b.scale,
        futr_exog=None,
        hist_exog=None,
        stat_exog=None,
        scale=stats_b,
    )
    corr_b = model.predicted_correlation(wb_b)[0, 0]
    assert float(corr_b[0, 1]) > 0.7
    assert float(corr_b[2, 3]) > 0.7


def test_subspace_energy_score_strictly_separates_theorem1_nullspace() -> None:
    """Two covariances with identical HCRPS (opposite cousin correlation sign) must be
    strictly separated by `subspace_energy_score`, with the true law scoring lower.
    """
    S, slices = _synthetic_hierarchy()
    basis = build_hierarchy_basis(S, level_slices=slices)
    Q = torch.as_tensor(basis.Q, dtype=torch.float32)

    delta = torch.tensor(
        [
            [0.0, 0.0, 0.4, -0.4],
            [0.0, 0.0, -0.4, 0.4],
            [0.4, -0.4, 0.0, 0.0],
            [-0.4, 0.4, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    cov_true = torch.eye(4) + delta
    cov_wrong = torch.eye(4) - delta
    chol_true = torch.linalg.cholesky(cov_true)
    chol_wrong = torch.linalg.cholesky(cov_wrong)

    g = torch.Generator().manual_seed(7)
    n_eval, n_mc = 400, 64
    insample = 10.0 + torch.randn(n_eval, 16, 4, generator=g)
    target = torch.randn(n_eval, 1, 4, generator=g) @ chol_true.T
    draws_true = torch.einsum(
        "ij,bhns->bhis", chol_true, torch.randn(n_eval, 1, 4, n_mc, generator=g)
    )
    draws_wrong = torch.einsum(
        "ij,bhns->bhis", chol_wrong, torch.randn(n_eval, 1, 4, n_mc, generator=g)
    )

    es_true = subspace_energy_score(target, draws_true, Q, insample).mean().item()
    es_wrong = subspace_energy_score(target, draws_wrong, Q, insample).mean().item()
    assert es_true < es_wrong


def test_ortho_clover_gradients_flow_to_mode_encoder_and_location() -> None:
    S, slices = _synthetic_hierarchy()
    basis = build_hierarchy_basis(S, level_slices=slices)
    cfg = ModelConfig(
        temp_conv_channels=8,
        dilations=(1, 2),
        cross_series_hidden=0,
        horizon_agnostic_dim=4,
        horizon_specific_dim=4,
        n_factors=4,
    )
    dims = ModelDims(h=3, input_size=10, n_stat_features=0, n_futr_features=2)
    model = OrthoCLOVER(cfg, dims, S, basis=basis, ortho=OrthoConfig(subspace_factors=2))
    wb, raw = _make_batch(b=4, l_in=10, h=3, nb=4, n_futr=2)
    target_b = raw[:, -3:, :] + 1.0

    params = denormalize_params(model(wb), wb.scale)
    drawn = sample_coherent(params, model.S, num_samples=16)
    loss = (
        drawn.hierarchy.mean(-1) - torch.einsum("ij,bhj->bhi", model.S, target_b)
    ).pow(2).mean() + subspace_energy_score(
        target_b, torch.relu(drawn.bottom), model.Q, raw
    ).mean()
    loss.backward()

    assert model.mode_encoder.depth_horizon_bias.grad is not None
    assert torch.isfinite(model.mode_encoder.depth_horizon_bias.grad).all()
    assert model.mode_encoder.scale_head.weight.grad is not None
    assert model.mode_encoder.factor_head is not None
    assert model.mode_encoder.factor_head.weight.grad is not None
    assert model.mode_encoder.factor_head.weight.grad.abs().sum() > 0


def test_scale_heterogeneity_preserves_small_series_marginal_variance() -> None:
    """A 1000x larger series must never pollute a small series' marginal variance."""
    S, slices = _synthetic_hierarchy()
    col_scales = np.array([1000.0, 1000.0, 1.0, 1.0], dtype=np.float64)
    basis = build_hierarchy_basis(S, level_slices=slices, col_scales=col_scales)
    cfg = ModelConfig(
        temp_conv_channels=8,
        dilations=(1, 2),
        cross_series_hidden=0,
        horizon_agnostic_dim=4,
        horizon_specific_dim=4,
        n_factors=4,
    )
    dims = ModelDims(h=2, input_size=16, n_stat_features=0, n_futr_features=0)
    model = OrthoCLOVER(
        cfg,
        dims,
        S,
        basis=basis,
        ortho=OrthoConfig(subspace_factors=2),
        col_scales=col_scales,
    )
    model.eval()

    g = torch.Generator().manual_seed(11)
    raw = torch.randn(2, 16, 4, generator=g) * torch.tensor(
        col_scales, dtype=torch.float32
    )
    stats = standard_scaler(raw)
    wb = WindowBatch(
        insample_y=(raw - stats.loc) / stats.scale,
        futr_exog=None,
        hist_exog=None,
        stat_exog=None,
        scale=stats,
    )
    cov = model.predicted_covariance(wb)
    corr = model.predicted_correlation(wb)
    # Exact unit diagonal on correlation matrix.
    torch.testing.assert_close(
        corr.diagonal(dim1=-2, dim2=-1), torch.ones(2, 2, 4), atol=1e-5, rtol=1e-5
    )
    # Small series stds stay O(1), never inflated toward 1000.
    diag_sd = torch.sqrt(cov.diagonal(dim1=-2, dim2=-1))
    small_sd = diag_sd[..., 2:]
    big_sd = diag_sd[..., :2]
    assert float(small_sd.max()) < 20.0
    assert float(big_sd.min()) > 100.0


def test_ortho_dsf_identity_init_coherence_and_gradients() -> None:
    """OrthoDSFCLOVER initializes at exact identity T(g)=g, stays coherent, and flows."""
    from experiments.ortho_clover.network import (
        OrthoDSFCLOVER,
        denormalize_ortho_dsf,
        sample_ortho_dsf,
    )
    from model.distribution import _dsf_transform

    S, slices = _synthetic_hierarchy()
    basis = build_hierarchy_basis(S, level_slices=slices)
    cfg = ModelConfig(
        temp_conv_channels=8,
        dilations=(1, 2),
        cross_series_hidden=0,
        horizon_agnostic_dim=4,
        horizon_specific_dim=4,
        n_factors=4,
    )
    dims = ModelDims(h=3, input_size=10, n_stat_features=0, n_futr_features=2)
    model = OrthoDSFCLOVER(
        cfg,
        dims,
        S,
        basis=basis,
        ortho=OrthoConfig(subspace_factors=2),
        shared_flow=True,
    )
    wb, raw = _make_batch(b=3, l_in=10, h=3, nb=4, n_futr=2)
    params = model(wb)

    # 1. Exact identity map at initialization.
    g_test = torch.linspace(-2.5, 2.5, 11).view(1, 1, 1, 11).expand(3, 3, 4, 11)
    t_test = _dsf_transform(g_test, params.flow_w, params.flow_a, params.flow_b)
    assert torch.allclose(t_test, g_test, atol=1e-4)

    # 2. Exact coherence y = S relu(b) and non-negativity.
    raw_p = denormalize_ortho_dsf(params, wb.scale)
    bot, hier = sample_ortho_dsf(raw_p, model.S, num_samples=32)
    assert (hier >= 0).all()
    recon = torch.einsum("ij,bhjn->bhin", model.S, torch.relu(bot))
    assert torch.allclose(hier, recon, atol=1e-5)

    # 3. End-to-end gradient flow into BOTH Pathway 1 DSF and Pathway 2 mode encoder.
    target_b = raw[:, -3:, :] + 1.0
    loss = (hier.mean(-1) - torch.einsum("ij,bhj->bhi", model.S, target_b)).pow(
        2
    ).mean() + subspace_energy_score(target_b, torch.relu(bot), model.Q, raw).mean()
    loss.backward()
    assert model.flow_a_raw.grad is not None and model.flow_a_raw.grad.abs().sum() > 0
    assert model.flow_b_raw.grad is not None and model.flow_b_raw.grad.abs().sum() > 0
    assert model.mode_encoder.scale_head.weight.grad is not None
    assert model.mode_encoder.scale_head.weight.grad.abs().sum() > 0
