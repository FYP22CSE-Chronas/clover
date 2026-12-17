from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from config import ModelConfig, ModelDims, load_config
from contracts import FlowParams, ScaleStats, WindowBatch
from experiments.ec_clover.config import ECConfig
from experiments.ec_clover.factor_refiner import CrossSeriesFactorRefiner
from experiments.ec_clover.pi_branch import PiErrorCorrectionBranch
from experiments.pi_hsvp_dsf import PiHSVPDSFClover
from experiments.pi_hsvp_dsf.run import TRAFFIC_WEEKDAY_OVERRIDES, resolve_run_config, run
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
    """Nonzero alphas rotate F while preserving norms and flow parameters."""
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


@pytest.mark.parametrize(
    "dataset",
    ["labour", "prison", "tourism_small", "wiki2", "traffic", "tourism_large", "police"],
)
def test_default_resolve_run_config_matches_baseline_fairly(dataset: str) -> None:
    """Default Pi-HSVP-DSF config changes only the head to normalizing_flow."""
    base = load_config(dataset)
    cfg = resolve_run_config(dataset)
    assert base.model.head == "factor_model"
    assert cfg == replace(base, model=replace(base.model, head="normalizing_flow"))
    assert cfg.train.objective == "crps"
    assert cfg.train.snapshot_count == 0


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


def test_traffic_preset_and_user_overrides() -> None:
    cfg = resolve_run_config("traffic", objective="auto", use_presets=True)
    assert cfg.train.objective == "crps"
    assert cfg.train.learning_rate == 0.002
    assert cfg.data.input_size == 28
    assert cfg.model.dilations == (1, 7, 14)
    assert cfg.model.cross_series_hidden == 32
    base = load_config("traffic")
    assert cfg.future_features[:-1] == base.future_features[:-1]
    assert cfg.future_features[-1].params["lags"] == [1, 7, 14, 21, 28]
    assert base.data.input_size == 56
    assert base.model.cross_series_hidden == 200

    custom = resolve_run_config(
        "traffic",
        objective="energy",
        overrides=["train.learning_rate=0.001", "features.future=[]"],
        use_presets=True,
    )
    assert custom.train.objective == "energy"
    assert custom.train.learning_rate == 0.001
    assert custom.future_features == ()


def test_traffic_weekday_preset() -> None:
    default = resolve_run_config("traffic", objective="auto", use_presets=True)
    cfg = resolve_run_config(
        "traffic", objective="auto", overrides=TRAFFIC_WEEKDAY_OVERRIDES, use_presets=True
    )
    assert cfg.data == replace(default.data, input_size=14)
    assert cfg.model == replace(default.model, dilations=(1, 7), cross_series_hidden=0)
    assert cfg.train == default.train
    assert cfg.eval == default.eval
    assert cfg.static_features == default.static_features
    assert cfg.future_features[:-3] == default.future_features[:-1]
    assert cfg.future_features[-3].type == "seasonal_naive_anchor"
    assert cfg.future_features[-3].params["lags"] == [1]
    assert cfg.future_features[-2].type == "weekday_mean_anchor"
    assert cfg.future_features[-2].params["windows"] == [1, 2, 4, 8]
    assert cfg.future_features[-1].type == "weekday_mean_anchor"
    assert cfg.future_features[-1].params == {"windows": [4], "residual_window": 1}


def test_aus_retail_seasonal_preset_and_user_overrides() -> None:
    base = load_config("aus_retail")
    cfg = resolve_run_config("aus_retail", objective="auto", use_presets=True)

    assert cfg.train.objective == "crps"
    assert cfg.train.train_stratified
    assert [feature.type for feature in cfg.future_features] == [
        "month_dummies",
        "seasonal_naive_anchor",
    ]
    assert cfg.future_features[-1].params["lags"] == [12, 24, 36]

    custom = resolve_run_config(
        "aus_retail",
        objective="auto",
        overrides=["features.future=[]", "train.train_stratified=false"],
        use_presets=True,
    )
    assert custom.future_features == base.future_features == ()
    assert not custom.train.train_stratified


def test_nyc_crashes_sparse_count_preset_and_user_overrides() -> None:
    base = load_config("nyc_crashes")
    cfg = resolve_run_config("nyc_crashes", objective="auto", use_presets=True)

    assert cfg.train.objective == "crps"
    assert cfg.train.scaler == "mean_floor"
    assert cfg.train.train_stratified
    assert cfg.future_features == base.future_features

    custom = resolve_run_config(
        "nyc_crashes",
        objective="auto",
        overrides=["train.scaler=standard", "train.train_stratified=false"],
        use_presets=True,
    )
    assert custom.train.scaler == base.train.scaler == "standard"
    assert not custom.train.train_stratified


@pytest.mark.parametrize(
    "dataset", ["labour", "wiki2", "tourism_small", "tourism_large"]
)
def test_snapshot_preset_and_user_overrides(dataset: str) -> None:
    cfg = resolve_run_config(dataset, objective="auto", use_presets=True)
    base = load_config(dataset)
    expected_objective = "energy" if dataset == "labour" else "crps"
    assert cfg.train.objective == expected_objective
    assert cfg.train.snapshot_count == 4
    assert cfg.eval.num_samples * cfg.train.snapshot_count == base.eval.num_samples

    custom_obj = "crps" if expected_objective == "energy" else "energy"
    custom = resolve_run_config(
        dataset,
        objective="auto",
        overrides=[f"train.objective={custom_obj}", "train.snapshot_count=0"],
        use_presets=True,
    )
    assert custom.train.objective == custom_obj
    assert custom.train.snapshot_count == base.train.snapshot_count == 0
    assert custom.eval == base.eval
    short = resolve_run_config(
        dataset, objective="auto", overrides=["train.max_steps=2"], use_presets=True
    )
    assert short.train.snapshot_count == 0
    custom_draws = resolve_run_config(
        dataset, objective="auto", overrides=["eval.num_samples=8"], use_presets=True
    )
    assert custom_draws.eval.num_samples == 8


def test_labour_preset_and_user_overrides() -> None:
    base = load_config("labour")
    cfg = resolve_run_config("labour", objective="auto", use_presets=True)
    assert cfg.data == base.data
    assert cfg.model == replace(base.model, head="normalizing_flow")
    assert cfg.future_features[:-1] == base.future_features
    assert cfg.future_features[-1].type == "seasonal_naive_anchor"
    assert cfg.future_features[-1].params["lags"] == [12, 24]
    assert cfg.train == replace(
        base.train, objective="energy", max_steps=1000, snapshot_count=4
    )

    overrides = [
        "features.future=[{type: month_dummies}]",
        "train.max_steps=2000",
        "train.snapshot_count=0",
    ]
    previous = resolve_run_config(
        "labour", objective="auto", overrides=overrides, use_presets=True
    )
    assert previous == replace(
        base,
        model=replace(base.model, head="normalizing_flow"),
        train=replace(base.train, objective="energy"),
    )


def test_wiki2_preset_and_user_overrides() -> None:
    base = load_config("wiki2")
    cfg = resolve_run_config("wiki2", objective="auto", use_presets=True)
    assert cfg.data == base.data
    assert cfg.model == replace(
        base.model, head="normalizing_flow", cross_series_hidden=64
    )
    assert cfg.future_features[:-1] == base.future_features[:-1]
    assert cfg.future_features[-1].type == "seasonal_naive_anchor"
    assert cfg.future_features[-1].params["lags"] == [7, 14, 21, 28]
    assert cfg.train == replace(base.train, train_stratified=True, snapshot_count=4)

    overrides = [
        f"model.cross_series_hidden={base.model.cross_series_hidden}",
        "features.future=[{type: dayofweek_dummies}, "
        "{type: seasonal_naive_anchor, lags: [7]}]",
        "train.train_stratified=false",
        "train.snapshot_count=0",
    ]
    assert resolve_run_config(
        "wiki2", objective="auto", overrides=overrides, use_presets=True
    ) == replace(base, model=replace(base.model, head="normalizing_flow"))


def test_tourism_small_training_overrides() -> None:
    base = load_config("tourism_small")
    cfg = resolve_run_config("tourism_small", objective="auto", use_presets=True)
    assert cfg.data == base.data
    assert cfg.model == replace(
        base.model, head="normalizing_flow", cross_series_hidden=0
    )
    assert cfg.future_features == base.future_features
    assert cfg.train.train_stratified

    overrides = [
        f"model.cross_series_hidden={base.model.cross_series_hidden}",
        "train.train_stratified=false",
        "train.snapshot_count=0",
    ]
    assert resolve_run_config(
        "tourism_small", objective="auto", overrides=overrides, use_presets=True
    ) == replace(base, model=replace(base.model, head="normalizing_flow"))


def test_tourism_large_preset_and_user_overrides() -> None:
    base = load_config("tourism_large")
    cfg = resolve_run_config("tourism_large", objective="auto", use_presets=True)
    assert cfg.data == base.data
    assert cfg.data.input_size == 24
    assert cfg.model == replace(
        base.model, head="normalizing_flow", cross_series_hidden=50
    )
    assert cfg.model.normalize_aggregates is True
    assert cfg.model.futr_shared_to_encoder is True
    assert cfg.future_features == base.future_features
    assert cfg.future_features[-1].params["lags"] == [12, 24]
    assert cfg.train == replace(base.train, snapshot_count=4)

    overrides = [
        f"model.cross_series_hidden={base.model.cross_series_hidden}",
        "train.snapshot_count=0",
    ]
    assert resolve_run_config(
        "tourism_large", objective="auto", overrides=overrides, use_presets=True
    ) == replace(base, model=replace(base.model, head="normalizing_flow"))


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
