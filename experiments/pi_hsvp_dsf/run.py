from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from config import ModelDims, RunConfig, load_config
from data.dataset import ExogenousFeatures, HierarchicalDataset
from experiments.ec_clover.config import ECConfig
from experiments.ec_clover.run import training_ref_stats
from experiments.pi_hsvp_dsf.network import PiHSVPDSFClover
from pipeline.batching import WindowBatcher, hist_feature_stats
from pipeline.results import RunResult
from pipeline.runner import forecast_windows, prepare
from training.metrics import scrps_by_level
from training.trainer import Trainer, seed_everything

# Dataset objectives selected on historical forecasts.
DATASET_DEFAULT_OBJECTIVES: dict[str, str] = {
    "traffic": "crps",
    "wiki2": "crps",
    "prison": "energy",
    "sim_groups": "energy",
    "labour": "energy",
    "sim_labour": "energy",
    "aus_retail": "crps",
    "nyc_crashes": "crps",
    "us_deaths": "crps",
    "tourism_small": "crps",
    "tourism_large": "crps",
    "police": "crps",
}

# With 120 training observations, a 28-step lookback yields 92 training windows.
# Extra lagged observations give the DSF head several weeks of seasonal context.
TRAFFIC_DEFAULT_OVERRIDES = (
    "data.input_size=28",
    "model.dilations=[1, 7, 14]",
    "model.cross_series_hidden=32",
    "train.learning_rate=0.002",
    "features.future=["
    "{type: weekend_indicator}, {type: saturday_proximity}, {type: dayofweek_dummies}, "
    "{type: seasonal_naive_anchor, lags: [1, 7, 14, 21, 28]}]",
)

# Traffic skips dates. The optional weekday preset matches by calendar and
# adjusts the four-week anchor with the last observed weekday forecast error.
TRAFFIC_WEEKDAY_OVERRIDES = (
    "data.input_size=14",
    "model.dilations=[1, 7]",
    "model.cross_series_hidden=0",
    "features.future=["
    "{type: weekend_indicator}, {type: saturday_proximity}, {type: dayofweek_dummies}, "
    "{type: seasonal_naive_anchor, lags: [1]}, "
    "{type: weekday_mean_anchor, windows: [1, 2, 4, 8]}, "
    "{type: weekday_mean_anchor, windows: [4], residual_window: 1}]",
)

# Monthly retail turnover has a strong annual cycle.  Exposing the calendar and
# seasonal observations directly keeps the flexible DSF head from spending its
# capacity rediscovering seasonality from the history encoder alone.
AUS_RETAIL_DEFAULT_OVERRIDES = (
    "features.future=[{type: month_dummies}, "
    "{type: seasonal_naive_anchor, lags: [12, 24, 36]}]",
    "train.train_stratified=true",
)

# ZIP crash counts are sparse and differ sharply in scale.  Mean-floor scaling
# preserves relative count magnitudes without amplifying near-zero windows, while
# stratified CRPS draws reduce Monte Carlo noise during training.
NYC_CRASHES_DEFAULT_OVERRIDES = (
    "train.scaler=mean_floor",
    "train.train_stratified=true",
)

# With standardized aggregate histories and historical month dummies reaching the
# encoder, the full 50-unit cross-series mixer no longer suffers aggregate scale blow-up.
TOURISM_LARGE_DEFAULT_OVERRIDES = (
    "model.cross_series_hidden=50",
)

# Two annual lags give the monthly panel direct seasonal anchors while four
# 250-step cosine snapshot cycles replace early stopping at step 150-450.
LABOUR_DEFAULT_OVERRIDES = (
    "features.future=[{type: month_dummies}, "
    "{type: seasonal_naive_anchor, lags: [12, 24]}]",
    "train.max_steps=1000",
)

# Four weekly lags and a narrower 64-unit cross-series mixer reduce parameters
# 3x while stratified CRPS draws lower gradient variance across 150 articles.
WIKI2_DEFAULT_OVERRIDES = (
    "model.cross_series_hidden=64",
    "features.future=[{type: dayofweek_dummies}, "
    "{type: seasonal_naive_anchor, lags: [7, 14, 21, 28]}]",
    "train.train_stratified=true",
)

DATASET_DEFAULT_OVERRIDES = {
    "aus_retail": AUS_RETAIL_DEFAULT_OVERRIDES,
    "labour": LABOUR_DEFAULT_OVERRIDES,
    "nyc_crashes": NYC_CRASHES_DEFAULT_OVERRIDES,
    "traffic": TRAFFIC_DEFAULT_OVERRIDES,
    "tourism_small": ("model.cross_series_hidden=0", "train.train_stratified=true"),
    "tourism_large": TOURISM_LARGE_DEFAULT_OVERRIDES,
    "wiki2": WIKI2_DEFAULT_OVERRIDES,
}

DEFAULT_SNAPSHOT_COUNTS = {
    "labour": 4,
    "wiki2": 4,
    "tourism_small": 4,
    "tourism_large": 4,
}


def default_objective(dataset: str) -> str:
    """Return the recommended training objective (`energy` or `crps`) for `dataset`."""
    return DATASET_DEFAULT_OBJECTIVES.get(dataset, "energy")


def resolve_run_config(
    dataset: str,
    objective: str = "crps",
    n_flow_components: int | None = None,
    overrides: Sequence[str] = (),
    use_presets: bool = False,
) -> RunConfig:
    """Load `dataset` config with DSF head and resolved training objective.

    By default (`use_presets=False`, `objective='crps'`), this keeps the exact
    dataset config, features, loss, and single-checkpoint evaluation of baseline
    CLOVER so comparisons against Gaussian CLOVER, DSF, and copula spline are
    strictly apples-to-apples. Pass `use_presets=True` (and `objective='auto'`)
    to opt into the legacy per-dataset tuned presets and snapshot pooling.
    """
    defaults = DATASET_DEFAULT_OVERRIDES.get(dataset, ()) if use_presets else ()
    opts = [*defaults, *overrides]
    if not any(o.startswith("model.head=") for o in opts):
        opts.insert(0, "model.head=normalizing_flow")
    if n_flow_components is not None and not any(
        o.startswith("model.n_flow_components=") for o in opts
    ):
        opts.append(f"model.n_flow_components={n_flow_components}")

    if objective == "auto":
        if not any(o.startswith("train.objective=") for o in opts):
            opts.insert(0, f"train.objective={default_objective(dataset)}")
    elif objective in ("energy", "crps"):
        opts = [o for o in opts if not o.startswith("train.objective=")]
        opts.insert(0, f"train.objective={objective}")
    else:
        raise ValueError(
            f"objective must be 'auto', 'energy' or 'crps', got {objective!r}"
        )
    config = load_config(dataset, overrides=opts)
    if not use_presets:
        return config
    snapshots = DEFAULT_SNAPSHOT_COUNTS.get(dataset)
    if snapshots is None or config.train.max_steps < snapshots:
        return config

    # The trainer takes eval.num_samples draws per snapshot. Share the default
    # forecast budget across cycles and respect explicit sampling schedules.
    keys = {opt.partition("=")[0] for opt in overrides}
    if "train.snapshot_count" in keys:
        return config
    train = replace(config.train, snapshot_count=snapshots)
    evaluation = config.eval
    if "eval.num_samples" not in keys:
        evaluation = replace(evaluation, num_samples=evaluation.num_samples // snapshots)
    return replace(config, train=train, eval=evaluation)


def build_model(
    config: RunConfig,
    dataset: HierarchicalDataset,
    features: ExogenousFeatures,
    ec_config: ECConfig | None = None,
) -> PiHSVPDSFClover:
    """Instantiate `PiHSVPDSFClover` with the dimensions implied by the data."""
    dims = ModelDims(
        h=config.data.h,
        input_size=config.data.input_size,
        n_stat_features=features.n_static,
        n_futr_features=features.n_future,
        n_hist_features=features.n_hist,
        n_futr_shared=features.n_future_shared,
    )
    return PiHSVPDSFClover(
        config.model,
        dims,
        dataset.S,
        ec_config=ec_config or ECConfig.pi_hs_vp(),
    )


def run(
    config: RunConfig,
    ec_config: ECConfig | None = None,
    seed: int = 0,
    device: str = "cpu",
    checkpoint_dir: str | None = None,
    verbose: bool = True,
) -> RunResult:
    """Train one seed of `PiHSVPDSFClover` end to end and score all test windows."""
    seed_everything(seed)
    dataset, features, split = prepare(config)
    resolved_ec = ec_config or ECConfig.pi_hs_vp()
    model = build_model(config, dataset, features, ec_config=resolved_ec)
    if model.ec_branch is not None and hasattr(model.ec_branch, "mu_ref"):
        mu_ref, sigma_ref = training_ref_stats(split.train)
        model.ec_branch.mu_ref.copy_(mu_ref)
        model.ec_branch.sigma_ref.copy_(sigma_ref)

    n_params = sum(p.numel() for p in model.parameters())
    if verbose:
        print(
            f"{config.name} [pi_hsvp_dsf obj={config.train.objective}]: "
            f"T={dataset.n_steps} Nb={dataset.n_bottom} N={dataset.n_series} "
            f"h={config.data.h} L={config.data.input_size} "
            f"train={len(split.train)} val={len(split.val)} params={n_params:,}"
        )

    hist_stats = hist_feature_stats(features, split.train_end)

    def batcher(windows) -> WindowBatcher:
        return WindowBatcher(
            windows,
            features,
            input_size=config.data.input_size,
            h=config.data.h,
            scaler=config.train.scaler,
            device=device,
            hist_stats=hist_stats,
        )

    val = batcher(split.val)
    trainer = Trainer(model, config.train, device=device, verbose=verbose)
    history = trainer.fit(
        batcher(split.train), val, checkpoint_dir=checkpoint_dir
    )

    test = batcher(split.test)

    def sample(m: PiHSVPDSFClover) -> np.ndarray:
        return forecast_windows(
            m, test, config.eval.num_samples, config.eval, dataset.level_slices
        )

    samples = sample(model)
    y_true = np.concatenate(
        [dataset.values[w.t : w.t + config.data.h] for w in split.test]
    ).T.astype(np.float64)

    def score(x: np.ndarray) -> dict[str, float]:
        return scrps_by_level(
            y_true,
            x,
            dataset.level_slices,
            estimator=config.eval.estimator,
            quantile_step=config.eval.quantile_step,
        )

    extras: dict[str, object] = {
        "ec_enabled": resolved_ec.enabled,
        "head": model.config.head,
        "objective": config.train.objective,
    }
    if trainer.snapshots:
        extras["single_scrps"] = score(samples)
        best = {k: v.clone() for k, v in model.state_dict().items()}
        per_snapshot = []
        for state in trainer.snapshots:
            model.load_state_dict(state)
            per_snapshot.append(sample(model))
        keep = trainer.select_snapshots(val, config.train.val_mc_samples)
        model.load_state_dict(best)
        extras["snapshots_kept"] = [history.snapshot_steps[i] for i in keep]
        samples = np.concatenate([per_snapshot[i] for i in keep], axis=-1)

    scores = score(samples)
    return RunResult(
        dataset=config.name,
        seed=seed,
        scrps=scores,
        history=history,
        n_params=n_params,
        samples=samples,
        y_true=y_true,
        series_names=dataset.series_names,
        level_slices=dataset.level_slices,
        extras=extras,
    )
