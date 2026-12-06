from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from config import ModelDims, RunConfig, load_config
from data.dataset import ExogenousFeatures, HierarchicalDataset
from experiments.ric_clover.network import RICClover, RICConfig
from model.network import CLOVER
from pipeline.batching import WindowBatcher, hist_feature_stats
from pipeline.results import RunResult
from pipeline.runner import forecast_windows, prepare, warm_start_error_correction
from training.metrics import scrps_by_level
from training.trainer import Trainer, seed_everything


@dataclass(frozen=True)
class CombinedSpec:
    """Pairs CLOVER overrides (DSF head, sampling, snapshots) with RIC dependence."""

    overrides: tuple[str, ...] = ()
    ric: RICConfig | None = None


_ATT_RIC = RICConfig(
    source="diff",
    target="tree",
    shrink="analytic",
    attenuate=True,
    attenuate_init=0.8,
    attenuate_scale=0.0,
    match_flow_var=True,
)
_HYBRID_RIC = RICConfig(
    source="diff",
    target="tree",
    shrink="analytic",
    mode="hybrid",
    attenuate=True,
    attenuate_init=0.8,
    attenuate_scale=0.0,
    match_flow_var=True,
)
_HORIZON_HYBRID_RIC = RICConfig(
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

# Pure CNN (dilated_conv) + DSF + RIC combinations alongside baselines.
VARIANTS: dict[str, CombinedSpec] = {
    "base": CombinedSpec(),
    "dsf": CombinedSpec(
        overrides=("model.head=normalizing_flow", "eval.stratified=true"),
    ),
    "ric_dsf_raw": CombinedSpec(
        overrides=("model.head=normalizing_flow", "eval.stratified=true"),
        ric=RICConfig(
            source="diff", target="tree", shrink="analytic", match_flow_var=False
        ),
    ),
    "ric_dsf": CombinedSpec(
        overrides=("model.head=normalizing_flow", "eval.stratified=true"),
        ric=_ATT_RIC,
    ),
    "ric_hybrid_dsf": CombinedSpec(
        overrides=("model.head=normalizing_flow", "eval.stratified=true"),
        ric=_HYBRID_RIC,
    ),
    "ric_dsf_snap": CombinedSpec(
        overrides=(
            "model.head=normalizing_flow",
            "eval.stratified=true",
            "train.snapshot_count=4",
            "train.snapshot_select=validation",
        ),
        ric=_ATT_RIC,
    ),
    "ric_hybrid_dsf_snap": CombinedSpec(
        overrides=(
            "model.head=normalizing_flow",
            "eval.stratified=true",
            "train.snapshot_count=4",
            "train.snapshot_select=validation",
        ),
        ric=_HYBRID_RIC,
    ),
    "ric_hybrid_dsf_tf": CombinedSpec(
        overrides=(
            "model.mixer=mlp_gnn_residual",
            "model.decoder=two_stage_transformer",
            "model.head=normalizing_flow",
            "eval.stratified=true",
        ),
        ric=_HORIZON_HYBRID_RIC,
    ),
}


def load_combined_config(
    dataset: str,
    variant: str = "ric_hybrid_dsf_snap",
    extra_overrides: list[str] | tuple[str, ...] = (),
) -> tuple[RunConfig, RICConfig | None]:
    """Load `dataset` config merged with the variant's DSF/RIC settings."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected {sorted(VARIANTS)}")
    spec = VARIANTS[variant]
    cfg = load_config(dataset, overrides=[*spec.overrides, *extra_overrides])
    return cfg, spec.ric


def build_combined_model(
    config: RunConfig,
    dataset: HierarchicalDataset,
    features: ExogenousFeatures,
    ric: RICConfig | None = None,
) -> CLOVER:
    """Build `RICClover` (when `ric` is set) or plain `CLOVER`."""
    dims = ModelDims(
        h=config.data.h,
        input_size=config.data.input_size,
        n_stat_features=features.n_static,
        n_futr_features=features.n_future,
        n_hist_features=features.n_hist,
    )
    if ric is None:
        return CLOVER(config.model, dims, dataset.S, coint_beta=features.coint_beta)
    return RICClover(config.model, dims, dataset.S, ric, coint_beta=features.coint_beta)


def run_combined(
    dataset: str,
    variant: str = "ric_hybrid_dsf_snap",
    seed: int = 0,
    device: str = "cpu",
    extra_overrides: list[str] | tuple[str, ...] = (),
    backtest: int = 0,
    verbose: bool = True,
) -> RunResult:
    """Train and evaluate one seed of a RIC + DSF variant (no Transformer)."""
    seed_everything(seed)
    config, ric = load_combined_config(dataset, variant, extra_overrides)
    if backtest > 0:
        from data import load

        dates = load(config.name, config.data).dates
        end = dates[-config.data.h - 1].strftime("%Y-%m-%d")
        split = replace(config.data.split, strategy="rolling", origins=backtest)
        config = replace(config, data=replace(config.data, end_date=end, split=split))

    data, features, split = prepare(config)
    model = build_combined_model(config, data, features, ric=ric)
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

    train = batcher(split.train)
    if config.model.error_correction_init == "ols":
        warm_start_error_correction(model, train)
    trainer = Trainer(model, config.train, device=device, verbose=verbose)
    val = batcher(split.val)
    history = trainer.fit(train, val)

    test = batcher(split.test)

    def sample() -> np.ndarray:
        return forecast_windows(
            model, test, config.eval.num_samples, config.eval, data.level_slices
        )

    samples = sample()
    y_true = np.concatenate(
        [data.values[w.t : w.t + config.data.h] for w in split.test]
    ).T.astype(np.float64)

    def score(x: np.ndarray) -> dict[str, float]:
        return scrps_by_level(
            y_true,
            x,
            data.level_slices,
            estimator=config.eval.estimator,
            quantile_step=config.eval.quantile_step,
        )

    extras = {}
    if trainer.snapshots:
        extras["single_scrps"] = score(samples)
        best = {k: v.clone() for k, v in model.state_dict().items()}
        per_snapshot = []
        for state in trainer.snapshots:
            model.load_state_dict(state)
            per_snapshot.append(sample())
        keep = trainer.select_snapshots(val, config.train.val_mc_samples)
        model.load_state_dict(best)
        extras["snapshots_kept"] = [history.snapshot_steps[i] for i in keep]
        samples = np.concatenate([per_snapshot[i] for i in keep], axis=-1)

    return RunResult(
        dataset=config.name,
        seed=seed,
        scrps=score(samples),
        samples=samples,
        y_true=y_true,
        n_params=sum(p.numel() for p in model.parameters()),
        history=history,
        level_slices=data.level_slices,
        extras=extras,
    )
