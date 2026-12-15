from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from config import ModelDims, RunConfig
from data.dataset import ExogenousFeatures, HierarchicalDataset
from experiments.ec_clover.config import ECConfig
from experiments.ec_clover.run import training_ref_stats
from experiments.pi_hsvp_dsf.run import resolve_run_config as resolve_dsf_config
from experiments.transformer_dsf.network import TransformerPiHSVPDSFClover
from pipeline.batching import WindowBatcher, hist_feature_stats
from pipeline.results import RunResult
from pipeline.runner import forecast_windows, prepare
from training.metrics import scrps_by_level
from training.trainer import Trainer, seed_everything

VARIANTS = ("auto", "t0", "t1", "t1a", "t1_hybrid", "t2", "t3")

# Best transformer variant + overrides per dataset when variant="auto".
AUTO_DATASET_VARIANT: dict[str, str] = {
    "wiki2": "t2",
}

DATASET_TRANSFORMER_OVERRIDES: dict[str, tuple[str, ...]] = {
    "wiki2": ("train.weight_decay=1e-3",),
}

# Default transformer hidden dim when a dataset preset sets cross_series_hidden=0.
DEFAULT_TRANSFORMER_HIDDEN: dict[str, int] = {
    "tourism_small": 16,
}


def resolve_run_config(
    dataset: str,
    variant: str = "t1",
    objective: str = "auto",
    n_flow_components: int | None = None,
    overrides: Sequence[str] = (),
) -> RunConfig:
    """Resolve `pi_hsvp_dsf` config with transformer variant overrides."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")

    resolved_variant = (
        AUTO_DATASET_VARIANT.get(dataset, "t1") if variant == "auto" else variant
    )
    explicit_keys = {opt.partition("=")[0] for opt in overrides}
    extra: list[str] = []
    if resolved_variant in ("t1", "t3") and "model.mixer" not in explicit_keys:
        extra.append("model.mixer=hier_reconcile_transformer")
    elif resolved_variant == "t1a" and "model.mixer" not in explicit_keys:
        extra.append("model.mixer=hier_self_transformer")
    elif resolved_variant == "t1_hybrid" and "model.mixer" not in explicit_keys:
        extra.append("model.mixer=hybrid_hier_transformer")
    if resolved_variant in ("t2", "t3") and "model.encoder" not in explicit_keys:
        extra.append("model.encoder=temporal_transformer")

    if resolved_variant == "t2" and dataset in DATASET_TRANSFORMER_OVERRIDES:
        for opt in DATASET_TRANSFORMER_OVERRIDES[dataset]:
            if opt.partition("=")[0] not in explicit_keys:
                extra.append(opt)

    config = resolve_dsf_config(
        dataset,
        objective=objective,
        n_flow_components=n_flow_components,
        overrides=[*extra, *overrides],
    )

    # Ensure transformer mixers are active if the dataset preset had hidden=0.
    if (
        resolved_variant in ("t1", "t1a", "t1_hybrid", "t3")
        and config.model.cross_series_hidden == 0
        and "model.cross_series_hidden" not in explicit_keys
    ):
        hidden = DEFAULT_TRANSFORMER_HIDDEN.get(dataset, 32)
        config = replace(
            config, model=replace(config.model, cross_series_hidden=hidden)
        )
    return config


def build_model(
    config: RunConfig,
    dataset: HierarchicalDataset,
    features: ExogenousFeatures,
    ec_config: ECConfig | None = None,
) -> TransformerPiHSVPDSFClover:
    """Instantiate `TransformerPiHSVPDSFClover` with data-implied dimensions."""
    dims = ModelDims(
        h=config.data.h,
        input_size=config.data.input_size,
        n_stat_features=features.n_static,
        n_futr_features=features.n_future,
        n_hist_features=features.n_hist,
        n_futr_shared=features.n_future_shared,
    )
    return TransformerPiHSVPDSFClover(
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
    """Train one seed of `TransformerPiHSVPDSFClover` and score all test windows."""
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
            f"{config.name} [transformer_dsf enc={config.model.encoder} "
            f"mix={config.model.mixer} obj={config.train.objective}]: "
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
    history = trainer.fit(batcher(split.train), val, checkpoint_dir=checkpoint_dir)

    test = batcher(split.test)

    def sample(m: TransformerPiHSVPDSFClover) -> np.ndarray:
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
        "encoder": model.config.encoder,
        "mixer": model.config.mixer,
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
