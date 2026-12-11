from __future__ import annotations

from collections.abc import Sequence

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

# Match Exp 04's objective split: energy on longer/dense series, crps on short or
# scale-heterogeneous series.
DATASET_DEFAULT_OBJECTIVES: dict[str, str] = {
    "traffic": "energy",
    "prison": "energy",
    "sim_groups": "energy",
    "labour": "energy",
    "sim_labour": "energy",
    "aus_retail": "crps",
    "us_deaths": "crps",
    "tourism_small": "crps",
    "police": "crps",
}


def default_objective(dataset: str) -> str:
    """Return the recommended training objective (`energy` or `crps`) for `dataset`."""
    return DATASET_DEFAULT_OBJECTIVES.get(dataset, "energy")


def resolve_run_config(
    dataset: str,
    objective: str = "auto",
    n_flow_components: int | None = None,
    overrides: Sequence[str] = (),
) -> RunConfig:
    """Load `dataset` config with DSF head and resolved training objective."""
    opts = list(overrides)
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
    return load_config(dataset, overrides=opts)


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
