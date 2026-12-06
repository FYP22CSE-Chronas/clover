from __future__ import annotations

from collections.abc import Mapping, Sequence
import time
from dataclasses import replace

import numpy as np
import torch

from config import EvalConfig, ModelDims, RunConfig
from data import build_features, build_split, load
from data.dataset import ExogenousFeatures, HierarchicalDataset
from data.features import check_anchor_lags
from data.windows import WindowSplit
from model.adaptive import adaptive_sample
from model.distribution import sample_coherent
from model.network import CLOVER
from model.normalization import denormalize_params
from pipeline.batching import WindowBatcher, hist_feature_stats
from pipeline.results import RunResult
from training.metrics import scrps_by_level
from training.trainer import Trainer, seed_everything


def prepare(
    config: RunConfig,
) -> tuple[HierarchicalDataset, ExogenousFeatures, WindowSplit]:
    """Load the dataset, split it into windows, then build features on the split.

    The split comes first so a fitted feature only ever sees the training span.
    `data.origin_offset` > 0 first drops that many final rows, so every split -- and
    the test origin -- moves back together (rolling-origin evaluation). A `block`
    split fixes its row counts, so its validation block absorbs the dropped rows;
    training data and the test size stay as configured.
    """
    check_anchor_lags(config.future_features, config.data.h)
    dataset = load(config.name, config.data)
    split_config = config.data.split
    offset = config.data.origin_offset
    if offset:
        dataset = dataset.head(dataset.n_steps - offset)
        if split_config.strategy == "block":
            assert split_config.val is not None
            if split_config.val <= offset:
                raise ValueError(
                    f"origin_offset {offset} leaves no validation rows in a block "
                    f"split with val={split_config.val}"
                )
            split_config = replace(split_config, val=split_config.val - offset)
    split = build_split(
        dataset.bottom, config.data.input_size, config.data.h, split_config
    )
    features = build_features(
        dataset,
        static=config.static_features,
        future=config.future_features,
        history=config.history_features,
        fit_end=split.train_end,
    )
    return dataset, features, split


def build_model(
    config: RunConfig, dataset: HierarchicalDataset, features: ExogenousFeatures
) -> CLOVER:
    """Instantiate CLOVER with the dimensions implied by the data and features."""
    dims = ModelDims(
        h=config.data.h,
        input_size=config.data.input_size,
        n_stat_features=features.n_static,
        n_futr_features=features.n_future,
        n_hist_features=features.n_hist,
    )
    return CLOVER(config.model, dims, dataset.S, coint_beta=features.coint_beta)


def run(
    config: RunConfig,
    seed: int = 0,
    device: str = "cpu",
    checkpoint_dir: str | None = None,
    verbose: bool = True,
) -> RunResult:
    """Train one seed end to end and score the test window."""
    seed_everything(seed)
    dataset, features, split = prepare(config)
    model = build_model(config, dataset, features)
    n_params = sum(p.numel() for p in model.parameters())
    if verbose:
        print(
            f"{config.name}: T={dataset.n_steps} Nb={dataset.n_bottom} "
            f"N={dataset.n_series} h={config.data.h} L={config.data.input_size} "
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

    train = batcher(split.train)
    if config.model.error_correction_init == "ols":
        warm_start_error_correction(model, train)
    trainer = Trainer(model, config.train, device=device, verbose=verbose)
    val = batcher(split.val)
    started = time.perf_counter()
    history = trainer.fit(train, val, checkpoint_dir=checkpoint_dir)
    train_seconds = time.perf_counter() - started

    test = batcher(split.test)

    def sample(m: CLOVER) -> np.ndarray:
        return forecast_windows(
            m, test, config.eval.num_samples, config.eval, dataset.level_slices
        )

    started = time.perf_counter()
    samples = sample(model)
    infer_seconds = time.perf_counter() - started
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

    extras = {"train_seconds": train_seconds, "infer_seconds": infer_seconds}
    if trainer.snapshots:
        # The headline score pools the selected snapshots; the best-validation
        # model's own score and the pool of every snapshot are kept for comparison.
        extras["single_scrps"] = score(samples)
        best = {k: v.clone() for k, v in model.state_dict().items()}
        per_snapshot = []
        for state in trainer.snapshots:
            model.load_state_dict(state)
            per_snapshot.append(sample(model))
        keep = trainer.select_snapshots(val, config.train.val_mc_samples)
        model.load_state_dict(best)
        extras["all_scrps"] = score(np.concatenate(per_snapshot, axis=-1))
        extras["snapshots_kept"] = [history.snapshot_steps[i] for i in keep]
        samples = np.concatenate([per_snapshot[i] for i in keep], axis=-1)
    return RunResult(
        dataset=config.name,
        seed=seed,
        scrps=score(samples),
        history=history,
        n_params=n_params,
        samples=samples,
        y_true=y_true,
        series_names=dataset.series_names,
        level_slices=dataset.level_slices,
        extras=extras,
    )


def ensemble_scrps(
    results: Sequence[RunResult],
    estimator: str = "quantile",
    quantile_step: float = 0.01,
) -> dict[str, float]:
    """sCRPS per level of the equal-weight mixture of several seeds' forecasts.

    Concatenating every seed's samples is an exact draw from the mixture. CRPS is
    convex in the forecast distribution, so the mixture scores no worse than the
    seeds' mean, up to estimator error.
    """
    if len(results) < 2:
        raise ValueError("an ensemble needs at least two runs")
    first = results[0]
    if any(r.samples is None or r.y_true is None for r in results):
        raise ValueError("every run must keep its test samples and targets")
    for r in results[1:]:
        if r.dataset != first.dataset or not np.array_equal(r.y_true, first.y_true):
            raise ValueError("runs score different test targets and cannot be pooled")
    pooled = np.concatenate([r.samples for r in results], axis=-1)
    return scrps_by_level(
        first.y_true,
        pooled,
        first.level_slices,
        estimator=estimator,
        quantile_step=quantile_step,
    )


@torch.no_grad()
def warm_start_error_correction(model: CLOVER, train: WindowBatcher) -> None:
    """Set the error-correction table to its least-squares estimate on the training
    windows: per (horizon, series), regress the normalized h-step change on the final
    value of each history channel. This is the linear VECM forecast adjustment the
    skip is meant to represent; training then refines it jointly with the network.
    """
    if model.error_correction is None:
        raise ValueError("the model has no error-correction skip to warm-start")
    batch = train.batch(list(range(train.n_windows)))
    windows = batch.windows
    if windows.hist_exog is None or windows.scale is None:
        raise ValueError("warm start needs history channels and the window scale")
    x = windows.hist_exog[:, :, -1, :]  # [W, X, Nb]
    target = (batch.target_bottom - windows.scale.loc) / windows.scale.scale
    change = target - windows.insample_y[:, -1:, :]  # [W, H, Nb]
    n_windows, n_channels, n_bottom = x.shape
    design = torch.cat([x, torch.ones(n_windows, 1, n_bottom, device=x.device)], 1)
    table = torch.zeros_like(model.error_correction)  # [H, Nb, X]
    for n in range(n_bottom):
        coef = torch.linalg.lstsq(design[:, :, n], change[:, :, n]).solution  # [X+1, H]
        table[:, n, :] = coef[:n_channels].T
    model.error_correction.copy_(table)


@torch.no_grad()
def forecast(
    model: CLOVER,
    batcher: WindowBatcher,
    num_samples: int,
    eval_config: EvalConfig | None = None,
    level_slices: Mapping[str, tuple[int, int]] | None = None,
    index: int = 0,
) -> np.ndarray:
    """Coherent predictive samples for one window of `batcher`, [Na+Nb, h, N].

    `eval_config.stratified` draws Latin hypercube noise; `eval_config.adaptive`
    lets `adaptive_sample` choose the sample count (checked per `level_slices`
    level) instead of `num_samples`.
    """
    model.eval()
    batch = batcher.batch([index])
    params = denormalize_params(model(batch.windows), batch.scale)
    stratified = eval_config is not None and eval_config.stratified
    if eval_config is not None and eval_config.adaptive:
        hierarchy = adaptive_sample(
            params,
            model.S,
            n_pilot=eval_config.adaptive_pilot,
            n_max=eval_config.adaptive_max,
            tol=eval_config.adaptive_tol,
            level_slices=level_slices,
            stratified=stratified,
        ).hierarchy
    else:
        hierarchy = sample_coherent(
            params, model.S, num_samples, stratified=stratified
        ).hierarchy
    return hierarchy.squeeze(0).permute(1, 0, 2).cpu().numpy()


def forecast_windows(
    model: CLOVER,
    batcher: WindowBatcher,
    num_samples: int,
    eval_config: EvalConfig | None = None,
    level_slices: Mapping[str, tuple[int, int]] | None = None,
) -> np.ndarray:
    """Samples for every window of `batcher`, concatenated in time: [Na+Nb, k*h, N].

    sCRPS is a ratio of sums, so scoring the concatenation pools the origins exactly.
    """
    return np.concatenate(
        [
            forecast(model, batcher, num_samples, eval_config, level_slices, index=i)
            for i in range(batcher.n_windows)
        ],
        axis=1,
    )
