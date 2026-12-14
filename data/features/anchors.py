from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

from config import FeatureSpec
from data.dataset import HierarchicalDataset
from data.features.base import FeatureBlock, register_feature

ANCHOR_FEATURE = "seasonal_naive_anchor"
WEEKDAY_MEAN_FEATURE = "weekday_mean_anchor"


@register_feature(ANCHOR_FEATURE)
def seasonal_naive_anchor(
    dataset: HierarchicalDataset, lags: Sequence[int]
) -> FeatureBlock:
    """[T, Nb, len(lags)] lagged values, back-filled with each first observation.

    Raw units on purpose: the pipeline re-normalizes these channels with the window's
    own (loc, scale) so anchor and target share a scale.
    """
    if not lags:
        raise ValueError("seasonal_naive_anchor needs at least one lag")
    values = dataset.bottom
    n_steps = values.shape[0]
    out = np.zeros((n_steps, values.shape[1], len(lags)), dtype=np.float32)
    for k, lag in enumerate(lags):
        if lag < 1:
            raise ValueError(f"anchor lag must be >= 1, got {lag}")
        if lag >= n_steps:
            raise ValueError(f"anchor lag {lag} exceeds the series length {n_steps}")
        out[lag:, :, k] = values[: n_steps - lag]
        out[:lag, :, k] = values[0]  # back-fill, never zero-fill
    return FeatureBlock(
        kind="future_series", values=out, names=[f"anchor_lag{lag}" for lag in lags]
    )


@register_feature(WEEKDAY_MEAN_FEATURE)
def weekday_mean_anchor(
    dataset: HierarchicalDataset, windows: Sequence[int], residual_window: int = 0
) -> FeatureBlock:
    """Average the last k observations of the target weekday for one-step forecasts.

    The calendar may skip dates. Use available matches during warm-up, then
    fall back to the previous observation if this weekday has no history yet.
    Optionally add the mean of recent, already observed weekday forecast errors.
    """
    if not windows or any(type(k) is not int or k < 1 for k in windows):
        raise ValueError("weekday_mean_anchor needs positive integer windows")
    if type(residual_window) is not int or residual_window < 0:
        raise ValueError("residual_window must be a non-negative integer")
    values = dataset.bottom
    out = np.zeros((*values.shape, len(windows)), dtype=np.float32)
    history: list[list[int]] = [[] for _ in range(7)]
    for t, weekday in enumerate(dataset.dates.dayofweek):
        previous = history[weekday]
        for i, k in enumerate(windows):
            if previous:
                out[t, :, i] = values[previous[-k:]].mean(axis=0)
            elif t:
                out[t, :, i] = values[t - 1]
        previous.append(t)
    names = [f"weekday_mean_{k}" for k in windows]
    if residual_window:
        errors = values[:, :, None] - out
        for t in range(2, len(values)):
            # Row zero has no prior forecast. Row t is still unknown at origin t.
            out[t] += errors[max(1, t - residual_window) : t].mean(axis=0)
        names = [f"{name}_residual_{residual_window}" for name in names]
    return FeatureBlock(kind="future_series", values=out, names=names)


def check_anchor_lags(future_specs: Iterable[FeatureSpec], h: int) -> None:
    """Reject anchors whose lag is shorter than the horizon.

    Over the horizon the model sees `values[t-lag : t+h-lag]`, so `lag < h` feeds it
    `h - lag` true future observations.
    """
    for spec in future_specs:
        if spec.type == WEEKDAY_MEAN_FEATURE and h != 1:
            raise ValueError("weekday_mean_anchor requires a one-step horizon (h=1)")
        if spec.type != ANCHOR_FEATURE:
            continue
        bad = sorted(lag for lag in spec.params.get("lags", ()) if lag < h)
        if bad:
            raise ValueError(
                f"seasonal_naive_anchor lag(s) {bad} are shorter than the horizon "
                f"h={h}, leaking {h - min(bad)} true target step(s); use lags >= {h}"
            )
