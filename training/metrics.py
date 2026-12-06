from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np


def quantile_grid(step: float = 0.01) -> np.ndarray:
    """Interior quantile grid, e.g. 0.01..0.99 for the default 1% grid."""
    return np.round(np.arange(step, 1.0, step), 10)


QUANTILES_1PCT = quantile_grid(0.01)


def crps_from_quantiles(
    y_true: np.ndarray,
    samples: np.ndarray,
    quantiles: Sequence[float] = QUANTILES_1PCT,
) -> np.ndarray:
    """Quantile-integral CRPS on a discrete grid; the default estimator.

    `y_true` is [n_series, h], `samples` [n_series, h, N]; returns [n_series, h].
    """
    q = np.asarray(quantiles, dtype=np.float64)
    q_hat = np.quantile(samples, q, axis=-1)  # [Q, n_series, h]
    delta = y_true[None, ...] - q_hat
    qc = q[:, None, None]
    pinball = np.maximum(qc * delta, (qc - 1.0) * delta)
    return 2.0 * pinball.mean(axis=0)


def crps_from_samples(y_true: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """Monte Carlo CRPS matching the training objective; returns [n_series, h]."""
    n = samples.shape[-1]
    if n < 2:
        raise ValueError(f"need at least 2 samples, got {n}")
    term1 = np.abs(samples - y_true[..., None]).mean(axis=-1)
    ordered = np.sort(samples, axis=-1)
    k = np.arange(1, n + 1, dtype=np.float64)
    term2 = 2.0 * (ordered * (2.0 * k - n - 1.0)).sum(axis=-1) / (n * (n - 1))
    return term1 - 0.5 * term2


def per_location_crps(
    y_true: np.ndarray,
    samples: np.ndarray,
    estimator: str = "quantile",
    quantile_step: float = 0.01,
) -> np.ndarray:
    """Dispatch to the quantile-integral or Monte Carlo estimator."""
    if estimator == "quantile":
        return crps_from_quantiles(y_true, samples, quantile_grid(quantile_step))
    if estimator == "mc":
        return crps_from_samples(y_true, samples)
    raise ValueError(f"unknown estimator {estimator!r}; expected 'quantile' or 'mc'")


def scrps(
    y_true: np.ndarray,
    samples: np.ndarray,
    mask: np.ndarray | None = None,
    estimator: str = "quantile",
    quantile_step: float = 0.01,
) -> float:
    """Scaled CRPS: a level's total CRPS divided by its total absolute target mass."""
    per_loc = per_location_crps(y_true, samples, estimator, quantile_step)
    if mask is None:
        mask = np.ones(y_true.shape[0], dtype=bool)
    mask = np.asarray(mask, dtype=bool)
    denominator = np.abs(y_true[mask]).sum()
    if denominator == 0:
        raise ValueError("sCRPS denominator is zero: the level has no target mass")
    return float(per_loc[mask].sum() / denominator)


def scrps_by_level(
    y_true: np.ndarray,
    samples: np.ndarray,
    level_slices: Mapping[str, tuple[int, int]],
    estimator: str = "quantile",
    quantile_step: float = 0.01,
) -> dict[str, float]:
    """sCRPS per level plus "Overall", the whole-hierarchy ratio rather than a mean."""
    per_loc = per_location_crps(y_true, samples, estimator, quantile_step)
    n_series = y_true.shape[0]

    def ratio(mask: np.ndarray) -> float:
        denominator = np.abs(y_true[mask]).sum()
        if denominator == 0:
            raise ValueError("sCRPS denominator is zero: the level has no target mass")
        return float(per_loc[mask].sum() / denominator)

    out = {"Overall": ratio(np.ones(n_series, dtype=bool))}
    for level, (start, stop) in level_slices.items():
        mask = np.zeros(n_series, dtype=bool)
        mask[start:stop] = True
        out[level] = ratio(mask)
    return out


# ---------------------------------------------------------------------------
# Extended evaluation: point accuracy, calibration, sharpness and joint scores.
# Every function takes `y_true` [n_series, T] and `samples` [n_series, T, N] in
# raw units, the layout `RunResult` stores.
# ---------------------------------------------------------------------------


def seasonal_naive_scale(history: np.ndarray, season: int) -> np.ndarray:
    """Per-series in-sample MAE of the seasonal-naive forecast; `history` [T, n_series].

    This is MASE's denominator. Series whose history never changes get NaN and are
    dropped by `mase`.
    """
    diffs = np.abs(history[season:] - history[:-season])
    scale = diffs.mean(axis=0)
    return np.where(scale > 0, scale, np.nan)


def mase(y_true: np.ndarray, samples: np.ndarray, scale: np.ndarray) -> float:
    """Mean absolute scaled error of the sample median, averaged over series."""
    median = np.median(samples, axis=-1)
    per_series = np.abs(y_true - median).mean(axis=1) / scale
    return float(np.nanmean(per_series))


def pinball(y_true: np.ndarray, samples: np.ndarray, q: float) -> float:
    """Quantile loss at level `q`, scaled like sCRPS (sum / total |y|)."""
    q_hat = np.quantile(samples, q, axis=-1)
    delta = y_true - q_hat
    loss = np.maximum(q * delta, (q - 1.0) * delta)
    return float(loss.sum() / max(np.abs(y_true).sum(), 1e-12))


def interval_metrics(
    y_true: np.ndarray, samples: np.ndarray, level: float
) -> dict[str, float]:
    """Coverage, scaled width and scaled Winkler score of the central interval.

    `level` is the nominal coverage, e.g. 0.8. Width and Winkler are divided by the
    total |y| so datasets of different size compare.
    """
    alpha = 1.0 - level
    lo = np.quantile(samples, alpha / 2, axis=-1)
    hi = np.quantile(samples, 1 - alpha / 2, axis=-1)
    inside = (y_true >= lo) & (y_true <= hi)
    width = hi - lo
    penalty = (2.0 / alpha) * (
        np.maximum(lo - y_true, 0.0) + np.maximum(y_true - hi, 0.0)
    )
    mass = max(np.abs(y_true).sum(), 1e-12)
    return {
        "coverage": float(inside.mean()),
        "width": float(width.sum() / mass),
        "winkler": float((width + penalty).sum() / mass),
    }


def pit_values(y_true: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """Randomized PIT of every observation; uniform on [0, 1] when calibrated."""
    below = (samples < y_true[..., None]).mean(axis=-1)
    equal = (samples == y_true[..., None]).mean(axis=-1)
    rng = np.random.default_rng(0)
    return (below + rng.uniform(size=below.shape) * equal).ravel()


def pit_deviation(y_true: np.ndarray, samples: np.ndarray, bins: int = 10) -> float:
    """Mean absolute gap between the PIT histogram and the flat one (0 = calibrated)."""
    pit = pit_values(y_true, samples)
    hist, _ = np.histogram(pit, bins=bins, range=(0.0, 1.0))
    freq = hist / max(hist.sum(), 1)
    return float(np.abs(freq - 1.0 / bins).mean() * bins)


def coherence_error(
    y_samples: np.ndarray, S: np.ndarray
) -> float:
    """Max relative gap between each sample's aggregates and S @ its bottom level."""
    n_bottom = S.shape[1]
    bottom = y_samples[-n_bottom:]
    implied = np.einsum("ij,jts->its", S, bottom)
    gap = np.abs(implied - y_samples).max()
    return float(gap / max(np.abs(y_samples).max(), 1e-12))


def extended_metrics(
    y_true: np.ndarray,
    samples: np.ndarray,
    history: np.ndarray,
    season: int,
    S: np.ndarray,
) -> dict[str, float]:
    """Every extended metric for one run, whole hierarchy pooled."""
    out = {
        "mase": mase(y_true, samples, seasonal_naive_scale(history, season)),
        "pinball_10": pinball(y_true, samples, 0.1),
        "pinball_50": pinball(y_true, samples, 0.5),
        "pinball_90": pinball(y_true, samples, 0.9),
        "pit_dev": pit_deviation(y_true, samples),
        "coherence_err": coherence_error(samples, S),
    }
    for level in (0.5, 0.8, 0.95):
        tag = int(round(level * 100))
        for key, value in interval_metrics(y_true, samples, level).items():
            out[f"{key}_{tag}"] = value
    return out
