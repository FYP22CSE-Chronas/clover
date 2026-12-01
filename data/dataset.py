from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class HierarchicalDataset:
    """A loaded hierarchy in raw units, with the aggregation matrix that defines it."""

    values: np.ndarray  # [T, Na+Nb]
    bottom: np.ndarray  # [T, Nb]
    S: np.ndarray  # [Na+Nb, Nb], S = [A; I]
    dates: pd.DatetimeIndex
    series_names: list[str]
    bottom_names: list[str]
    level_slices: dict[str, tuple[int, int]]

    @property
    def n_bottom(self) -> int:
        return self.bottom.shape[1]

    @property
    def n_series(self) -> int:
        return self.values.shape[1]

    @property
    def n_steps(self) -> int:
        return self.values.shape[0]

    def head(self, n_steps: int) -> HierarchicalDataset:
        """The first `n_steps` rows: the data as it stood at an earlier date."""
        if not 0 < n_steps <= self.n_steps:
            raise ValueError(f"n_steps must be in [1, {self.n_steps}], got {n_steps}")
        return replace(
            self,
            values=self.values[:n_steps],
            bottom=self.bottom[:n_steps],
            dates=self.dates[:n_steps],
        )


@dataclass(frozen=True)
class ExogenousFeatures:
    """Feature blocks built for a dataset; per-series futures stay in raw units."""

    static: np.ndarray | None = None  # [Nb, S]
    future_shared: np.ndarray | None = None  # [T, C1]
    future_series: np.ndarray | None = None  # [T, Nb, C2], raw units
    hist_series: np.ndarray | None = None  # [T, Nb, X], own units
    coint_beta: np.ndarray | None = None  # [Nb, R] cointegrating vectors, raw units
    static_names: list[str] = field(default_factory=list)
    future_names: list[str] = field(default_factory=list)
    hist_names: list[str] = field(default_factory=list)

    @property
    def n_static(self) -> int:
        return 0 if self.static is None else self.static.shape[1]

    @property
    def n_future_shared(self) -> int:
        """Calendar-style future channels, identical across series."""
        return 0 if self.future_shared is None else self.future_shared.shape[1]

    @property
    def n_future_series(self) -> int:
        """Per-series future channels; these are re-normalized per window."""
        return 0 if self.future_series is None else self.future_series.shape[2]

    @property
    def n_future(self) -> int:
        return self.n_future_shared + self.n_future_series

    @property
    def n_hist(self) -> int:
        """Per-series history-only channels; z-scored with training-row statistics."""
        return 0 if self.hist_series is None else self.hist_series.shape[2]
