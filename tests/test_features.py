from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from config import FeatureSpec
from data.dataset import HierarchicalDataset
from data.features import FEATURE_REGISTRY, build_features, check_anchor_lags


def spec(kind: str, **params) -> FeatureSpec:
    return FeatureSpec(type=kind, params=params)


def test_quarter_dummies_are_one_hot(dataset: HierarchicalDataset) -> None:
    features = build_features(dataset, future=[spec("quarter_dummies")])
    block = features.future_shared
    assert block.shape == (dataset.n_steps, 4)
    np.testing.assert_array_equal(block.sum(axis=1), np.ones(dataset.n_steps))


def test_grouped_static_dummies_read_categories_off_the_data(
    dataset: HierarchicalDataset,
) -> None:
    features = build_features(
        dataset, static=[spec("grouped_static_dummies", keys=["state"], sep="-")]
    )
    assert features.static.shape == (dataset.n_bottom, 2)  # "a" and "b"
    assert features.static_names == ["state_a", "state_b"]


def test_identity_dummies_are_the_identity(dataset: HierarchicalDataset) -> None:
    features = build_features(dataset, static=[spec("identity_dummies")])
    np.testing.assert_array_equal(features.static, np.eye(dataset.n_bottom))


def test_anchor_is_a_lagged_copy_in_raw_units(dataset: HierarchicalDataset) -> None:
    features = build_features(dataset, future=[spec("seasonal_naive_anchor", lags=[4])])
    anchor = features.future_series[..., 0]
    np.testing.assert_allclose(anchor[4:], dataset.bottom[:-4], rtol=1e-6)
    # Back-filled, never zero-filled.
    np.testing.assert_allclose(anchor[:4], np.tile(dataset.bottom[0], (4, 1)), rtol=1e-6)


def test_future_blocks_are_ordered_shared_then_series(
    dataset: HierarchicalDataset,
) -> None:
    features = build_features(
        dataset,
        future=[spec("quarter_dummies"), spec("seasonal_naive_anchor", lags=[4])],
    )
    assert features.n_future_shared == 4
    assert features.n_future_series == 1
    assert features.future_names == [
        "quarter_0",
        "quarter_1",
        "quarter_2",
        "quarter_3",
        "anchor_lag4",
    ]


def test_anchor_leakage_guard_rejects_short_lags() -> None:
    with pytest.raises(ValueError, match="shorter than the horizon"):
        check_anchor_lags([spec("seasonal_naive_anchor", lags=[2])], h=4)


def test_anchor_leakage_guard_allows_lag_equal_to_h() -> None:
    check_anchor_lags([spec("seasonal_naive_anchor", lags=[4, 8])], h=4)


def test_weekday_anchor_uses_past_matches_across_gaps(
    dataset: HierarchicalDataset,
) -> None:
    # A missing Tuesday moves the next Monday to row 6 instead of row 7.
    dates = pd.date_range("2024-01-01", periods=dataset.n_steps + 1).delete(1)
    daily = replace(dataset, dates=dates)
    future = [
        spec("weekday_mean_anchor", windows=[1, 2]),
        spec("weekday_mean_anchor", windows=[2], residual_window=3),
        spec("weekday_mean_anchor", windows=[2], residual_window=1),
    ]
    anchor = build_features(daily, future=future).future_series
    np.testing.assert_array_equal(anchor[1, :, 0], daily.bottom[0])
    np.testing.assert_array_equal(anchor[6, :, 1], daily.bottom[0])
    np.testing.assert_array_equal(anchor[13, :, 0], daily.bottom[6])
    np.testing.assert_allclose(anchor[20, :, 1], daily.bottom[[6, 13]].mean(axis=0))
    errors = daily.bottom[17:20] - anchor[17:20, :, 1]
    np.testing.assert_allclose(anchor[20, :, 2], anchor[20, :, 1] + errors.mean(axis=0))
    np.testing.assert_allclose(anchor[20, :, 3], anchor[20, :, 1] + errors[-1])

    changed = daily.bottom.copy()
    changed[20:] = 0
    altered = build_features(replace(daily, bottom=changed), future=future)
    np.testing.assert_array_equal(altered.future_series[:21], anchor[:21])


def test_weekday_anchor_rejects_multi_step_horizons() -> None:
    future = [spec("weekday_mean_anchor", windows=[4])]
    check_anchor_lags(future, h=1)
    with pytest.raises(ValueError, match="one-step"):
        check_anchor_lags(future, h=2)


@pytest.mark.parametrize(
    "params",
    [{"windows": []}, {"windows": [0]}, {"windows": [2], "residual_window": -1}],
)
def test_weekday_anchor_rejects_invalid_windows(
    dataset: HierarchicalDataset, params: dict
) -> None:
    with pytest.raises(ValueError, match="integer"):
        build_features(dataset, future=[spec("weekday_mean_anchor", **params)])


def test_static_builder_rejected_in_the_future_section(
    dataset: HierarchicalDataset,
) -> None:
    with pytest.raises(ValueError, match="do not belong here"):
        build_features(dataset, future=[spec("identity_dummies")])


def test_unknown_feature_lists_alternatives(dataset: HierarchicalDataset) -> None:
    with pytest.raises(KeyError, match="available"):
        build_features(dataset, static=[spec("nope")])


def test_registry_contains_every_shipped_builder() -> None:
    assert set(FEATURE_REGISTRY) >= {
        "dayofweek_dummies",
        "equilibrium_error",
        "grouped_static_dummies",
        "identity_dummies",
        "month_dummies",
        "quarter_dummies",
        "saturday_proximity",
        "seasonal_naive_anchor",
        "tourism_large_static_dummies",
        "weekend_indicator",
    }
