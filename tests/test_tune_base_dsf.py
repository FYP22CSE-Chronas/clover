import pytest

from pipeline.runner import prepare
from scripts.tune_base_dsf import (
    AVAILABLE_DATASETS,
    candidates,
    historical_jobs,
    rank_variants,
    resolve,
    selection_split,
)


def test_traffic_search_cannot_score_reserved_test_days():
    _, _, official = prepare(resolve("traffic", "baseline"))
    tuned = selection_split("traffic", official, "screen")
    indices = tuned.target_indices()
    assert tuned.train_end == official.train_end == 120
    assert indices["val"] == set(range(120, 200))
    assert indices["test"] == set(range(200, 240))
    assert not indices["test"] & set(range(240, 267))
    assert selection_split("traffic", official, "final") is official


@pytest.mark.parametrize("dataset", ["wiki2", "labour", "tourism_small", "tourism_large"])
def test_historical_selection_precedes_final_validation_and_test(dataset):
    _, _, official = prepare(resolve(dataset, "baseline"))
    reserved = official.target_indices()
    for stage in ("screen", "confirm"):
        for job in historical_jobs(stage, {dataset: ["baseline"]}):
            _, _, split = prepare(resolve(dataset, "baseline", job["offset"]))
            assert not split.target_indices()["test"] & (
                reserved["val"] | reserved["test"]
            )
            assert job["seed"] not in range(5)


def test_candidate_configs_keep_dsf_and_equal_forecast_budgets():
    for dataset in AVAILABLE_DATASETS:
        for variant in candidates(dataset):
            config = resolve(dataset, variant)
            prepare(config)
            assert config.model.head == "normalizing_flow"
            assert config.train.objective == "crps"
            assert config.eval.num_samples * max(1, config.train.snapshot_count) == 1000
            assert not config.model.error_correction_skip


def test_selection_ranking_excludes_final_test_scores():
    records = [
        dict(dataset="wiki2", stage="screen", variant="baseline", scrps={"Overall": 0.2}),
        dict(dataset="wiki2", stage="screen", variant="compact", scrps={"Overall": 0.3}),
        dict(dataset="wiki2", stage="final", variant="compact", scrps={"Overall": 0.01}),
    ]
    assert rank_variants(records, "wiki2", ("screen", "confirm")) == [
        (0.2, "baseline"),
        (0.3, "compact"),
    ]
