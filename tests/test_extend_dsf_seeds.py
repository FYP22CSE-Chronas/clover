from unittest.mock import patch

import pytest
import torch

from contracts import FlowParams
from model import distribution
from scripts.extend_dsf_seeds import (
    DATASETS,
    ROLES,
    bounded_transform,
    final_records,
    fits_resources,
    jobs_for,
)


def test_extension_reuses_five_final_seeds_and_adds_exactly_seven():
    cached = {(ds, role, seed) for ds in DATASETS for role in ROLES for seed in range(5)}
    jobs = jobs_for({"seeds": list(range(12))}, cached)
    assert len(jobs) == 98 and len(set(jobs)) == 98
    assert all(seed in range(5, 12) for _, _, seed in jobs)
    assert all(
        (ds, role, seed) in jobs for ds in DATASETS for role in ROLES for seed in (10, 11)
    )


def test_historical_selection_seeds_are_not_imported_as_final_results():
    records = [
        dict(dataset="wiki2", stage="screen", offset=14, seed=10),
        dict(dataset="wiki2", stage="confirm", offset=21, seed=11),
        dict(dataset="wiki2", stage="final", offset=0, seed=0),
        dict(dataset="wiki2", stage="final", offset=7, seed=1),
    ]
    assert final_records(records, "wiki2") == [records[2]]


def test_scheduler_accounts_for_police_threads_and_memory():
    active = [("police", "before", 5), ("police", "after", 5)]
    large = ("tourism_large", "before", 5)
    assert fits_resources(large, active, memory_mb=2300, cpu_threads=6)
    assert not fits_resources(large, active, memory_mb=2299, cpu_threads=6)
    assert not fits_resources(large, active, memory_mb=2300, cpu_threads=4)
    assert not fits_resources(("prison", "after", 5), active + [large], 2300, 6)


@pytest.mark.parametrize("stratified", [False, True])
def test_blocking_preserves_samples_and_generator_state(stratified):
    torch.manual_seed(81)
    params = FlowParams(
        mu=torch.randn(1, 2, 4),
        sigma=torch.ones(1, 2, 4),
        flow_w=torch.softmax(torch.randn(1, 2, 4, 8), -1),
        flow_a=torch.rand(1, 2, 4, 8) + 0.1,
        flow_b=torch.randn(1, 2, 4, 8),
        F=torch.randn(1, 2, 4, 3) * 0.1,
    )
    g1 = torch.Generator().manual_seed(91)
    g2 = torch.Generator().manual_seed(91)
    with torch.no_grad():
        expected = distribution.sample_flow_factor_model(params, 257, g1, stratified)
        blocked = bounded_transform(distribution._dsf_transform, component_limit=1)
        with patch.object(distribution, "_dsf_transform", blocked):
            actual = distribution.sample_flow_factor_model(params, 257, g2, stratified)
    assert torch.equal(expected, actual)
    assert torch.equal(g1.get_state(), g2.get_state())


def test_gradient_enabled_training_keeps_the_original_transform():
    x = torch.randn(1, 2, 4, 257, requires_grad=True)
    w = torch.softmax(torch.randn(1, 2, 4, 8), -1)
    a = torch.rand(1, 2, 4, 8) + 0.1
    b = torch.randn(1, 2, 4, 8)
    sizes = []

    def observed(*args):
        sizes.append(args[0].shape[-1])
        return distribution._dsf_transform(*args)

    bounded_transform(observed, component_limit=1)(x, w, a, b).sum().backward()
    assert sizes == [257]
    assert x.grad is not None and torch.isfinite(x.grad).all()
