from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from contracts import CopulaSplineParams, FactorParams
from model import distribution
from model.heads import CopulaSplineHead
from pipeline.runner import run
from scripts import compare_base_copula_spline as comparison
from scripts.compare_base_copula_spline import bounded_spline, jobs_for
from tests.test_smoke import QUICK, quick


def params():
    torch.manual_seed(17)
    return CopulaSplineParams(
        mu=torch.zeros(1, 2, 4),
        sigma=torch.ones(1, 2, 4),
        F=torch.randn(1, 2, 4, 3) * 0.3,
        spline_w=torch.softmax(torch.randn(1, 2, 4, 8), -1),
        spline_h=torch.softmax(torch.randn(1, 2, 4, 8), -1),
        spline_d=torch.rand(1, 2, 4, 7) + 0.3,
    )


@pytest.mark.parametrize("stratified", [False, True])
def test_copula_draws_reproduce_and_preserve_gaussian_ranks(stratified):
    p = params()
    g1 = torch.Generator().manual_seed(29)
    g2 = torch.Generator().manual_seed(29)
    expected = distribution.sample_factor_model(
        FactorParams(p.mu, p.sigma, p.F), 127, g1, stratified=stratified
    )
    actual = distribution.sample_copula_spline_factor_model(
        p, 127, g2, stratified=stratified
    )
    assert torch.equal(g1.get_state(), g2.get_state())
    assert torch.equal(expected.argsort(-1), actual.argsort(-1))
    again = distribution.sample_copula_spline_factor_model(
        p, 127, torch.Generator().manual_seed(29), stratified=stratified
    )
    assert torch.equal(actual, again)


def test_iid_sampling_matches_original_algorithm_bitwise():
    p = params()
    gen = torch.Generator().manual_seed(53)
    z = torch.randn(1, 2, 4, 73, generator=gen)
    eps = torch.randn(1, 2, 3, 73, generator=gen)
    g = z + torch.einsum("...bk,...kn->...bn", p.F, eps)
    x = g / (1.0 + p.F.square().sum(-1)).sqrt().unsqueeze(-1)
    expected = p.mu.unsqueeze(-1) + p.sigma.unsqueeze(-1) * (
        distribution._rational_quadratic_spline(
            x, p.spline_w, p.spline_h, p.spline_d, 4.0
        )
    )
    actual = distribution.sample_copula_spline_factor_model(
        p, 73, torch.Generator().manual_seed(53)
    )
    assert torch.equal(expected, actual)


def test_identity_spline_with_zero_factors_keeps_normal_strata():
    p = params()
    p = replace(
        p,
        F=torch.zeros_like(p.F),
        spline_w=torch.full_like(p.spline_w, 1 / 8),
        spline_h=torch.full_like(p.spline_h, 1 / 8),
        spline_d=torch.ones_like(p.spline_d),
    )
    y = distribution.sample_copula_spline_factor_model(p, 32, stratified=True)
    strata = (torch.special.ndtr(y) * 32).floor().sort(-1).values
    assert torch.equal(strata, torch.arange(32).expand_as(strata))


def test_stratified_dispatch_is_coherent_and_keeps_gradients(S):
    torch.manual_seed(43)
    head = CopulaSplineHead(in_dim=5, n_factors=3)
    p = head(torch.randn(1, 4, 2, 5))
    draws = distribution.sample_coherent(p, torch.tensor(S), 32, stratified=True)
    assert torch.allclose(
        draws.hierarchy,
        torch.einsum("ij,bhjn->bhin", torch.tensor(S), draws.bottom.relu()),
    )
    draws.hierarchy.square().mean().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters()
    )


def test_stratified_copula_trains_and_evaluates_end_to_end():
    cfg = quick("tourism_small")
    cfg = replace(
        cfg,
        model=replace(cfg.model, head="copula_spline"),
        train=replace(cfg.train, train_stratified=True),
        eval=replace(cfg.eval, stratified=True),
    )
    result = run(cfg, seed=0, verbose=False)
    assert result.history.steps_run == QUICK["max_steps"]
    assert result.samples.shape[-1] == cfg.eval.num_samples
    assert all(np.isfinite(v) for v in result.scrps.values())


@pytest.mark.parametrize("stratified", [False, True])
def test_blocked_spline_preserves_samples_and_random_state(stratified):
    p = params()
    g1 = torch.Generator().manual_seed(93)
    g2 = torch.Generator().manual_seed(93)
    with torch.no_grad():
        expected = distribution.sample_copula_spline_factor_model(
            p, 257, g1, stratified=stratified
        )
        with patch.object(
            distribution,
            "_rational_quadratic_spline",
            bounded_spline(distribution._rational_quadratic_spline, element_limit=1),
        ):
            actual = distribution.sample_copula_spline_factor_model(
                p, 257, g2, stratified=stratified
            )
    assert torch.equal(expected, actual)
    assert torch.equal(g1.get_state(), g2.get_state())


def test_blocking_leaves_gradient_enabled_training_unchanged():
    p = params()
    x = torch.randn(1, 2, 4, 257, requires_grad=True)
    original = distribution._rational_quadratic_spline
    with patch.object(distribution, "_rational_quadratic_spline", wraps=original) as spy:
        y = bounded_spline(spy, element_limit=1)(
            x, p.spline_w, p.spline_h, p.spline_d, 4.0
        )
    assert spy.call_count == 1 and spy.call_args.args[0].shape[-1] == 257
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_comparison_needs_144_new_fits_after_gaussian_cache():
    cached = {(ds, "before", s) for ds in ("prison", "police") for s in range(12)}
    jobs = jobs_for({"seeds": list(range(12))}, cached)
    assert len(jobs) == len(set(jobs)) == 144
    assert {("police", "after", s) for s in range(12)} <= set(jobs)
    assert not cached.intersection(jobs)


@pytest.mark.parametrize("change", ["wrong_head", "changed_training"])
def test_plan_rejects_wrong_head_or_other_configuration_changes(change):
    base = {"model": {"head": "factor_model"}, "train": {"max_steps": 2000}}
    candidate = {"model": {"head": "copula_spline"}, "train": {"max_steps": 2000}}
    if change == "wrong_head":
        candidate["model"]["head"] = "factor_model"
    else:
        candidate["train"]["max_steps"] = 1000
    plan = dict(
        runner_sha256=comparison.digest(comparison.Path(comparison.__file__)),
        environment_overrides=comparison.environment_overrides(),
        models={"dataset": {"before": {"config": base}, "after": {"config": candidate}}},
        source_sha256={},
        data_sha256={},
        cached_records=[],
    )
    with pytest.raises(ValueError, match="head|configurations"):
        comparison.verify_plan(plan)
