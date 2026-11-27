"""The 2x2 placement design: {DSF, spline} x {idiosyncratic, copula}."""

from __future__ import annotations

import pytest
import torch

from contracts import (
    CopulaDSFParams,
    CopulaSplineParams,
    FlowParams,
    IdioSplineParams,
    ScaleStats,
)
from model.distribution import (
    _copula_draw,
    _dsf_transform,
    _rational_quadratic_spline,
    sample_coherent,
    sample_copula_dsf_factor_model,
    sample_idio_spline_factor_model,
)
from model.heads import HEADS
from model.normalization import denormalize_params

B, H, NB, K, KF, BINS = 2, 3, 4, 2, 5, 6


def _flow(cls=FlowParams):
    torch.manual_seed(0)
    w = torch.softmax(torch.randn(B, H, NB, KF), -1)
    return cls(
        mu=torch.randn(B, H, NB),
        sigma=torch.rand(B, H, NB) + 0.5,
        flow_w=w,
        flow_a=torch.rand(B, H, NB, KF) + 0.1,
        flow_b=torch.randn(B, H, NB, KF),
        F=torch.randn(B, H, NB, K),
    )


def _spline(cls=CopulaSplineParams):
    torch.manual_seed(1)
    return cls(
        mu=torch.randn(B, H, NB),
        sigma=torch.rand(B, H, NB) + 0.5,
        spline_w=torch.softmax(torch.randn(B, H, NB, BINS), -1),
        spline_h=torch.softmax(torch.randn(B, H, NB, BINS), -1),
        spline_d=torch.rand(B, H, NB, BINS - 1) + 0.2,
        F=torch.randn(B, H, NB, K),
    )


def test_copula_dsf_is_a_monotone_map_of_the_correlated_draw() -> None:
    """Same noise in, so ranks across samples match the Gaussian copula draw."""
    p = _flow(CopulaDSFParams)
    draws = sample_copula_dsf_factor_model(p, 200, torch.Generator().manual_seed(3))
    kw = {
        "device": None,
        "dtype": p.mu.dtype,
        "generator": torch.Generator().manual_seed(3),
    }
    g = _copula_draw(p.F, p.mu.shape[:-1], NB, 200, kw)
    expected = p.mu.unsqueeze(-1) + p.sigma.unsqueeze(-1) * _dsf_transform(
        g, p.flow_w, p.flow_a, p.flow_b
    )
    torch.testing.assert_close(draws, expected)
    assert (draws.argsort(-1) == g.argsort(-1)).all()


def test_idio_spline_adds_the_gaussian_factor_term_after_the_warp() -> None:
    p = _spline(IdioSplineParams)
    gen = torch.Generator().manual_seed(4)
    draws = sample_idio_spline_factor_model(p, 100, gen)
    gen = torch.Generator().manual_seed(4)
    z = torch.randn(B, H, NB, 100, generator=gen)
    eps = torch.randn(B, H, K, 100, generator=gen)
    t = _rational_quadratic_spline(z, p.spline_w, p.spline_h, p.spline_d, 4.0)
    expected = (
        p.mu.unsqueeze(-1)
        + p.sigma.unsqueeze(-1) * t
        + torch.einsum("...bk,...kn->...bn", p.F, eps)
    )
    torch.testing.assert_close(draws, expected)


@pytest.mark.parametrize(
    ("params", "base"),
    [
        (_flow(CopulaDSFParams), FlowParams),
        (_spline(IdioSplineParams), CopulaSplineParams),
    ],
)
def test_denormalization_keeps_the_placement_type(params, base) -> None:
    stats = ScaleStats(loc=torch.full((B, 1, NB), 3.0), scale=torch.full((B, 1, NB), 2.0))
    out = denormalize_params(params, stats)
    assert type(out) is type(params) and isinstance(out, base)
    torch.testing.assert_close(out.mu, params.mu * 2.0 + 3.0)
    torch.testing.assert_close(out.F, params.F * 2.0)


@pytest.mark.parametrize(
    ("params", "sampler"),
    [
        (_flow(CopulaDSFParams), sample_copula_dsf_factor_model),
        (_spline(IdioSplineParams), sample_idio_spline_factor_model),
    ],
)
def test_sample_coherent_dispatches_on_the_placement_type(params, sampler) -> None:
    S = torch.cat([torch.ones(1, NB), torch.eye(NB)])
    out = sample_coherent(params, S, 50, generator=torch.Generator().manual_seed(5))
    torch.testing.assert_close(
        out.bottom, sampler(params, 50, torch.Generator().manual_seed(5))
    )


@pytest.mark.parametrize(
    ("placed", "original"),
    [("copula_dsf", "normalizing_flow"), ("idio_spline", "copula_spline")],
)
def test_placement_heads_differ_only_in_type(placed: str, original: str) -> None:
    torch.manual_seed(0)
    a = HEADS.create(placed, in_dim=7, n_factors=K)
    torch.manual_seed(0)
    b = HEADS.create(original, in_dim=7, n_factors=K)
    x = torch.randn(B, NB, H, 7)
    pa, pb = a(x), b(x)
    assert sum(p.numel() for p in a.parameters()) == sum(
        p.numel() for p in b.parameters()
    )
    assert type(pa) is not type(pb) and isinstance(pa, type(pb))
    torch.testing.assert_close(pa.mu, pb.mu)
