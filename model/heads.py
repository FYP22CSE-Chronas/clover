from __future__ import annotations

from dataclasses import fields

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from contracts import (
    CopulaDSFParams,
    CopulaFlowParams,
    CopulaSplineParams,
    DDSFParams,
    FactorParams,
    FlowParams,
    GMMParams,
    IdioSplineParams,
    SkewTParams,
)
from model.blocks import MLPBlock
from registry import Registry

HEADS: Registry[nn.Module] = Registry("head")


@HEADS.register("factor_model")
class FactorModelHead(nn.Module):
    """Emits 2 + K values per (series, horizon): mu, raw sigma, and K loadings."""

    def __init__(
        self,
        in_dim: int,
        n_factors: int,
        sigma_activation: str = "softplus",
        sigma_eps: float = 1e-3,
    ) -> None:
        super().__init__()
        self.n_factors = n_factors
        self.sigma_activation = sigma_activation
        self.sigma_eps = sigma_eps
        self.proj = MLPBlock(in_dim, 2 + n_factors)

    def forward(self, z: Tensor) -> FactorParams:
        """[B, Nb, H, D] -> mu/sigma [B, H, Nb] and loadings [B, H, Nb, K]."""
        params = self.proj(z)
        mu = params[..., 0].permute(0, 2, 1)
        sigma_raw = params[..., 1].permute(0, 2, 1)
        loadings = params[..., 2:].permute(0, 2, 1, 3)
        return FactorParams(mu=mu, sigma=self._sigma(sigma_raw), F=loadings)

    def _sigma(self, sigma_raw: Tensor) -> Tensor:
        """Positivity constraint on the predicted scale."""
        if self.sigma_activation == "softplus":
            return F.softplus(sigma_raw) + self.sigma_eps
        return torch.exp(sigma_raw.clamp(max=20.0)) + self.sigma_eps


@HEADS.register("skew_t")
class SkewTHead(nn.Module):
    """Emits 4 + K values per (series, horizon): mu, raw sigma, raw nu, lam, loadings."""

    def __init__(
        self,
        in_dim: int,
        n_factors: int,
        sigma_activation: str = "softplus",
        sigma_eps: float = 1e-3,
        nu_floor: float = 2.0,
    ) -> None:
        super().__init__()
        self.n_factors = n_factors
        self.sigma_activation = sigma_activation
        self.sigma_eps = sigma_eps
        self.nu_floor = nu_floor
        self.proj = MLPBlock(in_dim, 4 + n_factors)

    def forward(self, z: Tensor) -> SkewTParams:
        """[B, Nb, H, D] -> mu/sigma/nu/lam [B, H, Nb] and loadings [B, H, Nb, K]."""
        params = self.proj(z)
        mu = params[..., 0].permute(0, 2, 1)
        sigma_raw = params[..., 1].permute(0, 2, 1)
        nu_raw = params[..., 2].permute(0, 2, 1)
        lam = params[..., 3].permute(0, 2, 1)
        loadings = params[..., 4:].permute(0, 2, 1, 3)
        return SkewTParams(
            mu=mu,
            sigma=self._sigma(sigma_raw),
            nu=self._nu(nu_raw),
            lam=lam,
            F=loadings,
        )

    def _sigma(self, sigma_raw: Tensor) -> Tensor:
        """Positivity constraint on the predicted scale."""
        if self.sigma_activation == "softplus":
            return F.softplus(sigma_raw) + self.sigma_eps
        return torch.exp(sigma_raw.clamp(max=20.0)) + self.sigma_eps

    def _nu(self, nu_raw: Tensor) -> Tensor:
        """Floor the degrees of freedom above `nu_floor` so variance stays finite."""
        return F.softplus(nu_raw) + self.nu_floor


def _flow_shape(
    w_raw: Tensor, a_raw: Tensor, b: Tensor, a_floor: float
) -> tuple[Tensor, Tensor, Tensor]:
    """Activate a deep-sigmoidal-flow unit's raw weight/slope into a valid one.

    `w = softmax(w_raw)` is a convex combination; `a = softplus(a_raw) + a_floor`
    keeps every unit's slope bounded away from 0, the way `nu_floor` keeps a skew-t's
    degrees of freedom away from the region where gradients vanish. `b` needs no
    activation, exactly like a skew-t's `lam`.
    """
    return torch.softmax(w_raw, dim=-1), F.softplus(a_raw) + a_floor, b


@HEADS.register("normalizing_flow")
class NormalizingFlowHead(nn.Module):
    """Emits 2 + 3*K_flow + K values per (series, horizon): mu, raw sigma, K_flow
    deep-sigmoidal-flow units (raw weight/slope/shift each), and K loadings.

    Replaces the fixed skew-t/Gaussian innovation shape with a learned one: the
    K_flow sigmoid units let `sample_flow_factor_model` warp a standard normal into
    whatever skew, tail weight or (with enough units) multimodality the residuals
    actually show, while keeping the same mu/sigma/F factor structure -- and so the
    same coherence and denormalization machinery -- as every other head.
    """

    def __init__(
        self,
        in_dim: int,
        n_factors: int,
        sigma_activation: str = "softplus",
        sigma_eps: float = 1e-3,
        n_flow_components: int = 8,
        a_floor: float = 0.1,
        near_identity_init: bool = False,
    ) -> None:
        super().__init__()
        if n_flow_components < 1:
            raise ValueError(f"n_flow_components must be >= 1, got {n_flow_components}")
        self.n_factors = n_factors
        self.sigma_activation = sigma_activation
        self.sigma_eps = sigma_eps
        self.n_flow_components = n_flow_components
        self.a_floor = a_floor
        self.proj = MLPBlock(in_dim, 2 + 3 * n_flow_components + n_factors)
        if near_identity_init:
            if not 0.0 <= a_floor < 1.0:
                raise ValueError(
                    "near-identity flow initialization requires 0 <= a_floor < 1"
                )
            k = n_flow_components
            linear = self.proj.net[-1]
            unit_slope = torch.tensor(1.0 - a_floor)
            raw_slope = torch.expm1(unit_slope).log().item()
            # Small distinct perturbations keep the sigmoid units trainable
            # while starting the innovation close to a standard normal.
            with torch.no_grad():
                linear.weight[2 : 2 + 3 * k].mul_(0.05)
                linear.bias[2 : 2 + 3 * k].mul_(0.05)
                linear.bias[2 + k : 2 + 2 * k].add_(raw_slope)

    def forward(self, z: Tensor) -> FlowParams:
        """[B, Nb, H, D] -> mu/sigma [B, H, Nb], flow params/loadings [B, H, Nb, *]."""
        k = self.n_flow_components
        params = self.proj(z)
        mu = params[..., 0].permute(0, 2, 1)
        sigma_raw = params[..., 1].permute(0, 2, 1)
        flow_w_raw = params[..., 2 : 2 + k].permute(0, 2, 1, 3)
        flow_a_raw = params[..., 2 + k : 2 + 2 * k].permute(0, 2, 1, 3)
        flow_b = params[..., 2 + 2 * k : 2 + 3 * k].permute(0, 2, 1, 3)
        loadings = params[..., 2 + 3 * k :].permute(0, 2, 1, 3)
        flow_w, flow_a, flow_b = _flow_shape(flow_w_raw, flow_a_raw, flow_b, self.a_floor)
        return FlowParams(
            mu=mu,
            sigma=self._sigma(sigma_raw),
            flow_w=flow_w,
            flow_a=flow_a,
            flow_b=flow_b,
            F=loadings,
        )

    def _sigma(self, sigma_raw: Tensor) -> Tensor:
        """Positivity constraint on the predicted scale."""
        if self.sigma_activation == "softplus":
            return F.softplus(sigma_raw) + self.sigma_eps
        return torch.exp(sigma_raw.clamp(max=20.0)) + self.sigma_eps


@HEADS.register("normalizing_flow_shared")
class NormalizingFlowSharedHead(nn.Module):
    """`NormalizingFlowHead` with one global flow instead of one per output.

    A per-series-per-horizon flow fits `3 * n_flow_components` shape parameters per
    output -- far more than a skew-t's two (`nu`/`lam`) -- so on a small hierarchy it
    is even more exposed to the flexibility/data tradeoff that motivates
    `SkewTSharedHead`. Tying the flow to one global set of weight/slope/shift
    parameters, shared across every (series, horizon), trades that per-output
    flexibility for far fewer shape parameters to fit.
    """

    def __init__(
        self,
        in_dim: int,
        n_factors: int,
        sigma_activation: str = "softplus",
        sigma_eps: float = 1e-3,
        n_flow_components: int = 8,
        a_floor: float = 0.1,
    ) -> None:
        super().__init__()
        if n_flow_components < 1:
            raise ValueError(f"n_flow_components must be >= 1, got {n_flow_components}")
        self.n_factors = n_factors
        self.sigma_activation = sigma_activation
        self.sigma_eps = sigma_eps
        self.n_flow_components = n_flow_components
        self.a_floor = a_floor
        self.proj = MLPBlock(in_dim, 2 + n_factors)
        self.flow_w_raw = nn.Parameter(torch.zeros(n_flow_components))
        self.flow_a_raw = nn.Parameter(torch.zeros(n_flow_components))
        self.flow_b = nn.Parameter(torch.zeros(n_flow_components))

    def forward(self, z: Tensor) -> FlowParams:
        """[B, Nb, H, D] -> mu/sigma [B, H, Nb], loadings [B, H, Nb, K], global flow."""
        params = self.proj(z)
        mu = params[..., 0].permute(0, 2, 1)
        sigma_raw = params[..., 1].permute(0, 2, 1)
        loadings = params[..., 2:].permute(0, 2, 1, 3)
        flow_w, flow_a, flow_b = _flow_shape(
            self.flow_w_raw, self.flow_a_raw, self.flow_b, self.a_floor
        )
        shape = (*mu.shape, self.n_flow_components)
        return FlowParams(
            mu=mu,
            sigma=self._sigma(sigma_raw),
            flow_w=flow_w.expand(shape),
            flow_a=flow_a.expand(shape),
            flow_b=flow_b.expand(shape),
            F=loadings,
        )

    def _sigma(self, sigma_raw: Tensor) -> Tensor:
        """Positivity constraint on the predicted scale."""
        if self.sigma_activation == "softplus":
            return F.softplus(sigma_raw) + self.sigma_eps
        return torch.exp(sigma_raw.clamp(max=20.0)) + self.sigma_eps


@HEADS.register("ddsf")
class DDSFHead(nn.Module):
    """Emits 2 + n_layers*3*K_flow + (n_layers-1)*2 + K values per (series, horizon):
    mu, raw sigma, `n_layers` stacked deep-sigmoidal-flow layers (raw weight/slope/
    shift each, K_flow units per layer), raw dense-skip mixing weights for every
    layer after the first, and K loadings.

    Generalizes `NormalizingFlowHead`'s single DSF layer into `n_layers` layers with
    dense connectivity back to the original noise (see `_ddsf_transform`), following
    Huang et al. 2018's deep dense sigmoidal flow: more layers let the learned
    innovation shape compose structure a single layer's `K_flow` sigmoid units
    cannot reach, at the cost of `n_layers` times the shape parameters to fit.
    """

    def __init__(
        self,
        in_dim: int,
        n_factors: int,
        sigma_activation: str = "softplus",
        sigma_eps: float = 1e-3,
        n_flow_components: int = 8,
        a_floor: float = 0.1,
        n_flow_layers: int = 3,
    ) -> None:
        super().__init__()
        if n_flow_components < 1:
            raise ValueError(f"n_flow_components must be >= 1, got {n_flow_components}")
        if n_flow_layers < 1:
            raise ValueError(f"n_flow_layers must be >= 1, got {n_flow_layers}")
        self.n_factors = n_factors
        self.sigma_activation = sigma_activation
        self.sigma_eps = sigma_eps
        self.n_flow_components = n_flow_components
        self.a_floor = a_floor
        self.n_flow_layers = n_flow_layers
        n_skip = max(n_flow_layers - 1, 0)
        flow_dim = n_flow_layers * 3 * n_flow_components + n_skip * 2
        self.proj = MLPBlock(in_dim, 2 + flow_dim + n_factors)

    def forward(self, z: Tensor) -> DDSFParams:
        """[B, Nb, H, D] -> mu/sigma [B, H, Nb], ddsf params/loadings [B, H, Nb, *]."""
        k, layers = self.n_flow_components, self.n_flow_layers
        n_skip = max(layers - 1, 0)
        params = self.proj(z)
        mu = params[..., 0].permute(0, 2, 1)
        sigma_raw = params[..., 1].permute(0, 2, 1)

        i = 2
        w_raw = params[..., i : i + layers * k].permute(0, 2, 1, 3)
        i += layers * k
        a_raw = params[..., i : i + layers * k].permute(0, 2, 1, 3)
        i += layers * k
        b_raw = params[..., i : i + layers * k].permute(0, 2, 1, 3)
        i += layers * k
        skip_raw = params[..., i : i + n_skip * 2].permute(0, 2, 1, 3)
        i += n_skip * 2
        loadings = params[..., i:].permute(0, 2, 1, 3)

        lead = w_raw.shape[:-1]
        w_raw = w_raw.reshape(*lead, layers, k)
        a_raw = a_raw.reshape(*lead, layers, k)
        b_raw = b_raw.reshape(*lead, layers, k)
        skip_raw = skip_raw.reshape(*lead, n_skip, 2)

        ddsf_w, ddsf_a, ddsf_b = _flow_shape(w_raw, a_raw, b_raw, self.a_floor)
        ddsf_skip = torch.softmax(skip_raw, dim=-1)
        return DDSFParams(
            mu=mu,
            sigma=self._sigma(sigma_raw),
            ddsf_w=ddsf_w,
            ddsf_a=ddsf_a,
            ddsf_b=ddsf_b,
            ddsf_skip=ddsf_skip,
            F=loadings,
        )

    def _sigma(self, sigma_raw: Tensor) -> Tensor:
        """Positivity constraint on the predicted scale."""
        if self.sigma_activation == "softplus":
            return F.softplus(sigma_raw) + self.sigma_eps
        return torch.exp(sigma_raw.clamp(max=20.0)) + self.sigma_eps


def _spline_shape(
    w_raw: Tensor,
    h_raw: Tensor,
    d_raw: Tensor,
    slope_floor: float,
    min_bin_width: float = 1e-3,
    min_bin_height: float = 1e-3,
) -> tuple[Tensor, Tensor, Tensor]:
    """Activate a rational-quadratic spline's raw bin widths/heights/derivatives.

    `softmax` combined with a floor keeps the bin widths and heights each a strictly
    positive convex combination (Durkan et al. 2019), so the knot x- and y-positions
    they cumulative-sum into are strictly increasing and bin widths cannot collapse to
    zero under float32 autodiff; `softplus(...) + slope_floor` floors every interior
    knot derivative above 0, the same role `a_floor` plays for the normalizing-flow
    head's slopes.
    """
    b = w_raw.shape[-1]
    widths = min_bin_width + (1.0 - min_bin_width * b) * torch.softmax(w_raw, dim=-1)
    heights = min_bin_height + (1.0 - min_bin_height * b) * torch.softmax(h_raw, dim=-1)
    derivatives = F.softplus(d_raw) + slope_floor
    return widths, heights, derivatives


@HEADS.register("copula_spline")
class CopulaSplineHead(nn.Module):
    """Emits 2 + 2*n_bins + (n_bins-1) + K values per (series, horizon): mu, raw
    sigma, spline bin widths/heights, interior knot derivatives, and K loadings.

    Builds a Gaussian-copula factor model -- the same mu/sigma/F structure as
    `FactorModelHead` -- and warps the *whole* correlated draw through a learned,
    monotonic rational-quadratic spline per series (see
    `sample_copula_spline_factor_model`), rather than warping only the idiosyncratic
    part the way `NormalizingFlowHead` does. Because a monotonic transform never
    changes rank correlation, this reshapes each series' marginal without disturbing
    the correlation structure the factor loadings encode -- the defining property of
    a copula, and a stricter guarantee than `NormalizingFlowHead` gives.
    """

    def __init__(
        self,
        in_dim: int,
        n_factors: int,
        sigma_activation: str = "softplus",
        sigma_eps: float = 1e-3,
        n_spline_bins: int = 8,
        slope_floor: float = 1e-3,
    ) -> None:
        super().__init__()
        if n_spline_bins < 1:
            raise ValueError(f"n_spline_bins must be >= 1, got {n_spline_bins}")
        self.n_factors = n_factors
        self.sigma_activation = sigma_activation
        self.sigma_eps = sigma_eps
        self.n_spline_bins = n_spline_bins
        self.slope_floor = slope_floor
        n_deriv = max(n_spline_bins - 1, 0)
        self.proj = MLPBlock(in_dim, 2 + 2 * n_spline_bins + n_deriv + n_factors)

    def forward(self, z: Tensor) -> CopulaSplineParams:
        """[B,Nb,H,D] -> mu/sigma [B,H,Nb], spline params/loadings [B,H,Nb,*]."""
        b = self.n_spline_bins
        n_deriv = max(b - 1, 0)
        params = self.proj(z)
        mu = params[..., 0].permute(0, 2, 1)
        sigma_raw = params[..., 1].permute(0, 2, 1)
        w_raw = params[..., 2 : 2 + b].permute(0, 2, 1, 3)
        h_raw = params[..., 2 + b : 2 + 2 * b].permute(0, 2, 1, 3)
        d_raw = params[..., 2 + 2 * b : 2 + 2 * b + n_deriv].permute(0, 2, 1, 3)
        loadings = params[..., 2 + 2 * b + n_deriv :].permute(0, 2, 1, 3)
        widths, heights, derivatives = _spline_shape(
            w_raw, h_raw, d_raw, self.slope_floor
        )
        return CopulaSplineParams(
            mu=mu,
            sigma=self._sigma(sigma_raw),
            spline_w=widths,
            spline_h=heights,
            spline_d=derivatives,
            F=loadings,
        )

    def _sigma(self, sigma_raw: Tensor) -> Tensor:
        """Positivity constraint on the predicted scale."""
        if self.sigma_activation == "softplus":
            return F.softplus(sigma_raw) + self.sigma_eps
        return torch.exp(sigma_raw.clamp(max=20.0)) + self.sigma_eps


def _retype(cls: type, params: object) -> object:
    """Rebuild a params dataclass as a subclass with identical fields."""
    return cls(**{f.name: getattr(params, f.name) for f in fields(params)})


@HEADS.register("copula_dsf")
class CopulaDSFHead(NormalizingFlowHead):
    """`NormalizingFlowHead` with its flow in the copula placement.

    Identical outputs and parameter count; only the returned type differs, which
    makes the sampler warp the standardized whole correlated draw instead of the
    idiosyncratic term (see `sample_copula_dsf_factor_model`).
    """

    def forward(self, z: Tensor) -> CopulaDSFParams:
        return _retype(CopulaDSFParams, super().forward(z))


@HEADS.register("idio_spline")
class IdioSplineHead(CopulaSplineHead):
    """`CopulaSplineHead` with its spline in the idiosyncratic placement.

    Identical outputs and parameter count; the sampler warps `z` alone and adds the
    Gaussian factor term afterwards (see `sample_idio_spline_factor_model`).
    """

    def forward(self, z: Tensor) -> IdioSplineParams:
        return _retype(IdioSplineParams, super().forward(z))


@HEADS.register("copula_flow")
class CopulaFlowHead(nn.Module):
    """Emits 2 + 2*n_bins + (n_bins-1) + 3*n_flow_components + K values per
    (series, horizon): mu, raw sigma, spline bin widths/heights/derivatives, flow
    weight/slope/shift, and K loadings.

    Combines `CopulaSplineHead`'s copula-correct construction -- the whole
    correlated draw gets warped, never just the idiosyncratic part -- with a
    marginal built from two composed monotonic layers, a rational-quadratic spline
    then a deep sigmoidal flow, instead of either family alone. See
    `sample_copula_flow_factor_model`.
    """

    def __init__(
        self,
        in_dim: int,
        n_factors: int,
        sigma_activation: str = "softplus",
        sigma_eps: float = 1e-3,
        n_spline_bins: int = 8,
        slope_floor: float = 1e-3,
        n_flow_components: int = 8,
        a_floor: float = 0.1,
    ) -> None:
        super().__init__()
        if n_spline_bins < 1:
            raise ValueError(f"n_spline_bins must be >= 1, got {n_spline_bins}")
        if n_flow_components < 1:
            raise ValueError(f"n_flow_components must be >= 1, got {n_flow_components}")
        self.n_factors = n_factors
        self.sigma_activation = sigma_activation
        self.sigma_eps = sigma_eps
        self.n_spline_bins = n_spline_bins
        self.slope_floor = slope_floor
        self.n_flow_components = n_flow_components
        self.a_floor = a_floor
        n_deriv = max(n_spline_bins - 1, 0)
        spline_dim = 2 * n_spline_bins + n_deriv
        flow_dim = 3 * n_flow_components
        self.proj = MLPBlock(in_dim, 2 + spline_dim + flow_dim + n_factors)

    def forward(self, z: Tensor) -> CopulaFlowParams:
        """[B,Nb,H,D] -> mu/sigma [B,H,Nb], spline+flow params, loadings [B,H,Nb,*]."""
        b, k = self.n_spline_bins, self.n_flow_components
        n_deriv = max(b - 1, 0)
        params = self.proj(z)
        mu = params[..., 0].permute(0, 2, 1)
        sigma_raw = params[..., 1].permute(0, 2, 1)

        i = 2
        w_raw = params[..., i : i + b].permute(0, 2, 1, 3)
        i += b
        h_raw = params[..., i : i + b].permute(0, 2, 1, 3)
        i += b
        d_raw = params[..., i : i + n_deriv].permute(0, 2, 1, 3)
        i += n_deriv
        flow_w_raw = params[..., i : i + k].permute(0, 2, 1, 3)
        i += k
        flow_a_raw = params[..., i : i + k].permute(0, 2, 1, 3)
        i += k
        flow_b = params[..., i : i + k].permute(0, 2, 1, 3)
        i += k
        loadings = params[..., i:].permute(0, 2, 1, 3)

        widths, heights, derivatives = _spline_shape(
            w_raw, h_raw, d_raw, self.slope_floor
        )
        flow_w, flow_a, flow_b = _flow_shape(flow_w_raw, flow_a_raw, flow_b, self.a_floor)
        return CopulaFlowParams(
            mu=mu,
            sigma=self._sigma(sigma_raw),
            spline_w=widths,
            spline_h=heights,
            spline_d=derivatives,
            flow_w=flow_w,
            flow_a=flow_a,
            flow_b=flow_b,
            F=loadings,
        )

    def _sigma(self, sigma_raw: Tensor) -> Tensor:
        """Positivity constraint on the predicted scale."""
        if self.sigma_activation == "softplus":
            return F.softplus(sigma_raw) + self.sigma_eps
        return torch.exp(sigma_raw.clamp(max=20.0)) + self.sigma_eps


@HEADS.register("gmm")
class GMMHead(nn.Module):
    """Emits 3K + K_factors values per (series, horizon): K means, K raw scales,
    K mixture logits, and K_factors loadings.

    `n_components` defaults to 2: more components let each series' predictive
    distribution be multimodal, but every component's mu/sigma/logit is fit
    per (series, horizon), so more components need more training windows to
    estimate reliably -- the same flexibility/data tradeoff seen with
    `SkewTHead` vs `SkewTSharedHead`.
    """

    def __init__(
        self,
        in_dim: int,
        n_factors: int,
        sigma_activation: str = "softplus",
        sigma_eps: float = 1e-3,
        n_components: int = 2,
    ) -> None:
        super().__init__()
        if n_components < 2:
            raise ValueError(f"n_components must be >= 2, got {n_components}")
        self.n_factors = n_factors
        self.sigma_activation = sigma_activation
        self.sigma_eps = sigma_eps
        self.n_components = n_components
        self.proj = MLPBlock(in_dim, 3 * n_components + n_factors)

    def forward(self, z: Tensor) -> GMMParams:
        """[B, Nb, H, D] -> mu/sigma/logits [B, H, Nb, K] and loadings [B, H, Nb, Kf]."""
        k = self.n_components
        params = self.proj(z)
        mu = params[..., :k].permute(0, 2, 1, 3)
        sigma_raw = params[..., k : 2 * k].permute(0, 2, 1, 3)
        logits = params[..., 2 * k : 3 * k].permute(0, 2, 1, 3)
        loadings = params[..., 3 * k :].permute(0, 2, 1, 3)
        return GMMParams(mu=mu, sigma=self._sigma(sigma_raw), logits=logits, F=loadings)

    def _sigma(self, sigma_raw: Tensor) -> Tensor:
        """Positivity constraint on the predicted scale."""
        if self.sigma_activation == "softplus":
            return F.softplus(sigma_raw) + self.sigma_eps
        return torch.exp(sigma_raw.clamp(max=20.0)) + self.sigma_eps


@HEADS.register("skew_t_shared")
class SkewTSharedHead(nn.Module):
    """`SkewTHead` with one global (nu, lam) pair instead of one per output.

    Per-series-per-horizon shape parameters need enough windows to estimate; on a
    small panel they add variance faster than they capture real skew/tail
    structure (see `SkewTHead`'s per-output nu/lam). Tying them to two scalars
    shared across every (series, horizon) trades that flexibility for far fewer
    shape parameters to fit, which helps when training windows are scarce.
    """

    def __init__(
        self,
        in_dim: int,
        n_factors: int,
        sigma_activation: str = "softplus",
        sigma_eps: float = 1e-3,
        nu_floor: float = 2.0,
    ) -> None:
        super().__init__()
        self.n_factors = n_factors
        self.sigma_activation = sigma_activation
        self.sigma_eps = sigma_eps
        self.nu_floor = nu_floor
        self.proj = MLPBlock(in_dim, 2 + n_factors)
        self.nu_raw = nn.Parameter(torch.zeros(()))
        self.lam_raw = nn.Parameter(torch.zeros(()))

    def forward(self, z: Tensor) -> SkewTParams:
        """[B, Nb, H, D] -> mu/sigma [B, H, Nb], loadings [B, H, Nb, K], global nu/lam."""
        params = self.proj(z)
        mu = params[..., 0].permute(0, 2, 1)
        sigma_raw = params[..., 1].permute(0, 2, 1)
        loadings = params[..., 2:].permute(0, 2, 1, 3)
        nu = (F.softplus(self.nu_raw) + self.nu_floor).expand_as(mu)
        lam = self.lam_raw.expand_as(mu)
        return SkewTParams(
            mu=mu, sigma=self._sigma(sigma_raw), nu=nu, lam=lam, F=loadings
        )

    def _sigma(self, sigma_raw: Tensor) -> Tensor:
        """Positivity constraint on the predicted scale."""
        if self.sigma_activation == "softplus":
            return F.softplus(sigma_raw) + self.sigma_eps
        return torch.exp(sigma_raw.clamp(max=20.0)) + self.sigma_eps
