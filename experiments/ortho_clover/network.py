from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from config import ModelConfig, ModelDims
from contracts import FactorParams, WindowBatch
from experiments.ortho_clover.basis import HierarchyBasis
from experiments.ortho_clover.losses import mode_innovation_stats
from model.blocks import MLPBlock
from model.distribution import _dsf_transform, coherent_aggregate
from model.network import CLOVER

EPS = 1e-6


@dataclass(frozen=True)
class OrthoConfig:
    """Configuration for OrthoCLOVER's multi-resolution orthogonal correlation branch."""

    # Cross-mode factor rank K_sub (0 = pure multi-resolution diagonal spectrum in Q).
    subspace_factors: int = 8
    # Hidden channels of the shared mode innovation encoder.
    mode_hidden: int = 32
    # Depth embedding size identifying which detail subspace W_l a mode belongs to.
    depth_embed_dim: int = 8
    # Minimum mode scale multiplier relative to empirical-Bayes innovation std.
    scale_floor: float = 0.05
    # Maximum mode scale multiplier (guards against early-step gradient spikes).
    scale_cap: float = 20.0
    # Empirical-Bayes prior pseudo-count shrinking noisy short-window mode variances
    # toward the training-split mode variance (automatically strong when L is small).
    eb_prior_strength: float = 8.0
    # When True, scale prior strength by max(1, Nb / (L-1)) to suppress rank-deficient
    # short-window variance noise when L-1 < Nb.
    iso_prior_shrink: bool = False
    # Feed innovation differences (`diff`) or raw z-scored levels (`level`, ablation).
    mode_source: str = "diff"
    # Weight on subspace-weighted energy score during training (0 = HCRPS only).
    energy_weight: float = 0.25
    energy_whiten: str = "level"
    # Basis ordering ('coarseness' or 'config').
    basis_order: str = "coarseness"


def _inv_softplus(y: float) -> float:
    return math.log(math.expm1(max(y, 1e-4)))


class ModeInnovationEncoder(nn.Module):
    """Lightweight shared encoder mapping each orthogonal mode's innovation history
    to per-horizon spectrum multipliers `d_mult` and cross-mode loadings `G_mult`.
    """

    def __init__(
        self,
        input_size: int,
        h: int,
        n_depths: int,
        n_futr_features: int,
        cfg: OrthoConfig,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.h = h
        self.cfg = cfg
        seq_len = input_size - 1 if cfg.mode_source == "diff" else input_size
        if seq_len < 1:
            raise ValueError(f"mode sequence length must be >= 1; got {seq_len}")

        hid = cfg.mode_hidden
        self.conv = nn.Sequential(
            nn.Conv1d(1, hid, kernel_size=min(3, seq_len), padding=0),
            nn.ReLU(),
            nn.Conv1d(hid, hid, kernel_size=1),
            nn.ReLU(),
        )
        self.depth_embed = nn.Embedding(n_depths, cfg.depth_embed_dim)
        self.horizon_embed = nn.Embedding(h, cfg.depth_embed_dim)

        # Pooled conv stats + volatility/autocorr summaries + depth + horizon.
        in_dim = (
            2 * hid
            + 3  # log(anchor_std/tau_level), recent_vol_ratio, lag1_autocorr
            + cfg.depth_embed_dim
            + cfg.depth_embed_dim
            + n_futr_features
        )
        self.n_futr_features = n_futr_features
        self.mlp = MLPBlock(in_dim, hid)

        # Zero-initialized so initial spectrum equals the empirical-Bayes anchor (~1.0).
        self.scale_head = nn.Linear(hid, 1)
        nn.init.zeros_(self.scale_head.weight)
        nn.init.zeros_(self.scale_head.bias)

        # Learned per-(depth, horizon) log-growth bias (e.g. sqrt(h) for I(1) trends vs
        # bounded O(1) for stationary I(0) contrasts).
        self.depth_horizon_bias = nn.Parameter(torch.zeros(n_depths, h))
        self._base_bias = _inv_softplus(1.0 - cfg.scale_floor)

        if cfg.subspace_factors > 0:
            self.factor_head: nn.Linear | None = nn.Linear(hid, cfg.subspace_factors)
            nn.init.normal_(self.factor_head.weight, std=1e-3)
            nn.init.zeros_(self.factor_head.bias)
        else:
            self.factor_head = None

    def forward(
        self,
        mode_seq: Tensor,
        log_energy_ratio: Tensor,
        recent_vol_ratio: Tensor,
        lag1_autocorr: Tensor,
        mode_depth: Tensor,
        futr_shared: Tensor | None,
    ) -> tuple[Tensor, Tensor | None]:
        """Return (d_mult [B, H, Nb], G_mult [B, H, Nb, K_sub] or None)."""
        b, nb, t_len = mode_seq.shape
        x = mode_seq.reshape(b * nb, 1, t_len)
        feat = self.conv(x)
        feat_mean = feat.mean(dim=-1)
        feat_std = feat.std(dim=-1, unbiased=False)
        enc = torch.cat([feat_mean, feat_std], dim=-1).reshape(b, nb, -1)

        scalars = torch.stack([log_energy_ratio, recent_vol_ratio, lag1_autocorr], dim=-1)
        d_emb = self.depth_embed(mode_depth).unsqueeze(0).expand(b, -1, -1)
        base = torch.cat([enc, scalars, d_emb], dim=-1)

        base_h = base.unsqueeze(1).expand(b, self.h, nb, -1)
        h_idx = torch.arange(self.h, device=mode_seq.device)
        h_emb = self.horizon_embed(h_idx)[None, :, None, :].expand(b, -1, nb, -1)

        parts = [base_h, h_emb]
        if self.n_futr_features > 0:
            if futr_shared is None:
                futr = base_h.new_zeros(b, self.h, nb, self.n_futr_features)
            else:
                futr = futr_shared.unsqueeze(2).expand(b, self.h, nb, -1)
            parts.append(futr)

        h_feat = self.mlp(torch.cat(parts, dim=-1))

        dh_bias = self.depth_horizon_bias[mode_depth].T.unsqueeze(0)  # [1, H, Nb]
        raw_scale = self._base_bias + dh_bias + self.scale_head(h_feat).squeeze(-1)
        d_mult = (F.softplus(raw_scale) + self.cfg.scale_floor).clamp_max(
            self.cfg.scale_cap
        )

        g_mult = self.factor_head(h_feat) if self.factor_head is not None else None
        return d_mult, g_mult


class OrthoCLOVER(CLOVER):
    """CLOVER with scale-weighted multi-resolution orthogonal correlation factorization.

    Keeps CLOVER's per-series conditional location `mu` and conditional marginal scale
    `sigma_tot = sqrt(sigma_base^2 + ||F_base||^2)` intact (preventing large series from
    polluting small series' marginal variances), and parameterizes the cross-series
    correlation matrix R_h in the hierarchy's scale-weighted orthonormal basis Q:

        F_tilde_h = [Q * d_h,  Q @ G_h]
        F_h[i]    = sigma_tot[i] * F_tilde_h[i] / ||F_tilde_h[i]||_2

    Every bottom series preserves its exact marginal variance `sigma_tot[i]^2`, while
    cross-series correlations switch sign smoothly between negative (substitution /
    cointegration) and positive (common shock / seasonality) via the relative energy of
    aggregate vs. contrast modes in Q.
    """

    def __init__(
        self,
        config: ModelConfig,
        dims: ModelDims,
        S: Tensor | np.ndarray,
        basis: HierarchyBasis,
        ortho: OrthoConfig | None = None,
        col_scales: Tensor | np.ndarray | None = None,
        train_mode_std: Tensor | np.ndarray | None = None,
        coint_beta: Tensor | np.ndarray | None = None,
    ) -> None:
        super().__init__(config, dims, S, coint_beta=coint_beta)
        self.ortho = ortho or OrthoConfig()
        q_t, depth_t = basis.to_torch(dtype=torch.float32)
        self.register_buffer("Q", q_t)  # [Nb, Nb]
        self.register_buffer("mode_depth", depth_t)  # [Nb]
        self.basis = basis

        if col_scales is None:
            cs = torch.ones(self.n_bottom, dtype=torch.float32)
        else:
            cs = torch.as_tensor(col_scales, dtype=torch.float32).clamp_min(EPS)
        self.register_buffer("col_scales", cs)

        if train_mode_std is not None:
            tms = torch.as_tensor(train_mode_std, dtype=torch.float32).clamp_min(EPS)
            self.register_buffer("train_mode_std", tms)
        else:
            self.train_mode_std: Tensor | None = None

        self.mode_encoder = ModeInnovationEncoder(
            input_size=dims.input_size,
            h=dims.h,
            n_depths=basis.n_levels,
            n_futr_features=dims.n_futr_features,
            cfg=self.ortho,
        )

    def _correlation_factors(self, batch: WindowBatch) -> Tensor:
        """Unit-row-norm correlation factor matrix `F_unit [B, H, Nb, Nb + K_sub]`."""
        if batch.scale is None:
            insample_raw = batch.insample_y
        else:
            insample_raw = batch.insample_y * batch.scale.scale + batch.scale.loc

        insample_std = insample_raw / self.col_scales[None, None, :]
        sigma_win, tau_level = mode_innovation_stats(insample_std, self.Q)

        # Empirical-Bayes shrinkage of short-window mode variances toward training prior.
        if self.train_mode_std is not None and self.ortho.eb_prior_strength > 0.0:
            n_diff = float(max(insample_std.shape[1] - 1, 1))
            prior_k = self.ortho.eb_prior_strength
            if self.ortho.iso_prior_shrink:
                prior_k = prior_k * max(1.0, float(self.n_bottom) / n_diff)
            w_win = n_diff / (n_diff + prior_k)
            var_anchor = w_win * (sigma_win**2) + (1.0 - w_win) * (
                self.train_mode_std[None, :] ** 2
            )
            sigma_anchor = torch.sqrt(var_anchor.clamp_min(EPS**2))
        else:
            sigma_anchor = sigma_win

        u = torch.einsum("bln,nm->blm", insample_std, self.Q)
        if self.ortho.mode_source == "diff":
            du = u[:, 1:, :] - u[:, :-1, :]
            du_c = du - du.mean(dim=1, keepdim=True)
            mode_seq = (du_c / sigma_win[:, None, :]).permute(0, 2, 1)
        elif self.ortho.mode_source == "level":
            u_c = u - u.mean(dim=1, keepdim=True)
            u_std = u_c.std(dim=1, keepdim=True, unbiased=False).clamp_min(EPS)
            mode_seq = (u_c / u_std).permute(0, 2, 1)
        else:
            raise ValueError(
                f"mode_source must be 'diff' or 'level'; got {self.ortho.mode_source!r}"
            )

        log_energy_ratio = torch.log(
            (sigma_anchor / tau_level.clamp_min(EPS)).clamp_min(EPS)
        )
        t_seq = mode_seq.shape[-1]
        recent_len = max(2, t_seq // 3)
        recent_vol = mode_seq[..., -recent_len:].std(dim=-1, unbiased=False)
        recent_vol_ratio = torch.log(recent_vol.clamp_min(EPS))
        if t_seq >= 2:
            a, b_s = mode_seq[..., :-1], mode_seq[..., 1:]
            num = (a * b_s).mean(dim=-1)
            den = (
                a.std(dim=-1, unbiased=False) * b_s.std(dim=-1, unbiased=False)
            ).clamp_min(EPS)
            lag1_autocorr = (num / den).clamp(-1.0, 1.0)
        else:
            lag1_autocorr = torch.zeros_like(log_energy_ratio)

        futr_h = self._futr_horizon(batch)
        futr_shared = None if futr_h is None else futr_h.mean(dim=1)

        d_mult, g_mult = self.mode_encoder(
            mode_seq=mode_seq,
            log_energy_ratio=log_energy_ratio,
            recent_vol_ratio=recent_vol_ratio,
            lag1_autocorr=lag1_autocorr,
            mode_depth=self.mode_depth,
            futr_shared=futr_shared,
        )

        d_sub = sigma_anchor[:, None, :] * d_mult  # [B, H, Nb]
        q_scaled = self.Q[None, None, :, :] * d_sub.unsqueeze(-2)
        if g_mult is not None:
            g_sub = sigma_anchor[:, None, :, None] * g_mult
            q_factors = torch.einsum("nm,bhmk->bhnk", self.Q, g_sub)
            f_tilde = torch.cat([q_scaled, q_factors], dim=-1)
        else:
            f_tilde = q_scaled

        # Row-normalize so every bottom series has exact unit correlation diagonal.
        row_norm = torch.linalg.vector_norm(f_tilde, dim=-1, keepdim=True).clamp_min(EPS)
        return f_tilde / row_norm

    def forward(self, batch: WindowBatch) -> FactorParams:
        base_params = super().forward(batch)
        # Preserve CLOVER's exact conditional marginal scale per (horizon, bottom series).
        sigma_tot = torch.sqrt(
            (base_params.sigma**2) + (base_params.F**2).sum(dim=-1) + EPS**2
        )
        f_unit = self._correlation_factors(batch)
        f_norm = sigma_tot.unsqueeze(-1) * f_unit
        zero_sigma = torch.zeros_like(base_params.sigma)
        return FactorParams(mu=base_params.mu, sigma=zero_sigma, F=f_norm)

    @torch.no_grad()
    def predicted_correlation(self, batch: WindowBatch) -> Tensor:
        """Exact bottom-level correlation matrix R_b [B, H, Nb, Nb] (pre-clip)."""
        f_unit = self._correlation_factors(batch)
        return torch.einsum("bhnk,bhpk->bhnp", f_unit, f_unit)

    @torch.no_grad()
    def predicted_covariance(self, batch: WindowBatch) -> Tensor:
        """Exact raw-unit bottom-level covariance Sigma_b [B, H, Nb, Nb] (pre-clip)."""
        params_norm = self.forward(batch)
        f = params_norm.F
        if batch.scale is not None:
            scale = batch.scale.scale.squeeze(1)[:, None, :, None]
            f = f * scale
        return torch.einsum("bhnk,bhpk->bhnp", f, f)


@dataclass(frozen=True)
class OrthoDSFParams:
    """Sklar Copula-Flow ORCHID parameters: orthogonal unit factors + DSF marginals."""

    mu: Tensor  # [B, H, Nb]
    sigma: Tensor  # [B, H, Nb]
    F_unit: Tensor  # [B, H, Nb, Nb + K_sub] (unit-row-norm correlation factors)
    flow_w: Tensor  # [B, H, Nb, K_flow]
    flow_a: Tensor  # [B, H, Nb, K_flow]
    flow_b: Tensor  # [B, H, Nb, K_flow]


def denormalize_ortho_dsf(params: OrthoDSFParams, stats) -> OrthoDSFParams:
    """Push (loc, scale) onto (mu, sigma) while keeping F_unit and DSF scale-free."""
    if stats is None:
        return params
    return OrthoDSFParams(
        mu=params.mu * stats.scale + stats.loc,
        sigma=params.sigma * stats.scale,
        F_unit=params.F_unit,
        flow_w=params.flow_w,
        flow_a=params.flow_a,
        flow_b=params.flow_b,
    )


def sample_ortho_dsf(
    params: OrthoDSFParams,
    S: Tensor,
    num_samples: int,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Draw coherent samples via Sklar synthesis: y = S relu(mu + sigma * T_DSF(F_u e)).

    Returns (bottom_raw [B, H, Nb, N], hierarchy_coherent [B, H, Na+Nb, N]).
    """
    mu, sigma, f_unit = params.mu, params.sigma, params.F_unit
    lead, n_lat = f_unit.shape[:-2], f_unit.shape[-1]
    kw = {"device": mu.device, "dtype": mu.dtype, "generator": generator}
    eps = torch.randn(*lead, n_lat, num_samples, **kw)
    g = torch.einsum("...bk,...kn->...bn", f_unit, eps)
    t = _dsf_transform(g, params.flow_w, params.flow_a, params.flow_b)
    bottom = mu.unsqueeze(-1) + sigma.unsqueeze(-1) * t
    hier = coherent_aggregate(S, bottom, clip=True)
    return bottom, hier


class OrthoDSFCLOVER(OrthoCLOVER):
    """Unified Sklar Copula-Flow ORCHID: DSF non-Gaussian marginals + Q-basis copula.

    Pathway 1 emits per-(series, horizon) location `mu`, total marginal scale `sigma`,
    and identity-initialized monotone Deep Sigmoid Flow marginal parameters (shared
    across series per horizon by default, adding only 3 * H * K_flow parameters).
    Pathway 2 synthesizes unit-row-norm orthogonal correlation factors `F_unit` in
    Q_tilde_S. Monotone marginal transport preserves exact rank correlations while
    capturing skewness, multimodality, and heavy tails.
    """

    def __init__(
        self,
        config: ModelConfig,
        dims: ModelDims,
        S: Tensor | np.ndarray,
        basis: HierarchyBasis,
        ortho: OrthoConfig | None = None,
        col_scales: Tensor | np.ndarray | None = None,
        train_mode_std: Tensor | np.ndarray | None = None,
        coint_beta: Tensor | np.ndarray | None = None,
        n_flow_components: int = 8,
        a_floor: float = 0.1,
        shared_flow: bool = True,
    ) -> None:
        super().__init__(
            config,
            dims,
            S,
            basis=basis,
            ortho=ortho,
            col_scales=col_scales,
            train_mode_std=train_mode_std,
            coint_beta=coint_beta,
        )
        self.n_flow_components = n_flow_components
        self.a_floor = a_floor
        self.shared_flow = shared_flow
        # Inverse-softplus so softplus(a_init) + a_floor == 1.0 -> exact identity map.
        a_init = _inv_softplus(max(1.0 - a_floor, 1e-4))
        self._a_bias = float(a_init)

        if shared_flow:
            self.flow_w_raw = nn.Parameter(torch.zeros(dims.h, n_flow_components))
            self.flow_a_raw = nn.Parameter(
                torch.full((dims.h, n_flow_components), a_init)
            )
            self.flow_b_raw = nn.Parameter(torch.zeros(dims.h, n_flow_components))
            self.flow_proj: nn.Module | None = None
        else:
            self.flow_proj = nn.Linear(self.decoder.out_dim, 3 * n_flow_components)
            nn.init.zeros_(self.flow_proj.weight)
            nn.init.zeros_(self.flow_proj.bias)

    def _pathway1_decoder(self, batch: WindowBatch):
        b, _, n_bottom = batch.insample_y.shape
        y_hier = torch.einsum("ij,bjl->bil", self.S, batch.insample_y.permute(0, 2, 1))
        h_enc = self.encoder(y_hier, self._hist_channels(batch, b))
        h_hist = (
            self.mixer(h_enc, batch.scale)
            if self._mixer_takes_stats
            else self.mixer(h_enc)
        )
        parts = [h_hist]
        if self.static_mlp is not None and batch.stat_exog is not None:
            static = self.static_mlp(batch.stat_exog)
            if static.dim() == 2:
                static = static.unsqueeze(0).expand(b, -1, -1)
            parts.append(static)
        futr_h = self._futr_horizon(batch)
        if self.future_mlp is not None and futr_h is not None:
            parts.append(self.future_mlp(futr_h.reshape(b, n_bottom, -1)))
        context = torch.cat(parts, dim=-1)
        dec_out = self.decoder(context, futr_h)
        base_params = self._structure(self.head(dec_out), batch)
        return base_params, dec_out

    def forward(self, batch: WindowBatch) -> OrthoDSFParams:  # type: ignore[override]
        base_params, dec_out = self._pathway1_decoder(batch)
        sigma_tot = torch.sqrt(
            (base_params.sigma**2) + (base_params.F**2).sum(dim=-1) + EPS**2
        )
        f_unit = self._correlation_factors(batch)

        b_sz, h_len, n_b = base_params.mu.shape
        k = self.n_flow_components
        if self.shared_flow:
            w = torch.softmax(self.flow_w_raw, dim=-1)[None, :, None, :].expand(
                b_sz, h_len, n_b, k
            )
            a = (F.softplus(self.flow_a_raw) + self.a_floor)[None, :, None, :].expand(
                b_sz, h_len, n_b, k
            )
            b_shift = self.flow_b_raw[None, :, None, :].expand(b_sz, h_len, n_b, k)
        else:
            assert self.flow_proj is not None
            raw = self.flow_proj(dec_out).permute(0, 2, 1, 3)
            w = torch.softmax(raw[..., :k], dim=-1)
            a = F.softplus(raw[..., k : 2 * k] + self._a_bias) + self.a_floor
            b_shift = raw[..., 2 * k :]

        return OrthoDSFParams(
            mu=base_params.mu,
            sigma=sigma_tot,
            F_unit=f_unit,
            flow_w=w,
            flow_a=a,
            flow_b=b_shift,
        )
