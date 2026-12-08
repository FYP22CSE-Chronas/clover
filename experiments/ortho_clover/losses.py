from __future__ import annotations

import math

import torch
from torch import Tensor

from config import TrainConfig
from contracts import TrainingBatch
from model.distribution import aggregate_targets, sample_coherent
from model.network import CLOVER
from model.normalization import denormalize_params
from training.losses import crps
from training.trainer import MASS_FLOOR, Trainer

EPS = 1e-6


def mode_innovation_stats(
    insample_scaled: Tensor,
    Q: Tensor,
    floor_frac: float = 0.05,
) -> tuple[Tensor, Tensor]:
    """Per-window insample mode innovation std and level scale in the Q basis.

    Parameters
    ----------
    insample_scaled : [B, L, Nb] bottom history (standardized by `col_scales` or raw).
    Q               : [Nb, Nb] orthonormal hierarchy basis.

    Returns
    -------
    sigma_delta     : [B, Nb] floored std of first differences in Q (never zero).
    tau_level       : [B, Nb] natural level scale ||diag(mean|b_in|) q_m||_2 per mode.
    """
    if insample_scaled.dim() != 3:
        raise ValueError(
            f"insample_scaled must be [B, L, Nb]; got {tuple(insample_scaled.shape)}"
        )
    if insample_scaled.shape[1] < 2:
        raise ValueError(
            f"need L >= 2 for mode innovations; got L={insample_scaled.shape[1]}"
        )

    u = torch.einsum("bln,nm->blm", insample_scaled, Q)  # [B, L, Nb]
    du = u[:, 1:, :] - u[:, :-1, :]  # [B, L-1, Nb]
    du_centered = du - du.mean(dim=1, keepdim=True)
    var_du = (du_centered**2).mean(dim=1)  # [B, Nb]

    b_std = insample_scaled.std(dim=1, unbiased=False)  # [B, Nb]
    tau_std = torch.sqrt(torch.einsum("bn,nm->bm", b_std**2, Q**2).clamp_min(EPS**2))
    floor = (floor_frac * tau_std).clamp_min(EPS)
    sigma_delta = torch.sqrt(var_du.clamp_min(EPS**2)).clamp_min(floor)

    b_lvl = insample_scaled.abs().mean(dim=1).clamp_min(EPS)  # [B, Nb]
    tau_level = torch.sqrt(torch.einsum("bn,nm->bm", b_lvl**2, Q**2).clamp_min(EPS**2))
    return sigma_delta, tau_level


def subspace_energy_score(
    target_bottom: Tensor,
    samples_bottom: Tensor,
    Q: Tensor,
    insample_raw: Tensor,
    col_scales: Tensor | None = None,
    whiten: str = "level",
) -> Tensor:
    """Strictly proper subspace-weighted energy score per (batch, horizon).

    Parameters
    ----------
    target_bottom  : [B, H, Nb] raw-unit bottom targets.
    samples_bottom : [B, H, Nb, N] raw-unit bottom samples (post-clip).
    Q              : [Nb, Nb] orthonormal hierarchy basis.
    insample_raw   : [B, L, Nb] raw-unit insample bottom history (detached for weights).
    col_scales     : [Nb] optional training-split positive bottom scales.

    Returns
    -------
    scores         : [B, H] strictly proper energy score scaled to match sCRPS magnitude.
    """
    if samples_bottom.shape[:-1] != target_bottom.shape:
        raise ValueError(
            f"samples {tuple(samples_bottom.shape)} must match target "
            f"{tuple(target_bottom.shape)} plus sample axis"
        )
    b, h, nb, n = samples_bottom.shape
    if n < 2:
        raise ValueError(f"need at least 2 samples for energy score; got {n}")

    if col_scales is not None:
        inv_s = 1.0 / col_scales.clamp_min(EPS)
        y_std = target_bottom * inv_s[None, None, :]
        x_std = samples_bottom * inv_s[None, None, :, None]
        in_std = insample_raw * inv_s[None, None, :]
    else:
        y_std = target_bottom
        x_std = samples_bottom
        in_std = insample_raw

    with torch.no_grad():
        if whiten == "level":
            # In standardized coordinates (when col_scales = mean|b_train|), Q is
            # orthonormal so ||Q^T (x/s - y/s)||_2 = ||x/s - y/s||_2, strictly proper
            # and directly aligned with the scale-normalized Energy Score geometry.
            if col_scales is not None:
                weights = torch.ones(
                    (b, nb), device=target_bottom.device, dtype=target_bottom.dtype
                )
            else:
                _, tau_level = mode_innovation_stats(in_std, Q)
                weights = 1.0 / tau_level.clamp_min(EPS)
        elif whiten == "mode_innov_rescaled":
            sigma_delta, tau_level = mode_innovation_stats(in_std, Q)
            c_win = sigma_delta.mean(dim=-1, keepdim=True) / tau_level.mean(
                dim=-1, keepdim=True
            ).clamp_min(EPS)
            weights = c_win / sigma_delta.clamp_min(EPS)
        elif whiten == "innovation":
            sigma_delta, _ = mode_innovation_stats(in_std, Q)
            weights = 1.0 / sigma_delta.clamp_min(EPS)
        else:
            raise ValueError(
                f"whiten must be 'level', 'mode_innov_rescaled', or 'innovation'; "
                f"got {whiten!r}"
            )

    y_q = torch.einsum("bhn,nm->bhm", y_std, Q) * weights[:, None, :]
    x_q = torch.einsum("bhns,nm->bhms", x_std, Q) * weights[:, None, :, None]

    inv_root_d = 1.0 / math.sqrt(nb)
    term1 = torch.linalg.vector_norm(x_q - y_q.unsqueeze(-1), dim=-2).mean(dim=-1)
    x_flat = x_q.permute(0, 1, 3, 2).reshape(b * h, n, nb)
    pair = torch.cdist(x_flat, x_flat, p=2.0).reshape(b, h, n, n)
    term2 = pair.sum(dim=(-1, -2)) / (n * (n - 1))
    return inv_root_d * (term1 - 0.5 * term2)


class OrthoTrainer(Trainer):
    """Trainer optimizing HCRPS + lambda * Subspace-Weighted Energy Score.

    Validation always monitors pure hierarchical sCRPS (identical to base `Trainer`)
    so early stopping and model selection stay apples-to-apples with CLOVER.
    """

    def __init__(
        self,
        model: CLOVER,
        config: TrainConfig,
        Q: Tensor,
        col_scales: Tensor | None = None,
        energy_weight: float = 0.25,
        energy_whiten: str = "level",
        device: str | torch.device = "cpu",
        verbose: bool = True,
    ) -> None:
        super().__init__(model, config, device=device, verbose=verbose)
        self.Q = Q.to(self.device, dtype=torch.float32)
        self.col_scales = (
            None
            if col_scales is None
            else col_scales.to(self.device, dtype=torch.float32)
        )
        self.energy_weight = float(energy_weight)
        self.energy_whiten = energy_whiten

    def window_losses(
        self, batch: TrainingBatch, num_samples: int
    ) -> tuple[Tensor, Tensor]:
        from experiments.ortho_clover.network import (
            OrthoDSFParams,
            denormalize_ortho_dsf,
            sample_ortho_dsf,
        )

        raw_params = self.model(batch.windows)
        if isinstance(raw_params, OrthoDSFParams):
            params = denormalize_ortho_dsf(raw_params, batch.scale)
            bottom_raw, hier_samples = sample_ortho_dsf(params, self.model.S, num_samples)
        else:
            params = denormalize_params(raw_params, batch.scale)
            drawn = sample_coherent(params, self.model.S, num_samples)
            bottom_raw, hier_samples = drawn.bottom, drawn.hierarchy
        target_hier = aggregate_targets(self.model.S, batch.target_bottom)

        per = crps(target_hier, hier_samples, reduction="none")
        b = target_hier.shape[0]
        own_mass = target_hier.abs().reshape(b, -1).sum(-1).detach().clamp_min(MASS_FLOOR)

        if self.config.loss_weighting == "per_series":
            mass = target_hier.abs().sum(dim=(0, 1)).detach().clamp_min(MASS_FLOOR)
            shares = (per / mass).reshape(b, -1).sum(-1)
        else:
            raw = per.reshape(b, -1).sum(-1)
            shares = raw
            if self.config.normalize_loss:
                shares = raw / target_hier.abs().sum().detach().clamp_min(MASS_FLOOR)

        if self.energy_weight > 0.0:
            insample_raw = batch.windows.insample_y * batch.scale.scale + batch.scale.loc
            bottom_clipped = torch.relu(bottom_raw)
            es = subspace_energy_score(
                batch.target_bottom,
                bottom_clipped,
                self.Q,
                insample_raw,
                col_scales=self.col_scales,
                whiten=self.energy_whiten,
            )  # [B, H]
            es_per_window = es.mean(dim=-1) / float(b)
            shares = shares + self.energy_weight * es_per_window

        priority = per.detach().reshape(b, -1).sum(-1) / own_mass
        return shares, priority

    @torch.no_grad()
    def validation_scrps(self, val, num_samples: int) -> float:
        """Overall sCRPS across validation windows for Gaussian or DSF ORCHID."""
        from experiments.ortho_clover.network import (
            OrthoDSFParams,
            denormalize_ortho_dsf,
            sample_ortho_dsf,
        )

        self.model.eval()
        numerator = 0.0
        denominator = 0.0
        for i in range(val.n_windows):
            batch = val.batch([i])
            raw_params = self.model(batch.windows)
            if isinstance(raw_params, OrthoDSFParams):
                params = denormalize_ortho_dsf(raw_params, batch.scale)
                _, samples = sample_ortho_dsf(params, self.model.S, num_samples)
            else:
                params = denormalize_params(raw_params, batch.scale)
                samples = sample_coherent(params, self.model.S, num_samples).hierarchy
            target = aggregate_targets(self.model.S, batch.target_bottom)
            numerator += self.objective(target, samples, reduction="none").sum().item()
            denominator += target.abs().sum().item()
        return numerator / max(denominator, MASS_FLOOR)
