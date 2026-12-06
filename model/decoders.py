from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from model.blocks import MLPBlock
from registry import Registry

DECODERS: Registry[nn.Module] = Registry("decoder")


@DECODERS.register("two_stage")
class TwoStageDecoder(nn.Module):
    """Horizon-agnostic and horizon-specific contexts, joined per horizon."""

    def __init__(
        self,
        in_dim: int,
        h: int,
        horizon_agnostic_dim: int,
        horizon_specific_dim: int,
        n_futr_features: int = 0,
    ) -> None:
        super().__init__()
        self.h = h
        self.horizon_specific_dim = horizon_specific_dim
        self.agnostic = MLPBlock(in_dim, horizon_agnostic_dim)
        self.specific = MLPBlock(in_dim, h * horizon_specific_dim)
        self.out_dim = horizon_agnostic_dim + horizon_specific_dim + n_futr_features

    def forward(self, h_b: Tensor, futr_exog: Tensor | None = None) -> Tensor:
        """[B, Nb, D] plus optional [B, Nb, H, F] -> [B, Nb, H, out_dim]."""
        b, n_bottom, _ = h_b.shape
        c_ag = self.agnostic(h_b).unsqueeze(2).expand(b, n_bottom, self.h, -1)
        c_sp = self.specific(h_b).reshape(b, n_bottom, self.h, self.horizon_specific_dim)
        parts = [c_sp, c_ag] if futr_exog is None else [c_sp, c_ag, futr_exog]
        return torch.cat(parts, dim=-1)


@DECODERS.register("two_stage_transformer")
class TwoStageTransformerDecoder(nn.Module):
    """TwoStageDecoder refined by a zero-init Pre-LN Transformer across horizons."""

    def __init__(
        self,
        in_dim: int,
        h: int,
        horizon_agnostic_dim: int,
        horizon_specific_dim: int,
        n_futr_features: int = 0,
    ) -> None:
        super().__init__()
        self.base = TwoStageDecoder(
            in_dim=in_dim,
            h=h,
            horizon_agnostic_dim=horizon_agnostic_dim,
            horizon_specific_dim=horizon_specific_dim,
            n_futr_features=n_futr_features,
        )
        self.out_dim = self.base.out_dim
        d = self.out_dim
        n_heads = 2 if d % 2 == 0 else 1
        self.h_pos = nn.Parameter(torch.zeros(1, h, d))
        nn.init.normal_(self.h_pos, std=0.02)
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, n_heads, dropout=0.0, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.gate = nn.Parameter(torch.zeros(d))

    def forward(self, h_b: Tensor, futr_exog: Tensor | None = None) -> Tensor:
        """[B, Nb, D] plus optional [B, Nb, H, F] -> [B, Nb, H, out_dim]."""
        z = self.base(h_b, futr_exog)
        b, nb, h, d = z.shape
        flat = z.reshape(b * nb, h, d)
        nx = self.ln1(flat + self.h_pos)
        att, _ = self.attn(nx, nx, nx, need_weights=False)
        x = flat + att
        x = x + self.ffn(self.ln2(x))
        delta = (x - flat).reshape(b, nb, h, d)
        return z + self.gate * delta
