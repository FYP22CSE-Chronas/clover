from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from model.blocks import DilatedCausalConv
from model.encoders import ENCODERS, _fold
from experiments.transformer_dsf.mixers import _choose_heads


@ENCODERS.register("temporal_transformer")
class TemporalTransformerEncoder(nn.Module):
    """Channel-independent temporal transformer with dilated-conv residual.

    Shares weights across all N = Na + Nb hierarchy series. Uses point tokens for
    short histories (L < 24) and patch-4 tokens for longer histories. The
    transformer branch is zero-initialized so step 0 matches `dilated_conv`.
    """

    def __init__(
        self,
        in_channels: int,
        input_size: int,
        channels: int = 10,
        dilations: Sequence[int] = (1, 2, 4),
        kernel_size: int = 2,
        residual: bool = True,
        n_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.conv = DilatedCausalConv(
            in_channels=in_channels,
            channels=channels,
            dilations=dilations,
            kernel_size=kernel_size,
            residual=residual,
        )
        self.out_channels = channels

        self.patch_len = 4 if input_size >= 24 else 1
        pad = (self.patch_len - (input_size % self.patch_len)) % self.patch_len
        self.pad = pad
        n_tokens = (input_size + pad) // self.patch_len

        d_model = max(channels, 16)
        heads = _choose_heads(d_model, n_heads)
        self.token_proj = nn.Linear(self.patch_len * in_channels, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, n_tokens, d_model))
        nn.init.normal_(self.pos_embed, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=2 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            enc_layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self.pool_attn = nn.Linear(d_model, 1)
        self.out_proj = nn.Linear(2 * d_model, channels)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, y: Tensor, hist_exog: Tensor | None = None) -> Tensor:
        """[B, N, L] plus optional [B, N, X, L] -> [B, N, C]."""
        folded, b, n = _fold(y, hist_exog)  # [B*N, C_in, L]
        conv_out = self.conv(folded)  # [B*N, C]

        x = folded
        if self.pad > 0:
            x = F.pad(x, (self.pad, 0))
        # [B*N, C_in, L_pad] -> [B*N, n_tokens, patch_len * C_in]
        bn, c_in, l_pad = x.shape
        n_tokens = l_pad // self.patch_len
        tokens = (
            x.view(bn, c_in, n_tokens, self.patch_len)
            .permute(0, 2, 3, 1)
            .reshape(bn, n_tokens, self.patch_len * c_in)
        )
        h = self.token_proj(tokens) + self.pos_embed
        h = self.transformer(h)  # [B*N, n_tokens, d_model]

        weights = torch.softmax(self.pool_attn(h), dim=1)  # [B*N, n_tokens, 1]
        pooled = (h * weights).sum(dim=1)
        summary = torch.cat([pooled, h[:, -1, :]], dim=-1)
        trans_out = self.out_proj(summary)

        return (conv_out + trans_out).reshape(b, n, self.out_channels)
