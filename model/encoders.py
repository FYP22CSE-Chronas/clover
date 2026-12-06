from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
from torch import Tensor

from model.blocks import DilatedCausalConv, MLPBlock
from registry import Registry

ENCODERS: Registry[nn.Module] = Registry("encoder")


def _fold(y: Tensor, hist_exog: Tensor | None) -> tuple[Tensor, int, int]:
    """Stack target and covariate channels, then fold the series axis into the batch."""
    x = y.unsqueeze(2)
    if hist_exog is not None:
        x = torch.cat([x, hist_exog], dim=2)
    b, n, c, length = x.shape
    return x.reshape(b * n, c, length), b, n


@ENCODERS.register("dilated_conv")
class DilatedConvEncoder(nn.Module):
    """Shared-weight dilated causal convolutions applied to every hierarchy series."""

    def __init__(
        self,
        in_channels: int,
        input_size: int,
        channels: int = 10,
        dilations: Sequence[int] = (1, 2, 4),
        kernel_size: int = 2,
        residual: bool = True,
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

    def forward(self, y: Tensor, hist_exog: Tensor | None = None) -> Tensor:
        """[B, N, L] plus optional [B, N, X, L] -> [B, N, C]."""
        folded, b, n = _fold(y, hist_exog)
        return self.conv(folded).reshape(b, n, self.out_channels)


@ENCODERS.register("mlp")
class FlatMLPEncoder(nn.Module):
    """Flattens the window through a shared MLP; a convolution-free baseline."""

    def __init__(
        self,
        in_channels: int,
        input_size: int,
        channels: int = 10,
        hidden_size: int | None = None,
        **_: object,
    ) -> None:
        super().__init__()
        self.mlp = MLPBlock(in_channels * input_size, channels, hidden_size=hidden_size)
        self.out_channels = channels

    def forward(self, y: Tensor, hist_exog: Tensor | None = None) -> Tensor:
        """[B, N, L] plus optional [B, N, X, L] -> [B, N, C]."""
        folded, b, n = _fold(y, hist_exog)
        return self.mlp(folded.reshape(b * n, -1)).reshape(b, n, self.out_channels)


@ENCODERS.register("transformer")
class TransformerEncoder(nn.Module):
    """Shared-weight self-attention over each series' input window (E4).

    A drop-in for `dilated_conv`: same input, same [B, N, C] output, so the mixer,
    decoder, head and loss are untouched. Each time step is projected to `d_model`,
    given a learned position embedding, passed through `n_layers` pre-LayerNorm
    Transformer layers, and the final step is read out -- the step the causal
    convolution also returns -- then projected to `channels`. Every input step is
    history, so attention is unmasked. Dropout defaults to 0, as elsewhere in CLOVER.
    """

    def __init__(
        self,
        in_channels: int,
        input_size: int,
        channels: int = 10,
        d_model: int = 32,
        n_layers: int = 2,
        n_heads: int = 4,
        ff_mult: int = 2,
        dropout: float = 0.0,
        **_: object,
    ) -> None:
        super().__init__()
        if d_model % n_heads:
            raise ValueError(f"d_model={d_model} is not divisible by n_heads={n_heads}")
        self.out_channels = channels
        self.input_proj = nn.Linear(in_channels, d_model)
        self.position = nn.Parameter(torch.zeros(1, input_size, d_model))
        nn.init.normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model,
            n_heads,
            dim_feedforward=ff_mult * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.layers = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.readout = nn.Linear(d_model, channels)

    def forward(self, y: Tensor, hist_exog: Tensor | None = None) -> Tensor:
        """[B, N, L] plus optional [B, N, X, L] -> [B, N, C]."""
        folded, b, n = _fold(y, hist_exog)  # [B*N, C_in, L]
        x = self.input_proj(folded.transpose(1, 2)) + self.position  # [B*N, L, d]
        x = self.norm(self.layers(x))
        return self.readout(x[:, -1]).reshape(b, n, self.out_channels)


@ENCODERS.register("cnn_transformer")
class CNNTransformerEncoder(nn.Module):
    """Transformer encoder augmented with a zero-init CNN + attention-pool residual.

    Starts identical to `TransformerEncoder` at initialization (`aux_readout` is
    zero-initialized) so high-LR training stays stable, while allowing the CRPS
    gradient to pull in multi-scale causal convolutions (`DilatedCausalConv`),
    learned attention pooling over the window, and an unnormalized input skip.
    """

    def __init__(
        self,
        in_channels: int,
        input_size: int,
        channels: int = 10,
        dilations: Sequence[int] = (1, 2, 4),
        kernel_size: int = 2,
        residual: bool = True,
        d_model: int = 16,
        n_layers: int = 1,
        n_heads: int = 4,
        ff_mult: int = 2,
        dropout: float = 0.0,
        **_: object,
    ) -> None:
        super().__init__()
        if d_model % n_heads:
            raise ValueError(f"d_model={d_model} is not divisible by n_heads={n_heads}")
        self.out_channels = channels
        self.input_proj = nn.Linear(in_channels, d_model)
        self.position = nn.Parameter(torch.zeros(1, input_size, d_model))
        nn.init.normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model,
            n_heads,
            dim_feedforward=ff_mult * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.layers = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.readout = nn.Linear(d_model, channels)

        self.conv = DilatedCausalConv(
            in_channels=in_channels,
            channels=channels,
            dilations=dilations,
            kernel_size=kernel_size,
            residual=residual,
        )
        self.pool_q = nn.Linear(d_model, 1)
        # Zero-init keeps the initial forward pass identical to TransformerEncoder.
        self.aux_readout = nn.Linear(channels + 2 * d_model, channels)
        nn.init.zeros_(self.aux_readout.weight)
        nn.init.zeros_(self.aux_readout.bias)

    def forward(self, y: Tensor, hist_exog: Tensor | None = None) -> Tensor:
        """[B, N, L] plus optional [B, N, X, L] -> [B, N, C]."""
        folded, b, n = _fold(y, hist_exog)  # [B*N, C_in, L]
        raw = self.input_proj(folded.transpose(1, 2))  # [B*N, L, d]
        x = self.norm(self.layers(raw + self.position))
        weights = torch.softmax(self.pool_q(x), dim=1)
        pooled = (weights * x).sum(dim=1)
        h_cnn = self.conv(folded)
        aux = self.aux_readout(torch.cat([h_cnn, pooled, raw[:, -1]], dim=-1))
        return (self.readout(x[:, -1]) + aux).reshape(b, n, self.out_channels)
