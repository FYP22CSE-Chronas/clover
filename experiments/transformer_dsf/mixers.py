from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from contracts import ScaleStats
from model.mixers import MIXERS, CrossSeriesMixer

MAX_DEPTH_BUCKETS = 12
MAX_LCA_BUCKETS = 6
# 0: self, 1: ancestor, 2: descendant, 3: overlap,
# 4..(4 + MAX_LCA_BUCKETS - 1): disjoint with LCA depth bucket,
# 4 + MAX_LCA_BUCKETS: disjoint (deep or no common ancestor).
NUM_RELATIONS = 4 + MAX_LCA_BUCKETS + 1


def _choose_heads(d_model: int, requested: int) -> int:
    """Largest divisor of `d_model` that is <= `requested`."""
    for h in range(min(requested, d_model), 0, -1):
        if d_model % h == 0:
            return h
    return 1


def compute_hierarchy_structure(
    S: Tensor | np.ndarray,
) -> tuple[Tensor, Tensor]:
    """Derive per-node depth [N] and pairwise relation IDs [N, N] from S.

    Nodes follow S's row order: aggregates 0..Na-1, then bottoms Na..Na+Nb-1.
    Relation classes:
      0: self (i == j)
      1: i is strict ancestor of j (desc[i] contains desc[j])
      2: i is strict descendant of j (desc[j] contains desc[i])
      3: partial overlap (share >= 1 bottom, neither contains the other)
      4..4+MAX_LCA_BUCKETS-1: disjoint bottoms, bucketed by LCA depth
      4+MAX_LCA_BUCKETS: disjoint bottoms, deep LCA or no common ancestor
    """
    S_t = torch.as_tensor(S, dtype=torch.float32)
    n_hierarchy, n_bottom = S_t.shape
    desc = S_t > 0  # [N, Nb]
    sizes = desc.sum(dim=1)  # [N]
    inter = desc.float() @ desc.float().T  # [N, N]

    # i contains j iff |desc[i] ∩ desc[j]| == |desc[j]|
    i_contains_j = (inter == sizes[None, :].float()) & (sizes[None, :] > 0)
    strict_anc = i_contains_j & (sizes[:, None] > sizes[None, :])
    node_depth = strict_anc.sum(dim=0).clamp(max=MAX_DEPTH_BUCKETS - 1).long()

    # Lowest common ancestor depth for every pair (i, j)
    # An ancestor k covers both i and j iff strict_anc_or_eq[k, i] & strict_anc_or_eq[k, j]
    anc_or_eq = i_contains_j  # [N, N], anc_or_eq[k, i] == True if k covers i
    both_covered = anc_or_eq[:, :, None] & anc_or_eq[:, None, :]  # [N, N, N]
    inf_size = float(n_bottom + 1)
    cand_sizes = torch.where(
        both_covered, sizes[:, None, None].float(), inf_size
    )
    min_size, lca_idx = cand_sizes.min(dim=0)  # [N, N]
    has_lca = min_size < inf_size
    lca_depth = node_depth[lca_idx]

    rel = torch.full(
        (n_hierarchy, n_hierarchy),
        fill_value=4 + MAX_LCA_BUCKETS,
        dtype=torch.long,
    )
    disjoint = inter == 0
    lca_bucket = (4 + lca_depth.clamp(max=MAX_LCA_BUCKETS - 1)).long()
    rel = torch.where(disjoint & has_lca, lca_bucket, rel)

    overlap = (inter > 0) & (~strict_anc) & (~strict_anc.T)
    rel = torch.where(overlap, torch.tensor(3, dtype=torch.long), rel)
    rel = torch.where(strict_anc.T, torch.tensor(2, dtype=torch.long), rel)
    rel = torch.where(strict_anc, torch.tensor(1, dtype=torch.long), rel)
    rel.fill_diagonal_(0)
    return node_depth, rel


class _MultiHeadAttentionWithBias(nn.Module):
    """Multi-head attention supporting an additive [n_heads, Q, K] structural bias."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, q: Tensor, k: Tensor, v: Tensor, attn_bias: Tensor | None = None
    ) -> Tensor:
        b, nq, _ = q.shape
        nk = k.shape[1]
        qh = self.q_proj(q).view(b, nq, self.n_heads, self.head_dim).transpose(1, 2)
        kh = self.k_proj(k).view(b, nk, self.n_heads, self.head_dim).transpose(1, 2)
        vh = self.v_proj(v).view(b, nk, self.n_heads, self.head_dim).transpose(1, 2)

        scores = (qh @ kh.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if attn_bias is not None:
            scores = scores + attn_bias.unsqueeze(0)
        attn = self.dropout(torch.softmax(scores, dim=-1))
        out = (attn @ vh).transpose(1, 2).contiguous().view(b, nq, self.d_model)
        return self.out_proj(out)


class _SelfAttnBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = _MultiHeadAttentionWithBias(d_model, n_heads, dropout=dropout)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
        )
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: Tensor, attn_bias: Tensor) -> Tensor:
        h = self.norm1(x)
        x = x + self.drop1(self.attn(h, h, h, attn_bias=attn_bias))
        x = x + self.drop2(self.ffn(self.norm2(x)))
        return x


class _CrossAttnBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.attn = _MultiHeadAttentionWithBias(d_model, n_heads, dropout=dropout)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
        )
        self.drop2 = nn.Dropout(dropout)

    def forward(self, q: Tensor, kv: Tensor, attn_bias: Tensor) -> Tensor:
        qn = self.norm_q(q)
        kvn = self.norm_kv(kv)
        q = q + self.drop1(self.attn(qn, kvn, kvn, attn_bias=attn_bias))
        q = q + self.drop2(self.ffn(self.norm2(q)))
        return q


@MIXERS.register("hier_reconcile_transformer")
class HierReconcileTransformerMixer(nn.Module):
    """FRT-inspired hierarchical reconcile transformer mixer.

    Stage 1 (All-level encoder): self-attention over all N = Na + Nb hierarchy nodes
    with an S-derived structural attention bias and per-node magnitude features.
    Stage 2 (Reconcile cross-attention): bottom-level queries cross-attend to all N
    refined nodes to build an all-level condition for the decoder and DSF head.

    Zero-initialized output projection ensures the module is an exact identity
    passthrough at step 0. `hidden_size=0` disables the transformer completely.
    """

    N_SCALE_FEATURES = 2

    def __init__(
        self,
        n_hierarchy: int,
        n_bottom: int,
        channels: int,
        hidden_size: int,
        S: Tensor | np.ndarray,
        n_heads: int = 4,
        n_enc_layers: int = 1,
        n_dec_layers: int = 1,
        dropout: float = 0.1,
        scale_features: bool = True,
        reconcile: bool = True,
        use_node_embed: bool = False,
        reconcile_agg_only: bool = True,
    ) -> None:
        super().__init__()
        S_t = torch.as_tensor(S, dtype=torch.float32)
        if tuple(S_t.shape) != (n_hierarchy, n_bottom):
            raise ValueError(
                f"S has shape {tuple(S_t.shape)}, expected ({n_hierarchy}, {n_bottom})"
            )
        self.n_hierarchy = n_hierarchy
        self.n_bottom = n_bottom
        self.n_agg = n_hierarchy - n_bottom
        self.channels = channels
        self.out_channels = channels
        self.enabled = hidden_size > 0
        self.scale_features = scale_features
        self.reconcile = reconcile
        self.use_node_embed = use_node_embed
        self.reconcile_agg_only = reconcile_agg_only and self.n_agg > 0

        if not self.enabled:
            return

        d_model = hidden_size
        heads = _choose_heads(d_model, n_heads)
        self.d_model = d_model
        self.n_heads = heads

        node_depth, rel_ids = compute_hierarchy_structure(S_t)
        self.register_buffer("S", S_t, persistent=False)
        self.register_buffer("node_depth", node_depth, persistent=False)
        self.register_buffer("rel_ids", rel_ids, persistent=False)

        self.in_proj = nn.Linear(channels, d_model)
        if use_node_embed:
            self.node_embed = nn.Embedding(n_hierarchy, d_model)
            nn.init.normal_(self.node_embed.weight, std=0.02)
        else:
            self.node_embed = None
        self.level_embed = nn.Embedding(MAX_DEPTH_BUCKETS, d_model)
        nn.init.normal_(self.level_embed.weight, std=0.02)

        self.mag_proj = (
            nn.Linear(self.N_SCALE_FEATURES, d_model) if scale_features else None
        )
        self.enc_rel_bias = nn.Embedding(NUM_RELATIONS, heads)
        nn.init.zeros_(self.enc_rel_bias.weight)

        self.enc_layers = nn.ModuleList(
            [_SelfAttnBlock(d_model, heads, dropout=dropout) for _ in range(n_enc_layers)]
        )

        if reconcile and n_dec_layers > 0:
            self.dec_rel_bias = nn.Embedding(NUM_RELATIONS, heads)
            nn.init.zeros_(self.dec_rel_bias.weight)
            self.dec_layers = nn.ModuleList(
                [
                    _CrossAttnBlock(d_model, heads, dropout=dropout)
                    for _ in range(n_dec_layers)
                ]
            )
        else:
            self.dec_rel_bias = None
            self.dec_layers = None

        self.out_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, channels)
        # Exact identity passthrough at initialization.
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def _magnitude_features(self, h: Tensor, stats: ScaleStats | None) -> Tensor:
        """[B, N, 2] per-node (relative log scale, asinh(loc / scale))."""
        if stats is None:
            return h.new_zeros(h.shape[0], self.n_hierarchy, self.N_SCALE_FEATURES)
        loc_b = stats.loc[:, 0, :]  # [B, Nb]
        scale_b = stats.scale[:, 0, :]  # [B, Nb]
        loc = torch.einsum("ij,bj->bi", self.S, loc_b)  # [B, N]
        scale = torch.einsum("ij,bj->bi", self.S, scale_b).clamp_min(1e-8)
        log_scale = scale.log()
        relative = log_scale - log_scale.mean(dim=1, keepdim=True)
        return torch.stack([relative, torch.asinh(loc / scale)], dim=-1)

    def forward(self, h: Tensor, stats: ScaleStats | None = None) -> Tensor:
        """[B, Na+Nb, C] -> [B, Nb, C]; `stats` are the window's [B, 1, Nb] loc/scale."""
        residual = h[:, -self.n_bottom :, :]
        if not self.enabled:
            return residual

        x = self.in_proj(h) + self.level_embed(self.node_depth).unsqueeze(0)
        if self.node_embed is not None:
            node_idx = torch.arange(self.n_hierarchy, device=h.device)
            x = x + self.node_embed(node_idx).unsqueeze(0)
        if self.mag_proj is not None:
            x = x + self.mag_proj(self._magnitude_features(h, stats))

        enc_bias = self.enc_rel_bias(self.rel_ids).permute(2, 0, 1)  # [H, N, N]
        for layer in self.enc_layers:
            x = layer(x, enc_bias)

        x_bot = x[:, -self.n_bottom :, :]
        if self.dec_layers is not None and self.dec_rel_bias is not None:
            if self.reconcile_agg_only:
                kv = x[:, : self.n_agg, :]
                rel_slice = self.rel_ids[-self.n_bottom :, : self.n_agg]
            else:
                kv = x
                rel_slice = self.rel_ids[-self.n_bottom :, :]
            dec_bias = self.dec_rel_bias(rel_slice).permute(2, 0, 1)
            for layer in self.dec_layers:
                x_bot = layer(x_bot, kv, dec_bias)

        return residual + self.out_proj(self.out_norm(x_bot))


@MIXERS.register("hier_self_transformer")
class HierSelfTransformerMixer(HierReconcileTransformerMixer):
    """Ablation (T1a): Stage 1 all-level self-attention only, no reconcile cross-attention."""

    def __init__(self, *args, **kwargs) -> None:
        kwargs["reconcile"] = False
        super().__init__(*args, **kwargs)


@MIXERS.register("hybrid_hier_transformer")
class HybridHierTransformerMixer(nn.Module):
    """Combines CrossSeriesMixer (global series-specific coordination for upper
    levels) with HierReconcileTransformerMixer (zero-init S-aware attention for
    bottom-level refinement).
    """

    def __init__(
        self,
        n_hierarchy: int,
        n_bottom: int,
        channels: int,
        hidden_size: int,
        S: Tensor | np.ndarray,
        **kwargs,
    ) -> None:
        super().__init__()
        self.n_bottom = n_bottom
        self.out_channels = channels
        self.mlp_mixer = CrossSeriesMixer(
            n_hierarchy=n_hierarchy,
            n_bottom=n_bottom,
            channels=channels,
            hidden_size=hidden_size,
        )
        self.trans_mixer = HierReconcileTransformerMixer(
            n_hierarchy=n_hierarchy,
            n_bottom=n_bottom,
            channels=channels,
            hidden_size=hidden_size,
            S=S,
            **kwargs,
        )

    def forward(self, h: Tensor, stats: ScaleStats | None = None) -> Tensor:
        residual = h[:, -self.n_bottom :, :]
        mlp_out = self.mlp_mixer(h)
        trans_out = self.trans_mixer(h, stats)
        return mlp_out + (trans_out - residual)
