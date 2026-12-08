from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor


@dataclass(frozen=True)
class HierarchyBasis:
    """Multi-resolution orthonormal basis Q = [Q_0, ..., Q_M] derived purely from S.

    Columns partition R^{Nb} into nested aggregate detail subspaces W_0, ..., W_{L-1}
    spanning row(A), followed by the compositional contrast nullspace W_con = ker(A).
    """

    Q: np.ndarray
    level_names: tuple[str, ...]
    block_slices: dict[str, tuple[int, int]]
    mode_depth: np.ndarray
    n_agg_modes: int
    n_contrast_modes: int
    order: str

    @property
    def n_bottom(self) -> int:
        return int(self.Q.shape[0])

    @property
    def n_levels(self) -> int:
        return len(self.level_names)

    def to_torch(
        self,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> tuple[Tensor, Tensor]:
        """Return (Q [Nb, Nb], mode_depth [Nb]) as torch tensors."""
        q_t = torch.as_tensor(self.Q, dtype=dtype, device=device)
        d_t = torch.as_tensor(self.mode_depth, dtype=torch.long, device=device)
        return q_t, d_t


@dataclass(frozen=True)
class IdentifiabilityReport:
    """Exact covariance identifiability diagnostics for summed hierarchical CRPS."""

    n_hierarchy: int
    n_agg: int
    n_bottom: int
    rank_agg: int
    contrast_dim: int
    sym_dof: int
    offdiag_dof: int
    sensing_rank: int
    offdiag_identified: int
    nullspace_dim: int
    unidentified_offdiag_frac: float
    lower_bound_nullspace: int


def _validate_S(S: np.ndarray | Tensor) -> np.ndarray:
    arr = np.asarray(S, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < arr.shape[1]:
        raise ValueError(f"S must have shape [Na+Nb, Nb] with Na >= 0; got {arr.shape}")
    nb = arr.shape[1]
    eye_err = float(np.max(np.abs(arr[-nb:] - np.eye(nb, dtype=np.float64))))
    if eye_err > 1e-6:
        raise ValueError(
            f"trailing {nb} rows of S must be the identity block; max err {eye_err:.2e}"
        )
    return arr


def _orthonormal_columns(mat: np.ndarray, prev: np.ndarray, tol: float) -> np.ndarray:
    """Orthonormal basis for the row space of `mat` orthogonal to columns of `prev`."""
    proj = mat.copy()
    if prev.shape[1] > 0:
        # Two passes of Gram-Schmidt prevent numerical loss of orthogonality.
        proj = proj - (proj @ prev) @ prev.T
        proj = proj - (proj @ prev) @ prev.T

    _, svals, vt = np.linalg.svd(proj, full_matrices=False)
    if svals.size == 0 or svals[0] <= tol:
        return np.zeros((mat.shape[1], 0), dtype=np.float64)

    cutoff = tol * max(float(svals[0]), 1.0)
    cols = vt[svals > cutoff].T  # [Nb, r]
    if cols.shape[1] == 0:
        return cols

    if prev.shape[1] > 0:
        cols = cols - prev @ (prev.T @ cols)
        cols = cols - prev @ (prev.T @ cols)
        cols, _ = np.linalg.qr(cols, mode="reduced")
    return cols


def _aggregate_level_blocks(
    A: np.ndarray,
    level_slices: Mapping[str, tuple[int, int]] | None,
    order: str,
) -> list[tuple[str, np.ndarray]]:
    n_agg, n_bottom = A.shape
    if n_agg == 0:
        return []
    if level_slices is None:
        return [("aggregate", A)]

    blocks: list[tuple[str, int, np.ndarray]] = []
    for idx, (name, (start, stop)) in enumerate(level_slices.items()):
        if start == n_agg and stop == n_agg + n_bottom:
            continue
        if stop > n_agg:
            raise ValueError(
                f"aggregate level {name!r} spans [{start}, {stop}) beyond Na={n_agg}"
            )
        blocks.append((name, idx, A[start:stop]))

    if order == "coarseness":
        # Coarsest aggregates first so crossed levels sit at their true granularity.
        blocks.sort(
            key=lambda item: (-float(np.abs(item[2]).sum(axis=1).mean()), item[1])
        )
    elif order != "config":
        raise ValueError(f"order must be 'coarseness' or 'config'; got {order!r}")
    return [(name, rows) for name, _, rows in blocks]


def build_hierarchy_basis(
    S: np.ndarray | Tensor,
    level_slices: Mapping[str, tuple[int, int]] | None = None,
    order: str = "coarseness",
    col_scales: np.ndarray | Tensor | None = None,
    tol: float = 1e-9,
) -> HierarchyBasis:
    """Build the multi-resolution orthonormal basis Q = [Q_0, ..., Q_L, Q_con] from S.

    When `col_scales` ([Nb], positive) is provided, orthogonalizes the scale-weighted
    aggregation matrix `A @ diag(col_scales)` so zero-leakage holds in raw units while
    coordinates live in unit-scale standardized space (preventing large series from
    polluting small series' marginal variances).
    """
    S_arr = _validate_S(S)
    n_hierarchy, n_bottom = S_arr.shape
    n_agg = n_hierarchy - n_bottom
    A = S_arr[:n_agg]
    if col_scales is not None:
        scales = np.asarray(col_scales, dtype=np.float64)
        if scales.shape != (n_bottom,) or np.any(scales <= 0):
            raise ValueError(
                f"col_scales must be positive shape ({n_bottom},); got {scales.shape}"
            )
        A = A * scales[None, :]

    agg_blocks = _aggregate_level_blocks(A, level_slices, order=order)
    Q_accum = np.zeros((n_bottom, 0), dtype=np.float64)
    level_names: list[str] = []
    block_slices: dict[str, tuple[int, int]] = {}
    depths: list[int] = []

    for name, rows in agg_blocks:
        cols = _orthonormal_columns(rows, Q_accum, tol=tol)
        if cols.shape[1] == 0:
            continue
        start = Q_accum.shape[1]
        stop = start + cols.shape[1]
        depth_id = len(level_names)
        level_names.append(name)
        block_slices[name] = (start, stop)
        depths.extend([depth_id] * cols.shape[1])
        Q_accum = np.concatenate([Q_accum, cols], axis=1)

    n_agg_modes = Q_accum.shape[1]
    n_contrast_modes = n_bottom - n_agg_modes

    if n_contrast_modes > 0:
        proj_null = np.eye(n_bottom, dtype=np.float64) - Q_accum @ Q_accum.T
        _, svals, vt = np.linalg.svd(proj_null, full_matrices=False)
        null_cols = vt[svals > 0.5].T
        if null_cols.shape[1] != n_contrast_modes:
            raise RuntimeError(
                f"expected {n_contrast_modes} nullspace modes, got {null_cols.shape[1]}"
            )
        if n_agg_modes > 0:
            null_cols = null_cols - Q_accum @ (Q_accum.T @ null_cols)
            null_cols, _ = np.linalg.qr(null_cols, mode="reduced")
        depth_id = len(level_names)
        level_names.append("contrast")
        block_slices["contrast"] = (n_agg_modes, n_bottom)
        depths.extend([depth_id] * n_contrast_modes)
        Q_full = np.concatenate([Q_accum, null_cols], axis=1)
    else:
        Q_full = Q_accum

    if Q_full.shape != (n_bottom, n_bottom):
        raise RuntimeError(
            f"basis shape {Q_full.shape} does not match ({n_bottom}, {n_bottom})"
        )

    return HierarchyBasis(
        Q=Q_full,
        level_names=tuple(level_names),
        block_slices=block_slices,
        mode_depth=np.asarray(depths, dtype=np.int64),
        n_agg_modes=n_agg_modes,
        n_contrast_modes=n_contrast_modes,
        order=order,
    )


def covariance_identifiability(
    S: np.ndarray | Tensor, tol: float = 1e-9
) -> IdentifiabilityReport:
    """Compute exact covariance identifiability of summed HCRPS via (S S^T)^{odot 2}.

    Each row s_j of S senses <s_j s_j^T, Sigma>_F, whose Gram matrix is
    G_{jk} = tr(s_j s_j^T s_k s_k^T) = (s_j^T s_k)^2. Thus rank(A_S) = rank(G).
    """
    S_arr = _validate_S(S)
    n_hierarchy, n_bottom = S_arr.shape
    n_agg = n_hierarchy - n_bottom
    A = S_arr[:n_agg]

    rank_agg = int(np.linalg.matrix_rank(A, tol=tol)) if n_agg > 0 else 0
    contrast_dim = n_bottom - rank_agg
    sym_dof = n_bottom * (n_bottom + 1) // 2
    offdiag_dof = n_bottom * (n_bottom - 1) // 2

    gram = (S_arr @ S_arr.T) ** 2
    eigvals = np.linalg.eigvalsh(gram)
    max_eig = float(eigvals[-1]) if eigvals.size > 0 else 0.0
    sensing_rank = int(np.sum(eigvals > tol * max(max_eig, 1.0)))

    offdiag_identified = max(0, sensing_rank - n_bottom)
    nullspace_dim = max(0, sym_dof - sensing_rank)
    unidentified_frac = (
        float(nullspace_dim) / float(offdiag_dof) if offdiag_dof > 0 else 0.0
    )
    lower_bound = max(0, offdiag_dof - n_agg)

    return IdentifiabilityReport(
        n_hierarchy=n_hierarchy,
        n_agg=n_agg,
        n_bottom=n_bottom,
        rank_agg=rank_agg,
        contrast_dim=contrast_dim,
        sym_dof=sym_dof,
        offdiag_dof=offdiag_dof,
        sensing_rank=sensing_rank,
        offdiag_identified=offdiag_identified,
        nullspace_dim=nullspace_dim,
        unidentified_offdiag_frac=unidentified_frac,
        lower_bound_nullspace=lower_bound,
    )


def verify_basis_invariants(
    S: np.ndarray | Tensor,
    basis: HierarchyBasis,
    level_slices: Mapping[str, tuple[int, int]] | None = None,
    col_scales: np.ndarray | Tensor | None = None,
) -> dict[str, float]:
    """Measure numerical orthonormality, ker(A) zero-leakage, and per-level decoupling."""
    S_arr = _validate_S(S)
    n_bottom = S_arr.shape[1]
    n_agg = S_arr.shape[0] - n_bottom
    A = S_arr[:n_agg]
    if col_scales is not None:
        A = A * np.asarray(col_scales, dtype=np.float64)[None, :]
    Q = basis.Q

    ortho_err = float(np.max(np.abs(Q.T @ Q - np.eye(n_bottom, dtype=np.float64))))
    if basis.n_contrast_modes > 0 and n_agg > 0:
        Q_con = Q[:, basis.n_agg_modes :]
        contrast_leak = float(np.max(np.abs(A @ Q_con)))
    else:
        contrast_leak = 0.0

    level_leak = 0.0
    if n_agg > 0 and level_slices is not None:
        agg_blocks = _aggregate_level_blocks(A, level_slices, order=basis.order)
        rank_by_name = {name: i for i, name in enumerate(basis.level_names)}
        for name, rows in agg_blocks:
            if name not in rank_by_name:
                continue
            stop = basis.block_slices[name][1]
            if stop < n_bottom:
                leak = float(np.max(np.abs(rows @ Q[:, stop:])))
                level_leak = max(level_leak, leak)

    return {
        "orthogonality_err": ortho_err,
        "contrast_leakage": contrast_leak,
        "level_leakage": level_leak,
    }
