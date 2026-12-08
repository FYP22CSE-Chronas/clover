from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from config import load_config
from data.csv_source import load_csv_hierarchy
from experiments.ortho_clover.basis import (
    build_hierarchy_basis,
    covariance_identifiability,
    verify_basis_invariants,
)
from training.losses import gaussian_crps


def _two_level_tree(
    children_per_group: tuple[int, ...],
) -> tuple[np.ndarray, dict[str, tuple[int, int]]]:
    nb = sum(children_per_group)
    n_groups = len(children_per_group)
    rows = [np.ones((1, nb), dtype=np.float64)]
    groups = np.zeros((n_groups, nb), dtype=np.float64)
    cursor = 0
    for g, size in enumerate(children_per_group):
        groups[g, cursor : cursor + size] = 1.0
        cursor += size
    rows.append(groups)
    rows.append(np.eye(nb, dtype=np.float64))
    S = np.vstack(rows)
    slices = {
        "Total": (0, 1),
        "Group": (1, 1 + n_groups),
        "Bottom": (1 + n_groups, 1 + n_groups + nb),
    }
    return S, slices


def test_hadamard_rank_matches_bruteforce_kronecker() -> None:
    S, _ = _two_level_tree((3, 3, 2))
    rep = covariance_identifiability(S)

    # Brute-force sensing matrix M with rows vec(s_j s_j^T).
    M = np.stack([np.outer(row, row).reshape(-1) for row in S], axis=0)
    brute_rank = int(np.linalg.matrix_rank(M, tol=1e-9))

    assert rep.sensing_rank == brute_rank
    assert rep.nullspace_dim == rep.sym_dof - brute_rank
    assert rep.nullspace_dim >= rep.lower_bound_nullspace


def test_theorem1_opposite_sign_covariances_have_identical_hcrps() -> None:
    # Two groups of 2 siblings each: cousin cross-covariance shift lies in ker(A_S).
    S, _ = _two_level_tree((2, 2))
    base = np.eye(4, dtype=np.float64)
    delta = np.array(
        [
            [0.0, 0.0, 0.4, -0.4],
            [0.0, 0.0, -0.4, 0.4],
            [0.4, -0.4, 0.0, 0.0],
            [-0.4, 0.4, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    sigma_pos = base + delta
    sigma_neg = base - delta
    assert np.all(np.linalg.eigvalsh(sigma_pos) > 0)
    assert np.all(np.linalg.eigvalsh(sigma_neg) > 0)
    # Opposite sign on cousin pair (0, 2).
    assert sigma_pos[0, 2] > 0 and sigma_neg[0, 2] < 0

    var_pos = np.diag(S @ sigma_pos @ S.T)
    var_neg = np.diag(S @ sigma_neg @ S.T)
    np.testing.assert_allclose(var_pos, var_neg, atol=1e-12)

    mu = torch.zeros(S.shape[0], dtype=torch.float64)
    y = torch.linspace(-1.0, 1.0, S.shape[0], dtype=torch.float64)
    crps_pos = gaussian_crps(mu, torch.sqrt(torch.tensor(var_pos)), y).sum()
    crps_neg = gaussian_crps(mu, torch.sqrt(torch.tensor(var_neg)), y).sum()
    assert torch.isclose(crps_pos, crps_neg, atol=1e-12)


def test_proposition3_automatic_sign_switching_and_zero_leakage() -> None:
    S = np.array(
        [
            [1.0, 1.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ],
        dtype=np.float64,
    )
    slices = {"Total": (0, 1), "Bottom": (1, 3)}
    basis = build_hierarchy_basis(S, level_slices=slices)
    assert basis.n_agg_modes == 1
    assert basis.n_contrast_modes == 1

    # Cointegrated regime: contrast variance > aggregate variance -> negative cov.
    d_parent, d_con_big = 0.5, 1.5
    sigma_coint = basis.Q @ np.diag([d_parent**2, d_con_big**2]) @ basis.Q.T
    assert sigma_coint[0, 1] < 0.0
    np.testing.assert_allclose(
        sigma_coint[0, 1], 0.5 * (d_parent**2 - d_con_big**2), atol=1e-12
    )

    # Common-shock regime: aggregate variance > contrast variance -> positive cov.
    d_con_small = 0.1
    sigma_common = basis.Q @ np.diag([d_parent**2, d_con_small**2]) @ basis.Q.T
    assert sigma_common[0, 1] > 0.0
    np.testing.assert_allclose(
        sigma_common[0, 1], 0.5 * (d_parent**2 - d_con_small**2), atol=1e-12
    )

    # Aggregate variance Var(b1 + b2) = 2 * d_parent^2 is strictly invariant to d_con.
    var_total_coint = float(S[0] @ sigma_coint @ S[0])
    var_total_common = float(S[0] @ sigma_common @ S[0])
    np.testing.assert_allclose(var_total_coint, 2.0 * d_parent**2, atol=1e-12)
    np.testing.assert_allclose(var_total_common, 2.0 * d_parent**2, atol=1e-12)


@pytest.mark.parametrize("dataset", ["labour", "prison", "tourism_large", "traffic"])
@pytest.mark.parametrize("order", ["coarseness", "config"])
def test_real_hierarchies_invariants(dataset: str, order: str) -> None:
    cfg = load_config(dataset)
    data_dir = Path(cfg.data.dir)
    if not (data_dir / "agg_mat.csv").exists():
        pytest.skip(f"{dataset} raw files not present")

    ds = load_csv_hierarchy(cfg.data)
    basis = build_hierarchy_basis(ds.S, level_slices=ds.level_slices, order=order)
    inv = verify_basis_invariants(ds.S, basis, level_slices=ds.level_slices)
    rep = covariance_identifiability(ds.S)

    assert basis.Q.shape == (ds.n_bottom, ds.n_bottom)
    assert basis.n_agg_modes == rep.rank_agg
    assert basis.n_contrast_modes == rep.contrast_dim
    assert inv["orthogonality_err"] < 1e-12
    assert inv["contrast_leakage"] < 1e-12
    assert inv["level_leakage"] < 1e-12
    assert rep.nullspace_dim >= rep.lower_bound_nullspace

    q_t, depth_t = basis.to_torch()
    assert q_t.shape == (ds.n_bottom, ds.n_bottom)
    assert depth_t.shape == (ds.n_bottom,)


def test_validation_errors() -> None:
    with pytest.raises(ValueError, match="identity block"):
        build_hierarchy_basis(np.ones((3, 2)))
    with pytest.raises(ValueError, match="order must be"):
        S, slices = _two_level_tree((2, 2))
        build_hierarchy_basis(S, level_slices=slices, order="bogus")
