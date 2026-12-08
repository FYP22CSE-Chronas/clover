from __future__ import annotations

from pathlib import Path

from config import load_config
from data.csv_source import load_csv_hierarchy
from experiments.ortho_clover.basis import (
    build_hierarchy_basis,
    covariance_identifiability,
    verify_basis_invariants,
)

CORE_DATASETS = (
    "labour",
    "prison",
    "tourism_small",
    "tourism_large",
    "traffic",
    "wiki2",
    "police",
    "aus_retail",
    "us_deaths",
    "sim_groups",
    "sim_labour",
)


def main() -> None:
    """Print exact Theorem 1 identifiability & basis verification across datasets."""
    header = (
        f"{'Dataset':<15} {'Nb':>4} {'Na':>4} {'rk(A)':>5} {'ker(A)':>6} "
        f"{'OffDiag':>7} {'IdOff':>6} {'NullDim':>7} {'Unid%':>7} "
        f"{'OrthoErr':>9} {'LvlLeak':>9}"
    )
    print(header)
    print("-" * len(header))

    for name in CORE_DATASETS:
        cfg_path = Path("configs/datasets") / f"{name}.yaml"
        if not cfg_path.exists():
            continue
        cfg = load_config(name)
        data_dir = Path(cfg.data.dir)
        if not (data_dir / "agg_mat.csv").exists():
            continue
        ds = load_csv_hierarchy(cfg.data)
        rep = covariance_identifiability(ds.S)
        basis = build_hierarchy_basis(ds.S, level_slices=ds.level_slices)
        inv = verify_basis_invariants(ds.S, basis, level_slices=ds.level_slices)
        print(
            f"{name:<15} {rep.n_bottom:>4d} {rep.n_agg:>4d} {rep.rank_agg:>5d} "
            f"{rep.contrast_dim:>6d} {rep.offdiag_dof:>7d} {rep.offdiag_identified:>6d} "
            f"{rep.nullspace_dim:>7d} {100.0 * rep.unidentified_offdiag_frac:>6.2f}% "
            f"{inv['orthogonality_err']:>9.2e} {inv['level_leakage']:>9.2e}"
        )


if __name__ == "__main__":
    main()
