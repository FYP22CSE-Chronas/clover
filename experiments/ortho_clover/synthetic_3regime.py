from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from config import CONFIG_ROOT

HERE = Path(__file__).resolve().parent
DATA_ROOT = HERE / "data"
CFG_ROOT = HERE / "configs" / "datasets"


def _build_tree_S(
    n_groups: int = 4, per_group: int = 4
) -> tuple[np.ndarray, list[str], dict]:
    """3-level tree: Total (1) -> Group (n_groups) -> Bottom (n_groups * per_group)."""
    nb = n_groups * per_group
    rows = [np.ones((1, nb), dtype=np.float32)]
    grp = np.zeros((n_groups, nb), dtype=np.float32)
    for g in range(n_groups):
        grp[g, g * per_group : (g + 1) * per_group] = 1.0
    rows.append(grp)
    rows.append(np.eye(nb, dtype=np.float32))
    S = np.vstack(rows)

    names = ["Total"] + [f"G{g}" for g in range(n_groups)]
    bottom_names = [f"G{g}_B{j}" for g in range(n_groups) for j in range(per_group)]
    names.extend(bottom_names)
    slices = {
        "Total": [0, 1],
        "Group": [1, 1 + n_groups],
        "Bottom": [1 + n_groups, 1 + n_groups + nb],
    }
    return S, names, slices


def _true_corr_matrix(regime: str, n_groups: int = 4, per_group: int = 4) -> np.ndarray:
    """Exact ground-truth innovation correlation matrix for each synthetic regime."""
    nb = n_groups * per_group
    R = np.eye(nb, dtype=np.float64)
    if regime == "synth_neg":
        # Zero-sum sibling substitution within pairs (0,1), (2,3) of each group.
        for g in range(n_groups):
            base = g * per_group
            for pair in ((0, 1), (2, 3)):
                i, j = base + pair[0], base + pair[1]
                R[i, j] = R[j, i] = -0.65
    elif regime == "synth_pos":
        # Strong positive common-shock co-movement within groups + mild global tie.
        R[:, :] = 0.15
        for g in range(n_groups):
            s = slice(g * per_group, (g + 1) * per_group)
            R[s, s] = 0.65
        np.fill_diagonal(R, 1.0)
    elif regime == "synth_mixed":
        # Simultaneous negative within-pair substitution (-0.45) AND positive
        # cross-branch correlation (+0.45) between matching positions across groups.
        for g in range(n_groups):
            base = g * per_group
            for pair in ((0, 1), (2, 3)):
                i, j = base + pair[0], base + pair[1]
                R[i, j] = R[j, i] = -0.45
        for pos in range(per_group):
            for g1 in range(n_groups):
                for g2 in range(g1 + 1, n_groups):
                    i, j = g1 * per_group + pos, g2 * per_group + pos
                    R[i, j] = R[j, i] = 0.45
        # Ensure strict positive definiteness via minimal eigenvalue floor.
        vals, vecs = np.linalg.eigh(R)
        vals = np.maximum(vals, 0.08)
        R = vecs @ np.diag(vals) @ vecs.T
        d = np.sqrt(np.diag(R))
        R = R / np.outer(d, d)
    else:
        raise ValueError(f"unknown regime {regime!r}")
    return R


def generate_regime(
    regime: str,
    n_steps: int = 360,
    seed: int = 2026,
    n_groups: int = 4,
    per_group: int = 4,
) -> Path:
    """Generate and write data.csv, agg_mat.csv, true_corr.npy, and YAML config."""
    rng = np.random.default_rng(seed)
    S, names, slices = _build_tree_S(n_groups, per_group)
    nb = n_groups * per_group
    bottom_names = names[-nb:]

    R = _true_corr_matrix(regime, n_groups, per_group)
    chol = np.linalg.cholesky(R)

    # Shared I(1) stochastic trend (triggers Theorem 2 level-encoder alignment in CLOVER).
    drift = 0.15
    trend_step = drift + 0.6 * rng.standard_normal(n_steps)
    common_trend = np.cumsum(trend_step)[:, None]  # [T, 1]

    # Mildly heterogeneous positive loadings gamma_i so levels are co-trending.
    gammas = np.linspace(0.8, 1.3, nb)[None, :]
    season = 4.0 * np.sin(2.0 * np.pi * np.arange(n_steps)[:, None] / 12.0)

    # Stationary AR(1) innovations driven by the exact ground-truth correlation matrix R.
    eps = rng.standard_normal((n_steps, nb)) @ chol.T
    u = np.zeros((n_steps, nb), dtype=np.float64)
    phi = 0.4
    sigma_u = 3.0
    for t in range(1, n_steps):
        u[t] = phi * u[t - 1] + sigma_u * eps[t]

    bottom = 120.0 + gammas * common_trend + season + u
    bottom = np.maximum(bottom, 1.0)
    all_vals = bottom @ S.T

    dates = pd.date_range("1995-01-31", periods=n_steps, freq="ME")
    out_dir = DATA_ROOT / regime
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_vals, index=dates, columns=names).to_csv(out_dir / "data.csv")
    pd.DataFrame(S, index=names, columns=bottom_names).to_csv(out_dir / "agg_mat.csv")
    np.save(out_dir / "true_corr.npy", R)

    CFG_ROOT.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(CONFIG_ROOT) / "default.yaml", CFG_ROOT.parent / "default.yaml")
    rel_dir = f"experiments/ortho_clover/data/{regime}"
    yaml_text = (
        f"name: {regime}\n\n"
        f"data:\n"
        f"  dir: {rel_dir}\n"
        f"  h: 12\n"
        f"  input_size: 36\n"
        f"  split: {{strategy: last_h}}\n"
        f"  levels:\n"
        f"    Total: {slices['Total']}\n"
        f"    Group: {slices['Group']}\n"
        f"    Bottom: {slices['Bottom']}\n\n"
        f"features:\n"
        f"  static: []\n"
        f"  future:\n"
        f"    - {{type: month_dummies}}\n\n"
        f"model:\n"
        f"  temp_conv_channels: 16\n"
        f"  dilations: [1, 2, 4, 8]\n"
        f"  cross_series_hidden: 0\n"
        f"  future_encoder_dim: 12\n"
        f"  horizon_specific_dim: 5\n"
        f"  horizon_agnostic_dim: 10\n"
        f"  n_factors: 8\n\n"
        f"train:\n"
        f"  learning_rate: 1.0e-3\n"
        f"  max_steps: 1000\n"
        f"  early_stop_patience: 4\n"
        f"  val_check_steps: 50\n"
        f"  val_mc_samples: 300\n"
    )
    (CFG_ROOT / f"{regime}.yaml").write_text(yaml_text, encoding="utf-8")
    return out_dir


def main() -> None:
    """Generate all three synthetic regimes for correlation-recovery experiments."""
    for idx, regime in enumerate(("synth_neg", "synth_pos", "synth_mixed")):
        out_dir = generate_regime(regime, seed=2026 + idx)
        R = np.load(out_dir / "true_corr.npy")
        print(
            f"generated {regime:<12} -> {out_dir} "
            f"(min_eig={np.linalg.eigvalsh(R).min():.3f}, "
            f"pair(0,1)={R[0, 1]:+.2f}, cross(0,4)={R[0, 4]:+.2f})"
        )


if __name__ == "__main__":
    main()
