from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from config import ModelDims
from experiments.ortho_clover.basis import build_hierarchy_basis
from experiments.ortho_clover.bench import _load_dataset_config
from experiments.ortho_clover.losses import OrthoTrainer
from experiments.ortho_clover.network import OrthoCLOVER, OrthoConfig
from model.network import CLOVER
from pipeline.batching import WindowBatcher, hist_feature_stats
from pipeline.runner import forecast_windows, prepare
from training.trainer import Trainer, seed_everything

DOC_FIG_DIR = Path("docs/ortho_clover/figures")
EXP_FIG_DIR = Path("experiments/ortho_clover/figures")

plt.rcParams.update(
    {
        "font.size": 9.0,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
    }
)


def _sample_corr(samples: np.ndarray, n_bottom: int) -> np.ndarray:
    """Average predicted bottom-level correlation matrix across test horizon steps."""
    bottom = samples[-n_bottom:]  # [Nb, T, N]
    mats = []
    for t in range(bottom.shape[1]):
        x = bottom[:, t, :]
        xc = x - x.mean(axis=-1, keepdims=True)
        sd = np.sqrt((xc**2).mean(axis=-1, keepdims=True)).clip(min=1e-10)
        mats.append((xc @ xc.T) / (x.shape[1] * (sd @ sd.T)))
    R = np.mean(mats, axis=0)
    np.fill_diagonal(R, 1.0)
    return R


def _fit_and_corr(
    dataset: str, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (R_realized, R_clover, R_ortho) [Nb, Nb] for `dataset`."""
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True, warn_only=True)
    cfg = _load_dataset_config(dataset, origins=None, overrides=[])
    ds, features, split = prepare(cfg)
    dims = ModelDims(
        h=cfg.data.h,
        input_size=cfg.data.input_size,
        n_stat_features=features.n_static,
        n_futr_features=features.n_future,
        n_hist_features=features.n_hist,
    )
    hist_stats = hist_feature_stats(features, split.train_end)

    def make_batcher(windows) -> WindowBatcher:
        return WindowBatcher(
            windows,
            features,
            input_size=cfg.data.input_size,
            h=cfg.data.h,
            scaler=cfg.train.scaler,
            device="cpu",
            hist_stats=hist_stats,
        )

    train_b = make_batcher(split.train)
    val_b = make_batcher(split.val)
    test_b = make_batcher(split.test)

    # Realized first-difference innovation correlation over the last 60 training steps.
    tail = ds.bottom[max(0, split.train_end - 60) : split.train_end].astype(np.float64)
    du = np.diff(tail, axis=0)
    R_real = np.corrcoef(du, rowvar=False)
    np.fill_diagonal(R_real, 1.0)

    # 1. Vanilla CLOVER.
    seed_everything(seed)
    m_base = CLOVER(cfg.model, dims, ds.S, coint_beta=features.coint_beta)
    Trainer(m_base, cfg.train, device="cpu", verbose=False).fit(train_b, val_b)
    s_base = forecast_windows(
        m_base, test_b, cfg.eval.num_samples, cfg.eval, ds.level_slices
    )
    R_base = _sample_corr(s_base, ds.n_bottom)

    # 2. OrthoCLOVER.
    seed_everything(seed)
    train_bottom = ds.bottom[: split.train_end].astype(np.float64)
    col_scales = np.maximum(np.abs(train_bottom).mean(axis=0), 1e-6)
    basis = build_hierarchy_basis(
        ds.S, level_slices=ds.level_slices, col_scales=col_scales
    )
    q_t, _ = basis.to_torch(dtype=torch.float32)
    col_scales_t = torch.as_tensor(col_scales, dtype=torch.float32)
    train_mode_std = np.maximum(
        np.diff((train_bottom / col_scales[None, :]) @ basis.Q, axis=0).std(axis=0),
        1e-4,
    )
    m_ortho = OrthoCLOVER(
        cfg.model,
        dims,
        ds.S,
        basis=basis,
        ortho=OrthoConfig(subspace_factors=8, energy_weight=0.25),
        col_scales=col_scales,
        train_mode_std=train_mode_std,
        coint_beta=features.coint_beta,
    )
    OrthoTrainer(
        m_ortho,
        cfg.train,
        Q=q_t,
        col_scales=col_scales_t,
        energy_weight=0.25,
        device="cpu",
        verbose=False,
    ).fit(train_b, val_b)
    s_ortho = forecast_windows(
        m_ortho, test_b, cfg.eval.num_samples, cfg.eval, ds.level_slices
    )
    R_ortho = _sample_corr(s_ortho, ds.n_bottom)
    return R_real, R_base, R_ortho


def main() -> None:
    """Generate Fig. 4 correlation heatmaps and copy all figures to docs/ortho_clover/."""
    DOC_FIG_DIR.mkdir(parents=True, exist_ok=True)
    EXP_FIG_DIR.mkdir(parents=True, exist_ok=True)

    rows_data = [
        ("Synthetic-RIC ($N_b=16$)", *_fit_and_corr("synthetic_ric", seed=0)),
        ("Australian Labour ($N_b=32$)", *_fit_and_corr("labour", seed=0)),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(9.6, 5.8), constrained_layout=True)
    col_titles = [
        "Realized Innovations ($\\Delta b_t$)",
        "CLOVER (Spurious Positive)",
        "ORCHID (Ours)",
    ]

    im = None
    for row_idx, (row_label, r_real, r_base, r_ortho) in enumerate(rows_data):
        for col_idx, mat in enumerate((r_real, r_base, r_ortho)):
            ax = axes[row_idx, col_idx]
            # Mask diagonal slightly for cleaner visual focus on off-diagonal structure.
            disp = mat.copy()
            np.fill_diagonal(disp, np.nan)
            im = ax.imshow(
                disp, cmap="RdBu_r", vmin=-0.75, vmax=0.75, interpolation="none"
            )
            if row_idx == 0:
                ax.set_title(col_titles[col_idx])
            if col_idx == 0:
                ax.set_ylabel(row_label)
            ax.set_xticks([])
            ax.set_yticks([])

    assert im is not None
    cbar = fig.colorbar(im, ax=axes, shrink=0.82, pad=0.02)
    cbar.set_label("Pairwise Bottom-Series Correlation")

    for out_dir in (EXP_FIG_DIR, DOC_FIG_DIR):
        fig.savefig(out_dir / "fig4_correlation_heatmaps.pdf", bbox_inches="tight")
        fig.savefig(
            out_dir / "fig4_correlation_heatmaps.png", dpi=300, bbox_inches="tight"
        )
    plt.close(fig)

    # Sync figures 1-3 into docs/ortho_clover/figures/ for a self-contained folder.
    for p in EXP_FIG_DIR.glob("fig*.pdf"):
        shutil.copyfile(p, DOC_FIG_DIR / p.name)
    for p in EXP_FIG_DIR.glob("fig*.png"):
        shutil.copyfile(p, DOC_FIG_DIR / p.name)
    print(f"wrote heatmaps and synced figures to {DOC_FIG_DIR}")


if __name__ == "__main__":
    main()
