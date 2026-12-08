from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from config import ModelDims
from experiments.ortho_clover.basis import HierarchyBasis, build_hierarchy_basis
from experiments.ortho_clover.bench import _load_dataset_config
from experiments.ortho_clover.losses import OrthoTrainer
from experiments.ortho_clover.network import OrthoCLOVER, OrthoConfig
from model.network import CLOVER
from pipeline.batching import WindowBatcher, hist_feature_stats
from pipeline.runner import forecast_windows, prepare
from training.trainer import Trainer, seed_everything

DOC_FIG_DIR = Path("docs/ortho_clover/figures")
EXP_FIG_DIR = Path("experiments/ortho_clover/figures")
CACHE_PATH = Path("experiments/ortho_clover/results/spectrum_cache.json")

plt.rcParams.update(
    {
        "font.size": 9.0,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _sample_corr(samples: np.ndarray, n_bottom: int) -> np.ndarray:
    bottom = samples[-n_bottom:]  # [Nb, T, N]
    mats = []
    for t in range(bottom.shape[1]):
        x = bottom[:, t, :]
        xc = x - x.mean(axis=-1, keepdims=True)
        sd = np.sqrt((xc**2).mean(axis=-1, keepdims=True)).clip(min=1e-10)
        mats.append((xc @ xc.T) / (x.shape[1] * (sd @ sd.T)))
    corr = np.mean(mats, axis=0)
    np.fill_diagonal(corr, 1.0)
    return corr


def _subspace_spectrum(corr: np.ndarray, basis: HierarchyBasis) -> list[float]:
    """Mean mode variance (Q^T R Q)_mm within each orthogonal subspace block."""
    proj = basis.Q.T @ corr @ basis.Q
    diag = np.diag(proj)
    out = []
    for name in basis.level_names:
        lo, hi = basis.block_slices[name]
        out.append(float(diag[lo:hi].mean()))
    return out


def _fit_and_spectrum(
    dataset: str, seed: int = 0
) -> tuple[HierarchyBasis, list[float], list[float], list[float]]:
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

    train_bottom = ds.bottom[: split.train_end].astype(np.float64)
    col_scales = np.maximum(np.abs(train_bottom).mean(axis=0), 1e-6)
    basis = build_hierarchy_basis(
        ds.S, level_slices=ds.level_slices, col_scales=col_scales
    )

    # Realized first-difference innovation correlation in training tail.
    tail = ds.bottom[max(0, split.train_end - 80) : split.train_end].astype(np.float64)
    du = np.diff(tail, axis=0)
    r_real = np.corrcoef(du, rowvar=False)
    r_real = np.nan_to_num(r_real, nan=0.0)
    np.fill_diagonal(r_real, 1.0)

    # 1. Vanilla CLOVER.
    seed_everything(seed)
    m_base = CLOVER(cfg.model, dims, ds.S, coint_beta=features.coint_beta)
    Trainer(m_base, cfg.train, device="cpu", verbose=False).fit(train_b, val_b)
    s_base = forecast_windows(
        m_base, test_b, cfg.eval.num_samples, cfg.eval, ds.level_slices
    )
    r_base = _sample_corr(s_base, ds.n_bottom)

    # 2. ORCHID.
    seed_everything(seed)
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
    r_ortho = _sample_corr(s_ortho, ds.n_bottom)

    return (
        basis,
        _subspace_spectrum(r_real, basis),
        _subspace_spectrum(r_base, basis),
        _subspace_spectrum(r_ortho, basis),
    )


def main() -> None:
    DOC_FIG_DIR.mkdir(parents=True, exist_ok=True)
    EXP_FIG_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)

    if CACHE_PATH.exists():
        cached = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        lab_dims = cached["labour"]["dims"]
        real_lab = cached["labour"]["real"]
        base_lab = cached["labour"]["base"]
        orch_lab = cached["labour"]["orch"]
        trf_dims = cached["traffic"]["dims"]
        real_trf = cached["traffic"]["real"]
        base_trf = cached["traffic"]["base"]
        orch_trf = cached["traffic"]["orch"]
    else:
        b_lab, real_lab, base_lab, orch_lab = _fit_and_spectrum("labour", seed=0)
        b_trf, real_trf, base_trf, orch_trf = _fit_and_spectrum("traffic", seed=0)
        lab_dims = [
            b_lab.block_slices[k][1] - b_lab.block_slices[k][0] for k in b_lab.level_names
        ]
        trf_dims = [
            b_trf.block_slices[k][1] - b_trf.block_slices[k][0] for k in b_trf.level_names
        ]
        CACHE_PATH.write_text(
            json.dumps(
                {
                    "labour": {
                        "names": list(b_lab.level_names),
                        "dims": lab_dims,
                        "real": real_lab,
                        "base": base_lab,
                        "orch": orch_lab,
                    },
                    "traffic": {
                        "names": list(b_trf.level_names),
                        "dims": trf_dims,
                        "real": real_trf,
                        "base": base_trf,
                        "orch": orch_trf,
                    },
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.35), constrained_layout=True)
    colors = {"real": "#374151", "base": "#DC2626", "orch": "#0D9488"}

    panels = [
        (
            axes[0],
            lab_dims,
            [
                "$\\mathcal{W}_0$\nTotal",
                "$\\mathcal{W}_1$\nGeo",
                "$\\mathcal{W}_2$\nGen/Geo",
                "$\\mathcal{W}_{\\mathrm{con}}$\nContrast",
            ],
            real_lab,
            base_lab,
            orch_lab,
            "(a) Australian Labour ($N_b=32$): Substitution Regime\n"
            "$\\mathcal{W}_{\\mathrm{con}} > \\mathcal{W}_2 \\Rightarrow$ "
            "Negative Sibling Correlation",
            False,
        ),
        (
            axes[1],
            trf_dims,
            [
                "$\\mathcal{W}_0$\nTotal",
                "$\\mathcal{W}_1$\nHalves",
                "$\\mathcal{W}_2$\nQuarters",
                "$\\mathcal{W}_{\\mathrm{con}}$\nContrast",
            ],
            real_trf,
            base_trf,
            orch_trf,
            "(b) SF Traffic ($N_b=200$): Common-Shock Regime\n"
            "$\\mathcal{W}_0 \\gg \\mathcal{W}_{\\mathrm{con}} \\Rightarrow$ "
            "Positive Co-Movement",
            True,
        ),
    ]

    for ax, dims, names, s_real, s_base, s_orch, title, use_log in panels:
        n_blk = len(dims)
        x = np.arange(n_blk)
        w = 0.25
        ax.axhline(
            1.0,
            color="#9CA3AF",
            linestyle="--",
            linewidth=1.0,
            label="Uncorrelated ($R=I$)",
            zorder=1,
        )
        b1 = ax.bar(
            x - w,
            s_real,
            width=w,
            color=colors["real"],
            alpha=0.88,
            label="Realized ($\\Delta b_t$)",
            zorder=3,
        )
        b2 = ax.bar(
            x,
            s_base,
            width=w,
            color=colors["base"],
            alpha=0.85,
            label="CLOVER",
            zorder=3,
        )
        b3 = ax.bar(
            x + w,
            s_orch,
            width=w,
            color=colors["orch"],
            alpha=0.92,
            label="ORCHID (Ours)",
            zorder=3,
        )
        if use_log:
            ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{n}\n($d={d}$)" for n, d in zip(names, dims, strict=True)])
        ax.set_ylabel("Mean Mode Energy  $(Q^\\top R Q)_{mm}$")
        ax.set_title(title, pad=8)
        ax.grid(axis="y", alpha=0.25, zorder=0)

        for bars in (b1, b2, b3):
            for rect in bars:
                h = rect.get_height()
                fmt = f"{h:.1f}" if h >= 10.0 else f"{h:.2f}"
                y_pos = h * 1.08 if use_log else h + 0.08
                ax.text(
                    rect.get_x() + rect.get_width() / 2.0,
                    y_pos,
                    fmt,
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    color="#1F2937",
                )
        if not use_log:
            ax.set_ylim(0, max(max(s_real), max(s_base), max(s_orch)) * 1.18)
        else:
            ax.set_ylim(0.25, max(max(s_real), max(s_base), max(s_orch)) * 2.2)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.10),
        ncol=4,
        frameon=False,
    )

    for out_dir in (EXP_FIG_DIR, DOC_FIG_DIR):
        fig.savefig(out_dir / "fig5_learned_spectrum.pdf", bbox_inches="tight")
        fig.savefig(out_dir / "fig5_learned_spectrum.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote fig5_learned_spectrum to {DOC_FIG_DIR}")


if __name__ == "__main__":
    main()
