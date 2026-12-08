from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import load_config
from data.csv_source import load_csv_hierarchy
from experiments.ortho_clover.basis import covariance_identifiability

RESULTS_DIR = Path("experiments/ortho_clover/results")
FIG_DIR = Path("experiments/ortho_clover/figures")
DOC_FIG_DIR = Path("docs/ortho_clover/figures")

# Clean publication typography.
plt.rcParams.update(
    {
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _load_jsonl(*paths: Path) -> list[dict]:
    rows: list[dict] = []
    for p in paths:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def fig1_identifiability_and_ablation() -> None:
    """Left: Theorem 1 nullspace % across benchmarks. Right: 2x2 ablation on traffic."""
    ds_names = [
        "labour",
        "prison",
        "tourism_small",
        "us_deaths",
        "aus_retail",
        "tourism_large",
        "wiki2",
        "police",
        "traffic",
    ]
    labels, unid_pcts, nbs = [], [], []
    for name in ds_names:
        cfg_path = Path("configs/datasets") / f"{name}.yaml"
        if not cfg_path.exists():
            continue
        cfg = load_config(name)
        if not (Path(cfg.data.dir) / "agg_mat.csv").exists():
            continue
        ds = load_csv_hierarchy(cfg.data)
        rep = covariance_identifiability(ds.S)
        labels.append(name.replace("_", " "))
        unid_pcts.append(100.0 * rep.unidentified_offdiag_frac)
        nbs.append(rep.n_bottom)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8))
    y_pos = np.arange(len(labels))
    bars = ax1.barh(y_pos, unid_pcts, color="#3b6e9c", height=0.65)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(
        [f"{lbl} ($N_b$={nb})" for lbl, nb in zip(labels, nbs, strict=True)]
    )
    ax1.set_xlim(88, 102.0)
    ax1.set_xlabel("Unidentified Off-Diagonal Covariance (%)")
    ax1.set_title("(a) Theorem 1: HCRPS Covariance Nullspace")
    for bar, val in zip(bars, unid_pcts, strict=True):
        ax1.text(
            val + 0.2,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}%",
            va="center",
            fontsize=8,
        )

    # Panel (b): 7-arm mechanism ablation on traffic (3 seeds).
    traffic_rows = _load_jsonl(
        RESULTS_DIR / "gonogo_v2_traffic.jsonl",
        RESULTS_DIR / "dsf_diagnostic.jsonl",
    )
    traffic_rows = [r for r in traffic_rows if r["dataset"] == "traffic"]
    arm_order = [
        ("base", "CLOVER\n(Base)"),
        ("base_dsf", "+ DSF\n(No $Q$)"),
        ("base_es", "+ ES\n(No $Q$)"),
        ("ortho_hcrps", "+ $Q$\n($\\lambda=0$)"),
        ("ortho_k0", "No Cross\n($K=0$)"),
        ("ortho", "ORCHID\n(Gauss)"),
        ("ortho_dsf_shared", "ORCHID\n(Full)"),
    ]
    scrps_means, es_means, tick_labels = [], [], []
    for key, lbl in arm_order:
        sub = [r for r in traffic_rows if r["variant"] == key]
        if not sub:
            continue
        scrps_means.append(np.mean([r["scrps"]["Overall"] for r in sub]))
        es_means.append(np.mean([r["energy"] for r in sub]))
        tick_labels.append(lbl)

    if scrps_means:
        x = np.arange(len(tick_labels))
        colors = ["#8c8c8c"] * (len(tick_labels) - 1) + ["#d95f02"]
        b2 = ax2.bar(x, scrps_means, width=0.55, color=colors)
        ax2.set_xticks(x)
        ax2.set_xticklabels(tick_labels, fontsize=7.8)
        ax2.set_ylabel("Overall sCRPS (lower is better)")
        ax2.set_title("(b) Mechanism Ablation on Traffic ($N_b$=200)")
        ax2.set_ylim(0, max(scrps_means) * 1.18)
        for bar, sc, en in zip(b2, scrps_means, es_means, strict=True):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                sc + 0.0005,
                f"{sc:.4f}\n(ES {en:.2f})",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "fig1_identifiability_ablation.pdf", bbox_inches="tight")
    fig.savefig(
        FIG_DIR / "fig1_identifiability_ablation.png", dpi=300, bbox_inches="tight"
    )
    plt.close(fig)


def fig2_multidataset_summary() -> None:
    """Paired Energy/sCRPS % change and bottom-level 80% coverage across benchmarks."""
    rows = _load_jsonl(
        RESULTS_DIR / "roll_main.jsonl",
        RESULTS_DIR / "roll_large.jsonl",
        RESULTS_DIR / "roll_dsf.jsonl",
        RESULTS_DIR / "roll_dsf_large.jsonl",
    )
    datasets = sorted({r["dataset"] for r in rows})
    ds_labels, d_scrps, d_energy, cov_base, cov_ortho = [], [], [], [], []

    for ds in datasets:
        b_map = {
            r["seed"]: r for r in rows if r["dataset"] == ds and r["variant"] == "base"
        }
        o_map = {
            r["seed"]: r
            for r in rows
            if r["dataset"] == ds and r["variant"] == "ortho_dsf"
        }
        seeds = sorted(set(b_map) & set(o_map))
        if not seeds:
            continue
        ds_labels.append(ds.replace("_", " "))
        d_scrps.append(
            100.0
            * np.mean(
                [
                    o_map[s]["scrps"]["Overall"] / b_map[s]["scrps"]["Overall"] - 1.0
                    for s in seeds
                ]
            )
        )
        d_energy.append(
            100.0
            * np.mean([o_map[s]["energy"] / b_map[s]["energy"] - 1.0 for s in seeds])
        )
        lvls = [k for k in b_map[seeds[0]]["calibration"]]
        bot = lvls[-1]
        cov_base.append(np.mean([b_map[s]["calibration"][bot]["cov80"] for s in seeds]))
        cov_ortho.append(np.mean([o_map[s]["calibration"][bot]["cov80"] for s in seeds]))

    if not ds_labels:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8))
    x = np.arange(len(ds_labels))
    w = 0.36
    ax1.bar(x - w / 2, d_scrps, width=w, label="Overall sCRPS Δ%", color="#2b8cbe")
    ax1.bar(x + w / 2, d_energy, width=w, label="Energy Score Δ%", color="#d95f02")
    ax1.axhline(0.0, color="black", linewidth=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(ds_labels, rotation=25, ha="right")
    ax1.set_ylabel("Relative Change vs CLOVER (%)")
    ax1.set_title("(a) Paired Relative Improvement (Negative = Better)")
    ax1.legend(frameon=False)

    ax2.bar(x - w / 2, cov_base, width=w, label="CLOVER (Base)", color="#8c8c8c")
    ax2.bar(x + w / 2, cov_ortho, width=w, label="ORCHID", color="#1b9e77")
    ax2.axhline(0.80, color="crimson", linestyle="--", linewidth=1.2, label="Nominal 80%")
    ax2.set_xticks(x)
    ax2.set_xticklabels(ds_labels, rotation=25, ha="right")
    ax2.set_ylim(0.4, 1.0)
    ax2.set_ylabel("Bottom-Level 80% Empirical Coverage")
    ax2.set_title("(b) Bottom-Level Calibration Recovery")
    ax2.legend(frameon=False)

    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "fig2_multidataset_summary.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_multidataset_summary.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig3_lambda_sensitivity() -> None:
    """Relative sCRPS and Energy Score vs CLOVER across lambda values."""
    rows = _load_jsonl(
        RESULTS_DIR / "gonogo_v2_3ds.jsonl",
        RESULTS_DIR / "gonogo_v2_traffic.jsonl",
        RESULTS_DIR / "bench_4more.jsonl",
        RESULTS_DIR / "lambda_sweep.jsonl",
    )
    lambdas = [
        (0.0, "ortho_hcrps"),
        (0.05, "ortho_lam005"),
        (0.10, "ortho_lam010"),
        (0.25, "ortho"),
    ]
    datasets = ["labour", "prison", "traffic", "us_deaths"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.5))

    for ds in datasets:
        base_sub = [r for r in rows if r["dataset"] == ds and r["variant"] == "base"]
        if not base_sub:
            continue
        b_sc = np.mean([r["scrps"]["Overall"] for r in base_sub])
        b_en = np.mean([r["energy"] for r in base_sub])
        xs, y_sc, y_en = [], [], []
        for lam, var in lambdas:
            sub = [r for r in rows if r["dataset"] == ds and r["variant"] == var]
            if not sub:
                continue
            xs.append(lam)
            y_sc.append(
                100.0 * (np.mean([r["scrps"]["Overall"] for r in sub]) / b_sc - 1.0)
            )
            y_en.append(100.0 * (np.mean([r["energy"] for r in sub]) / b_en - 1.0))
        ax1.plot(xs, y_sc, marker="o", label=ds.replace("_", " "))
        ax2.plot(xs, y_en, marker="s", label=ds.replace("_", " "))

    for ax, title, ylabel in (
        (ax1, "(a) Overall sCRPS Sensitivity to $\\lambda$", "Δ sCRPS vs CLOVER (%)"),
        (ax2, "(b) Energy Score Sensitivity to $\\lambda$", "Δ Energy vs CLOVER (%)"),
    ):
        ax.axhline(0.0, color="black", linestyle="--", linewidth=0.8)
        ax.set_xlabel("Subspace Energy Weight $\\lambda$")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(frameon=False)

    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "fig3_lambda_sensitivity.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig3_lambda_sensitivity.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    fig1_identifiability_and_ablation()
    fig2_multidataset_summary()
    fig3_lambda_sensitivity()
    DOC_FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("*.pdf", "*.png"):
        for p in FIG_DIR.glob(ext):
            shutil.copyfile(p, DOC_FIG_DIR / p.name)
    print(f"wrote and synced figures to {DOC_FIG_DIR}")


if __name__ == "__main__":
    main()
