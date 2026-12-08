from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt

EXP_FIG_DIR = Path("experiments/ortho_clover/figures")
DOC_FIG_DIR = Path("docs/ortho_clover/figures")


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    fc: str = "#f4f7fb",
    ec: str = "#2b4c7e",
    lw: float = 1.2,
    fontsize: float = 8.0,
    bold_first: bool = True,
    text_color: str = "#111827",
) -> None:
    patch = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.015,rounding_size=0.025",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
    )
    ax.add_patch(patch)
    lines = text.split("\n")
    if bold_first and len(lines) > 1:
        ax.text(
            x + w / 2,
            y + h * 0.68,
            lines[0],
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight="bold",
            color=text_color,
        )
        ax.text(
            x + w / 2,
            y + h * 0.30,
            "\n".join(lines[1:]),
            ha="center",
            va="center",
            fontsize=fontsize - 0.8,
            color="#374151",
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight="bold" if bold_first else "normal",
            color=text_color,
        )


def _arrow(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: str = "#374151",
    lw: float = 1.2,
    rad: float = 0.0,
) -> None:
    style = f"arc3,rad={rad}"
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops={
            "arrowstyle": "-|>,head_length=0.45,head_width=0.25",
            "color": color,
            "lw": lw,
            "connectionstyle": style,
        },
    )


def main() -> None:
    """Generate Figure 1: Coupled Failure vs. ORCHID Dual-Pathway Architecture."""
    fig, (axL, axR) = plt.subplots(
        1, 2, figsize=(11.2, 4.35), gridspec_kw={"width_ratios": [1.0, 1.55]}
    )

    for ax in (axL, axR):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    # ------------------------------------------------------------------
    # Panel (a): Two Coupled Failure Modes of Standard Coherent Models
    # ------------------------------------------------------------------
    axL.text(
        0.50,
        0.96,
        "(a) Coupled Failure in Standard Coherent Forecasters",
        ha="center",
        va="top",
        fontsize=9.5,
        fontweight="bold",
        color="#7f1d1d",
    )

    _box(
        axL,
        0.10,
        0.74,
        0.80,
        0.14,
        "Co-Trending Bottom Levels\n"
        "Per-window z-scored $b_{i,t} = \\gamma_i w_t + u_{i,t}$",
        fc="#fef2f2",
        ec="#b91c1c",
    )
    _box(
        axL,
        0.10,
        0.52,
        0.80,
        0.15,
        "Shared Level Encoder + Factor Head\n"
        "Thm. 2: $\\cos(F_i, F_j) \\geq 1 - O_p(L^{-1}) \\to +1$",
        fc="#fee2e2",
        ec="#b91c1c",
    )
    _box(
        axL,
        0.10,
        0.29,
        0.80,
        0.16,
        "Summed Univariate HCRPS ($\\mathcal{L}_{\\mathrm{HCRPS}}$)\n"
        "Thm. 1: 95.0%–99.96% of $\\Sigma$ in $\\ker(\\mathcal{A}_S)$",
        fc="#fff7ed",
        ec="#c2410c",
    )
    _box(
        axL,
        0.10,
        0.05,
        0.80,
        0.16,
        "Systematic Dependence Pathology\n"
        "Spurious positive correlation $\\Rightarrow$ over-dispersed\n"
        "aggregates & under-dispersed bottom series",
        fc="#fef2f2",
        ec="#991b1b",
        text_color="#7f1d1d",
    )

    _arrow(axL, 0.50, 0.74, 0.50, 0.67, color="#991b1b")
    _arrow(axL, 0.50, 0.52, 0.50, 0.45, color="#991b1b")
    _arrow(axL, 0.50, 0.29, 0.50, 0.21, color="#991b1b")

    # ------------------------------------------------------------------
    # Panel (b): ORCHID Dual-Pathway Architecture
    # ------------------------------------------------------------------
    axR.text(
        0.50,
        0.96,
        "(b) ORCHID: Dual-Pathway Sklar Copula–Flow Architecture",
        ha="center",
        va="top",
        fontsize=9.5,
        fontweight="bold",
        color="#1e3a5f",
    )

    # Inputs (left column)
    _box(
        axR,
        0.02,
        0.60,
        0.19,
        0.24,
        "Inputs\nHistory $B_{\\mathrm{in}}$\nCovariates $X$",
        fc="#f3f4f6",
        ec="#4b5563",
        fontsize=7.8,
    )
    _box(
        axR,
        0.02,
        0.16,
        0.19,
        0.25,
        "Hierarchy\nMatrix $S$\nTrain scales $D_s$",
        fc="#ecfdf5",
        ec="#047857",
        fontsize=7.8,
    )

    # Pathway 1 (top branch)
    p1 = patches.FancyBboxPatch(
        (0.25, 0.61),
        0.47,
        0.27,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        facecolor="#eff6ff",
        edgecolor="#2563eb",
        linewidth=1.0,
        linestyle="--",
    )
    axR.add_patch(p1)
    axR.text(
        0.485,
        0.865,
        "Pathway 1: Marginal Flow Forecaster (Backbone-Agnostic)",
        fontsize=6.5,
        fontweight="bold",
        color="#1d4ed8",
        ha="center",
        va="top",
    )
    _box(
        axR,
        0.27,
        0.635,
        0.20,
        0.175,
        "Temporal Backbone\nDilatedConv / MLP\n+ Two-Stage Decoder",
        fc="#ffffff",
        ec="#2563eb",
        fontsize=7.3,
    )
    _box(
        axR,
        0.505,
        0.635,
        0.195,
        0.175,
        "Marginal DSF Head\n"
        "$\\mu_h,\\,\\sigma_h^{\\mathrm{tot}}$\n"
        "Monotone Flow $T_\\theta$",
        fc="#ffffff",
        ec="#2563eb",
        fontsize=7.2,
    )

    # Pathway 2 (bottom branch)
    p2 = patches.FancyBboxPatch(
        (0.25, 0.07),
        0.47,
        0.47,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        facecolor="#f0fdf4",
        edgecolor="#059669",
        linewidth=1.1,
        linestyle="--",
    )
    axR.add_patch(p2)
    axR.text(
        0.485,
        0.525,
        "Pathway 2: Orthogonal Subspace Copula (Prop. 1)",
        fontsize=7.1,
        fontweight="bold",
        color="#047857",
        ha="center",
        va="top",
    )
    _box(
        axR,
        0.27,
        0.305,
        0.20,
        0.17,
        "Scale-Weighted Basis\n"
        "$Q_{\\tilde{S}} = [Q_0,\\dots,Q_{\\mathrm{con}}]$\n"
        "from $A D_s$",
        fc="#ffffff",
        ec="#059669",
        fontsize=7.2,
    )
    _box(
        axR,
        0.27,
        0.10,
        0.20,
        0.16,
        "Mode Innovations\n"
        "$\\Delta U = \\Delta(\\tilde{B} Q_{\\tilde{S}})$\n"
        "+ EB Anchor $\\sigma_{\\mathrm{anc}}$",
        fc="#ffffff",
        ec="#059669",
        fontsize=7.1,
    )
    _box(
        axR,
        0.505,
        0.15,
        0.195,
        0.28,
        "Mode Volatility\nEncoder\n"
        "$d_h \\in \\mathbb{R}_+^{N_b}$\n"
        "$G_h \\in \\mathbb{R}^{N_b \\times K}$",
        fc="#ffffff",
        ec="#059669",
        fontsize=7.3,
    )

    # Right column: Synthesis + Strictly Proper Training
    _box(
        axR,
        0.76,
        0.48,
        0.22,
        0.35,
        "Coherent Sklar Sampler\n"
        "$g_h = F_h^{\\mathrm{unit}} \\varepsilon_h \\sim \\mathcal{N}(0, R_h)$\n"
        "$\\hat{b}_h = \\mu_h + \\sigma_h^{\\mathrm{tot}} \\odot T_\\theta(g_h)$\n"
        "$\\hat{y}_h = S\\,\\mathrm{relu}(\\hat{b}_h)$",
        fc="#fefce8",
        ec="#b45309",
        fontsize=7.1,
    )
    _box(
        axR,
        0.76,
        0.10,
        0.22,
        0.28,
        "Strictly Proper Loss\nTheorem 3\n"
        "$\\mathcal{L}_{\\mathrm{HCRPS}}(\\hat{y}, y)$\n"
        "$+\\,\\lambda\\,\\overline{\\mathrm{ES}}_s(\\hat{b}, b)$",
        fc="#fff7ed",
        ec="#c2410c",
        fontsize=7.3,
    )

    # Wiring arrows (clean, zero label crossings)
    _arrow(axR, 0.21, 0.72, 0.27, 0.72, color="#1d4ed8")
    _arrow(axR, 0.16, 0.60, 0.27, 0.20, color="#047857", rad=0.14)
    _arrow(axR, 0.21, 0.28, 0.27, 0.38, color="#047857")
    _arrow(axR, 0.47, 0.72, 0.505, 0.72, color="#1d4ed8")
    _arrow(axR, 0.37, 0.305, 0.37, 0.26, color="#047857")
    _arrow(axR, 0.47, 0.19, 0.505, 0.24, color="#047857")
    _arrow(axR, 0.47, 0.38, 0.505, 0.34, color="#047857")
    _arrow(axR, 0.70, 0.72, 0.76, 0.70, color="#1d4ed8")
    _arrow(axR, 0.70, 0.30, 0.76, 0.54, color="#047857", rad=-0.12)
    _arrow(axR, 0.87, 0.48, 0.87, 0.38, color="#c2410c")

    fig.tight_layout(w_pad=0.8)
    for out_dir in (EXP_FIG_DIR, DOC_FIG_DIR):
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / "fig0_orchid_architecture.pdf", bbox_inches="tight")
        fig.savefig(
            out_dir / "fig0_orchid_architecture.png", dpi=300, bbox_inches="tight"
        )
    plt.close(fig)
    print(f"wrote architecture diagram to {DOC_FIG_DIR}")


if __name__ == "__main__":
    main()
