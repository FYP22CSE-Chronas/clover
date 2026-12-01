"""Tables and paired tests for scripts/bench_arch.py runs.

    python scripts/arch_analysis.py                     # eval origins, markdown
    python scripts/arch_analysis.py --role dev          # selection-only origins

Per dataset and arm: mean +- sd across seeds (each seed first averaged over the
origins) of Overall / Top / Intermediate / Bottom sCRPS. Comparisons are paired
over (origin, seed) cells: Wilcoxon signed-rank, Holm-corrected across datasets for
each metric, and delta% = mean(arm)/mean(base) - 1 with a 95% CI that resamples
origins, then seeds within an origin.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GROUPS = ["Overall", "Top", "Intermediate", "Bottom"]
# (arm, base) pairs; the first pair of each dataset forms the Holm family.
COMPARISONS = {
    "labour": [("gnn100", "mlp100"), ("gnn100", "off"), ("mlp100", "off")],
}
DEFAULT_COMPARISON = [("gnn", "mlp")]


def load(path: str, role: str) -> pd.DataFrame:
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["role"] != role:
                continue
            levels = list(r["levels"].values())
            row = {
                k: r[k]
                for k in (
                    "dataset",
                    "arm",
                    "seed",
                    "origin_offset",
                    "dep_ratio",
                    "coherence",
                    "n_params",
                    "mixer_params",
                    "encoder_params",
                    "steps_run",
                    "best_step",
                    "train_seconds",
                    "infer_seconds",
                    "sec_per_step",
                )
            }
            row.update({g: r["groups"][g] for g in GROUPS})
            row["bias"] = levels[0]["bias"]
            for name, lv in (("top", levels[0]), ("bottom", levels[-1])):
                row[f"cov80_{name}"] = lv["cov80"]
                row[f"cov95_{name}"] = lv["cov95"]
                row[f"spread_{name}"] = lv["spread_ratio"]
            rows.append(row)
    return pd.DataFrame(rows)


def by_seed(df: pd.DataFrame, metric: str) -> pd.Series:
    """Mean over origins for each (dataset, arm, seed)."""
    return df.groupby(["dataset", "arm", "seed"])[metric].mean()


def paired(df, dataset, arm, base, metric):
    sub = df[df.dataset == dataset]
    a = sub[sub.arm == arm].set_index(["origin_offset", "seed"])[metric]
    b = sub[sub.arm == base].set_index(["origin_offset", "seed"])[metric]
    idx = a.index.intersection(b.index)
    return a.loc[idx].sort_index(), b.loc[idx].sort_index()


def hier_bootstrap(a: pd.Series, b: pd.Series, n_boot=4000, seed=0):
    rng = np.random.default_rng(seed)
    origins = sorted(set(a.index.get_level_values(0)))
    groups = {
        o: (a.xs(o, level=0).to_numpy(), b.xs(o, level=0).to_numpy()) for o in origins
    }
    deltas = []
    for _ in range(n_boot):
        sa = sb = 0.0
        for o in rng.choice(origins, size=len(origins)):
            ga, gb = groups[o]
            idx = rng.integers(len(ga), size=len(ga))
            sa += ga[idx].sum()
            sb += gb[idx].sum()
        deltas.append(100 * (sa / sb - 1))
    lo, hi = np.quantile(deltas, [0.025, 0.975])
    return 100 * (a.mean() / b.mean() - 1), float(lo), float(hi)


def holm(p: list[float]) -> list[float]:
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adj[idx] = min(running, 1.0)
    return adj.tolist()


def compare(df: pd.DataFrame, base_arm: str | None = None) -> list[dict]:
    out = []
    for dataset in sorted(df.dataset.unique()):
        if base_arm is None:
            pairs = COMPARISONS.get(dataset, DEFAULT_COMPARISON)
        else:
            arms = sorted(set(df[df.dataset == dataset].arm) - {base_arm})
            pairs = [(arm, base_arm) for arm in arms]
        for k, (arm, base) in enumerate(pairs):
            if not {arm, base} <= set(df[df.dataset == dataset].arm):
                continue
            for metric in GROUPS:
                a, b = paired(df, dataset, arm, base, metric)
                if len(a) < 2:
                    continue
                d, lo, hi = hier_bootstrap(a, b)
                diff = (a - b).to_numpy()
                p = float(stats.wilcoxon(a, b).pvalue) if np.any(diff != 0) else 1.0
                out.append(
                    dict(
                        dataset=dataset,
                        arm=arm,
                        base=base,
                        metric=metric,
                        family=k == 0,
                        n=len(a),
                        delta=d,
                        lo=lo,
                        hi=hi,
                        p=p,
                        wins=int((diff < 0).sum()),
                    )
                )
    for metric in GROUPS:
        fam = [r for r in out if r["family"] and r["metric"] == metric]
        for r, ph in zip(fam, holm([r["p"] for r in fam]), strict=True):
            r["p_holm"] = ph
    return out


def fmt_p(p):
    return "—" if p is None else ("<0.001" if p < 1e-3 else f"{p:.3f}")


def selection_ranks(df: pd.DataFrame, exclude: tuple[str, ...]) -> str:
    """Mean rank of each arm's dev Overall sCRPS across datasets (1 = best)."""
    cand = df[~df.arm.isin(exclude)]
    means = cand.groupby(["dataset", "arm"])["Overall"].mean().unstack("arm")
    ranks = means.rank(axis=1)
    params = cand.groupby(["dataset", "arm"])["encoder_params"].first().unstack("arm")
    lines = ["### Selection: dev Overall sCRPS (rank) per dataset\n"]
    lines.append("| Arm | " + " | ".join(means.index) + " | Mean rank | Encoder params |")
    lines.append("|---|" + "---|" * (len(means.index) + 2))
    for arm in ranks.mean().sort_values().index:
        cells = [
            f"{means.loc[d, arm]:.4f} ({ranks.loc[d, arm]:.0f})" for d in means.index
        ]
        p = " / ".join(f"{int(v):,}" for v in params[arm].dropna())
        lines.append(
            f"| {arm} | " + " | ".join(cells) + f" | {ranks[arm].mean():.2f} | {p} |"
        )
    return "\n".join(lines) + "\n"


def report(
    df: pd.DataFrame,
    role: str,
    base_arm: str | None = None,
    rank_exclude: tuple[str, ...] | None = None,
) -> str:
    lines = [f"## {role} origins: {len(df)} runs\n"]
    lines.append("### sCRPS, mean ± sd across seeds (each seed averaged over origins)\n")
    lines.append("| Dataset | Arm | Overall | Top | Intermediate | Bottom |")
    lines.append("|---|---|---|---|---|---|")
    for (dataset, arm), _ in df.groupby(["dataset", "arm"]):
        cells = []
        for g in GROUPS:
            s = by_seed(df, g).loc[(dataset, arm)]
            cells.append(
                f"{s.mean():.4f} ± {s.std(ddof=1):.4f}" if s.notna().all() else "—"
            )
        lines.append(f"| {dataset} | {arm} | " + " | ".join(cells) + " |")

    if role == "eval":
        lines.append("\n### Paired comparisons over (origin, seed) cells\n")
        lines.append(
            "Δ% < 0 means the first arm is better. Holm across datasets per metric "
            "(first comparison of each dataset only).\n"
        )
        lines.append(
            "| Dataset | Arm vs base | Metric | n | Wins | Δ% [95% CI] | p | p (Holm) |"
        )
        lines.append("|---|---|---|---|---|---|---|---|")
        for r in compare(df, base_arm):
            pair = f"{r['arm']} vs {r['base']}"
            ci = f"{r['delta']:+.1f} [{r['lo']:+.1f}, {r['hi']:+.1f}]"
            lines.append(
                f"| {r['dataset']} | {pair} | {r['metric']} | {r['n']} "
                f"| {r['wins']}/{r['n']} | {ci} "
                f"| {fmt_p(r['p'])} | {fmt_p(r.get('p_holm'))} |"
            )

    if role == "dev" and rank_exclude is not None:
        lines.append("\n" + selection_ranks(df, rank_exclude))

    lines.append("\n### Calibration and dependence (mean over all cells)\n")
    lines.append(
        "| Dataset | Arm | Rel. bias | Cov80 top | Cov80 bottom | Cov95 top "
        "| Spread ratio top | Spread ratio bottom | Var(top)/ΣVar(bottom) |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    diag = df.groupby(["dataset", "arm"])[
        [
            "bias",
            "cov80_top",
            "cov80_bottom",
            "cov95_top",
            "spread_top",
            "spread_bottom",
            "dep_ratio",
        ]
    ].mean()
    for (dataset, arm), r in diag.iterrows():
        lines.append(
            f"| {dataset} | {arm} | {r.bias:+.3f} | {r.cov80_top:.2f} | "
            f"{r.cov80_bottom:.2f} | {r.cov95_top:.2f} | {r.spread_top:.2f} | "
            f"{r.spread_bottom:.2f} | {r.dep_ratio:.2f} |"
        )

    lines.append("\n### Cost and coherence\n")
    lines.append(
        "| Dataset | Arm | Params (total) | Mixer | Encoder | Train s (mean ± sd) "
        "| Infer s | s/step | Steps | Max coherence error |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for (dataset, arm), g in df.groupby(["dataset", "arm"]):
        lines.append(
            f"| {dataset} | {arm} | {int(g.n_params.iloc[0]):,} | "
            f"{int(g.mixer_params.iloc[0]):,} | {int(g.encoder_params.iloc[0]):,} | "
            f"{g.train_seconds.mean():.0f} ± {g.train_seconds.std(ddof=1):.0f} | "
            f"{g.infer_seconds.mean():.3f} | {g.sec_per_step.mean():.4f} | "
            f"{g.steps_run.mean():.0f} | {g.coherence.max():.1e} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jsonl", default="results/arch/runs.jsonl")
    parser.add_argument("--base", default=None, help="compare every arm to this one")
    parser.add_argument(
        "--rank-exclude",
        nargs="*",
        default=None,
        help="on dev, rank the arms not listed here, for selection",
    )
    parser.add_argument("--role", default="eval", choices=["eval", "dev"])
    parser.add_argument("--out", default=None, help="also write the markdown here")
    args = parser.parse_args(argv)
    df = load(os.path.join(PROJECT_ROOT, args.jsonl), args.role)
    if df.empty:
        print(f"no {args.role} runs yet")
        return 0
    text = report(
        df,
        args.role,
        args.base,
        tuple(args.rank_exclude) if args.rank_exclude is not None else None,
    )
    print(text)
    if args.out:
        with open(os.path.join(PROJECT_ROOT, args.out), "w", encoding="utf-8") as f:
            f.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
