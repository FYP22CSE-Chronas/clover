"""Final comparison tables from experiments/eval/results/runs.jsonl.

    python -m experiments.eval.table            # prints markdown, writes results/table.md

Cells are mean +/- std over seeds. Best per row in bold (closest to nominal for
coverage). The last block is a paired Wilcoxon test of CLOVER vs each other model
on overall sCRPS.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict

import numpy as np

from experiments.eval.run import RUNS

OUT = os.path.join(os.path.dirname(RUNS), "table.md")
ORDER = ["clover", "clover_snapv", "clover_flow", "hint", "seasonal_naive"]
NAMES = {"clover": "CLOVER", "clover_snapv": "CLOVER + snapshots",
         "clover_flow": "CLOVER + flow head", "hint": "HINT", "seasonal_naive": "Seasonal naive"}

# (key, label, direction): -1 lower is better, +1 higher, or a nominal target.
METRICS = [
    ("scrps", "sCRPS (overall)", -1),
    ("mase", "MASE (median)", -1),
    ("pinball_10", "Pinball q=0.1", -1),
    ("pinball_90", "Pinball q=0.9", -1),
    ("coverage_50", "Coverage 50% (target 0.50)", 0.50),
    ("coverage_80", "Coverage 80% (target 0.80)", 0.80),
    ("coverage_95", "Coverage 95% (target 0.95)", 0.95),
    ("width_80", "Width 80% (scaled)", -1),
    ("winkler_80", "Winkler 80% (scaled)", -1),
    ("pit_dev", "PIT deviation (0 = calibrated)", -1),
    ("energy", "Energy score (bottom)", -1),
    ("variogram", "Variogram score (bottom)", -1),
    ("coherence_err", "Coherence error", -1),
    ("train_seconds", "Training time (s)", -1),
    ("infer_seconds", "Inference time (ms)", -1),
    ("n_params", "Parameters", -1),
]


def _wilcoxon(a: np.ndarray, b: np.ndarray) -> float:
    """Exact two-sided Wilcoxon signed-rank p-value by enumerating sign flips."""
    from itertools import product

    d = a - b
    d = d[d != 0]
    ranks = np.argsort(np.argsort(np.abs(d))) + 1
    observed = abs(ranks[d > 0].sum() - ranks[d < 0].sum())
    flips = [abs(np.dot(ranks, signs)) for signs in product([1, -1], repeat=len(d))]
    return float(np.mean([f >= observed for f in flips]))


def _value(r: dict, key: str) -> float:
    if key == "scrps":
        return r["scrps"]["Overall"]
    if key == "infer_seconds":
        return 1000 * r[key]
    return float(r[key])


def _fmt(key: str, mean: float, std: float) -> str:
    if key == "n_params":
        return f"{mean:,.0f}"
    if key in ("train_seconds", "infer_seconds"):
        return f"{mean:.1f} ± {std:.1f}"
    if key in ("energy", "variogram"):
        return f"{mean:.2f} ± {std:.2f}"
    if key == "coherence_err":
        return f"{mean:.0e}"
    return f"{mean:.4f} ± {std:.4f}"


def main() -> int:
    with open(RUNS, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    by = defaultdict(lambda: defaultdict(dict))  # dataset -> model -> seed -> row
    for r in rows:
        by[r["dataset"]][r["model"]][r["seed"]] = r

    lines = []
    for dataset in sorted(by):
        models = [m for m in ORDER if m in by[dataset]]
        seeds = {m: len(by[dataset][m]) for m in models}
        lines.append(f"## {dataset}\n")
        lines.append("| Metric | " + " | ".join(
            f"{NAMES[m]} (n={seeds[m]})" for m in models) + " |")
        lines.append("| --- |" + " --- |" * len(models))
        for key, label, direction in METRICS:
            stats_ = {}
            for m in models:
                v = np.array([_value(r, key) for r in by[dataset][m].values()])
                stats_[m] = (v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0)
            if direction == -1:
                best = min(models, key=lambda m: stats_[m][0])
            else:
                best = min(models, key=lambda m: abs(stats_[m][0] - direction))
            cells = []
            for m in models:
                text = _fmt(key, *stats_[m])
                tie = key in ("coherence_err", "n_params") and stats_[m][0] == 0
                cells.append(f"**{text}**" if m == best and not tie else text)
            lines.append(f"| {label} | " + " | ".join(cells) + " |")

        lines.append("\nCLOVER vs others, overall sCRPS, paired by seed:\n")
        lines.append("| Comparison | Mean change | CLOVER wins | Wilcoxon p |")
        lines.append("| --- | --- | --- | --- |")
        if "clover" in models:
            for m in models:
                if m == "clover":
                    continue
                common = sorted(set(by[dataset]["clover"]) & set(by[dataset][m]))
                if len(common) < 2:
                    continue
                c = np.array([by[dataset]["clover"][s]["scrps"]["Overall"] for s in common])
                o = np.array([by[dataset][m][s]["scrps"]["Overall"] for s in common])
                change = 100 * (c.mean() / o.mean() - 1)
                wins = int((c < o).sum())
                p = _wilcoxon(c, o) if len(common) >= 5 else float("nan")
                lines.append(f"| CLOVER vs {NAMES[m]} | {change:+.1f}% | "
                             f"{wins}/{len(common)} | {p:.3f} |")
        lines.append("")

    text = "\n".join(lines)
    print(text)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
