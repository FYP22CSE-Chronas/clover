from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats


def _extract_metric(rec: dict, metric: str) -> float:
    if metric == "scrps":
        return float(rec["scrps"]["Overall"])
    if metric == "top_scrps":
        lvls = [k for k in rec["scrps"] if k != "Overall"]
        return float(rec["scrps"][lvls[0]])
    if metric == "bot_scrps":
        lvls = [k for k in rec["scrps"] if k != "Overall"]
        return float(rec["scrps"][lvls[-1]])
    if metric in ("energy", "variogram"):
        return float(rec[metric])
    raise ValueError(f"unknown metric {metric!r}")


def holm_adjust(pvals: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni step-down family-wise error rate adjustment."""
    m = len(pvals)
    if m == 0:
        return pvals.copy()
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * float(pvals[idx])))
        adj[idx] = running
    return adj


def summarize_files(
    files: list[str],
    variants: list[str],
    metric: str = "scrps",
    baseline: str = "base",
) -> list[dict]:
    by: dict[tuple[str, int, str], dict[int, float]] = defaultdict(dict)
    for path in files:
        p = Path(path)
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            key = (r["dataset"], int(r.get("origins", 1)), r["variant"])
            by[key][int(r["seed"])] = _extract_metric(r, metric)

    entries: list[dict] = []
    ds_origins = sorted({(d, o) for d, o, _ in by})
    for ds, orig in ds_origins:
        base_map = by.get((ds, orig, baseline), {})
        for var in variants:
            cand_map = by.get((ds, orig, var), {})
            seeds = sorted(set(base_map) & set(cand_map))
            if len(seeds) < 3:
                continue
            b = np.array([base_map[s] for s in seeds], dtype=np.float64)
            c = np.array([cand_map[s] for s in seeds], dtype=np.float64)
            rel = c / b - 1.0
            wins = int((rel < 0.0).sum())
            p_w = float(stats.wilcoxon(c, b).pvalue) if np.any(c != b) else 1.0
            entries.append(
                {
                    "dataset": ds,
                    "origins": orig,
                    "variant": var,
                    "n": len(seeds),
                    "base_mean": float(b.mean()),
                    "base_std": float(b.std(ddof=1)),
                    "cand_mean": float(c.mean()),
                    "cand_std": float(c.std(ddof=1)),
                    "delta_pct": float(rel.mean() * 100.0),
                    "wins": wins,
                    "p_wilcoxon": p_w,
                }
            )

    pvals = np.array([e["p_wilcoxon"] for e in entries], dtype=np.float64)
    holm = holm_adjust(pvals)
    for e, h in zip(entries, holm, strict=True):
        e["p_holm"] = float(h)
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired Wilcoxon + Holm stats report")
    parser.add_argument("files", nargs="+")
    parser.add_argument("--variants", nargs="+", default=["ortho"])
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=["scrps", "energy", "variogram"],
    )
    parser.add_argument("--baseline", default="base")
    args = parser.parse_args()

    for metric in args.metrics:
        entries = summarize_files(
            args.files, args.variants, metric=metric, baseline=args.baseline
        )
        print(f"\n=== Metric: {metric} (vs {args.baseline}) ===")
        hdr = (
            f"{'Dataset':<14} {'Orig':>4} {'Variant':<12} {'N':>2} "
            f"{'Base':>10} {'Cand':>10} {'Delta%':>8} {'Wins':>6} "
            f"{'p_Wilc':>8} {'p_Holm':>8}"
        )
        print(hdr)
        print("-" * len(hdr))
        for e in entries:
            sig = "*" if e["p_holm"] < 0.05 else ("." if e["p_wilcoxon"] < 0.05 else "")
            print(
                f"{e['dataset']:<14} {e['origins']:>4d} {e['variant']:<12} "
                f"{e['n']:>2d} {e['base_mean']:>10.5f} {e['cand_mean']:>10.5f} "
                f"{e['delta_pct']:>+7.2f}% {e['wins']:>2d}/{e['n']:<2d} "
                f"{e['p_wilcoxon']:>8.4f} {e['p_holm']:>8.4f} {sig}"
            )


if __name__ == "__main__":
    main()
