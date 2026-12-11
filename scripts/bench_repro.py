"""Reproduce Table 3 (CLOVER crps) of Olivares et al. (arXiv:2307.09797v4) on the
tractable public datasets (labour, tourism_small, traffic, tourism_large).

    python scripts/bench_repro.py
    python scripts/bench_repro.py --datasets tourism_small --seeds 5 --tag ts_test
    python scripts/bench_repro.py --compare base dsf_strat
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

DEFAULT_DATASETS = ["labour", "tourism_small", "traffic", "tourism_large"]

# Table 3 ("CLOVER (crps)") from arXiv:2307.09797v4: (mean, 95%_CI_halfwidth).
PAPER_TABLE3: dict[str, dict[str, tuple[float, float]]] = {
    "labour": {
        "Overall": (0.0074, 0.0005),
        "Total": (0.0032, 0.0010),
        "Geography": (0.0054, 0.0005),
        "Gender/Geography": (0.0075, 0.0003),
        "Status/Gender/Geography": (0.0137, 0.0004),
    },
    "traffic": {
        "Overall": (0.0171, 0.0036),
        "Total": (0.0026, 0.0012),
        "Halves": (0.0029, 0.0014),
        "Quarters": (0.0044, 0.0022),
        "Lanes": (0.0587, 0.0106),
    },
    "tourism_small": {
        "Overall": (0.0631, 0.0012),
        "Country": (0.0268, 0.0031),
        "Country/Purpose": (0.0484, 0.0019),
        "Country/Purpose/State": (0.0784, 0.0020),
        "Country/Purpose/State/CityNonCity": (0.0989, 0.0017),
    },
    "tourism_large": {
        "Overall": (0.1197, 0.0037),
        "Country": (0.0292, 0.0042),
        "State": (0.0593, 0.0049),
        "Zone": (0.1044, 0.0030),
        "Region": (0.1540, 0.0046),
        "Country/Purpose": (0.0594, 0.0076),
        "State/Purpose": (0.1100, 0.0049),
        "Zone/Purpose": (0.1824, 0.0024),
        "Region/Purpose": (0.2591, 0.0050),
    },
    "wiki2": {
        "Overall": (0.2475, 0.0076),
        "Total": (0.0823, 0.0161),
        "Language": (0.1765, 0.0154),
        "Language/Access": (0.2743, 0.0108),
        "Language/Access/Agent": (0.2814, 0.0100),
        "Article": (0.4231, 0.0127),
    },
}


def _run_one(job: tuple[str, int, str, str, list[str], int | None, float | None]) -> dict:
    dataset, seed, tag, model_kind, overrides, ec_rank, ec_gate = job
    import torch

    torch.set_num_threads(1)
    start = time.time()
    if model_kind == "pi_hsvp_dsf":
        from dataclasses import replace as dc_replace
        from experiments.ec_clover.config import ECConfig
        from experiments.pi_hsvp_dsf.run import resolve_run_config, run as run_pi

        ec = ECConfig.pi_hs_vp()
        if ec_rank is not None:
            ec = dc_replace(ec, rank=ec_rank)
        if ec_gate is not None:
            ec = dc_replace(ec, gate_init=ec_gate)
        config = resolve_run_config(dataset, objective="auto", overrides=overrides)
        result = run_pi(config, ec_config=ec, seed=seed, device="cpu", verbose=False)
    else:
        from config import load_config
        from pipeline.runner import run

        config = load_config(dataset, overrides=overrides)
        result = run(config, seed=seed, device="cpu", verbose=False)
    elapsed = time.time() - start
    return {
        "dataset": dataset,
        "seed": seed,
        "tag": tag,
        "model": model_kind,
        "overrides": overrides,
        "scrps": result.scrps,
        "steps_run": result.history.steps_run,
        "best_step": result.history.best_step,
        "best_val_scrps": result.history.best_val,
        "n_params": result.n_params,
        "elapsed_s": round(elapsed, 2),
    }


def _load_done(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    records = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def print_comparison(records: list[dict], datasets: list[str], tag: str) -> None:
    by_ds: dict[str, list[dict]] = {ds: [] for ds in datasets}
    for rec in records:
        if rec.get("tag") == tag and rec["dataset"] in by_ds:
            by_ds[rec["dataset"]].append(rec)

    for ds in datasets:
        recs = by_ds[ds]
        if not recs:
            continue
        paper = PAPER_TABLE3.get(ds, {})
        levels = list(paper.keys()) if paper else list(recs[0]["scrps"].keys())
        n_seeds = len(recs)
        avg_s = np.mean([r["elapsed_s"] for r in recs])
        avg_steps = np.mean([r["steps_run"] for r in recs])
        print(
            f"\n=== {ds} (tag={tag}, seeds={n_seeds}, "
            f"avg_steps={avg_steps:.0f}, avg_time={avg_s:.1f}s) ==="
        )
        print(
            f"{'Level':<36} {'Paper (mean±CI)':>18} {'Ours (mean±std)':>18} "
            f"{'Diff':>9} {'Gap%':>7} {'InCI':>5}"
        )
        print("-" * 98)
        for lvl in levels:
            vals = np.array([r["scrps"][lvl] for r in recs], dtype=np.float64)
            mean = float(vals.mean())
            std = float(vals.std(ddof=0))
            if lvl in paper:
                p_mean, p_ci = paper[lvl]
                diff = mean - p_mean
                gap_pct = 100.0 * diff / p_mean
                in_ci = "YES" if abs(diff) <= p_ci else "NO"
                p_str = f"{p_mean:.4f}±{p_ci:.4f}"
                o_str = f"{mean:.4f}±{std:.4f}"
                print(
                    f"{lvl:<36} {p_str:>18} {o_str:>18} "
                    f"{diff:>+9.4f} {gap_pct:>+6.1f}% {in_ci:>5}"
                )
            else:
                o_str = f"{mean:.4f}±{std:.4f}"
                print(f"{lvl:<36} {'-':>18} {o_str:>18}")


def print_multi_comparison(
    records: list[dict], datasets: list[str], tags: list[str]
) -> None:
    """Side-by-side table: Paper Table 3 vs each requested tag."""
    for ds in datasets:
        paper = PAPER_TABLE3.get(ds, {})
        tag_recs = {
            t: [r for r in records if r.get("tag") == t and r["dataset"] == ds]
            for t in tags
        }
        if not any(tag_recs.values()):
            continue
        first_non_empty = next(v for v in tag_recs.values() if v)
        levels = list(paper.keys()) if paper else list(first_non_empty[0]["scrps"].keys())
        print(f"\n=== {ds}: Paper vs {' vs '.join(tags)} ===")
        header = f"{'Level':<34} {'Paper (mean±CI)':>17}"
        for t in tags:
            n = len(tag_recs[t])
            header += f" {f'{t} (n={n})':>18}"
        print(header)
        print("-" * len(header))
        for lvl in levels:
            if lvl in paper:
                p_mean, p_ci = paper[lvl]
                row = f"{lvl:<34} {f'{p_mean:.4f}±{p_ci:.4f}':>17}"
            else:
                row = f"{lvl:<34} {'-':>17}"
            for t in tags:
                recs = tag_recs[t]
                if recs and lvl in recs[0]["scrps"]:
                    vals = np.array([r["scrps"][lvl] for r in recs], dtype=np.float64)
                    cell = f"{vals.mean():.4f}±{vals.std(ddof=0):.4f}"
                else:
                    cell = "-"
                row += f" {cell:>18}"
            print(row)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare base CLOVER and variants against paper Table 3."
    )
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--tag", default="base")
    parser.add_argument("--model", choices=("base", "pi_hsvp_dsf"), default="base")
    parser.add_argument("--ec-rank", type=int, default=None)
    parser.add_argument("--ec-gate", type=float, default=None)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--jsonl", default="results/repro/repro.jsonl")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--compare", nargs="+", default=None)
    args = parser.parse_args(argv)

    records = _load_done(args.jsonl)
    if not args.report_only and not args.compare:
        done_keys = {(r["dataset"], r["seed"], r.get("tag", "base")) for r in records}
        jobs = [
            (ds, seed, args.tag, args.model, args.overrides, args.ec_rank, args.ec_gate)
            for ds in args.datasets
            for seed in range(args.seeds)
            if (ds, seed, args.tag) not in done_keys
        ]
        if jobs:
            os.makedirs(os.path.dirname(args.jsonl) or ".", exist_ok=True)
            print(
                f"Running {len(jobs)} job(s) across {len(args.datasets)} dataset(s) "
                f"with {args.workers} worker(s)..."
            )
            with open(args.jsonl, "a", encoding="utf-8") as handle:
                with ProcessPoolExecutor(max_workers=args.workers) as pool:
                    for rec in pool.map(_run_one, jobs):
                        handle.write(json.dumps(rec) + "\n")
                        handle.flush()
                        records.append(rec)
                        print(
                            f"  done {rec['dataset']} seed={rec['seed']} "
                            f"overall={rec['scrps']['Overall']:.4f} "
                            f"steps={rec['steps_run']} ({rec['elapsed_s']}s)",
                            flush=True,
                        )
        else:
            print("All requested jobs already present in", args.jsonl)

    if args.compare:
        print_multi_comparison(records, args.datasets, args.compare)
    else:
        print_comparison(records, args.datasets, args.tag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
