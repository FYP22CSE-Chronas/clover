"""Resumable 12-seed benchmark for Point 3 (all 7 datasets x 4 models).

Runs Gaussian CLOVER (`factor_model`), DSF (`normalizing_flow`), Copula Spline
(`copula_spline`), and fair Pi-HSVP-DSF (`pi_hsvp_dsf`) on the exact same
tuned dataset configs, CRPS objective, single-checkpoint setup, and matched
seeds 0..11 with 1 CPU thread per worker.

    python scripts/bench_point3.py
    python scripts/bench_point3.py --workers 4 --seeds 12
    python scripts/bench_point3.py --report-only
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import wilcoxon

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# Ordered fastest -> slowest so early results arrive quickly.
DATASETS = [
    "labour",
    "prison",
    "tourism_small",
    "traffic",
    "wiki2",
    "tourism_large",
    "police",
]

MODELS = ["gaussian", "dsf", "copula_spline", "pi_hsvp_dsf"]


def _run_one(job: tuple[str, str, int]) -> dict:
    dataset, model_name, seed = job
    import torch

    torch.set_num_threads(1)
    start = time.time()

    if model_name == "pi_hsvp_dsf":
        from experiments.ec_clover.config import ECConfig
        from experiments.pi_hsvp_dsf.run import resolve_run_config, run as run_pi

        config = resolve_run_config(dataset, objective="crps", use_presets=False)
        result = run_pi(
            config, ec_config=ECConfig.pi_hs_vp(), seed=seed, device="cpu", verbose=False
        )
    else:
        from config import load_config
        from pipeline.runner import run

        head_map = {
            "gaussian": "factor_model",
            "dsf": "normalizing_flow",
            "copula_spline": "copula_spline",
        }
        config = load_config(dataset, overrides=[f"model.head={head_map[model_name]}"])
        result = run(config, seed=seed, device="cpu", verbose=False)

    elapsed = time.time() - start
    return {
        "dataset": dataset,
        "model": model_name,
        "seed": seed,
        "scrps": result.scrps,
        "steps_run": result.history.steps_run,
        "best_step": result.history.best_step,
        "best_val_scrps": result.history.best_val,
        "n_params": result.n_params,
        "elapsed_s": round(elapsed, 2),
    }


def _load_records(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    records = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _wilcoxon_p(diffs: np.ndarray) -> float:
    if len(diffs) == 0 or np.allclose(diffs, 0.0):
        return 1.0
    stat = wilcoxon(diffs, alternative="two-sided", zero_method="wilcox")
    return float(stat.pvalue)


def build_summary(records: list[dict], datasets: list[str], n_seeds: int) -> str:
    by_key = {(r["dataset"], r["model"], r["seed"]): r for r in records}
    lines = [
        f"# 12-Seed Benchmark Summary (Table 2.2 Format, seeds 0–{n_seeds - 1})",
        "",
        "| Dataset | Model | n | Mean ± Std | Paired Diff (Model − Base) | Rel Δ% | Wins | Wilcoxon p |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for ds in datasets:
        base_map = {
            s: by_key[(ds, "gaussian", s)]["scrps"]["Overall"]
            for s in range(n_seeds)
            if (ds, "gaussian", s) in by_key
        }
        if base_map:
            b_vals = np.array([base_map[s] for s in sorted(base_map)], dtype=np.float64)
            lines.append(
                f"| `{ds}` | `gaussian` (base) | {len(b_vals)} | "
                f"{b_vals.mean():.6f} ± {b_vals.std(ddof=1 if len(b_vals) > 1 else 0):.6f} | "
                f"— | — | — | — |"
            )
        for model_name in MODELS[1:]:
            m_map = {
                s: by_key[(ds, model_name, s)]["scrps"]["Overall"]
                for s in range(n_seeds)
                if (ds, model_name, s) in by_key
            }
            if not m_map:
                continue
            m_vals = np.array([m_map[s] for s in sorted(m_map)], dtype=np.float64)
            mean_str = (
                f"{m_vals.mean():.6f} ± "
                f"{m_vals.std(ddof=1 if len(m_vals) > 1 else 0):.6f}"
            )
            common = sorted(set(base_map) & set(m_map))
            if common:
                b_c = np.array([base_map[s] for s in common], dtype=np.float64)
                m_c = np.array([m_map[s] for s in common], dtype=np.float64)
                diffs = m_c - b_c
                rel = 100.0 * diffs.mean() / b_c.mean()
                wins = int((m_c < b_c).sum())
                p_val = _wilcoxon_p(diffs)
                lines.append(
                    f"| `{ds}` | `{model_name}` | {len(m_vals)} | {mean_str} | "
                    f"{diffs.mean():+.6f} | {rel:+.2f}% | {wins}/{len(common)} | {p_val:.4f} |"
                )
            else:
                lines.append(
                    f"| `{ds}` | `{model_name}` | {len(m_vals)} | {mean_str} | — | — | — | — |"
                )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run matched 12-seed benchmark for Gaussian, DSF, Copula Spline, and Pi-HSVP-DSF."
    )
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-dir", default="results/point3_12seed")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    jsonl_path = os.path.join(args.out_dir, "results.jsonl")
    summary_path = os.path.join(args.out_dir, "summary.md")

    records = _load_records(jsonl_path)
    done = {(r["dataset"], r["model"], r["seed"]) for r in records}

    if not args.report_only:
        jobs = [
            (ds, m, s)
            for ds in args.datasets
            for s in range(args.seeds)
            for m in args.models
            if (ds, m, s) not in done
        ]
        if jobs:
            print(
                f"Running {len(jobs)} job(s) across {len(args.datasets)} dataset(s) "
                f"with {args.workers} worker(s)...",
                flush=True,
            )
            with open(jsonl_path, "a", encoding="utf-8") as handle:
                with ProcessPoolExecutor(max_workers=args.workers) as pool:
                    for rec in pool.map(_run_one, jobs):
                        handle.write(json.dumps(rec) + "\n")
                        handle.flush()
                        records.append(rec)
                        print(
                            f"  done {rec['dataset']:<14} {rec['model']:<14} "
                            f"seed={rec['seed']:<2} overall={rec['scrps']['Overall']:.6f} "
                            f"steps={rec['steps_run']:<4} ({rec['elapsed_s']}s)",
                            flush=True,
                        )
        else:
            print("All requested jobs already present in", jsonl_path)

    summary = build_summary(records, args.datasets, args.seeds)
    with open(summary_path, "w", encoding="utf-8") as handle:
        handle.write(summary)
    print("\n" + summary)
    print(f"Wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
