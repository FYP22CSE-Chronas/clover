from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Ordered cheapest-first so quick datasets finish early while larger ones run.
EXP04_DATASETS: tuple[str, ...] = (
    "sim_groups",
    "sim_labour",
    "prison",
    "labour",
    "tourism_small",
    "us_deaths",
    "aus_retail",
    "traffic",
    "police",
)

# Reference Overall sCRPS (mean, std) from docs/EC_CLOVER_Pi_HSVP_Paper.pdf & Exp 03/04.
EXP04_REFERENCE: dict[str, dict[str, tuple[float, float]]] = {
    "traffic": {"base": (0.02251, 0.00346), "pi_hs_vp": (0.02001, 0.00134)},
    "prison": {"base": (0.04560, 0.00266), "pi_hs_vp": (0.04379, 0.00319)},
    "sim_groups": {"base": (0.01709, 0.00062), "pi_hs_vp": (0.01646, 0.00072)},
    "labour": {"base": (0.00815, 0.00034), "pi_hs_vp": (0.00794, 0.00017)},
    "sim_labour": {"base": (0.00504, 0.00017), "pi_hs_vp": (0.00495, 0.00018)},
    "aus_retail": {"base": (0.01915, 0.00126), "pi_hs_vp": (0.01879, 0.00063)},
    "us_deaths": {"base": (0.01968, 0.00253), "pi_hs_vp": (0.01939, 0.00262)},
    "tourism_small": {"base": (0.06687, 0.00267), "pi_hs_vp": (0.06672, 0.00294)},
    "police": {"base": (0.34695, 0.00488), "pi_hs_vp": (0.34836, 0.00488)},
}


def _one(job: tuple[str, int, str, int, int, int, str, tuple[str, ...]]) -> dict:
    """Train and score one (dataset, seed) job inside a worker process."""
    dataset, seed, objective, rank, n_flow, threads, out_dir, overrides = job
    import torch

    torch.set_num_threads(threads)
    from experiments.ec_clover.config import ECConfig
    from experiments.pi_hsvp_dsf.run import resolve_run_config, run

    config = resolve_run_config(
        dataset,
        objective=objective,
        n_flow_components=n_flow,
        overrides=overrides,
    )
    ec_config = ECConfig.pi_hs_vp(rank=rank)
    t0 = time.perf_counter()
    res = run(config, ec_config=ec_config, seed=seed, device="cpu", verbose=False)
    elapsed = round(time.perf_counter() - t0, 2)

    ds_dir = os.path.join(out_dir, dataset)
    os.makedirs(ds_dir, exist_ok=True)
    seed_path = os.path.join(ds_dir, f"{dataset}_pi_hsvp_dsf_seed{seed}.json")
    with open(seed_path, "w", encoding="utf-8") as handle:
        json.dump({**res.summary(), "seconds": elapsed}, handle, indent=2)

    return {
        "dataset": dataset,
        "seed": seed,
        "objective": config.train.objective,
        "scrps": {k: float(v) for k, v in res.scrps.items()},
        "best_val_scrps": float(res.history.best_val),
        "best_step": int(res.history.best_step),
        "steps_run": int(res.history.steps_run),
        "n_params": int(res.n_params),
        "seconds": elapsed,
    }


def _load_records(jsonl_path: str) -> dict[tuple[str, int], dict]:
    records: dict[tuple[str, int], dict] = {}
    if not os.path.exists(jsonl_path):
        return records
    with open(jsonl_path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            records[(rec["dataset"], int(rec["seed"]))] = rec
    return records


def summarize(out_dir: str, datasets: list[str], seeds: list[int]) -> str:
    """Aggregate JSONL records into per-dataset CSVs and a markdown summary."""
    import pandas as pd

    records = _load_records(os.path.join(out_dir, "results.jsonl"))
    lines = [
        "# Pi-HSVP-DSF Benchmark Summary",
        "",
        "## Overall sCRPS Comparison (mean ± std across seeds)",
        "",
        "| Dataset | Objective | Seeds | Exp 04 baseline CLOVER | Exp 04 Gaussian Pi-HSVP | Pi-HSVP-DSF | vs Exp 04 Pi-HSVP | vs Exp 04 baseline | Params | Avg Secs |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    per_level_sections: list[str] = ["", "## Per-Level sCRPS", ""]
    for ds in datasets:
        ds_recs = [records[(ds, s)] for s in seeds if (ds, s) in records]
        if not ds_recs:
            continue
        levels = list(ds_recs[0]["scrps"])
        vals = np.array([[r["scrps"][lv] for lv in levels] for r in ds_recs])
        means = vals.mean(axis=0)
        stds = vals.std(axis=0, ddof=0)

        ds_dir = os.path.join(out_dir, ds)
        os.makedirs(ds_dir, exist_ok=True)
        df = pd.DataFrame({"mean": means, "std": stds}, index=levels)
        df.index.name = "level"
        df.to_csv(os.path.join(ds_dir, f"{ds}_pi_hsvp_dsf_scrps.csv"))

        ov_mean, ov_std = float(means[0]), float(stds[0])
        obj = ds_recs[0]["objective"]
        n_params = ds_recs[0]["n_params"]
        avg_secs = float(np.mean([r["seconds"] for r in ds_recs]))

        ref = EXP04_REFERENCE.get(ds)
        if ref is not None:
            b_mean, b_std = ref["base"]
            p_mean, p_std = ref["pi_hs_vp"]
            b_str = f"{b_mean:.5f} ± {b_std:.5f}"
            p_str = f"{p_mean:.5f} ± {p_std:.5f}"
            d_pi = 100.0 * (p_mean - ov_mean) / p_mean
            d_base = 100.0 * (b_mean - ov_mean) / b_mean
            d_pi_str = f"{d_pi:+.2f}%"
            d_base_str = f"{d_base:+.2f}%"
        else:
            b_str = p_str = d_pi_str = d_base_str = "—"

        lines.append(
            f"| `{ds}` | `{obj}` | {len(ds_recs)} | {b_str} | {p_str} | "
            f"{ov_mean:.5f} ± {ov_std:.5f} | {d_pi_str} | {d_base_str} | "
            f"{n_params:,} | {avg_secs:.1f} |"
        )

        header = "| Dataset | Objective | Seeds | " + " | ".join(levels) + " |"
        sep = "|---|---|---:|" + "|".join("---:" for _ in levels) + "|"
        row = (
            f"| `{ds}` | `{obj}` | {len(ds_recs)} | "
            + " | ".join(f"{m:.5f} ± {s:.5f}" for m, s in zip(means, stds))
            + " |"
        )
        per_level_sections.extend([header, sep, row, ""])

    md = "\n".join(lines + per_level_sections) + "\n"
    md_path = os.path.join(out_dir, "summary.md")
    with open(md_path, "w", encoding="utf-8") as handle:
        handle.write(md)
    print(md)
    print(f"wrote {md_path}")
    return md_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pi_hsvp_dsf.bench",
        description="Run multi-seed benchmark of Pi-HSVP-DSF across the Exp 04 datasets.",
    )
    parser.add_argument("--dataset", action="append", default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--objective", choices=["auto", "energy", "crps"], default="auto")
    parser.add_argument("--rank", type=int, default=2)
    parser.add_argument("--n-flow-components", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out", default="results/pi_hsvp_dsf_bench")
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--force", action="store_true", help="rerun existing (dataset, seed)")
    parser.add_argument("--summary-only", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Execute pending benchmark jobs in parallel and write summary artifacts."""
    args = build_parser().parse_args(argv)
    datasets = list(args.dataset or EXP04_DATASETS)
    os.makedirs(args.out, exist_ok=True)
    jsonl_path = os.path.join(args.out, "results.jsonl")

    if not args.summary_only:
        existing = {} if args.force else _load_records(jsonl_path)
        jobs = [
            (
                ds,
                seed,
                args.objective,
                args.rank,
                args.n_flow_components,
                args.threads,
                args.out,
                tuple(args.overrides),
            )
            for ds in datasets
            for seed in args.seeds
            if (ds, seed) not in existing
        ]
        if jobs:
            print(
                f"Running {len(jobs)} job(s) with workers={args.workers}, "
                f"threads={args.threads} -> {args.out}",
                flush=True,
            )
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                with open(jsonl_path, "a", encoding="utf-8") as handle:
                    for rec in pool.map(_one, jobs):
                        handle.write(json.dumps(rec) + "\n")
                        handle.flush()
                        print(
                            f"done {rec['dataset']} seed={rec['seed']} "
                            f"obj={rec['objective']} overall={rec['scrps']['Overall']:.5f} "
                            f"({rec['seconds']}s)",
                            flush=True,
                        )
    summarize(args.out, datasets, args.seeds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
