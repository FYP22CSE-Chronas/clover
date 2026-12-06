from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
sys.path.insert(0, PROJECT_ROOT)

from experiments.ric_clover.joint_metrics import joint_scores  # noqa: E402
from experiments.ric_dsf.model import (  # noqa: E402
    VARIANTS,
    load_combined_config,
    run_combined,
)
from pipeline.runner import prepare  # noqa: E402

DEFAULT_DATASETS = ["labour", "prison", "tourism_small", "traffic", "wiki2"]
DEFAULT_VARIANTS = [
    "base",
    "dsf",
    "ric_dsf",
    "ric_hybrid_dsf",
    "ric_dsf_snap",
    "ric_hybrid_dsf_snap",
]


def _one(job: tuple[str, str, int, int]) -> dict:
    dataset, variant, seed, backtest = job
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    result = run_combined(
        dataset=dataset,
        variant=variant,
        seed=seed,
        device="cpu",
        extra_overrides=["data.origin_offset=0"],
        backtest=backtest,
        verbose=False,
    )
    elapsed = time.perf_counter() - t0
    config, _ = load_combined_config(dataset, variant, ["data.origin_offset=0"])
    ds, _, split = prepare(config)
    scale = np.abs(ds.bottom[: split.train_end]).mean(axis=0)
    joint = joint_scores(result.samples, result.y_true, ds.n_bottom, scale)
    return {
        "dataset": dataset,
        "variant": variant,
        "seed": seed,
        "origin_offset": 0,
        "backtest": backtest,
        "scrps": result.scrps,
        "joint": joint,
        "n_params": result.n_params,
        "steps_run": result.history.steps_run,
        "best_val": result.history.best_val,
        "seconds": elapsed,
    }


def _read(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark RIC + DSF (CNN) on the paper window."
    )
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument(
        "--variants", nargs="+", default=DEFAULT_VARIANTS, choices=sorted(VARIANTS)
    )
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--backtest", type=int, default=0)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--jsonl", default="results/ric_dsf/paper_window.jsonl")
    args = parser.parse_args(argv)

    out_path = (
        args.jsonl
        if os.path.isabs(args.jsonl)
        else os.path.join(PROJECT_ROOT, args.jsonl)
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    done = {
        (r["dataset"], r["variant"], r["seed"], r.get("backtest", 0))
        for r in _read(out_path)
    }
    jobs = [
        (d, v, s, args.backtest)
        for d in args.datasets
        for v in args.variants
        for s in range(args.seeds)
        if (d, v, s, args.backtest) not in done
    ]
    print(f">>> {len(jobs)} jobs ({len(done)} already done)", flush=True)
    wall = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_one, j) for j in jobs]
        for fut in as_completed(futs):
            rec = fut.result()
            with open(out_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(rec) + "\n")
            print(
                f"  {rec['dataset']:<13} {rec['variant']:<20} s={rec['seed']} "
                f"Overall={rec['scrps']['Overall']:.5f} "
                f"energy={rec['joint']['energy']:.4f} "
                f"({rec['seconds']:.0f}s, wall={time.time() - wall:.0f}s)",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
