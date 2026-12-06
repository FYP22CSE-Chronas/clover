"""Extended evaluation: CLOVER vs HINT vs seasonal-naive on more than sCRPS.

    python -m experiments.eval.run --datasets tourism_small labour --seeds 5
    python -m experiments.eval.table          # final comparison table

Every model is scored on the same test window with the same functions: per-level
sCRPS, MASE, pinball loss, interval coverage / width / Winkler at 50/80/95%, PIT
deviation, coherence error, energy and variogram scores (bottom level), plus
training time, inference time and parameter count. One JSON line per
(dataset, model, seed) lands in experiments/eval/results/runs.jsonl; finished cells
are skipped on a re-run.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "results", "runs.jsonl")
MODELS = ["seasonal_naive", "clover", "hint", "clover_snapv", "clover_flow"]
# The two strongest CLOVER upgrades from earlier sCRPS benchmarks (bench5_*.json).
CLOVER_VARIANTS = {
    "clover": (),
    "clover_snapv": ("train.snapshot_count=5", "train.snapshot_select=validation"),
    "clover_flow": ("model.head=normalizing_flow",),
}
SEASON = {"tourism_small": 4, "labour": 12, "traffic": 7, "wiki2": 7}
NUM_SAMPLES = 1000


def _score(dataset, model, seed, y_true, samples, history, S, level_slices, **extra):
    from experiments.ric_clover.joint_metrics import joint_scores
    from training.metrics import extended_metrics, scrps_by_level

    n_bottom = S.shape[1]
    scale = np.abs(history[:, -n_bottom:]).mean(axis=0)
    return {
        "dataset": dataset,
        "model": model,
        "seed": seed,
        "scrps": scrps_by_level(y_true, samples, level_slices),
        **extended_metrics(y_true, samples, history, SEASON[dataset], S),
        **joint_scores(samples, y_true, n_bottom, scale),
        **extra,
    }


def _clover(dataset: str, seed: int, model: str = "clover") -> dict:
    from config import load_config
    from pipeline.runner import prepare, run

    config = load_config(dataset, overrides=CLOVER_VARIANTS[model])
    ds, _, split = prepare(config)
    result = run(config, seed=seed, verbose=False)
    t0 = split.test[0].t
    return _score(
        dataset, model, seed, result.y_true, result.samples,
        ds.values[:t0].astype(np.float64), ds.S, ds.level_slices,
        train_seconds=result.extras["train_seconds"],
        infer_seconds=result.extras["infer_seconds"],
        n_params=result.n_params,
    )


def _hint(dataset: str, seed: int) -> dict:
    from config import load_config
    from experiments.hint.data import Windows, prepare
    from experiments.hint.model import HINT
    from experiments.hint.train import FitConfig, fit, forecast, reconcile
    from training.trainer import seed_everything

    with open(os.path.join(HERE, "..", "hint", "selected.json"), encoding="utf-8") as f:
        chosen = json.load(f)[dataset]
    config = load_config(dataset)
    data = prepare(config)
    seed_everything(seed)
    model = HINT(chosen["input_size"], data.h, kernel="gaussian")
    cfg = FitConfig(
        input_size=chosen["input_size"],
        learning_rate=chosen["learning_rate"],
        reconciler=chosen["reconciler"],
    )
    result = fit(model, data, cfg, seed=seed)
    started = time.perf_counter()
    raw = forecast(model, Windows(data, chosen["input_size"]), [data.test_origin],
                   NUM_SAMPLES, seed)
    samples = reconcile(data.S, raw, chosen["reconciler"])[0]
    infer_seconds = time.perf_counter() - started
    o = data.test_origin
    y = data.values[o : o + data.h].T.astype(np.float64)
    return _score(
        dataset, "hint", seed, y, samples, data.values[:o].astype(np.float64),
        data.S, data.level_slices,
        train_seconds=result.seconds,
        infer_seconds=infer_seconds,
        n_params=sum(p.numel() for p in model.parameters()),
    )


def _naive(dataset: str, seed: int) -> dict:
    """Seasonal-naive with bootstrapped seasonal residuals, coherent by construction.

    Bottom series repeat their last observed season. Uncertainty comes from whole
    rows of past seasonal differences (all bottom series at one date, so their
    correlation is kept), summed over ceil(k / m) seasons for step k; samples are
    clipped at zero and aggregated through S.
    """
    from config import load_config
    from pipeline.runner import prepare

    config = load_config(dataset)
    ds, _, split = prepare(config)
    h, m, S = config.data.h, SEASON[dataset], ds.S
    t0 = split.test[0].t
    history = ds.values[:t0].astype(np.float64)  # [T, N]
    bottom = history[:, -S.shape[1]:]
    started = time.perf_counter()
    resid = bottom[m:] - bottom[:-m]  # [T-m, Nb]
    rng = np.random.default_rng(seed)
    samples_b = np.empty((S.shape[1], h, NUM_SAMPLES))
    for k in range(h):
        point = bottom[t0 - m + (k % m)]
        n_seasons = k // m + 1
        draws = sum(resid[rng.integers(0, len(resid), NUM_SAMPLES)]
                    for _ in range(n_seasons))  # [N, Nb]
        samples_b[:, k, :] = np.maximum(point[None, :] + draws, 0.0).T
    samples = np.einsum("ij,jhs->ihs", S, samples_b)
    infer_seconds = time.perf_counter() - started
    y = ds.values[t0 : t0 + h].T.astype(np.float64)
    return _score(
        dataset, "seasonal_naive", seed, y, samples, history, S, ds.level_slices,
        train_seconds=0.0, infer_seconds=infer_seconds, n_params=0,
    )


def _job(job: tuple[str, str, int, int]) -> dict:
    dataset, model, seed, threads = job
    import torch

    torch.set_num_threads(threads)
    if model in CLOVER_VARIANTS:
        return _clover(dataset, seed, model)
    return {"hint": _hint, "seasonal_naive": _naive}[model](dataset, seed)


def _done() -> set[tuple[str, str, int]]:
    if not os.path.exists(RUNS):
        return set()
    with open(RUNS, encoding="utf-8") as f:
        return {(r["dataset"], r["model"], r["seed"])
                for r in map(json.loads, filter(str.strip, f))}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["tourism_small", "labour"])
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    done = _done()
    jobs = [(d, m, s, args.threads) for d in args.datasets for m in args.models
            for s in range(args.seeds) if (d, m, s) not in done]
    os.makedirs(os.path.dirname(RUNS), exist_ok=True)
    print(f"{len(jobs)} runs to do", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for record in pool.map(_job, jobs):
            with open(RUNS, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            print(f"  {record['dataset']:<14}{record['model']:<16}seed {record['seed']}"
                  f"  sCRPS {record['scrps']['Overall']:.4f}"
                  f"  train {record['train_seconds']:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
