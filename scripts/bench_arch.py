"""Architecture benchmark: cross-series mixers (and later encoders) under a
validation-only protocol. See docs/experiments/gnn_validation.md.

    python scripts/bench_arch.py                               # the whole plan
    python scripts/bench_arch.py --datasets wiki2 --arms mlp gnn --seeds 5

One job = (dataset, arm, seed, origin offset). Each origin is either

    eval  reported test origins, the same offsets as the paper benchmark, or
    dev   earlier origins whose windows all precede every eval test window; they
          are the only data any architecture choice may be made on.

Each job trains CLOVER once and records, as one JSON line:

    levels       per level: CRPS numerator and |y| denominator (so any group of
                 levels pools exactly), sCRPS, relative bias, 80/95% coverage,
                 spread ratio (RMSE of the mean / mean predictive sd)
    groups       sCRPS of Overall, Top (first level), Intermediate (levels between,
                 pooled), Bottom (last level)
    dep_ratio    Var(top) / sum Var(bottom) of the predictive samples, mean over h:
                 how much common variance the forecast puts on the aggregate
    coherence    max |aggregate - S_agg @ bottom| over samples, relative to max |x|
    n_params     total, mixer and encoder parameter counts
    timing       train_seconds, infer_seconds (test forecast), sec_per_step

Determinism: one intra-op thread per worker and a fixed seed per job, so a re-run
reproduces a job's numbers exactly. Timings are taken under the worker
concurrency of the run; compare them only within one run.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# arm -> config overrides. `off` is the dataset config with the mixer disabled;
# the *100 arms fix the mixer width for datasets whose config disables it (labour).
ARMS = {
    "mlp": ["model.mixer=cross_series_mlp"],
    "gnn": ["model.mixer=cross_series_gnn"],
    "off": ["model.mixer=cross_series_mlp", "model.cross_series_hidden=0"],
    "mlp100": ["model.mixer=cross_series_mlp", "model.cross_series_hidden=100"],
    "gnn100": ["model.mixer=cross_series_gnn", "model.cross_series_hidden=100"],
    # E4: the dataset's original config (`cnn`) against Transformer encoders that
    # replace only the temporal CNN; the mixer stays as configured (the MLP, or off
    # on labour). Named tf<d_model>x<layers>, 4 heads, feed-forward 2 * d_model.
    "cnn": [],
    "tf16x1_cnn": [
        "model.encoder=cnn_transformer",
        "model.tf_d_model=16",
        "model.tf_layers=1",
    ],
    **{
        f"tf{d}x{n}": [
            "model.encoder=transformer",
            f"model.tf_d_model={d}",
            f"model.tf_layers={n}",
        ]
        for d in (16, 32)
        for n in (1, 2)
    },
}
TF_CANDIDATES = ["tf16x1", "tf16x2", "tf32x1", "tf32x2"]
# dataset -> (arms, eval origin offsets, dev origin offsets). Eval offsets match
# scripts/bench_paper.py. Dev offsets continue the same step further back, so every
# dev window (validation and test) ends before the earliest eval test window.
# prison and tourism_small are too short for dev origins: they are evaluation-only.
PLAN = {
    "labour": (["off", "mlp100", "gnn100"], [0, 12, 24, 36], [48, 60, 72]),
    "traffic": (["mlp", "gnn"], [0, 7, 14, 21], [28, 35, 42]),
    "tourism_small": (["mlp", "gnn"], [0, 4, 8], []),
    "wiki2": (["mlp", "gnn"], [0, 7, 14, 21], [28, 35, 42]),
    "prison": (["mlp", "gnn"], [0, 8], []),
    "tourism_large": (["mlp", "gnn"], [0, 12, 24, 36], [48, 60]),
}
FIRST_STAGE = ["labour", "traffic", "tourism_small", "wiki2"]
# E4 uses the same origins; every arm runs on every dataset, and --arms/--roles pick
# the selection step (candidates on dev) or the evaluation step (cnn vs chosen).
E4_PLAN = {d: (["cnn", *TF_CANDIDATES], ev, dev) for d, (_, ev, dev) in PLAN.items()}
E4_CNN_PLAN = {
    d: (["cnn", "tf16x1", "tf16x1_cnn"], ev, dev) for d, (_, ev, dev) in PLAN.items()
}
EXPERIMENTS = {
    "gnn": (PLAN, "results/arch/runs.jsonl"),
    "e4": (E4_PLAN, "results/arch/e4.jsonl"),
    "e4_cnn": (E4_CNN_PLAN, "results/arch/e4_cnn.jsonl"),
}


def _level_stats(y, samples, lo, hi) -> dict:
    """CRPS pieces and calibration summaries for rows lo:hi."""
    import numpy as np

    from training.metrics import crps_from_quantiles

    yy, ss = y[lo:hi], samples[lo:hi]
    crps = crps_from_quantiles(yy, ss)
    den = float(np.abs(yy).sum())
    mean = ss.mean(-1)
    sd = ss.std(-1)
    out = {
        "num": float(crps.sum()),
        "den": den,
        "scrps": float(crps.sum() / den),
        "bias": float((mean - yy).sum() / den),
        "spread_ratio": float(np.sqrt(((mean - yy) ** 2).mean()) / max(sd.mean(), 1e-12)),
    }
    for c in (0.8, 0.95):
        q_lo = np.quantile(ss, (1 - c) / 2, axis=-1)
        q_hi = np.quantile(ss, (1 + c) / 2, axis=-1)
        out[f"cov{int(c * 100)}"] = float(((yy >= q_lo) & (yy <= q_hi)).mean())
    return out


def _groups(levels: dict) -> dict:
    """Pool level numerators/denominators into Overall, Top, Intermediate, Bottom."""
    names = list(levels)

    def pool(keys):
        num = sum(levels[k]["num"] for k in keys)
        den = sum(levels[k]["den"] for k in keys)
        return num / den if keys else None

    return {
        "Overall": pool(names),
        "Top": pool(names[:1]),
        "Intermediate": pool(names[1:-1]),
        "Bottom": pool(names[-1:]),
    }


def _one(job: tuple) -> dict:
    dataset, arm, seed, offset, role = job
    import numpy as np
    import torch

    torch.set_num_threads(1)
    from config import load_config
    from pipeline.batching import WindowBatcher, hist_feature_stats
    from pipeline.runner import build_model, forecast, prepare
    from training.trainer import Trainer, seed_everything

    config = load_config(dataset, overrides=[*ARMS[arm], f"data.origin_offset={offset}"])
    seed_everything(seed)
    data, features, split = prepare(config)
    model = build_model(config, data, features)
    hist_stats = hist_feature_stats(features, split.train_end)

    def batcher(windows) -> WindowBatcher:
        return WindowBatcher(
            windows,
            features,
            input_size=config.data.input_size,
            h=config.data.h,
            scaler=config.train.scaler,
            device="cpu",
            hist_stats=hist_stats,
        )

    start = time.perf_counter()
    history = Trainer(model, config.train, device="cpu", verbose=False).fit(
        batcher(split.train), batcher(split.val)
    )
    train_seconds = time.perf_counter() - start

    ev = config.eval
    test = batcher(split.test)
    start = time.perf_counter()
    samples = forecast(model, test, ev.num_samples, ev, data.level_slices)  # [N,h,S]
    infer_seconds = time.perf_counter() - start

    t0, h = split.test[0].t, config.data.h
    y = data.values[t0 : t0 + h].T.astype(np.float64)
    levels = {
        name: _level_stats(y, samples, lo, hi)
        for name, (lo, hi) in data.level_slices.items()
    }
    n_agg = data.n_series - data.n_bottom
    S_agg = np.asarray(data.S, dtype=np.float64)[:n_agg]
    implied = np.einsum("ab,bhs->ahs", S_agg, samples[n_agg:])
    coherence = float(
        np.abs(samples[:n_agg] - implied).max() / max(np.abs(samples).max(), 1e-12)
    )
    var_bottom = samples[n_agg:].var(-1).sum(0)  # [h]
    var_top = samples[0].var(-1)  # [h]
    dep_ratio = float((var_top / np.maximum(var_bottom, 1e-12)).mean())

    def count(module) -> int:
        return sum(p.numel() for p in module.parameters())

    return {
        "dataset": dataset,
        "arm": arm,
        "seed": seed,
        "origin_offset": offset,
        "role": role,
        "test_t": int(t0),
        "levels": levels,
        "groups": _groups(levels),
        "dep_ratio": dep_ratio,
        "coherence": coherence,
        "n_params": count(model),
        "mixer_params": count(model.mixer),
        "encoder_params": count(model.encoder),
        "steps_run": history.steps_run,
        "best_step": history.best_step,
        "best_val": history.best_val,
        "train_seconds": train_seconds,
        "infer_seconds": infer_seconds,
        "sec_per_step": train_seconds / max(history.steps_run, 1),
    }


def _read(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def jobs_for(datasets, arms, seeds: int, roles, plan=None) -> list[tuple]:
    out = []
    for d in datasets:
        plan_arms, eval_o, dev_o = (plan or PLAN)[d]
        for role, origins in (("eval", eval_o), ("dev", dev_o)):
            if role not in roles:
                continue
            for o in origins:
                for s in range(seeds):
                    for a in plan_arms:
                        if arms is None or a in arms:
                            out.append((d, a, s, o, role))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=FIRST_STAGE, choices=PLAN)
    parser.add_argument("--arms", nargs="+", default=None, choices=ARMS)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--roles", nargs="+", default=["eval", "dev"])
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--experiment", default="gnn", choices=EXPERIMENTS)
    parser.add_argument("--jsonl", default=None, help="default: the experiment's")
    args = parser.parse_args(argv)
    plan, default_jsonl = EXPERIMENTS[args.experiment]
    args.jsonl = args.jsonl or default_jsonl

    path = os.path.join(PROJECT_ROOT, args.jsonl)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    done = {(r["dataset"], r["arm"], r["seed"], r["origin_offset"]) for r in _read(path)}
    jobs = [
        j
        for j in jobs_for(args.datasets, args.arms, args.seeds, args.roles, plan)
        if j[:4] not in done
    ]
    print(f">>> {len(jobs)} jobs ({len(done)} already done)", flush=True)
    wall = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_one, j) for j in jobs]
        for future in as_completed(futures):
            record = future.result()
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            g = record["groups"]
            print(
                f"    {record['dataset']:<14} {record['arm']:<7} seed {record['seed']} "
                f"off {record['origin_offset']:>2} {record['role']:<4} "
                f"overall={g['Overall']:.5f} top={g['Top']:.5f} "
                f"bottom={g['Bottom']:.5f} ({record['train_seconds']:.0f}s, "
                f"wall {time.time() - wall:.0f}s)",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
