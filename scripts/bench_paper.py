"""The benchmark behind the paper: every head, every dataset, rolling origins.

    python scripts/bench_paper.py                      # everything, resumable
    python scripts/bench_paper.py --heads gaussian dsf --datasets labour --seeds 3

One job = (dataset, head, seed, origin offset). Each trains CLOVER once with that
head, forecasts the test window and records, as one JSON line:

    scrps        sCRPS per level and Overall (1% quantile grid, 1000 samples)
    tail_ql      scaled quantile loss at q = 0.025 and 0.975, per level
    coverage     share of observations inside the central 50/80/95% intervals
    pit_ks       Kolmogorov-Smirnov distance of the bottom-level PITs from uniform
    pit_bottom   the bottom-level PITs themselves (heads in PIT_HEADS)
    energy       energy score of the standardized bottom vector, mean over steps
    variogram    variogram score (p = 0.5) of the same vector
    mechanism    rho (Gaussian variance share added after the warp) and learned
                 shape summaries (skew-t nu/lambda, flow kurtosis), when defined

Determinism: one intra-op thread per worker and a fixed seed per job, so a job
re-run on the same machine reproduces its numbers (`--check-determinism`).
Results append to --jsonl as they finish; finished jobs are skipped on a re-run.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# label -> (registered head, extra config overrides)
HEADS = {
    "gaussian": ("factor_model", []),
    "skew_t": ("skew_t", []),
    "gmm": ("gmm", []),
    "dsf": ("normalizing_flow", []),
    "spline_copula": ("copula_spline", []),
    "dsf_copula": ("copula_dsf", []),
    "spline_idio": ("idio_spline", []),
    "dsf_k4": ("normalizing_flow", ["model.n_flow_components=4"]),
    "dsf_k16": ("normalizing_flow", ["model.n_flow_components=16"]),
}
MAIN_HEADS = [
    "gaussian",
    "skew_t",
    "gmm",
    "dsf",
    "spline_copula",
    "dsf_copula",
    "spline_idio",
]
# Origin offsets (rows dropped from the end). Multiples of h give non-overlapping
# test windows; traffic (h = 1) steps a week. Short series get fewer origins so
# every origin keeps a usable training set.
ORIGINS = {
    "labour": [0, 12, 24, 36],
    "prison": [0, 8],
    "tourism_small": [0, 4, 8],
    "wiki2": [0, 7, 14, 21],
    "traffic": [0, 7, 14, 21],
    "tourism_large": [0, 12, 24, 36],
}
DATASETS = list(ORIGINS)
COVERAGE_LEVELS = (0.5, 0.8, 0.95)
PIT_HEADS = ("gaussian", "dsf", "spline_copula")  # raw PITs kept for figures
TAIL_Q = (0.025, 0.975)
MC_SHAPE = 2000  # draws used to summarise a learned shape


def _scaled_ql(y, samples, q, mask):
    import numpy as np

    pred = np.quantile(samples[mask], q, axis=-1)
    diff = y[mask] - pred
    loss = np.maximum(q * diff, (q - 1.0) * diff).sum()
    return float(2.0 * loss / np.abs(y[mask]).sum())


def _energy(y, x):
    """Mean over steps of E|X - y| - E|X - X'| / 2; y [n, h], x [n, h, S]."""
    import numpy as np

    s = x.shape[-1] // 2
    term1 = np.linalg.norm(x - y[..., None], axis=0).mean(axis=-1)
    term2 = np.linalg.norm(x[..., :s] - x[..., s : 2 * s], axis=0).mean(axis=-1)
    return float((term1 - 0.5 * term2).mean())


def _variogram(y, x, p=0.5, chunk=100):
    """Mean over steps of sum_{i<j} (|y_i - y_j|^p - E|X_i - X_j|^p)^2."""
    import numpy as np

    n, h, s = x.shape
    iu = np.triu_indices(n, k=1)
    total = 0.0
    for t in range(h):
        obs = np.abs(y[:, t, None] - y[None, :, t]) ** p
        exp = np.zeros((n, n))
        for start in range(0, s, chunk):
            block = x[:, t, start : start + chunk]  # [n, c]
            exp += (np.abs(block[:, None, :] - block[None, :, :]) ** p).sum(-1)
        exp /= s
        total += ((obs - exp)[iu] ** 2).sum()
    return float(total / h)


def _mechanism(params) -> dict:
    """Shape summaries of the bottom-level law, in normalized units."""
    import torch
    from scipy import stats as st

    from contracts import (
        CopulaDSFParams,
        CopulaSplineParams,
        FactorParams,
        FlowParams,
        GMMParams,
        IdioSplineParams,
        SkewTParams,
    )
    from model.distribution import _dsf_transform, _rational_quadratic_spline

    out: dict = {}
    f2 = (params.F**2).sum(-1).flatten()  # factor-term variance per (h, series)
    gen = torch.Generator().manual_seed(0)
    z = torch.randn(MC_SHAPE, generator=gen)

    def flat(t):
        return t.reshape(-1, t.shape[-1]) if t.dim() > 3 else t.flatten()

    warp = None
    if isinstance(params, FlowParams):  # CopulaDSFParams included
        w, a, b = flat(params.flow_w), flat(params.flow_a), flat(params.flow_b)
        warp = _dsf_transform(z[None, :].expand(len(w), -1), w, a, b)
    elif isinstance(params, (IdioSplineParams, CopulaSplineParams)):
        sw, sh, sd = flat(params.spline_w), flat(params.spline_h), flat(params.spline_d)
        warp = _rational_quadratic_spline(z[None, :].expand(len(sw), -1), sw, sh, sd, 4.0)
    sigma = params.sigma.flatten() if not isinstance(params, GMMParams) else None

    additive = isinstance(params, (IdioSplineParams, SkewTParams, FactorParams)) or (
        isinstance(params, FlowParams) and not isinstance(params, CopulaDSFParams)
    )
    if warp is not None:
        var_t = warp.var(dim=1)
        kurt_warp = torch.as_tensor(st.kurtosis(warp.numpy(), axis=1))
        out["warp_kurtosis_median"] = float(kurt_warp.median())
        if additive:
            rho = f2 / (sigma**2 * var_t + f2)
            out["rho_median"] = float(rho.median())
            out["rho_mean"] = float(rho.mean())
            # realised marginal = sigma * T(z) + N(0, |F|^2): cumulant algebra gives
            # excess kurtosis kappa * (1 - rho)^2 for a warp with excess kurtosis kappa
            out["marginal_kurtosis_median"] = float((kurt_warp * (1 - rho) ** 2).median())
        else:
            out["marginal_kurtosis_median"] = float(kurt_warp.median())
    elif isinstance(params, SkewTParams):
        out["nu_median"] = float(params.nu.median())
        out["lam_abs_median"] = float(params.lam.abs().median())
        rho = f2 / (sigma**2 + f2)
        out["rho_median"] = float(rho.median())
    elif isinstance(params, GMMParams):
        weights = torch.softmax(params.logits, dim=-1)
        out["gmm_max_weight_median"] = float(weights.max(-1).values.median())
    elif isinstance(params, FactorParams):
        rho = f2 / (sigma**2 + f2)
        out["rho_median"] = float(rho.median())
    return out


def _one(job: tuple) -> dict:
    dataset, label, seed, offset = job
    import numpy as np
    import torch

    torch.set_num_threads(1)
    from config import load_config
    from model.normalization import denormalize_params
    from pipeline.batching import WindowBatcher, hist_feature_stats
    from pipeline.runner import build_model, forecast, prepare
    from training.metrics import scrps_by_level
    from training.trainer import Trainer, seed_everything

    head, extra = HEADS[label]
    config = load_config(
        dataset,
        overrides=[f"model.head={head}", f"data.origin_offset={offset}", *extra],
    )
    start = time.time()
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

    history = Trainer(model, config.train, device="cpu", verbose=False).fit(
        batcher(split.train), batcher(split.val)
    )
    ev = config.eval
    test = batcher(split.test)
    samples = forecast(model, test, ev.num_samples, ev, data.level_slices)  # [N,h,S]
    with torch.no_grad():
        model.eval()
        batch = test.batch([0])
        params = denormalize_params(model(batch.windows), batch.scale)
        norm_params = model(batch.windows)
    t0, h = split.test[0].t, config.data.h
    y = data.values[t0 : t0 + h].T.astype(np.float64)
    levels = dict(data.level_slices)
    masks = {"Overall": np.ones(len(y), dtype=bool)}
    for name, (lo, hi) in levels.items():
        m = np.zeros(len(y), dtype=bool)
        m[lo:hi] = True
        masks[name] = m

    record = {
        "dataset": dataset,
        "head": label,
        "seed": seed,
        "origin_offset": offset,
        "test_t": int(t0),
        "scrps": scrps_by_level(
            y, samples, levels, estimator=ev.estimator, quantile_step=ev.quantile_step
        ),
        "tail_ql": {
            f"{q}": {k: _scaled_ql(y, samples, q, m) for k, m in masks.items()}
            for q in TAIL_Q
        },
    }
    lo_q = {c: np.quantile(samples, (1 - c) / 2, axis=-1) for c in COVERAGE_LEVELS}
    hi_q = {c: np.quantile(samples, (1 + c) / 2, axis=-1) for c in COVERAGE_LEVELS}
    record["coverage"] = {
        f"{c}": {
            k: float(((y >= lo_q[c]) & (y <= hi_q[c]))[m].mean())
            for k, m in masks.items()
        }
        for c in COVERAGE_LEVELS
    }
    nb = data.n_bottom
    rng = np.random.default_rng(seed)
    below = (samples[-nb:] < y[-nb:, :, None]).mean(-1)
    ties = (samples[-nb:] == y[-nb:, :, None]).mean(-1)
    pit = below + rng.uniform(size=below.shape) * ties  # randomized PIT
    from scipy import stats as st

    record["pit_ks"] = float(st.kstest(pit.ravel(), "uniform").statistic)
    if label in PIT_HEADS:
        record["pit_bottom"] = np.round(pit, 4).tolist()
    # Dependence scores on the bottom vector, each series divided by its mean
    # absolute insample level so no single series dominates the norm.
    L = config.data.input_size
    level = np.abs(data.bottom[t0 - L : t0]).mean(axis=0) + 1e-8  # [Nb]
    yb, xb = y[-nb:] / level[:, None], samples[-nb:] / level[:, None, None]
    record["energy"] = _energy(yb, xb)
    record["variogram"] = _variogram(yb, xb)
    record["mechanism"] = _mechanism(norm_params)
    record.update(
        n_params=sum(p.numel() for p in model.parameters()),
        steps_run=history.steps_run,
        best_step=history.best_step,
        best_val=history.best_val,
        seconds=time.time() - start,
    )
    del params
    return record


def _read(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--heads", nargs="+", default=MAIN_HEADS)
    parser.add_argument(
        "--seeds",
        type=int,
        default=12,
        help="seeds at each dataset's first (official) origin",
    )
    parser.add_argument(
        "--extra-origin-seeds",
        type=int,
        default=6,
        help="seeds at every further rolling origin",
    )
    parser.add_argument("--origins", choices=["all", "first"], default="all")
    parser.add_argument("--workers", type=int, default=11)
    parser.add_argument("--jsonl", default="results/paper/runs.jsonl")
    parser.add_argument(
        "--check-determinism",
        action="store_true",
        help="re-run one finished job per dataset and compare",
    )
    args = parser.parse_args(argv)
    path = os.path.join(PROJECT_ROOT, args.jsonl)
    os.makedirs(os.path.dirname(path), exist_ok=True)

    if args.check_determinism:
        done = _read(path)
        for dataset in args.datasets:
            prior = next((r for r in done if r["dataset"] == dataset), None)
            if prior is None:
                continue
            again = _one((dataset, prior["head"], prior["seed"], prior["origin_offset"]))
            same = abs(again["scrps"]["Overall"] - prior["scrps"]["Overall"])
            print(
                f"{dataset:<14} {prior['head']:<14} seed {prior['seed']} "
                f"offset {prior['origin_offset']}: |delta Overall| = {same:.3e}"
            )
        return 0

    done = {(r["dataset"], r["head"], r["seed"], r["origin_offset"]) for r in _read(path)}
    jobs = [
        (d, h, s, o)
        for d in args.datasets
        for o in (ORIGINS[d] if args.origins == "all" else ORIGINS[d][:1])
        for s in range(args.seeds if o == ORIGINS[d][0] else args.extra_origin_seeds)
        for h in args.heads
        if (d, h, s, o) not in done
    ]
    # The slowest dataset first so the pool ends evenly.
    cost = {"tourism_large": 0, "traffic": 1, "wiki2": 2}
    jobs.sort(key=lambda j: cost.get(j[0], 3))
    print(f">>> {len(jobs)} jobs ({len(done)} already done)", flush=True)
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for record in pool.map(_one, jobs):
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            print(
                f"    {record['dataset']:<14} {record['head']:<14} "
                f"seed {record['seed']:<2} off {record['origin_offset']:<3} "
                f"overall={record['scrps']['Overall']:.5f} "
                f"({record['seconds']:.0f}s, wall {time.time() - started:.0f}s)",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
