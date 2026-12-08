from __future__ import annotations

import argparse
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
from statsforecast.models import AutoETS

from config import ModelDims
from experiments.ortho_clover.bench import (
    _calibration_summary,
    _load_dataset_config,
    _sibling_correlation,
)
from experiments.ric_clover.joint_metrics import joint_scores
from experiments.ric_clover.network import RICClover, RICConfig
from pipeline.batching import WindowBatcher, hist_feature_stats
from pipeline.runner import forecast_windows, prepare
from training.metrics import scrps_by_level
from training.trainer import Trainer, seed_everything

SEASON_PERIODS: dict[str, int] = {
    "labour": 12,
    "aus_retail": 12,
    "tourism_large": 12,
    "us_deaths": 12,
    "synthetic_ric": 12,
    "synth_neg": 12,
    "synth_pos": 12,
    "synth_mixed": 12,
    "prison": 4,
    "tourism_small": 4,
    "traffic": 7,
    "wiki2": 7,
    "police": 7,
}

# Standard rolling-origin protocol matching our main OrthoCLOVER table.
DEFAULT_ORIGINS: dict[str, int | None] = {
    "labour": 4,
    "aus_retail": 4,
    "tourism_large": 4,
    "wiki2": 4,
    "traffic": 7,
    "prison": None,
    "tourism_small": None,
    "synthetic_ric": None,
}

Z80 = 1.2815515655446004


def _schafer_strimmer_corr(res: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact Schafer-Strimmer correlation shrinkage + residual stds for [T, N]."""
    t_len, n_ser = res.shape
    xc = res - res.mean(axis=0, keepdims=True)
    sd = np.sqrt((xc**2).mean(axis=0)).clip(min=1e-6)
    z = xc / sd[None, :]
    r_emp = (z.T @ z) / max(t_len, 1)
    np.fill_diagonal(r_emp, 1.0)

    if t_len < 3 or n_ser < 2:
        return np.eye(n_ser, dtype=np.float64), sd

    # Analytic optimal shrinkage intensity toward the identity correlation matrix.
    z2 = z**2
    var_sum = float(np.sum((z2.T @ z2) / t_len - r_emp**2))
    var_diag = float(np.sum(np.diag((z2.T @ z2) / t_len - r_emp**2)))
    num = max(0.0, var_sum - var_diag) / max(t_len - 1, 1)
    den = float(np.sum(r_emp**2) - np.sum(np.diag(r_emp) ** 2))
    lam = 1.0 if den <= 1e-12 else float(np.clip(num / den, 0.0, 1.0))

    r_shr = (1.0 - lam) * r_emp + lam * np.eye(n_ser, dtype=np.float64)
    return r_shr, sd


def _fit_ets_origin(
    history: np.ndarray, h: int, season_length: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit AutoETS per series on [T, N] -> (mu [N, h], sd [N, h], residuals [T, N])."""
    t_len, n_ser = history.shape
    mu = np.zeros((n_ser, h), dtype=np.float64)
    sd = np.zeros((n_ser, h), dtype=np.float64)
    res = np.zeros((t_len, n_ser), dtype=np.float64)

    eff_m = season_length if t_len >= 2 * season_length else 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(n_ser):
            y = history[:, i].astype(np.float64)
            try:
                model = AutoETS(season_length=eff_m)
                out = model.forecast(y=y, h=h, level=[80], fitted=True)
                mean_i = np.asarray(out["mean"], dtype=np.float64)
                fitted_i = np.asarray(out["fitted"], dtype=np.float64)
                res_i = np.nan_to_num(y - fitted_i, nan=0.0)
                if "hi-80" in out and "lo-80" in out:
                    hi = np.asarray(out["hi-80"], dtype=np.float64)
                    lo = np.asarray(out["lo-80"], dtype=np.float64)
                    sd_i = np.maximum((hi - lo) / (2.0 * Z80), 1e-6)
                else:
                    base_sd = max(float(res_i.std()), 1e-6)
                    sd_i = base_sd * np.sqrt(np.arange(1, h + 1, dtype=np.float64))
            except Exception:
                # Fallback to naive drift/random walk if ETS fails on degenerate series.
                mean_i = np.full(h, y[-1], dtype=np.float64)
                diff = np.diff(y, prepend=y[0])
                res_i = diff
                base_sd = max(float(diff.std()), 1e-6)
                sd_i = base_sd * np.sqrt(np.arange(1, h + 1, dtype=np.float64))

            if not np.all(np.isfinite(mean_i)):
                mean_i = np.full(h, y[-1], dtype=np.float64)
            if not np.all(np.isfinite(sd_i)):
                base_sd = max(float(np.std(np.diff(y))), 1e-6)
                sd_i = base_sd * np.sqrt(np.arange(1, h + 1, dtype=np.float64))

            mu[i] = mean_i
            sd[i] = sd_i
            res[:, i] = res_i
    return mu, sd, res


def _sample_mvn(mean: np.ndarray, cov: np.ndarray, n_samples: int, rng) -> np.ndarray:
    """Draw [d, n_samples] from N(mean, cov) via symmetric eigendecomposition."""
    cov_sym = 0.5 * (cov + cov.T)
    vals, vecs = np.linalg.eigh(cov_sym)
    vals = np.maximum(vals, 0.0)
    z = rng.standard_normal((len(mean), n_samples))
    return mean[:, None] + (vecs * np.sqrt(vals)[None, :]) @ z


def run_ets_baselines(
    dataset: str,
    origins: int | None = None,
    num_samples: int = 1000,
    seed: int = 0,
) -> list[dict]:
    """Run AutoETS + {BottomUp, MinT-Shrink, PermBU} on exact rolling-origin splits."""
    t0 = time.perf_counter()
    cfg = _load_dataset_config(dataset, origins=origins, overrides=[])
    ds, _, split = prepare(cfg)
    h = cfg.data.h
    nb = ds.n_bottom
    S = ds.S.astype(np.float64)
    m = SEASON_PERIODS.get(dataset, 1)
    rng = np.random.default_rng(seed)

    draws_by_method: dict[str, list[np.ndarray]] = {
        "ets_bu": [],
        "ets_mint": [],
        "ets_permbu": [],
    }

    for w in split.test:
        hist = ds.values[: w.t]
        mu, sd, res = _fit_ets_origin(hist, h=h, season_length=m)
        r_shr, res_sd = _schafer_strimmer_corr(res)
        w_base = (res_sd[:, None] * r_shr) * res_sd[None, :]
        # Exact MinT-Shrink projection matrix P = (S^T W^{-1} S)^{-1} S^T W^{-1}.
        w_reg = w_base + 1e-6 * float(np.mean(np.diag(w_base))) * np.eye(S.shape[0])
        w_inv_s = np.linalg.solve(w_reg, S)
        p_mint = np.linalg.solve(S.T @ w_inv_s, w_inv_s.T)  # [Nb, Na+Nb]

        mu_b = mu[-nb:]  # [Nb, h]
        sd_b = sd[-nb:]  # [Nb, h]
        res_b = res[-min(res.shape[0], 500) :, -nb:]  # [T_res, Nb]

        bu_h = np.zeros((S.shape[0], h, num_samples), dtype=np.float64)
        mint_h = np.zeros((S.shape[0], h, num_samples), dtype=np.float64)
        perm_h = np.zeros((S.shape[0], h, num_samples), dtype=np.float64)

        for step in range(h):
            # 1. Bottom-Up (independent bottom draws -> clip -> aggregate).
            z_bu = rng.standard_normal((nb, num_samples))
            b_bu = np.maximum(
                mu_b[:, step : step + 1] + sd_b[:, step : step + 1] * z_bu, 0.0
            )
            bu_h[:, step, :] = S @ b_bu

            # 2. MinT-Shrink (reconciled mean + covariance -> clip -> aggregate).
            mu_rec = p_mint @ mu[:, step]
            w_step = (sd[:, step : step + 1] * r_shr) * sd[None, :, step]
            cov_rec = p_mint @ w_step @ p_mint.T
            b_mint = np.maximum(_sample_mvn(mu_rec, cov_rec, num_samples, rng), 0.0)
            mint_h[:, step, :] = S @ b_mint

            # 3. PermBU (empirical rank copula of insample bottom residuals).
            idx = rng.integers(0, res_b.shape[0], size=num_samples)
            emp_block = res_b[idx]  # [N, Nb]
            # Break ties reproducibly with tiny jitter.
            emp_ranks = np.argsort(
                np.argsort(
                    emp_block + 1e-12 * rng.standard_normal(emp_block.shape), axis=0
                ),
                axis=0,
            )  # [N, Nb]
            b_perm = np.zeros((nb, num_samples), dtype=np.float64)
            for i in range(nb):
                marg = np.sort(
                    mu_b[i, step] + sd_b[i, step] * rng.standard_normal(num_samples)
                )
                b_perm[i] = np.maximum(marg[emp_ranks[:, i]], 0.0)
            perm_h[:, step, :] = S @ b_perm

        draws_by_method["ets_bu"].append(bu_h)
        draws_by_method["ets_mint"].append(mint_h)
        draws_by_method["ets_permbu"].append(perm_h)

    y_true = np.concatenate([ds.values[w.t : w.t + h] for w in split.test]).T.astype(
        np.float64
    )
    train_scale = np.abs(ds.bottom[: split.train_end]).mean(axis=0)
    elapsed = time.perf_counter() - t0

    records: list[dict] = []
    for method, chunks in draws_by_method.items():
        samples = np.concatenate(chunks, axis=1)  # [Na+Nb, k*h, N]
        scrps = scrps_by_level(
            y_true,
            samples,
            ds.level_slices,
            estimator=cfg.eval.estimator,
            quantile_step=cfg.eval.quantile_step,
        )
        joint = joint_scores(samples, y_true, nb, train_scale)
        cal = _calibration_summary(samples, y_true, ds.level_slices)
        sib_r = _sibling_correlation(samples, ds.S)
        records.append(
            {
                "dataset": dataset,
                "variant": method,
                "seed": seed,
                "origins": origins or 1,
                "scrps": scrps,
                "energy": joint["energy"],
                "variogram": joint["variogram"],
                "sibling_corr": sib_r,
                "calibration": cal,
                "seconds": round(elapsed, 2),
            }
        )
    return records


def run_ric_one(
    dataset: str,
    seed: int,
    origins: int | None = None,
    threads: int = 1,
) -> dict:
    """Run ungated RIC-CLOVER (tree target + analytic shrinkage) on exact same split."""
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    seed_everything(seed)

    t0 = time.perf_counter()
    cfg = _load_dataset_config(dataset, origins=origins, overrides=[])
    ds, features, split = prepare(cfg)
    dims = ModelDims(
        h=cfg.data.h,
        input_size=cfg.data.input_size,
        n_stat_features=features.n_static,
        n_futr_features=features.n_future,
        n_hist_features=features.n_hist,
    )
    ric_cfg = RICConfig(source="diff", mode="ric", target="tree", shrink="analytic")
    model = RICClover(cfg.model, dims, ds.S, ric=ric_cfg, coint_beta=features.coint_beta)

    hist_stats = hist_feature_stats(features, split.train_end)

    def make_batcher(windows) -> WindowBatcher:
        return WindowBatcher(
            windows,
            features,
            input_size=cfg.data.input_size,
            h=cfg.data.h,
            scaler=cfg.train.scaler,
            device="cpu",
            hist_stats=hist_stats,
        )

    train_b = make_batcher(split.train)
    val_b = make_batcher(split.val)
    test_b = make_batcher(split.test)

    trainer = Trainer(model, cfg.train, device="cpu", verbose=False)
    history = trainer.fit(train_b, val_b)
    samples = forecast_windows(
        model, test_b, cfg.eval.num_samples, cfg.eval, ds.level_slices
    )
    y_true = np.concatenate(
        [ds.values[w.t : w.t + cfg.data.h] for w in split.test]
    ).T.astype(np.float64)
    scrps = scrps_by_level(
        y_true,
        samples,
        ds.level_slices,
        estimator=cfg.eval.estimator,
        quantile_step=cfg.eval.quantile_step,
    )
    train_scale = np.abs(ds.bottom[: split.train_end]).mean(axis=0)
    joint = joint_scores(samples, y_true, ds.n_bottom, train_scale)
    cal = _calibration_summary(samples, y_true, ds.level_slices)
    sib_r = _sibling_correlation(samples, ds.S)
    elapsed = time.perf_counter() - t0
    return {
        "dataset": dataset,
        "variant": "ric_tree",
        "seed": seed,
        "origins": origins or 1,
        "steps_run": history.steps_run,
        "scrps": scrps,
        "energy": joint["energy"],
        "variogram": joint["variogram"],
        "sibling_corr": sib_r,
        "calibration": cal,
        "seconds": round(elapsed, 2),
    }


def run_hiere2e_one(
    dataset: str,
    seed: int,
    origins: int | None = None,
    threads: int = 1,
) -> dict:
    """Run HierE2E (Rangapuram et al., ICML 2021) on the exact same rolling split."""
    from experiments.hiere2e.data import (
        LAGS,
        HierData,
        Windows,
        infer_freq,
        time_features,
    )
    from experiments.hiere2e.model import HierE2E
    from experiments.hiere2e.train import FitConfig, fit, forecast

    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    seed_everything(seed)

    t0 = time.perf_counter()
    cfg = _load_dataset_config(dataset, origins=origins, overrides=[])
    ds, _, split = prepare(cfg)
    h = cfg.data.h
    freq = infer_freq(ds.dates)
    lags = LAGS[freq]
    val_origins = sorted(w.t for w in split.val)
    test_origins = sorted(w.t for w in split.test)
    train_end = val_origins[0]

    data = HierData(
        values=ds.values.astype(np.float32),
        S=ds.S.astype(np.float32),
        time_feat=time_features(ds.dates, freq),
        lags=lags,
        level_slices=dict(ds.level_slices),
        h=h,
        train_end=train_end,
        val_origins=val_origins,
        test_origin=test_origins[0],
    )
    max_ctx = max(1, train_end - h - data.max_lag)
    ctx = min(cfg.data.input_size, max_ctx)
    bsz = 8 if ds.n_series > 250 else 16
    fit_cfg = FitConfig(
        context_length=ctx,
        epochs=25,
        checkpoints=(10, 25),
        batch_size=bsz,
        batches_per_epoch=25,
        loss_samples=64,
        val_samples=200,
    )
    model = HierE2E(data.S, len(data.lags), data.time_feat.shape[1], marginal="gaussian")
    res = fit(model, data, fit_cfg, seed=seed, validate=True, verbose=False)
    best_ep = min(res.val_by_epoch, key=res.val_by_epoch.__getitem__)
    model.load_state_dict(res.states[best_ep])

    windows = Windows(data, ctx)
    # [len(test_origins), Na+Nb, h, N] -> [Na+Nb, len(test_origins)*h, N]
    drawn = forecast(model, windows, test_origins, cfg.eval.num_samples)
    samples = np.concatenate([drawn[i] for i in range(len(test_origins))], axis=1)
    y_true = np.concatenate([ds.values[t : t + h] for t in test_origins]).T.astype(
        np.float64
    )

    scrps = scrps_by_level(
        y_true,
        samples,
        ds.level_slices,
        estimator=cfg.eval.estimator,
        quantile_step=cfg.eval.quantile_step,
    )
    train_scale = np.abs(ds.bottom[: split.train_end]).mean(axis=0)
    joint = joint_scores(samples, y_true, ds.n_bottom, train_scale)
    cal = _calibration_summary(samples, y_true, ds.level_slices)
    sib_r = _sibling_correlation(samples, ds.S)
    elapsed = time.perf_counter() - t0
    return {
        "dataset": dataset,
        "variant": "hiere2e",
        "seed": seed,
        "origins": origins or 1,
        "best_epoch": best_ep,
        "scrps": scrps,
        "energy": joint["energy"],
        "variogram": joint["variogram"],
        "sibling_corr": sib_r,
        "calibration": cal,
        "seconds": round(elapsed, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="External SOTA baselines runner")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=[
            "labour",
            "aus_retail",
            "prison",
            "tourism_small",
            "synthetic_ric",
            "traffic",
            "wiki2",
        ],
    )
    parser.add_argument(
        "--family",
        choices=["ets", "ric", "hiere2e", "all"],
        default="all",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--out", default="experiments/ortho_clover/results/baselines.jsonl"
    )
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done: set[tuple[str, str, int]] = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["dataset"], r["variant"], int(r["seed"])))

    if args.family in ("ets", "all"):
        ets_jobs = [
            (ds, DEFAULT_ORIGINS.get(ds))
            for ds in args.datasets
            if (ds, "ets_mint", 0) not in done
        ]
        with ProcessPoolExecutor(
            max_workers=min(args.workers, max(1, len(ets_jobs)))
        ) as pool:
            futs = {
                pool.submit(run_ets_baselines, ds, orig, 1000, 0): ds
                for ds, orig in ets_jobs
            }
            for fut in as_completed(futs):
                for rec in fut.result():
                    with out_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
                    print(
                        f"done {rec['dataset']}/{rec['variant']}: "
                        f"sCRPS={rec['scrps']['Overall']:.5f} ES={rec['energy']:.4f} "
                        f"sib_r={rec['sibling_corr']:.3f} ({rec['seconds']:.1f}s)",
                        flush=True,
                    )

    if args.family in ("ric", "all"):
        ric_jobs = [
            (ds, DEFAULT_ORIGINS.get(ds), seed)
            for ds in args.datasets
            for seed in args.seeds
            if (ds, "ric_tree", seed) not in done
        ]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {
                pool.submit(run_ric_one, ds, seed, orig, 1): (ds, seed)
                for ds, orig, seed in ric_jobs
            }
            for fut in as_completed(futs):
                rec = fut.result()
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                print(
                    f"done {rec['dataset']}/{rec['variant']}/s{rec['seed']}: "
                    f"sCRPS={rec['scrps']['Overall']:.5f} ES={rec['energy']:.4f} "
                    f"sib_r={rec['sibling_corr']:.3f} ({rec['seconds']:.1f}s)",
                    flush=True,
                )

    if args.family in ("hiere2e", "all"):
        h_jobs = [
            (ds, DEFAULT_ORIGINS.get(ds), seed)
            for ds in args.datasets
            for seed in args.seeds
            if (ds, "hiere2e", seed) not in done
        ]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {
                pool.submit(run_hiere2e_one, ds, seed, orig, 1): (ds, seed)
                for ds, orig, seed in h_jobs
            }
            for fut in as_completed(futs):
                rec = fut.result()
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                print(
                    f"done {rec['dataset']}/{rec['variant']}/s{rec['seed']}: "
                    f"sCRPS={rec['scrps']['Overall']:.5f} ES={rec['energy']:.4f} "
                    f"sib_r={rec['sibling_corr']:.3f} ({rec['seconds']:.1f}s)",
                    flush=True,
                )


if __name__ == "__main__":
    main()
