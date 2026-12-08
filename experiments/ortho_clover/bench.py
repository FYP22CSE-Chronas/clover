from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from config import ModelDims, RunConfig, load_config
from data import load
from experiments.ortho_clover.basis import build_hierarchy_basis
from experiments.ortho_clover.losses import OrthoTrainer
from experiments.ortho_clover.network import (
    OrthoCLOVER,
    OrthoConfig,
    OrthoDSFCLOVER,
    denormalize_ortho_dsf,
    sample_ortho_dsf,
)
from experiments.ric_clover.joint_metrics import joint_scores
from experiments.ric_clover.network import pair_classes
from pipeline.batching import WindowBatcher, hist_feature_stats
from pipeline.runner import forecast_windows, prepare
from training.metrics import scrps_by_level
from training.trainer import Trainer, seed_everything

VARIANTS: dict[str, dict] = {
    "base": {"model": "clover", "energy_weight": 0.0},
    "base_dsf": {"model": "clover_dsf", "energy_weight": 0.0},
    "base_matched": {"model": "clover", "energy_weight": 0.0, "widen": True},
    "base_es": {"model": "clover", "energy_weight": 0.25},
    "ortho_hcrps": {"model": "ortho", "energy_weight": 0.0, "subspace_factors": 8},
    "ortho_lam005": {"model": "ortho", "energy_weight": 0.05, "subspace_factors": 8},
    "ortho_lam010": {"model": "ortho", "energy_weight": 0.10, "subspace_factors": 8},
    "ortho": {"model": "ortho", "energy_weight": 0.25, "subspace_factors": 8},
    "ortho_dsf": {
        "model": "ortho_dsf",
        "energy_weight": 0.25,
        "subspace_factors": 8,
        "shared_flow": True,
    },
    "ortho_iso": {
        "model": "ortho",
        "energy_weight": 0.25,
        "subspace_factors": 8,
        "iso_prior_shrink": True,
    },
    "ortho_k0": {"model": "ortho", "energy_weight": 0.25, "subspace_factors": 0},
    "ortho_level": {
        "model": "ortho",
        "energy_weight": 0.25,
        "subspace_factors": 8,
        "mode_source": "level",
    },
}

RIC_CONFIG_ROOT = Path("experiments/ric_clover/configs")
ORTHO_CONFIG_ROOT = Path("experiments/ortho_clover/configs")


def _load_dataset_config(
    dataset: str, origins: int | None, overrides: list[str]
) -> RunConfig:
    if (Path("configs/datasets") / f"{dataset}.yaml").exists():
        cfg = load_config(dataset, overrides=overrides)
    elif (ORTHO_CONFIG_ROOT / "datasets" / f"{dataset}.yaml").exists():
        cfg = load_config(dataset, overrides=overrides, root=str(ORTHO_CONFIG_ROOT))
    elif (RIC_CONFIG_ROOT / "datasets" / f"{dataset}.yaml").exists():
        cfg = load_config(dataset, overrides=overrides, root=str(RIC_CONFIG_ROOT))
    else:
        raise FileNotFoundError(f"no dataset config found for {dataset!r}")

    if origins is not None:
        split = replace(cfg.data.split, strategy="rolling", origins=origins)
        cfg = replace(cfg, data=replace(cfg.data, split=split))
    return cfg


def _calibration_summary(
    samples: np.ndarray, y: np.ndarray, levels: dict[str, tuple[int, int]]
) -> dict[str, dict[str, float]]:
    mean = samples.mean(-1)
    sd = samples.std(-1)
    lo = np.quantile(samples, 0.1, axis=-1)
    hi = np.quantile(samples, 0.9, axis=-1)
    out: dict[str, dict[str, float]] = {}
    for name, (a, b) in levels.items():
        err = mean[a:b] - y[a:b]
        rmse = float(np.sqrt((err**2).mean()))
        spread = float(np.sqrt((sd[a:b] ** 2).mean()))
        out[name] = {
            "spread_rmse": spread / max(rmse, 1e-12),
            "cov80": float(((y[a:b] >= lo[a:b]) & (y[a:b] <= hi[a:b])).mean()),
        }
    return out


def _sibling_correlation(samples: np.ndarray, S: np.ndarray) -> float:
    """Mean predicted correlation across closest-LCA (sibling) bottom pairs."""
    nb = S.shape[1]
    bottom = samples[-nb:]  # [Nb, T, N]
    cls = pair_classes(torch.as_tensor(S, dtype=torch.float32)).numpy()
    sib_class = int(cls.max())
    if sib_class < 0:
        return float("nan")
    mask = np.triu(cls == sib_class, k=1)
    if not np.any(mask):
        return float("nan")

    corrs = []
    for t in range(bottom.shape[1]):
        x = bottom[:, t, :]  # [Nb, N]
        xc = x - x.mean(axis=-1, keepdims=True)
        sd = np.sqrt((xc**2).mean(axis=-1, keepdims=True))
        valid = sd[:, 0] > 1e-10
        if valid.sum() < 2:
            continue
        r = (xc @ xc.T) / (x.shape[1] * np.maximum(sd @ sd.T, 1e-20))
        pair_mask = mask & np.outer(valid, valid)
        if np.any(pair_mask):
            corrs.append(float(r[pair_mask].mean()))
    return float(np.mean(corrs)) if corrs else float("nan")


def run_one(
    dataset: str,
    variant: str,
    seed: int,
    origins: int | None = None,
    overrides: list[str] | None = None,
    threads: int = 1,
) -> dict:
    """Train and evaluate a single (dataset, variant, seed) cell deterministically."""
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    seed_everything(seed)

    t0 = time.perf_counter()
    cfg = _load_dataset_config(dataset, origins=origins, overrides=overrides or [])
    ds, features, split = prepare(cfg)
    dims = ModelDims(
        h=cfg.data.h,
        input_size=cfg.data.input_size,
        n_stat_features=features.n_static,
        n_futr_features=features.n_future,
        n_hist_features=features.n_hist,
    )
    train_bottom = ds.bottom[: split.train_end].astype(np.float64)
    # Training-split bottom scales (zero val/test leakage) keep Q in O(1) coordinates.
    col_scales = np.maximum(np.abs(train_bottom).mean(axis=0), 1e-6)
    basis = build_hierarchy_basis(
        ds.S, level_slices=ds.level_slices, col_scales=col_scales
    )
    q_t, _ = basis.to_torch(dtype=torch.float32)
    col_scales_t = torch.as_tensor(col_scales, dtype=torch.float32)

    train_std_u = (train_bottom / col_scales[None, :]) @ basis.Q
    train_du = np.diff(train_std_u, axis=0)
    train_mode_var = np.maximum(train_du.var(axis=0), 1e-8)
    spec = VARIANTS[variant]
    if spec.get("iso_prior_shrink", False):
        # Dimension-aware isotropic shrinkage when training length T_tr <= Nb
        # (prevents rank-deficient trailing contrast modes from collapsing).
        t_tr = float(max(train_du.shape[0], 1))
        nb_f = float(ds.n_bottom)
        alpha_iso = nb_f / (nb_f + t_tr)
        train_mode_var = (1.0 - alpha_iso) * train_mode_var + alpha_iso * float(
            train_mode_var.mean()
        )
    train_mode_std = np.sqrt(train_mode_var)

    if spec["model"] in ("clover", "clover_dsf"):
        from model.network import CLOVER

        mcfg = cfg.model
        if spec["model"] == "clover_dsf":
            mcfg = replace(mcfg, head="normalizing_flow")
        if spec.get("widen", False):
            # Widen encoder/decoder to match or exceed OrthoCLOVER's param count.
            mcfg = replace(
                mcfg,
                temp_conv_channels=mcfg.temp_conv_channels + 8,
                horizon_agnostic_dim=mcfg.horizon_agnostic_dim + 16,
            )
        model = CLOVER(mcfg, dims, ds.S, coint_beta=features.coint_beta)
    elif spec["model"] == "ortho_dsf":
        ortho_cfg = OrthoConfig(
            subspace_factors=spec.get("subspace_factors", 8),
            energy_weight=spec.get("energy_weight", 0.25),
            mode_source=spec.get("mode_source", "diff"),
            iso_prior_shrink=bool(spec.get("iso_prior_shrink", False)),
        )
        model = OrthoDSFCLOVER(
            cfg.model,
            dims,
            ds.S,
            basis=basis,
            ortho=ortho_cfg,
            col_scales=col_scales,
            train_mode_std=train_mode_std,
            coint_beta=features.coint_beta,
            shared_flow=bool(spec.get("shared_flow", True)),
        )
    else:
        ortho_cfg = OrthoConfig(
            subspace_factors=spec.get("subspace_factors", 8),
            energy_weight=spec.get("energy_weight", 0.25),
            mode_source=spec.get("mode_source", "diff"),
            iso_prior_shrink=bool(spec.get("iso_prior_shrink", False)),
        )
        model = OrthoCLOVER(
            cfg.model,
            dims,
            ds.S,
            basis=basis,
            ortho=ortho_cfg,
            col_scales=col_scales,
            train_mode_std=train_mode_std,
            coint_beta=features.coint_beta,
        )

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

    ew = float(spec.get("energy_weight", 0.0))
    if ew > 0.0 or isinstance(model, OrthoDSFCLOVER):
        trainer: Trainer = OrthoTrainer(
            model,
            cfg.train,
            Q=q_t,
            col_scales=col_scales_t,
            energy_weight=ew,
            device="cpu",
            verbose=False,
        )
    else:
        trainer = Trainer(model, cfg.train, device="cpu", verbose=False)

    history = trainer.fit(train_b, val_b)
    if isinstance(model, OrthoDSFCLOVER):
        model.eval()
        gen = torch.Generator(device="cpu").manual_seed(0)
        chunks = []
        with torch.no_grad():
            for idx in range(test_b.n_windows):
                bt = test_b.batch([idx])
                raw = denormalize_ortho_dsf(model(bt.windows), bt.scale)
                _, hier = sample_ortho_dsf(raw, model.S, cfg.eval.num_samples, gen)
                chunks.append(hier[0].permute(1, 0, 2).cpu().numpy())
        samples = np.concatenate(chunks, axis=1)
    else:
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
        "variant": variant,
        "seed": seed,
        "origins": origins or 1,
        "n_params": sum(p.numel() for p in model.parameters()),
        "steps_run": history.steps_run,
        "best_step": history.best_step,
        "best_val": float(history.best_val),
        "scrps": scrps,
        "energy": joint["energy"],
        "variogram": joint["variogram"],
        "sibling_corr": sib_r,
        "calibration": cal,
        "seconds": round(elapsed, 2),
    }


def _print_summary(rows: list[dict]) -> None:
    datasets = sorted({r["dataset"] for r in rows})
    variants = [v for v in VARIANTS if any(r["variant"] == v for r in rows)]
    header = (
        f"{'Dataset':<14} {'Variant':<12} {'N':>2} {'Overall':>9} {'TopLvl':>9} "
        f"{'Bottom':>9} {'Energy':>8} {'Vario':>9} {'SibCorr':>8} "
        f"{'TopCov80':>8} {'BotCov80':>8}"
    )
    print("\n" + header)
    print("-" * len(header))
    for ds in datasets:
        for var in variants:
            sub = [r for r in rows if r["dataset"] == ds and r["variant"] == var]
            if not sub:
                continue
            lvls = [k for k in sub[0]["scrps"] if k != "Overall"]
            top_lvl, bot_lvl = lvls[0], lvls[-1]
            ov = np.mean([r["scrps"]["Overall"] for r in sub])
            top = np.mean([r["scrps"][top_lvl] for r in sub])
            bot = np.mean([r["scrps"][bot_lvl] for r in sub])
            en = np.mean([r["energy"] for r in sub])
            va = np.mean([r["variogram"] for r in sub])
            sc = np.nanmean([r["sibling_corr"] for r in sub])
            tc = np.mean([r["calibration"][top_lvl]["cov80"] for r in sub])
            bc = np.mean([r["calibration"][bot_lvl]["cov80"] for r in sub])
            print(
                f"{ds:<14} {var:<12} {len(sub):>2d} {ov:>9.5f} {top:>9.5f} "
                f"{bot:>9.5f} {en:>8.4f} {va:>9.2f} {sc:>8.3f} "
                f"{tc:>8.3f} {bc:>8.3f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="OrthoCLOVER benchmark runner")
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--variants", nargs="+", default=["base", "ortho_hcrps", "ortho"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--origins", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--out", default="experiments/ortho_clover/results/gonogo.jsonl")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    done_keys: set[tuple[str, str, int]] = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            rows.append(rec)
            done_keys.add((rec["dataset"], rec["variant"], int(rec["seed"])))

    jobs = [
        (ds, var, seed)
        for ds in args.datasets
        for var in args.variants
        for seed in args.seeds
        if (ds, var, seed) not in done_keys
    ]
    # Validate dataset configs up front so a typo fails before spawning workers.
    for ds in args.datasets:
        cfg = _load_dataset_config(ds, origins=args.origins, overrides=args.overrides)
        load(cfg.name, cfg.data)

    if args.workers <= 1:
        for ds, var, seed in jobs:
            rec = run_one(ds, var, seed, origins=args.origins, overrides=args.overrides)
            rows.append(rec)
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"done {ds}/{var}/s{seed}: sCRPS={rec['scrps']['Overall']:.5f} "
                f"ES={rec['energy']:.4f} sib_r={rec['sibling_corr']:.3f} "
                f"({rec['seconds']:.1f}s)",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {
                pool.submit(run_one, ds, var, seed, args.origins, args.overrides, 1): (
                    ds,
                    var,
                    seed,
                )
                for ds, var, seed in jobs
            }
            for fut in as_completed(futs):
                rec = fut.result()
                rows.append(rec)
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                print(
                    f"done {rec['dataset']}/{rec['variant']}/s{rec['seed']}: "
                    f"sCRPS={rec['scrps']['Overall']:.5f} ES={rec['energy']:.4f} "
                    f"sib_r={rec['sibling_corr']:.3f} ({rec['seconds']:.1f}s)",
                    flush=True,
                )

    _print_summary(rows)


if __name__ == "__main__":
    main()
