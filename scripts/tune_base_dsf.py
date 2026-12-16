from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

DATASETS = ("wiki2", "traffic", "labour", "tourism_small")
AVAILABLE_DATASETS = (*DATASETS, "tourism_large")
STRATIFIED = ("train.train_stratified=true",)
SNAPSHOTS = (*STRATIFIED, "train.snapshot_count=4", "eval.num_samples=250")
NORMALIZED = (
    "model.normalize_aggregates=true",
    "model.futr_shared_to_encoder=true",
)
SEASONAL = {
    "wiki2": (
        "features.future=[{type: dayofweek_dummies}, "
        "{type: seasonal_naive_anchor, lags: [7, 14, 21, 28]}]",
    ),
    "labour": (
        "features.future=[{type: month_dummies}, "
        "{type: seasonal_naive_anchor, lags: [12, 24]}]",
        "train.max_steps=1000",
    ),
    "traffic": (
        "data.input_size=28",
        "model.dilations=[1, 7, 14]",
        "model.cross_series_hidden=32",
        "train.learning_rate=0.002",
        "features.future=[{type: weekend_indicator}, {type: saturday_proximity}, "
        "{type: dayofweek_dummies}, "
        "{type: seasonal_naive_anchor, lags: [1, 7, 14, 21, 28]}]",
    ),
    "tourism_small": ("model.cross_series_hidden=0",),
}


def candidates(dataset: str) -> dict[str, tuple[str, ...]]:
    """A fixed, small search over existing base CLOVER settings with a DSF head."""
    if dataset == "tourism_large":
        return {
            "baseline": (),
            "snapshots": SNAPSHOTS,
            "uniform": ("train.window_sampler=uniform",),
            "uniform_snapshots": ("train.window_sampler=uniform", *SNAPSHOTS),
            "compact_snapshots": ("model.cross_series_hidden=16", *SNAPSHOTS),
            "no_mixer_snapshots": ("model.cross_series_hidden=0", *SNAPSHOTS),
            "long_history": (
                "data.input_size=36",
                "model.dilations=[1, 2, 3, 6, 12]",
                "features.future=[{type: month_dummies}, "
                "{type: seasonal_naive_anchor, lags: [12, 24, 36]}]",
            ),
            "hybrid": (
                "train.energy_weight=0.05",
                "train.energy_normalize=true",
            ),
        }
    variants = {
        "baseline": (),
        "stratified": STRATIFIED,
        "snapshots": SNAPSHOTS,
        "normalized": (*STRATIFIED, *NORMALIZED),
        "seasonal": (
            *SEASONAL[dataset],
            *(STRATIFIED if dataset == "traffic" else SNAPSHOTS),
        ),
        "hybrid": (
            *STRATIFIED,
            "train.energy_weight=0.05",
            "train.energy_normalize=true",
        ),
    }
    if dataset == "wiki2":
        variants["compact"] = (
            *SEASONAL[dataset],
            *SNAPSHOTS,
            "model.cross_series_hidden=64",
            "train.scaler=mean_floor",
        )
    elif dataset == "labour":
        variants["seasonal_scaler"] = (
            *SEASONAL[dataset],
            *SNAPSHOTS,
            "train.scaler=seasonal_standard",
        )
    elif dataset == "traffic":
        variants["weekday"] = (
            *STRATIFIED,
            "data.input_size=14",
            "model.dilations=[1, 7]",
            "model.cross_series_hidden=0",
            "train.learning_rate=0.002",
            "features.future=[{type: weekend_indicator}, {type: saturday_proximity}, "
            "{type: dayofweek_dummies}, {type: seasonal_naive_anchor, lags: [1]}, "
            "{type: weekday_mean_anchor, windows: [1, 2, 4, 8]}, "
            "{type: weekday_mean_anchor, windows: [4], residual_window: 1}]",
        )
    else:
        variants["compact"] = (*SEASONAL[dataset], *STRATIFIED)
    return variants


def resolve(dataset: str, variant: str, offset: int = 0):
    """Resolve only existing core settings; no experimental Pi/HSVP model is used."""
    from config import load_config

    overrides = ["model.head=normalizing_flow", *candidates(dataset)[variant]]
    return load_config(dataset, overrides=[*overrides, f"data.origin_offset={offset}"])


def selection_split(dataset: str, split, stage: str):
    """Keep the reserved Traffic test block out of historical candidate selection."""
    if stage == "final" or dataset != "traffic":
        return split
    if len(split.val) != 120 or len(split.test) != 1:
        raise ValueError("Traffic tuning requires the unchanged block split")
    return replace(split, val=split.val[:80], test=split.val[80:])


def evaluate(job: dict) -> dict:
    """Train one fit, scoring historical selection data or the frozen final period."""
    import torch

    from pipeline import runner

    torch.set_num_threads(1)
    started = time.monotonic()
    config = resolve(job["dataset"], job["variant"], job["offset"])
    dataset, features, split = runner.prepare(config)
    split = selection_split(job["dataset"], split, job["stage"])
    result_config = asdict(config)
    with patch.object(runner, "prepare", return_value=(dataset, features, split)):
        result = runner.run(config, seed=job["seed"], verbose=False)
    if not np.isfinite(list(result.scrps.values())).all():
        raise ValueError(f"Non-finite scores for {job}")
    return {
        **job,
        "scrps": result.scrps,
        "steps_run": result.history.steps_run,
        "best_step": result.history.best_step,
        "best_val_scrps": result.history.best_val,
        "n_params": result.n_params,
        "elapsed_s": round(time.monotonic() - started, 2),
        "forecast_samples": result.samples.shape[-1],
        "test_indices": [w.t for w in split.test],
        "val_indices": [w.t for w in split.val],
        "train_end": split.train_end,
        "config": result_config,
        "extras": result.extras,
    }


def read_records(path: Path) -> list[dict]:
    """Load completed jobs so interrupted searches can resume."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def job_key(job: dict) -> tuple:
    return tuple(job[k] for k in ("stage", "dataset", "variant", "offset", "seed"))


def run_jobs(jobs: list[dict], out: Path, workers: int) -> list[dict]:
    """Persist each completion immediately, independent of submission order."""
    path = out / "runs.jsonl"
    records = read_records(path)
    done = {job_key(r) for r in records}
    pending = [j for j in jobs if job_key(j) not in done]
    print(f"{len(pending)} jobs pending on {workers} workers", flush=True)
    with (
        path.open("a", encoding="utf-8") as handle,
        ProcessPoolExecutor(max_workers=workers) as pool,
    ):
        futures = {pool.submit(evaluate, j): j for j in pending}
        for future in as_completed(futures):
            record = future.result()
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            records.append(record)
            print(
                f"done {record['stage']} {record['dataset']} "
                f"{record['variant']} offset={record['offset']} "
                f"seed={record['seed']} sCRPS={record['scrps']['Overall']:.6f} "
                f"steps={record['steps_run']} ({record['elapsed_s']}s)",
                flush=True,
            )
    return records


def historical_jobs(stage: str, variants: dict[str, list[str]]) -> list[dict]:
    """Pair candidates on identical origins and seeds, away from final test dates."""
    from config import load_config

    jobs = []
    for dataset, names in variants.items():
        h = load_config(dataset).data.h
        if dataset == "traffic":
            pairs = [(0, 10), (0, 11)] if stage == "screen" else [(0, 12), (0, 13)]
        else:
            seeds = (10, 11) if stage == "screen" else (12, 13)
            pairs = list(zip((2 * h, 3 * h), seeds, strict=True))
        for variant in names:
            for offset, seed in pairs:
                jobs.append(
                    dict(
                        stage=stage,
                        dataset=dataset,
                        variant=variant,
                        offset=offset,
                        seed=seed,
                    )
                )
    return jobs


def rank_variants(records: list[dict], dataset: str, stages: tuple[str, ...]):
    grouped = defaultdict(list)
    for record in records:
        if record["dataset"] == dataset and record["stage"] in stages:
            grouped[record["variant"]].append(record["scrps"]["Overall"])
    return sorted((float(np.mean(v)), k) for k, v in grouped.items())


def initialize(out: Path, datasets: tuple[str, ...] = DATASETS) -> None:
    """Freeze candidates, data hashes and configs before any search runs."""
    import torch

    plan = {
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "python": sys.version,
        "torch": str(torch.__version__),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "selection": "Top two historical screen candidates plus baseline are confirmed "
        "with new seeds; minimum mean across screen and confirmation wins. "
        "Final seeds 0-4 are evaluated once after selection is frozen.",
        "configs": {},
        "data_sha256": {},
    }
    for dataset in datasets:
        plan["configs"][dataset] = {
            name: asdict(resolve(dataset, name)) for name in candidates(dataset)
        }
        config = resolve(dataset, "baseline")
        for path in sorted(Path(config.data.dir).glob("*.csv")):
            plan["data_sha256"][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    path = out / "plan.json"
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(plan)):
            raise ValueError("Saved plan differs; use a fresh output directory")
    else:
        path.write_text(json.dumps(plan, indent=2), encoding="utf-8")


def write_summary(
    records: list[dict],
    selected: dict,
    baseline_path: Path,
    out: Path,
    datasets: tuple[str, ...] = DATASETS,
):
    """Report all five final seeds with matched baseline and per-level deltas."""
    baseline = read_records(baseline_path / "scores.jsonl")
    baseline_manifest = json.loads((baseline_path / "manifest.json").read_text())
    rows = []
    for dataset in datasets:
        base = sorted(
            [r for r in baseline if r["dataset"] == dataset], key=lambda r: r["seed"]
        )
        baseline_config = json.loads(json.dumps(asdict(resolve(dataset, "baseline"))))
        if baseline_manifest["datasets"][dataset]["config"] != baseline_config:
            raise ValueError(f"Cached baseline configuration mismatch: {dataset}")
        chosen = selected[dataset]["variant"]
        fitted = (
            base
            if chosen == "baseline"
            else sorted(
                [r for r in records if r["stage"] == "final" and r["dataset"] == dataset],
                key=lambda r: r["seed"],
            )
        )
        if [r["seed"] for r in fitted] != list(range(5)):
            raise ValueError(f"Missing final seeds for {dataset}")
        for level in base[0]["scrps"]:
            a = np.array([r["scrps"][level] for r in base])
            b = np.array([r["scrps"][level] for r in fitted])
            rows.append(
                dict(
                    dataset=dataset,
                    variant=chosen,
                    level=level,
                    baseline_mean=float(a.mean()),
                    baseline_std=float(a.std()),
                    tuned_mean=float(b.mean()),
                    tuned_std=float(b.std()),
                    reduction_pct=float(100 * (a.mean() - b.mean()) / a.mean()),
                    seeds_won=int((b < a).sum()),
                )
            )
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Base + DSF tuning",
        "",
        "Selection used earlier periods and seeds 10-13; final evaluation used "
        "seeds 0-4 only after settings were frozen. No Pi/HSVP components are used. "
        "All forecasts use 1,000 draws, including pooled snapshot forecasts. "
        "Lower sCRPS is better; standard deviations use ddof=0.",
        "",
        "| Dataset | Selected | Baseline mean | Tuned mean | Reduction | Seeds won |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        if row["level"] == "Overall":
            lines.append(
                f"| {row['dataset']} | {row['variant']} | {row['baseline_mean']:.6f} | "
                f"{row['tuned_mean']:.6f} | {row['reduction_pct']:+.2f}% | "
                f"{row['seeds_won']}/5 |"
            )
    if "traffic" in datasets:
        lines += [
            "",
            "Traffic tuning used the first 80 validation windows for checkpoint "
            "selection and the last 40 for candidate selection. Its final evaluation "
            "scores only the official final one-day window, matching the baseline.",
        ]
    lines += [
        "",
        "Non-Traffic datasets tuned on origin offsets of 2h and 3h, leaving the final "
        "validation and test periods out of the search.",
        "",
        "The historical screening and confirmation are exploratory; the same "
        "two historical forecast periods are reused with different seeds. Final "
        "test scores were already observed in prior baseline work. Results do "
        "not establish statistical significance or gains on unseen datasets.",
        "",
        "`selected.json` stores the frozen choices and their historical scores; "
        "`runs.jsonl` stores every fit with resolved config, evaluated indices and "
        "training metadata. `summary.csv` contains every hierarchy level.",
    ]
    report = "\n".join(lines) + "\n"
    (out / "report.md").write_text(report, encoding="utf-8")
    print(report, flush=True)


def main() -> None:
    """Screen, confirm, freeze choices, then score the selected settings once."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/base_dsf_tuning_20261216")
    parser.add_argument("--baseline", default="results/improved_base_dsf_20261216")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--datasets", nargs="+", choices=AVAILABLE_DATASETS, default=DATASETS
    )
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    os.chdir(PROJECT_ROOT)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    datasets = tuple(args.datasets)
    initialize(out, datasets)
    if args.plan_only:
        print("Validated and saved", out / "plan.json")
        return
    variants = {ds: list(candidates(ds)) for ds in datasets}
    records = run_jobs(historical_jobs("screen", variants), out, args.workers)
    finalists = {}
    for dataset in datasets:
        ranking = rank_variants(records, dataset, ("screen",))
        finalists[dataset] = list(
            dict.fromkeys(["baseline", *[v for _, v in ranking[:2]]])
        )
        print(dataset, "screen ranking", ranking, flush=True)
    records = run_jobs(historical_jobs("confirm", finalists), out, args.workers)
    selected = {}
    for dataset in datasets:
        ranking = rank_variants(
            [r for r in records if r["variant"] in finalists[dataset]],
            dataset,
            ("screen", "confirm"),
        )
        score, variant = ranking[0]
        selected[dataset] = dict(
            variant=variant,
            historical_mean=score,
            ranking=ranking,
            overrides=["model.head=normalizing_flow", *candidates(dataset)[variant]],
        )
        print(dataset, "selected", variant, "historical", score, flush=True)
    selection_path = out / "selected.json"
    if selection_path.exists() and json.loads(selection_path.read_text()) != json.loads(
        json.dumps(selected)
    ):
        raise ValueError("Frozen selection differs from the historical results")
    selection_path.write_text(json.dumps(selected, indent=2), encoding="utf-8")
    jobs = [
        dict(
            stage="final",
            dataset=ds,
            variant=selected[ds]["variant"],
            offset=0,
            seed=seed,
        )
        for ds in datasets
        if selected[ds]["variant"] != "baseline"
        for seed in range(5)
    ]
    records = run_jobs(jobs, out, args.workers)
    write_summary(records, selected, Path(args.baseline), out, datasets)


if __name__ == "__main__":
    main()
