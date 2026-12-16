from __future__ import annotations

import argparse
import csv
import ctypes
import hashlib
import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATASETS = (
    "wiki2",
    "traffic",
    "labour",
    "tourism_small",
    "tourism_large",
    "prison",
    "police",
)
ROLES = ("before", "after")
MEMORY_MB = {
    "police": 850,
    "tourism_large": 600,
    "wiki2": 450,
    "traffic": 450,
    "prison": 350,
    "labour": 350,
    "tourism_small": 350,
}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_lines(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def canonical(value):
    return json.loads(json.dumps(value))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def key(dataset: str, role: str, seed: int) -> str:
    return f"{dataset}_{role}_seed{seed:02d}"


def final_records(records: list[dict], dataset: str) -> list[dict]:
    """Exclude historical selection fits, even when seed identifiers overlap."""
    return [
        r
        for r in records
        if r.get("stage") == "final"
        and r.get("offset", 0) == 0
        and r["dataset"] == dataset
    ]


def build_study(seed_count: int) -> tuple[dict, list[dict]]:
    """Freeze the measured configurations and import only verified final seeds 0-4."""
    from config import load_config

    first = ROOT / "results/improved_base_dsf_20261216"
    tuned = ROOT / "results/base_dsf_tuning_20261216"
    large = ROOT / "results/tourism_large_base_dsf_20261216"
    pp = ROOT / "results/prison_police_base_dsf_20261216"
    baseline_manifest = read_json(first / "manifest.json")
    pp_manifest = read_json(pp / "manifest.json")
    large_manifest = read_json(large / "baseline/manifest.json")
    selected = {
        **read_json(tuned / "selected.json"),
        **read_json(large / "selected.json"),
    }
    initial = read_lines(first / "scores.jsonl")
    tuned_rows = read_lines(tuned / "runs.jsonl") + read_lines(large / "runs.jsonl")
    pp_rows = sum(
        (
            read_lines(pp / filename)
            for filename in (
                "prison_scores.jsonl",
                "police_gaussian_scores.jsonl",
                "police_dsf_scores.jsonl",
            )
        ),
        [],
    )
    traffic_rows = {
        "before": read_lines(ROOT / "results/repro/traffic_performance_base.jsonl"),
        "after": read_lines(tuned / "traffic_rolling_scores.jsonl"),
    }
    models, imported, data_hashes = {}, [], {}
    for dataset in DATASETS:
        if dataset in ("prison", "police"):
            spec = pp_manifest["datasets"][dataset]
            rows = {
                "before": [
                    r
                    for r in pp_rows
                    if r["dataset"] == dataset and r["head"] == "factor_model"
                ],
                "after": [
                    r
                    for r in pp_rows
                    if r["dataset"] == dataset and r["head"] == "normalizing_flow"
                ],
            }
            overrides = {
                "before": ["model.head=factor_model"],
                "after": ["model.head=normalizing_flow"],
            }
            configs = {
                role: spec["models"][head]["config"]
                for role, head in zip(
                    ROLES, ("factor_model", "normalizing_flow"), strict=True
                )
            }
        else:
            manifest = large_manifest if dataset == "tourism_large" else baseline_manifest
            spec = manifest["datasets"][dataset]
            rows = {
                "before": read_lines(large / "baseline/scores.jsonl")
                if dataset == "tourism_large"
                else [r for r in initial if r["dataset"] == dataset],
                "after": final_records(tuned_rows, dataset),
            }
            overrides = {
                "before": ["model.head=normalizing_flow"],
                "after": selected[dataset]["overrides"],
            }
            configs = {"before": spec["config"], "after": rows["after"][0]["config"]}
        models[dataset] = {}
        data_hashes.update(spec["data_sha256"])
        for role in ROLES:
            cfg = load_config(dataset, overrides=overrides[role])
            if canonical(asdict(cfg)) != configs[role]:
                raise ValueError(f"Frozen configuration mismatch: {dataset}/{role}")
            by_seed = {r["seed"]: r for r in rows[role]}
            if len(rows[role]) != 5 or set(by_seed) != set(range(5)):
                raise ValueError(
                    f"Expected five unique cached final fits: {dataset}/{role}"
                )
            models[dataset][role] = {
                "overrides": overrides[role],
                "config": configs[role],
                "threads": 2 if dataset == "police" else 1,
                "n_params": by_seed[0]["n_params"],
                "label": ("gaussian_base" if role == "before" else "base_dsf")
                if dataset in ("prison", "police")
                else ("base_dsf" if role == "before" else "tuned_base_dsf"),
            }
            for seed in range(5):
                r = by_seed[seed]
                entry = dict(
                    dataset=dataset,
                    role=role,
                    seed=seed,
                    scrps=r["scrps"],
                    n_params=r["n_params"],
                    steps_run=r["steps_run"],
                    source="cached_five_seed_study",
                )
                if dataset == "traffic":
                    match = [v for v in traffic_rows[role] if v["seed"] == seed]
                    if len(match) != 1 or match[0]["draws"] != 1000:
                        raise ValueError("Traffic rolling cache is incomplete")
                    if any(
                        abs(value - match[0]["scrps"][level]) > 1e-12
                        for level, value in entry["scrps"].items()
                    ):
                        raise ValueError(
                            "Traffic cache does not match the official forecast"
                        )
                    entry["rolling_27_scrps"] = match[0]["rolling_27_scrps"]
                imported.append(entry)
    for path, sha in data_hashes.items():
        if digest(Path(path)) != sha:
            raise ValueError(f"Changed dataset: {path}")
    paths = [ROOT / filename for filename in ("config.py", "contracts.py", "registry.py")]
    for folder in ("model", "training", "pipeline", "data"):
        paths.extend(sorted((ROOT / folder).glob("**/*.py")))
    plan = {
        "seeds": list(range(seed_count)),
        "models": models,
        "data_sha256": data_hashes,
        "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in paths},
        "runner_sha256": digest(Path(__file__)),
        "selection": "Reuse final seeds 0-4 and add missing final seeds; "
        "settings stay fixed and no historical fits are reused.",
        "cached_fits_sha256": hashlib.sha256(
            json.dumps(imported, sort_keys=True).encode()
        ).hexdigest(),
    }
    return plan, imported


def bounded_transform(original, component_limit: int = 16_000_000):
    """Block only independent inference samples, preserving RNG and training."""

    def transform(x, w, a, b):
        import torch

        if torch.is_grad_enabled() or x.numel() * w.shape[-1] <= component_limit:
            return original(x, w, a, b)
        return torch.cat(
            [
                original(x[..., start : start + 128], w, a, b)
                for start in range(0, x.shape[-1], 128)
            ],
            dim=-1,
        )

    return transform


def verify_sampling() -> None:
    import torch

    from model import distribution

    for horizon, bottom, threads in ((12, 304, 1), (30, 500, 2)):
        torch.set_num_threads(threads)
        torch.manual_seed(97)
        x = torch.randn(1, horizon, bottom, 1000)
        w = torch.softmax(torch.randn(1, horizon, bottom, 8), -1)
        a = torch.rand(1, horizon, bottom, 8) + 0.1
        b = torch.randn(1, horizon, bottom, 8) * 0.5
        with torch.no_grad():
            expected = distribution._dsf_transform(x, w, a, b)
            actual = bounded_transform(distribution._dsf_transform)(x, w, a, b)
            if not torch.equal(expected, actual):
                raise ValueError("Blocked inference changed transform values")
        del x, expected, actual, w, a, b
        print(
            f"Bitwise inference equivalence passed: h={horizon}, "
            f"bottom={bottom}, threads={threads}",
            flush=True,
        )


def evaluate(plan: dict, dataset: str, role: str, seed: int) -> dict:
    import numpy as np
    import torch

    from config import load_config
    from data.windows import rolling_windows
    from model import distribution
    from pipeline import runner
    from training.metrics import scrps_by_level

    spec = plan["models"][dataset][role]
    torch.set_num_threads(spec["threads"])
    if digest(Path(__file__)) != plan["runner_sha256"]:
        raise ValueError("Runner changed after the plan was frozen")
    for path, sha in plan["source_sha256"].items():
        if digest(ROOT / path) != sha:
            raise ValueError(f"Changed model source: {path}")
    cfg = load_config(dataset, overrides=spec["overrides"])
    if canonical(asdict(cfg)) != spec["config"]:
        raise ValueError("Configuration changed after the plan was frozen")
    started = time.monotonic()
    blocked = bounded_transform(distribution._dsf_transform)
    with patch.object(distribution, "_dsf_transform", blocked):
        if dataset == "traffic":
            ds, features, split = runner.prepare(cfg)
            earlier = [
                w
                for w in rolling_windows(ds.bottom, cfg.data.input_size, 1)
                if split.val[-1].t < w.t < split.test[0].t
            ]
            if len(earlier) != 26:
                raise ValueError("Expected 27 Traffic test origins")
            split = replace(split, test=split.test + earlier)
            with patch.object(runner, "prepare", return_value=(ds, features, split)):
                result = runner.run(cfg, seed=seed, verbose=True)
            official = scrps_by_level(
                result.y_true[:, :1],
                result.samples[:, :1],
                ds.level_slices,
                estimator=cfg.eval.estimator,
                quantile_step=cfg.eval.quantile_step,
            )
            extra = {"rolling_27_scrps": result.scrps}
        else:
            result = runner.run(cfg, seed=seed, verbose=True)
            official, extra = result.scrps, {}
    if result.n_params != spec["n_params"] or result.samples.shape[-1] != 1000:
        raise ValueError("Parameter count or forecast budget changed")
    if not np.isfinite(list(official.values())).all():
        raise ValueError("Non-finite test scores")
    return dict(
        dataset=dataset,
        role=role,
        seed=seed,
        scrps=official,
        **extra,
        n_params=result.n_params,
        steps_run=result.history.steps_run,
        best_step=result.history.best_step,
        best_val_scrps=result.history.best_val,
        forecast_samples=result.samples.shape[-1],
        threads=spec["threads"],
        elapsed_s=round(time.monotonic() - started, 2),
        source="new_final_fit",
    )


def jobs_for(plan: dict, completed: set[tuple]) -> list[tuple[str, str, int]]:
    """Add missing final seeds; cached historical selection fits are never counted."""
    order = (
        "police",
        "tourism_large",
        "traffic",
        "wiki2",
        "labour",
        "tourism_small",
        "prison",
    )
    return [
        (ds, role, seed)
        for seed in plan["seeds"]
        for ds in order
        for role in ROLES
        if (ds, role, seed) not in completed
    ]


def fits_resources(
    job: tuple, active: list[tuple], memory_mb: int, cpu_threads: int
) -> bool:
    def cores(value):
        return 2 if value[0] == "police" else 1

    return (
        sum(MEMORY_MB[v[0]] for v in [*active, job]) <= memory_mb
        and sum(cores(v) for v in [*active, job]) <= cpu_threads
    )


def free_memory_mb() -> int:
    if os.name != "nt":
        return 1_000_000

    class MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("length", ctypes.c_ulong),
            ("load", ctypes.c_ulong),
            *[
                (name, ctypes.c_ulonglong)
                for name in (
                    "total",
                    "available",
                    "page_total",
                    "page_available",
                    "virtual_total",
                    "virtual_available",
                    "extended",
                )
            ],
        ]

    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("Cannot read available memory")
    return int(status.available // (1024 * 1024))


@contextmanager
def study_lock(out: Path):
    with (out / "study.lock").open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)


def load_completed(out: Path, plan: dict) -> dict[tuple, dict]:
    records = {}
    for path in sorted((out / "records").glob("*.json")):
        r = read_json(path)
        identity = (r["dataset"], r["role"], r["seed"])
        if identity in records or r["seed"] not in plan["seeds"]:
            raise ValueError("Duplicate or unexpected completed seed")
        spec = plan["models"][r["dataset"]][r["role"]]
        if r["n_params"] != spec["n_params"]:
            raise ValueError("Cached parameter count changed")
        records[identity] = r
    return records


def write_summary(out: Path, plan: dict, records: dict) -> None:
    import numpy as np

    rows, paired = [], []
    for ds in DATASETS:
        for evaluation in (
            ("official", "rolling_27") if ds == "traffic" else ("official",)
        ):
            field = "scrps" if evaluation == "official" else "rolling_27_scrps"
            groups = {
                role: [records[(ds, role, seed)] for seed in plan["seeds"]]
                for role in ROLES
            }
            for level in groups["before"][0][field]:
                a = np.array([r[field][level] for r in groups["before"]])
                b = np.array([r[field][level] for r in groups["after"]])
                if not np.isfinite(a).all() or not np.isfinite(b).all():
                    raise ValueError("Non-finite result in summary")
                rows.append(
                    dict(
                        dataset=ds,
                        evaluation=evaluation,
                        level=level,
                        seeds=len(a),
                        before_mean=float(a.mean()),
                        before_std=float(a.std()),
                        after_mean=float(b.mean()),
                        after_std=float(b.std()),
                        reduction_pct=float(100 * (a.mean() - b.mean()) / a.mean()),
                        seeds_won=int((b < a).sum()),
                    )
                )
                paired.extend(
                    dict(
                        dataset=ds,
                        evaluation=evaluation,
                        level=level,
                        seed=seed,
                        before=float(a[i]),
                        after=float(b[i]),
                    )
                    for i, seed in enumerate(plan["seeds"])
                )
    for filename, data in (("summary.csv", rows), ("per_seed.csv", paired)):
        with (out / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    write_json(out / "summary.json", rows)
    lines = [
        f"# {len(plan['seeds'])}-seed DSF comparisons",
        "",
        f"Seeds 0-{plan['seeds'][-1]}; means and population standard deviations. "
        "Lower sCRPS is better. Settings are fixed; final seeds 0-4 were reused "
        "and missing final seeds were added without retuning.",
        "",
        "| Dataset / evaluation | Comparison | Before | After | Reduction | Seeds won |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        if row["level"] == "Overall":
            label = row["dataset"] + (
                " / 27 origins" if row["evaluation"] == "rolling_27" else ""
            )
            comparison = (
                "Gaussian to DSF"
                if row["dataset"] in ("prison", "police")
                else "DSF to tuned DSF"
            )
            lines.append(
                f"| {label} | {comparison} | "
                f"{row['before_mean']:.6f} +/- {row['before_std']:.6f} | "
                f"{row['after_mean']:.6f} +/- {row['after_std']:.6f} | "
                f"{row['reduction_pct']:+.2f}% | "
                f"{row['seeds_won']}/{len(plan['seeds'])} |"
            )
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (out / "runs.jsonl").open("w", encoding="utf-8") as handle:
        for r in records.values():
            handle.write(json.dumps(r) + "\n")
    print("\n".join(lines), flush=True)


def orchestrate(args) -> None:
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    for name in ("records", "logs"):
        (out / name).mkdir(exist_ok=True)
    with study_lock(out):
        plan, cached = build_study(args.seeds)
        plan_path = out / "plan.json"
        if plan_path.exists() and read_json(plan_path) != plan:
            raise ValueError(
                "Plan/source changed; use the archived runner or a fresh study directory"
            )
        write_json(plan_path, plan)
        for r in cached:
            path = out / "records" / (key(r["dataset"], r["role"], r["seed"]) + ".json")
            if not path.exists():
                write_json(path, r)
        completed = load_completed(out, plan)
        pending = jobs_for(plan, set(completed))
        print(
            f"{len(completed)} cached/completed fits; {len(pending)} new fits pending",
            flush=True,
        )
        if args.prepare_only:
            return
        active, failures = [], []
        try:
            while pending or active:
                for item in active[:]:
                    code = item["process"].poll()
                    if code is None:
                        continue
                    item["log_handle"].close()
                    active.remove(item)
                    job = item["job"]
                    path = out / "records" / (key(*job) + ".json")
                    if code != 0 or not path.exists():
                        failures.append(dict(job=job, exit_code=code, log=item["log"]))
                        print(f"FAILED {job}: {item['log']}", flush=True)
                    else:
                        record = read_json(path)
                        completed[job] = record
                        print(
                            f"DONE {job} sCRPS={record['scrps']['Overall']:.6f} "
                            f"({len(completed)}/{len(DATASETS) * 2 * args.seeds})",
                            flush=True,
                        )
                for job in pending[:]:
                    if len(active) >= args.workers:
                        break
                    if not fits_resources(
                        job,
                        [v["job"] for v in active],
                        args.memory_budget_mb,
                        args.cpu_threads,
                    ):
                        continue
                    if free_memory_mb() < MEMORY_MB[job[0]] + 350:
                        continue
                    log = out / "logs" / (key(*job) + ".log")
                    handle = log.open("w", encoding="utf-8")
                    cmd = [
                        sys.executable,
                        "-u",
                        str(Path(__file__).resolve()),
                        "--out",
                        str(out),
                        "--worker",
                        job[0],
                        job[1],
                        str(job[2]),
                    ]
                    process = subprocess.Popen(
                        cmd,
                        cwd=ROOT,
                        stdout=handle,
                        stderr=subprocess.STDOUT,
                        creationflags=subprocess.CREATE_NO_WINDOW
                        if os.name == "nt"
                        else 0,
                    )
                    active.append(
                        dict(job=job, process=process, log=str(log), log_handle=handle)
                    )
                    pending.remove(job)
                    print(f"START {job} PID={process.pid}", flush=True)
                write_json(
                    out / "progress.json",
                    dict(
                        completed=len(completed),
                        total=len(DATASETS) * 2 * args.seeds,
                        cached=70,
                        computed=len(completed) - 70,
                        pending=len(pending),
                        failures=failures,
                        active=[
                            dict(job=v["job"], pid=v["process"].pid, log=v["log"])
                            for v in active
                        ],
                        by_dataset={
                            ds: sum(k[0] == ds for k in completed) for ds in DATASETS
                        },
                    ),
                )
                if (
                    not active
                    and pending
                    and free_memory_mb() < min(MEMORY_MB[job[0]] for job in pending) + 350
                ):
                    print("Waiting for sufficient available memory", flush=True)
                time.sleep(2)
        finally:
            for item in active:
                item["process"].terminate()
                item["process"].wait()
                item["log_handle"].close()
        if failures:
            raise RuntimeError(
                f"{len(failures)} jobs failed; see progress.json "
                "and rerun to retry missing fits"
            )
        write_summary(out, plan, completed)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/dsf_12seeds_20261216")
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cpu-threads", type=int, default=6)
    parser.add_argument("--memory-budget-mb", type=int, default=2300)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--verify-sampling", action="store_true")
    parser.add_argument("--worker", nargs=3, metavar=("DATASET", "ROLE", "SEED"))
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.verify_sampling:
        verify_sampling()
    elif args.worker:
        ds, role, seed = args.worker
        seed = int(seed)
        out = Path(args.out)
        plan = read_json(out / "plan.json")
        if ds not in DATASETS or role not in ROLES or seed not in plan["seeds"]:
            raise ValueError("Unexpected worker job")
        write_json(
            out / "records" / (key(ds, role, seed) + ".json"),
            evaluate(plan, ds, role, seed),
        )
    else:
        if (
            args.seeds < 5
            or args.workers < 1
            or args.cpu_threads < 2
            or args.memory_budget_mb < max(MEMORY_MB.values())
        ):
            parser.error(
                "Need >=5 seeds, >=1 worker, >=2 CPU threads, and >=850 MB budget"
            )
        orchestrate(args)


if __name__ == "__main__":
    main()
