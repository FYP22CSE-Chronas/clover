"""Frozen, resumable improved Gaussian base versus Copula-Spline comparison."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.extend_dsf_seeds import (  # noqa: E402
    DATASETS,
    MEMORY_MB,
    ROLES,
    canonical,
    digest,
    fits_resources,
    free_memory_mb,
    jobs_for,
    key,
    load_completed,
    read_json,
    study_lock,
    write_json,
)


def environment_overrides():
    return {k: v for k, v in os.environ.items() if k.startswith("CLOVER_")}


def verify_gaussian_compatibility(previous):
    """Only copula sampling and its dispatch changed since the cached Gaussian fits."""
    changed = [
        p for p, sha in previous["source_sha256"].items() if digest(ROOT / p) != sha
    ]
    if {Path(p).as_posix() for p in changed} != {"model/distribution.py"}:
        raise ValueError(f"Unexpected source changes since Gaussian fits: {changed}")
    original = subprocess.check_output(
        ["git", "show", "HEAD:model/distribution.py"], cwd=ROOT
    ).decode("utf-8")
    expected = previous["source_sha256"][changed[0]]
    if expected not in {
        hashlib.sha256(original.encode()).hexdigest(),
        hashlib.sha256(original.replace("\n", "\r\n").encode()).hexdigest(),
    }:
        raise ValueError("Cannot establish original Gaussian sampler provenance")

    def unchanged_tree(source):
        tree = ast.parse(source)
        tree.body = [
            node
            for node in tree.body
            if not isinstance(node, ast.FunctionDef)
            or node.name not in ("sample_copula_spline_factor_model", "sample_coherent")
        ]
        return ast.dump(tree)

    if unchanged_tree(original) != unchanged_tree((ROOT / changed[0]).read_text()):
        raise ValueError("A distribution function outside the copula integration changed")


def prepare_plan(out, seeds):
    import torch

    from config import load_config
    from pipeline.runner import build_model, prepare

    torch.set_num_threads(1)
    previous_dir = ROOT / "results/dsf_12seeds_20261216"
    previous = read_json(previous_dir / "plan.json")
    verify_gaussian_compatibility(previous)
    models, cached = {}, []
    for ds in DATASETS:
        models[ds] = {}
        configs = []
        for role, head in zip(ROLES, ("factor_model", "copula_spline"), strict=True):
            overrides = [f"model.head={head}"]
            cfg = load_config(ds, overrides=overrides)
            resolved = canonical(asdict(cfg))
            prior_cfg = canonical(previous["models"][ds]["before"]["config"])
            prior_cfg["model"]["head"] = head
            if resolved != prior_cfg:
                raise ValueError(f"Improved base settings changed for {ds}/{head}")
            data, features, _ = prepare(cfg)
            model = build_model(cfg, data, features)
            models[ds][role] = dict(
                overrides=overrides,
                config=resolved,
                n_params=sum(p.numel() for p in model.parameters()),
                threads=2 if ds == "police" else 1,
                label="improved_gaussian_base"
                if role == "before"
                else "base_copula_spline",
            )
            configs.append(resolved)
            del model, data, features
        comparison = canonical(configs[1])
        comparison["model"]["head"] = "factor_model"
        if configs[0] != comparison:
            raise ValueError("Only the head may differ between comparison arms")
        if ds in ("prison", "police"):
            for seed in range(seeds):
                path = previous_dir / "records" / (key(ds, "before", seed) + ".json")
                r = read_json(path)
                if r["n_params"] != models[ds]["before"]["n_params"]:
                    raise ValueError("Cached Gaussian model size differs")
                cached.append(
                    dict(
                        **{k: v for k, v in r.items() if k != "source"},
                        source="cached_gaussian_12seed_study",
                        source_record=str(path.relative_to(ROOT)),
                        source_sha256=digest(path),
                    )
                )
    sources = {p: digest(ROOT / p) for p in previous["source_sha256"]}
    for p in [ROOT / "configs/default.yaml", ROOT / "scripts/extend_dsf_seeds.py"]:
        sources[str(p.relative_to(ROOT))] = digest(p)
    for ds in DATASETS:
        p = ROOT / "configs/datasets" / (ds + ".yaml")
        sources[str(p.relative_to(ROOT))] = digest(p)
    plan = dict(
        seeds=list(range(seeds)),
        models=models,
        source_sha256=sources,
        data_sha256=previous["data_sha256"],
        runner_sha256=digest(Path(__file__)),
        environment_overrides=environment_overrides(),
        cached_records=cached,
        previous_plan_sha256=digest(previous_dir / "plan.json"),
        protocol="Head-only Gaussian versus copula_spline; fixed improved presets, "
        "matched seeds and 1000 stratified evaluation draws; no tuning.",
        cache_compatibility="Gaussian paths unchanged; only copula sampler and its "
        "dispatch changed. Configuration, data, threads and parameter counts match.",
    )
    verify_plan(plan)
    write_json(out / "plan.json", plan)
    for r in cached:
        write_json(
            out / "records" / (key(r["dataset"], r["role"], r["seed"]) + ".json"), r
        )
    (out / "compare_base_copula_spline_used.py").write_bytes(Path(__file__).read_bytes())
    (out / "model_distribution_used.py").write_bytes(
        (ROOT / "model/distribution.py").read_bytes()
    )
    print(
        f"Prepared {len(DATASETS) * 2 * seeds} fits; {len(cached)} Gaussian fits reused."
    )


def verify_plan(plan):
    if digest(Path(__file__)) != plan["runner_sha256"]:
        raise ValueError("Comparison runner changed after plan preparation")
    if environment_overrides() != plan["environment_overrides"]:
        raise ValueError("CLOVER environment overrides changed")
    for models in plan["models"].values():
        for role, head in zip(ROLES, ("factor_model", "copula_spline"), strict=True):
            if models[role]["config"]["model"]["head"] != head:
                raise ValueError("Comparison arm has the wrong saved head")
        comparison = canonical(models["after"]["config"])
        comparison["model"]["head"] = "factor_model"
        if models["before"]["config"] != comparison:
            raise ValueError("Comparison configurations differ beyond the head")
    for p, sha in {**plan["source_sha256"], **plan["data_sha256"]}.items():
        if digest(ROOT / p) != sha:
            raise ValueError(f"Frozen source or data changed: {p}")
    for r in plan["cached_records"]:
        if digest(ROOT / r["source_record"]) != r["source_sha256"]:
            raise ValueError("A source Gaussian record changed")


def bounded_spline(original, element_limit=2_000_000):
    """Bound inference memory by slicing the deterministic sample axis only."""

    def transform(x, w, h, d, tail_bound):
        import torch

        if torch.is_grad_enabled() or x.numel() <= element_limit:
            return original(x, w, h, d, tail_bound)
        return torch.cat(
            [
                original(x[..., i : i + 128], w, h, d, tail_bound)
                for i in range(0, x.shape[-1], 128)
            ],
            dim=-1,
        )

    return transform


def verify_sampling():
    import torch

    from model.distribution import _rational_quadratic_spline

    for horizon, bottom, threads in ((12, 304, 1), (30, 500, 2)):
        torch.set_num_threads(threads)
        torch.manual_seed(117)
        x = torch.randn(1, horizon, bottom, 1000)
        w = torch.softmax(torch.randn(1, horizon, bottom, 8), -1)
        h = torch.softmax(torch.randn_like(w), -1)
        d = torch.rand(1, horizon, bottom, 7) + 0.1
        with torch.no_grad():
            expected = _rational_quadratic_spline(x, w, h, d, 4.0)
            actual = bounded_spline(_rational_quadratic_spline)(x, w, h, d, 4.0)
        if not torch.equal(expected, actual):
            raise ValueError("Blocked spline inference changed samples")
        print(
            f"Bitwise spline equivalence passed: h={horizon}, "
            f"bottom={bottom}, threads={threads}"
        )
        del x, w, h, d, expected, actual


def evaluate(out, plan, ds, role, seed):
    import numpy as np
    import torch

    from config import load_config
    from data.windows import rolling_windows
    from model import distribution
    from pipeline import runner
    from training.metrics import scrps_by_level

    spec = plan["models"][ds][role]
    torch.set_num_threads(spec["threads"])
    cfg = load_config(ds, overrides=spec["overrides"])
    if canonical(asdict(cfg)) != spec["config"]:
        raise ValueError("Configuration differs from frozen plan")
    started = time.monotonic()
    blocked = bounded_spline(distribution._rational_quadratic_spline)
    with patch.object(distribution, "_rational_quadratic_spline", blocked):
        if ds == "traffic":
            data, features, split = runner.prepare(cfg)
            earlier = [
                w
                for w in rolling_windows(data.bottom, cfg.data.input_size, 1)
                if split.val[-1].t < w.t < split.test[0].t
            ]
            if len(earlier) != 26:
                raise ValueError("Expected exactly 27 reserved Traffic origins")
            split = replace(split, test=split.test + earlier)
            with patch.object(runner, "prepare", return_value=(data, features, split)):
                result = runner.run(cfg, seed=seed, verbose=True)
            official = scrps_by_level(
                result.y_true[:, :1],
                result.samples[:, :1],
                data.level_slices,
                estimator=cfg.eval.estimator,
                quantile_step=cfg.eval.quantile_step,
            )
            extra = {"rolling_27_scrps": result.scrps}
        else:
            result = runner.run(cfg, seed=seed, verbose=True)
            official, extra = result.scrps, {}
    if result.n_params != spec["n_params"] or result.samples.shape[-1] != 1000:
        raise ValueError("Model size or forecast budget changed")
    if (
        not np.isfinite(result.samples).all()
        or not np.isfinite(list(official.values())).all()
    ):
        raise ValueError("Non-finite forecasts or scores")
    return dict(
        dataset=ds,
        role=role,
        seed=seed,
        head=cfg.model.head,
        scrps=official,
        **extra,
        n_params=result.n_params,
        steps_run=result.history.steps_run,
        best_step=result.history.best_step,
        best_val_scrps=result.history.best_val,
        forecast_samples=1000,
        threads=spec["threads"],
        elapsed_s=round(time.monotonic() - started, 2),
        source="new_final_fit",
        plan_sha256=digest(out / "plan.json"),
    )


def summarize(out, plan, records):
    rows, pairs = [], []
    for ds in DATASETS:
        for evaluation in (
            ("official", "rolling_27") if ds == "traffic" else ("official",)
        ):
            field = "scrps" if evaluation == "official" else "rolling_27_scrps"
            for level in records[(ds, "before", 0)][field]:
                a = [records[(ds, "before", s)][field][level] for s in plan["seeds"]]
                b = [records[(ds, "after", s)][field][level] for s in plan["seeds"]]
                x, y = statistics.mean(a), statistics.mean(b)
                rows.append(
                    dict(
                        dataset=ds,
                        evaluation=evaluation,
                        level=level,
                        seeds=len(a),
                        base_mean=x,
                        base_std=statistics.pstdev(a),
                        copula_mean=y,
                        copula_std=statistics.pstdev(b),
                        reduction_pct=100 * (x - y) / x,
                        seeds_won=sum(v < u for u, v in zip(a, b, strict=True)),
                    )
                )
                pairs.extend(
                    dict(
                        dataset=ds,
                        evaluation=evaluation,
                        level=level,
                        seed=s,
                        base=a[i],
                        copula=b[i],
                    )
                    for i, s in enumerate(plan["seeds"])
                )
    for filename, data in (("summary.csv", rows), ("per_seed.csv", pairs)):
        with (out / filename).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    write_json(out / "summary.json", rows)
    with (out / "runs.jsonl").open("w", encoding="utf-8") as f:
        for job in sorted(records):
            f.write(json.dumps(records[job]) + "\n")
    lines = [
        "# Improved Gaussian base versus Copula-Spline",
        "",
        f"Matched seeds 0-{plan['seeds'][-1]}; mean +/- population standard deviation. "
        "Lower sCRPS is better. Only the model head changes; no tuning.",
        "",
        "| Dataset / evaluation | Gaussian base | Base + Copula-Spline | "
        "Reduction | Wins |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        if r["level"] != "Overall":
            continue
        label = r["dataset"] + (
            " / 27 origins" if r["evaluation"] == "rolling_27" else ""
        )
        lines.append(
            f"| {label} | {r['base_mean']:.6f} +/- {r['base_std']:.6f} | "
            f"{r['copula_mean']:.6f} +/- {r['copula_std']:.6f} | "
            f"{r['reduction_pct']:+.2f}% | {r['seeds_won']}/{r['seeds']} |"
        )
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


def orchestrate(args, out, plan):
    completed = load_completed(out, plan)
    pending = jobs_for(plan, set(completed))
    cached_count = len(plan["cached_records"])
    total = len(DATASETS) * 2 * len(plan["seeds"])
    print(f"{len(completed)}/{total} fits saved; {len(pending)} pending", flush=True)
    active, failures = [], []
    try:
        while pending or active:
            for item in active[:]:
                code = item["process"].poll()
                if code is None:
                    continue
                item["handle"].close()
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
                        f"({len(completed)}/{total})",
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
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
                active.append(dict(job=job, process=process, log=str(log), handle=handle))
                pending.remove(job)
                print(f"START {job} PID={process.pid}", flush=True)
            write_json(
                out / "progress.json",
                dict(
                    completed=len(completed),
                    total=total,
                    cached=cached_count,
                    computed=len(completed) - cached_count,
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
            time.sleep(2)
    finally:
        for item in active:
            item["process"].terminate()
            item["process"].wait()
            item["handle"].close()
    if failures:
        raise RuntimeError(
            "Fits failed; inspect progress.json and rerun to retry missing fits"
        )
    summarize(out, plan, completed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/base_copula_spline_12seeds_20261216")
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cpu-threads", type=int, default=6)
    parser.add_argument("--memory-budget-mb", type=int, default=2300)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--verify-sampling", action="store_true")
    parser.add_argument("--worker", nargs=3)
    args = parser.parse_args()
    os.chdir(ROOT)
    out = Path(args.out).resolve()
    if args.verify_sampling:
        verify_sampling()
        return
    for folder in (out, out / "records", out / "logs"):
        folder.mkdir(parents=True, exist_ok=True)
    if args.worker:
        plan = read_json(out / "plan.json")
        verify_plan(plan)
        ds, role, seed = args.worker
        seed = int(seed)
        if ds not in DATASETS or role not in ROLES or seed not in plan["seeds"]:
            raise ValueError("Unexpected worker identity")
        path = out / "records" / (key(ds, role, seed) + ".json")
        if path.exists():
            raise ValueError("Worker refuses to overwrite an existing completed fit")
        write_json(path, evaluate(out, plan, ds, role, seed))
        return
    if not 1 <= args.seeds <= 12 or args.workers < 1 or args.cpu_threads < 2:
        parser.error("Require 1-12 seeds, positive workers, and >=2 CPU threads")
    if args.memory_budget_mb < max(MEMORY_MB.values()):
        parser.error("Memory budget must permit at least one Police fit")
    with study_lock(out):
        if not (out / "plan.json").exists():
            if not args.prepare_only:
                parser.error("Prepare the frozen plan with --prepare-only first")
            prepare_plan(out, args.seeds)
        plan = read_json(out / "plan.json")
        verify_plan(plan)
        if plan["seeds"] != list(range(args.seeds)):
            raise ValueError("Requested seeds differ from frozen plan")
        if not args.prepare_only:
            orchestrate(args, out, plan)


if __name__ == "__main__":
    main()
