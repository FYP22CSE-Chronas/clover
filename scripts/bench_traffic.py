"""Reproduce Traffic validation or both test scores with a single fit per seed.

Run from the repository root with python -m scripts.bench_traffic --help.
"""

import argparse
import json
from dataclasses import replace
from unittest.mock import patch

import torch

from config import load_config
from data.windows import rolling_windows
from experiments.pi_hsvp_dsf import run as pi
from pipeline import runner as base
from training.metrics import scrps_by_level


def evaluate(model: str, seed: int, validation: bool) -> dict:
    runner = base if model == "base" else pi
    if model == "base":
        cfg = load_config("traffic")
    else:
        overrides = pi.TRAFFIC_WEEKDAY_OVERRIDES if model == "weekday" else ()
        cfg = pi.resolve_run_config("traffic", overrides=overrides)
    dataset, features, split = runner.prepare(cfg)
    if cfg.data.h != 1 or len(split.val) != 120 or len(split.test) != 1:
        raise ValueError("Expected the one-step Traffic block split")
    if validation:
        cfg = replace(cfg, eval=replace(cfg.eval, num_samples=200))
        split = replace(split, val=split.val[:80], test=split.val[80:])
    else:
        # Sample the official day first to preserve the standard runner's RNG.
        # Every window uses only its own past, with the same fixed model.
        earlier = [
            w
            for w in rolling_windows(dataset.bottom, cfg.data.input_size, 1)
            if split.val[-1].t < w.t < split.test[0].t
        ]
        if len(earlier) != 26:
            raise ValueError("Expected 27 reserved Traffic observations")
        split = replace(split, test=split.test + earlier)

    with patch.object(runner, "prepare", return_value=(dataset, features, split)):
        result = runner.run(cfg, seed=seed, verbose=False)
    record = dict(model=model, seed=seed, draws=result.samples.shape[-1])
    if validation:
        return dict(record, validation_40=result.scrps)
    final = scrps_by_level(
        result.y_true[:, :1],
        result.samples[:, :1],
        dataset.level_slices,
        estimator=cfg.eval.estimator,
        quantile_step=cfg.eval.quantile_step,
    )
    return dict(record, scrps=final, rolling_27_scrps=result.scrps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("base", "current", "weekday"), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--validation", action="store_true", help="Score validation only")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for seed in args.seeds:
        print(json.dumps(evaluate(args.model, seed, args.validation)), flush=True)
