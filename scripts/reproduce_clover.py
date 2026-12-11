"""Run the original CLOVER paper's Gaussian CRPS baseline and compare Table 3."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Table 3 of https://arxiv.org/pdf/2307.09797v4#page=8.
# Overall sCRPS mean and reported 95% confidence interval half-width.
PUBLISHED = {
    "labour": (0.0074, 0.0005),
    "traffic": (0.0171, 0.0036),
    "tourism_small": (0.0631, 0.0012),
    "tourism_large": (0.1197, 0.0037),
    "wiki2": (0.2475, 0.0076),
    "favorita": (0.2908, 0.0025),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets", nargs="+", choices=PUBLISHED, default=list(PUBLISHED)
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--traffic-dir",
        type=Path,
        help="Nixtla OldTraffic CSV directory, evaluated with the 120/120/126 split",
    )
    parser.add_argument(
        "--as-configured",
        action="store_true",
        help="use the repository's existing baseline settings",
    )
    args = parser.parse_args()
    default_out = "clover_as_configured" if args.as_configured else "clover_table3"
    out = args.out or ROOT / "results" / default_out

    import torch

    from config import FeatureSpec, load_config
    from data import is_panel
    from pipeline.panel_runner import run_panel
    from pipeline.reporting import results_table, write_results
    from pipeline.runner import run

    torch.set_num_threads(args.threads)
    summary = []
    missing = []
    for dataset in args.datasets:
        overrides = ["model.head=factor_model", "train.objective=crps"]
        if not args.as_configured:
            overrides.append("train.normalize_loss=false")
        if dataset == "traffic" and args.traffic_dir:
            overrides.extend(
                [f"data.dir={args.traffic_dir.resolve()}", "data.split.test=126"]
            )
        config = load_config(dataset, overrides=overrides)
        if not args.as_configured and dataset == "tourism_large":
            features = (
                *config.history_features,
                FeatureSpec("month_dummies", {"historical": True}),
            )
            config = replace(config, history_features=features)
        if not args.as_configured and dataset == "traffic":
            features = tuple(
                spec
                for spec in config.future_features
                if spec.type in {"weekend_indicator", "saturday_proximity"}
            )
            config = replace(config, future_features=features)

        runner = run_panel if is_panel(dataset) else run
        if dataset == "traffic":
            split = config.data.split
            if (split.train, split.val, split.test) != (120, 120, 126):
                print(
                    "Traffic uses the local "
                    f"{split.train}/{split.val}/{split.test} split. "
                    "Use --traffic-dir with Nixtla OldTraffic for Appendix D's "
                    "120/120/126 split.",
                    flush=True,
                )
        results = []
        try:
            for seed in args.seeds:
                result = runner(config, seed=seed, device=args.device, verbose=False)
                results.append(result)
                print(f"{dataset} seed {seed}: {result.scrps['Overall']:.6f}", flush=True)
        except FileNotFoundError as exc:
            print(f"{dataset}: {exc}", file=sys.stderr, flush=True)
            missing.append(dataset)
            continue

        write_results(results, str(out))
        overall = results_table(results).loc["Overall"]
        published_mean, published_ci = PUBLISHED[dataset]
        summary.append((dataset, overall["mean"], published_mean, published_ci))

    print("\nDataset            Local mean   Paper mean     Paper 95% CI    Difference")
    for dataset, local, mean, half_width in summary:
        print(
            f"{dataset:<18} {local:10.6f} {mean:11.4f}    "
            f"±{half_width:.4f}        {local - mean:+.6f}"
        )
    return int(bool(missing))


if __name__ == "__main__":
    raise SystemExit(main())
