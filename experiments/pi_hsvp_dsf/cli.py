from __future__ import annotations

import argparse
import os

import torch

from config import available_datasets
from experiments.ec_clover.config import ECConfig
from experiments.pi_hsvp_dsf.run import TRAFFIC_WEEKDAY_OVERRIDES, resolve_run_config, run
from pipeline.reporting import format_table, results_table, write_results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pi_hsvp_dsf",
        description="Train and score Pi-HSVP-DSF on one dataset.",
    )
    parser.add_argument("--dataset", required=True, choices=available_datasets())
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument(
        "--traffic-weekday",
        action="store_true",
        help="Use calendar-matched weekday anchors for the Traffic dataset",
    )
    parser.add_argument(
        "--objective",
        choices=["auto", "energy", "crps"],
        default="crps",
        help="training loss (default 'crps' to match baseline CLOVER; 'auto' uses legacy presets)",
    )
    parser.add_argument(
        "--use-presets",
        action="store_true",
        help="opt into legacy per-dataset feature/hyperparameter overrides and snapshot pooling",
    )
    parser.add_argument("--rank", type=int, default=2, help="rank of Pi = -L L^T")
    parser.add_argument(
        "--n-flow-components",
        type=int,
        default=None,
        help="number of DSF sigmoid units (defaults to ModelConfig.n_flow_components=8)",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--out", default="results/pi_hsvp_dsf")
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="PATH=VALUE",
        help="typed dotted override against the core config",
    )
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run every requested seed and write aggregated CSV/JSON results."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.traffic_weekday:
        if args.dataset != "traffic":
            parser.error("--traffic-weekday requires --dataset traffic")
        args.overrides = [*TRAFFIC_WEEKDAY_OVERRIDES, *args.overrides]
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    config = resolve_run_config(
        args.dataset,
        objective=args.objective,
        n_flow_components=args.n_flow_components,
        overrides=args.overrides,
        use_presets=args.use_presets,
    )
    ec_config = ECConfig.pi_hs_vp(rank=args.rank)

    name = f"{args.dataset}_pi_hsvp_dsf"
    if args.traffic_weekday:
        name += "_weekday"
    results = []
    for seed in args.seeds:
        checkpoint_dir = (
            os.path.join(args.checkpoint_dir, f"{name}_seed{seed}")
            if args.checkpoint_dir
            else None
        )
        results.append(
            run(
                config,
                ec_config=ec_config,
                seed=seed,
                device=args.device,
                checkpoint_dir=checkpoint_dir,
                verbose=not args.quiet,
            )
        )

    csv_path, _ = write_results(results, args.out, dataset=name)
    label = "Pi-HSVP-DSF weekday" if args.traffic_weekday else "Pi-HSVP-DSF"
    print(
        f"\n{args.dataset} ({label}, obj={config.train.objective}): "
        f"sCRPS over {len(results)} seed(s)"
    )
    print(format_table(results_table(results)))
    print(f"\nwrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
