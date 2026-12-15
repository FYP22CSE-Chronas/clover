from __future__ import annotations

import argparse
import os

import torch

from config import available_datasets
from experiments.ec_clover.config import ECConfig
from experiments.pi_hsvp_dsf.run import TRAFFIC_WEEKDAY_OVERRIDES
from experiments.transformer_dsf.run import VARIANTS, resolve_run_config, run
from pipeline.reporting import format_table, results_table, write_results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="transformer_dsf",
        description="Train and score Transformer-Pi-HSVP-DSF on one dataset.",
    )
    parser.add_argument("--dataset", required=True, choices=available_datasets())
    parser.add_argument("--variant", choices=VARIANTS, default="t1")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument(
        "--traffic-weekday",
        action="store_true",
        help="Use calendar-matched weekday anchors for the Traffic dataset",
    )
    parser.add_argument(
        "--objective",
        choices=["auto", "energy", "crps"],
        default="auto",
    )
    parser.add_argument("--rank", type=int, default=2, help="rank of Pi = -L L^T")
    parser.add_argument("--n-flow-components", type=int, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--out", default="results/transformer_dsf")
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
        variant=args.variant,
        objective=args.objective,
        n_flow_components=args.n_flow_components,
        overrides=args.overrides,
    )
    ec_config = ECConfig.pi_hs_vp(rank=args.rank)

    name = f"{args.dataset}_transformer_dsf_{args.variant}"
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
    print(
        f"\n{args.dataset} (Transformer-Pi-HSVP-DSF {args.variant}, "
        f"obj={config.train.objective}): sCRPS over {len(results)} seed(s)"
    )
    print(format_table(results_table(results)))
    print(f"\nwrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
