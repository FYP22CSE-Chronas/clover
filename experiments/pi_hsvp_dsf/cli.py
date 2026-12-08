from __future__ import annotations

import argparse
import os

import torch

from config import available_datasets
from experiments.ec_clover.config import ECConfig
from experiments.pi_hsvp_dsf.run import resolve_run_config, run
from pipeline.reporting import format_table, results_table, write_results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pi_hsvp_dsf",
        description="Train and score Pi-HSVP-DSF (Pi = -L L^T + HS-VP + DSF) on one dataset.",
    )
    parser.add_argument("--dataset", required=True, choices=available_datasets())
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument(
        "--objective",
        choices=["auto", "energy", "crps"],
        default="auto",
        help="'auto' picks Exp 04's dataset-appropriate objective (energy on long/dense, "
        "crps on short/heterogeneous)",
    )
    parser.add_argument("--rank", type=int, default=2, help="rank of Pi = -L L^T")
    parser.add_argument(
        "--n-flow-components",
        type=int,
        default=None,
        help="number of DSF sigmoid units (defaults to ModelConfig.n_flow_components=8)",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=0)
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
    args = build_parser().parse_args(argv)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    config = resolve_run_config(
        args.dataset,
        objective=args.objective,
        n_flow_components=args.n_flow_components,
        overrides=args.overrides,
    )
    ec_config = ECConfig.pi_hs_vp(rank=args.rank)

    results = []
    for seed in args.seeds:
        checkpoint_dir = (
            os.path.join(args.checkpoint_dir, f"{args.dataset}_pi_hsvp_dsf_seed{seed}")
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

    csv_path, _ = write_results(results, args.out, dataset=f"{args.dataset}_pi_hsvp_dsf")
    print(f"\n{args.dataset} (Pi-HSVP-DSF, obj={config.train.objective}): sCRPS over {len(results)} seed(s)")
    print(format_table(results_table(results)))
    print(f"\nwrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
