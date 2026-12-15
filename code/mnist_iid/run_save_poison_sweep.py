"""Run SAVE-Vote for MNIST IID poison ratios 0.1-0.7 and 0.9."""

import argparse
from pathlib import Path

from run_poison_sweep import parse_client_ids, run_sweep, validate_args


ROOT = Path(__file__).resolve().parent
RATIOS = [index / 10.0 for index in range(1, 8)] + [0.9]
OUTPUT_ROOT = ROOT / "results" / "save_vote_poison_ratio_sweep"


def build_parser():
    parser = argparse.ArgumentParser(
        description="Run SAVE-Vote for poison ratios 0.1-0.7 and 0.9 (skip 0.8)."
    )
    parser.add_argument("--rounds", type=int, default=400)
    parser.add_argument("--seed", type=int, default=52)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--plot-every", type=int, default=5)
    parser.add_argument(
        "--poisoned-client-ids",
        type=parse_client_ids,
        default=(5, 6),
        help="Comma-separated poisoned client ids. Default: 5,6",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=OUTPUT_ROOT,
        help=f"Output root. Default: {OUTPUT_ROOT}",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Rerun completed experiments instead of skipping them.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue with the next ratio if one experiment fails.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print all eight planned experiments without training.",
    )
    return parser


def main():
    args = build_parser().parse_args()
    args.methods = ["save_vote"]
    args.ratios = RATIOS
    validate_args(args)
    run_sweep(args)


if __name__ == "__main__":
    main()
