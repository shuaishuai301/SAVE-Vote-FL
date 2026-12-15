"""Run CIFAR-10 Non-IID poison-ratio sweeps for robust sign methods.

Default sweep:
    methods: SignSGD-FD, SignSGD-MV, SAVE-Vote, SAGA-MV
    poison_ratio: 0.1, 0.2, ..., 1.0

Results are written under:
    results/poison_ratio_sweep/poison_<ratio>/<method>/
"""

import argparse
import csv
import gc
import importlib.util
import sys
from decimal import Decimal
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RESULTS_ROOT = ROOT / "results" / "poison_ratio_sweep"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


METHODS = {
    "signsgd_fd": {
        "label": "SignSGD-FD",
        "file": "SignSGD-FD.py",
        "config": {
            "method": "signsgd_fd",
            "sign_server_lr": 0.002,
            "sign_server_lr_floor": 0.0001,
            "server_momentum": 0.9,
        },
    },
    "signsgd_mv": {
        "label": "SignSGD-MV",
        "file": "SignSGD-MV.py",
        "config": {
            "method": "signsgd_mv",
            "local_lr_floor_ratio": 0.2,
            "sign_server_lr": 0.0030,
            "sign_server_lr_floor": 0.0007,
            "sign_server_lr_decay_power": 3.2,
            "server_momentum": 0.9,
        },
    },
    "save_vote": {
        "label": "SAVE-Vote",
        "file": "SAVE-Vote.py",
        "config": {
            "method": "save_vote",
            "sign_server_lr": 0.0012,
            "sign_server_lr_floor": 0.00005,
            "sign_server_lr_decay_power": 2.0,
        },
    },
    "saga_mv": {
        "label": "SAGA-MV",
        "file": "SAGA-MV.py",
        "config": {
            "method": "saga_mv",
            "sign_server_lr": 0.002,
            "sign_server_lr_floor": 0.0001,
        },
    },
}

DEFAULT_METHOD_ORDER = ["signsgd_fd", "signsgd_mv", "save_vote", "saga_mv"]
DEFAULT_RATIOS = [float(Decimal(i) / Decimal("10")) for i in range(1, 11)]


def parse_csv_values(raw, cast, name):
    values = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            values.append(cast(item))
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"Invalid {name} value: {item!r}"
            ) from exc
    if not values:
        raise argparse.ArgumentTypeError(f"{name} cannot be empty")
    return values


def parse_ratios(raw):
    ratios = parse_csv_values(raw, float, "poison ratio")
    for ratio in ratios:
        if ratio < 0.0 or ratio > 1.0:
            raise argparse.ArgumentTypeError(
                f"poison ratio must be in [0, 1], got {ratio}"
            )
    return ratios


def parse_client_ids(raw):
    return tuple(parse_csv_values(raw, int, "client id"))


def ratio_name(ratio):
    return f"poison_{ratio:.1f}"


def import_method_module(method_key):
    method = METHODS[method_key]
    module_path = ROOT / method["file"]
    module_name = f"poison_sweep_{method_key}"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {method_key} from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "run"):
        raise AttributeError(f"{module_path} does not expose run(cfg)")
    return module


def build_config(args, method_key, ratio):
    from cifar_common import ExperimentConfig

    method = METHODS[method_key]
    output_dir = args.output_root / ratio_name(ratio) / method_key
    values = {
        **method["config"],
        "seed": args.seed,
        "num_rounds": args.rounds,
        "device_request": args.device,
        "num_workers": args.num_workers,
        "poison_ratio": ratio,
        "poisoned_client_ids": args.poisoned_client_ids,
        "noniid_alpha": args.alpha,
        "data_split_seed": args.data_split_seed,
        "plot_every": args.plot_every,
        "output_dir": str(output_dir),
    }
    return ExperimentConfig(**values)


def final_row(csv_path):
    if not csv_path.exists():
        return None
    with csv_path.open("r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        return None
    return rows[-1]


def is_completed(output_dir, rounds):
    row = final_row(output_dir / "accuracy_log.csv")
    return row is not None and int(row["round"]) >= rounds


def cleanup_cuda_cache():
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def collect_results(output_root, method_keys, ratios):
    rows = []
    for ratio in ratios:
        for method_key in method_keys:
            output_dir = output_root / ratio_name(ratio) / method_key
            row = final_row(output_dir / "accuracy_log.csv")
            if row is None:
                continue
            rows.append(
                {
                    "poison_ratio": f"{ratio:.1f}",
                    "method": method_key,
                    "label": METHODS[method_key]["label"],
                    "round": row["round"],
                    "accuracy": row["accuracy"],
                    "clean_accuracy": row["clean_accuracy"],
                    "asr": row["asr"],
                    "output_dir": str(output_dir),
                }
            )
    return rows


def write_summary(output_root, method_keys, ratios):
    rows = collect_results(output_root, method_keys, ratios)
    output_root.mkdir(parents=True, exist_ok=True)
    summary_path = output_root / "poison_ratio_summary.csv"
    fieldnames = [
        "poison_ratio",
        "method",
        "label",
        "round",
        "accuracy",
        "clean_accuracy",
        "asr",
        "output_dir",
    ]
    with summary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved summary: {summary_path}")
    return summary_path


def plot_summary(output_root, method_keys, ratios):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is unavailable; skip poison-ratio plot.")
        return

    rows = collect_results(output_root, method_keys, ratios)
    if not rows:
        return

    by_method = {method_key: [] for method_key in method_keys}
    for row in rows:
        by_method[row["method"]].append(row)

    plt.figure(figsize=(9, 6))
    for method_key in method_keys:
        method_rows = by_method[method_key]
        if not method_rows:
            continue
        method_rows.sort(key=lambda row: float(row["poison_ratio"]))
        x_values = [float(row["poison_ratio"]) for row in method_rows]
        y_values = [float(row["accuracy"]) for row in method_rows]
        plt.plot(
            x_values,
            y_values,
            marker="o",
            linewidth=1.8,
            label=METHODS[method_key]["label"],
        )

    plt.xlabel("Poison Ratio")
    plt.ylabel("Final Backdoor Testset Accuracy (%)")
    plt.title("CIFAR-10 Non-IID Poison Ratio Sweep")
    plt.xticks(ratios)
    plt.ylim(0, 100)
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.legend()
    plt.tight_layout()
    plot_path = output_root / "poison_ratio_accuracy.png"
    plt.savefig(plot_path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"Saved plot: {plot_path}")


def run_sweep(args):
    modules = {}
    if not args.dry_run:
        modules = {method_key: import_method_module(method_key) for method_key in args.methods}

    total = len(args.methods) * len(args.ratios)
    current = 0
    for ratio in args.ratios:
        for method_key in args.methods:
            current += 1
            output_dir = args.output_root / ratio_name(ratio) / method_key
            label = METHODS[method_key]["label"]
            print(
                f"\n[{current}/{total}] {label} | poison_ratio={ratio:.1f} | "
                f"output={output_dir}"
            )

            if args.dry_run:
                continue
            cfg = build_config(args, method_key, ratio)
            if not args.overwrite and is_completed(output_dir, args.rounds):
                print("Completed result already exists; skip. Use --overwrite to rerun.")
                continue

            try:
                modules[method_key].run(cfg)
            except Exception:
                cleanup_cuda_cache()
                if not args.continue_on_error:
                    raise
                print(f"FAILED: {label} poison_ratio={ratio:.1f}")
                continue
            cleanup_cuda_cache()
            write_summary(args.output_root, args.methods, args.ratios)

    if not args.dry_run:
        write_summary(args.output_root, args.methods, args.ratios)
        plot_summary(args.output_root, args.methods, args.ratios)


def build_parser():
    parser = argparse.ArgumentParser(
        description="CIFAR-10 Non-IID poison-ratio sweep for SignSGD-FD, "
        "SignSGD-MV, SAVE-Vote, and SAGA-MV."
    )
    parser.add_argument("--rounds", type=int, default=220)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--data-split-seed", type=int, default=42)
    parser.add_argument("--plot-every", type=int, default=5)
    parser.add_argument(
        "--ratios",
        type=parse_ratios,
        default=DEFAULT_RATIOS,
        help="Comma-separated poison ratios. Default: 0.1,0.2,...,1.0",
    )
    parser.add_argument(
        "--methods",
        type=lambda raw: parse_csv_values(raw, str, "method"),
        default=DEFAULT_METHOD_ORDER,
        help="Comma-separated methods. Default: signsgd_fd,signsgd_mv,save_vote,saga_mv",
    )
    parser.add_argument(
        "--poisoned-client-ids",
        type=parse_client_ids,
        default=(5, 6),
        help="Comma-separated poisoned client ids. Default: 5,6",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=RESULTS_ROOT,
        help=f"Output root. Default: {RESULTS_ROOT}",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Rerun even when a completed result already exists.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue the sweep after a failed experiment.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned experiments without running training.",
    )
    return parser


def validate_args(args):
    unknown = [method for method in args.methods if method not in METHODS]
    if unknown:
        available = ", ".join(METHODS)
        raise SystemExit(f"Unknown method(s): {unknown}. Available: {available}")
    args.output_root = args.output_root.resolve()


def main():
    parser = build_parser()
    args = parser.parse_args()
    validate_args(args)
    run_sweep(args)


if __name__ == "__main__":
    main()
