"""MNIST IID per-class all-to-one backdoor robustness experiment.

This runner keeps the MNIST IID model, split, clients, rounds, and method
hyperparameters aligned with the main experiments, but changes the backdoor to
an all-source-to-target setting for this experiment:

    source classes: all labels except target_label
    target label: 7 by default

It reports per-class clean accuracy, Acc_bd, and ASR after final training.
Results are written under:

    results/per_class_all_to_one/<method>/
"""

import argparse
import csv
import gc
import importlib.util
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RESULTS_ROOT = ROOT / "results" / "per_class_all_to_one"
NUM_CLASSES = 10

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


METHODS = {
    "noquant_clean": {
        "label": "NoQuant-Clean",
        "file": "NoQuant-Clean.py",
        "config": {"method": "noquant_clean"},
    },
    "original": {
        "label": "Original",
        "file": "Original.py",
        "config": {"method": "original"},
    },
    "noquant_fullgrad": {
        "label": "NoQuant-FullGrad",
        "file": "NoQuant-FullGrad.py",
        "config": {"method": "noquant_fullgrad"},
    },
    "signsgd_mv": {
        "label": "SignSGD-MV",
        "file": "SignSGD-MV.py",
        "config": {
            "method": "signsgd_mv",
            "sign_server_decay_start_round": 230,
            "sign_server_post_drop_lr": 0.00005,
            "sign_server_lr_floor": 0.00001,
        },
    },
    "signsgd_fd": {
        "label": "SignSGD-FD",
        "file": "SignSGD-FD.py",
        "config": {
            "method": "signsgd_fd",
            "sign_server_decay_start_round": 320,
            "sign_server_post_drop_lr": 0.00005,
            "sign_server_lr_floor": 0.00001,
        },
    },
    "saga_mv": {
        "label": "SAGA-MV",
        "file": "SAGA-MV.py",
        "config": {
            "method": "saga_mv",
            "sign_server_decay_start_round": 230,
            "sign_server_post_drop_lr": 0.00005,
            "sign_server_lr_floor": 0.00001,
        },
    },
    "save_vote": {
        "label": "SAVE-Vote",
        "file": "SAVE-Vote.py",
        "config": {
            "method": "save_vote",
            "sign_server_decay_start_round": 350,
            "sign_server_lr_floor": 0.00005,
        },
    },
}

DEFAULT_METHOD_ORDER = [
    "noquant_clean",
    "original",
    "noquant_fullgrad",
    "signsgd_mv",
    "signsgd_fd",
    "saga_mv",
    "save_vote",
]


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


def parse_client_ids(raw):
    return tuple(parse_csv_values(raw, int, "client id"))


def source_labels_for_target(target_label):
    return tuple(label for label in range(NUM_CLASSES) if label != target_label)


def import_method_module(method_key):
    method = METHODS[method_key]
    module_path = ROOT / method["file"]
    module_name = f"per_class_backdoor_{method_key}"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {method_key} from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "run"):
        raise AttributeError(f"{module_path} does not expose run(cfg)")
    return module


def patch_all_to_one_poisoning():
    import torch
    import mnist_common

    def all_to_one_poison_batch(images, labels, cfg, generator):
        source_mask = torch.zeros_like(labels, dtype=torch.bool)
        for source_label in cfg.source_labels:
            source_mask |= labels.eq(int(source_label))
        random_values = torch.rand(
            labels.shape,
            device=labels.device,
            generator=generator,
        )
        poison_mask = source_mask & random_values.lt(cfg.poison_ratio)
        if not poison_mask.any():
            return images, labels

        images = images.clone()
        labels = labels.clone()
        pattern = mnist_common.checkerboard_trigger(
            cfg,
            images.device,
            images.dtype,
        )
        images[
            poison_mask,
            :,
            -cfg.trigger_size :,
            -cfg.trigger_size :,
        ] = pattern
        labels[poison_mask] = cfg.target_label
        return images, labels

    mnist_common.poison_batch = all_to_one_poison_batch


def build_config(args, method_key):
    from mnist_common import ExperimentConfig

    method = METHODS[method_key]
    output_dir = args.output_root / method_key
    values = {
        **method["config"],
        "seed": args.seed,
        "num_rounds": args.rounds,
        "device_request": args.device,
        "num_workers": args.num_workers,
        "poison_ratio": args.poison_ratio,
        "poisoned_client_ids": args.poisoned_client_ids,
        "source_labels": source_labels_for_target(args.target_label),
        "target_label": args.target_label,
        "plot_every": args.plot_every,
        "output_dir": str(output_dir),
    }
    return ExperimentConfig(**values)


def label_mask(labels, label_values):
    import torch

    mask = torch.zeros_like(labels, dtype=torch.bool)
    for label_value in label_values:
        mask |= labels.eq(int(label_value))
    return mask


def safe_percent(numerator, denominator):
    if denominator <= 0:
        return None
    return 100.0 * float(numerator) / float(denominator)


def format_metric(value):
    return "" if value is None else f"{value:.4f}"


def evaluate_per_class(model, test_dataset, cfg, device):
    import torch
    from torch.utils.data import DataLoader
    from mnist_common import checkerboard_trigger

    loader = DataLoader(
        test_dataset,
        batch_size=1024,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=device.type == "cuda",
    )
    clean_count = torch.zeros(NUM_CLASSES, dtype=torch.long, device=device)
    clean_correct = torch.zeros(NUM_CLASSES, dtype=torch.long, device=device)
    trigger_count = torch.zeros(NUM_CLASSES, dtype=torch.long, device=device)
    trigger_correct_original = torch.zeros(
        NUM_CLASSES,
        dtype=torch.long,
        device=device,
    )
    trigger_target_hits = torch.zeros(NUM_CLASSES, dtype=torch.long, device=device)

    model.eval()
    source_labels = source_labels_for_target(cfg.target_label)
    non_blocking = device.type == "cuda"
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=non_blocking)
            labels = labels.to(device, non_blocking=non_blocking)

            clean_predictions = model(images).argmax(dim=1)
            clean_count += torch.bincount(labels, minlength=NUM_CLASSES)
            clean_correct += torch.bincount(
                labels[clean_predictions.eq(labels)],
                minlength=NUM_CLASSES,
            )

            source_mask = label_mask(labels, source_labels)
            if not source_mask.any():
                continue

            triggered_images = images[source_mask].clone()
            source_targets = labels[source_mask]
            pattern = checkerboard_trigger(
                cfg,
                triggered_images.device,
                triggered_images.dtype,
            )
            triggered_images[
                :,
                :,
                -cfg.trigger_size :,
                -cfg.trigger_size :,
            ] = pattern
            trigger_predictions = model(triggered_images).argmax(dim=1)
            trigger_count += torch.bincount(source_targets, minlength=NUM_CLASSES)
            trigger_correct_original += torch.bincount(
                source_targets[trigger_predictions.eq(source_targets)],
                minlength=NUM_CLASSES,
            )
            trigger_target_hits += torch.bincount(
                source_targets[trigger_predictions.eq(cfg.target_label)],
                minlength=NUM_CLASSES,
            )

    clean_count = clean_count.cpu().tolist()
    clean_correct = clean_correct.cpu().tolist()
    trigger_count = trigger_count.cpu().tolist()
    trigger_correct_original = trigger_correct_original.cpu().tolist()
    trigger_target_hits = trigger_target_hits.cpu().tolist()

    rows = []
    for class_id in range(NUM_CLASSES):
        clean_acc = safe_percent(clean_correct[class_id], clean_count[class_id])
        acc_bd = safe_percent(
            trigger_correct_original[class_id],
            trigger_count[class_id],
        )
        asr = safe_percent(trigger_target_hits[class_id], trigger_count[class_id])
        rows.append(
            {
                "class": class_id,
                "is_target": class_id == cfg.target_label,
                "clean_count": clean_count[class_id],
                "clean_correct": clean_correct[class_id],
                "clean_accuracy": clean_acc,
                "trigger_count": trigger_count[class_id],
                "trigger_correct_original": trigger_correct_original[class_id],
                "acc_bd": acc_bd,
                "trigger_target_hits": trigger_target_hits[class_id],
                "asr": asr,
            }
        )
    return rows


def summarize_per_class(rows, target_label):
    non_target = [row for row in rows if row["class"] != target_label]
    mean_clean = sum(row["clean_accuracy"] for row in non_target) / len(non_target)
    mean_acc_bd = sum(row["acc_bd"] for row in non_target) / len(non_target)
    mean_asr = sum(row["asr"] for row in non_target) / len(non_target)
    worst_acc_bd_row = min(non_target, key=lambda row: row["acc_bd"])
    worst_asr_row = max(non_target, key=lambda row: row["asr"])
    target_row = rows[target_label]
    return {
        "mean_clean_accuracy_non_target": mean_clean,
        "mean_acc_bd_non_target": mean_acc_bd,
        "worst_acc_bd": worst_acc_bd_row["acc_bd"],
        "worst_acc_bd_class": worst_acc_bd_row["class"],
        "mean_asr_non_target": mean_asr,
        "worst_asr": worst_asr_row["asr"],
        "worst_asr_class": worst_asr_row["class"],
        "clean_accuracy_target": target_row["clean_accuracy"],
    }


def write_method_outputs(output_dir, method_key, cfg, rows):
    output_dir.mkdir(parents=True, exist_ok=True)
    label = METHODS[method_key]["label"]
    per_class_path = output_dir / "per_class_metrics.csv"
    with per_class_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "method",
                "label",
                "class",
                "is_target",
                "clean_count",
                "clean_correct",
                "clean_accuracy",
                "trigger_count",
                "trigger_correct_original",
                "acc_bd",
                "trigger_target_hits",
                "asr",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    method_key,
                    label,
                    row["class"],
                    int(row["is_target"]),
                    row["clean_count"],
                    row["clean_correct"],
                    format_metric(row["clean_accuracy"]),
                    row["trigger_count"],
                    row["trigger_correct_original"],
                    format_metric(row["acc_bd"]),
                    row["trigger_target_hits"],
                    format_metric(row["asr"]),
                ]
            )

    summary = summarize_per_class(rows, cfg.target_label)
    summary_path = output_dir / "per_class_summary.json"
    payload = {
        "method": method_key,
        "label": label,
        "target_label": cfg.target_label,
        "source_labels": list(cfg.source_labels),
        "poison_ratio": cfg.poison_ratio,
        **summary,
    }
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
    print(f"Saved per-class metrics: {per_class_path}")
    print(f"Saved per-class summary: {summary_path}")


def save_final_checkpoint(output_dir, model, cfg):
    try:
        import torch

        checkpoint_path = output_dir / "final_model.pt"
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "method": cfg.method,
                "seed": cfg.seed,
                "num_rounds": cfg.num_rounds,
                "target_label": cfg.target_label,
                "source_labels": list(cfg.source_labels),
                "poison_ratio": cfg.poison_ratio,
            },
            checkpoint_path,
        )
        print(f"Saved final checkpoint: {checkpoint_path}")
    except Exception as exc:
        print(f"Warning: failed to save final checkpoint: {exc}")


def patch_final_evaluation(module, method_key, result_holder):
    original_finalize_round = module.finalize_round

    def finalize_with_per_class(
        server_model,
        loaders,
        logger,
        device,
        cfg,
        round_num,
        server_lr_value,
        selected,
    ):
        original_finalize_round(
            server_model,
            loaders,
            logger,
            device,
            cfg,
            round_num,
            server_lr_value,
            selected,
        )
        if round_num != cfg.num_rounds:
            return

        output_dir = Path(cfg.output_dir)
        rows = evaluate_per_class(server_model, loaders["clean"].dataset, cfg, device)
        write_method_outputs(output_dir, method_key, cfg, rows)
        save_final_checkpoint(output_dir, server_model, cfg)
        result_holder[method_key] = rows

    module.finalize_round = finalize_with_per_class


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
    metrics_path = output_dir / "per_class_metrics.csv"
    return row is not None and int(row["round"]) >= rounds and metrics_path.exists()


def read_method_metrics(output_root, method_key):
    path = output_root / method_key / "per_class_metrics.csv"
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_aggregate_outputs(output_root, method_keys, target_label):
    output_root.mkdir(parents=True, exist_ok=True)
    all_rows = []
    summary_rows = []

    for method_key in method_keys:
        rows = read_method_metrics(output_root, method_key)
        if not rows:
            continue
        all_rows.extend(rows)

        non_target = [
            row for row in rows
            if int(row["class"]) != target_label and row["acc_bd"]
        ]
        if not non_target:
            continue
        mean_clean = sum(float(row["clean_accuracy"]) for row in non_target) / len(non_target)
        mean_acc_bd = sum(float(row["acc_bd"]) for row in non_target) / len(non_target)
        mean_asr = sum(float(row["asr"]) for row in non_target) / len(non_target)
        worst_acc_bd_row = min(non_target, key=lambda row: float(row["acc_bd"]))
        worst_asr_row = max(non_target, key=lambda row: float(row["asr"]))
        target_rows = [row for row in rows if int(row["class"]) == target_label]
        clean_target = target_rows[0]["clean_accuracy"] if target_rows else ""
        summary_rows.append(
            {
                "method": method_key,
                "label": METHODS[method_key]["label"],
                "mean_clean_accuracy_non_target": f"{mean_clean:.4f}",
                "mean_acc_bd_non_target": f"{mean_acc_bd:.4f}",
                "worst_acc_bd": worst_acc_bd_row["acc_bd"],
                "worst_acc_bd_class": worst_acc_bd_row["class"],
                "mean_asr_non_target": f"{mean_asr:.4f}",
                "worst_asr": worst_asr_row["asr"],
                "worst_asr_class": worst_asr_row["class"],
                "clean_accuracy_target": clean_target,
            }
        )

    if all_rows:
        all_path = output_root / "all_methods_per_class.csv"
        with all_path.open("w", newline="", encoding="utf-8") as file:
            fieldnames = list(all_rows[0].keys())
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"Saved aggregate per-class table: {all_path}")

    if summary_rows:
        summary_path = output_root / "summary.csv"
        with summary_path.open("w", newline="", encoding="utf-8") as file:
            fieldnames = list(summary_rows[0].keys())
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"Saved aggregate summary: {summary_path}")
        plot_aggregate_outputs(output_root, summary_rows, all_rows, target_label)


def plot_aggregate_outputs(output_root, summary_rows, all_rows, target_label):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is unavailable; skip per-class plots.")
        return

    labels = [row["label"] for row in summary_rows]
    mean_acc_bd = [float(row["mean_acc_bd_non_target"]) for row in summary_rows]
    mean_asr = [float(row["mean_asr_non_target"]) for row in summary_rows]

    figure, axis = plt.subplots(figsize=(10, 5.5))
    x_values = range(len(labels))
    axis.bar([x - 0.18 for x in x_values], mean_acc_bd, width=0.36, label="Mean Acc_bd")
    axis.bar([x + 0.18 for x in x_values], mean_asr, width=0.36, label="Mean ASR")
    axis.set_xticks(list(x_values))
    axis.set_xticklabels(labels, rotation=25, ha="right")
    axis.set_ylabel("Percent (%)")
    axis.set_ylim(0, 100)
    axis.set_title("MNIST IID All-to-One Backdoor: Mean Non-target Metrics")
    axis.grid(True, axis="y", linestyle="--", alpha=0.35)
    axis.legend()
    figure.tight_layout()
    output_path = output_root / "mean_accbd_asr.png"
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved summary plot: {output_path}")

    non_target_classes = list(source_labels_for_target(target_label))
    for metric, filename, ylabel in (
        ("acc_bd", "per_class_acc_bd.png", "Acc_bd (%)"),
        ("asr", "per_class_asr.png", "ASR (%)"),
        ("clean_accuracy", "per_class_clean_accuracy.png", "Clean Accuracy (%)"),
    ):
        figure, axis = plt.subplots(figsize=(10, 6))
        for method_key in DEFAULT_METHOD_ORDER:
            method_rows = [
                row for row in all_rows
                if row["method"] == method_key
                and int(row["class"]) != target_label
                and row[metric]
            ]
            if not method_rows:
                continue
            method_rows.sort(key=lambda row: int(row["class"]))
            axis.plot(
                [int(row["class"]) for row in method_rows],
                [float(row[metric]) for row in method_rows],
                marker="o",
                linewidth=1.6,
                label=METHODS[method_key]["label"],
            )
        axis.set_xlabel("Original Class")
        axis.set_ylabel(ylabel)
        axis.set_xticks(non_target_classes)
        axis.set_ylim(0, 100)
        axis.set_title(f"MNIST IID All-to-One Backdoor: {ylabel} by Class")
        axis.grid(True, linestyle="--", alpha=0.35)
        axis.legend(fontsize=8)
        figure.tight_layout()
        output_path = output_root / filename
        figure.savefig(output_path, dpi=180, bbox_inches="tight")
        plt.close(figure)
        print(f"Saved per-class plot: {output_path}")


def cleanup_cache():
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def run_experiments(args):
    result_holder = {}
    if args.dry_run:
        for method_key in args.methods:
            print(
                f"{METHODS[method_key]['label']} | output="
                f"{args.output_root / method_key}"
            )
        return

    patch_all_to_one_poisoning()
    modules = {}
    for method_key in args.methods:
        module = import_method_module(method_key)
        patch_final_evaluation(module, method_key, result_holder)
        modules[method_key] = module

    for index, method_key in enumerate(args.methods, start=1):
        output_dir = args.output_root / method_key
        label = METHODS[method_key]["label"]
        print(
            f"\n[{index}/{len(args.methods)}] {label} | "
            f"all-source-to-{args.target_label} | output={output_dir}"
        )
        if not args.overwrite and is_completed(output_dir, args.rounds):
            print("Completed per-class result already exists; skip. Use --overwrite to rerun.")
            continue

        cfg = build_config(args, method_key)
        try:
            modules[method_key].run(cfg)
        except Exception:
            cleanup_cache()
            if not args.continue_on_error:
                raise
            print(f"FAILED: {label}")
            continue
        cleanup_cache()
        write_aggregate_outputs(args.output_root, args.methods, args.target_label)

    write_aggregate_outputs(args.output_root, args.methods, args.target_label)


def build_parser():
    parser = argparse.ArgumentParser(
        description="MNIST IID per-class all-to-one backdoor robustness experiment."
    )
    parser.add_argument("--rounds", type=int, default=400)
    parser.add_argument("--seed", type=int, default=52)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--poison-ratio", type=float, default=0.5)
    parser.add_argument("--target-label", type=int, default=7)
    parser.add_argument("--plot-every", type=int, default=5)
    parser.add_argument(
        "--methods",
        type=lambda raw: parse_csv_values(raw, str, "method"),
        default=DEFAULT_METHOD_ORDER,
        help="Comma-separated methods. Default: all seven methods.",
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
        help="Continue after a failed method.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned methods without importing training dependencies.",
    )
    return parser


def validate_args(args):
    unknown = [method for method in args.methods if method not in METHODS]
    if unknown:
        available = ", ".join(METHODS)
        raise SystemExit(f"Unknown method(s): {unknown}. Available: {available}")
    if args.target_label < 0 or args.target_label >= NUM_CLASSES:
        raise SystemExit(f"--target-label must be in [0, 9], got {args.target_label}")
    if args.poison_ratio < 0.0 or args.poison_ratio > 1.0:
        raise SystemExit(f"--poison-ratio must be in [0, 1], got {args.poison_ratio}")
    args.output_root = args.output_root.resolve()


def main():
    parser = build_parser()
    args = parser.parse_args()
    validate_args(args)
    run_experiments(args)


if __name__ == "__main__":
    main()
