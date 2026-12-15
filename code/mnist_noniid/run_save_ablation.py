"""Run controlled SAVE-Vote ablations on MNIST Non-IID.

The five variants share the same model, Non-IID split, optimizer, poisoned
clients, number of selected clients, majority-vote aggregation, and evaluation
loaders. Only the SAVE component named by each variant is changed.
"""

import argparse
import csv
import gc
import json
import math
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from mnist_common import (
    BaseClient,
    ExperimentConfig,
    SignServer,
    clone_model_state,
    finalize_round,
    flatten_tensor_dict,
    initialize_experiment,
    log_round_zero,
    majority_vote,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_ROOT = ROOT / "results" / "save_ablation"

# These values match the finalized MNIST Non-IID SAVE-Vote configuration.
SAVE_ETA = 0.02
SAVE_TAU = 0.89
SAVE_GAMMA_SIG = 64.0
SAVE_WINDOW = 32
SAVE_EXPLORATION = 0.03
SAVE_EXPLORATION_FLOOR = 0.001
SAVE_EXPLORATION_DECAY = 0.995
NUM_CLIENTS = 7

VARIANT_ORDER = [
    "random_k_mv",
    "no_div",
    "no_agr",
    "no_explore",
    "full",
]

VARIANTS = {
    "random_k_mv": {
        "label": "Random-K+MV",
        "description": "Uniform random K clients with equal majority voting",
        "selection_mode": "random_k",
        "reward_mode": "full",
        "weight_update_mode": "fixed",
        "exploration_mode": "uniform",
    },
    "no_div": {
        "label": "SAVE-NoDiv",
        "description": "Remove divergence penalty; reward is sign agreement",
        "selection_mode": "adaptive",
        "reward_mode": "agreement_only",
        "weight_update_mode": "exponential",
        "exploration_mode": "scheduled",
    },
    "no_agr": {
        "label": "SAVE-NoAgr",
        "description": "Remove sign agreement; reward is divergence score only",
        "selection_mode": "adaptive",
        "reward_mode": "divergence_only",
        "weight_update_mode": "exponential",
        "exploration_mode": "scheduled",
    },
    "no_explore": {
        "label": "SAVE-NoExplore",
        "description": "Set exploration gamma to zero",
        "selection_mode": "adaptive",
        "reward_mode": "full",
        "weight_update_mode": "exponential",
        "exploration_mode": "zero",
    },
    "full": {
        "label": "SAVE-Vote",
        "description": "Full SAVE-Vote",
        "selection_mode": "adaptive",
        "reward_mode": "full",
        "weight_update_mode": "exponential",
        "exploration_mode": "scheduled",
    },
}


def parse_csv_values(raw, cast, name):
    values = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            values.append(cast(item))
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"Invalid {name}: {item!r}") from exc
    if not values:
        raise argparse.ArgumentTypeError(f"{name} cannot be empty")
    return values


def parse_variants(raw):
    if raw.strip().lower() == "all":
        return list(VARIANT_ORDER)
    values = parse_csv_values(raw, str, "variant")
    unknown = [value for value in values if value not in VARIANTS]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"Unknown variants: {unknown}; choose from {', '.join(VARIANT_ORDER)}"
        )
    return values


def parse_ratios(raw):
    values = parse_csv_values(raw, float, "poison ratio")
    invalid = [value for value in values if not 0.0 <= value <= 1.0]
    if invalid:
        raise argparse.ArgumentTypeError(f"Poison ratios must be in [0, 1]: {invalid}")
    return values


def parse_seeds(raw):
    return parse_csv_values(raw, int, "seed")


def parse_client_ids(raw):
    return tuple(parse_csv_values(raw, int, "client id"))


def ratio_text(ratio):
    """Return a compact, round-trip-safe ratio string for paths and tables."""
    value = float(ratio)
    if value == 0.0:
        value = 0.0
    return str(value)


def ratio_name(ratio):
    return f"poison_{ratio_text(ratio)}"


def scheduled_exploration(round_num):
    return max(
        SAVE_EXPLORATION_FLOOR,
        SAVE_EXPLORATION * (SAVE_EXPLORATION_DECAY**round_num),
    )


def compute_probabilities(weights, k, gamma):
    weights = np.asarray(weights, dtype=np.float64)
    count = len(weights)
    weight_sum = weights.sum()
    if weight_sum <= 1e-15:
        normalized = np.full(count, 1.0 / count, dtype=np.float64)
    else:
        normalized = weights / weight_sum
    base = (1.0 - gamma) * normalized + gamma / count

    probabilities = np.zeros(count, dtype=np.float64)
    active = np.ones(count, dtype=bool)
    remaining = float(k)
    current = base.copy()

    while active.any() and remaining > 1e-12:
        active_sum = current[active].sum()
        if active_sum <= 1e-15:
            probabilities[active] = remaining / active.sum()
            break
        proposed = np.zeros(count, dtype=np.float64)
        proposed[active] = current[active] / active_sum * remaining
        saturated = active & (proposed >= 1.0 - 1e-10)
        if not saturated.any():
            probabilities[active] = proposed[active]
            break
        probabilities[saturated] = 1.0
        remaining -= saturated.sum()
        active[saturated] = False
        current[saturated] = 0.0
    return probabilities


def dependent_rounding(probabilities, k, rng):
    values = probabilities.astype(np.float64).copy()
    for _ in range(1000):
        fractional = np.where((values > 1e-9) & (values < 1.0 - 1e-9))[0]
        if len(fractional) < 2:
            break
        first, second = fractional[:2]
        alpha = min(1.0 - values[first], values[second])
        beta = min(values[first], 1.0 - values[second])
        if alpha + beta <= 1e-15:
            break
        if rng.rand() < beta / (alpha + beta):
            values[first] += alpha
            values[second] -= alpha
        else:
            values[first] -= beta
            values[second] += beta

    selected = np.where(values >= 0.5)[0].tolist()
    while len(selected) > k:
        selected.remove(min(selected, key=lambda index: probabilities[index]))
    while len(selected) < k:
        candidates = [index for index in range(len(values)) if index not in selected]
        selected.append(max(candidates, key=lambda index: probabilities[index]))
    return sorted(selected)


def contribution(client_signs, global_majority, reward_mode):
    agreement = client_signs.eq(global_majority).float().mean().item()
    divergence = client_signs[1:].ne(client_signs[:-1]).float()
    if divergence.numel() >= SAVE_WINDOW:
        prefix = torch.cat(
            [torch.zeros(1, device=divergence.device), torch.cumsum(divergence, dim=0)]
        )
        window_means = (prefix[SAVE_WINDOW:] - prefix[:-SAVE_WINDOW]) / SAVE_WINDOW
        ci = window_means.max().item()
    else:
        ci = divergence.mean().item() if divergence.numel() else 0.0

    penalty = 1.0 / (1.0 + math.exp(-SAVE_GAMMA_SIG * (ci - SAVE_TAU)))
    divergence_score = 1.0 - penalty
    if reward_mode == "agreement_only":
        reward = agreement
    elif reward_mode == "divergence_only":
        reward = divergence_score
    elif reward_mode == "full":
        reward = agreement * divergence_score
    else:
        raise ValueError(f"Unknown reward mode: {reward_mode}")
    return reward, agreement, ci, divergence_score


def select_clients(weights, cfg, spec, round_num, rng):
    if spec["selection_mode"] == "random_k":
        probabilities = np.full(cfg.num_clients, cfg.num_select / cfg.num_clients)
        selected = sorted(
            rng.choice(cfg.num_clients, size=cfg.num_select, replace=False).tolist()
        )
        return 1.0, probabilities, selected

    if spec["exploration_mode"] == "zero":
        gamma = 0.0
    else:
        gamma = scheduled_exploration(round_num)
    probabilities = compute_probabilities(weights, cfg.num_select, gamma)
    selected = dependent_rounding(probabilities, cfg.num_select, rng)
    return gamma, probabilities, selected


def plot_selection_probabilities(probability_history, cfg, label):
    if not probability_history:
        return
    rounds = list(range(1, len(probability_history) + 1))
    plt.figure(figsize=(10, 6))
    for client_id in range(cfg.num_clients):
        values = [probabilities[client_id] for probabilities in probability_history]
        poisoned = client_id in cfg.poisoned_client_ids
        plt.plot(
            rounds,
            values,
            color="#d62728" if poisoned else "#1f77b4",
            linestyle="--" if poisoned else "-",
            linewidth=1.0,
            label=f"Client {client_id} {'poisoned' if poisoned else 'benign'}",
        )
    plt.xlabel("Round")
    plt.ylabel(r"Selection Probability $p_{i,t}$")
    plt.title(f"MNIST Non-IID {label}: Client Selection Probabilities")
    plt.ylim(0, 1.05)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.savefig(
        Path(cfg.output_dir) / "selection_probabilities.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close()


def plot_metric_curves(history, cfg, label):
    if not history:
        return
    rounds = [row["round"] for row in history]
    plt.figure(figsize=(10, 6))
    plt.plot(rounds, [row["clean_accuracy"] for row in history], label="Clean Accuracy")
    plt.plot(rounds, [row["accuracy"] for row in history], label="Mixed Accuracy")
    plt.plot(rounds, [row["asr"] for row in history], label="ASR")
    plt.xlabel("Round")
    plt.ylabel("Metric (%)")
    plt.title(f"MNIST Non-IID SAVE Ablation: {label}")
    plt.ylim(0, 100)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(Path(cfg.output_dir) / "all_metrics_curve.png", dpi=160, bbox_inches="tight")
    plt.close()


def ablation_metadata(cfg, variant, spec):
    return {
        "variant": variant,
        "variant_spec": spec,
        "save_eta": SAVE_ETA,
        "save_tau": SAVE_TAU,
        "save_gamma_sig": SAVE_GAMMA_SIG,
        "save_window": SAVE_WINDOW,
        "save_exploration": SAVE_EXPLORATION,
        "save_exploration_floor": SAVE_EXPLORATION_FLOOR,
        "save_exploration_decay": SAVE_EXPLORATION_DECAY,
        "poison_ratio": cfg.poison_ratio,
        "seed": cfg.seed,
        "num_rounds": cfg.num_rounds,
        "poisoned_client_ids": sorted(
            int(client_id) for client_id in cfg.poisoned_client_ids
        ),
        "noniid_alpha": cfg.noniid_alpha,
        "data_split_seed": cfg.data_split_seed,
    }


def write_ablation_metadata(cfg, variant, spec):
    payload = ablation_metadata(cfg, variant, spec)
    with (Path(cfg.output_dir) / "ablation_config.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


def run_variant(cfg, variant):
    spec = VARIANTS[variant]
    device, datasets, loaders, logger = initialize_experiment(cfg)
    write_ablation_metadata(cfg, variant, spec)
    server = SignServer(cfg, device)
    clients = [
        BaseClient(i, datasets[i], cfg, device, attacked=i in cfg.poisoned_client_ids)
        for i in range(cfg.num_clients)
    ]
    weights = np.ones(cfg.num_clients, dtype=np.float64)
    probability_history = []
    # Match the main SAVE-Vote selection stream, whose global NumPy RNG is
    # initialized from cfg.seed by initialize_experiment().
    selection_rng = np.random.RandomState(cfg.seed)
    state_path = Path(cfg.output_dir) / "save_vote_ablation_state_log.csv"
    with state_path.open("w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerow(
            [
                "round",
                "variant",
                "gamma",
                "selected_clients",
                "selection_probabilities",
                "client_weights",
                "metrics",
            ]
        )

    log_round_zero(server.model, loaders, logger, device)
    for round_num in range(1, cfg.num_rounds + 1):
        gamma, probabilities, selected = select_clients(
            weights, cfg, spec, round_num, selection_rng
        )
        probability_history.append(probabilities.tolist())
        state = clone_model_state(server.model)
        sign_updates = []
        for client_id in selected:
            clients[client_id].sync(state)
            _, signs, _ = clients[client_id].train_gradient(round_num)
            sign_updates.append(signs)

        flat_updates = [flatten_tensor_dict(update) for update in sign_updates]
        global_majority = torch.sign(torch.stack(flat_updates).sum(dim=0))
        round_metrics = []
        for local_index, client_id in enumerate(selected):
            reward, agreement, ci, divergence_score = contribution(
                flat_updates[local_index], global_majority, spec["reward_mode"]
            )
            probability = max(float(probabilities[client_id]), 1e-8)
            estimated_reward = 1.0 - (1.0 - reward) / probability
            if spec["weight_update_mode"] == "exponential":
                weights[client_id] *= math.exp(SAVE_ETA * estimated_reward)
            round_metrics.append(
                {
                    "client_id": client_id,
                    "agreement": agreement,
                    "ci": ci,
                    "divergence_score": divergence_score,
                    "reward": reward,
                    "estimated_reward": estimated_reward,
                }
            )
        if spec["weight_update_mode"] == "exponential":
            weights /= weights.mean()

        server_lr = server.apply(majority_vote(sign_updates), round_num)
        with state_path.open("a", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow(
                [
                    round_num,
                    variant,
                    gamma,
                    json.dumps(selected),
                    json.dumps(probabilities.tolist()),
                    json.dumps(weights.tolist()),
                    json.dumps(round_metrics),
                ]
            )
        finalize_round(
            server.model,
            loaders,
            logger,
            device,
            cfg,
            round_num,
            server_lr,
            selected,
        )
        if round_num % cfg.plot_every == 0 or round_num == cfg.num_rounds:
            plot_selection_probabilities(probability_history, cfg, spec["label"])

    logger.plot()
    plot_selection_probabilities(probability_history, cfg, spec["label"])
    plot_metric_curves(logger.history, cfg, spec["label"])


def final_row(csv_path):
    if not csv_path.exists():
        return None
    with csv_path.open("r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    return rows[-1] if rows else None


def is_complete(output_dir, rounds):
    row = final_row(output_dir / "accuracy_log.csv")
    if row is None:
        return False
    try:
        return int(row["round"]) >= rounds
    except (KeyError, TypeError, ValueError):
        return False


def metadata_mismatches(actual, expected):
    mismatches = []
    float_keys = {
        "poison_ratio",
        "save_eta",
        "save_tau",
        "save_gamma_sig",
        "save_exploration",
        "save_exploration_floor",
        "save_exploration_decay",
        "noniid_alpha",
    }
    for key, expected_value in expected.items():
        if key not in actual:
            mismatches.append(f"{key}: missing (expected {expected_value!r})")
            continue
        actual_value = actual[key]
        if key in float_keys:
            try:
                equal = math.isclose(
                    float(actual_value),
                    float(expected_value),
                    rel_tol=0.0,
                    abs_tol=1e-12,
                )
            except (TypeError, ValueError):
                equal = False
        elif key == "poisoned_client_ids":
            try:
                equal = tuple(sorted(int(value) for value in actual_value)) == tuple(
                    expected_value
                )
            except (TypeError, ValueError):
                equal = False
        else:
            equal = actual_value == expected_value
        if not equal:
            mismatches.append(
                f"{key}: existing={actual_value!r}, expected={expected_value!r}"
            )
    return mismatches


def existing_result_status(output_dir, expected_metadata):
    """Return new/partial/complete, rejecting unverifiable or incompatible output."""
    if not output_dir.exists():
        return "new"
    if not output_dir.is_dir():
        raise RuntimeError(
            f"Output path exists but is not a directory: {output_dir}. "
            "Use a different --output-root."
        )

    metadata_path = output_dir / "ablation_config.json"
    if not metadata_path.exists():
        raise RuntimeError(
            f"Existing output has no ablation_config.json: {output_dir}. "
            "Use --overwrite or a different --output-root."
        )
    try:
        with metadata_path.open("r", encoding="utf-8") as file:
            actual_metadata = json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Cannot verify existing metadata at {metadata_path}: {exc}. "
            "Use --overwrite or a different --output-root."
        ) from exc
    if not isinstance(actual_metadata, dict):
        raise RuntimeError(
            f"Existing metadata is not a JSON object: {metadata_path}. "
            "Use --overwrite or a different --output-root."
        )

    mismatches = metadata_mismatches(actual_metadata, expected_metadata)
    if mismatches:
        details = "\n  - ".join(mismatches)
        raise RuntimeError(
            f"Existing output configuration does not match the requested run: "
            f"{output_dir}\n  - {details}\n"
            "Use --overwrite or a different --output-root."
        )
    if is_complete(output_dir, int(expected_metadata["num_rounds"])):
        return "complete"
    return "partial"


def write_summary(output_root):
    rows = []
    for metadata_path in sorted(output_root.glob("poison_*/seed_*/*/ablation_config.json")):
        output_dir = metadata_path.parent
        accuracy_path = output_dir / "accuracy_log.csv"
        if not accuracy_path.exists():
            continue
        try:
            with metadata_path.open("r", encoding="utf-8") as file:
                metadata = json.load(file)
        except (OSError, json.JSONDecodeError) as exc:
            warnings.warn(f"Skipping {output_dir}: invalid metadata ({exc})")
            continue
        if not isinstance(metadata, dict):
            warnings.warn(f"Skipping {output_dir}: metadata is not a JSON object")
            continue
        variant = metadata.get("variant")
        if variant not in VARIANTS:
            warnings.warn(f"Skipping {output_dir}: unknown legacy variant {variant!r}")
            continue
        if "num_rounds" not in metadata:
            warnings.warn(
                f"Skipping {output_dir}: legacy metadata has no num_rounds; "
                "rerun it with --overwrite"
            )
            continue
        if "poisoned_client_ids" not in metadata:
            warnings.warn(
                f"Skipping {output_dir}: metadata has no poisoned_client_ids; "
                "rerun it with --overwrite"
            )
            continue
        if "noniid_alpha" not in metadata or "data_split_seed" not in metadata:
            warnings.warn(
                f"Skipping {output_dir}: metadata lacks Non-IID split parameters"
            )
            continue
        try:
            num_rounds = int(metadata["num_rounds"])
            poison_ratio = float(metadata["poison_ratio"])
            seed = int(metadata["seed"])
            poisoned_client_ids = sorted(
                int(value) for value in metadata["poisoned_client_ids"]
            )
            noniid_alpha = float(metadata["noniid_alpha"])
            data_split_seed = int(metadata["data_split_seed"])
            if (
                len(poisoned_client_ids) != len(set(poisoned_client_ids))
                or any(
                    client_id < 0 or client_id >= NUM_CLIENTS
                    for client_id in poisoned_client_ids
                )
            ):
                raise ValueError("invalid poisoned_client_ids")
            if not math.isfinite(poison_ratio) or not 0.0 <= poison_ratio <= 1.0:
                raise ValueError("invalid poison_ratio")
            if not math.isfinite(noniid_alpha) or noniid_alpha <= 0:
                raise ValueError("invalid noniid_alpha")
            with accuracy_path.open("r", encoding="utf-8") as file:
                history = list(csv.DictReader(file))
            training_history = [row for row in history if int(row["round"]) > 0]
        except (OSError, KeyError, TypeError, ValueError) as exc:
            warnings.warn(f"Skipping {output_dir}: invalid accuracy log ({exc})")
            continue
        if num_rounds < 1 or not training_history:
            warnings.warn(f"Skipping {output_dir}: no completed training rounds")
            continue
        final = training_history[-1]
        if int(final["round"]) < num_rounds:
            warnings.warn(
                f"Skipping incomplete result {output_dir}: final round "
                f"{final['round']} < configured {num_rounds}"
            )
            continue
        tail = training_history[-20:]
        rows.append(
            {
                "poison_ratio": ratio_text(poison_ratio),
                "seed": seed,
                "num_rounds": num_rounds,
                "poisoned_client_ids": json.dumps(
                    poisoned_client_ids,
                    separators=(",", ":"),
                ),
                "noniid_alpha": noniid_alpha,
                "data_split_seed": data_split_seed,
                "variant": variant,
                "label": VARIANTS[variant]["label"],
                "round": final["round"],
                "accuracy": final["accuracy"],
                "clean_accuracy": final["clean_accuracy"],
                "asr": final["asr"],
                "last20_accuracy": f"{np.mean([float(row['accuracy']) for row in tail]):.4f}",
                "last20_clean_accuracy": f"{np.mean([float(row['clean_accuracy']) for row in tail]):.4f}",
                "last20_asr": f"{np.mean([float(row['asr']) for row in tail]):.4f}",
                "output_dir": str(output_dir),
            }
        )

    variant_rank = {variant: index for index, variant in enumerate(VARIANT_ORDER)}
    rows.sort(
        key=lambda row: (
            float(row["poison_ratio"]),
            int(row["seed"]),
            variant_rank[row["variant"]],
        )
    )
    output_root.mkdir(parents=True, exist_ok=True)
    summary_path = output_root / "ablation_summary.csv"
    fieldnames = [
        "poison_ratio",
        "seed",
        "num_rounds",
        "poisoned_client_ids",
        "noniid_alpha",
        "data_split_seed",
        "variant",
        "label",
        "round",
        "accuracy",
        "clean_accuracy",
        "asr",
        "last20_accuracy",
        "last20_clean_accuracy",
        "last20_asr",
        "output_dir",
    ]
    with summary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved summary: {summary_path}")


def cleanup_cuda_cache():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def build_parser():
    parser = argparse.ArgumentParser(description="MNIST Non-IID SAVE-Vote ablation suite")
    parser.add_argument("--variants", type=parse_variants, default=list(VARIANT_ORDER))
    parser.add_argument("--poison-ratios", type=parse_ratios, default=[0.5])
    parser.add_argument("--seeds", type=parse_seeds, default=[52])
    parser.add_argument("--rounds", type=int, default=400)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--plot-every", type=int, default=5)
    parser.add_argument(
        "--poisoned-client-ids",
        type=parse_client_ids,
        default=(5, 6),
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="Dirichlet concentration; smaller values produce stronger label skew",
    )
    parser.add_argument("--data-split-seed", type=int, default=42)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def validate_args(parser, args):
    if args.rounds < 1:
        parser.error("--rounds must be at least 1")
    client_ids = tuple(args.poisoned_client_ids)
    if len(client_ids) != len(set(client_ids)):
        parser.error("--poisoned-client-ids must not contain duplicates")
    invalid_ids = [client_id for client_id in client_ids if not 0 <= client_id < NUM_CLIENTS]
    if invalid_ids:
        parser.error(
            f"--poisoned-client-ids must be in [0, {NUM_CLIENTS - 1}]: {invalid_ids}"
        )
    if not math.isfinite(args.alpha) or args.alpha <= 0:
        parser.error("--alpha must be greater than 0")


def main():
    parser = build_parser()
    args = parser.parse_args()
    validate_args(parser, args)
    args.output_root = args.output_root.resolve()
    total = len(args.poison_ratios) * len(args.seeds) * len(args.variants)
    current = 0
    for ratio in args.poison_ratios:
        for seed in args.seeds:
            for variant in args.variants:
                current += 1
                output_dir = (
                    args.output_root
                    / ratio_name(ratio)
                    / f"seed_{seed}"
                    / variant
                )
                print(
                    f"[{current}/{total}] {VARIANTS[variant]['label']} | "
                    f"poison_ratio={ratio_text(ratio)} | seed={seed} | "
                    f"alpha={args.alpha:g} | split_seed={args.data_split_seed} | "
                    f"output={output_dir}"
                )
                if args.dry_run:
                    continue

                cfg = ExperimentConfig(
                    method=f"save_ablation_{variant}",
                    seed=seed,
                    num_rounds=args.rounds,
                    num_workers=args.num_workers,
                    poison_ratio=ratio,
                    poisoned_client_ids=args.poisoned_client_ids,
                    noniid_alpha=args.alpha,
                    data_split_seed=args.data_split_seed,
                    plot_every=args.plot_every,
                    device_request=args.device,
                    sign_server_decay_start_round=350,
                    sign_server_lr_floor=0.00005,
                    output_dir=str(output_dir),
                )
                if not args.overwrite:
                    status = existing_result_status(
                        output_dir,
                        ablation_metadata(cfg, variant, VARIANTS[variant]),
                    )
                    if status == "complete":
                        print("Matching complete result exists; skipping.")
                        continue
                    if status == "partial":
                        print("Matching partial result found; rerunning from round 0.")
                try:
                    run_variant(cfg, variant)
                    write_summary(args.output_root)
                except Exception:
                    cleanup_cuda_cache()
                    if not args.continue_on_error:
                        raise
                    print(
                        f"FAILED: variant={variant}, ratio={ratio_text(ratio)}, seed={seed}"
                    )
                cleanup_cuda_cache()

    if not args.dry_run:
        write_summary(args.output_root)


if __name__ == "__main__":
    main()
