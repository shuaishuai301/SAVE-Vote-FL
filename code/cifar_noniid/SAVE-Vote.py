"""SAVE-Vote: divergence-aware exponential weighting and adaptive client selection."""

import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from cifar_common import (
    BaseClient,
    ExperimentConfig,
    SignServer,
    clone_model_state,
    common_parser,
    finalize_round,
    flatten_tensor_dict,
    initialize_experiment,
    log_round_zero,
    majority_vote,
)


SAVE_ETA = 0.08
SAVE_TAU = 0.78
SAVE_GAMMA_SIG = 24.0
SAVE_WINDOW = 32
SAVE_EXPLORATION = 0.005


def compute_probabilities(weights, k, gamma):
    weights = np.asarray(weights, dtype=np.float64)
    count = len(weights)
    base = (1.0 - gamma) * weights / weights.sum() + gamma / count
    probabilities = np.zeros(count, dtype=np.float64)
    active = np.ones(count, dtype=bool)
    remaining = float(k)
    current = base.copy()

    while active.any() and remaining > 1e-12:
        active_sum = current[active].sum()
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


def dependent_rounding(probabilities, k):
    values = probabilities.astype(np.float64).copy()
    for _ in range(1000):
        fractional = np.where((values > 1e-9) & (values < 1.0 - 1e-9))[0]
        if len(fractional) < 2:
            break
        first, second = fractional[:2]
        alpha = min(1.0 - values[first], values[second])
        beta = min(values[first], 1.0 - values[second])
        if np.random.rand() < beta / (alpha + beta):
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


def contribution(client_signs, global_majority):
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
    reward = agreement * (1.0 - penalty)
    return reward, agreement, ci


def plot_selection_probabilities(probability_history, cfg):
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
    plt.title("CIFAR-10 Non-IID SAVE-Vote Client Selection Probabilities")
    plt.ylim(0, 1.05)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(loc="best", fontsize=8)
    plt.tight_layout()
    output_path = Path(cfg.output_dir) / "selection_probabilities.png"
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close()


def run(cfg):
    device, datasets, loaders, logger = initialize_experiment(cfg)
    server = SignServer(cfg, device)
    clients = [
        BaseClient(i, datasets[i], cfg, device, attacked=i in cfg.poisoned_client_ids)
        for i in range(cfg.num_clients)
    ]
    weights = np.ones(cfg.num_clients, dtype=np.float64)
    probability_history = []
    state_path = Path(cfg.output_dir) / "save_vote_state_log.csv"
    with state_path.open("w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerow(
            [
                "round",
                "gamma",
                "selected_clients",
                "selection_probabilities",
                "client_weights",
                "metrics",
            ]
        )

    log_round_zero(server.model, loaders, logger, device)
    for round_num in range(1, cfg.num_rounds + 1):
        gamma = max(0.001, SAVE_EXPLORATION * (0.995**round_num))
        probabilities = compute_probabilities(weights, cfg.num_select, gamma)
        probability_history.append(probabilities.tolist())
        selected = dependent_rounding(probabilities, cfg.num_select)
        state = clone_model_state(server.model)
        sign_updates, sizes, buffers = [], [], []
        for client_id in selected:
            clients[client_id].sync(state)
            _, signs, size = clients[client_id].train_gradient(round_num)
            sign_updates.append(signs)
            sizes.append(size)
            buffers.append(clients[client_id].buffer_state())

        flat_updates = [flatten_tensor_dict(update) for update in sign_updates]
        global_majority = torch.sign(torch.stack(flat_updates).sum(dim=0))
        round_metrics = []
        for local_index, client_id in enumerate(selected):
            reward, agreement, ci = contribution(flat_updates[local_index], global_majority)
            probability = max(float(probabilities[client_id]), 1e-8)
            estimated_reward = 1.0 - (1.0 - reward) / probability
            weights[client_id] *= math.exp(SAVE_ETA * estimated_reward)
            round_metrics.append(
                {
                    "client_id": client_id,
                    "agreement": agreement,
                    "ci": ci,
                    "reward": reward,
                    "estimated_reward": estimated_reward,
                }
            )
        weights /= weights.mean()

        server_lr = server.apply(majority_vote(sign_updates), round_num)
        server.sync_buffers(buffers, sizes)
        with state_path.open("a", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow(
                [
                    round_num,
                    gamma,
                    json.dumps(selected),
                    json.dumps(probabilities.tolist()),
                    json.dumps(weights.tolist()),
                    json.dumps(round_metrics),
                ]
            )
        finalize_round(server.model, loaders, logger, device, cfg, round_num, server_lr, selected)
        if round_num % cfg.plot_every == 0 or round_num == cfg.num_rounds:
            plot_selection_probabilities(probability_history, cfg)
    logger.plot()
    plot_selection_probabilities(probability_history, cfg)


if __name__ == "__main__":
    args = common_parser("CIFAR-10 Non-IID - SAVE-Vote").parse_args()
    run(
        ExperimentConfig(
            method="save_vote",
            seed=args.seed,
            num_rounds=args.rounds,
            device_request=args.device,
            num_workers=args.num_workers,
            # Lower per-round sign step to reduce oscillation, but decay more
            # slowly so that the 220-round cumulative update remains large
            # enough to recover the original ~85% final accuracy.
            sign_server_lr=0.0012,
            sign_server_lr_floor=0.00005,
            sign_server_lr_decay_power=2.0,
        )
    )
