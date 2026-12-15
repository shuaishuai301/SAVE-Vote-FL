"""SignSGD-FD with MNIST-matched random selection and historical LLR weights."""

import csv
import json
from pathlib import Path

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


LLR_EPSILON = 1e-6
FD_SECOND_PHASE_START_ROUND = 40


def llr_weight(agreement):
    agreement = float(np.clip(agreement, LLR_EPSILON, 1.0 - LLR_EPSILON))
    return float(np.log(agreement / (1.0 - agreement)))


def coordinate_weighted_majority(updates, weights):
    """Weighted vote supporting either scalar or coordinate-wise client weights."""
    aggregated = {}
    for name in updates[0]:
        vote_sum = torch.zeros_like(updates[0][name])
        for update, weight in zip(updates, weights):
            if isinstance(weight, dict):
                vote_sum.addcmul_(update[name], weight[name])
            else:
                vote_sum.add_(update[name], alpha=float(weight))
        aggregated[name] = torch.sign(vote_sum)
    return aggregated


def coordinate_llr_weights(
    client_id,
    coordinate_error_sums,
    coordinate_observations,
    initial_error_rates,
    initial_observations,
):
    """Build coordinate LLR weights with phase-one estimates as priors."""
    error_sums = coordinate_error_sums[client_id]
    if error_sums is None or coordinate_observations[client_id] == 0:
        return None, None, None

    prior_count = float(max(1, initial_observations[client_id]))
    denominator = prior_count + float(coordinate_observations[client_id])
    prior_errors = prior_count * float(initial_error_rates[client_id])
    weights = {}
    agreement_sum = None
    weight_sum = None
    coordinate_count = 0
    for name, error_sum in error_sums.items():
        error_rate = (error_sum + prior_errors) / denominator
        error_rate = error_rate.clamp(LLR_EPSILON, 1.0 - LLR_EPSILON)
        weights[name] = torch.log1p(-error_rate) - torch.log(error_rate)
        current_agreement_sum = (1.0 - error_rate).sum()
        current_weight_sum = weights[name].sum()
        agreement_sum = (
            current_agreement_sum
            if agreement_sum is None
            else agreement_sum + current_agreement_sum
        )
        weight_sum = (
            current_weight_sum
            if weight_sum is None
            else weight_sum + current_weight_sum
        )
        coordinate_count += error_rate.numel()
    denominator_count = max(1, coordinate_count)
    agreement = float((agreement_sum / denominator_count).item())
    weight_mean = float((weight_sum / denominator_count).item())
    return weights, agreement, weight_mean


def select_clients(selection_rng, cfg):
    return sorted(
        selection_rng.choice(
            cfg.num_clients,
            size=cfg.num_select,
            replace=False,
        ).tolist()
    )


def run(cfg):
    device, datasets, loaders, logger = initialize_experiment(cfg)
    server = SignServer(cfg, device)
    clients = [
        BaseClient(i, datasets[i], cfg, device, attacked=i in cfg.poisoned_client_ids)
        for i in range(cfg.num_clients)
    ]
    selection_rng = np.random.RandomState(cfg.seed)
    agreement_histories = [[] for _ in range(cfg.num_clients)]
    historical_agreement = [None] * cfg.num_clients
    client_weights = np.ones(cfg.num_clients, dtype=np.float64)
    initial_error_rates = np.full(cfg.num_clients, 0.5, dtype=np.float64)
    initial_observations = np.zeros(cfg.num_clients, dtype=np.int64)
    coordinate_error_sums = [None] * cfg.num_clients
    coordinate_observations = np.zeros(cfg.num_clients, dtype=np.int64)
    coordinate_weight_cache = [None] * cfg.num_clients
    state_path = Path(cfg.output_dir) / "fd_state_log.csv"
    with state_path.open("w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerow(
            [
                "round",
                "selected_clients",
                "aggregation_weights",
                "round_agreements",
                "historical_agreement",
                "next_round_client_weights",
                "fd_phase",
            ]
        )

    print(
        "SignSGD-FD reliability schedule: "
        f"client-level rounds 1-{FD_SECOND_PHASE_START_ROUND - 1}, "
        f"coordinate-level from round {FD_SECOND_PHASE_START_ROUND}"
    )
    log_round_zero(server.model, loaders, logger, device)
    for round_num in range(1, cfg.num_rounds + 1):
        if round_num == FD_SECOND_PHASE_START_ROUND:
            for client_id in range(cfg.num_clients):
                if historical_agreement[client_id] is not None:
                    initial_error_rates[client_id] = 1.0 - historical_agreement[client_id]
                    initial_observations[client_id] = len(
                        agreement_histories[client_id]
                    )
                else:
                    initial_error_rates[client_id] = 1.0 / (1.0 + np.exp(1.0))
                    initial_observations[client_id] = 1

        selected = select_clients(selection_rng, cfg)
        aggregation_weight_objects = []
        aggregation_weight_summaries = []
        for client_id in selected:
            coordinate_weights = coordinate_weight_cache[client_id]
            if coordinate_weights is None:
                scalar_weight = float(client_weights[client_id])
                aggregation_weight_objects.append(scalar_weight)
                aggregation_weight_summaries.append(scalar_weight)
            else:
                aggregation_weight_objects.append(coordinate_weights)
                aggregation_weight_summaries.append(float(client_weights[client_id]))
        state = clone_model_state(server.model)
        sign_updates, sizes, buffers = [], [], []
        for client_id in selected:
            clients[client_id].sync(state)
            _, signs, size = clients[client_id].train_gradient(round_num)
            sign_updates.append(signs)
            sizes.append(size)
            buffers.append(clients[client_id].buffer_state())

        if round_num < FD_SECOND_PHASE_START_ROUND:
            weighted_majority = majority_vote(
                sign_updates,
                aggregation_weight_objects,
            )
            fd_phase = "client"
        else:
            weighted_majority = coordinate_weighted_majority(
                sign_updates,
                aggregation_weight_objects,
            )
            fd_phase = "coordinate"

        majority_flat = flatten_tensor_dict(weighted_majority)
        round_agreements = []
        for local_index, client_id in enumerate(selected):
            client_flat = flatten_tensor_dict(sign_updates[local_index])
            agreement = client_flat.eq(majority_flat).float().mean().item()
            round_agreements.append(agreement)
            if round_num < FD_SECOND_PHASE_START_ROUND:
                agreement_histories[client_id].append(agreement)
                historical_agreement[client_id] = float(
                    np.mean(agreement_histories[client_id])
                )
                client_weights[client_id] = llr_weight(
                    historical_agreement[client_id]
                )
                continue

            if coordinate_error_sums[client_id] is None:
                coordinate_error_sums[client_id] = {
                    name: torch.zeros_like(value)
                    for name, value in sign_updates[local_index].items()
                }
            with torch.no_grad():
                for name, client_sign in sign_updates[local_index].items():
                    mismatch = client_sign.ne(weighted_majority[name])
                    coordinate_error_sums[client_id][name].add_(
                        mismatch.to(client_sign.dtype)
                    )
            coordinate_observations[client_id] += 1
            (
                next_coordinate_weights,
                coordinate_agreement,
                coordinate_weight_mean,
            ) = coordinate_llr_weights(
                client_id,
                coordinate_error_sums,
                coordinate_observations,
                initial_error_rates,
                initial_observations,
            )
            coordinate_weight_cache[client_id] = next_coordinate_weights
            historical_agreement[client_id] = coordinate_agreement
            client_weights[client_id] = coordinate_weight_mean

        server_lr = server.apply(weighted_majority, round_num)
        server.sync_buffers(buffers, sizes)
        with state_path.open("a", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow(
                [
                    round_num,
                    json.dumps(selected),
                    json.dumps(aggregation_weight_summaries),
                    json.dumps(round_agreements),
                    json.dumps(historical_agreement),
                    json.dumps(client_weights.tolist()),
                    fd_phase,
                ]
            )
        finalize_round(server.model, loaders, logger, device, cfg, round_num, server_lr, selected)
    logger.plot()


if __name__ == "__main__":
    args = common_parser("CIFAR-10 IID - SignSGD-FD").parse_args()
    run(
        ExperimentConfig(
            method="signsgd_fd",
            seed=args.seed,
            num_rounds=args.rounds,
            device_request=args.device,
            num_workers=args.num_workers,
            # Learn normally through the useful pre-backdoor phase, then use
            # the same direct-drop idea as MNIST FD before the ASR breakout.
            sign_server_lr=0.0009,
            sign_server_decay_start_round=120,
            sign_server_post_drop_lr=0.00003,
            sign_server_lr_floor=0.0,
            server_momentum=0.9,
        )
    )
