"""Scalar SignSGD-FD: uniform sampling and client-level LLR sign decoding."""

import csv
import json
from pathlib import Path

import numpy as np

from mnist_common import (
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


def llr_weight(agreement):
    agreement = float(np.clip(agreement, LLR_EPSILON, 1.0 - LLR_EPSILON))
    return float(np.log(agreement / (1.0 - agreement)))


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
            ]
        )

    log_round_zero(server.model, loaders, logger, device)
    for round_num in range(1, cfg.num_rounds + 1):
        selected = select_clients(selection_rng, cfg)
        aggregation_weights = [float(client_weights[client_id]) for client_id in selected]
        state = clone_model_state(server.model)
        sign_updates = []
        for client_id in selected:
            clients[client_id].sync(state)
            _, signs, _ = clients[client_id].train_gradient(round_num)
            sign_updates.append(signs)

        weighted_majority = majority_vote(sign_updates, aggregation_weights)
        majority_flat = flatten_tensor_dict(weighted_majority)
        round_agreements = []
        for local_index, client_id in enumerate(selected):
            client_flat = flatten_tensor_dict(sign_updates[local_index])
            agreement = client_flat.eq(majority_flat).float().mean().item()
            round_agreements.append(agreement)
            agreement_histories[client_id].append(agreement)
            historical_agreement[client_id] = float(
                np.mean(agreement_histories[client_id])
            )
            client_weights[client_id] = llr_weight(historical_agreement[client_id])

        server_lr = server.apply(weighted_majority, round_num)
        with state_path.open("a", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow(
                [
                    round_num,
                    json.dumps(selected),
                    json.dumps(aggregation_weights),
                    json.dumps(round_agreements),
                    json.dumps(historical_agreement),
                    json.dumps(client_weights.tolist()),
                ]
            )
        finalize_round(server.model, loaders, logger, device, cfg, round_num, server_lr, selected)
    logger.plot()


if __name__ == "__main__":
    args = common_parser("MNIST Non-IID - SignSGD-FD").parse_args()
    run(
        ExperimentConfig(
            method="signsgd_fd",
            seed=args.seed,
            num_rounds=args.rounds,
            device_request=args.device,
            num_workers=args.num_workers,
            noniid_alpha=args.alpha,
            data_split_seed=args.data_split_seed,
            sign_server_decay_start_round=320,
            sign_server_post_drop_lr=0.00005,
            sign_server_lr_floor=0.00001,
        )
    )
