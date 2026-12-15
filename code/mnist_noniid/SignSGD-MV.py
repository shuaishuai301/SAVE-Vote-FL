"""SignSGD-MV: random-K clients, sign compression, and majority voting."""

import numpy as np

from mnist_common import (
    BaseClient,
    ExperimentConfig,
    SignServer,
    clone_model_state,
    common_parser,
    finalize_round,
    initialize_experiment,
    log_round_zero,
    majority_vote,
)


def run(cfg):
    device, datasets, loaders, logger = initialize_experiment(cfg)
    server = SignServer(cfg, device)
    clients = [
        BaseClient(i, datasets[i], cfg, device, attacked=i in cfg.poisoned_client_ids)
        for i in range(cfg.num_clients)
    ]
    log_round_zero(server.model, loaders, logger, device)

    for round_num in range(1, cfg.num_rounds + 1):
        selected = sorted(
            np.random.choice(cfg.num_clients, cfg.num_select, replace=False).tolist()
        )
        state = clone_model_state(server.model)
        sign_updates = []
        for client_id in selected:
            clients[client_id].sync(state)
            _, signs, _ = clients[client_id].train_gradient(round_num)
            sign_updates.append(signs)
        server_lr = server.apply(majority_vote(sign_updates), round_num)
        finalize_round(server.model, loaders, logger, device, cfg, round_num, server_lr, selected)
    logger.plot()


if __name__ == "__main__":
    args = common_parser("MNIST Non-IID - SignSGD Majority Vote").parse_args()
    run(
        ExperimentConfig(
            method="signsgd_mv",
            seed=args.seed,
            num_rounds=args.rounds,
            device_request=args.device,
            num_workers=args.num_workers,
            noniid_alpha=args.alpha,
            data_split_seed=args.data_split_seed,
            sign_server_decay_start_round=230,
            sign_server_post_drop_lr=0.00005,
            sign_server_lr_floor=0.00001,
        )
    )
