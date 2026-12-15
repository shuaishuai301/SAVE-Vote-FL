"""SignSGD-MV: random-K clients, sign compression, and majority voting."""

import numpy as np

from cifar_common import (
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
    selection_rng = np.random.RandomState(cfg.seed)
    log_round_zero(server.model, loaders, logger, device)

    for round_num in range(1, cfg.num_rounds + 1):
        selected = sorted(
            selection_rng.choice(cfg.num_clients, cfg.num_select, replace=False).tolist()
        )
        state = clone_model_state(server.model)
        sign_updates, sizes, buffers = [], [], []
        for client_id in selected:
            clients[client_id].sync(state)
            _, signs, size = clients[client_id].train_gradient(round_num)
            sign_updates.append(signs)
            sizes.append(size)
            buffers.append(clients[client_id].buffer_state())
        server_lr = server.apply(majority_vote(sign_updates), round_num)
        server.sync_buffers(buffers, sizes)
        finalize_round(server.model, loaders, logger, device, cfg, round_num, server_lr, selected)
    logger.plot()


if __name__ == "__main__":
    args = common_parser("CIFAR-10 Non-IID - SignSGD Majority Vote").parse_args()
    run(
        ExperimentConfig(
            method="signsgd_mv",
            seed=args.seed,
            num_rounds=args.rounds,
            device_request=args.device,
            num_workers=args.num_workers,
            # Preserve useful late-round optimization without restoring the
            # legacy setup's much larger and more oscillatory server steps.
            local_lr_floor_ratio=0.2,
            sign_server_lr=0.0030,
            sign_server_lr_floor=0.0007,
            sign_server_lr_decay_power=3.2,
            server_momentum=0.9,
        )
    )
