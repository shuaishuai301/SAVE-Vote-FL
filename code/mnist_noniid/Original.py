"""Compression No Attack: full participation with sign majority voting."""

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
    clients = [BaseClient(i, datasets[i], cfg, device, attacked=False) for i in range(cfg.num_clients)]
    log_round_zero(server.model, loaders, logger, device)

    selected = list(range(cfg.num_clients))
    for round_num in range(1, cfg.num_rounds + 1):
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
    args = common_parser("MNIST Non-IID - Compression No Attack").parse_args()
    run(
        ExperimentConfig(
            method="original",
            seed=args.seed,
            num_rounds=args.rounds,
            device_request=args.device,
            num_workers=args.num_workers,
            noniid_alpha=args.alpha,
            data_split_seed=args.data_split_seed,
        )
    )
