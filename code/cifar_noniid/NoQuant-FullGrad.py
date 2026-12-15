"""No compression under attack: full-precision weighted model-delta aggregation."""

from cifar_common import (
    BaseClient,
    DeltaServer,
    ExperimentConfig,
    clone_model_state,
    common_parser,
    finalize_round,
    initialize_experiment,
    log_round_zero,
    weighted_average,
)


def run(cfg):
    device, datasets, loaders, logger = initialize_experiment(cfg)
    server = DeltaServer(cfg, device)
    clients = [
        BaseClient(i, datasets[i], cfg, device, attacked=i in cfg.poisoned_client_ids)
        for i in range(cfg.num_clients)
    ]
    log_round_zero(server.model, loaders, logger, device)

    selected = list(range(cfg.num_clients))
    for round_num in range(1, cfg.num_rounds + 1):
        state = clone_model_state(server.model)
        deltas, sizes, buffers = [], [], []
        for client_id in selected:
            clients[client_id].sync(state)
            delta, size = clients[client_id].train_delta(round_num)
            deltas.append(delta)
            sizes.append(size)
            buffers.append(clients[client_id].buffer_state())
        server_lr = server.apply(weighted_average(deltas, sizes), round_num)
        server.sync_buffers(buffers, sizes)
        finalize_round(server.model, loaders, logger, device, cfg, round_num, server_lr, selected)
    logger.plot()


if __name__ == "__main__":
    args = common_parser("CIFAR-10 Non-IID - NoQuant FullGrad under attack").parse_args()
    run(
        ExperimentConfig(
            method="noquant_fullgrad",
            seed=args.seed,
            num_rounds=args.rounds,
            device_request=args.device,
            num_workers=args.num_workers,
            local_lr=0.05,
            lr_decay_power=1.0,
            local_lr_floor_ratio=0.0,
            delta_server_lr=0.6,
            delta_server_lr_decay_power=1.0,
            delta_server_lr_floor_ratio=0.1,
            server_momentum=0.0,
        )
    )
