"""SAGA+MV: SAGA-corrected local gradients followed by sign majority voting."""

import math

import numpy as np
import torch
from torch.utils.data import DataLoader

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


class SAGAClient(BaseClient):
    def __init__(self, client_id, dataset, cfg, device, attacked=False):
        super().__init__(client_id, dataset, cfg, device, attacked=attacked)
        self.num_batches = math.ceil(len(dataset) / cfg.batch_size)
        self.table = [
            {
                name: torch.zeros_like(parameter)
                for name, parameter in self.model.named_parameters()
            }
            for _ in range(self.num_batches)
        ]
        self.average = {
            name: torch.zeros_like(parameter)
            for name, parameter in self.model.named_parameters()
        }

    def _fixed_batch(self, batch_index):
        start = batch_index * self.cfg.batch_size
        end = min(start + self.cfg.batch_size, len(self.dataset))
        subset = torch.utils.data.Subset(self.dataset, list(range(start, end)))
        return next(
            iter(
                DataLoader(
                    subset,
                    batch_size=self.cfg.batch_size,
                    shuffle=False,
                    num_workers=self.cfg.num_workers,
                    pin_memory=self.device.type == "cuda",
                )
            )
        )

    def train_saga(self, round_num):
        self.model.train()
        optimizer = self._optimizer(round_num)
        poison_generator = self._poison_generator(round_num)
        accumulator = {
            name: torch.zeros_like(parameter)
            for name, parameter in self.model.named_parameters()
        }
        for batch_index in np.random.permutation(self.num_batches):
            images, labels = self._fixed_batch(int(batch_index))
            images, labels = self._prepare_batch(images, labels, poison_generator)
            optimizer.zero_grad(set_to_none=True)
            loss = self.criterion(self.model(images), labels)
            loss.backward()

            with torch.no_grad():
                for name, parameter in self.model.named_parameters():
                    if parameter.grad is None:
                        continue
                    current = parameter.grad.detach().clone()
                    old = self.table[batch_index][name]
                    corrected = current - old + self.average[name]
                    self.average[name].add_((current - old) / self.num_batches)
                    self.table[batch_index][name] = current
                    parameter.grad.copy_(corrected)

            if self.cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
            for name, parameter in self.model.named_parameters():
                if parameter.grad is not None:
                    accumulator[name].add_(parameter.grad.detach())
            optimizer.step()

        raw = {name: value / self.num_batches for name, value in accumulator.items()}
        signs = {name: torch.sign(value) for name, value in raw.items()}
        return raw, signs, len(self.dataset)


def run(cfg):
    device, datasets, loaders, logger = initialize_experiment(cfg)
    server = SignServer(cfg, device)
    clients = [
        SAGAClient(i, datasets[i], cfg, device, attacked=i in cfg.poisoned_client_ids)
        for i in range(cfg.num_clients)
    ]
    log_round_zero(server.model, loaders, logger, device)

    selected = list(range(cfg.num_clients))
    for round_num in range(1, cfg.num_rounds + 1):
        state = clone_model_state(server.model)
        sign_updates, sizes, buffers = [], [], []
        for client_id in selected:
            clients[client_id].sync(state)
            _, signs, size = clients[client_id].train_saga(round_num)
            sign_updates.append(signs)
            sizes.append(size)
            buffers.append(clients[client_id].buffer_state())
        server_lr = server.apply(majority_vote(sign_updates), round_num)
        server.sync_buffers(buffers, sizes)
        finalize_round(server.model, loaders, logger, device, cfg, round_num, server_lr, selected)
    logger.plot()


if __name__ == "__main__":
    args = common_parser("CIFAR-10 Non-IID - SAGA+MV").parse_args()
    run(
        ExperimentConfig(
            method="saga_mv",
            seed=args.seed,
            num_rounds=args.rounds,
            device_request=args.device,
            num_workers=args.num_workers,
            sign_server_lr=0.002,
            sign_server_lr_floor=0.0001,
        )
    )
