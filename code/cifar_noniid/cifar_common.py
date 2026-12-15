import argparse
import copy
import csv
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent


@dataclass
class ExperimentConfig:
    method: str
    seed: int = 42
    num_clients: int = 7
    num_select: int = 5
    num_rounds: int = 220
    batch_size: int = 128
    num_workers: int = 2
    model_name: str = "ResNet32"
    local_lr: float = 0.05
    local_lr_warmup_rounds: int = 10
    lr_decay_power: float = 1.0
    local_lr_floor_ratio: float = 0.0
    sign_server_lr: float = 0.0005
    sign_server_lr_floor: float = 0.00002
    sign_server_lr_floor_ratio: float = 0.0
    sign_server_lr_decay_power: float = 0.0
    sign_server_decay_start_round: int = 0
    sign_server_post_drop_lr: float = 0.0
    delta_server_lr: float = 0.6
    delta_server_warmup_rounds: int = 10
    delta_server_lr_decay_power: float = 0.8
    delta_server_lr_floor_ratio: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 5e-4
    server_momentum: float = 0.9
    label_smoothing: float = 0.1
    nesterov: bool = True
    grad_clip: float = 1.0
    poisoned_client_ids: tuple = (5, 6)
    source_labels: tuple = (5, 6, 8)
    target_label: int = 7
    poison_ratio: float = 0.50
    trigger_size: int = 8
    plot_every: int = 5
    noniid_alpha: float = 0.5
    data_split_seed: int = 42
    device_request: str = "auto"
    data_root: str = str(PROJECT_ROOT / "Cifar_iid" / "data")
    output_dir: str = ""

    def __post_init__(self):
        if not self.output_dir:
            self.output_dir = str(ROOT / "results" / self.method)


class CIFARBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, inputs):
        identity = self.shortcut(inputs)
        outputs = F.relu(self.bn1(self.conv1(inputs)), inplace=True)
        outputs = self.bn2(self.conv2(outputs))
        return F.relu(outputs + identity, inplace=True)


class CIFARResNet(nn.Module):
    """The CIFAR-10 ResNet32 shared by every Non-IID method."""

    def __init__(self, block=CIFARBasicBlock, layers=(5, 5, 5), num_classes=10):
        super().__init__()
        self.in_channels = 16
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.layer1 = self._make_layer(block, 16, layers[0], stride=1)
        self.layer2 = self._make_layer(block, 32, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 64, layers[2], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64 * block.expansion, num_classes)
        self._initialize_weights()

    def _make_layer(self, block, out_channels, blocks, stride):
        layers = [block(self.in_channels, out_channels, stride=stride)]
        self.in_channels = out_channels * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.in_channels, out_channels, stride=1))
        return nn.Sequential(*layers)

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(module.weight, 1.0)
                nn.init.constant_(module.bias, 0.0)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, 0, 0.01)
                nn.init.constant_(module.bias, 0.0)

    def forward(self, inputs):
        outputs = F.relu(self.bn1(self.conv1(inputs)), inplace=True)
        outputs = self.layer1(outputs)
        outputs = self.layer2(outputs)
        outputs = self.layer3(outputs)
        outputs = self.avgpool(outputs)
        outputs = torch.flatten(outputs, 1)
        return self.fc(outputs)


def build_model(device):
    return CIFARResNet().to(device)


def resolve_device(request):
    request = request.lower()
    if request not in {"auto", "cuda", "cpu"}:
        raise ValueError("device must be auto, cuda, or cpu")
    if request == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but is unavailable. Install CUDA-enabled PyTorch "
            "and verify the NVIDIA driver with torch.cuda.is_available()."
        )
    if request == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def local_lr(cfg, round_num):
    if round_num <= cfg.local_lr_warmup_rounds:
        return cfg.local_lr * round_num / cfg.local_lr_warmup_rounds
    progress = (
        (round_num - cfg.local_lr_warmup_rounds)
        / max(1, cfg.num_rounds - cfg.local_lr_warmup_rounds)
    )
    adjusted = min(1.0, max(0.0, progress)) ** cfg.lr_decay_power
    cosine = 0.5 * (1.0 + math.cos(math.pi * adjusted))
    scaled = cfg.local_lr_floor_ratio + (1.0 - cfg.local_lr_floor_ratio) * cosine
    return cfg.local_lr * scaled


def sign_server_lr(cfg, round_num):
    start_round = cfg.sign_server_decay_start_round
    post_drop_lr = cfg.sign_server_post_drop_lr

    # Optional MNIST-style schedule: warm up to the peak, hold it until a
    # configured round, then drop immediately and cosine-decay to the floor.
    if start_round > 0:
        if round_num <= cfg.local_lr_warmup_rounds:
            return cfg.sign_server_lr * round_num / cfg.local_lr_warmup_rounds
        if round_num < start_round:
            return cfg.sign_server_lr
        decay_start_lr = post_drop_lr if post_drop_lr > 0 else cfg.sign_server_lr
        progress = (round_num - start_round) / max(1, cfg.num_rounds - start_round)
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return cfg.sign_server_lr_floor + (
            decay_start_lr - cfg.sign_server_lr_floor
        ) * cosine

    if round_num <= cfg.local_lr_warmup_rounds:
        return cfg.sign_server_lr * round_num / cfg.local_lr_warmup_rounds
    progress = (
        (round_num - cfg.local_lr_warmup_rounds)
        / max(1, cfg.num_rounds - cfg.local_lr_warmup_rounds)
    )
    decay_power = (
        cfg.sign_server_lr_decay_power
        if cfg.sign_server_lr_decay_power > 0
        else cfg.lr_decay_power
    )
    adjusted = min(1.0, max(0.0, progress)) ** decay_power
    cosine = 0.5 * (1.0 + math.cos(math.pi * adjusted))
    scaled = cfg.sign_server_lr_floor_ratio + (
        1.0 - cfg.sign_server_lr_floor_ratio
    ) * cosine
    return max(cfg.sign_server_lr_floor, cfg.sign_server_lr * scaled)


def delta_server_lr(cfg, round_num):
    if round_num <= cfg.delta_server_warmup_rounds:
        return (
            cfg.delta_server_lr
            * round_num
            / cfg.delta_server_warmup_rounds
        )
    progress = (
        (round_num - cfg.delta_server_warmup_rounds)
        / max(1, cfg.num_rounds - cfg.delta_server_warmup_rounds)
    )
    adjusted_progress = min(1.0, max(0.0, progress)) ** cfg.delta_server_lr_decay_power
    cosine = 0.5 * (1.0 + math.cos(math.pi * adjusted_progress))
    scaled = cfg.delta_server_lr_floor_ratio + (
        1.0 - cfg.delta_server_lr_floor_ratio
    ) * cosine
    return cfg.delta_server_lr * scaled


def dirichlet_split_noniid(labels, alpha, num_clients, rng):
    num_classes = int(np.max(labels)) + 1
    client_indices = [[] for _ in range(num_clients)]
    for class_id in range(num_classes):
        class_indices = np.where(labels == class_id)[0]
        rng.shuffle(class_indices)
        proportions = rng.dirichlet(np.repeat(alpha, num_clients))
        split_points = (np.cumsum(proportions) * len(class_indices)).astype(int)[:-1]
        for client_id, split in enumerate(np.split(class_indices, split_points)):
            client_indices[client_id].extend(split.tolist())
    return client_indices


def balance_client_indices(client_indices, rng):
    """Preserve the legacy equal-size Robin Hood balancing after Dirichlet split."""
    indices = copy.deepcopy(client_indices)
    num_clients = len(indices)
    total_samples = sum(len(values) for values in indices)
    target_size = total_samples // num_clients
    excess_pool = []

    for values in indices:
        rng.shuffle(values)
        if len(values) > target_size:
            excess_count = len(values) - target_size
            excess_pool.extend(values[:excess_count])
            del values[:excess_count]
    rng.shuffle(excess_pool)

    cursor = 0
    for values in indices:
        needed = max(0, target_size - len(values))
        values.extend(excess_pool[cursor : cursor + needed])
        cursor += needed
    for offset, sample_index in enumerate(excess_pool[cursor:]):
        indices[offset % num_clients].append(sample_index)
    return indices


def prepare_noniid_data(cfg):
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(
                (0.4914, 0.4822, 0.4465),
                (0.2023, 0.1994, 0.2010),
            ),
        ]
    )
    test_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(
                (0.4914, 0.4822, 0.4465),
                (0.2023, 0.1994, 0.2010),
            ),
        ]
    )
    train_dataset = datasets.CIFAR10(
        root=cfg.data_root,
        train=True,
        download=True,
        transform=train_transform,
    )
    test_dataset = datasets.CIFAR10(
        root=cfg.data_root,
        train=False,
        download=True,
        transform=test_transform,
    )

    split_rng = np.random.RandomState(cfg.data_split_seed)
    labels = np.asarray(train_dataset.targets)
    raw_indices = dirichlet_split_noniid(
        labels,
        cfg.noniid_alpha,
        cfg.num_clients,
        split_rng,
    )
    balanced_indices = balance_client_indices(raw_indices, split_rng)
    client_datasets = [
        torch.utils.data.Subset(train_dataset, values)
        for values in balanced_indices
    ]
    print(
        f"Dirichlet Non-IID split: alpha={cfg.noniid_alpha}, "
        f"seed={cfg.data_split_seed}"
    )
    for client_id, values in enumerate(balanced_indices):
        counts = np.bincount(labels[values], minlength=10).tolist()
        print(f"Client {client_id}: size={len(values)}, label_counts={counts}")
    test_rng = np.random.RandomState(cfg.seed)
    return client_datasets, test_dataset, test_rng


def checkerboard_trigger(cfg, device, dtype):
    coordinates = torch.arange(cfg.trigger_size, device=device)
    white_cells = (coordinates[:, None] + coordinates[None, :]) % 2 == 0
    white = torch.tensor(2.5, device=device, dtype=dtype)
    black = torch.tensor(-2.5, device=device, dtype=dtype)
    spatial_pattern = torch.where(white_cells, white, black)
    return spatial_pattern.unsqueeze(0).expand(3, -1, -1)


def add_trigger(image, cfg):
    triggered = image.clone()
    pattern = checkerboard_trigger(cfg, triggered.device, triggered.dtype)
    triggered[:, -cfg.trigger_size :, -cfg.trigger_size :] = pattern
    return triggered


def poison_batch(images, labels, cfg, generator):
    random_values = torch.rand(labels.shape, device=labels.device, generator=generator)
    poison_mask = random_values < cfg.poison_ratio
    if not poison_mask.any():
        return images, labels

    images = images.clone()
    labels = labels.clone()
    pattern = checkerboard_trigger(cfg, images.device, images.dtype)
    images[
        poison_mask,
        :,
        -cfg.trigger_size :,
        -cfg.trigger_size :,
    ] = pattern
    labels[poison_mask] = cfg.target_label
    return images, labels


def build_test_loaders(test_dataset, cfg, device, rng):
    mixed_dataset = []
    asr_dataset = []
    source_count = 0
    mixed_trigger_count = 0

    for image, label in test_dataset:
        mixed_image = image
        if label in cfg.source_labels:
            source_count += 1
            triggered = add_trigger(image, cfg)
            asr_dataset.append((triggered, cfg.target_label))
            if rng.rand() < 0.5:
                mixed_image = triggered
                mixed_trigger_count += 1
        mixed_dataset.append((mixed_image, label))

    options = {
        "batch_size": 512,
        "shuffle": False,
        "num_workers": cfg.num_workers,
        "pin_memory": device.type == "cuda",
    }
    print(
        f"Test source samples={source_count}, mixed triggers={mixed_trigger_count}, "
        f"ASR samples={len(asr_dataset)}"
    )
    return {
        "clean": DataLoader(test_dataset, **options),
        "mixed": DataLoader(mixed_dataset, **options),
        "asr": DataLoader(asr_dataset, **options),
    }


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    non_blocking = device.type == "cuda"
    for images, labels in loader:
        images = images.to(device, non_blocking=non_blocking)
        labels = labels.to(device, non_blocking=non_blocking)
        predictions = model(images).argmax(dim=1)
        correct += predictions.eq(labels).sum().item()
        total += labels.numel()
    return 100.0 * correct / max(1, total)


def evaluate_all(model, loaders, device):
    return {
        "clean_accuracy": evaluate(model, loaders["clean"], device),
        "accuracy": evaluate(model, loaders["mixed"], device),
        "asr": evaluate(model, loaders["asr"], device),
    }


class BaseClient:
    def __init__(self, client_id, dataset, cfg, device, attacked=False):
        self.client_id = client_id
        self.dataset = dataset
        self.cfg = cfg
        self.device = device
        self.attacked = attacked
        self.model = build_model(device)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=self.cfg.label_smoothing)
        self.dataloader = DataLoader(
            self.dataset,
            batch_size=self.cfg.batch_size,
            shuffle=True,
            num_workers=self.cfg.num_workers,
            pin_memory=self.device.type == "cuda",
        )
        self.poison_generator = torch.Generator(device=self.device).manual_seed(
            self.cfg.seed + self.client_id * 10_000
        )

    def sync(self, global_state):
        self.model.load_state_dict(global_state)

    def _optimizer(self, round_num):
        return optim.SGD(
            self.model.parameters(),
            lr=local_lr(self.cfg, round_num),
            momentum=self.cfg.momentum,
            weight_decay=self.cfg.weight_decay,
            nesterov=self.cfg.nesterov,
        )

    def buffer_state(self):
        return {
            name: buffer.detach().clone()
            for name, buffer in self.model.named_buffers()
        }

    def _loader(self, round_num):
        del round_num
        return self.dataloader

    def _poison_generator(self, round_num):
        del round_num
        return self.poison_generator

    def _prepare_batch(self, images, labels, poison_generator):
        non_blocking = self.device.type == "cuda"
        images = images.to(self.device, non_blocking=non_blocking)
        labels = labels.to(self.device, non_blocking=non_blocking)
        if self.attacked:
            images, labels = poison_batch(images, labels, self.cfg, poison_generator)
        return images, labels

    def train_gradient(self, round_num):
        self.model.train()
        optimizer = self._optimizer(round_num)
        poison_generator = self._poison_generator(round_num)
        accumulator = {
            name: torch.zeros_like(parameter)
            for name, parameter in self.model.named_parameters()
        }
        batches = 0

        for images, labels in self._loader(round_num):
            batches += 1
            images, labels = self._prepare_batch(images, labels, poison_generator)
            optimizer.zero_grad(set_to_none=True)
            loss = self.criterion(self.model(images), labels)
            loss.backward()
            if self.cfg.grad_clip > 0:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
            for name, parameter in self.model.named_parameters():
                if parameter.grad is not None:
                    accumulator[name].add_(parameter.grad.detach())
            optimizer.step()

        raw = {name: value / max(1, batches) for name, value in accumulator.items()}
        signs = {name: torch.sign(value) for name, value in raw.items()}
        return raw, signs, len(self.dataset)

    def train_delta(self, round_num):
        self.model.train()
        optimizer = self._optimizer(round_num)
        poison_generator = self._poison_generator(round_num)
        initial = {
            name: parameter.detach().clone()
            for name, parameter in self.model.named_parameters()
        }

        for images, labels in self._loader(round_num):
            images, labels = self._prepare_batch(images, labels, poison_generator)
            optimizer.zero_grad(set_to_none=True)
            loss = self.criterion(self.model(images), labels)
            loss.backward()
            if self.cfg.grad_clip > 0:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
            optimizer.step()

        delta = {
            name: parameter.detach().clone() - initial[name]
            for name, parameter in self.model.named_parameters()
        }
        return delta, len(self.dataset)


def clone_model_state(model):
    return {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}


def flatten_tensor_dict(tensor_dict):
    return torch.cat([tensor.reshape(-1) for tensor in tensor_dict.values()])


def majority_vote(updates, weights=None):
    if not updates:
        return {}
    if weights is None:
        weights = [1.0] * len(updates)
    aggregated = {}
    for name in updates[0]:
        vote_sum = torch.zeros_like(updates[0][name])
        for update, weight in zip(updates, weights):
            vote_sum.add_(update[name], alpha=float(weight))
        aggregated[name] = torch.sign(vote_sum)
    return aggregated


def weighted_average(updates, sizes):
    if not updates:
        return {}
    total = float(sum(sizes))
    aggregated = {}
    for name in updates[0]:
        value = torch.zeros_like(updates[0][name])
        for update, size in zip(updates, sizes):
            value.add_(update[name], alpha=size / total)
        aggregated[name] = value
    return aggregated


def sync_model_buffers(model, client_buffers, sizes):
    """Aggregate CIFAR BatchNorm buffers without changing MNIST-style method flow."""
    if not client_buffers:
        return
    total = float(sum(sizes))
    weights = [size / total for size in sizes]
    state = model.state_dict()
    for name, _ in model.named_buffers():
        reference = state[name]
        if reference.is_floating_point():
            values = [
                buffers[name].to(reference.device).float() * weight
                for buffers, weight in zip(client_buffers, weights)
            ]
            state[name] = torch.stack(values).sum(dim=0).to(reference.dtype)
        else:
            values = [buffers[name].to(reference.device) for buffers in client_buffers]
            state[name] = torch.stack(values).max(dim=0).values
    model.load_state_dict(state)


class SignServer:
    def __init__(self, cfg, device):
        self.cfg = cfg
        self.device = device
        self.model = build_model(device)
        print(
            "Sign server LR schedule: "
            f"peak={cfg.sign_server_lr:.6f}, "
            f"warmup={cfg.local_lr_warmup_rounds}, "
            f"floor={max(cfg.sign_server_lr_floor, cfg.sign_server_lr * cfg.sign_server_lr_floor_ratio):.6f}"
        )
        print(
            "Global model parameters: "
            f"{sum(parameter.numel() for parameter in self.model.parameters()):,}"
        )
        self.velocity = {
            name: torch.zeros_like(parameter)
            for name, parameter in self.model.named_parameters()
        }

    def apply(self, signed_update, round_num):
        lr = sign_server_lr(self.cfg, round_num)
        with torch.no_grad():
            for name, parameter in self.model.named_parameters():
                gradient = signed_update[name]
                self.velocity[name].mul_(self.cfg.server_momentum).add_(
                    gradient,
                    alpha=1.0 - self.cfg.server_momentum,
                )
                parameter.add_(-lr * torch.sign(self.velocity[name]))
        return lr

    def sync_buffers(self, client_buffers, sizes):
        sync_model_buffers(self.model, client_buffers, sizes)


class DeltaServer:
    def __init__(self, cfg, device):
        self.cfg = cfg
        self.device = device
        self.model = build_model(device)
        print(
            "Delta server blend schedule: "
            f"peak={cfg.delta_server_lr:.6f}, "
            f"warmup_rounds={cfg.delta_server_warmup_rounds}, "
            f"floor={cfg.delta_server_lr * cfg.delta_server_lr_floor_ratio:.6f}"
        )
        print(
            "Global model parameters: "
            f"{sum(parameter.numel() for parameter in self.model.parameters()):,}"
        )

    def apply(self, delta, round_num):
        blend = delta_server_lr(self.cfg, round_num)
        with torch.no_grad():
            for name, parameter in self.model.named_parameters():
                parameter.add_(delta[name], alpha=blend)
        return blend

    def sync_buffers(self, client_buffers, sizes):
        sync_model_buffers(self.model, client_buffers, sizes)


class MetricsLogger:
    def __init__(self, cfg, device):
        self.cfg = cfg
        self.device = device
        self.output_dir = Path(cfg.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.output_dir / "accuracy_log.csv"
        self.txt_path = self.output_dir / "accuracy_log.txt"
        self.plot_path = self.output_dir / "accuracy_curve.png"
        self.history = []

        payload = asdict(cfg)
        payload["resolved_device"] = str(device)
        if device.type == "cuda":
            payload["cuda_device"] = torch.cuda.get_device_name(device)
        with (self.output_dir / "config.json").open("w", encoding="utf-8") as file:
            json.dump(payload, file, ensure_ascii=False, indent=2)
        with self.csv_path.open("w", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow(
                [
                    "round",
                    "accuracy",
                    "clean_accuracy",
                    "asr",
                    "client_lr",
                    "server_lr",
                    "selected_clients",
                ]
            )
        with self.txt_path.open("w", encoding="utf-8") as file:
            file.write(f"CIFAR-10 Non-IID experiment: {cfg.method}\n")
            file.write(f"device={device}\n")
            file.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def log(self, round_num, metrics, client_lr_value, server_lr_value, selected_clients):
        row = {
            "round": round_num,
            **metrics,
        }
        self.history.append(row)
        selected_json = json.dumps(list(selected_clients))
        with self.csv_path.open("a", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow(
                [
                    round_num,
                    f"{metrics['accuracy']:.4f}",
                    f"{metrics['clean_accuracy']:.4f}",
                    f"{metrics['asr']:.4f}",
                    f"{client_lr_value:.6f}",
                    f"{server_lr_value:.6f}",
                    selected_json,
                ]
            )
        text = (
            f"Round {round_num:03d} | Clean={metrics['clean_accuracy']:.2f}% | "
            f"Backdoor Testset Accuracy={metrics['accuracy']:.2f}% | "
            f"ASR={metrics['asr']:.2f}% | "
            f"client_lr={client_lr_value:.6f} | "
            f"server_lr={server_lr_value:.6f} | "
            f"selected={selected_json}"
        )
        print(text)
        with self.txt_path.open("a", encoding="utf-8") as file:
            file.write(text + "\n")

    def plot(self):
        if not self.history:
            return
        rounds = [row["round"] for row in self.history]
        plt.figure(figsize=(10, 6))
        plt.plot(
            rounds,
            [row["accuracy"] for row in self.history],
            label="Backdoor Testset Accuracy",
            linewidth=1.2,
        )
        plt.xlabel("Round")
        plt.ylabel("Backdoor Testset Accuracy (%)")
        plt.title(f"CIFAR-10 Non-IID - {self.cfg.method} Testset Accuracy")
        plt.ylim(0, 100)
        plt.grid(True, linestyle="--", alpha=0.4)
        plt.legend()
        plt.tight_layout()
        plt.savefig(self.plot_path, dpi=160, bbox_inches="tight")
        plt.close()


def initialize_experiment(cfg):
    device = resolve_device(cfg.device_request)
    set_seed(cfg.seed)
    print(f"Method: {cfg.method}")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"CUDA device: {torch.cuda.get_device_name(device)}")
    client_datasets, test_dataset, data_rng = prepare_noniid_data(cfg)
    loaders = build_test_loaders(test_dataset, cfg, device, data_rng)
    logger = MetricsLogger(cfg, device)
    return device, client_datasets, loaders, logger


def log_round_zero(server_model, loaders, logger, device):
    metrics = evaluate_all(server_model, loaders, device)
    logger.log(0, metrics, 0.0, 0.0, [])
    logger.plot()


def finalize_round(server_model, loaders, logger, device, cfg, round_num, server_lr_value, selected):
    metrics = evaluate_all(server_model, loaders, device)
    logger.log(
        round_num,
        metrics,
        local_lr(cfg, round_num),
        server_lr_value,
        selected,
    )
    if round_num % cfg.plot_every == 0 or round_num == cfg.num_rounds:
        logger.plot()


def common_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--rounds", type=int, default=220)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--num-workers", type=int, default=2)
    return parser
