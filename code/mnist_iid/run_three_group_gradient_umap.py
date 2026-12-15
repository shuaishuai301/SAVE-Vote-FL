"""Train a clean MNIST-IID reference model and run a paired gradient UMAP probe.

The experiment has two deliberately separated stages:

1. Train one clean, full-precision FedAvg reference model (NoQuant-Clean).
2. Freeze one checkpoint and, for every selected client batch, construct three
   paired gradients from exactly the same model state:

      clean     : gradient on the untouched batch;
      backdoor  : poison a fixed fraction of source-label examples and relabel
                  them to the target class;
      gaussian  : clean gradient plus isotropic Gaussian noise whose L2 norm is
                  matched to ||g_backdoor - g_clean|| times ``noise_scale``.

Raw gradients and int8 sign vectors are saved before visualization.  The raw
and sign representations are embedded independently, but each representation
fits one shared PCA + UMAP transform to all three groups.

Typical usage (run from ``Mnist_iid``):

    python -u run_three_group_gradient_umap.py --stage all --device cuda

Train only:

    python -u run_three_group_gradient_umap.py --stage train --device cuda

Probe an existing compatible checkpoint without retraining:

    python -u run_three_group_gradient_umap.py \
        --stage probe --checkpoint results/.../final_model.pt --device cuda

UMAP plotting requires ``umap-learn``.  Training and gradient collection do
not import it until the embedding step.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_ROOT = ROOT / "results" / "three_group_gradient_umap"
DEFAULT_SOURCE_LABELS = (5, 6, 8)
GROUP_ORDER = ("clean", "backdoor", "gaussian")
GROUP_COLORS = {
    "clean": "#4C78A8",
    "backdoor": "#E45756",
    "gaussian": "#9D9D9D",
}


def load_mnist_common():
    """Import project training code lazily so ``--help`` stays lightweight."""
    try:
        import mnist_common
    except Exception as exc:  # pragma: no cover - depends on the runtime env
        raise RuntimeError(
            "Failed to import mnist_common and its PyTorch/torchvision dependencies. "
            "Run this script in the same environment used for MNIST training."
        ) from exc
    return mnist_common


def parse_int_csv(raw: str) -> tuple[int, ...]:
    values: list[int] = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        value = int(token)
        if value not in values:
            values.append(value)
    if not values:
        raise argparse.ArgumentTypeError("at least one integer is required")
    return tuple(values)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def json_ready(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.device):
        return str(value)
    if isinstance(value, tuple):
        return list(value)
    return value


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2, default=json_ready)


def checkpoint_payload(model, cfg, round_num: int) -> dict:
    return {
        "model_state_dict": {
            name: tensor.detach().cpu().clone()
            for name, tensor in model.state_dict().items()
        },
        "method": "noquant_clean",
        "experiment": "three_group_gradient_umap_reference",
        "seed": cfg.seed,
        "round": round_num,
        "num_rounds": cfg.num_rounds,
        "target_label": cfg.target_label,
        "source_labels": list(cfg.source_labels),
        "poison_ratio": cfg.poison_ratio,
        "config": asdict(cfg),
    }


def save_checkpoint(path: Path, model, cfg, round_num: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint_payload(model, cfg, round_num), temporary_path)
    temporary_path.replace(path)
    print(f"Saved checkpoint: {path}")


def train_reference(args) -> Path:
    """Train the clean full-precision FedAvg reference and save checkpoints."""
    common = load_mnist_common()
    training_dir = args.output_root / "reference_training"
    final_path = training_dir / "final_model.pt"
    if final_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Reference checkpoint already exists: {final_path}. "
            "Use --overwrite or --stage probe."
        )

    cfg = common.ExperimentConfig(
        method="three_group_umap_reference",
        seed=args.seed,
        num_rounds=args.rounds,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        poisoned_client_ids=tuple(args.poisoned_client_ids),
        source_labels=tuple(args.source_labels),
        target_label=args.target_label,
        poison_ratio=args.poison_ratio,
        trigger_size=args.trigger_size,
        plot_every=args.plot_every,
        device_request=args.device,
        data_root=str(args.data_root.resolve()),
        output_dir=str(training_dir),
    )

    # initialize_experiment fixes the seed, constructs the IID split and sets
    # up the same logger/evaluation used by NoQuant-Clean.py.
    device, client_datasets, loaders, logger = common.initialize_experiment(cfg)
    server = common.DeltaServer(cfg, device)
    clients = [
        common.BaseClient(
            client_id,
            client_datasets[client_id],
            cfg,
            device,
            attacked=False,
        )
        for client_id in range(cfg.num_clients)
    ]
    selected = list(range(cfg.num_clients))
    save_rounds = set(args.save_rounds)
    save_rounds.add(cfg.num_rounds)

    common.log_round_zero(server.model, loaders, logger, device)
    if 0 in save_rounds:
        save_checkpoint(
            training_dir / "checkpoints" / "round_0000.pt",
            server.model,
            cfg,
            0,
        )

    for round_num in range(1, cfg.num_rounds + 1):
        state = common.clone_model_state(server.model)
        deltas = []
        sizes = []
        for client_id in selected:
            clients[client_id].sync(state)
            delta, size = clients[client_id].train_delta(round_num)
            deltas.append(delta)
            sizes.append(size)
        server_lr = server.apply(common.weighted_average(deltas, sizes), round_num)
        common.finalize_round(
            server.model,
            loaders,
            logger,
            device,
            cfg,
            round_num,
            server_lr,
            selected,
        )
        if round_num in save_rounds:
            save_checkpoint(
                training_dir / "checkpoints" / f"round_{round_num:04d}.pt",
                server.model,
                cfg,
                round_num,
            )

    logger.plot()
    save_checkpoint(final_path, server.model, cfg, cfg.num_rounds)
    return final_path


def load_checkpoint(path: Path, model, device: torch.device) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        payload = torch.load(path, map_location=device, weights_only=True)
    except TypeError:  # PyTorch versions before weights_only was added
        payload = torch.load(path, map_location=device)

    if isinstance(payload, dict) and "model_state_dict" in payload:
        state = payload["model_state_dict"]
        metadata = {
            key: value
            for key, value in payload.items()
            if key != "model_state_dict"
        }
    else:
        state = payload
        metadata = {}
    model.load_state_dict(state, strict=True)
    return metadata


def source_label_mask(labels: torch.Tensor, source_labels: tuple[int, ...]) -> torch.Tensor:
    mask = torch.zeros_like(labels, dtype=torch.bool)
    for label in source_labels:
        mask |= labels.eq(int(label))
    return mask


def exact_source_backdoor_batch(
    images: torch.Tensor,
    labels: torch.Tensor,
    args,
    generator: torch.Generator,
    common,
):
    """Poison exactly round(ratio * source_count) source-label examples."""
    eligible = torch.where(source_label_mask(labels, args.source_labels))[0]
    eligible_count = int(eligible.numel())
    poison_count = int(math.floor(args.poison_ratio * eligible_count + 0.5))
    poison_count = max(0, min(eligible_count, poison_count))

    poisoned_images = images.clone()
    poisoned_labels = labels.clone()
    if poison_count:
        order = torch.randperm(
            eligible_count,
            generator=generator,
            device=images.device,
        )
        selected = eligible[order[:poison_count]]
        trigger_cfg = common.ExperimentConfig(
            method="three_group_gradient_umap_probe",
            target_label=args.target_label,
            source_labels=tuple(args.source_labels),
            poison_ratio=args.poison_ratio,
            trigger_size=args.trigger_size,
        )
        pattern = common.checkerboard_trigger(
            trigger_cfg,
            poisoned_images.device,
            poisoned_images.dtype,
        )
        poisoned_images[
            selected,
            :,
            -args.trigger_size :,
            -args.trigger_size :,
        ] = pattern
        poisoned_labels[selected] = args.target_label

    actual_ratio = poison_count / max(1, eligible_count)
    return (
        poisoned_images,
        poisoned_labels,
        eligible_count,
        poison_count,
        actual_ratio,
    )


def paired_flat_gradients(
    model,
    criterion,
    clean_images: torch.Tensor,
    clean_labels: torch.Tensor,
    backdoor_images: torch.Tensor,
    backdoor_labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    clean_loss = criterion(model(clean_images), clean_labels)
    clean_parts = torch.autograd.grad(clean_loss, parameters)

    backdoor_loss = criterion(model(backdoor_images), backdoor_labels)
    backdoor_parts = torch.autograd.grad(backdoor_loss, parameters)

    clean = torch.cat([part.detach().reshape(-1) for part in clean_parts])
    backdoor = torch.cat([part.detach().reshape(-1) for part in backdoor_parts])
    return clean, backdoor


def cosine_distance(first: torch.Tensor, second: torch.Tensor, eps: float = 1e-12) -> float:
    first_norm = torch.linalg.vector_norm(first)
    second_norm = torch.linalg.vector_norm(second)
    if float(first_norm.item()) <= eps or float(second_norm.item()) <= eps:
        return float("nan")
    cosine = torch.dot(first, second) / (first_norm * second_norm)
    cosine = torch.clamp(cosine, min=-1.0, max=1.0)
    return float((1.0 - cosine).item())


def norm_matched_gaussian(
    clean: torch.Tensor,
    backdoor: torch.Tensor,
    generator: torch.Generator,
    noise_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    target_norm = torch.linalg.vector_norm(backdoor - clean) * noise_scale
    noise = torch.randn(
        clean.shape,
        dtype=clean.dtype,
        device=clean.device,
        generator=generator,
    )
    noise_norm = torch.linalg.vector_norm(noise)
    if float(noise_norm.item()) > 0.0:
        noise = noise * (target_norm / noise_norm)
    else:  # practically impossible, retained for total correctness
        noise.zero_()
    return clean + noise, noise


def write_probe_metrics(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_gradient_artifact(
    path: Path,
    raw_vectors: dict[str, list[torch.Tensor]],
    sign_vectors: dict[str, list[torch.Tensor]],
    sample_metadata: list[dict],
    run_metadata: dict,
) -> dict:
    raw = {group: torch.stack(raw_vectors[group]) for group in GROUP_ORDER}
    signs = {group: torch.stack(sign_vectors[group]) for group in GROUP_ORDER}
    payload = {
        "raw_gradients": raw,
        "sign_gradients": signs,
        "samples": sample_metadata,
        "metadata": run_metadata,
    }
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary_path)
    temporary_path.replace(path)
    print(f"Saved raw/sign gradient vectors: {path}")
    return payload


def collect_gradients(args, checkpoint_path: Path) -> tuple[dict, dict]:
    common = load_mnist_common()
    set_seed(args.seed)
    device = common.resolve_device(args.device)
    cfg = common.ExperimentConfig(
        method="three_group_gradient_umap_probe",
        seed=args.seed,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        poisoned_client_ids=tuple(args.poisoned_client_ids),
        source_labels=tuple(args.source_labels),
        target_label=args.target_label,
        poison_ratio=args.poison_ratio,
        trigger_size=args.trigger_size,
        device_request=args.device,
        data_root=str(args.data_root.resolve()),
        output_dir=str(args.output_root / "probe"),
    )
    client_datasets, _, _ = common.prepare_iid_data(cfg)
    model = common.build_model(device)
    checkpoint_metadata = load_checkpoint(checkpoint_path, model, device)
    model.eval()
    criterion = nn.CrossEntropyLoss()
    initial_state = {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
    }

    raw_vectors: dict[str, list[torch.Tensor]] = {group: [] for group in GROUP_ORDER}
    sign_vectors: dict[str, list[torch.Tensor]] = {group: [] for group in GROUP_ORDER}
    sample_metadata: list[dict] = []
    metric_rows: list[dict] = []

    for client_id in args.probe_client_ids:
        loader = DataLoader(
            client_datasets[client_id],
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )
        poison_generator = torch.Generator(device=device).manual_seed(
            args.seed + client_id * 10_000 + 1
        )
        noise_generator = torch.Generator(device=device).manual_seed(
            args.seed + client_id * 10_000 + 2
        )

        for batch_id, (images, labels) in enumerate(loader):
            if args.max_batches and batch_id >= args.max_batches:
                break
            images = images.to(device, non_blocking=device.type == "cuda")
            labels = labels.to(device, non_blocking=device.type == "cuda")
            (
                backdoor_images,
                backdoor_labels,
                eligible_count,
                poison_count,
                actual_ratio,
            ) = exact_source_backdoor_batch(
                images,
                labels,
                args,
                poison_generator,
                common,
            )
            if eligible_count == 0:
                print(f"Skip client={client_id} batch={batch_id}: no source-label samples")
                continue

            clean, backdoor = paired_flat_gradients(
                model,
                criterion,
                images,
                labels,
                backdoor_images,
                backdoor_labels,
            )
            gaussian, noise = norm_matched_gaussian(
                clean,
                backdoor,
                noise_generator,
                args.noise_scale,
            )
            vectors = {
                "clean": clean,
                "backdoor": backdoor,
                "gaussian": gaussian,
            }
            for group, vector in vectors.items():
                cpu_vector = vector.detach().to(device="cpu", dtype=torch.float32)
                raw_vectors[group].append(cpu_vector)
                sign_vectors[group].append(torch.sign(cpu_vector).to(torch.int8))

            delta_norm = float(torch.linalg.vector_norm(backdoor - clean).item())
            noise_norm = float(torch.linalg.vector_norm(noise).item())
            sample_record = {
                "sample_id": len(sample_metadata),
                "client_id": client_id,
                "batch_id": batch_id,
                "batch_size": int(labels.numel()),
                "eligible_count": eligible_count,
                "poisoned_count": poison_count,
                "actual_poison_ratio": actual_ratio,
            }
            sample_metadata.append(sample_record)
            metric_rows.append(
                {
                    **sample_record,
                    "clean_norm": float(torch.linalg.vector_norm(clean).item()),
                    "backdoor_norm": float(torch.linalg.vector_norm(backdoor).item()),
                    "gaussian_norm": float(torch.linalg.vector_norm(gaussian).item()),
                    "backdoor_delta_norm": delta_norm,
                    "gaussian_noise_norm": noise_norm,
                    "noise_to_backdoor_delta_ratio": noise_norm / max(delta_norm, 1e-12),
                    "clean_backdoor_cosine_distance": cosine_distance(clean, backdoor),
                    "clean_gaussian_cosine_distance": cosine_distance(clean, gaussian),
                }
            )
            print(
                f"client={client_id} batch={batch_id} "
                f"source={eligible_count} poisoned={poison_count} "
                f"ratio={actual_ratio:.3f} delta_norm={delta_norm:.6f}"
            )

    if not sample_metadata:
        raise RuntimeError("No gradient samples were collected")
    for name, tensor in model.state_dict().items():
        if not torch.equal(tensor.detach().cpu(), initial_state[name]):
            raise RuntimeError(f"Model state changed during the frozen probe: {name}")

    probe_dir = args.output_root / "probe"
    probe_dir.mkdir(parents=True, exist_ok=True)
    run_metadata = {
        "experiment": "paired_clean_backdoor_gaussian_gradient_umap",
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_metadata": checkpoint_metadata,
        "device": str(device),
        "seed": args.seed,
        "probe_client_ids": list(args.probe_client_ids),
        "source_labels": list(args.source_labels),
        "target_label": args.target_label,
        "poison_ratio": args.poison_ratio,
        "trigger_size": args.trigger_size,
        "noise_definition": (
            "isotropic Gaussian rescaled per batch to noise_scale * "
            "L2(g_backdoor - g_clean)"
        ),
        "noise_scale": args.noise_scale,
        "batch_size": args.batch_size,
        "max_batches_per_client": args.max_batches,
        "num_paired_samples": len(sample_metadata),
        "num_parameters": int(raw_vectors["clean"][0].numel()),
        "gradient_clipping": False,
        "optimizer_step": False,
        "model_frozen": True,
    }
    artifact = save_gradient_artifact(
        probe_dir / "gradient_vectors.pt",
        raw_vectors,
        sign_vectors,
        sample_metadata,
        run_metadata,
    )
    write_probe_metrics(probe_dir / "paired_gradient_metrics.csv", metric_rows)
    write_json(probe_dir / "probe_metadata.json", run_metadata)
    return artifact, run_metadata


def l2_normalize_rows(matrix: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, eps)


def embed_representation(
    matrix: np.ndarray,
    labels: list[str],
    args,
) -> tuple[np.ndarray, dict]:
    try:
        from sklearn.decomposition import PCA
        from sklearn.metrics import silhouette_score
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("scikit-learn is required for PCA and metrics") from exc
    try:
        import umap
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "UMAP plotting requires the 'umap-learn' package. Install it in the "
            "training environment, then rerun with --stage probe or --stage embed."
        ) from exc

    values = matrix.astype(np.float32, copy=False)
    if args.embedding_normalization == "l2":
        values = l2_normalize_rows(values)

    max_components = min(values.shape[0] - 1, values.shape[1])
    pca_components = min(args.pca_components, max_components)
    if pca_components < 2:
        raise RuntimeError("At least three total gradient vectors are required")
    pca = PCA(
        n_components=pca_components,
        svd_solver="randomized",
        random_state=args.seed,
    )
    reduced = pca.fit_transform(values)

    neighbors = min(args.umap_neighbors, values.shape[0] - 1)
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=neighbors,
        min_dist=args.umap_min_dist,
        metric=args.umap_metric,
        random_state=args.seed,
        n_jobs=1,
    )
    embedding = reducer.fit_transform(reduced)
    score = float(silhouette_score(embedding, labels))
    diagnostics = {
        "normalization": args.embedding_normalization,
        "pca_components": pca_components,
        "pca_explained_variance_ratio_sum": float(
            pca.explained_variance_ratio_.sum()
        ),
        "umap_neighbors": neighbors,
        "umap_min_dist": args.umap_min_dist,
        "umap_metric": args.umap_metric,
        "embedding_silhouette_score": score,
    }
    return embedding, diagnostics


def write_embedding_csv(
    path: Path,
    embedding: np.ndarray,
    labels: list[str],
    sample_metadata: list[dict],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        fieldnames = [
            "group",
            "paired_sample_id",
            "client_id",
            "batch_id",
            "umap_x",
            "umap_y",
        ]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        sample_count = len(sample_metadata)
        for index, (coordinate, group) in enumerate(zip(embedding, labels)):
            paired_index = index % sample_count
            metadata = sample_metadata[paired_index]
            writer.writerow(
                {
                    "group": group,
                    "paired_sample_id": metadata["sample_id"],
                    "client_id": metadata["client_id"],
                    "batch_id": metadata["batch_id"],
                    "umap_x": float(coordinate[0]),
                    "umap_y": float(coordinate[1]),
                }
            )


def plot_embedding(
    path: Path,
    embedding: np.ndarray,
    labels: list[str],
    title: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 300,
        }
    )
    figure, axis = plt.subplots(figsize=(7.4, 6.0))
    labels_array = np.asarray(labels)
    for group in GROUP_ORDER:
        mask = labels_array == group
        axis.scatter(
            embedding[mask, 0],
            embedding[mask, 1],
            s=34,
            alpha=0.78,
            color=GROUP_COLORS[group],
            edgecolors="white",
            linewidths=0.35,
            label=group.capitalize(),
        )
    axis.set_xlabel("UMAP 1")
    axis.set_ylabel("UMAP 2")
    axis.set_title(title)
    axis.grid(color="#DDDDDD", linewidth=0.6, alpha=0.65)
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight", facecolor="white")
    figure.savefig(path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(figure)


def run_embeddings(args, artifact: dict | None = None) -> dict:
    probe_dir = args.output_root / "probe"
    artifact_path = probe_dir / "gradient_vectors.pt"
    if artifact is None:
        if not artifact_path.is_file():
            raise FileNotFoundError(f"Gradient artifact not found: {artifact_path}")
        try:
            artifact = torch.load(artifact_path, map_location="cpu", weights_only=True)
        except TypeError:
            artifact = torch.load(artifact_path, map_location="cpu")

    sample_metadata = artifact["samples"]
    sample_count = len(sample_metadata)
    labels = [
        group
        for group in GROUP_ORDER
        for _ in range(sample_count)
    ]
    diagnostics = {}
    for representation, artifact_key in (
        ("raw", "raw_gradients"),
        ("sign", "sign_gradients"),
    ):
        matrices = [
            artifact[artifact_key][group].to(torch.float32).numpy()
            for group in GROUP_ORDER
        ]
        matrix = np.concatenate(matrices, axis=0)
        embedding, representation_diagnostics = embed_representation(
            matrix,
            labels,
            args,
        )
        write_embedding_csv(
            probe_dir / f"{representation}_umap_coordinates.csv",
            embedding,
            labels,
            sample_metadata,
        )
        plot_embedding(
            probe_dir / f"{representation}_gradient_umap.png",
            embedding,
            labels,
            f"MNIST IID: {representation.capitalize()} Gradient UMAP",
        )
        diagnostics[representation] = representation_diagnostics
        print(
            f"Saved {representation} UMAP; silhouette="
            f"{representation_diagnostics['embedding_silhouette_score']:.4f}"
        )

    write_json(probe_dir / "embedding_diagnostics.json", diagnostics)
    return diagnostics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train one clean MNIST-IID reference and compare paired clean, "
            "backdoor and norm-matched Gaussian gradients with PCA + UMAP."
        )
    )
    parser.add_argument(
        "--stage",
        choices=("all", "train", "probe", "embed"),
        default="all",
        help="all=train+probe+embed; probe=collect+embed; embed=replot saved vectors",
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Compatible checkpoint for --stage probe; omitted for --stage all",
    )
    parser.add_argument("--rounds", type=int, default=400)
    parser.add_argument("--save-rounds", type=parse_int_csv, default=())
    parser.add_argument("--seed", type=int, default=52)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--plot-every", type=int, default=5)
    parser.add_argument("--poisoned-client-ids", type=parse_int_csv, default=(5, 6))
    parser.add_argument("--probe-client-ids", type=parse_int_csv, default=(5, 6))
    parser.add_argument("--source-labels", type=parse_int_csv, default=DEFAULT_SOURCE_LABELS)
    parser.add_argument("--target-label", type=int, default=7)
    parser.add_argument("--poison-ratio", type=float, default=0.5)
    parser.add_argument("--trigger-size", type=int, default=7)
    parser.add_argument(
        "--max-batches",
        type=int,
        default=50,
        help="Maximum paired batches per probe client; 0 means every batch",
    )
    parser.add_argument(
        "--noise-scale",
        type=float,
        default=1.0,
        help="Gaussian norm / ||g_backdoor-g_clean|| for each paired batch",
    )
    parser.add_argument("--pca-components", type=int, default=50)
    parser.add_argument("--umap-neighbors", type=int, default=15)
    parser.add_argument("--umap-min-dist", type=float, default=0.1)
    parser.add_argument("--umap-metric", type=str, default="euclidean")
    parser.add_argument(
        "--embedding-normalization",
        choices=("l2", "none"),
        default="l2",
    )
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def validate_args(args) -> None:
    if args.rounds < 1:
        raise SystemExit("--rounds must be positive")
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be positive")
    if args.plot_every < 1:
        raise SystemExit("--plot-every must be positive")
    if args.max_batches < 0:
        raise SystemExit("--max-batches cannot be negative")
    if not 0.0 <= args.poison_ratio <= 1.0:
        raise SystemExit("--poison-ratio must be in [0, 1]")
    if args.noise_scale < 0.0:
        raise SystemExit("--noise-scale cannot be negative")
    if not 0 <= args.target_label <= 9:
        raise SystemExit("--target-label must be in [0, 9]")
    invalid_sources = [value for value in args.source_labels if not 0 <= value <= 9]
    if invalid_sources:
        raise SystemExit(f"source labels must be in [0, 9]: {invalid_sources}")
    if args.target_label in args.source_labels:
        raise SystemExit("--target-label must not appear in --source-labels")
    invalid_clients = [
        value
        for value in (*args.poisoned_client_ids, *args.probe_client_ids)
        if not 0 <= value < 7
    ]
    if invalid_clients:
        raise SystemExit(f"client ids must be in [0, 6]: {invalid_clients}")
    invalid_rounds = [value for value in args.save_rounds if not 0 <= value <= args.rounds]
    if invalid_rounds:
        raise SystemExit(f"save rounds must be in [0, {args.rounds}]: {invalid_rounds}")
    if args.pca_components < 2:
        raise SystemExit("--pca-components must be at least 2")
    if args.umap_neighbors < 2:
        raise SystemExit("--umap-neighbors must be at least 2")
    if not 0.0 <= args.umap_min_dist <= 1.0:
        raise SystemExit("--umap-min-dist must be in [0, 1]")
    if args.stage == "all" and args.checkpoint is not None:
        raise SystemExit("--stage all trains its own checkpoint; do not pass --checkpoint")
    if args.stage == "probe" and args.checkpoint is None:
        raise SystemExit("--stage probe requires --checkpoint")


def ensure_probe_writable(args) -> None:
    artifact_path = args.output_root / "probe" / "gradient_vectors.pt"
    if artifact_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Probe artifact already exists: {artifact_path}. Use --overwrite "
            "or choose a different --output-root."
        )


def main() -> None:
    args = build_parser().parse_args()
    args.output_root = args.output_root.resolve()
    args.data_root = args.data_root.resolve()
    validate_args(args)

    if args.stage == "train":
        train_reference(args)
        return
    if args.stage == "embed":
        run_embeddings(args)
        return

    ensure_probe_writable(args)
    if args.stage == "all":
        checkpoint_path = train_reference(args)
    else:
        checkpoint_path = args.checkpoint.resolve()

    artifact, _ = collect_gradients(args, checkpoint_path)
    run_embeddings(args, artifact)


if __name__ == "__main__":
    main()
