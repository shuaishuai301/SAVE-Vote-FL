"""Compare clean, triggered and Gaussian-perturbed MNIST samples without training.

This is a data/representation-space experiment.  It does not perform federated
learning, local optimization or gradient computation.

For every selected clean MNIST test image x, the script constructs a paired
triplet:

    clean     = x
    backdoor  = x with the current bottom-right checkerboard trigger
    gaussian  = clamp(x + isotropic Gaussian direction)

The post-clipping Gaussian perturbation is rescaled by binary search so that
its L2 norm matches the trigger perturbation norm for the same image (times an
optional ``noise_scale``).  This gives a controlled comparison between a
structured trigger and random Gaussian corruption.

Two representations are supported:

* pixels: flattened 28x28 images; always produced.
* features: 128-dimensional penultimate-layer activations from an existing
  clean MNIST checkpoint; produced when ``--checkpoint`` is supplied.

All three groups are concatenated before fitting one shared PCA + UMAP model.
The script also saves paired distances, example triplets and quantitative
diagnostics.  Target label 7 is recorded as attack metadata but does not alter
pixels or clean-model features; this experiment measures trigger stealth, not
attack success rate.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import tempfile
from pathlib import Path

os.environ.setdefault(
    "NUMBA_CACHE_DIR",
    str(Path(tempfile.gettempdir()) / "mnist-data-umap-numba-cache"),
)
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "mnist-data-umap-matplotlib-cache"),
)

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = ROOT / "results" / "backdoor_vs_gaussian_data_umap"
GROUP_ORDER = ("clean", "gaussian", "backdoor")
GROUP_LABELS = {
    "clean": "Benign",
    "gaussian": "Gaussian Noise",
    "backdoor": "Backdoor Trigger",
}
GROUP_COLORS = {
    "clean": "#007A5E",
    "gaussian": "#6A3D9A",
    "backdoor": "#E61E73",
}
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


class MNISTCNN(nn.Module):
    """Architecture matching Mnist_iid/mnist_common.py."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 10),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(images))

    def penultimate(self, images: torch.Tensor) -> torch.Tensor:
        values = self.features(images)
        values = self.classifier[0](values)
        values = self.classifier[1](values)
        values = self.classifier[2](values)
        return values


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
        raise argparse.ArgumentTypeError("at least one label is required")
    return tuple(values)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(request: str) -> torch.device:
    if request == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        return torch.device("cuda")
    if request == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def safe_torch_load(path: Path, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def load_checkpoint(path: Path, model: nn.Module, device: torch.device) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    payload = safe_torch_load(path, device)
    if isinstance(payload, dict) and "model_state_dict" in payload:
        state = payload["model_state_dict"]
        metadata = {
            key: value for key, value in payload.items() if key != "model_state_dict"
        }
    else:
        state = payload
        metadata = {}
    model.load_state_dict(state, strict=True)
    return metadata


def balanced_test_samples(
    data_root: Path,
    source_labels: tuple[int, ...],
    samples_per_class: int,
    seed: int,
    download: bool,
):
    dataset = datasets.MNIST(
        root=str(data_root),
        train=False,
        download=download,
        transform=transforms.ToTensor(),
    )
    targets = np.asarray(dataset.targets, dtype=np.int64)
    rng = np.random.RandomState(seed)
    selected_indices: list[int] = []
    for label in source_labels:
        candidates = np.flatnonzero(targets == label)
        if candidates.size < samples_per_class:
            raise ValueError(
                f"Label {label} has only {candidates.size} test samples; "
                f"requested {samples_per_class}"
            )
        chosen = rng.choice(candidates, size=samples_per_class, replace=False)
        selected_indices.extend(int(value) for value in chosen)
    rng.shuffle(selected_indices)

    images = []
    labels = []
    indices = []
    for index in selected_indices:
        image, label = dataset[index]
        images.append(image)
        labels.append(int(label))
        indices.append(index)
    return torch.stack(images), torch.tensor(labels), torch.tensor(indices)


def checkerboard_trigger(size: int, dtype: torch.dtype) -> torch.Tensor:
    coordinates = torch.arange(size)
    white = (coordinates[:, None] + coordinates[None, :]) % 2 == 0
    return white.to(dtype=dtype)


def add_trigger(images: torch.Tensor, trigger_size: int) -> torch.Tensor:
    triggered = images.clone()
    pattern = checkerboard_trigger(trigger_size, images.dtype)
    triggered[:, :, -trigger_size:, -trigger_size:] = pattern
    return triggered


def clipped_direction_norm(
    clean: torch.Tensor,
    direction: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    candidate = torch.clamp(clean + direction * scale[:, None, None, None], 0.0, 1.0)
    return torch.linalg.vector_norm((candidate - clean).flatten(1), dim=1)


def norm_matched_gaussian_images(
    clean: torch.Tensor,
    triggered: torch.Tensor,
    seed: int,
    noise_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return clipped Gaussian images with matched post-clipping L2 norms."""
    generator = torch.Generator().manual_seed(seed)
    direction = torch.randn(clean.shape, generator=generator, dtype=clean.dtype)
    direction_norm = torch.linalg.vector_norm(direction.flatten(1), dim=1)
    direction = direction / direction_norm[:, None, None, None].clamp_min(1e-12)
    trigger_norm = torch.linalg.vector_norm((triggered - clean).flatten(1), dim=1)
    target_norm = trigger_norm * noise_scale

    low = torch.zeros_like(target_norm)
    high = torch.maximum(target_norm * 2.0, torch.ones_like(target_norm))
    # Expand the upper bracket until clipping still permits the target norm.
    for _ in range(16):
        current = clipped_direction_norm(clean, direction, high)
        needs_more = current < target_norm
        if not bool(needs_more.any()):
            break
        high = torch.where(needs_more, high * 2.0, high)

    reachable = clipped_direction_norm(clean, direction, high)
    if bool((reachable + 1e-6 < target_norm).any()):
        raise RuntimeError(
            "Requested Gaussian norm is unreachable after clipping. "
            "Reduce --noise-scale."
        )

    for _ in range(35):
        middle = (low + high) * 0.5
        current = clipped_direction_norm(clean, direction, middle)
        low = torch.where(current < target_norm, middle, low)
        high = torch.where(current >= target_norm, middle, high)

    gaussian = torch.clamp(
        clean + direction * high[:, None, None, None],
        0.0,
        1.0,
    )
    achieved_norm = torch.linalg.vector_norm((gaussian - clean).flatten(1), dim=1)
    return gaussian, trigger_norm, achieved_norm


@torch.no_grad()
def extract_features(
    model: MNISTCNN,
    images: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    dataset = TensorDataset(images)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    outputs = []
    model.eval()
    for (batch,) in loader:
        batch = batch.to(device)
        batch = (batch - MNIST_MEAN) / MNIST_STD
        outputs.append(model.penultimate(batch).cpu())
    return torch.cat(outputs).numpy().astype(np.float32, copy=False)


def normalize_rows(values: np.ndarray, method: str) -> np.ndarray:
    result = values.astype(np.float32, copy=True)
    if method == "l2":
        norms = np.linalg.norm(result, axis=1, keepdims=True)
        result /= np.maximum(norms, 1e-12)
    elif method == "zscore":
        mean = result.mean(axis=0, keepdims=True)
        std = result.std(axis=0, keepdims=True)
        result = (result - mean) / np.maximum(std, 1e-6)
    return result


def embed_groups(
    group_values: dict[str, np.ndarray],
    args,
):
    try:
        from sklearn.decomposition import PCA
        from sklearn.metrics import silhouette_score
    except ImportError as exc:
        raise RuntimeError("scikit-learn is required") from exc
    try:
        import umap
    except Exception as exc:
        raise RuntimeError("umap-learn could not be imported") from exc

    sample_count = len(group_values["clean"])
    labels = [group for group in GROUP_ORDER for _ in range(sample_count)]
    matrix = np.concatenate([group_values[group] for group in GROUP_ORDER], axis=0)
    matrix = normalize_rows(matrix, args.normalization)

    max_components = min(matrix.shape[0] - 1, matrix.shape[1])
    pca_components = min(args.pca_components, max_components)
    pca = PCA(
        n_components=pca_components,
        svd_solver="randomized",
        random_state=args.seed,
    )
    reduced = pca.fit_transform(matrix)
    neighbors = min(args.umap_neighbors, matrix.shape[0] - 1)
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=neighbors,
        min_dist=args.umap_min_dist,
        metric=args.umap_metric,
        random_state=args.seed,
        n_jobs=1,
    )
    embedding = reducer.fit_transform(reduced)

    clean_slice = slice(0, sample_count)
    gaussian_slice = slice(sample_count, 2 * sample_count)
    backdoor_slice = slice(2 * sample_count, 3 * sample_count)
    paired_gaussian = np.linalg.norm(
        reduced[gaussian_slice] - reduced[clean_slice], axis=1
    )
    paired_backdoor = np.linalg.norm(
        reduced[backdoor_slice] - reduced[clean_slice], axis=1
    )
    umap_gaussian = np.linalg.norm(
        embedding[gaussian_slice] - embedding[clean_slice], axis=1
    )
    umap_backdoor = np.linalg.norm(
        embedding[backdoor_slice] - embedding[clean_slice], axis=1
    )
    diagnostics = {
        "num_samples_per_group": sample_count,
        "input_dimensions": int(matrix.shape[1]),
        "normalization": args.normalization,
        "pca_components": pca_components,
        "pca_explained_variance_ratio_sum": float(
            pca.explained_variance_ratio_.sum()
        ),
        "umap_neighbors": neighbors,
        "umap_min_dist": args.umap_min_dist,
        "umap_metric": args.umap_metric,
        "umap_silhouette_score": float(silhouette_score(embedding, labels)),
        "paired_pca_distance": {
            "backdoor_median": float(np.median(paired_backdoor)),
            "gaussian_median": float(np.median(paired_gaussian)),
            "backdoor_to_gaussian_ratio": float(
                np.median(paired_backdoor) / max(np.median(paired_gaussian), 1e-12)
            ),
        },
        "paired_umap_distance": {
            "backdoor_median": float(np.median(umap_backdoor)),
            "gaussian_median": float(np.median(umap_gaussian)),
            "backdoor_to_gaussian_ratio": float(
                np.median(umap_backdoor) / max(np.median(umap_gaussian), 1e-12)
            ),
        },
    }
    distances = {
        "pca_backdoor": paired_backdoor,
        "pca_gaussian": paired_gaussian,
        "umap_backdoor": umap_backdoor,
        "umap_gaussian": umap_gaussian,
    }
    return embedding, labels, diagnostics, distances


def apply_plot_style() -> None:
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


def plot_umap(path: Path, embedding: np.ndarray, labels: list[str], title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    apply_plot_style()
    label_array = np.asarray(labels)
    figure, axis = plt.subplots(figsize=(8.0, 6.3))
    # Draw benign samples last as hollow, dark-green circles. A backdoor point
    # underneath remains visible inside the ring, so both groups stay readable.
    plot_order = ("gaussian", "backdoor", "clean")
    for group in plot_order:
        mask = label_array == group
        if group == "clean":
            axis.scatter(
                embedding[mask, 0],
                embedding[mask, 1],
                s=38,
                marker="o",
                facecolors="none",
                edgecolors=GROUP_COLORS[group],
                linewidths=0.9,
                alpha=0.9,
                label=GROUP_LABELS[group],
                zorder=3,
            )
        else:
            axis.scatter(
                embedding[mask, 0],
                embedding[mask, 1],
                s=28,
                marker="^" if group == "gaussian" else "o",
                alpha=0.74,
                color=GROUP_COLORS[group],
                edgecolors="white",
                linewidths=0.25,
                label=GROUP_LABELS[group],
                zorder=1 if group == "gaussian" else 2,
            )
    axis.set_xlabel("UMAP Dimension 1")
    axis.set_ylabel("UMAP Dimension 2")
    axis.set_title(title)
    axis.grid(color="#DDDDDD", linestyle="--", linewidth=0.6, alpha=0.65)
    handles, legend_labels = axis.get_legend_handles_labels()
    desired_order = ["Benign", "Gaussian Noise", "Backdoor Trigger"]
    by_label = dict(zip(legend_labels, handles))
    axis.legend(
        [by_label[label] for label in desired_order],
        desired_order,
        frameon=True,
    )
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight", facecolor="white")
    figure.savefig(path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(figure)


def plot_distance_boxplot(path: Path, distances: dict, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    apply_plot_style()
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 4.2))
    for axis, space in zip(axes, ("pca", "umap")):
        values = [
            distances[f"{space}_backdoor"],
            distances[f"{space}_gaussian"],
        ]
        try:
            plot = axis.boxplot(
                values,
                tick_labels=["Backdoor", "Gaussian"],
                patch_artist=True,
                showfliers=False,
            )
        except TypeError:
            plot = axis.boxplot(
                values,
                labels=["Backdoor", "Gaussian"],
                patch_artist=True,
                showfliers=False,
            )
        plot["boxes"][0].set_facecolor(GROUP_COLORS["backdoor"])
        plot["boxes"][1].set_facecolor(GROUP_COLORS["gaussian"])
        for patch in plot["boxes"]:
            patch.set_alpha(0.72)
        axis.set_ylabel("Paired distance from clean")
        axis.set_title(f"{space.upper()} space")
        axis.grid(axis="y", color="#DDDDDD", linestyle="--", linewidth=0.6)
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight", facecolor="white")
    figure.savefig(path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(figure)


def plot_examples(
    path: Path,
    clean: torch.Tensor,
    backdoor: torch.Tensor,
    gaussian: torch.Tensor,
    labels: torch.Tensor,
    count: int,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    apply_plot_style()
    count = min(count, len(clean))
    figure, axes = plt.subplots(3, count, figsize=(1.55 * count, 4.8))
    row_names = ("Clean", "Backdoor", "Gaussian")
    rows = (clean, backdoor, gaussian)
    for row_index, (row_name, values) in enumerate(zip(row_names, rows)):
        for column in range(count):
            axis = axes[row_index, column] if count > 1 else axes[row_index]
            axis.imshow(values[column, 0].numpy(), cmap="gray", vmin=0.0, vmax=1.0)
            axis.set_xticks([])
            axis.set_yticks([])
            if column == 0:
                axis.set_ylabel(row_name)
            if row_index == 0:
                axis.set_title(f"y={int(labels[column])}")
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def write_coordinates(
    path: Path,
    embedding: np.ndarray,
    labels: list[str],
    source_labels: torch.Tensor,
    dataset_indices: torch.Tensor,
) -> None:
    sample_count = len(source_labels)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=(
                "group",
                "paired_sample_id",
                "dataset_index",
                "source_label",
                "umap_x",
                "umap_y",
            ),
        )
        writer.writeheader()
        for index, (coordinate, group) in enumerate(zip(embedding, labels)):
            paired_index = index % sample_count
            writer.writerow(
                {
                    "group": group,
                    "paired_sample_id": paired_index,
                    "dataset_index": int(dataset_indices[paired_index]),
                    "source_label": int(source_labels[paired_index]),
                    "umap_x": float(coordinate[0]),
                    "umap_y": float(coordinate[1]),
                }
            )


def write_distance_csv(
    path: Path,
    distances: dict,
    source_labels: torch.Tensor,
    dataset_indices: torch.Tensor,
) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=(
                "paired_sample_id",
                "dataset_index",
                "source_label",
                "pca_backdoor_distance",
                "pca_gaussian_distance",
                "umap_backdoor_distance",
                "umap_gaussian_distance",
            ),
        )
        writer.writeheader()
        for index in range(len(source_labels)):
            writer.writerow(
                {
                    "paired_sample_id": index,
                    "dataset_index": int(dataset_indices[index]),
                    "source_label": int(source_labels[index]),
                    "pca_backdoor_distance": float(distances["pca_backdoor"][index]),
                    "pca_gaussian_distance": float(distances["pca_gaussian"][index]),
                    "umap_backdoor_distance": float(distances["umap_backdoor"][index]),
                    "umap_gaussian_distance": float(distances["umap_gaussian"][index]),
                }
            )


def write_json(path: Path, payload: dict) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


def run(args) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "experiment_summary.json"
    if summary_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Result already exists: {summary_path}. Pass --overwrite or choose "
            "another --output-dir."
        )
    set_seed(args.seed)
    clean, source_labels, dataset_indices = balanced_test_samples(
        args.data_root,
        args.source_labels,
        args.samples_per_class,
        args.seed,
        args.download,
    )
    backdoor = add_trigger(clean, args.trigger_size)
    gaussian, trigger_norm, gaussian_norm = norm_matched_gaussian_images(
        clean,
        backdoor,
        args.seed + 1,
        args.noise_scale,
    )
    relative_error = torch.abs(gaussian_norm - trigger_norm * args.noise_scale) / (
        trigger_norm * args.noise_scale
    ).clamp_min(1e-12)
    print(
        f"Selected {len(clean)} paired samples; Gaussian norm-match max relative "
        f"error={float(relative_error.max()):.3e}"
    )

    plot_examples(
        args.output_dir / "sample_triplets.png",
        clean,
        backdoor,
        gaussian,
        source_labels,
        args.example_count,
    )
    torch.save(
        {
            "clean_images": clean,
            "backdoor_images": backdoor,
            "gaussian_images": gaussian,
            "source_labels": source_labels,
            "dataset_indices": dataset_indices,
            "trigger_l2_norm": trigger_norm,
            "gaussian_l2_norm": gaussian_norm,
        },
        args.output_dir / "paired_images.pt",
    )

    results = {}
    pixel_values = {
        "clean": clean.flatten(1).numpy(),
        "gaussian": gaussian.flatten(1).numpy(),
        "backdoor": backdoor.flatten(1).numpy(),
    }
    representations = {"pixels": pixel_values}
    checkpoint_metadata = None
    device = resolve_device(args.device)
    if args.checkpoint is not None:
        model = MNISTCNN().to(device)
        checkpoint_metadata = load_checkpoint(args.checkpoint, model, device)
        representations["features"] = {
            "clean": extract_features(model, clean, device, args.batch_size),
            "gaussian": extract_features(model, gaussian, device, args.batch_size),
            "backdoor": extract_features(model, backdoor, device, args.batch_size),
        }

    for name, group_values in representations.items():
        print(f"Embedding {name} representation...")
        embedding, labels, diagnostics, distances = embed_groups(group_values, args)
        plot_umap(
            args.output_dir / f"{name}_umap.png",
            embedding,
            labels,
            f"MNIST: Backdoor Trigger vs Gaussian Noise ({name.capitalize()})",
        )
        plot_distance_boxplot(
            args.output_dir / f"{name}_paired_distances.png",
            distances,
            f"Paired Distances in {name.capitalize()} Representation",
        )
        write_coordinates(
            args.output_dir / f"{name}_umap_coordinates.csv",
            embedding,
            labels,
            source_labels,
            dataset_indices,
        )
        write_distance_csv(
            args.output_dir / f"{name}_paired_distances.csv",
            distances,
            source_labels,
            dataset_indices,
        )
        results[name] = diagnostics
        print(
            f"{name}: PCA distance ratio backdoor/Gaussian="
            f"{diagnostics['paired_pca_distance']['backdoor_to_gaussian_ratio']:.4f}; "
            f"UMAP ratio="
            f"{diagnostics['paired_umap_distance']['backdoor_to_gaussian_ratio']:.4f}"
        )

    summary = {
        "experiment": "paired_backdoor_trigger_vs_gaussian_data_umap",
        "claim_scope": (
            "trigger stealth in pixel/clean-feature representation; this does not "
            "measure attack success rate"
        ),
        "seed": args.seed,
        "source_labels": list(args.source_labels),
        "target_label_metadata": args.target_label,
        "samples_per_class": args.samples_per_class,
        "num_paired_samples": len(clean),
        "trigger_size": args.trigger_size,
        "noise_scale": args.noise_scale,
        "noise_definition": (
            "isotropic Gaussian direction with post-clipping L2 norm matched "
            "per image to noise_scale * trigger perturbation L2 norm"
        ),
        "gaussian_norm_match_max_relative_error": float(relative_error.max()),
        "normalization": args.normalization,
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "checkpoint_metadata": checkpoint_metadata,
        "representations": results,
    }
    write_json(summary_path, summary)
    print(f"Saved experiment outputs: {args.output_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Paired clean/backdoor/Gaussian MNIST data UMAP without training or "
            "gradient computation."
        )
    )
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--source-labels", type=parse_int_csv, default=(5, 6, 8))
    parser.add_argument("--target-label", type=int, default=7)
    parser.add_argument("--samples-per-class", type=int, default=300)
    parser.add_argument("--trigger-size", type=int, default=7)
    parser.add_argument(
        "--noise-scale",
        type=float,
        default=2.0,
        help=(
            "Gaussian perturbation L2 norm divided by the trigger perturbation "
            "L2 norm (default: 2.0, a deliberately strong Gaussian-noise control)."
        ),
    )
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--pca-components", type=int, default=50)
    parser.add_argument("--umap-neighbors", type=int, default=15)
    parser.add_argument("--umap-min-dist", type=float, default=0.1)
    parser.add_argument("--umap-metric", type=str, default="euclidean")
    parser.add_argument(
        "--normalization",
        choices=("none", "l2", "zscore"),
        default="l2",
    )
    parser.add_argument("--example-count", type=int, default=8)
    parser.add_argument("--seed", type=int, default=52)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def validate_args(args) -> None:
    if args.samples_per_class < 1:
        raise SystemExit("--samples-per-class must be positive")
    if not 1 <= args.trigger_size <= 28:
        raise SystemExit("--trigger-size must be in [1, 28]")
    if args.noise_scale <= 0:
        raise SystemExit("--noise-scale must be positive")
    if args.target_label in args.source_labels:
        raise SystemExit("--target-label must not be in --source-labels")
    if any(label < 0 or label > 9 for label in args.source_labels):
        raise SystemExit("source labels must be in [0, 9]")
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be positive")
    if args.pca_components < 2:
        raise SystemExit("--pca-components must be at least 2")
    if args.umap_neighbors < 2:
        raise SystemExit("--umap-neighbors must be at least 2")
    if not 0.0 <= args.umap_min_dist <= 1.0:
        raise SystemExit("--umap-min-dist must be in [0, 1]")


def main() -> None:
    args = build_parser().parse_args()
    args.data_root = args.data_root.resolve()
    args.output_dir = args.output_dir.resolve()
    if args.checkpoint is not None:
        args.checkpoint = args.checkpoint.resolve()
    validate_args(args)
    run(args)


if __name__ == "__main__":
    main()
