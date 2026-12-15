"""Plot poison-ratio accuracy summaries for the remaining three datasets."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt


REPO = Path(__file__).resolve().parents[2]
SUMMARIES = REPO / "results" / "2_poison_ratio"

DATASETS = [
    (
        SUMMARIES / "mnist_noniid_poison_ratio_summary.csv",
        "MNIST Non-IID: Accuracy under Different Poisoning Ratios",
    ),
    (
        SUMMARIES / "cifar_iid_poison_ratio_summary.csv",
        "CIFAR-10 IID: Accuracy under Different Poisoning Ratios",
    ),
    (
        SUMMARIES / "cifar_noniid_poison_ratio_summary.csv",
        "CIFAR-10 Non-IID: Accuracy under Different Poisoning Ratios",
    ),
]

METHODS = [
    ("signsgd_fd", "SignSGD-FD", "#1f77b4", "o"),
    ("signsgd_mv", "SignSGD-MV", "#ff7f0e", "s"),
    ("save_vote", "SAVE-Vote", "#2ca02c", "^"),
    ("saga_mv", "SAGA-MV", "#d62728", "D"),
]


def load_rows(csv_path):
    with csv_path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"No data found in {csv_path}")
    return rows


def plot_dataset(csv_path, title):
    rows = load_rows(csv_path)
    figure, axis = plt.subplots(figsize=(7.8, 4.8))
    figure.subplots_adjust(left=0.11, right=0.98, bottom=0.14, top=0.84)
    handles = []
    labels = []

    for method, label, color, marker in METHODS:
        method_rows = sorted(
            (
                row
                for row in rows
                if row["method"] == method and float(row["poison_ratio"]) < 1.0
            ),
            key=lambda row: float(row["poison_ratio"]),
        )
        if not method_rows:
            raise ValueError(f"No rows found for {method} in {csv_path}")

        x_values = [100.0 * float(row["poison_ratio"]) for row in method_rows]
        y_values = [float(row["accuracy"]) for row in method_rows]
        (line,) = axis.plot(
            x_values,
            y_values,
            label=label,
            color=color,
            marker=marker,
            linewidth=2.0,
            markersize=6.0,
            markerfacecolor="white",
            markeredgewidth=1.4,
        )
        handles.append(line)
        labels.append(label)

    axis.set_xlabel("Poisoning Ratio (%)")
    axis.set_ylabel("Accuracy (%)")
    axis.set_xticks(range(10, 100, 10))
    axis.set_xlim(8, 92)
    axis.set_ylim(50, 100)
    axis.set_yticks(range(50, 101, 10))
    axis.grid(True, linestyle="--", linewidth=0.7, alpha=0.35)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.legend(
        handles,
        labels,
        loc="lower left",
        bbox_to_anchor=(0.025, 0.035),
        ncol=1,
        frameon=True,
        framealpha=0.95,
        edgecolor="#B0B0B0",
        fancybox=False,
        columnspacing=1.4,
        handlelength=2.4,
    )
    figure.suptitle(title, y=0.97, fontsize=13)

    output_png = csv_path.with_suffix(".png")
    output_pdf = csv_path.with_suffix(".pdf")
    figure.savefig(output_png, dpi=300, bbox_inches="tight")
    figure.savefig(output_pdf, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved: {output_png}")
    print(f"Saved: {output_pdf}")


def main():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )
    for csv_path, title in DATASETS:
        plot_dataset(csv_path, title)


if __name__ == "__main__":
    main()
