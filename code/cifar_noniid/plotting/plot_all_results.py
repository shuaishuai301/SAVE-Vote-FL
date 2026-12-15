import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch, Rectangle
from matplotlib.ticker import FormatStrFormatter, MultipleLocator


plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "text.color": "#1a1a1a",
        "axes.labelcolor": "#1a1a1a",
        "axes.edgecolor": "#1a1a1a",
        "xtick.color": "#1a1a1a",
        "ytick.color": "#1a1a1a",
    }
)


# plotting/ lives inside the setting folder; results are written to <setting>/results
ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
METHODS = [
    ("noquant_clean", "No Compression No Attack"),
    ("original", "Compression No Attack"),
    ("noquant_fullgrad", "NoQuant-FullGrad"),
    ("signsgd_mv", "SignSGD-MV"),
    ("signsgd_fd", "SignSGD-FD"),
    ("saga_mv", "SAGA+MV"),
    ("save_vote", "SAVE-Vote (Ours)"),
]
STYLES = {
    "noquant_clean": {"color": "#2ca02c", "linestyle": "-", "linewidth": 1.7},
    "original": {"color": "#7f7f7f", "linestyle": "-.", "linewidth": 1.7},
    "noquant_fullgrad": {"color": "#d62728", "linestyle": "--", "linewidth": 1.7},
    "signsgd_mv": {"color": "#ff7f0e", "linestyle": "--", "linewidth": 1.7},
    "signsgd_fd": {"color": "#1f77b4", "linestyle": "-", "linewidth": 1.8},
    "saga_mv": {"color": "#9467bd", "linestyle": ":", "linewidth": 2.0},
    "save_vote": {"color": "#17becf", "linestyle": "-", "linewidth": 2.4},
}
SMOOTHING_WINDOW = 5
ZOOM_ROUNDS = 20


def read_rows(path):
    with path.open("r", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def moving_average(values, window=5):
    result = []
    for index in range(len(values)):
        segment = values[max(0, index - window + 1) : index + 1]
        result.append(sum(segment) / len(segment))
    return result


def plot_metric(available, metric, ylabel, filename_stem):
    figure, axis = plt.subplots(figsize=(11, 8.2))
    plotted = []
    final_round = min(int(rows[-1]["round"]) for _, _, rows in available)
    zoom_start = max(0, final_round - ZOOM_ROUNDS + 1)

    for method, label, rows in available:
        rounds = [int(row["round"]) for row in rows]
        values = [float(row[metric]) for row in rows]
        smoothed = moving_average(values, SMOOTHING_WINDOW)
        style = STYLES[method]
        axis.plot(rounds, smoothed, label=label, **style)
        plotted.append((method, rounds, smoothed))

    axis.set_xlabel("Communication Round")
    axis.set_ylabel(ylabel)
    axis.set_title(
        f"CIFAR-10 Non-IID: All Methods - {ylabel}\n"
        f"{SMOOTHING_WINDOW}-Round Moving Average with Final-{ZOOM_ROUNDS} Zoom"
    )
    main_x_padding = max(1, int(round(final_round * 0.025)))
    axis.set_xlim(-main_x_padding, final_round + main_x_padding)
    axis.set_xticks(range(0, final_round + 1, 50))
    axis.set_ylim(0, 100)
    axis.grid(True, linestyle="--", linewidth=0.7, alpha=0.35)
    axis.legend(
        loc="upper left",
        ncol=2,
        fontsize=8.5,
        framealpha=0.94,
        facecolor="white",
    )

    inset = axis.inset_axes([0.42, 0.11, 0.43, 0.40])
    inset.set_facecolor("white")
    zoom_values = []
    for method, rounds, smoothed in plotted:
        style = STYLES[method]
        inset.plot(rounds, smoothed, **style)
        selected_values = [
            value for round_num, value in zip(rounds, smoothed)
            if zoom_start <= round_num <= final_round
        ]
        zoom_values.extend(selected_values)

    zoom_range = max(zoom_values) - min(zoom_values)
    padding = max(0.5, 0.08 * zoom_range)
    zoom_y_min = max(0.0, min(zoom_values) - padding)
    zoom_y_max = min(100.0, max(zoom_values) + padding)
    inset.set_xlim(zoom_start, final_round)
    inset.margins(x=0)
    inset.set_ylim(zoom_y_min, zoom_y_max)
    inset.set_title(f"Rounds {zoom_start}-{final_round}", fontsize=9, pad=4)
    inset.set_xlabel("Round", fontsize=8)
    inset.set_ylabel("Accuracy (%)", fontsize=8)
    zoom_ticks = [zoom_start]
    zoom_ticks.extend(
        range(((zoom_start + 4) // 5) * 5, final_round + 1, 5)
    )
    if zoom_ticks[-1] != final_round:
        zoom_ticks.append(final_round)
    inset.set_xticks(sorted(set(zoom_ticks)))
    inset.xaxis.set_major_formatter(FormatStrFormatter("%d"))
    inset.yaxis.set_major_locator(MultipleLocator(1.0))
    inset.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    inset.tick_params(axis="both", labelsize=7.5)
    inset.grid(True, linestyle="--", linewidth=0.55, alpha=0.35)

    axis.add_patch(
        Rectangle(
            (zoom_start, max(0.0, min(zoom_values) - padding)),
            final_round - zoom_start,
            zoom_y_max - zoom_y_min,
            fill=False,
            edgecolor="#000000",
            linewidth=1.1,
            alpha=0.9,
        )
    )
    connector_style = {
        "color": "#000000",
        "linewidth": 1.1,
        "linestyle": "-",
        "alpha": 0.9,
        "clip_on": False,
        "zorder": 2,
    }
    figure.add_artist(
        ConnectionPatch(
            xyA=(zoom_start, zoom_y_min),
            coordsA="data",
            axesA=axis,
            xyB=(zoom_start, zoom_y_max),
            coordsB="data",
            axesB=inset,
            **connector_style,
        )
    )
    figure.add_artist(
        ConnectionPatch(
            xyA=(final_round, zoom_y_min),
            coordsA="data",
            axesA=axis,
            xyB=(final_round, zoom_y_max),
            coordsB="data",
            axesB=inset,
            **connector_style,
        )
    )

    figure.tight_layout()
    output_dir = RESULTS / "combined"
    output_dir.mkdir(parents=True, exist_ok=True)
    for suffix, options in (("png", {"dpi": 220}), ("pdf", {})):
        output = output_dir / f"{filename_stem}.{suffix}"
        figure.savefig(output, bbox_inches="tight", **options)
        print(f"Saved: {output}")
    plt.close(figure)


def main():
    available = []
    summary = []
    for method, label in METHODS:
        path = RESULTS / method / "accuracy_log.csv"
        if not path.exists():
            print(f"Skip missing result: {path}")
            continue
        rows = read_rows(path)
        if not rows:
            continue
        available.append((method, label, rows))
        final = rows[-1]
        summary.append(
            [
                method,
                label,
                final["accuracy"],
                final["clean_accuracy"],
                final["asr"],
            ]
        )

    if not available:
        raise FileNotFoundError("No CIFAR-10 experiment logs found under results/")

    plot_metric(
        available,
        "accuracy",
        "Backdoor Testset Accuracy (%)",
        "all_methods_accuracy_with_final20_zoom",
    )

    summary_path = RESULTS / "combined" / "final_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["method", "label", "accuracy", "clean_accuracy", "asr"])
        writer.writerows(summary)
    print(f"Saved: {summary_path}")


if __name__ == "__main__":
    main()
