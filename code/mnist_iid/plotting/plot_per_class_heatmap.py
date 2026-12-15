"""Build one Acc_bd heatmap from MNIST IID per-class backdoor results.

This script only reads existing CSV results. It does not run training.
Outputs are written under results/per_class_all_to_one/heatmaps/ by default.
"""

import argparse
import csv
import html
from copy import copy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# plotting/ lives inside the setting folder; results are written to <setting>/results
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = ROOT / "results" / "per_class_all_to_one" / "all_methods_per_class.csv"
DEFAULT_OUTPUT_DIR = ROOT / "results" / "per_class_all_to_one" / "heatmaps"

METRICS = [
    ("clean_accuracy", "Clean Accuracy (%)", "good"),
    ("acc_bd", "Acc_bd (%)", "good"),
    ("asr", "ASR (%)", "bad"),
]


def read_rows(path):
    with path.open("r", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def method_order(rows):
    seen = []
    labels = {}
    for row in rows:
        method = row["method"]
        if method not in labels:
            seen.append(method)
            labels[method] = row["label"]
    return seen, labels


def parse_value(raw):
    if raw is None or raw == "":
        return None
    return float(raw)


def pivot(rows, metric):
    methods, labels = method_order(rows)
    classes = sorted({int(row["class"]) for row in rows})
    values = {method: {class_id: None for class_id in classes} for method in methods}
    for row in rows:
        values[row["method"]][int(row["class"])] = parse_value(row[metric])
    return methods, labels, classes, values


def blend_channel(start, end, t):
    return int(round(start + (end - start) * t))


def color_for_value(value, mode):
    if value is None:
        return "#f1f3f5", "#6c757d"
    t = max(0.0, min(1.0, value / 100.0))
    if mode == "bad":
        low = (239, 252, 245)
        high = (190, 24, 93)
    else:
        low = (255, 247, 237)
        high = (4, 120, 87)
    rgb = tuple(blend_channel(low[i], high[i], t) for i in range(3))
    luminance = (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]) / 255
    text = "#ffffff" if luminance < 0.52 else "#111827"
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}", text


def format_value(value):
    return "N/A" if value is None else f"{value:.2f}"


def write_pivot_csv(output_dir, metric, methods, labels, classes, values):
    path = output_dir / f"{metric}_heatmap.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["method", "label", *[f"class_{class_id}" for class_id in classes]])
        for method in methods:
            writer.writerow(
                [
                    method,
                    labels[method],
                    *[format_value(values[method][class_id]) for class_id in classes],
                ]
            )
    return path


def render_html_table(title, metric, mode, methods, labels, classes, values):
    parts = [
        f"<section>",
        f"<h2>{html.escape(title)}</h2>",
        '<table class="heatmap">',
        "<thead><tr><th>Method</th>",
    ]
    for class_id in classes:
        parts.append(f"<th>{class_id}</th>")
    parts.append("</tr></thead><tbody>")
    for method in methods:
        parts.append(f"<tr><th>{html.escape(labels[method])}</th>")
        for class_id in classes:
            value = values[method][class_id]
            background, foreground = color_for_value(value, mode)
            label = format_value(value)
            parts.append(
                '<td style="background: '
                f"{background}; color: {foreground};"
                f'">{html.escape(label)}</td>'
            )
        parts.append("</tr>")
    parts.append("</tbody></table></section>")
    return "\n".join(parts)


def write_html(output_dir, sections):
    path = output_dir / "per_class_heatmaps.html"
    body = "\n".join(sections)
    document = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>MNIST IID Per-Class Backdoor Heatmaps</title>
  <style>
    body {{
      margin: 28px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      color: #111827;
      background: #ffffff;
    }}
    h1 {{
      margin: 0 0 8px;
      font-size: 24px;
      font-weight: 700;
    }}
    .note {{
      margin: 0 0 28px;
      color: #4b5563;
      font-size: 14px;
    }}
    section {{
      margin: 0 0 34px;
    }}
    h2 {{
      margin: 0 0 10px;
      font-size: 18px;
    }}
    table.heatmap {{
      border-collapse: collapse;
      border: 1px solid #d1d5db;
      font-size: 13px;
    }}
    table.heatmap th,
    table.heatmap td {{
      border: 1px solid #d1d5db;
      min-width: 74px;
      height: 34px;
      padding: 0 8px;
      text-align: center;
      font-variant-numeric: tabular-nums;
    }}
    table.heatmap th:first-child {{
      min-width: 150px;
      text-align: left;
      background: #f8fafc;
      position: sticky;
      left: 0;
    }}
    table.heatmap thead th {{
      background: #f8fafc;
      font-weight: 700;
    }}
  </style>
</head>
<body>
  <h1>MNIST IID Per-Class Backdoor Heatmaps</h1>
  <p class="note">Columns are original digit classes. N/A means the target class has no triggered-test metric.</p>
  {body}
</body>
</html>
"""
    path.write_text(document, encoding="utf-8")
    return path


def svg_escape(value):
    return html.escape(str(value), quote=True)


def write_svg(output_dir, metric, title, mode, methods, labels, classes, values):
    left = 180
    top = 62
    cell_w = 74
    cell_h = 38
    header_h = 28
    width = left + cell_w * len(classes) + 24
    height = top + header_h + cell_h * len(methods) + 30
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="24" y="32" font-family="Arial, sans-serif" font-size="20" font-weight="700">{svg_escape(title)}</text>',
        '<text x="24" y="52" font-family="Arial, sans-serif" font-size="12" fill="#4b5563">Columns are original digit classes.</text>',
    ]
    for index, class_id in enumerate(classes):
        x = left + index * cell_w
        parts.append(f'<rect x="{x}" y="{top}" width="{cell_w}" height="{header_h}" fill="#f8fafc" stroke="#d1d5db"/>')
        parts.append(
            f'<text x="{x + cell_w / 2:.1f}" y="{top + 19}" '
            'font-family="Arial, sans-serif" font-size="13" font-weight="700" text-anchor="middle">'
            f"{class_id}</text>"
        )
    for row_index, method in enumerate(methods):
        y = top + header_h + row_index * cell_h
        parts.append(f'<rect x="24" y="{y}" width="{left - 24}" height="{cell_h}" fill="#f8fafc" stroke="#d1d5db"/>')
        parts.append(
            f'<text x="32" y="{y + 24}" font-family="Arial, sans-serif" font-size="12" font-weight="700">'
            f"{svg_escape(labels[method])}</text>"
        )
        for col_index, class_id in enumerate(classes):
            x = left + col_index * cell_w
            value = values[method][class_id]
            background, foreground = color_for_value(value, mode)
            parts.append(f'<rect x="{x}" y="{y}" width="{cell_w}" height="{cell_h}" fill="{background}" stroke="#d1d5db"/>')
            parts.append(
                f'<text x="{x + cell_w / 2:.1f}" y="{y + 24}" '
                f'font-family="Arial, sans-serif" font-size="12" fill="{foreground}" text-anchor="middle">'
                f"{svg_escape(format_value(value))}</text>"
            )
    parts.append("</svg>")
    path = output_dir / f"{metric}_heatmap.svg"
    path.write_text("\n".join(parts), encoding="utf-8")
    return path


def write_single_accbd_heatmap(output_dir, methods, labels, classes, values):
    matrix = np.asarray(
        [[values[method][class_id] for class_id in classes] for method in methods],
        dtype=np.float64,
    )
    masked = np.ma.masked_invalid(matrix)
    cmap = copy(plt.cm.Blues)
    cmap.set_bad("#eef1f5")

    with plt.rc_context(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 11,
            "axes.titlesize": 16,
            "axes.titleweight": "normal",
            "axes.labelsize": 12,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
        }
    ):
        figure, axis = plt.subplots(figsize=(11.2, 5.8), constrained_layout=True)
        image = axis.imshow(
            masked,
            cmap=cmap,
            vmin=0.0,
            vmax=100.0,
            aspect="auto",
            interpolation="nearest",
        )

        axis.set_xticks(np.arange(len(classes)))
        axis.set_xticklabels([str(class_id) for class_id in classes])
        axis.set_yticks(np.arange(len(methods)))
        axis.set_yticklabels([labels[method] for method in methods])
        axis.set_xlabel("Original Digit Class", labelpad=9)
        axis.set_ylabel("Method", labelpad=10)
        axis.set_xticks(np.arange(-0.5, len(classes), 1), minor=True)
        axis.set_yticks(np.arange(-0.5, len(methods), 1), minor=True)
        axis.grid(which="minor", color="#ffffff", linewidth=1.25)
        axis.tick_params(which="minor", bottom=False, left=False)
        axis.tick_params(axis="both", which="major", length=0, pad=7)
        for spine in axis.spines.values():
            spine.set_visible(False)

        missing_mask = np.ma.getmaskarray(masked)
        for row_index in range(len(methods)):
            for col_index in range(len(classes)):
                if missing_mask[row_index, col_index]:
                    text = "—"
                    text_color = "#64748b"
                    font_size = 12
                else:
                    value = matrix[row_index, col_index]
                    red, green, blue, _ = cmap(image.norm(value))
                    luminance = 0.299 * red + 0.587 * green + 0.114 * blue
                    text = f"{value:.1f}"
                    text_color = "#ffffff" if luminance < 0.55 else "#172033"
                    font_size = 9.5
                axis.text(
                    col_index,
                    row_index,
                    text,
                    ha="center",
                    va="center",
                    fontsize=font_size,
                    fontweight="medium",
                    color=text_color,
                )

        colorbar = figure.colorbar(image, ax=axis, fraction=0.035, pad=0.025)
        colorbar.set_label(r"$Acc_{bd}$ (%)", rotation=90, labelpad=12)
        colorbar.set_ticks([0, 20, 40, 60, 80, 100])
        colorbar.outline.set_visible(False)
        colorbar.ax.tick_params(length=0, pad=5)

        path = output_dir / "acc_bd_heatmap.png"
        figure.savefig(path, dpi=320, bbox_inches="tight", facecolor="white")
        plt.close(figure)
    return path


def build_single_heatmap(input_csv, output_dir):
    rows = read_rows(input_csv)
    output_dir.mkdir(parents=True, exist_ok=True)
    methods, labels, classes, values = pivot(rows, "acc_bd")
    return [write_single_accbd_heatmap(output_dir, methods, labels, classes, values)]


def build_parser():
    parser = argparse.ArgumentParser(
        description="Create one Acc_bd per-class heatmap from MNIST IID backdoor CSV results."
    )
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser


def main():
    args = build_parser().parse_args()
    written = build_single_heatmap(args.input_csv.resolve(), args.output_dir.resolve())
    for path in written:
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
