"""Regenerate the experiment figures of the paper (Figs. 2 and 4-7) from the data in results/.

Usage (from the repository root):

    python figures/scripts/make_paper_figures.py

Output: figures/regenerated/, using the same file names as the PDFs in figures/.

How it works: each plotting script in code/<setting>/plotting/ is loaded as source text, only the
data paths, output paths and paper styling (no in-figure titles, figure and font sizes for a 2x2
subfigure grid, one shared legend per row) are replaced (every replacement must hit, otherwise the
script stops), and the result is executed. Data, colours and line styles are those of the original
plotting scripts. Figs. 1 and 3 are drawn by draw_backdoor_attack.py and save_vote_flowchart_paper.py.
"""

import ast
import csv
import json
import shutil
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

# Journal requirement: line art as vector PDF with embedded fonts.
# Every PNG saved by the original plotting code is also written as a PDF (TrueType fonts embedded).
import matplotlib.figure as _mfig

_orig_savefig = _mfig.Figure.savefig


def _savefig_with_pdf(self, fname, *args, **kwargs):
    with matplotlib.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42}):
        _orig_savefig(self, fname, *args, **kwargs)
        path = Path(str(fname))
        if path.suffix.lower() == ".png":
            pdf_kwargs = {k: v for k, v in kwargs.items() if k != "dpi"}
            _orig_savefig(self, path.with_suffix(".pdf"), *args, **pdf_kwargs)


_mfig.Figure.savefig = _savefig_with_pdf


def copy_fig(src, dst):
    """Copy a PNG figure and its PDF twin."""
    shutil.copy(src, dst)
    src_pdf = Path(src).with_suffix(".pdf")
    if not src_pdf.exists():
        raise RuntimeError(f"PDF version missing for {src}")
    shutil.copy(src_pdf, Path(dst).with_suffix(".pdf"))

REPO = Path(__file__).resolve().parents[2]
CODE = REPO / "code"
RES = REPO / "results"
OUT = REPO / "figures" / "regenerated"
TMP = Path(tempfile.mkdtemp(prefix="save_regen_"))

YLABEL_BD = "Backdoor-Test Accuracy (%)"

# Paper styling for the all-methods accuracy figures (titles removed, larger fonts).
ACC_STYLE = {
    "figsize=(11, 8.2)": "figsize=(6.4, 4.6)",
    "inset_axes([0.42, 0.11, 0.43, 0.40])": "inset_axes([0.42, 0.20, 0.43, 0.36])",
    "    axis.set_title(\n": "    (lambda *a, **k: None)(\n",
    # per-panel legend removed; handles are collected for one shared legend (legend_accuracy.pdf)
    "    axis.legend(\n": "    LEGEND_SINK.append(axis.get_legend_handles_labels())\n    (lambda *a, **k: None)(\n",
    "inset.yaxis.set_major_locator(MultipleLocator(1.0))":
        "inset.yaxis.set_major_locator(__import__('matplotlib.ticker').ticker.MaxNLocator(nbins=6))",
    'inset.set_title(f"Rounds {zoom_start}-{final_round}", fontsize=9, pad=4)':
        'inset.set_title(f"Rounds {zoom_start}-{final_round}", fontsize=10, pad=3, backgroundcolor="white")',
    'inset.set_xlabel("Round", fontsize=8)': 'inset.set_xlabel("Round", fontsize=9.5)',
    'inset.set_ylabel("Accuracy (%)", fontsize=8)': 'inset.set_ylabel("Accuracy (%)", fontsize=9.5)',
    'inset.tick_params(axis="both", labelsize=7.5)': 'inset.tick_params(axis="both", labelsize=9)',
    '"Backdoor Testset Accuracy (%)"': "YLABEL_BD",
    '"ytick.color": "#1a1a1a",': '"ytick.color": "#1a1a1a",\n        "font.size": 12.5,\n        "axes.labelsize": 13.5,\n        "xtick.labelsize": 12,\n        "ytick.labelsize": 12,',
}
# Paper styling for the poison-ratio figures.
POISON_STYLE = {
    '"font.family": "DejaVu Serif",': '"font.family": "DejaVu Sans",',
    '"font.size": 10,': '"font.size": 12,',
    '"axes.labelsize": 10,': '"axes.labelsize": 13,',
    '"legend.fontsize": 9,': '"legend.fontsize": 11,',
    '"xtick.labelsize": 9,': '"xtick.labelsize": 12,',
    '"ytick.labelsize": 9,': '"ytick.labelsize": 12,',
    "figsize=(7.8, 4.8)": "figsize=(6.4, 4.6)",
    "figure.subplots_adjust(left=0.11, right=0.98, bottom=0.14, top=0.84)":
        "figure.subplots_adjust(left=0.12, right=0.98, bottom=0.13, top=0.97)",
    'axis.set_ylabel("Accuracy (%)")': 'axis.set_ylabel("Backdoor-Test Accuracy (%)")',
    "    figure.suptitle(": "    (lambda *a, **k: None)(",
}
# Paper styling for the selection-probability figures.
SEL_STYLE = {
    "figsize=(10, 6)": "figsize=(6.4, 4.6)",
    'plt.legend(loc="best", fontsize=8)':
        '',  # per-panel legend removed; shared legend in legend_selection.pdf
}
SEL_RC = {"font.size": 12.5, "axes.labelsize": 13.5, "xtick.labelsize": 12, "ytick.labelsize": 12}

# Legend labels in the all-methods accuracy figures (1-4).
ACC_LABELS = {
    '"No Compression No Attack"': '"Full-Precision (No Attack)"',
    '"Compression No Attack"': '"SignSGD-MV (No Attack)"',
    '"NoQuant-FullGrad"': '"Full-Precision (No Defense)"',
}
# Legend labels in the poison-ratio figures (5-8).
POISON_LABELS = {
    '"SAGA-MV"': '"SAGA+MV"',
}
# Y-axis rows of the heatmap (13); SignSGD-MV and SignSGD-FD stay unchanged.
HEATMAP_LABELS = {
    "NoQuant-Clean": "Full-Precision (No Attack)",
    "Original": "SignSGD-MV (No Attack)",
    "NoQuant-FullGrad": "Full-Precision (No Defense)",
    "SAGA-MV": "SAGA+MV",
}


def patched(path, replacements):
    source = path.read_text(encoding="utf-8")
    for old, new in replacements.items():
        if old not in source:
            raise RuntimeError(f"Expected text not found in {path}: {old}")
        source = source.replace(old, new)
    return source


def run_source(source, path, extra=None):
    # Each original script ran in its own process; reset global style so settings don't leak between them.
    matplotlib.rcdefaults()
    matplotlib.use("Agg")
    namespace = {"__file__": str(path), "__name__": "regen_module"}
    namespace.update(extra or {})
    exec(compile(source, str(path), "exec"), namespace)
    return namespace


def accuracy_figures():
    jobs = {
        "fig4a_accuracy_mnist_iid": "mnist_iid",
        "fig4b_accuracy_cifar_iid": "cifar_iid",
        "fig5a_accuracy_mnist_noniid": "mnist_noniid",
        "fig5b_accuracy_cifar_noniid": "cifar_noniid",
    }
    for tag, setting in jobs.items():
        script = CODE / setting / "plotting" / "plot_all_results.py"
        out_dir = TMP / f"acc_{tag}"
        out_dir.mkdir()
        replacements = dict(ACC_LABELS)
        replacements.update(ACC_STYLE)
        replacements['RESULTS = ROOT / "results"'] = "RESULTS = RESULTS_DIR"
        replacements['output_dir = RESULTS / "combined"'] = "output_dir = OUT_DIR"
        replacements['summary_path = RESULTS / "combined" / "final_summary.csv"'] = (
            'summary_path = OUT_DIR / "final_summary.csv"'
        )
        ns = run_source(patched(script, replacements), script,
                        {"OUT_DIR": out_dir, "YLABEL_BD": YLABEL_BD, "LEGEND_SINK": LEGEND_SINK,
                         "RESULTS_DIR": RES / "1_main_comparison" / setting})
        ns["main"]()
        copy_fig(
            out_dir / "all_methods_accuracy_with_final20_zoom.png",
            OUT / f"{tag}.png",
        )


def poison_ratio_figures():
    script = CODE / "mnist_iid" / "plotting" / "plot_poison_ratio_summary.py"
    out_dir = TMP / "poison_mnist_iid"
    out_dir.mkdir()
    ns = run_source(patched(script, {**POISON_LABELS, **POISON_STYLE}), script)
    ns["INPUT_CSV"] = RES / "2_poison_ratio" / "mnist_iid_poison_ratio_summary.csv"
    ns["OUTPUT_PNG"] = out_dir / "poison_ratio_summary.png"
    ns["OUTPUT_PDF"] = out_dir / "poison_ratio_summary.pdf"
    ns["main"]()
    copy_fig(ns["OUTPUT_PNG"], OUT / "fig6a_poison_ratio_mnist_iid.png")

    script = Path(__file__).resolve().parent / "plot_poison_ratio_summaries.py"
    replacements = dict(POISON_LABELS)
    replacements.update(POISON_STYLE)
    replacements['output_png = csv_path.with_suffix(".png")'] = (
        'output_png = OUT_DIRS[csv_path] / "poison_ratio_summary.png"'
    )
    replacements['output_pdf = csv_path.with_suffix(".pdf")'] = (
        'output_pdf = OUT_DIRS[csv_path] / "poison_ratio_summary.pdf"'
    )
    names = {
        "mnist_noniid": "fig6b_poison_ratio_mnist_noniid.png",
        "cifar_iid": "fig6c_poison_ratio_cifar_iid.png",
        "cifar_noniid": "fig6d_poison_ratio_cifar_noniid.png",
    }
    out_dirs = {}
    ns = run_source(patched(script, replacements), script, {"OUT_DIRS": out_dirs})
    for csv_path, _ in ns["DATASETS"]:
        folder = csv_path.name.replace("_poison_ratio_summary.csv", "")
        out_dirs[csv_path] = TMP / f"poison_{folder}"
        out_dirs[csv_path].mkdir()
    ns["main"]()
    for csv_path, out_dir in out_dirs.items():
        copy_fig(out_dir / "poison_ratio_summary.png", OUT / names[csv_path.name.replace("_poison_ratio_summary.csv", "")])


def selection_figures():
    unified = "SAVE-Vote Client Selection Probabilities"
    jobs = {
        "fig4d_selection_prob_cifar_iid": ("cifar_iid", "CIFAR-10 IID SAVE-Vote Client Selection Probabilities",
                     f"CIFAR-10 IID {unified}"),
        "fig5d_selection_prob_cifar_noniid": ("cifar_noniid", "CIFAR-10 Non-IID SAVE-Vote Client Selection Probabilities",
                        f"CIFAR-10 Non-IID {unified}"),
        "fig5c_selection_prob_mnist_noniid": ("mnist_noniid", "MNIST Non-IID SAVE-Vote Client Selection Probabilities",
                        f"MNIST Non-IID {unified}"),
    }
    csv.field_size_limit(10**9)
    for tag, (setting, old_title, new_title) in jobs.items():
        script = CODE / setting / "SAVE-Vote.py"
        tree = ast.parse(script.read_text(encoding="utf-8"))
        func = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "plot_selection_probabilities"
        )
        func_source = ast.get_source_segment(script.read_text(encoding="utf-8"), func)
        if old_title not in func_source:
            raise RuntimeError(f"Title not found in {script}")
        func_source = func_source.replace(f'    plt.title("{old_title}")\n', '')
        for old, new in SEL_STYLE.items():
            if old not in func_source:
                raise RuntimeError(f"{old} not found in {script}")
            func_source = func_source.replace(old, new)
        header = "from pathlib import Path\nimport matplotlib.pyplot as plt\n"
        ns = run_source(header + func_source, script)
        matplotlib.rcParams.update(SEL_RC)

        result_dir = RES / "1_main_comparison" / setting / "save_vote"
        with (result_dir / "save_vote_state_log.csv").open(encoding="utf-8") as file:
            history = [json.loads(row["selection_probabilities"]) for row in csv.DictReader(file)]
        config = json.loads((result_dir / "config.json").read_text())
        out_dir = TMP / f"sel_{tag}"
        out_dir.mkdir()

        class Cfg:
            num_clients = config["num_clients"]
            poisoned_client_ids = config["poisoned_client_ids"]
            output_dir = str(out_dir)

        ns["plot_selection_probabilities"](history, Cfg)
        copy_fig(out_dir / "selection_probabilities.png", OUT / f"{tag}.png")

    # MNIST IID uses the synced-results script; title unified with the other three.
    script = CODE / "mnist_iid" / "plotting" / "plot_save_synced.py"
    out_dir = TMP / "sel_mnistiid"
    out_dir.mkdir()
    replacements = {
        'ROOT = Path(__file__).resolve().parent.parent / "results" / "save_vote"': "ROOT = SYNC_DIR",
        '           title="MNIST IID SAVE-Vote Selection Probabilities (50% Poisoning)",\n': '',
        'ax.legend(loc="best", fontsize=8)': '',
        'fig, ax = plt.subplots(figsize=(10, 6))\n    rounds': 'fig, ax = plt.subplots(figsize=(6.4, 4.6))\n    rounds',
        'fig.savefig(ROOT / "accuracy_curve.png"': 'fig.savefig(OUT_DIR / "accuracy_curve.png"',
        'fig.savefig(ROOT / "selection_probabilities.png"': 'fig.savefig(OUT_DIR / "selection_probabilities.png"',
    }
    ns = run_source(patched(script, replacements), script, {"OUT_DIR": out_dir, "SYNC_DIR": RES / "1_main_comparison" / "mnist_iid" / "save_vote"})
    matplotlib.rcParams.update(SEL_RC)
    ns["main"]()
    copy_fig(out_dir / "selection_probabilities.png", OUT / "fig4c_selection_prob_mnist_iid.png")


def heatmap_figure():
    script = CODE / "mnist_iid" / "plotting" / "plot_per_class_heatmap.py"
    ns = run_source(script.read_text(encoding="utf-8"), script)
    original_read_rows = ns["read_rows"]
    seen = set()

    def read_rows_renamed(path):
        rows = original_read_rows(path)
        for row in rows:
            seen.add(row["label"])
            row["label"] = HEATMAP_LABELS.get(row["label"], row["label"])
        return rows

    ns["read_rows"] = read_rows_renamed
    out_dir = TMP / "heatmap"
    ns["build_single_heatmap"](RES / "3_per_class_backdoor" / "mnist_iid" / "all_methods_per_class.csv", out_dir)
    missing = set(HEATMAP_LABELS) - seen
    if missing:
        raise RuntimeError(f"Heatmap labels not found in CSV: {missing}")
    copy_fig(out_dir / "acc_bd_heatmap.png", OUT / "fig7_per_class_heatmap.png")


def umap_figure():
    """Fig. 2: replot the cached UMAP coordinates (no feature extraction or UMAP rerun)."""
    script = CODE / "mnist_iid" / "plotting" / "replot_umap_paper.py"
    out_dir = TMP / "umap"
    out_dir.mkdir()
    replacements = {
        'RESULT_DIR = HERE / "results" / "backdoor_vs_gaussian_data_umap"': "RESULT_DIR = UMAP_DIR",
        'OUT = RESULT_DIR / "features_umap_paper.png"': 'OUT = OUT_DIR / "features_umap_paper.png"',
    }
    run_source(patched(script, replacements), script,
               {"UMAP_DIR": RES / "5_feature_umap", "OUT_DIR": out_dir})
    copy_fig(out_dir / "features_umap_paper.png", OUT / "fig2_feature_umap.png")


LEGEND_SINK = []
LEGEND_FONTSIZE = 12  # same size as the tick labels of the panels


def _save_legend(handles, labels, ncol, stem):
    import matplotlib.pyplot as plt
    figure = plt.figure(figsize=(6, 1))
    figure.legend(handles, labels, loc="center", ncol=ncol, frameon=False,
                  fontsize=LEGEND_FONTSIZE, handlelength=2.6, columnspacing=1.6)
    for ext, opts in (("pdf", {}), ("png", {"dpi": 300})):
        figure.savefig(OUT / f"{stem}.{ext}", bbox_inches="tight", pad_inches=0.02, **opts)
    plt.close(figure)


def legend_figures():
    """One shared legend per row of the paper figures instead of one legend per panel."""
    from matplotlib.lines import Line2D
    matplotlib.rcdefaults()
    matplotlib.rcParams.update({"font.size": 12.5})
    first = LEGEND_SINK[0]
    for other in LEGEND_SINK[1:]:
        if other[1] != first[1]:
            raise RuntimeError(f"Accuracy legends differ between datasets: {other[1]} vs {first[1]}")
    _save_legend(first[0], first[1], 4, "fig4_5_legend_accuracy")
    # All benign clients share one style and all poisoned clients share another,
    # so the selection-probability legend only needs these two entries.
    handles = [Line2D([], [], color="#1f77b4", linestyle="-", linewidth=1.6),
               Line2D([], [], color="#d62728", linestyle="--", linewidth=1.6)]
    _save_legend(handles, ["Benign clients", "Poisoned clients"], 2, "fig4_5_legend_selection")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    accuracy_figures()
    legend_figures()
    poison_ratio_figures()
    selection_figures()
    heatmap_figure()
    umap_figure()  # last: replot_umap_paper.py patches Axes.legend globally
    shutil.rmtree(TMP)
    produced = sorted(path.name for path in OUT.glob("*.png"))
    print(f"\n{len(produced)} figures written to {OUT}:")
    for name in produced:
        print(f"  {name}")


if __name__ == "__main__":
    main()
