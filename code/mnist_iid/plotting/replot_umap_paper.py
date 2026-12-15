"""Replot the paper version of the MNIST feature UMAP from cached coordinates.

Point styles are reused unchanged from run_backdoor_gaussian_data_umap.plot_umap.
Changes for the paper: no in-figure title, legend label "Backdoor-triggered",
and annotations of the source-class clusters. No feature extraction / UMAP rerun.
"""
from pathlib import Path
import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})  # embed TrueType fonts in the PDF
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent.parent  # code/mnist_iid
sys.path.insert(0, str(HERE))
import run_backdoor_gaussian_data_umap as base  # noqa: E402

RESULT_DIR = HERE / "results" / "backdoor_vs_gaussian_data_umap"
COORDS = RESULT_DIR / "features_umap_coordinates.csv"
OUT = RESULT_DIR / "features_umap_paper.png"

# legend text is renamed in _legend below

df = pd.read_csv(COORDS)
emb = df[["umap_x", "umap_y"]].to_numpy()
labels = df["group"].tolist()

_orig_subplots = plt.subplots
_state = {}

def _subplots(*a, **k):
    fig, ax = _orig_subplots(*a, **k)
    _state["ax"] = ax
    ax.set_title = lambda *a_, **k_: None  # drop in-figure title
    return fig, ax

_orig_legend = matplotlib.axes.Axes.legend

def _legend(self, handles, names, **k):
    names = ["Backdoor-triggered" if n == "Backdoor Trigger" else n for n in names]
    leg = _orig_legend(self, handles, names, **k)
    # annotate the source-class clusters (benign + backdoor share a cluster)
    # label positions (data coords), placed beside each class cluster
    pos = {8: (-1.4, 9.75), 5: (-0.55, 5.6), 6: (11.0, 6.0)}
    for cls, (tx, ty) in pos.items():
        self.text(tx, ty, f"Class {cls}", ha="center", va="center", fontsize=12,
                  fontweight="bold", color="#333333", zorder=5,
                  bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#999999", lw=0.6))
    return leg

plt.subplots = _subplots
matplotlib.axes.Axes.legend = _legend
base.plot_umap(OUT, emb, labels, title="")
print("saved", OUT, OUT.with_suffix(".pdf"))
