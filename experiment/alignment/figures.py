"""Plot mean test accuracy at measured ten-round checkpoints."""
from __future__ import annotations

from collections import defaultdict
from statistics import mean

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FormatStrFormatter

from experiment.alignment.prepare import ROOT
from experiment.order.train import PANELS, require
from experiment.submission.common import read_csv
from msl.protocol import SEEDS

DATASETS = {"pamap2": "PAMAP2", "dsads": "DSADS", "cremad": "CREMA-D"}
STYLES = {"original": ("Original label-only", "#465366", (0, (5, 2)), "s"),
          "label_only": ("New shards, label-only", "#8a63af", (0, (4, 2, 1, 2)), "x"),
          "permuted": ("Within-class shift", "#c36a19", (0, (1, 2)), "^"),
          "aligned": ("Matched sample IDs", "#007c70", "-", "o")}
POLICIES = {"shuffle": "Rotation", "cycle": "Cycle matching"}


def plot(root=ROOT):
    data = defaultdict(list)
    for r in read_csv(root / "tables/curves.csv"):
        data[r["dataset"], r["policy"], r["arm"], int(r["round"])].append(float(r["accuracy_pct"]))
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#a9b6c4",
                         "axes.labelcolor": "#34465b", "text.color": "#14314d", "xtick.color": "#425267",
                         "ytick.color": "#425267", "pdf.fonttype": 42, "font.size": 10})
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), sharey="col", sharex=True)
    fig.subplots_adjust(top=.795, bottom=.15, left=.093, right=.975, wspace=.23, hspace=.19)
    fig.text(.035, .939, "Test accuracy by training protocol", size=17, weight="bold")
    legend = [Line2D([], [], color=color, ls=style, marker=marker, ms=5, lw=2, label=name)
              for name, color, style, marker in STYLES.values()]
    fig.legend(handles=legend, frameon=False, loc="upper left", bbox_to_anchor=(.025, .918), ncol=4)
    steps = list(range(10, 201, 10))
    for col, (ds, title) in enumerate(DATASETS.items()):
        n = PANELS[ds]*len(SEEDS)
        axes[0, col].set_title(f"{title}   /   n = {n}", weight="bold", pad=10)
        for i, (policy, label) in enumerate(POLICIES.items()):
            ax = axes[i, col]
            ax.grid(axis="y", color="#dce4e9", lw=.8)
            ax.set_axisbelow(True)
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%g%%"))
            ax.set_xticks([10, 50, 100, 150, 200])
            if not col:
                ax.set_ylabel(label, labelpad=11, weight="bold", fontsize=11)
            for arm, (_, color, style, marker) in STYLES.items():
                entries = [data[ds, policy, arm, t] for t in steps]
                require(all(len(a) == n for a in entries), (ds, policy, arm))
                ax.plot(steps, [mean(a) for a in entries], lw=1.95, color=color, ls=style,
                        marker=marker, ms=4.8, markevery=[4, 9, 14, 19])
    fig.text(.53, .081, "Training round", ha="center", fontsize=11)
    fig.text(.035, .021, "Means over paired folds and seeds, measured every 10 rounds. "
             "Matched IDs and within-class shifts use identical clients, weights at initialization and batches.",
             size=9, color="#465366")
    for suffix in ("png", "pdf"):
        fig.savefig(root / f"accuracy.{suffix}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot()
