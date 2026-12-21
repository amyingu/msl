"""Actual ID coverage over time and paired final accuracies vs fixed matching."""
from __future__ import annotations

from statistics import mean

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator

from experiment.alignment.rotation import ROOT
from experiment.order.train import PANELS, require
from experiment.submission.common import read_csv
from msl.protocol import SEEDS


DATASETS = {"pamap2": "PAMAP2", "dsads": "DSADS", "cremad": "CREMA-D"}
SERIES = [("cycle", "Fixed cycle matching", "#48556d", "--", "s"),
          ("rotate_cycle", "Alternating covers", "#b65a13", ":", "^"),
          ("adaptive", "Adaptive matching", "#007b73", "-", "o")]


def plot():
    runs, curves = (read_csv(ROOT / "tables" / f"{p}.csv") for p in ("runs", "curves"))
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b6c4cf",
                         "axes.labelcolor": "#213c56", "text.color": "#19334c", "xtick.color": "#425267",
                         "ytick.color": "#425267", "pdf.fonttype": 42, "font.size": 10})
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 7.4), gridspec_kw={"height_ratios": [1.25, 1]})
    fig.subplots_adjust(top=.805, bottom=.15, left=.084, right=.975, wspace=.23, hspace=.42)
    fig.text(.032, .938, "Cross-cycle matching   /   Training coverage and test accuracy", size=16, weight="bold")
    steps = list(range(0, 201, 10))
    for col, (ds, name) in enumerate(DATASETS.items()):
        top, bottom = axes[:, col]
        n = PANELS[ds]*len(SEEDS)
        top.set_title(f"{name}    (n = {n})", pad=10, weight="bold")
        for ax in (top, bottom):
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#dce4e9", lw=.8)
        top.set_xticks([0, 50, 100, 150, 200])
        top.set_xlabel("Training round")
        top.set_ylim(0, 100)
        top.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        if col == 0:
            top.set_ylabel("Distinct training IDs seen", labelpad=8)
            bottom.set_ylabel("Accuracy change (pp)", labelpad=9)
        bottom.axhline(0, color="#788797", lw=1)
        bottom.set_xlim(-.55, 1.55)
        bottom.set_xticks([0, 1], ["Alternating", "Adaptive"])
        bottom.yaxis.set_major_locator(MaxNLocator(5))
        acc = {}
        for index, (p, label, color, ls, mark) in enumerate(SERIES):
            series = [r for r in curves if r["dataset"] == ds and r["policy"] == p]
            require(len(series) == n * len(steps), (ds, p))
            values = [mean(float(r["seen_pct"]) for r in series if int(r["round"]) == t) for t in steps]
            top.plot(steps, values, color=color, ls=ls, marker=mark, ms=5 if index!=1 else 8,
                     markevery=[4, 8, 12, 16, 20], lw=2, label=label)
            acc[p] = {(r["fold"], r["seed"]): float(r["accuracy_pct"])
                      for r in runs if r["dataset"] == ds and r["policy"] == p}
            if index:
                delta = [a - acc["cycle"][key] for key, a in acc[p].items()]
                x = index-1
                bottom.scatter([x + .37*(j/(n-1)-.5) for j in range(n)], delta, s=29, alpha=.62,
                               facecolor=color, edgecolor="white", lw=.5)
                bottom.plot([x-.28, x+.28], [mean(delta)]*2, color=color, lw=3)
                bottom.text(.25 + x*.5, 1.02, f"{mean(delta):+.2f} pp", transform=bottom.transAxes,
                            color=color, weight="bold", ha="center")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=3, frameon=False,
               loc="upper left", bbox_to_anchor=(.024, .916))
    fig.text(.033, .055, "The upper panels show mean cumulative coverage. Alternating and adaptive curves often overlap.", fontsize=9)
    fig.text(.033, .027, "The lower panels compare round 200 with fixed cycle matching. Dots show paired folds and seeds. Bars show means in percentage points (pp).", fontsize=9)
    for suffix in ("png", "pdf"):
        fig.savefig(ROOT / f"rotation.{suffix}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot()
