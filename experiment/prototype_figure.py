"""Paired initialization and final-accuracy figures. Each point is a three-seed mean."""
import argparse
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiment.submission.common import DATA, TITLES, read_csv


def draw(root):
    rows = read_csv(root / "comparison/per_seed.csv")
    styles = [("msl_robust", "MSL-Robust", "#335a89", "s"),
              ("msl_proto", "Original prototype", "#bb6d31", "^"),
              ("msl_proto_split", "Single reference (40 steps)", "#878996", "x"),
              ("msl_proto_v2", "Multiple clients (40 steps)", "#008373", "o"),
              ("msl_proto_ridge", "Ridge head", "#865698", "D")]
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "font.family": "DejaVu Sans",
                         "text.color": "#19394b", "xtick.color": "#365569", "ytick.color": "#365569"})
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 5.1), sharey=True)
    fig.subplots_adjust(left=.062, right=.99, top=.75, bottom=.19, wspace=.07)
    fig.text(.02, .928, "Class prototypes improve the starting point more than the final score",
             fontsize=15, weight="bold")
    for i, ds in enumerate(DATA):
        ax = axes[i]
        for j, (method, label, color, marker) in enumerate(styles):
            trials = [r for r in rows if r["dataset"] == ds and r["method"] == method]
            assert len(trials) == 3
            points = [[float(r[f"acc_{step}"]) for r in trials] for step in (0, 10, 20, 200)]
            x = [k + (j - 2) * .132 for k in range(4)]
            ax.errorbar(x, list(map(mean, points)), yerr=list(map(stdev, points)),
                        color=color, fmt=marker, label=label, ms=5, lw=1.3, capsize=2)
            if i == 0:
                ax.set_ylabel("Test accuracy (%)")
            if j == 0:
                ax.annotate(f"{mean(points[0]):.1f}%", (x[0], 73.2), ha="center", fontsize=9, color=color)
                ax.annotate("", xy=(x[0], 71.2), xytext=(x[0], 72.9),
                            arrowprops={"arrowstyle":"->", "color":color, "lw":1.2})
        ax.set_title(TITLES[ds], weight="bold", pad=9)
        ax.set_xticks(range(4), ["Init.", "R10", "R20", "R200"])
        ax.set_xlim(-.5, 3.5)
        ax.set_ylim(71, 98)
        ax.axvspan(2.5, 3.5, color="#e8f4f1", zorder=-1)
        ax.axhline(80, ls="--", color="#74919f", lw=1)
        ax.grid(axis="y", color="#dfe7e9", lw=.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=4)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=5,
               bbox_to_anchor=(.5, .903), frameon=False, fontsize=9)
    fig.text(.02, .064, "Means ± sample SD over three paired seeds. Arrows label off-scale initial means. "
             "Initialization includes pretraining and any prototype processing.", fontsize=9)
    for ext in ("png", "pdf"):
        fig.savefig(root / f"prototype_accuracy.{ext}", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/prototype-v2"))
    draw(parser.parse_args().output_root)
