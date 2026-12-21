"""Paired round-200 accuracy differences and absolute scores by initialization."""
from __future__ import annotations

from itertools import product
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import blended_transform_factory

from experiment.order.train import PANELS, require
from experiment.submission.common import read_csv
from msl.protocol import ROUNDS, SEEDS

ROOT = Path("outputs/reference-v1")
DATASETS = {"pamap2": "PAMAP2", "dsads": "DSADS", "cremad": "CREMA-D"}
POLICIES = {"first": "Lowest client ID", "random": "Random reference",
            "validation": "Local validation", "centroid": "Nearest to centroid",
            "fedavg": "Cluster FedAvg"}


def paired_scores(rows):
    """Require each policy to have exactly one result per expected fold and seed."""
    scores = {}
    for row in rows:
        key = row["dataset"], row["policy"], int(row["fold"]), int(row["seed"])
        values = float(row["accuracy_pct"]), float(row["macro_f1_pct"])
        require(key not in scores and all(0 <= x <= 100 for x in values), key)
        scores[key] = values
    expected = {(d, p, f, s) for d in DATASETS for p, f, s in product(POLICIES, range(PANELS[d]), SEEDS)}
    require(scores.keys() == expected, scores.keys() ^ expected)
    summary = {}
    for ds in DATASETS:
        keys = list(product(range(PANELS[ds]), SEEDS))
        baseline = [scores[ds, "first", f, s][0] for f, s in keys]
        for policy in POLICIES:
            acc, f1 = zip(*(scores[ds, policy, f, s] for f, s in keys))
            delta = [a - b for a, b in zip(acc, baseline, strict=True)]
            summary[ds, policy] = mean(acc), mean(f1), delta
    return summary


def plot(root=ROOT):
    scores = paired_scores(read_csv(root / "tables/runs.csv"))
    ink, muted, accent = "#18344c", "#496074", "#007365"
    plt.rcParams.update({"text.color": ink, "xtick.color": muted, "pdf.fonttype": 42, "font.size": 10})
    fig = plt.figure(figsize=(12.6, 7.3))
    ax = fig.add_axes([.315, .155, .355, .655])
    # Text shares the plot's row coordinates so that scores and dots stay aligned.
    transform = blended_transform_factory(fig.transFigure, ax.transData)
    ax.set_ylim(len(scores) - .5, -.5)
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dce4ea", lw=.7)
    ax.axvline(0, color="#8498a9", lw=1)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.tick_params(axis="x", length=0, pad=6, labelsize=9)
    ax.margins(x=.06)
    fig.text(.03, .934, "Encoder initialization after modality clustering", size=16, weight="bold")
    fig.text(.03, .889, f"Test performance at round {ROUNDS}   /   Accuracy changes relative to "
             "the lowest-ID client in each cluster", size=11, color=muted)
    for x, name in ((.03, "Dataset"), (.137, "Initialization"), (.4925, "Paired accuracy change (pp)"),
                    (.721, "Mean (pp)"), (.818, "Accuracy (%)"), (.925, "Macro F1 (%)")):
        fig.text(x, .832, name, ha="left" if x < .3 else "center", weight="bold", size=10)
    for i, (ds, name) in enumerate(DATASETS.items()):
        start = i * len(POLICIES)
        ax.text(.03, start + 1.6, name, transform=transform, weight="bold", va="center", size=11)
        ax.text(.03, start + 2.4, f"{PANELS[ds] * len(SEEDS)} pairs",
                transform=transform, va="center", color=muted)
        for j, (policy, label) in enumerate(POLICIES.items()):
            y = start + j
            acc, f1, delta = scores[ds, policy]
            if policy == "first":
                ax.fill_between([.03, .97], y - .5, y + .5, transform=transform, clip_on=False,
                                facecolor="#edf3f7", zorder=-1)
                ax.text(.721, y, "Baseline", transform=transform, color=muted, ha="center", va="center")
            else:
                # Spread the matched replicates in fixed fold/seed order without altering x.
                offsets = [y + .55 * (k / (len(delta) - 1) - .5) for k in range(len(delta))]
                ax.scatter(delta, offsets, color="#5b7ea2", s=29, alpha=.69, edgecolor="white", lw=.5)
                shift = mean(delta)
                ax.scatter(shift, y, marker="D", s=54, color=accent, edgecolor="white", lw=.8, zorder=3)
                ax.text(.721, y, f"{shift:+.2f}" if abs(shift) >= .005 else "0.00",
                        transform=transform, color=accent, weight="bold", ha="center", va="center")
            ax.text(.137, y, label, transform=transform, va="center")
            for x, value in ((.818, acc), (.925, f1)):
                ax.text(x, y, f"{value:.2f}", transform=transform, ha="center", va="center")
    fig.text(.03, .067, "Each dot compares the same fold and seed. Diamonds show mean differences "
             "in percentage points (pp). The final two columns show means.", size=9)
    fig.text(.03, .036, "Random selection draws a reference encoder per cluster. Centroid selection "
             "uses the nearest standardized fingerprint. FedAvg trains within each cluster.", size=9)
    for ext in ("png", "pdf"):
        fig.savefig(root / f"reference.{ext}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot()
