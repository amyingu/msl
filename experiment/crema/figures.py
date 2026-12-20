"""Render the accuracy trajectories and independent single-stream controls."""
from pathlib import Path

from experiment.crema.source import ROOT
from experiment.har.figures import STYLES, panel
from experiment.har.metrics import CREMAD_FOLDS, read, require


def draw(root: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticks

    tables = root / "tables"
    rounds, curves, gaps = panel(tables, "cremad", CREMAD_FOLDS)
    scores = [r for r in read(tables / "unimodal_folds.csv") if r["metric"] == "accuracy"]
    require([int(r["fold"]) for r in scores] == list(range(5)), "fold coverage")
    strongest = [float(row["msl_pct"]) - gap for row, gap in zip(scores, gaps, strict=True)]
    ink = "#153352"
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#bbc9d6", "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": "#435d76", "ytick.color": "#435d76", "pdf.fonttype": 42})
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.35), gridspec_kw={"width_ratios": [1.4, 1]})
    fig.subplots_adjust(left=.068, right=.98, top=.87, bottom=.29, wspace=.22)
    for ax in (left, right):
        ax.grid(axis="y", color="#dfe7ee", lw=.7)
        ax.set_axisbelow(True)
    for method, (label, color, style, marker) in STYLES.items():
        left.plot(rounds, curves[method], color=color, ls=style, marker=marker, markevery=4,
                  ms=4, lw=2.3 if method == "isodata" else 1.6, label=label)
    left.set(xticks=range(0, 201, 40), xlim=(-2, 202), ylim=(0, 100), xlabel="Communication round",
             ylabel="Test accuracy (%)")
    left.set_title("CREMA-D    /    Five-fold average", loc="left", fontweight="bold", pad=12)
    left.legend(loc="upper center", bbox_to_anchor=(.5, -.24), frameon=False, ncol=3, columnspacing=1.25)
    labels = ("Audio only", "Video only", "Best baseline", "MSL")
    series = [[float(r["audio_pct"]) for r in scores], [float(r["video_pct"]) for r in scores],
              strongest, [float(r["msl_pct"]) for r in scores]]
    for j, (values, label, color, marker) in enumerate(zip(
            series, labels, ("#178c83", "#bd601d", "#7358aa", ink), ("^", "s", "D", "o"), strict=True)):
        right.scatter([x + (j-1.5)*.145 for x in range(1, 6)], values, label=label, color=color,
                      s=43, marker=marker, edgecolor="white", linewidth=.55, zorder=3)
    right.yaxis.set_major_locator(ticks.MaxNLocator(6, integer=True))
    right.set(xticks=range(1, 6), xlim=(.5, 5.5), xlabel="Held-out actor fold",
              ylim=(max(0, min(map(min, series))-3), min(100, max(map(max, series))+3)))
    right.set_title("Round 200    /    Accuracy (%)", loc="left", fontweight="bold", pad=12)
    right.legend(loc="upper center", bbox_to_anchor=(.5, -.24), frameon=False, ncol=2, columnspacing=1.3)
    fig.savefig(root / "accuracy.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(root / "accuracy.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    draw(ROOT)
