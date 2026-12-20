"""Plot equal-fold accuracy curves and the final gap to the strongest distinct rival."""
import argparse
from pathlib import Path
from statistics import mean

from experiment.har.metrics import FOLDS, INDEPENDENT, SEEDS, read, require


STYLES = {
    "random": ("RandomSL", "#82768c", (0, (1, 2)), "v"),
    "fedavg_lf": ("FedAvg-LF", "#047d78", "--", "^"),
    "cool_inspired": ("COOL-inspired", "#be5c16", "-.", "D"),
    "mu_splitfed": ("MU-SplitFed", "#6352bf", (0, (5, 2, 1, 2)), "s"),
    "isodata": ("MSL / CSFL-G", "#103a60", "-", "o"),
}


def panel(tables, name, fold_counts=FOLDS):
    rows = [r for r in read(tables / "curves.csv") if r["dataset"] == name]
    data = {(r["trace"], int(r["fold"]), int(r["seed"]), int(r["round"])): 100 * float(r["accuracy"])
            for r in rows}
    folds = range(fold_counts[name])
    steps = range(0, 201, 10)
    require(len(data) == len(rows) == len(STYLES) * len(folds) * len(steps) * len(SEEDS), name)
    curves = {m: [mean(data[m, f, s, t] for f in folds for s in SEEDS) for t in steps] for m in STYLES}
    gaps = []
    for f in folds:
        scores = {m: mean(data[m, f, s, 200] for s in SEEDS) for m in STYLES}
        gaps.append(scores["isodata"] - max(scores[m] for m in INDEPENDENT))
    return steps, curves, gaps


def draw(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#b9c4d0", "text.color": "#152e45", "axes.labelcolor": "#152e45",
                         "xtick.color": "#496173", "ytick.color": "#496173", "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.5), gridspec_kw={"height_ratios": [1.6, 1]})
    fig.subplots_adjust(left=.085, right=.98, top=.825, bottom=.105, wspace=.20, hspace=.63)
    panels = [panel(root / "tables", name) for name in FOLDS]
    limit = max(2, max(abs(x) for _, _, gaps in panels for x in gaps) * 1.35)
    for i, ((steps, curves, gaps), title) in enumerate(zip(panels, ("DSADS", "KU-HAR"))):
        upper, lower = axes[:, i]
        for ax in (upper, lower):
            ax.grid(axis="y", color="#e4e9ed", lw=.7)
            ax.set_axisbelow(True)
        for method, (label, color, style, marker) in STYLES.items():
            upper.plot(steps, curves[method], color=color, ls=style, marker=marker, markevery=4,
                       ms=4, lw=2.4 if method == "isodata" else 1.6, label=label)
        upper.set(xticks=range(0, 201, 40), xlim=(-3, 203), ylim=(0, 100), xlabel="Communication round")
        upper.set_title(f"{title}   /   {len(gaps)} folds", loc="left", fontweight="bold", fontsize=12)
        lower.set_title("MSL minus best distinct baseline at round 200", loc="left", fontsize=10)
        ticks = range(1, len(gaps)+1)
        lower.set(xticks=list(ticks), ylim=(-limit, limit), xlabel="Held-out fold")
        lower.axhline(0, color="#6f8598", lw=.9)
        lower.bar(ticks, gaps, width=.54, color=["#047d78" if gap >= 0 else "#b55031" for gap in gaps])
        for x, y in zip(ticks, gaps):
            lower.annotate(f"{y:+.2f}", (x, y), xytext=(0, 3 if y >= 0 else -3),
                           textcoords="offset points", ha="center", va="bottom" if y >= 0 else "top")
    axes[0, 0].set_ylabel("Test accuracy (%)")
    axes[1, 0].set_ylabel("Gap (pp)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=5, frameon=False,
               bbox_to_anchor=(.52, .978), columnspacing=1.9, handlelength=2.7)
    fig.savefig(root / "accuracy.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(root / "accuracy.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/har-v1"))
    draw(parser.parse_args().root)
