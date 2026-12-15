"""Generate an accuracy / time / traffic comparison directly from summary.csv."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

from experiment.submission.common import DATA, NAMES, TITLES, read_csv


def draw(root: Path):
    rows = {(r["dataset"], r["method"]): r for r in read_csv(root / "summary.csv")}
    methods = ("msl_robust", "msl", "mu_splitfed", "csfl_g", "cool_inspired", "fedavg_lf", "random")
    labels = {**NAMES, "msl_robust": "MSL-Robust", "msl": "MSL (original)"}
    colors = {"msl_robust": "#08796a", "msl": "#c47325"}
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "font.family": "DejaVu Sans",
                         "text.color": "#173247", "xtick.color": "#475a67", "ytick.color": "#173247"})
    fig, axes = plt.subplots(3, 3, figsize=(12.5, 8.9))
    fig.subplots_adjust(left=.15, right=.974, top=.865, bottom=.098, wspace=.2, hspace=.47)
    fig.text(.024, .953, "Accuracy, time to target and total communication", size=17, weight="bold")
    fig.text(.025, .923, "Three training seeds per dataset   /   200 rounds   /   One client per predicted group for MSL",
             size=10, color="#475a67")
    for j, title in enumerate(["Final accuracy (%)   ↑", "Time to 80% (s)   ↓", "Traffic (GB)   ↓"]):
        axes[0, j].set_title(title, size=11, weight="bold", pad=13)
    for i, ds in enumerate(DATA):
        axes[i, 0].text(-.46, 1.06, TITLES[ds], transform=axes[i, 0].transAxes,
                        size=11, weight="bold", color="#08796a")
        for j, key in enumerate(("accuracy", "hit80_s", "payload_MB")):
            ax = axes[i, j]
            ax.set_ylim(6.6, -.65)
            ax.set_yticks(range(len(methods)), [labels[m] for m in methods] if not j else [])
            for label, method in zip(ax.get_yticklabels(), methods):
                if method in colors:
                    label.set_color(colors[method])
                    label.set_weight("bold")
            for y, method in enumerate(methods):
                row = rows[ds, method]
                c = colors.get(method, "#647989")
                if not row[key]:
                    ax.text(.02, y, f"{row[key + '_n']}/3 reached", transform=ax.get_yaxis_transform(),
                            va="center", color=c, size=8)
                    continue
                factor = 1000 if j == 2 else 1
                x, sd = float(row[key]) / factor, float(row[key + "_sd"]) / factor
                ax.errorbar(x, y, xerr=sd, fmt="o", ms=6 if method in colors else 4,
                            color=c, elinewidth=1.3, capsize=2, clip_on=False)
            ax.set_axisbelow(True)
            ax.tick_params(axis="both", length=0, pad=5)
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
            ax.margins(x=.12)
            if j == 2:
                ax.set_xlim(left=0)
            ax.grid(axis="x", color="#dce5e9", linewidth=.7)
            ax.axhspan(-.5, .5, color="#e7f5f1", zorder=-1)
            for spine in ax.spines.values():
                spine.set_visible(False)
    fig.text(.024, .032, "Points show mean ± sample SD. Time includes startup and uses the calibrated model. "
             "Traffic includes D2D. Partial hits show counts only.", color="#475a67")
    for suffix in ("pdf", "png"):
        fig.savefig(root / f"comparison.{suffix}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/optimized-v1"))
    draw(parser.parse_args().output_root)
