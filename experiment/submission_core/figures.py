"""Draw the two empirical figures from the bundled per-seed checkpoints.

Run python -m experiment.submission_core.figures in the project root.
X and Y are averaged at the same round. The lines simply connect observations.
"""
import argparse
import csv
from math import isclose, isfinite
from pathlib import Path
from statistics import mean

ROOT = Path("paper/core")
DATA = {"uci_har": "UCI-HAR", "mhealth": "MHEALTH", "pamap2": "PAMAP2"}
SEEDS = (101, 202, 303)
ROUNDS = tuple(range(0, 201, 10))
DIMS = {
    "random": ("RandomSL", "#646776", "--", "v"),
    "fedavg_lf": ("FedAvg-LF", "#265da6", "-", "s"),
    "cool_inspired": ("COOL-inspired", "#cb4d16", "-.", "^"),
    "mu_splitfed": ("MU-SplitFed", "#874e9f", ":", "D"),
    "isodata": ("MSL / CSFL-G", "#007768", "-", "o"),
    "msl": ("MSL", "#007768", "-", "o"),
    "csfl_g": ("CSFL-G", "#b77800", (0, (3, 3)), "X"),
}
BASELINES = ("random", "fedavg_lf", "cool_inspired", "mu_splitfed")
ROWS = ((*BASELINES, "isodata"), (*BASELINES, "msl", "csfl_g"))


def panel(path, methods, timed):
    """Index observations independent of CSV order, rejecting duplicate or missing rows."""
    records = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            d, m = row["dataset"], row["method"]
            if d not in DATA or m not in methods:
                continue
            key = (d, m, int(row["seed"]), int(row["round"]))
            x = float(row["cumulative_s"]) / 60 if timed else key[-1]
            y = float(row["accuracy"])
            if key in records or not 0 <= y <= 1 or not isfinite(x) or x < 0:
                raise ValueError((path, key))
            records[key] = (x, y * 100)
    if len(records) != len(DATA)*len(methods)*len(SEEDS)*len(ROUNDS):
        raise ValueError(f"Unexpected panel size in {path}")
    for d in DATA:
        for m in methods:
            for s in SEEDS:
                times = [records[d, m, s, r][0] for r in ROUNDS]
                if any(a >= b for a, b in zip(times, times[1:])):
                    raise ValueError(f"Costs out of order in {d}/{m}/{s}")
    return records


def read_data(folder):
    by_round = panel(folder / "curves.csv", ROWS[0], False)
    by_time = panel(folder / "cost_points.csv", ROWS[1], True)
    for (d, m, s, r), (_, acc) in by_time.items():
        trained = "isodata" if m in ("msl", "csfl_g") else m
        if not isclose(acc, by_round[d, trained, s, r][1], abs_tol=1e-8, rel_tol=0):
            raise ValueError(f"Different test scores at {d}/{m}/{s}/{r}")
    return by_round, by_time


def draw(panels, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    plt.rcParams.update({
        "pdf.fonttype": 42, "font.size": 8, "font.family": "DejaVu Sans",
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6,
        "axes.edgecolor": "#9aabb9", "axes.labelcolor": "#183344", "text.color": "#183344",
        "xtick.color": "#30485b", "ytick.color": "#30485b", "lines.dash_capstyle": "butt",
    })
    fig, axes = plt.subplots(2, 3, figsize=(7.16, 4.25), sharey=True)
    fig.subplots_adjust(left=.071, right=.981, top=.892, bottom=.091, hspace=.80, wspace=.115)
    for i, (methods, data) in enumerate(zip(ROWS, panels)):
        handles = []
        for j, (ds, title) in enumerate(DATA.items()):
            ax = axes[i, j]
            ax.set_title(f"({chr(97 + 3*i + j)})  {title}", fontsize=8.5, fontweight="bold",
                         loc="left", pad=4)
            ax.set(ylim=(0, 104), yticks=range(0, 101, 20))
            ax.grid(color="#dbe4e9", linewidth=.45)
            ax.set_axisbelow(True)
            ax.tick_params(labelsize=7, length=2.3, width=.55, pad=2)
            if j == 0:
                ax.set_ylabel("Accuracy (%)", labelpad=2.5)
            if i == 0:
                ax.set(xlim=(-4, 204), xticks=range(0, 201, 40))
                ax.set_xlabel("Communication round", labelpad=2.5)
            else:
                ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=(1, 1.5, 2, 3, 4, 5, 10)))
                ax.margins(x=.045)
                ax.set_xlabel("Elapsed time (min)", labelpad=2.5)
            for k, method in enumerate(methods):
                label, color, style, marker = DIMS[method]
                x, y = ([mean(data[ds, method, s, r][a] for s in SEEDS) for r in ROUNDS]
                        for a in (0, 1))
                line = dict(color=color, linestyle=style, linewidth=1.35 if method in
                            ("isodata", "msl") else .95)
                marks = dict(color=color, marker=marker, markeredgecolor="white",
                             markeredgewidth=.35, markersize=3.9)
                # Stagger markers on actual checkpoints to separate nearly coincident curves.
                # A dashed CSFL-G overlay preserves the underlying MSL trace at equal costs.
                ax.plot(x, y, **line)
                ax.plot(x, y, ls="none", markevery=(k + 1, len(methods)), zorder=4, **marks)
                if j == 0:
                    handles.append(Line2D([], [], label=label, **{**line, **marks}))
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.52, 1.0 - i*.518),
                   frameon=False, ncol=len(methods), fontsize=7.7, columnspacing=1.12,
                   handlelength=2.35, handletextpad=.48, borderaxespad=0)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


AXES = (
    ("Minimum clock (GHz)", ("default","cpu_1","cpu_2"), ("0.3","1.0","2.0")),
    ("D2D range (m)", ("radius_0","default","radius_8"), ("0","4","8")),
    ("D2D bandwidth (GHz)", ("bw_0.54","bw_1.08","default"), ("0.54","1.08","2.16")),
)


def draw_schedule(summary, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plt.rcdefaults()
    plt.rcParams["pdf.fonttype"] = 42
    savings = {(r["dataset"],r["scene"],r["reference"]):float(r["saving_with_search_pct"])
               for r in summary if int(r["multiplier"]) == 2}
    fig, axes = plt.subplots(2, 3, sharey="row", sharex="col", figsize=(9.4, 4.55))
    fig.subplots_adjust(left=.098, bottom=.141, right=.992, top=.882, hspace=.13, wspace=.085)
    styles = (("#3263a1",""),("#e79b43","///"),("#147b70","..."))
    for i, (ref, title) in enumerate((("isodata", "Local"), ("csfl_g", "CSFL-G"))):
        for j, (axis, scenes, labels) in enumerate(AXES):
            ax = axes[i, j]
            for c, (ds,(color, hatch)) in enumerate(zip(DATA, styles)):
                x = [j + .244*(c - 1) for j in range(3)]
                y = [savings[ds,scene,ref] for scene in scenes]
                ax.bar(x, y, width=.233, color=color, hatch=hatch, edgecolor="white",
                       linewidth=.35, label=DATA[ds], zorder=2)
            if j == 0:
                ax.set_ylabel("Time saved vs.\n" + title + " (%)", fontsize=10)
            if i == 1:
                ax.set_xlabel(axis, fontsize=10)
            ax.set_xticks(range(3), labels=labels)
            ax.set_ylim((-6.8,47) if i == 0 else (-4.5,8.7))
            ax.set_yticks([0,10,20,30,40] if i==0 else [-4,-2,0,2,4,6,8])
            ax.tick_params(axis="both", labelsize=9, length=0, pad=3)
            ax.spines[["left","top","right"]].set_visible(False)
            ax.spines["bottom"].set_color("#bfc6ca")
            ax.grid(axis="y", color="#e1e6ec", linewidth=.6, zorder=0)
            ax.axhline(0., color="#35424b", linewidth=.7, zorder=3)
    fig.legend(*axes[0,0].get_legend_handles_labels(), frameon=False, ncol=3, loc="upper center",
               columnspacing=2.5, handlelength=1.6)
    fig.savefig(output, metadata={"CreationDate":None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Directory containing evidence/ and generated/")
    root = parser.parse_args().root
    draw(read_data(root / "evidence"), root / "generated/learning.pdf")
    with (root / "evidence/schedule_summary.csv").open(newline="") as stream:
        draw_schedule(list(csv.DictReader(stream)), root / "generated/schedule.pdf")
