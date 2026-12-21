"""Plot measured checkpoint accuracy, the first rotation and D2D time savings.

Run python -m experiment.order.figures on the per-run records and no_d2d.csv.
Pass --cycle to include cycle matching and default to outputs/order-cycle-v1.
Pass --timing-only to plot the timing comparison before training finishes.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import mean


ROOT = Path("outputs/order-v2")
CYCLE_ROOT = Path("outputs/order-cycle-v1")
DATASETS = {"pamap2": ("PAMAP2", 1), "dsads": ("DSADS", 4), "cremad": ("CREMA-D", 5)}
SEEDS = (101, 202, 303)
STYLES = {
    "shuffle": ("Shuffled rotation", "#52657a", "o", (0, (4, 2))),
    "fast": ("Fastest first", "#c05213", "s", "-"),
    "dynamic": ("Dynamic (D2D excluded from score)", "#7351aa", "^", (0, (4, 1.6, 1, 1.6))),
    "joint": ("Joint (D2D included in score)", "#007c76", "D", (0, (1.3, 1.4))),
    "cycle": ("Cycle matching", "#b32455", "P", (0, (6, 1.5))),
}
DEFAULT_POLICIES = tuple(p for p in STYLES if p != "cycle")
INK = "#14314d"
MUTED = "#496176"
RULE = "#d9e2e9"


def series(path, rounds, field):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if [int(r["round"]) for r in rows] != list(rounds):
        raise ValueError(f"Wrong round sequence in {path}")
    values = [float(r[field]) for r in rows]
    if not all(isfinite(v) and v >= 0 and (field != "accuracy" or v <= 1) for v in values):
        raise ValueError(f"Invalid {field} in {path}")
    return values


def read_run(folder):
    initial = float(json.loads((folder / "plan.json").read_text())["init_s"])
    elapsed = [0.] + [v - initial for v in series(folder / "rounds.csv", range(1, 201), "cumulative_s")]
    if not isfinite(initial) or initial < 0 or any(b <= a for a, b in zip(elapsed, elapsed[1:])):
        raise ValueError(f"Invalid training clock in {folder}")
    early = series(folder / "early.csv", range(11), "accuracy")
    full = series(folder / "curve.csv", range(0, 201, 10), "accuracy")
    if early[::10] != full[:2]:
        raise ValueError(f"Inconsistent accuracy at round 0 or 10 in {folder}")
    return ((elapsed[:11], early), (elapsed[10::10], full[1:]))


def panel(root, dataset, policy):
    """Pair each run's own clock and scores before averaging at fixed rounds."""
    runs = [read_run(root / dataset / f"fold_{i}" / f"seed_{seed}" / policy)
            for i in range(DATASETS[dataset][1]) for seed in SEEDS]
    result = []
    for section in zip(*runs, strict=True):
        times, scores = zip(*section, strict=True)
        result.append(([mean(t) for t in zip(*times, strict=True)],
                       [100 * mean(a) for a in zip(*scores, strict=True)]))
    return result


def end_table(ax, curves):
    """Print exact checkpoint means so close or overlapping curves remain legible."""
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    for x, label in ((.45, "Round 5"), (.82, "Round 200")):
        ax.text(x, .95, label, ha="center", va="top", fontsize=9, weight="bold")
    cols = (.40, .59, .79, .985)
    for x, header in zip(cols, ("Time (s)", "Acc. (%)") * 2):
        ax.text(x, .71, header, ha="right", va="center", color=MUTED, fontsize=8)
    ax.axhline(.625, lw=.9, color=RULE)
    for i, policy in enumerate(curves):
        _, color, marker, _ = STYLES[policy]
        y = .535 - .441 * i / (len(curves) - 1)
        ax.plot(.025, y, marker=marker, color=color, ms=4.7)
        ax.text(.066, y, policy.title(), ha="left", va="center", fontsize=8.5)
        (x0, y0), (x1, y1) = curves[policy]
        for x, value in zip(cols, (x0[5], y0[5], x1[-1], y1[-1])):
            ax.text(x, y, f"{value:.2f}", ha="right", va="center", fontsize=8.5)
    ax.axhline(.006, color=RULE, lw=.9)


def plotting():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#b5c3ce", "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42})
    return plt


def draw(root=ROOT, policies=DEFAULT_POLICIES):
    plt = plotting()
    from matplotlib.ticker import MaxNLocator

    datasets = {ds: {p: panel(root, ds, p) for p in policies} for ds in DATASETS}
    height, table = (9., .84) if "cycle" in policies else (8.4, .68)
    fig, axes = plt.subplots(3, 3, figsize=(12.5, height), gridspec_kw={"height_ratios": [1, 1, table]})
    fig.subplots_adjust(left=.072, right=.986, top=.862, bottom=.067, wspace=.21, hspace=.39)
    for col, (ds, curves) in enumerate(datasets.items()):
        title, folds = DATASETS[ds]
        axes[0, col].set_title(title, loc="left", fontsize=13, weight="bold", pad=11)
        axes[0, col].set_title(f"{folds * len(SEEDS)} runs per policy", loc="right",
                               fontsize=9, color=MUTED, pad=11)
        for row, window in enumerate(("Rounds 0–10", "Rounds 10–200")):
            ax = axes[row, col]
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=RULE, linewidth=.65)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            for policy in policies:
                label, color, marker, style = STYLES[policy]
                times, scores = curves[policy][row]
                ax.plot(times, scores, color=color, marker=marker, linestyle=style, label=label,
                        linewidth=1.55, markersize=4.3 if row == 0 else 3.6,
                        markeredgecolor="white", markeredgewidth=.45)
            scores = [value for curve in curves.values() for value in curve[row][1]]
            pad = max(2, .08 * (max(scores) - min(scores)))
            end = max(curve[row][0][-1] for curve in curves.values())
            ax.set(xlim=(-.02 * end, 1.03 * end), ylim=(max(0, min(scores) - pad), min(100, max(scores) + pad)))
            ax.set_xlabel("Training time (s)")
            if col == 0:
                ax.set_ylabel(f"{window}\nTest accuracy (%)")
        end_table(axes[2, col], curves)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=len(policies), loc="upper center", frameon=False,
               bbox_to_anchor=(.527, .974), columnspacing=1.9, handlelength=2.5)
    fig.text(.53, .018, "Each point averages time and accuracy at one evaluated round.  "
             "D2D is available to all policies.  Simulated training time excludes startup.",
             color=MUTED, fontsize=9, ha="center")
    fig.savefig(root / "comparison.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(root / "comparison.png", dpi=180)
    plt.close(fig)


def timing_data(root, policies=DEFAULT_POLICIES):
    """Verify the local replay against every fold sharing each device scenario."""
    from experiment.order.metrics import clock, read, require

    local = defaultdict(list)
    for row in read(root / "no_d2d.csv"):
        local[row["dataset"], int(row["seed"]), row["policy"]].append(row)
    require(set(local) == {(ds, s, p) for ds in DATASETS for s in SEEDS for p in policies}, root)
    data = {}
    for ds, (_, folds) in DATASETS.items():
        for policy in policies:
            cycles, costs = [], []
            for seed in SEEDS:
                for fold in range(folds):
                    folder = root / ds / f"fold_{fold}" / f"seed_{seed}" / policy
                    plan = json.loads((folder / "plan.json").read_text())
                    require((ds, fold, seed, policy) == tuple(plan[k] for k in
                            ("dataset", "fold", "seed", "policy")), folder)
                    path = folder / "rounds.csv"
                    require(sha256(path.read_bytes()).hexdigest() == plan["rounds_sha256"], path)
                    times, row, _ = clock(path, plan, local[ds, seed, policy])
                    cycles.append([t - times[0] for t in times[:11]])
                    # The physical world and the matched order repeat across folds.
                    if fold == 0:
                        costs.append((row["device_network_s"], row["local_network_s"]))
            curve = [mean(v) for v in zip(*cycles, strict=True)]
            enabled, disabled = (mean(v) for v in zip(*costs, strict=True))
            data[ds, policy] = curve, enabled, disabled
    return data


def cycle_panel(ax, series):
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import MaxNLocator
    ax.set_axisbelow(True)
    ax.axvspan(5, 10, color="#eff4f8", zorder=-2)
    ax.grid(axis="y", color=RULE, linewidth=.65)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    end = max(curve[-1] for curve, _, _ in series.values())
    ceiling, bottom, spacing = (1.18, .505, .07) if "cycle" in series else (1.075, .53, .079)
    ax.set(xlim=(-.21, 10.21), ylim=(-.027 * end, ceiling * end), xticks=range(11), xlabel="Completed rounds")
    ax.add_patch(Rectangle((.018, bottom), .44, .982 - bottom, transform=ax.transAxes, fc="white", ec="none"))
    ax.text(.235, .914, "1–5 (s)", ha="right", transform=ax.transAxes, fontsize=8, color=MUTED)
    ax.text(.427, .914, "6–10 (s)", ha="right", transform=ax.transAxes, fontsize=8, color=MUTED)
    ax.plot([.04, .43], [.886, .886], transform=ax.transAxes, color=RULE, lw=.8)
    for i, policy in enumerate(series):
        label, color, marker, style = STYLES[policy]
        curve = series[policy][0]
        ax.plot(range(11), curve, linestyle=style, color=color, marker=marker, label=label,
                markersize=(5.2, 6.3, 5.7, 3.3, 4.8)[i], markeredgewidth=.7, lw=1.5,
                markerfacecolor="none" if policy in ("fast", "dynamic") else color)
        y = .822 - spacing * i
        ax.plot(.055, y, marker=marker, color=color, transform=ax.transAxes, ms=4.4)
        for x, value in ((.235, curve[5]), (.427, curve[10] - curve[5])):
            ax.text(x, y, f"{value:.2f}", transform=ax.transAxes, ha="right", va="center", fontsize=8.3)


def device_panel(ax, series, first):
    from matplotlib.ticker import MaxNLocator
    values = [t for _, enabled, disabled in series.values() for t in (enabled, disabled)]
    margin = .35 * (max(values) - min(values)) or 1.
    ax.set(xlim=(min(values) - margin, max(values) + margin), ylim=(len(series) - .45, -.55),
           yticks=range(len(series)), xlabel="Client computation and transfer time (s)")
    ax.set_yticklabels([p.title() for p in series] if first else [])
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=RULE, lw=.65)
    ax.text(1.075, 1.015, "Saved", ha="center", transform=ax.transAxes, fontsize=9, color=MUTED)
    for i, policy in enumerate(series):
        _, color, _, _ = STYLES[policy]
        _, on, off = series[policy]
        ax.plot([on, off], [i, i], color=color, lw=2)
        ax.plot(off, i, "o", markerfacecolor="white", color=color, ms=7.2, markeredgewidth=1.3)
        ax.plot(on, i, "o", color=color, ms=4.8)
        for x, offset, align in ((on, -6, "right"), (off, 7, "left")):
            ax.annotate(f"{x:.1f}", (x, i), textcoords="offset points", xytext=(offset, 0),
                        ha=align, va="center", fontsize=8.3)
        ax.text(1.075, i, f"{100 * (1 - on / off):.2f}%", transform=ax.get_yaxis_transform(),
                fontsize=9, weight="bold", color=color, ha="center", va="center")


def draw_timing(root=ROOT, policies=DEFAULT_POLICIES):
    plt = plotting()
    from matplotlib.lines import Line2D
    data = timing_data(root, policies)
    height = 8.25 if "cycle" in policies else 7.5
    fig, axes = plt.subplots(2, 3, figsize=(12.5, height), gridspec_kw={"height_ratios": [1.18, 1]})
    fig.subplots_adjust(left=.074, right=.948, top=.844, bottom=.166, wspace=.265, hspace=.68)
    for col, (ds, (title, folds)) in enumerate(DATASETS.items()):
        series = {p: data[ds, p] for p in policies}
        upper, lower = axes[:, col]
        upper.set_title(title, loc="left", fontsize=13, weight="bold", pad=11)
        upper.set_title(f"{folds * len(SEEDS)} runs per policy", loc="right",
                        fontsize=9, color=MUTED, pad=11)
        cycle_panel(upper, series)
        device_panel(lower, series, col == 0)
    axes[0, 0].set_ylabel("Cumulative training time (s)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=len(policies), loc="upper center", frameon=False,
               bbox_to_anchor=(.519, .985), columnspacing=1.9, handlelength=2.5)
    fig.text(.074, .438, "200 rounds, same order within each pair", weight="bold", fontsize=11)
    legend = [Line2D([], [], color=INK, marker="o", markerfacecolor=fill, linestyle="none", label=label)
              for fill, label in ((INK, "With D2D"), ("white", "Without D2D"))]
    fig.legend(handles=legend, ncol=2, frameon=False, loc="center",
               bbox_to_anchor=(.593, .445), columnspacing=1.25, handletextpad=.25)
    fig.text(.948, .438, "Savings relative to no D2D", fontsize=9, color=MUTED, ha="right")
    fig.text(.516, .071, "Simulated times exclude startup.  Top row shows mean training time across folds "
             "and seeds.  Insets give the duration of each five-round interval.", ha="center", fontsize=9, color=MUTED)
    fig.text(.516, .04, "Bottom row averages three matched device scenarios.  It excludes scheduling, "
             "server processing, group aggregation and label coordination.", ha="center", fontsize=9, color=MUTED)
    fig.savefig(root / "timing.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(root / "timing.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--cycle", action="store_true", help="include cycle matching as a fifth policy")
    parser.add_argument("--timing-only", action="store_true")
    args = parser.parse_args()
    root = args.root or (CYCLE_ROOT if args.cycle else ROOT)
    policies = tuple(STYLES) if args.cycle else DEFAULT_POLICIES
    draw_timing(root, policies)
    if not args.timing_only:
        draw(root, policies)
