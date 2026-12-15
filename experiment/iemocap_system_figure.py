"""Plot calibrated accuracy and modeled costs for the IEMOCAP system comparison."""
from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiment.iemocap_system_timing import LOCAL, D2D, FED, CYCLE, ROOT, ROUNDS, SEEDS, SESSIONS
from experiment.iemocap_system_train import CHECKPOINTS
from experiment.submission.common import read_csv


POLICIES = (LOCAL, D2D, FED)
INK, SLATE, TEAL, RUST = "#183248", "#5e7386", "#00766d", "#b4481c"


def inputs(root):
    metrics = {}
    for row in read_csv(root / "tables/curve_summary.csv"):
        if row["rule"] != "temperature":
            continue
        key = row["method"], int(row["round"])
        if key in metrics:
            raise ValueError("duplicate mean accuracy")
        metrics[key] = float(row["accuracy"]) * 100
    if set(metrics) != {(m, r) for m in (CYCLE, FED) for r in CHECKPOINTS}:
        raise ValueError("missing or unexpected evaluation point")

    costs = {}
    for row in read_csv(root / "tables/timing.csv"):
        if int(row["round"]) != ROUNDS:
            continue
        key = row["policy"], int(row["fold"]), int(row["seed"])
        if key in costs:
            raise ValueError("duplicate terminal cost")
        costs[key] = row
    if set(costs) != {(p, f, s) for p in POLICIES for f in SESSIONS for s in SEEDS}:
        raise ValueError("missing or unexpected cost")
    times, traffic = [], []
    for policy in POLICIES:
        def avg(field):
            return mean(float(costs[policy, f, s][field]) for f in SESSIONS for s in SEEDS)
        warm, cold, ready, monitored = [avg(k + "_s") / 3600 for k in ("warm", "cold", "ready", "monitored")]
        times.append((warm, cold - warm, ready - cold, monitored - ready))
        # Offloading leaves client-server traffic unchanged for the same MSL run.
        gb = avg("ready_bytes") / 1e9
        base = traffic[0][0] if policy == D2D else gb
        traffic.append((base, gb - base))
    return metrics, times, traffic


def bars(axis, data, keys, ymax, step):
    axis.set_xticks(range(3), ["MSL\nno D2D", "MSL\n+ D2D", "FedAvg-LF"])
    axis.set(ylim=(0, ymax), yticks=range(0, ymax + 1, step), xlim=(-.55, 2.55))
    totals = [0.] * len(data)
    for (label, color), segment in zip(keys, zip(*data), strict=True):
        axis.bar(range(len(data)), segment, bottom=totals, width=.58, color=color, label=label)
        totals = [t + value for t, value in zip(totals, segment)]
    for i, t in enumerate(totals):
        axis.annotate(f"{t:.2f}", (i, t), xytext=(0, 4), textcoords="offset points",
                      ha="center", weight="bold", size=9)
    for i, row in enumerate(data):
        if sum(value > 0 for value in row) < 2:
            continue
        lower = 0.
        for j, value in enumerate(row):
            if value > ymax * .1:
                axis.text(i, lower + value / 2, f"{value:.2f}", ha="center", va="center",
                          size=8, color=("white" if j == 0 or len(keys) == 2 else INK))
            lower += value


def draw(root):
    metrics, times, traffic = inputs(root)
    plt.rcParams.update({"pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#bdced8", "font.size": 9, "text.color": INK,
                         "xtick.color": INK, "ytick.color": INK, "axes.titlecolor": INK,
                         "axes.labelcolor": INK})
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(11.6, 4.25), gridspec_kw={"width_ratios": [1.38, 1.1, 1]})
    fig.subplots_adjust(bottom=.22, top=.76, left=.041, right=.985, wspace=.22)
    for axis, title in zip((a, b, c), ("(a)  Calibrated accuracy (%)",
                                       "(b)  Modeled time (h)", "(c)  Modeled traffic (GB)")):
        axis.set_title(title, loc="left", pad=51, size=11, weight="bold")
        axis.tick_params(length=0, pad=5)
        axis.grid(axis="y", color="#e3eaf0", lw=.8)
        axis.set_axisbelow(True)
    a.axhline(65, color=SLATE, lw=1, ls=(0, (3, 2)))
    rounds = CHECKPOINTS[1:]
    for method, label, color, marker in [(CYCLE, "MSL", TEAL, "o"), (FED, "FedAvg-LF", RUST, "s")]:
        values = [metrics[method, r] for r in rounds]
        a.plot(rounds, values, marker=marker, ms=3.8, lw=1.65, color=color,
               mfc=color if method == CYCLE else "white", label=label)
        stable = next((r for i, r in enumerate(rounds) if min(values[i:]) >= 65), None)
        if stable is not None:
            y = metrics[method, stable]
            offset = (-10, 14) if method == CYCLE else (-12, -30)
            a.annotate(f"R{stable}", (stable, y), xytext=offset, textcoords="offset points",
                       arrowprops=dict(arrowstyle="-", lw=.9, color=color), ha="center",
                       weight="bold", fontsize=8.5, color=color)
    a.set(xlim=(5, 205), xticks=[10, 50, 100, 150, 200], ylim=(50, 68), yticks=[50, 55, 60, 65])
    a.set_xlabel("Training round", labelpad=6)
    bars(b, times, [("Training", "#275573"), ("Startup", "#9cc8da"),
                    ("Calibration", "#bcdfd6"), ("Monitoring", "#d9813a")], 120, 30)
    bars(c, traffic, [("Client–server", "#275573"), ("D2D", "#9c512d")], 75, 15)
    for axis in (a, b, c):
        axis.legend(frameon=False, fontsize=8.5, ncol=2, loc="center left",
                    borderaxespad=0, borderpad=0, bbox_to_anchor=(0, 1.123),
                    handletextpad=.6, columnspacing=1.4, handlelength=1.7)
    fig.text(.041, .058, "IEMOCAP  /  5 held-out sessions  /  3 seeds.   "
             "Round labels mark when mean accuracy reaches 65% and stays there or higher through round 200.   "
             "Costs include calibration.", fontsize=8.5, color=SLATE)
    dest = root / "figures"
    dest.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(dest / f"system.{ext}", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    draw(parser.parse_args().root)
