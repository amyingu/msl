"""Plot IEMOCAP communication ablations and accuracy under joint resource caps."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiment.submission.common import read_csv

ROOT = Path("outputs/iemocap-adaptive-v1")
POLICIES = {
    "msl_local": "MSL local",
    "msl_d2d": "MSL + D2D",
    "packed_only": "Packing only",
    "direct_only": "Handoff only",
    "unlimited": "Both, no cap",
    "fifo": "Both, FIFO",
    "adaptive": "Both, adaptive",
    "fedavg_lf": "FedAvg-LF",
}
FRACTIONS = (.5, .75, 1.)
INK, SLATE, TEAL, RUST, BLUE = "#183248", "#5e7386", "#00766d", "#b4481c", "#375d9b"
SERIES = {"msl_d2d": ("MSL + D2D", RUST, "s"), "adaptive": ("Adaptive", TEAL, "o"),
          "fedavg_lf": ("FedAvg-LF", BLUE, "^")}
SEGMENTS = (("server_bytes", "Client–server", "#275573"),
            ("handoff_bytes", "Handoff", "#90c7db"),
            ("offload_bytes", "Offload", "#c66d3f"))


def inputs(root):
    costs, accuracy = {}, {}
    for row in read_csv(root / "tables/summary.csv"):
        policy = row["policy"]
        if policy in costs:
            raise ValueError("duplicate cost row")
        h = float(row["monitored_s"]) / 3600
        parts = [float(row[key]) / 1e9 for key, _, _ in SEGMENTS]
        if (not math.isfinite(h) or h <= 0 or any(not math.isfinite(t) or t < 0 for t in parts)
                or not math.isclose(sum(parts), float(row["ready_bytes"]) / 1e9, abs_tol=1.e-8)):
            raise ValueError(f"unexpected cost for {policy}")
        costs[policy] = h, parts
    if set(costs) != set(POLICIES):
        raise ValueError("unexpected ablation panel")
    for row in read_csv(root / "tables/budgets.csv"):
        if row["constraints"] != "time_and_traffic" or row["policy"] not in SERIES:
            continue
        key = row["policy"], float(row["fraction"])
        score = 100 * float(row["accuracy"])
        if key in accuracy or not 0 <= score <= 100 or int(row["trials"]) != 15:
            raise ValueError("duplicate or invalid accuracy")
        accuracy[key] = score
    if set(accuracy) != {(p, f) for p in SERIES for f in FRACTIONS}:
        raise ValueError("missing or unexpected budget point")
    return costs, accuracy


def cost_bars(a, b, costs):
    y = range(len(POLICIES))
    for ax in (a, b):
        ax.set_ylim(len(POLICIES) - .44, -.56)
        ax.set_yticks(y, list(POLICIES.values()) if ax is a else [])
        ax.axhspan(5.5, 6.5, color="#e4f4f0", zorder=-1)
        ax.grid(axis="x", color="#e3eaf0", linewidth=.75)
    a.get_yticklabels()[6].set(color=TEAL, weight="bold")
    hours = [costs[p][0] for p in POLICIES]
    colors = [SERIES[p][1] if p in SERIES else "#849aaa" for p in POLICIES]
    a.barh(y, hours, height=.61, color=colors)
    a.set(xlim=(0, max(125, 1.2 * max(hours))), xticks=range(0, 121, 30))
    bottom = [0.] * len(POLICIES)
    for i, (_, label, color) in enumerate(SEGMENTS):
        values = [costs[p][1][i] for p in POLICIES]
        b.barh(y, values, left=bottom, height=.61, color=color, label=label)
        bottom = [x + v for x, v in zip(bottom, values, strict=True)]
    b.set(xlim=(0, max(77, 1.18 * max(bottom))), xticks=range(0, 76, 15))
    for ax, values in ((a, hours), (b, bottom)):
        for i, total in enumerate(values):
            ax.annotate(f"{total:.2f}", (total, i), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=8.5, color=TEAL if i == 6 else INK,
                        weight="bold" if i == 6 else "normal")


def budget_curve(axis, scores):
    axis.grid(axis="y", color="#e3eaf0", linewidth=.75)
    ticks = [int(f * 100) for f in FRACTIONS]
    for policy, (label, color, marker) in SERIES.items():
        axis.plot(ticks, [scores[policy, f] for f in FRACTIONS], marker=marker, color=color,
                  label=label, linewidth=1.65, markersize=4 if policy == "adaptive" else 5.5,
                  markerfacecolor=color if policy == "adaptive" else "white")
    values = sorted((scores[policy, 1.], color) for policy, (_, color, _) in SERIES.items())
    last = -math.inf
    for score, color in values:
        last = max(last + .31, score)
        axis.annotate(f"{score:.2f}", (100, score), xytext=(106, last), ha="left", va="center",
                      fontsize=8.5, color=color, weight="bold",
                      arrowprops=dict(arrowstyle="-", color=color, lw=.75))
    lo, hi = math.floor(min(scores.values()) - .25), math.ceil(max(max(scores.values()), last) + .25)
    axis.set(xlim=(46, 117), ylim=(lo, hi), xticks=ticks, yticks=range(lo, hi + 1),
             xlabel="Share of FedAvg-LF budget (%)")


def draw(root):
    costs, accuracy = inputs(root)
    plt.rcParams.update({"pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#bdced8", "font.size": 9, "text.color": INK,
                         "xtick.color": INK, "ytick.color": INK, "axes.titlecolor": INK,
                         "axes.labelcolor": INK})
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(12, 4.45), gridspec_kw={"width_ratios": [1, 1.1, 1.15]})
    fig.subplots_adjust(bottom=.235, top=.74, left=.107, right=.984, wspace=.185)
    titles = ("(a)  Modeled time (h)", "(b)  Modeled traffic (GB)", "(c)  Accuracy under joint caps (%)")
    for ax, title in zip((a, b, c), titles, strict=True):
        ax.set_title(title, loc="left", pad=53, weight="bold", fontsize=11)
        ax.tick_params(length=0, pad=5)
        ax.set_axisbelow(True)
    cost_bars(a, b, costs)
    budget_curve(c, accuracy)
    a.text(0., 1.13, "Full workflow, 200 rounds", transform=a.transAxes, fontsize=9, va="center", color=SLATE)
    for ax in (b, c):
        ax.legend(loc="center left", bbox_to_anchor=(0, 1.13), frameon=False, fontsize=8.1, ncol=3,
                  borderaxespad=0, borderpad=0, handlelength=1.3, columnspacing=.95, handletextpad=.4)
    fig.text(.025, .052, "IEMOCAP  /  5 held-out sessions  /  3 seeds.    "
             "All costs include calibration.    Joint caps apply to time and total traffic before test evaluation.",
             color=SLATE, fontsize=8.6)
    dest = root / "figures"
    dest.mkdir(exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(dest / f"adaptive.{suffix}", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    draw(parser.parse_args().root)
