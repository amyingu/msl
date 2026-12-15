"""Render the IEMOCAP accuracy curves and paired final estimates."""
from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from experiment.iemocap_results import ROOT, run
from experiment.submission.common import read_csv

STYLE = {
    "fedavg_lf": ("FedAvg-LF", "#9c4a14", "--"),
    "msl_proto_v2": ("MSL + prototypes", "#6b46af", "-."),
    "mu_splitfed": ("MU-SplitFed", "#3978ac", (0, (3, 2))),
    "isodata": ("Original MSL", "#506074", ":"),
    "msl_robust": ("Optimized MSL", "#007565", "-"),
    "cool_inspired": ("COOL-inspired", "#b03358", (0, (5, 2, 1, 2))),
    "random": ("RandomSL", "#727d8a", "--"),
    "msl_sync": ("MSL + round sync", "#063960", "-"),
    "msl_heads": ("MSL + group heads", "#063960", "-"),
    "msl_heads_sync": ("MSL + heads + sync", "#063960", "-"),
}


def draw(root, *, prefix="", highlight="msl_robust"):
    curves = read_csv(root / "tables" / f"{prefix}curves.csv")
    summary = sorted(read_csv(root / "tables" / f"{prefix}summary.csv"), key=lambda row: -float(row["accuracy"]))
    rounds = sorted({int(r["round"]) for r in curves})
    plt.rcParams.update({"font.size": 9, "axes.spines.right": False, "axes.spines.top": False,
                         "axes.edgecolor": "#c6cdd4", "pdf.fonttype": 42, "axes.titleweight": "bold",
                         "text.color": "#17283c", "axes.labelcolor": "#304258"})
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.25, 1]})
    fig.subplots_adjust(left=.065, right=.98, top=.84, bottom=.21, wspace=.43)
    a.set_title("(a)  Mean test accuracy", loc="left", pad=12)
    b.set_title("(b)  Round 200", loc="left", pad=12)
    for method, (name, color, style) in STYLE.items():
        block = [r for r in curves if r["method"] == method]
        if not block:
            continue
        values = [mean(float(r["accuracy"]) for r in block if int(r["round"]) == i) for i in rounds]
        a.plot(rounds, [v * 100 for v in values], color=color, ls=style, label=name,
               lw=2.1 if method == highlight else 1.6)
    a.set(xlabel="Communication round", ylabel="Accuracy (%)", xticks=[0, 50, 100, 150, 200])
    a.legend(loc="lower right", frameon=False, fontsize=8.5, ncol=2, columnspacing=1.15)
    a.grid(axis="y", color="#e3e8ed")
    b.grid(axis="x", color="#e3e8ed")
    b.set_yticks(range(len(summary)), [STYLE[r["method"]][0] for r in summary])
    b.set_ylim(len(summary) - .5, -.5)
    b.set_xlabel("Score (%)")
    b.tick_params(axis="y", length=0, pad=8)
    for i, r in enumerate(summary):
        color = STYLE[r["method"]][1]
        for key, marker, offset in (("accuracy", "o", -.12), ("macro_f1", "s", .12)):
            b.errorbar(100 * float(r[key]), i + offset, xerr=100 * float(r[key + "_sd"]),
                       color=color, capsize=2.5, marker=marker, markersize=5,
                       mfc="white" if marker == "s" else color, lw=1.25)
    b.legend(handles=[Line2D([], [], color="#35475b", marker=marker, mfc=fill, label=label)
                      for marker, fill, label in (("o", "#35475b", "Accuracy"), ("s", "white", "Macro-F1"))],
             loc="lower right", frameon=False, ncol=2, fontsize=8.5)
    fig.text(.065, .046, "IEMOCAP   /   Session 5 held out   /   1,241 utterances   /   "
             "Three training seeds per method   /   Error bars show one sample standard deviation",
             color="#546572", fontsize=8.5)
    dest = root / "figures"
    dest.mkdir(exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(dest / f"iemocap.{extension}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    root = parser.parse_args().root
    run(root)
    draw(root)
