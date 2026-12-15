"""Show replayed coverage, paired accuracy changes and single-group accuracy."""
from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiment.iemocap_encoder import ROOT, CYCLE, STYLE
from experiment.iemocap_loso import SESSIONS
from experiment.iemocap_loso_train import REPLAY
from experiment.submission.common import read_csv


def draw(root):
    source = root / "tables"
    coverage = [r for r in read_csv(source / "coverage.csv") if r["split"] == "outer"]
    sessions = read_csv(source / "sessions.csv")
    scores = {(r["method"], r["rule"], int(r["fold"])): 100 * float(r["accuracy"]) for r in sessions}
    ink, teal, gold, grey = "#193852", "#00776d", "#ad4d1f", "#597189"
    methods = [(REPLAY, "Random batches", grey), (CYCLE, "Cycling", teal),
               (STYLE, "Cycling + audio mix", gold)]
    plt.rcParams.update({"pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#bdced8", "font.size": 9, "text.color": ink,
                         "xtick.color": ink, "ytick.color": ink, "axes.titlecolor": ink})
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(11.6, 4.4), gridspec_kw={"width_ratios": [1, 1.28, 1.18]})
    fig.subplots_adjust(bottom=.25, top=.76, left=.055, right=.984, wspace=.32)
    for axis, name in zip((a, b, c), ("(a)  Training coverage (%)",
                                      "(b)  Accuracy gain over random batches (pp)",
                                      "(c)  Mean accuracy (%)")):
        axis.set_title(name, loc="left", pad=14, size=10, weight="bold")
        axis.tick_params(length=0)
    a.grid(axis="y", color="#e3eaf0")
    a.set_axisbelow(True)
    rounds = (50, 100, 200)
    for method, _, color in methods[:2]:
        values = [100 * mean(float(r["coverage"]) for r in coverage
                             if r["method"] == method and int(r["round"]) == t) for t in rounds]
        a.plot(rounds, values, "o-", lw=2.1, color=color, ms=5)
        for t, v in zip(rounds, values):
            a.text(t, v + (5 if method == CYCLE else -6), f"{v:.1f}", ha="center", color=color)
    a.set(xlim=(30, 220), xticks=rounds, ylim=(20, 114), yticks=range(20, 101, 20))
    a.set_xlabel("Round", labelpad=8, color=ink)
    b.axvline(0, color=grey, lw=.9)
    b.axhspan(4.5, 5.5, color="#eef4f6")
    b.set_yticks(range(6), [f"S{t}" for t in SESSIONS] + ["Mean"])
    b.set_ylim(5.5, -.5)
    for (m, _, color), offset in zip(methods[1:3], [-.15, .15]):
        delta = [scores[m, "temperature", t] - scores[REPLAY, "temperature", t] for t in SESSIONS]
        for y, value in enumerate([*delta, mean(delta)]):
            b.barh(y + offset, value, height=.23, color=color)
            b.annotate(f"{value:+.2f}".replace("-", "−"), (value, y+offset),
                       xytext=(4 if value >= 0 else -4, 0), textcoords="offset points", va="center",
                       ha="right" if value < 0 else "left", fontsize=8, color=color)
    b.margins(x=.24)
    b.locator_params(axis="x", nbins=5)
    c.spines[:].set_visible(False)
    c.set_xticks(range(3), ["Random\nbatches", "Cycling", "Cycling +\naudio mix"])
    c.set_yticks(range(4), ["Audio", "Video", "Text", "Fused"])
    c.set(xlim=(-.5, 2.5), ylim=(3.5, -.5))
    for i, rule in enumerate(("audio", "video", "text", "temperature")):
        values = [mean(scores[m, rule, t] for t in SESSIONS) for m, _, _ in methods[:3]]
        for j, value in enumerate(values):
            c.add_patch(plt.Rectangle((j-.485, i-.48), .97, .96, lw=0,
                        facecolor="#cae9e3" if value == max(values) else "#eef3f7"))
            c.text(j, i, f"{value:.2f}", ha="center", va="center", weight="bold" if i == 3 else "normal")
    fig.legend([plt.Line2D([], [], color=color, lw=3) for _, _, color in methods[:3]],
               [name for _, name, _ in methods[:3]], loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(.5, .985))
    fig.text(.055, .058, "IEMOCAP  /  5 held-out sessions  /  3 seeds  /  200 rounds. "
             "All MSL variants use joint training and group temperature scaling. Audio mixing is training-only.",
             fontsize=8.5, color=grey)
    dest = root / "figures"
    dest.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(dest / f"encoder.{ext}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    draw(parser.parse_args().root)
