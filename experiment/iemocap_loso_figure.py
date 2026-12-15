"""Draw IEMOCAP leave-one-session-out results from session means and seed SDs."""
from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from experiment.iemocap_loso import ROOT, SESSIONS
from experiment.submission.common import read_csv

PRIMARY = ("msl_decoupled", "guard")
ORIGINAL = ("msl_replay", "entropy")
MASKED = ("msl_replay", "mask_video")
CONTROL = ("msl_at_control", "mask_video")
BASELINES = [ORIGINAL, ("msl_replay", "temperature"),
             ("fedavg_lf", "mean_probabilities"), ("fedavg_lf", "guard")]
INK, TEAL, RUST, GREY = "#1d3249", "#007767", "#a14024", "#506780"


def series(root):
    rows = {}
    for r in read_csv(root / "tables/sessions.csv"):
        key = (int(r["fold"]), r["method"], r["rule"])
        if key in rows:
            raise ValueError(f"duplicate session result {key}")
        rows[key] = r

    def values(method, metric="accuracy"):
        column = [100 * float(rows[(fold, *method)][metric]) for fold in SESSIONS]
        if not all(0 <= x <= 100 for x in column):
            raise ValueError(f"invalid {metric} for {method}")
        return column

    def difference(a, b):
        paired = [x - y for x, y in zip(values(a), values(b), strict=True)]
        return [*paired, mean(paired)]

    scores = [(values(PRIMARY, key), values(PRIMARY, key + "_sd")) for key in ("accuracy", "macro_f1")]
    gains = [difference(PRIMARY, base) for base in BASELINES]
    video = [difference(ORIGINAL, MASKED), difference(CONTROL, MASKED)]
    return scores, gains, video


def draw(root):
    scores, gains, video = series(root)
    n = len(SESSIONS)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#cad7e0", "font.size": 9, "pdf.fonttype": 42,
                         "text.color": INK, "axes.labelcolor": INK, "axes.titleweight": "bold",
                         "xtick.color": INK, "ytick.color": INK})
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(11, 4.6), sharey=True,
                                  gridspec_kw={"width_ratios": [3.1, 4, 2]})
    fig.subplots_adjust(left=.084, right=.985, wspace=.12, top=.755, bottom=.25)
    for axis, title in zip((a, b, c), ("(a)  Primary model (%)", "(b)  Primary minus comparator (pp)",
                                      "(c)  Video effects (pp)"), strict=True):
        axis.set_title(title, loc="left", fontsize=10, y=1.255, pad=0)
        axis.set_ylim(n + .5, -.5)
        axis.tick_params(length=0, pad=6)
        axis.axhline(n - .5, color=GREY, lw=.9, zorder=3)
    a.set_yticks(range(n + 1), [f"Session {s}" for s in SESSIONS] + ["Mean"])
    a.get_yticklabels()[-1].set_weight("bold")
    a.set_axisbelow(True)
    a.grid(axis="x", color="#e2e9ee")
    a.axhspan(n - .5, n + .5, color="#edf4f7", zorder=-2)
    for (centers, sd), label, marker, color, offset in zip(
            scores, ("Accuracy", "Macro-F1"), ("o", "s"), (TEAL, INK), (-.14, .14), strict=True):
        style = dict(marker=marker, mfc=color if marker == "o" else "white", color=color, ms=5, ls="none")
        a.errorbar(centers, [i + offset for i in range(n)], xerr=sd, capsize=2.5, lw=1.2, **style)
        a.plot(mean(centers), n + offset, label=label, **style)
    a.margins(x=.08)
    a.locator_params(axis="x", nbins=5)
    midpoint = mean(a.get_xlim())
    for (centers, _), offset, color in zip(scores, (-.14, .14), (TEAL, INK), strict=True):
        x = mean(centers)
        side = 1 if x <= midpoint else -1
        a.annotate(f"{x:.2f}", (x, n + offset), xytext=(side * 7, 0), textcoords="offset points",
                   ha="left" if side > 0 else "right", va="center", fontsize=8, color=color, weight="bold")
    a.legend(loc="lower center", bbox_to_anchor=(.5, 1.04), frameon=False,
             ncol=2, handletextpad=.25, columnspacing=1.)

    colors = LinearSegmentedColormap.from_list("delta", ["#f5bca7", "#f6f8fa", "#91d8cc"])
    limit = max(.1, max(abs(value) for column in gains + video for value in column))
    for axis, columns, labels in (
            (b, gains, ["MSL\nentropy", "MSL\ntemperature", "FedAvg-LF\noriginal", "FedAvg-LF\nguard"]),
            (c, video, ["Include at\ninference", "Exclude in\ntraining"])):
        axis.spines[:].set_visible(False)
        axis.xaxis.tick_top()
        axis.set_xticks(range(len(columns)), labels, fontsize=8.6)
        axis.set_xlim(-.5, len(columns) - .5)
        for j, column in enumerate(columns):
            for i, value in enumerate(column):
                shade = colors(.5 + .5 * value / limit)
                axis.add_patch(plt.Rectangle((j - .49, i - .47), .98, .94, color=shade, lw=0))
                sign = f"{value:+.2f}" if abs(value) >= .005 else "0.00"
                axis.text(j, i, sign.replace("-", "−"), ha="center", va="center",
                          color="#005246" if value >= .005 else RUST if value <= -.005 else INK,
                          weight="bold" if i == n else "normal")
    fig.text(.084, .101, "IEMOCAP  /  Round 200  /  Primary model uses separate losses and a disagreement guard. "
             "Bars show ±1 SD over three seeds. Means weight sessions equally.", fontsize=8.2, color=GREY)
    fig.text(.084, .052, "Differences are in accuracy percentage points (pp). "
             "Both video comparisons use joint training with video masked only at inference as the reference.",
             fontsize=8.2, color=GREY)
    dest = root / "figures"
    dest.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(dest / f"loso.{ext}", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    draw(parser.parse_args().root)
