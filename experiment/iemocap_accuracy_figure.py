"""Paper figure for locked IEMOCAP test sessions and the separate dialogue setting."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from experiment.submission.common import read_csv

ROOT = Path("outputs/iemocap-accuracy-v1")
MSL, WEIGHTED, FED = "msl_cycle", "msl_cycle_sqrt", "fedavg_lf"
INK, SLATE, TEAL, RUST, BLUE = "#183248", "#5e7386", "#00766d", "#b4481c", "#375d9b"
STYLES = {MSL: ("MSL", TEAL, "o"), WEIGHTED: ("Weighted MSL", RUST, "s"),
          FED: ("FedAvg-LF", BLUE, "^")}
CLASSES = {"angry": "Anger", "happy_excited": "Happy /\nexcited", "sad": "Sadness", "neutral": "Neutral"}
SINGLE = {"temperature": "Temperature", "prior": "Temperature\n+ prior",
          "matrix_prior": "Matrix\n+ prior", "selected": "Inner CV"}
DIALOGUE = {"temperature": "No history", "whole_dialogue": "All prior\nspeakers", "same_speaker": "Same\nspeaker"}


def read_panel(folder, prefix, methods, rules):
    expected = {(m, r) for m in methods for r in rules}
    summary = {}
    for row in read_csv(folder / f"{prefix}summary.csv"):
        key = row["method"], row["rule"]
        if key in expected:
            value = float(row["accuracy"])
            if key in summary or not 0 <= value <= 1:
                raise ValueError(f"invalid or duplicate accuracy for {key}")
            summary[key] = value * 100
    if set(summary) != expected:
        raise ValueError(f"missing accuracy rows {expected - set(summary)}")
    sessions = {}
    for row in read_csv(folder / f"{prefix}sessions.csv"):
        key = row["method"], row["rule"]
        if key in expected:
            f = int(row["fold"])
            if (key, f) in sessions or not 1 <= f <= 5 or not 0 <= float(row["accuracy"]) <= 1:
                raise ValueError("invalid or duplicate test session")
            sessions[key, f] = float(row["accuracy"]) * 100
    for key in expected:
        if not math.isclose(mean(sessions[key, f] for f in range(1, 6)), summary[key], abs_tol=1.e-8):
            raise ValueError(f"session average mismatch for {key}")
    return summary


def inputs(root):
    folder = root / "tables"
    single = read_panel(folder, "", STYLES, SINGLE)
    dialogue = read_panel(folder, "context_", (MSL, FED), DIALOGUE)
    for method in (MSL, FED):
        key = method, "temperature"
        if not math.isclose(single[key], dialogue[key], abs_tol=1.e-8):
            raise ValueError("independent-utterance references differ")
    effects = {}
    for row in read_csv(folder / "diagnosis_classes.csv"):
        if row["session"] != "mean":
            continue
        emotion = row["emotion"]
        if emotion in effects or emotion not in CLASSES:
            raise ValueError("unexpected emotion contribution")
        effects[emotion] = float(row["contribution_pp"])
    delta = single[MSL, "temperature"] - single[FED, "temperature"]
    if set(effects) != set(CLASSES) or not math.isclose(sum(effects.values()), delta, abs_tol=1.e-8):
        raise ValueError("class contributions do not reproduce the accuracy difference")
    return effects, single, dialogue


def contribution(axis, effects):
    values = [effects[key] for key in CLASSES]
    axis.barh(range(len(values)), values, color=[TEAL if v > 0 else BLUE for v in values], height=.44)
    axis.axvline(0., color=SLATE, linewidth=.9)
    for i, v in enumerate(values):
        axis.annotate(f"{v:+.2f}", xy=(v, i), xytext=(4 if v > 0 else -4, 0),
                      textcoords="offset points", va="center", ha="left" if v > 0 else "right",
                      fontsize=9, weight="bold", color=TEAL if v > 0 else BLUE)
    axis.set(ylim=(len(values) - .5, -.5), xlim=(min(values) - 1.9, max(values) + 1.9),
             xticks=range(-4, 5, 2), xlabel="Contribution to accuracy gap (pp)")
    axis.set_yticks(range(len(values)), list(CLASSES.values()))
    axis.text(0, 1.115, f"MSL minus FedAvg-LF    {sum(values):+.2f} pp",
              transform=axis.transAxes, fontsize=9.3, color=SLATE, va="center")


def dots(axis, scores, rules, methods):
    lo, hi = min(scores.values()), max(scores.values())
    step = 2 if hi - lo > 4 else 1 if hi - lo > 1.25 else .5
    left, right = math.floor((lo - .16 * step) / step), math.ceil((hi + .16 * step) / step)
    ticks = [i * step for i in range(left, right + 1)]
    axis.set(ylim=(len(rules) - .5, -.5), xticks=ticks,
             xlim=(ticks[0], max(ticks[-1], hi + .24 * (hi - ticks[0]))), xlabel="Accuracy (%)")
    axis.set_yticks(range(len(rules)), list(rules.values()))
    for j in range(len(rules) - 1):
        axis.axhline(j + .5, linewidth=.7, color="#dce5e8")
    handles = []
    for i, method in enumerate(methods):
        label, color, marker = STYLES[method]
        handles.append(Line2D([], [], color=color, label=label, marker=marker, ls="none", ms=6))
        for j, rule in enumerate(rules):
            y = j + (i - (len(methods) - 1) / 2) * (.265 if len(methods) > 2 else .35)
            value = scores[method, rule]
            axis.plot(value, y, color=color, marker=marker, ms=6, ls="none")
            axis.annotate(f"{value:.2f}", (value, y), xytext=(6, 0), textcoords="offset points",
                          va="center", color=color, fontsize=8.8, weight="bold")
    axis.legend(handles=handles, ncol=len(methods), loc="center left", bbox_to_anchor=(0, 1.115),
                frameon=False, fontsize=8.6, handletextpad=.4, columnspacing=1.25, handlelength=.7,
                borderaxespad=0., borderpad=0.)


def draw(root):
    effects, single, dialogue = inputs(root)
    plt.rcParams.update({"pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": "#bdced8", "font.size": 9,
                         "text.color": INK, "xtick.color": INK, "ytick.color": INK,
                         "axes.titlecolor": INK, "axes.labelcolor": INK, "axes.labelpad": 8})
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.8), gridspec_kw={"width_ratios": [1, 1.15, 1]})
    fig.subplots_adjust(left=.074, right=.983, top=.765, bottom=.245, wspace=.34)
    titles = ("(a)  Baseline gap by emotion", "(b)  Single utterance", "(c)  Dialogue history")
    for ax, title in zip(axes, titles, strict=True):
        ax.set_title(title, loc="left", fontsize=11, weight="bold", pad=56)
        ax.tick_params(length=0, pad=5)
        ax.grid(axis="x", color="#e3eaf0", linewidth=.75)
        ax.set_axisbelow(True)
    contribution(axes[0], effects)
    dots(axes[1], single, SINGLE, tuple(STYLES))
    dots(axes[2], dialogue, DIALOGUE, (MSL, FED))
    fig.text(.023, .072, "IEMOCAP   /   Round 200   /   5 held-out sessions   /   3 seeds.     "
             "Class contributions use temperature scaling.   Inner CV selects a rule on held-out dialogues.",
             fontsize=8.6, color=SLATE)
    fig.text(.023, .033, "Weighted MSL uses square-root class frequencies.   "
             "Panel (c) adds predictions from earlier turns that ended before or at the current start time.",
             fontsize=8.6, color=SLATE)
    dest = root / "figures"
    dest.mkdir(exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(dest / f"accuracy.{suffix}", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    draw(parser.parse_args().root)
