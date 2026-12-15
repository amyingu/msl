"""Plot paired accuracy and video contributions using aggregate data only."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiment.iemocap_reliability import REPLAY, ROOT, SEPARATE
from experiment.submission.common import read_csv


def draw(root):
    summary = {(r["method"], r["rule"]): r for r in read_csv(root / "tables/final_summary.csv")}
    diag = read_csv(root / "tables/final_diagnostics.csv")
    methods = [(REPLAY, "entropy", "Original entropy fusion"),
               (REPLAY, "temperature", "Temperature only"),
               (SEPARATE, "entropy", "Separate losses"),
               (SEPARATE, "temperature", "Separate + temperature"),
               (SEPARATE, "guard", "Validation selection")]
    ink, teal, rust, grey = "#1d3249", "#007767", "#bb522e", "#58718a"
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#c7d2da", "font.size": 9, "pdf.fonttype": 42,
                         "text.color": ink, "axes.labelcolor": ink, "axes.titleweight": "bold"})
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.1), sharey=True)
    fig.subplots_adjust(left=.185, right=.97, wspace=.22, top=.82, bottom=.24)
    a.set_title("(a)  Session 5 accuracy", pad=16, loc="left")
    b.set_title("(b)  Prediction changes when video is added", pad=16, loc="left")
    for axis in (a, b):
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#e6ebf0")
        axis.tick_params(length=0, pad=7)
        axis.axhspan(3.55, 4.45, color="#eaf6f4", zorder=-2)
    a.set_yticks(range(len(methods)), [name for _, _, name in methods])
    a.set_ylim(4.55, -.55)
    a.set_xlabel("Accuracy (%)")
    a.set_xlim(62, 68)
    b.set_xlim(-500, 500)
    b.set_xticks([-400, -200, 0, 200, 400], ["400", "200", "0", "200", "400"])
    b.set_xlabel("Correct to wrong                 Wrong to correct")
    b.axvline(0, lw=.8, color=ink)
    for i, (method, rule, _) in enumerate(methods):
        metrics = summary[method, rule]
        center = 100 * float(metrics["accuracy"])
        spread = 100 * float(metrics["accuracy_sd"])
        a.errorbar(center, i, xerr=spread, lw=1.5, capsize=3.5, marker="o", color=teal if i == 4 else grey)
        a.text(center + spread + .16, i, f"{center:.2f}", va="center")
        rows = [r for r in diag if (r["method"], r["rule"], r["group"]) == (method, rule, "video")]
        for key, sign, color in (("harmed", -1, rust), ("corrected", 1, teal)):
            n = sum(int(r[key]) for r in rows)
            b.barh(i, sign*n, height=.41, color=color)
            b.text(sign*(n+13), i, str(n), ha="right" if sign < 0 else "left", va="center", color=color)
    fig.text(.185, .045, "IEMOCAP  /  1,241 utterances  /  Round 200  /  Accuracy shows mean ± one SD across three seeds. "
             " Counts sum the three runs.", color=grey, fontsize=8.5)
    dest = root / "figures"
    dest.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(dest / f"reliability.{ext}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    draw(parser.parse_args().root)
