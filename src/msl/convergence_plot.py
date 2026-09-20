"""Offline Macro-F1 convergence figures in the old paper style. Training is not started."""

from __future__ import annotations

import csv
import os
from pathlib import Path
import tempfile

import numpy as np

from msl.protocol import DATASETS, ROUNDS, TRAIN_CONDITIONS, budgets_for, dataset_names
from msl.report import _collect_runs, convergence_rows

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "msl_matplotlib_cache"))

# Okabe–Ito paper palette. Ours keeps the original blue; KMeans-5 uses vermillion
# instead of sky-blue so the two blues no longer collide.
DISPLAY_NAMES = {
    "random": "RandomSL",
    "isodata": "Ours-ISODATA",
    "kmeans_2": "KMeans-2",
    "kmeans_3": "KMeans-3",
    "kmeans_4": "KMeans-4",
    "kmeans_5": "KMeans-5",
    "gmm_bic": "GMM+BIC",
}
PLOT_ORDER = ("random", "isodata", "kmeans_2", "kmeans_3", "kmeans_4", "kmeans_5", "gmm_bic")
METHOD_STYLE = {
    "RandomSL": {"color": "#4D4D4D", "linestyle": "--", "marker": "o"},
    "Ours-ISODATA": {"color": "#0072B2", "linestyle": "-", "marker": "s"},
    "KMeans-2": {"color": "#009E73", "linestyle": "-", "marker": "D"},
    "KMeans-3": {"color": "#CC79A7", "linestyle": "-", "marker": "P"},
    "KMeans-4": {"color": "#E69F00", "linestyle": "-", "marker": "X"},
    "KMeans-5": {"color": "#D55E00", "linestyle": "-", "marker": "v"},
    "GMM+BIC": {"color": "#000000", "linestyle": "-.", "marker": "h"},
}


def _import_plt():
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["ps.fonttype"] = 42
    matplotlib.rcParams["font.size"] = 9
    import matplotlib.pyplot as plt

    return plt


def figure_dir(root: Path, dataset: str, budget: int) -> Path:
    unit = DATASETS[dataset]["unit"]
    return Path(root) / dataset / unit / "summary" / f"B{budget}" / "figures"


def plot_budget(root: Path, dataset: str, budget: int, metric: str = "macro_f1") -> Path | None:
    collected = _collect_runs(root, dataset, budget)
    if not any(collected[condition] for condition in TRAIN_CONDITIONS):
        return None
    rows = convergence_rows(collected)
    if not rows:
        return None
    dest = figure_dir(root, dataset, budget)
    dest.mkdir(parents=True, exist_ok=True)
    series = {condition: {"round": [], "mean": [], "std": []} for condition in TRAIN_CONDITIONS}
    for row in rows:
        for condition in TRAIN_CONDITIONS:
            mean, std = row["methods"][condition]
            if mean is None:
                continue
            series[condition]["round"].append(float(row["round"]))
            series[condition]["mean"].append(float(mean))
            series[condition]["std"].append(0.0 if std is None else float(std))
    plt = _import_plt()
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(7.16, 3.35))
    legend_handles = []
    ours_xy = None
    ours_style = METHOD_STYLE[DISPLAY_NAMES["isodata"]]
    for condition in PLOT_ORDER:
        values = series[condition]
        if len(values["round"]) < 2:
            continue
        label = DISPLAY_NAMES[condition]
        style = METHOD_STYLE[label]
        xs = np.asarray(values["round"], dtype=float)
        means = np.asarray(values["mean"], dtype=float)
        if condition == "isodata":
            ours_xy = (xs, means)
            legend_handles.append(
                Line2D(
                    [0],
                    [0],
                    color=style["color"],
                    linestyle=style["linestyle"],
                    marker=style["marker"],
                    linewidth=2.05,
                    markersize=4.2,
                    markerfacecolor=style["color"],
                    markeredgecolor="white",
                    markeredgewidth=0.45,
                    label=label,
                )
            )
            continue
        line, = ax.plot(
            xs,
            means,
            label=label,
            color=style["color"],
            linestyle=style["linestyle"],
            marker=style["marker"],
            markevery=1,
            linewidth=1.35,
            markersize=3.1,
            alpha=0.92,
            zorder=2,
            solid_capstyle="round",
        )
        legend_handles.append(line)
    if ours_xy is not None:
        xs, means = ours_xy
        ax.plot(
            xs,
            means,
            color="white",
            linestyle="-",
            linewidth=3.2,
            marker=ours_style["marker"],
            markevery=1,
            markersize=5.4,
            markerfacecolor="white",
            markeredgewidth=0.0,
            zorder=20,
            solid_capstyle="round",
        )
        ax.plot(
            xs,
            means,
            color=ours_style["color"],
            linestyle=ours_style["linestyle"],
            marker=ours_style["marker"],
            markevery=1,
            linewidth=2.05,
            markersize=4.2,
            markerfacecolor=ours_style["color"],
            markeredgecolor="white",
            markeredgewidth=0.45,
            zorder=21,
            solid_capstyle="round",
        )
    ax.set_xlabel("Communication Round")
    ax.set_ylabel("Macro-F1" if metric == "macro_f1" else metric)
    ax.set_xlim(0, ROUNDS)
    ax.grid(True, linewidth=0.4, alpha=0.28)
    ax.set_axisbelow(True)
    ax.legend(legend_handles, [handle.get_label() for handle in legend_handles], frameon=False, ncol=3)
    ax.set_title(f"{dataset} (B={budget})")
    fig.tight_layout()
    pdf_path = dest / "convergence_macro_f1.pdf"
    png_path = dest / "convergence_macro_f1.png"
    fig.savefig(pdf_path, facecolor="white", bbox_inches="tight")
    fig.savefig(png_path, facecolor="white", bbox_inches="tight", dpi=300)
    plt.close(fig)
    csv_path = dest / "convergence_macro_f1.csv"
    fields = ["round"]
    for condition in PLOT_ORDER:
        fields.extend([f"{DISPLAY_NAMES[condition]}_mean", f"{DISPLAY_NAMES[condition]}_std"])
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            payload = {"round": row["round"]}
            for condition in PLOT_ORDER:
                mean, std = row["methods"][condition]
                payload[f"{DISPLAY_NAMES[condition]}_mean"] = "" if mean is None else f"{mean:.6f}"
                payload[f"{DISPLAY_NAMES[condition]}_std"] = "" if std is None else f"{std:.6f}"
            writer.writerow(payload)
    return png_path


def plot_output_root(output_root: Path, dataset: str | None = None) -> list[Path]:
    written = []
    names = dataset_names() if dataset in (None, "all") else (dataset,)
    for name in names:
        for budget in budgets_for(name):
            path = plot_budget(output_root, name, budget)
            if path is not None:
                written.append(path)
    return written
