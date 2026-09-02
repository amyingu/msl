#!/usr/bin/env python3
"""Generate convergence tables and a convergence figure for one dataset."""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from paper_result_utils import (
    EVAL_EVERY,
    FINAL_ROUND,
    METHOD_STYLE,
    add_common_dataset_args,
    add_training_args,
    default_output_root,
    display_method,
    fmt_avg_std,
    read_csv,
    safe_float,
    training_run_dir,
    write_csv,
    FORMAL_UNITS,
)


METRICS = ("macro_f1", "weighted_f1", "accuracy")


def import_matplotlib():
    cache_dir = Path(tempfile.gettempdir()) / "msl_matplotlib_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["ps.fonttype"] = 42
    import matplotlib.pyplot as plt

    return plt


def build_rows(args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, dict[str, list[float]]]]:
    rows = []
    figure_rows = []
    plot_data: dict[str, dict[str, list[float]]] = {}
    units = FORMAL_UNITS[args.dataset]
    for method in args.methods:
        label = display_method(method)
        plot_data[label] = {"round": [], "mean": [], "std": []}
        for round_index in range(EVAL_EVERY, FINAL_ROUND + 1, EVAL_EVERY):
            values_by_metric: dict[str, list[float]] = {metric: [] for metric in METRICS}
            for unit in units:
                run_dir = training_run_dir(
                    args.results_root,
                    args.dataset,
                    args.clients_per_modality,
                    args.clients_per_round,
                    unit,
                    method,
                    args.fusion,
                )
                curve = read_csv(run_dir / "convergence.csv")
                at_round = next((row for row in curve if int(row["round"]) == round_index), None)
                if at_round is None:
                    raise RuntimeError(f"missing round {round_index}: {run_dir / 'convergence.csv'}")
                for metric in METRICS:
                    values_by_metric[metric].append(safe_float(at_round[metric]))
            rows.append(
                {
                    "method": label,
                    "round": round_index,
                    "macro_f1": fmt_avg_std(values_by_metric["macro_f1"]),
                    "weighted_f1": fmt_avg_std(values_by_metric["weighted_f1"]),
                    "accuracy": fmt_avg_std(values_by_metric["accuracy"]),
                }
            )
            metric_values = values_by_metric[args.metric]
            plot_data[label]["round"].append(round_index)
            plot_data[label]["mean"].append(float(np.mean(metric_values)))
            plot_data[label]["std"].append(float(np.std(metric_values)))
    for round_index in range(EVAL_EVERY, FINAL_ROUND + 1, EVAL_EVERY):
        row = {"round": round_index}
        for method in args.methods:
            label = display_method(method)
            idx = plot_data[label]["round"].index(round_index)
            row[label] = f"{plot_data[label]['mean'][idx]:.4f}"
        figure_rows.append(row)
    return rows, figure_rows, plot_data


def plot_curve(args: argparse.Namespace, plot_data: dict[str, dict[str, list[float]]], path: Path) -> None:
    plt = import_matplotlib()
    fig, ax = plt.subplots(1, 1, figsize=(7.16, 3.2))
    for label, series in plot_data.items():
        style = METHOD_STYLE.get(label, {"color": None, "linestyle": "-", "marker": "o"})
        xs = np.asarray(series["round"], dtype=float)
        means = np.asarray(series["mean"], dtype=float)
        stds = np.asarray(series["std"], dtype=float)
        ax.plot(xs, means, label=label, color=style["color"], linestyle=style["linestyle"], marker=style["marker"], markevery=4, linewidth=1.4, markersize=3.2)
        if not args.no_std_band:
            ax.fill_between(xs, means - stds, means + stds, color=style["color"], alpha=0.12, linewidth=0)
    ax.set_xlabel("Communication Round")
    ax.set_ylabel(args.metric)
    ax.set_xlim(0, FINAL_ROUND)
    ax.grid(True, linewidth=0.4, alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate convergence curve tables and PDF for one dataset.")
    add_common_dataset_args(parser)
    add_training_args(parser)
    parser.add_argument("--metric", choices=METRICS, default="macro_f1", help="Metric used for the PDF and figure CSV.")
    parser.add_argument("--no-std-band", action="store_true", help="Do not draw std shaded bands in the PDF.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_root = args.output_root or default_output_root(args.dataset, args.clients_per_modality, "convergence", args.clients_per_round)
    rows, figure_rows, plot_data = build_rows(args)
    base = f"convergence_curve_{args.dataset}_{args.fusion}"
    write_csv(output_root / f"{base}.csv", rows, ["method", "round", "macro_f1", "weighted_f1", "accuracy"], args.overwrite)
    write_csv(output_root / f"{base}_figure.csv", figure_rows, ["round", *(display_method(method) for method in args.methods)], args.overwrite)
    pdf_path = output_root / f"{base}.pdf"
    if pdf_path.exists() and not args.overwrite:
        raise RuntimeError(f"output exists; pass --overwrite to replace: {pdf_path}")
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    plot_curve(args, plot_data, pdf_path)
    print("CONVERGENCE_RESULTS = READY")
    print(f"output_root = {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
