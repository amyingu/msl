#!/usr/bin/env python3
"""Generate paper-ready convergence figure and source CSV for one dataset/B package."""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

import numpy as np

from paper_result_utils import (
    EVAL_EVERY,
    FINAL_ROUND,
    FORMAL_UNITS,
    METHOD_STYLE,
    add_training_args,
    display_method,
    output_figures_dir,
    read_csv,
    require_formal_budget,
    safe_float,
    training_run_dir,
    write_csv,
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
    matplotlib.rcParams["font.size"] = 9
    import matplotlib.pyplot as plt

    return plt


def build_series(args: argparse.Namespace) -> dict[str, dict[str, list[float]]]:
    series: dict[str, dict[str, list[float]]] = {}
    for method in args.methods:
        label = display_method(method)
        series[label] = {"round": [], "mean": [], "std": []}
        for round_index in range(EVAL_EVERY, FINAL_ROUND + 1, EVAL_EVERY):
            values = []
            for unit in FORMAL_UNITS[args.dataset]:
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
                values.append(safe_float(at_round[args.metric]))
            series[label]["round"].append(float(round_index))
            series[label]["mean"].append(float(np.mean(values)))
            series[label]["std"].append(float(np.std(values)))
    return series


def source_rows(series: dict[str, dict[str, list[float]]]) -> tuple[list[dict[str, str]], list[str]]:
    labels = list(series)
    rounds = [int(value) for value in series[labels[0]]["round"]]
    rows = []
    for index, round_index in enumerate(rounds):
        row: dict[str, str] = {"round": str(round_index)}
        for label in labels:
            row[f"{label}_mean"] = f"{series[label]['mean'][index]:.6f}"
            row[f"{label}_std"] = f"{series[label]['std'][index]:.6f}"
        rows.append(row)
    fields = ["round"]
    for label in labels:
        fields.extend([f"{label}_mean", f"{label}_std"])
    return rows, fields


def plot(args: argparse.Namespace, series: dict[str, dict[str, list[float]]], pdf_path: Path, png_path: Path) -> None:
    plt = import_matplotlib()
    fig, ax = plt.subplots(figsize=(7.16, 3.35))

    for label, values in series.items():
        style = METHOD_STYLE.get(label, {"color": None, "linestyle": "-", "marker": "o"})
        xs = np.asarray(values["round"], dtype=float)
        means = np.asarray(values["mean"], dtype=float)
        stds = np.asarray(values["std"], dtype=float)
        ax.plot(
            xs,
            means,
            label=label,
            color=style["color"],
            linestyle=style["linestyle"],
            marker=style["marker"],
            markevery=4,
            linewidth=1.45,
            markersize=3.1,
        )
        if args.std_band:
            ax.fill_between(xs, means - stds, means + stds, color=style["color"], alpha=0.11, linewidth=0)

    ax.set_xlabel("Communication Round")
    ylabel = {"macro_f1": "Macro-F1", "weighted_f1": "Weighted-F1", "accuracy": "Accuracy"}[args.metric]
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, FINAL_ROUND)
    ax.grid(True, linewidth=0.4, alpha=0.28)
    ax.legend(frameon=False, ncol=3 if len(series) > 4 else 1)
    ax.set_title(f"{args.dataset} (B={args.clients_per_round})")
    fig.tight_layout()

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path, facecolor="white", bbox_inches="tight")
    fig.savefig(png_path, facecolor="white", bbox_inches="tight", dpi=300)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate convergence PDF/PNG and source CSV for one dataset/B package.")
    add_training_args(parser)
    parser.add_argument("--metric", choices=METRICS, default="macro_f1")
    parser.add_argument("--std-band", action="store_true", help="Draw cross-unit mean ± std shading.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    require_formal_budget(args.dataset, args.clients_per_round)
    output_dir = output_figures_dir(
        args.dataset,
        args.clients_per_modality,
        args.clients_per_round,
        args.output_root,
        args.results_root,
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    base = f"convergence_{args.metric}"
    pdf_path = output_dir / f"{base}.pdf"
    png_path = output_dir / f"{base}.png"
    source_path = output_dir / f"{base}_source.csv"
    for path in (pdf_path, png_path, source_path):
        if path.exists() and not args.overwrite:
            raise RuntimeError(f"output exists; pass --overwrite to replace: {path}")

    series = build_series(args)
    rows, fields = source_rows(series)
    write_csv(source_path, rows, fields, overwrite=True)
    plot(args, series, pdf_path, png_path)

    print("PAPER_FIGURES = READY")
    print(f"dataset = {args.dataset}")
    print(f"B = {args.clients_per_round}")
    print(f"methods = {' '.join(args.methods)}")
    print(f"metric = {args.metric}")
    print(f"output_dir = {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
