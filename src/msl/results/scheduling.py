"""Compact scheduling tables and figures from completed formal runs."""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

from msl.protocol import CENTRALIZED_CONDITIONS, DATASETS, SCHEDULING_METHODS, SEEDS, scheduling_multipliers
from msl.quality_targets import TARGET_LEVELS, dataset_thresholds, load_quality_targets
from msl.results.excel import write_xlsx
from msl.results.style import PCA_COLORS, PCA_MARKERS, SCHEDULING_STYLE, finish_line_figure, pyplot, save_figure_formats


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _run_path(source: Path, dataset: str, multiplier: int, seed: int, method: str) -> Path:
    if method in CENTRALIZED_CONDITIONS:
        label = "weak" if method == "centralized_weak" else "paired"
        return source / dataset / "training" / "centralized" / f"seed_{seed}" / f"{label}.json"
    return source / dataset / "training" / f"M{multiplier}" / f"seed_{seed}" / f"{method}.json"


def _mean_sd(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else None


def _first_hit(curve: list[dict], threshold: float) -> int | None:
    return next((int(row["round"]) for row in curve if float(row["macro_f1"]) >= threshold), None)


def _pca_rows(source: Path, dataset: str) -> list[dict]:
    root = source / dataset
    fingerprints = _read_csv(root / "fingerprints" / "standardized.csv")
    features = [name for name in fingerprints[0] if name != "client_id"]
    matrix = np.asarray([[float(row[name]) for name in features] for row in fingerprints], dtype=np.float32)
    coords = PCA(n_components=2, random_state=42).fit_transform(matrix)
    truth = {row["client_id"]: row for row in _read_csv(root / "partition" / "true-modality.csv")}
    predicted = {
        row["client_id"]: int(row["pred_cluster"])
        for row in _read_csv(root / "clustering" / "assignments.csv")
        if row["method"] == "isodata"
    }
    return [
        {
            "dataset": dataset,
            "client_id": row["client_id"],
            "pc1": float(coords[index, 0]),
            "pc2": float(coords[index, 1]),
            "true_modality_id": int(truth[row["client_id"]]["true_modality_id"]),
            "true_modality_name": truth[row["client_id"]]["true_modality_name"],
            "pred_cluster": predicted[row["client_id"]],
        }
        for index, row in enumerate(fingerprints)
    ]


def _plot_pca(rows: list[dict], key: str, name_key: str | None, title: str, path: Path) -> None:
    plt = pyplot()
    fig, ax = plt.subplots(figsize=(5.2, 3.35))
    for index, label in enumerate(sorted({row[key] for row in rows})):
        subset = [row for row in rows if row[key] == label]
        name = str(label) if name_key is None else str(subset[0][name_key])
        ax.scatter(
            [row["pc1"] for row in subset], [row["pc2"] for row in subset],
            s=32, marker=PCA_MARKERS[index % len(PCA_MARKERS)], color=PCA_COLORS[index % len(PCA_COLORS)],
            edgecolors="black", linewidths=0.35, label=name if name_key else f"Cluster {label}",
        )
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.grid(True, linewidth=0.4, alpha=0.3)
    ax.set_title(title)
    ax.legend(loc="best", frameon=True)
    save_figure_formats(fig, path, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def _plot_convergence(rows: list[dict], dataset: str, multiplier: int, methods: tuple[str, ...], path: Path) -> None:
    plt = pyplot()
    fig, ax = plt.subplots(figsize=(7.16, 4.1))
    handles, labels = [], []
    for method in methods:
        label, color, linestyle, marker = SCHEDULING_STYLE[method]
        subset = [row for row in rows if row["multiplier"] == multiplier and row["method_key"] == method]
        rounds = sorted({row["round"] for row in subset})
        means = [statistics.mean(row["macro_f1"] for row in subset if row["round"] == value) for value in rounds]
        line, = ax.plot(rounds, means, color=color, linestyle=linestyle, marker=marker, linewidth=1.5, markersize=3.8)
        handles.append(line)
        labels.append(label)
    ax.set_xlabel("Training Round")
    ax.set_ylabel("Macro-F1")
    finish_line_figure(fig, ax, f"{dataset} (M={multiplier})", handles, labels, 4)
    save_figure_formats(fig, path, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def export_dataset(source: Path, output: Path, dataset: str, methods: tuple[str, ...]) -> None:
    root = source / dataset
    dest = output / dataset
    figures = dest / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    clustering_metrics = _read_csv(root / "clustering" / "metrics.csv")
    assignments = _read_csv(root / "clustering" / "assignments.csv")
    selected_cluster_methods = {method for method in methods if method not in {"random", *CENTRALIZED_CONDITIONS}}
    write_xlsx(dest / "clustering_metrics.xlsx", [row for row in clustering_metrics if row["method"] in selected_cluster_methods])
    write_xlsx(dest / "cluster_assignments.xlsx", [row for row in assignments if row["method"] in selected_cluster_methods])

    pca = _pca_rows(source, dataset)
    write_xlsx(dest / "pca.xlsx", pca)
    _plot_pca(pca, "true_modality_id", "true_modality_name", f"{dataset}: true modalities", figures / "pca_true.pdf")
    _plot_pca(pca, "pred_cluster", None, f"{dataset}: ISODATA", figures / "pca_isodata.pdf")

    thresholds = dataset_thresholds(load_quality_targets(source), dataset)
    metrics_rows, convergence_rows, target_rows = [], [], []
    for multiplier in scheduling_multipliers():
        for method in methods:
            for seed in SEEDS:
                path = _run_path(source, dataset, multiplier, int(seed), method)
                if not path.is_file():
                    raise FileNotFoundError(path)
                run = json.loads(path.read_text(encoding="utf-8"))
                final, curve = run["final"], run["convergence"]
                metrics_rows.append(
                    {
                        "dataset": dataset, "multiplier": multiplier, "method": SCHEDULING_STYLE[method][0],
                        "method_key": method, "seed": int(seed), "q_hat": final.get("q_hat"),
                        "scheduled_clients": final.get("budget"), "accuracy": final["accuracy"],
                        "macro_f1": final["macro_f1"], "weighted_f1": final["weighted_f1"],
                        "full_modality_coverage": final.get("full_modality_coverage_rate"),
                    }
                )
                for point in curve:
                    convergence_rows.append(
                        {
                            "dataset": dataset, "multiplier": multiplier, "method": SCHEDULING_STYLE[method][0],
                            "method_key": method, "seed": int(seed), "round": int(point["round"]),
                            "macro_f1": float(point["macro_f1"]),
                        }
                    )
                for level in TARGET_LEVELS:
                    target_rows.append(
                        {
                            "dataset": dataset, "multiplier": multiplier, "method": SCHEDULING_STYLE[method][0],
                            "seed": int(seed), "target": level, "threshold": thresholds[level],
                            "round_to_target": _first_hit(curve, thresholds[level]),
                        }
                    )

    summary_rows = []
    for multiplier in scheduling_multipliers():
        for method in methods:
            subset = [row for row in metrics_rows if row["multiplier"] == multiplier and row["method_key"] == method]
            summary = {
                "dataset": dataset, "multiplier": multiplier, "method": SCHEDULING_STYLE[method][0],
                "n_seeds": len(subset), "q_hat": subset[0]["q_hat"], "scheduled_clients": subset[0]["scheduled_clients"],
            }
            for metric in ("accuracy", "macro_f1", "weighted_f1", "full_modality_coverage"):
                values = [float(row[metric]) for row in subset if row[metric] is not None]
                mean, sd = _mean_sd(values)
                summary[f"{metric}_mean"] = mean
                summary[f"{metric}_sd"] = sd
            summary_rows.append(summary)

    write_xlsx(dest / "training_metrics.xlsx", [{k: v for k, v in row.items() if k != "method_key"} for row in metrics_rows])
    write_xlsx(dest / "training_summary.xlsx", summary_rows)
    write_xlsx(dest / "convergence.xlsx", [{k: v for k, v in row.items() if k != "method_key"} for row in convergence_rows])
    write_xlsx(dest / "round_to_target.xlsx", target_rows)
    for multiplier in scheduling_multipliers():
        _plot_convergence(convergence_rows, dataset, multiplier, methods, figures / f"M{multiplier}_macro_f1.pdf")


def export_all(source: Path, output: Path, methods: tuple[str, ...] | list[str] | None = None) -> None:
    selected = tuple(SCHEDULING_METHODS if methods is None else methods)
    unknown = sorted(set(selected) - set(SCHEDULING_METHODS))
    if unknown or not selected:
        raise ValueError(f"invalid scheduling method selection: {unknown}")
    for dataset in DATASETS:
        export_dataset(Path(source), Path(output), dataset, selected)
