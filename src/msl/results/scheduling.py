"""Formal scheduling tables and figures from frozen completed runs."""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

from msl.quality_targets import TARGET_LEVELS, dataset_thresholds, load_quality_targets
from msl.protocol import (
    CENTRALIZED_CONDITIONS,
    DATASETS,
    ROUNDS,
    SCHEDULING_METHODS,
    SEEDS,
    TRAIN_CONDITIONS,
    scheduling_multipliers,
)
from msl.results.excel import write_xlsx
from msl.results.style import D2D_STYLE, PCA_COLORS, PCA_MARKERS, SCHEDULING_STYLE, finish_line_figure, pyplot

def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _runs(source: Path, dataset: str, multiplier: int, method: str) -> list[tuple[int, dict, list[dict]]]:
    unit = DATASETS[dataset]["unit"]
    rows = []
    for seed in SEEDS:
        if method in CENTRALIZED_CONDITIONS:
            root = source / dataset / unit / method / f"seed_{seed}"
        else:
            root = source / dataset / unit / "training" / f"M{multiplier}" / f"seed_{seed}" / method
        final, curve = root / "metrics_final.json", root / "convergence.json"
        if final.is_file() and curve.is_file():
            rows.append((int(seed), json.loads(final.read_text()), json.loads(curve.read_text())))
    return rows


def _mean_std(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else None


def _first_hit(curve: list[dict], threshold: float) -> int | None:
    return next((int(row["round"]) for row in curve if float(row["macro_f1"]) >= threshold), None)


def _pca_rows(source: Path, dataset: str) -> tuple[list[dict], list[dict]]:
    unit = DATASETS[dataset]["unit"]
    root = source / dataset / unit
    fp = _read_csv(root / "fingerprints" / "standardized.csv")
    ids = [row["client_id"] for row in fp]
    feature_columns = [key for key in fp[0] if key != "client_id"]
    matrix = np.asarray([[float(row[key]) for key in feature_columns] for row in fp], dtype=np.float32)
    coords = PCA(n_components=2, random_state=42).fit_transform(matrix)
    truth_rows = _read_csv(root / "partition" / "true-modality.csv")
    truth = {row["client_id"]: row for row in truth_rows}
    assignments = {row["client_id"]: int(row["pred_cluster"]) for row in _read_csv(root / "discovery" / "isodata" / "assignments.csv")}
    before, after = [], []
    for index, client_id in enumerate(ids):
        common = {
            "dataset": dataset,
            "client_id": client_id,
            "pc1": float(coords[index, 0]),
            "pc2": float(coords[index, 1]),
            "true_modality_id": int(truth[client_id]["true_modality_id"]),
            "true_modality_name": truth[client_id]["true_modality_name"],
        }
        before.append(common)
        after.append({**common, "pred_cluster": assignments[client_id]})
    return before, after


def _plot_pca(rows: list[dict], label_key: str, label_name_key: str | None, title: str, path: Path, limits) -> None:
    plt = pyplot()
    fig, ax = plt.subplots(figsize=(5.2, 3.35))
    labels = sorted({row[label_key] for row in rows})
    for index, label in enumerate(labels):
        subset = [row for row in rows if row[label_key] == label]
        name = str(label) if label_name_key is None else str(subset[0][label_name_key])
        ax.scatter(
            [row["pc1"] for row in subset],
            [row["pc2"] for row in subset],
            s=32,
            marker=PCA_MARKERS[index % len(PCA_MARKERS)],
            color=PCA_COLORS[index % len(PCA_COLORS)],
            edgecolors="black",
            linewidths=0.35,
            label=name if label_name_key else f"Cluster {label}",
        )
    ax.set_xlim(*limits[0])
    ax.set_ylim(*limits[1])
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.grid(True, linewidth=0.4, alpha=0.3)
    ax.set_axisbelow(True)
    ax.set_title(title)
    ax.legend(
        loc="best",
        frameon=True,
        facecolor="white",
        edgecolor="#BDBDBD",
        framealpha=0.90,
    )
    fig.subplots_adjust(left=0.12, right=0.97, bottom=0.15, top=0.88)
    fig.savefig(path, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def _export_multiplier(source: Path, dataset: str, multiplier: int, dest: Path) -> None:
    figures = dest / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    performance, coverage, convergence, targets = [], [], [], []
    reference_method = f"kmeans_{DATASETS[dataset]['q']}"
    thresholds = dataset_thresholds(load_quality_targets(source), dataset)
    for method in SCHEDULING_METHODS:
        runs = _runs(source, dataset, multiplier, method)
        if {seed for seed, _, _ in runs} != set(SEEDS):
            raise ValueError(f"incomplete scheduling runs for {dataset} M={multiplier} {method}")
        for seed, final, curve in runs:
            performance.append(
                {
                    "dataset": dataset,
                    "multiplier": multiplier,
                    "q_hat": final.get("q_hat"),
                    "scheduled_clients": final.get("budget"),
                    "method": SCHEDULING_STYLE[method][0],
                    "seed": seed,
                    "budget_applicable": method not in CENTRALIZED_CONDITIONS,
                    "evaluation_panels": final.get("evaluation_panels"),
                    "evaluation_client_coverage": final.get("evaluation_client_coverage"),
                    "accuracy": final["accuracy"],
                    "macro_f1": final["macro_f1"],
                    "weighted_f1": final["weighted_f1"],
                }
            )
            coverage.append(
                {
                    "dataset": dataset,
                    "multiplier": multiplier,
                    "q_hat": final.get("q_hat"),
                    "scheduled_clients": final.get("budget"),
                    "method": SCHEDULING_STYLE[method][0],
                    "seed": seed,
                    "budget_applicable": method not in CENTRALIZED_CONDITIONS,
                    "full_modality_coverage": final.get("full_modality_coverage_rate"),
                }
            )
            for point in curve:
                convergence.append(
                    {
                        "dataset": dataset,
                        "multiplier": multiplier,
                        "q_hat": final.get("q_hat"),
                        "scheduled_clients": final.get("budget"),
                        "method": SCHEDULING_STYLE[method][0],
                        "seed": seed,
                        "round": int(point["round"]),
                        "macro_f1": float(point["macro_f1"]),
                    }
                )
            for level in TARGET_LEVELS:
                threshold = thresholds[level]
                hit = _first_hit(curve, threshold)
                targets.append(
                    {
                        "dataset": dataset,
                        "multiplier": multiplier,
                        "q_hat": final.get("q_hat"),
                        "scheduled_clients": final.get("budget"),
                        "method": SCHEDULING_STYLE[method][0],
                        "seed": seed,
                        "target": level,
                        "reference": "dataset-level Centralized-Weak final-five mean across seeds",
                        "threshold": threshold,
                        "round_to_target": hit,
                    }
                )
    performance_summary, coverage_summary, convergence_summary, target_summary = [], [], [], []
    for method in SCHEDULING_METHODS:
        label = SCHEDULING_STYLE[method][0]
        method_performance = [row for row in performance if row["method"] == label]
        method_coverage = [row for row in coverage if row["method"] == label]
        summary = {
            "dataset": dataset,
            "multiplier": multiplier,
            "method": label,
            "n_seeds": len(method_performance),
            "q_hat": method_performance[0]["q_hat"],
            "scheduled_clients": method_performance[0]["scheduled_clients"],
            "evaluation_panels": method_performance[0]["evaluation_panels"],
            "evaluation_client_coverage": method_performance[0]["evaluation_client_coverage"],
        }
        for metric in ("accuracy", "macro_f1", "weighted_f1"):
            mean, sample_sd = _mean_std([float(row[metric]) for row in method_performance])
            summary[f"{metric}_mean"] = mean
            summary[f"{metric}_sd"] = sample_sd
        performance_summary.append(summary)
        coverage_values = [
            float(row["full_modality_coverage"])
            for row in method_coverage
            if row["full_modality_coverage"] is not None
        ]
        coverage_mean, coverage_sd = _mean_std(coverage_values)
        coverage_summary.append(
            {
                "dataset": dataset,
                "multiplier": multiplier,
                "method": label,
                "n_seeds": len(method_coverage),
                "q_hat": method_coverage[0]["q_hat"],
                "scheduled_clients": method_coverage[0]["scheduled_clients"],
                "budget_applicable": method not in CENTRALIZED_CONDITIONS,
                "full_modality_coverage_mean": coverage_mean,
                "full_modality_coverage_sd": coverage_sd,
            }
        )
        method_convergence = [row for row in convergence if row["method"] == label]
        for round_index in sorted({int(row["round"]) for row in method_convergence}):
            values = [
                float(row["macro_f1"])
                for row in method_convergence
                if int(row["round"]) == round_index
            ]
            mean, sample_sd = _mean_std(values)
            convergence_summary.append(
                {
                    "dataset": dataset,
                    "multiplier": multiplier,
                    "method": label,
                    "round": round_index,
                    "n_seeds": len(values),
                    "macro_f1_mean": mean,
                    "macro_f1_sd": sample_sd,
                }
            )
        method_targets = [row for row in targets if row["method"] == label]
        for target in TARGET_LEVELS:
            target_rows = [row for row in method_targets if float(row["target"]) == float(target)]
            hits = [int(row["round_to_target"]) for row in target_rows if row["round_to_target"] is not None]
            thresholds = [float(row["threshold"]) for row in target_rows]
            threshold_mean, threshold_sd = _mean_std(thresholds)
            round_mean, round_sd = _mean_std(hits)
            target_summary.append(
                {
                    "dataset": dataset,
                    "multiplier": multiplier,
                    "method": label,
                    "target": target,
                    "reference": "dataset-level Centralized-Weak final-five mean across seeds",
                    "hits": len(hits),
                    "seeds": len(target_rows),
                    "threshold_mean": threshold_mean,
                    "threshold_sd": threshold_sd,
                    "round_to_target_mean": round_mean,
                    "round_to_target_sd": round_sd,
                }
            )

    write_xlsx(dest / "final_metrics.xlsx", performance)
    write_xlsx(dest / "final_metrics_summary.xlsx", performance_summary)
    write_xlsx(dest / "scheduling_coverage.xlsx", coverage)
    write_xlsx(dest / "scheduling_coverage_summary.xlsx", coverage_summary)
    write_xlsx(dest / "round_to_target.xlsx", targets)
    write_xlsx(dest / "round_to_target_summary.xlsx", target_summary)
    write_xlsx(dest / "convergence_round.xlsx", convergence)
    write_xlsx(dest / "convergence_round_summary.xlsx", convergence_summary)

    plt = pyplot()
    fig, ax = plt.subplots(figsize=(7.16, 4.1))
    handles, labels = [], []
    for method in SCHEDULING_METHODS:
        label, color, linestyle, marker = SCHEDULING_STYLE[method]
        if method == reference_method:
            # Match the D2D overlap convention: the principal KMeans-Q
            # comparator is a wide light-gray underlay.
            _, color, linestyle, _ = D2D_STYLE["ours_no_d2d"]
            linewidth, markersize, zorder, alpha = 4.2, 5.0, 1, 0.72
        elif method == "isodata":
            # Ours remains the narrow, salient blue top line so the gray
            # comparator stays visible at both edges under exact overlap.
            _, color, linestyle, marker = D2D_STYLE["ours_d2d"]
            linewidth, markersize, zorder, alpha = 1.8, 3.5, 6, 1.0
        else:
            linewidth, markersize, zorder, alpha = 1.35, 3.8, 3, 1.0
        subset = [row for row in convergence if row["method"] == label]
        rounds = sorted({row["round"] for row in subset})
        means = [statistics.mean(row["macro_f1"] for row in subset if row["round"] == value) for value in rounds]
        line, = ax.plot(
            rounds,
            means,
            color=color,
            linestyle=linestyle,
            marker=marker,
            linewidth=linewidth,
            markersize=markersize,
            markeredgecolor="white" if method == "isodata" else color,
            markeredgewidth=0.45 if method == "isodata" else 0,
            zorder=zorder,
            alpha=alpha,
        )
        handles.append(line)
        labels.append(label)
    ax.set_xlim(0, ROUNDS)
    ax.set_xlabel("Training Round")
    ax.set_ylabel("Macro-F1")
    finish_line_figure(fig, ax, f"{dataset} (M={multiplier})", handles, labels, 4)
    fig.savefig(figures / "macro_f1_vs_round.pdf", facecolor="white", bbox_inches="tight")
    plt.close(fig)


def export_dataset(source: Path, output: Path, dataset: str) -> None:
    unit = DATASETS[dataset]["unit"]
    source_unit = source / dataset / unit
    dest = output / dataset
    figures = dest / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    discovery = []
    assignments = []
    for method in TRAIN_CONDITIONS:
        if method == "random":
            continue
        metric = json.loads((source_unit / "discovery" / method / "metrics.json").read_text())
        discovery.append(
            {
                "dataset": dataset,
                "method": SCHEDULING_STYLE[method][0],
                "q_hat": metric["q_hat"],
                "ari": metric["ari"],
                "nmi": metric["nmi"],
                "hungarian_accuracy": metric["hungarian_acc"],
            }
        )
        for row in _read_csv(source_unit / "discovery" / method / "assignments.csv"):
            assignments.append({"dataset": dataset, "method": SCHEDULING_STYLE[method][0], **row})
    write_xlsx(dest / "discovery_metrics.xlsx", discovery)
    write_xlsx(dest / "cluster_assignments.xlsx", assignments)

    for multiplier in scheduling_multipliers():
        _export_multiplier(source, dataset, multiplier, dest / f"M{multiplier}")

    before, after = _pca_rows(source, dataset)
    write_xlsx(dest / "pca_before.xlsx", before)
    write_xlsx(dest / "pca_after_isodata.xlsx", after)
    x_values = [row["pc1"] for row in before]
    y_values = [row["pc2"] for row in before]
    x_margin = max(1e-6, (max(x_values) - min(x_values)) * 0.08)
    y_margin = max(1e-6, (max(y_values) - min(y_values)) * 0.08)
    limits = ((min(x_values) - x_margin, max(x_values) + x_margin), (min(y_values) - y_margin, max(y_values) + y_margin))
    _plot_pca(before, "true_modality_id", "true_modality_name", f"{dataset}: before clustering", figures / "pca_before.pdf", limits)
    _plot_pca(after, "pred_cluster", None, f"{dataset}: Ours-ISODATA", figures / "pca_after_isodata.pdf", limits)

    sensitivity = []
    for multiplier in scheduling_multipliers():
        for method in SCHEDULING_METHODS:
            for seed, final, _ in _runs(source, dataset, multiplier, method):
                sensitivity.append(
                    {
                        "dataset": dataset,
                        "multiplier": multiplier,
                        "q_hat": final.get("q_hat"),
                        "scheduled_clients": final.get("budget"),
                        "method": SCHEDULING_STYLE[method][0],
                        "seed": seed,
                        "budget_applicable": method not in CENTRALIZED_CONDITIONS,
                        "macro_f1": final["macro_f1"],
                        "accuracy": final["accuracy"],
                    }
                )
    write_xlsx(dest / "multiplier_sensitivity.xlsx", sensitivity)
    sensitivity_summary = []
    for multiplier in scheduling_multipliers():
        for method in SCHEDULING_METHODS:
            label = SCHEDULING_STYLE[method][0]
            subset = [
                row
                for row in sensitivity
                if int(row["multiplier"]) == int(multiplier) and row["method"] == label
            ]
            row = {
                "dataset": dataset,
                "multiplier": multiplier,
                "method": label,
                "n_seeds": len(subset),
                "q_hat": subset[0]["q_hat"],
                "scheduled_clients": subset[0]["scheduled_clients"],
                "budget_applicable": method not in CENTRALIZED_CONDITIONS,
            }
            for metric in ("macro_f1", "accuracy"):
                mean, sample_sd = _mean_std([float(item[metric]) for item in subset])
                row[f"{metric}_mean"] = mean
                row[f"{metric}_sd"] = sample_sd
            sensitivity_summary.append(row)
    write_xlsx(dest / "multiplier_sensitivity_summary.xlsx", sensitivity_summary)


def export_all(source: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for dataset in DATASETS:
        export_dataset(source, output, dataset)
