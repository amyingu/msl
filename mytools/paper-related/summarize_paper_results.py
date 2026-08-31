#!/usr/bin/env python3
"""No-D2D paper result aggregation and plotting entry point.

The script only post-processes frozen artifacts. It never runs training,
discovery, partitioning, or evaluation, and it writes only under --output-root.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np


DATASETS = ("uci_har", "mhealth", "pamap2", "iemocap")
FUSIONS = ("mean", "attention", "deepsets", "set_transformer")
DISCOVERY_METHODS = ("isodata", "kmeans_2", "kmeans_3", "kmeans_4", "kmeans_5", "auto_kmeans", "gmm_bic")
FIXED_K_METHODS = {"kmeans_2", "kmeans_3", "kmeans_4", "kmeans_5"}
TARGET_RATIOS = (0.60, 0.75, 0.90)
MAIN_BASE_CONDITIONS = ("random", "oracle")
FINAL_ROUND = 200
TRAINING_SEED = 101
EVAL_EVERY = 5

FORMAL = {
    "uci_har": {
        "display": "UCI-HAR",
        "units": tuple(f"repeat_{index:02d}" for index in range(1, 6)),
        "num_classes": 6,
        "num_physical_modalities": 2,
        "clients_per_modality": 10,
        "total_clients_per_unit": 20,
        "split_protocol": "official_subject_split",
        "clients_per_round": 4,
        "batch_size": 64,
        "client_lr": 2e-4,
        "server_lr": 2e-4,
        "class_weighting": "none",
        "dropout": 0.2,
    },
    "mhealth": {
        "display": "MHEALTH",
        "units": tuple(f"fold_{index:02d}" for index in range(1, 6)),
        "num_classes": 12,
        "num_physical_modalities": 4,
        "clients_per_modality": 10,
        "total_clients_per_unit": 40,
        "split_protocol": "subject_5fold",
        "clients_per_round": 8,
        "batch_size": 64,
        "client_lr": 2e-4,
        "server_lr": 2e-4,
        "class_weighting": "inverse_sqrt",
        "dropout": 0.15,
    },
    "pamap2": {
        "display": "PAMAP2",
        "units": tuple(f"fold_{index:02d}" for index in range(1, 9)),
        "num_classes": 12,
        "num_physical_modalities": 3,
        "clients_per_modality": 10,
        "total_clients_per_unit": 30,
        "split_protocol": "subject_8fold_loso",
        "clients_per_round": 6,
        "batch_size": 64,
        "client_lr": 1e-4,
        "server_lr": 1e-4,
        "class_weighting": "inverse_sqrt",
        "dropout": 0.2,
    },
    "iemocap": {
        "display": "IEMOCAP",
        "units": tuple(f"fold_{index:02d}" for index in range(1, 6)),
        "num_classes": 4,
        "num_physical_modalities": 3,
        "clients_per_modality": 10,
        "total_clients_per_unit": 30,
        "split_protocol": "session_5fold_loso",
        "clients_per_round": 6,
        "batch_size": 32,
        "client_lr": 1e-4,
        "server_lr": 1e-4,
        "class_weighting": "inverse_sqrt",
        "dropout": 0.3,
    },
}

METHOD_STYLE = {
    "random": {"label": "RandomSL", "color": "#4D4D4D", "linestyle": "--", "marker": "o"},
    "ours": {"label": "Ours", "color": "#0072B2", "linestyle": "-", "marker": "s"},
    "oracle": {"label": "Oracle-SL", "color": "#D55E00", "linestyle": ":", "marker": "^"},
}


class AuditError(RuntimeError):
    pass


@dataclass(frozen=True)
class Selection:
    datasets: tuple[str, ...]
    fusions: tuple[str, ...]
    discovery_methods: tuple[str, ...]
    main_discovery_method: str
    clients_per_modality: int
    clients_per_round: int | None
    fig2_units: dict[str, str]
    fig3_y_axis: str
    fig3_y_padding: float


@dataclass
class Context:
    repo_root: Path
    results_root: Path
    partition_root: Path
    discovery_root: Path
    training_root: Path
    output_root: Path
    selection: Selection
    command: str


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fieldnames})


def write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def safe_float(value: Any) -> float:
    if value is None or value == "":
        return math.nan
    out = float(value)
    if math.isnan(out) or math.isinf(out):
        raise AuditError(f"invalid numeric value: {value!r}")
    return out


def maybe_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    return safe_float(value)


def mean(values: list[float]) -> float | None:
    return None if not values else float(statistics.mean(values))


def pstdev(values: list[float]) -> float | None:
    return None if not values else float(statistics.pstdev(values))


def display_method(condition: str, main_discovery_method: str) -> str:
    if condition == "random":
        return "RandomSL"
    if condition == "oracle":
        return "Oracle-SL"
    prefix = "ours_"
    if condition.startswith(prefix):
        method = condition.removeprefix(prefix)
        return f"Ours-{method_label(method)}"
    raise AuditError(f"unknown condition: {condition}")


def method_label(method: str) -> str:
    labels = {
        "isodata": "ISODATA",
        "auto_kmeans": "Auto-KMeans",
        "gmm_bic": "GMM+BIC",
        "kmeans_2": "KMeans-2",
        "kmeans_3": "KMeans-3",
        "kmeans_4": "KMeans-4",
        "kmeans_5": "KMeans-5",
    }
    return labels.get(method, method)


def main_conditions(selection: Selection) -> tuple[str, str, str]:
    return ("random", f"ours_{selection.main_discovery_method}", "oracle")


def all_conditions(selection: Selection) -> tuple[str, ...]:
    return ("random", "oracle", *(f"ours_{method}" for method in selection.discovery_methods))


def repo_relative(path: Path, repo_root: Path, results_root: Path) -> str:
    try:
        return str(path.resolve().relative_to(repo_root.resolve()))
    except ValueError:
        try:
            return "{results_root}/" + str(path.resolve().relative_to(results_root.resolve()))
        except ValueError:
            return str(path)


def assert_under(path: Path, root: Path) -> None:
    resolved = path.resolve()
    resolved_root = root.resolve()
    if resolved != resolved_root and resolved_root not in resolved.parents:
        raise AuditError(f"output path escapes output root: {path}")


def prepare_output_root(ctx: Context, outputs: list[Path], overwrite: bool) -> None:
    for protected in (ctx.partition_root, ctx.discovery_root, ctx.training_root):
        out = ctx.output_root.resolve()
        prot = protected.resolve()
        if out == prot or prot in out.parents:
            raise AuditError(f"--output-root must not be inside formal artifact root: {protected}")
    for path in outputs:
        assert_under(path, ctx.output_root)
    existing = [path for path in outputs if path.exists()]
    if existing and not overwrite:
        sample = "\n".join(str(path) for path in existing[:8])
        raise AuditError(f"output files already exist; pass --overwrite to replace them under --output-root only:\n{sample}")
    for subdir in ("tables", "figures", "audit"):
        target = ctx.output_root / subdir
        assert_under(target, ctx.output_root)
        target.mkdir(parents=True, exist_ok=True)


def output_paths(ctx: Context, include_tables: bool, include_figures: bool, include_audit: bool) -> list[Path]:
    paths: list[Path] = []
    if include_tables:
        paths.extend(
            ctx.output_root / "tables" / name
            for name in (
                "table1_dataset_configuration.csv",
                "table2_discovery_summary.csv",
                "table2_discovery_per_unit.csv",
                "table3_final_performance.csv",
                "table3_final_performance_per_unit.csv",
                "table4_convergence_summary.csv",
                "table4_convergence_per_unit.csv",
                "table4_scheduling_mechanism.csv",
            )
        )
    if include_figures:
        paths.append(ctx.output_root / "figures" / "fig2_fingerprint_clusters_data.csv")
        paths.append(ctx.output_root / "figures" / "fig2_fingerprint_clusters.pdf")
        for fusion in ctx.selection.fusions:
            paths.append(ctx.output_root / "figures" / f"fig3_convergence_{fusion}.csv")
            paths.append(ctx.output_root / "figures" / f"fig3_convergence_{fusion}.pdf")
    if include_audit:
        paths.append(ctx.output_root / "audit" / "paper_result_source_manifest.csv")
        paths.append(ctx.output_root / "audit" / "generation_report.md")
    return paths


def partition_dir(ctx: Context, dataset: str, unit: str) -> Path:
    return ctx.partition_root / dataset / f"clients_per_modality_{ctx.selection.clients_per_modality}" / unit


def discovery_dir(ctx: Context, dataset: str, unit: str) -> Path:
    return ctx.discovery_root / dataset / f"clients_per_modality_{ctx.selection.clients_per_modality}" / unit


def training_run_dir(ctx: Context, dataset: str, unit: str, condition: str, fusion: str) -> Path:
    return ctx.training_root / dataset / f"clients_per_modality_{ctx.selection.clients_per_modality}" / unit / condition / fusion / "seed_101"


def aggregate_dir(ctx: Context, dataset: str, fusion: str) -> Path:
    b = expected_b(ctx, dataset)
    return ctx.training_root / dataset / f"clients_per_modality_{ctx.selection.clients_per_modality}" / "_aggregate" / f"scheduler_comparison_{fusion}_B{b}"


def expected_b(ctx: Context, dataset: str) -> int:
    if ctx.selection.clients_per_round is not None:
        return int(ctx.selection.clients_per_round)
    return int(FORMAL[dataset]["clients_per_round"])


def validate_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise AuditError(f"missing JSON: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise AuditError(f"malformed JSON: {path}: {exc}") from exc


def validate_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise AuditError(f"missing CSV: {path}")
    try:
        rows = read_csv(path)
    except Exception as exc:
        raise AuditError(f"malformed CSV: {path}: {exc}") from exc
    if not rows:
        raise AuditError(f"empty CSV: {path}")
    for row in rows:
        for value in row.values():
            if value in (None, ""):
                continue
            try:
                parsed = float(value)
            except ValueError:
                continue
            if math.isnan(parsed) or math.isinf(parsed):
                raise AuditError(f"NaN/Inf in {path}: {row}")
    return rows


def validate_partition(ctx: Context) -> dict[tuple[str, str], dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for dataset in ctx.selection.datasets:
        formal = FORMAL[dataset]
        if ctx.selection.clients_per_modality != int(formal["clients_per_modality"]):
            raise AuditError(f"{dataset}: clients_per_modality mismatch with frozen protocol")
        for unit in formal["units"]:
            path = partition_dir(ctx, dataset, unit) / "dataset_partition.json"
            meta = validate_json(path)
            checks = {
                "num_classes": formal["num_classes"],
                "clients_per_modality": formal["clients_per_modality"],
                "num_clients": formal["total_clients_per_unit"],
                "split_protocol": formal["split_protocol"],
            }
            for key, expected in checks.items():
                if meta.get(key) != expected:
                    raise AuditError(f"{path}: expected {key}={expected!r}, got {meta.get(key)!r}")
            if len(meta.get("modalities", [])) != int(formal["num_physical_modalities"]):
                raise AuditError(f"{path}: modality count mismatch")
            out[(dataset, unit)] = meta
    return out


def validate_discovery(ctx: Context) -> None:
    required = {"q_hat", "true_q", "q_correct", "ari", "nmi", "hungarian_acc", "exact_partition"}
    for dataset in ctx.selection.datasets:
        for unit in FORMAL[dataset]["units"]:
            fp_root = discovery_dir(ctx, dataset, unit) / "fingerprints"
            for name in ("raw.csv", "standardized.csv", "fingerprints.json", "standardization.json", "pca_coordinates.npy"):
                path = fp_root / name
                if not path.exists():
                    raise AuditError(f"missing fingerprint artifact: {path}")
            validate_csv(fp_root / "raw.csv")
            std_rows = validate_csv(fp_root / "standardized.csv")
            coords = np.load(fp_root / "pca_coordinates.npy")
            if coords.shape != (len(std_rows), 2):
                raise AuditError(f"{fp_root / 'pca_coordinates.npy'} shape mismatch: {coords.shape} vs {len(std_rows)} rows")
            for method in ctx.selection.discovery_methods:
                method_root = discovery_dir(ctx, dataset, unit) / "methods" / method
                assignments = validate_csv(method_root / "assignments.csv")
                if set(assignments[0]) != {"client_id", "pred_cluster"}:
                    raise AuditError(f"unexpected assignments schema: {method_root / 'assignments.csv'}")
                if len(assignments) != int(FORMAL[dataset]["total_clients_per_unit"]):
                    raise AuditError(f"assignment row count mismatch: {method_root / 'assignments.csv'}")
                payload = validate_json(method_root / "discovery.json")
                missing = sorted(required - set(payload))
                if missing:
                    raise AuditError(f"{method_root / 'discovery.json'} missing fields: {missing}")
                for key in ("ari", "nmi", "hungarian_acc"):
                    safe_float(payload[key])
                for name in ("after_clustering.pdf", "after_clustering.png"):
                    if not (method_root / name).exists():
                        raise AuditError(f"missing discovery plot: {method_root / name}")


def validate_training(ctx: Context) -> dict[str, Any]:
    report: dict[str, Any] = {}
    required = ("config.json", "training_log.csv", "posthoc_coverage.csv", "convergence.csv", "metrics_final.json", "run_summary.json", "checkpoint_final.pt")
    for dataset in ctx.selection.datasets:
        expected = 0
        completed = 0
        for unit in FORMAL[dataset]["units"]:
            for condition in all_conditions(ctx.selection):
                for fusion in ctx.selection.fusions:
                    expected += 1
                    root = training_run_dir(ctx, dataset, unit, condition, fusion)
                    for name in required:
                        if not (root / name).exists():
                            raise AuditError(f"missing Stage3 artifact: {root / name}")
                    cfg = validate_json(root / "config.json")
                    final = validate_json(root / "metrics_final.json")
                    summary = validate_json(root / "run_summary.json")
                    train_rows = validate_csv(root / "training_log.csv")
                    coverage_rows = validate_csv(root / "posthoc_coverage.csv")
                    curve_rows = validate_csv(root / "convergence.csv")
                    if len(train_rows) != FINAL_ROUND or len(coverage_rows) != FINAL_ROUND:
                        raise AuditError(f"{root}: expected 200 training/posthoc rows")
                    rounds = [int(row["round"]) for row in curve_rows]
                    if rounds != list(range(EVAL_EVERY, FINAL_ROUND + 1, EVAL_EVERY)):
                        raise AuditError(f"{root / 'convergence.csv'}: unexpected diagnostic rounds")
                    checks = {
                        "dataset": dataset,
                        "unit": unit,
                        "fusion": fusion,
                        "clients_per_modality": ctx.selection.clients_per_modality,
                        "clients_per_round": expected_b(ctx, dataset),
                        "seed": TRAINING_SEED,
                        "eval_every": EVAL_EVERY,
                        "global_rounds": FINAL_ROUND,
                        "batch_size": FORMAL[dataset]["batch_size"],
                    }
                    for key, expected_value in checks.items():
                        if cfg.get(key) != expected_value:
                            raise AuditError(f"{root / 'config.json'}: expected {key}={expected_value!r}, got {cfg.get(key)!r}")
                    expected_scheduler = "ours" if condition.startswith("ours_") else condition
                    expected_method = condition.removeprefix("ours_") if condition.startswith("ours_") else None
                    if cfg.get("scheduler") != expected_scheduler or cfg.get("discovery_method") != expected_method:
                        raise AuditError(f"{root / 'config.json'}: condition mismatch")
                    if final.get("training_completed") is not True or int(final.get("round", -1)) != FINAL_ROUND:
                        raise AuditError(f"{root / 'metrics_final.json'}: not completed round-200 formal result")
                    if int(final.get("seed", -1)) != TRAINING_SEED:
                        raise AuditError(f"{root / 'metrics_final.json'}: seed mismatch")
                    for metric in ("accuracy", "macro_f1", "weighted_f1"):
                        safe_float(final[metric])
                    scheduled = len(train_rows)
                    successes = sum(int(row["optimization_performed"]) for row in train_rows)
                    skipped = scheduled - successes
                    if int(summary["successful_training_steps"]) != successes or int(summary["skipped_training_steps"]) != skipped:
                        raise AuditError(f"{root}: run_summary success/skipped does not match training_log")
                    completed += 1
        report[dataset] = {"expected_runs": expected, "completed_runs": completed}
    return report


def validate_aggregates(ctx: Context) -> None:
    for dataset in ctx.selection.datasets:
        for fusion in ctx.selection.fusions:
            agg = aggregate_dir(ctx, dataset, fusion)
            for name in ("final_metrics_summary.csv", "convergence_summary.csv", "target_per_unit.csv", "target_summary.csv", "coverage_summary.csv", "aggregate_manifest.json"):
                path = agg / name
                if not path.exists():
                    raise AuditError(f"missing aggregate artifact: {path}")
                if path.suffix == ".csv":
                    validate_csv(path)
                else:
                    manifest = validate_json(path)
                    if manifest.get("missing_units"):
                        raise AuditError(f"{path}: missing_units is not empty")


def validate(ctx: Context) -> dict[str, Any]:
    partition = validate_partition(ctx)
    validate_discovery(ctx)
    matrix = validate_training(ctx)
    validate_aggregates(ctx)
    return {"partition": partition, "matrix": matrix}


def build_table1(ctx: Context, partition: dict[tuple[str, str], dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for dataset in ctx.selection.datasets:
        formal = FORMAL[dataset]
        units = formal["units"]
        configs = [
            validate_json(training_run_dir(ctx, dataset, unit, "random", ctx.selection.fusions[0]) / "config.json")
            for unit in units
        ]
        meta0 = partition[(dataset, units[0])]
        rows.append(
            {
                "dataset": dataset,
                "num_classes": meta0["num_classes"],
                "num_physical_modalities": len(meta0["modalities"]),
                "clients_per_modality": meta0["clients_per_modality"],
                "total_clients_per_unit": meta0["num_clients"],
                "num_formal_units": len(units),
                "split_protocol": meta0["split_protocol"],
                "global_rounds": configs[0]["global_rounds"],
                "clients_per_round": configs[0]["clients_per_round"],
                "batch_size": configs[0]["batch_size"],
                "client_lr": configs[0]["client_lr"],
                "server_lr": configs[0]["server_lr"],
                "class_weighting": configs[0]["class_weighting"],
                "dropout": configs[0]["dropout"],
                "training_seed": configs[0]["seed"],
                "eval_every": configs[0]["eval_every"],
            }
        )
    return rows


def build_table2_per_unit(ctx: Context) -> list[dict[str, Any]]:
    rows = []
    for dataset in ctx.selection.datasets:
        for unit in FORMAL[dataset]["units"]:
            for method in ctx.selection.discovery_methods:
                payload = validate_json(discovery_dir(ctx, dataset, unit) / "methods" / method / "discovery.json")
                true_q = int(payload["true_q"])
                q_hat = int(payload["q_hat"])
                rows.append(
                    {
                        "dataset": dataset,
                        "unit": unit,
                        "method": method,
                        "prior_q_required": method in FIXED_K_METHODS,
                        "true_q": true_q,
                        "q_hat": q_hat,
                        "q_correct": bool(payload["q_correct"]),
                        "abs_q_error": abs(q_hat - true_q),
                        "ari": payload["ari"],
                        "nmi": payload["nmi"],
                        "h_acc": payload["hungarian_acc"],
                        "exact_partition": bool(payload["exact_partition"]),
                    }
                )
    return rows


def build_table2_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for dataset in DATASETS:
        dataset_rows = [row for row in rows if row["dataset"] == dataset]
        if not dataset_rows:
            continue
        for method in DISCOVERY_METHODS:
            group = [row for row in dataset_rows if row["method"] == method]
            if not group:
                continue
            q_hat = [int(row["q_hat"]) for row in group]
            abs_err = [float(row["abs_q_error"]) for row in group]
            ari = [safe_float(row["ari"]) for row in group]
            nmi = [safe_float(row["nmi"]) for row in group]
            hacc = [safe_float(row["h_acc"]) for row in group]
            out.append(
                {
                    "dataset": dataset,
                    "method": method,
                    "prior_q_required": method in FIXED_K_METHODS,
                    "true_q": group[0]["true_q"],
                    "q_hat_mean": mean([float(v) for v in q_hat]),
                    "q_hat_std": pstdev([float(v) for v in q_hat]),
                    "q_hat_values": ";".join(str(v) for v in q_hat),
                    "q_correct_rate": mean([1.0 if row["q_correct"] else 0.0 for row in group]),
                    "abs_q_error_mean": mean(abs_err),
                    "abs_q_error_std": pstdev(abs_err),
                    "ari_mean": mean(ari),
                    "ari_std": pstdev(ari),
                    "nmi_mean": mean(nmi),
                    "nmi_std": pstdev(nmi),
                    "h_acc_mean": mean(hacc),
                    "h_acc_std": pstdev(hacc),
                    "exact_partition_rate": mean([1.0 if row["exact_partition"] else 0.0 for row in group]),
                    "n_units": len(group),
                }
            )
    return out


def build_table3_per_unit(ctx: Context) -> list[dict[str, Any]]:
    rows = []
    for dataset in ctx.selection.datasets:
        for unit in FORMAL[dataset]["units"]:
            for condition in all_conditions(ctx.selection):
                discovery_method = condition.removeprefix("ours_") if condition.startswith("ours_") else None
                for fusion in ctx.selection.fusions:
                    root = training_run_dir(ctx, dataset, unit, condition, fusion)
                    final = validate_json(root / "metrics_final.json")
                    cfg = validate_json(root / "config.json")
                    rows.append(
                        {
                            "dataset": dataset,
                            "unit": unit,
                            "fusion": fusion,
                            "condition": condition,
                            "discovery_method": discovery_method,
                            "accuracy": final["accuracy"],
                            "macro_f1": final["macro_f1"],
                            "weighted_f1": final["weighted_f1"],
                            "seed": cfg["seed"],
                            "training_completed": final["training_completed"],
                            "final_round": final["round"],
                        }
                    )
    return rows


def build_table3_summary(ctx: Context, per_unit: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for dataset in ctx.selection.datasets:
        for fusion in ctx.selection.fusions:
            for condition in main_conditions(ctx.selection):
                group = [row for row in per_unit if row["dataset"] == dataset and row["fusion"] == fusion and row["condition"] == condition]
                if not group:
                    continue
                out = {
                    "dataset": dataset,
                    "fusion": fusion,
                    "condition": condition,
                    "display_method": display_method(condition, ctx.selection.main_discovery_method),
                    "discovery_method": condition.removeprefix("ours_") if condition.startswith("ours_") else None,
                    "n_units": len(group),
                }
                for metric in ("accuracy", "macro_f1", "weighted_f1"):
                    values = [safe_float(row[metric]) for row in group]
                    out[f"{metric}_mean"] = mean(values)
                    out[f"{metric}_std"] = pstdev(values)
                rows.append(out)
    return rows


def build_curves(ctx: Context) -> dict[tuple[str, str, str], list[dict[str, Any]]]:
    curves: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for dataset in ctx.selection.datasets:
        for fusion in ctx.selection.fusions:
            for condition in main_conditions(ctx.selection):
                unit_curves = []
                for unit in FORMAL[dataset]["units"]:
                    unit_curves.append(read_csv(training_run_dir(ctx, dataset, unit, condition, fusion) / "convergence.csv"))
                rows = []
                for round_index in range(EVAL_EVERY, FINAL_ROUND + 1, EVAL_EVERY):
                    at_round = [next(row for row in curve if int(row["round"]) == round_index) for curve in unit_curves]
                    values = [safe_float(row["macro_f1"]) for row in at_round]
                    rows.append(
                        {
                            "dataset": dataset,
                            "fusion": fusion,
                            "condition": condition,
                            "display_method": display_method(condition, ctx.selection.main_discovery_method),
                            "round": round_index,
                            "macro_f1_mean": mean(values),
                            "macro_f1_std": pstdev(values),
                            "n_units": len(values),
                        }
                    )
                curves[(dataset, fusion, condition)] = rows
    return curves


def build_table4_per_unit(ctx: Context) -> list[dict[str, Any]]:
    rows = []
    for dataset in ctx.selection.datasets:
        for fusion in ctx.selection.fusions:
            for unit in FORMAL[dataset]["units"]:
                oracle_final = safe_float(validate_json(training_run_dir(ctx, dataset, unit, "oracle", fusion) / "metrics_final.json")["macro_f1"])
                random_curve = read_csv(training_run_dir(ctx, dataset, unit, "random", fusion) / "convergence.csv")
                random_hits = {}
                for ratio in TARGET_RATIOS:
                    target = ratio * oracle_final
                    hit = next((row for row in random_curve if safe_float(row["macro_f1"]) >= target), None)
                    random_hits[ratio] = None if hit is None else int(hit["round"])
                for condition in main_conditions(ctx.selection):
                    curve = read_csv(training_run_dir(ctx, dataset, unit, condition, fusion) / "convergence.csv")
                    for ratio in TARGET_RATIOS:
                        target = ratio * oracle_final
                        hit = next((row for row in curve if safe_float(row["macro_f1"]) >= target), None)
                        first_round = None if hit is None else int(hit["round"])
                        random_first = random_hits[ratio]
                        speedup = None
                        if random_first is not None and first_round is not None:
                            speedup = float(random_first) / float(first_round)
                        rows.append(
                            {
                                "dataset": dataset,
                                "unit": unit,
                                "fusion": fusion,
                                "condition": condition,
                                "display_method": display_method(condition, ctx.selection.main_discovery_method),
                                "target_ratio": ratio,
                                "oracle_final_macro_f1": oracle_final,
                                "target_value": target,
                                "target_reached": hit is not None,
                                "first_round": first_round,
                                "training_time_seconds": None if hit is None else safe_float(hit["cumulative_training_seconds"]),
                                "random_first_round": random_first,
                                "speedup_vs_random_round": speedup,
                            }
                        )
    return rows


def build_table4_summary(per_unit: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    keys = sorted({(row["dataset"], row["fusion"], row["condition"], row["target_ratio"]) for row in per_unit})
    for dataset, fusion, condition, ratio in keys:
        group = [row for row in per_unit if (row["dataset"], row["fusion"], row["condition"], row["target_ratio"]) == (dataset, fusion, condition, ratio)]
        reached = [row for row in group if row["target_reached"]]
        rounds = [safe_float(row["first_round"]) for row in reached]
        speedups = [safe_float(row["speedup_vs_random_round"]) for row in group if row["speedup_vs_random_round"] is not None]
        rows.append(
            {
                "dataset": dataset,
                "fusion": fusion,
                "condition": condition,
                "display_method": group[0]["display_method"],
                "target_ratio": ratio,
                "first_round_mean": mean(rounds),
                "first_round_std": pstdev(rounds),
                "target_reached_rate": len(reached) / max(1, len(group)),
                "n_units": len(group),
                "n_reached": len(reached),
                "speedup_vs_random_mean": mean(speedups),
                "speedup_vs_random_std": pstdev(speedups),
                "speedup_valid_pairs": len(speedups),
            }
        )
    return rows


def build_table4_scheduling(ctx: Context) -> list[dict[str, Any]]:
    rows = []
    for dataset in ctx.selection.datasets:
        for fusion in ctx.selection.fusions:
            for condition in main_conditions(ctx.selection):
                full, mean_cov, success = [], [], []
                for unit in FORMAL[dataset]["units"]:
                    root = training_run_dir(ctx, dataset, unit, condition, fusion)
                    summary = validate_json(root / "run_summary.json")
                    train = read_csv(root / "training_log.csv")
                    posthoc = read_csv(root / "posthoc_coverage.csv")
                    scheduled = len(train)
                    full.append(sum(int(row["full_true_modality_coverage"]) for row in posthoc) / scheduled)
                    mean_cov.append(sum(safe_float(row["true_modality_coverage"]) for row in posthoc) / scheduled)
                    success.append(sum(int(row["optimization_performed"]) for row in train) / scheduled)
                    if abs(full[-1] - safe_float(summary["full_true_modality_coverage_rate"])) > 1e-12:
                        raise AuditError(f"{root}: full coverage summary mismatch")
                    if abs(mean_cov[-1] - safe_float(summary["mean_true_modality_coverage"])) > 1e-12:
                        raise AuditError(f"{root}: mean modality coverage summary mismatch")
                rows.append(
                    {
                        "dataset": dataset,
                        "fusion": fusion,
                        "condition": condition,
                        "display_method": display_method(condition, ctx.selection.main_discovery_method),
                        "full_modality_coverage_rate_mean": mean(full),
                        "full_modality_coverage_rate_std": pstdev(full),
                        "mean_modality_coverage_ratio_mean": mean(mean_cov),
                        "mean_modality_coverage_ratio_std": pstdev(mean_cov),
                        "optimization_success_rate_mean": mean(success),
                        "optimization_success_rate_std": pstdev(success),
                        "n_units": len(full),
                    }
                )
    return rows


def client_truth(ctx: Context, dataset: str, unit: str) -> dict[str, tuple[int, str]]:
    meta_path = partition_dir(ctx, dataset, unit) / "client_meta.csv"
    if meta_path.exists():
        rows = read_csv(meta_path)
        required = {"client_id", "hidden_modality_id", "hidden_modality_name"}
        if rows and required.issubset(rows[0]):
            return {row["client_id"]: (int(row["hidden_modality_id"]), row["hidden_modality_name"]) for row in rows}
    import torch

    out = {}
    for path in sorted((partition_dir(ctx, dataset, unit) / "train_clients").glob("client_*.pt")):
        payload = torch.load(path, map_location="cpu")
        out[str(payload["client_id"])] = (int(payload["hidden_modality_id"]), str(payload["hidden_modality_name"]))
    return out


def build_fig2_data(ctx: Context) -> list[dict[str, Any]]:
    rows = []
    for dataset in ctx.selection.datasets:
        if dataset not in ctx.selection.fig2_units:
            continue
        unit = ctx.selection.fig2_units[dataset]
        fp_root = discovery_dir(ctx, dataset, unit) / "fingerprints"
        std_rows = read_csv(fp_root / "standardized.csv")
        coords = np.load(fp_root / "pca_coordinates.npy")
        assignments = {row["client_id"]: int(row["pred_cluster"]) for row in read_csv(discovery_dir(ctx, dataset, unit) / "methods" / ctx.selection.main_discovery_method / "assignments.csv")}
        truth = client_truth(ctx, dataset, unit)
        if coords.shape != (len(std_rows), 2):
            raise AuditError(f"Fig.2 coordinate count mismatch for {dataset}/{unit}")
        for index, fp_row in enumerate(std_rows):
            client_id = fp_row["client_id"]
            if client_id not in assignments or client_id not in truth:
                raise AuditError(f"Fig.2 missing client join: {dataset}/{unit}/{client_id}")
            hidden_id, hidden_name = truth[client_id]
            rows.append(
                {
                    "dataset": dataset,
                    "unit": unit,
                    "client_id": client_id,
                    "pca_1": float(coords[index, 0]),
                    "pca_2": float(coords[index, 1]),
                    "hidden_modality_id": hidden_id,
                    "hidden_modality_name": hidden_name,
                    "pred_cluster": assignments[client_id],
                }
            )
    return rows


def import_matplotlib():
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["ps.fonttype"] = 42
    import matplotlib.pyplot as plt

    return matplotlib, plt


def plot_fig2(ctx: Context, rows: list[dict[str, Any]], path: Path) -> None:
    _, plt = import_matplotlib()
    datasets = [dataset for dataset in ("mhealth", "iemocap", *ctx.selection.datasets) if dataset in {row["dataset"] for row in rows}]
    seen = set()
    datasets = [dataset for dataset in datasets if not (dataset in seen or seen.add(dataset))]
    fig, axes = plt.subplots(len(datasets), 2, figsize=(7.16, 3.2 * max(1, len(datasets))), squeeze=False)
    colors = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#999999", "#000000")
    markers = ("o", "s", "^", "D", "P", "X", "v", "*")
    labels = "abcdefghijklmnopqrstuvwxyz"
    panel = 0
    for row_index, dataset in enumerate(datasets):
        data = [row for row in rows if row["dataset"] == dataset]
        for col, key in enumerate(("hidden_modality_name", "pred_cluster")):
            ax = axes[row_index][col]
            values = sorted({row[key] for row in data}, key=str)
            for idx, value in enumerate(values):
                group = [row for row in data if row[key] == value]
                label = str(value) if key == "hidden_modality_name" else f"Cluster {value}"
                ax.scatter(
                    [safe_float(row["pca_1"]) for row in group],
                    [safe_float(row["pca_2"]) for row in group],
                    s=28,
                    color=colors[idx % len(colors)],
                    marker=markers[idx % len(markers)],
                    edgecolors="black",
                    linewidths=0.3,
                    label=label,
                )
            ax.text(0.01, 0.99, f"({labels[panel]}) {FORMAL[dataset]['display']}", transform=ax.transAxes, va="top", ha="left", fontsize=8.5)
            panel += 1
            ax.set_xlabel("PC1", fontsize=8.5)
            ax.set_ylabel("PC2", fontsize=8.5)
            ax.tick_params(labelsize=7.5)
            ax.grid(True, linewidth=0.4, alpha=0.3)
            ax.legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def fig3_ylim(grouped_rows: list[dict[str, Any]], mode: str, padding: float) -> tuple[float, float]:
    if mode == "zero_one":
        return 0.0, 1.02
    values = []
    for row in grouped_rows:
        mean_value = safe_float(row["macro_f1_mean"])
        std_value = safe_float(row["macro_f1_std"])
        values.extend([mean_value - std_value, mean_value + std_value])
    low = max(0.0, min(values))
    high = min(1.0, max(values))
    span = max(high - low, 0.08)
    pad = max(float(padding), 0.0) * span
    if mode == "auto":
        return max(0.0, low - pad), min(1.02, high + pad)
    if mode == "global_auto":
        return max(0.0, low - pad), min(1.02, high + pad)
    raise AuditError(f"unsupported Fig.3 y-axis mode: {mode}")


def plot_fig3(ctx: Context, fusion: str, rows: list[dict[str, Any]], path: Path) -> None:
    _, plt = import_matplotlib()
    datasets = list(ctx.selection.datasets)
    n = len(datasets)
    if n == 1:
        layout = (1, 1)
    elif n == 2:
        layout = (1, 2)
    else:
        layout = (2, 2)
    fig, axes = plt.subplots(layout[0], layout[1], figsize=(7.16, 5.2 if n > 2 else 2.7), squeeze=False)
    axes_flat = list(axes.ravel())
    labels = "abcdefghijklmnopqrstuvwxyz"
    global_ylim = fig3_ylim(rows, "global_auto", ctx.selection.fig3_y_padding) if ctx.selection.fig3_y_axis == "global_auto" else None
    for ax_index, dataset in enumerate(datasets):
        ax = axes_flat[ax_index]
        panel_rows = [row for row in rows if row["dataset"] == dataset and row["fusion"] == fusion]
        for condition in main_conditions(ctx.selection):
            group = [row for row in rows if row["dataset"] == dataset and row["fusion"] == fusion and row["condition"] == condition]
            if not group:
                continue
            style_key = "ours" if condition.startswith("ours_") else condition
            style = METHOD_STYLE[style_key]
            xs = [int(row["round"]) for row in group]
            ys = np.asarray([safe_float(row["macro_f1_mean"]) for row in group])
            label = display_method(condition, ctx.selection.main_discovery_method)
            ax.plot(xs, ys, color=style["color"], linestyle=style["linestyle"], marker=style["marker"], markevery=4, linewidth=1.4, markersize=3.2, label=label)
        ax.text(0.01, 0.99, f"({labels[ax_index]}) {FORMAL[dataset]['display']}", transform=ax.transAxes, va="top", ha="left", fontsize=8.5)
        ax.set_xlabel("Communication Round", fontsize=8.5)
        ax.set_ylabel("Test Macro-F1", fontsize=8.5)
        ax.tick_params(labelsize=7.5)
        ax.grid(True, linewidth=0.4, alpha=0.3)
        ax.set_xlim(0, FINAL_ROUND)
        ax.set_ylim(*(global_ylim or fig3_ylim(panel_rows, ctx.selection.fig3_y_axis, ctx.selection.fig3_y_padding)))
    for ax in axes_flat[n:]:
        ax.remove()
    handles, labels_out = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels_out, loc="upper center", ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def cross_check_summary(summary_rows: list[dict[str, Any]], aggregate_rows: list[dict[str, str]], metrics: tuple[str, ...]) -> bool:
    by = {(row["condition"], row.get("fusion", "")): row for row in aggregate_rows}
    for row in summary_rows:
        key = (row["condition"], row.get("fusion", ""))
        if key not in by:
            return False
        ref = by[key]
        for metric in metrics:
            if abs(safe_float(row[metric]) - safe_float(ref[metric])) > 1e-10:
                return False
    return True


def run_cross_checks(
    ctx: Context,
    table3: list[dict[str, Any]],
    curves: dict[tuple[str, str, str], list[dict[str, Any]]],
    table4: list[dict[str, Any]],
    scheduling: list[dict[str, Any]],
    fig2_rows: list[dict[str, Any]],
) -> dict[str, str]:
    checks = {"formal_matrix": "PASS", "coverage": "PASS", "fig2_coordinate_identity": "PASS"}
    for dataset in ctx.selection.datasets:
        for fusion in ctx.selection.fusions:
            agg = aggregate_dir(ctx, dataset, fusion)
            final_ref = read_csv(agg / "final_metrics_summary.csv")
            main_table3 = [row for row in table3 if row["dataset"] == dataset and row["fusion"] == fusion]
            ref_conditions = {row["condition"] for row in final_ref}
            if {row["condition"] for row in main_table3}.issubset(ref_conditions):
                checks[f"table3_aggregate:{dataset}:{fusion}"] = "PASS" if cross_check_summary(main_table3, final_ref, ("accuracy_mean", "accuracy_std", "macro_f1_mean", "macro_f1_std", "weighted_f1_mean", "weighted_f1_std")) else "FAIL"
            else:
                checks[f"table3_aggregate:{dataset}:{fusion}"] = "SKIPPED_NO_AGGREGATE_REFERENCE"

            conv_ref = read_csv(agg / "convergence_summary.csv")
            conv_ref_by = {(row["condition"], int(row["round"])): row for row in conv_ref}
            conv_ok = True
            for condition in main_conditions(ctx.selection):
                if condition not in ref_conditions:
                    conv_ok = None
                    break
                for row in curves[(dataset, fusion, condition)]:
                    ref = conv_ref_by.get((condition, int(row["round"])))
                    if ref is None:
                        conv_ok = False
                        break
                    if abs(safe_float(row["macro_f1_mean"]) - safe_float(ref["macro_f1_mean"])) > 1e-10:
                        conv_ok = False
                        break
            checks[f"fig3_convergence:{dataset}:{fusion}"] = "SKIPPED_NO_AGGREGATE_REFERENCE" if conv_ok is None else ("PASS" if conv_ok else "FAIL")

            target_ref = read_csv(agg / "target_per_unit.csv")
            target_ref_by = {(row["unit"], row["condition"], float(row["target_ratio"])): row for row in target_ref}
            target_ok = True
            for row in table4:
                if row["dataset"] != dataset or row["fusion"] != fusion:
                    continue
                if row["condition"] not in ref_conditions:
                    target_ok = None
                    break
                ref = target_ref_by.get((row["unit"], row["condition"], float(row["target_ratio"])))
                if ref is None:
                    target_ok = False
                    break
                if str(row["target_reached"]) != ref["target_reached"]:
                    target_ok = False
                    break
                if (row["first_round"] is None and ref["first_round"] != "") or (row["first_round"] is not None and int(ref["first_round"]) != int(row["first_round"])):
                    target_ok = False
                    break
            checks[f"table4_targets:{dataset}:{fusion}"] = "SKIPPED_NO_AGGREGATE_REFERENCE" if target_ok is None else ("PASS" if target_ok else "FAIL")
    fig2_keys = {(row["dataset"], row["unit"], row["client_id"]): (row["pca_1"], row["pca_2"]) for row in fig2_rows}
    if len(fig2_keys) != len(fig2_rows):
        checks["fig2_coordinate_identity"] = "FAIL"
    if any(value == "FAIL" for value in checks.values()):
        raise AuditError(f"cross-check failed: {checks}")
    return checks


def build_manifest(ctx: Context, outputs: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    rows = []
    def add(artifact: str, field: str, source: Path, source_field: str, rule: str, dataset="", unit="", fusion="", condition="", discovery_method=""):
        rows.append(
            {
                "paper_artifact": artifact,
                "output_field_or_curve": field,
                "dataset": dataset,
                "unit": unit,
                "fusion": fusion,
                "condition": condition,
                "discovery_method": discovery_method,
                "source_file": repo_relative(source, ctx.repo_root, ctx.results_root),
                "source_field": source_field,
                "aggregation_rule": rule,
            }
        )
    for dataset in ctx.selection.datasets:
        for unit in FORMAL[dataset]["units"]:
            add("table1_dataset_configuration.csv", "dataset configuration", partition_dir(ctx, dataset, unit) / "dataset_partition.json", "num_classes/modalities/split_protocol", "validated consistent across units", dataset, unit)
            for method in ctx.selection.discovery_methods:
                add("table2_discovery_per_unit.csv", "discovery metrics", discovery_dir(ctx, dataset, unit) / "methods" / method / "discovery.json", "q_hat,true_q,ari,nmi,hungarian_acc,exact_partition", "direct plus abs_q_error derive", dataset, unit, discovery_method=method)
            for fusion in ctx.selection.fusions:
                for condition in all_conditions(ctx.selection):
                    add("table3_final_performance_per_unit.csv", "final metrics", training_run_dir(ctx, dataset, unit, condition, fusion) / "metrics_final.json", "accuracy,macro_f1,weighted_f1", "direct formal round-200", dataset, unit, fusion, condition)
                for condition in main_conditions(ctx.selection):
                    add("fig3_convergence", "macro_f1 curve", training_run_dir(ctx, dataset, unit, condition, fusion) / "convergence.csv", "round,macro_f1", "mean/std across formal units", dataset, unit, fusion, condition)
                    add("table4_convergence_per_unit.csv", "target crossing", training_run_dir(ctx, dataset, unit, condition, fusion) / "convergence.csv", "round,macro_f1,cumulative_training_seconds", "per-unit oracle-final target", dataset, unit, fusion, condition)
                    add("table4_scheduling_mechanism.csv", "coverage/success", training_run_dir(ctx, dataset, unit, condition, fusion) / "posthoc_coverage.csv", "true_modality_coverage,full_true_modality_coverage", "per-run then across-unit mean/std", dataset, unit, fusion, condition)
        if dataset in ctx.selection.fig2_units:
            unit = ctx.selection.fig2_units[dataset]
            add("fig2_fingerprint_clusters.pdf", "PCA coordinates", discovery_dir(ctx, dataset, unit) / "fingerprints" / "pca_coordinates.npy", "array[:,0:2]", "direct frozen PCA coordinates", dataset, unit)
    return rows


def pdf_validation(path: Path) -> dict[str, Any]:
    info = {"path": str(path), "exists": path.exists(), "size_bytes": path.stat().st_size if path.exists() else 0}
    if not path.exists():
        return info
    for tool in ("pdfinfo", "pdffonts", "pdfimages"):
        exe = shutil.which(tool)
        if exe is None:
            info[f"{tool}_warning"] = "tool_not_found"
            continue
        if tool == "pdfimages":
            cmd = [exe, "-list", str(path)]
        else:
            cmd = [exe, str(path)]
        result = subprocess.run(cmd, check=False, text=True, capture_output=True)
        info[f"{tool}_returncode"] = result.returncode
        info[f"{tool}_stdout"] = result.stdout.strip()
        info[f"{tool}_stderr"] = result.stderr.strip()
        if tool == "pdfinfo":
            for line in result.stdout.splitlines():
                if line.startswith("Pages:"):
                    info["pages"] = line.split(":", 1)[1].strip()
                if line.startswith("Page size:"):
                    info["page_size"] = line.split(":", 1)[1].strip()
                if line.startswith("File size:"):
                    info["pdfinfo_file_size"] = line.split(":", 1)[1].strip()
        if tool == "pdffonts":
            body = result.stdout.splitlines()[2:]
            info["font_lines"] = len([line for line in body if line.strip()])
            info["has_type3_font"] = "Type 3" in result.stdout
            info["fonts_embedded"] = " no " not in result.stdout
        if tool == "pdfimages":
            body = result.stdout.splitlines()[2:]
            info["embedded_image_count"] = len([line for line in body if line.strip()])
    return info


def command_output(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unavailable"


def generate_report(ctx: Context, validation_report: dict[str, Any], row_counts: dict[str, int], checks: dict[str, str], pdfs: list[dict[str, Any]], generated: list[Path], warnings: list[str]) -> str:
    lines = [
        "# Paper Result Generation Report",
        "",
        f"- generation timestamp: {datetime.now(timezone.utc).isoformat()}",
        f"- git branch: {command_output(['git', 'branch', '--show-current'])}",
        f"- git HEAD: {command_output(['git', 'rev-parse', 'HEAD'])}",
        f"- CLI command / arguments: `{ctx.command}`",
        f"- resolved results root: `{ctx.results_root.resolve()}`",
        f"- resolved output root: `{ctx.output_root.resolve()}`",
        f"- selected datasets: {', '.join(ctx.selection.datasets)}",
        f"- selected fusions: {', '.join(ctx.selection.fusions)}",
        f"- selected discovery methods: {', '.join(ctx.selection.discovery_methods)}",
        f"- main discovery method: {ctx.selection.main_discovery_method}",
        f"- Fig.3 y-axis mode: {ctx.selection.fig3_y_axis}",
        f"- Fig.3 y-axis padding: {ctx.selection.fig3_y_padding}",
        f"- validation result: PASS",
        f"- SCIENTIFIC_PROTOCOL_CHANGED: NO",
        f"- RESULTS_DIRECTORY_MODIFIED: NO",
        f"- PAPER_RESULTS_GENERATION: READY",
        "",
        "## Formal Matrix",
        "",
        "| Dataset | Expected runs | Completed runs |",
        "| --- | ---: | ---: |",
    ]
    for dataset, item in validation_report["matrix"].items():
        lines.append(f"| {dataset} | {item['expected_runs']} | {item['completed_runs']} |")
    lines.extend(["", "## Generated Files", "", "| Path | Rows/Size |", "| --- | ---: |"])
    for path in generated:
        rel = repo_relative(path, ctx.repo_root, ctx.results_root)
        if path.suffix == ".csv":
            lines.append(f"| `{rel}` | {row_counts.get(path.name, 0)} rows |")
        else:
            lines.append(f"| `{rel}` | {path.stat().st_size} bytes |")
    lines.extend(["", "## Cross-Checks", "", "| Check | Result |", "| --- | --- |"])
    for key, value in checks.items():
        lines.append(f"| {key} | {value} |")
    lines.extend(["", "## PDF Validation", "", "| PDF | Pages | Page size | Size bytes | Fonts | Embedded images | Tool status |", "| --- | ---: | --- | ---: | --- | ---: | --- |"])
    for pdf in pdfs:
        lines.append(
            f"| `{pdf['path']}` | {pdf.get('pages', 'NA')} | {pdf.get('page_size', 'NA')} | "
            f"{pdf.get('size_bytes', 0)} | "
            f"embedded={pdf.get('fonts_embedded', 'NA')}, type3={pdf.get('has_type3_font', 'NA')} | "
            f"{pdf.get('embedded_image_count', 'NA')} | "
            f"pdfinfo={pdf.get('pdfinfo_returncode', pdf.get('pdfinfo_warning', 'NA'))}; "
            f"pdffonts={pdf.get('pdffonts_returncode', pdf.get('pdffonts_warning', 'NA'))}; "
            f"pdfimages={pdf.get('pdfimages_returncode', pdf.get('pdfimages_warning', 'NA'))} |"
        )
    if warnings:
        lines.extend(["", "## Warnings", ""])
        lines.extend(f"- {warning}" for warning in warnings)
    return "\n".join(lines) + "\n"


def write_outputs(ctx: Context, validation_report: dict[str, Any], include_tables: bool, include_figures: bool, include_audit: bool) -> None:
    partition = validation_report["partition"]
    row_counts: dict[str, int] = {}
    generated: list[Path] = []
    warnings: list[str] = []

    table1 = build_table1(ctx, partition)
    table2_per = build_table2_per_unit(ctx)
    table2_sum = build_table2_summary(table2_per)
    table3_per = build_table3_per_unit(ctx)
    table3_sum = build_table3_summary(ctx, table3_per)
    curves = build_curves(ctx)
    table4_per = build_table4_per_unit(ctx)
    table4_sum = build_table4_summary(table4_per)
    scheduling = build_table4_scheduling(ctx)
    fig2_rows = build_fig2_data(ctx)
    checks = run_cross_checks(ctx, table3_sum, curves, table4_per, scheduling, fig2_rows)
    manifest = build_manifest(ctx, {})

    def emit_csv(rel: str, rows: list[dict[str, Any]], fields: list[str]) -> None:
        path = ctx.output_root / rel
        write_csv(path, rows, fields)
        row_counts[path.name] = len(rows)
        generated.append(path)

    if include_tables:
        emit_csv("tables/table1_dataset_configuration.csv", table1, ["dataset", "num_classes", "num_physical_modalities", "clients_per_modality", "total_clients_per_unit", "num_formal_units", "split_protocol", "global_rounds", "clients_per_round", "batch_size", "client_lr", "server_lr", "class_weighting", "dropout", "training_seed", "eval_every"])
        emit_csv("tables/table2_discovery_per_unit.csv", table2_per, ["dataset", "unit", "method", "prior_q_required", "true_q", "q_hat", "q_correct", "abs_q_error", "ari", "nmi", "h_acc", "exact_partition"])
        emit_csv("tables/table2_discovery_summary.csv", table2_sum, ["dataset", "method", "prior_q_required", "true_q", "q_hat_mean", "q_hat_std", "q_hat_values", "q_correct_rate", "abs_q_error_mean", "abs_q_error_std", "ari_mean", "ari_std", "nmi_mean", "nmi_std", "h_acc_mean", "h_acc_std", "exact_partition_rate", "n_units"])
        emit_csv("tables/table3_final_performance_per_unit.csv", table3_per, ["dataset", "unit", "fusion", "condition", "discovery_method", "accuracy", "macro_f1", "weighted_f1", "seed", "training_completed", "final_round"])
        emit_csv("tables/table3_final_performance.csv", table3_sum, ["dataset", "fusion", "condition", "display_method", "discovery_method", "accuracy_mean", "accuracy_std", "macro_f1_mean", "macro_f1_std", "weighted_f1_mean", "weighted_f1_std", "n_units"])
        emit_csv("tables/table4_convergence_per_unit.csv", table4_per, ["dataset", "unit", "fusion", "condition", "display_method", "target_ratio", "oracle_final_macro_f1", "target_value", "target_reached", "first_round", "training_time_seconds", "random_first_round", "speedup_vs_random_round"])
        emit_csv("tables/table4_convergence_summary.csv", table4_sum, ["dataset", "fusion", "condition", "display_method", "target_ratio", "first_round_mean", "first_round_std", "target_reached_rate", "n_units", "n_reached", "speedup_vs_random_mean", "speedup_vs_random_std", "speedup_valid_pairs"])
        emit_csv("tables/table4_scheduling_mechanism.csv", scheduling, ["dataset", "fusion", "condition", "display_method", "full_modality_coverage_rate_mean", "full_modality_coverage_rate_std", "mean_modality_coverage_ratio_mean", "mean_modality_coverage_ratio_std", "optimization_success_rate_mean", "optimization_success_rate_std", "n_units"])
    if include_figures:
        emit_csv("figures/fig2_fingerprint_clusters_data.csv", fig2_rows, ["dataset", "unit", "client_id", "pca_1", "pca_2", "hidden_modality_id", "hidden_modality_name", "pred_cluster"])
        fig2_pdf = ctx.output_root / "figures" / "fig2_fingerprint_clusters.pdf"
        plot_fig2(ctx, fig2_rows, fig2_pdf)
        generated.append(fig2_pdf)
        curve_rows = [row for rows in curves.values() for row in rows]
        for fusion in ctx.selection.fusions:
            fusion_rows = [row for row in curve_rows if row["fusion"] == fusion]
            emit_csv(f"figures/fig3_convergence_{fusion}.csv", fusion_rows, ["dataset", "fusion", "condition", "display_method", "round", "macro_f1_mean", "macro_f1_std", "n_units"])
            pdf = ctx.output_root / "figures" / f"fig3_convergence_{fusion}.pdf"
            plot_fig3(ctx, fusion, fusion_rows, pdf)
            generated.append(pdf)
    pdfs = [pdf_validation(path) for path in generated if path.suffix == ".pdf"]
    for pdf in pdfs:
        fonts = pdf.get("pdffonts_stdout", "")
        if "Type 3" in fonts:
            warnings.append(f"{pdf['path']}: contains Type 3 font")
        images = pdf.get("pdfimages_stdout", "")
        if images and len(images.splitlines()) > 2:
            warnings.append(f"{pdf['path']}: pdfimages reports embedded raster image(s)")
    if include_audit:
        emit_csv("audit/paper_result_source_manifest.csv", manifest, ["paper_artifact", "output_field_or_curve", "dataset", "unit", "fusion", "condition", "discovery_method", "source_file", "source_field", "aggregation_rule"])
        report = generate_report(ctx, validation_report, row_counts, checks, pdfs, generated, warnings)
        report_path = ctx.output_root / "audit" / "generation_report.md"
        write_text(report_path, report)
        generated.append(report_path)
    print(f"PAPER_RESULTS_GENERATION = READY")
    print(f"output_root = {ctx.output_root}")
    print(f"generated_files = {len(generated)}")


def parse_fig2_unit(values: list[str]) -> dict[str, str]:
    units = {"mhealth": "fold_01", "iemocap": "fold_01"}
    for value in values:
        if "=" not in value:
            raise argparse.ArgumentTypeError("--fig2-unit values must be dataset=unit")
        dataset, unit = value.split("=", 1)
        if dataset not in DATASETS:
            raise argparse.ArgumentTypeError(f"unknown fig2 dataset: {dataset}")
        units[dataset] = unit
    return units


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate formal No-D2D paper result tables and vector PDF figures.", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--results-root", type=Path, default=Path("results"), help="Root containing partition/, discovery/, and training/.")
    parser.add_argument("--output-root", type=Path, default=Path("mytools/paper-related/paper_results"), help="Root for generated paper artifacts.")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS), help="Datasets to process.")
    parser.add_argument("--fusions", nargs="+", choices=FUSIONS, default=list(FUSIONS), help="Fusion methods to process.")
    parser.add_argument("--discovery-methods", nargs="+", choices=DISCOVERY_METHODS, default=list(DISCOVERY_METHODS), help="Discovery methods for C1 and canonical Stage3 per-unit tables.")
    parser.add_argument("--main-discovery-method", choices=DISCOVERY_METHODS, default="isodata", help="Ours discovery method selected for C2 main paper view.")
    parser.add_argument("--clients-per-modality", type=int, default=10, help="Formal clients per physical modality.")
    parser.add_argument("--clients-per-round", type=int, help="Optional fixed B filter/validation value. Omit to use frozen dataset-level B.")
    parser.add_argument("--fig2-datasets", nargs="+", choices=DATASETS, default=["mhealth", "iemocap"], help="Datasets included in Fig.2.")
    parser.add_argument("--fig2-unit", action="append", default=[], help="Override Fig.2 unit as dataset=unit. Defaults: mhealth=fold_01, iemocap=fold_01.")
    parser.add_argument("--fig2-mhealth-unit", default=None, help="Convenience override for MHEALTH Fig.2 unit.")
    parser.add_argument("--fig2-iemocap-unit", default=None, help="Convenience override for IEMOCAP Fig.2 unit.")
    parser.add_argument(
        "--fig3-y-axis",
        choices=("auto", "global_auto", "zero_one"),
        default="auto",
        help="Fig.3 y-axis scaling: per-panel auto zoom, per-figure global auto zoom, or fixed 0-1.",
    )
    parser.add_argument("--fig3-y-padding", type=float, default=0.12, help="Relative y padding used by auto Fig.3 y-axis modes.")
    parser.add_argument("--validate-only", action="store_true", help="Validate sources and exit without generating CSV/PDF.")
    parser.add_argument("--tables-only", action="store_true", help="Generate only table CSV files plus audit report.")
    parser.add_argument("--figures-only", action="store_true", help="Generate only figure PDFs/source CSV plus audit report.")
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing existing files under --output-root.")
    return parser.parse_args(argv)


def build_context(args: argparse.Namespace) -> Context:
    fig2_units = parse_fig2_unit(args.fig2_unit)
    if args.fig2_mhealth_unit:
        fig2_units["mhealth"] = args.fig2_mhealth_unit
    if args.fig2_iemocap_unit:
        fig2_units["iemocap"] = args.fig2_iemocap_unit
    fig2_units = {dataset: fig2_units[dataset] for dataset in args.fig2_datasets if dataset in fig2_units}
    selection = Selection(
        datasets=tuple(args.datasets),
        fusions=tuple(args.fusions),
        discovery_methods=tuple(args.discovery_methods),
        main_discovery_method=args.main_discovery_method,
        clients_per_modality=args.clients_per_modality,
        clients_per_round=args.clients_per_round,
        fig2_units=fig2_units,
        fig3_y_axis=args.fig3_y_axis,
        fig3_y_padding=args.fig3_y_padding,
    )
    if selection.main_discovery_method not in selection.discovery_methods:
        raise AuditError("--main-discovery-method must be included in --discovery-methods")
    repo_root = Path.cwd()
    results_root = args.results_root
    return Context(
        repo_root=repo_root,
        results_root=results_root,
        partition_root=results_root / "partition",
        discovery_root=results_root / "discovery",
        training_root=results_root / "training",
        output_root=args.output_root,
        selection=selection,
        command=" ".join(sys.argv),
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.tables_only and args.figures_only:
        raise AuditError("--tables-only and --figures-only are mutually exclusive")
    ctx = build_context(args)
    validation_report = validate(ctx)
    if args.validate_only:
        expected = sum(item["expected_runs"] for item in validation_report["matrix"].values())
        completed = sum(item["completed_runs"] for item in validation_report["matrix"].values())
        print("PAPER_RESULTS_VALIDATION = PASS")
        print(f"selected_datasets = {','.join(ctx.selection.datasets)}")
        print(f"selected_fusions = {','.join(ctx.selection.fusions)}")
        print(f"selected_discovery_methods = {','.join(ctx.selection.discovery_methods)}")
        print(f"expected_runs = {expected}")
        print(f"completed_runs = {completed}")
        return 0
    include_tables = not args.figures_only
    include_figures = not args.tables_only
    include_audit = True
    outputs = output_paths(ctx, include_tables, include_figures, include_audit)
    prepare_output_root(ctx, outputs, args.overwrite)
    write_outputs(ctx, validation_report, include_tables, include_figures, include_audit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
