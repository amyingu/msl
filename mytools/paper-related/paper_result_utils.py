#!/usr/bin/env python3
"""Shared helpers for small paper-result aggregation scripts."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any, Iterable


DATASETS = ("uci_har", "mhealth", "pamap2", "iemocap")
FUSIONS = ("mean", "attention", "deepsets", "set_transformer")
DISCOVERY_METHODS = ("isodata", "kmeans_2", "kmeans_3", "kmeans_4", "kmeans_5", "auto_kmeans", "gmm_bic")
TRAINING_METHODS = ("random", "ours_isodata", "kmeans_2", "kmeans_3", "kmeans_4", "kmeans_5", "auto_kmeans", "gmm_bic", "oracle")
DEFAULT_COMPARE_METHODS = ("random", "ours_isodata", "oracle")
TARGET_RATIOS = (0.60, 0.75, 0.90)
FINAL_ROUND = 200
EVAL_EVERY = 5
TRAINING_SEED = 101

FORMAL_UNITS = {
    "uci_har": tuple(f"repeat_{index:02d}" for index in range(1, 6)),
    "mhealth": tuple(f"fold_{index:02d}" for index in range(1, 6)),
    "pamap2": tuple(f"fold_{index:02d}" for index in range(1, 9)),
    "iemocap": tuple(f"fold_{index:02d}" for index in range(1, 6)),
}

DISPLAY_NAMES = {
    "random": "RandomSL",
    "oracle": "Oracle-SL",
    "ours_isodata": "Ours-ISODATA",
    "isodata": "ISODATA",
    "auto_kmeans": "Auto-KMeans",
    "gmm_bic": "GMM+BIC",
    "kmeans_2": "KMeans-2",
    "kmeans_3": "KMeans-3",
    "kmeans_4": "KMeans-4",
    "kmeans_5": "KMeans-5",
}

METHOD_STYLE = {
    "RandomSL": {"color": "#4D4D4D", "linestyle": "--", "marker": "o"},
    "Ours-ISODATA": {"color": "#0072B2", "linestyle": "-", "marker": "s"},
    "Oracle-SL": {"color": "#D55E00", "linestyle": ":", "marker": "^"},
    "KMeans-2": {"color": "#009E73", "linestyle": "-", "marker": "D"},
    "KMeans-3": {"color": "#CC79A7", "linestyle": "-", "marker": "P"},
    "KMeans-4": {"color": "#E69F00", "linestyle": "-", "marker": "X"},
    "KMeans-5": {"color": "#56B4E9", "linestyle": "-", "marker": "v"},
    "Auto-KMeans": {"color": "#999999", "linestyle": "-.", "marker": "*"},
    "GMM+BIC": {"color": "#000000", "linestyle": "-.", "marker": "h"},
}


class ResultError(RuntimeError):
    pass


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise ResultError(f"missing CSV: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ResultError(f"empty CSV: {path}")
    return rows


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str], overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise ResultError(f"output exists; pass --overwrite to replace: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ResultError(f"missing JSON: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def safe_float(value: Any) -> float:
    if value is None or value == "":
        raise ResultError("empty numeric value")
    out = float(value)
    if math.isnan(out) or math.isinf(out):
        raise ResultError(f"invalid numeric value: {value!r}")
    return out


def mean(values: list[float]) -> float | None:
    return None if not values else float(statistics.mean(values))


def pstdev(values: list[float]) -> float | None:
    return None if not values else float(statistics.pstdev(values))


def fmt_number(value: float | None, digits: int = 4) -> str:
    return "NA" if value is None else f"{value:.{digits}f}"


def fmt_avg_std(values: list[float], digits: int = 4) -> str:
    if not values:
        return "NA"
    return f"{mean(values):.{digits}f}+-{pstdev(values):.{digits}f}"


def display_method(method: str) -> str:
    return DISPLAY_NAMES.get(method, method)


def condition_for_method(method: str) -> str:
    if method in ("random", "oracle") or method.startswith("ours_"):
        return method
    if method in DISCOVERY_METHODS:
        return f"ours_{method}"
    raise ResultError(f"unknown method: {method}")


def default_output_root(dataset: str, clients_per_modality: int, script_name: str, clients_per_round: int | None = None) -> Path:
    root = Path("mytools/paper-related/paper_results") / dataset / f"clients-per-modality-{clients_per_modality}"
    if clients_per_round is not None:
        root = root / f"B{int(clients_per_round)}"
    return root / script_name


def training_run_dir(
    results_root: Path,
    dataset: str,
    clients_per_modality: int,
    clients_per_round: int,
    unit: str,
    method: str,
    fusion: str,
) -> Path:
    return (
        results_root
        / "training"
        / dataset
        / f"clients_per_modality_{clients_per_modality}"
        / f"B{clients_per_round}"
        / unit
        / condition_for_method(method)
        / fusion
        / f"seed_{TRAINING_SEED}"
    )


def discovery_method_dir(results_root: Path, dataset: str, clients_per_modality: int, unit: str, method: str) -> Path:
    return results_root / "discovery" / dataset / f"clients_per_modality_{clients_per_modality}" / unit / "methods" / method


def add_common_dataset_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--clients-per-modality", type=int, required=True)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")


def add_training_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--clients-per-round", type=int, required=True)
    parser.add_argument("--fusion", required=True, choices=FUSIONS)
    parser.add_argument("--methods", nargs="+", choices=TRAINING_METHODS, default=list(DEFAULT_COMPARE_METHODS))
