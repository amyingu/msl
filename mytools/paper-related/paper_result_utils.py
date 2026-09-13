#!/usr/bin/env python3
"""Shared helpers for paper-ready No-D2D result generation."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any, Iterable

DATASETS = ("uci_har", "mhealth", "pamap2", "iemocap")
FUSIONS = ("group_attention",)
DISCOVERY_METHODS = ("isodata", "kmeans_2", "kmeans_3", "kmeans_4", "kmeans_5", "auto_kmeans", "gmm_bic")
TRAINING_METHODS = ("random", "ours_isodata", "kmeans_2", "kmeans_3", "kmeans_4", "kmeans_5", "auto_kmeans", "gmm_bic", "oracle")
TARGET_RATIOS = (0.60, 0.75, 0.90)
FIRST_EVAL_ROUND = 0
FINAL_ROUND = 200
EVAL_EVERY = 5
TRAINING_SEED = 101

FORMAL_UNITS = {
    "uci_har": tuple(f"repeat_{index:02d}" for index in range(1, 6)),
    "mhealth": tuple(f"fold_{index:02d}" for index in range(1, 6)),
    "pamap2": tuple(f"fold_{index:02d}" for index in range(1, 9)),
    "iemocap": tuple(f"fold_{index:02d}" for index in range(1, 6)),
}

FORMAL_BUDGETS = {
    "uci_har": (2, 3, 4),
    "mhealth": (4, 5, 8),
    "pamap2": (3, 4, 6),
    "iemocap": (3, 4, 6),
}

MAIN_BUDGET = {"uci_har": 2, "mhealth": 4, "pamap2": 3, "iemocap": 3}

DISPLAY_NAMES = {
    "random": "RandomSL",
    "oracle": "Oracle-Modality",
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
    "Oracle-Modality": {"color": "#D55E00", "linestyle": ":", "marker": "^"},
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


def write_text(path: Path, text: str, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise ResultError(f"output exists; pass --overwrite to replace: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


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


def mean_std(values: list[float]) -> tuple[float | None, float | None]:
    return mean(values), pstdev(values)


def fmt_number(value: float | None, digits: int = 4) -> str:
    return "NA" if value is None else f"{value:.{digits}f}"


def fmt_avg_std(values: list[float], digits: int = 4) -> str:
    if not values:
        return "NA"
    avg, std = mean_std(values)
    return f"{avg:.{digits}f}±{std:.{digits}f}"


def fmt_tex_avg_std(values: list[float], digits: int = 4, bold: bool = False) -> str:
    if not values:
        return "--"
    avg, std = mean_std(values)
    body = f"{avg:.{digits}f} \\pm {std:.{digits}f}"
    return f"$\\mathbf{{{body}}}$" if bold else f"${body}$"


def latex_escape(text: str) -> str:
    replacements = {
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    return "".join(replacements.get(char, char) for char in str(text))


def display_method(method: str) -> str:
    return DISPLAY_NAMES.get(method, method)


def condition_for_method(method: str) -> str:
    if method in ("random", "oracle") or method.startswith("ours_"):
        return method
    if method in DISCOVERY_METHODS:
        return f"ours_{method}"
    raise ResultError(f"unknown method: {method}")


def package_root(dataset: str, clients_per_modality: int, clients_per_round: int, results_root: str | Path = "results") -> Path:
    return (
        Path(results_root)
        / "training"
        / "paper-results"
        / dataset
        / f"clients_per_modality_{int(clients_per_modality)}"
        / f"B{int(clients_per_round)}"
    )


def output_tables_dir(
    dataset: str,
    clients_per_modality: int,
    clients_per_round: int,
    output_root: Path | None,
    results_root: str | Path = "results",
) -> Path:
    return Path(output_root) if output_root is not None else package_root(dataset, clients_per_modality, clients_per_round, results_root) / "tables"


def output_figures_dir(
    dataset: str,
    clients_per_modality: int,
    clients_per_round: int,
    output_root: Path | None,
    results_root: str | Path = "results",
) -> Path:
    return Path(output_root) if output_root is not None else package_root(dataset, clients_per_modality, clients_per_round, results_root) / "figures"


def training_run_dir(results_root: Path, dataset: str, clients_per_modality: int, clients_per_round: int, unit: str, method: str, fusion: str) -> Path:
    return (
        results_root
        / "training"
        / "original-results"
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
    parser.add_argument("--clients-per-round", type=int, required=True)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")


def add_training_args(parser: argparse.ArgumentParser) -> None:
    add_common_dataset_args(parser)
    parser.add_argument("--fusion", default="group_attention", choices=FUSIONS)
    parser.add_argument("--methods", nargs="+", choices=TRAINING_METHODS, default=list(TRAINING_METHODS))


def convergence_rounds() -> tuple[int, ...]:
    """Formal curve points: pre-train round 0, then every EVAL_EVERY rounds through FINAL_ROUND."""
    periodic = tuple(range(EVAL_EVERY, FINAL_ROUND + 1, EVAL_EVERY))
    return (FIRST_EVAL_ROUND,) + periodic if FIRST_EVAL_ROUND not in periodic else periodic


def budget_earliness(first_round: int | None, *, final_round: int = FINAL_ROUND, first_eval_round: int = FIRST_EVAL_ROUND) -> float:
    """Scheme A: 0 if the target is never hit, else (R - r) / (R - t0) in [0, 1]."""
    if first_round is None:
        return 0.0
    span = int(final_round) - int(first_eval_round)
    if span <= 0:
        raise ResultError("final_round must be greater than first_eval_round")
    return (int(final_round) - int(first_round)) / span


def require_formal_budget(dataset: str, clients_per_round: int) -> None:
    if int(clients_per_round) not in FORMAL_BUDGETS[dataset]:
        raise ResultError(
            f"B={clients_per_round} is not a frozen formal budget for {dataset}; "
            f"expected one of {FORMAL_BUDGETS[dataset]}"
        )
