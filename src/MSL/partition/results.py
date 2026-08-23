"""Formal result path and manifest validation helpers."""
from __future__ import annotations

import json
from pathlib import Path

from MSL.partition.utils import (
    d2d_result_root,
    discovery_result_root,
    partition_result_root,
    result_manifest,
    training_result_root,
)

PROTOCOL_VERSION = "distributed_msl_v1"
DATASETS = ("uci_har", "mhealth", "pamap2", "iemocap")
TRAINING_POPULATIONS = ("clients_per_modality_10", "clients_per_modality_20")
DISCOVERY_METHODS = (
    "isodata",
    "auto_kmeans",
    "gmm_bic",
    "kmeans_2",
    "kmeans_3",
    "kmeans_4",
    "kmeans_5",
)
TRAINING_METHODS = (
    "randomsl",
    "kmeans_2",
    "kmeans_3",
    "kmeans_4",
    "kmeans_5",
    "auto_kmeans",
    "gmm_bic",
    "ours",
)


def assert_formal_path(path: Path | str) -> Path:
    path = Path(path)
    parts = path.parts
    if "archive" in parts:
        raise ValueError(f"formal path must not read archive: {path}")
    if "local" in parts:
        raise ValueError(f"formal path must not read local result roots: {path}")
    if "c1_unknown_q_class_geometry" in parts or "c1_geometry_fingerprint_screening" in parts:
        raise ValueError(f"formal path must not read legacy C1 root: {path}")
    if any(str(part).startswith("c1_") or str(part).startswith("c2_") for part in parts):
        raise ValueError(f"formal path must not read legacy C1/C2 root: {path}")
    if any(str(part).startswith("repository_cleanup_phase") for part in parts):
        raise ValueError(f"formal path must not read cleanup audit roots: {path}")
    return path


def discovery_fingerprint_root(dataset: str, results_root: Path | str = "results") -> Path:
    return assert_formal_path(discovery_result_root(dataset, results_root) / "fingerprints")


def discovery_calibration_root(dataset: str, results_root: Path | str = "results") -> Path:
    return assert_formal_path(discovery_result_root(dataset, results_root) / "calibration" / "isodata")


def discovery_method_root(dataset: str, method: str, results_root: Path | str = "results") -> Path:
    if method not in DISCOVERY_METHODS:
        raise ValueError(f"unknown discovery method: {method}")
    return assert_formal_path(discovery_result_root(dataset, results_root) / "methods" / method)


def training_leaf_root(dataset: str, population: str, method: str, fold: str, seed: str, results_root: Path | str = "results") -> Path:
    if population not in TRAINING_POPULATIONS:
        raise ValueError(f"unknown training population: {population}")
    if method not in TRAINING_METHODS:
        raise ValueError(f"unknown training method: {method}")
    return assert_formal_path(training_result_root(dataset, results_root) / population / method / str(fold) / str(seed))


def paper_root(results_root: Path | str = "results") -> Path:
    return assert_formal_path(Path(results_root) / "paper")


def load_manifest(path: Path | str, *, dataset: str, stage: str, method: str | None = None, population: str | None = None) -> dict:
    path = assert_formal_path(path)
    if path.is_dir():
        path = path / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"formal leaf requires manifest.json: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("dataset") != dataset:
        raise ValueError(f"manifest dataset mismatch: expected={dataset} actual={payload.get('dataset')}")
    if payload.get("stage") != stage:
        raise ValueError(f"manifest stage mismatch: expected={stage} actual={payload.get('stage')}")
    if method is not None and payload.get("method") != method:
        raise ValueError(f"manifest method mismatch: expected={method} actual={payload.get('method')}")
    if population is not None and payload.get("population") != population:
        raise ValueError(f"manifest population mismatch: expected={population} actual={payload.get('population')}")
    if payload.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError(f"manifest protocol_version mismatch: {payload.get('protocol_version')}")
    return payload


def partition_manifest(**kwargs) -> dict:
    return result_manifest(protocol_version=PROTOCOL_VERSION, stage="partition", **kwargs)
