"""Formal discovery stage: prepared data to audited cluster artifacts."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from msl.discovery.artifacts import build_fingerprints, discover, search_thresholds
from msl.protocol import dataset_names


def _prepared(root: Path, dataset: str) -> bool:
    location = root / dataset
    return all((location / relative).is_file() for relative in (
        "dataset.pt", "partition/partition.json", "partition/true-modality.csv",
    ))


def _complete(root: Path, dataset: str) -> bool:
    location = root / dataset
    required = (
        "fingerprints/standardized.csv", "isodata_search/candidates.csv",
        "isodata_search/selection.json", "clustering/assignments.csv", "clustering/metrics.csv",
    )
    if not _prepared(root, dataset) or not all((location / path).is_file() for path in required):
        return False
    try:
        selected = json.loads((location / "isodata_search/selection.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return all(selected.get(key) == value for key, value in (
        ("transductive_unsupervised_calibration", True),
        ("development_fraction", 1.0),
        ("hidden_modality_used_for_selection", False),
        ("true_q_used_for_selection", False),
    ))


def run_discovery(root: Path, datasets: tuple[str, ...] | None = None) -> None:
    """Generate fresh fingerprints, ISODATA selection, comparisons, and audit CSVs."""
    root = Path(root)
    for dataset in tuple(datasets or dataset_names()):
        if _complete(root, dataset):
            continue
        if not _prepared(root, dataset):
            raise FileNotFoundError(f"prepared data is incomplete: {root / dataset}")
        location = root / dataset
        for generated in (location / "fingerprints", location / "isodata_search", location / "clustering"):
            if generated.exists():
                shutil.rmtree(generated)
        build_fingerprints(dataset, root)
        discover(dataset, root, search_thresholds(dataset, root))
        if not _complete(root, dataset):
            raise RuntimeError(f"incomplete discovery output: {location}")
