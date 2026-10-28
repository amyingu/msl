"""Formal discovery stage: prepared data to audited cluster artifacts."""
from __future__ import annotations

import shutil
from pathlib import Path

from msl.discovery.artifacts import build_fingerprints, discover, search_thresholds
from msl.protocol import dataset_names


def _prepared(root: Path, dataset: str) -> bool:
    location = root / dataset
    return all((location / relative).is_file() for relative in (
        "dataset.pt", "partition.json", "formal_modality.csv",
    ))


def _complete(root: Path, dataset: str) -> bool:
    location = root / dataset
    required = (
        "fingerprint.csv", "discovery/isodata.json", "discovery/assignments.csv", "discovery/metrics.csv",
    )
    if not _prepared(root, dataset) or not all((location / path).is_file() for path in required):
        return False
    return True


def run_discovery(root: Path, datasets: tuple[str, ...] | None = None) -> None:
    """Generate fresh fingerprints, selected ISODATA parameters, and assignments."""
    root = Path(root)
    for dataset in tuple(datasets or dataset_names()):
        if _complete(root, dataset):
            continue
        if not _prepared(root, dataset):
            raise FileNotFoundError(f"prepared data is incomplete: {root / dataset}")
        location = root / dataset
        for generated in (location / "encoders", location / "fingerprint.csv", location / "discovery"):
            if generated.exists():
                if generated.is_dir():
                    shutil.rmtree(generated)
                else:
                    generated.unlink()
        build_fingerprints(dataset, root)
        discover(dataset, root, search_thresholds(dataset, root))
        if not _complete(root, dataset):
            raise RuntimeError(f"incomplete discovery output: {location}")
