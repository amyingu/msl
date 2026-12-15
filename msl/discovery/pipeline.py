"""Formal discovery stage: prepared data to audited cluster artifacts."""
from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import torch

from msl.datasets.pipeline import reconstruct_clients
from msl.discovery.artifacts import build_client_encoders, build_fingerprints, discover, search_thresholds
from msl.discovery.robust import discover_sensor_groups
from msl.protocol import NUM_CLASSES, dataset_names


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


def run_robust_discovery(root: Path, datasets: tuple[str, ...], device: str = "auto") -> None:
    """Prepare assignments and encoders without complete-class pretraining fingerprints."""
    root = Path(root)
    if not datasets or set(datasets) - set(dataset_names()):
        raise ValueError("unsupported robust discovery dataset")
    for dataset in datasets:
        location = root / dataset
        if not _prepared(root, dataset):
            raise FileNotFoundError(f"prepared data is incomplete: {location}")
        partition = json.loads((location / "partition.json").read_text())
        payload = torch.load(location / "dataset.pt", map_location="cpu", weights_only=False)
        clients = reconstruct_clients(partition, payload)
        if dataset == "iemocap" and any("sequence_lengths" not in c for c in clients):
            raise ValueError("IEMOCAP discovery requires valid sequence lengths")
        if any(not len(c["labels"]) for c in clients):
            raise ValueError("empty clients cannot be scheduled, remove them before training")
        groups = discover_sensor_groups(clients, NUM_CLASSES[dataset])
        del clients, payload
        if any(not (location / "encoders" / f"{cid}.pt").is_file() for cid in groups):
            build_client_encoders(dataset, root, device=device, keep_existing=True)
        path = location / "discovery" / "assignments.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        previous = []
        if path.exists():
            with path.open(newline="", encoding="utf-8") as handle:
                previous = list(csv.DictReader(handle))
        rows = [r for r in previous if r["method"] != "robust"]
        rows.extend(dict(client_id=cid, method="robust", pred_cluster=str(group))
                    for cid, group in groups.items())
        if rows == previous:
            continue
        tmp = path.with_suffix(".csv.tmp")
        with tmp.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["client_id", "method", "pred_cluster"])
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(path)
