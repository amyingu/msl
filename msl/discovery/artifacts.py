"""Fingerprint build and clustering for the frozen method set."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from msl.device import resolve_device
from msl.discovery.clusterers import run_fixed_kmeans, run_gmm_bic
from msl.discovery.fingerprint import class_centroid_distance, standardize_fingerprints, write_fingerprint_csv
from msl.discovery.isodata import ISODATAParams
from msl.discovery.isodata import run_isodata
from msl.discovery.encoder_pretraining import PRETRAIN_CONFIGS, checkpoint_payload, latent_table, pretrain_client_encoder
from msl.discovery.isodata_selection import search_isodata_thresholds
from msl.protocol import DATASETS, FORMAL_METHODS, NUM_CLASSES
from msl.datasets.pipeline import reconstruct_clients


def artifact_dir(output_root: Path, dataset: str) -> Path:
    return Path(output_root) / dataset


def build_fingerprints(dataset: str, output_root: Path) -> Path:
    dest = artifact_dir(output_root, dataset)
    partition = json.loads((dest / "partition.json").read_text())
    payload = torch.load(dest / "dataset.pt", map_location="cpu", weights_only=False)
    clients = reconstruct_clients(partition, payload)
    device = resolve_device("auto")
    encoder_root = dest / "encoders"
    encoder_root.mkdir(parents=True, exist_ok=True)
    ids, rows = [], []
    cfg = PRETRAIN_CONFIGS[dataset]
    for index, client in enumerate(clients):
        encoder, _ = pretrain_client_encoder(dataset, client, index, device=device)
        torch.save(checkpoint_payload(dataset, client, encoder), encoder_root / f"{client['client_id']}.pt")
        z, labels = latent_table(encoder, client, cfg.batch_size, device=device)
        ids.append(client["client_id"])
        rows.append(class_centroid_distance(z, labels, NUM_CLASSES[dataset]))
    raw = np.stack(rows).astype(np.float32)
    standardized, _ = standardize_fingerprints(raw)
    fingerprint = dest / "fingerprint.csv"
    write_fingerprint_csv(fingerprint, ids, standardized, NUM_CLASSES[dataset])
    return fingerprint


def build_client_encoders(dataset: str, output_root: Path) -> Path:
    """Rebuild deterministic client encoders required by downstream training."""
    dest = artifact_dir(output_root, dataset)
    partition = json.loads((dest / "partition.json").read_text(encoding="utf-8"))
    payload = torch.load(dest / "dataset.pt", map_location="cpu", weights_only=False)
    clients = reconstruct_clients(partition, payload)
    device = resolve_device("auto")
    encoder_root = dest / "encoders"
    encoder_root.mkdir(parents=True, exist_ok=True)
    for index, client in enumerate(clients):
        encoder, _ = pretrain_client_encoder(dataset, client, index, device=device)
        torch.save(
            checkpoint_payload(dataset, client, encoder),
            encoder_root / f"{client['client_id']}.pt",
        )
    return encoder_root


def _read_fp(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])[1:]
        ids, rows = [], []
        for row in reader:
            ids.append(row["client_id"])
            rows.append([float(row[col]) for col in fields])
    return ids, np.asarray(rows, dtype=np.float32)


def search_thresholds(dataset: str, output_root: Path) -> dict:
    spec = DATASETS[dataset]
    dest = artifact_dir(output_root, dataset)
    ids, matrix = _read_fp(dest / "fingerprint.csv")
    return search_isodata_thresholds(
        dataset,
        matrix,
        ids,
        str(spec["unit"]),
    )


def _params(overlay: dict) -> ISODATAParams:
    return ISODATAParams(
        split_std_threshold=float(overlay["split_std_threshold"]),
        merge_center_distance_threshold=float(overlay["merge_center_distance_threshold"]),
        split_gamma=float(overlay["split_gamma"]),
    )


def discover(dataset: str, output_root: Path, overlay: dict) -> None:
    dest = artifact_dir(output_root, dataset)
    ids, matrix = _read_fp(dest / "fingerprint.csv")
    root = dest / "discovery"
    root.mkdir(parents=True, exist_ok=True)
    assignment_rows = []
    for method in FORMAL_METHODS:
        if method == "isodata":
            pred, _ = run_isodata(matrix, _params(overlay))
        elif method.startswith("kmeans_"):
            pred, _ = run_fixed_kmeans(matrix, int(method.split("_")[1]))
        elif method == "gmm_bic":
            pred, _ = run_gmm_bic(matrix)
        else:
            raise ValueError(method)
        assignment_rows.extend(
            {"client_id": cid, "method": method, "pred_cluster": int(label)}
            for cid, label in zip(ids, pred)
        )
    with (root / "assignments.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["client_id", "method", "pred_cluster"])
        writer.writeheader()
        writer.writerows(assignment_rows)
    (root / "isodata.json").write_text(json.dumps(overlay, indent=2) + "\n", encoding="utf-8")
