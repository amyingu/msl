"""Stage 2 orchestration for fingerprints and discovery."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from MSL.config.device import resolve_device
from MSL.config.paths import discovery_unit_root, partition_unit_root
from MSL.discovery import FORMAL_METHODS
from MSL.discovery.clustering.auto_kmeans import run_auto_kmeans
from MSL.discovery.clustering.gmm_bic import run_gmm_bic
from MSL.discovery.clustering.isodata import frozen_params_for_dataset, run_isodata
from MSL.discovery.clustering.kmeans import run_fixed_kmeans
from MSL.discovery.fingerprints import (
    class_centroid_distance,
    read_fingerprint_csv,
    standardize_fingerprints,
    write_fingerprint_csv,
)
from MSL.discovery.metrics import discovery_metrics
from MSL.discovery.pretrain import NUM_CLASSES, PRETRAIN_CONFIGS, checkpoint_payload, latent_table, load_client_payloads, pretrain_client_encoder
from MSL.discovery.visualization import pca_coordinates, save_after_clustering, save_before_clustering


def _read_partition_metadata(partition_root: Path) -> dict:
    path = partition_root / "dataset_partition.json"
    if not path.exists():
        raise FileNotFoundError(f"missing Stage-1 partition metadata: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def build_fingerprints(dataset: str, clients_per_modality: int, unit: str, results_root: str | Path) -> Path:
    partition_root = partition_unit_root(results_root, dataset, clients_per_modality, unit)
    metadata = _read_partition_metadata(partition_root)
    if int(metadata["num_classes"]) != int(NUM_CLASSES[dataset]):
        raise ValueError(f"num_classes mismatch for {dataset}: {metadata['num_classes']}")
    out_root = discovery_unit_root(results_root, dataset, clients_per_modality, unit)
    fp_root = out_root / "fingerprints"
    encoder_root = fp_root / "client_encoders"
    encoder_root.mkdir(parents=True, exist_ok=True)
    clients = load_client_payloads(partition_root)
    runtime_device = resolve_device("auto")
    print(f"Stage 2 fingerprint runtime device: {runtime_device}", flush=True)

    client_ids = []
    modality_labels = []
    modality_names = {}
    rows = []
    pretrain_summaries = []
    cfg = PRETRAIN_CONFIGS[dataset]
    for index, client in enumerate(clients):
        encoder, summary = pretrain_client_encoder(dataset, client, index, device=runtime_device)
        z, labels = latent_table(encoder, client, cfg.batch_size, device=runtime_device)
        fp = class_centroid_distance(z, labels, NUM_CLASSES[dataset])
        client_ids.append(str(client["client_id"]))
        modality_id = int(client["hidden_modality_id"])
        modality_labels.append(modality_id)
        modality_names[modality_id] = str(client["hidden_modality_name"])
        rows.append(fp)
        pretrain_summaries.append(summary)
        torch.save(checkpoint_payload(dataset, client, encoder), encoder_root / f"{client['client_id']}.pt")

    raw = np.stack(rows).astype(np.float32)
    standardized, scaler = standardize_fingerprints(raw)
    write_fingerprint_csv(fp_root / "raw.csv", client_ids, raw, NUM_CLASSES[dataset])
    write_fingerprint_csv(fp_root / "standardized.csv", client_ids, standardized, NUM_CLASSES[dataset])
    (fp_root / "standardization.json").write_text(json.dumps(scaler, indent=2), encoding="utf-8")
    coords = pca_coordinates(standardized)
    np.save(fp_root / "pca_coordinates.npy", coords.astype(np.float32))
    save_before_clustering(fp_root, coords, np.asarray(modality_labels, dtype=int), modality_names)
    (fp_root / "fingerprints.json").write_text(
        json.dumps(
            {
                "dataset": dataset,
                "unit": unit,
                "clients_per_modality": int(clients_per_modality),
                "fingerprint_type": "class_centroid_distance",
                "pretrain_epochs": 5,
                "partition_source": str(partition_root),
                "runtime_device": str(runtime_device),
                "num_clients": len(client_ids),
                "num_classes": NUM_CLASSES[dataset],
                "client_pretraining": pretrain_summaries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return fp_root


def _hidden_truth(partition_root: Path, client_ids: list[str]) -> np.ndarray:
    rows = {}
    for path in sorted((partition_root / "train_clients").glob("client_*.pt")):
        payload = torch.load(path, map_location="cpu")
        rows[str(payload["client_id"])] = int(payload["hidden_modality_id"])
    return np.asarray([rows[client_id] for client_id in client_ids], dtype=int)


def _run_method(dataset: str, method: str, x: np.ndarray) -> tuple[np.ndarray, dict]:
    if method == "isodata":
        return run_isodata(x, frozen_params_for_dataset(dataset))
    if method.startswith("kmeans_"):
        return run_fixed_kmeans(x, int(method.split("_", 1)[1]))
    if method == "auto_kmeans":
        return run_auto_kmeans(x)
    if method == "gmm_bic":
        return run_gmm_bic(x)
    raise ValueError(f"unknown formal discovery method: {method}")


def discover(dataset: str, clients_per_modality: int, unit: str, method: str, results_root: str | Path) -> Path:
    if method not in FORMAL_METHODS:
        raise ValueError(f"method must be one of {FORMAL_METHODS}")
    partition_root = partition_unit_root(results_root, dataset, clients_per_modality, unit)
    out_root = discovery_unit_root(results_root, dataset, clients_per_modality, unit)
    fp_root = out_root / "fingerprints"
    client_ids, x, _ = read_fingerprint_csv(fp_root / "standardized.csv")
    pred, method_meta = _run_method(dataset, method, x)
    truth = _hidden_truth(partition_root, client_ids)
    metrics = discovery_metrics(truth, pred)

    method_root = out_root / "methods" / method
    method_root.mkdir(parents=True, exist_ok=True)
    with (method_root / "assignments.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["client_id", "pred_cluster"])
        for client_id, label in zip(client_ids, pred):
            writer.writerow([client_id, int(label)])

    payload = {
        "dataset": dataset,
        "unit": unit,
        "clients_per_modality": int(clients_per_modality),
        "method": method,
        **metrics,
    }
    for key, value in method_meta.items():
        if key != "trace":
            payload[key] = value
    (method_root / "discovery.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    coords_path = fp_root / "pca_coordinates.npy"
    coords = np.load(coords_path) if coords_path.exists() else pca_coordinates(x)
    save_after_clustering(method_root, coords, pred, method)
    return method_root
