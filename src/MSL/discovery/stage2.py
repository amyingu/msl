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
from MSL.discovery.pretrain import NUM_CLASSES, PRETRAIN_CONFIGS, checkpoint_payload, latent_table, pretrain_client_encoder
from MSL.discovery.visualization import pca_coordinates, save_after_clustering, save_before_clustering
from MSL.partition.runtime import read_true_modality, reconstruct_client_payloads


def _read_partition_metadata(partition_root: Path) -> dict:
    path = partition_root / "partition.json"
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
    fp_root.mkdir(parents=True, exist_ok=True)
    encoder_root = fp_root / "client_encoders"
    encoder_root.mkdir(parents=True, exist_ok=True)
    clients = reconstruct_client_payloads(partition_root, Path.cwd())
    runtime_device = resolve_device("auto")
    print(f"Stage 2 fingerprint runtime device: {runtime_device}", flush=True)

    client_ids = []
    rows = []
    pretrain_summaries = []
    cfg = PRETRAIN_CONFIGS[dataset]
    for index, client in enumerate(clients):
        encoder, summary = pretrain_client_encoder(dataset, client, index, device=runtime_device)
        torch.save(checkpoint_payload(dataset, client, encoder), encoder_root / f"{client['client_id']}.pt")
        z, labels = latent_table(encoder, client, cfg.batch_size, device=runtime_device)
        fp = class_centroid_distance(z, labels, NUM_CLASSES[dataset])
        client_ids.append(str(client["client_id"]))
        rows.append(fp)
        pretrain_summaries.append(summary)

    raw = np.stack(rows).astype(np.float32)
    standardized, scaler = standardize_fingerprints(raw)
    write_fingerprint_csv(fp_root / "raw.csv", client_ids, raw, NUM_CLASSES[dataset])
    write_fingerprint_csv(fp_root / "standardized.csv", client_ids, standardized, NUM_CLASSES[dataset])
    (fp_root / "standardization.json").write_text(json.dumps(scaler, indent=2), encoding="utf-8")
    coords = pca_coordinates(standardized)
    truth_path = partition_root / "true-modality.csv"
    if truth_path.exists():
        truth = read_true_modality(truth_path)
        modality_labels = np.asarray([truth[client_id][0] for client_id in client_ids], dtype=int)
        modality_names = {value[0]: value[1] for value in truth.values()}
        save_before_clustering(fp_root, coords, modality_labels, modality_names)
    else:
        save_before_clustering(fp_root, coords)
    return fp_root


def _hidden_truth(partition_root: Path, client_ids: list[str]) -> np.ndarray:
    rows = read_true_modality(partition_root / "true-modality.csv")
    return np.asarray([rows[client_id][0] for client_id in client_ids], dtype=int)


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
    method_root = out_root / "methods" / method
    method_root.mkdir(parents=True, exist_ok=True)
    with (method_root / "assignments.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["client_id", "pred_cluster"])
        for client_id, label in zip(client_ids, pred):
            writer.writerow([client_id, int(label)])
    coords = pca_coordinates(x)
    save_after_clustering(method_root, coords, pred, method)

    truth = _hidden_truth(partition_root, client_ids)
    metrics = discovery_metrics(truth, pred)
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
    return method_root
