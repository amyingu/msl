"""Fingerprint build and clustering for the frozen method set."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from msl.device import resolve_device
from msl.discovery.clusterers import run_fixed_kmeans, run_gmm_bic
from msl.discovery.fingerprint import class_centroid_distance, standardize_fingerprints, write_fingerprint_csv
from msl.discovery.isodata import ISODATAParams
from msl.discovery.isodata import run_isodata
from msl.discovery.encoder_pretraining import PRETRAIN_CONFIGS, checkpoint_payload, latent_table, pretrain_client_encoder
from msl.discovery.isodata_selection import search_isodata_thresholds
from msl.protocol import DATASETS, FORMAL_METHODS, NUM_CLASSES
from msl.datasets.pipeline import read_true_modality, reconstruct_clients


def _discovery_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Audit a predicted partition; true labels never enter training."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    true_values, pred_values = sorted(np.unique(y_true)), sorted(np.unique(y_pred))
    contingency = np.zeros((len(pred_values), len(true_values)), dtype=int)
    pred_index = {value: index for index, value in enumerate(pred_values)}
    true_index = {value: index for index, value in enumerate(true_values)}
    for truth, prediction in zip(y_true, y_pred):
        contingency[pred_index[int(prediction)], true_index[int(truth)]] += 1
    row, column = linear_sum_assignment(-contingency)
    q_hat, true_q = len(pred_values), len(true_values)
    ari = float(adjusted_rand_score(y_true, y_pred))
    return {
        "q_hat": int(q_hat), "true_q": int(true_q), "q_correct": bool(q_hat == true_q),
        "ari": ari, "nmi": float(normalized_mutual_info_score(y_true, y_pred)),
        "hungarian_acc": float(contingency[row, column].sum() / max(1, len(y_true))),
        "exact_partition": bool(q_hat == true_q and np.isclose(ari, 1.0)),
        "cluster_sizes": {str(int(label)): int(np.sum(y_pred == label)) for label in pred_values},
    }


def artifact_dir(output_root: Path, dataset: str) -> Path:
    return Path(output_root) / dataset


def build_fingerprints(dataset: str, output_root: Path) -> Path:
    dest = artifact_dir(output_root, dataset)
    partition = json.loads((dest / "partition" / "partition.json").read_text())
    payload = torch.load(dest / "dataset.pt", map_location="cpu", weights_only=False)
    clients = reconstruct_clients(partition, payload)
    device = resolve_device("auto")
    fp_root = dest / "fingerprints"
    encoder_root = fp_root / "client_encoders"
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
    standardized, scaler = standardize_fingerprints(raw)
    write_fingerprint_csv(fp_root / "raw.csv", ids, raw, NUM_CLASSES[dataset])
    write_fingerprint_csv(fp_root / "standardized.csv", ids, standardized, NUM_CLASSES[dataset])
    (fp_root / "scaler.json").write_text(json.dumps(scaler, indent=2) + "\n")
    return fp_root


def build_client_encoders(dataset: str, output_root: Path) -> Path:
    """Rebuild deterministic client encoders required by downstream training."""
    dest = artifact_dir(output_root, dataset)
    partition = json.loads((dest / "partition" / "partition.json").read_text(encoding="utf-8"))
    payload = torch.load(dest / "dataset.pt", map_location="cpu", weights_only=False)
    clients = reconstruct_clients(partition, payload)
    device = resolve_device("auto")
    encoder_root = dest / "fingerprints" / "client_encoders"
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
    search_root = dest / "isodata_search"
    ids, matrix = _read_fp(dest / "fingerprints" / "standardized.csv")
    return search_isodata_thresholds(
        dataset,
        matrix,
        ids,
        str(spec["unit"]),
        output_root=search_root,
    )


def _params(overlay: dict) -> ISODATAParams:
    return ISODATAParams(
        split_std_threshold=float(overlay["split_std_threshold"]),
        merge_center_distance_threshold=float(overlay["merge_center_distance_threshold"]),
        split_gamma=float(overlay["split_gamma"]),
    )


def discover(dataset: str, output_root: Path, overlay: dict) -> None:
    dest = artifact_dir(output_root, dataset)
    ids, matrix = _read_fp(dest / "fingerprints" / "standardized.csv")
    truth = read_true_modality(dest / "partition" / "true-modality.csv")
    y_true = np.asarray([truth[cid][0] for cid in ids], dtype=int)
    root = dest / "clustering"
    root.mkdir(parents=True, exist_ok=True)
    assignment_rows = []
    metric_rows = []
    for method in FORMAL_METHODS:
        if method == "isodata":
            pred, meta = run_isodata(matrix, _params(overlay))
        elif method.startswith("kmeans_"):
            pred, meta = run_fixed_kmeans(matrix, int(method.split("_")[1]))
        elif method == "gmm_bic":
            pred, meta = run_gmm_bic(matrix)
        else:
            raise ValueError(method)
        metrics = _discovery_metrics(y_true, pred)
        assignment_rows.extend(
            {"client_id": cid, "method": method, "pred_cluster": int(label)}
            for cid, label in zip(ids, pred)
        )
        metric_rows.append(
            {
                "method": method,
                **metrics,
                "meta_json": json.dumps({k: v for k, v in meta.items() if k != "trace"}, default=str),
            }
        )
    with (root / "assignments.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["client_id", "method", "pred_cluster"])
        writer.writeheader()
        writer.writerows(assignment_rows)
    with (root / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metric_rows[0]))
        writer.writeheader()
        writer.writerows(metric_rows)
