"""Fingerprint build and clustering for the frozen method set."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from msl.device import resolve_device
from msl.discovery import FORMAL_METHODS, run_fixed_kmeans, run_gmm_bic, run_isodata
from msl.discovery.fingerprints import class_centroid_distance, standardize_fingerprints, write_fingerprint_csv
from msl.discovery.isodata import ISODATAParams, frozen_params_for_dataset
from msl.discovery.metrics import discovery_metrics
from msl.discovery.pretrain import PRETRAIN_CONFIGS, checkpoint_payload, latent_table, pretrain_client_encoder
from msl.discovery.search import search_isodata_thresholds
from msl.protocol import CLIENTS_PER_MODALITY, DATASETS, NUM_CLASSES
from msl.data.pipeline import read_true_modality, reconstruct_clients


def artifact_dir(output_root: Path, dataset: str) -> Path:
    return Path(output_root) / dataset / DATASETS[dataset]["unit"]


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
    (fp_root / "standardization.json").write_text(json.dumps(scaler, indent=2) + "\n")
    return fp_root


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
    if spec["search"]["units"] == "uci_five_repeats":
        selected = {
            **spec["isodata"],
            "selection": {"note": "frozen_five_repeat_silhouette_search"},
        }
        search_root.mkdir(parents=True, exist_ok=True)
        (search_root / "selected_config.json").write_text(json.dumps(selected, indent=2) + "\n")
        return selected
    ids, matrix = _read_fp(dest / "fingerprints" / "standardized.csv")
    truth = read_true_modality(dest / "partition" / "true-modality.csv")
    hidden = np.asarray([truth[cid][0] for cid in ids], dtype=int)
    return search_isodata_thresholds(
        dataset,
        [matrix],
        [hidden],
        CLIENTS_PER_MODALITY,
        [spec["unit"]],
        output_root=search_root,
        development_fraction=float(spec["search"]["development_fraction"]),
    )


def _params(dataset: str, overlay: dict | None) -> ISODATAParams:
    if overlay:
        return ISODATAParams(
            split_std_threshold=float(overlay["split_std_threshold"]),
            merge_center_distance_threshold=float(overlay["merge_center_distance_threshold"]),
            split_gamma=float(overlay["split_gamma"]),
        )
    return frozen_params_for_dataset(dataset)


def discover(dataset: str, output_root: Path, overlay: dict | None = None) -> None:
    dest = artifact_dir(output_root, dataset)
    ids, matrix = _read_fp(dest / "fingerprints" / "standardized.csv")
    truth = read_true_modality(dest / "partition" / "true-modality.csv")
    y_true = np.asarray([truth[cid][0] for cid in ids], dtype=int)
    root = dest / "discovery"
    root.mkdir(parents=True, exist_ok=True)
    for method in FORMAL_METHODS:
        if method == "isodata":
            pred, meta = run_isodata(matrix, _params(dataset, overlay or DATASETS[dataset]["isodata"]))
        elif method.startswith("kmeans_"):
            pred, meta = run_fixed_kmeans(matrix, int(method.split("_")[1]))
        elif method == "gmm_bic":
            pred, meta = run_gmm_bic(matrix)
        else:
            raise ValueError(method)
        metrics = discovery_metrics(y_true, pred)
        method_dir = root / method
        method_dir.mkdir(exist_ok=True)
        with (method_dir / "assignments.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["client_id", "pred_cluster"])
            writer.writeheader()
            writer.writerows({"client_id": cid, "pred_cluster": int(lab)} for cid, lab in zip(ids, pred))
        (method_dir / "metrics.json").write_text(json.dumps({"method": method, **metrics, "meta": {k: v for k, v in meta.items() if k != "trace"}}, indent=2, default=str) + "\n")
