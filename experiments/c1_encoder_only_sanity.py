# C1 encoder-only fingerprint separability and ISODATA sanity experiment.
import argparse
import csv
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from MSL.data import prepare_clients
from MSL.discovery import (
    _build_adaptive_diagnostics,
    _default_q_max,
    _run_adaptive_isodata_single,
    _select_consensus_run,
    adaptive_isodata,
    encoder_fingerprint,
    relabel_contiguous,
    standardize_features,
)
from MSL.evaluation import discovery_metrics
from MSL.models import create_client_encoder
from MSL.pretrain import _load_clients, _pretrain_client_encoder
from MSL.protocol import ADAPTIVE_ISODATA_PROTOCOL, DATASET_PROTOCOLS, FORMAL_CV_SEED
from MSL.utils import dataset_result_name, partition_signature, safe_result_component, select_device, set_seed
from experiments.common import (
    DATASET_MODALITY_NAMES,
    apply_experiment_overrides,
    build_experiment_config,
    fold_result_component,
    formal_run_grid,
    git_commit,
    seed_result_component,
    with_repeated_seed_split_signature,
)


FINGERPRINT_TYPE = "encoder_activation_mean_std"

SIMPLE_ISODATA_PARAMS = {
    "initial_clusters": 1,
    "max_iter": 20,
    "q_max": 8,
    "min_cluster_size": 2,
    "split_std_threshold": 0.8,
    "split_offset_factor": 0.5,
    "merge_center_distance_threshold": 0.75,
    "standardize": True,
    "init_rule": "global_mean_single_cluster",
    "split_rule": "largest_axis_std_above_threshold",
    "merge_rule": "nearest_center_pair_below_threshold",
    "stable_stop": True,
}


@dataclass(frozen=True)
class RunKey:
    dataset: str
    fold: int | None
    seed: int

    @property
    def fold_name(self) -> str:
        return fold_result_component(self.fold)

    @property
    def seed_name(self) -> str:
        return seed_result_component(self.seed)


class _NoPCAAdaptiveShim:
    def __init__(self, cfg: dict, seed: int):
        self.seeds = [int(v) for v in cfg["seeds"]]
        self.max_iter = int(cfg["max_iter"])
        self.pca_variance = 1.0
        self.variance_epsilon = float(cfg["variance_epsilon"])
        self.q_max = cfg["q_max"]
        self.min_cluster_size = cfg["min_cluster_size"]
        self.min_cluster_size_fraction = cfg["min_cluster_size_fraction"]
        self.bic_improvement_min = float(cfg["bic_improvement_min"])
        self.min_split_silhouette = float(cfg["min_split_silhouette"])
        self.silhouette_patience = int(cfg["silhouette_patience"])
        self.stability_min_ari = float(cfg["stability_min_ari"])
        self.split_kmeans_restarts = int(cfg["split_kmeans_restarts"])
        self.seed = int(seed)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, sort_keys=True)


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _dataset_cfg(dataset: str, fold: int | None, seed: int, device: str) -> dict:
    cfg = build_experiment_config(dataset_type=dataset, seed=seed, device=device)
    cfg = apply_experiment_overrides(cfg, fold=fold)
    if fold is None and DATASET_PROTOCOLS[str(dataset)]["fold_count"] is None:
        cfg = with_repeated_seed_split_signature(cfg, seed)
    cfg["fingerprint"] = {
        "type": FINGERPRINT_TYPE,
        "batch_size": int(cfg.get("fingerprint", {}).get("batch_size", 64)),
        "max_batches": cfg.get("fingerprint", {}).get("max_batches", 4),
    }
    return cfg


def _clients_dir_for_run(cfg: dict, output_root: Path) -> Path:
    dataset_name = safe_result_component(dataset_result_name(cfg))
    dataset_key = safe_result_component(cfg.get("dataset", {}).get("type", dataset_name))
    signature = partition_signature(
        DATASET_MODALITY_NAMES[dataset_key],
        int(cfg.get("partition", {}).get("clients_per_modality", 10)),
        cfg.get("dataset", {}).get("split_protocol"),
    )
    return output_root / "clients_cache" / dataset_name / safe_result_component(signature)


def _ensure_clients(cfg: dict, clients_dir: Path) -> Path:
    if (clients_dir / "train_clients").is_dir() and (clients_dir / "test_multimodal.pt").exists():
        return clients_dir
    run_cfg = dict(cfg)
    run_cfg["partition"] = {
        **dict(run_cfg.get("partition", {})),
        "output_dir": str(clients_dir),
        "auto_signature_dir": False,
    }
    prepare_clients(run_cfg, ROOT)
    return clients_dir


def build_encoder_only_fingerprints(clients, encoders: dict, cfg: dict, device: torch.device) -> np.ndarray:
    fp_cfg = cfg.get("fingerprint", {})
    rows = []
    expected_dim = None
    for client in clients:
        row = encoder_fingerprint(
            encoders[client.client_id],
            client.samples,
            client.sequence_lengths,
            int(fp_cfg.get("batch_size", 64)),
            fp_cfg.get("max_batches", 4),
            device,
        )
        if expected_dim is None:
            expected_dim = int(row.shape[0])
        if int(row.shape[0]) != expected_dim:
            raise ValueError("encoder-only fingerprint rows must have identical length before stacking.")
        rows.append(row.astype(np.float32))
    return np.stack(rows).astype(np.float32)


def _tail_zero_padding_check(fingerprints: np.ndarray) -> dict:
    arr = np.asarray(fingerprints, dtype=np.float32)
    last_nonzero = []
    for row in arr:
        nz = np.flatnonzero(np.abs(row) > 1e-12)
        last_nonzero.append(-1 if len(nz) == 0 else int(nz[-1]))
    varying_tail = len(set(last_nonzero)) > 1 and max(last_nonzero) < int(arr.shape[1]) - 1
    return {
        "status": "passed" if not varying_tail else "failed",
        "row_last_nonzero_index": last_nonzero,
        "detects_pad_feature_rows_tail_pattern": bool(varying_tail),
    }


def fingerprint_metadata(fingerprints: np.ndarray, cfg: dict, client_ids: list[str]) -> dict:
    arr = np.asarray(fingerprints)
    hidden_dim = int(cfg.get("encoder_hidden_dim", 128))
    same_length = arr.ndim == 2 and int(arr.shape[1]) == 2 * hidden_dim
    tail_check = _tail_zero_padding_check(arr)
    if not same_length:
        raise ValueError(f"Expected fingerprint dim 2D={2 * hidden_dim}, got shape {arr.shape}.")
    if tail_check["status"] != "passed":
        raise ValueError("Fingerprint matrix has a row-specific trailing zero pattern consistent with padding.")
    return {
        "fingerprint_type": FINGERPRINT_TYPE,
        "fixed_dim": True,
        "fingerprint_dim": int(arr.shape[1]),
        "encoder_hidden_dim": hidden_dim,
        "expected_dim_rule": "2 * encoder_hidden_dim",
        "uses_signal_statistics": False,
        "uses_padding": False,
        "uses_input_dimension_hint": False,
        "uses_channel_count": False,
        "uses_hidden_modality_id": False,
        "uses_hidden_modality_name": False,
        "uses_true_Q": False,
        "uses_modality_name": False,
        "client_count": int(arr.shape[0]),
        "client_ids": [str(value) for value in client_ids],
        "sanity_checks": {
            "all_rows_equal_length": bool(same_length),
            "no_pad_feature_rows_tail_pattern": tail_check,
            "construction_forbidden_fields": {
                "hidden_modality_id": "not_read",
                "hidden_modality_name": "not_read",
                "true_Q": "not_read",
            },
        },
    }


def create_fingerprint_artifact(key: RunKey, cfg: dict, output_root: Path, device: torch.device) -> Path:
    fp_dir = output_root / "fingerprints" / key.dataset / key.fold_name / key.seed_name
    fp_path = fp_dir / "fingerprints.npz"
    meta_path = fp_dir / "fingerprint_meta.json"
    if fp_path.exists() and meta_path.exists():
        return fp_path
    if fp_path.exists() or meta_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing fingerprint artifact under {fp_dir}")

    clients_dir = _ensure_clients(cfg, _clients_dir_for_run(cfg, output_root))
    clients = _load_clients(clients_dir)
    encoders = {}
    pretrain_metrics = {}
    encoder_dir = fp_dir / "pretrained_encoders"
    encoder_dir.mkdir(parents=True, exist_ok=True)
    for client in clients:
        checkpoint_path = encoder_dir / f"{client.client_id}_encoder.pt"
        if checkpoint_path.exists():
            encoder = _load_cached_encoder(checkpoint_path, client, cfg, device)
            metrics = {"status": "loaded_cached_encoder", "checkpoint": str(checkpoint_path)}
        else:
            encoder, metrics = _pretrain_client_encoder(client, cfg, device)
            torch.save(
                {
                    "client_id": client.client_id,
                    "encoder_type": client.encoder_type,
                    "input_shape": [int(v) for v in client.input_shape],
                    "hidden_dim": int(cfg.get("encoder_hidden_dim", 128)),
                    "state_dict": encoder.cpu().state_dict(),
                },
                checkpoint_path,
            )
            encoder.to(device)
        encoders[client.client_id] = encoder
        pretrain_metrics[client.client_id] = metrics

    fingerprints = build_encoder_only_fingerprints(clients, encoders, cfg, device)
    client_ids = [client.client_id for client in clients]
    np.savez_compressed(fp_path, fingerprints=fingerprints, client_ids=np.asarray(client_ids))
    meta = fingerprint_metadata(fingerprints, cfg, client_ids)
    meta.update(
        {
            "dataset": key.dataset,
            "fold": key.fold,
            "seed": int(key.seed),
            "clients_dir": str(clients_dir),
            "pretrain_metrics": pretrain_metrics,
            "common_preprocessing": {"standardization": "StandardScaler-equivalent z-score for all clustering methods"},
            "git_commit": git_commit(ROOT),
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
    )
    _write_json(meta_path, meta)
    return fp_path


def _load_cached_encoder(path: Path, client, cfg: dict, device: torch.device):
    payload = torch.load(path, map_location="cpu")
    if str(payload.get("client_id")) != str(client.client_id):
        raise ValueError(f"Cached encoder client_id mismatch in {path}")
    if int(payload.get("hidden_dim", cfg.get("encoder_hidden_dim", 128))) != int(cfg.get("encoder_hidden_dim", 128)):
        raise ValueError(f"Cached encoder hidden_dim mismatch in {path}")
    encoder = create_client_encoder(cfg, input_shape=client.input_shape, encoder_type=client.encoder_type)
    encoder.load_state_dict(payload["state_dict"])
    encoder.to(device)
    encoder.eval()
    return encoder


def load_fingerprint_artifact(path: Path) -> tuple[np.ndarray, list[str], dict]:
    data = np.load(path, allow_pickle=False)
    fingerprints = np.asarray(data["fingerprints"], dtype=np.float32)
    client_ids = [str(value) for value in data["client_ids"].tolist()]
    meta_path = path.with_name("fingerprint_meta.json")
    with meta_path.open("r", encoding="utf-8") as handle:
        meta = json.load(handle)
    if meta.get("fingerprint_type") != FINGERPRINT_TYPE:
        raise ValueError(f"Unexpected fingerprint_type in {meta_path}: {meta.get('fingerprint_type')!r}")
    return fingerprints, client_ids, meta


def _load_true_labels_for_evaluation(cfg: dict, output_root: Path) -> tuple[np.ndarray, int]:
    clients = _load_clients(_clients_dir_for_run(cfg, output_root))
    true = np.asarray([int(client.hidden_modality_id) for client in clients], dtype=int)
    return true, int(len(np.unique(true)))


def _true_q_from_protocol(dataset: str) -> int:
    return int(len(DATASET_MODALITY_NAMES[safe_result_component(dataset)]))


def run_kmeans_q(fingerprints: np.ndarray, true_q: int, seed: int) -> tuple[np.ndarray, dict]:
    x = standardize_features(fingerprints)
    labels = KMeans(n_clusters=int(true_q), random_state=int(seed), n_init=10).fit_predict(x).astype(int)
    return labels, {
        "method": "kmeans_q",
        "selection_metric": "fixed_true_Q_for_separability_diagnostic",
        "uses_true_Q_as_K": True,
        "uses_true_labels": False,
        "standardize": True,
        "selected_k": int(true_q),
        "selected_Q_hat": int(len(np.unique(labels))),
    }


def run_simple_isodata(fingerprints: np.ndarray, seed: int, params: dict | None = None) -> tuple[np.ndarray, dict]:
    del seed
    params = dict(SIMPLE_ISODATA_PARAMS if params is None else params)
    x = standardize_features(fingerprints) if bool(params["standardize"]) else np.asarray(fingerprints, dtype=np.float32)
    labels = np.zeros(int(x.shape[0]), dtype=int)
    history = []
    convergence_reason = "max_iter"
    for iteration in range(1, int(params["max_iter"]) + 1):
        before = labels.copy()
        labels = _nearest_center_labels(x, labels)
        labels = _repair_small_clusters(x, labels, int(params["min_cluster_size"]))
        split_result = _simple_split_once(x, labels, params)
        if split_result is not None:
            labels = split_result
            labels = _nearest_center_labels(x, labels)
        merge_result = _simple_merge_once(x, labels, params)
        if merge_result is not None:
            labels = merge_result
            labels = _nearest_center_labels(x, labels)
        labels = relabel_contiguous(labels)
        history.append({"iteration": iteration, "Q_hat": int(len(np.unique(labels)))})
        if np.array_equal(labels, before):
            convergence_reason = "stable_assignment"
            break
    labels = relabel_contiguous(labels)
    metadata = {
        "method": "simple_isodata",
        "uses_true_Q": False,
        "uses_true_labels": False,
        "uses_hidden_modality_label": False,
        "uses_ari_nmi_selection": False,
        "uses_multi_seed_consensus": False,
        "uses_custom_bic_ranking": False,
        "parameters": params,
        "estimated_Q_hat": int(len(np.unique(labels))),
        "convergence_reason": convergence_reason,
        "history": history,
    }
    return labels.astype(int), metadata


def _nearest_center_labels(x: np.ndarray, labels: np.ndarray) -> np.ndarray:
    labels = relabel_contiguous(labels)
    centers = np.stack([x[labels == cluster_id].mean(axis=0) for cluster_id in sorted(np.unique(labels))])
    distances = np.linalg.norm(x[:, None, :] - centers[None, :, :], axis=-1)
    return distances.argmin(axis=1).astype(int)


def _repair_small_clusters(x: np.ndarray, labels: np.ndarray, min_size: int) -> np.ndarray:
    labels = relabel_contiguous(labels)
    while True:
        counts = np.bincount(labels)
        small = [int(idx) for idx, count in enumerate(counts) if 0 < int(count) < int(min_size)]
        if not small or len(counts) <= 1:
            return relabel_contiguous(labels)
        cluster_id = small[0]
        keep = [idx for idx in range(len(counts)) if idx != cluster_id and counts[idx] > 0]
        centers = {idx: x[labels == idx].mean(axis=0) for idx in keep}
        source_center = x[labels == cluster_id].mean(axis=0)
        target = min(keep, key=lambda idx: float(np.linalg.norm(source_center - centers[idx])))
        labels[labels == cluster_id] = target
        labels = relabel_contiguous(labels)


def _simple_split_once(x: np.ndarray, labels: np.ndarray, params: dict) -> np.ndarray | None:
    labels = relabel_contiguous(labels)
    if len(np.unique(labels)) >= int(params["q_max"]):
        return None
    best = None
    for cluster_id in sorted(np.unique(labels)):
        idx = np.where(labels == cluster_id)[0]
        if len(idx) < int(params["min_cluster_size"]) * 2:
            continue
        members = x[idx]
        std = members.std(axis=0)
        axis = int(np.argmax(std))
        max_std = float(std[axis])
        if max_std <= float(params["split_std_threshold"]):
            continue
        if best is None or max_std > best[0]:
            best = (max_std, int(cluster_id), axis)
    if best is None:
        return None
    _, cluster_id, axis = best
    out = labels.copy()
    idx = np.where(labels == cluster_id)[0]
    center_value = float(x[idx, axis].mean())
    next_id = int(labels.max()) + 1
    out[idx[x[idx, axis] > center_value]] = next_id
    sizes = np.bincount(relabel_contiguous(out), minlength=len(np.unique(out)))
    if np.any(sizes < int(params["min_cluster_size"])):
        return None
    return relabel_contiguous(out)


def _simple_merge_once(x: np.ndarray, labels: np.ndarray, params: dict) -> np.ndarray | None:
    labels = relabel_contiguous(labels)
    clusters = sorted(np.unique(labels))
    if len(clusters) <= 1:
        return None
    centers = {int(cluster_id): x[labels == cluster_id].mean(axis=0) for cluster_id in clusters}
    best = None
    for i, first in enumerate(clusters):
        for second in clusters[i + 1 :]:
            distance = float(np.linalg.norm(centers[int(first)] - centers[int(second)]))
            if distance <= float(params["merge_center_distance_threshold"]):
                if best is None or distance < best[0]:
                    best = (distance, int(first), int(second))
    if best is None:
        return None
    _, first, second = best
    out = labels.copy()
    out[out == second] = first
    return relabel_contiguous(out)


def run_adaptive_without_pca(fingerprints: np.ndarray, seed: int, adaptive_cfg: dict) -> tuple[np.ndarray, dict]:
    raw = np.asarray(fingerprints, dtype=np.float32)
    std = raw.std(axis=0)
    keep = std > float(adaptive_cfg.get("variance_epsilon", 1e-8))
    if not np.any(keep):
        keep[np.argmax(std)] = True
    x = standardize_features(raw[:, keep])
    n = int(x.shape[0])
    min_size = adaptive_cfg.get("min_cluster_size")
    if min_size is None:
        fraction = adaptive_cfg.get("min_cluster_size_fraction")
        min_size = 2 if fraction is None else max(2, int(np.ceil(n * float(fraction))))
    min_size = max(1, min(int(min_size), n))
    q_max = adaptive_cfg.get("q_max")
    q_max = _default_q_max(n) if q_max is None else int(q_max)
    q_max = max(1, min(q_max, n // max(1, min_size)))
    seeds = [int(value) for value in adaptive_cfg.get("seeds", [seed])]
    runs = [
        _run_adaptive_isodata_single(
            x,
            seed=int(run_seed),
            max_iter=int(adaptive_cfg.get("max_iter", 20)),
            q_max=q_max,
            min_cluster_size=min_size,
            bic_improvement_min=float(adaptive_cfg.get("bic_improvement_min", 0.0)),
            min_split_silhouette=float(adaptive_cfg.get("min_split_silhouette", 0.25)),
            silhouette_patience=int(adaptive_cfg.get("silhouette_patience", 2)),
            split_kmeans_restarts=int(adaptive_cfg.get("split_kmeans_restarts", 50)),
        )
        for run_seed in seeds
    ]
    labels, selection = _select_consensus_run(runs)
    preprocessing = {
        "raw_dim": int(raw.shape[1]),
        "removed_near_zero_variance_dims": int(raw.shape[1] - int(np.sum(keep))),
        "pca_enabled": False,
        "pca_dim": None,
        "explained_variance_ratio": [],
        "explained_variance_sum": None,
        "clustering_space_shape": [int(v) for v in x.shape],
        "variance_epsilon": float(adaptive_cfg.get("variance_epsilon", 1e-8)),
    }
    shim = _NoPCAAdaptiveShim({**ADAPTIVE_ISODATA_PROTOCOL, **adaptive_cfg}, seed)
    diagnostics = _build_adaptive_diagnostics(x, labels, runs, selection, preprocessing, q_max, min_size, shim)
    diagnostics["algorithm_config"]["pca_enabled"] = False
    return labels.astype(int), diagnostics


def run_method(method: str, fingerprints: np.ndarray, true_q: int, seed: int, adaptive_cfg: dict):
    if method == "kmeans_q":
        return run_kmeans_q(fingerprints, true_q, seed)
    if method == "simple_isodata":
        return run_simple_isodata(fingerprints, seed)
    if method == "adaptive_isodata":
        labels, diagnostics = adaptive_isodata(fingerprints, seed=seed, **adaptive_cfg)
        diagnostics["algorithm_config"]["pca_enabled"] = True
        return labels, diagnostics
    if method == "adaptive_isodata_no_pca_diagnostic":
        return run_adaptive_without_pca(fingerprints, seed, adaptive_cfg)
    raise ValueError(f"Unknown method: {method}")


def write_run_result(
    key: RunKey,
    method: str,
    output_root: Path,
    fingerprint_path: Path,
    fingerprints: np.ndarray,
    client_ids: list[str],
    true: np.ndarray,
    pred: np.ndarray,
    method_metadata: dict,
) -> dict:
    metrics = discovery_metrics(true, pred)
    run_dir = output_root / "runs" / key.dataset / key.fold_name / key.seed_name / method
    result_path = run_dir / "discovery_result.json"
    if result_path.exists():
        with result_path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    if run_dir.exists():
        raise FileExistsError(f"Refusing to overwrite incomplete existing run output: {run_dir}")
    _write_csv(
        run_dir / "pred_cluster.csv",
        [{"client_id": client_id, "pred_cluster": int(label)} for client_id, label in zip(client_ids, pred)],
        ["client_id", "pred_cluster"],
    )
    record = {
        "dataset": key.dataset,
        "fold": key.fold,
        "seed": int(key.seed),
        "method": method,
        "fingerprint_artifact": str(fingerprint_path),
        "fingerprint_artifact_sha256": _file_sha256(fingerprint_path),
        "same_fingerprint_artifact_as_other_methods": True,
        "common_standardization": True,
        "M": int(metrics["true_Q"]),
        "true_Q": int(metrics["true_Q"]),
        "Q_hat": int(metrics["estimated_Q"]),
        "estimated_Q": int(metrics["estimated_Q"]),
        "Q_hat_equals_Q": bool(metrics["estimated_Q"] == metrics["true_Q"]),
        "ARI": float(metrics["ARI"]),
        "NMI": float(metrics["NMI"]),
        "ACC": float(metrics["ACC"]),
        "hungarian_ACC": float(metrics["hungarian_ACC"]),
        "abs_Q_error": int(metrics["abs_Q_error"]),
        "cluster_sizes": {str(int(label)): int((pred == label).sum()) for label in sorted(np.unique(pred))},
        "method_metadata": method_metadata,
        "diagnostics": metrics,
        "status": "success",
    }
    if method == "adaptive_isodata":
        record["adaptive_pca"] = method_metadata.get("preprocessing", {})
    _write_json(result_path, record)
    return record


def _file_sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def aggregate(records: list[dict]) -> dict:
    summary = {}
    for dataset in sorted({row["dataset"] for row in records}):
        for method in sorted({row["method"] for row in records if row["dataset"] == dataset}):
            rows = [row for row in records if row["dataset"] == dataset and row["method"] == method and row["status"] == "success"]
            if not rows:
                continue
            key = f"{dataset}_{method}"
            summary[key] = {
                "dataset": dataset,
                "method": method,
                "count": int(len(rows)),
                "Q_hat_values": [int(row["Q_hat"]) for row in rows],
                "Q_hat_equals_Q_rate": float(np.mean([bool(row["Q_hat_equals_Q"]) for row in rows])),
                "ARI_mean": float(np.mean([float(row["ARI"]) for row in rows])),
                "ARI_std": float(np.std([float(row["ARI"]) for row in rows], ddof=0)),
                "NMI_mean": float(np.mean([float(row["NMI"]) for row in rows])),
                "NMI_std": float(np.std([float(row["NMI"]) for row in rows], ddof=0)),
                "hungarian_ACC_mean": float(np.mean([float(row["hungarian_ACC"]) for row in rows])),
                "hungarian_ACC_std": float(np.std([float(row["hungarian_ACC"]) for row in rows], ddof=0)),
                "abs_Q_error_mean": float(np.mean([int(row["abs_Q_error"]) for row in rows])),
            }
    return summary


def _write_aggregates(output_root: Path, records: list[dict]) -> None:
    records = _collect_records_from_disk(output_root, records)
    aggregate_dir = output_root / "aggregated"
    _write_json(aggregate_dir / "records.json", {"records": records})
    fields = [
        "dataset",
        "fold",
        "seed",
        "method",
        "true_Q",
        "Q_hat",
        "Q_hat_equals_Q",
        "ARI",
        "NMI",
        "hungarian_ACC",
        "abs_Q_error",
        "status",
        "fingerprint_artifact",
    ]
    _write_csv(aggregate_dir / "records.csv", [{key: row.get(key) for key in fields} for row in records], fields)
    summary = aggregate(records)
    _write_json(aggregate_dir / "summary.json", summary)
    summary_fields = [
        "dataset",
        "method",
        "count",
        "Q_hat_values",
        "Q_hat_equals_Q_rate",
        "ARI_mean",
        "ARI_std",
        "NMI_mean",
        "NMI_std",
        "hungarian_ACC_mean",
        "hungarian_ACC_std",
        "abs_Q_error_mean",
    ]
    _write_csv(aggregate_dir / "summary.csv", [{key: row.get(key) for key in summary_fields} for row in summary.values()], summary_fields)


def _collect_records_from_disk(output_root: Path, fallback_records: list[dict] | None = None) -> list[dict]:
    records = []
    seen = set()
    for path in sorted((output_root / "runs").glob("*/*/*/*/discovery_result.json")):
        try:
            with path.open("r", encoding="utf-8") as handle:
                row = json.load(handle)
        except (OSError, json.JSONDecodeError):
            continue
        key = (row.get("dataset"), row.get("fold"), row.get("seed"), row.get("method"))
        seen.add(key)
        records.append(row)
    for row in fallback_records or []:
        key = (row.get("dataset"), row.get("fold"), row.get("seed"), row.get("method"))
        if key not in seen:
            records.append(row)
    return records


def verify_outputs(output_root: Path) -> dict:
    methods = ["kmeans_q", "simple_isodata", "adaptive_isodata", "adaptive_isodata_no_pca_diagnostic"]
    checks = []
    missing_fingerprints = []
    missing_results = []
    fingerprint_failures = []
    run_failures = []
    artifact_by_run = {}
    for dataset in DATASET_PROTOCOLS:
        for fold, seed in formal_run_grid(dataset):
            key = RunKey(dataset=str(dataset), fold=fold, seed=int(seed))
            fp_path = output_root / "fingerprints" / key.dataset / key.fold_name / key.seed_name / "fingerprints.npz"
            meta_path = fp_path.with_name("fingerprint_meta.json")
            if not fp_path.exists() or not meta_path.exists():
                missing_fingerprints.append(str(fp_path))
            else:
                try:
                    fingerprints, _, meta = load_fingerprint_artifact(fp_path)
                    expected_dim = 2 * int(meta["encoder_hidden_dim"])
                    if int(fingerprints.shape[1]) != expected_dim:
                        fingerprint_failures.append(f"{fp_path}: expected dim {expected_dim}, got {fingerprints.shape[1]}")
                    for field, expected in {
                        "fixed_dim": True,
                        "uses_signal_statistics": False,
                        "uses_padding": False,
                        "uses_input_dimension_hint": False,
                        "uses_hidden_modality_id": False,
                        "uses_true_Q": False,
                        "uses_modality_name": False,
                    }.items():
                        if meta.get(field) is not expected:
                            fingerprint_failures.append(f"{meta_path}: {field}={meta.get(field)!r}, expected {expected!r}")
                    tail_status = meta.get("sanity_checks", {}).get("no_pad_feature_rows_tail_pattern", {}).get("status")
                    if tail_status != "passed":
                        fingerprint_failures.append(f"{meta_path}: no_pad_feature_rows_tail_pattern status={tail_status!r}")
                except Exception as exc:
                    fingerprint_failures.append(f"{fp_path}: {type(exc).__name__}: {exc}")
            for method in methods:
                result_path = (
                    output_root
                    / "runs"
                    / key.dataset
                    / key.fold_name
                    / key.seed_name
                    / method
                    / "discovery_result.json"
                )
                if not result_path.exists():
                    missing_results.append(str(result_path))
                    continue
                with result_path.open("r", encoding="utf-8") as handle:
                    result = json.load(handle)
                artifact_by_run.setdefault((key.dataset, key.fold_name, key.seed_name), set()).add(
                    str(result.get("fingerprint_artifact"))
                )
                if result.get("status") != "success":
                    run_failures.append(f"{result_path}: status={result.get('status')!r}")
                if result.get("common_standardization") is not True:
                    run_failures.append(f"{result_path}: common_standardization is not true")
                if method == "kmeans_q" and result.get("method_metadata", {}).get("uses_true_Q_as_K") is not True:
                    run_failures.append(f"{result_path}: kmeans_q metadata missing uses_true_Q_as_K")
                if method == "simple_isodata":
                    params = result.get("method_metadata", {}).get("parameters")
                    if params != SIMPLE_ISODATA_PARAMS:
                        run_failures.append(f"{result_path}: simple_isodata parameters differ from frozen global params")
                if method == "adaptive_isodata":
                    preprocessing = result.get("method_metadata", {}).get("preprocessing", {})
                    if "pca_dim" not in preprocessing:
                        run_failures.append(f"{result_path}: adaptive_isodata missing PCA preprocessing metadata")
                if method == "adaptive_isodata_no_pca_diagnostic":
                    preprocessing = result.get("method_metadata", {}).get("preprocessing", {})
                    if preprocessing.get("pca_enabled") is not False:
                        run_failures.append(f"{result_path}: no-PCA diagnostic missing pca_enabled=false")
    shared_artifact_failures = [
        f"{dataset}/{fold}/{seed}: methods used {sorted(paths)}"
        for (dataset, fold, seed), paths in sorted(artifact_by_run.items())
        if len(paths) != 1
    ]
    aggregate_files = ["records.csv", "records.json", "summary.csv", "summary.json"]
    missing_aggregates = [
        str(output_root / "aggregated" / name)
        for name in aggregate_files
        if not (output_root / "aggregated" / name).exists()
    ]
    records = _collect_records_from_disk(output_root)
    expected_runs = sum(1 for dataset in DATASET_PROTOCOLS for _ in formal_run_grid(dataset))
    checks.extend(
        [
            {"name": "expected_fingerprint_artifacts", "passed": len(missing_fingerprints) == 0, "expected": expected_runs, "actual": expected_runs - len(missing_fingerprints)},
            {"name": "expected_method_results", "passed": len(missing_results) == 0, "expected": expected_runs * len(methods), "actual": len(records)},
            {"name": "fingerprint_contract", "passed": len(fingerprint_failures) == 0, "failures": fingerprint_failures},
            {"name": "run_metadata_contract", "passed": len(run_failures) == 0, "failures": run_failures},
            {"name": "same_fingerprint_artifact_per_run", "passed": len(shared_artifact_failures) == 0, "failures": shared_artifact_failures},
            {"name": "aggregate_files_present", "passed": len(missing_aggregates) == 0, "failures": missing_aggregates},
        ]
    )
    report = {
        "status": "passed" if all(check["passed"] for check in checks) else "failed",
        "expected_formal_runs": int(expected_runs),
        "expected_method_results": int(expected_runs * len(methods)),
        "actual_method_results": int(len(records)),
        "expected_fingerprint_artifacts": int(expected_runs),
        "actual_fingerprint_artifacts": int(expected_runs - len(missing_fingerprints)),
        "missing_fingerprints": missing_fingerprints,
        "missing_results": missing_results,
        "checks": checks,
    }
    _write_json(output_root / "aggregated" / "verification.json", report)
    return report


def run_one(key: RunKey, output_root: Path, device: torch.device, include_no_pca: bool) -> list[dict]:
    cfg = _dataset_cfg(key.dataset, key.fold, key.seed, str(device))
    set_seed(int(key.seed))
    fp_path = create_fingerprint_artifact(key, cfg, output_root, device)
    fingerprints, client_ids, _ = load_fingerprint_artifact(fp_path)
    true_q = _true_q_from_protocol(key.dataset)
    methods = ["kmeans_q", "simple_isodata", "adaptive_isodata"]
    if include_no_pca:
        methods.append("adaptive_isodata_no_pca_diagnostic")
    predictions = []
    records = []
    adaptive_cfg = {**ADAPTIVE_ISODATA_PROTOCOL, **dict(cfg.get("cluster", {}).get("adaptive", {}))}
    for method in methods:
        pred, method_metadata = run_method(method, fingerprints, true_q, int(key.seed), adaptive_cfg)
        predictions.append((method, np.asarray(pred, dtype=int), method_metadata))
    true, observed_true_q = _load_true_labels_for_evaluation(cfg, output_root)
    if int(observed_true_q) != int(true_q):
        raise ValueError(f"Protocol true_Q={true_q} does not match observed true_Q={observed_true_q}.")
    for method, pred, method_metadata in predictions:
        records.append(
            write_run_result(
                key,
                method,
                output_root,
                fp_path,
                fingerprints,
                client_ids,
                true,
                np.asarray(pred, dtype=int),
                method_metadata,
            )
        )
    return records


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run C1 encoder-only fingerprint separability and ISODATA sanity experiment.")
    parser.add_argument("--results-root", default="results/c1_encoder_only_sanity")
    parser.add_argument("--datasets", nargs="+", choices=tuple(DATASET_PROTOCOLS), default=list(DATASET_PROTOCOLS))
    parser.add_argument("--folds", nargs="+", type=int)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--include-no-pca-diagnostic", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--cuda-preflight-only", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    output_root = Path(args.results_root)
    if not output_root.is_absolute():
        output_root = ROOT / output_root
    output_root.mkdir(parents=True, exist_ok=True)
    if args.cuda_preflight_only:
        print(f"torch.cuda.is_available={torch.cuda.is_available()}")
        print(f"torch.cuda.device_count={torch.cuda.device_count()}")
        if torch.cuda.is_available():
            for index in range(torch.cuda.device_count()):
                print(f"cuda:{index} {torch.cuda.get_device_name(index)}")
        else:
            raise SystemExit(1)
        return
    if args.aggregate_only:
        _write_aggregates(output_root, [])
        print(f"C1 encoder-only sanity aggregate refreshed: output={output_root}")
        return
    if args.verify_only:
        report = verify_outputs(output_root)
        print(
            "C1 encoder-only sanity verification "
            f"status={report['status']} "
            f"results={report['actual_method_results']}/{report['expected_method_results']} "
            f"fingerprints={report['actual_fingerprint_artifacts']}/{report['expected_fingerprint_artifacts']}"
        )
        if report["status"] != "passed":
            raise SystemExit(1)
        return
    device = select_device(args.device)
    records = []
    for dataset in args.datasets:
        grid = formal_run_grid(dataset, seeds=args.seeds)
        if args.folds is not None:
            wanted_folds = {int(fold) for fold in args.folds}
            grid = [(fold, seed) for fold, seed in grid if fold is not None and int(fold) in wanted_folds]
            if not grid:
                raise ValueError(f"No formal runs selected for dataset={dataset!r} and folds={sorted(wanted_folds)}.")
        for fold, seed in grid:
            key = RunKey(dataset=str(dataset), fold=fold, seed=int(seed))
            records.extend(run_one(key, output_root, device, bool(args.include_no_pca_diagnostic)))
            _write_aggregates(output_root, records)
            print(f"finished dataset={key.dataset} fold={key.fold_name} seed={key.seed_name}")
    _write_aggregates(output_root, records)
    print(f"C1 encoder-only sanity finished: records={len(records)} output={output_root}")


if __name__ == "__main__":
    main()
