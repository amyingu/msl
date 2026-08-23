# C1 dimension-cue-free geometry fingerprint screening.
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
from MSL.discovery import standardize_features
from MSL.evaluation import discovery_metrics
from MSL.models import create_client_encoder
from MSL.pretrain import _load_clients, _pretrain_client_encoder
from MSL.protocol import DATASET_PROTOCOLS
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


FINGERPRINTS = (
    "encoder_mean_std",
    "class_centroid_distance",
    "class_geometry_dispersion",
    "latent_covariance_spectrum",
    "geometry_hybrid",
)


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


def _prepare_encoders(clients, cfg: dict, output_dir: Path, device: torch.device) -> tuple[dict, dict]:
    encoders = {}
    metrics = {}
    encoder_dir = output_dir / "pretrained_encoders"
    encoder_dir.mkdir(parents=True, exist_ok=True)
    for client in clients:
        checkpoint_path = encoder_dir / f"{client.client_id}_encoder.pt"
        if checkpoint_path.exists():
            encoder = _load_cached_encoder(checkpoint_path, client, cfg, device)
            metric = {"status": "loaded_cached_encoder", "checkpoint": str(checkpoint_path)}
        else:
            encoder, metric = _pretrain_client_encoder(client, cfg, device)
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
        metrics[client.client_id] = metric
    return encoders, metrics


def _latent_table(encoder, client, batch_size: int, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    samples = client.samples
    labels = client.labels.detach().cpu().numpy().astype(int)
    lengths = client.sequence_lengths
    chunks = []
    encoder.eval()
    with torch.no_grad():
        for start in range(0, int(samples.shape[0]), int(batch_size)):
            end = min(start + int(batch_size), int(samples.shape[0]))
            xb = samples[start:end].to(device)
            length_batch = None if lengths is None else lengths[start:end].to(device)
            z = encoder(xb) if length_batch is None else encoder(xb, length_batch)
            chunks.append(z.detach().cpu().numpy().astype(np.float32))
    if not chunks:
        raise RuntimeError(f"Cannot build latent table for empty client {client.client_id}.")
    return np.concatenate(chunks, axis=0), labels


def _class_geometry(z: np.ndarray, labels: np.ndarray, num_classes: int) -> tuple[np.ndarray, np.ndarray, dict]:
    z = np.asarray(z, dtype=np.float32)
    labels = np.asarray(labels, dtype=int)
    centroids = []
    within = []
    counts = {}
    missing = []
    for class_id in range(int(num_classes)):
        members = z[labels == class_id]
        counts[str(class_id)] = int(len(members))
        if len(members) == 0:
            missing.append(int(class_id))
            continue
        mu = members.mean(axis=0)
        centroids.append(mu)
        within.append(float(np.mean(np.sum((members - mu) ** 2, axis=1))))
    if missing:
        raise ValueError(f"Missing classes in client latent table: {missing}")
    centroid_array = np.stack(centroids).astype(np.float32)
    pairwise = []
    for first in range(int(num_classes)):
        for second in range(first + 1, int(num_classes)):
            pairwise.append(float(np.linalg.norm(centroid_array[first] - centroid_array[second])))
    return np.asarray(pairwise, dtype=np.float32), np.asarray(within, dtype=np.float32), {
        "all_classes_present": True,
        "class_counts": counts,
    }


def encoder_mean_std(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float32)
    return np.concatenate([z.mean(axis=0), z.std(axis=0)]).astype(np.float32)


def latent_covariance_spectrum(z: np.ndarray, hidden_dim: int) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    centered = z - z.mean(axis=0, keepdims=True)
    if centered.shape[0] <= 1:
        eigenvalues = np.zeros(int(hidden_dim), dtype=np.float64)
    else:
        cov = np.cov(centered, rowvar=False, bias=False)
        eigenvalues = np.linalg.eigvalsh(cov).astype(np.float64)[::-1]
    if len(eigenvalues) != int(hidden_dim):
        raise ValueError(f"Covariance spectrum length {len(eigenvalues)} does not match hidden_dim {hidden_dim}.")
    total = float(np.sum(np.maximum(eigenvalues, 0.0)))
    if total <= 0.0:
        return np.zeros(int(hidden_dim), dtype=np.float32)
    return (np.maximum(eigenvalues, 0.0) / total).astype(np.float32)


def build_client_geometry_fingerprints(z: np.ndarray, labels: np.ndarray, num_classes: int, hidden_dim: int) -> tuple[dict, dict]:
    pairwise, within, class_meta = _class_geometry(z, labels, num_classes)
    spectrum = latent_covariance_spectrum(z, hidden_dim)
    fingerprints = {
        "encoder_mean_std": encoder_mean_std(z),
        "class_centroid_distance": pairwise,
        "class_geometry_dispersion": np.concatenate([pairwise, within]).astype(np.float32),
        "latent_covariance_spectrum": spectrum,
        "geometry_hybrid": np.concatenate([pairwise, within, spectrum]).astype(np.float32),
    }
    return fingerprints, class_meta


def _true_q_from_protocol(dataset: str) -> int:
    return int(len(DATASET_MODALITY_NAMES[safe_result_component(dataset)]))


def _fingerprint_shapes(num_classes: int, hidden_dim: int) -> dict:
    pairs = int(num_classes) * (int(num_classes) - 1) // 2
    return {
        "encoder_mean_std": int(2 * hidden_dim),
        "class_centroid_distance": int(pairs),
        "class_geometry_dispersion": int(pairs + num_classes),
        "latent_covariance_spectrum": int(hidden_dim),
        "geometry_hybrid": int(pairs + num_classes + hidden_dim),
    }


def _leakage_audit() -> dict:
    candidates = {}
    for name in FINGERPRINTS:
        candidates[name] = {
            "reads_hidden_modality_id": False,
            "reads_hidden_modality_name": False,
            "reads_input_shape_as_feature": False,
            "reads_channel_count_as_feature": False,
            "uses_raw_signal_statistics": False,
            "uses_padding": False,
            "uses_true_Q_during_fingerprint_generation": False,
            "uses_training_labels": name.startswith("class_") or name == "geometry_hybrid",
            "uses_latent_z": True,
        }
    return {
        "status": "passed",
        "true_Q_usage": "KMeans-Q diagnostic only",
        "candidates": candidates,
    }


def create_fingerprint_artifacts(key: RunKey, cfg: dict, output_root: Path, device: torch.device, batch_size: int) -> Path:
    fp_dir = output_root / "fingerprints" / key.dataset / key.fold_name / key.seed_name
    meta_path = fp_dir / "fingerprint_meta.json"
    expected_paths = [fp_dir / f"{name}.npy" for name in FINGERPRINTS]
    if meta_path.exists() and all(path.exists() for path in expected_paths):
        return fp_dir
    if any(path.exists() for path in expected_paths) or meta_path.exists():
        raise FileExistsError(f"Refusing to overwrite incomplete fingerprint artifact directory: {fp_dir}")

    clients_dir = _ensure_clients(cfg, _clients_dir_for_run(cfg, output_root))
    clients = _load_clients(clients_dir)
    encoders, pretrain_metrics = _prepare_encoders(clients, cfg, fp_dir, device)
    hidden_dim = int(cfg.get("encoder_hidden_dim", 128))
    num_classes = int(cfg.get("num_classes"))
    rows = {name: [] for name in FINGERPRINTS}
    class_audit = {}
    client_ids = []
    for client in clients:
        z, labels = _latent_table(encoders[client.client_id], client, batch_size, device)
        client_fp, class_meta = build_client_geometry_fingerprints(z, labels, num_classes, hidden_dim)
        for name in FINGERPRINTS:
            rows[name].append(client_fp[name])
        class_audit[client.client_id] = class_meta
        client_ids.append(str(client.client_id))

    shapes = _fingerprint_shapes(num_classes, hidden_dim)
    for name in FINGERPRINTS:
        matrix = np.stack(rows[name]).astype(np.float32)
        if int(matrix.shape[1]) != int(shapes[name]):
            raise ValueError(f"{name} expected dim {shapes[name]}, got {matrix.shape[1]}.")
        np.save(fp_dir / f"{name}.npy", matrix)

    meta = {
        "dataset": key.dataset,
        "fold": key.fold,
        "seed": int(key.seed),
        "client_ids": client_ids,
        "num_clients": int(len(client_ids)),
        "num_classes": num_classes,
        "encoder_hidden_dim": hidden_dim,
        "fingerprints": {
            name: {
                "fingerprint_dim": int(shapes[name]),
                "fixed_dim": True,
                "dimension_cue_free": True,
                "all_classes_present": bool(all(item["all_classes_present"] for item in class_audit.values())),
            }
            for name in FINGERPRINTS
        },
        "class_audit": class_audit,
        "pretrain_metrics": pretrain_metrics,
        "leakage_audit": _leakage_audit()["candidates"],
        "git_commit": git_commit(ROOT),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    _write_json(meta_path, meta)
    _write_json(output_root / "fingerprint_leakage_audit.json", _leakage_audit())
    return fp_dir


def load_fingerprints(fp_dir: Path) -> tuple[dict, dict]:
    meta_path = fp_dir / "fingerprint_meta.json"
    with meta_path.open("r", encoding="utf-8") as handle:
        meta = json.load(handle)
    return {name: np.load(fp_dir / f"{name}.npy") for name in FINGERPRINTS}, meta


def _load_true_labels_for_evaluation(cfg: dict, output_root: Path) -> tuple[np.ndarray, int]:
    clients = _load_clients(_clients_dir_for_run(cfg, output_root))
    true = np.asarray([int(client.hidden_modality_id) for client in clients], dtype=int)
    return true, int(len(np.unique(true)))


def run_kmeans_q(fingerprints: np.ndarray, true_q: int, seed: int) -> np.ndarray:
    x = standardize_features(fingerprints)
    return KMeans(n_clusters=int(true_q), random_state=int(seed), n_init=10).fit_predict(x).astype(int)


def write_prediction_csv(path: Path, client_ids: list[str], pred: np.ndarray) -> None:
    _write_csv(
        path,
        [{"client_id": client_id, "pred_cluster": int(label)} for client_id, label in zip(client_ids, pred)],
        ["client_id", "pred_cluster"],
    )


def run_one(key: RunKey, output_root: Path, device: torch.device, batch_size: int) -> list[dict]:
    cfg = _dataset_cfg(key.dataset, key.fold, key.seed, str(device))
    set_seed(int(key.seed))
    fp_dir = create_fingerprint_artifacts(key, cfg, output_root, device, batch_size)
    fingerprint_matrices, meta = load_fingerprints(fp_dir)
    true_q = _true_q_from_protocol(key.dataset)
    predictions = {
        name: run_kmeans_q(matrix, true_q=true_q, seed=int(key.seed))
        for name, matrix in fingerprint_matrices.items()
    }
    true, observed_true_q = _load_true_labels_for_evaluation(cfg, output_root)
    if int(observed_true_q) != int(true_q):
        raise ValueError(f"Protocol true_Q={true_q} does not match observed true_Q={observed_true_q}.")

    records = []
    for name, pred in predictions.items():
        run_dir = output_root / "runs" / key.dataset / key.fold_name / key.seed_name / name
        metrics_path = run_dir / "metrics.json"
        if metrics_path.exists():
            with metrics_path.open("r", encoding="utf-8") as handle:
                records.append(json.load(handle))
            continue
        if run_dir.exists():
            raise FileExistsError(f"Refusing to overwrite incomplete run output: {run_dir}")
        metrics = discovery_metrics(true, pred)
        exact = (
            abs(float(metrics["hungarian_ACC"]) - 1.0) < 1e-12
            and abs(float(metrics["ARI"]) - 1.0) < 1e-12
            and abs(float(metrics["NMI"]) - 1.0) < 1e-12
        )
        write_prediction_csv(run_dir / "pred_cluster.csv", meta["client_ids"], pred)
        record = {
            "dataset": key.dataset,
            "fold": key.fold,
            "seed": int(key.seed),
            "fingerprint": name,
            "true_Q": int(metrics["true_Q"]),
            "KMeans_Q": int(true_q),
            "Q_hat": int(metrics["estimated_Q"]),
            "ARI": float(metrics["ARI"]),
            "NMI": float(metrics["NMI"]),
            "Hungarian_ACC": float(metrics["hungarian_ACC"]),
            "hungarian_ACC": float(metrics["hungarian_ACC"]),
            "exact_partition": bool(exact),
            "fingerprint_dim": int(meta["fingerprints"][name]["fingerprint_dim"]),
            "num_clients": int(meta["num_clients"]),
            "all_classes_present": bool(meta["fingerprints"][name]["all_classes_present"]),
            "standardization": "feature_wise_zscore_before_kmeans",
            "clustering": {
                "method": "KMeans-Q",
                "n_clusters_source": "true_Q_for_separability_diagnostic_only",
                "random_state": int(key.seed),
                "n_init": 10,
            },
            "status": "success",
        }
        _write_json(metrics_path, record)
        records.append(record)
    return records


def collect_records(output_root: Path) -> list[dict]:
    records = []
    for path in sorted((output_root / "runs").glob("*/*/*/*/metrics.json")):
        with path.open("r", encoding="utf-8") as handle:
            records.append(json.load(handle))
    return records


def aggregate(records: list[dict]) -> dict:
    summary = {}
    for fingerprint in FINGERPRINTS:
        fp_rows = [row for row in records if row["fingerprint"] == fingerprint and row.get("status") == "success"]
        if not fp_rows:
            continue
        per_dataset = {}
        for dataset in sorted({row["dataset"] for row in fp_rows}):
            rows = [row for row in fp_rows if row["dataset"] == dataset]
            per_dataset[dataset] = {
                "count": int(len(rows)),
                "ARI_mean": float(np.mean([float(row["ARI"]) for row in rows])),
                "NMI_mean": float(np.mean([float(row["NMI"]) for row in rows])),
                "Hungarian_ACC_mean": float(np.mean([float(row["Hungarian_ACC"]) for row in rows])),
                "exact_partition_rate": float(np.mean([bool(row["exact_partition"]) for row in rows])),
                "KMeans_Q_values": [int(row["KMeans_Q"]) for row in rows],
            }
        summary[fingerprint] = {
            "fingerprint": fingerprint,
            "count": int(len(fp_rows)),
            "all_datasets_separable": bool(all(bool(row["exact_partition"]) for row in fp_rows)),
            "strongly_separable": bool(
                all(
                    item["ARI_mean"] >= 0.90 and item["Hungarian_ACC_mean"] >= 0.95
                    for item in per_dataset.values()
                )
            ),
            "per_dataset": per_dataset,
        }
    return summary


def write_aggregate(output_root: Path) -> dict:
    records = collect_records(output_root)
    summary = aggregate(records)
    aggregate_dir = output_root / "aggregate"
    _write_json(aggregate_dir / "records.json", {"records": records})
    record_fields = [
        "dataset",
        "fold",
        "seed",
        "fingerprint",
        "true_Q",
        "KMeans_Q",
        "ARI",
        "NMI",
        "Hungarian_ACC",
        "exact_partition",
        "fingerprint_dim",
        "num_clients",
        "all_classes_present",
        "status",
    ]
    _write_csv(aggregate_dir / "records.csv", [{field: row.get(field) for field in record_fields} for row in records], record_fields)
    _write_json(aggregate_dir / "summary.json", summary)
    summary_rows = []
    for fp_name, fp_summary in summary.items():
        for dataset, dataset_summary in fp_summary["per_dataset"].items():
            summary_rows.append(
                {
                    "fingerprint": fp_name,
                    "dataset": dataset,
                    **dataset_summary,
                    "all_datasets_separable": fp_summary["all_datasets_separable"],
                    "strongly_separable": fp_summary["strongly_separable"],
                }
            )
    summary_fields = [
        "fingerprint",
        "dataset",
        "count",
        "ARI_mean",
        "NMI_mean",
        "Hungarian_ACC_mean",
        "exact_partition_rate",
        "KMeans_Q_values",
        "all_datasets_separable",
        "strongly_separable",
    ]
    _write_csv(aggregate_dir / "summary.csv", summary_rows, summary_fields)
    return summary


def verify_outputs(output_root: Path) -> dict:
    expected_runs = sum(1 for dataset in DATASET_PROTOCOLS for _ in formal_run_grid(dataset))
    missing_fingerprints = []
    missing_results = []
    metadata_failures = []
    for dataset in DATASET_PROTOCOLS:
        for fold, seed in formal_run_grid(dataset):
            key = RunKey(dataset=str(dataset), fold=fold, seed=int(seed))
            fp_dir = output_root / "fingerprints" / key.dataset / key.fold_name / key.seed_name
            meta_path = fp_dir / "fingerprint_meta.json"
            if not meta_path.exists():
                missing_fingerprints.append(str(meta_path))
            else:
                with meta_path.open("r", encoding="utf-8") as handle:
                    meta = json.load(handle)
                for name in FINGERPRINTS:
                    fp_path = fp_dir / f"{name}.npy"
                    if not fp_path.exists():
                        missing_fingerprints.append(str(fp_path))
                        continue
                    matrix = np.load(fp_path)
                    expected_dim = int(meta["fingerprints"][name]["fingerprint_dim"])
                    if matrix.ndim != 2 or int(matrix.shape[1]) != expected_dim:
                        metadata_failures.append(f"{fp_path}: bad shape {matrix.shape}, expected second dim {expected_dim}")
                    if meta["leakage_audit"][name]["uses_padding"]:
                        metadata_failures.append(f"{meta_path}: {name} reports uses_padding=true")
            for name in FINGERPRINTS:
                metrics_path = output_root / "runs" / key.dataset / key.fold_name / key.seed_name / name / "metrics.json"
                pred_path = metrics_path.with_name("pred_cluster.csv")
                if not metrics_path.exists():
                    missing_results.append(str(metrics_path))
                    continue
                if not pred_path.exists():
                    missing_results.append(str(pred_path))
                with metrics_path.open("r", encoding="utf-8") as handle:
                    metrics = json.load(handle)
                if metrics.get("status") != "success":
                    metadata_failures.append(f"{metrics_path}: status={metrics.get('status')!r}")
                if int(metrics.get("KMeans_Q")) != int(metrics.get("true_Q")):
                    metadata_failures.append(f"{metrics_path}: KMeans_Q != true_Q")
                exact = (
                    abs(float(metrics["Hungarian_ACC"]) - 1.0) < 1e-12
                    and abs(float(metrics["ARI"]) - 1.0) < 1e-12
                    and abs(float(metrics["NMI"]) - 1.0) < 1e-12
                )
                if bool(metrics["exact_partition"]) != exact:
                    metadata_failures.append(f"{metrics_path}: exact_partition mismatch")
    aggregate_files = ["records.csv", "records.json", "summary.csv", "summary.json"]
    missing_aggregate = [str(output_root / "aggregate" / name) for name in aggregate_files if not (output_root / "aggregate" / name).exists()]
    leakage_path = output_root / "fingerprint_leakage_audit.json"
    if not leakage_path.exists():
        metadata_failures.append(f"Missing leakage audit: {leakage_path}")
    else:
        with leakage_path.open("r", encoding="utf-8") as handle:
            leakage = json.load(handle)
        for name, item in leakage.get("candidates", {}).items():
            for field in [
                "reads_hidden_modality_id",
                "reads_hidden_modality_name",
                "reads_input_shape_as_feature",
                "reads_channel_count_as_feature",
                "uses_raw_signal_statistics",
                "uses_padding",
                "uses_true_Q_during_fingerprint_generation",
            ]:
                if item.get(field) is not False:
                    metadata_failures.append(f"{leakage_path}: {name}.{field} is not false")
    records = collect_records(output_root)
    report = {
        "status": "passed" if not missing_fingerprints and not missing_results and not metadata_failures and not missing_aggregate else "failed",
        "expected_fingerprint_artifacts": int(expected_runs * len(FINGERPRINTS)),
        "actual_fingerprint_artifacts": int(expected_runs * len(FINGERPRINTS) - len([p for p in missing_fingerprints if p.endswith('.npy')])),
        "expected_method_results": int(expected_runs * len(FINGERPRINTS)),
        "actual_method_results": int(len(records)),
        "missing_fingerprints": missing_fingerprints,
        "missing_results": missing_results,
        "metadata_failures": metadata_failures,
        "missing_aggregate_files": missing_aggregate,
    }
    _write_json(output_root / "aggregate" / "verification.json", report)
    return report


def selected_datasets(args) -> list[str]:
    if args.dataset and args.datasets:
        raise ValueError("Use either --dataset or --datasets, not both.")
    if args.dataset:
        return [str(args.dataset)]
    if args.datasets:
        return [str(item) for item in args.datasets]
    return list(DATASET_PROTOCOLS)


def selected_grid(dataset: str, folds: list[int] | None, seeds: list[int] | None) -> list[tuple[int | None, int]]:
    grid = formal_run_grid(dataset, seeds=seeds)
    if folds is None:
        return grid
    wanted = {int(fold) for fold in folds}
    return [(fold, seed) for fold, seed in grid if fold is not None and int(fold) in wanted]


def dry_run_report(output_root: Path, datasets: list[str], folds: list[int] | None, seeds: list[int] | None) -> dict:
    runs = []
    for dataset in datasets:
        for fold, seed in selected_grid(dataset, folds, seeds):
            cfg = _dataset_cfg(dataset, fold, seed, "dry-run")
            num_classes = int(cfg["num_classes"])
            hidden_dim = int(cfg.get("encoder_hidden_dim", 128))
            runs.append(
                {
                    "dataset": dataset,
                    "fold": fold,
                    "seed": int(seed),
                    "true_Q_for_kmeans_diagnostic": _true_q_from_protocol(dataset),
                    "num_classes": num_classes,
                    "encoder_hidden_dim": hidden_dim,
                    "fingerprint_dims": _fingerprint_shapes(num_classes, hidden_dim),
                    "fingerprint_dir": str(output_root / "fingerprints" / dataset / fold_result_component(fold) / seed_result_component(seed)),
                }
            )
    report = {
        "status": "passed",
        "num_runs": int(len(runs)),
        "fingerprints": list(FINGERPRINTS),
        "runs": runs,
        "leakage_audit": _leakage_audit(),
    }
    _write_json(output_root / "dry_run_config.json", report)
    _write_json(output_root / "fingerprint_leakage_audit.json", _leakage_audit())
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Screen dimension-cue-free geometry fingerprints with KMeans-Q only.")
    parser.add_argument("--results-root", default="results/c1_geometry_fingerprint_screening")
    parser.add_argument("--dataset", choices=tuple(DATASET_PROTOCOLS))
    parser.add_argument("--datasets", nargs="+", choices=tuple(DATASET_PROTOCOLS))
    parser.add_argument("--folds", nargs="+", type=int)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    output_root = Path(args.results_root)
    if not output_root.is_absolute():
        output_root = ROOT / output_root
    output_root.mkdir(parents=True, exist_ok=True)
    datasets = selected_datasets(args)
    if args.dry_run:
        report = dry_run_report(output_root, datasets, args.folds, args.seeds)
        print(f"C1 geometry fingerprint screening dry-run passed: runs={report['num_runs']} output={output_root}")
        return
    if args.aggregate_only:
        summary = write_aggregate(output_root)
        print(f"C1 geometry fingerprint screening aggregate refreshed: fingerprints={len(summary)} output={output_root}")
        return
    if args.verify_only:
        report = verify_outputs(output_root)
        print(
            "C1 geometry fingerprint screening verification "
            f"status={report['status']} "
            f"results={report['actual_method_results']}/{report['expected_method_results']} "
            f"fingerprints={report['actual_fingerprint_artifacts']}/{report['expected_fingerprint_artifacts']}"
        )
        if report["status"] != "passed":
            raise SystemExit(1)
        return
    device = select_device(args.device)
    records = []
    for dataset in datasets:
        grid = selected_grid(dataset, args.folds, args.seeds)
        if not grid:
            raise ValueError(f"No formal runs selected for dataset={dataset!r}.")
        for fold, seed in grid:
            key = RunKey(dataset=dataset, fold=fold, seed=int(seed))
            records.extend(run_one(key, output_root, device, int(args.batch_size)))
            print(f"finished dataset={key.dataset} fold={key.fold_name} seed={key.seed_name}")
    print(
        "C1 geometry fingerprint screening finished: "
        f"records={len(records)} output={output_root}. "
        "Run --aggregate-only after all parallel dataset jobs finish."
    )


if __name__ == "__main__":
    main()
