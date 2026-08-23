# C1 unknown-Q clustering comparison on frozen class-centroid-distance fingerprints.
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
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from MSL.discovery import (  # noqa: E402
    _build_adaptive_diagnostics,
    _default_q_max,
    _run_adaptive_isodata_single,
    _select_consensus_run,
    relabel_contiguous,
    standardize_features,
)
from MSL.evaluation import discovery_metrics  # noqa: E402
from MSL.pretrain import _load_clients  # noqa: E402
from MSL.protocol import ADAPTIVE_ISODATA_PROTOCOL, DATASET_PROTOCOLS  # noqa: E402
from MSL.utils import safe_result_component, select_device, set_seed  # noqa: E402
from experiments.c1_geometry_fingerprint_screening import (  # noqa: E402
    RunKey,
    _clients_dir_for_run,
    _dataset_cfg,
    _ensure_clients,
    _fingerprint_shapes,
    _latent_table,
    _prepare_encoders,
    _true_q_from_protocol,
    _write_csv,
    _write_json,
    build_client_geometry_fingerprints,
)
from experiments.common import (  # noqa: E402
    DATASET_MODALITY_NAMES,
    fold_result_component,
    formal_run_grid,
    git_commit,
    seed_result_component,
)


FINGERPRINT_NAME = "class_centroid_distance"
UNKNOWN_Q_METHODS = (
    "simple_isodata",
    "adaptive_isodata_common_space",
    "auto_kmeans",
    "gmm_bic",
)
METHODS = ("kmeans_q",) + UNKNOWN_Q_METHODS
AUTO_KMEANS_CANDIDATE_KS = (2, 3, 4, 5)
GMM_BIC_CANDIDATE_KS = (2, 3, 4, 5)
GMM_BIC_COVARIANCE_TYPE = "full"
GMM_BIC_N_INIT = 10

SIMPLE_ISODATA_PARAMS = {
    "initial_clusters": 1,
    "max_iter": 20,
    "q_max": 8,
    "min_cluster_size": 2,
    "split_std_threshold": 0.8,
    "split_offset_factor": 0.5,
    "merge_center_distance_threshold": 0.75,
    "input_space": "common_feature_wise_standardized_fingerprint",
    "init_rule": "global_mean_single_cluster",
    "split_rule": "largest_axis_std_above_threshold",
    "merge_rule": "nearest_center_pair_below_threshold",
    "stable_stop": True,
}


@dataclass(frozen=True)
class FingerprintArtifact:
    path: Path
    matrix: np.ndarray
    client_ids: list[str]
    meta: dict


def _file_sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _protocol_payload() -> dict:
    return {
        "experiment": "C1 UNKNOWN-Q CLUSTERING COMPARISON ON FROZEN CLASS-CENTROID-DISTANCE FINGERPRINT",
        "baseline": "KMeans-Q diagnostic only",
        "frozen_fingerprint": {
            "name": FINGERPRINT_NAME,
            "definition": "unordered pairwise Euclidean distances between class centroids in each independently pretrained client encoder latent space",
            "uses_training_labels": True,
            "uses_latent_z": True,
            "uses_signal_stats": False,
            "uses_encoder_mean_std": False,
            "uses_covariance_spectrum": False,
            "uses_hybrid": False,
            "uses_input_shape_or_channel_count": False,
            "uses_padding": False,
            "uses_hidden_modality_metadata": False,
            "uses_true_Q_during_fingerprint_generation": False,
        },
        "common_preprocessing": {
            "feature_wise_standardization": True,
            "applied_once_by_runner": True,
            "pca": False,
            "dimensionality_reduction": False,
            "extra_normalization": False,
            "extra_feature_filtering": False,
        },
        "methods": {
            "kmeans_q": {
                "role": "diagnostic_reference",
                "uses_true_Q_as_K": True,
                "unknown_Q_method": False,
                "n_init": 10,
            },
            "simple_isodata": {
                "unknown_Q_method": True,
                "uses_true_Q": False,
                "parameters": dict(SIMPLE_ISODATA_PARAMS),
            },
            "adaptive_isodata_common_space": {
                "unknown_Q_method": True,
                "uses_true_Q": False,
                "uses_pca": False,
                "core_logic": "MSL.discovery._run_adaptive_isodata_single with current adaptive protocol",
                "parameters": dict(ADAPTIVE_ISODATA_PROTOCOL),
            },
            "auto_kmeans": {
                "unknown_Q_method": True,
                "uses_true_Q": False,
                "candidate_ks": list(AUTO_KMEANS_CANDIDATE_KS),
                "selection_metric": "silhouette",
                "selection_rule": "max_silhouette",
                "tie_break": "smaller_K",
                "n_init": 10,
            },
            "gmm_bic": {
                "unknown_Q_method": True,
                "uses_true_Q": False,
                "candidate_ks": list(GMM_BIC_CANDIDATE_KS),
                "selection_metric": "BIC",
                "selection_rule": "min_BIC",
                "tie_break": "smaller_K",
                "covariance_type": GMM_BIC_COVARIANCE_TYPE,
                "n_init": GMM_BIC_N_INIT,
            },
        },
        "truth_usage": "hidden modality labels, true_Q, ARI, NMI, and Hungarian ACC are read only after clustering predictions are fixed for evaluation, except KMeans-Q uses true_Q as K by design.",
        "git_commit": git_commit(ROOT),
    }


def _method_contract_audit() -> dict:
    methods = {}
    for method in METHODS:
        methods[method] = {
            "reads_same_frozen_fingerprint_artifact": True,
            "input_fingerprint": FINGERPRINT_NAME,
            "uses_common_feature_wise_standardization": True,
            "uses_pca": False,
            "uses_dimensionality_reduction": False,
            "uses_extra_normalization": False,
            "uses_extra_feature_filtering": False,
            "reads_hidden_modality_id_before_clustering": False,
            "reads_hidden_modality_name_before_clustering": False,
            "uses_ari_nmi_acc_for_model_selection": False,
            "uses_true_Q_for_model_selection": method == "kmeans_q",
            "diagnostic_only": method == "kmeans_q",
        }
    return {"status": "passed", "methods": methods}


def create_class_centroid_artifact(key: RunKey, cfg: dict, output_root: Path, device: torch.device, batch_size: int) -> Path:
    fp_dir = output_root / "fingerprints" / key.dataset / key.fold_name / key.seed_name
    fp_path = fp_dir / f"{FINGERPRINT_NAME}.npy"
    meta_path = fp_dir / "fingerprint_meta.json"
    if fp_path.exists() and meta_path.exists():
        return fp_path
    if fp_path.exists() or meta_path.exists():
        raise FileExistsError(f"Refusing to overwrite incomplete fingerprint artifact directory: {fp_dir}")

    clients_dir = _ensure_clients(cfg, _clients_dir_for_run(cfg, output_root))
    clients = _load_clients(clients_dir)
    encoders, pretrain_metrics = _prepare_encoders(clients, cfg, fp_dir, device)
    hidden_dim = int(cfg.get("encoder_hidden_dim", 128))
    num_classes = int(cfg.get("num_classes"))
    expected_dim = _fingerprint_shapes(num_classes, hidden_dim)[FINGERPRINT_NAME]
    rows = []
    class_audit = {}
    client_ids = []
    for client in clients:
        z, labels = _latent_table(encoders[client.client_id], client, batch_size, device)
        client_fps, class_meta = build_client_geometry_fingerprints(z, labels, num_classes, hidden_dim)
        rows.append(client_fps[FINGERPRINT_NAME])
        class_audit[str(client.client_id)] = class_meta
        client_ids.append(str(client.client_id))

    matrix = np.stack(rows).astype(np.float32)
    if int(matrix.shape[1]) != int(expected_dim):
        raise ValueError(f"{FINGERPRINT_NAME} expected dim {expected_dim}, got {matrix.shape[1]}.")
    fp_dir.mkdir(parents=True, exist_ok=True)
    np.save(fp_path, matrix)
    meta = {
        "dataset": key.dataset,
        "fold": key.fold,
        "seed": int(key.seed),
        "fingerprint_name": FINGERPRINT_NAME,
        "fingerprint_definition_frozen": True,
        "fingerprint_dim": int(expected_dim),
        "num_clients": int(len(client_ids)),
        "num_classes": int(num_classes),
        "encoder_hidden_dim": int(hidden_dim),
        "client_ids": client_ids,
        "all_classes_present": bool(all(item["all_classes_present"] for item in class_audit.values())),
        "class_audit": class_audit,
        "pretrain_metrics": pretrain_metrics,
        "construction_audit": _protocol_payload()["frozen_fingerprint"],
        "git_commit": git_commit(ROOT),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    _write_json(meta_path, meta)
    return fp_path


def load_frozen_fingerprint(fp_path: Path) -> FingerprintArtifact:
    meta_path = fp_path.with_name("fingerprint_meta.json")
    matrix = np.load(fp_path).astype(np.float32)
    with meta_path.open("r", encoding="utf-8") as handle:
        meta = json.load(handle)
    if meta.get("fingerprint_name") != FINGERPRINT_NAME:
        raise ValueError(f"Unexpected fingerprint_name in {meta_path}: {meta.get('fingerprint_name')!r}")
    if matrix.ndim != 2 or int(matrix.shape[1]) != int(meta["fingerprint_dim"]):
        raise ValueError(f"Fingerprint matrix shape {matrix.shape} does not match metadata.")
    return FingerprintArtifact(fp_path, matrix, [str(value) for value in meta["client_ids"]], meta)


def preprocess_fingerprint(matrix: np.ndarray) -> tuple[np.ndarray, dict]:
    x = standardize_features(np.asarray(matrix, dtype=np.float32))
    return x.astype(np.float32), {
        "feature_wise_standardization": True,
        "applied_once_by_runner": True,
        "input_shape": [int(v) for v in matrix.shape],
        "output_shape": [int(v) for v in x.shape],
        "pca": False,
        "dimensionality_reduction": False,
        "extra_normalization": False,
        "extra_feature_filtering": False,
    }


def run_kmeans_q_common_space(x: np.ndarray, true_q: int, seed: int) -> tuple[np.ndarray, dict]:
    labels = KMeans(n_clusters=int(true_q), random_state=int(seed), n_init=10).fit_predict(x).astype(int)
    return labels, {
        "method": "kmeans_q",
        "role": "diagnostic_reference",
        "uses_true_Q_as_K": True,
        "uses_true_labels": False,
        "selection_metric": "fixed_true_Q_for_diagnostic_reference",
        "selected_k": int(true_q),
        "estimated_Q": int(len(np.unique(labels))),
        "n_init": 10,
    }


def run_simple_isodata_common_space(x: np.ndarray, params: dict | None = None) -> tuple[np.ndarray, dict]:
    params = dict(SIMPLE_ISODATA_PARAMS if params is None else params)
    labels = np.zeros(int(x.shape[0]), dtype=int)
    history = []
    convergence_reason = "max_iter"
    for iteration in range(1, int(params["max_iter"]) + 1):
        before = labels.copy()
        labels = _nearest_center_labels(x, labels)
        labels = _repair_small_clusters(x, labels, int(params["min_cluster_size"]))
        split_result = _simple_split_once(x, labels, params)
        if split_result is not None:
            labels = _nearest_center_labels(x, split_result)
        merge_result = _simple_merge_once(x, labels, params)
        if merge_result is not None:
            labels = _nearest_center_labels(x, merge_result)
        labels = relabel_contiguous(labels)
        history.append({"iteration": int(iteration), "estimated_Q": int(len(np.unique(labels)))})
        if np.array_equal(labels, before):
            convergence_reason = "stable_assignment"
            break
    labels = relabel_contiguous(labels)
    return labels.astype(int), {
        "method": "simple_isodata",
        "unknown_Q_method": True,
        "uses_true_Q": False,
        "uses_true_labels": False,
        "uses_hidden_modality_id": False,
        "uses_hidden_modality_name": False,
        "uses_ari_nmi_acc_selection": False,
        "uses_multi_seed_consensus": False,
        "uses_custom_bic_ranking": False,
        "uses_pca": False,
        "parameters": params,
        "estimated_Q": int(len(np.unique(labels))),
        "convergence_reason": convergence_reason,
        "history": history,
    }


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
        source = small[0]
        keep = [idx for idx in range(len(counts)) if idx != source and counts[idx] > 0]
        centers = {idx: x[labels == idx].mean(axis=0) for idx in keep}
        source_center = x[labels == source].mean(axis=0)
        target = min(keep, key=lambda idx: float(np.linalg.norm(source_center - centers[idx])))
        labels[labels == source] = target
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
        std = x[idx].std(axis=0)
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


def run_adaptive_common_space(x: np.ndarray, seed: int, adaptive_cfg: dict | None = None) -> tuple[np.ndarray, dict]:
    cfg = {**ADAPTIVE_ISODATA_PROTOCOL, **dict(adaptive_cfg or {})}
    n = int(x.shape[0])
    min_size = cfg.get("min_cluster_size")
    if min_size is None:
        fraction = cfg.get("min_cluster_size_fraction")
        min_size = 2 if fraction is None else max(2, int(np.ceil(n * float(fraction))))
    min_size = max(1, min(int(min_size), n))
    q_max = _default_q_max(n) if cfg.get("q_max") is None else int(cfg["q_max"])
    q_max = max(1, min(q_max, n // max(1, min_size)))
    seeds = [int(value) for value in cfg.get("seeds", [seed])]
    runs = [
        _run_adaptive_isodata_single(
            x,
            seed=int(run_seed),
            max_iter=int(cfg["max_iter"]),
            q_max=q_max,
            min_cluster_size=min_size,
            bic_improvement_min=float(cfg["bic_improvement_min"]),
            min_split_silhouette=float(cfg["min_split_silhouette"]),
            silhouette_patience=int(cfg["silhouette_patience"]),
            split_kmeans_restarts=int(cfg["split_kmeans_restarts"]),
        )
        for run_seed in seeds
    ]
    labels, selection = _select_consensus_run(runs)
    preprocessing = {
        "input_space": "common_feature_wise_standardized_fingerprint",
        "raw_dim": int(x.shape[1]),
        "removed_near_zero_variance_dims": 0,
        "pca_enabled": False,
        "pca_dim": None,
        "explained_variance_ratio": [],
        "explained_variance_sum": None,
        "clustering_space_shape": [int(v) for v in x.shape],
        "extra_feature_filtering": False,
    }

    class _Shim:
        pass

    shim = _Shim()
    for name, value in cfg.items():
        setattr(shim, name, value)
    shim.seed = int(seed)
    diagnostics = _build_adaptive_diagnostics(x, labels, runs, selection, preprocessing, q_max, min_size, shim)
    diagnostics["method"] = "adaptive_isodata_common_space"
    diagnostics["unknown_Q_method"] = True
    diagnostics["uses_true_Q"] = False
    diagnostics["uses_true_labels"] = False
    diagnostics["uses_hidden_modality_id"] = False
    diagnostics["uses_hidden_modality_name"] = False
    diagnostics["uses_pca"] = False
    diagnostics["algorithm_config"]["pca_enabled"] = False
    diagnostics["algorithm_config"]["uses_true_Q"] = False
    diagnostics["algorithm_config"]["uses_hidden_modality_id"] = False
    diagnostics["algorithm_config"]["uses_hidden_modality_name"] = False
    return labels.astype(int), diagnostics


def run_auto_kmeans_common_space(x: np.ndarray, seed: int, candidate_ks=AUTO_KMEANS_CANDIDATE_KS) -> tuple[np.ndarray, dict]:
    n_samples = int(x.shape[0])
    candidates = []
    successful = []
    for k in candidate_ks:
        k = int(k)
        item = {"k": k, "status": "skipped", "silhouette": None}
        if k < 2 or k >= n_samples:
            item["reason"] = "silhouette_undefined_for_candidate_k"
            candidates.append(item)
            continue
        try:
            labels = KMeans(n_clusters=k, random_state=int(seed), n_init=10).fit_predict(x).astype(int)
            score = float(silhouette_score(x, labels))
        except Exception as exc:
            item["status"] = "failed"
            item["reason"] = f"{type(exc).__name__}: {exc}"
            candidates.append(item)
            continue
        item["status"] = "success"
        item["silhouette"] = score
        candidates.append(item)
        successful.append((score, k, labels))
    if not successful:
        raise RuntimeError("Auto-KMeans failed: no candidate K has a defined silhouette score.")
    _, selected_k, selected_labels = max(successful, key=lambda value: (value[0], -value[1]))
    return selected_labels.astype(int), {
        "method": "auto_kmeans",
        "unknown_Q_method": True,
        "uses_true_Q": False,
        "uses_true_labels": False,
        "uses_hidden_modality_id": False,
        "uses_hidden_modality_name": False,
        "uses_pca": False,
        "candidate_ks": [int(k) for k in candidate_ks],
        "selection_metric": "silhouette",
        "selection_rule": "max_silhouette",
        "tie_break": "smaller_K",
        "n_init": 10,
        "selected_k": int(selected_k),
        "estimated_Q": int(selected_k),
        "candidates": candidates,
    }


def run_gmm_bic_common_space(x: np.ndarray, seed: int, candidate_ks=GMM_BIC_CANDIDATE_KS) -> tuple[np.ndarray, dict]:
    n_samples = int(x.shape[0])
    candidates = []
    successful = []
    for k in candidate_ks:
        k = int(k)
        item = {"k": k, "status": "skipped", "bic": None}
        if k < 2 or k > n_samples:
            item["reason"] = "invalid_candidate_k_for_sample_count"
            candidates.append(item)
            continue
        try:
            model = GaussianMixture(
                n_components=k,
                random_state=int(seed),
                covariance_type=GMM_BIC_COVARIANCE_TYPE,
                n_init=GMM_BIC_N_INIT,
            )
            labels = model.fit_predict(x).astype(int)
            bic = float(model.bic(x))
        except Exception as exc:
            item["status"] = "failed"
            item["reason"] = f"{type(exc).__name__}: {exc}"
            candidates.append(item)
            continue
        item["status"] = "success"
        item["bic"] = bic
        candidates.append(item)
        successful.append((bic, k, labels))
    if not successful:
        raise RuntimeError("GMM+BIC failed: no candidate K produced a valid BIC.")
    _, selected_k, selected_labels = min(successful, key=lambda value: (value[0], value[1]))
    return selected_labels.astype(int), {
        "method": "gmm_bic",
        "unknown_Q_method": True,
        "uses_true_Q": False,
        "uses_true_labels": False,
        "uses_hidden_modality_id": False,
        "uses_hidden_modality_name": False,
        "uses_pca": False,
        "candidate_ks": [int(k) for k in candidate_ks],
        "selection_metric": "BIC",
        "selection_rule": "min_BIC",
        "tie_break": "smaller_K",
        "covariance_type": GMM_BIC_COVARIANCE_TYPE,
        "n_init": GMM_BIC_N_INIT,
        "selected_k": int(selected_k),
        "estimated_Q": int(selected_k),
        "candidates": candidates,
    }


def run_unknown_q_method(method: str, x: np.ndarray, seed: int, adaptive_cfg: dict | None = None) -> tuple[np.ndarray, dict]:
    if method == "simple_isodata":
        return run_simple_isodata_common_space(x)
    if method == "adaptive_isodata_common_space":
        return run_adaptive_common_space(x, seed, adaptive_cfg)
    if method == "auto_kmeans":
        return run_auto_kmeans_common_space(x, seed)
    if method == "gmm_bic":
        return run_gmm_bic_common_space(x, seed)
    raise ValueError(f"Unknown unknown-Q method: {method}")


def _load_true_labels_for_evaluation(cfg: dict, output_root: Path) -> tuple[np.ndarray, int]:
    clients = _load_clients(_clients_dir_for_run(cfg, output_root))
    true = np.asarray([int(client.hidden_modality_id) for client in clients], dtype=int)
    return true, int(len(np.unique(true)))


def write_prediction_csv(path: Path, client_ids: list[str], pred: np.ndarray) -> None:
    _write_csv(
        path,
        [{"client_id": client_id, "pred_cluster": int(label)} for client_id, label in zip(client_ids, pred)],
        ["client_id", "pred_cluster"],
    )


def write_run_result(
    key: RunKey,
    method: str,
    output_root: Path,
    artifact: FingerprintArtifact,
    preprocessing: dict,
    true: np.ndarray,
    pred: np.ndarray,
    method_meta: dict,
    runtime_seconds: float,
) -> dict:
    run_dir = output_root / "runs" / key.dataset / key.fold_name / key.seed_name / method
    result_path = run_dir / "result.json"
    method_meta_path = run_dir / "method_meta.json"
    if result_path.exists() and method_meta_path.exists():
        with result_path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    if run_dir.exists():
        raise FileExistsError(f"Refusing to overwrite incomplete run output: {run_dir}")
    metrics = discovery_metrics(true, pred)
    exact = (
        int(metrics["estimated_Q"]) == int(metrics["true_Q"])
        and abs(float(metrics["ARI"]) - 1.0) < 1e-12
        and abs(float(metrics["NMI"]) - 1.0) < 1e-12
        and abs(float(metrics["hungarian_ACC"]) - 1.0) < 1e-12
    )
    method_meta = {
        **method_meta,
        "method": method,
        "fingerprint_artifact": str(artifact.path),
        "fingerprint_artifact_sha256": _file_sha256(artifact.path),
        "common_preprocessing": preprocessing,
        "truth_read_after_clustering_only": method != "kmeans_q",
    }
    record = {
        "dataset": key.dataset,
        "fold": key.fold,
        "seed": int(key.seed),
        "method": method,
        "true_Q": int(metrics["true_Q"]),
        "estimated_Q": int(metrics["estimated_Q"]),
        "abs_Q_error": int(metrics["abs_Q_error"]),
        "ARI": float(metrics["ARI"]),
        "NMI": float(metrics["NMI"]),
        "Hungarian_ACC": float(metrics["hungarian_ACC"]),
        "exact_partition": bool(exact),
        "runtime_seconds": float(runtime_seconds),
        "fingerprint": FINGERPRINT_NAME,
        "fingerprint_artifact": str(artifact.path),
        "fingerprint_artifact_sha256": method_meta["fingerprint_artifact_sha256"],
        "fingerprint_dim": int(artifact.matrix.shape[1]),
        "num_clients": int(artifact.matrix.shape[0]),
        "status": "success",
    }
    write_prediction_csv(run_dir / "pred_cluster.csv", artifact.client_ids, pred)
    _write_json(method_meta_path, method_meta)
    _write_json(result_path, record)
    return record


def run_one(key: RunKey, output_root: Path, device: torch.device, batch_size: int) -> list[dict]:
    cfg = _dataset_cfg(key.dataset, key.fold, key.seed, str(device))
    set_seed(int(key.seed))
    fp_path = create_class_centroid_artifact(key, cfg, output_root, device, batch_size)
    artifact = load_frozen_fingerprint(fp_path)
    x, preprocessing = preprocess_fingerprint(artifact.matrix)
    adaptive_cfg = {**ADAPTIVE_ISODATA_PROTOCOL, **dict(cfg.get("cluster", {}).get("adaptive", {}))}

    predictions = []
    true_q = _true_q_from_protocol(key.dataset)
    start = time.perf_counter()
    pred, meta = run_kmeans_q_common_space(x, true_q, int(key.seed))
    predictions.append(("kmeans_q", pred, meta, time.perf_counter() - start))
    for method in UNKNOWN_Q_METHODS:
        start = time.perf_counter()
        pred, meta = run_unknown_q_method(method, x, int(key.seed), adaptive_cfg)
        predictions.append((method, np.asarray(pred, dtype=int), meta, time.perf_counter() - start))

    true, observed_true_q = _load_true_labels_for_evaluation(cfg, output_root)
    if int(observed_true_q) != int(true_q):
        raise ValueError(f"Protocol true_Q={true_q} does not match observed true_Q={observed_true_q}.")

    records = []
    for method, pred, meta, runtime_seconds in predictions:
        records.append(write_run_result(key, method, output_root, artifact, preprocessing, true, pred, meta, runtime_seconds))
    return records


def collect_records(output_root: Path) -> list[dict]:
    records = []
    for path in sorted((output_root / "runs").glob("*/*/*/*/result.json")):
        with path.open("r", encoding="utf-8") as handle:
            records.append(json.load(handle))
    return records


def _mean_std(values: list[float]) -> tuple[float, float, str]:
    arr = np.asarray(values, dtype=float)
    mean = float(np.mean(arr)) if len(arr) else float("nan")
    std = float(np.std(arr, ddof=0)) if len(arr) else float("nan")
    return mean, std, f"{mean:.6f}±{std:.6f}"


def aggregate(records: list[dict]) -> dict:
    by_dataset = []
    overall = []
    for dataset in sorted({str(row["dataset"]) for row in records}):
        for method in METHODS:
            rows = [row for row in records if row["dataset"] == dataset and row["method"] == method and row["status"] == "success"]
            if rows:
                by_dataset.append(_summary_row(dataset, method, rows))
    for method in METHODS:
        rows = [row for row in records if row["method"] == method and row["status"] == "success"]
        if rows:
            overall.append(_summary_row("overall", method, rows))

    method_success = {
        method: bool(
            (rows := [row for row in records if row["method"] == method and row["status"] == "success"])
            and all(int(row["abs_Q_error"]) == 0 and bool(row["exact_partition"]) for row in rows)
        )
        for method in UNKNOWN_Q_METHODS
    }
    simple_success = bool(method_success["simple_isodata"])
    adaptive_success = bool(method_success["adaptive_isodata_common_space"])
    simplest = None
    for method in ("simple_isodata", "auto_kmeans", "gmm_bic", "adaptive_isodata_common_space"):
        if method_success[method]:
            simplest = method
            break
    verdict = {
        "simple_isodata_sufficient": simple_success,
        "adaptive_needed": bool((not simple_success) and adaptive_success),
        "simplest_successful_unknown_q_method": simplest,
        "unknown_q_method_success": method_success,
    }
    return {"by_dataset": by_dataset, "overall": overall, "verdict": verdict}


def _summary_row(dataset: str, method: str, rows: list[dict]) -> dict:
    ari_mean, ari_std, ari_text = _mean_std([float(row["ARI"]) for row in rows])
    nmi_mean, nmi_std, nmi_text = _mean_std([float(row["NMI"]) for row in rows])
    acc_mean, acc_std, acc_text = _mean_std([float(row["Hungarian_ACC"]) for row in rows])
    runtime_mean, runtime_std, runtime_text = _mean_std([float(row["runtime_seconds"]) for row in rows])
    return {
        "Dataset": dataset,
        "Method": method,
        "count": int(len(rows)),
        "Q-Accuracy Rate": float(np.mean([int(row["abs_Q_error"]) == 0 for row in rows])),
        "Mean |Qhat-Q|": float(np.mean([int(row["abs_Q_error"]) for row in rows])),
        "ARI mean": ari_mean,
        "ARI std": ari_std,
        "ARI mean±std": ari_text,
        "NMI mean": nmi_mean,
        "NMI std": nmi_std,
        "NMI mean±std": nmi_text,
        "Hungarian ACC mean": acc_mean,
        "Hungarian ACC std": acc_std,
        "Hungarian ACC mean±std": acc_text,
        "Exact Partition Rate": float(np.mean([bool(row["exact_partition"]) for row in rows])),
        "Runtime mean": runtime_mean,
        "Runtime std": runtime_std,
        "Runtime mean±std": runtime_text,
    }


def write_aggregate(output_root: Path) -> dict:
    records = collect_records(output_root)
    summary = aggregate(records)
    aggregate_dir = output_root / "aggregate"
    _write_json(aggregate_dir / "records.json", {"records": records})
    record_fields = [
        "dataset",
        "fold",
        "seed",
        "method",
        "true_Q",
        "estimated_Q",
        "abs_Q_error",
        "ARI",
        "NMI",
        "Hungarian_ACC",
        "exact_partition",
        "runtime_seconds",
        "fingerprint_artifact",
        "status",
    ]
    _write_csv(aggregate_dir / "records.csv", [{field: row.get(field) for field in record_fields} for row in records], record_fields)
    _write_json(aggregate_dir / "summary.json", summary)
    summary_fields = [
        "Dataset",
        "Method",
        "count",
        "Q-Accuracy Rate",
        "Mean |Qhat-Q|",
        "ARI mean±std",
        "NMI mean±std",
        "Hungarian ACC mean±std",
        "Exact Partition Rate",
        "Runtime mean±std",
    ]
    summary_rows = summary["by_dataset"] + summary["overall"]
    _write_csv(aggregate_dir / "summary.csv", [{field: row.get(field) for field in summary_fields} for row in summary_rows], summary_fields)
    return summary


def verify_outputs(output_root: Path) -> dict:
    expected_runs = sum(1 for dataset in DATASET_PROTOCOLS for _ in formal_run_grid(dataset))
    missing_fingerprints = []
    missing_results = []
    failures = []
    for dataset in DATASET_PROTOCOLS:
        for fold, seed in formal_run_grid(dataset):
            key = RunKey(dataset=str(dataset), fold=fold, seed=int(seed))
            fp_path = output_root / "fingerprints" / key.dataset / key.fold_name / key.seed_name / f"{FINGERPRINT_NAME}.npy"
            meta_path = fp_path.with_name("fingerprint_meta.json")
            if not fp_path.exists() or not meta_path.exists():
                missing_fingerprints.append(str(fp_path))
            else:
                try:
                    artifact = load_frozen_fingerprint(fp_path)
                    if artifact.meta["construction_audit"]["uses_hidden_modality_metadata"]:
                        failures.append(f"{meta_path}: hidden modality metadata used during fingerprint construction")
                    if artifact.meta["construction_audit"]["uses_true_Q_during_fingerprint_generation"]:
                        failures.append(f"{meta_path}: true_Q used during fingerprint construction")
                except Exception as exc:
                    failures.append(f"{fp_path}: {type(exc).__name__}: {exc}")
            artifact_paths = set()
            for method in METHODS:
                run_dir = output_root / "runs" / key.dataset / key.fold_name / key.seed_name / method
                result_path = run_dir / "result.json"
                method_meta_path = run_dir / "method_meta.json"
                pred_path = run_dir / "pred_cluster.csv"
                for path in (result_path, method_meta_path, pred_path):
                    if not path.exists():
                        missing_results.append(str(path))
                if not result_path.exists() or not method_meta_path.exists():
                    continue
                with result_path.open("r", encoding="utf-8") as handle:
                    result = json.load(handle)
                with method_meta_path.open("r", encoding="utf-8") as handle:
                    method_meta = json.load(handle)
                artifact_paths.add(str(method_meta.get("fingerprint_artifact")))
                if result.get("status") != "success":
                    failures.append(f"{result_path}: status={result.get('status')!r}")
                if result.get("fingerprint") != FINGERPRINT_NAME:
                    failures.append(f"{result_path}: wrong fingerprint={result.get('fingerprint')!r}")
                expected_exact = (
                    int(result["estimated_Q"]) == int(result["true_Q"])
                    and abs(float(result["ARI"]) - 1.0) < 1e-12
                    and abs(float(result["NMI"]) - 1.0) < 1e-12
                    and abs(float(result["Hungarian_ACC"]) - 1.0) < 1e-12
                )
                if bool(result["exact_partition"]) != expected_exact:
                    failures.append(f"{result_path}: exact_partition mismatch")
                common = method_meta.get("common_preprocessing", {})
                for field in ("feature_wise_standardization", "applied_once_by_runner"):
                    if common.get(field) is not True:
                        failures.append(f"{method_meta_path}: common_preprocessing.{field} is not true")
                for field in ("pca", "dimensionality_reduction", "extra_normalization", "extra_feature_filtering"):
                    if common.get(field) is not False:
                        failures.append(f"{method_meta_path}: common_preprocessing.{field} is not false")
                if method in UNKNOWN_Q_METHODS:
                    for field in ("uses_true_Q", "uses_true_labels", "uses_hidden_modality_id", "uses_hidden_modality_name"):
                        if method_meta.get(field) is not False:
                            failures.append(f"{method_meta_path}: {field} is not false for unknown-Q method")
                if method == "kmeans_q" and method_meta.get("uses_true_Q_as_K") is not True:
                    failures.append(f"{method_meta_path}: kmeans_q missing uses_true_Q_as_K=true")
                if method == "simple_isodata" and method_meta.get("parameters") != SIMPLE_ISODATA_PARAMS:
                    failures.append(f"{method_meta_path}: Simple ISODATA params differ from frozen global params")
                if method == "adaptive_isodata_common_space":
                    preprocessing = method_meta.get("preprocessing", {})
                    if preprocessing.get("pca_enabled") is not False:
                        failures.append(f"{method_meta_path}: adaptive common-space mode used PCA")
                    if preprocessing.get("extra_feature_filtering") is not False:
                        failures.append(f"{method_meta_path}: adaptive common-space mode used extra feature filtering")
                if method == "auto_kmeans" and method_meta.get("candidate_ks") != list(AUTO_KMEANS_CANDIDATE_KS):
                    failures.append(f"{method_meta_path}: Auto-KMeans candidate set is not {AUTO_KMEANS_CANDIDATE_KS}")
                if method == "gmm_bic":
                    if method_meta.get("candidate_ks") != list(GMM_BIC_CANDIDATE_KS):
                        failures.append(f"{method_meta_path}: GMM+BIC candidate set is not {GMM_BIC_CANDIDATE_KS}")
                    if int(method_meta.get("n_init", -1)) < 10:
                        failures.append(f"{method_meta_path}: GMM+BIC n_init < 10")
            if len(artifact_paths) > 1:
                failures.append(f"{key.dataset}/{key.fold_name}/{key.seed_name}: methods used different fingerprint artifacts {sorted(artifact_paths)}")
    aggregate_files = ["records.csv", "records.json", "summary.csv", "summary.json"]
    missing_aggregate = [str(output_root / "aggregate" / name) for name in aggregate_files if not (output_root / "aggregate" / name).exists()]
    for path in [output_root / "protocol.json", output_root / "method_contract_audit.json"]:
        if not path.exists():
            failures.append(f"Missing {path}")
    records = collect_records(output_root)
    report = {
        "status": "passed" if not missing_fingerprints and not missing_results and not missing_aggregate and not failures else "failed",
        "expected_formal_runs": int(expected_runs),
        "expected_fingerprint_artifacts": int(expected_runs),
        "actual_fingerprint_artifacts": int(expected_runs - len(missing_fingerprints)),
        "expected_method_results": int(expected_runs * len(METHODS)),
        "actual_method_results": int(len(records)),
        "missing_fingerprints": missing_fingerprints,
        "missing_results": missing_results,
        "missing_aggregate_files": missing_aggregate,
        "failures": failures,
    }
    _write_json(output_root / "verification.json", report)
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
                    "true_Q_for_kmeans_q_diagnostic_only": _true_q_from_protocol(dataset),
                    "fingerprint": FINGERPRINT_NAME,
                    "fingerprint_dim": _fingerprint_shapes(num_classes, hidden_dim)[FINGERPRINT_NAME],
                    "methods": list(METHODS),
                    "fingerprint_artifact": str(output_root / "fingerprints" / dataset / fold_result_component(fold) / seed_result_component(seed) / f"{FINGERPRINT_NAME}.npy"),
                }
            )
    report = {
        "status": "passed",
        "num_runs": int(len(runs)),
        "runs": runs,
        "protocol": _protocol_payload(),
        "method_contract_audit": _method_contract_audit(),
    }
    _write_json(output_root / "protocol.json", _protocol_payload())
    _write_json(output_root / "method_contract_audit.json", _method_contract_audit())
    _write_json(output_root / "dry_run_config.json", report)
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Compare unknown-Q clustering algorithms on frozen class-centroid-distance fingerprints.")
    parser.add_argument("--results-root", default="results/c1_unknown_q_class_geometry")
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
        print(f"C1 unknown-Q class-geometry dry-run passed: runs={report['num_runs']} output={output_root}")
        return
    if args.aggregate_only:
        _write_json(output_root / "protocol.json", _protocol_payload())
        _write_json(output_root / "method_contract_audit.json", _method_contract_audit())
        summary = write_aggregate(output_root)
        print(
            "C1 unknown-Q class-geometry aggregate refreshed: "
            f"overall_methods={len(summary['overall'])} output={output_root}"
        )
        return
    if args.verify_only:
        report = verify_outputs(output_root)
        print(
            "C1 unknown-Q class-geometry verification "
            f"status={report['status']} "
            f"results={report['actual_method_results']}/{report['expected_method_results']} "
            f"fingerprints={report['actual_fingerprint_artifacts']}/{report['expected_fingerprint_artifacts']}"
        )
        if report["status"] != "passed":
            raise SystemExit(1)
        return

    _write_json(output_root / "protocol.json", _protocol_payload())
    _write_json(output_root / "method_contract_audit.json", _method_contract_audit())
    device = select_device(args.device)
    records = []
    for dataset in datasets:
        grid = selected_grid(dataset, args.folds, args.seeds)
        if not grid:
            raise ValueError(f"No formal runs selected for dataset={dataset!r}.")
        for fold, seed in grid:
            key = RunKey(dataset=safe_result_component(dataset), fold=fold, seed=int(seed))
            records.extend(run_one(key, output_root, device, int(args.batch_size)))
            print(f"finished dataset={key.dataset} fold={key.fold_name} seed={key.seed_name}")
    print(
        "C1 unknown-Q class-geometry finished: "
        f"records={len(records)} output={output_root}. "
        "Run --aggregate-only after all parallel dataset jobs finish."
    )


if __name__ == "__main__":
    main()
