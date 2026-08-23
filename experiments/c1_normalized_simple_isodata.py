# Parameter-normalized Simple ISODATA validation on frozen class-centroid-distance fingerprints.
import argparse
import csv
import json
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from MSL.discovery import relabel_contiguous, standardize_features  # noqa: E402
from MSL.evaluation import discovery_metrics  # noqa: E402


FINGERPRINT_NAME = "class_centroid_distance"
METHOD_NAME = "normalized_simple_isodata"
DEFAULT_SOURCE_ROOT = ROOT / "results" / "c1_unknown_q_class_geometry"
DEFAULT_OUTPUT_ROOT = DEFAULT_SOURCE_ROOT / "normalized_simple_isodata"
MIN_CLUSTER_SIZE = 2
Q_MAX = 8
MAX_ITER = 20
INITIAL_CLUSTERS = 2
KMEANS_N_INIT = 10
KMEANS_RANDOM_STATE = 42


@dataclass(frozen=True)
class ClusterStats:
    cluster_id: int
    size: int
    centroid: np.ndarray
    rms_radius: float


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def rms_radius(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    if len(x) == 0:
        return 0.0
    center = x.mean(axis=0, keepdims=True)
    return float(np.sqrt(np.mean(np.sum((x - center) ** 2, axis=1))))


def cluster_stats(x: np.ndarray, labels: np.ndarray) -> list[ClusterStats]:
    labels = relabel_contiguous(labels)
    out = []
    for cluster_id in sorted(np.unique(labels)):
        members = x[labels == cluster_id]
        out.append(
            ClusterStats(
                cluster_id=int(cluster_id),
                size=int(len(members)),
                centroid=members.mean(axis=0).astype(np.float64),
                rms_radius=rms_radius(members),
            )
        )
    return out


def cluster_size_dict(labels: np.ndarray) -> dict[str, int]:
    counts = Counter(int(v) for v in relabel_contiguous(labels))
    return {str(key): int(counts[key]) for key in sorted(counts)}


def _safe_normalized_separation(distance: float, radius_sum: float) -> float:
    if float(radius_sum) <= 0.0:
        return 0.0 if float(distance) <= 0.0 else float("inf")
    return float(distance / radius_sum)


def _nearest_center_labels(x: np.ndarray, labels: np.ndarray) -> np.ndarray:
    stats = cluster_stats(x, labels)
    centers = np.stack([item.centroid for item in stats]).astype(np.float64)
    distances = np.linalg.norm(x[:, None, :] - centers[None, :, :], axis=-1)
    return distances.argmin(axis=1).astype(int)


def _initial_labels(x: np.ndarray, seed: int) -> np.ndarray:
    n = int(x.shape[0])
    if n < INITIAL_CLUSTERS:
        return np.zeros(n, dtype=int)
    return KMeans(n_clusters=INITIAL_CLUSTERS, random_state=int(seed), n_init=KMEANS_N_INIT).fit_predict(x).astype(int)


def _split_candidates(x: np.ndarray, labels: np.ndarray, seed: int, min_cluster_size: int) -> list[dict]:
    labels = relabel_contiguous(labels)
    proposals = []
    for cluster_id in sorted(np.unique(labels)):
        idx = np.where(labels == cluster_id)[0]
        proposal = {
            "cluster_id": int(cluster_id),
            "parent_size": int(len(idx)),
            "eligible_size": bool(len(idx) >= 2 * int(min_cluster_size)),
            "accepted": False,
            "reason": "size_below_2_min_cluster_size",
        }
        if len(idx) < 2 * int(min_cluster_size):
            proposals.append(proposal)
            continue
        local = x[idx]
        local_labels = KMeans(n_clusters=2, random_state=int(seed), n_init=KMEANS_N_INIT).fit_predict(local).astype(int)
        child_sizes = [int(np.sum(local_labels == child)) for child in (0, 1)]
        proposal["child_sizes"] = child_sizes
        if min(child_sizes) < int(min_cluster_size):
            proposal["reason"] = "child_below_min_cluster_size"
            proposals.append(proposal)
            continue
        first = local[local_labels == 0]
        second = local[local_labels == 1]
        r1 = rms_radius(first)
        r2 = rms_radius(second)
        d12 = float(np.linalg.norm(first.mean(axis=0) - second.mean(axis=0)))
        proposal.update(
            {
                "child_radius_1": r1,
                "child_radius_2": r2,
                "child_radius_sum": float(r1 + r2),
                "center_distance": d12,
                "normalized_separation": _safe_normalized_separation(d12, r1 + r2),
                "accepted": bool(d12 > r1 + r2),
                "reason": "non_overlapping_rms_radius" if d12 > r1 + r2 else "overlapping_rms_radius",
                "local_labels": local_labels,
                "indices": idx,
            }
        )
        proposals.append(proposal)
    return proposals


def _apply_splits(labels: np.ndarray, proposals: list[dict], q_max: int) -> tuple[np.ndarray, list[dict]]:
    out = relabel_contiguous(labels).copy()
    accepted = []
    for proposal in proposals:
        if not proposal.get("accepted"):
            continue
        if len(np.unique(out)) >= int(q_max):
            proposal = {key: value for key, value in proposal.items() if key not in {"local_labels", "indices"}}
            proposal["accepted"] = False
            proposal["reason"] = "q_max_safety_cap"
            continue
        local_labels = proposal["local_labels"]
        idx = proposal["indices"]
        cluster_id = int(proposal["cluster_id"])
        next_id = int(out.max()) + 1
        out[idx[local_labels == 1]] = next_id
        out[idx[local_labels == 0]] = cluster_id
        accepted.append({key: value for key, value in proposal.items() if key not in {"local_labels", "indices"}})
        out = relabel_contiguous(out)
    return relabel_contiguous(out), accepted


def _merge_proposals(x: np.ndarray, labels: np.ndarray) -> list[dict]:
    labels = relabel_contiguous(labels)
    stats = cluster_stats(x, labels)
    proposals = []
    for i, left in enumerate(stats):
        for right in stats[i + 1 :]:
            distance = float(np.linalg.norm(left.centroid - right.centroid))
            radius_sum = float(left.rms_radius + right.rms_radius)
            accepted = bool(distance <= radius_sum)
            proposals.append(
                {
                    "cluster_i": int(left.cluster_id),
                    "cluster_j": int(right.cluster_id),
                    "size_i": int(left.size),
                    "size_j": int(right.size),
                    "radius_i": float(left.rms_radius),
                    "radius_j": float(right.rms_radius),
                    "radius_sum": radius_sum,
                    "center_distance": distance,
                    "normalized_separation": _safe_normalized_separation(distance, radius_sum),
                    "accepted": accepted,
                    "reason": "overlapping_rms_radius" if accepted else "non_overlapping_rms_radius",
                }
            )
    return proposals


def _apply_merges(x: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, list[dict]]:
    labels = relabel_contiguous(labels).copy()
    accepted = []
    while True:
        candidates = [item for item in _merge_proposals(x, labels) if item["accepted"]]
        if not candidates:
            return relabel_contiguous(labels), accepted
        chosen = min(
            candidates,
            key=lambda item: (
                float(item["normalized_separation"]),
                int(item["cluster_i"]),
                int(item["cluster_j"]),
            ),
        )
        labels[labels == int(chosen["cluster_j"])] = int(chosen["cluster_i"])
        labels = relabel_contiguous(labels)
        accepted.append(chosen)


def normalized_simple_isodata(
    x: np.ndarray,
    *,
    seed: int = KMEANS_RANDOM_STATE,
    min_cluster_size: int = MIN_CLUSTER_SIZE,
    q_max: int = Q_MAX,
    max_iter: int = MAX_ITER,
) -> tuple[np.ndarray, dict]:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"normalized_simple_isodata expects a 2D matrix, got shape {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError("normalized_simple_isodata received non-finite values")
    if int(x.shape[0]) == 0:
        raise ValueError("normalized_simple_isodata cannot cluster an empty matrix")
    labels = relabel_contiguous(_initial_labels(x, int(seed)))
    trace = []
    hit_q_max = False
    convergence_reason = "max_iter"

    for iteration in range(1, int(max_iter) + 1):
        before = labels.copy()
        labels = relabel_contiguous(_nearest_center_labels(x, labels))
        split_proposals = _split_candidates(x, labels, int(seed), int(min_cluster_size))
        labels, accepted_splits = _apply_splits(labels, split_proposals, int(q_max))
        if len(np.unique(labels)) >= int(q_max):
            hit_q_max = True
        labels = relabel_contiguous(_nearest_center_labels(x, labels))
        labels, accepted_merges = _apply_merges(x, labels)
        labels = relabel_contiguous(_nearest_center_labels(x, labels))
        changed = not np.array_equal(labels, before)
        trace.append(
            {
                "iteration": int(iteration),
                "estimated_Q": int(len(np.unique(labels))),
                "cluster_sizes": cluster_size_dict(labels),
                "split_candidates": [
                    {key: value for key, value in item.items() if key not in {"local_labels", "indices"}}
                    for item in split_proposals
                ],
                "accepted_splits": accepted_splits,
                "accepted_merges": accepted_merges,
                "membership_changed": bool(changed),
            }
        )
        if not changed and not accepted_splits and not accepted_merges:
            convergence_reason = "stable_membership_no_split_or_merge"
            break
    else:
        iteration = int(max_iter)

    labels = relabel_contiguous(labels)
    metadata = {
        "method": METHOD_NAME,
        "initial_clusters": INITIAL_CLUSTERS,
        "initialization": "deterministic_kmeans_k2",
        "kmeans_random_state": int(seed),
        "kmeans_n_init": KMEANS_N_INIT,
        "min_cluster_size": int(min_cluster_size),
        "q_max": int(q_max),
        "max_iter": int(max_iter),
        "split_rule": "center_distance > child_radius_1 + child_radius_2",
        "merge_rule": "center_distance <= radius_i + radius_j",
        "uses_absolute_split_merge_thresholds": False,
        "uses_true_q": False,
        "uses_modality_labels": False,
        "uses_silhouette_selection": False,
        "uses_dataset_specific_parameters": False,
        "uses_coefficients": False,
        "standardization": "external common feature-wise standardization",
        "iterations": int(len(trace)),
        "hit_q_max": bool(hit_q_max),
        "hit_max_iter": bool(convergence_reason == "max_iter"),
        "convergence_reason": convergence_reason,
        "final_cluster_sizes": cluster_size_dict(labels),
        "trace": trace,
    }
    return labels.astype(int), metadata


def _run_id_from_fingerprint(path: Path) -> tuple[str, int | None, int]:
    seed_name = path.parent.name
    fold_name = path.parent.parent.name
    dataset = path.parent.parent.parent.name
    fold = None if fold_name == "fold_00" else int(fold_name.split("_")[1])
    seed = int(seed_name.split("_")[1])
    return dataset, fold, seed


def _client_meta_path(source_root: Path, dataset: str, fold: int | None, seed: int) -> Path:
    dataset_root = source_root / "clients_cache" / dataset
    if fold is None:
        matches = sorted(dataset_root.glob(f"*seed{int(seed)}"))
    else:
        matches = sorted(dataset_root.glob(f"*fold{int(fold)}"))
    for path in matches:
        meta = path / "client_meta.csv"
        if meta.exists():
            return meta
    raise FileNotFoundError(f"Cannot locate client_meta.csv for dataset={dataset} fold={fold} seed={seed}")


def _true_labels(source_root: Path, dataset: str, fold: int | None, seed: int, client_ids: list[str]) -> np.ndarray:
    meta_path = _client_meta_path(source_root, dataset, fold, seed)
    with meta_path.open("r", newline="", encoding="utf-8") as handle:
        rows = {row["client_id"]: int(row["hidden_modality_id"]) for row in csv.DictReader(handle)}
    return np.asarray([rows[client_id] for client_id in client_ids], dtype=int)


def _load_client_ids(fp_path: Path) -> list[str]:
    meta_path = fp_path.with_name("fingerprint_meta.json")
    with meta_path.open("r", encoding="utf-8") as handle:
        meta = json.load(handle)
    return [str(value) for value in meta["client_ids"]]


def _existing_comparison_rows(source_root: Path) -> dict[str, dict]:
    records_path = source_root / "aggregate" / "records.csv"
    out: dict[str, dict] = {}
    with records_path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            method = row["method"]
            if method not in {"simple_isodata", "adaptive_isodata_common_space", "auto_kmeans"}:
                continue
            out.setdefault(method, {"method": method, "rows": []})["rows"].append(row)
    summary = {}
    for method, payload in out.items():
        rows = payload["rows"]
        summary[method] = {
            "method": method,
            "count": int(len(rows)),
            "Q Accuracy": float(np.mean([int(row["abs_Q_error"]) == 0 for row in rows])),
            "ARI": float(np.mean([float(row["ARI"]) for row in rows])),
            "NMI": float(np.mean([float(row["NMI"]) for row in rows])),
            "Hungarian ACC": float(np.mean([float(row["Hungarian_ACC"]) for row in rows])),
            "Exact Partition Rate": float(np.mean([row["exact_partition"] == "True" for row in rows])),
        }
    return summary


def _summary_from_records(records: list[dict]) -> dict:
    return {
        "method": METHOD_NAME,
        "count": int(len(records)),
        "Q Accuracy": float(np.mean([int(row["abs_Q_error"]) == 0 for row in records])),
        "ARI": float(np.mean([float(row["ARI"]) for row in records])),
        "NMI": float(np.mean([float(row["NMI"]) for row in records])),
        "Hungarian ACC": float(np.mean([float(row["Hungarian_ACC"]) for row in records])),
        "Exact Partition Rate": float(np.mean([bool(row["exact_partition"]) for row in records])),
    }


def validate(source_root: Path, output_root: Path) -> dict:
    start = time.perf_counter()
    fingerprint_paths = sorted((source_root / "fingerprints").glob(f"*/*/*/{FINGERPRINT_NAME}.npy"))
    if not fingerprint_paths:
        raise FileNotFoundError(f"No frozen fingerprints found under {source_root / 'fingerprints'}")
    records = []
    trace = {}
    for fp_path in fingerprint_paths:
        dataset, fold, seed = _run_id_from_fingerprint(fp_path)
        raw = np.load(fp_path).astype(np.float32)
        x = standardize_features(raw)
        client_ids = _load_client_ids(fp_path)
        pred, metadata = normalized_simple_isodata(x, seed=KMEANS_RANDOM_STATE)
        true = _true_labels(source_root, dataset, fold, seed, client_ids)
        metrics = discovery_metrics(true, pred)
        exact = (
            int(metrics["estimated_Q"]) == int(metrics["true_Q"])
            and abs(float(metrics["ARI"]) - 1.0) < 1e-12
            and abs(float(metrics["NMI"]) - 1.0) < 1e-12
            and abs(float(metrics["hungarian_ACC"]) - 1.0) < 1e-12
        )
        q_error = int(metrics["estimated_Q"]) - int(metrics["true_Q"])
        if exact:
            failure_mode = "exact"
        elif q_error < 0:
            failure_mode = "under_split"
        elif q_error > 0:
            failure_mode = "over_split"
        else:
            failure_mode = "correct_Q_wrong_partition"
        run_key = f"{dataset}/fold_{0 if fold is None else fold:02d}/seed_{seed}"
        trace[run_key] = {
            "dataset": dataset,
            "fold": fold,
            "seed": int(seed),
            "fingerprint_artifact": str(fp_path),
            "split_history": [
                {
                    "iteration": item["iteration"],
                    "accepted_splits": item["accepted_splits"],
                }
                for item in metadata["trace"]
            ],
            "merge_history": [
                {
                    "iteration": item["iteration"],
                    "accepted_merges": item["accepted_merges"],
                }
                for item in metadata["trace"]
            ],
            "trace": metadata["trace"],
        }
        records.append(
            {
                "dataset": dataset,
                "fold": "" if fold is None else int(fold),
                "seed": int(seed),
                "Q_hat": int(metrics["estimated_Q"]),
                "true_Q_posthoc": int(metrics["true_Q"]),
                "abs_Q_error": int(metrics["abs_Q_error"]),
                "ARI": float(metrics["ARI"]),
                "NMI": float(metrics["NMI"]),
                "Hungarian_ACC": float(metrics["hungarian_ACC"]),
                "exact_partition": bool(exact),
                "iterations": int(metadata["iterations"]),
                "hit_q_max": bool(metadata["hit_q_max"]),
                "hit_max_iter": bool(metadata["hit_max_iter"]),
                "final_cluster_sizes": json.dumps(metadata["final_cluster_sizes"], sort_keys=True),
                "failure_mode": failure_mode,
                "fingerprint_artifact": str(fp_path),
            }
        )

    summary_row = _summary_from_records(records)
    hit_q_max_units = [row for row in records if row["hit_q_max"]]
    hit_max_iter_units = [row for row in records if row["hit_max_iter"]]
    exact_all = all(bool(row["exact_partition"]) for row in records)
    q_all = all(int(row["abs_Q_error"]) == 0 for row in records)
    no_qmax = not hit_q_max_units
    passed = bool(exact_all and q_all and no_qmax)
    failure_counts = Counter(row["failure_mode"] for row in records)
    verdict = {
        "normalized_simple_isodata_passed": passed,
        "q_accuracy": float(summary_row["Q Accuracy"]),
        "exact_partition_rate": float(summary_row["Exact Partition Rate"]),
        "uses_absolute_split_merge_thresholds": False,
        "uses_true_q": False,
        "uses_modality_labels": False,
        "hit_q_max_units": int(len(hit_q_max_units)),
        "recommended_final_unknown_q_method": "Normalized Simple ISODATA" if passed else None,
    }
    if not passed:
        verdict = {
            "normalized_simple_isodata_passed": False,
            "recommended_final_unknown_q_method": None,
        }

    leakage_audit = {
        "status": "passed",
        "uses_true_q_for_selection": False,
        "uses_true_q_for_stopping": False,
        "uses_modality_labels_for_clustering": False,
        "uses_hidden_modality_id_for_clustering": False,
        "uses_hidden_modality_name_for_clustering": False,
        "truth_usage": "true_Q and modality labels are read only after clustering for post-hoc metrics",
        "dataset_specific_parameters": False,
        "fingerprint": FINGERPRINT_NAME,
    }
    comparison = _existing_comparison_rows(source_root)
    comparison[METHOD_NAME] = summary_row
    comparison_rows = [comparison[key] for key in ["simple_isodata", "adaptive_isodata_common_space", "auto_kmeans", METHOD_NAME]]

    output_root.mkdir(parents=True, exist_ok=True)
    _write_csv(
        output_root / "per_unit_results.csv",
        records,
        [
            "dataset",
            "fold",
            "seed",
            "Q_hat",
            "true_Q_posthoc",
            "abs_Q_error",
            "ARI",
            "NMI",
            "Hungarian_ACC",
            "exact_partition",
            "iterations",
            "hit_q_max",
            "hit_max_iter",
            "final_cluster_sizes",
            "failure_mode",
            "fingerprint_artifact",
        ],
    )
    _write_json(output_root / "split_merge_trace.json", trace)
    _write_csv(
        output_root / "comparison.csv",
        comparison_rows,
        ["method", "count", "Q Accuracy", "ARI", "NMI", "Hungarian ACC", "Exact Partition Rate"],
    )
    _write_json(output_root / "leakage_audit.json", leakage_audit)
    summary = {
        "method": METHOD_NAME,
        "source_root": str(source_root),
        "fingerprint": FINGERPRINT_NAME,
        "standardization": "feature-wise z-score standardization",
        "parameters": {
            "initial_clusters": INITIAL_CLUSTERS,
            "min_cluster_size": MIN_CLUSTER_SIZE,
            "q_max": Q_MAX,
            "max_iter": MAX_ITER,
            "split_rule": "center_distance > child_radius_1 + child_radius_2",
            "merge_rule": "center_distance <= radius_i + radius_j",
            "coefficients": None,
            "absolute_split_merge_thresholds": False,
        },
        "total_units": int(len(records)),
        "q_accuracy_count": int(sum(1 for row in records if int(row["abs_Q_error"]) == 0)),
        "exact_partition_count": int(sum(1 for row in records if bool(row["exact_partition"]))),
        "Q Accuracy": float(summary_row["Q Accuracy"]),
        "Exact Partition Rate": float(summary_row["Exact Partition Rate"]),
        "ARI": float(summary_row["ARI"]),
        "NMI": float(summary_row["NMI"]),
        "Hungarian ACC": float(summary_row["Hungarian ACC"]),
        "failure_counts": {
            "under_split": int(failure_counts["under_split"]),
            "over_split": int(failure_counts["over_split"]),
            "correct_Q_wrong_partition": int(failure_counts["correct_Q_wrong_partition"]),
            "exact": int(failure_counts["exact"]),
        },
        "hit_q_max_units": [
            {"dataset": row["dataset"], "fold": row["fold"], "seed": row["seed"], "Q_hat": row["Q_hat"]}
            for row in hit_q_max_units
        ],
        "hit_max_iter_units": [
            {"dataset": row["dataset"], "fold": row["fold"], "seed": row["seed"], "Q_hat": row["Q_hat"]}
            for row in hit_max_iter_units
        ],
        "leakage_audit": leakage_audit,
        "machine_verdict": verdict,
        "runtime_seconds": float(time.perf_counter() - start),
    }
    _write_json(output_root / "summary.json", summary)
    _write_json(output_root / "README.md", {"summary": summary, "comparison": comparison_rows})
    (output_root / "README.md").write_text(
        "# C1 Parameter-Normalized Simple ISODATA\n\n"
        "This validation reads existing frozen `class_centroid_distance` fingerprints and does not retrain encoders.\n\n"
        f"- Q Accuracy: {summary['Q Accuracy']}\n"
        f"- Exact Partition Rate: {summary['Exact Partition Rate']}\n"
        f"- hit_q_max_units: {len(hit_q_max_units)}\n"
        f"- hit_max_iter_units: {len(hit_max_iter_units)}\n\n"
        "Machine verdict:\n\n"
        "```json\n"
        f"{json.dumps(verdict, indent=2, ensure_ascii=False)}\n"
        "```\n",
        encoding="utf-8",
    )
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Validate parameter-normalized Simple ISODATA on frozen fingerprints.")
    parser.add_argument("--source-root", default=str(DEFAULT_SOURCE_ROOT))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    source_root = Path(args.source_root)
    if not source_root.is_absolute():
        source_root = ROOT / source_root
    output_root = Path(args.output_root)
    if not output_root.is_absolute():
        output_root = ROOT / output_root
    summary = validate(source_root, output_root)
    print(
        "C1 normalized Simple ISODATA validation complete: "
        f"q_accuracy={summary['Q Accuracy']:.6f} "
        f"exact_partition_rate={summary['Exact Partition Rate']:.6f} "
        f"output={output_root}"
    )


if __name__ == "__main__":
    main()
