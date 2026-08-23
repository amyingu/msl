# Canonical-style ISODATA / ISOCLUS implementation for C1 frozen fingerprints.
import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from MSL.discovery import relabel_contiguous, standardize_features  # noqa: E402


FINGERPRINT_NAME = "class_centroid_distance"
DEFAULT_SOURCE_ROOT = ROOT / "results" / "c1_unknown_q_class_geometry"
DEFAULT_OUTPUT_ROOT = DEFAULT_SOURCE_ROOT / "canonical_isodata" / "implementation_validation"
DEFAULT_DATASET = "iemocap"


@dataclass(frozen=True)
class CanonicalISODATAParams:
    initial_clusters: int = 2
    min_cluster_size: int = 2
    max_iter: int = 20
    q_max: int = 8
    split_std_threshold: float = 0.8
    merge_center_distance_threshold: float = 0.75
    split_gamma: float = 0.5
    p_max: int = 2
    schedule: str = "alternate_split_merge"
    bootstrap_min_clusters: int = 2
    random_state: int = 42


@dataclass
class ClusterStats:
    cluster_id: int
    size: int
    centroid: np.ndarray
    delta_j: float
    sigma: np.ndarray
    sigma_max: float
    sigma_max_index: int


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def cluster_sizes(labels: np.ndarray) -> dict[str, int]:
    labels = relabel_contiguous(labels)
    return {str(int(k)): int(np.sum(labels == k)) for k in sorted(np.unique(labels))}


def cluster_stats_payload(stats: list[ClusterStats]) -> list[dict]:
    return [
        {
            "cluster_id": int(stat.cluster_id),
            "size": int(stat.size),
            "delta_j": float(stat.delta_j),
            "sigma_max": float(stat.sigma_max),
            "sigma_max_index": int(stat.sigma_max_index),
            "centroid": stat.centroid.tolist(),
            "sigma": stat.sigma.tolist(),
        }
        for stat in stats
    ]


def compute_cluster_stats(x: np.ndarray, labels: np.ndarray) -> tuple[list[ClusterStats], float]:
    labels = relabel_contiguous(labels)
    stats: list[ClusterStats] = []
    weighted_delta = 0.0
    for cluster_id in sorted(np.unique(labels)):
        members = x[labels == cluster_id]
        centroid = members.mean(axis=0)
        distances = np.linalg.norm(members - centroid[None, :], axis=1)
        delta_j = float(np.mean(distances)) if len(members) else 0.0
        sigma = members.std(axis=0) if len(members) else np.zeros(x.shape[1], dtype=float)
        sigma_max_index = int(np.argmax(sigma)) if len(sigma) else 0
        stat = ClusterStats(
            cluster_id=int(cluster_id),
            size=int(len(members)),
            centroid=centroid.astype(float),
            delta_j=delta_j,
            sigma=sigma.astype(float),
            sigma_max=float(sigma[sigma_max_index]) if len(sigma) else 0.0,
            sigma_max_index=sigma_max_index,
        )
        stats.append(stat)
        weighted_delta += float(stat.size) * delta_j
    global_delta = weighted_delta / max(1, int(len(labels)))
    return stats, float(global_delta)


def assign_to_centers(x: np.ndarray, centers: np.ndarray) -> np.ndarray:
    distances = np.linalg.norm(x[:, None, :] - centers[None, :, :], axis=-1)
    return distances.argmin(axis=1).astype(int)


def centers_from_labels(x: np.ndarray, labels: np.ndarray) -> np.ndarray:
    labels = relabel_contiguous(labels)
    return np.stack([x[labels == cluster_id].mean(axis=0) for cluster_id in sorted(np.unique(labels))]).astype(float)


def repair_small_clusters(x: np.ndarray, labels: np.ndarray, min_cluster_size: int) -> np.ndarray:
    labels = relabel_contiguous(labels).copy()
    while True:
        counts = np.bincount(labels)
        small = [int(idx) for idx, count in enumerate(counts) if 0 < int(count) < int(min_cluster_size)]
        if not small or len(counts) <= 1:
            return relabel_contiguous(labels)
        centers = centers_from_labels(x, labels)
        source = small[0]
        source_center = centers[source]
        keep = [idx for idx, count in enumerate(counts) if idx != source and count > 0]
        target = min(keep, key=lambda idx: float(np.linalg.norm(source_center - centers[idx])))
        labels[labels == source] = target
        labels = relabel_contiguous(labels)


def assignment_update_phase(x: np.ndarray, labels: np.ndarray, min_cluster_size: int) -> tuple[np.ndarray, list[ClusterStats], float]:
    labels = relabel_contiguous(labels)
    labels = assign_to_centers(x, centers_from_labels(x, labels))
    labels = repair_small_clusters(x, labels, min_cluster_size)
    labels = assign_to_centers(x, centers_from_labels(x, labels))
    labels = relabel_contiguous(labels)
    stats, global_delta = compute_cluster_stats(x, labels)
    return labels, stats, global_delta


def initial_labels(x: np.ndarray, params: CanonicalISODATAParams) -> np.ndarray:
    k = max(1, min(int(params.initial_clusters), int(params.q_max), int(len(x))))
    if k == 1:
        return np.zeros(len(x), dtype=int)
    return KMeans(n_clusters=k, random_state=int(params.random_state), n_init=10).fit_predict(x).astype(int)


def split_phase_allowed(iteration: int, q: int, params: CanonicalISODATAParams) -> bool:
    if q >= int(params.q_max):
        return False
    if params.schedule == "alternate_split_merge":
        return bool(iteration % 2 == 1)
    if params.schedule == "split_then_merge_alternating":
        return bool(iteration % 2 == 1)
    raise ValueError(f"Unknown schedule: {params.schedule}")


def merge_phase_allowed(iteration: int, q: int, params: CanonicalISODATAParams) -> bool:
    if q <= 1:
        return False
    if q >= int(params.q_max):
        return True
    if params.schedule == "alternate_split_merge":
        return bool(iteration % 2 == 0)
    if params.schedule == "split_then_merge_alternating":
        return bool(iteration % 2 == 0)
    raise ValueError(f"Unknown schedule: {params.schedule}")


def eligible_split_stats(stats: list[ClusterStats], global_delta: float, params: CanonicalISODATAParams) -> list[dict]:
    out = []
    bootstrap_guard = bool(len(stats) < int(params.bootstrap_min_clusters))
    for stat in stats:
        size_guard = bool(stat.size >= 2 * (int(params.min_cluster_size) + 1))
        std_guard = bool(stat.sigma_max > float(params.split_std_threshold))
        dispersion_guard = bool(stat.delta_j > float(global_delta))
        dispersion_or_bootstrap_guard = bool(dispersion_guard or bootstrap_guard)
        accepted = bool(size_guard and std_guard and dispersion_or_bootstrap_guard)
        out.append(
            {
                "cluster_id": int(stat.cluster_id),
                "size": int(stat.size),
                "sigma_max": float(stat.sigma_max),
                "sigma_max_index": int(stat.sigma_max_index),
                "delta_j": float(stat.delta_j),
                "global_delta": float(global_delta),
                "size_guard": size_guard,
                "std_guard": std_guard,
                "dispersion_guard": dispersion_guard,
                "bootstrap_cluster_count_guard": bootstrap_guard,
                "dispersion_or_bootstrap_guard": dispersion_or_bootstrap_guard,
                "eligible": accepted,
            }
        )
    return out


def split_centers(stat: ClusterStats, gamma: float) -> tuple[np.ndarray, np.ndarray]:
    plus = stat.centroid.copy()
    minus = stat.centroid.copy()
    offset = float(gamma) * float(stat.sigma[stat.sigma_max_index])
    plus[stat.sigma_max_index] += offset
    minus[stat.sigma_max_index] -= offset
    return plus, minus


def apply_best_split(x: np.ndarray, labels: np.ndarray, stats: list[ClusterStats], global_delta: float, params: CanonicalISODATAParams) -> tuple[np.ndarray, dict | None]:
    proposals = eligible_split_stats(stats, global_delta, params)
    eligible = [item for item in proposals if item["eligible"]]
    if not eligible:
        return labels, {"accepted": False, "candidates": proposals, "reason": "no_eligible_split"}
    chosen = max(eligible, key=lambda item: (float(item["sigma_max"]), float(item["delta_j"]), int(item["size"])))
    stat = next(item for item in stats if int(item.cluster_id) == int(chosen["cluster_id"]))
    plus, minus = split_centers(stat, params.split_gamma)
    out = relabel_contiguous(labels).copy()
    idx = np.where(out == int(stat.cluster_id))[0]
    child = assign_to_centers(x[idx], np.stack([minus, plus]))
    next_id = int(out.max()) + 1
    out[idx[child == 0]] = int(stat.cluster_id)
    out[idx[child == 1]] = next_id
    out = relabel_contiguous(out)
    if len(np.unique(out)) > int(params.q_max):
        return labels, {"accepted": False, "candidates": proposals, "reason": "q_max_safety_cap"}
    return out, {
        "accepted": True,
        "candidates": proposals,
        "chosen": chosen,
        "split_gamma": float(params.split_gamma),
        "minus_center": minus.tolist(),
        "plus_center": plus.tolist(),
    }


def merge_candidates(stats: list[ClusterStats], threshold: float) -> list[dict]:
    candidates = []
    for i, left in enumerate(stats):
        for right in stats[i + 1 :]:
            distance = float(np.linalg.norm(left.centroid - right.centroid))
            if distance < float(threshold):
                candidates.append(
                    {
                        "cluster_i": int(left.cluster_id),
                        "cluster_j": int(right.cluster_id),
                        "distance": distance,
                        "size_i": int(left.size),
                        "size_j": int(right.size),
                        "weighted_centroid": weighted_merge_centroid(left, right).tolist(),
                    }
                )
    return sorted(candidates, key=lambda item: (float(item["distance"]), int(item["cluster_i"]), int(item["cluster_j"])))


def weighted_merge_centroid(left: ClusterStats, right: ClusterStats) -> np.ndarray:
    return (left.size * left.centroid + right.size * right.centroid) / max(1, left.size + right.size)


def apply_merge_phase(labels: np.ndarray, stats: list[ClusterStats], params: CanonicalISODATAParams) -> tuple[np.ndarray, dict]:
    labels = relabel_contiguous(labels).copy()
    candidates = merge_candidates(stats, params.merge_center_distance_threshold)
    used: set[int] = set()
    accepted = []
    for item in candidates:
        if len(accepted) >= int(params.p_max):
            break
        i = int(item["cluster_i"])
        j = int(item["cluster_j"])
        if i in used or j in used:
            continue
        labels[labels == j] = i
        used.update({i, j})
        accepted.append(item)
    return relabel_contiguous(labels), {"accepted": bool(accepted), "candidates": candidates, "accepted_merges": accepted, "p_max": int(params.p_max)}


def canonical_isodata(x: np.ndarray, params: CanonicalISODATAParams | None = None) -> tuple[np.ndarray, dict]:
    params = CanonicalISODATAParams() if params is None else params
    x = np.asarray(x, dtype=float)
    if x.ndim != 2:
        raise ValueError(f"canonical_isodata expects 2D matrix, got {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError("canonical_isodata received non-finite values")
    if len(x) == 0:
        raise ValueError("canonical_isodata cannot cluster empty input")
    labels = relabel_contiguous(initial_labels(x, params))
    trace = []
    hit_q_max = False
    convergence_reason = "max_iter"
    for iteration in range(1, int(params.max_iter) + 1):
        before = labels.copy()
        labels, stats, global_delta = assignment_update_phase(x, labels, params.min_cluster_size)
        split_info = {"accepted": False, "reason": "phase_not_allowed"}
        merge_info = {"accepted": False, "reason": "phase_not_allowed"}
        phase = "split" if split_phase_allowed(iteration, len(stats), params) else "merge"
        if phase == "split":
            labels, split_info = apply_best_split(x, labels, stats, global_delta, params)
            if split_info.get("accepted"):
                labels, stats, global_delta = assignment_update_phase(x, labels, params.min_cluster_size)
        elif merge_phase_allowed(iteration, len(stats), params):
            labels, merge_info = apply_merge_phase(labels, stats, params)
            if merge_info.get("accepted"):
                labels, stats, global_delta = assignment_update_phase(x, labels, params.min_cluster_size)
        hit_q_max = bool(hit_q_max or len(np.unique(labels)) >= int(params.q_max))
        changed = not np.array_equal(labels, before)
        trace.append(
            {
                "iteration": int(iteration),
                "phase": phase,
                "estimated_Q": int(len(np.unique(labels))),
                "global_delta": float(global_delta),
                "cluster_sizes": cluster_sizes(labels),
                "cluster_stats": cluster_stats_payload(stats),
                "split": split_info,
                "merge": merge_info,
                "membership_changed": bool(changed),
            }
        )
        if not changed and not split_info.get("accepted") and not merge_info.get("accepted"):
            convergence_reason = "stable_membership_no_split_or_merge"
            break
    labels = relabel_contiguous(labels)
    return labels.astype(int), {
        "method": "canonical_isodata",
        "parameters": params.__dict__,
        "estimated_Q": int(len(np.unique(labels))),
        "final_cluster_sizes": cluster_sizes(labels),
        "iterations": int(len(trace)),
        "hit_q_max": bool(hit_q_max),
        "hit_max_iter": bool(convergence_reason == "max_iter"),
        "convergence_reason": convergence_reason,
        "trace": trace,
        "needs_calibration": True,
        "uses_true_Q": False,
        "uses_modality_labels": False,
    }


def canonical_semantics() -> dict:
    return {
        "uses_Delta_j": True,
        "uses_global_Delta": True,
        "uses_dispersion_split_guard": True,
        "uses_size_split_guard": True,
        "uses_center_perturbation_split": True,
        "uses_Pmax": True,
        "prevents_multi_merge_same_phase": True,
        "reassigns_after_split": True,
        "reassigns_after_merge": True,
        "uses_controlled_split_merge_scheduling": True,
        "uses_true_Q": False,
        "uses_modality_labels": False,
        "unknown_Q_adaptation": "controlled alternate split/merge phases with q_max as safety cap and bootstrap_min_clusters=2 for initial one-cluster startup; no nominal desired true-Q is used",
        "faithful_canonical_components": [
            "Delta_j",
            "weighted global Delta",
            "std + size + dispersion split guards",
            "center +/- gamma*sigma split construction",
            "distance-sorted merge candidates",
            "P_max",
            "single merge participation per phase",
        ],
    }


def first_fingerprint(source_root: Path, dataset: str) -> Path:
    paths = sorted((source_root / "fingerprints" / dataset).glob(f"*/*/{FINGERPRINT_NAME}.npy"))
    if not paths:
        raise FileNotFoundError(f"No {FINGERPRINT_NAME} fingerprint found for dataset={dataset}")
    return paths[0]


def run_smoke(args) -> dict:
    source_root = Path(args.source_root)
    if not source_root.is_absolute():
        source_root = ROOT / source_root
    output_root = Path(args.output_root)
    if not output_root.is_absolute():
        output_root = ROOT / output_root
    fp_path = first_fingerprint(source_root, args.dataset)
    x = standardize_features(np.load(fp_path).astype(np.float32))
    params = CanonicalISODATAParams(
        initial_clusters=int(args.initial_clusters),
        min_cluster_size=int(args.min_cluster_size),
        max_iter=int(args.max_iter),
        q_max=int(args.q_max),
        split_std_threshold=float(args.split_std_threshold),
        merge_center_distance_threshold=float(args.merge_distance_threshold),
        split_gamma=float(args.split_gamma),
        p_max=int(args.p_max),
        schedule=str(args.schedule),
        bootstrap_min_clusters=int(args.bootstrap_min_clusters),
    )
    labels, meta = canonical_isodata(x, params)
    smoke = {
        "status": "passed",
        "not_formal_result": True,
        "dry_run": bool(args.dry_run),
        "dataset": args.dataset,
        "fingerprint": str(fp_path),
        "estimated_Q": int(len(np.unique(labels))),
        "metadata": meta,
        "artifact_schema": ["summary.json", "canonical_semantics.json", "smoke_result.json", "README.md"],
    }
    write_json(output_root / "canonical_semantics.json", canonical_semantics())
    write_json(output_root / "smoke_result.json", smoke)
    write_json(
        output_root / "summary.json",
        {
            "implementation_passed": True,
            "targeted_validation_only": True,
            "not_formal_result": True,
            "dry_run": bool(args.dry_run),
            "canonical_semantics": canonical_semantics(),
            "parameters": params.__dict__,
            "smoke": {"status": "passed", "dataset": args.dataset, "estimated_Q": int(len(np.unique(labels)))},
            "next_stage_cli_ready": True,
        },
    )
    (output_root / "README.md").write_text(
        "# Canonical ISODATA Implementation Validation\n\n"
        "This artifact is a small deterministic smoke validation on one frozen fingerprint. It is NOT a formal C1 result, "
        "does not tune parameters, and does not run a 23-unit benchmark or parameter grid.\n",
        encoding="utf-8",
    )
    return smoke


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Canonical-style ISODATA smoke runner for frozen C1 fingerprints.")
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--source-root", default=str(DEFAULT_SOURCE_ROOT))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--split-std-threshold", type=float, default=0.8)
    parser.add_argument("--merge-distance-threshold", type=float, default=0.75)
    parser.add_argument("--split-gamma", type=float, default=0.5)
    parser.add_argument("--p-max", type=int, default=2)
    parser.add_argument("--initial-clusters", type=int, default=2)
    parser.add_argument("--q-max", type=int, default=8)
    parser.add_argument("--min-cluster-size", type=int, default=2)
    parser.add_argument("--max-iter", type=int, default=20)
    parser.add_argument("--schedule", default="alternate_split_merge", choices=["alternate_split_merge", "split_then_merge_alternating"])
    parser.add_argument("--bootstrap-min-clusters", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    smoke = run_smoke(args)
    print(
        "C1 canonical ISODATA smoke validation complete: "
        f"dataset={smoke['dataset']} estimated_Q={smoke['estimated_Q']} output={Path(args.output_root)}"
    )


if __name__ == "__main__":
    main()
