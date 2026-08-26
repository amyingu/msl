"""Canonical-style ISODATA adapted for unknown-modality discovery."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# FROZEN_ISODATA_THRESHOLDS: dict[str, tuple[float, float]] = {}

FROZEN_ISODATA_THRESHOLDS: dict[str, tuple[float, float]] = {
    "uci_har": (0.43061120212078097, 0.48642109632492064),
    # "mhealth": (0.123456, 1.234567),
    # "pamap2": (0.123456, 1.234567),
    # "iemocap": (0.123456, 1.234567),
}

@dataclass(frozen=True)
class ISODATAParams:
    split_std_threshold: float
    merge_center_distance_threshold: float
    initial_clusters: int = 1
    bootstrap_min_clusters: int = 2
    q_max: int = 8
    min_cluster_size: int = 2
    max_iter: int = 20
    p_max: int = 2
    split_gamma: float = 0.5
    schedule: str = "alternate_split_merge"
    random_state: int = 42


def frozen_params_for_dataset(dataset: str) -> ISODATAParams:
    if dataset not in FROZEN_ISODATA_THRESHOLDS:
        raise RuntimeError(
            f"ISODATA thresholds for dataset={dataset!r} are not frozen. "
            "Run development search and obtain approval before formal ISODATA discovery."
        )
    split, merge = FROZEN_ISODATA_THRESHOLDS[dataset]
    return ISODATAParams(float(split), float(merge))


def relabel_contiguous(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels, dtype=int)
    mapping = {old: new for new, old in enumerate(sorted(np.unique(labels)))}
    return np.asarray([mapping[int(value)] for value in labels], dtype=int)


def assign_to_centers(x: np.ndarray, centers: np.ndarray) -> np.ndarray:
    distances = np.linalg.norm(x[:, None, :] - centers[None, :, :], axis=-1)
    return distances.argmin(axis=1).astype(int)


def centers_from_labels(x: np.ndarray, labels: np.ndarray) -> np.ndarray:
    labels = relabel_contiguous(labels)
    return np.stack([x[labels == k].mean(axis=0) for k in sorted(np.unique(labels))]).astype(float)


def repair_small_clusters(x: np.ndarray, labels: np.ndarray, min_cluster_size: int) -> np.ndarray:
    labels = relabel_contiguous(labels).copy()
    while True:
        counts = np.bincount(labels)
        small = [idx for idx, count in enumerate(counts) if 0 < count < int(min_cluster_size)]
        if not small or len(counts) <= 1:
            return relabel_contiguous(labels)
        centers = centers_from_labels(x, labels)
        source = int(small[0])
        targets = [idx for idx, count in enumerate(counts) if idx != source and count > 0]
        target = min(targets, key=lambda idx: float(np.linalg.norm(centers[source] - centers[idx])))
        labels[labels == source] = target
        labels = relabel_contiguous(labels)


def cluster_stats(x: np.ndarray, labels: np.ndarray) -> tuple[list[dict], float]:
    labels = relabel_contiguous(labels)
    stats = []
    weighted_delta = 0.0
    for cluster_id in sorted(np.unique(labels)):
        members = x[labels == cluster_id]
        centroid = members.mean(axis=0)
        distances = np.linalg.norm(members - centroid[None, :], axis=1)
        delta_j = float(distances.mean()) if len(members) else 0.0
        sigma = members.std(axis=0) if len(members) else np.zeros(x.shape[1], dtype=float)
        sigma_idx = int(np.argmax(sigma)) if len(sigma) else 0
        item = {
            "cluster_id": int(cluster_id),
            "size": int(len(members)),
            "centroid": centroid,
            "delta_j": delta_j,
            "sigma": sigma,
            "sigma_max": float(sigma[sigma_idx]) if len(sigma) else 0.0,
            "sigma_max_index": sigma_idx,
        }
        stats.append(item)
        weighted_delta += len(members) * delta_j
    return stats, float(weighted_delta / max(1, len(labels)))


def assignment_update(x: np.ndarray, labels: np.ndarray, params: ISODATAParams) -> tuple[np.ndarray, list[dict], float]:
    labels = relabel_contiguous(labels)
    labels = assign_to_centers(x, centers_from_labels(x, labels))
    labels = repair_small_clusters(x, labels, params.min_cluster_size)
    labels = assign_to_centers(x, centers_from_labels(x, labels))
    labels = relabel_contiguous(labels)
    stats, global_delta = cluster_stats(x, labels)
    return labels, stats, global_delta


def split_allowed(iteration: int, q: int, params: ISODATAParams) -> bool:
    if q >= int(params.q_max):
        return False
    if params.schedule != "alternate_split_merge":
        raise ValueError(f"unsupported ISODATA schedule: {params.schedule}")
    return bool(iteration % 2 == 1)


def merge_allowed(iteration: int, q: int, params: ISODATAParams) -> bool:
    if q <= 1:
        return False
    if q >= int(params.q_max):
        return True
    if params.schedule != "alternate_split_merge":
        raise ValueError(f"unsupported ISODATA schedule: {params.schedule}")
    return bool(iteration % 2 == 0)


def cluster_sizes_uniform(labels: np.ndarray) -> bool:
    counts = np.bincount(relabel_contiguous(labels))
    return bool(len(counts) <= 1 or np.all(counts == counts[0]))


def apply_best_split(x: np.ndarray, labels: np.ndarray, stats: list[dict], global_delta: float, params: ISODATAParams) -> tuple[np.ndarray, dict]:
    q = len(stats)
    bootstrap = q < int(params.bootstrap_min_clusters)
    candidates = []
    for stat in stats:
        size_guard = int(stat["size"]) >= 2 * (int(params.min_cluster_size) + 1)
        std_guard = float(stat["sigma_max"]) > float(params.split_std_threshold)
        dispersion_guard = float(stat["delta_j"]) > float(global_delta)
        eligible = bool(size_guard and std_guard and (dispersion_guard or bootstrap))
        candidates.append(
            {
                "cluster_id": int(stat["cluster_id"]),
                "size_guard": size_guard,
                "std_guard": std_guard,
                "dispersion_guard": dispersion_guard,
                "bootstrap_exception": bootstrap,
                "sigma_max": float(stat["sigma_max"]),
                "delta_j": float(stat["delta_j"]),
                "eligible": eligible,
            }
        )
    eligible = [item for item in candidates if item["eligible"]]
    if not eligible:
        return labels, {"accepted": False, "reason": "no_eligible_split", "candidates": candidates}
    chosen = max(eligible, key=lambda item: (item["sigma_max"], item["delta_j"], item["cluster_id"]))
    stat = next(item for item in stats if int(item["cluster_id"]) == int(chosen["cluster_id"]))
    sigma_index = int(stat["sigma_max_index"])
    offset = float(params.split_gamma) * float(stat["sigma"][sigma_index])
    minus = stat["centroid"].copy()
    plus = stat["centroid"].copy()
    minus[sigma_index] -= offset
    plus[sigma_index] += offset
    out = relabel_contiguous(labels).copy()
    member_idx = np.where(out == int(stat["cluster_id"]))[0]
    child = assign_to_centers(x[member_idx], np.stack([minus, plus]))
    next_id = int(out.max()) + 1
    out[member_idx[child == 1]] = next_id
    out = relabel_contiguous(out)
    if len(np.unique(out)) > int(params.q_max):
        return labels, {"accepted": False, "reason": "q_max_safety_cap", "candidates": candidates}
    return out, {"accepted": True, "chosen": chosen, "candidates": candidates, "split_dimension": sigma_index}


def merge_candidates(stats: list[dict], threshold: float) -> list[dict]:
    candidates = []
    for i, left in enumerate(stats):
        for right in stats[i + 1 :]:
            distance = float(np.linalg.norm(left["centroid"] - right["centroid"]))
            if distance < float(threshold):
                candidates.append(
                    {
                        "cluster_i": int(left["cluster_id"]),
                        "cluster_j": int(right["cluster_id"]),
                        "distance": distance,
                    }
                )
    return sorted(candidates, key=lambda item: (item["distance"], item["cluster_i"], item["cluster_j"]))


def apply_merge(labels: np.ndarray, stats: list[dict], params: ISODATAParams) -> tuple[np.ndarray, dict]:
    out = relabel_contiguous(labels).copy()
    used: set[int] = set()
    accepted = []
    candidates = merge_candidates(stats, params.merge_center_distance_threshold)
    for item in candidates:
        if len(accepted) >= int(params.p_max):
            break
        left = int(item["cluster_i"])
        right = int(item["cluster_j"])
        if left in used or right in used:
            continue
        out[out == right] = left
        used.update({left, right})
        accepted.append(item)
    return relabel_contiguous(out), {"accepted": bool(accepted), "candidates": candidates, "accepted_merges": accepted}


def run_isodata(x: np.ndarray, params: ISODATAParams) -> tuple[np.ndarray, dict]:
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or len(x) == 0:
        raise ValueError("ISODATA requires a non-empty 2D matrix")
    if not np.all(np.isfinite(x)):
        raise ValueError("ISODATA received non-finite values")
    labels = np.zeros(len(x), dtype=int)
    trace = [{"iteration": 0, "q": 1, "event": "initial_q_1"}]
    convergence = "max_iter"
    for iteration in range(1, int(params.max_iter) + 1):
        before = labels.copy()
        labels, stats, global_delta = assignment_update(x, labels, params)
        split_info = {"accepted": False, "reason": "phase_not_allowed"}
        merge_info = {"accepted": False, "reason": "phase_not_allowed"}
        if split_allowed(iteration, len(stats), params):
            labels, split_info = apply_best_split(x, labels, stats, global_delta, params)
            if split_info["accepted"]:
                labels, stats, global_delta = assignment_update(x, labels, params)
        elif merge_allowed(iteration, len(stats), params):
            labels, merge_info = apply_merge(labels, stats, params)
            if merge_info["accepted"]:
                labels, stats, global_delta = assignment_update(x, labels, params)
        changed = not np.array_equal(before, labels)
        trace.append(
            {
                "iteration": iteration,
                "phase": "split" if split_info.get("reason") != "phase_not_allowed" or split_info.get("accepted") else "merge",
                "q": int(len(np.unique(labels))),
                "global_delta": float(global_delta),
                "split": split_info,
                "merge": merge_info,
                "membership_changed": bool(changed),
            }
        )
        inactive_phase = not changed and not split_info["accepted"] and not merge_info["accepted"]
        inactive_merge_with_unbalanced_clusters = (
            inactive_phase
            and merge_info.get("reason") != "phase_not_allowed"
            and not cluster_sizes_uniform(labels)
        )
        if inactive_phase and not inactive_merge_with_unbalanced_clusters:
            convergence = "stable_membership_no_structural_operation"
            break
    labels = relabel_contiguous(labels)
    return labels.astype(int), {
        "selected_q": int(len(np.unique(labels))),
        "q_hat": int(len(np.unique(labels))),
        "split_std_threshold": float(params.split_std_threshold),
        "merge_center_distance_threshold": float(params.merge_center_distance_threshold),
        "trace": trace,
        "convergence": convergence,
    }
