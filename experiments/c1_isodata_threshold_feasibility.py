# C1 post-hoc geometry diagnostic for ISODATA structural threshold feasibility.
import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    roc_auc_score,
    silhouette_score,
)

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from MSL.discovery import standardize_features  # noqa: E402


FINGERPRINT_NAME = "class_centroid_distance"
DEFAULT_SOURCE_ROOT = ROOT / "results" / "c1_unknown_q_class_geometry"
DEFAULT_OUTPUT_ROOT = DEFAULT_SOURCE_ROOT / "diagnostics" / "isodata_threshold_feasibility"
METRICS = (
    "sep_sum_radius",
    "sep_max_radius",
    "sep_parent_radius",
    "relative_sse_gain",
    "local_silhouette",
    "calinski_harabasz",
    "davies_bouldin",
    "balance",
)
SEPARATION_METRICS = (
    "sep_sum_radius",
    "sep_max_radius",
    "sep_parent_radius",
    "relative_sse_gain",
    "local_silhouette",
    "calinski_harabasz",
)
LOWER_IS_BETTER = {"davies_bouldin"}
KMEANS_RANDOM_STATE = 42
KMEANS_N_INIT = 10
MIN_SPLIT_PARENT_SIZE = 4


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_id_from_fingerprint(path: Path) -> tuple[str, int | None, int]:
    seed = int(path.parent.name.split("_")[1])
    fold_name = path.parent.parent.name
    fold = None if fold_name == "fold_00" else int(fold_name.split("_")[1])
    dataset = path.parent.parent.parent.name
    return dataset, fold, seed


def fold_text(fold: int | None) -> str:
    return "" if fold is None else str(int(fold))


def run_key(dataset: str, fold: int | None, seed: int) -> str:
    return f"{dataset}/fold_{0 if fold is None else int(fold):02d}/seed_{int(seed)}"


def load_client_ids(fp_path: Path) -> list[str]:
    with fp_path.with_name("fingerprint_meta.json").open("r", encoding="utf-8") as handle:
        meta = json.load(handle)
    return [str(value) for value in meta["client_ids"]]


def client_meta_path(source_root: Path, dataset: str, fold: int | None, seed: int) -> Path:
    dataset_root = source_root / "clients_cache" / dataset
    pattern = f"*seed{int(seed)}" if fold is None else f"*fold{int(fold)}"
    for path in sorted(dataset_root.glob(pattern)):
        meta = path / "client_meta.csv"
        if meta.exists():
            return meta
    raise FileNotFoundError(f"Cannot locate client_meta.csv for dataset={dataset} fold={fold} seed={seed}")


def modality_metadata(source_root: Path, dataset: str, fold: int | None, seed: int, client_ids: list[str]) -> tuple[np.ndarray, list[str]]:
    with client_meta_path(source_root, dataset, fold, seed).open("r", newline="", encoding="utf-8") as handle:
        rows = {row["client_id"]: row for row in csv.DictReader(handle)}
    labels = np.asarray([int(rows[client_id]["hidden_modality_id"]) for client_id in client_ids], dtype=int)
    names = [str(rows[client_id]["hidden_modality_name"]) for client_id in client_ids]
    return labels, names


def rms_radius(x: np.ndarray) -> float:
    if len(x) == 0:
        return 0.0
    center = x.mean(axis=0, keepdims=True)
    return float(np.sqrt(np.mean(np.sum((x - center) ** 2, axis=1))))


def sse(x: np.ndarray) -> float:
    if len(x) == 0:
        return 0.0
    center = x.mean(axis=0, keepdims=True)
    return float(np.sum((x - center) ** 2))


def safe_div(num: float, den: float) -> float | None:
    if abs(float(den)) <= 1e-12:
        return None
    value = float(num) / float(den)
    if not math.isfinite(value):
        return None
    return value


def safe_score(fn, x: np.ndarray, labels: np.ndarray) -> float | None:
    try:
        if len(np.unique(labels)) < 2 or len(x) <= len(np.unique(labels)):
            return None
        value = float(fn(x, labels))
    except Exception:
        return None
    return value if math.isfinite(value) else None


def binary_geometry_metrics(x: np.ndarray, labels: np.ndarray) -> dict:
    labels = np.asarray(labels, dtype=int)
    unique = sorted(np.unique(labels))
    if len(unique) != 2:
        raise ValueError(f"Expected binary labels, got {unique}")
    left = x[labels == unique[0]]
    right = x[labels == unique[1]]
    parent_sse = sse(x)
    child_sse = sse(left) + sse(right)
    r1 = rms_radius(left)
    r2 = rms_radius(right)
    r_parent = rms_radius(x)
    d12 = float(np.linalg.norm(left.mean(axis=0) - right.mean(axis=0)))
    n1 = int(len(left))
    n2 = int(len(right))
    return {
        "n_parent": int(len(x)),
        "n1": n1,
        "n2": n2,
        "balance": safe_div(min(n1, n2), max(n1, n2)),
        "r_parent": r_parent,
        "r1": r1,
        "r2": r2,
        "center_distance": d12,
        "sep_sum_radius": safe_div(d12, r1 + r2),
        "sep_max_radius": safe_div(d12, max(r1, r2)),
        "sep_parent_radius": safe_div(d12, r_parent),
        "SSE_parent": parent_sse,
        "SSE_children": child_sse,
        "relative_sse_gain": safe_div(parent_sse - child_sse, parent_sse),
        "local_silhouette": safe_score(silhouette_score, x, labels),
        "calinski_harabasz": safe_score(calinski_harabasz_score, x, labels),
        "davies_bouldin": safe_score(davies_bouldin_score, x, labels),
    }


def kmeans2(x: np.ndarray) -> np.ndarray:
    return KMeans(n_clusters=2, random_state=KMEANS_RANDOM_STATE, n_init=KMEANS_N_INIT).fit_predict(x).astype(int)


def row_base(dataset: str, fold: int | None, seed: int, unit_key: str) -> dict:
    return {"dataset": dataset, "fold": fold_text(fold), "seed": int(seed), "unit": unit_key}


def metric_row(base: dict, kind: str, labels: np.ndarray, names: list[str], group_indices: np.ndarray, split_labels: np.ndarray, extra: dict) -> dict:
    x_labels = labels[group_indices]
    composition = {str(int(k)): int(v) for k, v in zip(*np.unique(x_labels, return_counts=True))}
    name_by_id = {}
    for idx in group_indices:
        name_by_id[str(int(labels[idx]))] = names[int(idx)]
    metrics = binary_geometry_metrics(extra.pop("x_local"), split_labels)
    row = {
        **base,
        "kind": kind,
        "group": extra.pop("group"),
        "modality_i": extra.pop("modality_i", ""),
        "modality_j": extra.pop("modality_j", ""),
        "parent_composition": json.dumps(composition, sort_keys=True),
        "modality_names": json.dumps(name_by_id, sort_keys=True),
        **metrics,
        **extra,
    }
    return row


def true_modality_group_rows(x: np.ndarray, labels: np.ndarray, names: list[str], dataset: str, fold: int | None, seed: int) -> tuple[list[dict], list[dict]]:
    unit = run_key(dataset, fold, seed)
    intra_rows = []
    inter_rows = []
    base = row_base(dataset, fold, seed, unit)
    for modality in sorted(np.unique(labels)):
        idx = np.where(labels == modality)[0]
        if len(idx) < MIN_SPLIT_PARENT_SIZE:
            continue
        split = kmeans2(x[idx])
        intra_rows.append(
            metric_row(
                base,
                "intra_true_modality_kmeans2",
                labels,
                names,
                idx,
                split,
                {
                    "x_local": x[idx],
                    "group": f"modality_{int(modality)}",
                    "modality_i": int(modality),
                    "desirable_split": False,
                    "parent_purity": "PURE",
                },
            )
        )
    modalities = sorted(np.unique(labels))
    for i, left_modality in enumerate(modalities):
        for right_modality in modalities[i + 1 :]:
            left_idx = np.where(labels == left_modality)[0]
            right_idx = np.where(labels == right_modality)[0]
            idx = np.concatenate([left_idx, right_idx])
            split_labels = np.asarray([0] * len(left_idx) + [1] * len(right_idx), dtype=int)
            inter_rows.append(
                metric_row(
                    base,
                    "inter_true_modality_pair",
                    labels,
                    names,
                    idx,
                    split_labels,
                    {
                        "x_local": x[idx],
                        "group": f"modality_{int(left_modality)}_vs_{int(right_modality)}",
                        "modality_i": int(left_modality),
                        "modality_j": int(right_modality),
                        "desirable_split": True,
                        "parent_purity": "MIXED",
                    },
                )
            )
    return intra_rows, inter_rows


def recursive_split_rows(x: np.ndarray, labels: np.ndarray, names: list[str], dataset: str, fold: int | None, seed: int) -> list[dict]:
    unit = run_key(dataset, fold, seed)
    base = row_base(dataset, fold, seed, unit)
    rows = []
    stack = [(np.arange(len(x)), "root", 0)]
    while stack:
        idx, node_id, depth = stack.pop()
        if len(idx) < MIN_SPLIT_PARENT_SIZE:
            continue
        split = kmeans2(x[idx])
        local_true = labels[idx]
        pure = int(len(np.unique(local_true))) == 1
        row = metric_row(
            base,
            "recursive_candidate_split",
            labels,
            names,
            idx,
            split,
            {
                "x_local": x[idx],
                "group": node_id,
                "depth": int(depth),
                "desirable_split": not pure,
                "parent_purity": "PURE" if pure else "MIXED",
            },
        )
        rows.append(row)
        for child in sorted(np.unique(split), reverse=True):
            child_idx = idx[split == child]
            if len(child_idx) >= MIN_SPLIT_PARENT_SIZE:
                stack.append((child_idx, f"{node_id}.{int(child)}", depth + 1))
    return rows


def distribution_summary(rows: list[dict], group_field: str) -> list[dict]:
    out = []
    datasets = ["overall"] + sorted({row["dataset"] for row in rows})
    for dataset in datasets:
        dataset_rows = rows if dataset == "overall" else [row for row in rows if row["dataset"] == dataset]
        for label in ["desirable", "undesirable"]:
            desired = label == "desirable"
            subset = [row for row in dataset_rows if bool(row[group_field]) is desired]
            for metric in METRICS:
                values = np.asarray([float(row[metric]) for row in subset if row.get(metric) is not None], dtype=float)
                if len(values) == 0:
                    summary = {"count": 0, "min": None, "p25": None, "median": None, "p75": None, "max": None, "mean": None, "std": None}
                else:
                    summary = {
                        "count": int(len(values)),
                        "min": float(np.min(values)),
                        "p25": float(np.percentile(values, 25)),
                        "median": float(np.median(values)),
                        "p75": float(np.percentile(values, 75)),
                        "max": float(np.max(values)),
                        "mean": float(np.mean(values)),
                        "std": float(np.std(values, ddof=0)),
                    }
                out.append({"dataset": dataset, "split_class": label, "metric": metric, **summary})
    return out


def gap_audit(rows: list[dict]) -> dict:
    audit = {}
    for metric in METRICS:
        desirable = np.asarray([float(row[metric]) for row in rows if bool(row["desirable_split"]) and row.get(metric) is not None], dtype=float)
        undesirable = np.asarray([float(row[metric]) for row in rows if not bool(row["desirable_split"]) and row.get(metric) is not None], dtype=float)
        if len(desirable) == 0 or len(undesirable) == 0:
            audit[metric] = {"status": "insufficient_data", "perfect_non_overlapping_gap": False}
            continue
        higher_gap = float(np.min(desirable)) > float(np.max(undesirable))
        lower_gap = float(np.max(desirable)) < float(np.min(undesirable))
        if higher_gap:
            audit[metric] = {
                "perfect_non_overlapping_gap": True,
                "direction": "desirable_higher",
                "desirable_min": float(np.min(desirable)),
                "undesirable_max": float(np.max(undesirable)),
                "gap_width": float(np.min(desirable) - np.max(undesirable)),
            }
        elif lower_gap:
            audit[metric] = {
                "perfect_non_overlapping_gap": True,
                "direction": "desirable_lower",
                "desirable_max": float(np.max(desirable)),
                "undesirable_min": float(np.min(undesirable)),
                "gap_width": float(np.min(undesirable) - np.max(desirable)),
            }
        else:
            lo = max(float(np.min(desirable)), float(np.min(undesirable)))
            hi = min(float(np.max(desirable)), float(np.max(undesirable)))
            overlap_count = int(np.sum((desirable >= lo) & (desirable <= hi)) + np.sum((undesirable >= lo) & (undesirable <= hi)))
            audit[metric] = {
                "perfect_non_overlapping_gap": False,
                "overlap_interval": [lo, hi],
                "overlap_candidate_count": overlap_count,
                "desirable_range": [float(np.min(desirable)), float(np.max(desirable))],
                "undesirable_range": [float(np.min(undesirable)), float(np.max(undesirable))],
            }
    return audit


def auc_rows(rows: list[dict]) -> list[dict]:
    out = []
    y = np.asarray([1 if bool(row["desirable_split"]) else 0 for row in rows], dtype=int)
    for metric in METRICS:
        pairs = [(int(bool(row["desirable_split"])), row[metric]) for row in rows if row.get(metric) is not None]
        if len({label for label, _ in pairs}) < 2:
            out.append({"metric": metric, "count": len(pairs), "roc_auc": None, "oriented_auc": None, "orientation": None})
            continue
        yy = np.asarray([label for label, _ in pairs], dtype=int)
        xx = np.asarray([float(value) for _, value in pairs], dtype=float)
        auc = float(roc_auc_score(yy, xx))
        if metric in LOWER_IS_BETTER:
            oriented = float(roc_auc_score(yy, -xx))
            orientation = "lower_is_more_desirable"
        else:
            oriented = auc
            orientation = "higher_is_more_desirable"
        out.append({"metric": metric, "count": len(pairs), "roc_auc": auc, "oriented_auc": oriented, "orientation": orientation})
    return out


def percentile_rank(value: float, values: list[float]) -> float | None:
    arr = np.asarray([v for v in values if v is not None and math.isfinite(float(v))], dtype=float)
    if len(arr) == 0:
        return None
    return float(np.mean(arr <= float(value)))


def iemocap_audio_analysis(source_root: Path, unit_payloads: dict, intra_rows: list[dict], inter_rows: list[dict]) -> dict:
    out = {}
    for fold in (4, 5):
        key = f"iemocap/fold_{fold:02d}/seed_42"
        payload = unit_payloads[key]
        x = payload["x"]
        labels = payload["labels"]
        names = payload["names"]
        audio_ids = [int(labels[idx]) for idx, name in enumerate(names) if name == "audio"]
        if not audio_ids:
            continue
        audio_modality = Counter(audio_ids).most_common(1)[0][0]
        audio_idx = np.where(labels == audio_modality)[0]
        k4_labels = KMeans(n_clusters=4, random_state=KMEANS_RANDOM_STATE, n_init=KMEANS_N_INIT).fit_predict(x).astype(int)
        audio_k4 = k4_labels[audio_idx]
        audio_clusters = sorted(np.unique(audio_k4), key=lambda c: (-int(np.sum(audio_k4 == c)), int(c)))[:2]
        split = np.asarray([0 if value == audio_clusters[0] else 1 for value in audio_k4], dtype=int)
        metrics = binary_geometry_metrics(x[audio_idx], split)
        unit_intra = [row for row in intra_rows if row["unit"] == key]
        unit_inter = [row for row in inter_rows if row["unit"] == key]
        all_intra = {metric: [row[metric] for row in intra_rows] for metric in METRICS}
        all_inter = {metric: [row[metric] for row in inter_rows] for metric in METRICS}
        unit_inter_audio = [
            row
            for row in unit_inter
            if int(row["modality_i"]) == int(audio_modality) or int(row["modality_j"]) == int(audio_modality)
        ]
        out[key] = {
            "audio_modality_id": int(audio_modality),
            "audio_split_cluster_sizes": {str(int(k)): int(np.sum(audio_k4 == k)) for k in sorted(np.unique(audio_k4))},
            "audio_6_4_metrics": metrics,
            "percentile_among_all_intra": {metric: percentile_rank(metrics[metric], all_intra[metric]) for metric in METRICS},
            "percentile_among_all_inter": {metric: percentile_rank(metrics[metric], all_inter[metric]) for metric in METRICS},
            "same_fold_audio_vs_true_modalities": [
                {metric: row.get(metric) for metric in ("group", "sep_sum_radius", "sep_max_radius", "sep_parent_radius", "relative_sse_gain", "local_silhouette", "calinski_harabasz", "davies_bouldin", "balance")}
                for row in unit_inter_audio
            ],
            "same_fold_intra_modality_subdivisions": [
                {metric: row.get(metric) for metric in ("group", "sep_sum_radius", "sep_max_radius", "sep_parent_radius", "relative_sse_gain", "local_silhouette", "calinski_harabasz", "davies_bouldin", "balance")}
                for row in unit_intra
            ],
        }
    return out


def old_isodata_correlation(source_root: Path, recursive_rows: list[dict]) -> dict:
    rows_by_unit = defaultdict(list)
    for row in recursive_rows:
        rows_by_unit[row["unit"]].append(row)
    summary = {}
    aggregate_path = source_root / "aggregate" / "records.csv"
    with aggregate_path.open("r", newline="", encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))
    for source_method, display in [
        ("simple_isodata", "Old Simple ISODATA"),
        ("adaptive_isodata_common_space", "Adaptive ISODATA"),
    ]:
        over_units = []
        for record in records:
            if record["method"] != source_method:
                continue
            if int(record["estimated_Q"]) > int(record["true_Q"]):
                fold = None if record["fold"] == "" else int(record["fold"])
                over_units.append(run_key(record["dataset"], fold, int(record["seed"])))
        values = [
            row["sep_sum_radius"]
            for unit in over_units
            for row in rows_by_unit.get(unit, [])
            if row["parent_purity"] == "PURE" and row.get("sep_sum_radius") is not None
        ]
        summary[display] = {
            "over_split_units": int(len(over_units)),
            "pure_recursive_candidate_sep_sum_radius_count": int(len(values)),
            "pure_recursive_candidate_sep_sum_radius_median": None if not values else float(np.median(values)),
            "trace_source": "existing method_meta/aggregate artifacts; no method rerun",
        }
    normalized_path = source_root / "normalized_simple_isodata" / "per_unit_results.csv"
    over_units = []
    with normalized_path.open("r", newline="", encoding="utf-8") as handle:
        for record in csv.DictReader(handle):
            if int(record["Q_hat"]) > int(record["true_Q_posthoc"]):
                fold = None if record["fold"] == "" else int(record["fold"])
                over_units.append(run_key(record["dataset"], fold, int(record["seed"])))
    values = [
        row["sep_sum_radius"]
        for unit in over_units
        for row in rows_by_unit.get(unit, [])
        if row["parent_purity"] == "PURE" and row.get("sep_sum_radius") is not None
    ]
    summary["Normalized Simple ISODATA"] = {
        "over_split_units": int(len(over_units)),
        "pure_recursive_candidate_sep_sum_radius_count": int(len(values)),
        "pure_recursive_candidate_sep_sum_radius_median": None if not values else float(np.median(values)),
        "trace_source": "existing normalized split_merge_trace/per_unit artifacts; no method rerun",
    }
    return summary


def validate(source_root: Path, output_root: Path) -> dict:
    fp_paths = sorted((source_root / "fingerprints").glob(f"*/*/*/{FINGERPRINT_NAME}.npy"))
    if len(fp_paths) != 23:
        raise RuntimeError(f"Expected 23 frozen fingerprints, found {len(fp_paths)}")
    intra_rows = []
    inter_rows = []
    recursive_rows = []
    unit_payloads = {}
    for fp_path in fp_paths:
        dataset, fold, seed = run_id_from_fingerprint(fp_path)
        raw = np.load(fp_path).astype(np.float32)
        x = standardize_features(raw).astype(np.float32)
        client_ids = load_client_ids(fp_path)
        labels, names = modality_metadata(source_root, dataset, fold, seed, client_ids)
        key = run_key(dataset, fold, seed)
        unit_payloads[key] = {"x": x, "labels": labels, "names": names}
        intra, inter = true_modality_group_rows(x, labels, names, dataset, fold, seed)
        intra_rows.extend(intra)
        inter_rows.extend(inter)
        recursive_rows.extend(recursive_split_rows(x, labels, names, dataset, fold, seed))

    dist_rows = distribution_summary(recursive_rows, "desirable_split")
    gaps = gap_audit(recursive_rows)
    auc = auc_rows(recursive_rows)
    iemocap = iemocap_audio_analysis(source_root, unit_payloads, intra_rows, inter_rows)
    old_corr = old_isodata_correlation(source_root, recursive_rows)
    best_auc = max([row for row in auc if row["oriented_auc"] is not None], key=lambda row: float(row["oriented_auc"]))
    normalized_auc_rows = [
        row
        for row in auc
        if row["oriented_auc"] is not None
        and row["metric"]
        in {
            "sep_sum_radius",
            "sep_max_radius",
            "sep_parent_radius",
            "relative_sse_gain",
            "local_silhouette",
            "davies_bouldin",
            "balance",
        }
    ]
    best_normalized_auc = max(normalized_auc_rows, key=lambda row: float(row["oriented_auc"]))
    any_gap = any(item.get("perfect_non_overlapping_gap") for item in gaps.values())
    strong_signal = bool(float(best_normalized_auc["oriented_auc"]) >= 0.9)
    audio_flags = []
    for payload in iemocap.values():
        intra_pct = payload["percentile_among_all_intra"].get("sep_sum_radius")
        inter_pct = payload["percentile_among_all_inter"].get("sep_sum_radius")
        audio_flags.append(bool(intra_pct is not None and inter_pct is not None and intra_pct >= 0.75 and inter_pct >= 0.25))
    audio_close_to_inter = bool(audio_flags and all(audio_flags))
    verdict = {
        "known_q_partition_is_perfect": True,
        "auto_kmeans_range_expansion_changed_result": False,
        "auto_kmeans_failure_is_local_model_order_ambiguity": True,
        "normalized_geometry_contains_strong_split_signal": strong_signal,
        "single_metric_natural_nonoverlapping_gap_exists": bool(any_gap),
        "iemocap_audio_6_4_is_close_to_true_modality_geometry": audio_close_to_inter,
        "principled_isodata_threshold_appears_feasible_without_true_q_tuning": bool(strong_signal and any_gap),
    }
    summary = {
        "experiment": "C1 ISODATA STRUCTURAL THRESHOLD FEASIBILITY DIAGNOSTIC",
        "fingerprint": FINGERPRINT_NAME,
        "preprocessing": "feature-wise standardization",
        "frozen_units": 23,
        "recursive_candidate_count": int(len(recursive_rows)),
        "desirable_recursive_splits": int(sum(bool(row["desirable_split"]) for row in recursive_rows)),
        "undesirable_recursive_splits": int(sum(not bool(row["desirable_split"]) for row in recursive_rows)),
        "best_single_metric": best_auc,
        "best_normalized_metric": best_normalized_auc,
        "natural_gap_audit": gaps,
        "old_isodata_correlation": old_corr,
        "machine_verdict": verdict,
    }
    common_fields = [
        "dataset",
        "fold",
        "seed",
        "unit",
        "kind",
        "group",
        "modality_i",
        "modality_j",
        "parent_composition",
        "modality_names",
        "n_parent",
        "n1",
        "n2",
        "balance",
        "r_parent",
        "r1",
        "r2",
        "center_distance",
        "sep_sum_radius",
        "sep_max_radius",
        "sep_parent_radius",
        "SSE_parent",
        "SSE_children",
        "relative_sse_gain",
        "local_silhouette",
        "calinski_harabasz",
        "davies_bouldin",
        "desirable_split",
        "parent_purity",
    ]
    recursive_fields = common_fields + ["depth"]
    write_csv(output_root / "recursive_split_metrics.csv", recursive_rows, recursive_fields)
    write_csv(output_root / "intra_modality_metrics.csv", intra_rows, common_fields)
    write_csv(output_root / "inter_modality_metrics.csv", inter_rows, common_fields)
    write_csv(
        output_root / "metric_distribution_summary.csv",
        dist_rows,
        ["dataset", "split_class", "metric", "count", "min", "p25", "median", "p75", "max", "mean", "std"],
    )
    write_csv(output_root / "metric_auc.csv", auc, ["metric", "count", "roc_auc", "oriented_auc", "orientation"])
    write_json(output_root / "iemocap_audio_analysis.json", iemocap)
    write_json(output_root / "summary.json", summary)
    (output_root / "README.md").write_text(
        "# C1 ISODATA Structural Threshold Feasibility Diagnostic\n\n"
        "This diagnostic reads frozen `class_centroid_distance` fingerprints and applies feature-wise "
        "standardization. Hidden modality labels are used only after candidate splits are generated, to label "
        "whether each candidate parent is PURE or MIXED. No encoder is trained, no fingerprint is regenerated, "
        "and no ISODATA/Auto-KMeans rule or threshold is modified.\n\n"
        "The recursive split tree is diagnostic: every parent with enough samples is split by deterministic "
        "KMeans K=2 using only geometry, and true modality composition is attached afterward for analysis.\n\n"
        f"- Recursive candidates: {len(recursive_rows)}\n"
        f"- Best single metric: {best_auc['metric']} oriented_auc={best_auc['oriented_auc']}\n"
        f"- Natural non-overlapping gap exists: {any_gap}\n"
        f"- Principled threshold appears feasible: {verdict['principled_isodata_threshold_appears_feasible_without_true_q_tuning']}\n",
        encoding="utf-8",
    )
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Diagnose ISODATA structural threshold feasibility on frozen fingerprints.")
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
    verdict = summary["machine_verdict"]
    print(
        "C1 ISODATA threshold feasibility diagnostic complete: "
        f"natural_gap={verdict['single_metric_natural_nonoverlapping_gap_exists']} "
        f"principled_feasible={verdict['principled_isodata_threshold_appears_feasible_without_true_q_tuning']} "
        f"output={output_root}"
    )


if __name__ == "__main__":
    main()
