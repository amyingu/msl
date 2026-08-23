# C1 range-expanded unknown-Q validation on existing frozen class-centroid-distance fingerprints.
import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from MSL.discovery import standardize_features  # noqa: E402
from MSL.evaluation import discovery_metrics  # noqa: E402
from experiments.c1_unknown_q_class_geometry import (  # noqa: E402
    ADAPTIVE_ISODATA_PROTOCOL,
    FINGERPRINT_NAME,
    SIMPLE_ISODATA_PARAMS,
)


DEFAULT_SOURCE_ROOT = ROOT / "results" / "c1_unknown_q_class_geometry"
DEFAULT_OUTPUT_ROOT = DEFAULT_SOURCE_ROOT / "range_1_8_validation"
RANGE_1_8 = tuple(range(1, 9))
AUTO_SELECTION_RANGE = tuple(range(2, 9))
KMEANS_N_INIT = 10
RANDOM_STATE = 42


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def cluster_sizes(labels: np.ndarray) -> dict[str, int]:
    labels = np.asarray(labels, dtype=int)
    return {str(int(k)): int(np.sum(labels == k)) for k in sorted(np.unique(labels))}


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


def true_labels_posthoc(source_root: Path, dataset: str, fold: int | None, seed: int, client_ids: list[str]) -> np.ndarray:
    with client_meta_path(source_root, dataset, fold, seed).open("r", newline="", encoding="utf-8") as handle:
        rows = {row["client_id"]: int(row["hidden_modality_id"]) for row in csv.DictReader(handle)}
    return np.asarray([rows[client_id] for client_id in client_ids], dtype=int)


def exact_partition(metrics: dict) -> bool:
    return bool(
        int(metrics["estimated_Q"]) == int(metrics["true_Q"])
        and abs(float(metrics["ARI"]) - 1.0) < 1e-12
        and abs(float(metrics["NMI"]) - 1.0) < 1e-12
        and abs(float(metrics["hungarian_ACC"]) - 1.0) < 1e-12
    )


def failure_mode(q_hat: int, true_q: int, exact: bool) -> str:
    if exact:
        return "exact"
    if int(q_hat) < int(true_q):
        return "under_split"
    if int(q_hat) > int(true_q):
        return "over_split"
    return "correct_Q_wrong_partition"


def eval_row(true: np.ndarray, pred: np.ndarray) -> tuple[dict, bool, str]:
    metrics = discovery_metrics(true, pred)
    exact = exact_partition(metrics)
    mode = failure_mode(int(metrics["estimated_Q"]), int(metrics["true_Q"]), exact)
    return metrics, exact, mode


def kmeans_partition(x: np.ndarray, k: int, seed: int) -> tuple[np.ndarray, float]:
    model = KMeans(n_clusters=int(k), random_state=int(seed), n_init=KMEANS_N_INIT)
    labels = model.fit_predict(x).astype(int)
    return labels, float(model.inertia_)


def auto_kmeans_candidates_1_8(x: np.ndarray, seed: int) -> tuple[np.ndarray, dict, list[dict]]:
    per_k = []
    valid = []
    for k in RANGE_1_8:
        labels, inertia = kmeans_partition(x, k, seed)
        item = {
            "K": int(k),
            "silhouette": None,
            "silhouette_available": False,
            "reason": None,
            "cluster_sizes": cluster_sizes(labels),
            "inertia": inertia,
            "selected_by_vanilla": False,
            "labels": labels,
        }
        if k == 1:
            item["reason"] = "silhouette undefined for single cluster"
        elif k >= int(x.shape[0]):
            item["reason"] = "silhouette undefined for K >= n_samples"
        else:
            score = float(silhouette_score(x, labels))
            item["silhouette"] = score
            item["silhouette_available"] = True
            valid.append((score, -int(k), int(k), labels))
        per_k.append(item)
    if not valid:
        raise RuntimeError("Auto-KMeans K=1..8 validation found no valid K>=2 silhouette candidates.")
    _, _, selected_k, selected_labels = max(valid)
    for item in per_k:
        item["selected_by_vanilla"] = bool(int(item["K"]) == int(selected_k))
    meta = {
        "method": "vanilla_auto_kmeans_1_8",
        "candidate_diagnostic_range": list(RANGE_1_8),
        "selection_valid_silhouette_range": list(AUTO_SELECTION_RANGE),
        "selection_rule": "argmax silhouette over valid K>=2 candidates",
        "tie_break": "smaller_K",
        "uses_true_Q": False,
        "uses_modality_labels": False,
        "selected_k": int(selected_k),
    }
    return selected_labels.astype(int), meta, per_k


def summarize(rows: list[dict], method: str, q_range: str, selection_rule: str) -> dict:
    method_rows = [row for row in rows if row["Method"] == method]
    counts = Counter(row["failure_mode"] for row in method_rows)
    return {
        "Method": method,
        "Candidate/Allowed Q Range": q_range,
        "Q Selection Rule": selection_rule,
        "count": int(len(method_rows)),
        "Q Accuracy": float(np.mean([int(row["abs_Q_error"]) == 0 for row in method_rows])),
        "ARI": float(np.mean([float(row["ARI"]) for row in method_rows])),
        "NMI": float(np.mean([float(row["NMI"]) for row in method_rows])),
        "Hungarian ACC": float(np.mean([float(row["Hungarian_ACC"]) for row in method_rows])),
        "Exact Partition Rate": float(np.mean([row["exact_partition"] is True for row in method_rows])),
        "Under-split": int(counts["under_split"]),
        "Over-split": int(counts["over_split"]),
        "Correct-Q-wrong-partition": int(counts["correct_Q_wrong_partition"]),
        "Hit-Qmax": int(sum(bool(row.get("hit_q_max", False)) for row in method_rows)),
    }


def old_auto_kmeans_lookup(source_root: Path) -> dict[str, dict]:
    records_path = source_root / "aggregate" / "records.csv"
    candidate_path = source_root / "diagnostics" / "auto_kmeans_candidate_scores.csv"
    out: dict[str, dict] = {}
    with records_path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["method"] != "auto_kmeans":
                continue
            fold = None if row["fold"] == "" else int(row["fold"])
            key = run_key(row["dataset"], fold, int(row["seed"]))
            out[key] = {
                "old_selected_K": int(row["estimated_Q"]),
                "old_exact_partition": row["exact_partition"] == "True",
                "old_best_silhouette": None,
            }
    if candidate_path.exists():
        with candidate_path.open("r", newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row["selected"] != "True":
                    continue
                fold = None if row["fold"] == "" else int(row["fold"])
                key = run_key(row["dataset"], fold, int(row["seed"]))
                if key in out:
                    out[key]["old_best_silhouette"] = float(row["silhouette"])
    return out


def existing_aggregate_method_rows(source_root: Path, source_method: str, display_method: str) -> list[dict]:
    records_path = source_root / "aggregate" / "records.csv"
    rows = []
    with records_path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["method"] != source_method:
                continue
            q_hat = int(row["estimated_Q"])
            true_q = int(row["true_Q"])
            exact = row["exact_partition"] == "True"
            rows.append(
                {
                    "Method": display_method,
                    "dataset": row["dataset"],
                    "fold": row["fold"],
                    "seed": int(row["seed"]),
                    "Q_hat": q_hat,
                    "true_Q_posthoc": true_q,
                    "abs_Q_error": int(row["abs_Q_error"]),
                    "ARI": float(row["ARI"]),
                    "NMI": float(row["NMI"]),
                    "Hungarian_ACC": float(row["Hungarian_ACC"]),
                    "exact_partition": exact,
                    "hit_q_max": False,
                    "failure_mode": failure_mode(q_hat, true_q, exact),
                    "provenance": f"existing aggregate artifact; source method={source_method}",
                }
            )
    if len(rows) != 23:
        raise RuntimeError(f"Expected 23 existing {source_method} rows, found {len(rows)} in {records_path}")
    return rows


def existing_normalized_rows(source_root: Path) -> list[dict]:
    records_path = source_root / "normalized_simple_isodata" / "per_unit_results.csv"
    rows = []
    with records_path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            q_hat = int(row["Q_hat"])
            true_q = int(row["true_Q_posthoc"])
            exact = row["exact_partition"] == "True"
            rows.append(
                {
                    "Method": "Normalized Simple ISODATA",
                    "dataset": row["dataset"],
                    "fold": row["fold"],
                    "seed": int(row["seed"]),
                    "Q_hat": q_hat,
                    "true_Q_posthoc": true_q,
                    "abs_Q_error": int(row["abs_Q_error"]),
                    "ARI": float(row["ARI"]),
                    "NMI": float(row["NMI"]),
                    "Hungarian_ACC": float(row["Hungarian_ACC"]),
                    "exact_partition": exact,
                    "final_cluster_sizes": row["final_cluster_sizes"],
                    "iterations": int(row["iterations"]),
                    "hit_q_max": row["hit_q_max"] == "True",
                    "hit_max_iter": row["hit_max_iter"] == "True",
                    "failure_mode": failure_mode(q_hat, true_q, exact),
                    "provenance": "existing normalized_simple_isodata artifact",
                }
            )
    if len(rows) != 23:
        raise RuntimeError(f"Expected 23 existing normalized rows, found {len(rows)} in {records_path}")
    return rows


def existing_method_run_dir(source_root: Path, dataset: str, fold: str, seed: int, source_method: str) -> Path:
    fold_name = "fold_00" if fold == "" else f"fold_{int(fold):02d}"
    return source_root / "runs" / dataset / fold_name / f"seed_{int(seed)}" / source_method


def pred_cluster_sizes(pred_csv: Path) -> dict[str, int]:
    labels = []
    with pred_csv.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            labels.append(int(row["pred_cluster"]))
    return cluster_sizes(np.asarray(labels, dtype=int))


def existing_isodata_artifact_rows(source_root: Path, source_method: str, display_method: str) -> list[dict]:
    rows = []
    for row in existing_aggregate_method_rows(source_root, source_method, display_method):
        run_dir = existing_method_run_dir(source_root, row["dataset"], row["fold"], int(row["seed"]), source_method)
        with (run_dir / "method_meta.json").open("r", encoding="utf-8") as handle:
            meta = json.load(handle)
        sizes = meta.get("cluster_sizes")
        if sizes is None:
            sizes = pred_cluster_sizes(run_dir / "pred_cluster.csv")
        if source_method == "simple_isodata":
            iterations = len(meta.get("history", []))
            q_max = int(meta.get("parameters", {}).get("q_max", SIMPLE_ISODATA_PARAMS["q_max"]))
            hit_qmax = int(row["Q_hat"]) >= q_max
            hit_maxiter = meta.get("convergence_reason") == "max_iter"
        else:
            selection = meta.get("selection", {})
            selected_idx = int(selection.get("selected_run_index", 0))
            runs = meta.get("runs", [])
            selected_run = runs[selected_idx] if runs else {}
            iterations = len(selected_run.get("candidate_history", []))
            q_max = int(meta.get("algorithm_config", {}).get("q_max", 8))
            hit_qmax = bool(meta.get("boundary_saturation", False)) or int(row["Q_hat"]) >= q_max
            hit_maxiter = any(run.get("convergence_reason") == "max_iter" for run in runs)
        rows.append(
            {
                "dataset": row["dataset"],
                "fold": row["fold"],
                "seed": row["seed"],
                "method": row["Method"],
                "Q_hat": row["Q_hat"],
                "true_Q_posthoc": row["true_Q_posthoc"],
                "abs_Q_error": row["abs_Q_error"],
                "ARI": row["ARI"],
                "NMI": row["NMI"],
                "Hungarian_ACC": row["Hungarian_ACC"],
                "exact_partition": row["exact_partition"],
                "final_cluster_sizes": json.dumps(sizes, sort_keys=True),
                "iterations": int(iterations),
                "hit_q_max": bool(hit_qmax),
                "hit_max_iter": bool(hit_maxiter),
                "failure_mode": row["failure_mode"],
            }
        )
    return rows


def validate(source_root: Path, output_root: Path) -> dict:
    start = time.perf_counter()
    fp_paths = sorted((source_root / "fingerprints").glob(f"*/*/*/{FINGERPRINT_NAME}.npy"))
    if len(fp_paths) != 23:
        raise RuntimeError(f"Expected 23 frozen fingerprints, found {len(fp_paths)} under {source_root / 'fingerprints'}")

    old_auto = old_auto_kmeans_lookup(source_root)
    auto_per_k_rows = []
    auto_per_unit_rows = []
    isodata_rows = []
    comparison_input_rows = []
    range_expansion_failures = []
    iemocap_scores: dict[str, list[dict]] = {}
    provenance_units = []

    for fp_path in fp_paths:
        dataset, fold, seed = run_id_from_fingerprint(fp_path)
        raw = np.load(fp_path).astype(np.float32)
        x = standardize_features(raw).astype(np.float32)
        client_ids = load_client_ids(fp_path)
        true = true_labels_posthoc(source_root, dataset, fold, seed, client_ids)
        true_q = int(len(np.unique(true)))
        key = run_key(dataset, fold, seed)
        provenance_units.append(
            {
                "dataset": dataset,
                "fold": fold,
                "seed": int(seed),
                "fingerprint": str(fp_path),
                "num_clients": int(raw.shape[0]),
                "fingerprint_dim": int(raw.shape[1]),
            }
        )

        selected_auto, auto_meta, per_k = auto_kmeans_candidates_1_8(x, RANDOM_STATE)
        auto_metrics, auto_exact, auto_mode = eval_row(true, selected_auto)
        selected_k = int(auto_meta["selected_k"])
        selected_score = next(item["silhouette"] for item in per_k if item["selected_by_vanilla"])
        for item in per_k:
            labels = item.pop("labels")
            metrics, exact, _ = eval_row(true, labels)
            per_k_row = {
                "dataset": dataset,
                "fold": fold_text(fold),
                "seed": int(seed),
                "K": int(item["K"]),
                "silhouette": item["silhouette"],
                "silhouette_available": bool(item["silhouette_available"]),
                "reason": item["reason"],
                "cluster_sizes": json.dumps(item["cluster_sizes"], sort_keys=True),
                "inertia": float(item["inertia"]),
                "selected_by_vanilla": bool(item["selected_by_vanilla"]),
                "true_Q": true_q,
                "ARI": float(metrics["ARI"]),
                "NMI": float(metrics["NMI"]),
                "Hungarian_ACC": float(metrics["hungarian_ACC"]),
                "exact_partition": bool(exact),
            }
            auto_per_k_rows.append(per_k_row)
            if dataset == "iemocap" and fold in {4, 5}:
                iemocap_scores.setdefault(key, []).append(per_k_row)
        auto_unit = {
            "dataset": dataset,
            "fold": fold_text(fold),
            "seed": int(seed),
            "Q_hat": int(auto_metrics["estimated_Q"]),
            "true_Q_posthoc": int(auto_metrics["true_Q"]),
            "abs_Q_error": int(auto_metrics["abs_Q_error"]),
            "ARI": float(auto_metrics["ARI"]),
            "NMI": float(auto_metrics["NMI"]),
            "Hungarian_ACC": float(auto_metrics["hungarian_ACC"]),
            "exact_partition": bool(auto_exact),
            "selected_K": selected_k,
            "selected_silhouette": selected_score,
            "failure_mode": auto_mode,
        }
        auto_per_unit_rows.append(auto_unit)
        comparison_input_rows.append({"Method": "Vanilla Auto-KMeans K=1..8", **auto_unit, "hit_q_max": False})

        old = old_auto.get(key)
        if old and old["old_exact_partition"] and not auto_exact and selected_k in {6, 7, 8}:
            range_expansion_failures.append(
                {
                    "dataset": dataset,
                    "fold": fold_text(fold),
                    "seed": int(seed),
                    "old_selected_K": int(old["old_selected_K"]),
                    "new_selected_K": selected_k,
                    "old_best_silhouette": old["old_best_silhouette"],
                    "new_best_silhouette": selected_score,
                    "silhouette_gain": None
                    if old["old_best_silhouette"] is None
                    else float(selected_score - old["old_best_silhouette"]),
                }
            )

    existing_kmeans_q = existing_aggregate_method_rows(source_root, "kmeans_q", "KMeans-Q diagnostic")
    existing_simple = existing_aggregate_method_rows(source_root, "simple_isodata", "Simple ISODATA")
    existing_adaptive = existing_aggregate_method_rows(source_root, "adaptive_isodata_common_space", "Adaptive ISODATA")
    existing_simple_isodata = existing_isodata_artifact_rows(source_root, "simple_isodata", "Simple ISODATA")
    existing_adaptive_isodata = existing_isodata_artifact_rows(
        source_root, "adaptive_isodata_common_space", "Adaptive ISODATA"
    )
    existing_normalized = existing_normalized_rows(source_root)
    existing_gmm = existing_aggregate_method_rows(source_root, "gmm_bic", "GMM+BIC")

    isodata_rows.extend(existing_simple_isodata)
    isodata_rows.extend(existing_adaptive_isodata)
    for row in existing_normalized:
        isodata_rows.append(
            {
                "dataset": row["dataset"],
                "fold": row["fold"],
                "seed": row["seed"],
                "method": row["Method"],
                "Q_hat": row["Q_hat"],
                "true_Q_posthoc": row["true_Q_posthoc"],
                "abs_Q_error": row["abs_Q_error"],
                "ARI": row["ARI"],
                "NMI": row["NMI"],
                "Hungarian_ACC": row["Hungarian_ACC"],
                "exact_partition": row["exact_partition"],
                "final_cluster_sizes": row["final_cluster_sizes"],
                "iterations": row["iterations"],
                "hit_q_max": row["hit_q_max"],
                "hit_max_iter": row["hit_max_iter"],
                "failure_mode": row["failure_mode"],
            }
        )

    comparison_input_rows.extend(existing_kmeans_q)
    comparison_input_rows.extend({"Method": "Simple ISODATA", **row} for row in existing_simple_isodata)
    comparison_input_rows.extend({"Method": "Adaptive ISODATA", **row} for row in existing_adaptive_isodata)
    comparison_input_rows.extend(existing_normalized)
    comparison_input_rows.extend(existing_gmm)

    q_distribution = Counter(int(row["selected_K"]) for row in auto_per_unit_rows)
    iemocap_payload = {}
    for key, rows in iemocap_scores.items():
        max_row = max(
            [row for row in rows if row["silhouette_available"]],
            key=lambda row: (float(row["silhouette"]), -int(row["K"])),
        )
        iemocap_payload[key] = {
            "candidate_scores": rows,
            "selected_K": int(max_row["K"]),
            "selected_silhouette": float(max_row["silhouette"]),
            "k4_is_full_range_max": bool(int(max_row["K"]) == 4),
            "higher_than_k4": [
                {
                    "K": int(row["K"]),
                    "silhouette": row["silhouette"],
                    "cluster_sizes": row["cluster_sizes"],
                }
                for row in rows
                if int(row["K"]) > 4 and row["silhouette"] is not None
            ],
        }

    q_ranges = {
        "KMeans-Q diagnostic": "oracle true Q; diagnostic only",
        "Simple ISODATA": "1..8",
        "Adaptive ISODATA": "1..8",
        "Normalized Simple ISODATA": "1..8",
        "Vanilla Auto-KMeans K=1..8": "diagnostic 1..8; silhouette selection valid 2..8",
        "GMM+BIC": "2..5 (existing artifact; not range-expanded)",
    }
    rules = {
        "KMeans-Q diagnostic": "K supplied post-hoc/oracle diagnostic",
        "Simple ISODATA": "existing split_std/merge_distance ISODATA rules",
        "Adaptive ISODATA": "existing adaptive ISODATA common-space rules",
        "Normalized Simple ISODATA": "existing RMS-radius split/merge rule",
        "Vanilla Auto-KMeans K=1..8": "argmax silhouette over K=2..8",
        "GMM+BIC": "existing min BIC over K=2..5",
    }
    comparison = [
        summarize(comparison_input_rows, method, q_ranges[method], rules[method])
        for method in [
            "KMeans-Q diagnostic",
            "Simple ISODATA",
            "Adaptive ISODATA",
            "Normalized Simple ISODATA",
            "Vanilla Auto-KMeans K=1..8",
            "GMM+BIC",
        ]
    ]

    old_exact = sum(1 for item in old_auto.values() if item["old_exact_partition"])
    auto_counts = Counter(row["failure_mode"] for row in auto_per_unit_rows)
    unknown_methods = [row for row in comparison if row["Method"] != "KMeans-Q diagnostic"]
    best_unknown = max(
        unknown_methods,
        key=lambda row: (
            float(row["Exact Partition Rate"]),
            float(row["Q Accuracy"]),
            float(row["ARI"]),
            float(row["Hungarian ACC"]),
        ),
    )
    summary = {
        "experiment": "C1 UNKNOWN-Q RANGE-EXPANDED VALIDATION",
        "fingerprint": FINGERPRINT_NAME,
        "total_units": int(len(fp_paths)),
        "auto_kmeans_1_8": {
            "Q Accuracy": next(row["Q Accuracy"] for row in comparison if row["Method"] == "Vanilla Auto-KMeans K=1..8"),
            "Exact Partition Rate": next(
                row["Exact Partition Rate"] for row in comparison if row["Method"] == "Vanilla Auto-KMeans K=1..8"
            ),
            "selected_K_distribution": {str(k): int(v) for k, v in sorted(q_distribution.items())},
            "under_split": int(auto_counts["under_split"]),
            "over_split": int(auto_counts["over_split"]),
            "correct_Q_wrong_partition": int(auto_counts["correct_Q_wrong_partition"]),
            "previous_exact_partition_count": int(old_exact),
            "previous_total_units": int(len(old_auto)),
            "new_failures_due_to_range_expansion": int(len(range_expansion_failures)),
        },
        "best_existing_unknown_q_method": best_unknown["Method"],
        "systematic_over_splitting": bool(auto_counts["over_split"] > auto_counts["under_split"]),
        "runtime_seconds": float(time.perf_counter() - start),
    }

    write_csv(
        output_root / "auto_kmeans_per_k.csv",
        auto_per_k_rows,
        [
            "dataset",
            "fold",
            "seed",
            "K",
            "silhouette",
            "silhouette_available",
            "reason",
            "cluster_sizes",
            "inertia",
            "selected_by_vanilla",
            "true_Q",
            "ARI",
            "NMI",
            "Hungarian_ACC",
            "exact_partition",
        ],
    )
    write_csv(
        output_root / "auto_kmeans_per_unit.csv",
        auto_per_unit_rows,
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
            "selected_K",
            "selected_silhouette",
            "failure_mode",
        ],
    )
    write_csv(
        output_root / "isodata_per_unit.csv",
        isodata_rows,
        [
            "dataset",
            "fold",
            "seed",
            "method",
            "Q_hat",
            "true_Q_posthoc",
            "abs_Q_error",
            "ARI",
            "NMI",
            "Hungarian_ACC",
            "exact_partition",
            "final_cluster_sizes",
            "iterations",
            "hit_q_max",
            "hit_max_iter",
            "failure_mode",
        ],
    )
    write_csv(
        output_root / "range_expansion_failures.csv",
        range_expansion_failures,
        [
            "dataset",
            "fold",
            "seed",
            "old_selected_K",
            "new_selected_K",
            "old_best_silhouette",
            "new_best_silhouette",
            "silhouette_gain",
        ],
    )
    write_csv(
        output_root / "comparison.csv",
        comparison,
        [
            "Method",
            "Candidate/Allowed Q Range",
            "Q Selection Rule",
            "count",
            "Q Accuracy",
            "ARI",
            "NMI",
            "Hungarian ACC",
            "Exact Partition Rate",
            "Under-split",
            "Over-split",
            "Correct-Q-wrong-partition",
            "Hit-Qmax",
        ],
    )
    write_json(output_root / "iemocap_candidate_scores.json", iemocap_payload)
    write_json(
        output_root / "provenance.json",
        {
            "source_root": str(source_root),
            "output_root": str(output_root),
            "fingerprint": FINGERPRINT_NAME,
            "frozen_fingerprint_count": int(len(fp_paths)),
            "preprocessing": "feature-wise standardization",
            "no_encoder_training": True,
            "no_fingerprint_generation": True,
            "truth_usage": "true_Q and hidden modality labels are read only after clustering/K-selection for metrics, except KMeans-Q diagnostic uses true_Q as oracle K.",
            "auto_kmeans": {
                "candidate_diagnostic_range": list(RANGE_1_8),
                "selection_valid_silhouette_range": list(AUTO_SELECTION_RANGE),
                "k1_reason": "silhouette undefined for single cluster",
            },
            "simple_isodata_parameters": SIMPLE_ISODATA_PARAMS,
            "adaptive_isodata": {
                "previous_q_max": ADAPTIVE_ISODATA_PROTOCOL.get("q_max"),
                "validation_q_max": 8,
                "parameters": {**ADAPTIVE_ISODATA_PROTOCOL, "q_max": 8},
            },
            "normalized_simple_isodata": {
                "implementation": "experiments.c1_normalized_simple_isodata.normalized_simple_isodata",
                "q_max": 8,
                "rule": "RMS-radius split/merge",
            },
            "gmm_bic": {
                "provenance": "reused existing aggregate artifact from same frozen fingerprints",
                "candidate_range": [2, 3, 4, 5],
                "reason_not_rerun_1_8": "objective only expands Vanilla Auto-KMeans; existing GMM+BIC artifact is included with explicit provenance",
            },
            "units": provenance_units,
        },
    )
    write_json(output_root / "summary.json", summary)
    (output_root / "README.md").write_text(
        "# C1 Unknown-Q Range-Expanded Validation\n\n"
        "This diagnostic reads existing frozen `class_centroid_distance` fingerprints and applies common "
        "feature-wise standardization. It does not train encoders or regenerate fingerprints.\n\n"
        "Although K=1 is included in the diagnostic candidate range, silhouette-based model selection is "
        "mathematically defined only for K>=2. The formal Vanilla Auto-KMeans selection is therefore "
        "`argmax silhouette(K)` over K=2..8. The paper problem definition is a multimodal population, so the "
        "formal task satisfies Q>=2.\n\n"
        f"- Auto-KMeans K=1..8 Q Accuracy: {summary['auto_kmeans_1_8']['Q Accuracy']}\n"
        f"- Auto-KMeans K=1..8 Exact Partition Rate: {summary['auto_kmeans_1_8']['Exact Partition Rate']}\n"
        f"- New failures due to K=6/7/8: {summary['auto_kmeans_1_8']['new_failures_due_to_range_expansion']}\n"
        f"- Best existing unknown-Q method: {summary['best_existing_unknown_q_method']}\n",
        encoding="utf-8",
    )
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run C1 unknown-Q K=1..8 validation on frozen fingerprints.")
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
    auto = summary["auto_kmeans_1_8"]
    print(
        "C1 range-expanded validation complete: "
        f"auto_q_accuracy={auto['Q Accuracy']:.6f} "
        f"auto_exact={auto['Exact Partition Rate']:.6f} "
        f"output={output_root}"
    )


if __name__ == "__main__":
    main()
