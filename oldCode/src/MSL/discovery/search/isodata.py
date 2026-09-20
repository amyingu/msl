"""Development-only ISODATA threshold search."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import silhouette_score

from MSL.config.paths import development_search_root
from MSL.discovery.clustering.isodata import ISODATAParams, run_isodata
from MSL.discovery.metrics import discovery_metrics


def stratified_development_indices(hidden_labels: np.ndarray, fraction: float = 0.5, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    labels = np.asarray(hidden_labels, dtype=int)
    selected = []
    for value in sorted(np.unique(labels)):
        idx = np.where(labels == value)[0]
        take = int(np.floor(len(idx) * float(fraction)))
        if take <= 0:
            raise ValueError(f"development subset would be empty for hidden modality {value}")
        selected.extend(rng.choice(idx, size=take, replace=False).tolist())
    return np.asarray(sorted(selected), dtype=int)


def deterministic_development_indices(num_rows: int, fraction: float = 0.5, seed: int = 42) -> np.ndarray:
    if num_rows <= 0:
        raise ValueError("development subset cannot be selected from an empty matrix")
    take = int(np.floor(int(num_rows) * float(fraction)))
    if take <= 1:
        raise ValueError("development subset must contain at least two rows")
    rng = np.random.default_rng(int(seed))
    return np.asarray(sorted(rng.choice(np.arange(num_rows), size=take, replace=False).tolist()), dtype=int)


def build_grid(development_matrices: list[np.ndarray]) -> list[tuple[float, float, float]]:
    x = np.concatenate([np.asarray(item, dtype=np.float32) for item in development_matrices], axis=0)
    per_feature_std = x.std(axis=0)
    pairwise = []
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            pairwise.append(float(np.linalg.norm(x[i] - x[j])))
    distances = np.asarray(pairwise, dtype=np.float32)
    eps = 1e-6
    split_low = max(0.02, 0.5 * float(np.percentile(per_feature_std, 5)))
    split_high = max(split_low + eps, 1.5 * float(np.percentile(per_feature_std, 95)))
    merge_low = max(0.0, 0.25 * float(np.percentile(distances, 5)))
    merge_high = max(merge_low + eps, 1.25 * float(np.percentile(distances, 75)))
    splits = np.linspace(split_low, split_high, 9)
    merges = np.linspace(merge_low, merge_high, 9)
    gammas = (0.25, 0.5, 0.75)
    return [(float(s), float(m), float(g)) for s in splits for m in merges for g in gammas]


def local_26_neighbor_stability(rows: list[dict], split: float, merge: float, gamma: float) -> float:
    lookup = {
        (row["split_std_threshold"], row["merge_center_distance_threshold"], row["split_gamma"]): row
        for row in rows
    }
    splits = sorted({row["split_std_threshold"] for row in rows})
    merges = sorted({row["merge_center_distance_threshold"] for row in rows})
    gammas = sorted({row["split_gamma"] for row in rows})
    si = splits.index(split)
    mi = merges.index(merge)
    gi = gammas.index(gamma)
    values = []
    for ds in (-1, 0, 1):
        for dm in (-1, 0, 1):
            for dg in (-1, 0, 1):
                if ds == 0 and dm == 0 and dg == 0:
                    continue
                if 0 <= si + ds < len(splits) and 0 <= mi + dm < len(merges) and 0 <= gi + dg < len(gammas):
                    values.append(float(lookup[(splits[si + ds], merges[mi + dm], gammas[gi + dg])]["aggregate_silhouette"]))
    return float(np.mean(values)) if values else 0.0


def local_8_neighbor_stability(rows: list[dict], split: float, merge: float) -> float:
    lookup = {(row["split_std_threshold"], row["merge_center_distance_threshold"]): row for row in rows}
    splits = sorted({row["split_std_threshold"] for row in rows})
    merges = sorted({row["merge_center_distance_threshold"] for row in rows})
    si = splits.index(split)
    mi = merges.index(merge)
    values = []
    for ds in (-1, 0, 1):
        for dm in (-1, 0, 1):
            if ds == 0 and dm == 0:
                continue
            if 0 <= si + ds < len(splits) and 0 <= mi + dm < len(merges):
                key = (splits[si + ds], merges[mi + dm])
                if "mean_silhouette" in lookup[key]:
                    values.append(float(lookup[key]["mean_silhouette"]))
                else:
                    values.append(float(lookup[key]["exact_partition_rate"]))
    return float(np.mean(values)) if values else 0.0


def _valid_unsupervised_result(x: np.ndarray, labels: np.ndarray) -> tuple[bool, float | None, str]:
    q = int(len(np.unique(labels)))
    if q <= 1:
        return False, None, "pathological_no_cluster_output"
    if q >= len(labels):
        return False, None, "pathological_singleton_output"
    return True, float(silhouette_score(x, labels)), "valid"


def search_isodata_thresholds(
    dataset: str,
    unit_matrices: list[np.ndarray],
    unit_hidden_labels: list[np.ndarray],
    clients_per_modality: int,
    development_units: list[str] | tuple[str, ...] | None = None,
    output_root: str | Path | None = None,
    development_fraction: float = 0.5,
) -> dict:
    if development_units is None:
        development_units = tuple(f"unit_{idx + 1:02d}" for idx in range(len(unit_matrices)))
    if len(unit_matrices) != len(unit_hidden_labels):
        raise ValueError("unit_matrices and unit_hidden_labels must have the same length")
    if len(unit_matrices) != len(development_units):
        raise ValueError("development_units length must match unit_matrices")
    dev_x = []
    dev_y = []
    for x, labels in zip(unit_matrices, unit_hidden_labels):
        idx = deterministic_development_indices(len(x), fraction=float(development_fraction), seed=42)
        dev_x.append(np.asarray(x, dtype=np.float32)[idx])
        dev_y.append(np.asarray(labels, dtype=int)[idx])
    grid = build_grid(dev_x)
    rows = []
    for split, merge, gamma in grid:
        silhouettes = []
        convergence = []
        valid = []
        q_hats = []
        reasons = []
        for x in dev_x:
            try:
                pred, meta = run_isodata(x, ISODATAParams(split, merge, split_gamma=gamma))
                is_valid, score, reason = _valid_unsupervised_result(x, pred)
            except Exception as exc:  # pragma: no cover - defensive diagnostic path
                pred = np.asarray([], dtype=int)
                meta = {"convergence": "crash"}
                is_valid, score, reason = False, None, f"crash:{type(exc).__name__}"
            valid.append(float(is_valid))
            reasons.append(reason)
            q_hats.append(int(len(np.unique(pred))) if len(pred) else 0)
            convergence.append(float(meta.get("convergence") != "max_iter"))
            if score is not None:
                silhouettes.append(float(score))
        rows.append(
            {
                "split_std_threshold": split,
                "merge_center_distance_threshold": merge,
                "split_gamma": gamma,
                "valid_candidate": bool(np.mean(valid) == 1.0),
                "valid_rate": float(np.mean(valid)),
                "aggregate_silhouette": float(np.mean(silhouettes)) if silhouettes and np.mean(valid) == 1.0 else float("-inf"),
                "structural_convergence_rate": float(np.mean(convergence)),
                "mean_q_hat": float(np.mean(q_hats)),
                "invalid_reasons": "|".join(sorted(set(reasons))),
                "stability": 0.0,
            }
        )
    for row in rows:
        row["stability"] = local_26_neighbor_stability(
            rows, row["split_std_threshold"], row["merge_center_distance_threshold"], row["split_gamma"]
        )
    selected = max(
        rows,
        key=lambda row: (
            row["valid_rate"],
            row["aggregate_silhouette"],
            row["structural_convergence_rate"],
            row["stability"],
            -row["split_std_threshold"],
            -row["merge_center_distance_threshold"],
            -abs(row["split_gamma"] - 0.5),
        ),
    )
    posthoc_rows = []
    for unit, x, labels in zip(development_units, dev_x, dev_y):
        pred, meta = run_isodata(
            x,
            ISODATAParams(
                selected["split_std_threshold"],
                selected["merge_center_distance_threshold"],
                split_gamma=selected["split_gamma"],
            ),
        )
        metrics = discovery_metrics(labels, pred)
        posthoc_rows.append(
            {
                "dataset": dataset,
                "unit": unit,
                "q_hat": int(len(np.unique(pred))),
                "q_correct": bool(metrics["q_correct"]),
                "ari": float(metrics["ari"]),
                "nmi": float(metrics["nmi"]),
                "hungarian_accuracy": float(metrics["hungarian_acc"]),
                "exact_partition": bool(metrics["exact_partition"]),
                "convergence": str(meta["convergence"]),
            }
        )
    posthoc_summary = {
        "dataset": dataset,
        "clients_per_modality": int(clients_per_modality),
        "development_units": list(development_units),
        "selected_before_truth_evaluation": True,
        "selection_input": False,
        "mean_q_hat": float(np.mean([row["q_hat"] for row in posthoc_rows])),
        "q_accuracy": float(np.mean([float(row["q_correct"]) for row in posthoc_rows])),
        "mean_ari": float(np.mean([row["ari"] for row in posthoc_rows])),
        "mean_nmi": float(np.mean([row["nmi"] for row in posthoc_rows])),
        "mean_hungarian_accuracy": float(np.mean([row["hungarian_accuracy"] for row in posthoc_rows])),
        "exact_partition_rate": float(np.mean([float(row["exact_partition"]) for row in posthoc_rows])),
    }
    fixed_parameters = {
        "initial_clusters": 2,
        "q_max": 8,
        "random_state": 42,
        "n_init": 10,
        "min_cluster_size": 2,
        "max_iter": 20,
        "p_max": 2,
        "schedule": "alternate_split_merge",
    }
    search_grid = {
        "split_std_threshold": sorted({row["split_std_threshold"] for row in rows}),
        "merge_center_distance_threshold": sorted({row["merge_center_distance_threshold"] for row in rows}),
        "split_gamma": sorted({row["split_gamma"] for row in rows}),
    }
    payload = {
        "dataset": dataset,
        "clients_per_modality": int(clients_per_modality),
        "development_units": list(development_units),
        "split_std_threshold": selected["split_std_threshold"],
        "merge_center_distance_threshold": selected["merge_center_distance_threshold"],
        "split_gamma": selected["split_gamma"],
        "fixed_parameters": fixed_parameters,
        "selection": {
            "criterion": "highest aggregate development-unit silhouette over valid candidates",
            "tie_break": [
                "highest structural convergence rate",
                "highest local 26-neighbor grid silhouette stability",
                "lower split_std_threshold",
                "lower merge_center_distance_threshold",
                "split_gamma closest to 0.5",
            ],
            "selected_before_truth_evaluation": True,
            "selected_aggregate_silhouette": selected["aggregate_silhouette"],
            "selected_valid_rate": selected["valid_rate"],
            "selected_structural_convergence_rate": selected["structural_convergence_rate"],
            "selected_stability": selected["stability"],
        },
        "search_provenance": {
            "parameter_grid": search_grid,
            "grid_size": len(rows),
            "development_fraction": float(development_fraction),
            "development_seed": 42,
            "development_subset_rule": "deterministic client index subset per predefined development unit; hidden truth is not used for selection",
            "implementation_version": "generic_isodata_canonical_repair",
            "implementation_path": "src/MSL/discovery/clustering/isodata.py",
        },
    }
    root = development_search_root(dataset) if output_root is None else Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "search_candidates.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    protocol = {
        "dataset": dataset,
        "clients_per_modality": int(clients_per_modality),
        "development_units": list(development_units),
        "config_scope": "dataset_level",
        "searchable_parameters": ["split_std_threshold", "merge_center_distance_threshold", "split_gamma"],
        "fixed_parameters": fixed_parameters,
        "parameter_grid": search_grid,
        "selection_criterion": payload["selection"],
        "true_q_used_for_selection": False,
        "hidden_modality_used_for_selection": False,
        "ari_used_for_selection": False,
        "nmi_used_for_selection": False,
        "exact_used_for_selection": False,
        "dataset_specific_calibration": True,
        "per_unit_tuning": False,
        "per_fold_tuning": False,
        "posthoc_truth_diagnostic_only": True,
    }
    (root / "selected_config.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (root / "search_protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    (root / "posthoc_development_summary.json").write_text(json.dumps(posthoc_summary, indent=2), encoding="utf-8")
    return payload
