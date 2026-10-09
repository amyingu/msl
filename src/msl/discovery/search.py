"""Full-cohort, label-free ISODATA threshold search."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import silhouette_score

from msl.discovery.isodata import ISODATAParams, run_isodata
from msl.protocol import Q_MAX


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


def _valid_unsupervised_result(x: np.ndarray, labels: np.ndarray) -> tuple[bool, float | None, str]:
    q = int(len(np.unique(labels)))
    if q <= 1:
        return False, None, "pathological_no_cluster_output"
    if q >= len(labels):
        return False, None, "pathological_singleton_output"
    return True, float(silhouette_score(x, labels)), "valid"


def search_isodata_thresholds(
    dataset: str,
    matrix: np.ndarray,
    client_ids: list[str] | tuple[str, ...],
    unit: str,
    output_root: str | Path,
) -> dict:
    """Select dataset-level thresholds from the complete unlabeled target cohort."""
    x = np.asarray(matrix, dtype=np.float32)
    ids = [str(client_id) for client_id in client_ids]
    if x.ndim != 2 or len(x) <= 1 or not np.all(np.isfinite(x)):
        raise ValueError("full-cohort ISODATA search requires a finite 2D matrix with at least two rows")
    if len(ids) != len(x) or len(ids) != len(set(ids)):
        raise ValueError("client_ids must be unique and aligned with the fingerprint matrix")
    grid = build_grid([x])
    rows = []
    for split, merge, gamma in grid:
        try:
            pred, meta = run_isodata(x, ISODATAParams(split, merge, q_max=Q_MAX, split_gamma=gamma))
            is_valid, score, reason = _valid_unsupervised_result(x, pred)
        except Exception as exc:  # pragma: no cover - retained as an auditable diagnostic
            pred = np.asarray([], dtype=int)
            meta = {"convergence": "crash"}
            is_valid, score, reason = False, None, f"crash:{type(exc).__name__}"
        rows.append(
            {
                "split_std_threshold": split,
                "merge_center_distance_threshold": merge,
                "split_gamma": gamma,
                "valid_candidate": bool(is_valid),
                "valid_rate": float(is_valid),
                "aggregate_silhouette": float(score) if score is not None and is_valid else float("-inf"),
                "structural_convergence_rate": float(meta.get("convergence") != "max_iter"),
                "mean_q_hat": float(len(np.unique(pred))) if len(pred) else 0.0,
                "invalid_reasons": reason,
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
    if not np.isfinite(float(selected["aggregate_silhouette"])):
        raise RuntimeError(f"dataset={dataset!r} has no fully valid ISODATA candidate")
    fixed_parameters = {
        "initial_clusters": 2,
        "q_max": Q_MAX,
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
        "unit": str(unit),
        "split_std_threshold": selected["split_std_threshold"],
        "merge_center_distance_threshold": selected["merge_center_distance_threshold"],
        "split_gamma": selected["split_gamma"],
        "fixed_parameters": fixed_parameters,
        "selection": {
            "criterion_order": [
                "highest valid_rate",
                "highest aggregate_silhouette",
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
            "calibration_scope": "all uploaded client fingerprints in the target cohort",
            "client_count": len(ids),
            "client_ids": ids,
            "development_fraction": 1.0,
            "development_seed": None,
            "development_subset_rule": "full cohort; no client subsampling and no hidden labels",
            "transductive_unsupervised_calibration": True,
            "implementation_path": "src/msl/discovery/isodata.py",
        },
    }
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "candidates.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    protocol = {
        "dataset": dataset,
        "unit": str(unit),
        "config_scope": "dataset_level",
        "searchable_parameters": ["split_std_threshold", "merge_center_distance_threshold", "split_gamma"],
        "fixed_parameters": fixed_parameters,
        "parameter_grid": search_grid,
        "grid_size": len(rows),
        "calibration_scope": "all uploaded client fingerprints in the target cohort",
        "client_count": len(ids),
        "client_ids": ids,
        "development_fraction": 1.0,
        "development_seed": None,
        "development_subset_rule": "full cohort; no client subsampling and no hidden labels",
        "transductive_unsupervised_calibration": True,
        "selection_criterion": payload["selection"],
        "true_q_used_for_selection": False,
        "hidden_modality_used_for_selection": False,
        "ari_used_for_selection": False,
        "nmi_used_for_selection": False,
        "exact_used_for_selection": False,
        "hungarian_accuracy_used_for_selection": False,
        "exact_partition_used_for_selection": False,
        "dataset_specific_calibration": True,
        "per_unit_tuning": False,
        "per_fold_tuning": False,
        "posthoc_truth_diagnostic_only": True,
    }
    selection = {**payload, **protocol}
    (root / "selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    return payload
