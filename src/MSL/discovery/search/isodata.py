"""Development-only ISODATA threshold search."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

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


def build_grid(development_matrices: list[np.ndarray]) -> list[tuple[float, float]]:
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
    return [(float(s), float(m)) for s in splits for m in merges]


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
                values.append(float(lookup[(splits[si + ds], merges[mi + dm])]["exact_partition_rate"]))
    return float(np.mean(values)) if values else 0.0


def search_isodata_thresholds(
    dataset: str,
    unit_matrices: list[np.ndarray],
    unit_hidden_labels: list[np.ndarray],
    output_root: str | Path | None = None,
) -> dict:
    dev_x = []
    dev_y = []
    for x, labels in zip(unit_matrices, unit_hidden_labels):
        idx = stratified_development_indices(labels, fraction=0.5, seed=42)
        dev_x.append(np.asarray(x, dtype=np.float32)[idx])
        dev_y.append(np.asarray(labels, dtype=int)[idx])
    grid = build_grid(dev_x)
    rows = []
    for split, merge in grid:
        exact = []
        q_correct = []
        ari = []
        for x, labels in zip(dev_x, dev_y):
            pred, _ = run_isodata(x, ISODATAParams(split, merge))
            metrics = discovery_metrics(labels, pred)
            exact.append(float(metrics["exact_partition"]))
            q_correct.append(float(metrics["q_correct"]))
            ari.append(float(metrics["ari"]))
        rows.append(
            {
                "split_std_threshold": split,
                "merge_center_distance_threshold": merge,
                "exact_partition_rate": float(np.mean(exact)),
                "q_accuracy": float(np.mean(q_correct)),
                "mean_ari": float(np.mean(ari)),
                "neighborhood_stability": 0.0,
            }
        )
    for row in rows:
        row["neighborhood_stability"] = local_8_neighbor_stability(
            rows, row["split_std_threshold"], row["merge_center_distance_threshold"]
        )
    selected = max(
        rows,
        key=lambda row: (
            row["exact_partition_rate"],
            row["q_accuracy"],
            row["mean_ari"],
            row["neighborhood_stability"],
            -row["split_std_threshold"],
            -row["merge_center_distance_threshold"],
        ),
    )
    payload = {
        "dataset": dataset,
        "selected_split_std_threshold": selected["split_std_threshold"],
        "selected_merge_center_distance_threshold": selected["merge_center_distance_threshold"],
        "grid_size": 81,
        "development_fraction": 0.5,
        "development_seed": 42,
        "selection_rule": [
            "highest mean exact partition rate",
            "highest mean Q accuracy",
            "highest mean ARI",
            "highest local 8-neighbor grid stability",
            "lower split threshold",
            "lower merge threshold",
        ],
    }
    root = development_search_root(dataset) if output_root is None else Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "grid_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (root / "selected.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
