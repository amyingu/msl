"""Formal class-centroid-distance fingerprints."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

FORMAL_FINGERPRINT_NAME = "class_centroid_distance"


def class_pair_columns(num_classes: int) -> list[str]:
    return [f"d_{i}_{j}" for i in range(int(num_classes)) for j in range(i + 1, int(num_classes))]


def fingerprint_dim(num_classes: int) -> int:
    return int(num_classes) * (int(num_classes) - 1) // 2


def class_centroid_distance(z: np.ndarray, labels: np.ndarray, num_classes: int) -> np.ndarray:
    z = np.asarray(z, dtype=np.float32)
    labels = np.asarray(labels, dtype=int)
    if z.ndim != 2 or z.shape[0] == 0:
        raise ValueError("class_centroid_distance requires a non-empty 2D latent table")
    if labels.shape[0] != z.shape[0]:
        raise ValueError("labels length does not match latent table")
    if not np.all(np.isfinite(z)):
        raise ValueError("latent table contains NaN or Inf")

    centroids = []
    missing = []
    for class_id in range(int(num_classes)):
        members = z[labels == class_id]
        if len(members) == 0:
            missing.append(class_id)
        else:
            centroids.append(members.mean(axis=0))
    if missing:
        raise ValueError(f"missing formal classes for fingerprint: {missing}")

    centroid_array = np.stack(centroids).astype(np.float32)
    values = [
        float(np.linalg.norm(centroid_array[i] - centroid_array[j]))
        for i in range(int(num_classes))
        for j in range(i + 1, int(num_classes))
    ]
    out = np.asarray(values, dtype=np.float32)
    if not np.all(np.isfinite(out)):
        raise ValueError("fingerprint contains NaN or Inf")
    return out


def standardize_fingerprints(x: np.ndarray) -> tuple[np.ndarray, dict[str, list[float]]]:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError("standardize_fingerprints requires a non-empty 2D matrix")
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    safe_std = np.where(std == 0.0, 1.0, std)
    z = (x - mean) / safe_std
    if not np.all(np.isfinite(z)):
        raise ValueError("standardized fingerprints contain NaN or Inf")
    return z.astype(np.float32), {"mean": mean.tolist(), "std": safe_std.tolist()}


def write_fingerprint_csv(path: Path, client_ids: list[str], matrix: np.ndarray, num_classes: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["client_id", *class_pair_columns(num_classes)]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for client_id, row in zip(client_ids, np.asarray(matrix)):
            writer.writerow([client_id, *[f"{float(value):.9g}" for value in row]])


def read_fingerprint_csv(path: Path) -> tuple[list[str], np.ndarray, list[str]]:
    with Path(path).open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or reader.fieldnames[0] != "client_id":
            raise ValueError(f"invalid fingerprint CSV schema: {path}")
        columns = reader.fieldnames[1:]
        client_ids = []
        rows = []
        for row in reader:
            client_ids.append(row["client_id"])
            rows.append([float(row[col]) for col in columns])
    matrix = np.asarray(rows, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] == 0:
        raise ValueError(f"empty fingerprint matrix: {path}")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"non-finite fingerprint values: {path}")
    return client_ids, matrix, columns
