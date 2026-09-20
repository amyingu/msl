"""Deterministic PCA figures for hold-out fingerprints. Does not run training."""

from __future__ import annotations

import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

from msl.data.pipeline import read_true_modality
from msl.discovery import FORMAL_METHODS
from msl.discovery.fingerprints import read_fingerprint_csv
from msl.protocol import DATASETS, dataset_names

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})

COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#999999", "#000000")
MARKERS = ("o", "s", "^", "D", "P", "X", "v", "*")


def pca_coordinates(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.shape[1] == 1:
        return np.column_stack([x[:, 0], np.zeros(x.shape[0], dtype=np.float32)])
    return PCA(n_components=2, random_state=42).fit_transform(x)


def _save_discrete(
    path: Path,
    coords: np.ndarray,
    labels: np.ndarray | None,
    legend_names: dict[int, str],
    title: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    coords = np.asarray(coords, dtype=np.float32)
    if labels is None:
        labels = np.zeros(int(coords.shape[0]), dtype=int)
    else:
        labels = np.asarray(labels, dtype=int)
    if len(labels) != int(coords.shape[0]):
        raise ValueError("labels length must match PCA coordinates")

    fig, ax = plt.subplots(figsize=(3.2, 2.5), constrained_layout=True)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.grid(True, linestyle="-", linewidth=0.4, alpha=0.3)
    ax.set_axisbelow(True)
    for index, label in enumerate(sorted(np.unique(labels))):
        mask = labels == label
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=28,
            marker=MARKERS[index % len(MARKERS)],
            c=COLORS[index % len(COLORS)],
            edgecolors="black",
            linewidths=0.3,
            label=legend_names.get(int(label), str(label)),
        )
    ax.legend(loc="best", frameon=False, fontsize=7.5)
    ax.set_title(title, fontsize=8.5)
    ax.set_xlabel("PC1", fontsize=8)
    ax.set_ylabel("PC2", fontsize=8)
    ax.tick_params(labelsize=7.5)
    fig.savefig(path)
    plt.close(fig)


def save_before_clustering(
    root: Path,
    coords: np.ndarray,
    modality_labels: np.ndarray | None = None,
    modality_names: dict[int, str] | None = None,
) -> Path:
    names = {} if modality_names is None else {int(k): str(v) for k, v in modality_names.items()}
    if modality_labels is None:
        names = {0: "Clients"}
    else:
        labels = np.asarray(modality_labels, dtype=int)
        names = {int(label): names.get(int(label), f"Modality {int(label)}") for label in sorted(np.unique(labels))}
    path = Path(root) / "before_clustering.pdf"
    _save_discrete(path, coords, modality_labels, names, "Before clustering")
    return path


def save_after_clustering(root: Path, coords: np.ndarray, pred_labels: np.ndarray, method: str) -> Path:
    labels = np.asarray(pred_labels, dtype=int)
    names = {int(label): f"Cluster {int(label)}" for label in sorted(np.unique(labels))}
    path = Path(root) / "after_clustering.pdf"
    _save_discrete(path, coords, labels, names, f"{method} clusters")
    return path


def _read_assignments(path: Path) -> dict[str, int]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {row["client_id"]: int(row["pred_cluster"]) for row in csv.DictReader(handle)}


def plot_unit(dest: Path) -> dict[str, Path]:
    """Read existing fingerprints and discovery CSVs; write PCA PDFs. Training dirs are untouched."""
    dest = Path(dest)
    ids, matrix, _ = read_fingerprint_csv(dest / "fingerprints" / "standardized.csv")
    coords = pca_coordinates(matrix)
    truth = read_true_modality(dest / "partition" / "true-modality.csv")
    modality_labels = np.asarray([truth[cid][0] for cid in ids], dtype=int)
    modality_names = {value[0]: value[1] for value in truth.values()}
    written = {"before": save_before_clustering(dest / "fingerprints", coords, modality_labels, modality_names)}
    np.save(dest / "fingerprints" / "pca_coordinates.npy", coords)
    for method in FORMAL_METHODS:
        assignment_path = dest / "discovery" / method / "assignments.csv"
        if not assignment_path.is_file():
            continue
        pred_map = _read_assignments(assignment_path)
        pred = np.asarray([pred_map[cid] for cid in ids], dtype=int)
        written[method] = save_after_clustering(dest / "discovery" / method, coords, pred, method)
    return written


def plot_output_root(output_root: Path, dataset: str | None = None) -> dict[str, dict[str, Path]]:
    root = Path(output_root)
    names = dataset_names() if dataset in (None, "all") else (dataset,)
    results = {}
    for name in names:
        dest = root / name / DATASETS[name]["unit"]
        if not (dest / "fingerprints" / "standardized.csv").is_file():
            continue
        results[name] = plot_unit(dest)
    return results
