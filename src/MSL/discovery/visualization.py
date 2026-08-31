"""Deterministic PCA visualizations for Stage 2."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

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
) -> None:
    names = {} if modality_names is None else {int(k): str(v) for k, v in modality_names.items()}
    if modality_labels is None:
        names = {0: "Clients"}
    else:
        labels = np.asarray(modality_labels, dtype=int)
        names = {int(label): names.get(int(label), f"Modality {int(label)}") for label in sorted(np.unique(labels))}
    _save_discrete(root / "before_clustering.pdf", coords, modality_labels, names, "Before clustering")


def save_after_clustering(root: Path, coords: np.ndarray, pred_labels: np.ndarray, method: str) -> None:
    labels = np.asarray(pred_labels, dtype=int)
    names = {int(label): f"Cluster {int(label)}" for label in sorted(np.unique(labels))}
    _save_discrete(root / "after_clustering.pdf", coords, labels, names, f"{method} clusters")
