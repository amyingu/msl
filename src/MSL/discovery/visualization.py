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


def pca_coordinates(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.shape[1] == 1:
        return np.column_stack([x[:, 0], np.zeros(x.shape[0], dtype=np.float32)])
    return PCA(n_components=2, random_state=42).fit_transform(x)


def _save(path: Path, coords: np.ndarray, labels: np.ndarray | None, title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.8, 3.6), constrained_layout=True)
    if labels is None:
        ax.scatter(coords[:, 0], coords[:, 1], s=30, c="#4c78a8", edgecolors="white", linewidths=0.4)
    else:
        labels = np.asarray(labels, dtype=int)
        scatter = ax.scatter(coords[:, 0], coords[:, 1], s=30, c=labels, cmap="tab10", edgecolors="white", linewidths=0.4)
        fig.colorbar(scatter, ax=ax, label="pred_cluster")
    ax.set_title(title)
    ax.set_xlabel("PCA-1")
    ax.set_ylabel("PCA-2")
    fig.savefig(path, dpi=600 if path.suffix == ".png" else None)
    plt.close(fig)


def save_before_clustering(root: Path, coords: np.ndarray) -> None:
    _save(root / "before_clustering.png", coords, None, "Before clustering")
    _save(root / "before_clustering.pdf", coords, None, "Before clustering")


def save_after_clustering(root: Path, coords: np.ndarray, pred_labels: np.ndarray, method: str) -> None:
    _save(root / "after_clustering.png", coords, pred_labels, f"{method} clusters")
    _save(root / "after_clustering.pdf", coords, pred_labels, f"{method} clusters")
