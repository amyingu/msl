"""Post-hoc discovery metrics."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def cluster_sizes(labels: np.ndarray) -> dict[str, int]:
    labels = np.asarray(labels, dtype=int)
    return {str(int(k)): int(np.sum(labels == k)) for k in sorted(np.unique(labels))}


def hungarian_acc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    true_values = sorted(np.unique(y_true))
    pred_values = sorted(np.unique(y_pred))
    matrix = np.zeros((len(pred_values), len(true_values)), dtype=int)
    pred_index = {value: idx for idx, value in enumerate(pred_values)}
    true_index = {value: idx for idx, value in enumerate(true_values)}
    for truth, pred in zip(y_true, y_pred):
        matrix[pred_index[int(pred)], true_index[int(truth)]] += 1
    row, col = linear_sum_assignment(-matrix)
    return float(matrix[row, col].sum() / max(1, len(y_true)))


def discovery_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    q_hat = int(len(np.unique(y_pred)))
    true_q = int(len(np.unique(y_true)))
    ari = float(adjusted_rand_score(y_true, y_pred))
    nmi = float(normalized_mutual_info_score(y_true, y_pred))
    acc = hungarian_acc(y_true, y_pred)
    exact = bool(q_hat == true_q and np.isclose(ari, 1.0))
    return {
        "q_hat": q_hat,
        "true_q": true_q,
        "q_correct": bool(q_hat == true_q),
        "ari": ari,
        "nmi": nmi,
        "hungarian_acc": float(acc),
        "exact_partition": exact,
        "cluster_sizes": cluster_sizes(y_pred),
    }
