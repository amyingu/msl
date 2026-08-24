"""Auto-KMeans candidate selection by silhouette score."""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def run_auto_kmeans(x: np.ndarray, candidate_k: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8)) -> tuple[np.ndarray, dict]:
    x = np.asarray(x, dtype=np.float32)
    successes: list[tuple[float, int, np.ndarray]] = []
    silhouette_by_k: dict[str, float] = {}
    for k in candidate_k:
        k = int(k)
        if k >= int(x.shape[0]):
            continue
        labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(x).astype(int)
        score = float(silhouette_score(x, labels))
        silhouette_by_k[str(k)] = score
        successes.append((score, k, labels))
    if not successes:
        raise RuntimeError("Auto-KMeans has no valid candidate K with defined silhouette score")
    score, selected_k, labels = max(successes, key=lambda item: (item[0], -item[1]))
    return labels.astype(int), {
        "candidate_k": [int(k) for k in candidate_k],
        "selection_metric": "silhouette",
        "selected_k": int(selected_k),
        "silhouette_by_k": silhouette_by_k,
        "selected_score": float(score),
    }
