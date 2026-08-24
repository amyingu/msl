"""Fixed-K KMeans over already-standardized fingerprints."""

import numpy as np
from sklearn.cluster import KMeans


def run_fixed_kmeans(x: np.ndarray, k: int) -> tuple[np.ndarray, dict]:
    x = np.asarray(x, dtype=np.float32)
    labels = KMeans(n_clusters=int(k), random_state=42, n_init=10).fit_predict(x).astype(int)
    return labels, {"candidate_k": [int(k)], "selection_metric": "fixed_k", "selected_k": int(k)}
