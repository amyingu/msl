"""Fixed-K KMeans and GMM+BIC clustering over standardized fingerprints."""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture


def run_fixed_kmeans(x: np.ndarray, k: int) -> tuple[np.ndarray, dict]:
    """Run one of the fixed-K discovery comparison methods."""
    x = np.asarray(x, dtype=np.float32)
    labels = KMeans(n_clusters=int(k), random_state=42, n_init=10).fit_predict(x).astype(int)
    return labels, {"candidate_k": [int(k)], "selection_metric": "fixed_k", "selected_k": int(k)}


def run_gmm_bic(x: np.ndarray, candidate_q: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8),
                *, double_precision: bool = False) -> tuple[np.ndarray, dict]:
    x = np.asarray(x, dtype=np.float64 if double_precision else np.float32)
    successes: list[tuple[float, int, np.ndarray]] = []
    bic_by_q: dict[str, float] = {}
    for q in candidate_q:
        q = int(q)
        if q > int(x.shape[0]):
            continue
        model = GaussianMixture(n_components=q, covariance_type="full", n_init=1, random_state=42)
        labels = model.fit_predict(x).astype(int)
        bic = float(model.bic(x))
        bic_by_q[str(q)] = bic
        successes.append((bic, q, labels))
    if not successes:
        raise RuntimeError("GMM+BIC has no valid candidate Q")
    bic, selected_q, labels = min(successes, key=lambda item: (item[0], item[1]))
    return labels.astype(int), {
        "candidate_q": [int(q) for q in candidate_q],
        "selection_metric": "bic",
        "selected_q": int(selected_q),
        "bic_by_q": bic_by_q,
        "selected_bic": float(bic),
    }
