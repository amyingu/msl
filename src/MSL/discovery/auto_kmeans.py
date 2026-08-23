"""Single-source vanilla Auto-KMeans implementation."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from MSL.discovery.config import AUTO_KMEANS_CANDIDATE_KS, KMEANS_N_INIT
from MSL.discovery.fingerprints import standardize_features


def _matrix(client_reps, already_standardized: bool = False) -> np.ndarray:
    x = np.asarray(client_reps, dtype=np.float32)
    if x.ndim != 2:
        x = np.stack(client_reps).astype(np.float32)
    return x if already_standardized else standardize_features(x)


def run_auto_kmeans(client_reps, seed: int = 0, candidate_ks=AUTO_KMEANS_CANDIDATE_KS, *, already_standardized: bool = False):
    x = _matrix(client_reps, already_standardized=already_standardized)
    n_samples = int(x.shape[0])
    candidates = []
    successful = []
    for k in candidate_ks:
        k = int(k)
        item = {"k": k, "status": "skipped", "silhouette": None}
        if k < 2 or k >= n_samples:
            item["reason"] = "silhouette_undefined_for_candidate_k"
            candidates.append(item)
            continue
        try:
            labels = KMeans(n_clusters=k, random_state=int(seed), n_init=KMEANS_N_INIT).fit_predict(x).astype(int)
            score = float(silhouette_score(x, labels))
        except Exception as exc:
            item["status"] = "failed"
            item["reason"] = f"{type(exc).__name__}: {exc}"
            candidates.append(item)
            continue
        item["status"] = "success"
        item["silhouette"] = score
        candidates.append(item)
        successful.append((score, k, labels))
    if not successful:
        raise RuntimeError("Auto-KMeans failed: no candidate K has a defined silhouette score.")
    _, selected_k, selected_labels = max(successful, key=lambda value: (value[0], -value[1]))
    return selected_labels.astype(int), {
        "method": "auto_kmeans",
        "candidate_ks": [int(k) for k in candidate_ks],
        "selection_metric": "silhouette",
        "selection_rule": "max_silhouette",
        "tie_break": "smaller_k",
        "selected_k": int(selected_k),
        "selected_Q_hat": int(selected_k),
        "candidates": candidates,
    }
