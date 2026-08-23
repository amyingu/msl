"""Single-source GMM+BIC implementation for discovery."""
import numpy as np
from sklearn.mixture import GaussianMixture

from MSL.discovery.config import GMM_BIC_CANDIDATE_KS
from MSL.discovery.fingerprints import standardize_features


def run_gmm_bic(client_reps, seed: int = 0, candidate_ks=GMM_BIC_CANDIDATE_KS, *, already_standardized: bool = False):
    x = np.asarray(client_reps, dtype=np.float32)
    if x.ndim != 2:
        x = np.stack(client_reps).astype(np.float32)
    if not already_standardized:
        x = standardize_features(x)
    n_samples = int(x.shape[0])
    candidates = []
    successful = []
    for k in candidate_ks:
        k = int(k)
        item = {"k": k, "status": "skipped", "bic": None}
        if k < 2 or k > n_samples:
            item["reason"] = "invalid_candidate_k_for_sample_count"
            candidates.append(item)
            continue
        try:
            model = GaussianMixture(n_components=k, random_state=int(seed), covariance_type="full", n_init=1)
            labels = model.fit_predict(x).astype(int)
            bic = float(model.bic(x))
        except Exception as exc:
            item["status"] = "failed"
            item["reason"] = f"{type(exc).__name__}: {exc}"
            candidates.append(item)
            continue
        item["status"] = "success"
        item["bic"] = bic
        candidates.append(item)
        successful.append((bic, k, labels))
    if not successful:
        raise RuntimeError("GMM+BIC failed: no candidate K produced a valid BIC.")
    _, selected_k, selected_labels = min(successful, key=lambda value: (value[0], value[1]))
    return selected_labels.astype(int), {
        "method": "gmm_bic",
        "candidate_ks": [int(k) for k in candidate_ks],
        "selection_metric": "bic",
        "selection_rule": "min_bic",
        "tie_break": "smaller_k",
        "selected_k": int(selected_k),
        "selected_Q_hat": int(selected_k),
        "candidates": candidates,
    }
