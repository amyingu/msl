"""Single-source fixed-K KMeans implementation for discovery."""
import numpy as np
from sklearn.cluster import KMeans

from MSL.discovery.config import KMEANS_N_INIT
from MSL.discovery.fingerprints import standardize_features


def run_kmeans(client_reps, known_k: int, seed: int = 0, *, already_standardized: bool = False):
    x = np.asarray(client_reps, dtype=np.float32)
    if x.ndim != 2:
        x = np.stack(client_reps).astype(np.float32)
    if not already_standardized:
        x = standardize_features(x)
    model = KMeans(n_clusters=int(known_k), random_state=int(seed), n_init=KMEANS_N_INIT)
    return model.fit_predict(x).astype(int)
