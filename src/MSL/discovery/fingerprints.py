"""Formal discovery fingerprint implementation."""
import numpy as np

FORMAL_FINGERPRINT_NAME = "class_centroid_distance"


def standardize_features(x):
    x = np.asarray(x, dtype=np.float32)
    return (x - x.mean(axis=0, keepdims=True)) / (x.std(axis=0, keepdims=True) + 1e-6)


def class_centroid_distance(z: np.ndarray, labels: np.ndarray, num_classes: int) -> tuple[np.ndarray, dict]:
    z = np.asarray(z, dtype=np.float32)
    labels = np.asarray(labels, dtype=int)
    centroids = []
    counts = {}
    missing = []
    for class_id in range(int(num_classes)):
        members = z[labels == class_id]
        counts[str(class_id)] = int(len(members))
        if len(members) == 0:
            missing.append(int(class_id))
            continue
        centroids.append(members.mean(axis=0))
    if missing:
        raise ValueError(f"Missing classes in client latent table: {missing}")
    centroid_array = np.stack(centroids).astype(np.float32)
    pairwise = []
    for first in range(int(num_classes)):
        for second in range(first + 1, int(num_classes)):
            pairwise.append(float(np.linalg.norm(centroid_array[first] - centroid_array[second])))
    return np.asarray(pairwise, dtype=np.float32), {
        "fingerprint_name": FORMAL_FINGERPRINT_NAME,
        "all_classes_present": True,
        "class_counts": counts,
        "uses_hidden_modality_metadata": False,
        "uses_true_Q_during_fingerprint_generation": False,
    }


def fingerprint_dim(num_classes: int) -> int:
    return int(num_classes) * (int(num_classes) - 1) // 2


def build_formal_client_fingerprint(z: np.ndarray, labels: np.ndarray, num_classes: int) -> tuple[np.ndarray, dict]:
    return class_centroid_distance(z, labels, num_classes)
