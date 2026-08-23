"""Central discovery configuration constants."""
from MSL.discovery.isodata import CanonicalISODATAParams

FORMAL_FINGERPRINT_NAME = "class_centroid_distance"
FINGERPRINT_PREPROCESSING = "feature_wise_standardization"
KMEANS_N_INIT = 10
KMEANS_RANDOM_STATE_SEMANTICS = "explicit seed passed as sklearn random_state"
AUTO_KMEANS_CANDIDATE_KS = tuple(range(1, 9))
AUTO_KMEANS_SILHOUETTE_VALID_KS = tuple(range(2, 9))
GMM_BIC_CANDIDATE_KS = tuple(range(1, 9))
DISCOVERY_METHODS = (
    "isodata",
    "auto_kmeans",
    "gmm_bic",
    "kmeans_2",
    "kmeans_3",
    "kmeans_4",
    "kmeans_5",
)
CANONICAL_ISODATA_STRUCTURAL_DEFAULTS = CanonicalISODATAParams()
