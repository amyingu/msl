"""Public protocol constants derived from versioned YAML configuration."""

from __future__ import annotations

from msl.config import data_configs, scheduling_config

_CONFIG = scheduling_config()
DATASETS = data_configs(tuple(_CONFIG["datasets"]))

FORMAL_METHODS = tuple(_CONFIG["formal_discovery_methods"])
TRAIN_CONDITIONS = tuple(_CONFIG["training_conditions"])
DEFAULT_TRAIN_METHODS = (*TRAIN_CONDITIONS, "load_balance", "hdc")
FEDERATED_METHODS = ("fedavg_lf", "cool_inspired")
COMPARISON_METHODS = (*FEDERATED_METHODS, "mu_splitfed")
OPTIMIZED_METHODS = ("msl_fast", "msl_proto", "msl_robust")
PROTOTYPE_TRIALS = ("msl_proto_split", "msl_proto_v2", "msl_proto_ridge")
FUSION_TRIALS = ("msl_sync", "msl_heads", "msl_heads_sync")
RELIABILITY_TRIALS = ("msl_replay", "msl_decoupled", "msl_at_control")
ENCODER_TRIALS = ("msl_cycle", "msl_cycle_style")
ROBUST_CONDITIONS = ("msl_robust", *PROTOTYPE_TRIALS, *FUSION_TRIALS, *RELIABILITY_TRIALS, *ENCODER_TRIALS)
NO_D2D_BASELINES = TRAIN_CONDITIONS
D2D_POLICIES = ("ours_no_d2d", "load_balance", "hdc", "ours_d2d")
CONDITION_LABELS = {
    "random": "Random",
    "isodata": "ISODATA",
    "kmeans_2": "KMeans-2",
    "kmeans_3": "KMeans-3",
    "kmeans_4": "KMeans-4",
    "gmm_bic": "GMM+BIC",
}

SEEDS = tuple(int(value) for value in _CONFIG["seeds"])
ROUNDS = int(_CONFIG["rounds"])
EVAL_EVERY = int(_CONFIG["eval_every"])
Q_MAX = int(_CONFIG.get("q_max", 8))
FUSION_PROTOCOL = str(_CONFIG["fusion_protocol"])
SCHEDULING_MULTIPLIERS = tuple(int(value) for value in _CONFIG["scheduling_multipliers"])
CLIENTS_PER_MODALITY = int(next(iter(DATASETS.values()))["clients_per_modality"])
if any(int(spec["clients_per_modality"]) != CLIENTS_PER_MODALITY for spec in DATASETS.values()):
    raise ValueError("all datasets must currently use the same clients_per_modality")
NUM_CLASSES = {name: int(spec["num_classes"]) for name, spec in DATASETS.items()}
TRAIN_DEFAULTS = dict(_CONFIG["training_defaults"])


def dataset_names() -> tuple[str, ...]:
    return tuple(DATASETS)


def scheduling_multipliers() -> tuple[int, ...]:
    """Return clients-per-discovered-group multipliers."""
    return SCHEDULING_MULTIPLIERS
