"""Frozen main-table protocol. Search does not use ARI."""

from __future__ import annotations

FORMAL_METHODS = ("isodata", "kmeans_2", "kmeans_3", "kmeans_4", "gmm_bic")
TRAIN_CONDITIONS = ("random", "kmeans_2", "kmeans_3", "kmeans_4", "gmm_bic", "isodata")
CENTRALIZED_CONDITION = "centralized_paired"
CENTRALIZED_WEAK_CONDITION = "centralized_weak"
CENTRALIZED_CONDITIONS = (CENTRALIZED_WEAK_CONDITION, CENTRALIZED_CONDITION)
SCHEDULING_METHODS = (*TRAIN_CONDITIONS, *CENTRALIZED_CONDITIONS)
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
SEEDS = (101, 202, 303)
ROUNDS = 200
STEPS_PER_ROUND = 1
EVAL_EVERY = 20
NUM_SLOTS = 8
Q_MAX = 8
CLIENTS_PER_MODALITY = 10
PARTITION_SEED = 42
NUM_CLASSES = {"uci_har": 6, "mhealth": 12, "pamap2": 12, "iemocap": 4}

DATASETS = {
    "uci_har": {
        "unit": "holdout_official",
        "q": 2,
        "budget": 2,
        "modalities": ["acc", "gyro"],
        "encoder_types": ["temporal_conv_gru", "temporal_conv_gru"],
        "train_ids": [1, 3, 5, 6, 7, 8, 11, 14, 15, 16, 17, 19, 21, 22, 23, 25, 26, 27, 28, 29, 30],
        "test_ids": [2, 4, 9, 10, 12, 13, 18, 20, 24],
        "search": {"development_fraction": 0.5, "units": "uci_five_repeats"},
        "dropout": 0.2,
        "batch_size": 64,
        "client_lr": 2e-4,
        "server_lr": 2e-4,
        "isodata": {
            "split_std_threshold": 1.3166753135621547,
            "merge_center_distance_threshold": 0.46232569217681885,
            "split_gamma": 0.25,
        },
    },
    "mhealth": {
        "unit": "holdout_8_10",
        "q": 4,
        "budget": 4,
        "modalities": ["acc", "gyro", "mag", "ecg"],
        "encoder_types": ["temporal_conv_gru"] * 4,
        "train_ids": list(range(1, 8)),
        "test_ids": [8, 9, 10],
        "search": {"development_fraction": 0.5, "units": "current_holdout"},
        "dropout": 0.15,
        "batch_size": 64,
        "client_lr": 2e-4,
        "server_lr": 2e-4,
        "isodata": {
            "split_std_threshold": 1.016839660704136,
            "merge_center_distance_threshold": 0.9094382375478745,
            "split_gamma": 0.5,
        },
    },
    "pamap2": {
        "unit": "holdout_107_108",
        "q": 3,
        "budget": 3,
        "modalities": ["hand", "chest", "ankle"],
        "encoder_types": ["temporal_conv_gru"] * 3,
        "train_ids": list(range(101, 107)),
        "test_ids": [107, 108],
        "excluded_ids": [109],
        "search": {"development_fraction": 1.0, "units": "current_holdout"},
        "dropout": 0.2,
        "batch_size": 64,
        "client_lr": 1e-4,
        "server_lr": 1e-4,
        "isodata": {
            "split_std_threshold": 0.6249999701976776,
            "merge_center_distance_threshold": 8.970573133230209,
            "split_gamma": 0.5,
        },
    },
    "iemocap": {
        "unit": "holdout_session_5",
        "q": 3,
        "budget": 3,
        "modalities": ["audio", "video", "text"],
        "encoder_types": ["conv_gru", "gru", "gru"],
        "train_ids": [1, 2, 3, 4],
        "test_ids": [5],
        "search": {"development_fraction": 0.5, "units": "current_holdout"},
        "dropout": 0.3,
        "batch_size": 32,
        "client_lr": 1e-4,
        "server_lr": 1e-4,
        "isodata": {
            "split_std_threshold": 0.5953902108594775,
            "merge_center_distance_threshold": 2.0853008441627026,
            "split_gamma": 0.5,
        },
    },
}

UCI_REPEAT_SEEDS = {
    "repeat_01": 42,
    "repeat_02": 123,
    "repeat_03": 2025,
    "repeat_04": 3407,
    "repeat_05": 7777,
}

TRAIN_DEFAULTS = {
    "weight_decay": 1e-4,
    "max_grad_norm": 5.0,
    "eval_panels": 10,
    "panel_seed": 90210,
}


def dataset_names() -> tuple[str, ...]:
    return tuple(DATASETS)


def budgets_for(dataset: str) -> tuple[int, int, int]:
    """Paper budgets: Q (main table), Q+1, and 2Q."""
    q = int(DATASETS[dataset]["q"])
    return (q, q + 1, 2 * q)


def main_budget(dataset: str) -> int:
    return int(DATASETS[dataset]["budget"])
