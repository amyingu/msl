"""数据准备与划分阶段使用的冻结数据集协议。"""

FORMAL_CV_SEED = 42

DATASET_PROTOCOLS = {
    "uci_har": {
        "num_classes": 6,
        "fold_count": None,
        "dataset": {
            "root": "./local/datasets/UCI-HAR",
            "split_protocol": "subject_disjoint_70_30",
        },
        "partition": {
            "modality_count": 2,
            "modality_names": ["acc", "gyro"],
            "split_unit": "repeat",
        },
    },
    "mhealth": {
        "num_classes": 12,
        "fold_count": 5,
        "dataset": {
            "root": "./local/datasets/MHEALTH",
            "split_protocol_template": "subject_5fold_fold{fold}",
        },
        "partition": {
            "modality_count": 4,
            "modality_names": ["acc", "gyro", "mag", "ecg"],
            "split_unit": "fold",
        },
    },
    "pamap2": {
        "num_classes": 12,
        "fold_count": 8,
        "dataset": {
            "root": "./local/datasets/PAMAP2",
            "split_protocol_template": "subject_8fold_loso_fold{fold}",
        },
        "partition": {
            "modality_count": 3,
            "modality_names": ["acc", "gyro", "mag"],
            "split_unit": "fold",
            "excluded_subjects": [109],
        },
    },
    "iemocap": {
        "num_classes": 4,
        "fold_count": 5,
        "dataset": {
            "name": "iemocap",
            "variant": "full",
            "root": "./local/datasets/IEMOCAP/IEMOCAP_full/IEMOCAP_full_release",
            "processed_root": "./local/datasets/IEMOCAP/processed/mfcc_mobilevit_xs_distilbert_v1",
            "feature_recipe": "mfcc_mobilevit_xs_distilbert_v1",
            "task": "emotion_4class",
            "label_protocol": "ang_hap_exc_sad_neu_v1",
            "split_protocol_template": "session_5fold_loso_fold{fold}",
        },
        "partition": {
            "modality_count": 3,
            "modality_names": ["audio", "video", "text"],
            "split_unit": "fold",
        },
    },
}


def get_dataset_protocol(dataset: str) -> dict:
    key = str(dataset).strip().lower()
    if key not in DATASET_PROTOCOLS:
        raise ValueError(f"Unknown dataset type: {dataset!r}")
    return DATASET_PROTOCOLS[key]


def get_split_protocol(dataset: str, fold: int) -> str:
    protocol = get_dataset_protocol(dataset)
    fold_count = protocol.get("fold_count")
    if fold_count is None:
        raise ValueError(f"Dataset {dataset!r} does not define folds.")
    fold = int(fold)
    if fold < 1 or fold > int(fold_count):
        raise ValueError(f"Dataset {dataset!r} fold must be in [1, {fold_count}], got {fold}.")
    template = protocol.get("dataset", {}).get("split_protocol_template")
    if not template:
        raise ValueError(f"Dataset {dataset!r} does not define split_protocol_template.")
    return str(template).format(fold=fold)
