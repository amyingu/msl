"""四个数据集在数据划分阶段使用的固定协议。"""

DATASET_PROTOCOLS = {
    "uci_har": {
        "num_classes": 6,
        "fold_count": None,
        "dataset": {
            "root": "./local/datasets/UCI-HAR",
            "split_protocol": "subject_disjoint_70_30",
        },
    },
    "mhealth": {
        "num_classes": 12,
        "fold_count": 5,
        "dataset": {
            "root": "./local/datasets/MHEALTH",
            "split_protocol_template": "subject_5fold_fold{fold}",
        },
    },
    "pamap2": {
        "num_classes": 12,
        "fold_count": 8,
        "dataset": {
            "root": "./local/datasets/PAMAP2",
            "split_protocol_template": "subject_8fold_loso_fold{fold}",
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
    },
}
