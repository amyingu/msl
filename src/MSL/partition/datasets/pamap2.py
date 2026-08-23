# PAMAP2 cache consumer、label remap、normalization 和 8-fold LOSO split 定义。
from pathlib import Path

import torch

from MSL.partition.datasets.mhealth import _normalize_from_train
from MSL.partition.split_validation import (
    fold_number_from_protocol,
    resolve_project_path,
    validate_disjoint_groups,
)
from MSL.preprocessing.pamap2 import (
    PAMAP2_ACTIVITY_IDS,
    PAMAP2_EVALUATION_SUBJECTS,
    PAMAP2_EXCLUDED_SUBJECTS,
    cache_root as pamap2_cache_root,
    load_subject_cache,
    modality_columns,
    validate_raw_root,
)


def _pamap2_modality_columns(_dataset_cfg=None):
    return modality_columns()


def _pamap2_build_split(root: Path, subjects, dataset_cfg):
    if not subjects:
        columns = _pamap2_modality_columns(dataset_cfg)
        return {
            "modalities": [torch.zeros((0, 1, 1), dtype=torch.float32) for _ in columns],
            "labels": torch.zeros((0,), dtype=torch.long),
            "subject_ids": torch.zeros((0,), dtype=torch.long),
            "sample_ids": [],
        }

    split_modalities = [[] for _ in _pamap2_modality_columns(dataset_cfg)]
    split_labels = []
    split_subject_ids = []
    split_sample_ids = []
    processed_root = dataset_cfg.get("processed_root")
    for subject_id in subjects:
        modalities, labels = load_subject_cache(root, processed_root, int(subject_id))
        for idx, x in enumerate(modalities):
            split_modalities[idx].append(x)
        split_labels.append(labels)
        split_subject_ids.extend([int(subject_id)] * int(labels.shape[0]))
        split_sample_ids.extend(
            f"subject{int(subject_id)}:window{window_index}"
            for window_index in range(int(labels.shape[0]))
        )

    return {
        "modalities": [torch.cat(parts, dim=0).to(dtype=torch.float32) for parts in split_modalities],
        "labels": torch.cat(split_labels, dim=0).to(dtype=torch.long),
        "subject_ids": torch.tensor(split_subject_ids, dtype=torch.long),
        "sample_ids": split_sample_ids,
    }


def _pamap2_remap_labels(*splits):
    mapping = {label: idx for idx, label in enumerate(PAMAP2_ACTIVITY_IDS)}
    remapped = []
    for split in splits:
        unexpected = sorted(set(int(v) for v in split["labels"].tolist()) - set(mapping))
        if unexpected:
            raise ValueError(f"PAMAP2 split contains unsupported activity IDs: {unexpected}.")
        labels = torch.tensor([mapping[int(v)] for v in split["labels"].tolist()], dtype=torch.long)
        remapped.append({**split, "labels": labels})
    return (*remapped, mapping)


def _pamap2_input_shapes(modalities):
    return [[int(v) for v in x.shape[1:]] for x in modalities]


def load_pamap2_dataset(cfg, project_root: Path):
    dataset_cfg = cfg.get("dataset", {})
    root = resolve_project_path(project_root, dataset_cfg.get("root", "./local/datasets/PAMAP2"))
    fold = fold_number_from_protocol(dataset_cfg.get("split_protocol", ""))
    if fold < 1 or fold > len(PAMAP2_EVALUATION_SUBJECTS):
        raise ValueError(
            f"PAMAP2 8-fold LOSO uses folds 1-{len(PAMAP2_EVALUATION_SUBJECTS)} "
            "after excluding subject 109."
        )
    test_subjects = [PAMAP2_EVALUATION_SUBJECTS[fold - 1]]
    train_subjects = [s for s in PAMAP2_EVALUATION_SUBJECTS if s != test_subjects[0]]
    validate_disjoint_groups(train_subjects, test_subjects, "PAMAP2")
    validate_raw_root(root, sorted(set(train_subjects + test_subjects)))

    train = _pamap2_build_split(root, train_subjects, dataset_cfg)
    test = _pamap2_build_split(root, test_subjects, dataset_cfg)
    train, test, label_mapping = _pamap2_remap_labels(train, test)
    if bool(dataset_cfg.get("normalize", True)):
        train, test = _normalize_from_train(train, test)

    modality_names = list(_pamap2_modality_columns(dataset_cfg).keys())
    input_shapes = _pamap2_input_shapes(train["modalities"])
    return {
        "train": train,
        "test": test,
        "root": str(root),
        "processed_root": str(pamap2_cache_root(root, dataset_cfg.get("processed_root"))),
        "split_subjects": {"train": list(train_subjects), "test": list(test_subjects)},
        "excluded_subjects": list(PAMAP2_EXCLUDED_SUBJECTS),
        "modality_names": modality_names,
        "modality_input_shapes": input_shapes,
        "modality_pamap2_input_shapes": input_shapes,
        "label_mapping": {str(k): int(v) for k, v in label_mapping.items()},
    }
