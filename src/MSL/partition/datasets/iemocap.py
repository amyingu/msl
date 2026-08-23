# IEMOCAP frozen feature cache loader 与 session-LOSO split 定义。
import json
from pathlib import Path

import numpy as np
import torch


def _validate_subject_splits(train_subjects, test_subjects, dataset_name):
    splits = {
        "train": {int(v) for v in train_subjects},
        "test": {int(v) for v in test_subjects},
    }
    for split_name, subjects in splits.items():
        if not subjects:
            raise ValueError(f"{dataset_name} {split_name}_subjects must not be empty.")
    overlap = sorted(splits["train"] & splits["test"])
    if overlap:
        raise ValueError(
            f"{dataset_name} subject splits must be disjoint, train/test overlap={overlap}."
        )
    return splits


def _fold_number(split_protocol: str) -> int:
    import re
    match = re.search(r"fold(\d+)", str(split_protocol or ""))
    if not match:
        raise ValueError(f"split_protocol must contain fold<N>: {split_protocol!r}")
    return int(match.group(1))


IEMOCAP_MODALITY_NAMES = ["audio", "video", "text"]
IEMOCAP_ENCODER_TYPES = ["conv_gru", "gru", "gru"]
IEMOCAP_LABEL_MAPPING = {
    "ang": 0,
    "hap": 1,
    "exc": 1,
    "sad": 2,
    "neu": 3,
}
IEMOCAP_CLASS_NAMES = ["angry", "happy", "sad", "neutral"]

# IEMOCAP 5 折 session-LOSO：每折 test 1 个 Session，train 为其余 4 个。
IEMOCAP_FOLD_SESSIONS = {
    fold: ([s for s in range(1, 6) if s != fold], [fold])
    for fold in range(1, 6)
}


def _resolve_project_path(project_root: Path, value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = project_root / path
    return path.resolve()


def _validate_iemocap_protocol(dataset_cfg: dict) -> None:
    expected = {
        "variant": "full",
        "task": "emotion_4class",
        "label_protocol": "ang_hap_exc_sad_neu_v1",
        "feature_recipe": "mfcc_mobilevit_xs_distilbert_v1",
    }
    for field, expected_value in expected.items():
        actual = str(dataset_cfg.get(field, expected_value)).strip().lower()
        if actual != expected_value:
            raise ValueError(
                f"IEMOCAP dataset.{field} must be '{expected_value}', got '{actual}'."
            )


def _load_feature_payload(path: Path, modality_name: str) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing IEMOCAP {modality_name} feature cache: {path}. "
            "Generate the IEMOCAP processed feature cache before partitioning; "
            "the preprocessing implementation belongs under MSL.partition."
        )
    payload = torch.load(path, map_location="cpu")
    required = {"sample_ids", "features", "lengths", "feature_extractor"}
    missing = sorted(required - set(payload))
    if missing:
        raise ValueError(f"IEMOCAP {modality_name} feature cache is missing keys: {missing}")
    features = payload["features"]
    lengths = payload["lengths"]
    if not torch.is_tensor(features) or features.ndim != 3:
        raise ValueError(
            f"IEMOCAP {modality_name} features must be a [samples, time, dim] tensor."
        )
    if not torch.is_tensor(lengths) or lengths.ndim != 1:
        raise ValueError(f"IEMOCAP {modality_name} lengths must be a 1D tensor.")
    if int(features.shape[0]) != len(payload["sample_ids"]) or int(lengths.shape[0]) != int(features.shape[0]):
        raise ValueError(f"IEMOCAP {modality_name} cache sample counts do not match.")
    if torch.any(lengths <= 0) or torch.any(lengths > int(features.shape[1])):
        raise ValueError(f"IEMOCAP {modality_name} cache contains invalid sequence lengths.")
    payload["features"] = features.to(dtype=torch.float32)
    payload["lengths"] = lengths.to(dtype=torch.long)
    return payload


def load_manifest(processed_root: Path) -> dict:
    """读取并校验 processed 目录下的 manifest.json，返回完整 payload。"""
    path = processed_root / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing IEMOCAP manifest: {path}. "
            "Generate the IEMOCAP processed feature cache before partitioning; "
            "the preprocessing implementation belongs under MSL.partition."
        )
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    rows = payload.get("samples") if isinstance(payload, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"IEMOCAP manifest must contain a non-empty 'samples' list: {path}")
    sample_ids = [str(row.get("utterance_id", "")) for row in rows]
    if any(not sample_id for sample_id in sample_ids) or len(set(sample_ids)) != len(sample_ids):
        raise ValueError("IEMOCAP manifest utterance IDs must be non-empty and unique.")
    return payload


def _standardize_sequences(train, test):
    outputs = {
        "train": {"modalities": [], "modality_lengths": train["modality_lengths"], "labels": train["labels"]},
        "test": {"modalities": [], "modality_lengths": test["modality_lengths"], "labels": test["labels"]},
    }
    for modality_idx, x_train in enumerate(train["modalities"]):
        train_lengths = train["modality_lengths"][modality_idx]
        time = torch.arange(x_train.shape[1]).unsqueeze(0)
        train_mask = time < train_lengths.unsqueeze(1)
        valid_train = x_train[train_mask]
        mean = valid_train.mean(dim=0, keepdim=True)
        std = valid_train.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-6)
        for split_name, split in (("train", train), ("test", test)):
            x = split["modalities"][modality_idx]
            lengths = split["modality_lengths"][modality_idx]
            mask = (torch.arange(x.shape[1]).unsqueeze(0) < lengths.unsqueeze(1)).unsqueeze(-1)
            normalized = torch.where(mask, (x - mean) / std, torch.zeros_like(x))
            outputs[split_name]["modalities"].append(normalized.contiguous())
    return outputs["train"], outputs["test"]


def load_iemocap_dataset(cfg: dict, project_root: Path) -> dict:
    dataset_cfg = cfg.get("dataset", {})
    _validate_iemocap_protocol(dataset_cfg)
    raw_root = _resolve_project_path(
        project_root,
        dataset_cfg.get(
            "root",
            "./local/datasets/IEMOCAP/IEMOCAP_full/IEMOCAP_full_release",
        ),
    )
    processed_root = _resolve_project_path(
        project_root,
        dataset_cfg.get(
            "processed_root",
            "./local/datasets/IEMOCAP/processed/mfcc_mobilevit_xs_distilbert_v1",
        ),
    )
    if not raw_root.exists():
        raise FileNotFoundError(f"IEMOCAP full root not found: {raw_root}")

    manifest = load_manifest(processed_root)
    rows = manifest["samples"]
    manifest_ids = [str(row["utterance_id"]) for row in rows]
    payloads = [
        _load_feature_payload(processed_root / f"{name}.pt", name)
        for name in IEMOCAP_MODALITY_NAMES
    ]
    for name, payload in zip(IEMOCAP_MODALITY_NAMES, payloads):
        cache_ids = [str(value) for value in payload["sample_ids"]]
        if cache_ids != manifest_ids:
            raise ValueError(f"IEMOCAP {name} cache sample order does not match manifest.json.")

    labels = torch.tensor([int(row["label"]) for row in rows], dtype=torch.long)
    sessions = torch.tensor([int(row["session_id"]) for row in rows], dtype=torch.long)
    expected_labels = set(range(len(IEMOCAP_CLASS_NAMES)))
    actual_labels = {int(value) for value in labels.tolist()}
    if not actual_labels.issubset(expected_labels):
        raise ValueError(f"IEMOCAP manifest contains unsupported labels: {sorted(actual_labels)}")

    # IEMOCAP 固定 5 折 session-LOSO：划分内置于代码（IEMOCAP_FOLD_SESSIONS），
    # 由 split_protocol 中的 fold<N> 决定当前折；无验证集。
    fold = _fold_number(dataset_cfg.get("split_protocol", ""))
    train_sessions, test_sessions = IEMOCAP_FOLD_SESSIONS[fold]
    session_splits = _validate_subject_splits(train_sessions, test_sessions, "IEMOCAP")
    available_sessions = {int(value) for value in sessions.tolist()}
    requested_sessions = set(session_splits["train"]) | set(session_splits["test"])
    if requested_sessions != available_sessions:
        raise ValueError(
            "IEMOCAP configured sessions must cover exactly the processed sessions; "
            f"configured={sorted(requested_sessions)}, available={sorted(available_sessions)}."
        )
    train_mask = torch.tensor(
        [int(value) in session_splits["train"] for value in sessions.tolist()],
        dtype=torch.bool,
    )
    test_mask = torch.tensor(
        [int(value) in session_splits["test"] for value in sessions.tolist()],
        dtype=torch.bool,
    )
    split_metadata = {
        "strategy": "session_5fold_loso",
        "train_sessions": sorted(session_splits["train"]),
        "test_sessions": sorted(session_splits["test"]),
    }

    def build_split(mask):
        if not bool(mask.any()):
            raise ValueError("IEMOCAP split produced no samples.")
        selected_indices = torch.nonzero(mask, as_tuple=False).reshape(-1).tolist()
        return {
            "modalities": [payload["features"][mask].contiguous() for payload in payloads],
            "modality_lengths": [payload["lengths"][mask].contiguous() for payload in payloads],
            "labels": labels[mask].contiguous(),
            "session_ids": sessions[mask].contiguous(),
            "sample_ids": [manifest_ids[index] for index in selected_indices],
        }

    train = build_split(train_mask)
    test = build_split(test_mask)
    if bool(dataset_cfg.get("normalize", True)):
        train, test = _standardize_sequences(train, test)

    input_shapes = [[int(value) for value in payload["features"].shape[1:]] for payload in payloads]
    return {
        "train": train,
        "test": test,
        "root": str(raw_root),
        "processed_root": str(processed_root),
        "modality_names": list(IEMOCAP_MODALITY_NAMES),
        "modality_input_shapes": input_shapes,
        "modality_encoder_types": list(IEMOCAP_ENCODER_TYPES),
        "split_subjects": {"train": list(train_sessions), "test": list(test_sessions)},
        "label_mapping": {
            "angry": 0,
            "happy_or_excited": 1,
            "sad": 2,
            "neutral": 3,
        },
        "split_num_samples": {
            "train": int(train["labels"].shape[0]),
            "test": int(test["labels"].shape[0]),
        },
        "split_metadata": split_metadata,
        "feature_extractors": {
            name: payload["feature_extractor"]
            for name, payload in zip(IEMOCAP_MODALITY_NAMES, payloads)
        },
    }
