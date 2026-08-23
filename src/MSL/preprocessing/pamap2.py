"""Fold-independent PAMAP2 preprocessing for reusable subject caches."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

PAMAP2_ACTIVITY_IDS = [1, 2, 3, 4, 5, 6, 7, 12, 13, 16, 17, 24]
PAMAP2_ALL_SUBJECTS = [101, 102, 103, 104, 105, 106, 107, 108, 109]
PAMAP2_EVALUATION_SUBJECTS = [101, 102, 103, 104, 105, 106, 107, 108]
PAMAP2_EXCLUDED_SUBJECTS = [109]
PAMAP2_SENSOR_TYPE_MODALITIES = {
    "acc": [4, 5, 6, 21, 22, 23, 38, 39, 40],
    "gyro": [10, 11, 12, 27, 28, 29, 44, 45, 46],
    "mag": [13, 14, 15, 30, 31, 32, 47, 48, 49],
}
PAMAP2_WINDOW_CACHE_VERSION = 1


def protocol_dir(root: Path) -> Path:
    nested = root / "PAMAP2_Dataset" / "PAMAP2_Dataset" / "Protocol"
    if nested.exists():
        return nested
    direct = root / "PAMAP2_Dataset" / "Protocol"
    if direct.exists():
        return direct
    if (root / "Protocol").exists():
        return root / "Protocol"
    raise FileNotFoundError(
        f"Cannot find PAMAP2 Protocol directory under {root}. Expected Protocol/subject10*.dat files."
    )


def subject_path(protocol_root: Path, subject_id: int) -> Path:
    return protocol_root / f"subject{int(subject_id)}.dat"


def validate_raw_root(root: Path, subjects) -> Path:
    protocol_root = protocol_dir(root)
    missing = [str(subject_path(protocol_root, sid)) for sid in subjects if not subject_path(protocol_root, sid).exists()]
    if missing:
        preview = "\n".join(missing[:20])
        suffix = "" if len(missing) <= 20 else f"\n... and {len(missing) - 20} more"
        raise FileNotFoundError(f"PAMAP2 dataset is incomplete under {root}. Missing:\n{preview}{suffix}")
    return protocol_root


def modality_columns() -> dict[str, list[int]]:
    return dict(PAMAP2_SENSOR_TYPE_MODALITIES)


def window_params() -> dict:
    return {
        "window_size": 200,
        "stride": 100,
        "drop_other": True,
        "min_label_purity": 0.6,
    }


def cache_root(dataset_root: Path, processed_root: str | Path | None = None) -> Path:
    if processed_root is None:
        root = dataset_root / "processed" / "window_cache"
    else:
        root = Path(processed_root)
        if not root.is_absolute():
            root = dataset_root / root
    return root / "sensor_type_w200_s100_purity0p6_dropother"


def cache_path(root: Path, subject_id: int) -> Path:
    return root / f"subject{int(subject_id)}.pt"


def read_subject_file(path: Path) -> np.ndarray:
    data = np.loadtxt(path, dtype=np.float32)
    if data.ndim != 2 or data.shape[1] != 54:
        raise ValueError(f"PAMAP2 file {path} must have shape [num_samples, 54], got {data.shape}.")
    return data


def fill_nan_columns(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).copy()
    if not np.isnan(x).any():
        return x
    col_mean = np.nanmean(x, axis=0)
    col_mean = np.where(np.isnan(col_mean), 0.0, col_mean).astype(np.float32)
    rows, cols = np.where(np.isnan(x))
    x[rows, cols] = col_mean[cols]
    return x


def window_subject(data, params: dict | None = None, columns: dict[str, list[int]] | None = None):
    params = window_params() if params is None else dict(params)
    columns = modality_columns() if columns is None else dict(columns)
    labels = data[:, 1].astype(np.int64)
    features = fill_nan_columns(data)
    modality_windows = {name: [] for name in columns}
    y_windows = []
    total = int(labels.shape[0])
    valid_ids = set(PAMAP2_ACTIVITY_IDS)
    window_size = int(params["window_size"])
    stride = int(params["stride"])
    for start in range(0, total - window_size + 1, stride):
        end = start + window_size
        y = labels[start:end]
        values, counts = np.unique(y, return_counts=True)
        majority = int(values[int(np.argmax(counts))])
        purity = float(counts.max() / window_size)
        if purity < float(params["min_label_purity"]):
            continue
        if bool(params["drop_other"]) and majority == 0:
            continue
        if majority not in valid_ids:
            continue
        for name, selected_columns in columns.items():
            modality_windows[name].append(features[start:end, selected_columns].T)
        y_windows.append(majority)
    if not y_windows:
        raise RuntimeError("No PAMAP2 windows were produced from the subject file.")
    modalities = [np.stack(modality_windows[name]).astype(np.float32) for name in columns]
    return modalities, np.asarray(y_windows, dtype=np.int64)


def expected_cache_metadata(source: Path, columns: dict[str, list[int]] | None = None, params: dict | None = None) -> dict:
    columns = modality_columns() if columns is None else dict(columns)
    params = window_params() if params is None else dict(params)
    stat = source.stat()
    return {
        "version": PAMAP2_WINDOW_CACHE_VERSION,
        "source_path": str(source.resolve()),
        "source_mtime_ns": int(stat.st_mtime_ns),
        "source_size": int(stat.st_size),
        "activity_ids": list(PAMAP2_ACTIVITY_IDS),
        "modality_columns": {name: list(values) for name, values in columns.items()},
        "window": dict(params),
    }


def payload_matches_cache(payload: dict, expected_metadata: dict, columns: dict[str, list[int]] | None = None) -> bool:
    import torch

    columns = modality_columns() if columns is None else dict(columns)
    if not isinstance(payload, dict) or payload.get("metadata") != expected_metadata:
        return False
    modalities = payload.get("modalities")
    labels = payload.get("labels")
    if not isinstance(modalities, list) or len(modalities) != len(columns):
        return False
    if not torch.is_tensor(labels) or labels.dtype != torch.long:
        return False
    return all(torch.is_tensor(x) and x.dtype == torch.float32 for x in modalities)


def build_subject_cache(dataset_root: Path, output_root: Path, subject_id: int) -> dict:
    import torch

    protocol_root = validate_raw_root(dataset_root, [subject_id])
    source = subject_path(protocol_root, int(subject_id))
    columns = modality_columns()
    params = window_params()
    metadata = expected_cache_metadata(source, columns, params)
    out_path = cache_path(output_root, int(subject_id))
    if out_path.exists():
        payload = torch.load(out_path, map_location="cpu")
        if payload_matches_cache(payload, metadata, columns):
            return {"subject_id": int(subject_id), "status": "exists", "path": str(out_path)}
    data = read_subject_file(source)
    modalities_np, labels_np = window_subject(data, params, columns)
    payload = {
        "metadata": metadata,
        "modalities": [torch.tensor(x, dtype=torch.float32) for x in modalities_np],
        "labels": torch.tensor(labels_np, dtype=torch.long),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = out_path.with_name(f"{out_path.name}.{os.getpid()}.tmp")
    torch.save(payload, temp_path)
    temp_path.replace(out_path)
    return {
        "subject_id": int(subject_id),
        "status": "written",
        "path": str(out_path),
        "num_windows": int(payload["labels"].shape[0]),
    }


def prepare_pamap2(dataset_root: Path, subjects=None) -> list[dict]:
    dataset_root = Path(dataset_root).resolve()
    subjects = list(PAMAP2_ALL_SUBJECTS if subjects is None else subjects)
    validate_raw_root(dataset_root, subjects)
    output_root = cache_root(dataset_root)
    return [build_subject_cache(dataset_root, output_root, int(subject_id)) for subject_id in subjects]


def load_subject_cache(dataset_root: Path, processed_root: str | Path | None, subject_id: int):
    import torch

    root = cache_root(dataset_root, processed_root)
    path = cache_path(root, int(subject_id))
    if not path.exists():
        raise FileNotFoundError(
            f"Missing PAMAP2 subject cache: {path}. "
            "Run tools/preprocessing/prepare_pamap2.py before partitioning."
        )
    payload = torch.load(path, map_location="cpu")
    source = subject_path(validate_raw_root(dataset_root, [subject_id]), int(subject_id))
    expected = expected_cache_metadata(source)
    if not payload_matches_cache(payload, expected):
        raise ValueError(
            f"PAMAP2 subject cache is stale or incompatible: {path}. "
            "Regenerate it with tools/preprocessing/prepare_pamap2.py."
        )
    return payload["modalities"], payload["labels"]
