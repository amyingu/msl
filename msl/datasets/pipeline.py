"""Hold-out loaders and label-stratified unimodal clients."""

from __future__ import annotations

import csv
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from msl.datasets.iemocap import FEATURE_RECIPE, assert_complete_cache, load_manifest
from msl.protocol import DATASETS, NUM_CLASSES

PAMAP2_ACTIVITY_IDS = [1, 2, 3, 4, 5, 6, 7, 12, 13, 16, 17, 24]
PLACEMENT_COLUMNS = {
    "hand": [4, 5, 6, 10, 11, 12, 13, 14, 15],
    "chest": [21, 22, 23, 27, 28, 29, 30, 31, 32],
    "ankle": [38, 39, 40, 44, 45, 46, 47, 48, 49],
}
PAMAP2_WINDOW = 512
PAMAP2_STRIDE = 100
MHEALTH_COLUMNS = {
    "acc": [0, 1, 2, 5, 6, 7, 14, 15, 16],
    "gyro": [8, 9, 10, 17, 18, 19],
    "mag": [11, 12, 13, 20, 21, 22],
    "ecg": [3, 4],
}
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("MSL_DATA_ROOT", PROJECT_ROOT / "data" / "raw"))


def split_clients(labels: torch.Tensor, num_clients: int, seed: int) -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(int(seed))
    client_indices = [[] for _ in range(num_clients)]
    for label in torch.unique(labels):
        label_indices = torch.where(labels == label)[0]
        perm = torch.randperm(len(label_indices), generator=generator)
        label_indices = label_indices[perm]
        chunks = torch.tensor_split(label_indices, num_clients)
        for client_id, chunk in enumerate(chunks):
            client_indices[client_id].extend(chunk.tolist())
    result = []
    for indices in client_indices:
        tensor = torch.tensor(indices, dtype=torch.long)
        perm = torch.randperm(len(tensor), generator=generator)
        result.append(tensor[perm])
    return result


def _normalize_from_train(train, test):
    out_train, out_test = [], []
    for x_train, x_test in zip(train["modalities"], test["modalities"]):
        mean = x_train.mean(dim=(0, 2), keepdim=True)
        std = x_train.std(dim=(0, 2), keepdim=True).clamp_min(1e-6)
        out_train.append((x_train - mean) / std)
        out_test.append((x_test - mean) / std)
    return {**train, "modalities": out_train}, {**test, "modalities": out_test}


def _uci(spec: dict, data_root: Path = DATA_ROOT) -> dict:
    root = data_root / "UCI-HAR"

    def load(split: str):
        split_dir = root / split
        sig = split_dir / "Inertial Signals"
        body = [np.loadtxt(sig / f"body_acc_{a}_{split}.txt", dtype=np.float32) for a in "xyz"]
        total = [np.loadtxt(sig / f"total_acc_{a}_{split}.txt", dtype=np.float32) for a in "xyz"]
        gyro = [np.loadtxt(sig / f"body_gyro_{a}_{split}.txt", dtype=np.float32) for a in "xyz"]
        acc = np.stack(body + total, axis=1).astype(np.float32)
        gyro = np.stack(gyro, axis=1).astype(np.float32)
        labels = np.loadtxt(split_dir / f"y_{split}.txt", dtype=np.int64) - 1
        subjects = np.loadtxt(split_dir / f"subject_{split}.txt", dtype=np.int64)
        return {
            "modalities": [torch.tensor(acc), torch.tensor(gyro)],
            "labels": torch.tensor(labels, dtype=torch.long),
            "subjects": torch.tensor(subjects, dtype=torch.long),
        }

    def select(split, ids):
        requested = {int(v) for v in ids}
        mask = torch.tensor([int(v) in requested for v in split["subjects"].tolist()])
        return {
            "modalities": [x[mask].contiguous() for x in split["modalities"]],
            "labels": split["labels"][mask].contiguous(),
            "subject_ids": split["subjects"][mask].contiguous(),
        }

    official_train, official_test = load("train"), load("test")
    train = select(official_train, spec["train_ids"])
    test = select(official_test, spec["test_ids"])
    shapes = [[int(v) for v in train["modalities"][i].shape[1:]] for i in range(2)]
    return {
        "train": train,
        "test": test,
        "modality_names": list(spec["modalities"]),
        "modality_input_shapes": shapes,
        "modality_encoder_types": list(spec["encoder_types"]),
    }


def _mhealth_windows(features, labels):
    names = list(MHEALTH_COLUMNS)
    buckets = {name: [] for name in names}
    y_windows = []
    window, stride = 128, 64
    for start in range(0, len(labels) - window + 1, stride):
        y = labels[start : start + window]
        values, counts = np.unique(y, return_counts=True)
        majority = int(values[int(np.argmax(counts))])
        if counts.max() / window < 0.6 or majority == 0:
            continue
        for name, columns in MHEALTH_COLUMNS.items():
            buckets[name].append(features[start : start + window, columns].T)
        y_windows.append(majority - 1)
    if not y_windows:
        raise RuntimeError("No MHEALTH windows were produced.")
    return [np.stack(buckets[name]).astype(np.float32) for name in names], np.asarray(y_windows, dtype=np.int64)


def _mhealth(spec: dict, data_root: Path = DATA_ROOT) -> dict:
    root = data_root / "MHEALTH"

    def build(ids):
        mods, ys, sids = [[] for _ in MHEALTH_COLUMNS], [], []
        for sid in ids:
            data = np.loadtxt(root / f"mHealth_subject{int(sid)}.log", dtype=np.float32)
            windows, y = _mhealth_windows(data[:, :23], data[:, 23].astype(np.int64))
            for i, x in enumerate(windows):
                mods[i].append(x)
            ys.append(y)
            sids.extend([int(sid)] * len(y))
        return {
            "modalities": [torch.tensor(np.concatenate(parts, axis=0), dtype=torch.float32) for parts in mods],
            "labels": torch.tensor(np.concatenate(ys), dtype=torch.long),
            "subject_ids": torch.tensor(sids, dtype=torch.long),
        }

    train, test = _normalize_from_train(build(spec["train_ids"]), build(spec["test_ids"]))
    shapes = [[int(v) for v in train["modalities"][i].shape[1:]] for i in range(len(spec["modalities"]))]
    return {
        "train": train,
        "test": test,
        "modality_names": list(spec["modalities"]),
        "modality_input_shapes": shapes,
        "modality_encoder_types": list(spec["encoder_types"]),
    }


def _interpolate_interior(values: np.ndarray) -> np.ndarray:
    out = np.asarray(values, dtype=np.float32).copy()
    index = np.arange(out.shape[0])
    for column in range(out.shape[1]):
        col = out[:, column]
        finite = np.isfinite(col)
        if int(finite.sum()) < 2:
            continue
        missing = ~finite
        first, last = int(index[finite][0]), int(index[finite][-1])
        interior = missing & (index >= first) & (index <= last)
        if interior.any():
            out[interior, column] = np.interp(index[interior], index[finite], col[finite])
    return out


def _activity_segments(labels: np.ndarray):
    valid = set(PAMAP2_ACTIVITY_IDS)
    cuts = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1, len(labels)]
    for start, end in zip(cuts[:-1], cuts[1:]):
        activity = int(labels[start])
        if activity in valid:
            yield start, end, activity


def _pamap2_protocol_dir(root: Path) -> Path:
    for candidate in (
        root / "PAMAP2_Dataset" / "PAMAP2_Dataset" / "Protocol",
        root / "PAMAP2_Dataset" / "Protocol",
        root / "Protocol",
    ):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Cannot find PAMAP2 Protocol directory under {root}")


def _window_pamap2_subject(data: np.ndarray) -> dict:
    labels = data[:, 1].astype(int)
    names = list(PLACEMENT_COLUMNS)
    column_index = sum((PLACEMENT_COLUMNS[name] for name in names), [])
    features = _interpolate_interior(data[:, column_index])
    starts, targets = [], []
    for start, end, activity in _activity_segments(labels):
        if end - start < PAMAP2_WINDOW:
            continue
        for origin in range(start, end - PAMAP2_WINDOW + 1, PAMAP2_STRIDE):
            if not np.isfinite(features[origin : origin + PAMAP2_WINDOW]).all():
                continue
            if len(set(labels[origin : origin + PAMAP2_WINDOW].tolist())) != 1:
                continue
            starts.append(origin)
            targets.append(activity)
    if not starts:
        raise ValueError("placement windowing produced no windows")
    arrays = [
        torch.from_numpy(np.stack([features[s : s + PAMAP2_WINDOW, i * 9 : (i + 1) * 9].T for s in starts]))
        for i in range(3)
    ]
    return {"modalities": arrays, "labels": torch.tensor(targets, dtype=torch.long)}


def _pamap2(spec: dict, data_root: Path = DATA_ROOT) -> dict:
    root = _pamap2_protocol_dir(data_root / "PAMAP2")
    mapping = {label: idx for idx, label in enumerate(PAMAP2_ACTIVITY_IDS)}

    def build(ids):
        mods, ys, sids = [[] for _ in range(3)], [], []
        for sid in ids:
            data = np.loadtxt(root / f"subject{int(sid)}.dat", dtype=np.float32)
            payload = _window_pamap2_subject(data)
            labels = torch.tensor([mapping[int(v)] for v in payload["labels"].tolist()], dtype=torch.long)
            for i, x in enumerate(payload["modalities"]):
                mods[i].append(x)
            ys.append(labels)
            sids.extend([int(sid)] * len(labels))
        return {
            "modalities": [torch.cat(parts, dim=0).to(dtype=torch.float32) for parts in mods],
            "labels": torch.cat(ys),
            "subject_ids": torch.tensor(sids, dtype=torch.long),
        }

    train, test = _normalize_from_train(build(spec["train_ids"]), build(spec["test_ids"]))
    shapes = [[9, PAMAP2_WINDOW]] * 3
    return {
        "train": train,
        "test": test,
        "modality_names": list(spec["modalities"]),
        "modality_input_shapes": shapes,
        "modality_encoder_types": list(spec["encoder_types"]),
        "label_mapping": {str(k): int(v) for k, v in mapping.items()},
    }


def _standardize_iemocap(train, test):
    out_train_m, out_test_m = [], []
    for x_train, len_train, x_test, len_test in zip(
        train["modalities"], train["modality_lengths"], test["modalities"], test["modality_lengths"]
    ):
        train_mask = torch.arange(x_train.shape[1]).unsqueeze(0) < len_train.unsqueeze(1)
        valid = x_train[train_mask]
        mean = valid.mean(dim=0, keepdim=True)
        std = valid.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-6)
        for x, lengths, bucket in ((x_train, len_train, out_train_m), (x_test, len_test, out_test_m)):
            mask = (torch.arange(x.shape[1]).unsqueeze(0) < lengths.unsqueeze(1)).unsqueeze(-1)
            bucket.append(torch.where(mask, (x - mean) / std, torch.zeros_like(x)).contiguous())
    return {**train, "modalities": out_train_m}, {**test, "modalities": out_test_m}


def _iemocap(spec: dict, cache_root: Path = DATA_ROOT / "IEMOCAP") -> dict:
    processed = cache_root / "processed" / FEATURE_RECIPE
    assert_complete_cache(processed)
    manifest = load_manifest(processed)
    rows = manifest["samples"]
    sample_ids = [row["utterance_id"] for row in rows]
    if len(set(sample_ids)) != len(rows):
        raise ValueError("IEMOCAP manifest contains duplicate utterance IDs")
    labels = torch.tensor([int(row["label"]) for row in rows], dtype=torch.long)
    sessions = torch.tensor([int(row["session_id"]) for row in rows], dtype=torch.long)
    payloads = []
    for name in spec["modalities"]:
        payload = torch.load(
            processed / f"{name}.pt",
            map_location="cpu",
            weights_only=True,
        )
        if payload.get("sample_ids") != sample_ids:
            raise ValueError(f"IEMOCAP {name} sample order does not match manifest")
        payload["features"] = payload["features"].to(dtype=torch.float32)
        payload["lengths"] = payload["lengths"].to(dtype=torch.long)
        x, lengths = payload["features"], payload["lengths"]
        if (x.ndim != 3 or len(x) != len(rows) or lengths.shape != (len(rows),)
                or (lengths <= 0).any() or (lengths > x.shape[1]).any()):
            raise ValueError(f"Invalid IEMOCAP {name} feature shape or lengths")
        payloads.append(payload)

    def build(ids):
        requested = {int(v) for v in ids}
        mask = torch.tensor([int(v) in requested for v in sessions.tolist()])
        return {
            "modalities": [p["features"][mask].contiguous() for p in payloads],
            "modality_lengths": [p["lengths"][mask].contiguous() for p in payloads],
            "labels": labels[mask].contiguous(),
            "session_ids": sessions[mask].contiguous(),
        }

    train, test = _standardize_iemocap(build(spec["train_ids"]), build(spec["test_ids"]))
    shapes = [[int(v) for v in payloads[i]["features"].shape[1:]] for i in range(3)]
    return {
        "train": train,
        "test": test,
        "modality_names": list(spec["modalities"]),
        "modality_input_shapes": shapes,
        "modality_encoder_types": list(spec["encoder_types"]),
    }


LOADERS = {"uci_har": _uci, "mhealth": _mhealth, "pamap2": _pamap2, "iemocap": _iemocap}


def write_partition(out_dir: Path, dataset: str, payload: dict) -> None:
    spec = DATASETS[dataset]
    train = payload["train"]
    names = payload["modality_names"]
    types = payload["modality_encoder_types"]
    shapes = payload["modality_input_shapes"]
    clients_per_modality = int(spec["clients_per_modality"])
    partition_seed = int(spec["partition_seed"])
    clients, truth = [], []
    n = 0
    for modality_id, name in enumerate(names):
        for indices in split_clients(train["labels"], clients_per_modality, partition_seed + modality_id):
            client_id = f"client_{n:03d}"
            clients.append({"client_id": client_id, "sample_indices": [int(v) for v in indices.tolist()]})
            truth.append({"client_id": client_id, "true_modality_id": modality_id, "true_modality_name": name})
            n += 1
    expected = {
        client_id: name
        for name, client_ids in spec["client_assignments"].items()
        for client_id in client_ids
    }
    actual = {row["client_id"]: row["true_modality_name"] for row in truth}
    if actual != expected:
        raise ValueError(f"generated client assignment does not match the frozen manifest for {dataset}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "partition.json").write_text(
        json.dumps(
            {
                "dataset": dataset,
                "unit": spec["unit"],
                "split_protocol": "paper_holdout_v1",
                "partition_seed": partition_seed,
                "num_classes": NUM_CLASSES[dataset],
                "clients_per_modality": clients_per_modality,
                "modalities": [
                    {
                        "modality_id": i,
                        "modality_name": name,
                        "encoder_type": types[i],
                        "input_shape": [int(v) for v in shapes[i]],
                    }
                    for i, name in enumerate(names)
                ],
                "clients": clients,
                "train_ids": spec["train_ids"],
                "test_ids": spec["test_ids"],
            },
            indent=2,
        )
        + "\n"
    )
    with (out_dir / "true-modality.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["client_id", "true_modality_id", "true_modality_name"])
        writer.writeheader()
        writer.writerows(truth)


def reconstruct_clients(partition: dict, dataset_payload: dict) -> list[dict]:
    train = dataset_payload["train"]
    names = dataset_payload["modality_names"]
    types = dataset_payload["modality_encoder_types"]
    shapes = dataset_payload["modality_input_shapes"]
    clients = []
    for row in partition["clients"]:
        modality_id = next(item["true_modality_id"] for item in _truth_rows(partition) if item["client_id"] == row["client_id"])
        idx = torch.tensor(row["sample_indices"], dtype=torch.long)
        payload = {
            "client_id": row["client_id"],
            "samples": train["modalities"][modality_id].index_select(0, idx),
            "labels": train["labels"].index_select(0, idx),
            "encoder_type": types[modality_id],
            "input_shape": shapes[modality_id],
            "true_modality_id": modality_id,
            "true_modality_name": names[modality_id],
        }
        lengths = train.get("modality_lengths")
        if lengths is not None:
            payload["sequence_lengths"] = lengths[modality_id].index_select(0, idx)
        clients.append(payload)
    return clients


def _truth_rows(partition: dict) -> list[dict]:
    clients_per_modality = int(partition["clients_per_modality"])
    return [
        {"client_id": client["client_id"], "true_modality_id": i // clients_per_modality, "true_modality_name": partition["modalities"][i // clients_per_modality]["modality_name"]}
        for i, client in enumerate(partition["clients"])
    ]


def read_true_modality(path: Path) -> dict[str, tuple[int, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {row["client_id"]: (int(row["true_modality_id"]), row["true_modality_name"]) for row in csv.DictReader(handle)}


def test_payload(dataset_payload: dict) -> dict:
    names = dataset_payload["modality_names"]
    payload = {
        "modality_names": names,
        "modalities": {name: dataset_payload["test"]["modalities"][i] for i, name in enumerate(names)},
        "label": dataset_payload["test"]["labels"],
    }
    lengths = dataset_payload["test"].get("modality_lengths")
    if lengths is not None:
        payload["modality_lengths"] = {name: lengths[i] for i, name in enumerate(names)}
    return payload


def build_holdout(dataset: str, output_root: Path, *, data_root: Path = DATA_ROOT,
                  iemocap_cache_root: Path | None = None) -> Path:
    spec = DATASETS[dataset]
    loader_root = data_root
    if dataset == "iemocap":
        loader_root = iemocap_cache_root or data_root / "IEMOCAP"
    payload = LOADERS[dataset](spec, loader_root)
    artifact = output_root / dataset
    artifact.mkdir(parents=True, exist_ok=True)
    torch.save(payload, artifact / "dataset.pt")
    write_partition(artifact, dataset, payload)
    (artifact / "true-modality.csv").replace(artifact / "formal_modality.csv")
    return artifact
