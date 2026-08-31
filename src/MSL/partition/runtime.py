"""Runtime reconstruction from manifest-only Stage1 partition artifacts."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import torch

from MSL.partition.build_partition import build_partition_config, resolve_partition_unit
from MSL.partition.client_partition_builder import load_dataset


def read_partition(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"missing partition.json: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def read_true_modality(path: str | Path) -> dict[str, tuple[int, str]]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"missing true-modality.csv: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or set(rows[0]) != {"client_id", "true_modality_id", "true_modality_name"}:
        raise ValueError(f"true-modality.csv must have exactly client_id,true_modality_id,true_modality_name columns: {path}")
    out: dict[str, tuple[int, str]] = {}
    for row_index, row in enumerate(rows, start=2):
        client_id = str(row.get("client_id", "")).strip()
        if not client_id:
            raise ValueError(f"blank client_id in true-modality.csv at line {row_index}: {path}")
        if client_id in out:
            raise ValueError(f"duplicate client_id in true-modality.csv: {client_id}")
        out[client_id] = (int(row["true_modality_id"]), str(row["true_modality_name"]))
    return out


def dataset_for_partition(partition: dict, project_root: Path):
    unit_info = resolve_partition_unit(str(partition["dataset"]), str(partition["unit"]))
    cfg = build_partition_config(
        str(partition["dataset"]),
        int(partition["clients_per_modality"]),
        unit_info,
        Path("__runtime_no_output__"),
    )
    return load_dataset(cfg, project_root)


def modality_for_client_index(partition: dict, client_index: int) -> dict:
    modalities = list(partition["modalities"])
    per_modality = int(partition["clients_per_modality"])
    modality_index = int(client_index) // per_modality
    if modality_index < 0 or modality_index >= len(modalities):
        raise ValueError(f"client index {client_index} cannot be mapped to a modality")
    return modalities[modality_index]


def reconstruct_client_payloads(partition_root: str | Path, project_root: Path) -> list[dict]:
    partition_root = Path(partition_root)
    partition = read_partition(partition_root / "partition.json")
    dataset = dataset_for_partition(partition, project_root)
    train = dataset["train"]
    clients = []
    seen = set()
    n_train = int(train["labels"].shape[0])
    for client_index, row in enumerate(partition["clients"]):
        client_id = str(row["client_id"])
        if client_id in seen:
            raise ValueError(f"duplicate client_id in partition.json: {client_id}")
        seen.add(client_id)
        modality = modality_for_client_index(partition, client_index)
        modality_id = int(modality["modality_id"])
        indices = torch.tensor([int(v) for v in row["sample_indices"]], dtype=torch.long)
        if indices.numel() == 0:
            raise ValueError(f"empty client sample_indices for {client_id}")
        if int(indices.min().item()) < 0 or int(indices.max().item()) >= n_train:
            raise ValueError(f"sample_indices out of range for {client_id}")
        lengths = None
        modality_lengths = train.get("modality_lengths")
        if modality_lengths is not None:
            lengths = modality_lengths[modality_id][indices].contiguous()
        payload = {
            "client_id": client_id,
            "samples": train["modalities"][modality_id][indices].contiguous(),
            "labels": train["labels"][indices].contiguous(),
            "encoder_type": str(modality["encoder_type"]),
            "input_shape": [int(v) for v in modality["input_shape"]],
        }
        if lengths is not None:
            payload["sequence_lengths"] = lengths
        clients.append(payload)
    return clients


def reconstruct_test_payload(partition_root: str | Path, project_root: Path) -> dict:
    partition_root = Path(partition_root)
    partition = read_partition(partition_root / "partition.json")
    dataset = dataset_for_partition(partition, project_root)
    test = dataset["test"]
    modality_names = [str(item["modality_name"]) for item in partition["modalities"]]
    payload = {
        "label": test["labels"].contiguous(),
        "modalities": {
            name: test["modalities"][idx].contiguous()
            for idx, name in enumerate(modality_names)
        },
        "modality_names": modality_names,
        "modality_input_shapes": {
            str(item["modality_name"]): [int(v) for v in item["input_shape"]]
            for item in partition["modalities"]
        },
        "split": "test",
    }
    if test.get("modality_lengths") is not None:
        payload["modality_lengths"] = {
            name: test["modality_lengths"][idx].contiguous()
            for idx, name in enumerate(modality_names)
        }
    return payload
