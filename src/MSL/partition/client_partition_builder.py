"""读取数据集并写出 manifest-only 单模态客户端划分产物。"""
import csv
import json
from pathlib import Path
from typing import Callable

import torch

from MSL.partition.split_validation import resolve_project_path


# 按 train label 比例划分单模态客户端，保证每个客户端的 label 比例接近全局 train。
def _split_indices_stratified(
    labels: torch.Tensor,
    num_clients: int,
    seed: int
):
    generator = torch.Generator().manual_seed(int(seed))

    client_indices = [
        []
        for _ in range(num_clients)
    ]

    unique_labels = torch.unique(labels)

    for label in unique_labels:

        label_indices = torch.where(
            labels == label
        )[0]

        perm = torch.randperm(
            len(label_indices),
            generator=generator
        )

        label_indices = label_indices[perm]

        chunks = torch.tensor_split(
            label_indices,
            num_clients
        )

        for client_id, chunk in enumerate(chunks):
            client_indices[client_id].extend(
                chunk.tolist()
            )

    result = []

    for indices in client_indices:

        indices = torch.tensor(
            indices,
            dtype=torch.long
        )

        perm = torch.randperm(
            len(indices),
            generator=generator
        )

        result.append(indices[perm])

    return result


def build_client_partition(cfg: dict, project_root: Path):
    dataset = load_dataset(cfg, project_root)
    partition_cfg = cfg.get("partition", {})
    dataset_type = str(cfg.get("dataset", {}).get("type", dataset.get("name", "uci_har")))
    if "output_dir" not in partition_cfg:
        raise ValueError("partition.output_dir is required for partition generation.")
    output_dir = resolve_project_path(project_root, partition_cfg["output_dir"])
    train = dataset["train"]
    test = dataset["test"]
    modality_names = dataset["modality_names"]
    input_shapes = dataset.get("modality_input_shapes", [list(train["modalities"][i].shape[1:]) for i in range(len(modality_names))])
    modality_encoder_types = dataset.get("modality_encoder_types")
    if modality_encoder_types is None:
        default_encoder_type = cfg.get("partition", {}).get("encoder_type", "time_series")
        modality_encoder_types = [str(default_encoder_type)] * len(modality_names)
    clients_per_modality = int(partition_cfg.get("clients_per_modality", cfg.get("clients_per_modality", 10)))
    split_protocol = str(cfg.get("dataset", {}).get("split_protocol", "subject_disjoint"))
    output_split_protocol = str(partition_cfg.get("split_protocol_name", split_protocol))
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing client partition directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    seed = int(cfg.get("seed", 42))
    num_classes = int(cfg.get("num_classes", int(torch.max(torch.cat([train["labels"], test["labels"]])).item()) + 1))
    for split_name, labels in (("train", train["labels"]), ("test", test["labels"])):
        if labels.numel() == 0:
            raise ValueError(f"{dataset_type} {split_name} split is empty.")
        if int(labels.min().item()) < 0 or int(labels.max().item()) >= num_classes:
            raise ValueError(
                f"{dataset_type} {split_name} labels must be within [0, {num_classes - 1}], "
                f"got min={int(labels.min().item())} max={int(labels.max().item())}."
            )

    clients = []
    truth_rows = []
    client_id_num = 0
    for modality_id, modality_name in enumerate(modality_names):
        splits = _split_indices_stratified(train["labels"], clients_per_modality, seed + modality_id)
        for idx in splits:
            client_id = f"client_{client_id_num:03d}"
            clients.append({"client_id": client_id, "sample_indices": [int(v) for v in idx.tolist()]})
            truth_rows.append({
                "client_id": client_id,
                "true_modality_id": int(modality_id),
                "true_modality_name": str(modality_name),
            })
            client_id_num += 1

    with (output_dir / "true-modality.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["client_id", "true_modality_id", "true_modality_name"],
        )
        writer.writeheader()
        writer.writerows(truth_rows)

    train_subjects = (
        sorted({int(v) for v in train["subject_ids"].tolist()})
        if train.get("subject_ids") is not None
        else None
    )
    test_subjects = (
        sorted({int(v) for v in test["subject_ids"].tolist()})
        if test.get("subject_ids") is not None
        else None
    )
    train_sessions = (
        sorted({int(v) for v in train["session_ids"].tolist()})
        if train.get("session_ids") is not None
        else None
    )
    test_sessions = (
        sorted({int(v) for v in test["session_ids"].tolist()})
        if test.get("session_ids") is not None
        else None
    )
    partition = {
        "dataset": dataset_type,
        "unit": str(cfg.get("unit")),
        "split_protocol": output_split_protocol,
        "partition_seed": seed,
        "client_partition_method": "label_stratified_balanced",
        "num_classes": num_classes,
        "clients_per_modality": clients_per_modality,
        "modalities": [
            {
                "modality_id": i,
                "modality_name": name,
                "encoder_type": str(modality_encoder_types[i]),
                "input_shape": [int(v) for v in input_shapes[i]],
            }
            for i, name in enumerate(modality_names)
        ],
        "clients": clients,
    }
    if train_sessions is not None or test_sessions is not None:
        partition["train_sessions"] = list(train_sessions or [])
        partition["test_sessions"] = list(test_sessions or [])
    else:
        partition["train_subjects"] = list(train_subjects or [])
        partition["test_subjects"] = list(test_subjects or [])
    if dataset.get("excluded_subjects"):
        partition["excluded_subjects"] = [int(value) for value in dataset["excluded_subjects"]]
    with (output_dir / "partition.json").open("w", encoding="utf-8") as f:
        json.dump(partition, f, indent=2)

    return partition

DatasetLoader = Callable[[dict, Path], dict]

_DATASET_LOADERS: dict[str, DatasetLoader] = {}


def register_dataset_loader(name: str, loader: DatasetLoader) -> None:
    key = str(name).strip().lower()
    if not key:
        raise ValueError("Dataset loader name cannot be empty.")
    _DATASET_LOADERS[key] = loader


def available_datasets() -> list[str]:
    return sorted(_DATASET_LOADERS)


def load_dataset(cfg: dict, project_root: Path) -> dict:
    dataset_cfg = cfg.get("dataset", {})
    dataset_type = str(dataset_cfg.get("type", "uci_har")).strip().lower()
    if dataset_type not in _DATASET_LOADERS:
        supported = ", ".join(available_datasets()) or "<none>"
        raise ValueError(f"Unsupported dataset.type: {dataset_type}. Supported datasets: {supported}")

    dataset = _DATASET_LOADERS[dataset_type](cfg, project_root)
    validate_dataset_contract(dataset, dataset_type)
    return dataset


def validate_dataset_contract(dataset: dict, dataset_type: str = "<unknown>") -> None:
    required_top = {"train", "test", "modality_names", "modality_input_shapes"}
    missing_top = sorted(required_top - set(dataset))
    if missing_top:
        raise ValueError(f"Dataset '{dataset_type}' is missing required keys: {missing_top}")

    modality_names = list(dataset["modality_names"])
    input_shapes = list(dataset["modality_input_shapes"])
    encoder_types = list(dataset.get("modality_encoder_types", []))
    if len(modality_names) == 0:
        raise ValueError(f"Dataset '{dataset_type}' must define at least one modality.")
    if len(input_shapes) != len(modality_names):
        raise ValueError(
            f"Dataset '{dataset_type}' has mismatched modality_names and modality_input_shapes lengths: "
            f"{len(modality_names)} vs {len(input_shapes)}"
        )
    if encoder_types and len(encoder_types) != len(modality_names):
        raise ValueError(
            f"Dataset '{dataset_type}' has mismatched modality_names and modality_encoder_types lengths: "
            f"{len(modality_names)} vs {len(encoder_types)}"
        )

    for split_name in ("train", "test"):
        split = dataset[split_name]
        if "modalities" not in split or "labels" not in split:
            raise ValueError(f"Dataset '{dataset_type}' split '{split_name}' must contain modalities and labels.")
        modalities = split["modalities"]
        labels = split["labels"]
        modality_lengths = split.get("modality_lengths")
        if len(modalities) != len(modality_names):
            raise ValueError(
                f"Dataset '{dataset_type}' split '{split_name}' has {len(modalities)} modalities, "
                f"expected {len(modality_names)}."
            )
        if modality_lengths is not None and len(modality_lengths) != len(modality_names):
            raise ValueError(
                f"Dataset '{dataset_type}' split '{split_name}' has invalid modality_lengths count."
            )
        if not torch.is_tensor(labels):
            raise TypeError(f"Dataset '{dataset_type}' split '{split_name}' labels must be a torch.Tensor.")
        n = int(labels.shape[0])
        for idx, x in enumerate(modalities):
            if not torch.is_tensor(x):
                raise TypeError(
                    f"Dataset '{dataset_type}' split '{split_name}' modality {idx} must be a torch.Tensor."
                )
            if int(x.shape[0]) != n:
                raise ValueError(
                    f"Dataset '{dataset_type}' split '{split_name}' modality {idx} sample count "
                    f"{int(x.shape[0])} does not match labels {n}."
                )
            actual_shape = [int(v) for v in x.shape[1:]]
            expected_shape = [int(v) for v in input_shapes[idx]]
            if n > 0 and actual_shape != expected_shape:
                raise ValueError(
                    f"Dataset '{dataset_type}' split '{split_name}' modality {idx} shape "
                    f"{actual_shape} does not match modality_input_shapes {expected_shape}."
                )
            if modality_lengths is not None:
                lengths = modality_lengths[idx]
                if not torch.is_tensor(lengths) or lengths.ndim != 1 or int(lengths.shape[0]) != n:
                    raise ValueError(
                        f"Dataset '{dataset_type}' split '{split_name}' modality {idx} lengths "
                        "must be a 1D tensor aligned with labels."
                    )
                if x.ndim < 3 or torch.any(lengths <= 0) or torch.any(lengths > int(x.shape[1])):
                    raise ValueError(
                        f"Dataset '{dataset_type}' split '{split_name}' modality {idx} has invalid lengths."
                    )


from MSL.partition.datasets.uci_har import load_uci_har_dataset
from MSL.partition.datasets.mhealth import load_mhealth_dataset
from MSL.partition.datasets.pamap2 import load_pamap2_dataset
from MSL.partition.datasets.iemocap import load_iemocap_dataset


register_dataset_loader("uci_har", load_uci_har_dataset)
register_dataset_loader("mhealth", load_mhealth_dataset)
register_dataset_loader("pamap2", load_pamap2_dataset)
register_dataset_loader("iemocap", load_iemocap_dataset)
