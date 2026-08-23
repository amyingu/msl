"""Final Stage-1 partition runtime."""
from __future__ import annotations

import shutil
from copy import deepcopy
from pathlib import Path

from MSL.partition.protocol import DATASET_PROTOCOLS
from MSL.partition.utils import safe_result_component

UCI_REPEAT_SEEDS = {
    "repeat_01": 42,
    "repeat_02": 123,
    "repeat_03": 2025,
    "repeat_04": 3407,
    "repeat_05": 7777,
}

FOLD_SEEDS = {
    "mhealth": 42,
    "pamap2": 42,
    "iemocap": 42,
}

UNIT_COUNTS = {
    "uci_har": 5,
    "mhealth": 5,
    "pamap2": 8,
    "iemocap": 5,
}

OUTPUT_SPLIT_PROTOCOLS = {
    "uci_har": "official_subject_split",
    "mhealth": "subject_5fold",
    "pamap2": "subject_8fold_loso",
    "iemocap": "session_5fold_loso",
}


def validate_clients_per_modality(value: int) -> int:
    value = int(value)
    if value <= 0:
        raise ValueError("--clients-per-modality must be an integer > 0.")
    return value


def resolve_unit(dataset: str, unit: str) -> dict:
    dataset = safe_result_component(dataset)
    unit = str(unit)
    if dataset == "uci_har":
        if unit not in UCI_REPEAT_SEEDS:
            raise ValueError("UCI-HAR unit must be one of repeat_01 ... repeat_05.")
        return {
            "dataset": dataset,
            "unit": unit,
            "seed": int(UCI_REPEAT_SEEDS[unit]),
            "loader_split_protocol": "subject_disjoint_70_30",
            "output_split_protocol": OUTPUT_SPLIT_PROTOCOLS[dataset],
            "fold": None,
        }
    if dataset not in UNIT_COUNTS:
        raise ValueError(f"Unknown dataset: {dataset}")
    prefix = "fold_"
    if not unit.startswith(prefix):
        raise ValueError(f"{dataset} unit must be fold_XX.")
    fold = int(unit[len(prefix) :])
    if fold < 1 or fold > int(UNIT_COUNTS[dataset]):
        raise ValueError(f"{dataset} unit must be in fold_01 ... fold_{UNIT_COUNTS[dataset]:02d}.")
    template = DATASET_PROTOCOLS[dataset]["dataset"]["split_protocol_template"]
    return {
        "dataset": dataset,
        "unit": f"fold_{fold:02d}",
        "seed": int(FOLD_SEEDS[dataset]),
        "loader_split_protocol": template.format(fold=fold),
        "output_split_protocol": OUTPUT_SPLIT_PROTOCOLS[dataset],
        "fold": fold,
    }


def stage1_result_path(results_root: Path | str, dataset: str, clients_per_modality: int, unit: str) -> Path:
    return (
        Path(results_root)
        / "partition"
        / safe_result_component(dataset)
        / f"clients_per_modality_{int(clients_per_modality)}"
        / str(unit)
    )


def build_stage1_config(dataset: str, clients_per_modality: int, unit_info: dict, output_dir: Path) -> dict:
    protocol = deepcopy(DATASET_PROTOCOLS[dataset])
    dataset_cfg = deepcopy(protocol["dataset"])
    dataset_cfg["type"] = dataset
    dataset_cfg["name"] = dataset
    dataset_cfg["split_protocol"] = unit_info["loader_split_protocol"]
    return {
        "dataset": dataset_cfg,
        "partition": {
            "output_dir": str(output_dir),
            "clients_per_modality": int(clients_per_modality),
            "split_protocol_name": unit_info["output_split_protocol"],
        },
        "unit": unit_info["unit"],
        "clients_per_modality": int(clients_per_modality),
        "seed": int(unit_info["seed"]),
        "num_classes": int(protocol["num_classes"]),
        "model": {
            "encoder": deepcopy(protocol.get("encoder", {})),
            "encoders": deepcopy(protocol.get("encoders", {})),
        },
    }


def build_stage1_partition(dataset: str, clients_per_modality: int, unit: str, results_root: Path | str, project_root: Path) -> dict:
    dataset = safe_result_component(dataset)
    clients_per_modality = validate_clients_per_modality(clients_per_modality)
    unit_info = resolve_unit(dataset, unit)
    final_dir = stage1_result_path(results_root, dataset, clients_per_modality, unit_info["unit"])
    if final_dir.exists() and any(final_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing Stage-1 partition leaf: {final_dir}")
    temp_dir = final_dir.with_name(f".{final_dir.name}.tmp")
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    cfg = build_stage1_config(dataset, clients_per_modality, unit_info, temp_dir)
    try:
        from MSL.partition.clients import prepare_clients

        payload = prepare_clients(cfg, project_root)
        final_dir.parent.mkdir(parents=True, exist_ok=True)
        if final_dir.exists():
            final_dir.rmdir()
        temp_dir.replace(final_dir)
    except Exception:
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
        raise
    return {
        "dataset": dataset,
        "unit": unit_info["unit"],
        "clients_per_modality": clients_per_modality,
        "output_dir": str(final_dir),
        "dataset_partition": payload,
    }
