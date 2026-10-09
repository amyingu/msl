"""Versioned YAML configuration loading and validation."""

from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCHEDULING_CONFIG = PROJECT_ROOT / "configs/scheduling/default.yaml"
DEFAULT_D2D_CONFIG = PROJECT_ROOT / "configs/d2d/default.yaml"
DEFAULT_DATA_CONFIG_ROOT = PROJECT_ROOT / "configs/data"


def _yaml(path: Path) -> dict[str, Any]:
    resolved = Path(path).resolve()
    payload = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"configuration must be a mapping: {resolved}")
    return payload


def scheduling_config(path: str | Path | None = None) -> dict[str, Any]:
    selected = Path(path or os.environ.get("MSL_SCHEDULING_CONFIG", DEFAULT_SCHEDULING_CONFIG))
    cfg = _yaml(selected)
    required = {
        "config_version",
        "datasets",
        "formal_discovery_methods",
        "training_conditions",
        "centralized_conditions",
        "seeds",
        "rounds",
        "eval_every",
        "q_max",
        "fusion_protocol",
        "scheduling_multipliers",
        "quality_target_levels",
        "training_defaults",
    }
    missing = sorted(required - set(cfg))
    if missing:
        raise ValueError(f"missing scheduling configuration keys: {missing}")
    if cfg["config_version"] != "scheduling-dynamic-groups-1.0":
        raise ValueError("unsupported scheduling config_version")
    if len(set(cfg["datasets"])) != len(cfg["datasets"]):
        raise ValueError("datasets must be unique")
    levels = tuple(float(value) for value in cfg["quality_target_levels"])
    if levels != tuple(sorted(set(levels))) or any(not 0.0 < value <= 1.0 for value in levels):
        raise ValueError("quality_target_levels must be unique, sorted, and in (0, 1]")
    cfg["_path"] = str(selected.resolve())
    return cfg


def data_configs(names: list[str] | tuple[str, ...] | None = None) -> dict[str, dict[str, Any]]:
    selected = tuple(names or scheduling_config()["datasets"])
    out: dict[str, dict[str, Any]] = {}
    for name in selected:
        path = DEFAULT_DATA_CONFIG_ROOT / f"{name}.yaml"
        row = _yaml(path)
        if row.get("dataset") != name:
            raise ValueError(f"dataset identity mismatch in {path}")
        modalities = list(row.get("modalities", ()))
        assignments = row.get("client_assignments", {})
        clients_per_modality = int(row.get("clients_per_modality", 0))
        if set(assignments) != set(modalities):
            raise ValueError(f"client assignments do not match modalities in {path}")
        flattened = [client for modality in modalities for client in assignments[modality]]
        if len(flattened) != clients_per_modality * len(modalities) or len(set(flattened)) != len(flattened):
            raise ValueError(f"invalid client assignment manifest in {path}")
        training = row.pop("training")
        row.update(training)
        row["q"] = int(row.pop("true_modalities"))
        row["_path"] = str(path.resolve())
        out[name] = row
    return deepcopy(out)


def d2d_config(path: str | Path | None = None) -> dict[str, Any]:
    selected = Path(path or os.environ.get("MSL_D2D_CONFIG", DEFAULT_D2D_CONFIG))
    cfg = _yaml(selected)
    if cfg.get("config_version") != "d2d-physical-links-3.0":
        raise ValueError("unsupported D2D config_version")
    cfg["_path"] = str(selected.resolve())
    return cfg
