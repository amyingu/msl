"""Freeze one dataset-level quality target shared by scheduling and D2D."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

from msl.protocol import CENTRALIZED_WEAK_CONDITION, DATASETS, SEEDS, dataset_names


TARGET_LEVELS = (0.60, 0.75, 0.90)
TARGET_FILENAME = "QUALITY_TARGETS.json"


def build_quality_targets(run_root: Path) -> dict:
    datasets = {}
    for dataset in dataset_names():
        seed_references = {}
        for seed in SEEDS:
            curve_path = (
                run_root
                / dataset
                / DATASETS[dataset]["unit"]
                / CENTRALIZED_WEAK_CONDITION
                / f"seed_{seed}"
                / "convergence.json"
            )
            if not curve_path.is_file():
                raise FileNotFoundError(f"missing Centralized-Weak curve: {curve_path}")
            curve = sorted(json.loads(curve_path.read_text(encoding="utf-8")), key=lambda row: int(row["round"]))
            if len(curve) < 5:
                raise ValueError(f"Centralized-Weak curve has fewer than five evaluations: {curve_path}")
            final_five = [float(row["macro_f1"]) for row in curve[-5:]]
            seed_references[str(seed)] = {
                "rounds": [int(row["round"]) for row in curve[-5:]],
                "macro_f1": final_five,
                "mean": sum(final_five) / len(final_five),
            }
        reference = sum(row["mean"] for row in seed_references.values()) / len(seed_references)
        datasets[dataset] = {
            "reference_macro_f1": reference,
            "seed_references": seed_references,
            "thresholds": {f"{level:.2f}": level * reference for level in TARGET_LEVELS},
        }
    return {
        "protocol": "dynamic-centralized-weak-final-five-v1",
        "reference": "mean across seeds of each seed's final five Centralized-Weak evaluations",
        "levels": list(TARGET_LEVELS),
        "datasets": datasets,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def freeze_quality_targets(run_root: Path) -> Path:
    path = run_root / TARGET_FILENAME
    path.write_text(json.dumps(build_quality_targets(run_root), indent=2) + "\n", encoding="utf-8")
    return path


def load_quality_targets(run_root: Path) -> dict:
    path = run_root / TARGET_FILENAME
    if not path.is_file():
        raise FileNotFoundError(f"quality targets are not frozen: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("protocol") != "dynamic-centralized-weak-final-five-v1":
        raise ValueError(f"unsupported quality-target protocol in {path}")
    if tuple(float(value) for value in payload.get("levels", ())) != TARGET_LEVELS:
        raise ValueError(f"quality-target levels drifted in {path}")
    if set(payload.get("datasets", {})) != set(dataset_names()):
        raise ValueError(f"quality targets do not cover all datasets: {path}")
    return payload


def dataset_thresholds(targets: dict, dataset: str) -> dict[float, float]:
    row = targets["datasets"][dataset]
    return {level: float(row["thresholds"][f"{level:.2f}"]) for level in TARGET_LEVELS}
