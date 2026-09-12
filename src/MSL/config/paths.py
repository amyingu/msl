"""Path helpers shared by Stage 2 and later stages."""

from pathlib import Path

TRAINING_RESULTS_DIRNAME = "training-server-fusion"


def partition_unit_root(results_root: str | Path, dataset: str, clients_per_modality: int, unit: str) -> Path:
    return (
        Path(results_root)
        / "partition"
        / str(dataset)
        / f"clients_per_modality_{int(clients_per_modality)}"
        / str(unit)
    )


def discovery_unit_root(results_root: str | Path, dataset: str, clients_per_modality: int, unit: str) -> Path:
    return (
        Path(results_root)
        / "discovery"
        / str(dataset)
        / f"clients_per_modality_{int(clients_per_modality)}"
        / str(unit)
    )


def training_unit_root(results_root: str | Path, dataset: str, clients_per_modality: int, clients_per_round: int, unit: str) -> Path:
    return (
        Path(results_root)
        / TRAINING_RESULTS_DIRNAME
        / str(dataset)
        / f"clients_per_modality_{int(clients_per_modality)}"
        / f"B{int(clients_per_round)}"
        / str(unit)
    )


def development_search_root(dataset: str, local_root: str | Path = "local") -> Path:
    return Path(local_root) / "development" / "discovery_search" / str(dataset)
