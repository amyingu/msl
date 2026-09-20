"""Stage3 output paths for the HDC baseline. Stage1/Stage2 still live under results/."""

from __future__ import annotations

from pathlib import Path

from MSL.training.config import condition_name


def hdc_run_dir(
    output_root: str | Path,
    dataset: str,
    clients_per_modality: int,
    clients_per_round: int,
    unit: str,
    scheduler: str,
    discovery_method: str | None,
    fusion: str,
    seed: int,
) -> Path:
    return (
        Path(output_root)
        / str(dataset)
        / f"clients_per_modality_{int(clients_per_modality)}"
        / f"B{int(clients_per_round)}"
        / str(unit)
        / condition_name(scheduler, discovery_method)
        / str(fusion)
        / f"seed_{int(seed)}"
    )
