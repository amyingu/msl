"""Shared capability snapshot and encoder profiles. Communication is not the objective."""

from __future__ import annotations

import csv
import hashlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from msl.protocol import DATASETS

# Nominal device tiers (Hz). Same snapshot for every D2D policy.
CAPABILITY_TIERS_HZ = (0.4e9, 1.0e9, 2.0e9)
PROFILE_CSV = Path("outputs/d2d/encoder-profile/all_encoder_profiles.csv")
HDC_PROFILE_CSV = Path("outputs/d2d/encoder-profile/hdc_encoder_profiles.csv")


@dataclass(frozen=True)
class LayerCost:
    layer_index: int
    layer_name: str
    cycles_per_sample: float
    output_bytes_per_sample: float


def _stable_tier(client_id: str, seed: int) -> int:
    text = f"{seed}\n{client_id}"
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big") % len(CAPABILITY_TIERS_HZ)


def assign_capabilities(client_ids: list[str], seed: int = 101) -> dict[str, float]:
    return {cid: float(CAPABILITY_TIERS_HZ[_stable_tier(cid, seed)]) for cid in client_ids}


def load_layer_costs(csv_path: Path = PROFILE_CSV) -> dict[tuple[str, str], list[LayerCost]]:
    grouped: dict[tuple[str, str], list[LayerCost]] = defaultdict(list)
    with csv_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (str(row["dataset"]), str(row["modality"]))
            grouped[key].append(
                LayerCost(
                    int(row["layer_index"]),
                    str(row["layer_name"]),
                    float(row["cycles_per_sample"]),
                    float(row["output_bytes_per_sample"]),
                )
            )
    for key in grouped:
        grouped[key] = sorted(grouped[key], key=lambda item: item.layer_index)
    return dict(grouped)


def phi_prefix_suffix(layers: list[LayerCost], cut: int) -> tuple[float, float]:
    """cut = last prefix layer index. Suffix is cut+1 .. end. cut=-1 means all suffix (illegal for ours)."""
    if cut < -1 or cut >= len(layers):
        raise ValueError(f"cut={cut} out of range for {len(layers)} layers")
    prefix = sum(layer.cycles_per_sample for layer in layers[: cut + 1])
    suffix = sum(layer.cycles_per_sample for layer in layers[cut + 1 :])
    return float(prefix), float(suffix)


def protocol_batch_size(dataset: str) -> int:
    return int(DATASETS[dataset]["batch_size"])


def workload_n_k(frequency_hz: float, f_max: float, batch_size: int) -> int:
    """n_k <= batch_size, proportional to nominal capability vs the strongest scheduled peer."""
    if frequency_hz <= 0 or f_max <= 0:
        raise ValueError("frequencies must be positive")
    return max(1, min(int(batch_size), int(round(batch_size * frequency_hz / f_max))))
