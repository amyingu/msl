"""CSV, metadata, and audit writers for encoder profiles."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CSV_FIELDS = [
    "dataset",
    "modality",
    "encoder",
    "layer_index",
    "layer_name",
    "layer_type",
    "batch_size",
    "warmup",
    "repeats",
    "avg_forward_time_ns",
    "avg_frequency_hz",
    "cycles_per_sample",
    "cycles_unit",
    "output_shape_per_sample",
    "output_dtype",
    "output_bytes_per_sample",
    "output_size_unit",
]

DEFAULT_OUTPUT_ROOT = Path("results/d2d/encoder-profile")
CYCLES_DEFINITION = (
    "equivalent cycles/sample estimated from measured forward time and mean observed CPU frequency"
)


def shape_cell(shape: list[int]) -> str:
    return json.dumps([int(v) for v in shape], separators=(",", ":"))


def layer_row(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "dataset": record["dataset"],
        "modality": record["modality"],
        "encoder": record["encoder"],
        "layer_index": record["layer_index"],
        "layer_name": record["layer_name"],
        "layer_type": record["layer_type"],
        "batch_size": record["batch_size"],
        "warmup": record["warmup"],
        "repeats": record["repeats"],
        "avg_forward_time_ns": record["avg_forward_time_ns"],
        "avg_frequency_hz": record["avg_frequency_hz"],
        "cycles_per_sample": record["cycles_per_sample"],
        "cycles_unit": "cycles/sample",
        "output_shape_per_sample": shape_cell(record["output_shape_per_sample"]),
        "output_dtype": record["output_dtype"],
        "output_bytes_per_sample": record["output_bytes_per_sample"],
        "output_size_unit": "bytes/sample",
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(layer_row(row))


def dataset_csv_name(dataset: str, modality: str, encoder: str) -> str:
    return f"{dataset}_{modality}_{encoder}.csv"


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_metadata(base: dict[str, Any]) -> dict[str, Any]:
    return {
        "generated_at": utc_now(),
        "frequency_source": "/proc/cpuinfo",
        "frequency_statistic": "mean",
        "cycles_definition": CYCLES_DEFINITION,
        "cycle_unit": "cycles/sample",
        "activation_unit": "bytes/sample",
        "model_mode": "train",
        "forward_only": True,
        **base,
    }
