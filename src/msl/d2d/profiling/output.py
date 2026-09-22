"""CSV writer for the formal HDC profile."""

from __future__ import annotations

import csv
import json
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
