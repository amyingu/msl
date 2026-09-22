"""Frozen D2D protocol configuration loader."""

from __future__ import annotations

import json
from pathlib import Path


CONFIG_PATH = Path("configs/d2d.json")
RANGE_KEYS = ("f_hz", "r_cs_bps", "r_d2d_bps")


def validate_config(config: dict) -> dict:
    """Reject invalid device/link ranges before a D2D experiment starts."""
    for key in RANGE_KEYS:
        if key not in config:
            raise ValueError(f"missing D2D config range: {key}")
        bounds = config[key]
        try:
            low = float(bounds["low"])
            high = float(bounds["high"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{key} must define numeric low/high bounds") from exc
        if low <= 0 or high <= 0 or low > high:
            raise ValueError(f"invalid {key} range: low={low}, high={high}")
    return config


def load_config(path: str | Path = CONFIG_PATH) -> dict:
    return validate_config(json.loads(Path(path).read_text(encoding="utf-8")))
