"""Oracle-relative convergence target analysis."""

from __future__ import annotations

import csv
import json
from pathlib import Path

RATIOS = (0.60, 0.75, 0.90)


def read_curve(path: str | Path) -> list[dict]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def analyze_curves(curves: dict[str, list[dict]], oracle_final_macro_f1: float, metric: str = "macro_f1", ratios=RATIOS) -> list[dict]:
    rows = []
    for method, curve in curves.items():
        ordered = sorted(curve, key=lambda row: int(row["round"]))
        for ratio in ratios:
            target = float(ratio) * float(oracle_final_macro_f1)
            hit = next((row for row in ordered if float(row[metric]) >= target), None)
            rows.append({
                "method": method,
                "metric": metric,
                "target_ratio": float(ratio),
                "target_value": target,
                "target_reached": hit is not None,
                "first_round_reaching_target": None if hit is None else int(hit["round"]),
                "time_reaching_target": None if hit is None else float(hit["cumulative_training_seconds"]),
            })
    return rows


def write_analysis(rows: list[dict], csv_path: str | Path, json_path: str | Path) -> None:
    fields = ["method", "metric", "target_ratio", "target_value", "target_reached", "first_round_reaching_target", "time_reaching_target"]
    with Path(csv_path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    Path(json_path).write_text(json.dumps(rows, indent=2, sort_keys=True), encoding="utf-8")
