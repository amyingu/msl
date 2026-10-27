"""Join independently measured/simulated D2D clocks to formal performance CSVs."""
from __future__ import annotations
import csv
import math
import os
from pathlib import Path
from msl.train.formal_results import validate_formal_csv

FIELDS = ("round", "accuracy", "macro_f1", "weighted_f1", "cumulative_time_s")

def write_timed_curve(performance_csv: Path, round_seconds: list[float], output: Path, *, rounds=200, eval_every=10) -> Path:
    """Attach a real/simulated per-round clock; no metric is fabricated here."""
    rows = validate_formal_csv(performance_csv, rounds, eval_every)
    if len(round_seconds) != rounds or any(not math.isfinite(x) or x < 0 for x in round_seconds):
        raise ValueError("clock must provide one finite non-negative duration per training round")
    cumulative = [0.0]
    for value in round_seconds: cumulative.append(cumulative[-1] + float(value))
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS); writer.writeheader()
        for row in rows:
            writer.writerow({**row, "cumulative_time_s": cumulative[int(row["round"]) ]})
        handle.flush(); os.fsync(handle.fileno())
    temporary.replace(output)
    return output
