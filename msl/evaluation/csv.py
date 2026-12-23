"""Strict, atomic CSV handling for the frozen formal result contract."""
from __future__ import annotations
import csv
import math
import os
from pathlib import Path

FIELDS = ("round", "accuracy", "macro_f1", "weighted_f1")

def expected_rounds(rounds: int = 200, eval_every: int = 10, *, include_final=False) -> list[int]:
    if rounds < 0 or eval_every < 1 or (not include_final and rounds % eval_every):
        raise ValueError("rounds must be a non-negative multiple of eval_every")
    indices = list(range(0, rounds + 1, eval_every))
    if include_final and indices[-1]!=rounds:
        indices.append(rounds)
    return indices

def validate_formal_csv(path: Path, rounds: int = 200, eval_every: int = 10, *, include_final=False) -> list[dict]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError(f"invalid formal CSV fields in {path}")
        rows = list(reader)
    if [int(row["round"]) for row in rows] != expected_rounds(rounds, eval_every, include_final=include_final):
        raise ValueError(f"invalid formal CSV rounds in {path}")
    for row in rows:
        for field in FIELDS[1:]:
            value = float(row[field])
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"invalid {field} in {path}")
    return rows

def existing_complete(path: Path, rounds: int = 200, eval_every: int = 10, *, include_final=False) -> bool:
    if not Path(path).is_file():
        return False
    validate_formal_csv(path, rounds, eval_every, include_final=include_final)
    return True

def write_formal_csv_atomic(path: Path, rows: list[dict], rounds: int = 200, eval_every: int = 10, *, include_final=False) -> Path:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"unfinished temporary result exists: {temporary}")
    try:
        with temporary.open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS); writer.writeheader(); writer.writerows(rows)
            handle.flush(); os.fsync(handle.fileno())
        validate_formal_csv(temporary, rounds, eval_every, include_final=include_final)
        temporary.replace(path)
    finally:
        if temporary.exists(): temporary.unlink()
    return path
