"""Capability-proportional n_k and interleaved common-label positions (D2D-2 §7.3)."""

from __future__ import annotations

import math

from msl.protocol import NUM_CLASSES


def interleaved_targets(common_labels: list[int], batch_size: int) -> list[int]:
    labels = [int(v) for v in common_labels]
    if not labels:
        raise ValueError("common_labels must be non-empty")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    out: list[int] = []
    while len(out) < batch_size:
        for label in labels:
            if len(out) >= batch_size:
                break
            out.append(label)
    return out


def assign_n_k(capabilities: dict[str, float], selected: list[str], batch_size: int, n_min: int) -> dict[str, int]:
    if n_min < 1:
        raise ValueError("n_min must be at least 1")
    q_max = max(float(capabilities[cid]) for cid in selected)
    out = {}
    for cid in selected:
        raw = math.floor(batch_size * float(capabilities[cid]) / q_max + 0.5)
        out[cid] = max(int(n_min), min(int(batch_size), int(raw)))
    if max(out.values()) != batch_size:
        strongest = max(selected, key=lambda cid: float(capabilities[cid]))
        out[strongest] = int(batch_size)
    return out


def n_min_for_dataset(dataset: str) -> int:
    return int(NUM_CLASSES[dataset])


def token_coverage(mask_rows: int, n_of: dict[str, int]) -> float:
    total = int(mask_rows) * len(n_of)
    if total == 0:
        return 0.0
    return sum(int(v) for v in n_of.values()) / float(total)


def full_modal_row_rate(batch_size: int, n_of: dict[str, int]) -> float:
    if batch_size < 1 or not n_of:
        return 0.0
    covered = sum(1 for row in range(batch_size) if all(int(n) > row for n in n_of.values()))
    return covered / float(batch_size)
