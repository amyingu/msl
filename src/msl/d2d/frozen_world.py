"""Fixed per-client frequency and link rates, assigned once before scheduling."""

from __future__ import annotations

import hashlib
import random


def _span(index: int, n: int, low: float, high: float) -> float:
    if n <= 1:
        return float(low)
    return float(low) + (float(high) - float(low)) * index / (n - 1)


def _stable_seed(*parts: object) -> int:
    text = "\n".join(str(part) for part in parts)
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


def _shuffled_span(ids: list[str], low: float, high: float, *seed_parts: object) -> dict[str, float]:
    ordered = sorted(ids)
    values = [_span(index, len(ordered), low, high) for index in range(len(ordered))]
    random.Random(_stable_seed(*seed_parts)).shuffle(values)
    return dict(zip(ordered, values))


def assign_stratified_world(
    client_ids: list[str],
    groups: dict[str, int],
    seed: int,
    f_low_hz: float,
    f_high_hz: float,
    cs_low_bps: float,
    cs_high_bps: float,
    d2d_low_bps: float,
    d2d_high_bps: float,
    dataset: str = "",
) -> tuple[dict[str, float], dict[str, float], dict[tuple[str, str], float]]:
    """Create one reproducible heterogeneous snapshot shared by all policies.

    Frequency and client-server rate cover their ranges independently inside
    every discovered cluster. D2D rates cover the cited range across every
    unordered client pair because scheduled helpers may cross clusters.
    """
    ids = sorted(str(client_id) for client_id in client_ids)
    if set(ids) != set(groups):
        raise ValueError("groups must cover exactly client_ids")
    freq: dict[str, float] = {}
    r_cs: dict[str, float] = {}
    group_ids = sorted({int(groups[client_id]) for client_id in ids})
    for group_id in group_ids:
        members = [client_id for client_id in ids if int(groups[client_id]) == group_id]
        freq.update(_shuffled_span(members, f_low_hz, f_high_hz, dataset, seed, group_id, "frequency"))
        r_cs.update(_shuffled_span(members, cs_low_bps, cs_high_bps, dataset, seed, group_id, "client_server"))

    pairs = [(left, right) for index, left in enumerate(ids) for right in ids[index + 1 :]]
    rates = [_span(index, len(pairs), d2d_low_bps, d2d_high_bps) for index in range(len(pairs))]
    random.Random(_stable_seed(dataset, seed, "d2d_rate")).shuffle(rates)
    r_d2d: dict[tuple[str, str], float] = {}
    for (left, right), rate in zip(pairs, rates):
        r_d2d[(left, right)] = float(rate)
        r_d2d[(right, left)] = float(rate)
    return freq, r_cs, r_d2d
