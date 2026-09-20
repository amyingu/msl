"""Fixed per-client frequency and link rates, assigned once before scheduling."""

from __future__ import annotations


def _span(index: int, n: int, low: float, high: float) -> float:
    if n <= 1:
        return float(low)
    return float(low) + (float(high) - float(low)) * index / (n - 1)


def assign_frozen_world(
    client_ids: list[str],
    f_low_hz: float,
    f_high_hz: float,
    cs_low_bps: float,
    cs_high_bps: float,
    d2d_low_bps: float,
    d2d_high_bps: float,
) -> tuple[dict[str, float], dict[str, float], dict[tuple[str, str], float]]:
    ids = sorted(client_ids)
    n = len(ids)
    freq = {cid: _span(i, n, f_low_hz, f_high_hz) for i, cid in enumerate(ids)}
    r_cs = {cid: _span(i, n, cs_low_bps, cs_high_bps) for i, cid in enumerate(ids)}
    r_d2d: dict[tuple[str, str], float] = {}
    for i, src in enumerate(ids):
        for j, dst in enumerate(ids):
            if i == j:
                continue
            step = n if n > 1 else 1
            t = ((i + j) % max(n - 1, 1) + 1) / step
            rate = float(d2d_low_bps) + (float(d2d_high_bps) - float(d2d_low_bps)) * t
            r_d2d[(src, dst)] = rate
    return freq, r_cs, r_d2d
