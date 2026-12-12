"""Discrete MOCS under a fixed per-round client budget.

Guo et al., TMC 2026, allocate bandwidth by model volume and update magnitude,
explore low-cost clients first, then pick high-scoring explored clients across
class-expertise clusters. The formal pipeline caps every method at the same
client count, so that count replaces the paper's continuous bandwidth.
"""

from __future__ import annotations

import math

ETA = 0.1
THETA = 1.0
CLUSTERS = 3


def largest_remainder(keys: list[str], weights: dict[str, float], total: int) -> dict[str, int]:
    if int(total) < 0:
        raise ValueError("budget must be non-negative")
    if not keys:
        return {}
    raw = [max(0.0, float(weights.get(key, 0.0))) for key in keys]
    if sum(raw) <= 0.0:
        raw = [1.0 for _ in keys]
    scaled = [value * int(total) / sum(raw) for value in raw]
    floors = [int(math.floor(value)) for value in scaled]
    leftover = int(total) - sum(floors)
    order = sorted(range(len(keys)), key=lambda index: scaled[index] - floors[index], reverse=True)
    for index in order:
        if leftover <= 0:
            break
        floors[index] += 1
        leftover -= 1
    return {key: count for key, count in zip(keys, floors)}


def exploration_slots(client_count: int, unexplored: int, slots: int) -> int:
    if slots <= 0 or unexplored <= 0 or client_count <= 0:
        return 0
    fraction = unexplored / float(client_count)
    # At least slots - known clients must be drawn from the unexplored pool.
    return min(unexplored, slots, max(1, slots - (client_count - unexplored), int(round(slots * fraction))))


def allocate(groups: dict[str, list[str]], weights: dict[str, float], budget: int) -> dict[str, int]:
    """Cap each quota at its population and reassign all overflow."""
    if not 0 < budget <= sum(map(len, groups.values())):
        raise ValueError("budget outside the available client population")
    quota = dict.fromkeys(groups, 0)
    remaining = budget
    while remaining:
        available = [name for name in groups if quota[name] < len(groups[name])]
        for name, count in largest_remainder(available, weights, remaining).items():
            take = min(count, len(groups[name]) - quota[name])
            quota[name] += take
            remaining -= take
    return quota


def cluster_pick(scored: list[tuple[str, float, list[float]]], slots: int) -> list[str]:
    """Round-robin the highest score inside each expertise cluster."""
    if slots <= 0 or not scored:
        return []
    import numpy as np

    points = np.asarray([row[2] for row in scored], dtype=np.float64)
    count = min(CLUSTERS, len(scored))
    if count <= 1:
        labels = np.zeros(len(scored), dtype=int)
    else:
        centers = points[:count].copy()
        labels = np.zeros(len(scored), dtype=int)
        for _ in range(8):
            distance = ((points[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
            labels = distance.argmin(1)
            for index in range(count):
                chosen = labels == index
                if bool(chosen.any()):
                    centers[index] = points[chosen].mean(0)
    buckets: dict[int, list[tuple[str, float]]] = {}
    for row, label in zip(scored, labels.tolist()):
        buckets.setdefault(int(label), []).append((row[0], row[1]))
    for label in buckets:
        buckets[label].sort(key=lambda item: (-item[1], item[0]))
    picked = []
    while len(picked) < slots and any(buckets.values()):
        # M1 often has one slot. Never favor the arbitrary first cluster ID.
        active = [label for label in buckets if buckets[label]]
        for label in sorted(active, key=lambda k: (-buckets[k][0][1], buckets[k][0][0])):
            if len(picked) >= slots:
                break
            picked.append(buckets[label].pop(0)[0])
    return picked


def experience_mix(previous: float, observed: float, last_round: int, round_index: int) -> float:
    weight = math.exp(ETA * (int(last_round) - int(round_index)))
    return (1.0 - weight) * float(observed) + weight * float(previous)


def staleness_score(update_degree: float, last_round: int, round_index: int) -> float:
    stamp = max(1, int(last_round))
    return float(update_degree) + THETA * math.log(max(int(round_index), 1)) / stamp


class MOCS:
    """Use known modality membership, CPU speed and past local updates."""

    def __init__(self, groups, volumes, frequencies, budget):
        self.groups, self.volumes = groups, volumes
        self.frequencies, self.budget = frequencies, budget
        self.last, self.degree, self.expertise = {}, {}, {}

    def observe(self, cid, index, degree, expertise):
        if cid in self.last:
            degree = experience_mix(self.degree[cid], degree, self.last[cid], index)
        self.degree[cid] = degree
        self.expertise[cid] = expertise
        self.last[cid] = index

    def select(self, index):
        weights = {}
        for name, ids in self.groups.items():
            seen = [self.degree[cid] for cid in ids if cid in self.last]
            weights[name] = self.volumes[name] * (sum(seen) / len(seen) if seen else 1.0)
        chosen = []
        for name, slots in allocate(self.groups, weights, self.budget).items():
            ids = self.groups[name]
            unknown = [cid for cid in ids if cid not in self.last]
            count = exploration_slots(len(ids), len(unknown), slots)
            chosen.extend(sorted(unknown, key=lambda cid: (-self.frequencies[cid], cid))[:count])
            scored = [(cid, staleness_score(self.degree[cid], self.last[cid], index), self.expertise[cid])
                      for cid in ids if cid in self.last]
            chosen.extend(cluster_pick(scored, slots - count))
        if len(set(chosen)) != self.budget or len(chosen) != self.budget:
            raise RuntimeError("MOCS did not fill the requested distinct client budget")
        return chosen
