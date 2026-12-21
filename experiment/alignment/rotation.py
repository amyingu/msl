"""Change partners across ten-round cycles, keeping one client per cluster per round.

This experiment requires two feasible, disjoint ID pools per client. The
paired-block partition gives exactly 32 full covers, so enumeration is exact.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import time

from experiment.alignment.plan import coordination, rotation
from experiment.order import plan
from experiment.order.plan import BATCH, PERIOD, ROUNDS, require
from experiment.submission.sensitivity import choose, costs

ROOT = Path("outputs/rotation-v1")
POLICIES = ("rotate_shuffle", "rotate_cycle", "adaptive")


def fixed_policy(policy):
    require(policy in POLICIES, policy)
    return "shuffle" if policy == "rotate_shuffle" else "cycle"


def covers(first, eligible):
    """Enumerate feasible covers in the first cluster's slot order."""
    clients = [c for edge in first for c in edge]
    require(len(clients) == len(set(clients)), "overlapping first rotation")
    require(Counter(c for edge in eligible for c in edge) == Counter(dict.fromkeys(clients, 2)),
            "expected two eligible ownership tuples per client")
    options = [[edge for edge in eligible if edge[0] == anchor[0]] for anchor in first]

    def extend(prefix, taken):
        if len(prefix) == len(first):
            yield prefix
            return
        for edge in options[len(prefix)]:
            if taken.isdisjoint(edge):
                yield from extend((*prefix, edge), taken.union(edge))

    return tuple(extend((), set()))


def adaptive_cover(options, sizes, scores, visits, previous_two):
    """Optimize total predicted new rows / total nominal network and device time."""
    # If a tuple was idle in both previous cycles, it must participate now.
    overdue = set(sizes).difference(*previous_two)
    gain = {k: BATCH * (1 - BATCH / n) ** visits[k] for k, n in sizes.items()}

    def priority(cover):
        seconds = sum(scores[k] for k in cover)
        return -sum(gain[k] for k in cover) / seconds, seconds, cover

    return min((cover for cover in options if overdue.issubset(cover)), key=priority)


def decisions(policy, groups, seed, client_ids_by_row, stages, world):
    """Charge planning on the first round of each cycle, and D2D search every round."""
    start = time.process_time_ns()
    batches = dict.fromkeys(groups, BATCH)
    first, eligible, scores = rotation(fixed_policy(policy), groups, seed, client_ids_by_row,
                                       stages, batches, world)
    options = covers(first, eligible)
    first = tuple(first)
    require(first in options, "invalid initial cover")
    second = next(c for c in options if set(first).isdisjoint(c))
    visits, recent = Counter(), []
    for period in range(ROUNDS // PERIOD):
        if period:
            start = time.process_time_ns()
        if policy == "adaptive" and period >= 2:
            cover = adaptive_cover(options, eligible, scores, visits, recent)
        else:
            cover = second if period % 2 else first
        recent = [*recent[-1:], set(cover)]
        order = sorted(cover, key=lambda k: (scores[k], k)) if scores else cover
        visits.update(order)
        planning_ns = time.process_time_ns() - start
        for offset, key in enumerate(order):
            start = time.process_time_ns()
            i = period * PERIOD + offset + 1
            ids = list(key)
            setup = planning_ns if offset == 0 else 0
            select_ns = time.process_time_ns() - start + setup
            start = time.process_time_ns()
            offload = choose("msl", ids, stages, batches, world, i)
            search_ns = time.process_time_ns() - start
            net, payload = costs(ids, offload, stages, batches, world, i)
            yield dict(round=i, selected=" ".join(ids), common_ids=eligible[key], visit=visits[key],
                       candidates=len(eligible) if i == 1 else 1, score_s=scores.get(key, ""),
                       pairs=len(offload), plan=json.dumps(offload), d2d_bytes=payload,
                       setup_s=setup/1e9, select_s=select_ns/1e9, search_s=search_ns/1e9,
                       coordinate_s=coordination(world, i, ids), device_network_s=net)


def validate_schedule(rows, groups, catalog, policy):
    """Audit history, distinct-ID ownership and per-cycle participation."""
    require(policy in POLICIES, policy)
    plan.verify_rounds(rows, groups)
    selected = tuple(tuple(r["selected"].split()) for r in rows)
    by_client = {c: set(tokens) for c, tokens in catalog.items()}
    counts, used, visits = {}, set(), Counter()
    for edge, row in zip(selected, rows, strict=True):
        if edge not in counts:
            ids = set.intersection(*(by_client[c] for c in edge))
            require(used.isdisjoint(ids), "overlapping ownership pools")
            counts[edge] = len(ids)
            used.update(ids)
        require(counts[edge] == int(row["common_ids"]) >= BATCH, "unavailable IDs")
        visits[edge] += 1
        require(visits[edge] == int(row["visit"]), "wrong visit index")
    cycles = [set(selected[i:i+PERIOD]) for i in range(0, ROUNDS, PERIOD)]
    require(len(counts) == 2*PERIOD and len(cycles[0] | cycles[1]) == len(counts),
            "first two cycles must cover every tuple")
    require(used == set.union(*by_client.values()), "unreachable training rows")
    if policy == "adaptive":
        require(all(len(set.union(*cycles[i:i+3])) == len(counts) for i in range(len(cycles)-2)),
                "starved ownership tuple")
    else:
        require(selected == selected[:2*PERIOD] * (ROUNDS // (2*PERIOD)), "incorrect alternation")
    return selected


def build_plan(ds, fold, seed, policy, groups, catalog, fixed):
    """Use the paired control's startup, synchronization and ID wire sizes."""
    info, stages, world, reference = plan.inputs(ds, fold, seed)
    require(info["groups"] == groups, "incompatible calibration")
    info["init_s"] = float(fixed[0]["init_s"])
    choices = decisions(policy, groups, seed, catalog, stages, world)
    rows = plan.replay(info, stages, world, reference, "aligned", choices)
    # Each round still uses the same batch and one member of every group.
    # Only the D2D payload depends on which owners and helpers are active.
    total = int(fixed[0]["init_bytes"])
    for row, old in zip(rows, fixed, strict=True):
        for field in ("init_bytes", "catalog_bytes", "up_bytes", "down_bytes"):
            row[field] = int(float(old[field]))
        row["catalog_s"] = float(old["catalog_s"])
        row["init_s"] = info["init_s"]
        total += row["up_bytes"] + row["down_bytes"] + row["d2d_bytes"]
        row["cumulative_bytes"] = total
    require([r["selected"] for r in rows[:PERIOD]] == [r["selected"] for r in fixed[:PERIOD]],
            "first cycle must reproduce the control")
    return rows
