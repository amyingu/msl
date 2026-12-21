"""Constrain both ten-round schedulers to complete batches of common IDs."""
from __future__ import annotations

from dataclasses import replace
from itertools import product
import json
import random
import time

from experiment.order import plan
from experiment.order.cycle import minimum_cover
from experiment.order.plan import BATCH, PERIOD, ROUNDS, require
from experiment.submission.common import read_csv
from experiment.submission.sensitivity import choose, costs
from experiment.submission.timing import flow, startup
from msl.split_learning.scheduling import FixedBudgetGroupRoundRobinScheduler, canonicalize_groups


ID_BYTES = 16  # 128-bit tokens in binary on the wire


def candidates(queues, client_ids_by_row, batch=BATCH):
    """Only the discovered group memberships and opaque ID lists are needed."""
    clients = [c for queue in queues for c in queue]
    require(len(set(clients)) == len(clients) and set(clients) == client_ids_by_row.keys(),
            "unexpected client ID catalog")
    ids = {c: set(client_ids_by_row[c]) for c in clients}
    require(all(len(ids[c]) == len(client_ids_by_row[c]) for c in clients), "duplicate local ID")
    counts = {}
    for key in product(*queues):
        n = len(set.intersection(*(ids[c] for c in key)))
        if n >= batch:
            counts[key] = n
    return counts


def feasible_cover(queues, scores):
    """Use the existing Hungarian/MILP solver and reject infeasible panels."""
    require(scores, "no tuple can supply a complete batch of common IDs")
    # Costs are nonnegative. One forbidden tuple exceeds the cost of ANY legal
    # complete cover. Check feasibility after solving, including Hall failures.
    forbidden = len(queues[0]) * max(scores.values()) + 1.0
    cover = minimum_cover(queues, {k: scores.get(k, forbidden) for k in product(*queues)})
    require(all(k in scores for k in cover), "no feasible full rotation of common-ID tuples")
    return cover


def repair_shuffle(queues, eligible, seed):
    """Keep the first group fixed and change as few other client slots as possible."""
    groups = {c: i for i, queue in enumerate(queues) for c in queue}
    sched = FixedBudgetGroupRoundRobinScheduler(groups, len(queues), seed)
    original = [sched.sample_round() for _ in queues[0]]
    position = {row[0]: i for i, row in enumerate(original)}
    rng = random.Random(seed)
    # Across the entire cover the tie breaker contributes strictly less than
    # one changed slot. It never incorporates speeds or radio conditions.
    scores = {k: sum(a != b for a, b in zip(k, original[position[k[0]]], strict=True))
              + rng.random() / len(original) for k in sorted(eligible)}
    return sorted(feasible_cover(queues, scores), key=lambda k: position[k[0]])


def coordination(world, i, ids):
    payload = dict.fromkeys(ids, ID_BYTES * BATCH)
    # Account for the request and the ID echo as separate synchronized phases.
    return sum(max(flow(world, i, payload, direction).values()) for direction in ("downlink", "uplink"))


def rotation(policy, groups, seed, client_ids_by_row, stages, batches, world):
    queues = [sorted(c for c in groups if groups[c] == g) for g in sorted(set(groups.values()))]
    require(len(queues) in (2, 3) and all(len(q) == PERIOD for q in queues), "invalid rotation")
    eligible = candidates(queues, client_ids_by_row)
    if policy == "shuffle":
        return repair_shuffle(queues, eligible, seed), eligible, {}
    require(policy == "cycle", policy)
    nominal = {1: dict.fromkeys(groups, 1.0)}
    forecast = replace(world, uplink_fading_power=nominal, downlink_fading_power=nominal)
    scores = {}
    for key in eligible:
        ids = list(key)
        offload = choose("msl", ids, stages, batches, forecast, 1)
        net, _ = costs(ids, offload, stages, batches, forecast, 1)
        scores[key] = net + coordination(forecast, 1, ids)
    return feasible_cover(queues, scores), eligible, scores


def decisions(policy, groups, seed, client_ids_by_row, stages, world):
    start = time.process_time_ns()
    batches = dict.fromkeys(groups, BATCH)
    order, eligible, scores = rotation(policy, groups, seed, client_ids_by_row, stages, batches, world)
    setup_ns = time.process_time_ns() - start
    for i in range(1, ROUNDS + 1):
        start = time.process_time_ns()
        key = order[(i - 1) % PERIOD]
        ids = list(key)
        setup = setup_ns if i == 1 else 0
        select_ns = time.process_time_ns() - start + setup
        start = time.process_time_ns()
        offload = choose("msl", ids, stages, batches, world, i)
        search_ns = time.process_time_ns() - start
        net, payload = costs(ids, offload, stages, batches, world, i)
        yield dict(round=i, selected=" ".join(ids), common_ids=eligible[key],
                   candidates=len(eligible) if i == 1 else 1, score_s=scores.get(key, ""),
                   pairs=len(offload), plan=json.dumps(offload), d2d_bytes=payload,
                   setup_s=setup / 1e9, select_s=select_ns / 1e9, search_s=search_ns / 1e9,
                   coordinate_s=coordination(world, i, ids), device_network_s=net)


def initialization(ds, fold, world, stages, groups, counts):
    """Recompute pretraining and fingerprint costs with actual new client sizes."""
    root, source, _ = plan.paths(ds, fold)
    profile = plan.load(root / f"calibration/{ds}.json")
    # Offline device calibration only. No semantic names enter rotation().
    clients = {r["client_id"]: profile["clients"][r["true_modality_name"]]
               for r in read_csv(source / ds / "formal_modality.csv")}
    members = {g: sorted(c for c in groups if groups[c] == g) for g in sorted(set(groups.values()))}
    return startup("msl", world, stages, clients, profile, members, counts)


def build_plan(ds, fold, seed, policy, groups: dict[str, int],
               client_ids_by_row: dict[str, list[str]]) -> list[dict]:
    """Replay the same physical world as the original runs; never log sample IDs."""
    info, stages, world, ref = plan.inputs(ds, fold, seed)
    groups = canonicalize_groups(groups)
    require(groups == info["groups"], "new ISODATA groups differ from the calibrated partition")
    require(groups.keys() == client_ids_by_row.keys(), "unexpected client ID catalog")
    counts = {c: len(client_ids_by_row[c]) for c in groups}
    info.update(initialization(ds, fold, world, stages, groups, counts))
    payload = {c: n * ID_BYTES for c, n in counts.items()}
    catalog_s = max(flow(world, 1, payload, "uplink").values())
    catalog_bytes = sum(payload.values())
    info["init_s"] += catalog_s
    info["init_up"] += catalog_bytes
    choices = decisions(policy, groups, seed, client_ids_by_row, stages, world)
    rows = plan.replay(info, stages, world, ref, "aligned", choices)
    # replay checks the original activation, gradient and sync byte counts.
    # Replace its 8-byte label requests with ID requests and include ID echoes.
    volume = BATCH * len(set(groups.values()))
    up, down = volume * ID_BYTES, volume * (ID_BYTES - 8)
    for row in rows:
        row["up_bytes"] += up
        row["down_bytes"] += down
        row["cumulative_bytes"] += row["round"] * (up + down)
        row["init_s"] = info["init_s"]
        row["init_bytes"] = info["init_up"] + info["init_down"]
        row["catalog_s"] = catalog_s if row["round"] == 1 else 0.0
        row["catalog_bytes"] = catalog_bytes if row["round"] == 1 else 0
    return rows
