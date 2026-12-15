"""Replay direct handoffs, valid-frame packing, and budgeted D2D on locked MSL schedules."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from itertools import product
import json
import math
from pathlib import Path
import time

from experiment.iemocap_adaptive_lengths import ROOT, STEPS, BATCH
from experiment.iemocap_system_timing import (ROOT as SYSTEM, SEEDS, SESSIONS, INNER_SEEDS, CHECKPOINTS,
                                              ROUNDS, LOCAL, CYCLE, cost_inputs, msl_round, panel)
from experiment.iemocap_system_worlds import WORLDS
from experiment.submission.common import digest, export_json, read_csv, write_csv
from msl.d2d.adaptive import (TrafficBudget, checkpoint_upload, control_cost, handoff, packed_stages,
                              propose, REPORT_BYTES, DECISION_BYTES)
from msl.d2d.clock import DEFAULT_TRAFFIC_WEIGHT
from msl.d2d.physics import load_config
from msl.d2d.wireless import assign_physical_world

DIRECT, PACKED, OPEN, FIFO, ADAPTIVE = "direct_only", "packed_only", "unlimited", "fifo", "adaptive"
VARIANTS = DIRECT, PACKED, OPEN, FIFO, ADAPTIVE
PERIOD = 10  # one complete pass over the ten clients in each discovered group
CONTROL = 3 * (REPORT_BYTES + DECISION_BYTES)
PANEL = [(f, split, s) for f in SESSIONS for split in ("outer", "inner")
         for s in (SEEDS if split == "outer" else INNER_SEEDS)]


def inputs(root):
    cpu, _, costs, hashes = cost_inputs(SYSTEM)
    names, orders = None, {}
    for fold, split in product(SESSIONS, ("outer", "inner")):
        # panel checks every seed's logs, partition hash, state sizes and group membership.
        current, _, _, schedules, _ = panel(SYSTEM, fold, split, cpu)
        if names is None:
            names = current
        if current != names:
            raise ValueError("inconsistent group assignment")
        for s in SEEDS if split == "outer" else INNER_SEEDS:
            order = schedules[s, CYCLE]
            if (orders.setdefault(s, order) != order or order[PERIOD:] != order[:-PERIOD]
                    or any(tuple(names[c] for c in ids) != tuple(STEPS) for ids in order)):
                raise ValueError("unexpected group rotation")
    lengths = {}
    for row in read_csv(root / "tables/lengths.csv"):
        key = int(row["fold"]), row["split"], int(row["seed"]), int(row["round"])
        if key in lengths:
            raise ValueError("duplicate length observation")
        lengths[key] = {m: int(row[m]) for m in STEPS}
    if set(lengths) != {(*key, i) for key in PANEL for i in range(1, ROUNDS + 1)}:
        raise ValueError("incomplete length panel")
    profile = json.loads((root / "packing.json").read_text())
    codecs = {c: {s.name: sum(profile[f"{m}.{s.name}"][k] for k in ("pack_cycles", "unpack_cycles"))
                  for s in costs[m] if s.name in ("conv", "gru")} for c, m in names.items()}
    return cpu, costs, hashes, names, orders, lengths, codecs


@dataclass(frozen=True)
class Transition:
    local_s: float
    sync_delta_s: float
    routing_s: float
    control_s: float
    credit: int
    handoff: int
    hops: int


def transitions(order, groups, world, stages, cpu):
    sizes = {c: cpu["encoder_bytes"][m] for c, m in groups.items()}
    result, previous = [], None
    relay_sum = original_sum = reference = spent = 0
    for r, ids in enumerate(order, 1):
        baseline = msl_round(LOCAL, ids, world, r, stages, cpu)
        via_server = handoff(previous, ids, groups, sizes, world, r, direct=False)
        begin = time.process_time_ns()
        route = handoff(previous, ids, groups, sizes, world, r)
        routing_s = (time.process_time_ns() - begin) * 1.e-9
        # A checkpoint always has all three encoder states uploaded. Ordinary
        # transitions account for the last upload and next download together.
        flush = checkpoint_upload(world, ids, sizes, r) if r in CHECKPOINTS else 0.
        previous = None if r in CHECKPOINTS else ids
        relay_sum += via_server.seconds + flush
        original_sum += baseline["sync_s"]
        reference += baseline["model_bytes"]
        spent += route.server_bytes + route.peer_bytes + route.saved_bytes
        if previous is None:
            spent += sum(sizes[c] for c in ids)
            if spent != reference or not math.isclose(relay_sum, original_sum, abs_tol=1.e-8):
                raise ValueError("relay or checkpoint accounting changed the baseline")
        result.append(Transition(baseline["work_s"], route.seconds + flush - baseline["sync_s"],
                                 routing_s, control_cost(world, ids, r), route.saved_bytes,
                                 route.peer_bytes, len(route.direct)))
    return result


def evaluate(order, key, lengths, groups, stages, codecs, world, routes, detailed):
    budgets = {FIFO: TrafficBudget(1), ADAPTIVE: TrafficBudget(PERIOD)}
    totals = {v: Counter() for v in VARIANTS}
    points, rounds = [], []
    n = dict.fromkeys(groups, BATCH)
    for r, (ids, route) in enumerate(zip(order, routes, strict=True), 1):
        frames = lengths[(*key, r)]
        begin = time.process_time_ns()
        wires = {cid: packed_stages(stages[cid], BATCH, frames[groups[cid]], STEPS[groups[cid]])
                 for cid in ids}
        local, job = propose(ids, wires, n, world, r, codecs)
        search_s = (time.process_time_ns() - begin) * 1.e-9
        if abs(local - route.local_s) > 1.e-9:
            raise ValueError("packed wire format changed local execution")
        for variant, total in totals.items():
            direct = variant != PACKED
            poll = variant != DIRECT
            accepted = poll and job is not None
            decision_s = 0.
            if variant in budgets:
                begin = time.process_time_ns()
                poll, accepted = budgets[variant].admit(route.credit, job)
                decision_s = (time.process_time_ns() - begin) * 1.e-9
            saved = route.credit if direct else 0
            extra = job.wire_bytes if accepted else 0
            overhead = CONTROL if poll else 0
            # Replay the search once and charge its measured CPU cost only
            # when the controller can afford to poll. Codec cost is in saving_s.
            timing = (route.sync_delta_s + route.routing_s if direct else 0.)
            timing += decision_s + (route.control_s + search_s if poll else 0.)
            timing -= job.saving_s if accepted else 0.
            total.update(delta_s=timing, delta_bytes=extra + overhead - saved,
                         saved_bytes=saved, handoff_bytes=route.handoff if direct else 0,
                         control_bytes=overhead, offload_bytes=extra,
                         handoffs=route.hops if direct else 0, assists=int(accepted),
                         codec_s=job.codec_s if accepted else 0.)
            if variant in budgets and total["delta_bytes"] != -budgets[variant].balance:
                raise ValueError("budget mismatch")
            if r in CHECKPOINTS and (detailed or r == ROUNDS):
                points.append(dict(policy=variant, round=r, **total))
            if detailed and variant == ADAPTIVE:
                rounds.append(dict(round=r, saved_bytes=saved, handoff_bytes=route.handoff,
                                   control_bytes=overhead, proposed_bytes=job.wire_bytes if poll and job else 0,
                                   gain_s=job.saving_s if poll and job else 0, offload_bytes=extra,
                                   balance=budgets[variant].balance, accepted=int(accepted),
                                   modality=groups[job.owner] if accepted else "",
                                   cut=job.cut if accepted else ""))
    return points, rounds


def simulate(seed, speed, data):
    cpu, costs, hashes, groups, orders, lengths, codecs = data
    world = assign_physical_world(sorted(groups), seed, load_config(), dataset="iemocap")
    if seed in SEEDS and world.digest() != hashes[str(seed)]:
        raise ValueError("primary world changed")
    stages = {c: [replace(st, forward_cycles=st.forward_cycles / speed, backward_cycles=st.backward_cycles / speed,
                          optimizer_cycles=st.optimizer_cycles / speed) for st in costs[m]] for c, m in groups.items()}
    codec = {c: {k: x / speed for k, x in conf.items()} for c, conf in codecs.items()}
    routes = {}
    detailed = seed in SEEDS and speed == 1
    points, logs = [], []
    for f, split, s in PANEL:
        if seed in SEEDS and split == "outer" and seed != s:
            continue
        if speed != 1 and split != "outer":
            continue
        if s not in routes:
            routes[s] = transitions(orders[s], groups, world, stages, cpu)
        values, rows = evaluate(orders[s], (f, split, s), lengths, groups, stages, codec, world,
                                routes[s], detailed)
        info = dict(world=seed, speed=speed, fold=f, split=split, seed=s)
        points.extend(dict(**info, **row) for row in values)
        logs.extend(dict(**info, **row) for row in rows)
    return points, logs


def worker(task):
    seed, speed, root, tag = task
    folder = root / "cache" / tag
    output = folder / f"world_{seed}_x{speed}.csv"
    detailed = seed in SEEDS and speed == 1
    log = folder / f"decisions_{seed}.csv"
    if not output.exists() or (detailed and not log.exists()):
        points, logs = simulate(seed, speed, _inputs)
        if logs:
            write_csv(log, logs)
        write_csv(output, points)
    return output, log if detailed else None


def initialize(root):
    global _inputs
    _inputs = inputs(root)


def run(root, workers):
    import hashlib
    if workers < 1:
        raise ValueError("positive workers required")
    files = [Path("experiment/iemocap_adaptive.py"), Path("msl/d2d/adaptive.py"), Path("msl/d2d/clock.py"),
             Path("experiment/iemocap_adaptive_lengths.py"), Path("msl/d2d/packing.py"),
             Path("msl/d2d/wireless.py"), Path("msl/config.py"), Path("experiment/iemocap_system_timing.py"),
             root / "tables/lengths.csv", root / "packing.json", SYSTEM / "cpu.json", SYSTEM / "timing_audit.json"]
    protocol = dict(hashes={str(p): digest(p) for p in files}, period=PERIOD, weight=DEFAULT_TRAFFIC_WEIGHT,
                    policies=VARIANTS, seeds=list(SEEDS), worlds=list(WORLDS), evaluation=list(CHECKPOINTS))
    tag = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()[:20]
    tasks = [(s, k, root, tag) for s, k in [*product(SEEDS, (1, 10, 100, 1000)), *product(WORLDS, (1,))]]
    records, decisions = [], []
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize, initargs=(root,)) as pool:
        for path, log in pool.map(worker, tasks):
            records.extend(read_csv(path))
            if log:
                decisions.extend(read_csv(log))
            print(path.name, flush=True)
    write_csv(root / "tables/replay.csv", records)
    write_csv(root / "tables/decisions.csv", decisions)
    export_json(root / "protocol.json", protocol)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.root, args.workers)
