"""Replay one participant per discovered group with equal ten-round quotas.

Run from the repository root. Each worker is pinned to a single CPU. Decision
times use process CPU time, excluding the simulator's final event accounting.
The joint policy retains its winning offload plan and does not search again.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
from itertools import product
import json
import math
import multiprocessing
import os
from pathlib import Path
import time

from experiment.submission.common import digest, export_json, read_csv, write_csv
from experiment.submission.sensitivity import choose, costs
from experiment.submission.timing import flow, startup
from msl.d2d.clock import optimizer_seconds
from msl.d2d.results import _client_stages
from msl.d2d.wireless import assign_physical_world
from msl.protocol import DATASETS, SEEDS
from msl.split_learning.common import _load_assignments
from msl.split_learning.scheduling import FixedBudgetGroupRoundRobinScheduler, canonicalize_groups

ROOT = Path("outputs/order-v2")
FOLDS = {"pamap2": 1, "dsads": 4, "cremad": 5}
POLICIES = ("shuffle", "fast", "dynamic", "joint")
BATCH, PERIOD, ROUNDS = 64, 10, 200


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def load(path):
    return json.loads(path.read_text())


def checksum(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def selection_digest(rows):
    return sha256("\n".join(r["selected"] for r in rows).encode()).hexdigest()


def paths(ds, fold):
    if ds in ("pamap2","uci_har","mhealth"):
        return (Path("outputs/submission-v1"), Path("outputs/pilot-m1-09z8l21q/preparation"),
                Path("outputs/baseline-check-v1/profiles"))
    base = Path("outputs/crema-v1" if ds == "cremad" else "outputs/har-v1") / ds / f"fold_{fold}"
    return base, base / "preparation", base / "profiles"


def inputs(ds, fold, seed, *, assignments_file=None):
    root, source, profiles = paths(ds, fold)
    if ds not in ("pamap2","uci_har","mhealth"):
        from experiment.har.protocol import activate
        activate(ds, fold)
    require(DATASETS[ds]["batch_size"] == BATCH, ds)
    assignments = assignments_file or source / ds / "discovery/assignments.csv"
    labels = source / ds / "formal_modality.csv"
    partition = source / ds / "partition.json"
    calibration = root / f"calibration/{ds}.json"
    reports = profiles / "simulation/client_compute_reports.json"
    physics = root / f"sensitivity/M1/{ds}/{seed}/default.json"
    reference = root / f"timing/{ds}/{seed}/msl.csv"
    files = [assignments, labels, partition, calibration, reports, physics, reference]
    groups = canonicalize_groups(_load_assignments(assignments, "isodata"))
    meta = load(physics)
    world = assign_physical_world(sorted(groups), seed, meta["physical"], dataset=ds)
    require(meta["world_hash"] == world.digest(), physics)
    data = load(reports)
    stages = {c: _client_stages(data["stage_catalog"][k]) for c, k in data["clients"][ds].items()}
    truth = {r["client_id"]: r["true_modality_name"] for r in read_csv(labels)}
    counts = {v["client_id"]: len(v["sample_indices"]) for v in load(partition)["clients"]}
    require(groups.keys() == stages.keys() == truth.keys() == counts.keys(), ds)
    require(set(Counter(groups.values()).values()) == {PERIOD}, assignments)
    members = {k: sorted(c for c in groups if groups[c] == k) for k in sorted(set(groups.values()))}
    require(len(members) == len(set(truth.values())) and
            all(len({truth[c] for c in ids}) == 1 for ids in members.values()), labels)
    # Ground truth is used only for assigning archived model costs and auditing coverage.
    profile = load(calibration)
    clients = {c: profile["clients"][truth[c]] for c in groups}
    init = startup("msl", world, stages, clients, profile, members, counts)
    sync = (profile["group_payloads"]["sync"] if "group_payloads" in profile
            else {c: clients[c]["sync_bytes"] for c in groups})
    ref = read_csv(reference)
    require(len(ref) == ROUNDS, reference)
    if assignments_file is None:
        require(math.isclose(init["init_s"], float(ref[0]["cumulative_s"]) - float(ref[0]["round_s"]),
                         abs_tol=1e-9), reference)
    info = dict(dataset=ds, fold=fold, seed=seed, world_hash=world.digest(),
                sources={str(p): digest(p) for p in files}, groups_sha256=checksum(groups),
                stages_sha256=checksum({c: list(map(asdict, ss)) for c, ss in stages.items()}),
                groups=groups, batch_size=BATCH, rounds=ROUNDS, period=PERIOD,
                server_s=profile["server"]["isodata"]["seconds"],
                aggregation_s=profile["aggregation"]["seconds"], sync_bytes=sync, **init)
    return info, stages, world, ref


def pick(policy, remaining, local, stages, batches, world, index):
    """Score current-round candidates only. Return the winner and D2D search CPU ns."""
    best = None
    search_ns = count = 0
    for candidate in product(*(ids[:3] for ids in remaining)):
        ids = list(candidate)
        plan = []
        if policy == "joint":
            start = time.process_time_ns()
            plan = choose("msl", ids, stages, batches, world, index)
            search_ns += time.process_time_ns() - start
        coord = max(flow(world, index, dict.fromkeys(ids, 8 * BATCH), "downlink").values())
        net, _ = costs(ids, plan, stages, batches, world, index)
        key = (coord + net, sum(local[c] for c in ids), candidate)
        if best is None or key < best[0]:
            best = key, ids, plan
        count += 1
    key, ids, plan = best
    for queue, cid in zip(remaining, ids, strict=True):
        queue.remove(cid)
    return ids, plan, search_ns, count, key[0]


def decisions(policy, groups, seed, stages, world):
    if policy == "cycle":
        from experiment.order.cycle import decisions as cycle_decisions
        yield from cycle_decisions(groups, stages, world, BATCH, ROUNDS)
        return
    require(policy in POLICIES, policy)
    batches = dict.fromkeys(groups, BATCH)
    start = time.process_time_ns()
    scheduler = FixedBudgetGroupRoundRobinScheduler(groups, len(set(groups.values())), seed)
    if policy == "fast":
        for ids in scheduler.by_group.values():
            ids.sort(key=lambda c: (-world.frequency_hz[c], c))
    if policy in ("dynamic", "joint"):
        local = {c: sum(s.forward_cycles + s.backward_cycles for s in ss) * BATCH / world.frequency_hz[c]
                 + optimizer_seconds(ss, BATCH, world.frequency_hz[c]) for c, ss in stages.items()}
        order = [sorted(ids, key=lambda c: (local[c], c)) for ids in scheduler.by_group.values()]
    setup_ns = time.process_time_ns() - start
    for i in range(1, ROUNDS + 1):
        start = time.process_time_ns()
        if policy in ("dynamic", "joint"):
            if (i - 1) % PERIOD == 0:
                remaining = [ids.copy() for ids in order]
            ids, plan, search_ns, count, score = pick(policy, remaining, local, stages, batches, world, i)
        else:
            ids, search_ns, count, score = scheduler.sample_round(), 0, 1, ""
        selection_ns = time.process_time_ns() - start - search_ns
        if policy != "joint":
            start = time.process_time_ns()
            plan = choose("msl", ids, stages, batches, world, i)
            search_ns = time.process_time_ns() - start
        net, d2d = costs(ids, plan, stages, batches, world, i)
        coord = max(flow(world, i, dict.fromkeys(ids, 8 * BATCH), "downlink").values())
        if policy == "joint":
            require(score == net + coord, i)
        setup = setup_ns if i == 1 else 0
        yield dict(round=i, selected=" ".join(ids), candidates=count, score_s=score,
                   pairs=len(plan), plan=json.dumps(plan), d2d_bytes=d2d,
                   setup_s=setup / 1e9, select_s=(selection_ns + setup) / 1e9, search_s=search_ns / 1e9,
                   coordinate_s=coord, device_network_s=net)


def verify_rounds(rows, groups):
    require(len(rows) == ROUNDS, "missing rounds")
    ordered = sorted(set(groups.values()))
    used = Counter()
    for i, row in enumerate(rows, 1):
        ids = row["selected"].split()
        require(int(row["round"]) == i and [groups[c] for c in ids] == ordered, row)
        used.update(ids)
        if i % PERIOD == 0:
            require(used == Counter(dict.fromkeys(groups, 1)), i)
            used.clear()


def synchronization(info, world, i):
    if i % PERIOD:
        return 0, 0
    sync = info["sync_bytes"]
    duration = info["aggregation_s"] + sum(max(flow(world, i, sync, d).values(), default=0)
                                            for d in ("uplink", "downlink"))
    return duration, sum(sync.values())


def replay(info, stages, world, ref, policy, choices):
    elapsed = info["init_s"]
    cumulative = info["init_up"] + info["init_down"]
    rows = []
    for i, (row, old) in enumerate(zip(choices, ref, strict=True), 1):
        ids = row["selected"].split()
        sync_s, sync_bytes = synchronization(info, world, i)
        server = info["server_s"]
        require(int(old["round"]) == i and math.isclose(sync_s, float(old["sync_s"]), abs_tol=1e-10)
                and math.isclose(server, float(old["server_s"]), abs_tol=1e-10), i)
        cost = row["coordinate_s"] + row["device_network_s"] + server + sync_s
        up = sync_bytes + BATCH * sum(stages[c][-1].activation_bytes for c in ids)
        down = sync_bytes + BATCH * sum(stages[c][-1].gradient_bytes + 8 for c in ids)
        if policy == "shuffle":
            require(row["selected"] == old["selected"] and int(old["pairs"]) == row["pairs"], i)
            for k in ("coordinate_s", "device_network_s", "d2d_bytes"):
                require(math.isclose(row[k], float(old[k]), abs_tol=1e-10), (i, k))
            require(math.isclose(cost + float(old["select_s"]) + float(old["search_s"]),
                                 float(old["round_s"]), abs_tol=1e-10), i)
        require(up == float(old["up_bytes"]) and down == float(old["down_bytes"]), i)
        seconds = cost + row["select_s"] + row["search_s"]
        elapsed += seconds
        cumulative += up + down + row["d2d_bytes"]
        rows.append(dict(**row, server_s=server, sync_s=sync_s, round_s=seconds, cumulative_s=elapsed,
                         up_bytes=up, down_bytes=down, cumulative_bytes=cumulative))
    verify_rounds(rows, info["groups"])
    return rows


def run(ds, seed, policy, root=ROOT, *, assignments_file=None):
    cache = {}
    for fold in range(FOLDS[ds]):
        info, stages, world, ref = inputs(ds, fold, seed, assignments_file=assignments_file)
        key = info["world_hash"], info["groups_sha256"], info["stages_sha256"]
        folder = root / ds / f"fold_{fold}" / f"seed_{seed}" / policy
        path, stamp = folder / "rounds.csv", folder / "plan.json"
        if stamp.exists():
            saved = load(stamp)
            require(saved["policy"] == policy and all(saved[k] == v for k, v in info.items()), stamp)
            require(digest(path) == saved["rounds_sha256"], path)
            rows = read_csv(path)
            verify_rounds(rows, info["groups"])
            require(selection_digest(rows) == saved["selection_sha256"], path)
            print("verified", path, flush=True)
            continue
        if key not in cache:
            cache[key] = fold, list(decisions(policy, info["groups"], seed, stages, world))
        measured_fold, choices = cache[key]
        rows = replay(info, stages, world, ref, policy, choices)
        write_csv(path, rows)
        export_json(stamp, dict(**info, policy=policy, decision_fold=measured_fold,
                                cpu=next(iter(os.sched_getaffinity(0))), clock="process_time_ns",
                                selection_sha256=selection_digest(rows), rounds_sha256=digest(path),
                                total_s=rows[-1]["cumulative_s"], total_bytes=rows[-1]["cumulative_bytes"]))
        print("completed", stamp, flush=True)


def pin(cpus):
    os.sched_setaffinity(0, {cpus.get()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    parser.add_argument("--dataset", nargs="+", choices=FOLDS, default=list(FOLDS))
    parser.add_argument("--policy", nargs="+", choices=(*POLICIES, "cycle"), default=list(POLICIES))
    args = parser.parse_args()
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    cores = sorted(os.sched_getaffinity(0))
    cpus = multiprocessing.Queue()
    for core in (cores[8:] + cores[:8])[:args.workers]:
        cpus.put(core)
    with ProcessPoolExecutor(max_workers=min(len(cores), args.workers),
                             initializer=pin, initargs=(cpus,)) as pool:
        for phase in (POLICIES[:2], (*POLICIES[2:], "cycle")):
            jobs = [pool.submit(run, ds, seed, policy, args.root)
                    for ds in dict.fromkeys(args.dataset) for policy in phase if policy in args.policy
                    for seed in SEEDS]
            for job in jobs:
                job.result()


if __name__ == "__main__":
    main()
