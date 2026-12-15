"""IEMOCAP M1 encoder synchronization only, with shared schedules and radio worlds.

Both directions are barriered FDMA unicast phases with no overlap. Excludes
startup, aggregation compute, cut traffic, D2D, server training and evaluation.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from experiment.submission.common import digest, read_csv, write_csv
from experiment.submission.timing import flow
from msl.d2d.physics import load_config
from msl.d2d.wireless import assign_physical_world
from msl.protocol import ROUNDS, SEEDS
from msl.split_learning.common import _load_assignments
from msl.split_learning.scheduling import FixedBudgetGroupRoundRobinScheduler


def payloads(source, groups):
    floating, full, layouts = {}, {}, {}
    for cid, group in groups.items():
        path = source / "encoders" / f"{cid}.pt"
        state = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
        layout = {k: (v.shape, v.dtype) for k, v in state.items()}
        if layouts.setdefault(group, layout) != layout:
            raise ValueError("incompatible group encoders")
        full[cid] = sum(v.numel() * v.element_size() for v in state.values())
        floating[cid] = sum(v.numel() * v.element_size() for v in state.values() if v.is_floating_point())
    return floating, full


def replay(root):
    source = root / "preparation/iemocap"
    assignments = source / "discovery/assignments.csv"
    groups = _load_assignments(assignments, "robust")
    meta = json.loads((root / "d2d/replay.json").read_text())
    if (sorted(Counter(groups.values()).values()) != [10, 10, 10] or min(groups.values()) < 0
            or digest(assignments) != meta["assignments_sha256"]):
        raise ValueError("unexpected IEMOCAP M1 partition")
    schedules = read_csv(root / "d2d/rounds.csv")
    floating, full = payloads(source, groups)
    results = []
    for seed in SEEDS:
        world = assign_physical_world(sorted(groups), seed, load_config(), dataset="iemocap")
        if world.digest() != meta["world_sha256"][str(seed)]:
            raise ValueError("wireless world changed since the D2D replay")
        scheduler = FixedBudgetGroupRoundRobinScheduler(groups, 3, seed)
        path = root / "training/M1/iemocap/msl_robust" / f"seed_{seed}.json"
        events = json.loads(path.read_text())["rounds"]
        rows = [r for r in schedules if int(r["seed"]) == seed and r["policy"] == "msl_robust"]
        rounds = range(1, ROUNDS + 1)
        selected = [scheduler.sample_round() for _ in rounds]
        if ([r["round"] for r in events] != list(rounds) or [int(r["round"]) for r in rows] != list(rounds)
                or selected != [r["selected"] for r in events] or selected != [r["selected"].split() for r in rows]
                or any(set(c for ids in selected[i:i+10] for c in ids) != set(groups) for i in range(0, ROUNDS, 10))):
            raise ValueError(f"unpaired schedule for seed {seed}")
        for strategy, interval in (("group_average", 10), ("active_sync", 1)):
            byte_count = 0
            seconds = dict(uplink=0., downlink=0.)
            for i in range(interval, ROUNDS + 1, interval):
                sizes = floating if interval == 10 else {cid: full[cid] for cid in selected[i-1]}
                byte_count += sum(sizes.values())
                for direction in seconds:
                    seconds[direction] += max(flow(world, i, sizes, direction).values())
            results.append(dict(seed=seed, strategy=strategy, rounds=ROUNDS, barriers_per_direction=ROUNDS//interval,
                                bytes_per_direction=byte_count, total_bytes=2*byte_count,
                                uplink_s=seconds["uplink"], downlink_s=seconds["downlink"],
                                sync_network_s=sum(seconds.values())))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/iemocap-v1"))
    parser.add_argument("--output", type=Path, default=Path("outputs/iemocap-fusion-v1/sync_cost.csv"))
    args = parser.parse_args()
    write_csv(args.output, replay(args.root))
