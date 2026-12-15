"""Warm-start IEMOCAP D2D replay on independent hardware and wireless worlds.

Cross three fixed outer schedules with 30 new physical seeds. Average the paired
percentage changes within each world before measuring variation across worlds.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
import time

import numpy as np

from experiment.iemocap_loso_checks import check_budget
from experiment.iemocap_system_train import BASE, CYCLE, ROOT, ROUNDS, SEEDS, SESSIONS
from experiment.submission.common import digest, write_csv
from experiment.submission.timing import flow
from msl.d2d.clock import DEFAULT_TRAFFIC_WEIGHT, StageCost, neural_trace, plan_scheduled_help
from msl.d2d.physics import load_config
from msl.d2d.wireless import assign_physical_world
from msl.datasets.pipeline import read_true_modality
from msl.split_learning.common import _load_assignments
from msl.split_learning.scheduling import canonicalize_groups

WORLDS = tuple(range(1001, 1031))
PROFILE = Path("outputs/iemocap-v1/d2d/profile.json")


def inputs(root):
    cpu = json.loads((root / "cpu.json").read_text())
    old = json.loads(PROFILE.with_name("replay.json").read_text())
    if (old["profile_sha256"] != digest(PROFILE) or old["traffic_weight"] != DEFAULT_TRAFFIC_WEIGHT
            or old["batch_size"] != cpu["batch"] or old["rounds"] != ROUNDS):
        raise ValueError("changed physical profile or traffic weight")
    catalog = json.loads(PROFILE.read_text())["modalities"]
    by_name = {m: [StageCost(**row) for row in block["stage_costs"]] for m, block in catalog.items()}
    for m, stages in by_name.items():
        if sum(s.parameter_bytes + s.buffer_bytes for s in stages) != cpu["encoder_bytes"][m]:
            raise ValueError(f"incompatible payload for {m}")
    schedules, mapping = {}, None
    for f in SESSIONS:
        relative = f"fold_{f}/outer"
        src = BASE / relative / "preparation/iemocap"
        truth = read_true_modality(src / "formal_modality.csv")
        groups = canonicalize_groups(_load_assignments(src / "discovery/assignments.csv", "robust"))
        if mapping is None:
            mapping = truth
        if (truth != mapping or len(groups) != 30
                or canonicalize_groups({cid: v[0] for cid, v in truth.items()}) != groups
                or digest(src / "partition.json") != cpu["folds"][str(f)]["partition_sha256"]):
            raise ValueError(f"physical client mapping differs at fold {f}")
        for s in SEEDS:
            path = root / relative / "training/M1/iemocap" / CYCLE / f"seed_{s}.json"
            audit = json.loads(path.read_text())
            check_budget(audit, CYCLE, s, groups)
            schedule = [(e["round"], e["selected"], e["server_updates"]) for e in audit["rounds"]]
            if (schedules.setdefault(s, schedule) != schedule
                    or audit["active_sync_bytes_per_direction"] != sum(cpu["encoder_bytes"].values())):
                raise ValueError("outer schedules or synchronization payloads differ")
    return cpu, schedules, {cid: by_name[m] for cid, (_, m) in mapping.items()}


def replay(world, seed, schedule, cpu, stages):
    """Two barriers for full-state unicast plus one label coordination barrier per round."""
    batch = cpu["batch"]
    binding = mean(cpu["folds"][str(f)]["binding_s"][CYCLE] for f in SESSIONS)
    up = down = local = offloaded = coord = server = search = 0.
    sync_bytes = cut_bytes = labels = traffic = pairs = 0
    for r, selected, updates in schedule:
        count = dict.fromkeys(selected, batch)
        sizes = {cid: int(sum(s.parameter_bytes + s.buffer_bytes for s in stages[cid]))
                 for cid in selected}
        up += max(flow(world, r, sizes, "uplink").values())
        down += max(flow(world, r, sizes, "downlink").values())
        sync_bytes += sum(sizes.values())
        labels += len(selected) * 8 * batch
        coord += max(flow(world, r, dict.fromkeys(selected, 8 * batch), "downlink").values())
        server += cpu["server_s"][str(updates)]
        cut_bytes += int(sum(batch * (stages[c][-1].activation_bytes + stages[c][-1].gradient_bytes)
                             for c in selected))
        base = neural_trace("ours_no_d2d", selected, stages, count, world, r, 0.)
        # Measure the planner alone, excluding the simulation of the final decision.
        start = time.process_time_ns()
        _, _, plans, _ = plan_scheduled_help(selected, stages, count, world, r,
                                             traffic_weight=DEFAULT_TRAFFIC_WEIGHT)
        search += (time.process_time_ns() - start) / 1e9
        trace = neural_trace(CYCLE, selected, stages, count, world, r, 0.)
        if ([(p.owner_id, p.helper_id, p.cut) for p in plans] !=
                [(p["owner_id"], p["helper_id"], p["cut"]) for p in trace["plans"]]
                or not 0 < trace["round_s"] <= base["round_s"] + 1.e-9):
            raise ValueError("inconsistent D2D choice or round time")
        local += base["round_s"]
        offloaded += trace["round_s"]
        traffic += int(trace["d2d_bytes"])
        pairs += len(plans)
    selection = ROUNDS * cpu["selection_s"]["msl"]
    common = up + down + coord + server + selection + ROUNDS * binding
    local_s, d2d_s = local + common, offloaded + common + search
    return dict(world=world.seed, seed=seed, rounds=ROUNDS, edges=len(world.d2d_edges),
                local_device_network_s=local, d2d_device_network_s=offloaded, sync_up_s=up, sync_down_s=down,
                coordinate_s=coord, server_s=server, selection_s=selection, binding_s=ROUNDS * binding,
                search_s=search, sync_up_bytes=sync_bytes, sync_down_bytes=sync_bytes,
                label_bytes=labels, cut_bytes=cut_bytes, d2d_bytes=traffic, pairs=pairs,
                local_s=local_s, d2d_s=d2d_s, reduction_pct=100 * (1 - d2d_s / local_s))


def summarize(rows):
    index = {(row["world"], row["seed"]): row["reduction_pct"] for row in rows}
    if len(rows) != len(index) or set(index) != {(w, s) for w in WORLDS for s in SEEDS}:
        raise ValueError("incomplete or duplicated hardware by schedule panel")
    gains = [mean(index[w, s] for s in SEEDS) for w in WORLDS]
    return dict(worlds=len(WORLDS), schedules=len(SEEDS), paired_runs=len(rows),
                positive_worlds=sum(x > 0 for x in gains),
                positive_fraction=mean(x > 0 for x in gains),
                positive_pairs=sum(x > 0 for x in index.values()),
                mean_pct=mean(gains), min_pct=min(gains), max_pct=max(gains),
                **{f"p{p:02d}_pct": float(np.percentile(gains, p)) for p in (5, 25, 50, 75, 95)})


def run(root):
    cpu, schedules, stages = inputs(root)
    config = load_config()
    rows = []
    for i in WORLDS:
        world = assign_physical_world(sorted(stages), i, config, dataset="iemocap")
        rows.extend(replay(world, seed, schedules[seed], cpu, stages) for seed in SEEDS)
    summary = summarize(rows)
    write_csv(root / "tables/worlds.csv", rows)
    write_csv(root / "tables/world_summary.csv", [summary])
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    run(parser.parse_args().root)
