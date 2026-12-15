"""IEMOCAP training clock, including startup, model transfers and matched calibration."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import json
import math
from pathlib import Path
import time

from experiment.iemocap_d2d import DEFAULT_ROOT, BATCH, SPEC
from experiment.iemocap_loso import split_sessions
from experiment.iemocap_loso_checks import check_budget
from experiment.iemocap_system_train import (ROOT, BASE, CYCLE, FED, CHECKPOINTS, INNER_SEEDS,
                                               ROUNDS, SEEDS, SESSIONS)
from experiment.submission.common import digest, read_csv, write_csv, export_json
from experiment.submission.timing import flow
from msl.d2d.clock import StageCost, DEFAULT_TRAFFIC_WEIGHT, neural_trace, plan_scheduled_help
from msl.d2d.physics import load_config
from msl.d2d.wireless import assign_physical_world
from msl.datasets.pipeline import read_true_modality
from msl.discovery.encoder_pretraining import PRETRAIN_CONFIGS
from msl.split_learning.common import _load_assignments
from msl.split_learning.scheduling import canonicalize_groups

LOCAL, D2D = "msl_local", "msl_d2d"
POLICIES = (LOCAL, D2D, FED)
SPEEDS = (1, 10, 100, 1000)


def load(path):
    return json.loads(path.read_text())


def cost_inputs(root):
    profile = DEFAULT_ROOT / "d2d/profile.json"
    meta = load(DEFAULT_ROOT / "d2d/replay.json")
    cpu, extra = load(root / "cpu.json"), load(root / "overhead.json")
    if (digest(profile) != meta["profile_sha256"] or meta["traffic_weight"] != DEFAULT_TRAFFIC_WEIGHT
            or cpu["batch"] != BATCH or cpu["head_bytes"] != 2064):
        raise ValueError("incompatible profile")
    costs = {}
    for name, data in load(profile)["modalities"].items():
        stages = [StageCost(**s) for s in data["stage_costs"]]
        if (sum(s.parameter_bytes + s.buffer_bytes for s in stages) != cpu["encoder_bytes"][name]
                or stages[-1].activation_bytes != 512 or stages[-1].gradient_bytes != 512):
            raise ValueError("encoder layout changed")
        costs[name] = stages
    return cpu, extra, costs, meta["world_sha256"]


def panel(root, fold, split, cpu):
    folder = Path(f"fold_{fold}") / split
    source = BASE / folder / "preparation/iemocap"
    file = source / "partition.json"
    p = load(file)
    sub = cpu["folds" if split == "outer" else "inner_folds"][str(fold)]
    train, _ = split_sessions(fold, split)
    if digest(file) != sub["partition_sha256"] or list(train) != sub["train_sessions"]:
        raise ValueError("profiling and training inputs differ")
    groups = canonicalize_groups(_load_assignments(source / "discovery/assignments.csv", "robust"))
    names = {cid: x[1] for cid, x in read_true_modality(source / "formal_modality.csv").items()}
    counts = {c["client_id"]: len(c["sample_indices"]) for c in p["clients"]}
    if (len(groups) != 30 or groups.keys() != counts.keys() or groups.keys() != names.keys()
            or any(names[c] != SPEC["modalities"][g] for c, g in groups.items())):
        raise ValueError("client profile assignment mismatch")
    schedules = {}
    for seed in SEEDS if split == "outer" else INNER_SEEDS:
        for method in (CYCLE, FED):
            log = load(root / folder / "training/M1/iemocap" / method / f"seed_{seed}.json")
            check_budget(log, method, seed, groups)
            for e in log["rounds"]:
                sizes = sum(cpu["encoder_bytes"][names[c]] for c in e["selected"])
                if method == CYCLE:
                    if sizes != log["active_sync_bytes_per_direction"]:
                        raise ValueError("incorrect active synchronization cost")
                elif sizes + 3 * cpu["head_bytes"] != e["model_bytes_each_direction"]:
                    raise ValueError("incorrect federated state size")
            schedules[seed, method] = [tuple(e["selected"]) for e in log["rounds"]]
    n_eval = load(BASE / folder / "split.json")["validation"]["samples"]
    return names, counts, sub, schedules, n_eval


def local_cycles(stages, n, head_cycles):
    """Linear sample work, one complete optimizer step per partial or full batch."""
    samples = sum(s.forward_cycles + s.backward_cycles for s in stages)
    fixed = sum(s.optimizer_cycles * s.optimizer_batch for s in stages)
    return samples * n + math.ceil(n / BATCH) * (fixed + head_cycles)


def startup(policy, world, names, counts, sub, costs, cpu, extra, speed):
    pretrain = PRETRAIN_CONFIGS["iemocap"]
    if pretrain.batch_size != BATCH:
        raise ValueError("wrong pretraining batch size")
    pre = pretrain.epochs * max(local_cycles(costs[m], counts[c], extra["head_cycles"])
                                / (speed * world.frequency_hz[c]) for c, m in names.items())
    # One reference uploaded per group. Nonparticipants need no download until selected.
    refs = {min(c for c in names if names[c] == m): size for m, size in cpu["encoder_bytes"].items()}
    net = max(flow(world, 1, refs, "uplink").values())
    initial_bytes = sum(refs.values())
    discovery = 0.
    if policy != FED:
        signatures = dict.fromkeys(names, sub["signature_bytes"])
        net += max(flow(world, 1, signatures, "uplink").values())
        initial_bytes += sum(signatures.values())
        discovery = (max(sub["signature_cycles"][c] / (speed * world.frequency_hz[c]) for c in names)
                     + sub["discovery_s"])
    return dict(pretrain_s=pre, init_network_s=net, discovery_s=discovery, init_bytes=initial_bytes)


def msl_round(policy, ids, world, index, stages, cpu):
    n = dict.fromkeys(ids, BATCH)
    sizes = {c: sum(s.parameter_bytes + s.buffer_bytes for s in stages[c]) for c in ids}
    labels = dict.fromkeys(ids, 8 * BATCH)
    sync = sum(max(flow(world, index, sizes, d).values()) for d in ("downlink", "uplink"))
    coordinate = max(flow(world, index, labels, "downlink").values())
    search = 0.
    if policy == D2D:
        start = time.process_time_ns()
        plan_scheduled_help(ids, stages, n, world, index, traffic_weight=DEFAULT_TRAFFIC_WEIGHT)
        search = (time.process_time_ns() - start) / 1e9
    # neural_trace already includes both cut transfers and both D2D directions.
    t = neural_trace(CYCLE if policy == D2D else "ours_no_d2d", ids, stages, n, world, index, 0.)
    server = cpu["server_s"]["5" if index <= 20 else "1"]
    model = 2 * sum(sizes.values())
    cut = BATCH * sum(stages[c][-1].activation_bytes + stages[c][-1].gradient_bytes for c in ids)
    return dict(work_s=t["round_s"], sync_s=sync, coordinate_s=coordinate, search_s=search,
                selection_s=cpu["selection_s"]["msl"], server_s=server, model_bytes=model,
                cut_bytes=cut, label_bytes=sum(labels.values()), d2d_bytes=t["d2d_bytes"],
                pairs=len(t["plans"]))


def fed_round(ids, world, index, names, stages, cpu, extra, sub, speed):
    sizes = {c: cpu["encoder_bytes"][names[c]] + cpu["head_bytes"] for c in ids}
    downloads = flow(world, index, sizes, "downlink")
    ready = {c: downloads[c] + sub["fed_sampling_s"][names[c]] +
             local_cycles(stages[c], BATCH, extra["head_cycles"] / speed) / world.frequency_hz[c]
             for c in ids}
    # Downloads release local jobs individually. Uploads can overlap slow local work.
    elapsed = max(flow(world, index, sizes, "uplink", ready).values())
    server = sum(cpu["average_s"][m][str(k)] for m, k in Counter(names[c] for c in ids).items())
    return dict(work_s=elapsed, sync_s=0., coordinate_s=0., search_s=0., selection_s=cpu["selection_s"]["fed"],
                server_s=server, model_bytes=2 * sum(sizes.values()), cut_bytes=0, label_bytes=0,
                d2d_bytes=0, pairs=0)


def trajectory(policy, ids_by_round, world, speed, names, costs, cpu, extra, sub, traces):
    """Cache pure device/network decisions shared by folds with identical schedules."""
    stages = {c: [replace(s, forward_cycles=s.forward_cycles / speed, backward_cycles=s.backward_cycles / speed,
                          optimizer_cycles=s.optimizer_cycles / speed) for s in costs[m]] for c, m in names.items()}
    elapsed = total = 0.
    rounds, points = [], {0: (elapsed, total)}
    for i, ids in enumerate(ids_by_round, 1):
        if policy == FED:
            event = fed_round(ids, world, i, names, stages, cpu, extra, sub, speed)
            binding = 0.
        else:
            key = (world.seed, speed, policy, i, ids)
            if key not in traces:
                traces[key] = msl_round(policy, ids, world, i, stages, cpu)
            event = traces[key]
            binding = sub["binding_s"][CYCLE]
        seconds = binding + sum(v for k, v in event.items() if k.endswith("_s"))
        payload = sum(v for k, v in event.items() if k.endswith("_bytes"))
        if not math.isfinite(seconds) or seconds <= 0 or payload <= 0:
            raise ValueError("invalid round cost")
        elapsed += seconds
        total += payload
        rounds.append(dict(round=i, **event, binding_s=binding, seconds=seconds, payload_bytes=payload))
        if i in CHECKPOINTS:
            points[i] = (elapsed, total)
    if tuple(points) != CHECKPOINTS:
        raise ValueError("missing evaluation checkpoint")
    return points, rounds


def checkpoint_cost(index, start, inner_start, outer, inner, validation_s, test_s, fit_s):
    """One deployment, with matched-round calibration. Validation uses central paired data."""
    r = CHECKPOINTS[index]
    warm, payload = outer[r]
    cold = warm + start["pretrain_s"] + start["discovery_s"] + start["init_network_s"]
    # Reuse inner pretraining and grouping between seeds. Re-upload the three
    # references for the second run only if unavailable. Here they remain cached.
    cal_train = (inner_start["pretrain_s"] + inner_start["discovery_s"] + inner_start["init_network_s"]
                 + sum(p[r][0] for p in inner))
    cal_eval = len(inner) * validation_s + fit_s
    ready = cold + cal_train + cal_eval
    calibrated_bytes = payload + start["init_bytes"] + inner_start["init_bytes"] + sum(p[r][1] for p in inner)
    return dict(round=r, warm_s=warm, cold_s=cold, calibration_s=cal_train + cal_eval,
                ready_s=ready, monitored_s=ready + index * cal_eval + (index + 1) * test_s,
                warm_bytes=payload, cold_bytes=payload + start["init_bytes"], ready_bytes=calibrated_bytes)


def run(root):
    cpu, extra, costs, worlds = cost_inputs(root)
    traces, full, rounds, sensitivity = {}, [], [], []
    base_names = None
    for fold in SESSIONS:
        names, counts, sub, schedules, n_test = panel(root, fold, "outer", cpu)
        inner_names, counts_i, sub_i, schedules_i, n_val = panel(root, fold, "inner", cpu)
        if base_names is None:
            base_names = names
        if names != inner_names or names != base_names:
            raise ValueError("incompatible physical client mappings")
        for seed in SEEDS:
            world = assign_physical_world(sorted(names), seed, load_config(), dataset="iemocap")
            if world.digest() != worlds[str(seed)]:
                raise ValueError("physical world changed")
            for speed in SPEEDS:
                for policy in POLICIES:
                    method = FED if policy == FED else CYCLE
                    outer, log = trajectory(policy, schedules[seed, method], world, speed, names,
                                            costs, cpu, extra, sub, traces)
                    info = dict(fold=fold, seed=seed, policy=policy)
                    sensitivity.append(dict(**info, device_speed=speed, warm_s=outer[ROUNDS][0],
                                            warm_bytes=outer[ROUNDS][1], pairs=sum(e["pairs"] for e in log)))
                    if speed != 1:
                        continue
                    rounds.extend(dict(**info, **event) for event in log)
                    inner = [trajectory(policy, schedules_i[s, method], world, speed, names,
                                        costs, cpu, extra, sub_i, traces)[0] for s in INNER_SEEDS]
                    start = startup(policy, world, names, counts, sub, costs, cpu, extra, speed)
                    inner_start = startup(policy, world, names, counts_i, sub_i, costs, cpu, extra, speed)
                    forward = extra["inference_s_per_item"]
                    for i, _ in enumerate(CHECKPOINTS):
                        point = checkpoint_cost(i, start, inner_start, outer, inner, n_val * forward,
                                                n_test * forward, extra["fit_s"][str(fold)][method])
                        full.append(dict(**info, **start, **point))
        print("timed fold", fold, flush=True)
    # Check every matched trace against the original device-only clock.
    matched = set()
    for row in read_csv(DEFAULT_ROOT / "d2d/rounds.csv"):
        if row["policy"] not in ("ours_no_d2d", "msl_robust"):
            continue
        policy = LOCAL if row["policy"] == "ours_no_d2d" else D2D
        key = (int(row["seed"]), 1, policy, int(row["round"]), tuple(row["selected"].split()))
        point = (key[0], policy, key[3])
        if point in matched:
            raise ValueError("duplicate legacy trace")
        matched.add(point)
        t = traces[key]
        if (abs(t["work_s"] - float(row["device_network_s"])) > 1e-8 or
                t["d2d_bytes"] != float(row["d2d_bytes"]) or t["cut_bytes"] != float(row["cut_server_bytes"])
                or t["pairs"] != int(row["pair_count"])):
            raise ValueError("legacy radio replay differs from the current training schedule")
    if matched != {(s, p, r) for s in SEEDS for p in (LOCAL, D2D) for r in range(1, ROUNDS + 1)}:
        raise ValueError("incomplete legacy replay")
    out = root / "tables"
    for name, block in (("timing", full), ("rounds", rounds), ("sensitivity", sensitivity)):
        write_csv(out / f"{name}.csv", block)
    export_json(root / "timing_audit.json", dict(worlds=worlds, speeds=list(SPEEDS), batch=BATCH,
                profile=digest(DEFAULT_ROOT / "d2d/profile.json"), cpu=digest(root / "cpu.json"),
                overhead=digest(root / "overhead.json"), traffic_weight=DEFAULT_TRAFFIC_WEIGHT,
                rounds=len(rounds), checkpoints=len(full), matched_traces=len(matched)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    run(p.parse_args().root)
