"""Paired device-policy sweeps. Preserve coordinates, random fading and participation."""
import itertools
import json
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace

import numpy as np

from msl.d2d.clock import _forward_schedule, _backward_schedule, plan_csfl_g, plan_scheduled_help
from msl.d2d.physics import load_config
from msl.d2d.results import _client_stages
from msl.d2d.wireless import assign_physical_world
from msl.protocol import DATASETS, SEEDS
from msl.split_learning.common import stable_seed
from msl.split_learning.scheduling import FixedBudgetGroupRoundRobinScheduler
from .common import DATA, ROOT, PROFILES, groups, write_csv, export_json, read_csv

SCENES = ("default", "cpu_1", "cpu_2", "radius_0", "radius_8", "bw_0.54", "bw_1.08")
POLICIES = ("isodata", "msl", "csfl_g", "fixed_cut", "csfl_r")
FOLDER = ROOT / "sensitivity"


def setup(ds, seed, scene="default"):
    assignments = groups(ds)
    cfg = load_config()
    if scene.startswith("cpu"):
        cfg["f_hz"]["low"] = float(scene.split("_")[1]) * 1e9
    if scene.startswith("bw"):
        cfg["d2d"]["bandwidth_hz"] = float(scene.split("_")[1]) * 1e9
    world = assign_physical_world(sorted(assignments), seed, cfg, dataset=ds)
    if scene.startswith("radius"):
        # Keep device positions and deployment disk fixed, change only eligibility.
        radius = int(scene.split("_")[1])
        cfg["d2d"]["radius_m"] = radius
        edges = tuple((a,b) for a,b in itertools.combinations(sorted(assignments),2)
                      if radius and math.dist(world.positions_m[a], world.positions_m[b]) <= radius+1e-12)
        world = replace(world, d2d_edges=edges)
    reports = json.loads((PROFILES / "simulation/client_compute_reports.json").read_text())
    stages = {cid: _client_stages(reports["stage_catalog"][catalog])
              for cid,catalog in reports["clients"][ds].items()}
    return assignments, world, stages


def matchings(ids, world, stages):
    if not ids:
        yield []
        return
    first, *rest = ids
    yield from matchings(rest, world, stages)
    for other in rest:
        if not world.has_d2d_edge(first, other):
            continue
        for suffix in matchings([v for v in rest if v != other], world, stages):
            for owner, helper in ((first,other), (other,first)):
                for cut in range(len(stages[owner])-1):
                    yield [(owner, helper, cut), *suffix]


def costs(ids, assignments, stages, n, world, index):
    fwd, _, plans = _forward_schedule(ids, stages, n, world, index, assignments)
    bwd, rev = _backward_schedule(ids, stages, n, world, index, plans)
    return fwd+bwd, rev+sum(p.activation_bytes+p.suffix_state_bytes for p in plans)


def choose(policy, ids, stages, n, world, index):
    if policy == "isodata":
        return []
    if policy in ("msl", "fixed_cut", "csfl_g"):
        args = ids, stages, n, world, index
        _, _, plans, _ = (plan_csfl_g(*args) if policy == "csfl_g" else
                          plan_scheduled_help(*args, middle_cut_only=policy == "fixed_cut"))
        return [(p.owner_id, p.helper_id, p.cut) for p in plans]
    if policy == "exhaustive":
        return min(matchings(ids, world, stages),
                   key=lambda a: costs(ids, a, stages, n, world, index)[0])
    if policy not in ("csfl_r", "slow_first"):
        raise ValueError(policy)
    _, bars, _ = _forward_schedule(ids, stages, n, world, index, [])
    ordered = sorted(ids, key=lambda x: (-bars[x].arrival_seconds, x))
    rng = random.Random(stable_seed(world.dataset, world.seed, index, "random_pair"))
    if policy == "csfl_r":
        rng.shuffle(ordered)
    available = set(ids)
    chosen = []
    for owner in ordered:
        if owner not in available:
            continue
        partners = [h for h in sorted(available) if world.has_d2d_edge(owner,h)
                    and bars[h].arrival_seconds < bars[owner].arrival_seconds]
        if policy == "csfl_r" and partners:
            partners = [rng.choice(partners)]
        best = None
        for helper in partners:
            pair = [owner, helper]
            base = costs(pair, [], stages, n, world, index)[0]
            for cut in range(len(stages[owner])-1):
                trial = costs(pair, [(owner,helper,cut)], stages, n, world, index)[0]
                if trial < base-1e-12:
                    key = (trial-base, helper, cut)
                    if best is None or key < best:
                        best = key
        if best:
            _, helper, cut = best
            chosen.append((owner, helper, cut))
            available.difference_update((owner,helper))
        elif policy == "slow_first":
            available.remove(owner)
    return chosen


def run_one(ds, seed, m, scene):
    directory = FOLDER / f"M{m}" / ds / str(seed)
    path = directory / (scene+".csv")
    if path.exists() and path.with_suffix(".json").exists():
        return
    policies = POLICIES + (("exhaustive", "slow_first") if m == 1 else ())
    g, world, stages = setup(ds, seed, scene)
    scheduler = FixedBudgetGroupRoundRobinScheduler(g, m*len(set(g.values())), seed)
    profile = json.loads((PROFILES / "measurements/server.json").read_text())
    server = profile["rows"][ds][f"M{m}"]["neural"]["mean_seconds"]
    results = []
    for r in range(1,201):
        selected = scheduler.sample_round()
        n = dict.fromkeys(selected, DATASETS[ds]["batch_size"])
        edges = sum(world.has_d2d_edge(i,j) for i,j in itertools.combinations(selected,2))
        times = {}
        for policy in policies:
            start = time.process_time()
            chosen = choose(policy, selected, stages, n, world,r)
            elapsed = time.process_time()-start if policy != "isodata" else 0.
            assert len({cid for a,b,_ in chosen for cid in [a,b]}) == 2*len(chosen)
            assert all(world.has_d2d_edge(a,b) for a,b,_ in chosen)
            compute, d2d_bytes = costs(selected, chosen, stages, n, world, r)
            times[policy] = compute+server
            results.append(dict(round=r, policy=policy, selected=" ".join(selected), edges=edges,
                                pairs=len(chosen), chosen=json.dumps(chosen), d2d_bytes=d2d_bytes,
                                modeled_s=times[policy], search_cpu_s=elapsed))
        if not edges:
            assert len(set(times.values())) == 1
        assert times["msl"] <= times["isodata"]+1e-10
        if m == 1:
            assert times["exhaustive"] <= min(times.values())+1e-10
    write_csv(path,results)
    export_json(path.with_suffix(".json"),dict(dataset=ds, seed=seed, multiplier=m, scene=scene,
                                               world_hash=world.digest(), physical=world.config))


def summarize():
    summary = []
    for m in [1,2]:
        for ds,seed in itertools.product(DATA,SEEDS):
            for scene in SCENES if m == 2 else ["default"]:
                path = FOLDER/f"M{m}"/ds/str(seed)/(scene+".csv")
                events = read_csv(path)
                base = sum(float(e["modeled_s"]) for e in events if e["policy"]=="isodata")
                for policy in sorted({e["policy"] for e in events}):
                    recs = [e for e in events if e["policy"]==policy]
                    assert [int(e["round"]) for e in recs] == list(range(1,201))
                    seconds = np.array([float(e["modeled_s"]) for e in recs])
                    overhead = sum(float(e["search_cpu_s"]) for e in recs)
                    summary.append(dict(multiplier=m,dataset=ds,seed=seed,scene=scene,policy=policy,
                                        total_s=seconds.sum(),p95_s=np.percentile(seconds,95),search_cpu_s=overhead,
                                        speedup=base/seconds.sum(), speedup_with_search=base/(seconds.sum()+overhead),
                                        no_edges=sum(int(e["edges"])==0 for e in recs),
                                        helped_rounds=sum(int(e["pairs"])>0 for e in recs),
                                        pairs=sum(int(e["pairs"]) for e in recs),
                                        d2d_MB=sum(float(e["d2d_bytes"]) for e in recs)/1e6))
    assert len(summary) == 315+63
    write_csv(FOLDER/"summary.csv",summary)


if __name__ == "__main__":
    os.sched_setaffinity(0, set(range(12, 20)))
    with ProcessPoolExecutor(max_workers=7) as pool:
        tasks = {pool.submit(run_one, d,s,m,scene):(d,s,m,scene)
                 for m in (1,2) for d,s in itertools.product(DATA, SEEDS)
                 for scene in (SCENES if m == 2 else ["default"])}
        for future in as_completed(tasks):
            future.result()
            print(tasks[future], flush=True)
    summarize()
