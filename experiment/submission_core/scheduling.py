"""Replay frozen ISODATA schedules and evaluate execution without fitting a model.

Run from the project root with CUDA_VISIBLE_DEVICES='' and single-threaded BLAS.
The reported W contains device and radio time. Planner CPU cost is separate.
"""
from collections import Counter, defaultdict
from itertools import combinations
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean

from experiment.submission import sensitivity as policies
from experiment.submission.common import (
    DATA, PROFILES, SOURCE, TITLES, digest, read_csv, write_csv,
)
from msl.protocol import DATASETS, SEEDS
from msl.split_learning.scheduling import FixedBudgetGroupRoundRobinScheduler

EVIDENCE = Path("paper/core/evidence")
GEN = Path("paper/core/generated")
ORDER = ("isodata", "csfl_r", "csfl_g", "slow_first", "fixed_cut", "msl", "exhaustive")
SERVER = PROFILES / "measurements/server.json"
ROUNDS = 200
SOURCES = set()


def require(ok, key):
    if not ok:
        raise ValueError(key)


def track(path):
    SOURCES.add(path)
    return path


def environment(ds, seed, m, scene="default"):
    """Regenerate the original physical environment and verify its digest."""
    groups, world, stages = policies.setup(ds, seed, scene)
    track(PROFILES / "simulation/client_compute_reports.json")
    assignments = track(SOURCE / ds / "discovery/assignments.csv")
    calibration = json.loads(track(SERVER).read_text())
    require(digest(assignments) == calibration["assignment_sha256"][ds], (ds, "assignment"))
    key = f"M{min(m, 2)}"
    file = policies.FOLDER / key / ds / str(seed) / (scene + ".json")
    meta = json.loads(track(file).read_text())
    require(meta["physical"] == world.config and meta["world_hash"] == world.digest()
            and (meta["dataset"], meta["seed"], meta["multiplier"], meta["scene"])
            == (ds, seed, min(m, 2), scene), file)
    require(set(Counter(groups.values()).values()) == {10}, (ds, "group sizes"))
    count = len(set(groups.values())) * m
    scheduler = FixedBudgetGroupRoundRobinScheduler(groups, count, seed)
    server = calibration["rows"][ds][key]["neural"]["mean_seconds"] if m < 3 else None
    return scheduler, world, stages, count, server


def replay_uci():
    """Link the 60-round UCI-HAR study to the same device IDs, schedules and fading."""
    output = []
    for seed in SEEDS:
        hashes = set()
        for m in (1, 2, 3):
            scheduler, world, stages, _, server = environment("uci_har", seed, m)
            hashes.add(world.digest())
            if m < 3:
                path = policies.FOLDER / f"M{m}/uci_har/{seed}/default.csv"
                saved = [r for r in read_csv(track(path)) if r["policy"] == "msl"]
            for t in range(1, 61):
                ids = scheduler.sample_round()
                n = dict.fromkeys(ids, DATASETS["uci_har"]["batch_size"])
                chosen = policies.choose("msl", ids, stages, n, world, t)
                w, payload = policies.costs(ids, chosen, stages, n, world, t)
                row = dict(multiplier=m, seed=seed, round=t, selected=" ".join(ids),
                           device_network_s=w, d2d_bytes=int(payload))
                if m < 3:
                    record = saved[t - 1]
                    require((t, row["selected"], chosen, payload) ==
                            (int(record["round"]), record["selected"],
                             list(map(tuple, json.loads(record["chosen"]))), float(record["d2d_bytes"]))
                            and isclose(w + server, float(record["modeled_s"]), abs_tol=1e-10),
                            (seed, m, t, "UCI-HAR replay"))
                output.append(row)
        require(len(hashes) == 1, (seed, "participant comparison environment mismatch"))
    path = EVIDENCE / "schedule_uci.csv"
    if path.exists():
        saved = read_csv(path)
        require(len(saved) == len(output) and all(
            str(row[k]) == r[k] for r, row in zip(saved, output) for k in row
        ), "UCI-HAR participation evidence differs from the recomputed schedules")
    else:
        write_csv(path, output)
    print("UCI-HAR 60-round participation replay checked.", flush=True)


def check_decision(ids, stages, world, chosen):
    used = set()
    for owner, helper, cut in chosen:
        require(owner != helper and owner in ids and helper in ids
                and used.isdisjoint((owner, helper)), chosen)
        require(world.has_d2d_edge(owner, helper) and 0 <= cut < len(stages[owner]) - 1, chosen)
        used.update((owner, helper))


def paired_runs(ds, m, seed, scene):
    scheduler, world, stages, count, server = environment(ds, seed, m, scene)
    physical = world.digest()
    path = policies.FOLDER / f"M{m}/{ds}/{seed}/{scene}.csv"
    raw = read_csv(track(path))
    data = {(int(r["round"]), r["policy"]): r for r in raw}
    supported = ORDER if m == 1 else policies.POLICIES
    require(len(data) == len(raw) == ROUNDS * len(supported), path)
    total, search, traffic, pairs = (Counter() for _ in range(4))
    for t in range(1, ROUNDS + 1):
        ids = scheduler.sample_round()
        edges = sum(world.has_d2d_edge(i,j) for i,j in combinations(ids,2))
        durations = {}
        for method in supported:
            row = data[t, method]
            plan = json.loads(row["chosen"])
            require(row["selected"].split() == ids and int(row["edges"]) == edges
                    and int(row["pairs"]) == len(plan), (path, t, method))
            check_decision(ids, stages, world, plan)
            durations[method] = float(row["modeled_s"]) - server
            search[method] += float(row["search_cpu_s"])
            payload = float(row["d2d_bytes"])
            require(payload.is_integer() and payload >= 0 and (payload > 0) == bool(plan)
                    and isfinite(durations[method]) and durations[method] > 0
                    and isfinite(search[method]) and float(row["search_cpu_s"]) >= 0,
                    (path,t,method))
            pairs[method] += len(plan)
            traffic[method] += int(payload)
        if m == 2 and scene == "default":
            # Supplement a missing policy only. Its planner timing is not
            # comparable between the two experiments and stays undefined.
            batch = dict.fromkeys(ids, DATASETS[ds]["batch_size"])
            plan = policies.choose("slow_first", ids, stages, batch, world, t)
            check_decision(ids, stages, world, plan)
            duration, payload = policies.costs(ids, plan, stages, batch, world, t)
            durations["slow_first"] = duration
            traffic["slow_first"] += int(payload)
            pairs["slow_first"] += len(plan)
        if not edges:
            require(max(durations.values()) - min(durations.values()) < 1e-9, (path, t, "no peers"))
        if m == 1:
            require(durations["exhaustive"] <= min(durations.values()) + 1e-9, (path,t,"exhaustive"))
        require(durations["msl"] <= durations["isodata"] + 1e-9, (path,t,"greedy"))
        total.update(durations)
    for method in ORDER:
        if method in total:
            yield dict(dataset=ds, multiplier=m, seed=seed, scene=scene, policy=method,
                       participants=count, device_network_s=total[method], search_s=search.get(method),
                       d2d_bytes=traffic[method], pairs=pairs[method], rounds=ROUNDS, world_hash=physical)


def prepare():
    replay_uci()
    rows = []
    for ds in DATA:
        for m in (1, 2):
            for scene in policies.SCENES if m == 2 else ("default",):
                for seed in SEEDS:
                    rows.extend(paired_runs(ds, m, seed, scene))
        print(ds, "verified", flush=True)
    require(len(rows)==387, "unexpected schedule panel size")
    for ds in DATA:
        for seed in SEEDS:
            worlds = {r["world_hash"] for r in rows if r["dataset"] == ds
                      and r["seed"] == seed and r["scene"] == "default"}
            require(len(worlds) == 1, (ds, seed, "cross-participation physical environment"))
    write_csv(EVIDENCE / "schedule_runs.csv", rows)
    write_csv(EVIDENCE / "schedule_inputs.csv",
              [dict(source=str(path),sha256=digest(path)) for path in sorted(SOURCES)])
    return rows


def summarize(rows):
    """Compute savings as ratios of means, with search explicitly included or excluded."""
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["dataset"], int(r["multiplier"]), r["scene"], r["policy"]].append(r)

    def average(ds, m, scene, method, metric="device_network_s"):
        data = grouped[ds, m, scene, method]
        require(sorted(int(r["seed"]) for r in data) == list(SEEDS), (ds, m, scene, method))
        return mean(float(r[metric]) for r in data)

    summary, lines = [], []
    for ds in DATA:
        for m in (1,2):
            for scene in (policies.SCENES if m == 2 else ("default",)):
                if scene == "default":
                    n = int(average(ds, m, scene, "msl", "participants"))
                    fields = [TITLES[ds],str(n)]
                    for p in ORDER:
                        fields.append("--" if p=="exhaustive" and m==2 else f"{average(ds, m, scene, p):.2f}")
                    fields += [f"{average(ds, m, scene, 'msl','search_s'):.2f}",
                               f"{average(ds, m, scene, 'msl','d2d_bytes') / 1e9:.2f}"]
                    lines.append(" & ".join(fields) + r" \\")
                for ref in ("isodata", "csfl_g"):
                    def timing(method):
                        work = average(ds, m, scene, method)
                        return work, work + average(ds, m, scene, method, "search_s")
                    w, elapsed = timing("msl")
                    base, total = timing(ref)
                    summary.append(dict(dataset=ds,multiplier=m,scene=scene,reference=ref,
                                        saving_pct=100*(1-w/base),
                                        saving_with_search_pct=100*(1-elapsed/total)))
    return lines, summary


def render(rows):
    GEN.mkdir(parents=True,exist_ok=True)
    lines, summary = summarize(rows)
    (GEN / "schedule.tex").write_text("\n".join(lines)+"\n")
    write_csv(EVIDENCE / "schedule_summary.csv", summary)
    from .figures import draw_schedule
    draw_schedule(summary, GEN / "schedule.pdf")
    print("\n".join(lines))


if __name__ == "__main__":
    render(prepare())
