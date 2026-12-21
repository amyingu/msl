"""Replay fixed and cross-cycle policies on the same 90 extra deployments."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import os
from pathlib import Path
from statistics import mean

from experiment.alignment import plan, rotation
from experiment.alignment.audit_original import ARCHIVE
from experiment.alignment.prepare import ROOT as FIXED_ROOT, load_panel
from experiment.alignment.results import replay
from experiment.alignment.rotation import ROOT, POLICIES as DYNAMIC
from experiment.alignment.scenarios import aligned_trace
from experiment.alignment.train import POLICIES as FIXED
from experiment.order import metrics
from experiment.order.plan import PERIOD, load, require, selection_digest, synchronization
from experiment.order.scenarios import calibration
from experiment.submission.common import digest, export_json, read_csv, write_csv
from msl.d2d.wireless import assign_physical_world


def trace(folder, context, policy, world, stages, catalog, info, first):
    path, stamp = folder / f"{policy}.csv", folder / f"{policy}.json"
    groups = info["groups"]
    if not stamp.exists():
        rows = list(rotation.decisions(policy, groups, context["seed"], catalog, stages, world))
        elapsed = 0.
        for row in rows:
            sync, _ = synchronization(info, world, row["round"])
            dt = (row["select_s"] + row["search_s"] + row["coordinate_s"]
                  + row["device_network_s"] + info["server_s"] + sync)
            elapsed += dt
            row.update(server_s=info["server_s"], sync_s=sync, round_s=dt, cumulative_s=elapsed)
        rotation.validate_schedule(rows, groups, catalog, policy)
        write_csv(path, rows)
        export_json(stamp, dict(**context, policy=policy, rounds_sha256=digest(path),
                                selection_sha256=selection_digest(rows), total_s=elapsed))
    meta, rows = load(stamp), read_csv(path)
    require(all(meta[k] == v for k, v in context.items()) and meta["policy"] == policy
            and meta["rounds_sha256"] == digest(path)
            and meta["selection_sha256"] == selection_digest(rows), stamp)
    rotation.validate_schedule(rows, groups, catalog, policy)
    require([r["selected"] for r in rows[:PERIOD]] == first, (path, "first rotation"))
    # Check device and D2D costs from the recorded decisions. The current
    # participant set may change at every ten-round aggregation boundary.
    require(float(rows[-1]["cumulative_s"]) == meta["total_s"]
            and replay(rows, stages, world, path)["init_s"] == 0., path)
    return meta["total_s"]


def simulate(dataset, cpu):
    os.sched_setaffinity(0, {cpu})
    base = FIXED_ROOT / dataset / "fold_0"
    groups, catalog = load_panel(base, dataset, 0)
    info, stages, config = calibration(dataset)
    require(groups == info["groups"], base)
    reference = [r for r in read_csv(FIXED_ROOT / "scenarios.csv") if r["dataset"] == dataset]
    require([int(r["seed"]) for r in reference] == list(metrics.EXTRA_SEEDS), dataset)
    results = []
    for ref in reference:
        seed = int(ref["seed"])
        rel = Path("scenarios") / dataset / f"seed_{seed}"
        source = ARCHIVE / rel / "world.json"
        archived = load(source)
        world = assign_physical_world(sorted(groups), seed, config, dataset=dataset)
        row = dict(dataset=dataset, seed=seed, world_hash=world.digest())
        require(all(archived[k] == v for k, v in row.items()) and ref["world_hash"] == row["world_hash"]
                and archived["physical"] == config and archived["init_s"] == 0.
                and all(archived[k] == info[k] for k in ("groups", "groups_sha256", "stages_sha256",
                                                          "server_s", "aggregation_s", "sync_bytes")), source)
        context = dict(**row, discovery_sha256=digest(base / "discovery.json"),
                       world_file_sha256=digest(source), plan_sha256=digest(Path(plan.__file__)))
        first = {}
        for policy in FIXED:
            # Require a complete archive so aligned_trace cannot create new reference records.
            stamp = FIXED_ROOT / rel / f"{policy}.json"
            require(stamp.is_file(), stamp)
            seconds = aligned_trace(stamp.parent, context, policy, world, stages, catalog, info)
            require(seconds == float(ref[f"aligned_{policy}_warm_s"]), stamp)
            row[f"{policy}_warm_s"] = seconds
            first[policy] = [r["selected"] for r in read_csv(stamp.with_suffix(".csv"))[:PERIOD]]
        context["rotation_sha256"] = digest(Path(rotation.__file__))
        for policy in DYNAMIC:
            row[f"{policy}_warm_s"] = trace(ROOT / rel, context, policy, world, stages, catalog, info,
                                             first[rotation.fixed_policy(policy)])
        results.append(row)
    require(len({r["world_hash"] for r in results}) == len(metrics.EXTRA_SEEDS), dataset)
    return results


def comparisons(rows):
    for dataset in metrics.FOLDS:
        runs = [r for r in rows if r["dataset"] == dataset]
        for reference, policy in combinations((*FIXED, *DYNAMIC), 2):
            pairs = [(r[f"{reference}_warm_s"], r[f"{policy}_warm_s"]) for r in runs]
            a, b = map(mean, zip(*pairs, strict=True))
            yield dict(dataset=dataset, policy=policy, reference=reference, runs=len(pairs),
                       warm_s=b, reference_s=a, saved_pct=100*(1-b/a),
                       wins=sum(y < x for x, y in pairs), ties=sum(y == x for x, y in pairs),
                       losses=sum(y > x for x, y in pairs))


def main():
    os.umask(0o077)
    cores = sorted(os.sched_getaffinity(0))
    cpus = cores[8:] + cores[:8]
    with ProcessPoolExecutor(max_workers=min(3, len(cpus))) as pool:
        jobs = [pool.submit(simulate, ds, cpus[i % len(cpus)]) for i, ds in enumerate(metrics.FOLDS)]
        rows = [row for job in jobs for row in job.result()]
    summary = list(comparisons(rows))
    write_csv(ROOT / "scenarios.csv", rows)
    write_csv(ROOT / "scenarios/comparisons.csv", summary)
    for r in summary:
        print(r["dataset"], r["policy"], "vs", r["reference"], f'{r["saved_pct"]:.2f}%',
              "wins/ties/losses", r["wins"], r["ties"], r["losses"])


if __name__ == "__main__":
    main()
