"""Additional fold-0 deployments for scheduling only. All clocks exclude startup."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
from statistics import mean

from experiment.alignment import plan
from experiment.alignment.audit_original import ARCHIVE
from experiment.alignment.prepare import ROOT, load_panel
from experiment.alignment.train import POLICIES, validate_schedule
from experiment.order import metrics
from experiment.order.plan import load, require, selection_digest, synchronization
from experiment.order.scenarios import calibration
from experiment.submission.common import digest, export_json, read_csv, write_csv
from msl.d2d.wireless import assign_physical_world


def aligned_trace(folder, context, policy, world, stages, catalog, info):
    stamp, path = folder / f"{policy}.json", folder / f"{policy}.csv"
    groups = info["groups"]
    if not stamp.exists():
        rows = list(plan.decisions(policy, groups, context["seed"], catalog, stages, world))
        validate_schedule(rows, groups, catalog)
        elapsed = 0.
        for row in rows:
            sync, _ = synchronization(info, world, row["round"])
            dt = (row["coordinate_s"] + row["device_network_s"] + info["server_s"] + sync
                  + row["select_s"] + row["search_s"])
            elapsed += dt
            row.update(server_s=info["server_s"], sync_s=sync, round_s=dt, cumulative_s=elapsed)
        write_csv(path, rows)
        export_json(stamp, dict(**context, policy=policy, rounds_sha256=digest(path),
                                selection_sha256=selection_digest(rows), total_s=elapsed))
    meta = load(stamp)
    require(all(meta[k] == v for k, v in context.items()) and meta["policy"] == policy
            and meta["rounds_sha256"] == digest(path), stamp)
    validate_schedule(read_csv(path), groups, catalog)
    return metrics.clock(path, dict(**meta, groups=groups, init_s=0.))[1]["warm_s"]


def simulate(dataset, cpu):
    os.sched_setaffinity(0, {cpu})
    base = ROOT / dataset / "fold_0"
    groups, catalog = load_panel(base, dataset, 0)
    info, stages, config = calibration(dataset)
    require(groups == info["groups"], base)
    results = []
    for seed in metrics.EXTRA_SEEDS:
        rel = Path("scenarios") / dataset / f"seed_{seed}"
        source = ARCHIVE / rel
        archived = load(source / "world.json")
        world = assign_physical_world(sorted(groups), seed, config, dataset=dataset)
        row = dict(dataset=dataset, seed=seed, world_hash=world.digest())
        require(all(archived[k] == v for k, v in row.items()) and archived["init_s"] == 0.
                and archived["physical"] == config and all(archived[k] == info[k] for k in
                ("groups", "groups_sha256", "stages_sha256", "server_s", "aggregation_s", "sync_bytes")), source)
        context = dict(**row, discovery_sha256=digest(base / "discovery.json"),
                       world_file_sha256=digest(source / "world.json"), plan_sha256=digest(Path(plan.__file__)))
        for policy in POLICIES:
            meta = archived["policies"][policy]
            old = source / f"{policy}.csv"
            require(digest(old) == meta["rounds_sha256"], old)
            clock = metrics.clock(old, {**archived, **meta, "policy": policy})[1]
            row[f"original_{policy}_warm_s"] = clock["warm_s"]
            row[f"aligned_{policy}_warm_s"] = aligned_trace(ROOT / rel, context, policy, world,
                                                            stages, catalog, info)
        results.append(row)
    require(len({r["world_hash"] for r in results}) == len(metrics.EXTRA_SEEDS), dataset)
    return results


def main():
    cores = sorted(os.sched_getaffinity(0))
    cpus = cores[8:] + cores[:8]
    with ProcessPoolExecutor(max_workers=min(3, len(cpus))) as pool:
        jobs = [pool.submit(simulate, ds, cpus[i % len(cpus)]) for i, ds in enumerate(metrics.FOLDS)]
        results = [row for job in jobs for row in job.result()]
    write_csv(ROOT / "scenarios.csv", results)
    for ds in metrics.FOLDS:
        for arm in ("original", "aligned"):
            pairs = [(r[f"{arm}_shuffle_warm_s"], r[f"{arm}_cycle_warm_s"])
                     for r in results if r["dataset"] == ds]
            a, b = map(mean, zip(*pairs, strict=True))
            print(ds, arm, f"shuffle {a:.3f}s, cycle {b:.3f}s, savings {100*(1-b/a):.2f}%,",
                  f"wins {sum(x > y for x, y in pairs)}, ties {sum(x == y for x, y in pairs)}")


if __name__ == "__main__":
    main()
