"""Test scheduling time in additional device deployments without extrapolating accuracy."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import multiprocessing
import os
from pathlib import Path

from experiment.order import metrics, plan
from experiment.submission.common import digest, export_json
from msl.d2d.wireless import assign_physical_world


@lru_cache(maxsize=3)
def calibration(ds):
    info, stages, world, _ = plan.inputs(ds, 0, plan.SEEDS[0])
    return info, stages, world.config


def simulate(ds, seed, root):
    info, stages, config = calibration(ds)
    groups = info["groups"]
    world = assign_physical_world(sorted(groups), seed, config, dataset=ds)
    prefix = root / "scenarios" / ds / f"seed_{seed}"
    stamp = prefix / "world.json"
    shared = dict(dataset=ds, seed=seed, groups=groups, stages_sha256=info["stages_sha256"],
                  groups_sha256=info["groups_sha256"], world_hash=world.digest(), physical=config,
                  server_s=info["server_s"], aggregation_s=info["aggregation_s"], sync_bytes=info["sync_bytes"],
                  init_s=0.)
    wanted = metrics.policies(root)
    policies = {}
    if stamp.exists():
        stored = plan.load(stamp)
        plan.require(all(stored[k] == v for k, v in shared.items()), stamp)
        policies = stored["policies"]
        plan.require(set(plan.POLICIES) <= set(policies) <= set(wanted), stamp)
        for p in policies:
            plan.require(digest(prefix / f"{p}.csv") == policies[p]["rounds_sha256"], stamp)
        if set(policies) == set(wanted):
            return
    for policy in wanted:
        if policy in policies:
            continue
        rows = list(plan.decisions(policy, groups, seed, stages, world))
        plan.verify_rounds(rows, groups)
        elapsed = 0.
        for row in rows:
            sync, _ = plan.synchronization(info, world, row["round"])
            t = row["coordinate_s"] + row["device_network_s"] + info["server_s"] + sync
            duration = t + row["select_s"] + row["search_s"]
            elapsed += duration
            row.update(server_s=info["server_s"], sync_s=sync, round_s=duration, cumulative_s=elapsed)
        path = prefix / f"{policy}.csv"
        metrics.write(path, rows)
        policies[policy] = dict(rounds_sha256=digest(path), selection_sha256=plan.selection_digest(rows),
                                total_s=elapsed)
    export_json(stamp, dict(**shared, policies=policies))
    print(ds, seed, "simulated", flush=True)


def main(root, workers):
    cores = sorted(os.sched_getaffinity(0))
    queue = multiprocessing.Queue()
    for cpu in (cores[8:] + cores[:8])[:workers]:
        queue.put(cpu)
    with ProcessPoolExecutor(max_workers=min(workers, len(cores)), initializer=plan.pin, initargs=(queue,)) as pool:
        jobs = [pool.submit(simulate, ds, seed, root) for seed in metrics.EXTRA_SEEDS for ds in plan.FOLDS]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=plan.ROOT)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=5)
    args = parser.parse_args()
    main(args.root, args.workers)
