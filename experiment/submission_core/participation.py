"""CPU participation experiment. Use separate output roots for independent repeats."""
from __future__ import annotations
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import time
from unittest.mock import patch

SOURCE = Path("outputs/pilot-m1-09z8l21q/preparation")
DEFAULT = Path("outputs/paper-core-v1/participation")
SEEDS = (101, 202, 303)
MULTIPLIERS = (1, 2, 3)
ROUNDS = 60
SYNC = 10


def run(root, m, seed):
    import torch
    from msl.split_learning import runner
    from msl.split_learning.scheduling import FixedBudgetGroupRoundRobinScheduler
    from msl.evaluation.csv import validate_formal_csv

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    directory = root / f"M{m}"
    dest = directory / "uci_har/isodata" / f"seed_{seed}.csv"
    if dest.exists() or dest.with_suffix(".json").exists():
        raise FileExistsError(dest)
    with (SOURCE / "uci_har/discovery/assignments.csv").open(newline="") as stream:
        groups = {r["client_id"]: int(r["pred_cluster"]) for r in csv.DictReader(stream)
                  if r["method"] == "isodata"}
    if sorted(Counter(groups.values()).values()) != [10, 10]:
        raise ValueError("unexpected UCI-HAR groups")
    scheduler = FixedBudgetGroupRoundRobinScheduler(groups, 2*m, seed)
    start = time.perf_counter()
    print("UCI-HAR", m, seed, "cpu", time.ctime(), flush=True)
    step = runner.split_learning_step
    aggregate = runner.aggregate_predicted_clusters
    selections, syncs = [], []

    def checked_step(*args, **kwargs):
        result = step(*args, **kwargs)
        expected = scheduler.sample_round()
        if result is None or list(result.updated_client_ids) != expected or kwargs["server_updates"] != 1:
            raise ValueError("skipped round, wrong update count or differing participants")
        selections.append(expected)
        if len(selections) % 10 == 0 or len(selections) == 1:
            print(len(selections), round(time.perf_counter()-start, 2), time.ctime(), flush=True)
        return result

    def checked_aggregate(*args, **kwargs):
        syncs.append(len(selections))
        return aggregate(*args, **kwargs)

    with patch.object(runner, "split_learning_step", checked_step), \
            patch.object(runner, "aggregate_predicted_clusters", checked_aggregate):
        path = runner.train_formal("uci_har", "isodata", seed, SOURCE, directory, device="cpu",
                                   rounds=ROUNDS, eval_every=SYNC, multiplier=m)
    if path != dest or syncs != list(range(SYNC,ROUNDS+1,SYNC)) or len(selections)!=ROUNDS:
        raise ValueError("unexpected protocol")
    curve = validate_formal_csv(path, rounds=ROUNDS, eval_every=SYNC)
    meta = dict(dataset="uci_har", method="isodata", seed=seed, multiplier=m, rounds=ROUNDS,
                torch=torch.__version__, device="cpu", threads=torch.get_num_threads(),
                source=str(SOURCE), syncs=syncs, selections=selections, server_updates=ROUNDS,
                sha256=sha256(path.read_bytes()).hexdigest(), elapsed_s=time.perf_counter()-start)
    with dest.with_suffix(".json").open("x") as f:
        json.dump(meta, f, indent=2)
    print("finished", curve[-1], time.ctime(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("multiplier", type=int, choices=MULTIPLIERS)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    args = parser.parse_args()
    run(args.root, args.multiplier, args.seed)
