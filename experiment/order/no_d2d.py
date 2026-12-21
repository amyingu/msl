"""Replay each recorded participant set locally, to isolate the D2D time benefit."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from experiment.order.metrics import policies, read, require, write
from experiment.order.plan import BATCH, FOLDS, ROOT, SEEDS, inputs, paths
from experiment.submission.common import digest
from experiment.submission.sensitivity import costs


def replay(root):
    records = []
    for ds in FOLDS:
        for seed in SEEDS:
            info, stages, world, _ = inputs(ds, 0, seed)
            batches = dict.fromkeys(info["groups"], BATCH)
            control = read(paths(ds, 0)[0] / f"timing/{ds}/{seed}/isodata.csv")
            for policy in policies(root):
                folder = root / ds / f"fold_0/seed_{seed}" / policy
                plan = json.loads((folder / "plan.json").read_text())
                require(all(plan[k] == v for k, v in info.items()), folder)
                path = folder / "rounds.csv"
                require(digest(path) == plan["rounds_sha256"], path)
                for i, (r, ref) in enumerate(zip(read(path), control, strict=True), 1):
                    ids = r["selected"].split()
                    off = json.loads(r["plan"])
                    seconds, payload = costs(ids, off, stages, batches, world, i)
                    require(seconds == float(r["device_network_s"]) and payload == float(r["d2d_bytes"]), (path, i))
                    local, volume = costs(ids, [], stages, batches, world, i)
                    require(volume == 0 and i == int(r["round"]), (path, i))
                    if policy == "shuffle":
                        require(r["selected"] == ref["selected"]
                                and math.isclose(local, float(ref["device_network_s"]), abs_tol=1e-10), (path, i))
                    records.append(dict(dataset=ds, seed=seed, policy=policy, round=i, selected=r["selected"],
                                        world_hash=info["world_hash"], stages_sha256=info["stages_sha256"],
                                        device_network_s=seconds, local_network_s=local))
            print(ds, seed, "verified", flush=True)
    write(root / "no_d2d.csv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    replay(parser.parse_args().root)
