"""Balanced fast-first, slow-second rounds using calibrated epoch durations."""
import argparse
import os
from pathlib import Path

import torch

from experiment.alignment.warm_prepare import train, clusters
from experiment.alignment.warm_train import panel
from experiment.alignment.warm_results import calibration
from experiment.har.discover import guard
from experiment.order.train import PANELS, read, require
from experiment.submission.common import digest
from msl.datasets.pipeline import reconstruct_clients
from msl.protocol import SEEDS
from msl.run import write_json

ROOT = Path("outputs/speed-v1")


MIX = Path("outputs/mix-v1")


def roster(ids, cpu, mix=False):
    require(len(set(ids)) == len(ids) == 10, ids)
    order = sorted(ids, key=lambda c: (cpu[c], c))
    first = [sorted(order[:5]), sorted(order[5:])]
    if mix:
        order[4], order[5] = order[5], order[4]
    return first + [sorted(order[:5]), sorted(order[5:])]


def prepare(ds, f, seeds, mix=False):
    base, _, groups, _, warm, _ = panel(ds, f)
    source = base/"preparation"/ds
    data = torch.load(source/"dataset.pt", map_location="cpu", mmap=True, weights_only=False)
    clients = reconstruct_clients(read(source/"partition.json"), data)
    indexed = {c["client_id"]: (i,c) for i,c in enumerate(clients)}
    for s in seeds:
        dest = (MIX if mix else ROOT)/ds/f"fold_{f}"/f"seed_{s}"
        if (dest/"ready.json").exists():
            continue
        _, cpu, world, _ = calibration(ds,f,s,base)
        device = guard("cpu" if ds=="cremad" else "cuda",
                       fraction=.14 if ds=="pamap2" else .08,
                       min_mib=4000 if ds=="pamap2" else 2700)
        folder = dest/"encoders"
        folder.mkdir(parents=True, exist_ok=True)
        records = {}
        for g, ids in clusters(groups).items():
            state, info = train(ds,indexed,ids,roster(ids,cpu,mix),None,device)
            path = folder/(ids[0]+".pt")
            require(not path.is_symlink(), path)
            torch.save(dict(client_id=ids[0],state_dict=state),path)
            for c in ids[1:]:
                link = folder/(c+".pt")
                if not link.exists():
                    link.symlink_to((source/"encoders"/link.name).resolve(strict=True))
            records[str(g)] = dict(**info,source=None,sha256=digest(path))
        write_json(dest/"ready.json",dict(groups=records,world=world.digest(),cpu=cpu,
                                         warm_sha256=digest(warm/"ready.json")))
        print("Ready",ds,f,s,flush=True)
        if device.type=="cuda":
            torch.cuda.empty_cache()


if __name__=="__main__":
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument("ds",choices=PANELS)
    p.add_argument("--fold",type=int,nargs="+")
    p.add_argument("--seed",type=int,nargs="+",choices=SEEDS,default=SEEDS)
    p.add_argument("--mix", action="store_true")
    args=p.parse_args()
    for fold in args.fold or range(PANELS[args.ds]):
        prepare(args.ds,fold,args.seed,args.mix)
