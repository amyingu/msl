"""Negative controls. Independently shuffle chosen modalities within training clients
and within the held-out split. Keep pretrained features, server, slots and schedule.
"""
import argparse
from copy import copy
import csv
import json

import torch
from experiment.complementarity.pilot import (SEEDS, ROOT, batches, clients_and_groups,
                                               prepare, run)

SHUFFLES = {
    "dsads": [("gyro","mag")],
    "kuhar": [("gyro",)],
    "pam_type_ag": [("gyro",)],
    "uci_har": [("gyro",)],
    "mhealth": [("gyro","mag","ecg"), ("ecg",)],
    "iemocap": [("audio","video"), ("video",)],
}


def scramble(x, clients, groups, indices, seed):
    rng = torch.Generator().manual_seed(seed+7801)
    shuffled = {cid:copy(c) for cid,c in clients.items()}
    features = list(x)
    for cid,c in shuffled.items():
        if groups[cid] in indices:
            c.samples = c.samples[torch.randperm(len(c.labels),generator=rng)]
    for g in indices:
        a,b = x[g]
        features[g] = (a,b[torch.randperm(len(b),generator=rng)])
    return features,shuffled


def control(view,fold):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    x,y,test,k,meta = prepare(view,fold)
    base,groups = clients_and_groups(x,y,k,meta)
    expected = json.loads((ROOT/"verified"/f"{view}_{fold}.json").read_text())
    if json.loads(json.dumps(meta))!=expected:
        raise ValueError("pilot split or grouping changed")
    out = ROOT/"shuffled"
    out.mkdir(exist_ok=True,parents=True)
    names = meta["modalities"]
    with (out/f"{view}_{fold}.csv").open("x",newline="") as f:
        writer = None
        for mods in SHUFFLES[view]:
            for seed in SEEDS:
                ix = [names.index(m) for m in mods]
                features,clients = scramble(x,base,groups,ix,seed)
                row = dict(view=view,fold=fold,shuffled="+".join(mods),
                           **run(tuple(range(len(x))),clients,groups,features,test,k,
                                 batches(clients,groups,seed),seed))
                if writer is None:
                    writer = csv.DictWriter(f,fieldnames=row,lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                print(view,fold,seed,mods,round(row["accuracy"]*100,3),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("view",choices=SHUFFLES)
    parser.add_argument("fold",type=int)
    args = parser.parse_args()
    control(args.view,args.fold)
