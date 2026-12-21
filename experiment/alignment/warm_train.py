"""Downstream matched common-ID runs with fixed adaptive selection."""
import argparse
import os
import time
from pathlib import Path

from experiment.alignment.warm_prepare import ROOT, ARMS, schedule
from experiment.alignment.budget_train import validate
from experiment.alignment.reference_train import clusters, context, choose, distances
from experiment.alignment.sampling_train import train_one, control
from experiment.order.train import PANELS, read, require
from experiment.submission.common import digest
from msl.protocol import DATASETS, SEEDS


def panel(ds,f):
    base,prior,groups,catalog,info = validate(ds,f)
    dest = ROOT/ds/f"fold_{f}"
    manifest = read(dest/"ready.json")
    fp = (prior/"audit" if (prior/"audit").exists() else prior)/"local_1"/ds/"fingerprint.csv"
    require(manifest["fp_sha256"]==digest(fp) and manifest["discovery"]==info["discovery"],dest)
    center = choose(groups,ds,f,101,"centroid",distances(fp,groups),{})
    for g,ids in clusters(groups).items():
        for a in ARMS[1:]:
            row = manifest["arms"][a][str(g)]
            require(row["source"]==(ids[0] if a.startswith("first") else
                                   center[g] if a.startswith("center") else None),a)
            require([h["ids"] for h in row["history"]]==schedule(ids,ds,f,g,a.endswith("5")),a)
            folder = dest/a/"encoders"
            require(row["sha256"]==digest(folder/(ids[0]+".pt")),folder)
            for c in ids[1:]:
                name = c+".pt"
                require((folder/name).samefile(base/"preparation"/ds/"encoders"/name),name)
    return base,prior,groups,catalog,dest,manifest


def specs(ds,f,inputs,seeds):
    base,prior,groups,catalog,dest,manifest = inputs
    refs = {g:ids[0] for g,ids in clusters(groups).items()}
    for s in seeds:
        folder,selected,ref,_ = control(ds,f,s,base,groups,catalog)
        for a in ARMS:
            archive = a=="random10"
            parent = prior if archive else dest
            name = "local_1" if archive else a
            enc = parent/name/"encoders"
            spec = context(ds,f,s,name,refs,enc,digest(parent/"ready.json"),folder)
            target = parent/f"seed_{s}"/name
            yield s,a,ref,target,spec,(base,selected,catalog,enc,target,spec,"cuda"),refs


if __name__=="__main__":
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",choices=PANELS,required=True)
    p.add_argument("--seed",type=int,nargs="+",choices=SEEDS,default=SEEDS)
    args=p.parse_args()
    ds=args.dataset
    DATASETS["pamap2"]=dict(DATASETS["pamap2"],host_inputs=True)
    for f in range(PANELS[ds]):
        end=time.monotonic()+5400
        while not (ROOT/ds/f"fold_{f}/ready.json").exists():
            require(time.monotonic()<end,ds)
            time.sleep(8)
        for _,a,ref,target,spec,params,refs in specs(ds,f,panel(ds,f),args.seed):
            if a=="random10":
                require((target/"run.json").exists(),target)
            meta,_=train_one(*params,reference_ids=refs)
            require(meta["batch_sha256"]==ref["batch_sha256"],target)
