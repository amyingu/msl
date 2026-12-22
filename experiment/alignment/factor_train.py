"""Complete the alignment x scheduling x initialization panel on identical shards."""
import argparse
import gc
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from experiment.alignment.audit_original import ARCHIVE, inspect, replay
from experiment.alignment.train import schedule
from experiment.alignment.warm_train import panel, clusters, context
from experiment.alignment.sampling_train import prepared, train_one
from experiment.har.discover import guard
from experiment.order.train import LIMITS, PANELS, read, require, selection
from experiment.submission.common import digest
from msl.evaluation.csv import validate_formal_csv
from msl.protocol import DATASETS, SEEDS
from msl.run import write_json
from msl.split_learning.runner import train_formal

ROOT = Path("outputs/factor-v1")


def tasks(ds,f,s,verified):
    base,_,groups,catalog,warm,_ = verified
    refs = {g:ids[0] for g,ids in clusters(groups).items()}
    enc = warm/"random5"/"encoders"
    for a,policy in (("D","shuffle"),("G","cycle"),("F","shuffle")):
        sub = Path(f"seed_{s}")/policy
        if a=="F":
            plan,selected = schedule(base,ds,f,s,policy,groups,catalog)
            old = plan/"aligned"
        else:
            plan = ARCHIVE/ds/f"fold_{f}"/sub
            selected,_ = selection(plan,ds,f,s,policy,groups)
            old = base/sub/"label_only"
        ref = read(old/"run.json")
        require(ref["plan_sha256"]==digest(plan/"plan.json") and
                ref["curve_sha256"]==digest(old/"curve.csv"),old)
        spec = context(ds,f,s,"random5",refs,enc,digest(warm/"ready.json"),old)
        spec.update(arm=a, sampler="random" if a=="F" else "label_only")
        target = ROOT/ds/f"fold_{f}"/f"seed_{s}"/a
        yield a,plan,old,ref,refs,(base,selected,catalog,enc,target,spec,"cuda")


def weak(params,refs,clients,labels,ref):
    base,selected,_,enc,target,spec,request = params
    ds,s = spec["dataset"],spec["seed"]
    target.mkdir(parents=True,exist_ok=True)
    path = target/"curve.csv"
    if not (target/"run.json").exists():
        fraction,minimum = (.165,4700) if ds=="pamap2" else LIMITS[ds]
        device = guard(request,fraction=fraction,min_mib=minimum)
        print("Train",ds,s,spec["arm"],flush=True)
        with TemporaryDirectory(dir=target) as tmp:
            source = prepared(Path(tmp)/"source",base,ds,enc)
            curve = train_formal(ds,"isodata",s,source,Path(tmp)/"results",request,
                                 rounds=200,selection_plan=selected,reference_ids=refs)
            validate_formal_csv(curve)
            shutil.copyfile(curve,path)
        gc.collect()
        torch.cuda.empty_cache()
        matched,seen = replay(clients,labels,selected,s)
        require((matched,seen)==(ref["matched_rows"],ref["seen_pct"]),target)
        write_json(target/"run.json",dict(**spec,matched_rows=matched,seen_pct=seen,
                   curve_sha256=digest(path),device=str(device),gpu=torch.cuda.get_device_name(),
                   torch=str(torch.__version__)))
        print("Done",ds,s,spec["arm"],flush=True)
    meta = read(target/"run.json")
    require(all(meta[k]==v for k,v in spec.items()) and meta["curve_sha256"]==digest(path),target)


if __name__=="__main__":
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",choices=PANELS,required=True)
    p.add_argument("--seed",type=int,nargs="+",choices=SEEDS,default=SEEDS)
    args=p.parse_args()
    ds=args.dataset
    DATASETS["pamap2"]=dict(DATASETS["pamap2"],host_inputs=True)
    for f in range(PANELS[ds]):
        verified = panel(ds,f)
        clients,labels,_,_ = inspect(verified[0]/"preparation"/ds,verified[2])
        for s in args.seed:
            for a,plan,old,ref,refs,params in tasks(ds,f,s,verified):
                if a=="F":
                    meta,_ = train_one(*params,reference_ids=refs)
                    require(meta["batch_sha256"]==ref["batch_sha256"],old)
                else:
                    weak(params,refs,clients,labels,ref)
