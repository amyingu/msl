"""Original-partition weak pairing with frozen round-robin and cycle plans."""
import argparse
import os
import time

from experiment.alignment.origfed_prepare import ROOT, ARCHIVE, original, clusters, schedule
from experiment.alignment.factor_train import weak, inspect, context
from experiment.order.train import selection, validate, read, require, PANELS
from experiment.submission.common import digest, read_csv
from msl.protocol import DATASETS, SEEDS


def panel(ds,f):
    source,groups,hashes = original(ds,f)
    dest = ROOT/ds/f"fold_{f}"
    stamp = read(dest/"ready.json")
    discovery = read(dest/"discovery.json")
    require(stamp["hashes"]==hashes and stamp["discovery"]==digest(dest/"discovery.json")
            and discovery["groups"]==groups and discovery["fingerprint_sha256"]==
            digest(dest/ds/"fingerprint.csv"),dest)
    refs = {}
    for g,ids in clusters(groups).items():
        refs[g] = ids[0]
        report = stamp["groups"][str(g)]
        require(report["sha256"]==digest(dest/"encoders"/(ids[0]+".pt")) and
                [h["ids"] for h in report["history"]]==schedule(ids,ds,f,g,True),dest)
        for c in ids[1:]:
            require((dest/"encoders"/(c+".pt")).samefile(source/ds/"encoders"/(c+".pt")),c)
    return source.parent,groups,dest,refs,stamp


def tasks(ds,f,verified,seeds):
    base,groups,dest,refs,_ = verified
    archive = ARCHIVE/ds/f"fold_{f}"
    index = {(int(r["seed"]),r["policy"]):r
             for r in read_csv(ROOT.parent/"alignment-v1/tables/runs.csv")
             if r["dataset"]==ds and int(r["fold"])==f and r["arm"]=="original"}
    for s in seeds:
        for policy in ("cycle","shuffle"):
            sub = f"seed_{s}/{policy}"
            folder = archive/sub
            selected,sig = selection(folder,ds,f,s,policy,groups)
            validate(folder,dict(dataset=ds,fold=f,seed=s,policy=policy,selection_sha256=sig,
                                 plan_sha256=digest(folder/"plan.json"),
                                 weights_sha256=digest(archive/"weights.json")))
            r = index[s,policy]
            require(r["run_sha256"]==digest(folder/"run.json") and
                    r["rounds_sha256"]==digest(folder/"rounds.csv"),folder)
            ref = dict(matched_rows=int(r["matched_rows"]),seen_pct=float(r["seen_pct"]))
            enc = dest/"encoders"
            spec = context(ds,f,s,"random5",refs,enc,digest(dest/"ready.json"),folder)
            spec.update(arm=policy,sampler="label_only")
            yield s,policy,folder,ref,(base,selected,None,enc,dest/sub,spec,"cuda")


if __name__=="__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("--dataset",choices=PANELS,required=True)
    p.add_argument("--seed",type=int,nargs="+",choices=SEEDS,default=SEEDS)
    args = p.parse_args()
    ds = args.dataset
    DATASETS["pamap2"]=dict(DATASETS["pamap2"],host_inputs=True)
    for f in range(PANELS[ds]):
        end=time.monotonic()+5400
        while not (ROOT/ds/f"fold_{f}/ready.json").exists():
            require(time.monotonic()<end,ds)
            time.sleep(5)
        verified = panel(ds,f)
        clients,labels,_,_ = inspect(verified[0]/"preparation"/ds,verified[1])
        for s,policy,folder,ref,params in tasks(ds,f,verified,args.seed):
            weak(params,verified[3],clients,labels,ref)
