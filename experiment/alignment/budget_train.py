"""Train only if the independently discovered groups support the archived plan."""
import argparse
from pathlib import Path
import os
import time

from experiment.alignment.budget_prepare import ROOT, ALIGNED, BUDGETS
from experiment.alignment.prepare import load_panel
from experiment.alignment.sampling_train import control, train_one
from experiment.alignment.reference_train import context, clusters
from experiment.order.train import PANELS, read, require
from experiment.submission.common import digest
from msl.protocol import SEEDS, DATASETS


def validate(ds, fold):
    base = ALIGNED / ds / f"fold_{fold}"
    dest = ROOT / ds / f"fold_{fold}"
    groups,catalog = load_panel(base,ds,fold)
    meta = read(dest/"ready.json")
    require(meta["discovery"]==digest(base/"discovery.json"),dest)
    if meta["local_exact"] != len(groups):
        audit = read(dest/"audit/ready.json")
        require(audit["discovery"] == meta["discovery"] and audit["local_exact"] == len(groups), dest)
        for n in BUDGETS:
            key = str(n)
            r = audit["results"][key]
            require(r["groups"] == meta["results"][key]["groups"] and
                    r["fingerprint_sha256"] == digest(dest/f"audit/local_{n}"/ds/"fingerprint.csv"), dest)
            meta["results"][key].update(r)
        meta["local_exact"] = audit["local_exact"]
    if any(r["same"] for r in meta["results"].values()):
        require(meta["joint_exact"] == len(set(groups.values())), "FedAvg replay mismatch")
    for n in BUDGETS:
        entry = meta["results"][str(n)]
        out = dest/f"local_{n}"
        require(entry["same"]==(groups==entry["groups"]),out)
        require(read(dest/"ready.json")["results"][str(n)]["fingerprint_sha256"]==
                digest(out/ds/"fingerprint.csv"),out)
        if entry["same"]:
            require(entry["hashes"]=={c:digest(out/"encoders"/(c+".pt")) for c in groups},out)
    return base,dest,groups,catalog,meta


def specs(ds,f,base,dest,groups,catalog,meta,seeds,local):
    refs = {g:ids[0] for g,ids in clusters(groups).items()}
    for seed in seeds:
        folder,selected,ref,baseline = control(ds,f,seed,base,groups,catalog)
        for n in local:
            if not meta["results"][str(n)]["same"]:
                continue
            arm = f"local_{n}"
            enc = dest/arm/"encoders"
            spec = context(ds,f,seed,arm,refs,enc,digest(dest/"ready.json"),folder)
            target = dest/f"seed_{seed}"/arm
            yield n,seed,ref,target,spec,(base,selected,catalog,enc,target,spec,"cuda"),refs


def main(args):
    os.umask(0o077)
    DATASETS["pamap2"] = dict(DATASETS["pamap2"],host_inputs=True)
    for ds in args.dataset:
        for f in args.fold or range(PANELS[ds]):
            end = time.monotonic()+args.wait
            while not (ROOT/ds/f"fold_{f}/ready.json").exists():
                require(time.monotonic()<end,"missing preparation")
                time.sleep(5)
            panel = validate(ds,f)
            for _,_,ref,target,_,params,refs in specs(ds,f,*panel,args.seed,args.local):
                meta,_ = train_one(*params,reference_ids=refs)
                require(meta["batch_sha256"]==ref["batch_sha256"],target)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--dataset",choices=PANELS,nargs="+",default=list(PANELS))
    parser.add_argument("--fold",type=int,nargs="+")
    parser.add_argument("--seed",type=int,nargs="+",default=SEEDS,choices=SEEDS)
    parser.add_argument("--local",type=int,nargs="+",default=BUDGETS,choices=BUDGETS)
    parser.add_argument("--wait",type=int,default=0)
    main(parser.parse_args())
