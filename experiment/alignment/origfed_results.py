"""Compare original weak-pairing schedules and initializations with the repartitioned G arm."""
import argparse
from collections import defaultdict
from itertools import product
from statistics import mean
import time

from experiment.alignment.origfed_train import ROOT, PANELS, SEEDS, tasks, panel
from experiment.alignment.budget_results import aggregate
from experiment.alignment.warm_results import overhead, calibration
from experiment.order.train import require, read
from experiment.submission.common import read_csv, write_csv, digest
from msl.evaluation.csv import validate_formal_csv


def process(ds,f,tables,index):
    verified = panel(ds,f)
    base,_,dest,_,stamp = verified
    discovery = read(dest/"discovery.json")
    tables["discovery"].append(dict(dataset=ds,fold=f,ari=discovery["ari"],
        clusters=discovery["count"],partition=stamp["hashes"]["partition.json"],
        fingerprint=discovery["fingerprint_sha256"]))
    runs = {}
    for s,policy,folder,ref,params in tasks(ds,f,verified,SEEDS):
        target,spec = params[4:6]
        old = read(folder/"run.json")
        meta = read(target/"run.json")
        require(all(meta[k]==v for k,v in {**spec,**ref}.items()) and
                all(meta[k]==old[k] for k in ("torch","gpu","device")),target)
        trace = read_csv(folder/"rounds.csv")
        cal = calibration(ds,f,s,base)
        cost = overhead(stamp["groups"].values(),*cal)
        require(cost["joint_examples"]==2*sum(cal[0].values()),ds)
        for init,path,m in (("local",folder,old),("fed",target,meta)):
            arm = init+"_"+policy
            keys = dict(dataset=ds,fold=f,seed=s,arm=arm)
            require(m["curve_sha256"]==digest(path/"curve.csv"),path)
            curve = validate_formal_csv(path/"curve.csv")
            for row in curve:
                tables["curves"].append(dict(**keys,**row))
            run = dict(**keys,accuracy_pct=100*float(curve[-1]["accuracy"]),
                       macro_f1_pct=100*float(curve[-1]["macro_f1"]),
                       seconds=float(trace[-1]["cumulative_s"])+(cost["extra_s"] if init=="fed" else 0),
                       mib=float(trace[-1]["cumulative_bytes"])/2**20+(cost["extra_mib"] if init=="fed" else 0),
                       matched_rows=ref["matched_rows"],seen_pct=ref["seen_pct"],
                       curve_sha256=m["curve_sha256"],source=str(path))
            tables["runs"].append(run)
            runs[s,arm] = run
    for s in SEEDS:
        b = runs[s,"fed_cycle"]
        for arm in ("local_cycle","fed_shuffle","local_shuffle","new_G"):
            a = index[ds,f,s] if arm=="new_G" else runs[s,arm]
            tables["pairs"].append(dict(dataset=ds,fold=f,seed=s,reference=arm,
                accuracy_pp=b["accuracy_pct"]-float(a["accuracy_pct"]),
                macro_f1_pp=b["macro_f1_pct"]-float(a["macro_f1_pct"]),
                saved_s=float(a["seconds"])-b["seconds"],extra_mib=b["mib"]-float(a["mib"])))


def paired(rows):
    return dict(n=len(rows),wins=sum(r["accuracy_pp"]>0 for r in rows),
        ties=sum(r["accuracy_pp"]==0 for r in rows),
        **{k:mean(r[k] for r in rows) for k in ("accuracy_pp","macro_f1_pp","saved_s","extra_mib")})


def main(wait):
    tables = defaultdict(list)
    index = {(r["dataset"],int(r["fold"]),int(r["seed"])):r for r in
             read_csv(ROOT.parent.parent/"experiment/alignment/results/factor/runs.csv") if r["arm"]=="G"}
    pending = [(ds,f) for ds,n in PANELS.items() for f in range(n)]
    end = time.monotonic()+wait
    while pending:
        for ds,f in pending:
            if all((ROOT/ds/f"fold_{f}/seed_{s}/{a}/run.json").exists()
                   for s,a in product(SEEDS,("cycle","shuffle"))):
                process(ds,f,tables,index)
                print("Verified",ds,f,flush=True)
                pending.remove((ds,f))
                break
        else:
            require(time.monotonic()<end,pending)
            time.sleep(5)
    tables["summary"] = aggregate(tables["runs"],("dataset","arm"),lambda rows:
        {k:mean(r[k] for r in rows) for k in ("accuracy_pct","macro_f1_pct","seconds","mib")})
    tables["contrasts"] = aggregate(tables["pairs"],("dataset","reference"),paired)
    for name,rows in tables.items():
        write_csv(ROOT/"tables"/(name+".csv"),rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--wait",type=int,default=0)
    main(p.parse_args().wait)
