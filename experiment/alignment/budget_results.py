"""Paired results with fixed downstream traces and total pretraining budgets."""
import argparse
import time
from collections import defaultdict
from itertools import product
from statistics import mean

from experiment.alignment.budget_prepare import ROOT, REF, BUDGETS
from experiment.alignment.budget_train import validate, specs
from experiment.alignment.reference_targets import hit, extra, summarize
from experiment.alignment.sampling_train import check, control
from experiment.order.train import PANELS, require, read
from experiment.submission.common import digest, read_csv, write_csv
from msl.protocol import SEEDS


def ready(ds,f):
    dest = ROOT / ds / f"fold_{f}"
    if not (dest/"ready.json").exists():
        return False
    meta = read(dest/"ready.json")
    return all((dest/f"seed_{s}/local_{n}/run.json").exists()
               for n,s in product(BUDGETS,SEEDS) if meta["results"][str(n)]["same"])


def panel_tables(ds,f,tables):
    panel = validate(ds,f)
    base,dest,groups,catalog,meta = panel
    active = []
    for n in BUDGETS:
        r = meta["results"][str(n)]
        tables["discovery"].append(dict(dataset=ds,fold=f,local=n,clusters=r["count"],ari=r["ari"],
            exact=r["same"],local_replay_matches=meta["local_exact"],fed_replay_matches=meta["joint_exact"]))
        if r["same"]:
            active.append(n)
    new = {}
    for n,s,ref,target,spec,_,_ in specs(ds,f,*panel,SEEDS,active):
        new[s,n] = check(target,spec)
    prior = REF/ds/f"fold_{f}"
    prep = read(prior/"fedavg/preparation.json")
    for seed in SEEDS:
        folder,_,ref,baseline = control(ds,f,seed,base,groups,catalog)
        schedule = read_csv(folder/"rounds.csv")
        before = prior/f"seed_{seed}/fedavg"
        old,oldcurve = check(before,dict(control_sha256=digest(folder/"run.json"),
                                        preparation_sha256=digest(prior/"fedavg/preparation.json")))
        cost = {0:dict(bytes=0,seconds=0.)}
        full = extra(ds,f,seed,base,prep,schedule,prefixes=cost)
        cost[5] = dict(bytes=full["extra_bytes"],seconds=full["extra_s"])
        times = [(float(schedule[0]["init_s"]),int(schedule[0]["init_bytes"]))]
        times.extend((float(r["cumulative_s"]),int(float(r["cumulative_bytes"]))) for r in schedule)
        reference = None
        for n,j,(info,curve) in [(5,0,(ref,baseline)),(5,5,(old,oldcurve))]+[
                (i,5-i,new[seed,i]) for i in active]:
            require(all(info[k]==ref[k] for k in ("batch_sha256","matched_rows","torch","gpu")),ds)
            keys = dict(dataset=ds,fold=f,seed=seed,arm=f"{n}+{j}")
            points = []
            for r in curve:
                t = int(r["round"])
                sec,volume = times[t]
                point = dict(round=t,accuracy_pct=100*float(r["accuracy"]),macro_f1_pct=100*float(r["macro_f1"]),
                             seconds=sec+cost[j]["seconds"],mib=(volume+cost[j]["bytes"])/2**20)
                points.append(point)
                tables["curves"].append(dict(**keys,**point))
            if reference is None:
                reference = points
            tables["runs"].append(dict(**keys,**points[-1],accuracy_20_pct=points[2]["accuracy_pct"],
                accuracy_pp=points[-1]["accuracy_pct"]-reference[-1]["accuracy_pct"],
                macro_f1_pp=points[-1]["macro_f1_pct"]-reference[-1]["macro_f1_pct"],
                extra_s=cost[j]["seconds"],extra_mib=cost[j]["bytes"]/2**20,
                curve_sha256=info["curve_sha256"],batch_sha256=info["batch_sha256"]))
            for threshold,streak in product((70,75,80),(1,2)):
                record = dict(**keys,target_pct=threshold,streak=streak)
                for label,series in (("first",reference),("fedavg",points)):
                    p = hit(series,threshold,streak)
                    for k in ("round","mib","seconds"):
                        record[label+"_"+k] = p[k] if p else None
                tables["hits"].append(record)


def aggregate(rows,fields,fn):
    grouped = defaultdict(list)
    for r in rows:
        grouped[tuple(r[k] for k in fields)].append(r)
    return [dict(**dict(zip(fields,key)),**fn(data)) for key,data in sorted(grouped.items())]


def summary(rows):
    fields = ("accuracy_pct","macro_f1_pct","accuracy_pp","macro_f1_pp","accuracy_20_pct",
              "extra_s","extra_mib","seconds","mib")
    return dict(n=len(rows),wins=sum(r["accuracy_pp"]>0 for r in rows),
                ties=sum(r["accuracy_pp"]==0 for r in rows),
                **{k:mean(r[k] for r in rows) for k in fields})


def main(wait):
    deadline = time.monotonic()+wait
    tables = defaultdict(list)
    pending = [(ds,f) for ds,count in PANELS.items() for f in range(count)]
    while pending:
        for ds,f in pending:
            if ready(ds,f):
                panel_tables(ds,f,tables)
                print("Verified",ds,f,flush=True)
                pending.remove((ds,f))
                break
        else:
            require(time.monotonic()<deadline,pending)
            time.sleep(10)
    tables["summary"] = aggregate(tables["runs"],("dataset","arm"),summary)
    tables["targets"] = aggregate(tables["hits"],("dataset","arm","target_pct","streak"),summarize)
    for name,rows in tables.items():
        write_csv(ROOT/"tables"/f"{name}.csv",rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--wait",type=int,default=0)
    main(p.parse_args().wait)
