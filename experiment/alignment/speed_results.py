"""Compare calibrated fast-first rosters with balanced random participation."""
import argparse
from statistics import mean
from experiment.alignment.speed_prepare import MIX
from collections import defaultdict
from itertools import product
from math import isclose

from experiment.alignment.speed_train import inputs, ROOT, panel, PANELS, SEEDS
from experiment.alignment.reference_train import context
from experiment.alignment.warm_results import overhead, timeline
from experiment.alignment.budget_results import aggregate
from experiment.alignment.reference_targets import hit, summarize
from experiment.alignment.sampling_train import check
from experiment.submission.common import digest, read_csv, write_csv
from experiment.order.train import require


def waiting(groups, cpu):
    # Pure compute idle time, starting all selected clients together.
    total = 0
    for i in range(4):
        durations = [cpu[c] for r in groups.values() for c in r["history"][i]["ids"]]
        total += max(durations)*len(durations)-sum(durations)
    return total


def process(ds,f,tables,old,mix=False):
    verified = panel(ds,f)
    warm, manifest = verified[-2:]
    for s in SEEDS:
        params,refs,ref,folder,cal,meta = inputs(ds,f,s,verified)
        times = timeline(folder)
        spec = context(ds,f,s,"random5",refs,warm/"random5/encoders",digest(warm/"ready.json"),folder)
        keys = dict(dataset=ds,fold=f,seed=s)
        curves = []
        pair = []
        sources = [
            ("random5",warm/f"seed_{s}/random5",spec,manifest["arms"]["random5"]),
            ("speed5",params[4],params[5],meta["groups"])]
        if mix:
            new, _, _, _, _, info = inputs(ds,f,s,verified,True)
            require(info["world"]==meta["world"],keys)
            sources.append(("mix5",new[4],new[5],info["groups"]))
        for arm,path,expected,groups in sources:
            run,curve = check(path,expected)
            require(all(run[k]==ref[k] for k in ("device","torch","gpu","batch_sha256")),path)
            cost = overhead(groups.values(),*cal)
            points = []
            for p in curve:
                t = int(p["round"])
                sec,size = times[t]
                point = dict(round=t,seconds=sec+cost["extra_s"],mib=size/2**20+cost["extra_mib"],
                             accuracy_pct=100*float(p["accuracy"]),macro_f1_pct=100*float(p["macro_f1"]))
                points.append(point)
                tables["curves"].append(dict(**keys,arm=arm,**point))
            require([p["round"] for p in points]==list(range(0,201,10)),path)
            curves.append(points)
            row = dict(**keys,arm=arm,**points[-1],**cost,init_s=points[0]["seconds"],
                       steps=sum(h["steps"] for r in groups.values() for h in r["history"]),
                       idle_client_s=waiting(groups,cal[1]),source=str(path),
                       batch_sha256=run["batch_sha256"],curve_sha256=run["curve_sha256"])
            if arm=="random5" or (mix and arm=="speed5"):
                archived = old[ds,f,s,arm]
                require(row["curve_sha256"]==archived["curve_sha256"] and all(
                    isclose(row[k],float(archived[k])) for k in ("seconds","mib","accuracy_pct")),path)
            tables["runs"].append(row)
            pair.append(row)
        b = pair[-1]
        for i,a in enumerate(pair[:-1]):
            if mix:
                keys = dict(keys,reference=a["arm"])
            require(all(a[k]==b[k] for k in ("joint_examples","steps","mib","extra_mib","batch_sha256")),keys)
            tables["pairs"].append(dict(**keys,accuracy_pp=b["accuracy_pct"]-a["accuracy_pct"],
                f1_pp=b["macro_f1_pct"]-a["macro_f1_pct"],saved_s=a["seconds"]-b["seconds"]))
            for target,streak in product((70,75,80),(1,2)):
                row = dict(**keys,target_pct=target,streak=streak)
                for name,series in zip(("first","fedavg"),(curves[i],curves[-1])):
                    point = hit(series,target,streak)
                    for k in ("round","seconds","mib"):
                        row[name+"_"+k] = point[k] if point else None
                tables["hits"].append(row)


def main(mix=False):
    tables = defaultdict(list)
    old = {(r["dataset"],int(r["fold"]),int(r["seed"]),"random5"):r
           for r in read_csv(ROOT.parent/"participation-v1/tables/runs.csv") if r["arm"]=="C"}
    if mix:
        old.update({(r["dataset"],int(r["fold"]),int(r["seed"]),"speed5"):r
                    for r in read_csv(ROOT/"tables/runs.csv") if r["arm"]=="speed5"})
    for ds,n in PANELS.items():
        for f in range(n):
            process(ds,f,tables,old,mix)
            print("Verified",ds,f,flush=True)
    metrics = ("accuracy_pct","macro_f1_pct","seconds","init_s","idle_client_s","mib")
    tables["summary"] = aggregate(tables["runs"],("dataset","arm"),
        lambda rows: {k:mean(r[k] for r in rows) for k in metrics})
    tables["targets"] = aggregate(tables["hits"],("dataset","target_pct","streak")+(("reference",) if mix else ()),summarize)
    for name,rows in tables.items():
        write_csv((MIX if mix else ROOT)/"tables"/f"{name}.csv",rows)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mix", action="store_true")
    main(parser.parse_args().mix)
