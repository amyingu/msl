"""Paired system contrasts, with a same-batch permutation check for B."""
import argparse
from collections import defaultdict
from itertools import product
from math import isclose
from pathlib import Path
from statistics import mean
import time

from experiment.alignment.factor_train import ROOT, PANELS, SEEDS, tasks, panel
from experiment.alignment.budget_results import aggregate
from experiment.alignment.sampling_train import control, check
from experiment.alignment.reference_train import context
from experiment.alignment.warm_results import calibration, overhead
from experiment.order.train import read, require
from experiment.submission.common import digest, read_csv, write_csv
from msl.evaluation.csv import validate_formal_csv

CONTRASTS = {"alignment":"AB CE DF GH", "schedule":"AC BE DG FH",
             "initialization":"AD BF CG EH", "same_batch":"PB"}


def differences(rows):
    for factor,pairs in CONTRASTS.items():
        for pair in pairs.split():
            a,b = (rows[k] for k in pair)
            yield dict(factor=factor,pair=pair,accuracy_pp=b["accuracy_pct"]-a["accuracy_pct"],
                       f1_pp=b["macro_f1_pct"]-a["macro_f1_pct"],saved_s=a["seconds"]-b["seconds"],
                       extra_mib=b["mib"]-a["mib"])


def process(ds,f,tables,old,prior):
    verified = panel(ds,f)
    base,_,groups,catalog,warm,manifest = verified
    for s in SEEDS:
        keys = dict(dataset=ds,fold=f,seed=s)
        paths = {}
        clock = {}
        cost = overhead(manifest["arms"]["random5"].values(), *calibration(ds,f,s,base))
        for a,plan,original,ref,refs,params in tasks(ds,f,s,verified):
            orig = {"D":"A","G":"C","F":"B"}[a]
            target,spec = params[4:6]
            meta = read(target/"run.json")
            require(all(meta[k]==v for k,v in spec.items()),target)
            require(meta["matched_rows"]==ref["matched_rows"],target)
            if a=="F":
                require(meta["batch_sha256"]==ref["batch_sha256"],target)
                paths["P"] = original.parent/"permuted"
                perm = read(paths["P"]/"run.json")
                require(perm["batch_sha256"]==ref["batch_sha256"] and perm["matched_rows"]==0
                        and perm["plan_sha256"]==ref["plan_sha256"],paths["P"])
            else:
                require(meta["seen_pct"]==ref["seen_pct"] and
                        ref["discovery_sha256"]==digest(base/"discovery.json"),target)
            paths[a],paths[orig] = target,original
            r = old[ds,f,s,ref["policy"],ref["mode"]]
            require(digest(original/"run.json")==r["run_sha256"] and
                    digest(plan/"rounds.csv")==r["rounds_sha256"],original)
            rounds = read_csv(plan/"rounds.csv")
            init = read_csv(base/f"seed_{s}"/"shuffle"/"rounds.csv")[0]
            size = int(init["init_bytes"])-(0 if a=="F" else int(init["catalog_bytes"]))
            size += sum(float(x[k]) for x in rounds for k in ("up_bytes","down_bytes","d2d_bytes"))
            clock[orig] = float(r["cold_s"]),size/2**20
            clock[a] = float(r["cold_s"])+cost["extra_s"],size/2**20+cost["extra_mib"]
        clock["P"] = clock["B"]
        folder,_,_,_ = control(ds,f,s,base,groups,catalog)
        paths["E"] = folder
        paths["H"] = warm/f"seed_{s}/random5"
        check(paths["H"],context(ds,f,s,"random5",refs,warm/"random5/encoders",
                                 digest(warm/"ready.json"),folder))
        for a,arm in (("E","A"),("H","C")):
            r = prior[ds,f,s,arm]
            require(r["curve_sha256"]==digest(paths[a]/"curve.csv") and
                    r["batch_sha256"]==read(paths[a]/"run.json")["batch_sha256"],a)
            clock[a] = float(r["seconds"]),float(r["mib"])
        require(isclose(clock["H"][0]-clock["E"][0],cost["extra_s"]),keys)
        rows = {}
        initial = {}
        for a in "ABCDEFGHP":
            path = paths[a]
            m = read(path/"run.json")
            require(all(m[k]==ref[k] for k in ("dataset","fold","seed","device","gpu","torch"))
                    and m["curve_sha256"]==digest(path/"curve.csv"),path)
            curve = validate_formal_csv(path/"curve.csv")
            init = a in "DFGH"
            require(initial.setdefault(init,curve[0])==curve[0],path)
            sec,mib = clock[a]
            rows[a] = dict(**keys,arm=a,accuracy_pct=100*float(curve[-1]["accuracy"]),
                macro_f1_pct=100*float(curve[-1]["macro_f1"]),seconds=sec,mib=mib,
                matched_rows=m["matched_rows"],source=str(path),curve_sha256=m["curve_sha256"])
            tables["runs"].append(rows[a])
            tables["curves"].extend(dict(**keys,arm=a,**p) for p in curve)
        tables["pairs"].extend(dict(**keys,**r) for r in differences(rows))


def summary(data):
    return dict(n=len(data),wins=sum(r["accuracy_pp"]>0 for r in data),
        ties=sum(r["accuracy_pp"]==0 for r in data),
        **{k:mean(r[k] for r in data) for k in ("accuracy_pp","f1_pp","saved_s","extra_mib")})


def main(wait):
    tables = defaultdict(list)
    old = {(r["dataset"],int(r["fold"]),int(r["seed"]),r["policy"],r["arm"]):r
           for r in read_csv(ROOT.parent/"alignment-v1/tables/runs.csv")}
    prior = {(r["dataset"],int(r["fold"]),int(r["seed"]),r["arm"]):r
             for r in read_csv(ROOT.parent/"participation-v1/tables/runs.csv")}
    pending = [(ds,f) for ds,n in PANELS.items() for f in range(n)]
    deadline = time.monotonic()+wait
    while pending:
        for ds,f in pending:
            if all((ROOT/ds/f"fold_{f}/seed_{s}/{a}/run.json").exists()
                   for s,a in product(SEEDS,"DFG")):
                process(ds,f,tables,old,prior)
                print("Verified",ds,f,flush=True)
                pending.remove((ds,f))
                break
        else:
            require(time.monotonic()<deadline,pending)
            time.sleep(10)
    tables["summary"] = aggregate(tables["runs"],("dataset","arm"),
        lambda rows:{k:mean(r[k] for r in rows) for k in ("accuracy_pct","macro_f1_pct","seconds","mib")})
    tables["contrasts"] = aggregate(tables["pairs"],("dataset","factor","pair"),summary)
    for name,rows in tables.items():
        write_csv(ROOT/"tables"/(name+".csv"),rows)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait",type=int,default=0)
    main(parser.parse_args().wait)
