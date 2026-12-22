"""Audit paired participation schedules, fixed-round costs and time to accuracy."""
import argparse
from collections import defaultdict
from itertools import product
from math import isclose
from statistics import mean
import time

from experiment.alignment.budget_results import aggregate
from experiment.alignment.participation_train import ROOT, specs, panel
from experiment.alignment.reference_targets import hit, summarize
from experiment.alignment.sampling_train import check, control
from experiment.alignment.warm_results import overhead, calibration, timeline
from experiment.order.train import PANELS, require
from experiment.submission.common import read_csv, write_csv
from msl.protocol import SEEDS

PAIRS = (("D","C"), ("B","E"))
METRICS = ("accuracy_pct","macro_f1_pct","seconds","mib","init_s","extra_mib","accuracy_20_pct")


def costs(inputs, params):
    _, _, _, _, meta, warm = inputs
    counts = params[0]
    costs = {"A": dict(extra_s=0., extra_mib=0., upload_mib=0., joint_examples=0, steps=0)}
    for a, rows in (("B", warm["arms"]["first10"]), ("C", warm["arms"]["random5"]),
                    ("D", meta["arms"]["full2"]), ("E", meta["arms"]["half8"])):
        # B shares its full-participation roster and tensor sizes with first10.
        cost = overhead(rows.values(), *params, random_full=True)
        cost["steps"] = sum(h["steps"] for r in rows.values() for h in r["history"])
        require(cost["joint_examples"] == (2 if a in "CD" else 4)*sum(counts.values()), a)
        costs[a] = cost
    for full, half in PAIRS:
        for k in ("steps","joint_examples","extra_mib"):
            require(costs[full][k] == costs[half][k], (full,half,k))
    return costs


def process(ds, fold, tables, archive):
    inputs = panel(ds, fold)
    base, groups, catalog, _, _, _ = inputs
    runs = {(s,a): (*check(path,spec), path)
            for s,a,_,path,spec,_,_ in specs(ds,fold,inputs,SEEDS)}
    for seed in SEEDS:
        folder, _, ref, baseline = control(ds, fold, seed, base, groups, catalog)
        runs[seed,"A"] = ref, baseline, folder
        times = timeline(folder)
        extra = costs(inputs, calibration(ds,fold,seed,base))
        keys = dict(dataset=ds, fold=fold, seed=seed)
        series = {}
        for a in "ABCDE":
            meta, curve, path = runs[seed,a]
            require(all(meta[k] == ref[k] for k in ("batch_sha256","matched_rows","device","torch","gpu")), path)
            points = series[a] = []
            for r in curve:
                t = int(r["round"])
                seconds, size = times[t]
                p = dict(round=t, accuracy_pct=100*float(r["accuracy"]),
                         macro_f1_pct=100*float(r["macro_f1"]),
                         seconds=seconds+extra[a]["extra_s"], mib=size/2**20+extra[a]["extra_mib"])
                points.append(p)
                tables["curves"].append(dict(**keys, arm=a, **p))
            require([r["round"] for r in points] == list(range(0,201,10)), path)
            row = dict(**keys, arm=a, **points[-1], **extra[a], init_s=points[0]["seconds"],
                       accuracy_20_pct=points[2]["accuracy_pct"], source=str(path),
                       curve_sha256=meta["curve_sha256"], batch_sha256=meta["batch_sha256"])
            if a in "ABC":
                old = archive[ds,fold,seed,{"A":"5+0","B":"random10","C":"random5"}[a]]
                require(old["curve_sha256"] == row["curve_sha256"] and all(
                    isclose(row[k], float(old[k]), abs_tol=1e-6) for k in METRICS), path)
            tables["runs"].append(row)
        for full, half in PAIRS:
            first, second = series[full], series[half]
            require(all(x["mib"]==y["mib"] for x,y in zip(first,second,strict=True)), keys)
            pair = dict(**keys, reference=full, arm=half)
            tables["pairs"].append(dict(**pair,
                accuracy_pp=second[-1]["accuracy_pct"]-first[-1]["accuracy_pct"],
                macro_f1_pp=second[-1]["macro_f1_pct"]-first[-1]["macro_f1_pct"],
                delta_s=second[-1]["seconds"]-first[-1]["seconds"],
                delta_mib=second[-1]["mib"]-first[-1]["mib"]))
            for threshold, streak in product((70,75,80),(1,2)):
                record = dict(**pair, target_pct=threshold, streak=streak)
                for name, seq in (("first",first),("fedavg",second)):
                    p = hit(seq, threshold, streak)
                    for k in ("round","mib","seconds"):
                        record[name+"_"+k] = p[k] if p else None
                tables["hits"].append(record)


def paired(rows):
    return dict(n=len(rows), wins=sum(r["accuracy_pp"]>0 for r in rows),
                ties=sum(r["accuracy_pp"]==0 for r in rows),
                **{k:mean(r[k] for r in rows) for k in ("accuracy_pp","macro_f1_pp","delta_s","delta_mib")})


def main(wait):
    tables = defaultdict(list)
    archive = {(r["dataset"],int(r["fold"]),int(r["seed"]),r["arm"]):r
               for r in read_csv(ROOT.parent/"warm-v1/tables/runs.csv")}
    pending = [(ds,f) for ds,n in PANELS.items() for f in range(n)]
    end = time.monotonic()+wait
    while pending:
        for ds,f in pending:
            if all((ROOT/ds/f"fold_{f}/seed_{s}/half8/run.json").exists() for s in SEEDS):
                process(ds,f,tables,archive)
                pending.remove((ds,f))
                print("Verified",ds,f,flush=True)
                break
        else:
            require(time.monotonic()<end,pending)
            time.sleep(5)
    tables["summary"] = aggregate(tables["runs"], ("dataset","arm"),
        lambda rows: {k:mean(r[k] for r in rows) for k in METRICS})
    fields = ("dataset","reference","arm")
    tables["comparison"] = aggregate(tables["pairs"], fields, paired)
    tables["folds"] = aggregate(tables["pairs"], fields+("fold",), paired)
    tables["targets"] = aggregate(tables["hits"], fields+("target_pct","streak"), summarize)
    for name,rows in tables.items():
        write_csv(ROOT/"tables"/f"{name}.csv",rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait", type=int, default=0)
    main(parser.parse_args().wait)
