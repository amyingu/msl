"""Verify per-fold experiment files and reconstruct descriptive results (stdlib)."""
import argparse
from collections import Counter
import csv
from itertools import combinations,product
import json
from pathlib import Path
from statistics import mean

FOLDS = dict(dsads=4,kuhar=5,pam_type_ag=1,pam_place_ag=1,pam_type=1,pam_place=1,
             uci_har=1,mhealth=1,iemocap=1)
SEEDS = (101,202,303)
NOISE = dict(dsads=["gyro+mag"],kuhar=["gyro"],pam_type_ag=["gyro"],uci_har=["gyro"],
             mhealth=["gyro+mag+ecg","ecg"],iemocap=["audio+video","video"])
TOTALS = dict(dsads=9120,kuhar=8979,uci_har=2947,mhealth=1553,iemocap=1241)


def check(ok, context):
    if not ok:
        raise ValueError(context)


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(path, items):
    with path.open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=items[0],lineterminator="\n")
        w.writeheader()
        w.writerows(items)


def read_run(path,meta,keys,kind):
    data = rows(path)
    expected = set(product(keys,SEEDS))
    check(len(data)==len(expected),path)
    result = {}
    for row in data:
        idx = (row[kind],int(row["seed"]))
        check(idx in expected and idx not in result,(path,idx))
        check(row["view"]==meta["view"] and int(row["fold"])==meta["fold"],path)
        check(int(row["n"])==meta["test"] and 0<=int(row["correct"])<=int(row["n"]),path)
        check(abs(int(row["correct"])/int(row["n"])-float(row["accuracy"]))<1e-10,path)
        check(0<=float(row["macro_f1"])<=1,path)
        result[idx] = row
    return result


def read_view(root,view,nfolds):
    held,values,shuffled = set(),{},{}
    total = 0
    audits = []
    for f in range(nfolds):
        path = root/"verified"/f"{view}_{f}.csv"
        meta = json.loads(path.with_suffix(".json").read_text())
        check(meta["view"]==view and meta["fold"]==f and meta["rounds"]==200 and
              meta["seeds"]==list(SEEDS),path)
        check(held.isdisjoint(meta["holdout"]),path)
        held.update(meta["holdout"])
        for side in ("train","test"):
            check(sum(meta[side+"_counts"])==meta[side] and min(meta[side+"_counts"])>0,path)
        total += meta["test"]
        names = meta["modalities"]
        tags = meta["discovery"]["assignments"]
        check(len(tags)==10*len(names) and len(set(tags))==meta["discovery"]["groups"],path)
        exact = len(set(tags))==len(names) and all(
            len(set(tags[i:i+10]))==1 for i in range(0,len(tags),10))
        check(exact==(meta["discovery"]["ari"]==1),path)
        if f:
            check(names==audits[0]["modalities"],path)
        keys = ["+".join(parts) for size in range(1,len(names)+1) for parts in combinations(names,size)]
        raw = read_run(path,meta,keys,"inputs")
        values.update({(f,*key):r for key,r in raw.items()})
        if view in NOISE:
            noise = read_run(root/"shuffled"/path.name,meta,NOISE[view],"shuffled")
            shuffled.update({(f,*key):r for key,r in noise.items()})
        audits.append(meta)
    check(total==TOTALS.get(view,1918) and len({m["sha256"] for m in audits})==1,view)
    if nfolds>1:
        check(all(m["train"]+m["test"]==total for m in audits),view)
        check(len(held)==(8 if view=="dsads" else 79),view)
    return names,keys,values,shuffled,audits


def report(root):
    summary,details,folds,controls = [],[],[],[]
    count = Counter()
    for v,n in FOLDS.items():
        names,keys,results,noise,audits = read_view(root,v,n)
        count.update(runs=len(results),shuffled=len(noise))
        full = keys[-1]
        def score(key, field="accuracy", data=results, fs=range(n)):
            return mean(float(data[i,key,s][field])*100 for i in fs for s in SEEDS)
        top = max(names,key=score)
        gain = score(full)-score(top)
        best = max(keys,key=score)
        exact = sum(m["discovery"]["ari"]==1.0 for m in audits)
        wins = 0
        for i in range(n):
            def fold(k):
                return score(k,fs=[i])
            strongest = max(names,key=fold)
            wins += int(fold(full)>fold(strongest))
            folds.append(dict(view=v,fold=i,n=audits[i]["test"],strongest_single=strongest,
                              single=fold(strongest),full=fold(full),gap_pp=fold(full)-fold(strongest),
                              discovery_ari=audits[i]["discovery"]["ari"]))
        summary.append(dict(view=v,folds=n,exact_partitions=exact,single=top,single_acc=score(top),
                            full_acc=score(full),gap_pp=gain,fold_wins_vs_fold_best=wins,
                            best_inputs=best,best_acc=score(best),full_macro_f1=score(full,"macro_f1")))
        for key in keys:
            details.append(dict(view=v,inputs=key,accuracy=score(key),macro_f1=score(key,"macro_f1")))
        for key in NOISE.get(v,[]):
            baseline = score(key,data=noise)
            controls.append(dict(view=v,shuffled=key,shuffled_accuracy=baseline,
                                 full=score(full),gap_pp=score(full)-baseline))
    print(dict(count))
    check(count=={"runs":276,"shuffled":45},dict(count))
    for name,data in (("summary",summary),("all_inputs",details),("folds",folds),("controls",controls)):
        write(root/(name+".csv"),data)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("outputs/cn-pilot"))
    report(parser.parse_args().root)
