"""Single-stream retraining, late fusion and counterfactual test-time controls."""
import argparse
from collections import defaultdict
from statistics import mean
import time

import numpy as np
import torch
from sklearn.metrics import f1_score

from experiment.alignment.budget_results import aggregate
from experiment.alignment.probe_train import ROOT, ARCHIVE, PANELS, SEEDS
from experiment.order.train import read, require
from experiment.submission.common import digest, write_csv
from msl.evaluation.csv import validate_formal_csv
from msl.models.server import Stage3Server

REPEATS = 10


def permutation(y, rng, same):
    """Bijective same-class derangement or different-class reassignment."""
    blocks = [rng.permutation(np.flatnonzero(y==k)) for k in rng.permutation(np.unique(y))]
    p = np.arange(len(y))
    if same:
        for block in blocks:
            require(len(block)>1,"singleton class")
            p[block] = np.roll(block,rng.integers(1,len(block)))
    else:
        order = np.concatenate(blocks)
        size = max(map(len,blocks))
        require(2*size<=len(y),"no cross-label bijection")
        p[order] = np.roll(order,rng.integers(size,len(y)-size+1))
    require(np.all(p!=np.arange(len(y))) and np.all((y[p]==y)==same),"invalid perturbation")
    return p


def scores(y,pred):
    return dict(accuracy_pct=100*np.mean(y==pred),macro_f1_pct=100*f1_score(y,pred,average="macro"))


def averages(rows):
    return {k:mean(float(r[k]) for r in rows) for k in ("accuracy_pct","macro_f1_pct")}


def load(folder,archive):
    stamp = read(folder/"run.json")
    require(stamp["test"]==digest(folder/"test.pt") and stamp["curve"]==digest(folder/"curve.csv")
            and stamp["archive"]==digest(archive/"run.json"),folder)
    data = torch.load(folder/"test.pt",map_location="cpu",weights_only=True)
    y = data["labels"].numpy()
    actual = scores(y,data["logits"].argmax(1).numpy())
    last = validate_formal_csv(folder/"curve.csv")[-1]
    require(abs(actual["accuracy_pct"]-100*float(last["accuracy"]))<1e-7,folder)
    return data,actual


@torch.no_grad()
def process(ds,f,s,tables):
    sub = f"{ds}/fold_{f}/seed_{s}"
    base = ROOT/sub
    archive = ARCHIVE/sub/"cycle"
    require(digest(base/"joint/curve.csv")==digest(archive/"curve.csv"),base)
    data,full = load(base/"joint",archive)
    y = data["labels"].numpy()
    names = data["names"]
    x,gids = data["features"],data["gids"]
    server = Stage3Server(data["logits"].shape[1],0.,num_slots=len(names)).eval()
    server.load_state_dict(data["state"])
    mask = torch.ones(x.shape[:2],dtype=torch.bool)
    predict = lambda z: server.forward_projected(z,mask,gids).argmax(1).numpy()
    require(np.array_equal(predict(x),data["logits"].argmax(1).numpy()),base)
    keys = dict(dataset=ds,fold=f,seed=s)
    results = {"joint":full}
    probs = []
    for i,name in enumerate(names):
        mono,score = load(base/str(int(gids[i])),archive)
        require(mono["names"]==[name] and np.array_equal(y,mono["labels"].numpy()),name)
        results["single_"+name] = score
        probs.append(mono["logits"].softmax(1))
        mask[:,i] = False
        results["remove_"+name] = scores(y,predict(x))
        mask[:,i] = True
        for mode in ("within","across"):
            repeats = []
            for j in range(REPEATS):
                rng = np.random.default_rng([f,s,j,i])
                z = x.clone()
                z[:,i] = x[permutation(y,rng,mode=="within"),i]
                score = scores(y,predict(z))
                repeats.append(score)
                tables["permutations"].append(dict(**keys,mode=mode,stream=name,repeat=j,**score))
            results[mode+"_"+name] = averages(repeats)
    results["mean_prob"] = scores(y,torch.stack(probs).mean(0).argmax(1).numpy())
    for arm,result in results.items():
        tables["runs"].append(dict(**keys,arm=arm,**result,
            drop_pp=full["accuracy_pct"]-result["accuracy_pct"]))


def summarize(rows):
    return dict(n=len(rows),**averages(rows),drop_pp=mean(r["drop_pp"] for r in rows),
                joint_wins=sum(r["drop_pp"]>1e-9 for r in rows),
                ties=sum(abs(r["drop_pp"])<=1e-9 for r in rows))


def main(wait):
    pending = [(ds,f,s) for ds,n in PANELS.items() for f in range(n) for s in SEEDS]
    tables = defaultdict(list)
    deadline = time.monotonic()+wait
    while pending:
        for ds,f,s in pending:
            slots = 2 if ds=="cremad" else 3
            if all((ROOT/ds/f"fold_{f}/seed_{s}/{a}/run.json").exists()
                   for a in ["joint",*range(slots)]):
                process(ds,f,s,tables)
                pending.remove((ds,f,s))
                print("Checked",ds,f,s,flush=True)
                break
        else:
            require(time.monotonic()<deadline,pending)
            time.sleep(5)
    tables["summary"] = aggregate(tables["runs"],("dataset","arm"),summarize)
    tables["folds"] = aggregate(tables["runs"],("dataset","fold","arm"),summarize)
    for name,rows in tables.items():
        write_csv(ROOT/"tables"/(name+".csv"),rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--wait",type=int,default=0)
    main(p.parse_args().wait)
