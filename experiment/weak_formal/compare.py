"""Compare verified original-partition weak-pairing runs on matched physical worlds."""
from collections import defaultdict
from contextlib import ExitStack
from math import isclose
from pathlib import Path
from statistics import mean,stdev
from zipfile import ZipFile

from experiment.alignment.budget_results import aggregate
from experiment.alignment.origfed_prepare import original
from experiment.order import plan
from experiment.order.train import PANELS,read,require,selection,validate
from experiment.submission.common import digest,read_csv,write_csv
from experiment.weak_formal.discovery import OUT
from experiment.weak_formal.replay import OUT as RAW,CYCLE
from msl.evaluation.csv import validate_formal_csv
from msl.protocol import SEEDS

ARCHIVES = {"pamap2":"ISODATA-submission","dsads":"HAR","cremad":"CREMA-D","cycle":"order-cycle"}
METHODS = ("random","fedavg_lf","cool_inspired","mu_splitfed","csfl_g","cycle")
CONTROLS = ("msl","cycle_local","cycle_greedy")


def verified(z,path):
    prefix = {"ISODATA-submission":"ISODATA-submission/reproduction/records",
              "order-cycle":"order"}.get(z[0],z[0])
    require(z[1].read("MSL-"+prefix+"/"+str(path))==path.read_bytes(),path)


def timeline(trace,init,volume):
    require(len(trace)==200,"round count")
    times = [(init,volume)]
    for i,r in enumerate(trace,1):
        init += float(r["round_s"])
        volume += sum(float(r[k]) for k in ("up_bytes","down_bytes","d2d_bytes"))
        require(int(r["round"])==i and isclose(init,float(r["cumulative_s"]),abs_tol=1e-6)
                and volume==float(r["cumulative_bytes"]),i)
        times.append((init,volume))
    return times


def process(ds,f,s,groups,archives,index,tables):
    keys = dict(dataset=ds,fold=f,seed=s)
    root = plan.paths(ds,f)[0]
    info,_,_,_ = plan.inputs(ds,f,s)
    folder = CYCLE/ds/f"fold_{f}"/f"seed_{s}"/"cycle"
    selected,sig = selection(folder,ds,f,s,"cycle",groups)
    require(read(folder/"plan.json")["world_hash"]==info["world_hash"],folder)
    validate(folder,dict(dataset=ds,fold=f,seed=s,policy="cycle",selection_sha256=sig,
                         weights_sha256=digest(folder.parent.parent/"weights.json"),
                         plan_sha256=digest(folder/"plan.json")))
    series = {}
    for method in METHODS+CONTROLS:
        cyclic = method.startswith("cycle")
        source = "isodata" if method in ("msl","csfl_g") else method
        curve = folder/"curve.csv" if cyclic else root/"training/M1"/ds/source/f"seed_{s}.csv"
        z = archives["cycle" if cyclic else ds]
        verified(z,curve)
        metrics = validate_formal_csv(curve)
        if cyclic:
            path = folder/"rounds.csv"
            verified(z,path)
            trace = read_csv(path)
            init,volume = info["init_s"],info["init_up"]+info["init_down"]
            if method!="cycle":
                path = RAW/ds/f"fold_{f}"/str(s)/("isodata.csv" if method=="cycle_local" else "csfl_g.csv")
                trace = [dict(a,**b) for a,b in zip(trace,read_csv(path),strict=True)]
        else:
            path = root/"timing"/ds/str(s)/(method+".csv")
            verified(z,path)
            trace = read_csv(path)
            stamp = index[ds,f,s,method]
            require(stamp["world_hash"]==info["world_hash"] and
                    isclose(float(stamp["accuracy"]),100*float(metrics[-1]["accuracy"])),path)
            init = float(stamp["init_s"])
            volume = float(stamp["init_up"])+float(stamp["init_down"])
            require(isclose(float(stamp["cold_s"]),float(trace[-1]["cumulative_s"])),path)
        times = timeline(trace,init,volume)
        require(all(len(set(r["selected"].split()))==len(set(groups.values())) for r in trace),path)
        points = series[method] = []
        for m in metrics:
            t = int(m["round"])
            sec,size = times[t]
            p = dict(round=t,accuracy=100*float(m["accuracy"]),f1=100*float(m["macro_f1"]),
                     seconds=sec,mb=size/1e6)
            points.append(p)
            tables["curves"].append(dict(**keys,method=method,**p))
        tables["sources"].append(dict(**keys,method=method,curve=str(curve),sha256=digest(curve),
            timing=str(path),timing_sha256=digest(path),world=info["world_hash"]))
        tables["traffic"].append(dict(**keys,method=method,init_s=init,init_mb=volume/1e6,
            d2d_mb=sum(float(r["d2d_bytes"]) for r in trace)/1e6,
            up_mb=sum(float(r["up_bytes"]) for r in trace)/1e6,
            down_mb=sum(float(r["down_bytes"]) for r in trace)/1e6))
    target = 70 if ds=="cremad" else 80
    limit = min(series[m][-1]["seconds"] for m in METHODS)
    for method,points in series.items():
        eligible = [p for p in points if p["seconds"]<=limit]
        require(eligible,(keys,method))
        budget = eligible[-1]
        hit = next((p for p in points if p["accuracy"]>=target),None)
        tables["runs"].append(dict(**keys,method=method,**points[-1],
            last5=mean(p["accuracy"] for p in points[-5:]),deadline=limit,
            budget_round=budget["round"],budget_acc=budget["accuracy"],
            target=target,hit_round=hit["round"] if hit else None,hit_s=hit["seconds"] if hit else None))
        ours = series["cycle"][-1]
        tables["pairs"].append(dict(**keys,method=method,accuracy_pp=ours["accuracy"]-points[-1]["accuracy"],
            f1_pp=ours["f1"]-points[-1]["f1"],saved_s=points[-1]["seconds"]-ours["seconds"]))


def summary(data):
    fields = ("accuracy","f1","seconds","mb","budget_acc","budget_round","last5")
    hits = [r["hit_s"] for r in data if r["hit_s"] is not None]
    return dict(n=len(data),**{k:mean(r[k] for r in data) for k in fields},
                target=data[0]["target"],hits=len(hits),hit_s=mean(hits) if hits else None)


def main():
    tables = defaultdict(list)
    index = {}
    with ExitStack() as stack:
        archives = {k:(v,stack.enter_context(ZipFile(f"outputs/MSL-{v}.zip"))) for k,v in ARCHIVES.items()}
        for ds,n in PANELS.items():
            path = (Path("outputs/submission-v1/tables/main_54.csv") if ds=="pamap2" else
                    Path("outputs")/("har-v1" if ds=="dsads" else "crema-v1")/"tables/timing_runs.csv")
            for r in read_csv(path):
                if r["dataset"]==ds:
                    index[ds,int(r.get("fold",0)),int(r["seed"]),r["method"]] = r
            for f in range(n):
                _,groups,_ = original(ds,f)
                for s in SEEDS:
                    process(ds,f,s,groups,archives,index,tables)
                print("Verified",ds,f,flush=True)
    fields = ("dataset","method")
    tables["folds"] = aggregate(tables["runs"],fields+("fold",),summary)
    tables["summary"] = aggregate(tables["runs"],fields,summary)
    for r in tables["summary"]:
        ds,m = r["dataset"],r["method"]
        def select(rows):
            return [x for x in rows if x["dataset"]==ds and x["method"]==m]
        samples = select(tables["runs"] if ds=="pamap2" else tables["folds"])
        for k in ("accuracy","f1","seconds","mb","budget_acc"):
            r[k+"_sd"] = stdev(x[k] for x in samples)
        pairs = select(tables["pairs"])
        for k in ("accuracy_pp","saved_s"):
            r[k+"_wins"] = sum(x[k]>0 for x in pairs)
            r[k+"_ties"] = sum(x[k]==0 for x in pairs)
    require(len(tables["runs"])==270,"incomplete")
    for name,rows in tables.items():
        write_csv(OUT/(name+".csv"),rows)


if __name__=="__main__":
    main()
