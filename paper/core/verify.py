"""Reconstruct the ISODATA paper's table rows from aggregate CSVs (stdlib only)."""
from collections import defaultdict, Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import mean, stdev
import argparse
import csv
import json
import math

ROOT = Path(__file__).resolve().parent
EV = ROOT / "evidence"
GEN = ROOT / "generated"
SENSORS = ("uci_har", "mhealth", "pamap2")
DATA = (*SENSORS, "iemocap")
SEEDS = ("101", "202", "303")
MODELS = ("random", "fedavg_lf", "cool_inspired", "mu_splitfed", "isodata")
POLICIES = (*MODELS[:4], "csfl_g", "msl", "isodata")
NAME = dict(uci_har="UCI-HAR", mhealth="MHEALTH", pamap2="PAMAP2", iemocap="IEMOCAP (S5)",
            random="RandomSL", fedavg_lf="FedAvg-LF", cool_inspired="COOL-inspired",
            mu_splitfed="MU-SplitFed", csfl_g="CSFL-G", msl="MSL", isodata="MSL (local)")
METRICS = ("accuracy","macro_f1","weighted_f1")


def require(value, context):
    if not value:
        raise ValueError(context)


def close(a,b,context):
    require(math.isclose(float(a),float(b),abs_tol=1e-8,rel_tol=1e-10),(context,a,b))


def records(name):
    with (EV/f"{name}.csv").open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def group(rows, *keys):
    output = defaultdict(list)
    for r in rows:
        output[tuple(r[k] for k in keys)].append(r)
    return dict(output)


def single(rows,*keys):
    return {k:r for k,(r,) in group(rows,*keys).items()}


def curves(name,keys,rounds=200):
    data = group(records(name), *keys)
    for key, trace in data.items():
        require([int(p["round"]) for p in trace]==list(range(0,rounds+1,10)),(name,key))
        require(all(0<=float(p[k])<=1 for p in trace for k in METRICS),(name,key,"metrics"))
        for k in ("cumulative_s","payload_MB","device_network_s"):
            if k in trace[0]:
                require(all(float(a[k])<float(b[k]) for a,b in zip(trace,trace[1:])),(name,key,k))
    return data


def avg(records,k):
    return mean(float(r[k]) for r in records)


def fmt(x):
    return f"{x:.2f}"


def pm(values):
    return "$"+fmt(mean(values))+r"\pm"+fmt(stdev(values))+"$"


def hit(trace,target):
    return next((p for p in trace if float(p["accuracy"])>=target),None)


def classification(tables):
    datasets = records("datasets")
    require(tuple(r["dataset"] for r in datasets)==DATA,"dataset order")
    require(all(r["shared_people"]=="0" and r["train_coverage_once_per_modality"]=="True"
                for r in datasets),"subject separation")
    tables["datasets"]=[[NAME[r["dataset"]],r["classes"],r["modalities"],r["clients"],
                         r["train"],r["test"]] for r in datasets]
    runs = curves("curves",("dataset","method","seed"))
    require(set(runs)==set(product(DATA,MODELS,SEEDS)), "fixed panel")
    result = []
    for m in MODELS:
        line = [NAME[m] if m!="isodata" else "MSL / CSFL-G"]
        for d in DATA:
            for k in METRICS[:2]:
                means = {method:[100*float(runs[d,method,s][-1][k]) for s in SEEDS] for method in MODELS}
                cell = pm(means[m])
                if mean(means[m]) == max(map(mean,means.values())):
                    cell = cell.replace("$"+fmt(mean(means[m])),r"$\mathbf{"+fmt(mean(means[m]))+"}",1)
                line.append(cell)
        result.append(line)
    tables["fixed"]=result
    return runs


def timing(tables,runs):
    by = ("dataset","method","seed")
    points = curves("cost_points",by)
    totals = single(records("costs"),*by)
    alt = single(records("calibration_sensitivity"),*by)
    require(set(points)==set(totals)==set(alt)==set(product(SENSORS,POLICIES,SEEDS)),"timing grid")
    for (d,m,s),trace in points.items():
        rec = totals[d,m,s]
        model = "isodata" if m in ("csfl_g","msl") else m
        for a,b in zip(trace,runs[d,model,s]):
            for k in METRICS:
                close(a[k],b[k],(d,m,s,k))
        require(rec["world_hash"]==totals[d,"msl",s]["world_hash"],"physical world")
        if m in ("msl", "csfl_g", "isodata", "mu_splitfed", "cool_inspired"):
            close(rec["coverage_pct"],100,"full coverage")
        for k in METRICS:
            close(rec[k],100*float(trace[-1][k]),"endpoint")
        close(rec["payload_MB"],sum(float(rec[k]) for k in ("up_MB","down_MB","d2d_MB")),"traffic")
        close(rec["cold_s"],trace[-1]["cumulative_s"],"end")
        close(rec["init_s"],trace[0]["cumulative_s"],"startup")
        close(rec["cold_s"],alt[d,m,s]["original_s"],"sensitivity control")
        close(rec["payload_MB"],trace[-1]["payload_MB"],"bytes")
        for a in (75,80,85):
            crossed = hit(trace,a/100)
            if crossed is not None:
                close(rec[f"hit{a}_s"],crossed["cumulative_s"],"threshold")
                close(rec[f"hit{a}_round"],crossed["round"],"threshold round")
            else:
                require(not rec[f"hit{a}_s"] and not rec[f"hit{a}_round"],"unexpected crossing")
        deadline=float(totals[d,"isodata",s]["cold_s"])
        last = next(p for p in reversed(trace) if float(p["cumulative_s"])<=deadline)
        close(rec["budget100_accuracy"],100*float(last["accuracy"]),"common deadline")
        close(rec["budget100_round"],last["round"],"deadline round")
    lines = []
    for m in POLICIES:
        line = [NAME[m]]
        for d in SENSORS:
            block = [totals[d,m,s] for s in SEEDS]
            for a in (75,80,85):
                key = f"hit{a}_s"
                n=sum(bool(r[key]) for r in block)
                line.append(fmt(avg(block,key)/60) if n==3 else f"({n}/3)")
            line += [fmt(avg(block,"cold_s")/60),fmt(avg(block,"payload_MB")/1000)]
        lines.append(line)
    tables["time"]=lines
    tables["deadline"]=[[NAME[m]]+[fmt(avg([totals[d,m,s] for s in SEEDS],"budget100_accuracy"))
                                    for d in SENSORS] for m in POLICIES[:-1]]
    for d,coverage in zip(SENSORS,("56.00","12.00","24.33")):
        require(fmt(avg([totals[d,"random",s] for s in SEEDS],"coverage_pct"))==coverage,
                "uniform sampling coverage")
        for table,k in ((totals,"cold_s"),(alt,"alternative_s")):
            times = {m:avg([table[d,m,s] for s in SEEDS],k) for m in POLICIES}
            print(d,k,"MSL vs local reduction",fmt(100*(1-times["msl"]/times["isodata"])),
                  "fastest",min(times,key=times.get))
    return totals


def discovery(tables):
    by = single(records("discovery"),"method","dataset")
    names = ("kmeans_true_k","kmeans_sil","ward_sil","gmm_bic","isodata_adjacent","isodata")
    require(set(by)==set(product(names,DATA)),"discovery grid")
    lines=[]
    for m in names:
        line=[by[m,DATA[0]]["label"]]
        for d in DATA:
            r = by[m,d]
            require(r["split_sha256"]==by["isodata",d]["split_sha256"],"unmatched client partition")
            c=int(r["classes"])
            require(int(r["dimensions"])==(c-1 if m=="isodata_adjacent" else c*(c-1)//2), "fingerprint")
            line.append(f"{r['predicted_k']}/{float(r['ari']):.3f}")
        lines.append(line)
    tables["discovery"]=lines
    trials = records("discovery_stress")
    counts = Counter()
    require(len(trials)==225,"discovery trials")
    blocks = group(trials,"dataset","scenario","seed")
    require(set(blocks)==set(product(SENSORS,("baseline","quarter","imbalance","dir1","dir0.1"),
                                     ("42","43","44"))),"discovery scenarios")
    for key,block in blocks.items():
        require({r["method"] for r in block}==set(names)-{"isodata_adjacent"},key)
        require(len({(r["split_sha256"],r["missing_clients"]) for r in block})==1,key)
        require((int(block[0]["missing_clients"])>0)==key[1].startswith("dir"),key)
        if int(block[0]["missing_clients"])>0:
            require(all(r["status"]=="missing_classes" and not r["ari"] for r in block),key)
            counts["missing"]+=1
        else:
            matched=[r for r in block if r["method"] in ("isodata","ward_sil","kmeans_sil")]
            require(all(r["status"]=="ok" and r["assignment_sha256"] for r in matched),key)
            require(len({(r["assignment_sha256"],r["exact"],r["predicted_k"]) for r in matched})==1,key)
            require((matched[0]["exact"]=="0")==(key[:2]==("mhealth","quarter")),key)
            if key[1:] == ("baseline","42"):
                for r in matched:
                    ref = by[r["method"],key[0]]
                    for field in ("assignment_sha256","split_sha256"):
                        require(ref[field]==r[field],key)
            counts["complete"]+=1
            counts["exact"]+=int(matched[0]["exact"])
    require(counts==dict(complete=27,exact=24,missing=18),counts)


def controls(tables,runs):
    controls = curves("controls",("dataset","sampling","encoder","seed"))
    require(len(controls)==36,"controls")
    lines,paired=[],Counter()
    for d in SENSORS:
        line=[NAME[d]]
        hits={}
        for mode in ("uniform","grouped"):
            for enc in ("frozen","trainable"):
                histories=[controls[d,mode,enc,s] for s in SEEDS]
                line.append(fmt(100*mean(float(t[-1]["accuracy"]) for t in histories)))
                if enc=="trainable":
                    hits[mode]=[int(hit(t,.8)["round"]) for t in histories]
                    line.append(fmt(mean(hits[mode])))
            if mode=="grouped":
                for s in SEEDS:
                    for a,b in zip(controls[d,mode,"trainable",s],runs[d,"isodata",s]):
                        for k in METRICS:
                            close(a[k],b[k],(d,s,"control"))
        for a,b in zip(hits["uniform"],hits["grouped"]):
            paired["earlier" if b<a else "tie" if b==a else "later"]+=1
        lines.append(line)
    require(paired==dict(earlier=8,tie=1),paired)
    tables["controls"]=lines


def scheduling(tables,totals):
    data=group(records("schedule_runs"),"dataset","multiplier","scene","policy")
    scenes = ("default","cpu_1","cpu_2","radius_0","radius_8","bw_0.54","bw_1.08")
    expected = set()
    for d in SENSORS:
        for m,scene in [("1","default"), *product(("2",),scenes)]:
            policies = ["isodata","csfl_r","csfl_g","fixed_cut","msl"]
            if scene=="default":
                policies.append("slow_first")
            if m=="1":
                policies.append("exhaustive")
            expected.update((d,m,scene,p) for p in policies)
    require(set(data)==expected,"schedule scenarios")
    for (d,r,scene,policy),items in data.items():
        require(sorted(x["seed"] for x in items)==list(SEEDS) and
                all(int(x["rounds"])==200 for x in items),"schedule runs")
        if scene=="default":
            require(all(x["world_hash"]==totals[d,"msl",x["seed"]]["world_hash"] for x in items),
                    "schedule environment")
    lines=[]
    for d,r in product(SENSORS,("1","2")):
        def block(m):
            return data[d,r,"default",m]
        line=[NAME[d],block("msl")[0]["participants"]]
        for m in ("isodata","csfl_r","csfl_g","slow_first","fixed_cut","msl","exhaustive"):
            line.append("--" if r=="2" and m=="exhaustive" else fmt(avg(block(m),"device_network_s")))
        line += [fmt(avg(block("msl"),"search_s")),fmt(avg(block("msl"),"d2d_bytes")/1e9)]
        lines.append(line)
    tables["schedule"]=lines
    summaries = single(records("schedule_summary"),"dataset","multiplier","scene","reference")
    require(set(summaries)=={k for k in expected if k[-1] in ("isodata","csfl_g")},"schedule summary")
    for r in summaries.values():
        key=(r["dataset"],r["multiplier"],r["scene"])
        for with_search,field in ((False,"saving_pct"),(True,"saving_with_search_pct")):
            def elapsed(m):
                block=data[key+(m,)]
                return avg(block,"device_network_s")+(avg(block,"search_s") if with_search else 0)
            close(r[field],100*(1-elapsed("msl")/elapsed(r["reference"])),"search-inclusive savings")


def participation(tables):
    trials=curves("participation",("multiplier","seed"),60)
    trace=group(records("schedule_uci"),"multiplier","seed")
    require(len(trials)==len(trace)==9,"participation cases")
    lines=[]
    for m in range(1,4):
        line=[str(10*m)+r"\%",str(2*m)]
        for s in SEEDS:
            block=trace[str(m),s]
            require([int(x["round"]) for x in block]==list(range(1,61)),s)
            counts=Counter()
            for x in block:
                ids=x["selected"].split()
                require(len(ids)==len(set(ids))==2*m,"participants per round")
                counts.update(ids)
            require(counts=={f"client_{j:03d}":6*m for j in range(20)},"rotation frequency")
            for p in trials[str(m),s]:
                t=int(p["round"])
                close(p["updates"],m*2*t,"local updates")
                for k in ("device_network_s","d2d_bytes"):
                    close(p[k],sum(float(x[k]) for x in block[:t]),"matched participation costs")
        for t in (60,60//m):
            block=[trials[str(m),s][t//10] for s in SEEDS]
            line += [str(t),pm([100*float(p["accuracy"]) for p in block]),
                     fmt(avg(block,"device_network_s")),fmt(avg(block,"d2d_bytes")/1e9)]
        lines.append(line)
    tables["participation"]=lines


def hashes():
    paths={}
    for panel in ("discovery","schedule","panel"):
        for item in records(panel+"_inputs"):
            path=Path(item["source"])
            require(not path.is_absolute() and ".." not in path.parts,path)
            require(paths.setdefault(path,item["sha256"])==item["sha256"],path)
    return paths


def raw_metrics(root):
    """Compare independent files in the release to the bundled panels."""
    paths = hashes()
    schedules = group(records("schedule_uci"),"multiplier","seed")
    modalities = {r["dataset"]:r["modality_names"].split("|") for r in records("datasets")}
    seen = set()
    for panel,n in (("curves",60),("controls",36),("participation",9)):
        runs = group(records(panel),"source")
        require(len(runs)==n,(panel,"source count"))
        for (filename,),items in runs.items():
            path=Path(filename)
            require(path in paths and path not in seen and path.suffix==".csv",path)
            seen.add(path)
            require(sha256((root/path).read_bytes()).hexdigest()==paths[path],path)
            with (root/path).open(encoding="utf-8-sig",newline="") as stream:
                raw=list(csv.DictReader(stream))
            fields=("round",*METRICS)
            require(raw==[{k:r[k] for k in fields} for r in items],path)
            if items[0].get("method")=="cool_inspired":
                meta=path.with_suffix(".json")
                require(meta in paths and sha256((root/meta).read_bytes()).hexdigest()==paths[meta],meta)
                audit=json.loads((root/meta).read_text())
                d,s=items[0]["dataset"],items[0]["seed"]
                require((audit["dataset"],str(audit["seed"]))==(d,s),meta)
                quotas=dict.fromkeys(modalities[d],1)
                require(len(audit["rounds"])==200 and audit["budget"]==len(quotas),meta)
                for t,r in enumerate(audit["rounds"],1):
                    require(r["round"]==t and r["quotas"]==quotas and
                            len(set(r["selected"]))==len(quotas),(meta,t))
            if panel=="participation":
                meta=path.with_suffix(".json")
                require(meta in paths and sha256((root/meta).read_bytes()).hexdigest()==paths[meta],meta)
                audit=json.loads((root/meta).read_text())
                key=(items[0]["multiplier"],items[0]["seed"])
                require((str(audit["multiplier"]),str(audit["seed"]))==key,meta)
                require(audit["device"]=="cpu" and audit["sha256"]==paths[path] and
                        audit["server_updates"]==60 and audit["syncs"]==list(range(10,61,10)),meta)
                require(audit["selections"]==[x["selected"].split() for x in schedules[key]],meta)
    print("Matched 105 original metric files, 2,400 COOL-inspired quotas and 540 participant lists.")


def event_path(dataset, method, seed):
    return Path("outputs/submission-v1/timing") / dataset / seed / (method+".csv")


def raw_clocks(root):
    """Rebuild time and byte totals using only the 63 round logs in the release."""
    paths = hashes()
    traces = curves("cost_points",("dataset","method","seed"))
    totals = single(records("costs"),"dataset","method","seed")
    for key,points in traces.items():
        path = event_path(*key)
        require(path in paths and sha256((root/path).read_bytes()).hexdigest()==paths[path],path)
        with (root/path).open(encoding="utf-8-sig",newline="") as stream:
            events = list(csv.DictReader(stream))
        require(len(events)==200,path)
        summary = totals[key]
        seconds = float(summary["init_s"])
        payload = int(summary["init_up"])+int(summary["init_down"])
        coverage = 0
        close(payload/1e6,points[0]["payload_MB"],"initial traffic")
        for i,event in enumerate(events,1):
            require(int(event["round"])==i,(path,i))
            duration = sum(float(event[k+"_s"]) for k in
                           ("select","search","coordinate","device_network","server","sync"))
            close(duration,event["round_s"],(path,i,"duration"))
            seconds += duration
            payload += sum(float(event[k+"_bytes"]) for k in ("up","down","d2d"))
            coverage += int(event["coverage"])
            close(seconds,event["cumulative_s"],(path,i,"time"))
            close(payload,event["cumulative_bytes"],(path,i,"traffic"))
            if i%10==0:
                close(seconds,points[i//10]["cumulative_s"],(path,i,"checkpoint"))
                close(payload/1e6,points[i//10]["payload_MB"],(path,i,"checkpoint traffic"))
        close(coverage/2,summary["coverage_pct"],(path,"coverage"))
    print("Matched 63 simulation logs, 12,600 round times and payloads.")


def verify(repo=None, write=False):
    tables={}
    runs=classification(tables)
    totals=timing(tables,runs)
    discovery(tables)
    controls(tables,runs)
    scheduling(tables,totals)
    participation(tables)
    for name,lines in tables.items():
        path=GEN/(name+".tex")
        expected="".join(" & ".join(fields)+r" \\"+"\n" for fields in lines)
        if write:
            path.write_text(expected)
        require(path.read_text()==expected,path)
    paths=hashes()
    print("Checked",len(tables),"tables, 60 training trajectories, 36 controls and 9 CPU runs.")
    bundled = ROOT/"reproduction"/"records"
    if bundled.is_dir():
        raw_metrics(bundled)
        raw_clocks(bundled)
    if repo:
        raw_metrics(repo)
        raw_clocks(repo)
        for path,h in paths.items():
            digest=sha256()
            with (repo/path).open("rb") as f:
                for buf in iter(lambda:f.read(1<<20),b""):
                    digest.update(buf)
            require(digest.hexdigest()==h,path)
        print("Verified",len(paths),"local source hashes.")
    else:
        print("Indexed",len(paths),"local source hashes.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path)
    p.add_argument("--write",action="store_true",help="Regenerate tables from the audited panels.")
    args=p.parse_args()
    verify(args.repo,args.write)
