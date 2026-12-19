"""Build the ISODATA paper's panels from raw CSVs without training or running CUDA."""
from collections import Counter
from itertools import product
from pathlib import Path
import json

from experiment.submission.common import DATA, METHODS, ROOT, PILOT, SOURCE, read_csv, write_csv, digest
from .participation import DEFAULT, SEEDS, MULTIPLIERS, ROUNDS
from msl.split_learning.scheduling import RandomScheduler, FixedBudgetGroupRoundRobinScheduler

EMO = Path("outputs/iemocap-v1")
EV = Path("paper/core/evidence")
SOURCES = {}
FIELDS = ("accuracy", "macro_f1", "weighted_f1")
MODELS = ("random", "fedavg_lf", "cool_inspired", "mu_splitfed", "isodata")


def check(ok, info):
    if not ok:
        raise ValueError(info)


def close(a, b, info):
    check(abs(float(a)-float(b)) < 1e-7, (info, a, b))


def source(path, expected=None):
    path = Path(path)
    if path not in SOURCES:
        SOURCES[path] = digest(path)
    check(expected is None or SOURCES[path] == expected, path)
    return path


def read(path):
    return read_csv(source(path))


def curve(path, count=200):
    data = read(path)
    check([int(r["round"]) for r in data] == list(range(0,count+1,10)), path)
    check(all(0 <= float(r[k]) <= 1 for r in data for k in FIELDS), path)
    return data


def write(name, rows):
    write_csv(EV/(name+".csv"),rows)


def training():
    panel = []
    index = {}
    existing = {(r["dataset"], r["method"],int(r["seed"])):r for r in read("paper/evidence/runs.csv")}
    datasets = read("paper/evidence/datasets.csv")
    for r in datasets:
        check(int(r["shared_people"])==0 and r["train_coverage_once_per_modality"]=="True",r["dataset"])
        for k in ("tensors","partition","client_map","manifest"):
            if r[k+"_path"]:
                source(r[k+"_path"],r[k+"_sha256"])
    write("datasets",datasets)
    for d,m,s in product((*DATA,"iemocap"),MODELS,SEEDS):
        path = (EMO if d=="iemocap" else ROOT)/f"training/M1/{d}/{m}/seed_{s}.csv"
        ref = existing[d,m,s]
        check(ref["source"]==str(path),path)
        raw = curve(source(path,ref["sha256"]))
        if m=="cool_inspired":
            source(path.with_suffix(".json"))
        for k in FIELDS:
            close(ref[k],100*float(raw[-1][k]),path)
        index[d,m,s] = raw
        panel.extend(dict(dataset=d,method=m,seed=s,**row,source=str(path)) for row in raw)
    write("curves",panel)
    return index


def costs(index):
    refs = {(r["dataset"],r["method"],int(r["seed"])):r for r in read(ROOT/"tables/paired_results.csv")}
    points, totals = [], []
    for d,s in product(DATA,SEEDS):
        truth = {v["client_id"]:int(v["true_modality_id"]) for v in read(SOURCE/d/"formal_modality.csv")}
        groups = {v["client_id"]:int(v["pred_cluster"]) for v in read(SOURCE/d/"discovery/assignments.csv")
                  if v["method"]=="isodata"}
        q = len(set(groups.values()))
        for m in (*METHODS,"isodata"):
            ref = refs[d,m,s]
            check(ref["world_hash"]==refs[d,"msl",s]["world_hash"],"mismatched worlds")
            stem = ROOT/f"timing/{d}/{s}"
            path = stem/f"{m}_curve.csv"
            rows = curve(path)
            trained = "isodata" if m in ("csfl_g","msl") else m
            for p,obs in zip(rows,index[d,trained,s],strict=True):
                for k in FIELDS:
                    close(p[k],obs[k],path)
                points.append(dict(dataset=d,method=m,seed=s,**p))
            events = read(stem/f"{m}.csv")
            check(len(events)==200,path)
            sampler = (FixedBudgetGroupRoundRobinScheduler(groups,q,s)
                       if trained in ("isodata","mu_splitfed") else RandomScheduler(sorted(truth),q,s))
            seconds = float(ref["init_s"])
            payload = int(ref["init_up"])+int(ref["init_down"])
            close(seconds,rows[0]["cumulative_s"],path)
            close(payload/1e6,rows[0]["payload_MB"],path)
            coverage = 0
            for t,e in enumerate(events,1):
                ids = e["selected"].split()
                check(int(e["round"])==t and len(set(ids))==len(ids)==q,(path,t))
                if m!="cool_inspired":
                    check(ids==sampler.sample_round(),(path,t,ids))
                full = int(len({truth[c] for c in ids})==q)
                check(full==int(e["coverage"]), (path,t,full))
                coverage += full
                secs = sum(float(e[k]) for k in ("select_s","search_s","coordinate_s",
                                                  "device_network_s","server_s","sync_s"))
                close(secs,e["round_s"],(path,t))
                seconds += secs
                payload += sum(float(e[k]) for k in ("up_bytes","down_bytes","d2d_bytes"))
                close(seconds,e["cumulative_s"],(path,t))
                close(payload,e["cumulative_bytes"],(path,t))
                if t%10 == 0:
                    close(seconds,rows[t//10]["cumulative_s"],(path,t))
                    close(payload/1e6,rows[t//10]["payload_MB"],(path,t))
            close(seconds,ref["cold_s"],path)
            close(payload/1e6,ref["payload_MB"],path)
            close(coverage/2,ref["coverage_pct"],path)
            for a in (75,80,85):
                hit = next((r for r in rows if float(r["accuracy"])>=a/100),None)
                key = f"hit{a}_s"
                if hit:
                    close(hit["cumulative_s"],ref[key],key)
                else:
                    check(not ref[key],key)
            totals.append(ref)
    write("cost_points",points)
    write("costs",totals)


def controls(index):
    data = []
    for d,s,mode,enc in product(DATA,SEEDS,("uniform","grouped"),("frozen","trainable")):
        path = PILOT/f"ablations/encoder/M1/{d}/{mode}/{enc}/seed_{s}.csv"
        raw = curve(path)
        if (mode,enc)==("grouped","trainable"):
            for x,y in zip(raw,index[d,"isodata",s],strict=True):
                for k in FIELDS:
                    close(x[k],y[k],path)
        data.extend(dict(dataset=d,seed=s,sampling=mode,encoder=enc,**r,source=str(path)) for r in raw)
    write("controls",data)


def participation(root):
    replay = read(EV/"schedule_uci.csv")
    check(len(replay)==len(MULTIPLIERS)*len(SEEDS)*ROUNDS,"missing UCI schedule")
    rows = []
    for ckpt in (SOURCE/"uci_har/encoders").glob("*.pt"):
        source(ckpt)
    for m,s in product(MULTIPLIERS,SEEDS):
        path = root/f"M{m}/uci_har/isodata/seed_{s}.csv"
        raw = curve(path,ROUNDS)
        meta = json.loads(source(path.with_suffix(".json")).read_text())
        check((meta["dataset"],meta["method"],meta["multiplier"],meta["seed"],meta["device"],
               meta["server_updates"],meta["sha256"])==("uci_har","isodata",m,s,"cpu",60,SOURCES[path]),path)
        check(meta["syncs"]==list(range(10,61,10)),path)
        blocks = [r for r in replay if int(r["multiplier"])==m and int(r["seed"])==s]
        check([r["selected"].split() for r in blocks]==meta["selections"],path)
        counts = Counter(c for ids in meta["selections"] for c in ids)
        check(len(counts)==20 and set(counts.values())=={6*m},path)
        for p in raw:
            t = int(p["round"])
            rows.append(dict(dataset="uci_har",multiplier=m,seed=s,**p,source=str(path),
                             updates=t*m*2,device_network_s=sum(float(r["device_network_s"]) for r in blocks[:t]),
                             d2d_bytes=sum(int(r["d2d_bytes"]) for r in blocks[:t])))
    write("participation",rows)


def main():
    index = training()
    costs(index)
    controls(index)
    participation(DEFAULT)
    for name in ("intact_clock_check", "calibration_sensitivity"):
        write(name,read(ROOT/f"tables/{name}.csv"))
    write("panel_inputs", [dict(source=p,sha256=h) for p,h in sorted(SOURCES.items())])
    print("Verified 60 main, 36 control and 9 participation curves; 63 timing replays.")


if __name__ == "__main__":
    main()
