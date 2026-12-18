"""Check the twelve printed tables from the bundled CSVs, optionally hash local inputs."""
from collections import Counter, defaultdict
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
EV = ROOT / "evidence"
SENSORS = ("uci_har", "mhealth", "pamap2")
ALL = (*SENSORS, "iemocap")
BASE = ("random", "fedavg_lf", "cool_inspired", "mu_splitfed")
SEEDS = ("101", "202", "303")
FOLDS = ("1", "2", "3", "4", "5")
LABELS = dict(uci_har="UCI-HAR", mhealth="MHEALTH", pamap2="PAMAP2", iemocap="IEMOCAP (S5)",
              random="RandomSL", fedavg_lf="FedAvg-LF", cool_inspired="COOL-inspired",
              mu_splitfed="MU-SplitFed", isodata="MSL-Base / CSFL-G", msl_robust="MSL-R",
              msl_cycle="MSL-C", csfl_g="CSFL-G", msl="MSL-Base", msl_fast="MSL-Stage")


def require(ok, hint):
    if not ok:
        raise ValueError(hint)


def rows(name):
    with (EV / (name+".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def lookup(data, **keys):
    return [r for r in data if all(r[k] == str(v) for k, v in keys.items())]


def number(x):
    return f"{x:.2f}"


def pm(vals):
    return "$" + number(mean(vals)) + r"\pm" + number(stdev(vals)) + "$"


def table(name, expected):
    lines = (ROOT/"generated"/(name+".tex")).read_text().splitlines()
    require(len(lines)==len(expected),name+" row count")
    if name in ("sensor_time", "fixed", "native"):
        for j, col in enumerate(zip(*expected)):
            if j == 0:
                continue
            if name == "sensor_time":
                values = [float(x) for x in col if not x.startswith("(")]
                for row in expected:
                    if values and row[j] == number(min(values)):
                        row[j] = r"\textbf{" + row[j] + "}"
            else:
                best = number(max(float(x[1:x.index("\\")]) for x in col))
                for row in expected:
                    if row[j].startswith("$"+best+"\\"):
                        row[j] = row[j].replace("$"+best, r"$\mathbf{"+best+"}", 1)
    for lineno, (line, cells) in enumerate(zip(lines,expected),1):
        correct = " & ".join(cells) + r" \\"
        require(line==correct, f"{name} row {lineno}: expected {correct}, got {line}")


def endpoints(prefix, axis, scale):
    curves = rows(prefix+"curves")
    runs = rows("loso_runs" if prefix=="loso_" else "runs")
    n = 90 if prefix=="loso_" else 72
    require(len(runs)==n and len(curves)==21*n, prefix+"record counts")
    indexed = defaultdict(list)
    for r in curves:
        indexed[r[axis],r["method"],r["seed"]].append(r)
    require(len(indexed)==n, prefix+"distinct runs")
    for r in runs:
        seq = indexed.pop((r[axis],r["method"],r["seed"]))
        require([int(v["round"]) for v in seq]==list(range(0,201,10)),r["source"])
        for k in ("accuracy","macro_f1","weighted_f1"):
            require(abs(float(r[k])-scale*float(seq[-1][k]))<1e-8, r["source"]+" "+k)
    return runs


def fold_metric(data, field):
    result = []
    for f in FOLDS:
        records = lookup(data,fold=f)
        require(sorted(r["seed"] for r in records)==list(SEEDS), f"missing seeds S{f}")
        result.append(100*mean(float(r[field]) for r in records))
    return result


def classification():
    datasets = rows("datasets")
    table("datasets", [[LABELS[r["dataset"]],r["classes"],r["modalities"],r["clients"],r["train"],r["test"]]
                      for r in datasets])
    require(all(int(r["shared_people"])==0 for r in datasets), "person overlap")
    fixed = endpoints("fixed_", "dataset",100)
    table("fixed",[[LABELS[m]]+[pm([float(r[k]) for r in lookup(fixed,dataset=d,method=m)])
                               for d in ALL for k in ("accuracy","macro_f1")]
                   for m in (*BASE,"isodata","msl_robust")])
    ab = rows("encoder")
    require(len(ab)==36, "encoder records")
    table("encoders", [[LABELS[d]]+[number(mean(float(r["accuracy_pct"]) for r in
                       lookup(ab,dataset=d,sampling=g,encoder=e))) for g in ("uniform","grouped")
                       for e in ("frozen","trainable")] for d in SENSORS])
    native = endpoints("loso_","fold",1)
    require(Counter(r["origin"] for r in native)==dict(paper_loso=48,fixed_s5=12,system_outer=30),
            "reused and new runs")
    table("native",[[LABELS[m]]+[pm(fold_metric(lookup(native,method=m),k))
                     for k in ("accuracy","macro_f1")] for m in (*BASE,"msl_robust","msl_cycle")])
    calibrated = []
    gaps = rows("session_contrasts")
    for rule, label in [("native",""),("temperature","Temp."),("prior","+ prior"),
                        ("matrix_prior","Matrix + prior"),("same_speaker","History")]:
        data = native if rule=="native" else lookup(rows(
            "cal_context_runs" if rule=="same_speaker" else "cal_runs"),rule=rule)
        scores = []
        for m in ("msl_cycle","fedavg_lf"):
            runs = lookup(data,method=m)
            acc = fold_metric(runs,"accuracy")
            scores.append(acc)
            if label:
                calibrated.append([LABELS[m],label,pm(acc)]+[number(mean(fold_metric(runs,k)))
                                  for k in ("macro_f1","uar")])
        if rule in ("native","temperature","same_speaker"):
            for f,a,b in zip(FOLDS,*scores):
                v, = lookup(gaps,fold=f,rule=rule)
                require(abs(a-b-float(v["delta_pp"]))<1e-8, "session contrast")
    table("calibrated",calibrated)
    diagnostics = rows("modality_diagnostics")
    for mod in ("audio","video","text"):
        masked = lookup(diagnostics,rule="without_"+mod)
        for k in ("msl_full_minus_rule_pp","fed_full_minus_rule_pp"):
            avg, = lookup(masked,session="mean")
            require(abs(float(avg[k])-mean(float(r[k]) for r in masked if r["session"]!="mean"))<1e-8,mod)
    print("Checked 72 fixed runs, 90 native LOSO runs, encoder controls and calibrated results.")


def systems():
    costs = rows("sensor_costs")
    replay = rows("matched_replay")
    order = (*BASE,"csfl_g","msl","msl_fast","msl_robust")
    sensor_cost_points(costs, order)
    times = []
    for m in order:
        line = [LABELS[m]]
        for d in SENSORS:
            data = lookup(costs,dataset=d,method=m)
            require(sorted(r["seed"] for r in data)==list(SEEDS),"cost seeds")
            for a in (75,80,85):
                hit = [float(r[f"hit{a}_s"]) for r in data if r[f"hit{a}_s"]]
                line.append(number(mean(hit)/60) if len(hit)==3 else f"({len(hit)}/3)")
            line += [number(mean(float(r["cold_s"]) for r in data)/60),
                     number(mean(float(r["payload_MB"]) for r in data)/1000)]
        times.append(line)
    table("sensor_time",times)
    wins = [0,0,0,0]
    for d in SENSORS:
        for seed in SEEDS:
            records = {r["method"]:r for r in lookup(costs,dataset=d,seed=seed)}
            require(len({r["world_hash"] for r in records.values()})==1,"world mismatch")
            for idx, metric in enumerate((lambda r: float(r["hit80_s"] or "inf"),
                    lambda r: float(r["hit80_s"] or "inf")-float(r["init_s"]),
                    lambda r: float(r["cold_s"]), lambda r: -float(r["accuracy"]))):
                wins[idx] += metric(records["msl_robust"]) < min(metric(records[m]) for m in order[:5])
    require(wins==[9,8,6,2],f"unexpected paired counts {wins}")
    table("replay",[[label]+[number(mean(float(r[k]) for r in lookup(replay,policy=policy,dataset=d)))
                    for d in SENSORS for k in ("cold_s","d2d_MB")] for policy,label in
                    [("no_d2d","Local"),("csfl_g","CSFL-G"),("unpriced_d2d","Unpriced"),("priced_d2d","Priced")]])
    system = []
    for p, name in dict(msl_local="Local",msl_d2d="Dense D2D",packed_only="Packed",direct_only="Direct",
                        unlimited="Unlimited",fifo="FIFO",adaptive="Adaptive",fedavg_lf="FedAvg-LF").items():
        end, = lookup(rows("cost_joint"),policy=p,round=200)
        line = [name,number(float(end["monitored_s"])/3600),number(float(end["ready_bytes"])/1e9)]
        for frac in (.5,.75,1.):
            rec, = lookup(rows("cost_budgets"),policy=p,constraints="time_and_traffic",fraction=frac)
            require(rec["trials"]=="15","incomplete budget")
            line.append(number(100*float(rec["accuracy"])))
        system.append(line)
    table("system",system)
    print("Paired wins for first crossing, warm crossing, full time, accuracy:", wins)


def close(x, y, tag):
    require(abs(float(x)-float(y)) <= 1e-8, f"{tag}: {x} vs {y}")


def point_series(name, axis, variant=False):
    data = defaultdict(list)
    for p in rows(name):
        key = (p[axis], p["seed"], p["method"])
        if variant:
            key += (p["variant"],)
        data[key].append(p)
    for key, points in data.items():
        require([int(p["round"]) for p in points] == list(range(0, 201, 10)), (name, key))
        for k in ("cumulative_s", "payload_MB", "cumulative_bytes"):
            if k in points[0]:
                require(all(float(a[k]) < float(b[k]) for a, b in zip(points, points[1:])), (name, key, k))
    return data


def match_metrics(curve, original):
    for a,b in zip(curve, original):
        for k in ("accuracy","macro_f1","weighted_f1"):
            close(a[k], b[k], k)


def sensor_cost_points(costs, order):
    points = point_series("new_sensor_points", "dataset")
    scores = point_series("fixed_curves", "dataset")
    require(len(points) == 72, "sensor series")
    matched = rows("new_sensor_oracle")
    require(len(matched) == 45, "oracle replay count")
    for d in SENSORS:
        for s in SEEDS:
            for m in order:
                curve = points[d,s,m]
                original = {"csfl_g":"isodata","msl":"isodata","msl_fast":"msl_robust"}.get(m,m)
                match_metrics(curve, scores[d,s,original])
                rec, = lookup(costs, dataset=d, seed=s, method=m)
                if m in order[3:]:
                    replay, = lookup(matched, dataset=d, seed=s, method=m)
                    require(replay["matched_rounds"]=="200" and replay["world_hash"]==rec["world_hash"],
                            "participant mismatch")
                close(curve[0]["cumulative_s"],rec["init_s"],"initialization")
                close(curve[-1]["cumulative_s"],rec["cold_s"],"elapsed")
                close(curve[-1]["payload_MB"],rec["payload_MB"],"traffic")
                close(100*float(curve[-1]["accuracy"]),rec["accuracy"],"sensor accuracy")
                for tag, target in (("hit75",.75),("hit80",.8),("hit85",.85),("stable80",.8)):
                    hit = next((p for i,p in enumerate(curve) if float(p["accuracy"])>=target
                                and (tag!="stable80" or min(float(v["accuracy"]) for v in curve[i:])>=target)),None)
                    for field, key in (("s","cumulative_s"),("round","round"),("MB","payload_MB")):
                        v = rec[tag+"_"+field]
                        if hit is None:
                            require(not v, "spurious crossing")
                        else:
                            close(v,hit[key],tag)
    counts = []
    for tag in ("hit75_s","hit80_s","hit85_s","stable80_s"):
        wins = 0
        for d in SENSORS:
            for s in SEEDS:
                times = {r["method"]:float(r[tag] or "inf") for r in lookup(costs,dataset=d,seed=s)}
                wins += times["msl_robust"] < min(times[m] for m in order[:5])
        counts.append(wins)
    require(counts == [8,9,8,9], counts)
    print("Verified 1,512 sensor cost checkpoints, 9,000 matched selections and threshold wins", counts)


def participation():
    data = rows("new_sensor_participation")
    require(len(data)==117, "policy count")
    lines = []
    for d in SENSORS:
        for ratio in (10,20):
            block = lookup(data,dataset=d,ratio_pct=ratio)
            require(len({r["clients_per_round"] for r in block})==1, "participation count")
            line = [LABELS[d],block[0]["clients_per_round"]]
            for policy in ("isodata","csfl_r","csfl_g","fixed_cut","msl","priced","exhaustive"):
                records = lookup(block,policy=policy)
                if ratio == 20 and policy=="exhaustive":
                    require(not records,"unexpected exhaustive search")
                    line.append("--")
                    continue
                require(sorted(r["seed"] for r in records if r["rounds"]=="200")==list(SEEDS),policy)
                line.append(number(mean(float(r["device_network_s"]) for r in records)))
            for policy in ("msl","priced"):
                line.append(number(mean(int(r["d2d_bytes"]) for r in lookup(block,policy=policy))/1e9))
            lines.append(line)
    table("new_participation",lines)


def grouping():
    trials = rows("new_groups_trials")
    require(len(trials)==270, "discovery count")
    labels = {"isodata":"ISODATA", "kmeans_sil":"K-means (Sil.)", "ward_sil":"Ward (Sil.)",
              "gmm_bic":"GMM (BIC)", "kmeans_true_k":"K-means (true $Q$)", "msl_robust":"MSL-R"}
    blocks = defaultdict(list)
    for r in trials:
        blocks[r["dataset"],r["scenario"],r["seed"]].append(r)
        require(bool(r["ari"]) == (r["complete"]=="1"),"ARI population")
    require(len(blocks)==45, "training partitions")
    for block in blocks.values():
        require(sorted(r["method"] for r in block)==sorted(labels) and
                len({r["split_sha256"] for r in block})==1, "unmatched discovery split")
        common = str(int(all(r["complete"]=="1" for r in block)))
        require(all(r["common_complete"]==common for r in block),"common sample")
    lines = []
    for m, label in labels.items():
        sample = lookup(trials,method=m)
        full = lookup(sample,missing_clients=0)
        valid = lookup(sample,complete=1)
        common = lookup(sample,common_complete=1)
        require(len(full)==27 and len(common)==24, "grouping sample")
        f = len(lookup(full,complete=1))
        ari = mean(float(r["ari"]) for r in valid)
        report, = lookup(rows("new_groups_summary"), method=m)
        close(mean(float(r["ari"]) for r in common),report["common_ari"],"shared ARI")
        lines.append([label,f"{f}/27",f"{len(valid)-f}/18",
                      str(sum(r["true_k"]==r["predicted_k"] for r in valid)),
                      str(len(lookup(valid,exact=1))),f"{ari:.3f}"])
    table("new_groups",lines)
    ext = rows("sensor_discovery")
    require(len(ext)==90 and sum(int(r["assigned"]) for r in ext)==2609 and
            sum(int(r["clients"]) for r in ext)==2610 and all(float(r["ari"])==1 for r in ext),
            "extended partition count")
    print("Verified six discovery methods on 45 partitions and 117 execution replays.")


def skew():
    data = rows("new_skew_summary")
    require(len(data)==6, "skew runs")
    lines = []
    for d in SENSORS[:2]:
        split, = lookup(rows("new_groups_trials"),dataset=d,scenario="dir1",seed=42,method="msl_robust")
        line = [LABELS[d]]
        for m in ("random","fedavg_lf","msl_robust"):
            rec, = lookup(data,dataset=d,method=m,partition_seed=42,seed=101,rounds=200)
            require(all(rec[k]==split[k] for k in ("clients","missing_clients","split_sha256","assignment_sha256")),
                    "skew alignment")
            if m=="msl_robust":
                require(rec["all_modalities_rounds"]=="200", "coverage under skew")
            line.append("/".join(number(100*float(rec[k])) for k in ("accuracy","macro_f1")))
        lines.append(line)
    table("new_skew",lines)


def native_cost():
    scores = point_series("loso_curves","fold")
    traces = point_series("new_native_points","fold",True)
    runs = rows("new_native_runs")
    require(len(traces)==len(runs)==120,"native replay count")
    for rec in runs:
        f,s,m,v = (rec[k] for k in ("fold","seed","method","variant"))
        pts = traces[f,s,m,v]
        match_metrics(pts,scores[f,s,m])
        close(float(pts[-1]["cumulative_s"])/3600,rec["t200_h"],"device time")
        close(int(pts[-1]["cumulative_bytes"])/1e9,rec["gb200"],"traffic")
        for target in (50,55,60):
            hit = next((p for p in pts if float(p["accuracy"])>=target/100),None)
            if hit is None:
                require(not rec[f"hit{target}_round"] and not rec[f"t{target}_h"],"false native crossing")
            else:
                close(hit["round"],rec[f"hit{target}_round"],"first hit")
                close(float(hit["cumulative_s"])/3600,rec[f"t{target}_h"],"hit time")
                close(hit["cumulative_bytes"],rec[f"hit{target}_bytes"],"hit bytes")
        ref = int(traces[f,s,"fedavg_lf","native"][-1]["cumulative_bytes"])
        for frac in (50,100):
            cap = ref*frac//100
            last = max((p for p in pts if int(p["cumulative_bytes"])<=cap),key=lambda p:int(p["round"]))
            close(cap,rec[f"budget{frac}_bytes"],"cap")
            close(last["round"],rec[f"budget{frac}_round"],"cap round")
            close(last["cumulative_bytes"],rec[f"budget{frac}_used"],"used bytes")
            close(100*float(last["accuracy"]),rec[f"a{frac}_pct"],"cap accuracy")
    lines = []
    for m in (*BASE,"msl_robust","msl_cycle"):
        for v in ("native","local") if m.startswith("msl_") else ("native",):
            subset = lookup(runs,method=m,variant=v)
            require(len({(r["fold"],r["seed"]) for r in subset})==15, "native coverage")
            summary, = lookup(rows("new_native_summary"),method=m,variant=v)
            line = [LABELS[m]]
            for a in (50,55,60):
                hits = [float(r[f"t{a}_h"]) for r in subset if r[f"t{a}_h"]]
                close(len(hits),summary[f"hits{a}"],"hits")
                line.append(number(mean(hits)) if len(hits)==15 else f"({len(hits)}/15)")
            for k in ("t200_h","gb200","a50_pct","a100_pct"):
                avg = mean(float(r[k]) for r in subset)
                close(avg,summary[k],k)
                line.append(f"{avg:.3f}" if k=="gb200" else number(avg))
            if v=="native":
                lines.append(line)
    table("new_native",lines)
    print("Verified 2,520 collaborative checkpoints, threshold times and byte budgets.")



def source_hashes():
    paths = {}

    def add(name, value):
        require(name and not Path(name).is_absolute() and ".." not in Path(name).parts, "unsafe path")
        require(paths.setdefault(name,value)==value,"conflicting hashes for "+name)

    for name in ("table_inputs","fixed_inputs"):
        for line in (EV/(name+".sha256")).read_text().splitlines():
            value,path = line.split("  ",1)
            add(path,value)
    for filename,key in (("calibration_recheck","inputs_sha256"),("loso_audit","sha256")):
        for name,value in json.loads((EV/(filename+".json")).read_text())[key].items():
            add(name,value)
    for r in rows("datasets"):
        for k,name in r.items():
            if k.endswith("_path") and name:
                add(name,r[k[:-4]+"sha256"])
    for r in rows("runs")+rows("loso_runs"):
        add(r["source"],r["sha256"])
    for group in ("sensor","groups","native","skew"):
        for r in rows(f"new_{group}_inputs"):
            add(r["source"],r["sha256"])
    return paths


def digest(p):
    h = sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20),b""):
            h.update(chunk)
    return h.hexdigest()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,help="Also check the original MSL files, including restricted inputs.")
    args = parser.parse_args()
    classification()
    systems()
    grouping()
    participation()
    native_cost()
    skew()
    print("Checked all twelve LaTeX tables.")
    paths = source_hashes()
    records = ROOT / "reproduction" / "records"
    if records.is_dir():
        panel = {r["source"]: r["sha256"] for r in rows("runs")+rows("loso_runs")+rows("new_skew_summary")}
        for name,value in panel.items():
            require(digest(records/name)==value,"changed archived training curve "+name)
        for r in rows("new_skew_summary"):
            with (records/r["source"]).open(newline="") as f:
                last = list(csv.DictReader(f))[-1]
            for k in ("accuracy","macro_f1","weighted_f1"):
                close(last[k],r[k],"non-IID endpoint")
        print(f"Verified {len(panel)} distinct archived training CSVs.")
    if args.repo:
        for name,value in paths.items():
            require(digest(args.repo/name)==value,"SHA-256 mismatch for "+name)
        print(f"Verified SHA-256 on {len(paths)} local files.")
    else:
        print(f"Indexed {len(paths)} source hashes. Pass --repo PATH to verify files on the training server.")
