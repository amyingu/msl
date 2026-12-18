"""Check the eight printed tables from the bundled CSVs, optionally hash local inputs."""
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
    times = []
    for m in order:
        line = [LABELS[m]]
        for d in SENSORS:
            data = lookup(costs,dataset=d,method=m)
            require(sorted(r["seed"] for r in data)==list(SEEDS),"cost seeds")
            hit = [float(r["hit80_s"]) for r in data if r["hit80_s"]]
            line += [number(mean(hit)) if len(hit)==3 else f"({len(hit)}/3)",
                     number(mean(float(r["cold_s"]) for r in data)),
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
    print("Checked all eight LaTeX tables. Paired wins for first crossing, warm crossing, full time, accuracy:", wins)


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
    paths = source_hashes()
    records = ROOT / "reproduction" / "records"
    if records.is_dir():
        panel = {r["source"]: r["sha256"] for r in rows("runs")+rows("loso_runs")}
        for name,value in panel.items():
            require(digest(records/name)==value,"changed archived training curve "+name)
        print(f"Verified {len(panel)} distinct archived training CSVs.")
    if args.repo:
        for name,value in paths.items():
            require(digest(args.repo/name)==value,"SHA-256 mismatch for "+name)
        print(f"Verified SHA-256 on {len(paths)} local files.")
    else:
        print(f"Indexed {len(paths)} source hashes. Pass --repo PATH to verify files on the training server.")
