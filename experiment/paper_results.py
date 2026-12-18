"""Regenerate the manuscript from local outputs. Run after experiment.paper_check."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
from statistics import mean, stdev
from shutil import copyfile

OUT = Path("outputs")
GEN = Path("paper/generated")
EV = Path("paper/evidence")
BASE = OUT / "submission-v1"
OPT = OUT / "optimized-v1"
ACC = OUT / "iemocap-accuracy-v1/tables"
SYS = OUT / "iemocap-adaptive-v1/tables"
FIVE = OUT / "paper-loso-v1/tables"
SENSORS = dict(uci_har="UCI-HAR", mhealth="MHEALTH", pamap2="PAMAP2")
DATASETS = [*SENSORS, "iemocap"]
METHODS = dict(random="RandomSL", fedavg_lf="FedAvg-LF", cool_inspired="COOL-inspired",
               mu_splitfed="MU-SplitFed", isodata="MSL-Base / CSFL-G", msl_robust="MSL-R")
TIMED = {**dict(list(METHODS.items())[:4]), "csfl_g":"CSFL-G", "msl":"MSL-Base",
         "msl_fast":"MSL-Stage", "msl_robust":"MSL-R"}
SEEDS = (101, 202, 303)
METRICS = ("accuracy", "macro_f1", "weighted_f1")
SOURCES = set()
STATS = {}


def read(p):
    SOURCES.add(p)
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def retain(p, name):
    rows = read(p)
    copyfile(p, EV / (name + ".csv"))
    return rows


def equal(a, b):
    if not abs(float(a)-float(b)) <= 1e-8:
        raise ValueError((a, b))


def one(rows, **keys):
    result, = [r for r in rows if all(r[k] == str(v) for k, v in keys.items())]
    return result


def fmt(x):
    return f"{float(x):.2f}"


def pm(x, sd, scale=1.):
    return "$" + fmt(float(x)*scale) + r"\pm" + fmt(float(sd)*scale) + "$"


def tex(name, lines):
    if name in ("sensor_time", "fixed", "native"):
        lower = name == "sensor_time"
        for j in range(1, len(lines[0])):
            eligible = [r for r in lines if not r[j].startswith("(")]
            values = [float(r[j] if lower else r[j][1:].split(r"\pm")[0]) for r in eligible]
            if not values:
                continue
            best = min(values) if lower else max(values)
            for row, v in zip(eligible, values):
                if v == best:
                    if lower:
                        row[j] = r"\textbf{" + row[j] + "}"
                    else:
                        avg, sd = row[j][1:].split(r"\pm")
                        row[j] = r"$\mathbf{" + avg + r"}\pm" + sd
    (GEN / (name+".tex")).write_text("".join(" & ".join(row) + r" \\" + "\n" for row in lines))


def fixed():
    data = read(EV/"classification.csv")
    rows = []
    for method, label in METHODS.items():
        row = [label]
        for d in DATASETS:
            r = one(data, dataset=d, method=method)
            row.extend(pm(r[k], r[k+"_sd"]) for k in METRICS[:2])
        rows.append(row)
    tex("fixed", rows)
    coverage = read(EV/"coverage.csv")
    for m in ("random", "msl_robust"):
        STATS[m+"_full_rounds"] = [
            sum(int(one(coverage, method=m, dataset=d, seed=s)["full"]) for s in SEEDS)
            for d in DATASETS]
    assert STATS["msl_robust_full_rounds"] == [600]*4
    trials = retain(OPT/"discovery/trials.csv", "sensor_discovery")
    assert len(trials) == 90 and all(float(r["ari"]) == 1 for r in trials)
    STATS["discovery_complete"] = sum(r["complete"] == "True" for r in trials)
    for k in ("assigned", "clients"):
        STATS[k] = sum(int(r[k]) for r in trials)
    member = read(OPT/"discovery/main_assignments.csv")
    assert len(member) == 90 and all(r["canonical"] == r["isodata_canonical"] for r in member)
    ab = retain(BASE/"tables/encoder/seed_results.csv", "encoder")
    rows = []
    for d, label in SENSORS.items():
        row = [label]
        for sampling in ("uniform","grouped"):
            for enc in ("frozen","trainable"):
                values = []
                for s in SEEDS:
                    path = OUT/"pilot-m1-09z8l21q/ablations/encoder/M1"/d/sampling/enc/f"seed_{s}.csv"
                    raw = read(path)
                    assert [int(r["round"]) for r in raw] == list(range(0,201,10))
                    saved = one(ab, dataset=d, sampling=sampling, encoder=enc, seed=s, round=200)
                    for k in METRICS:
                        equal(100*float(raw[-1][k]), saved[k+"_pct"])
                    values.append(float(saved["accuracy_pct"]))
                row.append(fmt(mean(values)))
        rows.append(row)
    tex("encoders", rows)


def timing():
    data = retain(OPT/"paired.csv", "sensor_costs")
    rows, scores = [], {}
    for m, name in TIMED.items():
        row = [name]
        for d in SENSORS:
            costs = []
            for s in SEEDS:
                rec = one(data, dataset=d, method=m, seed=s)
                assert rec["world_hash"] == one(data, dataset=d, method="msl_robust", seed=s)["world_hash"]
                src = OPT if m in ("msl_fast", "msl_robust") else BASE
                curve = read(src/f"timing/{d}/{s}/{m}_curve.csv")
                assert [int(x["round"]) for x in curve] == list(range(0,201,10))
                which = "isodata" if m in ("csfl_g","msl") else m
                raw = read(src/f"training/M1/{d}/{which}/seed_{s}.csv")
                assert len(raw) == len(curve)
                for a, b in zip(curve,raw):
                    assert a["round"] == b["round"]
                    for k in METRICS:
                        equal(a[k], b[k])
                if m == "msl_fast":
                    robust = read(OPT/f"training/M1/{d}/msl_robust/seed_{s}.csv")
                    assert raw == robust
                equal(curve[-1]["cumulative_s"],rec["cold_s"])
                equal(curve[-1]["payload_MB"],rec["payload_MB"])
                for threshold in (75, 80, 85):
                    hit = next((a for a in curve if float(a["accuracy"]) >= threshold/100), None)
                    tag = f"hit{threshold}_"
                    if hit is None:
                        assert not rec[tag+"s"] and not rec[tag+"round"]
                    else:
                        equal(hit["cumulative_s"], rec[tag+"s"])
                        equal(hit["round"],rec[tag+"round"])
                costs.append(rec)
                scores[d,s,m] = rec
            for threshold in (75, 80, 85):
                key = f"hit{threshold}_s"
                hits = [float(e[key]) for e in costs if e[key]]
                row.append(fmt(mean(hits)/60) if len(hits)==3 else f"({len(hits)}/3)")
            row.extend([fmt(mean(float(e["cold_s"]) for e in costs)/60),
                        fmt(mean(float(e["payload_MB"]) for e in costs)/1e3)])
        rows.append(row)
    tex("sensor_time", rows)

    def wins(fn):
        return sum(fn(scores[d,s,"msl_robust"]) < min(fn(scores[d,s,m]) for m in list(TIMED)[:5])
                   for d in SENSORS for s in SEEDS)
    STATS.update(wins_75=wins(lambda r: float(r["hit75_s"] or "inf")),
                 wins_first=wins(lambda r: float(r["hit80_s"] or "inf")),
                 wins_85=wins(lambda r: float(r["hit85_s"] or "inf")),
                 wins_sustained=wins(lambda r: float(r["stable80_s"] or "inf")),
                 wins_warm=wins(lambda r: float(r["hit80_s"] or "inf") - float(r["init_s"])),
                 wins_full=wins(lambda r: float(r["cold_s"])),
                 wins_accuracy=wins(lambda r: -float(r["accuracy"])))
    replay = read(EV/"matched_replay.csv")
    rows = []
    for pol, lab in [("no_d2d","Local"),("csfl_g","CSFL-G"),("unpriced_d2d","Unpriced"),("priced_d2d","Priced")]:
        row = [lab]
        for d in SENSORS:
            sample = [one(replay, dataset=d, policy=pol, seed=s) for s in SEEDS]
            row += [fmt(mean(float(v[k]) for v in sample)) for k in ("cold_s","d2d_MB")]
        rows.append(row)
    tex("replay", rows)
    for pol in ("no_d2d","csfl_g","unpriced_d2d"):
        for metric in ("cold_s","d2d_MB"):
            STATS["priced_lower_"+metric+"_vs_"+pol] = sum(
                float(one(replay,dataset=d,seed=s,policy="priced_d2d")[metric]) <
                float(one(replay,dataset=d,seed=s,policy=pol)[metric]) for d in SENSORS for s in SEEDS)


def fivefold(runs, row, fields):
    assert len(runs) == 15
    for k in fields:
        by_fold = [mean(float(one(runs, fold=f, seed=s)[k]) for s in SEEDS) for f in range(1,6)]
        equal(mean(by_fold), row[k])
        equal(stdev(by_fold), row[k+"_session_sd"])


def native():
    records = {name:retain(FIVE/(name+".csv"),"loso_"+name)
               for name in ("summary","discovery","runs","curves","sessions","paired")}
    assert len(records["curves"]) == 90*21 and len(records["runs"]) == 90
    for r in records["runs"]:
        p = Path(r["source"])
        SOURCES.add(p)
        assert hashlib.sha256(p.read_bytes()).hexdigest() == r["sha256"]
    rows = []
    labels = {m:n for m,n in METHODS.items() if m!="isodata"}
    for m,name in {**labels, "msl_cycle":"MSL-C"}.items():
        v = one(records["summary"],method=m)
        fivefold([r for r in records["runs"] if r["method"] == m],v,METRICS)
        rows.append([name]+[pm(v[k],v[k+"_session_sd"],100) for k in METRICS[:2]])
    tex("native", rows)
    SOURCES.update(FIVE.parent / name for name in
                   ("protocol.json", "inputs.json", "audit.json", "cache_replay.json"))
    SOURCES.update(FIVE.parent.glob("*.log"))
    copyfile(FIVE.parent/"audit.json", EV/"loso_audit.json")
    copyfile(FIVE.parent/"cache_replay.json", EV/"cache_replay.json")


def calibrated():
    metrics = ("accuracy","macro_f1","uar")
    inputs = {file:retain(ACC/(file+".csv"),"cal_"+file)
              for file in ("runs","summary","context_runs","context_summary","intervals")}
    curves = retain(OUT/"iemocap-system-v1/tables/curves.csv","system_curves")
    rows = []
    for rule, desc in [("temperature","Temp."),("prior","+ prior"),("matrix_prior","Matrix + prior"),
                       ("same_speaker","History")]:
        prefix = "context_" if rule == "same_speaker" else ""
        pair = []
        for m, name in (("msl_cycle","MSL-C"),("fedavg_lf","FedAvg-LF")):
            v = one(inputs[prefix+"summary"],method=m,rule=rule)
            runs = [a for a in inputs[prefix+"runs"] if a["rule"] == rule and a["method"] == m]
            fivefold(runs,v,metrics)
            if rule == "temperature":
                for a in runs:
                    ref = one(curves,method=m,rule=rule,fold=a["fold"],seed=a["seed"],round=200)
                    for k in metrics:
                        equal(a[k],ref[k])
            pair.append(float(v["accuracy"]))
            rows.append([name,desc,pm(v["accuracy"],v["accuracy_session_sd"],100),
                         *[fmt(float(v[k])*100) for k in metrics[1:]]])
        interval = one(inputs["intervals"],method="msl_cycle",rule=rule,reference="fedavg_lf",reference_rule=rule)
        equal(100*(pair[0]-pair[1]),interval["mean_pp"])
        STATS[rule+"_gap_ci"] = [float(interval[k]) for k in ("mean_pp","lower_pp","upper_pp")]
    tex("calibrated",rows)
    SOURCES.update(ACC.parent/p for p in ("protocol.json","accuracy_audit.json","context_config.json",
                                         "outer_hashes.json","context_audit.json"))
    SOURCES.update(ACC.parent/f"fold_{i}/policies.json" for i in range(1,6))


def system():
    data = {n:retain(SYS/(n+".csv"),"cost_"+n)
            for n in ("summary","budgets","joint","worlds","world_summary")}
    policies = dict(msl_local="Local",msl_d2d="Dense D2D",packed_only="Packed",
                    direct_only="Direct",unlimited="Unlimited",fifo="FIFO",
                    adaptive="Adaptive",fedavg_lf="FedAvg-LF")
    rows = []
    for p, lab in policies.items():
        val = one(data["summary"],policy=p)
        end = one(data["joint"],policy=p,round=200)
        for field in ("warm_s","ready_s","monitored_s","ready_bytes","accuracy","uar","macro_f1"):
            equal(end[field],val[field])
        for field in ("accuracy","uar","macro_f1"):
            equal(val[field],one(read(ACC/"summary.csv"),method=p if p=="fedavg_lf" else "msl_cycle",
                                 rule="temperature")[field])
        row = [lab,fmt(float(val["monitored_s"])/3600),fmt(float(val["ready_bytes"])/1e9)]
        for frac in (.5,.75,1.):
            b = one(data["budgets"],policy=p,fraction=frac,constraints="time_and_traffic")
            assert int(b["trials"]) == 15
            row.append(fmt(float(b["accuracy"])*100))
        rows.append(row)
    tex("system",rows)
    for ref in ("msl_local","msl_d2d","fedavg_lf","fifo"):
        wins = sum(float(one(data["worlds"],world=w,policy="adaptive")[ref+"_saving_pct"]) > 0
                   for w in range(1001,1031))
        equal(wins,one(data["world_summary"],policy="adaptive")[ref+"_wins"])
        STATS["worlds_faster_vs_"+ref] = wins
    audit = SYS.parent/"gpu_audit.json"
    copyfile(audit,EV/"gpu_audit.json")
    gpu = json.loads(audit.read_text())
    assert gpu["exact_logit_checkpoints"] == 21 and gpu["matched_events"] == 200
    SOURCES.update([audit,SYS.parent/"audit.json",SYS/"replay.csv",SYS/"decisions.csv"])
    SOURCES.update(OUT/"iemocap-system-v1/tables"/p for p in
                   ("deployment_worlds.csv","rounds.csv","joint_curve.csv","timing.csv"))


def main():
    if not __debug__:
        raise RuntimeError("Enable Python assertions for this audit.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--without-native",action="store_true",help="Check historical records separately")
    args = p.parse_args()
    fixed()
    timing()
    calibrated()
    system()
    if not args.without_native:
        native()
    print(json.dumps(STATS,indent=2))
    if args.without_native:
        return
    (EV/"checks.json").write_text(json.dumps(STATS,indent=2)+"\n")
    with (EV/"table_inputs.sha256").open("w") as f:
        for path in sorted(SOURCES):
            with path.open("rb") as src:
                f.write(f"{hashlib.file_digest(src, 'sha256').hexdigest()}  {path}\n")


if __name__=="__main__":
    main()
