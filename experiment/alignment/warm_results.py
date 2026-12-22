"""Verify paired downstream traces and replay startup costs for partial FedAvg."""
import argparse
from collections import defaultdict
from itertools import product
from math import isclose
import time

from experiment.alignment.budget_results import aggregate, summary
from experiment.alignment.reference_targets import hit, summarize
from experiment.alignment.sampling_train import check, control
from experiment.alignment.warm_train import ROOT, ARMS, panel, specs
from experiment.order import plan
from experiment.order.train import PANELS, read, require
from experiment.submission.common import read_csv, write_csv
from experiment.submission.timing import flow
from msl.protocol import SEEDS


def overhead(records, counts, cpu, world, aggregation_s, *, random_full=False):
    # The discovery client uploads the encoder once. The head starts on the server.
    initial = {} if random_full else {
        r["source"]: r["encoder_bytes"] for r in records if r["source"] is not None}
    seconds = max(flow(world, 1, initial, "uplink").values()) if initial else 0.
    volume = sum(initial.values())
    examples = 0
    lengths = {len(r["history"]) for r in records}
    require(len(lengths) == 1 and min(lengths) > 0, lengths)
    for i in range(lengths.pop()):
        sizes = {}
        for r in records:
            h = r["history"][i]
            require(sum(counts[c] for c in h["ids"]) == h["examples"], h)
            examples += h["examples"]
            sizes.update({c: r["state_bytes"] for c in h["ids"]})
        down = flow(world, i+1, sizes, "downlink")
        ready = {c: down[c]+cpu[c] for c in sizes}
        seconds += max(flow(world, i+1, sizes, "uplink", ready).values()) + aggregation_s
        volume += 2*sum(sizes.values())
    # All schedules start with one local epoch instead of the original five.
    return dict(extra_s=seconds-4*max(cpu.values()), extra_mib=volume/2**20,
                upload_mib=sum(initial.values())/2**20, joint_examples=examples)


def calibration(ds, fold, seed, base):
    info, _, world, _ = plan.inputs(ds, fold, seed)
    root, source, _ = plan.paths(ds, fold)
    counts = {c["client_id"]: len(c["sample_indices"])
              for c in read(base/"preparation"/ds/"partition.json")["clients"]}
    cal = read(root/f"calibration/{ds}.json")["clients"]
    profiles = {r["client_id"]: cal[r["true_modality_name"]]
                for r in read_csv(source/ds/"formal_modality.csv")}
    cpu = {c: n/64*profiles[c]["pretrain"]["cycles"]/world.frequency_hz[c]
           for c, n in counts.items()}
    return counts, cpu, world, info["aggregation_s"]


def costs(ds, fold, seed, base, manifest):
    counts, cpu, world, aggregation_s = calibration(ds, fold, seed, base)
    result = {"5+0": dict(extra_s=0., extra_mib=0., upload_mib=0., joint_examples=0)}
    for arm in ARMS:
        full = arm == "random10"
        rows = manifest["arms"]["first10" if full else arm].values()
        result[arm] = overhead(rows, counts, cpu, world, aggregation_s, random_full=full)
        epochs = 2 if arm.endswith("5") else 4
        require(result[arm]["joint_examples"] == epochs*sum(counts.values()), arm)
    return result


def timeline(folder):
    schedule = read_csv(folder/"rounds.csv")
    times = [(float(schedule[0]["init_s"]), int(schedule[0]["init_bytes"]))]
    for i, r in enumerate(schedule, 1):
        sec, size = times[-1]
        sec += float(r["round_s"])
        size += sum(int(float(r[k])) for k in ("up_bytes", "down_bytes", "d2d_bytes"))
        require(int(r["round"]) == i and size == float(r["cumulative_bytes"])
                and isclose(sec, float(r["cumulative_s"]), abs_tol=1e-6), folder)
        times.append((sec, size))
    return times


def panel_tables(ds, fold, tables, archived):
    inputs = panel(ds, fold)
    base, _, groups, catalog, _, manifest = inputs
    runs = {(s, a): check(path, spec)
            for s, a, _, path, spec, _, _ in specs(ds, fold, inputs, SEEDS)}
    for seed in SEEDS:
        folder, _, ref, baseline = control(ds, fold, seed, base, groups, catalog)
        runs[seed, "5+0"] = ref, baseline
        times = timeline(folder)
        extra = costs(ds, fold, seed, base, manifest)
        series = {}
        for a in (*ARMS, "5+0"):
            meta, curve = runs[seed, a]
            require(all(meta[k] == ref[k] for k in ("batch_sha256","matched_rows","torch","gpu")), a)
            keys = dict(dataset=ds, fold=fold, seed=seed, arm=a)
            points = series[a] = []
            for r in curve:
                t = int(r["round"])
                sec, size = times[t]
                point = dict(round=t, accuracy_pct=100*float(r["accuracy"]),
                             macro_f1_pct=100*float(r["macro_f1"]),
                             seconds=sec+extra[a]["extra_s"], mib=size/2**20+extra[a]["extra_mib"])
                points.append(point)
                tables["curves"].append(dict(**keys, **point))
            require([p["round"] for p in points] == list(range(0,201,10)), keys)
            last = points[-1]
            control_last = series["random10"][-1]
            row = dict(**keys, **last, **extra[a], accuracy_20_pct=points[2]["accuracy_pct"],
                       accuracy_pp=last["accuracy_pct"]-control_last["accuracy_pct"],
                       macro_f1_pp=last["macro_f1_pct"]-control_last["macro_f1_pct"],
                       init_mib=points[0]["mib"], init_s=points[0]["seconds"],
                       curve_sha256=meta["curve_sha256"], batch_sha256=meta["batch_sha256"])
            if a in ("random10", "5+0"):
                old = archived[ds, fold, seed, "1+4" if a=="random10" else a]
                require(old["curve_sha256"] == row["curve_sha256"] and
                        all(isclose(row[k], float(old[k]), abs_tol=1e-6)
                            for k in ("accuracy_pct","seconds","mib","extra_s","extra_mib")), keys)
            tables["runs"].append(row)
        for ref_arm, arm, threshold, streak in product(("random10","5+0"), series, (70,75,80), (1,2)):
            record = dict(dataset=ds, fold=fold, seed=seed, arm=arm, reference=ref_arm,
                          target_pct=threshold, streak=streak)
            for label, name in (("first",ref_arm), ("fedavg",arm)):
                p = hit(series[name], threshold, streak)
                for k in ("round","mib","seconds"):
                    record[label+"_"+k] = p[k] if p else None
            tables["hits"].append(record)


def main(wait):
    deadline = time.monotonic()+wait
    tables = defaultdict(list)
    archived = {(r["dataset"],int(r["fold"]),int(r["seed"]),r["arm"]): r
                for r in read_csv(ROOT.parent/"budget-v1/tables/runs.csv")}
    pending = [(ds,f) for ds,count in PANELS.items() for f in range(count)]
    while pending:
        for ds,f in pending:
            if all((ROOT/ds/f"fold_{f}/seed_{s}/{a}/run.json").exists()
                   for s,a in product(SEEDS, ARMS[1:])):
                panel_tables(ds,f,tables,archived)
                print("Verified",ds,f,flush=True)
                pending.remove((ds,f))
                break
        else:
            require(time.monotonic()<deadline,pending)
            time.sleep(10)
    tables["summary"] = aggregate(tables["runs"], ("dataset","arm"), summary)
    fields = ("dataset","reference","arm","target_pct","streak")
    tables["targets"] = aggregate(tables["hits"], fields, summarize)
    for name,rows in tables.items():
        write_csv(ROOT/"tables"/f"{name}.csv",rows)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--wait",type=int,default=0)
    main(p.parse_args().wait)
