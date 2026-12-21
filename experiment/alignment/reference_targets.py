"""Paired time and traffic to accuracy including cluster FedAvg initialization."""
from collections import defaultdict
from pathlib import Path
from statistics import mean
from math import isclose

from experiment.alignment.plan import initialization
from experiment.alignment.reference_train import ROOT, ALIGNED, clusters
from experiment.order import plan
from experiment.order.plan import require, load
from experiment.submission.common import digest, read_csv, write_csv
from experiment.submission.timing import flow

OUT = ROOT / "targets"
ARMS = ("first", "fedavg")


def extra(ds, fold, seed, base, prep, schedule, *, prefixes=None):
    info, stages, world, _ = plan.inputs(ds, fold, seed)
    groups = info["groups"]
    panel = base / "preparation" / ds
    counts = {c["client_id"]: len(c["sample_indices"]) for c in load(panel/"partition.json")["clients"]}
    common = initialization(ds, fold, world, stages, groups, counts)
    require(isclose(common["init_s"] + float(schedule[0]["catalog_s"]),
                    float(schedule[0]["init_s"])), "startup mismatch")
    root, source, _ = plan.paths(ds, fold)
    cal = load(root / f"calibration/{ds}.json")["clients"]
    profiles = {r["client_id"]: cal[r["true_modality_name"]]
                for r in read_csv(source / ds / "formal_modality.csv")}
    sizes = {}
    for g, ids in clusters(groups).items():
        record = prep["groups"][str(g)]
        require({c["client_id"]:c["samples"] for c in record["clients"]} ==
                {c:counts[c] for c in ids}, "group membership")
        require(record["rounds"] == 5 and record["up_bytes"] == record["down_bytes"] ==
                len(ids)*5*record["state_bytes"], "payload mismatch")
        sizes.update({c:record["state_bytes"] for c in ids})
    cpu = {c:counts[c]/64 * profiles[c]["pretrain"]["cycles"]/world.frequency_hz[c] for c in groups}
    require(isclose(5*max(cpu.values()), common["pretrain_s"]), "pretraining calibration")
    # Same release model as the existing FL replay, keeping the downstream channels fixed.
    agg = info["aggregation_s"]
    seconds = 0.
    for i in range(1, 6):
        down = flow(world, i, sizes, "downlink")
        ready = {c:down[c]+cpu[c] for c in groups}
        seconds += max(flow(world, i, sizes, "uplink", ready).values()) + agg
        if prefixes is not None:
            # Relative to five local epochs: the first i local epochs are
            # replaced by i synchronous rounds with one local epoch per round.
            prefixes[i] = dict(bytes=2*i*sum(sizes.values()),
                               seconds=seconds-i*max(cpu.values()))
    return dict(extra_bytes=10*sum(sizes.values()), extra_s=seconds, compute_floor_s=5*max(cpu.values()),
                aggregation_proxy_s=5*agg, world_hash=world.digest())


def hit(points, target, streak):
    n = 0
    for p in points:
        n = n+1 if p["accuracy_pct"] >= target else 0
        if n >= streak:
            return p
    return None


def replay(ds, fold, seed, index):
    rel = Path(ds)/f"fold_{fold}"
    base = ALIGNED / rel
    ref = ROOT.parent/"rotation-v1"/rel/f"seed_{seed}/adaptive"
    alt = ROOT/rel/f"seed_{seed}/fedavg"
    planfile, rounds = ref/"plan.json", ref/"rounds.csv"
    stamp = ROOT/rel/"fedavg/preparation.json"
    prep = load(stamp)
    require(load(planfile)["rounds_sha256"] == digest(rounds) and
            load(planfile)["discovery_sha256"] == prep["discovery_sha256"] == digest(base/"discovery.json")
            and load(alt/"run.json")["preparation_sha256"] == digest(stamp)
            and load(alt/"run.json")["control_sha256"] == digest(ref/"run.json"), ref)
    schedule = read_csv(rounds)
    require(len(schedule)==200, rounds)
    total = int(schedule[0]["init_bytes"])
    clock = float(schedule[0]["init_s"])
    costs = [(total,clock)]
    for i,r in enumerate(schedule,1):
        total += sum(float(r[k]) for k in ("up_bytes","down_bytes","d2d_bytes"))
        clock += float(r["round_s"])
        require(int(r["round"])==i and total == float(r["cumulative_bytes"]) and
                isclose(clock, float(r["cumulative_s"]), abs_tol=1e-6), (rounds,i))
        costs.append((int(total),clock))
    overhead = extra(ds, fold, seed, base, prep, schedule)
    points = {}
    for arm, path in zip(ARMS,(ref,alt),strict=True):
        row = index[ds,fold,seed,arm]
        meta = load(path/"run.json")
        require(digest(path/"run.json")==row["run_sha256"] and
                digest(path/"curve.csv")==meta["curve_sha256"]==row["curve_sha256"] and
                digest(planfile)==row["plan_sha256"]==load(ref/"run.json")["plan_sha256"] and
                meta["batch_sha256"]==load(ref/"run.json")["batch_sha256"]==row["batch_sha256"], path)
        curve = read_csv(path/"curve.csv")
        require([int(p["round"]) for p in curve]==list(range(0,201,10)), path)
        points[arm] = []
        for p in curve:
            t = int(p["round"])
            b, s = costs[t]
            if arm=="fedavg":
                b += overhead["extra_bytes"]
                s += overhead["extra_s"]
            points[arm].append(dict(round=t, accuracy_pct=100*float(p["accuracy"]), mib=b/2**20, seconds=s))
    return points,overhead


def summarize(data):
    both = [x for x in data if all(x[a+"_round"] is not None for a in ARMS)]
    result = dict(n=len(data), paired=len(both))
    for a in ARMS:
        result[a+"_hits"] = sum(x[a+"_round"] is not None for x in data)
    for k in ("round","mib","seconds"):
        a,b = ("first_"+k,"fedavg_"+k)
        for field in (a,b):
            result[field] = mean(x[field] for x in both) if both else None
        result[k+"_savings_pct"] = (100*(1-result[b]/result[a]) if result[a] else None)
        result[k+"_wins"] = sum(x[b]<x[a] for x in both)
    result["joint_wins"] = sum(all(x["fedavg_"+k]<x["first_"+k] for k in ("round","mib","seconds"))
                               for x in both)
    return result


def main():
    index = {(r["dataset"],int(r["fold"]),int(r["seed"]),r["policy"]):r
             for r in read_csv(ROOT/"tables/runs.csv")}
    rows, overheads, groups = [], [], defaultdict(list)
    for ds,n in plan.FOLDS.items():
        for f in range(n):
            for seed in plan.SEEDS:
                points, cost = replay(ds,f,seed,index)
                key = dict(dataset=ds,fold=f,seed=seed)
                overheads.append(dict(**key,**cost))
                for threshold in range(60,91):
                    for streak in (1,2):
                        r = dict(**key,target_pct=threshold,streak=streak)
                        for a in ARMS:
                            p = hit(points[a],threshold,streak)
                            for k in ("round","mib","seconds"):
                                r[a+"_"+k] = p[k] if p else None
                        rows.append(r)
                        groups[ds,threshold,streak].append(r)
    summary = [dict(dataset=d,target_pct=t,streak=s,**summarize(data)) for (d,t,s),data in groups.items()]
    for name,table in (("runs",rows),("overheads",overheads),("summary",summary)):
        write_csv(OUT/f"{name}.csv",table)


if __name__ == "__main__":
    main()
