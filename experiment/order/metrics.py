"""Verify matched order experiments and summarize their measured checkpoints.

All deadlines and time-to-target values include startup. first5_s, first10_s
and warm_s exclude startup. Gains and savings are positive when a policy
improves on shuffle. Percentage savings compare paired mean durations.
Summary wins count matched fold/seed pairs. Missing observations stay empty.
An experiment with cycle.json adds a fixed ten-round participant schedule.
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, stdev


ROOT = Path("outputs/order-v2")
FOLDS = {"pamap2": 1, "dsads": 4, "cremad": 5}
SEEDS = (101, 202, 303)
EXTRA_SEEDS = range(1001, 1031)
POLICIES = ("shuffle", "fast", "dynamic", "joint")
BUDGETS = (5, 10, 50, 100, 200)
METRICS = ("accuracy", "macro_f1", "weighted_f1")
CLOCK = ("first5_s", "first10_s", "warm_s", "cold_s")
STATS = ("init_s", *CLOCK, "select_s", "search_s", "pairs", "d2d_rounds", "d2d_bytes", "d2d_MB")
ROUND_FIELDS = ("round", "selected", "pairs", "d2d_bytes", "select_s", "search_s", "round_s", "cumulative_s")


def require(ok, where):
    if not ok:
        raise ValueError(where)


def policies(root, source=None):
    """Keep legacy experiments independent of the optional fifth policy."""
    path = root / "cycle.json"
    if not path.exists():
        return POLICIES
    config = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(config, dict) and config.get("policy") == "cycle"
            and type(config.get("version")) is int and config["version"] == 1
            and type(config.get("period")) is int and config["period"] == 10
            and type(config.get("nominal_fading_power")) in (float, int)
            and config["nominal_fading_power"] == 1., path)
    if source is not None:
        source(path)
        if "base_inputs_sha256" in config:
            source(root / "base_inputs.csv", config["base_inputs_sha256"])
    return (*POLICIES, "cycle")


def read(path):
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fields = reader.fieldnames or []
    require(rows and len(fields) == len(set(fields)) and all(None not in r and None not in r.values()
                                                            for r in rows), path)
    return rows


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def scores(path, rounds):
    rows = read(path)
    require(tuple(rows[0]) == ("round", *METRICS) and [int(r["round"]) for r in rows] == list(rounds), path)
    result = {}
    for r in rows:
        values = {k + "_pct": 100 * float(r[k]) for k in METRICS}
        require(all(0 <= v <= 100 for v in values.values()), path)
        result[int(r["round"])] = values
    return result


def nonnegative(value, where):
    x = float(value)
    require(math.isfinite(x) and x >= 0, where)
    return x


def clock(path, plan, local=None):
    rows = read(path)
    require(set(ROUND_FIELDS) <= rows[0].keys() and [int(r["round"]) for r in rows] == list(range(1, 201)), path)
    order = "\n".join(r["selected"] for r in rows)
    require(sha256(order.encode()).hexdigest() == plan["selection_sha256"], (path, "selection_sha256"))
    times = [nonnegative(plan["init_s"], path)]
    warm = select = search = 0.
    pairs = payload = d2d_rounds = 0
    clients = Counter()
    local_s = device_s = 0.
    if local is not None:
        require(len(local) == len(rows), path)
    size = len(rows[0]["selected"].split())
    groups = plan.get("groups")
    if plan.get("policy") == "cycle":
        require(groups and plan.get("period", 10) == 10 and {"setup_s", "score_s"} <= rows[0].keys(),
                (path, "cycle schedule"))
        # Only participants and nominal costs repeat. Realized channels, D2D
        # choices and elapsed times can change in every round.
        first = [r["selected"] for r in rows[:10]]
        require([r["selected"] for r in rows] == first * 20, (path, "cycle order"))
        predicted = [nonnegative(r["score_s"], path) for r in rows]
        require(predicted == sorted(predicted[:10]) * 20, (path, "cycle scores"))
        for i, r in enumerate(rows, 1):
            setup = nonnegative(r["setup_s"], path)
            require((setup > 0) == (i == 1) and setup <= float(r["select_s"]), (path, i, "cycle setup"))
    if groups is not None:
        signature = sha256(json.dumps(groups, sort_keys=True, allow_nan=False).encode()).hexdigest()
        require(signature == plan.get("groups_sha256", signature)
                and Counter(groups.values()) == dict.fromkeys(range(size), 10), path)
    traffic = "cumulative_bytes" in rows[0]
    if traffic:
        volume_sum = nonnegative(plan["init_up"], path)+nonnegative(plan["init_down"], path)
    for i, r in enumerate(rows, 1):
        context = (path, i)
        ids = r["selected"].split()
        require(0 < size == len(ids) == len(set(ids)) and " ".join(ids) == r["selected"], context)
        clients.update(ids)
        if groups is not None:
            require([groups.get(c) for c in ids] == list(range(size)), context)
            if i % 10 == 0:
                require(clients == dict.fromkeys(groups, i//10), (context, "rotation"))
        n, volume = int(r["pairs"]), nonnegative(r["d2d_bytes"], context)
        require(0 <= n <= size//2 and volume.is_integer() and bool(n) == bool(volume), context)
        if "plan" in r:
            links = json.loads(r["plan"])
            participants = [c for owner, helper, cut in links for c in (owner, helper)]
            require(len(links) == n and len(set(participants)) == 2*n and set(participants) <= set(ids), context)
        if traffic:
            volume_sum += volume + sum(nonnegative(r[k], context) for k in ("up_bytes", "down_bytes"))
            require(volume_sum == float(r["cumulative_bytes"]), context)
        a, b, elapsed, total = [nonnegative(r[k], context) for k in ROUND_FIELDS[4:]]
        require(elapsed > 0 and a+b <= elapsed+1e-10 and total > times[-1], context)
        more = ("coordinate_s", "device_network_s", "server_s", "sync_s")
        if all(k in r for k in more):
            parts = a+b+sum(nonnegative(r[k], context) for k in more)
            require(math.isclose(elapsed, parts, rel_tol=1e-10, abs_tol=1e-10), context)
        if local is not None:
            counterpart = local[i-1]
            t = nonnegative(counterpart["local_network_s"], context)
            actual = float(r["device_network_s"])
            require(int(counterpart["round"]) == i and counterpart["selected"] == r["selected"]
                    and counterpart["world_hash"] == plan["world_hash"]
                    and counterpart["stages_sha256"] == plan["stages_sha256"]
                    and float(counterpart["device_network_s"]) == actual
                    and (n or t == actual) and t > 0, (context, "D2D replay"))
            local_s += t
            device_s += actual
        warm += elapsed
        require(math.isclose(total, times[0]+warm, rel_tol=1e-10, abs_tol=1e-10), context)
        times.append(total)
        select += a
        search += b
        pairs += n
        payload += int(volume)
        d2d_rounds += n > 0
    require(plan.get("total_s", times[-1]) == times[-1], path)
    if traffic:
        require(plan.get("total_bytes", volume_sum) == volume_sum, path)
    record = dict(init_s=times[0], first5_s=times[5]-times[0], first10_s=times[10]-times[0],
                  warm_s=warm, cold_s=times[-1], select_s=select, search_s=search, pairs=pairs,
                  d2d_rounds=d2d_rounds, d2d_bytes=payload, d2d_MB=payload/1e6, clients_per_round=size)
    if local is not None:
        record.update(local_network_s=local_s, device_network_s=device_s, d2d_saved_s=local_s-device_s,
                      overhead_s=select+search, other_s=warm-device_s-select-search)
    return times, record, clients


@dataclass
class Trace:
    record: dict
    times: list
    scores: dict
    clients: Counter
    plan: dict


def verify(folder, key, source, local=None):
    plan_path, run_path = folder / "plan.json", folder / "run.json"
    plan, run = (json.loads(p.read_text()) for p in (plan_path, run_path))
    require(all(plan[k] == run[k] == v for k, v in key.items()), folder)
    source(run_path)
    source(plan_path, run["plan_sha256"])
    for name, info in (("rounds", plan), ("curve", run), ("early", run)):
        source(folder / f"{name}.csv", info[name+"_sha256"])
    require(run["selection_sha256"] == plan["selection_sha256"], folder)
    times, record, clients = clock(folder / "rounds.csv", plan, local)
    formal = scores(folder / "curve.csv", range(0, 201, 10))
    early = scores(folder / "early.csv", range(11))
    require(all(early[i] == formal[i] for i in (0, 10)), (folder, "early checkpoints"))
    reference = folder / "reference.csv"
    if reference.exists() or run.get("reference_sha256"):
        require(key["policy"] == "shuffle", reference)
        source(reference, run["reference_sha256"])
        require(run["curve_sha256"] == run["reference_sha256"] == run.get("original_sha256", run["curve_sha256"])
                and scores(reference, range(0, 201, 10)) == formal, reference)
    trained = 0 if run["reused_from"] else (10 if reference.exists() else 200)
    require(trained == run.get("trained_rounds", trained), folder)
    for field in (plan["world_hash"], run["weights_sha256"]):
        require(isinstance(field, str) and field, folder)
    record = dict(**key, **formal[200], **record, world_hash=plan["world_hash"], weights_sha256=run["weights_sha256"],
                  decision_fold=plan.get("decision_fold"), trained_rounds=trained,
                  selection_sha256=run["selection_sha256"], reused_from=run["reused_from"],
                  reference_sha256=run.get("reference_sha256"), curve_sha256=run["curve_sha256"],
                  early_sha256=run["early_sha256"])
    return Trace(record, times, {**early, **formal}, clients, plan)


def paired(traces, folder):
    base = traces["shuffle"]
    for name, trace in traces.items():
        row = trace.record
        require(all(row[k] == base.record[k] for k in ("world_hash", "weights_sha256", "clients_per_round")),
                (folder, name, "unmatched inputs"))
        common = ("groups", "stages_sha256", "batch_size", "period", "init_s", "sources",
                  "server_s", "aggregation_s", "sync_bytes", "pretrain_s", "fingerprint_s",
                  "discovery_s", "init_network_s", "init_up", "init_down")
        require(all(trace.plan.get(k) == base.plan.get(k) for k in common), (folder, name, "unmatched plan"))
        require(trace.clients == base.clients, (folder, name, "client counts"))
        require(trace.scores[0] == base.scores[0], (folder, name, "unmatched initialization"))
        seen = {name}
        parent = row["reused_from"]
        while parent not in ("", None):
            require(parent in traces and parent not in seen, (folder, name, "invalid reuse source"))
            seen.add(parent)
            other = traces[parent].record
            require(all(row[k] == other[k] for k in ("selection_sha256", "curve_sha256", "early_sha256")),
                    (folder, name, "reuse mismatch"))
            parent = other["reused_from"]


def observe(trace, deadline):
    """At most 200 rounds. Never attribute a checkpoint to a later unmeasured round."""
    completed = bisect_right(trace.times, deadline)-1
    if completed < 0:
        return dict(completed_round=None, observed_round=None, observed_s=None, accuracy_pct=None)
    point = max(i for i in trace.scores if i <= completed)
    return dict(completed_round=completed, observed_round=point, observed_s=trace.times[point],
                accuracy_pct=trace.scores[point]["accuracy_pct"])


def first_hit(trace, threshold):
    i = next((i for i in sorted(trace.scores) if trace.scores[i]["accuracy_pct"] >= threshold), None)
    return i, None if i is None else trace.times[i]


def collect(tables, key, trace, base):
    row, ref = trace.record, base.record
    gains = {k+"_gain_pp": row[k+"_pct"]-ref[k+"_pct"] for k in METRICS}
    savings = {k[:-2]+"_saved_s": ref[k]-row[k] for k in CLOCK}
    tables["runs"].append(dict(**row, **gains, **savings))
    for i in sorted(trace.scores):
        tables["curves"].append(dict(**key, round=i, cumulative_s=trace.times[i], **trace.scores[i]))
    for i in BUDGETS:
        deadline = base.times[i]
        obs = observe(trace, deadline)
        own, rival = obs["accuracy_pct"], base.scores[i]["accuracy_pct"]
        tables["budgets"].append(dict(**key, shuffle_round=i, deadline_s=deadline, **obs,
                                     shuffle_accuracy_pct=rival, accuracy_gain_pp=None if own is None else own-rival))
    for target in ((80, 75, 70) if key["dataset"] == "cremad" else (80, 75)):
        idx, t = first_hit(trace, target)
        idx0, t0 = first_hit(base, target)
        both = t is not None and t0 is not None
        tables["targets"].append(dict(**key, target_pct=target, role="primary" if target == 80 else "exploratory",
                                     first_round=idx, first_s=t, shuffle_first_round=idx0, shuffle_first_s=t0,
                                     paired=both, paired_saved_s=t0-t if both else None))


def avg(rows, field):
    return mean(r[field] for r in rows) if rows else None


def counts(rows, field, prefix=""):
    values = [r[field] for r in rows]
    wins = sum(v > 1e-10 for v in values)
    losses = sum(v < -1e-10 for v in values)
    return {prefix+"wins": wins, prefix+"ties": len(values)-wins-losses, prefix+"losses": losses}


def outcomes(rows):
    result = {k: avg(rows, k) for k in STATS}
    if "local_network_s" in rows[0]:
        for k in ("local_network_s", "device_network_s", "d2d_saved_s", "overhead_s", "other_s"):
            result[k] = avg(rows, k)
    for metric in METRICS:
        field, gain = metric+"_pct", metric+"_gain_pp"
        result.update({field: avg(rows, field), gain: avg(rows, gain)})
        result.update(counts(rows, gain, metric+"_"))
        folds = sorted({r["fold"] for r in rows})
        fold_means = [avg([r for r in rows if r["fold"] == f], field) for f in folds]
        result[metric+"_sd_fold"] = stdev(fold_means) if len(folds) > 1 else None
    for key in CLOCK:
        prefix = key[:-2]
        field = prefix+"_saved_s"
        saved = avg(rows, field)
        result[field] = saved
        result[prefix+"_saved_pct"] = 100*saved/(result[key]+saved)
        result.update(counts(rows, field, prefix+"_"))
    return result


def budgets(rows):
    valid = [r for r in rows if r["observed_round"] is not None]
    fields = ("completed_round", "observed_round", "observed_s", "accuracy_pct", "shuffle_accuracy_pct",
              "accuracy_gain_pp")
    return dict(deadline_s=avg(rows, "deadline_s"), observed_count=len(valid),
                coverage_pct=100*len(valid)/len(rows), completed_200=sum(r["completed_round"] == 200 for r in valid),
                **{k: avg(valid, k) for k in fields}, **counts(valid, "accuracy_gain_pp"))


def targets(rows):
    hits = [r for r in rows if r["first_s"] is not None]
    other = sum(r["shuffle_first_s"] is not None for r in rows)
    both = [r for r in rows if r["paired"]]
    saved, base = avg(both, "paired_saved_s"), avg(both, "shuffle_first_s")
    return dict(hits=len(hits), coverage_pct=100*len(hits)/len(rows),
                shuffle_hits=other, shuffle_coverage_pct=100*other/len(rows),
                first_s=avg(rows, "first_s") if len(rows) == len(hits) else None,
                paired_count=len(both), paired_first_s=avg(both, "first_s"), paired_shuffle_first_s=base,
                paired_saved_s=saved, paired_saved_pct=100*saved/base if base else None,
                **counts(both, "paired_saved_s", "paired_"))


def summarize(tables):
    for raw, prefix, cols, reduce in (("runs", "", (), outcomes), ("budgets", "budget_", ("shuffle_round",), budgets),
                                     ("targets", "target_", ("target_pct", "role"), targets)):
        for suffix, level in (("summary", ()), ("folds", ("fold",)), ("seeds", ("seed",))):
            keys = ("dataset", *level, "policy", *cols)
            groups = defaultdict(list)
            for row in tables[raw]:
                groups[tuple(row[k] for k in keys)].append(row)
            for values, rows in groups.items():
                tables[prefix+suffix].append(dict(**dict(zip(keys, values)), runs=len(rows), **reduce(rows)))


def scenario_clocks(tables, root, datasets, source, active):
    """Keep the extra timing-only worlds separate from the paired training records."""
    clocks = ("first5_s", "first10_s", "warm_s", "excluding_decisions_s")
    for name in datasets:
        records = defaultdict(list)
        seen = set()
        fixed = json.loads((root / name / "fold_0/seed_101/shuffle/plan.json").read_text())
        for seed in EXTRA_SEEDS:
            folder = root / "scenarios" / name / f"seed_{seed}"
            stamp = folder / "world.json"
            source(stamp)
            info = json.loads(stamp.read_text())
            require(info["seed"] == seed and info["dataset"] == name and info["init_s"] == 0.
                    and info["world_hash"] not in seen and set(info["policies"]) == set(active), folder)
            seen.add(info["world_hash"])
            require(all(info[k] == fixed[k] for k in ("groups", "stages_sha256", "groups_sha256",
                        "server_s", "aggregation_s", "sync_bytes")), folder)
            runs = {}
            for policy in active:
                path = folder / f"{policy}.csv"
                meta = info["policies"][policy]
                source(path, meta["rounds_sha256"])
                require(all(info[k] == meta[k] for k in info.keys() & meta.keys()), (path, "world mismatch"))
                times, row, _ = clock(path, {**info, **meta, "policy": policy})
                row["excluding_decisions_s"] = row["warm_s"] - row["select_s"] - row["search_s"]
                if policy == "shuffle":
                    deadline = times[5]
                row["completed_at_5"] = bisect_right(times, deadline)-1
                runs[policy] = row
            best = min(r["warm_s"] for r in runs.values())
            for policy, row in runs.items():
                savings = {k[:-2]+"_saved_s": runs["shuffle"][k]-row[k] for k in clocks}
                entry = dict(dataset=name, seed=seed, world_hash=info["world_hash"], policy=policy,
                             fastest=int(row["warm_s"] == best), **row, **savings)
                tables["scenario_runs"].append(entry)
                records[policy].append(entry)
        for policy, rows in records.items():
            out = dict(dataset=name, policy=policy, worlds=len(rows), fastest=sum(r["fastest"] for r in rows),
                       completed_at_5=avg(rows, "completed_at_5"))
            for k in clocks:
                gain = k[:-2]+"_saved_s"
                out[k] = avg(rows, k)
                out[gain] = avg(rows, gain)
                out[k[:-2]+"_saved_pct"] = 100*out[gain]/avg(records["shuffle"], k)
                out.update(counts(rows, gain, k[:-2]+"_"))
            tables["scenario_summary"].append(out)


def aggregate(root, datasets=tuple(FOLDS), out=None):
    tables = defaultdict(list)

    def source(path, expected=None):
        digest = sha256(path.read_bytes()).hexdigest()
        require((expected is None and path.name in ("run.json", "no_d2d.csv", "world.json", "cycle.json"))
                or expected == digest, path)
        tables["inputs"].append(dict(source=path.relative_to(root), sha256=digest))

    active = policies(root, source)
    local = defaultdict(list)
    ablation = root / "no_d2d.csv"
    if ablation.exists():
        source(ablation)
        for row in read(ablation):
            key = row["dataset"], int(row["seed"]), row["policy"]
            require(key[0] in FOLDS and key[1] in SEEDS and key[2] in active, key)
            local[key].append(row)
    for name in datasets:
        for fold in range(FOLDS[name]):
            weights = set()
            for seed in SEEDS:
                folder = root / name / f"fold_{fold}" / f"seed_{seed}"
                keys = {p: dict(dataset=name, fold=fold, seed=seed, policy=p) for p in active}
                traces = {p: verify(folder / p, key, source, local[name, seed, p] if local else None)
                          for p, key in keys.items()}
                paired(traces, folder)
                weights.add(traces["shuffle"].record["weights_sha256"])
                for p, key in keys.items():
                    collect(tables, key, traces[p], traces["shuffle"])
            require(len(weights) == 1, (name, fold, "inconsistent weights across seeds"))
            manifest = folder.parent / "weights.json"
            if manifest.exists() or "groups" in traces["shuffle"].plan:
                source(manifest, next(iter(weights)))
    summarize(tables)
    if (root / "scenarios").is_dir():
        scenario_clocks(tables, root, datasets, source, active)
    for table, rows in tables.items():
        write((out or root / "tables") / f"{table}.csv", rows)
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, help="defaults to ROOT/tables")
    parser.add_argument("--dataset", choices=FOLDS, action="append", help="default: verify all three datasets")
    args = parser.parse_args()
    results = aggregate(args.root, tuple(dict.fromkeys(args.dataset or FOLDS)), args.out)
    print("Verified", len(results["runs"]), "runs and", len(results["inputs"]), "input files")
