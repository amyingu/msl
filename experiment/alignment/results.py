"""Verify the paired runs, replay the D2D clocks and tabulate measured results."""
from __future__ import annotations

import argparse
from itertools import product
import json
from math import isclose
from pathlib import Path
from statistics import mean, stdev
import time

from experiment.alignment.audit_original import ARCHIVE
from experiment.alignment.prepare import ROOT, load_panel
from experiment.alignment.train import MODES, POLICIES, validate_schedule
from experiment.order.plan import BATCH, PERIOD, ROUNDS, inputs, selection_digest
from experiment.order.train import PANELS, read, require
from experiment.submission.common import digest, read_csv, write_csv
from experiment.submission.sensitivity import costs
from msl.evaluation.csv import validate_formal_csv
from msl.protocol import SEEDS

ARMS = ("original", "label_only", *MODES)
METRICS = ("accuracy", "macro_f1", "weighted_f1")


def replay(rows, stages, world, rounds_path):
    batches = dict.fromkeys(stages, BATCH)
    net_saved, warm = 0., 0.
    require(len(rows) == ROUNDS, rounds_path)
    init = float(rows[0]["cumulative_s"]) - float(rows[0]["round_s"])
    for i, row in enumerate(rows, 1):
        ids = row["selected"].split()
        plan = json.loads(row["plan"])
        require(int(row["round"]) == i and int(row["pairs"]) == len(plan), rounds_path)
        net, payload = costs(ids, plan, stages, batches, world, i)
        require(net == float(row["device_network_s"]) and payload == float(row["d2d_bytes"]), rounds_path)
        local, _ = costs(ids, [], stages, batches, world, i)
        net_saved += local - net
        dt = net + sum(float(row[k]) for k in ("server_s", "sync_s", "coordinate_s", "select_s", "search_s"))
        warm += dt
        require(isclose(dt, float(row["round_s"]), abs_tol=1e-9) and
                isclose(init + warm, float(row["cumulative_s"]), abs_tol=1e-9), rounds_path)
    return dict(init_s=init, warm_s=warm, cold_s=warm+init,
                pairs=sum(int(r["pairs"]) for r in rows), d2d_saved_s=net_saved,
                d2d_MB=sum(float(r["d2d_bytes"]) for r in rows)/1e6)


def extract(base, key, original, groups, catalog, discovery, env):
    """All input hashes, cyclic coverage, pairing, and time must agree before analysis."""
    ds, fold, seed, policy = key
    info, stages, world, _ = env
    require(info["groups"] == groups and discovery["isodata"]["exact_partition"] == "True", key)
    require(discovery["artifacts"]["dataset.pt"] == original["dataset_sha256"] and
            discovery["original_partition_sha256"] == original["partition_sha256"], key)
    sub = Path(f"seed_{seed}") / policy
    paired = []
    initial = []
    for aligned_protocol, folder in ((False, ARCHIVE / ds / f"fold_{fold}" / sub), (True, base / sub)):
        context = dict(dataset=ds, fold=fold, seed=seed, policy=policy)
        plan = read(folder / "plan.json")
        path = folder / "rounds.csv"
        rows = read_csv(path)
        require(all(plan[k] == v for k, v in context.items()) and plan["rounds_sha256"] == digest(path)
                and selection_digest(rows) == plan["selection_sha256"], path)
        if aligned_protocol:
            require(plan["discovery_sha256"] == digest(base / "discovery.json"), folder)
            validate_schedule(rows, groups, catalog)
            reachable = sum(int(r["common_ids"]) for r in rows[:PERIOD])
            require(int(rows[0]["catalog_bytes"]) == 16 * sum(map(len, catalog.values())), path)
        else:
            require(plan["world_hash"] == info["world_hash"] and original["plan_sha256"] == digest(folder / "plan.json")
                    and original["run_sha256"] == digest(folder / "run.json"), folder)
        measured = replay(rows, stages, world, path)
        n = int(original["train_rows"])
        for arm in (MODES if aligned_protocol else ("original", "label_only")):
            dest = folder if arm == "original" else base / sub / arm
            clock = measured.copy()
            run = read(dest / "run.json")
            curve = dest / "curve.csv"
            require(all(run[k] == v for k, v in context.items()) and run["curve_sha256"] == digest(curve)
                    and run["plan_sha256"] == digest(folder / "plan.json"), dest)
            scores = validate_formal_csv(curve)
            if arm != "original":
                initial.append((scores[0], run["device"], run["torch"], run.get("gpu")))
            if arm == "label_only":
                require(run["mode"] == arm and run["discovery_sha256"] == digest(base / "discovery.json")
                        and run["selection_sha256"] == plan["selection_sha256"], dest)
                # Identical historical decisions and hardware. Recompute startup
                # for the new local counts, excluding the optional ID catalog.
                start = read_csv(base / sub / "rounds.csv")[0]
                clock["init_s"] = float(start["init_s"]) - float(start["catalog_s"])
                clock["cold_s"] = clock["init_s"] + clock["warm_s"]
            audit = original if arm == "original" else run
            require(int(audit["total_rows"]) == BATCH * ROUNDS, dest)
            if aligned_protocol:
                require(run["mode"] == arm and run["matched_rows"] == (BATCH*ROUNDS if arm == "aligned" else 0)
                        and 0 < run["seen_ids"] <= reachable <= n, dest)
                paired.append((run["batch_sha256"], run["seen_ids"], scores[0]))
            stats = dict(**context, arm=arm, **clock, train_rows=n,
                         reachable_pct=100*reachable/n if aligned_protocol else "",
                         seen_pct=100*run["seen_ids"]/n if aligned_protocol else float(audit["seen_pct"]),
                         matched_rows=int(audit["matched_rows"]), total_rows=BATCH*ROUNDS,
                         accuracy_pct=100*float(scores[-1]["accuracy"]),
                         macro_f1_pct=100*float(scores[-1]["macro_f1"]),
                         weighted_f1_pct=100*float(scores[-1]["weighted_f1"]),
                         selection_sha256=plan["selection_sha256"], curve_sha256=run["curve_sha256"],
                         batch_sha256=run.get("batch_sha256", ""), run_sha256=digest(dest / "run.json"),
                         rounds_sha256=plan["rounds_sha256"], world_hash=info["world_hash"])
            points = []
            for score in scores:
                i = int(score["round"])
                warm = float(rows[i-1]["cumulative_s"]) - measured["init_s"] if i else 0.
                points.append(dict(**context, arm=arm, round=i, cold_s=clock["init_s"]+warm, warm_s=warm,
                                   **{k+"_pct": 100*float(score[k]) for k in METRICS}))
            yield stats, points
    require(paired[0] == paired[1] and initial[0] == initial[1] == initial[2], key)


def summarize(records):
    summary, pairs = [], []
    for ds in PANELS:
        runs = {(r["policy"], r["arm"], r["fold"], r["seed"]): r for r in records if r["dataset"] == ds}
        panels = list(product(range(PANELS[ds]), SEEDS))
        require(len(runs) == len(panels)*len(ARMS)*len(POLICIES), ds)
        for policy, arm in product(POLICIES, ARMS):
            items = [runs[policy, arm, f, s] for f, s in panels]
            values = {k: mean(row[k] for row in items) for k in (
                "accuracy_pct", "macro_f1_pct", "weighted_f1_pct", "warm_s", "cold_s", "pairs", "d2d_saved_s",
                "d2d_MB", "accuracy_at_100_pct", "checkpoint_at_100", "matched_rows", "total_rows")}
            summary.append(dict(dataset=ds, policy=policy, arm=arm, runs=len(items), **values,
                                accuracy_sd_pp=stdev(row["accuracy_pct"] for row in items),
                                matched_pct=100*values["matched_rows"]/values["total_rows"],
                                seen_pct=mean(r["seen_pct"] for r in items)))
        contrasts = [((p, "aligned"), (p, b)) for p in POLICIES for b in ("original", "label_only", "permuted")]
        contrasts += [((p, "label_only"), (p, "original")) for p in POLICIES]
        contrasts += [(("cycle", arm), ("shuffle", arm)) for arm in ARMS]
        for left, right in contrasts:
            a = [runs[left + (f, s)] for f, s in panels]
            b = [runs[right + (f, s)] for f, s in panels]
            deltas = [u["accuracy_pct"] - v["accuracy_pct"] for u, v in zip(a, b, strict=True)]
            pairs.append(dict(dataset=ds, method="/".join(left), reference="/".join(right),
                              accuracy_pp=mean(deltas), macro_f1_pp=mean(x["macro_f1_pct"] for x in a) -
                              mean(x["macro_f1_pct"] for x in b),
                              wins=sum(x > 0 for x in deltas), ties=deltas.count(0.), losses=sum(x < 0 for x in deltas),
                              warm_saved_pct=100*(1-sum(x["warm_s"] for x in a)/sum(x["warm_s"] for x in b)),
                              cold_saved_pct=100*(1-sum(x["cold_s"] for x in a)/sum(x["cold_s"] for x in b))))
    return summary, pairs


def aggregate(root, wait=0):
    deadline = time.monotonic() + wait
    audit = read_csv(root / "original.csv")
    original = {(r["dataset"], int(r["fold"]), int(r["seed"]), r["policy"]): r for r in audit}
    require(len(original) == len(audit) == sum(PANELS.values()) * len(SEEDS) * len(POLICIES), "audit rows")
    records, curves, overlap = [], [], []
    for ds, count in PANELS.items():
        for fold in range(count):
            base = root / ds / f"fold_{fold}"
            groups, catalog = load_panel(base, ds, fold)
            discovery = read(base / "discovery.json")
            for seed in SEEDS:
                env = inputs(ds, fold, seed)
                matched = []
                pools = []
                for policy in POLICIES:
                    key = (ds, fold, seed, policy)
                    folder = base / f"seed_{seed}" / policy
                    for arm in (*MODES, "label_only"):
                        marker = folder / arm / "run.json"
                        while not marker.exists() and time.monotonic() < deadline:
                            time.sleep(2)
                    matched.extend(extract(base, key, original[key], groups, catalog, discovery, env))
                    first = read_csv(folder / "rounds.csv")[:PERIOD]
                    pools.append({r["selected"]: int(r["common_ids"]) for r in first})
                # Each ID has one owner in each modality, so distinct tuples are disjoint.
                both = pools[0].keys() & pools[1].keys()
                intersection = sum(pools[0][t] for t in both)
                overlap.append(dict(dataset=ds, fold=fold, seed=seed, common_tuples=len(both),
                                    common_reachable_ids=intersection, shuffle_ids=sum(pools[0].values()),
                                    cycle_ids=sum(pools[1].values())))
                # A single matched deployment deadline, including startup. No interpolation.
                budget = next(p["cold_s"] for r, points in matched if r["policy"] == "shuffle" and
                                r["arm"] == "original" for p in points if p["round"] == 100)
                for row, points in matched:
                    last = max((p for p in points if p["cold_s"] <= budget), key=lambda p: p["round"])
                    records.append(dict(**row, deadline_s=budget, checkpoint_at_100=last["round"],
                                        accuracy_at_100_pct=last["accuracy_pct"]))
                    curves.extend(points)
            print("Verified", ds, fold, flush=True)
    summary, pairs = summarize(records)
    for name, rows in (("runs", records), ("curves", curves), ("summary", summary), ("comparisons", pairs),
                       ("overlap", overlap)):
        write_csv(root / "tables" / f"{name}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--wait", type=float, default=0, help="seconds to wait for training to finish")
    args = parser.parse_args()
    aggregate(args.root, args.wait)
