"""Check the physical replay and reconstruct all 150 aligned sample streams."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import product
from statistics import mean, stdev
import time

from experiment.alignment.coverage import audit_draws
from experiment.alignment.prepare import ROOT as FIXED, load_panel
from experiment.alignment.results import replay
from experiment.alignment.rotation import ROOT, POLICIES as NEW, fixed_policy
from experiment.alignment.rotation_train import schedule, verify
from experiment.alignment.train import POLICIES as OLD, validate_schedule
from experiment.order.plan import BATCH, PERIOD, ROUNDS, inputs, selection_digest
from experiment.order.train import PANELS, read, require
from experiment.submission.common import digest, read_csv, write_csv
from msl.evaluation.csv import validate_formal_csv
from msl.protocol import SEEDS

POLICIES = OLD + NEW
CONTRASTS = [("rotate_shuffle", "shuffle"), ("rotate_cycle", "cycle"),
             ("adaptive", "cycle"), ("adaptive", "rotate_cycle"),
             ("rotate_cycle", "rotate_shuffle"), ("adaptive", "rotate_shuffle")]


def load_trajectory(ds, fold, seed, policy, groups, catalog):
    context = dict(dataset=ds, fold=fold, seed=seed, policy=policy, mode="aligned")
    base = FIXED / ds / f"fold_{fold}"
    control = base / f"seed_{seed}"
    if policy in OLD:
        directory = control / policy
        plan = read(directory / "plan.json")
        path = directory / "rounds.csv"
        rows = read_csv(path)
        require(plan["discovery_sha256"] == digest(base / "discovery.json")
                and plan["rounds_sha256"] == digest(path) and
                plan["selection_sha256"] == selection_digest(rows), directory)
        selected = validate_schedule(rows, groups, catalog)
        dest = directory / "aligned"
        meta = read(dest / "run.json")
        require(all(meta[k] == v for k, v in context.items()) and
                meta["plan_sha256"] == digest(directory / "plan.json") and
                meta["curve_sha256"] == digest(dest / "curve.csv"), dest)
        scores = validate_formal_csv(dest / "curve.csv")
    else:
        directory, selected = schedule(ds, fold, seed, policy, groups, catalog)
        dest = directory
        meta, scores = verify(directory, control / fixed_policy(policy), context)
        rows = read_csv(directory / "rounds.csv")
    return dict(selected=selected, rows=rows, meta=meta, scores=scores, directory=directory,
                run_sha256=digest(dest / "run.json"))


def paired(ds, fold, seed, groups, catalog):
    base = FIXED / ds / f"fold_{fold}"
    info, stages, world, _ = inputs(ds, fold, seed)
    require(info["groups"] == groups, "mispaired world")
    n = read(base / "discovery.json")["counts"]["train"]
    traces = {p: load_trajectory(ds, fold, seed, p, groups, catalog) for p in POLICIES}
    draws = audit_draws(base, ds, seed, catalog, {p: t["selected"] for p, t in traces.items()})
    reference = traces["shuffle"]["rows"]
    budget = float(reference[99]["cumulative_s"])
    for p in NEW:
        q = fixed_policy(p)
        require(draws[p][0] == draws[q][0], "first-cycle samples differ")
        require(draws[p][1]["reachable_ids"] == n, "unreachable IDs after two cycles")
    require(draws["rotate_cycle"][:2] == draws["adaptive"][:2] and
            traces["rotate_cycle"]["scores"][:3] == traces["adaptive"]["scores"][:3],
            "different starts for cost-aware policies")
    for policy, trace in traces.items():
        meta, rows, scores = trace["meta"], trace["rows"], trace["scores"]
        path = trace["directory"] / "rounds.csv"
        observed = draws[policy]
        require(all(meta[k] == observed[-1][k] for k in ("batch_sha256", "matched_rows", "seen_ids"))
                and meta["matched_rows"] == meta["total_rows"] == BATCH*ROUNDS, path)
        clock = replay(rows, stages, world, path)
        visits = Counter(trace["selected"])
        # Upload, download, initialization and server side are identical across
        # policies. New participant choices change D2D assignments and traffic.
        total = int(rows[0]["init_bytes"])
        for row, ref in zip(rows, reference, strict=True):
            require(all(float(row[k]) == float(ref[k]) for k in
                        ("init_s", "init_bytes", "catalog_bytes", "up_bytes", "down_bytes", "server_s", "sync_s")), path)
            total += sum(float(row[k]) for k in ("up_bytes", "down_bytes", "d2d_bytes"))
            require(total == float(row["cumulative_bytes"]), path)
        key = dict(dataset=ds, fold=fold, seed=seed, policy=policy)
        points = []
        zero = dict(round=0, period_reachable_ids=0, period_seen_ids=0, new_ids=0, reachable_ids=0,
                    seen_ids=0, matched_rows=0, batch_sha256="")
        for score, stats in zip(scores, [zero, *observed], strict=True):
            i = int(score["round"])
            require(i == stats["round"], path)
            cold = float(rows[i-1]["cumulative_s"]) if i else clock["init_s"]
            points.append(dict(**key, **stats, cold_s=cold, warm_s=cold-clock["init_s"],
                               accuracy_pct=100*float(score["accuracy"]), macro_f1_pct=100*float(score["macro_f1"]),
                               seen_pct=100*stats["seen_ids"]/n, reachable_pct=100*stats["reachable_ids"]/n))
        last = max((v for v in points if v["cold_s"] <= budget), key=lambda v: v["round"])
        yield dict(**key, **clock, train_rows=n, tuples=len(visits), min_visits=min(visits.values()),
                   max_visits=max(visits.values()), matched_rows=meta["matched_rows"],
                   seen_pct=points[-1]["seen_pct"], reachable_pct=points[2]["reachable_pct"],
                   accuracy_pct=points[-1]["accuracy_pct"], macro_f1_pct=points[-1]["macro_f1_pct"],
                   deadline_s=budget, budget_round=last["round"], budget_accuracy_pct=last["accuracy_pct"],
                   world_hash=info["world_hash"], batch_sha256=meta["batch_sha256"],
                   curve_sha256=meta["curve_sha256"], rounds_sha256=digest(path), run_sha256=trace["run_sha256"]), points


def summarize(records):
    summary, comparisons = [], []
    for ds, n in PANELS.items():
        rows = [r for r in records if r["dataset"] == ds]
        lookup = {(r["policy"], r["fold"], r["seed"]): r for r in rows}
        keys = list(product(range(n), SEEDS))
        require(len(rows) == len(lookup) == len(keys)*len(POLICIES), "missing or repeated runs")
        by_policy = {p: [lookup[p, f, s] for f, s in keys] for p in POLICIES}
        for p, items in by_policy.items():
            vals = {k: mean(r[k] for r in items) for k in
                    ("seen_pct", "reachable_pct", "accuracy_pct", "macro_f1_pct", "warm_s", "cold_s",
                     "budget_round", "budget_accuracy_pct", "d2d_saved_s", "pairs")}
            summary.append(dict(dataset=ds, policy=p, runs=len(items), **vals,
                                accuracy_sd_pp=stdev(r["accuracy_pct"] for r in items)))
        for p, q in CONTRASTS:
            a, b = by_policy[p], by_policy[q]
            diff = [x["accuracy_pct"] - y["accuracy_pct"] for x, y in zip(a, b, strict=True)]
            comparisons.append(dict(dataset=ds, policy=p, reference=q, accuracy_pp=mean(diff),
                                    wins=sum(v > 0 for v in diff), ties=diff.count(0.), losses=sum(v < 0 for v in diff),
                                    warm_saved_pct=100*(1-sum(x["warm_s"] for x in a)/sum(y["warm_s"] for y in b)),
                                    seen_pp=mean(x["seen_pct"]-y["seen_pct"] for x, y in zip(a,b,strict=True)),
                                    budget_pp=mean(x["budget_accuracy_pct"]-y["budget_accuracy_pct"]
                                                   for x,y in zip(a,b,strict=True))))
    return summary, comparisons


def aggregate(wait):
    end = time.monotonic() + wait
    pending = list(PANELS.items())
    runs, curves = [], []
    panels = [(ds, fold) for ds, count in pending for fold in range(count)]
    while panels:
        for ds, fold in panels:
            dest = ROOT / ds / f"fold_{fold}"
            if all((dest / f"seed_{s}" / p / "run.json").exists() for s, p in product(SEEDS, NEW)):
                break
        else:
            require(time.monotonic() < end, f"incomplete training panels: {panels}")
            time.sleep(2)
            continue
        groups, catalog = load_panel(FIXED / ds / f"fold_{fold}", ds, fold)
        for seed in SEEDS:
            for record, points in paired(ds, fold, seed, groups, catalog):
                runs.append(record)
                curves.extend(points)
        panels.remove((ds, fold))
        print("Verified", ds, fold, flush=True)
    summary, comparisons = summarize(runs)
    for name, values in (("summary", summary), ("comparisons", comparisons), ("runs", runs), ("curves", curves)):
        values.sort(key=lambda r: (list(PANELS).index(r["dataset"]), r.get("fold", 0), r.get("seed", 0),
                                   POLICIES.index(r["policy"]), r.get("round", 0)))
        write_csv(ROOT / "tables" / f"{name}.csv", values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", type=float, default=0)
    aggregate(parser.parse_args().wait)
