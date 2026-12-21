"""Check the initialization interventions and compute paired, fixed-round effects."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
from statistics import mean, stdev
import time

from experiment.alignment.prepare import ROOT as ALIGNED, load_panel
from experiment.alignment.reference_train import (
    POLICIES, ROOT, choose, clusters, configuration, context,
)
from experiment.alignment.sampling_train import check, control
from experiment.order.train import PANELS, read, require
from experiment.submission.common import digest, write_csv
from msl.protocol import SEEDS


def preparation(ds, fold, groups):
    """Count extra supervised optimizer steps and model transfers per deployment."""
    panel = ROOT / ds / f"fold_{fold}"
    scores = read(panel / "validation/preparation.json")["scores"]
    training = read(panel / "fedavg/preparation.json")["groups"]
    for policy in POLICIES:
        fedavg = policy == "fedavg"
        validation = policy == "validation"
        stats = training.values() if fedavg else scores.values() if validation else []
        uploads = sum(r["up_bytes"] for r in training.values()) if fedavg else 0
        downloads = sum(r["down_bytes"] for r in training.values()) if fedavg else 0
        if fedavg:
            for g, members in clusters(groups).items():
                r = training[str(g)]
                require(r["up_bytes"] == r["down_bytes"] == len(members)*r["rounds"]*r["state_bytes"],
                        "model traffic mismatch")
                require(r["steps"] == sum(c["steps"] for c in r["clients"]), "step mismatch")
                for c in r["clients"]:
                    s = scores[c["client_id"]]
                    require(c["samples"] == s["train_rows"]+s["validation_rows"], "local size mismatch")
        yield dict(dataset=ds, fold=fold, policy=policy, extra_steps=sum(r["steps"] for r in stats),
                   score_count=len(scores) if validation else 0, upload_bytes=uploads,
                   download_bytes=downloads, model_mib=(uploads+downloads)/2**20)


def collect(ds, fold):
    rel = Path(ds) / f"fold_{fold}"
    base = ALIGNED / rel
    groups, catalog = load_panel(base, ds, fold)
    configs = {p: configuration(base, ds, fold, groups, p) for p in POLICIES}
    scores = configs["validation"][2]
    distance = configs["centroid"][1]
    runs, curves, choices = [], [], []
    for seed in SEEDS:
        folder, _, ref, baseline = control(ds, fold, seed, base, groups, catalog)
        identical = {}
        for policy in POLICIES:
            encoders, _, _, signature = configs[policy]
            refs = choose(groups, ds, fold, seed, policy, distance, scores)
            spec = context(ds, fold, seed, policy, refs, encoders, signature, folder)
            if policy == "first":
                target, meta, curve = folder, ref, baseline
            else:
                target = ROOT / rel / f"seed_{seed}" / policy
                meta, curve = check(target, spec)
            fields = ("torch", "gpu", "device", "matched_rows", "seen_ids", "total_rows", "batch_sha256")
            require(all(ref[k] == meta[k] for k in fields), target)
            key = tuple(spec["encoder_sha256"][refs[g]] for g in sorted(refs))
            require(identical.setdefault(key, curve) == curve, "identical initial states, different outcomes")
            label = dict(dataset=ds, fold=fold, seed=seed, policy=policy)
            for g, c in refs.items():
                joint = policy == "fedavg"
                choices.append(dict(**label, cluster=g, source="joint" if joint else c,
                                    validation_pct="" if joint else scores[c]*100,
                                    distance="" if joint else distance[c], encoder_sha256=spec["encoder_sha256"][c]))
            points = [dict(**label, round=int(m["round"]), accuracy_pct=100*float(m["accuracy"]),
                           macro_f1_pct=100*float(m["macro_f1"])) for m in curve]
            curves.extend(points)
            runs.append(dict(**label, accuracy_pct=points[-1]["accuracy_pct"],
                             macro_f1_pct=points[-1]["macro_f1_pct"],
                             accuracy_20_pct=points[2]["accuracy_pct"], accuracy_100_pct=points[10]["accuracy_pct"],
                             batch_sha256=meta["batch_sha256"], plan_sha256=ref["plan_sha256"],
                             curve_sha256=meta["curve_sha256"], run_sha256=digest(target / "run.json"),
                             matched_rows=meta["matched_rows"], seen_ids=meta["seen_ids"]))
    return runs, curves, choices, list(preparation(ds, fold, groups))


def paired(a, b):
    require(len(a) == len(b) and a, "empty or unmatched comparison")
    pairs = list(zip(a, b, strict=True))
    for x, y in pairs:
        require(all(x[k] == y[k] for k in ("dataset", "fold", "seed", "batch_sha256", "plan_sha256")),
                "unpaired reference experiment")
    changes = [x["accuracy_pct"]-y["accuracy_pct"] for x,y in pairs]
    return dict(runs=len(pairs), accuracy_pp=mean(changes),
                macro_f1_pp=mean(x["macro_f1_pct"]-y["macro_f1_pct"] for x,y in pairs),
                wins=sum(d>0 for d in changes), ties=changes.count(0.), losses=sum(d<0 for d in changes),
                min_pp=min(changes), max_pp=max(changes))


def summarize(rows):
    index = {(r["dataset"], r["fold"], r["seed"], r["policy"]): r for r in rows}
    expected = {(ds, f, s, p) for ds, n in PANELS.items() for f, s, p in product(range(n), SEEDS, POLICIES)}
    require(len(rows) == len(index) and index.keys() == expected, "missing or duplicate trajectory")
    summary, comparisons, folds = [], [], []
    for ds, count in PANELS.items():
        by_policy = {p: [index[ds, f, s, p] for f, s in product(range(count), SEEDS)] for p in POLICIES}
        for policy, group in by_policy.items():
            metrics = ("accuracy_pct", "macro_f1_pct", "accuracy_20_pct", "accuracy_100_pct")
            summary.append(dict(dataset=ds, policy=policy, runs=len(group),
                                accuracy_sd_pp=stdev(r["accuracy_pct"] for r in group),
                                **{k: mean(x[k] for x in group) for k in metrics}))
            for f in range(count):
                result = paired([index[ds, f, s, policy] for s in SEEDS],
                                [index[ds, f, s, "first"] for s in SEEDS])
                folds.append(dict(dataset=ds, fold=f, policy=policy, **result))
            for control_policy in POLICIES:
                if policy != control_policy:
                    comparisons.append(dict(dataset=ds, treatment=policy, reference=control_policy,
                                            **paired(group, by_policy[control_policy])))
    return summary, comparisons, folds


def main(wait=0):
    tables = {k: [] for k in ("runs", "curves", "choices", "costs")}
    pending = [(ds, fold) for ds, n in PANELS.items() for fold in range(n)]
    deadline = time.monotonic() + wait
    while pending:
        for ds, fold in pending:
            folder = ROOT / ds / f"fold_{fold}"
            if not all((folder / f"seed_{s}" / p / "run.json").exists()
                       for s,p in product(SEEDS, POLICIES[1:])):
                continue
            for table, new in zip(tables.values(), collect(ds, fold), strict=True):
                table.extend(new)
            print("Verified", ds, fold, flush=True)
            pending.remove((ds, fold))
            break
        else:
            require(time.monotonic() < deadline, f"missing runs for {pending}")
            time.sleep(5)
    for table in tables.values():
        table.sort(key=lambda r: (list(PANELS).index(r["dataset"]), r["fold"]))
    tables["summary"], tables["comparisons"], tables["folds"] = summarize(tables["runs"])
    for name, table in tables.items():
        write_csv(ROOT / "tables" / f"{name}.csv", table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", type=float, default=0, help="Seconds to wait for unfinished training.")
    main(parser.parse_args().wait)
