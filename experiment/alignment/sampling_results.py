"""Audit the 2 x 3 interventions against the original adaptive run."""
from __future__ import annotations

import argparse
from itertools import product
from statistics import mean, stdev
import time

from experiment.alignment.sampling_audit import audit
from experiment.alignment.sampling_train import ROOT, WEIGHTS, SAMPLING, check, context, control, panel
from experiment.order.plan import BATCH, ROUNDS
from experiment.order.train import PANELS, require
from experiment.submission.common import digest, write_csv
from msl.protocol import SEEDS

ARMS = tuple(product(WEIGHTS, SAMPLING))


def collect(ds, fold):
    base, groups, catalog, _, manifest = panel(ds, fold)
    n = len(set().union(*catalog.values()))
    for seed in SEEDS:
        folder, selected, ref, baseline = control(ds, fold, seed, base, groups, catalog)
        histories = audit(base, ds, seed, catalog, selected)
        first = {}
        for version, sampler in ARMS:
            row = dict(dataset=ds, fold=fold, seed=seed, weights=version, sampler=sampler)
            if (version, sampler) == ("new", "random"):
                target, meta, curve = folder, ref, baseline
            else:
                target = ROOT / ds / f"fold_{fold}/seed_{seed}" / version / sampler
                expected = context(ds, fold, seed, version, sampler, folder, manifest)
                meta, curve = check(target, expected)
            records = histories[sampler]
            last = records[-1]
            require(all(meta[k] == last[k] for k in ("batch_sha256", "matched_rows", "seen_ids")), target)
            require(all(meta[k] == ref[k] for k in ("device", "gpu", "torch")), target)
            require(meta["total_rows"] == ROUNDS*BATCH, target)
            require(curve[:3] == first.setdefault(version, curve[:3]), "mismatched initial two cycles")
            points = []
            for m, r in zip(curve[1:], records, strict=True):
                require(int(m["round"]) == r["round"], target)
                points.append(dict(**row, **r, accuracy_pct=100*float(m["accuracy"]),
                                   macro_f1_pct=100*float(m["macro_f1"]), seen_pct=100*r["seen_ids"]/n))
            yield dict(**row, train_rows=n, distinct=last["seen_ids"], seen_pct=points[-1]["seen_pct"],
                       repeated=ROUNDS*BATCH-last["seen_ids"], max_uses=last["max_uses"],
                       class_tv_pct=100*last["class_tv"], matched_rows=last["matched_rows"],
                       accuracy_pct=points[-1]["accuracy_pct"], macro_f1_pct=points[-1]["macro_f1_pct"],
                       accuracy_20_pct=points[1]["accuracy_pct"], accuracy_100_pct=points[9]["accuracy_pct"],
                       batch_sha256=meta["batch_sha256"], curve_sha256=meta["curve_sha256"],
                       run_sha256=digest(target / "run.json"), plan_sha256=digest(folder / "plan.json")), points


def summarize(rows):
    summary, pairs = [], []
    for ds, folds in PANELS.items():
        data = [r for r in rows if r["dataset"] == ds]
        keyed = {(r["weights"], r["sampler"], r["fold"], r["seed"]): r for r in data}
        require(len(data) == len(keyed) == len(ARMS)*folds*len(SEEDS), ds)
        samples = {arm: [keyed[arm+(fold,seed)] for fold, seed in product(range(folds), SEEDS)] for arm in ARMS}
        for (v, s), group in samples.items():
            stats = {k: mean(r[k] for r in group) for k in ("accuracy_pct", "macro_f1_pct", "accuracy_20_pct",
                     "accuracy_100_pct", "seen_pct", "distinct", "repeated", "max_uses", "class_tv_pct")}
            summary.append(dict(dataset=ds, weights=v, sampler=s, runs=len(group), **stats,
                                accuracy_sd_pp=stdev(r["accuracy_pct"] for r in group)))
        contrasts = [((v,s), (v,"random")) for v in WEIGHTS for s in SAMPLING[1:]]
        contrasts += [(("old",s), ("new",s)) for s in SAMPLING]
        contrasts += [(("old",s), ("new","random")) for s in SAMPLING[1:]]
        for a,b in contrasts:
            matched = list(zip(samples[a], samples[b], strict=True))
            if a[1] == b[1]:
                require(all(l["batch_sha256"] == r["batch_sha256"] for l,r in matched), "encoder control")
            deltas = [l["accuracy_pct"]-r["accuracy_pct"] for l,r in matched]
            pairs.append(dict(dataset=ds, treatment="/".join(a), reference="/".join(b),
                              accuracy_pp=mean(deltas), macro_f1_pp=mean(l["macro_f1_pct"]-r["macro_f1_pct"]
                                                                        for l,r in matched),
                              wins=sum(x>0 for x in deltas), ties=deltas.count(0.), losses=sum(x<0 for x in deltas),
                              min_pp=min(deltas), max_pp=max(deltas)))
    return summary, pairs


def main(wait):
    end = time.monotonic()+wait
    pending = [(ds, i) for ds, k in PANELS.items() for i in range(k)]
    rows, points = [], []
    while pending:
        for ds, fold in pending:
            dest = ROOT / ds / f"fold_{fold}"
            if all((dest / f"seed_{seed}" / v / s / "run.json").exists()
                   for seed in SEEDS for v,s in ARMS[1:]):
                break
        else:
            require(time.monotonic() < end, f"missing runs for {pending}")
            time.sleep(3)
            continue
        for r, series in collect(ds, fold):
            rows.append(r)
            points.extend(series)
        print("Verified", ds, fold, flush=True)
        pending.remove((ds, fold))
    summary, pairs = summarize(rows)
    for name, data in (("runs", rows), ("curves", points), ("summary", summary), ("comparisons", pairs)):
        data.sort(key=lambda r: (list(PANELS).index(r["dataset"]),r.get("fold",0),r.get("seed",0),r.get("round",0)))
        write_csv(ROOT / "tables" / f"{name}.csv", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", type=float, default=0)
    main(parser.parse_args().wait)
