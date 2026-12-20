"""Verify HAR or CREMA-D evidence and compare round 200 on matched subjects and seeds.

Tables use percent except curves.csv, which preserves the raw [0, 1] metrics.
Each subject fold has equal weight, and each of its three seeds has equal
weight. CSFL-G is an execution policy sharing the isodata curve with MSL.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from itertools import product
from math import comb
from pathlib import Path
from statistics import mean, stdev

from msl.evaluation.csv import FIELDS, expected_rounds, validate_formal_csv


FOLDS = {"dsads": 4, "kuhar": 5}
CREMAD_FOLDS = {"cremad": 5}
# Total examples, subjects, classes and streams after documented exclusions.
PANEL = {"dsads": (9120, 8, 19, 3), "kuhar": (8979, 79, 8, 2), "cremad": (7438, 91, 6, 2)}
CREMAD_COUNTS = (1271, 1270, 1271, 1271, 1086, 1269)  # ANG, DIS, FEA, HAP, NEU, SAD
SEEDS = (101, 202, 303)
METRICS = FIELDS[1:]
FEDS = ("fedavg_lf", "cool_inspired")
INDEPENDENT = ("random", *FEDS, "mu_splitfed")
TRACE = {**{m: m for m in INDEPENDENT}, "csfl_g": "isodata", "msl": "isodata"}


def require(ok, info):
    if not ok:
        raise ValueError(info)


def read(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def check_folds(dataset, splits, folds=FOLDS):
    total, n_people, classes, streams = PANEL[dataset]
    require(len(splits) == folds[dataset], dataset)
    people, held = set(splits[0]["train_ids"] + splits[0]["test_ids"]), set()
    require(len(people) == n_people, dataset)
    if dataset == "cremad":
        require(people == set(range(1001, 1092)), dataset)
        require(splits[0]["modalities"] == ["audio", "video"], dataset)
    for i, split in enumerate(splits):
        context = dataset, i
        require((split["dataset"], split["fold"]) == context, context)
        require((split["rounds"], split["eval_every"], tuple(split["seeds"])) == (200, 10, SEEDS), context)
        require(set(split["methods"]) == set(TRACE.values()) and split["multiplier"] == 1, context)
        require(split["clients_per_modality"] == 10 and split["batch_size"] == 64, context)
        require(split["num_classes"] == classes and len(set(split["modalities"])) == streams, context)
        require(split["modalities"] == splits[0]["modalities"], context)
        require(split["source_sha256"] == splits[0]["source_sha256"], context)
        a, b = split["train_ids"], split["test_ids"]
        require(len(a) + len(b) == n_people and set(a + b) == people and held.isdisjoint(b), context)
        held.update(b)
        require(split["train"] + split["test"] == total, context)
        for side in ("train", "test"):
            counts = split[side + "_counts"]
            require(len(counts) == classes and min(counts) > 0 and sum(counts) == split[side], context)
    require(held == people and sum(s["test"] for s in splits) == total, dataset)
    # Each test fold is exactly the complement of its training fold.
    for j in range(classes):
        n = sum(s["test_counts"][j] for s in splits)
        if dataset == "cremad":
            require(n == CREMAD_COUNTS[j], (dataset, j))
        require(all(s["train_counts"][j] + s["test_counts"][j] == n for s in splits), (dataset, j))


def ari(truth, groups):
    """Recompute the adjusted Rand index from integer pair counts."""
    def pairs(labels):
        return sum(comb(n, 2) for n in Counter(labels).values())

    all_pairs = comb(len(truth), 2)
    true_pairs, pred_pairs = pairs(truth.values()), pairs(groups.values())
    joint = pairs((truth[c], groups[c]) for c in truth)
    expected = 2 * true_pairs * pred_pairs
    return (2 * joint * all_pairs - expected) / ((true_pairs + pred_pairs) * all_pairs - expected)


def discovery(split, path):
    names = split["modalities"]
    clients = read(path / "formal_modality.csv")
    truth = {r["client_id"]: r["true_modality_name"] for r in clients}
    expected = {f"client_{i:03d}": names[i // 10] for i in range(10 * len(names))}
    require(truth == expected and len(clients) == len(expected), path)
    require(all(int(r["true_modality_id"]) == names.index(truth[r["client_id"]]) for r in clients), path)
    grouped = defaultdict(dict)
    for row in read(path / "discovery/assignments.csv"):
        groups = grouped[row["method"]]
        require(row["client_id"] not in groups, path)
        groups[row["client_id"]] = int(row["pred_cluster"])
    audit = read(path / "discovery/metrics.csv")
    require(Counter(r["method"] for r in audit) == Counter(grouped.keys()) and "isodata" in grouped, path)
    for row in audit:
        groups = grouped[row["method"]]
        require(groups.keys() == truth.keys(), path)
        q = len(set(groups.values()))
        score = ari(truth, groups)
        require((int(row["true_q"]), int(row["q_hat"])) == (len(names), q), path)
        require(row["q_correct"] == str(q == len(names)), path)
        require(row["exact_partition"] == str(score == 1) and abs(float(row["ari"]) - score) < 1e-12, path)
    return truth, grouped["isodata"], audit


def routing(truth, groups):
    """Reconstruct MSL/MU's test panel under the original fixed-representative rule."""
    # Canonical slot IDs follow the sorted memberships' first client.
    ordered = list(dict.fromkeys(groups[c] for c in sorted(truth)))
    counts = [Counter(truth[c] for c in groups if groups[c] == g) for g in ordered]
    slots = {}
    for c in sorted(truth):
        slots.setdefault(truth[c], ordered.index(groups[c]))
    occupied = len(set(slots.values()))
    return dict(ari=ari(truth, groups), true_q=len(slots), q_hat=len(ordered),
                mixed_groups=sum(len(c) > 1 for c in counts),
                test_slots_used=occupied, test_slots_empty=len(ordered) - occupied,
                collisions=len(slots) - occupied, representatives_to_slots=json.dumps(slots),
                members_per_slot=json.dumps(counts))


def verify_fold(folder, split, source):
    """Verify the compact records, including the chain from discovery to each run."""
    name = split["dataset"]
    stamp = folder / "discovery.json"
    sha = source(stamp)
    info = json.loads(stamp.read_text())
    require((info["dataset"], info["fold"]) == (name, split["fold"]), stamp)
    panel = folder / "preparation" / name
    source(panel / "formal_modality.csv", split["artifacts"]["formal_modality.csv"])
    for rel in ("protocol.json", "training/M1/schedule_budget.csv",
                f"preparation/{name}/discovery/metrics.csv", f"preparation/{name}/discovery/assignments.csv"):
        source(folder / rel, info["artifacts"][rel])
    truth, groups, rows = discovery(split, panel)
    require(info["isodata"] == next(r for r in rows if r["method"] == "isodata"), stamp)
    budget = read(folder / "training/M1/schedule_budget.csv")
    q = len(set(groups.values()))
    require(Counter(r["method"] for r in budget) == Counter(split["methods"]), stamp)
    require(all(r["dataset"] == name and r["discovery_method"] == "isodata" and
                int(r["q_hat"]) == int(r["clients_per_round"]) == q for r in budget), stamp)
    return sha, truth, groups, rows


def verify_run(folder, name, fold, method, seed, sha, source):
    stamp = folder / "runs" / method / f"seed_{seed}.json"
    source(stamp)
    info = json.loads(stamp.read_text())
    require((info["dataset"], info["fold"], info["method"], info["seed"], info["discovery_sha256"])
            == (name, fold, method, seed, sha), stamp)
    path = folder / "training/M1" / name / method / f"seed_{seed}.csv"
    files = [path]
    if method in (*FEDS, "mu_splitfed"):
        files.append(path.with_suffix(".json"))
    require(info["artifacts"] == {str(p.relative_to(folder)): source(p) for p in files}, stamp)
    return path


def validate_score(row, split, path):
    require(all(0 <= float(row[k]) <= 1 for k in METRICS), path)
    count = float(row["accuracy"]) * split["test"]
    require(abs(count - round(count)) < 1e-8, (path, "accuracy inconsistent with test size"))
    if len(set(split["test_counts"])) == 1:
        require(abs(float(row["macro_f1"]) - float(row["weighted_f1"])) < 1e-10, path)


def audit_run(path, split, method, seed, truth, groups):
    data = json.loads(path.read_text())
    budget = len(set(groups.values()))
    require((data["dataset"], data["method"], data["seed"], data["budget"]) ==
            (split["dataset"], method, seed, budget), path)
    require(data["batch_size"] == split["batch_size"], path)
    require([r["round"] for r in data["rounds"]] == list(range(1, 201)), path)
    for r in data["rounds"]:
        ids = r["selected"]
        require(len(ids) == len(set(ids)) == budget and set(ids) <= truth.keys(), path)
        if method == "mu_splitfed":
            require(len({groups[c] for c in ids}) == budget and r["client_updates"] == ids
                    and r["server_updates"] == data["tau"] == 5 and not r["skipped_no_common_labels"], path)
        else:
            require(r["quotas"] == {name: sum(truth[c] == name for c in ids)
                                    for name in split["modalities"]}, path)
    if method in FEDS:
        require(data.get("budget_source", "isodata") == "isodata", path)
        require([r["round"] for r in data["unimodal"]] == expected_rounds(), path)
        for record in data["unimodal"]:
            require(set(record["metrics"]) == set(split["modalities"]), path)
            for row in record["metrics"].values():
                validate_score(row, split, path)
        return data["unimodal"][-1]["metrics"]
    return {}


def percentages(row):
    return {k + "_pct": 100 * float(row[k]) for k in METRICS}


def summarize(dataset, runs, heads, tables, fold_counts=FOLDS):
    """Use fold means for dispersion. Compare to fixed rivals and per-unit maxima."""
    count = fold_counts[dataset]
    keys = list(product(range(count), SEEDS))
    per_metric = {}
    for method, trace in TRACE.items():
        overall = dict(dataset=dataset, method=method, trace=trace, folds=count, runs=len(keys))
        folds = [dict(dataset=dataset, fold=f, method=method, trace=trace) for f in range(count)]
        for metric in METRICS:
            k = metric + "_pct"
            values = [runs[f, trace, s][k] for f, s in keys]
            for f, row in enumerate(folds):
                scores = [runs[f, trace, s][k] for s in SEEDS]
                row[k], row[metric + "_sd_seed"] = mean(scores), stdev(scores)
            by_fold = [r[k] for r in folds]
            overall[k], overall[metric + "_sd_fold"] = mean(values), stdev(by_fold)
            per_metric[metric, method] = values, by_fold, overall[k]
        tables["fold_scores"].extend(folds)
        tables["summary"].append(overall)

    for metric in METRICS:
        own_runs, own_folds, own_mean = per_metric[metric, "msl"]
        for rival in (*INDEPENDENT, "csfl_g", "best_independent"):
            # The strongest competitor can differ by metric, fold or seed.
            candidates = INDEPENDENT if rival == "best_independent" else (rival,)
            scores = {m: per_metric[metric, m][2] for m in candidates}
            best = max(scores.values())
            row = dict(dataset=dataset, metric=metric, rival=rival,
                       best_method=" ".join(m for m in candidates if abs(scores[m] - best) <= 1e-12),
                       msl_pct=own_mean, rival_pct=best, gap_pp=own_mean - best)
            for i, (unit, own) in enumerate((("run", own_runs), ("fold", own_folds))):
                rivals = zip(*(per_metric[metric, m][i] for m in candidates), strict=True)
                gaps = [score - max(other) for score, other in zip(own, rivals, strict=True)]
                row[unit + "_wins"] = sum(gap > 1e-12 for gap in gaps)
                row[unit + "_ties"] = sum(abs(gap) <= 1e-12 for gap in gaps)
                row[unit + "_losses"] = sum(gap < -1e-12 for gap in gaps)
                row[unit + "_min_gap_pp"] = min(gaps)
                row[unit + "_max_gap_pp"] = max(gaps)
            tables["comparisons"].append(row)

    for method in FEDS:
        for name in sorted(heads[0, method, SEEDS[0]]):
            head = dict(dataset=dataset, method=method, modality=name)
            for metric in METRICS:
                k = metric + "_pct"
                head[k] = mean(100 * heads[f, method, s][name][metric] for f, s in keys)
                head[metric + "_fusion_gap_pp"] = per_metric[metric, method][2] - head[k]
            tables["head_scores"].append(head)


def aggregate(root, out, fold_counts=FOLDS):
    tables = defaultdict(list)

    def source(path, expected=None):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        require(expected is None or digest == expected, path)
        tables["metric_inputs"].append(dict(source=path.relative_to(root), sha256=digest))
        return digest

    for d, n in fold_counts.items():
        dirs = [root / d / f"fold_{i}" for i in range(n)]
        splits = [json.loads((p / "protocol.json").read_text()) for p in dirs]
        check_folds(d, splits, fold_counts)
        runs, heads = {}, {}
        for i, (folder, split) in enumerate(zip(dirs, splits, strict=True)):
            sha, truth, groups, rows = verify_fold(folder, split, source)
            tables["discovery"].extend(dict(dataset=d, fold=i, **r) for r in rows)
            tables["routing"].append(dict(dataset=d, fold=i, **routing(truth, groups)))
            initial = {}
            for method, seed in product((*INDEPENDENT, "isodata"), SEEDS):
                path = verify_run(folder, d, i, method, seed, sha, source)
                raw = validate_formal_csv(path)
                initial[method, seed] = raw[0]
                key = i, method, seed
                if method in (*FEDS, "mu_splitfed"):
                    heads[key] = audit_run(path.with_suffix(".json"), split, method, seed, truth, groups)
                meta = dict(dataset=d, fold=i, trace=method, seed=seed, source=path.relative_to(root))
                for r in raw:
                    validate_score(r, split, path)
                    tables["curves"].append(dict(**meta, **r))
                runs[key] = dict(**meta, round=200, test=split["test"], **percentages(raw[-1]))
                tables["runs"].append(runs[key])
            for s in SEEDS:
                # MU and MSL start at the same initialization before their update rules diverge.
                a, b = initial["mu_splitfed", s], initial["isodata", s]
                require(all(abs(float(a[k]) - float(b[k])) < 1e-10 for k in METRICS), (d, i, s))
        summarize(d, runs, heads, tables, fold_counts)

    for name, rows in tables.items():
        write(out / (name + ".csv"), rows)
    print({name: len(rows) for name, rows in tables.items()})


def panel_args(parser):
    parser.add_argument("--root", type=Path, help="default outputs/har-v1 or outputs/crema-v1")
    parser.add_argument("--cremad", action="store_true", help="verify the five CREMA-D actor folds")
    args = parser.parse_args()
    if args.root is None:
        args.root = Path("outputs/crema-v1" if args.cremad else "outputs/har-v1")
    args.fold_counts = CREMAD_FOLDS if args.cremad else FOLDS
    return args


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="default ROOT/tables")
    args = panel_args(parser)
    aggregate(args.root, args.out or args.root / "tables", args.fold_counts)
