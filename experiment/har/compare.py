"""Check true-group controls and joint accuracy/runtime claims using the saved evidence."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from statistics import mean

from experiment.har.metrics import (FOLDS, INDEPENDENT, METRICS, SEEDS, TRACE, panel_args, read,
                                    require, validate_score, write)
from msl.evaluation.csv import validate_formal_csv


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def same_membership(folder, name, q):
    """Compare with fixed-K K-means up to arbitrary cluster label permutations."""
    rows = read(folder / "preparation" / name / "discovery/assignments.csv")

    def groups(method):
        members = {}
        for r in rows:
            if r["method"] == method:
                members.setdefault(r["pred_cluster"], []).append(r["client_id"])
        require(sum(map(len, members.values())) == 10*q, method)
        return sorted(tuple(sorted(ids)) for ids in members.values())

    return groups("isodata") == groups(f"kmeans_{q}")


def known_groups(folder, name, index, seed):
    """Check true-group controls and flag diagnostic comparisons with unequal budgets."""
    info = json.loads((folder / "protocol.json").read_text())
    ds = folder / "discovery.json"
    stats = json.loads(ds.read_text())["isodata"]
    predicted = folder / f"training/M1/{name}/isodata/seed_{seed}.csv"
    row = validate_formal_csv(predicted)[-1]
    exact = stats["exact_partition"] == "True"
    predicted_q, true_q = int(stats["q_hat"]), int(stats["true_q"])
    require(true_q == info["q"] and 0 < predicted_q <= 10 * true_q, ds)
    if exact or name != "cremad":
        require(predicted_q == true_q, ds)
    if exact:
        control = row
    else:
        oracle = folder / "oracle"
        truth = read(folder / f"preparation/{name}/formal_modality.csv")
        assignments = oracle / "true_groups.csv"
        expected = [dict(client_id=c["client_id"], method="isodata", pred_cluster=c["true_modality_id"])
                    for c in truth]
        require(read(assignments) == expected, assignments)
        stamp = json.loads((oracle / f"seed_{seed}.json").read_text())
        path = oracle / name / "isodata" / f"seed_{seed}.csv"
        require((stamp["dataset"], stamp["fold"], stamp["seed"], stamp["condition"])
                == (name, index, seed, "known_modality_control"), oracle)
        require(stamp["assignments_sha256"] == digest(assignments)
                and stamp["discovery_sha256"] == digest(ds)
                and stamp["csv_sha256"] == digest(path), path)
        curve = validate_formal_csv(path)
        for score in curve:
            validate_score(score, info, path)
        control = curve[-1]
    result = dict(dataset=name, fold=index, seed=seed, ari=float(stats["ari"]),
                  same_as_fixed_k=same_membership(folder, name, info["q"]),
                  reused_exact=exact, clients_per_round=predicted_q)
    if name == "cremad":
        # With M1 the oracle uses one participant per true group. If q_hat
        # differs, replacing assignments also changes the number of slots.
        result.update(known_clients_per_round=true_q, matched_budget=predicted_q == true_q)
    for k in METRICS:
        result[k + "_msl"] = 100 * float(row[k])
        result[k + "_known"] = 100 * float(control[k])
        result[k + "_gain_pp"] = 100 * (float(control[k]) - float(row[k]))
    return result


def comparisons(root, fold_counts=FOLDS):
    # Use the complete-run cost including preparation, not the GPU process runtime.
    tables = root / "tables"
    runs = read(tables / "timing_runs.csv")
    accuracy = read(tables / "runs.csv")
    index = {(r["dataset"], int(r["fold"]), int(r["seed"]), r["method"]): r for r in runs}
    observed = {(r["dataset"], int(r["fold"]), int(r["seed"]), r["trace"]): r for r in accuracy}
    pairs = sum(fold_counts.values()) * len(SEEDS)
    require(len(index) == len(runs) == pairs * (len(TRACE)+1), tables)
    require(len(observed) == len(accuracy) == pairs * len(set(TRACE.values())), tables)
    controls, paired, summaries = [], [], []
    for name, n in fold_counts.items():
        for i in range(n):
            for seed in SEEDS:
                p = (name, i, seed)
                controls.append(known_groups(root / name / f"fold_{i}", *p))
                rows = {m: index[p + (m,)] for m in TRACE}
                for m, r in rows.items():
                    for k in METRICS:
                        require(abs(float(r[k]) - float(observed[p + (TRACE[m],)][k+"_pct"])) < 1e-9, (p, m, k))
                ours = rows["msl"]
                independent = max(INDEPENDENT, key=lambda m: float(rows[m]["accuracy"]))
                fastest = min((*INDEPENDENT, "csfl_g"), key=lambda m: float(rows[m]["cold_s"]))
                row = dict(dataset=name, fold=i, seed=seed, best_independent=independent,
                           gap_pp=float(ours["accuracy"]) - float(rows[independent]["accuracy"]),
                           fastest_baseline=fastest,
                           faster_by_s=float(rows[fastest]["cold_s"]) - float(ours["cold_s"]),
                           alternative_faster_by_s=min(float(rows[m]["alternative_s"])
                                                       for m in (*INDEPENDENT, "csfl_g")) - float(ours["alternative_s"]))
                row["joint_win_allow_shared_curve"] = row["gap_pp"] > 1e-10 and row["faster_by_s"] > 1e-8
                paired.append(row)
        these = [r for r in paired if r["dataset"] == name]
        group = [r for r in controls if r["dataset"] == name]
        summaries.append(dict(dataset=name, pairs=len(these),
                              wins_distinct_accuracy=sum(r["gap_pp"] > 1e-10 for r in these),
                              wins_cold_time=sum(r["faster_by_s"] > 1e-8 for r in these),
                              wins_alternative_time=sum(r["alternative_faster_by_s"] > 1e-8 for r in these),
                              joint_wins_allow_shared_curve=sum(r["joint_win_allow_shared_curve"] for r in these),
                              exact_reused=sum(r["reused_exact"] for r in group),
                              mean_ari=mean(r["ari"] for r in group),
                              **{k: mean(r[k] for r in group) for k in group[0]
                                 if k.startswith(METRICS)}))
        if name == "cremad":
            matched = [r for r in group if r["matched_budget"]]
            summaries[-1].update(matched_budget_pairs=len(matched),
                                 mismatched_budget_pairs=len(group) - len(matched))
            for metric in METRICS:
                key = metric + "_gain_pp"
                summaries[-1]["matched_budget_" + key] = (
                    mean(r[key] for r in matched) if matched else None)
    for filename, rows in (("known_groups", controls), ("paired_comparisons", paired), ("joint", summaries)):
        write(tables / f"{filename}.csv", rows)
    print("Fold/seed pairs:", len(paired), "additional training runs:",
          sum(not r["reused_exact"] for r in controls))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    args = panel_args(parser)
    comparisons(args.root, args.fold_counts)
