"""Validate paired prototype experiments and report classification and convergence rounds.

Run from the repository root with python -m experiment.prototype_comparison.
Accuracies and macro F1 are percentages. Deltas are candidate minus reference,
in percentage points or rounds. Lower is better for time-to-target rounds.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from experiment.submission.common import DATA, write_csv
from msl.evaluation.csv import validate_formal_csv
from msl.protocol import DATASETS, PROTOTYPE_TRIALS, SEEDS

REFERENCES = ("msl_proto", "msl_robust")
SERVER_STEPS = 280


def check_audit(path, dataset, method, seed):
    audit = json.loads(path.read_text())
    if (audit["dataset"], audit["method"], audit["seed"], audit["batch_size"]) != (
            dataset, method, seed, DATASETS[dataset]["batch_size"]):
        raise ValueError(f"unexpected run identity or batch size in {path}")
    events = audit["rounds"]
    if len(events) != 200:
        raise ValueError(f"incomplete rounds in {path}")
    selected = []
    priming = audit.get("priming", {}).get("server_updates", 0)
    if type(priming) is not int or priming < 0:
        raise ValueError(f"invalid priming count in {path}")
    updates = priming
    for index, event in enumerate(events, 1):
        ids = event["selected"]
        steps = event["server_updates"]
        if (event["round"] != index or not ids or len(ids) != len(set(ids))
                or len(ids) != audit["budget"] or event["client_updates"] != ids
                or event["skipped_no_common_labels"] or type(steps) is not int or steps < 1):
            raise ValueError(f"invalid client or server updates in {path}, round {index}")
        updates += steps
        selected.append(ids)
    if updates != SERVER_STEPS:
        raise ValueError(f"expected {SERVER_STEPS} server updates, got {updates} in {path}")
    return selected, priming


def measurements(curve):
    acc = {int(p["round"]): float(p["accuracy"]) for p in curve}
    row = {f"acc_{i}": 100 * acc[i] for i in (0, 10, 20, 200)}
    row["acc_last5"] = 100 * mean(list(acc.values())[-5:])
    row["macro_f1_200"] = 100 * float(curve[-1]["macro_f1"])
    for target in (80, 85):
        # A hit at round zero is valid. Sustained hits include all later evaluations.
        last_miss = max((i for i, value in acc.items() if value < target / 100), default=-1)
        row[f"first_{target}_round"] = next((i for i, value in acc.items() if value >= target / 100), None)
        row[f"stable_{target}_round"] = next((i for i in acc if i > last_miss), None)
    return row


def contrast(key, value, reference):
    if value is None or reference is None:
        if value is reference:
            return None, "both_missed"
        return None, "loss" if value is None else "win"
    delta = value - reference
    if abs(delta) < 1e-10:
        return 0, "tie"
    return delta, "win" if (delta < 0) == key.endswith("_round") else "loss"


def compare(root, reference_root, methods):
    if root.resolve() == reference_root.resolve():
        raise ValueError("use separate output and reference directories")
    per_seed, pairs = [], []
    groups, effects = defaultdict(list), defaultdict(list)
    for ds in DATA:
        for seed in SEEDS:
            schedule = None
            references = {}
            for role, names, folder in (("reference", REFERENCES, reference_root),
                                        ("candidate", methods, root)):
                for method in names:
                    path = folder / "training/M1" / ds / method / f"seed_{seed}.csv"
                    metrics = measurements(validate_formal_csv(path))
                    selected, priming = check_audit(path.with_suffix(".json"), ds, method, seed)
                    if schedule is not None and selected != schedule:
                        raise ValueError(f"mismatched selected clients in {path}")
                    schedule = selected
                    per_seed.append(dict(dataset=ds, seed=seed, role=role, method=method,
                                         priming_steps=priming, server_steps=SERVER_STEPS,
                                         client_steps=sum(map(len, selected)), **metrics))
                    groups[ds, role, method].append(metrics)
                    if role == "reference":
                        references[method] = metrics
                        continue
                    for ref, base in references.items():
                        for key, value in metrics.items():
                            delta, result = contrast(key, value, base[key])
                            row = dict(dataset=ds, seed=seed, method=method, reference=ref,
                                       metric=key, value=value, ref_value=base[key], delta=delta,
                                       outcome=result)
                            pairs.append(row)
                            for scope in (ds, "all"):
                                effects[scope, method, ref, key].append(row)

    summary = []
    for (ds, role, method), group in groups.items():
        row = dict(dataset=ds, role=role, method=method, seeds=len(group))
        for key in group[0]:
            observed = [p[key] for p in group if p[key] is not None]
            row[key + "_n"] = len(observed)
            # Avoid understating time to target by discarding failed trials.
            row[key] = mean(observed) if len(observed) == len(group) else None
            row[key + "_sd"] = stdev(observed) if len(observed) == len(group) > 1 else None
        summary.append(row)
    changes = []
    for (ds, method, ref, key), group in effects.items():
        deltas = [p["delta"] for p in group if p["delta"] is not None]
        outcomes = [p["outcome"] for p in group]
        changes.append(dict(dataset=ds, method=method, reference=ref, metric=key,
                            pairs=len(group), delta_n=len(deltas),
                            mean_delta=mean(deltas) if len(deltas) == len(group) else None,
                            wins=outcomes.count("win"), ties=outcomes.count("tie"),
                            losses=outcomes.count("loss"), both_missed=outcomes.count("both_missed")))
    for filename, data in (("per_seed", per_seed), ("summary", summary), ("pairs", pairs), ("effects", changes)):
        write_csv(root / "comparison" / f"{filename}.csv", data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/prototype-v2"))
    parser.add_argument("--reference-root", type=Path, default=Path("outputs/optimized-v1"))
    parser.add_argument("--method", action="append", help="Repeat to compare multiple variants")
    args = parser.parse_args()
    compare(args.output_root, args.reference_root, tuple(dict.fromkeys(args.method or PROTOTYPE_TRIALS)))


if __name__ == "__main__":
    main()
