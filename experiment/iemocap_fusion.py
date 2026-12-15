"""Select on IEMOCAP Session 4, then report a fixed comparison on Session 5."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from experiment.iemocap_results import ROOT as BASE, METHODS, check_run, video_row
from experiment.submission.common import digest, export_json, write_csv
from msl.evaluation.csv import validate_formal_csv
from msl.protocol import FUSION_TRIALS, ROUNDS, SEEDS
from msl.split_learning.common import _load_assignments
from msl.split_learning.scheduling import FixedBudgetGroupRoundRobinScheduler

ROOT = Path("outputs/iemocap-fusion-v1")
INNER_SEEDS = (101, 202)
CONTROL = "msl_robust"
CONDITIONS = (CONTROL, *FUSION_TRIALS)


def paired_results(runs, source, seeds):
    groups = _load_assignments(source / "preparation/iemocap/discovery/assignments.csv", "robust")
    if len(groups) != 30 or min(groups.values()) < 0 or len(set(groups.values())) != 3:
        raise ValueError("incomplete discovery")
    paired, curves, hashes = [], [], {}
    for seed in seeds:
        scheduler = FixedBudgetGroupRoundRobinScheduler(groups, 3, seed)
        selected = [scheduler.sample_round() for _ in range(ROUNDS)]
        current = {}
        for method, folder in runs.items():
            path = folder / "training/M1/iemocap" / method / f"seed_{seed}.csv"
            rows = validate_formal_csv(path)
            hashes[f"{method}/{seed}"] = digest(path)
            curves.extend(dict(method=method, seed=seed, **r) for r in rows)
            if method in CONDITIONS:
                audit = json.loads(path.with_suffix(".json").read_text())
                steps, upload = check_run(audit, method, seed, selected)
                if (steps != 280 or upload or bool(audit.get("group_heads")) != ("heads" in method)
                        or bool(audit.get("active_sync")) != method.endswith("_sync")):
                    raise ValueError(f"wrong condition or budget in {path}")
            acc = {int(r["round"]): float(r["accuracy"]) for r in rows}
            f1 = float(rows[-1]["macro_f1"])
            current[method] = dict(method=method, seed=seed, accuracy=acc[ROUNDS], macro_f1=f1,
                                   score=(acc[ROUNDS] + f1) / 2, weighted_f1=float(rows[-1]["weighted_f1"]),
                                   r10=acc[10], r20=acc[20], last5=mean(list(acc.values())[-5:]))
        for r in current.values():
            for field in ("accuracy", "macro_f1"):
                r[field + "_vs_control_pp"] = 100 * (r[field] - current[CONTROL][field])
            paired.append(r)
    return paired, curves, hashes


def summarize(rows, seeds):
    table = []
    for method in dict.fromkeys(r["method"] for r in rows):
        block = [r for r in rows if r["method"] == method]
        if [r["seed"] for r in block] != list(seeds):
            raise ValueError(f"incomplete seeds for {method}")
        result = dict(method=method, seeds=len(block))
        for key in block[0]:
            if key not in ("method", "seed"):
                values = [r[key] for r in block]
                result[key], result[key + "_sd"] = mean(values), stdev(values)
        table.append(result)
    return table


def select(root):
    inner = root / "validation"
    split = json.loads((inner / "split.json").read_text())
    if (split["train"]["sessions"] != [1, 2, 3] or split["validation"]["sessions"] != [4]
            or split["standardized_on"] != [1, 2, 3]):
        raise ValueError("candidate selection requires the inner session split")
    rows, curves, hashes = paired_results(dict.fromkeys(CONDITIONS, inner), inner, INNER_SEEDS)
    table = summarize(rows, INNER_SEEDS)
    record = dict(rule="Highest mean of accuracy and macro F1 at round 200 on Session 4. "
                       "Ties follow candidate order.", seeds=list(INNER_SEEDS), candidates=list(CONDITIONS),
                  selected=max(table, key=lambda x: x["score"])["method"], curve_sha256=hashes,
                  split_sha256=digest(inner / "split.json"))
    lock = root / "selection.json"
    if lock.exists():
        if json.loads(lock.read_text()) != record:
            raise ValueError("selection or validation data changed, use a separate output root")
    else:
        export_json(lock, record)
    for name, block in (("paired", rows), ("curves", curves), ("summary", table)):
        write_csv(root / "tables" / f"validation_{name}.csv", block)
    return record["selected"]


def report(root, base):
    if not (root / "selection.json").is_file():
        raise ValueError("select using the inner validation results before testing")
    winner = select(root)
    runs = dict.fromkeys(METHODS, base)
    if winner != CONTROL:
        runs[winner] = root / "final"
    rows, curves, _ = paired_results(runs, base, SEEDS)
    audit = json.loads((base / "audit.json").read_text())
    holdout = audit["manifest"]["splits"]["test"]
    if audit["status"] != "passed" or holdout["sessions"] != [5]:
        raise ValueError("expected the audited Session 5 holdout")
    count = audit["modalities"]["video"]["constant_by_session"].get("5", 0)
    videos = []
    for r in rows:
        if r["method"] == winner:
            path = runs[winner] / "training/M1/iemocap" / winner / f"seed_{r['seed']}.video.json"
            videos.append(video_row(path, winner, r["seed"], r["accuracy"], holdout["samples"], count))
    # Only generate the masked validation diagnostics after model selection.
    inner = root / "validation"
    n = json.loads((inner / "split.json").read_text())["validation"]["samples"]
    val_videos = []
    for seed in INNER_SEEDS:
        folder = inner / "training/M1/iemocap" / winner
        accuracy = float(validate_formal_csv(folder / f"seed_{seed}.csv")[-1]["accuracy"])
        val_videos.append(video_row(folder / f"seed_{seed}.video.json", winner, seed, accuracy, n, 0))
    write_csv(root / "tables/validation_video.csv", val_videos)
    for name, block in (("paired", rows), ("curves", curves), ("summary", summarize(rows, SEEDS)),
                        ("video", videos)):
        write_csv(root / "tables" / f"test_{name}.csv", block)
    return winner


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--stage", required=True, choices=("select", "report"))
    args = parser.parse_args()
    if args.stage == "select":
        print(select(args.root))
    else:
        from experiment.iemocap_figure import draw
        winner = report(args.root, args.base)
        draw(args.root, prefix="test_", highlight=winner)
        print(winner)
