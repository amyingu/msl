"""Validate the IEMOCAP M1 study and export paired results without example data."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

from experiment.submission.common import read_csv, write_csv
from msl.datasets.pipeline import read_true_modality
from msl.evaluation.csv import validate_formal_csv
from msl.protocol import DATASETS, FEDERATED_METHODS, ENCODER_TRIALS, FUSION_TRIALS, RELIABILITY_TRIALS, ROUNDS, SEEDS
from msl.split_learning.common import _load_assignments
from msl.split_learning.scheduling import canonicalize_groups

ROOT = Path("outputs/iemocap-v1")
SCHEDULED = ("msl_robust", "msl_proto_v2", "mu_splitfed")
METHODS = (*SCHEDULED, "isodata", *FEDERATED_METHODS, "random")


def check_groups(folder):
    truth = read_true_modality(folder / "formal_modality.csv")
    expected = canonicalize_groups({key: value[0] for key, value in truth.items()})
    if len(truth) != 30 or len(set(expected.values())) != 3:
        raise ValueError("unexpected IEMOCAP M1 client population")
    for name in ("isodata", "robust", "kmeans_3"):
        groups = _load_assignments(folder / "discovery/assignments.csv", name)
        if min(groups.values()) < 0 or canonicalize_groups(groups) != expected:
            raise ValueError(f"{name} does not reproduce the reported partition")


def check_run(audit, method, seed, selected):
    path = f"{method}/seed_{seed}"
    events = audit["rounds"]
    if (audit["dataset"] != "iemocap" or audit["method"] != method or audit["seed"] != seed
            or audit["budget"] != 3 or audit["batch_size"] != DATASETS["iemocap"]["batch_size"]
            or [e["round"] for e in events] != list(range(1, ROUNDS + 1))
            or any(len(e["selected"]) != 3 or len(set(e["selected"])) != 3 for e in events)):
        raise ValueError(f"inconsistent training budget in {path}")
    if method in FEDERATED_METHODS:
        return sum(e["fusion_updates"] for e in events), 0
    warmup = (20 if method in (*FUSION_TRIALS, *RELIABILITY_TRIALS, *ENCODER_TRIALS) else
              dict(msl_robust=20, msl_proto_v2=10, mu_splitfed=ROUNDS)[method])
    for e, ids in zip(events, selected, strict=True):
        if (e["selected"] != ids or e["skipped_no_common_labels"]
                or sorted(e["client_updates"]) != sorted(ids)
                or e["server_updates"] != (5 if e["round"] <= warmup else 1)):
            raise ValueError(f"mismatched schedule or updates in {path}, round {e['round']}")
    init = audit.get("priming", {})
    steps = init.get("server_updates", 0)
    if steps != (40 if method == "msl_proto_v2" else 0):
        raise ValueError(f"unexpected priming steps in {path}")
    return steps + sum(e["server_updates"] for e in events), sum(init.get("upload_bytes", {}).values())


def video_row(path, method, seed, accuracy, samples, count):
    v = json.loads(path.read_text())
    delta = (v["constant_masked_correct"] - v["constant_correct"]) / samples
    if (v["method"] != method or v["seed"] != seed or v["dataset"] != "iemocap"
            or v["round"] != ROUNDS or v["samples"] != samples or v["constant_count"] != count
            or not 0 <= v["constant_correct"] <= count or not 0 <= v["constant_masked_correct"] <= count
            or not 0 <= v["mask_all_video_accuracy"] <= 1
            or not math.isclose(accuracy + delta, v["mask_constant_accuracy"], abs_tol=1e-12)):
        raise ValueError(f"inconsistent video sensitivity in {path}")
    return dict(method=method, seed=seed, accuracy=accuracy, constant_count=count,
                correct=v["constant_correct"], masked_correct=v["constant_masked_correct"],
                mask_constant_accuracy=v["mask_constant_accuracy"], delta_pp=100 * delta,
                mask_all_video_accuracy=v["mask_all_video_accuracy"])


def summarize(rows):
    summary = []
    for method in METHODS:
        block = [r for r in rows if r["method"] == method]
        if not block:
            continue
        if [r["seed"] for r in block] != list(SEEDS):
            raise ValueError(f"incomplete seeds for {method}")
        record = dict(method=method, seeds=len(block))
        for key in block[0]:
            if key not in ("method", "seed"):
                values = [r[key] for r in block]
                record[key] = mean(values)
                record[key + "_sd"] = stdev(values)
        summary.append(record)
    return summary


def run(root):
    check_groups(root / "preparation/iemocap")
    audit = json.loads((root / "audit.json").read_text())
    if audit["status"] != "passed" or audit["manifest"]["splits"]["test"]["sessions"] != [5]:
        raise ValueError("expected a successful IEMOCAP cache audit with Session 5 held out")
    samples = audit["manifest"]["splits"]["test"]["samples"]
    count = audit["modalities"]["video"]["constant_by_session"].get("5", 0)
    source = root / "training/M1/iemocap"
    schedules = read_csv(root / "d2d/rounds.csv")
    paired, videos, curves, updates, unimodal = [], [], [], [], []
    for seed in SEEDS:
        rounds = [r for r in schedules if int(r["seed"]) == seed and r["policy"] == "msl_robust"]
        if [int(r["round"]) for r in rounds] != list(range(1, ROUNDS + 1)):
            raise ValueError(f"incomplete device replay for {seed}")
        selected = [r["selected"].split() for r in rounds]
        results = {}
        for method in METHODS:
            path = source / method / f"seed_{seed}.csv"
            rows = results[method] = validate_formal_csv(path)
            curves.extend(dict(method=method, seed=seed, **r) for r in rows)
            if method in SCHEDULED or method in FEDERATED_METHODS:
                record = json.loads(path.with_suffix(".json").read_text())
                steps, upload = check_run(record, method, seed, selected)
                updates.append(dict(method=method, seed=seed, server_or_fusion_steps=steps,
                                    priming_payload_bytes=upload))
            if method in FEDERATED_METHODS:
                last = record["unimodal"][-1]
                if last["round"] != ROUNDS or set(last["metrics"]) != {"audio", "video", "text"}:
                    raise ValueError(f"missing unimodal measurements for {method}/{seed}")
                accuracies = {m: values["accuracy"] for m, values in last["metrics"].items()}
                fused = float(rows[-1]["accuracy"])
                unimodal.append(dict(method=method, seed=seed, **accuracies, fused=fused,
                                      gain_over_best_single_pp=100 * (fused - max(accuracies.values()))))
            else:
                videos.append(video_row(path.with_suffix(".video.json"), method, seed,
                                        float(rows[-1]["accuracy"]), samples, count))
        if results["msl_robust"][:3] != results["mu_splitfed"][:3]:
            raise ValueError(f"shared warmup did not reproduce through round 20 for {seed}")
        for method, rows in results.items():
            acc = {int(r["round"]): float(r["accuracy"]) for r in rows}
            paired.append(dict(method=method, seed=seed, accuracy=acc[ROUNDS],
                               macro_f1=float(rows[-1]["macro_f1"]), weighted_f1=float(rows[-1]["weighted_f1"]),
                               r0=acc[0], r10=acc[10], r20=acc[20], last5=mean(list(acc.values())[-5:]),
                               reached_80=int(max(acc.values()) >= .8),
                               delta_vs_original_pp=100 * (acc[ROUNDS] - float(results["isodata"][-1]["accuracy"]))))
    dest = root / "tables"
    for name, rows in (("summary", summarize(paired)), ("paired", paired), ("curves", curves),
                       ("updates", updates), ("video_sensitivity", videos), ("video_summary", summarize(videos)),
                       ("unimodal", unimodal), ("unimodal_summary", summarize(unimodal))):
        write_csv(dest / f"{name}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    run(parser.parse_args().root)
