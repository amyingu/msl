#!/usr/bin/env python3
"""Replay training-only sensor cohorts, then check new partition seeds."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiment.submission.common import DATA, ROOT, SOURCE, export_json, groups, write_csv
from msl.discovery.pipeline import run_robust_discovery
from experiment.submission.discovery import SCENARIOS, partition
from msl.discovery.robust import UNASSIGNED, activity_signature, group_signatures, window_features
from msl.protocol import NUM_CLASSES
from msl.split_learning.common import _load_assignments
from msl.split_learning.scheduling import canonicalize_groups


def cohort(labels, windows, scenario, seed, repeat):
    """Simulate local client access using the original stress partition protocol."""
    scarce = repeat % len(windows) if scenario == "imbalance" else None
    for mid, features in enumerate(windows):
        for idx in partition(labels, 5 if mid == scarce else 10, seed + mid, scenario):
            yield mid, idx, features[idx.numpy()]


def trial(ds, labels, windows, scenario, start, repeat):
    seed = start + repeat
    records = list(cohort(labels, windows, scenario, seed, repeat))
    signatures = [activity_signature(local, labels[idx].numpy(), NUM_CLASSES[ds])
                  for _, idx, local in records]
    error = ""
    try:
        pred = group_signatures(signatures)
    except ValueError as exc:
        error = str(exc)
        pred = np.full(len(records), UNASSIGNED)
    # Ground truth, previous predictions and the original replay metadata enter
    # only after grouping, for checking the exact client split and scoring.
    truth = np.array([mid for mid, _, _ in records])
    original = None
    same = None
    if start == 42:
        path = ROOT / "discovery_stress" / ds / f"{scenario}_{seed}.json"
        baseline = json.loads(path.read_text())
        if baseline["samples"] != [idx.tolist() for _, idx, _ in records] or baseline["truth"] != truth.tolist():
            raise ValueError(f"split differs from the reference in {path}")
        original = next(r for r in baseline["results"]
                        if r["algorithm"] == "isodata" and r["representation"] == "pretrained")
        if scenario == "baseline" and seed == 42:
            canonical = canonicalize_groups({f"client_{i:03d}": int(g) for i, g in enumerate(pred)})
            same = canonical == groups(ds)
    active = pred != UNASSIGNED
    row = dict(dataset=ds, cohort="replay" if start == 42 else "additional", scenario=scenario, seed=seed,
               clients=len(pred), empty=sum(not len(idx) for _, idx, _ in records), assigned=int(active.sum()),
               complete=bool(active.all()), predicted_k=len(set(pred[active])), true_k=len(set(truth)),
               ari=adjusted_rand_score(truth[active], pred[active]) if active.any() else None,
               nmi=normalized_mutual_info_score(truth[active], pred[active]) if active.any() else None,
               baseline_ari=original["ari"] if original else None,
               baseline_status=original["status"] if original else None, same_main_partition=same,
               signature_bytes_per_client=signatures[0].nbytes, error=error)
    return row, pred.tolist()


def subject_trial(ds, train, windows):
    """One client per training subject and sensor, keeping overlapping windows together."""
    subjects = train["subject_ids"]
    masks = [subjects == sid for sid in subjects.unique()]
    signatures = [activity_signature(x[mask.numpy()], train["labels"][mask].numpy(), NUM_CLASSES[ds])
                  for x in windows for mask in masks]
    groups = group_signatures(signatures)
    truth = np.repeat(np.arange(len(windows)), len(masks))
    return dict(dataset=ds, subjects=len(masks), clients=len(groups), predicted_k=len(set(groups)),
                true_k=len(windows), ari=adjusted_rand_score(truth, groups),
                nmi=normalized_mutual_info_score(truth, groups))


def prepare_training(root, report):
    """Isolate new assignments while sharing the pilot tensors read-only."""
    rows = []
    for ds in DATA:
        src, dst = SOURCE / ds, root / ds
        (dst / "encoders").mkdir(parents=True, exist_ok=True)
        for name in ("formal_modality.csv", "partition.json"):
            path = dst / name
            if not path.exists():
                shutil.copyfile(src / name, path)
            elif (src / name).read_bytes() != path.read_bytes():
                raise ValueError(f"unexpected partition in {path}")
        original = groups(ds)
        for rel in ["dataset.pt", *(f"encoders/{cid}.pt" for cid in original)]:
            path = dst / rel
            if not (src / rel).is_file():
                raise FileNotFoundError(src / rel)
            if not path.exists():
                path.symlink_to(os.path.relpath(src / rel, path.parent))
            if not path.samefile(src / rel):
                raise ValueError(f"unexpected tensor source in {path}")
        run_robust_discovery(root, (ds,), device="cpu")
        pred = _load_assignments(dst / "discovery/assignments.csv", "robust")
        canon = canonicalize_groups(pred)
        for cid in sorted(pred):
            rows.append(dict(dataset=ds, client_id=cid, method="robust", pred_cluster=pred[cid],
                             canonical=canon[cid], isodata_canonical=original[cid]))
    write_csv(report / "main_assignments.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/optimized-v1/discovery"))
    parser.add_argument("--prepare-training", type=Path, help="Create separate preparation/ for paired GPU runs")
    args = parser.parse_args()
    if args.prepare_training:
        prepare_training(args.prepare_training, args.output_root)
    rows, subjects, assignments = [], [], {}
    for ds in DATA:
        train = torch.load(SOURCE / ds / "dataset.pt", weights_only=False, map_location="cpu", mmap=True)["train"]
        # No cohort-level statistics are cached. Each row depends only on its
        # own training window, equivalent to performing this on each client.
        windows = [window_features(x) for x in train["modalities"]]
        subjects.append(subject_trial(ds, train, windows))
        for start in (42, 142):
            for scenario in SCENARIOS:
                for repeat in range(3):
                    row, pred = trial(ds, train["labels"], windows, scenario, start, repeat)
                    rows.append(row)
                    assignments[f"{ds}/{scenario}/{row['seed']}"] = pred
                    print(ds, scenario, row["seed"], row["assigned"], row["ari"], row["error"], flush=True)
    write_csv(args.output_root / "trials.csv", rows)
    write_csv(args.output_root / "subjects.csv", subjects)
    export_json(args.output_root / "assignments.json", assignments)
    summary = []
    for label in ("replay", "additional"):
        for scenario in SCENARIOS:
            part = [r for r in rows if r["cohort"] == label and r["scenario"] == scenario]
            scored = [r for r in part if r["ari"] is not None]
            summary.append(dict(cohort=label, scenario=scenario, trials=len(part), scored=len(scored),
                                complete=sum(r["complete"] for r in part), assigned=sum(r["assigned"] for r in part),
                                clients=sum(r["clients"] for r in part), empty=sum(r["empty"] for r in part),
                                mean_ari=np.mean([r["ari"] for r in scored]) if scored else None,
                                mean_nmi=np.mean([r["nmi"] for r in scored]) if scored else None,
                                exact=sum(np.isclose(r["ari"], 1.0) and r["complete"] for r in scored)))
    write_csv(args.output_root / "summary.csv", summary)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
