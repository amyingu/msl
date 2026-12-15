"""Audit training and lock calibration parameters before reading held-out scores."""
from __future__ import annotations

import json

import torch
from sklearn.metrics import f1_score

from experiment.iemocap_fusion import INNER_SEEDS
from experiment.iemocap_loso import split_sessions, validate_split
from experiment.iemocap_loso_train import FED, METHODS, OUTER, SEPARATE, CONTROL
from experiment.iemocap_results import check_run
from experiment.iemocap_validation import SPEC
from experiment.submission.common import digest, export_json
from msl.datasets.pipeline import read_true_modality
from msl.evaluation.csv import validate_formal_csv
from msl.protocol import ROUNDS, SEEDS
from msl.split_learning.common import _load_assignments
from msl.split_learning.reliability import fit_calibration, fuse
from msl.split_learning.scheduling import (
    FixedBudgetGroupRoundRobinScheduler, RandomScheduler, canonicalize_groups,
)


def check_split(root, fold, split, rows):
    """Check both metadata and actual tensor order, including the train-only partition."""
    validate_split(root, fold, split)
    folder = root / f"fold_{fold}" / split
    source = folder / "preparation/iemocap"
    report = json.loads((folder / "split.json").read_text())
    partition = json.loads((source / "partition.json").read_text())
    train, target = split_sessions(fold, split)
    if (partition["train_ids"] != list(train) or partition["test_ids"] != list(target)
            or partition["split_protocol"] != report["protocol"]
            or partition["partition_seed"] != SPEC["partition_seed"]):
        raise ValueError("wrong client partition")
    data = torch.load(source / "dataset.pt", weights_only=True, map_location="cpu", mmap=True)
    if torch.bincount(data["train"]["labels"]).tolist() != report["train"]["class_counts"]:
        raise ValueError(f"training class counts disagree at {folder}")
    for key, ids in (("train", train), ("test", target)):
        subset = [r for r in rows if r["session_id"] in ids]
        if (data[key]["session_ids"].tolist() != [r["session_id"] for r in subset]
                or data[key]["labels"].tolist() != [r["label"] for r in subset]):
            raise ValueError(f"data and manifest disagree in {folder}/{key}")
    truth = read_true_modality(source / "formal_modality.csv")
    groups = canonicalize_groups(_load_assignments(source / "discovery/assignments.csv", "robust"))
    if (groups != canonicalize_groups({cid: v[0] for cid, v in truth.items()})
            or len(groups) != 30 or len(partition["clients"]) != 30):
        raise ValueError("unexpected client groups")
    for group in set(groups.values()):
        indices = [i for c in partition["clients"] if groups[c["client_id"]] == group
                   for i in c["sample_indices"]]
        if sorted(indices) != list(range(len(data["train"]["labels"]))):
            raise ValueError("training data coverage mismatch")
    return groups, data["test"]["labels"]


def check_budget(audit, method, seed, groups):
    if method == FED:
        rng = RandomScheduler(sorted(groups), 3, seed)
        steps, _ = check_run(audit, method, seed, [])
        if (audit["budget_source"] != "robust" or not audit["capture_heads"] or steps
                or any(e["selected"] != rng.sample_round() for e in audit["rounds"])):
            raise ValueError("FedAvg-LF schedule mismatch")
    else:
        rng = FixedBudgetGroupRoundRobinScheduler(groups, 3, seed)
        steps, upload = check_run(audit, method, seed, [rng.sample_round() for _ in range(ROUNDS)])
        if (steps != 280 or upload or audit["discovery"] != "robust" or not audit["active_sync"]
                or not audit["group_heads"] or audit["auxiliary_weight"] != (1. if method == SEPARATE else .75)):
            raise ValueError("MSL training budget mismatch")


def read_run(folder, method, seed, groups, labels):
    path = folder / "training/M1/iemocap" / method / f"seed_{seed}.csv"
    return read_terminal(path, method, seed, groups, labels)


def read_terminal(path, method, seed, groups, labels):
    """Validate a terminal score file and its training trace, including opt-in variants."""
    live = validate_formal_csv(path, ROUNDS, ROUNDS)[-1]
    check_budget(json.loads(path.with_suffix(".json").read_text()), method, seed, groups)
    source = path.with_suffix(".heads.pt")
    payload = torch.load(source, weights_only=True, map_location="cpu")
    x, order = payload["logits"], payload["slot_ids"].tolist()
    if (payload["round"] != ROUNDS or payload["method"] != method or payload["seed"] != seed
            or sorted(order) != [0, 1, 2] or not torch.equal(payload["labels"], labels)
            or x.shape != (len(labels), 3, 4) or not torch.isfinite(x).all()):
        raise ValueError(f"mismatched predictions at {path}")
    names = [payload["modality_names"][order.index(i)] for i in range(3)]
    if names != list(SPEC["modalities"]):
        raise ValueError("unexpected slot order")
    mask = torch.ones(x.shape[:2], dtype=torch.bool)
    if method == CONTROL:
        mask[:, names.index("video")] = False
    pred = (x.softmax(-1).mean(1) if method == FED else fuse(x, mask, "entropy")).argmax(-1)
    values = dict(accuracy=float((labels == pred).double().mean()),
                  macro_f1=f1_score(labels, pred, average="macro"),
                  weighted_f1=f1_score(labels, pred, average="weighted"))
    if any(abs(float(live[k]) - v) > 1.e-10 for k, v in values.items()):
        raise ValueError(f"live and offline evaluation disagree at {path}")
    return x, digest(source)


def checked_panel(root, fold, split, rows):
    groups, labels = check_split(root, fold, split, rows)
    inner = split == "inner"
    scores, hashes = {}, {}
    for method in METHODS if inner else OUTER:
        scores[method] = {}
        for seed in INNER_SEEDS if inner else SEEDS:
            x, checksum = read_run(root / f"fold_{fold}" / split, method, seed, groups, labels)
            hashes[f"{method}/{seed}"] = checksum
            scores[method][seed] = x
    return groups, labels, scores, hashes


def calibrate(root, fold, rows):
    groups, labels, scores, hashes = checked_panel(root, fold, "inner", rows)
    params = {m: fit_calibration(torch.cat(list(xs.values())), labels.repeat(len(xs)))
              for m, xs in scores.items()}
    target, = split_sessions(fold, "inner")[1]
    frozen = dict(test=fold, calibration_session=target, calibration=params, groups=groups,
                  seeds=list(INNER_SEEDS), round=ROUNDS, inner_hashes=hashes,
                  primary=[SEPARATE, "guard"])
    lock = root / f"fold_{fold}/calibration.json"
    if not lock.exists():
        export_json(lock, frozen)
    elif json.loads(lock.read_text()) != frozen:
        raise ValueError(f"calibration changed in fold {fold}")
    return frozen


def verify_reproduction(root, previous, base):
    """Compare the fifth fold against the earlier 10-round evaluation cadence."""
    from experiment.iemocap_loso_train import jobs
    from experiment.submission.common import write_csv

    results = []
    for fold, split, method, seed in jobs([5], SEEDS):
        if split == "inner" and method == FED:
            continue  # no historical FedAvg fit on sessions 1-3
        old = base if method == FED else previous / ("validation" if split == "inner" else "final")
        rel = f"training/M1/iemocap/{method}/seed_{seed}.csv"
        current = root / f"fold_{fold}" / split / rel
        curve = validate_formal_csv(old / rel)
        endpoints = validate_formal_csv(current, ROUNDS, ROUNDS)
        equal = endpoints == [curve[0], curve[-1]]
        scores_equal = None
        if method != FED:
            a, b = (torch.load(p.with_suffix(".heads.pt"), weights_only=True, map_location="cpu")
                    for p in (current, old / rel))
            scores_equal = all(torch.equal(a[k], b[k]) for k in ("labels", "logits", "slot_ids"))
        results.append(dict(split=split, method=method, seed=seed,
                            endpoints_equal=equal, heads_equal=scores_equal))
    write_csv(root / "tables/reproduction.csv", results)
    if any(not r["endpoints_equal"] or r["heads_equal"] is False for r in results):
        raise ValueError("fifth-fold replay differs from the original experiment")
