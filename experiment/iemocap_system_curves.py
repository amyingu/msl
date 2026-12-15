"""Fit IEMOCAP temperatures at matched checkpoints and export audited learning curves."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, stdev

import torch

from experiment.iemocap_encoder import protocol
from experiment.iemocap_loso import CACHE, check_cache, lock_json, split_sessions
from experiment.iemocap_loso_checks import check_budget, check_split
from experiment.iemocap_loso_results import FIELDS, confusion, measures
from experiment.iemocap_system_train import (
    BASE, CHECKPOINTS, CYCLE, ENCODER, FED, INNER_SEEDS, METHODS, ROOT, ROUNDS, SEEDS,
    SESSIONS, THRESHOLDS, check_replay,
)
from experiment.iemocap_validation import SPEC
from experiment.submission.common import digest, read_csv, write_csv
from msl.datasets.iemocap import FEATURE_RECIPE, load_manifest
from msl.evaluation.csv import validate_formal_csv
from msl.split_learning.reliability import fit_calibration, fuse


def read_history(root, relative, method, seed, groups, labels, reference_hash):
    path = relative / "training/M1/iemocap" / method / f"seed_{seed}.csv"
    ref = (BASE if method == FED else ENCODER) / path
    if digest(ref.with_suffix(".heads.pt")) != reference_hash:
        raise ValueError(f"changed reference at {ref}")
    path = root / path
    check_replay(path, ref)
    audit = json.loads(path.with_suffix(".json").read_text())
    check_budget(audit, method, seed, groups)
    old = json.loads(ref.with_suffix(".json").read_text())
    keys = (("model_bytes_each_direction", "aggregation_weights", "selected") if method == FED
            else ("selected", "client_lr", "server_lr", "server_updates"))
    for new, prior in zip(audit["rounds"], old["rounds"], strict=True):
        if any(new[key] != prior[key] for key in keys):
            raise ValueError(f"reference schedule mismatch at {path}")
    if method == CYCLE and any(audit[k] != old[k] for k in (
            "sampling", "sample_draws", "style_batches", "active_sync_bytes_per_direction")):
        raise ValueError(f"reference sampling or byte count changed at {path}")
    source = path.with_suffix(".heads.pt")
    p = torch.load(source, weights_only=True, map_location="cpu")
    if (p["seed"] != seed or p["method"] != method or p["round"] != ROUNDS
            or p["slot_ids"].tolist() != [0, 1, 2] or p["modality_names"] != list(SPEC["modalities"])
            or not torch.equal(labels, p["labels"])):
        raise ValueError(f"wrong run, class labels or slot order at {source}")
    raw = {}
    for row in validate_formal_csv(path):
        r = int(row["round"])
        x = p["history"][r]
        if x.shape != (len(labels), 3, 4) or not torch.isfinite(x).all():
            raise ValueError(f"invalid logits at {source}, round {r}")
        active = torch.ones(x.shape[:2], dtype=torch.bool)
        logits = x.softmax(-1).mean(1) if method == FED else fuse(x, active, "entropy")
        cm = confusion(labels, logits.argmax(-1))
        raw[r] = measures(cm)
        support = cm.sum(1)
        weighted_f1 = (2 * cm.diag().double() * support / (support + cm.sum(0))).sum() / cm.sum()
        scores = dict(raw[r], weighted_f1=float(weighted_f1))
        if any(abs(float(row[k]) - scores[k]) > 1e-10 for k in ("accuracy", "macro_f1", "weighted_f1")):
            raise ValueError(f"raw metrics do not reproduce {path}, round {r}")
    return p["history"], raw, digest(source)


def fit_history(histories, labels):
    """Use both inner seeds from the same round. Never share temperatures across rounds."""
    if set(histories) != set(INNER_SEEDS) or any(tuple(h) != CHECKPOINTS for h in histories.values()):
        raise ValueError("incomplete calibration histories")
    targets = labels.repeat(len(INNER_SEEDS))
    return {str(r): fit_calibration(torch.cat([histories[s][r] for s in INNER_SEEDS]), targets)
            for r in CHECKPOINTS}


def calibrate(root, fold, rows):
    rel = Path(f"fold_{fold}/inner")
    groups, labels = check_split(BASE, fold, "inner", rows)
    ref = json.loads((ENCODER / rel.parent / "calibration.json").read_text())
    target, = split_sessions(fold, "inner")[1]
    if ref["groups"] != groups or ref["test"] != fold or ref["calibration_session"] != target:
        raise ValueError("mismatched reference calibration panel")
    hashes, params = {}, {}
    for method in METHODS:
        histories = {}
        for seed in INNER_SEEDS:
            key = f"{method}/{seed}"
            histories[seed], _, hashes[key] = read_history(
                root, rel, method, seed, groups, labels, ref["inner_hashes"][key])
        params[method] = fit_history(histories, labels)
        if params[method][str(ROUNDS)] != ref["params"][method]:
            raise ValueError("final calibration did not reproduce")
    frozen = dict(test=fold, calibration_session=target, inner_hashes=hashes, params=params)
    lock_json(root / rel.parent / "curve_calibration.json", frozen)
    return groups, frozen


def summarize(records):
    blocks = defaultdict(dict)
    for row in records:
        block = blocks[row["method"], row["round"], row["rule"]]
        key = row["fold"], row["seed"]
        if key in block:
            raise ValueError("duplicate test result")
        block[key] = row
    summary = []
    for (m, r, rule), block in sorted(blocks.items()):
        if set(block) != {(f, s) for f in SESSIONS for s in SEEDS}:
            raise ValueError("incomplete test panel")
        avg = dict(method=m, round=r, rule=rule)
        for k in FIELDS:
            values = [mean(block[f, s][k] for s in SEEDS) for f in SESSIONS]
            avg[k], avg[k + "_session_sd"] = mean(values), stdev(values)
        summary.append(avg)
    return summary


def run(root):
    if json.loads((root / "protocol.json").read_text()) != dict(
            methods=list(METHODS), checkpoints=list(CHECKPOINTS), thresholds=list(THRESHOLDS),
            primary="temperature", inputs=digest(ENCODER / "inputs.json"), outer=digest(ENCODER / "outer_hashes.json")):
        raise ValueError("system protocol or input hashes changed")
    protocol(BASE, ENCODER)
    check_cache(BASE, CACHE)
    rows = load_manifest(CACHE / "processed" / FEATURE_RECIPE)["samples"]
    fitted = {f: calibrate(root, f, rows) for f in SESSIONS}
    prior = {(int(row["fold"]), int(row["seed"]), row["method"], row["rule"]): row
             for row in read_csv(ENCODER / "tables/runs.csv")}
    previous = json.loads((ENCODER / "outer_hashes.json").read_text())
    records, hashes = [], {}
    for fold, (inner_groups, frozen) in fitted.items():
        groups, y = check_split(BASE, fold, "outer", rows)
        if groups != inner_groups or fold != frozen["test"]:
            raise ValueError("incompatible test panel")
        active = torch.ones((len(y), 3), dtype=torch.bool)
        for seed in SEEDS:
            for method in METHODS:
                rel = Path(f"fold_{fold}/outer")
                history, raw, checksum = read_history(
                    root, rel, method, seed, groups, y, previous[str(fold)][f"{method}/{seed}"])
                hashes[f"{fold}/{method}/{seed}"] = checksum
                for r, x in history.items():
                    params = frozen["params"][method][str(r)]
                    pred = fuse(x, active, "temperature", params).argmax(-1)
                    for rule, values in (("temperature", measures(confusion(y, pred))), ("raw", raw[r])):
                        if r == ROUNDS:
                            old_rule = rule if rule != "raw" else ("mean_probabilities" if method == FED else "entropy")
                            last = prior[fold, seed, method, old_rule]
                            if any(abs(values[k] - float(last[k])) > 1e-10 for k in FIELDS):
                                raise ValueError("final metrics disagree with locked encoder experiment")
                        records.append(dict(fold=fold, seed=seed, method=method, round=r, rule=rule, **values))
    lock_json(root / "curve_audit.json", dict(outer_hashes=hashes,
              calibration_hashes={str(f): digest(root / f"fold_{f}/curve_calibration.json") for f in SESSIONS},
              native_checkpoints=(len(SEEDS) + len(INNER_SEEDS)) * len(METHODS) * len(SESSIONS) * len(CHECKPOINTS),
              matched_terminal_metrics=len(hashes) * 2))
    write_csv(root / "tables/curve_summary.csv", summarize(records))
    write_csv(root / "tables/curves.csv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    run(parser.parse_args().root)
