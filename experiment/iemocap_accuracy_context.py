"""Separate causal dialogue diagnostic on the frozen IEMOCAP terminal scores."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch

from experiment.iemocap_encoder import protocol
from experiment.iemocap_loso import CACHE, check_cache, lock_json, split_sessions
from experiment.iemocap_loso_checks import check_split, read_run
from experiment.iemocap_loso_results import FIELDS, confusion, measures, summarize
from experiment.iemocap_system_train import (BASE, CYCLE, ENCODER, FED, INNER_SEEDS, METHODS, ROOT as SYSTEM,
                                              ROUNDS, SEEDS, SESSIONS)
from experiment.submission.common import digest, read_csv, write_csv
from msl.datasets.iemocap import FEATURE_RECIPE, load_manifest
from msl.split_learning.context import Turn, context_scores
from msl.split_learning.reliability import fit_calibration, fuse

ROOT = Path("outputs/iemocap-accuracy-v1")
HALF_LIFE = 20.
RULES = ("temperature", "same_speaker", "whole_dialogue")


def read_scores(fold, split, method, seed, groups, labels, hashes):
    base = BASE if method == FED else ENCODER
    x, checksum = read_run(base / f"fold_{fold}" / split, method, seed, groups, labels)
    if checksum != hashes[f"{method}/{seed}"]:
        raise ValueError("changed prediction file")
    return x


def calibration(fold, rows):
    groups, y = check_split(BASE, fold, "inner", rows)
    data = json.loads((ENCODER / f"fold_{fold}/calibration.json").read_text())
    target, = split_sessions(fold, "inner")[1]
    if data["test"] != fold or data["calibration_session"] != target or data["groups"] != groups:
        raise ValueError("calibration split changed")
    params = {}
    for m in METHODS:
        scores = [read_scores(fold, "inner", m, s, groups, y, data["inner_hashes"]) for s in INNER_SEEDS]
        params[m] = fit_calibration(torch.cat(scores), y.repeat(len(scores)))
        if params[m] != data["params"][m]:
            raise ValueError("calibration no longer reproduces")
    return groups, params


def run(root):
    ref = json.loads((SYSTEM / "protocol.json").read_text())
    if (digest(ENCODER / "outer_hashes.json") != ref["outer"]
            or digest(ENCODER / "inputs.json") != ref["inputs"]):
        raise ValueError("frozen reference inputs changed")
    lock_json(root / "context_config.json", dict(
        primary=RULES[1], rules=list(RULES), methods=list(METHODS), half_life_s=HALF_LIFE,
        uniform_pseudocount=1., history="end <= start, independent fused predictions",
        rounds=ROUNDS, outer_hash=ref["outer"], input_hash=ref["inputs"],
        inner_seeds=list(INNER_SEEDS), outer_seeds=list(SEEDS), sessions=list(SESSIONS)))
    check_cache(BASE, CACHE)
    protocol(BASE, ENCODER)
    rows = load_manifest(CACHE / "processed" / FEATURE_RECIPE)["samples"]
    frozen = {fold: calibration(fold, rows) for fold in SESSIONS}
    hashes = json.loads((ENCODER / "outer_hashes.json").read_text())
    reference = {(int(r["fold"]), r["method"], int(r["seed"])): r
                 for r in read_csv(ENCODER / "tables/runs.csv") if r["rule"] == RULES[0]}
    matrices, tables = {}, defaultdict(list)
    for f, (groups, params) in frozen.items():
        outer, y = check_split(BASE, f, "outer", rows)
        if groups != outer:
            raise ValueError("inconsistent groups")
        turns = [Turn(f, r["dialog_id"], r["speaker"], r["start_time"], r["end_time"])
                 for r in rows if r["session_id"] == f]
        for m in METHODS:
            for seed in SEEDS:
                x = read_scores(f, "outer", m, seed, groups, y, hashes[str(f)])
                z = fuse(x, torch.ones(x.shape[:2], dtype=torch.bool), "temperature", params[m])
                baseline = z.argmax(-1)
                for rule in RULES:
                    if rule == RULES[0]:
                        pred, counts = baseline, torch.zeros(len(y), dtype=torch.long)
                    else:
                        adjusted, counts = context_scores(z, turns, same_speaker=rule == RULES[1],
                                                          half_life_s=HALF_LIFE)
                        pred = adjusted.argmax(-1)
                    if not torch.equal(pred[counts == 0], baseline[counts == 0]):
                        raise ValueError("prediction changed without context")
                    cm = confusion(y, pred)
                    metrics = measures(cm)
                    if rule == RULES[0] and any(abs(metrics[k] - float(reference[f, m, seed][k])) > 1.e-10
                                                for k in FIELDS):
                        raise ValueError("reference scores changed")
                    matrices[m, rule, f, seed] = cm
                    tables["runs"].append(dict(fold=f, seed=seed, method=m, rule=rule, samples=len(y),
                        with_history=int((counts > 0).sum()), changed=int((pred != baseline).sum()),
                        corrected=int(((baseline != y) & (pred == y)).sum()),
                        harmed=int(((baseline == y) & (pred != y)).sum()), **metrics))
    contrasts = [((m, rule), (m, RULES[0])) for m in METHODS for rule in RULES[1:]]
    contrasts += [((CYCLE, rule), (FED, rule)) for rule in RULES]
    summarize(matrices, tables, contrasts=contrasts)
    for name, records in tables.items():
        write_csv(root / f"tables/context_{name}.csv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    run(parser.parse_args().root)
