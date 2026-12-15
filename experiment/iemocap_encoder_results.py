"""Audit the encoder trials and compare paired held-out predictions to locked references."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch

from experiment.iemocap_encoder import BASE, ROOT, CYCLE, STYLE, protocol
from experiment.iemocap_fusion import INNER_SEEDS
from experiment.iemocap_loso import CACHE, SESSIONS, check_cache, lock_json, split_sessions
from experiment.iemocap_loso_checks import check_split, read_run
from experiment.iemocap_loso_results import confusion, measures, summarize, unseen_text
from experiment.iemocap_loso_train import FED, REPLAY
from experiment.iemocap_reliability import cross_fit, session_folds
from experiment.iemocap_validation import SPEC
from experiment.submission.common import write_csv
from msl.datasets.iemocap import FEATURE_RECIPE, load_manifest
from msl.evaluation.csv import validate_formal_csv
from msl.protocol import ENCODER_TRIALS, SEEDS, ROUNDS
from msl.split_learning.reliability import fuse

METHODS = (REPLAY, CYCLE, STYLE, FED)
PAIRS = ((CYCLE, REPLAY), (STYLE, CYCLE), (STYLE, REPLAY), (CYCLE, FED), (STYLE, FED))
CONTRASTS = [((left, rule), (right, rule)) for left, right in PAIRS
             for rule in ("temperature", "audio", "video", "text")]
CONTRASTS += [((m, "training_prior"), (other, "temperature"))
              for m in (REPLAY, CYCLE, STYLE) for other in (m, FED)]


def compare_training(folder, original, method, seed):
    """Check that both methods used identical starts, updates and sync bytes."""
    def load(parent, name):
        path = parent / "training/M1/iemocap" / name / f"seed_{seed}.csv"
        return validate_formal_csv(path, ROUNDS, ROUNDS)[0], json.loads(path.with_suffix(".json").read_text())
    first, audit = load(folder, method)
    reference, old = load(original, REPLAY)
    keys = ("active_sync_bytes_per_direction", "warmup_rounds", "warmup_tau", "server_lr",
            "batch_size", "budget", "auxiliary_weight", "horizon", "final_lr_ratio")
    if (first != reference or any(old[k] != audit[k] for k in keys)
            or audit["sampling"] != "cycle_per_client_class"
            or audit["style_batches"] != (ROUNDS if method == STYLE else 0)
            or audit["sample_draws"] != ROUNDS * audit["batch_size"] * audit["budget"]):
        raise ValueError(f"training parity failed for {folder}/{method}/{seed}")
    for a, b in zip(audit["rounds"], old["rounds"], strict=True):
        if any(a[k] != b[k] for k in ("selected", "client_lr", "server_lr", "server_updates")):
            raise ValueError("different schedules")


def panel(base, root, fold, split, rows):
    relative = Path(f"fold_{fold}") / split
    groups, y = check_split(base, fold, split, rows)
    inner = split == "inner"
    old = (json.loads((base / f"fold_{fold}/calibration.json").read_text())["inner_hashes"]
           if inner else json.loads((base / "outer_hashes.json").read_text())[str(fold)])
    scores, hashes = defaultdict(dict), {}
    for seed in INNER_SEEDS if inner else SEEDS:
        for method in METHODS:
            folder = (root if method in ENCODER_TRIALS else base) / relative
            x, checksum = read_run(folder, method, seed, groups, y)
            key = f"{method}/{seed}"
            if method in ENCODER_TRIALS:
                compare_training(folder, base / relative, method, seed)
            elif checksum != old[key]:
                raise ValueError(f"changed reference: {key}")
            hashes[key] = checksum
            scores[method][seed] = x
    return groups, y, scores, hashes


def calibrate(base, root, fold, rows, validation):
    groups, y, scores, hashes = panel(base, root, fold, "inner", rows)
    session, = split_sessions(fold, "inner")[1]
    folds = session_folds(rows, y, session)
    params = {}
    for m, xs in scores.items():
        held, params[m] = cross_fit(list(xs.values()), y, folds)
        for seed, pred in zip(xs, held["temperature"], strict=True):
            validation.append(dict(fold=fold, calibration_session=session, method=m, seed=seed,
                                   **measures(confusion(y, pred))))
    old = json.loads((base / f"fold_{fold}/calibration.json").read_text())
    if any(old["calibration"][m] != params[m] for m in (REPLAY, FED)):
        raise ValueError("reference calibration did not reproduce")
    frozen = dict(test=fold, calibration_session=session,
                  params=params, groups=groups, inner_hashes=hashes)
    lock_json(root / f"fold_{fold}/calibration.json", frozen)
    return frozen


def predictions(x, method, params, train_counts):
    present = torch.ones(x.shape[:2], dtype=torch.bool)
    scaled = fuse(x, present, "temperature", params)
    result = {"temperature": scaled.argmax(-1)}
    for i, name in enumerate(SPEC["modalities"]):
        result[name] = x[:, i].argmax(-1)
    if method == FED:
        result["mean_probabilities"] = x.softmax(-1).mean(1).argmax(-1)
    else:
        result["entropy"] = fuse(x, present, "entropy").argmax(-1)
        # Exploratory diagnostic for the class-balanced MSL minibatches only.
        # Use the outer training histogram exactly once after summing scores.
        calibrated = dict(params, training_class_counts=train_counts)
        result["training_prior"] = fuse(x, present, "training_prior", calibrated).argmax(-1)
    return result


def evaluate(base, root, fold, rows, frozen, matrices, tables):
    groups, y, scores, hashes = panel(base, root, fold, "outer", rows)
    if frozen["groups"] != groups or frozen["test"] != fold:
        raise ValueError("cannot transfer calibration across mismatched groups or folds")
    counts = json.loads((base / f"fold_{fold}/outer/split.json").read_text())["train"]["class_counts"]
    novel = unseen_text(rows, fold)
    policies = {m: dict(frozen["params"][m], training_class_counts=counts) for m in ENCODER_TRIALS}
    lock_json(root / f"fold_{fold}/policies.json",
              dict(calibration=policies, slot_names=list(SPEC["modalities"]), test_session=fold,
                   primary_method=CYCLE, primary_rule="temperature", round=ROUNDS))
    for method in METHODS:
        for seed, x in scores[method].items():
            preds = predictions(x, method, frozen["params"][method], counts)
            for rule, pred in preds.items():
                cm = confusion(y, pred)
                matrices[method, rule, fold, seed] = cm
                record = dict(fold=fold, method=method, rule=rule, seed=seed)
                tables["runs"].append(dict(**record, samples=len(y), **measures(cm)))
                if rule == "temperature":
                    sub = confusion(y[novel], pred[novel])
                    tables["unseen_text"].append(dict(**record, samples=int(novel.sum()), **measures(sub)))
    return hashes


def run(base, root, cache, calibration_only=False):
    protocol(base, root)
    check_cache(base, cache)
    rows = load_manifest(cache / "processed" / FEATURE_RECIPE)["samples"]
    validation = []
    frozen = {f: calibrate(base, root, f, rows, validation) for f in SESSIONS}
    write_csv(root / "tables/inner.csv", validation)
    if calibration_only:
        return
    matrices, tables = {}, defaultdict(list)
    hashes = {str(f): evaluate(base, root, f, rows, frozen[f], matrices, tables) for f in SESSIONS}
    lock_json(root / "outer_hashes.json", hashes)
    summarize(matrices, tables, contrasts=CONTRASTS)
    for name, block in tables.items():
        write_csv(root / "tables" / f"{name}.csv", block)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--cache-root", type=Path, default=CACHE)
    parser.add_argument("--calibration-only", action="store_true")
    args = parser.parse_args()
    run(args.base, args.root, args.cache_root, args.calibration_only)
