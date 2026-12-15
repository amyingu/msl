"""Cross-fit group reliability on Session 4 and apply a frozen rule to Session 5."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

from experiment.iemocap_diagnostics import _ece10, diagnostics
from experiment.iemocap_fusion import ROOT as PREVIOUS, BASE, INNER_SEEDS
from experiment.iemocap_results import check_run
from experiment.submission.common import digest, export_json, write_csv
from msl.datasets.iemocap import FEATURE_RECIPE, load_manifest
from msl.evaluation.csv import validate_formal_csv
from msl.protocol import RELIABILITY_TRIALS, SEEDS, ROUNDS
from msl.split_learning.common import _load_assignments
from msl.split_learning.reliability import RULES, disagreement_mask, fit_calibration, fuse
from msl.split_learning.scheduling import FixedBudgetGroupRoundRobinScheduler, canonicalize_groups

ROOT = Path("outputs/iemocap-reliability-v1")
REPLAY, SEPARATE, CONTROL = RELIABILITY_TRIALS


def session4_folds(rows, labels):
    return session_folds(rows, labels, 4)


def session_folds(rows, labels, session):
    dialogs = [r["dialog_id"] for r in rows if int(r["session_id"]) == session]
    expected = [int(r["label"]) for r in rows if int(r["session_id"]) == session]
    if labels.tolist() != expected:
        raise ValueError(f"validation labels do not match the Session {session} manifest")
    return [(torch.from_numpy(a), torch.from_numpy(b)) for a, b in
            GroupKFold(n_splits=5).split(dialogs, groups=dialogs)]


def cross_fit(logits, labels, folds):
    """Hold out each dialog for all seeds together. Pool calibration losses, not predictions."""
    n = len(labels)
    seen = torch.zeros(n, dtype=torch.long)
    predictions = {key: torch.empty((len(logits), n), dtype=torch.long) for key in RULES}
    for train, val in folds:
        if (torch.isin(train, val).any() or len(train) + len(val) != n
                or len(torch.cat([train, val]).unique()) != n):
            raise ValueError("invalid calibration split")
        seen[val] += 1
        fitting = torch.cat([x[train] for x in logits])
        coefs = fit_calibration(fitting, labels[train].repeat(len(logits)))
        for i, x in enumerate(logits):
            mask = torch.ones_like(x[val, :, 0], dtype=torch.bool)
            for rule in RULES:
                predictions[rule][i, val] = fuse(x[val], mask, rule, coefs).argmax(-1)
    if not (seen == 1).all():
        raise ValueError("calibration fold coverage error")
    return predictions, fit_calibration(torch.cat(logits), labels.repeat(len(logits)))


def metrics(method, rule, seed, labels, pred):
    acc = (labels == pred).double().mean().item()
    f1 = f1_score(labels.numpy(), pred.numpy(), average="macro", zero_division=0)
    return dict(method=method, rule=rule, seed=seed, accuracy=acc, macro_f1=f1, score=(acc + f1) / 2)


def calibration_rows(method, seed, x, labels, names, calibration):
    """Report transfer of the frozen temperatures without re-fitting on any test data."""
    results = []
    guard = disagreement_mask(x, torch.ones_like(x[:, :, 0], dtype=torch.bool),
                              x.new_tensor(calibration["skill"]))
    for i, name in enumerate(names):
        scores = x[:, i].double()
        correct = scores.argmax(-1) == labels
        beta = calibration["beta"][i]
        row = dict(method=method, seed=seed, group=name, beta=beta, skill=calibration["skill"][i],
                   accuracy=correct.double().mean().item(), guard_count=int(guard[:, i].sum()))
        for key, factor in (("raw", 1.), ("calibrated", beta)):
            logp = (scores * factor).log_softmax(-1)
            conf = logp.amax(-1).exp()
            row[key + "_confidence"] = float(conf.mean())
            row[key + "_ece10"] = _ece10(conf, correct)
            row[key + "_nll"] = float(torch.nn.functional.nll_loss(logp, labels))
        results.append(row)
    return results


def summarize(rows, seeds):
    table = []
    for method, rule in dict.fromkeys((r["method"], r["rule"]) for r in rows):
        block = [r for r in rows if r["method"] == method and r["rule"] == rule]
        if [r["seed"] for r in block] != list(seeds):
            raise ValueError("incomplete paired results")
        row = dict(method=method, rule=rule)
        for k in ("accuracy", "macro_f1", "score"):
            row[k] = mean(r[k] for r in block)
            row[k + "_sd"] = stdev(r[k] for r in block)
        table.append(row)
    return table


def load_runs(root, stage, seeds):
    previous = PREVIOUS / stage
    prep = previous if stage == "validation" else BASE
    path = prep / "preparation/iemocap/discovery/assignments.csv"
    groups = canonicalize_groups(_load_assignments(path, "robust"))
    if len(groups) != 30 or len(set(groups.values())) != 3:
        raise ValueError("expected three groups")
    scores = {m: [] for m in RELIABILITY_TRIALS}
    labels, names, hashes = None, None, {}
    for seed in seeds:
        scheduler = FixedBudgetGroupRoundRobinScheduler(groups, 3, seed)
        ids = [scheduler.sample_round() for _ in range(ROUNDS)]
        baseline = previous / "training/M1/iemocap/msl_heads_sync" / f"seed_{seed}.csv"
        for method in RELIABILITY_TRIALS:
            folder = root / stage / "training/M1/iemocap" / method
            csv = folder / f"seed_{seed}.csv"
            curve = validate_formal_csv(csv)
            if method == REPLAY and curve != validate_formal_csv(baseline):
                raise ValueError(f"could not reproduce original {stage} run {seed}")
            audit = json.loads(csv.with_suffix(".json").read_text())
            steps, upload = check_run(audit, method, seed, ids)
            if (steps != 280 or upload or not audit["active_sync"] or not audit["group_heads"]
                    or audit["auxiliary_weight"] != (1. if method == SEPARATE else .75)):
                raise ValueError(f"inconsistent budget for {method}/{seed}")
            source = csv.with_suffix(".heads.pt")
            hashes[f"{method}/{seed}"] = digest(source)
            p = torch.load(source, map_location="cpu", weights_only=True)
            x = p["logits"]
            order = p["slot_ids"].tolist()
            if sorted(order) != [0, 1, 2] or x.shape != (len(p["labels"]), 3, 4):
                raise ValueError("incomplete group predictions")
            ordered = [p["modality_names"][order.index(i)] for i in range(3)]
            if labels is None:
                labels, names = p["labels"], ordered
            if (p["round"] != ROUNDS or p["seed"] != seed or p["method"] != method
                    or names != ordered or not torch.equal(p["labels"], labels)):
                raise ValueError("mismatched predictions")
            present = torch.ones_like(x[:, :, 0], dtype=torch.bool)
            if method == CONTROL:
                present[:, names.index("video")] = False
            pred = fuse(x, present, "entropy").argmax(-1)
            stats = metrics(method, "entropy", seed, labels, pred)
            if any(abs(float(curve[-1][k]) - stats[k]) > 1e-10 for k in ("accuracy", "macro_f1")):
                raise ValueError("offline head scores do not reproduce the live evaluation")
            scores[method].append(x)
    return scores, labels, names, groups, hashes


def run(root, stage):
    lock = root / "selection.json"
    inner = stage == "validation"
    seeds = INNER_SEEDS if inner else SEEDS
    if not inner:
        frozen = json.loads(lock.read_text())
        # Check the exact calibration inputs without fitting any test-dependent parameters.
        for method in RELIABILITY_TRIALS:
            for seed in INNER_SEEDS:
                artifact = root / "validation/training/M1/iemocap" / method / f"seed_{seed}.heads.pt"
                if digest(artifact) != frozen["validation_hashes"][f"{method}/{seed}"]:
                    raise ValueError("validation inputs have changed since selection")
    scores, labels, names, groups, hashes = load_runs(root, stage, seeds)
    if inner:
        manifest = load_manifest(BASE / "feature_cache/processed" / FEATURE_RECIPE)
        folds = session4_folds(manifest["samples"], labels)
        calibrations = {}
    else:
        inner_file = PREVIOUS / "validation/preparation/iemocap/discovery/assignments.csv"
        inner_groups = canonicalize_groups(_load_assignments(inner_file, "robust"))
        if (len(labels) != 1241 or names != frozen["slot_names"] or groups != inner_groups
                or list(groups.values()) != frozen["groups"]):
            raise ValueError("calibration transfer requires matching group membership")
        calibrations = frozen["calibration"]
    paired, details, transfer, effects, checks = [], [], [], [], []
    for method in (REPLAY, SEPARATE):
        if inner:
            predictions, calibrations[method] = cross_fit(scores[method], labels, folds)
        for i, (seed, x) in enumerate(zip(seeds, scores[method], strict=True)):
            present = torch.ones_like(x[:, :, 0], dtype=torch.bool)
            if not inner:
                transfer.extend(calibration_rows(method, seed, x, labels, names, calibrations[method]))
                # Additional descriptive checks have no role in selection.
                for key, pred in (("mean_logits", x.mean(1)), ("mean_probabilities", x.softmax(-1).mean(1))):
                    checks.append(metrics(method, key, seed, labels, pred.argmax(-1)))
            outputs = {}
            for rule in RULES:
                def predict(values, mask):
                    return fuse(values, mask, rule, calibrations[method])
                pred = predictions[rule][i] if inner else predict(x, present).argmax(-1)
                outputs[rule] = pred
                paired.append(metrics(method, rule, seed, labels, pred))
                if not inner or rule == "entropy":
                    details.extend(dict(method=method, rule=rule, seed=seed, **r)
                                   for r in diagnostics(x, labels, names, predict))
            for before, after in zip(RULES, RULES[1:]):
                old, new = outputs[before], outputs[after]
                effects.append(dict(method=method, seed=seed, before=before, after=after,
                                    changed=int((old != new).sum()),
                                    corrected=int(((old != labels) & (new == labels)).sum()),
                                    harmed=int(((old == labels) & (new != labels)).sum())))
            present[:, names.index("video")] = False
            masked = fuse(x, present, "entropy").argmax(-1)
            paired.append(metrics(method, "mask_video", seed, labels, masked))
    for seed, x in zip(seeds, scores[CONTROL], strict=True):
        keep = torch.ones_like(x[:, :, 0], dtype=torch.bool)
        keep[:, names.index("video")] = False
        paired.append(metrics(CONTROL, "mask_video", seed, labels, fuse(x, keep, "entropy").argmax(-1)))
    table = summarize(paired, seeds)
    if inner:
        winner = max((r for r in table if r["rule"] in RULES), key=lambda r: r["score"])
        frozen = dict(selected=[winner["method"], winner["rule"]], slot_names=names,
                      groups=list(groups.values()), calibration=calibrations, validation_hashes=hashes,
                      folds=[len(v) for _, v in folds], seeds=list(seeds), rules=list(RULES),
                      criterion="Mean of accuracy and macro F1, dialog-held-out Session 4, round 200")
        if lock.exists() and frozen != json.loads(lock.read_text()):
            raise ValueError("locked selection changed, use a new root")
        if not lock.exists():
            export_json(lock, frozen)
        method, rule = frozen["selected"]
        export_json(root / "policy.json", dict(method=method, rule=rule, calibration=calibrations[method],
                                               group_order="canonical", classes=4, round=ROUNDS))
    for name, block in (("paired", paired), ("summary", table), ("diagnostics", details)):
        write_csv(root / "tables" / f"{stage}_{name}.csv", block)
    write_csv(root / "tables" / f"{stage}_effects.csv", effects)
    if transfer:
        write_csv(root / "tables/final_calibration.csv", transfer)
        write_csv(root / "tables/additional_checks.csv", checks)
    print(*frozen["selected"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--stage", choices=("validation", "final"), required=True)
    args = parser.parse_args()
    run(args.root, args.stage)
