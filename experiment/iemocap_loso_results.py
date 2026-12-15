"""Evaluate fixed IEMOCAP policies. Sessions, not runs, are the paired units."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import torch

from experiment.iemocap_audit import EXPECTED_SAMPLES, check_manifest
from experiment.iemocap_diagnostics import diagnostics
from experiment.iemocap_loso import CACHE, ROOT, SESSIONS, check_cache, lock_json
from experiment.iemocap_loso_checks import calibrate, checked_panel, verify_reproduction
from experiment.iemocap_loso_train import CONTROL, FED, REPLAY, SEPARATE
from experiment.iemocap_reliability import calibration_rows
from experiment.iemocap_validation import SPEC
from experiment.submission.common import write_csv
from msl.datasets.iemocap import FEATURE_RECIPE, load_manifest
from msl.protocol import SEEDS
from msl.split_learning.reliability import RULES, fuse

PRIMARY = (SEPARATE, "guard")
ORIGINAL = (REPLAY, "entropy")
TEMP = (REPLAY, "temperature")
FED_RAW = (FED, "mean_probabilities")
MASKED = (REPLAY, "mask_video")
CONTRASTS = (
    (PRIMARY, ORIGINAL), (TEMP, ORIGINAL), (PRIMARY, TEMP),
    (PRIMARY, FED_RAW), (PRIMARY, (FED, "guard")), (TEMP, (FED, "temperature")),
    (PRIMARY, (SEPARATE, "quality")), ((SEPARATE, "quality"), (SEPARATE, "temperature")),
    ((SEPARATE, "temperature"), TEMP), ((SEPARATE, "entropy"), ORIGINAL),
    (ORIGINAL, MASKED), ((CONTROL, "mask_video"), MASKED),
    (PRIMARY, (SEPARATE, "guard_mask_video")), (TEMP, (REPLAY, "temperature_mask_video")),
    ((FED, "calibrated_probabilities"), FED_RAW), ((FED, "temperature"), FED_RAW),
    (PRIMARY, (FED, "calibrated_probabilities")),
    (TEMP, (REPLAY, "mean_logits")), (PRIMARY, (SEPARATE, "temperature")),
    ((SEPARATE, "temperature"), (SEPARATE, "entropy")),
)
FIELDS = ("accuracy", "macro_f1", "uar")


def confusion(y, pred):
    return torch.bincount(4 * y + pred, minlength=16).view(4, 4)


def measures(cm):
    classes = cm.sum(dim=1)
    if not (classes > 0).all():
        raise ValueError("missing evaluation class")
    correct = cm.diag().double()
    return dict(accuracy=float(correct.sum() / cm.sum()),
                macro_f1=float((2 * correct / (classes + cm.sum(0))).mean()),
                uar=float((correct / classes).mean()))


def predictions(x, method, params):
    present = torch.ones(x.shape[:2], dtype=torch.bool)
    keep = present.clone()
    keep[:, list(SPEC["modalities"]).index("video")] = False
    if method == CONTROL:
        return {"mask_video": fuse(x, keep, "entropy").argmax(-1)}
    results = {r: fuse(x, present, r, params).argmax(-1) for r in RULES}
    results["mean_logits"] = x.mean(1).argmax(-1)
    results["mean_probabilities"] = x.softmax(-1).mean(1).argmax(-1)
    scaled = x * x.new_tensor(params["beta"])[None, :, None]
    results["calibrated_probabilities"] = scaled.softmax(-1).mean(1).argmax(-1)
    if method != FED:
        for r in ("entropy", "temperature", "guard"):
            key = "mask_video" if r == "entropy" else r + "_mask_video"
            results[key] = fuse(x, keep, r, params).argmax(-1)
    return results


def unseen_text(rows, fold):
    """Post-evaluation sensitivity only. Use no text matching for model selection."""
    def normalized(r):
        return " ".join(r["transcript"].casefold().split())
    train = {normalized(r) for r in rows if r["session_id"] != fold}
    return torch.tensor([normalized(r) not in train for r in rows if r["session_id"] == fold])


def evaluate_fold(root, fold, rows, frozen, matrices, tables):
    groups, y, panel, hashes = checked_panel(root, fold, "outer", rows)
    if groups != frozen["groups"] or fold != frozen["test"] or tuple(frozen["primary"]) != PRIMARY:
        raise ValueError("incompatible group mapping or locked policy")
    names = list(SPEC["modalities"])
    novel = unseen_text(rows, fold)
    for method, runs in panel.items():
        params = frozen["calibration"].get(method)
        for seed, x in runs.items():
            info = dict(fold=fold, method=method, seed=seed)
            outputs = predictions(x, method, params)
            for rule, pred in outputs.items():
                cm = confusion(y, pred)
                matrices[method, rule, fold, seed] = cm
                tables["runs"].append(dict(**info, rule=rule, samples=len(y), **measures(cm)))
                tables["unseen_text"].append(dict(**info, rule=rule, samples=int(novel.sum()),
                                                   **measures(confusion(y[novel], pred[novel]))))
            if method == CONTROL:
                continue
            tables["calibration"].extend(dict(fold=fold, **r)
                for r in calibration_rows(method, seed, x, y, names, params))
            for rule in RULES:
                def predict(values, mask):
                    return fuse(values, mask, rule, params)
                tables["diagnostics"].extend(dict(**info, rule=rule, **r)
                    for r in diagnostics(x, y, names, predict))
            for before, after in zip(RULES, RULES[1:]):
                old, new = outputs[before], outputs[after]
                tables["effects"].append(dict(**info, before=before, after=after,
                    changed=int((old != new).sum()), corrected=int(((old != y) & (new == y)).sum()),
                    harmed=int(((old == y) & (new != y)).sum())))
    return hashes


def summarize(matrices, tables, contrasts=CONTRASTS):
    """Retain seed pairing, then give each test session equal weight in the main estimate."""
    index = {}
    for method, rule in dict.fromkeys(key[:2] for key in matrices):
        sessions, pooled = [], []
        for fold in SESSIONS:
            block = [matrices[method, rule, fold, seed] for seed in SEEDS]
            if len({int(cm.sum()) for cm in block}) != 1:
                raise ValueError("different test set sizes across seeds")
            avg = dict(fold=fold, method=method, rule=rule, samples=int(block[0].sum()))
            for field in FIELDS:
                values = [measures(cm)[field] for cm in block]
                avg[field], avg[field + "_sd"] = mean(values), stdev(values)
            index[(method, rule), fold] = avg
            sessions.append(avg)
        tables["sessions"].extend(sessions)
        for seed in SEEDS:
            cm = sum(matrices[method, rule, fold, seed] for fold in SESSIONS)
            if int(cm.sum()) != EXPECTED_SAMPLES:
                raise ValueError("incomplete outer test coverage")
            pooled.append(dict(method=method, rule=rule, seed=seed, **measures(cm)))
        tables["pooled"].extend(pooled)
        row = dict(method=method, rule=rule)
        for field in FIELDS:
            values = [s[field] for s in sessions]
            row[field], row[field + "_session_sd"] = mean(values), stdev(values)
            row[field + "_s1_to_s3"] = mean(values[:3])
            row[field + "_s1_to_s4"] = mean(values[:4])
            row[field + "_pooled"] = mean(s[field] for s in pooled)
        tables["summary"].append(row)
    for left, right in contrasts:
        for field in FIELDS:
            values = [100 * (index[left, f][field] - index[right, f][field]) for f in SESSIONS]
            loo = [mean(values[:i] + values[i+1:]) for i in range(len(values))]
            tables["paired"].append(dict(method=left[0], rule=left[1], reference=right[0],
                reference_rule=right[1], metric=field, mean_pp=mean(values),
                wins=sum(x > 1e-10 for x in values), ties=sum(abs(x) <= 1e-10 for x in values),
                **{f"s{f}_pp": x for f, x in zip(SESSIONS, values)},
                s1_to_s3_pp=mean(values[:3]), s1_to_s4_pp=mean(values[:4]),
                omit_one_min_pp=min(loo), omit_one_max_pp=max(loo)))


def run(root, cache, calibration_only=False, folds=SESSIONS):
    check_cache(root, cache)
    rows = load_manifest(cache / "processed" / FEATURE_RECIPE)["samples"]
    if len(rows) != EXPECTED_SAMPLES or set(r["session_id"] for r in rows) != set(SESSIONS):
        raise ValueError("not the full IEMOCAP feature cache")
    frozen = {f: calibrate(root, f, rows) for f in folds}
    if calibration_only:
        return
    if tuple(folds) != SESSIONS:
        raise ValueError("all five folds required for reporting")
    matrices, tables, hashes = {}, defaultdict(list), {}
    for f in SESSIONS:
        manifest, _, _ = check_manifest(rows, dict(SPEC, train_ids=[s for s in SESSIONS if s != f],
                                                   test_ids=[f]))
        if (manifest["dialogs"]["shared_distinct"] or manifest["splits"]["test"]["speakers"] != 2
                or manifest["splits"]["train"]["speakers"] != 8):
            raise ValueError("speaker or dialogue coverage mismatch")
        tables["splits"].append(dict(fold=f, calibration_session=frozen[f]["calibration_session"],
            train=manifest["splits"]["train"]["samples"], test=manifest["splits"]["test"]["samples"],
            test_dialogues=manifest["dialogs"]["distinct_test"],
            shared_transcript_rows=manifest["transcripts"]["test_rows_seen_in_train"]))
        hashes[str(f)] = evaluate_fold(root, f, rows, frozen[f], matrices, tables)
    summarize(matrices, tables)
    lock_json(root / "outer_hashes.json", hashes)
    for name, block in tables.items():
        write_csv(root / "tables" / f"{name}.csv", block)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--cache-root", type=Path, default=CACHE)
    parser.add_argument("--fold", type=int, choices=SESSIONS, action="append")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--calibration-only", action="store_true")
    mode.add_argument("--verify-history", action="store_true",
                      help="check Session 5 against the previous experiments in their default roots")
    args = parser.parse_args()
    run(args.root, args.cache_root, args.calibration_only, args.fold or SESSIONS)
    if args.verify_history:
        from experiment.iemocap_reliability import ROOT as previous, BASE
        verify_reproduction(args.root, previous, BASE)
