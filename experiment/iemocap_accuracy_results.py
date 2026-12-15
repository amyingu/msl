"""Nested comparison of terminal fusion and training loss on IEMOCAP."""
from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from experiment.iemocap_accuracy_diagnosis import CLASSES, read_reference
from experiment.iemocap_accuracy_train import (BASE, CYCLE, ENCODER, INNER_SEEDS, ROOT, ROUNDS, SEEDS,
                                               SESSIONS, WEIGHTED, check_trial)
from experiment.iemocap_encoder import protocol
from experiment.iemocap_loso import CACHE, check_cache, lock_json, split_sessions
from experiment.iemocap_loso_checks import check_split, read_run, read_terminal
from experiment.iemocap_loso_results import FIELDS, confusion, measures, summarize, unseen_text
from experiment.iemocap_loso_train import FED
from experiment.iemocap_reliability import session_folds
from experiment.iemocap_system_train import ROOT as SYSTEM
from experiment.submission.common import digest, write_csv
from msl.datasets.iemocap import FEATURE_RECIPE, MODALITY_NAMES, load_manifest
from msl.split_learning.calibration import FORMS, calibrated_logits, fit_correction

METHODS = CYCLE, WEIGHTED, FED
PENALTY = .1
CANDIDATES = {f"{form}_{a:g}": (form, a) for form in FORMS
              for a in ((0., .5, 1., -.5) if form == "temperature" else (0., .5, 1.))}
FIXED = dict(temperature="temperature_0", prior="temperature_1", diagonal_prior="diagonal_1",
             matrix="matrix_0", matrix_prior="matrix_1", lengths_prior="lengths_1")
RULES = (*FIXED, "selected", "selected_lengths")
CONTRASTS = [((a, r), (b, r)) for a, b in ((CYCLE, FED), (WEIGHTED, CYCLE), (WEIGHTED, FED))
             for r in RULES]
CONTRASTS += [((m, r), (m, "temperature")) for m in METHODS for r in RULES if r != "temperature"]
CONTRASTS += [((m, r), (FED, "temperature")) for m in (CYCLE, WEIGHTED)
              for r in ("matrix_prior", "selected", "lengths_prior")]
# Additional descriptive comparison against the original strongest reference.
CONTRASTS += [((CYCLE, "prior"), (FED, "temperature"))]
BOOTSTRAP = 10000


def register(root):
    protocol(BASE, ENCODER)
    original = json.loads((SYSTEM / "protocol.json").read_text())
    weighting = json.loads((root / "training_protocol.json").read_text())
    if (original["outer"] != digest(ENCODER / "outer_hashes.json") or
            original["inputs"] != digest(ENCODER / "inputs.json") or weighting["source"] != original["inputs"]
            or weighting["loss"] != "sqrt_frequency" or weighting["rounds"] != ROUNDS):
        raise ValueError("changed training reference")
    lock_json(root / "protocol.json", dict(original=original, training=digest(root / "training_protocol.json"),
              methods=list(METHODS), fixed=FIXED, candidates={k: list(v) for k, v in CANDIDATES.items()},
              penalty=PENALTY, rounds=ROUNDS, primary="matrix_prior", bootstrap=BOOTSTRAP,
              selection="per-fold five-way inner dialog CV, mean accuracy; tie: first candidate",
              primary_comparison=[CYCLE, FED], training_ablation=[WEIGHTED, CYCLE],
              extra_inputs=["lengths_prior", "selected_lengths"], outer_seeds=list(SEEDS),
              inner_seeds=list(INNER_SEEDS)))


def load_panel(root, f, split, rows):
    folder = Path(f"fold_{f}") / split
    groups, y = check_split(BASE, f, split, rows)
    counts = json.loads((BASE / folder / "split.json").read_text())["train"]["class_counts"]
    data = torch.load(BASE / folder / "preparation/iemocap/dataset.pt", map_location="cpu",
                      mmap=True, weights_only=True)
    if (data["modality_names"] != MODALITY_NAMES or
            torch.bincount(data["train"]["labels"]).tolist() != counts):
        raise ValueError("wrong order or training class counts")
    lengths = torch.stack(data["test"]["modality_lengths"], dim=1)
    if (lengths.shape != (len(y), 3) or lengths.dtype != torch.int64 or (lengths <= 0).any()
            or any((lengths[:, j] > t.size(1)).any() for j, t in enumerate(data["test"]["modalities"]))):
        raise ValueError("invalid input lengths")
    del data
    inner = split == "inner"
    old = (json.loads((ENCODER / folder.parent / "calibration.json").read_text())["inner_hashes"]
           if inner else json.loads((ENCODER / "outer_hashes.json").read_text())[str(f)])
    scores, hashes = defaultdict(dict), {}
    for m in METHODS:
        for s in INNER_SEEDS if inner else SEEDS:
            key = f"{m}/{s}"
            if m == WEIGHTED:
                path = check_trial(root, f, split, s)
                x, h = read_terminal(path, CYCLE, s, groups, y)
            else:
                x, h = read_run((ENCODER if m == CYCLE else BASE) / folder, m, s, groups, y)
                if h != old[key]:
                    raise ValueError("reference logits changed")
            hashes[key] = h
            scores[m][s] = x
    return groups, y, counts, lengths, scores, hashes


def fit_panel(xs, y, lengths):
    pooled = torch.cat(xs)
    return {form: fit_correction(pooled, y.repeat(len(xs)), form, lengths=lengths.repeat(len(xs), 1),
                                 penalty=PENALTY) for form in FORMS}


def predict(x, params, key, counts, lengths):
    form, power = CANDIDATES[key]
    return calibrated_logits(x, params[form], train_counts=counts, lengths=lengths, prior_power=power).argmax(1)


def cross_fit(xs, y, lengths, counts, folds):
    """Neither candidate fits nor training priors see the withheld dialogue labels."""
    pred = {key: torch.full((len(xs), len(y)), -1, dtype=torch.long) for key in CANDIDATES}
    seen = torch.zeros_like(y)
    for train, val in folds:
        if not torch.equal(torch.cat([train, val]).sort().values, torch.arange(len(y))):
            raise ValueError("invalid calibration holdout")
        seen[val] += 1
        params = fit_panel([x[train] for x in xs], y[train], lengths[train])
        for i, x in enumerate(xs):
            for key in CANDIDATES:
                pred[key][i, val] = predict(x[val], params, key, counts, lengths[val])
    if not (seen == 1).all() or any((p < 0).any() for p in pred.values()):
        raise ValueError("incomplete calibration holdout")
    return pred


def choices(metrics):
    if set(metrics) != set(CANDIDATES):
        raise ValueError("incomplete candidate list")
    no_lengths = [k for k, (form, _) in CANDIDATES.items() if form != "lengths"]
    return dict(**FIXED, selected=max(no_lengths, key=metrics.get),
                selected_lengths=max(CANDIDATES, key=metrics.get))


def calibrate(root, f, rows, inner):
    groups, y, counts, lengths, scores, hashes = load_panel(root, f, "inner", rows)
    session, = split_sessions(f, "inner")[1]
    folds = session_folds(rows, y, session)
    old = json.loads((ENCODER / f"fold_{f}/calibration.json").read_text())
    if old["test"] != f or old["calibration_session"] != session or old["groups"] != groups:
        raise ValueError("misaligned calibration")
    params, rules = {}, {}
    for m, runs in scores.items():
        xs = list(runs.values())
        expected = cross_fit(xs, y, lengths, counts, folds)
        accuracy = {k: int((v == y).sum()) for k, v in expected.items()}
        rules[m] = choices(accuracy)
        for key, pred in expected.items():
            runscores = [measures(confusion(y, p)) for p in pred]
            inner.append(dict(fold=f, calibration_session=session, method=m, candidate=key,
                              selected=rules[m]["selected"] == key, selected_lengths=rules[m]["selected_lengths"] == key,
                              **{k: mean(a[k] for a in runscores) for k in FIELDS}))
        params[m] = fit_panel(xs, y, lengths)
        if m != WEIGHTED and params[m]["temperature"]["beta"] != old["params"][m]["beta"]:
            raise ValueError("old temperatures did not reproduce")
    config = dict(test=f, calibration_session=session, groups=groups, inner_hashes=hashes, decisions=rules,
                  params=params, slots=MODALITY_NAMES)
    lock_json(root / f"fold_{f}/accuracy.json", config)
    return config


def run(root, calibration_only=False):
    register(root)
    check_cache(BASE, CACHE)
    rows = load_manifest(CACHE / "processed" / FEATURE_RECIPE)["samples"]
    inner = []
    frozen = {f: calibrate(root, f, rows, inner) for f in SESSIONS}
    write_csv(root / "tables/inner.csv", inner)
    if not calibration_only:
        evaluate(root, rows, frozen)


def dialog_deltas(dialogs, scores, draws, rng):
    """Resample entire dialogues jointly across both methods and all seeds."""
    _, index = np.unique(dialogs, return_inverse=True)
    lengths = np.bincount(index)
    if (len(lengths) < 2 or len(scores) != len(index) or scores.ndim != 2 or not np.isfinite(scores).all()
            or np.abs(scores).max() > 1 or draws < 1):
        raise ValueError("expected paired correctness differences")
    blocks = np.zeros((len(lengths), scores.shape[1]))
    np.add.at(blocks, index, scores)
    counts = rng.multinomial(len(lengths), np.full(len(lengths), 1 / len(lengths)), size=draws)
    return (counts @ blocks) / (counts @ lengths)[:, None]


def class_changes(y, target, reference):
    """Partition paired accuracy changes by true class over the same seeds."""
    if (target.shape != reference.shape or target.ndim != 2 or not target.size(0)
            or target.shape[1:] != y.shape or target.dtype != torch.bool or reference.dtype != torch.bool
            or not len(y) or (y < 0).any() or (y >= len(CLASSES)).any()):
        raise ValueError("expected paired seed by utterance correctness masks")
    for j, emotion in enumerate(CLASSES):
        mask = y == j
        a, b = target[:, mask], reference[:, mask]
        fixed, harmed = int((a & ~b).sum()), int((b & ~a).sum())
        yield dict(emotion=emotion, samples=int(mask.sum()), seeds=len(a), corrected=fixed, harmed=harmed,
                   contribution_pp=100 * (fixed - harmed) / target.numel())


def paired_intervals(rows, predictions, tables):
    from experiment.iemocap_accuracy_context import HALF_LIFE
    from msl.split_learning.context import Turn, context_scores
    context = "same_speaker"
    contrasts = [*CONTRASTS, ((CYCLE, context), (FED, context)),
                 *(((m, context), (m, "temperature")) for m in (CYCLE, FED))]
    rng = np.random.default_rng(101)
    means, draws = [], []
    for f in SESSIONS:
        meta = [v for v in rows if v["session_id"] == f]
        y = torch.tensor([v["label"] for v in meta])
        turns = [Turn(f, v["dialog_id"], v["speaker"], v["start_time"], v["end_time"]) for v in meta]
        for m in (CYCLE, FED):
            for s in SEEDS:
                z = predictions[m, "independent_logits", f, s]
                logits, _ = context_scores(z, turns, same_speaker=True, half_life_s=HALF_LIFE)
                predictions[m, context, f, s] = logits.argmax(1)

        correct = {(m, rule): torch.stack([predictions[m, rule, f, s] == y for s in SEEDS])
                   for m, rule in {key for pair in contrasts for key in pair}}
        diff = torch.stack([correct[a].double().mean(0) - correct[b].double().mean(0)
                            for a, b in contrasts], 1).numpy()
        for i, (a, b) in enumerate(contrasts):
            changes = list(class_changes(y, correct[a], correct[b]))
            if abs(sum(r["contribution_pp"] for r in changes) - 100 * diff[:, i].mean()) > 1.e-8:
                raise ValueError("class changes do not reproduce the accuracy difference")
            tables["changes"].extend(dict(fold=f, method=a[0], rule=a[1], reference=b[0],
                                          reference_rule=b[1], **v) for v in changes)
        means.append(diff.mean(0))
        draws.append(dialog_deltas([v["dialog_id"] for v in meta], diff, BOOTSTRAP, rng))
    delta = 100 * np.mean(means, axis=0)
    low, high = np.percentile(100 * np.mean(draws, axis=0), [2.5, 97.5], axis=0)
    for i, (a, b) in enumerate(contrasts):
        if (a, b) in CONTRASTS:
            ref, = [v for v in tables["paired"] if (v["method"], v["rule"]) == a
                    and (v["reference"], v["reference_rule"]) == b and v["metric"] == "accuracy"]
            if abs(delta[i] - ref["mean_pp"]) > 1e-8:
                raise ValueError("bootstrap comparison does not agree with paired predictions")
        tables["intervals"].append(dict(method=a[0], rule=a[1], reference=b[0], reference_rule=b[1],
                                         mean_pp=delta[i], lower_pp=low[i], upper_pp=high[i]))


def evaluate(root, rows, frozen):
    tables, cm, predictions, output_hashes = defaultdict(list), {}, {}, {}
    reference = read_reference()
    for f in SESSIONS:
        config = frozen[f]
        groups, y, counts, lengths, scores, hashes = load_panel(root, f, "outer", rows)
        if config["test"] != f or config["groups"] != groups:
            raise ValueError("test group mapping differs from calibration")
        output_hashes[str(f)] = hashes
        novel = unseen_text(rows, f)
        policies = {}
        for m, runs in scores.items():
            rules, params = config["decisions"][m], config["params"][m]
            policies[m] = {r: dict(params=params[CANDIDATES[k][0]], train_counts=counts,
                                   prior_power=CANDIDATES[k][1]) for r, k in rules.items()}
            for s, x in runs.items():
                for rule, key in rules.items():
                    logits = calibrated_logits(x, lengths=lengths, **policies[m][rule])
                    pred = logits.argmax(1)
                    if not torch.equal(pred, predict(x, params, key, counts, lengths)):
                        raise ValueError("deployment calibration mismatch")
                    item = m, rule, f, s
                    predictions[item] = pred
                    if rule == "temperature":
                        predictions[m, "independent_logits", f, s] = logits
                    cm[item] = confusion(y, pred)
                    values = measures(cm[item])
                    if (m != WEIGHTED and rule == "temperature") or (m == CYCLE and rule == "prior"):
                        old = reference[f, s, m, ("temperature" if rule == "temperature" else "training_prior"), "all"]
                        if any(abs(values[k] - float(old[k])) > 1e-10 for k in FIELDS):
                            raise ValueError("old classification metrics changed")
                    rec = dict(fold=f, method=m, rule=rule, seed=s, candidate=key)
                    tables["runs"].append(dict(**rec, samples=len(y), **values))
                    tables["novel"].append(dict(**rec, samples=int(novel.sum()),
                                                  **measures(confusion(y[novel], pred[novel]))))
            for rule in rules:
                matrix = sum(cm[m, rule, f, s] for s in SEEDS).double()
                for j, name in enumerate(CLASSES):
                    tables["classes"].append(dict(fold=f, method=m, rule=rule, emotion=name,
                         recall=float(matrix[j, j] / matrix[j].sum()),
                         fraction=float(matrix[j].sum() / matrix.sum()),
                         prediction_share=float(matrix[:, j].sum() / matrix.sum())))
        lock_json(root / f"fold_{f}/policies.json", dict(test=f, slots=MODALITY_NAMES, policies=policies))
    lock_json(root / "outer_hashes.json", output_hashes)
    summarize(cm, tables, contrasts=CONTRASTS)
    paired_intervals(rows, predictions, tables)
    for m, rule in product(METHODS, RULES):
        subset = [v for v in tables["novel"] if v["method"] == m and v["rule"] == rule]
        if sum(v["samples"] for v in subset) != 4500 * len(SEEDS):
            raise ValueError("changed novel text coverage")
        tables["novel_summary"].append(dict(method=m, rule=rule,
                                           **{k: mean(v[k] for v in subset) for k in FIELDS}))
    for name, block in tables.items():
        write_csv(root / f"tables/{name}.csv", block)
    lock_json(root / "accuracy_audit.json", dict(locked_calibrations=len(frozen),
              checked_training_runs=sum(len(f["inner_hashes"]) for f in frozen.values())
              + sum(map(len, output_hashes.values())), new_weighted_runs=25, verified_native_reference=45,
              candidates_per_method=len(CANDIDATES), paired_bootstrap_replicates=BOOTSTRAP,
              outer_measurements=len(tables["runs"])))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--calibration-only", action="store_true")
    args = p.parse_args()
    run(args.root, args.calibration_only)
