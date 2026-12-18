"""Independently check IEMOCAP terminal calibration and speaker history on CPU.

Run from the repository with python experiment/paper_calibration.py. Only
aggregate audit results and hashes are written. No training code is imported.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
ENC = OUT / "iemocap-encoder-v1"
REF = OUT / "iemocap-accuracy-v1"
HEADS = {"msl_cycle": ENC, "fedavg_lf": OUT / "iemocap-loso-v1"}
MANIFEST = OUT / "iemocap-v1/feature_cache/processed/mfcc_mobilevit_xs_distilbert_v1/manifest.json"
REPORT = ROOT / "paper/evidence/calibration_recheck.json"
METRICS = ("accuracy", "macro_f1", "uar")
RULES = ("temperature", "same_speaker")
SEEDS = (101, 202, 303)
FOLDS = range(1, 6)
SLOTS = ["audio", "video", "text"]
TOL = 1e-12


def require(ok, message):
    if not ok:
        raise ValueError(message)


def probabilities(x):
    p = np.exp(x - x.max(axis=-1, keepdims=True))
    return p / p.sum(axis=-1, keepdims=True)


def refit(logits, labels):
    """Bisect the derivative of class-balanced NLL at each of the three heads."""
    x = logits.astype(np.float64)
    observed = x[np.arange(len(labels)), :, labels]
    counts = np.bincount(labels)
    lo, hi = np.full(3, .05), np.full(3, 4.)
    for _ in range(32):
        mid = (lo + hi) / 2
        expectation = (x * probabilities(x * mid[None, :, None])).sum(axis=2)
        slope = ((expectation - observed) / counts[labels, None]).sum(axis=0)
        lo = np.where(slope < 0, mid, lo)
        hi = np.where(slope < 0, hi, mid)
    return (lo + hi) / 2


def history_blocks(rows):
    """Construct all eligible pairs explicitly, independently of the rolling implementation."""
    speakers = defaultdict(list)
    for i, row in enumerate(rows):
        require(0 <= row["start_time"] < row["end_time"] < math.inf, "invalid interval")
        speakers[row["dialog_id"], row["speaker"]].append(i)
    for ids in speakers.values():
        starts = np.array([rows[i]["start_time"] for i in ids])
        ends = np.array([rows[i]["end_time"] for i in ids])
        lag = starts[:, None] - ends[None, :]
        weights = np.where(lag >= 0, np.exp2(-np.maximum(0, lag) / 20.), 0.)
        yield ids, weights


def metrics(y, pred):
    tp = np.bincount(y[y == pred], minlength=4)
    actual, predicted = np.bincount(y, minlength=4), np.bincount(pred, minlength=4)
    return dict(accuracy=float(tp.sum() / len(y)), macro_f1=float((2 * tp / (actual + predicted)).mean()),
                uar=float((tp / actual).mean()))


def main():
    torch.set_num_threads(1)
    inputs = {}

    def read(path, expected=None):
        raw = path.read_bytes()
        checksum = hashlib.sha256(raw).hexdigest()
        require(expected is None or expected == checksum, f"input hash mismatch at {path}")
        inputs[path.relative_to(ROOT).as_posix()] = checksum
        return raw

    def scores(fold, split, method, seed, labels, hashes):
        path = HEADS[method] / f"fold_{fold}/{split}/training/M1/iemocap/{method}/seed_{seed}.heads.pt"
        raw = read(path, hashes[f"{method}/{seed}"])
        item = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        x = item["logits"].numpy()
        require((item["method"], item["seed"], item["round"]) == (method, seed, 200)
                and item["modality_names"] == SLOTS and item["slot_ids"].tolist() == [0, 1, 2]
                and np.array_equal(item["labels"].numpy(), labels)
                and x.shape == (len(labels), 3, 4) and x.dtype == np.float32 and np.isfinite(x).all(),
                f"misaligned scores at {path}")
        return x

    config = json.loads(read(REF / "context_config.json"))
    require(config["half_life_s"] == 20 and config["uniform_pseudocount"] == 1 and config["rounds"] == 200
            and config["inner_seeds"] == list(SEEDS[:2]) and config["outer_seeds"] == list(SEEDS),
            "context protocol mismatch")
    outer = json.loads(read(ENC / "outer_hashes.json", config["outer_hash"]))
    rows = json.loads(read(MANIFEST))["samples"]
    by_session = {f: [r for r in rows if r["session_id"] == f] for f in FOLDS}
    require(sum(map(len, by_session.values())) == len(rows) == len({r["utterance_id"] for r in rows}),
            "incomplete or duplicate utterances")
    labels = {f: np.array([r["label"] for r in ss]) for f, ss in by_session.items()}
    coverage, runs, sessions, summaries = [], {}, {}, {}
    masked = defaultdict(list)
    max_beta_error, coefficients = 0., 0
    for f in FOLDS:
        val = (f - 2) % 5 + 1
        cal = json.loads(read(ENC / f"fold_{f}/calibration.json"))
        alt = json.loads(read(REF / f"fold_{f}/accuracy.json"))
        require(all((p["test"], p["calibration_session"]) == (f, val) for p in (cal, alt))
                and cal["groups"] == alt["groups"] and alt["slots"] == SLOTS, f"split mismatch S{f}")
        blocks = list(history_blocks(by_session[f]))
        n_history = sum(int((w > 0).any(axis=1).sum()) for _, w in blocks)
        y = labels[f]
        coverage.append(dict(fold=f, calibration_session=val, samples=len(y), with_history=n_history,
                             pairs=sum(int(np.count_nonzero(w)) for _, w in blocks)))
        for method in HEADS:
            beta = np.asarray(cal["params"][method]["beta"])
            require(beta.tolist() == alt["params"][method]["temperature"]["beta"] and all(
                    cal["inner_hashes"][f"{method}/{s}"] == alt["inner_hashes"][f"{method}/{s}"]
                    for s in SEEDS[:2]), f"calibration versions disagree S{f} {method}")
            inner = [scores(f, "inner", method, s, labels[val], cal["inner_hashes"]) for s in SEEDS[:2]]
            fit = refit(np.concatenate(inner), np.tile(labels[val], len(inner)))
            delta = float(np.max(np.abs(fit - beta)))
            require(delta <= TOL, f"temperature refit mismatch S{f} {method}: {delta}")
            max_beta_error = max(max_beta_error, delta)
            coefficients += beta.size
            for s in SEEDS:
                x = scores(f, "outer", method, s, y, outer[str(f)])
                scaled = x * beta.astype(x.dtype)[None, :, None]
                z = scaled.sum(axis=1)
                for i, slot in enumerate(SLOTS):
                    for name, logits in ((slot, scaled[:, i]), ("without_"+slot, np.delete(scaled,i,axis=1).sum(axis=1))):
                        masked[method, name, f].append(float((logits.argmax(1) == y).mean()))
                raw = probabilities(z.astype(np.float64))
                adjusted = z.copy()
                for ids, w in blocks:
                    adjusted[ids] += np.log1p(4 * (w @ raw[ids])).astype(z.dtype)
                base = z.argmax(axis=1)
                for rule, pred in zip(RULES, (base, adjusted.argmax(axis=1))):
                    runs[method, rule, f, s] = dict(
                        samples=len(y), with_history=n_history if rule == "same_speaker" else 0,
                        changed=int((pred != base).sum()), corrected=int(((base != y) & (pred == y)).sum()),
                        harmed=int(((base == y) & (pred != y)).sum()), **metrics(y, pred))
            for rule in RULES:
                group = [runs[method, rule, f, s] for s in SEEDS]
                sessions[method, rule, f] = dict(samples=len(y), **{k: mean(g[k] for g in group) for k in METRICS},
                    **{k + "_sd": stdev(g[k] for g in group) for k in METRICS})

    for method in HEADS:
        for rule in RULES:
            group = [sessions[method, rule, f] for f in FOLDS]
            summaries[method, rule] = {k: mean(g[k] for g in group) for k in METRICS}
            summaries[method, rule].update({k + "_session_sd": stdev(g[k] for g in group) for k in METRICS})

    def table(name):
        return csv.DictReader(io.StringIO(read(REF / f"tables/{name}.csv").decode()))

    direct = [r for r in table("context_coverage") if r["rule"] == "same_speaker" and float(r["delay_s"]) == 0]
    require(len(direct) == 5 and all(int(r[k]) == c[k] for r, c in zip(sorted(direct, key=lambda r: int(r["fold"])),
            coverage) for k in ("fold", "samples", "with_history", "pairs")), "history coverage mismatch")
    max_error = {k: 0. for k in METRICS}
    checked = {}
    for prefix in ("", "context_"):
        for name, data, fields in (("runs", runs, ("fold", "seed")), ("sessions", sessions, ("fold",)),
                                   ("summary", summaries, ())):
            ref = prefix + name
            pending = {k for k in data if prefix or k[1] == "temperature"}
            checked[ref] = len(pending)
            for r in table(ref):
                if r["method"] not in HEADS or r["rule"] not in (RULES if prefix else RULES[:1]):
                    continue
                key = (r["method"], r["rule"], *(int(r[k]) for k in fields))
                require(key in pending, f"unexpected or duplicate reference {ref} {key}")
                pending.remove(key)
                for field, value in data[key].items():
                    if not prefix and field in ("changed", "corrected", "harmed", "with_history"):
                        continue
                    error = abs(value - float(r[field]))
                    require(error <= TOL, f"{ref} {key} {field} mismatch: {error}")
                    if field in METRICS:
                        max_error[field] = max(max_error[field], error)
            require(not pending, f"missing {ref} references: {pending}")

    heads = [p for p in inputs if p.endswith(".heads.pt")]
    ablation = list(table("diagnosis_modalities"))
    for (m, rule, f), values in masked.items():
        col = "msl_accuracy" if m == "msl_cycle" else "fed_accuracy"
        rec, = [r for r in ablation if r["rule"] == rule and int(r["session"] if r["session"] != "mean" else 0) == f]
        require(len(values) == 3 and abs(mean(values)-float(rec[col])) <= TOL, f"{m} {rule} S{f}")
    require(len(masked) == 60, "incomplete modality diagnostics")
    for r in ablation:
        if r["session"] == "mean":
            for m, col in (("msl_cycle","msl"), ("fedavg_lf","fed")):
                full = summaries[m,"temperature"]["accuracy"]
                score = full if r["rule"] == "temperature" else mean(
                    mean(masked[m, r["rule"], f]) for f in FOLDS)
                require(abs(score-float(r[col+"_accuracy"])) <= TOL
                        and abs(100*(full-score)-float(r[col+"_full_minus_rule_pp"])) <= TOL,
                        "unexpected modality summary")
    (REPORT.parent/"modality_diagnostics.csv").write_bytes((REF/"tables/diagnosis_modalities.csv").read_bytes())
    checked["context_coverage"] = len(direct)
    report = dict(round=200, inner_seeds=SEEDS[:2], outer_seeds=SEEDS,
                  inner_score_files=sum("/inner/" in p for p in heads),
                  outer_score_files=sum("/outer/" in p for p in heads),
                  inverse_temperatures_refit=int(coefficients), unique_utterances=len(rows),
                  same_speaker_history_utterances=sum(c["with_history"] for c in coverage),
                  history_half_life_s=20, metric_unit="fraction", tolerance=TOL,
                  rule_evaluations=len(runs), masked_fold_means_checked=len(masked),
                  reference_rows_checked=checked, coverage=coverage,
                  max_abs_inverse_temperature_error=max_beta_error, max_abs_metric_error=max_error,
                  fold_means=[dict(method=m, rule=r, fold=f, **values) for (m, r, f), values in sessions.items()],
                  session_macro_means=[dict(method=m, rule=r, **values) for (m, r), values in summaries.items()],
                  inputs_sha256=dict(sorted(inputs.items())))
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
