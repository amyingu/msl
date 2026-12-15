"""Independently audit the IEMOCAP dialogue diagnostic with pairwise NumPy weights.

Use terminal scores from the *system* replay. Fit temperatures via root finding,
then check all reference records without calling the dialogue or fusion modules.
"""
import json
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.optimize import brentq
from scipy.special import softmax
from sklearn.metrics import accuracy_score, f1_score, recall_score
import torch

from experiment.submission.common import read_csv, write_csv, export_json, digest
from msl.datasets.iemocap import FEATURE_RECIPE

ROOT = Path("outputs/iemocap-accuracy-v1")
SYSTEM = Path("outputs/iemocap-system-v1")
BASE = Path("outputs/iemocap-loso-v1")
MANIFEST = Path("outputs/iemocap-v1/feature_cache/processed") / FEATURE_RECIPE / "manifest.json"
METHODS = ("msl_cycle", "fedavg_lf")
SEEDS = (101, 202, 303)
SESSIONS = (1, 2, 3, 4, 5)
RULES = ("temperature", "same_speaker", "whole_dialogue")
DELAYS = (0, 1, 5)


def read_json(path):
    return json.loads(path.read_text())


def scores(f, split, method, seed, y, checksum):
    path = SYSTEM / f"fold_{f}/{split}/training/M1/iemocap/{method}/seed_{seed}.heads.pt"
    if digest(path) != checksum:
        raise ValueError("altered replay")
    p = torch.load(path, weights_only=True, map_location="cpu")
    x = p["logits"].numpy()
    if (p["method"] != method or p["round"] != 200 or p["seed"] != seed
            or x.shape != (len(y), 3, 4) or not np.isfinite(x).all()
            or p["slot_ids"].tolist() != [0, 1, 2] or not np.array_equal(p["labels"].numpy(), y)
            or not np.array_equal(x, p["history"][200].numpy())):
        raise ValueError("invalid terminal score alignment")
    return x


def temperature(x, y):
    """Solve the class-balanced NLL derivative on the same bounded interval."""
    true = x[np.arange(len(y)), y]
    weights = 1. / np.bincount(y)[y]

    def derivative(beta):
        return weights @ ((softmax(x * beta, axis=-1) * x).sum(-1) - true)

    if derivative(.05) >= 0:
        return .05
    if derivative(4.) <= 0:
        return 4.
    return brentq(derivative, .05, 4.)


def temporal_weights(turns, same_speaker, delay):
    # Rows receive evidence, columns supply it. ID equality is the only
    # group feature. No class labels or transcript content enter this step.
    starts = np.array([x["start_time"] for x in turns])
    ends = np.array([x["end_time"] for x in turns])
    if not (np.isfinite(starts).all() and np.isfinite(ends).all()
            and (starts >= 0).all() and (starts < ends).all()):
        raise ValueError("invalid intervals")
    keep = starts[:, None] >= ends[None, :] + delay
    for k in ("session_id", "dialog_id", "speaker") if same_speaker else ("session_id", "dialog_id"):
        keys = np.array([t[k] for t in turns])
        keep &= keys[:, None] == keys[None, :]
    weights = np.zeros(keep.shape, dtype=float)
    i, j = np.where(keep)
    weights[i, j] = np.exp2((ends[j] - starts[i]) / 20.)
    return weights


def compare(y, estimated, raw, support, expected):
    metrics = dict(accuracy=accuracy_score(y, estimated), macro_f1=f1_score(y, estimated, average="macro"),
                   uar=recall_score(y, estimated, average="macro"), samples=len(y),
                   with_history=support, changed=(raw != estimated).sum(),
                   corrected=((raw != y) & (estimated == y)).sum(),
                   harmed=((raw == y) & (estimated != y)).sum())
    for k, v in metrics.items():
        if not np.isclose(v, float(expected[k]), rtol=0, atol=1.e-10):
            raise ValueError(f"context audit differs for {k}")


def run():
    if digest(MANIFEST) != read_json(BASE / "cache_hashes.json")["manifest.json"]:
        raise ValueError("changed sample IDs")
    data = read_json(MANIFEST)["samples"]
    if len(data) != 5531 or len({r["utterance_id"] for r in data}) != len(data):
        raise ValueError("incorrect utterance count")
    for r in data:
        session, uid = r["session_id"], r["utterance_id"]
        dialogue, speaker = uid.rsplit("_", 1)
        if (session not in SESSIONS or not uid.startswith(f"Ses{session:02d}") or r["dialog_id"] != dialogue
                or r["speaker"] not in ("M", "F") or speaker[0] != r["speaker"]):
            raise ValueError("misaligned session, dialogue or speaker")
    reference = read_json(SYSTEM / "curve_audit.json")
    runs = read_csv(ROOT / "tables/context_runs.csv")
    expected = {(int(r["fold"]), r["method"], int(r["seed"]), r["rule"]): r for r in runs}
    if len(expected) != len(runs):
        raise ValueError("duplicate context records")
    by_method, coverage, errors = [], [], []
    for f in SESSIONS:
        prior = 5 if f == 1 else f - 1
        meta = SYSTEM / f"fold_{f}/curve_calibration.json"
        if digest(meta) != reference["calibration_hashes"][str(f)]:
            raise ValueError("changed calibration panel")
        cal = read_json(meta)
        if (cal["test"], cal["calibration_session"]) != (f, prior):
            raise ValueError("changed calibration split")
        inner_y = np.array([r["label"] for r in data if r["session_id"] == prior])
        turns = [r for r in data if r["session_id"] == f]
        y = np.array([r["label"] for r in turns])
        matrices = {(rule, gap): temporal_weights(turns, rule == "same_speaker", gap)
                    for rule in RULES[1:] for gap in (DELAYS if rule == "same_speaker" else (0,))}
        for (rule, gap), weights in matrices.items():
            coverage.append(dict(fold=f, rule=rule, delay_s=gap, samples=len(y),
                                 with_history=int(weights.any(1).sum()), pairs=int(np.count_nonzero(weights))))
        for m in METHODS:
            xs = [scores(f, "inner", m, seed, inner_y, cal["inner_hashes"][f"{m}/{seed}"]) for seed in SEEDS[:2]]
            x = np.concatenate(xs).astype(float)
            fitted = [temperature(x[:, k], np.tile(inner_y, 2)) for k in range(3)]
            errors.append(float(np.abs(np.array(fitted) - cal["params"][m]["200"]["beta"]).max()))
            if errors[-1] > 1.e-8:
                raise ValueError("independent temperature check failed")
            for seed in SEEDS:
                x = scores(f, "outer", m, seed, y, reference["outer_hashes"][f"{f}/{m}/{seed}"])
                z = (x * np.array(fitted, dtype=x.dtype)[None, :, None]).sum(1)
                raw = z.argmax(1)
                compare(y, raw, raw, 0, expected.pop((f, m, seed, RULES[0])))
                for (rule, gap), weights in matrices.items():
                    probabilities = softmax(z.astype(float), axis=1)
                    prediction = (z + np.log(0.25 + weights @ probabilities)).argmax(1)
                    support = weights.any(1)
                    if not np.array_equal(prediction[~support], raw[~support]):
                        raise ValueError("changed predictions without history")
                    if gap == 0:
                        compare(y, prediction, raw, support.sum(), expected.pop((f, m, seed, rule)))
                    if rule == "same_speaker":
                        by_method.append((m, gap, accuracy_score(y, prediction)))
    if expected:
        raise ValueError("unmatched context rows")
    sensitivity = [dict(method=m, delay_s=d, accuracy=mean(v for name, gap, v in by_method if (name, gap) == (m, d)))
                   for m in METHODS for d in DELAYS]
    result = dict(replay_files=len(errors) * (2 + len(SEEDS)), run_records=len(runs),
                  max_inverse_temperature_error=max(errors), samples=len(data),
                  dialogs=len({r["dialog_id"] for r in data}))
    write_csv(ROOT / "tables/context_coverage.csv", coverage)
    write_csv(ROOT / "tables/context_latency.csv", sensitivity)
    export_json(ROOT / "context_audit.json", result)
    print(result, sensitivity)


if __name__ == "__main__":
    run()
