"""Explain the locked R200 difference. All masks and subsets are descriptive only."""
from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean

import torch

from experiment.iemocap_encoder import BASE, CYCLE, ROOT as ENCODER
from experiment.iemocap_fusion import INNER_SEEDS
from experiment.iemocap_loso import CACHE, SESSIONS, split_sessions
from experiment.iemocap_loso_checks import check_split, read_run
from experiment.iemocap_loso_results import confusion, measures, unseen_text
from experiment.iemocap_loso_train import FED
from experiment.submission.common import digest, read_csv, write_csv
from msl.datasets.iemocap import FEATURE_RECIPE, MODALITY_NAMES, load_manifest
from msl.protocol import SEEDS
from msl.split_learning.reliability import fit_calibration, fuse

ROOT = Path("outputs/iemocap-accuracy-v1")
CLASSES = ("angry", "happy_excited", "sad", "neutral")
METHODS = (CYCLE, FED)
FULL = "temperature"


def read_reference():
    for line in (ENCODER / "metrics.sha256").read_text().splitlines():
        checksum, filename = line.split()
        if digest(Path(filename)) != checksum:
            raise ValueError("changed reference metrics")
    ref = {}
    for name, group in (("runs", "all"), ("unseen_text", "unseen")):
        for row in read_csv(ENCODER / f"tables/{name}.csv"):
            key = int(row["fold"]), int(row["seed"]), row["method"], row["rule"], group
            if key in ref:
                raise ValueError("duplicate reference")
            ref[key] = row
    return ref


def load_fold(f, rows, hashes):
    folder = Path(f"fold_{f}")
    locked = json.loads((ENCODER / folder / "calibration.json").read_text())
    inner, val = check_split(BASE, f, "inner", rows)
    outer, y = check_split(BASE, f, "outer", rows)
    if (locked["test"] != f or locked["groups"] != inner or inner != outer
            or split_sessions(f, "inner")[1] != (locked["calibration_session"],)):
        raise ValueError("inconsistent split or group assignment")
    panel = {}
    for m in METHODS:
        root = (ENCODER if m == CYCLE else BASE) / folder
        calibration = []
        for s in INNER_SEEDS:
            x, h = read_run(root / "inner", m, s, inner, val)
            if h != locked["inner_hashes"][f"{m}/{s}"]:
                raise ValueError("changed inner run")
            calibration.append(x)
        params = locked["params"][m]
        if params != fit_calibration(torch.cat(calibration), val.repeat(len(calibration))):
            raise ValueError("temperature mismatch")
        for s in SEEDS:
            x, h = read_run(root / "outer", m, s, outer, y)
            if h != hashes[str(f)][f"{m}/{s}"]:
                raise ValueError("changed outer run")
            present = torch.ones(x.shape[:2], dtype=torch.bool)
            pred = {FULL: fuse(x, present, FULL, params).argmax(-1)}
            for i, name in enumerate(MODALITY_NAMES):
                pred[name] = x[:, i].argmax(-1)
                keep = present.clone()
                keep[:, i] = False
                pred["without_" + name] = fuse(x, keep, FULL, params).argmax(-1)
            panel[m, s] = pred
    return y, panel


def diagnose(f, rows, hashes, ref, tables):
    y, panel = load_fold(f, rows, hashes)
    novel = unseen_text(rows, f)
    matrices = {}
    for (m, s), pred in panel.items():
        for rule, labels in pred.items():
            cm = confusion(y, labels)
            matrices[m, s, rule] = cm
            if rule in (FULL, *MODALITY_NAMES):
                for group in (("all", "unseen") if rule == FULL else ("all",)):
                    check = cm if group == "all" else confusion(y[novel], labels[novel])
                    old = ref[f, s, m, rule, group]
                    if (int(old["samples"]) != int(check.sum()) or any(
                            abs(value - float(old[k])) > 1e-10 for k, value in measures(check).items())):
                        raise ValueError("locked metrics did not reproduce")
    for name, mask in (("all", torch.ones_like(novel)), ("unseen", novel), ("repeated", ~novel)):
        if not mask.any():
            raise ValueError("empty text stratum")
        n = int(mask.sum())
        correct = {m: torch.stack([(panel[m, s][FULL] == y)[mask] for s in SEEDS]) for m in METHODS}
        a, b = correct[CYCLE], correct[FED]
        tables["text"].append(dict(session=f, subset=name, samples=n,
            msl_accuracy=float(a.double().mean()), fed_accuracy=float(b.double().mean()),
            msl_only_rate=float((a & ~b).double().mean()), fed_only_rate=float((b & ~a).double().mean()),
            contribution_pp=100 * (int(a.sum()) - int(b.sum())) / (len(SEEDS) * len(y))))
    full = {m: sum(matrices[m, s, FULL] for s in SEEDS) for m in METHODS}
    for rule in panel[CYCLE, SEEDS[0]]:
        combined = {m: sum(matrices[m, s, rule] for s in SEEDS) for m in METHODS}
        msl, fed = (measures(combined[m])["accuracy"] for m in METHODS)
        tables["modalities"].append(dict(
            session=f, rule=rule, msl_accuracy=msl, fed_accuracy=fed, gap_pp=100 * (msl - fed),
            msl_full_minus_rule_pp=100 * (measures(full[CYCLE])["accuracy"] - msl),
            fed_full_minus_rule_pp=100 * (measures(full[FED])["accuracy"] - fed)))
        for i, label in enumerate(CLASSES):
            a, b = (float(cm[i, i]) / int(cm[i].sum()) for cm in combined.values())
            tables["modality_classes"].append(dict(
                session=f, rule=rule, emotion=label, msl_recall=a, fed_recall=b, gap_pp=100 * (a - b)))
        if rule != FULL:
            continue
        cells = {m: full[m].double() / (len(SEEDS) * len(y)) for m in METHODS}
        for i, j in product(range(len(CLASSES)), repeat=2):
            a, b = float(cells[CYCLE][i, j]), float(cells[FED][i, j])
            tables["confusion"].append(dict(session=f, actual=CLASSES[i], predicted=CLASSES[j],
                msl_share=a, fed_share=b, gap_pp=100*(a-b)))
        for i, label in enumerate(CLASSES):
            frac = int((y == i).sum()) / len(y)
            a, b = float(cells[CYCLE][i, i]), float(cells[FED][i, i])
            tables["classes"].append(dict(session=f, emotion=label, fraction=frac,
                msl_recall=a/frac, fed_recall=b/frac, msl_prediction_share=float(cells[CYCLE][:, i].sum()),
                fed_prediction_share=float(cells[FED][:, i].sum()), contribution_pp=100*(a-b)))


def run(root):
    source = CACHE / "processed" / FEATURE_RECIPE
    if digest(source / "manifest.json") != json.loads((BASE / "cache_hashes.json").read_text())["manifest.json"]:
        raise ValueError("manifest changed")
    rows = load_manifest(source)["samples"]
    ref = read_reference()
    hashes = json.loads((ENCODER / "outer_hashes.json").read_text())
    tables = defaultdict(list)
    for session in SESSIONS:
        diagnose(session, rows, hashes, ref, tables)
    for name, keys in (("classes", ("emotion",)), ("confusion", ("actual", "predicted")),
                       ("modality_classes", ("rule", "emotion")),
                       ("modalities", ("rule",)), ("text", ("subset",))):
        grouped = defaultdict(list)
        for row in tables[name]:
            grouped[tuple(row[k] for k in keys)].append(row)
        for values, block in grouped.items():
            if tuple(r["session"] for r in block) != SESSIONS:
                raise ValueError("missing or duplicated session")
            record = dict(session="mean", **dict(zip(keys, values, strict=True)))
            for k in block[0]:
                if k not in record:
                    # Count unique utterances across sessions. Every rate is session-weighted.
                    record[k] = (sum if k == "samples" else mean)(r[k] for r in block)
            tables[name].append(record)
    for session in (*SESSIONS, "mean"):
        gap, = (r["gap_pp"] for r in tables["modalities"] if r["session"] == session and r["rule"] == FULL)
        for name in ("classes", "text"):
            total = sum(r["contribution_pp"] for r in tables[name]
                        if r["session"] == session and r.get("subset") != "all")
            if not math.isclose(gap, total, abs_tol=1e-10):
                raise ValueError("session-normalized contributions do not add up")
    for name, table in tables.items():
        write_csv(root / f"tables/diagnosis_{name}.csv", table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    run(parser.parse_args().root)
