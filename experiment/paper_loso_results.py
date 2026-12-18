"""Verify and summarize native IEMOCAP LOSO endpoints, excluding calibration."""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path
from statistics import mean, stdev

import torch

from experiment.iemocap_encoder import ROOT as ENCODER
from experiment.iemocap_loso import SESSIONS, lock_json, split_sessions
from experiment.iemocap_results import check_groups, check_run, video_row
from experiment.iemocap_system_train import (
    CHECKPOINTS, CYCLE, FED, METHODS as SYSTEM_METHODS, ROOT as SYSTEM, check_replay,
)
from experiment.iemocap_validation import CACHE, FEATURE_RECIPE, inner_payload
from experiment.paper_loso_discovery import checked_source, grouped
from experiment.paper_loso_train import BASE, FIXED, METHODS, ROOT, register, source, split_hashes
from experiment.submission.common import digest, read_csv, write_csv
from msl.datasets.pipeline import read_true_modality
from msl.evaluation.csv import FIELDS, validate_formal_csv
from msl.protocol import FEDERATED_METHODS, ROUNDS, SEEDS
from msl.split_learning.scheduling import (
    FixedBudgetGroupRoundRobinScheduler, RandomScheduler, canonicalize_groups,
)

ALL = (*METHODS, *SYSTEM_METHODS)
METRICS = FIELDS[1:]
SIZES = dict(zip(SESSIONS, (1085, 1023, 1151, 1031, 1241), strict=True))


def read_json(path):
    return json.loads(path.read_text())


def equal_payload(left, right):
    """Check nested tensor data regardless of serialized dictionary order."""
    if type(left) is not type(right):
        return False
    if isinstance(left, torch.Tensor):
        return left.dtype == right.dtype and torch.equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(equal_payload(v, right[k]) for k, v in left.items())
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(equal_payload(x, y) for x, y in zip(left, right))
    return left == right


def check_fixed():
    """Session 5 was trained separately under a different protocol name."""
    fixed, outer = FIXED / "preparation/iemocap", source(5) / "iemocap"
    check_groups(fixed)
    audit = read_json(FIXED / "audit.json")
    if audit["status"] != "passed" or audit["manifest"]["splits"]["test"]["sessions"] != [5]:
        raise ValueError("missing fixed Session 5 cache audit")
    a, b = (read_json(p / "partition.json") for p in (fixed, outer))
    names = a.pop("split_protocol"), b.pop("split_protocol")
    if names != ("paper_holdout_v1", "iemocap_loso_5_outer_v1") or a != b:
        raise ValueError("held-out Session 5 client partition mismatch")
    data = [torch.load(p / "dataset.pt", map_location="cpu", weights_only=True, mmap=True)
            for p in (fixed, outer)]
    if not equal_payload(*data):
        raise ValueError("held-out Session 5 features or labels changed")
    for key, sha in split_hashes(5).items():
        if key not in ("partition.json", "discovery/assignments.csv") and digest(fixed / key) != sha:
            raise ValueError(f"held-out Session 5 input changed at {key}")
    if grouped(fixed, "robust") != grouped(outer, "robust"):
        raise ValueError("held-out Session 5 robust partition mismatch")
    return [fixed / name for name in ("dataset.pt", "partition.json", "discovery/assignments.csv")]


def check_inputs(root, *, rebuild=False):
    if not (root / "protocol.json").is_file():
        raise ValueError("training protocol is missing")
    register(root)
    inputs = read_json(ENCODER / "inputs.json")
    protocol = read_json(SYSTEM / "protocol.json")
    if (protocol["inputs"] != digest(ENCODER / "inputs.json")
            or protocol["outer"] != digest(ENCODER / "outer_hashes.json")):
        raise ValueError("system runs do not reference the original preparations")
    paths = [root / "protocol.json", SYSTEM / "protocol.json", ENCODER / "inputs.json",
             ENCODER / "outer_hashes.json", FIXED / "audit.json", *check_fixed()]
    cache = CACHE / "processed" / FEATURE_RECIPE
    cache_hashes = read_json(BASE / "cache_hashes.json")
    if any(digest(cache / name) != sha for name, sha in cache_hashes.items()):
        raise ValueError("feature cache hash mismatch")
    replay = root / "cache_replay.json"
    if rebuild or not replay.exists():
        # Match the historical preparation's reduction order exactly.
        torch.set_num_threads(2)
    for fold in SESSIONS:
        src = source(fold) / "iemocap"
        for key, sha in split_hashes(fold).items():
            if inputs[str((src / key).relative_to(BASE))] != sha:
                raise ValueError(f"fold {fold} encoder or partition drift at {key}")
        split = read_json(src.parents[1] / "split.json")
        payload = torch.load(src / "dataset.pt", map_location="cpu", weights_only=True, mmap=True)
        if rebuild or not replay.exists():
            if not equal_payload(payload, inner_payload(CACHE, *split_sessions(fold, "outer"))):
                raise ValueError(f"cannot reproduce standardized fold {fold} tensors from feature cache")
            print(f"Verified fold {fold} train and test tensors against cache", flush=True)
        for part, desc in (("train", "train"), ("test", "validation")):
            block = payload[part]
            if (sorted(block["session_ids"].unique().tolist()) != split[desc]["sessions"]
                    or torch.bincount(block["labels"]).tolist() != split[desc]["class_counts"]
                    or len(block["labels"]) != sum(SIZES[s] for s in split[desc]["sessions"])):
                raise ValueError(f"fold {fold} {part} split drift")
        checked_source(root, fold)
        paths.extend((src / "dataset.pt", src.parents[1] / "split.json", root / f"fold_{fold}/isodata.json"))
    lock_json(root / "inputs.json", {str(path): digest(path) for path in paths})
    lock_json(replay, dict(cache=cache_hashes, inputs=digest(root / "inputs.json"),
                           exact_standardized_folds=list(SESSIONS), cpu_threads=2))


def partitions(root, fold):
    outer = source(fold) / "iemocap"
    prep = checked_source(root, fold) / "iemocap"
    truth = canonicalize_groups({c: v[0] for c, v in read_true_modality(outer / "formal_modality.csv").items()})
    robust, original = grouped(outer, "robust"), grouped(prep, "isodata")
    if robust != truth or original.keys() != truth.keys():
        raise ValueError("unexpected client IDs or inconsistent robust discovery audit")
    row, = (r for r in read_csv(prep / "discovery/metrics.csv") if r["method"] == "isodata")
    record = dict(fold=fold, samples=SIZES[fold], clients=len(robust),
                  robust_ari=read_json(outer.parents[1] / "split.json")["ari"],
                  isodata_q=int(row["q_hat"]), isodata_ari=float(row["ari"]),
                  isodata_hungarian_acc=float(row["hungarian_acc"]), same_partition=original == robust)
    return robust, original, record


def locate(root, fold, method, seed):
    if method in SYSTEM_METHODS:
        origin, directory = "system_outer", SYSTEM / f"fold_{fold}/outer"
    elif fold == 5:
        origin, directory = "fixed_s5", FIXED
    else:
        origin, directory = "paper_loso", root / f"fold_{fold}"
    return origin, directory / f"training/M1/iemocap/{method}/seed_{seed}.csv"


def reference_curves():
    """Two pre-existing exports of native trajectories cross-check reused CSVs."""
    refs = {}
    for is_system, path in ((True, SYSTEM), (False, FIXED)):
        for row in read_csv(path / "tables/curves.csv"):
            if (is_system and row["rule"] != "raw") or (not is_system and row["method"] not in METHODS):
                continue
            key = int(row.get("fold", 5)), row["method"], int(row["seed"]), int(row["round"])
            if key in refs:
                raise ValueError(f"duplicate reference trajectory at {key}")
            refs[key] = {k: float(row[k]) for k in METRICS if k in row}
    wanted = set(product(SESSIONS, SYSTEM_METHODS, SEEDS, CHECKPOINTS))
    wanted.update(product((5,), METHODS, SEEDS, CHECKPOINTS))
    if refs.keys() != wanted:
        raise ValueError("incomplete reference panel")
    return refs


def validate_run(root, fold, method, seed, robust, original, refs, constants):
    origin, path = locate(root, fold, method, seed)
    rows = validate_formal_csv(path)
    files = [path]
    if method in SYSTEM_METHODS:
        reference = (BASE if method == FED else ENCODER) / path.relative_to(SYSTEM)
        check_replay(path, reference)
        files.extend((reference, reference.with_suffix(".heads.pt"), path.with_suffix(".heads.pt")))
    for r in rows:
        count = SIZES[fold] * float(r["accuracy"])
        if abs(count - round(count)) > 1e-8:
            raise ValueError(f"accuracy incompatible with test size in {path}")
        if origin != "paper_loso":
            ref = refs[fold, method, seed, int(r["round"])]
            if any(float(r[k]) != v for k, v in ref.items()):
                raise ValueError(f"mismatched native trajectory at {path}")
    endpoint = {k: float(rows[-1][k]) for k in METRICS}
    if method not in FEDERATED_METHODS:
        files.append(path.with_suffix(".video.json"))
        video_row(files[-1], method, seed, endpoint["accuracy"], SIZES[fold], constants.get(str(fold), 0))
    groups = original if method == "mu_splitfed" else robust
    if method != "cool_inspired":
        scheduler = (RandomScheduler(sorted(groups), 3, seed) if method in ("random", FED)
                     else FixedBudgetGroupRoundRobinScheduler(groups, 3, seed))
        selected = [scheduler.sample_round() for _ in range(ROUNDS)]
    else:
        selected = []  # MOCS is adaptive, use its observed selection sequence.
    steps = None
    if method != "random":
        files.append(path.with_suffix(".json"))
        audit = read_json(files[-1])
        if "offload_plans" in audit or "loss_weighting" in audit:
            raise ValueError(f"unexpected training variant at {path}")
        if method in FEDERATED_METHODS:
            budget_source = "isodata" if origin == "fixed_s5" else "robust"
            if audit.get("budget_source", "isodata") != budget_source:
                raise ValueError(f"unexpected scalar budget source in {path}")
        steps, _ = check_run(audit, method, seed, selected)
        observed = [e["selected"] for e in audit["rounds"]]
        if method != "cool_inspired" and selected != observed:
            raise ValueError(f"unexpected client schedule in {path}")
        selected = observed
    full = sum(len({robust[c] for c in ids}) == 3 for ids in selected)
    key = dict(fold=fold, method=method, seed=seed)
    run = dict(**key, samples=SIZES[fold], **endpoint, all_modalities_rounds=full,
               schedule="reconstructed" if method == "random" else "logged",
               server_or_fusion_steps=steps, origin=origin, source=str(path), sha256=digest(path))
    curves = [dict(**key, **r) for r in rows]
    return run, curves, files


def summarize(runs):
    indexed = {(r["fold"], r["method"], r["seed"]): r for r in runs}
    if len(indexed) != len(runs) or indexed.keys() != set(product(SESSIONS, ALL, SEEDS)):
        raise ValueError("missing, duplicate or unexpected LOSO endpoints")
    sessions, summary, paired = [], [], []
    for method in ALL:
        block = []
        for f in SESSIONS:
            record = dict(method=method, fold=f, seeds=len(SEEDS), samples=SIZES[f])
            for k in METRICS:
                values = [indexed[f, method, s][k] for s in SEEDS]
                record[k], record[k + "_seed_sd"] = mean(values), stdev(values)
            block.append(record)
        sessions.extend(block)
        overall = dict(method=method, folds=len(SESSIONS), runs=len(block) * len(SEEDS))
        for k in METRICS:
            values = [r[k] for r in block]
            overall[k], overall[k + "_session_sd"] = mean(values), stdev(values)
        overall["pooled_accuracy"] = sum(r["accuracy"] * r["samples"] for r in block) / sum(SIZES.values())
        summary.append(overall)
        if method != CYCLE:
            for f, s in product(SESSIONS, SEEDS):
                diff = {k + "_delta_pp": 100 * (indexed[f, CYCLE, s][k] - indexed[f, method, s][k])
                        for k in METRICS}
                paired.append(dict(fold=f, seed=s, method=CYCLE, comparator=method, **diff))
    return sessions, summary, paired


def run(root):
    check_inputs(root)
    previous = root / "audit.json"
    if previous.exists():
        for name, sha in read_json(previous)["sha256"].items():
            if digest(Path(name)) != sha:
                raise ValueError(f"previously verified file changed at {name}")
    refs = reference_curves()
    constants = read_json(FIXED / "audit.json")["modalities"]["video"]["constant_by_session"]
    files = [root / "inputs.json", root / "cache_replay.json", BASE / "cache_hashes.json",
             SYSTEM / "tables/curves.csv", FIXED / "tables/curves.csv"]
    runs, curves, discovery = [], [], []
    for f in SESSIONS:
        robust, original, record = partitions(root, f)
        warmup = {}
        for method, seed in product(ALL, SEEDS):
            row, trace, inputs = validate_run(root, f, method, seed, robust, original, refs, constants)
            runs.append(row)
            curves.extend(trace)
            files.extend(inputs)
            if method in ("msl_robust", "mu_splitfed"):
                warmup[method, seed] = [tuple(r[k] for k in METRICS) for r in trace if int(r["round"]) <= 20]
        matched = sum(warmup["msl_robust", s] == warmup["mu_splitfed", s] for s in SEEDS)
        if record["same_partition"] and matched != len(SEEDS):
            raise ValueError(f"matched partition fails shared warmup replay at fold {f}")
        discovery.append(dict(**record, identical_warmup_seeds=matched))
    sessions, summary, paired = summarize(runs)
    tables = dict(summary=summary, sessions=sessions, runs=runs, curves=curves, paired=paired, discovery=discovery)
    for name, data in tables.items():
        path = root / "tables" / f"{name}.csv"
        write_csv(path, data)
        files.append(path)
    files.extend(Path("experiment") / f"paper_loso_{name}.py" for name in ("train", "discovery", "results"))
    lock_json(previous, dict(inference="native", round=ROUNDS,
              counts={k: len(v) for k, v in tables.items()}, sha256={str(p): digest(p) for p in files}))
    print((root / "tables/summary.csv").read_text(), end="")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--check-inputs", action="store_true")
    args = p.parse_args()
    if args.check_inputs:
        check_inputs(args.root, rebuild=True)
    else:
        run(args.root)
