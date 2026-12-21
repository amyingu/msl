"""Run paired ISODATA training on frozen schedules, with early test probes."""
from __future__ import annotations

import argparse
from collections import Counter
import gc
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

import torch

from experiment.har.discover import guard, require_panel, verify_discovery
from experiment.submission.common import digest, read_csv, write_csv
from msl.evaluation.csv import validate_formal_csv, FIELDS
from msl.protocol import SEEDS
from msl.run import write_json
from msl.split_learning.common import _load_assignments
from msl.split_learning.runner import train_formal
from msl.split_learning.scheduling import canonicalize_groups, FixedBudgetGroupRoundRobinScheduler

ROOT = Path("outputs/order-v2")
PANELS = {"pamap2": 1, "dsads": 4, "cremad": 5}
POLICIES = ("shuffle", "fast", "dynamic", "joint")
LIMITS = {"pamap2": (.23, 6656), "dsads": (.085, 2800), "cremad": (.06, 2048)}


def require(ok, context):
    if not ok:
        raise ValueError(context)


def read(path):
    return json.loads(path.read_text())


def inputs(ds, fold):
    if ds == "pamap2":
        root = Path("outputs/submission-v1")
        index = read(root / "inputs.json")
        source = Path(index["source"])
        known = index["hashes"]
    else:
        base = "crema-v1" if ds == "cremad" else "har-v1"
        root = Path("outputs") / base / ds / f"fold_{fold}"
        source = root / "preparation"
        protocol = require_panel(root, ds, fold)
        verify_discovery(root, ds)
        known = {str(root / k): v for k,v in read(root / "discovery.json")["artifacts"].items()}
        known.update({str(source / ds / k): v for k,v in protocol["artifacts"].items()})
    panel = source / ds
    groups = canonicalize_groups(_load_assignments(panel / "discovery/assignments.csv", "isodata"))
    require(set(Counter(groups.values()).values()) == {10}, panel)
    files = ["dataset.pt", "partition.json", "formal_modality.csv", "discovery/assignments.csv"]
    files.extend(f"encoders/{c}.pt" for c in sorted(groups))
    hashes = {k: known[str(panel / k)] for k in files}
    if ds == "pamap2":
        for name, value in hashes.items():
            require(digest(panel / name) == value, name)
    refs = {}
    for seed in SEEDS:
        rel = f"training/M1/{ds}/isodata/seed_{seed}.csv"
        p = root / rel
        if ds == "pamap2":
            expected = known[str(source.parent / rel)]
        else:
            audit = read(root / f"runs/isodata/seed_{seed}.json")
            require(audit["discovery_sha256"] == digest(root / "discovery.json"), p)
            expected = audit["artifacts"][rel]
        require(digest(p) == expected, p)
        validate_formal_csv(p)
        refs[seed] = p
    return source, groups, hashes, refs


def selection(folder, ds, fold, seed, policy, groups):
    plan = read(folder / "plan.json")
    path = folder / "rounds.csv"
    require((ds,fold,seed,policy) == tuple(plan[k] for k in ("dataset","fold","seed","policy")), folder)
    require(digest(path) == plan["rounds_sha256"], path)
    rows = read_csv(path)
    require([int(r["round"]) for r in rows] == list(range(1,201)), path)
    selected = tuple(tuple(r["selected"].split()) for r in rows)
    signature = sha256("\n".join(" ".join(r) for r in selected).encode()).hexdigest()
    require(signature == plan["selection_sha256"], path)
    q = len(set(groups.values()))
    require(all([groups.get(c) for c in r] == list(range(q)) for r in selected), path)
    for t in range(0,200,10):
        require(Counter(c for row in selected[t:t+10] for c in row) == Counter(groups.keys()), path)
    if policy == "shuffle":
        sched = FixedBudgetGroupRoundRobinScheduler(groups, q, seed)
        require(all(list(ids) == sched.sample_round() for ids in selected), path)
    return selected, signature


def identical(left, right):
    return len(left) == len(right) and all(float(a[k]) == float(b[k])
        for a,b in zip(left,right,strict=True) for k in FIELDS)


def validate(directory, context):
    info = read(directory / "run.json")
    require(all(info[k] == v for k,v in context.items()), directory)
    for key in ("curve","early"):
        require(digest(directory / f"{key}.csv") == info[key + "_sha256"], directory)
    curve = validate_formal_csv(directory / "curve.csv")
    early = validate_formal_csv(directory / "early.csv",10,1)
    require(identical([early[0],early[-1]],curve[:2]), directory)
    if "reference_sha256" in info:
        require(digest(directory / "reference.csv") == info["reference_sha256"] == info["curve_sha256"],directory)


def train_one(context, directory, selected, source, reference, duplicate, request):
    ds, seed, policy = context["dataset"], context["seed"], context["policy"]
    info = dict(**context, reused_from="", torch=str(torch.__version__))
    if (directory / "run.json").exists():
        validate(directory,context)
        return
    start = time.monotonic()
    if duplicate is not None:
        require(read(duplicate / "run.json")["selection_sha256"] == context["selection_sha256"],duplicate)
        info.update(reused_from=duplicate.name, trained_rounds=0)
        for name in ("early.csv","curve.csv"):
            shutil.copyfile(duplicate / name, directory / name)
    else:
        fraction, minimum = LIMITS[ds]
        device = guard(request, fraction=fraction, min_mib=minimum)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        print("Train",ds,context["fold"],seed,policy,flush=True)
        info["device"] = str(device)
        # A replay of the first cycle checks the original decision and metrics.
        # Only use the archived tail if the selection sequence and both
        # shared checkpoints match exactly, across all three classification metrics.
        original = validate_formal_csv(reference)
        info["original_sha256"] = digest(reference)
        for length in ([10,200] if policy == "shuffle" else [200]):
            with tempfile.TemporaryDirectory(dir=directory) as work:
                probes = []
                result = train_formal(ds,"isodata",seed,source,Path(work),request,
                                      rounds=length,selection_plan=selected[:length],early_scores=probes)
                scores = validate_formal_csv(result,length)
                if length == 10 and not identical(scores,original[:2]):
                    print("Reference differs, rerunning all 200 rounds",flush=True)
                    continue
                write_csv(directory / "early.csv",[scores[0],*probes,scores[1]])
                if length == 10:
                    shutil.copyfile(reference,directory / "reference.csv")
                    shutil.copyfile(reference,directory / "curve.csv")
                    info["reference_sha256"] = digest(reference)
                else:
                    shutil.copyfile(result,directory / "curve.csv")
                info["trained_rounds"] = length
                break
        if device.type == "cuda":
            info.update(peak_bytes=torch.cuda.max_memory_reserved(),gpu=torch.cuda.get_device_name())
            torch.cuda.empty_cache()
        gc.collect()
    curve = validate_formal_csv(directory / "curve.csv")
    early = validate_formal_csv(directory / "early.csv",10,1)
    require(identical([early[0],early[-1]],curve[:2]),directory)
    info.update(wall_s=time.monotonic()-start,curve_sha256=digest(directory / "curve.csv"),
                early_sha256=digest(directory / "early.csv"))
    write_json(directory / "run.json",info)
    print("Done",ds,context["fold"],seed,policy,info["trained_rounds"],curve[-1]["accuracy"],
          round(info["wall_s"],2),flush=True)


def main(args):
    os.umask(0o077)
    for ds in args.dataset or PANELS:
        for fold in range(PANELS[ds]):
            if args.fold is not None and fold not in args.fold:
                continue
            dest = args.root / ds / f"fold_{fold}"
            source, groups, hashes, refs = inputs(ds,fold)
            weights = dest / "weights.json"
            if weights.exists():
                require(read(weights) == hashes, weights)
            else:
                write_json(weights,hashes)
            for seed in args.seed or SEEDS:
                seen = {}
                for policy in (("cycle",) if args.cycle_only else POLICIES):
                    directory = dest / f"seed_{seed}" / policy
                    stamp = directory / "plan.json"
                    deadline = time.monotonic() + args.wait
                    while not stamp.exists() and time.monotonic() < deadline:
                        time.sleep(2)
                    selected, signature = selection(directory,ds,fold,seed,policy,groups)
                    context = dict(dataset=ds,fold=fold,seed=seed,policy=policy,selection_sha256=signature,
                                   plan_sha256=digest(stamp),weights_sha256=digest(weights))
                    train_one(context,directory,selected,source,refs[seed],seen.get(signature),args.device)
                    seen.setdefault(signature,directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--dataset",choices=tuple(PANELS),action="append")
    parser.add_argument("--fold",type=int,action="append")
    parser.add_argument("--seed",type=int,choices=SEEDS,action="append")
    parser.add_argument("--wait",type=int,default=0)
    parser.add_argument("--cycle-only", action="store_true", help="Train only the additional cycle policy")
    main(parser.parse_args())
