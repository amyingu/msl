"""Run the three cross-cycle policies from the frozen sample-aligned panels."""
from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time

import torch

from experiment.alignment import rotation
from experiment.alignment.prepare import ROOT as FIXED, load_panel
from experiment.alignment.rotation import ROOT, POLICIES, build_plan, fixed_policy, validate_schedule
from experiment.har.discover import guard
from experiment.order.plan import BATCH, ROUNDS, selection_digest
from experiment.order.train import LIMITS, PANELS, read, require
from experiment.submission.common import digest, read_csv, write_csv
from msl.evaluation.csv import validate_formal_csv
from msl.protocol import SEEDS
from msl.run import write_json
from msl.split_learning.alignment import SampleIdBinder
from msl.split_learning.runner import train_formal


def schedule(ds, fold, seed, policy, groups, catalog, *, create=False):
    rel = Path(ds) / f"fold_{fold}"
    base = FIXED / rel
    directory = ROOT / rel / f"seed_{seed}" / policy
    path = directory / "rounds.csv"
    fixed = base / f"seed_{seed}" / fixed_policy(policy)
    metadata = read(fixed / "plan.json")
    discovery = digest(base / "discovery.json")
    require(metadata["discovery_sha256"] == discovery and
            metadata["rounds_sha256"] == digest(fixed / "rounds.csv"), fixed)
    baseline = read_csv(fixed / "rounds.csv")
    context = dict(dataset=ds, fold=fold, seed=seed, policy=policy, discovery_sha256=discovery,
                   fixed_plan_sha256=digest(fixed / "plan.json"), rotation_sha256=digest(Path(rotation.__file__)))
    if create and not (directory / "plan.json").exists():
        rows = build_plan(ds, fold, seed, policy, groups, catalog, baseline)
        validate_schedule(rows, groups, catalog, policy)
        write_csv(path, rows)
        write_json(directory / "plan.json", dict(**context, rounds_sha256=digest(path),
                                                  selection_sha256=selection_digest(rows)))
    rows = read_csv(path)
    require(read(directory / "plan.json") == dict(**context, rounds_sha256=digest(path),
                                                   selection_sha256=selection_digest(rows)), directory)
    selected = validate_schedule(rows, groups, catalog, policy)
    return directory, selected


def verify(directory, fixed, context):
    stamp = read(directory / "run.json")
    require(all(stamp[k] == v for k, v in context.items()) and
            stamp["curve_sha256"] == digest(directory / "curve.csv") and
            stamp["plan_sha256"] == digest(directory / "plan.json") and
            stamp["matched_rows"] == stamp["total_rows"] == ROUNDS*BATCH, directory)
    curve = validate_formal_csv(directory / "curve.csv")
    target = fixed / "aligned"
    old = read(target / "run.json")
    require(old["plan_sha256"] == digest(fixed / "plan.json") and
            old["curve_sha256"] == digest(target / "curve.csv"), target)
    require(curve[:2] == validate_formal_csv(target / "curve.csv")[:2], "control mismatch before rematching")
    return stamp, curve


def run(ds, fold, seed, policy, groups, catalog, request):
    base = FIXED / ds / f"fold_{fold}"
    fixed = base / f"seed_{seed}" / fixed_policy(policy)
    directory, selected = schedule(ds, fold, seed, policy, groups, catalog, create=True)
    context = dict(dataset=ds, fold=fold, seed=seed, policy=policy, mode="aligned")
    if not (directory / "run.json").exists():
        fraction, minimum = LIMITS[ds]
        device = guard(request, fraction=fraction, min_mib=minimum)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        print("Train", ds, fold, seed, policy, flush=True)
        start = time.monotonic()
        binder = SampleIdBinder(BATCH, seed, catalog)
        with TemporaryDirectory(dir=directory) as work:
            result = train_formal(ds, "isodata", seed, base / "preparation", Path(work), request,
                                  rounds=ROUNDS, selection_plan=selected, sample_binder=binder)
            curve = validate_formal_csv(result)
            require(curve[:2] == validate_formal_csv(fixed / "aligned/curve.csv")[:2], "initial cycle mismatch")
            shutil.copyfile(result, directory / "curve.csv")
        require(binder.matched_rows == ROUNDS*BATCH, "sample mismatch")
        meta = dict(**context, total_rows=ROUNDS*BATCH, matched_rows=binder.matched_rows,
                    seen_ids=len(binder.seen_ids), batch_sha256=binder.batch_digest.hexdigest(),
                    device=str(device), torch=str(torch.__version__), wall_s=time.monotonic()-start,
                    plan_sha256=digest(directory / "plan.json"), curve_sha256=digest(directory / "curve.csv"))
        if device.type == "cuda":
            meta.update(gpu=torch.cuda.get_device_name(), peak_bytes=torch.cuda.max_memory_reserved())
            torch.cuda.empty_cache()
        gc.collect()
        write_json(directory / "run.json", meta)
        print("Done", ds, fold, seed, policy, meta["seen_ids"], curve[-1]["accuracy"], round(meta["wall_s"], 2),
              flush=True)
    verify(directory, fixed, context)


def main(args):
    os.umask(0o077)
    for ds in args.dataset:
        for fold in range(PANELS[ds]):
            if args.fold and fold not in args.fold:
                continue
            groups, catalog = load_panel(FIXED / ds / f"fold_{fold}", ds, fold)
            for seed in args.seed:
                for policy in args.policy:
                    run(ds, fold, seed, policy, groups, catalog, args.device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=PANELS, nargs="+", default=list(PANELS))
    parser.add_argument("--seed", type=int, choices=SEEDS, nargs="+", default=SEEDS)
    parser.add_argument("--policy", choices=POLICIES, nargs="+", default=POLICIES)
    parser.add_argument("--fold", type=int, nargs="+")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    main(parser.parse_args())
