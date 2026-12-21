"""Separate the encoder intervention from ID sampling on frozen adaptive plans."""
from __future__ import annotations

import argparse
import gc
from itertools import product
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time

import torch

from experiment.alignment.prepare import ROOT as ALIGNED, load_panel
from experiment.alignment.rotation_train import schedule, verify
from experiment.har.discover import guard
from experiment.order.plan import BATCH, ROUNDS, paths
from experiment.order.train import LIMITS, PANELS, read, require
from experiment.submission.common import digest
from msl.evaluation.csv import validate_formal_csv
from msl.protocol import DATASETS, SEEDS
from msl.run import write_json
from msl.split_learning import alignment
from msl.split_learning.alignment import LeastUsedIdBinder, SampleIdBinder
from msl.split_learning.runner import train_formal

ROOT = Path("outputs/sampling-v1")
WEIGHTS = ("new", "old")
SAMPLING = ("random", "least", "strict")


def panel(ds, fold):
    rel = Path(ds) / f"fold_{fold}"
    base = ALIGNED / rel
    groups, catalog = load_panel(base, ds, fold)
    old = paths(ds, fold)[1] / ds
    manifest = Path("outputs/order-cycle-v1") / rel / "weights.json"
    original = read(manifest)
    discovery = read(base / "discovery.json")
    require(original["dataset.pt"] == discovery["artifacts"]["dataset.pt"] and
            original["partition.json"] == discovery["original_partition_sha256"], rel)
    for c in groups:
        name = f"encoders/{c}.pt"
        require(digest(old / name) == original[name], old / name)
    return base, groups, catalog, old / "encoders", digest(manifest)


def prepared(work, base, ds, encoders):
    """Only the encoder directory may vary. Never write to the archived panels."""
    dest = work / ds
    dest.mkdir(parents=True)
    for name in ("partition.json", "formal_modality.csv", "dataset.pt", "discovery"):
        (dest / name).symlink_to((base / "preparation" / ds / name).resolve())
    (dest / "encoders").symlink_to(encoders.resolve(strict=True))
    return work


def control(ds, fold, seed, base, groups, catalog):
    folder, selected = schedule(ds, fold, seed, "adaptive", groups, catalog)
    fixed = base / f"seed_{seed}" / "cycle"
    meta, scores = verify(folder, fixed, dict(dataset=ds, fold=fold, seed=seed, policy="adaptive", mode="aligned"))
    return folder, selected, meta, scores


def context(ds, fold, seed, weights, sampler, control_dir, manifest):
    return dict(dataset=ds, fold=fold, seed=seed, weights=weights, sampler=sampler,
                control_sha256=digest(control_dir / "run.json"), old_weights_sha256=manifest,
                binder_sha256=digest(Path(alignment.__file__)))


def check(target, expected):
    meta = read(target / "run.json")
    curve = target / "curve.csv"
    require(all(meta[k] == v for k, v in expected.items()) and meta["curve_sha256"] == digest(curve), target)
    require(meta["matched_rows"] == meta["total_rows"] == ROUNDS*BATCH, target)
    return meta, validate_formal_csv(curve)


def train_one(base, selected, catalog, encoders, target, expected, request, *, reference_ids=None):
    ds, seed, sampler = expected["dataset"], expected["seed"], expected["sampler"]
    if (target / "run.json").exists():
        return check(target, expected)
    target.mkdir(parents=True, exist_ok=True)
    fraction, minimum = LIMITS[ds]
    if ds == "pamap2" and DATASETS[ds].get("host_inputs"):
        fraction, minimum = 0.165, 4700
    device = guard(request, fraction=fraction, min_mib=minimum)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    key = (ds, expected["fold"], seed, expected["weights"], sampler)
    print("Train", *key, flush=True)
    start = time.monotonic()
    binder = (SampleIdBinder(BATCH, seed, catalog) if sampler == "random" else
              LeastUsedIdBinder(BATCH, seed, catalog, strict=sampler == "strict"))
    with TemporaryDirectory(dir=target) as temp:
        work = Path(temp)
        source = prepared(work / "source", base, ds, encoders)
        result = train_formal(ds, "isodata", seed, source, work / "results", request,
                              rounds=ROUNDS, selection_plan=selected, sample_binder=binder,
                              reference_ids=reference_ids)
        curve = validate_formal_csv(result)
        shutil.copyfile(result, target / "curve.csv")
    require(binder.matched_rows == ROUNDS*BATCH, target)
    meta = dict(**expected, total_rows=ROUNDS*BATCH, matched_rows=binder.matched_rows,
                seen_ids=len(binder.seen_ids), batch_sha256=binder.batch_digest.hexdigest(),
                device=str(device), torch=str(torch.__version__), wall_s=time.monotonic()-start,
                host_inputs=bool(DATASETS[ds].get("host_inputs")),
                curve_sha256=digest(target / "curve.csv"))
    if device.type == "cuda":
        meta.update(gpu=torch.cuda.get_device_name(), peak_bytes=torch.cuda.max_memory_reserved())
        torch.cuda.empty_cache()
    gc.collect()
    write_json(target / "run.json", meta)
    print("Done", *key, meta["seen_ids"], curve[-1]["accuracy"], round(meta["wall_s"], 2), flush=True)
    return meta, curve


def main(args):
    os.umask(0o077)
    for ds in args.dataset:
        for fold in range(PANELS[ds]):
            if args.fold and fold not in args.fold:
                continue
            base, groups, catalog, old, manifest = panel(ds, fold)
            for seed in args.seed:
                folder, selected, ref, curve = control(ds, fold, seed, base, groups, catalog)
                new = base / "preparation" / ds / "encoders"
                for weights, sampler in product(args.weights, args.sampler):
                    if (weights, sampler) == ("new", "random"):
                        continue
                    target = ROOT / ds / f"fold_{fold}" / f"seed_{seed}" / weights / sampler
                    spec = context(ds, fold, seed, weights, sampler, folder, manifest)
                    meta, scores = train_one(base, selected, catalog, new if weights == "new" else old,
                                             target, spec, args.device)
                    if weights == "new":
                        require(scores[:3] == curve[:3], "sampling changed before any ID was revisited")
                    if sampler == "random":
                        require(meta["batch_sha256"] == ref["batch_sha256"], "changed samples in encoder control")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", nargs="+", choices=PANELS, default=list(PANELS))
    parser.add_argument("--fold", nargs="+", type=int)
    parser.add_argument("--seed", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--weights", nargs="+", choices=WEIGHTS, default=WEIGHTS)
    parser.add_argument("--sampler", nargs="+", choices=SAMPLING, default=SAMPLING)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--host-inputs", action="store_true",
                        help="Stage PAMAP2 inputs in host memory and transfer only selected batches.")
    args = parser.parse_args()
    if args.host_inputs:
        if args.dataset != ["pamap2"]:
            parser.error("--host-inputs requires --dataset pamap2")
        DATASETS["pamap2"] = dict(DATASETS["pamap2"], host_inputs=True)
    main(args)
