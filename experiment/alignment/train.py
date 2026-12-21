"""Train aligned and within-label controls on the same constrained schedules."""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time

import torch

from experiment.alignment.plan import build_plan
from experiment.alignment.prepare import load_panel, ROOT
from experiment.har.discover import guard
from experiment.order.plan import BATCH, PERIOD, ROUNDS, selection_digest
from experiment.order.train import LIMITS, PANELS, read, require
from experiment.submission.common import digest, read_csv, write_csv
from msl.evaluation.csv import validate_formal_csv
from msl.protocol import SEEDS
from msl.run import write_json
from msl.split_learning.alignment import SampleIdBinder
from msl.split_learning.runner import train_formal

POLICIES = ("shuffle", "cycle")
MODES = ("aligned", "permuted")


def validate_schedule(rows, groups, catalog):
    selected = tuple(tuple(r["selected"].split()) for r in rows)
    require([int(r["round"]) for r in rows] == list(range(1, ROUNDS + 1)), "incomplete schedule")
    require(selected == selected[:PERIOD] * (ROUNDS // PERIOD), "non-periodic schedule")
    require(Counter(c for ids in selected[:PERIOD] for c in ids) == Counter(groups.keys()), "rotation")
    sets = {c: set(v) for c, v in catalog.items()}
    expected = sorted(set(groups.values()))
    for ids, row in zip(selected, rows, strict=True):
        require([groups[c] for c in ids] == expected, "group coverage")
        require(len(set.intersection(*(sets[c] for c in ids))) == int(row["common_ids"]) >= BATCH,
                "common ID count")
    return selected


def schedule(base, ds, fold, seed, policy, groups, catalog):
    dest = base / f"seed_{seed}" / policy
    path = dest / "rounds.csv"
    info = dict(dataset=ds, fold=fold, seed=seed, policy=policy, discovery_sha256=digest(base / "discovery.json"))
    if not (dest / "plan.json").exists():
        rows = build_plan(ds, fold, seed, policy, groups, catalog)
        validate_schedule(rows, groups, catalog)
        write_csv(path, rows)
        write_json(dest / "plan.json", dict(**info, rounds_sha256=digest(path), selection_sha256=selection_digest(rows)))
    rows = read_csv(path)
    require(read(dest / "plan.json") == dict(**info, rounds_sha256=digest(path), selection_sha256=selection_digest(rows)),
            dest)
    return dest, validate_schedule(rows, groups, catalog)


def run(base, ds, fold, seed, policy, groups, catalog, request):
    dest, selected = schedule(base, ds, fold, seed, policy, groups, catalog)
    paired = []
    for mode in MODES:
        target = dest / mode
        target.mkdir(parents=True, exist_ok=True)
        context = dict(dataset=ds, fold=fold, seed=seed, policy=policy, mode=mode,
                       plan_sha256=digest(dest / "plan.json"), total_rows=ROUNDS*BATCH)
        curve = target / "curve.csv"
        if not (target / "run.json").exists():
            start = time.monotonic()
            fraction, minimum = LIMITS[ds]
            device = guard(request, fraction=fraction, min_mib=minimum)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            print("Train", ds, fold, seed, policy, mode, flush=True)
            binder = SampleIdBinder(BATCH, seed, catalog, permute_within_label=mode == "permuted")
            with TemporaryDirectory(dir=target) as work:
                result = train_formal(ds, "isodata", seed, base / "preparation", Path(work), request,
                                      rounds=ROUNDS, selection_plan=selected, sample_binder=binder)
                scores = validate_formal_csv(result)
                shutil.copyfile(result, curve)
            meta = dict(**context, matched_rows=binder.matched_rows, seen_ids=len(binder.seen_ids),
                        batch_sha256=binder.batch_digest.hexdigest(), curve_sha256=digest(curve),
                        device=str(device), torch=str(torch.__version__), wall_s=time.monotonic()-start)
            if device.type == "cuda":
                meta.update(peak_bytes=torch.cuda.max_memory_reserved(), gpu=torch.cuda.get_device_name())
                torch.cuda.empty_cache()
            gc.collect()
            write_json(target / "run.json", meta)
            print("Done", ds, fold, seed, policy, mode, scores[-1]["accuracy"], round(meta["wall_s"], 2), flush=True)
        meta = read(target / "run.json")
        require(all(meta[k] == v for k, v in context.items()) and digest(curve) == meta["curve_sha256"], target)
        require(meta["matched_rows"] == (ROUNDS*BATCH if mode == "aligned" else 0), target)
        paired.append((meta["batch_sha256"], meta["seen_ids"], validate_formal_csv(curve)[0]))
    require(paired[0] == paired[1], "mismatched initial state or minibatches")


def main(args):
    os.umask(0o077)
    for fold in range(max(PANELS.values())):
        for ds in args.dataset:
            if fold >= PANELS[ds] or (args.fold and fold not in args.fold):
                continue
            base = args.root / ds / f"fold_{fold}"
            deadline = time.monotonic() + args.wait
            while not (base / "discovery.json").is_file() and time.monotonic() < deadline:
                time.sleep(2)
            groups, catalog = load_panel(base, ds, fold)
            for seed in args.seed:
                for policy in POLICIES:
                    run(base, ds, fold, seed, policy, groups, catalog, args.device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--dataset", choices=PANELS, nargs="+", default=["dsads", "pamap2", "cremad"])
    parser.add_argument("--fold", type=int, nargs="+")
    parser.add_argument("--seed", type=int, choices=SEEDS, nargs="+", default=SEEDS)
    parser.add_argument("--wait", type=float, default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    main(parser.parse_args())
