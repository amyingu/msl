"""Use the historical schedulers and label binder with the new shards and weights."""
from __future__ import annotations

import argparse
import gc
import os
import shutil
from tempfile import TemporaryDirectory
from pathlib import Path
import time

import torch

from experiment.alignment.audit_original import ARCHIVE, inspect, replay
from experiment.alignment.prepare import ROOT, load_panel
from experiment.alignment.train import POLICIES
from experiment.har.discover import guard
from experiment.order.plan import BATCH, ROUNDS
from experiment.order.train import PANELS, LIMITS, read, require, selection
from experiment.submission.common import digest
from msl.evaluation.csv import validate_formal_csv
from msl.protocol import SEEDS
from msl.run import write_json
from msl.split_learning.runner import train_formal


def run(ds, fold, seeds, request):
    base = ROOT / ds / f"fold_{fold}"
    source = base / "preparation"
    groups, _ = load_panel(base, ds, fold)
    clients, labels, _, _ = inspect(source / ds, groups)
    for seed in seeds:
        for policy in POLICIES:
            sub = Path(f"seed_{seed}") / policy
            old = ARCHIVE / ds / f"fold_{fold}" / sub
            selected, signature = selection(old, ds, fold, seed, policy, groups)
            target = base / sub / "label_only"
            target.mkdir(parents=True, exist_ok=True)
            curve, stamp = target / "curve.csv", target / "run.json"
            context = dict(dataset=ds, fold=fold, seed=seed, policy=policy, mode="label_only",
                           plan_sha256=digest(old / "plan.json"), selection_sha256=signature,
                           discovery_sha256=digest(base / "discovery.json"), total_rows=ROUNDS*BATCH)
            if not stamp.exists():
                print("Train", ds, fold, seed, policy, "label_only", flush=True)
                fraction, minimum = LIMITS[ds]
                device = guard(request, fraction=fraction, min_mib=minimum)
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                start = time.monotonic()
                with TemporaryDirectory(dir=target) as work:
                    result = train_formal(ds, "isodata", seed, source, Path(work), request,
                                          rounds=ROUNDS, selection_plan=selected)
                    scores = validate_formal_csv(result)
                    shutil.copyfile(result, curve)
                elapsed = time.monotonic() - start
                matched, seen_pct = replay(clients, labels, selected, seed)
                meta = dict(**context, wall_s=elapsed, matched_rows=matched, seen_pct=seen_pct,
                            curve_sha256=digest(curve), device=str(device), torch=str(torch.__version__))
                if device.type == "cuda":
                    meta.update(peak_bytes=torch.cuda.max_memory_reserved(), gpu=torch.cuda.get_device_name())
                    torch.cuda.empty_cache()
                gc.collect()
                write_json(stamp, meta)
                print("Done", ds, fold, seed, policy, scores[-1]["accuracy"], round(elapsed, 2), flush=True)
            meta = read(stamp)
            require(all(meta[k] == v for k, v in context.items()) and digest(curve) == meta["curve_sha256"], target)
            validate_formal_csv(curve)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=PANELS, nargs="+", default=list(PANELS))
    parser.add_argument("--seed", type=int, choices=SEEDS, nargs="+", default=SEEDS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    for fold in range(max(PANELS.values())):
        for ds in args.dataset:
            if fold < PANELS[ds]:
                run(ds, fold, args.seed, args.device)
