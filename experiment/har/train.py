"""Run five independent classification trajectories per fold and seed.

CSFL-G and local execution use the MSL trajectory with separate system replays.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time

import torch

from experiment.complementarity.data import digest
from experiment.har.discover import guard, require_panel, verify_discovery
from experiment.har.protocol import METHODS, ROOT, panels
from msl.baselines.federated import train_federated
from msl.evaluation.csv import validate_formal_csv
from msl.protocol import FEDERATED_METHODS, SEEDS
from msl.run import write_json
from msl.split_learning.runner import train_formal

AUDITED = (*FEDERATED_METHODS, "mu_splitfed")


def train_panel(root, name, fold, request, seeds, methods, wait):
    dest = root / name / f"fold_{fold}"
    deadline = time.monotonic() + wait
    while not (dest / "discovery.json").is_file() and time.monotonic() < deadline:
        time.sleep(2)
    config = require_panel(dest, name, fold)
    verify_discovery(dest, name)
    provenance = digest(dest / "discovery.json")
    result = dest / "training/M1"
    for seed in seeds:
        for method in methods:
            csv = result / name / method / f"seed_{seed}.csv"
            stamp = dest / "runs" / method / f"seed_{seed}.json"
            files = [csv, csv.with_suffix(".json")] if method in AUDITED else [csv]
            context = dict(dataset=name, fold=fold, seed=seed, method=method, discovery_sha256=provenance)
            if stamp.is_file():
                info = json.loads(stamp.read_text())
                if (any(info[k] != v for k,v in context.items()) or
                        info["artifacts"] != {str(p.relative_to(dest)): digest(p) for p in files}):
                    raise ValueError(f"inconsistent result {stamp}")
                validate_formal_csv(csv)
                continue
            if csv.exists():
                raise FileExistsError(f"unverified result {csv}")
            device = (guard(request, fraction=0.06, min_mib=2048)
                      if config.get("host_inputs") else guard(request))
            print("Training", name, fold, seed, method, flush=True)
            start = time.monotonic()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            train = train_federated if method in FEDERATED_METHODS else train_formal
            path = train(name, method, seed, dest / "preparation", result, request)
            if path != csv:
                raise ValueError(f"result at unexpected path: {path}")
            rows = validate_formal_csv(csv)
            meta = dict(**context, seconds=time.monotonic()-start, torch=str(torch.__version__),
                        device=str(device), artifacts={str(p.relative_to(dest)): digest(p) for p in files})
            if device.type == "cuda":
                meta.update(gpu=torch.cuda.get_device_name(), peak_bytes=torch.cuda.max_memory_reserved())
            write_json(stamp, meta)
            print("Finished", name, fold, seed, method, rows[-1]["accuracy"], round(meta["seconds"], 2), flush=True)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--device", choices=("cuda","cpu"), default="cuda")
    parser.add_argument("--dataset", choices=("dsads","kuhar"))
    parser.add_argument("--seed", type=int, choices=SEEDS, action="append")
    parser.add_argument("--method", choices=METHODS, action="append")
    parser.add_argument("--wait", type=int, default=0, help="seconds to wait for discovery in each fold")
    args = parser.parse_args()
    for name, fold in panels():
        if args.dataset is None or args.dataset == name:
            train_panel(args.root, name, fold, args.device, args.seed or SEEDS, args.method or METHODS, args.wait)
