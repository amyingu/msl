"""Run the paper's full pretraining and unsupervised threshold search per fold."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import torch

from experiment.complementarity.data import digest
from experiment.har.protocol import ROOT, panels, settings
from experiment.train import write_schedule_budget
from msl.device import resolve_device
from msl.discovery.artifacts import build_fingerprints, discover as cluster, search_thresholds
from msl.run import write_json


def guard(request, *, fraction=0.16, min_mib=5120):
    device = resolve_device(request)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(fraction)
        while torch.cuda.mem_get_info()[0] < min_mib * 1024**2:
            print(f"Waiting for {min_mib} MiB free on CUDA", flush=True)
            time.sleep(20)
        print(torch.cuda.get_device_name(), "free MiB", torch.cuda.mem_get_info()[0] // 2**20, flush=True)
    return device


def require_panel(dest, name, fold):
    config = json.loads((dest / "protocol.json").read_text())
    actual = json.loads(json.dumps(settings(name, fold)))
    if any(config[k] != v for k, v in actual.items()):
        raise ValueError(f"unexpected settings in {dest}")
    for file, sha in config["artifacts"].items():
        if digest(dest / "preparation" / name / file) != sha:
            raise ValueError(f"mismatched data at {dest}/{file}")
    return config


def discover(root, name, fold, request):
    dest = root / name / f"fold_{fold}"
    source = dest / "preparation"
    base = source / name
    config = require_panel(dest, name, fold)
    stamp = dest / "discovery.json"
    if stamp.exists():
        verify_discovery(dest, name)
        return
    device = guard(request, fraction=0.06, min_mib=2048 if config.get("host_inputs") else 5120)
    if resolve_device("auto") != device:
        raise ValueError("Set CUDA_VISIBLE_DEVICES='' to use CPU for discovery on CUDA hosts.")
    print("Discovery", name, fold, flush=True)
    started = time.monotonic()
    if not (base / "fingerprint.csv").is_file():
        build_fingerprints(name, source)
    cluster(name, source, search_thresholds(name, source), double_gmm=True)
    write_schedule_budget(source, dest / "training/M1", (name,), tuple(config["methods"]), 1)
    with (base / "discovery/metrics.csv").open() as handle:
        metrics = next(r for r in csv.DictReader(handle) if r["method"] == "isodata")
    files = [*sorted((base / "encoders").glob("*.pt")), *sorted((base / "discovery").glob("*")),
             base / "fingerprint.csv", dest / "protocol.json", dest / "training/M1/schedule_budget.csv"]
    if len(files) != 10*len(config["modalities"]) + 6:
        raise ValueError("incomplete discovery artifacts")
    write_json(stamp, dict(dataset=name, fold=fold, isodata=metrics, torch=str(torch.__version__), gmm_dtype="float64",
                           device=str(device), seconds=time.monotonic()-started,
                           artifacts={str(p.relative_to(dest)): digest(p) for p in files}))
    print(name, fold, metrics, round(time.monotonic()-started, 2), flush=True)


def verify_discovery(dest, name):
    data = json.loads((dest / "discovery.json").read_text())
    if data["dataset"] != name or not data["artifacts"]:
        raise ValueError("invalid discovery manifest")
    for file, sha in data["artifacts"].items():
        if digest(dest / file) != sha:
            raise ValueError(f"discovery changed: {dest}/{file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--dataset", choices=("dsads", "kuhar"))
    args = parser.parse_args()
    for name, fold in panels():
        if args.dataset is None or args.dataset == name:
            discover(args.root, name, fold, args.device)
