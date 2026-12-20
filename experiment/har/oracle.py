"""Isolate grouping errors with an explicitly labelled true-modality control.

Train only mismatched partitions. The primary MSL inputs/assignments are read-only.
For equal group counts the model size and participants per round remain unchanged.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import tempfile
import time

from experiment.har.metrics import read, require, write
from msl.evaluation.csv import validate_formal_csv


def train(root, name, fold, request):
    import torch

    from experiment.complementarity.data import digest
    from experiment.har.discover import guard, require_panel, verify_discovery
    from msl.run import write_json
    from msl.split_learning.runner import train_formal

    dest = root / name / f"fold_{fold}"
    config = require_panel(dest, name, fold)
    verify_discovery(dest, name)
    discovery = json.loads((dest / "discovery.json").read_text())
    if discovery["isodata"]["exact_partition"] == "True":
        return
    panel = dest / "preparation" / name
    control = dest / "oracle"
    control.mkdir(exist_ok=True)
    groups = [dict(client_id=r["client_id"], method="isodata", pred_cluster=r["true_modality_id"])
              for r in read(panel / "formal_modality.csv")]
    assignments = control / "true_groups.csv"
    if not assignments.exists():
        write(assignments, groups)
    require(read(assignments) == groups, assignments)
    with tempfile.TemporaryDirectory(dir=control) as staging:
        # Reuse immutable source artifacts. Give only the control a new assignment file.
        local = Path(staging) / name
        (local / "discovery").mkdir(parents=True)
        for file in ("partition.json", "dataset.pt", "encoders", "formal_modality.csv"):
            (local / file).symlink_to((panel / file).resolve())
        (local / "discovery/assignments.csv").symlink_to(assignments.resolve())
        for seed in config["seeds"]:
            stamp = control / f"seed_{seed}.json"
            out = control / name / "isodata" / f"seed_{seed}.csv"
            provenance = dict(dataset=name, fold=fold, seed=seed, condition="known_modality_control",
                              assignments_sha256=digest(assignments), discovery_sha256=digest(dest/"discovery.json"))
            if stamp.exists():
                data = json.loads(stamp.read_text())
                require(all(data[k] == v for k,v in provenance.items()) and digest(out) == data["csv_sha256"], stamp)
                continue
            require(not out.exists(), out)
            device = (guard(request, fraction=0.06, min_mib=2048)
                      if config.get("host_inputs") else guard(request))
            start = time.monotonic()
            path = train_formal(name, "isodata", seed, Path(staging), control, request)
            require(path == out, path)
            rows = validate_formal_csv(path)
            write_json(stamp, dict(**provenance, csv_sha256=digest(out), device=str(device),
                                    seconds=time.monotonic()-start))
            print("Known groups", name, fold, seed, rows[-1]["accuracy"], flush=True)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    from experiment.har.protocol import ROOT, panels

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--device", choices=("cuda","cpu"), default="cuda")
    args = parser.parse_args()
    for name, fold in panels():
        train(args.root, name, fold, args.device)
