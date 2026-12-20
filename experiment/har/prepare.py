"""Build fold-specific time series and audit the ten-client partitions."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import torch

from experiment.har.protocol import ROOT, panels, settings
from msl.datasets.har_extension import load
from msl.datasets.pipeline import write_partition
from msl.run import write_json, git_commit
from experiment.complementarity.data import digest


def build(root, raw, name, fold, *, loader=load, provenance=None):
    config = settings(name, fold)
    if provenance is not None:
        config["feature_manifest_sha256"] = provenance
    dest = root / name / f"fold_{fold}"
    prepared = dest / "preparation" / name
    manifest = dest / "protocol.json"
    if manifest.is_file():
        old = json.loads(manifest.read_text())
        if not all(old[k] == v for k, v in json.loads(json.dumps(config)).items()):
            raise ValueError(f"protocol changed: {dest}")
        for file, sha in old["artifacts"].items():
            if digest(prepared / file) != sha:
                raise ValueError(f"prepared file changed: {file}")
        return
    payload = loader(name, fold, raw)
    for side in ("train", "test"):
        data = payload[side]
        labels = data["labels"]
        counts = torch.bincount(labels, minlength=config["num_classes"])
        if sorted(data["subject_ids"].unique().tolist()) != config[side+"_ids"]:
            raise ValueError("invalid subject IDs")
        if counts.min() < (10 if side == "train" else 1) or len(counts) != config["num_classes"]:
            raise ValueError("insufficient class coverage")
        config[side] = len(labels)
        config[side+"_counts"] = counts.tolist()
    prepared.mkdir(parents=True, exist_ok=False)
    torch.save(payload, prepared / "dataset.pt")
    write_partition(prepared, name, payload)
    (prepared / "true-modality.csv").rename(prepared / "formal_modality.csv")
    clients = json.loads((prepared / "partition.json").read_text())["clients"]
    for start in range(0, len(clients), 10):
        indices = [idx for c in clients[start:start+10] for idx in c["sample_indices"]]
        if sorted(indices) != list(range(config["train"])):
            raise ValueError("client coverage mismatch")
    write_json(manifest, dict(**config, shapes=payload["modality_input_shapes"],
                               source_sha256=payload["source_sha256"], base_commit=git_commit(),
                               artifacts={p.name: digest(p) for p in sorted(prepared.iterdir())}))
    print(name, fold, config["train"], config["test"], "prepared", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--raw", type=Path, default=Path("outputs/cn-pilot/raw"))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(build, args.root, args.raw, n, i) for n, i in panels()]
        for job in jobs:
            job.result()
