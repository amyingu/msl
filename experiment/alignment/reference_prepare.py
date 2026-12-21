"""Build training-only reference scores and supervised cluster FedAvg checkpoints."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import os
from pathlib import Path
import time

import torch

from experiment.alignment import reference_fedavg as fed, reference_validation as val
from experiment.alignment.prepare import ROOT as ALIGNED, load_panel
from experiment.alignment.reference_train import ROOT, clusters
from experiment.har.discover import guard
from experiment.order.train import PANELS, read, require
from experiment.submission.common import digest
from msl.datasets.pipeline import reconstruct_clients
from msl.discovery import encoder_pretraining as pre
from msl.run import write_json

POLICIES = ("validation", "fedavg")


def context(base, ds, fold, policy):
    return dict(dataset=ds, fold=fold, policy=policy, discovery_sha256=digest(base / "discovery.json"),
                config=asdict(pre.PRETRAIN_CONFIGS[ds]), pretrain_sha256=digest(Path(pre.__file__)),
                method_sha256=digest(Path((val if policy == "validation" else fed).__file__)))


def verify(base, ds, fold, groups, policy):
    require(policy in POLICIES, policy)
    dest = ROOT / ds / f"fold_{fold}" / policy
    stamp = dest / "preparation.json"
    manifest = read(stamp)
    require(all(manifest[k] == v for k, v in context(base, ds, fold, policy).items()), stamp)
    original = base / "preparation" / ds / "encoders"
    scores = {}
    if policy == "validation":
        require(set(manifest["scores"]) == set(groups), stamp)
        for c, row in manifest["scores"].items():
            require(0 < row["held_subjects"] <= manifest["held_subjects"] and row["train_subjects"] and
                    row["accuracy"] == row["correct"] / row["validation_rows"] and 0 <= row["accuracy"] <= 1,
                    c)
            scores[c] = row["accuracy"]
        encoders = original
    else:
        encoders = dest / "encoders"
        require(set(manifest["groups"]) == {str(g) for g in groups.values()}, stamp)
        for g, ids in clusters(groups).items():
            audit = manifest["groups"][str(g)]
            require(ids == [row["client_id"] for row in audit["clients"]] and audit["rounds"] == 5, stamp)
            for c in ids:
                path = encoders / f"{c}.pt"
                if c == ids[0]:
                    require(not path.is_symlink() and digest(path) == audit["encoder_sha256"], path)
                else:
                    require(path.samefile(original / path.name), path)
    return encoders, scores, digest(stamp)


def prepare(ds, fold, policy, request):
    rel = Path(ds) / f"fold_{fold}"
    base = ALIGNED / rel
    groups, _ = load_panel(base, ds, fold)
    panel = base / "preparation" / ds
    dest = ROOT / rel / policy
    stamp = dest / "preparation.json"
    if stamp.exists():
        verify(base, ds, fold, groups, policy)
        return
    spec = context(base, ds, fold, policy)
    device = guard(request, fraction=.16, min_mib=4700)
    start = time.monotonic()
    data = torch.load(panel / "dataset.pt", map_location="cpu", mmap=True, weights_only=False)
    partition = read(panel / "partition.json")
    subjects = data["train"]["subject_ids"]
    require(set(subjects.tolist()).isdisjoint(data["test"]["subject_ids"].tolist()), "subject leakage")
    clients = reconstruct_clients(partition, data)
    indexed = {c["client_id"]: (i, c) for i, c in enumerate(clients)}
    require(set(indexed) == set(groups), panel)
    meta = dict(**spec, device=str(device), torch=str(torch.__version__))
    print("Prepare", ds, fold, policy, device, flush=True)
    if policy == "validation":
        held = val.validation_subjects(subjects)
        scores = {}
        for i, client in enumerate(clients):
            row = partition["clients"][i]
            cid = client["client_id"]
            require(row["client_id"] == cid, cid)
            local = subjects[row["sample_indices"]]
            scores[cid] = val.score_client(ds, i, client, local, device, held_out=held)
            print(cid, round(scores[cid]["accuracy"], 4), flush=True)
        meta.update(scores=scores, held_subjects=len(held))
    else:
        encoders = dest / "encoders"
        encoders.mkdir(parents=True, exist_ok=True)
        reports = {}
        for g, ids in clusters(groups).items():
            encoder, audit = fed.train_group(ds, [indexed[c] for c in ids], device)
            path = encoders / f"{ids[0]}.pt"
            require(not path.is_symlink(), path)
            torch.save(pre.checkpoint_payload(ds, indexed[ids[0]][1], encoder), path)
            for c in ids[1:]:
                link = encoders / f"{c}.pt"
                if not link.exists():
                    link.symlink_to((panel / "encoders" / link.name).resolve(strict=True))
            reports[str(g)] = dict(**audit, encoder_sha256=digest(path))
            print("Group", g, audit["steps"], round(audit["loss"], 4), flush=True)
        meta.update(groups=reports)
    meta.update(wall_s=time.monotonic()-start)
    write_json(stamp, meta)
    verify(base, ds, fold, groups, policy)
    print("Done", ds, fold, policy, round(meta["wall_s"], 2), flush=True)
    if device.type == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", nargs="+", choices=PANELS, default=list(PANELS))
    parser.add_argument("--fold", nargs="+", type=int)
    parser.add_argument("--policy", nargs="+", choices=POLICIES, default=POLICIES)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    for ds in args.dataset:
        for f in range(PANELS[ds]):
            if args.fold is None or f in args.fold:
                for policy in args.policy:
                    prepare(ds, f, policy, args.device)
                    gc.collect()
