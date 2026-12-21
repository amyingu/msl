"""Audit whether changing ID ownership changed pretraining inputs and batch counts.

Report training-set aggregates only. The probe uses no test rows or raw identities.
"""
from __future__ import annotations

from collections import Counter
from math import ceil
from statistics import mean

import torch

from experiment.alignment.prepare import ROOT as ALIGNED, distribute
from experiment.har.protocol import activate
from experiment.order.plan import paths
from experiment.order.train import PANELS, read, require
from experiment.submission.common import digest, write_csv
from msl.datasets.pipeline import split_clients
from msl.discovery.encoder_pretraining import BASE_SEED, PRETRAIN_CONFIGS
from msl.split_learning.common import _load_assignments
from msl.split_learning.scheduling import canonicalize_groups

ROOT = ALIGNED.parent / "sampling-v1/shards"


def tv_pct(observed, population):
    """Total variation distance from the fold's entire training population."""
    n, total = observed.total(), population.total()
    return 50 * sum(abs(observed[k]/n - v/total) for k, v in population.items())


def profile(ds, fold):
    if ds != "pamap2":
        activate(ds, fold)
    cfg = PRETRAIN_CONFIGS[ds]
    base = ALIGNED / ds / f"fold_{fold}"
    old, new = paths(ds, fold)[1] / ds, base / "preparation" / ds
    previous = read(ALIGNED.parent / "order-cycle-v1" / ds / f"fold_{fold}/weights.json")
    meta = read(base / "discovery.json")
    require(old.joinpath("dataset.pt").samefile(new / "dataset.pt")
            and previous["dataset.pt"] == meta["artifacts"]["dataset.pt"]
            and previous["partition.json"] == meta["original_partition_sha256"], ds)
    train = torch.load(old / "dataset.pt", map_location="cpu", weights_only=False, mmap=True)["train"]
    labels = train["labels"].tolist()
    subjects = train["subject_ids"].tolist()
    joint = list(zip(labels, subjects, strict=True))
    values = dict(label=labels, subject=subjects, joint=joint)
    totals = {name: Counter(xs) for name, xs in values.items()}
    original = read(old / "partition.json")
    n = original["clients_per_modality"]
    # Verify the exact ordering, since equal pretraining seeds shuffle row positions.
    expected = [indices.tolist() for m in range(len(original["modalities"]))
                for indices in split_clients(train["labels"], n, original["partition_seed"] + m)]
    require(expected == [c["sample_indices"] for c in original["clients"]], old)
    require(distribute(labels, original) == read(new / "partition.json"), new)
    cluster_shapes = {}
    for kind, panel, hashes in (("original", old, previous), ("aligned", new, meta["artifacts"])):
        for path in ("partition.json", "discovery/assignments.csv"):
            require(digest(panel / path) == hashes[path], panel / path)
        groups = canonicalize_groups(_load_assignments(panel / "discovery/assignments.csv", "isodata"))
        rows = read(panel / "partition.json")["clients"]
        for i, client in enumerate(rows):
            cid, idx = client["client_id"], client["sample_indices"]
            group = i // n
            require(cid == original["clients"][i]["client_id"] and groups[cid] == group, panel)
            reference = min(c for c in groups if groups[c] == group)
            key = f"encoders/{cid}.pt"
            require(digest(panel / key) == hashes[key], panel / key)
            ckpt = torch.load(panel / key, weights_only=True, map_location="cpu")
            state = ckpt["state_dict"]
            shapes = {k: (v.shape, v.dtype) for k, v in state.items()}
            require(ckpt["client_id"] == cid and cluster_shapes.setdefault(group, shapes) == shapes, key)
            steps = cfg.epochs * ceil(len(idx) / cfg.batch_size)
            tracked = {int(v) for k, v in state.items() if k.endswith("num_batches_tracked")}
            require(not tracked or tracked == {steps}, key)
            result = dict(dataset=ds, fold=fold, partition=kind, modality=original["modalities"][group]["modality_name"],
                          client_index=i, reference=int(cid == reference), pretrain_seed=BASE_SEED+i,
                          samples=len(idx), retained_old_pct=100*len(set(idx).intersection(expected[i]))/len(idx),
                          batch_size=cfg.batch_size, last_batch=len(idx) % cfg.batch_size or cfg.batch_size,
                          steps=steps, batchnorm_count=steps if tracked else "")
            for name, xs in values.items():
                local = Counter(xs[j] for j in idx)
                result[name + "_count"] = len(local)
                result[name + "_tv_pct"] = tv_pct(local, totals[name])
            yield result


def main():
    torch.set_num_threads(1)
    rows = [r for ds, count in PANELS.items() for f in range(count) for r in profile(ds, f)]
    write_csv(ROOT / "clients.csv", rows)
    summary = []
    for ds in PANELS:
        for kind in ("original", "aligned"):
            for reference in (1, 0):
                subset = [r for r in rows if (r["dataset"], r["partition"], r["reference"]) == (ds, kind, reference)]
                stats = {k: mean(r[k] for r in subset) for k in ("samples", "retained_old_pct", "last_batch", "steps",
                         "label_count", "subject_count", "label_tv_pct", "subject_tv_pct", "joint_tv_pct")}
                summary.append(dict(dataset=ds, partition=kind, reference=reference, clients=len(subset), **stats))
    write_csv(ROOT / "summary.csv", summary)
    print("Verified", len(rows), "shards")


if __name__ == "__main__":
    main()
