"""Build private, single-modality shards and repeat fingerprinting on the new data."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import random
import secrets
import shutil
import time

import torch

from experiment.har.discover import guard
from experiment.har.protocol import activate
from experiment.order.train import PANELS, inputs, read, require
from experiment.submission.common import digest, read_csv
from msl.device import resolve_device
from msl.discovery.artifacts import build_fingerprints, discover, search_thresholds
from msl.run import write_json
from msl.split_learning.common import _load_assignments
from msl.split_learning.scheduling import canonicalize_groups

ROOT = Path("outputs/alignment-v1")


def ownership(k, n, rng):
    """Pair clients within each modality, with two partner choices per client."""
    require(k in (2, 3) and n >= 2 and n % 2 == 0, "expected even block sizes")
    queues = [rng.sample(range(m*n, (m+1)*n), n) for m in range(k)]
    for start in range(0, n, 2):
        # Vary which modality switches partners across blocks in the 3-way case.
        switch = (start // 2) % k
        for flip in range(2):
            for side in range(2):
                yield tuple(q[start + (side ^ (flip if i == switch else 0))]
                            for i, q in enumerate(queues))


def distribute(labels, partition):
    """Spread class strata across disjoint ownership tuples, then shuffle locally."""
    rng = random.Random(partition["partition_seed"])
    n, k = partition["clients_per_modality"], len(partition["modalities"])
    edges = list(ownership(k, n, rng))
    rng.shuffle(edges)
    buckets = [[] for _ in range(n*k)]
    require(len(partition["clients"]) == n*k, "client count")
    offset = 0
    for label in sorted(set(labels)):
        rows = [i for i, value in enumerate(labels) if value == label]
        rng.shuffle(rows)
        for row in rows:
            for owner in edges[offset]:
                buckets[owner].append(row)
            offset = (offset + 1) % len(edges)
    clients = []
    for orig, indices in zip(partition["clients"], buckets, strict=True):
        rng.shuffle(indices)
        clients.append(dict(client_id=orig["client_id"], sample_indices=indices))
    return dict(partition, clients=clients, ownership="paired-blocks-v1")


def private_ids(partition, tokens):
    """Only the data provider has this global index. Give each client its own rows."""
    require(len(set(tokens)) == len(tokens) and all(len(v) == 32 for v in tokens), "ID collision or length")
    n = partition["clients_per_modality"]
    clients = partition["clients"]
    catalog = {}
    for i in range(len(partition["modalities"])):
        rows = clients[n*i:n*(i+1)]
        require(sorted(x for r in rows for x in r["sample_indices"]) == list(range(len(tokens))),
                "missing or duplicated training row in modality")
        for row in rows:
            catalog[row["client_id"]] = [tokens[j] for j in row["sample_indices"]]
    require(len(catalog) == len(clients), "duplicate client")
    return catalog


def load_panel(dest, ds, fold):
    if ds != "pamap2":
        activate(ds, fold)
    panel = dest / "preparation" / ds
    meta = read(dest / "discovery.json")
    require((meta["dataset"], meta["fold"]) == (ds, fold), dest)
    for name, value in meta["artifacts"].items():
        require(digest(panel / name) == value, panel / name)
    groups = canonicalize_groups(_load_assignments(panel / "discovery/assignments.csv", "isodata"))
    catalog = private_ids(read(panel / "partition.json"), read(panel / "tokens.json")["train"])
    return groups, catalog


def prepare(root, ds, fold, request):
    dest = root / ds / f"fold_{fold}"
    if (dest / "discovery.json").is_file():
        load_panel(dest, ds, fold)
        return
    print("Prepare", ds, fold, flush=True)
    start = time.monotonic()
    source, _, hashes, _ = inputs(ds, fold)
    out = dest / "preparation"
    panel = out / ds
    panel.mkdir(parents=True, exist_ok=True)
    payload = torch.load(source / ds / "dataset.pt", map_location="cpu", weights_only=False, mmap=True)
    labels = payload["train"]["labels"].tolist()
    counts = {s: len(payload[s]["labels"]) for s in ("train", "test")}
    require(all(len(m) == counts[s] for s in counts for m in payload[s]["modalities"]), "row count")
    del payload
    # One opaque 128-bit value per window/utterance. Test keys never enter scheduling.
    tokens = {s: [secrets.token_hex(16) for _ in range(n)] for s, n in counts.items()}
    require(len(set(tokens["train"] + tokens["test"])) == sum(counts.values()), "ID collision")
    part = distribute(labels, read(source / ds / "partition.json"))
    private_ids(part, tokens["train"])
    data = panel / "dataset.pt"
    if not data.exists():
        data.symlink_to((source / ds / "dataset.pt").resolve())
    require(digest(data) == hashes["dataset.pt"], data)
    write_json(panel / "tokens.json", tokens)
    write_json(panel / "partition.json", part)
    shutil.copyfile(source / ds / "formal_modality.csv", panel / "formal_modality.csv")
    device = guard(request, fraction=.10, min_mib=3072)
    require(resolve_device("auto") == device, "Use CUDA_VISIBLE_DEVICES='' for CPU discovery.")
    build_fingerprints(ds, out)
    discover(ds, out, search_thresholds(ds, out), double_gmm=True)
    metrics = next(r for r in read_csv(panel / "discovery/metrics.csv") if r["method"] == "isodata")
    files = [data, panel / "formal_modality.csv", panel / "partition.json", panel / "tokens.json",
             panel / "fingerprint.csv", *sorted((panel / "encoders").glob("*.pt")),
             *sorted((panel / "discovery").glob("*"))]
    write_json(dest / "discovery.json", dict(dataset=ds, fold=fold, counts=counts,
               original_partition_sha256=hashes["partition.json"], isodata=metrics,
               seconds=time.monotonic()-start, device=str(device), torch=str(torch.__version__),
               artifacts={str(p.relative_to(panel)): digest(p) for p in files}))
    print(ds, fold, metrics, round(time.monotonic()-start, 2), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--dataset", choices=PANELS, nargs="+", default=list(PANELS))
    parser.add_argument("--fold", type=int, nargs="+")
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = parser.parse_args()
    for fold in range(max(PANELS.values())):
        for ds in args.dataset:
            if fold < PANELS[ds] and (args.fold is None or fold in args.fold):
                prepare(args.root, ds, fold, args.device)
