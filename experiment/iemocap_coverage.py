"""Replay IEMOCAP minibatches on CPU using row indices in place of features.

Coverage counts distinct (client, training row) pairs across the three modalities.
Duplicate batches count individual client minibatches with any repeated row.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from experiment.iemocap_encoder import BASE, CYCLE, ROOT, protocol
from experiment.iemocap_fusion import INNER_SEEDS
from experiment.iemocap_loso import SESSIONS, SPLITS, validate_split
from experiment.iemocap_loso_checks import check_budget
from experiment.iemocap_reliability import REPLAY
from experiment.submission.common import write_csv
from msl.protocol import SEEDS
from msl.split_learning.binding import CommonLabelBinder, CyclingLabelBinder
from msl.split_learning.common import ClientState, _load_assignments
from msl.split_learning.scheduling import canonicalize_groups


def index_clients(folder):
    source = folder / "preparation/iemocap"
    partition = json.loads((source / "partition.json").read_text())
    train = torch.load(source / "dataset.pt", weights_only=True, map_location="cpu", mmap=True)["train"]
    groups = canonicalize_groups(_load_assignments(source / "discovery/assignments.csv", "robust"))
    labels = train["labels"]
    clients = {}
    for row in partition["clients"]:
        indices = torch.tensor(row["sample_indices"], dtype=torch.long)
        cid = row["client_id"]
        clients[cid] = ClientState(client_id=cid, samples=indices, labels=labels[indices],
                                   encoder=torch.nn.Identity())
    if (len(clients) != 30 or clients.keys() != groups.keys() or set(groups.values()) != {0, 1, 2}
            or sorted(train["session_ids"].unique().tolist()) != partition["train_ids"]):
        raise ValueError(f"invalid training split at {source}")
    for group in set(groups.values()):
        rows = torch.cat([clients[c].samples for c in groups if groups[c] == group])
        if not torch.equal(rows.sort().values, torch.arange(len(labels))):
            raise ValueError("each group must partition all training utterances once")
    return clients, groups, labels


def replay(clients, labels, audit, binder):
    seen = {cid: set() for cid in clients}
    available = sum(len(c.labels) for c in clients.values())
    batches = duplicates = draws = 0
    for event in audit["rounds"]:
        ids = event["selected"]
        batch = binder.bind([clients[cid] for cid in ids])
        if (batch.skipped_no_common_labels or batch.client_ids != ids
                or batch.per_label_counts != {label: 8 for label in range(4)}):
            raise ValueError("expected three balanced batches in each round")
        for cid, indices in zip(ids, batch.samples, strict=True):
            if not torch.equal(labels[indices], batch.labels):
                raise ValueError("weak binding does not match the original labels")
            unique = set(indices.tolist())
            seen[cid].update(unique)
            draws += len(indices)
            batches += 1
            duplicates += int(len(unique) != len(indices))
        if event["round"] in (50, 100, 200):
            distinct = sum(len(s) for s in seen.values())
            yield dict(round=event["round"], available=available, draws=draws, unique_draws=distinct,
                       coverage=distinct / available, client_batches=batches, duplicate_batches=duplicates)


def run(base, root):
    path = root / "tables/coverage.csv"
    if path.resolve().is_relative_to(base.resolve()):
        raise ValueError("write the coverage audit outside the original experiment")
    protocol(base, root)
    rows = []
    for split in SPLITS:
        for fold in SESSIONS:
            validate_split(base, fold, split)
            folder = base / f"fold_{fold}" / split
            clients, groups, labels = index_clients(folder)
            for seed in INNER_SEEDS if split == "inner" else SEEDS:
                source = folder / f"training/M1/iemocap/{REPLAY}/seed_{seed}.json"
                audit = json.loads(source.read_text())
                check_budget(audit, REPLAY, seed, groups)
                for method, cls in ((REPLAY, CommonLabelBinder), (CYCLE, CyclingLabelBinder)):
                    binder = cls(audit["batch_size"], seed)
                    rows.extend(dict(fold=fold, split=split, seed=seed, method=method, **row)
                                for row in replay(clients, labels, audit, binder))
    write_csv(path, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    run(args.base, args.root)
