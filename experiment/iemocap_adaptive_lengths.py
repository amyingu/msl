"""Recover the valid lengths of the scheduled training batches without reading features.

Each aggregate is computed from the current batch only. Client and utterance
identifiers are used to check the replay locally and never enter the CSV.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

import torch

from experiment.iemocap_coverage import index_clients
from experiment.iemocap_d2d import BATCH
from experiment.iemocap_loso import SPLITS, validate_split
from experiment.iemocap_loso_checks import check_budget
from experiment.iemocap_system_train import (
    BASE, CYCLE, ENCODER, INNER_SEEDS, ROOT as SYSTEM, ROUNDS, SEEDS, SESSIONS,
)
from experiment.submission.common import digest, write_csv
from msl.datasets.pipeline import read_true_modality
from msl.split_learning.binding import CyclingLabelBinder

ROOT = Path("outputs/iemocap-adaptive-v1")
STEPS = {"audio": 1200, "video": 16, "text": 64}


def training_rows(folder, hashes):
    source = folder / "preparation/iemocap"
    for name in ("partition.json", "formal_modality.csv", "discovery/assignments.csv"):
        path = source / name
        if digest(path) != hashes[str(path.relative_to(BASE))]:
            raise ValueError(f"modified training inputs at {path}")
    clients, groups, labels = index_clients(folder)
    data = torch.load(source / "dataset.pt", weights_only=True, map_location="cpu", mmap=True)
    names = data["modality_names"]
    truth = read_true_modality(source / "formal_modality.csv")
    if names != list(STEPS) or any(truth[c] != (g, names[g]) for c, g in groups.items()):
        raise ValueError("unexpected modality order or group assignment")
    train = data["train"]
    lengths = train["modality_lengths"]
    for name, x, sizes in zip(names, train["modalities"], lengths, strict=True):
        if (x.shape[:2] != (len(labels), STEPS[name]) or sizes.shape != labels.shape
                or sizes.dtype != torch.int64 or sizes.min() < 1 or sizes.max() > STEPS[name]):
            raise ValueError(f"invalid length metadata for {name}")
    for cid, client in clients.items():
        client.sequence_lengths = lengths[groups[cid]][client.samples]
    return clients, groups, labels, lengths


def replay(audit, seed, clients, groups, labels, lengths):
    check_budget(audit, CYCLE, seed, groups)
    if audit["sampling"] != "cycle_per_client_class" or audit["style_batches"] != 0:
        raise ValueError("wrong sampling protocol")
    binder = CyclingLabelBinder(BATCH, seed)
    seen = {cid: set() for cid in clients}
    for event in audit["rounds"]:
        ids = event["selected"]
        batch = binder.bind([clients[cid] for cid in ids])
        if (batch.skipped_no_common_labels or batch.client_ids != ids or
                [groups[c] for c in ids] != [0, 1, 2] or batch.per_label_counts != dict.fromkeys(range(4), 8)):
            raise ValueError("expected three balanced training batches")
        row = dict(round=event["round"])
        for name, cid, indices, sizes in zip(STEPS, ids, batch.samples, batch.sequence_lengths, strict=True):
            if (len(indices.unique()) != BATCH or not torch.equal(labels[indices], batch.labels)
                    or not torch.equal(sizes, lengths[groups[cid]][indices])):
                raise ValueError("replayed batch disagrees with training metadata")
            seen[cid].update(indices.tolist())
            row[name] = int(sizes.sum())
        yield row
    if (sum(binder.draws.values()) != audit["sample_draws"] or audit["sample_draws"] != ROUNDS * 3 * BATCH
            or any(len(seen[c]) != len(client.samples) for c, client in clients.items())):
        raise ValueError("training draw count or final cycle coverage mismatch")


def run(root):
    manifest = ENCODER / "inputs.json"
    if digest(manifest) != json.loads((SYSTEM / "protocol.json").read_text())["inputs"]:
        raise ValueError("training manifest differs from the locked system experiment")
    hashes = json.loads(manifest.read_text())
    rows = []
    for fold in SESSIONS:
        for split in SPLITS:
            validate_split(BASE, fold, split)
            folder = Path(f"fold_{fold}") / split
            data = training_rows(BASE / folder, hashes)
            for seed in INNER_SEEDS if split == "inner" else SEEDS:
                path = folder / "training/M1/iemocap" / CYCLE / f"seed_{seed}.json"
                audit = json.loads((SYSTEM / path).read_text())
                previous = json.loads((ENCODER / path).read_text())
                if [r["selected"] for r in previous["rounds"]] != [r["selected"] for r in audit["rounds"]]:
                    raise ValueError("reference client schedule changed")
                rows.extend(dict(fold=fold, split=split, seed=seed, **record)
                            for record in replay(audit, seed, *data))
    write_csv(root / "tables/lengths.csv", rows)
    print("Verified rounds:", len(rows), "mean valid fraction:",
          {name: mean(row[name] for row in rows) / (BATCH * steps) for name, steps in STEPS.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    run(parser.parse_args().root)
