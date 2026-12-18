"""Recompute ISODATA using the outer-training IEMOCAP checkpoints, never test features."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from experiment.iemocap_loso import SESSIONS, lock_json
from experiment.paper_loso_train import ROOT, FIXED, source, split_hashes
from experiment.submission.common import digest, read_csv
from msl.datasets.pipeline import reconstruct_clients
from msl.discovery.artifacts import discover, search_thresholds
from msl.discovery.encoder_pretraining import latent_table, PRETRAIN_CONFIGS
from msl.discovery.fingerprint import class_centroid_distance, standardize_fingerprints, write_fingerprint_csv
from msl.models.encoders import create_encoder
from msl.protocol import NUM_CLASSES
from msl.split_learning.common import _load_assignments
from msl.split_learning.scheduling import canonicalize_groups

DATASET = "iemocap"
SHARED = ("dataset.pt", "formal_modality.csv", "partition.json", "encoders")


def grouped(folder, method):
    raw = _load_assignments(folder / "discovery/assignments.csv", method)
    if len(raw) != 30 or min(raw.values()) < 0:
        raise ValueError(f"invalid {method} assignments")
    return canonicalize_groups(raw)


def features(folder, device):
    dataset = torch.load(folder / "dataset.pt", weights_only=True, map_location="cpu", mmap=True)
    clients = reconstruct_clients(json.loads((folder / "partition.json").read_text()), dataset)
    ids, vectors = [], []
    for client in clients:
        client_id = client["client_id"]
        model = create_encoder(DATASET, client["encoder_type"], client["input_shape"])
        ckpt = torch.load(folder / f"encoders/{client_id}.pt", map_location="cpu", weights_only=True)
        if ckpt["client_id"] != client_id:
            raise ValueError("checkpoint mismatch")
        model.load_state_dict(ckpt["state_dict"])
        z, labels = latent_table(model, client, PRETRAIN_CONFIGS[DATASET].batch_size, device=device)
        ids.append(client_id)
        vectors.append(class_centroid_distance(z, labels, NUM_CLASSES[DATASET]))
    matrix, _ = standardize_fingerprints(np.stack(vectors).astype(np.float32))
    return ids, matrix


def description(root, fold):
    src = source(fold) / DATASET
    folder = root / f"fold_{fold}/preparation" / DATASET
    if any((src / n).resolve(strict=True) != (folder / n).resolve(strict=True) for n in SHARED):
        raise ValueError("unexpected fold preparation")
    files = ("fingerprint.csv", "discovery/assignments.csv", "discovery/isodata.json", "discovery/metrics.csv")
    isodata = grouped(folder, "isodata")
    robust = grouped(src, "robust")
    if fold == 5 and isodata != grouped(FIXED / "preparation" / DATASET, "isodata"):
        raise ValueError("S5 ISODATA reconstruction does not match held-out results")
    return dict(fold=fold, q=len(set(isodata.values())), same_as_robust=isodata == robust,
                source=split_hashes(fold), files={name: digest(folder / name) for name in files})


def checked_source(root, fold):
    cfg = json.loads((root / f"fold_{fold}/isodata.json").read_text())
    if cfg != description(root, fold) or cfg["q"] != 3:
        raise ValueError("changed ISODATA inputs or non-matched participation budget")
    return root / f"fold_{fold}/preparation"


def prepare(root, fold, device):
    if (root / f"fold_{fold}/isodata.json").is_file():
        return checked_source(root, fold)
    src = source(fold) / DATASET
    folder = root / f"fold_{fold}/preparation" / DATASET
    folder.mkdir(parents=True, exist_ok=True)
    for name in SHARED:
        path = folder / name
        if not path.exists():
            path.symlink_to(os.path.relpath(src / name, folder))
        if path.resolve(strict=True) != (src / name).resolve(strict=True):
            raise ValueError("unexpected source link")
    ids, matrix = features(src, device)
    write_fingerprint_csv(folder / "fingerprint.csv", ids, matrix, NUM_CLASSES[DATASET])
    discover(DATASET, folder.parent, search_thresholds(DATASET, folder.parent))
    cfg = description(root, fold)
    lock_json(folder.parents[1] / "isodata.json", cfg)
    print(time.strftime("%T"), "fold", fold, "Q", cfg["q"], "match robust", cfg["same_as_robust"],
          read_csv(folder / "discovery/metrics.csv")[0], flush=True)
    return checked_source(root, fold)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--device", default="cuda")
    p.add_argument("--fold", type=int, choices=SESSIONS, action="append")
    a = p.parse_args()
    for f in a.fold or SESSIONS:
        prepare(a.root, f, a.device)
