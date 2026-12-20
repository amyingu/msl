"""Prepare the five CREMA-D folds and run the ISODATA submission protocol."""
from __future__ import annotations

import argparse
import gc
import json
import os
import time

import torch

from experiment.complementarity.data import digest
from experiment.crema.extract import SHAPES, batches, check, paths
from experiment.crema.protocol import FOLDS, MODALITIES, NAME, actors
from experiment.crema.source import ROOT, OFFICIAL, EXCLUDE, EMOTIONS
from experiment.har import discover, oracle, prepare, train
from experiment.har.metrics import CREMAD_COUNTS, check_folds, CREMAD_FOLDS
from experiment.har.protocol import METHODS
from msl.protocol import SEEDS
from msl.run import write_json


def read_features():
    jobs = batches()
    rows = [row for _, batch in jobs for row in batch]
    labels = torch.tensor([int(r["label"]) for r in rows])
    ids = torch.tensor([int(r["actor"]) for r in rows])
    if (tuple(torch.bincount(labels).tolist()) != CREMAD_COUNTS or
            ids.unique().tolist() != list(range(1001, 1092)) or
            len(set(r["clip"] for r in rows)) != len(rows)):
        raise ValueError("invalid CREMA-D clip set")
    arrays, hashes = {}, {}
    missed = [0] * 7
    for key in MODALITIES:
        data = torch.empty(len(rows), *SHAPES[key], dtype=torch.float32)
        hashes[key] = []
        for offset, batch in jobs:
            x = check(key, offset, batch)
            data[offset:offset+len(batch)].copy_(torch.from_numpy(x))
            info = json.loads(paths(key, offset)[1].read_text())
            hashes[key].append(info["sha256"])
            if key == "video":
                for record in info["audit"]:
                    missed[record["reused"]] += 1
        arrays[key] = data
    if sum(missed) != len(rows):
        raise ValueError("incomplete video extraction log")
    source = digest(ROOT / "manifest.csv")
    manifest = dict(source_sha256=source, revision=OFFICIAL, excluded=list(EXCLUDE),
                    n=len(rows), emotions=list(EMOTIONS), counts=list(CREMAD_COUNTS),
                    shapes={k: list(v) for k,v in SHAPES.items()}, batch_sha256=hashes,
                    clips_by_number_of_reused_boxes=missed, normalization="train_channel_population_std_1e-6")
    stamp = ROOT / "features.json"
    if stamp.exists() and json.loads(stamp.read_text()) != manifest:
        raise ValueError("feature manifest changed")
    write_json(stamp, manifest)
    print("Verified", len(rows), "pairs. Video reused-box histogram", missed, flush=True)
    return labels, ids, arrays, source


def standardize(train_x, test_x):
    """Fit on training clips only. Accumulate in float64 with bounded scratch space."""
    sums = torch.zeros(train_x.shape[-1], dtype=torch.float64)
    squares = torch.zeros_like(sums)
    for block in train_x.flatten(0, 1).split(4096):
        x = block.double()
        sums += x.sum(dim=0)
        squares += x.square_().sum(dim=0)
    n = train_x.shape[0] * train_x.shape[1]
    mean = sums / n
    std = (squares / n - mean.square()).clamp_min_(1e-12).sqrt_()
    for values in (train_x, test_x):
        values.sub_(mean.float()).div_(std.float())


def split(name, fold, raw):
    labels, ids, arrays, source = raw
    payload = dict(dataset=name, fold=fold, source_sha256=source, modality_names=list(MODALITIES),
                   modality_input_shapes=[list(SHAPES[k]) for k in MODALITIES],
                   modality_encoder_types=["projected_gru"] * len(MODALITIES))
    for side, people in zip(("train", "test"), actors(fold)):
        index = torch.where(torch.isin(ids, torch.tensor(people)))[0]
        payload[side] = dict(subject_ids=ids[index], labels=labels[index],
                             modalities=[arrays[k].index_select(0, index) for k in MODALITIES])
    for x, y in zip(payload["train"]["modalities"], payload["test"]["modalities"]):
        standardize(x, y)
    return payload


def prepare_all():
    raw = read_features()
    provenance = digest(ROOT / "features.json")
    panels = []
    for i in range(FOLDS):
        prepare.build(ROOT, raw, NAME, i, loader=split, provenance=provenance)
        panels.append(json.loads((ROOT / NAME / f"fold_{i}/protocol.json").read_text()))
    check_folds(NAME, panels, CREMAD_FOLDS)


def run(args):
    os.umask(0o077)
    if args.phase == "prepare":
        prepare_all()
        return
    folds = args.fold if args.fold is not None else range(FOLDS)
    if args.phase in ("discover", "train"):
        for fold in folds:
            path = ROOT / NAME / f"fold_{fold}/protocol.json"
            deadline = time.monotonic() + args.wait
            while not path.is_file() and time.monotonic() < deadline:
                time.sleep(2)
            if json.loads(path.read_text())["feature_manifest_sha256"] != digest(ROOT / "features.json"):
                raise ValueError(f"feature provenance changed for fold {fold}")
            discover.discover(ROOT, NAME, fold, args.device)
            gc.collect()
            if args.device == "cuda":
                torch.cuda.empty_cache()
    if args.phase == "train":
        for fold in folds:
            train.train_panel(ROOT, NAME, fold, args.device, SEEDS, METHODS, 0)
            oracle.train(ROOT, NAME, fold, args.device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "discover", "train"))
    parser.add_argument("--fold", action="append", type=int, choices=range(FOLDS),
                        help="restrict discovery/training to the selected folds")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--wait", type=int, default=0, help="seconds to wait for each prepared fold")
    run(parser.parse_args())
