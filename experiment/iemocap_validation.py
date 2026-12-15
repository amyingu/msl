"""Prepare a fresh inner holdout for IEMOCAP fusion selection."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from sklearn.metrics import adjusted_rand_score

from msl.datasets.iemocap import FEATURE_RECIPE, assert_complete_cache, load_manifest, parse_session_id
from msl.datasets.pipeline import _standardize_iemocap, read_true_modality, write_partition
from msl.discovery.pipeline import run_robust_discovery
from msl.protocol import DATASETS
from msl.run import write_json
from msl.split_learning.common import _load_assignments

ROOT = Path("outputs/iemocap-fusion-v1/validation")
CACHE = Path("outputs/iemocap-v1/feature_cache")
DATASET = "iemocap"
SPEC = DATASETS[DATASET]
TRAIN = (1, 2, 3)
VALIDATION = (4,)
PROTOCOL = "iemocap_inner_123_to_4_v1"


def inner_payload(cache, train_sessions=TRAIN, eval_sessions=VALIDATION):
    """Select the inner split before reading feature tensor values or fitting statistics."""
    sessions = tuple(train_sessions) + tuple(eval_sessions)
    if (not train_sessions or not eval_sessions or len(sessions) != len(set(sessions))
            or not set(sessions) <= set(range(1, 6))):
        raise ValueError("expected disjoint, nonempty IEMOCAP sessions")
    folder = cache / "processed" / FEATURE_RECIPE
    assert_complete_cache(folder)
    rows = load_manifest(folder)["samples"]
    chosen = [(i, r) for i, r in enumerate(rows) if int(r["session_id"]) in sessions]
    ids = [r["utterance_id"] for _, r in chosen]
    if len(ids) != len(set(ids)) or any(parse_session_id(r["utterance_id"]) != int(r["session_id"])
                                       for _, r in chosen):
        raise ValueError("duplicated or inconsistent inner utterances")

    def subset(sessions):
        indices = [i for i, r in chosen if int(r["session_id"]) in sessions]
        session_ids = torch.tensor([int(rows[i]["session_id"]) for i in indices])
        labels = torch.tensor([int(rows[i]["label"]) for i in indices])
        if set(session_ids.tolist()) != set(sessions) or set(labels.tolist()) != set(range(SPEC["num_classes"])):
            raise ValueError("incomplete validation protocol")
        return torch.tensor(indices), dict(labels=labels, session_ids=session_ids,
                                           modalities=[], modality_lengths=[])

    train_idx, train = subset(train_sessions)
    val_idx, val = subset(eval_sessions)
    for name in SPEC["modalities"]:
        data = torch.load(folder / f"{name}.pt", weights_only=True, map_location="cpu", mmap=True)
        if any(data["sample_ids"][i] != r["utterance_id"] for i, r in chosen):
            raise ValueError(f"misaligned {name} sequence")
        for indices, split in ((train_idx, train), (val_idx, val)):
            x = data["features"].index_select(0, indices).float()
            lengths = data["lengths"].index_select(0, indices).long()
            if (x.ndim != 3 or lengths.shape != (len(indices),) or not torch.isfinite(x).all()
                    or (lengths < 2).any() or (lengths > x.shape[1]).any()):
                raise ValueError(f"invalid {name} payload")
            split["modalities"].append(x)
            split["modality_lengths"].append(lengths)
    train, val = _standardize_iemocap(train, val)
    # The shared runner reads the evaluation split from the "test" key.
    return dict(train=train, test=val, modality_names=list(SPEC["modalities"]),
                modality_input_shapes=[list(x.shape[1:]) for x in train["modalities"]],
                modality_encoder_types=list(SPEC["encoder_types"]))


def prepare(root, cache, device, *, train_sessions=TRAIN, eval_sessions=VALIDATION,
            protocol=PROTOCOL):
    source = root / "preparation"
    dest = source / DATASET
    dest.mkdir(exist_ok=False, parents=True)
    data = inner_payload(cache, train_sessions, eval_sessions)
    torch.save(data, dest / "dataset.pt")
    write_partition(dest, DATASET, data)
    (dest / "true-modality.csv").replace(dest / "formal_modality.csv")
    path = dest / "partition.json"
    partition = json.loads(path.read_text())
    partition.update(split_protocol=protocol, train_ids=list(train_sessions), test_ids=list(eval_sessions))
    write_json(path, partition)
    report = dict(protocol=protocol, feature_recipe=FEATURE_RECIPE, partition_seed=SPEC["partition_seed"],
                  clients=len(partition["clients"]), standardized_on=list(train_sessions))
    for key, out in (("train", "train"), ("test", "validation")):
        split = data[key]
        report[out] = dict(samples=len(split["labels"]), sessions=sorted(split["session_ids"].unique().tolist()),
                           class_counts=torch.bincount(split["labels"]).tolist())
    del data, split
    print(json.dumps(report), flush=True)
    run_robust_discovery(source, (DATASET,), device=device)
    groups = _load_assignments(dest / "discovery/assignments.csv", "robust")
    truth = read_true_modality(dest / "formal_modality.csv")
    if groups.keys() != truth.keys() or min(groups.values()) < 0:
        raise ValueError("incomplete validation grouping")
    report.update(cluster_sizes=sorted(Counter(groups.values()).values()),
                  ari=adjusted_rand_score([truth[c][0] for c in groups], list(groups.values())))
    write_json(root / "split.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--cache-root", type=Path, default=CACHE)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    prepare(args.root, args.cache_root, args.device)
