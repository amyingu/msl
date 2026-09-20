"""Bounded HDC mapping selection using outer-training groups only."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, f1_score

from msl.hdc.config import HD_DIM, PROTOCOL_NAME, QUANTIZATION_NUM, RUN_DIRNAME, SELECTION_PROTOCOL, sequence_layout
from msl.hdc.modality import ENCODING_MODES, ModalityHDCEncoder, extract_features, modality_kind
from msl.protocol import CLIENTS_PER_MODALITY, DATASETS, NUM_CLASSES
from msl.train.trainer import stable_seed

RIDGE_LAMBDA = 0.1


def encoder_seed(dataset: str, modality: str) -> int:
    return stable_seed("modality_hdc_holdout_v1", dataset, modality)


def selection_path(output_root: Path, dataset: str) -> Path:
    spec = DATASETS[dataset]
    return Path(output_root) / dataset / spec["unit"] / RUN_DIRNAME / "selection.json"


def training_groups(train: dict, dataset_name: str):
    key = "session_ids" if dataset_name == "iemocap" else "subject_ids"
    if key not in train:
        raise ValueError(f"missing training group metadata: {key}")
    return key, train[key]


def _class_cap(indices, labels, limit, generator):
    selected = []
    for label in sorted(labels[indices].unique().tolist()):
        group = indices[labels[indices] == label]
        selected.append(group[torch.randperm(len(group), generator=generator)[:limit]])
    return torch.cat(selected)


@torch.no_grad()
def ridge_probe(train, labels, val, val_labels, num_classes):
    train = torch.nn.functional.normalize(train.float(), dim=-1)
    val = torch.nn.functional.normalize(val.float(), dim=-1)
    target = torch.nn.functional.one_hot(labels, num_classes).float()
    solution = torch.linalg.solve(train @ train.T + RIDGE_LAMBDA * torch.eye(len(train), device=train.device), target)
    prediction = (val @ train.T @ solution).argmax(-1).cpu().tolist()
    truth = val_labels.cpu().tolist()
    return {
        "accuracy": accuracy_score(truth, prediction),
        "macro_f1": f1_score(truth, prediction, labels=list(range(num_classes)), average="macro", zero_division=0),
    }


def select_encodings(dataset: str, output_root: Path, device: torch.device) -> dict:
    spec = DATASETS[dataset]
    dest = Path(output_root) / dataset / spec["unit"]
    path = selection_path(output_root, dataset)
    if path.exists():
        raise FileExistsError(path)
    partition_path = dest / "partition" / "partition.json"
    partition = json.loads(partition_path.read_text())
    payload = torch.load(dest / "dataset.pt", map_location="cpu", weights_only=False)
    train = payload["train"]
    group_key, groups = training_groups(train, dataset)
    held_out = int(groups.max())
    num_classes = NUM_CLASSES[dataset]
    per_modality = int(partition.get("clients_per_modality", CLIENTS_PER_MODALITY))
    rows, chosen = [], {}
    started = time.perf_counter()
    for modality in partition["modalities"]:
        name, mid = modality["modality_name"], int(modality["modality_id"])
        kind = modality_kind(dataset, name)
        layout = sequence_layout(dataset, modality["encoder_type"])
        for row in partition["clients"][mid * per_modality : mid * per_modality + min(3, per_modality)]:
            indices = torch.tensor(row["sample_indices"], dtype=torch.long)
            inner_train = indices[groups[indices] != held_out]
            inner_val = indices[groups[indices] == held_out]
            if len(inner_train) < num_classes or not len(inner_val):
                raise ValueError(f"insufficient internal groups for {row['client_id']}")
            lengths = train.get("modality_lengths")
            lengths = None if lengths is None else lengths[mid]
            features = extract_features(
                train["modalities"][mid][indices],
                None if lengths is None else lengths[indices],
                layout,
                kind,
                device,
            )
            local_train = (groups[indices] != held_out).nonzero().flatten()
            local_val = (groups[indices] == held_out).nonzero().flatten()
            labels = train["labels"][indices]
            generator = torch.Generator().manual_seed(101)
            tr = _class_cap(local_train, labels, 64, generator)
            va = _class_cap(local_val, labels, 32, generator)
            all_features = features.to(device)
            ytr, yva = labels[tr].to(device), labels[va].to(device)
            candidates = {}
            for mode in ENCODING_MODES:
                encoder = ModalityHDCEncoder(
                    features.shape[1],
                    kind=kind,
                    layout=layout,
                    mode=mode,
                    seed=encoder_seed(dataset, name),
                ).to(device)
                encoder.calibrate(all_features[local_train])
                h = encoder.encode_features(all_features)
                h = torch.where(h >= 0, 1.0, -1.0)
                candidates[mode] = ridge_probe(h[tr], ytr, h[va], yva, num_classes)
            rows.append(
                {
                    "modality": name,
                    "kind": kind,
                    "client_id": row["client_id"],
                    "feature_dim": int(features.shape[1]),
                    "num_internal_train": int(len(tr)),
                    "num_internal_validation": int(len(va)),
                    "calibration_samples": int(len(local_train)),
                    "candidate_metrics": candidates,
                }
            )
        subset = [r for r in rows if r["modality"] == name]
        scores = {mode: sum(r["candidate_metrics"][mode]["macro_f1"] for r in subset) / len(subset) for mode in ENCODING_MODES}
        chosen[name] = {
            "kind": kind,
            "mode": max(ENCODING_MODES, key=scores.get),
            "mean_internal_macro_f1": scores,
            "feature_dim": subset[0]["feature_dim"],
        }
        print(f"select {dataset}/{spec['unit']}/{name}: {chosen[name]}", flush=True)
    result = {
        "selection_protocol": SELECTION_PROTOCOL,
        "formal_protocol": PROTOCOL_NAME,
        "dataset": dataset,
        "unit": spec["unit"],
        "clients_per_modality": per_modality,
        "partition_sha256": hashlib.sha256(partition_path.read_bytes()).hexdigest(),
        "outer_training_groups": sorted(int(g) for g in groups.unique()),
        "inner_validation_group": held_out,
        "group_key": group_key,
        "criterion": "unweighted_mean_macro_f1_over_first_three_clients_each_modality",
        "candidate_modes": list(ENCODING_MODES),
        "hd_dim": HD_DIM,
        "num_levels": QUANTIZATION_NUM,
        "ridge_lambda": RIDGE_LAMBDA,
        "test_labels_used": False,
        "selection_seconds": time.perf_counter() - started,
        "selected": chosen,
        "rows": rows,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    return result
