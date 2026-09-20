"""Bounded HDC mapping selection using outer-training groups only."""

import hashlib
import json
import time
from pathlib import Path
import torch
from sklearn.metrics import accuracy_score, f1_score
from MSL.hdc.config import sequence_layout
from MSL.hdc.modality import ENCODING_MODES, ModalityHDCEncoder, extract_features, modality_kind
from MSL.partition.runtime import read_partition, dataset_for_partition
from MSL.training.data import stable_seed
from MSL.training.logging import write_json

SELECTION_PROTOCOL = "modality_hdc_training_group_holdout_v1"
MODALITY_PROTOCOL_NAME = "static_hdc_modality_aware_v3"
MODALITY_OUTPUT_ROOT = "results-hdc/modality-aware-v3"


def selection_path(root, dataset, unit):
    return Path(root) / "selection" / dataset / f"{unit}.json"


def encoder_seed(dataset, modality):
    return stable_seed("modality_hdc_v3", dataset, modality)


def training_groups(dataset, dataset_name):
    train = dataset["train"]
    key = "session_ids" if dataset_name == "iemocap" else "subject_ids"
    if key in train:
        return key, train[key]
    if dataset_name != "iemocap":
        raise ValueError(f"missing training group metadata: {key}")
    # The shared IEMOCAP normalizer drops session/sample metadata. Recover the
    # exact existing loader order from its manifest, without altering that code
    # or inspecting outer-test labels.
    manifest = json.loads((Path(dataset["processed_root"]) / "manifest.json").read_text())
    sessions = set(dataset["split_subjects"]["train"])
    rows = [r for r in manifest["samples"] if int(r["session_id"]) in sessions]
    labels = torch.tensor([int(r["label"]) for r in rows], dtype=torch.long)
    if not torch.equal(labels, train["labels"]):
        raise ValueError("recovered IEMOCAP training manifest order mismatch")
    return key, torch.tensor([int(r["session_id"]) for r in rows], dtype=torch.long)


def _class_cap(indices, labels, limit, generator):
    selected = []
    for label in sorted(labels[indices].unique().tolist()):
        group = indices[labels[indices] == label]
        selected.append(group[torch.randperm(len(group), generator=generator)[:limit]])
    return torch.cat(selected)


@torch.no_grad()
def ridge_probe(train, labels, val, val_labels, num_classes):
    # Fixed lambda, no validation-driven regularization search. Center/scale is
    # supplied by the candidate's internal-training-only calibration.
    train = torch.nn.functional.normalize(train.float(), dim=-1)
    val = torch.nn.functional.normalize(val.float(), dim=-1)
    target = torch.nn.functional.one_hot(labels, num_classes).float()
    solution = torch.linalg.solve(train @ train.T + .1 * torch.eye(len(train), device=train.device), target)
    prediction = (val @ train.T @ solution).argmax(-1).cpu().tolist()
    truth = val_labels.cpu().tolist()
    return {"accuracy": accuracy_score(truth, prediction),
        "macro_f1": f1_score(truth, prediction, labels=list(range(num_classes)), average="macro", zero_division=0)}


def select_unit(cfg, device, root):
    started = time.perf_counter()
    path = selection_path(root, cfg.dataset, cfg.unit)
    if path.exists():
        raise FileExistsError(path)
    partition_path = Path(cfg.stage1_dir) / "partition.json"
    metadata = read_partition(partition_path)
    dataset = dataset_for_partition(metadata, Path.cwd())
    train = dataset["train"]
    group_key, groups = training_groups(dataset, cfg.dataset)
    held_out = int(groups.max())
    num_classes = metadata["num_classes"]
    rows, chosen = [], {}
    for modality in metadata["modalities"]:
        name, mid = modality["modality_name"], modality["modality_id"]
        kind = modality_kind(cfg.dataset, name)
        layout = sequence_layout(cfg.dataset, modality["encoder_type"])
        per_modality = int(metadata["clients_per_modality"])
        # Predeclared bounded search: first three clients of each modality,
        # three encodings, fixed dimension/levels/lambda and held-out group.
        for row in metadata["clients"][mid*per_modality:mid*per_modality+min(3, per_modality)]:
            indices = torch.tensor(row["sample_indices"], dtype=torch.long)
            inner_train = indices[groups[indices] != held_out]
            inner_val = indices[groups[indices] == held_out]
            if len(inner_train) < num_classes or not len(inner_val):
                raise ValueError(f"insufficient internal groups for {row['client_id']}")
            lengths = train.get("modality_lengths")
            lengths = None if lengths is None else lengths[mid]
            features = extract_features(train["modalities"][mid][indices],
                None if lengths is None else lengths[indices], layout, kind, device)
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
                encoder = ModalityHDCEncoder(features.shape[1], kind=kind, layout=layout, mode=mode,
                    seed=encoder_seed(cfg.dataset, name)).to(device)
                encoder.calibrate(all_features[local_train])
                h = encoder.encode_features(all_features)
                h = torch.where(h >= 0, 1., -1.)
                candidates[mode] = ridge_probe(h[tr], ytr, h[va], yva, num_classes)
                if mode == ENCODING_MODES[0]:
                    raw = ((all_features - encoder.center) / encoder.scale).clamp(-3, 3)
                    candidates["raw_descriptor_diagnostic_only"] = ridge_probe(raw[tr], ytr, raw[va], yva, num_classes)
            rows.append({"modality": name, "kind": kind, "client_id": row["client_id"],
                "feature_dim": features.shape[1], "num_internal_train": len(tr), "num_internal_validation": len(va),
                "calibration_samples": len(local_train), "candidate_metrics": candidates})
        subset = [r for r in rows if r["modality"] == name]
        scores = {mode: sum(r["candidate_metrics"][mode]["macro_f1"] for r in subset) / len(subset)
            for mode in ENCODING_MODES}
        # Stable ties follow the predeclared ENCODING_MODES order.
        chosen[name] = {"kind": kind, "mode": max(ENCODING_MODES, key=scores.get),
            "mean_internal_macro_f1": scores, "feature_dim": subset[0]["feature_dim"]}
        print(f"select {cfg.dataset}/{cfg.unit}/{name}: {chosen[name]}", flush=True)
    result = {"selection_protocol": SELECTION_PROTOCOL, "formal_protocol": MODALITY_PROTOCOL_NAME,
        "dataset": cfg.dataset, "unit": cfg.unit, "clients_per_modality": cfg.clients_per_modality,
        "partition_sha256": hashlib.sha256(partition_path.read_bytes()).hexdigest(),
        "outer_training_groups": sorted(int(g) for g in groups.unique()),
        "inner_validation_group": held_out, "group_key": group_key,
        "criterion": "unweighted_mean_macro_f1_over_first_three_clients_each_modality",
        "candidate_modes": list(ENCODING_MODES), "hd_dim": 1000, "num_levels": 64,
        "ridge_lambda": .1, "test_labels_used": False,
        "normalization_note": "outer-training normalization retained; descriptor calibration excludes inner validation",
        "selection_seconds": time.perf_counter() - started, "selected": chosen, "rows": rows}
    write_json(path, result)
    return result
