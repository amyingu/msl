"""Rebuild PAMAP2 with 512-sample windows, isolated Stage2/Stage3, 200 rounds fixed."""
import argparse
import csv
import json
from contextlib import contextmanager
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from MSL.discovery import stage2
from MSL.discovery.pretrain import pretrain_client_encoder
from MSL.partition.client_partition_builder import _split_indices_stratified
from MSL.partition.datasets.mhealth import _normalize_from_train
from MSL.preprocessing.pamap2 import PAMAP2_ACTIVITY_IDS, protocol_dir, read_subject_file
from MSL.training.config import build_stage3_config
import scheduling_probe as probe
from pamap2_standard_windows import RECIPE, window_subject

UNIT = "fold_08"
ROOT = Path("results-validation/pamap2-standard-windows-v1")
PARTITION_REL = Path("partition/pamap2/clients_per_modality_10") / UNIT
ROUNDS = 200


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def split_subjects(ids, subjects):
    offsets, offset = [], 0
    for sid in ids:
        n = len(subjects[sid]["labels"])
        offsets.extend([sid] * n)
        offset += n
    labels = torch.cat([subjects[s]["labels"] for s in ids])
    mapping = {label: index for index, label in enumerate(PAMAP2_ACTIVITY_IDS)}
    return {
        "modalities": [torch.cat([subjects[s]["modalities"][i] for s in ids]) for i in range(3)],
        "labels": torch.tensor([mapping[int(y)] for y in labels]),
        "subject_ids": torch.tensor(offsets),
    }


def prepare(root):
    artifact_root = root / "artifacts"
    if artifact_root.exists():
        raise FileExistsError(f"refusing to overwrite: {artifact_root}")
    artifact_root.mkdir(parents=True)
    raw_root = Path("local/datasets/PAMAP2")
    subjects, summaries = {}, []
    for sid in range(101, 109):
        payload = window_subject(read_subject_file(protocol_dir(raw_root) / f"subject{sid}.dat"))
        torch.save(payload, artifact_root / f"subject{sid}.pt")
        subjects[sid] = payload
        summaries.append({"subject": sid, "windows": payload["num_windows"], "rejected": payload["rejected"]})
        print(summaries[-1], flush=True)
    train, test = _normalize_from_train(split_subjects(range(101, 108), subjects), split_subjects([108], subjects))
    dataset = {
        "train": train, "test": test,
        "modality_names": ["acc", "gyro", "mag"],
        "modality_input_shapes": [[9, RECIPE["window_size"]]] * 3,
    }
    torch.save(dataset, artifact_root / "dataset.pt")
    clients, truth = [], []
    client_id_num = 0
    for modality_id, name in enumerate(dataset["modality_names"]):
        for indices in _split_indices_stratified(train["labels"], 10, 42 + modality_id):
            client_id = f"client_{client_id_num:03d}"
            labels = train["labels"][indices]
            if set(labels.tolist()) != set(range(12)):
                raise ValueError(f"client {client_id} missing classes after 512-sample partition")
            clients.append({"client_id": client_id, "sample_indices": [int(v) for v in indices.tolist()]})
            truth.append({"client_id": client_id, "true_modality_id": modality_id, "true_modality_name": name})
            client_id_num += 1
    out_partition = artifact_root / PARTITION_REL
    out_partition.mkdir(parents=True)
    write_json(out_partition / "partition.json", {
        "dataset": "pamap2", "unit": UNIT, "split_protocol": "subject_8fold_loso",
        "partition_seed": 42, "client_partition_method": "label_stratified_balanced",
        "num_classes": 12, "clients_per_modality": 10,
        "audit_window_recipe": RECIPE,
        "modalities": [
            {"modality_id": i, "modality_name": name, "encoder_type": "time_series",
             "input_shape": [9, RECIPE["window_size"]]}
            for i, name in enumerate(dataset["modality_names"])
        ],
        "clients": clients,
        "train_subjects": list(range(101, 108)),
        "test_subjects": [108],
        "excluded_subjects": [109],
    })
    with (out_partition / "true-modality.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["client_id", "true_modality_id", "true_modality_name"])
        writer.writeheader()
        writer.writerows(truth)
    write_json(root / "experiment.json", {
        "recipe": RECIPE, "unit": UNIT, "seed": 101, "budget": 3,
        "conditions": list(probe.CONDITIONS), "subjects": summaries,
        "stage2": "same_existing_5_epoch_recipe_all_30_clients_retrained",
        "stage3": "200_rounds_one_update_per_round_eval_every20",
        "scope": "single_fold_seed_pilot_not_confirmatory_not_test_tuned",
        "production_cache": "unchanged",
    })
    pretraining = []

    def logged_pretrain(*args, **kwargs):
        encoder, summary = pretrain_client_encoder(*args, **kwargs)
        pretraining.append(summary)
        write_json(root / "pretrain.json", pretraining)
        print(f"pretrained {summary['client_id']}: loss={summary['loss']:.5f}", flush=True)
        return encoder, summary

    with standard_runtime(root), patch.object(stage2, "pretrain_client_encoder", logged_pretrain):
        stage2.build_fingerprints("pamap2", 10, UNIT, artifact_root)
        stage2.discover("pamap2", 10, UNIT, "isodata", artifact_root)
    write_json(root / "prepared.json", {"complete": True, "clients": len(pretraining), "recipe": RECIPE})


@contextmanager
def standard_runtime(root):
    dataset = torch.load(root / "artifacts/dataset.pt", map_location="cpu", weights_only=False)

    def load(manifest, project_root):
        if manifest.get("audit_window_recipe") != RECIPE or manifest["unit"] != UNIT:
            raise ValueError("refusing to substitute a different data protocol")
        return dataset

    with patch("MSL.partition.runtime.dataset_for_partition", load):
        yield


def config(root, output_root):
    return build_stage3_config(dataset="pamap2", unit=UNIT, clients_per_modality=10,
        scheduler="ours", discovery_method="isodata", clients_per_round=3,
        seed=101, global_rounds=ROUNDS, eval_every=20, results_root=root,
        output_root=output_root, requested_device="cuda", resolved_device="cuda")


def train(root, condition):
    if not (root / "prepared.json").exists():
        raise FileNotFoundError("standard window preprocessing/pretraining has not completed")
    args = SimpleNamespace(dataset="pamap2", unit=UNIT, budget=3, seed=101,
        rounds=ROUNDS, eval_every=20, device="cuda", output_root=str(root / "training"),
        fusion_groups="matched", eval_rng="conditional")
    cfg = config(root / "artifacts", root / "training")
    with standard_runtime(root), patch.object(probe, "build_stage3_config", return_value=cfg):
        probe.run(args, condition, protocol_extra={"recipe": RECIPE, "experiment_manifest": str(root / "experiment.json")})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("all", "prepare", "train"), default="all")
    parser.add_argument("--condition", choices=probe.CONDITIONS)
    parser.add_argument("--output-root", type=Path, default=ROOT)
    args = parser.parse_args()
    root = args.output_root
    if not root.resolve().is_relative_to(Path("results-validation").resolve()) or root.resolve() == Path("results-validation").resolve():
        parser.error("output must be a dedicated child of results-validation")
    torch.set_num_threads(4)
    if args.phase == "prepare":
        prepare(root)
    elif args.phase == "train":
        if args.condition is None:
            parser.error("--condition required for train")
        train(root, args.condition)
    else:
        if root.exists() and any(root.iterdir()):
            raise FileExistsError(f"refusing to overwrite: {root}")
        (root / "logs").mkdir(parents=True)
        jobs = [("prepare", None)] + [("train", c) for c in probe.CONDITIONS]
        for phase, condition in jobs:
            command = [sys.executable, __file__, "--phase", phase, "--output-root", str(root)]
            if condition is not None:
                command += ["--condition", condition]
            log = root / "logs" / f"{phase}_{condition or 'all'}.log"
            print(f"start {phase} {condition}: {log}", flush=True)
            with log.open("w") as handle:
                subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, check=True)
        subprocess.run([sys.executable, "experiments/validation/summarize_probe.py",
                        "--output-root", str(root / "training")], check=True)
        print("standard-window pilot complete; production PAMAP2 cache unchanged", flush=True)


if __name__ == "__main__":
    main()
