"""Frozen main-table protocol: one hold-out split, three train seeds, three conditions."""
import argparse
import csv
import json
from contextlib import contextmanager, nullcontext
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from MSL.discovery import stage2
from MSL.discovery.pretrain import NUM_CLASSES, pretrain_client_encoder
from MSL.partition.client_partition_builder import _split_indices_stratified
from MSL.partition.datasets.mhealth import (
    _mhealth_build_split,
    _mhealth_input_shapes,
    _mhealth_resolve_modalities,
    _normalize_from_train,
    validate_mhealth_root,
)
from MSL.partition.datasets.pamap2 import _pamap2_build_split, _pamap2_input_shapes, _pamap2_remap_labels
from MSL.partition.split_validation import resolve_project_path
from MSL.training.config import build_stage3_config
import scheduling_probe as probe

ROOT = Path("results-validation/main-table-v1")
SEEDS = (101, 202, 303)
CONDITIONS = ("random", "isodata", "correct")
RECIPE = {
    "name": "main_table_holdout_v1",
    "seeds": list(SEEDS),
    "conditions": list(CONDITIONS),
    "rounds": 200,
    "steps_per_round": 1,
    "eval_every": 20,
    "official_method": "common_label_weak_binding",
}

JOBS = (
    {"dataset": "uci_har", "unit": "repeat_01", "budget": 2, "reuse_root": Path("results"),
     "holdout": "official_uci_train_test"},
    {"dataset": "mhealth", "unit": "holdout_8_10", "budget": 4, "reuse_root": None,
     "train_ids": list(range(1, 8)), "test_ids": [8, 9, 10]},
    {"dataset": "pamap2", "unit": "holdout_107_108", "budget": 3, "reuse_root": None,
     "train_ids": list(range(101, 107)), "test_ids": [107, 108]},
    {"dataset": "iemocap", "unit": "fold_05", "budget": 3, "reuse_root": Path("results"),
     "holdout": "sessions_1_4_train_session_5_test"},
)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def write_partition(out_dir, dataset, unit, dataset_payload, seed=42):
    train = dataset_payload["train"]
    names = dataset_payload["modality_names"]
    shapes = dataset_payload["modality_input_shapes"]
    clients, truth = [], []
    n = 0
    for modality_id, name in enumerate(names):
        for indices in _split_indices_stratified(train["labels"], 10, seed + modality_id):
            client_id = f"client_{n:03d}"
            clients.append({"client_id": client_id, "sample_indices": [int(v) for v in indices.tolist()]})
            truth.append({"client_id": client_id, "true_modality_id": modality_id, "true_modality_name": name})
            n += 1
    out_dir.mkdir(parents=True)
    write_json(out_dir / "partition.json", {
        "dataset": dataset, "unit": unit, "split_protocol": "main_table_holdout_v1",
        "partition_seed": seed, "client_partition_method": "label_stratified_balanced",
        "num_classes": int(NUM_CLASSES[dataset]), "clients_per_modality": 10,
        "audit_main_table_recipe": RECIPE,
        "modalities": [
            {"modality_id": i, "modality_name": name, "encoder_type": "time_series",
             "input_shape": [int(v) for v in shapes[i]]}
            for i, name in enumerate(names)
        ],
        "clients": clients,
        "train_subjects": dataset_payload.get("split_subjects", {}).get("train"),
        "test_subjects": dataset_payload.get("split_subjects", {}).get("test"),
    })
    with (out_dir / "true-modality.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["client_id", "true_modality_id", "true_modality_name"])
        writer.writeheader()
        writer.writerows(truth)


def prepare_pamap2(artifact_root, job):
    root = resolve_project_path(Path.cwd(), "./local/datasets/PAMAP2")
    cfg = {}
    train = _pamap2_build_split(root, job["train_ids"], cfg)
    test = _pamap2_build_split(root, job["test_ids"], cfg)
    train, test, mapping = _pamap2_remap_labels(train, test)
    train, test = _normalize_from_train(train, test)
    payload = {
        "train": train, "test": test, "modality_names": ["acc", "gyro", "mag"],
        "modality_input_shapes": _pamap2_input_shapes(train["modalities"]),
        "split_subjects": {"train": job["train_ids"], "test": job["test_ids"]},
        "label_mapping": {str(k): int(v) for k, v in mapping.items()},
    }
    torch.save(payload, artifact_root / "dataset.pt")
    write_partition(artifact_root / "partition/pamap2/clients_per_modality_10" / job["unit"],
                    "pamap2", job["unit"], payload)


def prepare_mhealth(artifact_root, job):
    root = resolve_project_path(Path.cwd(), "./local/datasets/MHEALTH")
    validate_mhealth_root(root, job["train_ids"] + job["test_ids"])
    cfg = {}
    train = _mhealth_build_split(root, job["train_ids"], cfg)
    test = _mhealth_build_split(root, job["test_ids"], cfg)
    train, test = _normalize_from_train(train, test)
    payload = {
        "train": train, "test": test,
        "modality_names": list(_mhealth_resolve_modalities(cfg).keys()),
        "modality_input_shapes": _mhealth_input_shapes(train["modalities"]),
        "split_subjects": {"train": job["train_ids"], "test": job["test_ids"]},
    }
    torch.save(payload, artifact_root / "dataset.pt")
    write_partition(artifact_root / "partition/mhealth/clients_per_modality_10" / job["unit"],
                    "mhealth", job["unit"], payload)


@contextmanager
def custom_runtime(job, artifact_root):
    if job["reuse_root"] is not None:
        yield
        return
    dataset = torch.load(artifact_root / "dataset.pt", map_location="cpu", weights_only=False)

    def load(manifest, project_root):
        if manifest.get("audit_main_table_recipe") != RECIPE or manifest["unit"] != job["unit"]:
            raise ValueError("refusing to substitute a different main-table protocol")
        return dataset

    with patch("MSL.partition.runtime.dataset_for_partition", load):
        yield


def prepare_custom(root, job):
    artifact_root = root / "artifacts" / job["dataset"] / job["unit"]
    if artifact_root.exists():
        raise FileExistsError(artifact_root)
    artifact_root.mkdir(parents=True)
    if job["dataset"] == "pamap2":
        prepare_pamap2(artifact_root, job)
    elif job["dataset"] == "mhealth":
        prepare_mhealth(artifact_root, job)
    else:
        raise ValueError(job["dataset"])
    with custom_runtime(job, artifact_root), patch.object(stage2, "pretrain_client_encoder", pretrain_client_encoder):
        stage2.build_fingerprints(job["dataset"], 10, job["unit"], artifact_root)
        stage2.discover(job["dataset"], 10, job["unit"], "isodata", artifact_root)
    write_json(artifact_root / "prepared.json", {"complete": True, "recipe": RECIPE, "job": job["unit"]})


def train_one(root, job, seed, condition):
    reuse = job["reuse_root"]
    results_root = reuse if reuse is not None else root / "artifacts" / job["dataset"] / job["unit"]
    output_root = root / "training"
    args = SimpleNamespace(dataset=job["dataset"], unit=job["unit"], budget=job["budget"], seed=seed,
        rounds=200, eval_every=20, device="cuda", output_root=str(output_root),
        fusion_groups="matched", eval_rng="conditional")
    cfg = build_stage3_config(dataset=job["dataset"], unit=job["unit"], clients_per_modality=10,
        scheduler="ours", discovery_method="isodata", clients_per_round=job["budget"],
        seed=seed, global_rounds=200, eval_every=20, results_root=results_root,
        output_root=output_root, requested_device="cuda", resolved_device="cuda")
    artifact_root = root / "artifacts" / job["dataset"] / job["unit"]
    ctx = custom_runtime(job, artifact_root) if reuse is None else nullcontext()
    with ctx, patch.object(probe, "build_stage3_config", return_value=cfg):
        probe.run(args, condition, protocol_extra={"recipe": RECIPE, "holdout": job.get("holdout", job["unit"])})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("all", "prepare", "train"), default="all")
    parser.add_argument("--dataset", choices=[job["dataset"] for job in JOBS])
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--condition", choices=CONDITIONS)
    parser.add_argument("--output-root", type=Path, default=ROOT)
    args = parser.parse_args()
    root = args.output_root
    if not root.resolve().is_relative_to(Path("results-validation").resolve()):
        parser.error("output must live under results-validation")
    torch.set_num_threads(4)
    jobs = [job for job in JOBS if args.dataset is None or job["dataset"] == args.dataset]
    if args.phase == "prepare":
        for job in jobs:
            if job["reuse_root"] is None:
                prepare_custom(root, job)
        return
    if args.phase == "train":
        job = jobs[0]
        train_one(root, job, args.seed, args.condition)
        return
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"refusing to overwrite: {root}")
    (root / "logs").mkdir(parents=True)
    write_json(root / "experiment.json", {"recipe": RECIPE, "jobs": [
        {k: v for k, v in job.items() if k != "reuse_root"} | {"reuse_root": None if job["reuse_root"] is None else str(job["reuse_root"])}
        for job in JOBS
    ]})
    for job in JOBS:
        if job["reuse_root"] is None:
            log = root / "logs" / f"prepare_{job['dataset']}.log"
            print(f"start prepare {job['dataset']}: {log}", flush=True)
            with log.open("w") as handle:
                subprocess.run([sys.executable, __file__, "--phase", "prepare", "--dataset", job["dataset"],
                                "--output-root", str(root)], stdout=handle, stderr=subprocess.STDOUT, check=True)
        for seed in SEEDS:
            for condition in CONDITIONS:
                log = root / "logs" / f"{job['dataset']}_seed{seed}_{condition}.log"
                print(f"start {job['dataset']} seed={seed} {condition}: {log}", flush=True)
                with log.open("w") as handle:
                    subprocess.run([sys.executable, __file__, "--phase", "train", "--dataset", job["dataset"],
                                    "--seed", str(seed), "--condition", condition, "--output-root", str(root)],
                                   stdout=handle, stderr=subprocess.STDOUT, check=True)
    summarize_main(root / "training")
    print("main-table pilot complete", flush=True)


def summarize_main(training_root):
    rows = []
    training_root = Path(training_root)
    for job in JOBS:
        for seed in SEEDS:
            parent = training_root / job["dataset"] / job["unit"] / f"B{job['budget']}" / f"seed_{seed}"
            for condition in CONDITIONS:
                final = json.loads((parent / condition / "metrics_final.json").read_text())
                rows.append({
                    "dataset": job["dataset"], "unit": job["unit"], "seed": seed,
                    "condition": condition, "accuracy": final["accuracy"],
                    "macro_f1": final["macro_f1"],
                    "full_coverage_rate": final["full_modality_coverage_rate"],
                    "updates": final["updates"],
                })
    write_json(training_root / "comparison.json", rows)
    lines = ["# 主表 hold-out × 3 种子", "",
             "| 数据集 | 划分 | seed | 条件 | Acc | macro-F1 | 覆盖率 |",
             "|---|---|---:|---|---:|---:|---:|"]
    for row in rows:
        lines.append(
            f"| {row['dataset']} | {row['unit']} | {row['seed']} | {row['condition']} | "
            f"{row['accuracy']:.4f} | {row['macro_f1']:.4f} | {row['full_coverage_rate']:.3f} |"
        )
    (training_root / "REPORT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
