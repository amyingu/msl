"""PAMAP2 512-window audit under frozen main-table hold-out; production cache stays 200."""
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
from MSL.partition.datasets.pamap2 import _pamap2_remap_labels
from MSL.preprocessing.pamap2 import protocol_dir, read_subject_file
from MSL.training.config import build_stage3_config
import scheduling_probe as probe
from pamap2_standard_windows import RECIPE as WINDOW_RECIPE, window_subject

ROOT = Path("results-validation/pamap2-512-main-table-v1")
UNIT = "holdout_107_108"
TRAIN_IDS = list(range(101, 107))
TEST_IDS = [107, 108]
SEEDS = (101, 202, 303)
CONDITIONS = ("random", "isodata", "correct")
BUDGET = 3
ROUNDS = 200
RECIPE = {
    "name": "pamap2_512_main_table_holdout_v1",
    "window": WINDOW_RECIPE,
    "unit": UNIT,
    "train_ids": TRAIN_IDS,
    "test_ids": TEST_IDS,
    "excluded_subjects": [109],
    "seeds": list(SEEDS),
    "conditions": list(CONDITIONS),
    "budget": BUDGET,
    "rounds": ROUNDS,
    "steps_per_round": 1,
    "eval_every": 20,
    "official_method": "common_label_weak_binding",
    "production_cache": "unchanged_window_200",
}


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def split_subjects(ids, subjects):
    labels = torch.cat([subjects[sid]["labels"] for sid in ids])
    return {
        "modalities": [torch.cat([subjects[sid]["modalities"][i] for sid in ids]) for i in range(3)],
        "labels": labels,
        "subject_ids": torch.tensor([sid for sid in ids for _ in range(len(subjects[sid]["labels"]))]),
    }


def write_partition(out_dir, payload):
    train = payload["train"]
    names = payload["modality_names"]
    clients, truth = [], []
    n = 0
    for modality_id, name in enumerate(names):
        for indices in _split_indices_stratified(train["labels"], 10, 42 + modality_id):
            client_id = f"client_{n:03d}"
            clients.append({"client_id": client_id, "sample_indices": [int(v) for v in indices.tolist()]})
            truth.append({"client_id": client_id, "true_modality_id": modality_id, "true_modality_name": name})
            n += 1
    out_dir.mkdir(parents=True)
    write_json(out_dir / "partition.json", {
        "dataset": "pamap2",
        "unit": UNIT,
        "split_protocol": RECIPE["name"],
        "partition_seed": 42,
        "client_partition_method": "label_stratified_balanced",
        "num_classes": 12,
        "clients_per_modality": 10,
        "audit_512_main_table_recipe": RECIPE,
        "modalities": [
            {"modality_id": i, "modality_name": name, "encoder_type": "time_series",
             "input_shape": [9, WINDOW_RECIPE["window_size"]]}
            for i, name in enumerate(names)
        ],
        "clients": clients,
        "train_subjects": TRAIN_IDS,
        "test_subjects": TEST_IDS,
        "excluded_subjects": [109],
    })
    with (out_dir / "true-modality.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["client_id", "true_modality_id", "true_modality_name"])
        writer.writeheader()
        writer.writerows(truth)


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
    train, test, mapping = _pamap2_remap_labels(split_subjects(TRAIN_IDS, subjects), split_subjects(TEST_IDS, subjects))
    train, test = _normalize_from_train(train, test)
    dataset = {
        "train": train,
        "test": test,
        "modality_names": ["acc", "gyro", "mag"],
        "modality_input_shapes": [[9, WINDOW_RECIPE["window_size"]]] * 3,
        "split_subjects": {"train": TRAIN_IDS, "test": TEST_IDS},
        "label_mapping": {str(k): int(v) for k, v in mapping.items()},
    }
    torch.save(dataset, artifact_root / "dataset.pt")
    write_partition(artifact_root / "partition/pamap2/clients_per_modality_10" / UNIT, dataset)
    write_json(root / "experiment.json", {"recipe": RECIPE, "subjects": summaries})
    with standard_runtime(root), patch.object(stage2, "pretrain_client_encoder", pretrain_client_encoder):
        stage2.build_fingerprints("pamap2", 10, UNIT, artifact_root)
        stage2.discover("pamap2", 10, UNIT, "isodata", artifact_root)
    write_json(artifact_root / "prepared.json", {"complete": True, "recipe": RECIPE})


@contextmanager
def standard_runtime(root):
    dataset = torch.load(root / "artifacts/dataset.pt", map_location="cpu", weights_only=False)

    def load(manifest, project_root):
        if manifest.get("audit_512_main_table_recipe") != RECIPE or manifest["unit"] != UNIT:
            raise ValueError("refusing to substitute a different 512 main-table protocol")
        return dataset

    with patch("MSL.partition.runtime.dataset_for_partition", load):
        yield


def train_one(root, seed, condition):
    if not (root / "artifacts/prepared.json").exists():
        raise FileNotFoundError("512-window main-table preprocessing has not completed")
    args = SimpleNamespace(
        dataset="pamap2", unit=UNIT, budget=BUDGET, seed=seed,
        rounds=ROUNDS, eval_every=20, device="cuda", output_root=str(root / "training"),
        fusion_groups="matched", eval_rng="conditional",
    )
    cfg = build_stage3_config(
        dataset="pamap2", unit=UNIT, clients_per_modality=10,
        scheduler="ours", discovery_method="isodata", clients_per_round=BUDGET,
        seed=seed, global_rounds=ROUNDS, eval_every=20, results_root=root / "artifacts",
        output_root=root / "training", requested_device="cuda", resolved_device="cuda",
    )
    with standard_runtime(root), patch.object(probe, "build_stage3_config", return_value=cfg):
        probe.run(args, condition, protocol_extra={"recipe": RECIPE})


def summarize(training_root):
    rows = []
    training_root = Path(training_root)
    for seed in SEEDS:
        parent = training_root / "pamap2" / UNIT / f"B{BUDGET}" / f"seed_{seed}"
        for condition in CONDITIONS:
            final = json.loads((parent / condition / "metrics_final.json").read_text())
            rows.append({
                "seed": seed, "condition": condition,
                "accuracy": final["accuracy"], "macro_f1": final["macro_f1"],
                "full_coverage_rate": final["full_modality_coverage_rate"],
            })
    write_json(training_root / "comparison.json", rows)
    lines = [
        "# PAMAP2 512 窗口 × 主表 hold-out × 3 种子",
        "",
        "| seed | 条件 | Acc | macro-F1 | 覆盖率 |",
        "|---:|---|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['seed']} | {row['condition']} | {row['accuracy']:.4f} | "
            f"{row['macro_f1']:.4f} | {row['full_coverage_rate']:.3f} |"
        )
    (training_root / "REPORT.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("all", "prepare", "train"), default="all")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--condition", choices=CONDITIONS)
    parser.add_argument("--output-root", type=Path, default=ROOT)
    args = parser.parse_args()
    root = args.output_root
    if not root.resolve().is_relative_to(Path("results-validation").resolve()) or root.resolve() == Path("results-validation").resolve():
        parser.error("output must be a dedicated child of results-validation")
    torch.set_num_threads(4)
    if args.phase == "prepare":
        prepare(root)
        return
    if args.phase == "train":
        if args.seed is None or args.condition is None:
            parser.error("--seed and --condition required for train")
        train_one(root, args.seed, args.condition)
        return
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"refusing to overwrite: {root}")
    (root / "logs").mkdir(parents=True)
    jobs = [("prepare", None, None)] + [("train", seed, condition) for seed in SEEDS for condition in CONDITIONS]
    for phase, seed, condition in jobs:
        command = [sys.executable, __file__, "--phase", phase, "--output-root", str(root)]
        if seed is not None:
            command += ["--seed", str(seed), "--condition", condition]
        log_name = f"{phase}_{condition or 'all'}" if seed is None else f"seed{seed}_{condition}"
        log = root / "logs" / f"{log_name}.log"
        print(f"start {log_name}: {log}", flush=True)
        with log.open("w") as handle:
            subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, check=True)
    summarize(root / "training")
    print("pamap2 512 main-table complete; production cache unchanged", flush=True)


if __name__ == "__main__":
    main()
