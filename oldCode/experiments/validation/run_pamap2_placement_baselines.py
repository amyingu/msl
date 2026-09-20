"""PAMAP2 placement-modality audit with hold-out ISODATA search and slot-concat baselines."""
import argparse
import csv
import json
from contextlib import contextmanager
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from MSL.discovery import FORMAL_METHODS, stage2
from MSL.discovery.clustering.isodata import ISODATAParams
from MSL.discovery.fingerprints import read_fingerprint_csv
from MSL.discovery.pretrain import pretrain_client_encoder
from MSL.discovery.search.isodata import search_isodata_thresholds
from MSL.partition.client_partition_builder import _split_indices_stratified
from MSL.partition.datasets.mhealth import _normalize_from_train
from MSL.partition.datasets.pamap2 import _pamap2_remap_labels
from MSL.partition.runtime import read_true_modality
from MSL.preprocessing.pamap2 import protocol_dir, read_subject_file
from MSL.training.config import build_stage3_config
from MSL.training import models as server_models
import scheduling_probe as probe
from group_slot_concat import GroupSlotConcatFusion
from pamap2_placement_windows import PLACEMENT_COLUMNS, RECIPE as WINDOW_RECIPE, window_subject

ROOT = Path("results-validation/pamap2-placement-baselines-v1")
UNIT = "holdout_107_108"
TRAIN_IDS = list(range(101, 107))
TEST_IDS = [107, 108]
SEEDS = (101, 202, 303)
BASELINES = ("kmeans_2", "kmeans_3", "kmeans_4", "kmeans_5", "gmm_bic")
CONDITIONS = ("random",) + BASELINES + ("isodata", "correct")
BUDGET = 3
ROUNDS = 200
NUM_SLOTS = 8
RECIPE = {
    "name": "pamap2_placement_slot_concat_v1",
    "window": WINDOW_RECIPE,
    "modalities": list(PLACEMENT_COLUMNS),
    "unit": UNIT,
    "train_ids": TRAIN_IDS,
    "test_ids": TEST_IDS,
    "ours": "isodata",
    "baselines": list(BASELINES),
    "conditions": list(CONDITIONS),
    "budget": BUDGET,
    "num_slots": NUM_SLOTS,
    "rounds": ROUNDS,
    "production_pamap2": "unchanged_sensor_type",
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
        "dataset": "pamap2", "unit": UNIT, "split_protocol": RECIPE["name"],
        "partition_seed": 42, "client_partition_method": "label_stratified_balanced",
        "num_classes": 12, "clients_per_modality": 10,
        "audit_placement_recipe": RECIPE,
        "modalities": [
            {"modality_id": i, "modality_name": name, "encoder_type": "time_series",
             "input_shape": [9, WINDOW_RECIPE["window_size"]]}
            for i, name in enumerate(names)
        ],
        "clients": clients, "train_subjects": TRAIN_IDS, "test_subjects": TEST_IDS,
        "excluded_subjects": [109],
    })
    with (out_dir / "true-modality.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["client_id", "true_modality_id", "true_modality_name"])
        writer.writeheader()
        writer.writerows(truth)


@contextmanager
def placement_runtime(root):
    dataset = torch.load(root / "artifacts/dataset.pt", map_location="cpu", weights_only=False)

    def load(manifest, project_root):
        if manifest.get("audit_placement_recipe") != RECIPE or manifest["unit"] != UNIT:
            raise ValueError("refusing to substitute a different placement protocol")
        return dataset

    with patch("MSL.partition.runtime.dataset_for_partition", load):
        yield


@contextmanager
def patched_isodata(overlay):
    params = ISODATAParams(
        split_std_threshold=float(overlay["split_std_threshold"]),
        merge_center_distance_threshold=float(overlay["merge_center_distance_threshold"]),
        split_gamma=float(overlay["split_gamma"]),
    )
    with patch.object(stage2, "frozen_params_for_dataset", lambda dataset: params):
        yield


@contextmanager
def slot_concat_fusion():
    def factory(name, fingerprint_dim=None):
        del name, fingerprint_dim
        return GroupSlotConcatFusion(num_slots=NUM_SLOTS)

    with patch.object(server_models, "create_fusion", factory):
        yield


def prepare(root):
    artifact_root = root / "artifacts"
    if artifact_root.exists():
        raise FileExistsError(artifact_root)
    artifact_root.mkdir(parents=True)
    raw_root = Path("local/datasets/PAMAP2")
    subjects, summaries = {}, []
    for sid in range(101, 109):
        payload = window_subject(read_subject_file(protocol_dir(raw_root) / f"subject{sid}.dat"))
        torch.save(payload, artifact_root / f"subject{sid}.pt")
        subjects[sid] = payload
        summaries.append({"subject": sid, "windows": payload["num_windows"]})
        print(summaries[-1], flush=True)
    train, test, mapping = _pamap2_remap_labels(split_subjects(TRAIN_IDS, subjects), split_subjects(TEST_IDS, subjects))
    train, test = _normalize_from_train(train, test)
    names = list(PLACEMENT_COLUMNS)
    dataset = {
        "train": train, "test": test, "modality_names": names,
        "modality_input_shapes": [[9, WINDOW_RECIPE["window_size"]]] * 3,
        "split_subjects": {"train": TRAIN_IDS, "test": TEST_IDS},
        "label_mapping": {str(k): int(v) for k, v in mapping.items()},
    }
    torch.save(dataset, artifact_root / "dataset.pt")
    write_partition(artifact_root / "partition/pamap2/clients_per_modality_10" / UNIT, dataset)
    write_json(root / "experiment.json", {"recipe": RECIPE, "subjects": summaries})
    with placement_runtime(root):
        stage2.build_fingerprints("pamap2", 10, UNIT, artifact_root)
    write_json(artifact_root / "prepared.json", {"complete": True})


def search(root):
    dest = root / "artifacts"
    fp = dest / "discovery/pamap2/clients_per_modality_10" / UNIT / "fingerprints/standardized.csv"
    client_ids, matrix, _ = read_fingerprint_csv(fp)
    truth = read_true_modality(dest / "partition/pamap2/clients_per_modality_10" / UNIT / "true-modality.csv")
    labels = np.asarray([truth[cid][0] for cid in client_ids], dtype=int)
    selected = search_isodata_thresholds(
        "pamap2", [matrix], [labels], 10, [UNIT], output_root=root / "isodata_search",
        development_fraction=1.0,
    )
    overlay = {
        "split_std_threshold": selected["split_std_threshold"],
        "merge_center_distance_threshold": selected["merge_center_distance_threshold"],
        "split_gamma": selected["split_gamma"],
        "selected_aggregate_silhouette": selected["selection"]["selected_aggregate_silhouette"],
    }
    write_json(root / "isodata_search/holdout_thresholds.json", overlay)
    return overlay


def discover(root):
    overlay = json.loads((root / "isodata_search/holdout_thresholds.json").read_text())
    dest = root / "artifacts"
    with patched_isodata(overlay):
        for method in FORMAL_METHODS:
            print(f"discover {method}", flush=True)
            stage2.discover("pamap2", 10, UNIT, method, dest)


def discovery_method_for(condition):
    return condition if condition in FORMAL_METHODS else "isodata"


def train_one(root, seed, condition):
    dest = root / "artifacts"
    method = discovery_method_for(condition)
    args = SimpleNamespace(
        dataset="pamap2", unit=UNIT, budget=BUDGET, seed=seed,
        rounds=ROUNDS, eval_every=20, device="cuda", output_root=str(root / "training"),
        fusion_groups="matched", eval_rng="conditional",
    )
    cfg = build_stage3_config(
        dataset="pamap2", unit=UNIT, clients_per_modality=10,
        scheduler="ours", discovery_method=method, clients_per_round=BUDGET,
        seed=seed, global_rounds=ROUNDS, eval_every=20, results_root=dest,
        output_root=root / "training", requested_device="cuda", resolved_device="cuda",
    )
    with placement_runtime(root), slot_concat_fusion(), patch.object(probe, "build_stage3_config", return_value=cfg):
        probe.run(args, condition, protocol_extra={"recipe": RECIPE, "discovery_method": method})


def summarize(training_root):
    rows = []
    training_root = Path(training_root)
    for seed in SEEDS:
        parent = training_root / "pamap2" / UNIT / f"B{BUDGET}" / f"seed_{seed}"
        for condition in CONDITIONS:
            final = json.loads((parent / condition / "metrics_final.json").read_text())
            rows.append({
                "seed": seed, "condition": condition, "accuracy": final["accuracy"],
                "macro_f1": final["macro_f1"],
                "full_coverage_rate": final["full_modality_coverage_rate"],
            })
    write_json(training_root / "comparison.json", rows)
    lines = ["# PAMAP2 体部位模态 × 槽位拼接", "",
             "| seed | 方法 | Acc | macro-F1 | 训练覆盖率 |",
             "|---:|---|---:|---:|---:|"]
    for row in rows:
        lines.append(
            f"| {row['seed']} | {row['condition']} | {row['accuracy']:.4f} | "
            f"{row['macro_f1']:.4f} | {row['full_coverage_rate']:.3f} |"
        )
    (training_root / "REPORT.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("all", "prepare", "search", "discover", "train"), default="all")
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
    if args.phase == "search":
        print(json.dumps(search(root), indent=2), flush=True)
        return
    if args.phase == "discover":
        discover(root)
        return
    if args.phase == "train":
        train_one(root, args.seed, args.condition)
        return
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(root)
    (root / "logs").mkdir(parents=True)
    for phase in ("prepare", "search", "discover"):
        log = root / "logs" / f"{phase}.log"
        print(f"start {phase}", flush=True)
        with log.open("w") as handle:
            subprocess.run([sys.executable, __file__, "--phase", phase, "--output-root", str(root)],
                           stdout=handle, stderr=subprocess.STDOUT, check=True)
    for seed in SEEDS:
        for condition in CONDITIONS:
            log = root / "logs" / f"seed{seed}_{condition}.log"
            print(f"start {log.name}", flush=True)
            with log.open("w") as handle:
                subprocess.run(
                    [sys.executable, __file__, "--phase", "train", "--seed", str(seed),
                     "--condition", condition, "--output-root", str(root)],
                    stdout=handle, stderr=subprocess.STDOUT, check=True,
                )
    summarize(root / "training")
    print("pamap2 placement baseline comparison complete", flush=True)


if __name__ == "__main__":
    main()
