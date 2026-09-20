"""Hold-out ISODATA re-search and slot-concat comparison of discovery baselines."""
import argparse
import json
import shutil
from contextlib import contextmanager
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from MSL.config.paths import discovery_unit_root, partition_unit_root
from MSL.discovery import FORMAL_METHODS, stage2
from MSL.discovery.clustering.isodata import ISODATAParams
from MSL.discovery.fingerprints import read_fingerprint_csv
from MSL.discovery.search.isodata import search_isodata_thresholds
from MSL.partition.runtime import read_true_modality
from MSL.training.config import build_stage3_config
from MSL.training import models as server_models
import scheduling_probe as probe
import run_main_table as main_table
import run_pamap2_512_main_table as pamap2_512
from group_slot_concat import GroupSlotConcatFusion

ROOT = Path("results-validation/slot-concat-baselines-v1")
SEEDS = (101, 202, 303)
BASELINES = ("kmeans_2", "kmeans_3", "kmeans_4", "kmeans_5", "gmm_bic")
CONDITIONS = ("random",) + BASELINES + ("isodata", "correct")
ROUNDS = 200
NUM_SLOTS = 8
RECIPE = {
    "name": "slot_concat_baselines_holdout_v1",
    "fusion": "group_slot_concat",
    "num_slots": NUM_SLOTS,
    "slot_width_reason": "q_max=8 covers kmeans_5, gmm_bic and isodata",
    "prototypes": "unused",
    "ours": "isodata",
    "baselines": list(BASELINES),
    "conditions": list(CONDITIONS),
    "seeds": list(SEEDS),
    "rounds": ROUNDS,
    "isodata_search": "silhouette_on_50pct_clients_of_current_holdout_no_ari",
    "production_fusion": "unchanged_group_attention",
    "production_isodata_thresholds": "updated_from_holdout_search_uci_keeps_five_repeat_search",
}

JOBS = (
    {
        "dataset": "uci_har", "unit": "repeat_01", "budget": 2, "runtime": "production",
        "source_root": Path("results"),
    },
    {
        "dataset": "mhealth", "unit": "holdout_8_10", "budget": 4, "runtime": "mhealth",
        "source_root": Path("results-validation/main-table-v1/artifacts/mhealth/holdout_8_10"),
    },
    {
        "dataset": "pamap2", "unit": "holdout_107_108", "budget": 3, "runtime": "pamap2_512",
        "source_root": Path("results-validation/pamap2-512-main-table-v1/artifacts"),
    },
    {
        "dataset": "iemocap", "unit": "fold_05", "budget": 3, "runtime": "production",
        "source_root": Path("results"),
    },
)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def artifact_root(root, job):
    return root / "artifacts" / job["dataset"] / job["unit"]


def overlay_path(root):
    return root / "isodata_search" / "holdout_thresholds.json"


def load_overlay(root):
    return json.loads(overlay_path(root).read_text())


def frozen_from_overlay(dataset, overlay):
    config = overlay[dataset]
    return ISODATAParams(
        split_std_threshold=float(config["split_std_threshold"]),
        merge_center_distance_threshold=float(config["merge_center_distance_threshold"]),
        split_gamma=float(config["split_gamma"]),
    )


@contextmanager
def patched_isodata(overlay):
    def fake(dataset):
        return frozen_from_overlay(dataset, overlay)

    with patch.object(stage2, "frozen_params_for_dataset", fake):
        yield


def copy_tree(src: Path, dst: Path):
    if dst.exists():
        raise FileExistsError(dst)
    shutil.copytree(src, dst)


def prepare_artifacts(root, job):
    dest = artifact_root(root, job)
    if dest.exists():
        raise FileExistsError(dest)
    src = job["source_root"]
    src_part = partition_unit_root(src, job["dataset"], 10, job["unit"])
    src_disc = discovery_unit_root(src, job["dataset"], 10, job["unit"])
    copy_tree(src_part, partition_unit_root(dest, job["dataset"], 10, job["unit"]))
    copy_tree(src_disc / "fingerprints", discovery_unit_root(dest, job["dataset"], 10, job["unit"]) / "fingerprints")
    dataset_pt = src / "dataset.pt"
    if dataset_pt.exists():
        (dest / "dataset.pt").symlink_to(dataset_pt.resolve())
    write_json(dest / "prepared.json", {"cloned_from": str(src), "unit": job["unit"]})


def search_one(root, job):
    src = job["source_root"]
    fp = discovery_unit_root(src, job["dataset"], 10, job["unit"]) / "fingerprints" / "standardized.csv"
    client_ids, matrix, _ = read_fingerprint_csv(fp)
    truth = read_true_modality(partition_unit_root(src, job["dataset"], 10, job["unit"]) / "true-modality.csv")
    labels = np.asarray([truth[cid][0] for cid in client_ids], dtype=int)
    selected = search_isodata_thresholds(
        dataset=job["dataset"],
        unit_matrices=[matrix],
        unit_hidden_labels=[labels],
        clients_per_modality=10,
        development_units=[job["unit"]],
        output_root=root / "isodata_search" / job["dataset"],
    )
    return {
        "split_std_threshold": selected["split_std_threshold"],
        "merge_center_distance_threshold": selected["merge_center_distance_threshold"],
        "split_gamma": selected["split_gamma"],
        "unit": job["unit"],
        "selected_aggregate_silhouette": selected["selection"]["selected_aggregate_silhouette"],
    }


@contextmanager
def job_runtime(job):
    if job["runtime"] == "pamap2_512":
        with pamap2_512.standard_runtime(Path("results-validation/pamap2-512-main-table-v1")):
            yield
        return
    if job["runtime"] == "mhealth":
        mhealth_job = next(item for item in main_table.JOBS if item["dataset"] == "mhealth")
        with main_table.custom_runtime(mhealth_job, job["source_root"]):
            yield
        return
    yield


@contextmanager
def slot_concat_fusion():
    def factory(name, fingerprint_dim=None):
        del name, fingerprint_dim
        return GroupSlotConcatFusion(num_slots=NUM_SLOTS)

    with patch.object(server_models, "create_fusion", factory):
        yield


def discovery_method_for(condition):
    if condition in FORMAL_METHODS:
        return condition
    return "isodata"


def train_one(root, job, seed, condition):
    dest = artifact_root(root, job)
    method = discovery_method_for(condition)
    args = SimpleNamespace(
        dataset=job["dataset"], unit=job["unit"], budget=job["budget"], seed=seed,
        rounds=ROUNDS, eval_every=20, device="cuda", output_root=str(root / "training"),
        fusion_groups="matched", eval_rng="conditional",
    )
    cfg = build_stage3_config(
        dataset=job["dataset"], unit=job["unit"], clients_per_modality=10,
        scheduler="ours", discovery_method=method, clients_per_round=job["budget"],
        seed=seed, global_rounds=ROUNDS, eval_every=20, results_root=dest,
        output_root=root / "training", requested_device="cuda", resolved_device="cuda",
    )
    with job_runtime(job), slot_concat_fusion(), patch.object(probe, "build_stage3_config", return_value=cfg):
        probe.run(args, condition, protocol_extra={"recipe": RECIPE, "discovery_method": method})


def summarize(training_root):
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
                })
    write_json(training_root / "comparison.json", rows)
    lines = [
        "# 槽位拼接：Random / 发现基线 / ISODATA / Oracle",
        "",
        "| 数据集 | seed | 方法 | Acc | macro-F1 | 训练覆盖率 |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['dataset']} | {row['seed']} | {row['condition']} | "
            f"{row['accuracy']:.4f} | {row['macro_f1']:.4f} | {row['full_coverage_rate']:.3f} |"
        )
    (training_root / "REPORT.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("all", "search", "prepare", "discover", "train"), default="all")
    parser.add_argument("--dataset", choices=[job["dataset"] for job in JOBS])
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--condition", choices=CONDITIONS)
    parser.add_argument("--output-root", type=Path, default=ROOT)
    args = parser.parse_args()
    root = args.output_root
    if not root.resolve().is_relative_to(Path("results-validation").resolve()) or root.resolve() == Path("results-validation").resolve():
        parser.error("output must be a dedicated child of results-validation")
    torch.set_num_threads(4)
    jobs = [job for job in JOBS if args.dataset is None or job["dataset"] == args.dataset]
    if args.phase == "search":
        overlay = {job["dataset"]: search_one(root, job) for job in jobs}
        if overlay_path(root).exists():
            overlay = {**load_overlay(root), **overlay}
        write_json(overlay_path(root), overlay)
        print(json.dumps(overlay, indent=2), flush=True)
        return
    if args.phase == "prepare":
        for job in jobs:
            prepare_artifacts(root, job)
        return
    if args.phase == "discover":
        overlay = load_overlay(root)
        for job in jobs:
            dest = artifact_root(root, job)
            with patched_isodata(overlay):
                for method in FORMAL_METHODS:
                    print(f"discover {job['dataset']} {method}", flush=True)
                    stage2.discover(job["dataset"], 10, job["unit"], method, dest)
        return
    if args.phase == "train":
        train_one(root, jobs[0], args.seed, args.condition)
        return
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"refusing to overwrite: {root}")
    (root / "logs").mkdir(parents=True)
    write_json(root / "experiment.json", {"recipe": RECIPE, "jobs": [
        {k: (str(v) if isinstance(v, Path) else v) for k, v in job.items()} for job in JOBS
    ]})
    for phase in ("search", "prepare", "discover"):
        log = root / "logs" / f"{phase}.log"
        print(f"start {phase}", flush=True)
        with log.open("w") as handle:
            subprocess.run([sys.executable, __file__, "--phase", phase, "--output-root", str(root)],
                           stdout=handle, stderr=subprocess.STDOUT, check=True)
    for job in JOBS:
        for seed in SEEDS:
            for condition in CONDITIONS:
                log = root / "logs" / f"{job['dataset']}_seed{seed}_{condition}.log"
                print(f"start {log.name}", flush=True)
                with log.open("w") as handle:
                    subprocess.run(
                        [sys.executable, __file__, "--phase", "train", "--dataset", job["dataset"],
                         "--seed", str(seed), "--condition", condition, "--output-root", str(root)],
                        stdout=handle, stderr=subprocess.STDOUT, check=True,
                    )
    summarize(root / "training")
    print("slot-concat baseline comparison complete", flush=True)


if __name__ == "__main__":
    main()
