"""Audit Random vs Oracle with slot-concat fusion; production fusion unchanged."""
import argparse
import json
from contextlib import contextmanager
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from MSL.training.config import build_stage3_config
from MSL.training import models as server_models
import scheduling_probe as probe
import run_main_table as main_table
import run_pamap2_512_main_table as pamap2_512
from group_slot_concat import GroupSlotConcatFusion

ROOT = Path("results-validation/slot-concat-oracle-v1")
SEEDS = (101, 202, 303)
CONDITIONS = ("random", "correct")
ROUNDS = 200
RECIPE = {
    "name": "slot_concat_oracle_vs_random_v1",
    "fusion": "group_slot_concat",
    "prototypes": "unused",
    "slot_index": "group_id_canonical_or_round_arange",
    "conditions": list(CONDITIONS),
    "seeds": list(SEEDS),
    "rounds": ROUNDS,
    "steps_per_round": 1,
    "eval_every": 20,
    "official_method": "common_label_weak_binding",
    "production_fusion": "unchanged_group_attention",
}

JOBS = (
    {
        "dataset": "pamap2",
        "unit": "holdout_107_108",
        "budget": 3,
        "artifact_root": Path("results-validation/pamap2-512-main-table-v1/artifacts"),
        "runtime": "pamap2_512",
        "windows": "512_audit_not_production_200",
    },
    {
        "dataset": "mhealth",
        "unit": "holdout_8_10",
        "budget": 4,
        "artifact_root": Path("results-validation/main-table-v1/artifacts/mhealth/holdout_8_10"),
        "runtime": "mhealth",
        "windows": "production_mhealth_holdout",
    },
)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


@contextmanager
def job_runtime(job):
    if job["runtime"] == "pamap2_512":
        with pamap2_512.standard_runtime(Path("results-validation/pamap2-512-main-table-v1")):
            yield
        return
    mhealth_job = next(item for item in main_table.JOBS if item["dataset"] == "mhealth")
    with main_table.custom_runtime(mhealth_job, job["artifact_root"]):
        yield


@contextmanager
def slot_concat_fusion(budget):
    def factory(name, fingerprint_dim=None):
        del name, fingerprint_dim
        return GroupSlotConcatFusion(num_slots=int(budget))

    with patch.object(server_models, "create_fusion", factory):
        yield


def train_one(root, job, seed, condition):
    if not (job["artifact_root"] / "prepared.json").exists():
        raise FileNotFoundError(f"missing prepared artifacts: {job['artifact_root']}")
    args = SimpleNamespace(
        dataset=job["dataset"], unit=job["unit"], budget=job["budget"], seed=seed,
        rounds=ROUNDS, eval_every=20, device="cuda", output_root=str(root / "training"),
        fusion_groups="matched", eval_rng="conditional",
    )
    cfg = build_stage3_config(
        dataset=job["dataset"], unit=job["unit"], clients_per_modality=10,
        scheduler="ours", discovery_method="isodata", clients_per_round=job["budget"],
        seed=seed, global_rounds=ROUNDS, eval_every=20, results_root=job["artifact_root"],
        output_root=root / "training", requested_device="cuda", resolved_device="cuda",
    )
    with job_runtime(job), slot_concat_fusion(job["budget"]), patch.object(probe, "build_stage3_config", return_value=cfg):
        probe.run(args, condition, protocol_extra={"recipe": RECIPE, "job": job["dataset"]})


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
        "# 槽位拼接融合：Random vs Oracle",
        "",
        "| 数据集 | seed | 条件 | Acc | macro-F1 | 训练覆盖率 |",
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
    parser.add_argument("--phase", choices=("all", "train"), default="all")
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
    if args.phase == "train":
        train_one(root, jobs[0], args.seed, args.condition)
        return
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"refusing to overwrite: {root}")
    (root / "logs").mkdir(parents=True)
    write_json(root / "experiment.json", {"recipe": RECIPE, "jobs": [
        {k: (str(v) if isinstance(v, Path) else v) for k, v in job.items()} for job in JOBS
    ]})
    for job in jobs:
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
    print("slot-concat oracle audit complete; production fusion unchanged", flush=True)


if __name__ == "__main__":
    main()
