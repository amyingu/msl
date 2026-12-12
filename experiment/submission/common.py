"""Fixed inputs and helpers for submission-v1. Paths are relative to the repository."""
import csv
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

from msl.evaluation.csv import validate_formal_csv
from msl.protocol import SEEDS
from msl.split_learning.common import _load_assignments
from msl.split_learning.scheduling import canonicalize_groups


ROOT = Path(os.environ.get("MSL_OUT", "outputs/submission-v1"))
PILOT = Path(os.environ.get("MSL_PILOT", "outputs/pilot-m1-09z8l21q"))
SOURCE = PILOT / "preparation"
PROFILES = Path(os.environ.get("MSL_PROFILES", "outputs/baseline-check-v1/profiles"))
DATA = ("uci_har", "mhealth", "pamap2")
METHODS = ("fedavg_lf", "random", "cool_inspired", "mu_splitfed", "csfl_g", "msl")
NAMES = dict(fedavg_lf="FedAvg-LF", random="RandomSL", cool_inspired="COOL-inspired",
             mu_splitfed="MU-SplitFed", csfl_g="CSFL-G", msl="MSL", isodata="MSL w/o D2D",
             isodata_mean="MSL mean fusion")
TITLES = dict(uci_har="UCI-HAR", mhealth="MHEALTH", pamap2="PAMAP2")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def groups(ds):
    return canonicalize_groups(_load_assignments(SOURCE / ds / "discovery/assignments.csv", "isodata"))


def curve(ds, method, seed):
    if method == "isodata_mean":
        return ROOT / "ablations/mean/training/M1" / ds / method / f"seed_{seed}.csv"
    if method in ("csfl_g", "msl"):
        method = "isodata"
    return ROOT / "training/M1" / ds / method / f"seed_{seed}.csv"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def export_json(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def prepare():
    from experiment.train import write_schedule_budget
    from msl.d2d.results import verify_manifest
    from msl.datasets.pipeline import read_true_modality
    verify_manifest(PROFILES / "manifest.json", SOURCE)
    server = json.loads((PROFILES / "measurements/server.json").read_text())
    files = [PROFILES / "manifest.json", PILOT / "prepare_manifest.json", PILOT / "run.json"]
    for ds in DATA:
        folder = SOURCE / ds
        for rel, key in [("dataset.pt", "dataset_sha256"), ("discovery/assignments.csv", "assignment_sha256")]:
            assert digest(folder / rel) == server[key][ds]
        truth = read_true_modality(folder / "formal_modality.csv")
        assert groups(ds) == canonicalize_groups({i: m for i, (m, _) in truth.items()})
        files.extend(sorted(p for p in folder.rglob("*") if p.is_file()))
        for seed in SEEDS:
            for method in ("random", "isodata"):
                src = PILOT / "training/M1" / ds / method / f"seed_{seed}.csv"
                dst = curve(ds, method, seed)
                validate_formal_csv(src)
                if dst.exists():
                    assert digest(dst) == digest(src)
                else:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, dst)
                if method == "isodata":
                    ablation = PILOT / "ablations/encoder/M1" / ds / "grouped/trainable" / src.name
                    assert read_csv(ablation) == read_csv(dst)
                files.append(src)
    write_schedule_budget(SOURCE, ROOT / "training/M1", DATA, ("random", "isodata"), 1)
    export_json(ROOT / "inputs.json", dict(
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        source=str(SOURCE), seeds=SEEDS, data=DATA, rounds=200, eval_every=10,
        thresholds=[0.75, 0.8, 0.85], shared_curves=["isodata", "csfl_g", "msl"],
        hashes={str(f): digest(f) for f in files}))
    print("Verified 18 reused curves, profile inputs, partitions and encoder files", len(files))


if __name__ == "__main__":
    prepare()
