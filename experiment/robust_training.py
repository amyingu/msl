"""Downstream feasibility check on the existing dir1 / seed 42 missing-class partitions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiment.submission.common import DATA, ROOT, SOURCE, export_json, write_csv
from experiment.train import write_schedule_budget
from msl.discovery.pipeline import run_robust_discovery
from msl.evaluation.csv import validate_formal_csv
from msl.split_learning.runner import train_formal


def prepare_split(dest, ds, device):
    source = SOURCE / ds
    folder = dest / "preparation" / ds
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("formal_modality.csv", "dataset.pt"):
        if not (folder / name).exists():
            (folder / name).symlink_to((source / name).resolve())
        if not (folder / name).samefile(source / name):
            raise ValueError("unexpected data source")
    saved = json.loads((ROOT / "discovery_stress" / ds / "dir1_42.json").read_text())
    partition = json.loads((source / "partition.json").read_text())
    for client, ids in zip(partition["clients"], saved["samples"], strict=True):
        client["sample_indices"] = ids
    partition["scenario"] = "dir1"
    path = folder / "partition.json"
    if path.exists() and json.loads(path.read_text()) != partition:
        raise ValueError("different split already present")
    export_json(path, partition)
    run_robust_discovery(folder.parent, (ds,), device=device)
    return saved["config"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/optimized-v1/dir1_42"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    dest = args.output_root
    training = dest / "training/M1"
    rows = []
    for dataset in DATA:
        cfg = prepare_split(dest, dataset, args.device)
        print(dataset, "prepared", flush=True)
        write_schedule_budget(dest / "preparation", training, (dataset,), ("msl_robust",), 1)
        path = train_formal(dataset, "msl_robust", 101, dest / "preparation", training, args.device)
        audit = json.loads(path.with_suffix(".json").read_text())
        metrics = validate_formal_csv(path)
        rows.append(dict(dataset=dataset, partition_seed=42, train_seed=101, clients=cfg["clients"],
                         missing_clients=cfg["clients"] - cfg["valid_clients"], predicted_k=audit["budget"],
                         skipped=sum(e["skipped_no_common_labels"] for e in audit["rounds"]),
                         accuracy=100 * float(metrics[-1]["accuracy"]), macro_f1=100 * float(metrics[-1]["macro_f1"])))
        write_csv(dest / "summary.csv", rows)
        print(rows[-1], flush=True)


if __name__ == "__main__":
    main()
