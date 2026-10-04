#!/usr/bin/env python3
"""Create an isolated dynamic-slot run tree that reuses frozen discovery artifacts."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from msl.protocol import DATASETS, FUSION_PROTOCOL, dataset_names

DEFAULT_SOURCE = Path("local/runs/scheduling")
DEFAULT_RUNS = DEFAULT_SOURCE / "dynamic_cluster_slots"
REUSED_ARTIFACTS = ("dataset.pt", "partition", "fingerprints", "discovery", "isodata_search")


def _link(source: Path, target: Path) -> None:
    source = source.resolve()
    if not source.exists():
        raise FileNotFoundError(source)
    if target.is_symlink():
        if target.resolve() != source:
            raise FileExistsError(f"existing link points elsewhere: {target}")
        return
    if target.exists():
        raise FileExistsError(f"refusing to replace existing path: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.symlink_to(os.path.relpath(source, target.parent), target_is_directory=source.is_dir())


def prepare(source_root: Path, run_root: Path) -> Path:
    source_root = source_root.resolve()
    run_root = run_root.resolve()
    if source_root == run_root:
        raise ValueError("dynamic run root must differ from the frozen source root")
    run_root.mkdir(parents=True, exist_ok=True)
    for dataset in dataset_names():
        unit = str(DATASETS[dataset]["unit"])
        source = source_root / dataset / unit
        target = run_root / dataset / unit
        for name in REUSED_ARTIFACTS:
            _link(source / name, target / name)
        _link(source / "centralized_paired" / "pretrained", target / "centralized_paired" / "pretrained")
    manifest = run_root / "DYNAMIC_SLOT_SOURCE.json"
    manifest.write_text(
        json.dumps(
            {
                "protocol": FUSION_PROTOCOL,
                "source_root": str(source_root),
                "run_root": str(run_root),
                "reused_artifacts": list(REUSED_ARTIFACTS),
                "centralized_pretraining": "reused",
                "created_at": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUNS)
    args = parser.parse_args()
    print(f"wrote {prepare(args.source_root, args.run_root)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
