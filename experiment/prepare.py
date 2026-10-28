#!/usr/bin/env python3
"""Prepare fixed datasets, client pretraining, fingerprints, and discovery."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from msl.protocol import dataset_names
from msl.run import begin, finish, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=dataset_names(), action="append")
    parser.add_argument("--stage", choices=("data", "discovery", "all"), default="all")
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/formal"))
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    names = tuple(args.dataset or dataset_names())
    source = args.output_root / "preparation"
    manifest = begin(args.output_root, "prepare", vars(args))
    try:
        from msl.datasets.prepare import prepare
        from msl.discovery.pipeline import run_discovery

        if args.stage in ("data", "all"):
            prepare(source, names, device=args.device, data_root=args.data_root)
        if args.stage in ("discovery", "all"):
            missing = [name for name in names if not (source / name / "dataset.pt").is_file()]
            if missing:
                raise FileNotFoundError(f"run `python experiment/prepare.py --stage data` first; missing {missing}")
            run_discovery(source, names)
        finish(manifest, datasets=list(names), preparation=str(source))
        return 0
    except BaseException as exc:
        write_json(manifest, {**json.loads(manifest.read_text()), "status": "FAILED", "error": repr(exc)})
        raise


if __name__ == "__main__":
    raise SystemExit(main())
