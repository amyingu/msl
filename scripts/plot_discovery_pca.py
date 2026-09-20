#!/usr/bin/env python3
"""Offline PCA figures from existing outputs/. Does not start or stop training."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from msl.discovery.visualization import plot_output_root
from msl.protocol import dataset_names


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="all", choices=["all", *dataset_names()])
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    written = plot_output_root(args.output_root, args.dataset)
    if not written:
        raise SystemExit("no fingerprints found")
    for dataset, paths in written.items():
        print(dataset, flush=True)
        for key, path in paths.items():
            print(f"  {key}: {path}", flush=True)


if __name__ == "__main__":
    main()
