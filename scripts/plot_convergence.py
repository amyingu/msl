#!/usr/bin/env python3
"""Draw paper-style convergence curves from completed neural runs. Does not start training."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from msl.convergence_plot import plot_output_root
from msl.protocol import dataset_names
from msl.report import summarize


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="all", choices=["all", *dataset_names()])
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--no-summarize", action="store_true")
    args = parser.parse_args()
    written = plot_output_root(args.output_root, args.dataset)
    for path in written:
        print(path, flush=True)
    if not args.no_summarize:
        summarize(args.output_root)
        print("updated REPORT.md", flush=True)


if __name__ == "__main__":
    main()
