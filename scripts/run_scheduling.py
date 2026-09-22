#!/usr/bin/env python3
"""Export the formal modality-discovery and scheduling results."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from msl.results.scheduling import export_all

DEFAULT_SOURCE = Path("local/runs/scheduling")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-root", type=Path, default=Path("output/scheduling"))
    args = parser.parse_args()
    export_all(args.source_root, args.output_root)


if __name__ == "__main__":
    main()
