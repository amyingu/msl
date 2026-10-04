#!/usr/bin/env python3
"""Freeze Centralized-Weak-derived quality targets before formal experiments."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from msl.quality_targets import freeze_quality_targets


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-root", type=Path, default=Path("local/runs/scheduling/dynamic_cluster_slots")
    )
    args = parser.parse_args()
    print(f"wrote {freeze_quality_targets(args.run_root)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
