#!/usr/bin/env python3
"""Prepare the frozen four-dataset holdouts and client partitions."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/scheduling/default.yaml")
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=("uci_har", "mhealth", "pamap2", "iemocap"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "raw")
    args = parser.parse_args()
    from msl.datasets.prepare import prepare
    from msl.protocol import dataset_names
    selected = tuple(args.datasets or dataset_names())
    run_root = prepare(args.results_root / "runs" / "scheduling", selected, device=args.device, data_root=args.data_root)
    print(f"DATA_PREPARATION_COMPLETED root={run_root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
