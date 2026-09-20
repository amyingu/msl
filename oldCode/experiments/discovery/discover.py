"""Run one formal Stage 2 unknown-modality discovery method."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from MSL.discovery import FORMAL_METHODS
from MSL.discovery.stage2 import discover


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage 2 unknown-modality discovery.")
    parser.add_argument("--dataset", required=True, choices=["uci_har", "mhealth", "pamap2", "iemocap"])
    parser.add_argument("--clients-per-modality", required=True, type=int)
    parser.add_argument("--unit", required=True)
    parser.add_argument("--method", required=True, choices=list(FORMAL_METHODS))
    parser.add_argument("--results-root", default="results")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = discover(
        dataset=args.dataset,
        clients_per_modality=args.clients_per_modality,
        unit=args.unit,
        method=args.method,
        results_root=args.results_root,
    )
    print(f"Stage 2 discovery complete: output={out}")


if __name__ == "__main__":
    main()
