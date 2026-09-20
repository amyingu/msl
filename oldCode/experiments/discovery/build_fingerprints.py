"""Build Stage 2 class-centroid-distance fingerprints."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from MSL.discovery.stage2 import build_fingerprints


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Stage 2 unknown-modality discovery fingerprints.")
    parser.add_argument("--dataset", required=True, choices=["uci_har", "mhealth", "pamap2", "iemocap"])
    parser.add_argument("--clients-per-modality", required=True, type=int)
    parser.add_argument("--unit", required=True)
    parser.add_argument("--results-root", default="results")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = build_fingerprints(
        dataset=args.dataset,
        clients_per_modality=args.clients_per_modality,
        unit=args.unit,
        results_root=args.results_root,
    )
    print(f"Stage 2 fingerprints complete: output={out}")


if __name__ == "__main__":
    main()
