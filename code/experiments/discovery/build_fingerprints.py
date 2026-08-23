"""Thin active runner for formal discovery fingerprints."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from MSL.discovery.config import FORMAL_FINGERPRINT_NAME
from MSL.discovery.fingerprints import build_formal_client_fingerprint, class_centroid_distance, fingerprint_dim
from MSL.partition.results import discovery_fingerprint_root

compatibility_source = None


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Build formal discovery fingerprints.")
    parser.add_argument("--dataset", choices=["uci_har", "mhealth", "pamap2", "iemocap"])
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def output_root_for_dataset(dataset: str, results_root: str | Path = "results") -> Path:
    return discovery_fingerprint_root(dataset, results_root)


def main(argv=None):
    args = parse_args(argv)
    if args.dry_run:
        return {
            "status": "dry_run_passed",
            "fingerprint": FORMAL_FINGERPRINT_NAME,
            "output_root": None if args.dataset is None else str(output_root_for_dataset(args.dataset, args.results_root)),
        }
    raise SystemExit("Phase 2 build_fingerprints.py is a thin runner skeleton; fingerprint generation is not run in cleanup.")


if __name__ == "__main__":
    main()
