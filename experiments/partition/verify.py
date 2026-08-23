"""Active partition invariant verification entrypoint."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from MSL.partition.protocol import DATASET_PROTOCOLS
from MSL.partition.utils import partition_result_root


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Verify partition artifact invariants.")
    parser.add_argument("--dataset", choices=list(DATASET_PROTOCOLS))
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.dry_run:
        return {
            "status": "dry_run_passed",
            "dataset": args.dataset,
            "partition_root": None if args.dataset is None else str(partition_result_root(args.dataset, args.results_root)),
        }
    raise SystemExit("Phase 2 partition verify skeleton does not inspect formal artifacts.")


if __name__ == "__main__":
    main()
