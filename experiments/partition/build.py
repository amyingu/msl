"""Active partition build entrypoint."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from MSL.partition.clients import prepare_clients
from MSL.partition.utils import partition_result_root


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Build dataset partition artifacts.")
    parser.add_argument("--dataset", choices=["uci_har", "mhealth", "pamap2", "iemocap"])
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.dry_run:
        return {
            "status": "dry_run_passed",
            "dataset": args.dataset,
            "output_root": None if args.dataset is None else str(partition_result_root(args.dataset, args.results_root)),
            "builder": prepare_clients.__name__,
        }
    raise SystemExit("Phase 2 partition build skeleton does not run formal partition generation.")


if __name__ == "__main__":
    main()
