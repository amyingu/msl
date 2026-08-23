"""Pure reader for discovery paper/artifact aggregation."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from MSL.partition.results import DISCOVERY_METHODS, discovery_method_root, paper_root

compatibility_source = None


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Read discovery results and prepare artifacts.")
    parser.add_argument("--datasets", nargs="+", default=["uci_har", "mhealth", "pamap2", "iemocap"])
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def discovery_result_paths(datasets, results_root="results") -> list[Path]:
    return [discovery_method_root(dataset, method, results_root) for dataset in datasets for method in DISCOVERY_METHODS] + [
        paper_root(results_root) / "discovery"
    ]


def main(argv=None):
    args = parse_args(argv)
    paths = discovery_result_paths(args.datasets, args.results_root)
    if args.dry_run:
        return {"status": "dry_run_passed", "paths": [str(path) for path in paths]}
    raise SystemExit("Phase 2 make_artifacts.py is a pure reader skeleton; paper artifact regeneration is not run in cleanup.")


if __name__ == "__main__":
    main()
