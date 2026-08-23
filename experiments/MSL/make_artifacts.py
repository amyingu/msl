"""Pure reader skeleton for MSL paper/training artifacts."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from MSL.training.config import FORMAL_TRAINING_METHODS
from MSL.partition.results import paper_root, training_leaf_root

compatibility_source = None


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Read training results and prepare paper artifacts.")
    parser.add_argument("--datasets", nargs="+", default=["uci_har", "mhealth", "pamap2", "iemocap"])
    parser.add_argument("--population-setting", default="formal")
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def formal_training_paths(datasets, population_setting="formal", results_root="results") -> list[Path]:
    paths = []
    population = population_setting if str(population_setting).startswith("clients_per_modality_") else "clients_per_modality_10"
    for dataset in datasets:
        for method in FORMAL_TRAINING_METHODS:
            paths.append(training_leaf_root(dataset, population, method, "fold_00", "seed_42", results_root))
    paths.append(paper_root(results_root) / "training")
    return paths


def main(argv=None):
    args = parse_args(argv)
    paths = formal_training_paths(args.datasets, args.population_setting, args.results_root)
    if args.dry_run:
        return {"status": "dry_run_passed", "paths": [str(path) for path in paths]}
    raise SystemExit("Phase 2 make_artifacts.py is a pure reader skeleton; artifact regeneration is not run in cleanup.")


if __name__ == "__main__":
    main()
