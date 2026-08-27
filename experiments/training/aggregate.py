"""CLI for dataset-level Stage 3 aggregation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from MSL.training.aggregation import FORMAL_UNITS, aggregate_dataset_results
from MSL.training.config import FUSIONS


def main(argv=None):
    parser = argparse.ArgumentParser(description="Aggregate formal Stage 3 dataset results.", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=tuple(FORMAL_UNITS), help="Dataset name.")
    parser.add_argument("--clients-per-modality", required=True, type=int, help="Number of clients per physical modality.")
    parser.add_argument("--fusion", required=True, choices=FUSIONS, help="Fusion condition to aggregate.")
    parser.add_argument("--clients-per-round", type=int, default=8, help="Fixed client budget B per training round.")
    parser.add_argument("--results-root", default="results", help="Root directory containing Stage artifacts.")
    parser.add_argument("--experiment-name", help="Aggregate output leaf directory.")
    parser.add_argument("--condition", action="append", dest="conditions", help="Condition directory name. Can be repeated.")
    parser.add_argument("--allow-incomplete", action="store_true", help="Debug only: aggregate available units instead of failing on missing formal units.")
    args = parser.parse_args(argv)
    result = aggregate_dataset_results(
        dataset=args.dataset,
        clients_per_modality=args.clients_per_modality,
        fusion=args.fusion,
        clients_per_round=args.clients_per_round,
        results_root=args.results_root,
        conditions=args.conditions,
        experiment_name=args.experiment_name,
        allow_incomplete=args.allow_incomplete,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
