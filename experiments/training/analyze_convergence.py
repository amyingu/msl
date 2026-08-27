"""Thin CLI for Oracle-relative convergence analysis."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from MSL.training.convergence import analyze_curves, read_curve, write_analysis


def main(argv=None):
    parser = argparse.ArgumentParser(description="Analyze Stage 3 convergence curves.", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--curve", action="append", nargs=2, metavar=("METHOD", "CSV"), required=True, help="Method name and convergence.csv path. Can be repeated.")
    parser.add_argument("--oracle-final-metrics", required=True, help="Oracle metrics_final.json for the same unit.")
    parser.add_argument("--output-csv", required=True, help="CSV output path.")
    parser.add_argument("--output-json", required=True, help="JSON output path.")
    args = parser.parse_args(argv)
    oracle = json.loads(Path(args.oracle_final_metrics).read_text(encoding="utf-8"))
    rows = analyze_curves({method: read_curve(path) for method, path in args.curve}, float(oracle["macro_f1"]))
    write_analysis(rows, args.output_csv, args.output_json)


if __name__ == "__main__":
    main()
