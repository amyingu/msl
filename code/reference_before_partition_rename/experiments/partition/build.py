"""Final Stage-1 partition build entrypoint."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from MSL.partition.stage1 import build_stage1_partition


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Build a Stage-1 dataset partition unit.")
    parser.add_argument("--dataset", required=True, choices=["uci_har", "mhealth", "pamap2", "iemocap"])
    parser.add_argument("--clients-per-modality", required=True, type=int)
    parser.add_argument("--unit", required=True)
    parser.add_argument("--results-root", default="results")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    result = build_stage1_partition(
        args.dataset,
        args.clients_per_modality,
        args.unit,
        args.results_root,
        ROOT,
    )
    print(f"Stage-1 partition complete: output={result['output_dir']}")
    return result


if __name__ == "__main__":
    main()

