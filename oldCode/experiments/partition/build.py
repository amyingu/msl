"""数据划分命令入口。"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from MSL.partition.build_partition import build_partition


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Build one dataset partition unit.")
    parser.add_argument("--dataset", required=True, choices=["uci_har", "mhealth", "pamap2", "iemocap"])
    parser.add_argument("--clients-per-modality", required=True, type=int)
    parser.add_argument("--unit", required=True)
    parser.add_argument("--results-root", default="results")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    result = build_partition(
        args.dataset,
        args.clients_per_modality,
        args.unit,
        args.results_root,
        ROOT,
    )
    print(f"Partition complete: output={result['output_dir']}")
    return result


if __name__ == "__main__":
    main()
