"""Prepare reusable PAMAP2 per-subject window caches."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from MSL.preprocessing.pamap2 import cache_root, prepare_pamap2


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Prepare PAMAP2 reusable subject caches.")
    parser.add_argument("--dataset-root", default="./local/datasets/PAMAP2")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    dataset_root = Path(args.dataset_root)
    if not dataset_root.is_absolute():
        dataset_root = ROOT / dataset_root
    output_root = cache_root(dataset_root)
    rows = prepare_pamap2(dataset_root)
    print(f"PAMAP2 preprocessing complete: output={output_root} subjects={len(rows)}")
    return rows


if __name__ == "__main__":
    main()
