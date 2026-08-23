# KMeans-SL 单次训练 wrapper，将 --k 映射到共享 training runner。
import argparse
import sys

from MSL.training.config import FORMAL_TRAINING_METHODS

SUPPORTED_K = (2, 3, 4, 5)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--k", type=int, choices=SUPPORTED_K, default=2)
    known, rest = parser.parse_known_args(argv)
    if "--method" in rest:
        raise SystemExit("kmeans_sl.py fixes method from --k; use experiments/training.py for explicit methods.")
    method = f"kmeans_{known.k}"
    if method not in FORMAL_TRAINING_METHODS:
        raise SystemExit(f"{method} is not an active formal method.")
    raise SystemExit("Phase 2 kmeans_sl.py is a compatibility skeleton; use experiments/MSL/train.py after Phase 2.")


if __name__ == "__main__":
    main()
