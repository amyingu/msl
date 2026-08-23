"""Active MSL evaluation entrypoint skeleton."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from MSL.training.config import FORMAL_TRAINING_METHODS

compatibility_source = None


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate trained MSL artifacts.")
    parser.add_argument("--method", choices=FORMAL_TRAINING_METHODS)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.dry_run:
        return {"status": "dry_run_passed", "method": args.method}
    raise SystemExit("Phase 2 evaluate.py is a normalized entrypoint skeleton; formal evaluation is not run in cleanup.")


if __name__ == "__main__":
    main()
