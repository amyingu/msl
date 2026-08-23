"""Active convergence CLI wrapper."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from MSL.training.convergence import main

compatibility_source = "src/MSL/training/convergence.py"


if __name__ == "__main__":
    main()
