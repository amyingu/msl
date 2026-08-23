# RandomSL 单次训练 wrapper，固定使用随机客户端选择策略。
import sys

from MSL.training.config import FORMAL_TRAINING_METHODS

DEFAULT_METHOD = "randomsl"


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--method" in argv:
        raise SystemExit("random_sl.py fixes method=randomsl; use experiments/training.py for explicit methods.")
    if DEFAULT_METHOD not in FORMAL_TRAINING_METHODS:
        raise SystemExit("randomsl is not an active formal method.")
    raise SystemExit("Phase 2 random_sl.py is a compatibility skeleton; use experiments/MSL/train.py after Phase 2.")


if __name__ == "__main__":
    main()
