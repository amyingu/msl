"""Evaluate server-only cosine decay after twenty rounds of five updates."""
import argparse

from experiment.weak_formal import update_plot, update_report
from experiment.weak_formal.warm10 import compare, verify_and_pack

MODES = ('one', 'warm20', 'decay')
LABELS = ['Ref-5 (one step)', 'Warm-20', 'Warm-20 + server decay', 'MU-SplitFed']


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    update_report.main(args.pilot, modes=MODES, stem='decay')
    if not args.pilot:
        compare('decay')
        update_plot.main(modes=MODES, labels=LABELS, stem='decay')
        verify_and_pack('decay', prefix=20, steps=280)
