"""Train every fixed-split trajectory once, keeping all 201 test observations."""
import argparse
from pathlib import Path
from time import monotonic

from experiment.weak_formal import budget
from experiment.weak_formal.clocks import rebase
from experiment.weak_formal.retrain import train

ROOT = Path('outputs/dense-clocks')


def main(seed):
    raw = budget.archived(budget.NAMES,False)
    series,_ = rebase(raw,'end-to-end')
    clusters,plans = budget.training_inputs(raw)
    for d in ('cremad','pamap2','dsads','uci_har','kuhar','mhealth'):
        for m in ('cycle',)+tuple(x for x in budget.METHODS if x!='cycle'):
            key = d,m,'0',str(seed)
            times = budget.round_times(key,[t for t,_ in series[key]])
            tracker = budget.Tracker(key,times,budget.DEFAULTS[d],1)
            start = monotonic()
            train(key,ROOT,'cuda',200,clusters,plans,tracker)
            tracker.save(ROOT)
            delta = max(abs(r['accuracy']-a) for r,(_,a) in zip(tracker.rows[::10],raw[key],strict=True))
            print('DONE', *key, 'archive_max_pp',delta,'wall_s',round(monotonic()-start,2),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,choices=budget.SEEDS,required=True)
    main(parser.parse_args().seed)
