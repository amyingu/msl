"""Summarize paired effects by split to keep seed and fold variation separate."""
from collections import defaultdict
from statistics import mean, median

from experiment.weak_formal.discovery import OUT, read_csv, write_csv


def main():
    rows=read_csv(OUT/'fast_runs.csv')
    groups=defaultdict(list)
    for r in rows:
        groups[r['dataset'],r['fold'],r['mode']].append(r)
    folds=[]
    for (ds,f,mode),g in groups.items():
        assert len(g)==3
        folds.append(dict(dataset=ds,fold=f,mode=mode,**{
            k:mean(float(x[k]) for x in g) for k in
            ('accuracy','last5','gain_pp','seconds','saved_s','budget_acc','f1')}))
    write_csv(OUT/'fast_folds.csv',folds)
    effects=[]
    for ds,m in sorted(set((r['dataset'],r['mode']) for r in rows)):
        sub=[r for r in rows if r['dataset']==ds and r['mode']==m]
        seconds=[float(r['saved_s']) for r in sub]
        gain=[float(r['gain_pp']) for r in sub]
        paired=[r for r in folds if r['dataset']==ds and r['mode']==m]
        effects.append(dict(dataset=ds,mode=m,n=len(sub),median_saved_s=median(seconds),
            time_wins=sum(v>1e-6 for v in seconds),worst_saved_s=min(seconds),best_saved_s=max(seconds),
            median_pp=median(gain),worst_pp=min(gain),best_pp=max(gain),folds=len(paired),
            fold_wins=sum(r['gain_pp']>0 for r in paired)))
    write_csv(OUT/'fast_pairs.csv',effects)


if __name__=='__main__':
    main()
