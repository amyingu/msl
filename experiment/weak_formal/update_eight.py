"""Compare Warm-20 to the seven archived baselines without overwriting Ref-5."""
from collections import defaultdict
from statistics import mean
from experiment.weak_formal.time_accuracy import (OUT, TARGET, METHODS, NAMES, curves, crossing,
                                                  plot, read_csv, write_csv)


def main():
    data=curves()
    warm=defaultdict(list)
    for r in read_csv(OUT/'update_curves.csv'):
        if r['mode']=='warm20':
            warm[r['dataset'],'cycle',r['fold'],r['seed']].append((float(r['seconds']),float(r['accuracy'])))
    assert len(warm)==30 and all(len(p)==21 for p in warm.values())
    data.update(warm)
    names={**NAMES,'cycle':'MSL (Warm-20)'}
    plot(data,names=names,stem='update_eight')
    table=[]
    for ds,target in TARGET.items():
        for m in METHODS:
            group=[p for (d,k,_,_),p in data.items() if d==ds and k==m]
            hits=[h for p in group if (h:=crossing(p,target)) is not None]
            confirmed=[h for p in group if (h:=crossing(p,target,2)) is not None]
            table.append(dict(dataset=ds,method=names[m],target=target,n=len(group),
                hits=len(hits),mean_hit_s=mean(hits) if hits else None,
                confirmed=len(confirmed),mean_confirm_s=mean(confirmed) if confirmed else None,
                final_acc=mean(p[-1][1] for p in group),time_s=mean(p[-1][0] for p in group)))
    write_csv(OUT/'update_eight.csv',table)


if __name__=='__main__':
    main()
