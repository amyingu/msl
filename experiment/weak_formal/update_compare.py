"""Attainment-conditioned and matched-pair comparisons with MU-SplitFed."""
from collections import defaultdict
from statistics import mean

from experiment.weak_formal.time_accuracy import OUT, TARGET, DATA, curves, crossing, read_csv, write_csv
from experiment.weak_formal.update_report import ALL

NAMES={'one':'MSL (Ref-5)','warm20':'MSL (Warm-20)','five':'MSL (Five)','adaptive':'MSL (Adaptive)',
       'mu_splitfed':'MU-SplitFed'}


def main():
    groups=defaultdict(dict)
    for r in read_csv(OUT/'update_runs.csv'):
        groups[r['dataset'],r['mode']][r['fold'],r['seed']]=r
    for (ds,m,f,s),points in curves().items():
        if m=='mu_splitfed':
            groups[ds,m][f,s]=dict(first_s=crossing(points,TARGET[ds]),
                confirmed_s=crossing(points,TARGET[ds],2),final_acc=points[-1][1],
                at_target=int(points[-1][1]>=TARGET[ds]),seconds=points[-1][0])
    paired=[]
    lines=[r'\begin{tabular}{llrrrrrr}',r'\hline',
           r'Dataset & Method & Hits & First (s) & Confirmed & Final hits & Acc. (\%) & Time (s) \\',r'\hline']
    for ds,name in DATA.items():
        for m in (*ALL,'mu_splitfed'):
            group=groups[ds,m]
            hits=[float(r['first_s']) for r in group.values() if r['first_s']]
            stable=sum(bool(r['confirmed_s']) for r in group.values())
            final=sum(int(r['at_target']) for r in group.values())
            acc=mean(float(r['final_acc']) for r in group.values())
            seconds=mean(float(r['seconds']) for r in group.values())
            n=len(group)
            fmt=lambda count:f'{count}/{n}'
            lines.append(' & '.join([name if m=='one' else '',NAMES[m],fmt(len(hits)),
                f'{mean(hits):.1f}' if hits else '--',fmt(stable),fmt(final),f'{acc:.2f}',f'{seconds:.1f}'])+r' \\')
            if m=='mu_splitfed':
                continue
            for other in ('one','mu_splitfed'):
                if m==other:
                    continue
                ref=groups[ds,other]
                assert group.keys()==ref.keys()
                keys=[k for k in group if group[k]['first_s'] and ref[k]['first_s']]
                left=[float(group[k]['first_s']) for k in keys]
                right=[float(ref[k]['first_s']) for k in keys]
                paired.append(dict(dataset=ds,method=m,reference=other,n=n,both=len(keys),
                    only_method=sum(bool(group[k]['first_s']) and not ref[k]['first_s'] for k in group),
                    only_reference=sum(bool(ref[k]['first_s']) and not group[k]['first_s'] for k in group),
                    faster=sum(a<b for a,b in zip(left,right)),
                    mean_saved_s=mean(right)-mean(left) if keys else None,
                    saved_pct=100*(1-mean(left)/mean(right)) if keys else None))
        lines.append(r'\hline')
    write_csv(OUT/'update_paired.csv',paired)
    (OUT/'update_main.tex').write_text('\n'.join(lines+[r'\end{tabular}','']))


if __name__=='__main__':
    main()
