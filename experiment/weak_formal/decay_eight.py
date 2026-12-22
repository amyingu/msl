"""Matched comparison of server decay with the archived seven baselines."""
import argparse
from math import isclose
from pathlib import Path
from statistics import mean, stdev
from experiment.weak_formal.time_accuracy import (
    OUT, DATA, TARGET, METHODS, NAMES, curves, crossing, plot, read_csv, write_csv)
from experiment.weak_formal.update_report import replay

LABELS = {**NAMES, 'cycle': 'MSL (Warm-20 + decay)'}


def key(r):
    return r['dataset'], r['method'], r['fold'], r['seed']


def main(*, fixed=False, out=OUT):
    stem = 'fixed_eight' if fixed else 'decay_eight'
    series = curves()
    limits = {key(r): float(r['deadline']) for r in read_csv(OUT/'fast_shared_runs.csv')}
    f1 = {key(r): float(r['f1']) for r in read_csv(OUT/'eight_curves.csv') if r['round']=='200'}
    cases = {(ds,str(f),str(s)) for ds,n in zip(('pamap2','dsads','cremad'),(1,4,5))
             for f in range(n) for s in (101,202,303)}
    expected = {(d,m,f,s) for d,f,s in cases for m in METHODS}
    assert len(expected)==240 and expected==series.keys()==limits.keys()==f1.keys()
    if fixed:
        series = {k:p for k,p in series.items() if k[2]=='0'}
    seen = set()
    for r in read_csv(OUT/'decay_runs.csv'):
        if r['mode']!='decay':
            continue
        d,f,s = r['dataset'],r['fold'],r['seed']
        if fixed and f!='0':
            continue
        k = d,'cycle',f,s
        assert k not in seen
        seen.add(k)
        p,count,score,sha = replay(d,int(f),int(s),'decay',series[k])
        assert count==280 and sha==r['curve_sha'] and isclose(score,float(r['f1']))
        assert isclose(limits[k],float(r['deadline']))
        assert isclose(p[-1][1],float(r['final_acc']))
        assert isclose([a for t,a in p if t<=limits[k]][-1],float(r['budget_acc']))
        series[k],f1[k] = p,score
    assert len(seen)==(9 if fixed else 30)
    assert len(series)==len(seen)*len(METHODS)
    report(series, limits, f1, out, stem)


def report(series, limits, f1, out, stem):
    out.mkdir(parents=True, exist_ok=True)
    plot(series,names=LABELS,stem=stem,out=out)
    runs,summary,pairs = [],[],[]
    tex = [r'\begin{tabular}{llrrrrrr}',r'\hline',
           r'Dataset & Method & Hits & TTA (s) & Budget Acc. & Final Acc. & Macro-F1 & Total (s) \\',r'\hline']
    for ds,target in TARGET.items():
        for m in METHODS:
            for goal in (target,target-5,target+5):
                group = []
                both = []
                only_msl = only_ref = 0
                for (d,name,f,s),p in series.items():
                    if (d,name)!=(ds,m):
                        continue
                    k = d,m,f,s
                    limit = limits[k]
                    assert limit==limits[d,'cycle',f,s]
                    hit = crossing(p,goal)
                    ours = crossing(series[d,'cycle',f,s],goal)
                    if hit and ours:
                        both.append((ours,hit))
                    only_msl += bool(ours and not hit)
                    only_ref += bool(hit and not ours)
                    group.append(dict(dataset=d,method=m,fold=f,seed=s,target=goal,
                        first_s=hit,confirmed_s=crossing(p,goal,2),deadline=limit,
                        budget_acc=[a for t,a in p if t<=limit][-1],final_acc=p[-1][1],
                        f1=f1[k],total_s=p[-1][0],final_hit=int(p[-1][1]>=goal)))
                runs.extend(group)
                row = dict(dataset=ds,method=LABELS[m],target=goal,n=len(group))
                for field in ('first_s','confirmed_s','budget_acc','final_acc','f1','total_s'):
                    vals = [r[field] for r in group if r[field] is not None]
                    row[field+'_n'] = len(vals)
                    row[field] = mean(vals) if vals else None
                    row[field+'_sd'] = stdev(vals) if len(vals)>1 else None
                row['final_hits'] = sum(r['final_hit'] for r in group)
                summary.append(row)
                if m!='cycle':
                    pairs.append(dict(dataset=ds,method=LABELS[m],target=goal,both=len(both),
                        only_msl=only_msl,only_baseline=only_ref,
                        msl_faster=sum(a<b for a,b in both),
                        saved_pct=100*(1-sum(a for a,b in both)/sum(b for a,b in both)) if both else None))
                if goal==target:
                    cells = [DATA[ds],LABELS[m],f"{row['first_s_n']}/{row['n']}"]
                    cells += ['--' if row[x] is None else f'{row[x]:.2f}' for x in
                              ('first_s','budget_acc','final_acc','f1','total_s')]
                    print(*cells)
                    tex.append(' & '.join(cells)+r' \\')
        tex.append(r'\hline')
    assert len(runs)==3*len(series) and len(summary)==72 and len(pairs)==63
    for suffix,rows in [('runs',runs),('summary',summary),('paired',pairs)]:
        write_csv(out/f'{stem}_{suffix}.csv',rows)
    (out/f'{stem}.tex').write_text('\n'.join(tex+[r'\end{tabular}'])+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--fixed', action='store_true', help='Use only holdout 0 and seeds 101, 202, 303')
    parser.add_argument('--out',type=Path,default=OUT)
    args = parser.parse_args()
    main(fixed=args.fixed, out=args.out)
