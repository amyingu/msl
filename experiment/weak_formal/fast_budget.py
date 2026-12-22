"""Recompute a common deadline after replacing the original MSL by ref5."""
from collections import defaultdict
from statistics import mean
from experiment.weak_formal.discovery import OUT, read_csv, write_csv
from experiment.weak_formal.cluster_report import ORDER


def compare(runs):
    curves=defaultdict(list)
    for r in read_csv(OUT/'eight_curves.csv'):
        curves[r['dataset'],r['fold'],r['seed'],r['method']].append(
            (int(r['round']),float(r['seconds']),float(r['accuracy'])))
    records=[]
    for r in runs:
        if r['mode']!='ref5':
            continue
        ds,f,s=(r[k] for k in ('dataset','fold','seed'))
        shift=float(r['saved_s'])
        panel={m:curves[ds,f,s,m] for m in ORDER[:-1]}
        panel['ref5']=[(k,t-shift,acc) for k,t,acc in panel['cycle']]
        assert abs(panel['ref5'][-1][1]-float(r['seconds']))<1e-6
        deadline=min(points[-1][1] for m,points in panel.items() if m!='cycle')
        for m,points in panel.items():
            use=[p for p in points if p[1]<=deadline]
            records.append(dict(dataset=ds,fold=f,seed=s,method=m,deadline=deadline,
                ready=int(bool(use)),round=use[-1][0] if use else None,accuracy=use[-1][2] if use else None,
                finish=points[-1][1]))
    assert len(records)==270
    summary=[]
    for ds,m in sorted(set((r['dataset'],r['method']) for r in records)):
        data=[r for r in records if r['dataset']==ds and r['method']==m]
        ready=[r for r in data if r['ready']]
        summary.append(dict(dataset=ds,method=m,n=len(data),ready=len(ready),
            accuracy=mean(r['accuracy'] for r in ready) if len(ready)==len(data) else None,
            finish=mean(r['finish'] for r in data),first=sum(r['finish']==r['deadline'] for r in data)))
    return records,summary


if __name__=='__main__':
    runs,summary=compare(read_csv(OUT/'fast_runs.csv'))
    write_csv(OUT/'fast_budget.csv',runs)
    write_csv(OUT/'fast_budget_summary.csv',summary)
