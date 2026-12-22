"""Eight complete systems and the matched round-robin, local execution control."""
from collections import defaultdict
from pathlib import Path
import json
from statistics import mean, stdev

from experiment.weak_formal.cluster_train import OUT, jobs, paths, read_csv, digest, verify
from experiment.weak_formal.compare import METHODS, PANELS, SEEDS, validate_formal_csv, write_csv
from experiment.weak_formal.figures import DATA, NAMES

LABELS = dict(zip(METHODS,NAMES))
LABELS.update(update_cluster='UpdateCluster-SL',stat_cluster='StatCluster-SL',rr_local='Fingerprint-RR')
ORDER = ('random','update_cluster','stat_cluster',*METHODS[1:],'rr_local')


def index(row):
    return row['dataset'],int(row['fold']),int(row['seed']),row['method']


def new_points(curve, timing, init):
    points=[]
    trace=read_csv(timing)
    assert len(trace)==200
    for r in validate_formal_csv(curve):
        t=int(r['round'])
        seconds=float(trace[t-1]['cumulative_s']) if t else init
        points.append((t,seconds,100*float(r['accuracy']),100*float(r['macro_f1'])))
    return points


def main():
    series=defaultdict(list)
    meta={}
    for r in read_csv(OUT/'curves.csv'):
        if r['method'] in METHODS:
            series[index(r)].append((int(r['round']),float(r['seconds']),float(r['accuracy']),float(r['f1'])))
            meta[index(r)]=dict(mb=float(r['mb']),coverage=None)
    sources={index(r):r for r in read_csv(OUT/'sources.csv')}
    times={index(r):r for r in read_csv(OUT/'cluster_timing.csv')}
    evidence=[]
    for ds,f,s,m,g,reuse,path in jobs():
        key=ds,f,s,m
        t=times[key]
        assert t['world']==sources[ds,f,s,'cycle']['world'] and int(t['reuse'])==reuse
        assert digest(Path(t['timing']))==t['timing_sha']
        if reuse:
            assert digest(path)==sources[ds,f,s,'csfl_g']['sha256']
        else:
            verify(path,g)
        series[key]=new_points(path,Path(t['timing']),float(t['init_s']))
        meta[key]=dict(mb=float(t['mb']),coverage=float(t['coverage']))
        evidence.append(dict(dataset=ds,fold=f,seed=s,method=m,curve=str(path),sha256=digest(path),
                             origin='archived' if reuse else json.loads(path.with_suffix('.json').read_text())['device']))
    runs=[]
    for ds,n in PANELS.items():
        for f in range(n):
            for s in SEEDS:
                reference=paths(ds,f)[0]/'timing'/ds/str(s)/'isodata.csv'
                trace=read_csv(reference)
                rr=ds,f,s,'rr_local'
                src=sources[ds,f,s,'csfl_g']
                series[rr]=new_points(Path(src['curve']),reference,
                    float(trace[0]['cumulative_s'])-float(trace[0]['round_s']))
                meta[rr]=dict(mb=float(trace[-1]['cumulative_bytes'])/1e6,
                              coverage=100*mean(int(r['coverage']) for r in trace))
                deadline=min(series[ds,f,s,m][-1][1] for m in ORDER[:-1])
                for m in ORDER:
                    key=ds,f,s,m
                    points=series[key]
                    assert [p[0] for p in points]==list(range(0,201,10))
                    checkpoint=[p for p in points if p[1]<=deadline][-1]
                    _,sec,acc,f1=points[-1]
                    runs.append(dict(dataset=ds,fold=f,seed=s,method=m,seconds=sec,accuracy=acc,f1=f1,
                        deadline=deadline,budget_round=checkpoint[0],budget_acc=checkpoint[2],**meta[key]))
    assert len(runs)==270 and len(evidence)==60
    write_csv(OUT/'cluster_sources.csv',evidence)
    write_csv(OUT/'eight_runs.csv',runs)
    write_csv(OUT/'eight_curves.csv',[
        dict(dataset=ds,fold=f,seed=s,method=m,round=t,seconds=sec,accuracy=acc,f1=f1)
        for (ds,f,s,m),values in series.items() if m in METHODS or m in ('update_cluster','stat_cluster')
        for t,sec,acc,f1 in values])
    summary=[]
    lines=[r'\begin{tabular}{llrrrrr}',r'\hline',
           r'Dataset & Method & Acc. (\%) & Macro-F1 (\%) & Time (s) & GB & Budget acc. (\%) \\',r'\hline']
    for ds,n in PANELS.items():
        for m in ORDER:
            rows=[r for r in runs if r['dataset']==ds and r['method']==m]
            assert len(rows)==3*n
            values={k:mean(r[k] for r in rows) for k in ('accuracy','f1','seconds','mb','budget_acc')}
            sd=stdev([r['accuracy'] for r in rows] if n==1 else
                     [mean(r['accuracy'] for r in rows if r['fold']==f) for f in range(n)])
            coverage=mean(r['coverage'] for r in rows) if rows[0]['coverage'] is not None else None
            summary.append(dict(dataset=ds,method=m,n=len(rows),accuracy_sd=sd,coverage=coverage,**values))
            if m=='rr_local':
                continue
            label=DATA[ds] if m=='random' else ''
            cells=[label,LABELS[m],f"{values['accuracy']:.2f} $\\pm$ {sd:.2f}",f"{values['f1']:.2f}",
                   f"{values['seconds']:.2f}",f"{values['mb']/1000:.3f}",f"{values['budget_acc']:.2f}"]
            lines.append(' & '.join(cells)+r' \\')
        lines.append(r'\hline')
    write_csv(OUT/'eight_summary.csv',summary)
    (OUT/'eight.tex').write_text('\n'.join(lines+[r'\end{tabular}','']))


if __name__=='__main__':
    main()
