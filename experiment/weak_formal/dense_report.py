"""Verify GPU outputs and report both clocks without retraining or interpolation."""
import argparse
import json
from collections import defaultdict
from statistics import mean, stdev
from experiment.weak_formal import budget as b
from experiment.weak_formal.clocks import rebase
from experiment.weak_formal.compare_clocks import paired_tables
from experiment.weak_formal.dense_train import ROOT
from experiment.weak_formal.retrain import digest, validate_formal_csv

DEST = b.OUT/'dense_clocks'


def collect():
    rows,audit = [],[]
    for k in b.archived(b.NAMES,False):
        d,m,f,s = k
        folder = ROOT/d/f/m/s
        stamp = json.loads((folder/'complete.json').read_text())
        path = folder/'curve.csv'
        if stamp['device']!='cuda' or digest(path)!=stamp['sha256']:
            raise ValueError(f'Unverified training: {k}')
        curve = validate_formal_csv(path,200,1)
        checkpoints = b.read_csv(folder/'checkpoints.csv')
        for r,c in zip(checkpoints,curve,strict=True):
            assert int(r['round'])==int(c['round'])
            assert float(r['accuracy'])==100*float(c['accuracy'])
            rows.append(dict(**r,macro_f1=c['macro_f1'],weighted_f1=c['weighted_f1']))
        audit.append(dict(dataset=d,method=m,seed=s,backend=stamp['method'],device=stamp['device'],sha256=stamp['sha256']))
    b.write_csv(DEST/'checkpoints.csv',rows)
    b.write_csv(DEST/'sources.csv',audit)


def load():
    raw = b.archived(b.NAMES,False)
    reference,startups = rebase(raw,'end-to-end')
    dense = defaultdict(list)
    for r in b.read_csv(DEST/'checkpoints.csv'):
        k = tuple(r[x] for x in ('dataset','method','fold','seed'))
        t,a = float(r['seconds']),float(r['accuracy'])
        if int(r['round'])!=len(dense[k]) or not 0<=a<=100 or (dense[k] and t<=dense[k][-1][0]):
            raise ValueError(f'Invalid checkpoint {k}')
        dense[k].append((t,a))
    assert set(raw)==set(dense)
    audits = []
    for k,p in dense.items():
        assert len(p)==201 and [t for t,_ in p[::10]]==[t for t,_ in reference[k]]
        delta = [abs(a-b0) for (_,a),(_,b0) in zip(p[::10],raw[k],strict=True)]
        audits.append(dict(dataset=k[0],method=k[1],seed=k[3],matched=sum(x<1e-9 for x in delta),
                           max_delta_pp=max(delta)))
    b.write_csv(DEST/'validation.csv',audits)
    return {'training':rebase(dense,'training')[0],'end-to-end':dense},startups


def target_ranks():
    rows = b.read_csv(DEST/'paired_200.csv')
    scores = []
    for d in b.NAMES:
        for t in b.DEFAULTS[d]:
            group = [r for r in rows if r['dataset']==d and int(r['target'])==t]
            ours, = [r for r in group if r['method']==b.LABELS['cycle']]
            others = [r for r in group if r!=ours and int(r['hits'])==3]
            for c in ('training','end-to-end'):
                best = min(others,key=lambda r:float(r[c])) if others else None
                comparable = int(ours['hits'])==3 and best is not None
                scores.append(dict(dataset=d,target=t,clock=c,msl_hits=ours['hits'],
                    msl_s=ours[c],eligible_baselines=len(others),
                    best=best['method'] if best else None,best_s=best[c] if best else None,
                    faster=int(float(ours[c])<float(best[c])) if comparable else None))
    b.write_csv(DEST/'ranks.csv',scores)


def report():
    clocks,startups = load()
    b.write_csv(DEST/'startup.csv',startups)
    paired_tables(DEST,clocks,1)
    target_ranks()
    for clock,series in clocks.items():
        root = DEST/clock
        limits = b.deadlines('auto',series)
        trimmed,results,hits = {},[],[]
        for k,p in series.items():
            d,m,f,s = k
            ids = dict(dataset=d,method=m,fold=f,seed=s)
            end = limits[d]
            trimmed[k] = [(t,a) for t,a in p if t<=end]
            t,a = trimmed[k][-1]
            results.append(dict(**ids,round=len(trimmed[k])-1,seconds=t,accuracy=a,
                                budget_s=end,unused_s=end-t))
            for target in b.DEFAULTS[d]:
                idx = next((i for i,(_,acc) in enumerate(trimmed[k]) if acc>=target),None)
                t0,a0 = (None,None) if idx is None else p[idx]
                hits.append(dict(**ids,target=target,reached=int(idx is not None),
                                 first_round=idx,first_s=t0,first_acc=a0))
        b.summarize(root,results,hits)
        b.plot(root,trimmed,limits,clock)
    final = []
    for d in b.NAMES:
        for m in b.METHODS:
            p = [curve for k,curve in clocks['training'].items() if k[:2]==(d,m)]
            values = [c[-1][1] for c in p]
            final.append(dict(dataset=d,method=b.LABELS[m],accuracy=mean(values),sd=stdev(values),
                              mean_training_s=mean(c[-1][0] for c in p)))
    b.write_csv(DEST/'final200.csv',final)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collect',action='store_true',help='Read verified local GPU curves first')
    if parser.parse_args().collect:
        collect()
    report()
