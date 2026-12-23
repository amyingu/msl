"""Replay measured 1/5-step server costs and evaluate every saved checkpoint."""
import argparse
import json
from math import isclose
from statistics import mean,median

from experiment.weak_formal.time_accuracy import OUT, TARGET, curves, crossing, read_csv, write_csv
from experiment.weak_formal.update_train import (initial_curve, ROOT, MODES, PANELS, CYCLE, SEEDS, Policy, activate,
    NUM_CLASSES, paths, digest, validate_formal_csv)

ALL=('one',*MODES)


def replay(ds,f,s,mode,base):
    directory=ROOT/ds/str(f)/str(s)/mode
    stamp=json.loads((directory/'run.json').read_text())
    assert [stamp[x] for x in ('dataset','fold','seed','mode')]==[ds,f,s,mode]
    for name in ('events','curve'):
        assert stamp[name+'_sha']==digest(directory/(name+'.csv'))
    folder=CYCLE/ds/f'fold_{f}'/f'seed_{s}'/'cycle'
    trace=read_csv(folder/'rounds.csv')
    profile=json.loads((paths(ds,f)[0]/'calibration'/f'{ds}.json').read_text())['server']
    single=profile['isodata']['seconds']
    multi=profile['mu_splitfed']['seconds']
    assert multi>single
    if ds not in ('pamap2','uci_har','mhealth'):
        activate(ds,f)
    policy=Policy(mode,NUM_CLASSES[ds])
    points=validate_formal_csv(directory/'curve.csv')
    assert points[0]==validate_formal_csv(initial_curve(ds,f,s,folder))[0]
    elapsed=base[0][0]
    result=[(elapsed,base[0][1])]
    count=0
    extra=0.
    for i,(event,row) in enumerate(zip(read_csv(directory/'events.csv'),trace,strict=True),1):
        assert i==int(event['round'])==int(row['round']) and event['selected']==row['selected']
        steps=policy.select(i)
        if mode == 'decay':
            assert isclose(float(event['server_scale']),policy.server_scale)
        assert steps==int(event['steps']) and isclose(float(row['server_s']),single)
        ids=event['selected'].split()
        policy.observe(i,ids,float(event['loss']),ids)
        count+=steps
        add=(multi-single if steps==5 else 0.)+float(event['select_s'])
        extra+=add
        elapsed+=float(row['round_s'])+add
        if i%10==0:
            result.append((elapsed,100*float(points[i//10]['accuracy'])))
    assert i==200 and isclose(elapsed,base[-1][0]+extra)
    return result,count,100*float(points[-1]['macro_f1']),stamp['curve_sha']


def delta(x,y):
    if x is None or y is None:
        return None
    return y-x


def main(pilot=False, *, modes=ALL, stem="update"):
    data=curves()
    originals={(r['dataset'],int(r['fold']),int(r['seed'])):r for r in read_csv(OUT/'fast_runs.csv')
               if r['mode']=='ref5'}
    deadlines={(r['dataset'],r['fold'],r['seed']):float(r['deadline'])
               for r in read_csv(OUT/'fast_shared_runs.csv') if r['method']=='cycle'}
    rows,checkpoints,sensitivity=[],[],[]
    for (ds,f,s),r in originals.items():
        if pilot and not all((ROOT/ds/str(f)/str(s)/m/'run.json').exists() for m in modes if m!='one'):
            continue
        original=data[ds,'cycle',str(f),str(s)]
        mu=data[ds,'mu_splitfed',str(f),str(s)]
        target=TARGET[ds]
        limit=deadlines[ds,str(f),str(s)]
        first=[]
        for mode in modes:
            if mode=='one':
                points,count,f1,sha=original,200,float(r['f1']),r['sha256']
            else:
                points,count,f1,sha=replay(ds,f,s,mode,original)
                first.append(points[1][1])
            keys=dict(dataset=ds,fold=f,seed=s,mode=mode)
            for j,(t,a) in enumerate(points):
                checkpoints.append(dict(**keys,round=j*10,seconds=t,accuracy=a))
            for goal in (target-5,target,target+5):
                sensitivity.append(dict(**keys,target=goal,hit_s=crossing(points,goal),confirmed_s=crossing(points,goal,2)))
            hit=crossing(points,target)
            before=crossing(original,target)
            mu_hit=crossing(mu,target)
            budget=[p for p in points if p[0]<=limit][-1]
            rows.append(dict(**keys,steps=count,first_s=hit,confirmed_s=crossing(points,target,2),
                     saved_first_s=delta(hit,before),saved_mu_s=delta(hit,mu_hit),
                     at_target=int(points[-1][1]>=target),
                     always_after=int(hit is not None and all(a>=target for t,a in points if t>=hit)),
                     final_acc=points[-1][1],gain_pp=points[-1][1]-original[-1][1],f1=f1,
                     last5=mean(p[1] for p in points[-5:]),deadline=limit,budget_acc=budget[1],
                     seconds=points[-1][0],extra_s=points[-1][0]-original[-1][0],mb=r['mb'],curve_sha=sha))
        assert len(set(first))==1,(ds,f,s,first)
    if not pilot:
        assert len(rows)==len(modes)*sum(PANELS.values())*len(SEEDS) and len(checkpoints)==21*len(rows)
    folder=ROOT if pilot else OUT
    summary=[]
    for ds in PANELS:
        for m in modes:
            values=[r for r in rows if r['dataset']==ds and r['mode']==m]
            if not values:
                continue
            result=dict(dataset=ds,mode=m,n=len(values),target=TARGET[ds])
            for k in ('first_s','confirmed_s','saved_first_s','saved_mu_s'):
                v=[r[k] for r in values if r[k] is not None]
                result[k+'_n']=len(v)
                result[k]=mean(v) if v else None
                if k=='first_s':
                    result['median_s']=median(v) if v else None
            for k in ('final_acc','gain_pp','f1','last5','budget_acc','seconds','extra_s','steps'):
                result[k]=mean(r[k] for r in values)
            result['at_target']=sum(r['at_target'] for r in values)
            result['always_after']=sum(r['always_after'] for r in values)
            result['wins']=sum(r['gain_pp']>0 for r in values)
            summary.append(result)
    if rows:
        for name,batch in [('summary',summary),('runs',rows),('curves',checkpoints),('targets',sensitivity)]:
            write_csv(folder/(stem+'_'+name+'.csv'),batch)
        for r in summary:
            print(r['dataset'],r['mode'],r['n'],r['first_s_n'],*(round(r[k] or 0,2) for k in
                ('first_s','final_acc','gain_pp','budget_acc','steps')))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--pilot',action='store_true')
    main(p.parse_args().pilot)
