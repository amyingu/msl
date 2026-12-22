"""Sensitivity to sharing the startup optimization with compatible baselines."""
from collections import defaultdict
from statistics import mean
from experiment.weak_formal.fast_report import OUT, ROOT, SEEDS, PANELS, inputs, load, paths, flow, read_csv, write_csv
from experiment.crema.timing import group_payloads
from types import SimpleNamespace


def stat_start(ds,f,s,world,t):
    root,source,_=paths(ds,f)
    panel=source/ds
    cfg=load(ROOT.parent/'weak-cluster'/'cost'/ds/str(f)/str(s)/'stat_cluster.json')
    g=cfg['groups']
    # Only clients that actually receive a compatible encoder can skip training.
    copies=group_payloads(SimpleNamespace(source=source,dataset=ds),g)['downloads']
    sizes={c['client_id']:len(c['sample_indices']) for c in load(panel/'partition.json')['clients']}
    profile=load(root/'calibration'/f'{ds}.json')
    models={r['client_id']:profile['clients'][r['true_modality_name']] for r in read_csv(panel/'formal_modality.csv')}
    pre=max(5*sizes[c]/64*models[c]['pretrain']['cycles']/world.frequency_hz[c] for c in g if c not in copies)
    signal=max(flow(world,1,dict.fromkeys(g,1),'downlink').values())
    return float(t['pretrain_s'])-pre-signal


def main(source=OUT):
    curves=defaultdict(lambda: defaultdict(list))
    for r in read_csv(OUT/'eight_curves.csv'):
        curves[r['dataset'],int(r['fold']),int(r['seed'])][r['method']].append(
            (int(r['round']),float(r['seconds']),float(r['accuracy'])))
    stat={(r['dataset'],int(r['fold']),int(r['seed'])):r for r in read_csv(OUT/'cluster_timing.csv')
          if r['method']=='stat_cluster'}
    summary=[]
    data=defaultdict(list)
    runs=[]
    for r in read_csv(source/'fast_runs.csv'):
        if r['mode']!='ref5':
            continue
        ds,f,s=r['dataset'],int(r['fold']),int(r['seed'])
        case=curves[ds,f,s]
        info,_,world,_=inputs(ds,f,s)
        shared=float(r['saved_s'])
        delta=dict(cycle=shared,csfl_g=shared,mu_splitfed=shared,
                   stat_cluster=stat_start(ds,f,s,world,stat[ds,f,s]))
        for m in ('cycle','csfl_g','mu_splitfed'):
            assert abs(case[m][0][1]-info['init_s'])<1e-6
        deadline=min(values[-1][1]-delta.get(m,0) for m,values in case.items())
        for m,values in case.items():
            shift=delta.get(m,0)
            valid=[p for p in values if p[1]-shift<=deadline]
            row=dict(dataset=ds,fold=f,seed=s,method=m,seconds=values[-1][1]-shift,delta=shift,
                     deadline=deadline,acc=valid[-1][2] if valid else None,
                     finished=int(values[-1][1]-shift==deadline))
            data[ds,m].append(row)
            runs.append(row)
    for (ds,m),group in data.items():
        ready=[r for r in group if r['acc'] is not None]
        summary.append(dict(dataset=ds,method=m,n=len(group),ready=len(ready),
                            first=sum(r['finished'] for r in group),seconds=mean(r['seconds'] for r in group),
                            budget_acc=mean(r['acc'] for r in ready) if len(ready)==len(group) else None))
    assert len(runs)==8*sum(PANELS.values())*len(SEEDS)
    write_csv(OUT/'fast_shared_runs.csv',runs)
    write_csv(OUT/'fast_shared.csv',summary)


if __name__=='__main__':
    main()
