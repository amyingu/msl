"""Paired evidence for reference-only startup and adaptive cycle order."""
import argparse
from collections import defaultdict
from statistics import mean
from time import process_time

from experiment.order.plan import inputs, load, verify_rounds
from experiment.submission.sensitivity import choose,costs
from experiment.submission.timing import flow
from experiment.weak_formal.fast_train import (ROOT, PANELS, CYCLE, Feedback, selection, paths,
    validate_formal_csv, read_csv, write_csv, digest)
from experiment.weak_formal.discovery import OUT, SEEDS

MODES=('base','ref5','short','feedback','ref5_feedback')


def startup(ds,f,s,info,world,epochs, *, root=ROOT):
    src=paths(ds,f)[1]/ds
    base=root/ds/str(f)
    params=load(base/'client.json')
    assert digest(src/'partition.json')==params['partition']
    r=next(r for r in read_csv(base/'discovery.csv') if int(r['seed'])==s)
    import json
    groups=json.loads(r['groups'])
    assert groups==info['groups']
    discovery=float(r['server_s'])+max(c/world.frequency_hz[k] for k,c in params['cycles'].items())
    refs=[min(k for k in groups if groups[k]==g) for g in set(groups.values())]
    profile=load(paths(ds,f)[0]/'calibration'/f'{ds}.json')
    models={r['client_id']:profile['clients'][r['true_modality_name']] for r in read_csv(src/'formal_modality.csv')}
    count={c['client_id']:len(c['sample_indices']) for c in load(src/'partition.json')['clients']}
    def pretrain(c):
        return epochs*count[c]/64*models[c]['pretrain']['cycles']/world.frequency_hz[c]
    # Same client masks, fingerprint width and reference transfers as base.
    # Add a one-byte train/don't-train flag after discovery.
    signal=max(flow(world,1,dict.fromkeys(groups,1),'downlink').values())
    return discovery+info['init_network_s']+signal+max(map(pretrain,refs)),len(groups)


def adaptive(events,archive,info,stages,world):
    verify_rounds(events,info['groups'])
    policy=Feedback([tuple(r['selected'].split()) for r in archive],archive,True)
    batches=dict.fromkeys(stages,64)
    rows=[]
    for i,(event,original) in enumerate(zip(events,archive,strict=True),1):
        ids=event['selected'].split()
        assert tuple(ids)==policy.select(i)
        policy.observe(i,ids,float(event['loss']),[float(event['grad'])]*len(ids))
        start=process_time()
        plan=choose('msl',ids,stages,batches,world,i)
        search=process_time()-start
        net,d2d=costs(ids,plan,stages,batches,world,i)
        coord=max(flow(world,i,dict.fromkeys(ids,8*64),'downlink').values())
        duration=sum(float(original[k]) for k in ('select_s','server_s','sync_s'))+float(event['feedback_s'])+search+net+coord
        volume=sum(float(original[k]) for k in ('up_bytes','down_bytes'))+d2d
        rows.append(dict(round=i,selected=event['selected'],round_s=duration,total_bytes=volume,
                         d2d_bytes=d2d,search_s=search,device_network_s=net,coordinate_s=coord))
    return rows


def panel(ds,f,s,baseline,modes):
    info,stages,world,_=inputs(ds,f,s)
    folder=CYCLE/ds/f'fold_{f}'/f'seed_{s}'/'cycle'
    selected,_=selection(folder,ds,f,s,'cycle',info['groups'])
    archived=read_csv(folder/'rounds.csv')
    trace=[dict(round_s=float(r['round_s']),total_bytes=sum(float(r[k]) for k in
           ('up_bytes','down_bytes','d2d_bytes'))) for r in archived]
    base=ROOT/ds/str(f)/str(s)
    deadline=float(baseline['deadline'])
    out=[]
    for mode in modes:
        name={'ref5':'base','ref5_feedback':'feedback'}.get(mode,mode)
        dest=folder if name=='base' else base/name
        curve=dest/'curve.csv'
        if name!='base':
            stamp=load(dest/'run.json')
            assert digest(curve)==stamp['sha'] and digest(dest/'events.csv')==stamp['trace']
            events=read_csv(dest/'events.csv')
            if name=='short':
                assert [r['selected'] for r in events]==[' '.join(t) for t in selected]
            else:
                assert [r['selected'] for r in events[:10]]==[r['selected'] for r in archived[:10]]
        if name in ('feedback','both'):
            if mode!='ref5_feedback':
                dynamic=adaptive(events,archived,info,stages,world)
                write_csv(dest/'timing.csv',dynamic)
            rounds=dynamic
        else:
            rounds=trace
        init,extra=(info['init_s'],0) if mode in ('base','feedback') else startup(
            ds,f,s,info,world,2 if mode in ('short','both') else 5)
        times=[init]
        volume=info['init_up']+info['init_down']+extra
        for row in rounds:
            times.append(times[-1]+row['round_s'])
            volume+=row['total_bytes']
        points=validate_formal_csv(curve)
        if mode=='base':
            assert abs(times[-1]-float(baseline['seconds']))<1e-6
            assert abs(100*float(points[-1]['accuracy'])-float(baseline['accuracy']))<1e-6
        if name=='feedback':
            assert points[:2]==validate_formal_csv(folder/'curve.csv')[:2]
        budget=[p for p in points if times[int(p['round'])]<=deadline][-1]
        threshold=70 if ds=='cremad' else 80
        hit=next((times[int(p['round'])] for p in points if 100*float(p['accuracy'])>=threshold),None)
        record=dict(dataset=ds,fold=f,seed=s,mode=mode,init_s=init,seconds=times[-1],mb=volume/1e6,
                    accuracy=100*float(points[-1]['accuracy']),f1=100*float(points[-1]['macro_f1']),
                    last5=mean(100*float(p['accuracy']) for p in points[-5:]),deadline=deadline,
                    budget_acc=100*float(budget['accuracy']),budget_round=int(budget['round']),
                    hit_s=hit,curve=str(curve),sha256=digest(curve))
        out.append(record)
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--both',action='store_true')
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--startup-only',action='store_true')
    args=p.parse_args()
    modes=MODES+(('both',) if args.both else ())
    if args.startup_only:
        modes=('base','ref5')
    originals={(r['dataset'],int(r['fold']),int(r['seed'])):r for r in read_csv(OUT/'eight_runs.csv')
               if r['method']=='cycle'}
    groups=defaultdict(list)
    rows=[]
    for (ds,f,s),original in originals.items():
        if args.pilot and not (ROOT/ds/str(f)/str(s)/'feedback/run.json').exists():
            continue
        case=panel(ds,f,s,original,modes)
        for row in case:
            row['gain_pp']=row['accuracy']-case[0]['accuracy']
            row['saved_s']=case[0]['seconds']-row['seconds']
            groups[ds,row['mode']].append(row)
        rows.extend(case)
    summary=[]
    for (ds,m),group in groups.items():
        hits=[r['hit_s'] for r in group if r['hit_s'] is not None]
        fields=('init_s','seconds','mb','accuracy','f1','last5','budget_acc','budget_round','gain_pp','saved_s')
        summary.append(dict(dataset=ds,mode=m,n=len(group),**{k:mean(r[k] for r in group) for k in fields},
                     hits=len(hits),hit_s=mean(hits) if hits else None,wins=sum(r['gain_pp']>0 for r in group),
                     ties=sum(r['gain_pp']==0 for r in group)))
    folder=ROOT if args.pilot or args.startup_only else OUT
    if not args.pilot:
        assert len(rows)==sum(PANELS.values())*len(SEEDS)*len(modes)
    write_csv(folder/'fast_runs.csv',rows)
    write_csv(folder/'fast_summary.csv',summary)


if __name__=='__main__':
    main()
