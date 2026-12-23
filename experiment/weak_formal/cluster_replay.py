"""Simulate newly assigned groups under the same frozen worlds as MSL."""
from types import SimpleNamespace
from time import process_time
from math import ceil
from statistics import mean

from experiment.crema.timing import group_payloads
from experiment.order.plan import inputs, load, synchronization
from experiment.submission.common import write_csv
from experiment.submission.sensitivity import costs
from experiment.submission.timing import flow
from experiment.weak_formal.cluster_train import ROOT, OUT, jobs, paths, read_csv, digest
from msl.protocol import NUM_CLASSES
from msl.split_learning.scheduling import FixedBudgetGroupRoundRobinScheduler


def replay(job, *, assignments_file=None):
    ds,f,s,m,g,reuse,_=job
    root,source,_=paths(ds,f)
    info,stages,world,_=inputs(ds,f,s,assignments_file=assignments_file)
    data=load(ROOT/'cost'/ds/str(f)/str(s)/(m+'.json'))
    assert data['groups']==g
    payload=group_payloads(SimpleNamespace(source=source,dataset=ds),g)
    info['sync_bytes']=payload['sync']
    truth={r['client_id']:r['true_modality_name'] for r in read_csv(source/ds/'formal_modality.csv')}
    profile=load(root/'calibration'/f'{ds}.json')
    ref=[min(c for c in g if g[c]==k) for k in set(g.values())]
    upload={c:profile['clients'][truth[c]]['encoder_bytes'] for c in ref}
    features=dict.fromkeys(g,4*data['dim']+ceil(NUM_CLASSES[ds]/8))
    network=sum(max(flow(world,1,d,direction).values(),default=0) for d,direction in
                ((features,'uplink'),(upload,'uplink'),(payload['downloads'],'downlink')))
    local=max(v/world.frequency_hz[c] for c,v in data['cycles'].items())
    elapsed=init=info['pretrain_s']+local+network+data['server']
    total=init_bytes=sum(features.values())+sum(upload.values())+sum(payload['downloads'].values())
    budget=len(g)//10
    scheduler=FixedBudgetGroupRoundRobinScheduler(g,budget,s)
    old=read_csv(root/'timing'/ds/str(s)/'isodata.csv')
    batches=dict.fromkeys(g,64)
    trace=[]
    for i in range(1,201):
        start=process_time()
        ids=scheduler.sample_round()
        select=process_time()-start
        assert len(set(ids))==budget
        work,_=costs(ids,[],stages,batches,world,i)
        sync,amount=synchronization(info,world,i)
        coord=max(flow(world,i,dict.fromkeys(ids,512),'downlink').values())
        duration=work+sync+coord+info['server_s']+select
        up=amount+sum(stages[c][-1].activation_bytes*64 for c in ids)
        down=amount+sum((stages[c][-1].gradient_bytes+8)*64 for c in ids)
        total+=up+down
        elapsed+=duration
        if reuse:
            r=old[i-1]
            assert ids==r['selected'].split() and abs(duration-select-float(r['round_s'])+float(r['select_s']))<1e-6
            assert up==float(r['up_bytes']) and down==float(r['down_bytes'])
        trace.append(dict(round=i,selected=' '.join(ids),coverage=int(len({truth[c] for c in ids})==len(set(truth.values()))),
                          round_s=duration,cumulative_s=elapsed,cumulative_bytes=total,up_bytes=up,down_bytes=down,
                          select_s=select,server_s=info['server_s'],coordinate_s=coord,device_network_s=work,sync_s=sync))
    path=ROOT/'timing'/ds/str(f)/str(s)/(m+'.csv')
    write_csv(path,trace)
    return dict(dataset=ds,fold=f,seed=s,method=m,world=world.digest(),clusters=len(ref),budget=budget,
                coverage=100*mean(t['coverage'] for t in trace),reuse=int(reuse),init_s=init,init_mb=init_bytes/1e6,
                local_s=local,network_s=network,cluster_s=data['server'],pretrain_s=info['pretrain_s'],
                seconds=elapsed,mb=total/1e6,timing=str(path),timing_sha=digest(path))


if __name__=='__main__':
    rows=[]
    for job in jobs():
        rows.append(replay(job))
        print(*job[:4],rows[-1]['coverage'],flush=True)
    assert len(rows)==60
    write_csv(OUT/'cluster_timing.csv',rows)
