"""Replay fixed participants/offloads. Only hardware-dependent costs change."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace

from . import seed_report as sr
from .seven_tta import SEEDS, ROOT, b
from .seed_study import plan, assignment
from .cluster_train import ROOT as CLUSTER
from .fast_train import ROOT as FAST, CYCLE
from experiment.order.cycle import build

SCENES = {'base':(1,1), 'cpu':(.2,1), 'bandwidth':(1,.2), 'both':(.2,.2)}
CACHE = Path('outputs/resource-replay-v1')
OUT = b.OUT/'resource_replay'


def restrict(world, cpu, bw):
    cfg = deepcopy(world.config)
    for k in ('low','high'):
        cfg['f_hz'][k] *= cpu
    for radio in [cfg['client_server'][k] for k in ('uplink','downlink')]+[cfg['d2d']]:
        radio['bandwidth_hz'] *= bw
    return replace(world, frequency_hz={k:v*cpu for k,v in world.frequency_hz.items()}, config=cfg)


def trace(d,s,m):
    if s in sr.SEEDS:
        path = sr.ROOT/d/'0'/m/str(s)/'timing.csv'
    elif m=='cycle':
        path = CYCLE/d/'fold_0'/f'seed_{s}'/'cycle/rounds.csv'
    elif m in ('stat_cluster','update_cluster'):
        path = CLUSTER/'timing'/d/'0'/str(s)/(m+'.csv')
    else:
        path = plan.paths(d,0)[0]/'timing'/d/str(s)/(m+'.csv')
    return b.read_csv(path)


def simulate(job):
    d,s = job
    if s in sr.SEEDS:
        info,stages,w = sr.context(d,s)
        roots = {}
    else:
        info,stages,w,_ = plan.inputs(d,0,s,assignments_file=assignment(d))
        roots = dict(cost_root=CLUSTER,discovery_root=FAST)
    worlds = {k:restrict(w,*v) for k,v in SCENES.items()}
    batch = dict.fromkeys(stages,64)
    rows = [r for r in b.read_csv(ROOT/str(s)/'checkpoints.csv') if r['dataset']==d]
    result, summary = [], []
    for m in b.METHODS:
        arch = trace(d,s,m)
        balanced = d=='kuhar' and s not in sr.SEEDS and m in ('mu_splitfed','csfl_g')
        if balanced:
            sched = plan.FixedBudgetGroupRoundRobinScheduler(info['groups'],2,s)
            arch = [dict(round=i, selected=' '.join(sched.sample_round())) for i in range(1,201)]
        points = [r for r in rows if r['method']==m]
        assert len(points)==201 and len(arch)==200
        rule = {'cycle':'msl','csfl_g':'csfl_g'}.get(m)
        original = []
        for scene,world in worlds.items():
            init,meta,groups,p,names,_ = sr.initialize(d,s,m,info,stages,world,**roots)
            ctx = SimpleNamespace(method=m,profile=p,names=names,world=world)
            start = float(points[0]['end_to_end_s'])
            if scene=='base':
                init0 = init
                assert abs(start-init0)<1e-6,(job,m,start,init0)
            reordered = 0
            if m=='cycle':
                order,_ = build(groups,stages,batch,world,64)
                reordered = sum(tuple(r['selected'].split())!=order[i%10] for i,r in enumerate(arch))
                if scene=='base':
                    assert not reordered
            elapsed = 0.
            changed = 0
            diffs = []
            result.append(dict(dataset=d,seed=s,method=m,scene=scene,round=0,training_s=0.,
                               end_to_end_s=start+init-init0,accuracy=points[0]['accuracy']))
            for i,r in enumerate(arch,1):
                assert int(r['round'])==int(points[i]['round'])==i
                ids = r['selected'].split()
                if m in sr.FED:
                    work = sr.Extension.federated(ctx,i,ids,False)[0]
                    coord = sync = 0.
                else:
                    pairs = plan.choose(rule,ids,stages,batch,world,i) if rule else []
                    if scene=='base':
                        original.append(pairs)
                    changed += int(pairs!=original[i-1])
                    work = plan.costs(ids,original[i-1],stages,batch,world,i)[0]
                    coord = max(plan.flow(world,i,dict.fromkeys(ids,512),'downlink').values())
                    sync = 0. if m=='random' else plan.synchronization(meta,world,i)[0]
                old = sum(float(r[k]) for k in ('sync_s','work_s','coordination_s','device_network_s','coordinate_s') if k in r)
                if balanced:
                    if scene=='base':
                        r['hardware'] = work+coord+sync
                    old = r['hardware']
                observed = float(points[i]['training_s'])-float(points[i-1]['training_s'])
                delta = work+coord+sync-old
                if scene=='base' and (abs(delta)>1e-6 or observed<old-(.01*old if balanced else 1e-6)):
                    raise ValueError((job,m,i,old,observed,delta))
                assert observed+delta>0
                elapsed += observed+delta
                diffs.append(delta)
                result.append(dict(dataset=d,seed=s,method=m,scene=scene,round=i,training_s=elapsed,
                                   end_to_end_s=start+init-init0+elapsed,accuracy=points[i]['accuracy']))
            summary.append(dict(dataset=d,seed=s,method=m,scene=scene,init_s=start+init-init0,
                                init_residual_s=start-init0,training_s=elapsed,changed_pairs=changed,changed_selections=reordered,
                                max_delta_s=max(map(abs,diffs))))
    b.write_csv(CACHE/f'{d}-{s}.csv',result)
    b.write_csv(CACHE/f'{d}-{s}-audit.csv',summary)
    print(d,s,'done',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    args = parser.parse_args()
    CACHE.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(simulate,product(b.NAMES,args.seeds)))
