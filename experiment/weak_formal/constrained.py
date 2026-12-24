"""Replan the joint 20% scenario and train only changed participant sequences."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from time import sleep, process_time
from .resources import OUT, sr, b, plan, assignment, SEEDS, restrict, SCENES, trace

WORK = Path('outputs/constrained-v1')
DEST = b.OUT/'constrained'


def tasks():
    return sorted((r['dataset'],int(r['seed'])) for r in b.read_csv(OUT/'audit.csv')
                  if r['method']=='cycle' and r['scene']=='both' and int(r['changed_selections']))


def folder(d,s):
    return WORK/d/'0/cycle'/str(s)


def prepare(job):
    d,s = job
    if s in sr.SEEDS:
        info,stages,w = sr.context(d,s)
    else:
        info,stages,w,_ = plan.inputs(d,0,s,assignments_file=assignment(d))
    world = restrict(w,*SCENES['both'])
    path = folder(d,s)
    rows = list(plan.decisions('cycle',info['groups'],s,stages,world))
    plan.verify_rounds(rows,info['groups'])
    old = trace(d,s,'cycle')
    changed = sum(a['selected']!=r['selected'] for a,r in zip(old,rows,strict=True))
    audit = next(r for r in b.read_csv(OUT/'audit.csv') if r['dataset']==d and int(r['seed'])==s
                 and r['scene']=='both' and r['method']=='cycle')
    assert changed==int(audit['changed_selections'])
    for i,r in enumerate(rows,1):
        r['sync_s'] = plan.synchronization(info,world,i)[0]
    b.write_csv(path/'schedule.csv',rows)
    cs = trace(d,s,'csfl_g')
    if d=='kuhar' and s not in sr.SEEDS:
        sched = plan.FixedBudgetGroupRoundRobinScheduler(info['groups'],2,s)
        cs = [dict(selected=' '.join(sched.sample_round())) for _ in range(200)]
    batch = dict.fromkeys(stages,64)
    costs = []
    for i,r in enumerate(cs,1):
        ids = r['selected'].split()
        before = plan.choose('csfl_g',ids,stages,batch,w,i)
        start = process_time()
        after = plan.choose('csfl_g',ids,stages,batch,world,i)
        search = process_time()-start
        delta = plan.costs(ids,after,stages,batch,world,i)[0]-plan.costs(ids,before,stages,batch,world,i)[0]
        costs.append(dict(round=i,delta=delta,changed=int(before!=after),search_s=search))
    b.write_csv(path/'cs.csv',costs)
    print('READY',d,s,changed,flush=True)


def train(wait):
    for d,s in tasks():
        path = folder(d,s)
        for _ in range(600 if wait else 0):
            if (path/'schedule.csv').exists():
                break
            sleep(1)
        rows = b.read_csv(path/'schedule.csv')
        selected = [r['selected'].split() for r in rows]
        sr.retrain.train((d,'cycle','0',str(s)),WORK,'cuda',200,{},
                         {(d,'0',str(s)):selected},probe)
        assert [r['selected'].split() for r in b.read_csv(path/'events.csv')]==selected


def probe(r):
    if int(r['round'])%50==0:
        print('ROUND',r['round'],r['accuracy'],flush=True)


probe.interval = 1


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action',choices=['prepare','train'])
    p.add_argument('--wait',action='store_true')
    args = p.parse_args()
    if args.action=='prepare':
        jobs = list(product(b.NAMES,SEEDS))
        changed = set(tasks())
        with ProcessPoolExecutor(8) as pool:
            list(pool.map(prepare,sorted(jobs,key=lambda job:job not in changed)))
    else:
        train(args.wait)
