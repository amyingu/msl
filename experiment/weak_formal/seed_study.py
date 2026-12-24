"""Independent fixed-split worlds for a second seed cohort."""
import argparse
import json
from pathlib import Path
from time import monotonic
from experiment.weak_formal import budget as b, cluster_cost, fast_discovery, retrain
from experiment.weak_formal.extra import assignment
from experiment.order import plan
from experiment.submission.common import export_json

ROOT = Path('outputs/seed-study-v1')
SEEDS = (1,42,7,3407)
DATA = ('cremad','pamap2','dsads','uci_har','kuhar','mhealth')


def prepare():
    for d in DATA:
        folder = ROOT/d/'0'
        if (folder/'ready.json').exists():
            continue
        rows = fast_discovery.panel((d,0,8),seeds=SEEDS,root=ROOT)
        states,cycles = cluster_cost.inputs(d,0)
        for row in rows:
            for m in states:
                cluster_cost.measure(d,0,row['seed'],m,states,cycles,root=ROOT)
        export_json(folder/'ready.json',dict(seeds=SEEDS))
        print('READY',d,flush=True)


def context(d,s):
    from msl.d2d.physics import load_config
    # Extract only static architecture, membership and sync payloads.
    info,stages,_,_ = plan.inputs(d,0,101,assignments_file=assignment(d))
    groups = info['groups']
    world = plan.assign_physical_world(sorted(groups),s,load_config(),dataset=d)
    row = next(r for r in b.read_csv(ROOT/d/'0/discovery.csv') if int(r['seed'])==s)
    if json.loads(row['groups'])!=groups:
        raise ValueError(f'New ISODATA partition requires a new input panel: {d} {s}')
    return info,stages,world


def probe(row):
    if int(row['round'])%50==0:
        print(row['round'],row['accuracy'],flush=True)


probe.interval = 1


def run(s):
    for d in DATA:
        if not (ROOT/d/'0/ready.json').exists():
            raise FileNotFoundError('Prepare seed_study without --seed first')
        info,stages,world = context(d,s)
        folder = ROOT/d/'0'/'cycle'/str(s)
        path = folder/'schedule.csv'
        if not path.exists():
            rows = list(plan.decisions('cycle',info['groups'],s,stages,world))
            plan.verify_rounds(rows,info['groups'])
            b.write_csv(path,rows)
            export_json(folder/'world.json',world.to_dict())
        if plan.load(folder/'world.json') != json.loads(json.dumps(world.to_dict())):
            raise ValueError(f'Cached device environment changed: {folder}')
        rows = b.read_csv(path)
        plan.verify_rounds(rows,info['groups'])
        plans = {(d,'0',str(s)):[r['selected'].split() for r in rows]}
        for m in ('cycle',)+tuple(x for x in b.METHODS if x!='cycle'):
            k = d,m,'0',str(s)
            clusters = {}
            if m in ('stat_cluster','update_cluster'):
                g = plan.load(ROOT/'cost'/d/'0'/str(s)/(m+'.json'))['groups']
                clusters[k] = g,g==info['groups'] and d!='kuhar'
            start = monotonic()
            retrain.train(k,ROOT,'cuda',200,clusters,plans,probe,save_selection=True)
            print('DONE',*k,round(monotonic()-start,2),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,choices=SEEDS)
    args = parser.parse_args()
    prepare() if args.seed is None else run(args.seed)
