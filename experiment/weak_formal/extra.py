"""Fixed-split screening on earlier HAR datasets."""
import json
import sys
from experiment.order import plan
from experiment.weak_formal import fast_discovery,update_train
from msl.protocol import SEEDS

DATA = {'uci_har':'UCI-HAR','kuhar':'KU-HAR','mhealth':'MHEALTH'}


def assignment(ds):
    if ds=='kuhar':
        return update_train.FAST/ds/'0'/'balanced'/ds/'discovery/assignments.csv'


def setup(ds):
    plan.FOLDS[ds] = 1
    folder = update_train.FAST/ds/'0'
    csv = folder/'discovery.csv'
    rows = plan.read_csv(csv) if csv.exists() and len(plan.read_csv(csv))==3 else fast_discovery.panel((ds,0,8))
    assert all(int(r['correct']) for r in rows)
    if ds=='kuhar':
        target=assignment(ds)
        src=plan.paths(ds,0)[1]/ds
        groups=json.loads(rows[0]['groups'])
        assert all(json.loads(r['groups'])==groups for r in rows)
        plan.write_csv(target,[dict(client_id=c,method='isodata',pred_cluster=g) for c,g in groups.items()])
        for name in ('partition.json','dataset.pt','formal_modality.csv','encoders'):
            link=target.parent.parent/name
            if not link.exists():
                link.symlink_to((src/name).resolve())
    for s in SEEDS:
        plan.run(ds,s,'cycle',update_train.CYCLE,assignments_file=assignment(ds))


def train(ds):
    for s in SEEDS:
        if ds=='kuhar':
            update_train.activate(ds,0)
            folder=update_train.FAST/ds/'0'
            for method in ('isodata','mu_splitfed'):
                import torch
                free,total=torch.cuda.mem_get_info()
                assert free>10500*2**20
                torch.cuda.set_per_process_memory_fraction(8000*2**20/total)
                update_train.train_formal(ds,method,s,folder/'balanced',folder/'control','cuda')
        update_train.run(ds,0,s,'decay')


def cluster(ds):
    from experiment.weak_formal import cluster_cost as cc, cluster_train as ct
    import os
    os.sched_setaffinity(0,{cc.CPU})
    data,cycles=cc.inputs(ds,0)
    for s in SEEDS:
        for m in ct.RULES.values():
            cc.measure(ds,0,s,m,data,cycles)


def job(ds,s,m):
    from experiment.weak_formal import cluster_train as ct
    g=plan.load(ct.ROOT/'cost'/ds/'0'/str(s)/(m+'.json'))['groups']
    root,source,_=plan.paths(ds,0)
    old=plan.canonicalize_groups(plan._load_assignments(source/ds/'discovery/assignments.csv','isodata'))
    reuse=g==old and ds!='kuhar'
    curve=(root/'training/M1'/ds/'isodata'/f'seed_{s}.csv' if reuse else
           ct.TRAIN_ROOT/'fold_0'/ds/m/f'seed_{s}.cluster.csv')
    return ds,0,s,m,g,reuse,curve


def baselines(ds):
    from experiment.weak_formal import cluster_train as ct
    for s in SEEDS:
        for m in ct.RULES.values():
            ct.train((job(ds,s,m),'cuda',False))


if __name__=='__main__':
    for ds in sys.argv[2:] or DATA:
        {'prepare':setup,'train':train,'cluster':cluster,'baselines':baselines}[sys.argv[1]](ds)
