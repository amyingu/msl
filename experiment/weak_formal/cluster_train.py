"""End-to-end weak SL with frozen non-fingerprint discovery and fixed participation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
import os
import json
from pathlib import Path
import time
import torch

from experiment.har.protocol import activate
from experiment.order.plan import paths
from experiment.submission.common import digest, read_csv
from experiment.weak_formal.discovery import OUT
from msl.evaluation.csv import validate_formal_csv
from msl.protocol import DATASETS
from msl.split_learning.common import _load_assignments
from msl.split_learning.runner import train_formal
from msl.split_learning.scheduling import canonicalize_groups

ROOT = Path("outputs/weak-cluster")
TRAIN_ROOT = Path(os.environ.get("MSL_CLUSTER_TRAIN", ROOT))
RULES = {("update","kmeans_sil"):"update_cluster", ("input_stats","ward_sil"):"stat_cluster"}


def jobs(*, fixed=False, datasets=None):
    hashes = {(r['dataset'],int(r['fold'])):r for r in read_csv(OUT/'representation_sources.csv')}
    checked = {}
    for r in read_csv(OUT/'representations.csv'):
        method = RULES.get((r['representation'],r['method']))
        if not method:
            continue
        ds,f,s = r['dataset'],int(r['fold']),int(r['seed'])
        if (fixed and f != 0) or (datasets is not None and ds not in datasets):
            continue
        root,source,_ = paths(ds,f)
        panel = source/ds
        if (ds,f) not in checked:
            import hashlib
            ids = [c['client_id'] for c in json.loads((panel/'partition.json').read_text())['clients']]
            actual = hashlib.sha256(''.join(digest(panel/'encoders'/f'{c}.pt') for c in ids).encode()).hexdigest()
            assert actual == hashes[ds,f]['checkpoints']
            assert digest(panel/'partition.json') == hashes[ds,f]['partition']
            checked[ds,f] = ids
        groups = canonicalize_groups(dict(zip(checked[ds,f],map(int,r['membership'].split()),strict=True)))
        original = canonicalize_groups(_load_assignments(panel/'discovery/assignments.csv','isodata'))
        reuse = original==groups and len(set(groups.values()))==len(groups)//10
        if reuse:
            curve = root/'training/M1'/ds/'isodata'/f'seed_{s}.csv'
        else:
            curve = TRAIN_ROOT/f'fold_{f}'/ds/method/f'seed_{s}.cluster.csv'
        yield ds,f,s,method,groups,reuse,curve


def train(args):
    job,device,smoke = args
    ds,f,s,method,groups,reuse,curve = job
    if ds not in ('pamap2','uci_har','mhealth'):
        activate(ds,f)
    start=time.monotonic()
    if smoke:
        import tempfile
        tmp=tempfile.TemporaryDirectory()
        target=Path(tmp.name)
    else:
        target=TRAIN_ROOT/f'fold_{f}'
    if smoke or (not reuse and not curve.exists()):
        if device=='cuda':
            torch.cuda.empty_cache()
            free,total=torch.cuda.mem_get_info()
            if free < 10500*2**20:
                raise RuntimeError(f'GPU headroom too low: {free}')
            torch.cuda.set_per_process_memory_fraction(8000*2**20/total)

        print('start',ds,f,s,method,len(set(groups.values())),flush=True)
        result=train_formal(ds,method,s,paths(ds,f)[1],target,device,
                            rounds=2 if smoke else 200,eval_every=2 if smoke else 10,
                            predicted_partition=groups)
        if not smoke:
            assert result==curve
            curve.with_suffix('.json').write_text(json.dumps(dict(groups=groups,device=device,sha256=digest(curve))))
        gc.collect()
        if device=='cuda':
            print('peak MiB',torch.cuda.max_memory_reserved()/2**20,flush=True)
            torch.cuda.empty_cache()
    if smoke:
        validate_formal_csv(result,2,2)
        tmp.cleanup()
    else:
        if not reuse:
            verify(curve,groups)
        validate_formal_csv(curve)
    print('ok',ds,f,s,method,reuse,round(time.monotonic()-start,2),flush=True)


def verify(curve,groups):
    stamp=json.loads(curve.with_suffix('.json').read_text())
    assert stamp['groups']==groups and stamp['sha256']==digest(curve)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('datasets',nargs='+')
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--device',default='cpu',choices=['cpu','cuda'])
    p.add_argument('--smoke',action='store_true')
    opts=p.parse_args()
    tasks=[(j,opts.device,opts.smoke) for j in jobs() if j[0] in opts.datasets]
    if opts.smoke:
        tasks=[a for a in tasks if a[0][2]==101 and a[0][1]==(2 if a[0][0]=='cremad' else 0)]
    if opts.workers==1:
        for task in tasks:
            train(task)
    else:
        assert opts.device=='cpu'
        with ProcessPoolExecutor(opts.workers) as pool:
            list(pool.map(train,tasks))
