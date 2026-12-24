"""Training-only input statistics, client timing, and ISODATA without encoder inference."""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random
from time import process_time

import numpy as np
import torch
from msl.d2d.measurements.frequency import read_cpu_mhz
from msl.split_learning.scheduling import canonicalize_groups
from experiment.submission.common import export_json
from experiment.weak_formal.representations import (PANELS, SEEDS, OUT, activate, paths, predict,
    reconstruct_clients, class_centroid_distance, standardize_fingerprints, statistics, write_csv, digest)

ROOT=Path('outputs/weak-fast')


def panel(key, *, seeds=SEEDS, root=ROOT):
    ds,f,cpu=key
    os.sched_setaffinity(0,{cpu})
    if ds not in ('pamap2','uci_har','mhealth'):
        activate(ds,f)
    src=paths(ds,f)[1]/ds
    part=json.loads((src/'partition.json').read_text())
    data=torch.load(src/'dataset.pt',map_location='cpu',weights_only=False,mmap=True)
    clients=reconstruct_clients(part,data)
    ids=[c['client_id'] for c in clients]
    vectors=[]
    cycles={}
    for c in clients:
        y=c['labels'].numpy()
        freq=read_cpu_mhz(cpu)*1e6
        start=process_time()
        x=statistics(c,ds=='cremad').reshape(len(y),-1)
        scaled=(x-x.mean(0))/x.std(0).clip(min=1e-6)
        vectors.append(class_centroid_distance(scaled,y,part['num_classes'])/np.sqrt(x.shape[1]))
        cycles[c['client_id']]=(process_time()-start)*freq
    folder=root/ds/str(f)
    folder.mkdir(parents=True,exist_ok=True)
    export_json(folder/'client.json',dict(cycles=cycles,partition=digest(src/'partition.json')))
    rows=[]
    for s in seeds:
        order=Random(s).sample(range(len(ids)),len(ids))
        start=process_time()
        mat=standardize_fingerprints(np.stack(vectors))[0]
        labels=predict(ds,mat[order],'isodata',s)
        g=canonicalize_groups({ids[i]:int(k) for i,k in zip(order,labels,strict=True)})
        cost=process_time()-start
        original=canonicalize_groups({c['client_id']:c['true_modality_id'] for c in clients})
        rows.append(dict(dataset=ds,fold=f,seed=s,correct=int(original==g),clusters=len(set(g.values())),
                         server_s=cost,groups=json.dumps(g,sort_keys=True)))
        print(ds,f,s,original==g,cost,flush=True)
        write_csv(folder/'discovery.csv',rows)
    return rows


if __name__=='__main__':
    keys=[(ds,f) for ds,n in PANELS.items() for f in range(n)]
    with ProcessPoolExecutor(6) as pool:
        rows=[r for batch in pool.map(panel,[(d,f,8+i) for i,(d,f) in enumerate(keys)]) for r in batch]
    write_csv(OUT/'fast_discovery.csv',rows)
