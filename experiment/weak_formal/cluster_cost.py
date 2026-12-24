"""Rebuild both non-fingerprint representations and measure discovery costs."""
import json
import os
from random import Random
from time import process_time

import numpy as np
import torch

from experiment.submission.common import export_json
from experiment.weak_formal.cluster_train import ROOT, activate, jobs, paths, canonicalize_groups
from experiment.weak_formal.representations import (ClientClassifier, compact, predict,
    reconstruct_clients, set_client_seed, standardize_fingerprints, statistics)
from msl.d2d.measurements.frequency import read_cpu_mhz

CPU = 8


def inputs(ds,f):
    if ds not in ('pamap2','uci_har','mhealth'):
        activate(ds,f)
    root=paths(ds,f)[1]/ds
    part=json.loads((root/'partition.json').read_text())
    clients=reconstruct_clients(part,torch.load(root/'dataset.pt',map_location='cpu',weights_only=False,mmap=True))
    states=[torch.load(root/'encoders'/f"{c['client_id']}.pt",map_location='cpu',weights_only=False)['state_dict']
            for c in clients]
    common=[k for k,t in states[0].items() if all(k in s and t.shape==s[k].shape for s in states)]
    rows={'stat_cluster':{},'update_cluster':{}}
    cycles={k:{} for k in rows}
    for i,(c,state) in enumerate(zip(clients,states,strict=True)):
        cid=c['client_id']
        set_client_seed(i)
        enc=ClientClassifier(ds,c).encoder
        keys=[k for k,_ in enc.named_parameters() if k in common]
        initial=torch.cat([enc.state_dict()[k].flatten() for k in keys])
        for m in rows:
            freq=read_cpu_mhz(CPU)*1e6
            start=process_time()
            if m=='stat_cluster':
                x=statistics(c,ds=='cremad')
                v=np.r_[x.mean((0,1)),x.std((0,1))]
            else:
                v=(torch.cat([state[k].flatten() for k in keys])-initial).numpy()
            cycles[m][cid]=(process_time()-start)*freq
            rows[m][cid]=v
    return rows,cycles


def main():
    os.sched_setaffinity(0,{CPU})
    prev=None
    for ds,f,s,m,g,_,_ in jobs():
        if prev!=(ds,f):
            data,cycles=inputs(ds,f)
            prev=ds,f
        measured=measure(ds,f,s,m,data,cycles)
        assert measured==g
        print(ds,f,s,m,flush=True)


def measure(ds,f,s,m,data,cycles, *, root=ROOT):
    ids=list(data[m])
    order=Random(s).sample(range(len(ids)),len(ids))
    start=process_time()
    x=standardize_fingerprints(np.stack(list(data[m].values())))[0]
    a=compact(x)
    labels=predict(ds,a[order],'ward_sil' if m=='stat_cluster' else 'kmeans_sil',s)
    elapsed=process_time()-start
    groups=canonicalize_groups({ids[i]:int(k) for i,k in zip(order,labels,strict=True)})
    export_json(root/'cost'/ds/str(f)/str(s)/(m+'.json'),
                dict(cycles=cycles[m],server=elapsed,dim=x.shape[1],groups=groups))
    return groups


if __name__=='__main__':
    main()
