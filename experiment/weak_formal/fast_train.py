"""Short reference pretraining and online loss/gradient-aware cycle reordering."""
import argparse
from dataclasses import replace
import gc
import json
from math import sqrt
from pathlib import Path
import tempfile
from time import process_time

import torch

from experiment.order.train import selection, PANELS
from experiment.submission.common import read_csv,write_csv,export_json,digest
from experiment.weak_formal.fast_discovery import ROOT, activate, paths, reconstruct_clients
from experiment.weak_formal.replay import CYCLE
from msl.discovery.encoder_pretraining import PRETRAIN_CONFIGS, pretrain_client_encoder, checkpoint_payload
from msl.evaluation.csv import validate_formal_csv
from msl.split_learning.runner import train_formal
from msl.split_learning.common import _load_assignments
from msl.split_learning.scheduling import canonicalize_groups


class Feedback:
    """Rank fixed tuples using only their last completed training batches and nominal costs."""
    def __init__(self,selected,rows,active):
        self.base=tuple(selected[:10])
        assert tuple(selected)==self.base*20 and len(set(self.base))==10
        self.cost={ids:float(r['score_s']) for ids,r in zip(self.base,rows[:10],strict=True)}
        self.ema={}
        self.events=[]
        self.active=active

    def select(self,i):
        start=process_time()
        assert i==len(self.events)+1
        if i%10==1:
            self.order=self.base
            if self.active and i>1:
                self.order=sorted(self.base,key=lambda x:-self.ema[x]/sqrt(self.cost[x]))
        self.current=self.order[(i-1)%10]
        self.compute=process_time()-start
        return self.current

    def observe(self,i,ids,loss,norms):
        start=process_time()
        key=tuple(ids)
        assert key==self.current and len(norms)==len(ids)
        value=sqrt(loss*sum(norms)/len(norms))
        self.ema[key]=0.5*(value+self.ema.get(key,value))
        self.events.append(dict(round=i,selected=' '.join(ids),loss=loss,grad=sum(norms)/len(norms),
                                utility=self.ema[key],feedback_s=(process_time()-start+self.compute) if self.active else 0.))


def prepare(ds,f,groups):
    panel=paths(ds,f)[1]/ds
    target=ROOT/ds/str(f)/'short'/ds
    if (target/'ready.json').exists():
        assert json.loads((target/'ready.json').read_text())==groups
        return target.parent
    (target/'encoders').mkdir(parents=True,exist_ok=True)
    (target/'discovery').mkdir(exist_ok=True)
    for name in ('partition.json','formal_modality.csv','dataset.pt'):
        if not (target/name).exists():
            (target/name).symlink_to((panel/name).resolve())
    write_csv(target/'discovery/assignments.csv',[dict(client_id=c,method='isodata',pred_cluster=k)
                                                  for c,k in groups.items()])
    part=json.loads((panel/'partition.json').read_text())
    data=torch.load(panel/'dataset.pt',map_location='cpu',weights_only=False,mmap=True)
    clients=reconstruct_clients(part,data)
    cfg=PRETRAIN_CONFIGS[ds]
    try:
        PRETRAIN_CONFIGS[ds]=replace(cfg,epochs=2)
        for k in sorted(set(groups.values())):
            ids=sorted(c for c in groups if groups[c]==k)
            i=next(j for j,c in enumerate(clients) if c['client_id']==ids[0])
            item=clients[i]
            net,log=pretrain_client_encoder(ds,item,i,device='cuda')
            assert log['epochs']==2
            state=checkpoint_payload(ds,item,net)
            for c in clients:
                if c['client_id'] in ids:
                    assert tuple(c['input_shape'])==tuple(item['input_shape']) and c['encoder_type']==item['encoder_type']
                    torch.save(dict(state,client_id=c['client_id']),target/'encoders'/f"{c['client_id']}.pt")
    finally:
        PRETRAIN_CONFIGS[ds]=cfg
    export_json(target/'ready.json',groups)
    return target.parent


def run(ds,f,s,mode):
    if ds!='pamap2':
        activate(ds,f)
    base=ROOT/ds/str(f)
    dest=base/str(s)/mode
    if (dest/'run.json').exists():
        assert digest(dest/'curve.csv')==json.loads((dest/'run.json').read_text())['sha']
        return
    torch.cuda.empty_cache()
    free,total=torch.cuda.mem_get_info()
    if free<10500*2**20:
        raise RuntimeError('insufficient CUDA headroom')
    torch.cuda.set_per_process_memory_fraction(8000*2**20/total)
    torch.cuda.reset_peak_memory_stats()
    source=paths(ds,f)[1]
    groups=canonicalize_groups(_load_assignments(source/ds/'discovery/assignments.csv','isodata'))
    if mode!='feedback':
        found=next(r for r in read_csv(base/'discovery.csv') if int(r['seed'])==s)
        discovered=json.loads(found['groups'])
        if discovered!=groups:
            raise RuntimeError('changed membership: separate planning required')
        source=prepare(ds,f,discovered)
    archive=CYCLE/ds/f'fold_{f}'/f'seed_{s}'/'cycle'
    selected,_=selection(archive,ds,f,s,'cycle',groups)
    feedback=Feedback(selected,read_csv(archive/'rounds.csv'),mode!='short')
    dest.mkdir(exist_ok=True,parents=True)
    print('START',ds,f,s,mode,flush=True)
    with tempfile.TemporaryDirectory(dir=dest) as temp:
        path=train_formal(ds,'isodata',s,source,Path(temp),'cuda',selection_plan=selected,cycle_feedback=feedback)
        rows=validate_formal_csv(path)
        write_csv(dest/'curve.csv',rows)
    assert len(feedback.events)==200
    write_csv(dest/'events.csv',feedback.events)
    export_json(dest/'run.json',dict(dataset=ds,fold=f,seed=s,mode=mode,sha=digest(dest/'curve.csv'),
        trace=digest(dest/'events.csv'),peak_mib=torch.cuda.max_memory_reserved()/2**20))
    print('DONE',ds,f,s,mode,rows[-1]['accuracy'],flush=True)
    gc.collect()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',nargs='+',type=int,default=[101])
    p.add_argument('--modes',nargs='+',choices=['short','feedback','both'],default=['short','feedback'])
    p.add_argument('--first',action='store_true')
    args=p.parse_args()
    for s in args.seeds:
        for f in range(1 if args.first else max(PANELS.values())):
            for ds,n in PANELS.items():
                if f<n:
                    for mode in args.modes:
                        run(ds,f,s,mode)
