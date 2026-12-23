"""Paired server update schedules with one client update per round."""
import argparse
import gc
import json
import math
from pathlib import Path
import tempfile
from time import process_time

import torch

from experiment.weak_formal.fast_train import (ROOT as FAST, PANELS, paths, CYCLE, activate,
    train_formal, selection, read_csv, write_csv, export_json, digest, validate_formal_csv)
from msl.protocol import NUM_CLASSES, SEEDS

ROOT = Path('outputs/weak-updates')
MODES = ('warm20','five','adaptive')


AVAILABLE = (*MODES, 'warm10', 'decay')


class Policy:
    def __init__(self, mode, classes):
        if mode not in AVAILABLE:
            raise ValueError(mode)
        self.mode=mode
        self.scale=math.log(classes)
        self.count=5
        self.events=[]

    def select(self,i):
        start=process_time()
        assert i==len(self.events)+1
        if (self.mode in ('warm20','decay') and i>20) or (self.mode=='warm10' and i>10):
            self.count=1
        if self.mode=='adaptive' and i>1 and i%10==1:
            # Hysteresis based only on the preceding cycle of training batches.
            relative=sum(r['loss'] for r in self.events[-10:])/(10*self.scale)
            if relative<0.25:
                self.count=1
            elif relative>0.5:
                self.count=5
        self.server_scale = 1.
        if self.mode == 'decay' and i > 20:
            self.server_scale = .55 + .45 * math.cos(math.pi * (min(i,200) - 20) / 180)
        self.select_s=process_time()-start
        return self.count

    def observe(self,i,ids,loss,updated):
        assert math.isfinite(loss) and ids==updated and len(set(ids))==len(ids)
        self.events.append(dict(round=i,selected=' '.join(ids),steps=self.count,
                                loss=loss,server_scale=self.server_scale,select_s=self.select_s))


def initial_curve(ds,f,s,archive):
    if ds=='kuhar':
        return FAST/ds/str(f)/'control'/ds/'isodata'/f'seed_{s}.csv'
    if ds in ('uci_har','mhealth'):
        return paths(ds,f)[0]/'training/M1'/ds/'isodata'/f'seed_{s}.csv'
    return archive/'curve.csv'


def run(ds,f,s,mode):
    dest=ROOT/ds/str(f)/str(s)/mode
    if (dest/'run.json').exists():
        assert digest(dest/'curve.csv')==json.loads((dest/'run.json').read_text())['curve_sha']
        return
    if ds not in ('pamap2','uci_har','mhealth'):
        activate(ds,f)
    gc.collect()
    torch.cuda.empty_cache()
    free,total=torch.cuda.mem_get_info()
    if free<10500*2**20:
        raise RuntimeError('Insufficient GPU headroom')
    torch.cuda.set_per_process_memory_fraction(8000*2**20/total)
    torch.cuda.reset_peak_memory_stats()
    panel=FAST/ds/str(f)
    row=next(r for r in read_csv(panel/'discovery.csv') if int(r['seed'])==s)
    groups=json.loads(row['groups'])
    source=panel/'balanced' if ds=='kuhar' else paths(ds,f)[1]
    archive=CYCLE/ds/f'fold_{f}'/f'seed_{s}'/'cycle'
    selected,sig=selection(archive,ds,f,s,'cycle',groups)
    policy=Policy(mode,NUM_CLASSES[ds])
    dest.mkdir(parents=True,exist_ok=True)
    print('START',ds,f,s,mode,flush=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        result=train_formal(ds,'isodata',s,source,Path(tmp),'cuda',selection_plan=selected,
                            update_policy=policy)
        points=validate_formal_csv(result)
        assert points[0]==validate_formal_csv(initial_curve(ds,f,s,archive))[0]
        write_csv(dest/'curve.csv',points)
    assert len(policy.events)==200
    write_csv(dest/'events.csv',policy.events)
    export_json(dest/'run.json',dict(dataset=ds,fold=f,seed=s,mode=mode,selection_sha=sig,
        curve_sha=digest(dest/'curve.csv'),events_sha=digest(dest/'events.csv'),
        peak_mib=torch.cuda.max_memory_reserved()/2**20))
    print('DONE',ds,f,s,mode,points[-1]['accuracy'],sum(e['steps'] for e in policy.events),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    p.add_argument('--modes',choices=AVAILABLE,nargs='+',default=MODES)
    args=p.parse_args()
    for s in args.seeds:
        for f in range(max(PANELS.values())):
            for ds,n in PANELS.items():
                if f<n:
                    for mode in args.modes:
                        run(ds,f,s,mode)
