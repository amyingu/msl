#!/usr/bin/env python3
"""Development-only A/B diagnosis for predicted-cluster initialization sync."""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import sys
import torch
from torch.utils.data import DataLoader, TensorDataset
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from msl.protocol import DATASETS, NUM_CLASSES, TRAIN_DEFAULTS
from msl.device import resolve_device
from msl.data.pipeline import read_true_modality, test_payload
from msl.train.trainer import _load_clients, stable_seed, seed_all
from msl.train.scheduling import FixedBudgetGroupRoundRobinScheduler, canonicalize_groups
from msl.train.binding import CommonLabelBinder
from msl.train.models import Stage3Server
from msl.train.split_learning import split_learning_step
from msl.train.aggregation import aggregate_predicted_clusters
from msl.train.formal_evaluation import evaluate_complete_model

def _histogram(server, clients, reps, test, groups, batch_size, device):
    names=list(test['modality_names']); mods=[test['modalities'][n] for n in names]
    lengths_data=test.get('modality_lengths'); lengths=[] if lengths_data is None else [lengths_data[n].long() for n in names]
    loader=DataLoader(TensorDataset(*(mods+lengths+[test['label'].long()])),batch_size=batch_size,shuffle=False)
    old_server=server.training; old={cid:clients[cid].encoder.training for cid in reps}; server.eval()
    for cid in reps: clients[cid].encoder.eval()
    counts=torch.zeros(server.classifier.out_features,dtype=torch.long)
    try:
      with torch.no_grad():
       for batch in loader:
        tokens=[]
        for i,cid in enumerate(reps):
         x=batch[i].to(device); length=batch[len(names)+i].to(device) if lengths else None
         tokens.append(server.project(clients[cid].encoder(x,length)))
        gids=None if groups is None else torch.tensor([groups[c] for c in reps],device=device)
        pred=server.forward_projected(torch.stack(tokens,1),torch.ones((len(batch[-1]),len(tokens)),dtype=torch.bool,device=device),gids).argmax(1).cpu()
        counts += torch.bincount(pred,minlength=len(counts))
    finally:
      server.train(old_server)
      for cid in reps: clients[cid].encoder.train(old[cid])
    return counts.tolist()

def _cluster_spread(clients, groups):
    result={}
    for group in sorted(set(groups.values())):
      members=[clients[c] for c in sorted(groups) if groups[c]==group]; states=[m.encoder.state_dict() for m in members]
      compatible=0; max_diff=0.0
      for key in set().union(*(set(s) for s in states)):
       values=[s[key] for s in states if key in s]
       if len(values)==len(states) and torch.is_floating_point(values[0]) and all(v.shape==values[0].shape and v.dtype==values[0].dtype for v in values):
        compatible += 1
        if len(values) > 1:
            max_diff=max(max_diff,max(float((v-values[0]).abs().max()) for v in values[1:]))
      result[str(group)]={'compatible_tensors':compatible,'max_pairwise_abs_diff':max_diff}
    return result

def run(name, initial_sync, a):
 spec=DATASETS['pamap2']; device=resolve_device(a.device); dest=a.source_root/'pamap2'
 # Identical construction/RNG order through this point for A and B.
 clients_list=_load_clients('pamap2',dest,'isodata',device,spec); clients={c.client_id:c for c in clients_list}
 groups=canonicalize_groups({c.client_id:int(c.pred_cluster) for c in clients_list})
 seed_all(stable_seed(a.seed,'formal','pamap2','isodata',len(set(groups.values()))))
 server=Stage3Server(NUM_CLASSES['pamap2'],spec['dropout'],num_slots=len(set(groups.values()))).to(device)
 optimizer=torch.optim.AdamW(server.parameters(),lr=spec['server_lr'],weight_decay=TRAIN_DEFAULTS['weight_decay'])
 scheduler=FixedBudgetGroupRoundRobinScheduler(groups,len(set(groups.values())),a.seed); binder=CommonLabelBinder(spec['batch_size'],a.seed)
 truth=read_true_modality(dest/'partition/true-modality.csv'); payload=torch.load(dest/'dataset.pt',map_location='cpu',weights_only=False); test=test_payload(payload); reps=[min(c for c in clients if truth[c][1]==n) for n in test['modality_names']]
 report={'scheme':name,'seed':a.seed,'rounds':a.rounds,'initial_spread':_cluster_spread(clients,groups),'initial_aggregation':None,'losses':[],'rounds':[],'aggregations':[],'anomalies':[]}
 if initial_sync:
  report['initial_aggregation']=aggregate_predicted_clusters(clients,groups)
  report['post_initial_spread']=_cluster_spread(clients,groups)
 def observe(label):
  metric=evaluate_complete_model(server=server,clients_by_id=clients,representative_ids=reps,test_payload=test,group_map=groups,batch_size=spec['batch_size'],device=device)
  report['rounds'].append({'label':label,**metric,'prediction_histogram':_histogram(server,clients,reps,test,groups,spec['batch_size'],device)})
 observe('round_0')
 for r in range(1,a.rounds+1):
  ids=scheduler.sample_round(); weak=binder.bind([clients[c] for c in ids]); gids=torch.tensor([groups[c] for c in ids],device=device)
  step=split_learning_step(server,optimizer,clients,weak,None,TRAIN_DEFAULTS['max_grad_norm'],group_ids=gids)
  if step is None: report['anomalies'].append({'round':r,'kind':'skipped_batch'})
  else:
   report['losses'].append({'round':r,'loss':step.loss,'max_cut_grad':max(step.cut_grad_norms),'finite':math.isfinite(step.loss)})
   if not math.isfinite(step.loss) or not math.isfinite(max(step.cut_grad_norms)): report['anomalies'].append({'round':r,'kind':'nonfinite'})
  if r%10==0:
   before=evaluate_complete_model(server=server,clients_by_id=clients,representative_ids=reps,test_payload=test,group_map=groups,batch_size=spec['batch_size'],device=device)
   audit=aggregate_predicted_clusters(clients,groups)
   after=evaluate_complete_model(server=server,clients_by_id=clients,representative_ids=reps,test_payload=test,group_map=groups,batch_size=spec['batch_size'],device=device)
   report['aggregations'].append({'round':r,'before':before,'after':after,'audit':audit,'post_spread':_cluster_spread(clients,groups)})
   observe(f'round_{r}_after')
 return report

def main():
 p=argparse.ArgumentParser(); p.add_argument('--source-root',type=Path,required=True); p.add_argument('--output-dir',type=Path,required=True); p.add_argument('--seed',type=int,default=101); p.add_argument('--rounds',type=int,default=50); p.add_argument('--device',default='cuda'); a=p.parse_args()
 a.output_dir.mkdir(parents=True,exist_ok=True)
 for name,sync in [('A_independent',False),('B_initial_sync',True)]:
  out=a.output_dir/f'{name}.json'; out.write_text(json.dumps(run(name,sync,a),indent=2)+'\n'); print(out,flush=True)
if __name__=='__main__': main()
