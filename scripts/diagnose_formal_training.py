#!/usr/bin/env python3
"""Development-only diagnostics for formal SL; never writes formal result CSVs."""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import sys, torch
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

def main():
 p=argparse.ArgumentParser(); p.add_argument('--dataset',default='pamap2'); p.add_argument('--seed',type=int,default=101); p.add_argument('--rounds',type=int,default=20); p.add_argument('--source-root',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--device',default='cuda'); a=p.parse_args()
 spec=DATASETS[a.dataset]; device=resolve_device(a.device); dest=a.source_root/a.dataset
 clients_list=_load_clients(a.dataset,dest,'isodata',device,spec); clients={c.client_id:c for c in clients_list}
 groups=canonicalize_groups({c.client_id:int(c.pred_cluster) for c in clients_list}); scheduler=FixedBudgetGroupRoundRobinScheduler(groups,len(set(groups.values())),a.seed); binder=CommonLabelBinder(spec['batch_size'],a.seed)
 seed_all(stable_seed(a.seed,'formal',a.dataset,'isodata',len(set(groups.values())))); server=Stage3Server(NUM_CLASSES[a.dataset],spec['dropout'],num_slots=len(set(groups.values()))).to(device); opt=torch.optim.AdamW(server.parameters(),lr=spec['server_lr'],weight_decay=TRAIN_DEFAULTS['weight_decay'])
 truth=read_true_modality(dest/'partition/true-modality.csv'); payload=torch.load(dest/'dataset.pt',map_location='cpu',weights_only=False); test=test_payload(payload); reps=[min(c for c in clients if truth[c][1]==name) for name in test['modality_names']]
 report={'losses':[],'aggregations':[],'evaluations':[],'parameter_updates':[]}
 def evaluate(label):
  metric=evaluate_complete_model(server=server,clients_by_id=clients,representative_ids=reps,test_payload=test,group_map=groups,batch_size=spec['batch_size'],device=device)
  # compute prediction histogram with the same fixed representative routing
  report['evaluations'].append({'label':label,**metric})
 evaluate('round_0')
 for r in range(1,a.rounds+1):
  before=sum(float(p.detach().float().norm()) for p in server.parameters())
  ids=scheduler.sample_round(); weak=binder.bind([clients[c] for c in ids]); gids=torch.tensor([groups[c] for c in ids],device=device)
  step=split_learning_step(server,opt,clients,weak,None,TRAIN_DEFAULTS['max_grad_norm'],group_ids=gids)
  after=sum(float(p.detach().float().norm()) for p in server.parameters())
  report['parameter_updates'].append({'round':r,'server_norm_delta':after-before,'updated_clients':[] if step is None else step.updated_client_ids,'max_cut_grad':None if step is None else max(step.cut_grad_norms)})
  if step is not None: report['losses'].append({'round':r,'loss':step.loss,'finite':math.isfinite(step.loss)})
  if r%10==0:
   audit=aggregate_predicted_clusters(clients,groups); report['aggregations'].append({'round':r,**audit}); evaluate(f'round_{r}_after_aggregation')
 a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(report,indent=2)+'\n'); print(a.output)
if __name__=='__main__': main()
