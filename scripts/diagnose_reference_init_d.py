#!/usr/bin/env python3
"""Development-only predicted-cluster reference-encoder initialization test."""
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
from diagnose_initial_sync_ab import _histogram, _cluster_spread

def reference_copy(clients, groups):
    audit={'clusters':{}}
    with torch.no_grad():
      for group in sorted(set(groups.values())):
        ids=sorted(cid for cid in clients if groups[cid]==group); reference=ids[0]
        ref=clients[reference].encoder.state_dict(); copied_clients=[]; incompatible=[]; copied=0
        for cid in ids[1:]:
          target=clients[cid].encoder.state_dict()
          complete=(set(target)==set(ref) and all(target[k].shape==ref[k].shape and target[k].dtype==ref[k].dtype for k in ref))
          if not complete:
            incompatible.append(cid); continue
          for key in ref: target[key].copy_(ref[key].to(target[key].device))
          if clients[cid].optimizer is not None: clients[cid].optimizer.state.clear()
          copied_clients.append(cid); copied += len(ref)
        audit['clusters'][str(group)]={'reference_client_id':reference,'members':ids,'fully_copied_clients':copied_clients,'incompatible_clients':incompatible,'state_tensors_per_complete_copy':len(ref),'copied_tensor_writes':copied}
    audit['post_spread']=_cluster_spread(clients,groups)
    return audit

def run(a):
 spec=DATASETS[a.dataset]; device=resolve_device(a.device); dest=a.source_root/a.dataset
 clients_list=_load_clients(a.dataset,dest,a.method,device,spec); clients={c.client_id:c for c in clients_list}; groups=canonicalize_groups({c.client_id:int(c.pred_cluster) for c in clients_list})
 seed_all(stable_seed(a.seed,'formal',a.dataset,a.method,len(set(groups.values())))); server=Stage3Server(NUM_CLASSES[a.dataset],spec['dropout'],num_slots=len(set(groups.values()))).to(device); optimizer=torch.optim.AdamW(server.parameters(),lr=spec['server_lr'],weight_decay=TRAIN_DEFAULTS['weight_decay'])
 scheduler=FixedBudgetGroupRoundRobinScheduler(groups,len(set(groups.values())),a.seed); binder=CommonLabelBinder(spec['batch_size'],a.seed)
 truth=read_true_modality(dest/'partition/true-modality.csv'); payload=torch.load(dest/'dataset.pt',map_location='cpu',weights_only=False); test=test_payload(payload); reps=[min(c for c in clients if truth[c][1]==n) for n in test['modality_names']]
 report={'scheme':'D_reference_encoder','dataset':a.dataset,'method':a.method,'seed':a.seed,'rounds':a.rounds,'predicted_clusters':len(set(groups.values())),'initial_spread':_cluster_spread(clients,groups),'reference_initialization':reference_copy(clients,groups),'losses':[],'rounds':[],'aggregations':[],'anomalies':[]}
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
   report['aggregations'].append({'round':r,'before':before,'after':after,'audit':audit,'post_spread':_cluster_spread(clients,groups)}); observe(f'round_{r}_after')
 return report

def main():
 p=argparse.ArgumentParser(); p.add_argument('--source-root',type=Path,required=True); p.add_argument('--output-dir',type=Path,required=True); p.add_argument('--dataset',choices=tuple(DATASETS),required=True); p.add_argument('--method',choices=('isodata','kmeans_2','kmeans_3','kmeans_4','gmm_bic'),required=True); p.add_argument('--seed',type=int,required=True); p.add_argument('--rounds',type=int,default=50); p.add_argument('--device',default='cuda'); a=p.parse_args(); a.output_dir.mkdir(parents=True,exist_ok=True)
 out=a.output_dir/f'{a.dataset}_{a.method}_seed_{a.seed}.json'; out.write_text(json.dumps(run(a),indent=2)+'\n'); print(out)
if __name__=='__main__': main()
