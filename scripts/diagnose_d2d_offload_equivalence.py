#!/usr/bin/env python3
"""Real-data one-step equivalence of local and transient-helper suffix execution."""
from __future__ import annotations
import argparse, copy, json
from pathlib import Path
import sys, torch

ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from msl.d2d.offload import make_helper_replica, return_suffix_gradients_and_buffers, suffix_modules
from msl.d2d.stages import legal_cuts, run_prefix, run_suffix
from msl.protocol import DATASETS, NUM_CLASSES, TRAIN_DEFAULTS
from msl.train.models import Stage3Server
from msl.train.scheduling import canonicalize_groups
from msl.train.trainer import _load_clients, seed_all

def diff(a,b):
    maximum=0.; relative=0.
    for k in a:
        x,y=a[k].detach().float(),b[k].detach().float(); d=float((x-y).abs().max()); maximum=max(maximum,d); relative=max(relative,d/(float(x.abs().max())+1e-12))
    return maximum,relative

def grads(module): return {n:(p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)) for n,p in module.named_parameters()}

def one(dataset, source, device, cut, seed):
    spec=DATASETS[dataset]; dest=source/dataset; clients=_load_clients(dataset,dest,'isodata',device,spec); owner=clients[0]
    groups=canonicalize_groups({c.client_id:int(c.pred_cluster) for c in clients}); slots=len(set(groups.values()))
    batch=int(spec['batch_size']); x=owner.samples[:batch]; lengths=None if owner.sequence_lengths is None else owner.sequence_lengths[:batch]; labels=(torch.arange(batch,device=device)%NUM_CLASSES[dataset]).long(); gid=torch.tensor([groups[owner.client_id]],device=device); mask=torch.ones(batch,1,dtype=torch.bool,device=device)
    base_encoder=copy.deepcopy(owner.encoder); base_server=Stage3Server(NUM_CLASSES[dataset],spec['dropout'],num_slots=slots).to(device)
    def run(offload):
        enc=copy.deepcopy(base_encoder); srv=copy.deepcopy(base_server); eo=torch.optim.AdamW(enc.parameters(),lr=spec['client_lr'],weight_decay=TRAIN_DEFAULTS['weight_decay']); so=torch.optim.AdamW(srv.parameters(),lr=spec['server_lr'],weight_decay=TRAIN_DEFAULTS['weight_decay']); seed_all(seed); enc.train(); srv.train(); eo.zero_grad(); so.zero_grad()
        if not offload:
            # Local path is evaluated as the same prefix/suffix partition, but
            # both parts remain on the owner. This exposes the true cut gradient
            # while preserving the full encoder computation and its one AdamW step.
            prefix=run_prefix(enc,cut,x,lengths); prefix.retain_grad(); output=run_suffix(enc,cut,prefix,lengths); bridge=output.detach().requires_grad_(True); logits=srv(bridge.unsqueeze(1),mask,gid); loss=torch.nn.functional.cross_entropy(logits,labels); loss.backward(); server_grads=grads(srv); torch.nn.utils.clip_grad_norm_(srv.parameters(),TRAIN_DEFAULTS['max_grad_norm']); so.step(); output.backward(bridge.grad); encoder_grads=grads(enc); torch.nn.utils.clip_grad_norm_(enc.parameters(),TRAIN_DEFAULTS['max_grad_norm']); eo.step(); return output.detach(),float(loss),prefix.grad.detach(),encoder_grads,{k:v.detach().clone() for k,v in enc.state_dict().items()},srv,enc
        prefix=run_prefix(enc,cut,x,lengths); helper=make_helper_replica(enc,cut); bridge=prefix.detach().requires_grad_(True); output=run_suffix(helper,cut,bridge,lengths); server_input=output.detach().requires_grad_(True); logits=srv(server_input.unsqueeze(1),mask,gid); loss=torch.nn.functional.cross_entropy(logits,labels); loss.backward(); server_grads=grads(srv); torch.nn.utils.clip_grad_norm_(srv.parameters(),TRAIN_DEFAULTS['max_grad_norm']); so.step(); output.backward(server_input.grad); prefix.backward(bridge.grad); return_suffix_gradients_and_buffers(enc,helper,cut); encoder_grads=grads(enc); torch.nn.utils.clip_grad_norm_(enc.parameters(),TRAIN_DEFAULTS['max_grad_norm']); eo.step(); return output.detach(),float(loss),bridge.grad.detach(),encoder_grads,{k:v.detach().clone() for k,v in enc.state_dict().items()},srv,enc
    a,b=run(False),run(True); ga={k:v for k,v in a[3].items()}; gb={k:v for k,v in b[3].items()}; gd,gr=diff(ga,gb); sd,sr=diff(a[4],b[4]); od=float((a[0]-b[0]).abs().max()); cd=float((a[2]-b[2]).abs().max()); seed_all(seed+1); na=a[6](x,lengths); seed_all(seed+1); nb=b[6](x,lengths); per_parameter={k:float((ga[k]-gb[k]).abs().max()) for k in ga}; suffix_ids={id(p) for m in suffix_modules(a[6],cut) for p in m.parameters()}; prefix={k:ga[k] for k,p in a[6].named_parameters() if id(p) not in suffix_ids}; prefix_b={k:gb[k] for k in prefix}; suffix={k:ga[k] for k,p in a[6].named_parameters() if id(p) in suffix_ids}; suffix_b={k:gb[k] for k in suffix}; pgd,pgr=diff(prefix,prefix_b); sgd,sgr=diff(suffix,suffix_b); return {'dataset':dataset,'client':owner.client_id,'cut':cut,'loss_abs':abs(a[1]-b[1]),'output_max_abs':od,'cut_gradient_max_abs':cd,'prefix_gradient_max_abs':pgd,'prefix_gradient_max_rel':pgr,'suffix_gradient_max_abs':sgd,'suffix_gradient_max_rel':sgr,'encoder_gradient_max_abs':gd,'encoder_gradient_max_rel':gr,'gradient_differences':per_parameter,'encoder_state_max_abs':sd,'encoder_state_max_rel':sr,'next_output_max_abs':float((na-nb).abs().max()),'threshold':1e-5,'passed':max(abs(a[1]-b[1]),od,cd,gd,sd,float((na-nb).abs().max()))<=1e-5}

def main():
 p=argparse.ArgumentParser(); p.add_argument('--source-root',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--device',default='cuda'); p.add_argument('--seed',type=int,default=7701); a=p.parse_args(); device=torch.device(a.device); rows=[]
 for dataset in ('uci_har','iemocap'):
  c=_load_clients(dataset,a.source_root/dataset,'isodata',device,DATASETS[dataset])[0]
  for cut in legal_cuts(c.encoder): rows.append(one(dataset,a.source_root,device,cut,a.seed))
 report={'protocol':'owner_adamw_helper_transient_suffix_v1','rows':rows,'passed':all(r['passed'] for r in rows)}; a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(report,indent=2)+'\n'); print(a.output)
if __name__=='__main__': main()
