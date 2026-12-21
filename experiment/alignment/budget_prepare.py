"""Replay the two five-epoch pretrains once, retaining all shorter prefixes."""
import argparse
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from experiment.alignment.prepare import ROOT as ALIGNED, load_panel
from experiment.alignment.reference_train import ROOT as REF, clusters
from experiment.alignment.reference_fedavg import _accumulate, _local_epoch
from experiment.order.train import PANELS, read, require
from experiment.har.discover import guard
from experiment.submission.common import digest
from msl.datasets.pipeline import reconstruct_clients
from msl.discovery import encoder_pretraining as pre
from msl.discovery.artifacts import _audit_partition, _params, search_thresholds
from msl.discovery.fingerprint import class_centroid_distance, standardize_fingerprints, write_fingerprint_csv
from msl.discovery.isodata import run_isodata
from msl.protocol import NUM_CLASSES
from msl.run import write_json
from msl.split_learning.scheduling import canonicalize_groups

ROOT = Path("outputs/budget-v1")
BUDGETS = (1,2,3,4)


def loader_loss(ds, i, c, device):
    cfg = pre.PRETRAIN_CONFIGS[ds]
    loader = DataLoader(pre._dataset(c), batch_size=cfg.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(pre.BASE_SEED+i))
    weight = (pre._class_weights(c["labels"], NUM_CLASSES[ds], device)
              if cfg.class_weighting=="inverse_sqrt" else None)
    return loader, nn.CrossEntropyLoss(weight=weight)


def compare(encoder, path):
    state = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
    return all(torch.equal(state[k],v.cpu()) for k,v in encoder.state_dict().items())


def local(ds, i, c, device):
    cfg = pre.PRETRAIN_CONFIGS[ds]
    pre.set_client_seed(i)
    model = pre.ClientClassifier(ds,c).to(device)
    loader, loss = loader_loss(ds,i,c,device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    features = []
    for epoch in range(1,6):
        model.train()
        for b in loader:
            x,y = b[0].to(device),b[-1].to(device)
            value = loss(model(x,b[1].to(device) if len(b)==3 else None),y)
            opt.zero_grad()
            value.backward()
            nn.utils.clip_grad_norm_(model.parameters(),cfg.max_grad_norm)
            opt.step()
        if epoch < 5:
            # Restoring a CUDA RNG state can reset cuDNN's internal GRU dropout.
            # Evaluation has no stochastic GPU operations.
            with torch.random.fork_rng(devices=[]):
                x,y = pre.latent_table(model.encoder,c,cfg.batch_size,device)
            features.append(class_centroid_distance(x,y,NUM_CLASSES[ds]))
    return features, model.encoder.cpu()


def federated(ds, members, device, dest, active):
    cfg = pre.PRETRAIN_CONFIGS[ds]
    idx,c = members[0]
    pre.set_client_seed(idx)
    model = pre.ClientClassifier(ds,c).to(device).train()
    state = {k:v.clone() for k,v in model.state_dict().items()}
    loaders = [loader_loss(ds,i,item,device) for i,item in members]
    total = sum(len(loader.dataset) for loader,_ in loaders)
    for epoch in range(1,6):
        sums = {}
        for loader,loss in loaders:
            model.load_state_dict(state)
            value = _local_epoch(model,loader,loss,cfg,device)
            require(np.isfinite(value), "invalid local loss")
            _accumulate(sums,model.state_dict(),len(loader.dataset))
        for k,t in sums.items():
            state[k].copy_(t.div_(total) if t.is_floating_point() else t)
        model.load_state_dict(state)
        if 5-epoch in active:
            path = dest/f"local_{5-epoch}/encoders"/(c["client_id"]+".pt")
            require(not path.is_symlink(),path)
            torch.save(dict(client_id=c["client_id"],state_dict={k:v.cpu() for k,v in model.encoder.state_dict().items()}),path)
    return model.encoder.cpu()


def discover(ds, ids, features, base, groups):
    panel = base/ds
    panel.mkdir(parents=True,exist_ok=True)
    matrix,_ = standardize_fingerprints(np.stack(features))
    write_fingerprint_csv(panel/"fingerprint.csv",ids,matrix,NUM_CLASSES[ds])
    params = search_thresholds(ds,base)
    pred,_ = run_isodata(matrix,_params(params))
    labels = canonicalize_groups(dict(zip(ids,map(int,pred))))
    audit = _audit_partition(np.array([groups[c] for c in ids]),pred)
    return dict(groups=labels, same=labels==groups, ari=audit["ari"], count=audit["q_hat"],
                params=params, fingerprint_sha256=digest(panel/"fingerprint.csv"))


def prepare(ds,f,device,*,audit=False,joint_cache=False):
    rel = Path(ds)/f"fold_{f}"
    base,dest = ALIGNED/rel,ROOT/rel
    groups,_ = load_panel(base,ds,f)
    panel = base/"preparation"/ds
    require(read(base/"discovery.json")["isodata"]["exact_partition"],base)
    if audit:
        dest = dest/"audit"
    if (dest/"ready.json").exists():
        return
    data = torch.load(panel/"dataset.pt", map_location="cpu", weights_only=False,mmap=True)
    clients = reconstruct_clients(read(panel/"partition.json"),data)
    indexed = {c["client_id"]:(i,c) for i,c in enumerate(clients)}
    cache = dest/"joint_cpu"
    old = REF/rel/"fedavg"
    if joint_cache:
        require(ds=="cremad" and device.type=="cpu",ds)
        hashes = {}
        for n in BUDGETS:
            (cache/f"local_{n}/encoders").mkdir(parents=True,exist_ok=True)
        for ids in clusters(groups).values():
            enc = federated(ds,[indexed[c] for c in ids],device,cache,BUDGETS)
            require(compare(enc,old/"encoders"/(ids[0]+".pt")),ids[0])
            for n in BUDGETS:
                name = f"local_{n}/encoders/{ids[0]}.pt"
                hashes[name] = digest(cache/name)
        write_json(cache/"manifest.json",dict(hashes=hashes,discovery=digest(base/"discovery.json")))
        print("Cached",ds,f,flush=True)
        return
    print("Local",ds,f,flush=True)
    fp, matches = [],[]
    for i,c in enumerate(clients):
        features,encoder = local(ds,i,c,device)
        matches.append(compare(encoder,panel/"encoders"/(c["client_id"]+".pt")))
        fp.append(features)
    results = {}
    for n in BUDGETS:
        out = dest/f"local_{n}"
        r = discover(ds,list(indexed),[x[n-1] for x in fp],out,groups)
        print(ds,f,n,r["count"],r["ari"],r["same"],flush=True)
        results[n] = r
    active = [n for n in BUDGETS if results[n]["same"]]
    if audit:
        require(all(matches), "local replay mismatch")
        write_json(dest/"ready.json",dict(results=results,local_exact=sum(matches),
                   discovery=digest(base/"discovery.json")))
        print("Audit",ds,f,sum(matches),flush=True)
        return
    refs = {ids[0] for ids in clusters(groups).values()}
    joint = []
    if active:
        for n in active:
            folder = dest/f"local_{n}/encoders"
            folder.mkdir(parents=True,exist_ok=True)
            for cid in groups.keys()-refs:
                path = folder/(cid+".pt")
                if not path.exists():
                    path.symlink_to((panel/"encoders"/path.name).resolve(strict=True))
        for ids in clusters(groups).values():
            if ds=="cremad" and (cache/"manifest.json").exists():
                import shutil
                stamp = read(cache/"manifest.json")
                require(stamp["discovery"]==digest(base/"discovery.json"),cache)
                for n in active:
                    name = f"local_{n}/encoders/{ids[0]}.pt"
                    require(digest(cache/name)==stamp["hashes"][name] and not (dest/name).is_symlink(),name)
                    shutil.copyfile(cache/name,dest/name)
                joint.append(True)
                continue
            encoder = federated(ds,[indexed[c] for c in ids],device,dest,active)
            joint.append(compare(encoder,old/"encoders"/(ids[0]+".pt")))
        for n in active:
            results[n]["hashes"] = {c:digest(dest/f"local_{n}/encoders/{c}.pt") for c in groups}
    write_json(dest/"ready.json",dict(dataset=ds,fold=f,device=str(device),local_exact=sum(matches),
               joint_exact=sum(joint),discovery=digest(base/"discovery.json"),results=results))
    print("Ready",ds,f,sum(matches),sum(joint),flush=True)


if __name__=="__main__":
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument("dataset",choices=PANELS)
    p.add_argument("--fold",type=int,nargs="+")
    p.add_argument("--audit",action="store_true")
    p.add_argument("--joint-cache",action="store_true")
    args=p.parse_args()
    ds=args.dataset
    for f in args.fold or range(PANELS[ds]):
        if args.joint_cache:
            prepare(ds,f,torch.device("cpu"),joint_cache=True)
            continue
        device=guard("cuda",fraction=.14 if ds=="pamap2" else .08,min_mib=3400 if ds=="pamap2" else 2400)
        prepare(ds,f,device,audit=args.audit)
        torch.cuda.empty_cache()
