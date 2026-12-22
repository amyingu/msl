"""Paired initialization x participation experiment on verified one-epoch clusters."""
import argparse
import math
import os
import random
from pathlib import Path

import torch

from experiment.alignment.budget_prepare import loader_loss, pre, _local_epoch, _accumulate
from experiment.alignment.budget_train import validate
from experiment.alignment.reference_train import distances, choose, clusters
from experiment.har.discover import guard
from experiment.order.train import PANELS, require, read
from experiment.submission.common import digest
from msl.datasets.pipeline import reconstruct_clients
from msl.run import write_json
from msl.split_learning.common import stable_seed

ROOT = Path("outputs/warm-v1")
ARMS = ("random10","first10","center10","random5","first5","center5")


def schedule(ids, ds, f, g, half, *, rounds=4):
    require(rounds > 0 and (not half or rounds % 2 == 0), rounds)
    if not half:
        return [list(ids) for _ in range(rounds)]
    require(len(ids)==10,ids)
    rng = random.Random(stable_seed("warm-v1",ds,f,g))
    rows = []
    for _ in range(rounds // 2):
        order = rng.sample(sorted(ids),10)
        rows.extend([sorted(order[:5]),sorted(order[5:])])
    return rows


def fresh(ds, pair, device):
    i,c = pair
    pre.set_client_seed(i)
    return pre.ClientClassifier(ds,c).to(device).train()


def first_epoch(ds,pair,device):
    model = fresh(ds,pair,device)
    loader, loss = loader_loss(ds,*pair,device)
    value = _local_epoch(model,loader,loss,pre.PRETRAIN_CONFIGS[ds],device)
    require(math.isfinite(value),"local loss")
    return model.encoder.cpu().state_dict()


def train(ds, indexed, ids, rows, state, device, *, observe=None):
    model = fresh(ds,indexed[ids[0]],device)
    if state is not None:
        model.encoder.load_state_dict(state)
    size = lambda tensors: sum(t.numel()*t.element_size() for t in tensors.values())
    payload,encoder_size = size(model.state_dict()),size(model.encoder.state_dict())
    common = {k:v.clone() for k,v in model.state_dict().items()}
    loaders = {c:loader_loss(ds,*indexed[c],device) for c in ids}
    history = []
    for selected in rows:
        sums,total,steps = {},0,0
        for cid in selected:
            model.load_state_dict(common)
            loader,loss = loaders[cid]
            x = _local_epoch(model,loader,loss,pre.PRETRAIN_CONFIGS[ds],device)
            require(math.isfinite(x),"joint loss")
            n = len(loader.dataset)
            _accumulate(sums,model.state_dict(),n)
            total += n
            steps += len(loader)
        for k,t in sums.items():
            common[k].copy_(t.div_(total) if t.is_floating_point() else t)
        history.append(dict(ids=selected,examples=total,steps=steps))
        if observe is not None:
            observe(len(history), common)
    model.load_state_dict(common)
    return model.encoder.cpu().state_dict(),dict(state_bytes=payload,encoder_bytes=encoder_size,history=history)


def prepare(ds,f,device):
    base,prior,groups,_,meta = validate(ds,f)
    dest = ROOT/ds/f"fold_{f}"
    stamp = dest/"ready.json"
    if stamp.exists():
        return
    require(meta["results"]["1"]["same"],prior)
    fp = (prior/"audit" if (prior/"audit").exists() else prior)/"local_1"/ds/"fingerprint.csv"
    require(digest(fp)==meta["results"]["1"]["fingerprint_sha256"],fp)
    center = choose(groups,ds,f,101,"centroid",distances(fp,groups),{})
    panel = base/"preparation"/ds
    data = torch.load(panel/"dataset.pt",map_location="cpu",mmap=True,weights_only=False)
    clients = reconstruct_clients(read(panel/"partition.json"),data)
    indexed = {c["client_id"]:(i,c) for i,c in enumerate(clients)}
    audits = {a:{} for a in ARMS[1:]}
    print("Prepare",ds,f,device,flush=True)
    for g,ids in clusters(groups).items():
        sources = {"first":ids[0],"center":center[g],"random":None}
        states = {c:first_epoch(ds,indexed[c],device) for c in sorted({ids[0],center[g]})}
        cache = {}
        for a in ARMS[1:]:
            half = a.endswith("5")
            src = sources[a.rstrip("015")]
            rows = schedule(ids,ds,f,g,half)
            if (half,src) not in cache:
                cache[half,src] = train(ds,indexed,ids,rows,states.get(src),device)
            model,audit = cache[half,src]
            folder = dest/a/"encoders"
            folder.mkdir(parents=True,exist_ok=True)
            path = folder/(ids[0]+".pt")
            require(not path.is_symlink(),path)
            torch.save(dict(client_id=ids[0],state_dict=model),path)
            for c in ids[1:]:
                link = folder/(c+".pt")
                if not link.exists():
                    link.symlink_to((panel/"encoders"/link.name).resolve(strict=True))
            audits[a][str(g)] = dict(**audit,source=src,sha256=digest(path))
            print(ds,f,g,a,src,flush=True)
    write_json(stamp,dict(dataset=ds,fold=f,device=str(device),fp_sha256=digest(fp),
               discovery=meta["discovery"],arms=audits))


if __name__=="__main__":
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument("ds",choices=PANELS)
    p.add_argument("--fold",type=int,nargs="+")
    args=p.parse_args()
    for f in args.fold or range(PANELS[args.ds]):
        device = guard("cpu" if args.ds=="cremad" else "cuda",fraction=.14 if args.ds=="pamap2" else .08,
                       min_mib=4000 if args.ds=="pamap2" else 2700)
        prepare(args.ds,f,device)
        if device.type=="cuda":
            torch.cuda.empty_cache()
