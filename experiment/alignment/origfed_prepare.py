"""Discover clusters afresh and run balanced half-participation on original shards."""
import argparse
import os
from pathlib import Path

import torch

from experiment.alignment.audit_original import ARCHIVE
from experiment.alignment.budget_prepare import discover, class_centroid_distance, NUM_CLASSES
from experiment.alignment.warm_prepare import clusters, schedule, train, pre, first_epoch, fresh
from experiment.har.protocol import activate
from experiment.har.discover import guard
from experiment.order.train import PANELS, inputs, require, read
from experiment.submission.common import digest
from msl.datasets.pipeline import reconstruct_clients
from msl.run import write_json

ROOT = Path("outputs/origfed-v1")


def original(ds,f):
    if ds!="pamap2":
        activate(ds,f)
    source,groups,hashes,_ = inputs(ds,f)
    require(hashes==read(ARCHIVE/ds/f"fold_{f}/weights.json"),source)
    return source,groups,hashes


def prepare(ds,f):
    source,groups,hashes = original(ds,f)
    dest = ROOT/ds/f"fold_{f}"
    if (dest/"ready.json").exists():
        return
    device = guard("cpu" if ds=="cremad" else "cuda",
                   fraction=.14 if ds=="pamap2" else .08,min_mib=4000 if ds=="pamap2" else 2700)
    panel = source/ds
    data = torch.load(panel/"dataset.pt",map_location="cpu",mmap=True,weights_only=False)
    clients = reconstruct_clients(read(panel/"partition.json"),data)
    indexed = {c["client_id"]:(i,c) for i,c in enumerate(clients)}
    features = []
    for pair in indexed.values():
        enc = fresh(ds,pair,device).encoder
        enc.load_state_dict(first_epoch(ds,pair,device))
        x,y = pre.latent_table(enc,pair[1],pre.PRETRAIN_CONFIGS[ds].batch_size,device)
        features.append(class_centroid_distance(x,y,NUM_CLASSES[ds]))
    audit = discover(ds,list(indexed),features,dest,groups)
    write_json(dest/"discovery.json",audit)
    print("Discovery",ds,f,audit["ari"],flush=True)
    require(audit["same"],dest)
    records = {}
    folder = dest/"encoders"
    folder.mkdir(exist_ok=True)
    for g,ids in clusters(groups).items():
        state,report = train(ds,indexed,ids,schedule(ids,ds,f,g,True),None,device)
        path = folder/(ids[0]+".pt")
        require(not path.is_symlink(),path)
        torch.save(dict(client_id=ids[0],state_dict=state),path)
        for c in ids[1:]:
            link = folder/(c+".pt")
            if not link.exists():
                link.symlink_to((panel/"encoders"/link.name).resolve(strict=True))
        records[str(g)] = dict(**report,source=None,sha256=digest(path))
    write_json(dest/"ready.json",dict(hashes=hashes,groups=records,device=str(device),
                                     discovery=digest(dest/"discovery.json")))
    print("Ready",ds,f,flush=True)
    if device.type=="cuda":
        torch.cuda.empty_cache()


if __name__=="__main__":
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument("ds",choices=PANELS)
    p.add_argument("--fold",type=int,nargs="+")
    args=p.parse_args()
    for fold in args.fold or range(PANELS[args.ds]):
        prepare(args.ds,fold)
