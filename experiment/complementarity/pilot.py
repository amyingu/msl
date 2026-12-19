"""Controlled CPU screening of sensor complementarity, separate from the paper runs."""
import argparse
from copy import deepcopy
import csv
from itertools import combinations
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.metrics import adjusted_rand_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
import torch
from torch import nn

from experiment.complementarity.data import ROOT, digest
from msl.datasets.pipeline import split_clients
from msl.discovery.artifacts import _params
from msl.discovery.fingerprint import class_centroid_distance, standardize_fingerprints
from msl.discovery.isodata import run_isodata
from msl.discovery.isodata_selection import search_isodata_thresholds
from msl.models.server import Stage3Server
from msl.protocol import DATASETS, SEEDS
from msl.split_learning.aggregation import aggregate_predicted_clusters
from msl.split_learning.binding import CommonLabelBinder, WeakBatch
from msl.split_learning.scheduling import FixedBudgetGroupRoundRobinScheduler
from msl.split_learning.step import split_learning_step

VIEWS = {
    "dsads": ("dsads", ("acc","gyro","mag")),
    "pam_type": ("pamap2", ("acc","gyro","mag")),
    "pam_type_ag": ("pamap2", ("acc","gyro")),
    "pam_place": ("pamap2", ("hand","chest","ankle")),
    "pam_place_ag": ("pamap2", ("hand_ag","chest_ag","ankle_ag")),
    "mhealth": ("mhealth", ("acc","gyro","mag","ecg")),
    "uci_har": ("uci_har", ("acc","gyro")),
    "kuhar": ("kuhar", ("acc","gyro")),
    "iemocap": ("iemocap", ("audio","video","text")),
}
ROUNDS = 200
BATCH = 64


class SmallEncoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(width,128), nn.LayerNorm(128), nn.GELU(),
                                    nn.Linear(128,128))

    def forward(self, x, lengths=None):
        return self.layers(x)


def prepare(view, fold):
    dataset, names = VIEWS[view]
    path = ROOT / "features" / (dataset+".npz")
    with np.load(path) as data:
        pid, y = data["person"], torch.as_tensor(data["label"],dtype=torch.long)
        if dataset=="dsads":
            test_ids = [fold*2+1,fold*2+2]
        elif dataset=="kuhar":
            # Deterministic subject folds, shared by all modalities and seeds.
            cv = StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42)
            splits = list(cv.split(pid, y.numpy(), groups=pid))
            test_ids = np.unique(pid[splits[fold][1]]).tolist()
        else:
            if fold != 0:
                raise ValueError("one predefined split")
            test_ids = DATASETS[dataset]["test_ids"]
        te = np.isin(pid,test_ids)
        if set(pid[te])!=set(test_ids) or set(pid[~te]).intersection(pid[te]):
            raise ValueError("invalid holdout")
        x = []
        for name in names:
            a = torch.as_tensor(data[name],dtype=torch.float32)
            train = a[~te]
            a = (a-train.mean(0))/train.std(0).clamp_min(1e-6)
            if not torch.isfinite(a).all():
                raise ValueError(name)
            x.append((a[~te],a[te]))
    k = int(y.max())+1
    if len(torch.unique(y[~te]))!=k or torch.bincount(y[~te]).min()<10:
        raise ValueError("insufficient class support for 10 clients per stream")
    meta = dict(view=view,fold=fold,sha256=digest(path),train=int((~te).sum()),test=int(te.sum()),
                holdout=test_ids, train_counts=torch.bincount(y[~te],minlength=k).tolist(),
                test_counts=torch.bincount(y[te],minlength=k).tolist(),modalities=names,
                batch=BATCH,rounds=ROUNDS,seeds=list(SEEDS),torch=str(torch.__version__))
    return x,y[~te],y[te],k,meta


def fit_local(x, y, k, seed):
    torch.manual_seed(seed)
    enc = SmallEncoder(x.shape[1])
    model = nn.Sequential(enc,nn.Linear(128,k))
    opt = torch.optim.Adam(model.parameters(),lr=1e-3)
    for _ in range(5):
        for ids in torch.randperm(len(y)).split(BATCH):
            loss = nn.functional.cross_entropy(model(x[ids]),y[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()
    enc.eval()
    with torch.no_grad():
        f = class_centroid_distance(enc(x).numpy(),y.numpy(),k)
    return enc,f


def clients_and_groups(x, y, k, meta):
    clients, truth, fingerprints, refs = {}, {}, [], []
    for group,(train,_) in enumerate(x):
        indices = split_clients(y,10,42+group)
        if sorted(torch.cat(indices).tolist()) != list(range(len(y))):
            raise ValueError("partition")
        for j,idx in enumerate(indices):
            cid = f"client_{10*group+j:03d}"
            encoder,fp = fit_local(train[idx],y[idx],k,42+10*group+j)
            if j==0:
                refs.append(encoder)
            clients[cid] = SimpleNamespace(client_id=cid, labels=y[idx], samples=train[idx],
                                           sequence_lengths=None, encoder=refs[group])
            truth[cid] = group
            fingerprints.append(fp)
    matrix,_ = standardize_fingerprints(np.stack(fingerprints))
    cfg = search_isodata_thresholds(meta["view"], matrix, list(clients), "pilot")
    pred,_ = run_isodata(matrix, _params(cfg))
    meta["discovery"] = dict(ari=float(adjusted_rand_score(list(truth.values()),pred)),
                             groups=int(len(set(pred))), assignments=list(map(int,pred)))
    # Use the same reference initializations and true slots for every ablation.
    # This measures fusion separately from any error in discovery.
    return clients, truth


def batches(clients, groups, seed):
    q = len(set(groups.values()))
    scheduler = FixedBudgetGroupRoundRobinScheduler(groups,q,seed)
    binder = CommonLabelBinder(BATCH,seed)
    for _ in range(ROUNDS):
        ids = scheduler.sample_round()
        batch = binder.bind([clients[i] for i in ids])
        if batch.skipped_no_common_labels or [groups[i] for i in ids]!=list(range(q)):
            raise ValueError("missing group or class")
        yield batch


def run(keep, clients, groups, x, target, k, stream, seed):
    sub = {i:g for i,g in groups.items() if g in keep}
    active = {}
    for cid,g in sub.items():
        encoder = deepcopy(clients[cid].encoder)
        active[cid] = SimpleNamespace(client_id=cid,encoder=encoder,optimizer=torch.optim.AdamW(
            encoder.parameters(),lr=.001,weight_decay=1e-4))
    # Fixed slot count makes the initial server weights identical across all subsets.
    torch.manual_seed(seed)
    server = Stage3Server(k,.2,num_slots=len(x))
    opt = torch.optim.AdamW(server.parameters(),lr=.001,weight_decay=1e-4)
    gids = torch.tensor(keep)
    for t,b in enumerate(stream,1):
        w = WeakBatch([b.client_ids[i] for i in keep],b.common_labels,b.per_label_counts,
                      [b.samples[i] for i in keep],b.labels,[None]*len(keep),b.mask[:,list(keep)])
        result = split_learning_step(server,opt,active,w,None,5.,group_ids=gids)
        if result is None or result.updated_client_ids!=w.client_ids or not np.isfinite(result.loss):
            raise ValueError("skipped or invalid step")
        if t%10==0:
            aggregate_predicted_clusters(active,sub)
    if t!=ROUNDS:
        raise ValueError("incomplete")
    with torch.no_grad():
        hs = [active[f"client_{g*10:03d}"].encoder.eval()(x[g][1]) for g in keep]
        mask = torch.ones(len(target),len(keep),dtype=torch.bool)
        pred = server.eval()(torch.stack(hs,1),mask,gids).argmax(1)
        return dict(seed=seed,correct=int((pred==target).sum()),n=len(target),
                    accuracy=float((pred==target).double().mean()),
                    macro_f1=float(f1_score(target,pred,average="macro",zero_division=0)))


def pilot(view, fold, out):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    x,y,target,k,meta = prepare(view,fold)
    clients,groups = clients_and_groups(x,y,k,meta)
    name = f"{view}_{fold}"
    out.mkdir(parents=True,exist_ok=True)
    print(name,meta["discovery"],flush=True)
    with (out/(name+".json")).open("x") as audit:
        json.dump(meta,audit,indent=2)
    names = meta["modalities"]
    with (out/(name+".csv")).open("x",newline="") as f:
        writer = None
        for seed in SEEDS:
            stream = list(batches(clients,groups,seed))
            for size in range(1,len(x)+1):
                for keep in combinations(range(len(x)),size):
                    label = "+".join(names[i] for i in keep)
                    row = dict(view=view,fold=fold,inputs=label,
                               **run(keep,clients,groups,x,target,k,stream,seed))
                    if writer is None:
                        writer = csv.DictWriter(f,fieldnames=row,lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                    f.flush()
                    print(name,seed,label,round(100*row["accuracy"],3),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("view",choices=VIEWS)
    parser.add_argument("fold",type=int)
    parser.add_argument("--out",type=Path,default=ROOT/"verified")
    args = parser.parse_args()
    pilot(args.view,args.fold,args.out)
