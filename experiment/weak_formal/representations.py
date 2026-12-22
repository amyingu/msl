"""Frozen training-only client representation comparison."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from random import Random

import numpy as np
import torch
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from experiment.har.protocol import activate
from experiment.weak_formal.benchmark import predict
from experiment.weak_formal.discovery import OUT, PANELS, SEEDS, _read_fp, digest, paths, write_csv
from msl.datasets.pipeline import reconstruct_clients
from msl.discovery.encoder_pretraining import ClientClassifier, latent_table, set_client_seed
from msl.discovery.fingerprint import class_centroid_distance, standardize_fingerprints


def statistics(item, sequence_first):
    x = item["samples"].float()
    if sequence_first:
        x = x.transpose(1, 2)
    lengths = item.get("sequence_lengths")
    if lengths is None:
        lengths = torch.full((len(x),), x.size(-1))
    n = lengths.reshape(-1,1,1)
    assert (n > 0).all() and (n <= x.size(-1)).all()
    mask = torch.arange(x.size(-1)) < n
    x = x.masked_fill(~mask,0)
    mu = x.sum(-1,keepdim=True)/n
    std = (((x-mu).square()*mask).sum(-1,keepdim=True)/n).sqrt()
    rms = (x.square().sum(-1,keepdim=True)/n).sqrt()
    diff = (x.diff(dim=-1).abs()*mask[:,:,1:]).sum(-1,keepdim=True)/(n-1).clamp_min(1)
    return torch.cat([mu,std,rms,diff],dim=-1).numpy()


def compact(x):
    # Preserve pairwise Euclidean distances for K-means and Ward.
    if x.shape[1] <= 10000:
        return x
    a = x.astype(np.float64)
    a -= a.mean(0)
    w,v = np.linalg.eigh(a @ a.T)
    return (v*np.sqrt(w.clip(min=0))).astype(np.float32)


def extract(ds, fold):
    torch.set_num_threads(1)
    if ds != 'pamap2':
        activate(ds,fold)
    root = paths(ds,fold)[1]/ds
    partition = json.loads((root/'partition.json').read_text())
    data = torch.load(root/'dataset.pt',map_location='cpu',weights_only=False,mmap=True)
    clients = reconstruct_clients(partition,data)
    ids, archive = _read_fp(root/'fingerprint.csv')
    assert ids == [c['client_id'] for c in clients]
    ckpts = [root/'encoders'/f'{cid}.pt' for cid in ids]
    states = [torch.load(p,map_location='cpu',weights_only=False)['state_dict'] for p in ckpts]
    common = [k for k,t in states[0].items() if all(k in s and s[k].shape==t.shape for s in states)]
    features = []
    for i,(item,state) in enumerate(zip(clients,states,strict=True)):
        set_client_seed(i)
        encoder = ClientClassifier(ds,item).encoder
        keys = [k for k,_ in encoder.named_parameters() if k in common]
        initial = torch.cat([encoder.state_dict()[k].flatten() for k in keys])
        final = torch.cat([state[k].flatten() for k in keys])
        encoder.load_state_dict(state)
        z,y = latent_table(encoder,item,64,device='cpu')
        classes = partition['num_classes']
        stats = statistics(item,ds=='cremad')
        raw = stats.reshape(len(y),-1)
        raw_z = (raw-raw.mean(0))/raw.std(0).clip(min=1e-6)
        centers = np.stack([z[y==j].mean(0) for j in range(classes)])
        features.append(dict(input_stats=np.r_[stats.mean((0,1)),stats.std((0,1))],
            input_distance=class_centroid_distance(raw_z,y,classes)/np.sqrt(raw.shape[1]),
            initial=initial.numpy(), weights=final.numpy(), update=(final-initial).numpy(),
            latent_mean=z.mean(0),centroids=centers.ravel(),
            fingerprint=class_centroid_distance(z,y,classes)))
        if ds!='cremad':
            features[-1]['channel_stats']=np.r_[raw.mean(0),raw.std(0)]
    matrices = {k:standardize_fingerprints(np.stack([a[k] for a in features]))[0] for k in features[0]}
    err = np.abs(archive-matrices['fingerprint']).max()
    print(ds,fold,'max fingerprint deviation',err,flush=True)
    matrices['archived']=archive
    truth = np.array([c['true_modality_id'] for c in clients])
    rows = []
    for name,x in matrices.items():
        a = compact(x)
        for seed in SEEDS:
            order = Random(seed).sample(range(len(ids)),len(ids))
            for method in ('kmeans_sil','ward_sil'):
                labels = predict(ds,a[order],method,seed)
                ari = adjusted_rand_score(truth[order],labels)
                rows.append(dict(dataset=ds,fold=fold,seed=seed,representation=name,method=method,
                    dim=x.shape[1],true_k=len(set(truth)),pred_k=len(set(labels)),exact=int(ari==1),
                    ari=ari,nmi=normalized_mutual_info_score(truth[order],labels),
                    membership=' '.join(map(str,labels[np.argsort(order)]))))
    meta = dict(dataset=ds,fold=fold,clients=len(ids),max_abs_error=err,
        partition=digest(root/'partition.json'),fingerprint=digest(root/'fingerprint.csv'),
        checkpoints=sha256(''.join(map(digest,ckpts)).encode()).hexdigest())
    print(ds,fold,'done',flush=True)
    return rows,meta


def panel(key):
    return extract(*key)


def main():
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(panel,[(ds,f) for ds,n in PANELS.items() for f in range(n)]))
    rows = [r for group,_ in results for r in group]
    write_csv(OUT/'representations.csv',rows)
    write_csv(OUT/'representation_sources.csv',[m for _,m in results])
    summary = []
    for ds,method,name in sorted(set((r['dataset'],r['method'],r['representation']) for r in rows)):
        group = [r for r in rows if (r['dataset'],r['method'],r['representation'])==(ds,method,name)]
        summary.append(dict(dataset=ds,method=method,representation=name,dim=group[0]['dim'],
            n=len(group),count_ok=sum(r['true_k']==r['pred_k'] for r in group),
            exact=sum(r['exact'] for r in group),ari=np.mean([r['ari'] for r in group]),
            nmi=np.mean([r['nmi'] for r in group])))
    write_csv(OUT/'representation_summary.csv',summary)


if __name__=='__main__':
    main()
