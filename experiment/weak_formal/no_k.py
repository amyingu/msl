"""Default unsupervised estimators with no candidate K grid on frozen fingerprints."""
from random import Random
from statistics import mean
import warnings

import numpy as np
import sklearn
from sklearn.cluster import AffinityPropagation, DBSCAN, HDBSCAN, MeanShift, OPTICS
from sklearn.metrics import adjusted_rand_score

from experiment.weak_formal.discovery import OUT, PANELS, SEEDS, _read_fp, digest, paths, read_csv, write_csv


def score(y, labels):
    assigned = set(labels) - {-1}
    noise = int(np.sum(labels == -1))
    ari = adjusted_rand_score(y, labels)
    return dict(pred_k=len(assigned),count_ok=int(len(assigned)==len(set(y))),noise=noise,
                exact=int(noise==0 and ari==1),ari=ari)


def main():
    rows = []
    reference = {(r['dataset'],int(r['fold']),int(r['seed'])):r['fingerprint']
                 for r in read_csv(OUT/'discovery.csv')}
    for ds,n in PANELS.items():
        for fold in range(n):
            root = paths(ds,fold)[1]/ds
            fp = root/'fingerprint.csv'
            ids,x = _read_fp(fp)
            truth = {r['client_id']:int(r['true_modality_id']) for r in read_csv(root/'formal_modality.csv')}
            for seed in SEEDS:
                assert digest(fp)==reference[ds,fold,seed]
                order = Random(seed).sample(range(len(ids)),len(ids))
                for model in (HDBSCAN(),DBSCAN(),OPTICS(),MeanShift(),AffinityPropagation(random_state=42)):
                    with warnings.catch_warnings(record=True) as notes:
                        warnings.simplefilter('always')
                        labels = model.fit_predict(x[order])
                    y = [truth[ids[i]] for i in order]
                    rows.append(dict(dataset=ds,fold=fold,seed=seed,method=type(model).__name__,
                         true_k=len(set(y)),**score(y,labels),sklearn=sklearn.__version__,
                         warning=' | '.join(str(w.message) for w in notes),
                         membership=' '.join(map(str,labels[np.argsort(order)]))))
    assert len(rows)==150
    write_csv(OUT/'no_k.csv',rows)
    summary = []
    for ds in (*PANELS,'all'):
        for method in sorted({r['method'] for r in rows}):
            group = [r for r in rows if r['method']==method and ds in ('all',r['dataset'])]
            summary.append(dict(dataset=ds,method=method,n=len(group),
                **{k:sum(r[k] for r in group) for k in ('count_ok','exact','noise')},
                ari=mean(r['ari'] for r in group),warnings=sum(bool(r['warning']) for r in group)))
    write_csv(OUT/'no_k_summary.csv',summary)


if __name__=='__main__':
    main()
