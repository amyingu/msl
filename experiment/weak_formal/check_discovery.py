"""Audit the benchmark against the assignments actually used for training."""
from collections import Counter
from statistics import mean, median

import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from experiment.weak_formal.benchmark import METHODS, MODES
from experiment.weak_formal.discovery import (OUT, PANELS, SEEDS, _read_fp, digest,
                                               paths, read_csv, write_csv)


def main():
    rows = read_csv(OUT/"benchmark.csv")
    keys = Counter((r['dataset'],int(r['fold']),int(r['seed']),r['mode'],r['method']) for r in rows)
    expected = Counter((d,f,s,v,m) for d,n in PANELS.items() for f in range(n)
                       for s in SEEDS for v in MODES for m in METHODS)
    if keys != expected:
        raise ValueError("Incomplete or duplicate records")
    panels = {}
    for ds,n in PANELS.items():
        for fold in range(n):
            root = paths(ds,fold)[1]/ds
            fp = root/"fingerprint.csv"
            ids,_ = _read_fp(fp)
            actual = {r['client_id']:r['pred_cluster'] for r in read_csv(root/'discovery/assignments.csv')
                      if r['method']=='isodata'}
            truth = {r['client_id']:r['true_modality_id'] for r in read_csv(root/'formal_modality.csv')}
            panels[ds,fold] = digest(fp), [actual[i] for i in ids], [truth[i] for i in ids]
    for r in rows:
        sha, actual, truth = panels[r['dataset'],int(r['fold'])]
        if r['fingerprint'] != sha:
            raise ValueError("Changed fingerprint")
        r['same'] = 0
        if r['error']:
            continue
        y = r['membership'].split()
        if not np.allclose([adjusted_rand_score(truth,y), normalized_mutual_info_score(truth,y)],
                           [float(r['ari']),float(r['nmi'])]):
            raise ValueError("Invalid assignment")
        r['same'] = int(adjusted_rand_score(actual,y)==1)
    result = []
    for v in MODES:
        for m in METHODS:
            group = [r for r in rows if r['method']==m and r['mode']==v]
            valid = [r for r in group if not r['error']]
            result.append(dict(mode=v,method=m,n=len(group),valid=len(valid),
                correct_k=sum(int(r['count_ok']) for r in group),
                exact=sum(int(r['exact']) for r in group),same_as_training=sum(r['same'] for r in group),
                ari=mean(float(r['ari']) for r in valid) if valid else None,
                nmi=mean(float(r['nmi']) for r in valid) if valid else None,
                cpu_ms=median(float(r['cpu_ms']) for r in group)))
    write_csv(OUT/'discovery_audit.csv', result)


if __name__ == '__main__':
    main()
