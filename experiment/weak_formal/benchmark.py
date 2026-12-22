"""Compare discovery rules on frozen training fingerprints, without test samples."""
import csv
from concurrent.futures import ProcessPoolExecutor
from random import Random
from statistics import mean, median
from time import process_time

import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from experiment.submission.discovery import cluster
from experiment.weak_formal.discovery import (OUT, PANELS, SEEDS, _read_fp, _params,
    digest, paths, read_csv, run_isodata, search_isodata_thresholds, write_csv)

METHODS = ("isodata", "kmeans_sil", "ward_sil", "gmm_bic", "kmeans_true_k", "random_true_k")
MODES = ("full", "adjacent", "subset", "noise_05", "noise_10")


def variants(x, columns, seed):
    adjacent = [j for j, col in enumerate(columns) if int(col.split('_')[2]) == int(col.split('_')[1])+1]
    assert len(adjacent)*(len(adjacent)+1)//2 == x.shape[1]
    subset = np.random.default_rng(seed).choice(x.shape[1], len(adjacent), replace=False)
    noise = np.random.default_rng(seed+10000).standard_normal(x.shape).astype(np.float32)
    return dict(full=x, adjacent=x[:, adjacent], subset=x[:, sorted(subset)],
                noise_05=x+0.5*noise, noise_10=x+noise)


def predict(ds, x, method, seed, known_k=None):
    ids = list(map(str, range(len(x))))
    if method == "isodata":
        cfg = search_isodata_thresholds(ds, x, ids, "client")
        return run_isodata(x, _params(cfg))[0]
    if method == "random_true_k":
        return np.random.default_rng(seed).permutation(np.arange(len(x)) % known_k)
    return cluster(ds, x, ids, method, known_k)


def trial(key):
    ds, fold, seed, mode = key
    root = paths(ds, fold)[1]/ds
    fp = root/"fingerprint.csv"
    ids, x = _read_fp(fp)
    with fp.open() as stream:
        columns = next(csv.reader(stream))[1:]
    order = Random(seed).sample(range(len(ids)), len(ids))
    matrix = variants(x[order], columns, seed)[mode]
    truth = {r["client_id"]: int(r["true_modality_id"]) for r in read_csv(root/"formal_modality.csv")}
    y = np.array([truth[ids[i]] for i in order])
    k = len(set(y))
    rows = []
    for method in METHODS:
        start = process_time()
        try:
            labels = np.asarray(predict(ds, matrix, method, seed, k if method.endswith("true_k") else None))
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            error = str(exc)
            labels = None
        elapsed = process_time()-start
        row = dict(dataset=ds, fold=fold, seed=seed, mode=mode, dim=matrix.shape[1],
                   method=method, true_k=k, predicted_k=None, count_ok=0, exact=0,
                   ari=None, nmi=None, cpu_ms=elapsed*1000, fingerprint=digest(fp),
                   membership="", error="")
        if labels is None:
            row["error"] = error
        else:
            ari = adjusted_rand_score(y, labels)
            canonical = dict.fromkeys(labels[np.argsort(order)])
            mapping = {c:i for i,c in enumerate(canonical)}
            row.update(predicted_k=len(set(labels)), count_ok=int(len(set(labels))==k),
                       exact=int(ari==1), ari=ari, nmi=normalized_mutual_info_score(y, labels),
                       membership=" ".join(str(mapping[c]) for c in labels[np.argsort(order)]))
        rows.append(row)
    print(*key, flush=True)
    return rows


def main():
    jobs = [(ds,f,s,m) for m in MODES for ds,n in PANELS.items() for f in range(n) for s in SEEDS]
    with ProcessPoolExecutor(max_workers=10) as pool:
        rows = [r for batch in pool.map(trial, jobs) for r in batch]
    assert len(rows)==900
    write_csv(OUT/"benchmark.csv", rows)
    summary = []
    for ds in PANELS:
        for mode in MODES:
            for method in METHODS:
                group = [r for r in rows if (r["dataset"],r["mode"],r["method"])==(ds,mode,method)]
                valid = [r for r in group if not r["error"]]
                summary.append(dict(dataset=ds,mode=mode,method=method,n=len(group),valid=len(valid),
                    count_ok=sum(r["count_ok"] for r in valid), exact=sum(r["exact"] for r in valid),
                    ari=mean(r["ari"] for r in valid) if valid else None,
                    nmi=mean(r["nmi"] for r in valid) if valid else None,
                    cpu_ms=median(r["cpu_ms"] for r in group)))
    write_csv(OUT/"benchmark_summary.csv", summary)


if __name__ == "__main__":
    main()
