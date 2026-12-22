"""Secondary float64 sensitivity run, preserving the original float32 results."""
import numpy as np
from sklearn.metrics import adjusted_rand_score
from msl.discovery.clusterers import run_gmm_bic
from experiment.weak_formal.discovery import OUT, Random, _read_fp, paths, read_csv, write_csv


def main():
    rows = []
    for r in read_csv(OUT/"benchmark.csv"):
        if r["mode"] != "full" or r["method"] != "gmm_bic":
            continue
        ds, f, seed = r["dataset"], int(r["fold"]), int(r["seed"])
        panel = paths(ds,f)[1]/ds
        ids,x = _read_fp(panel/"fingerprint.csv")
        order = Random(seed).sample(range(len(ids)),len(ids))
        truth = {t["client_id"]: t["true_modality_id"] for t in read_csv(panel/"formal_modality.csv")}
        row = dict(dataset=ds,fold=f,seed=seed,ari32=r["ari"],ari64=None,k64=None,error="")
        try:
            labels,_ = run_gmm_bic(x[order], double_precision=True)
            row.update(ari64=adjusted_rand_score([truth[ids[i]] for i in order],labels),k64=len(set(labels)))
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            row.update(error=str(exc))
        rows.append(row)
    assert len(rows)==30
    write_csv(OUT/"gmm_precision.csv",rows)
    print(sum(not r["error"] for r in rows),sum(r["ari64"]==1 for r in rows))


if __name__=="__main__":
    main()
