"""Shuffle archived five-epoch fingerprints and replace the client names before discovery."""
from random import Random
from pathlib import Path

from sklearn.metrics import adjusted_rand_score

from experiment.order.plan import paths
from experiment.order.train import PANELS,require
from experiment.submission.common import read_csv,write_csv,digest
from msl.discovery.artifacts import _params,_read_fp
from msl.discovery.isodata_selection import search_isodata_thresholds
from msl.discovery.isodata import run_isodata
from msl.protocol import SEEDS

OUT = Path("experiment/weak_formal/results")


def main():
    rows = []
    for ds,n in PANELS.items():
        for f in range(n):
            panel = paths(ds,f)[1]/ds
            fp = panel/"fingerprint.csv"
            ids,x = _read_fp(fp)
            truth = {r["client_id"]:int(r["true_modality_id"]) for r in read_csv(panel/"formal_modality.csv")}
            for s in SEEDS:
                order = Random(s).sample(range(len(ids)),len(ids))
                matrix = x[order]
                cfg = search_isodata_thresholds(ds,matrix,[str(i) for i in range(len(ids))],"client")
                labels,_ = run_isodata(matrix,_params(cfg))
                ari = adjusted_rand_score([truth[ids[i]] for i in order],labels)
                rows.append(dict(dataset=ds,fold=f,seed=s,ari=ari,clusters=len(set(labels)),fingerprint=digest(fp)))
                print(ds,f,s,ari,flush=True)
    require(len(rows)==30,"incomplete panel")
    write_csv(OUT/"discovery.csv",rows)


if __name__=="__main__":
    main()
