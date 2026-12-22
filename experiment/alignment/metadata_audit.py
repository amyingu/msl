"""Offline visibility checks. No individual identities or sample keys are exported."""
from collections import defaultdict

import torch
from sklearn.metrics import adjusted_rand_score

from experiment.alignment.id_audit import OUT, PANELS, ROOT
from experiment.order.train import read, require
from experiment.submission.common import digest, read_csv, write_csv


def main():
    rows, splits = [], []
    for ds,n in PANELS.items():
        for f in range(n):
            base = ROOT/ds/f"fold_{f}"
            panel = base/"preparation"/ds
            meta = read(base/"discovery.json")
            truth = {r["client_id"]:int(r["true_modality_id"])
                     for r in read_csv(panel/"formal_modality.csv")}
            payload = torch.load(panel/"dataset.pt",map_location="cpu",mmap=True,weights_only=False)
            train,test = payload["train"],payload["test"]
            ids = read(panel/"tokens.json")
            require(set(ids["train"]).isdisjoint(ids["test"]),base)
            require(len(ids["train"])==len(train["labels"]),base)
            subjects = set(train["subject_ids"].tolist())
            heldout = set(test["subject_ids"].tolist())
            require(subjects.isdisjoint(heldout),base)
            part = read(panel/"partition.json")
            labels = train["labels"].tolist()
            classes = set(labels)
            covered = sum({labels[i] for i in c["sample_indices"]}==classes for c in part["clients"])
            splits.append(dict(dataset=ds,fold=f,train_subjects=len(subjects),test_subjects=len(heldout),
                               subject_overlap=len(subjects & heldout),token_overlap=0,
                               clients=len(truth),all_classes=covered))
            attributes = defaultdict(list)
            for cid in truth:
                path = panel/"encoders"/(cid+".pt")
                require(digest(path)==meta["artifacts"]["encoders/"+path.name],path)
                data = torch.load(path,map_location="cpu",weights_only=True)
                attributes["input_shape"].append(str(data["input_shape"]))
                attributes["encoder_type"].append(data["encoder_type"])
                attributes["state_bytes"].append(sum(t.numel()*t.element_size()
                                                     for t in data["state_dict"].values()))
            for name,values in attributes.items():
                rows.append(dict(dataset=ds,fold=f,field=name,distinct=len(set(values)),
                                 ari=adjusted_rand_score(list(truth.values()),values)))
    write_csv(OUT/"metadata.csv",rows)
    write_csv(OUT/"splits.csv",splits)


if __name__=="__main__":
    main()
