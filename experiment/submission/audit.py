"""Compare prepared subject splits and search for exact duplicate test windows."""
import hashlib
import json

import torch

from msl.datasets.pipeline import _mhealth, MHEALTH_COLUMNS
from msl.protocol import DATASETS
from .common import SOURCE, ROOT, DATA, export_json


def fingerprints(x):
    return {hashlib.sha256(t.numpy().tobytes()).digest() for t in x}


def audit():
    results = {}
    for ds in DATA:
        source = SOURCE / ds
        data = torch.load(source/"dataset.pt",map_location="cpu",weights_only=False,mmap=True)
        train, test = data["train"], data["test"]
        spec = DATASETS[ds]
        row = dict(train=len(train["labels"]), test=len(test["labels"]), overlaps={})
        assert set(train["labels"].unique().tolist()) == set(test["labels"].unique().tolist()) == set(range(spec["num_classes"]))
        if "subject_ids" in train:
            for split, key in [(train, "train_ids"),(test, "test_ids")]:
                row[key] = sorted(split["subject_ids"].unique().tolist())
                assert row[key] == sorted(spec[key])
            assert set(row["train_ids"]).isdisjoint(row["test_ids"])
        for name, a, b in zip(data["modality_names"], train["modalities"], test["modalities"]):
            row["overlaps"][name] = len(fingerprints(a) & fingerprints(b))
        part = json.loads((source/"partition.json").read_text())
        for first in range(0,len(part["clients"]),10):
            idx = [j for client in part["clients"][first:first+10] for j in client["sample_indices"]]
            assert sorted(idx) == list(range(row["train"]))
        if ds == "mhealth":
            assert sorted(sum(MHEALTH_COLUMNS.values(), [])) == list(range(23))
            fresh = _mhealth(spec)
            for split in ["train","test"]:
                for key in ("subject_ids","labels"):
                    assert torch.equal(fresh[split][key],data[split][key])
                for x,y in zip(fresh[split]["modalities"],data[split]["modalities"]):
                    torch.testing.assert_close(x,y,atol=1e-5,rtol=1e-5)
            row["raw_rebuilt"] = True
        print(ds,row)
        results[ds] = row
    export_json(ROOT/"split_audit.json",results)


if __name__ == "__main__":
    audit()
