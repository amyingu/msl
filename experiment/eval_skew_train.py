"""CPU-only extension for an existing client partition, with terminal evaluation."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import time
from unittest.mock import patch
import json

os.environ['CUDA_VISIBLE_DEVICES'] = ''
import torch
from msl.baselines import federated
from msl.evaluation.csv import validate_formal_csv
from msl.split_learning import runner
from msl.split_learning.common import _load_assignments

BASE = Path("outputs/optimized-v1/dir1_42")
ROOT = Path("outputs/paper-eval-v2/skew")
NAMES = ("uci_har", "mhealth", "pamap2")


def run(dataset, method):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    prep = BASE / "preparation"
    results = ROOT / "training/M1"
    args = (dataset,method,101,prep,results)
    kw = dict(device="cpu",rounds=200,eval_every=200)
    path = results / dataset / method / "seed_101.csv"
    if path.exists():
        raise FileExistsError(path)
    start = time.time()
    print(dataset, method, kw, torch.__version__, time.ctime(),flush=True)

    # RandomSL consumes only the integer participant budget from assignments.
    # ISODATA is undefined for a missing-class partition, so use the robust count.
    def budget(source, name):
        if name != "isodata":
            raise ValueError(name)
        return _load_assignments(source, "robust")

    seen = []
    target = runner if method == "random" else federated
    step = "split_learning_step" if method=="random" else "_local_update"
    orig = getattr(target,step)
    def monitor(*a,**k):
        x = orig(*a, **k)
        seen.append(x is not None)
        if len(seen) in (1, 5, 10) or len(seen)%50 == 0:
            print("step",len(seen),time.ctime(),round(time.time()-start,2),flush=True)
        return x
    with patch.object(target,step,monitor):
        if method == "random":
            with patch.object(runner,"_load_assignments",budget):
                output = runner.train_formal(*args,**kw)
        else:
            output = federated.train_federated(*args,budget_source="robust",**kw)
    results = validate_formal_csv(output,**{k:kw[k] for k in ("rounds","eval_every")})
    meta = dict(dataset=dataset,method=method,source=str(prep),seed=101,device="cpu",
                budget_source="robust",threads=torch.get_num_threads(),torch=torch.__version__,
                eval_every=200,rounds=200,step=step,step_calls=len(seen),skipped_steps=seen.count(False),
                elapsed_s=time.time()-start)
    with output.with_suffix(".run.json").open("x") as f:
        json.dump(meta,f,indent=2)
    print("done", results[-1], time.ctime(),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset",choices=NAMES)
    p.add_argument("method",choices=("fedavg_lf","cool_inspired","random"))
    a = p.parse_args()
    run(a.dataset,a.method)
