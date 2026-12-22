"""Replay original cycle and train single-slot controls on identical local draws."""
import argparse
import gc
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from experiment.alignment.origfed_prepare import ARCHIVE, original
from experiment.har.discover import guard
from experiment.order.train import PANELS, LIMITS, selection, read, require
from experiment.submission.common import digest
from msl.protocol import DATASETS, SEEDS
from msl.run import write_json
from msl.split_learning import runner

ROOT = Path("outputs/probe-v1")


def run(ds,f,s,source,groups,slot):
    archive = ARCHIVE/ds/f"fold_{f}"/f"seed_{s}"/"cycle"
    plan,sig = selection(archive,ds,f,s,"cycle",groups)
    old = read(archive/"run.json")
    require(old["selection_sha256"]==sig and old["curve_sha256"]==digest(archive/"curve.csv")
            and old["weights_sha256"]==digest(archive.parent.parent/"weights.json"),archive)
    dest = ROOT/ds/f"fold_{f}"/f"seed_{s}"/("joint" if slot is None else str(slot))
    stamp = dest/"run.json"
    if stamp.exists():
        return
    dest.mkdir(parents=True,exist_ok=True)
    fraction,minimum = (.165,4700) if ds=="pamap2" else LIMITS[ds]
    guard("cuda",fraction=fraction,min_mib=minimum)
    print("Train",ds,f,s,slot,flush=True)
    clients = {}
    names = runner.read_true_modality(source/ds/"formal_modality.csv")
    name = None if slot is None else names[plan[0][slot]][1]
    load, test, evaluate = runner._load_clients, runner.test_payload, runner.evaluate_complete_model
    selected = plan if slot is None else [(ids[slot],) for ids in plan]
    calls = iter(plan)
    captured = {}

    def load_clients(*args):
        all_clients = load(*args)
        clients.update({c.client_id:c for c in all_clients})
        return all_clients if slot is None else [c for c in all_clients if groups[c.client_id]==slot]

    def test_data(payload):
        data = test(payload)
        if name is not None:
            data["modality_names"] = [name]
        return data

    class Single(runner.CommonLabelBinder):
        def bind(self, active):
            ids = next(calls)
            require(active[0].client_id==ids[slot],ids)
            batch = super().bind([clients[c] for c in ids])
            for key in ("client_ids","samples","sequence_lengths"):
                setattr(batch,key,[getattr(batch,key)[slot]])
            batch.mask = batch.mask[:,slot:slot+1]
            return batch

    def measure(**kw):
        nonlocal count
        count += 1
        if count!=21:
            return evaluate(**kw)
        server = kw["server"]
        forward = server.forward_projected
        logits,features = [],[]

        def record(z,mask,gids):
            pred = forward(z,mask,gids)
            logits.append(pred.detach().cpu())
            features.append(z.detach().cpu())
            captured["gids"] = gids.cpu()
            return pred

        with patch.object(server,"forward_projected",record):
            result = evaluate(**kw)
        captured.update(labels=kw["test_payload"]["label"].cpu(),logits=torch.cat(logits),
                        names=kw["test_payload"]["modality_names"])
        if slot is None:
            captured.update(features=torch.cat(features),state={k:v.detach().cpu()
                            for k,v in server.state_dict().items()})
        return result

    count = 0
    with TemporaryDirectory(dir=dest) as temp, patch.multiple(runner,_load_clients=load_clients,
            test_payload=test_data,evaluate_complete_model=measure,
            CommonLabelBinder=runner.CommonLabelBinder if slot is None else Single):
        out = runner.train_formal(ds,"isodata",s,source,Path(temp),"cuda",selection_plan=selected)
        (dest/"curve.csv").write_bytes(out.read_bytes())
    require(count==21,dest)
    if slot is None:
        require(digest(dest/"curve.csv")==old["curve_sha256"],dest)
    torch.save(captured,dest/"test.pt")
    write_json(stamp,dict(slot=slot,name=name,selection=sig,archive=digest(archive/"run.json"),
               curve=digest(dest/"curve.csv"),test=digest(dest/"test.pt")))
    print("Done",ds,f,s,slot,flush=True)


if __name__=="__main__":
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",choices=PANELS,required=True)
    p.add_argument("--seed",type=int,nargs="+",choices=SEEDS,default=SEEDS)
    args=p.parse_args()
    ds=args.dataset
    DATASETS["pamap2"]=dict(DATASETS["pamap2"],host_inputs=True)
    for f in range(PANELS[ds]):
        source,groups,_ = original(ds,f)
        for s in args.seed:
            for slot in [None,*sorted(set(groups.values()))]:
                run(ds,f,s,source,groups,slot)
                gc.collect()
                torch.cuda.empty_cache()
