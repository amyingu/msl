"""Train on the same aligned downstream traces as random5."""
import argparse
import os
import time

from experiment.alignment.speed_prepare import ROOT, roster, calibration, clusters, panel
from experiment.alignment.reference_train import context
from experiment.alignment.sampling_train import control, train_one
from experiment.order.train import PANELS, read, require
from experiment.submission.common import digest
from msl.protocol import DATASETS, SEEDS


def inputs(ds,f,s,verified):
    base, _, groups, catalog, warm, _ = verified
    dest = ROOT/ds/f"fold_{f}"/f"seed_{s}"
    enc = dest/"encoders"
    stamp = dest/"ready.json"
    meta = read(stamp)
    params = calibration(ds,f,s,base)
    _, cpu, world, _ = params
    require(meta["warm_sha256"]==digest(warm/"ready.json") and
            meta["world"]==world.digest() and meta["cpu"]==cpu, stamp)
    refs = {}
    for g,ids in clusters(groups).items():
        refs[g] = ids[0]
        r = meta["groups"][str(g)]
        require([h["ids"] for h in r["history"]]==roster(ids,cpu),g)
        require(r["sha256"]==digest(enc/(ids[0]+".pt")),enc)
        for c in ids[1:]:
            require((enc/(c+".pt")).samefile(base/"preparation"/ds/"encoders"/(c+".pt")),c)
    folder, selected, ref, _ = control(ds,f,s,base,groups,catalog)
    spec = context(ds,f,s,"speed5",refs,enc,digest(stamp),folder)
    return (base,selected,catalog,enc,dest/"speed5",spec,"cuda"), refs, ref, folder, params, meta


if __name__=="__main__":
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",choices=PANELS,required=True)
    p.add_argument("--seed",type=int,nargs="+",choices=SEEDS,default=SEEDS)
    args=p.parse_args()
    ds=args.dataset
    DATASETS["pamap2"]=dict(DATASETS["pamap2"],host_inputs=True)
    for f in range(PANELS[ds]):
        verified = panel(ds,f)
        for s in args.seed:
            end=time.monotonic()+5400
            while not (ROOT/ds/f"fold_{f}/seed_{s}/ready.json").exists():
                require(time.monotonic()<end,ds)
                time.sleep(5)
            params,refs,ref,*_ = inputs(ds,f,s,verified)
            result,_ = train_one(*params,reference_ids=refs)
            require(result["batch_sha256"]==ref["batch_sha256"],ds)
