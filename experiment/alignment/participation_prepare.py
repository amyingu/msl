"""Check full-2 against the archive and extend balanced half-4 to half-8."""
import argparse
import os
from pathlib import Path

import torch

from experiment.alignment.warm_train import panel
from experiment.alignment.warm_prepare import schedule, train, clusters
from experiment.har.discover import guard
from experiment.order.train import PANELS, read, require
from experiment.submission.common import digest
from msl.datasets.pipeline import reconstruct_clients
from msl.run import write_json

ROOT = Path("outputs/participation-v1")


def matches(state, path):
    old = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
    return old.keys() == state.keys() and all(torch.equal(old[k], v.cpu()) for k,v in state.items())


def prepare(ds, f, device):
    dest = ROOT/ds/f"fold_{f}"
    stamp = dest/"ready.json"
    if stamp.exists():
        return
    base, prior, groups, _, warm, manifest = panel(ds, f)
    data_dir = base/"preparation"/ds
    data = torch.load(data_dir/"dataset.pt", map_location="cpu", mmap=True, weights_only=False)
    clients = reconstruct_clients(read(data_dir/"partition.json"), data)
    indexed = {c["client_id"]: (i,c) for i,c in enumerate(clients)}
    arms = {"full2": {}, "half8": {}}
    for g, ids in clusters(groups).items():
        name = ids[0]+".pt"
        prefix = warm/"random5"/"encoders"/name

        def observe(t, common):
            if t == 4:
                encoder = {k.removeprefix("encoder."): v for k,v in common.items()
                           if k.startswith("encoder.")}
                require(matches(encoder, prefix), prefix)

        for arm, half, rounds in (("full2",False,2), ("half8",True,8)):
            rows = schedule(ids, ds, f, g, half, rounds=rounds)
            state, record = train(ds, indexed, ids, rows, None, device,
                                  observe=observe if half else None)
            if half:
                require(record["history"][:4] == manifest["arms"]["random5"][str(g)]["history"], g)
            archive = prior/"local_3"/"encoders"/name
            equal = not half and matches(state, archive)
            folder = dest/arm/"encoders"
            folder.mkdir(parents=True, exist_ok=True)
            path = folder/name
            require(not path.is_symlink(), path)
            torch.save(dict(client_id=ids[0], state_dict=state), path)
            for c in ids[1:]:
                link = folder/(c+".pt")
                if not link.exists():
                    link.symlink_to((data_dir/"encoders"/link.name).resolve(strict=True))
            arms[arm][str(g)] = dict(**record, source=None, sha256=digest(path),
                                     full2_match=equal, prefix_match=half)
            print(ds, f, g, arm, "archive" if equal else "new", flush=True)
    write_json(stamp, dict(dataset=ds, fold=f, arms=arms, device=str(device),
                           fp_sha256=manifest["fp_sha256"], warm_sha256=digest(warm/"ready.json"),
                           prior_sha256=digest(prior/"ready.json")))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("ds", choices=PANELS)
    parser.add_argument("--fold", type=int, nargs="+")
    args = parser.parse_args()
    for fold in args.fold or range(PANELS[args.ds]):
        large = args.ds == "pamap2"
        device = guard("cpu" if args.ds=="cremad" else "cuda",
                       fraction=.14 if large else .08, min_mib=4000 if large else 2700)
        prepare(args.ds, fold, device)
        if device.type == "cuda":
            torch.cuda.empty_cache()
