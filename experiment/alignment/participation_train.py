"""Paired downstream runs for equal-volume participation comparisons."""
import argparse
import os
import time

from experiment.alignment.participation_prepare import ROOT, matches
from experiment.alignment.warm_train import panel as warm_panel, clusters, context, schedule
from experiment.alignment.sampling_train import control, train_one
from experiment.order.train import PANELS, read, require
from experiment.submission.common import digest
from msl.protocol import DATASETS, SEEDS


def panel(ds, f):
    base, prior, groups, catalog, warm, manifest = warm_panel(ds, f)
    dest = ROOT/ds/f"fold_{f}"
    meta = read(dest/"ready.json")
    require(meta["fp_sha256"] == manifest["fp_sha256"] and
            meta["warm_sha256"] == digest(warm/"ready.json") and
            meta["prior_sha256"] == digest(prior/"ready.json"), dest)
    reuse = read(prior/"ready.json")["results"]["3"]["same"]
    for g, ids in clusters(groups).items():
        for arm, half, rounds in (("full2",False,2), ("half8",True,8)):
            folder = dest/arm/"encoders"
            path = folder/(ids[0]+".pt")
            r = meta["arms"][arm][str(g)]
            require(r["sha256"] == digest(path) and r["source"] is None, path)
            require([h["ids"] for h in r["history"]] ==
                    schedule(ids, ds, f, g, half, rounds=rounds), arm)
            if half:
                require(r["prefix_match"] and r["history"][:4] ==
                        manifest["arms"]["random5"][str(g)]["history"], arm)
            elif r["full2_match"]:
                import torch
                state = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
                require(matches(state, prior/"local_3"/"encoders"/path.name), path)
            else:
                reuse = False
            for c in ids[1:]:
                name = c+".pt"
                require((folder/name).samefile(base/"preparation"/ds/"encoders"/name), name)
    sources = {"B": (prior,"local_1"), "C": (warm,"random5"),
               "D": (prior,"local_3") if reuse else (dest,"full2"), "E": (dest,"half8")}
    return base, groups, catalog, sources, meta, manifest


def specs(ds, f, inputs, seeds):
    base, groups, catalog, sources, _, _ = inputs
    refs = {g: ids[0] for g,ids in clusters(groups).items()}
    for s in seeds:
        folder, selected, ref, _ = control(ds, f, s, base, groups, catalog)
        for a, (root, name) in sources.items():
            enc = root/name/"encoders"
            spec = context(ds, f, s, name, refs, enc, digest(root/"ready.json"), folder)
            target = root/f"seed_{s}"/name
            yield s, a, ref, target, spec, (base,selected,catalog,enc,target,spec,"cuda"), refs


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=PANELS, required=True)
    p.add_argument("--seed", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    args = p.parse_args()
    ds = args.dataset
    DATASETS["pamap2"] = dict(DATASETS["pamap2"], host_inputs=True)
    for f in range(PANELS[ds]):
        end = time.monotonic()+5400
        while not (ROOT/ds/f"fold_{f}/ready.json").exists():
            require(time.monotonic()<end, ds)
            time.sleep(5)
        for _, a, ref, target, spec, params, refs in specs(ds,f,panel(ds,f),args.seed):
            if ROOT not in target.parents:
                require((target/"run.json").exists(), target)
            meta, _ = train_one(*params, reference_ids=refs)
            require(meta["batch_sha256"] == ref["batch_sha256"], target)
