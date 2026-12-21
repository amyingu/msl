"""Compare cluster reference encoders on the archived adaptive schedule and ID stream."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import random

import numpy as np

from experiment.alignment.prepare import ROOT as ALIGNED, load_panel
from experiment.alignment.sampling_train import control, train_one
from experiment.order.train import PANELS, read, require
from experiment.submission.common import digest, read_csv
from msl.protocol import DATASETS, SEEDS
from msl.split_learning import aggregation, alignment, runner
from msl.split_learning.common import stable_seed

ROOT = Path("outputs/reference-v1")
POLICIES = ("first", "random", "validation", "centroid", "fedavg")


def clusters(groups):
    return {g: sorted(c for c in groups if groups[c] == g) for g in sorted(set(groups.values()))}


def distances(path, groups):
    rows = read_csv(path)
    ids = [r["client_id"] for r in rows]
    require(len(ids) == len(groups) and set(ids) == set(groups), path)
    features = {r["client_id"]: [float(x) for k, x in r.items() if k != "client_id"] for r in rows}
    result = {}
    for members in clusters(groups).values():
        x = np.array([features[c] for c in members], dtype=np.float64)
        require(x.shape[1] and np.isfinite(x).all(), path)
        d = np.linalg.norm(x - x.mean(axis=0), axis=1)
        result.update({c: float(v) for c, v in zip(members, d, strict=True)})
    return result


def choose(groups, ds, fold, seed, policy, distance, accuracy):
    """Use cluster membership and training-side information only."""
    require(policy in POLICIES, policy)
    refs = {}
    for g, members in clusters(groups).items():
        if policy == "random":
            rng = random.Random(stable_seed("reference-v1", ds, fold, seed, g))
            refs[g] = rng.choice(members)
        elif policy == "centroid":
            refs[g] = min(members, key=lambda c: (distance[c], c))
        elif policy == "validation":
            require(all(0 <= accuracy[c] <= 1 for c in members), "invalid validation scores")
            refs[g] = min(members, key=lambda c: (-accuracy[c], c))
        else:
            # FedAvg places the joint model in this slot for the ordinary broadcast.
            refs[g] = members[0]
    return refs


def configuration(base, ds, fold, groups, policy):
    panel = base / "preparation" / ds
    encoders = panel / "encoders"
    distance = distances(panel / "fingerprint.csv", groups)
    accuracy, signature = {}, None
    if policy in ("validation", "fedavg"):
        from experiment.alignment.reference_prepare import verify
        encoders, accuracy, signature = verify(base, ds, fold, groups, policy)
    return encoders, distance, accuracy, signature


def context(ds, fold, seed, policy, refs, encoders, signature, folder):
    return dict(dataset=ds, fold=fold, seed=seed, weights=policy, sampler="random",
                references={str(g): c for g,c in refs.items()}, preparation_sha256=signature,
                encoder_sha256={c: digest(encoders / f"{c}.pt") for c in refs.values()},
                control_sha256=digest(folder / "run.json"),
                modules={m.__name__: digest(Path(m.__file__)) for m in (aggregation, alignment, runner)})


def main(args):
    os.umask(0o077)
    DATASETS["pamap2"] = dict(DATASETS["pamap2"], host_inputs=True)
    for ds in args.dataset:
        for fold in range(PANELS[ds]):
            if args.fold is not None and fold not in args.fold:
                continue
            rel = Path(ds) / f"fold_{fold}"
            base = ALIGNED / rel
            groups, catalog = load_panel(base, ds, fold)
            for policy in args.policy:
                encoders, dist, acc, signature = configuration(base, ds, fold, groups, policy)
                for seed in args.seed:
                    refs = choose(groups, ds, fold, seed, policy, dist, acc)
                    folder, selected, ref, _ = control(ds, fold, seed, base, groups, catalog)
                    spec = context(ds, fold, seed, policy, refs, encoders, signature, folder)
                    target = ROOT / rel / f"seed_{seed}" / policy
                    meta, _ = train_one(base, selected, catalog, encoders, target, spec,
                                        args.device, reference_ids=refs)
                    require(all(meta[k] == ref[k] for k in ("batch_sha256", "seen_ids", "matched_rows")),
                            "changed common-ID training batches")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", nargs="+", choices=PANELS, default=list(PANELS))
    parser.add_argument("--fold", nargs="+", type=int)
    parser.add_argument("--seed", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--policy", nargs="+", choices=POLICIES[1:], default=POLICIES[1:])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    main(parser.parse_args())
