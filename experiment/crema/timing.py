"""Calibrate and replay CREMA-D on CPU, one held-out actor fold per process.

The clock starts at frozen features. Fold 0 measures the three encoder stages
and an intact training step. Later folds reuse those stage costs after checking
the encoder structure, and calibrate discovery, aggregation and server work
independently. The default root contains cremad/fold_0 through cremad/fold_4.
"""
import argparse
from collections import defaultdict
from pathlib import Path

from experiment.crema.source import ROOT
from experiment.har.metrics import CREMAD_FOLDS
from experiment.har.timing import run_fold, summarize


DATASET = "cremad"


def group_payloads(ctx, assignments):
    """Mirror the structural checks in msl.split_learning.aggregation.

    Each predicted group uploads one reference. Only complete, compatible
    copies are downloaded at startup. Later synchronizations transfer only
    averaged floating tensors, so in a mixed group the projection weights
    stay local while the projection bias and GRU are still shared.
    """
    import torch

    directory = ctx.source / ctx.dataset / "encoders"
    layouts, groups = {}, defaultdict(list)
    for cid, group in sorted(assignments.items()):
        state = torch.load(directory / f"{cid}.pt", map_location="cpu", weights_only=True)["state_dict"]
        layouts[cid] = {k: (v.shape, v.dtype, v.numel() * v.element_size()) for k, v in state.items()}
        groups[group].append(cid)

    downloads, sync = {}, defaultdict(int)
    for ids in groups.values():
        reference = layouts[ids[0]]
        for cid in ids[1:]:
            if layouts[cid] == reference:
                downloads[cid] = sum(size for _, _, size in reference.values())
        for key in set().union(*(layouts[cid] for cid in ids)):
            peers = [cid for cid in ids if key in layouts[cid]]
            tensors = {layouts[cid][key] for cid in peers}
            if len(peers) < 2 or len(tensors) != 1:
                continue
            _, dtype, size = tensors.pop()
            if dtype.is_floating_point:
                for cid in peers:
                    sync[cid] += size
    return dict(downloads=downloads, sync=dict(sync))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--root", type=Path, default=ROOT)
    source.add_argument("--summary-root", type=Path, help="Check and summarize all five completed folds")
    parser.add_argument("--fold", type=int, choices=range(CREMAD_FOLDS[DATASET]))
    parser.add_argument("--phase", choices=("profile", "replay"), default="profile")
    parser.add_argument("--wait", type=int, default=0, help="Seconds to wait for training stamps per seed")
    parser.add_argument("--cpu", type=int, help="Default 8 for profiling and 10 for replay")
    parser.add_argument("--monitor", type=int, default=9)
    ctx = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to retain all replay checks")
    if ctx.summary_root is not None:
        return summarize(ctx.summary_root, fold_counts=CREMAD_FOLDS)
    if ctx.fold is None:
        parser.error("Specify --fold for profiling or replay")
    if ctx.cpu is None:
        ctx.cpu = 8 if ctx.phase == "profile" else 10
    ctx.dataset = DATASET
    ctx.stage_source = ctx.root / DATASET / "fold_0" if ctx.fold else None
    ctx.root = ctx.root / DATASET / f"fold_{ctx.fold}"
    run_fold(ctx, group_payloads=group_payloads)


if __name__ == "__main__":
    main()
