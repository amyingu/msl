"""Check the held-out probes against unmodified ISODATA and recorded GPU scores."""
from __future__ import annotations

import argparse
from pathlib import Path
import tempfile

import torch

from experiment.har.discover import guard
from experiment.order.train import (LIMITS, PANELS, POLICIES, ROOT, identical, inputs,
                                    require, selection)
from msl.evaluation.csv import validate_formal_csv
from msl.run import write_json
from msl.split_learning.runner import train_formal


def audit(root, ds, device):
    fold, seed = 0, 101
    fraction, minimum = LIMITS[ds]
    guard(device, fraction=fraction, min_mib=minimum)
    source, groups, _, refs = inputs(ds, fold)
    directory = root / ds / f"fold_{fold}/seed_{seed}"
    reference = validate_formal_csv(refs[seed])[:2]
    runs, matches = {}, {}
    # Test the original scheduler against the explicit schedule with probes twice.
    # Also re-evaluate all CREMA-D orders because those runs predate the RNG fix.
    variants = ["ordinary", "shuffle"] * 2
    if ds == "cremad" and device == "cuda":
        variants.extend(POLICIES[1:])
    with tempfile.TemporaryDirectory() as name:
        for i, variant in enumerate(variants):
            folder = directory / ("shuffle" if variant == "ordinary" else variant)
            rounds = 200 if variant == "fast" else 10
            plan, probes = None, None
            if variant != "ordinary":
                schedule, _ = selection(folder, ds, fold, seed, variant, groups)
                plan, probes = schedule[:rounds], []
            result = train_formal(ds, "isodata", seed, source, Path(name) / str(i), device,
                                  rounds=rounds, selection_plan=plan, early_scores=probes)
            key = f"{i}_{variant}"
            runs[key] = scores = validate_formal_csv(result, rounds)
            print(ds, key, scores[-1], flush=True)
            if variant in ("ordinary", "shuffle"):
                matches[key + "_vs_control"] = identical(scores, runs["0_ordinary"])
            if device == "cuda":
                matches[key + "_vs_record"] = identical(scores, validate_formal_csv(folder / "curve.csv")[:len(scores)])
                if probes is not None:
                    early = validate_formal_csv(folder / "early.csv", 10, 1)
                    matches[key + "_early"] = identical([scores[0], *probes, scores[1]], early)
    if device == "cuda":
        matches["reference"] = identical(runs["0_ordinary"], reference)
    report = root / f"check_probes_{device}_{ds}.json"
    write_json(report, dict(dataset=ds, fold=fold, seed=seed, device=device, torch=str(torch.__version__),
                            original=reference, checkpoints=runs, checks=matches, passed=all(matches.values())))
    require(all(matches.values()), report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--dataset", choices=tuple(PANELS), action="append")
    args = parser.parse_args()
    for dataset in args.dataset or ("dsads",):
        audit(args.root, dataset, args.device)
        if args.device == "cuda":
            torch.cuda.empty_cache()
