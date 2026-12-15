"""Check lossless D2D packing against an unsplit MSL update and next-panel handoff.

The CPU panel covers every legal cut at both server update counts. Optionally
check an audio convolution cut using all samples in the scheduled client pools
and the normal first-round batch size. The logical helper is not selected by
the wireless scheduler in this numerical test.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

from experiment.iemocap_loso import SESSIONS
from experiment.iemocap_system_cuts import verify
from experiment.iemocap_system_train import BASE
from experiment.submission.common import write_csv
from msl.protocol import SEEDS

OUTPUT = Path("outputs/iemocap-adaptive-v1/tables/cut_checks.csv")


def check(base, fold, seed, device, full_audio):
    rows = verify(base, fold, seed, pack_valid=True, full_audio=full_audio, device=device)
    for row in rows:
        row["device"] = device
        if row["valid_steps"] == row["padded_steps"]:
            if row["packed_bytes"] != row["dense_bytes"]:
                raise AssertionError("full-length and pooled tensors must stay dense")
        elif row["packed_bytes"] >= row["dense_bytes"]:
            raise AssertionError("expected a volume reduction on these padded sequences")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--fold", type=int, choices=SESSIONS, default=SESSIONS[0])
    parser.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    parser.add_argument("--full-audio", choices=("cuda", "cpu"), help="Also check the real first 32-sample batch")
    args = parser.parse_args()
    if args.full_audio == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    results = check(args.base, args.fold, args.seed, "cpu", False)
    print(f"Passed {len(results)} packed-wire CPU comparisons.", flush=True)
    if args.full_audio:
        full, = check(args.base, args.fold, args.seed, args.full_audio, True)
        results.append(full)
        print("Passed full audio comparison:", full, flush=True)
    write_csv(args.output, results)
