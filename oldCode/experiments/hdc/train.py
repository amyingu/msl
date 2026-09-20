"""CLI for the HDC encoder Stage3 baseline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from MSL.config.device import resolve_device
from MSL.hdc.trainer import run_hdc_training
from MSL.hdc.selection import MODALITY_OUTPUT_ROOT, selection_path
from MSL.training.config import DATASETS, FORMAL_FUSION, build_stage3_config
from MSL.training.trainer import git_commit


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Static-HDC Stage3 encoder baseline (ours-isodata, server-only training).")
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--clients-per-modality", required=True, type=int)
    parser.add_argument("--unit", required=True)
    parser.add_argument("--clients-per-round", required=True, type=int)
    parser.add_argument("--steps-per-round", type=int, default=1)
    parser.add_argument("--global-rounds", type=int, default=200)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--device", default="cuda", help="HDC baseline uses the server GPU. Default: cuda")
    parser.add_argument("--results-root", default="results", help="Stage1/Stage2 artifact root.")
    parser.add_argument("--representation", choices=("modality",), default="modality")
    parser.add_argument("--selection-root", default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--save-checkpoint", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(args.threads)
    resolved = resolve_device(args.device)
    cfg = build_stage3_config(
        dataset=args.dataset,
        clients_per_modality=args.clients_per_modality,
        unit=args.unit,
        scheduler="ours",
        discovery_method="isodata",
        fusion=FORMAL_FUSION,
        clients_per_round=args.clients_per_round,
        steps_per_round=args.steps_per_round,
        seed=args.seed,
        eval_every=args.eval_every,
        results_root=args.results_root,
        output_root=args.output_root or MODALITY_OUTPUT_ROOT,
        requested_device=args.device,
        resolved_device=str(resolved),
        git_commit=git_commit(),
        global_rounds=args.global_rounds,
        save_checkpoint=args.save_checkpoint,
    )
    selected = None
    if args.representation == "modality":
        selected = json.loads(selection_path(args.selection_root or cfg.output_root, args.dataset, args.unit).read_text())
    result = run_hdc_training(cfg, modality_selection=selected)
    print(f"HDC Stage3 complete: output={result['output_dir']} device={resolved}")


if __name__ == "__main__":
    main()
