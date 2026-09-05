"""Thin CLI for frozen Stage 3 No-D2D formal training."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from MSL.config.device import resolve_device
from MSL.discovery import FORMAL_METHODS
from MSL.training.config import DATASETS, FORMAL_FUSION, GLOBAL_CLIENT_ATTENTION_FUSION, SCHEDULERS, build_stage3_config
from MSL.training.trainer import git_commit, run_stage3_training


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run frozen Stage 3 No-D2D formal Split Learning training.", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=DATASETS, help="Dataset name.")
    parser.add_argument("--clients-per-modality", required=True, type=int, help="Number of clients per physical modality.")
    parser.add_argument("--unit", required=True, help="Formal repeat/fold unit.")
    parser.add_argument("--scheduler", required=True, choices=SCHEDULERS, help="random, ours, or Oracle-Modality reference.")
    parser.add_argument("--discovery-method", choices=FORMAL_METHODS, help="Required only with scheduler=ours.")
    parser.add_argument("--clients-per-round", type=int, required=True, help="Fixed client budget B per training round.")
    parser.add_argument("--steps-per-round", type=int, default=1, help="Fresh minibatch SL optimization steps performed after one client scheduling decision.")
    parser.add_argument("--global-rounds", type=int, default=200, help="Number of client scheduling rounds.")
    parser.add_argument("--seed", type=int, default=101, help="Training trajectory seed.")
    parser.add_argument("--eval-every", type=int, default=5, help="Convergence evaluation interval; 0 means final-only.")
    parser.add_argument("--global-client-attention", action="store_true", help="Restore the previous Stage3 fusion by adding a global client-token attention branch alongside hierarchical group attention.")
    parser.add_argument("--device", default="auto", help="Device request: auto, cpu, cuda, cuda:<id>, or mps.")
    parser.add_argument("--results-root", default="results", help="Root containing Stage1 partition and Stage2 discovery artifacts.")
    parser.add_argument("--output-root", default=None, help="Root for Stage3 outputs only; defaults to --results-root.")
    parser.add_argument("--save-checkpoint", action="store_true", help="Write checkpoint_final.pt for explicit re-evaluation.")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    resolved = resolve_device(args.device)
    fusion = GLOBAL_CLIENT_ATTENTION_FUSION if args.global_client_attention else FORMAL_FUSION
    cfg = build_stage3_config(
        dataset=args.dataset,
        clients_per_modality=args.clients_per_modality,
        unit=args.unit,
        scheduler=args.scheduler,
        discovery_method=args.discovery_method,
        fusion=fusion,
        clients_per_round=args.clients_per_round,
        steps_per_round=args.steps_per_round,
        seed=args.seed,
        eval_every=args.eval_every,
        results_root=args.results_root,
        output_root=args.output_root,
        requested_device=args.device,
        resolved_device=str(resolved),
        git_commit=git_commit(),
        global_rounds=args.global_rounds,
        save_checkpoint=args.save_checkpoint,
    )
    result = run_stage3_training(cfg)
    print(f"Stage3 formal training complete: output={result['output_dir']}")


if __name__ == "__main__":
    main()
