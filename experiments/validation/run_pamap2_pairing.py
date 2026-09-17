"""PAMAP2 weak-vs-aligned pairing diagnostic; official trainer stays weak-binding."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from MSL.training.config import build_stage3_config
import scheduling_probe as probe
from aligned_binding import AlignedWindowBinder, attach_source_indices

UNIT = "fold_08"
ROOT = Path("results-validation/pamap2-pairing-v1")
ROUNDS = 200
PAIRINGS = ("weak", "aligned")


def config(output_root):
    return build_stage3_config(dataset="pamap2", unit=UNIT, clients_per_modality=10,
        scheduler="ours", discovery_method="isodata", clients_per_round=3,
        seed=101, global_rounds=ROUNDS, eval_every=20, output_root=output_root,
        requested_device="cuda", resolved_device="cuda")


def train(root, pairing, condition):
    if pairing not in PAIRINGS:
        raise ValueError(pairing)
    args = SimpleNamespace(dataset="pamap2", unit=UNIT, budget=3, seed=101,
        rounds=ROUNDS, eval_every=20, device="cuda", output_root=str(root / pairing),
        fusion_groups="matched", eval_rng="conditional")
    cfg = config(root / pairing)

    def after_load(artifacts, loaded_cfg):
        attach_source_indices(artifacts.clients, Path(loaded_cfg.stage1_dir))

    def make_binder(batch_size, seed, artifacts, loaded_cfg):
        if pairing == "weak":
            return probe.CommonLabelBinder(batch_size, seed)
        return AlignedWindowBinder(batch_size, seed)

    with _patch_config(cfg):
        probe.run(args, condition, protocol_extra={
            "pairing": pairing,
            "role": "oracle_same_window_vs_official_weak_binding",
            "official_method": "common_label_weak_binding",
            "aligned_is_oracle_only": True,
            "stage3_rounds": ROUNDS,
            "steps_per_round": 1,
            "scope": "single_fold_seed_pairing_pilot_not_confirmatory",
        }, make_binder=make_binder, after_load=after_load)


def _patch_config(cfg):
    from unittest.mock import patch
    return patch.object(probe, "build_stage3_config", return_value=cfg)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("all", "train"), default="all")
    parser.add_argument("--pairing", choices=PAIRINGS)
    parser.add_argument("--condition", choices=probe.CONDITIONS)
    parser.add_argument("--output-root", type=Path, default=ROOT)
    args = parser.parse_args()
    root = args.output_root
    if not root.resolve().is_relative_to(Path("results-validation").resolve()) or root.resolve() == Path("results-validation").resolve():
        parser.error("output must be a dedicated child of results-validation")
    torch.set_num_threads(4)
    if args.phase == "train":
        if args.pairing is None or args.condition is None:
            parser.error("--pairing and --condition required for train")
        train(root, args.pairing, args.condition)
        return
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"refusing to overwrite: {root}")
    (root / "logs").mkdir(parents=True)
    (root / "experiment.json").write_text(json.dumps({
        "dataset": "pamap2", "unit": UNIT, "budget": 3, "seed": 101,
        "rounds": ROUNDS, "steps_per_round": 1, "pairings": list(PAIRINGS),
        "aligned_is_oracle_only": True, "official_method": "common_label_weak_binding",
        "reuse": "original_stage1_stage2_not_cleaned_cache",
    }, indent=2, ensure_ascii=False) + "\n")
    jobs = [(pairing, condition) for pairing in PAIRINGS for condition in probe.CONDITIONS]
    for pairing, condition in jobs:
        log = root / "logs" / f"train_{pairing}_{condition}.log"
        print(f"start {pairing} {condition}: {log}", flush=True)
        with log.open("w") as handle:
            subprocess.run([sys.executable, __file__, "--phase", "train",
                            "--pairing", pairing, "--condition", condition,
                            "--output-root", str(root)],
                           stdout=handle, stderr=subprocess.STDOUT, check=True)
        print(f"complete {pairing} {condition}", flush=True)
    for pairing in PAIRINGS:
        subprocess.run([sys.executable, "experiments/validation/summarize_probe.py",
                        "--output-root", str(root / pairing)], check=True)
    print("pairing pilot complete; aligned remains oracle-only", flush=True)


if __name__ == "__main__":
    main()
