"""Run the fixed 69-job comparison matrix, with validated completion markers."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from MSL.hdc.paths import hdc_run_dir
from MSL.hdc.selection import MODALITY_OUTPUT_ROOT, MODALITY_PROTOCOL_NAME, selection_path
from MSL.training.config import FORMAL_BUDGETS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--representation", choices=("modality",), default="modality")
    parser.add_argument("--selection-root", default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--probe", action="store_true", help="One complete 200-round run per dataset")
    parser.add_argument("--datasets", nargs="+", default=list(FORMAL_BUDGETS), choices=list(FORMAL_BUDGETS))
    args = parser.parse_args()
    root = Path(args.output_root or MODALITY_OUTPUT_ROOT)
    protocol = MODALITY_PROTOCOL_NAME
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    jobs = []
    for dataset in args.datasets:
        n = 8 if dataset == "pamap2" else 5
        prefix = "repeat" if dataset == "uci_har" else "fold"
        for i in range(1, (1 if args.probe else n) + 1):
            for budget in FORMAL_BUDGETS[dataset][:1] if args.probe else FORMAL_BUDGETS[dataset]:
                jobs.append((dataset, f"{prefix}_{i:02d}", budget))
    for number, (dataset, unit, budget) in enumerate(jobs, 1):
        out = hdc_run_dir(root, dataset, 10, budget, unit, "ours", "isodata", "group_attention", 101)
        done = out / "metrics_final.json"
        if done.exists():
            payload = json.loads(done.read_text())
            summary = json.loads((out / "run_summary.json").read_text())
            config = json.loads((out / "config.json").read_text())
            if args.representation == "modality":
                selected = json.loads(selection_path(args.selection_root or root, dataset, unit).read_text())
                if selected != json.loads((out / "modality_selection.json").read_text()):
                    raise RuntimeError(f"selection changed since training: {out}")
            if (payload.get("protocol_version") != protocol or not payload.get("training_completed")
                or payload.get("round") != 200 or payload.get("optimizer_updates") != 200
                or config.get("results_root") != args.results_root
                or summary["encoder_digest_before"] != summary["encoder_digest_after"]):
                raise RuntimeError(f"incompatible/incomplete output: {out}")
            print(f"[{number}/{len(jobs)}] complete, skip {dataset}/{unit}/B{budget}", flush=True)
            continue
        command = [sys.executable, "experiments/hdc/train.py", "--dataset", dataset,
            "--unit", unit, "--clients-per-modality", "10", "--clients-per-round", str(budget),
            "--global-rounds", "200", "--seed", "101", "--eval-every", "5", "--device", args.device,
            "--results-root", args.results_root, "--output-root", str(root), "--save-checkpoint",
            "--representation", args.representation]
        if args.representation == "modality":
            command += ["--selection-root", str(args.selection_root or root)]
        log_path = logs / f"{dataset}_{unit}_B{budget}.log"
        print(f"[{number}/{len(jobs)}] start {dataset}/{unit}/B{budget}: {log_path}", flush=True)
        with log_path.open("w") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        final = json.loads(done.read_text())
        print(f"[{number}/{len(jobs)}] complete {dataset}/{unit}/B{budget}: "
              f"acc={final['accuracy']:.4f}, macro_f1={final['macro_f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
