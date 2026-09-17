"""Sequential GPU runs for all four datasets; keep timing jobs isolated."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path("results-validation/full-framework-v2")
JOBS = (("pamap2", "fold_08", 3), ("uci_har", "repeat_01", 2),
        ("mhealth", "fold_01", 4), ("iemocap", "fold_01", 3))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-root', default=str(ROOT))
    parser.add_argument('--eval-rng', choices=('original', 'conditional'), default='original')
    parser.add_argument('--rounds', type=int, default=200)
    parser.add_argument('--eval-every', type=int, default=20)
    parser.add_argument('--datasets', nargs='+', choices=[d for d, _, _ in JOBS], default=[d for d, _, _ in JOBS])
    args = parser.parse_args()
    root = Path(args.output_root)
    if args.eval_rng == 'conditional' and root == ROOT:
        parser.error('corrected evaluation requires a separate output root')
    protocol_name = 'full_sl_rng_isolated_v3' if args.eval_rng == 'conditional' else 'full_sl_shared_panels_v2'
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    for dataset, unit, budget in JOBS:
        if dataset not in args.datasets:
            continue
        for condition in ("correct", "wrong", "random", "isodata"):
            out = root / dataset / unit / f"B{budget}" / "seed_101" / condition
            final = out / "metrics_final.json"
            if final.exists():
                d = json.loads(final.read_text())
                p = json.loads((out / "protocol.json").read_text())
                if not (d["completed"] and d["round"] == d["updates"] == args.rounds and
                        d["protocol"] == protocol_name and p["fusion"] == "matched" and
                        p.get('evaluation_rng', 'original') == args.eval_rng and
                        p['base_config']['eval_every'] == args.eval_every):
                    raise RuntimeError(f"incompatible completed run: {out}")
                print(f"skip complete {out}", flush=True)
                continue
            log = logs / f"{dataset}_{unit}_{condition}.log"
            print(f"start {out}; log={log}", flush=True)
            with log.open("w") as f:
                subprocess.run([sys.executable, "experiments/validation/scheduling_probe.py",
                    "--dataset", dataset, "--unit", unit, "--budget", str(budget), "--condition", condition,
                    "--fusion-groups", "matched", "--output-root", str(root),
                    '--eval-rng', args.eval_rng, '--rounds', str(args.rounds), '--eval-every', str(args.eval_every)],
                    stdout=f, stderr=subprocess.STDOUT, check=True)
            d = json.loads(final.read_text())
            print(f"complete {out}: acc={d['accuracy']:.4f} f1={d['macro_f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
