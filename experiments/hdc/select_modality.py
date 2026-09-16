"""Select static encodings independently inside each formal training fold."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from MSL.hdc.selection import MODALITY_OUTPUT_ROOT, SELECTION_PROTOCOL, selection_path, select_unit
from MSL.training.config import FORMAL_BUDGETS, build_stage3_config
from MSL.config.device import resolve_device


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-root", default=MODALITY_OUTPUT_ROOT)
    p.add_argument("--results-root", default="results")
    p.add_argument("--device", default="cuda")
    p.add_argument("--probe", action="store_true")
    p.add_argument("--datasets", nargs="+", choices=list(FORMAL_BUDGETS), default=list(FORMAL_BUDGETS))
    args = p.parse_args()
    torch.set_num_threads(4)
    device = resolve_device(args.device)
    for dataset in args.datasets:
        n = 1 if args.probe else (8 if dataset == "pamap2" else 5)
        for index in range(1, n + 1):
            unit = f"{'repeat' if dataset == 'uci_har' else 'fold'}_{index:02d}"
            cfg = build_stage3_config(dataset=dataset, clients_per_modality=10, unit=unit,
                scheduler="ours", discovery_method="isodata", clients_per_round=FORMAL_BUDGETS[dataset][0],
                results_root=args.results_root)
            path = selection_path(args.output_root, dataset, unit)
            if path.exists():
                old = json.loads(path.read_text())
                digest = hashlib.sha256((Path(cfg.stage1_dir) / "partition.json").read_bytes()).hexdigest()
                if old["selection_protocol"] != SELECTION_PROTOCOL or old["partition_sha256"] != digest:
                    raise RuntimeError(f"incompatible selection: {path}")
                print(f"selection exists, skip {dataset}/{unit}", flush=True)
                continue
            select_unit(cfg, device, args.output_root)


if __name__ == "__main__":
    main()
