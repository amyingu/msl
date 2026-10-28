#!/usr/bin/env python3
"""Prepare the frozen four-dataset holdouts and client partitions."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/scheduling/default.yaml")
    parser.add_argument("--results-root", type=Path, default=Path("runs/legacy"))
    parser.add_argument("--datasets", nargs="+", choices=("uci_har", "mhealth", "pamap2", "iemocap"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "raw")
    args = parser.parse_args()
    os.environ["MSL_SCHEDULING_CONFIG"] = str(args.config.resolve())
    os.environ["MSL_DATA_ROOT"] = str(args.data_root.resolve())

    from msl.config import d2d_config, scheduling_config
    from msl.data.pipeline import build_holdout
    from msl.preprocessing.iemocap import FEATURE_RECIPE, prepare_iemocap
    from msl.protocol import DATASETS, dataset_names
    from msl.runs import append_results_record, initialize_results

    selected = tuple(args.datasets or dataset_names())
    config = scheduling_config(args.config)
    config["selected_datasets"] = list(selected)
    config["dataset_configs"] = {name: DATASETS[name] for name in selected}
    config["d2d"] = d2d_config()
    if "iemocap" in selected:
        processed = args.data_root / "IEMOCAP/processed" / FEATURE_RECIPE
        required = [processed / name for name in ("manifest.json", "audio.pt", "text.pt", "video.pt")]
        if not all(path.is_file() for path in required):
            prepare_iemocap(
                args.data_root / "IEMOCAP/IEMOCAP_full/IEMOCAP_full_release",
                processed,
                cache_dir=args.data_root / "IEMOCAP/model_cache",
                device=args.device,
            )
    paths = initialize_results(args.results_root, config)
    run_root = paths["scheduling_runs"]
    try:
        for dataset in selected:
            build_holdout(dataset, run_root)
        append_results_record(args.results_root, "data", "completed", datasets=list(selected))
    except BaseException as exc:
        append_results_record(args.results_root, "data", "failed", error=repr(exc))
        raise
    print(f"DATA_PREPARATION_COMPLETED root={run_root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
