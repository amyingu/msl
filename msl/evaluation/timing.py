"""Paper-ready mean±SD tables and curves for the four timed policies."""
from __future__ import annotations
import csv, statistics
from pathlib import Path
from msl.protocol import D2D_POLICIES, SEEDS, dataset_names

def summarize_timing(timing_root: Path, output_root: Path) -> Path:
    output_root.mkdir(parents=True, exist_ok=True); rows=[]
    for dataset in dataset_names():
        for policy in D2D_POLICIES:
            runs=[]
            for seed in SEEDS:
                path=timing_root/dataset/f"seed_{seed}"/f"{policy}.csv"
                if not path.is_file(): raise FileNotFoundError(path)
                runs.append(list(csv.DictReader(path.open(encoding="utf-8"))))
            final=[run[-1] for run in runs]
            rows.append({"dataset":dataset,"policy":policy,"seeds":len(runs),"final_time_mean_s":statistics.mean(float(x["cumulative_time_s"]) for x in final),"final_time_sd_s":statistics.stdev(float(x["cumulative_time_s"]) for x in final),"macro_f1_mean":statistics.mean(float(x["macro_f1"]) for x in final),"macro_f1_sd":statistics.stdev(float(x["macro_f1"]) for x in final)})
    path=output_root/"d2d_time_summary.csv"
    with path.open("w",newline="",encoding="utf-8") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    return path
