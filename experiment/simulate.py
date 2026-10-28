#!/usr/bin/env python3
"""Measure formal CPU profiles and simulate the four frozen D2D policies."""
from __future__ import annotations
import argparse, json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from msl.protocol import SEEDS, ROUNDS, EVAL_EVERY, dataset_names
from msl.run import begin, finish, write_json

def main() -> int:
 p=argparse.ArgumentParser(description=__doc__); p.add_argument("--dataset",choices=dataset_names(),action="append"); p.add_argument("--seed",choices=SEEDS,type=int,action="append"); p.add_argument("--stage",choices=("profiles","timing","all"),default="all"); p.add_argument("--rounds",type=int,default=ROUNDS); p.add_argument("--eval-every",type=int,default=EVAL_EVERY); p.add_argument("--data-root",type=Path,default=Path("data/raw")); p.add_argument("--results-root",type=Path); p.add_argument("--output-root",type=Path,default=Path("outputs/formal")); p.add_argument("--cpu-id",type=int,default=0); p.add_argument("--monitor-cpu-id",type=int,default=1); p.add_argument("--stage-repeats",type=int,default=8); p.add_argument("--server-repeats",type=int,default=20); p.add_argument("--hdc-repeats",type=int,default=3); a=p.parse_args()
 names=tuple(a.dataset or dataset_names()); seeds=tuple(a.seed or SEEDS); source=a.output_root/"data"; metrics=a.results_root or a.output_root/"metrics"; profiles=a.output_root/"profiles"; timing=a.output_root/"timing"
 if any(not (source/n/"clustering/assignments.csv").is_file() for n in names): raise FileNotFoundError("prepared discovery artifacts are absent; run `python experiment/prepare.py` first")
 if a.rounds!=ROUNDS or a.eval_every!=EVAL_EVERY: timing=a.output_root/"nonformal"/f"r{a.rounds}_e{a.eval_every}"/"timing"
 manifest=begin(a.output_root,"simulate",vars(a))
 try:
  from msl.d2d.profiles import main as build_profiles
  from msl.d2d.results import main as publish
  # Profiles are deliberately all-dataset: server/HDC measurements share one traceable manifest.
  if a.stage in ("profiles","all"):
   build_profiles(["--source-root",str(source),"--output-root",str(profiles),"--cpu-id",str(a.cpu_id),"--monitor-cpu-id",str(a.monitor_cpu_id),"--stage-repeats",str(a.stage_repeats),"--server-repeats",str(a.server_repeats),"--hdc-repeats",str(a.hdc_repeats)])
  profile_manifest=profiles/"profile_manifest.json"
  if a.stage in ("timing","all"):
   if not profile_manifest.is_file(): raise FileNotFoundError("CPU profiles are absent; run `python experiment/simulate.py --stage profiles` first")
   for n in names:
    for seed in seeds: publish(["--dataset",n,"--seed",str(seed),"--source-root",str(source),"--performance-root",str(metrics),"--profile-manifest",str(profile_manifest),"--output-root",str(timing/n/f"seed_{seed}"),"--rounds",str(a.rounds),"--eval-every",str(a.eval_every),*( ["--development"] if a.rounds!=ROUNDS or a.eval_every!=EVAL_EVERY else [])])
   if names==dataset_names() and seeds==SEEDS and a.rounds==ROUNDS:
    from msl.evaluation.timing import summarize_timing
    summarize_timing(timing,a.output_root/"reports")
  finish(manifest,profiles=str(profile_manifest),timing=str(timing)); return 0
 except BaseException as e: write_json(manifest,{**json.loads(manifest.read_text()),"status":"FAILED","error":repr(e)}); raise
if __name__=="__main__": raise SystemExit(main())
