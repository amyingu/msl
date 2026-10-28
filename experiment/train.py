#!/usr/bin/env python3
"""Train the six discovery conditions and the LB/HDC baselines from prepared artifacts."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from msl.protocol import SEEDS, ROUNDS, EVAL_EVERY, TRAIN_CONDITIONS, dataset_names
from msl.run import begin, finish, write_json
METHODS=(*TRAIN_CONDITIONS,"load_balance","hdc")
def main() -> int:
 p=argparse.ArgumentParser(description=__doc__); p.add_argument("--dataset",choices=dataset_names(),action="append"); p.add_argument("--method",choices=METHODS,action="append"); p.add_argument("--seed",choices=SEEDS,type=int,action="append"); p.add_argument("--rounds",type=int,default=ROUNDS); p.add_argument("--eval-every",type=int,default=EVAL_EVERY); p.add_argument("--device",default="auto"); p.add_argument("--data-root",type=Path,default=Path("data/raw")); p.add_argument("--output-root",type=Path,default=Path("outputs/formal")); a=p.parse_args()
 names=tuple(a.dataset or dataset_names()); methods=tuple(a.method or METHODS); seeds=tuple(a.seed or SEEDS); source=a.output_root/"data"; metrics=a.output_root/"metrics"
 if a.rounds!=ROUNDS or a.eval_every!=EVAL_EVERY: metrics=a.output_root/"nonformal"/f"r{a.rounds}_e{a.eval_every}"/"metrics"
 if any(not (source/n/"clustering/assignments.csv").is_file() for n in names): raise FileNotFoundError("prepared discovery artifacts are absent; run `python experiment/prepare.py` first")
 manifest=begin(a.output_root,"train",vars(a)); produced=[]
 try:
  from msl.split_learning.runner import train_formal
  from msl.baselines.load_balance.train import train_lb
  from msl.baselines.hdc.train import train_hdc
  from msl.evaluation.csv import validate_formal_csv
  from msl.evaluation.summary import main as summarize
  for n in names:
   for method in methods:
    for seed in seeds:
     if method in TRAIN_CONDITIONS: path=train_formal(n,method,seed,source,metrics,a.device,rounds=a.rounds,eval_every=a.eval_every)
     elif method=="load_balance": path=Path(train_lb(n,seed,source,a.output_root/"baseline_artifacts",device=a.device,results_root=metrics,rounds=a.rounds,eval_every=a.eval_every)["csv"])
     else: path=Path(train_hdc(n,"isodata",seed,source,a.output_root/"baseline_artifacts",device=a.device,results_root=metrics,rounds=a.rounds,eval_every=a.eval_every)["csv"])
     validate_formal_csv(path,a.rounds,a.eval_every); produced.append(str(path))
  if names==dataset_names() and methods==METHODS and seeds==SEEDS and a.rounds==ROUNDS: summarize(["--results-root",str(metrics),"--output-root",str(a.output_root/"reports"),"--require-complete"])
  finish(manifest,metrics=str(metrics),csvs=produced); return 0
 except BaseException as e: write_json(manifest,{**__import__('json').loads(manifest.read_text()),"status":"FAILED","error":repr(e)}); raise
if __name__=="__main__": raise SystemExit(main())
