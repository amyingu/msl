#!/usr/bin/env python3
"""Prepare raw data, client encoders, fingerprints, and all discovery audits."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from msl.protocol import dataset_names
from msl.run import begin, finish

def main() -> int:
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--dataset",choices=dataset_names(),action="append")
 p.add_argument("--stage",choices=("data","discovery","all"),default="all")
 p.add_argument("--data-root",type=Path,default=Path("data/raw")); p.add_argument("--output-root",type=Path,default=Path("outputs/formal"))
 p.add_argument("--device",default="auto"); p.add_argument("--workers",type=int,default=1)
 a=p.parse_args(); names=tuple(a.dataset or dataset_names()); root=a.output_root; source=root/"data"; manifest=begin(root,"prepare",vars(a))
 try:
  from msl.datasets.prepare import prepare
  from msl.discovery.pipeline import run_discovery
  if a.stage in ("data","all"):
   if source.exists() and any(source.iterdir()):
    missing=[n for n in names if not (source/n/"dataset.pt").is_file()]
    if missing: raise FileExistsError(f"incomplete prepared output exists: {source}; missing {missing}")
   else: prepare(source,names,device=a.device,data_root=a.data_root)
  if a.stage in ("discovery","all"):
   missing=[n for n in names if not (source/n/"dataset.pt").is_file()]
   if missing: raise FileNotFoundError(f"run `python experiment/prepare.py --stage data` first; missing {missing}")
   run_discovery(source,names,workers=a.workers,from_prepared=True)
  finish(manifest,datasets=list(names),source=str(source)); return 0
 except BaseException as e:
  from msl.run import write_json
  write_json(manifest,{**__import__('json').loads(manifest.read_text()),"status":"FAILED","error":repr(e)}); raise
if __name__=="__main__": raise SystemExit(main())
