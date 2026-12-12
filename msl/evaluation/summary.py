#!/usr/bin/env python3
"""Cross-seed summary and compact figures for CSV-native formal results."""
from __future__ import annotations
import argparse, csv, statistics
from pathlib import Path
from msl.protocol import COMPARISON_METHODS, DEFAULT_TRAIN_METHODS, SEEDS, dataset_names
from msl.evaluation.csv import validate_formal_csv

METHODS = (*DEFAULT_TRAIN_METHODS, *COMPARISON_METHODS)
def main(argv: list[str] | None = None):
 p=argparse.ArgumentParser()
 p.add_argument('--results-root', type=Path, required=True)
 p.add_argument('--output-root', type=Path, required=True)
 p.add_argument('--require-complete', action='store_true')
 p.add_argument('--method', choices=METHODS, action='append')
 p.add_argument('--dataset', choices=dataset_names(), action='append')
 a=p.parse_args(argv)
 a.output_root.mkdir(parents=True, exist_ok=True)
 methods=a.method or (DEFAULT_TRAIN_METHODS if a.require_complete else METHODS)
 datasets=a.dataset or dataset_names()
 rows=[]; curves={}
 for ds in datasets:
  for method in methods:
   series=[]
   for seed in SEEDS:
    path=a.results_root/ds/method/f'seed_{seed}.csv'
    if not path.is_file():
     if a.require_complete: raise FileNotFoundError(path)
     continue
    series.append(validate_formal_csv(path,200,10))
   if not series: continue
   if a.require_complete and len(series)!=len(SEEDS): raise RuntimeError(f'incomplete seed set {ds}/{method}')
   curves[(ds,method)]=series
   for index, point in enumerate(series[0]):
    metrics={key:[float(run[index][key]) for run in series] for key in ('accuracy','macro_f1','weighted_f1')}
    rows.append({'dataset':ds,'method':method,'round':point['round'],'seeds':len(series),**{f'{key}_mean':statistics.mean(v) for key,v in metrics.items()},**{f'{key}_std':statistics.stdev(v) if len(v)>1 else 0.0 for key,v in metrics.items()}})
 with (a.output_root/'cross_seed_summary.csv').open('w',newline='',encoding='utf-8') as h:
  w=csv.DictWriter(h,fieldnames=list(rows[0]) if rows else ['dataset','method','round','seeds','accuracy_mean','accuracy_std','macro_f1_mean','macro_f1_std','weighted_f1_mean','weighted_f1_std']); w.writeheader(); w.writerows(rows)
 try:
  import matplotlib.pyplot as plt
  for ds in datasets:
   if not any((ds, method) in curves for method in methods): continue
   fig,ax=plt.subplots(figsize=(7,4))
   for method in methods:
    data=curves.get((ds,method))
    if not data: continue
    x=[int(r['round']) for r in data[0]]; y=[statistics.mean(float(run[i]['macro_f1']) for run in data) for i in range(len(x))]
    ax.plot(x,y,label=method)
   ax.set(xlabel='Round',ylabel='Macro-F1',title=ds); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(a.output_root/f'{ds}_macro_f1.png',dpi=160); plt.close(fig)
 except ImportError: pass
 print(a.output_root/'cross_seed_summary.csv')
if __name__=='__main__': main()
