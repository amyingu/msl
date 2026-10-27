#!/usr/bin/env python3
"""Restart-safe 12-run developer batch for reference-encoder initialization."""
from __future__ import annotations
import argparse, csv, json, os, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
MATRIX=[(d,m) for d in ('uci_har','iemocap','mhealth') for m in ('kmeans_2','kmeans_3','kmeans_4','gmm_bic')]

def paths(root):
 return {k:root/k for k in ('RUNNING','SUCCESS','FAILED','batch_state.json','summary.json','summary.csv','batch.log')}

def valid(path):
 try:
  p=json.loads(path.read_text()); rows=p['rounds']; expected=['round_0',* [f'round_{r}_after' for r in range(10,51,10)]]
  return [x['label'] for x in rows]==expected and len(p['losses'])==50 and not p['anomalies']
 except Exception: return False

def write_summary(root, rows):
 ps=paths(root); ps['summary.json'].write_text(json.dumps(rows,indent=2)+'\n')
 with ps['summary.csv'].open('w',newline='') as h:
  w=csv.DictWriter(h,fieldnames=['dataset','method','status','r50_accuracy','r50_macro_f1','r50_weighted_f1','prediction_classes','error']); w.writeheader(); w.writerows(rows)

def status(root):
 ps=paths(root)
 state={}
 if ps['batch_state.json'].exists():
  try: state=json.loads(ps['batch_state.json'].read_text())
  except (OSError, json.JSONDecodeError): pass
 batch_id=state.get('batch_id','unknown')
 if ps['SUCCESS'].exists(): print(f'SUCCESS 12/12 batch_id={batch_id}'); return 0
 if ps['FAILED'].exists():
  data=json.loads(ps['summary.json'].read_text()) if ps['summary.json'].exists() else []
  failed=[f"{x['dataset']}/{x['method']}" for x in data if x['status']!='SUCCESS']; print(f'FAILED batch_id={batch_id} '+(','.join(failed) or 'unknown')); return 1
 if ps['RUNNING'].exists():
  try:
   pid=int(state['pid']); os.kill(pid,0); print(f'RUNNING batch_id={batch_id} pid={pid}'); return 2
  except Exception: print('UNKNOWN/INTERRUPTED'); return 3
 print('UNKNOWN/INTERRUPTED'); return 3

def main():
 p=argparse.ArgumentParser(); p.add_argument('--output-root',type=Path,required=True); p.add_argument('--source-root',type=Path); p.add_argument('--device',default='cuda'); p.add_argument('--batch-id'); p.add_argument('--status',action='store_true'); a=p.parse_args(); root=a.output_root
 if a.status: return status(root)
 if a.source_root is None: p.error('--source-root is required to run')
 root.mkdir(parents=True,exist_ok=True); ps=paths(root)
 if ps['SUCCESS'].exists(): return status(root)
 if ps['RUNNING'].exists():
  try:
   running_pid=int(json.loads(ps['batch_state.json'].read_text())['pid'])
   os.kill(running_pid, 0)
  except (OSError, KeyError, ValueError, json.JSONDecodeError):
   ps['RUNNING'].unlink(missing_ok=True)
  else:
   raise SystemExit(f'batch already running with pid={running_pid}; use --status')
 for key in ('SUCCESS','FAILED'): ps[key].unlink(missing_ok=True)
 batch_id=a.batch_id or f"reference-d-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
 ps['RUNNING'].write_text(f'batch_id={batch_id}\n')
 ps['batch_state.json'].write_text(json.dumps({'batch_id':batch_id,'pid':os.getpid(),'started_at':time.time(),'matrix':MATRIX},indent=2)+'\n')
 rows=[]
 for dataset,method in MATRIX:
  result=root/'results'/f'{dataset}_{method}_seed_101.json'; log=root/'logs'/f'{dataset}_{method}.log'; log.parent.mkdir(parents=True,exist_ok=True)
  if valid(result):
   payload=json.loads(result.read_text()); final=payload['rounds'][-1]; rows.append({'dataset':dataset,'method':method,'status':'SUCCESS','r50_accuracy':final['accuracy'],'r50_macro_f1':final['macro_f1'],'r50_weighted_f1':final['weighted_f1'],'prediction_classes':sum(v>0 for v in final['prediction_histogram']),'error':''}); continue
  command=[sys.executable,str(ROOT/'scripts/diagnose_reference_init_d.py'),'--source-root',str(a.source_root),'--output-dir',str(root/'results'),'--dataset',dataset,'--method',method,'--seed','101','--rounds','50','--device',a.device]
  with log.open('w') as h: completed=subprocess.run(command,cwd=ROOT,stdout=h,stderr=subprocess.STDOUT,text=True)
  if completed.returncode or not valid(result): rows.append({'dataset':dataset,'method':method,'status':'FAILED','r50_accuracy':'','r50_macro_f1':'','r50_weighted_f1':'','prediction_classes':'','error':f'rc={completed.returncode}; see {log}'}); continue
  payload=json.loads(result.read_text()); final=payload['rounds'][-1]; rows.append({'dataset':dataset,'method':method,'status':'SUCCESS','r50_accuracy':final['accuracy'],'r50_macro_f1':final['macro_f1'],'r50_weighted_f1':final['weighted_f1'],'prediction_classes':sum(v>0 for v in final['prediction_histogram']),'error':''})
 write_summary(root,rows); ps['RUNNING'].unlink(missing_ok=True)
 if all(x['status']=='SUCCESS' for x in rows): ps['SUCCESS'].write_text(f'batch_id={batch_id} 12/12\n'); return 0
 ps['FAILED'].write_text(f'batch_id={batch_id} failed\n'); return 1
if __name__=='__main__': raise SystemExit(main())
