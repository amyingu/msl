"""Fresh downstream training on the frozen paper inputs and simulated clocks."""
import argparse
import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from experiment.weak_formal.cluster_train import jobs
from experiment.weak_formal.decay_eight import METHODS, OUT, curves, key, report
from experiment.weak_formal.update_train import (
    CYCLE, FAST, Policy, NUM_CLASSES, activate, paths, selection, train_formal,
    validate_formal_csv, digest, read_csv, write_csv, export_json)
from msl.baselines.federated import train_federated
from msl.protocol import FEDERATED_METHODS, SEEDS


def inputs(fixed):
    clocks = {k: [t for t, _ in p] for k, p in curves().items() if not fixed or k[2]=='0'}
    limits = {key(r): float(r['deadline']) for r in read_csv(OUT/'fast_shared_runs.csv')}
    clusters = {(d,m,str(f),str(s)): (g,reuse) for d,f,s,m,g,reuse,_ in jobs(fixed=fixed)}
    plans = {}
    for d,m,f,s in clocks:
        if m != 'cycle':
            continue
        src = paths(d,int(f))[1]/d
        for p in (src/'dataset.pt', src/'formal_modality.csv', src/'discovery/assignments.csv'):
            if not p.is_file():
                raise FileNotFoundError(p)
        rows = read_csv(FAST/d/f/'discovery.csv')
        groups = json.loads(next(r['groups'] for r in rows if r['seed']==s))
        folder = CYCLE/d/f'fold_{f}'/f'seed_{s}'/'cycle'
        plans[d,f,s] = selection(folder,d,int(f),int(s),'cycle',groups)[0]
        clocks[d,m,f,s] = []
    for r in read_csv(OUT/'decay_curves.csv'):
        k = r['dataset'],'cycle',r['fold'],r['seed']
        if r['mode']=='decay' and k in clocks:
            assert int(r['round'])==10*len(clocks[k])
            clocks[k].append(float(r['seconds']))
    assert len(clocks)==(72 if fixed else 240)
    assert len(clusters)==2*len(plans)
    for k,times in clocks.items():
        assert len(times)==21 and all(a<b for a,b in zip(times,times[1:]))
        assert times[0]<=limits[k]
    return clocks, limits, clusters, plans


def train(k, root, device, rounds, clusters, plans, on_evaluation=None, *, extend_to=None, aggregate_eval=False, save_selection=False):
    d,m,f,s = k
    source = paths(d,int(f))[1]
    if d=='kuhar' and m in ('cycle','mu_splitfed','csfl_g'):
        source = FAST/d/f/'balanced'
    if d not in ('pamap2','uci_har','mhealth'):
        activate(d,int(f))
    dest = root/d/f/m/s
    dest.mkdir(parents=True,exist_ok=True)
    curve, stamp = dest/'curve.csv', dest/'complete.json'
    interval = on_evaluation.interval if on_evaluation else min(10,rounds) or 10
    include_final = extend_to is None and rounds%interval!=0
    trace = dest/'extension.csv'
    if stamp.exists():
        meta = json.loads(stamp.read_text())
        assert meta['device']==device and meta['sha256']==digest(curve)
        if extend_to is not None:
            if meta.get('extend_to')!=extend_to or meta['trace_sha']!=digest(trace):
                raise ValueError(f'Incompatible extended run: {dest}')
            extra = read_csv(trace)
            on_evaluation.times.extend(float(r['cumulative_s']) for r in extra
                if int(r['within_budget']) and int(r['round'])%on_evaluation.stride==0)
            rounds = on_evaluation.last_round()
        points = validate_formal_csv(curve,rounds,interval,include_final=include_final)
        if on_evaluation is not None:
            for point in points:
                on_evaluation(point)
        return points
    gc.collect()
    if device=='cuda':
        torch.cuda.empty_cache()
        free,total = torch.cuda.mem_get_info()
        if free < 10500*2**20:
            raise RuntimeError('Need 10500 MiB free GPU memory. Resume with the same command.')
        torch.cuda.set_per_process_memory_fraction(8000*2**20/total)
    method = m
    opts = dict(on_evaluation=on_evaluation,include_final=include_final)
    if m=='cycle':
        method = 'isodata'
        policy = Policy('decay', NUM_CLASSES[d])
        opts.update(selection_plan=plans[d,f,s][:rounds],update_policy=policy)
    elif m=='csfl_g':
        method = 'isodata'  # paired control shares the round-robin classifier
    elif k in clusters:
        groups, equivalent = clusters[k]
        if equivalent:
            method = 'isodata'
        else:
            opts['predicted_partition'] = groups
    if extend_to is not None:
        from experiment.weak_formal.extension import Extension
        extension = Extension(k,on_evaluation,extend_to,clusters)
        opts['extension'] = extension
    fn = train_federated if method in FEDERATED_METHODS else train_formal
    if fn is train_formal and on_evaluation:
        opts['sync_every'] = 10
        opts['aggregate_eval'] = aggregate_eval
    print('TRAIN', *k, flush=True)
    with TemporaryDirectory(dir=dest) as tmp:
        result = fn(d,method,int(s),source,Path(tmp),device,rounds=rounds,eval_every=interval,**opts)
        metadata = {}
        if save_selection and method in FEDERATED_METHODS:
            audit = json.loads(result.with_suffix(".json").read_text())
            export_json(dest/"audit.json",audit)
        if extend_to is not None:
            rounds = on_evaluation.last_round()
            write_csv(trace,extension.trace)
            metadata.update(extend_to=extend_to,trace_sha=digest(trace))
            if m=='cycle':
                del policy.events[rounds:]
        points = validate_formal_csv(result,rounds,interval,include_final=include_final)
        if m=='cycle' and rounds:
            assert len(policy.events)==rounds
            write_csv(dest/'events.csv',policy.events)
        write_csv(curve,points)
    export_json(stamp,dict(device=device,sha256=digest(curve),method=method,**metadata))
    return points


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--all-folds',action='store_true')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--out',type=Path,default=Path('outputs/retrain-eight'))
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--check',action='store_true')
    action.add_argument('--smoke',action='store_true')
    from experiment.weak_formal import budget
    parser.add_argument('--eval-every',type=int,default=10,metavar='N',
                        help='Evaluate every N rounds, keeping synchronization at 10 rounds')
    parser.add_argument('--aggregate-eval', action='store_true',
                        help='Evaluate copies with temporary cluster averaging between sync rounds')
    budget.options(parser)
    args = parser.parse_args()
    if args.eval_every<1:
        parser.error('--eval-every must be positive')
    if (args.aggregate_eval or args.eval_every!=10) and (args.replay or args.smoke):
        parser.error('Custom evaluation requires training. Omit --replay and --smoke.')
    if args.clock and not (args.budget or args.replay):
        parser.error('--clock requires --budget or --replay')
    if args.budget or args.replay or args.datasets:
        if args.datasets and not (args.budget or args.replay):
            parser.error("--datasets requires --budget or --replay")
        if args.smoke or (args.replay and args.check):
            parser.error("Use --smoke or --check separately from replay")
        budget.run(args,train)
        return
    clocks,limits,clusters,plans = inputs(not args.all_folds)
    if args.eval_every!=10:
        clocks = {k:budget.round_times(k,t) for k,t in clocks.items()}
    print('Verified inputs for',len(clocks),'runs',flush=True)
    if args.check:
        return
    stem = 'decay_eight' if args.all_folds else 'fixed_eight'
    if args.eval_every!=10:
        stem += f'_eval{args.eval_every}'
    if args.aggregate_eval:
        stem += '_aggregate'
    root = args.out/('smoke' if args.smoke else stem)
    goals = budget.targets(args.targets)
    series, scores, hits = {}, {}, []
    for k,times in clocks.items():
        if args.smoke and (k[2]!='0' or int(k[3])!=SEEDS[0]):
            continue
        tracker = None if args.smoke else budget.Tracker(k,times,goals[k[0]],args.eval_every)
        rows = train(k,root,args.device,2 if args.smoke else 200,clusters,plans,tracker,aggregate_eval=args.aggregate_eval)
        if tracker:
            hits.extend(tracker.save(root))
        if tracker:
            series[k] = [(r['seconds'],r['accuracy']) for r in tracker.rows]
        scores[k] = 100*float(rows[-1]['macro_f1'])
    if args.smoke:
        assert len(series)==3*len(METHODS)
    else:
        report(series,limits,scores,root,stem)
        budget.target_tables(root,hits)
    print('Completed',len(series),'runs in',root)


if __name__=='__main__':
    main()
