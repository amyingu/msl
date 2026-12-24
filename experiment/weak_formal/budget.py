"""Checkpoint-aligned simulated deadlines and first-passage logs for weak SL."""
import json
from bisect import bisect_right
from collections import defaultdict
from math import isfinite
from statistics import mean, median, stdev
from experiment.weak_formal.time_accuracy import DATA, METHODS, OUT, curves, read_csv, write_csv, plt
from experiment.weak_formal.decay_eight import LABELS
from experiment.weak_formal.extra import DATA as MORE
from experiment.weak_formal.round_clock import round_times
from experiment.weak_formal.extra_zoom import style, WINDOWS
from experiment.weak_formal.update_train import CYCLE, selection, SEEDS

NAMES = {**DATA, **MORE}
DEFAULTS = {
    'pamap2': (60,70,75,80,85,90), 'dsads': (60,70,75,80,82,85),
    'cremad': (50,60,65,70,72,75), 'uci_har': (70,75,80,85,90,92),
    'kuhar': (25,30,35,40,45,50), 'mhealth': (70,80,85,90,93,95),
}


def options(parser):
    parser.add_argument('--clock',choices=['end-to-end','training','legacy'],
                        help='Budget origin (default: corrected end-to-end). Legacy replays old costs.')
    parser.add_argument('--datasets',nargs='+',choices=NAMES)
    parser.add_argument('--budget',help='auto or manual simulated seconds, e.g. dsads=1000,cremad=260. Training can exceed 200 rounds.')
    parser.add_argument('--targets',action='append',default=[],metavar='DATASET=PCT,PCT,...')
    parser.add_argument('--replay',action='store_true',help='Use archived evaluations instead of training')


def targets(items):
    result = DEFAULTS.copy()
    for item in items:
        ds,values = item.split('=',1)
        levels = sorted(set(float(x) for x in values.split(',')))
        if ds not in result or not all(0<x<=100 for x in levels):
            raise ValueError(f'Invalid accuracy targets: {item}')
        result[ds] = levels
    return result


def deadlines(spec, archive, *, replay=False):
    datasets = {k[0] for k in archive}
    if spec=='auto':
        requested = {}
    elif '=' in spec:
        requested = {d:float(v) for d,v in (a.split('=') for a in spec.split(','))}
        if set(requested)!=datasets:
            raise ValueError('Specify exactly one budget per selected dataset')
    else:
        requested = dict.fromkeys(datasets,float(spec))
    limits = {}
    for ds in NAMES:
        if ds not in datasets:
            continue
        group = [p for k,p in archive.items() if k[0]==ds]
        lo,hi = max(p[0][0] for p in group),min(p[-1][0] for p in group)
        end = requested.get(ds,hi)
        if not isfinite(end) or end<=lo:
            raise ValueError(f'{ds}: budget must exceed latest initialization ({lo} s)')
        if replay and end>hi:
            raise ValueError(f'{ds}: replay ends at {hi} s. Remove --replay to train longer.')
        limits[ds] = end
        print(f'BUDGET {ds} common_start={lo:.6f} deadline={end:.6f} archive_limit={hi:.6f}')
    return limits


def stop_round(times,limit,interval=10):
    if not times[0]<=limit<=times[-1]:
        raise ValueError('Budget outside calibrated interval')
    i = bisect_right(times,limit)-1
    return i*10 if interval==10 else i//interval*interval


class Tracker:
    def __init__(self,k,times,levels,interval=10):
        d,m,f,s = k
        self.key = k
        self.ids = dict(dataset=d,method=m,fold=f,seed=s)
        self.interval = interval
        self.stride = 10 if interval==10 else 1
        self.times = times
        self.levels = levels
        self.deadline = None
        self.hits = {}
        self.rows = []

    def last_round(self):
        return (len(self.times)-1)*self.stride//self.interval*self.interval

    def __call__(self,row):
        self.record(int(row['round']),100*float(row['accuracy']))

    def record(self,index,acc):
        terminal = self.deadline is None and index==200 and self.rows and self.rows[-1]['round']<200
        if (index!=self.interval*len(self.rows) and not terminal) or not 0<=acc<=100:
            raise ValueError('Unexpected checkpoint or accuracy')
        t = self.times[index//self.stride]
        self.rows.append(dict(**self.ids,round=index,seconds=t,accuracy=acc))
        if self.deadline is not None:
            print('EVAL',*self.key,f'round={index} simulated_s={t:.6f} budget_s={self.deadline:.6f} acc={acc:.4f}%',flush=True)
        for level in self.levels:
            if acc>=level and level not in self.hits:
                self.hits[level] = (index,t,acc)
                print('TTA',*self.key,f'target={level:g}% round={index} simulated_s={t:.6f} acc={acc:.4f}%',flush=True)

    def save(self,root):
        d,m,f,s = self.key
        out = root/d/f/m/s
        result = []
        for level in self.levels:
            i,t,a = self.hits.get(level,(None,None,None))
            result.append(dict(**self.ids,target=level,reached=int(t is not None),
                               first_round=i,first_s=t,first_acc=a))
        write_csv(out/'targets.csv',result)
        write_csv(out/'checkpoints.csv',self.rows)
        return result


def archived(datasets,all_folds):
    raw = defaultdict(list)
    if all_folds:
        if set(datasets)-DATA.keys():
            raise ValueError('Additional datasets have only fixed-split clocks')
        for k,p in curves().items():
            if k[0] in datasets and k[1]!='cycle':
                raw[k] = p
        rows = read_csv(OUT/'decay_curves.csv')
    else:
        rows = read_csv(OUT/'extra_curves.csv')
    for r in rows:
        if r['dataset'] not in datasets or r.get('mode','decay')!='decay':
            continue
        k = r['dataset'],r.get('method','cycle'),r.get('fold','0'),r['seed']
        if int(r['round'])!=10*len(raw[k]):
            raise ValueError(k)
        raw[k].append((float(r['seconds']),float(r['accuracy'])))
    expected = {(d,m,str(f),str(s)) for d in datasets for m in METHODS for s in SEEDS
                for f in range({'dsads':4,'cremad':5}.get(d,1) if all_folds else 1)}
    if set(raw)!=expected or any(len(p)!=21 or any(a[0]>=b[0] for a,b in zip(p,p[1:])) for p in raw.values()):
        raise ValueError('Incomplete or unordered clock archive')
    return raw


def training_inputs(archive):
    from experiment.weak_formal.cluster_train import jobs
    from experiment.weak_formal.extra import job
    from experiment.order.plan import load
    plans,clusters = {},{}
    if any(k[0] in DATA for k in archive):
        for d,f,s,m,g,reuse,_ in jobs(fixed=all(k[2]=='0' for k in archive),
                                       datasets={k[0] for k in archive}):
            if (d,m,str(f),str(s)) in archive:
                clusters[d,m,str(f),str(s)] = g,reuse
    for d,m,f,s in archive:
        if d in MORE and m in ('stat_cluster','update_cluster'):
            task = job(d,int(s),m)
            clusters[d,m,f,s] = task[4],task[5]
        if m=='cycle':
            folder = CYCLE/d/f'fold_{f}'/f'seed_{s}'/'cycle'
            groups = load(folder/'plan.json')['groups']
            plans[d,f,s] = selection(folder,d,int(f),int(s),'cycle',groups)[0]
    if len(clusters)!=2*len(plans):
        raise ValueError('Missing cluster baseline')
    return clusters,plans


def wide_table(root,table):
    """One row per method. A cell reports mean time and the number of hits."""
    lines = []
    for d in dict.fromkeys(r['dataset'] for r in table):
        data = {(r['method'],r['target']):r for r in table if r['dataset']==d}
        levels = sorted({t for _,t in data})
        lines += [r'\begin{tabular}{l'+'r'*len(levels)+'}',r'\hline',
                  ' & '.join([NAMES[d]]+[f'{t:g}'+r'\%' for t in levels])+r' \\',r'\hline']
        for m in METHODS:
            cells = [LABELS[m]]
            for t in levels:
                row = data[LABELS[m],t]
                sec = '--' if not row['hits'] else f"{row['mean_s']:.1f}"
                cells.append(f"{sec} ({row['hits']}/{row['n']})")
            lines.append(' & '.join(cells)+r' \\')
        lines += [r'\hline',r'\end{tabular}',r'\par\medskip']
    (root/'tta_wide.tex').write_text('\n'.join(lines)+'\n')


def summarize(root,results,records):
    summary = []
    for d,m in dict.fromkeys((r['dataset'],r['method']) for r in results):
        group = [r for r in results if (r['dataset'],r['method'])==(d,m)]
        values = [r['accuracy'] for r in group]
        summary.append(dict(dataset=d,method=LABELS[m],budget_s=group[0]['budget_s'],
                            n=len(values),accuracy=mean(values),sd=stdev(values),
                            mean_round=mean(r['round'] for r in group)))
    write_csv(root/'runs.csv',results)
    write_csv(root/'summary.csv',summary)
    target_tables(root,records)


def target_tables(root,records):
    table = []
    for d,m in dict.fromkeys((r['dataset'],r['method']) for r in records):
        rows = [r for r in records if (r['dataset'],r['method'])==(d,m)]
        for target in sorted({r['target'] for r in rows}):
            hits = [r['first_s'] for r in rows if r['target']==target and r['reached']]
            table.append(dict(dataset=d,method=LABELS[m],target=target,hits=len(hits),
                              n=sum(r['target']==target for r in rows),mean_s=mean(hits) if hits else None,
                              median_s=median(hits) if hits else None))
    for name,rows in [('targets',records),('tta',table)]:
        write_csv(root/f'{name}.csv',rows)
    wide_table(root,table)
    lines = [r'\begin{tabular}{llrrrr}',r'\hline',
             r'Dataset & Method & Target (\%) & Hits & Mean (s) & Median (s) \\',r'\hline']
    for row in table:
        fields = [NAMES[row['dataset']],row['method'],f"{row['target']:g}",
                  f"{row['hits']}/{row['n']}"]
        fields += ['--' if row[k] is None else f'{row[k]:.2f}' for k in ('mean_s','median_s')]
        lines.append(' & '.join(fields)+r' \\')
    (root/'tta.tex').write_text('\n'.join(lines+[r'\hline',r'\end{tabular}','']))


def grid(series,deadline):
    start = max(p[0][0] for p in series.values())
    times = sorted({start,deadline}|{t for p in series.values() for t,_ in p if start<t<deadline})
    for t in times:
        yield t,{k:p[bisect_right(p,(t,float('inf')))-1][1] for k,p in series.items()}


def method_curve(series,d,m,end):
    runs = {k:p for k,p in series.items() if k[:2]==(d,m)}
    return [(t,mean(values.values())) for t,values in grid(runs,end)]


def plot(root,series,limits,clock="end-to-end",*,seed=None,formats=('pdf','png'),suffix=''):
    n = len(limits)
    cols = min(2,n)
    rows = (n+cols-1)//cols
    fig,axes = plt.subplots(rows,cols,figsize=(7*cols,4*rows+1),squeeze=False)
    points, curves_by_method = [], []
    for ax,(d,end) in zip(axes.flat,limits.items()):
        g = list(grid({k:p for k,p in series.items() if k[0]==d},end)) if seed is None else []
        missing = []
        start = end
        for m in METHODS:
            # Preserve the common grid for paired comparisons at identical times.
            points.extend(dict(dataset=d,method=m,seconds=t,
                               accuracy=mean(v for k,v in values.items() if k[1]==m))
                          for t,values in g)
            if seed is not None and series[d,m][0][0]>end:
                missing.append(LABELS[m])
                ax.plot([],[],**style(m))
                continue
            curve = method_curve(series,d,m,end)
            curves_by_method.extend(dict(dataset=d,method=m,seconds=t,accuracy=a) for t,a in curve)
            x,y = zip(*curve)
            start = min(start,x[0])
            ax.step(x,y,where='post',markevery=[len(x)-1],**style(m))
        ax.set(xlim=(start,end),ylim=(0,100),xlabel=('Simulated collaborative training time (s)' if clock=='training'
                         else 'Simulated time including startup (s)'),
               ylabel='Mean test accuracy (%)',title=f'{NAMES[d]}   |   {end:.2f} s')
        if seed is not None:
            ax.set_ylabel('Test accuracy (%)')
            ax.set_title(f'{NAMES[d]}   |   seed {seed}   |   {end:.2f} s{suffix}')
        if missing:
            ax.text(.02,.04,'Not initialized: '+', '.join(missing),transform=ax.transAxes,
                    fontsize=8,bbox=dict(facecolor='white',alpha=.85,edgecolor='none'))
        ax.grid(alpha=.22)
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='lower center',ncol=4 if cols==2 else 2,
               frameon=False)
    fig.tight_layout(rect=(0,.85/(4*rows+1),1,1))
    for ext in formats:
        fig.savefig(root/f'budget.{ext}',dpi=175)
    for ax,d in zip(axes.flat,limits):
        ax.set_ylim(*WINDOWS[d][1][2:])
    for ext in formats:
        fig.savefig(root/f'budget_zoom.{ext}',dpi=175)
    for ax in axes.flat:
        for line in ax.lines:
            line.set_drawstyle('default')
    for ext in formats:
        fig.savefig(root/f'budget_lines_zoom.{ext}',dpi=175)
    for ax in list(axes.flat)[:n]:
        ax.set_ylim(0,100)
    for ext in formats:
        fig.savefig(root/f'budget_lines.{ext}',dpi=175)
    plt.close(fig)
    if seed is None:
        write_csv(root/'grid.csv',points)
    write_csv(root/'method_grid.csv',curves_by_method)


def run(args,train):
    datasets = args.datasets or list(DATA)
    archive = archived(datasets,args.all_folds)
    from experiment.weak_formal.clocks import rebase
    clock = args.clock or 'end-to-end'
    archive,audit = rebase(archive,clock)
    limits = deadlines(args.budget or 'auto',archive,replay=args.replay)
    levels = targets(args.targets)
    if args.targets and any(item.split('=')[0] not in datasets for item in args.targets):
        raise ValueError('Thresholds specified for an unselected dataset')
    if not args.replay:
        clusters,plans = training_inputs(archive)
    clocks = {k:[t for t,_ in p] for k,p in archive.items()}
    if args.eval_every!=10:
        clocks = {k:round_times(k,t) for k,t in clocks.items()}
    if args.check:
        print('Verified',len(archive),'clocks')
        return
    mode = 'replay' if args.replay else 'train'
    root = args.out/('budget_'+mode+('_all' if args.all_folds else '_fixed'))
    if clock!='legacy':
        root = root.with_name(root.name+'_'+clock)
    if args.eval_every!=10:
        root = root.with_name(f'{root.name}_eval{args.eval_every}')
    if args.aggregate_eval:
        root = root.with_name(root.name+'_aggregate')
    root.mkdir(parents=True,exist_ok=True)
    config = dict(budgets=limits,targets={d:list(levels[d]) for d in datasets})
    if clock!='legacy':
        config['clock'] = clock
    if args.eval_every!=10:
        config['eval_every'] = args.eval_every
    if args.aggregate_eval:
        config['aggregate_eval'] = True
    manifest = root/'config.json'
    if manifest.exists() and json.loads(manifest.read_text())!=config:
        raise ValueError('Different budgets or targets. Choose another --out directory.')
    manifest.write_text(json.dumps(config,indent=2)+'\n')
    write_csv(root/'startup.csv',audit)
    results,records,series = [],[],{}
    for k,p in archive.items():
        d,m,f,s = k
        times = clocks[k]
        end = limits[d]
        rounds = 200 if end>times[-1] else stop_round(times,end,args.eval_every)
        tracker = Tracker(k,times,levels[d],args.eval_every)
        if args.replay:
            for j,(_,a) in enumerate(p[:rounds//10+1]):
                tracker.record(j*10,a)
        else:
            tracker.deadline = end
            extending = end>times[-1]
            train(k,root,args.device,rounds,clusters,plans,tracker,
                  extend_to=end if extending else None, aggregate_eval=args.aggregate_eval)
            if extending:
                rounds = tracker.last_round()
        last = tracker.rows[-1]
        assert last['round']==rounds and last['seconds']<=end
        records.extend(tracker.save(root))
        results.append(dict(**last,budget_s=end,unused_s=end-last['seconds']))
        series[k] = [(r['seconds'],r['accuracy']) for r in tracker.rows]
        print('STOP',*k,f"round={rounds} last_s={last['seconds']:.6f} budget_s={end:.6f} acc={last['accuracy']:.4f}%",flush=True)
    summarize(root,results,records)
    plot(root,series,limits,clock)
    print('Completed',len(results),'runs in',root)
