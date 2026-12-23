"""Compare equal-time accuracy from matched checkpoints across six datasets."""
from pathlib import Path
from statistics import mean
from time import process_time
from experiment.weak_formal import cluster_replay, fast_report, fast_transfer, update_report
from experiment.weak_formal.extra import DATA, assignment, job, plan, update_train, SEEDS
from experiment.weak_formal.cluster_report import new_points
from experiment.weak_formal.cluster_train import verify
from experiment.weak_formal.time_accuracy import (curves, METHODS, OUT, read_csv, write_csv,
    DATA as ORIGINAL, plt, common_grid, COLORS, STYLES, crossing, TARGET)
from experiment.weak_formal.decay_eight import LABELS


def matched_control(m, s, info, stages, world, initial, *, durations=None):
    """Recompute round-robin timing using KU-HAR's newly discovered groups."""
    folder = update_train.FAST/'kuhar'/'0'/'control'/'kuhar'
    method = 'mu_splitfed' if m=='mu_splitfed' else 'isodata'
    path = folder/method/f'seed_{s}.csv'
    metrics = update_train.validate_formal_csv(path)
    audit = plan.load(path.with_suffix('.json'))['rounds'] if m=='mu_splitfed' else None
    profile = plan.load(plan.paths('kuhar',0)[0]/'calibration/kuhar.json')
    server = profile['server'][method]['seconds']
    sched = plan.FixedBudgetGroupRoundRobinScheduler(info['groups'],2,s)
    elapsed = initial
    series = [(elapsed,100*float(metrics[0]['accuracy']))]
    batch = dict.fromkeys(stages,64)
    for i in range(1,201):
        start = process_time()
        ids = sched.sample_round()
        offload = plan.choose('csfl_g',ids,stages,batch,world,i) if not audit else []
        overhead = process_time()-start
        if audit:
            assert audit[i-1]['selected']==ids
        work,_ = plan.costs(ids,offload,stages,batch,world,i)
        coord = max(plan.flow(world,i,dict.fromkeys(ids,512),'downlink').values())
        duration = work+coord+server+overhead+plan.synchronization(info,world,i)[0]
        elapsed += duration
        if durations is not None:
            durations.append(duration)
        if i%10==0:
            series.append((elapsed,100*float(metrics[i//10]['accuracy'])))
    return series


def panel(ds,s):
    root = plan.paths(ds,0)[0]
    info,stages,world,_ = plan.inputs(ds,0,s,assignments_file=assignment(ds))
    initial,_ = fast_report.startup(ds,0,s,info,world,5)
    target = update_train.CYCLE/ds/'fold_0'/f'seed_{s}'/'cycle'
    _,signature = update_train.selection(target,ds,0,s,'cycle',info['groups'])
    stamp = plan.load(update_train.ROOT/ds/'0'/str(s)/'decay/run.json')
    assert stamp['selection_sha']==signature
    trace = read_csv(target/'rounds.csv')
    curve = update_train.initial_curve(ds,0,s,target)
    base = [(initial,100*float(update_train.validate_formal_csv(curve)[0]['accuracy'])),
            (initial+sum(float(r['round_s']) for r in trace),0)]
    points,count,_,_ = update_report.replay(ds,0,s,'decay',base)
    assert count==280
    out = {'cycle':points}
    for m in ('random','fedavg_lf','cool_inspired','mu_splitfed','csfl_g'):
        grouped = m in ('mu_splitfed','csfl_g')
        if ds=='kuhar' and grouped:
            out[m] = matched_control(m,s,info,stages,world,initial)
            continue
        data = read_csv(root/'timing'/ds/str(s)/(m+'_curve.csv'))
        shift = float(data[0]['cumulative_s'])-initial if grouped else 0
        out[m] = [(float(r['cumulative_s'])-shift,100*float(r['accuracy'])) for r in data]
    for m in ('stat_cluster','update_cluster'):
        task = job(ds,s,m)
        if not task[-2]:
            verify(task[-1],task[4])
        timing = cluster_replay.replay(task,assignments_file=assignment(ds))
        shift = fast_transfer.stat_start(ds,0,s,world,timing) if m=='stat_cluster' else 0
        out[m] = [(t-shift,a) for _,t,a,_ in new_points(task[-1],Path(timing['timing']),timing['init_s'])]
    return out


def original():
    result = {(d,int(s),m):p for (d,m,f,s),p in curves().items() if f=='0' and m!='cycle'}
    for r in read_csv(OUT/'decay_curves.csv'):
        if r['mode']=='decay' and r['fold']=='0':
            result.setdefault((r['dataset'],int(r['seed']),'cycle'),[]).append(
                (float(r['seconds']),float(r['accuracy'])))
    return result


def average(p,start,end):
    # Stepwise budget evaluation between published checkpoints.
    assert p[0][0]<=start<end<=p[-1][0]
    return sum(a*max(0,min(t2,end)-max(t,start)) for (t,a),(t2,_) in zip(p,p[1:]))/(end-start)


def summarize(data):
    cases,totals = [],[]
    for d in (*ORIGINAL,*DATA):
        for s in SEEDS:
            group = {m:data[d,s,m] for m in METHODS}
            start = max(p[0][0] for p in group.values())
            end = min(p[-1][0] for p in group.values())
            for m,p in group.items():
                assert len(p)==21 and all(x[0]<y[0] for x,y in zip(p,p[1:]))
                goal = TARGET.get(d,80)
                cases.append(dict(dataset=d,seed=s,method=LABELS[m],start=start,end=end,
                    avg=average(p,start,end),early=average(p,start,(start+end)/2),
                    budget=[a for t,a in p if t<=end][-1],final=p[-1][1],finish=p[-1][0],
                    target=goal,hit=crossing(p,goal)))
        for m in METHODS:
            rows = [r for r in cases if r['dataset']==d and r['method']==LABELS[m]]
            hits = [r['hit'] for r in rows if r['hit'] is not None]
            totals.append(dict(dataset=d,method=LABELS[m],**{k:mean(r[k] for r in rows)
                for k in ('avg','early','budget','final','finish')},target=goal,hits=len(hits),
                hit=mean(hits) if hits else None))
        print(d,[(r['method'],round(r['avg'],2)) for r in totals[-8:]],flush=True)
    write_csv(OUT/'extra_runs.csv',cases)
    write_csv(OUT/'extra_summary.csv',totals)


def paired(data):
    rows = []
    for d in (*ORIGINAL,*DATA):
        for s in SEEDS:
            ours = data[d,s,'cycle']
            for m in METHODS:
                if m=='cycle':
                    continue
                ref = data[d,s,m]
                start = max(ours[0][0],ref[0][0])
                end = min(ours[-1][0],ref[-1][0])
                a,b = average(ours,start,end),average(ref,start,end)
                times = sorted({start,end}|{t for p in (ours,ref) for t,_ in p if start<t<end})
                def last(p,t):
                    return next(v for x,v in reversed(p) if x<=t)
                win = sum(y-x for x,y in zip(times,times[1:]) if last(ours,x)>last(ref,x))
                rows.append(dict(dataset=d,seed=s,baseline=LABELS[m],start=start,end=end,
                                 msl=a,reference=b,gain_pp=a-b,ahead_pct=100*win/(end-start)))
    write_csv(OUT/'extra_paired.csv',rows)


def draw(data):
    names = {**ORIGINAL,**DATA}
    plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.right':False,
                         'axes.spines.top':False,'axes.axisbelow':True})
    fig,axes = plt.subplots(2,3,figsize=(12,6.6))
    handles = []
    for ax,(d,title) in zip(axes.flat,names.items(),strict=True):
        for j,m in enumerate(METHODS):
            x,y = zip(*common_grid([data[d,s,m] for s in SEEDS]))
            line, = ax.step(x,y,where='post',c=COLORS[j],ls=STYLES[j],
                           lw=2 if m=='cycle' else 1.2,label=LABELS[m])
            ax.plot(x[-1],y[-1],'o',ms=3,c=COLORS[j])
            if ax is axes[0,0]:
                handles.append(line)
        ax.set_title(title,fontweight='bold')
        ax.set_ylim(0,100)
        ax.grid(color='#dde3e8',lw=.5)
        ax.set_xlabel('Simulated time including startup (s)')
    for ax in axes[:,0]:
        ax.set_ylabel('Test accuracy (%)')
    fig.legend(handles=handles,loc='lower center',ncol=4,frameon=False)
    fig.tight_layout(rect=(0,.1,1,1))
    for ext in ('pdf','png'):
        fig.savefig(OUT/f'extra_time.{ext}',dpi=180)
    plt.close(fig)


def gap_plot(data):
    """Per seed, compare against the highest accuracy available at that instant."""
    fig,axes = plt.subplots(2,3,figsize=(11.8,5.6),sharex=True)
    rows = []
    for ax,(d,title) in zip(axes.flat,{**ORIGINAL,**DATA}.items(),strict=True):
        ax.axhline(0,color='#526479',lw=.8)
        for s,color in zip(SEEDS,('#167269','#b54b28','#3656ab'),strict=True):
            g = {m:data[d,s,m] for m in METHODS}
            lo = max(p[0][0] for p in g.values())
            hi = min(p[-1][0] for p in g.values())
            times = sorted({lo,hi}|{t for p in g.values() for t,_ in p if lo<t<hi})
            gap = []
            for t in times:
                values = {m:next(a for u,a in reversed(p) if u<=t) for m,p in g.items()}
                gap.append(values.pop('cycle')-max(values.values()))
            width = [b-a for a,b in zip(times,times[1:])]
            rows.append(dict(dataset=d,seed=s,start=lo,end=hi,
                ahead_pct=100*sum(w for w,v in zip(width,gap) if v>0)/(hi-lo),
                gap_pp=sum(w*v for w,v in zip(width,gap))/(hi-lo)))
            ax.step([100*(t-lo)/(hi-lo) for t in times],gap,where='post',
                    label=f'Seed {s}',color=color,lw=1.15)
        ax.set_title(title,fontweight='bold')
        ax.grid(alpha=.2)
        ax.set_xlim(0,100)
    for ax in axes[1]:
        ax.set_xlabel('Progress through shared time window (%)')
    for ax in axes[:,0]:
        ax.set_ylabel('MSL minus best baseline (pp)')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
    fig.tight_layout(rect=(0,.06,1,1))
    for ext in ('pdf','png'):
        fig.savefig(OUT/f'extra_gap.{ext}',dpi=180)
    plt.close(fig)
    write_csv(OUT/'extra_gap.csv',rows)


def main():
    data = original()
    for ds in DATA:
        for s in SEEDS:
            for m,p in panel(ds,s).items():
                data[ds,s,m]=p
    assert len(data)==144
    write_csv(OUT/'extra_curves.csv',[
        dict(dataset=d,seed=s,method=m,round=i*10,seconds=t,accuracy=a)
        for (d,s,m),p in data.items() for i,(t,a) in enumerate(p)])
    summarize(data)
    paired(data)
    draw(data)
    gap_plot(data)


if __name__=='__main__':
    main()
