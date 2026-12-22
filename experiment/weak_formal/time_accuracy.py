"""Common-clock test accuracy and empirical first passage at fixed targets."""
from bisect import bisect_right
from collections import defaultdict
from math import isclose
from statistics import mean, median

from experiment.weak_formal.cluster_report import DATA, LABELS, ORDER, OUT, read_csv, write_csv
from experiment.weak_formal.figures import plt

METHODS = ORDER[:-1]
NAMES = {**LABELS, 'cycle':'MSL (Ref-5)'}
TARGET = {'pamap2':80, 'dsads':80, 'cremad':70}
COLORS = ['#768291','#77509b','#b47b00','#008573','#ae5333','#1666a2','#374e66','#cc164b']
STYLES = [':','--','-.','--',':','-','-.','-']


def crossing(points, threshold, consecutive=1):
    count = 0
    for t, acc in points:
        count = count+1 if acc >= threshold else 0
        if count == consecutive:
            return t
    return None


def common_grid(series):
    """Start once every replicate has a model. Hold the last published checkpoint."""
    start = max(p[0][0] for p in series)
    times = sorted({t for p in series for t,_ in p if t >= start})
    for t in times:
        values = [p[bisect_right(p,(t,float('inf')))-1][1] for p in series]
        yield t, mean(values)


def curves():
    shift = {(r['dataset'],r['method'],r['fold'],r['seed']):r
             for r in read_csv(OUT/'fast_shared_runs.csv')}
    series = defaultdict(list)
    for r in read_csv(OUT/'eight_curves.csv'):
        key = r['dataset'],r['method'],r['fold'],r['seed']
        assert int(r['round']) == 10*len(series[key])
        series[key].append((float(r['seconds'])-float(shift[key]['delta']),float(r['accuracy'])))
    assert len(series)==len(shift)==240
    for key,p in series.items():
        assert len(p)==21 and all(a[0]<b[0] for a,b in zip(p,p[1:]))
        assert isclose(p[-1][0],float(shift[key]['seconds']))
        assert isclose([a for t,a in p if t<=float(shift[key]['deadline'])][-1],float(shift[key]['acc']))
    for r in read_csv(OUT/'fast_runs.csv'):
        if r['mode']=='ref5':
            p=series[r['dataset'],'cycle',r['fold'],r['seed']]
            hit=crossing(p,TARGET[r['dataset']])
            assert (hit is None and not r['hit_s']) or isclose(hit,float(r['hit_s']))
    return series


def summarize(series):
    runs,stats,grid=[],[],[]
    for ds,target in TARGET.items():
        for m in METHODS:
            group={(f,s):p for (d,name,f,s),p in series.items() if (d,name)==(ds,m)}
            for t,a in common_grid(group.values()):
                grid.append(dict(dataset=ds,method=m,seconds=t,accuracy=a))
            for threshold in (target-5,target,target+5):
                hits=[]
                for (f,s),p in group.items():
                    hit=crossing(p,threshold)
                    confirmed=crossing(p,threshold,2)
                    record=dict(dataset=ds,fold=f,seed=s,method=m,target=threshold,first_s=hit,
                        first_round=next((10*i for i,(t,_) in enumerate(p) if t==hit),None),
                        first_acc=next((a for t,a in p if t==hit),None),confirmed_s=confirmed,
                        finish_s=p[-1][0],final_acc=p[-1][1])
                    runs.append(record)
                    hits.append(record)
                def moments(field):
                    vals=[r[field] for r in hits if r[field] is not None]
                    return len(vals),mean(vals) if vals else None,median(vals) if vals else None
                n,avg,med=moments('first_s')
                n2,avg2,_=moments('confirmed_s')
                stats.append(dict(dataset=ds,method=m,target=threshold,n=len(hits),hits=n,
                    hit_pct=100*n/len(hits),mean_hit_s=avg,median_hit_s=med,confirmations=n2,
                    mean_confirm_s=avg2,mean_finish_s=mean(r['finish_s'] for r in hits)))
    write_csv(OUT/'time_targets_runs.csv',runs)
    write_csv(OUT/'time_targets.csv',stats)
    write_csv(OUT/'time_accuracy.csv',grid)
    return stats


def plot(series, *, names=NAMES, stem="time_accuracy", out=OUT):
    plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.right':False,
                         'axes.spines.top':False,'axes.axisbelow':True})
    fig,axes=plt.subplots(3,3,figsize=(12,8.3),sharex='col')
    handles=[]
    for j,(ds,title) in enumerate(DATA.items()):
        top,zoom,rate=axes[:,j]
        target=TARGET[ds]
        top.set_title(title,fontweight='bold',pad=9)
        low=min(p[0][0] for (d,*_),p in series.items() if d==ds)
        high=max(p[-1][0] for (d,*_),p in series.items() if d==ds)
        for i,m in enumerate(METHODS):
            group=[p for (d,k,_,_),p in series.items() if (d,k)==(ds,m)]
            x,y=zip(*common_grid(group))
            opts=dict(color=COLORS[i],ls=STYLES[i],lw=2.0 if m=='cycle' else 1.15,label=names[m])
            for ax in (top,zoom):
                line,=ax.step(x,y,where='post',**opts)
                ax.plot(x[-1],y[-1],'o',color=COLORS[i],ms=3)
            if not j:
                handles.append(line)
            times=sorted(t for p in group if (t:=crossing(p,target)) is not None)
            rate.step([low,*times,high],[0,*[100*k/len(group) for k in range(1,len(times)+1)],
                      100*len(times)/len(group)],where='post',**opts)
        for ax in (top,zoom):
            ax.axhline(target,color='#465569',lw=.8,ls='--',zorder=0)
        top.set_ylim(0,100)
        zoom.set_ylim(target-12,target+13)
        rate.set_ylim(-4,106)
        rate.set_xlabel('Elapsed simulated time (s)')
        rate.text(.98,.07,f'Target {target}%',ha='right',transform=rate.transAxes,
                  bbox=dict(facecolor='white',edgecolor='none',alpha=.85))
        for ax in (top,zoom,rate):
            ax.grid(color='#dde3e8',lw=.5)
            ax.set_xlim(low-.025*(high-low),high+.025*(high-low))
        if not j:
            top.set_ylabel('Test accuracy (%)')
            zoom.set_ylabel('Accuracy near target (%)')
            rate.set_ylabel('Runs reaching target (%)')
    fig.legend(handles=handles,loc='lower center',ncol=4,frameon=False)
    fig.tight_layout(rect=(0,.073,1,1))
    for ext in ('pdf','png'):
        fig.savefig(out/(stem+'.'+ext),dpi=190)
    plt.close(fig)


def main():
    data=curves()
    stats=summarize(data)
    plot(data)
    lines=[r'\begin{tabular}{llrrrr}',r'\hline',
           r'Dataset & Method & Target & Hits & Mean (s) & Median (s) \\',r'\hline']
    for r in stats:
        ds=r['dataset']
        if r['target']!=TARGET[ds]:
            continue
        fmt=lambda x:'--' if x is None else f'{x:.1f}'
        fields=[DATA[ds] if r['method']=='random' else '',NAMES[r['method']],str(TARGET[ds])+r'\%',
                f"{r['hits']}/{r['n']}",fmt(r['mean_hit_s']),fmt(r['median_hit_s'])]
        lines.append(' & '.join(fields)+r' \\')
        if r['method']=='cycle':
            lines.append(r'\hline')
    (OUT/'time_targets.tex').write_text('\n'.join(lines+[r'\end{tabular}','']))


if __name__=='__main__':
    main()
