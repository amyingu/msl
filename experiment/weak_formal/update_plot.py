"""Common elapsed-time comparison against Ref-5 and MU-SplitFed."""
from collections import defaultdict
from experiment.weak_formal.time_accuracy import DATA, OUT, TARGET, common_grid, curves, crossing, plt, read_csv
from experiment.weak_formal.update_report import ALL

LABELS=['Ref-5 (one step)','Warm-up (20 rounds)','Five steps','Adaptive','MU-SplitFed']
STYLES={
    'one': ('#526479','--'),
    'warm20': ('#00776e','-'),
    'decay': ('#bd1d4c','-'),
    'warm10': ('#bd1d4c','-'),
    'five': ('#c97522',':'),
    'adaptive': ('#bd1d4c','-'),
    'mu_splitfed': ('#2566aa','-.'),
}


def main(*, modes=ALL, labels=LABELS, stem="update"):
    series=defaultdict(list)
    for r in read_csv(OUT/(stem+'_curves.csv')):
        series[r['dataset'],r['mode'],r['fold'],r['seed']].append((float(r['seconds']),float(r['accuracy'])))
    for key,p in curves().items():
        if key[1]=='mu_splitfed':
            series[key]=p
    assert len(series)==30*(len(modes)+1)
    plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.right':False,'axes.spines.top':False})
    fig,axes=plt.subplots(3,3,figsize=(11.8,8.2),sharex='col')
    handles=[]
    for j,(ds,title) in enumerate(DATA.items()):
        top,zoom,rate=axes[:,j]
        target=TARGET[ds]
        top.set_title(title,fontweight='bold')
        lo=min(p[0][0] for (d,*_),p in series.items() if ds==d)
        hi=max(p[-1][0] for (d,*_),p in series.items() if ds==d)
        for i,m in enumerate((*modes,'mu_splitfed')):
            group=[p for (d,k,_,_),p in series.items() if d==ds and k==m]
            x,y=zip(*common_grid(group))
            color,style=STYLES[m]
            opts=dict(color=color,label=labels[i],lw=1.6,ls=style)
            for ax in (top,zoom):
                line,=ax.step(x,y,where='post',**opts)
                ax.plot(x[-1],y[-1],marker='o',color=color,ms=3)
            if not j:
                handles.append(line)
            events=sorted(t for p in group if (t:=crossing(p,target)) is not None)
            yy=[100*k/len(group) for k in range(len(events)+1)]
            rate.step([lo,*events,hi],[*yy,yy[-1]],where='post',**opts)
        for ax in (top,zoom):
            ax.axhline(target,color='#677482',lw=.8,ls='--',zorder=0)
        for ax in (top,zoom,rate):
            ax.set_axisbelow(True)
            ax.grid(lw=.45,color='#d1dce5')
            ax.set_xlim(lo-.03*(hi-lo),hi+.03*(hi-lo))
        top.set_ylim(0,100)
        zoom.set_ylim(target-9,target+12)
        rate.set_ylim(-4,106)
        rate.set_xlabel('Simulated time including startup (s)')
        rate.text(.98,.07,f'Target {target}%',transform=rate.transAxes,ha='right')
        if not j:
            top.set_ylabel('Test accuracy (%)')
            zoom.set_ylabel('Accuracy near target (%)')
            rate.set_ylabel('Runs reaching target (%)')
    fig.legend(handles=handles,loc='lower center',ncol=5,frameon=False)
    fig.tight_layout(rect=(0,.05,1,1))
    for ext in ('pdf','png'):
        fig.savefig(OUT/(stem+'_time.'+ext),dpi=180)
    plt.close(fig)


if __name__=='__main__':
    main()
