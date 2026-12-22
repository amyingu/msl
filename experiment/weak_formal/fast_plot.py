"""Compare all fixed interventions and show the paired dispersion."""
from matplotlib.lines import Line2D
from experiment.weak_formal.figures import plt, DATA
from experiment.weak_formal.fast_report import MODES, OUT, read_csv

LABELS=['Original','Reference (5 epochs)','Reference (2 epochs)','Feedback only','Reference (5) + feedback']
COLORS=['#515865','#007f77','#c5730b','#7152ad','#116aaf']


def main():
    summary={(r['dataset'],r['mode']):r for r in read_csv(OUT/'fast_summary.csv')}
    rows=read_csv(OUT/'fast_runs.csv')
    plt.rcParams.update({'font.size':9,'pdf.fonttype':42})
    fig,axes=plt.subplots(2,3,figsize=(11,5.6),layout='constrained')
    for col,(ds,title) in enumerate(DATA.items()):
        a,b=axes[:,col]
        a.set_title(title,fontweight='bold')
        for i,m in enumerate(MODES):
            r=summary[ds,m]
            total,init=float(r['seconds']),float(r['init_s'])
            color=COLORS[i]
            a.barh(i,init,color=color,height=.64)
            a.barh(i,total-init,left=init,color=color,height=.64,alpha=.3)
            a.text(total+float(summary[ds,'base']['seconds'])*.02,i,f'{total:.0f}',va='center')
            vals=[float(x['gain_pp']) for x in rows if x['dataset']==ds and x['mode']==m]
            b.scatter(vals,[i+0.32*(j/max(len(vals)-1,1)-.5) for j in range(len(vals))],
                      color=color,s=16,alpha=.48,edgecolors='none')
            b.scatter([float(r['gain_pp'])],[i],marker='D',s=39,color=color,edgecolors='#1b2436',lw=.8)
        a.set_xlim(0,1.2*float(summary[ds,'base']['seconds']))
        a.set_xlabel('Simulated time (s)')
        b.axvline(0,color='#747e8a',ls='--',lw=.9,zorder=0)
        b.set_xlabel('Accuracy change (percentage points)')
        for axis in (a,b):
            axis.set_yticks(range(5),LABELS if col==0 else ['']*5)
            axis.set_ylim(4.6,-.6)
            axis.spines[['top','right','left']].set_visible(False)
            axis.tick_params(axis='y',length=0)
            axis.set_axisbelow(True)
            axis.grid(axis='x',lw=.6,color='#dce1e5')
    a,b=axes[:,0]
    a.legend(handles=[Line2D([0],[0],color='#515865',lw=6,label='Startup'),
                      Line2D([0],[0],color='#515865',alpha=.3,lw=6,label='200 rounds')],
             loc='upper left',bbox_to_anchor=(0,-.24),frameon=False,ncol=2)
    b.legend(handles=[Line2D([0],[0],marker=k,ls='none',color='#515865',label=l)
                      for k,l in [('o','Fold and seed'),('D','Mean')]],
             loc='upper left',bbox_to_anchor=(0,-.24),frameon=False,ncol=2)
    for ext in ('pdf','png'):
        fig.savefig(OUT/('fast_comparison.'+ext),dpi=180)


if __name__=='__main__':
    main()
