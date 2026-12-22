"""Eight-method accuracy by round and simulated time, averaging fixed checkpoints."""
from statistics import mean
from experiment.weak_formal.cluster_report import OUT, DATA, ORDER, LABELS, read_csv
from experiment.weak_formal.figures import plt


def main():
    rows=read_csv(OUT/'eight_curves.csv')
    assert len(rows)==5040
    plt.rcParams.update({'font.size':9,'pdf.fonttype':42})
    fig,axes=plt.subplots(2,3,figsize=(11,6.3))
    handles=[]
    for j,(ds,title) in enumerate(DATA.items()):
        axes[0,j].set_title(title,fontweight='bold')
        for i,m in enumerate(ORDER[:-1]):
            group=[r for r in rows if r['dataset']==ds and r['method']==m]
            points=[[r for r in group if int(r['round'])==t] for t in range(0,201,10)]
            def avg(k):
                return [mean(float(r[k]) for r in batch) for batch in points]
            for ax,key in zip(axes[:,j],('round','seconds')):
                line,=ax.plot(avg(key),avg('accuracy'),label=LABELS[m],lw=2 if m=='cycle' else 1.3,
                    color=['#70777c','#7561ac','#d17e25','#127f77','#996023','#72943a','#1869ac','#be2346'][i],
                    marker='os^DvPX*'[i],ms=4,markevery=(i%4,4),ls=['--','-.','--','-',':','-.',':','-'][i])
                if j==0 and key=='round':
                    handles.append(line)
                ax.grid(axis='y',color='#dce1e5',linewidth=.6)
                ax.spines[['top','right']].set_visible(False)
                ax.set_xlabel('Training round' if key=='round' else 'Simulated time incl. startup (s)')
                ax.set_ylim(0,100)
                if not j:
                    ax.set_ylabel('Test accuracy (%)')
    fig.legend(handles=handles,loc='lower center',ncol=4,frameon=False)
    fig.tight_layout(rect=(0,.1,1,1))
    for ext in ('pdf','png'):
        fig.savefig(OUT/('eight.'+ext),dpi=180)


if __name__=='__main__':
    main()
