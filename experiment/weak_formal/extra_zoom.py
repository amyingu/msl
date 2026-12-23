"""Render enlarged views from saved checkpoints without rerunning training."""
from collections import defaultdict
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from experiment.weak_formal.time_accuracy import OUT, common_grid, read_csv, plt
from experiment.weak_formal.decay_eight import LABELS
from experiment.weak_formal.extra import DATA
from experiment.weak_formal.time_accuracy import DATA as ORIGINAL

# Simulated seconds and accuracy in percent. Left to right: early and dense regions.
WINDOWS = {
    'pamap2': ((3400,4200,55,92), (3500,6150,78,92)),
    'dsads': ((350,500,50,86), (390,810,74,86)),
    'cremad': ((50,110,56,76), (65,205,68,77)),
    'uci_har': ((260,440,55,94), (300,760,85,93)),
    'kuhar': ((370,520,25,53), (395,830,39,54)),
    'mhealth': ((100,245,50,98), (165,640,88,100)),
}
STYLE = {
    'random': ('#64748b', ':', 'v'),
    'update_cluster': ('#9055ac', '--', 'P'),
    'stat_cluster': ('#b67a00', '-.', '^'),
    'fedavg_lf': ('#00856b', '--', 's'),
    'cool_inspired': ('#df6715', (0,(4,1,1,1)), 'D'),
    'mu_splitfed': ('#0065b3', '-', 'o'),
    'csfl_g': ('#24384a', (0,(6,2)), 'X'),
    'cycle': ('#cf174b', '-', '*'),
}
GROUPS = [('mu_splitfed','csfl_g','stat_cluster','cycle'),
          ('random','update_cluster','fedavg_lf','cool_inspired','cycle')]


def series():
    raw = defaultdict(list)
    for r in read_csv(OUT/'extra_curves.csv'):
        p = raw[r['dataset'],r['method'],int(r['seed'])]
        assert int(r['round']) == 10*len(p)
        p.append((float(r['seconds']),float(r['accuracy'])))
    assert len(raw)==144 and all(len(p)==21 for p in raw.values())
    return {(d,m):list(common_grid([raw[d,m,s] for s in (101,202,303)]))
            for d in WINDOWS for m in STYLE}


def style(m):
    color,ls,marker = STYLE[m]
    return dict(color=color,ls=ls,marker=marker,lw=1.95 if m=='cycle' else 1.35,
                ms=7 if m=='cycle' else 4.2,mfc=color if m=='cycle' else 'white',
                mew=.9,label=LABELS[m])


def panel(ax, data, d, title, window=None, methods=STYLE):
    for m in methods:
        x,y = zip(*data[d,m])
        # Offset markers so coincident steps remain distinguishable.
        ax.step(x,y,where='post',markevery=(list(STYLE).index(m)%6,6),**style(m))
    ax.set_title(title,loc='left',weight='bold',pad=9,color='#192e44')
    ax.set_xlabel('Simulated time including startup (s)')
    ax.set_ylabel('Test accuracy (%)')
    ax.grid(color='#dce3ea',lw=.55)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MaxNLocator(7))
    ax.yaxis.set_major_locator(MaxNLocator(7))
    if window:
        ax.set_xlim(*window[:2])
        ax.set_ylim(*window[2:])
    else:
        ax.set_ylim(0,100)
        x0,x1,y0,y1 = WINDOWS[d][1]
        ax.add_patch(plt.Rectangle((x0,y0),x1-x0,y1-y0,fc='#eaf2fb',ec='#839ab0',
                                   lw=.9,ls='--',zorder=0))


def legend(fig):
    fig.legend(handles=[Line2D([],[],**style(m)) for m in STYLE],loc='lower center',
               ncol=4,frameon=False,handlelength=3.4,columnspacing=2.5)


def main():
    data = series()
    names = {**ORIGINAL,**DATA}
    plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.right':False,
                         'axes.spines.top':False,'axes.titlelocation':'left'})
    fig,axes = plt.subplots(3,2,figsize=(14,12))
    for ax,d in zip(axes.flat,WINDOWS,strict=True):
        panel(ax,data,d,names[d],WINDOWS[d][1])
    legend(fig)
    fig.tight_layout(rect=(0,.052,1,1),h_pad=2,w_pad=2)
    for ext in ('pdf','png'):
        fig.savefig(OUT/f'extra_zoom.{ext}',dpi=200)
    plt.close(fig)
    with PdfPages(OUT/'extra_detail.pdf') as pdf:
        for d,(early,zoom) in WINDOWS.items():
            fig,axes = plt.subplots(2,2,figsize=(14,8.6))
            fig.suptitle(names[d],weight='bold',fontsize=16)
            panel(axes[0,0],data,d,'Full range')
            panel(axes[0,1],data,d,'Early training',early)
            for ax,group in zip(axes[1],GROUPS):
                title='MSL vs. '+', '.join(LABELS[m] for m in group[:-1])
                panel(ax,data,d,title,zoom,group)
            legend(fig)
            fig.tight_layout(rect=(0,.065,1,.96),h_pad=2)
            pdf.savefig(fig)
            plt.close(fig)


if __name__=='__main__':
    main()
