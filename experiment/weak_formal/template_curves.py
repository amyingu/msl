"""Four-panel seven-seed mean accuracy plots from constrained checkpoints."""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import StrMethodFormatter
import numpy as np

ROOT = Path(__file__).resolve().parent/'results/constrained'
DATA = dict(pamap2='PAMAP2', dsads='DSADS', cremad='CREMA-D', uci_har='UCI-HAR')
SEEDS = (1,42,7,3407,101,202,303)
METHODS = dict(cycle='MSL (Proposed)',random='RandomSL',update_cluster='UpdateCluster-SL',
               stat_cluster='StatCluster-SL',fedavg_lf='FedAvg-LF',cool_inspired='COOL-inspired',
               mu_splitfed='MU-SplitFed',csfl_g='CSFL-G')
COLORS = ['#0073CF','#009900','#00D2D3','#8B4513','#FF5733','#9966FF','#FFCC00','#343434']
STYLES = ['-','--',(0,(4,2)),'-.','--','-.','-',(0,(1,1.4))]


# 每张子图独立配置。横轴单位为秒，纵轴单位为百分比，刻度从下限开始。
# 例如局部放大可设 min_time=0, max_time=2000, x_tick_interval=400,
# y_min=60, y_max=90, y_tick_interval=5。只改变显示范围，不改变均值计算。
AXES = {
    'training_s': {
        'pamap2': dict(min_time=0, max_time=9000, x_tick_interval=1000,
                       y_min=30, y_max=90, y_tick_interval=10),
        'dsads': dict(min_time=0, max_time=1800, x_tick_interval=200,
                      y_min=30, y_max=90, y_tick_interval=10),
        'cremad': dict(min_time=0, max_time=440, x_tick_interval=40,
                       y_min=55, y_max=80, y_tick_interval=5),
        'uci_har': dict(min_time=0, max_time=1600, x_tick_interval=200,
                        y_min=30, y_max=100, y_tick_interval=20),
    },
    'end_to_end_s': {
        'pamap2': dict(min_time=17000, max_time=37000, x_tick_interval=4000,
                       y_min=0, y_max=100, y_tick_interval=20),
        'dsads': dict(min_time=1700, max_time=4900, x_tick_interval=800,
                      y_min=0, y_max=100, y_tick_interval=20),
        'cremad': dict(min_time=400, max_time=750, x_tick_interval=50,
                       y_min=0, y_max=100, y_tick_interval=20),
        'uci_har': dict(min_time=1300, max_time=4300, x_tick_interval=500,
                        y_min=0, y_max=100, y_tick_interval=20),
    },
}


def set_axes(ax, *, min_time, max_time, x_tick_interval, y_min, y_max, y_tick_interval,
             y_tick_decimals=None):
    for axis,lo,hi,step in [(ax.xaxis,min_time,max_time,x_tick_interval),
                            (ax.yaxis,y_min,y_max,y_tick_interval)]:
        if step <= 0 or hi <= lo:
            raise ValueError('刻度间距必须为正，坐标上限必须大于下限')
        axis.set_ticks(lo + np.arange(int(np.floor((hi-lo)/step + 1e-10))+1)*step)
    ax.set_xlim(min_time,max_time)
    ax.set_ylim(y_min,y_max)
    ax.ticklabel_format(axis='x',style='plain',useOffset=False)
    if y_tick_decimals is not None:
        ax.yaxis.set_major_formatter(StrMethodFormatter('{x:.'+str(y_tick_decimals)+'f}'))


def average(curves,field):
    x = np.array([[float(r[field]) for r in c] for c in curves])
    y = np.array([[float(r['accuracy']) for r in c] for c in curves])
    assert x.shape==(7,201) and (np.diff(x)>0).all()
    lo,hi = max(x[:,0]),min(x[:,-1])
    assert lo<hi
    t = np.unique(x[(x>=lo)&(x<=hi)])
    return t,np.mean([v[np.searchsorted(u,t,side='right')-1] for u,v in zip(x,y)],axis=0)


def draw(runs,field,title):
    fig,axes = plt.subplots(2,2,figsize=(11.7,7))
    for j,(ax,(d,name)) in enumerate(zip(axes.flat,DATA.items())):
        for i,(m,label) in enumerate(METHODS.items()):
            t,acc = average([runs[d,m,s] for s in SEEDS],field)
            ax.plot(t,acc,color=COLORS[i],linestyle=STYLES[i],label=label,
                    linewidth=2,zorder=10 if not i else 3)
        set_axes(ax,**AXES[field][d])
        ax.set_xlabel(title+' time (s)',fontsize=10)
        ax.set_ylabel('Accuracy (%)',fontsize=10)
        ax.legend(fontsize=8.5,loc='lower center',bbox_to_anchor=(.5,1),frameon=True,ncol=4,framealpha=.37,
                  columnspacing=.8,labelspacing=.3,edgecolor='black',handlelength=2.2,
                  handletextpad=.45)
        ax.grid(True,axis='y',linestyle='--',linewidth=1.5,color='#c7c7c7',alpha=.7)
        ax.tick_params(labelsize=10,width=1.5,direction='in',top=False,right=False)
        for spine in ax.spines.values():
            spine.set_linewidth(2.5)
        ax.text(.5,-.24,f'({chr(97+j)}) Accuracy curves on {name}',fontsize=12,
                ha='center',va='top',transform=ax.transAxes)
    fig.subplots_adjust(left=.065,right=.985,bottom=.115,top=.925,wspace=.17,hspace=.61)
    return fig


def main():
    runs = defaultdict(list)
    with (ROOT/'checkpoints.csv').open() as f:
        for r in csv.DictReader(f):
            if r['dataset'] in DATA:
                runs[r['dataset'],r['method'],int(r['seed'])].append(r)
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Liberation Serif',
                         'DejaVu Serif','STIXGeneral'],'font.weight':'bold','axes.labelweight':'bold',
                         'axes.xmargin':0,'axes.ymargin':0,'pdf.fonttype':42,'axes.axisbelow':True})
    with PdfPages(ROOT/'four_mean.pdf') as pdf:
        for field,title in [('training_s','Collaborative training'),('end_to_end_s','End-to-end')]:
            fig = draw(runs,field,title)
            pdf.savefig(fig,bbox_inches='tight',pad_inches=.05)
            fig.savefig(ROOT/f'four_mean_{field[:-2]}.png',dpi=300,bbox_inches='tight',pad_inches=.05)
            plt.close(fig)


if __name__=='__main__':
    main()
