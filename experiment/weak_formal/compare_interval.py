"""Compare CREMA-D 90-second observations at one- and ten-round intervals."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from experiment.weak_formal.budget import LABELS, METHODS, OUT, grid, plt, read_csv, style, write_csv
from experiment.weak_formal.time_accuracy import crossing


def main(root):
    out = OUT/'budget'/'cremad90_eval1'
    out.mkdir(parents=True,exist_ok=True)
    reference = defaultdict(list)
    for r in read_csv(OUT/'extra_curves.csv'):
        if r['dataset']=='cremad' and float(r['seconds'])<=90:
            reference[r['method'],r['seed']].append((float(r['seconds']),float(r['accuracy'])))
    dense = {}
    records = []
    for k,old in reference.items():
        m,s = k
        rows = read_csv(root/'cremad'/'0'/m/s/'checkpoints.csv')
        p = [(float(r['seconds']),float(r['accuracy'])) for r in rows]
        assert [int(r['round']) for r in rows]==list(range(len(p)))
        assert p[::10]==old and p[-1][0]<=90, k
        dense[k] = p
        records.extend(rows)
    assert len(dense)==24 and sum(map(len,reference.values()))==115
    write_csv(out/'checkpoints.csv',records)
    table = []
    for m in METHODS:
        for goal in (50,60,65,70,75):
            keys = [k for k in reference if k[0]==m]
            hits = [[crossing(series[k],goal) for k in keys] for series in (reference,dense)]
            paired = [(a,b) for a,b in zip(*hits) if a is not None]
            assert all(b<=a for a,b in paired)
            row = dict(method=LABELS[m],target=goal)
            for interval,values in zip((10,1),hits):
                valid = [t for t in values if t is not None]
                row[f'hits_{interval}'] = len(valid)
                row[f'mean_s_{interval}'] = mean(valid) if valid else None
            row['paired_earlier_s'] = mean(a-b for a,b in paired) if paired else None
            table.append(row)
    write_csv(out/'interval.csv',table)
    fig,axes = plt.subplots(2,2,figsize=(12.6,7.6),sharex=True,sharey='row')
    for j,(interval,data) in enumerate(((10,reference),(1,dense))):
        axes[0,j].set_title('Every 10 rounds' if j==0 else 'Every round',weight='bold')
        for i,methods in enumerate((METHODS,('mu_splitfed','csfl_g','stat_cluster','cycle'))):
            ax=axes[i,j]
            for m in methods:
                points = list(grid({k:p for k,p in data.items() if k[0]==m},90))
                times = [t for t,_ in points]
                values = [mean(v.values()) for _,v in points]
                ax.step(times,values,where='post',markevery=[-1],**style(m))
            ax.grid(alpha=.25)
            ax.set_axisbelow(True)
            ax.set_ylim((0,80) if i==0 else (55,77))
            ax.set_xlim(50,90)
            if i==1:
                ax.axhline(70,ls=':',color='#677482',lw=.9)
                ax.set_xlabel('Simulated time including startup (s)')
            if j==0:
                ax.set_ylabel('Mean test accuracy (%)')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False)
    fig.tight_layout(rect=(0,.085,1,1))
    for ext in ('pdf','png'):
        fig.savefig(out/f'interval.{ext}',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    main(parser.parse_args().root)
