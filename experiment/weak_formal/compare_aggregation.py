"""Compare two evaluation protocols on paired CREMA-D 90 s training runs."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import mean

from experiment.weak_formal.budget import (
    LABELS, METHODS, OUT, method_curve, plot, plt, read_csv, write_csv,
)
from experiment.weak_formal.time_accuracy import crossing


def main(root):
    base = OUT/'budget'/'cremad90_eval1'
    out = OUT/'budget'/'cremad90_aggregate'
    out.mkdir(parents=True, exist_ok=True)
    fixed = defaultdict(list)
    for r in read_csv(base/'checkpoints.csv'):
        key = r['dataset'],r['method'],r['fold'],r['seed']
        fixed[key].append((float(r['seconds']),float(r['accuracy'])))
    assert len(fixed)==24
    plot(base,fixed,{'cremad':90})
    averaged, records, summary, targets = {}, [], [], []
    for k,p in fixed.items():
        rows = read_csv(root.joinpath(k[0],k[2],k[1],k[3])/'checkpoints.csv')
        q = [(float(r['seconds']),float(r['accuracy'])) for r in rows]
        assert [int(r['round']) for r in rows]==list(range(len(p))), k
        assert [t for t,_ in p]==[t for t,_ in q] and p[::10]==q[::10], k
        if k[1] in ('random','fedavg_lf','cool_inspired'):
            assert p==q, k
        averaged[k] = q
        records.extend(rows)
    write_csv(out/'checkpoints.csv',records)
    plot(out,averaged,{'cremad':90})
    for m in METHODS:
        keys = [k for k in fixed if k[1]==m]
        assert len(keys)==3
        delta = [b-a for k in keys for i,((_,a),(_,b)) in enumerate(zip(fixed[k],averaged[k]))
                 if i%10]
        a,b = [mean(data[k][-1][1] for k in keys) for data in (fixed,averaged)]
        def unchanged(data):
            return sum(a==b for k in keys for i,((_,a),(_,b)) in
                       enumerate(zip(data[k],data[k][1:]),1) if i%10)
        summary.append(dict(method=LABELS[m],fixed=a,aggregate=b,delta_pp=b-a,
                            fixed_flat=unchanged(fixed),aggregate_flat=unchanged(averaged),
                            off_sync=len(delta),changed=sum(d!=0 for d in delta),
                            mean_abs_pp=mean(map(abs,delta)),max_abs_pp=max(map(abs,delta))))
        for goal in (50,60,65,70,75):
            row = dict(method=LABELS[m],target=goal)
            for name,data in [('fixed',fixed),('aggregate',averaged)]:
                times = [crossing(data[k],goal) for k in keys]
                hits = [t for t in times if t is not None]
                row[name+'_hits'] = len(hits)
                row[name+'_mean_s'] = mean(hits) if hits else None
            targets.append(row)
    write_csv(out/'comparison.csv',summary)
    write_csv(out/'targets_comparison.csv',targets)
    fig,axes = plt.subplots(2,2,figsize=(11,6.5),layout='constrained')
    for ax,m in zip(axes.flat,('cycle','mu_splitfed','csfl_g','stat_cluster')):
        for data,label,color,ls in [(fixed,'Fixed representative','#155db3','-'),
                                   (averaged,'Temporary average','#c64a15','--')]:
            x,y = zip(*method_curve(data,'cremad',m,90))
            ax.plot(x,y,color=color,ls=ls,lw=1.5,label=label)
        ax.set(title=LABELS[m],ylim=(55,77),xlim=(50,90))
        ax.grid(alpha=.2)
        ax.axhline(70,color='gray',ls=':',lw=.9)
    axes[0,0].legend(loc='lower right',fontsize=8)
    fig.supxlabel('Simulated time including startup (s)')
    fig.supylabel('Mean test accuracy (%)')
    for ext in ('pdf','png'):
        fig.savefig(out/f'comparison.{ext}',dpi=165)
    plt.close(fig)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    main(parser.parse_args().root)
