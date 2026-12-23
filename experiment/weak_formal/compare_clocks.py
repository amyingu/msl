"""Publish matched fixed-split evidence from the two budget replays."""
from pathlib import Path
from argparse import ArgumentParser
from statistics import mean
from shutil import copyfile
from experiment.weak_formal.budget import (
    NAMES, OUT, METHODS, LABELS, DEFAULTS, archived, read_csv, write_csv,
    method_curve, plt, style,
)
from experiment.weak_formal.clocks import rebase


def main(root):
    dest = OUT/'clocks'
    raw = archived(NAMES,False)
    clocks = {}
    for clock in ('training','end-to-end'):
        series,_ = rebase(raw,clock)
        clocks[clock] = series
        src = root/('budget_replay_fixed_'+clock)
        folder = dest/clock
        folder.mkdir(exist_ok=True,parents=True)
        rows = read_csv(src/'runs.csv')
        assert len(rows)==len(raw)
        for r in rows:
            d,m,f,s = (r[x] for x in ('dataset','method','fold','seed'))
            p = series[d,m,f,s]
            end = float(r['budget_s'])
            assert end==min(v[-1][0] for k,v in series.items() if k[0]==d)
            assert max(pt for pt in p if pt[0]<=end)==(float(r['seconds']),float(r['accuracy']))
        for name in ('summary.csv','runs.csv','startup.csv','targets.csv','tta.csv','tta_wide.tex',
                     'config.json','budget_lines.pdf','budget_lines_zoom.pdf','budget.pdf'):
            copyfile(src/name,folder/name)
    paired_tables(dest,clocks,10)


def paired_tables(dest,clocks,interval):
    paired, hits, endpoints = [],[],[]
    raw = clocks['training']
    for d in NAMES:
        for m in METHODS:
            keys = [k for k in raw if k[:2]==(d,m)]
            assert len(keys)==3
            for target in DEFAULTS[d]:
                selected = []
                for k in keys:
                    i = next((j for j,(_,a) in enumerate(raw[k]) if a>=target),None)
                    row = dict(dataset=d,method=m,seed=k[3],target=target,
                               first_round=interval*i if i is not None else None)
                    for clock,data in clocks.items():
                        row[clock] = data[k][i][0] if i is not None else None
                    hits.append(row)
                    if i is not None:
                        selected.append(row)
                paired.append(dict(dataset=d,method=LABELS[m],target=target,hits=len(selected),
                                   **{c:mean(r[c] for r in selected) if selected else None for c in clocks}))
    write_csv(dest/'paired_200.csv',paired)
    write_csv(dest/'paired_200_runs.csv',hits)
    fig,axes = plt.subplots(1,2,figsize=(12,5),sharey=True)
    for ax,(clock,series) in zip(axes,clocks.items()):
        for m in METHODS:
            subset = {k:p for k,p in series.items() if k[:2]==('cremad',m)}
            assert all(p[0][0]<90<=p[-1][0] for p in subset.values())
            x,y = zip(*method_curve(subset,'cremad',m,90))
            ax.plot(x,y,markevery=[-1],**style(m))
            endpoints.append(dict(clock=clock,method=LABELS[m],accuracy=y[-1],
                                  mean_round=mean(interval*max(i for i,(t,_) in enumerate(p) if t<=90)
                                                  for p in subset.values())))
        ax.set(xlim=(0,90),ylim=(0,80),title=clock.capitalize(),xlabel='Simulated time (s)')
        ax.grid(alpha=.2)
    axes[0].set_ylabel('CREMA-D mean test accuracy (%)')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False)
    fig.tight_layout(rect=(0,.12,1,1))
    for ext in ('pdf','png'):
        fig.savefig(dest/f'cremad90.{ext}',dpi=160)
    plt.close(fig)
    write_csv(dest/'cremad90.csv',endpoints)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    main(parser.parse_args().root)
