"""Seven-seed accuracy at common timestamps and first-passage summaries."""
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .seven_tta import ROOT, OUT, SEEDS, CLOCKS, b

DEST = OUT/'overview'
METHODS = ['cycle'] + [m for m in b.METHODS if m != 'cycle']
LABELS = ['MSL'] + [b.LABELS[m] for m in METHODS[1:]]
COLORS = ['#c61932','#64748b','#9163b6','#b88606','#009679','#da6814','#1462ba','#0d9cb6']


def plot(clock, field, runs, dest=DEST, suffix=''):
    fig, axes = plt.subplots(3, 2, figsize=(15, 12))
    title = 'Collaborative training' if clock == 'training' else 'End-to-end'
    fig.suptitle(title+'   |   Test accuracy over time'+suffix, y=.986, size=19, weight='bold')
    records = []
    for ax, (d, name) in zip(axes.flat, b.NAMES.items()):
        start, end = [], []
        for i, m in enumerate(METHODS):
            curves = [runs[d, m, s] for s in SEEDS]
            x = np.array([[float(r[field]) for r in c] for c in curves])
            y = np.array([[float(r['accuracy']) for r in c] for c in curves])
            assert x.shape == (7, 201) and (np.diff(x) >= 0).all()
            lo, hi = max(x[:, 0]), min(x[:, -1])
            assert lo < hi
            start.append(lo)
            end.append(hi)
            t = np.unique(x[(x >= lo) & (x <= hi)])
            acc = np.mean([v[np.searchsorted(u, t, side='right')-1] for u, v in zip(x, y)], axis=0)
            records.extend(dict(dataset=d, method=m, seconds=a, mean_accuracy=z) for a,z in zip(t,acc))
            ax.step(t, acc, where='post', label=LABELS[i], color=COLORS[i],
                    lw=2.4 if not i else 1.35, zorder=10 if not i else 3)
        # Allocate more space to early checkpoints, keeping absolute tick labels.
        origin = int(min(start))
        span = max(end)-origin
        scale = span/30
        ax.set_xscale('function', functions=(
            lambda x, a=origin, k=scale: np.log1p(np.maximum(x-a, 0)/k),
            lambda x, a=origin, k=scale: a+k*np.expm1(x)))
        ticks = np.rint(origin+scale*np.expm1(np.linspace(0, np.log(31), 7))).astype(int)
        ax.set_xticks(ticks, [str(n) for n in ticks])
        ax.set_xlim(origin, max(end)+span*.03)
        ax.set_title(name, loc='left', weight='bold', fontsize=13)
        ax.set_ylabel('Accuracy (%)')
        ax.set_xlabel('Simulated time (s)')
        ax.grid(alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), ncol=4, loc='upper center',
               bbox_to_anchor=(.5,.958), frameon=False)
    fig.text(.5,.012,'Seven-seed mean within each method’s shared time range   |   Latest evaluation at each time   |   Shifted log time axis', ha='center')
    fig.tight_layout(rect=(.01,.033,.99,.907), h_pad=1.6, w_pad=2)
    for ext in ('png','pdf'):
        fig.savefig(dest/'curves'/f'{clock}.{ext}', dpi=165)
    plt.close(fig)
    b.write_csv(dest/'curves'/f'{clock}.csv', records)


def table(clock, title, stats, dest=DEST):
    lines = [f'# {title} · 七种子首次达标时延', '',
             '单位为模拟秒。各格为达标种子的平均时延，括号标明不足 7 次的达标数。'
             '— 表示全部未达标。粗体为全部七个种子均达标的方法中均值最小者。MSL 使用 Warm-20 + decay。','']
    rows = []
    for d, name in b.NAMES.items():
        lines += ['## '+name,'','|目标精度|'+'|'.join(LABELS)+'|','|---:|'+'---:|'*len(METHODS)]
        for target in b.DEFAULTS[d]:
            group = [stats[clock,d,str(target),b.LABELS[m]] for m in METHODS]
            best = min((float(r['mean_s']) for r in group if r['hits']=='7'), default=None)
            cells = []
            for r in group:
                n = int(r['hits'])
                cell = f"{float(r['mean_s']):.2f}" if n else '—'
                if 0 < n < 7:
                    cell += f' ({n}/7)'
                if n == 7 and float(r['mean_s']) == best:
                    cell = '**'+cell+'**'
                cells.append(cell)
            lines.append(f'|{target}%|'+'|'.join(cells)+'|')
            rows.append({'数据集':name,'目标精度':f'{target}%',
                         **{label:r['mean_s'] for label,r in zip(LABELS,group)},
                         **{label+' 达标数':r['hits'] for label,r in zip(LABELS,group)}})
        lines.append('')
    (dest/'tables'/f'{clock}.md').write_text('\n'.join(lines), encoding='utf-8')
    b.write_csv(dest/'tables'/f'{clock}.csv', rows)


def main():
    for folder in ('curves','tables'):
        (DEST/folder).mkdir(parents=True, exist_ok=True)
    runs = defaultdict(list)
    for s in SEEDS:
        for r in b.read_csv(ROOT/str(s)/'checkpoints.csv'):
            runs[r['dataset'],r['method'],s].append(r)
    stats = {(r['clock'],r['dataset'],r['target'],r['method']):r for r in b.read_csv(OUT/'summary.csv')}
    for clock, field in CLOCKS.items():
        plot(clock, field, runs)
        table(clock, '协同训练' if clock=='training' else '端到端', stats)


if __name__ == '__main__':
    main()
