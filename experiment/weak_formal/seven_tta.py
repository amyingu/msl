"""Recompute seven-seed first-passage times over the full 200 rounds."""
from collections import defaultdict
from statistics import mean, median, stdev
from experiment.weak_formal import budget as b

SEEDS = (1,42,7,3407,101,202,303)
ROOT = b.OUT/'seed_study'
OUT = ROOT/'seven_tta'
CLOCKS = {'training':'training_s','end-to-end':'end_to_end_s'}


def collect():
    times = defaultdict(dict)
    for seed in SEEDS:
        folder = ROOT/str(seed)
        checks = {(r['dataset'],r['method'],r['clock'],int(r['target'])):r
                  for r in b.read_csv(folder/'targets.csv')}
        curves = defaultdict(list)
        for r in b.read_csv(folder/'checkpoints.csv'):
            assert int(r['seed'])==seed
            curves[r['dataset'],r['method']].append(r)
        assert len(curves)==48 and len(checks)==576
        for (d,m),p in curves.items():
            assert [int(r['round']) for r in p]==list(range(201))
            for target in b.DEFAULTS[d]:
                first = next((r for r in p if float(r['accuracy'])>=target),None)
                for clock,field in CLOCKS.items():
                    old = checks.pop((d,b.LABELS[m],clock,target))
                    t = float(first[field]) if first else None
                    assert old['hit_round']==(first['round'] if first else '')
                    assert t==(float(old['first_s']) if old['first_s'] else None)
                    times[clock,d,target,m][seed] = t
        assert not checks
    return times


def seed_reports(times):
    folder = OUT/'by_seed'
    folder.mkdir(exist_ok=True)
    details, summary = [], []
    labels = {'win':'领先','tie':'并列','loss':'落后','only_msl':'仅 MSL 达标',
              'miss':'仅基线达标','none':'均未达标'}
    index = ['# 按随机种子比较首次达标时间', '',
             '每个种子独立比较完整 200 轮，时间单位为模拟秒。点击种子查看全部目标。'
             '仅 MSL 和至少一种基线都达标时计入可比数。严格领先不含并列。'
             '同一种子内选所有达标基线中用时最短者，不要求该方法在其他种子上也达标。'
             '因此这里的胜率和七种子均值排名衡量不同问题。','',
             '[逐目标 CSV](details.csv) · [按种子与数据集汇总 CSV](summary.csv)','']
    for clock,title in [('training','协同训练'),('end-to-end','端到端')]:
        index.extend(['## '+title,'','各列为严格领先数 / 可比数。末列为 MSL 达标数 / 全部目标。','',
                      '|种子|'+'|'.join(b.NAMES.values())+'|合计|MSL 达标|',
                      '|---|'+'---:|'*(len(b.NAMES)+2)])
        for seed in SEEDS:
            lines = [f'# 种子 {seed} · {title}', '',
                     '[所有种子](README.md) · [八方法完整时间表](../../'+str(seed)+'/README.md)','',
                     '单位为模拟秒。节时比例为（基线时间 − MSL 时间）/ 基线时间。负值表示 MSL 较慢。'
                     '使用未舍入值判定名次，未达标的时间留空。','']
            group = []
            for d,name in b.NAMES.items():
                lines.extend(['## '+name,'','|目标|MSL|最快基线|基线用时|节时比例|结果|',
                              '|---:|---:|---|---:|---:|---|'])
                for target in b.DEFAULTS[d]:
                    values = {m:times[clock,d,target,m][seed] for m in b.METHODS}
                    ours = values.pop('cycle')
                    valid = [t for t in values.values() if t is not None]
                    best = min(valid,default=None)
                    names = ' / '.join(b.LABELS[m] for m,t in values.items() if t is not None and t==best)
                    if ours is None:
                        status = 'none' if best is None else 'miss'
                    elif best is None:
                        status = 'only_msl'
                    else:
                        status = 'win' if ours<best else 'tie' if ours==best else 'loss'
                    saved = 100*(best-ours)/best if best and ours is not None else None
                    group.append(dict(seed=seed,clock=clock,dataset=d,target=target,msl_s=ours,
                                      baseline_hits=len(valid),best_baseline=names,baseline_s=best,
                                      saved_pct=saved,status=status,**values))
                    a,c,pct = (f'{v:.2f}' if v is not None else '' for v in (ours,best,saved))
                    lines.append(f'|{target}%|{a}|{names}|{c}|{pct+"%" if pct else ""}|{labels[status]}|')
                lines.append('')
            details.extend(group)
            file = f'{seed}-{clock}.md'
            (folder/file).write_text('\n'.join(lines),encoding='utf-8')
            cells = [f'[{seed}]({file})']
            for d in (*b.NAMES,'all'):
                rows = [r for r in group if d=='all' or r['dataset']==d]
                counts = {k:sum(r['status']==k for r in rows) for k in labels}
                comparable = counts['win']+counts['loss']+counts['tie']
                hits = comparable+counts['only_msl']
                summary.append(dict(seed=seed,clock=clock,dataset=d,targets=len(rows),msl_hits=hits,
                                    comparable=comparable,**counts))
                cells.append(f"{counts['win']}/{comparable}")
            index.append('|'+'|'.join(cells)+f'|{hits}/{len(group)}|')
        index.append('')
    b.write_csv(folder/'details.csv',details)
    b.write_csv(folder/'summary.csv',summary)
    (folder/'README.md').write_text('\n'.join(index),encoding='utf-8')


def combined_table(comparisons):
    rows = b.read_csv(OUT/'by_seed'/'summary.csv')
    table = []
    for seed in (*SEEDS,'逐种子累计','七种子均值排名'):
        row = {'种子或口径':seed}
        for clock,title in zip(CLOCKS,('协同','端到端')):
            wins = total = 0
            for d,name in b.NAMES.items():
                if seed=='七种子均值排名':
                    values = [r['faster'] for r in comparisons if r['clock']==clock
                              and r['dataset']==d and r['faster'] is not None]
                    w,n = sum(values),len(values)
                else:
                    part = [r for r in rows if r['clock']==clock and r['dataset']==d
                            and (seed=='逐种子累计' or r['seed']==str(seed))]
                    w = sum(int(r['win']) for r in part)
                    n = sum(int(r['comparable']) for r in part)
                wins += w
                total += n
                row[name] = row.get(name,'') + (' · ' if clock=='end-to-end' else '') + f'{w}/{n}'
            row[title+'合计'] = f'{wins}/{total} ({100*wins/total:.2f}%)'
        table.append(row)
    b.write_csv(OUT/'combined.csv',table)
    lines = ['# 七种子达标速度汇总','','每格按协同训练 · 端到端排列，数字为严格领先数 / 可比数。各项统计覆盖完整 200 轮。','',
             '|'+'|'.join(table[0])+'|','|---|'+'---:|'*(len(table[0])-1)]
    lines.extend('|'+'|'.join(map(str,r.values()))+'|' for r in table)
    lines.extend(['','逐种子累计按每个种子和目标分别比较，要求 MSL 和至少一个基线达标。七种子均值排名按目标比较，仅纳入七次全部达标的方法。两行分母不同。',''])
    (OUT/'combined.md').write_text(chr(10).join(lines),encoding='utf-8')


def latency_tables(stats):
    """Place individual first-hit seconds before the pooled statistics."""
    rows = []
    for r in stats:
        rows.append({'数据集':b.NAMES[r['dataset']], '目标精度':f"{r['target']}%",
                     '方法':r['method'], '计时':'协同训练' if r['clock']=='training' else '端到端',
                     **{f'种子 {s} (s)':r[f'seed_{s}'] for s in SEEDS},
                     '均值 (s)':r['mean_s'], '标准差 (s)':r['sd_s'], '中位数 (s)':r['median_s'],
                     '达标种子数':r['hits']})
    rows.sort(key=lambda x:(list(b.NAMES.values()).index(x['数据集']),int(x['目标精度'][:-1]),
                            list(b.METHODS).index(next(m for m in b.METHODS if b.LABELS[m]==x['方法']))))
    for stem,title,selected in [('latency','八种方法',rows),
                                ('latency_msl','MSL',[r for r in rows if r['方法']==b.LABELS['cycle']])]:
        b.write_csv(OUT/(stem+'.csv'),selected)
        lines = [f'# {title}各精度首次达标时延','',
                 '单位为模拟秒。每个种子取第 0 至 200 轮第一次达到或超过目标的实测时刻。'
                 '未达标记为 —，CSV 留空。统计量只包含达标的种子，少于两次命中不计算样本标准差。达标数满额为 7。','']
        header = list(selected[0])
        lines += ['|'+'|'.join(header)+'|','|---|---:|---|---|'+'---:|'*(len(header)-4)]
        for row in selected:
            cells = ['—' if v is None else f'{v:.2f}' if isinstance(v,float) else str(v)
                     for v in row.values()]
            lines.append('|'+'|'.join(cells)+'|')
        (OUT/(stem+'.md')).write_text(chr(10).join(lines)+chr(10),encoding='utf-8')


def dataset_tables(stats, out=OUT):
    folder = out/'by_dataset'
    folder.mkdir(exist_ok=True)
    lookup = {(r['dataset'], r['clock'], r['target'], r['method']): r for r in stats}
    methods = ['cycle'] + [m for m in b.METHODS if m != 'cycle']
    labels = ['MSL'] + [b.LABELS[m] for m in methods[1:]]
    fields = [(str(s), f'seed_{s}') for s in SEEDS] + [
        ('均值', 'mean_s'), ('样本标准差', 'sd_s'), ('中位数', 'median_s'), ('达标数', 'hits')]
    index = ['# 各目标精度首次达标时延', '', '|数据集|协同训练|端到端|', '|---|---|---|']
    for d, name in b.NAMES.items():
        links = [name]
        for clock, title in [('training', '协同训练'), ('end-to-end', '端到端')]:
            stem = f'{d}-{clock}'
            links.append(f'[查看表格]({stem}.md) · [CSV]({stem}.csv)')
            lines = [f'# {name} · {title}首次达标时延', '',
                     f'[返回数据集列表](README.md) · [下载 CSV]({stem}.csv)', '',
                     '单位为模拟秒。MSL 采用 Warm-20 + decay。取第 0 至 200 轮首次达到目标精度的时间。'
                     '未达标或无法计算记为 —。统计量仅计入达标种子，达标数上限为 7。'
                     '每个种子用粗体标出最短时延。均值只在全部种子达标的方法中标出最短值。', '']
            rows = []
            for target in b.DEFAULTS[d]:
                group = [lookup[d, clock, target, b.LABELS[m]] for m in methods]
                lines.extend([f'## 目标精度 {target}%', '', '|种子 / 统计量|'+'|'.join(labels)+'|',
                              '|---|'+'---:|'*len(labels)])
                for label, key in fields:
                    values = [r[key] for r in group]
                    rows.append({'目标精度': f'{target}%', '种子 / 统计量': label, **dict(zip(labels, values))})
                    eligible = [key.startswith('seed_') or (key == 'mean_s' and r['hits'] == len(SEEDS))
                                for r in group]
                    best = min((v for v, ok in zip(values, eligible) if ok and v is not None), default=None)
                    cells = []
                    for v, ok in zip(values, eligible):
                        cell = '—' if v is None else str(v) if key == 'hits' else f'{v:.2f}'
                        cells.append(f'**{cell}**' if ok and v is not None and v == best else cell)
                    lines.append('|'+label+'|'+'|'.join(cells)+'|')
                lines.append('')
            b.write_csv(folder/(stem+'.csv'), rows)
            (folder/(stem+'.md')).write_text('\n'.join(lines), encoding='utf-8')
        index.append('|'+'|'.join(links)+'|')
    (folder/'README.md').write_text('\n'.join(index)+'\n', encoding='utf-8')


def main():
    times = collect()
    seed_reports(times)
    stats, comparisons = summarize(times)
    combined_table(comparisons)
    latency_tables(stats)


def summarize(times, out=OUT):
    stats, comparisons = [], []
    for clock in CLOCKS:
        lines = ['# '+clock+' · 七种子首次达标时间','',
                 '单位为模拟秒。单元格依次为均值 ± 样本标准差、命中次数。仅统计命中种子。单次命中不计算标准差。加粗为 7/7 方法中均值最低者。','']
        for d,name in b.NAMES.items():
            lines.extend(['## '+name,'','|方法|'+'|'.join(f'{t}%' for t in b.DEFAULTS[d])+'|',
                          '|---|'+'---:|'*len(b.DEFAULTS[d])])
            cells = defaultdict(list)
            for target in b.DEFAULTS[d]:
                means = {}
                for m in b.METHODS:
                    series = times[clock,d,target,m]
                    assert set(series)==set(SEEDS)
                    v = [x for x in series.values() if x is not None]
                    avg = mean(v) if v else None
                    sd = stdev(v) if len(v)>1 else None
                    stats.append(dict(clock=clock,dataset=d,target=target,method=b.LABELS[m],
                                      hits=len(v),n=7,mean_s=avg,sd_s=sd,median_s=median(v) if v else None,
                                      **{f'seed_{s}':series[s] for s in SEEDS}))
                    if len(v)==7:
                        means[m]=avg
                    cell = f'{avg:.2f}' if v else '—'
                    if sd is not None:
                        cell += f' ± {sd:.2f}'
                    cells[m].append(f'{cell} ({len(v)}/7)')
                for m,v in means.items():
                    if v==min(means.values()):
                        cells[m][-1]='**'+cells[m][-1]+'**'
                ours = means.pop('cycle',None)
                best = min(means,key=means.get) if means else None
                other = means.get(best)
                ok = ours is not None and other is not None
                comparisons.append(dict(clock=clock,dataset=d,target=target,msl_hits=sum(
                    v is not None for v in times[clock,d,target,'cycle'].values()),
                    msl_7of7_s=ours,eligible_baselines=len(means),best_baseline=b.LABELS.get(best),
                    baseline_7of7_s=other,saved_pct=100*(other-ours)/other if ok and other else None,
                    faster=int(ours<other) if ok else None))
            lines.extend('|'+b.LABELS[m]+'|'+'|'.join(cells[m])+'|' for m in b.METHODS)
            lines.append('')
        out.mkdir(exist_ok=True)
        (out/(clock+'.md')).write_text('\n'.join(lines),encoding='utf-8')
    b.write_csv(out/'summary.csv',stats)
    b.write_csv(out/'comparison.csv',comparisons)
    dataset_tables(stats,out)
    return stats,comparisons


if __name__=='__main__':
    main()
