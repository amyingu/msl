"""Aggregate first-hit observations from fixed-trace device sensitivity runs."""
from collections import defaultdict
from statistics import mean, stdev
from .resources import b, SEEDS, SCENES, CACHE, OUT, ROOT
from .seven_tta import CLOCKS


def overview(comparisons, audit):
    lines = ['# 固定训练轨迹的资源敏感性回放', '',
             '模拟秒，沿用七个种子的逐轮精度、客户端顺序和卸载方案。每个目标仅比较七个种子都达标的方法。'
             '数值为 MSL 平均首次达标时间，括号内为相对该场景下最快合格基线节省的时间比例。负数表示较慢，空缺表示无法比较。','',
             '|场景|协同领先目标数|端到端领先目标数|MSL 顺序变化的运行数 / 42|原顺序下 MSL 卸载变化轮数 / 8400|',
             '|---|---:|---:|---:|---:|']
    labels = ['原配置','仅算力 20%','仅带宽 20%','两者均 20%']
    lookup = {}
    for scene,label in zip(SCENES,labels,strict=True):
        row = [label]
        for clock in CLOCKS:
            valid = []
            for r in comparisons:
                if (r['scene'],r['clock']) == (scene,clock):
                    lookup[scene,clock,r['dataset'],r['target']] = r
                    if r['faster'] is not None:
                        valid.append(r['faster'])
            row.append(f'{sum(valid)} / {len(valid)}')
        a = [r for r in audit if r['scene']==scene and r['method']=='cycle']
        row.extend([str(sum(int(r['changed_selections'])>0 for r in a)),
                    str(sum(int(r['changed_pairs']) for r in a))])
        lines.append('|'+'|'.join(row)+'|')
    lines += ['', '顺序和卸载变化通过独立重算决策得出，未将变化后的决策用于精度统计。'
              '目标之间相关，领先次数只作描述。详见[实验说明](../../RESOURCE_REPLAY.md)。','']
    for clock,title in zip(CLOCKS,['协同训练','端到端'],strict=True):
        lines.extend(['## '+title,'','|数据集|目标|'+'|'.join(labels)+'|','|---|---:|---:|---:|---:|---:|'])
        for d,name in b.NAMES.items():
            for t in b.DEFAULTS[d]:
                cells = [name,str(t)+'%']
                for scene in SCENES:
                    r = lookup[scene,clock,d,t]
                    cells.append('—' if r['saved_pct'] is None else f"{r['msl_s']:.2f} ({r['saved_pct']:+.1f}%)")
                lines.append('|'+'|'.join(cells)+'|')
        lines.append('')
    (OUT/'README.md').write_text('\n'.join(lines),encoding='utf-8')


def main():
    audit, hits, comparisons = [], [], []
    index = {}
    for s in SEEDS:
        reference = {(r['dataset'], r['method'],r['round']):r
                     for r in b.read_csv(ROOT/str(s)/'checkpoints.csv')}
        for d in b.NAMES:
            runs = defaultdict(list)
            traces = b.read_csv(CACHE/f'{d}-{s}-audit.csv')
            assert len(traces)==len(SCENES)*8 and 'changed_selections' in traces[0]
            audit.extend(traces)
            for r in b.read_csv(CACHE/f'{d}-{s}.csv'):
                ref = reference[d,r['method'],r['round']]
                assert r['accuracy']==ref['accuracy'] and int(r['seed'])==s and r['dataset']==d
                if r['scene']=='base':
                    assert all(abs(float(r[f])-float(ref[f]))<1e-6 for f in CLOCKS.values())
                runs[r['method'],r['scene']].append(r)
            for m in b.METHODS:
                for scene in SCENES:
                    series = runs[m,scene]
                    assert [int(r['round']) for r in series]==list(range(201))
                    for t in b.DEFAULTS[d]:
                        first = next((r for r in series if float(r['accuracy'])>=t),{})
                        index[scene,d,m,t,s] = first
    for scene in SCENES:
        for clock,field in CLOCKS.items():
            for d in b.NAMES:
                for t in b.DEFAULTS[d]:
                    complete = {}
                    for m in b.METHODS:
                        values = {f'seed_{s}':float(r[field]) if r else None for s in SEEDS
                                  for r in [index[scene,d,m,t,s]]}
                        v = [x for x in values.values() if x is not None]
                        hits.append(dict(scene=scene,clock=clock,dataset=d,target=t,method=m,
                                         hits=len(v),mean_s=mean(v) if v else None,
                                         sd_s=stdev(v) if len(v)>1 else None,**values))
                        if len(v)==7:
                            complete[m] = mean(v)
                    ours = complete.pop('cycle',None)
                    best = min(complete,key=complete.get,default=None)
                    other = complete.get(best)
                    ok = ours is not None and other is not None
                    comparisons.append(dict(scene=scene,clock=clock,dataset=d,target=t,
                                            msl_s=ours,best_baseline=best,baseline_s=other,
                                            saved_pct=100*(1-ours/other) if ok and other else None,
                                            faster=int(ours<other) if ok else None))
    for scene in SCENES:
        a = [r for r in audit if r['scene']==scene and r['method']=='cycle']
        print(scene,'changed runs',sum(int(r['changed_selections'])>0 for r in a),
              'rounds',sum(int(r['changed_selections']) for r in a),
              'offloads',sum(int(r['changed_pairs']) for r in a))
        for clock in CLOCKS:
            rows = [r for r in comparisons if r['scene']==scene and r['clock']==clock and r['faster'] is not None]
            print(clock,sum(r['faster'] for r in rows),len(rows),
                  [round(r['msl_s'],2) for r in rows if r['target']==dict(pamap2=80,dsads=80,cremad=70,
                   uci_har=90,kuhar=45,mhealth=95)[r['dataset']]])
    for name,rows in [('audit',audit),('targets',hits),('comparison',comparisons)]:
        b.write_csv(OUT/(name+'.csv'),rows)
    overview(comparisons,audit)


if __name__=='__main__':
    main()
