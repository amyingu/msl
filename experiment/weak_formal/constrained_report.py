"""Validate retrained curves and price the revised plans for both clocks."""
from collections import defaultdict
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from .constrained import DEST, tasks, folder
from .resources import CACHE, ROOT, SEEDS, OUT, sr, b, plan, trace
from . import seven_tta as tta, seven_overview as overview


def collect():
    changed = set(tasks())
    assert len(changed)==16
    runs = defaultdict(list)
    audit = {(r['dataset'],int(r['seed']),r['method']):r for r in b.read_csv(OUT/'audit.csv')
             if r['scene']=='both'}
    sources, schedules = [], []
    for s in SEEDS:
        source = {(r['dataset'],r['method']):r for r in b.read_csv(ROOT/str(s)/'sources.csv')}
        originals = defaultdict(list)
        for r in b.read_csv(ROOT/str(s)/'checkpoints.csv'):
            originals[r['dataset'],r['method']].append(r)
        for d in b.NAMES:
            path = folder(d,s)
            replay = defaultdict(list)
            for r in b.read_csv(CACHE/f'{d}-{s}.csv'):
                if r['scene']=='both':
                    replay[r['method']].append(r)
            profile = plan.load(plan.paths(d,0)[0]/'calibration'/f'{d}.json')
            sched = b.read_csv(path/'schedule.csv')
            cs = b.read_csv(path/'cs.csv')
            assert len(cs)==len(sched)==200
            assert sum(int(r['changed']) for r in cs)==int(audit[d,s,'csfl_g']['changed_pairs'])
            # The three balanced KU-HAR controls only have joint selection + search
            # costs in their original anchors. Preserve that combined overhead.
            joint = d=='kuhar' and s not in sr.SEEDS
            old_cs = None if joint else trace(d,s,'csfl_g')
            for i,r in enumerate(cs):
                assert int(r['round'])==i+1
                r['search_delta'] = 0. if joint else float(r['search_s'])-float(old_cs[i]['search_s'])
            retrain = (d,s) in changed
            archive = sr.ROOT if s in sr.SEEDS else Path('outputs/dense-clocks')
            actual = path if retrain else archive/d/'0/cycle'/str(s)
            events = b.read_csv(actual/'events.csv')
            assert len(events)==200
            assert sr.digest(archive/d/'0/cycle'/str(s)/'curve.csv')==source[d,'cycle']['sha256']
            stamp = plan.load(actual/'complete.json')
            assert stamp['device']=='cuda' and stamp['sha256']==sr.digest(actual/'curve.csv')
            curve = sr.retrain.validate_formal_csv(actual/'curve.csv',200,1)
            old = originals[d,'cycle']
            assert abs(100*float(curve[0]['accuracy'])-float(old[0]['accuracy']))<1e-6
            train = [0.]
            for i,(r,e) in enumerate(zip(sched,events,strict=True),1):
                assert r['selected']==e['selected'] and int(r['round'])==int(e['round'])==i
                assert int(e['steps'])==(5 if i<=20 else 1)
                server = profile['server']['mu_splitfed' if i<=20 else 'isodata']['seconds']
                dt = sum(float(r[k]) for k in ('select_s','search_s','coordinate_s','device_network_s','sync_s'))
                dt += float(e['select_s'])+server
                train.append(train[-1]+dt)
                schedules.append(dict(dataset=d,seed=s,**r,server_s=server,policy_s=e['select_s'],
                                      round_s=dt,csfl_work_delta_s=cs[i-1]['delta'],
                                      csfl_search_delta_s=cs[i-1]['search_delta']))
            for m in b.METHODS:
                fresh = retrain and m=='cycle'
                times = replay[m]
                assert len(times)==201
                start = float(times[0]['end_to_end_s'])
                assert abs(start-float(audit[d,s,m]['init_s']))<1e-6
                delta = 0.
                prev = -1.
                for i,(p,r) in enumerate(zip(originals[d,m],times,strict=True)):
                    assert int(p['round'])==int(r['round'])==i and p['accuracy']==r['accuracy']
                    if m=='csfl_g' and i:
                        delta += float(cs[i-1]['delta'])+cs[i-1]['search_delta']
                    elapsed = train[i] if m=='cycle' else float(r['training_s'])+delta
                    assert elapsed>prev
                    prev = elapsed
                    acc = 100*float(curve[i]['accuracy']) if fresh else float(p['accuracy'])
                    if m=='cycle' and not fresh:
                        assert abs(acc-100*float(curve[i]['accuracy']))<1e-6
                    metrics = curve[i] if fresh else p
                    runs[d,m,s].append(dict(dataset=d,method=m,seed=s,round=i,training_s=elapsed,
                                            end_to_end_s=start+elapsed,accuracy=acc,macro_f1=metrics['macro_f1'],
                                            weighted_f1=metrics['weighted_f1']))
                sources.append(dict(dataset=d,method=m,seed=s,retrained=int(fresh),
                                    curve_sha256=stamp['sha256'] if fresh else source[d,m]['sha256'],
                                    startup_s=start,training_s=prev,final_accuracy=acc,
                                    original_final=float(originals[d,m][-1]['accuracy'])))
    assert len(runs)==336 and sum(map(len,runs.values()))==67536
    b.write_csv(DEST/'sources.csv',sources)
    b.write_csv(DEST/'schedules.csv',schedules)
    b.write_csv(DEST/'checkpoints.csv',[r for series in runs.values() for r in series])
    return runs


def paired(comparisons):
    """Keep the eligible baseline set and target intersection explicit."""
    base = {(r['clock'],r['dataset'],int(r['target'])):r
            for r in b.read_csv(ROOT/'seven_tta/comparison.csv')}
    frozen = {(r['clock'],r['dataset'],int(r['target'])):r
              for r in b.read_csv(OUT/'comparison.csv') if r['scene']=='both'}
    rows = []
    for r in comparisons:
        key = r['clock'],r['dataset'],r['target']
        a,f = base[key],frozen[key]
        ok = r['faster'] is not None and a['faster']!=''
        rows.append(dict(clock=key[0],dataset=key[1],target=key[2],
                         original_hits=a['msl_hits'],new_hits=r['msl_hits'],shared=int(ok),
                         original_msl_s=a['msl_7of7_s'],fixed_msl_s=f['msl_s'],new_msl_s=r['msl_7of7_s'],
                         original_saved_pct=a['saved_pct'],fixed_saved_pct=f['saved_pct'],
                         new_saved_pct=r['saved_pct'],original_win=a['faster'],fixed_win=f['faster'],
                         new_win=r['faster']))
    b.write_csv(DEST/'paired.csv',rows)
    lines = ['# 综合受限场景与原配置对照','',
             '[实验与复现说明](../../CONSTRAINED.md) · [平均与逐种子曲线](accuracy_curves.pdf) · [汇总与逐种子达标时间](target_latency.pdf) · [共同目标对照](paired.csv)','',
             '每种环境分别选择该环境下最快的七种子全部达标基线。下表按共同可比较目标计算胜出次数，分母为该数据集共同目标数。'
             '原配置与重新调度后的基线排序可以不同。固定回放保留原顺序、原卸载及原精度，重新调度包含必要的 GPU 重训。','']
    for clock,title in [('training','协同训练'),('end-to-end','端到端')]:
        lines += ['## '+title,'','|数据集|原配置|固定回放|重新调度|','|---|---:|---:|---:|']
        for d,name in [*b.NAMES.items(),(None,'合计')]:
            shared = [r for r in rows if r['clock']==clock and r['shared'] and (d is None or r['dataset']==d)]
            counts = [sum(int(r[k+'_win']) for r in shared) for k in ('original','fixed','new')]
            lines.append('|'+name+'|'+'|'.join(f'{n}/{len(shared)}' for n in counts)+'|')
        lines += ['','|数据集|精度|原配置 MSL 秒|固定回放 MSL 秒|重新调度 MSL 秒|重新调度节省率|新达标数|',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for r in rows:
            if r['clock']!=clock:
                continue
            cells = [b.NAMES[r['dataset']],str(r['target'])+'%']
            for k in ('original_msl_s','fixed_msl_s','new_msl_s','new_saved_pct'):
                v = r[k]
                cells.append('—' if v in (None,'') else f'{float(v):.2f}'+('%' if k.endswith('pct') else ''))
            lines.append('|'+'|'.join(cells)+f"|{r['new_hits']}/7|")
        lines.append('')
    lines += ['未全部达标时省略均值，完整分种子时延见 PDF。各精度目标共享训练轨迹，胜出计数只作描述。','']
    (DEST/'README.md').write_text('\n'.join(lines),encoding='utf-8')


def report(runs):
    times = defaultdict(dict)
    for (d,m,s),series in runs.items():
        for target in b.DEFAULTS[d]:
            hit = next((r for r in series if r['accuracy']>=target),{})
            for clock,field in tta.CLOCKS.items():
                times[clock,d,target,m][s] = hit.get(field)
    with TemporaryDirectory(dir=DEST) as tmp:
        out = Path(tmp)
        stats,comparisons = tta.summarize(times,out)
        paired(comparisons)
        for file in ('summary.csv','comparison.csv'):
            (out/file).replace(DEST/file)
        lookup = {(r['clock'],r['dataset'],str(r['target']),r['method']):r for r in stats}
        for sub in ('tables','curves'):
            (out/'overview'/sub).mkdir(parents=True)
        for clock,field in tta.CLOCKS.items():
            overview.plot(clock,field,runs,out/'overview','   |   20% compute and bandwidth')
            overview.table(clock,clock,lookup,out/'overview')
            valid = [r for r in comparisons if r['clock']==clock and r['faster'] is not None]
            print(clock,sum(r['faster'] for r in valid),len(valid))
        for s in SEEDS:
            for clock,field in tta.CLOCKS.items():
                series = {(d,m):[(float(r[field]),float(r['accuracy'])) for r in runs[d,m,s]]
                          for d in b.NAMES for m in b.METHODS}
                limits = {d:min(series[d,m][-1][0] for m in b.METHODS) for d in b.NAMES}
                dest = out/str(s)/clock
                dest.mkdir(parents=True)
                sr.full_plot(dest,series,clock+' | 20% resources',s)
                b.plot(dest,series,limits,clock,seed=s,formats=('pdf',),suffix='   |   20% resources')
        subprocess.run(['/usr/bin/python3','-c',
                        'import sys; from experiment.weak_formal.merge_reports import tables,curves,Path; '
                        'out=Path(sys.argv[1]); curves(out,out); tables(out,"算力与带宽均为 20%   /   ")',out],check=True)
        for file in ('accuracy_curves.pdf','target_latency.pdf'):
            (out/file).replace(DEST/file)


if __name__=='__main__':
    report(collect())
