"""Summarize the controlled probe without selecting checkpoints or thresholds."""
import argparse
import csv
import json
from pathlib import Path


def summarize(root):
    root = Path(root)
    rows = []
    fusion_modes = set()
    missing = []
    rng_modes = set()
    for parent in sorted(root.glob('*/*/B*/seed_*')):
        protocols = []
        for condition in ('correct', 'wrong', 'random', 'isodata'):
            p = parent / condition / 'metrics_final.json'
            if not p.exists():
                missing.append(str(p.parent.relative_to(root)))
                continue
            d = json.loads(p.read_text())
            if not d.get('completed', False):
                missing.append(str(p.parent.relative_to(root)))
                continue
            protocol = json.loads((p.parent / 'protocol.json').read_text())
            protocols.append(protocol)
            fusion_modes.add(protocol['fusion'])
            rng_modes.add(protocol.get('evaluation_rng', 'original'))
            rows.append({'dataset': parent.parents[2].name, 'unit': parent.parents[1].name,
                'budget': parent.parent.name, 'seed': parent.name, 'condition': condition,
                'accuracy': d['accuracy'], 'macro_f1': d['macro_f1'], 'round': d['round'],
                'updates': d['updates'], 'training_seconds': d['training_seconds'],
                'full_coverage_rate': d['full_modality_coverage_rate'],
                **{f'acc_{t}_first_seconds': None if v['first'] is None else v['first']['training_seconds']
                   for t, v in d['time_to_accuracy'].items()},
                **{f'acc_{t}_sustained_seconds': None if v['two_consecutive'] is None else v['two_consecutive']['training_seconds']
                   for t, v in d['time_to_accuracy'].items()},
                **{f'acc_{t}_first_round': None if v['first'] is None else v['first']['round']
                   for t, v in d['time_to_accuracy'].items()},
                **{f'acc_{t}_sustained_round': None if v['two_consecutive'] is None else v['two_consecutive']['round']
                   for t, v in d['time_to_accuracy'].items()}})
        if protocols:
            assert len({p['initial_model_sha256'] for p in protocols}) == 1, parent
            assert all(p['panels'] == protocols[0]['panels'] for p in protocols), parent
            assert all(p['base_config'] == protocols[0]['base_config'] for p in protocols), parent
            assert len({p.get('evaluation_rng', 'original') for p in protocols}) == 1, parent
    if not rows:
        raise ValueError('no complete probe results')
    with (root / 'comparison.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    lines = ['# SL 受控探针结果', '',
        f'当前汇总 {len(rows)} 个已完成配置；已创建划分目录内另有 {len(missing)} 个条件未完成。未创建的划分不在此计数中。',
        '同一seed内初始化、训练基础配置和10个测试面板一致。',
        '评估随机状态隔离：' + ', '.join(sorted(rng_modes)) + '。',
        '融合设置：' + ', '.join(sorted(fusion_modes)) + '。matched表示调度和融合一起采用各条件的分组；singleton表示只改变调度。', '',
        '| 数据集/划分 | seed | 条件 | Acc | macro-F1 | 训练秒 | 完整覆盖率 |',
        '|---|---|---|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['dataset']}/{r['unit']} | {r['seed']} | {r['condition']} | {r['accuracy']:.4f} | {r['macro_f1']:.4f} | {r['training_seconds']:.2f} | {r['full_coverage_rate']:.3f} |")
    lines += ['', '达标轮数与时间见 comparison.csv，空值为未达到。连续两个评估点的记录为首个点，须待下一评估点确认，不等于此后永远达标。',
        '本机单GPU顺序执行训练时间不等于分布式同步/D2D时间。小规模机制探针不证明所有数据集上的普遍优势。',
        '共享GPU上的计算时间仅作开发记录，不作为正式加速证据；达标轮数也需要多种子验证。',
        'singleton只验证调度；matched验证调度与融合的整体组合。均需多fold和多seed后才能作范围更广的结论。', '']
    if missing:
        lines += ['未完成条件：', '', *[f'- `{name}`' for name in missing], '']
    (root / 'REPORT.md').write_text('\n'.join(lines))
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output-root', default='results-validation/scheduling-only-v1')
    summarize(p.parse_args().output_root)
