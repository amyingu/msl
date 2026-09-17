"""Read-only partition/scheduler diagnosis; truth is used only for scoring."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from MSL.training.scheduling import FixedBudgetGroupRoundRobinScheduler


def inspect_partition(groups, truth, budget, rounds=200, seed=101):
    if set(groups) != set(truth):
        raise ValueError('assignment/truth client IDs differ')
    scheduler = FixedBudgetGroupRoundRobinScheduler(groups, budget, seed)
    composition = defaultdict(Counter)
    for client, group in scheduler.groups.items():
        composition[group][truth[client]] += 1
    selected_counts = Counter({client: 0 for client in truth})
    full = 0
    modality_count = len(set(truth.values()))
    for _ in range(rounds):
        selected = scheduler.sample_round()
        selected_counts.update(selected)
        full += len({truth[client] for client in selected}) == modality_count
    modality_counts = Counter()
    for client, count in selected_counts.items():
        modality_counts[truth[client]] += count
    return {
        'predicted_q': len(composition), 'true_q': modality_count,
        'pure_clusters': all(len(counts) == 1 for counts in composition.values()),
        'cluster_composition': dict(composition),
        'rounds': rounds, 'seed': seed, 'budget': budget,
        'full_coverage_rate': full / rounds,
        'modality_selection_counts': dict(modality_counts),
        'client_selection_counts': dict(selected_counts),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results-root', type=Path, default=Path('results'))
    parser.add_argument('--output-root', type=Path, default=Path('results-validation/cluster-schedule-v1'))
    args = parser.parse_args()
    if args.output_root.exists() and any(args.output_root.iterdir()):
        raise FileExistsError(f'refusing to overwrite: {args.output_root}')
    rows = []
    for dataset, budget in [('uci_har', 2), ('mhealth', 4), ('pamap2', 3), ('iemocap', 3)]:
        source = args.results_root / 'discovery' / dataset / 'clients_per_modality_10'
        for path in sorted(source.glob('*/methods/isodata/assignments.csv')):
            unit = path.parents[2].name
            truth_path = args.results_root / 'partition' / dataset / 'clients_per_modality_10' / unit / 'true-modality.csv'
            with path.open() as f:
                groups = {r['client_id']: int(r['pred_cluster']) for r in csv.DictReader(f)}
            with truth_path.open() as f:
                truth = {r['client_id']: r['true_modality_name'] for r in csv.DictReader(f)}
            result = inspect_partition(groups, truth, budget)
            rows.append(dict(dataset=dataset, unit=unit, source=str(path), **result))
    if not rows:
        raise ValueError('no assignments found')
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / 'audit.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n')
    lines = ['# 已有ISODATA分组与调度审计', '',
             '只读取已有分组，使用现有调度器模拟200轮，seed101，B为数据集模态数；不训练、不修改分组。',
             '真实模态仅用于离线评分，不传入预测簇调度器。选中次数不代表已完成的梯度更新次数。', '',
             '| 数据集/划分 | 预测/真实簇数 | 所有簇内部纯净 | 完整模态覆盖率 | 各模态选中次数 |',
             '|---|---:|---|---:|---|']
    for r in rows:
        counts = ', '.join(f'{k}: {v}' for k, v in sorted(r['modality_selection_counts'].items()))
        lines.append(f"| {r['dataset']}/{r['unit']} | {r['predicted_q']}/{r['true_q']} | {r['pure_clusters']} | {r['full_coverage_rate']:.3f} | {counts} |")
    lines += ['', '纯净不等于正确分区：同一模态拆成多簇时，按簇均分机会会偏向被拆得更多的模态。',
              '覆盖率高不保证最终精度高；精度与收敛必须通过独立训练对照验证。', '']
    (args.output_root / 'REPORT.md').write_text('\n'.join(lines))
    print(f'audited {len(rows)} partitions: {args.output_root}')


if __name__ == '__main__':
    main()
