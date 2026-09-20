"""Paired, final-round-only report for the fixed Static-HDC experiment matrix."""

import argparse
import csv
import json
import statistics
from pathlib import Path
from MSL.hdc.selection import MODALITY_PROTOCOL_NAME, MODALITY_OUTPUT_ROOT
from MSL.training.logging import write_csv, write_json


def _read(path):
    return json.loads(path.read_text())


def _csv(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def analyze(root, neural_root):
    root, neural_root = Path(root), Path(neural_root)
    protocol = MODALITY_PROTOCOL_NAME
    rows = []
    for path in sorted(root.glob("*/clients_per_modality_*/B*/*/ours_isodata/group_attention/seed_*/metrics_final.json")):
        result = _read(path)
        if result.get("protocol_version") != protocol:
            raise ValueError(f"wrong protocol: {path}")
        summary = _read(path.parent / "run_summary.json")
        config = _read(path.parent / "config.json")
        other_path = neural_root / path.relative_to(root)
        other = _read(other_path) if other_path.exists() else None
        ours_log = _csv(path.parent / "training_log.csv")
        curves = _csv(path.parent / "convergence.csv")
        same_batches = None
        matched = None
        if other is not None:
            neural_config = _read(other_path.parent / "config.json")
            compare_keys = ("dataset", "unit", "seed", "batch_size", "clients_per_round", "global_rounds",
                "steps_per_round", "server_lr", "weight_decay", "dropout", "eval_every", "scheduler", "discovery_method", "fusion")
            matched = all(config[k] == neural_config[k] for k in compare_keys)
            other_log = _csv(other_path.parent / "training_log.csv")
            keys = ("selected_client_ids_json", "common_labels_json", "per_label_counts_json")
            same_batches = len(ours_log) == len(other_log) and all(all(a[k] == b[k] for k in keys) for a, b in zip(ours_log, other_log))
        rows.append({"dataset": result["dataset"], "unit": result["unit"], "budget": result["clients_per_round"],
            "round": result["round"], "updates": result["optimizer_updates"], "completed": result["training_completed"],
            "static_accuracy": result["accuracy"], "static_macro_f1": result["macro_f1"],
            "neural_accuracy": None if other is None else other["accuracy"],
            "accuracy_drop_pp": None if other is None else 100 * (other["accuracy"] - result["accuracy"]),
            "majority_accuracy": summary["test_majority_accuracy"],
            "uniform_accuracy": summary["uniform_random_expected_accuracy"],
            "initial_accuracy": float(curves[0]["accuracy"]),
            "first_20_train_loss": summary["first_20_mean_train_loss"], "last_20_train_loss": summary["last_20_mean_train_loss"],
            "frozen_buffers": summary["encoder_digest_before"] == summary["encoder_digest_after"],
            "matched_training_config": matched, "matched_schedule_and_label_batches": same_batches,
            "training_seconds": summary["total_training_seconds"],
            "logical_round_seconds_no_network": summary["mean_logical_round_seconds"],
            "total_representation_upload_bytes": summary.get("total_representation_upload_bytes"),
            "server_trainable_parameters": config.get("server_trainable_parameters"),
            "result_path": str(path), "neural_result_path": str(other_path) if other else None})
    if not rows:
        raise ValueError("no completed static-HDC runs")
    write_csv(root / "comparison.csv", rows, list(rows[0]))
    grouped = []
    for dataset, budget in sorted({(r["dataset"], r["budget"]) for r in rows}):
        group = [r for r in rows if (r["dataset"], r["budget"]) == (dataset, budget)]
        grouped.append({"dataset": dataset, "budget": budget, "runs": len(group),
            "accuracy_mean": statistics.mean(r["static_accuracy"] for r in group),
            "accuracy_std": statistics.pstdev(r["static_accuracy"] for r in group),
            "macro_f1_mean": statistics.mean(r["static_macro_f1"] for r in group),
            "neural_accuracy_mean": statistics.mean(r["neural_accuracy"] for r in group) if all(r["neural_accuracy"] is not None for r in group) else None,
            "majority_mean": statistics.mean(r["majority_accuracy"] for r in group)})
    write_json(root / "comparison_summary.json", {"protocol": protocol, "completed_runs": len(rows), "expected_runs": 69,
        "all_static_buffers_unchanged": all(r["frozen_buffers"] for r in rows),
        "all_configs_matched": all(r["matched_training_config"] is True for r in rows),
        "all_schedules_matched": all(r["matched_schedule_and_label_batches"] is True for r in rows), "groups": grouped})
    lines = ["# Static-HDC v3 结果", "",
        f"完成 {len(rows)}/69 个配置；报告最终轮，固定 seed=101。", "",
        "模态静态描述与冻结 HDC 映射，服务端学习投影后接入原融合核心。",
        "客户端知道自身模态；服务器的调度与融合使用 Stage2 预测簇，不使用真实模态分组。", "",
        "| 数据集 | B | 数量 | HDC Acc | HDC macro-F1 | 原神经 Acc |",
        "|---|---:|---:|---:|---:|---:|"]
    for g in grouped:
        neural = "N/A" if g["neural_accuracy_mean"] is None else f"{g['neural_accuracy_mean']:.4f}"
        lines.append(f"| {g['dataset']} | {g['budget']} | {g['runs']} | {g['accuracy_mean']:.4f} | {g['macro_f1_mean']:.4f} | {neural} |")
    lines.extend(["", "## 使用边界", "",
        "这是 MultimodalHD 思想与 TorchHD 静态映射的模态适配 baseline，不是原论文逐操作复现。",
        "表示上传为 125 bytes/客户端/样本；客户端零可学习参数、无反传。描述提取、校准、映射选择及服务端训练仍有成本。",
        "保留原神经 Stage2 指纹和聚类；IEMOCAP 使用原预提取特征，不是端到端无神经网络。",
        "零参数不保证前向更快；system.csv 不含真实网络，不能当作 D2D 同步时延。",
        "单训练种子、单评估面板；平均精度不代表每个 fold 都满足掉点上限。",
        "完整训练配置、逐轮记录、校准、映射选择和 checkpoint 保留于各运行目录。", ""])
    (root / "ANALYSIS.md").write_text("\n".join(lines), encoding="utf-8")
    return grouped


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-root", default=MODALITY_OUTPUT_ROOT)
    p.add_argument("--neural-root", default="results/training/original-results")
    p.add_argument("--modality-hd", action="store_true", help="Compatibility flag; v3 is the only protocol.")
    a = p.parse_args()
    print(json.dumps(analyze(a.output_root, a.neural_root), indent=2))


if __name__ == "__main__":
    main()
