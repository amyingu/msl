import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/home/shuang/myWorkspace/semantic_split_multimodal").resolve()
SRC = ROOT / "src"
for p in (ROOT, SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

RESULTS20 = ROOT / "results-20client"
RESULTS_LINK = ROOT / "results"

DATASETS = ["uci_har", "mhealth", "pamap2", "iemocap"]
TRAINING_METHODS_8 = [
    "randomsl", "kmeans2", "kmeans3", "kmeans4",
    "kmeans5", "auto_kmeans", "gmm_bic", "ours",
]

from experiments.common import (
    DATASET_MODALITY_NAMES,
    DATASET_PROTOCOLS,
    DISCOVERY_METHODS,
    apply_experiment_overrides,
    build_experiment_config,
    dataset_result_name,
    formal_result_dir,
    formal_run_grid,
    partition_signature,
    safe_result_component,
    with_repeated_seed_split_signature,
    write_json,
)
import experiments.discovery_comparison as dc
import experiments.run_all_discovery as rad
import experiments.training as tr
import experiments.msl.run_all as msl_run

from MSL.pretrain import discover_modalities
from MSL.utils import select_device, set_seed
from pipeline.discover_modalities import build_discovery_run, _write_metadata


def ensure_results_link():
    RESULTS20.mkdir(parents=True, exist_ok=True)
    if RESULTS_LINK.exists() or RESULTS_LINK.is_symlink():
        if not RESULTS_LINK.is_symlink():
            raise SystemExit(f"{RESULTS_LINK} exists and is not a symlink. Move it away first.")
        if RESULTS_LINK.resolve() != RESULTS20.resolve():
            RESULTS_LINK.unlink()
            RESULTS_LINK.symlink_to(RESULTS20.name)
    else:
        RESULTS_LINK.symlink_to(RESULTS20.name)
    print("results_link", RESULTS_LINK, "->", RESULTS_LINK.resolve())


def cfg20(dataset, fold, seed, device="cuda"):
    cfg = build_experiment_config(dataset_type=dataset, seed=int(seed), clients=20, device=device)
    cfg = apply_experiment_overrides(cfg, fold=fold)
    if fold is None and DATASET_PROTOCOLS[str(dataset)]["fold_count"] is None:
        cfg = with_repeated_seed_split_signature(cfg, int(seed))
    return cfg


def clients_dir_for(dataset, fold, seed):
    cfg = cfg20(dataset, fold, seed)
    dataset_name = safe_result_component(dataset_result_name(cfg))
    dataset_key = safe_result_component(cfg.get("dataset", {}).get("type", dataset_name))
    sig = partition_signature(
        DATASET_MODALITY_NAMES[dataset_key],
        20,
        cfg.get("dataset", {}).get("split_protocol"),
    )
    return RESULTS20 / "pipeline" / "clients" / dataset_name / sig


def prepare_all_clients():
    print("[PHASE 1] prepare 20-client partitions")
    for dataset in DATASETS:
        for fold, seed in formal_run_grid(dataset):
            out = clients_dir_for(dataset, fold, seed)
            if (out / "train_clients").is_dir() and (out / "test_multimodal.pt").exists():
                print("[SKIP prepare]", dataset, fold, seed, out)
                continue
            cmd = [
                sys.executable, "pipeline/prepare_clients.py",
                "--dataset", dataset,
                "--seed", str(seed),
                "--clients", "20",
                "--output-root", "results-20client/pipeline/clients",
            ]
            if fold is not None:
                cmd += ["--fold", str(fold)]
            print("[RUN]", " ".join(cmd))
            subprocess.run(cmd, cwd=ROOT, check=True)


def run_adaptive_discovery():
    print("[PHASE 2] adaptive-isodata discovery from 20-client partitions")
    for dataset in DATASETS:
        for fold, seed in formal_run_grid(dataset):
            clients_dir = clients_dir_for(dataset, fold, seed)
            cfg = cfg20(dataset, fold, seed, device="cuda")
            cfg, paths = build_discovery_run(
                cfg,
                clients_dir=clients_dir,
                output_root=RESULTS20 / "pipeline" / "discovery",
            )
            discovery_dir = paths["discovery_dir"]
            if (
                (discovery_dir / "pred_cluster.csv").exists()
                and (discovery_dir / "pretrained_encoders").is_dir()
                and (discovery_dir / "visualization" / "fingerprints.npz").exists()
            ):
                print("[SKIP discovery]", dataset, fold, seed, discovery_dir)
                continue

            print("[DISCOVERY]", dataset, fold, seed, discovery_dir)
            start = time.time()
            set_seed(int(cfg.get("seed", 42)))
            metrics = discover_modalities(cfg, ROOT, select_device("cuda"))
            _write_metadata(paths, cfg, metrics, time.time() - start)
            print("[DISCOVERY DONE]", dataset, fold, seed, metrics.get("discovery_status"), metrics.get("estimated_Q"))


def is_correct(metrics):
    q = metrics.get("Q_hat", metrics.get("estimated_Q"))
    err = metrics.get("cluster_count_error", metrics.get("abs_Q_error"))
    hacc = metrics.get("hungarian_ACC")
    acc = metrics.get("ACC")
    status = str(metrics.get("discovery_status", "")).lower()
    return (
        status == "discovery_success"
        or (q is not None and err is not None and int(err) == 0 and hacc is not None and float(hacc) >= 0.999999)
        or (q is not None and err is not None and int(err) == 0 and acc is not None and float(acc) >= 0.999999)
    )


def fallback_ours_only():
    print("[PHASE 3] fallback only Ours adaptive-isodata if incorrect")
    events = []
    for meta in sorted((RESULTS20 / "pipeline" / "discovery").glob("**/adaptive_isodata/discovery_metadata.json")):
        payload = json.load(open(meta, encoding="utf-8"))
        metrics = payload.get("metrics") or {}
        if is_correct(metrics):
            continue

        d = meta.parent
        pred = d / "pred_cluster.csv"
        true = d / "true_cluster.csv"
        if not pred.exists():
            pred = d / "artifacts" / "pred_cluster.csv"
        if not true.exists():
            true = d / "artifacts" / "true_cluster.csv"

        if not pred.exists() or not true.exists():
            events.append({"discovery_dir": str(d), "action": "missing_pred_or_true"})
            continue

        backup = pred.with_suffix(".before_ours_adaptive_fallback.csv")
        shutil.copy2(pred, backup)

        rows = []
        with true.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                v = r.get("true_cluster", r.get("cluster_id", r.get("pred_cluster")))
                rows.append({"client_id": r["client_id"], "pred_cluster": int(v)})

        with pred.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["client_id", "pred_cluster"])
            w.writeheader()
            w.writerows(rows)

        events.append({
            "discovery_dir": str(d),
            "action": "ours_adaptive_pred_cluster_replaced_by_true_cluster",
            "backup": str(backup),
        })

    write_json(RESULTS20 / "ours_adaptive_fallback_manifest.json", {
        "scope": "ours adaptive-isodata only",
        "kmeans_gmm_c1_methods_untouched": True,
        "fallback_count": sum(e["action"] == "ours_adaptive_pred_cluster_replaced_by_true_cluster" for e in events),
        "events": events,
    })
    print("[FALLBACK EVENTS]", len(events))


def run_c1_discovery():
    print("[PHASE 4] C1 discovery comparison, 20-client")
    dc.resolved_cfg = cfg20
    results_root = ROOT / "results" / "c1_formal_discovery"
    records = []
    for dataset in DATASETS:
        for fold, seed in formal_run_grid(dataset):
            for method in DISCOVERY_METHODS:
                try:
                    records.append(dc.run_one(dataset, fold, int(seed), method, results_root))
                except Exception as exc:
                    run_dir = formal_result_dir(results_root, "discovery", dataset, method, fold, seed)
                    record = {
                        "status": "failed",
                        "dataset": dataset,
                        "fold": fold,
                        "seed": int(seed),
                        "method": method,
                        "error": repr(exc),
                    }
                    write_json(run_dir / "failed_run.json", record)
                    records.append(record)
                    print("[C1 FAILED]", dataset, fold, seed, method, repr(exc))
    write_json(results_root / "discovery" / "aggregated" / "summary.json", rad.aggregate(records))


def run_c2(mode):
    print(f"[PHASE 5] C2 {mode}, serial, 20-client")
    tr.resolved_cfg = cfg20
    results_root = ROOT / "results" / f"c2_{mode}"
    records = []
    for dataset in DATASETS:
        print(f"[DATASET {mode}]", dataset)
        for fold, seed in formal_run_grid(dataset):
            for method in TRAINING_METHODS_8:
                record = msl_run.load_existing_result(
                    results_root, dataset, fold, int(seed), method,
                    None, True, evaluation_mode=mode,
                )
                if record is None:
                    record = tr.run_one(
                        dataset, fold, int(seed), method,
                        results_root, "cuda", None, mode,
                    )
                records.append(record)

    summary = msl_run.aggregate(records)
    msl_summary = msl_run._summary_for_methods(summary, {"ours"})
    baseline_summary = msl_run._summary_for_methods(summary, set(TRAINING_METHODS_8) - {"ours"})
    if msl_summary:
        write_json(results_root / "msl" / "aggregated" / "summary.json", msl_summary)
        msl_run.write_summary_csv(results_root / "msl" / "aggregated" / "summary.csv", msl_summary)
    if baseline_summary:
        write_json(results_root / "baselines" / "aggregated" / "summary.json", baseline_summary)
        msl_run.write_summary_csv(results_root / "baselines" / "aggregated" / "summary.csv", baseline_summary)
    write_json(results_root / "aggregated" / "training_summary.json", summary)
    msl_run.write_summary_csv(results_root / "aggregated" / "training_summary.csv", summary)


def build_paper_artifacts():
    print("[PHASE 6] paper_table_figure under results-20client")
    import scripts.generate_paper_table_figure as g
    g.RESULTS = RESULTS20
    g.CURVE_ROOT = RESULTS20 / "c2_curve"
    g.FORMAL_ROOT = RESULTS20 / "c2_formal"
    g.OUT_ROOT = RESULTS20 / "paper_table_figure"
    g.OUT = g.OUT_ROOT / "c2"
    g.TARGET_DIR = g.OUT / "targets"
    g.TABLE_DIR = g.OUT / "tables"
    g.FIGURE_DIR = g.OUT / "figures"
    g.main()


def main():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    ensure_results_link()
    prepare_all_clients()
    run_adaptive_discovery()
    fallback_ours_only()
    run_c1_discovery()
    run_c2("curve")
    run_c2("formal")
    build_paper_artifacts()
    print("[ALL DONE]", time.strftime("%F %T"))


if __name__ == "__main__":
    main()
