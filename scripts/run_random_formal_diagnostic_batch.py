#!/usr/bin/env python3
"""Restart-safe four-dataset Random development diagnostic batch."""
from __future__ import annotations
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("uci_har", "pamap2", "iemocap", "mhealth")


def state_paths(root):
    return {name: root / name for name in ("RUNNING", "SUCCESS", "FAILED", "batch_state.json", "summary.json", "summary.csv")}


def valid(path):
    try:
        data = json.loads(path.read_text())
        labels = [row["label"] for row in data["rounds"]]
        return labels == ["round_0", "round_10_after", "round_20_after", "round_30_after", "round_40_after", "round_50_after"] and len(data["losses"]) == 50 and not data["anomalies"] and data["random_audit"]["fusion"] == "uniform_mean_no_slots"
    except (OSError, KeyError, TypeError, json.JSONDecodeError):
        return False


def status(root):
    paths = state_paths(root)
    state = json.loads(paths["batch_state.json"].read_text()) if paths["batch_state.json"].exists() else {}
    batch_id = state.get("batch_id", "unknown")
    if paths["SUCCESS"].exists(): print(f"SUCCESS 4/4 batch_id={batch_id}"); return 0
    if paths["FAILED"].exists():
        rows = json.loads(paths["summary.json"].read_text()) if paths["summary.json"].exists() else []
        print("FAILED batch_id=" + batch_id + " " + ",".join(row["dataset"] for row in rows if row["status"] != "SUCCESS")); return 1
    if paths["RUNNING"].exists():
        try: os.kill(int(state["pid"]), 0); print(f"RUNNING batch_id={batch_id} pid={state['pid']}"); return 2
        except (OSError, KeyError, TypeError, ValueError): print("UNKNOWN/INTERRUPTED"); return 3
    print("UNKNOWN/INTERRUPTED"); return 3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-id")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    root = args.output_root
    if args.status: return status(root)
    if args.source_root is None: parser.error("--source-root is required to run")
    root.mkdir(parents=True, exist_ok=True); paths = state_paths(root)
    if paths["SUCCESS"].exists(): return status(root)
    if paths["RUNNING"].exists():
        try: os.kill(int(json.loads(paths["batch_state.json"].read_text())["pid"]), 0)
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError): paths["RUNNING"].unlink(missing_ok=True)
        else: raise SystemExit("batch already running; use --status")
    for name in ("SUCCESS", "FAILED"): paths[name].unlink(missing_ok=True)
    batch_id = args.batch_id or f"random-formal-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    paths["RUNNING"].write_text(f"batch_id={batch_id}\n")
    paths["batch_state.json"].write_text(json.dumps({"batch_id": batch_id, "pid": os.getpid(), "started_at": time.time(), "datasets": DATASETS}, indent=2) + "\n")
    rows = []
    for dataset in DATASETS:
        result = root / "results" / f"{dataset}_random_seed_101.json"; log = root / "logs" / f"{dataset}.log"; log.parent.mkdir(parents=True, exist_ok=True)
        if not valid(result):
            command = [sys.executable, str(ROOT / "scripts" / "diagnose_random_formal.py"), "--source-root", str(args.source_root), "--output-dir", str(root / "results"), "--dataset", dataset, "--seed", "101", "--rounds", "50", "--device", args.device]
            with log.open("w") as handle: finished = subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, text=True)
            if finished.returncode or not valid(result):
                rows.append({"dataset": dataset, "status": "FAILED", "r50_accuracy": "", "r50_macro_f1": "", "r50_weighted_f1": "", "prediction_classes": "", "error": f"rc={finished.returncode}; see {log}"}); continue
        data = json.loads(result.read_text()); final = data["rounds"][-1]
        rows.append({"dataset": dataset, "status": "SUCCESS", "r50_accuracy": final["accuracy"], "r50_macro_f1": final["macro_f1"], "r50_weighted_f1": final["weighted_f1"], "prediction_classes": sum(count > 0 for count in final["prediction_histogram"]), "error": ""})
    paths["summary.json"].write_text(json.dumps(rows, indent=2) + "\n")
    with paths["summary.csv"].open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("dataset", "status", "r50_accuracy", "r50_macro_f1", "r50_weighted_f1", "prediction_classes", "error")); writer.writeheader(); writer.writerows(rows)
    paths["RUNNING"].unlink(missing_ok=True)
    if all(row["status"] == "SUCCESS" for row in rows): paths["SUCCESS"].write_text(f"batch_id={batch_id} 4/4\n"); return 0
    paths["FAILED"].write_text(f"batch_id={batch_id} failed\n"); return 1


if __name__ == "__main__":
    raise SystemExit(main())
