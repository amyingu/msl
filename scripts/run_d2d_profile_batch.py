#!/usr/bin/env python3
"""Restart-safe, CPU-only builder for traceable formal D2D profiles.

Profiles are intentionally written outside the immutable scheduling snapshot.
No existing profile is overwritten: a completed, validated dataset is skipped.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from msl.d2d.profiling.provenance import sha256_file  # noqa: E402
from msl.protocol import DATASETS  # noqa: E402


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def valid_stage(path: Path, dataset: str) -> bool:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        env, rows = payload["environment"], payload["rows"]
        keys = {(row["dataset"], row["modality"], int(row["stage_id"])) for row in rows}
        return (
            payload["protocol"] == "safe-stage-forward-backward-v2"
            and all(key[0] == dataset for key in keys)
            and len(keys) == len(rows) > 0
            and env["device"] == "cpu"
            and env["code_revision"]
            and all(row.get("checkpoint_sha256") and row.get("dataset_sha256") for row in rows)
            and all(int(row.get("forward_frequency_samples", 0)) >= 3 and int(row.get("backward_frequency_samples", 0)) >= 3 for row in rows)
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError, OSError):
        return False


def valid_server(path: Path) -> bool:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return set(value["rows"]) == set(DATASETS) and bool(value["environment"]["code_revision"]) and bool(value["dataset_sha256"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError, OSError):
        return False


def valid_hdc(path: Path) -> bool:
    try:
        metadata = json.loads(path.with_suffix(path.suffix + ".metadata.json").read_text(encoding="utf-8"))
        rows = path.read_text(encoding="utf-8").splitlines()
        return len(rows) > 1 and metadata["csv_sha256"] == sha256_file(path) and bool(metadata["environment"]["code_revision"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError, OSError):
        return False


def run(command: list[str], log) -> None:
    log.write("$ " + " ".join(command) + "\n"); log.flush()
    subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--datasets", nargs="+", choices=tuple(DATASETS), default=tuple(DATASETS))
    parser.add_argument("--cpu-id", type=int, default=0)
    parser.add_argument("--monitor-cpu-id", type=int, default=1)
    parser.add_argument("--stage-repeats", type=int, default=8)
    parser.add_argument("--server-repeats", type=int, default=20)
    parser.add_argument("--hdc-repeats", type=int, default=3)
    args = parser.parse_args()
    if set(args.datasets) != set(DATASETS):
        raise ValueError("formal profile batch requires all four datasets")
    root, profiles = args.output_root, args.output_root / "profiles"
    root.mkdir(parents=True, exist_ok=True); profiles.mkdir(exist_ok=True)
    for name in ("SUCCESS", "FAILED"):
        (root / name).unlink(missing_ok=True)
    atomic_json(root / "RUNNING", {"started_at_unix": time.time(), "datasets": list(args.datasets)})
    state = {"status": "RUNNING", "datasets": {dataset: {"status": "PENDING"} for dataset in args.datasets}}
    atomic_json(root / "status.json", state)
    try:
        with (root / "batch.log").open("a", encoding="utf-8") as log:
            for dataset in args.datasets:
                output = profiles / f"client_stages_{dataset}.json"
                if valid_stage(output, dataset):
                    state["datasets"][dataset] = {"status": "SUCCESS", "profile": str(output), "skipped": True}
                else:
                    state["datasets"][dataset] = {"status": "RUNNING", "profile": str(output)}; atomic_json(root / "status.json", state)
                    run([sys.executable, "-m", "msl.d2d.stage_profile", "--source-root", str(args.source_root), "--dataset", dataset, "--output", str(output), "--cpu-id", str(args.cpu_id), "--monitor-cpu-id", str(args.monitor_cpu_id), "--repeats", str(args.stage_repeats)], log)
                    if not valid_stage(output, dataset):
                        raise RuntimeError(f"stage profile failed validation: {dataset}")
                    state["datasets"][dataset] = {"status": "SUCCESS", "profile": str(output)}
                atomic_json(root / "status.json", state)
            stage_payloads = [json.loads((profiles / f"client_stages_{dataset}.json").read_text()) for dataset in args.datasets]
            merged = dict(stage_payloads[0]); merged["rows"] = [row for payload in stage_payloads for row in payload["rows"]]
            merged["dataset_profile_sha256"] = {dataset: sha256_file(profiles / f"client_stages_{dataset}.json") for dataset in args.datasets}
            atomic_json(profiles / "client_stages.json", merged)
            server, hdc = profiles / "server.json", profiles / "hdc.csv"
            if not valid_server(server):
                run([sys.executable, "-m", "msl.d2d.server_profile", "--source-root", str(args.source_root), "--output", str(server), "--cpu-id", str(args.cpu_id), "--repeats", str(args.server_repeats)], log)
            if not valid_server(server): raise RuntimeError("server profile failed validation")
            if not valid_hdc(hdc):
                run([sys.executable, "-m", "msl.d2d.hdc_profile", "--source-root", str(args.source_root), "--output", str(hdc), "--cpu-id", str(args.cpu_id), "--monitor-cpu-id", str(args.monitor_cpu_id), "--repeats", str(args.hdc_repeats)], log)
            if not valid_hdc(hdc): raise RuntimeError("HDC profile failed validation")
        manifest = {"status": "SUCCESS", "protocol": "formal-d2d-profile-manifest-v1", "source_root": str(args.source_root), "created_at_unix": time.time(), "profiles": {"client_stages": str(profiles / "client_stages.json"), "server": str(profiles / "server.json"), "hdc": str(profiles / "hdc.csv")}, "sha256": {"client_stages": sha256_file(profiles / "client_stages.json"), "server": sha256_file(profiles / "server.json"), "hdc": sha256_file(profiles / "hdc.csv")}}
        atomic_json(root / "profile_manifest.json", manifest)
        state["status"] = "SUCCESS"; state["profile_manifest"] = str(root / "profile_manifest.json"); atomic_json(root / "status.json", state)
        (root / "RUNNING").unlink(missing_ok=True); atomic_json(root / "SUCCESS", {"datasets": "4/4", "profile_manifest": str(root / "profile_manifest.json")})
        return 0
    except BaseException as exc:
        state["status"] = "FAILED"; state["error"] = repr(exc); atomic_json(root / "status.json", state)
        (root / "RUNNING").unlink(missing_ok=True); atomic_json(root / "FAILED", state)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
