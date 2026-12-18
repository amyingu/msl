"""Audit the two Dirichlet(1) endpoint comparisons and generate the table.

Run from the repository root with python -m experiment.eval_skew_results.
This reads training records and CPU tensors only. Accuracy and F1 in the CSV
are fractions. The table converts the round-200 values to percentages.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch

from experiment.eval_groups import digest, require
from experiment.eval_skew_train import BASE, ROOT
from experiment.submission.common import TITLES, digest as file_digest
from experiment.submission.discovery import partition
from msl.evaluation.csv import validate_formal_csv
from msl.protocol import DATASETS
from msl.split_learning.scheduling import (
    FixedBudgetGroupRoundRobinScheduler, RandomScheduler, canonicalize_groups,
)

METHODS = ("random", "fedavg_lf", "msl_robust")
EVIDENCE = Path("paper/evidence")
INPUTS = {}


def track(path):
    INPUTS[str(path)] = file_digest(path)
    return path


def table(path):
    with track(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def record(path):
    return json.loads(track(path).read_text())


def save(name, rows):
    with (EVIDENCE / f"new_skew_{name}.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def audit_partition(ds):
    root = BASE / "preparation" / ds
    spec = DATASETS[ds]
    saved = record(Path("outputs/submission-v1/discovery_stress") / ds / "dir1_42.json")
    split = record(root / "partition.json")
    require((split["dataset"], split["scenario"], split["partition_seed"]) == (ds, "dir1", 42), ds)
    data = torch.load(track(root / "dataset.pt"), map_location="cpu", weights_only=True, mmap=True)
    for phase in ("train", "test"):
        ids = data[phase]["subject_ids"].unique().tolist()
        require(ids == split[phase+"_ids"] == spec[phase+"_ids"], f"{ds} {phase} subject split")
    names = list(data["modality_names"])
    require(names == spec["modalities"], f"{ds} modalities")
    labels = data["train"]["labels"]
    samples = [idx.tolist() for mid in range(len(names))
               for idx in partition(labels, 10, 42 + mid, "dir1")]
    require(samples == saved["samples"] == [c["sample_indices"] for c in split["clients"]],
            f"{ds} training partition differs")
    clients = [c["client_id"] for c in split["clients"]]
    counts = [torch.bincount(labels[idx], minlength=spec["num_classes"]).tolist() for idx in samples]
    missing = sum(min(c) == 0 for c in counts)
    require(counts == saved["counts"] and all(samples) and missing > 0, f"{ds} label counts")
    isodata, = [r for r in saved["results"] if r["algorithm"] == "isodata"
                and r["representation"] == "pretrained"]
    require(isodata["status"] == "missing_classes" and isodata["assignment"] is None,
            f"{ds} unexpected ISODATA status")
    truth = {r["client_id"]: int(r["true_modality_id"]) for r in table(root / "formal_modality.csv")}
    ordered = [truth[cid] for cid in clients]
    require(ordered == saved["truth"] == [i // 10 for i in range(len(clients))], f"{ds} client order")
    groups = {r["client_id"]: int(r["pred_cluster"]) for r in table(root / "discovery/assignments.csv")
              if r["method"] == "robust"}
    require(set(clients) == set(groups) == set(truth) and min(groups.values()) >= 0, ds)
    groups = canonicalize_groups(groups)
    require(groups == canonicalize_groups(truth), f"{ds} unexpected discovered groups")
    for cid in clients:
        state = torch.load(track(root / "encoders" / f"{cid}.pt"),
                           map_location="cpu", weights_only=True, mmap=True)
        require(state["client_id"] == cid and state["state_dict"], f"{ds} encoder {cid}")
    info = dict(dataset=ds, partition_seed=42, seed=101, clients=len(clients), missing_clients=missing,
                test_size=len(data["test"]["labels"]), budget=len(set(groups.values())), rounds=200,
                split_sha256=digest([ordered, samples]), assignment_sha256=digest([groups[c] for c in clients]),
                isodata_status=isodata["status"])
    return info, truth, groups, dict(zip(clients, counts, strict=True))


def audit_run(method, info, truth, groups, counts):
    ds, budget = info["dataset"], info["budget"]
    archival = method == "msl_robust"
    path = (BASE if archival else ROOT) / "training/M1" / ds / method / "seed_101.csv"
    period = 10 if archival else 200
    rows = validate_formal_csv(track(path), rounds=200, eval_every=period)
    final = rows[-1]
    correct = float(final["accuracy"]) * info["test_size"]
    require(abs(correct - round(correct)) < 1e-8, f"{path} test size")
    scheduler = (FixedBudgetGroupRoundRobinScheduler(groups, budget, 101) if archival
                 else RandomScheduler(sorted(truth), budget, 101))
    selected = [scheduler.sample_round() for _ in range(200)]
    full = sum(len({truth[c] for c in ids}) == budget for ids in selected)
    support = {c: {i for i, n in enumerate(row) if n} for c, row in counts.items()}
    common = [len(set.intersection(*(support[c] for c in ids))) for ids in selected]
    server_updates = len(selected) - common.count(0) if method == "random" else ""
    # RandomSL's runner records step counts only. Its client list is reconstructed
    # from the same sampler and seed checked against the FedAvg-LF round log.
    if method != "random":
        log = record(path.with_suffix(".json"))
        require((log["dataset"], log["method"], log["seed"], log["budget"]) ==
                (ds, method, 101, budget), path)
        require([(r["round"], r["selected"]) for r in log["rounds"]] ==
                list(enumerate(selected, 1)), f"{path} schedule")
        if archival:
            require(all(ok and not r["skipped_no_common_labels"] and r["client_updates"] == r["selected"] and
                        r["server_updates"] == (5 if r["round"] <= 20 else 1)
                        for ok, r in zip(common, log["rounds"], strict=True)), f"{path} updates")
            server_updates = sum(r["server_updates"] for r in log["rounds"])
        else:
            require(log["budget_source"] == "robust", f"{path} budget source")
            names = DATASETS[ds]["modalities"]
            refs = {name: min(c for c in truth if truth[c] == i) for i, name in enumerate(names)}
            require(refs == log["group_references"], f"{path} FedAvg-LF reference encoders")
            for event in log["rounds"]:
                weights = {}
                for cid in event["selected"]:
                    weights.setdefault(names[truth[cid]], []).append(sum(counts[cid]))
                require(weights == event["aggregation_weights"], f"{path} FedAvg-LF sample counts")
    if archival:
        original, = [r for r in table(BASE / "summary.csv") if r["dataset"] == ds]
        require((int(original["partition_seed"]), int(original["train_seed"])) == (42, 101)
                and all(float(original[k]) == 100 * float(final[k]) for k in ("accuracy", "macro_f1"))
                and int(original["missing_clients"]) == info["missing_clients"]
                and int(original["predicted_k"]) == budget and int(original["skipped"]) == 0, path)
    else:
        run = record(path.with_suffix(".run.json"))
        expected = dict(dataset=ds, method=method, seed=101, source=str(BASE / "preparation"),
                        rounds=200, eval_every=period, device="cpu", threads=2, budget_source="robust",
                        step_calls=200 * (budget if method == "fedavg_lf" else 1),
                        skipped_steps=common.count(0) if method == "random" else 0)
        require(all(run[k] == v for k, v in expected.items()), f"{path} CPU run metadata")
    return dict(**info, method=method, eval_every=period, device="cuda" if archival else "cpu",
                device_evidence="documented_command" if archival else "run_metadata",
                schedule="reconstructed" if method == "random" else "checked_against_log",
                all_modalities_rounds=full, classes=DATASETS[ds]["num_classes"],
                rounds_missing_common_classes=sum(n < DATASETS[ds]["num_classes"] for n in common),
                mean_common_classes=sum(common) / len(common), rounds_without_common_class=common.count(0),
                server_updates=server_updates, correct=round(correct),
                accuracy=final["accuracy"], macro_f1=final["macro_f1"], weighted_f1=final["weighted_f1"],
                source=str(path), sha256=INPUTS[str(path)])


def main():
    torch.set_num_threads(2)
    # Device provenance differs across run generations. Historical round logs
    # contain no device field, so the original command is the only CUDA record.
    documented = track(Path("docs/优化实验.md")).read_text()
    require('experiment.robust_training --output-root "$OUT/dir1_42" --device cuda' in documented,
            "missing historical device command")
    for script in ("experiment/eval_skew_train.py", "experiment/robust_training.py", "msl/config.py",
                   "msl/split_learning/runner.py", "msl/baselines/federated.py", "msl/evaluation/model.py"):
        track(Path(script))
    rows, lines = [], []
    for ds in ("uci_har", "mhealth"):
        split = audit_partition(ds)
        results = [audit_run(method, *split) for method in METHODS]
        rows.extend(results)
        pairs = [f"{100*float(r['accuracy']):.2f}/{100*float(r['macro_f1']):.2f}" for r in results]
        lines.append(" & ".join([TITLES[ds], *pairs]) + r" \\")
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    save("summary", rows)
    save("inputs", [dict(source=k, sha256=v) for k, v in sorted(INPUTS.items())])
    output = Path("paper/generated/new_skew.tex")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n")
    print(*lines, sep="\n")


if __name__ == "__main__":
    main()
