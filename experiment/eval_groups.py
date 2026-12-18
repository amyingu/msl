"""Audit sensor discovery on the 45 training partitions shared by six methods.

Run from the repository root with python -m experiment.eval_groups. The model
fingerprint controls use their original assignments. The signal fingerprints
are recomputed on CPU and checked against the archived assignments. No test
window, pretrained checkpoint or per-window index is published.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from experiment.robust_discovery import cohort
from experiment.submission.discovery import SCENARIOS
from msl.discovery.robust import UNASSIGNED, activity_signature, group_signatures, window_features
from msl.protocol import NUM_CLASSES


DATA = ("uci_har", "mhealth", "pamap2")
METHODS = {
    "isodata": "ISODATA",
    "kmeans_sil": "K-means (Sil.)",
    "ward_sil": "Ward (Sil.)",
    "gmm_bic": "GMM (BIC)",
    "kmeans_true_k": "K-means (true $Q$)",
    "msl_robust": "MSL-R",
}
STRESS = Path("outputs/submission-v1/discovery_stress")
SIGNALS = Path("outputs/optimized-v1/discovery")
TRAIN = Path("outputs/pilot-m1-09z8l21q/preparation")
EVIDENCE = Path("paper/evidence")


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def read(path):
    with path.open(newline="") as src:
        return list(csv.DictReader(src))


def save(name, rows):
    with (EVIDENCE / f"new_groups_{name}.csv").open("w", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, separators=(",", ":")).encode()).hexdigest()


def canonical(labels):
    ids = {}
    return [ids.setdefault(i, len(ids)) if i != UNASSIGNED else UNASSIGNED for i in labels]


def audit_split(dataset, scenario, seed, train, windows, source, old, signal, saved_pred):
    key = f"{dataset}/{scenario}/{seed}"
    labels = train["labels"]
    classes = NUM_CLASSES[dataset]
    records = list(cohort(labels, windows, scenario, seed, seed - 42))
    samples = [idx.tolist() for _, idx, _ in records]
    truth = [mid for mid, _, _ in records]
    counts = [torch.bincount(labels[idx], minlength=classes).tolist() for _, idx, _ in records]
    missing = sum(min(c) == 0 for c in counts)
    empty = sum(sum(c) == 0 for c in counts)
    base = json.loads(source.read_text())
    require((samples, truth, counts) == (base["samples"], base["truth"], base["counts"]),
            f"training indices, modality identities or counts differ at {key}")
    signatures = [activity_signature(local, labels[idx].numpy(), classes) for _, idx, local in records]
    robust = group_signatures(signatures).tolist()
    require(robust == saved_pred and int(signal["empty"]) == empty and
            int(signal["assigned"]) == len(truth)-empty and
            all((r == UNASSIGNED) == (len(x) == 0) for r,x in zip(robust, samples, strict=True)),
            f"MSL-R assignments changed at {key}")
    reference = [r for r in base["results"] if r["representation"] == "pretrained"]
    require(len(reference) == len(METHODS)-1, f"incomplete comparison at {key}")
    trial = []
    for method in METHODS:
        if method == "msl_robust":
            pred = robust
            status = "partial" if empty else "ok"
            entry = signal
        else:
            saved, = [r for r in reference if r["algorithm"] == method]
            entry = old[dataset,scenario,seed,method]
            status, pred = saved["status"], saved["assignment"]
            require(status == entry["status"] and (status == "missing_classes") == bool(missing)
                    and status in ("ok","cluster_error","missing_classes")
                    and (status == "ok") == (pred is not None)
                    and int(entry["valid_clients"]) == len(truth)-missing,
                    f"control status mismatch at {key} for {method}")
        complete = status == "ok"
        if pred is None:
            require(not entry["ari"] and not entry["predicted_k"], f"unexpected score at {key}")
            k, score, fingerprint = None, None, ""
        else:
            active = np.asarray(pred) != UNASSIGNED
            a, b = np.asarray(truth)[active], np.asarray(pred)[active]
            k = len(set(b))
            score = adjusted_rand_score(a, b)
            fingerprint = digest(canonical(pred))
            require(complete == bool(active.all()) and int(entry["predicted_k"]) == k
                    and abs(float(entry["ari"])-score) < 1e-12,
                    f"assignment score mismatch at {key} for {method}")
        trial.append(dict(dataset=dataset, scenario=scenario, seed=seed, method=method,
                          clients=len(truth), missing_clients=missing, empty_clients=empty,
                          status=status, true_k=len(set(truth)), predicted_k=k, complete=int(complete),
                          correct_k=int(complete and k==len(set(truth))),
                          exact=int(complete and canonical(pred)==canonical(truth)),
                          ari=score if complete else None, split_sha256=digest([truth,samples]),
                          assignment_sha256=fingerprint))
    return [dict(r, common_complete=int(all(v["complete"] for v in trial))) for r in trial]


def summarize(data):
    summary = []
    for method, label in METHODS.items():
        part = [r for r in data if r["method"] == method]
        full = [r for r in part if r["missing_clients"] == 0]
        missing = [r for r in part if r["missing_clients"] > 0]
        valid = [r for r in part if r["complete"]]
        common = [r for r in part if r["common_complete"]]
        require(len(full)==27 and len(missing)==18 and len(part)==45 and common, method)
        summary.append(dict(method=method, label=label, trials=len(part),
                            full_cases=len(full), full_complete=sum(r["complete"] for r in full),
                            missing_cases=len(missing), missing_complete=sum(r["complete"] for r in missing),
                            complete=len(valid), correct_k=sum(r["correct_k"] for r in part),
                            exact=sum(r["exact"] for r in part), ari=mean(r["ari"] for r in valid),
                            common_cases=len(common), common_ari=mean(r["ari"] for r in common)))
    return summary


def main():
    torch.set_num_threads(1)
    sources = [STRESS/"trials.csv", SIGNALS/"trials.csv", SIGNALS/"assignments.json"]
    old = {(r["dataset"], r["scenario"], int(r["partition_seed"]), r["algorithm"]):r
           for r in read(sources[0]) if r["representation"]=="pretrained"}
    signals = {f"{r['dataset']}/{r['scenario']}/{r['seed']}":r
               for r in read(sources[1]) if r["cohort"] == "replay"}
    assignments = json.loads(sources[2].read_text())
    require(len(old)==225 and len(signals)==45, "incomplete trial files")
    trials = []
    for ds in DATA:
        src = TRAIN/ds/"dataset.pt"
        sources.append(src)
        train = torch.load(src, weights_only=True, mmap=True, map_location="cpu")["train"]
        windows = [window_features(x) for x in train["modalities"]]
        for scenario in SCENARIOS:
            for seed in (42,43,44):
                key = f"{ds}/{scenario}/{seed}"
                path = STRESS/ds/f"{scenario}_{seed}.json"
                sources.append(path)
                trials.extend(audit_split(ds,scenario,seed,train,windows,path,old,
                                          signals[key],assignments[key]))
    inputs = []
    for path in sorted(sources):
        with path.open("rb") as f:
            inputs.append(dict(source=str(path), sha256=hashlib.file_digest(f,"sha256").hexdigest()))
    summary = summarize(trials)
    EVIDENCE.mkdir(parents=True,exist_ok=True)
    save("inputs",inputs)
    save("trials",trials)
    save("summary",summary)
    table = Path("paper/generated/new_groups.tex")
    table.parent.mkdir(parents=True,exist_ok=True)
    table.write_text("".join(
        f"{r['label']} & {r['full_complete']}/{r['full_cases']} & "
        f"{r['missing_complete']}/{r['missing_cases']} & {r['correct_k']} & "
        f"{r['exact']} & {r['ari']:.3f} " + r"\\" + "\n" for r in summary))
    print(table.read_text(), end="")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
