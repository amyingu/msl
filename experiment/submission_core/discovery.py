"""Recompute clustering on pretraining fingerprints and audit the sensor stress tests.

From the MSL root run python -m experiment.submission_core.discovery.
No model is trained and no individual samples or features are exported.
"""
import hashlib
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"

import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from threadpoolctl import threadpool_limits
import torch

from experiment.submission.common import digest, read_csv, write_csv
from experiment.submission.discovery import ALGORITHMS, SCENARIOS, cluster, partition
from msl.discovery.artifacts import _params
from msl.discovery.fingerprint import class_pair_columns, read_fingerprint_csv
from msl.discovery.isodata import run_isodata
from msl.discovery.isodata_selection import search_isodata_thresholds
from msl.protocol import DATASETS

SENSORS = ("uci_har", "mhealth", "pamap2")
DATA = (*SENSORS, "iemocap")
METHODS = {
    "kmeans_true_k": "K-means (true $Q$)",
    "kmeans_sil": "K-means (Sil.)",
    "ward_sil": "Ward (Sil.)",
    "gmm_bic": "GMM (BIC)",
    "isodata_adjacent": "ISODATA (adj.)",
    "isodata": "ISODATA (all)",
}
STRESS = Path("outputs/submission-v1/discovery_stress")
ROOT = Path("paper/core")
SOURCES = {}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def tracked(path):
    if str(path) not in SOURCES:
        SOURCES[str(path)] = digest(path)
    return path


def fingerprint_hash(seq):
    return hashlib.sha256(json.dumps(seq, separators=(",", ":")).encode()).hexdigest()


def canonical(seq):
    names = {}
    return [names.setdefault(k, len(names)) for k in seq]


def scores(truth, pred):
    require(len(truth) == len(pred) and len(pred) > 0 and min(pred) >= 0, "incomplete assignment")
    labels = canonical(pred)
    return dict(predicted_k=len(set(labels)), exact=int(labels == canonical(truth)),
                ari=adjusted_rand_score(truth, pred), nmi=normalized_mutual_info_score(truth, pred),
                assignment_sha256=fingerprint_hash(labels))


def adjacent(matrix, columns, classes):
    # The original standardization operates independently on each column.
    require(columns == class_pair_columns(classes) and matrix.shape[1] == len(columns),
            "unexpected pair order")
    return matrix[:, [columns.index(f"d_{i}_{i+1}") for i in range(classes-1)]].copy()


def split(labels, q, scenario, seed):
    scarce = (seed - 42) % q if scenario == "imbalance" else None
    truth, samples, counts = [], [], []
    classes = len(labels.unique())
    for stream in range(q):
        n = 5 if stream == scarce else 10
        for idx in partition(labels, n, seed + stream, scenario):
            truth.append(stream)
            samples.append(idx.tolist())
            counts.append(torch.bincount(labels[idx], minlength=classes).tolist())
    return truth, samples, counts


def evaluate(ds):
    base = Path("outputs/iemocap-v1" if ds == "iemocap" else "outputs/pilot-m1-09z8l21q")
    root = base / "preparation" / ds
    spec = DATASETS[ds]
    classes, q = spec["num_classes"], len(spec["modalities"])
    info = json.loads(tracked(root / "partition.json").read_text())
    for k in ("dataset", "unit", "partition_seed", "num_classes", "clients_per_modality",
              "train_ids", "test_ids"):
        require(info[k] == spec[k], (ds, k))
    data = torch.load(tracked(root / "dataset.pt"), weights_only=True, map_location="cpu", mmap=True)
    require(data["modality_names"] == spec["modalities"], (ds, "streams"))
    labels = data["train"]["labels"]
    truth, samples, counts = split(labels, q, "baseline", 42)
    require(all(len(c) == classes and min(c) > 0 for c in counts), (ds, "absent class"))
    require(samples == [r["sample_indices"] for r in info["clients"]], (ds, "training split"))
    ids, matrix, columns = read_fingerprint_csv(tracked(root / "fingerprint.csv"))
    require(ids == [r["client_id"] for r in info["clients"]] and len(set(ids)) == len(ids),
            (ds, "fingerprint order"))
    mapping = read_csv(tracked(root / "formal_modality.csv"))
    require([(r["client_id"], int(r["true_modality_id"]), r["true_modality_name"]) for r in mapping]
            == [(i, m, spec["modalities"][m]) for i, m in zip(ids, truth)], (ds, "metadata"))
    saved = read_csv(tracked(root / "discovery/assignments.csv"))
    params = json.loads(tracked(root / "discovery/isodata.json").read_text())
    restricted = adjacent(matrix, columns, classes)
    result = []
    for method, label in METHODS.items():
        x = restricted if method == "isodata_adjacent" else matrix
        settings = dict.fromkeys(("split_std_threshold", "merge_center_distance_threshold", "split_gamma"))
        if method.startswith("isodata"):
            settings = search_isodata_thresholds(ds, x, ids, spec["unit"])
            pred, _ = run_isodata(x, _params(settings))
            if method == "isodata":
                require(settings == params, (ds, "threshold mismatch", settings, params))
        else:
            pred = cluster(ds, x, ids, method, q if method == "kmeans_true_k" else None)
        source = f"kmeans_{q}" if method == "kmeans_true_k" else method
        if source in ("isodata", "gmm_bic", f"kmeans_{q}"):
            ref = [r for r in saved if r["method"] == source]
            require([r["client_id"] for r in ref] == ids and
                    canonical([r["pred_cluster"] for r in ref]) == canonical(pred),
                    (ds, method, "archived assignments differ"))
        result.append(dict(dataset=ds, method=method, label=label, classes=classes, clients=len(ids),
                           dimensions=x.shape[1], true_k=q, **scores(truth, pred),
                           silhouette=silhouette_score(x, pred), **settings,
                           split_sha256=fingerprint_hash([truth, samples])))
    return result, labels, matrix


def stress(ds, labels, matrix, fixed):
    q = len(DATASETS[ds]["modalities"])
    trials = []
    for scenario in SCENARIOS:
        for seed in (42, 43, 44):
            path = tracked(STRESS / ds / f"{scenario}_{seed}.json")
            data = json.loads(path.read_text())
            truth, samples, counts = split(labels, q, scenario, seed)
            require((truth, samples, counts) == (data["truth"], data["samples"], data["counts"]), path)
            missing = sum(min(c) == 0 for c in counts)
            baseline = scenario == "baseline" and seed == 42
            if baseline:
                require(np.array_equal(matrix, data["fingerprints"]["pretrained"]), path)
            records = [r for r in data["results"] if r["representation"] == "pretrained"]
            require(sorted(r["algorithm"] for r in records) == sorted(ALGORITHMS), path)
            for r in records:
                method = r["algorithm"]
                status = r["status"]
                row = dict(dataset=ds, scenario=scenario, seed=seed, method=method,
                           clients=len(truth), missing_clients=missing, true_k=q, status=status,
                           split_sha256=fingerprint_hash([truth, samples]),
                           predicted_k=None, exact=0, ari=None, nmi=None, assignment_sha256=None)
                require((status == "missing_classes") == bool(missing), path)
                if status == "ok":
                    row.update(scores(truth, r["assignment"]))
                    for k in ("predicted_k", "ari", "nmi"):
                        require(abs(row[k]-r[k]) < 1e-10, (path, method, k))
                    if baseline:
                        ref, = [v for v in fixed if v["method"] == method]
                        require(row["assignment_sha256"] == ref["assignment_sha256"], (path, method))
                else:
                    require(status in ("cluster_error", "missing_classes") and r["assignment"] is None, path)
                trials.append(row)
    return trials


def render(rows):
    lines = []
    for method, label in METHODS.items():
        cells = [label]
        for ds in DATA:
            row, = [r for r in rows if r["method"] == method and r["dataset"] == ds]
            cells.append(f"{row['predicted_k']}/{row['ari']:.3f}")
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines) + "\n"


def main():
    torch.set_num_threads(1)
    rows, trials = [], []
    for ds in DATA:
        fixed, labels, matrix = evaluate(ds)
        rows.extend(fixed)
        if ds in SENSORS:
            trials.extend(stress(ds, labels, matrix, fixed))
        print(ds, "verified", flush=True)
    evidence = ROOT / "evidence"
    write_csv(evidence / "discovery.csv", rows)
    write_csv(evidence / "discovery_stress.csv", trials)
    write_csv(evidence / "discovery_inputs.csv",
              [dict(source=k, sha256=v) for k, v in sorted(SOURCES.items())])
    target = ROOT / "generated/discovery.tex"
    target.parent.mkdir(exist_ok=True, parents=True)
    table = render(rows)
    target.write_text(table)
    print(table, end="")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
