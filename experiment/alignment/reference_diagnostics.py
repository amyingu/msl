"""Retrospective analysis only. No downstream training command imports this module."""
from __future__ import annotations

from pathlib import Path
from statistics import mean

from scipy.stats import spearmanr

from experiment.alignment.reference_train import ALIGNED, ROOT, choose, clusters, distances
from experiment.order.train import PANELS, read, require
from experiment.submission.common import digest, read_csv, write_csv
from msl.split_learning.common import _load_assignments
from msl.split_learning.scheduling import canonicalize_groups


def compare(ds, fold):
    """Join local validation scores to the previous frozen single-encoder probes."""
    rel = Path(ds) / f"fold_{fold}"
    base = ALIGNED / rel
    panel = base / "preparation" / ds
    archive = ROOT.parent / "sampling-v1/probe" / rel
    previous = read(archive / "probe.json")
    scores = read(ROOT / rel / "validation/preparation.json")
    require(previous["discovery_sha256"] == scores["discovery_sha256"] == digest(base / "discovery.json"), rel)
    require(previous["clients_sha256"] == digest(archive / "clients.csv"), archive)
    hashes = read(base / "discovery.json")["artifacts"]
    for k in ("discovery/assignments.csv", "fingerprint.csv"):
        require(digest(panel / k) == hashes[k], k)
    groups = canonicalize_groups(_load_assignments(panel / "discovery/assignments.csv", "isodata"))
    dist = distances(panel / "fingerprint.csv", groups)
    acc = {c: r["accuracy"] for c,r in scores["scores"].items()}
    picked = {p: choose(groups, ds, fold, 101, p, dist, acc) for p in ("first", "validation", "centroid")}
    table = read_csv(archive / "clients.csv")
    probes = {r["client"]: r for r in table}
    require(len(table) == len(groups) and set(probes) == set(acc) == set(groups), rel)
    for c,r in probes.items():
        require(r["new_encoder_sha256"] == hashes[f"encoders/{c}.pt"], c)
    for group, ids in clusters(groups).items():
        probe = {c: float(probes[c]["new_accuracy_pct"]) for c in ids}
        record = dict(dataset=ds, fold=fold, cluster=group, modality=probes[ids[0]]["modality"],
                      spearman=float(spearmanr([acc[c] for c in ids], [probe[c] for c in ids]).statistic))
        for p, refs in picked.items():
            c = refs[group]
            record.update({p+"_id": c, p+"_local_pct": 100*acc[c], p+"_probe_pct": probe[c]})
        yield record


if __name__ == "__main__":
    rows = [r for ds,n in PANELS.items() for f in range(n) for r in compare(ds,f)]
    write_csv(ROOT / "tables/diagnostics.csv", rows)
    for ds in PANELS:
        subset = [r for r in rows if r["dataset"] == ds]
        print(ds, len(subset), "mean within-group rank correlation", mean(r["spearman"] for r in subset))
        for p in ("first", "validation", "centroid"):
            print(p, mean(r[p+"_local_pct"] for r in subset), mean(r[p+"_probe_pct"] for r in subset))
