"""Compare frozen old/new client checkpoints on one shared linear probe per fold.

Use a fixed number of training examples per class and the entire subject-held-out
test set. This diagnostic neither selects reference encoders nor changes training.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import os
from pathlib import Path
from statistics import mean
import time

import numpy as np
import torch
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiment.alignment.prepare import ROOT as ALIGNED, load_panel
from experiment.har.discover import guard
from experiment.order.train import PANELS, inputs, read, require
from experiment.submission.common import digest, read_csv, write_csv
from msl.models.encoders import create_encoder
from msl.run import write_json
from msl.split_learning.scheduling import canonicalize_groups

ROOT = Path("outputs/sampling-v1/probe")
CONFIG = dict(per_class=128, seed=42, alpha=1.0, batch=128)


def probe_indices(labels, per_class, seed):
    """The order of new and old shards cannot influence probe fitting."""
    rng = np.random.default_rng(seed)
    pools = [np.flatnonzero(labels == c) for c in np.unique(labels)]
    require(len(pools) > 1 and 0 < per_class <= min(map(len, pools)), "insufficient training classes")
    return np.concatenate([rng.choice(pool, per_class, replace=False) for pool in pools])


def probe_scores(x, y, held, target):
    probe = make_pipeline(StandardScaler(), RidgeClassifier(alpha=CONFIG["alpha"], solver="cholesky"))
    probe.fit(x, y)
    pred = probe.predict(held)
    return (100*accuracy_score(target, pred), 100*f1_score(target, pred, average="macro", zero_division=0))


@torch.inference_mode()
def probe_one(ds, path, data, mod, train_indices, device):
    if device.type == "cuda":
        while torch.cuda.mem_get_info()[0] < 4096*2**20:
            print("Waiting for 4 GiB on GPU", flush=True)
            time.sleep(10)
    state = torch.load(path, map_location="cpu", weights_only=True)
    require(state["client_id"] == path.stem, path)
    encoder = create_encoder(ds, state["encoder_type"], state["input_shape"])
    encoder.load_state_dict(state["state_dict"])
    encoder.to(device).eval()

    def encode(side, ix):
        block = data[side]
        latent = []
        for batch in ix.split(CONFIG["batch"]):
            features = block["modalities"][mod].index_select(0, batch).to(device)
            latent.append(encoder(features, None).cpu())
        return torch.cat(latent).double().numpy()

    labels = data["train"]["labels"][train_indices].numpy()
    held = data["test"]["labels"].numpy()
    return probe_scores(encode("train", train_indices), labels,
                        encode("test", torch.arange(len(held))), held)


def evaluate(ds, fold, device):
    dest = ROOT / ds / f"fold_{fold}"
    original, groups, before, _ = inputs(ds, fold)
    base = ALIGNED / ds / f"fold_{fold}"
    other_groups, _ = load_panel(base, ds, fold)
    after = read(base / "discovery.json")["artifacts"]
    require(groups == other_groups, "ISODATA partitions differ")
    require(all(before[k] == after[k] for k in ("dataset.pt", "formal_modality.csv")), "panel mismatch")
    panels = [original / ds, base / "preparation" / ds]
    raw = read_csv(panels[0] / "formal_modality.csv")
    truth = {r["client_id"]: r["true_modality_name"] for r in raw}
    require(groups == canonicalize_groups({r["client_id"]: int(r["true_modality_id"]) for r in raw}),
            "inconsistent modality groups")
    refs = {min(c for c in groups if groups[c] == g) for g in set(groups.values())}
    data = torch.load(panels[0] / "dataset.pt", map_location="cpu", mmap=True, weights_only=False)
    require(set(data["train"]["subject_ids"].tolist()).isdisjoint(data["test"]["subject_ids"].tolist()),
            "subject leakage")
    ix = torch.from_numpy(probe_indices(data["train"]["labels"].numpy(), CONFIG["per_class"], CONFIG["seed"]))
    context = dict(dataset=ds, fold=fold, config=CONFIG, device=str(device), torch=str(torch.__version__),
                   train_index_sha256=sha256(ix.numpy().tobytes()).hexdigest(), data_sha256=before["dataset.pt"],
                   old_partition_sha256=before["partition.json"], new_partition_sha256=after["partition.json"],
                   discovery_sha256=digest(base / "discovery.json"), source_sha256=digest(Path(__file__)))
    table, stamp = dest / "clients.csv", dest / "probe.json"
    if not stamp.exists():
        started = time.monotonic()
        rows = []
        for cid in sorted(groups, key=lambda c: (c not in refs, c)):
            mod = data["modality_names"].index(truth[cid])
            rel = f"encoders/{cid}.pt"
            (oa, of), (na, nf) = [probe_one(ds, p / rel, data, mod, ix, device) for p in panels]
            rows.append(dict(dataset=ds, fold=fold, modality=truth[cid], client=cid, reference=int(cid in refs),
                             probe_train=len(ix), probe_test=len(data["test"]["labels"]),
                             old_accuracy_pct=oa, new_accuracy_pct=na, accuracy_pp=na-oa,
                             old_macro_f1_pct=of, new_macro_f1_pct=nf, macro_f1_pp=nf-of,
                             old_encoder_sha256=before[rel], new_encoder_sha256=after[rel]))
            if cid in refs:
                print(ds, fold, truth[cid], "ref", round(oa, 2), round(na, 2), flush=True)
        write_csv(table, rows)
        write_json(stamp, dict(**context, clients_sha256=digest(table)))
        print("Done", ds, fold, round(time.monotonic()-started, 2), flush=True)
    require(read(stamp) == dict(**context, clients_sha256=digest(table)), stamp)
    rows = read_csv(table)
    require(len(rows) == len(groups) and {r["client"] for r in rows} == groups.keys(), table)
    for row in rows:
        k = f"encoders/{row['client']}.pt"
        require(row["old_encoder_sha256"] == before[k] and row["new_encoder_sha256"] == after[k]
                and int(row["reference"]) == (row["client"] in refs), table)
    return rows


def summarize(rows):
    subsets = defaultdict(list)
    for row in rows:
        for role in ("all", "reference" if int(row["reference"]) else "others"):
            for name in (row["modality"], "all"):
                subsets[row["dataset"], name, role].append(row)
    fields = ("old_accuracy_pct", "new_accuracy_pct", "accuracy_pp",
              "old_macro_f1_pct", "new_macro_f1_pct", "macro_f1_pp")
    return [dict(dataset=ds, modality=m, role=role, pairs=len(items),
                 **{k: mean(float(row[k]) for row in items) for k in fields})
            for (ds, m, role), items in sorted(subsets.items())]


def main(request):
    os.umask(0o077)
    device = guard(request, fraction=.045, min_mib=4096)
    rows = []
    for fold in range(max(PANELS.values())):
        for ds, count in PANELS.items():
            if fold < count:
                rows.extend(evaluate(ds, fold, device))
    write_csv(ROOT / "clients.csv", rows)
    write_csv(ROOT / "summary.csv", summarize(rows))
    if device.type == "cuda":
        print("Peak reserved MiB", torch.cuda.max_memory_reserved() / 2**20)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    main(parser.parse_args().device)
