"""Audit fixed holdouts on CPU and export aggregate evidence and the LaTeX table body."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
LABELS = {"uci_har": "UCI-HAR", "mhealth": "MHEALTH", "pamap2": "PAMAP2", "iemocap": "IEMOCAP (S5)"}
SENSORS = ROOT / "outputs/pilot-m1-09z8l21q"
SPEECH = ROOT / "outputs/iemocap-v1"
MANIFEST = SPEECH / "feature_cache/processed/mfcc_mobilevit_xs_distilbert_v1/manifest.json"


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def audit(name):
    speech = name == "iemocap"
    base = (SPEECH if speech else SENSORS) / "preparation" / name
    files = dict(tensors=base / "dataset.pt", partition=base / "partition.json",
                 client_map=base / "formal_modality.csv", manifest=MANIFEST if speech else None)
    data = torch.load(files["tensors"], mmap=True, map_location="cpu", weights_only=True)
    part = json.loads(files["partition"].read_text())
    names = data["modality_names"]
    require(part["dataset"] == name and len(set(names)) == len(names), f"{name} identity")
    require(names == [m["modality_name"] for m in part["modalities"]], f"{name} modality order")
    classes = part["num_classes"]
    out = dict(dataset=name, split=part["unit"], classes=classes, modalities=len(names),
               modality_names="|".join(names), clients=len(part["clients"]), partition_seed=part["partition_seed"])
    if speech:
        rows = json.loads(MANIFEST.read_text())["samples"]
        require(len({r["utterance_id"] for r in rows}) == len(rows), "duplicate utterance")
        require(set(r["session_id"] for r in rows) == {1, 2, 3, 4, 5} and part["test_ids"] == [5],
                "unexpected IEMOCAP split")

    people = {}
    for split in ("train", "test"):
        payload = data[split]
        y = payload["labels"]
        n = len(y)
        ids = payload["session_ids" if speech else "subject_ids"].tolist()
        require(len(ids) == n and set(ids) == set(part[f"{split}_ids"]), f"{name} {split} IDs")
        require(set(y.tolist()) == set(range(classes)), f"{name} {split} classes")
        for x, spec in zip(payload["modalities"], part["modalities"], strict=True):
            require(list(x.shape) == [n, *spec["input_shape"]], f"{name} {split} feature shape")
        if speech:
            sessions = set(ids)
            selected = [r for r in rows if r["session_id"] in sessions]
            require([(r["session_id"], r["label"]) for r in selected] == list(zip(ids, y.tolist())),
                    f"IEMOCAP {split} manifest order")
            require(all(r["speaker"] in ("F", "M") and r["utterance_id"].startswith(f"Ses{r['session_id']:02d}")
                        and r["utterance_id"].rsplit("_", 1)[1].startswith(r["speaker"]) for r in selected),
                    f"IEMOCAP {split} speaker identity")
            people[split] = {(r["session_id"], r["speaker"]) for r in selected}
            v = names.index("video")
            frames = payload["modalities"][v]
            lengths = payload["modality_lengths"][v]
            require(lengths.shape == (n,) and (lengths == frames.size(1)).all(), "padded video")
            constant = int((frames == frames[:, :1]).all(dim=(1, 2)).sum())
        else:
            people[split] = set(ids)
        out[split] = n
        out[f"{split}_class_counts"] = "|".join(map(str, y.bincount().tolist()))
        out[f"{split}_people"] = len(people[split])
        out[f"{split}_sessions"] = len(sessions) if speech else ""
        out[f"{split}_constant_video_features"] = constant if speech else ""
    out["shared_people"] = len(people["train"] & people["test"])
    require(not out["shared_people"] and set(part["train_ids"]).isdisjoint(part["test_ids"]),
            f"{name} overlapping holdouts")

    with files["client_map"].open() as f:
        mapping = list(csv.DictReader(f))
    clients = {r["client_id"]: r["sample_indices"] for r in part["clients"]}
    require(len(clients) == len(mapping) == out["clients"] and
            clients.keys() == {r["client_id"] for r in mapping}, f"{name} client IDs")
    counts = Counter()
    assigned = {m: [] for m in names}
    for row in mapping:
        m = row["true_modality_name"]
        indices = clients[row["client_id"]]
        require(indices and int(row["true_modality_id"]) == names.index(m), f"{name} client mapping")
        assigned[m].extend(indices)
        counts[m] += 1
    for m in names:
        require(counts[m] == part["clients_per_modality"], f"{name} {m} client count")
        require(sorted(assigned[m]) == list(range(out["train"])), f"{name} {m} incomplete or duplicate indices")
    out["clients_by_modality"] = "|".join(str(counts[m]) for m in names)
    out["train_rows_by_modality"] = "|".join(str(len(assigned[m])) for m in names)
    out["train_coverage_once_per_modality"] = True
    for key, path in files.items():
        out[key + "_path"] = path.relative_to(ROOT).as_posix() if path else ""
        out[key + "_sha256"] = digest(path) if path else ""
    return out


def main():
    torch.set_num_threads(1)
    rows = [audit(name) for name in LABELS]
    evidence = ROOT / "paper/evidence/datasets.csv"
    table = ROOT / "paper/generated/datasets.tex"
    for path in (evidence, table):
        path.parent.mkdir(parents=True, exist_ok=True)
    with evidence.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    keys = ("classes", "modalities", "clients", "train", "test")
    table.write_text("".join(" & ".join([LABELS[r["dataset"]], *(str(r[k]) for k in keys)]) + " \\\\\n"
                             for r in rows))


if __name__ == "__main__":
    main()
