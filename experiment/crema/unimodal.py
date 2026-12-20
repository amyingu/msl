"""Train CREMA-D single-stream controls and verify paired results offline.

Use the same pretrained clients, partitions and formal trainer as the joint run.
Each control has one known group and one active client. The comparison holds
round count fixed. Total client work and server capacity can differ.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory
import time

from experiment.har import metrics
from experiment.har.metrics import METRICS, SEEDS, require, write
from msl.evaluation.csv import validate_formal_csv
from msl.run import digest, write_json

ROOT = Path("outputs/crema-v1")
NAME = "cremad"
FOLDS = range(metrics.CREMAD_FOLDS[NAME])
STREAMS = ("audio", "video")


def checked(path, expected=None):
    """Small records only. Tensor files are checked separately during training."""
    sha = digest(path)
    require(expected is None or sha == expected, path)
    return sha


def metadata(folder, split, truth, sha, modality):
    ids = sorted(c for c, name in truth.items() if name == modality)
    require(len(ids) == 10 and ids == split["client_assignments"][modality], folder)
    artifacts = json.loads((folder / "discovery.json").read_text())["artifacts"]
    weights = {c: artifacts[f"preparation/{NAME}/encoders/{c}.pt"] for c in ids}
    return dict(dataset=NAME, fold=split["fold"], modality=modality, condition="single_known_stream",
                discovery_sha256=sha, partition_sha256=split["artifacts"]["partition.json"],
                dataset_sha256=split["artifacts"]["dataset.pt"], pretrained_sha256=weights,
                assignments=dict.fromkeys(ids, 0), reference_client=ids[0], slots=1, clients_per_round=1,
                **{k: split[k] for k in ("train", "test", "rounds", "eval_every", "batch_size",
                                         "client_lr", "server_lr", "dropout", "pretraining")})


def project(partition, payload, split, modality):
    """Retain original client IDs, sample indices and ordering. Only slot IDs change."""
    import torch
    from msl.datasets.pipeline import split_clients

    require(all(partition[k] == split[k] for k in ("dataset", "unit", "train_ids", "test_ids",
                "clients_per_modality", "num_classes", "partition_seed")), modality)
    require(all(payload[k] == split[k] for k in ("dataset", "fold", "source_sha256")), modality)
    require(payload["modality_names"] == split["modalities"] == list(STREAMS)
            and payload["modality_input_shapes"] == split["shapes"]
            and payload["modality_encoder_types"] == split["encoder_types"], modality)
    j = STREAMS.index(modality)
    shape, typ = split["shapes"][j], split["encoder_types"][j]
    item = partition["modalities"][j]
    require(item == dict(modality_id=j, modality_name=modality, input_shape=shape, encoder_type=typ), item)
    data = dict(payload, modality_names=[modality], modality_input_shapes=[shape], modality_encoder_types=[typ])
    for side in ("train", "test"):
        rows = payload[side]
        labels, actors = rows["labels"], rows["subject_ids"]
        samples = rows["modalities"][j]
        require(list(samples.shape) == [split[side], *shape] and labels.shape == actors.shape == (split[side],)
                and torch.bincount(labels).tolist() == split[side + "_counts"]
                and actors.unique().tolist() == split[side + "_ids"], (modality, side))
        data[side] = dict(labels=labels, subject_ids=actors, modalities=[samples])
    ids = split["client_assignments"][modality]
    clients = partition["clients"][j*10:(j+1)*10]
    expected = split_clients(data["train"]["labels"], len(ids), split["partition_seed"] + j)
    require(clients == [dict(client_id=c, sample_indices=idx.tolist())
                        for c, idx in zip(ids, expected, strict=True)], modality)
    return dict(partition, clients=clients, modalities=[dict(item, modality_id=0)]), data


def stage(panel, local, split, meta):
    """Materialize one temporary dataset per fold/stream, shared by the seeds."""
    import torch
    from msl.split_learning.common import scheduling_plan

    modality, groups = meta["modality"], meta["assignments"]
    require(scheduling_plan("isodata", 1, groups) == (1, 1), modality)
    partition, payload = project(json.loads((panel / "partition.json").read_text()),
                                 torch.load(panel / "dataset.pt", weights_only=True, mmap=True, map_location="cpu"),
                                 split, modality)
    (local / "encoders").mkdir(parents=True)
    item = partition["modalities"][0]
    for cid in groups:
        file = (panel / "encoders" / f"{cid}.pt").resolve()
        weights = torch.load(file, map_location="cpu", weights_only=True)
        require(weights["client_id"] == cid and weights["state_dict"] and
                all(weights[k] == item[k] for k in ("encoder_type", "input_shape")), file)
        (local / "encoders" / file.name).symlink_to(file)
    write_json(local / "partition.json", partition)
    write(local / "formal_modality.csv", [dict(client_id=c, true_modality_id=0, true_modality_name=modality)
                                          for c in groups])
    write(local / "discovery/assignments.csv", [dict(client_id=c, method="isodata", pred_cluster=g)
                                                for c, g in groups.items()])
    torch.save(payload, local / "dataset.pt")


def curve(path, split):
    rows = validate_formal_csv(path)
    for row in rows:
        metrics.validate_score(row, split, path)
    return rows


def verified(path, split, meta, seed, source):
    stamp = path.with_suffix(".json")
    source(stamp)
    info = json.loads(stamp.read_text())
    require(info["seed"] == seed and all(info[k] == v for k, v in meta.items()), stamp)
    require(source(path) == info["csv_sha256"], path)
    return curve(path, split)


def train(root, fold, modalities, seeds, request, wait):
    import torch
    from experiment.har.discover import guard, require_panel, verify_discovery
    from msl.split_learning.runner import train_formal

    folder = root / NAME / f"fold_{fold}"
    deadline = time.monotonic() + wait
    while not (folder / "discovery.json").is_file() and time.monotonic() < deadline:
        time.sleep(2)
    split = require_panel(folder, NAME, fold)
    checked(root / "features.json", split["feature_manifest_sha256"])
    verify_discovery(folder, NAME)
    sha, truth, _, _ = metrics.verify_fold(folder, split, checked)
    for modality in modalities:
        out = folder / "unimodal" / modality
        out.mkdir(parents=True, exist_ok=True)
        meta = metadata(folder, split, truth, sha, modality)
        with TemporaryDirectory(dir=out) as temp:
            staging = Path(temp)
            for seed in seeds:
                path = out / f"seed_{seed}.csv"
                stamp = path.with_suffix(".json")
                if stamp.exists():
                    verified(path, split, meta, seed, checked)
                    continue
                require(not path.exists(), path)
                if not (staging / NAME).exists():
                    stage(folder / "preparation" / NAME, staging / NAME, split, meta)
                device = guard(request, fraction=0.06, min_mib=2048)
                print("Training single stream", fold, modality, seed, flush=True)
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                start = time.monotonic()
                result = train_formal(NAME, "isodata", seed, staging, staging / "results", request,
                                      rounds=split["rounds"], eval_every=split["eval_every"], multiplier=1)
                rows = curve(result, split)
                info = dict(**meta, seed=seed, seconds=time.monotonic()-start, device=str(device),
                            torch=str(torch.__version__), csv_sha256=digest(result))
                if device.type == "cuda":
                    info.update(gpu=torch.cuda.get_device_name(), peak_bytes=torch.cuda.max_memory_reserved())
                result.replace(path)
                write_json(stamp, info)
                print("Finished", fold, modality, seed, rows[-1]["accuracy"], round(info["seconds"], 2), flush=True)
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()


def comparison(rows):
    """Compare with the stronger single stream at this aggregation level."""
    scores = {k: mean(r[k] for r in rows) for k in ("audio_pct", "video_pct", "msl_pct")}
    audio, video, msl = scores.values()
    return dict(**scores, msl_minus_audio_pp=msl-audio, msl_minus_video_pp=msl-video,
                msl_minus_best_pp=msl-max(audio, video))


def summarize(root):
    inputs, curves, runs, folds, summary = [], [], [], [], []

    def source(path, expected=None):
        sha = checked(path, expected)
        inputs.append(dict(source=path.relative_to(root), sha256=sha))
        return sha

    dirs = [root / NAME / f"fold_{i}" for i in FOLDS]
    splits = [json.loads((folder / "protocol.json").read_text()) for folder in dirs]
    metrics.check_folds(NAME, splits, metrics.CREMAD_FOLDS)
    for i, (folder, split) in enumerate(zip(dirs, splits, strict=True)):
        sha, truth, groups, _ = metrics.verify_fold(folder, split, source)
        context = dict(dataset=NAME, fold=i, train=split["train"], test=split["test"],
                       single_clients_per_round=1, msl_clients_per_round=len(set(groups.values())),
                       msl_ari=metrics.ari(truth, groups))
        for seed in SEEDS:
            primary = metrics.verify_run(folder, NAME, i, "isodata", seed, sha, source)
            results = {"msl": curve(primary, split)}
            for key in STREAMS:
                meta = metadata(folder, split, truth, sha, key)
                path = folder / "unimodal" / key / f"seed_{seed}.csv"
                results[key] = verified(path, split, meta, seed, source)
            for key, rows in results.items():
                curves.extend(dict(dataset=NAME, fold=i, seed=seed, method=key, **row) for row in rows)
            for metric in METRICS:
                scores = {k+"_pct": 100 * float(rows[-1][metric]) for k, rows in results.items()}
                runs.append(dict(**context, seed=seed, metric=metric, **comparison([scores])))
        for metric in METRICS:
            rows = [r for r in runs if r["fold"] == i and r["metric"] == metric]
            folds.append(dict(**context, metric=metric, **comparison(rows)))
    for metric in METRICS:
        rows = [r for r in folds if r["metric"] == metric]
        row = dict(dataset=NAME, metric=metric, folds=len(rows), runs=len(rows)*len(SEEDS), **comparison(rows))
        for key in (*STREAMS, "msl"):
            row[key+"_sd_fold"] = stdev(r[key+"_pct"] for r in rows)
        for level, values in (("fold", folds), ("run", runs)):
            gains = [r["msl_minus_best_pp"] for r in values if r["metric"] == metric]
            row[level+"_mean_gain_vs_best_pp"] = mean(gains)
            row[level+"_wins"] = sum(g > 1e-10 for g in gains)
            row[level+"_losses"] = sum(g < -1e-10 for g in gains)
            row[level+"_ties"] = len(gains) - row[level+"_wins"] - row[level+"_losses"]
        summary.append(row)
    for key, rows in (("inputs", inputs), ("curves", curves), ("runs", runs), ("folds", folds), ("summary", summary)):
        write(root / "tables" / f"unimodal_{key}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="phase", required=True)
    training = sub.add_parser("train")
    training.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    training.add_argument("--fold", type=int, choices=FOLDS, action="append")
    training.add_argument("--seed", type=int, choices=SEEDS, action="append")
    training.add_argument("--modality", choices=STREAMS, action="append")
    training.add_argument("--wait", type=int, default=0, help="seconds to wait per fold for discovery")
    for p in (training, sub.add_parser("summary")):
        p.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.phase == "summary":
        summarize(args.root)
    else:
        os.umask(0o077)
        for i in args.fold or FOLDS:
            train(args.root, i, args.modality or STREAMS, args.seed or SEEDS, args.device, args.wait)
