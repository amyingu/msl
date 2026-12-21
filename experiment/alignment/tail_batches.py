"""PAMAP2 diagnostic: retain every local row but avoid tiny final batches."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from statistics import mean

import torch

from experiment.alignment.encoder_probe import CONFIG, probe_indices, probe_one
from experiment.alignment.sampling_train import ROOT, WEIGHTS, context, control, panel, train_one
from experiment.har.discover import guard
from experiment.order.plan import paths
from experiment.order.train import read, require
from experiment.submission.common import digest, read_csv, write_csv
from msl.datasets.pipeline import reconstruct_clients
from msl.discovery import encoder_pretraining as pretraining
from msl.protocol import SEEDS
from msl.run import write_json

DS = "pamap2"
DIR = ROOT / "tail"
COUNTS = (22, 23)


def replay_defaults(request):
    """Refit the six archived anchors with the unchanged historical loader."""
    base, groups, _, _, _ = panel(DS, 0)
    refs = {min(c for c in groups if groups[c] == g) for g in set(groups.values())}
    rows = []
    for version in WEIGHTS:
        src = (paths(DS, 0)[1] if version == "old" else base / "preparation") / DS
        data = torch.load(src / "dataset.pt", map_location="cpu", mmap=True, weights_only=False)
        clients = reconstruct_clients(read(src / "partition.json"), data)
        for i, client in enumerate(clients):
            cid = client["client_id"]
            if cid not in refs:
                continue
            device = guard(request, fraction=.16, min_mib=6656)
            model, log = pretraining.pretrain_client_encoder(DS, client, i, device)
            saved = src / "encoders" / f"{cid}.pt"
            archived = torch.load(saved, map_location="cpu", weights_only=True)["state_dict"]
            state = model.state_dict()
            require(archived.keys() == state.keys(), saved)
            diff = max(float((state[k].double()-v.double()).abs().max()) for k,v in archived.items())
            rows.append(dict(version=version, client=cid, seed=log["seed"], max_abs_diff=diff,
                             exact=all(torch.equal(state[k], v) for k,v in archived.items()),
                             checkpoint_sha256=digest(saved)))
            print("Replayed", version, cid, diff, flush=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
    write_csv(DIR / "replay.csv", rows)
    require(len(rows) == len(refs)*len(WEIGHTS) and all(r["exact"] for r in rows),
            "reference replay differs from the archived weights")


def train_references(base, groups, steps, version, request):
    """The initialization sync will copy these three checkpoints to all clients."""
    dest = DIR / f"steps_{steps}" / version
    encoders = dest / "encoders"
    src = (paths(DS, 0)[1] if version == "old" else base / "preparation") / DS
    refs = {min(c for c in groups if groups[c] == g) for g in set(groups.values())}
    stamp = dest / "reference.json"
    context = dict(version=version, steps=steps, refs=sorted(refs), probe=CONFIG,
                   partition_sha256=digest(src / "partition.json"), discovery_sha256=digest(base / "discovery.json"),
                   pretrain_sha256=digest(Path(pretraining.__file__)))
    if not stamp.exists():
        encoders.mkdir(parents=True, exist_ok=True)
        device = guard(request, fraction=.16, min_mib=6656)
        data = torch.load(src / "dataset.pt", map_location="cpu", mmap=True, weights_only=False)
        clients = reconstruct_clients(read(src / "partition.json"), data)
        ix = torch.from_numpy(probe_indices(data["train"]["labels"].numpy(), CONFIG["per_class"], CONFIG["seed"]))
        rows = []
        for i, client in enumerate(clients):
            cid = client["client_id"]
            path = encoders / f"{cid}.pt"
            if cid not in refs:
                if not path.exists():
                    path.symlink_to((src / "encoders" / path.name).resolve(strict=True))
                continue
            encoder, log = pretraining.pretrain_client_encoder(DS, client, i, device, equal_steps=steps)
            torch.save(pretraining.checkpoint_payload(DS, client, encoder), path)
            acc, f1 = probe_one(DS, path, data, client["true_modality_id"], ix, device)
            sizes = divmod(len(client["labels"]), steps)
            updates = steps*log["epochs"]
            require(all(int(t) == updates for k,t in encoder.state_dict().items() if k.endswith("num_batches_tracked")),
                    "BatchNorm update count")
            rows.append(dict(version=version, steps=steps, client=cid, modality=client["true_modality_name"],
                             updates=updates, seed=log["seed"], n=len(client["labels"]), min_batch=sizes[0],
                             max_batch=sizes[0]+int(sizes[1]>0), accuracy_pct=acc, macro_f1_pct=f1))
            print("Reference", version, steps, cid, round(acc, 3), flush=True)
        require(len(rows) == len(refs), dest)
        write_csv(dest / "probe.csv", rows)
        write_json(stamp, dict(**context, probe_sha256=digest(dest / "probe.csv"),
                               hashes={c: digest(encoders / f"{c}.pt") for c in groups}))
        if device.type == "cuda":
            torch.cuda.empty_cache()
    meta = read(stamp)
    require(all(meta[k] == v for k, v in context.items()) and meta["probe_sha256"] == digest(dest / "probe.csv"), stamp)
    for c in groups:
        require(digest(encoders / f"{c}.pt") == meta["hashes"][c], c)
    return encoders, digest(stamp)


def main(steps, request):
    os.umask(0o077)
    base, groups, catalog, _, manifest = panel(DS, 0)
    for n in steps:
        for version in WEIGHTS:
            encoders, signature = train_references(base, groups, n, version, request)
            for seed in SEEDS:
                folder, selected, ref, _ = control(DS, 0, seed, base, groups, catalog)
                target = encoders.parent / f"seed_{seed}"
                spec = context(DS, 0, seed, version, "random", folder, manifest)
                spec.update(reference_sha256=signature, equal_steps=n)
                meta, _ = train_one(base, selected, catalog, encoders, target, spec, request)
                require(meta["batch_sha256"] == ref["batch_sha256"], target)


def summarize():
    # The two archived controls and the four matched-step controls all see
    # the same adaptive plans, training examples and model-update schedule.
    records = []
    refprobes = [r for r in read_csv(ROOT / "probe/pamap2/fold_0/clients.csv") if int(r["reference"])]
    for n in (0, *COUNTS):
        for version in WEIGHTS:
            if n:
                dest = DIR / f"steps_{n}" / version
                probes = read_csv(dest / "probe.csv")
                probe = mean(float(r["accuracy_pct"]) for r in probes)
            else:
                probe = mean(float(r[version+"_accuracy_pct"]) for r in refprobes)
            for seed in SEEDS:
                ref = ROOT.parent / f"rotation-v1/pamap2/fold_0/seed_{seed}/adaptive"
                baseline = ref if version == "new" else ROOT / f"pamap2/fold_0/seed_{seed}/old/random"
                folder = dest / f"seed_{seed}" if n else baseline
                meta = read(folder / "run.json")
                require(meta["curve_sha256"] == digest(folder / "curve.csv") and
                        meta["batch_sha256"] == read(ref / "run.json")["batch_sha256"], folder)
                if n:
                    require(meta["reference_sha256"] == digest(dest / "reference.json"), folder)
                last = read_csv(folder / "curve.csv")[-1]
                require(int(last["round"]) == 200, folder)
                records.append(dict(layout="equal" if n else "original", steps=n or (22 if version=="new" else 23),
                                    version=version, seed=seed, reference_probe_pct=probe,
                                    accuracy_pct=100*float(last["accuracy"]), macro_f1_pct=100*float(last["macro_f1"]),
                                    curve_sha256=meta["curve_sha256"], batch_sha256=meta["batch_sha256"]))
    write_csv(DIR / "runs.csv", records)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--steps", type=int, choices=COUNTS, nargs="+", default=COUNTS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--summarize", action="store_true")
    mode.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if args.replay:
        replay_defaults(args.device)
    elif args.summarize:
        summarize()
    else:
        main(args.steps, args.device)
