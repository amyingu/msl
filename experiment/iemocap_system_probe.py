"""Spot-check the dominant audio timing with complete client updates, without stage cuts."""
from __future__ import annotations

import argparse
import json
import time

import torch
from torch import nn

from experiment.iemocap_system_train import BASE, ROOT, METHODS, CYCLE
from experiment.submission.common import write_csv
from msl.d2d.measurements.environment import configure_single_thread, pin_current_process
from msl.d2d.measurements.frequency import read_cpu_mhz
from msl.models.encoders import create_encoder, LATENT_DIM
from msl.protocol import DATASETS, TRAIN_DEFAULTS
from msl.split_learning.binding import CyclingLabelBinder
from msl.split_learning.common import ClientState, stable_seed


def probe(method, cpu, folds):
    pin_current_process(cpu)
    configure_single_thread()
    torch.manual_seed(101)
    spec = DATASETS["iemocap"]
    results = []
    for fold in folds:
        folder = f"fold_{fold}/outer"
        src = BASE / folder / "preparation/iemocap"
        events = json.loads((ROOT / folder / "training/M1/iemocap" / method /
                             "seed_101.json").read_text())["rounds"]
        members = set(spec["client_assignments"]["audio"])
        index, cid = next((e["round"], c) for e in events for c in e["selected"] if c in members)
        partition = json.loads((src / "partition.json").read_text())
        ids = next(c["sample_indices"] for c in partition["clients"] if c["client_id"] == cid)
        data = torch.load(src / "dataset.pt", map_location="cpu", mmap=True, weights_only=True)["train"]
        audio = list(spec["modalities"]).index("audio")
        x, y, sizes = data["modalities"][audio][ids], data["labels"][ids], data["modality_lengths"][audio][ids]
        encoder = create_encoder("iemocap", "conv_gru", x.shape[1:])
        weights = torch.load(src / "encoders" / f"{min(members)}.pt", weights_only=True, map_location="cpu")
        encoder.load_state_dict(weights["state_dict"])
        if method == CYCLE:
            # The audio client is first in the first scheduled MSL batch.
            assert index == 1 and cid == events[0]["selected"][0]
            batch = CyclingLabelBinder(32, 101).bind([ClientState(cid, x, y, encoder, sequence_lengths=sizes)])
            xb, yb, lengths = batch.samples[0], batch.labels, batch.sequence_lengths[0]
        else:
            rng = torch.Generator().manual_seed(stable_seed(101, "iemocap", index, cid))
            selection = torch.randperm(len(ids), generator=rng)[:32]
            xb, yb, lengths = x[selection], y[selection], sizes[selection]
        head = nn.Linear(LATENT_DIM, 4)
        params = list(encoder.parameters()) + ([] if method == CYCLE else list(head.parameters()))
        opt = torch.optim.AdamW(params, lr=spec["client_lr"], weight_decay=TRAIN_DEFAULTS["weight_decay"])
        # Prime kernels on a short sequence, without a parameter update.
        encoder(xb[:2, :16], lengths[:2].clamp_max(16)).sum().backward()
        opt.zero_grad()
        before = read_cpu_mhz(cpu)
        start = time.process_time()
        h = encoder(xb, lengths)
        middle = time.process_time()
        if method == CYCLE:
            h.backward(torch.ones_like(h))
        else:
            nn.functional.cross_entropy(head(h), yb).backward()
        nn.utils.clip_grad_norm_(params, TRAIN_DEFAULTS["max_grad_norm"])
        opt.step()
        end = time.process_time()
        hz = (before + read_cpu_mhz(cpu)) * 5e5
        results.append(dict(method=method, fold=fold, seed=101, round=index, cpu=cpu,
                            batch_size=len(xb), mean_length=float(lengths.float().mean()),
                            max_length=int(lengths.max()), forward_s=middle-start, backward_update_s=end-middle,
                            cpu_s=end-start, hz=hz, cycles=(end-start)*hz))
        print(results[-1], flush=True)
        write_csv(ROOT / "tables" / f"probe_{method}.csv", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument("--cpu", type=int, required=True)
    p.add_argument("--fold", type=int, action="append")
    args = p.parse_args()
    probe(args.method, args.cpu, args.fold or [1, 4])
