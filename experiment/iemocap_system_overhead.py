"""Measure the incremental local classifier, centralized evaluation, and calibration costs."""
import argparse
import json
import time
from statistics import mean

import torch
from torch import nn

from experiment.iemocap_d2d import balanced_indices, BATCH, SPEC
from experiment.iemocap_system_profile import benchmark
from experiment.iemocap_system_train import BASE, ROOT, METHODS, SESSIONS, INNER_SEEDS, CHECKPOINTS
from experiment.submission.common import export_json
from msl.d2d.measurements.environment import configure_single_thread, pin_current_process
from msl.d2d.measurements.frequency import read_cpu_mhz
from msl.models.encoders import create_encoder, LATENT_DIM
from msl.split_learning.reliability import fit_calibration


def extra_classifier(cpu):
    features = torch.randn(BATCH, LATENT_DIM, requires_grad=True)
    target = torch.arange(BATCH) % 4
    head = nn.Linear(LATENT_DIM, 4)
    opt = torch.optim.AdamW(head.parameters())

    def step():
        opt.zero_grad(set_to_none=True)
        features.grad = None
        nn.functional.cross_entropy(head(features), target).backward()
        opt.step()
    before = read_cpu_mhz(cpu)
    seconds = benchmark(step, 100)
    return seconds * (before + read_cpu_mhz(cpu)) * 5e5


@torch.inference_mode()
def evaluation_batches():
    """Time representative forward-only CPU inference, excluding data loading."""
    records = []
    for f in SESSIONS:
        path = BASE / f"fold_{f}/outer/preparation/iemocap/dataset.pt"
        p = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        train = p["train"]
        batches = balanced_indices(train["labels"], 3, torch.Generator().manual_seed(f))
        for i, name in enumerate(SPEC["modalities"]):
            x, lengths = train["modalities"][i], train["modality_lengths"][i]
            model = create_encoder("iemocap", p["modality_encoder_types"][i], x.shape[1:]).eval()
            head = nn.Linear(LATENT_DIM, 4).eval()
            for j, ix in enumerate(batches):
                xb, lb = x[ix], lengths[ix]
                start = time.process_time()
                out = head(model(xb, lb))
                seconds = time.process_time() - start
                if not torch.isfinite(out).all():
                    raise ValueError("invalid forward benchmark")
                if j:
                    records.append(dict(fold=f, modality=name, batch=BATCH, seconds=seconds))
        print("profiled inference on training fold", f, flush=True)
    return records


def run(cpu):
    pin_current_process(cpu)
    configure_single_thread()
    torch.manual_seed(101)
    extra = extra_classifier(cpu)
    records = evaluation_batches()
    seconds = sum(mean(r["seconds"] for r in records if r["modality"] == name)
                  for name in SPEC["modalities"]) / BATCH
    fits = {}
    for f in SESSIONS:
        fits[str(f)] = {}
        for m in METHODS:
            folder = ROOT / f"fold_{f}/inner/training/M1/iemocap" / m
            data = [torch.load(folder / f"seed_{s}.heads.pt", map_location="cpu", weights_only=True)
                    for s in INNER_SEEDS]
            targets = torch.cat([p["labels"] for p in data])
            times = []
            for r in CHECKPOINTS:
                scores = torch.cat([p["history"][r] for p in data])
                if not r:
                    fit_calibration(scores, targets)
                start = time.process_time()
                fit_calibration(scores, targets)
                times.append(time.process_time() - start)
            fits[str(f)][m] = mean(times)
    export_json(ROOT / "overhead.json", dict(cpu=cpu, head_cycles=extra, inference_s_per_item=seconds,
                                             inference=records, fit_s=fits))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpu", type=int, default=8)
    run(p.parse_args().cpu)
