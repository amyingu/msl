"""Pinned single-CPU timing of the valid-frame D2D codec on training lengths."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
import time

import torch

from experiment.iemocap_d2d import BATCH, DEFAULT_ROOT, balanced_indices
from experiment.iemocap_system_train import BASE, SESSIONS
from experiment.submission.common import export_json
from msl.d2d.measurements.environment import configure_single_thread, pin_current_process
from msl.d2d.measurements.frequency import read_cpu_mhz
from msl.d2d.packing import pack_valid_steps, unpack_valid_steps


def measure(cpu, value, lengths):
    before = read_cpu_mhz(cpu)
    start = time.process_time_ns()
    payload = pack_valid_steps(value, lengths)
    middle = time.process_time_ns()
    reconstructed = unpack_valid_steps(payload, lengths, value.size(1))
    end = time.process_time_ns()
    hz = (before + read_cpu_mhz(cpu)) * 5e5
    if not torch.equal(pack_valid_steps(reconstructed, lengths), payload):
        raise ValueError("lossy reconstruction")
    pack, unpack = (middle - start) * 1.e-9, (end - middle) * 1.e-9
    return dict(pack_cycles=pack * hz, unpack_cycles=unpack * hz, pack_s=pack, unpack_s=unpack)


def run(cpu, output):
    pin_current_process(cpu)
    configure_single_thread()
    torch.manual_seed(101)
    profile = json.loads((DEFAULT_ROOT / "d2d/profile.json").read_text())["modalities"]
    observations = defaultdict(list)
    for fold in SESSIONS:
        source = BASE / f"fold_{fold}/outer/preparation/iemocap/dataset.pt"
        data = torch.load(source, weights_only=True, mmap=True, map_location="cpu")
        train = data["train"]
        batches = balanced_indices(train["labels"], 3, torch.Generator().manual_seed(fold))
        for i, name in enumerate(data["modality_names"]):
            steps = train["modalities"][i].size(1)
            for stage in profile[name]["stage_costs"]:
                if stage["name"] not in ("conv", "gru"):
                    continue
                key = f'{name}.{stage["name"]}'
                channels = int(stage["gradient_bytes"] / (steps * 4))
                if (stage["gradient_bytes"] != steps * channels * 4
                        or stage["activation_bytes"] != stage["gradient_bytes"] + 8):
                    raise ValueError("unexpected layout")
                for direction in ("activation", "gradient"):
                    # Conv output is transposed from channels-first layout.
                    if key == "audio.conv" and direction == "activation":
                        x = torch.randn(BATCH, channels, steps).transpose(1, 2)
                    else:
                        x = torch.randn(BATCH, steps, channels)
                    for j, indices in enumerate(batches):
                        lengths = train["modality_lengths"][i][indices]
                        record = measure(cpu, x, lengths)
                        if j:  # One layout-specific warmup per direction and fold.
                            observations[key].append(record)
    result = {key: {field: mean(row[field] for row in rows) for field in rows[0]}
              for key, rows in observations.items()}
    export_json(output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=int, default=17)
    parser.add_argument("--output", type=Path, default=Path("outputs/iemocap-adaptive-v1/packing.json"))
    args = parser.parse_args()
    run(args.cpu, args.output)
