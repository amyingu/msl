"""Calibrate sensor signature extraction and clustering under the submission CPU protocol."""
from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from threadpoolctl import threadpool_limits

from experiment.submission.calibrate import CPU, bench
from experiment.submission.common import DATA, SOURCE, export_json, groups
from msl.datasets.pipeline import reconstruct_clients
from msl.discovery.robust import activity_signature, group_signatures, window_features
from msl.protocol import NUM_CLASSES
from msl.split_learning.scheduling import canonicalize_groups


def measure_signatures(dataset: str):
    folder = SOURCE / dataset
    payload = torch.load(folder / "dataset.pt", map_location="cpu", weights_only=False, mmap=True)
    clients = reconstruct_clients(json.loads((folder / "partition.json").read_text()), payload)
    statistics = {}
    signatures = []
    for client in clients:
        def extract():
            return activity_signature(window_features(client["samples"]), client["labels"].numpy(),
                                      NUM_CLASSES[dataset])

        signature = extract()
        signatures.append(signature)
        statistics[client["client_id"]] = dict(**bench(extract, 5, local=True), nbytes=signature.nbytes)
    predicted = group_signatures(signatures)
    mapping = canonicalize_groups({c["client_id"]: int(g) for c, g in zip(clients, predicted, strict=True)})
    if min(predicted) < 0 or mapping != groups(dataset):
        raise ValueError("different partition: train msl_robust separately instead of sharing a curve")
    return dict(dataset=dataset, cpu_core=CPU, threads=torch.get_num_threads(), clients=statistics,
                assignments=mapping, discovery=bench(lambda: group_signatures(signatures)))


def calibrate(dest: Path):
    os.sched_setaffinity(0, {CPU})
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):
        for dataset in DATA:
            export_json(dest / "calibration" / f"{dataset}.json", measure_signatures(dataset))
            print("calibrated", dataset, flush=True)
