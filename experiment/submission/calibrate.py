"""CPU measurements for the additional methods. All results are calibration data."""
import copy
import json
import os
import time
from statistics import mean

import torch
from torch import nn

from msl.baselines.cool.fusion import CrossModalFusion, resample_features
from msl.baselines.cool.mocs import MOCS
from msl.baselines.federated import _local_update, _observe, average_states
from msl.datasets.pipeline import read_true_modality
from msl.d2d.measurements.frequency import read_cpu_mhz
from msl.discovery.artifacts import search_thresholds, _params
from msl.discovery.fingerprint import read_fingerprint_csv, class_centroid_distance
from msl.discovery.isodata import run_isodata
from msl.models.server import Stage3Server
from msl.protocol import DATASETS, NUM_CLASSES
from msl.split_learning.common import _load_clients
from msl.split_learning.aggregation import aggregate_predicted_clusters
from .common import ROOT, SOURCE, DATA, export_json, groups

CPU = 8


def bench(fn, n=20, local=False):
    samples, frequencies = [], []
    for _ in range(2):
        fn()
    for _ in range(n):
        if local:
            before = read_cpu_mhz(CPU)
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter()-start)
        if local:
            frequencies.append((before + read_cpu_mhz(CPU))*5e5)
    return dict(seconds=mean(samples), raw_seconds=samples, cpu_hz=frequencies,
                cycles=mean(s*h for s, h in zip(samples, frequencies)) if frequencies else None)


def server_bench(ds, k, method):
    spec = DATASETS[ds]
    b = spec["batch_size"]
    server = Stage3Server(NUM_CLASSES[ds], spec["dropout"], num_slots=k,
                          fusion_mode="uniform_mean" if method == "random" else "group_slots")
    optimizer = torch.optim.AdamW(server.parameters(), lr=spec["server_lr"])
    labels = torch.arange(b) % NUM_CLASSES[ds]
    mask = torch.ones(b, k, dtype=torch.bool)
    tokens = torch.randn(b, k, 128, requires_grad=True)
    gids = torch.arange(k) if method != "random" else None
    steps = 5 if method == "mu_splitfed" else 1

    def update():
        tokens.grad = None
        for step in range(steps):
            logits = server(tokens if step == steps-1 else tokens.detach(), mask, gids)
            loss = nn.functional.cross_entropy(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(server.parameters(), 5.)
            optimizer.step()
    return dict(**bench(update), parameters=sum(p.numel() for p in server.parameters()))


def measure(ds):
    torch.manual_seed(101)
    source = SOURCE / ds
    spec = DATASETS[ds]
    b, classes = spec["batch_size"], NUM_CLASSES[ds]
    clients = {c.client_id: c for c in _load_clients(ds, source, "isodata", torch.device("cpu"), spec)}
    truth = read_true_modality(source / "formal_modality.csv")
    names = spec["modalities"]
    members = {m: sorted(i for i in clients if truth[i][1] == m) for m in names}
    g = groups(ds)
    k = len(set(g.values()))
    audit = dict(dataset=ds, cpu_core=CPU, torch=torch.__version__, clients={}, threads=torch.get_num_threads())
    audit["server"] = {method: server_bench(ds, k, method) for method in ("random", "mu_splitfed", "isodata")}
    audit["aggregation"] = bench(lambda: aggregate_predicted_clusters(clients, g))
    _, matrix, _ = read_fingerprint_csv(source / "fingerprint.csv")
    audit["discovery"] = bench(lambda: run_isodata(matrix, _params(search_thresholds(ds, SOURCE))), n=3)
    volumes = {m: sum(p.numel() for p in clients[ids[0]].encoder.parameters()) for m, ids in members.items()}
    mocs = MOCS(members, volumes, dict.fromkeys(clients, 1e9), k)
    for i, cid in enumerate(clients):
        mocs.observe(cid, i+1, 1e-6, torch.rand(classes).softmax(0).tolist())
    audit["selection"] = bench(lambda: mocs.select(100))
    generator = torch.Generator().manual_seed(101)
    projection = torch.randn(128,128)
    observations = {}
    for name in names:
        cid = members[name][0]
        client = clients[cid]
        model = nn.ModuleDict(dict(encoder=client.encoder, head=nn.Linear(128,classes)))
        states = [copy.deepcopy(model.state_dict()) for _ in range(k)]
        row = dict(samples=len(client.labels), encoder_bytes=sum(v.numel()*v.element_size() for v in client.encoder.state_dict().values()),
                   sync_bytes=sum(v.numel()*v.element_size() for v in client.encoder.state_dict().values() if v.is_floating_point()),
                   head_bytes=sum(p.numel()*p.element_size() for p in model["head"].parameters()),
                   encoder_parameters=volumes[name])
        row["average"] = {str(j): bench(lambda: average_states(states[:j], [1]*j)) for j in range(1,k+1)}
        row["local"] = bench(lambda: _local_update(client, model, spec, generator), 8, True)
        local, hidden, labels = _local_update(client, model, spec, generator)
        row["observe"] = bench(lambda: _observe(mocs, cid, 101, local, model, hidden, labels, projection), 8, True)
        x, y = client.samples[:b], client.labels[:b]
        adam = torch.optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-4)

        def pretrain():
            loss = nn.functional.cross_entropy(model["head"](model["encoder"](x, None)), y)
            adam.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5.)
            adam.step()
        row["pretrain"] = bench(pretrain, 8, True)
        latent = torch.randn(len(client.labels),128).numpy()
        row["centroids"] = bench(lambda: class_centroid_distance(latent, client.labels.numpy(), classes), 8, True)
        observations[name] = [(hidden, torch.arange(b)%classes, torch.ones(b))]
        audit["clients"][name] = row
        print(ds, name, "local seconds", row["local"]["seconds"], flush=True)
    fusion = CrossModalFusion(names, classes)
    opt = torch.optim.AdamW(fusion.parameters(), lr=spec["server_lr"])
    def fuse():
        features, labels = resample_features(names, observations, generator)
        opt.zero_grad()
        loss = nn.functional.cross_entropy(fusion(features), labels)
        loss.backward()
        nn.utils.clip_grad_norm_(fusion.parameters(),5.)
        opt.step()
    audit["fusion"] = bench(fuse)
    audit["fusion"]["parameters"] = sum(p.numel() for p in fusion.parameters())
    return audit


if __name__ == "__main__":
    os.sched_setaffinity(0, {CPU})
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for dataset in DATA:
        target = ROOT/"calibration"/f"{dataset}.json"
        if not target.exists():
            export_json(target, measure(dataset))
