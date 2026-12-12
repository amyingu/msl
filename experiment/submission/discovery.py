"""Training-only stress test of the unmodified complete-class fingerprint protocol."""
import argparse
import json
import time

import numpy as np
import torch
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from threadpoolctl import threadpool_limits

from msl.datasets.pipeline import split_clients
from msl.discovery.artifacts import _params
from msl.discovery.clusterers import run_fixed_kmeans, run_gmm_bic
from msl.discovery.encoder_pretraining import latent_table, pretrain_client_encoder
from msl.discovery.fingerprint import class_centroid_distance, read_fingerprint_csv, standardize_fingerprints
from msl.discovery.isodata import run_isodata
from msl.discovery.isodata_selection import search_isodata_thresholds
from msl.protocol import DATASETS, NUM_CLASSES
from .common import DATA, ROOT, SOURCE, export_json, write_csv

SCENARIOS = ("baseline", "quarter", "imbalance", "dir1", "dir0.1")
ALGORITHMS = ("isodata", "kmeans_sil", "ward_sil", "gmm_bic", "kmeans_true_k")


def partition(labels, n, seed, scenario):
    if scenario.startswith("dir"):
        rng = np.random.default_rng(seed)
        result = [[] for _ in range(n)]
        for y in labels.unique():
            pool = rng.permutation(torch.where(labels == y)[0].numpy())
            proportions = rng.dirichlet(np.full(n, float(scenario[3:])))
            sizes = rng.multinomial(len(pool), proportions)
            for row, chunk in zip(result, np.split(pool, np.cumsum(sizes)[:-1])):
                row.extend(chunk)
        return [torch.as_tensor(rng.permutation(row), dtype=torch.long) for row in result]
    result = split_clients(labels, n, seed)
    if scenario == "quarter":
        # The original split already shuffles each client's samples.
        result = [torch.cat([idx[labels[idx] == y][:max(1, int(round(int((labels[idx] == y).sum()) / 4)))]
                             for y in labels.unique()]) for idx in result]
    return result


def cluster(ds, matrix, ids, method, true_k):
    if method == "isodata":
        settings = search_isodata_thresholds(ds, matrix, ids, DATASETS[ds]["unit"])
        return run_isodata(matrix, _params(settings))[0]
    if method == "gmm_bic":
        return run_gmm_bic(matrix)[0]
    if method == "kmeans_true_k":
        return run_fixed_kmeans(matrix, true_k)[0]
    options = []
    for k in range(2, 9):
        prediction = (run_fixed_kmeans(matrix, k)[0] if method == "kmeans_sil" else
                      AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(matrix))
        options.append((silhouette_score(matrix, prediction), -k, prediction))
    return max(options, key=lambda pair: pair[:2])[2]


def trial(ds, data, scenario, repeat, device):
    train = data["train"]
    names = data["modality_names"]
    classes = NUM_CLASSES[ds]
    seed = 42 + repeat
    reuse = scenario == "baseline" and repeat == 0
    scarce = repeat % len(names) if scenario == "imbalance" else None
    clients, counts, truth, sample_ids = [], [], [], []
    for mid, name in enumerate(names):
        chunks = partition(train["labels"], 5 if mid == scarce else 10, seed + mid, scenario)
        assert len(set(torch.cat(chunks).tolist())) == sum(len(c) for c in chunks)
        if scenario != "quarter":
            assert sum(len(c) for c in chunks) == len(train["labels"])
        for idx in chunks:
            truth.append(mid)
            sample_ids.append(idx.tolist())
            y = train["labels"][idx]
            counts.append(torch.bincount(y, minlength=classes).tolist())
            clients.append(dict(client_id=f"client_{len(clients):03d}", labels=y, indices=idx, mid=mid,
                                encoder_type=data["modality_encoder_types"][mid],
                                input_shape=data["modality_input_shapes"][mid]))
    available = sum(min(row) > 0 for row in counts)
    ids = [c["client_id"] for c in clients]
    short = dict(dataset=ds, scenario=scenario, partition_seed=seed, encoder_seed=42+1000*repeat,
                 clients=len(ids), valid_clients=available, samples=sum(map(sum, counts)),
                 scarce=names[scarce] if scarce is not None else "", true_k=len(names))
    matrices, preparation = {}, {}
    if available == len(ids):
        if reuse:
            prev = json.loads((SOURCE / ds / "partition.json").read_text())
            assert sample_ids == [c["sample_indices"] for c in prev["clients"]]
            old_ids, matrix, _ = read_fingerprint_csv(SOURCE / ds / "fingerprint.csv")
            assert ids == old_ids
            matrices["pretrained"] = matrix
        for mode in ("statistics", "pretrained"):
            if mode in matrices:
                continue
            start = time.perf_counter()
            features = []
            for j, client in enumerate(clients):
                x = train["modalities"][client["mid"]][client["indices"]].float()
                if mode == "statistics":
                    z = torch.cat((x.mean(-1), x.std(-1, unbiased=False), x.square().mean(-1).sqrt(),
                                   x.diff(dim=-1).abs().mean(-1)), dim=1)
                    z = (z - z.mean(0)) / z.std(0, unbiased=False).clamp_min(1e-6)
                    vector = class_centroid_distance(z.numpy(), client["labels"].numpy(), classes) / np.sqrt(z.size(1))
                else:
                    payload = dict(client, samples=x)
                    encoder, log = pretrain_client_encoder(ds, payload, j+1000*repeat, device=device)
                    assert log["seed"] == short["encoder_seed"] + j
                    z, y = latent_table(encoder, payload, 64, device=device)
                    vector = class_centroid_distance(z, y, classes)
                features.append(vector)
            matrices[mode] = standardize_fingerprints(np.stack(features))[0]
            preparation[mode] = time.perf_counter() - start
    results = []
    for mode in ("pretrained", "statistics"):
        for algorithm in ALGORITHMS:
            row = dict(**short, representation=mode, algorithm=algorithm, status="missing_classes",
                       predicted_k=None, ari=None, nmi=None, prep_s=preparation.get(mode), cluster_s=None,
                       error="", assignment=None)
            if mode in matrices:
                start = time.perf_counter()
                try:
                    pred = cluster(ds, matrices[mode], ids, algorithm, len(names))
                    row.update(cluster_s=time.perf_counter()-start, status="ok", predicted_k=len(set(pred)),
                               assignment=pred.tolist(), ari=adjusted_rand_score(truth, pred),
                               nmi=normalized_mutual_info_score(truth, pred))
                except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                    row.update(status="cluster_error", error=str(exc), cluster_s=time.perf_counter()-start)
            results.append(row)
    return dict(config=short, counts=counts, truth=truth, samples=sample_ids, reused=reuse, results=results,
                fingerprints={key: x.tolist() for key, x in matrices.items()})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    folder = ROOT / "discovery_stress"
    rows = []
    for ds in DATA:
        data = torch.load(SOURCE / ds / "dataset.pt", map_location="cpu", weights_only=False, mmap=True)
        for scenario in SCENARIOS:
            for repeat in range(3):
                path = folder / ds / f"{scenario}_{42+repeat}.json"
                if not path.is_file():
                    export_json(path, trial(ds, data, scenario, repeat, args.device))
                record = json.loads(path.read_text())
                for row in record["results"]:
                    del row["assignment"]
                    rows.append(row)
                print(ds, scenario, repeat, record["config"]["valid_clients"], rows[-10]["ari"], flush=True)
    write_csv(folder / "trials.csv", rows)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
