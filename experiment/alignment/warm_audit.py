"""Check whether CPU replay changes the CREMA-D discovery or reference choice."""
import os

import torch

from experiment.alignment.budget_prepare import ALIGNED, ROOT as PRIOR, discover, class_centroid_distance
from experiment.alignment.prepare import load_panel
from experiment.alignment.reference_train import choose, distances
from experiment.alignment.warm_prepare import ROOT, first_epoch, fresh, pre
from experiment.order.train import PANELS, read, require
from msl.datasets.pipeline import reconstruct_clients
from msl.protocol import NUM_CLASSES
from msl.run import write_json


def audit(fold):
    ds = "cremad"
    rel = ROOT / ds / f"fold_{fold}"
    prior = PRIOR / ds / f"fold_{fold}"
    panel = ALIGNED / ds / f"fold_{fold}" / "preparation" / ds
    verified, _ = load_panel(ALIGNED / ds / f"fold_{fold}", ds, fold)
    data = torch.load(panel/"dataset.pt", map_location="cpu", mmap=True, weights_only=False)
    clients = reconstruct_clients(read(panel/"partition.json"), data)
    ids, features = [], []
    for i, client in enumerate(clients):
        pair = i, client
        encoder = fresh(ds, pair, "cpu").encoder
        encoder.load_state_dict(first_epoch(ds, pair, "cpu"))
        x, y = pre.latent_table(encoder, client, pre.PRETRAIN_CONFIGS[ds].batch_size, "cpu")
        features.append(class_centroid_distance(x, y, NUM_CLASSES[ds]))
        ids.append(client["client_id"])
    groups = read(prior/"ready.json")["results"]["1"]["groups"]
    require(verified == groups, rel)
    result = discover(ds, ids, features, rel/"audit", groups)
    require(result["same"], rel)
    for name, path in (("cpu", rel/"audit"), ("cuda", prior/"local_1")):
        d = distances(path/ds/"fingerprint.csv", groups)
        result[name] = choose(groups, ds, fold, 101, "centroid", d, {})
    write_json(rel/"audit/result.json", result)
    print(fold, result["ari"], result["cpu"], result["cuda"], flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    for fold in range(PANELS["cremad"]):
        audit(fold)
