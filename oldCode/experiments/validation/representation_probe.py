"""Training-only local-vs-pooled representation compatibility diagnostic."""
import argparse
import json
from pathlib import Path
import statistics
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from MSL.partition.runtime import read_true_modality
from MSL.training.config import build_stage3_config
from MSL.training.data import load_stage3_artifacts


def split_indices(labels, seed=12345, per_class=16):
    rng = torch.Generator().manual_seed(seed)
    train, validation = [], []
    for label in labels.unique(sorted=True):
        ids = torch.where(labels.cpu() == label.cpu())[0]
        ids = ids[torch.randperm(len(ids), generator=rng)[:2 * per_class]]
        if len(ids) < 4:
            raise ValueError('too few training samples for internal split')
        half = len(ids) // 2
        train.append(ids[:half]); validation.append(ids[half:])
    return torch.cat(train), torch.cat(validation)


def fit_ridge(x, y, classes, penalty=.1):
    x = F.normalize(x.double(), dim=1)
    x = torch.cat([x, torch.ones(len(x), 1, dtype=x.dtype)], 1)
    targets = F.one_hot(y.long(), classes).double()
    return torch.linalg.solve(x.T @ x + penalty * torch.eye(x.shape[1], dtype=x.dtype), x.T @ targets)


def score(w, x, y):
    x = F.normalize(x.double(), dim=1)
    x = torch.cat([x, torch.ones(len(x), 1, dtype=x.dtype)], 1)
    return float(((x @ w).argmax(1) == y).float().mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', default='pamap2')
    p.add_argument('--unit', default='fold_08')
    p.add_argument('--device', default='cpu')
    p.add_argument('--output-root', default='results-validation/representation-v1')
    args = p.parse_args()
    out = Path(args.output_root) / args.dataset / f'{args.unit}.json'
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    cfg = build_stage3_config(dataset=args.dataset, unit=args.unit, clients_per_modality=10,
        scheduler='ours', discovery_method='isodata', requested_device=args.device)
    device = torch.device(args.device)
    artifacts = load_stage3_artifacts(cfg, device)
    truth = read_true_modality(Path(cfg.stage1_dir) / 'true-modality.csv')
    groups = {}
    for c in artifacts.clients:
        groups.setdefault(truth[c.client_id][1], []).append(c)
    reports = []
    for modality, clients in groups.items():
        # Fixed first three, no selection based on observed representation scores.
        features = []
        for c in sorted(clients, key=lambda x:x.client_id)[:3]:
            tr, va = split_indices(c.labels)
            c.encoder.eval()
            outputs = []
            with torch.no_grad():
                for indices in (tr, va):
                    chunks = []
                    for chunk in indices.split(32):
                        x = c.samples[chunk].to(device)
                        lengths = None if c.sequence_lengths is None else c.sequence_lengths[chunk].to(device)
                        chunks.append(c.encoder(x, lengths).cpu())
                    outputs.append(torch.cat(chunks))
            features.append((c.client_id, outputs[0], c.labels[tr].cpu(), outputs[1], c.labels[va].cpu()))
        pooled_x = torch.cat([a[1] for a in features]); pooled_y = torch.cat([a[2] for a in features])
        pooled_w = fit_ridge(pooled_x, pooled_y, artifacts.num_classes)
        local_ws = [fit_ridge(a[1], a[2], artifacts.num_classes) for a in features]
        rows = []
        for i, (cid, tx, ty, vx, vy) in enumerate(features):
            transfers = [score(w, vx, vy) for j, w in enumerate(local_ws) if j != i]
            rows.append({'client_id': cid, 'training_samples': len(tx), 'internal_validation_samples': len(vx),
                'local_accuracy': score(local_ws[i], vx, vy), 'pooled_accuracy': score(pooled_w, vx, vy),
                'other_client_classifier_accuracy': statistics.mean(transfers)})
        reports.append({'modality': modality, 'clients': rows,
            'mean_local_accuracy': statistics.mean(r['local_accuracy'] for r in rows),
            'mean_pooled_accuracy': statistics.mean(r['pooled_accuracy'] for r in rows),
            'mean_cross_client_accuracy': statistics.mean(r['other_client_classifier_accuracy'] for r in rows)})
        print(modality, reports[-1], flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'dataset': args.dataset, 'unit': args.unit,
        'source': 'Stage2 frozen neural encoders; only local training samples',
        'outer_test_used': False, 'clients_per_modality': 3, 'per_class_cap_per_split': 16,
        'split_seed': 12345, 'ridge_penalty': .1, 'normalization': 'per_sample_l2',
        'limitation': 'ridge-head holdout only: frozen encoders already pretrained on these local training samples; not unbiased encoder validation or cross-subject final accuracy; pooling has more samples',
        'rows': reports}, indent=2))


if __name__ == '__main__':
    main()
