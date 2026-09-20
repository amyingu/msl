"""Frozen 200-round cleaning ablation, isolated artifacts and fresh processes."""
import argparse
from contextlib import contextmanager
import copy
import hashlib
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from MSL.discovery import stage2
from MSL.discovery.pretrain import pretrain_client_encoder
from MSL.partition.datasets.mhealth import _normalize_from_train
from MSL.partition.runtime import dataset_for_partition, read_true_modality, reconstruct_test_payload
from MSL.preprocessing.pamap2 import cache_root, protocol_dir, read_subject_file, PAMAP2_ACTIVITY_IDS
from MSL.training.config import build_stage3_config
from MSL.training.data import load_stage3_artifacts
from MSL.training.models import Stage3Server
from pamap2_cleaning import RECIPE, clean_subject
import scheduling_probe as probe

UNIT = 'fold_08'
BASE = Path('results-validation/full-framework-rngfixed-v3')
ROOT = Path('results-validation/pamap2-cleaning-v1')
PARTITION_REL = Path('partition/pamap2/clients_per_modality_10') / UNIT


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')


def prepare(root):
    artifact_root = root / 'artifacts'
    if artifact_root.exists():
        raise FileExistsError(f'refusing to overwrite: {artifact_root}')
    artifact_root.mkdir(parents=True)
    raw_root = Path('local/datasets/PAMAP2')
    subjects, summaries = {}, []
    for sid in range(101, 109):
        source = protocol_dir(raw_root) / f'subject{sid}.dat'
        cleaned = clean_subject(read_subject_file(source))
        original = torch.load(cache_root(raw_root) / f'subject{sid}.pt', map_location='cpu', weights_only=False)
        assert torch.equal(cleaned.pop('original_labels'), original['labels']), sid
        cleaned['source_metadata'] = original['metadata']
        torch.save(cleaned, artifact_root / f'subject{sid}.pt')
        subjects[sid] = cleaned
        summaries.append({'subject': sid, 'original_windows': len(original['labels']),
                          'clean_windows': len(cleaned['labels']), **cleaned['rejected']})
        print(summaries[-1], flush=True)

    def split(ids):
        offsets, original_keep, offset = [], [], 0
        for sid in ids:
            offsets.extend([sid] * len(subjects[sid]['labels']))
            original_keep.append(subjects[sid]['original_indices'] + offset)
            offset += next(r['original_windows'] for r in summaries if r['subject'] == sid)
        original_labels = torch.cat([subjects[s]['labels'] for s in ids])
        mapping = {label: index for index, label in enumerate(PAMAP2_ACTIVITY_IDS)}
        return {'modalities': [torch.cat([subjects[s]['modalities'][i] for s in ids]) for i in range(3)],
                'labels': torch.tensor([mapping[int(y)] for y in original_labels]),
                'subject_ids': torch.tensor(offsets), 'original_indices': torch.cat(original_keep)}

    train, test = _normalize_from_train(split(range(101, 108)), split([108]))
    dataset = {'train': train, 'test': test, 'modality_names': ['acc', 'gyro', 'mag'],
               'modality_input_shapes': [[9, 200]] * 3}
    torch.save(dataset, artifact_root / 'dataset.pt')
    original_partition = Path('results') / PARTITION_REL
    manifest = json.loads((original_partition / 'partition.json').read_text())
    original_to_clean = {int(old): new for new, old in enumerate(train['original_indices'])}
    for client in manifest['clients']:
        client['sample_indices'] = [original_to_clean[i] for i in client['sample_indices'] if i in original_to_clean]
        labels = train['labels'][client['sample_indices']]
        if set(labels.tolist()) != set(range(12)):
            raise ValueError(f"clean client lacks classes: {client['client_id']}")
    manifest['audit_cleaning_recipe'] = RECIPE
    out_partition = artifact_root / PARTITION_REL
    write_json(out_partition / 'partition.json', manifest)
    shutil.copyfile(original_partition / 'true-modality.csv', out_partition / 'true-modality.csv')
    protocol = {'recipe': RECIPE, 'unit': UNIT, 'seed': 101, 'budget': 3,
                'conditions': list(probe.CONDITIONS), 'subjects': summaries,
                'stage2': 'same_existing_5_epoch_recipe_all_30_clients_retrained',
                'stage3': '200_rounds_one_update_per_round_eval_every20',
                'common_test_original_indices': test['original_indices'].tolist(),
                'original_partition_sha256': hashlib.sha256((original_partition / 'partition.json').read_bytes()).hexdigest(),
                'scope': 'single_fold_seed_pilot_not_confirmatory_not_test_tuned'}
    write_json(root / 'experiment.json', protocol)
    pretraining = []

    def logged_pretrain(*args, **kwargs):
        encoder, summary = pretrain_client_encoder(*args, **kwargs)
        pretraining.append(summary)
        write_json(root / 'pretrain.json', pretraining)
        print(f"pretrained {summary['client_id']}: loss={summary['loss']:.5f}", flush=True)
        return encoder, summary

    with clean_runtime(root), patch.object(stage2, 'pretrain_client_encoder', logged_pretrain):
        stage2.build_fingerprints('pamap2', 10, UNIT, artifact_root)
        stage2.discover('pamap2', 10, UNIT, 'isodata', artifact_root)
    write_json(root / 'prepared.json', {'complete': True, 'clients': len(pretraining), 'recipe': RECIPE})


@contextmanager
def clean_runtime(root):
    dataset = torch.load(root / 'artifacts/dataset.pt', map_location='cpu', weights_only=False)

    def load(manifest, project_root):
        if manifest.get('audit_cleaning_recipe') != RECIPE or manifest['unit'] != UNIT:
            raise ValueError('refusing to substitute a different data protocol')
        return dataset

    with patch('MSL.partition.runtime.dataset_for_partition', load):
        yield


def config(root, output_root):
    return build_stage3_config(dataset='pamap2', unit=UNIT, clients_per_modality=10,
        scheduler='ours', discovery_method='isodata', clients_per_round=3,
        seed=101, global_rounds=200, eval_every=20, results_root=root,
        output_root=output_root, requested_device='cuda', resolved_device='cuda')


def train(root, condition):
    if not (root / 'prepared.json').exists():
        raise FileNotFoundError('clean preprocessing/pretraining has not completed')
    args = SimpleNamespace(dataset='pamap2', unit=UNIT, budget=3, seed=101,
        rounds=200, eval_every=20, device='cuda', output_root=str(root / 'training'),
        fusion_groups='matched', eval_rng='conditional')
    cfg = config(root / 'artifacts', root / 'training')
    with clean_runtime(root), patch.object(probe, 'build_stage3_config', return_value=cfg):
        probe.run(args, condition, protocol_extra={'recipe': RECIPE, 'experiment_manifest': str(root / 'experiment.json')})


def evaluate_original_on_common(root):
    """No training: old checkpoints on exactly the retained original test IDs."""
    out = root / 'original_on_common_test.json'
    if out.exists():
        raise FileExistsError(out)
    device = torch.device('cuda')
    cfg = config('results', BASE)
    artifacts = load_stage3_artifacts(cfg, device)
    clients = {c.client_id: c for c in artifacts.clients}
    truth = read_true_modality(Path(cfg.stage1_dir) / 'true-modality.csv')
    test = reconstruct_test_payload(cfg.stage1_dir, Path.cwd())
    keep = torch.tensor(json.loads((root / 'experiment.json').read_text())['common_test_original_indices'])
    test['label'] = test['label'][keep]
    test['modalities'] = {name: values[keep] for name, values in test['modalities'].items()}
    rows = []
    for condition in probe.CONDITIONS:
        run = BASE / 'pamap2' / UNIT / 'B3/seed_101' / condition
        checkpoint = torch.load(run / 'checkpoint_final.pt', map_location=device, weights_only=False)
        protocol = checkpoint['protocol']
        server = Stage3Server(cfg.fusion, 12, cfg.dropout, fingerprint_dim=artifacts.fingerprint_dim).to(device)
        server.load_state_dict(checkpoint['server'])
        for cid, state in checkpoint['clients'].items():
            clients[cid].encoder.load_state_dict(state)
        scheduler, groups, prototypes = probe.fusion_context('matched', condition, truth,
            artifacts.clients, artifacts.standardized_fingerprints)
        metrics = []
        with patch('MSL.training.client_token_evaluation.preserve_rng_state', probe.preserve_rng_if_changed):
            for panel in protocol['panels']:
                metrics.append(probe.evaluate_client_token_panel(server=server, clients_by_id=clients,
                    panel_client_ids=panel, true_modality=truth, scheduler_name=scheduler,
                    static_groups=groups, static_prototypes=prototypes,
                    fingerprint_dim=artifacts.fingerprint_dim, test_payload=test,
                    batch_size=64, device=device))
        final = {key: statistics.mean(m[key] for m in metrics) for key in ('accuracy', 'macro_f1', 'weighted_f1')}
        rows.append({'condition': condition, 'num_test_samples': len(keep), 'metrics': final,
                     'panels': metrics, 'checkpoint': str(run / 'checkpoint_final.pt')})
        print('original common test', condition, final, flush=True)
    write_json(out, rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=['all', 'prepare', 'train', 'evaluate'], default='all')
    parser.add_argument('--condition', choices=probe.CONDITIONS)
    parser.add_argument('--output-root', type=Path, default=ROOT)
    args = parser.parse_args()
    root = args.output_root
    if not root.resolve().is_relative_to(Path('results-validation').resolve()) or root.resolve() == Path('results-validation').resolve():
        parser.error('output must be a dedicated child of results-validation')
    torch.set_num_threads(4)
    if args.phase == 'prepare':
        prepare(root)
    elif args.phase == 'train':
        if args.condition is None:
            parser.error('--condition required for train')
        train(root, args.condition)
    elif args.phase == 'evaluate':
        evaluate_original_on_common(root)
    else:
        if root.exists() and any(root.iterdir()):
            raise FileExistsError(f'refusing to overwrite: {root}')
        (root / 'logs').mkdir(parents=True)
        jobs = [('prepare', None)] + [('train', c) for c in probe.CONDITIONS] + [('evaluate', None)]
        for phase, condition in jobs:
            command = [sys.executable, __file__, '--phase', phase, '--output-root', str(root)]
            if condition is not None:
                command += ['--condition', condition]
            log = root / 'logs' / f'{phase}_{condition or "all"}.log'
            print(f'start {phase} {condition}: {log}', flush=True)
            with log.open('w') as f:
                subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, check=True)
        subprocess.run([sys.executable, 'experiments/validation/summarize_probe.py',
                        '--output-root', str(root / 'training')], check=True)
        print('cleaning pilot complete; compare only common-test IDs across recipes', flush=True)


if __name__ == '__main__':
    main()
