"""Fresh-process evaluation-interleaving audit of the actual neural SL stack."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from MSL.models.encoders import create_encoder
from MSL.training.binding import WeakBatch
from MSL.training.data import ClientState, seed_all
from MSL.training.evaluation import preserve_rng_state
from MSL.training.models import Stage3Server
from MSL.training.split_learning import split_learning_step
from evaluation_rng import preserve_rng_if_changed


def digest(model):
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    p.add_argument('--interleave', action='store_true')
    p.add_argument('--action', choices=('forward', 'empty'), default='forward')
    p.add_argument('--rng', choices=('original', 'conditional'), default='original')
    p.add_argument('--output-root', default='results-validation/evaluation-state-v1')
    args = p.parse_args()
    suffix = '' if args.action == 'forward' and args.rng == 'original' else f'_{args.action}_{args.rng}'
    out = Path(args.output_root) / f"{args.device}_{'eval' if args.interleave else 'noeval'}{suffix}.json"
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    seed_all(8123)
    device = torch.device(args.device)
    encoder = create_encoder('pamap2', 'time_series', [9, 200]).to(device)
    server = Stage3Server('group_attention', 12, .2, fingerprint_dim=2).to(device)
    x = torch.randn(8, 9, 200, device=device)
    y = torch.arange(8, device=device) % 12
    client = ClientState('c0', x, y, 'time_series', [9, 200], encoder,
        torch.optim.AdamW(encoder.parameters(), lr=1e-4))
    opt = torch.optim.AdamW(server.parameters(), lr=1e-4)
    mask = torch.ones(8, 1, dtype=torch.bool, device=device)
    groups = torch.zeros(1, dtype=torch.long, device=device)
    protos = torch.zeros(1, 2, device=device)
    weak = WeakBatch(['c0'], list(range(8)), {i: 1 for i in range(8)}, [x], y, [None], mask)
    initial = {'encoder': digest(encoder), 'server': digest(server)}
    losses = []
    eval_hashes_unchanged = True
    for step in range(1, 16):
        encoder.train(); server.train()
        r = split_learning_step(server, opt, {'c0': client}, weak, None, 5., groups, protos)
        losses.append(r.loss)
        if args.interleave and step in (5, 10):
            before = (digest(encoder), digest(server))
            cpu_rng = torch.get_rng_state().clone()
            cuda_rng = torch.cuda.get_rng_state_all() if device.type == 'cuda' else []
            guard = preserve_rng_state if args.rng == 'original' else preserve_rng_if_changed
            with guard(), torch.no_grad():
                encoder.eval(); server.eval()
                if args.action == 'forward':
                    server(encoder(x).unsqueeze(1), mask, groups, protos)
            encoder.train(); server.train()
            assert torch.equal(cpu_rng, torch.get_rng_state())
            if cuda_rng:
                assert all(torch.equal(a, b) for a, b in zip(cuda_rng, torch.cuda.get_rng_state_all()))
            eval_hashes_unchanged &= before == (digest(encoder), digest(server))
    result = {'device': args.device, 'interleave': args.interleave, 'initial': initial,
        'action': args.action, 'rng': args.rng,
        'losses': losses, 'final_encoder': digest(encoder), 'final_server': digest(server),
        'eval_state_dict_unchanged': eval_hashes_unchanged,
        'scope': 'synthetic_training_batch_real_neural_architecture_fresh_process_not_accuracy_experiment'}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
