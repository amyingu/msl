"""Wait for the known pilot process, then run non-overlapping CUDA audits."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--wait-pid', type=int, required=True)
    args = p.parse_args()
    proc = Path('/proc') / str(args.wait_pid) / 'cmdline'
    print(f'waiting for pilot pid={args.wait_pid}', flush=True)
    while proc.exists():
        try:
            command = proc.read_bytes().replace(b'\0', b' ')
        except FileNotFoundError:
            break
        if b'run_full_framework_pilot.py' not in command:
            break
        time.sleep(5)
    completed = list(Path('results-validation/full-framework-v2').glob('*/*/B*/seed_*/*/metrics_final.json'))
    if len(completed) != 16:
        raise RuntimeError(f'pilot exited without 16 results: {len(completed)}; do not restart automatically')
    for f in completed:
        d = json.loads(f.read_text())
        if not (d['completed'] and d['round'] == d['updates'] == 200):
            raise RuntimeError(f'incomplete pilot: {f}')
    root = Path('results-validation/evaluation-state-v1')
    for subroot, interleave in ((root, False), (root / 'repeat', False), (root, True)):
        out = subroot / ('cuda_eval.json' if interleave else 'cuda_noeval.json')
        if out.exists():
            raise FileExistsError(out)
        command = [sys.executable, 'experiments/validation/evaluation_state_probe.py', '--device', 'cuda',
                   '--output-root', str(subroot)]
        if interleave:
            command.append('--interleave')
        subprocess.run(command, check=True)
    plain = json.loads((root / 'cuda_noeval.json').read_text())
    repeat = json.loads((root / 'repeat/cuda_noeval.json').read_text())
    evaluated = json.loads((root / 'cuda_eval.json').read_text())
    if not plain['initial'] == repeat['initial'] == evaluated['initial']:
        raise RuntimeError('initial states differ; comparison invalid')
    summary = {'baseline_repeat_max_loss_difference': max(abs(a-b) for a,b in zip(plain['losses'],repeat['losses'])),
        'eval_interleave_max_loss_difference': max(abs(a-b) for a,b in zip(plain['losses'],evaluated['losses'])),
        'baseline_repeat_final_states_equal': all(plain[k] == repeat[k] for k in ('final_encoder','final_server')),
        'eval_final_states_equal': all(plain[k] == evaluated[k] for k in ('final_encoder','final_server')),
        'eval_state_dict_unchanged': evaluated['eval_state_dict_unchanged']}
    (root / 'cuda_comparison.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    subprocess.run([sys.executable, 'experiments/validation/summarize_probe.py',
        '--output-root', 'results-validation/full-framework-v2'], check=True)


if __name__ == '__main__':
    main()
