"""Paired softmax harness; local feasibility example, not an upstream patch benchmark."""
import argparse
import json
import platform
import statistics
import subprocess
import time
from pathlib import Path


def benchmark(device='cpu', rows=256, cols=512, pairs=9, repeats=20):
    import torch
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    torch.manual_seed(0)
    x = torch.randn(rows, cols, device=device)  # (rows, cols)

    def baseline():
        z = x - x.max(dim=-1, keepdim=True).values  # (rows, cols)
        e = z.exp()  # (rows, cols)
        return e / e.sum(dim=-1, keepdim=True)  # (rows, cols)

    def candidate():
        return torch.softmax(x, dim=-1)  # (rows, cols)

    ref = torch.softmax(x.double(), dim=-1)  # (rows, cols)
    errors = {}
    for name, fn in [('baseline', baseline), ('candidate', candidate)]:
        y = fn()  # (rows, cols)
        torch.testing.assert_close(y.double(), ref, atol=1e-7, rtol=1e-5)
        errors[name] = float((y.double() - ref).abs().max())
        for _ in range(5):
            fn()

    def sync():
        if device == 'cuda':
            torch.cuda.synchronize()

    def timed(fn):
        sync()
        start = time.perf_counter_ns()
        for _ in range(repeats):
            fn()
        sync()
        return (time.perf_counter_ns() - start) / repeats / 1e6

    samples = []
    for pair in range(pairs):
        row = {}
        order = [('baseline', baseline), ('candidate', candidate)]
        if pair % 2:
            order.reverse()
        for name, fn in order:
            row[name + '_ms'] = timed(fn)
        row['speedup'] = row['baseline_ms'] / row['candidate_ms']
        samples.append(row)
    try:
        sha = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    except subprocess.CalledProcessError:
        sha = 'unknown'
    return {'purpose': 'local harness demonstration, not upstream performance evidence',
            'device': device, 'hardware': platform.machine() if device == 'cpu' else torch.cuda.get_device_name(),
            'torch': torch.__version__, 'torch_git': torch.version.git_version, 'repo_sha': sha,
            'threads': torch.get_num_threads(), 'seed': 0, 'shape': [rows, cols], 'dtype': 'float32',
            'pairs': pairs, 'repeats': repeats, 'warmups': 5, 'max_abs_error': errors,
            'baseline_median_ms': statistics.median(x['baseline_ms'] for x in samples),
            'candidate_median_ms': statistics.median(x['candidate_ms'] for x in samples),
            'paired_speedup_median': statistics.median(x['speedup'] for x in samples), 'samples': samples}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--rows', type=int, default=256)
    p.add_argument('--cols', type=int, default=512)
    p.add_argument('--pairs', type=int, default=9)
    p.add_argument('--repeats', type=int, default=20)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if min(a.rows, a.cols, a.pairs, a.repeats) < 1:
        p.error('dimensions and repetition counts must be positive')
    result = benchmark(a.device, a.rows, a.cols, a.pairs, a.repeats)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2) + '\n')
    print(f"device={result['device']} shape={result['shape']} threads={result['threads']}")
    for key in ['baseline_median_ms', 'candidate_median_ms', 'paired_speedup_median']:
        print(f'{key}={result[key]:.6f}')
    print('correctness=PASS')


if __name__ == '__main__':
    main()
