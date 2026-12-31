"""CPU evidence ablation and interview arithmetic; no hiring-score model."""
from __future__ import annotations
import argparse
import hashlib
import json
import platform
from pathlib import Path
import sys
import numpy as np

FIELDS = ('question', 'method', 'seeds', 'command', 'environment', 'limitations',
          'contribution', 'source_sha256', 'result_sha256')

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def audit(card, source, results):
    """Presence checks plus hash consistency; does not judge scientific merit."""
    checks = {key: bool(card.get(key)) for key in FIELDS}
    checks['source_sha256'] = card.get('source_sha256') == digest(source)
    checks['result_sha256'] = card.get('result_sha256') == digest(results)
    return checks

def attention(seed, tile=7):
    rng = np.random.default_rng(seed)
    q, k, v = (rng.normal(size=(23, 8)) for _ in range(3))  # each (T, D)
    scores = q @ k.T / np.sqrt(8)  # (T, T)
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))  # (T, T)
    dense = weights @ v / weights.sum(axis=1, keepdims=True)  # (T, D)
    m = np.full((23, 1), -np.inf)  # (T, 1)
    z = np.zeros((23, 1))  # (T, 1)
    u = np.zeros((23, 8))  # (T, D)
    for start in range(0, 23, tile):
        s = q @ k[start:start + tile].T / np.sqrt(8)  # (T, tile)
        new_m = np.maximum(m, s.max(axis=1, keepdims=True))  # (T, 1)
        rescale = np.exp(m - new_m)  # (T, 1)
        p = np.exp(s - new_m)  # (T, tile)
        u = rescale * u + p @ v[start:start + tile]  # (T, D)
        z = rescale * z + p.sum(axis=1, keepdims=True)  # (T, 1)
        m = new_m  # (T, 1)
    return float(np.max(np.abs(dense - u / z)))

def experiment(out):
    out.mkdir(parents=True, exist_ok=False)
    rows = [{'seed': seed, 'max_abs_error': attention(seed)} for seed in (0, 1, 2)]
    result = out / 'results.json'
    result.write_text(json.dumps(rows, indent=2) + '\n')
    source = Path(__file__).resolve()
    card = dict(question='Does online tiled attention match dense attention here?',
                method='NumPy float64; T=23 D=8; tile=7; unmasked; no dropout',
                seeds=[0, 1, 2], command=f'OMP_NUM_THREADS=4 .venv/bin/python code/research/ch53_evidence.py experiment --out {out}',
                environment={'python': platform.python_version(), 'numpy': np.__version__, 'machine': platform.machine()},
                limitations='Forward correctness only; no GPU speed, memory, gradient, or hiring claim.',
                contribution='Tutorial implementation by Codex; reader must state their own changes.',
                source_sha256=digest(source), result_sha256=digest(result))
    sparse = {key: card[key] for key in ('question', 'method', 'contribution')}
    tampered = dict(card, result_sha256='0' * 64)
    lines = ['seed max_abs_error'] + [f"{r['seed']} {r['max_abs_error']:.3e}" for r in rows]
    lines += ['packet checks_passed/total missing_or_inconsistent']
    for name, packet in [('abridged', sparse), ('complete', card), ('tampered', tampered)]:
        checks = audit(packet, source, result)
        missing = ','.join(k for k, ok in checks.items() if not ok) or '-'
        lines.append(f'{name} {sum(checks.values())}/{len(checks)} {missing}')
        (out / f'{name}.json').write_text(json.dumps(packet, indent=2) + '\n')
    lines.append('Scope: evidence completeness and hash consistency, not hiring probability.')
    output = '\n'.join(lines) + '\n'
    (out / 'stdout.txt').write_text(output)
    print(output, end='')

def numbers():
    print('Illustrative design assumptions; decimal GB; not hardware measurements.')
    print(f'7B bf16 weights GB: {7e9 * 2 / 1e9:.1f}')
    print(f'7B specified Adam state budget GB: {7e9 * (2+2+4+4+4) / 1e9:.1f}')
    print(f'7B at 140B tokens training FLOPs (6ND): {6 * 7e9 * 140e9:.2e}')
    print(f'70B bf16 weights GB: {70e9 * 2 / 1e9:.1f}')
    print(f'70B ideal 4-bit weights GB: {70e9 * .5 / 1e9:.1f}')
    print(f'KV bytes/token (80 layers, 8 KV heads, d=128, bf16): {2*80*8*128*2:,}')
    print(f'KV GB for 32 requests x 4096 tokens: {2*80*8*128*2*32*4096 / 1e9:.2f}')
    print(f'Concurrent decoders for 1000 output tok/s at 25 tok/s each: {1000/25:.0f}')
    print(f'Paired eval accuracy A/B: {80/100:.0%}/{84/100:.0%}; net gain: {(84-80)/100:.0%}')
    print('Paired discordant counts: B-only=12, A-only=8; both-correct=72, neither=8')
    print('Ten-minute talk segments: 1+2+3+2+1+1 = 10 minutes')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    p = sub.add_parser('experiment', help='Create fresh evidence packets and run CPU attention check')
    p.add_argument('--out', type=Path, required=True)
    sub.add_parser('numbers', help='Print illustrative interview arithmetic')
    args = parser.parse_args()
    if args.action == 'experiment':
        experiment(args.out)
    else:
        numbers()

if __name__ == '__main__':
    main()
