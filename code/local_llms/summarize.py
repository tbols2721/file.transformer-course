"""Recompute reference tables from retained responses; CPU only."""
from pathlib import Path
import json
import statistics
root=Path(__file__).resolve().parents[2]
print('| Deployment | Explanation | Code | Planning | Overall tok/s | Median TTFT s |')
print('|---|---:|---:|---:|---:|---:|')
for name in ['qwen','llama']:
    r=json.loads((root/f'runs/56/comparison/{name}.json').read_text())
    rows=r['runs']
    med=[statistics.median(x['delivered_tps'] for x in rows if x['prompt']==p) for p in ['explanation','code','planning']]
    overall=sum(x['completion_tokens'] for x in rows)/sum(x['elapsed_s'] for x in rows)
    ttft=statistics.median(x['ttft_s'] for x in rows)
    print(f'| {name} | '+ ' | '.join(f'{x:.2f}' for x in med)+f' | {overall:.2f} | {ttft:.3f} |')
    assert all(x['completion_tokens']==256 for x in rows)
print('\nGPU power telemetry (W; not wall power):')
for name in ['qwen','llama']:
    lines=(root/f'runs/56/{name}/power.csv').read_text().splitlines()[1:]
    values=[float(line.split(',')[1].split()[0]) for line in lines]
    print(f'{name}: samples={len(values)} mean={statistics.mean(values):.2f} min={min(values):.2f} max={max(values):.2f}')
