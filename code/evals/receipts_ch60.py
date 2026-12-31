"""Compact views of raw Chapter 60 receipts; never recompute timings."""
import json
import sys
from pathlib import Path
part=sys.argv[1] if len(sys.argv)>1 else ''
# Read-only viewer. Default: the author's receipts; pass a second argument to view yours,
# e.g. `receipts_ch60.py training work/chapters/ch60`.
root=Path(sys.argv[2] if len(sys.argv)>2 else 'runs/60')
if part=='models':
    r=json.loads((root/'measurements.json').read_text())
    for k in ('machine','python','torch','threads','parameters','passed','total','prefix_delta','repeat_delta','cached_delta','layernorm_mean','layernorm_variance','finite_difference','analytic','gradient_error'):
        print(f'{k}: {r[k]}')
elif part=='training':
    print('seed initial_loss final_loss grad_min grad_max tokens/s')
    for r in json.loads((root/'training.json').read_text()):
        print(f"{r['seed']} {r['initial_loss']:.6f} {r['final_loss']:.9f} {r['grad_min']:.6f} {r['grad_max']:.6f} {r['tokens_per_second']:.2f}")
elif part=='latency':
    r=json.loads((root/'latency.json').read_text())
    for k in ('warmup','n','p50_ms','p95_ms','mean_ms','sd_ms','slo_ms'): print(f'{k}: {r[k]}')
else: raise SystemExit('choose models, training, latency')
