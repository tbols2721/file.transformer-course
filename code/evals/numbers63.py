"""All worked statistical arithmetic used in Chapter 63, from recorded or explicit toy data."""
import argparse
import json
import math
from pathlib import Path
import sys
import numpy as np
from claims63 import adjust, mcnemar, sign_test, paired_bootstrap, beta_win
ROOT=Path(__file__).resolve().parents[2]
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--factorial',type=Path,default=ROOT/'work/chapters/ch63/factorial',
                help='factorial run to read (default: your run; the author reference is runs/63/factorial)')
F=ap.parse_args().factorial
if not (F/'summary.json').is_file():
    sys.exit(f'{F}/summary.json not found: run the §63.3 factorial first, or pass --factorial runs/63/factorial to replay the reference')
s=json.loads((F/'summary.json').read_text())
rows=[json.loads(x) for x in (F/'cells.jsonl').read_text().splitlines()]
a=np.array(s['cells_mean'])
print('FACTORIAL measured CPU; NLL lower is better')
for w in range(2):
    for t in range(2):
        own=np.mean([r['own_objective'] for r in rows if r['warmup']==w and r['smoothing']==t])
        print(f'W={w} S={t} hard_NLL={a[w,t]:6f} own_objective={own:.6f}')
print(f'smoothing_without_warmup={a[0,1]-a[0,0]:.6f}')
print(f'smoothing_with_warmup={a[1,1]-a[1,0]:.6f}')
print(f'wrong_diagonal_attribution={a[1,1]-a[0,0]:.6f}')
print(f'tokens_total={32*s["tokens_per_cell"]} proxy_per_cell={6*s["params"]*s["tokens_per_cell"]}')
for name,c in s['contrasts'].items():
    d=np.array(c['values']); sd=d.std(ddof=1)
    print(f'{name}: mean={d.mean():.6f} SD={sd:.6f} SE={sd/math.sqrt(len(d)):.6f} dz={d.mean()/sd:.6f} CI=[{c["ci"]["low"]:.6f},{c["ci"]["high"]:.6f}] p={c["test"]["p"]:.7f}')
print('corrections='+json.dumps(s['adjusted']))
print('interaction_sign_p=2*(1+8+28)/256='+str(2*(1+8+28)/256))
print('warmup_sign_p=2/256='+str(2/256))
print('Bayesian interaction sign probability='+json.dumps(s['contrasts']['interaction']['bayes']))
# Designed teaching data; not represented as model outcomes.
A=[1]*10+[0]*8+[1]*2
B=[1]*10+[1]*8+[0]*2
print('TOY independent 20-item classification fixture (not a benchmark run)')
print('McNemar='+json.dumps(mcnemar(A,B)))
print('bootstrap='+json.dumps(paired_bootstrap(A,B)))
print(f'A={np.mean(A):.2f} B={np.mean(B):.2f} relative_error_reduction={(np.mean(B)-np.mean(A))/(1-np.mean(A)):.2f}')
print('toy_multiple='+json.dumps(adjust([.01,.04,.03])))
print(f'false_positive_any_20_independent={1-.95**20:.6f}')
print(f'NLL_threshold=.01 perplexity_ratio={math.exp(.01):.6f}')
print(f'BLEU_difference={28.4-26.36:.2f} MMLU_pp={67.6-60.:.1f} model_card_MMLU_pp={63.4-49.3:.1f}')
print(f'chinchilla_proxy={6*70e9*1.4e12:.3g} gopher_proxy={6*280e9*300e9:.3g}')
print(f'Elo_100_point_win_probability={1/(1+10**(-100/400)):.6f}')
print('real_token_McNemar_DEMONSTRATION_NOT_VALID_INDEPENDENT_ITEMS='+json.dumps(mcnemar(rows[0]['correct'],rows[1]['correct'])))
print(f'max_cell_seconds={max(r["seconds"] for r in rows):.3f} total_training_loop_seconds={s["total_seconds"]:.3f}')
