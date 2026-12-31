"""Reproduce numerical examples, model invariants and local variance.

Prints the JSON and saves it to --out (default work/chapters/ch60/measurements.json;
--out runs/60/measurements.json reproduces the reference location).
"""
import argparse
import json
import math
import platform
import sys
from pathlib import Path
import torch
from tests_examples.support import tiny, CODE
from transformer import scaled_dot_product_attention as attention, make_causal_mask
from eval.bootstrap_ci import wilson_ci


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=root/'work/chapters/ch60/measurements.json')
    cli = parser.parse_args()
    if cli.out.resolve().is_relative_to(root/'runs'):
        parser.error('--out must not be under runs/ (author evidence)')
    torch.manual_seed(0)
    x = torch.tensor([[1.,2.,3.,4.]],dtype=torch.float64)  # (B,D)
    norm = torch.nn.LayerNorm(4,elementwise_affine=False)
    y = norm(x)  # (B,D)
    m = tiny().eval()
    ids = torch.tensor([[1,2,3,4,5]])  # (B,T)
    with torch.no_grad():
        out = m(ids)  # (B,T,V)
        weights = m.blocks[0].attn.attn_weights.clone()
        cache = m.new_cache()
        joined = torch.cat([m(ids[:,:2],cache),m(ids[:,2:],cache)],dim=1)
        changed = ids.clone()
        changed[:,3:] = 7
        prefix_delta = float((m(changed)[:,:3]-out[:,:3]).abs().max())
        repeat_delta = float((tiny().eval()(ids)-out).abs().max())
    checks = {'shape':list(out.shape)==[1,5,16], 'dtype':out.dtype==torch.float32,
              'device':out.device.type=='cpu', 'finite':bool(torch.isfinite(out).all()),
              'tied':m.head.weight is m.embed.weight,'count':m.num_params()==2608,
              'causal':prefix_delta==0,'cached':bool(torch.allclose(out,joined,atol=1e-6,rtol=1e-5)),
              'repeat':repeat_delta==0,'probability':bool(torch.allclose(weights.sum(-1),torch.ones_like(weights.sum(-1))))}
    torch.manual_seed(0)
    args = tuple(torch.randn(1,1,3,2,dtype=torch.float64,requires_grad=True) for _ in range(3))
    q,k,v = args
    scalar = attention(q,k,v)[0].sum()
    analytic = float(torch.autograd.grad(scalar,q)[0].flatten()[0])
    plus,minus = q.detach().clone(),q.detach().clone()
    plus.flatten()[0] += 1e-6
    minus.flatten()[0] -= 1e-6
    numeric = float(((attention(plus,k,v)[0].sum()-attention(minus,k,v)[0].sum())/2e-6).detach())
    sample_ms = sorted([10,11,12,13,14,15,16,17,18,30])
    nearest = lambda probability: sample_ms[math.ceil(probability*len(sample_ms))-1]
    results = dict(machine=platform.machine(),python=platform.python_version(),torch=torch.__version__,
        threads=torch.get_num_threads(),parameters=m.num_params(), invariants=checks,
        passed=sum(checks.values()),total=len(checks),prefix_delta=prefix_delta,repeat_delta=repeat_delta,
        cached_delta=float((out-joined).abs().max()),layernorm_mean=float(y.mean()),
        layernorm_variance=float(y.var(unbiased=False)),input_variance=float(x.var(unbiased=False)),
        finite_difference=numeric,analytic=analytic,gradient_error=abs(numeric-analytic),
        uniform_loss=math.log(16),tolerance_example=1e-6+1e-5*.2,
        flake_family_probability=1-.99**100,zero_failures_wilson=wilson_ci(0,30),
        nearest_rank_example={'sorted_ms':sample_ms, 'p50':nearest(.5),'p95':nearest(.95)},
        legal_random_windows=(9-3)+(7-3),sequential_windows=(9-1)//3+(7-1)//3)
    text = json.dumps(results,indent=2)
    cli.out.parent.mkdir(parents=True, exist_ok=True)
    cli.out.write_text(text+'\n')  # saved before the assert, so a failing run keeps its evidence
    assert all(checks.values()),results
    print(text)

if __name__ == '__main__': main()
