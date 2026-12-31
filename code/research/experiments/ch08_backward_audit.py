"""Extend the chapter's own backward tests with a deliberately wrong derivative."""
import math
import sys
import torch
from rt1_common import ROOT, load, main as cli
SOURCES = ['code/test_transformer.py','code/transformer.py']

def run(smoke=False):
    """Three seeded float64 probes and a missing-scale negative control."""
    sys.path.insert(0,str(ROOT/'code'))
    try:
        tests = load(SOURCES[0])
    finally:
        sys.path.pop(0)
    rows=[]
    for seed in (0,1,2):
        torch.manual_seed(seed)
        tests.test_attention_backward_formulas()
        tests.test_softmax_jacobian()
        q,k,v = [torch.randn(5,8,dtype=torch.float64,requires_grad=True) for _ in range(3)]  # (T,D)
        out,a = tests.scaled_dot_product_attention(q,k,v)
        upstream = torch.randn_like(out)
        out.backward(upstream)
        with torch.no_grad():
            da = upstream @ v.T  # (T,T)
            ds = a*(da-(da*a).sum(-1,keepdim=True))
            correct = ds @ k / math.sqrt(8)  # (T,D)
            wrong = ds @ k
            rows.append([seed,float((q.grad-correct).abs().max()),float((q.grad-wrong).abs().max()),float(wrong.norm()/correct.norm())])
        assert rows[-1][1] < 1e-12 and rows[-1][2] > 1e-3
    return dict(columns=['seed','correct_max_error','missing_scale_max_error','wrong_correct_norm_ratio'],rows=rows)

def main(argv=None):
    return cli(run, '08', SOURCES, argv)
if __name__ == '__main__':
    main()
