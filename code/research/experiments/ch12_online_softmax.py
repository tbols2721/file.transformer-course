"""Chunk-size intervention with fixed attention operands."""
import math
import torch
from rt2_common import module, finish
SOURCES = ['07_modern_blocks.py']


def run(smoke=False):
    """Compare stable materialized attention and the chapter's online recurrence."""
    modern = module(SOURCES[0])
    rows = []
    for seed in ([0] if smoke else [0,1,2]):
        torch.manual_seed(seed)
        q, k, v = torch.randn(16), torch.randn(37,16), torch.randn(37,8)  # (D,), (T,D), (T,Dv)
        for scale in (1, 100):
            ref = (k @ (q*scale) / math.sqrt(16)).softmax(0) @ v  # (Dv,)
            for chunk in (1,5,37):
                got = modern.online_softmax_attention(q*scale, k, v, chunk=chunk)  # (Dv,)
                err = float((got-ref).abs().max())
                rows.append(dict(seed=seed, score_scale=scale, chunk=chunk, max_abs_error=err))
                assert torch.isfinite(got).all() and err < 1e-5
    return rows


def main(argv=None):
    return finish(12, run, SOURCES, argv)

if __name__ == '__main__':
    main()
