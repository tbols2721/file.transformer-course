"""Tests for code/nvidia/triton_kernels.py.

On a GPU the kernels run for real (bf16 and fp32). On a CPU they run under Triton's
interpreter (TRITON_INTERPRET=1 is set here before triton is imported; the interpreter
is slow and has no bf16, so shapes are small and dtypes fp32). Without triton: skipped.

    OMP_NUM_THREADS=4 python -m pytest code/nvidia/test_triton_kernels.py -q
"""
import math
import os
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

if not torch.cuda.is_available():
    os.environ.setdefault("TRITON_INTERPRET", "1")        # must precede `import triton`
sys.path.insert(0, str(Path(__file__).resolve().parent))
tk = pytest.importorskip("triton_kernels")
if not tk.CAN_RUN:
    pytest.skip("triton not importable, or no CUDA and no interpreter", allow_module_level=True)

GPU = torch.cuda.is_available()
DEV = "cuda" if GPU else "cpu"
DTYPES = [torch.float32, torch.bfloat16] if GPU else [torch.float32]
TOL = {torch.float32: 1e-4, torch.bfloat16: 2e-2}


@pytest.mark.parametrize("n", [1, 1000, 1024, 4097])
def test_add_matches_torch(n):
    torch.manual_seed(0)
    x = torch.randn(n, device=DEV); y = torch.randn(n, device=DEV)
    assert torch.equal(tk.triton_add(x, y, BLOCK=256), x + y)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("cols", [1, 17, 128, 1000])
def test_softmax_matches_torch(cols, dtype):
    torch.manual_seed(0)
    x = torch.randn(32, cols, device=DEV, dtype=dtype)
    out = tk.triton_softmax(x)
    assert out.dtype == dtype
    ref = torch.softmax(x.float(), -1)
    assert torch.allclose(out.float(), ref, atol=TOL[dtype])
    assert torch.allclose(out.float().sum(-1), torch.ones(32, device=DEV), atol=1e-2)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("T", [16, 50, 128] if not GPU else [50, 128, 1000])
def test_attention_matches_sdpa(T, causal, dtype):
    torch.manual_seed(0)
    B, H, D = 1, 2, 32
    q = torch.randn(B, H, T, D, device=DEV, dtype=dtype); k = torch.randn_like(q); v = torch.randn_like(q)
    bm = bn = 16 if not GPU else 64
    o, lse = tk.triton_attention(q, k, v, causal=causal, BLOCK_M=bm, BLOCK_N=bn)
    ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=causal)
    assert o.dtype == dtype and o.shape == q.shape
    assert torch.allclose(o.float(), ref, atol=TOL[dtype])
    s = (q.float() @ k.float().transpose(-2, -1)) / math.sqrt(D)
    if causal:
        s = s.masked_fill(~torch.ones(T, T, dtype=torch.bool, device=DEV).tril(), float("-inf"))
    assert torch.allclose(lse, torch.logsumexp(s, -1), atol=1e-3 if dtype is torch.float32 else 5e-2)


def test_attention_matches_naive_reference():
    torch.manual_seed(1)
    q = torch.randn(2, 2, 40, 32, device=DEV); k = torch.randn_like(q); v = torch.randn_like(q)
    o, _ = tk.triton_attention(q, k, v, causal=True, BLOCK_M=16, BLOCK_N=16)
    assert torch.allclose(o, tk.naive_attention(q, k, v, causal=True), atol=1e-4)


def test_online_softmax_tiling_is_exact_across_tile_sizes():
    """Different tile sizes must give the same answer: the recurrence is exact, not approximate."""
    torch.manual_seed(2)
    q = torch.randn(1, 1, 64, 32, device=DEV); k = torch.randn_like(q); v = torch.randn_like(q)
    outs = [tk.triton_attention(q, k, v, causal=False, BLOCK_M=bm, BLOCK_N=bn)[0]
            for bm, bn in [(16, 16), (16, 32), (32, 16), (64, 64)]]
    for o in outs[1:]:
        assert torch.allclose(o, outs[0], atol=1e-5)
