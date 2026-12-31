"""
07_modern_blocks.py -- The building blocks that modern LLMs (Llama-style)
swap into the 2017 design, each with a self-check that demonstrates its key
property. Read alongside tutorial/12_after_the_paper.md.

    2017 paper                      ->  modern decoder-only LLM
    LayerNorm (post-LN)             ->  RMSNorm (pre-norm)
    ReLU FFN                        ->  SwiGLU FFN
    sinusoidal PE added to input    ->  RoPE: rotate q and k inside attention
    multi-head attention            ->  grouped-query attention (GQA)
    naive softmax(QK^T)V            ->  FlashAttention (online softmax, tiled)

Run:
    python code/07_modern_blocks.py
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)


# ---------------------------------------------------------------------------
# RMSNorm: LayerNorm without mean-centering or bias. Cheaper, works as well.
#   y = x / sqrt(mean(x^2) + eps) * g
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


# ---------------------------------------------------------------------------
# SwiGLU feed-forward: a gated FFN with three matrices.
#   FFN(x) = W2( SiLU(x W1) * (x W3) )
# d_ff is usually ~8/3 * d so the parameter count matches a 4d ReLU FFN.
# ---------------------------------------------------------------------------
class SwiGLU(nn.Module):
    def __init__(self, d, d_ff):
        super().__init__()
        self.w1 = nn.Linear(d, d_ff, bias=False)   # "gate"
        self.w3 = nn.Linear(d, d_ff, bias=False)   # "up"
        self.w2 = nn.Linear(d_ff, d, bias=False)   # "down"

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


# ---------------------------------------------------------------------------
# RoPE: rotary position embedding. Rotate each (even, odd) pair of q and k
# by an angle pos * theta_i. Then q_m . k_n depends only on (n - m).
# ---------------------------------------------------------------------------
def rope(x, base=10000.0):
    """x: (..., T, d) with d even. Returns x with positions 0..T-1 applied."""
    T, d = x.shape[-2], x.shape[-1]
    theta = base ** (-torch.arange(0, d, 2, dtype=torch.float32) / d)   # (d/2,)
    ang = torch.arange(T, dtype=torch.float32)[:, None] * theta          # (T, d/2)
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin       # 2-D rotation of each pair
    out[..., 1::2] = x1 * sin + x2 * cos
    return out


# ---------------------------------------------------------------------------
# Grouped-query attention: many query heads share fewer key/value heads.
# n_kv_heads = n_heads -> standard MHA;  n_kv_heads = 1 -> multi-query (MQA).
# The KV cache shrinks by n_heads / n_kv_heads.
# ---------------------------------------------------------------------------
class GroupedQueryAttention(nn.Module):
    def __init__(self, d, n_heads, n_kv_heads):
        super().__init__()
        assert n_heads % n_kv_heads == 0
        self.h, self.kv, self.dk = n_heads, n_kv_heads, d // n_heads
        self.wq = nn.Linear(d, n_heads * self.dk, bias=False)
        self.wk = nn.Linear(d, n_kv_heads * self.dk, bias=False)
        self.wv = nn.Linear(d, n_kv_heads * self.dk, bias=False)
        self.wo = nn.Linear(n_heads * self.dk, d, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.h, self.dk).transpose(1, 2)    # (B, h,  T, dk)
        k = self.wk(x).view(B, T, self.kv, self.dk).transpose(1, 2)   # (B, kv, T, dk)
        v = self.wv(x).view(B, T, self.kv, self.dk).transpose(1, 2)
        q, k = rope(q), rope(k)
        rep = self.h // self.kv                                       # heads per group
        k = k.repeat_interleave(rep, dim=1)                           # (B, h, T, dk)
        v = v.repeat_interleave(rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.wo(out.transpose(1, 2).reshape(B, T, -1))


# ---------------------------------------------------------------------------
# The idea behind FlashAttention: compute softmax(s) @ v in chunks, never
# holding the whole row of scores, using a running max and running sum
# ("online softmax"). Real FlashAttention does this in fast on-chip memory.
# ---------------------------------------------------------------------------
def online_softmax_attention(q, K, V, chunk=4):
    """q: (d,), K, V: (n, d). Processes keys `chunk` at a time."""
    m = torch.tensor(-float("inf"))     # running max of scores
    l = torch.tensor(0.0)               # running sum of exp(score - m)
    acc = torch.zeros(V.shape[1])       # running weighted sum of values
    for i in range(0, K.shape[0], chunk):
        s = K[i:i + chunk] @ q / math.sqrt(q.numel())
        m_new = torch.maximum(m, s.max())
        scale = torch.exp(m - m_new)                 # rescale old totals to new max
        p = torch.exp(s - m_new)
        l = l * scale + p.sum()
        acc = acc * scale + p @ V[i:i + chunk]
        m = m_new
    return acc / l


# ---------------------------------------------------------------------------
# A modern decoder block, assembled: pre-norm, RMSNorm, GQA+RoPE, SwiGLU.
# ---------------------------------------------------------------------------
class ModernBlock(nn.Module):
    def __init__(self, d=64, n_heads=8, n_kv_heads=2):
        super().__init__()
        self.norm1, self.norm2 = RMSNorm(d), RMSNorm(d)
        self.attn = GroupedQueryAttention(d, n_heads, n_kv_heads)
        self.ffn = SwiGLU(d, int(8 * d / 3))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))      # pre-norm residual
        return x + self.ffn(self.norm2(x))


if __name__ == "__main__":
    print("RMSNorm: output RMS per token =",
          RMSNorm(16)(torch.randn(3, 16) * 5).pow(2).mean(-1).sqrt().round(decimals=3).tolist())

    d = 512
    relu_ffn = 2 * d * 4 * d
    swiglu = sum(p.numel() for p in SwiGLU(d, int(8 * d / 3)).parameters())
    print(f"SwiGLU with d_ff=8d/3 has {swiglu:,} weights vs ReLU FFN with 4d: {relu_ffn:,}")

    # RoPE: the score between positions m and n depends only on n - m.
    q, k = torch.randn(1, 64), torch.randn(1, 64)
    seq_q = q.repeat(20, 1)                       # same query vector at every position
    seq_k = k.repeat(20, 1)
    rq, rk = rope(seq_q), rope(seq_k)
    s1 = (rq[3] @ rk[7]).item()                   # offset 4
    s2 = (rq[10] @ rk[14]).item()                 # offset 4 again, different absolute positions
    print(f"RoPE: score(pos3, pos7) = {s1:.5f}, score(pos10, pos14) = {s2:.5f}  -> equal")
    assert abs(s1 - s2) < 1e-4

    gqa = GroupedQueryAttention(d=64, n_heads=8, n_kv_heads=2)
    mha_kv = 2 * 64 * 64
    gqa_kv = gqa.wk.weight.numel() + gqa.wv.weight.numel()
    print(f"GQA (8 query heads, 2 KV heads): K/V projection weights {gqa_kv:,} vs MHA {mha_kv:,}; "
          f"KV cache 4x smaller")

    q, K, V = torch.randn(16), torch.randn(37, 16), torch.randn(37, 8)
    exact = torch.softmax(K @ q / 4.0, 0) @ V
    print("online softmax == exact attention:",
          torch.allclose(online_softmax_attention(q, K, V, chunk=5), exact, atol=1e-5))

    block = ModernBlock()
    x = torch.randn(2, 10, 64)
    y = block(x)
    print("ModernBlock:", tuple(x.shape), "->", tuple(y.shape))
    # causality check: changing token 7 doesn't affect outputs 0..6
    x2 = x.clone(); x2[:, 7] += 1
    print("causal:", torch.allclose(block(x2)[:, :7], y[:, :7], atol=1e-5))
