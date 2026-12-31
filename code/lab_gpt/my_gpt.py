"""
my_gpt.py -- the modern decoder-only Transformer (Llama-style GPT) you build in
tutorial/19_build_a_modern_gpt.md, one step at a time.

Recipe: RMSNorm (pre-norm) + RoPE + grouped-query causal attention with a KV
cache + SwiGLU FFN + no biases + tied embeddings.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---- Step 1: RMSNorm ----------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))            # the gain g

    def forward(self, x):
        x32 = x.float()                                            # normalise in fp32
        rms = torch.sqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)  # (..., 1)
        return (x32 / rms).type_as(x) * self.weight                # (..., d_model)


# ---- Step 2: RoPE -------------------------------------------------------------
def rope_cache(max_seq_len, d_head, base=10000.0):
    # angle[pos, i] = pos * base^(-2i / d_head)      for i = 0 .. d_head/2 - 1
    i2 = torch.arange(0, d_head, 2, dtype=torch.float32)           # (d_head/2,)  0, 2, 4, ...
    theta = base ** (-i2 / d_head)                                 # (d_head/2,)
    pos = torch.arange(max_seq_len, dtype=torch.float32)           # (max_seq_len,)
    angle = pos[:, None] * theta[None, :]                          # (max_seq_len, d_head/2)
    return angle.cos(), angle.sin()


def apply_rope(x, cos, sin):
    # x: (B, H, T, d_head); cos, sin: (T, d_head/2). Rotate each (even, odd) pair.
    x1, x2 = x[..., 0::2], x[..., 1::2]                            # (B, H, T, d_head/2) each
    y1 = x1 * cos - x2 * sin                                       # 2-D rotation by angle
    y2 = x1 * sin + x2 * cos
    return torch.stack([y1, y2], dim=-1).flatten(-2).type_as(x)    # interleave back: (B, H, T, d_head)


# ---- Step 3: causal grouped-query attention with a KV cache -------------------
class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, n_kv_heads):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        assert n_heads % n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"
        self.n_heads, self.n_kv_heads = n_heads, n_kv_heads
        self.d_head = d_model // n_heads
        self.wq = nn.Linear(d_model, n_heads * self.d_head, bias=False)
        self.wk = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
        self.wv = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
        self.wo = nn.Linear(n_heads * self.d_head, d_model, bias=False)

    def forward(self, x, cos, sin, cache=None):
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)     # (B, H, T, Dk)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)  # (B, Hkv, T, Dk)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)  # (B, Hkv, T, Dk)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)      # positions baked into q, k
        if cache is not None:                                         # KV cache: dict per layer
            if "k" in cache:
                k = torch.cat([cache["k"], k], dim=2)                 # (B, Hkv, Tpast + T, Dk)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
        Tk = k.size(2)                                                # keys = past + new
        rep = self.n_heads // self.n_kv_heads                         # query heads per KV head
        k = k.repeat_interleave(rep, dim=1)                           # (B, H, Tk, Dk)
        v = v.repeat_interleave(rep, dim=1)                           # (B, H, Tk, Dk)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_head)     # (B, H, T, Tk)
        causal = torch.ones(T, Tk, dtype=torch.bool, device=x.device).tril(Tk - T)  # (T, Tk)
        scores = scores.masked_fill(~causal, float("-inf"))
        self.attn_weights = scores.softmax(dim=-1)                    # (B, H, T, Tk), rows sum to 1
        out = self.attn_weights @ v                                   # (B, H, T, Dk)
        out = out.transpose(1, 2).reshape(B, T, self.n_heads * self.d_head)  # concat heads
        return self.wo(out)                                           # (B, T, d_model)


# ---- Step 4: SwiGLU feed-forward ---------------------------------------------
class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)   # gate branch
        self.w3 = nn.Linear(d_model, d_ff, bias=False)   # content branch
        self.w2 = nn.Linear(d_ff, d_model, bias=False)   # back down

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))  # (B, T, d_model)


# ---- Step 5: the block (pre-norm residuals) -----------------------------------
class Block(nn.Module):
    def __init__(self, d_model, n_heads, n_kv_heads, d_ff):
        super().__init__()
        self.attn_norm = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, n_kv_heads)
        self.ffn_norm = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)

    def forward(self, x, cos, sin, cache=None):
        x = x + self.attn(self.attn_norm(x), cos, sin, cache)   # (B, T, d_model)
        x = x + self.ffn(self.ffn_norm(x))                      # (B, T, d_model)
        return x


# ---- Step 6: the model --------------------------------------------------------
@dataclass
class GPTConfig:
    vocab_size: int
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    n_kv_heads: int = 2
    d_ff: int = 352            # about 8/3 * d_model, rounded up to a multiple of 32
    max_seq_len: int = 256


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(
            [Block(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ff) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.embed.weight                     # weight tying
        cos, sin = rope_cache(cfg.max_seq_len, cfg.d_model // cfg.n_heads)
        self.register_buffer("cos", cos, persistent=False)      # (max_seq_len, Dk/2)
        self.register_buffer("sin", sin, persistent=False)
        for name, p in self.named_parameters():
            if p.dim() == 2:                                     # every matrix, incl. embedding
                nn.init.normal_(p, mean=0.0, std=0.02)
            if name.endswith("wo.weight") or name.endswith("w2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))

    def num_params(self):
        return sum(p.numel() for p in self.parameters())         # tied weight counted once

    def new_cache(self):
        return [dict() for _ in self.blocks]

    def forward(self, idx, cache=None):
        B, T = idx.shape
        start = cache[0]["k"].size(2) if cache is not None and "k" in cache[0] else 0
        assert start + T <= self.cfg.max_seq_len, "sequence longer than max_seq_len"
        cos, sin = self.cos[start:start + T], self.sin[start:start + T]   # (T, Dk/2)
        x = self.embed(idx)                                      # (B, T, d_model)
        for i, block in enumerate(self.blocks):
            x = block(x, cos, sin, None if cache is None else cache[i])
        return self.head(self.norm(x))                           # (B, T, vocab) logits


# ---- Step 7: sampling and generate() ------------------------------------------
def sample_next(logits, temperature=1.0, top_k=None, top_p=None):
    # logits: (B, V) for the newest position -> (B, 1) chosen token ids
    if temperature <= 0:
        return logits.argmax(dim=-1, keepdim=True)               # greedy
    logits = logits.float() / temperature
    if top_k is not None:
        kth = logits.topk(top_k, dim=-1).values[:, -1:]          # (B, 1) k-th largest logit
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p is not None:
        sorted_logits, order = logits.sort(dim=-1, descending=True)
        probs = sorted_logits.softmax(dim=-1)
        drop = probs.cumsum(dim=-1) - probs > top_p               # mass before this token > p
        sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, order, sorted_logits)
    return torch.multinomial(logits.softmax(dim=-1), num_samples=1)


@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None, use_cache=True):
    model.eval()
    L = model.cfg.max_seq_len
    cache = model.new_cache() if use_cache else None
    out, x, start = idx, idx, 0                                  # start = first token of the window
    for _ in range(max_new_tokens):
        if out.size(1) - start >= L:                             # window full: restart from the last half
            start = out.size(1) - L // 2
            cache = model.new_cache() if use_cache else None
            x = out[:, start:]
        logits = model(x, cache)[:, -1]                          # (B, V): newest position only
        nxt = sample_next(logits, temperature, top_k, top_p)     # (B, 1)
        out = torch.cat([out, nxt], dim=1)
        x = nxt if use_cache else out[:, start:]                 # cache: feed 1 token; else: the window
    return out
