# Chapter 19: LAB: build a modern GPT from scratch (decoder-only, Llama-style)

> **Level:** 301. Assumes Chapters 9 (the lab), 10 (training and inference), 12 (the modern recipe) and, for Step 9, 18 (optimization).
> **Goal:** Starting from an empty folder, type a complete decoder-only Transformer with the modern recipe (RMSNorm, RoPE, grouped-query attention with a KV cache, SwiGLU, no biases, tied embeddings), a training script with AdamW + warmup + cosine decay + gradient clipping + bf16 autocast + checkpoints, and a sampler with temperature / top-k / top-p. Train it on the paper's text in under a minute and generate from it.
> **Time:** 3–5 hours if you type everything and read the explanations.
> **Code:** `code/lab_gpt/` (`my_gpt.py`, `train_gpt.py`, `generate.py`, `look_inside.py`, `checkpoints.py`). Only peek when stuck. · notebook: [notebooks/nb19x_gpt_experiments.ipynb](../notebooks/nb19x_gpt_experiments.ipynb) · notebook: [notebooks/nb19p_pretraining_a_gpt.ipynb](../notebooks/nb19p_pretraining_a_gpt.ipynb)

### How this lab works
This is Chapter 9's lab applied to the architecture of Chapter 12.3: the same step format, a different (smaller, more modern) machine. In Chapter 9 you built the 2017 encoder–decoder. Here you build what GPT-2, Llama and most 2023+ language models look like, and you explain every line of the training script that comes with it. People call this "nanoGPT"-style code; by the end you will have written your own.

- You build **two files**: `my_gpt.py` (the model, Steps 1–7) and `train_gpt.py` (data and training, Steps 8–9), plus two small scripts (`generate.py`, `look_inside.py`).
- Each step: **🎯 what & why** → **➕ code to add** → **🔍 line-by-line** → **✅ checkpoint** → **🐛 common mistakes**.
- Type the code. The checkpoints catch mistakes immediately; `checkpoints.py` runs stricter versions of all of them.

**Sampler version (2026-10-09).** The production sampler now includes the last legal shifted window. The retained training transcripts and learning-rate tables below are historical v1 evidence; their seeded batches do not replay under v2. Fresh CPU measurements and source hashes are in the v2 validation record (local/historical artifact omitted). Training and validation windows both change, so differences between versions do not isolate model quality. Existing checkpoints still load for inference; exact continuation requires the same sampler recipe. Use the historical commit for an old run, or start a fresh v2 run.

```
Step 1  RMSNorm                     ← Chapter 12.4
Step 2  RoPE                        ← Chapter 12.6
Step 3  CausalSelfAttention (GQA + KV cache)  ← Chapter 12.7, 10.8
Step 4  SwiGLU                      ← Chapter 12.5
Step 5  Block (pre-norm)            ← Chapter 7.12, 12.4
Step 6  GPT (embedding, blocks, final norm, tied head, init)
Step 7  sampling + generate()       ← Chapter 10.8
Step 8  data: character tokenizer, train/val split, random windows
Step 9  train_gpt.py: AdamW, warmup + cosine, clipping, bf16, eval, checkpoints, resume
Step 10 look inside: attention patterns, KV-cache speed
Step 11 scaling knobs
```

Everything is in **(B, T, d)** shape notation from Chapter 4.9: batch, time (sequence position), model width. Heads add H (query heads), Hkv (key/value heads) and Dk (= d / H).

### 🧠 Think: the question behind this chapter

Which part of a modern GPT recipe deserves credit for a lower loss? [Llama’s authors](../paper/explainers/touvron_llama_2302.13971.md) studied a complete training recipe; earlier Transformer recipes used different normalization, activations and schedules. Step 9 compares whole recipes, so it cannot assign the improvement to one ingredient. Here isolate learning rate before attributing a gain to architecture. Predict the direction of the paired validation-loss difference, peak 0.003 minus 0.001, after the short budget below.

Prediction: ____ (write it in your log before continuing)

---

## Step 0: Set up an empty project

Same as Chapter 9 Step 0 (see Chapter 4.2 for details):
```bash
mkdir ~/my-gpt && cd ~/my-gpt
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
python -c "import torch; print('torch', torch.__version__)"
touch my_gpt.py train_gpt.py
```
You need `torch 2.x`. Everything runs on CPU; this chapter was verified with torch 2.14 (CPU) on 4 threads. On a DGX Spark, install the CUDA aarch64 build instead (Chapter 22.1; the exact install is Chapter 29 §29.4); `train_gpt.py` picks the GPU up automatically (`--device auto`), and Step 11 and Chapter 22 cover GPU-specific settings.

Copy the paper's text next to your files (it's the training data): `paper/attention_is_all_you_need.txt` from this repository, or any UTF-8 text file you like (Step 8).

**➕ Add to `my_gpt.py`:**
```python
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
```

- `dataclass` (Python 3.7+): a decorator that turns a class with typed fields into a plain record with an automatic constructor. We use it for the model's configuration in Step 6.
- `torch.nn.functional` (nicknamed `F`) has stateless functions such as `F.silu` and `F.cross_entropy`.

---

## Step 1: RMSNorm

### 🎯 What & why
Every sub-layer's input is normalized (pre-norm, Chapter 7.12). The paper used LayerNorm (Chapter 3.10c): subtract the mean, divide by the standard deviation, then scale and shift. **RMSNorm** (Chapter 12.4) drops the mean subtraction and the shift:
$$\text{RMSNorm}(x)=\frac{x}{\sqrt{\frac1d\sum_{i=1}^{d}x_i^2+\epsilon}}\odot g$$
"RMS" is root-mean-square. After dividing by it, the vector has RMS 1; the learned gain $g$ (one number per dimension, initialized to 1) then rescales each dimension.

**Worked example.** $x=(3,4)$: mean of squares $=(9+16)/2=12.5$, RMS $=\sqrt{12.5}=3.5355$, output $=(3/3.5355,\ 4/3.5355)=(0.8485, 1.1314)$. Its RMS is $\sqrt{(0.72+1.28)/2}=1$. LayerNorm of the same vector would give $(-1, 1)$: it also removes the mean, which RMSNorm keeps.

**➕ Add to `my_gpt.py`:**
```python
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
```

### 🔍 Line by line
| Line | Meaning |
|---|---|
| `nn.Parameter(torch.ones(d_model))` | the gain $g$, trained; starts at 1 so the layer is initially a pure normalization. No bias vector: that's the "no biases" of the modern recipe |
| `x.float()` | in Step 9 the model runs in bfloat16 (7 fraction bits, between 2 and 3 significant decimal digits; Chapter 18.9). Squaring and summing 128 numbers in bf16 loses precision, so we normalize in float32 and cast back with `.type_as(x)`. Llama does the same |
| `x32.pow(2).mean(-1, keepdim=True)` | mean of squares over the last dim (the $d$ features of each token); `keepdim` keeps shape (…, 1) so it broadcasts against (…, d) |
| `+ self.eps` inside the square root | avoids dividing by zero for an all-zero token |
| `* self.weight` | per-dimension gain, broadcast over batch and time |

### ✅ Checkpoint 1
Create `check.py` (overwrite it at every step) and run `python check.py`:
```python
import torch
from my_gpt import RMSNorm

norm = RMSNorm(16)
x = torch.randn(3, 5, 16) * 7 + 2                      # large scale, non-zero mean
y = norm(x)
print(y.shape)                                         # torch.Size([3, 5, 16])
print(y.pow(2).mean(-1).sqrt())                        # all 1.0000: RMS of every token is 1
print(y.mean(-1)[0])                                   # NOT zero: the mean is kept
print(sum(p.numel() for p in norm.parameters()))       # 16: one gain per dimension, no bias
```

### 🐛 Common mistakes
- `x.mean(-1)` (mean of $x$) instead of `x.pow(2).mean(-1)` (mean of $x^2$).
- Forgetting `keepdim=True`: (B, T) does not broadcast against (B, T, d); you get a shape error, or worse, a silent wrong broadcast when T = d.
- `eps` outside the square root. It must be inside (compare the formula).

---

## Step 2: RoPE (rotary position embeddings)

### 🎯 What & why
Attention is permutation-equivariant (Chapter 8.6), so positions must be injected somewhere. The paper **added** a sinusoidal vector to the input (Chapter 7.4). RoPE (Chapter 12.6) instead **rotates** each query and key inside attention, pair of dimensions by pair, by an angle proportional to the position. Dimension pair $i$ of a vector at position $m$ is rotated by $m\theta_i$ with $\theta_i=10000^{-2i/d_\text{head}}$: the paper's frequencies, now used as rotation speeds.

Why rotation? A 2-D rotation by angle $\alpha$ is $R_\alpha=\begin{pmatrix}\cos\alpha&-\sin\alpha\\ \sin\alpha&\cos\alpha\end{pmatrix}$, and rotations compose: $R_\alpha^\top R_\beta=R_{\beta-\alpha}$. So for a query at position $m$ and a key at position $n$,
$$(R_{m\theta}q)\cdot(R_{n\theta}k)=q\cdot R_{(n-m)\theta}\,k,$$
which depends only on the **offset** $n-m$. The score between "3 tokens back" and "now" is the same whether now is position 7 or 700.

**Worked example** ($d_\text{head}=2$, so one pair, $\theta_0=1$). Take $q=k=(1,0)$ at every position. After RoPE, position 1 holds $(\cos1,\sin1)=(0.5403, 0.8415)$, position 2 holds $(\cos2,\sin2)=(-0.4161, 0.9093)$. Dot products: pos 0 · pos 1 $=\cos1=0.5403$; pos 2 · pos 3 $=0.5403$ again (same offset 1); pos 0 · pos 2 $=\cos2=-0.4161$ (offset 2). Lengths never change: rotations preserve the norm.

We precompute the cosines and sines once (`rope_cache`) and apply them with elementwise operations (`apply_rope`), the same split that Llama's reference code uses (`precompute_freqs_cis`, then `apply_rotary_emb`).

**➕ Add to `my_gpt.py`:**
```python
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
```

### 🔍 Line by line
- `i2 = arange(0, d_head, 2)`: the values $2i$; for $d_\text{head}=8$ that's 0, 2, 4, 6 and `theta` = 1, 0.1, 0.01, 0.001. Pair 0 spins fast (one radian per position), pair 3 slowly. This is exactly Chapter 7.4's table of frequencies.
- `pos[:, None] * theta[None, :]`: broadcasting (T, 1) × (1, d/2) → (T, d/2): every position times every frequency, one line (compare Chapter 9 Step 7).
- `x[..., 0::2]`, `x[..., 1::2]`: even and odd dimensions, i.e. the first and second coordinate of each pair. Same pairing as Chapter 12's `rope`.
- `y1, y2`: the rotation matrix applied to each pair. `cos`/`sin` have shape (T, d/2) and broadcast over batch and heads.
- `torch.stack([y1, y2], dim=-1)` gives (…, d/2, 2); `.flatten(-2)` merges the last two dims so the pairs are interleaved again: $y_1^{(0)}, y_2^{(0)}, y_1^{(1)}, y_2^{(1)},\dots$. `.type_as(x)` returns to the input dtype (bf16 under autocast).
- Only **q and k** get rotated, never v: positions should influence *where* attention looks, not *what* it copies.

### ✅ Checkpoint 2
```python
import math, torch
from my_gpt import rope_cache, apply_rope

cos, sin = rope_cache(max_seq_len=32, d_head=8)
print(cos.shape, cos[0], sin[0])          # (32, 4); position 0: cos = 1, sin = 0 (no rotation)
print(sin[3, 1].item(), math.sin(3 / 10000 ** (2 / 8)))   # equal: angle = pos * 10000^(-2i/d)

# the score depends only on the offset: same q at every position, same k at every position
q = torch.randn(1, 1, 1, 8).expand(1, 1, 32, 8)
k = torch.randn(1, 1, 1, 8).expand(1, 1, 32, 8)
rq, rk = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
print((rq[0, 0, 3] @ rk[0, 0, 7]).item(), (rq[0, 0, 10] @ rk[0, 0, 14]).item())  # equal (offset 4)
print((rq[0, 0, 3] @ rk[0, 0, 8]).item())                                        # different (offset 5)
print(torch.allclose(rq.norm(dim=-1), q.norm(dim=-1), atol=1e-5))                # True: length kept

# compare with Chapter 12's rope() (code/07_modern_blocks.py), copied here
def rope(x, base=10000.0):
    T, d = x.shape[-2], x.shape[-1]
    theta = base ** (-torch.arange(0, d, 2, dtype=torch.float32) / d)
    ang = torch.arange(T, dtype=torch.float32)[:, None] * theta
    c, s = ang.cos(), ang.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * c - x2 * s
    out[..., 1::2] = x1 * s + x2 * c
    return out
x = torch.randn(2, 3, 32, 8)
print(torch.allclose(apply_rope(x, cos, sin), rope(x), atol=1e-5))               # True
```

### 🐛 Common mistakes
- `torch.arange(0, d_head, 2)` without `dtype=torch.float32`: integer tensors make `base ** (-i2 / d_head)` behave unexpectedly in old versions (unverified) and lose precision. Always build angles in float32.
- Pairing convention. Hugging Face's Llama pairs dimension $i$ with $i+d/2$ ("rotate half", the `rotate_half` function in [modeling_llama.py](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py)) instead of adjacent dimensions. Both are valid as long as q and k use the **same** convention; the dot product identity holds either way. Mixing conventions when loading someone else's weights is a classic bug.
- Rotating `v`. Don't.

---

## Step 3: Causal grouped-query attention with a KV cache

### 🎯 What & why
Three changes to Chapter 9's `MultiHeadAttention`:
1. **No biases**, and only self-attention (there is no encoder, so no cross-attention).
2. **Grouped-query attention** (Chapter 12.7): H query heads but only Hkv key/value heads, each shared by H/Hkv query heads. With H = 4, Hkv = 2, query heads 0–1 share KV head 0 and heads 2–3 share KV head 1. Hkv = H is ordinary multi-head attention; Hkv = 1 is multi-query attention. The point is the **KV cache** size at inference: per layer and token it holds $2\cdot H_{kv}\cdot D_k$ numbers instead of $2\cdot H\cdot D_k$ (128 vs 256 for our model).
3. **A KV cache** (Chapter 10.8): an optional dictionary. If given, the layer appends this call's keys and values to it and attends over **everything in the cache**, so you can feed one new token at a time during generation.

**The causal mask with a cache.** Suppose the cache already holds 4 tokens and we feed 3 new ones (T = 3, Tk = 7). New token 0 sits at absolute position 4 and may look at keys 0…4; new token 2 at position 6 may look at 0…6. In general query $i$ may see key $j$ iff $j \le T_k - T + i$. `torch.ones(T, Tk).tril(Tk - T)` builds exactly that: `tril(diagonal=k)` keeps entries with $j \le i + k$. Three cases, printed as 0/1:

```
T=5, Tk=5 (no cache, training)     T=3, Tk=5 (2 cached)     T=1, Tk=5 (generation)
[1 0 0 0 0]                        [1 1 1 0 0]              [1 1 1 1 1]
[1 1 0 0 0]                        [1 1 1 1 0]
[1 1 1 0 0]                        [1 1 1 1 1]
[1 1 1 1 0]
[1 1 1 1 1]
```

**➕ Add to `my_gpt.py`:**
```python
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
```

### 🔍 Line by line
- `wk`, `wv` map $d$ → $H_{kv}\cdot D_k$, smaller than `wq`'s $d$ → $H\cdot D_k$. Parameters: $2d^2 + 2\,d\,d_{kv}$ with $d_{kv}=H_{kv}D_k$. For $d=32$, $H=4$, $H_{kv}=2$: $2\cdot1024+2\cdot32\cdot16=3{,}072$ (the checkpoint prints it).
- `.view(B, T, heads, Dk).transpose(1, 2)`: Chapter 9's split-heads trick (split the last dim, *then* transpose).
- `apply_rope(q, cos, sin)` **before** the cache concatenation. `cos`/`sin` cover only the T new positions (the model passes the right slice in Step 6). Cached keys were rotated when they were new; their rotation never changes, which is what makes caching valid.
- `cache` is a plain dict. On the first call it's empty, so we just store k and v; later calls concatenate along the time dim (2). The cache lives *outside* the module, one dict per layer, so a model can run several independent generations.
- `repeat_interleave(rep, dim=1)`: KV head 0 becomes heads 0…rep−1, KV head 1 becomes heads rep…2rep−1, and so on. Now k, v are (B, H, Tk, Dk) and the rest is Chapter 9's `attention`.
- `masked_fill(~causal, -inf)`: `-inf` is safe here because every row keeps at least its own position (the diagonal is always allowed), so no row is entirely $-\infty$. Chapter 9 used $-10^9$ because padding could blank whole rows.
- `self.attn_weights`: stored for Step 10.
- `.reshape` instead of `.contiguous().view()`: `reshape` copies when it has to. Same result.

### ✅ Checkpoint 3
```python
import torch
import torch.nn.functional as F
from my_gpt import CausalSelfAttention, rope_cache, apply_rope

attn = CausalSelfAttention(d_model=32, n_heads=4, n_kv_heads=2).eval()
cos, sin = rope_cache(16, 8)
x = torch.randn(2, 7, 32)
out = attn(x, cos[:7], sin[:7])
print(out.shape, attn.attn_weights.shape)               # (2, 7, 32)  (2, 4, 7, 7)
print(attn.attn_weights[0, 0].round(decimals=2))         # zeros above the diagonal
print(sum(p.numel() for p in attn.parameters()))        # 3072 = 2*32*32 + 2*32*16

# KV cache: 4 tokens, then 3 more, must equal all 7 at once
cache = {}
a = attn(x[:, :4], cos[:4], sin[:4], cache)
b = attn(x[:, 4:], cos[4:7], sin[4:7], cache)
print(cache["k"].shape)                                  # (2, 2, 7, 8): B, Hkv, 7 tokens, Dk
print(torch.allclose(torch.cat([a, b], 1), out, atol=1e-5))   # True

# GQA == plain multi-head attention whose KV heads are duplicated per group
mha = CausalSelfAttention(32, 4, 4).eval()
with torch.no_grad():
    mha.wq.weight.copy_(attn.wq.weight); mha.wo.weight.copy_(attn.wo.weight)
    mha.wk.weight.copy_(attn.wk.weight.view(2, 8, 32).repeat_interleave(2, 0).reshape(32, 32))
    mha.wv.weight.copy_(attn.wv.weight.view(2, 8, 32).repeat_interleave(2, 0).reshape(32, 32))
print(torch.allclose(mha(x, cos[:7], sin[:7]), out, atol=1e-5))   # True

# and plain MHA == PyTorch's built-in causal attention on the same roped q, k, v
q = apply_rope(mha.wq(x).view(2, 7, 4, 8).transpose(1, 2), cos[:7], sin[:7])
k = apply_rope(mha.wk(x).view(2, 7, 4, 8).transpose(1, 2), cos[:7], sin[:7])
v = mha.wv(x).view(2, 7, 4, 8).transpose(1, 2)
ref = mha.wo(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(2, 7, 32))
print(torch.allclose(ref, mha(x, cos[:7], sin[:7]), atol=1e-5))   # True
```
The `view(2, 8, 32)` lines reshape the (16, 32) key matrix into its 2 KV heads of 8 rows and duplicate each head twice, giving the (32, 32) matrix a 4-head model would use. If the outputs agree, your grouping is right.

### 🐛 Common mistakes
- Applying RoPE **after** concatenating with the cache, or passing `cos[:T]` for new tokens that are not at positions 0…T−1. The checkpoint's cache test catches both.
- Using `F.scaled_dot_product_attention(..., is_causal=True)` with a cache: its mask is aligned to the top-left corner ([the documentation](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html) builds it as `torch.ones(L, S).tril(diagonal=0)`), so a single new query would see only key 0. Build the mask yourself (as above) or pass an explicit `attn_mask`.
- `view` after `transpose` → "view size is not compatible"; use `reshape` or `.contiguous()`.
- `repeat` instead of `repeat_interleave`: `repeat` tiles the whole head list (0,1,0,1), which assigns KV heads to the wrong query heads.

---

## Step 4: SwiGLU feed-forward

### 🎯 What & why
The paper's FFN is $\max(0, xW_1)W_2$, with its two bias vectors left out here (Chapter 7.5). SwiGLU (Chapter 12.5) uses three matrices and a gate:
$$\text{FFN}(x)=\big(\text{SiLU}(xW_1)\odot xW_3\big)W_2,\qquad \text{SiLU}(z)=z\,\sigma(z).$$
Here $x$ is a row vector, $W_1,W_3\in\mathbb R^{d\times d_\text{ff}}$ and $W_2\in\mathbb R^{d_\text{ff}\times d}$.
**Worked example** for one hidden unit: if $xW_1=2$ and $xW_3=0.5$, then $\text{SiLU}(2)=2\cdot\sigma(2)=2\cdot0.8808=1.7616$ and the gated value is $1.7616\cdot0.5=0.8808$. The $W_1$ branch decides *how much* passes; the $W_3$ branch decides *what*.

Three matrices (two $d\times d_\text{ff}$, one $d_\text{ff}\times d$) cost $3\,d\,d_\text{ff}$ parameters, so modern models shrink $d_\text{ff}$ to about $\frac83 d$ to match a $4d$ ReLU FFN. We use $d_\text{ff}=352$ for $d=128$ ($\frac83\cdot128=341.3$, rounded up to a multiple of 32 for tidy matrix shapes): $3\cdot128\cdot352=135{,}168$ parameters versus $2\cdot128\cdot512=131{,}072$ for the ReLU version.

**➕ Add to `my_gpt.py`:**
```python
# ---- Step 4: SwiGLU feed-forward ---------------------------------------------
class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)   # gate branch
        self.w3 = nn.Linear(d_model, d_ff, bias=False)   # content branch
        self.w2 = nn.Linear(d_ff, d_model, bias=False)   # back down

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))  # (B, T, d_model)
```

### 🔍 Line by line
- The names `w1, w3, w2` follow Llama's code, which most readers will meet next.
- `F.silu` is $z\sigma(z)$, a smooth ReLU (also called "swish"). `*` is the elementwise gate $\odot$.
- As in Chapter 9 Step 3, `nn.Linear` acts on the last dim only, so tokens never interact here.

### ✅ Checkpoint 4
```python
import torch
import torch.nn.functional as F
from my_gpt import SwiGLU

ffn = SwiGLU(d_model=32, d_ff=96)
x = torch.randn(2, 5, 32)
print(ffn(x).shape)                                           # torch.Size([2, 5, 32])
print(sum(p.numel() for p in ffn.parameters()), 3 * 32 * 96)  # 9216 9216
print(torch.allclose(ffn(x), ffn.w2(F.silu(ffn.w1(x)) * ffn.w3(x))))     # True
print(torch.allclose(ffn(x)[:, 2], ffn(x[:, 2:3])[:, 0], atol=1e-6))     # True: position-wise
```

### 🐛 Common mistakes
- `F.silu(self.w1(x) * self.w3(x))`: the activation must apply to the gate branch **only**, before the product.
- `bias=True` by default: `nn.Linear` adds biases unless you say `bias=False`. The parameter count check catches this (it would print 9440: 96 + 96 + 32 extra biases).

---

## Step 5: The block

### 🎯 What & why
A block is two pre-norm residual sub-layers (Chapter 12.4): $x \leftarrow x+\text{Attn}(\text{RMSNorm}(x))$, then $x\leftarrow x+\text{FFN}(\text{RMSNorm}(x))$. Compare Chapter 9's `ResidualNorm`, which normalized *after* the addition. With pre-norm the residual stream $x$ is never normalized, so the path from input to output is a pure sum (Chapter 8.10), which is what lets 30+ layer models train. No dropout: modern pre-training sets it to 0 (Chapter 12.3). Challenge 1 adds it back.

**➕ Add to `my_gpt.py`:**
```python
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
```

### 🔍 Line by line
- Two separate norms, each with its own gain. Parameters of a block: attention $2d^2+2dd_{kv}$ + SwiGLU $3dd_\text{ff}$ + norms $2d$. For the checkpoint's $d=32$, $d_{kv}=16$, $d_\text{ff}=96$: $3072+9216+64=12{,}352$.
- `cos, sin, cache` are passed straight through to attention; the block itself doesn't know about positions.
- If `wo` and `w2` were zero, the block would be the identity: the checkpoint tests exactly that. This is why Step 6 initializes those two matrices *small*: a fresh deep model starts close to the identity and learns corrections.

### ✅ Checkpoint 5
```python
import torch
from my_gpt import Block, rope_cache

blk = Block(d_model=32, n_heads=4, n_kv_heads=2, d_ff=96).eval()
cos, sin = rope_cache(16, 8)
x = torch.randn(2, 6, 32)
print(blk(x, cos[:6], sin[:6]).shape)                         # torch.Size([2, 6, 32])
print(sum(p.numel() for p in blk.parameters()))               # 12352
with torch.no_grad():
    blk.attn.wo.weight.zero_(); blk.ffn.w2.weight.zero_()
print(torch.allclose(blk(x, cos[:6], sin[:6]), x))            # True: identity when projections are 0
```

### 🐛 Common mistakes
- `x = self.attn(self.attn_norm(x), ...)` without the `x +`: no residual. The identity test fails.
- Normalizing the residual stream (`x = self.attn_norm(x + ...)`): that's post-norm, Chapter 9's design, not this one.

---

## Step 6: The model

### 🎯 What & why
Embedding → L blocks → final RMSNorm → output projection, with the projection **tied** to the embedding (Chapter 7.3). Plus three things real models get right that toy ones skip:
1. **A config object.** Hyperparameters travel together, and get saved in checkpoints (Step 9).
2. **RoPE tables as buffers**, computed once for `max_seq_len` positions. `persistent=False` keeps them out of `state_dict()`: they're a function of the config, not learned.
3. **Initialization.** All matrices $\mathcal N(0, 0.02^2)$ (GPT-2's choice: `stddev=0.02` in its [model.py](https://github.com/openai/gpt-2/blob/master/src/model.py)), except the two matrices that write into the residual stream in each block (`wo`, `w2`), which get $\sigma=0.02/\sqrt{2L}$. Reason: the residual stream is a sum of $2L$ such writes (two per block). If each has variance $\sigma^2$, the sum has variance $2L\sigma^2$; dividing $\sigma$ by $\sqrt{2L}$ keeps the stream's scale independent of depth. For $L=6$: $0.02/\sqrt{12}=0.0058$.

No $\sqrt{d_\text{model}}$ embedding scaling (Chapter 9 Step 9): the usual reading is that it balanced embeddings against sinusoidal encodings of size ~1 (the paper states the scaling and gives no reason). We add no positional vectors, and the first RMSNorm removes scale anyway.

**➕ Add to `my_gpt.py`:**
```python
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
```

### 🔍 Line by line
- `@dataclass class GPTConfig`: `GPTConfig(vocab_size=104)` builds a config with the defaults; `GPTConfig(**dict)` rebuilds one from a saved dict. `vocab_size` has no default, so you can't forget it.
- `self.head.weight = self.embed.weight`: tying. `named_parameters()` lists the shared tensor once, under the first name (`embed.weight`), so `num_params()` counts it once and the init loop touches it once.
- The init loop: `p.dim() == 2` selects matrices (gains are 1-D and stay at 1). The second `if` re-draws `wo` and `w2` with the smaller std; the order inside the loop guarantees the small one wins.
- `new_cache()`: one empty dict per block. Pass the list to `forward` and it fills up.
- `start`: how many tokens the cache already holds, read from layer 0. The new tokens are at positions `start … start+T−1`, so we slice the RoPE tables there. Without a cache, `start = 0`.
- `self.head(self.norm(x))`: final norm, then logits. Softmax lives in the loss (Chapter 9 Step 9).

### Parameter count for this architecture
Chapter 8.12 counted the 2017 model. The recipe here has no biases, half-size K/V projections, three FFN matrices and 1-D norms:

| Part | Formula | Lab config ($V=104$, $d=128$, $H=4$, $H_{kv}=2$, $d_{kv}=64$, $d_\text{ff}=352$) |
|---|---|---|
| Embedding (tied with the head) | $Vd$ | 13,312 |
| Attention per layer | $2d^2+2dd_{kv}$ | 49,152 |
| SwiGLU per layer | $3dd_\text{ff}$ | 135,168 |
| Two RMSNorms per layer | $2d$ | 256 |
| **One layer** | $2d^2+2dd_{kv}+3dd_\text{ff}+2d$ | **184,576** |
| Final RMSNorm | $d$ | 128 |
| **Total** | $Vd + L(2d^2+2dd_{kv}+3dd_\text{ff}+2d)+d$ | $L=4$: **751,744**; $L=6$: **1,120,896** |

The $L=6$ model is what we train in Step 9. For comparison, Chapter 10's `TinyGPT` (4 layers, $d=128$, ReLU FFN $d_\text{ff}=512$, biases, LayerNorm) has about 0.8M parameters. Per layer, SwiGLU with $d_\text{ff}=352$ costs 3% more than a ReLU FFN with $d_\text{ff}=512$; GQA saves $2d(d-d_{kv})=16{,}384$.

### ✅ Checkpoint 6
```python
import torch
from my_gpt import GPT, GPTConfig

cfg = GPTConfig(vocab_size=50, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=96, max_seq_len=16)
model = GPT(cfg).eval()
idx = torch.randint(0, 50, (2, 10))
logits = model(idx)
print(logits.shape)                                      # torch.Size([2, 10, 50])
print(model.head.weight is model.embed.weight)           # True (tied)

idx2 = idx.clone(); idx2[:, 5] = (idx[:, 5] + 1) % 50    # change token 5
print(torch.allclose(model(idx2)[:, :5], logits[:, :5], atol=1e-5))    # True: 0..4 unchanged
print(torch.allclose(model(idx2)[:, 5:], logits[:, 5:], atol=1e-5))    # False: 5.. changed

V, d, L, dkv, dff = 50, 32, 2, 16, 96
print(model.num_params(), V * d + L * (2 * d * d + 2 * d * dkv + 3 * d * dff + 2 * d) + d)  # 26336 26336
print(GPT(GPTConfig(vocab_size=104)).num_params())                      # 751744
print(model.blocks[0].attn.wo.weight.std().item())                     # about 0.01 = 0.02 / sqrt(4)
print(list(model.state_dict().keys())[:3], len(list(model.buffers())))  # no 'cos'/'sin' in state_dict; 2 buffers
```

### 🐛 Common mistakes
- Forgetting `persistent=False`: `cos`/`sin` land in the checkpoint, and loading a checkpoint into a model with a different `max_seq_len` fails.
- Initializing *after* tying with `self.apply(...)` that visits both `embed` and `head`: harmless here (same tensor, drawn twice), but a bug if you tie *after* init and expect the embedding's init to survive.
- `start` computed from `len(cache)` (that's the number of layers, not tokens).

---

## Step 7: Sampling and `generate()`

### 🎯 What & why
Generation (Chapter 10.8): feed the prompt, take the logits at the **last** position, choose a token, append, repeat. Two things make it modern:
- **With the cache,** after the prompt we feed **one token per step** and the model attends over the cache: cost per step is $O(T)$ instead of $O(T^2)$. Step 10 measures the speedup.
- **Sampling controls.** Temperature $\tau$ divides the logits before softmax; top-k keeps the $k$ largest; top-p (nucleus) keeps the smallest set whose probability mass reaches $p$. Temperature 0 means greedy.

**Worked example** for top-p. Suppose the four probabilities, sorted, are $0.5, 0.333, 0.167, 0$ and $p=0.6$. Cumulative sums: $0.5, 0.833, 1.0, 1.0$. We drop a token if the mass *before* it already exceeds $p$: before-masses are $0, 0.5, 0.833, 1.0$, so tokens 3 and 4 are dropped and we sample among the first two (renormalized to $0.6, 0.4$). "Before it" rather than "including it" guarantees the top token always survives. For temperature, logits $(2, 1, 0)$ give probabilities $(0.665, 0.245, 0.090)$ at $\tau=1$, $(0.867, 0.117, 0.016)$ at $\tau=0.5$ and $(0.506, 0.307, 0.186)$ at $\tau=2$.

A context-window detail: RoPE tables have `max_seq_len` rows, so once the text is that long we must drop something. We restart the window from its last half (and rebuild the cache), the simplest "sliding window". Both paths (cache / no cache) see exactly the same window, which the checkpoint relies on.

**➕ Add to `my_gpt.py`:**
```python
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
```

### 🔍 Line by line
- `logits.topk(top_k).values[:, -1:]`: the $k$-th largest value per row; everything below it becomes $-\infty$ (probability 0 after softmax).
- Top-p works in sorted order, then `scatter`s the filtered logits back to their original columns: `order[b, j]` says which vocabulary id sits at sorted position j.
- `torch.multinomial(probs, 1)`: draw one id per row with those probabilities. `-inf` logits have probability exactly 0.
- `generate`: `x` is "what to feed next". With a cache it's just the newest token (`nxt`), because the cache remembers the rest; without a cache it's the whole window `out[:, start:]`.
- The window restart: when `out.size(1) - start` reaches `L`, move `start` so that `L // 2` tokens remain, clear the cache, and re-feed those tokens (one prefill of length $L/2$). For a 128-token window that happens every 64 generated tokens.
- Temperature is applied before top-k/top-p. Top-k's set doesn't depend on $\tau$ (it's a ranking), top-p's does.

### ✅ Checkpoint 7
```python
import torch
from my_gpt import GPT, GPTConfig, generate, sample_next

cfg = GPTConfig(vocab_size=50, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=96, max_seq_len=64)
model = GPT(cfg)
prompt = torch.randint(0, 50, (2, 5))
a = generate(model, prompt, 30, temperature=0, use_cache=True)
b = generate(model, prompt, 30, temperature=0, use_cache=False)
print(a.shape, torch.equal(a, b))                                # torch.Size([2, 35]) True
c = generate(model, prompt, 100, temperature=0)                  # crosses the 64-token window twice
print(c.shape, torch.equal(c, generate(model, prompt, 100, temperature=0, use_cache=False)))  # (2, 105) True

logits = torch.tensor([[3.0, 2.0, 1.0, 0.0]]).log()              # probabilities .5 .33 .17 0
print(sorted({sample_next(logits, top_k=2).item() for _ in range(100)}))     # [0, 1]
print(sorted({sample_next(logits, top_p=0.6).item() for _ in range(100)}))   # [0, 1]
print(sample_next(logits, temperature=0).item())                            # 0
```
(`torch.tensor([..., 0.0]).log()` gives a `-inf` logit for the last token, which is fine: probability 0.)

### 🐛 Common mistakes
- Feeding the whole sequence while also using the cache: the cached tokens are attended twice and positions are wrong. The cache-vs-no-cache test fails.
- `logits[:, -1]` forgotten: `sample_next` then gets (B, T, V) and `multinomial` complains.
- Top-p with `cumsum > p` instead of `cumsum - probs > p`: when the top token alone has probability above $p$ you'd drop everything and `multinomial` raises on an all-zero row.

> **Automatic checker:** copy `code/lab_gpt/checkpoints.py` next to your file and run `python checkpoints.py 7`. It runs stricter versions of Checkpoints 1–7 (and Step 8's once you have `train_gpt.py`).

---

## Step 8: Data: a character tokenizer and random windows

### 🎯 What & why
A language model needs a stream of token ids. We use the simplest tokenizer (Chapter 5.2): every distinct character is a token. The paper's text, with whitespace collapsed, has 39,652 characters and 104 distinct symbols. We split the first 90% for training and the last 10% for validation (the same split as `code/03_train_tiny_gpt.py`, so the losses are comparable), and train on **random windows** of `block_size` characters: input = the window, target = the window shifted one character to the left.

A shifted window consumes `block_size + 1` tokens. For `N` tokens and block length `T`, legal starts are `0` through `N-T-1`; the exclusive random upper bound is `N-T`. This also works when there is exactly one legal window.

**Worked example.** Text `hello world` has 8 distinct characters, sorted: `' ', 'd', 'e', 'h', 'l', 'o', 'r', 'w'` → ids 0…7, so `hello` encodes to `[3, 2, 4, 4, 5]`. A window `x = [3, 2, 4, 4]` (`hell`) has target `y = [2, 4, 4, 5]` (`ello`): at every position the target is the next character.

Now start the second file.

**➕ Add to `train_gpt.py`:**
```python
"""
train_gpt.py -- data pipeline (Step 8) and training loop (Step 9) for the
modern GPT of tutorial/19_build_a_modern_gpt.md.

    python train_gpt.py                          # ~40 s on 4 CPU threads
    python train_gpt.py --data my_book.txt       # any UTF-8 text file
    python train_gpt.py --steps 400 --stop-after 200
    python train_gpt.py --resume ckpt/last.pt --steps 400
"""

import argparse
import contextlib
import hashlib
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from my_gpt import GPT, GPTConfig, generate

SAMPLER_RECIPE = "shifted-windows-v2-inclusive-last"

DEFAULT_TXT = Path(__file__).resolve().parent.parent.parent / "paper" / "attention_is_all_you_need.txt"
```

`DEFAULT_TXT` points at the paper inside this repository (`code/lab_gpt/../../paper/`). In your own folder, pass `--data path/to/text.txt` instead, or edit the constant.

**➕ Add to `train_gpt.py`:**
```python
# ---- Step 8: character tokenizer and data pipeline ---------------------------
class CharTokenizer:
    def __init__(self, chars):
        self.chars = list(chars)                                   # id -> character
        self.stoi = {c: i for i, c in enumerate(self.chars)}       # character -> id

    @property
    def vocab_size(self):
        return len(self.chars)

    def encode(self, text):
        return [self.stoi[c] for c in text]                       # unknown characters raise KeyError

    def decode(self, ids):
        return "".join(self.chars[i] for i in ids)


def load_text(path):
    text = Path(path).read_text(encoding="utf-8")
    return " ".join(text.split())                                  # collapse all whitespace


def split_data(ids, val_fraction=0.1):
    data = torch.tensor(ids, dtype=torch.long)                     # (N,)
    n_train = int((1 - val_fraction) * len(data))
    return data[:n_train], data[n_train:]                          # first 90% / last 10%


def get_batch(data, block_size, batch_size, generator=None):
    ix = torch.randint(len(data) - block_size, (batch_size,), generator=generator)  # (B,) starts
    x = torch.stack([data[i:i + block_size] for i in ix])          # (B, T) inputs
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])  # (B, T) targets = inputs shifted by 1
    return x, y
```

### 🔍 Line by line
- `CharTokenizer(chars)` takes the **list of symbols**, not the text, so Step 9 can rebuild the same tokenizer from a checkpoint (`CharTokenizer(ckpt["chars"])`) without the training text.
- `encode` raises `KeyError` on a character it hasn't seen (a prompt with an emoji fails loudly). That's why `main()` checks its sampling prompt against `tok.stoi` before encoding it.
- `load_text` collapses newlines and runs of spaces to single spaces: the extracted paper text has lots of layout whitespace that would waste the model's capacity.
- `split_data`: a **contiguous** split, not a random one. Random character windows from the same paragraph in train and val would leak. (The last 10% of this paper is the reference list and figure captions, which are unlike the body, so validation loss is harsher than it would be on a bigger, homogeneous corpus. Chapter 10's baseline has the same handicap.)
- `get_batch`: `batch_size` random start indices; `x` and `y` are stacked slices. The `generator` argument lets Step 9 draw the **same** validation windows at every evaluation, so the validation curve isn't noisy.

### ✅ Checkpoint 8
```python
import torch
from train_gpt import CharTokenizer, load_text, split_data, get_batch

tok = CharTokenizer(sorted(set("hello world")))
print(tok.vocab_size, tok.encode("hello"), tok.decode(tok.encode("hello world")))   # 8 [3, 2, 4, 4, 5] hello world

text = load_text("attention_is_all_you_need.txt")          # or the path you chose
tok = CharTokenizer(sorted(set(text)))
train, val = split_data(tok.encode(text))
print(len(text), tok.vocab_size, len(train), len(val))     # 39652 104 35686 3966
x, y = get_batch(train, block_size=16, batch_size=4)
print(x.shape, torch.equal(x[:, 1:], y[:, :-1]))           # torch.Size([4, 16]) True
print(repr(tok.decode(x[0].tolist())), repr(tok.decode(y[0].tolist())))   # y is x shifted left by one
```

### Swapping in a subword tokenizer
Character tokens are fine for 40K characters. For real text use a subword tokenizer (Chapter 5.2): the training loop only needs `encode`, `decode` and `vocab_size`, so any object with those three works. Two drop-in options:
```python
# Hugging Face tokenizers (Chapter 11): GPT-2's BPE, vocab 50,257
from transformers import AutoTokenizer
hf = AutoTokenizer.from_pretrained("gpt2")
class HFTokenizer:
    vocab_size = hf.vocab_size
    def encode(self, text): return hf.encode(text)
    def decode(self, ids): return hf.decode(ids)
# 'Attention is all you need' -> [8086, 1463, 318, 477, 345, 761]   (verified)
```
(`tiktoken`, OpenAI's tokenizer library, has the same shape: `enc = tiktoken.get_encoding("gpt2"); enc.encode(text); enc.decode(ids); enc.n_vocab`. Not installed in this project's environment, so **(unverified)** here.) A BPE tokenizer can supply the same encode/decode interface, but it is not a drop-in checkpoint replacement: this trainer serializes character symbols and explicitly accepts only `tokenizer_type="char"`. A BPE trainer must save/reload its tokenizer files and type. Two consequences of a 50K vocabulary: the tied embedding becomes the biggest tensor ($50{,}257\times128=6.4$M parameters, six times the rest of our model), and you need far more text than one paper for it to learn anything; see Step 11.

---

## Step 9: The training script, line by line

The loop is still Chapter 3.7's four steps. What's new is everything around them, and each piece is what you'll find in nanoGPT, Llama's training code or any serious trainer:

| Piece | What it does | Where |
|---|---|---|
| AdamW with parameter groups | weight decay on matrices only | 9a |
| linear warmup + cosine decay | the modern schedule (replaces Eq. 3 of the paper) | 9a |
| gradient clipping at 1.0 | caps the gradient norm; survives rare huge batches | 9d |
| bf16 autocast | matmuls in 16-bit, 2× faster on CPU here, with fp32 fallback | 9b |
| periodic validation | fixed windows, averaged over 20 batches | 9c |
| best + last checkpoints, resume | `torch.save` of model, optimizer, step, config, tokenizer | 9c, 9d |
| gradient accumulation | bigger effective batch without more memory | 9d |

### 9a: Schedule and optimizer

**🎯** AdamW (derived in Chapter 18.3e; summarized in Chapter 10.4) is Adam with *decoupled* weight decay: in every step, each weight is additionally shrunk by `lr × weight_decay × w`, outside Adam's adaptive scaling (PyTorch applies this shrink just before the Adam update). That's a pull toward zero, which fights memorization. It makes no sense for the norm gains (they should sit near 1) or, by convention in many recipes, the embedding, so we put those in a group with `weight_decay=0`. The learning rate rises linearly for `warmup` steps, then follows half a cosine from `max_lr` down to `min_lr`.

**➕ Add to `train_gpt.py`:**
```python
# ---- Step 9a: learning-rate schedule and optimizer ---------------------------
def lr_at(step, max_lr, min_lr, warmup, total_steps):
    if step < warmup:
        return max_lr * (step + 1) / warmup                        # linear warmup
    progress = (step - warmup) / max(1, total_steps - warmup)      # 0 -> 1 after warmup
    return min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (max_lr - min_lr)  # cosine decay


def make_optimizer(model, lr, weight_decay, betas=(0.9, 0.95)):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if p.dim() >= 2 and name != "embed.weight":                # matrices: decay
            decay.append(p)
        else:                                                      # norm gains, embedding: no decay
            no_decay.append(p)
    groups = [{"params": decay, "weight_decay": weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=betas)
```

**🔍** The schedule with the lab's defaults (`max_lr` 1e-3, `min_lr` 1e-4, `warmup` 100, 300 steps), computed by `lr_at`:

| step | 0 | 49 | 99 | 100 | 150 | 200 | 250 | 299 |
|---|---|---|---|---|---|---|---|---|
| lr | 1.00e-5 | 5.00e-4 | 1.00e-3 | 1.00e-3 | 8.68e-4 | 5.50e-4 | 2.32e-4 | 1.00e-4 |

(The training log below prints the rate used at step `step`, labelled `step + 1`, so its numbers sit one step earlier on this curve.) Compare Chapter 10.5's Noam schedule: same warmup idea, but a cosine tail that ends at a chosen floor instead of $1/\sqrt{t}$ forever. `betas=(0.9, 0.95)`: Llama's choice ([LLaMA paper](https://arxiv.org/abs/2302.13971), §2.3); $\beta_2=0.95$ makes the second-moment estimate adapt faster than Adam's default 0.999 (Chapter 10.4 discusses the paper's 0.98). For the 6-layer model the groups hold 1,105,920 (decayed, 42 tensors) and 14,976 (not decayed: 13 gains + the embedding) parameters. nanoGPT decays the embedding too; with tied weights that also decays the output head. Either is defensible; the checkpoint doesn't care.

### 9b: bf16 autocast, with a fallback

**🎯** `torch.autocast` runs matrix multiplications in **bfloat16** (same exponent range as float32, 7 fraction bits instead of 23) and, on CUDA, runs reductions such as softmax in float32. On CPU (torch 2.14) our attention softmax stays bf16: a `scores.softmax(-1)` inside the context returns `torch.bfloat16` here, so we compute the loss from `logits.float()` ourselves. Weights stay float32; only the activations of chosen ops are cast. On CPU this needs torch ≥ 2.x with bf16 kernels; we test it once and fall back to float32 if anything fails.

**➕ Add to `train_gpt.py`:**
```python
# ---- Step 9b: mixed precision (bf16) with a safe fallback --------------------
def autocast_context(device, enabled=True):
    if not enabled:
        return contextlib.nullcontext()
    try:
        with torch.autocast(device_type=device, dtype=torch.bfloat16):
            y = torch.ones(2, 2, device=device) @ torch.ones(2, 2, device=device)
        assert y.dtype == torch.bfloat16
        return torch.autocast(device_type=device, dtype=torch.bfloat16)
    except Exception as e:                                         # old torch / unsupported device
        print(f"bf16 autocast not available on {device} ({e}); training in fp32")
        return contextlib.nullcontext()
```

**🔍** The returned object is a context manager you can enter repeatedly (`with ctx:`). `contextlib.nullcontext()` is a context manager that does nothing, so the training loop is written once. We measured on this machine (torch 2.14 CPU, 4 threads): a 1500-step run at peak lr 3e-3 (the third row of the table in 9d) took 168 s with bf16 and 338 s in fp32, with best validation losses 2.416 vs 2.426, i.e. the same within noise. The RMSNorm's `x.float()` (Step 1) and the `logits.float()` in the loss are the two places where we deliberately leave bf16.

### 9c: Evaluation and checkpoints

**➕ Add to `train_gpt.py`:**
```python
# ---- Step 9c: evaluation and checkpoints -------------------------------------
@torch.no_grad()
def estimate_loss(model, data, block_size, batch_size, n_batches, ctx, device="cpu"):
    model.eval()
    g = torch.Generator().manual_seed(1234)                        # same val windows every time
    losses = []
    for _ in range(n_batches):
        x, y = get_batch(data, block_size, batch_size, generator=g)
        x, y = x.to(device), y.to(device)
        with ctx:
            logits = model(x)                                      # (B, T, V)
        losses.append(F.cross_entropy(logits.float().flatten(0, 1), y.flatten()).item())
    model.train()
    return sum(losses) / len(losses)


def save_checkpoint(path, model, optimizer, step, best_val, tokenizer, training_state=None):
    torch.save({"config": asdict(model.cfg), "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "step": step,
                "best_val": best_val, "chars": tokenizer.chars,
                "tokenizer_type": "char", "training_state": training_state,
                "rng_cpu": torch.get_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}, path)


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device)
    if ck.get("tokenizer_type", "char") != "char":
        raise ValueError("This trainer requires a character tokenizer checkpoint")
    model = GPT(GPTConfig(**ck["config"])).to(device)
    model.load_state_dict(ck["model"])
    return model, CharTokenizer(ck["chars"]), ck
```

**🔍**
- `estimate_loss`: `model.eval()` / `model.train()` matter once you add dropout (Challenge 1). The seeded generator means every evaluation sees the **same** 20 × 32 windows; differences between evaluations are then due to the model, not the sample.
- `F.cross_entropy(logits.flatten(0, 1), y.flatten())`: (B, T, V) → (B·T, V) against (B·T,), exactly Chapter 9 Step 10c. `.float()` makes sure the softmax inside runs in fp32.
- A checkpoint is a plain dict: the **config** (so the right architecture can be rebuilt), the **weights**, the **optimizer state** (Adam's moments; needed to resume without a warmup bump), the **step**, the best validation loss, the **tokenizer type and symbol list**, CPU/CUDA RNG states, and normalized-data hash plus planned schedule/recipe. `torch.load` in recent PyTorch defaults to `weights_only=True`, which accepts exactly this kind of dict (tensors, numbers, strings, lists, dicts).
- `load_checkpoint` returns a ready model and tokenizer: `generate.py` and `look_inside.py` need nothing else.

### 9d: The loop

**➕ Add to `train_gpt.py`:**
```python
# ---- Step 9d: the training loop ----------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DEFAULT_TXT))
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--stop-after", type=int, default=None, help="stop at this update, preserving --steps schedule")
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--accum", type=int, default=1, help="gradient accumulation steps")
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--kv-heads", type=int, default=2)
    ap.add_argument("--d-ff", type=int, default=352)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--eval-batches", type=int, default=20)
    ap.add_argument("--out", default="ckpt")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--device", default="auto", help="cpu, cuda, or auto (cuda if available)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    print(f"device: {args.device}")

    text = load_text(args.data)
    training_state = {"sampler_recipe": SAMPLER_RECIPE, "data_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                      "preprocessing": "whitespace-collapse-v1", "val_fraction": 0.1,
                      **{k: getattr(args, k) for k in ("steps", "block", "batch", "accum",
                         "lr", "min_lr", "warmup", "weight_decay", "clip", "no_bf16")}}
    start_step, best_val = 0, float("inf")
    ck = None
    if args.resume:
        model, tok, ck = load_checkpoint(args.resume, args.device)
        if (ck.get("training_state") or {}).get("sampler_recipe") != SAMPLER_RECIPE:
            raise ValueError("Resume sampler recipe differs or is absent; use the historical code for continuation, or start a new run")
        if ck.get("training_state") is not None and ck["training_state"] != training_state:
            raise ValueError("Resume data/schedule/recipe differs from checkpoint; keep --steps fixed")
        if args.block > model.cfg.max_seq_len:
            raise ValueError("--block exceeds the resumed model context length")
        start_step, best_val = ck["step"], ck["best_val"]
        print(f"resumed from {args.resume}: step {start_step}, best val {best_val:.3f}")
    else:
        tok = CharTokenizer(sorted(set(text)))
        cfg = GPTConfig(vocab_size=tok.vocab_size, d_model=args.d_model, n_layers=args.layers,
                        n_heads=args.heads, n_kv_heads=args.kv_heads, d_ff=args.d_ff,
                        max_seq_len=args.block)
        model = GPT(cfg).to(args.device)
    train, val = split_data(tok.encode(text))
    print(f"{len(text):,} characters, vocab {tok.vocab_size}; train {len(train):,} / val {len(val):,} tokens")
    print(f"model: {model.num_params():,} parameters; "
          f"{args.batch * args.block * args.accum:,} tokens per step")
    opt = make_optimizer(model, args.lr, args.weight_decay)
    ctx = autocast_context(args.device, enabled=not args.no_bf16)
    if ck is not None:
        opt.load_state_dict(ck["optimizer"])
        if "rng_cpu" in ck:
            torch.set_rng_state(ck["rng_cpu"].cpu())
        if args.device.startswith("cuda") and ck.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all([state.cpu() for state in ck["rng_cuda"]])
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    end_step = min(args.steps, args.stop_after) if args.stop_after is not None else args.steps
    if end_step <= start_step:
        raise ValueError("Requested stop must be after the checkpoint step")
    if ck is not None and not (out_dir / "best.pt").exists():
        best_val = float("inf")  # track best in this output directory; never mislabel last as best

    print(f"{'step':>5} {'train':>7} {'val':>7} {'lr':>8} {'time':>6}")
    t0 = time.time()
    model.train()
    for step in range(start_step, end_step):
        lr = lr_at(step, args.lr, args.min_lr, args.warmup, args.steps)
        for group in opt.param_groups:
            group["lr"] = lr
        for _ in range(args.accum):
            x, y = get_batch(train, args.block, args.batch)
            x, y = x.to(args.device), y.to(args.device)
            with ctx:
                logits = model(x)                                              # 1. forward (bf16)
            loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten())  # 2. loss (fp32)
            (loss / args.accum).backward()                                     # 3. backward
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)          # 4. clip
        opt.step()                                                             # 5. update
        opt.zero_grad(set_to_none=True)
        if (step + 1) % args.eval_every == 0 or step + 1 == end_step:
            val_loss = estimate_loss(model, val, args.block, args.batch, args.eval_batches, ctx, args.device)
            flag = ""
            if val_loss < best_val:
                best_val, flag = val_loss, "  *best"
                save_checkpoint(out_dir / "best.pt", model, opt, step + 1, best_val, tok, training_state)
            save_checkpoint(out_dir / "last.pt", model, opt, step + 1, best_val, tok, training_state)
            print(f"{step + 1:5d} {loss.item():7.3f} {val_loss:7.3f} {lr:8.2e} {time.time() - t0:5.0f}s{flag}")

    model, tok, ck = load_checkpoint(out_dir / "best.pt", args.device)
    print(f"best val loss {ck['best_val']:.3f} (perplexity {math.exp(ck['best_val']):.1f}) at step {ck['step']}")
    prompt_text = "The Transformer "
    if any(c not in tok.stoi for c in prompt_text):
        prompt_text = text[:min(16, args.block)]
    prompt = torch.tensor([tok.encode(prompt_text)], device=args.device)
    sample = generate(model, prompt, 200, temperature=0.7, top_k=10)
    print("\n--- sample (temperature 0.7, top-k 10) ---\n" + tok.decode(sample[0].tolist()))


if __name__ == "__main__":
    main()
```

**🔍**
- `argparse`: every knob is a command-line flag with the lab's default, so the experiments below are one-liners.
- `--device auto` picks `cuda` when a GPU is available (a DGX Spark, for instance) and `cpu` otherwise; the script prints which one it chose. All the numbers below are from CPU runs.
- `max_seq_len=args.block`: the RoPE table is as long as the training window. (RoPE can in principle run past it, but positions the model never trained on generalize badly; see Chapter 12.6 on context extension.)
- **Resume** restores model, optimizer moments, step and RNG state, verifies normalized-data hash and recipe, and builds the optimizer on the loaded model. Keep the original planned `--steps` fixed; use `--stop-after` to interrupt early. New checkpoints record `SAMPLER_RECIPE` in `training_state` and reject a changed cosine horizon or an absent/different sampler recipe before updates or output creation. Old checkpoints still load for inference. Continue a historical run with its original code and environment, or begin a new v2 run. The lesson parity and interoperability checks (local/historical artifact omitted) verify that the code assembled from these blocks follows the production policy.
- `for group in opt.param_groups: group["lr"] = lr`: we set the learning rate by hand each step instead of using a scheduler object. Simpler to read, nothing to save in the checkpoint.
- **Gradient accumulation**: `--accum 4` runs 4 micro-batches, each contributing `loss / 4` to the gradients, before one optimizer step: the same update as a 4× bigger batch, using the memory of one.
- `clip_grad_norm_(…, 1.0)`: if the gradient's global norm exceeds 1, scale the whole gradient down to norm 1. Cheap insurance against a rare bad batch blowing up the weights.
- `zero_grad(set_to_none=True)`: frees the gradient tensors instead of zeroing them; slightly faster.
- The training `loss` printed is the loss of the **last** micro-batch (noisy); the validation loss is the number to watch.
- At the end we reload **best.pt**, not the final weights (early stopping, Chapter 10.10), and print a sample.

### ✅ Run it
```bash
OMP_NUM_THREADS=4 python train_gpt.py --data attention_is_all_you_need.txt
```
Measured here (torch 2.14 CPU, 4 threads):
```
device: cpu
39,652 characters, vocab 104; train 35,686 / val 3,966 tokens
model: 1,120,896 parameters; 4,096 tokens per step
 step   train     val       lr   time
   50   3.058   3.141 5.00e-04     3s  *best
  100   2.384   2.655 1.00e-03     6s  *best
  150   1.882   2.414 8.73e-04    10s  *best
  200   1.331   2.279 5.57e-04    13s  *best
  250   1.211   2.277 2.37e-04    16s  *best
  300   1.029   2.328 1.00e-04    19s
best val loss 2.277 (perplexity 9.7) at step 250

--- sample (temperature 0.7, top-k 10) ---
The Transformer positions to the sub-layers, we training a sentence, results and in mider addition for alposed and including to each as the differant and the attention, model inceemly to other the dimension is the in
```

**Compare with Chapter 10.10.** `code/03_train_tiny_gpt.py` (0.8M parameters, post-2017 blocks with pre-LN, dropout 0.2, AdamW at 3e-3) reached its best validation loss of **2.431** (perplexity 11.4) at step 900, about two minutes into its run on the machine that timed this chapter. (Chapter 10.10's later rerun on another workstation shows 2.419 at step 900, after 323 s; the second decimal varies between runs.) This model reaches **2.277** (perplexity 9.7) at step 250, after 16 s (22 s in a second run on a busier machine): a lower loss, in roughly an eighth of the time, on exactly the same data split and with the same 4,096 tokens per step. We did not run a careful ablation of *which* ingredient matters most, and the comparison is between two complete recipes, not a controlled experiment.

What we did measure (all 1,120,896-parameter models unless stated, block 128, batch 32, bf16, same split, `--min-lr` set to one tenth of the peak in every row; best validation loss over the run):

| change from the defaults | best val | at step | wall time to best |
|---|---|---|---|
| defaults (lr 1e-3 → 1e-4, 300 steps) | 2.277 | 250 | 16 s |
| peak lr 3e-3, 500 steps | 2.396 | 200 | 21 s |
| peak lr 3e-3, 1500 steps | 2.416 | 200 | 28 s |
| peak lr 5e-4, 500 steps | 2.281 | 350 | 40 s |
| lr 1e-3, weight decay 0.5, 500 steps | 2.278 | 200 | 29 s |
| lr 1e-3, smaller model (d 96, 4 layers, `--d-ff 256`, 416,352 params), 400 steps | 2.315 | 300 | 19 s |
| lr 3e-3, block 256 (8,192 tokens/step), 1000 steps | 2.453 | 100 | 30 s |

The peak learning rate matters most on this tiny dataset; 3e-3 (Chapter 10's value) overshoots. Everything else is within a few hundredths.

Read this table as evidence for the 🧠 question (which ingredient deserves credit for a lower loss?). Changing one knob per row is the right move: each row isolates one change from the defaults. But every row is a single seed, and the column is the *best* validation loss over the run, a checkpoint-selection choice. "Within a few hundredths" has no error bar to compare against, so the table cannot tell you whether 2.277 versus 2.281 is a difference at all. It rules out nothing finer than the learning-rate effect. The 🔬 Do block asks the learning-rate question again with paired seeds, a fixed budget and the *final* loss.

**The overfitting lesson, again.** 35,686 training characters and 4,096 characters per step: 300 steps is already 34 passes over the text. Keep going and the model memorizes the paper. The same defaults with `--steps 1500 --eval-every 100`:
```
 step   train     val       lr   time
  100   2.384   2.655 1.00e-03     8s  *best
  200   1.334   2.301 9.89e-04    16s  *best
  300   0.838   2.449 9.56e-04    25s
  400   0.480   2.815 9.02e-04    33s
  500   0.297   3.063 8.31e-04    40s
  600   0.251   3.329 7.46e-04    48s
  700   0.181   3.502 6.51e-04    56s
  800   0.163   3.650 5.51e-04    62s
  900   0.135   3.778 4.51e-04    69s
 1000   0.110   3.777 3.56e-04    75s
 1100   0.118   3.846 2.70e-04    82s
 1200   0.094   3.926 1.99e-04    88s
 1300   0.103   3.982 1.45e-04    94s
 1400   0.095   4.017 1.12e-04   100s
 1500   0.094   3.982 1.00e-04   107s
best val loss 2.301 (perplexity 10.0) at step 200
```
Training loss 0.094 at step 1500, validation loss 3.982 (peak 4.017 at step 1400): the model can recite the training text and has become *worse* at everything else. With dropout at 0 the modern recipe has no built-in defence except data; `best.pt` (early stopping) is ours. Challenge 1 lets you see how much dropout buys here.

**Why this matters for any comparison you run.** This one run scores 2.301 at step 200 and 3.982 at step 1500, so a comparison taken at step 200 and one taken at step 1500 could rank it very differently against another setting. "Which setting is better?" therefore has no answer until you fix *when* you measure. A study must state its update budget and whether it reports the best or the final checkpoint, and must hold both fixed across arms. The 🔬 Do block does this, which is why its answer comes with a budget attached.

### ✅ Resume from a checkpoint
```bash
python train_gpt.py --data attention_is_all_you_need.txt --steps 400 --stop-after 200
python train_gpt.py --data attention_is_all_you_need.txt --resume ckpt/last.pt --steps 400
```

The following is a historical transcript from the old schedule-extension demonstration. It is not output of the corrected stop/resume commands above; that old path did not update the loaded model. The CPU regression now checks 20 uninterrupted updates against 10 plus 10 resumed updates.

```
device: cpu
39,652 characters, vocab 104; train 35,686 / val 3,966 tokens
model: 1,120,896 parameters; 4,096 tokens per step
resumed from ckpt/last.pt: step 300, best val 2.277
 step   train     val       lr   time
  350   1.059   2.328 1.63e-04     3s
  400   0.996   2.328 1.00e-04     6s
best val loss 2.277 (perplexity 9.7) at step 250

--- sample (temperature 0.7, top-k 10) ---
The Transformer const and the path of the the model architectures are propending. Attention with a the consider our best of the perform positions in the exterence in model are input and input and is model to input la
```
In that historical run `--steps` changed from 300 to 400, so the cosine tail was recomputed and the learning rate jumped up before decaying again. The validation loss is 2.328 at steps 300, 350 and 400: the symptom of the old bug, in which the optimizer did not update the loaded model. The current script refuses a changed `--steps` on resume; interrupt with `--stop-after` as above.

### ✅ Generate
Create `generate.py`:

**➕ Add to `generate.py`:**
```python
"""
generate.py -- sample text from a checkpoint saved by train_gpt.py.

    python generate.py --prompt "The Transformer " --tokens 300 --temperature 0.7 --top-k 10
    python generate.py --top-p 0.9
    python generate.py --bench            # time generation with vs without the KV cache
"""

import argparse
import time

import torch

from my_gpt import generate
from train_gpt import load_checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt/best.pt")
    ap.add_argument("--prompt", default="The Transformer ")
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--bench", action="store_true")
    args = ap.parse_args()

    model, tok, ck = load_checkpoint(args.ckpt)
    print(f"loaded {args.ckpt}: step {ck['step']}, val loss {ck['best_val']:.3f}, "
          f"{model.num_params():,} parameters")
    prompt = torch.tensor([tok.encode(args.prompt)])                # (1, T0)

    if args.bench:                                                  # greedy, so both paths agree
        for use_cache in (False, True):
            t0 = time.time()
            out = generate(model, prompt, args.tokens, temperature=0, use_cache=use_cache)
            dt = time.time() - t0
            print(f"cache={str(use_cache):5s} {args.tokens} tokens in {dt:5.2f}s "
                  f"({args.tokens / dt:6.1f} tok/s)   {tok.decode(out[0, -40:].tolist())!r}")
        return

    torch.manual_seed(args.seed)
    out = generate(model, prompt, args.tokens, temperature=args.temperature,
                   top_k=args.top_k, top_p=args.top_p, use_cache=not args.no_cache)
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
```

Three samples from `best.pt` (seeds and settings as shown; your text will differ unless you match them exactly):
```
$ python generate.py --prompt "The Transformer " --tokens 300 --temperature 0.7 --top-k 10
The Transformer this output sequence beam models and positions the sequence models and constive attention forming and output compution of sequential positions in the attention positions in convolution is been and been model are output layer computation in a single convolutional recurrent and musly position plicted
```
```
$ python generate.py --prompt "In this work" --tokens 300 --temperature 0.8 --top-p 0.9 --seed 1
In this work is the is a sequence models are convolution is memory which as also conver factic output attention model architecture. We improximate for large the attention on representation of the training our that in since state-of-the-art models and the input and output positions ensiderate an excoder and conv
```
```
$ python generate.py --prompt "Attention" --tokens 120 --temperature 0
Attention with discuss in the presents and the sequence of the sequence of the sequence models and the sequence of the sequence m
```
Spelling, word boundaries, the paper's vocabulary ("attention", "sequence", "model") and some phrases are there; meaning is not, and greedy decoding falls into loops (Chapter 10.8 explains why sampling exists). That's a 1M-parameter model trained for 19 seconds on 36K characters. The architecture is the same as a production LLM's; the data and size are off by a factor of a million (Chapter 12.11).

Run the repository's contracts for this script (goldens, real resume, bounded training) in [Chapter 62 §§62.4](62_project_test_and_eval_suite_for_this_repo.md#624-make-cache-and-checkpoint-regressions-explainable)–62.5.

---

## Step 10: Look inside

### Attention patterns
Create `look_inside.py`. It runs a short string through `best.pt`, then prints, for every layer and head, the average weight each token puts on **itself**, on the **previous token**, and on the **first token**, followed by the full matrices for a few heads.

**➕ Add to `look_inside.py`:**
```python
"""
look_inside.py -- print the attention patterns of a trained checkpoint on a
short string (Step 10 of tutorial/19_build_a_modern_gpt.md).

    python look_inside.py --ckpt ckpt/best.pt --text "attention is all"
"""

import argparse

import torch

from train_gpt import load_checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt/best.pt")
    ap.add_argument("--text", default="attention is all")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--heads", type=int, nargs="*", default=[0, 1])
    args = ap.parse_args()

    model, tok, _ = load_checkpoint(args.ckpt)
    model.eval()
    idx = torch.tensor([tok.encode(args.text)])                   # (1, T)
    with torch.no_grad():
        model(idx)
    chars = list(args.text)
    T = len(chars)

    # Summary over all layers and heads: where does the weight go, on average?
    print(f"{'layer':>5} {'head':>4} {'self':>6} {'prev':>6} {'first':>6}   (mean attention weight)")
    for L, block in enumerate(model.blocks):
        w = block.attn.attn_weights[0]                               # (H, T, T)
        for h in range(w.size(0)):
            on_self = w[h].diagonal().mean().item()
            on_prev = w[h].diagonal(-1).mean().item()                # token t -> t-1
            on_first = w[h, 1:, 0].mean().item()                     # token t -> position 0
            print(f"{L:5d} {h:4d} {on_self:6.2f} {on_prev:6.2f} {on_first:6.2f}")

    # Full matrices for the requested layer/heads
    for h in args.heads:
        w = model.blocks[args.layer].attn.attn_weights[0, h]         # (T, T)
        print(f"\nlayer {args.layer}, head {h}: rows = query char, columns = key char")
        print("     " + " ".join(f"{c:>4}" for c in chars))
        for i in range(T):
            row = " ".join(f"{w[i, j].item():4.2f}" if j <= i else "   ." for j in range(T))
            print(f"{chars[i]:>4} {row}")


if __name__ == "__main__":
    main()
```
`w[h].diagonal(-1)` is the sub-diagonal: entry $(t, t-1)$ for every $t\ge1$. `w[h, 1:, 0]` is column 0 (the first token) for every query but the first.

```
$ python look_inside.py --text "attention is all you need" --layer 0 --heads 0 1 2 3
layer head   self   prev  first   (mean attention weight)
    0    0   0.32   0.61   0.04
    0    1   0.26   0.46   0.05
    0    2   0.13   0.36   0.06
    0    3   0.17   0.22   0.09
    1    0   0.23   0.15   0.10
    1    1   0.17   0.11   0.16
    1    2   0.12   0.27   0.12
    1    3   0.16   0.21   0.10
    2    0   0.10   0.10   0.16
    2    1   0.22   0.15   0.13
    2    2   0.26   0.23   0.04
    2    3   0.24   0.21   0.05
    3    0   0.17   0.26   0.06
    3    1   0.17   0.33   0.05
    3    2   0.14   0.23   0.08
    3    3   0.19   0.29   0.09
    4    0   0.23   0.40   0.05
    4    1   0.22   0.29   0.07
    4    2   0.26   0.54   0.03
    4    3   0.27   0.58   0.02
    5    0   0.19   0.24   0.06
    5    1   0.24   0.29   0.05
    5    2   0.08   0.28   0.10
    5    3   0.08   0.36   0.11

layer 0, head 0: rows = query char, columns = key char
        a    t    t    e    n    t    i    o    n         i    s         a    l    l         y    o    u         n    e    e    d
   a 1.00    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .
   t 0.86 0.14    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .
   t 0.07 0.68 0.25    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .
   e 0.00 0.12 0.54 0.34    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .
   n 0.00 0.00 0.01 0.96 0.03    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .
   t 0.00 0.00 0.00 0.23 0.01 0.76    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .
   i 0.00 0.00 0.00 0.00 0.00 0.73 0.27    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .
   o 0.00 0.00 0.00 0.00 0.00 0.03 0.90 0.07    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .
   n 0.00 0.00 0.00 0.00 0.00 0.00 0.01 0.98 0.01    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .
     0.00 0.01 0.02 0.01 0.00 0.00 0.01 0.16 0.06 0.72    .    .    .    .    .    .    .    .    .    .    .    .    .    .    .
   i 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.86 0.13    .    .    .    .    .    .    .    .    .    .    .    .    .    .
   s 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.01 0.91 0.08    .    .    .    .    .    .    .    .    .    .    .    .    .
     0.00 0.00 0.00 0.00 0.01 0.02 0.01 0.00 0.00 0.00 0.20 0.15 0.61    .    .    .    .    .    .    .    .    .    .    .    .
   a 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.01 0.90 0.09    .    .    .    .    .    .    .    .    .    .    .
   l 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.01 0.89 0.09    .    .    .    .    .    .    .    .    .    .
   l 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.01 0.00 0.03 0.00 0.00 0.00 0.19 0.38 0.39    .    .    .    .    .    .    .    .    .
     0.00 0.00 0.01 0.02 0.00 0.00 0.00 0.00 0.01 0.04 0.01 0.00 0.00 0.00 0.09 0.30 0.52    .    .    .    .    .    .    .    .
   y 0.00 0.00 0.00 0.02 0.01 0.00 0.00 0.00 0.00 0.01 0.03 0.01 0.01 0.01 0.05 0.16 0.65 0.01    .    .    .    .    .    .    .
   o 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.01 0.01 0.00 0.00 0.00 0.09 0.00 0.88    .    .    .    .    .    .
   u 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.92 0.07    .    .    .    .    .
     0.01 0.00 0.00 0.00 0.00 0.00 0.01 0.01 0.00 0.00 0.00 0.00 0.01 0.01 0.01 0.00 0.00 0.00 0.11 0.31 0.50    .    .    .    .
   n 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.02 0.00 0.00 0.00 0.00 0.00 0.00 0.02 0.00 0.00 0.03 0.85 0.08    .    .    .
   e 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.01 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.01 0.11 0.02 0.85    .    .
   e 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.88 0.12    .
   d 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.01 0.00 0.00 0.00 0.06 0.91 0.00
```
What we observe in **this** checkpoint (yours will differ in detail; describe what you see):
- **Previous-token heads.** Layer 0, head 0 puts on average 0.61 of its weight on the character just before the query (column `prev`) and only 0.04 on the first character; half of its rows (12 of 24) put 0.85–0.98 on the previous character (`n` after `e`: 0.96; `n` after `o`: 0.98; `u` after `o`: 0.92). Head 1 of layer 0 (0.46) and heads 2–3 of layer 4 (0.54, 0.58) do the same. For a character model this is the obvious first thing to learn: bigram statistics.
- **No first-token sink.** Large language models often park spare attention on the first token (a "sink"). Here the `first` column never exceeds 0.16 (layer 1 head 1, layer 2 head 0). We do not observe sinks in this model; whether that is due to its size, its training length or the character vocabulary we did not test. (Chapter 20.4 measures strong sinks in GPT-2, and 20.11 finds none in Chapter 10's small char GPT either.)
- **Word-boundary heads deeper down.** Run `--layer 5 --heads 0 1`: at a space, or at the first letter of a word, these heads put most of their weight on the **last character of the previous word** (the space after "is" sends 0.97 and 0.98 to `s`; the `a` of "all" sends 0.54 and 0.91 to `s`). A cautious reading: by layer 5 some heads read the previous word's ending, which is useful for predicting the next word's start. We only looked at one string; check a few more before believing any story about what a head "does".

### KV-cache speedup
```
$ python generate.py --bench --tokens 256
loaded ckpt/best.pt: step 250, val loss 2.277, 1,120,896 parameters
cache=False 256 tokens in  0.39s ( 662.4 tok/s)   's in the presents of the sequence models'
cache=True  256 tokens in  0.14s (1876.4 tok/s)   's in the presents of the sequence models'
```
The cache makes generation of 256 characters **2.8× faster** here (0.14 s vs 0.39 s; a second measurement on a busier moment gave 0.18 s vs 0.69 s, 3.8×). Both paths print the same text, as they must for greedy decoding. Without the cache, step $t$ recomputes attention over all $t$ tokens ($O(t^2d)$ per step, $O(T^3d)$ total for growing context, Chapter 10.8); with it, each step processes one token against a growing cache ($O(td)$ per step, $O(T^2d)$ total). The window restart at 128 tokens (Step 7) costs one 64-token prefill each time, so the growing-context asymptotic ratio does not apply to this bounded-window benchmark. At fixed window size, both paths have total work linear in generated length, with different constants; hardware and workload determine the speedup.

---

## Step 11: Scaling knobs

Everything you'd change to grow this model, and what it costs. Parameter counts use the formula from Step 6 with a 50,257-token BPE vocabulary (Step 8), computed by the formula, not trained here.

The capstone's Run A applies these knobs to a real scaling study: [Chapter 37 §§37.3](37_capstone_training_runs.md#373-run-a-make-the-small-model-lr-comparison-fair)–37.5.

| knob | lab (1.1M) | ~10M | ~100M (GPT-2 small-like) | what it changes |
|---|---|---|---|---|
| `--d-model` | 128 | 384 | 768 | width; parameters per layer grow with $d^2$ (Chapter 8.12) |
| `--layers` | 6 | 6 | 12 | depth; init scale $1/\sqrt{2L}$ keeps the residual stream stable |
| `--heads` / `--kv-heads` | 4 / 2 | 6 / 2 | 12 / 4 | $D_k=d/H$ is 32–64; KV cache shrinks by $H/H_{kv}$ |
| `--d-ff` | 352 | 1024 | 2048 | $\approx\frac83 d$, rounded up to a multiple of 32 |
| non-embedding parameters | 1.1M | 9.4M | 75.5M | $L(2d^2+2dd_{kv}+3dd_\text{ff}+2d)$ |
| embedding (BPE vocab 50,257) | 13K (chars) | 19.3M | 38.6M | $Vd$, tied; dominates at small $d$ |
| `--block` (context) | 128 | 512 | 1024 | attention cost $\propto T^2$ per layer; KV cache $\propto T$ |
| tokens per step (`--batch × --block × --accum`) | 4K | 64K (e.g. 16 × 512 × 8) | 500K | bigger batches allow a higher lr; `--accum` keeps memory fixed |
| data | 36K chars | ≥ 200M tokens | ≥ 2B tokens | rule of thumb from Chapter 12.11: ~20 tokens per parameter |
| time on this CPU | 19 s | hours | not practical | |

Use `GPT(GPTConfig(vocab_size=50257, d_model=384, n_layers=6, n_heads=6, n_kv_heads=2, d_ff=1024)).num_params()` to check the middle column (28,740,864 in total with the embedding; the right column gives 114,114,048) before you launch anything. The one thing *not* to scale by hand is the learning rate: larger models want a *smaller* peak (6e-4 for a GPT-2-small-sized model in [GPT-3's Table 2.1](https://arxiv.org/abs/2005.14165) and nanoGPT's recipe; Llama-7B: 3e-4; see Chapter 18.11), and a longer warmup (1–2K steps).

**On a GPU (subsequently measured in Chapter 32 §32.9):** `--device cuda` is already wired in; `autocast_context("cuda")` enables bf16 where the GPU supports it (`torch.cuda.is_bf16_supported()` answers `True` at once for CUDA compute capability 8.0 or higher, the A100 and RTX 30 generation onward). Two changes measured there are: `model = torch.compile(model)` after construction (fuses the small ops of RMSNorm, RoPE and SwiGLU into bigger kernels), and replacing the hand-written scores/softmax in Step 3 with `F.scaled_dot_product_attention(q, k, v, is_causal=True)` (training, no cache) so PyTorch can use a FlashAttention kernel (Chapter 12.8); an explicit `attn_mask` rules that kernel out, so a cached prefill falls back to another implementation. Keep the hand-written version for `attn_weights` when you want to look inside. Chapter 32 §32.9 measures about 315K tok/s with SDPA plus compilation for the 10M configuration; speedup depends on shape and workload.

---

## 🏆 Challenges

1. **Dropout.** Add `nn.Dropout(p)` after the attention output, after the SwiGLU output and on the embeddings (Chapter 9 Step 4 shows the placement), with `--dropout 0.2`. Does the best validation loss improve on the paper text? At what step is it reached? (Chapter 10's TinyGPT used 0.2.)
2. **Learned absolute positions instead of RoPE.** Add `nn.Embedding(max_seq_len, d_model)` added to the token embeddings, and remove `apply_rope`. Compare validation loss at 300 steps, then compare generation quality past the training window with `--tokens 400` on a `--block 64` model. Chapter 8.6 and 12.6 predict which breaks first.
3. **KV-head sweep.** Train with `--kv-heads 4` (plain MHA), `2` (the default) and `1` (multi-query). Report parameters, best validation loss and `--bench` tokens/s. How much does the cache shrink (Step 3's formula) and does it matter at this size?
4. **Bigger text.** Download a public-domain book (Project Gutenberg's *Pride and Prejudice* is ~700K characters), train `--steps 2000 --block 256`, and watch the validation loss keep falling instead of turning around. Then switch to the GPT-2 tokenizer (Step 8) and compare loss *per character* (divide the per-token loss by the average token length), the only fair comparison across tokenizers.
5. **Speculative decoding (sketch).** Train a second, tiny model (`--d-model 64 --layers 2`) as a *draft*. Generation loop: the draft proposes $k=4$ greedy tokens; the big model scores the prompt + 4 proposals in **one** forward pass (that's why it's fast); accept proposals from the left until the first one the big model would not have chosen greedily, then take the big model's token there. Verify that the output equals the big model's greedy output exactly, and count how many big-model forward passes you saved.
6. **Port Chapter 9's encoder–decoder to this recipe.** Keep Chapter 9's structure (encoder, cross-attention, decoder) but swap in RMSNorm pre-norm, SwiGLU, no biases and RoPE in both self-attentions (cross-attention gets no RoPE: queries and keys live in different sequences). Train it on digit reversal with Chapter 9's `train_reverse.py`. Does it reach 100% faster?
7. **Weight decay on the embedding.** Change `make_optimizer` to decay the embedding too (nanoGPT's choice). Any difference at 300 steps? At 1500?
8. **Rebuild from memory.** Close this chapter. In a fresh folder, write `my_gpt.py` again from the step list at the top. Check it with `checkpoints.py 7`.

---

### 🔬 Do: an experiment, end to end

**Research move: a paired-seed comparison at a stated budget, then a one-variable follow-up.** Each seed trains both learning rates from the same initial weights on the same windows, so the per-seed difference cancels most seed noise. The follow-up changes only the update budget, which is the one thing the 🧠 question says the ranking might depend on.

**Hypothesis:** a learning-rate ranking depends on the training budget. **Prediction:** the direction you wrote in 🧠 for the paired difference (peak 0.003 minus 0.001) after 100 updates. Add a threshold before you run, for example "the mean paired difference is below −0.02 nats", and write both in `work/chapters/ch19/log.md`.

**Design.** Reuse `GPT`, `get_batch`, `make_optimizer` and `lr_at` from this chapter. Change only peak rate, with the floor always one tenth of peak. Use width 64, two layers, four query/two KV heads, FFN 176 (99,136 parameters), fp32, batch 8, context 32, 100 updates and ten warmup updates. Seeds 0–2 give paired initial weights and identical training windows; validation uses 32 fixed windows from the chapter's contiguous holdout. Compare final losses, without selecting the best intermediate checkpoint (the overfitting run in Step 9 shows why).

**Metric:** final validation loss in nats per character (`val_nats`). **Error bar and variance source:** three paired seeds; report the three paired differences, their mean and their sample standard deviation (the analysis command below computes them). With three pairs, the SD is a rough description of spread, not a confidence interval.

**[run here]** on your CPU (about 2 s; no downloads). The driver is CPU-only by design: at 99K parameters the Spark would add speed, not evidence. Author evidence lives in `runs/research/reference/ch19/reference/`; your run goes to `my_run/`:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch19_lr_sweep.py --out work/chapters/ch19/my_run
.venv/bin/python -c "import json,statistics as s;r=json.load(open('work/chapters/ch19/my_run/results.json'));v={(x['seed'],x['peak_lr']):x['val_nats'] for x in r};d=[round(v[k,0.003]-v[k,0.001],6) for k in (0,1,2)];print('paired 0.003-0.001:',d,'mean',round(s.mean(d),6),'sd',round(s.stdev(d),6))" | tee work/chapters/ch19/my_run/paired.txt
```

Historical v1 reference output **[run here]**: x86 CPU, four threads; complete rows, not a selected best seed (`runs/research/reference/ch19/reference/raw.txt`):

```text
seed | peak_lr | steps | val_nats
0 | 0.001 | 100 | 3.338301
0 | 0.003 | 100 | 3.233762
1 | 0.001 | 100 | 3.238509
1 | 0.003 | 100 | 3.204561
2 | 0.001 | 100 | 3.222442
2 | 0.003 | 100 | 3.18826
```

Use this results-table template: `arm/seed | prediction | measured value (units) | baseline difference | interpretation`. Keep the driver's full table and manifest beside your filled table; `--smoke` is a code check, not reference evidence. Compare sampler versions and `manifest.json` hashes before comparing rows. The table above is the preserved v1 reference. The v2 record (local/historical artifact omitted) contains all six refreshed rows; a different CPU build may also cause small numerical differences.

**The follow-up (one changed variable: the budget).** The 100-update result alone cannot test "the ranking depends on budget". Rerun both rates at 100 and at 1,000 updates with the chapter's own `train_gpt.py`, same model, same seeds, final loss on its fixed validation windows (about 30 s for all twelve runs on a laptop CPU):

```bash
mkdir -p work/chapters/ch19/my_run/budget
for steps in 100 1000; do for lr in 0.001 0.003; do for s in 0 1 2; do
  OMP_NUM_THREADS=4 .venv/bin/python code/lab_gpt/train_gpt.py --device cpu --no-bf16 \
    --d-model 64 --layers 2 --heads 4 --kv-heads 2 --d-ff 176 --block 32 --batch 8 --warmup 10 \
    --steps $steps --eval-every $steps --lr $lr --min-lr $(.venv/bin/python -c "print($lr/10)") --seed $s \
    --out work/chapters/ch19/my_run/budget/ckpt/$steps-$lr-$s | grep "best val" | sed "s/^/steps=$steps lr=$lr seed=$s /"
done; done; done | tee work/chapters/ch19/my_run/budget/summary.txt
```

With `--eval-every` equal to `--steps` there is exactly one evaluation, so "best val" is the final loss. **[run on the Spark]** (optional): the same loop with `--device cuda`, wrapped as `flock ~/file.transformer/.gpu.lock timeout 600 bash -c '…'`. GPU kernels are not bit-identical to the CPU path, so compare Spark rows with Spark rows; there is no author reference for either budget, and your rows are the first.

**What would change your mind:** if the 1,000-update paired differences have the same sign and similar size as the 100-update ones in every seed, the hypothesis "the ranking depends on budget" is refuted for this model, and the higher rate is simply better here. If the sign reverses in all three seeds, a universal rate recommendation is refuted and the recommendation must carry its budget. Mixed signs mean the budget effect is smaller than seed spread at this sample size. **What this does not show:** anything about a larger model (Step 9's 1.1M-parameter rows differ in size, context, batch *and* budget, so no single one of these is identified as the cause of the different ranking), about converged training, or about architecture.

### 🛠 Build: the artefact

Keep a paired learning-rate table and a budget-qualified recommendation in `work/chapters/ch19/my_run/`: the driver's `raw.txt`, `results.json` and `manifest.json`, your `paired.txt`, the follow-up's `budget/summary.txt`, plus `results.md` (the filled table, the paired differences at both budgets, and a one-paragraph recommendation that names the model size and the update budget) and `abstract.md`. Link the driver rather than copying the model code. Compare with `runs/research/reference/ch19/reference/`; it is author evidence, not your completed portfolio. Your log stays at `work/chapters/ch19/log.md`.

**Done when** this prints `ok` (it fails on a fresh clone, and passes only after your own run, write-up and scored log):

```bash
d=work/chapters/ch19; test -f $d/my_run/results.json && grep -q '"smoke": false' $d/my_run/manifest.json \
  && .venv/bin/python -c "import json;r=json.load(open('$d/my_run/results.json'));assert {(x['seed'],x['peak_lr']) for x in r}=={(s,l) for s in (0,1,2) for l in (0.001,0.003)}" \
  && grep -q 'paired' $d/my_run/paired.txt && grep -qi 'updates' $d/my_run/results.md && grep -Eqi 'parameters|width' $d/my_run/results.md \
  && test "$(wc -w < $d/my_run/abstract.md)" -ge 120 \
  && grep -Eqi '^Prediction score[^:]*: *(hit|near|miss)' $d/log.md && echo ok
```

### 🗣 Speak: explain it out loud

Record a two-minute explanation of **your** result, filling this skeleton: **claim**: "for a 99,136-parameter GPT at 100 updates, peak rate 0.003 gave ___ final validation loss than 0.001 in ___ of 3 paired seeds (mean paired difference ___ nats)." **Why**: in a short budget, a larger step size covers more distance before the schedule decays; whether it also finds a better solution is a separate question. **Evidence**: your three paired differences and their SD, then the 1,000-update rows. **Caveat**: one small model, one document tail, three seeds; Step 9's larger model ranked the rates the other way under a different width and budget.

**Whiteboard, from memory:** sketch two loss-versus-update curves that cross; mark why selecting a rate at the crossing is ambiguous. Redraw it tomorrow and a week later; keep a prompt/answer card for the spaced-practice deck.

**Write your own 150-word abstract** (130–170 words) in `work/chapters/ch19/my_run/abstract.md`, using your paired differences at both budgets. The author's paper-voice abstract below covers only the 100-update run; use it for structure, not text:

We compared two learning-rate schedules in a small modern GPT using the chapter’s character corpus and contiguous validation split. Architecture, initialization, training windows, optimizer and evaluation windows were matched within each seed. After 100 updates, peak rate 0.003 produced lower final validation loss than 0.001 in all three seeds. For seed zero, losses were 3.233762 and 3.338301 nats per character, respectively. This ordering differs from the chapter’s longer, larger-model recipe comparison. The experiment supports a preference for the higher rate under this short budget, but does not establish an architecture benefit or a rate suitable for converged training. Validation covers one document tail, and the sweep samples only three initializations. A follow-up should hold model size fixed and extend the update horizon before deciding whether the apparent advantage reflects faster early learning or a better final solution. This distinction matters because a researcher must report the budget that selected hyperparameters.

- “Why not compare the best loss from each run?” *That answers a checkpoint-selection question; final loss at equal updates isolates this fixed-budget comparison.*
- “What would justify exporting the winning rate to a larger GPT?” *A matched sweep at that size, with equal evaluation and tuning budgets; these seeds are not evidence about a larger model.*

**The senior-researcher follow-up question:** “You tuned the learning rate on the same validation windows you report. How much of your 'winner' is selection?” *A good answer separates the two uses of data: with only two candidate rates, and if the paired gap is consistently larger than the seed spread, selection bias is small, but the honest report still says the validation split chose the rate. The fix is a third split (or fresh windows) used once, after the choice is frozen; with many candidates the bias grows, because the minimum of many noisy losses is biased low (Chapter 42).*

### 📓 Act: the researcher's log

Use [the research-log template](../code/research/research_log_template.md) in `work/chapters/ch19/log.md`: date/timezone; question above; prediction and threshold recorded before execution; setup (command, hashes, seeds, controls); result linked to raw rows; surprise; prediction score; decision; next test, cost ceiling and stopping rule. Separate your observation from its explanation.

**Score the prediction** you wrote in 🧠 against `paired.txt`. Keep the template's `Prediction score` line and start the answer with one word: **hit** if your direction matched all three paired differences *and* your threshold was met; **near** if the direction matched but the threshold did not (or the direction matched in two of three seeds); **miss** if you predicted 0.003 would lose at 100 updates, which is what Step 9's table would have suggested. Then add one line scoring a second, post-hoc expectation for the 1,000-update rows, labelled as written *after* seeing the 100-update result.

Open questions (real ones; the chapter does not settle them):

- [When does the ranking reverse as the horizon grows?](36_experiments_one_gpu_to_many.md)
- [How should learning rate change with training scale?](../paper/explainers/hoffmann_chinchilla_2203.15556.md)
- [Does the best rate shift with model size at a fixed budget, once the comparison is made fair?](37_capstone_training_runs.md#373-run-a-make-the-small-model-lr-comparison-fair)

**Submit for critique:** render the fixed prompt with your files, then paste it into Claude or Codex with [the rubric](../code/research/rubric.md):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md LOG_ENTRY=work/chapters/ch19/log.md ABSTRACT=work/chapters/ch19/my_run/abstract.md RESULTS=work/chapters/ch19/my_run/results.md RAW=work/chapters/ch19/my_run/raw.txt > work/chapters/ch19/critique_prompt.txt
```

Ask for evidence-based scores, not praise ([critique_prompt.md](../code/research/critique_prompt.md) explains the protocol); keep the critique and a three-line response (agree / disagree with evidence / next step) in `work/chapters/ch19/log.md`, following [MENTOR.md](../MENTOR.md). At the weekly review, put this artefact in the portfolio index; at the monthly review, use it as evidence for your skills self-score.

## ✅ Check yourself

Before a larger training run, see Chapter 36 §§36.1–5 for resolved configurations, reproducible continuation, fixed evaluation and controlled sweeps; then return to Chapter 20.

1. What does RMSNorm compute that LayerNorm doesn't, and vice versa? *(Both divide by a scale; LayerNorm first subtracts the mean and adds a learned bias. RMSNorm divides by $\sqrt{\text{mean}(x^2)+\epsilon}$ and multiplies by a gain, nothing else. For $x=(3,4)$: RMSNorm gives $(0.85, 1.13)$, LayerNorm gives $(-1, 1)$.)*
2. Why does the dot product of RoPE-rotated vectors depend only on the position difference? *(A 2-D rotation by $m\theta$ followed by the transpose of a rotation by $n\theta$ is a rotation by $(n-m)\theta$: $(R_{m\theta}q)\cdot(R_{n\theta}k)=q\cdot R_{(n-m)\theta}k$. Absolute positions cancel; the offset remains.)*
3. In the KV cache, why must RoPE be applied **before** concatenating the new keys to the cached ones, and why are the cached keys never re-rotated? *(Each key is rotated by its own absolute position once, when it is new; that rotation is fixed forever because the key's position never changes. The new keys get positions `start … start+T−1`, so only they need rotating now. Rotating after concatenation would rotate old keys again, by the wrong angles.)*
4. With $H=8$ query heads and $H_{kv}=2$, which query heads share KV head 1, and by what factor does the KV cache shrink compared with plain MHA? *(Heads 4, 5, 6, 7 (with `repeat_interleave`, KV head $j$ serves query heads $4j…4j+3$). The cache holds $2H_{kv}D_k$ numbers per token per layer instead of $2HD_k$: 4× smaller.)*
5. Why is $-\infty$ safe as the masked score in Step 3 but Chapter 9 used $-10^9$? *(Softmax of a row that is entirely $-\infty$ is NaN. Here every query can always see at least itself (the diagonal is in the mask), so no row is fully masked. Chapter 9's padding mask could blank a whole row for a `<pad>` query.)*
6. Count the parameters of a block with $d=64$, $H=4$, $H_{kv}=1$, $d_\text{ff}=176$. *(Attention: $2d^2+2dd_{kv}$ with $d_{kv}=H_{kv}D_k=16$: $8192+2048=10{,}240$. SwiGLU: $3\cdot64\cdot176=33{,}792$. Norms: $128$. Total $44{,}160$.)*
7. Why do `wo` and `w2` get a smaller initialization than the other matrices? *(They write into the residual stream. With $L$ blocks there are $2L$ such writes, so the stream's variance would grow like $2L\sigma^2$; scaling $\sigma$ by $1/\sqrt{2L}$ keeps the stream's scale independent of depth, and the fresh model starts near the identity.)*
8. The training loss reaches 0.1 after 1500 steps while the validation loss rises above 4. What happened, which single line of `train_gpt.py` protects you, and what are two other remedies? *(Memorization of the 36K-character training text. `save_checkpoint(out_dir / "best.pt", …)` when validation improves, plus the final `load_checkpoint(out_dir / "best.pt")`, is early stopping. Other remedies: more data (Challenge 4), dropout (Challenge 1), a smaller model or stronger weight decay (Step 9's table: both help a little).)*

## Sources

All URLs were opened on 2026-12-08; the claim-by-claim record is in sources_checked_19_modern_gpt.md (local/historical artifact omitted). Library behaviour was also run here on PyTorch 2.15.0 (CPU) and Python 3.13. The chapter's own measurements (`[run here]` blocks, training logs, timings, attention tables) are the repository's records and were not rechecked against outside sources.

**Primary sources**

1. B. Zhang and R. Sennrich, “Root Mean Square Layer Normalization”, NeurIPS 2019, <https://arxiv.org/abs/1910.07467>: the RMSNorm formula (its Eq. 4), the gain “set to 1 at the beginning”, dropping re-centering (Step 1, Check yourself 1).
2. J. L. Ba, J. R. Kiros and G. E. Hinton, “Layer Normalization”, 2016, <https://arxiv.org/abs/1607.06450>: LayerNorm's mean, standard deviation, gain and bias (Step 1).
3. J. Su, Y. Lu, S. Pan, A. Murtadha, B. Wen and Y. Liu, “RoFormer: Enhanced Transformer with Rotary Position Embedding”, 2021, <https://arxiv.org/abs/2104.09864>: the rotation matrix applied to queries and keys only (Eq. 14), the product depending on the offset (Eq. 16), $\theta_i=10000^{-2i/d}$ “following Vaswani et al.” (Step 2, Check yourself 2).
4. A. Vaswani et al., “Attention Is All You Need”, NeurIPS 2017, <https://arxiv.org/abs/1706.03762>: the FFN with biases (Eq. 2), post-norm `LayerNorm(x + Sublayer(x))`, the shared embedding and pre-softmax matrix and the $\sqrt{d_\text{model}}$ factor (§3.4), Adam with $\beta_2=0.98$ and the schedule of Eq. 3 (Steps 4, 5, 6, 9a).
5. J. Ainslie et al., “GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints”, EMNLP 2023, <https://arxiv.org/abs/2305.13245>: groups of query heads sharing one key/value head; one group equals multi-query attention, as many groups as heads equals multi-head attention (Step 3). N. Shazeer, “Fast Transformer Decoding: One Write-Head is All You Need”, 2019, <https://arxiv.org/abs/1911.02150>: multi-query attention (Step 3).
6. N. Shazeer, “GLU Variants Improve Transformer”, 2020, <https://arxiv.org/abs/2002.05202>: the SwiGLU feed-forward formula and the reduction of the hidden width by a factor of 2/3 (Step 4).
7. H. Touvron et al., “LLaMA: Open and Efficient Foundation Language Models”, 2023, <https://arxiv.org/abs/2302.13971>: pre-normalization with RMSNorm, SwiGLU at $\frac23 4d$, RoPE (§2.2); AdamW with $\beta_1=0.9$, $\beta_2=0.95$, cosine decay to 10% of the peak, weight decay 0.1, clipping 1.0, 2,000 warmup steps (§2.3); learning rate 3.0e-4 for the 7B model (Table 2) (🧠, Steps 5, 9a, 11).
8. Meta, Llama reference code, [llama/model.py](https://github.com/meta-llama/llama/blob/main/llama/model.py): `self._norm(x.float()).type_as(x)` in `RMSNorm`, `precompute_freqs_cis` and `apply_rotary_emb`, the layer names `w1`, `w2`, `w3`, `n_kv_heads` (Steps 1, 2, 3, 4).
9. Hugging Face Transformers, [modeling_llama.py](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py): `rotate_half` splits the vector into its first and second half (Step 2).
10. A. Radford et al., “Language Models are Unsupervised Multitask Learners” (GPT-2), OpenAI, 2019, <https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf>: layer normalization moved to the input of each sub-block, residual weights scaled by $1/\sqrt N$ at initialization, vocabulary 50,257, context 1,024 (Steps 5, 6, 8, 11). OpenAI, [gpt-2/src/model.py](https://github.com/openai/gpt-2/blob/master/src/model.py): standard deviation 0.02, 12 layers, 12 heads, width 768 (Steps 6, 11). The [`gpt2` model configuration](https://huggingface.co/openai-community/gpt2/blob/main/config.json) on the Hugging Face Hub: `vocab_size` 50257 (Step 8).
11. A. Karpathy, nanoGPT, [model.py](https://github.com/karpathy/nanoGPT/blob/master/model.py) and [train.py](https://github.com/karpathy/nanoGPT/blob/master/train.py): the $0.02/\sqrt{2L}$ initialization of residual projections, weight decay on every tensor with two or more dimensions (so on the tied embedding too), dropout 0 for pre-training, learning rate 6e-4, 2,000 warmup steps, 12 × 1,024 × 40 tokens per step (Steps 5, 6, 9a, 11, Challenge 7).
12. I. Loshchilov and F. Hutter, “Decoupled Weight Decay Regularization”, ICLR 2019, <https://arxiv.org/abs/1711.05101>, and D. P. Kingma and J. Ba, “Adam: A Method for Stochastic Optimization”, 2014, <https://arxiv.org/abs/1412.6980> (default $\beta_2=0.999$) (Step 9a).
13. T. B. Brown et al., “Language Models are Few-Shot Learners” (GPT-3), 2020, <https://arxiv.org/abs/2005.14165>: Table 2.1 (GPT-3 Small: 125M parameters, 12 layers, width 768, batch 0.5M tokens, learning rate 6.0e-4) and Appendix B (Step 11).
14. A. Holtzman, J. Buys, L. Du, M. Forbes and Y. Choi, “The Curious Case of Neural Text Degeneration”, ICLR 2020, <https://arxiv.org/abs/1904.09751>: nucleus (top-p) sampling as “the smallest set” whose mass is at least $p$, top-k sampling, temperature (Step 7).
15. G. Xiao, Y. Tian, B. Chen, S. Han and M. Lewis, “Efficient Streaming Language Models with Attention Sinks”, 2023, <https://arxiv.org/abs/2309.17453>: large attention scores on the initial tokens (Step 10).
16. J. Hoffmann et al., “Training Compute-Optimal Large Language Models”, 2022, <https://arxiv.org/abs/2203.15556>: Chinchilla, 70 billion parameters trained on 1.4 trillion tokens, which is the 20 tokens per parameter of Step 11's rule of thumb.
17. *PyTorch 2.15 documentation*, PyTorch Foundation: [`scaled_dot_product_attention`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html) (the causal mask, the three implementations, the Boolean mask; Steps 3, 11), [`AdamW`](https://docs.pytorch.org/docs/2.15/generated/torch.optim.AdamW.html) (the decay line before the moment updates; Step 9a), [Automatic Mixed Precision](https://docs.pytorch.org/docs/2.15/amp.html) (which operations autocast; Step 9b), [Tensor Attributes](https://docs.pytorch.org/docs/2.15/tensor_attributes.html) (bfloat16 as sign-exponent-mantissa 1-8-7; Steps 1, 9b), [`torch.load`](https://docs.pytorch.org/docs/2.15/generated/torch.load.html), [`zero_grad`](https://docs.pytorch.org/docs/2.15/generated/torch.optim.Optimizer.zero_grad.html), [`clip_grad_norm_`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.utils.clip_grad_norm_.html), [`cross_entropy`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.cross_entropy.html) (Steps 9c, 9d), [`Module`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Module.html) (`register_buffer`, `named_parameters`; Step 6), [`SiLU`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.SiLU.html) (Step 4), [`tril`](https://docs.pytorch.org/docs/2.15/generated/torch.tril.html) (Step 3), [`multinomial`](https://docs.pytorch.org/docs/2.15/generated/torch.multinomial.html) (Step 7), [`torch.compile`](https://docs.pytorch.org/docs/2.15/generated/torch.compile.html) (Step 11).
18. PyTorch source, [sdp_utils_cpp.h](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/transformers/sdp_utils_cpp.h) and [cuda/sdp_utils.cpp](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/transformers/cuda/sdp_utils.cpp): “Flash Attention does not support non-null attn_mask” (Step 11). NVIDIA, [CUDA GPU Compute Capability](https://developer.nvidia.com/cuda-gpus): 8.0 is the A100, 8.6 the RTX 30 series (Step 11).
19. *The Python Standard Library*, Python Software Foundation, [`dataclasses`](https://docs.python.org/3/library/dataclasses.html): added in version 3.7, the generated `__init__`, `asdict` (Steps 0, 6, 9c).
20. OpenAI, tiktoken, [core.py](https://github.com/openai/tiktoken/blob/main/tiktoken/core.py) and [openai_public.py](https://github.com/openai/tiktoken/blob/main/tiktoken_ext/openai_public.py): `get_encoding`, `n_vocab`, and 50,257 tokens for `gpt2` (Step 8; read in the source, not run here).

**Secondary sources to expand with**

- R. Xiong et al., “On Layer Normalization in the Transformer Architecture”, ICML 2020, <https://arxiv.org/abs/2002.04745>: why pre-norm gradients are well behaved at initialization and warmup matters less (Step 5).
- O. Press and L. Wolf, “Using the Output Embedding to Improve Language Models”, EACL 2017, <https://arxiv.org/abs/1608.05859>: the case for tying the input and output embeddings (Step 6).
- T. Dao et al., “FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness”, 2022, <https://arxiv.org/abs/2205.14135>: how the fused kernel avoids storing the attention matrix (Step 11).
- P. Goyal et al., “Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour”, 2017, <https://arxiv.org/abs/1706.02677>: the linear scaling rule behind “bigger batches allow a higher lr”, stated there for SGD on image models (Step 11).
- Y. Leviathan, M. Kalman and Y. Matias, “Fast Inference from Transformers via Speculative Decoding”, ICML 2023, <https://arxiv.org/abs/2211.17192>: the full algorithm behind Challenge 5's greedy sketch.
- The program's own explainers for these papers are in `paper/explainers/`, and its reference list is in [Chapter 13 §13.3](13_exercises_glossary_references.md).

**Unverified claims**

- “What GPT-2, Llama and most 2023+ language models look like” (How this lab works): GPT-2 and Llama were checked; no survey was opened for “most”.
- “Which is what lets 30+ layer models train” (Step 5): LLaMA gives training stability as its reason for pre-normalization and its models have 32 to 80 layers; no source was opened that tests the depth limit of post-norm.
- Integer `torch.arange` misbehaving “in old versions” (Step 2): PyTorch 2.15 gives the right values; no old version was run. Labelled (unverified) in the text.
- The reason for the paper's $\sqrt{d_\text{model}}$ embedding factor (Step 6): the paper gives none; the text now says so.
- Weight decay “fights memorization” and is left off norm gains and the embedding “by convention in many recipes” (Step 9a): nanoGPT decays the embedding; no recipe that exempts it was opened.
- “A longer warmup (1–2K steps)” (Step 11): nanoGPT and LLaMA use 2,000 steps; GPT-3 warms up over 375 million tokens, which is 750 steps at its full batch.
- *Pride and Prejudice* at about 700K characters (Challenge 4): the Project Gutenberg text file is 772,386 bytes including the licence text; the book alone was not counted.
- What `torch.compile` fuses for this model (Step 11): the documentation names the compiler and its fusion options; the effect here is Chapter 32's measurement.
- The cost formulas for generation with and without a cache (Steps 7, 10): derived in the text, not taken from a source.

Next: [Chapter 20: Inside a trained Transformer: what the heads and layers actually compute →](20_inside_a_trained_transformer.md)
