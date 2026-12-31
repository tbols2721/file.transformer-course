# Chapter 9: LAB: build a Transformer yourself, from a blank terminal

> **Level:** 201–301. You need Chapters 4 (coding), 6 (attention) and 7 (architecture).
> **Goal:** Starting from an empty folder, type a complete, working Transformer (the exact architecture of the paper), verify each piece as you go, and train it until it solves a task perfectly.

This lab omits attention-weight dropout and the inner FFN dropout used by the full implementation; it is a minimal paper-shaped rebuild, not an exact training-recipe reproduction.

> **Prerequisites / deeper math:** prereq [Transformer reconstruction notebooks 00–11](../notebooks/prereq_transformer/README.md) supply a parallel NumPy forward/backward route.
> **Code:** `code/lab_solution/` · notebook: [notebooks/nb09x_lab_experiments.ipynb](../notebooks/nb09x_lab_experiments.ipynb)
> **Time:** 5–7 hours (walkthrough estimate) if you type everything and read the explanations, which you should.
> **Reference solution:** `code/lab_solution/` (`my_transformer.py`, `checkpoints.py`, `train_reverse.py`). Only peek when stuck.

### How this lab works
- You build **one file**, `my_transformer.py`, in **9 steps**, adding one component at a time, bottom-up, in the same order as the paper.
- Each step has: **🎯 what & why** → **➕ code to add** → **🔍 line-by-line explanation** → **✅ checkpoint** (a tiny script to prove it works) → **🐛 common mistakes**.
- Then steps 10–11 train it and use it.
- **Type the code instead of pasting it.** Your fingers learn the shapes. When you finish, try rebuilding it from memory using only the paper's equations. That's how you'll know you own it.

```
Step 1  attention()            ← Eq. 1
Step 2  MultiHeadAttention     ← §3.2.2
Step 3  FeedForward            ← Eq. 2
Step 4  ResidualNorm           ← §3.1  LayerNorm(x + Sublayer(x))
Step 5  EncoderLayer, Encoder  ← §3.1
Step 6  DecoderLayer, Decoder  ← §3.1
Step 7  PositionalEncoding     ← §3.5
Step 8  masks                  ← §3.2.3
Step 9  Transformer            ← Figure 1, §3.4
Step 10 training loop          ← §5
Step 11 greedy decoding        ← §6.1
```


### 🧠 Think: the question behind this chapter

Chapter 4.9 gave a debugging habit: before training for real, check that the model can learn one small batch perfectly ("overfit one batch"). If it can, the code is probably wired correctly. Does that also mean the model has learned the *task*? The paper judged its models on sentences they had never trained on ([paper explainer](../paper/explainers/attention_is_all_you_need_1706.03762.md), §6); Chapter 3.9 calls this *generalization*, and the never-seen examples a *held-out* set. After you build the model, you will train it on one fixed batch of 16 short digit sequences, over and over, and then ask it to reverse 64 sequences it never saw.

Predict: will the share of sequences it reverses exactly right be higher on the 16 training sequences, higher on the 64 new ones, or about the same?

Prediction: ____ (write it in your log before continuing)


---

## Step 0: Set up an empty project

Open a fresh terminal:

```bash
mkdir -p ~/my-transformer        # -p: no error if the folder already exists
cd ~/my-transformer
python3 -m venv .venv
source .venv/bin/activate
pip install numpy
pip install torch --index-url https://download.pytorch.org/whl/cpu
python -c "import torch; print('torch', torch.__version__)"
```
You should see `torch 2.x.x`. (If `~/my-transformer` already existed, from an earlier attempt, move its old files somewhere else first so you really start from an empty folder.) The lab runs on the CPU, even on a machine with a GPU: no line in it moves anything to `cuda`. On a DGX Spark you may install the CUDA build instead (Chapter 4.2), but the lab still runs on the Spark's Arm CPU (measured there: 42 s, final loss 0.544, 100%). The lab's numbers below were produced on an x86 CPU.

Create the file you'll build:
```bash
touch my_transformer.py
```
Open it in any editor (VS Code, nano, vim...). Start it with the imports:

**➕ Add to `my_transformer.py`:**
```python
import math

import torch
import torch.nn as nn
```

- `math` gives us `math.sqrt`.
- `torch` is tensors and math; `torch.nn` (nicknamed `nn`) is layers like `nn.Linear`.

---

## Step 1: Scaled dot-product attention

### 🎯 What & why
The heart of everything: $\text{softmax}(QK^\top/\sqrt{d_k})\,V$ (Chapter 6.3). Given queries, keys and values, return a weighted average of values for each query. We also accept an optional **mask** saying which (query, key) pairs are forbidden.

We write it so it works for **any number of leading dimensions**: (T, d), (B, T, d), or (B, H, T, d). We only ever touch the last two.

**➕ Add to `my_transformer.py`:**
```python
def attention(q, k, v, mask=None):
    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)          # (..., Tq, Tk)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, torch.finfo(scores.dtype).min)
    weights = scores.softmax(dim=-1)                            # normalize allowed rows
    if mask is not None:
        weights = weights.masked_fill(mask == 0, 0.0)           # all-masked rows return zero
    return weights @ v, weights                                 # (..., Tq, d_v)
```

### 🔍 Line by line
| Line | Meaning |
|---|---|
| `d_k = q.size(-1)` | size of the last dimension of `q`: the query/key vector length ($d_k$) |
| `k.transpose(-2, -1)` | swap the last two dims: (…, Tk, d_k) → (…, d_k, Tk). That's $K^\top$ |
| `q @ k.transpose(...)` | (…, Tq, d_k) @ (…, d_k, Tk) = (…, Tq, Tk): **every query dotted with every key** |
| `/ math.sqrt(d_k)` | the scaling from the paper (Chapter 8.2) |
| `masked_fill(mask == 0, torch.finfo(scores.dtype).min)` | Use the dtype’s finite minimum, then explicitly zero masked weights after softmax. An all-masked row otherwise becomes uniform over forbidden keys; here its weights and output are zero. Real queries should have at least one allowed key. The mask broadcasts across heads and batch items. |
| `scores.softmax(dim=-1)` | softmax over the **last** dim (over keys), so allowed query rows sum to 1; fully masked rows are explicitly zeroed |
| `weights @ v` | (…, Tq, Tk) @ (…, Tk, d_v) = (…, Tq, d_v): weighted average of values |
| `return ..., weights` | we also return the weights so we can look at them later |

### ✅ Checkpoint 1
Create `check.py` (you'll overwrite it at each step) and run `python check.py`:
```python
import torch
from my_transformer import attention

q, k, v = torch.randn(2, 5, 8), torch.randn(2, 5, 8), torch.randn(2, 5, 8)
out, w = attention(q, k, v)
print(out.shape, w.shape)                     # torch.Size([2, 5, 8]) torch.Size([2, 5, 5])
print(w.sum(-1))                              # all ones
print(torch.allclose(out, torch.nn.functional.scaled_dot_product_attention(q, k, v), atol=1e-5))  # True

mask = torch.tril(torch.ones(5, 5))           # causal mask
_, w = attention(q, k, v, mask)
print(w[0].round(decimals=2))                 # zeros above the diagonal
```
The third line compares your function with PyTorch's built-in implementation. `True` means you've implemented Eq. 1 correctly.

> **Automatic checker.** The repository has a stricter checker for every step. Copy it next to your file once:
> ```bash
> cp ~/file.transformer/code/lab_solution/checkpoints.py .    # use your own path to the repository
> python checkpoints.py 1
> ```
> After Step N, `python checkpoints.py N` checks steps 1 to N (`python checkpoints.py -h` shows the options). Run it at every checkpoint: it catches some mistakes that the printed checks miss, and its error message names the likely cause.

### 🐛 Common mistakes
- `k.T` instead of `k.transpose(-2, -1)`: `.T` reverses **all** dims in a 3-D+ tensor, which is wrong for batches.
- `softmax(dim=0)` or `dim=1`: must be the **last** dim (over keys).
- Forgetting `math.sqrt` (dividing by `d_k` instead of $\sqrt{d_k}$).

---

## Step 2: Multi-head attention

### 🎯 What & why
Project the inputs into Q, K, V with learned matrices, split them into `n_heads` smaller pieces, run `attention` on all heads in parallel, glue the heads back together, and mix with $W^O$ (Chapter 6.6). One class serves self-attention (query = key = value = x) and cross-attention (query from the decoder, key = value = encoder memory).

**➕ Add to `my_transformer.py`:**
```python
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

    def split_heads(self, x):
        # (B, T, d_model) -> (B, n_heads, T, d_k)
        B, T, _ = x.shape
        return x.view(B, T, self.n_heads, self.d_k).transpose(1, 2)

    def forward(self, query, key, value, mask=None):
        q = self.split_heads(self.w_q(query))
        k = self.split_heads(self.w_k(key))
        v = self.split_heads(self.w_v(value))
        out, self.attn_weights = attention(q, k, v, mask)       # (B, H, T, d_k)
        B, H, T, d_k = out.shape
        out = out.transpose(1, 2).contiguous().view(B, T, H * d_k)  # concat heads
        return self.w_o(out)
```

### 🔍 Line by line
- `class MultiHeadAttention(nn.Module)`: a PyTorch layer (Chapter 4.7). `super().__init__()` must come first.
- `assert d_model % n_heads == 0`: 512 / 8 = 64 works; 512 / 7 doesn't. Fail early with a clear message.
- `self.d_k = d_model // n_heads`: `//` is integer division. 512 // 8 = 64.
- `self.w_q = nn.Linear(d_model, d_model)`: this **one** 512→512 layer holds all 8 heads' $W_i^Q$ matrices (each 512→64) side by side. Same for K and V. `w_o` is $W^O$.
- **`split_heads`**, the key trick:
  - input `x` is (B, T, 512)
  - `.view(B, T, 8, 64)` chops the last dimension into 8 chunks of 64 (no data moves)
  - `.transpose(1, 2)` gives (B, 8, T, 64): heads now come **before** tokens, so `attention` (which works on the last two dims) treats each head as a separate batch item. All 8 heads compute at once.
- In `forward`:
  - `self.w_q(query)`: project, still (B, T, 512); then split into heads.
  - Note `query`, `key`, `value` may be different tensors (cross-attention), and `key`/`value` may have a different length than `query`. `split_heads` reads `T` from each input, so that works.
  - `attention(q, k, v, mask)` returns (B, 8, T, 64) and the weights (B, 8, Tq, Tk). We store the weights in `self.attn_weights` for later inspection.
  - **Merge heads** (the inverse of split): `.transpose(1, 2)` → (B, T, 8, 64); `.contiguous()` tidies memory so `.view` is allowed (Chapter 4.5); `.view(B, T, 512)` glues the 8 heads into one 512-vector per token. That's the "Concat" in the paper.
  - `self.w_o(out)`: the final mixing matrix $W^O$.

### ✅ Checkpoint 2
```python
import torch
from my_transformer import MultiHeadAttention

mha = MultiHeadAttention(d_model=32, n_heads=4)
x = torch.randn(3, 7, 32)                      # batch of 3 sentences, 7 tokens, d_model 32
print(mha(x, x, x).shape)                      # torch.Size([3, 7, 32])  self-attention
print(mha.attn_weights.shape)                  # torch.Size([3, 4, 7, 7]) one 7x7 map per head
memory = torch.randn(3, 9, 32)                 # e.g. encoder output with 9 tokens
print(mha(x, memory, memory).shape)            # torch.Size([3, 7, 32])  cross-attention
print(mha.attn_weights.shape)                  # torch.Size([3, 4, 7, 9])
print(sum(p.numel() for p in mha.parameters()))  # 4224 = 4 * (32*32 + 32)

# head 0 by hand: plain attention on the first d_k = 8 features of each projection
from my_transformer import attention
mha(x, x, x)                                   # self-attention again: attn_weights is (3, 4, 7, 7)
_, w0 = attention(mha.w_q(x)[..., :8], mha.w_k(x)[..., :8], mha.w_v(x)[..., :8])
print(torch.allclose(w0, mha.attn_weights[:, 0], atol=1e-6))  # True: the heads are split correctly
```
The last check rebuilds head 0 without `split_heads`: head 0 must be ordinary attention on features 0 to 7 of each projection. `False` means `split_heads` mixes tokens and heads; split with `.view(B, T, H, d_k).transpose(1, 2)` (see the second common mistake below).

### 🐛 Common mistakes
- `RuntimeError: view size is not compatible with input tensor's size and stride`: you forgot `.contiguous()` before `.view` after a transpose.
- Using `.view(B, self.n_heads, T, self.d_k)` directly (without view-then-transpose). That's the right shape with the **wrong data**: it scrambles tokens across heads. Always split the last dim, *then* transpose.

---

## Step 3: Position-wise feed-forward network

### 🎯 What & why
$\text{FFN}(x) = \max(0, xW_1+b_1)W_2+b_2$ (paper Eq. 2): expand 512 → 2048, ReLU, compress back to 512. It's applied to each token independently (Chapter 7.5).

**➕ Add to `my_transformer.py`:**
```python
class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.linear2(torch.relu(self.linear1(x)))
```

### 🔍 Line by line
- `nn.Linear(d_model, d_ff)` is $W_1, b_1$. `nn.Linear(d_ff, d_model)` is $W_2, b_2$.
- `torch.relu` is $\max(0, \cdot)$, applied element-wise.
- Because `nn.Linear` only acts on the last dimension, a (B, T, 512) input is handled per token automatically. That *is* "position-wise."

### ✅ Checkpoint 3
```python
import torch
from my_transformer import FeedForward

ffn = FeedForward(d_model=32, d_ff=128)
x = torch.randn(1, 5, 32)
print(ffn(x).shape)                                         # torch.Size([1, 5, 32])
print(torch.allclose(ffn(x)[:, 2], ffn(x[:, 2:3])[:, 0], atol=1e-6))   # True: token 2 alone gives the same result
```
The second line proves tokens don't interact in the FFN: processing token 2 alone gives the same answer as processing it with its neighbours. (`atol=1e-6` allows for float32 rounding: a matrix multiply on a different-shaped input can differ in the 7th decimal place, which made the check print `False` in about a quarter of random draws without it.)

---

## Step 4: Residual connection + dropout + LayerNorm

### 🎯 What & why
Every sub-layer in the paper is wrapped as $\text{LayerNorm}(x + \text{Dropout}(\text{Sublayer}(x)))$ (§3.1, §5.4). The residual `x + ...` keeps gradients flowing (Chapter 3.10b); LayerNorm keeps vectors at a stable scale (Chapter 3.10c); dropout regularizes.

We write it once, taking the sub-layer **as a function argument**, so the same wrapper serves attention and FFN.

**➕ Add to `my_transformer.py`:**
```python
class ResidualNorm(nn.Module):
    def __init__(self, d_model, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        return self.norm(x + self.dropout(sublayer(x)))
```

### 🔍 Line by line
- `nn.LayerNorm(d_model)`: normalizes each token's vector to mean 0, variance 1, then applies a learned scale γ and shift β (each of size `d_model`).
- `nn.Dropout(dropout)`: during `model.train()`, zeroes a random fraction of values and rescales the rest; during `model.eval()`, does nothing.
- `sublayer` is any function from (B, T, d) to (B, T, d): we'll pass the attention or FFN.
- `x + self.dropout(sublayer(x))`: the residual connection. The sub-layer only has to learn a *correction* to `x`.

### ✅ Checkpoint 4
```python
import torch
from my_transformer import ResidualNorm

rn = ResidualNorm(d_model=16, dropout=0.0)
x = torch.randn(2, 3, 16)
y = rn(x, lambda t: t * 0)                     # a sub-layer that outputs zeros
print(torch.allclose(y, torch.nn.functional.layer_norm(x, (16,)), atol=1e-5))  # True
print(y.mean(-1).abs().max() < 1e-5)                                           # tensor(True)
```
With a sub-layer that outputs zeros, the result is just LayerNorm(x): the input survived via the residual path.

> **Python note: `lambda`.** `lambda t: t * 0` is a tiny unnamed function. We'll use `lambda x: self.self_attn(x, x, x, mask)` to turn a 4-argument attention call into the 1-argument function `ResidualNorm` expects.

---

## Step 5: The encoder

### 🎯 What & why
An encoder layer = self-attention sub-layer + FFN sub-layer, each wrapped in `ResidualNorm` (Chapter 7.5). The encoder = N such layers stacked.

**➕ Add to `my_transformer.py`:**
```python
class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads)
        self.ffn = FeedForward(d_model, d_ff)
        self.res1 = ResidualNorm(d_model, dropout)
        self.res2 = ResidualNorm(d_model, dropout)

    def forward(self, x, src_mask):
        x = self.res1(x, lambda x: self.self_attn(x, x, x, src_mask))
        x = self.res2(x, self.ffn)
        return x


class Encoder(nn.Module):
    def __init__(self, n_layers, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])

    def forward(self, x, src_mask):
        for layer in self.layers:
            x = layer(x, src_mask)
        return x
```

### 🔍 Line by line
- `self.self_attn(x, x, x, src_mask)`: **self**-attention, so query = key = value = the same `x`. `src_mask` hides padding tokens.
- `self.res2(x, self.ffn)`: `self.ffn` is already a one-argument callable, so no lambda is needed.
- `nn.ModuleList([... for _ in range(n_layers)])`: a list comprehension creating `n_layers` **independent** layers (each with its own weights). It must be an `nn.ModuleList`, not a plain Python list; otherwise PyTorch won't see their parameters (they wouldn't train or move to GPU).
- The loop feeds each layer's output into the next. Shapes never change.

### ✅ Checkpoint 5
```python
import torch
from my_transformer import Encoder

enc = Encoder(n_layers=2, d_model=32, n_heads=4, d_ff=64, dropout=0.0)
x = torch.randn(2, 6, 32)
mask = torch.ones(2, 1, 1, 6, dtype=torch.bool)
print(enc(x, mask).shape)                                    # torch.Size([2, 6, 32])
print(sum(p.numel() for p in enc.parameters()))              # 17088
```
**Check that number by hand** with Chapter 8.12's formulas ($d=32$, $d_\text{ff}=64$):
- attention: $4\,(32\cdot32+32) = 4{,}224$
- FFN: $(32\cdot64+64) + (64\cdot32+32) = 4{,}192$
- two LayerNorms: $2\cdot(32+32) = 128$
- one layer = $8{,}544$; two layers = **17,088** ✓

If your number differs, a layer has the wrong size somewhere (e.g. `d_ff` and `d_model` swapped). **Debugging by parameter count** is a great habit.

### 🐛 Common mistakes
- Using a Python list instead of `nn.ModuleList`: `sum(p.numel() ...)` will be 0 and nothing will train.
- `[EncoderLayer(...)] * n_layers` creates **one** layer repeated (shared weights). Use the comprehension.

---

## Step 6: The decoder

### 🎯 What & why
A decoder layer has **three** sub-layers (Chapter 7.6): masked self-attention (looking only at earlier target tokens), cross-attention (queries from the decoder, keys/values from the encoder's output "memory"), and an FFN.

**➕ Add to `my_transformer.py`:**
```python
class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads)
        self.cross_attn = MultiHeadAttention(d_model, n_heads)
        self.ffn = FeedForward(d_model, d_ff)
        self.res1 = ResidualNorm(d_model, dropout)
        self.res2 = ResidualNorm(d_model, dropout)
        self.res3 = ResidualNorm(d_model, dropout)

    def forward(self, x, memory, src_mask, tgt_mask):
        x = self.res1(x, lambda x: self.self_attn(x, x, x, tgt_mask))
        x = self.res2(x, lambda x: self.cross_attn(x, memory, memory, src_mask))
        x = self.res3(x, self.ffn)
        return x


class Decoder(nn.Module):
    def __init__(self, n_layers, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.layers = nn.ModuleList(
            [DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])

    def forward(self, x, memory, src_mask, tgt_mask):
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return x
```

### 🔍 Line by line
- Two separate `MultiHeadAttention` objects: self-attention and cross-attention have **different** weights.
- `self.self_attn(x, x, x, tgt_mask)`: `tgt_mask` combines "no peeking ahead" with "ignore padding" (built in Step 8).
- `self.cross_attn(x, memory, memory, src_mask)`: **the bridge between encoder and decoder.** Queries are the decoder's current vectors `x`; keys and values are the encoder's `memory`. `src_mask` hides source padding.
- Every decoder layer receives the **same** `memory` (the final encoder output).

### ✅ Checkpoint 6
```python
import torch
from my_transformer import Decoder

dec = Decoder(n_layers=2, d_model=32, n_heads=4, d_ff=64, dropout=0.0)
x, memory = torch.randn(2, 5, 32), torch.randn(2, 8, 32)    # 5 target tokens, 8 source tokens
src_mask = torch.ones(2, 1, 1, 8, dtype=torch.bool)
tgt_mask = torch.tril(torch.ones(5, 5, dtype=torch.bool))
print(dec(x, memory, src_mask, tgt_mask).shape)              # torch.Size([2, 5, 32])
print(dec.layers[0].cross_attn.attn_weights.shape)           # torch.Size([2, 4, 5, 8])
print(dec.layers[0].self_attn.attn_weights[0, 0].detach().round(decimals=2))  # zeros above diagonal
```
(`.detach()` hands back the same numbers without the gradient bookkeeping, so the printout does not end with a `grad_fn=...` tag, the computation-graph record of Chapter 4.6.)

---

## Step 7: Positional encoding

### 🎯 What & why
Attention ignores order, so we add a unique sine/cosine pattern to each position (Chapter 7.4):
$PE_{(pos,2i)}=\sin(pos/10000^{2i/d})$, $PE_{(pos,2i+1)}=\cos(pos/10000^{2i/d})$. We precompute a table for positions 0…4999 once, and add the first T rows to each input.

**➕ Add to `my_transformer.py`:**
```python
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)                       # (max_len, 1)
        i2 = torch.arange(0, d_model, 2)                               # 0, 2, 4, ...
        angle = pos / (10000 ** (i2 / d_model))                        # (max_len, d_model/2)
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(angle)
        pe[:, 1::2] = torch.cos(angle)
        self.register_buffer("pe", pe)

    def forward(self, x):
        # x: (B, T, d_model). Add the first T rows of the table.
        return x + self.pe[: x.size(1)]
```

### 🔍 Line by line
- `torch.arange(max_len).unsqueeze(1)`: column vector [[0],[1],[2],…], shape (5000, 1).
- `i2 = torch.arange(0, d_model, 2)`: the values $2i$ = 0, 2, 4, …, 510 (256 of them).
- `pos / (10000 ** (i2 / d_model))`: **broadcasting** (5000, 1) against (256,) gives a (5000, 256) table of every position × every frequency. This one line is the whole formula's inside.
- `pe[:, 0::2] = sin(...)`: even columns 0, 2, 4, … get sines. `pe[:, 1::2]` gets the odd columns, cosines.
- `self.register_buffer("pe", pe)`: stores the table **with the model** (it moves with `.to(device)` and is saved), but as a **buffer, not a parameter**, so it isn't trained. The paper's encodings are fixed.
- `self.pe[: x.size(1)]`: the first T rows, shape (T, d). Broadcasting adds it to every sentence in the batch.

### ✅ Checkpoint 7
```python
import math, torch
from my_transformer import PositionalEncoding

pe = PositionalEncoding(d_model=16, max_len=50)
print(pe.pe[0])                      # [0, 1, 0, 1, ...]: sin(0)=0, cos(0)=1
print(pe.pe[3, 0].item(), math.sin(3))                          # equal to ~7 digits (float32 vs float64)
print(pe.pe[3, 2].item(), math.sin(3 / 10000 ** (2 / 16)))      # equal to ~7 digits (float32 vs float64)
print(len(list(pe.parameters())))    # 0: nothing to train
```

---

## Step 8: Masks

### 🎯 What & why
Two masks (Chapter 6.5):
- **Source mask:** hide `<pad>` keys. Shape (B, 1, 1, S) so it broadcasts over heads (dim 1) and over query positions (dim 2).
- **Target mask:** hide `<pad>` keys **and** future positions. Shape (B, 1, T, T).

**➕ Add to `my_transformer.py`:**
```python
def make_src_mask(src, pad_idx):
    # (B, S) -> (B, 1, 1, S): 1 where the key is a real token
    return (src != pad_idx).unsqueeze(1).unsqueeze(2)


def make_tgt_mask(tgt, pad_idx):
    # padding mask AND "no looking ahead" mask -> (B, 1, T, T)
    T = tgt.size(1)
    pad_mask = (tgt != pad_idx).unsqueeze(1).unsqueeze(2)              # (B, 1, 1, T)
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=tgt.device))  # (T, T)
    return pad_mask & causal
```

### 🔍 Line by line
- `src != pad_idx`: a boolean tensor, True for real tokens, shape (B, S).
- `.unsqueeze(1).unsqueeze(2)`: (B, S) → (B, 1, S) → (B, 1, 1, S).
- `torch.tril(torch.ones(T, T))`: the lower-triangular matrix of Chapter 4.4. Row $i$ has ones in columns $0..i$.
- `pad_mask & causal`: (B, 1, 1, T) & (T, T) **broadcasts** to (B, 1, T, T). Allowed only if both say allowed.
- `device=tgt.device`: build the mask on the same device (CPU/GPU) as the data.

### ✅ Checkpoint 8
```python
import torch
from my_transformer import make_src_mask, make_tgt_mask

print(make_src_mask(torch.tensor([[5, 6, 7, 0, 0]]), pad_idx=0))
# tensor([[[[ True,  True,  True, False, False]]]])
print(make_tgt_mask(torch.tensor([[1, 5, 6, 0]]), pad_idx=0).int())
# [[1, 0, 0, 0],
#  [1, 1, 0, 0],
#  [1, 1, 1, 0],
#  [1, 1, 1, 0]]     ← last column is the <pad>, so it's hidden from everyone
```

---

## Step 9: The full Transformer

### 🎯 What & why
Assemble Figure 1: shared embedding (×√d_model) + positional encoding + dropout → encoder → decoder → output projection (tied to the embedding). We expose `encode` and `decode` separately because generation (Step 11) runs the encoder once and the decoder many times.

**➕ Add to `my_transformer.py`:**
```python
class Transformer(nn.Module):
    def __init__(self, vocab_size, d_model=512, n_heads=8, n_layers=6,
                 d_ff=2048, dropout=0.1, pad_idx=0):
        super().__init__()
        self.d_model = d_model
        self.pad_idx = pad_idx
        self.embed = nn.Embedding(vocab_size, d_model)   # shared by src and tgt
        self.pos = PositionalEncoding(d_model)
        self.dropout = nn.Dropout(dropout)
        self.encoder = Encoder(n_layers, d_model, n_heads, d_ff, dropout)
        self.decoder = Decoder(n_layers, d_model, n_heads, d_ff, dropout)
        self.out = nn.Linear(d_model, vocab_size, bias=False)

        for p in self.parameters():                      # Xavier init for matrices
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        nn.init.normal_(self.embed.weight, std=d_model ** -0.5)
        self.out.weight = self.embed.weight              # weight tying

    def embed_tokens(self, tokens):
        x = self.embed(tokens) * math.sqrt(self.d_model)
        return self.dropout(self.pos(x))

    def encode(self, src):
        src_mask = make_src_mask(src, self.pad_idx)
        return self.encoder(self.embed_tokens(src), src_mask), src_mask

    def decode(self, tgt, memory, src_mask):
        tgt_mask = make_tgt_mask(tgt, self.pad_idx)
        x = self.decoder(self.embed_tokens(tgt), memory, src_mask, tgt_mask)
        return self.out(x)                               # logits (B, T, vocab)

    def forward(self, src, tgt):
        memory, src_mask = self.encode(src)
        return self.decode(tgt, memory, src_mask)
```

### 🔍 Line by line
- Defaults (`d_model=512, n_heads=8, n_layers=6, d_ff=2048, dropout=0.1`) are the paper's base model.
- `nn.Embedding(vocab_size, d_model)`: one table **shared** by source and target (the paper shares a vocabulary between English and German).
- `nn.Linear(d_model, vocab_size, bias=False)`: the final projection to vocabulary scores. No bias: each logit is a dot product. Its weight can share the embedding table whether or not a separate bias is present.
- **Initialization loop:** `p.dim() > 1` selects matrices (not biases or LayerNorm vectors) and gives them Xavier-uniform values, scaled so signals neither explode nor vanish layer to layer (Chapter 3.9).
- `nn.init.normal_(self.embed.weight, std=d_model ** -0.5)`: small embeddings ($\sigma = 1/\sqrt{512}$)...
- ...because `embed_tokens` multiplies by `math.sqrt(self.d_model)`, which brings them back to size ~1, comparable to the positional encodings (paper §3.4).
- `self.out.weight = self.embed.weight`: **weight tying.** Both names now point to the *same* tensor. Logits = (final vector) · (every word's embedding).
- `embed_tokens`: embed → scale → add positions → dropout (paper §5.4: "we apply dropout to the sums of the embeddings and the positional encodings").
- `encode` returns the memory and the source mask (the decoder's cross-attention needs it too).
- `decode` returns **logits** (raw scores). The softmax happens inside the loss function (more numerically stable).

### ✅ Checkpoint 9
```python
import torch
from my_transformer import Transformer

model = Transformer(vocab_size=50, d_model=32, n_heads=4, n_layers=2, d_ff=64).eval()
src, tgt = torch.randint(1, 50, (2, 7)), torch.randint(1, 50, (2, 5))
print(model(src, tgt).shape)                   # torch.Size([2, 5, 50])

# causality: changing target token 3 must not change predictions at positions 0, 1, 2
tgt2 = tgt.clone(); tgt2[:, 3] = (tgt[:, 3] % 49) + 1
print(torch.allclose(model(src, tgt)[:, :3], model(src, tgt2)[:, :3], atol=1e-5))  # True

big = Transformer(vocab_size=37000)            # the paper's base model!
print(f"{sum(p.numel() for p in big.parameters()):,}")   # 63,082,496
```

**63,082,496 parameters**, for our tied V=37,000 base implementation; see Chapter 21 §21.12 for the paper’s “65M” discrepancy. You just built the architecture from "Attention Is All You Need."

> **Automatic checker:** run `python checkpoints.py 9` (the file you copied after Checkpoint 1) to run a stricter version of all nine checkpoints.

---

## Step 10: Train it

We need a task that's quick on a laptop but genuinely sequence-to-sequence. **Reversing a list of digits:** input `3 9 4 1 7` → output `7 1 4 9 3`. The encoder represents the input digits, cross-attention reads those representations, and the decoder generates token by token and learns when to stop. An anti-diagonal attention pattern can support reversal, but correct outputs do not require it: the encoder can mix information across positions.

Create a second file, `train_reverse.py`. We'll build it in three parts.

### 10a: The data

**➕ Add to `train_reverse.py`:**
```python
import torch
import torch.nn as nn

from my_transformer import Transformer

torch.manual_seed(0)

# ---- Step 10a: the data ------------------------------------------------------
PAD, BOS, EOS = 0, 1, 2          # special tokens
VOCAB = 13                       # 3 specials + digits 0..9 stored as ids 3..12
MAX_LEN = 10


def make_batch(batch_size):
    src = torch.full((batch_size, MAX_LEN), PAD)
    tgt_in = torch.full((batch_size, MAX_LEN + 1), PAD)
    tgt_out = torch.full((batch_size, MAX_LEN + 1), PAD)
    for b in range(batch_size):
        n = torch.randint(3, MAX_LEN + 1, ()).item()       # random length 3..10
        digits = torch.randint(3, 13, (n,))                 # ids of digits
        reverse = digits.flip(0)
        src[b, :n] = digits
        tgt_in[b, 0] = BOS                                  # decoder input: BOS + answer
        tgt_in[b, 1:n + 1] = reverse
        tgt_out[b, :n] = reverse                            # decoder target: answer + EOS
        tgt_out[b, n] = EOS
    return src, tgt_in, tgt_out
```

**🔍 Explanation.** Token IDs: 0 = `<pad>`, 1 = `<bos>`, 2 = `<eos>`, and digit $d$ is stored as ID $d+3$. For one example with digits 4 7 1 (IDs 7 10 4):

| tensor | contents (IDs) | meaning |
|---|---|---|
| `src` | 7 10 4 0 0 … | the input, padded to length 10 |
| `tgt_in` | **1** 4 10 7 0 … | `<bos>` + reversed: the decoder's input ("shifted right") |
| `tgt_out` | 4 10 7 **2** 0 … | reversed + `<eos>`: what to predict at each position |

At position 0 the decoder sees `<bos>` and must output 4; at position 1 it sees `<bos> 4` and must output 10, and so on. That's teacher forcing (Chapter 7.6).

### 10b: Model, loss, optimizer, schedule

**➕ Add to `train_reverse.py`:**
```python
# ---- Step 10b: model, loss, optimizer, learning-rate schedule ----------------
d_model = 64
model = Transformer(vocab_size=VOCAB, d_model=d_model, n_heads=4, n_layers=2,
                    d_ff=256, dropout=0.1, pad_idx=PAD)
print(f"{sum(p.numel() for p in model.parameters()):,} parameters")

loss_fn = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=0.1)
optimizer = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
warmup = 400


def lr_at(step):                 # the paper's formula (Eq. 3); step starts at 1
    return d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)


scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_at(s + 1))
```

**🔍 Explanation.**
- A **small** model (d_model 64, 2 layers, 4 heads): 234,304 parameters, trains in under a minute on CPU.
- `nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=0.1)`: softmax + cross-entropy; `ignore_index=PAD` means padding positions don't count; `label_smoothing=0.1` is the paper's $\epsilon_{ls}$ (Chapter 10).
- `Adam(..., betas=(0.9, 0.98), eps=1e-9)`: the paper's exact optimizer settings (§5.3).
- `lr=1.0` + `LambdaLR`: the actual learning rate at each step is `1.0 × lr_at(step)`, the paper's warmup-then-decay schedule (Eq. 3). With `warmup=400` it peaks at step 400 at $64^{-0.5}\cdot400^{-0.5}=0.00625$.

### 10c: The training loop, plus Step 11: generation

To measure accuracy we need to generate answers, so we write the decoding function now too.

### 🎯 Step 11: Greedy decoding
At inference time there's no answer to feed in. We generate **autoregressively** (Chapter 5.4): run the encoder **once**, start the decoder with `<bos>`, take the most likely next token, append it, and repeat.

**➕ Add to `train_reverse.py`:**
```python
# ---- Step 11: greedy decoding -----------------------------------------------
@torch.no_grad()
def greedy_decode(model, src, max_len=MAX_LEN + 1):
    model.eval()
    memory, src_mask = model.encode(src)
    ys = torch.full((src.size(0), 1), BOS)                  # start with BOS
    for _ in range(max_len):
        logits = model.decode(ys, memory, src_mask)         # (B, t, vocab)
        next_token = logits[:, -1].argmax(dim=-1)           # most likely next token
        ys = torch.cat([ys, next_token.unsqueeze(1)], dim=1)
    return ys[:, 1:]                                        # drop BOS


def to_text(ids):
    out = []
    for t in ids.tolist():
        if t == EOS:
            break
        if t >= 3:
            out.append(str(t - 3))
    return " ".join(out)


def accuracy(n=200):
    src, _, tgt_out = make_batch(n)
    pred = greedy_decode(model, src)
    return sum(to_text(p) == to_text(t) for p, t in zip(pred, tgt_out)) / n


# ---- Step 10c: the training loop --------------------------------------------
for step in range(1, 2001):
    model.train()
    src, tgt_in, tgt_out = make_batch(64)
    logits = model(src, tgt_in)                                     # 1. forward
    loss = loss_fn(logits.reshape(-1, VOCAB), tgt_out.reshape(-1))  # 2. loss
    optimizer.zero_grad()
    loss.backward()                                                 # 3. backward
    optimizer.step()                                                # 4. update
    scheduler.step()
    if step % 200 == 0:
        print(f"step {step:4d}  loss {loss.item():.3f}  accuracy {accuracy():.0%}")

for _ in range(5):
    src, _, _ = make_batch(1)
    print(f"input: {to_text(src[0]):20s} -> output: {to_text(greedy_decode(model, src)[0])}")
```

**🔍 Explanation.**
- `@torch.no_grad()`: no gradient tracking during generation (faster, less memory).
- `model.eval()`: turns dropout off. `model.train()` at the top of each training step turns it back on.
- `logits[:, -1]`: we only need the prediction at the **last** position, the next token.
- `.argmax(dim=-1)`: greedy: take the single most likely token. (Beam search and sampling are in Chapter 10.)
- `torch.cat([...], dim=1)`: append the new token to the sequence. Next iteration, the decoder sees one more token.
- `to_text` stops at the first `<eos>` and converts IDs back to digits.
- **The training loop is the four steps from Chapter 3.7**, nothing more. `logits.reshape(-1, VOCAB)` flattens (B, T, V) to (B·T, V), because `CrossEntropyLoss` wants a list of predictions and a list of targets.

### ✅ Run it
```bash
OMP_NUM_THREADS=4 python train_reverse.py
```
`OMP_NUM_THREADS=4` tells PyTorch to use 4 CPU threads, the setting the transcript below was made with.
```
234,304 parameters
step  200  loss 1.081  accuracy 38%
step  400  loss 0.804  accuracy 84%
step  600  loss 0.680  accuracy 84%
step  800  loss 0.620  accuracy 92%
step 1000  loss 0.574  accuracy 96%
step 1200  loss 0.589  accuracy 96%
step 1400  loss 0.619  accuracy 98%
step 1600  loss 0.559  accuracy 99%
step 1800  loss 0.580  accuracy 98%
step 2000  loss 0.576  accuracy 100%
input: 6 9 8 2 2 1 8 8 2 3  -> output: 3 2 8 8 1 2 2 8 9 6
input: 7 7 7 6 8 0 4 6      -> output: 6 4 0 8 6 7 7 7
input: 7 5 1 2 5 4 6        -> output: 6 4 5 2 1 5 7
input: 0 7 7 0              -> output: 0 7 7 0
input: 3 0 1 0 2 9          -> output: 9 2 0 1 0 3
```
(Measured with `OMP_NUM_THREADS=4 python train_reverse.py`: 23–49 s across x86 CPU runs; 42 s on the DGX Spark's Arm CPU, which printed loss 0.544 at step 2000. The losses and accuracies change with the machine and with the number of threads, because floating-point sums are added in a different order; with `OMP_NUM_THREADS=1` the same script printed loss 0.550 at step 2000. Every run should still reach about 100%.)

**Why doesn't the loss go to 0?** Label smoothing. With $\epsilon=0.1$ the model is trained to put only ~90% on the right answer, so the minimum loss is the entropy of that smoothed target, about 0.5 here. Accuracy is what tells you it learned the task.

Look at what `accuracy()` measures: 200 sequences drawn fresh by `make_batch`. Apart from some of the shortest ones (there are only 1,000 possible length-3 sequences), the model has almost certainly never trained on them. So this run answers a research question, *did the model learn to reverse in general?*, with held-out evidence: about 100% exact match on new sequences. It does not answer the 🧠 question, which is about a model that only ever sees one fixed batch; the 🔬 experiment at the end of this chapter builds that case on purpose.

---

## Step 12: Look inside

Add this to the end of `train_reverse.py` (or run it in a `python` session after training):
```python
src = torch.tensor([[4, 5, 6, 7, 8, 9]])       # digits 1 2 3 4 5 6
out = greedy_decode(model, src)
model.eval()
with torch.no_grad():
    model(src, torch.cat([torch.tensor([[BOS]]), out[:, :6]], dim=1))
w = model.decoder.layers[-1].cross_attn.attn_weights[0].mean(0)   # average over heads
print(w.round(decimals=2))
```
The recorded run shows an **anti-diagonal** (rows = output steps, columns = input positions):
```
tensor([[0.00, 0.00, 0.00, 0.00, 0.00, 1.00],     ← output 1 ("6") looks at input 6
        [0.00, 0.00, 0.00, 0.00, 0.98, 0.01],     ← output 2 ("5") looks at input 5
        [0.00, 0.00, 0.01, 0.97, 0.02, 0.00],
        [0.00, 0.01, 0.98, 0.01, 0.00, 0.00],
        [0.07, 0.93, 0.00, 0.00, 0.00, 0.00],
        [0.97, 0.02, 0.00, 0.00, 0.00, 0.00],     ← output 6 ("1") looks at input 1
        [0.42, 0.02, 0.00, 0.04, 0.42, 0.10]])    ← the step that predicts <eos>
```
The recorded model learned to put attention on mirror positions through gradient descent on examples. That is one observed *learned alignment*. Another model could reverse correctly with a different map, because its encoder states can mix positions. (Chapter 20.10 measures this anti-diagonal over 256 inputs and looks at every other head of this model.)

Keep the research status of this picture straight: it is one input, one layer, averaged over heads. It is strong evidence that *this* model aligns mirror positions on *this* input, and an anecdote about everything else. The question "does it always do this?" needs the 256-input measurement of Chapter 20.10.

---

### 🔬 Do: an experiment, end to end

**Research move: a held-out comparison.** Measure the same two metrics on data the model trained on and data it never saw, against an untrained baseline, across three seeds. A training number alone cannot separate "learned the task" from "memorized the examples"; the gap between the two sets can.

Hypothesis: a model can learn a tiny fixed set perfectly without learning to reverse in general. The script uses the reference solution's `Transformer` (`code/lab_solution/my_transformer.py`, the same code you typed). For each seed (0, 1, 2) it builds a small model ($d_\text{model}=32$, one encoder layer and one decoder layer, 4 heads, FFN width 64, no dropout) and trains it for 120 updates with Adam at learning rate 0.003 and plain cross-entropy (no label smoothing). Every update uses the *same* batch of 16 digit sequences of length 4; a separate random generator, seeded `1000+seed`, makes the data. It also makes 64 more sequences, all different from the 16 and from each other: the *held-out* set. The one thing we change (the *variable*) is the number of updates: 0 (the untrained *baseline*) versus 120. Two metrics, on both sets: the cross-entropy loss with teacher forcing (Chapter 7.6), averaged per target token and measured in *nats* (the unit you get with the natural log $\ln$, Chapter 2.12); and *exact match*, the fraction of sequences that greedy decoding (Step 11) reverses perfectly, including the final `<eos>`. Unlike Step 10, which draws fresh random data every step, this experiment deliberately reuses one batch.

Before running, keep the 🧠 prediction unchanged and write your decision criterion. From the repository root, run on the CPU:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch09_reversal_generalization.py --out work/chapters/ch09
```

Reference output **[run here]** (x86 CPU, four threads; full reference mode):

```text
[run here] CPU; chapter 09; mode=reference
seed | updates | train_CE_nats | heldout_CE_nats | train_exact_fraction | heldout_exact_fraction
0 | 0 | 3.50345 | 3.58138 | 0 | 0
0 | 120 | 0.00618042 | 3.53508 | 1 | 0
1 | 0 | 2.90051 | 3.0031 | 0 | 0
1 | 120 | 0.00543441 | 3.07502 | 1 | 0
2 | 0 | 3.42849 | 3.28788 | 0 | 0
2 | 120 | 0.00688037 | 2.9793 | 1 | 0
```

Copy this results-table template into your log; add one row per printed arm or seed, including failures:

| arm / seed | metric and units | prediction | measured | interpretation / limitation |
|---|---|---|---|---|
| baseline | | | | |
| intervention / control | | | | |

Each row is one seed at 0 or 120 updates. Why can training exact match go from 0 to 1 while the held-out loss barely changes? Does the teacher-forced loss answer the same question as exact match from greedy decoding? Look at every seed, including seed 1, whose held-out loss *rises*. Compare the held-out losses with $\ln 13\approx 2.56$ nats, the loss of a model that spreads its probability evenly over all 13 tokens: after 120 updates every seed is still above it (2.98 to 3.54), so on new inputs the trained model does *worse than uniform guessing*. Why can a model be confidently wrong on inputs it has not seen? The variance source is the seed (0, 1, 2), which changes the starting weights and the data; the spread of the held-out loss across seeds (2.98 to 3.54 nats at 120 updates in the reference run) is the error bar on "held-out loss barely changed". What would change your mind: held-out exact match rising along with training exact match; then "it only memorized" would not be supported here.

**What this does not show.** It does not show that the model *cannot* learn to reverse (Step 10's run did, with fresh data every step), and it does not say which missing ingredient matters most: varied data, more updates or a bigger model. Three seeds and 64 held-out sequences per seed are enough to see a 1-versus-0 gap, not to measure small differences. A good next experiment: a fresh batch every update for the same 120 updates. Keep this failing reference result in your log; do not quietly replace it with a better-looking run.

### 🛠 Build: the artefact

Keep a three-seed learning table separating training from held-out loss and generated accuracy, plus a proposed streaming-data control under `work/chapters/ch09/`. The driver saves `results.json`, `results.md`, `raw.txt` and `metadata.json` (command, environment and source hashes). Add your `log.md`, `abstract.md` and recorded explanation. The author's reference run is in `runs/research/reference/ch09/`; compare with it, do not copy it. Index the item in `work/chapters/README.md` for Chapter 50.

**Done when** this prints `ok`: your own run passes the chapter's checks (all six table rows (seeds 0–2 × 0 and 120 updates) report both the training and the held-out exact match), you have written `abstract.md`, and your `log.md` holds your scored prediction (the last `grep` rejects the unedited template line). The command cannot read that exact match counts the end token, and that your write-up does not call fitting the training batch generalization; check that yourself.

```bash
.venv/bin/python -c "import json; d=json.load(open('work/chapters/ch09/results.json')); assert len(d['rows']) == 6 and {'train_exact_fraction', 'heldout_exact_fraction'} <= set(d['columns'])" \
  && test -s work/chapters/ch09/abstract.md \
  && grep -E "^Prediction score: *(hit|near|miss)" work/chapters/ch09/log.md | grep -vq "hit / near" && echo ok
```

### 🗣 Speak: explain it out loud

**1. The 2-minute "fitting a batch is not learning the task" script.** Fill it in, record it (a phone memo is fine), listen once, and cross out any sentence your own numbers do not support.

- *Claim (20 s):* "Learning one small batch perfectly is not the same as learning to reverse: after 120 updates on the same 16 sequences, the model reversed ____ of them exactly and ____ of 64 new ones."
- *Why (40 s):* "Every update saw the same 16 sequences, so the model could ____ them. The 64 held-out sequences ____, so they test ____."
- *Evidence (40 s):* "Over three seeds, training loss fell from about ____ to ____ nats; held-out loss stayed near ____ (for seed 1 it even ____); exact match was ____ on training and ____ on held-out."
- *Caveat (20 s):* "One small model, one fixed batch, 120 updates: this does not tell us whether ____ or ____ is the main limit." Close with one sentence on what you would test next.

**2. Whiteboard, from memory:** draw teacher forcing and greedy generation side by side; mark where the true previous tokens go in during training, where the model's own outputs go in during generation, and where the held-out sequences are kept apart from training. Repeat tomorrow and a week later; keep the prompt and your corrected answer, which `code/research/anki_export.py` turns into flashcards (Chapter 38).

**3. Abstract (150 words, paper voice).** Write your own about your 🔬 result first, using your numbers. Then compare with this reference version:

> We test whether fitting one batch perfectly shows that the lab Transformer has learned to reverse. A width-32 model with one encoder layer and one decoder layer trains on the same sixteen length-four digit sequences for 120 Adam updates. Over three seeds, training cross-entropy fell to 0.00618042, 0.00543441 and 0.00688037 nats per target token. Greedy generation reversed every training sequence exactly, end token included. On sixty-four held-out sequences per seed, exact match stayed zero; final teacher-forced losses were 3.53508, 3.07502 and 2.9793, all above the uniform-guess loss ln 13 ≈ 2.56. In this small-data setup, fitting the batch did not produce a reversal rule that works on new sequences. Model and evaluation were fixed within each seed, but the experiment cannot say whether more varied data or more training is the main limit. A fresh batch every update, for the same 120 updates, would separate the two before enlarging the model or claiming the task is learned.

**4. The senior researcher's follow-up question.** After your 2 minutes, expect: *"Your Step 10 run reversed new sequences almost perfectly; this one got none right. Several things differ between the two runs. Which single change would you make first to find out which difference matters, and what result would you predict?"* Answer aloud before reading on. *(A good answer lists the differences (fixed batch versus fresh data, 120 versus 2,000 updates, model size, label smoothing), then changes only one, keeping the rest of this experiment identical: a fresh batch every update for the same 120 updates. It states a prediction and a threshold before running (for example, "held-out exact match above 0.1 on at least two of three seeds") so the result can come out against it.)*

**5. More research-discussion questions** (answer aloud, then read the model answer).

- *"Why not report only the share of correct tokens?"* *(A sequence that is partly right can hide that the whole reversal failed. Report exact matches of whole generated sequences, end token included, next to the loss.)*
- *"Does zero held-out exact match prove the code is broken?"* *(No. Fitting the training batch is a useful check that the code is wired correctly (Chapter 4.9); too little data or too little training can still stop it working on new sequences. Try a fresh batch every update before blaming either.)*

### 📓 Act: the researcher's log

Create `work/chapters/ch09/log.md` with this entry (the fields of [`research_log_template.md`](../code/research/research_log_template.md), the same in every chapter):

```text
# Research log entry: Chapter 9, build it yourself
Date (include timezone):
Question:    After 120 updates on one fixed batch, is the share of sequences reversed exactly right higher on the 16 training sequences, higher on the 64 new ones, or about the same?
Prediction:  (🧠, written before reading on) training higher / new higher / about the same: __
Setup:       code/research/experiments/ch09_reversal_generalization.py --out work/chapters/ch09; CPU, OMP_NUM_THREADS=4; seeds 0, 1, 2; data seeds 1000+seed
Result:      exact match at 120 updates, training __, held-out __; held-out loss __, __, __ (reference run: 1 and 0 for every seed; 3.53508, 3.07502, 2.9793 nats); results.md, raw.txt
Interpretation (what you saw, kept separate from why you think it happened):
Surprise:    the number I got most wrong, and why I think I got it wrong
Prediction score: hit / near / miss
Decision:    continue / revise / stop, and why
Next:        one experiment that would tell two explanations apart, and how many minutes it would take
Critique received:
My response (agree / disagree, with evidence / next step):
```

**Score the prediction** before you plan the next experiment, and do not change what counts as success after seeing the output: "hit" if you said *higher on training*, "near" if you said higher on training but expected the new sequences well above zero, "miss" otherwise. Over months, the pattern of your misses is the log's most useful content. Add the whiteboard task to your flashcards and look back at this prediction in your monthly review ([`MENTOR.md`](../MENTOR.md)).

**Open questions this chapter leaves** (pick one for "Next"):

- How does the way you decode change what an evaluation measures? ([Chapter 10](10_training_and_inference.md))
- How do you tell memorizing apart from a training run that is not working? ([Chapter 44](44_debugging_training_runs.md))

**Submit for critique.** Fill [`critique_prompt.md`](../code/research/critique_prompt.md) with your log entry, abstract, results table and raw output, and paste it into Claude Code or Codex together with [`rubric.md`](../code/research/rubric.md). The rubric scores five things: how exactly your claim is stated, whether the experiment could have shown you were wrong, whether the numbers support what you say, how clearly you wrote it, and how good your next step is. One command fills the prompt:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch09/log.md ABSTRACT=work/chapters/ch09/abstract.md \
  RESULTS=work/chapters/ch09/results.md RAW=work/chapters/ch09/raw.txt > work/chapters/ch09/critique_prompt.txt
```

`critique_prompt.txt` is exactly what you paste; any slot you left unfilled stays visible as `{{SLOT}}` and is named on the terminal. Read the critique, wait at least an hour, then fill in the log's last two lines: the critique (with the model and date) under "Critique received", and three lines under "My response": **agree** / **disagree, with evidence** / **next step**.

## ✅ Check yourself

Use the checkpoint checks above and the challenges below to verify your build.

## 🏆 You did it. Now make it yours

Challenges, roughly in order of difficulty:

1. **Break it on purpose.** Remove the causal mask (use only the padding mask in `make_tgt_mask`). Training loss drops *faster* (why?), but generation accuracy collapses. Explain why. *(Hint: Chapter 6.5.)*
2. **Remove positional encoding.** What happens to accuracy on reversal? Why? *(Chapter 8.6.)*
3. **Remove the $\sqrt{d_k}$ scaling** and increase `d_model` to 256 with 2 heads. Compare training curves.
4. **Sorting task:** change `make_batch` so the target is `sorted(digits)`. Is it harder or easier than reversal?
5. **Pre-LN:** change `ResidualNorm` to `x + self.dropout(sublayer(self.norm(x)))` and add a final `nn.LayerNorm` after the encoder and decoder stacks. Does it train faster with a larger learning rate?
6. **Decoder-only GPT:** delete the encoder and cross-attention, keep masked self-attention + FFN, and train next-character prediction on a text file. Compare with `code/03_train_tiny_gpt.py`. (Chapter 19 is a full lab for exactly this, with the modern recipe.)
7. **Rebuild from memory.** Close this chapter. Open a new empty file. Using only the paper's equations, write `my_transformer.py` again. Check it with `checkpoints.py`.

When #7 works, you understand the Transformer.

## Sources

All URLs were opened on 2026-12-08. The lab's own outputs come from PyTorch 2.15.0 (CPU build) and Python 3.13.5 on the laptop; library behaviour cited below was read in the PyTorch 2.15 pages and, where marked “run”, also confirmed by running it here. The paper was read in arXiv version 7. The claim-by-claim record is `runs/review_20261208/cite-b/sources_checked_09_lab.md` (local/historical artifact omitted).

**Primary sources**

1. A. Vaswani and 7 co-authors, “Attention Is All You Need”, NIPS 2017, <https://arxiv.org/abs/1706.03762> (v7: <https://arxiv.org/html/1706.03762v7>). Eq. 1 (Step 1); §3.2.2, “Concat” and W^O (Step 2); Eq. 2 and §3.3, 512 → 2048 → 512 (Step 3); §3.1 and §5.4, `LayerNorm(x + Sublayer(x))` with dropout on each sub-layer output (Step 4); §3.1, the two and three sub-layers (Steps 5 and 6); §3.5, the sine and cosine formulas (Step 7); §3.2.3, masking (Step 8); §3.4, the shared weight matrix and the √d_model factor, and §5.4, “we apply dropout to the sums of the embeddings and the positional encodings”, and Table 3, the base values (Step 9); §5.1, the shared source-target vocabulary (Step 9); §5.3, Adam with β₁ = 0.9, β₂ = 0.98, ε = 10⁻⁹, and Eq. 3 (Step 10); §5.4, ε_ls = 0.1 (Step 10); §6, evaluation on newstest2013 and newstest2014 (🧠). Accessed 2026-12-08.
2. *PyTorch 2.15 documentation*, PyTorch Foundation. [`scaled_dot_product_attention`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html) (the built-in that Checkpoint 1 compares with). [`torch.Tensor`](https://docs.pytorch.org/docs/2.15/tensors.html): `Tensor.T` “Returns a view of this tensor with its dimensions reversed”, with a warning that this use on tensors that are not 2-D is deprecated (Step 1, common mistakes; run). [`Dropout`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Dropout.html): zeroes elements during training and scales the rest by 1/(1 − p); the identity in evaluation (Step 4, Step 11). [`LayerNorm`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.LayerNorm.html): mean and standard deviation over the last dimensions, learnable γ and β (Step 4). [`ModuleList`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.ModuleList.html): “modules it contains are properly registered” (Step 5). [`Module.register_buffer`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Module.html): a buffer is “not … a model parameter” and is saved with the module (Step 7). [`torch.nn.init`](https://docs.pytorch.org/docs/2.15/nn.init.html): `xavier_uniform_`, “also known as Glorot initialization” (Step 9). [`CrossEntropyLoss`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html): the input is “unnormalized logits”; `ignore_index`; `label_smoothing` (Steps 9 and 10). [`Adam`](https://docs.pytorch.org/docs/2.15/generated/torch.optim.Adam.html) and [`LambdaLR`](https://docs.pytorch.org/docs/2.15/generated/torch.optim.lr_scheduler.LambdaLR.html): the learning rate is “the initial lr times a given function” (Step 10). [`no_grad`](https://docs.pytorch.org/docs/2.15/generated/torch.no_grad.html) (Step 11). Accessed 2026-12-08.
3. X. Glorot and Y. Bengio, “Understanding the difficulty of training deep feedforward neural networks”, AISTATS 2010, <https://proceedings.mlr.press/v9/glorot10a/glorot10a.pdf> (the “normalized initialization” behind Xavier-uniform; Step 9). Accessed 2026-12-08.
4. C. Szegedy, V. Vanhoucke, S. Ioffe, J. Shlens and Z. Wojna, “Rethinking the Inception Architecture for Computer Vision”, 2015, <https://arxiv.org/abs/1512.00567> (label smoothing, the method `label_smoothing=0.1` implements; Step 10). Accessed 2026-12-08.
5. D. P. Kingma and J. Ba, “Adam: A Method for Stochastic Optimization”, ICLR 2015, <https://arxiv.org/abs/1412.6980> (Step 10). Accessed 2026-12-08.

**Secondary sources to expand with**

- A. Rush and others, *The Annotated Transformer*, Harvard NLP, <https://nlp.seas.harvard.edu/annotated-transformer/>: another complete PyTorch build of the same paper, to compare with yours line by line.
- A. Karpathy, *nanoGPT*, <https://github.com/karpathy/nanoGPT>, and the course *Neural Networks: Zero to Hero*, <https://karpathy.ai/zero-to-hero.html>: a decoder-only build from scratch, the natural follow-up to challenge 6.
- A. Zhang, Z. C. Lipton, M. Li and A. J. Smola, *Dive into Deep Learning*, chapter “Attention Mechanisms and Transformers”, <https://d2l.ai/chapter_attention-mechanisms-and-transformers/index.html>: each component with runnable code and exercises.
- The authors' code, *tensor2tensor*, <https://github.com/tensorflow/tensor2tensor>: the original implementation, for the details the paper leaves out (dropout inside attention and the feed-forward network, the initializer).

**Unverified claims**

- Xavier-uniform as the initializer (Step 9): the paper does not name one. It is this lab's choice; the authors' `transformer_base_v1` sets `uniform_unit_scaling`.
- “About 0.5” for the loss floor (Step 10): not from a source. Computed here: the entropy of PyTorch's smoothed target for 13 classes and ε = 0.1 is 0.537 nats, with 0.908 on the correct class.
- PyTorch functions used but whose pages were not opened: `nn.Embedding`, `nn.Linear`, `torch.tril`, `masked_fill`, `torch.finfo`, `Tensor.view`, `contiguous`. The lab's checkpoints exercise them.
- “Type the code instead of pasting it. Your fingers learn the shapes” and the 5–7 hour estimate: teaching judgments, not measured facts.

Next: [Chapter 10: Training and inference in depth →](10_training_and_inference.md)
