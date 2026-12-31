# Chapter 25: Efficient attention, long context, and the alternatives (state-space models)

> **Level:** 301–401. Assumes Chapters 8, 12, 15, 19.
> **Goal:** Measure the quadratic wall; derive and implement FlashAttention's forward *and* backward pass and check it against autograd; implement sliding-window and linear attention and measure what they cost in quality; extend a RoPE model's context (position interpolation, NTK, YaRN) and measure it; derive state-space models from a differential equation to Mamba's selective scan, implement one, and compare it with attention on language modelling and exact copying; implement speculative decoding and prove it is exact.
> **Code:** `code/17_efficient_attention.py` (all experiments and figures, ~2 min on 4 CPU threads; `--quick` halves the training), `code/test_efficient_attention.py`. · notebook: [notebooks/nb25_efficient_attention.ipynb](../notebooks/nb25_efficient_attention.ipynb)

---

Chapter 8.13 did the arithmetic: self-attention costs $2n^2d$ multiply-adds per layer, everything else $12nd^2$, so attention dominates once $n > 6d$. (That count assumes $d_\text{ff}=4d$ and includes only the matrix multiplications: the two in attention, the four projections and the two feed-forward layers. The softmax, the mask, the layer norms and the residual additions are left out.) Chapter 12.8–12.9 named the responses in one paragraph each: FlashAttention, sparse and linear attention, RoPE scaling, state-space models. This chapter opens each of those paragraphs up to the level where you can implement it, test it, and measure it. Every number below comes from one script. Run it once and keep the output next to you:

```bash
OMP_NUM_THREADS=4 python code/17_efficient_attention.py
```

The machine was shared with other jobs while we measured, so absolute times are noisy by perhaps ±30 %; ratios and exponents are what matter.

### 🧠 Think: the question behind this chapter

When does restricting context change quality, and when are we reading optimization noise? [Mistral’s authors](../paper/explainers/jiang_mistral_7b_2310.06825.md) used sliding-window attention to manage context costs; full causal attention provides the comparison here. The chapter’s non-monotonic single-seed window result calls for a controlled replication. Predict the sign of window-8 minus full-window validation loss averaged over paired seeds.

Prediction: ____ (write it in your log before continuing)

---

## 25.1 The wall, measured

**Simple version.** For $T$ tokens, attention builds a $T\times T$ table of scores. Double $T$ and the table has four times as many entries: four times the arithmetic, four times the memory. Everything else in the block (projections, FFN) only doubles.

**What exactly is stored.** Take one head, $d=64$, float32, causal, and run forward + backward through the plain implementation of Chapter 8.5 (`standard_attention`). Autograd keeps, for the backward pass: $Q$ and $K$ (for $dK$ and $dQ$), the boolean mask (for `masked_fill`'s backward), the softmax output $A$ (for the softmax VJP of §8.3), and $V$ (for $dA$). At $T=1024$ that is $A$: $1024^2\times4 = 4{,}194{,}304$ bytes, the mask: $1{,}048{,}576$ bytes, $Q,K,V$: $3\times1024\times64\times4=786{,}432$ bytes; total $6{,}029{,}312$. We count these with `torch.autograd.graph.saved_tensors_hooks` (tensors sharing storage counted once) and the script reports exactly that number.

```
    T  fwd+bwd ms  saved bytes (standard)  saved bytes (flash)  ratio
  128         0.2                 180,224              131,584    1.4
  256         0.3                 524,288              263,168    2.0
  512         1.3               1,703,936              526,336    3.2
 1024        10.9               6,029,312            1,052,672    5.7
 2048        66.6              22,544,384            2,105,344   10.7
 4096       602.5              87,031,808            4,210,688   20.7
fitted exponents over T >= 1024: time ~ T^2.89, standard memory ~ T^1.93, flash memory ~ T^1.00
fitted exponents over all T:     time ~ T^2.40, standard memory ~ T^1.79, flash memory ~ T^1.00
time ratio T=4096 / T=2048: 9.0x (pure T^2 would be 4x)
```

Three things to read off:

1. **Memory is quadratic.** Over $T\ge1024$ the fit is $T^{1.93}$; the exponent is slightly below 2 only because the $O(T)$ terms ($Q,K,V$) have not yet vanished. At $T=4096$ one head of one layer keeps 87 MB; GPT-2 small (12 heads, 12 layers) would keep 12.5 GB for a single sequence. That is Chapter 15.13's table with $T$ made large.
2. **Time is *worse* than quadratic on this CPU.** Doubling $T$ from 2048 to 4096 costs 9.0×, not 4× (the fitted exponent over $T\ge1024$ is 2.89; in three earlier runs on the same shared machine it was 2.58–2.67, so the exact value is noisy, the excess over 2 is not). The $4096^2$ float32 matrix is 64 MiB ($4096^2\times4 = 67{,}108{,}864$ bytes, about 67 MB), larger than the processor's cache, so every pass over it (scores, mask, softmax, matmul, and again in backward) streams from main memory. This is the memory-traffic effect that FlashAttention is built around (§25.4), visible even without a GPU.
3. **The flash column grows linearly** ($T^{1.00}$): it is exactly $4\,T\,d\times4$ bytes for $Q,K,V,O$ plus $4T$ bytes for one float per row. At $T=1024$: $1{,}048{,}576+4{,}096=1{,}052{,}672$. The ratio at 4096 is already 20.7×.

**The crossover.** Chapter 8.13 predicts attention's two matmuls ($2n^2d$) overtake the four projections plus FFN ($12nd^2$) at $n=6d$. For $d=64$ that is $n=384$. Measured (forward only, ms):

```
    n    core  proj+FFN  ratio
   64    0.02      0.05   0.42
  128    0.04      0.07   0.55
  256    0.11      0.12   0.86
  384    0.19      0.17   1.11
  512    0.33      0.22   1.50
  768    0.71      0.31   2.27
 1024    1.24      0.41   3.03
 2048    5.67      0.79   7.21
```

The ratio crosses 1 between $n=256$ and $n=384$, where the FLOP count says it should; past that, attention's share only grows (the softmax and mask are extra, non-matmul work that the FLOP count ignores, which is why the ratio keeps climbing faster than $n/6d$).

![The quadratic wall](figures/eff_attention_wall.png)

---

## 25.2 FlashAttention, part 1: the forward pass on tiles

**Simple version.** You cannot hold the whole $T\times T$ table, so compute it a tile at a time and throw each tile away as soon as its contribution to the output is folded in. The only obstacle is the softmax, whose denominator needs *all* scores of a row. The fix is the online softmax of Chapter 12.8: keep a running maximum $m$ and a running sum $\ell$, and rescale what you already accumulated whenever the maximum moves.

**Worked example** (one query, three keys, scores $1, 3, 2$, tiles of size 2 then 1). Tile 1 holds scores $[1,3]$: $m=3$, $\ell=e^{1-3}+e^{0}=1.1353$. Tile 2 holds $[2]$: the maximum stays 3, so the rescale factor is $e^{3-3}=1$ and $\ell=1.1353+e^{2-3}=1.5032$. Check against the direct computation: $e^1+e^2+e^3=30.193$, and $e^{-3}\times30.193=1.5032$. The per-row log-sum-exp is $L=m+\log\ell=3+\log1.5032=3.4076$, and $\log30.193=3.4076$. Same number, never more than two scores in memory at once.

**Formal version.** For a tile of queries $Q_i$ (rows $i$) and a tile of keys/values $K_j, V_j$, with $S_{ij}=Q_iK_j^\top/\sqrt d$ (a small $b_q\times b_k$ block), the state per query row is $(m, \ell, \text{acc})$ and the update on seeing tile $j$ is

$$m' = \max(m,\ \mathrm{rowmax}\,S_{ij}),\qquad \ell' = e^{m-m'}\ell + \mathrm{rowsum}\,e^{S_{ij}-m'},\qquad \text{acc}' = e^{m-m'}\,\text{acc} + e^{S_{ij}-m'}\,V_j .$$

After the last tile, $O_i=\text{acc}/\ell$ and $L_i=m+\log\ell$. This is Chapter 12.8's recurrence with the scalar query replaced by a block of queries (so $m,\ell$ are vectors and the rescale is a per-row multiply). For causal attention, a query tile only needs key tiles up to its own diagonal, and the tile that straddles the diagonal gets the $-\infty$ mask applied inside it.

**Pseudo-code** (this is `flash_forward`):

```
for each query tile i:
    m = -inf, l = 0, acc = 0                       # per query row
    for each key tile j (j <= i if causal):
        S = Q_i K_j^T / sqrt(d);  mask the diagonal tile if needed
        m_new = max(m, rowmax(S))
        alpha = exp(m - m_new);  P = exp(S - m_new[:, None])
        l = alpha * l + rowsum(P);  acc = alpha[:, None] * acc + P @ V_j
        m = m_new
    O_i = acc / l[:, None];  L_i = m + log(l)
```

```python
def flash_forward(q, k, v, block_q=64, block_k=64, causal=True):
    """q, k, v: (..., T, d). Returns O (..., T, d) and L (..., T) = m + log(l)."""
    T, d = q.shape[-2], q.shape[-1]
    scale = 1.0 / math.sqrt(d)
    O = torch.empty_like(q)
    L = torch.empty(q.shape[:-1], dtype=q.dtype, device=q.device)
    for i in range(0, T, block_q):
        qi = q[..., i:i + block_q, :]                                 # (..., bq, d)
        bq = qi.shape[-2]
        m = torch.full(qi.shape[:-1], float("-inf"), dtype=q.dtype, device=q.device)  # (..., bq)
        l = torch.zeros_like(m)                                      # (..., bq)
        acc = torch.zeros_like(qi)                                   # (..., bq, d)
        k_end = min(T, i + bq) if causal else T                      # causal: no keys after the block
        for j in range(0, k_end, block_k):
            kj, vj = k[..., j:j + block_k, :], v[..., j:j + block_k, :]  # (..., bk, d)
            s = qi @ kj.transpose(-2, -1) * scale                    # (..., bq, bk) tile of scores
            if causal and j + kj.shape[-2] > i:                      # tile touches the diagonal
                rows = torch.arange(i, i + bq, device=q.device)[:, None]
                cols = torch.arange(j, j + kj.shape[-2], device=q.device)[None, :]
                s = s.masked_fill(cols > rows, float("-inf"))
            m_new = torch.maximum(m, s.amax(dim=-1))                 # (..., bq) new running max
            alpha = torch.exp(m - m_new)                             # rescale factor for old totals
            p = torch.exp(s - m_new[..., None])                      # (..., bq, bk) unnormalised weights
            l = l * alpha + p.sum(dim=-1)
            acc = acc * alpha[..., None] + p @ vj
            m = m_new
        O[..., i:i + block_q, :] = acc / l[..., None]
        L[..., i:i + block_q] = m + torch.log(l)
    return O, L
```

It is exact, not approximate. With $B=2$, $H=3$, $T=200$, $d=64$, $32\times32$ tiles (so the last tiles are partial) in float64:

```
forward: max |flash - standard| = 1.11e-15  (B=2, H=3, T=200, d=64, tiles 32x32, float64)
```

**What is saved for backward.** Only $Q, K, V, O$ and $L$. Not $A$, not $S$, not even the mask: the backward pass will rebuild whatever tile it needs from $Q$, $K$ and $L$. That single float per row is the whole trick: Chapter 15.13 called it "one saved number per row, the softmax normaliser".

---

## 25.3 FlashAttention, part 2: the backward pass by recomputation

**Simple version.** Backward needs the attention weights $A$ (Chapter 8.5 uses them in $dV=A^\top dO$ and in the softmax VJP). We did not keep them. But a tile of $A$ is cheap to rebuild: $P_{ij}=\exp(S_{ij}-L_i)$, where $S_{ij}$ is one small matmul and $L_i$ is the saved row normaliser. So the backward loops over tiles again, recomputes each $P_{ij}$, uses it, and discards it. Twice the arithmetic of the forward's score computation; no $T\times T$ memory.

**Formal version.** Start from Chapter 8.5:

$$dV=A^\top dO,\qquad dA=dO\,V^\top,\qquad dS=A\odot\big(dA-\mathrm{rowsum}(dA\odot A)\big),\qquad dQ=\tfrac{1}{\sqrt d}\,dS\,K,\qquad dK=\tfrac{1}{\sqrt d}\,dS^\top Q.$$

The term $\mathrm{rowsum}(dA\odot A)$ is the only one that couples a whole row, and it looks like it needs the full row of $A$. It does not. Write it out for row $i$:

$$\sum_j dA_{ij}A_{ij}=\sum_j (dO_i\cdot v_j)\,A_{ij}=dO_i\cdot\Big(\sum_j A_{ij}v_j\Big)=dO_i\cdot O_i .$$

So $D_i := \mathrm{rowsum}(dO\odot O)_i$ equals Chapter 8.5's $\mathrm{rowsum}(dA\odot A)_i$, and it needs only $dO$ and the saved $O$: one $T$-vector computed before any tile loop. The script checks the identity numerically: `D = rowsum(dO*O) vs rowsum(dA*A): max diff 1.07e-14`. With $D$ in hand, every remaining formula is tile-local:

$$P_{ij}=e^{S_{ij}-L_i},\qquad dV_j \mathrel{+}= P_{ij}^\top dO_i,\qquad dP_{ij}=dO_i V_j^\top,\qquad dS_{ij}=P_{ij}\odot(dP_{ij}-D_i),\qquad dQ_i\mathrel{+}=\tfrac{dS_{ij}K_j}{\sqrt d},\qquad dK_j\mathrel{+}=\tfrac{dS_{ij}^\top Q_i}{\sqrt d}.$$

(FlashAttention's paper writes $dP$ for what Chapter 8.5 calls $dA$; they are the same matrix.) The implementation loops over key tiles on the outside, so $dK_j, dV_j$ are accumulated in registers and written once, while $dQ_i$ is accumulated across the loop (FlashAttention-2 does it this way too):

```python
def flash_backward(q, k, v, O, L, dO, block_q=64, block_k=64, causal=True):
    """Recomputes P = exp(S - L) tile by tile. Returns dQ, dK, dV."""
    T, d = q.shape[-2], q.shape[-1]
    scale = 1.0 / math.sqrt(d)
    D = (dO * O).sum(dim=-1)                                         # (..., T)  = rowsum(dA * A)
    dq, dk, dv = torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(v)
    for j in range(0, T, block_k):                                   # outer loop: key/value tiles
        kj, vj = k[..., j:j + block_k, :], v[..., j:j + block_k, :]  # (..., bk, d)
        bk = kj.shape[-2]
        dkj, dvj = torch.zeros_like(kj), torch.zeros_like(vj)
        i_start = (j // block_q) * block_q if causal else 0          # first query tile that sees j
        for i in range(i_start, T, block_q):                         # inner loop: query tiles
            qi, dOi = q[..., i:i + block_q, :], dO[..., i:i + block_q, :]
            Li, Di = L[..., i:i + block_q], D[..., i:i + block_q]
            bq = qi.shape[-2]
            s = qi @ kj.transpose(-2, -1) * scale                    # (..., bq, bk) recomputed scores
            if causal and j + bk > i:
                rows = torch.arange(i, i + bq, device=q.device)[:, None]
                cols = torch.arange(j, j + bk, device=q.device)[None, :]
                s = s.masked_fill(cols > rows, float("-inf"))
            p = torch.exp(s - Li[..., None])                         # (..., bq, bk) exact softmax tile
            dvj = dvj + p.transpose(-2, -1) @ dOi                    # dV_j += P^T dO_i
            dp = dOi @ vj.transpose(-2, -1)                          # (..., bq, bk) dP = dO V^T
            ds = p * (dp - Di[..., None])                            # dS = P * (dP - D)
            dq[..., i:i + block_q, :] += ds @ kj * scale             # dQ_i += dS K_j / sqrt(d)
            dkj = dkj + ds.transpose(-2, -1) @ qi * scale            # dK_j += dS^T Q_i / sqrt(d)
        dk[..., j:j + block_k, :] = dkj
        dv[..., j:j + block_k, :] = dvj
    return dq, dk, dv
```

Wrapping both in a `torch.autograd.Function` makes it a drop-in replacement for `standard_attention`:

```python
class FlashAttentionFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, causal, block):
        O, L = flash_forward(q, k, v, block, block, causal)
        ctx.save_for_backward(q, k, v, O, L)                         # O(T d) + O(T): no (T, T) matrix
        ctx.causal, ctx.block = causal, block
        return O

    @staticmethod
    def backward(ctx, dO):
        q, k, v, O, L = ctx.saved_tensors
        dq, dk, dv = flash_backward(q, k, v, O, L, dO, ctx.block, ctx.block, ctx.causal)
        return dq, dk, dv, None, None
```

**Measurement.** Gradients against autograd of the standard implementation (float64, $B=2$, $H=3$, $T=200$, tiles 32):

```
backward: max |dQ flash - dQ autograd| = 2.83e-15
backward: max |dK flash - dK autograd| = 4.79e-15
backward: max |dV flash - dV autograd| = 3.55e-15
saved bytes at T=1024, d=64, float32: standard 6,029,312 vs flash 1,052,672 -> 5.7x less
time fwd+bwd at T=1024: standard 9.7 ms, our Python-loop flash 9.9 ms, F.scaled_dot_product_attention 3.2 ms
tiles computed at T=1024, block 64: causal 136 of 256 (53%)
```

`test_tiled_backward_equals_autograd_float64` repeats this with tiles of 8 on $T=37$ (so every tile boundary case is exercised) at `atol=1e-8`. The memory ratio of 5.7× at $T=1024$ is the one the test guards (≥ 4×); it grows with $T$ (20.7× at 4096, table in §25.1) because one side is $O(T^2)$ and the other $O(T)$. The causal skip computes 136 of 256 tiles: the 120 tiles above the diagonal are never touched, which is where causal FlashAttention gets close to its 2× over the non-causal version.

**Our loop is not faster, and that is fine.** 9.9 ms vs 9.7 ms in this run; 9.6 vs 12.9 ms and 9.1 vs 8.5 ms in two earlier runs on the same shared machine. The two are within the noise, and you should not expect a Python loop over 136 tiles, each a handful of small PyTorch calls, to beat one BLAS call. That it ties at all is because the standard version is already paying for memory traffic at $T=1024$ (a 4 MB matrix plus a 1 MB mask, written and re-read several times), which is the effect of the next section. The point of this implementation is that it is *correct and $O(T)$ in memory*, which you have now verified line by line; the point of the real kernel (3.2 ms) is §25.4.

---

## 25.4 Why the real thing is faster: memory traffic, not FLOPs

**Simple version.** A GPU has a small, very fast memory next to each compute unit (SRAM, about 200 KB per unit on an A100, around 19 TB/s in aggregate) and a large, slower memory (HBM, tens of GB, measured in a few TB/s). Standard attention writes $S$ to HBM, reads it back for the softmax, writes $A$, reads $A$ again for $AV$, and in backward reads $A$ twice more. For $T=4096$ and 32 heads that is gigabytes of traffic per layer. The arithmetic is not the bottleneck; the trips are. FlashAttention's tiles are sized so that $Q_i, K_j, V_j, S_{ij}$ fit in SRAM; the only HBM traffic is reading $Q,K,V$ and writing $O$ and $L$.

**Formal version (the IO-complexity bound).** With SRAM size $M$ words, standard attention moves $\Theta(T^2)$ words between HBM and SRAM (it must at least write and read the $T\times T$ matrix). FlashAttention moves $\Theta(T^2 d^2/M)$ words: each key tile is loaded once per query tile, there are $T/b_q$ query tiles, and $b_q$ is bounded by $M/d$. Since $d^2\ll M$ on real hardware ($d=64$ or $128$, $M\approx 100$ KB $\approx 25{,}000$ floats), that is a large constant-factor reduction, and the paper (Dao et al., 2022, ["FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness"](https://arxiv.org/abs/2205.14135)) proves no exact algorithm can do asymptotically better for $M$ in the practical range. We saw the same physics on the CPU in §25.1: the 9.0× jump from $T=2048$ to $4096$ is the cost of a matrix that no longer fits in cache.

**FlashAttention-2 and -3 (one paragraph).** FlashAttention-2 (Dao, 2023) reorganises the work: the outer loop runs over query tiles so that $O_i$ and $L_i$ stay in registers and are written once, the non-matmul operations (the rescaling by $\alpha$, the divisions) are reduced because the final $1/\ell$ normalisation is applied once at the end, and the work is split across GPU warps along the query dimension instead of the key dimension to cut shared-memory traffic; it reaches 50–73 % of the hardware's peak matmul throughput versus 25–40 % for the original. FlashAttention-3 (Shah et al., 2024) targets Hopper GPUs: it overlaps the matmuls with the softmax exponentials (which run on different hardware units) through asynchronous pipelining, and adds FP8 support with block-wise scaling. None of this changes the mathematics you implemented; it changes who waits for whom.

**How you get it.** `F.scaled_dot_product_attention(q, k, v, is_causal=True)` dispatches to a FlashAttention kernel on supported GPUs and to a memory-efficient tiled kernel elsewhere (3.2 ms above, on CPU, with the same $O(T)$ memory). The lab GPT of Chapter 19 writes the scores explicitly so you can look at `attn_weights`; replacing that line with `F.scaled_dot_product_attention` is the one-line change for long contexts.

---

## 25.5 Sliding-window and sparse attention

**Simple version.** If attention is too expensive because every token looks at every other token, let each token look only at its $w$ nearest predecessors. The paper proposed exactly this: "self-attention could be restricted to considering only a neighborhood of size $r$ in the input sequence centered around the respective output position. This would increase the maximum path length to $O(n/r)$" (§4), and Table 1 lists it as "Self-Attention (restricted)" with complexity $O(r\cdot n\cdot d)$. They called it future work (§7: "to investigate local, restricted attention mechanisms"). Longformer (2020), BigBird (2020) and Mistral 7B (2023) are that future work.

**The mask.** Query $i$ may attend key $j$ iff $0\le i-j<w$ (window $w$ includes the token itself); a *dilated* window additionally requires $(i-j)\bmod s=0$:

```python
def sliding_window_mask(T, window, dilation=1):
    i = torch.arange(T)[:, None]
    j = torch.arange(T)[None, :]
    diff = i - j
    return (diff >= 0) & (diff < window) & (diff % dilation == 0)
```

```
window 3, T = 8 (rows = queries, 1 = may attend):
  1 0 0 0 0 0 0 0
  1 1 0 0 0 0 0 0
  1 1 1 0 0 0 0 0
  0 1 1 1 0 0 0 0
  0 0 1 1 1 0 0 0
  0 0 0 1 1 1 0 0
  0 0 0 0 1 1 1 0
  0 0 0 0 0 1 1 1
dilated (window 3, dilation 2), row 7: [0, 0, 0, 0, 0, 1, 0, 1]
```

**Receptive field grows with depth.** One layer with window $w$ lets a token see $w$ tokens. Each of those saw $w$ tokens in the layer below, so after $L$ layers a token's output depends on the $1+L(w-1)$ most recent inputs (not $Lw$: the overlap of one token per layer is the token itself). The script composes the mask $L$ times as a boolean matrix product and counts:

```
receptive field of the last token (T = 256, window 8):
  1 layers:   8 tokens  (formula 1 + L(w-1) = 8)
  2 layers:  15 tokens  (formula 1 + L(w-1) = 15)
  4 layers:  29 tokens  (formula 1 + L(w-1) = 29)
  8 layers:  57 tokens  (formula 1 + L(w-1) = 57)
```

This is Table 1's $O(n/r)$ maximum path length: information travels at most $w-1$ positions per layer. Mistral 7B uses $w=4096$ and 32 layers, so in principle a token can be influenced by $1+32\times4095=131{,}041$ earlier tokens, and its KV cache (Chapter 10.8, 12.7) needs only the last $w$ keys and values per layer, a **rolling cache** whose size is bounded by $w$ regardless of sequence length: tokens older than $w$ are overwritten, and whatever they contributed survives only through the residual stream of younger tokens. Longformer and BigBird add a few **global tokens** that attend to and are attended by everything (a `[CLS]`, or other chosen or added positions; BigBird also lets every query attend a few random keys), which restores an $O(1)$ path length through one hub.

**Measurement: what does the window cost?** We trained the Chapter 19 lab GPT ($d=128$, 4 layers, block 128, batch 16, 600 steps, best weights kept as in Step 9c) on the paper text with full causal attention and with windows of 32 and 8 (receptive fields $1+4\times31=125$ and 29 tokens). Only the mask changes; the module is `WindowedAttention`, a subclass of the lab's `CausalSelfAttention`.

```
         model    params  best val  last val  best @ pos 96-128   time
          full   751,744     2.458     2.756              2.349    15s
     window 32   751,744     2.468     2.942              2.338    21s
      window 8   751,744     2.451     2.925              2.277    25s

mean loss by position in a 128-token window (best weights):
         model      0-8     8-32    32-64   64-128
          full    2.587    2.497    2.366    2.366
     window 32    2.550    2.542    2.369    2.378
      window 8    2.572    2.518    2.309    2.358
```

Read it honestly. Window 8 matches the full model (2.451 vs 2.458 best; 2.277 vs 2.349 at positions 96–128, where a long context would help most), and window 32 is slightly *worse* than both (2.468). A larger window changes optimization as well as available context, so this ordering alone cannot identify seed noise or bound the window effect; repeat a controlled multi-seed comparison. The "last val" column shows all three overfitting after their best (the paper text is 39,652 characters after whitespace collapsing, Chapter 19 Step 8), which is why the comparison is at the best checkpoint. The per-position table tells the same story: the full model's loss stops improving after position 32 (2.366 at 32–64 and at 64–128), so a context of a few dozen characters is all this character-level model has learned to use in 600 steps, and the window-8 model, whose receptive field ends at 29, is within 0.06 of it everywhere (and lower in three of the four bands). A window costs nothing measurable here because nothing beyond it was being used; Mistral's $w=4096$ is the same bet at a much larger scale; the Mistral 7B paper reports benchmark scores for the windowed model but no comparison against full attention.

**Where this leaves the 🧠 question.** The question was when restricting context changes quality, and when we are reading optimization noise. This table cannot separate the two. Each model was initialized and trained once, the best-loss gaps to the full model are −0.007 nats (window 8) and +0.010 nats (window 32), and the ordering is not even monotonic in window size. It is weak evidence against "window 8 is much worse at this scale" (one run each). It cannot tell "window 8 is slightly worse" from "slightly better", because there is no spread to compare with. The 🔬 Do block is the controlled replication: identical initial weights for both windows within each seed, three seeds, and a paired difference per seed.

![Loss by position for full and windowed models](figures/eff_window_position_loss.png)

---

## 25.6 Linear attention: the kernel view, and the RNN hiding inside

**Simple version.** Chapter 8.9 wrote attention as kernel smoothing: $o_i=\sum_j\kappa(q_i,k_j)v_j\big/\sum_j\kappa(q_i,k_j)$ with $\kappa=\exp(q\cdot k/\sqrt d)$. If the kernel were a plain dot product of *features*, $\kappa(q,k)=\phi(q)\cdot\phi(k)$, the sum over $j$ could be pulled apart: $\sum_j(\phi(q_i)\cdot\phi(k_j))v_j=\phi(q_i)^\top\big(\sum_j\phi(k_j)v_j^\top\big)$. The bracket is a $d\times d$ matrix that does not depend on $i$: compute it once, and every query is one $d\times d$ product. No $T\times T$ anything.

**Formal version.** With $\Phi_Q=\phi(Q)$, $\Phi_K=\phi(K)$ (row-wise):

$$O=\frac{(\Phi_Q\Phi_K^\top)V}{(\Phi_Q\Phi_K^\top)\mathbf 1}\quad\text{(softmax-style, }O(T^2d)\text{)}\qquad=\qquad\frac{\Phi_Q(\Phi_K^\top V)}{\Phi_Q(\Phi_K^\top\mathbf 1)}\quad\text{(reassociated, }O(Td^2)\text{)}.$$

The two are equal by associativity of matrix multiplication; the division is row-wise. Katharopoulos et al. (2020, "Transformers are RNNs") use $\phi(x)=\mathrm{elu}(x)+1$, which is positive so the denominator cannot vanish. Note what was given up: $\exp(q\cdot k)$ is *not* a finite-dimensional dot product of features (its feature map is infinite-dimensional), so this is a different attention, not an approximation of the same one.

**The causal version is an RNN with a matrix state.** For causal attention the sums stop at $j\le t$:

$$S_t=S_{t-1}+\phi(k_t)v_t^\top\ (d\times d),\qquad z_t=z_{t-1}+\phi(k_t)\ (d),\qquad o_t=\frac{\phi(q_t)^\top S_t}{\phi(q_t)\cdot z_t}.$$

That is a recurrent network whose hidden state is the $d\times d$ matrix $S_t$ (plus the vector $z_t$). Generation costs $O(d^2)$ per token with **constant** memory, instead of a KV cache that grows with $t$. Training can use the recurrence (slow: $T$ sequential steps), a cumulative sum over $t$ of the outer products (one shot, but it materialises $T$ copies of $S$: $O(Td^2)$ memory), or a **chunked** form: inside a chunk of $c$ queries use a small masked $c\times c$ product, and carry $S, z$ across chunks. All three are in the code (`linear_attention_recurrent`, `_parallel`, `_chunked`); the recurrent one defines the semantics and the other two are tested against it:

```
parallel (cumsum) vs recurrent (RNN with matrix state): max diff 0.00e+00
chunked (chunk 16) vs recurrent form at T=50: max diff 6.66e-16
```

**Scaling, measured** ($d=64$, one head, forward, ms):

```
     T  softmax (T^2)  linear non-causal  causal cumsum  causal chunked
   512           0.25              0.049           4.46            0.26
  1024           0.94              0.088           7.49            0.51
  2048           3.98              0.160          23.28            1.02
  4096          23.84              0.308          47.85            2.06
  8192          96.03              0.602            nan            4.11
fitted exponents: softmax ~ T^2.19, linear non-causal ~ T^0.91, linear causal chunked ~ T^1.00
```

(The cumsum form is skipped at $T=8192$, printed `nan`: it would store $8192\times64^2$ floats.) Linear in $T$ as promised (exponents 0.91 and 1.00 against 2.19), and at $T=8192$ the non-causal form is 160× faster than softmax. The cumsum column shows why nobody trains with it: linear in theory, but 7.5 ms at $T=1024$ against 0.51 ms chunked, because it writes $T\cdot d^2$ floats.

**Quality, measured.** The price is paid in what the kernel can express. The LM comparison in §25.10(a) shows linear attention 0.17 nats behind softmax attention on the paper text at equal depth and width, and the copying task in §25.10(b) shows the gap that matters: softmax attention copies 32 random symbols with 99.4 % accuracy, linear attention with 20.7 %. The reason is in the formula: a softmax row can put nearly all its weight on one key (the $e^{s}$ sharpening), which is what exact retrieval needs; $\phi(q)\cdot\phi(k)$ with $\phi=\mathrm{elu}+1$ cannot make one key dominate thousands of others, and the matrix state $S_t$ superimposes all past values into $d^2$ numbers.

---

## 25.7 Long context with RoPE: interpolation, NTK, YaRN

**Simple version.** A RoPE model (Chapter 12.6, 19 Step 2) scores a query at position $m$ against a key at position $n$ through rotations by $m\theta_i$ and $n\theta_i$, so the score depends on $(n-m)\theta_i$ for each frequency $\theta_i$. During training the model only ever saw offsets $|n-m|<L_\text{train}$. At larger offsets, the slow frequencies (small $\theta_i$) land on angles that never occurred in training, and the attention pattern is undefined behaviour: not random, but untrained. The fixes all rescale the angles so that offsets up to $L_\text{new}$ map back into the trained range.

**Measurement first.** Train the lab GPT at block 64 (so it never sees an offset $\ge64$), then feed it windows of 256 validation characters and average the loss by position:

```
trained at block 64: best val 2.259 (at block 64), 14s

mean loss by position, no fine-tuning (windows of 256 from the validation text):
      RoPE    0-64  64-128  128-256
      none   2.265   2.404    2.608
```

Positions 0–63 are in-distribution (2.265). Past 64 the loss climbs: 2.404, then 2.608, a 0.34-nat penalty for being in a part of the sequence the model was never trained on, even though the characters there are no harder. The degradation is gradual rather than catastrophic here because character-level text is very local (§25.5 showed 29 characters suffice), so most of each prediction comes from small offsets that remain in range.

**Position interpolation (PI).** Chen et al. (2023, "Extending Context Window of Large Language Models via Positional Interpolation"): scale every position by $L_\text{train}/L_\text{new}$, i.e. divide every frequency by $s=L_\text{new}/L_\text{train}$. Position 256 now rotates as position 64 did. Nothing is extrapolated, but everything is compressed: offsets 0–3 all map into the angle range that used to mean offset 0–1, so the model's fine positional resolution is destroyed until it is fine-tuned.

**NTK-aware scaling** (bloc97, 2023; Code Llama's larger RoPE base, $10^6$ with long-context fine-tuning, is the same base-change idea): change the base instead of the positions, $b'=b\cdot s^{d/(d-2)}$ with $d=d_\text{head}$. The highest frequency $\theta_0=b'^{\,0}=1$ is untouched, so local resolution survives; the lowest frequency $\theta_{d/2-1}=b'^{-(d-2)/d}$ is divided by exactly $s$, so the slowest rotation is interpolated like PI; frequencies in between are scaled by amounts in between. For our $d_\text{head}=32$ and $s=4$: $b'=10000\times4^{32/30}=43{,}873$, and the lowest frequency goes from $1.778\times10^{-4}$ to $4.446\times10^{-5}$, a factor of 4.000.

**YaRN** (Peng et al., 2023) makes the split explicit. For each frequency, count how many full turns it makes inside the training window: $r_i=L_\text{train}/\lambda_i$ with wavelength $\lambda_i=2\pi/\theta_i$. Frequencies with $r_i>\beta$ (default 32) have seen every angle many times and are left alone; frequencies with $r_i<\alpha$ (default 1) never completed a turn and are interpolated (divided by $s$); in between, a linear ramp blends the two. On top, the attention logits are scaled by $1/t$ with $\sqrt{1/t}=0.1\ln s+1$ (implemented by multiplying the cos/sin tables by $0.1\ln s+1$, which scales both $q$ and $k$), to counteract the flattening of attention over a longer context. The catch at our scale: with $L_\text{train}=64$ *no* frequency completes 32 turns ($r_0=64/6.28=10.2$ for the fastest one), so with the paper's $\beta=32$ every dimension is mostly interpolated and YaRN collapses into PI plus a temperature. The script therefore also runs $\beta=8$, which keeps $\theta_0$ fully and ramps the next three.

```python
def rope_cache_extended(L_new, d_head, L_train, method="none", base=10000.0,
                        yarn_alpha=1.0, yarn_beta=32.0):
    s = L_new / L_train
    i2 = torch.arange(0, d_head, 2, dtype=torch.float32)            # (d_head/2,)
    pos = torch.arange(L_new, dtype=torch.float32)                   # (L_new,)
    if method == "none":
        theta = base ** (-i2 / d_head)
        scale = 1.0
    elif method == "pi":
        theta = base ** (-i2 / d_head) / s                           # every frequency divided by s
        scale = 1.0
    elif method == "ntk":
        theta = (base * s ** (d_head / (d_head - 2))) ** (-i2 / d_head)
        scale = 1.0
    elif method == "yarn":
        theta = base ** (-i2 / d_head)
        wavelength = 2 * math.pi / theta                             # tokens per full turn, per pair
        r = L_train / wavelength                                     # how many turns fit in the training window
        ramp = ((r - yarn_alpha) / (yarn_beta - yarn_alpha)).clamp(0, 1)   # 0: few turns -> interpolate; 1: keep
        theta = theta * (ramp + (1 - ramp) / s)                      # blend 'none' (ramp=1) and 'pi' (ramp=0)
        scale = 0.1 * math.log(s) + 1.0                              # sqrt(1/t): scales q and k, scores by scale^2
    angle = pos[:, None] * theta[None, :]                            # (L_new, d_head/2)
    return angle.cos() * scale, angle.sin() * scale
```

`set_rope(model, 64, 256, method)` overwrites the lab GPT's `cos`/`sin` buffers; nothing else changes.

**Results without fine-tuning:**

```
      RoPE    0-64  64-128  128-256
      none   2.265   2.404    2.608
        pi   3.269   3.429    3.430
       ntk   2.293   2.351    2.522
 yarn b=32   3.130   3.252    3.262
  yarn b=8   2.476   2.572    2.628
```

NTK is the only variant that helps zero-shot: 2.522 instead of 2.608 at positions 128–256, at a cost of 0.028 in the first 64. PI without fine-tuning is a disaster everywhere (3.27 even at positions 0–64, because the compressed positions wreck the local resolution the model relies on), and YaRN with $\beta=32$ inherits that; $\beta=8$ recovers most of it but is still worse than doing nothing. Only one part of this ordering (NTK > none > YaRN > PI, zero-shot) matches the published results on LLaMA-size models: the YaRN paper also reports NTK-aware scaling well ahead of PI without fine-tuning (its Appendix A.2). The rest differs: that paper reports YaRN ahead of the other methods without fine-tuning (its §3.3 and §4.2), and the PI paper reports PI without fine-tuning far ahead of plain extrapolation (perplexity below 20 against above $10^3$ when a 2,048-token LLaMA 7B is run at 8,192; its §3.2). Our $L_\text{train}=64$ is far outside the regime those methods were designed for.

**After a short fine-tune** (80 steps at block 256, batch 8, about 6 s each, from the same block-64 weights):

```
      RoPE    0-64  64-128  128-256   time
      none   2.257   2.257    2.275     6s
        pi   2.398   2.394    2.414     6s
       ntk   2.260   2.262    2.287     5s
 yarn b=32   2.292   2.268    2.296     6s
  yarn b=8   2.260   2.234    2.265     6s
```

Eighty steps of seeing long windows erase the penalty entirely (2.275 at 128–256 vs 2.608 before, for plain RoPE), and the variants finish within 0.04 nats of each other except PI, which is 0.14–0.16 behind. The honest summary: at this model size the fine-tune does the work and the scaling method is a second-order choice; the published results, where PI + fine-tune and YaRN are clearly better than plain extrapolation at 4k→32k and beyond, concern models whose long-range behaviour is far richer than a 4-layer character model's. What transfers is the mechanism: which frequencies go out of range, and what each scheme does to them.

![Loss by position before and after RoPE scaling](figures/eff_rope_extension.png)

**Two more tricks, briefly.** **ALiBi** (Press et al., 2021) uses no rotation at all: it adds $-m\cdot(i-j)$ to the score with a per-head slope $m$, a linear penalty on distance that extrapolates by construction (all offsets are treated the same way, just more penalised). **StreamingLLM / attention sinks** (Xiao et al., 2023): models trained with full attention dump their "no-op" attention mass on the first few tokens (the sink heads of Chapter 20.4); a sliding window that evicts those tokens collapses, while a window that always keeps the first 4 tokens plus the last $w$ streams for millions of tokens with stable perplexity. It does not extend what the model can *use*, only what it can *survive*.

---

## 25.8 State-space models I: from a differential equation to a convolution

**Simple version.** A different idea for a sequence layer: a small physical system (think of a set of springs, or a bank of leaky integrators) is driven by the input signal, and the output is read off its internal state. Such a system is a recurrence (step it forward one tick at a time, constant memory) *and* a convolution (its response to any input is the input convolved with its impulse response, parallel across time). S4 (Gu et al., 2021, "Efficiently Modeling Long Sequences with Structured State Spaces") trains in the convolution form and generates in the recurrent form.

**Formal version: the continuous system.** State $x(t)\in\mathbb R^N$, scalar input $u(t)$, scalar output $y(t)$:

$$x'(t)=Ax(t)+Bu(t),\qquad y(t)=Cx(t).$$

With $A$ diagonal (S4D, and Mamba), each of the $N$ state coordinates is an independent leaky integrator $x_n'=a_nx_n+b_nu$ with $a_n<0$: it forgets at rate $|a_n|$ and is fed by the input. $y$ is a weighted read-out of the $N$ memories. One such system per channel of the residual stream, so the parameters are $A,B,C\in\mathbb R^{D\times N}$.

**Discretisation by zero-order hold.** Tokens arrive at discrete times; hold the input constant ($u(t)=u_k$) over each interval of length $\Delta$. Solve the linear ODE exactly over one interval: $x(t_0+\Delta)=e^{\Delta A}x(t_0)+\int_0^\Delta e^{(\Delta-\tau)A}B\,d\tau\;u_k$. The integral of a matrix exponential is $A^{-1}(e^{\Delta A}-I)B$, giving

$$\bar A=e^{\Delta A},\qquad \bar B=(\Delta A)^{-1}\big(e^{\Delta A}-I\big)\Delta B,\qquad x_k=\bar Ax_{k-1}+\bar Bu_k,\qquad y_k=Cx_k .$$

For diagonal $A$ every operation is elementwise. **First-order (Euler) approximation:** $e^{\Delta A}\approx I+\Delta A$ gives $\bar A\approx1+\Delta A$, $\bar B\approx\Delta B$; Mamba uses the exact $\bar A$ and this simplified $\bar B$. **Worked example** ($a=-1$, $\Delta=0.05$): $\bar a=e^{-0.05}=0.951229$ against Euler's $0.95$; $\bar b/b=(1-e^{-0.05})/1=0.048771$ against Euler's $0.05$. Over the eight states $a=-1,\dots,-8$ at the same $\Delta$, the script finds the ZOH and Euler $\bar A$ differ by up to $7.03\times10^{-2}$ (the $a=-8$ state: $e^{-0.4}=0.670$ vs $0.6$), which is why the exact form matters for the fast-forgetting states.

```python
def zoh_discretize(A, B, delta):
    dA = delta.reshape(-1, 1) * A                                    # (D, N)
    Abar = torch.exp(dA)
    Bbar = (Abar - 1.0) / A * B                                      # (dA)^-1 (e^dA - 1) delta B, simplified
    return Abar, Bbar
```

**Unrolling the recurrence gives a convolution.** With $x_{-1}=0$:

$$y_k=C\sum_{j=0}^{k}\bar A^{\,k-j}\bar Bu_j=\sum_{j=0}^{k}K_{k-j}u_j,\qquad K_m=C\bar A^{\,m}\bar B=\sum_n c_n\bar a_n^{\,m}\bar b_n .$$

The output is the causal convolution of the input with the kernel $K\in\mathbb R^{T}$ (one per channel), and a convolution of length $T$ costs $O(T\log T)$ by FFT. That is S4's trick: **train as a convolution (parallel over $T$), run as a recurrence (constant memory per step)**. For diagonal $A$ the kernel is a sum of $N$ decaying geometric sequences; S4's original $A$ was a dense "HiPPO" matrix that approximates the input's history by Legendre polynomials, and much of the S4 paper is about computing $K$ cheaply for that structure. With diagonal $A$ (S4D), the code is three lines:

```python
def ssm_kernel(Abar, Bbar, C, T):
    k = torch.arange(T, dtype=Abar.dtype, device=Abar.device)       # (T,)
    powers = Abar[:, :, None] ** k                                   # (D, N, T)
    return torch.einsum("dn,dn,dnt->dt", C, Bbar, powers)            # (D, T)

def ssm_conv(u, K):
    T = u.shape[0]
    Uf = torch.fft.rfft(u.T, n=2 * T)                                # (D, T+1) zero-padded
    Kf = torch.fft.rfft(K, n=2 * T)                                  # (D, T+1)
    return torch.fft.irfft(Uf * Kf, n=2 * T)[:, :T].T                # (T, D): first T outputs
```

```
recurrence vs FFT convolution (T=64, D=4, N=8): max diff 2.22e-16
```

Note what a *linear time-invariant* (LTI) system cannot do: $\bar A, \bar B, C$ are the same at every step, so the system cannot decide to forget faster when it sees a `[SEP]`, or to store this token and ignore the next. The kernel is fixed before the input arrives. That is the limitation Mamba removes.

---

## 25.9 State-space models II: selection (Mamba) and the parallel scan

**Simple version.** Let the step size $\Delta$, the input matrix $B$ and the read-out $C$ depend on the current token. A large $\Delta_t$ makes $\bar A_t=e^{\Delta_tA}$ small, i.e. the state forgets its past and is overwritten by the input; a tiny $\Delta_t$ makes $\bar A_t\approx1$ and $\bar B_t\approx0$: the token is ignored and the state is preserved. The network chooses, per token and per channel, between "remember" and "reset". Gu & Dao (2023) call this **selection**; it is the SSM analogue of an LSTM's gates, with the difference that the state update stays linear in $x$, which is what keeps the parallel algorithm below available.

[Chapter 57 §57.3](57_nemotron.md#573-formats-and-execution-on-gb10) computes a real hybrid's Mamba state (48,234,496 bytes) against its KV cache (3072 bytes per token).

**Formal version.** With $u_t\in\mathbb R^{D}$ the input to the layer,

$$\Delta_t=\mathrm{softplus}(W_\Delta u_t+b_\Delta)\in\mathbb R^{D},\quad B_t=W_Bu_t\in\mathbb R^{N},\quad C_t=W_Cu_t\in\mathbb R^{N},$$
$$\bar A_t=e^{\Delta_tA}\ (D\times N),\quad \bar B_t=\Delta_tB_t^\top\ (D\times N),\quad h_t=\bar A_t\odot h_{t-1}+\bar B_t\,u_t,\quad y_t=h_tC_t+D\odot u_t .$$

$A\in\mathbb R^{D\times N}$ stays a learned constant, negative (parameterised as $-e^{A_{\log}}$) so every state decays; $D$ is a skip connection. Because $\bar A_t$ changes with $t$, there is no fixed kernel $K$ and **the convolution form is gone**. What remains is the recurrence, and the recurrence is a *linear* first-order one, $h_t=a_th_{t-1}+b_t$, which can be evaluated in parallel.

**The parallel (associative) scan.** Two consecutive steps compose into one step of the same form:

$$h_t=a_t(a_{t-1}h_{t-2}+b_{t-1})+b_t=(a_ta_{t-1})h_{t-2}+(a_tb_{t-1}+b_t),$$

so the pair $(a,b)$ composes as $(a_2,b_2)\circ(a_1,b_1)=(a_2a_1,\ a_2b_1+b_2)$, and this composition is associative. Any associative operator can be scanned in $\lceil\log_2T\rceil$ rounds of full-width vector work ([Blelloch, 1990](https://www.cs.cmu.edu/~guyb/papers/Ble93.pdf)). **Worked example:** $a=(0.5,0.5)$, $b=(1,1)$. Sequentially: $h_1=1$, $h_2=0.5\cdot1+1=1.5$. Composed: $(0.5,1)\circ(0.5,1)=(0.25,\ 0.5\cdot1+1)=(0.25,1.5)$, whose second entry is $h_2$ (and whose first is the total decay $a_2a_1$ applied to $h_0=0$). The Hillis–Steele form of the scan is five lines:

```python
def scan_parallel(a, b):
    """(a2, b2) o (a1, b1) = (a2 * a1, a2 * b1 + b2); log2(T) rounds. a, b: (B, T, D, N)."""
    a, b = a.clone(), b.clone()
    T = b.shape[1]
    offset = 1
    while offset < T:
        a_prev, b_prev = a[:, :-offset], b[:, :-offset]              # the element `offset` steps back
        b = torch.cat([b[:, :offset], a[:, offset:] * b_prev + b[:, offset:]], dim=1)
        a = torch.cat([a[:, :offset], a[:, offset:] * a_prev], dim=1)
        offset *= 2
    return b
```

```
parallel scan vs sequential scan (T=37): max diff 8.88e-16
Mamba block, parallel vs sequential scan: max diff 6.94e-18
```

Mamba's real kernel fuses the discretisation, the scan and the read-out so that the $(B,T,D,N)$ tensors $\bar A_t,\bar B_tu_t$ never reach GPU memory, and it recomputes them in backward: exactly the FlashAttention strategy of §25.3 applied to a recurrence. In plain PyTorch on a CPU we have no fused kernel, and the honest measurement is that $T$ small sequential steps (each one elementwise multiply-add on a $(B,D,N)$ slab, with autograd bookkeeping kept cheap by `unbind`/`stack`) train faster than the $\log_2T$ rounds of full-size tensor allocation above, so `MambaBlock` defaults to `parallel=False` and both paths are tested equal.

**The block.** Simplified from Gu & Dao's Figure 3: an input projection to $2\times$ width, split into a signal branch and a gate branch; the signal passes a causal depthwise `Conv1d` (kernel 4) and SiLU, then the selective SSM; the result is multiplied by SiLU(gate) and projected back. `MambaBlock(d_model, d_state=8)` has the same `forward(x, cos, sin, cache)` signature as the lab's attention and ignores `cos`/`sin`: it needs no position encoding, because a recurrence knows the order of its inputs.

```python
    def forward(self, x, cos=None, sin=None, cache=None):
        B, T, _ = x.shape
        xz = self.in_proj(x)                                         # (B, T, 2 Din)
        u, z = xz.chunk(2, dim=-1)                                   # (B, T, Din) each
        u = self.conv(u.transpose(1, 2))[:, :, :T].transpose(1, 2)   # causal depthwise conv, (B, T, Din)
        u = F.silu(u)
        dbc = self.x_proj(u)                                         # (B, T, dt_rank + 2N)
        dt, Bm, Cm = torch.split(dbc, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        delta = F.softplus(self.dt_proj(dt))                         # (B, T, Din) > 0, input-dependent step
        ...
        y = selective_scan(u, delta, A, Bm, Cm, self.D, parallel=self.parallel)   # (B, T, Din)
        y = y.type_as(x) * F.silu(z)                                 # gate
        return self.out_proj(y)                                      # (B, T, d_model)
```

---

## 25.10 Attention vs selective SSM vs linear attention, measured

Three sequence mixers, one skeleton: the lab GPT's `Block` (RMSNorm, residuals, SwiGLU) with `block.attn` swapped for `CausalSelfAttention`, `LinearAttention` or `MambaBlock` by `build_model(mixer=...)`. The SSM has more parameters at equal $d$ (its inner width is $2d$); we report counts rather than equalise them.

**(a) Language modelling** on the paper text, $d=64$, 2 layers, block 128, batch 16, 300 steps:

```
     mixer    params  best val  last val   time
      attn   105,280     2.706     2.706     8s
    linear   113,472     2.876     2.902     9s
       ssm   139,840     2.491     2.491    14s
```

The selective SSM wins by 0.22 nats here, with 33 % more parameters and about twice the wall time (4× in an earlier run on the same shared machine; no fused kernel); linear attention is 0.17 behind softmax attention. One seed, 300 steps: take the ordering, not the decimals. It agrees with the Mamba paper's claim that at small scale selective SSMs match or beat Transformers in perplexity. Put in research terms, the 0.22-nat gap is a *hypothesis* about mixers, not yet a result. The mixers also differ in parameter count, so even a seed-robust gap would not isolate the mixing mechanism. A paired-seed design like the 🔬 Do block's, with parameter counts matched, is what would turn it into evidence.

**(b) Exact copying**, the task of Chapter 20.8 turned into training data: `[BOS] s_1..s_n [SEP] s_1..s_n` with $n$ drawn from 1–32 and 128 symbols, loss only on the second copy; evaluation is token accuracy on the second copy at fixed $n$, including $n$ beyond anything seen in training. Each mixer uses the better of two learning rates ($3\times10^{-3}$ for attention and linear attention, $10^{-2}$ for the SSM; at $3\times10^{-3}$ the SSM reached only 33 % at $n=8$ in a development run that the script does not repeat).

```
     mixer   params     lr     n=8    n=16    n=32    n=48    n=64   n=128   time
      attn  106,944  3e-03  100.0%   99.9%   99.4%   23.8%    6.0%    1.2%     7s
    linear  115,136  3e-03   60.5%   35.4%   20.7%    0.8%    0.4%    0.2%     8s
       ssm  141,504  1e-02   94.3%   59.0%   22.0%    9.7%    5.1%    1.0%    20s
```

![Copying accuracy vs length](figures/eff_copying.png)

Three findings:

- **Attention solves the task within the training lengths** (99.4 % at $n=32$) and fails beyond them (23.8 % at $n=48$, chance is 0.8 %). The in-distribution success is the induction circuit of Chapter 20.8, learned from scratch in 1,200 steps. The failure past $n=32$ is the RoPE extrapolation problem of §25.7 in its sharpest form: the copy needs attention at offset $n+1$, an offset the model never saw. (With 16 symbols instead of 128 the same model reached only 46 % at $n=32$ after 1,200 steps in a development run that the script does not repeat: a one-token match is ambiguous when symbols repeat, which is why Chapter 20.8's test used GPT-2's 50 K vocabulary.)
- **Linear attention is much worse at exact copying** (60.5 % at $n=8$, 20.7 % at $n=32$), as the formula in §25.6 predicts: it cannot attend sharply to one position, and the $d\times d$ state superimposes all values.
- **The selective SSM learns to copy short sequences** (94.3 % at $n=8$) but degrades quickly with length (22.0 % at $n=32$), and it needed the higher learning rate and about three times the wall time. The Mamba paper shows selective SSMs solving its "selective copying" benchmark; Jelassi et al. (2024, "Repeat After Me: Transformers are Better than State Space Models at Copying") show that with a fixed-size state, copying accuracy must fall with length (the state has $D\times N=1024$ numbers per layer here, the sequence to copy has $32\times\log_2128=224$ bits, so capacity alone does not explain it: the issue is *learning* to pack and unpack it), and that Transformers learn copying far faster. Our 1,200-step budget shows exactly that.

**The known picture.** Per token generated: attention costs $O(t)$ time and keeps a KV cache of $O(t)$; a selective SSM costs $O(1)$ with a constant-size state ($D\times N$ per layer); linear attention likewise. For long prompts and long outputs the SSM wins on cost by a growing factor. For *precise retrieval* from the context (copying, lookups, in-context examples, which Chapter 20.8 showed are an attention head's native operation) attention is stronger. Hybrids such as Jamba (2024) interleave Mamba layers with occasional attention layers (1 in 8) so that the model has both a cheap long-range memory and a few exact-retrieval layers; most "SSM" models in production are such hybrids.

---

## 25.11 Speculative decoding

**Simple version.** Generation is one target forward pass per token (Chapter 10.8), and a large model's forward pass is memory-bound: loading the weights dominates, so verifying 5 tokens costs about the same as generating 1. Let a small *draft* model guess $k$ tokens, then run the target *once* on the whole guess to get its probabilities at all $k$ positions at once, and keep the longest prefix the target "agrees" with. If the draft is right often, you get several tokens per target pass; if it is wrong, you lose nothing but the draft's time.

[Chapter 57 §57.5](57_nemotron.md#575-run-it-a-bounded-experiment-with-preserved-evidence) measures speculative decoding on a real model: 45.06% draft acceptance, 2.35 tokens per round, and a 1.226× delivered speedup.

**The exact acceptance rule** (Leviathan et al., 2023; Chen et al., 2023). Let $q$ be the draft's distribution at a position and $p$ the target's. A drafted token $x\sim q$ is accepted with probability $\min(1,\ p(x)/q(x))$. If rejected, a replacement is drawn from the **residual** $r(y)\propto\max(0,\ p(y)-q(y))$, and the remaining drafted tokens are discarded. If all $k$ are accepted, one extra token is sampled from the target's $(k+1)$-th distribution for free.

**Proof that the output has distribution $p$.** The probability of ending with token $y$ is "proposed $y$ and accepted" plus "rejected something and resampled $y$":

$$P(y)=q(y)\min\!\Big(1,\frac{p(y)}{q(y)}\Big)+\Big(1-\sum_x\min(q(x),p(x))\Big)\frac{\max(0,p(y)-q(y))}{\sum_z\max(0,p(z)-q(z))}.$$

The first term is $\min(q(y),p(y))$. For the second, note $\sum_z\max(0,p(z)-q(z))=\sum_z(p(z)-\min(p(z),q(z)))=1-\sum_z\min(p(z),q(z))$: the residual's normaliser equals the rejection probability, so they cancel, leaving $P(y)=\min(q(y),p(y))+\max(0,p(y)-q(y))=p(y)$. The acceptance rate is $\alpha=\sum_x\min(p(x),q(x))=1-\tfrac12\|p-q\|_1$. For greedy decoding both distributions are point masses, the rule reduces to "accept iff the draft's token equals the target's argmax, else take the argmax", and the output is *identical* to the target's greedy output.

**Worked example** (the script's tiny vocabulary of 5): $q=(0.262,0.191,0.124,0.249,0.174)$, $p=(0.361,0.082,0.160,0.265,0.132)$. Acceptance probabilities $\min(1,p/q)=(1,\ 0.429,\ 1,\ 1,\ 0.759)$; $\alpha=\sum\min(p,q)=0.849$ (0.848 from the unrounded vectors, as printed below); residual $\max(0,p-q)=(0.099,0,0.036,0.016,0)$, which sums to $0.151=1-\alpha$. The code evaluates the formula and samples the procedure:

```
  exact output law of accept/resample: [0.361 0.082 0.16  0.265 0.132]; max |law - target| = 1.1e-16
  20000 samples: empirical [0.361 0.083 0.16  0.267 0.129], max |emp - target| = 0.002; acceptance rate 0.847 (theory sum min(p,q) = 0.848)
```

```python
def speculative_step(p_draft, p_target, x, generator=None):
    """x was sampled from p_draft. Returns (token, accepted)."""
    r = torch.rand((), generator=generator)
    if p_draft[x] > 0 and r < torch.clamp(p_target[x] / p_draft[x], max=1.0):
        return int(x), True
    residual = torch.clamp(p_target - p_draft, min=0.0)
    if residual.sum() <= 0:                                          # only when p_t == p_d exactly
        residual = p_target
    return int(torch.multinomial(residual / residual.sum(), 1, generator=generator)), False
```

**On the lab GPT.** Target: the full-attention model of §25.5 (751,744 parameters, val loss 2.458). Draft: a 1-layer, $d=64$ model (56,000 parameters, val loss 2.678) trained for a few seconds. `speculative_generate` drafts $k$ tokens one at a time, calls the target once on the extended sequence, reads the $k+1$ distributions at the last $k+1$ positions, and applies the rule left to right. We count target forward passes rather than seconds, because on CPU with a 750 K-parameter target the passes are not memory-bound and the draft is not free; the pass count is what transfers to a 70 B-parameter target where it is.

```
greedy: speculative output == target greedy output: True
  target forward passes: plain 100, speculative 52 -> 1.92x fewer; draft acceptance 49/93 = 0.53
sampling, temperature 1.0, k=2: target passes 52 (1.92x fewer), acceptance 0.59
sampling, temperature 1.0, k=4: target passes 55 (1.82x fewer), acceptance 0.48
sampling, temperature 1.0, k=8: target passes 48 (2.08x fewer), acceptance 0.54
```

The 100 greedy tokens are character-for-character the target's own (`test_speculative_greedy_equals_target_greedy` checks this for $k=1,3,5$), and they cost 52 target passes instead of 100. The acceptance rate of 0.48–0.59 is low because a 1-layer character model is a poor imitation of a 4-layer one on this text; the original papers report acceptance rates of roughly 0.5–0.9 with drafts a few percent of the target's size, giving 2–3× wall-clock speedups. Going from $k=4$ to $k=8$ helped little (55 to 48 passes, one sampled run each): with acceptance $\alpha$ the expected number of tokens per pass is $(1-\alpha^{k+1})/(1-\alpha)$, which saturates at $1/(1-\alpha)\approx2.2$ for $\alpha=0.54$, and the draft's own cost grows with $k$.

TensorRT-LLM and vLLM ship these kernels and speculative decoding (Chapter 33.4).


---

## 25.12 The map

| method | cost per layer (train) | memory per layer (train) | generation state | exact? | weak spot |
|---|---|---|---|---|---|
| standard attention | $O(T^2d)$ | $O(T^2)$ | KV cache $O(T)$ | yes | memory, long $T$ |
| FlashAttention | $O(T^2d)$ | $O(T)$ | KV cache $O(T)$ | **yes** (same math) | still $O(T^2)$ time |
| sliding window $w$ | $O(Twd)$ | $O(Tw)$ | rolling cache $O(w)$ | no (restricted) | path length $O(T/w)$ |
| linear attention | $O(Td^2)$ | $O(Td)$ | $d\times d$ state | no (other kernel) | exact retrieval |
| selective SSM | $O(TDN)$ | $O(TDN)$ (fused: less) | $D\times N$ state | different model | exact retrieval, length |
| speculative decoding | — | — | target + draft | yes (same distribution) | needs a good draft |

The sliding-window complexity above assumes a sparse/local kernel; this chapter’s dense masked implementation still computes and stores quadratic score matrices.

What you can now do: compute saved bytes of any module with `saved_tensors_hooks`; write a tiled attention forward and backward and prove it against autograd; mask a window and compute its receptive field; swap a sequence mixer inside the lab GPT; extend a RoPE model's context and measure the penalty; implement an SSM in both of its forms and a selective scan in both of its forms; and make a target model's output distribution come out of a cheaper loop, exactly.

```bash
OMP_NUM_THREADS=4 python -m pytest code/test_efficient_attention.py -q
```

How to run the tests, on a laptop or on the Spark under the GPU lock: [`code/README.md`](../code/README.md).

```
18 passed in 1.50s
```

---

### 🔬 Do: an experiment, end to end

**Research move: a paired-seed replication of a single-seed result, with an initialization control.** §25.5's window comparison was one run per arm. Here each seed builds one model, copies it, and gives both arms identical attention weights and identical batch streams, so the only difference within a pair is the mask. Three pairs then show whether the sign of the effect is stable.

**Hypothesis:** a narrow window consistently harms fixed-budget language modelling. **Prediction:** the sign you wrote in 🧠 for the mean paired difference (window 8 minus window 64), plus a second call made before running: will all three seeds agree on that sign? Write both in `work/chapters/ch25/log.md`.

**Design.** Reuse `WindowedAttention` and `train_lm` from `17_efficient_attention.py`. Start each arm from a deep copy of the same lab GPT, then load identical attention weights into the windowed module: constructing different mixers independently can consume random draws differently. Use width 64, two layers, FFN 176, four query/two KV heads, context 64, batch 8, 150 fp32 updates, peak rate 0.003, warmup ten, seeds 0–2. Compare windows 64 (full causal attention at this context) and 8 with identical batch RNG streams and four fixed validation batches. Both arms use the same best-checkpoint selection schedule. Both still construct dense score matrices, so this is a quality experiment, not a speed experiment.

**Metrics:** best and last validation loss (nats per character), and the paired difference window 8 minus window 64 per seed. **Error bar and variance source:** three paired seeds (each changes initialization and batch order for both arms together). Report the three paired differences, their mean, their sample SD and the number of seeds per sign (second command). With three pairs, that SD describes the spread you saw; it is not a confidence interval.

**[run here]** on your CPU (about 5 s; no downloads; a GPU would add speed, not evidence, at this size). Author evidence lives in `runs/research/reference/ch25/reference/`; your run goes to `my_run/`:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch25_window_sweep.py --out work/chapters/ch25/my_run
.venv/bin/python -c "import json,statistics as s;r=json.load(open('work/chapters/ch25/my_run/results.json'));v={(x['seed'],x['window']):x['best_nats'] for x in r};d=[round(v[k,8]-v[k,64],6) for k in (0,1,2)];print('paired window8-window64:',d,'mean',round(s.mean(d),6),'sd',round(s.stdev(d),6),'negative',sum(x<0 for x in d),'of 3')" | tee work/chapters/ch25/my_run/paired.txt
```

Reference output **[run here]**: x86 CPU, four threads; complete rows, not a selected best seed (`runs/research/reference/ch25/reference/raw.txt`):

```text
seed | window | params | best_nats | last_nats
0 | 64 | 99136 | 3.158227 | 3.158227
0 | 8 | 99136 | 3.1008 | 3.1008
1 | 64 | 99136 | 3.138729 | 3.138729
1 | 8 | 99136 | 2.982237 | 2.982237
2 | 64 | 99136 | 3.177594 | 3.177594
2 | 8 | 99136 | 3.218418 | 3.218418
```

Use this results-table template: `arm/seed | prediction | measured value (units) | baseline difference | interpretation`. Keep the driver's full table and manifest beside your filled table; `--smoke` is a code check, not reference evidence. Does the sign survive replication, and how large is the seed spread relative to the mean? Windowing changes computation even with matched weights, so attribute any effect to the mask intervention, not solely to information availability.

**What would change your mind:** if the paired differences disagree in sign across seeds, the hypothesis "a narrow window *consistently* harms" is refuted at this budget, and so is any seed-independent ranking. Only if all three pairs shared a sign, with a mean larger than their SD, would a ranking at this budget be supported. A next test should change training duration while keeping paired initialization. **What this does not show:** speed (both arms build dense matrices), behaviour on text that needs distant context (two layers with window 8 see only $1+2\times7=15$ tokens; §25.5 suggests this model barely uses more), or anything at Mistral's scale.

### 🛠 Build: the artefact

Keep a paired window-ablation table in `work/chapters/ch25/my_run/`: the driver's `raw.txt`, `results.json` and `manifest.json`, your `paired.txt`, plus `results.md` (both windows per seed with best and last loss, the paired differences with their **sign** count, the initialization control explained in one sentence, and a scope statement) and `abstract.md`. Link the driver rather than copying code; compare with `runs/research/reference/ch25/reference/`, which is author evidence, not your completed portfolio. Your log stays at `work/chapters/ch25/log.md`.

**Done when** this prints `ok` (it fails on a fresh clone, and passes only after your own run, write-up and scored log):

```bash
d=work/chapters/ch25; test -f $d/my_run/results.json && grep -q '"smoke": false' $d/my_run/manifest.json \
  && .venv/bin/python -c "
import json
r = json.load(open('$d/my_run/results.json')); assert len(r) == 6
for s in (0, 1, 2):
    a = {x['window']: x for x in r if x['seed'] == s}
    assert set(a) == {8, 64} and a[8]['params'] == a[64]['params']" \
  && grep -q 'paired' $d/my_run/paired.txt && grep -qi 'sign' $d/my_run/results.md \
  && test "$(wc -w < $d/my_run/abstract.md)" -ge 120 \
  && grep -Eqi '^Prediction score[^:]*: *(hit|near|miss)' $d/log.md && echo ok
```

### 🗣 Speak: explain it out loud

Record a two-minute explanation of **your** replication, filling this skeleton: **claim**: "with matched initial weights, window 8 minus full attention gave a mean paired difference of ___ nats over three seeds, with ___ of 3 seeds negative." **Why**: matching weights and batches removes the avoidable differences, so what remains is the mask plus training noise. **Evidence**: your three paired differences, their SD, and the sign count. **Caveat**: 150 updates, one small model, one document; a sign disagreement means no robust ranking.

**Whiteboard, from memory:** draw two stacked local-attention layers and highlight a path by which information crosses one layer's window boundary. Redraw it tomorrow and a week later; keep a prompt/answer card for the spaced-practice deck.

**Write your own 150-word abstract** (130–170 words) in `work/chapters/ch25/my_run/abstract.md` from your rows and `paired.txt`. The author's paper-voice abstract below shows the structure; use it for structure, not text:

We repeated a local-attention comparison using matched initial parameters and training windows in a small lab GPT. Both models had 99,136 parameters and trained for 150 updates on the chapter’s character corpus. Window eight improved validation loss relative to window 64 for seeds zero and one, but worsened it for seed two. The respective best losses were 3.100800 versus 3.158227, 2.982237 versus 3.138729, and 3.218418 versus 3.177594 nats per character. This sign disagreement prevents a seed-independent quality ranking at the tested budget. Matching initialization removes an avoidable confound but cannot separate restricted information access from changed optimization dynamics. Both arms use dense masked attention, so the experiment provides no speed evidence. Longer paired runs and evaluation on text requiring distant dependencies would help determine whether the narrow window’s apparent benefit persists beyond short-budget character modelling. Reporting every seed is essential because averaging alone conceals the reversal that limits the conclusion.

- “Why copy weights after constructing the replacement module?” *Otherwise module construction consumes random numbers and can change the supposedly matched initial parameters.*
- “Would a lower loss here imply a faster attention implementation?” *No. Both arms compute dense scores; sparse kernels and measured runtime are separate requirements.*

**The senior-researcher follow-up question:** “Two of three seeds favour window 8. How many seeds would you need before you would report a direction, and how would you decide that number?” *A good answer refuses to pick the number after seeing the data. It uses the spread measured here as a pilot: the number of pairs needed grows with (SD / effect you care about)², so it chooses the smallest effect that would matter, writes the seed count and the decision rule in the log before running, and stops there, rather than adding seeds until the result looks clean (Chapter 64's paired-seed protocol does exactly this).*

### 📓 Act: the researcher's log

Use [the research-log template](../code/research/research_log_template.md) in `work/chapters/ch25/log.md`: date/timezone; question above; prediction (mean sign and the all-seeds-agree call) recorded before execution; setup (command, hashes, seeds, initialization control); result linked to raw rows; surprise; prediction score; decision; next test, cost ceiling and stopping rule. Separate your observation from its explanation.

**Score the prediction** you wrote in 🧠 against `paired.txt`. Keep the template's `Prediction score` line and start the answer with one word: **hit** if you got the sign of the mean *and* correctly called whether all three seeds would agree; **near** if the mean's sign was right but you expected the seeds to agree when they did not (or the reverse); **miss** if the mean's sign was wrong. Add one sentence on why; most readers expect a narrower window to hurt, which is itself worth recording.

Open questions (real ones; the chapter does not settle them):

- [Does exact retrieval reveal a larger window cost?](../paper/explainers/gu_dao_mamba_2312.00752.md)
- [How would a sparse kernel alter the systems comparison?](32_profiling_and_optimization.md)
- [Does the sign disagreement persist at a longer budget, or is it early-training noise?](64_ai_research_as_science.md)

**Submit for critique:** render the fixed prompt with your files, then paste it into Claude or Codex with [the rubric](../code/research/rubric.md):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md LOG_ENTRY=work/chapters/ch25/log.md ABSTRACT=work/chapters/ch25/my_run/abstract.md RESULTS=work/chapters/ch25/my_run/results.md RAW=work/chapters/ch25/my_run/raw.txt > work/chapters/ch25/critique_prompt.txt
```

Ask for evidence-based scores, not praise ([critique_prompt.md](../code/research/critique_prompt.md) explains the protocol); keep the critique and a three-line response (agree / disagree with evidence / next step) in `work/chapters/ch25/log.md`, following [MENTOR.md](../MENTOR.md). At the weekly review, put this artefact in the portfolio index; at the monthly review, use it as evidence for your skills self-score.

## ✅ Check yourself

1. At $T=1024$, $d=64$, float32, standard causal attention saved 6,029,312 bytes for backward. Account for every byte. *(Softmax output $A$: $1024^2\times4=4{,}194{,}304$; the boolean mask: $1{,}048{,}576$; $Q,K,V$: $3\times1024\times64\times4=786{,}432$. FlashAttention saves $Q,K,V,O$ (1,048,576) plus $L$ (4,096): 1,052,672, hence 5.7×.)*
2. The online softmax has processed scores $[1,3]$ and holds $m=3$, $\ell=1.1353$. A new tile brings the score $5$. What are $m$, $\ell$ and the rescale factor? *($m=5$; rescale $\alpha=e^{3-5}=0.1353$; $\ell=0.1353\times1.1353+e^{0}=1.1536$. Check: $e^{-5}(e^1+e^3+e^5)=1.1536$.)*
3. Why can FlashAttention's backward avoid storing $A$, and what single extra number per row does it need? *(Every tile of $A$ is $\exp(S_{ij}-L_i)$ with $S_{ij}=Q_iK_j^\top/\sqrt d$ recomputable from the saved $Q,K$; the per-row log-sum-exp $L_i=m_i+\log\ell_i$ is the extra number. The softmax VJP's row term $\mathrm{rowsum}(dA\odot A)$ equals $dO_i\cdot O_i$, so it needs only the saved $O$.)*
4. A 32-layer model uses a sliding window of 4,096 tokens. How far back can a token's output depend on the input, and how big is the KV cache per layer? *(On $1+32\times4095=131{,}041$ tokens; the cache holds at most 4,096 keys and values per layer, whatever the sequence length.)*
5. Write causal linear attention as a recurrence. What is the state, and why does this make generation $O(1)$ per token? *($S_t=S_{t-1}+\phi(k_t)v_t^\top$, $z_t=z_{t-1}+\phi(k_t)$, $o_t=\phi(q_t)^\top S_t/(\phi(q_t)\cdot z_t)$; the state is a fixed $d\times d$ matrix plus a $d$-vector, so each new token costs $O(d^2)$ regardless of $t$.)*
6. A RoPE model with $d_\text{head}=32$, base 10,000, trained at 64 positions, is to run at 256. Give the new base for NTK-aware scaling and say which frequency is unchanged and which is divided by 4. *($b'=10000\times4^{32/30}=43{,}873$; $\theta_0=1$ is unchanged; the lowest frequency $\theta_{15}=b'^{-30/32}$ goes from $1.78\times10^{-4}$ to $4.45\times10^{-5}$, i.e. ÷4.)*
7. Discretise $x'=-2x+u$ with $\Delta=0.1$ by zero-order hold and by Euler. *(ZOH: $\bar a=e^{-0.2}=0.8187$, $\bar b=(1-e^{-0.2})/2=0.0906$. Euler: $\bar a=0.8$, $\bar b=0.1$.)* Why does Mamba's selection destroy the convolution form but not the parallel scan? *(The kernel $K_m=C\bar A^m\bar B$ assumes the same $\bar A,\bar B$ at every step; with input-dependent $\Delta_t,B_t,C_t$ there is no single kernel. The recurrence $h_t=a_th_{t-1}+b_t$ is still linear in $h$, and $(a_2,b_2)\circ(a_1,b_1)=(a_2a_1,a_2b_1+b_2)$ is associative, so a $\log_2T$-round scan still works.)*
8. In speculative decoding, the draft proposes $x$ with $q(x)=0.5$ and the target has $p(x)=0.2$. With what probability is $x$ accepted, and from which distribution is the replacement drawn if it is rejected? *(Accepted with probability $\min(1,0.2/0.5)=0.4$; the replacement is drawn from $\max(0,p-q)$ renormalised, which is zero at $x$ (so $x$ is never resampled) and concentrates on tokens the draft under-proposed. The overall law is exactly $p$.)*

## Sources

All URLs were opened on 2026-12-08. Each paper was read from its arXiv PDF and the quoted phrases are recorded in `runs/review_20261208/cite-e/sources_checked_25_efficient_attention.md` (local/historical artifact omitted). The chapter's own measurements (every `[run here]` block and the numbers quoted from them) were not re-checked: they are the repository's recorded results.

**Primary sources**

1. A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser and I. Polosukhin, “Attention Is All You Need”, NeurIPS 2017, <https://arxiv.org/abs/1706.03762> (the restricted-attention sentence of §4, the row “Self-Attention (restricted)” of Table 1, the future-work sentence of §7; §25.5).
2. T. Dao, D. Y. Fu, S. Ermon, A. Rudra and C. Ré, “FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness”, NeurIPS 2022, <https://arxiv.org/abs/2205.14135> (the A100 memory figures of its §2.1; Algorithm 1; Theorem 2 and Proposition 3 on HBM accesses; the backward pass of Appendix B with $D_i$ and $dP$; §25.2 to §25.4).
3. T. Dao, “FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning”, 2023, <https://arxiv.org/abs/2307.08691> (25–40% and 50–73% of the theoretical maximum FLOPs/s; the logsumexp $L$; the loop orders of Algorithms 1 and 2; the split of $Q$ across warps; the 1.7–1.8× of the causal skip; §25.3, §25.4).
4. J. Shah, G. Bikshandi, Y. Zhang, V. Thakkar, P. Ramani and T. Dao, “FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision”, 2024, <https://arxiv.org/abs/2407.08608> (Hopper GPUs, overlapping matmul and softmax, FP8 with block quantization; §25.4).
5. *PyTorch 2.15 documentation*, PyTorch Foundation, [`torch.nn.functional.scaled_dot_product_attention`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html) (the three implementations it may use; §25.4). That the CPU build saves only $Q$, $K$, $V$, the output and one log-sum-exp per row was also confirmed by running it here (evidence file).
6. I. Beltagy, M. E. Peters and A. Cohan, “Longformer: The Long-Document Transformer”, 2020, <https://arxiv.org/abs/2004.05150> (sliding and dilated windows, symmetric global attention; §25.5).
7. M. Zaheer and ten co-authors, “Big Bird: Transformers for Longer Sequences”, NeurIPS 2020, <https://arxiv.org/abs/2007.14062> (global tokens taken from existing tokens or added, window attention and random attention; §25.5).
8. A. Q. Jiang and seventeen co-authors, “Mistral 7B”, 2023, <https://arxiv.org/abs/2310.06825> (Table 1: 32 layers, window 4,096; “a theoretical attention span of approximately 131K tokens”; the rolling buffer cache; §25.5).
9. A. Katharopoulos, A. Vyas, N. Pappas and F. Fleuret, “Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention”, ICML 2020, <https://arxiv.org/abs/2006.16236> (the feature map $\mathrm{elu}(x)+1$, the reassociated product, the recurrent states $s_i$ and $z_i$, the infinite-dimensional feature map of the exponential kernel; §25.6).
10. S. Chen, S. Wong, L. Chen and Y. Tian, “Extending Context Window of Large Language Models via Positional Interpolation”, 2023, <https://arxiv.org/abs/2306.15595> (position interpolation; perplexity without fine-tuning against direct extrapolation in its §3.2; §25.7). The PDF's own title page says “Position Interpolation”.
11. B. Peng, J. Quesnelle, H. Fan and E. Shippole, “YaRN: Efficient Context Window Extension of Large Language Models”, 2023, <https://arxiv.org/abs/2309.00071> (the NTK-aware base change $b'=b\cdot s^{|D|/(|D|-2)}$ of its Appendix A.2, credited there to bloc97; $\alpha=1$, $\beta=32$ and $\sqrt{1/t}=0.1\ln(s)+1$ for the Llama family; the comparisons without fine-tuning; §25.7).
12. B. Rozière and twenty-five co-authors, “Code Llama: Open Foundation Models for Code”, 2023, <https://arxiv.org/abs/2308.12950> (the RoPE base period raised from 10,000 to 1,000,000 for long-context fine-tuning; §25.7).
13. O. Press, N. A. Smith and M. Lewis, “Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation”, ICLR 2022, <https://arxiv.org/abs/2108.12409> (ALiBi's head-specific slope $m$, fixed before training; §25.7).
14. G. Xiao, Y. Tian, B. Chen, S. Han and M. Lewis, “Efficient Streaming Language Models with Attention Sinks”, ICLR 2024, <https://arxiv.org/abs/2309.17453> (attention sinks, four initial tokens kept, up to 4 million tokens; §25.7).
15. A. Gu, K. Goel and C. Ré, “Efficiently Modeling Long Sequences with Structured State Spaces”, ICLR 2022, <https://arxiv.org/abs/2111.00396> (S4: the state-space model, the HiPPO matrix, the convolution kernel computed for FFT use; §25.8), and A. Gu, T. Dao, S. Ermon, A. Rudra and C. Ré, “HiPPO: Recurrent Memory with Optimal Polynomial Projections”, NeurIPS 2020, <https://arxiv.org/abs/2008.07669> (the Legendre polynomial basis behind that matrix; §25.8).
16. A. Gu and T. Dao, “Mamba: Linear-Time Sequence Modeling with Selective State Spaces”, 2023, <https://arxiv.org/abs/2312.00752> (selection, softplus on $\Delta$, the block of its Figure 3 with SiLU, recomputation in the fused scan, the Selective Copying task, the scaling-law comparison with Transformers; §25.9, §25.10), and the authors' code, [`mamba_simple.py`](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba_simple.py) and [`selective_scan_interface.py`](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/ops/selective_scan_interface.py) (`d_conv=4`, `expand=2`, $A=-e^{A_{\log}}$, the exact $\bar A$ with $\bar B u=\Delta B u$; §25.8, §25.9).
17. G. E. Blelloch, “Prefix Sums and Their Applications”, Carnegie Mellon University, 1990 (printed in *Synthesis of Parallel Algorithms*, 1993), <https://www.cs.cmu.edu/~guyb/papers/Ble93.pdf> (the scan for any associative operator in $O(\lg n)$ parallel steps; first-order recurrences reduced to a scan in its §1.4; §25.9).
18. S. Jelassi, D. Brandfonbrener, S. M. Kakade and E. Malach, “Repeat After Me: Transformers are Better than State Space Models at Copying”, ICML 2024, <https://arxiv.org/abs/2402.01032> (fixed-size latent state limits copying; Transformers learn it more efficiently; §25.10).
19. O. Lieber and twenty-one co-authors, “Jamba: A Hybrid Transformer-Mamba Language Model”, 2024, <https://arxiv.org/abs/2403.19887> (an attention-to-Mamba layer ratio of 1 : 7; §25.10).
20. Y. Leviathan, M. Kalman and Y. Matias, “Fast Inference from Transformers via Speculative Decoding”, ICML 2023, <https://arxiv.org/abs/2211.17192> (the accept and resample rule, $\alpha=E(\min(p,q))$, the expected-tokens formula, acceptance 0.53 to 0.82 and speedups of 1.4× to 3.4× in its Table 2; §25.11), and C. Chen, S. Borgeaud, G. Irving, J.-B. Lespiau, L. Sifre and J. Jumper, “Accelerating Large Language Model Decoding with Speculative Sampling”, 2023, <https://arxiv.org/abs/2302.01318> (a 4-billion-parameter draft for the 70-billion-parameter Chinchilla, 2–2.5×; §25.11).
21. *TensorRT-LLM documentation*, NVIDIA, [Speculative Sampling](https://nvidia.github.io/TensorRT-LLM/advanced/speculative-decoding.html), and *vLLM documentation*, vLLM project, [Speculative Decoding](https://github.com/vllm-project/vllm/blob/main/docs/features/speculative_decoding/README.md) (both ship speculative decoding; §25.11).
22. *Transformers documentation*, Hugging Face, [GPT-2](https://huggingface.co/docs/transformers/model_doc/gpt2) (`n_layer = 12`, `n_head = 12` for the small model; §25.1).

**Secondary sources to expand with**

- Y. Tay, M. Dehghani, D. Bahri and D. Metzler, “Efficient Transformers: A Survey”, 2022 edition, <https://arxiv.org/abs/2009.06732>: a taxonomy of sparse, low-rank and kernel attention that places §25.5 and §25.6 among their relatives.
- M. N. Rabe and C. Staats, “Self-attention Does Not Need $O(n^2)$ Memory”, 2021, <https://arxiv.org/abs/2112.05682>, and M. Milakov and N. Gimelshein, “Online normalizer calculation for softmax”, 2018, <https://arxiv.org/abs/1805.02867>: the two sources FlashAttention-2 cites for the online softmax of §25.2.
- S. Rush and S. Karamcheti, *The Annotated S4*, <https://srush.github.io/annotated-s4/>: S4 rebuilt line by line, including the HiPPO part that §25.8 skips.
- T. Dao, “FlashAttention-3” (author's blog post), <https://tridao.me/blog/2024/flash3/>: the Hopper techniques of §25.4 with diagrams.
- Stanford CS336, *Language Modeling from Scratch* (2025), <https://stanford-cs336.github.io/spring2025/>: a course whose second assignment has you write FlashAttention-2 in Triton.

**Unverified claims**

- NTK-aware scaling is credited to “bloc97, 2023” (§25.7): the original Reddit post was not opened. The attribution and the formula are taken from the YaRN paper (source 11), which cites it.
- The Hillis–Steele name for the scan in §25.9: W. D. Hillis and G. L. Steele, “Data Parallel Algorithms”, *Communications of the ACM* 29(12), 1986, could not be opened (the publisher page refused the request). The algorithm in the lesson is tested against the sequential scan in the lesson's own code.
- “TensorRT-LLM and vLLM ship these kernels” (§25.11): the speculative-decoding half is confirmed (source 21); which attention kernels each product ships was not checked.
- “Most "SSM" models in production are such hybrids” (§25.10): a judgment about industry practice; no source was opened for it.
- A large model's forward pass is memory-bound, “so verifying 5 tokens costs about the same as generating 1” (§25.11): the papers argue this qualitatively (Leviathan et al., §1); the factor is not a quoted number.

Next: [Chapter 26: Beyond text: Vision Transformers, audio, and multimodal models →](26_beyond_text.md)
