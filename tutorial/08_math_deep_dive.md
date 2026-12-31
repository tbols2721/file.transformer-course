# Chapter 8: The math, advanced

> **Level:** 301–401. Assumes Chapters 2, 3, 6, 7.
> **Goal:** Derive and prove the mathematical claims in the paper, and the ones people make about it: why $\sqrt{d_k}$, the gradients of attention, why positions are needed, why sinusoids encode relative position, what multi-head attention is algebraically, how to count parameters and FLOPs, and the complexity table.
> **Prerequisites / deeper math:** prereq lessons 021–030 ([linear algebra](../prereq/lessons/03_linear_algebra/021_vectors_and_shapes.md)), 045–046 ([Jacobians](../prereq/lessons/05_calculus/045_multivariable_derivatives_and_jacobians.md)) and [NN06 array adjoints](../prereq/research/neural_networks/06_array_reverse_mode.md).
> **Code:** `code/test_transformer.py` · notebook: [notebooks/nb08_math_deep_dive.ipynb](../notebooks/nb08_math_deep_dive.ipynb)

For expectation and conditional distributions, see Chapter 16 §16.2; for rank, orthogonal maps and subspaces, see Chapter 17 §§17.2–7. On a first pass, take the shape-based conclusions here and return for the proofs. **Vocabulary:** expectation is a probability-weighted average; a Jacobian is the matrix of output derivatives with respect to inputs; rank counts independent output directions; orthogonal maps preserve dot products.
> **Verification:** every formula marked ✔ is checked numerically by a test in `code/test_transformer.py`.

Each section starts with a **plain-language version** and then gives the **formal version**.


### 🧠 Think: the question behind this chapter

When someone rewrites attention to run faster, how do you check that the gradients it produces (not just its outputs) are still right? [Dao and colleagues](../paper/explainers/dao_flashattention_2205.14135.md) faced this: their FlashAttention avoids storing the $n\times n$ attention matrix, so its backward pass must be rewritten too (§8.5 says why; Chapter 25 builds it). Any such check needs a backward formula you trust. §8.5 derives one with the chain rule. We will also test the checker itself: feed it a deliberately wrong formula and see whether it notices.

§8.5's formula for $dQ$ (the gradient of the loss with respect to the queries) ends with a division by $\sqrt{d_k}$. Predict: with $d_k=8$, if that division is forgotten, by what factor does the overall size (length, Chapter 2.3) of $dQ$ change?

Prediction: ____ (write it in your log before continuing)


---

## 8.1 Notation

| Symbol | Meaning |
|---|---|
| $n$ | sequence length (we write $n$ for both $S$ and $T$ when it doesn't matter) |
| $d$ | $d_\text{model}$ |
| $h$, $d_k$, $d_v$ | heads, key/query dim, value dim ($d_k=d_v=d/h$) |
| $X\in\mathbb R^{n\times d}$ | input to a layer, one row per token |
| $x_i\in\mathbb R^{1\times d}$ | row $i$ of $X$ (row-vector convention, as in the paper) |
| $\mathbf 1$ | column vector of ones |
| $\odot$ | element-wise product |
| $\delta_{ij}$ | 1 if $i=j$ else 0 |

---

## 8.2 Why divide by $\sqrt{d_k}$? ✔

**Simple version.** A dot product of two 64-long vectors is a sum of 64 terms, so it tends to be ~8× larger (√64) than a single term. Large scores make softmax "winner-take-all," and a winner-take-all softmax has almost zero slope, so nothing learns. Dividing by √64 = 8 puts scores back at a normal scale.

**Formal version** (paper footnote 4). Assume the components $q_i, k_i$ are independent with mean 0 and variance 1.

$$\mathbb E[q\cdot k] = \sum_{i=1}^{d_k}\mathbb E[q_i]\,\mathbb E[k_i]=0$$
$$\operatorname{Var}(q\cdot k)=\sum_{i=1}^{d_k}\operatorname{Var}(q_ik_i)=\sum_{i=1}^{d_k}\Big(\mathbb E[q_i^2]\,\mathbb E[k_i^2]-\underbrace{(\mathbb E[q_i]\mathbb E[k_i])^2}_{0}\Big)=d_k$$

(Variances add because the terms are independent; $\mathbb E[q_i^2]=\operatorname{Var}(q_i)=1$.) So $\operatorname{std}(q\cdot k)=\sqrt{d_k}$, and $\operatorname{Var}\!\big(\tfrac{q\cdot k}{\sqrt{d_k}}\big)=\tfrac{1}{d_k}\cdot d_k=1$.

**Why large logits kill gradients:** see the softmax Jacobian in §8.3. If one logit exceeds the rest by a margin $m$, then $p_\text{max}\approx 1-(n-1)e^{-m}$, and every Jacobian entry is $O(e^{-m})$. With std $\sqrt{512}\approx 22.6$, margins of 20+ are common, so the gradient is effectively zero. `code/01_attention_numpy.py` measures it: average Jacobian norm 0.35 when scaled vs 0.06 unscaled at $d_k=512$.

**Remark.** The assumption "unit variance components" is roughly true at initialization (with proper init and LayerNorm). It's a heuristic for keeping the softmax in its sensitive range at the start of training. The model can still learn to make scores large where it wants sharp attention.

---

## 8.3 The softmax Jacobian ✔

**Simple version.** If you push up score $j$, probability $j$ goes up and all the others go down (they must still sum to 1). How strongly depends on how uncertain the distribution is: a very confident softmax barely moves.

**Formal version.** For $p=\text{softmax}(s)$, $p_i = e^{s_i}/Z$ with $Z=\sum_k e^{s_k}$:

$$\frac{\partial p_i}{\partial s_j}=\frac{\delta_{ij}e^{s_i}Z - e^{s_i}e^{s_j}}{Z^2}=p_i(\delta_{ij}-p_j)\qquad\Longleftrightarrow\qquad J=\operatorname{diag}(p)-pp^\top$$

Properties:
- Diagonal entries $p_i(1-p_i)\le\frac14$, largest when $p_i=\tfrac12$.
- $J\mathbf 1=0$: adding a constant to all scores changes nothing (shift invariance).
- If $p\to$ one-hot, then $J\to0$ (saturation).

Example, $p=[0.659, 0.242, 0.099]$ (from Chapter 2):
$$J=\begin{bmatrix}0.225&-0.160&-0.065\\-0.160&0.184&-0.024\\-0.065&-0.024&0.089\end{bmatrix}$$

**Vector-Jacobian product** (what backprop actually computes): given upstream gradient $g=\partial L/\partial p$,
$$\frac{\partial L}{\partial s}=J^\top g = p\odot\big(g-(g\cdot p)\big)$$
This costs $O(n)$, not $O(n^2)$. You never build $J$ explicitly.

---

## 8.4 Softmax + cross-entropy: the gradient is $p-y$ ✔

$L=-\log p_c$ for correct class $c$. Then $\frac{\partial L}{\partial p_i} = -\frac{\delta_{ic}}{p_c}$, and by §8.3:
$$\frac{\partial L}{\partial s_j}=\sum_i -\frac{\delta_{ic}}{p_c}\,p_i(\delta_{ij}-p_j)=-(\delta_{cj}-p_j)=p_j-y_j$$
where $y$ is the one-hot target. With label smoothing (Chapter 10), $y$ is replaced by the smoothed target distribution $\tilde y$, and the gradient is $p-\tilde y$.

---

## 8.5 Backpropagation through attention ✔

**Simple version.** Attention is three steps: scores $S=QK^\top/\sqrt{d_k}$, weights $A=\text{softmax}(S)$, output $O=AV$. Running the chain rule backward through each gives five short formulas. They're worth deriving once, because they show where memory goes and they're the basis of FlashAttention (Chapter 25; overview in Chapter 12).

**Forward:**
$$S=\frac{QK^\top}{\sqrt{d_k}},\qquad A=\operatorname{softmax}_\text{row}(S),\qquad O=AV$$

**Backward**, given $dO=\partial L/\partial O$ (same shape as $O$). Use the matmul rules from Chapter 3.8 ($Y=XW\Rightarrow dX=dY\,W^\top,\ dW=X^\top dY$):

$$\begin{aligned}
dV &= A^\top\,dO && (n\times d_v)\\
dA &= dO\,V^\top && (n\times n)\\
dS &= A\odot\big(dA - \operatorname{rowsum}(dA\odot A)\,\mathbf 1^\top\big) && \text{row-wise softmax VJP, §8.3}\\
dQ &= \tfrac{1}{\sqrt{d_k}}\,dS\,K && (n\times d_k)\\
dK &= \tfrac{1}{\sqrt{d_k}}\,dS^\top Q && (n\times d_k)
\end{aligned}$$

`test_attention_backward_formulas` checks all five against PyTorch autograd in float64. Chapter 15.7 works them through a numeric example and implements them.

A researcher asks one more question of any test that passes: *could it have failed?* A check that has only ever printed "pass" has not shown that it can tell a right formula from a wrong one. That is the 🧠 question, and the 🔬 experiment at the end of this chapter answers it by feeding the same check a formula with the $1/\sqrt{d_k}$ deliberately removed.

**Memory consequence.** The backward pass needs $A$ (or $S$), an $n\times n$ matrix per head per layer. That's the $O(n^2)$ *memory* problem of naive attention. FlashAttention avoids storing $A$ by recomputing it in tiles during the backward pass (derived and implemented in Chapter 25.2–25.3).

---

## 8.6 Self-attention is permutation-equivariant (so we need positions) ✔

**Simple version.** Attention compares every pair of tokens by content only. If you shuffle the tokens, every pair is still there, so each token gets exactly the same result as before, just in a shuffled place. The model cannot tell "dog bites man" from "man bites dog." Hence positional encodings.

**Formal version.** Let $P$ be an $n\times n$ permutation matrix (each row and column has a single 1), so $PX$ reorders the rows of $X$. Define $\text{SA}(X)=\text{softmax}\!\big(XW^Q(XW^K)^\top/\sqrt{d_k}\big)XW^V$. Then
$$\text{SA}(PX)=\text{softmax}\!\Big(\frac{P\,XW^QW^{K\top}X^\top P^\top}{\sqrt{d_k}}\Big)PXW^V = P\,\text{softmax}\!\Big(\frac{XW^QW^{K\top}X^\top}{\sqrt{d_k}}\Big)P^\top P\,XW^V = P\,\text{SA}(X)$$
using (1) row-wise softmax commutes with permuting rows and columns, $\text{softmax}(PMP^\top)=P\,\text{softmax}(M)\,P^\top$, and (2) $P^\top P=I$. The FFN, LayerNorm and residuals act per token, so they're equivariant too. Therefore **the whole encoder without positional encodings is permutation-equivariant**: it computes a function of the *set* of tokens.

(The decoder's causal mask does break the symmetry, so a decoder-only model can infer some position information without encodings. Explicit positions are the standard choice; how much better they are is debated: [Haviv et al. (2022)](https://arxiv.org/abs/2203.16634) found decoder-only language models without positional encodings competitive.)

---

## 8.7 Sinusoidal encodings: relative position as rotation ✔

**Simple version.** Each pair of dimensions in the positional encoding is a point going around a circle as position increases, at its own speed. Moving $k$ positions forward rotates each point by a fixed angle that depends only on $k$, not on where you started. So "3 words back" looks the same at every position, and a linear layer can learn to detect it.

**Formal version.** Let $\omega_i = 10000^{-2i/d}$. Pair $i$ of $PE_{pos}$ is $\big(\sin(\omega_i\,pos),\ \cos(\omega_i\,pos)\big)$. By the angle-addition formulas,
$$\begin{bmatrix}\sin(\omega_i(pos+k))\\ \cos(\omega_i(pos+k))\end{bmatrix}=\underbrace{\begin{bmatrix}\cos\omega_ik & \sin\omega_ik\\ -\sin\omega_ik & \cos\omega_ik\end{bmatrix}}_{R_i(k)}\begin{bmatrix}\sin(\omega_i\,pos)\\ \cos(\omega_i\,pos)\end{bmatrix}$$
So $PE_{pos+k}=M_k\,PE_{pos}$ with $M_k=\operatorname{blockdiag}(R_0(k),\dots,R_{d/2-1}(k))$, a fixed orthogonal matrix that doesn't depend on $pos$. This is the paper's claim: "$PE_{pos+k}$ can be represented as a linear function of $PE_{pos}$." `test_positional_encoding_values_and_shift_property` checks it to 1e-5.

**Corollary: dot products depend only on the offset.**
$$PE_{pos}\cdot PE_{pos+k}=\sum_{i}\big[\sin(\omega_i p)\sin(\omega_i(p+k))+\cos(\omega_i p)\cos(\omega_i(p+k))\big]=\sum_{i=0}^{d/2-1}\cos(\omega_i k)$$
This is independent of $pos$, symmetric in $k$, and maximal ($=d/2$) at $k=0$. That's why the demo prints a symmetric profile peaking at the query position.

**Wavelengths.** Pair $i$ has wavelength $\lambda_i = 2\pi/\omega_i = 2\pi\cdot10000^{2i/d}$, a geometric progression from $2\pi$ to nearly $10000\cdot2\pi$ (paper §3.5). Short wavelengths resolve nearby positions; long ones distinguish far-apart positions without wrapping around.

**Connection to RoPE.** Rotary Position Embeddings (2021; used in Llama and most modern LLMs) take this idea further: instead of *adding* $PE$, they *rotate* each query and key by $R(pos)$. Then $q_m\cdot k_n = (R_m q)\cdot(R_n k) = q\cdot R_{n-m}k$, so attention scores depend only on the relative offset, exactly. Chapter 12. Proof and numeric check in Chapter 17.4.

---

## 8.8 What multi-head attention is, algebraically ✔

**Simple version.** Each head computes a score using its own small "lens" (64 dims), and the output matrix $W^O$ mixes the heads' findings. Running 8 heads in one big matrix multiply is just bookkeeping. It's the same math as 8 separate small ones.

**Formal version.**

**(a) Block structure.** Split $W^Q=[W_1^Q|\cdots|W_h^Q]$ column-wise into $h$ blocks of width $d_k$. Then $XW^Q=[XW_1^Q|\cdots|XW_h^Q]$, so the reshape trick computes all heads at once. ✔ `test_multihead_equals_separate_heads`.

**(b) Output as a sum over heads.** Split $W^O$ row-wise into blocks $W^O_i\in\mathbb R^{d_v\times d}$. Then
$$\text{Concat}(\text{head}_1,\dots,\text{head}_h)W^O=\sum_{i=1}^h \text{head}_i\,W^O_i=\sum_{i=1}^h A_i\,X\,\underbrace{W_i^VW_i^O}_{d\times d,\ \text{rank}\le d_k}$$
**Each head independently reads from the input and writes its result into the output by addition.** This "heads write into a shared residual stream" view is central to modern interpretability research (Chapter 20 uses it directly to ablate single heads of GPT-2).

**(c) Each head's score is a low-rank bilinear form.**
$$S^{(i)}_{ab}=\frac{1}{\sqrt{d_k}}\,x_a\,\underbrace{W_i^Q W_i^{K\top}}_{d\times d,\ \text{rank}\le d_k}\,x_b^\top$$
So one head can only measure similarity along a $d_k$-dimensional subspace. Table 3 row (B) found that shrinking $d_k$ hurts: "determining compatibility is not easy." Chapter 17.3 proves $\operatorname{rank}(AB)\le\min(\operatorname{rank}A,\operatorname{rank}B)$ and measures it on GPT-2: only 64 of 768 singular values of a head's $W^QW^{K\top}$ are non-zero.

**(d) Cost.** Projections take $4\cdot n\cdot d^2$ multiply-adds whether you use 1 head or 8. The scores take $h\cdot n^2\cdot d_k=n^2d$, also independent of $h$. Hence the paper's "total computational cost is similar to that of single-head attention with full dimensionality."

---

## 8.9 Attention as kernel smoothing, and as message passing

Two useful lenses:

**Kernel regression.** Row $i$ of the output is
$$o_i=\sum_j \frac{\kappa(q_i,k_j)}{\sum_{j'}\kappa(q_i,k_{j'})}\,v_j,\qquad \kappa(q,k)=\exp\!\Big(\frac{q\cdot k}{\sqrt{d_k}}\Big)$$
This is the **Nadaraya–Watson kernel smoother** (1964) with an exponential kernel: predict the value at $q$ by averaging stored values, weighted by similarity. Rewriting attention with other kernels $\kappa(q,k)=\phi(q)\cdot\phi(k)$ gives "linear attention," which costs $O(n)$ instead of $O(n^2)$.

**Graph message passing.** Treat tokens as nodes of a **complete graph**. Each layer, every node sends its value $v_j$ along every edge, weighted by $A_{ij}$, and aggregates. A Transformer is a graph neural network on the fully connected graph, with edge weights computed on the fly. The causal mask removes edges pointing to the future, and restricted attention keeps only local edges.

---

## 8.10 Residual stream, LayerNorm, and why depth trains

**Residual stream.** With pre-LN, layer $\ell$ computes $x_{\ell+1}=x_\ell+F_\ell(x_\ell)$, so
$$x_L = x_0+\sum_{\ell=0}^{L-1}F_\ell(x_\ell),\qquad \frac{\partial x_L}{\partial x_0}=I+\sum(\dots)$$
The identity term guarantees a gradient path of length 1 from the loss to every layer. Every sub-layer **reads** from and **adds** to a shared vector, the "residual stream."

**Post-LN (the paper's choice)** puts $\text{LN}$ on that path: $x_{\ell+1}=\text{LN}(x_\ell+F_\ell(x_\ell))$. The Jacobian of each LayerNorm multiplies into the gradient path, and at initialization the gradients near the output are larger than near the input. This is why post-LN needs learning-rate **warmup** to train stably (Xiong et al., 2020, "On Layer Normalization in the Transformer Architecture"), and why modern models use pre-LN. (Measured in Chapter 18.5: at initialization the last post-LN decoder layer's gradient is 4.9× the first's; pre-LN is flat.)

**LayerNorm, precisely.** *(First pass: skip to §8.11. The one thing to keep is that adding the same number to every entry of $x$ does not change LayerNorm's output, so the gradient has no component in that direction. The ε details below matter when you implement it in Chapter 15.5.)* For a row $x\in\mathbb R^d$:
$$\mu=\tfrac1d\textstyle\sum_i x_i,\quad v=\tfrac1d\sum_i(x_i-\mu)^2,\quad \sigma=\sqrt{v+\epsilon},\quad \hat x=\frac{x-\mu}{\sigma},\quad y=\gamma\odot\hat x+\beta$$
Its Jacobian removes the mean direction exactly; the radial component vanishes only when $\epsilon=0$:
$$\frac{\partial \hat x}{\partial x}=\frac{1}{\sigma}\Big(I-\tfrac1d\mathbf 1\mathbf 1^\top-\tfrac1d\hat x^\top\hat x\Big)$$
So LayerNorm is invariant to uniform shifts; positive-scale invariance is exact only at $\epsilon=0$ (with nonzero variance), and approximate when $v\gg\epsilon$. For row-vector $\hat x$, $\hat xJ=(\epsilon/\sigma^3)\hat x$. Negative scaling flips the normalized vector. This stabilizes activation scales without making finite-$\epsilon$ normalization a projection. Chapter 15.5 turns this Jacobian into code (including $\gamma,\beta$); Chapter 17.7 makes "reads from a subspace" precise with projections.

---

## 8.11 The feed-forward network as a key–value memory

$\text{FFN}(x)=\text{ReLU}(xW_1+b_1)W_2+b_2$. Write $W_1=[k_1|\dots|k_{d_\text{ff}}]$ (2048 columns) and $W_2$'s rows as $v_1,\dots,v_{d_\text{ff}}$:
$$\text{FFN}(x)=\sum_{m=1}^{d_\text{ff}}\text{ReLU}(x\cdot k_m+b_{1,m})\;v_m + b_2$$
It's 2048 "keys" matched against the token, with matches gating 2048 "values" that are added to the output. That's like attention, but over **learned, fixed** memory slots instead of other tokens, and with ReLU instead of softmax. Geva et al. (2021) found such slots storing recognizable patterns and facts (Chapter 20.12 finds one such neuron in GPT-2). It's one reason FFNs are often described as holding much of an LLM's "knowledge" (an interpretation; unverified as a measured fact).

---

## 8.12 Counting parameters exactly ✔

Each `Linear(in, out)` has $\text{in}\cdot\text{out}+\text{out}$ parameters; each LayerNorm $2d$.

| Block | Formula | Base ($d$=512, $d_\text{ff}$=2048) |
|---|---|---|
| Multi-head attention ($W^Q,W^K,W^V,W^O$ + biases) | $4(d^2+d)$ | 1,050,624 |
| FFN | $2\,d\,d_\text{ff}+d_\text{ff}+d$ | 2,099,712 |
| Encoder layer (MHA + FFN + 2 LN) | $4d^2+2dd_\text{ff}+d_\text{ff}+9d$ | 3,152,384 |
| Decoder layer (2 MHA + FFN + 3 LN) | $8d^2+2dd_\text{ff}+d_\text{ff}+15d$ | 4,204,032 |
| 6 encoder layers | | 18,914,304 |
| 6 decoder layers | | 25,224,192 |
| Shared embedding ($V\times d$, V=37,000) | $Vd$ | 18,944,000 |
| **Total** | | **63,082,496** |

`test_parameter_counts` asserts this exact number, and 214,245,376 for "big." Chapter 21.12 recomputes every parameter count in Table 3 (`code/14_paper_checks.py`). Positional encodings have no parameters. With $d_\text{ff}=4d$, each layer is $\approx12d^2$ (encoder) or $16d^2$ (decoder): **parameters grow with $d^2$**, so doubling $d_\text{model}$ quadruples the non-embedding parameters (Table 3: 65M → 213M).

---

## 8.13 Computational complexity (paper Table 1)

Counting multiply-adds per layer for a length-$n$ sequence:

| Operation | Cost | Base model, $n=30$ |
|---|---|---|
| Q, K, V, O projections | $4nd^2$ | 31.5M |
| Scores $QK^\top$ (all heads) | $n^2d$ | 0.46M |
| Weights × values | $n^2d$ | 0.46M |
| FFN | $2nd\,d_\text{ff}=8nd^2$ | 62.9M |

The attention-specific part is $O(n^2d)$ (exactly $2n^2d$); the rest is $O(nd^2)$ (exactly $12nd^2$ with $d_\text{ff}=4d$). Attention dominates only when $2n^2d>12nd^2$, i.e. $n>6d$ (≈3,000 tokens for $d=512$). For 2017 translation ($n$≈30, $d$=512) it was negligible. For a 100,000-token context window it dominates, which motivates the efficient-attention research in Chapter 25 (overview in Chapter 12).

**Comparison with an RNN layer:** each step multiplies a $d$-vector by $d\times d$ matrices, so $O(d^2)$ per step and $O(nd^2)$ total. But the $n$ steps are **sequential** ($O(n)$ sequential ops), whereas all of self-attention's work is one batch of matmuls ($O(1)$ sequential ops).

**Maximum path length:** in self-attention, any output position depends on any input position through **one** attention step: $O(1)$. In an RNN the signal crosses $O(n)$ steps; in a stack of convolutions with kernel $k$, $O(n/k)$ (or $O(\log_k n)$ dilated). Shorter paths make long-range dependencies easier to learn.

**Memory:** attention weights take $O(h\,n^2)$ per layer (§8.5).

---

## 8.14 Training compute: checking the paper's numbers

The paper estimates FLOPs as *training time × number of GPUs × sustained GPU throughput* (footnote 5: 9.5 TFLOPS for a P100):
- base: $12\,\text{h}\times3600\times8\times9.5\cdot10^{12}=3.3\cdot10^{18}$ ✓ (Table 2: $3.3\cdot10^{18}$)
- big: $3.5\,\text{days}\times86400\times8\times9.5\cdot10^{12}=2.3\cdot10^{19}$ ✓ (Table 2: $2.3\cdot10^{19}$)

A modern rule of thumb is **$C\approx6ND$** FLOPs (forward ≈ $2ND$, backward ≈ $4ND$) for $N$ parameters and $D$ training tokens. Base: $6\times63\text{M}\times(100\text{K steps}\times50\text{K tokens})\approx1.9\cdot10^{18}$, the same order of magnitude. (The paper's estimate assumes 100% GPU utilization, and the rule ignores the $n^2$ term and the encoder/decoder split, so they won't match exactly.)

As a research question: *was the paper's training-compute figure counted or estimated?* The measurement that answers it is the arithmetic above. Hours × GPUs × 9.5 TFLOPS reproduces Table 2 exactly, which shows the figure is an estimate from wall-clock time and an assumed throughput, not a count of operations; the independent $6ND$ estimate agreeing within a factor of two rules out a gross error, but cannot tell you the real utilization.

---

## 8.15 Summary of the math

| Claim | Where proven / checked |
|---|---|
| $\operatorname{Var}(q\cdot k)=d_k$ ⇒ divide by $\sqrt{d_k}$ | §8.2, `test_scaling_keeps_unit_variance` |
| Softmax Jacobian $=\operatorname{diag}(p)-pp^\top$ | §8.3, `test_softmax_jacobian` |
| Attention backward formulas | §8.5, `test_attention_backward_formulas` |
| No positions ⇒ permutation-equivariant | §8.6, `test_self_attention_without_positions_is_permutation_equivariant` |
| $PE_{pos+k}=M_kPE_{pos}$ | §8.7, `test_positional_encoding_values_and_shift_property` |
| Multi-head = reshaped single projection | §8.8, `test_multihead_equals_separate_heads` |
| 63,082,496 parameters | §8.12, `test_parameter_counts` |

---

### 🔬 Do: an experiment, end to end

**Research move: a negative control (a deliberately planted bug).** Before trusting a checker to approve something, show it rejecting something you *know* is wrong. The planted bug here is the most likely one in practice: a forgotten scale factor.

Hypothesis: the §8.5 formula for $dQ$ matches PyTorch's autograd, while the same formula without the $1/\sqrt{d_k}$ factor is off by a fixed multiple that the check detects. The script reuses `code/test_transformer.py`: it runs `test_attention_backward_formulas` and `test_softmax_jacobian`, then uses the `scaled_dot_product_attention` function that file imports. For each seed (0, 1, 2) it draws random Q, K, V of shape $5\times8$ (5 tokens, $d_k=8$) and a random upstream gradient $dO$ (§8.5), all in float64 (64-bit decimals). With the forward pass and $dO$ held fixed, it computes $dQ$ two ways: the correct formula, and the *negative control*, a copy with the scale deliberately left out (a known bug the check must catch). Autograd's $dQ$ is the reference. Metrics: the largest single-entry difference from autograd for each version, and the ratio of the two versions' lengths (norms). Comparing only the loss would miss this bug, because the forward pass is identical.

Before running, keep the 🧠 prediction unchanged and write your decision criterion. From the repository root, run on the CPU:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch08_backward_audit.py --out work/chapters/ch08
```

Reference output **[run here]** (x86 CPU, four threads; full reference mode):

```text
[run here] CPU; chapter 08; mode=reference
seed | correct_max_error | missing_scale_max_error | wrong_correct_norm_ratio
0 | 2.22045e-16 | 1.84673 | 2.82843
1 | 1.11022e-16 | 1.3294 | 2.82843
2 | 1.38778e-16 | 0.979849 | 2.82843
```

Copy this results-table template into your log; add one row per printed arm or seed, including failures:

| arm / seed | metric and units | prediction | measured | interpretation / limitation |
|---|---|---|---|---|
| baseline | | | | |
| intervention / control | | | | |

Relate the ratio to the chain rule (which factor was dropped?), not just the size of the error. Why is the deliberately wrong version useful even when the original tests pass? The variance source is the seed (0, 1, 2), which redraws Q, K, V and $dO$: the wrong formula's largest error moves with the seed (0.98 to 1.85 in the reference run) while the length ratio does not, and that contrast is itself evidence about the cause. The tolerance `1e-12` is fixed before running. What would change your mind: a correct-formula error as large as the wrong one's, or a wrong formula that passes the `1e-12` tolerance; either would mean this check cannot tell right from wrong.

**What this does not show.** Passing on these small cases without a mask does not show that masks or lower precision (float16/bfloat16, Chapter 40) are handled correctly; say so before using this check to approve a faster implementation. One planted bug also does not show the check catches every bug: a mistake that changes $dQ$ by `1e-14` would slip under the tolerance.

### 🛠 Build: the artefact

Keep a three-seed gradient-audit table with the deliberate failure retained and a shape-annotated derivation of dQ under `work/chapters/ch08/`. The driver saves `results.json`, `results.md`, `raw.txt` and `metadata.json` (command, environment and source hashes). Add your `log.md`, `abstract.md` and recorded explanation. The author's reference run is in `runs/research/reference/ch08/`; compare with it, do not copy it. Index the item in `work/chapters/README.md` for Chapter 50.

**Done when** this prints `ok`: your own run passes the chapter's checks (for all three seeds the correct $dQ$ errors are below `1e-12` and every missing-scale error is above `1e-3`), you have written `abstract.md`, and your `log.md` holds your scored prediction (the last `grep` rejects the unedited template line). The command cannot read your shape-annotated derivation of $dQ$ and the algebra that explains the length ratio; check that yourself.

```bash
.venv/bin/python -c "import json; r=json.load(open('work/chapters/ch08/results.json'))['rows']; assert len(r) == 3 and all(x[1] < 1e-12 and x[2] > 1e-3 for x in r)" \
  && test -s work/chapters/ch08/abstract.md \
  && grep -E "^Prediction score: *(hit|near|miss)" work/chapters/ch08/log.md | grep -vq "hit / near" && echo ok
```

### 🗣 Speak: explain it out loud

**1. The 2-minute "how I checked the attention gradient, and the checker" script.** Fill it in, record it (a phone memo is fine), listen once, and cross out any sentence your own numbers do not support.

- *Claim (20 s):* "The §8.5 formula for $dQ$ matches autograd to ____; the same formula without the $1/\sqrt{d_k}$ gives a $dQ$ ____ times too long, and the check catches it."
- *Why (40 s):* "The scores are $S = QK^\top/\sqrt{d_k}$, so by the chain rule $dQ$ carries the same factor: $dQ = \tfrac{1}{\sqrt{d_k}}\,dS\,K$. Forget it and every entry is ____ times too large."
- *Evidence (40 s):* "Over three seeds, the correct formula's largest error was ____ to ____; the wrong one's was ____ to ____, and its length was ____ times the correct one's every time."
- *Caveat (20 s):* "Small inputs, no mask, 64-bit numbers, so this does not check ____." Close with one sentence on what you would test next.

**2. Whiteboard, from memory:** start from $S = QK^\top/\sqrt{d_k}$ and a given $dS$, derive $dQ$ with every shape written in ($n\times d_k$ at the end), showing where the $1/\sqrt{d_k}$ and the transpose enter. Repeat tomorrow and a week later; keep the prompt and your corrected answer, which `code/research/anki_export.py` turns into flashcards (Chapter 38).

**3. Abstract (150 words, paper voice).** Write your own about your 🔬 result first, using your numbers. Then compare with this reference version:

> We check the query gradient of scaled dot-product attention against autograd, using the chapter's tests and a deliberately wrong formula as a negative control. For three seeded 64-bit problems with five tokens and key width eight, we compare autograd's dQ with the derived formula and with a version that omits the division by the square root of the key width. The correct formula's largest errors were 2.22045e-16, 1.11022e-16 and 1.38778e-16. The wrong formula's were 1.84673, 1.3294 and 0.979849, and its gradient was 2.82843 times as long as the correct one in every run. That ratio matches the chain-rule factor left out. The negative control shows the check catches a specific bug rather than merely printing small numbers. The results cover small problems with no mask; they do not check masks, lower precision or a faster rewrite such as FlashAttention, each of which needs its own matched forward and backward comparison.

**4. The senior researcher's follow-up question.** After your 2 minutes, expect: *"Your wrong formula's error changed from seed to seed, but the length ratio was 2.82843 every time. What does that tell you that the error alone does not?"* Answer aloud before reading on. *(A good answer says the error size depends on the random inputs, so on its own it only says "something is wrong"; a ratio that is the same for every input says the wrong gradient is an exact multiple of the right one, and $2.82843 = \sqrt 8 = \sqrt{d_k}$ names the missing factor. A constant ratio is a diagnosis; a varying error is only a symptom.)*

**5. More research-discussion questions** (answer aloud, then read the model answer).

- *"Why compare gradients if the outputs already agree?"* *(Two implementations can give the same outputs and different gradients; training uses both.)*
- *"Would a loose tolerance hide the missing scale?"* *(It could, if badly chosen. Keep a deliberately wrong version in the check, and report both the largest error and the length ratio, so you can see the check is sensitive enough.)*

### 📓 Act: the researcher's log

Create `work/chapters/ch08/log.md` with this entry (the fields of [`research_log_template.md`](../code/research/research_log_template.md), the same in every chapter):

```text
# Research log entry: Chapter 8, the math, advanced
Date (include timezone):
Question:    With $d_k=8$, if the division by $\sqrt{d_k}$ is forgotten, by what factor does the length of $dQ$ change?
Prediction:  (🧠, written before reading on) factor __ , bigger / smaller: __
Setup:       code/research/experiments/ch08_backward_audit.py --out work/chapters/ch08; CPU, OMP_NUM_THREADS=4; seeds 0, 1, 2; Q, K, V of shape 5x8, 64-bit
Result:      correct largest error __; missing-scale largest error __; length ratio __ (reference run: at most 2.22045e-16; 0.979849 to 1.84673; 2.82843 in every seed); results.md, raw.txt
Interpretation (what you saw, kept separate from why you think it happened):
Surprise:    the number I got most wrong, and why I think I got it wrong
Prediction score: hit / near / miss
Decision:    continue / revise / stop, and why
Next:        one experiment that would tell two explanations apart, and how many minutes it would take
Critique received:
My response (agree / disagree, with evidence / next step):
```

**Score the prediction** before you plan the next experiment, and do not change what counts as success after seeing the output: "hit" if your factor is within 0.1 of the measured ratio, "near" if you said bigger but gave a different size, "miss" for smaller or unchanged. Over months, the pattern of your misses is the log's most useful content. Add the whiteboard task to your flashcards and look back at this prediction in your monthly review ([`MENTOR.md`](../MENTOR.md)).

**Open questions this chapter leaves** (pick one for "Next"):

- How can the backward pass avoid storing the $n\times n$ attention matrix by recomputing it? ([Chapter 25](25_efficient_attention_and_ssms.md))
- How should tolerances change in lower precision, such as float16 and bfloat16? ([Chapter 40](40_numerics_and_mixed_precision.md))

**Submit for critique.** Fill [`critique_prompt.md`](../code/research/critique_prompt.md) with your log entry, abstract, results table and raw output, and paste it into Claude Code or Codex together with [`rubric.md`](../code/research/rubric.md). The rubric scores five things: how exactly your claim is stated, whether the experiment could have shown you were wrong, whether the numbers support what you say, how clearly you wrote it, and how good your next step is. One command fills the prompt:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch08/log.md ABSTRACT=work/chapters/ch08/abstract.md \
  RESULTS=work/chapters/ch08/results.md RAW=work/chapters/ch08/raw.txt > work/chapters/ch08/critique_prompt.txt
```

`critique_prompt.txt` is exactly what you paste; any slot you left unfilled stays visible as `{{SLOT}}` and is named on the terminal. Read the critique, wait at least an hour, then fill in the log's last two lines: the critique (with the model and date) under "Critique received", and three lines under "My response": **agree** / **disagree, with evidence** / **next step**.

## ✅ Check yourself

1. Re-derive $\operatorname{Var}(q\cdot k)=d_k$. Which assumption is used where? *(Independence of $q_i$ and $k_i$ lets $\mathbb E[q_ik_i]=\mathbb E[q_i]\mathbb E[k_i]$ and $\mathbb E[q_i^2k_i^2]=\mathbb E[q_i^2]\mathbb E[k_i^2]$; independence across $i$ lets the $d_k$ variances add; mean 0 makes the mean and the subtracted term $(\mathbb E[q_i]\mathbb E[k_i])^2$ zero; unit variance makes $\mathbb E[q_i^2]=\mathbb E[k_i^2]=1$, so each term contributes 1.)*
2. Show that $J\mathbf 1=0$ for the softmax Jacobian. What does it mean? *($J\mathbf 1=\operatorname{diag}(p)\mathbf 1-p\,(p^\top\mathbf 1)=p-p\cdot1=0$, because the probabilities sum to 1. Adding the same amount to every score does not change the output: shift invariance. Equivalently, the gradient $\partial L/\partial s=J^\top g$ always sums to zero over the scores.)*
3. In the attention backward pass, which $n\times n$ matrix must be kept from the forward pass? What does FlashAttention do instead? *(The attention weights $A$ (or the scores $S$), one $n\times n$ matrix per head per layer, needed for $dV=A^\top dO$ and $dS$. FlashAttention keeps only the output and one softmax normalizer per row, and recomputes $A$ tile by tile during the backward pass; Chapter 25.)*
4. Prove $\text{softmax}(PMP^\top)=P\,\text{softmax}(M)P^\top$ for a permutation $P$. *(Write $(PX)_i=X_{\pi(i)}$. Then $(PMP^\top)_{ij}=M_{\pi(i)\pi(j)}$: row $i$ is row $\pi(i)$ of $M$ with its entries reordered. Row-wise softmax divides each exponential by the row's sum, and reordering a row does not change its sum, so $\text{softmax}(PMP^\top)_{ij}=e^{M_{\pi(i)\pi(j)}}/\sum_l e^{M_{\pi(i)l}}=\text{softmax}(M)_{\pi(i)\pi(j)}=(P\,\text{softmax}(M)P^\top)_{ij}$.)*
5. Show $PE_{p}\cdot PE_{p+k}=\sum_i\cos(\omega_ik)$. *(Group the dot product by pairs: pair $i$ contributes $\sin a\sin b+\cos a\cos b=\cos(b-a)$ with $a=\omega_ip$, $b=\omega_i(p+k)$, so $b-a=\omega_ik$. Sum over the $d/2$ pairs.)*
6. Why is each head's attention score "rank $\le d_k$"? *($S^{(i)}=\frac{1}{\sqrt{d_k}}(XW_i^Q)(XW_i^K)^\top$ is a product through an inner dimension of $d_k$, and $\operatorname{rank}(AB)\le\min(\operatorname{rank}A,\operatorname{rank}B)\le d_k$; the same holds for the $d\times d$ matrix $W_i^QW_i^{K\top}$. One head can compare tokens only along $d_k$ directions.)*
7. Count the parameters of a decoder-only model with $L$ layers, width $d$, $d_\text{ff}=4d$, vocab $V$, tied embeddings. *(≈ $L(12d^2+13d)+Vd$, plus final LN $2d$)*
8. At what sequence length does the attention-specific cost $2n^2d$ equal the projection+FFN cost $12nd^2$ for $d=512$? *($n=6d=3072$)*

## Sources

All URLs were opened on 2026-12-08. The paper was read in arXiv version 7 (HTML and PDF); footnote numbers are those of the PDF. The derivations in this chapter are checked by the repository's own tests, which are not listed here. The claim-by-claim record is `runs/review_20261208/cite-b/sources_checked_08_math.md` (local/historical artifact omitted).

**Primary sources**

1. A. Vaswani and 7 co-authors, “Attention Is All You Need”, NIPS 2017, <https://arxiv.org/abs/1706.03762> (PDF, v7: <https://arxiv.org/pdf/1706.03762v7>). Footnote 4, the mean-0, variance-d_k argument (§8.2); §3.5, the linear-function claim and the wavelengths “from 2π to 10000·2π” (§8.7); §3.2.2, “the total computational cost is similar to that of single-head attention with full dimensionality” (§8.8); Table 3 rows (B) and §6.2, “determining compatibility is not easy” (§8.8); Table 1 and §4 (§8.13); §5.2, footnote 5 and Table 2 (§8.14); Table 3, 65 and 213 × 10⁶ parameters (§8.12). Accessed 2026-12-08.
2. T. Dao, D. Y. Fu, S. Ermon, A. Rudra and C. Ré, “FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness”, 2022, <https://arxiv.org/abs/2205.14135> (the attention matrix is not written to GPU main memory; extra memory linear in sequence length; 🧠, §8.5). Accessed 2026-12-08.
3. A. Haviv, O. Ram, O. Press, P. Izsak and O. Levy, “Transformer Language Models without Positional Encodings Still Learn Positional Information”, Findings of EMNLP 2022, <https://arxiv.org/abs/2203.16634> (“NoPos models are competitive with position-aware models”; §8.6). Accessed 2026-12-08.
4. J. Su, Y. Lu, S. Pan, A. Murtadha, B. Wen and Y. Liu, “RoFormer: Enhanced Transformer with Rotary Position Embedding”, 2021, <https://arxiv.org/abs/2104.09864> (rotary embeddings; §8.7), and H. Touvron and 13 co-authors, “LLaMA: Open and Efficient Foundation Language Models”, 2023, <https://arxiv.org/abs/2302.13971> (Llama uses them; §8.7). Accessed 2026-12-08.
5. E. A. Nadaraya, “On Estimating Regression”, *Theory of Probability and Its Applications* 9(1), 1964, pp. 141–142. Only the journal's record was opened: <https://www.mathnet.ru/eng/tvp356> (§8.9). Accessed 2026-12-08.
6. A. Katharopoulos, A. Vyas, N. Pappas and F. Fleuret, “Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention”, ICML 2020, <https://arxiv.org/abs/2006.16236> (attention as a dot product of kernel feature maps, O(N) cost; §8.9). Accessed 2026-12-08.
7. R. Xiong and 9 co-authors, “On Layer Normalization in the Transformer Architecture”, ICML 2020, <https://arxiv.org/abs/2002.04745> (“the expected gradients of the parameters near the output layer are large”; warmup; §8.10). Accessed 2026-12-08.
8. J. L. Ba, J. R. Kiros and G. E. Hinton, “Layer Normalization”, 2016, <https://arxiv.org/abs/1607.06450>, and *PyTorch 2.15 documentation: LayerNorm*, <https://docs.pytorch.org/docs/2.15/generated/torch.nn.LayerNorm.html> (the formula with ε inside the square root, γ and β; §8.10). Accessed 2026-12-08.
9. M. Geva, R. Schuster, J. Berant and O. Levy, “Transformer Feed-Forward Layers Are Key-Value Memories”, EMNLP 2021, <https://arxiv.org/abs/2012.14913> (keys, values and “human-interpretable” patterns; §8.11). Accessed 2026-12-08.
10. J. Kaplan and 9 co-authors, “Scaling Laws for Neural Language Models”, 2020, <https://arxiv.org/abs/2001.08361> (“C ≈ 6NBS”; the forward pass costs about 2N per token and the backward pass about twice the forward pass; §8.14). Accessed 2026-12-08.

**Secondary sources to expand with**

- N. Elhage, N. Nanda, C. Olah and others, “A Mathematical Framework for Transformer Circuits”, 2021, <https://transformer-circuits.pub/2021/framework/index.html>: the residual-stream and low-rank views of §8.8 and §8.10, developed in full.
- M. Phuong and M. Hutter, “Formal Algorithms for Transformers”, 2022, <https://arxiv.org/abs/2207.09238>: precise statements of every operation this chapter differentiates.
- A. Zhang, Z. C. Lipton, M. Li and A. J. Smola, *Dive into Deep Learning*, section “Attention Pooling by Similarity”, <https://d2l.ai/chapter_attention-mechanisms-and-transformers/attention-pooling.html>: Nadaraya–Watson regression as attention, with code (§8.9).
- S. J. D. Prince, *Understanding Deep Learning* (MIT Press, 2023), <https://udlbook.github.io/udlbook/>: textbook chapters on Transformers, residual networks and normalization.
- I. Goodfellow, Y. Bengio and A. Courville, *Deep Learning* (MIT Press, 2016), <https://www.deeplearningbook.org/>: the softmax, cross-entropy and back-propagation background for §8.3 to §8.5.

**Unverified claims**

- G. S. Watson, “Smooth Regression Analysis”, *Sankhyā A* 26(4), 1964, the second half of “Nadaraya–Watson (1964)” (§8.9): the JSTOR page refused the request, so the record was not opened. Nadaraya's paper itself was also not read (the publisher page refused; only the journal record was seen).
- “Used in … most modern LLMs” for RoPE (§8.7): confirmed for LLaMA only.
- FFNs holding much of a model's “knowledge” (§8.11): an interpretation; now labelled (unverified) in the text. Geva et al. show interpretable patterns in individual memory cells, not a share of knowledge.
- “For 2017 translation (n ≈ 30)” (§8.13): the chapter's own typical sentence length; the paper says only that n is usually smaller than d.
- “The unit-variance assumption is roughly true at initialization” (§8.2): not checked against a source; `test_scaling_keeps_unit_variance` tests the arithmetic, not a trained model.
- “Modern models use pre-LN” (§8.10): see Chapter 12's sources (GPT-2, GPT-3, LLaMA).

Next: [Chapter 9: LAB: build a Transformer yourself, from a blank terminal →](09_build_it_yourself.md)
