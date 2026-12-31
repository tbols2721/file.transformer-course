# Chapter 15: Backpropagation through a whole Transformer, by hand

> **Level:** 301–401. Assumes Chapters 3 (backprop by hand, matrix formulas), 6 (attention), 8 (softmax Jacobian, attention backward, LayerNorm Jacobian) and 9 (you have built a Transformer with PyTorch).
> **Goal:** Derive and implement the forward **and** backward pass of every Transformer component in plain NumPy, verify each one against numerical gradients, prove the whole model's gradients equal PyTorch autograd's, and train a decoder-only Transformer to solve a task with nothing but your own backprop.
> **Prerequisites / deeper math:** prereq lessons 039–046 ([calculus](../prereq/lessons/05_calculus/039_derivatives_as_local_linear_maps.md)), [NN05 scalar AD](../prereq/research/neural_networks/05_building_a_scalar_autodiff_engine.md), [NN06 array AD](../prereq/research/neural_networks/06_array_reverse_mode.md), and the [gradient-audit methodology](../prereq/research/neural_networks/GRADIENT_AUDIT_REPORT.md).
> **Code:** `code/09_transformer_numpy_backprop.py` (importable modules + `__main__` demo, which ran in 7 s on 4 CPU threads) and `code/test_numpy_backprop.py`. · notebook: [notebooks/nb15_backprop_by_hand.ipynb](../notebooks/nb15_backprop_by_hand.ipynb)

After this chapter nothing in a Transformer is a black box. Chapter 3.8 did backprop by hand for a two-neuron network; Chapter 8.5 derived the attention gradients on paper; Chapter 4.6 let PyTorch do it for you. Here you do it for the full model, every layer, every parameter, and check every line.

---

### 🧠 Think: the question behind this chapter

What evidence earns trust in a handwritten backward pass? [Ba, Kiros and Hinton](../paper/explainers/ba_layer_normalization_1607.06450.md) introduced LayerNorm, whose mean and standard deviation tie every coordinate of a row to every other, so one-number-at-a-time intuition misses part of its gradient. The earlier two-neuron exercise made every path visible. In a Transformer, tied weights and residual branches make missing contributions easier to conceal behind a decreasing loss.

Predict, as a power of ten, the largest difference you expect between your NumPy gradients and PyTorch autograd's in float64, and whether a deliberately doubled gradient would still pass a $10^{-12}$ tolerance. Prediction: ____ (write it in your log before continuing).

## 15.1 The plan

The model is a **decoder-only Transformer** (the GPT shape of Chapter 12, with the paper's sub-layers):

```
ids ──Embedding──► +PositionalEncoding ──► [Block ×L] ──► LayerNorm ──► Linear (to vocab) ──► logits ──► cross-entropy
Block (pre-LN, Chapter 7.12):   h = x + MultiHeadSelfAttention(LN1(x), causal mask)
                                y = h + FFN(LN2(h))
```

We write it as a **chain of modules**. Every module has two methods:

- `forward(x)` computes the output **and caches** whatever the backward pass will need (its input, a mask, the softmax output).
- `backward(dout)` receives $\partial L/\partial\text{out}$, returns $\partial L/\partial x$, and **adds** $\partial L/\partial W$ into `self.grads`.

Backprop through the whole model is then: run every `forward` left to right, run every `backward` right to left, feeding each one's return value to the next. That is the chain rule of Chapter 2.10, one link per module. Nothing else.

**The cache idea.** The derivative of $y = xW$ with respect to $W$ is $x$. So to compute $dW$ in the backward pass you need $x$, the input that was seen in the forward pass. Every module stores exactly the quantities its backward formula mentions, and nothing more. Section 15.13 counts them; that count is the memory cost of training.

**The gradient-shape rule** (Chapter 3.8): the gradient of the loss with respect to any array has the **same shape as that array**. $dW$ has the shape of $W$, $dx$ the shape of $x$. When you are unsure which transpose to write, this rule leaves only one option. We will lean on it in every section.

**Notation.** As in Chapters 3.8 and 8.5: for any array $Z$, $dZ$ means $\partial L/\partial Z$. Rows are tokens. Shapes use Chapter 4's letters: $B$ batch, $T$ sequence length, $D=d_\text{model}$, $H$ heads, $D_k=D/H$, $V$ vocabulary. The two matrix rules you need, for $Y = XW$:
$$dX = dY\,W^\top,\qquad dW = X^\top dY.$$

Everything is float64. Float32 is fine for training, but numerical gradient checks need the extra digits (§15.10).

---

## 15.2 The module contract

```python
class Module:
    def __init__(self):
        self.params = {}     # name -> array
        self.grads = {}      # name -> array of the same shape, accumulated by backward()

    def named_parameters(self, prefix=""):
        """Yield (name, param, grad) for this module and every sub-module."""
        ...

    def zero_grad(self):
        for _, _, g in self.named_parameters():
            g[...] = 0.0
```

Each instance keeps only its latest forward cache. Finish backward for that use before calling forward on the same instance again. Shared parameter arrays still need gradient accumulation; they do not preserve separate forward caches.

Two rules that the rest of the chapter depends on:

1. **`backward` adds into `grads` with `+=`.** If the same parameter is used twice in the forward pass (tied embedding/output weights in §15.9, or the input $x$ feeding the Q, K and V projections in §15.8), the two gradient contributions must sum. That is the multivariable chain rule: if $L$ depends on $W$ through two paths, $dW$ is the sum over paths.
2. **Call `zero_grad()` before each backward pass.** Otherwise step 2's gradients pile on top of step 1's. PyTorch has the same rule ([`optimizer.zero_grad()`](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html)), for the same reason.

---

## 15.3 Embedding lookup and positional encoding

### (a) Embedding: the gradient scatters into rows

**Forward.** $E\in\mathbb R^{V\times D}$. For token ids `ids` of shape $(B,T)$, the output is `E[ids]`, shape $(B,T,D)$: row $\text{ids}_{b,t}$ of $E$ copied to position $(b,t)$.

**Backward, simple version.** Row $v$ of $E$ was copied to every position whose id is $v$. A copy's derivative is 1. So $dE_v$ is the **sum** of $d\text{out}$ over all positions that hold token $v$; rows of tokens that never appeared get zero.

**Formal version.** The lookup equals $\text{onehot}(\text{ids})\,E$ (Chapter 3.10a), a linear layer with a one-hot input $X$. By the matrix rule, $dE = X^\top\,d\text{out}$, and $X^\top d\text{out}$ is exactly "sum $d\text{out}$ rows by id". The ids themselves are integers and get no gradient.

**Worked example** ($V=4$, $D=2$, ids $=[2,0,2]$, $d\text{out}$ rows $[1,1],[2,3],[10,20]$). Token 2 appears twice, so its row collects $[1,1]+[10,20]=[11,21]$:

```
[[ 2.  3.]      row 0: from position 1
 [ 0.  0.]      row 1: never used
 [11. 21.]      row 2: positions 0 and 2 summed
 [ 0.  0.]]
```

```python
def forward(self, ids):
    self.ids = ids
    return self.params["W"][ids]                 # (B, T, D)

def backward(self, dout):
    np.add.at(self.grads["W"], self.ids, dout)   # sums correctly when an id repeats
    return None
```

The trap: `dE[ids] += dout` does **not** sum repeated ids in NumPy (the last write wins). [`np.add.at`](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.at.html) does. The gradient check in §15.10 is built with a repeated id for exactly this reason.

### (b) Positional encoding

**Sinusoidal** (Chapter 7.4): $y = x + P_{[:T]}$ with $P$ a fixed table. No parameters. Since $\partial(x + \text{const})/\partial x = I$, `backward` returns $d\text{out}$ unchanged.

**Learned** (the variant most GPT-style models use, Chapter 12): $P\in\mathbb R^{L_\max\times D}$ is a parameter. Row $t$ of $P$ was added to position $t$ of every batch element, so $dP_t = \sum_b d\text{out}_{b,t}$, i.e. `dP[:T] += dout.sum(axis=0)`. $dx = d\text{out}$ as before.

---

## 15.4 Linear layer and ReLU

### (c) Linear with bias

**Forward.** $Y = XW + \mathbf b$, with $X$ of shape $(\dots, D_\text{in})$ (any leading dims), $W\in\mathbb R^{D_\text{in}\times D_\text{out}}$.

**Backward.** The formulas of Chapter 3.8, applied with all leading dims flattened into $N = B\cdot T$ rows:
$$dX = dY\,W^\top,\qquad dW = X^\top dY,\qquad d\mathbf b = \textstyle\sum_\text{rows} dY.$$
Shape check: $X^\top$ is $(D_\text{in},N)$, $dY$ is $(N,D_\text{out})$, product $(D_\text{in},D_\text{out})$ = shape of $W$. The bias was added to every row, so its gradient sums over rows.

**Worked example.** $X=\begin{bmatrix}1&2\\3&4\end{bmatrix}$, $W=\begin{bmatrix}1&0\\2&1\end{bmatrix}$, $\mathbf b=[0,1]$, $dY=I$. Then $Y=\begin{bmatrix}5&3\\11&5\end{bmatrix}$ and
$$dW = X^\top I = \begin{bmatrix}1&3\\2&4\end{bmatrix},\quad d\mathbf b=[1,1],\quad dX = I\,W^\top=\begin{bmatrix}1&2\\0&1\end{bmatrix}.$$
The chapter's `Linear` class gives exactly these on these inputs (`dW= [[1.0, 3.0], [2.0, 4.0]] db= [1.0, 1.0] dX= [[1.0, 2.0], [0.0, 1.0]]`). The demo does not print this example; call `Linear.forward` and `Linear.backward` yourself to reproduce it.

```python
def backward(self, dy):                       # dy (..., D_out)
    d_in, d_out = self.params["W"].shape
    X = self.x.reshape(-1, d_in)              # (N, D_in)
    dY = dy.reshape(-1, d_out)                # (N, D_out)
    self.grads["W"] += X.T @ dY               # (D_in, D_out)
    self.grads["b"] += dY.sum(axis=0)         # (D_out,)
    return dy @ self.params["W"].T            # (..., D_in)
```

### (d) ReLU

$y = \max(0,x)$ has slope 1 where $x>0$ and 0 elsewhere, so `backward` returns `dy * (x > 0)`. The cached quantity is the boolean mask, not $x$. (At $x=0$ exactly we use slope 0; the gradient check never lands on that point with random inputs.)

---

## 15.5 LayerNorm: the full gradient

Chapter 3.10c defined LayerNorm and Chapter 8.10 wrote its Jacobian. Here we turn the Jacobian into code and include $\gamma,\beta$.

**Forward**, for each row $x\in\mathbb R^d$:
$$\mu=\tfrac1d\textstyle\sum_i x_i,\quad v=\tfrac1d\sum_i (x_i-\mu)^2,\quad \sigma=\sqrt{v+\epsilon},\quad \hat x=\frac{x-\mu}{\sigma},\quad y=\gamma\odot\hat x+\beta.$$
Cache: $\hat x$ (shape of $x$) and $1/\sigma$ (one number per row). Nothing else is needed.

**Backward, simple version.** Three things depend on $x_j$: $x_j$ itself, the mean $\mu$ (through which every $\hat x_i$ moves), and $\sigma$ (likewise). The gradient is the direct term minus two corrections: one that removes the average of the incoming gradient (because shifting all of $x$ changes nothing) and one that attenuates its component along $\hat x$ (it removes that component exactly only when $\epsilon=0$).

**Formal version.** The parameter gradients are immediate from $y=\gamma\odot\hat x+\beta$:
$$d\gamma = \textstyle\sum_\text{rows} dy\odot\hat x,\qquad d\beta=\sum_\text{rows} dy,\qquad g := \partial L/\partial\hat x = dy\odot\gamma.$$
For $dx$, differentiate $\hat x_i=(x_i-\mu)/\sigma$. Using $\partial\mu/\partial x_j=1/d$ and
$$\frac{\partial\sigma}{\partial x_j}=\frac{1}{2\sigma}\cdot\frac{\partial v}{\partial x_j}=\frac{1}{2\sigma}\cdot\frac{2(x_j-\mu)}{d}=\frac{\hat x_j}{d},$$
we get
$$\frac{\partial\hat x_i}{\partial x_j}=\frac{\delta_{ij}-\tfrac1d}{\sigma}-\frac{x_i-\mu}{\sigma^2}\cdot\frac{\hat x_j}{d}=\frac1\sigma\Big(\delta_{ij}-\tfrac1d-\tfrac1d\hat x_i\hat x_j\Big),$$
which is the Jacobian $\frac1\sigma(I-\frac1d\mathbf 1\mathbf 1^\top-\frac1d\hat x^\top\hat x)$ of Chapter 8.10. Multiplying by $g$ (the vector–Jacobian product, $dx_j=\sum_i g_i\,\partial\hat x_i/\partial x_j$):

$$\boxed{\;dx=\frac1\sigma\Big(g-\operatorname{mean}(g)-\hat x\odot\operatorname{mean}(g\odot\hat x)\Big)\;}$$

where the means are over the $d$ entries of the row. Two sanity properties follow: $\sum_j dx_j=0$ (the gradient has no mean component) and $dx\cdot\hat x=(\epsilon/\sigma^3)(g\cdot\hat x)$, which is zero only at $\epsilon=0$ or for an orthogonal incoming gradient. For $x=[-1,1]$, $g=x$ and $\epsilon=1$, this dot product is $0.5$, not zero; a constant or zero input has $\hat x=0$ and a finite Jacobian when $\epsilon>0$.

**Worked example.** Chapter 3's vector $x=[2,4,4,4,5,5,7,9]$: $\mu=5$, $\sigma=2$, $\hat x=[-1.5,-0.5,-0.5,-0.5,0,0,1,2]$. Take $\gamma=\mathbf 1$, $\beta=0$ and an upstream gradient $dy=[1,0,0,0,0,0,0,0]$. Then $g=dy$, $\operatorname{mean}(g)=1/8=0.125$, $\operatorname{mean}(g\odot\hat x)=-1.5/8=-0.1875$, and
$$dx_1=\tfrac12\big(1-0.125-(-1.5)(-0.1875)\big)=\tfrac12\cdot0.59375=0.2969,\qquad dx_2=\tfrac12\big(0-0.125-(-0.5)(-0.1875)\big)=-0.1094.$$
The chapter's `LayerNorm` class gives this when you call it on these inputs (the demo does not print it; $\epsilon=10^{-5}$ changes the fourth decimal of nothing here):
```
dgamma= [-1.5  0.  0.  0.  0.  0.  0.  0. ]   dbeta= [1. 0. 0. 0. 0. 0. 0. 0.]
dx= [ 0.2969 -0.1094 -0.1094 -0.1094 -0.0625 -0.0625  0.0312  0.125 ]   sum(dx)= -2.8e-17
```
Note how a gradient on **one** coordinate spreads to all eight: that is the mean/variance coupling.

```python
def backward(self, dy):
    xhat, rstd = self.xhat, self.rstd                       # cached in forward
    self.grads["gamma"] += (dy * xhat).reshape(-1, D).sum(axis=0)
    self.grads["beta"]  += dy.reshape(-1, D).sum(axis=0)
    g = dy * self.params["gamma"]
    return rstd * (g - g.mean(-1, keepdims=True) - xhat * (g * xhat).mean(-1, keepdims=True))
```

---

## 15.6 Softmax: the row-wise vector–Jacobian product

**Forward.** $p=\operatorname{softmax}(s)$ along the last axis, computed with the max subtracted (Chapter 2.9's shift invariance; it changes nothing mathematically and avoids overflow). Cache $p$.

**Backward.** Chapter 8.3 derived $J=\operatorname{diag}(p)-pp^\top$ and the VJP
$$ds = p\odot\big(g-(g\cdot p)\big),\qquad g=\partial L/\partial p.$$
In code: `p * (dp - (dp * p).sum(-1, keepdims=True))`. One multiply and one dot product per row; the $n\times n$ Jacobian is never built.

**Worked example.** $p=[0.659,0.242,0.099]$ (Chapter 2) and $g=[1,0,0]$: $g\cdot p=0.659$, so $ds=p\odot(g-0.659)=[0.2247,-0.1595,-0.0652]$. That is the first column of the Jacobian printed in Chapter 8.3 ($[0.225,-0.160,-0.065]$), as it must be: $g=e_1$ picks out one column of $J^\top$. The entries sum to zero, always: a softmax row cannot be pushed "up" overall.

---

## 15.7 Scaled dot-product attention with a causal mask, and the worked example

### Forward
$$S=\frac{QK^\top}{\sqrt{d_k}},\qquad S_{ij}\leftarrow-\infty\ \text{where masked},\qquad A=\operatorname{softmax}_\text{row}(S),\qquad O=AV.$$
Shapes $(B,H,T,D_k)$ for $Q,K,V$, $(B,H,T,T)$ for $S$ and $A$. The causal mask is `np.tril(ones(T,T))`: query $i$ may look at key $j$ only if $j\le i$ (Chapter 6.5). Cache $Q,K,V$ and $A$.

### Backward
The five formulas of Chapter 8.5, in order, with the matrix rules:

| step | formula | shape | why |
|---|---|---|---|
| 1 | $dV = A^\top dO$ | $(T,D_v)$ | $O=AV$ is "$Y=XW$" with $X=A$, $W=V$ |
| 2 | $dA = dO\,V^\top$ | $(T,T)$ | same product, other factor |
| 3 | $dS = A\odot\big(dA-\operatorname{rowsum}(dA\odot A)\big)$ | $(T,T)$ | softmax VJP, §15.6, per row |
| 4 | $dQ = dS\,K/\sqrt{d_k}$ | $(T,D_k)$ | $S=QK^\top/\sqrt{d_k}$ with $X=Q$, $W=K^\top$ |
| 5 | $dK = dS^\top Q/\sqrt{d_k}$ | $(T,D_k)$ | $S^\top=KQ^\top/\sqrt{d_k}$ with $X=K$, $W=Q^\top$ |

**The mask's effect on gradients.** A masked score was set to $-\infty$, so $A_{ij}=0$ there. Step 3 multiplies by $A$, so $dS_{ij}=0$ at every masked entry: **no gradient flows through a forbidden look**. You do not need to re-apply the mask in backward; the zeros in $A$ do it. (You do need the forward mask to be exactly $-\infty$ or a number large enough that $\exp$ underflows to exactly 0. With `-1e9` in float64 it does.) Note that $dA_{ij}$ is **not** zero at masked entries; it is simply ignored. The test `test_causal_mask_blocks_gradient_flow` checks that keys and values "in the future" of a query receive no gradient from it.

```python
def backward(self, dO):                              # dO (B, H, T, Dv)
    Q, K, V, A = self.Q, self.K, self.V, self.A
    dV = A.swapaxes(-1, -2) @ dO                     # A^T dO
    dA = dO @ V.swapaxes(-1, -2)                     # dO V^T
    dS = self.softmax.backward(dA)                   # A * (dA - rowsum(dA * A)); 0 where masked
    dQ = dS @ K / math.sqrt(dk)
    dK = dS.swapaxes(-1, -2) @ Q / math.sqrt(dk)
    return dQ, dK, dV
```

### The worked example: one head, 3 tokens, $d_k=2$

We reuse Chapter 6.3's projected matrices, with $d_O=\mathbf 1$ (every output entry pushed up by 1):
$$Q=\begin{bmatrix}2&0\\0&1\\1&1\end{bmatrix},\quad K=\begin{bmatrix}0&1\\2&0\\1&1\end{bmatrix},\quad V=\begin{bmatrix}1&0\\0&2\\1&1\end{bmatrix},\quad dO=\begin{bmatrix}1&1\\1&1\\1&1\end{bmatrix}.$$
Forward (Chapter 6.3 already did it): $A=\begin{bmatrix}0.0454&0.7679&0.1867\\0.4011&0.1978&0.4011\\0.1978&0.4011&0.4011\end{bmatrix}$, $O=\begin{bmatrix}0.2321&1.7225\\0.8022&0.7967\\0.5989&1.2033\end{bmatrix}$.

Backward, as printed by `worked_example()` (follow each with a pencil):

**Step 1, $dV=A^\top dO$.** Each row of $dO$ is $[1,1]$, so $dV_j = (\sum_i A_{ij})\,[1,1]$: the **column sums** of $A$, $[0.6443, 1.3668, 0.9889]$. Token 2's value gets the biggest gradient because it received the most attention.
```
dV = [[0.6443 0.6443]
      [1.3668 1.3668]
      [0.9889 0.9889]]
```

**Step 2, $dA=dO\,V^\top$.** $dA_{ij}=\sum_k dO_{ik}V_{jk}=\sum_k V_{jk}$: the **row sums** of $V$, $[1,2,2]$, repeated in every row.
```
dA = [[1. 2. 2.]
      [1. 2. 2.]
      [1. 2. 2.]]
```

**Step 3, $dS=A\odot(dA-\operatorname{rowsum}(dA\odot A))$.** Row 1: $\operatorname{rowsum}=1(0.0454)+2(0.7679)+2(0.1867)=1.9546$ (the rows give $[1.9546, 1.5989, 1.8022]$). Then $dS_{11}=0.0454(1-1.9546)=-0.0433$, $dS_{12}=0.7679(2-1.9546)=0.0349$, $dS_{13}=0.1867(0.0454)=0.0085$.
```
dS = [[-0.0433  0.0349  0.0085]
      [-0.2402  0.0793  0.1609]
      [-0.1587  0.0793  0.0793]]
```
Every row sums to 0. Interpretation of row 1: the loss wants more of value 2 and 3 (worth 2 each) and less of value 1 (worth 1), relative to the current average 1.9546.

**Step 4, $dQ=dS\,K/\sqrt2$.** Row 1: $[-0.0433,0.0349,0.0085]\,K=[0.0782,-0.0349]$, divided by $1.4142$: $[0.0553,-0.0246]$.
```
dQ = [[ 0.0553 -0.0246]
      [ 0.226  -0.0561]
      [ 0.1683 -0.0561]]
```

**Step 5, $dK=dS^\top Q/\sqrt2$.** Row 1 of $dK$ uses **column** 1 of $dS$: $[-0.0433,-0.2402,-0.1587]\,Q=[-0.2453,-0.3989]$, divided by $1.4142$: $[-0.1735,-0.2821]$.
```
dK = [[-0.1735 -0.2821]
      [ 0.1054  0.1122]
      [ 0.0681  0.1699]]
```

**Same example with a causal mask.** Row 1 of $A$ becomes $[1,0,0]$ (token 1 can only see itself); row 2 is $\operatorname{softmax}([0.707,0])=[0.6698,0.3302,0]$. The printed gradients:
```
dS = [[ 0.      0.      0.    ]        dQ = [[ 0.      0.    ]        dV = [[1.8675 1.8675]
      [-0.2212  0.2212  0.    ]              [ 0.3128 -0.1564]              [0.7314 0.7314]
      [-0.1587  0.0793  0.0793]]             [ 0.1683 -0.0561]]             [0.4011 0.4011]]
```
Row 1 of $dS$ and $dQ$ is all zero: a row whose softmax is the constant $[1,0,0]$ has no slope at all (that is softmax saturation, Chapter 8.3, in its most extreme form). The masked entries $dS_{12},dS_{13},dS_{23}$ are exactly 0. $dV_3=[0.4011,0.4011]$ is small because only token 3 can see token 3. These numbers are checked by `test_worked_example_numbers`.

---

## 15.8 Multi-head split/merge, residual connections, one block

### (h) Split and merge heads are index permutations

Chapter 8.8 showed that multi-head attention is a block-structured matrix. In code it is two reshapes:
```python
def split_heads(x, H):   # (B, T, D) -> (B, H, T, Dk)
    return x.reshape(B, T, H, D // H).transpose(0, 2, 1, 3)
def merge_heads(x):      # (B, H, T, Dk) -> (B, T, D)
    return x.transpose(0, 2, 1, 3).reshape(B, T, H * Dk)
```
Neither changes any value; each just moves entries to new positions. A permutation's Jacobian is a permutation matrix, whose transpose is its inverse. So **the backward of `split_heads` is `merge_heads`, and vice versa.** That is the whole derivation.

The multi-head module uses it, and shows rule 1 of §15.2 (gradients from several uses add):
```python
def backward(self, dy):                               # dy (B, T, D)
    dO = split_heads(self.wo.backward(dy), self.H)    # backward of merge = split
    dQ, dK, dV = self.attn.backward(dO)
    dx  = self.wq.backward(merge_heads(dQ))           # x fed three projections:
    dx += self.wk.backward(merge_heads(dK))           # three gradients flow back
    dx += self.wv.backward(merge_heads(dV))           # into x and add up
    return dx
```

### (i) Residual connection: the gradient sums over both branches

$y = x + f(x)$. **Simple version:** $x$ reaches $y$ by two routes, directly and through $f$. A change in $x$ changes $y$ through both, so the two effects add. **Formal version:** $\frac{\partial y}{\partial x}=I+\frac{\partial f}{\partial x}$ (Chapter 3.10b), hence
$$dx = dy + \Big(\frac{\partial f}{\partial x}\Big)^{\!\top}dy = dy + f.\text{backward}(dy).$$
The "$dy$" term is the gradient highway of Chapter 8.10: it reaches the input unchanged no matter what $f$ does.

### (k) One pre-LN block

Forward: $h=x+\text{Attn}(\text{LN}_1(x))$, $y=h+\text{FFN}(\text{LN}_2(h))$. Backward is the residual rule applied twice, innermost module first:
```python
def backward(self, dy):
    dh = dy + self.ln2.backward(self.ffn.backward(dy))     # y = h + FFN(LN2(h))
    return dh + self.ln1.backward(self.attn.backward(dh))  # h = x + Attn(LN1(x))
```
Read the first line right to left: `ffn.backward` turns $dy$ into $d(\text{LN}_2 h)$, `ln2.backward` turns that into the branch's contribution to $dh$, and `dy +` adds the highway.

---

## 15.9 Cross-entropy with an ignore index, and the whole model

### (j) Softmax + cross-entropy, averaged over counted tokens

Chapter 8.4 proved $\partial L/\partial\text{logits}=p-y$ for one position. With $N$ positions averaged, and some positions **ignored** (padding, or prefix tokens that we don't want to score; Chapter 10.2 uses `ignore_index=PAD` for the same reason):
$$L=\frac{1}{N_\text{counted}}\sum_{t\ \text{counted}}-\log p_{t,y_t},\qquad d\text{logits}_t=\begin{cases}(p_t-\text{onehot}(y_t))/N_\text{counted}& t\ \text{counted}\\ 0 & t\ \text{ignored.}\end{cases}$$

**Worked example.** Two positions, $V=3$, logits $[2,1,0]$ with target 0 and $[0,0,0]$ with target *ignore*. $p_1=[0.6652,0.2447,0.0900]$, $L=-\log0.6652=0.4076$ ($N_\text{counted}=1$), and
```
dlogits = [[-0.3348  0.2447  0.09  ]      (p - onehot(0)) / 1
           [ 0.      0.      0.    ]]     ignored position
```

```python
def backward(self, dloss=1.0):
    dL = self.p.copy()                                     # (N, V)
    dL[np.arange(N), self.safe_t] -= 1.0                   # p - onehot(target)
    dL *= self.counted[:, None] / self.n_counted           # zero ignored rows; average
    return (dloss * dL).reshape(self.shape)
```

### (l) The whole model

Forward is the chain of §15.1; backward is the same chain reversed:
```python
def backward(self, dlogits):
    if self.tie:                                      # logits = h E^T  (tied output, Chapter 7.3)
        dh = dlogits @ E                              # dX = dY W^T with W = E^T
        self.embed.grads["W"] += dlogits_flat.T @ h_flat   # 2nd contribution to dE (1st: the lookup)
    else:
        dh = self.head.backward(dlogits)
    dx = self.ln_f.backward(dh)
    for blk in reversed(self.blocks):
        dx = blk.backward(dx)
    dx = self.pe.backward(dx)
    self.embed.backward(dx)
```
With **tied** weights, $E$ is used twice (lookup at the bottom, projection at the top), so its gradient has two terms that add, which is rule 1 of §15.2 again. The gradient check below covers both the tied and untied model.

---

## 15.10 Gradient checking as a discipline

A gradient check compares your `backward` with the definition of a derivative. For every entry $\theta_i$ of an array:
$$\frac{\partial L}{\partial\theta_i}\approx\frac{L(\theta_i+\varepsilon)-L(\theta_i-\varepsilon)}{2\varepsilon}\qquad\text{(central difference)}.$$
Facts you should know before trusting one:

- **Central, not one-sided.** The one-sided $(L(\theta+\varepsilon)-L(\theta))/\varepsilon$ has error $O(\varepsilon)$; the central one has error $O(\varepsilon^2)$. With $\varepsilon=10^{-5}$ that is the difference between agreeing to 5 digits and to 10.
- **float64.** Roundoff in $L(\theta+\varepsilon)-L(\theta-\varepsilon)$ is about $\epsilon_\text{mach}|L|$, divided by $2\varepsilon$: in float64 ($\epsilon_\text{mach}\approx10^{-16}$, $|L|\approx3$) that is $\sim10^{-11}$; in float32 ($10^{-7}$) it would be $\sim10^{-2}$, useless. Every check in this chapter is float64 with $\varepsilon=10^{-5}$.
- **Relative error.** We report $\max_i |a_i-n_i|/(|a_i|+|n_i|)$ between the analytic $a$ and numeric $n$. Entries whose absolute error is below the float64 noise floor ($10^{-10}$) are counted as exact; otherwise an entry whose true gradient is **zero** (there is one in every Transformer, see below) would look 100 % wrong because $0$ vs $2\cdot10^{-11}$ has relative error 1.
- **Expected values.** A correct implementation gives $10^{-10}$ to $10^{-7}$. (The whole-model check below reaches $2\cdot10^{-7}$. That is truncation error, not a bug: growing $\varepsilon$ tenfold, to $10^{-4}$, grows it a hundredfold, to $2\cdot10^{-5}$, the $O(\varepsilon^2)$ signature. Shrinking $\varepsilon$ to $10^{-6}$ does not help, because roundoff then dominates. Its LayerNorm inputs start with $\sigma\approx0.1$, which makes the higher derivatives large.) We use $10^{-6}$ as the pass threshold in the tests. Anything above $10^{-4}$ is a bug, not noise.
- **Turn the output into a scalar.** `backward` needs an upstream gradient. For a module whose output $y$ is not a loss, use $L=\sum y\odot R$ for a fixed random $R$; then $\partial L/\partial y=R$, which is what you feed to `backward`.
- **Check small shapes.** The numeric gradient costs two forward passes per entry. Our checks use $B=2$, $T=4$, $D=8$, and the whole-model check still visits 1,240 parameters one by one.

Output of `gradient_check_all()` (section 1 of the demo):

```
=== 1. Gradient checks (float64, central differences, eps=1e-5) ===
  embedding dW                       max rel err 0.00e+00   max abs err 9.7e-12
  learned PE dW                      max rel err 0.00e+00   max abs err 9.8e-11
  learned PE dx                      max rel err 0.00e+00   max abs err 8.1e-11
  sinusoidal PE dx                   max rel err 7.34e-11   max abs err 1.6e-10
  linear dW                          max rel err 0.00e+00   max abs err 9.6e-11
  linear db                          max rel err 0.00e+00   max abs err 7.8e-11
  linear dx                          max rel err 0.00e+00   max abs err 6.6e-11
  relu dx                            max rel err 0.00e+00   max abs err 3.5e-11
  layernorm dgamma                   max rel err 0.00e+00   max abs err 6.1e-11
  layernorm dbeta                    max rel err 0.00e+00   max abs err 9.1e-11
  layernorm dx                       max rel err 1.86e-09   max abs err 1.7e-10
  softmax ds                         max rel err 0.00e+00   max abs err 1.7e-11
  attention dQ (causal)              max rel err 0.00e+00   max abs err 6.5e-11
  attention dK (causal)              max rel err 0.00e+00   max abs err 7.8e-11
  attention dV (causal)              max rel err 0.00e+00   max abs err 4.6e-11
  MHA dx                             max rel err 4.77e-10   max abs err 1.7e-10
  MHA dWq                            max rel err 1.64e-09   max abs err 1.8e-10
  MHA dWo                            max rel err 2.57e-11   max abs err 1.0e-10
  FFN dx                             max rel err 1.01e-09   max abs err 1.7e-10
  FFN dW1                            max rel err 8.46e-10   max abs err 1.9e-10
  block dx                           max rel err 1.43e-09   max abs err 2.6e-10
  block dgamma (ln1)                 max rel err 1.02e-10   max abs err 2.9e-10
  cross-entropy dlogits              max rel err 0.00e+00   max abs err 3.2e-11
  whole model (untied), all params   max rel err 1.94e-07   (1240 parameters checked one by one)
  whole model (tied), all params     max rel err 1.71e-08   (1184 parameters checked one by one)
```
A relative error of `0.00e+00` means every entry agreed within the $10^{-10}$ noise floor; the absolute column shows the actual $10^{-11}$–$10^{-10}$ disagreement, which is the roundoff level computed above.

### What bugs look like

The demo deliberately breaks `dK` of attention four ways and checks each (section 3 of the output):

```
  correct dK                         max rel err 0.00e+00   max abs err 8.9e-11
  wrong transpose: dK = dS Q (not dS^T Q) max rel err 1.00e+00   max abs err 5.2e-01
  forgot 1/sqrt(dk) in dK            max rel err 2.68e-01   max abs err 3.8e-01
  forgot softmax VJP: dS = A * dA    max rel err 1.00e+00   max abs err 2.7e+00
  forgot mask in forward             max rel err 1.00e+00   max abs err 8.9e-01
```

| symptom | typical cause |
|---|---|
| error $\approx1$ (the two gradients have nothing to do with each other) | wrong transpose, wrong operand order, missing softmax VJP, mask missing in one pass |
| error is a clean constant like $0.268$ | a missing scalar factor: here $d_k=3$, the buggy gradient is $\sqrt3$ times too big, and $\frac{\sqrt3-1}{\sqrt3+1}=0.268$ |
| error $\approx1$ only in some rows/entries | a mask or an ignore index applied in one pass but not the other; a repeated-index bug (`+=` instead of `np.add.at`) |
| error $10^{-4}$–$10^{-2}$ | float32 somewhere, $\varepsilon$ too large, a ReLU input within $\varepsilon$ of 0 |
| error large only for one parameter of the model | that module's `backward` is wrong, or its gradient was never zeroed/accumulated |

The "forgot mask" row deserves a comment. One might expect the error to appear only at masked entries; it appears in every row that contains a masked entry, because removing the mask changes the softmax normalisation of the **whole row**.

These four rows are the first half of the answer to the 🧠 question (what evidence earns trust in a handwritten backward pass?). A check earns trust only if it can fail. Here every deliberate bug moves the error from about $10^{-10}$ to a relative error of $0.268$ or more, so a pass is informative. This table rules out "the checker accepts anything". It does not yet rule out a bug that the numerical check shares with your code, for example a wrong forward pass. That needs an independent implementation (§15.12).

**A zero gradient that is correct.** While checking the whole model, one parameter stood out: the bias of the key projection, `attn.wk.b`, has an analytic gradient of $10^{-18}$ to $10^{-17}$ and a numeric one of at most $1\cdot10^{-11}$. Both are zero up to noise, and they should be: a bias $\mathbf b$ on every key adds $q_i\cdot\mathbf b$ to every score in row $i$, and softmax is shift-invariant (Chapter 2.9), so the loss cannot depend on it. The key bias is a parameter the model can never learn anything about. (Some implementations drop it, for example [Whisper](https://github.com/openai/whisper/blob/main/whisper/model.py), whose key projection has `bias=False`; `test_key_bias_gradient_is_zero` checks the fact.) The query bias does matter, because it shifts scores by $\mathbf b\cdot k_j$, which differs per column.

---

## 15.11 Training with your own backprop

**Task: digit reversal in a decoder-only format** (Chapter 9 solved it with an encoder–decoder). A sequence is `d1 … dn | dn … d1` with $n\in\{3,4,5\}$ digits and `|` = SEP (id 10). The model sees the sequence shifted right by one (Chapter 7.6) and predicts the next token at every position. Two kinds of positions are **ignored** in the loss (target set to PAD = 11, the ignore index): the prefix targets `d2 … dn |`, which are random and unpredictable, and the right padding that makes all sequences the same length $T=10$. Causal attention makes right padding harmless: a padded position can only be looked at by later padded positions, which are ignored.

Example from `make_example([3, 9, 4])`: input `3 9 4 | 4 9 3 P P P`, targets `P P P 4 9 3 P P P P` (P = ignored).

**Model:** $D=64$, $H=4$, $L=2$ pre-LN blocks, $d_\text{ff}=128$, learned positional encoding (an 11-row table, `T_MAX = 2·5+1`, the length of the longest full sequence `d1…d5 | r5…r1`; the shifted model input uses its first 10 rows), untied output: 69,312 parameters. **Optimizer:** Adam with Chapter 10.4's formulas, $\beta_1=0.9,\ \beta_2=0.98,\ \epsilon=10^{-9}$, written in NumPy:

```python
for n, p, g in model.named_parameters():
    self.m[n] = self.b1 * self.m[n] + (1 - self.b1) * g
    self.v[n] = self.b2 * self.v[n] + (1 - self.b2) * g * g
    m_hat = self.m[n] / (1 - self.b1 ** self.t)
    v_hat = self.v[n] / (1 - self.b2 ** self.t)
    p -= lr * m_hat / (np.sqrt(v_hat) + self.eps)
```
(`test_adam_matches_torch_adam_one_step` confirms this equals `torch.optim.Adam` to $10^{-12}$.) Learning rate $2\cdot10^{-3}$ with a 100-step linear warmup, batch 64, 600 steps, seed 0. The 300 held-out test sequences are excluded from every training batch. **Success criterion:** exact-match of the greedily decoded reversal on the held-out set (the model generates the $n$ output digits one at a time from the prefix `d1 … dn |`).

The training step is the loop of Chapter 3.7, with our own `backward` in the middle:
```python
loss = loss_fn.forward(model.forward(x), y)   # forward
model.zero_grad()
model.backward(loss_fn.backward())            # backward: ours, not autograd's
opt.step(lr=lr * min(1.0, step / warmup))     # update
```

Output (section 4 of the demo, 6 s on 4 CPU threads):

```
=== 4. Train on digit reversal with hand-written backprop + NumPy Adam ===
  model: d=64 H=4 layers=2 d_ff=128  params=69312
  step     1  loss 2.8862  held-out exact match 0.000  (0s)
  step   100  loss 0.2631  held-out exact match 0.607  (1s)
  step   200  loss 0.0019  held-out exact match 1.000  (2s)
  step   300  loss 0.0006  held-out exact match 1.000  (3s)
  step   400  loss 0.0002  held-out exact match 1.000  (4s)
  step   500  loss 0.0001  held-out exact match 1.000  (5s)
  step   600  loss 0.0000  held-out exact match 1.000  (6s)
  final held-out exact match: 1.000
  loss every 50 steps: 2.886 0.847 0.261 0.006 0.002 0.001 0.001 0.000 0.000 0.000 0.000 0.000
```

![loss curve](figures/numpy_backprop_loss.png)

The initial loss $2.886$ is $\ln 12 = 2.485$ plus a little, as expected for 12 classes at random. By step 200 every held-out sequence is reversed exactly (300/300). The model, the optimizer and every gradient were computed by code you can read in full.

---

## 15.12 The proof: our gradients equal PyTorch autograd's

`torch_reference()` rebuilds the same computation in PyTorch from the same weight arrays (copied into `torch.tensor(..., requires_grad=True)`), runs one forward pass and `loss.backward()`, and returns every parameter's gradient. Then we compare, parameter by parameter, for a freshly initialised $D=64$ model and one batch of 8 sequences (section 5 of the demo):

```
=== 5. Cross-check our gradients against PyTorch autograd (fresh model, d=64) ===
  loss  ours 2.985801449946   torch 2.985801449946   |diff| 4.4e-16
  parameter                max |ours - torch|  max |torch|
  embed.W                             3.6e-16    6.011e-01
  pe.W                                4.2e-16    4.576e-01
  blocks.0.ln1.gamma                  8.3e-17    1.399e-01
  blocks.0.ln1.beta                   1.1e-16    2.254e-01
  blocks.0.attn.wq.W                  7.6e-17    7.309e-02
  blocks.0.attn.wq.b                  4.2e-17    4.719e-02
  blocks.0.attn.wk.W                  9.4e-17    8.597e-02
  blocks.0.attn.wk.b                  1.0e-17    1.328e-17
  blocks.0.attn.wv.W                  1.2e-16    1.515e-01
  blocks.0.attn.wv.b                  8.3e-17    1.504e-01
  blocks.0.attn.wo.W                  1.5e-16    1.690e-01
  blocks.0.attn.wo.b                  1.7e-16    1.690e-01
  blocks.0.ln2.gamma                  4.9e-17    4.553e-02
  blocks.0.ln2.beta                   4.5e-17    7.262e-02
  blocks.0.ffn.w1.W                   1.2e-16    1.134e-01
  blocks.0.ffn.w1.b                   3.5e-17    6.680e-02
  blocks.0.ffn.w2.W                   1.7e-16    1.783e-01
  blocks.0.ffn.w2.b                   6.2e-17    1.041e-01
  blocks.1.ln1.gamma                  5.6e-17    7.271e-02
  blocks.1.ln1.beta                   5.6e-17    8.051e-02
  blocks.1.attn.wq.W                  5.6e-17    4.028e-02
  blocks.1.attn.wq.b                  2.8e-17    1.875e-02
  blocks.1.attn.wk.W                  7.3e-17    3.518e-02
  blocks.1.attn.wk.b                  6.1e-18    6.288e-18
  blocks.1.attn.wv.W                  1.1e-16    1.550e-01
  blocks.1.attn.wv.b                  5.6e-17    8.830e-02
  blocks.1.attn.wo.W                  5.6e-17    1.168e-01
  blocks.1.attn.wo.b                  2.8e-17    6.753e-02
  blocks.1.ln2.gamma                  3.1e-17    4.040e-02
  blocks.1.ln2.beta                   2.1e-17    3.505e-02
  blocks.1.ffn.w1.W                   4.9e-17    8.977e-02
  blocks.1.ffn.w1.b                   1.2e-17    3.920e-02
  blocks.1.ffn.w2.W                   8.3e-17    1.172e-01
  blocks.1.ffn.w2.b                   1.7e-17    5.947e-02
  ln_f.gamma                          5.6e-17    8.787e-02
  ln_f.beta                           2.8e-17    7.986e-02
  head.W                              1.7e-16    3.291e-01
  worst absolute difference over all parameters: 4.2e-16
```

The gradients are $O(10^{-1})$ and agree with autograd to $4\cdot10^{-16}$, which is float64 roundoff: the two implementations are computing the same numbers. In research terms, this table is the second half of the evidence. The question was whether a handwritten backward can be trusted. The measurement is agreement with a separately written computation, at roundoff level, for every parameter. It rules out a missing tied-weight or residual contribution in this configuration. It is one model, one seed and one batch, and it has no control showing that this comparison would catch a wrong gradient. The 🔬 Do block adds both: more seeds, tied and untied weights, and a deliberately doubled gradient that must fail. (`attn.wk.b` is $10^{-17}$ in **both**, the zero gradient of §15.10.) `test_full_model_matches_pytorch_autograd` repeats this for the tied/sinusoidal variant and asserts agreement below $10^{-12}$, far inside the $10^{-6}$ the chapter promised.

---

## 15.13 What you learned that autograd hides

### Memory: which caches are needed, and why attention is $O(n^2)$

Count the arrays one block keeps between forward and backward (measured on the training model, $D=64$, $d_\text{ff}=128$, $H=4$, $T=10$, by walking the module tree; shared arrays counted once):

| cached by | what | entries per token |
|---|---|---|
| LN1 | $\hat x$, $1/\sigma$ | $64+1$ |
| Q/K/V projections | their common input $\text{LN}_1(x)$ | $64$ |
| attention | $Q,K,V$ | $3\times64$ |
| attention (softmax) | $A$ | $H\cdot T=40$ |
| output projection | merged $O$ | $64$ |
| LN2 | $\hat x$, $1/\sigma$ | $64+1$ |
| FFN | input, ReLU mask, hidden | $64+128+128$ |
| **total** | | **810**, of which $A$ is 40 |

Everything except $A$ is a fixed multiple of $D$ per token ($\approx12D$ here). $A$ costs $H\cdot T$ per token, i.e. $H\,T^2$ per sequence per layer, which is Chapter 8.13's $O(hn^2)$ memory. At $T=10$ it is 5 % of the block's cache; at $T=1{,}024$ it is $4{,}096$ per token against $770$ for everything else; at $T=8{,}192$ it is $32{,}768$, i.e. 98 % of the memory. FlashAttention (Chapter 12.8) deletes this row of the table: it never stores $A$, and in the backward pass recomputes it tile by tile from $Q$ and $K$ (plus one saved number per row, the softmax normaliser). You now know exactly which array it is avoiding and which formula (step 3 of §15.7) it must recompute.

### Compute: backward ≈ 2× forward

Count matrix multiplications per block. Forward: 4 projections + 2 in attention ($QK^\top$, $AV$) + 2 in the FFN = **8**. Backward: every $Y=XW$ costs two ($dX=dY W^\top$ and $dW=X^\top dY$), so $6\times2=12$, plus 4 in attention ($dV$, $dA$, $dQ$, $dK$) = **16**. Exactly twice. Measured wall-clock ratios on this CPU (4 threads, $L=2$, $T=10$) were 1.42 ($B=64$, $D=64$), 1.79 ($B=256$, $D=128$) and 1.51 ($B=256$, $D=256$) (unverified: no script in `code/` reproduces these timings; a review rerun on this x86 workstation, with $d_\text{ff}=2D$, gave 1.68, 1.96 and 1.70, so treat the exact values as machine-dependent): below 2 because the element-wise work (softmax, LayerNorm, ReLU, the loss) is not doubled and because small matmuls are dominated by overhead. This 1 : 2 split is where Chapter 8.14's rule $C\approx6ND$ (forward $2ND$, backward $4ND$) comes from.

### Where gradients vanish or explode

Each is a line of code you have now written:

- **Softmax saturation** (Chapter 8.3). $dS = A\odot(dA-\operatorname{rowsum}(dA\odot A))$. If a row of $A$ is one-hot at column $j^*$, the rowsum is $dA_{ij^*}$, so the bracket is $dA_{ij}-dA_{ij^*}$, which is 0 at the winner, and $A_{ij}=0$ everywhere else, so the whole row of $dS$ is 0: the attention pattern stops learning. The causal worked example showed it in row 1. The $1/\sqrt{d_k}$ scaling (Chapter 8.2) exists to keep scores away from this regime.
- **LayerNorm scaling** (Chapter 8.10). $dx=\frac1\sigma(\dots)$. Inputs with a large standard deviation get their gradients divided by $\sigma$; small-$\sigma$ inputs get them amplified. LayerNorm also projects out the mean direction exactly and shrinks the $\hat x$ direction by the factor $\epsilon/\sigma^2$ (§15.5), so two directions of every gradient are discarded, the second up to that tiny factor, at every LayerNorm.
- **The residual highway** (Chapter 8.10). $dx=dy+\dots$ in every block. Whatever attention and the FFN do to the gradient, a copy of $dy$ passes straight through. With pre-LN, once past the final LayerNorm `ln_f`, the loss reaches the embedding through $L$ additions and nothing else; this is why 96-layer models train. With post-LN, each block's `backward` would start with `ln.backward`, putting a $1/\sigma$ factor on the highway, which is the warmup story of Chapter 7.12.
- **Masks are zeros in $A$**, so a position that nobody may attend to receives gradient only through its own residual path. Padding at the end of a causal sequence gets no learning signal from real tokens at all, which is why ignoring it in the loss loses nothing.

### Run it

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/09_transformer_numpy_backprop.py
OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/test_numpy_backprop.py -q
```

How to run the tests, on a laptop or on the Spark under the GPU lock: [`code/README.md`](../code/README.md).

```
34 passed in 3.19s
```

**Challenges.** (1) Add dropout (Chapter 3.9): cache the mask, multiply by it in backward. (2) Replace ReLU by GELU and derive its slope. (3) Add a padding mask for left-padded batches and verify with a gradient check that padded keys get zero $dK$. (4) Implement the backward of RMSNorm (Chapter 12.4) from the LayerNorm derivation by deleting the mean terms. (5) Write a FlashAttention-style backward that recomputes $A$ from the cached $Q,K$ and a cached per-row normaliser instead of storing $A$, and check it against §15.7.

---

### 🔬 Do: an experiment, end to end

**Research move: a replication across seeds and configurations, with a negative control and a tolerance fixed before running.** The tolerance is $10^{-12}$. A correct backward must pass it and a deliberately wrong one must fail it. If the wrong one passes, the test is broken, whatever the correct rows say.

**Hypothesis:** the complete NumPy backward matches a separate PyTorch autograd computation of the same model within $10^{-12}$, and the comparison rejects a gradient that is off by a factor of two. **Prediction:** the power of ten you wrote in 🧠, and your yes/no on whether the doubled gradient would pass.

**Design.** Reuse `DecoderOnlyTransformer`, `compare_with_torch` and `torch_reference` from `code/09_transformer_numpy_backprop.py`. Use width 16, four heads, two layers, FFN width 32, learned positions and float64; compare tied and untied weights under seeds 0, 1 and 2. Each reference receives identical arrays and targets. As a control, a second small batch (two sequences, given identically to both implementations) has each of our analytic gradients deliberately doubled before comparison. No parameters are trained.

**Metrics:** worst absolute parameter-gradient difference (`grad_max_error`), loss difference, the key-bias gradient magnitude, and the doubled-gradient difference. **Error bar and variance source:** six arms (three seeds × tied/untied); report the range of `grad_max_error` over all six, and the range of the control. The seeds change the weights and the batch, so the range shows how much the agreement depends on the particular numbers.

**[run here]** on your CPU (under a second; float64 audits are CPU work, and the Spark adds nothing). The author's reference is committed in `runs/research/reference/ch15/`, so your run goes to `mine/`:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch15_gradient_audit.py --out work/chapters/ch15/mine
```

Results table template: fill one row per arm; preserve every seed and failure.

| seed | tied | loss_abs_error | grad_max_error | key_bias_max | doubled_grad_error |
| --- | --- | --- | --- | --- | --- |
| ____ | ____ | ____ | ____ | ____ | ____ |

Reference output **[run here]** on the x86 workstation (author's raw and full-precision values: `runs/research/reference/ch15/raw.txt` and `results.json`):

```text
[run here] x86 CPU; OMP_NUM_THREADS=4; ch15; smoke=False
seed | tied | loss_abs_error | grad_max_error | key_bias_max | doubled_grad_error
0 | False | 0 | 4.996e-16 | 6.65853e-18 | 0.825383
0 | True | 0 | 9.02056e-17 | 1.95156e-18 | 0.282793
1 | False | 0 | 8.25728e-16 | 1.45419e-17 | 1.4821
1 | True | 4.44089e-16 | 4.54498e-16 | 6.93889e-18 | 0.813849
2 | False | 4.44089e-16 | 4.57967e-16 | 1.32273e-17 | 0.818854
2 | True | 0 | 2.60209e-16 | 2.84603e-18 | 0.503945
```

Your rows should match these to the printed digits; a difference means your library versions differ, so check `environment.json` first. Why can a large relative error on a nearly zero key-bias gradient be misleading? Does agreement between implementations rule out a shared conceptual mistake?

**What would change your mind:** any correct-gradient error above $10^{-12}$ refutes the implementation claim for that arm. Any doubled-gradient error below $10^{-3}$ refutes the *test*: the check could not tell right from wrong, and none of the six passes would count as evidence. **What this does not show:** agreement for other widths, float32, or inputs the seeds did not produce; and it cannot catch a mistake that both implementations share (for example, the same wrong forward pass). Central finite differences on selected coordinates (§15.10) are the independent third check.

### 🛠 Build: the artefact

Keep a tied/untied gradient audit with the deliberately failing mutation and a note about near-zero gradients in `work/chapters/ch15/mine/`. The driver saved `raw.txt`, `results.json` and `environment.json` there. Add `results.md` (your table, the two ranges, and a paragraph on why `key_bias_max` is near zero, citing §15.10) and `abstract.md`. Compare with the author's `runs/research/reference/ch15/results.md`; do not copy it. Your log stays at `work/chapters/ch15/log.md`.

**Done when** this prints `ok` (it fails on a fresh clone, and passes only after your own run, write-up and scored log):

```bash
d=work/chapters/ch15; test -f $d/mine/results.json && grep -q '"smoke": false' $d/mine/environment.json \
  && .venv/bin/python -c "import json;r=json.load(open('$d/mine/results.json'));assert len(r)==6 and all(x['grad_max_error']<1e-12 and x['doubled_grad_error']>1e-3 for x in r)" \
  && grep -Eqi 'near.zero|key.bias' $d/mine/results.md \
  && test "$(wc -w < $d/mine/abstract.md)" -ge 120 && ! cmp -s $d/mine/abstract.md runs/research/reference/ch15/abstract.md \
  && grep -Eqi '^Prediction score[^:]*: *(hit|near|miss)' $d/log.md && echo ok
```

### 🗣 Speak: explain it out loud

Record a two-minute explanation of **your** audit, filling this skeleton: **claim**: the full handwritten backward agreed with autograd across the tested configurations. **Why**: every shared-parameter and residual contribution must accumulate for the comparison to pass. **Evidence**: your worst `grad_max_error` across six arms, next to your doubled-control range. **Caveat**: two implementations of the same derivation can share a bug; finite differences are the third check.

**Whiteboard task:** trace both contributions to a tied embedding's gradient, then mark where an omitted contribution would appear in a parameter-wise audit. Redraw it from memory tomorrow and next week; it joins the chapter's Check-yourself cards in the Anki export.

**Write your own 150-word abstract** (130–170 words) in `work/chapters/ch15/mine/abstract.md` from your rows. The author's model below (also `runs/research/reference/ch15/abstract.md`) shows the structure; the done-when refuses a byte copy.

We audited the tutorial’s handwritten NumPy Transformer backward against its PyTorch reference on CPU in float64. The model used width 16, four heads, two layers and learned positional embeddings. Across tied and untied configurations under three seeds, the largest parameter-gradient discrepancy was 8.25728e-16, below the 1e-12 tolerance fixed before running. Key-projection bias gradients remained near zero. A separate matched-batch control doubled the analytic gradients and produced discrepancies from 0.282793 to 1.4821, demonstrating sensitivity to an incorrect backward result. These measurements support implementation agreement over the tested parameter paths and inputs. They do not prove agreement for every configuration, establish training performance, or exclude a conceptual error shared by both implementations. The near-zero bias gradients also illustrate why absolute error is needed alongside relative error. A subsequent audit should compare selected tied-weight and normalization coordinates against central finite differences, retaining a deliberately corrupted control, including repeated token IDs and reporting the perturbation-size dependence explicitly.

Research discussion:

- “Why not accept a decreasing training loss as a gradient check?” *Wrong gradients may still descend on easy data; a matched derivative reference makes a sharper prediction.*
- “What if two implementations share the same omission?” *Use finite differences on the forward scalar objective to obtain evidence independent of either backward implementation.*

**The senior-researcher follow-up question:** “Why $10^{-12}$? What tolerance would you use for a float32 or bf16 version of this audit, and how would you choose it before running?” *A good answer places the threshold between the roundoff floor (float64 machine epsilon, about $10^{-16}$, grown by depth and gradient scale) and the smallest error a real bug produces (here the doubled control is at least 0.28). It notes that float32's epsilon is about $10^{-7}$, so the tolerance must rise by many orders of magnitude and be relative, with near-zero entries handled separately (Chapter 40).*

### 📓 Act: the researcher's log

Copy [the research-log template](../code/research/research_log_template.md) to `work/chapters/ch15/log.md`. Fill **date/timezone; question; prediction before running; setup** (source hashes, controls and budget); **result** (all arms and raw paths); **interpretation; surprise; prediction score; decision; next** (one discriminating experiment, a minutes-scale cost ceiling and a stopping rule). Do not replace an incorrect prediction after seeing the output.

**Score the prediction** you wrote in 🧠 against your worst `grad_max_error` and your doubled-control rows. Keep the template's `Prediction score` line and start the answer with one word: **hit** if your power of ten was within one order of magnitude of your worst error *and* you said the doubled gradient would fail; **near** if you got the doubled control right but your power of ten was further off (a common near: predicting $10^{-8}$ from finite-difference habits); **miss** if you expected the doubled gradient to pass, or expected the correct comparison to fail $10^{-12}$. Add one sentence on why.

Open questions (real ones; the chapter does not settle them):

- [How should low-precision error tolerances change?](40_numerics_and_mixed_precision.md)
- [Which memory can backward recompute instead of retaining?](../paper/explainers/chen_activation_checkpointing_1604.06174.md)
- [Does LayerNorm's coupling of every coordinate make some bugs invisible to a per-parameter maximum?](../paper/explainers/ba_layer_normalization_1607.06450.md)

**Submit for critique:** render the fixed prompt with your files, then paste it into Claude or Codex with [the rubric](../code/research/rubric.md):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md LOG_ENTRY=work/chapters/ch15/log.md ABSTRACT=work/chapters/ch15/mine/abstract.md RESULTS=work/chapters/ch15/mine/results.md RAW=work/chapters/ch15/mine/raw.txt > work/chapters/ch15/critique_prompt.txt
```

Ask for scores on claim precision, design validity, evidence, communication and next step ([critique_prompt.md](../code/research/critique_prompt.md) explains the protocol). Save the exact critique and your three-line response (agree / disagree with evidence / next step) in the log, then make the highest-leverage revision. At the monthly [mentor review](../MENTOR.md), use this artefact as evidence for your five-skill self-score.

## ✅ Check yourself

1. Why does `Embedding.backward` use `np.add.at` instead of `dE[ids] += dout`? *(Repeated ids: the gradient of row $v$ is the sum over every position holding $v$; fancy-index `+=` keeps only the last write.)*
2. Derive $d\gamma$ for LayerNorm. *($y_i=\gamma_i\hat x_i+\beta_i$, so $\partial L/\partial\gamma_i=\sum_\text{rows}dy_i\hat x_i$, the per-column sum of $dy\odot\hat x$. Check: with $dy=e_1$ and $\hat x_1=-1.5$ in §15.5, $d\gamma=[-1.5,0,\dots]$.)*
3. In the compact LayerNorm formula, which term comes from $\mu$ and which from $\sigma$? *($-\operatorname{mean}(g)$ from the mean, $-\hat x\odot\operatorname{mean}(g\odot\hat x)$ from the standard deviation; both vanish if $g$ has zero mean and is orthogonal to $\hat x$.)*
4. Why does the residual's backward add the two gradients? *($y=x+f(x)$ depends on $x$ through two paths; the chain rule sums over paths: $dx=dy\cdot I+(\partial f/\partial x)^\top dy$.)*
5. In the worked example $dA$ had identical rows $[1,2,2]$. Why? *($dA=dO\,V^\top$ and every row of $dO$ is $[1,1]$, so $dA_{ij}=\sum_k V_{jk}$, the row sums of $V$: $1,2,2$.)*
6. Why is $dS$ exactly zero at masked entries without re-applying the mask in backward? *($dS=A\odot(\dots)$ and $A_{ij}=0$ wherever $S_{ij}=-\infty$.)*
7. The gradient check reports relative error $0.268$ for $dK$. Which bug is it? *(A missing scalar: $(\sqrt3-1)/(\sqrt3+1)=0.268$, the forgotten $1/\sqrt{d_k}$ with $d_k=3$. A transpose bug gives $\approx1$.)*
8. Why does the key-projection bias have zero gradient, and why not the query bias? *(The key bias shifts every score in a row by the same $q_i\cdot\mathbf b$; softmax is shift-invariant. The query bias adds $\mathbf b\cdot k_j$, which varies with $j$.)*
9. Which single cached array makes attention's training memory grow as $n^2$, and what does FlashAttention do about it? *($A$ (or $S$), $H\cdot T^2$ per layer; FlashAttention recomputes it in tiles during backward instead of storing it.)*

## Sources

All URLs were opened on 2026-12-08; the claim-by-claim record is in runs/review_20261208/cite-c/sources_checked_15_backprop.md (local/historical artifact omitted). The derivations in this chapter are checked by its own gradient checks and its PyTorch comparison; those outputs are this repository's runs and were not rechecked. NumPy behaviour was also confirmed by running NumPy 2.5.4 here.

**Primary sources**

1. Jimmy Lei Ba, Jamie Ryan Kiros and Geoffrey E. Hinton, “Layer Normalization”, 2016, <https://arxiv.org/abs/1607.06450> (equation 3: one mean and one standard deviation over the hidden units of a layer, per training case; 🧠, §15.5).
2. Ashish Vaswani and seven co-authors, “Attention Is All You Need”, 31st Conference on Neural Information Processing Systems (NIPS 2017), <https://arxiv.org/abs/1706.03762> (§3.2.1: large dot products push the softmax “into regions where it has extremely small gradients”, hence the 1/√d_k scaling; §3.5: learned positional embeddings gave nearly identical results; §5.3: Adam with β₁ = 0.9, β₂ = 0.98, ε = 10⁻⁹; §15.3, §15.7, §15.11, §15.13).
3. Diederik P. Kingma and Jimmy Ba, “Adam: A Method for Stochastic Optimization”, ICLR 2015, <https://arxiv.org/abs/1412.6980> (Algorithm 1: the two moving averages and the bias-corrected estimates; §15.11). *PyTorch 2.15 documentation*, [torch.optim.Adam](https://docs.pytorch.org/docs/2.15/generated/torch.optim.Adam.html) (the same update, with ε added outside the square root; §15.11).
4. *NumPy v2.5 Manual*, NumPy Developers, [numpy.ufunc.at](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.at.html) (“unbuffered in place operation … `a[[0,0]] += 1` will only increment the first element once because of buffering”; §15.3, Check yourself 1).
5. *PyTorch Tutorials*, [Optimizing Model Parameters](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html) (“Gradients by default add up; to prevent double-counting, we explicitly zero them at each iteration”; §15.2). *PyTorch 2.15 documentation*, [torch.nn.CrossEntropyLoss](https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html) (`ignore_index`: a target value that “is ignored and does not contribute to the input gradient”; §15.9).
6. Alec Radford, Karthik Narasimhan, Tim Salimans and Ilya Sutskever, “Improving Language Understanding by Generative Pre-Training”, OpenAI, 2018, <https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf> (“a 12-layer decoder-only transformer”; “We used learned position embeddings instead of the sinusoidal version”; §15.1, §15.3).
7. Tom B. Brown and co-authors, “Language Models are Few-Shot Learners”, 2020, <https://arxiv.org/abs/2005.14165> (Table 2.1: GPT-3 175B has 96 layers; §15.13).
8. Ruibin Xiong and co-authors, “On Layer Normalization in the Transformer Architecture”, ICML 2020, <https://arxiv.org/abs/2002.04745> (post-LN gradients near the output are large at initialization, which is why warm-up is needed; pre-LN removes the need; §15.13).
9. Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra and Christopher Ré, “FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness”, 2022, <https://arxiv.org/abs/2205.14135> (“We store the softmax normalization factor from the forward pass to quickly recompute attention on-chip in the backward pass”; §3.1 “Recomputation”; §15.13, Check yourself 9).
10. Jared Kaplan and co-authors, “Scaling Laws for Neural Language Models”, 2020, <https://arxiv.org/abs/2001.08361> (§2.1: forward compute ≈ 2N per token; the backward pass is “approximately twice the compute as the forwards pass”; C ≈ 6NBS; §15.13).
11. Biao Zhang and Rico Sennrich, “Root Mean Square Layer Normalization”, NeurIPS 2019, <https://arxiv.org/abs/1910.07467> (RMSNorm drops LayerNorm's re-centering; challenge 4 in §15.13).
12. OpenAI, [`whisper/model.py`](https://github.com/openai/whisper/blob/main/whisper/model.py) (`self.key = Linear(n_state, n_state, bias=False)`: an implementation that omits the key bias; §15.10).

**Secondary sources to expand with**

- Andrej Karpathy and co-authors, *CS231n: Neural Networks Part 3*, Stanford, <https://cs231n.github.io/neural-networks-3/>: the gradient-check recipe behind §15.10 (centered formula, relative error, double precision, kinks). Its thresholds (“1e-7 and less you should be happy”) agree with the chapter's.
- Ian Goodfellow, Yoshua Bengio and Aaron Courville, *Deep Learning* (MIT Press, 2016), chapter 6.5, <https://www.deeplearningbook.org/>: back-propagation as a general algorithm on computational graphs.
- Andreas Griewank and Andrea Walther, *Evaluating Derivatives*, 2nd ed. (SIAM, 2008): the standard reference on reverse-mode differentiation and its memory cost (not opened here).
- Tianqi Chen and co-authors, “Training Deep Nets with Sublinear Memory Cost”, 2016, <https://arxiv.org/abs/1604.06174>: recomputing activations instead of caching them; the program's explainer is [here](../paper/explainers/chen_activation_checkpointing_1604.06174.md) (not reopened today).

**Unverified claims**

- The error orders of finite differences, O(ε) one-sided and O(ε²) central (§15.10): a standard Taylor-series result. Only the CS231n course notes were opened, not a numerical-analysis textbook. The chapter's own run shows the O(ε²) signature.
- “This is why 96-layer models train” (§15.13): GPT-3's 96 layers and pre-LN are sourced; the causal statement is the usual explanation, not a measured result in a paper opened here.
- FlashAttention saves “one … number per row” (§15.13): the paper's §3.1 names two statistics per row (m, ℓ); its introduction calls them “the softmax normalization factor”. They combine into one log-sum-exp value, which was not checked against the released code.

Next: [Chapter 16: Probability and information theory for language models →](16_probability_and_information_theory.md)
