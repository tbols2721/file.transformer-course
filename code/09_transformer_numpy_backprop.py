"""
09_transformer_numpy_backprop.py -- A decoder-only Transformer whose forward AND
backward pass are written by hand in NumPy. No autograd anywhere.

Read alongside tutorial/15_backprop_by_hand.md.

Every component is a Module with
    forward(x)      -> y      (caches whatever backward will need)
    backward(dy)    -> dx     (and accumulates dW into self.grads)
using the matrix rules of Chapter 3.8:  Y = XW  =>  dX = dY W^T,  dW = X^T dY.

Everything is float64 so that numerical gradient checks are meaningful.

Run:
    OMP_NUM_THREADS=4 python code/09_transformer_numpy_backprop.py
It (1) gradient-checks every component, (2) prints the 3-token worked example,
(3) shows what typical bugs look like in a gradient check, (4) trains the model
on digit reversal with hand-written backprop + NumPy Adam, (5) cross-checks the
full model's gradients against PyTorch autograd (if torch is installed).
"""

import math
import time

import numpy as np

# =============================================================================
# 15.2  The module contract
# =============================================================================


class Module:
    """Parameters live in self.params; same-shaped gradients live in self.grads.
    backward() must ADD into self.grads. Each instance holds one forward cache:
    use it for one forward call per backward, before another forward call."""

    def __init__(self):
        self.params = {}
        self.grads = {}

    def add_param(self, name, value):
        self.params[name] = value
        self.grads[name] = np.zeros_like(value)

    def named_parameters(self, prefix=""):
        """Yield (name, param, grad) for this module and all sub-modules."""
        for k in self.params:
            yield prefix + k, self.params[k], self.grads[k]
        for attr, val in self.__dict__.items():
            if isinstance(val, Module):
                yield from val.named_parameters(f"{prefix}{attr}.")
            elif isinstance(val, (list, tuple)):
                for i, m in enumerate(val):
                    if isinstance(m, Module):
                        yield from m.named_parameters(f"{prefix}{attr}.{i}.")

    def zero_grad(self):
        for _, _, g in self.named_parameters():
            g[...] = 0.0

    def n_params(self):
        return sum(p.size for _, p, _ in self.named_parameters())


# =============================================================================
# 15.3 (a) Embedding lookup: the gradient scatters into rows
# =============================================================================


class Embedding(Module):
    def __init__(self, vocab, d, rng, std=0.1):
        super().__init__()
        self.add_param("W", rng.normal(0, std, (vocab, d)))

    def forward(self, ids):                      # ids (B, T) int
        self.ids = ids
        return self.params["W"][ids]             # (B, T, D)  row lookup

    def backward(self, dout):                    # dout (B, T, D)
        # Row v of W was copied to every position whose id is v, so its
        # gradient is the SUM of dout over those positions. np.add.at sums
        # correctly even when an id repeats (plain fancy-index += would not).
        np.add.at(self.grads["W"], self.ids, dout)
        return None                              # ids are integers: no gradient


# =============================================================================
# 15.3 (b) Positional encoding: sinusoidal (no params) and learned
# =============================================================================


def sinusoidal_table(max_len, d):
    pos = np.arange(max_len)[:, None]                       # (L, 1)
    i2 = np.arange(0, d, 2)[None, :]                        # (1, D/2)
    ang = pos / 10000 ** (i2 / d)
    pe = np.zeros((max_len, d))
    pe[:, 0::2], pe[:, 1::2] = np.sin(ang), np.cos(ang)
    return pe                                               # (L, D)


class SinusoidalPositionalEncoding(Module):
    def __init__(self, max_len, d):
        super().__init__()
        self.pe = sinusoidal_table(max_len, d)              # buffer, not a param

    def forward(self, x):                                   # x (B, T, D)
        return x + self.pe[: x.shape[1]][None]

    def backward(self, dout):
        return dout                                         # d(x + const)/dx = I


class LearnedPositionalEncoding(Module):
    def __init__(self, max_len, d, rng, std=0.1):
        super().__init__()
        self.add_param("W", rng.normal(0, std, (max_len, d)))

    def forward(self, x):                                   # x (B, T, D)
        self.T = x.shape[1]
        return x + self.params["W"][: self.T][None]

    def backward(self, dout):                               # (B, T, D)
        # Row t of W was added to every batch element at position t.
        self.grads["W"][: self.T] += dout.sum(axis=0)       # (T, D)
        return dout


# =============================================================================
# 15.4 (c) Linear layer with bias
# =============================================================================


class Linear(Module):
    def __init__(self, d_in, d_out, rng, bias=True):
        super().__init__()
        self.add_param("W", rng.normal(0, 1 / math.sqrt(d_in), (d_in, d_out)))
        if bias:
            self.add_param("b", np.zeros(d_out))
        self.bias = bias

    def forward(self, x):                                   # x (..., D_in)
        self.x = x
        y = x @ self.params["W"]                            # (..., D_out)
        if self.bias:
            y = y + self.params["b"]
        return y

    def backward(self, dy):                                 # dy (..., D_out)
        d_in, d_out = self.params["W"].shape
        X = self.x.reshape(-1, d_in)                        # (N, D_in)   rows = tokens
        dY = dy.reshape(-1, d_out)                          # (N, D_out)
        self.grads["W"] += X.T @ dY                         # (D_in, D_out)  dW = X^T dY
        if self.bias:
            self.grads["b"] += dY.sum(axis=0)               # (D_out,)      db = column sums
        return dy @ self.params["W"].T                      # (..., D_in)   dX = dY W^T


# =============================================================================
# 15.4 (d) ReLU
# =============================================================================


class ReLU(Module):
    def forward(self, x):
        self.mask = x > 0
        return x * self.mask

    def backward(self, dy):
        return dy * self.mask                               # slope 1 where x>0, else 0


# =============================================================================
# 15.5 (e) LayerNorm
# =============================================================================


class LayerNorm(Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.add_param("gamma", np.ones(d))
        self.add_param("beta", np.zeros(d))
        self.eps = eps

    def forward(self, x):                                   # x (..., D)
        mu = x.mean(axis=-1, keepdims=True)                 # (..., 1)
        var = x.var(axis=-1, keepdims=True)                 # (..., 1)  biased (1/d)
        self.rstd = 1.0 / np.sqrt(var + self.eps)           # (..., 1)  1/sigma
        self.xhat = (x - mu) * self.rstd                    # (..., D)  normalized
        return self.params["gamma"] * self.xhat + self.params["beta"]

    def backward(self, dy):                                 # dy (..., D)
        xhat, rstd = self.xhat, self.rstd
        self.grads["gamma"] += (dy * xhat).reshape(-1, xhat.shape[-1]).sum(axis=0)
        self.grads["beta"] += dy.reshape(-1, xhat.shape[-1]).sum(axis=0)
        g = dy * self.params["gamma"]                       # (..., D)  d loss / d xhat
        # Compact form (derived in 15.5):
        #   dx = (1/sigma) * ( g - mean(g) - xhat * mean(g * xhat) )
        return rstd * (g - g.mean(axis=-1, keepdims=True)
                       - xhat * (g * xhat).mean(axis=-1, keepdims=True))


# =============================================================================
# 15.6 (f) Softmax (row-wise over the last axis)
# =============================================================================


class Softmax(Module):
    def forward(self, s):                                   # s (..., n)
        s = s - s.max(axis=-1, keepdims=True)               # shift invariance (Ch. 2.9)
        e = np.exp(s)
        self.p = e / e.sum(axis=-1, keepdims=True)
        return self.p

    def backward(self, dp):                                 # dp (..., n)
        p = self.p
        # VJP of Chapter 8.3:  ds = p * (dp - sum(dp * p))   per row
        return p * (dp - (dp * p).sum(axis=-1, keepdims=True))


# =============================================================================
# 15.7 (g) Scaled dot-product attention with a causal mask
# =============================================================================


def causal_mask(T):
    """(1, 1, T, T) boolean: True where query i may look at key j (j <= i)."""
    return np.tril(np.ones((T, T), dtype=bool))[None, None]


class Attention(Module):
    """O = softmax(Q K^T / sqrt(d_k) [masked]) V.  No parameters."""

    def __init__(self):
        super().__init__()
        self.softmax = Softmax()

    def forward(self, Q, K, V, mask=None):                  # (B, H, T, Dk) x3
        dk = Q.shape[-1]
        S = Q @ K.swapaxes(-1, -2) / math.sqrt(dk)          # (B, H, T, T)
        if mask is not None:
            S = np.where(mask, S, -np.inf)                  # forbidden looks -> -inf
        A = self.softmax.forward(S)                         # (B, H, T, T)  rows sum to 1
        self.Q, self.K, self.V, self.A = Q, K, V, A
        return A @ V                                        # (B, H, T, Dv)

    def backward(self, dO):                                 # dO (B, H, T, Dv)
        Q, K, V, A = self.Q, self.K, self.V, self.A
        dk = Q.shape[-1]
        dV = A.swapaxes(-1, -2) @ dO                        # (B, H, T, Dv)  dV = A^T dO
        dA = dO @ V.swapaxes(-1, -2)                        # (B, H, T, T)   dA = dO V^T
        dS = self.softmax.backward(dA)                      # (B, H, T, T)   A*(dA - rowsum(dA*A))
        # Masked entries: A = 0 there, so dS = 0 there automatically. Nothing
        # flows into Q_i.K_j for forbidden pairs (i, j).
        dQ = dS @ K / math.sqrt(dk)                         # (B, H, T, Dk)  dQ = dS K / sqrt(dk)
        dK = dS.swapaxes(-1, -2) @ Q / math.sqrt(dk)        # (B, H, T, Dk)  dK = dS^T Q / sqrt(dk)
        return dQ, dK, dV


# =============================================================================
# 15.8 (h) Multi-head split / merge: index permutations
# =============================================================================


def split_heads(x, H):                                      # (B, T, D) -> (B, H, T, Dk)
    B, T, D = x.shape
    return x.reshape(B, T, H, D // H).transpose(0, 2, 1, 3)


def merge_heads(x):                                         # (B, H, T, Dk) -> (B, T, D)
    B, H, T, Dk = x.shape
    return x.transpose(0, 2, 1, 3).reshape(B, T, H * Dk)


class MultiHeadSelfAttention(Module):
    def __init__(self, d, H, rng):
        super().__init__()
        assert d % H == 0
        self.H = H
        self.wq = Linear(d, d, rng)
        self.wk = Linear(d, d, rng)
        self.wv = Linear(d, d, rng)
        self.wo = Linear(d, d, rng)
        self.attn = Attention()

    def forward(self, x, mask=None):                        # x (B, T, D)
        Q = split_heads(self.wq.forward(x), self.H)         # (B, H, T, Dk)
        K = split_heads(self.wk.forward(x), self.H)
        V = split_heads(self.wv.forward(x), self.H)
        O = self.attn.forward(Q, K, V, mask)                # (B, H, T, Dk)
        return self.wo.forward(merge_heads(O))              # (B, T, D)

    def backward(self, dy):                                 # dy (B, T, D)
        dO = split_heads(self.wo.backward(dy), self.H)      # backward of merge = split
        dQ, dK, dV = self.attn.backward(dO)
        # x fed three linear layers, so three gradients flow back into it and add.
        dx = self.wq.backward(merge_heads(dQ))              # backward of split = merge
        dx += self.wk.backward(merge_heads(dK))
        dx += self.wv.backward(merge_heads(dV))
        return dx


# =============================================================================
# FFN (Eq. 2 of the paper): ReLU(x W1 + b1) W2 + b2
# =============================================================================


class FeedForward(Module):
    def __init__(self, d, d_ff, rng):
        super().__init__()
        self.w1 = Linear(d, d_ff, rng)
        self.relu = ReLU()
        self.w2 = Linear(d_ff, d, rng)

    def forward(self, x):
        return self.w2.forward(self.relu.forward(self.w1.forward(x)))

    def backward(self, dy):
        return self.w1.backward(self.relu.backward(self.w2.backward(dy)))


# =============================================================================
# 15.8 (i) Residual + (k) one pre-LN block
# =============================================================================


class Block(Module):
    """Pre-LN decoder block:  h = x + Attn(LN1(x));  y = h + FFN(LN2(h))."""

    def __init__(self, d, H, d_ff, rng):
        super().__init__()
        self.ln1 = LayerNorm(d)
        self.attn = MultiHeadSelfAttention(d, H, rng)
        self.ln2 = LayerNorm(d)
        self.ffn = FeedForward(d, d_ff, rng)

    def forward(self, x, mask):
        h = x + self.attn.forward(self.ln1.forward(x), mask)
        return h + self.ffn.forward(self.ln2.forward(h))

    def backward(self, dy):
        # y = h + FFN(LN2(h)):  dh = dy (highway) + gradient through the branch
        dh = dy + self.ln2.backward(self.ffn.backward(dy))
        # h = x + Attn(LN1(x)):  same shape of argument
        return dh + self.ln1.backward(self.attn.backward(dh))


# =============================================================================
# 15.9 (j) Softmax + cross-entropy with an ignore index
# =============================================================================


class SoftmaxCrossEntropy(Module):
    """loss = mean over counted positions of -log p[target]; positions whose
    target == ignore_index contribute nothing (padding, or prefix tokens)."""

    def __init__(self, ignore_index=-1):
        super().__init__()
        self.ignore_index = ignore_index
        self.softmax = Softmax()
    def forward(self, logits, targets):                     # (B, T, V), (B, T)
        V = logits.shape[-1]
        L = logits.reshape(-1, V)                           # (N, V)
        t = targets.reshape(-1)                             # (N,)
        counted = t != self.ignore_index                    # (N,) bool
        p = self.softmax.forward(L)                         # (N, V)
        safe_t = np.where(counted, t, 0)
        shifted = L - L.max(axis=-1, keepdims=True)          # (N, V)
        nll = -shifted[np.arange(len(t)), safe_t] + np.log(np.exp(shifted).sum(-1))
        self.p, self.safe_t, self.counted = p, safe_t, counted
        self.shape = logits.shape
        self.n_counted = max(int(counted.sum()), 1)
        return nll[counted].sum() / self.n_counted

    def backward(self, dloss=1.0):
        dL = self.p.copy()                                  # (N, V)
        dL[np.arange(len(self.safe_t)), self.safe_t] -= 1.0 # p - onehot(target)
        dL *= self.counted[:, None] / self.n_counted        # zero ignored rows; average
        return (dloss * dL).reshape(self.shape)             # (B, T, V)


# =============================================================================
# 15.9 (l) The whole model
# =============================================================================


class DecoderOnlyTransformer(Module):
    def __init__(self, vocab, d, H, n_layers, d_ff, max_len, rng,
                 pe="learned", tie=False):
        super().__init__()
        self.d, self.vocab, self.tie = d, vocab, tie
        self.embed = Embedding(vocab, d, rng)
        if pe == "learned":
            self.pe = LearnedPositionalEncoding(max_len, d, rng)
        else:
            self.pe = SinusoidalPositionalEncoding(max_len, d)
        self.blocks = [Block(d, H, d_ff, rng) for _ in range(n_layers)]
        self.ln_f = LayerNorm(d)
        if not tie:
            self.head = Linear(d, vocab, rng, bias=False)

    def forward(self, ids):                                 # ids (B, T)
        T = ids.shape[1]
        mask = causal_mask(T)                               # (1, 1, T, T)
        x = self.pe.forward(self.embed.forward(ids))        # (B, T, D)
        for blk in self.blocks:
            x = blk.forward(x, mask)
        h = self.ln_f.forward(x)                            # (B, T, D)
        if self.tie:
            self.h = h
            return h @ self.embed.params["W"].T             # (B, T, V)  logits
        return self.head.forward(h)                         # (B, T, V)

    def backward(self, dlogits):                            # (B, T, V)
        if self.tie:
            E = self.embed.params["W"]                      # (V, D)
            dh = dlogits @ E                                # (B, T, D)
            # second gradient contribution to E (the first comes from the lookup)
            self.embed.grads["W"] += dlogits.reshape(-1, self.vocab).T @ self.h.reshape(-1, self.d)
        else:
            dh = self.head.backward(dlogits)
        dx = self.ln_f.backward(dh)
        for blk in reversed(self.blocks):
            dx = blk.backward(dx)
        dx = self.pe.backward(dx)
        self.embed.backward(dx)
        return None


# =============================================================================
# 15.11 Adam in NumPy (Chapter 10.4 formulas)
# =============================================================================


class Adam:
    def __init__(self, model, lr=1e-3, betas=(0.9, 0.98), eps=1e-9):
        self.model, self.lr, self.b1, self.b2, self.eps = model, lr, betas[0], betas[1], eps
        self.t = 0
        self.m = {n: np.zeros_like(p) for n, p, _ in model.named_parameters()}
        self.v = {n: np.zeros_like(p) for n, p, _ in model.named_parameters()}

    def step(self, lr=None):
        lr = self.lr if lr is None else lr
        self.t += 1
        for n, p, g in self.model.named_parameters():
            self.m[n] = self.b1 * self.m[n] + (1 - self.b1) * g
            self.v[n] = self.b2 * self.v[n] + (1 - self.b2) * g * g
            m_hat = self.m[n] / (1 - self.b1 ** self.t)
            v_hat = self.v[n] / (1 - self.b2 ** self.t)
            p -= lr * m_hat / (np.sqrt(v_hat) + self.eps)   # in place


# =============================================================================
# 15.10 Gradient checking
# =============================================================================


def numerical_gradient(loss_fn, x, eps=1e-5):
    """Central differences on every entry of x (perturbed in place)."""
    g = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        idx = it.multi_index
        old = x[idx]
        x[idx] = old + eps
        fp = loss_fn()
        x[idx] = old - eps
        fm = loss_fn()
        x[idx] = old
        g[idx] = (fp - fm) / (2 * eps)
    return g


def rel_error(analytic, numeric, noise=1e-10):
    """Largest entry-wise relative error  |a - n| / (|a| + |n|).

    Central differences in float64 with eps=1e-5 carry roundoff noise of about
    machine-eps * |L| / eps ~ 1e-11. An entry whose absolute error is below
    `noise` is therefore counted as exact; otherwise a gradient that is truly
    zero (e.g. the key bias of attention) would look "100% wrong"."""
    diff = np.abs(analytic - numeric)
    den = np.maximum(np.abs(analytic) + np.abs(numeric), noise)
    return float(np.where(diff < noise, 0.0, diff / den).max())


def check(label, loss_fn, analytic, array, eps=1e-5, verbose=True):
    numeric = numerical_gradient(loss_fn, array, eps)
    err = rel_error(analytic, numeric)
    if verbose:
        print(f"  {label:<34s} max rel err {err:.2e}   max abs err {np.abs(analytic - numeric).max():.1e}")
    return err


def _objective(y, R):
    """Turn any output y into a scalar: L = sum(y * R) for a fixed random R.
    Then dL/dy = R, which we feed to backward()."""
    return float((y * R).sum())


def gradient_check_all(verbose=True, seed=0):
    """Numerically check every component. Returns {label: max rel err}."""
    rng = np.random.default_rng(seed)
    errs = {}
    B, T, D, H, V, Dff = 2, 4, 8, 2, 7, 12

    # (a) embedding
    emb = Embedding(V, D, rng)
    ids = rng.integers(0, V, (B, T)); ids[0, 1] = ids[0, 2]   # a repeated id
    R = rng.normal(size=(B, T, D))
    emb.forward(ids); emb.zero_grad(); emb.backward(R)
    errs["embedding dW"] = check("embedding dW", lambda: _objective(emb.forward(ids), R),
                                 emb.grads["W"], emb.params["W"], verbose=verbose)

    # (b) learned positional encoding
    pe = LearnedPositionalEncoding(6, D, rng)
    x = rng.normal(size=(B, T, D)); R = rng.normal(size=(B, T, D))
    pe.forward(x); pe.zero_grad(); dx = pe.backward(R)
    errs["learned PE dW"] = check("learned PE dW", lambda: _objective(pe.forward(x), R),
                                  pe.grads["W"], pe.params["W"], verbose=verbose)
    errs["learned PE dx"] = check("learned PE dx", lambda: _objective(pe.forward(x), R), dx, x, verbose=verbose)
    spe = SinusoidalPositionalEncoding(6, D)
    spe.forward(x); dx = spe.backward(R)
    errs["sinusoidal PE dx"] = check("sinusoidal PE dx", lambda: _objective(spe.forward(x), R), dx, x, verbose=verbose)

    # (c) linear
    lin = Linear(D, 5, rng)
    x = rng.normal(size=(B, T, D)); R = rng.normal(size=(B, T, 5))
    lin.forward(x); lin.zero_grad(); dx = lin.backward(R)
    f = lambda: _objective(lin.forward(x), R)
    errs["linear dW"] = check("linear dW", f, lin.grads["W"], lin.params["W"], verbose=verbose)
    errs["linear db"] = check("linear db", f, lin.grads["b"], lin.params["b"], verbose=verbose)
    errs["linear dx"] = check("linear dx", f, dx, x, verbose=verbose)

    # (d) relu
    relu = ReLU()
    x = rng.normal(size=(B, T, D)); R = rng.normal(size=(B, T, D))
    relu.forward(x); dx = relu.backward(R)
    errs["relu dx"] = check("relu dx", lambda: _objective(relu.forward(x), R), dx, x, verbose=verbose)

    # (e) layernorm
    ln = LayerNorm(D)
    ln.params["gamma"][:] = rng.normal(1, 0.3, D); ln.params["beta"][:] = rng.normal(0, 0.3, D)
    x = rng.normal(size=(B, T, D)) * 2 + 1; R = rng.normal(size=(B, T, D))
    ln.forward(x); ln.zero_grad(); dx = ln.backward(R)
    f = lambda: _objective(ln.forward(x), R)
    errs["layernorm dgamma"] = check("layernorm dgamma", f, ln.grads["gamma"], ln.params["gamma"], verbose=verbose)
    errs["layernorm dbeta"] = check("layernorm dbeta", f, ln.grads["beta"], ln.params["beta"], verbose=verbose)
    errs["layernorm dx"] = check("layernorm dx", f, dx, x, verbose=verbose)

    # (f) softmax
    sm = Softmax()
    s = rng.normal(size=(B, T, 5)) * 2; R = rng.normal(size=(B, T, 5))
    sm.forward(s); ds = sm.backward(R)
    errs["softmax ds"] = check("softmax ds", lambda: _objective(sm.forward(s), R), ds, s, verbose=verbose)

    # (g) attention with causal mask
    att = Attention()
    Dk = D // H
    Q, K, Vv = (rng.normal(size=(B, H, T, Dk)) for _ in range(3))
    R = rng.normal(size=(B, H, T, Dk)); mask = causal_mask(T)
    att.forward(Q, K, Vv, mask); dQ, dK, dV = att.backward(R)
    f = lambda: _objective(att.forward(Q, K, Vv, mask), R)
    errs["attention dQ (causal)"] = check("attention dQ (causal)", f, dQ, Q, verbose=verbose)
    errs["attention dK (causal)"] = check("attention dK (causal)", f, dK, K, verbose=verbose)
    errs["attention dV (causal)"] = check("attention dV (causal)", f, dV, Vv, verbose=verbose)

    # (h) multi-head self-attention
    mha = MultiHeadSelfAttention(D, H, rng)
    x = rng.normal(size=(B, T, D)); R = rng.normal(size=(B, T, D))
    mha.forward(x, mask); mha.zero_grad(); dx = mha.backward(R)
    f = lambda: _objective(mha.forward(x, mask), R)
    errs["MHA dx"] = check("MHA dx", f, dx, x, verbose=verbose)
    errs["MHA dWq"] = check("MHA dWq", f, mha.wq.grads["W"], mha.wq.params["W"], verbose=verbose)
    errs["MHA dWo"] = check("MHA dWo", f, mha.wo.grads["W"], mha.wo.params["W"], verbose=verbose)

    # FFN
    ffn = FeedForward(D, Dff, rng)
    x = rng.normal(size=(B, T, D)); R = rng.normal(size=(B, T, D))
    ffn.forward(x); ffn.zero_grad(); dx = ffn.backward(R)
    f = lambda: _objective(ffn.forward(x), R)
    errs["FFN dx"] = check("FFN dx", f, dx, x, verbose=verbose)
    errs["FFN dW1"] = check("FFN dW1", f, ffn.w1.grads["W"], ffn.w1.params["W"], verbose=verbose)

    # (i)+(k) block (residuals inside)
    blk = Block(D, H, Dff, rng)
    x = rng.normal(size=(B, T, D)); R = rng.normal(size=(B, T, D))
    blk.forward(x, mask); blk.zero_grad(); dx = blk.backward(R)
    f = lambda: _objective(blk.forward(x, mask), R)
    errs["block dx"] = check("block dx", f, dx, x, verbose=verbose)
    errs["block dgamma (ln1)"] = check("block dgamma (ln1)", f, blk.ln1.grads["gamma"], blk.ln1.params["gamma"], verbose=verbose)

    # (j) cross-entropy with ignore index
    ce = SoftmaxCrossEntropy(ignore_index=-1)
    logits = rng.normal(size=(B, T, V)); tg = rng.integers(0, V, (B, T)); tg[0, 0] = -1; tg[1, 3] = -1
    ce.forward(logits, tg); dl = ce.backward()
    errs["cross-entropy dlogits"] = check("cross-entropy dlogits", lambda: ce.forward(logits, tg), dl, logits, verbose=verbose)

    # whole model, untied and tied
    for tie in (False, True):
        model = DecoderOnlyTransformer(V, D, H, 2, Dff, 6, rng, pe="learned", tie=tie)
        ids = rng.integers(0, V, (B, T)); tg = rng.integers(0, V, (B, T)); tg[0, 0] = -1
        def f():
            return ce.forward(model.forward(ids), tg)
        f(); model.zero_grad(); model.backward(ce.backward())
        worst = 0.0
        for name, p, g in model.named_parameters():
            e = check(f"model({'tied' if tie else 'untied'}) {name}", f, g, p, verbose=False)
            worst = max(worst, e)
        label = f"whole model ({'tied' if tie else 'untied'}), all params"
        errs[label] = worst
        if verbose:
            print(f"  {label:<34s} max rel err {worst:.2e}   ({model.n_params()} parameters checked one by one)")
    return errs


# =============================================================================
# 15.7 (g) worked example: Chapter 6.3's Q, K, V, upstream gradient of ones
# =============================================================================


def worked_example(causal=False, verbose=True):
    Q = np.array([[2, 0], [0, 1], [1, 1]], float)
    K = np.array([[0, 1], [2, 0], [1, 1]], float)
    V = np.array([[1, 0], [0, 2], [1, 1]], float)
    att = Attention()
    mask = causal_mask(3) if causal else None
    O = att.forward(Q[None, None], K[None, None], V[None, None], mask)[0, 0]
    dO = np.ones_like(O)
    dQ, dK, dV = (g[0, 0] for g in att.backward(dO[None, None]))
    A = att.A[0, 0]
    dA = dO @ V.T                                           # the two intermediate gradients,
    dS = A * (dA - (dA * A).sum(axis=-1, keepdims=True))    # recomputed here for display
    out = dict(A=A, O=O, dV=dV, dA=dA, dS=dS, dQ=dQ, dK=dK)
    if verbose:
        print(f"  causal mask: {causal}")
        for k, v in out.items():
            print(f"  {k} =\n{np.array2string(v, precision=4, suppress_small=True, prefix='  ')}")
    return out


# =============================================================================
# 15.10 What bugs look like
# =============================================================================


def bug_gallery(verbose=True):
    """Introduce one bug at a time into attention backward and report the error."""
    rng = np.random.default_rng(1)
    B, H, T, Dk = 1, 1, 4, 3
    Q, K, V = (rng.normal(size=(B, H, T, Dk)) for _ in range(3))
    R = rng.normal(size=(B, H, T, Dk)); mask = causal_mask(T)
    att = Attention()
    f = lambda: _objective(att.forward(Q, K, V, mask), R)
    f(); dQ, dK, dV = att.backward(R)
    A = att.A
    dA = R @ V.swapaxes(-1, -2)
    dS = A * (dA - (dA * A).sum(axis=-1, keepdims=True))
    sq = math.sqrt(Dk)
    bugs = {
        "correct dK": dK,
        "wrong transpose: dK = dS Q (not dS^T Q)": dS @ Q / sq,
        "forgot 1/sqrt(dk) in dK": dS.swapaxes(-1, -2) @ Q,
        "forgot softmax VJP: dS = A * dA": (A * dA).swapaxes(-1, -2) @ Q / sq,
        "forgot mask in forward": None,
    }
    errs = {}
    for label, g in bugs.items():
        if g is None:
            # recompute with no mask: dK of the unmasked function vs numeric of masked one
            att2 = Attention(); att2.forward(Q, K, V, None); _, g, _ = att2.backward(R)
        errs[label] = check(label, f, g, K, verbose=verbose)
    return errs


# =============================================================================
# 15.11 Training: reverse a digit string, decoder-only format  "3 9 4 | 4 9 3"
# =============================================================================

DIGITS, SEP, PAD = 10, 10, 11          # vocab = 12 tokens
VOCAB = 12
N_MIN, N_MAX = 3, 5                    # digits per example
T_MAX = 2 * N_MAX + 1                  # d1..dn SEP r1..rn


def make_example(digits):
    """digits: list of ints -> (input ids, target ids), both length T_MAX - 1."""
    n = len(digits)
    seq = list(digits) + [SEP] + list(reversed(digits))     # length 2n + 1
    seq = seq + [PAD] * (T_MAX - len(seq))                  # right pad
    inp = np.array(seq[:-1]); tgt = np.array(seq[1:])
    tgt[: n] = PAD                                          # don't score the prefix (d2..dn, SEP)
    tgt[2 * n:] = PAD                                       # don't score padding
    return inp, tgt


def make_dataset(rng, size, exclude=frozenset()):
    xs, ys, keys = [], [], []
    while len(xs) < size:
        n = int(rng.integers(N_MIN, N_MAX + 1))
        digits = tuple(int(v) for v in rng.integers(0, DIGITS, n))
        if digits in exclude:
            continue
        inp, tgt = make_example(digits)
        xs.append(inp); ys.append(tgt); keys.append(digits)
    return np.stack(xs), np.stack(ys), keys


def exact_match(model, keys):
    """Greedy-decode the reversal for each digit tuple; return fraction exactly right."""
    correct = 0
    by_len = {}
    for k in keys:
        by_len.setdefault(len(k), []).append(k)
    for n, group in by_len.items():
        prefix = np.array([list(k) + [SEP] for k in group])     # (B, n+1)
        for _ in range(n):
            logits = model.forward(prefix)                      # (B, t, V)
            nxt = logits[:, -1].argmax(-1)                      # (B,)
            prefix = np.concatenate([prefix, nxt[:, None]], 1)
        pred = prefix[:, n + 1:]
        truth = np.array([list(reversed(k)) for k in group])
        correct += int((pred == truth).all(1).sum())
    return correct / len(keys)


def train_reversal(steps=600, batch=64, lr=2e-3, warmup=100, d=64, H=4, n_layers=2,
                   d_ff=128, seed=0, verbose=True, eval_every=100, n_test=300):
    rng = np.random.default_rng(seed)
    test_x, test_y, test_keys = make_dataset(rng, n_test)
    held_out = frozenset(test_keys)
    model = DecoderOnlyTransformer(VOCAB, d, H, n_layers, d_ff, T_MAX, rng, pe="learned")
    loss_fn = SoftmaxCrossEntropy(ignore_index=PAD)
    opt = Adam(model, lr=lr)
    history = []
    t0 = time.time()
    if verbose:
        print(f"  model: d={d} H={H} layers={n_layers} d_ff={d_ff}  params={model.n_params()}")
    for step in range(1, steps + 1):
        x, y, _ = make_dataset(rng, batch, exclude=held_out)
        loss = loss_fn.forward(model.forward(x), y)         # forward
        model.zero_grad()
        model.backward(loss_fn.backward())                  # backward (ours)
        opt.step(lr=lr * min(1.0, step / warmup))           # Adam with linear warmup
        history.append(loss)
        if verbose and (step % eval_every == 0 or step == 1):
            acc = exact_match(model, test_keys)
            print(f"  step {step:5d}  loss {loss:.4f}  held-out exact match {acc:.3f}  "
                  f"({time.time() - t0:.0f}s)")
    acc = exact_match(model, test_keys)
    return model, history, acc


# =============================================================================
# 15.12 Cross-check against PyTorch autograd
# =============================================================================


def torch_reference(model, ids, targets, ignore_index):
    """Re-run the same model in PyTorch from the same weights; return
    (loss, {param name: gradient as numpy}) from autograd."""
    import torch
    import torch.nn.functional as F

    P = {n: torch.tensor(p, dtype=torch.float64, requires_grad=True)
         for n, p, _ in model.named_parameters()}
    B, T = ids.shape
    D, H = model.d, model.blocks[0].attn.H
    ids_t = torch.tensor(ids)
    x = P["embed.W"][ids_t]
    if "pe.W" in P:
        x = x + P["pe.W"][:T]
    else:
        x = x + torch.tensor(model.pe.pe[:T])
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
    for i, blk in enumerate(model.blocks):
        pre = f"blocks.{i}."
        h = F.layer_norm(x, (D,), P[pre + "ln1.gamma"], P[pre + "ln1.beta"], blk.ln1.eps)
        q = (h @ P[pre + "attn.wq.W"] + P[pre + "attn.wq.b"]).view(B, T, H, D // H).transpose(1, 2)
        k = (h @ P[pre + "attn.wk.W"] + P[pre + "attn.wk.b"]).view(B, T, H, D // H).transpose(1, 2)
        v = (h @ P[pre + "attn.wv.W"] + P[pre + "attn.wv.b"]).view(B, T, H, D // H).transpose(1, 2)
        s = q @ k.transpose(-1, -2) / math.sqrt(D // H)
        s = s.masked_fill(~mask, float("-inf"))
        o = (torch.softmax(s, -1) @ v).transpose(1, 2).reshape(B, T, D)
        x = x + o @ P[pre + "attn.wo.W"] + P[pre + "attn.wo.b"]
        h = F.layer_norm(x, (D,), P[pre + "ln2.gamma"], P[pre + "ln2.beta"], blk.ln2.eps)
        f = torch.relu(h @ P[pre + "ffn.w1.W"] + P[pre + "ffn.w1.b"]) @ P[pre + "ffn.w2.W"] + P[pre + "ffn.w2.b"]
        x = x + f
    h = F.layer_norm(x, (D,), P["ln_f.gamma"], P["ln_f.beta"], model.ln_f.eps)
    logits = h @ (P["embed.W"].T if model.tie else P["head.W"])
    loss = F.cross_entropy(logits.reshape(-1, model.vocab), torch.tensor(targets).reshape(-1),
                           ignore_index=ignore_index)
    loss.backward()
    return loss.item(), {n: P[n].grad.numpy() for n in P}


def compare_with_torch(model=None, verbose=True, seed=0):
    rng = np.random.default_rng(seed)
    if model is None:
        model = DecoderOnlyTransformer(VOCAB, 32, 4, 2, 64, T_MAX, rng, pe="learned")
    x, y, _ = make_dataset(rng, 8)
    loss_fn = SoftmaxCrossEntropy(ignore_index=PAD)
    ours = loss_fn.forward(model.forward(x), y)
    model.zero_grad(); model.backward(loss_fn.backward())
    ref_loss, ref = torch_reference(model, x, y, PAD)
    worst = 0.0
    rows = []
    for n, p, g in model.named_parameters():
        err = float(np.abs(g - ref[n]).max())
        scale = float(np.abs(ref[n]).max())
        rows.append((n, err, scale))
        worst = max(worst, err)
    if verbose:
        print(f"  loss  ours {ours:.12f}   torch {ref_loss:.12f}   |diff| {abs(ours - ref_loss):.1e}")
        print(f"  {'parameter':<24s} {'max |ours - torch|':>18s} {'max |torch|':>12s}")
        for n, err, scale in rows:
            print(f"  {n:<24s} {err:>18.1e} {scale:>12.3e}")
        print(f"  worst absolute difference over all parameters: {worst:.1e}")
    return abs(ours - ref_loss), worst


def plot_loss(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 130, "font.size": 10})
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    steps = np.arange(1, len(history) + 1)
    ax.plot(steps, history, lw=1.5, color="#3b6ea5")
    ax.set_yscale("log")
    ax.set(xlabel="training step", ylabel="cross-entropy (log scale)",
           title="Digit reversal, trained with hand-written NumPy backprop")
    for s in (1, 100, 300, len(history)):
        ax.annotate(f"{history[s - 1]:.3g}", (s, history[s - 1]), textcoords="offset points",
                    xytext=(6, 4), fontsize=8, color="#444444")
    ax.grid(alpha=0.25)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# =============================================================================
# main
# =============================================================================


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True, linewidth=120)
    t_start = time.time()

    print("=== 1. Gradient checks (float64, central differences, eps=1e-5) ===")
    gradient_check_all()

    print("\n=== 2. Worked example: Chapter 6.3's Q, K, V with dO = ones ===")
    worked_example(causal=False)
    print("\n  --- same, with a causal mask ---")
    worked_example(causal=True)

    print("\n=== 3. What bugs look like in a gradient check (dK of attention) ===")
    bug_gallery()

    print("\n=== 4. Train on digit reversal with hand-written backprop + NumPy Adam ===")
    model, history, acc = train_reversal()
    print(f"  final held-out exact match: {acc:.3f}")
    print("  loss every 50 steps:", " ".join(f"{history[i]:.3f}" for i in range(0, len(history), 50)))
    try:
        from pathlib import Path
        out = Path(__file__).resolve().parent.parent / "tutorial" / "figures" / "numpy_backprop_loss.png"
        plot_loss(history, out)
        print(f"  loss curve written to {out}")
    except ImportError:
        pass

    try:
        import torch  # noqa: F401
        print("\n=== 5. Cross-check our gradients against PyTorch autograd (fresh model, d=64) ===")
        fresh = DecoderOnlyTransformer(VOCAB, 64, 4, 2, 128, T_MAX, np.random.default_rng(0), pe="learned")
        compare_with_torch(fresh)
    except ImportError:
        print("\n(torch not installed; skipping autograd cross-check)")

    print(f"\ntotal time {time.time() - t_start:.0f}s")
