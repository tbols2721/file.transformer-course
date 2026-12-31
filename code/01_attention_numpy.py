"""
01_attention_numpy.py -- Attention with nothing but NumPy.

A step-by-step, heavily printed walk through the core equation of the paper:

    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V          (Eq. 1)

followed by multi-head attention, causal masking, and the sinusoidal
positional encoding. Every intermediate matrix is printed so you can follow
the numbers by hand (see tutorial/06_attention_intuition.md).

Run:
    OMP_NUM_THREADS=4 .venv/bin/python code/01_attention_numpy.py   # from the repository root
"""

import numpy as np

np.set_printoptions(precision=3, suppress=True)
rng = np.random.default_rng(0)


def banner(title):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
def softmax(x, axis=-1):
    """Numerically stable softmax: subtracting the max does not change the
    result (softmax is shift-invariant) but prevents exp() overflow."""
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def scaled_dot_product_attention(Q, K, V, mask=None, verbose=False):
    """Q: (n_q, d_k)  K: (n_k, d_k)  V: (n_k, d_v)  ->  (n_q, d_v)

    mask: boolean (n_q, n_k), True = "allowed to look at".
    """
    d_k = Q.shape[-1]
    scores = Q @ K.swapaxes(-1, -2) / np.sqrt(d_k)  # (n_q, n_k) similarity
    if mask is not None:
        scores = np.where(mask, scores, -np.inf)  # forbidden -> weight 0
    weights = softmax(scores, axis=-1)  # each row sums to 1
    out = weights @ V  # weighted average of values
    if verbose:
        print("scores = Q K^T / sqrt(d_k):\n", scores)
        print("weights = softmax(scores) (rows sum to 1):\n", weights)
        print("row sums:", weights.sum(-1))
        print("output = weights @ V:\n", out)
    return out, weights


def sinusoidal_positional_encoding(max_len, d_model):
    """PE[pos, 2i]   = sin(pos / 10000^(2i/d_model))
    PE[pos, 2i+1] = cos(pos / 10000^(2i/d_model))"""
    pos = np.arange(max_len)[:, None]  # (max_len, 1)
    i2 = np.arange(0, d_model, 2)[None, :]  # the "2i" values
    angle = pos / np.power(10000.0, i2 / d_model)  # (max_len, d_model/2)
    pe = np.zeros((max_len, d_model))
    pe[:, 0::2] = np.sin(angle)
    pe[:, 1::2] = np.cos(angle)
    return pe


class MultiHeadAttention:
    """MultiHead(Q,K,V) = Concat(head_1..head_h) W^O,
    head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V).

    Implemented the way real code does it: one big (d_model x d_model)
    projection per Q/K/V, then *reshape* into h heads of size d_k = d_model/h.
    That is mathematically identical to h separate (d_model x d_k) matrices.
    """

    def __init__(self, d_model, h):
        assert d_model % h == 0
        self.h, self.d_k = h, d_model // h
        s = 1 / np.sqrt(d_model)
        self.W_q = rng.normal(0, s, (d_model, d_model))
        self.W_k = rng.normal(0, s, (d_model, d_model))
        self.W_v = rng.normal(0, s, (d_model, d_model))
        self.W_o = rng.normal(0, s, (d_model, d_model))

    def split_heads(self, x):  # (n, d_model) -> (h, n, d_k)
        n = x.shape[0]
        return x.reshape(n, self.h, self.d_k).transpose(1, 0, 2)

    def __call__(self, x_q, x_kv, mask=None):
        Q = self.split_heads(x_q @ self.W_q)
        K = self.split_heads(x_kv @ self.W_k)
        V = self.split_heads(x_kv @ self.W_v)
        out, weights = scaled_dot_product_attention(Q, K, V, mask)  # (h,n,d_k)
        n = out.shape[1]
        concat = out.transpose(1, 0, 2).reshape(n, self.h * self.d_k)
        return concat @ self.W_o, weights


# ---------------------------------------------------------------------------
# Demos
# ---------------------------------------------------------------------------
def demo_tiny_by_hand():
    banner("1. A 3-word sentence, d_k = 2, numbers small enough to check by hand")
    # Pretend these are already-projected queries/keys/values for the words
    # "the", "cat", "sat". (Normally Q = X W^Q etc.; we skip that here.)
    Q = np.array([[1.0, 0.0],   # "the"  looks for things like [1,0]
                  [0.0, 1.0],   # "cat"  looks for things like [0,1]
                  [1.0, 1.0]])  # "sat"  looks for both
    K = np.array([[1.0, 0.0],   # "the"  advertises [1,0]
                  [0.0, 1.0],   # "cat"  advertises [0,1]
                  [0.5, 0.5]])  # "sat"  advertises a bit of both
    V = np.array([[1.0, 0.0, 0.0],  # content each word carries
                  [0.0, 1.0, 0.0],
                  [0.0, 0.0, 1.0]])
    print("Q:\n", Q, "\nK:\n", K, "\nV (one-hot so you can read the mixture):\n", V)
    scaled_dot_product_attention(Q, K, V, verbose=True)
    print("\nRead each output row as 'how much of the, cat, sat this word absorbed'.")


def demo_why_scale():
    banner("2. Why divide by sqrt(d_k)? (paper footnote 4)")
    for d_k in [4, 64, 512]:
        q = rng.normal(size=(10000, d_k))
        k = rng.normal(size=(10000, d_k))
        dots = (q * k).sum(-1)
        print(f"d_k={d_k:4d}  var(q.k)={dots.var():8.2f}  "
              f"var(q.k/sqrt(d_k))={(dots / np.sqrt(d_k)).var():5.2f}")
    print("\nWhat that does to softmax over n=10 keys (averaged over 2000 queries):")
    print("  d_k | scaled? | avg max weight | avg grad size ||J||")
    for d_k in [4, 64, 512]:
        q = rng.normal(size=(2000, 1, d_k))
        k = rng.normal(size=(2000, 10, d_k))
        dots = (q * k).sum(-1)  # (2000, 10)
        for scaled in (False, True):
            p = softmax(dots / np.sqrt(d_k) if scaled else dots)
            # Jacobian of softmax: diag(p) - p p^T. Its size measures how much
            # gradient can flow back through the softmax.
            J = np.einsum("bi,ij->bij", p, np.eye(10)) - np.einsum("bi,bj->bij", p, p)
            jn = np.linalg.norm(J, axis=(1, 2)).mean()
            print(f"  {d_k:3d} | {str(scaled):7s} | {p.max(-1).mean():14.3f} | {jn:.4f}")
    print("Unscaled + large d_k -> softmax is ~one-hot and its gradient ~vanishes.")


def demo_causal_mask():
    banner("3. Causal (look-ahead) mask used in the decoder")
    n, d = 4, 8
    x = rng.normal(size=(n, d))
    mask = np.tril(np.ones((n, n), dtype=bool))
    print("mask (True = may attend):\n", mask.astype(int))
    _, w = scaled_dot_product_attention(x, x, x, mask)
    print("attention weights (upper triangle is exactly 0):\n", w)


def demo_multihead():
    banner("4. Multi-head self-attention: d_model=8, h=2 heads of d_k=4")
    n, d_model, h = 5, 8, 2
    x = rng.normal(size=(n, d_model))
    mha = MultiHeadAttention(d_model, h)
    out, w = mha(x, x)
    print("input shape :", x.shape)
    print("output shape:", out.shape, "(same as input -> layers can be stacked)")
    print("weights shape:", w.shape, "= (heads, queries, keys)")
    print("head 0 weights:\n", w[0])
    print("head 1 weights:\n", w[1])
    print("Different heads learn (here: randomly start with) different patterns.")


def demo_positional_encoding():
    banner("5. Sinusoidal positional encoding")
    pe = sinusoidal_positional_encoding(50, 16)
    print("PE shape:", pe.shape)
    print("first 4 positions, first 6 dims:\n", pe[:4, :6])
    # The property the authors cite: PE[pos+k] is a *linear* function of PE[pos].
    k, d_model = 3, 16
    M = np.zeros((d_model, d_model))
    for i in range(d_model // 2):
        w = 1 / 10000 ** (2 * i / d_model)
        c, s = np.cos(w * k), np.sin(w * k)
        # [sin(a+b), cos(a+b)] = [[c, s], [-s, c]] @ [sin a, cos a]
        M[2 * i:2 * i + 2, 2 * i:2 * i + 2] = [[c, s], [-s, c]]
    err = np.abs(pe[k:] - pe[:-k] @ M.T).max()
    print(f"max |PE[pos+{k}] - M_{k} PE[pos]| over all pos = {err:.2e}  "
          "(a fixed rotation matrix shifts every position by k)")
    sims = pe @ pe[10]
    print("dot(PE[10], PE[p]) for p=5..15:", np.round(sims[5:16], 2),
          "\n-> maximal at p=10 and symmetric: it depends only on the offset p-10.")


if __name__ == "__main__":
    demo_tiny_by_hand()
    demo_why_scale()
    demo_causal_mask()
    demo_multihead()
    demo_positional_encoding()
