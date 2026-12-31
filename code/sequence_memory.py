"""Fixed CPU examples for Chapter 5.4–5.6; no fitting or downloads."""
import math
import numpy as np


def conditional_product(probabilities):
    """Multiply selected conditional probabilities; empty prefix has mass one."""
    values = tuple(probabilities)
    if any(not math.isfinite(p) or not 0 <= p <= 1 for p in values):
        raise ValueError("conditional probabilities must be finite and in [0, 1]")
    return math.prod(values)


def rnn_step(x, h, W_x, W_h, b):
    """One unbatched column-vector recurrence, with explicit shape checks."""
    x, h, W_x, W_h, b = [np.asarray(v, dtype=float) for v in (x, h, W_x, W_h, b)]
    if x.ndim != 1 or h.ndim != 1 or not len(x) or not len(h):
        raise ValueError("x and h must be nonempty vectors")
    H, D = len(h), len(x)
    if W_x.shape != (H, D) or W_h.shape != (H, H) or b.shape != (H,):
        raise ValueError("incompatible RNN shapes")
    if not all(np.isfinite(v).all() for v in (x, h, W_x, W_h, b)):
        raise ValueError("RNN inputs must be finite")
    z = W_h @ h + W_x @ x + b  # (H,)
    return z, np.tanh(z)  # both (H,)


def lstm_update(c_previous, f, i, o, g):
    """Apply supplied gates to one cell vector; endpoints are ideal limits."""
    c_previous, f, i, o, g = [np.asarray(v, dtype=float) for v in (c_previous, f, i, o, g)]
    if c_previous.ndim != 1 or not len(c_previous) or any(v.shape != c_previous.shape for v in (f, i, o, g)):
        raise ValueError("cell, gates and candidate must have the same nonempty vector shape")
    if not all(np.isfinite(v).all() for v in (c_previous, f, i, o, g)):
        raise ValueError("cell inputs must be finite")
    if any(((v < 0) | (v > 1)).any() for v in (f, i, o)) or (np.abs(g) > 1).any():
        raise ValueError("gates must be in [0, 1] and candidate in [-1, 1]")
    c = f * c_previous + i * g  # (H,)
    return c, o * np.tanh(c)  # both (H,)


def probability_demo():
    print(f"sequence probability: {conditional_product([0.5, 0.4, 0.8]):.6f}")
    print(f"empty prefix: {conditional_product([]):.1f}")
    print(f"impossible token: {conditional_product([0.5, 0.0, 0.8]):.1f}")


def recurrent_demo():
    W_x = np.array([[0.5, -0.5], [1.0, 0.0]])  # (H=2, D=2)
    W_h = np.array([[0.5, 0.0], [0.0, 0.5]])  # (H=2, H=2)
    b = np.zeros(2)  # (H=2,)
    h = np.zeros(2)  # (H=2,)
    for t, x in enumerate((np.array([1.0, 0.0]), np.array([0.0, 1.0])), 1):  # each (D=2,)
        z, h = rnn_step(x, h, W_x, W_h, b)  # each (H=2,)
        print(f"step {t}: z={z.round(6).tolist()}, h={h.round(6).tolist()}")
    for z in (0.0, 1.0, 3.0):
        print(f"tanh({z:g})={math.tanh(z):.6f}")
    print(f"tanh(3.01)-tanh(3)={math.tanh(3.01)-math.tanh(3):.6f}")
    print(f"repeated factors: {0.9**100:.8f}, {1.1**100:.3f}")


def lstm_demo():
    # One input and one memory coordinate; join in hidden-then-input order.
    h_previous = np.array([0.2])  # (H=1,)
    x = np.array([1.0])  # (D=1,)
    joined = np.concatenate((h_previous, x))  # (H+D=2,)
    W = np.array([[0.0, math.log(3)], [0.0, 0.0], [0.0, math.log(4)], [0.0, math.atanh(0.4)]])  # (4H=4, H+D=2)
    a = W @ joined  # (4H=4,); biases are zero
    f, i, o = 1 / (1 + np.exp(-a[:3]))  # three scalar gates, order f/i/o
    g = np.tanh(a[3:])  # (H=1,)
    c, h = lstm_update(np.array([0.8]), np.array([f]), np.array([i]), np.array([o]), g)  # each (H=1,)
    print(f"gates: f={f:.6f}, i={i:.6f}, o={o:.6f}, g={g[0]:.6f}")
    print(f"cell={c[0]:.6f}, hidden={h[0]:.6f}")
    print(f"closed output: hidden={0.0 * math.tanh(c[0]):.6f}, cell={c[0]:.6f}")
    for f in (0.5, 0.99, 1.0):
        print(f"no-write retention f={f:g}: {0.8 * f**20:.9f}")


def main():
    probability_demo()
    recurrent_demo()
    lstm_demo()


if __name__ == "__main__":
    main()
