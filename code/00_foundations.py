"""
00_foundations.py -- every experiment in Chapter 0 (tutorial/00_foundations_ai_ml_deep_learning.md).

Each section is small, seeded and runs on a CPU in well under two minutes.

    python code/00_foundations.py --section line      # 0.2  fit a line: wiggle the knobs, then autograd
    python code/00_foundations.py --section bigram    # 0.3  a character bigram "language model" from counts
    python code/00_foundations.py --section stack     # 0.4  two linear maps = one linear map; ReLU breaks that
    python code/00_foundations.py --section moons     # 0.4  2-layer MLP in NumPy (hand backward) + PyTorch
    python code/00_foundations.py --section mnist     # 0.5  MLP on MNIST, 1 epoch, + misclassified digits
    python code/00_foundations.py --section overfit   # 0.6  polynomials of degree 1..15 on 10 noisy points
    python code/00_foundations.py --section matmul    # 0.8  how long a matrix multiply takes, 256 -> 4096
    python code/00_foundations.py --section datasize  # 🔬   MNIST test accuracy vs training-set size
    python code/00_foundations.py --section all       # everything above, in order
    python code/00_foundations.py --section all --smoke   # tiny sizes; no download; for tests

Run from the repo root with OMP_NUM_THREADS=4 (the machine is shared).
MNIST is downloaded once by torchvision (~12 MB compressed) into runs/00/data/.
"""

import argparse
import csv
import math
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "tutorial" / "figures"
DATA_DIR = ROOT / "runs" / "00" / "data"
RESEARCH_DIR = ROOT / "work" / "chapters" / "ch00"


def shown(path):
    """A saved file's path as printed: relative to the repository when inside it, else as given."""
    path = Path(path)
    full = path.resolve()
    return full.relative_to(ROOT).as_posix() if full.is_relative_to(ROOT) else str(path)


# =============================================================================
# 0.2  Learning from data: fit a line to 10 points
# =============================================================================
def make_line_data(n=10, seed=0):
    """10 points near the line y = 2x + 1 (the 'true' rule we pretend not to know)."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 1.0, n)                      # (n,)
    y = 2.0 * x + 1.0 + rng.normal(0.0, 0.1, n)       # (n,)
    return x, y


def line_loss(w, b, x, y):
    """Mean squared error: the average of (guess - truth)^2."""
    guess = w * x + b
    return float(np.mean((guess - y) ** 2))


def nudge_directions(w, b, x, y, eps=1e-4):
    """Which way should each knob move? Wiggle it a tiny bit and watch the loss.

    Returns (slope_w, slope_b): how much the loss changes per unit change of each knob.
    No calculus needed: this is literally 'try a tiny step and see'.
    """
    base = line_loss(w, b, x, y)
    slope_w = (line_loss(w + eps, b, x, y) - base) / eps
    slope_b = (line_loss(w, b + eps, x, y) - base) / eps
    return slope_w, slope_b


def fit_line_by_wiggling(x, y, steps=30, lr=0.5, verbose=True):
    w, b = 0.0, 0.0                                   # start knowing nothing
    history = []
    for step in range(steps + 1):
        loss = line_loss(w, b, x, y)
        history.append(loss)
        if verbose:
            print(f"step {step:2d}  w={w:6.3f}  b={b:6.3f}  loss={loss:.4f}")
        if step == steps:
            break
        sw, sb = nudge_directions(w, b, x, y)
        w -= lr * sw                                  # move AGAINST the slope: downhill
        b -= lr * sb
    return w, b, history


def fit_line_torch(x, y, steps=30, lr=0.5):
    import torch
    xt, yt = torch.tensor(x), torch.tensor(y)
    w = torch.zeros((), dtype=torch.float64, requires_grad=True)
    b = torch.zeros((), dtype=torch.float64, requires_grad=True)
    for step in range(steps):
        loss = ((w * xt + b - yt) ** 2).mean()        # same loss as above
        loss.backward()                               # torch computes both slopes exactly
        with torch.no_grad():
            w -= lr * w.grad; b -= lr * b.grad
            w.grad = None; b.grad = None
    with torch.no_grad():
        final = ((w * xt + b - yt) ** 2).mean()
    return w.item(), b.item(), final.item()


def section_line(smoke=False):
    print("== 0.2  Fit a line by wiggling the knobs ==")
    x, y = make_line_data()
    print("data x:", np.round(x, 3))
    print("data y:", np.round(y, 3))
    steps = 5 if smoke else 30
    w, b, hist = fit_line_by_wiggling(x, y, steps=steps)
    # Compare with the exact best line (least squares), which we can compute here
    # only because the model is tiny and linear. For neural networks there is no formula.
    A = np.stack([x, np.ones_like(x)], axis=1)        # (10, 2)
    w_best, b_best = np.linalg.lstsq(A, y, rcond=None)[0]
    print(f"exact least-squares answer: w={w_best:.3f}  b={b_best:.3f}  "
          f"loss={line_loss(w_best, b_best, x, y):.4f}")
    if not smoke:
        w300, b300, h300 = fit_line_by_wiggling(x, y, steps=300, verbose=False)
        print(f"keep going to step 300: w={w300:.3f}  b={b300:.3f}  loss={h300[-1]:.4f}")

    # One wiggle, inspected: the sign of the slope says which way to move.
    sw, sb = nudge_directions(0.0, 0.0, x, y)
    print(f"at w=0,b=0: slope_w={sw:.3f}  slope_b={sb:.3f}  "
          f"(negative -> increasing the knob lowers the loss)")

    import torch
    xt = torch.tensor(x)
    wt = torch.zeros((), dtype=torch.float64, requires_grad=True)
    bt = torch.zeros((), dtype=torch.float64, requires_grad=True)
    ((wt * xt + bt - torch.tensor(y)) ** 2).mean().backward()
    print(f"torch autograd at w=0,b=0: dloss/dw={wt.grad.item():.3f}  dloss/db={bt.grad.item():.3f}")

    w2, b2, l2 = fit_line_torch(x, y, steps=steps)
    print(f"torch autograd, {steps} steps: w={w2:.3f}  b={b2:.3f}  loss={l2:.4f}")
    return hist


# =============================================================================
# 0.3  Self-supervision: a character bigram model from counts
# =============================================================================
def load_corpus(max_chars=None):
    """The paper's own text, lower-cased, keeping only letters, space and . , -"""
    raw = (ROOT / "paper" / "attention_is_all_you_need.txt").read_text(encoding="utf-8")
    keep = set("abcdefghijklmnopqrstuvwxyz .,")
    text = "".join(c if c in keep else " " for c in raw.lower())
    text = " ".join(text.split())                     # collapse runs of spaces
    return text[:max_chars] if max_chars else text


def train_bigram(text):
    """Count how often each character follows each other character. That is the whole model."""
    chars = sorted(set(text))
    idx = {c: i for i, c in enumerate(chars)}
    counts = np.zeros((len(chars), len(chars)))                       # (V, V)
    for a, b in zip(text, text[1:]):                                  # every (current, next) pair
        counts[idx[a], idx[b]] += 1                                   # the "label" is just the next char
    probs = (counts + 1) / (counts + 1).sum(axis=1, keepdims=True)    # +1 so nothing is impossible
    return chars, idx, probs


def sample_bigram(chars, idx, probs, start="t", n=80, seed=0):
    rng = np.random.default_rng(seed)
    out = [start]
    for _ in range(n):
        p = probs[idx[out[-1]]]                                       # (V,) distribution over next char
        out.append(chars[rng.choice(len(chars), p=p)])
    return "".join(out)


def bits_per_char(text, idx, probs):
    """Average surprise on a text, in bits per character (Chapter 16 makes this precise)."""
    lp = [math.log2(probs[idx[a], idx[b]]) for a, b in zip(text, text[1:])]
    return -sum(lp) / len(lp)


def section_bigram(smoke=False):
    print("== 0.3  A character bigram model: the first language model ==")
    text = load_corpus(4000 if smoke else None)
    split = int(0.9 * len(text))
    train, held = text[:split], text[split:]
    chars, idx, probs = train_bigram(train)
    print(f"corpus: {len(text):,} characters, vocabulary of {len(chars)} symbols: {''.join(chars)!r}")
    print(f"training pairs (input char -> label char): {len(train) - 1:,}; e.g. "
          + ", ".join(f"{a!r}->{b!r}" for a, b in zip(train[:6], train[1:7])))
    for c in ["t", "q", " "]:
        if c in idx:
            top = np.argsort(-probs[idx[c]])[:5]
            print(f"after {c!r}: " + "  ".join(f"{chars[j]!r} {probs[idx[c], j]:.2f}" for j in top))
    print("samples from the bigram model:")
    for s in range(3):
        print("  ", sample_bigram(chars, idx, probs, start="t", n=70, seed=s))
    uniform = np.full_like(probs, 1.0 / len(chars))
    print("samples from a uniform model (no learning):")
    print("  ", sample_bigram(chars, idx, uniform, start="t", n=70, seed=0))
    print(f"held-out bits/char: uniform {math.log2(len(chars)):.2f}   "
          f"bigram {bits_per_char(held, idx, probs):.2f}")


# =============================================================================
# 0.4  Why the nonlinearity is the whole point
# =============================================================================
def section_stack(smoke=False):
    print("== 0.4  One neuron: weighted sum, then a nonlinearity ==")
    w, b = np.array([0.5, 1.5]), 0.25
    for x in (np.array([2.0, 1.0]), np.array([2.0, -1.0])):
        z = float(w @ x + b)                          # weighted sum: 0.5*x1 + 1.5*x2 + 0.25
        print(f"x={x.tolist()}  z = 0.5*{x[0]:g} + 1.5*{x[1]:g} + 0.25 = {z:g}   ReLU(z) = {max(z, 0.0):g}")
    print("== 0.4  Stacking linear maps is still linear ==")
    A = np.array([[1.0, 2.0], [0.0, 1.0]])            # layer 1 weights (2, 2)
    B = np.array([[2.0, 0.0], [1.0, -1.0]])           # layer 2 weights (2, 2)
    x = np.array([1.0, 1.0])
    two_layers = B @ (A @ x)
    C = B @ A                                         # ONE matrix that does both
    print("A =", A.tolist(), " B =", B.tolist(), " x =", x.tolist())
    print("B @ (A @ x) =", two_layers.tolist())
    print("C = B @ A   =", C.tolist(), "   C @ x =", (C @ x).tolist())
    relu = lambda v: np.maximum(v, 0.0)
    f = lambda v: B @ relu(A @ v)
    print("with ReLU between: f(x) =", f(x).tolist(), "  f(-x) =", f(-x).tolist(),
          "  -f(x) =", (0.0 - f(x)).tolist())
    print("linear maps always satisfy g(-x) = -g(x); f breaks it, so no single matrix equals f")


# =============================================================================
# 0.4  A 2-layer MLP on two moons, NumPy with a hand-written backward pass
# =============================================================================
def make_moons(n=400, noise=0.15, seed=0):
    """Two interleaving half-circles. Class 0 on top, class 1 below (shifted)."""
    rng = np.random.default_rng(seed)
    n0 = n // 2
    t0 = rng.uniform(0, math.pi, n0)
    t1 = rng.uniform(0, math.pi, n - n0)
    X0 = np.stack([np.cos(t0), np.sin(t0)], axis=1)
    X1 = np.stack([1 - np.cos(t1), 0.5 - np.sin(t1)], axis=1)
    X = np.concatenate([X0, X1]) + rng.normal(0, noise, (n, 2))      # (n, 2)
    y = np.concatenate([np.zeros(n0, int), np.ones(n - n0, int)])     # (n,)
    perm = rng.permutation(n)
    return X[perm], y[perm]


def init_mlp(hidden=16, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.normal(0, 1.0, (2, hidden)),        # (2, H)
        "b1": np.zeros(hidden),                       # (H,)
        "W2": rng.normal(0, 1.0 / math.sqrt(hidden), (hidden, 2)),  # (H, 2)
        "b2": np.zeros(2),                            # (2,)
    }


def mlp_forward(p, X):
    """Forward pass. Returns class probabilities and the cache the backward pass needs."""
    z1 = X @ p["W1"] + p["b1"]                        # (N, H) weighted sums
    h = np.maximum(z1, 0.0)                           # (N, H) ReLU: the nonlinearity
    logits = h @ p["W2"] + p["b2"]                    # (N, 2) one score per class
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = e / e.sum(axis=1, keepdims=True)          # (N, 2) softmax (Chapter 2.9)
    return probs, (X, z1, h)


def mlp_loss(p, X, y):
    probs, _ = mlp_forward(p, X)
    return float(-np.mean(np.log(probs[np.arange(len(y)), y] + 1e-12)))   # cross-entropy (Ch 2.12)


def mlp_backward(p, probs, cache, y):
    """Backward pass: the slope of the loss for every knob at once (derived in Chapter 3.8)."""
    X, z1, h = cache
    N = len(y)
    d_logits = probs.copy()
    d_logits[np.arange(N), y] -= 1.0
    d_logits /= N                                     # (N, 2)  = p - onehot(y), averaged
    g = {"W2": h.T @ d_logits, "b2": d_logits.sum(axis=0)}
    d_h = d_logits @ p["W2"].T                        # (N, H)
    d_z1 = d_h * (z1 > 0)                             # ReLU passes slope only where it was "on"
    g["W1"] = X.T @ d_z1
    g["b1"] = d_z1.sum(axis=0)
    return g


def mlp_accuracy(p, X, y):
    probs, _ = mlp_forward(p, X)
    return float((probs.argmax(axis=1) == y).mean())


def train_mlp_numpy(X, y, hidden=16, steps=2000, lr=0.5, snapshots=(), seed=0):
    p = init_mlp(hidden, seed)
    snaps = {}
    for step in range(steps + 1):
        if step in snapshots:
            snaps[step] = {k: v.copy() for k, v in p.items()}
        if step == steps:
            break
        probs, cache = mlp_forward(p, X)
        g = mlp_backward(p, probs, cache, y)
        for k in p:
            p[k] -= lr * g[k]
    return p, snaps


def train_linear_numpy(X, y, steps=2000, lr=0.5):
    """The same thing with NO hidden layer: logits = X @ W + b. A straight-line boundary."""
    rng = np.random.default_rng(0)
    W, b = rng.normal(0, 1, (2, 2)), np.zeros(2)
    for _ in range(steps):
        logits = X @ W + b
        e = np.exp(logits - logits.max(axis=1, keepdims=True)); probs = e / e.sum(1, keepdims=True)
        d = probs.copy(); d[np.arange(len(y)), y] -= 1; d /= len(y)
        W -= lr * X.T @ d; b -= lr * d.sum(0)
    return W, b


def finite_difference_check(p, X, y, eps=1e-6):
    """Compare the backward pass with 'wiggle each knob' slopes. They must agree."""
    probs, cache = mlp_forward(p, X)
    g = mlp_backward(p, probs, cache, y)
    worst = 0.0
    for k in p:
        it = np.nditer(p[k], flags=["multi_index"])
        for _ in it:
            i = it.multi_index
            old = p[k][i]
            p[k][i] = old + eps; up = mlp_loss(p, X, y)
            p[k][i] = old - eps; down = mlp_loss(p, X, y)
            p[k][i] = old
            worst = max(worst, abs((up - down) / (2 * eps) - g[k][i]))
    return worst


def plot_moons(X, y, panels, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xx, yy = np.meshgrid(np.linspace(-1.6, 2.6, 300), np.linspace(-1.1, 1.6, 300))
    grid = np.stack([xx.ravel(), yy.ravel()], axis=1)                 # (90000, 2)
    fig, axes = plt.subplots(1, len(panels), figsize=(4.0 * len(panels), 3.6))
    for ax, (title, predict) in zip(axes, panels):
        z = predict(grid).reshape(xx.shape)
        ax.contourf(xx, yy, z, levels=[-0.5, 0.5, 1.5], colors=["#cfe0f3", "#f6d5c3"])
        ax.scatter(X[y == 0, 0], X[y == 0, 1], s=8, c="#1f5fa8", label="class 0")
        ax.scatter(X[y == 1, 0], X[y == 1, 1], s=8, c="#c4501b", label="class 1")
        ax.set_title(title, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    axes[0].legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def section_moons(smoke=False):
    print("== 0.4  Two moons: linear model vs 2-layer MLP (NumPy, hand-written backward) ==")
    X, y = make_moons(n=120 if smoke else 400)
    Xte, yte = make_moons(n=400, seed=1)
    steps = 200 if smoke else 2000
    W, b = train_linear_numpy(X, y, steps=steps)
    lin_acc = float(((X @ W + b).argmax(1) == y).mean())
    lin_te = float(((Xte @ W + b).argmax(1) == yte).mean())
    print(f"linear model (no hidden layer): train acc {lin_acc:.3f}  test acc {lin_te:.3f}")
    snap_steps = (0, 20, 200, steps)
    p, snaps = train_mlp_numpy(X, y, steps=steps, snapshots=snap_steps)
    for s in snap_steps:
        q = snaps[s]
        print(f"MLP 2->16->2 step {s:4d}: loss {mlp_loss(q, X, y):.4f}  "
              f"train acc {mlp_accuracy(q, X, y):.3f}  test acc {mlp_accuracy(q, Xte, yte):.3f}")
    n_params = sum(v.size for v in p.values())
    print(f"MLP parameters: {n_params}")
    worst = finite_difference_check(init_mlp(16, seed=3), X[:50], y[:50])
    print(f"backward pass vs wiggle-each-knob slopes, max difference: {worst:.2e}")
    if not smoke:
        panels = [(f"linear model (test acc {lin_te:.2f})", lambda G: (G @ W + b).argmax(1))]
        for s in (0, 20, steps):
            q = snaps[s]
            panels.append((f"MLP, step {s} (test acc {mlp_accuracy(q, Xte, yte):.2f})",
                           lambda G, q=q: mlp_forward(q, G)[0].argmax(1)))
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        plot_moons(X, y, panels, FIG_DIR / "00_moons.png")
        print("saved", shown(FIG_DIR / "00_moons.png"))

    # The same network in PyTorch: autograd writes the backward pass for us.
    import torch
    import torch.nn as nn
    torch.manual_seed(0)
    Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y)
    model = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 2))   # 2 -> 16 -> 2
    opt = torch.optim.SGD(model.parameters(), lr=0.5)
    for step in range(steps):
        loss = nn.functional.cross_entropy(model(Xt), yt)   # forward pass + loss
        opt.zero_grad()
        loss.backward()                                     # backward pass (autograd)
        opt.step()                                          # nudge every knob
    with torch.no_grad():
        acc = (model(torch.tensor(Xte, dtype=torch.float32)).argmax(1) == torch.tensor(yte)).float().mean()
    print(f"PyTorch MLP after {steps} steps: loss {loss.item():.4f}  test acc {acc.item():.3f}")


# =============================================================================
# 0.5  MNIST: a real dataset, a real network, one epoch on a CPU
# =============================================================================
def load_mnist(smoke=False):
    """Returns (Xtr, ytr, Xte, yte) as float tensors in [0,1], shape (N, 784)."""
    import torch
    if smoke:  # random stand-in so tests never download anything
        g = torch.Generator().manual_seed(0)
        Xtr = torch.rand(512, 784, generator=g); ytr = torch.randint(0, 10, (512,), generator=g)
        Xte = torch.rand(256, 784, generator=g); yte = torch.randint(0, 10, (256,), generator=g)
        return Xtr, ytr, Xte, yte
    from torchvision import datasets
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tr = datasets.MNIST(DATA_DIR, train=True, download=True)
    te = datasets.MNIST(DATA_DIR, train=False, download=True)
    Xtr = tr.data.reshape(-1, 784).float() / 255.0    # (60000, 784)
    Xte = te.data.reshape(-1, 784).float() / 255.0    # (10000, 784)
    return Xtr, tr.targets, Xte, te.targets


def make_mnist_mlp(hidden=256):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(784, hidden), nn.ReLU(), nn.Linear(hidden, 10))  # 784 -> 256 -> 10


def train_mnist(model, Xtr, ytr, steps=None, epochs=1, batch=64, lr=0.1, seed=0):
    """Plain SGD on shuffled mini-batches. If `steps` is given, cycle the data for that many steps."""
    import torch
    import torch.nn.functional as F
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    n = len(Xtr)
    total = steps if steps is not None else epochs * math.ceil(n / batch)
    perm, pos, losses = torch.randperm(n, generator=g), 0, []
    for step in range(total):
        if pos >= n:
            perm, pos = torch.randperm(n, generator=g), 0
        idx = perm[pos:pos + batch]; pos += batch
        loss = F.cross_entropy(model(Xtr[idx]), ytr[idx])   # (B, 10) logits vs (B,) labels
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    return losses


def evaluate(model, X, y):
    import torch
    with torch.no_grad():
        pred = model(X).argmax(dim=1)
    return float((pred == y).float().mean()), pred


def plot_mistakes(Xte, yte, pred, path, k=10):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    wrong = (pred != yte).nonzero().flatten()[:k]
    fig, axes = plt.subplots(1, k, figsize=(1.35 * k, 1.9))
    for ax, i in zip(axes, wrong.tolist()):
        ax.imshow(Xte[i].reshape(28, 28).numpy(), cmap="gray_r")
        ax.set_title(f"true {int(yte[i])}\nguess {int(pred[i])}", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return wrong.tolist()


def section_mnist(smoke=False):
    import torch
    print("== 0.5  MNIST: 784 -> 256 -> 10 MLP, one epoch, CPU ==")
    torch.manual_seed(0)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    t0 = time.time()
    Xtr, ytr, Xte, yte = load_mnist(smoke)
    print(f"train {tuple(Xtr.shape)}  test {tuple(Xte.shape)}  (loaded in {time.time() - t0:.1f}s)")
    counts = torch.bincount(ytr, minlength=10)
    print("training images per digit:", counts.tolist())
    majority = int(counts.argmax())
    print(f"baseline 'always guess {majority}': test acc {float((yte == majority).float().mean()):.4f}")

    lin = torch.nn.Linear(784, 10)
    t0 = time.time(); train_mnist(lin, Xtr, ytr, epochs=1)
    lin_acc, _ = evaluate(lin, Xte, yte)
    print(f"linear model (784 -> 10, {sum(p.numel() for p in lin.parameters()):,} params), 1 epoch: "
          f"test acc {lin_acc:.4f}  ({time.time() - t0:.1f}s)")

    torch.manual_seed(0)
    model = make_mnist_mlp()
    n_params = sum(p.numel() for p in model.parameters())
    t0 = time.time(); losses = train_mnist(model, Xtr, ytr, epochs=1)
    secs = time.time() - t0
    for s in [0, 100, 300, len(losses) - 1]:
        if s < len(losses):
            print(f"  step {s:4d}  batch loss {losses[s]:.3f}")
    tr_acc, _ = evaluate(model, Xtr, ytr)
    te_acc, pred = evaluate(model, Xte, yte)
    print(f"MLP ({n_params:,} params), 1 epoch = {len(losses)} steps of 64 images, {secs:.1f}s: "
          f"train acc {tr_acc:.4f}  test acc {te_acc:.4f}  -> {int((pred != yte).sum())} of {len(yte)} test images wrong")
    if not smoke:
        conf = torch.zeros(10, 10, dtype=torch.long)
        for t, p_ in zip(yte.tolist(), pred.tolist()):
            conf[t, p_] += 1
        per_class = (conf.diag().float() / conf.sum(1).float())
        print("per-digit test acc:", "  ".join(f"{d}:{a:.3f}" for d, a in enumerate(per_class.tolist())))
        off = conf.clone(); off.fill_diagonal_(0)
        top = torch.topk(off.flatten(), 3)
        print("most common confusions (true->guess, count):",
              ", ".join(f"{i // 10}->{i % 10} ({c})" for c, i in zip(top.values.tolist(), top.indices.tolist())))
        idx = plot_mistakes(Xte, yte, pred, FIG_DIR / "00_mnist_errors.png")
        print("saved", shown(FIG_DIR / "00_mnist_errors.png"), "(test indices", idx, ")")
        t0 = time.time(); train_mnist(model, Xtr, ytr, epochs=9, seed=1)   # 9 more passes = 10 total
        tr10, _ = evaluate(model, Xtr, ytr); te10, _ = evaluate(model, Xte, yte)
        print(f"same MLP after 10 epochs ({time.time() - t0:.1f}s more): train acc {tr10:.4f}  test acc {te10:.4f}")
        # Distribution shift: the same test digits, moved or recoloured. A person would not blink.
        imgs = Xte.reshape(-1, 28, 28)
        for k in (2, 4):
            moved = torch.zeros_like(imgs); moved[:, :, k:] = imgs[:, :, :-k]   # shift right by k pixels
            acc_k, _ = evaluate(model, moved.reshape(-1, 784), yte)
            print(f"  test digits shifted right {k} px: test acc {acc_k:.4f}")
        acc_inv, _ = evaluate(model, 1.0 - Xte, yte)
        print(f"  test digits with colours inverted (white on black -> black on white): test acc {acc_inv:.4f}")
    return te_acc


# =============================================================================
# 0.6  Generalization: polynomials of growing degree on 10 noisy points
# =============================================================================
def make_curve_data(n, seed):
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(-1, 1, n))
    y = np.sin(math.pi * x) + rng.normal(0, 0.2, n)   # true rule: sin(pi x); noise sd 0.2
    return x, y


def poly_fit(x, y, degree):
    """Least-squares polynomial; if there are more knobs than points, the smallest-size exact fit."""
    A = np.vander(x, degree + 1)                      # (n, degree+1): x^d ... x^1 x^0
    return np.linalg.lstsq(A, y, rcond=None)[0]


def poly_mse(coef, x, y):
    return float(np.mean((np.vander(x, len(coef)) @ coef - y) ** 2))


def section_overfit(smoke=False):
    print("== 0.6  Overfitting: 10 training points, polynomials of degree 1..15 ==")
    xtr, ytr = make_curve_data(10, seed=0)
    xte, yte = make_curve_data(1000, seed=1)          # fresh points from the same rule
    print("degree  knobs  train MSE   test MSE")
    rows = []
    for d in [0, 1, 2, 3, 5, 7, 9, 15]:
        c = poly_fit(xtr, ytr, d)
        rows.append((d, poly_mse(c, xtr, ytr), poly_mse(c, xte, yte)))
        print(f"{d:6d}  {d + 1:5d}  {rows[-1][1]:9.4f}  {rows[-1][2]:9.4f}")
    print(f"noise floor (variance of the noise we added): {0.2 ** 2:.4f}")
    if smoke:
        return rows
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    grid = np.linspace(-1, 1, 400)
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    for ax, d in zip(axes[:3], [1, 3, 9]):
        c = poly_fit(xtr, ytr, d)
        ax.plot(grid, np.sin(math.pi * grid), color="#999999", lw=1, ls="--", label="true rule")
        ax.plot(grid, np.vander(grid, d + 1) @ c, color="#c4501b", lw=2, label=f"degree {d} fit")
        ax.scatter(xtr, ytr, color="#1f5fa8", zorder=3, label="10 training points")
        ax.set_ylim(-2, 2)
        ax.set_title(f"degree {d}: train {poly_mse(c, xtr, ytr):.3f}, test {poly_mse(c, xte, yte):.3f}",
                     fontsize=10)
        ax.legend(fontsize=7, loc="lower right")
    ds = [r[0] for r in rows]
    floor = 1e-4                                      # draw "exactly zero" at the bottom edge
    axes[3].plot(ds, [max(r[1], floor) for r in rows], "o-", color="#1f5fa8",
                 label="train MSE (bottom edge = 0)")
    axes[3].plot(ds, [r[2] for r in rows], "s-", color="#c4501b", label="test MSE")
    axes[3].axhline(0.04, color="#999999", ls=":", lw=1, label="noise floor 0.04")
    axes[3].set_yscale("log"); axes[3].set_ylim(floor * 0.8, 200)
    axes[3].set_xlabel("polynomial degree (knobs - 1)")
    axes[3].set_title("error vs capacity", fontsize=10); axes[3].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "00_overfit.png", dpi=110)
    plt.close(fig)
    print("saved", shown(FIG_DIR / "00_overfit.png"))
    return rows


# =============================================================================
# 0.8  Compute: the matrix multiply is the atom
# =============================================================================
def time_matmul(n, repeats=3, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, n), dtype=np.float32)
    B = rng.standard_normal((n, n), dtype=np.float32)
    A @ B                                             # warm-up
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter(); A @ B; best = min(best, time.perf_counter() - t0)
    return best, 2 * n ** 3 / best / 1e9              # seconds, GFLOP/s


def python_loop_matmul(n, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, n)).tolist(); B = rng.standard_normal((n, n)).tolist()
    t0 = time.perf_counter()
    C = [[sum(A[i][k] * B[k][j] for k in range(n)) for j in range(n)] for i in range(n)]
    secs = time.perf_counter() - t0
    return secs, 2 * n ** 3 / secs / 1e9, C


def section_matmul(smoke=False):
    print(f"== 0.8  Matrix multiply on this CPU (NumPy float32, OMP_NUM_THREADS="
          f"{os.environ.get('OMP_NUM_THREADS', 'unset')}) ==")
    n_py = 32 if smoke else 128
    secs, gf, _ = python_loop_matmul(n_py)
    print(f"pure-Python triple loop  n={n_py:4d}: {secs * 1e3:9.1f} ms  {gf:8.3f} GFLOP/s")
    print("     n   FLOPs (2n^3)      time      GFLOP/s")
    sizes = [64, 128] if smoke else [256, 512, 1024, 2048, 4096]
    out = []
    for n in sizes:
        secs, gf = time_matmul(n)
        out.append((n, secs, gf))
        print(f"{n:6d}  {2 * n ** 3:13.3e}  {secs * 1e3:8.1f} ms  {gf:9.1f}")
    # How many FLOPs did the 0.5 MNIST MLP need? Count the matmuls.
    fwd = 2 * (784 * 256 + 256 * 10)                  # one multiply + one add per weight, per image
    n_params = 784 * 256 + 256 + 256 * 10 + 10
    per_epoch = 3 * fwd * 60000                       # backward costs about 2x forward (Chapter 22.5)
    print(f"MNIST MLP: {n_params:,} parameters, forward pass {fwd:,} FLOPs per image")
    print(f"one training epoch ~ 3 x forward x 60,000 images = {per_epoch:.2e} FLOPs")
    gpt3 = 3.14e23                                    # GPT-3 175B, Brown et al. 2020, Table D.1
    print(f"GPT-3's training compute (3.14e23, from its paper) / one MNIST epoch = {gpt3 / per_epoch:.1e}")
    return out


# =============================================================================
# 🔬 The chapter experiment: does more data help, and by how much?
# =============================================================================
def section_datasize(smoke=False):
    import torch
    print("== 🔬  MNIST test accuracy vs training-set size, at two compute budgets ==")
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    Xtr, ytr, Xte, yte = load_mnist(smoke)
    sizes = [64, 256, 512] if smoke else [1000, 10000, 60000]
    seeds = [0] if smoke else [0, 1, 2]
    budgets = [20] if smoke else [938, 9380]          # 938 steps x 64 images = one pass over 60k
    rows = []
    for steps in budgets:
        for n in sizes:
            for seed in seeds:
                g = torch.Generator().manual_seed(100 + seed)
                sub = torch.randperm(len(Xtr), generator=g)[:n]      # a random subset of size n
                torch.manual_seed(seed)
                model = make_mnist_mlp()
                t0 = time.time()
                train_mnist(model, Xtr[sub], ytr[sub], steps=steps, seed=seed)
                tr_acc, _ = evaluate(model, Xtr[sub], ytr[sub])
                te_acc, _ = evaluate(model, Xte, yte)
                rows.append({"steps": steps, "train_size": n, "seed": seed, "train_acc": round(tr_acc, 4),
                             "test_acc": round(te_acc, 4), "seconds": round(time.time() - t0, 1)})
                print(f"steps={steps:5d} n={n:6d} seed={seed}  train acc {tr_acc:.4f}  "
                      f"test acc {te_acc:.4f}  ({rows[-1]['seconds']}s)")
    print(f"\n| SGD steps | training images | test acc (mean of {len(seeds)} seeds) | spread (max-min) | train acc (mean) |")
    print("|---|---|---|---|---|")
    summary = {}
    for steps in budgets:
        for n in sizes:
            te = [r["test_acc"] for r in rows if r["train_size"] == n and r["steps"] == steps]
            tr = [r["train_acc"] for r in rows if r["train_size"] == n and r["steps"] == steps]
            summary[(steps, n)] = (float(np.mean(te)), max(te) - min(te), float(np.mean(tr)))
            print(f"| {steps:,} | {n:,} | {np.mean(te):.4f} | {max(te) - min(te):.4f} | {np.mean(tr):.4f} |")
    if smoke:
        return rows
    RESEARCH_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESEARCH_DIR / "datasize.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.8, 3.9))
    colors = {budgets[0]: "#c4501b", budgets[1]: "#1f5fa8"}
    for steps in budgets:
        c = colors[steps]
        for r in rows:
            if r["steps"] == steps:
                ax.scatter(r["train_size"], 100 * (1 - r["test_acc"]), color=c, s=12, alpha=0.6, zorder=3)
        ax.plot(sizes, [100 * (1 - summary[(steps, n)][0]) for n in sizes], "o-", color=c,
                label=f"test error, {steps:,} steps")
        ax.plot(sizes, [max(100 * (1 - summary[(steps, n)][2]), 0.01) for n in sizes], "s:", color=c,
                label=f"training error, {steps:,} steps")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("training images (log scale)"); ax.set_ylabel("error rate, % (log scale)")
    ax.set_title("MLP 784-256-10 on MNIST, 3 seeds per point\n(a training error of 0 is drawn at 0.01%)", fontsize=9)
    ax.legend(fontsize=7); ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    for path in [RESEARCH_DIR / "datasize.png", FIG_DIR / "00_datasize.png"]:
        fig.savefig(path, dpi=110)
    plt.close(fig)
    print("saved " + ", ".join(shown(p) for p in [RESEARCH_DIR / "datasize.csv", RESEARCH_DIR / "datasize.png", FIG_DIR / "00_datasize.png"]))
    return rows


SECTIONS = {
    "line": section_line, "bigram": section_bigram, "stack": section_stack, "moons": section_moons,
    "mnist": section_mnist, "overfit": section_overfit, "matmul": section_matmul,
    "datasize": section_datasize,
}


def main():
    global FIG_DIR, RESEARCH_DIR
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--section", default="all", choices=list(SECTIONS) + ["all"])
    ap.add_argument("--smoke", action="store_true", help="tiny sizes, no download, no figures")
    ap.add_argument("--out", type=Path, help="write generated artifacts here instead of the author reference paths")
    args = ap.parse_args()
    if args.out is not None:
        FIG_DIR = RESEARCH_DIR = args.out
        args.out.mkdir(parents=True, exist_ok=True)
    names = list(SECTIONS) if args.section == "all" else [args.section]
    for name in names:
        t0 = time.time()
        SECTIONS[name](smoke=args.smoke)
        print(f"[{name} took {time.time() - t0:.1f}s]\n")


if __name__ == "__main__":
    main()
