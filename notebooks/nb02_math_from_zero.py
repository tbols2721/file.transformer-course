# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Notebook 2: Math from zero, interactively
#
# Companion to [Chapter 2: Math from zero](../tutorial/02_math_from_zero.md).
# Every cell below reproduces a worked example from the chapter and then lets you change the numbers.
#
# **What you can tinker with**
# - the vectors in §2.2–2.3 (lengths, dot products, cosine similarity)
# - matrix shapes in §2.5–2.6: see exactly when `@` works and when it does not
# - the **temperature** of softmax (§2.9): `T` in the softmax cell
# - the learning rate, start point and loss function of **gradient descent** (§2.11), with the path plotted
# - the chain-rule example (§2.10), checked numerically and by PyTorch autograd
#
# Run the cells top to bottom (`Shift+Enter`). Nothing here needs a GPU; everything runs in well under a second.

# %%
import sys
sys.path.insert(0, "../code")          # the tutorial's code lives one folder up
sys.path.insert(0, ".")                # nbhelpers.py sits next to this notebook

import numpy as np
import matplotlib.pyplot as plt
from nbhelpers import load_module

attn = load_module("01_attention_numpy.py")   # we reuse its softmax() (Chapter 2.9 / 6)
softmax = attn.softmax
np.set_printoptions(precision=3, suppress=True)
# %matplotlib inline

# %% [markdown]
# ## 2.2–2.3 Vectors and the dot product
#
# Edit `a` and `b`. The dot product is the sum of element-wise products; divided by the two lengths it becomes the cosine of the angle between them (1 = same direction, 0 = perpendicular, −1 = opposite).

# %%
a = np.array([1.0, 2.0, 3.0])          # <- edit me
b = np.array([4.0, -1.0, 0.5])         # <- edit me

print("a + b      =", a + b)
print("2 * a      =", 2 * a)
print("|a|        =", np.linalg.norm(a), "  (sqrt of", (a * a).sum(), ")")
print("a . b      =", a @ b, "  = sum of", a * b)
cos = (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
print(f"cosine(a,b) = {cos:.4f}  -> angle {np.degrees(np.arccos(cos)):.1f} degrees")

# %% [markdown]
# ## 2.5–2.6 Matrix shapes
#
# `(m, n) @ (n, p) -> (m, p)`: the inner dimensions must match. Change the shapes and watch which products are legal. Entry `(i, j)` of the result is the dot product of row `i` of the left matrix with column `j` of the right one.

# %%
rng = np.random.default_rng(0)
A = rng.integers(1, 4, size=(2, 3)).astype(float)     # <- try (3, 3) or (4, 2)
B = rng.integers(1, 4, size=(3, 4)).astype(float)     # <- try (2, 4)

print("A", A.shape, "\n", A)
print("B", B.shape, "\n", B)
for name, left, right in [("A @ B", A, B), ("B @ A", B, A), ("A @ A.T", A, A.T)]:
    try:
        out = left @ right
        print(f"{name}: {left.shape} @ {right.shape} -> {out.shape}")
    except ValueError as e:
        print(f"{name}: {left.shape} @ {right.shape} -> ERROR: {e}")
C = A @ B
i, j = 1, 2
print(f"\nC[{i},{j}] = row {i} of A . column {j} of B = {A[i]} . {B[:, j]} = {A[i] @ B[:, j]}  (C[{i},{j}] = {C[i, j]})")

# %% [markdown]
# ## 2.9 Softmax, with a temperature knob
#
# The chapter's example is `scores = [2.0, 1.0, 0.1]`, giving `p = [0.659, 0.242, 0.099]`. Dividing the scores by a **temperature** `T` before the softmax is the knob every chat model exposes: `T -> 0` makes the largest score take everything; `T -> infinity` makes the distribution uniform. The paper's `1/sqrt(d_k)` (§3.2.1) is a fixed temperature of `sqrt(d_k)`.
#
# Change `T` (and the scores) and re-run.

# %%
scores = np.array([2.0, 1.0, 0.1])    # <- edit me
T = 1.0                                # <- the temperature: try 0.1, 0.5, 2, 10

p = softmax(scores / T)
print(f"T = {T}:  softmax(scores / T) = {p}   sum = {p.sum():.3f}")
print("shift invariance: softmax(scores + 100) =", softmax(scores + 100))
masked = scores.copy(); masked[1] = -np.inf
print("masking with -inf (used for padding and 'no looking ahead'):", softmax(masked))

# a sweep, so you can see the whole range at once
Ts = [0.1, 0.3, 0.5, 1.0, 2.0, 5.0, 20.0]
fig, ax = plt.subplots(figsize=(6.5, 3))
width = 0.8 / len(Ts)
for n, t in enumerate(Ts):
    ax.bar(np.arange(len(scores)) + n * width, softmax(scores / t), width, label=f"T={t}")
ax.set_xticks(np.arange(len(scores)) + 0.4 - width / 2)
ax.set_xticklabels([f"score {s}" for s in scores])
ax.set_ylabel("probability")
ax.set_title("softmax(scores / T): low T sharpens, high T flattens", fontsize=10)
ax.legend(fontsize=7, ncol=2)
plt.show()

# %% [markdown]
# ## 2.11 Gradient descent on a 1-D loss
#
# The chapter minimises `L(w) = (w - 3)^2` from `w = 0` with learning rate `0.1`. The slope is `2(w - 3)`.
# Edit the learning rate: `0.1` creeps, `0.5` lands in one step, `0.9` overshoots and bounces, `1.1` **diverges**.
# You can also edit the loss itself (keep `loss` and `grad` consistent, or set `grad = None` to use a numerical slope).

# %%
def loss(w):
    return (w - 3) ** 2                 # <- edit me (e.g. (w - 3)**2 + 2*np.sin(3*w) has local minima)

def grad(w):
    return 2 * (w - 3)                  # <- its derivative; set grad = None to estimate it numerically

lr = 0.1                                # <- the learning rate eta
w0 = 0.0                                # <- starting point
steps = 12                              # <- how many steps to show

if grad is None:
    def grad(w, h=1e-6):
        return (loss(w + h) - loss(w - h)) / (2 * h)

w, path = w0, [w0]
print(f"{'step':>4} {'w':>8} {'L(w)':>9} {'slope':>9} {'update':>9}")
for step in range(steps):
    g = grad(w)
    print(f"{step:4d} {w:8.3f} {loss(w):9.3f} {g:9.3f} {-lr * g:9.3f}")
    w = w - lr * g
    path.append(w)
print(f"{steps:4d} {w:8.3f} {loss(w):9.3f}")

path = np.array(path)
lo, hi = min(path.min(), 3) - 1.5, max(path.max(), 3) + 1.5
ws = np.linspace(lo, hi, 400)
fig, ax = plt.subplots(figsize=(6.5, 3.4))
ax.plot(ws, loss(ws), color="#555", lw=1.2, label="L(w)")
ax.plot(path, loss(path), "-o", color="#2a78d6", ms=4, lw=1.2, label=f"gradient descent, lr={lr}")
ax.annotate("start", (path[0], loss(path[0])), textcoords="offset points", xytext=(5, 5), fontsize=8)
ax.set(xlabel="w", ylabel="loss", title="each step moves against the slope", ylim=(-0.5, loss(ws).max()))
ax.legend(fontsize=8)
plt.show()

# %% [markdown]
# ## 2.10 The chain rule, checked three ways
#
# The chapter's example: `y = (3x + 1)^2` at `x = 2`. Inner slope `du/dx = 3`, outer slope `dy/du = 2u = 14`, product `42`.
# Below: (1) the hand calculation, (2) a numerical slope, (3) PyTorch autograd, which is nothing more than the chain rule applied automatically (Chapter 4).
# Edit `inner`, `outer` and `x0`.

# %%
import torch

def inner(x):                     # u = g(x)
    return 3 * x + 1              # <- edit me

def outer(u):                     # y = f(u)
    return u ** 2                 # <- edit me

x0 = 2.0                          # <- where to evaluate

# (1) by hand, for the default functions: du/dx = 3, dy/du = 2u
u0 = inner(x0)
print(f"u = inner({x0}) = {u0},  y = outer(u) = {outer(u0)}")
print(f"by hand (default functions): dy/du * du/dx = {2 * u0} * 3 = {2 * u0 * 3}")

# (2) numerically: nudge x by a tiny h
h = 1e-3
num = (outer(inner(x0 + h)) - outer(inner(x0))) / h
print(f"numerical slope with h={h}: {num:.4f}")

# (3) autograd: the chain rule done by the machine
x = torch.tensor(x0, requires_grad=True)
y = outer(inner(x))
y.backward()
print(f"torch autograd dy/dx = {x.grad.item():.4f}")

# %% [markdown]
# ## 2.13 Reading Eq. (1): a one-row attention
#
# One query against three keys: `softmax(q . k_j / sqrt(d_k))` gives the weights, and the output is the weighted sum of the values. This is the whole of the paper's Eq. (1) for a single token; Notebook 6 does the full matrix version by hand.

# %%
q = np.array([1.0, 0.0])                                   # <- the question (d_k = 2)
K = np.array([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]])         # <- three keys
V = np.array([[10.0, 0.0], [0.0, 10.0], [5.0, 5.0]])       # <- three values
d_k = q.shape[0]

scores = K @ q / np.sqrt(d_k)
weights = softmax(scores)
print("scores  q.k_j / sqrt(d_k):", scores)
print("weights softmax(scores):  ", weights, " (sum", weights.sum().round(3), ")")
print("output  sum_j w_j v_j:    ", weights @ V)
