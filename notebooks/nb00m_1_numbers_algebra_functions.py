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
# # Notebook 0m-1: Numbers, algebra and functions, in Python
#
# Companion to [Math Foundations 1: Numbers, algebra and functions](../tutorial/00_math_foundations_1_numbers_algebra_functions.md).
# The lesson's code lives in `code/math/math1.py`: one function per numbered item (`item_numbers`, `item_equations`, ...), collected in the dictionary `ITEMS`, a `run_item(name)` that runs one and returns what it printed, and `geometric_rows(counts)`, the exact-versus-float geometric-series table behind the lesson's convergence experiment. This notebook imports that file (nothing is copied), runs its items, and rebuilds each idea with numbers you can change and plots.
#
# **What you can tinker with**
# - expressions where sign and grouping matter (`-2**2` versus `(-2)**2`)
# - the counts and rates of a weighted average
# - the coefficients of a linear equation, solved step by step and checked by substitution
# - a function's formula and inputs: its table, graph and domain
# - two functions to compose, in both orders, and an inverse
# - the targets of a two-term squared loss: where its minimum is (completing the square, plotted)
# - logits for a numerically stable softmax
# - probabilities whose product underflows, versus the sum of their logs
# - the term counts of the geometric series: exact tail versus float32 and float64 (plotted)
# - an angle for rotating a point with complex multiplication (plotted)
# - sequence lengths for attention's quadratic cost
#
# Every value you can change is marked `# <- edit me`.
#
# **Run time:** about three seconds on a laptop CPU. Nothing is written to disk (the lesson's `experiment()` writes files when `save=True`; this notebook only calls `geometric_rows`).
#
# **How to use each step.** Each code cell is preceded by what it does, a **Say it aloud** line, and a **Predict first** prompt: write the prediction on paper before running. After the cell, **What to notice** says what the output means.

# %% [markdown]
# ## Step 0: import the lesson's code
#
# **Say it aloud:** `m1.run_item("numbers")` is "run the lesson's item called numbers and give me what it printed".

# %%
import sys
sys.path.insert(0, "../code/math")
sys.path.insert(0, ".")

import inspect
from fractions import Fraction

import numpy as np
import matplotlib.pyplot as plt
import math1 as m1
# %matplotlib inline

print("items in the lesson:", len(m1.ITEMS))


def show_item(name):
    """Print the lesson's item function source, then what it prints."""
    print(f"--- item '{name}': the program ---")
    print(inspect.getsource(m1.ITEMS[name]))
    print("--- what it prints ---")
    print(m1.run_item(name), end="")


# %% [markdown]
# ## Step 1 (item 1): exact numbers and stored floats
#
# `Fraction` keeps a rational number exactly. A float stores the nearest binary value, so `0.1 + 0.2` is not exactly `0.3`, and adding a tiny number to a huge one can lose it entirely.
#
# **Say it aloud:** `(a + b) + c` versus `a + (b + c)` is "group a and b first" versus "group b and c first".
#
# **Predict first:** with `a = 1e16`, `b = -1e16`, `c = 1`, do the two groupings agree?

# %%
show_item("numbers")
big = 1e16                              # <- edit me (try 1e15)
print(f"\nwith big = {big:g}: (big - big) + 1 = {(big - big) + 1},  big + (-big + 1) = {big + (-big + 1)}")
print(f"gap between neighbouring floats near big: np.spacing(big) = {np.spacing(big)}")

# %% [markdown]
# **What to notice.** Exact arithmetic obeys the familiar laws; float arithmetic only approximately does. The last line prints the gap between neighbouring floats near `big`. When that gap is bigger than 1, `-big + 1` has no float of its own and rounds back to `-big`, so the 1 is lost. Try `big = 1e15`: the gap drops below 1 and both groupings agree.

# %% [markdown]
# ## Step 2 (item 3): sign and grouping
#
# In Python (and in standard notation) the power binds tighter than the minus sign: `-2**2` means `-(2**2)`. Parentheses decide.
#
# **Say it aloud:** `-2**2` is "negative of two squared"; `(-2)**2` is "negative two, squared".
#
# **Predict first:** what does `-4 * (3 - 8) - (-2)**2` evaluate to? Work it inside out on paper.

# %%
show_item("signed")
expr_steps = [("3 - 8", 3 - 8), ("-4 * (3 - 8)", -4 * (3 - 8)), ("(-2)**2", (-2) ** 2), ("-4 * (3 - 8) - (-2)**2", -4 * (3 - 8) - (-2) ** 2)]
print()
for text, value in expr_steps:
    print(f"{text:>24} = {value}")

# %% [markdown]
# **What to notice.** Writing each inner value down, as the second printout does, is the reliable way to evaluate a nested expression.

# %% [markdown]
# ## Step 3 (item 5): a weighted average keeps the counts
#
# Two groups: `n1` items with rate `r1` and `n2` items with rate `r2`. The overall rate weights each rate by its group size. The plain average of the two rates treats the groups as equal in size.
#
# **Say it aloud:** `np.average([r1, r2], weights=[n1, n2])` is "the average of the rates, weighted by the counts".
#
# **Predict first:** is the overall rate nearer `r1` or `r2`?

# %%
n1, r1 = 10, 0.8                        # <- edit me
n2, r2 = 40, 0.5                        # <- edit me

weighted = np.average([r1, r2], weights=[n1, n2])
print(f"successes: {n1}*{r1} + {n2}*{r2} = {n1 * r1 + n2 * r2:g} out of {n1 + n2}")
print(f"weighted average = {weighted:.4f};  plain average of the two rates = {(r1 + r2) / 2:.4f}")
print()
show_item("percent")

# %% [markdown]
# **What to notice.** The larger group pulls the overall rate towards its own rate. Report the plain average only if you mean "each group counts once".

# %% [markdown]
# ## Step 4 (item 7): solving `a*x + b = c` one legal move at a time
#
# Each step does the same thing to both sides, so the two sides stay equal: subtract `b`, then divide by `a` (allowed only if `a` is not zero). Finally substitute the answer back in to check.
#
# **Say it aloud:** `x = (c - b) / a` is "x equals c minus b, over a".
#
# **Predict first:** for `3x + 5 = 26`, what is `x`? What goes wrong if `a = 0`?

# %%
a, b, c = Fraction(3), Fraction(5), Fraction(26)   # <- edit me

print(f"start:            {a}*x + {b} = {c}")
print(f"subtract {b}:      {a}*x = {c - b}")
if a != 0:
    x = (c - b) / a
    print(f"divide by {a}:      x = {x}")
    print(f"check: {a}*{x} + {b} = {a * x + b}  (should be {c}) -> {a * x + b == c}")
elif b == c:
    print("a = 0 and b = c: every x works")
else:
    print("a = 0 and b != c: no x works")
print()
show_item("equations")

# %% [markdown]
# **What to notice.** The check by substitution is part of the solution, not an extra. When `a = 0` you may not divide; the equation then has every real number or no number as solutions, which the lesson's last printed lines classify.

# %% [markdown]
# ## Step 5 (item 13): a function as a table and a graph
#
# A function assigns one output to each allowed input. A table of `(x, f(x))` pairs and a graph are two pictures of the same assignment. The **domain** is the set of allowed inputs; the **range** is the set of outputs that actually occur.
#
# **Say it aloud:** `f(x) = x**2` is "f of x equals x squared".
#
# **Predict first:** for inputs -2 to 2, how many *different* outputs does `x**2` produce?

# %%
f = lambda x: x ** 2                    # <- edit me (try np.sqrt(x), and see the domain warning handled below)
xs_table = np.array([-2, -1, 0, 1, 2], float)   # <- edit me

with np.errstate(invalid="ignore"):
    ys = f(xs_table)
print("pairs:", list(zip(xs_table.tolist(), ys.tolist())))
print("distinct outputs:", sorted(set(ys[~np.isnan(ys)].tolist())))
if np.isnan(ys).any():
    print("inputs outside the domain (output nan):", xs_table[np.isnan(ys)].tolist())
xs = np.linspace(xs_table.min() - 0.5, xs_table.max() + 0.5, 200)
with np.errstate(invalid="ignore"):
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot(xs, f(xs)); ax.plot(xs_table, ys, "o")
ax.grid(alpha=.3); ax.set_xlabel("x"); ax.set_ylabel("f(x)"); plt.tight_layout(); plt.show()
print()
show_item("functions")

# %% [markdown]
# **What to notice.** Different inputs can share an output (`-2` and `2`), so the squaring function cannot be undone without extra information (a sign). That is why an inverse needs a one-to-one function.

# %% [markdown]
# ## Step 6 (item 14): composition, order matters; inverses undo
#
# `g(f(x))` means "apply `f` first, then `g`". Swapping the order usually changes the answer. An **inverse** `f_inv` undoes `f`: `f_inv(f(x)) == x` for every allowed `x`.
#
# **Say it aloud:** `g(f(x))` is "g of f of x".
#
# **Predict first:** with `f(x) = x + 1` and `g(x) = 2x`, is `g(f(3))` equal to `f(g(3))`?

# %%
f = lambda x: x + 1                     # <- edit me
g = lambda x: 2 * x                     # <- edit me
f_inv = lambda y: y - 1                 # <- edit me (the inverse of f)
x0 = 3                                  # <- edit me

print(f"f({x0}) = {f(x0)},  g(f({x0})) = {g(f(x0))}")
print(f"g({x0}) = {g(x0)},  f(g({x0})) = {f(g(x0))}")
print("f_inv(f(x)) == x for x in -3..3:", all(f_inv(f(x)) == x for x in range(-3, 4)))
print()
show_item("composition")

# %% [markdown]
# **What to notice.** A neural network layer stack is a composition: the order of layers is part of the model.

# %% [markdown]
# ## Step 7 (items 15 and 19): a squared loss, its minimum, and completing the square
#
# A loss `L(theta) = (theta - t1)**2 + (theta - t2)**2` penalises distance from two targets. Completing the square rewrites it as `2*(theta - m)**2 + constant` with `m = (t1 + t2) / 2`, which shows the minimum is at the midpoint and equals the constant.
#
# **Say it aloud:** `2*(theta - m)**2 + k` is "two times theta minus m, squared, plus k".
#
# **Predict first:** with targets 2 and 6, where is the minimum and what is the minimum loss?

# %%
t1, t2 = 2.0, 6.0                       # <- edit me

m = (t1 + t2) / 2
k = (t1 - m) ** 2 + (t2 - m) ** 2
theta = np.linspace(min(t1, t2) - 2, max(t1, t2) + 2, 401)
L = (theta - t1) ** 2 + (theta - t2) ** 2
print(f"completed square: 2*(theta - {m})**2 + {k}")
print("the two forms agree on the grid:", np.allclose(L, 2 * (theta - m) ** 2 + k))
print(f"grid minimum at theta = {theta[L.argmin()]:.3f}, loss {L.min():.3f}")
fig, ax = plt.subplots(figsize=(5, 3))
ax.plot(theta, L); ax.plot([m], [k], "ro"); ax.axvline(t1, ls=":", color="gray"); ax.axvline(t2, ls=":", color="gray")
ax.set_xlabel("theta"); ax.set_ylabel("loss"); ax.grid(alpha=.3); plt.tight_layout(); plt.show()
print()
show_item("quadratics")

# %% [markdown]
# **What to notice.** The minimiser of a sum of squared distances is the mean of the targets. That is why "fit by least squares" and "take the average" are the same thing in the simplest case.

# %% [markdown]
# ## Step 8 (item 21): exponentials overflow; a stable softmax shifts first
#
# `exp(1000)` is too large for a float (it becomes `inf`). Softmax `exp(z_i) / sum exp(z_j)` does not change if you subtract the same number from every `z_i`, so subtract the maximum first: the largest exponent becomes `exp(0) = 1` and nothing overflows.
#
# **Say it aloud:** `np.exp(z - z.max())` is "e to the z minus its maximum".
#
# **Predict first:** do the logits `[1000, 1000 + log 2]` give the same softmax as `[0, log 2]`?

# %%
z = np.array([0.0, np.log(2)]) + 1000   # <- edit me
with np.errstate(over="ignore", invalid="ignore"):
    naive = np.exp(z) / np.exp(z).sum()
w = np.exp(z - z.max())
print("naive softmax:", naive)
print("stable softmax:", w / w.sum())
print()
show_item("exponentials")

# %% [markdown]
# **What to notice.** The naive version gives `nan` (infinity over infinity); the shifted version gives the right answer, the same as for `[0, log 2]`. Every real softmax implementation does this shift.

# %% [markdown]
# ## Step 9 (item 23): multiply probabilities, or add their logs
#
# The probability of a whole sequence is the product of its token probabilities, which quickly becomes too small for a float (underflow to 0). Taking logs turns the product into a sum, which stays representable. The negative log, averaged per token, is the loss language models minimise.
#
# **Say it aloud:** `-np.log(p).sum()` is "minus the sum of the logs of the probabilities".
#
# **Predict first:** with 2000 tokens each of probability 0.5, does the product survive as a float64?

# %%
p_token, n_tokens = 0.5, 2000           # <- edit me
probs = np.full(n_tokens, p_token)
print(f"product of {n_tokens} probabilities: {probs.prod()}")
print(f"sum of log2 probabilities: {np.log2(probs).sum():.1f}  (so the product is 2 to that power)")
print(f"mean negative log (nats per token): {-np.log(probs).mean():.6f}")
print()
show_item("logloss")

# %% [markdown]
# **What to notice.** The product underflows to exactly zero, losing all information, while the log-sum is an ordinary number. Losses are computed in log space for this reason.

# %% [markdown]
# ## Step 10 (item 25 and the 🔬 Do section): a geometric series, exactly and in floats
#
# `1 + 1/2 + 1/4 + ...` approaches 2; after `n` terms the exact gap below 2 is `2**(1 - n)`. `m1.geometric_rows(counts)` adds the terms in float32 and float64 and compares with the exact `Fraction` sum. At some point the next term is too small to change the float sum.
#
# **Say it aloud:** `sum(r**k for k in range(n))` is "the sum of r to the k, for k from zero to n minus one".
#
# **Predict first:** after how many terms does float32 stop getting closer to 2? float64?

# %%
counts = (4, 8, 16, 24, 25, 32, 53, 54, 64)   # <- edit me (positive whole numbers)
rows = m1.geometric_rows(counts)
print(f"{'terms':>5} {'exact gap':>12} {'float32 gap':>12} {'float64 gap':>12}")
for r in rows:
    print(f"{r['terms']:>5} {float(Fraction(r['exact_tail'])):>12.3e} {r['float32_gap']:>12.3e} {r['float64_gap']:>12.3e}")
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.semilogy([r["terms"] for r in rows], [float(Fraction(r["exact_tail"])) for r in rows], "k-", label="exact gap")
for key, mk in (("float32", "o"), ("float64", "x")):
    pos = [r for r in rows if r[key + "_gap"] > 0]
    ax.semilogy([r["terms"] for r in pos], [r[key + "_gap"] for r in pos], mk, label=f"{key} gap (zero gaps not drawn)")
ax.set_xlabel("terms added"); ax.set_ylabel("distance below 2"); ax.legend(fontsize=8); ax.grid(alpha=.3, which="both")
plt.tight_layout(); plt.show()
print()
show_item("series")

# %% [markdown]
# **What to notice.** Each float format follows the exact gap until it runs out of bits; after that the sum stops changing (or rounds to exactly 2, a zero gap, which a log plot cannot draw). The exact gap keeps halving forever. The lesson's 🔬 Do section turns this into a prediction you can test for other ratios.

# %% [markdown]
# ## Step 11 (items 30 and 31): rotating a point with complex numbers
#
# The point `(x, y)` is the complex number `x + y*1j`. Multiplying by `exp(1j * theta)` rotates it by angle `theta` (in radians) about the origin without changing its length. Rotary position embeddings (RoPE) rotate pairs of features exactly this way.
#
# **Say it aloud:** `z * np.exp(1j * theta)` is "z times e to the i theta".
#
# **Predict first:** what does a rotation by `pi / 2` (a quarter turn) do to `3 + 4j`?

# %%
z = 3 + 4j                              # <- edit me
theta = np.pi / 2                       # <- edit me (radians)
steps = 4                               # <- edit me (how many repeated rotations to draw)

pts = [z * np.exp(1j * theta * k) for k in range(steps + 1)]
for k, w_ in enumerate(pts):
    print(f"after {k} rotations: {w_.real:+.4f} {w_.imag:+.4f}j   length {abs(w_):.4f}")
fig, ax = plt.subplots(figsize=(3.8, 3.8))
for k, w_ in enumerate(pts):
    ax.annotate("", xy=(w_.real, w_.imag), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=plt.cm.viridis(k / max(steps, 1)), lw=2))
r_ = abs(z) * 1.2
ax.set_xlim(-r_, r_); ax.set_ylim(-r_, r_); ax.set_aspect("equal"); ax.grid(alpha=.3)
ax.set_title("repeated rotation by theta (dark = start)", fontsize=10)
plt.tight_layout(); plt.show()
print()
show_item("complex")

# %% [markdown]
# **What to notice.** The length never changes; only the angle does. Four quarter turns bring the point back to the start.

# %% [markdown]
# ## Step 12 (item 32): attention's quadratic cost
#
# Self-attention compares every token with every token: `n * n` pairs for a sequence of length `n`. With a causal mask only the pairs `j <= i` are needed: `n * (n + 1) / 2`, still growing like `n**2`.
#
# **Say it aloud:** "doubling the sequence length quadruples the number of pairs".
#
# **Predict first:** going from 1024 to 4096 tokens multiplies the pair count by how much?

# %%
lengths = [256, 1024, 4096]             # <- edit me
for n in lengths:
    print(f"n = {n:>5}: all pairs n**2 = {n * n:>11,}   causal pairs n(n+1)/2 = {n * (n + 1) // 2:>11,}")
print(f"ratio of all pairs, last / first: {lengths[-1] ** 2 / lengths[0] ** 2:g}")
print()
show_item("growth")

# %% [markdown]
# **What to notice.** Lengths grow by 4x per row, pair counts by 16x. This is why long-context models need efficient attention (Chapter 25).

# %% [markdown]
# ## Try it
#
# Predict first, then run the worked answer.
#
# **Try it 1 (Step 4).** Solve `5x - 7 = 2x + 8`. First collect `x` on one side by hand, then check.

# %%
x = Fraction(8 + 7, 5 - 2)
print("x =", x, "| left side", 5 * x - 7, "| right side", 2 * x + 8)

# %% [markdown]
# **Try it 2 (Step 7).** For targets 1, 4 and 10 (three terms), predict where the minimum of the summed squared distances is.

# %%
targets = np.array([1., 4., 10.])
th = np.linspace(0, 11, 1101)
Ls = ((th[:, None] - targets) ** 2).sum(axis=1)
print("grid minimum at", th[Ls.argmin()], "| mean of the targets", targets.mean())

# %% [markdown]
# **Try it 3 (Step 8).** Compute the stable softmax of `[2, 1, 0] + 500`.

# %%
zz = np.array([2., 1., 0.]) + 500
ww = np.exp(zz - zz.max())
print("softmax:", ww / ww.sum(), "| same as for [2, 1, 0]:", np.allclose(ww / ww.sum(), np.exp([2., 1., 0.]) / np.exp([2., 1., 0.]).sum()))

# %% [markdown]
# **Try it 4 (Step 11).** Rotate `1 + 0j` by `pi / 3` six times. Predict where it ends.

# %%
w6 = (1 + 0j) * np.exp(1j * np.pi / 3) ** 6
print(f"after six sixth-turns: {w6.real:.6f} {w6.imag:+.6f}j  (back at the start, up to rounding)")
