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
# # Neural networks 04 workbench: gradient audits and numerical failures
#
# Companion to [chapter 04](../../prereq/research/neural_networks/04_gradient_audits_and_numerical_failures.md). It follows the chapter's order: two routes to a derivative, forward against central differences in exact arithmetic, the V-shaped error curve (truncation against rounding) with a function and a precision you can change, the tolerance rule, the kink, holding state fixed, and the numerical failures with their repairs.
#
# **How to use each step.** Before each code cell a text cell says what the cell does, gives a **Say it aloud** line, and a **Predict first** prompt. Write your prediction on paper, then run the cell. The cell after it, **What to notice**, says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the step, the function, the point, the precision, the gain. Change one thing at a time and predict the effect before you run.
#
# **Run time:** a few seconds. The notebook uses the standard library, NumPy and Matplotlib. It writes only into a temporary folder that it deletes.

# %% [markdown]
# ## Step 0: set up
#
# This cell imports the libraries, loads the chapter's figure script by its file path, draws the chapter's figures into a temporary folder, and defines `central` and `forward`, the two difference formulas used in every later step.
#
# **Say it aloud:** "central of f at t with step h is f at t plus h, minus f at t minus h, over two h."
#
# **Predict first:** how many figures does the chapter show?

# %%
import importlib.util
import math
import random
import shutil
import tempfile
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "fNN04.py"
spec = importlib.util.spec_from_file_location("fNN04", script)
fNN04 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fNN04)

figure_folder = Path(tempfile.mkdtemp(prefix="pqNN04_"))
figure_paths = {p.name: p for p in fNN04.make(figure_folder)}
# %matplotlib inline


def show(name):
    """Display one of the chapter's figures, freshly drawn."""
    display(Image(filename=str(figure_paths[name])))


def central(f, t, h):
    return (f(t + h) - f(t - h)) / (2 * h)


def forward(f, t, h):
    return (f(t + h) - f(t)) / h


print(len(figure_paths), "figures:", sorted(figure_paths))

# %% [markdown]
# **What to notice.** Five figures. `%matplotlib inline` comes after `make` because `make` switches Matplotlib to a file-only mode.

# %% [markdown]
# ## Step 1: two routes to one derivative
#
# The cell computes the gradient of `L(w, b) = (2w + b − 5)²` by the chain rule and by central differences on copies of the parameter list.
#
# **Say it aloud:** "nudge one coordinate up and down by h; divide the change in loss by two h."
#
# **Predict first:** the two derivatives at `w = 1`, `b = 0`, and whether a step as large as 0.5 gives them exactly.

# %%
theta = [1.0, 0.0]      # <- edit me
h = 0.5                 # <- edit me


def loss(theta):
    w, b = theta
    return (2 * w + b - 5) ** 2


def analytic(theta):
    w, b = theta
    error = 2 * w + b - 5
    return [2 * error * 2, 2 * error * 1]


numerical = []
for r in range(len(theta)):
    plus, minus = list(theta), list(theta)
    plus[r] += h
    minus[r] -= h
    numerical.append((loss(plus) - loss(minus)) / (2 * h))
print("analytic :", analytic(theta))
print("numerical:", numerical)
print("theta afterwards:", theta)

# %% [markdown]
# **What to notice.** `[-12.0, -6.0]` twice: for a quadratic the central difference has no truncation error at any step. `theta` is unchanged because only copies were perturbed.

# %% [markdown]
# ## Step 2: forward against central, exact arithmetic
#
# The cell computes both difference quotients for `1/t` at `t = 1` with exact fractions and prints by which factor each error shrinks when the step is halved. Then it shows the chapter's figure.
#
# **Say it aloud:** "for this function at small steps, halving h approximately halves the forward error and quarters the central error."
#
# **Predict first:** the two factors.

# %%
point = Fraction(1)                 # <- edit me
reciprocal = lambda t: 1 / t
true_slope = -1 / point**2
previous = None
for h in (Fraction(1, 10), Fraction(1, 20), Fraction(1, 40), Fraction(1, 80)):
    fe = forward(reciprocal, point, h) - true_slope
    ce = central(reciprocal, point, h) - true_slope
    ratios = "" if previous is None else f"   factors: forward {float(previous[0] / fe):.3f}, central {float(previous[1] / ce):.3f}"
    print(f"h = {str(h):<5} forward error {float(fe):+.6f}   central error {float(ce):+.6f}{ratios}")
    previous = (fe, ce)
show("NN04_forward_central.png")

# %% [markdown]
# **What to notice.** The forward factor tends to 2 and the central factor to 4. In the right panel the slopes approach 1 and 2 as h shrinks; neither curve is an exact power law over the whole interval.

# %% [markdown]
# ## Step 3: the V-curve, with a function and a precision you can change
#
# The cell measures the relative error of the central difference for a function you choose, at twelve steps, in the precision you choose, and plots it on logarithmic axes beside the model `(|f‴|/6)h² + ε|f|/h`. This plot is drawn live from the values in the cell.
#
# **Say it aloud:** "truncation falls like h squared, rounding rises like one over h, and the best step is near the cube root of epsilon."
#
# **Predict first:** near which step is the minimum for `np.float64`? Where does it move for `np.float32`?

# %%
dtype = np.float64                 # <- edit me: np.float32
t = 0.7                            # <- edit me
f = lambda x: 1 / (1 + x * x)      # <- edit me: for example lambda x: x * x * x
exact = -2 * t / (1 + t * t) ** 2  # <- edit me together with f: the true derivative at t
third = 24 * t * (1 - t * t) / (1 + t * t) ** 4   # <- edit me together with f: the third derivative at t

steps = [10.0**-k for k in range(1, 13)]
errors = []
for h in steps:
    estimate = (f(dtype(t) + dtype(h)) - f(dtype(t) - dtype(h))) / (dtype(2) * dtype(h))
    errors.append(max(abs(float(estimate) - exact) / abs(exact), 1e-18))
eps = float(np.finfo(dtype).eps)
grid = np.array(steps)
fig, ax = plt.subplots(figsize=(7.5, 4.5))
ax.loglog(steps, errors, "o-", label=f"measured, {dtype.__name__}")
ax.loglog(grid, abs(third) / 6 * grid**2 / abs(exact), ":", label="truncation model, slope 2")
ax.loglog(grid, eps * abs(float(f(t))) / grid / abs(exact), "--", label="rounding model, slope -1")
ax.set_xlabel("step h (log scale)")
ax.set_ylabel("relative error (log scale)")
ax.legend()
plt.show()
best = steps[int(np.argmin(errors))]
print("best measured step:", best, "   eps^(1/3) =", f"{eps ** (1 / 3):.1e}")
show("NN04_v_curve.png")

# %% [markdown]
# **What to notice.** For float64 the minimum is at `1e-05` or `1e-06`, near `ε^(1/3) = 6.1e-06`, with an error near `5e-11`. Change `dtype` to `np.float32`: the minimum moves to `1e-02`…`1e-03` and rises to about `2e-5`. These are measurements for this function, not lower bounds on errors for every function. For example, a float32 central difference of `t²` at `t = 2`, `h = 0.5` is exactly 4. The rounding curve is a heuristic, not a proved bound on a whole loss evaluation. The second picture is the chapter's figure with both precisions.

# %% [markdown]
# ## Step 4: absolute, relative and combined tolerance
#
# The cell applies three acceptance tests to pairs (analytic, numerical): an absolute threshold, a relative threshold, and the combined rule `|a − n| ≤ atol + rtol·max(|a|, |n|)`.
#
# **Say it aloud:** "allowed equals a-tol plus r-tol times the larger size."
#
# **Predict first:** which test wrongly accepts the pair `2e-7, 1e-7`, and which wrongly rejects `0, 4e-11`?

# %%
ATOL, RTOL = 1e-8, 1e-5      # <- edit me
pairs = [(1000.0, 1000.004), (2e-7, 1e-7), (0.0, 4e-11), (0.4136, 0.4177)]      # <- edit me
for a, n in pairs:
    if not math.isfinite(a) or not math.isfinite(n):
        raise ValueError("derivatives must be finite")
    difference, scale = abs(a - n), max(abs(a), abs(n))
    print(f"a = {a:<8g} n = {n:<10g} absolute<1e-6: {str(difference < 1e-6):<6} relative<1e-5: "
          f"{str(difference / scale < 1e-5):<6} combined: {difference <= ATOL + RTOL * scale}")

# %% [markdown]
# **What to notice.** The absolute test accepts `2e-7` against `1e-7`, a factor-two error, and rejects the correct large pair. The relative test rejects `0` against rounding noise. The combined rule gets all four right. Nonfinite derivatives must be rejected before comparing distances.

# %% [markdown]
# ## Step 5: a kink
#
# The cell computes the central difference of ReLU at points near zero with step `1e-4`, then with a smaller step, and shows the chapter's figure.
#
# **Say it aloud:** "for ReLU's two linear branches, a stencil that straddles the kink gives a weighted average of the two branch slopes; curved branches can add approximation error."
#
# **Predict first:** the value at `t = 2e-5` for `h = 1e-4`, and for `h = 1e-6`.

# %%
relu = lambda t: max(0.0, t)
for h in (1e-4, 1e-6):      # <- edit me
    print(f"h = {h:g}:", [round(central(relu, t, h), 4) for t in (1.0, 2e-5, 0.0, -2e-5, -1.0)])
show("NN04_kink.png")

# %% [markdown]
# **What to notice.** With `h = 1e-4` the list is `[1.0, 0.6, 0.5, 0.4, 0.0]`: 0.6 and 0.4 are false alarms, since the true slopes there are 1 and 0. With `h = 1e-6` the stencil stays on one side and the values are `[1.0, 1.0, 0.5, 0.0, 0.0]`. Only the point exactly at 0 remains, where no derivative exists.

# %% [markdown]
# ## Step 6: hold the state fixed
#
# The cell checks a loss that contains a random on/off mask, once with a new mask at each evaluation and once with the same mask at both.
#
# **Say it aloud:** "if anything besides one coordinate changes between plus and minus, the difference is divided by a tiny two h and explodes."
#
# **Predict first:** the true derivative is 42 for the mask of seed 7. What order of magnitude does the redrawn-mask version give?

# %%
def masked_loss(theta, generator):
    keep = [generator.random() < 0.5 for _ in range(4)]
    return sum((theta * x) ** 2 for x, k in zip((1.0, 2.0, 3.0, 4.0), keep) if k)


h = 1e-4
shared = random.Random(0)      # <- edit me: the seed
redrawn = (masked_loss(1.0 + h, shared) - masked_loss(1.0 - h, shared)) / (2 * h)
same = (masked_loss(1.0 + h, random.Random(7)) - masked_loss(1.0 - h, random.Random(7))) / (2 * h)
print("mask redrawn between the two evaluations:", round(redrawn, 1))
print("the same mask at both evaluations:       ", round(same, 4))

# %% [markdown]
# **What to notice.** About 25045 against 42.0. The two losses differed by a whole term, and the division by `2e-4` magnified it.

# %% [markdown]
# ## Step 7: overflow in exp and log(0), produced and repaired
#
# The cell evaluates a naive and a stable binary loss for a confidently wrong prediction (target 0, large logit), and a naive and a stable softmax.
#
# **Say it aloud:** "never exponentiate a positive number; compute the loss from the logit, not from the rounded probability."
#
# **Predict first:** at which of the logits 2, 30, 40, 800 does the naive loss fail, and how?

# %%
def naive_loss(z):
    p = 1 / (1 + math.exp(-z))
    return -math.log(1 - p)


def stable_loss(z):
    return max(z, 0.0) + math.log1p(math.exp(-abs(z)))


for z in (2.0, 30.0, 40.0, 800.0):      # <- edit me
    try:
        naive = f"{naive_loss(z):.6f}"
    except (ValueError, OverflowError) as error:
        naive = type(error).__name__
    print(f"z = {z:<6g} naive: {naive:<14} stable: {stable_loss(z):.6f}")

scores = np.array([1000.0, 1001.0, 999.0])      # <- edit me
with np.errstate(over="ignore", invalid="ignore"):
    print("naive softmax: ", np.exp(scores) / np.exp(scores).sum())
shifted = np.exp(scores - scores.max())
print("stable softmax:", (shifted / shifted.sum()).round(6))

# %% [markdown]
# **What to notice.** At 30 the naive loss first differs from the mathematical loss in the third digit after the decimal point (`30.001021` against `30.000000` at this display precision). It raises `ValueError` at 40 and 800 (the probability rounded to exactly 1, so `log(0)`). The stable loss returns 30, 40, 800. The naive softmax is `nan nan nan`; the shifted one is `[0.244728 0.665241 0.090031]`. Avoiding overflow does not make every tiny positive result representable: the stable sigmoid at −1000 still rounds to zero, as the lesson's NN04-10 shows.

# %% [markdown]
# ## Step 8: a saturated sigmoid
#
# The cell starts one neuron confidently wrong (`w = 10`, target 0) and trains it with squared error on the probability and with cross-entropy on the logit. Then it shows the chapter's figure.
#
# **Say it aloud:** "the slope of the sigmoid is p times one minus p; squared error multiplies the error by it, cross-entropy does not."
#
# **Predict first:** after 1000 updates at rate 1, where is `w` in each run?

# %%
start, rate, updates = 10.0, 1.0, 1000      # <- edit me
for name in ("squared error", "cross-entropy"):
    w = start
    for _ in range(updates):
        p = 1 / (1 + math.exp(-w))
        w -= rate * (2 * p * p * (1 - p) if name == "squared error" else p)
    print(f"{name:<14} w after {updates} updates: {w:.4f}")
show("NN04_sigmoid_saturation.png")

# %% [markdown]
# **What to notice.** Squared error: `w` is still about 9.90. Cross-entropy: about −6.89. In the right panel the squared-error run is flat for thousands of updates.

# %% [markdown]
# ## Step 9: gradient norms through a deep product, with a gain you can change
#
# The cell multiplies a gradient by the transposes of 50 random matrices, each scaled by `gain`, records the norm after every layer and plots it. This plot is drawn live. Then it shows the chapter's figure.
#
# **Say it aloud:** "a per-layer factor c compounds to c to the fiftieth."
#
# The **geometric mean** of positive factors is their product raised to the reciprocal of their count. If `g_k` is the gradient after k backward multiplications, the factors are `||g_k|| / ||g_(k-1)||`. Their product cancels to `||g_50|| / ||g_0||`; its fiftieth root is the constant factor with the same total effect. Here the initial norm is approximately 1, so the cell uses the fiftieth root of the final norm. This assumes every norm is positive.
#
# **Predict first:** the norm at the input end for gain 1.5, to the nearest power of ten. Then try 0.9 and 1.1.

# %%
gains = (0.5, 1.0, 1.5)      # <- edit me: for example (0.9, 1.0, 1.1)
fig, ax = plt.subplots(figsize=(7.5, 4.5))
for gain, style in zip(gains, ("s:", "o--", "^-")):
    norms = fNN04.layer_norms(np, gain)
    ax.semilogy(range(len(norms)), norms, style, markevery=5, label=f"gain {gain}")
    print(f"gain {gain}: norm at the input end {norms[-1]:.1e}, per-layer factor {norms[-1] ** (1 / 50):.3f}")
ax.set_xlabel("layers passed by the backward pass")
ax.set_ylabel("gradient norm (log scale)")
ax.legend()
plt.show()
show("NN04_layer_norms.png")

# %% [markdown]
# **What to notice.** Gain 1.5 gives about `3e8`, gain 0.5 about `4e-16`, gain 1.0 stays near 1. On a logarithmic axis a constant per-layer factor would give an exact straight line. These measured factors vary, so the curves fluctuate around their overall trends.

# %% [markdown]
# ## Try it 1
#
# For `f(t) = t²` at `t = 3` with `h = 0.5`, compute the forward and the central difference (Problem 1 of the chapter).
#
# **Say it aloud:** "for a quadratic the central difference is exact."
#
# **Predict first:** both numbers.

# %%
square = lambda t: t * t
print("forward:", forward(square, 3.0, 0.5), "  central:", central(square, 3.0, 0.5))

# %% [markdown]
# **Worked answer.** Forward 6.5 (error `(1/2)·f″·h = 0.5`), central 6.0 (exact, because `(t+h)² − (t−h)² = 4th`).

# %% [markdown]
# ## Try it 2
#
# Find by measurement the best step for the *forward* difference of `1/(1+t²)` at `t = 0.7` in float64, and compare it with `√ε`.
#
# **Say it aloud:** "first-order truncation against rounding gives a best step near the square root of epsilon."
#
# **Predict first:** the best step and the size of the best error.

# %%
g = lambda x: 1 / (1 + x * x)
exact_g = -2 * 0.7 / (1 + 0.49) ** 2
results = [(abs(forward(g, 0.7, 10.0**-k) - exact_g) / abs(exact_g), 10.0**-k) for k in range(1, 13)]
print("best forward step:", min(results)[1], "  sqrt(eps) =", f"{math.sqrt(np.finfo(np.float64).eps):.1e}")
print("best forward error below 1e-7:", min(results)[0] < 1e-7, "  best central error (Step 3) is near 5e-11")

# %% [markdown]
# **Worked answer.** The best forward step is `1e-08`, near `√ε = 1.5e-08`, and the best error is of the size `1e-8` to `1e-9`: two to three digits worse than the central difference's best.

# %% [markdown]
# ## Try it 3
#
# Exercise 4 of the chapter: with `atol = 0.01` and `rtol = 0.02`, is the pair `a = 10`, `n = 10.1` accepted? And the pair `a = 0`, `n = 0.02`?
#
# **Say it aloud:** "allowed equals a-tol plus r-tol times the larger size."
#
# **Predict first:** the allowance for each pair and the verdict.

# %%
for a, n in ((10.0, 10.1), (0.0, 0.02)):
    allowed = 0.01 + 0.02 * max(abs(a), abs(n))
    print(f"a = {a}, n = {n}: error {abs(a - n):.4f}, allowed {allowed:.4f}, accepted {abs(a - n) <= allowed}")

# %% [markdown]
# **Worked answer.** First pair: allowed `0.01 + 0.02·10.1 = 0.212`, error 0.1, accepted. Second pair: allowed `0.0104`, error 0.02, rejected: near zero the floor decides.

# %% [markdown]
# ## Try it 4
#
# A ReLU preactivation is `3e-6`. For which of the steps `1e-4`, `1e-5`, `1e-6`, `1e-7` does the central difference of ReLU at that point give the true slope 1?
#
# **Say it aloud:** "the stencil must stay on one side: h must be smaller than the distance to the kink."
#
# **Predict first:** the four values. The formula for a straddling stencil is `(a + h)/(2h)`.

# %%
for h in (1e-4, 1e-5, 1e-6, 1e-7):
    print(f"h = {h:g}: {central(relu, 3e-6, h):.4f}")

# %% [markdown]
# **Worked answer.** 0.5150, 0.6500, 1.0000, 1.0000. The first two straddle the kink (`(3e-6 + h)/(2h)`); the last two have `h < 3e-6` and are correct.

# %% [markdown]
# ## Try it 5
#
# Clip the vector `g = (1024, 0.000977)` to norm 1 with the rule `g′ = g·min(1, c/‖g‖)` and check that the direction is unchanged. Then clip `g = (0.3, 0.4)` with the same rule.
#
# **Say it aloud:** "g prime equals g times the smaller of one and c over the norm of g."
#
# For two nonzero vectors a and b, the **cosine** is `a·b/(||a|| ||b||)`: the dot product divided by the product of their lengths. The squared distance between their normalized vectors is `2 − 2*cosine`. A cosine of 1 makes that distance zero, so the vectors point in the same direction. Clipping multiplies g by a positive scalar, which preserves that direction in exact arithmetic; the computed cosine rounds. The formula is undefined for a zero vector.
#
# **Predict first:** the two clipped vectors.

# %%
for g in (np.array([1024.0, 0.000977]), np.array([0.3, 0.4])):
    norm = np.linalg.norm(g)
    clipped = g * min(1.0, 1.0 / norm)
    cosine = clipped @ g / (np.linalg.norm(clipped) * norm)
    print("norm before", round(float(norm), 4), " clipped", clipped, " cosine", round(float(cosine), 6))

# %% [markdown]
# **Worked answer.** The first vector becomes about `(1, 9.5e-07)` with cosine 1: same direction, length 1. The second has norm 0.5, below the threshold, and is returned unchanged: clipping acts only on large gradients.

# %% [markdown]
# ## Clean up
#
# The cell deletes the temporary folder that held the figure files.
#
# **Say it aloud:** "remove the tree at figure folder."
#
# **Predict first:** what does the cell print?

# %%
shutil.rmtree(figure_folder)
print("temporary folder removed:", not figure_folder.exists())

# %% [markdown]
# **What to notice.** `True`: nothing this notebook wrote remains on disk.
