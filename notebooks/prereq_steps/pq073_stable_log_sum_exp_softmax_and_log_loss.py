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
# # Prereq 073 workbench: stable log-sum-exp, softmax and log loss
#
# Companion to [lesson 073](../../prereq/lessons/09_information_and_learning/073_stable_log_sum_exp_softmax_and_log_loss.md). The notebook follows the lesson's order. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the scores, the shift, the temperatures, the true class, the finite-difference steps, the target, and the size of the scores that overflow. Change one value, predict the new output, run again.
#
# **Run time:** a few seconds. Only the standard library, NumPy and Matplotlib are used (the lesson's PyTorch comparisons are in the lesson itself). The only files written are pictures inside a temporary folder that is removed at the end.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the tools and the file that draws the lesson's figures, `code/prereq_steps/figures/f073.py`, by its path.
#
# **Say it aloud:** "import numpy as np" makes the array library available under the short name `np`.
#
# **Predict first:** the lesson shows six figures. How many figure functions will the cell list?

# %%
import importlib.util
import math
import shutil
import tempfile
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f073.py"
spec = importlib.util.spec_from_file_location("f073", script)
f073 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f073)

TMP = Path(tempfile.mkdtemp(prefix="pq073_"))


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__.strip("_") + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


print(sorted(name.strip("_") for name in dir(f073) if name.startswith("_") and not name.startswith("__")))

# %% [markdown]
# **What to notice.** Six figure functions. `show(f073._softmax_by_hand, scores=(2.0, 1.0, 0.0))` draws one of them from the numbers you give. Nothing was drawn yet.

# %% [markdown]
# ## Step 1: softmax by hand, every intermediate value
#
# The cell exponentiates each score, adds the exponentials, and divides each one by the total.
#
# **Say it aloud:** "p sub i equals e to the z sub i, divided by the sum over j of e to the z sub j."
#
# **Predict first:** for scores `(2, 1, 0)`, which class gets more than half of the probability? Roughly how many times larger is the first probability than the second?

# %%
scores = [2.0, 1.0, 0.0]   # <- edit me: any three real numbers of moderate size

weights = [math.exp(z) for z in scores]
total = sum(weights)
probs = [w / total for w in weights]
for z, w, p in zip(scores, weights, probs):
    print(f"score {z:6.2f}   exp {w:10.6f}   probability {p:.6f}")
print("sum of exps", f"{total:.6f}", "  probabilities add to", f"{sum(probs):.6f}")
print("p_1 / p_2 =", f"{probs[0] / probs[1]:.6f}", "  exp(z_1 - z_2) =", f"{math.exp(scores[0] - scores[1]):.6f}")
show(f073._softmax_by_hand, scores=tuple(scores))

# %% [markdown]
# **What to notice.** The probabilities are `0.665241, 0.244728, 0.090031` for the lesson's scores. The ratio of the first two equals `exp(z_1 − z_2)`: a score difference of 1 is a probability ratio of `e ≈ 2.718`. In the picture, the middle and right panels have the same shape; dividing by the sum only rescales.

# %% [markdown]
# ## Step 2: a common shift changes nothing
#
# The cell adds the same constant to every score and recomputes.
#
# **Say it aloud:** "p of z plus c ones equals p of z."
#
# **Predict first:** the sum of the exponentials for shift 100 will be about how many times the sum for shift 0? Will any probability change?

# %%
shift = 100.0   # <- edit me: try -3.0, 5.0, 700.0 (and read step 6 before trying 800.0)

shifted = [z + shift for z in scores]
weights_shifted = [math.exp(z) for z in shifted]
probs_shifted = [w / sum(weights_shifted) for w in weights_shifted]
print("sum of exps before:", f"{total:.6e}", "  after:", f"{sum(weights_shifted):.6e}")
print("ratio of the sums :", f"{sum(weights_shifted) / total:.6e}", "  exp(shift):", f"{math.exp(shift):.6e}")
print("before:", [f"{p:.6f}" for p in probs])
print("after :", [f"{p:.6f}" for p in probs_shifted])

# %% [markdown]
# **What to notice.** The sum of exponentials is multiplied by `exp(shift)`, and the probabilities are the same six digits. The factor cancels between top and bottom. This freedom to shift is what the stable algorithm of step 6 uses.

# %% [markdown]
# ## Step 3: temperature divides the scores
#
# The cell divides the scores by each temperature, applies softmax, and draws the lesson's temperature figure from your list.
#
# **Say it aloud:** "p sub i at temperature T equals e to the z sub i over T, divided by the sum over j of e to the z sub j over T."
#
# **Predict first:** at `T = 10`, will the three probabilities be closer to `(1, 0, 0)` or to `(1/3, 1/3, 1/3)`? At `T = 0.25`?

# %%
temperatures = (0.25, 0.5, 1.0, 2.0, 10.0)   # <- edit me: up to five positive numbers


def softmax(values):
    m = max(values)
    w = [math.exp(v - m) for v in values]
    s = sum(w)
    return [x / s for x in w]


for T in temperatures:
    p_T = softmax([z / T for z in scores])
    entropy = -sum(p * math.log(p) for p in p_T if p > 0)
    print(f"T = {T:<5}  probabilities {[f'{p:.4f}' for p in p_T]}  entropy {entropy:.4f}")
print("entropy of the uniform distribution:", f"{math.log(len(scores)):.4f}")
show(f073._temperature, scores=tuple(scores), temperatures=temperatures)

# %% [markdown]
# **What to notice.** Low temperature puts almost everything on the best class; high temperature approaches uniform, and the entropy approaches `log 3 ≈ 1.0986`. The order of the classes never changes.

# %% [markdown]
# ## Step 4: a plot you can change — each probability as a curve in the temperature
#
# The cell plots the probability of each class against the temperature on a logarithmic horizontal axis.
#
# **Say it aloud:** "as T goes to infinity, every probability goes to one over K."
#
# **Predict first:** where on the horizontal axis do the three curves come together? What changes if two scores are equal?

# %%
curve_scores = [2.0, 1.0, 0.0]   # <- edit me: try [2.0, 2.0, 0.0] or [5.0, 1.0, 0.0]
t_low, t_high = 0.05, 50.0       # <- edit me: the range of temperatures

ts = np.logspace(np.log10(t_low), np.log10(t_high), 200)
curves = np.array([softmax([z / T for z in curve_scores]) for T in ts])
fig, ax = plt.subplots(figsize=(8.5, 4.2))
styles = ["-", "--", ":"]
markers = ["o", "s", "^"]
for i, z in enumerate(curve_scores):
    ax.semilogx(ts, curves[:, i], linestyle=styles[i % 3], marker=markers[i % 3], markevery=25, linewidth=2,
                label=f"class {i + 1} (score {z:g})")
ax.axhline(1 / len(curve_scores), color="black", linewidth=1, linestyle="-.", label="uniform")
ax.axvline(1.0, color="grey", linewidth=1)
ax.set_xlabel("temperature T (log scale); the grey vertical line is T = 1")
ax.set_ylabel("probability")
ax.set_title("Softmax of scores / T: sharp on the left, uniform on the right")
ax.legend()
ax.grid(alpha=0.3)
plt.show()

# %% [markdown]
# **What to notice.** On the far left the best class has probability near 1; on the far right all curves meet at the uniform value. With two equal top scores, the two curves coincide and start near 1/2 each.

# %% [markdown]
# ## Step 5: the gradient of the log loss is `p − y`, checked by finite differences
#
# The cell computes the loss for a one-hot target, the formula `p − y`, and a central finite difference for each score.
#
# **Say it aloud:** "the gradient of the loss with respect to the scores equals p minus y."
#
# **Predict first:** which entry of the gradient is negative? What do the three entries add to?

# %%
true_class = 1   # <- edit me: 0, 1 or 2 (Python index of the true class)
h = 1e-6         # <- edit me: try 1e-2 and 1e-12 and watch the last column


def log_loss(z, y):
    m = max(z)
    d = [v - m for v in z]
    log_s = math.log(math.fsum(math.exp(v) for v in d))
    return log_s - sum(t * v for t, v in zip(y, d))


y = [1.0 if i == true_class else 0.0 for i in range(len(scores))]
p = softmax(scores)
print("loss:", f"{log_loss(scores, y):.6f}", "  -log p_true:", f"{-math.log(p[true_class]):.6f}")
for j in range(len(scores)):
    up = list(scores)
    up[j] += h
    down = list(scores)
    down[j] -= h
    numeric = (log_loss(up, y) - log_loss(down, y)) / (2 * h)
    print(f"entry {j + 1}:  p - y = {p[j] - y[j]:9.6f}   finite difference = {numeric:9.6f}   difference = {abs(numeric - (p[j] - y[j])):.1e}")
print("entries of p - y add to", f"{abs(sum(pi - yi for pi, yi in zip(p, y))):.6f}")
show(f073._gradient, scores=tuple(scores), true_class=true_class)

# %% [markdown]
# **What to notice.** Only the true class has a negative entry, `p_true − 1`. The entries add to zero. The right panel of the picture shows why `h = 1e-6` is a reasonable step: larger steps have truncation error, smaller steps have rounding error.

# %% [markdown]
# ## Step 6: the overflow and the underflow, produced for real
#
# The cell tries the naive formula on large and on very negative scores, catching each error so the notebook keeps running.
#
# **Say it aloud:** "e to the one thousand overflows; e to the minus one thousand is stored as zero."
#
# **Predict first:** `log` of the largest float64 is about 709.78. Which of `math.exp(709)` and `math.exp(710)` works?

# %%
big = 1000.0   # <- edit me: try 700.0 (works) and 710.0 (fails)

for top in (709.0, 710.0):
    try:
        print(f"math.exp({top}) =", math.exp(top))
    except OverflowError as e:
        print(f"math.exp({top}):", type(e).__name__, "-", e)

large_scores = [big + 2.0, big + 1.0, big]
try:
    naive = [math.exp(z) for z in large_scores]
    print("naive softmax:", [f"{w / sum(naive):.6f}" for w in naive])
except OverflowError as e:
    print("naive softmax of", large_scores, "->", type(e).__name__, "-", e)

with np.errstate(over="ignore", invalid="ignore"):
    w = np.exp(np.array(large_scores))
    print("NumPy: exp =", w, "  exp / sum =", w / w.sum())

low_scores = [-big, -big - 1.0, -big - 2.0]
w_low = [math.exp(z) for z in low_scores]
print("exps of", low_scores, "=", w_low)
try:
    print(math.log(sum(w_low)))
except ValueError as e:
    print("log of their sum:", type(e).__name__, "-", e)
show(f073._exp_range, shift_example=(big, big + 1.0, big + 2.0))

# %% [markdown]
# **What to notice.** `exp(709)` works and `exp(710)` raises `OverflowError`. Plain Python stops; NumPy returns `inf` and then `nan`. The very negative scores in this example underflow to `0.0`. Underflow can also return a nonzero subnormal, with reduced precision. In the picture, the crosses are outside the band for nonzero finite rounded exponentials and the circles are inside it for this example. Centering prevents exponential overflow; it does not prevent individual terms from underflowing, as `(0, -1000)` in step 8 shows.

# %% [markdown]
# ## Step 7: the stable log-sum-exp, built line by line
#
# The cell implements `A(z) = m + log s` with `m = max z`, `d = z − m`, `s = Σ exp(d)`, printing each intermediate value.
#
# **Say it aloud:** "A of z equals m plus the log of s."
#
# **Predict first:** for scores `(1002, 1001, 1000)`, what are `m` and `d`? Between which two numbers must `s` lie?

# %%
def log_sum_exp(z, show_steps=False):
    m = max(z)
    d = [v - m for v in z]
    terms = [math.exp(v) for v in d]
    s = math.fsum(terms)
    if show_steps:
        print("  m =", m, "  d =", d)
        print("  exp(d) =", [f"{t:.6f}" for t in terms], "  s =", f"{s:.6f}", "  log s =", f"{math.log(s):.6f}")
    return m + math.log(s)


for z in ([2.0, 1.0, 0.0], large_scores, low_scores):
    print("scores", z)
    print("  A(z) =", f"{log_sum_exp(z, show_steps=True):.6f}")

# %% [markdown]
# **What to notice.** The three problems have the same `d`, the same `s ≈ 1.503215` and the same `log s ≈ 0.407606`; only `m` differs. These are six-place displays; the code takes the logarithm of the unrounded sum. `s` is between 1 and 3 (the number of classes), so `log s` is between 0 and `log 3`.

# %% [markdown]
# ## Step 8: log-probabilities and the loss without forming a probability
#
# The cell computes `log p_i = d_i − log s` and the loss `log s − d_true`, and compares with the route "probabilities first, then log".
#
# **Say it aloud:** "log p sub i equals d sub i minus log s."
#
# **Predict first:** for scores `(0, −1000)`, what is the exact log-probability of the second class, to the nearest whole number? What will `log(stored probability)` give?

# %%
def log_softmax(z):
    m = max(z)
    d = [v - m for v in z]
    log_s = math.log(math.fsum(math.exp(v) for v in d))
    return [v - log_s for v in d]


print("large scores:", [f"{v:.6f}" for v in log_softmax(large_scores)])
pair = [0.0, -1000.0]   # <- edit me
stable = log_softmax(pair)
stored_p = softmax(pair)
print("stable log-probabilities of", pair, ":", stable)
print("stored probabilities             :", stored_p)
with np.errstate(divide="ignore"):
    print("log of the stored probabilities  :", np.log(np.array(stored_p)).tolist())
print("loss when the second class is true, stable route:", -stable[1])

# %% [markdown]
# **What to notice.** The stable route gives `−1000.0` and a loss of `1000.0`. The stored probability of the second class is `0.0`, and its logarithm is `-inf`: the information was lost when the probability was stored, one step before the logarithm.

# %% [markdown]
# ## Step 9: the exact Hessian and the variance identity
#
# The cell rebuilds the lesson's exact example with fractions: the Hessian `diag(p) − p pᵀ`, its row sums, and the curvature `vᵀHv` by two routes.
#
# **Say it aloud:** "v transpose H v equals the weighted mean of v squared minus the square of the weighted mean of v."
#
# **Predict first:** for `v = (1, 1, 1)`, what is the curvature? For `v = (1, −1, 0)`?

# %%
p_exact = [Fraction(1, 2), Fraction(1, 4), Fraction(1, 4)]   # <- edit me: positive fractions that add to 1
v = [Fraction(1), Fraction(-1), Fraction(0)]                 # <- edit me: try [1, 1, 1]

assert sum(p_exact) == 1
H = [[(p_exact[i] if i == j else Fraction(0)) - p_exact[i] * p_exact[j] for j in range(3)] for i in range(3)]
for i in range(3):
    print("row", i + 1, [str(x) for x in H[i]], " row sum", sum(H[i]))
curvature = sum(v[i] * H[i][j] * v[j] for i in range(3) for j in range(3))
a = sum(pi * vi for pi, vi in zip(p_exact, v))
variance = sum(pi * (vi - a) ** 2 for pi, vi in zip(p_exact, v))
print("v^T H v =", curvature, "  variance route =", variance, "  Rayleigh quotient =", curvature / sum(x * x for x in v))
show(f073._curvature)

# %% [markdown]
# **What to notice.** Every row sums to zero, the curvature is `11/16` by both routes, and the Rayleigh quotient `11/32` is below `1/2`. With `v = (1, 1, 1)` the curvature is exactly 0: the common shift is the flat direction.

# %% [markdown]
# ## Step 10: a target with a zero has an infimum, not a minimum
#
# The cell evaluates the loss for target `(1/2, 1/2, 0)` at scores `(0, 0, −a)` and prints its gap above `log 2` two ways.
#
# **Say it aloud:** "the loss is greater than log two for every finite a, and it tends to log two."
#
# **Predict first:** at `a = 40`, is the exact gap zero? What will the subtraction `loss − log 2` print?

# %%
a_values = [0.0, 5.0, 20.0, 40.0]   # <- edit me

for a_ in a_values:
    loss = math.log(2.0 + math.exp(-a_))
    print(f"a = {a_:5.1f}   loss = {loss:.15f}   loss - log 2 = {loss - math.log(2.0):.6e}   log1p form = {math.log1p(math.exp(-a_) / 2.0):.6e}")
show(f073._infimum)

# %% [markdown]
# **What to notice.** At `a = 40` the subtraction prints `0.000000e+00` and the `log1p` form prints `2.124177e-18`. The exact gap is positive for every finite `a`; the zero is rounding. The `log1p` route also has finite range: try `a = 745`, where `exp(-a)/2` rounds to zero. A computed zero does not show that a minimum was attained.

# %% [markdown]
# ## Try it 1
#
# Compute the softmax of `(1, 0, −1)` and explain, without new arithmetic, why it must equal the softmax of `(2, 1, 0)`.

# %%
answer_1 = softmax([1.0, 0.0, -1.0])
print([f"{x:.6f}" for x in answer_1])
assert all(abs(x - y_) < 1e-12 for x, y_ in zip(answer_1, softmax([2.0, 1.0, 0.0])))

# %% [markdown]
# **Worked answer.** `(1, 0, −1)` is `(2, 1, 0)` with 1 subtracted from every score. A common shift multiplies every exponential by the same factor `exp(−1)`, which cancels in the division. So the probabilities are `0.665241, 0.244728, 0.090031` again.

# %% [markdown]
# ## Try it 2
#
# For scores `(−500, −501)`, compute `A(z)` and both log-probabilities by the stable route.

# %%
z2 = [-500.0, -501.0]
print("A(z) =", f"{log_sum_exp(z2):.6f}")
print("log-probabilities:", [f"{x:.6f}" for x in log_softmax(z2)])
assert abs(log_sum_exp(z2) - (-500.0 + math.log(1.0 + math.exp(-1.0)))) < 1e-12

# %% [markdown]
# **Worked answer.** `m = −500`, `d = (0, −1)`, and `s = 1 + exp(−1) ≈ 1.367879441171` to twelve places. Keep the unrounded sum when taking its logarithm: `log s ≈ 0.313261687518`, or `0.313262` to six places. So `A = −500 + log s ≈ −499.686738`. The log-probabilities `−log s` and `−1 − log s` round to `−0.313262` and `−1.313262`. Taking the log of the six-place sum `1.367879` would instead give about `0.313261`.

# %% [markdown]
# ## Try it 3
#
# A model with a vocabulary of 50 tokens gives every token the same score. What is its log loss, and what is the gradient entry at the true token?

# %%
V = 50
uniform_scores = [0.0] * V
lp = log_softmax(uniform_scores)
print("loss:", f"{-lp[0]:.6f}", "  log V:", f"{math.log(V):.6f}")
print("gradient at the true token:", f"{math.exp(lp[0]) - 1.0:.6f}", "  at each other token:", f"{math.exp(lp[1]):.6f}")
assert abs(-lp[0] - math.log(V)) < 1e-12

# %% [markdown]
# **Worked answer.** Equal scores give `p_i = 1/50`. The loss is `−log(1/50) = log 50 ≈ 3.912023`. The gradient `p − y` is `1/50 − 1 = −0.98` at the true token and `1/50 = 0.02` at each of the other 49; `−0.98 + 49 × 0.02 = 0`.

# %% [markdown]
# ## Try it 4
#
# With label smoothing `eps = 0.1` on three classes (true class gets 0.9, the others 0.05 each), find the score gap at the minimizer and the minimum loss. Check that the gradient is zero there.

# %%
t_smooth = [0.05, 0.9, 0.05]
z_star = [math.log(t) for t in t_smooth]
p_star = softmax(z_star)
print("gap z_2 - z_1 =", f"{z_star[1] - z_star[0]:.6f}", "  log 18 =", f"{math.log(18):.6f}")
print("minimum loss =", f"{log_loss(z_star, t_smooth):.6f}", "  entropy of target =", f"{-sum(t * math.log(t) for t in t_smooth):.6f}")
print("largest |p - t| at the minimizer:", f"{max(abs(a_ - b_) for a_, b_ in zip(p_star, t_smooth)):.1e}")
assert max(abs(a_ - b_) for a_, b_ in zip(p_star, t_smooth)) < 1e-12

# %% [markdown]
# **Worked answer.** Every target weight is positive, so `z = log t + c` minimizes the loss. The gap is `log(0.9/0.05) = log 18 ≈ 2.890372`, and the minimum loss is the entropy of the target, about `0.394398`. With a one-hot target there would be no finite minimizer and the gap would have to grow without bound.

# %% [markdown]
# ## Try it 5
#
# Compute the log-probabilities of the scores `(1e308, 1e308)` two ways: the centered formula `d − log s`, and "form `A = m + log s`, then `z − A`". Which one is right, and why does the other fail?

# %%
huge = [1e308, 1e308]
centered = log_softmax(huge)
A_huge = log_sum_exp(huge)
via_A = [z - A_huge for z in huge]
print("centered:", [f"{x:.6f}" for x in centered])
print("z - A   :", [f"{x:.6f}" for x in via_A])
print("A == m  :", A_huge == max(huge), "  spacing of floats near 1e308:", math.ulp(1e308))
assert abs(centered[0] + math.log(2.0)) < 1e-12

# %% [markdown]
# **Worked answer.** Two equal scores must each get probability 1/2, log-probability `−log 2 ≈ −0.693147` to six places; the centered formula gives that. The other route gives `0.0` for both, which would mean two probabilities of 1. Near `1e308` neighbouring floats are about `2e292` apart, so `m + log 2` rounds back to `m`, and the correction is lost. Subtract the maximum first, then apply the small correction.

# %% [markdown]
# ## Clean up
#
# The cell removes the temporary folder that held the pictures.
#
# **Say it aloud:** "remove the tree at TMP."
#
# **Predict first:** after this cell, does the folder still exist?

# %%
shutil.rmtree(TMP)
print("temporary folder removed:", not TMP.exists())

# %% [markdown]
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [lesson](../../prereq/lessons/09_information_and_learning/073_stable_log_sum_exp_softmax_and_log_loss.md) and work its "More practice, fully worked" section on paper.
