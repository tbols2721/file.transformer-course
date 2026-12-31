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
# # Prereq NN11 workbench: normalization, groups, derivatives and state
#
# Companion to [chapter NN11](../../prereq/research/neural_networks/11_normalization_and_state.md). It follows the chapter's order: one group by hand, the table normalised down its columns (batch normalisation) and across its rows (layer normalisation), the backward pass with its three terms, the special directions of the Jacobian, RMSNorm, the batch of one, the leak between examples, the running state, the train-mode evaluation bug, "normalised is not decorrelated", and the layer normalisation class with the two block arrangements.
#
# **How to use each step.** Before each code cell a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. The cell after it, **What to notice**, says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`. The table `X = [[1, 4], [3, 2], [5, 9]]` (three examples, two features) is used throughout; change it and watch every quantity move.
#
# **Run time:** a few seconds. The notebook uses the standard library, NumPy, Matplotlib and SymPy (no PyTorch; the chapter's snippets make the PyTorch comparisons). It writes only into a temporary folder that it deletes.

# %% [markdown]
# ## Step 0: set up
#
# This cell imports the libraries, loads the chapter's figure script by its file path, draws the figures into a temporary folder, and defines the helper `show`.
#
# **Say it aloud:** "make returns the list of figure paths."
#
# **Predict first:** how many figures did the chapter show?

# %%
import importlib.util
import math
import shutil
import tempfile
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from IPython.display import Image, display

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "fNN11.py"
spec = importlib.util.spec_from_file_location("fNN11", script)
fNN11 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fNN11)

figure_folder = Path(tempfile.mkdtemp(prefix="pqNN11_"))
figure_paths = {p.name: p for p in fNN11.make(figure_folder)}
# %matplotlib inline
np.set_printoptions(precision=6, suppress=True)
print(len(figure_paths), "figures:", sorted(figure_paths))


def show(name):
    """Display one of the chapter's figures, freshly drawn."""
    display(Image(filename=str(figure_paths[name])))


# %% [markdown]
# **What to notice.** Five figures. `%matplotlib inline` comes after `make` because `make` switches Matplotlib to a file-only mode.

# %% [markdown]
# ## Step 1: one group, six lines, by hand
#
# The cell normalises one group of numbers with exact fractions up to the square root: mean, centred values, variance (divisor n), add epsilon, root, divide, then gain and shift.
#
# **Say it aloud:** "mu is the mean; c is x minus mu; v is the mean of c squared; s is the root of v plus epsilon; h is c over s; y is gamma h plus beta."
#
# **Predict first:** for the group `(1, 3, 5)`: the mean, the three centred values, and the variance as a fraction.

# %%
x = [Fraction(1), Fraction(3), Fraction(5)]     # <- edit me: one group
eps = Fraction(1, 100000)                       # <- edit me
gamma, beta = 2.0, 1.0                          # <- edit me

n = len(x)
mu = sum(x) / n
c = [xi - mu for xi in x]
v = sum(ci * ci for ci in c) / n
s = math.sqrt(v + eps)
h = [float(ci) / s for ci in c]
y = [gamma * hi + beta for hi in h]
print("mu =", mu, "  c =", [str(ci) for ci in c], "  sum of c =", sum(c))
print("v =", v, "approximately", round(float(v), 8), "  s =", round(s, 8))
print("h =", [round(hi, 8) for hi in h])
print("y =", [round(yi, 8) for yi in y])
print("mean of h squared =", round(sum(hi * hi for hi in h) / n, 8), "  v/(v+eps) =", round(float(v / (v + eps)), 8))

# %% [markdown]
# **What to notice.** Mean 3, centred `−2, 0, 2`, variance `8/3`. The centred values sum to 0, always. The mean of `h` squared is exactly `v/(v+eps) = 800000/800003`, which rounds to `0.99999625`. Set `eps = Fraction(3)` and `x = [Fraction(1), Fraction(3)]` to get Hand example 1 of the chapter: `h = (−0.5, 0.5)`, mean of `h` squared `0.25`.

# %% [markdown]
# The chapter's picture of that last fact.
#
# **Say it aloud:** "the variance of the normalised group is v over v plus epsilon."
#
# **Predict first:** at which value of `v/eps` is the curve at height one half?

# %%
show("NN11_epsilon_variance.png")

# %% [markdown]
# **What to notice.** Height one half at `v/eps = 1`. The curve is near 1 only when the variance is thousands of times larger than epsilon.

# %% [markdown]
# ## Step 2: the whole table, down the columns and across the rows
#
# The cell normalises the same table twice with NumPy: reducing axis 0 (one group per feature: batch normalisation) and reducing the last axis (one group per example: layer normalisation).
#
# **Say it aloud:** "mean along axis zero, keeping the dimension" and "mean along the last axis, keeping the dimension."
#
# **Predict first:** the shape of the batch-norm means and the shape of the layer-norm means for a `(3, 2)` table. Then: what will every row of the layer-normalised table look like when there are only two features?

# %%
X = np.array([[1.0, 4.0],
              [3.0, 2.0],
              [5.0, 9.0]])          # <- edit me: (B, D) = (3, 2)
EPS = 1e-5                          # <- edit me


def normalise(X, axis, eps=EPS):
    """Return (H, mean, variance) with one group per slice along the given axis."""
    mu = X.mean(axis=axis, keepdims=True)
    v = ((X - mu) ** 2).mean(axis=axis, keepdims=True)
    return (X - mu) / np.sqrt(v + eps), mu, v


H_bn, mu_bn, v_bn = normalise(X, axis=0)
H_ln, mu_ln, v_ln = normalise(X, axis=-1)
print("batch norm: means", mu_bn.ravel(), "shape", mu_bn.shape, " variances", v_bn.ravel())
print(H_bn)
print("layer norm: means", mu_ln.ravel(), "shape", mu_ln.shape, " variances", v_ln.ravel())
print(H_ln)
print("column sums of H_bn:", H_bn.sum(axis=0).round(12) + 0.0, "  row sums of H_ln:", H_ln.sum(axis=1).round(12) + 0.0)

# %% [markdown]
# **What to notice.** Batch-norm statistics have shape `(1, 2)`: one per feature. Layer-norm statistics have shape `(3, 1)`: one per example. Each group of the output sums to zero: columns for batch norm, rows for layer norm. With two features, write `t=(b−a)/2`. The core is `(-t,t)/sqrt(t²+eps)`. Only for epsilon zero and unequal entries does it reduce exactly to `(−1,1)` or `(1,−1)`. Here epsilon is positive, so the magnitude still carries the scale of the difference; it only looks close to the sign pattern.

# %% [markdown]
# The chapter's grid: which cells are averaged together.
#
# **Say it aloud:** "same hatching, same group."
#
# **Predict first:** in which panel is the 1 of example 0 averaged with the 5 of example 2?

# %%
show("NN11_groups_grid.png")

# %% [markdown]
# **What to notice.** Only in the left panel (batch normalisation). In the right panel the 1 is averaged only with the 4 beside it.

# %% [markdown]
# ## Step 3: the `keepdims` mistake
#
# The cell subtracts row means without `keepdims`, first on the `(3, 2)` table and then on a square table.
#
# **Say it aloud:** "a statistic that will be combined with its array keeps its dimension."
#
# **Predict first:** which of the two cases raises an error, and which silently gives wrong numbers?

# %%
row_means = X.mean(axis=1)
print("shape without keepdims:", row_means.shape)
try:
    X - row_means
except ValueError as e:
    print(type(e).__name__, ":", e)

S = np.array([[1.0, 3.0], [5.0, 7.0]])
print("square table, wrong:\n", S - S.mean(axis=1))
print("square table, right:\n", S - S.mean(axis=1, keepdims=True))

# %% [markdown]
# **What to notice.** The `(3, 2)` table raises `ValueError`. The square table runs and prints `[[−1, −3], [3, 1]]`, where the correct centred table is `[[−1, 1], [−1, 1]]`. Print shapes; check that every group sums to zero.

# %% [markdown]
# ## Step 4: the backward pass, three terms, checked by finite differences
#
# The cell computes `dx = (1/s)[u − mean(u) − h·mean(u·h)]` for one group and compares it with central differences of the scalar `L = sum(u * h(x))`.
#
# **Say it aloud:** "d x equals one over s times: u, minus the mean of u, minus h times the mean of u times h."
#
# **Predict first:** for `x = (1, 2, 3)`, `eps = 1/3`, `u = (1, 2, 6)`: what do the three entries of `dx` add up to?

# %%
x4 = np.array([1.0, 2.0, 3.0])      # <- edit me
eps4 = 1.0 / 3.0                    # <- edit me
u4 = np.array([1.0, 2.0, 6.0])      # <- edit me: upstream adjoint at h


def core(x, eps):
    c = x - x.mean()
    return c / np.sqrt((c * c).mean() + eps)


def backward(x, eps, u):
    c = x - x.mean()
    s = np.sqrt((c * c).mean() + eps)
    h = c / s
    term1 = u / s
    term2 = -np.full_like(x, u.mean()) / s
    term3 = -h * (u * h).mean() / s
    return term1, term2, term3


t1, t2, t3 = backward(x4, eps4, u4)
dx = t1 + t2 + t3
print("term 1 (direct)  :", t1)
print("term 2 (mean)    :", t2)
print("term 3 (variance):", t3)
print("dx               :", dx, "  sum =", round(dx.sum(), 12) + 0.0)

step = 1e-6
fd = np.array([((u4 * core(x4 + step * e, eps4)).sum() - (u4 * core(x4 - step * e, eps4)).sum()) / (2 * step)
               for e in np.eye(len(x4))])
print("finite differences:", fd.round(8))
print("only term 1 (statistics treated as constants):", t1, "  sum =", t1.sum())

# %% [markdown]
# **What to notice.** `dx = (−1/3, −1, 4/3)` and it sums to zero. The finite differences agree. Term 1 alone, `(1, 2, 6)`, is what you get if the mean and the variance are treated as constants: it sums to 9, so it cannot be right.

# %%
show("NN11_three_terms.png")

# %% [markdown]
# **What to notice.** The dotted bars (the mean path) are equal in all three clusters. The crossed bars (the variance path) are proportional to `−h`. The dark bars are the answer.

# %% [markdown]
# ## Step 5: the gradients of gamma and beta
#
# The cell computes `dgamma_j = sum_i G_ij H_ij` and `dbeta_j = sum_i G_ij` for Hand example 4 (layer normalisation of `[[1, 3], [5, 7]]`, epsilon 3).
#
# **Say it aloud:** "the gradient of a shared parameter is the sum over every place it was used."
#
# **Predict first:** the shape of `dgamma`. Then its two values, given that both rows of `H` are `(−1/2, 1/2)` and `G = [[1, 2], [3, 4]]`. In the second check, the loss is half the sum of squared outputs, so `G=Y`. Will changing gamma leave the gain gradient unchanged?

# %%
X5 = np.array([[1.0, 3.0], [5.0, 7.0]])
G5 = np.array([[1.0, 2.0], [3.0, 4.0]])     # <- edit me: upstream adjoint at the output
H5, _, _ = normalise(X5, axis=-1, eps=3.0)
dgamma = (G5 * H5).sum(axis=0)
dbeta = G5.sum(axis=0)
print("H =\n", H5)
print("dgamma =", dgamma, " shape", dgamma.shape, "   dbeta =", dbeta)

# Quadratic loss L = sum(Y**2)/2 has incoming adjoint G = Y.
for gamma0 in (0.0, 2.0):
    gain = np.array([gamma0, 1.0])
    Y_quad = gain * H5[:1]                     # one row, beta = 0
    G_quad = Y_quad
    dgamma_quad = (G_quad * H5[:1]).sum(axis=0)
    print("quadratic loss: gamma_0 =", gamma0, " g_0 =", G_quad[0, 0] + 0.0,
          " dgamma_0 =", dgamma_quad[0] + 0.0)

# %% [markdown]
# **What to notice.** `dgamma = (−2, 3)` and `dbeta = (4, 6)`, both of shape `(2,)`, the shape of gamma. They are sums, not means: any `1/B` of the loss is already inside `G`. With `G` and `H` fixed, neither formula has an explicit gamma factor. In a full loss, `G` can depend on gamma: the quadratic example gives `dgamma_0=gamma_0/4`, changing from 0 to 1/2. The two input rows also show what affine parameters cannot recover: their means differ, but their `H` rows coincide. Applying the same gain and shift to identical rows cannot recover that lost distinction.

# %% [markdown]
# ## Step 6: what the function ignores (the Jacobian's special directions), with SymPy
#
# The cell builds the Jacobian of the normalised group symbolically for three inputs, substitutes Hand example 5 (`x = (1, 2, 3)`, epsilon `1/3`), and applies it to three directions.
#
# **Say it aloud:** "J kills the all-ones direction, shrinks the direction c by epsilon over s cubed, and passes every other direction divided by s."
#
# **Predict first:** the three eigenvalues for Hand example 5, where `s = 1`.

# %%
a, b, cc, e = sp.symbols("x0 x1 x2 epsilon", real=True)
xs = sp.Matrix([a, b, cc])
mean_s = sum(xs) / 3
cs = xs - sp.Matrix([mean_s] * 3)
vs = sum(t ** 2 for t in cs) / 3
hs = cs / sp.sqrt(vs + e)
J_symbolic = hs.jacobian(xs)
J5 = J_symbolic.subs({a: 1, b: 2, cc: 3, e: sp.Rational(1, 3)}).applyfunc(sp.simplify)
print("J =", J5.tolist())
for name, vec in (("ones", sp.Matrix([1, 1, 1])), ("c", sp.Matrix([-1, 0, 1])), ("w", sp.Matrix([1, -2, 1]))):
    print(f"J @ {name:4s} =", (J5 * vec).T.tolist()[0])
print("eigenvalues:", sorted(J5.eigenvals().keys()), "  rank:", J5.rank())

# %% [markdown]
# **What to notice.** SymPy differentiated the six lines itself and produced the chapter's matrix `[[1/3, −1/3, 0], [−1/3, 2/3, −1/3], [0, −1/3, 1/3]]`. The all-ones direction goes to zero, `c` goes to `c/3`, `w` goes to itself: eigenvalues `0, 1/3, 1`, rank 2.

# %% [markdown]
# ## Step 7: shift, scale, and RMSNorm
#
# The cell applies layer normalisation and RMSNorm to a row, to the row plus 100, and to three times the row.
#
# **Say it aloud:** "RMSNorm divides by the root of the mean of the squares; it does not subtract the mean."
#
# **Predict first:** which of the two is unchanged by adding 100 to every entry? Which is exactly unchanged by multiplying every entry by 3 with fixed positive epsilon, and which may merely round to the same values?

# %%
row = np.array([2.0, 4.0, 4.0, 10.0])      # <- edit me


def rms_norm(x, eps=EPS):
    return x / np.sqrt((x * x).mean() + eps)


for label, vec in (("x      ", row), ("x + 100", row + 100.0), ("3 x    ", 3.0 * row)):
    print(label, " layer norm:", core(vec, EPS), "  RMSNorm:", rms_norm(vec))

# %% [markdown]
# **What to notice.** Layer normalisation is shift invariant in exact arithmetic. Both normalisers change under positive scaling with fixed positive epsilon, though the change here is small; some layer-norm entries already differ at six places. RMSNorm happens to round to the same six-place values after scaling. It changes strongly under a shift: for `x + 100` its output is almost the constant vector. Scaling epsilon by the square of the positive scale restores equality for both.

# %% [markdown]
# ## Step 8: a constant group and a group of one
#
# The cell normalises a constant group, a single number, and two different batches of one example.
#
# **Say it aloud:** "a group of one has centred value zero, so its output is beta."
#
# **Predict first:** the batch-normalised output of the single example `(5, −3)` with `gamma = (2, 0.5)` and `beta = (1, −1)`. Then of the single example `(−40, 900)`.

# %%
gamma8 = np.array([2.0, 0.5])
beta8 = np.array([1.0, -1.0])
print("constant group (7, 7, 7):", core(np.array([7.0, 7.0, 7.0]), 0.25) + 0.0)
print("group of one (123,):", core(np.array([123.0]), 0.25) + 0.0)
for single in (np.array([[5.0, -3.0]]), np.array([[-40.0, 900.0]])):     # <- edit me
    H1, _, _ = normalise(single, axis=0)
    print("batch of one", single.ravel(), "->", gamma8 * H1 + beta8)

g8 = np.array([1.0, 2.0, 6.0])
t1, t2, t3 = backward(np.array([7.0, 7.0, 7.0]), 0.25, g8)
print("derivative at the constant group:", t1 + t2 + t3)

# %% [markdown]
# **What to notice.** These two dense singleton groups give `(1, −1)`, which is `beta`: the plain training formula erased their inputs. This is about reduction-group size, not batch size alone. Temporal or convolutional BN can pool more entries from one example, and frozen-statistics inference accepts a single example. The constant group has output zero but derivative `(−4, −2, 6)`: value and slope are different questions.

# %% [markdown]
# ## Step 9: statistics leak between examples (a plot you can change)
#
# The cell follows one fixed example whose feature value is `fixed` while its single batch-mate takes every value on a grid, for train-mode batch normalisation, and compares with stored statistics.
#
# **Say it aloud:** "in train mode the output for one example is a function of the whole batch."
#
# **Predict first:** where does the curve cross zero? What are its values at batch-mate 3 and batch-mate 7 when `fixed = 1` and `eps = 3`?

# %%
fixed = 1.0             # <- edit me
eps9 = 3.0              # <- edit me
stored_mean, stored_var = 2.0, 1.0      # <- edit me: the statistics used in eval mode

mates = np.linspace(-6, 10, 321)
out = np.array([core(np.array([fixed, t]), eps9)[0] for t in mates])
eval_out = (fixed - stored_mean) / math.sqrt(stored_var + eps9)

fig, ax = plt.subplots(figsize=(8.5, 4.2))
ax.plot(mates, out, color="#0072B2", linewidth=2.4, label="train mode: statistics of the batch (fixed, t)")
ax.axhline(eval_out, color="#D55E00", linestyle="--", linewidth=2, label="eval mode: stored statistics")
ax.set_xlabel("t = value of the batch-mate")
ax.set_ylabel("normalised output for the fixed example")
ax.set_title("One example's output against its batch-mate")
ax.grid(True, color="#dddddd")
ax.legend()
plt.show()
for t in (3.0, 7.0):
    print("batch-mate", t, "->", round(core(np.array([fixed, t]), eps9)[0], 8))
print("eval mode ->", eval_out)

# %% [markdown]
# **What to notice.** The curve crosses zero where the batch-mate equals the fixed value (a constant group). At 3 the output is `−0.5`; at 7 it is `−0.8660254 ≈ −√3/2`: Hand example 7. The dashed line does not move. Change `fixed` to 4 and see the whole curve shift.

# %% [markdown]
# ## Step 10: the state, two updates by hand
#
# The cell defines a small batch normalisation class with PyTorch's EMA arithmetic and immediate train-forward mutation, then feeds it two batches. This does not implement the chapter's proposed commit-only-on-acceptance transaction. A rejected later gradient would not roll back these buffers.
#
# **Say it aloud:** "new equals one minus momentum times old, plus momentum times the batch statistic; the variance observation divides by B minus one before entering the moving average."
#
# **Predict first:** with momentum 0.1, starting from mean 0 and variance 1, the running mean and running variance of feature 0 after the batch whose first column is `(1, 3, 5)`.

# %%
class BatchNorm:
    """Batch normalisation for (B, D) inputs: batch statistics in train mode, stored statistics in eval mode."""

    def __init__(self, d, eps=1e-5, momentum=0.1):
        self.gamma, self.beta = np.ones(d), np.zeros(d)
        self.running_mean, self.running_var = np.zeros(d), np.ones(d)
        self.eps, self.momentum, self.training = eps, momentum, True

    def __call__(self, X):
        if self.training:
            B = X.shape[0]
            if B < 2:
                raise ValueError(f"train mode needs at least 2 examples, got {B}")
            mean, var = X.mean(axis=0), X.var(axis=0)
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * mean
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * var * B / (B - 1)
        else:
            mean, var = self.running_mean, self.running_var
        return self.gamma * (X - mean) / np.sqrt(var + self.eps) + self.beta


X2 = np.array([[2.0, 0.0], [4.0, 4.0], [9.0, 2.0]])
bn = BatchNorm(2, momentum=0.1)       # <- edit me: momentum
for k, batch in enumerate((X, X2), start=1):
    bn(batch)
    print(f"after update {k}: running mean {bn.running_mean}  running var {bn.running_var}")
bn.training = False
print("eval mode output for the first table:\n", bn(X))
print("train mode output was:\n", H_bn)

# %% [markdown]
# **What to notice.** After one update: `(0.3, 0.5)` and `(1.3, 2.2)`. After two: `(0.77, 0.65)` and `(2.47, 2.38)`. The stored variance of feature 0 used `8/2 = 4`, not `8/3`. The eval-mode output is far from the train-mode output: after two updates the state is still mostly its initial values.

# %% [markdown]
# The chapter's picture of the state over 60 batches, then the same experiment with your own settings.
#
# **Say it aloud:** "small momentum: slow and smooth; large momentum: fast and noisy."
#
# **Predict first:** with momentum 0.1, roughly how many batches until the starting value has faded to one tenth of its weight? (Solve `0.9^k = 0.1`.)

# %%
show("NN11_running_state.png")

# %%
momentum = 0.05          # <- edit me
batch_size = 8           # <- edit me
steps = 100              # <- edit me
rng = np.random.default_rng(0)
tracker = BatchNorm(1, momentum=momentum)
means, variances = [tracker.running_mean[0]], [tracker.running_var[0]]
for _ in range(steps):
    tracker(3.0 + 2.0 * rng.standard_normal((batch_size, 1)))
    means.append(tracker.running_mean[0])
    variances.append(tracker.running_var[0])

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
axes[0].plot(means, color="#0072B2")
axes[0].axhline(3.0, color="black", linestyle=":")
axes[0].set_title(f"running mean, momentum {momentum}")
axes[1].plot(variances, color="#D55E00", linestyle="--")
axes[1].axhline(4.0, color="black", linestyle=":")
axes[1].set_title(f"running variance, momentum {momentum}")
for ax in axes:
    ax.set_xlabel("training batches seen")
    ax.grid(True, color="#dddddd")
plt.show()
print("k with 0.9^k = 0.1:", round(math.log(0.1) / math.log(0.9), 1))
print("final running mean", round(means[-1], 4), " final running variance", round(variances[-1], 4))

# %% [markdown]
# **What to notice.** About 22 batches for momentum 0.1. With momentum 0.05 the curves are smoother and slower still. Try momentum 0.9: the state follows each batch almost completely and is as noisy as one batch.

# %% [markdown]
# ## Step 11: the bug of evaluating in train mode
#
# Two classes differ in the mean of one feature (around 8 and around 12). A batch normalisation layer learns its running statistics from mixed training batches. The classifier is "class 1 if the normalised feature is positive". The test set is sorted by class.
#
# **Say it aloud:** "in train mode a batch that holds one class has that class's mean subtracted from it."
#
# **Predict first:** the accuracy in train mode when each test batch holds one class only.

# %%
rng = np.random.default_rng(0)
labels_train = rng.integers(0, 2, size=2000)
x_train = (rng.standard_normal(2000) + 4.0 * labels_train + 8.0).reshape(-1, 1)
labels_test = np.repeat([0, 1], 100)
x_test = (rng.standard_normal(200) + 4.0 * labels_test + 8.0).reshape(-1, 1)

layer = BatchNorm(1)
for start in range(0, 2000, 50):
    layer(x_train[start:start + 50])
saved = (layer.running_mean.copy(), layer.running_var.copy())
print("running mean", layer.running_mean.round(4), " running variance", layer.running_var.round(4))


def accuracy(layer, batch_size):
    correct = 0
    for start in range(0, 200, batch_size):
        out = layer(x_test[start:start + batch_size]).ravel()
        correct += int(((out > 0).astype(int) == labels_test[start:start + batch_size]).sum())
    return correct / 200


for training in (False, True):
    for batch_size in (200, 100, 20):       # <- edit me
        layer.running_mean, layer.running_var = saved[0].copy(), saved[1].copy()
        layer.training = training
        acc = accuracy(layer, batch_size)
        print(f"{'train' if training else 'eval '} mode, test batches of {batch_size:3d}: accuracy {acc:.3f}"
              f"   running mean afterwards {layer.running_mean[0]:.4f}")

# %% [markdown]
# **What to notice.** Eval mode: `0.950` for every batch size, state unchanged. Train mode with one-class batches: about `0.49`, a coin flip, because the class information was the mean and the mean was subtracted. Train mode also moved the running mean: the test data changed the model's state.

# %% [markdown]
# ## Step 12: normalised is not decorrelated
#
# The cell batch-normalises two strongly related features and prints the covariance matrix before and after.
#
# **Say it aloud:** "the training batch-norm core rescales each feature separately; correlations between nonconstant features are unchanged. This example sets epsilon to zero and omits gain and shift."
#
# **Predict first:** the off-diagonal entry of the covariance matrix after normalisation, if the correlation before was −0.97.

# %%
rng = np.random.default_rng(0)
base = rng.standard_normal(5000)
Z = np.stack([3.0 * base + 1.0, -2.0 * base + 0.5 * rng.standard_normal(5000) + 7.0], axis=1)   # <- edit me
Hz, _, _ = normalise(Z, axis=0, eps=0.0)
print("before: variances", Z.var(axis=0).round(4), " correlation", round(np.corrcoef(Z.T)[0, 1], 4))
print("after : covariance matrix\n", (Hz.T @ Hz / len(Hz)).round(4))

# %% [markdown]
# **What to notice.** With epsilon zero and no affine step, the diagonal is 1 and 1; the off-diagonal entry is the old correlation, `−0.9696`. Positive epsilon changes each diagonal to `v/(v+eps)`; gain and shift can change the statistics again. Whitening would require an identity covariance matrix. Before a correlation diagnostic, flag zero-variance columns: correlations involving them are undefined. Use only positive-variance columns for correlations, or inspect the covariance matrix, which remains defined for constant columns.

# %% [markdown]
# ## Step 13: the layer normalisation class, forward and backward, on a `(B, T, D)` tensor
#
# The cell re-types the class of `code/09_transformer_numpy_backprop.py` (lines 177 to 199) as two functions and checks its backward pass against central differences for one input entry of every position.
#
# **Say it aloud:** "statistics along the last axis; gain and shift gradients summed over all positions; three terms for the input."
#
# **Predict first:** the shape of the stored scale for a `(2, 3, 4)` input, and the sum of `dx` at each position.

# %%
def ln_forward(x, gamma, beta, eps=1e-5):
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    rstd = 1.0 / np.sqrt(var + eps)
    xhat = (x - mu) * rstd
    return gamma * xhat + beta, (xhat, rstd, gamma)


def ln_backward(dy, cache):
    xhat, rstd, gamma = cache
    dgamma = (dy * xhat).reshape(-1, xhat.shape[-1]).sum(axis=0)
    dbeta = dy.reshape(-1, xhat.shape[-1]).sum(axis=0)
    g = dy * gamma
    dx = rstd * (g - g.mean(axis=-1, keepdims=True) - xhat * (g * xhat).mean(axis=-1, keepdims=True))
    return dx, dgamma, dbeta


rng = np.random.default_rng(0)
x13 = rng.standard_normal((2, 3, 4))         # (B, T, D)
dy13 = rng.standard_normal((2, 3, 4))
gamma13 = np.array([1.5, -0.5, 2.0, 1.0])
beta13 = np.array([0.1, 0.2, -0.3, 0.0])
y13, cache = ln_forward(x13, gamma13, beta13)
dx13, dgamma13, dbeta13 = ln_backward(dy13, cache)
print("scale shape:", cache[1].shape, "  largest |sum of dx at a position|:", f"{np.abs(dx13.sum(axis=-1)).max():.1e}")

step = 1e-6
worst = 0.0
for index in np.ndindex(x13.shape):
    plus, minus = x13.copy(), x13.copy()
    plus[index] += step
    minus[index] -= step
    numeric = ((dy13 * ln_forward(plus, gamma13, beta13)[0]).sum()
               - (dy13 * ln_forward(minus, gamma13, beta13)[0]).sum()) / (2 * step)
    worst = max(worst, abs(numeric - dx13[index]))
print("largest difference between the formula and central differences, all 24 entries:", f"{worst:.1e}")
alone, _ = ln_forward(x13[:1, :1], gamma13, beta13)
print("position [0, 0] alone equals its value inside the batch:", np.allclose(alone[0, 0], y13[0, 0]))

# %% [markdown]
# **What to notice.** One scale per position: shape `(2, 3, 1)`. Every position's `dx` sums to zero (up to rounding). The three-term formula agrees with central differences at all 24 entries to about `1e-9`. A position computed alone gives the same output: no leak, no modes, no state.

# %% [markdown]
# ## Step 14: post-norm and pre-norm, two Jacobians
#
# The cell builds the two blocks `N(x + F(x))` and `x + F(N(x))` for a small branch `F(v) = tanh(v W)` and measures their Jacobians by central differences.
#
# **Say it aloud:** "post-norm: the normaliser multiplies both paths. Pre-norm: the identity stands alone."
#
# **Predict first:** what is `K_pre` times the all-ones vector? What is the rank of `K_post` in four dimensions?

# %%
rng = np.random.default_rng(0)
W14 = 0.5 * rng.standard_normal((4, 4))
ones4, zeros4 = np.ones(4), np.zeros(4)


def F(v):
    return np.tanh(v @ W14)


def N(v):
    return ln_forward(v, ones4, zeros4)[0]


def post(v):
    return N(v + F(v))


def pre(v):
    return v + F(N(v))


def jacobian(f, at, step=1e-6):
    return np.stack([(f(at + step * e) - f(at - step * e)) / (2 * step) for e in np.eye(len(at))], axis=1)


x14 = np.array([0.5, -1.0, 2.0, 0.3])       # <- edit me
K_post, K_pre = jacobian(post, x14), jacobian(pre, x14)
print("K_pre  @ ones =", (K_pre @ ones4).round(6))
print("K_post @ ones =", (K_post @ ones4).round(4))
print("numerical ranks at tolerance 1e-8: pre =", np.linalg.matrix_rank(K_pre, tol=1e-8), " post =", np.linalg.matrix_rank(K_post, tol=1e-8))
print("numerical ranks at tolerance 1e-4: pre =", np.linalg.matrix_rank(K_pre, tol=1e-4), " post =", np.linalg.matrix_rank(K_post, tol=1e-4))
print("singular values of K_pre :", np.linalg.svd(K_pre, compute_uv=False).round(4))
print("singular values of K_post:", [f"{v:.3e}" for v in np.linalg.svd(K_post, compute_uv=False)])

# %% [markdown]
# **What to notice.** `K_pre @ ones = ones`: the identity path carries the all-ones direction untouched, because the normaliser kills it inside the branch. `K_post` has numerical rank 3 at tolerance `1e-8`, but 2 at the coarse tolerance `1e-4`: the coarse test discards a weak nonzero direction. With positive epsilon the core loses only the mean direction. The full block's weak singular value and its direction depend on the branch as well; they are not the bare core's radial eigenpair. `K_pre` has full rank here. The nonzero `K_post @ ones` also shows that its null input direction need not be the all-ones vector; with unit gains, the output-side constraint is `onesᵀ K_post=0`.

# %% [markdown]
# ## Try it 1
#
# Batch-normalise the one-feature batch `(0, 6)` with epsilon 7, gamma 2, beta 1, by hand. Then run the cell.
#
# **Say it aloud:** "mean three, centred minus three and three, variance nine, nine plus seven is sixteen, root four."
#
# **Predict first:** the two outputs and the variance of `h`.

# %%
col = np.array([[0.0], [6.0]])
Ht, mt, vt = normalise(col, axis=0, eps=7.0)
print("mean", mt.ravel(), " variance", vt.ravel(), " h", Ht.ravel(), " y", (2.0 * Ht + 1.0).ravel())
print("variance of h:", (Ht ** 2).mean(), "  v/(v+eps):", 9 / 16)

# %% [markdown]
# **Worked answer.** Mean 3; centred `(−3, 3)`; variance `(9+9)/2 = 9`; `s = sqrt(9+7) = 4`; `h = (−3/4, 3/4)`; `y = (−1/2, 5/2)`. Variance of `h`: `9/16 = v/(v+eps)`.

# %% [markdown]
# ## Try it 2
#
# Layer-normalise the token `(1, 1, 1, 5)` with epsilon 1; then apply RMSNorm with epsilon 2.
#
# **Say it aloud:** "layer norm centres first; RMSNorm does not."
#
# **Predict first:** both outputs.

# %%
token = np.array([1.0, 1.0, 1.0, 5.0])
print("layer norm:", core(token, 1.0), "   RMSNorm:", rms_norm(token, 2.0))

# %% [markdown]
# **Worked answer.** Layer norm: mean 2, centred `(−1, −1, −1, 3)`, variance 3, `s = sqrt(3+1) = 2`, output `(−1/2, −1/2, −1/2, 3/2)`. RMSNorm: mean of squares `(1+1+1+25)/4 = 7`, root `sqrt(7+2) = 3`, output `(1/3, 1/3, 1/3, 5/3)`.

# %% [markdown]
# ## Try it 3
#
# A batch normalisation layer for one feature has momentum 0.2 and starts at mean 0, variance 1. It sees `(4, 8)` then `(1, 3)` in train mode. Give the state after each batch.
#
# **Say it aloud:** "keep eighty per cent, add twenty per cent of the batch statistic; the variance observation divides by B minus one before entering the moving average."
#
# **Predict first:** four numbers.

# %%
t3 = BatchNorm(1, momentum=0.2)
for batch in (np.array([[4.0], [8.0]]), np.array([[1.0], [3.0]])):
    t3(batch)
    print("running mean", t3.running_mean, " running variance", t3.running_var)

# %% [markdown]
# **Worked answer.** Batch `(4, 8)`: mean 6, corrected variance `8/1 = 8`; state `0.2·6 = 1.2` and `0.8 + 0.2·8 = 2.4`. Batch `(1, 3)`: mean 2, corrected variance 2; state `0.96 + 0.4 = 1.36` and `1.92 + 0.4 = 2.32`.

# %% [markdown]
# ## Try it 4
#
# For the group `x = (0, 2)`, epsilon 3, upstream adjoint `u = (4, 0)`, compute `dx` with the three terms.
#
# **Say it aloud:** "the coordinate with no upstream gradient still gets a gradient, through the shared statistics."
#
# **Predict first:** `dx`, and its sum.

# %%
a1, a2, a3 = backward(np.array([0.0, 2.0]), 3.0, np.array([4.0, 0.0]))
print("terms:", a1, a2, a3, "  dx =", a1 + a2 + a3, "  sum =", (a1 + a2 + a3).sum())

# %% [markdown]
# **Worked answer.** `s = 2`, `h = (−1/2, 1/2)`, `mean(u) = 2`, `mean(u·h) = −1`. Term 1: `(2, 0)`. Term 2: `(−1, −1)`. Term 3: `−h·(−1)/2 = (−1/4, 1/4)`. Sum: `(3/4, −3/4)`, which adds to zero. The second coordinate has `u = 0` and still receives `−3/4`.

# %% [markdown]
# ## Try it 5
#
# Derive the zero Jacobian for two unequal features with epsilon zero. Then measure the small nonzero Jacobian at `(1,4)` with positive epsilon.
#
# **Say it aloud:** "at epsilon zero a nonconstant group of two reports only which entry is larger; positive epsilon preserves a scale signal."
#
# **Predict first:** the size of the Jacobian's entries for epsilon `1e-5`.

# %%
J2 = jacobian(lambda v: core(v, 1e-5), np.array([1.0, 4.0]))
print(J2)
print("formula for the surviving eigenvalue, eps / s^3:", 1e-5 / (2.25 + 1e-5) ** 1.5)

# %% [markdown]
# **Worked answer.** With epsilon zero, `I − 11ᵀ/2` and `ccᵀ/(2s²)` are both `[[1/2, −1/2], [−1/2, 1/2]]`, so their difference is the zero matrix. With epsilon `1e-5` the entries are about `±1.5e-6`: the single surviving eigenvalue is `eps/s³ ≈ 3e-6`, split over the entries. For positive epsilon, width 2 has rank 1. Its surviving gain is weak when variance is large relative to epsilon; it is not exactly zero.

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
