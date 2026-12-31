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
# # ML03 workbench: features, train-owned preprocessing and column meaning
#
# Companion to [lesson ML03](../../prereq/research/machine_learning/lessons/ml03_features_and_owned_preprocessing.md). It follows the lesson's order: a feature map on four houses, standardisation by hand with both divisors, the zero-variance and overflow cases, the pooled leak and unit changes, the coefficient transform, gradient descent on two scales, the two leak simulations, missing values, one-hot encoding and its rank, polynomial features, and an object that owns its statistics.
#
# **How to use each step.** Before each code cell a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. The cell after it, **What to notice**, says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`. Re-run from that cell downwards.
#
# **Run time:** a few seconds. The notebook uses the standard library, NumPy, Matplotlib and SymPy. It writes only into a temporary folder.

# %% [markdown]
# ## Step 0: set up
#
# This cell imports the libraries, loads the lesson's figure script by its file path, draws all its figures into a temporary folder, and defines `show(name)` to display one of them.
#
# **Say it aloud:** "make draws every figure of the lesson into the folder it is given and returns the paths."
#
# **Predict first:** how many figures does the lesson show?

# %%
import importlib.util
import json
import math
import tempfile
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from IPython.display import Image, display

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "fML03.py"
spec = importlib.util.spec_from_file_location("fML03", script)
fML03 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fML03)

figure_folder = Path(tempfile.mkdtemp(prefix="pqML03_"))
figure_paths = {p.name: p for p in fML03.make(figure_folder)}
# %matplotlib inline
print(len(figure_paths), "figures:", sorted(figure_paths))


def show(name):
    """Display one of the lesson's figures, freshly drawn."""
    display(Image(filename=str(figure_paths[name])))


# %% [markdown]
# **What to notice.** Nine figures. `%matplotlib inline` comes after `make` because `make` switches Matplotlib to a file-only mode.

# %% [markdown]
# ## Step 1: a feature map turns raw records into numbers
#
# The cell computes φ(r) for four houses and the prediction `a + w·φ(r)`, then builds the same features with the first two columns swapped.
#
# **Say it aloud:** "g of r equals a plus w transpose phi of r."
#
# **Predict first:** what does the first house predict when its area and age columns are swapped but the weights are not?

# %%
records = [(50, 2, 1990, "north"), (80, 4, 2005, "south"), (120, 4, 1975, "north"), (60, 2, 2015, "east")]
REFERENCE_YEAR = 2026                                         # <- edit me


def phi(area, rooms, built, district):
    return [area, REFERENCE_YEAR - built, area / rooms, 1 if district == "north" else 0]


a, w = 20, np.array([2, -1, 1, 10])                           # <- edit me
F = np.array([phi(*r) for r in records], dtype=float)
print("features:\n", F)
print("predictions:", a + F @ w)
print("swapped area/age columns, same w:", a + F[:, [1, 0, 2, 3]] @ w)
show("ML03_feature_map.png")

# %% [markdown]
# **What to notice.** 119, 179, 249, 159 with the right order; 77, 2, 42, 12 with the swap. No error is raised: the shapes still match. The column names belong to the model.

# %% [markdown]
# ## Step 2: standardise five values by hand, with the divisor stated
#
# The cell computes μ, v (divisor m), s and z exactly with `Fraction`, then the same with divisor m − 1.
#
# **Say it aloud:** "z sub i equals the quantity x sub i minus mu, over s."
#
# **Predict first:** with x = [7, 9, 10, 11, 13], what are μ and s with divisor m? What is the mean square of z with divisor m − 1?

# %%
x = [7, 9, 10, 11, 13]                                        # <- edit me
m = len(x)
mu = sum(Fraction(v) for v in x) / m
dev = [Fraction(v) - mu for v in x]
v_m = sum(d * d for d in dev) / m
v_m1 = sum(d * d for d in dev) / (m - 1)
print("mu =", mu, " deviations", [str(d) for d in dev], " sum", sum(dev))
print("v (divisor m) =", v_m, " s =", math.sqrt(v_m), "   v (divisor m-1) =", v_m1, " s =", round(math.sqrt(v_m1), 6))
z = [float(d) / math.sqrt(v_m) for d in dev]
print("z (divisor m):", np.round(z, 6), " mean", round(float(np.mean(z)), 12), " mean square", round(float(np.mean(np.square(z))), 12))
z1 = [float(d) / math.sqrt(v_m1) for d in dev]
print("mean square of z with divisor m-1:", round(float(np.mean(np.square(z1))), 6), "= (m-1)/m =", (m - 1) / m)
show("ML03_standardize.png")

# %% [markdown]
# **What to notice.** μ = 10, s = 2, z = −1.5, −0.5, 0, 0.5, 1.5 with mean 0 and mean square 1. With divisor m − 1 the mean square is (m − 1)/m = 0.8: the identity "mean square one" belongs to the divisor m. Change `x` to any five numbers that are not all equal and check that mean 0 and mean square 1 still hold.

# %% [markdown]
# ## Step 3: the zero-variance convention and an overflow that hides
#
# The cell standardises a constant column with the convention s = 1, then a column whose squares overflow, and checks finiteness.
#
# **Say it aloud:** "s equals one if v is zero, otherwise the square root of v; and the flag records which case happened."
#
# **Predict first:** what z does the overflowing column [1e200, −1e200, 0] get if nobody checks?

# %%
const = np.array([7.0, 7.0, 7.0])
v = const.var()
s = 1.0 if v == 0 else math.sqrt(v)
print("constant column: v =", v, " s =", s, " z =", (const - const.mean()) / s, " query 9 ->", (9 - const.mean()) / s)

big = np.array([1e200, -1e200, 0.0])
with np.errstate(over="ignore"):
    v_big = ((big - big.mean()) ** 2).mean()
z_big = (big - big.mean()) / np.sqrt(v_big)
print("huge column: v =", v_big, " z =", z_big, " finite v?", math.isfinite(v_big))
t = big / 1e200
print("correct z:", np.round((t - t.mean()) / t.std(), 6))

# %% [markdown]
# **What to notice.** The constant column maps to zeros and the query 9 to 2. The huge column's z prints as harmless zeros because v overflowed to infinity; the finiteness check is what catches it. (`np.errstate(over="ignore")` silences NumPy's warning here so that the notebook writes nothing to the error stream; in your own code, check `math.isfinite` instead of silencing.)

# %% [markdown]
# ## Step 4: the train-only fit, the pooled leak and a change of units, exactly
#
# The cell fits [0, 2, 4], transforms the query 10, repeats with the query pooled into the fit, and checks that u = c·x + d leaves z unchanged for c > 0.
#
# **Say it aloud:** "the pooled control fits on the query too, so the query helps choose its own ruler."
#
# **Predict first:** the pooled z of the query is smaller or larger than the train-only z?

# %%
def fit_exact(rows):
    rows = [sp.nsimplify(r) for r in rows]
    mu = sum(rows) / len(rows)
    var = sum((r - mu) ** 2 for r in rows) / len(rows)
    return mu, sp.sqrt(var)


train, query = [0, 2, 4], 10                                  # <- edit me
mu, s = fit_exact(train)
mu_p, s_p = fit_exact(train + [query])
print("train-only:", mu, s, "->", sp.radsimp((query - mu) / s), "~", sp.N((query - mu) / s, 7))
print("pooled:    ", mu_p, s_p, "->", sp.radsimp((query - mu_p) / s_p), "~", sp.N((query - mu_p) / s_p, 7))
c, d = 3, 10                                                  # <- edit me (try a negative c)
mu_u, s_u = fit_exact([c * r + d for r in train])
print("z in u units:", [sp.radsimp((c * r + d - mu_u) / s_u) for r in train],
      " z in x units:", [sp.radsimp((r - mu) / s) for r in train])

# %% [markdown]
# **What to notice.** 2√6 ≈ 4.898979 against 3√14/7 ≈ 1.603567: the pooled fit shrinks the query's own z. With c > 0 the two lists of z agree; with c < 0 every sign flips, because a scale is positive.

# %% [markdown]
# ## Step 5: coefficients change when the coordinates change
#
# The cell fits least squares on raw x and on standardised z and checks `a_z = a + b·μ` and `b_z = b·s`.
#
# **Say it aloud:** "g equals the quantity a plus b mu, plus the quantity b s, times z."
#
# **Predict first:** do the two fits give different predictions?

# %%
xr = np.array([0.0, 1.0, 2.0, 4.0, 8.0])
yr = np.array([1.0, 2.0, 2.0, 5.0, 9.0])
mu_r, s_r = xr.mean(), xr.std()
th_raw = np.linalg.lstsq(np.column_stack([np.ones(5), xr]), yr, rcond=None)[0]
th_std = np.linalg.lstsq(np.column_stack([np.ones(5), (xr - mu_r) / s_r]), yr, rcond=None)[0]
print("raw [a, b]:", np.round(th_raw, 6), "  standardized [a_z, b_z]:", np.round(th_std, 6))
print("a + b mu, b s:", np.round([th_raw[0] + th_raw[1] * mu_r, th_raw[1] * s_r], 6))

# %% [markdown]
# **What to notice.** The standardised coefficients are the raw ones transformed by `a + bμ` and `b·s`; the fitted line is the same. Storing `[3.8, 2.899138]` without μ = 3 and s = 2.828427 would leave a model nobody can apply to raw inputs.

# %% [markdown]
# ## Step 6: gradient descent pays for unequal scales (a plot you can change)
#
# The cell runs gradient descent with step size 1/L on two orthogonal features whose scales differ by `ratio`, counts the steps, and draws the loss contours with the path.
#
# **Say it aloud:** "the curvature along a weight is proportional to its feature's scale squared, so the condition number is the ratio squared."
#
# **Predict first:** with `ratio = 10`, how many steps? With `ratio = 3`?

# %%
ratio = 10.0                                                  # <- edit me
x1 = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
base = np.array([1.0, -2.0, 0.0, 2.0, -1.0])
X = np.column_stack([x1, ratio * base])
y6 = 3 * x1 + 2 * base + np.array([1, -1, 0, -1, 1.0])     # the lesson's targets [-3, -8, 0, 6, 5]


def run_gd(X, y, tol=1e-10):
    m = len(y)
    H = 2 * X.T @ X / m
    alpha = 1 / np.linalg.eigvalsh(H).max()
    best_w = np.linalg.solve(X.T @ X, X.T @ y)
    best = np.mean((y - X @ best_w) ** 2)
    w = np.zeros(2)
    path = [w.copy()]
    for k in range(1, 10 ** 6):
        w = w + alpha * 2 * X.T @ (y - X @ w) / m
        path.append(w.copy())
        if np.mean((y - X @ w) ** 2) - best < tol:
            return k, np.array(path), best_w, np.linalg.cond(H)


for name, M in (("raw", X), ("standardized", X / X.std(axis=0))):
    k, path, best_w, kappa = run_gd(M, y6)
    print(f"{name:12s}: condition number {kappa:.0f}, steps {k}")
k, path, best_w, kappa = run_gd(X, y6)
fig, ax = plt.subplots(figsize=(7, 4))
g1 = np.linspace(-0.5, best_w[0] * 1.5 + 0.5, 200)
g2 = np.linspace(-abs(best_w[1]) * 2 - 0.1, abs(best_w[1]) * 3 + 0.1, 200)
G1, G2 = np.meshgrid(g1, g2)
L = ((y6[None, None, :] - (G1[..., None] * X[:, 0] + G2[..., None] * X[:, 1])) ** 2).mean(axis=-1)
ax.contour(G1, G2, L, levels=12, colors="grey", linewidths=0.8)
ax.plot(path[:, 0], path[:, 1], "-", color="#0072B2", label=f"path, {k} steps")
ax.plot(*best_w, "*", color="#D55E00", ms=14, label="minimum")
ax.set_xlabel("w1")
ax.set_ylabel("w2")
ax.set_title(f"raw features, scale ratio {ratio:g}: condition number {kappa:.0f}")
ax.legend()
plt.show()
show("ML03_gd_scale.png")

# %% [markdown]
# **What to notice.** Ratio 10 gives condition number 100 and 1290 steps; standardised gives 1 step. Try `ratio = 3` and `ratio = 30`: the steps grow roughly with the ratio squared (the lesson's investigation measures the slope: 2.039).

# %% [markdown]
# ### A small correlation screen before the simulation
#
# The cell traces centering, dot products, norm division and the selected index. Column means are 1 and 0; the target mean is 3. The first centered column equals the centered target, so its correlation is `2/(sqrt(2)*sqrt(2))=1`. The second dot product is zero, so its correlation is zero. These nonconstant columns have positive norms; constant columns need a separate policy.
#
# **Say it aloud:** "sort negative absolute correlations, then keep the first column index."
#
# **Predict first:** which column index will be selected?

# %%
import numpy as np

X = np.array([[0.0, 1.0], [1.0, -2.0], [2.0, 1.0]])
y = np.array([2.0, 3.0, 4.0])
Xc, yc = X - X.mean(axis=0), y - y.mean()
print("means:", X.mean(axis=0), "target mean:", y.mean())
print("centered columns:", Xc.T.tolist(), "centered target:", yc.tolist())
dots = Xc.T @ yc
norm_products = np.linalg.norm(Xc, axis=0) * np.linalg.norm(yc)
corr = dots / norm_products
print("dot products:", dots, "norm products:", norm_products.round(6))
print("correlations:", corr.round(6))
selected = np.argsort(-np.abs(corr))[:1]
print("selected column indices:", selected)

# %% [markdown]
# **What to notice.** The correlations are 1 and 0; keeping the strongest magnitude selects index 0, not the number 1. The simulation applies the same calculation to many columns.

# %% [markdown]
# ## Step 7: produce the leak for real, twice
#
# The cell repeats the lesson's two simulations with the repetitions you choose: a scaler fitted on all rows before a ridge fit, and a target-reading screening step.
#
# `fit_ridge` minimises `SSE + lam * sum(w_j**2)`, with an unpenalised intercept. Its square `D=diag(0,1,...)` gives gradient `-2*A.T@(y-A@theta)+2*lam*D@theta`; setting this to zero gives the system below. The reported errors are means, but the fit uses a sum. Dividing the whole objective by m gives an equivalent mean-loss penalty `lam/m` (5/20 = 1/4 here).
#
# **Say it aloud:** "optimism is the reported test error minus the error on fresh rows; negative means the report looks better than the truth."
#
# **Predict first:** which leak moves the held-out score more?

# %%
reps_scaler = 400                                              # <- edit me (the lesson uses 2000)
lam = 5.0                                                      # <- edit me (0 gives plain least squares)
rng = np.random.default_rng(0)
SCALES = np.array([1.0, 1.0, 10.0, 100.0, 1000.0])


def draw(n):
    Xd = rng.standard_normal((n, 5)) * SCALES
    return Xd, Xd[:, 0] + Xd[:, 2] / 10 + rng.standard_normal(n)


def fit_ridge(Z, y, lam):
    A = np.column_stack([np.ones(len(Z)), Z])
    D = np.eye(A.shape[1])
    D[0, 0] = 0
    return np.linalg.solve(A.T @ A + lam * D, A.T @ y)


diff = {"train only": [], "all rows": []}
for _ in range(reps_scaler):
    Xtr, ytr = draw(20)
    Xte, yte = draw(20)
    Xn, yn = draw(1000)
    for name, rows in (("train only", Xtr), ("all rows", np.vstack([Xtr, Xte]))):
        mu_s, s_s = rows.mean(axis=0), rows.std(axis=0)
        th = fit_ridge((Xtr - mu_s) / s_s, ytr, lam)
        rep = np.mean((yte - th[0] - ((Xte - mu_s) / s_s) @ th[1:]) ** 2)
        fresh = np.mean((yn - th[0] - ((Xn - mu_s) / s_s) @ th[1:]) ** 2)
        diff[name].append(rep - fresh)
for name, vals in diff.items():
    vals = np.array(vals)
    print(f"scaler on {name:10s}: mean(reported - fresh) = {vals.mean():+.4f} (se {vals.std(ddof=1) / np.sqrt(len(vals)):.4f})")

rng2 = np.random.default_rng(1)
r2 = {"train only": [], "all rows": []}
for _ in range(200):                                            # <- edit me
    Xs = rng2.standard_normal((40, 200))
    ys = rng2.standard_normal(40)
    for name, (Xf, yf) in (("train only", (Xs[:20], ys[:20])), ("all rows", (Xs, ys))):
        Xc, yc = Xf - Xf.mean(axis=0), yf - yf.mean()
        cols = np.argsort(-np.abs(Xc.T @ yc / (np.linalg.norm(Xc, axis=0) * np.linalg.norm(yc))))[:5]
        A = np.column_stack([np.ones(20), Xs[:20, cols]])
        th = np.linalg.lstsq(A, ys[:20], rcond=None)[0]
        pred = th[0] + Xs[20:, cols] @ th[1:]
        r2[name].append(1 - np.mean((ys[20:] - pred) ** 2) / np.mean((ys[20:] - ys[:20].mean()) ** 2))
for name, vals in r2.items():
    print(f"screening on {name:10s}: mean held-out R^2 = {np.mean(vals):+.3f}")
show("ML03_leak_simulation.png")

# %% [markdown]
# **What to notice.** The scaler leak is lost in the noise (the lesson's paired estimate with 2000 repetitions is +0.0033 ± 0.0011: tiny, and not in the optimistic direction). The screening leak turns a pure-noise target into a positive held-out R². Set `lam = 0`: the two scaler pipelines then give identical predictions, because the design here has full column rank: plain least squares with an intercept preserves the fitted function under these coordinate changes in exact arithmetic. The plotted R² compares with the training-sample mean; zero is equal performance to that baseline, not a population upper bound. A frozen pooled predictor can run on fresh rows, but pooled rows do not provide independent evaluation.

# %% [markdown]
# ## Step 8: missing values and what each policy assumes
#
# The cell simulates a column with MCAR or MNAR missingness, imputes the observed mean, and reports the bias and the shrunken spread.
#
# **Say it aloud:** "MCAR: the probability of being missing is the same for all cases."
#
# **Predict first:** under MNAR with high values missing, is the observed mean too high or too low?

# %%
p_high, p_low, threshold = 0.8, 0.1, 60.0                       # <- edit me
rng3 = np.random.default_rng(0)
xm = rng3.normal(50.0, 10.0, size=100000)
mcar = rng3.random(xm.size) < 0.30
mnar = rng3.random(xm.size) < np.where(xm > threshold, p_high, p_low)
for name, miss in (("MCAR", mcar), ("MNAR", mnar)):
    h = xm[~miss].mean()
    filled = np.where(miss, h, xm)
    print(f"{name}: {miss.mean():.1%} missing, observed mean {h:.2f} (complete {xm.mean():.2f}), "
          f"imputed std {filled.std():.2f} (complete {xm.std():.2f})")
show("ML03_missing.png")

# %% [markdown]
# **What to notice.** Under independent sampling, MCAR makes the observed mean unbiased conditional on observing at least one value; sample means can still differ. This asymmetric MNAR mechanism shifts the observed mean low (47.84 here). MNAR need not bias a mean: symmetric loss of both tails can preserve it. Setting `p_high = p_low` gives MCAR, which removes selection bias, not all sample fluctuation.

# %% [markdown]
# ## Step 9: one-hot encoding, the unknown column and the rank
#
# The cell fits a sorted vocabulary on training labels, encodes known and unknown labels, and computes the rank of the design with an intercept.
#
# **Say it aloud:** "the category columns add up to the ones column, so the design has a redundant column."
#
# **Predict first:** with labels red, blue, red, blue and columns [intercept, blue, red, UNKNOWN], what is the rank?

# %%
train_labels = ["red", "blue", "red", "blue"]                   # <- edit me
vocab = tuple(sorted(set(train_labels)))


def encode(c):
    if not isinstance(c, str) or not c or not all(32 <= ord(ch) <= 126 for ch in c):
        raise ValueError("category must be a nonempty printable ASCII string")
    return [int(c == k) for k in vocab] + [int(c not in vocab)]


C = np.array([encode(c) for c in train_labels], dtype=float)
A = np.column_stack([np.ones(len(C)), C])
print("vocabulary:", vocab, " green ->", encode("green"))
print("design columns:", A.shape[1], " rank:", np.linalg.matrix_rank(A))
print("drop the first category and UNKNOWN: rank", np.linalg.matrix_rank(np.column_stack([np.ones(len(C)), C[:, 1:-1]])),
      "of", 1 + C.shape[1] - 2)
show("ML03_one_hot.png")

# %% [markdown]
# **What to notice.** Rank 2 of 4: one dependence from the sum, one from the all-zero UNKNOWN column. Add "green" to `train_labels`: the vocabulary grows and UNKNOWN is still zero in training.

# %% [markdown]
# ### Changing the polynomial basis
#
# For frozen mu and s>0, `t=mu+s*z`, so multiplying out gives `t**2=mu**2+2*mu*s*z+s**2*z**2`. Substituting into `a+b*t+c*t**2` gives coefficients `a+b*mu+c*mu**2`, `b*s+2*c*mu*s` and `c*s**2`. The inverse `z=(t-mu)/s` recovers the old basis. Keeping the intercept therefore preserves the quadratic family, though its condition number can change. Alternatively, scaling powers separately with positive scales uses `q1=(t-mu1)/s1`, `q2=(t**2-mu2)/s2`; the new coefficients are `a+b*mu1+c*mu2`, `b*s1`, `c*s2`. Equal coefficient penalties need not be preserved in either basis.
#
# **Say it aloud:** "the same quadratic, with an intercept and two weights in a new basis."
#
# **Predict first:** what happens to `1+2*t+3*t**2` when `t=2+2*z`?

# %%
import sympy as sp

t, z, mu, s = sp.symbols("t z mu s", nonzero=True)
print("t squared in z coordinates:", sp.expand((mu + s*z)**2))
g_raw = 1 + 2*t + 3*t**2
g_z = sp.expand(g_raw.subs(t, 2 + 2*z))
print("raw model:", g_raw, "rewritten:", g_z)
print("at t=4, z=1:", g_raw.subs(t, 4), g_z.subs(z, 1))
print("identity difference:", sp.simplify(g_raw - g_z.subs(z, (t-2)/2)))

# %% [markdown]
# **What to notice.** The new coefficients are 17, 28 and 12; t=4 and z=1 both give 57. Substituting back gives zero difference for every t. The next cell measures the conditioning of the different designs.

# %% [markdown]
# ## Step 10: polynomial features and their condition numbers
#
# The cell builds powers of t from 0 to `t_max` up to `degree` and compares three designs.
#
# **Say it aloud:** "standardise t on the training rows, then take powers of z."
#
# **Predict first:** at degree 5 with t from 0 to 10, which design has the smallest condition number?

# %%
degree, t_max = 5, 10.0                                          # <- edit me
tt = np.linspace(0.0, t_max, 11)
P = np.vander(tt, degree + 1, increasing=True)
After = P.copy()
After[:, 1:] = (P[:, 1:] - P[:, 1:].mean(axis=0)) / P[:, 1:].std(axis=0)
zt = (tt - tt.mean()) / tt.std()
print("raw powers:", f"{np.linalg.cond(P):.3g}", "  powers then standardise:", f"{np.linalg.cond(After):.3g}",
      "  standardise then powers:", f"{np.linalg.cond(np.vander(zt, degree + 1, increasing=True)):.3g}")
show("ML03_poly.png")

# %% [markdown]
# **What to notice.** 3.66e+05, 1.66e+03 and 41.2 with the lesson's settings. Set `t_max = 1000.0`: the raw design's condition number explodes while the standardise-first design does not change (standardising removes the units).

# %% [markdown]
# ## Step 11: an object that owns its statistics
#
# The cell defines a small standardiser that copies its training values, rejects variance underflow and nonfinite arithmetic, and saves its state exactly with `float.hex`. Its public state can still be reassigned: copying prevents caller aliasing, not deliberate state edits. A class bundles data and methods; `self` is the current instance, and `__init__` initialises a new one (lesson 060).
#
# **Say it aloud:** "fit reads the training rows once; transform only reads the frozen state."
#
# **Predict first:** after the caller changes its rows to [100, 2, 4], what does the query 10 map to?

# %%
class NotFittedError(RuntimeError):
    pass


class Owned:
    def __init__(self):
        self.state = None

    def fit(self, column):
        if self.state is not None:
            raise RuntimeError("already fitted")
        if not column or any(isinstance(v, bool) or not isinstance(v, (int, float))
                             or not math.isfinite(v) for v in column):
            raise ValueError("fit needs finite numerical values")
        col = [float(v) for v in column]                        # a copy
        if all(v == col[0] for v in col):
            mu, var = col[0], 0.0                 # identical copied values: exact constant case
        else:
            values = np.array(col, dtype=float)
            operation = "mean"
            try:
                with np.errstate(over="raise", under="raise", invalid="raise", divide="raise"):
                    mu = float(values.mean())
                    operation = "centering"
                    deviations = values - mu
                    operation = "squared deviations"
                    squares = np.square(deviations)
                    operation = "variance mean"
                    var = float(squares.mean())
            except FloatingPointError as e:
                raise ValueError(f"column: {operation} arithmetic failure ({e})") from e
            if var <= 0:
                raise ValueError("column: nonpositive variance for unequal values")
        if not (math.isfinite(mu) and math.isfinite(var)):
            raise ValueError("column: nonfinite statistics")
        self.state = (mu, math.sqrt(var) if var > 0 else 1.0)
        return self

    def transform(self, v):
        if self.state is None:
            raise NotFittedError("fit before transform")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError("query must be finite and numerical")
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise", under="raise"):
                out = (np.float64(v) - self.state[0]) / self.state[1]
        except FloatingPointError as e:
            raise ValueError("transform arithmetic failure") from e
        if not np.isfinite(out):
            raise ValueError("nonfinite transform")
        return float(out)

    def save(self):
        return json.dumps([x.hex() for x in self.state])


obj = Owned()
try:
    obj.transform(10)
except NotFittedError as e:
    print(type(e).__name__, "-", e)
caller = [0, 2, 4]                                              # <- edit me
obj.fit(caller)
caller[0] = 100
print("query 10 ->", obj.transform(10), " (2*sqrt(6) =", 2 * math.sqrt(6), ")")
saved = obj.save()
loaded = Owned()
loaded.state = tuple(float.fromhex(s) for s in json.loads(saved))
print("saved:", saved, " exact round trip:", loaded.state == obj.state)
for tiny_or_huge in ([-1e-200, 1e-200], [-1e200, 1e200],
                     [0.0, 1e-161, 2e-161], [-2.0**-537, 0.0, 2.0**-537]):
    try:
        Owned().fit(tiny_or_huge)
    except ValueError as e:
        print("rejected fit:", e)
try:
    Owned().fit([0.0, 1.0]).transform(1e308)
except ValueError as e:
    print("rejected query:", e)
constant = Owned().fit([0.1, 0.1, 0.1])
print("constant 0.1: state", constant.state, "training z", [constant.transform(0.1)] * 3)
show("ML03_fit_transform.png")

# %% [markdown]
# **What to notice.** 4.898979… both before and after the caller's edit, because `fit` copied the values. The hexadecimal text reloads to bit-identical floats. The final probes reject underflow during squaring and variance reduction, overflowing squared deviations, and an overflowing transformed query. Underflow need not produce zero. Equal copied floats take a separate constant branch: even repeated 0.1 stores its own value as the mean and scale 1, giving training zeros.

# %% [markdown]
# ## Try it
#
# Five exercises. Each has a worked answer in the cell below it; try first.
#
# **Try it 1.** Standardise `[3, 5, 7, 9, 11]` with divisor m and transform the query 15. Check that 15 maps to 2√2.

# %%
col = np.array([3, 5, 7, 9, 11.0])
print("mu", col.mean(), " s", round(col.std(), 6), " query 15 ->", round((15 - col.mean()) / col.std(), 6),
      " 2*sqrt(2) =", round(2 * math.sqrt(2), 6))

# %% [markdown]
# **Try it 2.** Fit the scaler on all five rows `[0, 2, 4, 10, 12]` and on the first three only. Transform the value 10 both ways.

# %%
allr = np.array([0, 2, 4, 10, 12.0])
for name, rows in (("all rows", allr), ("first three", allr[:3])):
    print(f"{name:11s}: 10 -> {(10 - rows.mean()) / rows.std():.6f}")

# %% [markdown]
# **Try it 3.** Show that imputing the observed mean into `[20, None, 40, None, 30]` shrinks the variance (divisor m) from 200/3 to 40.

# %%
raw = [20, None, 40, None, 30]
obs = [Fraction(v) for v in raw if v is not None]
h = sum(obs) / len(obs)
imp = [h if v is None else Fraction(v) for v in raw]
pvar = lambda xs: sum((q - sum(xs) / len(xs)) ** 2 for q in xs) / len(xs)
print("observed variance", pvar(obs), " imputed variance", pvar(imp))

# %% [markdown]
# **Try it 4.** Find two different coefficient vectors for the design `[intercept, blue, red]` (no UNKNOWN column) on the rows red, blue that give the same predictions.

# %%
A4 = np.array([[1, 0, 1], [1, 1, 0]], dtype=float)
t1 = np.array([10.0, 1.0, 3.0])
t2 = t1 + 4 * np.array([1.0, -1.0, -1.0])
print(A4 @ t1, A4 @ t2)

# %% [markdown]
# **Try it 5.** For g = 1 + 2x + 3u + 4xu, compute the change in g when x goes from 1 to 2 at u = −1, and check it against b + d·u.

# %%
g = lambda x, u: 1 + 2 * x + 3 * u + 4 * x * u
print("change", g(2, -1) - g(1, -1), " b + d*u =", 2 + 4 * (-1))

# %% [markdown]
# **What to notice.** Try it 1: 2.828427 both ways. Try it 2: 0.950255 against 4.898979: fitting on all rows pulls the value towards the centre. Try it 3: 200/3 and 40. Try it 4: both give [13, 11]. Try it 5: −2 both ways; at u = −1 the slope in x is negative.
