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
# # ML04 workbench: ridge, feature capacity and conditional bias/variance
#
# Companion to [lesson ML04](../../prereq/research/machine_learning/lessons/ml04_regularized_regression_and_capacity.md). It follows the lesson's order: the glossary objects, ridge on two features for any λ, the gradient check and the SUM/MEAN conventions, weight decay converging to ridge, uniqueness and conditioning, the augmented system, the hand rows, a unit change, the quadratic and its control rows, λ chosen on validation, the degree U-curve, bias and variance by refitting, and the best-λ investigation.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction down, then run the cell. The cell after it, **What to notice**, says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`. Re-run from that cell downwards.
#
# **Run time:** a few seconds. Libraries: the standard library, NumPy, Matplotlib and SymPy. The notebook writes only into a temporary folder.

# %% [markdown]
# ## Step 0: set up
#
# This cell imports the libraries, loads the lesson's figure script from its file path, draws every figure into a temporary folder, and defines `show(name)` to display one of them.
#
# **Say it aloud:** "make draws every figure of the lesson into the folder it is given."
#
# **Predict first:** how many figures does the lesson show?

# %%
import importlib.util
import tempfile
from fractions import Fraction as Fr
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from IPython.display import Image, display

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "fML04.py"
spec = importlib.util.spec_from_file_location("fML04", script)
fML04 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fML04)

figure_folder = Path(tempfile.mkdtemp(prefix="pqML04_"))
figure_paths = {p.name: p for p in fML04.make(figure_folder)}
# %matplotlib inline
print(len(figure_paths), "figures:", sorted(figure_paths))


def show(name):
    """Display one of the lesson's figures, freshly drawn."""
    display(Image(filename=str(figure_paths[name])))


def ridge(F, y, lam):
    """Ridge with an unpenalized intercept (SUM convention). Returns theta = (a, w...)."""
    F = np.asarray(F, dtype=float).reshape(len(y), -1)
    A = np.column_stack([np.ones(len(y)), F])
    D = np.eye(A.shape[1])
    D[0, 0] = 0.0
    return np.linalg.solve(A.T @ A + lam * D, A.T @ np.asarray(y, dtype=float))


# %% [markdown]
# **What to notice.** The helper’s square `D=diag(0,1,...)` is the mask `M=D_selector.T @ D_selector` for the rectangular selector in Step 1. Since M²=M, adding λM implements the same penalty. Seven figures. `%matplotlib inline` comes after `make` because `make` switches Matplotlib to a file-only mode. The helper `ridge` is used in several steps below.

# %% [markdown]
# ## Step 1: the glossary objects, as arrays
#
# The cell builds A=[ones, F], D=[0, I], and computes Dθ, the SSE and the objective for a θ you choose.
#
# **Say it aloud:** "D theta is theta with the intercept removed."
#
# **Predict first:** with θ=(5, 3, −2), what is ‖Dθ‖²? Does changing the intercept change it?

# %%
F = np.array([[-1.0, 2.0], [0.0, -1.0], [1.0, -1.0]])
y1 = np.array([1.0, 2.0, 2.0])
theta = np.array([5.0, 3.0, -2.0])                                # <- edit me
lam1 = 1.0                                                        # <- edit me
A = np.column_stack([np.ones(3), F])
D = np.hstack([np.zeros((2, 1)), np.eye(2)])
r = y1 - A @ theta
print("A =\n", A, "\nD =\n", D)
print("D theta =", D @ theta, " ||D theta||^2 =", (D @ theta) @ (D @ theta))
print("SSE =", r @ r, " J_sum =", r @ r + lam1 * (D @ theta) @ (D @ theta))

# %% [markdown]
# **What to notice.** ‖Dθ‖²=13, SSE 98 and J 111. Change the first entry of `theta`: the SSE changes, the penalty does not.

# %% [markdown]
# ## Step 2: ridge on two centered features, for any λ (a plot you can change)
#
# The cell solves `(XᵀX+λI)w=Xᵀy_c` in exact fractions for the λ values you list and draws the weight path.
#
# **Say it aloud:** "w equals the inverse of X transpose X plus lambda I, times X transpose y centered."
#
# **Predict first:** at λ=10, are both weights still positive? Which one shrinks more in relative terms?

# %%
X2 = np.array([[-1.0, -1.0], [0.0, 1.0], [1.0, 0.0]])
y2 = np.array([-1.0, 3.0, 4.0])
lams = [0, 1, 10]                                                 # <- edit me (try 0.5, 2, 100)
yc = y2 - y2.mean()
G = sp.Matrix(X2.astype(int).T @ X2.astype(int))
c = sp.Matrix([int(v) for v in X2.T @ yc])
for lam in lams:
    w = (G + sp.nsimplify(lam) * sp.eye(2)).solve(c)
    print(f"lambda = {lam}: w = {list(w)} = {[round(float(v), 6) for v in w]}")
grid = np.logspace(-2, 3, 200)
path = np.array([np.linalg.solve(X2.T @ X2 + l * np.eye(2), X2.T @ yc) for l in grid])
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.semilogx(grid, path[:, 0], "-", label="w1")
ax.semilogx(grid, path[:, 1], "--", label="w2")
for lam in lams:
    if lam > 0:
        ax.axvline(lam, color="grey", ls=":", lw=1)
ax.set_xlabel("lambda (log scale)")
ax.set_ylabel("weight")
ax.legend()
plt.show()
show("ML04_ridge_contours.png")

# %% [markdown]
# **What to notice.** (2, 1), (11/8, 7/8), (56/143, 43/143). Both stay positive and go to zero; w₂ keeps a larger share of its λ=0 value at λ=10 (43/143 of 1) than w₁ does (56/143 of 2).
#
# In the contour picture, each dotted circle passes through a marked solution. The grey SSE levels are reference levels; the contours through the solutions are not drawn. For λ>0 those omitted contours would be tangent to the circles. At λ=0 the SSE-zero set is the point (2,1).

# %% [markdown]
# ## Step 3: check the gradient, and the SUM versus MEAN convention
#
# The cell compares the gradient formula with central finite differences, then solves with λ_sum and with m·λ_mean.
#
# **Say it aloud:** "the gradient is minus two A transpose r plus two lambda D transpose D theta."
#
# **Predict first:** if a book uses λ_mean=1 and your code uses λ_sum, which λ_sum gives the book's answer for m=3?

# %%
A3 = np.column_stack([np.ones(3), X2])
D3 = np.hstack([np.zeros((2, 1)), np.eye(2)])
lam3 = 1.0                                                        # <- edit me


def J(th):
    rr = y2 - A3 @ th
    return rr @ rr + lam3 * (D3 @ th) @ (D3 @ th)


def grad(th):
    return -2 * A3.T @ (y2 - A3 @ th) + 2 * lam3 * D3.T @ D3 @ th


th0 = np.array([0.5, -1.0, 2.0])
fd = np.array([(J(th0 + 1e-6 * e) - J(th0 - 1e-6 * e)) / 2e-6 for e in np.eye(3)])
print("formula:", np.round(grad(th0), 6), " finite differences:", np.round(fd, 6))
lam_mean = 1.0                                                    # <- edit me
print("lambda_mean =", lam_mean, "as lambda_sum = m * lambda_mean:", np.round(ridge(X2, y2, 3 * lam_mean), 6))

# %% [markdown]
# **What to notice.** Both give (−9, −12, 2). λ_mean=1 matches λ_sum=3, giving weights (0.875, 0.625).

# %% [markdown]
# ## Step 4: weight decay in gradient descent on linear squared error lands on ridge
#
# For linear regression, the cell runs gradient descent on the MEAN squared-error data loss with a decoupled decay `w ← (1−ακ)w` on the feature weights, and compares the end point with ridge at λ_sum = mκ/2.
#
# **Say it aloud:** "plain gradient descent with decay adds an L2 penalty; for linear squared error, convergence gives ridge with lambda sum equal to m kappa over two."
#
# With a diagonal zero/one mask M, the update `θ−α[∇L(θ)+κMθ]` minimizes `L(θ)+(κ/2)θᵀMθ`. A general network loss need not have a unique ridge solution.
#
# **Predict first:** with κ=2/3 and m=3, which λ_sum? If you shrink after the data step instead, does the end point change?

# %%
kappa, alpha, steps = 2 / 3, 0.1, 2000                            # <- edit me
mask = np.array([0.0, 1.0, 1.0])
th_dec = np.zeros(3)
th_after = np.zeros(3)
for _ in range(steps):
    g = -2 * A3.T @ (y2 - A3 @ th_dec) / 3
    th_dec = th_dec * (1 - alpha * kappa * mask) - alpha * g
    g2 = -2 * A3.T @ (y2 - A3 @ th_after) / 3
    th_after = (1 - alpha * kappa * mask) * (th_after - alpha * g2)
print("decay, then data step:", np.round(th_dec, 6))
print("ridge, lambda_sum = 3 kappa / 2:", np.round(ridge(X2, y2, 3 * kappa / 2), 6))
print("data step, then decay:", np.round(th_after, 6))

# %% [markdown]
# **What to notice.** (2, 1.375, 0.875) twice; the other order stops at (2, 1.346642, 0.863884). Try `alpha = 0.01`: the gap between the two orders shrinks, because it comes from a term of size α²κ.

# %% [markdown]
# ## Step 5: uniqueness and conditioning on nearly collinear columns
#
# The cell builds two columns that differ by `eps`, prints the condition number of `XᵀX+λI` for several λ, and refits under many noise draws.
#
# **Say it aloud:** "kappa of X transpose X plus lambda I equals the largest eigenvalue plus lambda, over the smallest plus lambda."
#
# **Predict first:** with `eps = 0.01`, how large is κ at λ=0? What happens to the spread of w₁ at λ=1?

# %%
eps = 0.01                                                        # <- edit me (try 0.1, 0.001)
lam5 = 1.0                                                        # <- edit me
x1 = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
X5 = np.column_stack([x1, x1 + eps * np.array([1.0, -1.0, 0.0, -1.0, 1.0])])
G5 = X5.T @ X5
for lam in (0.0, 1e-4, 1e-2, 1.0, 10.0):
    print(f"lambda = {lam:g}: kappa = {np.linalg.cond(G5 + lam * np.eye(2)):.6g}")
rng = np.random.default_rng(0)
W0, W1 = [], []
for _ in range(2000):
    yy = x1 + X5[:, 1] + 0.5 * rng.standard_normal(5)
    yyc = yy - yy.mean()
    W0.append(np.linalg.solve(G5, X5.T @ yyc))
    W1.append(np.linalg.solve(G5 + lam5 * np.eye(2), X5.T @ yyc))
W0, W1 = np.array(W0), np.array(W1)
print(f"std of w1: lambda = 0 -> {W0[:, 0].std():.3f}; lambda = {lam5} -> {W1[:, 0].std():.3f}")
show("ML04_condition.png")

# %% [markdown]
# **What to notice.** This is the centered feature block. Its condition number is nonincreasing with λ (constant if its extreme eigenvalues are equal). The full matrix with its free intercept need not improve: `diag(3,2+λ)` has condition numbers 1.5, 1 and 4 at λ=0, 1 and 10. κ≈100,002 at λ=0, 21 at λ=1. The standard deviation of w₁ drops from 24.96 to 0.076. With `eps = 0.1` the columns are less alike, κ is about a hundred times smaller, and λ matters less.

# %% [markdown]
# ## Step 6: the augmented system, and the wrong control
#
# The cell stacks √λD under A and solves ordinary least squares, then does the same with √λI, which penalizes the intercept.
#
# **Say it aloud:** "the last augmented residual is minus b, and its square is the penalty."
#
# **Predict first:** what intercept does the wrong control give at λ=1?

# %%
lam6 = 1.0                                                        # <- edit me
t = np.array([-1.0, 0.0, 1.0])
y = np.array([1.0, 2.0, 2.0])
A6 = np.column_stack([np.ones(3), t])
good = np.linalg.lstsq(np.vstack([A6, [[0.0, np.sqrt(lam6)]]]), np.r_[y, 0.0], rcond=None)[0]
bad = np.linalg.lstsq(np.vstack([A6, np.sqrt(lam6) * np.eye(2)]), np.r_[y, 0.0, 0.0], rcond=None)[0]
print("zero first column:", np.round(good, 6), "  intercept penalized:", np.round(bad, 6))

# %% [markdown]
# **What to notice.** A solver’s numerical rank threshold is distinct from mathematical uniqueness. For `F=[−10¹⁶,0,10¹⁶]ᵀ` and λ=1 the exact normal diagonal is `(3,2·10³²+1)`, both positive, but `lstsq` reports numerical rank 1 at its default relative threshold. The lesson’s guarded solver rejects this scale disparity.
#
# (5/3, 1/3) against (5/4, 1/3). Only the intercept moves, because here the t column is orthogonal to the ones column.

# %% [markdown]
# ## Step 7: the hand rows at any λ, exactly
#
# The cell computes b, the residuals, SSE, penalty and objective in fractions.
#
# Define `S=Σt_i²=2` and `C=Σt_iy_i=1`. With centered t, a=ȳ; differentiating `Sb²−2Cb+λb²` gives `2(S+λ)b−2C=0`.
#
# **Say it aloud:** "b equals C over S plus lambda; the intercept stays y bar."
#
# **Predict first:** at λ=2, what is b? Is the penalty larger or smaller than at λ=1?

# %%
lam7 = Fr(2)                                                      # <- edit me
tf, yf = [Fr(-1), Fr(0), Fr(1)], [Fr(1), Fr(2), Fr(2)]
a7 = sum(yf) / 3
b7 = sum(p * q for p, q in zip(tf, yf)) / (sum(p * p for p in tf) + lam7)
res = [q - a7 - b7 * p for p, q in zip(tf, yf)]
sse = sum(v * v for v in res)
print("a =", a7, " b =", b7, " residuals", [str(v) for v in res], " SSE =", sse, " penalty =", lam7 * b7 ** 2,
      " J =", sse + lam7 * b7 ** 2)

# %% [markdown]
# **What to notice.** b=1/4, SSE 7/24, penalty 1/8 (larger than 1/9 at λ=1), J 5/12. Try λ=10: the penalty falls to 5/72.

# %% [markdown]
# ## Step 8: a change of units
#
# The cell rescales the feature by `s` and compares the slope in t units with and without the adjusted penalty λ_u = s²λ_t.
#
# **Say it aloud:** "lambda in u units equals s squared times lambda in t units."
#
# **Predict first:** with s=10 and the old λ=1 kept, how far is the t-slope from 1/3?

# %%
s = 10.0                                                          # <- edit me
b_t = ridge(t, y, 1.0)[1]
print("original slope:", round(b_t, 6))
print("u units, lambda_u = s^2:", round(s * ridge(s * t, y, s ** 2)[1], 6))
print("u units, old lambda = 1:", round(s * ridge(s * t, y, 1.0)[1], 6))

# %% [markdown]
# **What to notice.** With λ_u=s² the slope is 1/3 again; with the old λ it is 100/201≈0.497512, almost the unpenalized 1/2. In finer units, the same λ is a weaker price.
# This conversion preserves a coefficient L2 objective. It is not a conversion rule for AdamW's separate decay update.

# %% [markdown]
# ## Step 9: the quadratic and the constructed control rows
#
# The cell fits [t, t²] with ridge and evaluates the λ=0 line and quadratic at t=±2.
#
# **Say it aloud:** "zero training error does not force a small error elsewhere."
#
# **Predict first:** what does the λ=0 quadratic predict at t=2?

# %%
lam9 = 1.0                                                        # <- edit me
th_q = ridge(np.column_stack([t, t ** 2]), y, lam9)
print(f"lambda = {lam9}: a, b, c = {np.round(th_q, 6)}")
tq = np.array([-2.0, 2.0])
yq = np.array([2 / 3, 8 / 3])
quad0 = ridge(np.column_stack([t, t ** 2]), y, 0.0)
line0 = ridge(t, y, 0.0)
for name, th, cols in (("line", line0, tq[:, None]), ("quadratic", quad0, np.column_stack([tq, tq ** 2]))):
    pred = th[0] + cols @ th[1:]
    print(f"{name:9s} predicts {np.round(pred, 6)}; validation MSE {np.mean((yq - pred) ** 2):.6f}")
show("ML04_hand_quadratic.png")

# %% [markdown]
# **What to notice.** At λ=1: (1.8, 0.333333, −0.2), as in the lesson. The quadratic predicts −1 and 1 and has MSE 25/9≈2.777778; the line has MSE 0.

# %% [markdown]
# ## Step 10: choose λ on validation, then touch the test rows once (a plot you can change)
#
# The cell draws training, validation and test rows from a correlated linear law, standardizes with training statistics, fits a λ grid, selects on validation and reports test once.
#
# **Say it aloud:** "select on validation, freeze, report on test."
#
# **Predict first:** can more training rows force a universal direction for the selected SUM penalty?
#
# Cholesky gives `LLᵀ=C`. If a column r has covariance I, Lr has covariance `LILᵀ=C`. Row-oriented draws therefore use `R @ L.T`. For example, `L=[[1,0],[0.6,0.8]]` gives unit feature variances and covariance 0.6.
# Before that factorization, `np.arange(d)` lists indices 0 through 7. `np.subtract.outer` builds the 8×8 table whose (i,j) entry is i−j. Its top-left block is `[[0,−1,−2],[1,0,−1],[2,1,0]]`. Absolute values give index distances; raising 0.6 to those distances gives C. Diagonal entries are 1, adjacent entries 0.6 and entries two positions apart 0.36.

# %%
n_train, noise_sd, seed = 25, 2.0, 0                              # <- edit me
rng = np.random.default_rng(seed)
d = 8
w_true = np.array([3.0, -2.0, 1.5, 0.0, 0.0, 1.0, 0.0, -0.5])
L = np.linalg.cholesky(0.6 ** np.abs(np.subtract.outer(np.arange(d), np.arange(d))))


def draw(n):
    Xd = rng.standard_normal((n, d)) @ L.T
    return Xd, 1.0 + Xd @ w_true + noise_sd * rng.standard_normal(n)


Xtr, ytr = draw(n_train)
Xva, yva = draw(25)
Xte, yte = draw(1000)
mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0)
Ztr, Zva, Zte = (Xtr - mu) / sd, (Xva - mu) / sd, (Xte - mu) / sd
grid10 = np.logspace(-3, 3, 25)
thetas = [ridge(Ztr, ytr, l) for l in grid10]
val = [np.mean((yva - th[0] - Zva @ th[1:]) ** 2) for th in thetas]
k = int(np.argmin(val))
print(f"selected lambda = {grid10[k]:.4g}; test MSE once = {np.mean((yte - thetas[k][0] - Zte @ thetas[k][1:]) ** 2):.4f}")
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
axes[0].semilogx(grid10, np.array(thetas)[:, 1:])
axes[0].axvline(grid10[k], color="k", ls="--")
axes[0].set_xlabel("lambda")
axes[0].set_ylabel("weights")
axes[1].semilogx(grid10, val, "o-", label="validation MSE")
axes[1].semilogx(grid10, [np.mean((ytr - th[0] - Ztr @ th[1:]) ** 2) for th in thetas], "s--", label="training MSE")
axes[1].axvline(grid10[k], color="k", ls="--")
axes[1].set_xlabel("lambda")
axes[1].legend()
plt.show()
show("ML04_lambda_path.png")

# %% [markdown]
# **What to notice.** With the lesson's settings: λ≈5.623 and test MSE 6.3387 (the noise variance is 4). The lesson’s fine-grid picture has four crossing weights: w₂, w₄, w₅ and w₈; w₅ crosses twice. Change `n_train` and `seed` to inspect selection variability. There is no universal sample-size rule for the SUM penalty: in Step 13’s one-feature model λ*=σ²/β² stays fixed as S or m changes, while the shrinkage factor S/(S+λ) changes.

# %% [markdown]
# ## Step 11: capacity, the degree U-curve
#
# The cell fits polynomials of every degree to `n_points` noisy samples of sin(πt), many times, and prints mean training and held-out MSE.
#
# **Say it aloud:** "training error can only fall with degree; held-out error falls, then rises."
#
# **Predict first:** with noise 0.1 instead of 0.3, does the best degree move up or down?

# %%
sigma11, n_points, reps11 = 0.3, 12, 200                          # <- edit me
rng = np.random.default_rng(0)
tt = np.linspace(-1, 1, n_points)
tn = np.linspace(-1, 1, 401)
tr = np.zeros(n_points)
ho = np.zeros(n_points)
for _ in range(reps11):
    yy = np.sin(np.pi * tt) + sigma11 * rng.standard_normal(n_points)
    yn = np.sin(np.pi * tn) + sigma11 * rng.standard_normal(401)
    for deg in range(n_points):
        cf = np.linalg.lstsq(np.vander(tt, deg + 1, increasing=True), yy, rcond=None)[0]
        tr[deg] += np.mean((yy - np.vander(tt, deg + 1, increasing=True) @ cf) ** 2) / reps11
        ho[deg] += np.mean((yn - np.vander(tn, deg + 1, increasing=True) @ cf) ** 2) / reps11
for deg in range(n_points):
    print(f"degree {deg:>2}: train {tr[deg]:.4f}  held-out {ho[deg]:.4f}")
print("best held-out degree:", int(np.argmin(ho)))
show("ML04_capacity_u.png")

# %% [markdown]
# **What to notice.** Odd means `f(−t)=−f(t)`; even means `g(−t)=g(t)`. On the symmetric design, `g(t)f(t)+g(−t)f(−t)=0`, so the even quadratic feature adds no mean signal to this odd target; noise can still give it a nonzero fit. With the lesson's settings the best degree is 3 and degree 11 interpolates. With `sigma11 = 0.1` the best degree moves up to 5, because high-degree terms then cost less variance.

# %% [markdown]
# ## Step 12: bias and variance by refitting
#
# The cell refits ridge on many training sets with redrawn noise (fixed design t=[−1,0,1]) and compares bias², variance and their sum at t* with the formulas.
#
# **Say it aloud:** "the mean squared error of the fitted mean is bias squared plus variance."
#
# **Predict first:** at λ=4, is the total larger or smaller than at λ=1?

# %%
lam12, sigma12, beta12, t_star = 4.0, 1.0, 1.0, 1.0               # <- edit me
rng = np.random.default_rng(0)
Y = 5 / 3 + beta12 * t + sigma12 * rng.standard_normal((200_000, 3))
pred = Y.mean(axis=1) + Y @ t / (2 + lam12) * t_star
truth = 5 / 3 + beta12 * t_star
b2 = (pred.mean() - truth) ** 2
var = pred.var()
print(f"simulated: bias^2 {b2:.4f}, variance {var:.4f}, total {b2 + var:.4f}")
fb2 = (beta12 * lam12 * t_star / (2 + lam12)) ** 2
fv = sigma12 ** 2 / 3 + sigma12 ** 2 * 2 * t_star ** 2 / (2 + lam12) ** 2
print(f"formulas:  bias^2 {fb2:.4f}, variance {fv:.4f}, total {fb2 + fv:.4f}")
show("ML04_bias_variance.png")

# %% [markdown]
# **What to notice.** At λ=4 the total is 5/6≈0.8333 again, as at λ=0; λ=1 gives 2/3. Set `t_star = 0`: the total is 1/3 for every λ. For a noisy target `f*+ε*`, the error adds `σ²−2Cov(P,ε*)`. Independent mean-zero test noise suffices to add just σ²; zero covariance also suffices without independence.

# %% [markdown]
# ## Step 13: the investigation, best λ = σ²/β² for a nonzero slope and query
#
# The cell evaluates the exact error curve on a fine grid and finds its minimizer for the β and σ² you choose.
#
# **Say it aloud:** "for S positive and a nonzero slope and query, the best SUM penalty is sigma squared over beta squared."
#
# **Predict first:** with β=2 and σ²=1, where is the best λ?

# %%
beta13, sigma2_13 = 2.0, 1.0                                      # <- edit me
grid13 = np.logspace(-3, 3, 6001)
E = sigma2_13 / 3 + (beta13 ** 2 * grid13 ** 2 + sigma2_13 * 2) / (2 + grid13) ** 2
if beta13 != 0:
    print(f"grid minimizer {grid13[np.argmin(E)]:.4f}; analytic sigma^2 / beta^2 = {sigma2_13 / beta13 ** 2:.4f}")
elif sigma2_13 > 0:
    print("beta = 0: no finite minimizer; the infimum is approached as lambda -> infinity")
else:
    print("beta = sigma^2 = 0: every lambda ties")
show("ML04_investigation.png")

# %% [markdown]
# **What to notice.** λ*=0.25 for β=2, σ²=1; the finite grid approximates it. For S>0 and a nonzero query and slope, changing S or the query does not move λ*. At zero query every λ ties. At β=0 with positive noise and a nonzero query there is no finite minimizer; if β and the noise both vanish, every λ ties. With β=σ²=1, S=2 and S=4 both give λ_sum*=1, but slope multipliers 2/3 and 4/5.

# %% [markdown]
# ## Try it
#
# Five exercises. Each has a worked answer in the cell below it; try first.
#
# **Try it 1.** Compute the two-feature ridge weights at λ=2 by hand (answer: 16/15 and 11/15) and check.

# %%
print([sp.nsimplify(v) for v in (G + 2 * sp.eye(2)).solve(c)])

# %% [markdown]
# **Try it 2.** Convert λ_sum=6 with m=12 into λ_mean, and into the half-square coefficient of NN10 (`λ=2λ_sum/m`).

# %%
print("lambda_mean =", Fr(6, 12), "  half-square lambda =", Fr(2 * 6, 12))

# %% [markdown]
# **Try it 3.** Show that adding 100 to every target changes only the intercept of correct ridge, by exactly 100.

# %%
print(np.round(ridge(t, y + 100, 1.0) - ridge(t, y, 1.0), 10))

# %% [markdown]
# **Try it 4.** For the repeated column [t, t] at λ=1, predict each copy's weight (answer: 1/5), then check. Write b=2w: the penalty λ(w²+w²) becomes (λ/2)b², so `b=C/(S+λ/2)` with S=2 and C=1; each copy gets b/2.

# %%
print(np.round(ridge(np.column_stack([t, t]), y, 1.0), 6))

# %% [markdown]
# **Try it 5.** Find the λ that makes the centered feature contribution to effective degrees of freedom equal 1.5. The full predictor adds one unpenalized intercept degree of freedom. At λ=0 use the minimum-norm solution, summing only over positive singular values; null-space coefficients are zero. (Hint: `df(λ)=Σ s_j²/(s_j²+λ)` with s² ≈ 20.0002 and 0.0002.)
#
# Hold X and λ fixed. Effective degrees of freedom is `Σ_i ∂ŷ_i/∂y_i`, the sum of each fitted value's sensitivity to its own target. For `ŷ=H_total y`, each derivative is `(H_total)_ii`, so the sum is the trace (sum of diagonal entries). The centered feature matrix is `H=U diag(h_j)Uᵀ` with `h_j=s_j²/(s_j²+λ)`. Therefore `trace(H)=Σ_j h_j Σ_i U_ij²=Σ_j h_j`, because each U column has squared length 1. Centered features give `H ones=0`; the intercept adds `ones·onesᵀ/m`, whose trace is m·(1/m)=1. Thus total df is `1+df(λ)`. Selecting λ from the targets changes this fixed-λ rule.

# %%
s2 = np.linalg.svd(X5, compute_uv=False) ** 2
lo, hi = 1e-8, 1e3
for _ in range(200):
    mid = np.sqrt(lo * hi)
    if np.sum(s2 / (s2 + mid)) > 1.5:
        lo = mid
    else:
        hi = mid
print(f"lambda = {mid:.6g}, df = {np.sum(s2 / (s2 + mid)):.6f}")

# %% [markdown]
# **What to notice.** Try it 1: [16/15, 11/15]. Try it 2: 1/2 and 1. Try it 3: [100, 0]. Try it 4: (1.666667, 0.2, 0.2): on centered t the intercept stays 5/3 and each copy gets 1/5. Try it 5: λ is close to the small eigenvalue (about 0.0002), because df=1.5 needs the second direction half switched on, `s²/(s²+λ)=1/2`.
