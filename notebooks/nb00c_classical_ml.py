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
# # Notebook 0c: Classical machine learning, step by step
#
# Companion to [Classical machine learning: models, geometry, and honest experiments](../tutorial/00_classical_ml_foundations.md).
# The lesson's code lives in `code/ml/ml1.py`: a dictionary `EXAMPLES` (one small program per lesson item, the same text as the lesson's "In Python" blocks), `run_item(name)` (runs one and returns what it prints), and the from-scratch functions `qr_fit`, `ridge_fit`, `lasso_cd`, `logistic_loss_grad`, `kmeans_numpy` and `text_lab`. This notebook imports that file (nothing is copied), runs the lesson's items, and rebuilds each idea slowly with numbers you can change.
#
# **What you can tinker with**
# - the targets and the two prediction rules of the risk example (item 1)
# - the training values and the later query of the leakage example (item 2)
# - the three data points of the least-squares line: normal equations, QR, residuals (items 3 and 4, plotted)
# - the learning rate and step count of gradient descent on one weight (item 5, plotted)
# - the ridge penalty `alpha` and the lasso penalty (items 6 and 7, plotted)
# - the polynomial degree, noise and training-set size of a bias–variance experiment (item 8, plotted)
# - the two clouds of a logistic regression and its decision boundary (item 9, plotted)
# - the nearest-neighbour query and `k` (item 11), the Naive Bayes counts (item 12)
# - the labels of a decision stump (items 13 and 14)
# - the starting centres of k-means (item 21, plotted)
# - the number of folds and the penalty grid of a hand-written cross-validation (item 26)
# - labels and scores for precision, recall and ROC-AUC (item 27)
#
# Every value you can change is marked `# <- edit me`.
#
# **Not in this notebook.** `ml1.experiments()` writes figures and a JSON file into the repository, and `tabular_lab.py` is the lesson's full leaderboard run; both stay in the lesson. Nothing here writes to disk or uses the network.
#
# **Run time:** a few seconds on a laptop CPU.
#
# **How to use each step.** Each code cell is preceded by what it does, a **Say it aloud** line, and a **Predict first** prompt: write the prediction on paper before running. After the cell, **What to notice** says what the output means.

# %% [markdown]
# ## Step 0: import the lesson's code
#
# `ml1.EXAMPLES` maps an item name to the text of a small Python program. `ml1.run_item(name)` runs that text in a fresh namespace and returns what it printed. We wrap the two in `show_item(name)` so the program and its output appear together.
#
# **Say it aloud:** `ml1.run_item("risk")` is "run the lesson's item called risk and give me back its printed text".

# %%
import sys
sys.path.insert(0, "../code/ml")       # the lesson's script lives here
sys.path.insert(0, ".")

import time
from fractions import Fraction as F

import numpy as np
import matplotlib.pyplot as plt
import ml1
# %matplotlib inline

np.set_printoptions(precision=6, suppress=True)
t_start = time.perf_counter()


def show_item(name):
    print(f"--- lesson item '{name}': the program ---")
    print(ml1.EXAMPLES[name])
    print("--- what it prints ---")
    print(ml1.run_item(name))


print(len(ml1.EXAMPLES), "items:", ", ".join(ml1.EXAMPLES))

# %% [markdown]
# **What to notice.** One name per numbered item of the lesson. We will walk through the ones that carry the main ideas: fit, penalise, classify, split, cluster, and evaluate.

# %% [markdown]
# ## Step 1 (item 1): a prediction rule and its risk
#
# A **prediction rule** takes an input `x` and returns a guess for the target `y`. A **loss** scores one guess; here it is the **squared error** `(guess - y)**2`. The **risk** is the average loss. When we average over a finite list of examples we call it the **empirical risk**.
#
# The lesson's six examples have inputs `0, 0, 1, 1, 2, 2` and targets `0, 2, 1, 3, 2, 4`. We compare two rules: `g(x) = 1 + x`, and a constant rule that ignores `x`.
#
# **Say it aloud:** `np.mean((g - y)**2)` is "the mean of the squared differences between the guesses and the targets": the mean squared error.
#
# **Predict first:** which rule has the smaller average squared error, and what is the squared error of `1 + x` on each single example?

# %%
x = np.array([0., 0., 1., 1., 2., 2.])
y = np.array([0., 2., 1., 3., 2., 4.])    # <- edit me (six targets)
constant = 2.0                            # <- edit me (the constant rule's guess)

guess_line = 1 + x
guess_const = np.full_like(y, constant)
print("x                 :", x)
print("y                 :", y)
print("guess 1 + x       :", guess_line)
print("  error (guess-y) :", guess_line - y)
print("  squared error   :", (guess_line - y) ** 2, "-> mean", np.mean((guess_line - y) ** 2))
print(f"guess {constant}         :", guess_const)
print("  error (guess-y) :", guess_const - y)
print("  squared error   :", (guess_const - y) ** 2, "-> mean", np.mean((guess_const - y) ** 2))
print()
show_item("risk")

# %% [markdown]
# **What to notice.** The rule that uses `x` is wrong by the same amount on every example, in alternating directions: that leftover is the noise it cannot predict. The constant rule is exactly right on two examples and badly wrong on two others, and its average is larger. Risk is an average, so one number hides which examples went wrong; always look at the per-example row as well.

# %% [markdown]
# ## Step 2 (item 2): leakage, or who is allowed to fit the scaler
#
# **Standardising** a number means subtracting a mean and dividing by a standard deviation. The mean and standard deviation are *fitted* numbers. The rule of the lesson: they must be fitted on the **training** values only. If the later **query** (the value being evaluated) takes part in computing them, information has **leaked** from evaluation into fitting.
#
# **Say it aloud:** `(query - train.mean()) / train.std()` is "the query minus the training mean, divided by the training standard deviation".
#
# **Predict first:** if the query is pooled into the fitting, does its standardised value get bigger or smaller?

# %%
train = np.array([0., 2., 4.])            # <- edit me
query = 10.0                              # <- edit me

print(f"train-only fit: mean {train.mean()}, variance {train.var():.6f}, std {train.std():.6f}")
print(f"   query -> ({query} - {train.mean()}) / {train.std():.6f} = {(query - train.mean()) / train.std():.6f}")
pooled = np.append(train, query)
print(f"pooled fit    : mean {pooled.mean()}, variance {pooled.var():.6f}, std {pooled.std():.6f}")
print(f"   query -> ({query} - {pooled.mean()}) / {pooled.std():.6f} = {(query - pooled.mean()) / pooled.std():.6f}")
print()
show_item("splits")

# %% [markdown]
# **What to notice.** Pooling pulls the mean toward the query and inflates the spread, so the query looks far less unusual than it is. The rule changed because of the very observation being evaluated. Every later step that fits anything (a scaler, a penalty, a model) follows the same discipline: fit on training rows, apply to the others.

# %% [markdown]
# ## Step 3 (item 3): least squares by the normal equations
#
# We fit a straight line `prediction = a + b*x` to three points. Put a column of ones next to the column of `x` values to make the **design matrix** `X` (shape 3 by 2), and collect the two unknowns in `w = (a, b)`. Then `X @ w` is the vector of three predictions. **Least squares** picks the `w` with the smallest sum of squared residuals, where a **residual** is `y - prediction`. Setting the gradient to zero gives the **normal equations** `X.T @ X @ w = X.T @ y`: two equations, two unknowns.
#
# **Say it aloud:** `np.linalg.solve(X.T @ X, X.T @ y)` is "solve X-transpose-X times w equals X-transpose-y for w".
#
# **Predict first:** for `x = (0, 1, 2)` and `y = (1, 2, 2)`, is the fitted slope above or below one? Do the three residuals add up to zero?

# %%
xs = np.array([0., 1., 2.])               # <- edit me
ys = np.array([1., 2., 2.])               # <- edit me

X = np.column_stack([np.ones(len(xs)), xs])
print("X (ones, x), shape", X.shape); print(X)
XtX, Xty = X.T @ X, X.T @ ys
print("X.T @ X ="); print(XtX)
print("X.T @ y =", Xty)
print(f"equation 1: {XtX[0, 0]:g}*a + {XtX[0, 1]:g}*b = {Xty[0]:g}")
print(f"equation 2: {XtX[1, 0]:g}*a + {XtX[1, 1]:g}*b = {Xty[1]:g}")
w = np.linalg.solve(XtX, Xty)
pred = X @ w
res = ys - pred
print("solution w = (a, b) =", w)
print("predictions X @ w   =", pred)
print("residuals y - X @ w =", res, " sum =", round(float(res.sum()), 12))
print(f"SSE = sum of squared residuals = {np.sum(res ** 2):.6f}   MSE = SSE / {len(ys)} = {np.mean(res ** 2):.6f}")

grid = np.linspace(xs.min() - .5, xs.max() + .5, 50)
fig, ax = plt.subplots(figsize=(5, 3.2))
ax.plot(xs, ys, "o", label="data")
ax.plot(grid, w[0] + w[1] * grid, label=f"fit {w[0]:.3f} + {w[1]:.3f} x")
for xi, yi, pi in zip(xs, ys, pred):
    ax.plot([xi, xi], [yi, pi], "r--", lw=1)
ax.set_xlabel("x"); ax.set_ylabel("y"); ax.legend(fontsize=8); ax.grid(alpha=.3)
ax.set_title("red dashes are the residuals", fontsize=10)
plt.tight_layout(); plt.show()
print()
show_item("least_squares")

# %% [markdown]
# **What to notice.** The two printed equations are the ones the lesson solves by hand (subtract the first from the second to isolate `b`). The residuals sum to zero: that is the first normal equation, the one that belongs to the column of ones. SSE and MSE differ only by the division by the number of rows; say which one you mean.

# %% [markdown]
# ## Step 4 (item 4): the same fit by QR, and what "orthogonal residual" means
#
# The lesson computes the fit with a **QR factorisation** instead of forming `X.T @ X`: `X = Q @ R`, where the columns of `Q` are perpendicular unit vectors and `R` is upper triangular. Then `R @ w = Q.T @ y` is solved from the bottom row up. `ml1.qr_fit` does this and refuses a design whose columns are not independent.
#
# The geometric fact: at the solution the residual is **orthogonal** (at a right angle) to every column of `X`, which in numbers is `X.T @ residual = 0`.
#
# **Say it aloud:** `X.T @ (ys - X @ w)` is "each column of X dotted with the residual".
#
# **Predict first:** what happens if you give `qr_fit` a design with two identical columns?

# %%
Q, R = np.linalg.qr(X, mode="reduced")
print("Q ="); print(Q)
print("R ="); print(R)
print("Q.T @ Q (should be the identity) ="); print(Q.T @ Q)
w_qr = ml1.qr_fit(X, ys)
print("ml1.qr_fit        :", w_qr)
print("normal equations  :", w)
print("largest difference:", float(np.max(np.abs(w_qr - w))))
print("X.T @ residual    :", np.round(X.T @ (ys - X @ w_qr), 12))

twins = np.column_stack([np.ones(3), np.ones(3)])
try:
    ml1.qr_fit(twins, ys)
except ValueError as err:
    print("two identical columns ->", type(err).__name__, ":", err)
print()
show_item("projection_qr")

# %% [markdown]
# **What to notice.** Both routes give the same coefficients. The signs inside `Q` and `R` can differ from the lesson's hand choice (a library is free to flip a column of `Q` and the matching row of `R`); the product and the solution do not change. Two identical columns only pin down the *sum* of their coefficients, so there is no single answer and the function says so instead of returning one.

# %% [markdown]
# ## Step 5 (item 5): the same kind of fit by gradient descent
#
# Instead of solving equations, start from a guess and walk downhill. The lesson uses one weight and no intercept: inputs `x = (-1, 0, 1)`, targets `y = 2*x`, loss `J(w) = mean((x*w - y)**2) / 2`. The gradient is `mean(x * (x*w - y))`. One step is `w = w - eta * gradient`, where `eta` is the **learning rate**.
#
# **Say it aloud:** `w -= eta * np.mean(x * (x*w - y))` is "w becomes w minus eta times the mean of x times the error".
#
# **Predict first:** the best weight is 2. Starting at 0 with `eta = 1/2`, where is `w` after one step?

# %%
gx = [F(-1), F(0), F(1)]
gy = [2 * v for v in gx]
eta = F(1, 2)                             # <- edit me
n_steps = 3                               # <- edit me

w_t = F(0)
for t in range(1, n_steps + 1):
    errors = [xi * w_t - yi for xi, yi in zip(gx, gy)]
    grad = sum(xi * e for xi, e in zip(gx, errors)) / len(gx)
    new_w = w_t - eta * grad
    J = sum((xi * new_w - yi) ** 2 for xi, yi in zip(gx, gy)) / len(gx) / 2
    print(f"step {t}: errors {[str(e) for e in errors]}  gradient {grad}  "
          f"w: {w_t} -> {new_w} = {float(new_w):.6f}   J = {J} = {float(J):.6f}")
    w_t = new_w
print()
show_item("gradient_descent")

# %% [markdown]
# **What to notice.** Exact fractions show the pattern: every step closes the same fraction of the remaining gap to 2. The last line of the loop matches the lesson item's two decimals. Next, the same loop in floats for several learning rates.

# %% [markdown]
# **Say it aloud:** `1 - eta * np.mean(gxf ** 2)` is "one minus eta times the mean of x squared": the factor the gap to the best weight is multiplied by on every step.
#
# **Predict first:** which learning rates below make the loss grow instead of shrink?

# %%
gxf = np.array([-1., 0., 1.])
gyf = 2 * gxf
rates = [0.1, 0.5, 1.5, 2.9, 3.1]         # <- edit me
steps = 15                                # <- edit me

curv = np.mean(gxf ** 2)
print(f"mean of x squared = {curv:.6f}; the gap shrinks when |1 - eta * {curv:.4f}| < 1, that is eta < {2 / curv:.4f}")
fig, ax = plt.subplots(figsize=(6, 3.4))
for eta_f in rates:
    wf, hist = 0.0, []
    for _ in range(steps):
        hist.append(np.mean((gxf * wf - gyf) ** 2) / 2)
        wf -= eta_f * np.mean(gxf * (gxf * wf - gyf))
    print(f"eta = {eta_f:<4}: factor {1 - eta_f * curv:+.4f}   w after {steps} steps = {wf:.6g}   loss = {np.mean((gxf * wf - gyf) ** 2) / 2:.3g}")
    ax.semilogy(hist, "o-", ms=3, label=f"eta={eta_f}")
ax.set_xlabel("step"); ax.set_ylabel("loss J (log scale)"); ax.legend(fontsize=8); ax.grid(alpha=.3)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The printed factor tells the whole story. Between 0 and 1 the weight creeps toward 2 from one side. A negative factor means the weight jumps past 2 on every step (it alternates sides) but still closes in while the factor's size is below one. Past the printed threshold the size is above one and every step lands further away. The threshold depends on the data (the mean of `x` squared), not only on the loss formula.

# %% [markdown]
# ## Step 6 (item 6): ridge regression, a penalty on the slope
#
# **Ridge regression** adds a penalty to the sum of squared residuals: `SSE + alpha * b**2`. A large slope now costs something, so the fit gives up a little accuracy on the training points for a smaller slope. The intercept is not penalised. `ml1.ridge_fit(X, y, alpha)` solves it (through QR, on a stacked matrix).
#
# The lesson centres the inputs to `t = (-1, 0, 1)` and keeps `y = (1, 2, 2)`. Its hand calculation is `(sum of t squared + alpha) * b = sum of t*y`.
#
# **Say it aloud:** `alpha * b**2` is "alpha times the slope squared": the price of a large slope.
#
# **Predict first:** as `alpha` grows, what happens to the slope, to the intercept, and to the SSE?

# %%
t_in = np.array([-1., 0., 1.])
Xc = np.column_stack([np.ones(3), t_in])
yc = np.array([1., 2., 2.])
alphas = [0.0, 0.5, 1.0, 4.0, 20.0]       # <- edit me

print(f"sum t^2 = {np.sum(t_in ** 2):g},  sum t*y = {np.sum(t_in * yc):g},  mean of y = {yc.mean():.6f}")
slopes = []
for alpha in alphas:
    wr = ml1.ridge_fit(Xc, yc, alpha)
    by_hand = np.sum(t_in * yc) / (np.sum(t_in ** 2) + alpha)
    sse = np.sum((yc - Xc @ wr) ** 2)
    slopes.append(wr[1])
    print(f"alpha = {alpha:<5}: intercept {wr[0]:.6f}  slope {wr[1]:.6f} (by hand {by_hand:.6f})  "
          f"SSE {sse:.6f}  penalty {alpha * wr[1] ** 2:.6f}  total {sse + alpha * wr[1] ** 2:.6f}")

fig, ax = plt.subplots(figsize=(5, 3.2))
ax.plot(t_in, yc, "ko", label="data")
tt = np.linspace(-1.3, 1.3, 20)
for alpha in alphas:
    wr = ml1.ridge_fit(Xc, yc, alpha)
    ax.plot(tt, wr[0] + wr[1] * tt, label=f"alpha={alpha}")
ax.set_xlabel("t (centred x)"); ax.set_ylabel("y"); ax.legend(fontsize=7); ax.grid(alpha=.3)
plt.tight_layout(); plt.show()
print()
show_item("ridge")

# %% [markdown]
# **What to notice.** The intercept stays at the mean of `y` for every `alpha` (centred inputs, unpenalised intercept). The slope shrinks toward zero but never reaches it. The SSE rises as the slope shrinks: ridge deliberately fits the training points worse. The row with `alpha = 1` is the lesson's worked example. In the picture the lines pivot about the centre and flatten.

# %% [markdown]
# ## Step 7 (item 7): lasso and exact zeros
#
# The **lasso** penalises the *absolute value* of each coefficient instead of its square. Its one-coordinate solution is **soft-thresholding**: move the unpenalised value `z` toward zero by `alpha`, and if that would cross zero, stop at zero: `sign(z) * max(|z| - alpha, 0)`.
#
# **Say it aloud:** `np.sign(z) * np.maximum(np.abs(z) - alpha, 0)` is "keep the sign of z, shrink its size by alpha, and never go below zero".
#
# **Predict first:** with `z = (3, -0.4, 0)` and `alpha = 1`, which coordinates become exactly zero?

# %%
z = np.array([3., -.4, 0.])               # <- edit me
alpha = 1.0                               # <- edit me

soft = np.sign(z) * np.maximum(np.abs(z) - alpha, 0.)
print("z                :", z)
print("|z| - alpha      :", np.abs(z) - alpha)
print("clipped at zero  :", np.maximum(np.abs(z) - alpha, 0.))
print("soft-thresholded :", soft)
print("ridge-style z / (1 + alpha), for contrast:", z / (1 + alpha))
print(f"objective 0.5*sum((w - z)^2) + alpha*sum|w| = {.5 * np.sum((soft - z) ** 2):.4f} + {alpha * np.abs(soft).sum():.4f} "
      f"= {.5 * np.sum((soft - z) ** 2) + alpha * np.abs(soft).sum():.4f}")
print()
show_item("lasso")

# %% [markdown]
# **What to notice.** A coordinate whose size is at most `alpha` is set to exactly zero; the ridge-style shrink in the contrast row only makes it smaller. (NumPy prints a "negative zero" for the middle coordinate because the sign of a negative number times zero keeps the minus sign; it is still zero.) Exact zeros are why the lasso is used to *select* features.
#
# Now the full algorithm on data with several features. `ml1.lasso_cd` runs **coordinate descent**: it soft-thresholds one coefficient at a time, holding the others fixed, and repeats.
#
# **Say it aloud:** `ml1.lasso_cd(Xl, yl, alpha=a)` is "fit the lasso with penalty a by coordinate descent".
#
# **Predict first:** the data are made with true coefficients `(3, -2, 0, 0, 0.5)`. As the penalty grows, which coefficient reaches zero first among the three nonzero ones?

# %%
rng = np.random.default_rng(0)            # <- edit me (seed)
true_w = np.array([3., -2., 0., 0., .5])  # <- edit me
Xl = rng.normal(size=(100, 5))
Xl -= Xl.mean(axis=0)                     # lasso_cd expects centred columns and no intercept
yl = Xl @ true_w + rng.normal(scale=.5, size=100)
yl -= yl.mean()
lasso_alphas = [0.0, 0.1, 0.5, 1.0, 2.5, 4.0]   # <- edit me

path = []
for a in lasso_alphas:
    wl = ml1.lasso_cd(Xl, yl, alpha=a)
    path.append(wl)
    print(f"alpha = {a:<4}: w = {np.round(wl, 4)}   exact zeros: {int(np.sum(wl == 0))}")
path = np.array(path)
fig, ax = plt.subplots(figsize=(5.5, 3.2))
for j in range(path.shape[1]):
    ax.plot(lasso_alphas, path[:, j], "o-", ms=3, label=f"w[{j}] (true {true_w[j]:g})")
ax.axhline(0, color="gray", lw=1); ax.set_xlabel("alpha"); ax.set_ylabel("coefficient"); ax.legend(fontsize=7)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** With no penalty all five coefficients are nonzero, including the two whose true value is zero (the fit chases noise). A small penalty removes those two first, then the smallest true coefficient, and each surviving coefficient is pulled toward zero by roughly the size of the penalty. A penalty that is large enough removes everything. The count of exact zeros is printed, so you can check each claim against the rows.

# %% [markdown]
# ## Step 8 (item 8): bias and variance, shown by polynomial degree
#
# Imagine training the same kind of model on many different training sets drawn the same way. At one input, the fits give different predictions. Two things can be wrong:
# - **bias**: the *average* prediction over training sets is off the truth (the model family cannot bend enough);
# - **variance**: the predictions *scatter* from one training set to the next (the model chases the noise of whichever set it saw).
#
# Expected squared test error = bias squared + variance + noise variance. First the lesson's two-fit arithmetic, then a real experiment.
#
# **Say it aloud:** `(fits.mean() - truth)**2` is "the average fit minus the truth, squared": the squared bias. `np.mean((fits - fits.mean())**2)` is "the average squared distance of the fits from their own mean": the variance.
#
# **Predict first:** two fits predict 1 and 3; the truth is 3; noise variance is 1. What are the three terms?

# %%
fits = np.array([1., 3.])                 # <- edit me (predictions of the different fits at one input)
truth, noise_var = 3.0, 1.0               # <- edit me

bias2 = (fits.mean() - truth) ** 2
variance = np.mean((fits - fits.mean()) ** 2)
print(f"mean fit {fits.mean()}  ->  bias^2 = ({fits.mean()} - {truth})^2 = {bias2}")
print(f"variance of the fits = {variance}")
print(f"expected squared test error = {bias2} + {variance} + {noise_var} = {bias2 + variance + noise_var}")
print()
show_item("bias_variance")

# %% [markdown]
# **What to notice.** The variance here is about the spread *between fits*, not about the noise in a fresh target; the noise is the third, separate term.
#
# Now the experiment. The truth is a sine curve. Each training set has the same inputs and fresh noise. We fit a polynomial of each degree with `ml1.qr_fit` (the design matrix has columns `1, x, x**2, ...`), repeat for many training sets, and measure bias squared and variance averaged over a grid of test inputs.
#
# **Say it aloud:** `np.vander(x, d + 1, increasing=True)` is "the matrix whose columns are x to the powers zero up to d".
#
# **Predict first:** which degree has the largest bias? Which has the largest variance?

# %%
degrees = [1, 3, 9]                       # <- edit me
n_train = 20                              # <- edit me
noise_sd = 0.3                            # <- edit me
n_sets = 200                              # <- edit me (number of training sets)


def f_true(v):
    return np.sin(2 * np.pi * v)


rng = np.random.default_rng(1)
x_tr = np.linspace(0, 1, n_train)
x_te = np.linspace(0.05, 0.95, 50)
fig, ax = plt.subplots(1, len(degrees), figsize=(4 * len(degrees), 3.2), sharey=True)
print(f"{n_sets} training sets of {n_train} points, noise variance {noise_sd ** 2:.4f}")
bv_rows = []
for i, d in enumerate(degrees):
    preds = np.empty((n_sets, len(x_te)))
    for s in range(n_sets):
        y_tr = f_true(x_tr) + rng.normal(scale=noise_sd, size=n_train)
        coef = ml1.qr_fit(np.vander(x_tr, d + 1, increasing=True), y_tr)
        preds[s] = np.vander(x_te, d + 1, increasing=True) @ coef
        if s < 15:
            ax[i].plot(x_te, preds[s], color="C0", lw=.6, alpha=.5)
    b2 = np.mean((preds.mean(axis=0) - f_true(x_te)) ** 2)
    var = np.mean(preds.var(axis=0))
    bv_rows.append((d, b2, var))
    print(f"degree {d}: bias^2 = {b2:.5f}   variance = {var:.5f}   bias^2 + variance + noise = {b2 + var + noise_sd ** 2:.5f}")
    ax[i].plot(x_te, f_true(x_te), "k", lw=2, label="truth")
    ax[i].plot(x_te, preds.mean(axis=0), "r--", lw=1.5, label="average fit")
    ax[i].set_title(f"degree {d}: 15 of the fits", fontsize=10); ax[i].set_ylim(-2, 2); ax[i].legend(fontsize=7)
plt.tight_layout(); plt.show()
print("largest bias^2  : degree", max(bv_rows, key=lambda r: r[1])[0])
print("largest variance: degree", max(bv_rows, key=lambda r: r[2])[0])
print("smallest total  : degree", min(bv_rows, key=lambda r: r[1] + r[2])[0])

# %% [markdown]
# **What to notice.** In the left panel every fit is nearly the same straight line, and the red average is far from the black truth: high bias, low variance. In the right panel the average sits on the truth, but the individual fits wiggle apart: low bias, higher variance. The total is smallest in between. The last three printed lines name the degrees, so the claim is checked by the cell and will still be right after you edit the settings. Lower `n_train` or raise `noise_sd` and the high-degree variance grows.

# %% [markdown]
# ## Step 9 (item 9): logistic regression, the loss, its gradient and the decision boundary
#
# For a yes/no target (`y` is 0 or 1) the model computes a **logit** `z = X @ w` (any real number) and turns it into a probability with the **sigmoid** `p = 1 / (1 + exp(-z))`. The loss is the average **negative log-likelihood** `mean(log(1 + exp(z)) - y*z)`. Its gradient is `X.T @ (p - y) / n`: each row's input times its probability error, averaged. `ml1.logistic_loss_grad(X, y, w)` returns both.
#
# **Say it aloud:** `X.T @ (p - y) / len(y)` is "X-transpose times the probability errors, divided by the number of rows".
#
# **Predict first:** at `w = (0, 0)` every logit is zero. What probability does that give, and what is the loss per example?

# %%
Xg = np.array([[1., 0.], [1., 2.]])       # rows are (1, x): a ones column, then the feature
yg = np.array([0., 1.])                   # <- edit me
w0 = np.zeros(2)                          # <- edit me

zg = Xg @ w0
pg = 1 / (1 + np.exp(-zg))
print("logits z         :", zg)
print("probabilities p  :", pg)
print("per-example loss :", np.logaddexp(0, zg) - yg * zg, f"  (log 2 = {np.log(2):.6f})")
print("errors p - y     :", pg - yg)
print("X.T @ (p - y)    :", Xg.T @ (pg - yg), " divided by", len(yg), "->", Xg.T @ (pg - yg) / len(yg))
loss0, grad0 = ml1.logistic_loss_grad(Xg, yg, w0)
print(f"ml1.logistic_loss_grad: loss {loss0:.6f}, gradient {grad0}")

h = 1e-6
numeric = np.array([(ml1.logistic_loss_grad(Xg, yg, w0 + h * e)[0] - ml1.logistic_loss_grad(Xg, yg, w0 - h * e)[0]) / (2 * h)
                    for e in np.eye(2)])
print("finite-difference gradient:", numeric, " largest gap:", f"{np.max(np.abs(numeric - grad0)):.1e}")
print()
show_item("logistic")

# %% [markdown]
# **What to notice.** Zero weights mean "no idea": every probability is one half and every example costs `log 2`. The gradient's first entry (the intercept) is zero because the two errors cancel; the second is negative, so stepping against it *raises* the weight on the feature, which is the right direction since the larger feature value has label 1. The finite-difference check (nudge one weight up and down, see how the loss moves) agrees with the formula.
#
# Next we train on two clouds of points in the plane by repeating "step against the gradient", and draw the **decision boundary**: the set of points where the logit is zero, that is where the predicted probability is exactly one half. With two features it is the straight line `w[0] + w[1]*x1 + w[2]*x2 = 0`.
#
# **Say it aloud:** `wl -= lr * grad` is "the weights become the weights minus the learning rate times the gradient".
#
# **Predict first:** the class-0 cloud is centred at `(-1, -1)` and the class-1 cloud at `(1, 1)`. Roughly which way does the boundary line run?

# %%
rng = np.random.default_rng(2)            # <- edit me (seed)
centre0, centre1 = (-1., -1.), (1., 1.)   # <- edit me
spread = 1.0                              # <- edit me (larger = more overlap)
lr, n_iter = 0.5, 300                     # <- edit me

P0 = rng.normal(loc=centre0, scale=spread, size=(40, 2))
P1 = rng.normal(loc=centre1, scale=spread, size=(40, 2))
Xb = np.column_stack([np.ones(80), np.vstack([P0, P1])])
yb = np.r_[np.zeros(40), np.ones(40)]

wl = np.zeros(3)
for it in range(n_iter + 1):
    loss, grad = ml1.logistic_loss_grad(Xb, yb, wl)
    if it in (0, 1, 10, 100, n_iter):
        acc = np.mean((Xb @ wl > 0) == (yb == 1))
        print(f"iteration {it:>3}: loss {loss:.4f}   w = {np.round(wl, 3)}   training accuracy {acc:.3f}")
    if it < n_iter:
        wl -= lr * grad

fig, ax = plt.subplots(figsize=(4.6, 4))
ax.plot(P0[:, 0], P0[:, 1], "o", ms=4, label="class 0")
ax.plot(P1[:, 0], P1[:, 1], "s", ms=4, label="class 1")
x1 = np.linspace(-3.5, 3.5, 10)
ax.plot(x1, -(wl[0] + wl[1] * x1) / wl[2], "k", label="p = 0.5")
for level, style in [(np.log(9), ":"), (-np.log(9), ":")]:
    ax.plot(x1, (level - wl[0] - wl[1] * x1) / wl[2], "k" + style, lw=1)
ax.set_xlim(-3.5, 3.5); ax.set_ylim(-3.5, 3.5); ax.set_xlabel("x1"); ax.set_ylabel("x2"); ax.legend(fontsize=8)
ax.set_title("dotted lines: p = 0.1 and p = 0.9", fontsize=10)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The first row is the "no idea" loss again. The loss falls quickly, then slowly. Compare the loss column with the accuracy column: they are different measurements and need not move together. The loss rewards confident correct probabilities, so it can keep falling while the count of points on the right side of the line stays level or even drops by a point or two. The boundary runs across the line that joins the two centres. The dotted lines are parallel to it: probability changes only as you move *across* the boundary, never along it. Raise `spread`: the clouds overlap, accuracy falls, and the dotted lines move apart because the model becomes less sure.

# %% [markdown]
# ## Step 10 (item 11): nearest neighbours
#
# **k-nearest neighbours** stores the training examples and fits nothing. To predict at a query it finds the `k` training inputs closest to the query and averages their targets.
#
# **Say it aloud:** `np.argsort(np.abs(Xn - q))[:k]` is "sort the training points by distance from the query and keep the positions of the first k".
#
# **Predict first:** training inputs `(0, 2, 5)` with targets `(0, 2, 10)`; query `1.5`; `k = 2`. Which two are the neighbours, and what is the prediction?

# %%
Xn = np.array([0., 2., 5.])               # <- edit me
yn = np.array([0., 2., 10.])              # <- edit me
q, k = 1.5, 2                             # <- edit me

dist = np.abs(Xn - q)
order = np.argsort(dist)
print("distances to the query:", dist)
print("positions sorted by distance:", order, "-> the", k, "nearest are", order[:k])
print("their targets:", yn[order[:k]], "-> prediction", yn[order[:k]].mean())
for dim in (2, 20):
    print(f"side of a cube holding one tenth of a unit cube's volume in dimension {dim}: {0.1 ** (1 / dim):.6f}")
print()
show_item("knn")

# %% [markdown]
# **What to notice.** The prediction is an average of stored targets, nothing more. The last two lines are the **curse of dimensionality** in one number: to capture a tenth of the volume in many dimensions, a "local" box has to span most of each coordinate's range, so "near" stops meaning near. The lesson measures the consequence for accuracy in its experiment section.

# %% [markdown]
# ## Step 11 (item 12): Naive Bayes on word counts
#
# Each class has a word distribution estimated from counts, with **add-one smoothing** (add one to every count so no word has probability zero). A document's score for a class is `log(prior) + sum over words of count * log(word probability)`. Subtract the largest score, exponentiate and normalise to get the **posterior** probabilities.
#
# **Say it aloud:** `(counts + 1) / (counts.sum(axis=1, keepdims=True) + V)` is "each count plus one, divided by the class's total count plus the vocabulary size".
#
# **Predict first:** class 0 saw word counts `(3, 1)`, class 1 saw `(1, 3)`. A document has counts `(2, 1)`. Which class wins, and by how much?

# %%
counts = np.array([[3., 1.], [1., 3.]])   # <- edit me (rows: classes; columns: words)
doc = np.array([2., 1.])                  # <- edit me (the document's word counts)

V = counts.shape[1]
theta = (counts + 1) / (counts.sum(axis=1, keepdims=True) + V)
print("smoothed word probabilities per class:"); print(theta)
scores = np.log(.5) + np.log(theta) @ doc
print("log scores:", scores)
post = np.exp(scores - scores.max()); post /= post.sum()
print("posterior :", post)
print()
show_item("naive_bayes")
print()
lab = ml1.text_lab()
print("ml1.text_lab() vocabulary:", lab["vocabulary"])
for query_text, p1 in zip(lab["queries"], lab["probability_class1"]):
    print(f"  P(class 1 | '{query_text}') = {p1:.6f}")
print(f"  largest difference from scikit-learn's MultinomialNB: {lab['max_difference_sklearn']:.2e}")

# %% [markdown]
# **What to notice.** The document has more of the word class 0 prefers, so class 0 wins, but not overwhelmingly: three words are little evidence. In the text lab the query `unknown` contains no word of the vocabulary, so the evidence term is empty and the answer falls back to the prior. The hand-written arithmetic and scikit-learn agree to rounding error.

# %% [markdown]
# ## Step 12 (items 13 and 14): impurity, and a decision stump by hand
#
# A tree node holds a group of labelled examples. Its **Gini impurity** is `1 - sum of squared class proportions`: zero when the node is pure (one class), largest when the classes are evenly mixed. A **decision stump** is a tree with one question, "is x below a threshold?". To choose the threshold we try the midpoint between each pair of neighbouring inputs, split the examples into left and right, and compute the **weighted** impurity of the two children. The best threshold gives the largest reduction.
#
# **Say it aloud:** `1 - np.sum(p * p)` is "one minus the sum of the squared proportions".
#
# **Predict first:** inputs `0, 1, 2, 3` with labels `0, 0, 1, 1`. Which threshold is best, and what impurity do its children have?

# %%
xt = np.array([0., 1., 2., 3.])           # <- edit me
yt = np.array([0, 0, 1, 1])               # <- edit me (labels 0 or 1)


def gini(labels):
    if len(labels) == 0:
        return 0.0
    p = np.bincount(labels, minlength=2) / len(labels)
    return 1 - np.sum(p * p)


parent = gini(yt)
print(f"parent node: labels {yt}, Gini {parent:.4f}")
best = None
for thr in (xt[:-1] + xt[1:]) / 2:
    left, right = yt[xt <= thr], yt[xt > thr]
    weighted = (len(left) * gini(left) + len(right) * gini(right)) / len(yt)
    print(f"threshold {thr}: left {left} Gini {gini(left):.4f} | right {right} Gini {gini(right):.4f} "
          f"| weighted {weighted:.4f} | reduction {parent - weighted:.4f}")
    if best is None or parent - weighted > best[1]:
        best = (thr, parent - weighted)
print(f"best threshold {best[0]} with reduction {best[1]:.4f}")
print()
show_item("impurity")
print()
show_item("trees")

# %% [markdown]
# **What to notice.** The middle threshold makes both children pure, so the whole parent impurity is removed. The other thresholds leave one mixed child. scikit-learn's depth-one tree (the `trees` item) picks the same threshold and reports one question and two leaves. Flip one label and rerun: no threshold is perfect any more, and the stump settles for the best weighted impurity.

# %% [markdown]
# ## Step 13 (item 21): k-means, one step at a time
#
# **k-means** groups unlabelled points around `k` centres by repeating two moves:
# 1. **assign** each point to its nearest centre;
# 2. **update** each centre to the mean of the points assigned to it.
#
# The quantity it lowers is the **SSE**: the sum of squared distances from each point to its centre.
#
# **Say it aloud:** `np.argmin((pts[:, None] - centres)**2, axis=1)` is "for each point, the position of the centre with the smallest squared distance".
#
# **Predict first:** points `0, 2, 8, 10`, starting centres `0` and `8`. Where do the centres move, and what is the SSE before and after?

# %%
pts = np.array([0., 2., 8., 10.])         # <- edit me
centres = np.array([0., 8.])              # <- edit me (starting centres)

for step in range(1, 4):
    sq = (pts[:, None] - centres) ** 2
    labels = np.argmin(sq, axis=1)
    sse_before = np.sum((pts - centres[labels]) ** 2)
    new_centres = np.array([pts[labels == j].mean() if np.any(labels == j) else centres[j] for j in range(len(centres))])
    sse_after = np.sum((pts - new_centres[labels]) ** 2)
    print(f"step {step}: squared distances\n{sq}")
    print(f"   assign -> {labels}   SSE with old centres {sse_before}")
    print(f"   update -> centres {new_centres}   SSE with new centres {sse_after}")
    if np.allclose(new_centres, centres):
        print("   centres did not move: converged")
        break
    centres = new_centres
print()
show_item("kmeans")

# %% [markdown]
# **What to notice.** Each row of the squared-distance table belongs to one point, each column to one centre; the assignment is the column of the smaller entry. The update lowers the SSE, and on the next pass nothing changes, so the algorithm stops. Neither move can raise the SSE, which is why k-means always settles, though not always in the best place, as the next cell shows.
#
# `ml1.kmeans_numpy(X, centers)` runs the same loop on points in the plane and returns the final centres, the labels and the SSE measured at each pass. We run it from two different starts.
#
# **Say it aloud:** `ml1.kmeans_numpy(B, start)` is "run k-means on the points B from these starting centres".
#
# **Predict first:** three blobs, three centres. If two of the starting centres sit inside the same blob, will k-means still find the three blobs?

# %%
rng = np.random.default_rng(3)            # <- edit me (seed)
blob_centres = np.array([[0., 0.], [5., 0.], [2.5, 4.]])   # <- edit me
B = np.vstack([rng.normal(loc=c, scale=.6, size=(30, 2)) for c in blob_centres])
starts = {
    "one start per blob": np.array([[0., 1.], [4., 1.], [2., 3.]]),            # <- edit me
    "two starts in one blob": np.array([[-.3, 0.], [.3, 0.], [3.5, 2.]]),      # <- edit me
}

fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
for i, (name, start) in enumerate(starts.items()):
    final, lab_k, history = ml1.kmeans_numpy(B, start)
    print(f"{name}: {len(history)} passes, SSE per pass {np.round(history, 2)}")
    print(f"   never increases? {bool(np.all(np.diff(history) <= 1e-9))}   final SSE {history[-1]:.2f}")
    ax[i].scatter(B[:, 0], B[:, 1], c=lab_k, s=12, cmap="viridis")
    ax[i].plot(start[:, 0], start[:, 1], "rx", ms=9, label="start")
    ax[i].plot(final[:, 0], final[:, 1], "k*", ms=13, label="final")
    ax[i].set_title(f"{name}: final SSE {history[-1]:.1f}", fontsize=10); ax[i].legend(fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** Compare the two final SSE values and the two pictures. The SSE never rises within a run, but the two runs can stop at different answers: k-means finds a *local* optimum that depends on where it started. When the final SSEs differ, the larger one is a worse grouping (look for a blob split in two, or two blobs sharing one centre). That is the reason for the lesson's k-means++ seeding and for running several starts and keeping the lowest SSE.

# %% [markdown]
# ## Step 14 (item 26): k-fold cross-validation by hand, and the one-standard-error rule
#
# To choose a setting such as ridge's `alpha` without touching the test set, **k-fold cross-validation** cuts the development rows into `k` parts called **folds**. Each fold takes one turn as the **validation** fold: fit on the other `k - 1` folds, measure the loss on the held-out one. Every candidate gets `k` losses; we compare their means.
#
# Two details from the lesson are built into the loop:
# - the scaler (mean and standard deviation of each feature) is fitted on the **training folds only** (Step 2's rule);
# - the **standard error** of a candidate's mean is `std(losses, ddof=1) / sqrt(k)`. The **one-standard-error rule** treats every candidate whose mean is within one standard error of the best mean as eligible, and among those prefers the simplest (here: the largest penalty).
#
# **Say it aloud:** `losses.std(axis=1, ddof=1) / np.sqrt(k)` is "the sample standard deviation of each candidate's fold losses, divided by the square root of the number of folds".
#
# **Predict first:** will the candidate with the lowest mean loss always be the one the one-standard-error rule picks?

# %%
k_folds = 5                               # <- edit me
cv_alphas = [0.0, 1.0, 10.0, 30.0, 100.0, 1000.0]   # <- edit me (ridge penalties, increasing)
rng = np.random.default_rng(4)            # <- edit me (seed)

n_rows, n_feat = 40, 12
Xd = rng.normal(size=(n_rows, n_feat)) * rng.uniform(.5, 5, size=n_feat)   # features on different scales
w_gen = np.r_[2., -1.5, 1., np.zeros(n_feat - 3)]
yd = (Xd / Xd.std(axis=0)) @ w_gen + rng.normal(scale=2.0, size=n_rows)

perm = rng.permutation(n_rows)
folds = np.array_split(perm, k_folds)
print("rows in each fold:", [len(f) for f in folds])
print("fold 0 holds rows:", np.sort(folds[0]))

cv_losses = np.empty((len(cv_alphas), k_folds))
for j, val_idx in enumerate(folds):
    train_idx = np.concatenate([f for m, f in enumerate(folds) if m != j])
    mu, sd = Xd[train_idx].mean(axis=0), Xd[train_idx].std(axis=0)        # fitted on training folds only
    A_tr = np.column_stack([np.ones(len(train_idx)), (Xd[train_idx] - mu) / sd])
    A_va = np.column_stack([np.ones(len(val_idx)), (Xd[val_idx] - mu) / sd])
    for i, a in enumerate(cv_alphas):
        w_cv = ml1.ridge_fit(A_tr, yd[train_idx], a)
        cv_losses[i, j] = np.mean((yd[val_idx] - A_va @ w_cv) ** 2)

means = cv_losses.mean(axis=1)
ses = cv_losses.std(axis=1, ddof=1) / np.sqrt(k_folds)
best_i = int(means.argmin())
threshold = means[best_i] + ses[best_i]
eligible = means <= threshold
for i, a in enumerate(cv_alphas):
    print(f"alpha = {a:<7}: fold losses {np.round(cv_losses[i], 2)}  mean {means[i]:.3f}  SE {ses[i]:.3f}  eligible {bool(eligible[i])}")
print(f"lowest mean: alpha = {cv_alphas[best_i]}; threshold = {means[best_i]:.3f} + {ses[best_i]:.3f} = {threshold:.3f}")
one_se_i = max(i for i in range(len(cv_alphas)) if eligible[i])
print(f"one-standard-error choice (largest eligible penalty): alpha = {cv_alphas[one_se_i]}")
print()
show_item("cv")

# %% [markdown]
# **What to notice.** Read one row across: the fold losses differ a great deal from fold to fold, often by more than the means differ between candidates. That spread is what the standard error summarises, and it is why the lowest mean alone is weak evidence. The printed threshold marks the candidates that cannot be told apart from the best; the rule then takes the most heavily penalised of them. In the lesson's two-candidate item the threshold is tight enough to exclude the other candidate; here the cell prints which ones survive.

# %% [markdown]
# ## Step 15 (item 27): precision, recall, and ROC-AUC by counting pairs
#
# For a yes/no classifier count three things: **true positives** `TP` (said yes, was yes), **false positives** `FP` (said yes, was no), **false negatives** `FN` (said no, was yes). **Precision** is `TP / (TP + FP)`: of the things flagged, how many were right. **Recall** is `TP / (TP + FN)`: of the true yeses, how many were found.
#
# **ROC-AUC** needs scores, not decisions: take every (positive example, negative example) pair and count the fraction where the positive has the higher score.
#
# **Say it aloud:** `TP / (TP + FP)` is "true positives over everything predicted positive".
#
# **Predict first:** labels `(1, 0, 1, 0)` with scores `(.9, .8, .7, .1)`. How many positive–negative pairs are there, and how many are ranked correctly?

# %%
from sklearn.metrics import roc_auc_score

y_true = np.array([1, 0, 1, 0])           # <- edit me
score = np.array([.9, .8, .7, .1])        # <- edit me
cut = 0.75                                # <- edit me (predict "yes" when score >= cut)

said_yes = score >= cut
TP = int(np.sum(said_yes & (y_true == 1))); FP = int(np.sum(said_yes & (y_true == 0)))
FN = int(np.sum(~said_yes & (y_true == 1)))
print(f"cut {cut}: predictions {said_yes.astype(int)}  TP {TP}  FP {FP}  FN {FN}")
print(f"precision = {TP}/({TP}+{FP}) = {TP / (TP + FP):.6f}   recall = {TP}/({TP}+{FN}) = {TP / (TP + FN):.6f}")

pairs = [(sp, sn) for sp in score[y_true == 1] for sn in score[y_true == 0]]
wins = sum(sp > sn for sp, sn in pairs) + 0.5 * sum(sp == sn for sp, sn in pairs)
for sp, sn in pairs:
    print(f"   positive {sp} vs negative {sn}: {'correct' if sp > sn else 'wrong'}")
print(f"AUC by counting = {wins}/{len(pairs)} = {wins / len(pairs)}   scikit-learn: {roc_auc_score(y_true, score)}")
print()
show_item("metrics")

# %% [markdown]
# **What to notice.** Precision and recall change when you move `cut`; AUC does not, because it looks only at the ordering of the scores. The one wrongly ordered pair is the negative that scored above a positive. The lesson item's first line uses a separate set of counts, not this cut.

# %% [markdown]
# ## Try it
#
# Predict on paper first, then change the marked number and re-run. Each exercise is followed by a worked answer cell that runs.
#
# **Try it 1 (item 3, exercise 2).** Fit the Step 3 targets with **no intercept**: the only column is `x`. Predict the slope and the SSE. Is the SSE larger or smaller than with the intercept?

# %%
x_only = xs.reshape(-1, 1)
b_only = ml1.qr_fit(x_only, ys)
res_only = ys - x_only @ b_only
print(f"normal equation: {np.sum(xs * xs):g} * b = {np.sum(xs * ys):g}  ->  b = {b_only[0]:.6f}")
print("residuals:", res_only, " SSE:", round(float(np.sum(res_only ** 2)), 6))
print("SSE with the intercept:", round(float(np.sum(res ** 2)), 6), "(removing a column cannot lower the best training SSE)")

# %% [markdown]
# **Try it 2 (item 6).** In Step 6, which `alpha` makes the slope exactly half of the unpenalised slope? Predict it from `(sum of t squared + alpha) * b = sum of t*y`, then check.

# %%
sum_tt = np.sum(t_in ** 2)
alpha_half = sum_tt                       # doubling the left-hand factor halves b
print(f"unpenalised slope {ml1.ridge_fit(Xc, yc, 0.0)[1]:.6f}; at alpha = {alpha_half:g} the slope is {ml1.ridge_fit(Xc, yc, alpha_half)[1]:.6f}")
print("ratio:", round(float(ml1.ridge_fit(Xc, yc, alpha_half)[1] / ml1.ridge_fit(Xc, yc, 0.0)[1]), 6))

# %% [markdown]
# **Try it 3 (item 9).** In the two-row logistic example of Step 9, take one gradient step of size 1 from `w = (0, 0)`. Predict the new weights, the two new probabilities, and whether the loss went down.

# %%
loss_a, grad_a = ml1.logistic_loss_grad(Xg, yg, np.zeros(2))
w_new = np.zeros(2) - 1.0 * grad_a
loss_b, _ = ml1.logistic_loss_grad(Xg, yg, w_new)
print("new weights:", w_new)
print("new logits:", Xg @ w_new, " new probabilities:", 1 / (1 + np.exp(-(Xg @ w_new))))
print(f"loss before {loss_a:.6f} -> after {loss_b:.6f}   went down? {bool(loss_b < loss_a)}")

# %% [markdown]
# **Try it 4 (items 13 and 14).** In Step 12, change the labels to `0, 1, 0, 1`. Predict: is any threshold perfect? What is the best reduction now?

# %%
y_mixed = np.array([0, 1, 0, 1])
parent_m = gini(y_mixed)
for thr in (xt[:-1] + xt[1:]) / 2:
    l_, r_ = y_mixed[xt <= thr], y_mixed[xt > thr]
    wtd = (len(l_) * gini(l_) + len(r_) * gini(r_)) / len(y_mixed)
    print(f"threshold {thr}: left {l_} right {r_} weighted Gini {wtd:.4f} reduction {parent_m - wtd:.4f}")
print("one question cannot separate labels that alternate; a deeper tree (more questions) can")

# %% [markdown]
# **Try it 5 (item 21).** In Step 13's four-point example, start the centres at `0` and `2` instead. Predict the assignments and centres after each pass and the final SSE. Is it the same answer as before?

# %%
final_c, final_l, hist_c = ml1.kmeans_numpy(pts.reshape(-1, 1), np.array([[0.], [2.]]))
print("SSE at each pass:", hist_c)
print("final centres:", final_c.ravel(), " labels:", final_l)
print("final SSE:", float(np.sum((pts - final_c.ravel()[final_l]) ** 2)))

# %% [markdown]
# **Try it 6 (item 26).** In Step 14, set `k_folds = 2` and rerun. Predict what happens to the standard errors and to how many candidates are eligible. The answer cell recomputes the standard errors for two folds without changing Step 14's variables.

# %%
two = np.array_split(perm, 2)
loss2 = np.empty((len(cv_alphas), 2))
for j, val_idx in enumerate(two):
    train_idx = two[1 - j]
    mu, sd = Xd[train_idx].mean(axis=0), Xd[train_idx].std(axis=0)
    A_tr = np.column_stack([np.ones(len(train_idx)), (Xd[train_idx] - mu) / sd])
    A_va = np.column_stack([np.ones(len(val_idx)), (Xd[val_idx] - mu) / sd])
    for i, a in enumerate(cv_alphas):
        loss2[i, j] = np.mean((yd[val_idx] - A_va @ ml1.ridge_fit(A_tr, yd[train_idx], a)) ** 2)
m2, s2 = loss2.mean(axis=1), loss2.std(axis=1, ddof=1) / np.sqrt(2)
b2_i = int(m2.argmin())
print("means with 2 folds:", np.round(m2, 3))
print("SEs with 2 folds  :", np.round(s2, 3))
print(f"SEs with {k_folds} folds  :", np.round(ses, 3))
print("eligible with 2 folds:", int(np.sum(m2 <= m2[b2_i] + s2[b2_i])), "of", len(cv_alphas),
      f"| with {k_folds} folds:", int(eligible.sum()), "of", len(cv_alphas))
print("each model also trains on only half the rows, so the losses themselves change")

# %%
print(f"notebook ran in {time.perf_counter() - t_start:.1f} seconds")
