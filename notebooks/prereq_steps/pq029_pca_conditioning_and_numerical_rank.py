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
# # Prereq 029 workbench: PCA, conditioning and numerical rank
#
# Companion to [lesson 029](../../prereq/lessons/03_linear_algebra/029_pca_conditioning_and_numerical_rank.md). It follows the lesson's order: the data table and its covariance matrix, projected variance, the best direction, the SVD route, the four-row example, feature scale, leakage, the condition number, forward and backward error, the normal equations, numerical rank.
#
# **How to use each step.** Before each code cell a text cell says what the cell does, gives a **Say it aloud** line, and a **Predict first** prompt. Write your prediction on paper, then run the cell. The cell after it, **What to notice**, says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the data table, the direction, the number of kept directions, the feature scale, the matrix of a linear system, the perturbation, the tolerances. Change one thing at a time and predict the new output first.
#
# **Run time:** a few seconds. The notebook uses the standard library, NumPy and Matplotlib. It writes only into a temporary folder.

# %% [markdown]
# ## Step 0: set up
#
# This cell imports the libraries and loads the lesson's figure script by its file path, so that the pictures below are drawn by the same code that made the lesson's pictures.
#
# **Say it aloud:** "import numpy as n p" gives the NumPy library the short name `np`.
#
# **Predict first:** the cell prints the names of the figures the script draws. How many pictures did the lesson show?

# %%
import importlib.util
import math
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f029.py"
spec = importlib.util.spec_from_file_location("f029", script)
f029 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f029)

figure_folder = Path(tempfile.mkdtemp(prefix="pq029_"))
figure_paths = {p.name: p for p in f029.make(figure_folder)}
# %matplotlib inline
print(sorted(figure_paths))


def show(name):
    """Display one of the lesson's figures, freshly drawn."""
    display(Image(filename=str(figure_paths[name])))


def redraw(draw, name, **options):
    """Draw one of the lesson's figures again with your own numbers and display it."""
    path = figure_folder / name
    draw(plt, path, **options)
    display(Image(filename=str(path)))


# %% [markdown]
# **What to notice.** Six names. `f029.make` drew all six pictures into a temporary folder. `show(name)` displays one of them, and `redraw` calls one drawing function again with different numbers. The line `%matplotlib inline` comes after `make` on purpose: `make` switches Matplotlib to a file-only mode, and the magic switches it back so that later plots appear in the notebook.

# %% [markdown]
# ## Step 1: the table, the feature means and the centered table
#
# The cell stores a table with observations in rows and features in columns, computes one mean per feature with a loop, subtracts it, and checks that every centered column sums to zero.
#
# **Say it aloud:** "mu sub j is the total of column j divided by the number of rows. C is X minus mu, with mu reused for every row."
#
# **Predict first:** for the table below, what are the two means and the three centered rows?

# %%
X = [[2, 1],
     [4, 5],
     [6, 3]]          # <- edit me: rows are observations, columns are features

m, n = len(X), len(X[0])
mu = [Fraction(sum(X[i][j] for i in range(m)), m) for j in range(n)]
C = [[X[i][j] - mu[j] for j in range(n)] for i in range(m)]
print("m =", m, " n =", n)
print("means:", [str(v) for v in mu])
for i in range(m):
    print("row", i, [str(v) for v in C[i]])
print("column sums of C:", [str(sum(C[i][j] for i in range(m))) for j in range(n)])

X_np = np.array(X, dtype=float)
mu_np = X_np[0].copy() if np.all(X_np == X_np[0]) else X_np.mean(axis=0)
C_np = X_np - mu_np
print("NumPy agrees:", np.allclose(C_np, np.array(C, dtype=float)))

# %% [markdown]
# **What to notice.** The means are 4 and 3, and each centered column sums to 0. Deviations from the table's own exact mean cancel; float calculations can leave rounding error. `np.all(X_np == X_np[0])` checks whether every stored row equals the first. If so, a copy of that row is the mean, which keeps constant data exactly constant after centering. Otherwise `X_np.mean(axis=0)` takes the mean down each column. Change `axis=0` to `axis=1` in a copy of the last lines and read the error message.

# %%
show("029_centering.png")

# %% [markdown]
# ## Step 2: the covariance matrix, entry by entry
#
# The cell computes `S = CᵀC/(m−1)` with three nested loops, then with NumPy, then with `np.cov`.
#
# **Say it aloud:** "S at j k is the sum over rows of C at i j times C at i k, divided by m minus one."
#
# **Predict first:** the entry `S[0][1]` for the table of Step 1. Is it positive or negative, and why?

# %%
S = [[Fraction(0)] * n for _ in range(n)]
for j in range(n):
    for k in range(n):
        total = Fraction(0)
        for i in range(m):
            total += C[i][j] * C[i][k]
        S[j][k] = total / (m - 1)
print("S by loops:", [[str(v) for v in row] for row in S])

S_np = C_np.T @ C_np / (m - 1)
print("S by NumPy:")
print(S_np)
print("np.cov(X, rowvar=False) agrees:", np.allclose(S_np, np.cov(X_np, rowvar=False)))
print("symmetric:", np.allclose(S_np, S_np.T))
print("rank of S:", int(np.linalg.matrix_rank(S_np)), " bound min(n, m-1):", min(n, m - 1))

# %% [markdown]
# **What to notice.** `S` is `n`-by-`n`: its shape depends on the number of features, not on the number of observations. It is symmetric. Its rank cannot exceed `min(n, m−1)`. Replace `X` in Step 1 by a table with two rows and four columns, run Steps 1 and 2 again, and check the bound: rank 1.

# %% [markdown]
# ## Step 3: scores along a direction, and the identity variance = vᵀSv
#
# The cell picks a unit direction by its angle, computes the score of each observation along it, and compares the variance of the scores with `vᵀSv`.
#
# **Say it aloud:** "The score of an observation is its centered row dotted with the unit vector v."
#
# **Predict first:** at which angle between 0 and 180 degrees will the variance be largest for this data? At which smallest?

# %%
angle_degrees = 20.0          # <- edit me

t = math.radians(angle_degrees)
v = np.array([math.cos(t), math.sin(t)])
scores = C_np[:, :2] @ v
print("v =", np.round(v, 4), " length", round(float(np.linalg.norm(v)), 12))
print("scores:", np.round(scores, 4), " mean:", round(float(scores.mean()), 12) + 0.0)
print("variance of scores:", round(float(np.sum(scores**2) / (m - 1)), 6))
print("v^T S v           :", round(float(v @ S_np[:2, :2] @ v), 6))

# %% [markdown]
# **What to notice.** The two last numbers agree at every angle. The scores always have mean zero, because every column of `C` sums to zero. Try 45 and 135 degrees: for the lesson's table they give 6 and 2, the two eigenvalues of `S`.

# %%
redraw(f029.fig_projected_variance, "my_projected_variance.png",
       C=C_np[:, :2].tolist(), angle_deg=angle_degrees)

# %% [markdown]
# **What to notice.** The picture was drawn from your data and your angle (it uses the first two features). The curve on the right is the projected variance for every direction; the dashed vertical line is your angle.

# %% [markdown]
# ## Step 4: the best direction is the top eigenvector
#
# The cell diagonalizes `S`, writes your direction in eigenvector coordinates, and evaluates the three quantities in the proof: the weights `a_i²`, the weighted sum, and the bound.
#
# **Say it aloud:** "v transpose S v equals the sum of lambda i times a i squared, and the a i squared are nonnegative weights that add to one."
#
# **Predict first:** if `v` is exactly the top eigenvector, what are the weights?

# %%
eigenvalues, Q = np.linalg.eigh(S_np[:2, :2])
order = np.argsort(eigenvalues)[::-1]
lam, Q = eigenvalues[order], Q[:, order]
Q = Q * np.where(Q[0] < 0, -1.0, 1.0)          # sign convention: first component not negative
print("eigenvalues, largest first:", np.round(lam, 6))
print("eigenvectors in columns:")
print(np.round(Q, 4))

a = Q.T @ v
print("weights a_i^2:", np.round(a**2, 4), " sum:", round(float(np.sum(a**2)), 12))
print("sum of lambda_i a_i^2:", round(float(np.sum(lam * a**2)), 6))
print("upper bound lambda_1 :", round(float(lam[0]), 6))
print("trace of S:", round(float(np.trace(S_np[:2, :2])), 6), " sum of eigenvalues:", round(float(lam.sum()), 6))

# %% [markdown]
# **What to notice.** The weighted sum equals the `vᵀSv` of Step 3 and never exceeds `λ₁`. If the largest eigenvalue is not tied, equality puts all the weight on its eigenvector. If it is tied, any unit vector in its eigenspace attains equality. Near-tied individual directions can move a lot; stability of a group of directions needs a gap from the omitted eigenvalues. The eigenvalues add up to the trace of `S`, the total variance: PCA shares out the same total among new perpendicular directions.

# %% [markdown]
# ## Step 5: the SVD route: directions, scores, reconstruction
#
# The cell takes the SVD of the centered table, keeps `k` directions, and rebuilds the data from the scores.
#
# **Say it aloud:** "Z is C times V k. C hat is Z times V k transpose. Then add the means back."
#
# **Predict first:** the shapes of `V_k`, `Z` and `C_hat` for your `k`. And: which singular values does the squared error equal?

# %%
k = 1          # <- edit me: 0, 1, ..., min(m - 1, n)

U, sigma, Vt = np.linalg.svd(C_np, full_matrices=False)
print("singular values:", np.round(sigma, 6))
print("sigma^2 / (m - 1):", np.round(sigma**2 / (m - 1), 6))
V_k = Vt[:k].T
Z = C_np @ V_k
C_hat = Z @ V_k.T
X_hat = C_hat + mu_np
print("shapes: V_k", V_k.shape, " Z", Z.shape, " C_hat", C_hat.shape)
print("X_hat:")
print(np.round(X_hat, 4) + 0.0)
error = float(np.sum((C_np - C_hat) ** 2))
total = float(np.sum(C_np**2))
print("squared error:", round(error, 6), " sum of discarded sigma^2:", round(float(np.sum(sigma[k:] ** 2)), 6))
print("explained variance ratio:", "undefined (total is zero)" if total == 0 else round(1 - error / total, 6))

# %% [markdown]
# **What to notice.** `σ²/(m−1)` reproduces the eigenvalues of Step 4. The squared error equals the sum of the squares of the discarded singular values. With `k = 0` the reconstruction is the mean observation repeated; with the largest allowed `k` the error is zero.

# %% [markdown]
# ## Step 6: the lesson's four-row example, exactly
#
# The cell repeats the lesson's numbers with exact fractions: `CᵀC`, `S`, the reconstruction with the projection matrix whose entries are all 1/2, the error and the ratio.
#
# **Say it aloud:** "The first component explains four fifths of the variance of this dataset."
#
# **Predict first:** the reconstruction of the row `(1, −1)`, and the total squared error.

# %%
rows = [(2, 2), (-2, -2), (1, -1), (-1, 1)]          # <- edit me (keep both column sums zero)

G = [[sum(r[j] * r[kk] for r in rows) for kk in range(2)] for j in range(2)]
print("C^T C =", G, "  S =", [[str(Fraction(g, len(rows) - 1)) for g in row] for row in G])
reconstruction = [(Fraction(x + y, 2), Fraction(x + y, 2)) for x, y in rows]
err = sum((x - u) ** 2 + (y - w) ** 2 for (x, y), (u, w) in zip(rows, reconstruction))
tot = sum(x * x + y * y for x, y in rows)
for r, h in zip(rows, reconstruction):
    print(r, "->", (str(h[0]), str(h[1])))
print("error:", err, " total:", tot, " ratio:", 1 - Fraction(err) / tot)

# %% [markdown]
# **What to notice.** Error 4, total 20, ratio 4/5. The projection `(x, y) → ((x+y)/2, (x+y)/2)` is correct only while the first direction is the diagonal `(1, 1)/√2`; if you edit the rows so that the direction changes, use Step 5 instead.

# %%
show("029_four_rows.png")

# %% [markdown]
# ## Step 7: the scale of a feature changes the answer
#
# The cell multiplies feature 0 by a factor, recomputes the first direction, and then standardizes.
#
# **Say it aloud:** "Multiplying a feature by s multiplies its variance by s squared and its covariances by s."
#
# **Predict first:** with factor 100, what is the first direction, roughly, and the explained ratio?

# %%
factor = 100.0          # <- edit me


def first_direction(data):
    mean = data[0].copy() if np.all(data == data[0]) else data.mean(axis=0)
    centered = data - mean
    cov = centered.T @ centered / (data.shape[0] - 1)
    values, vectors = np.linalg.eigh(cov)
    direction = vectors[:, -1]
    direction = direction * (-1.0 if direction[0] < 0 else 1.0)
    total = values.sum()
    return cov, direction, None if total == 0.0 else values[-1] / total


base = np.array([[2.0, 1.0], [4.0, 5.0], [6.0, 3.0]])
for label, data in [("original", base), (f"feature 0 times {factor:g}", base * np.array([factor, 1.0]))]:
    cov, direction, ratio = first_direction(data)
    print(f"{label:<26} S = {np.round(cov, 3).tolist()}  v1 = {np.round(direction, 4)}  ratio {ratio:.6f}")

centered = base - base.mean(axis=0)
std = np.sqrt((centered**2).sum(axis=0) / (base.shape[0] - 1))
cov, direction, ratio = first_direction(centered / std)
print(f"{'standardized':<26} S = {np.round(cov, 3).tolist()}  v1 = {np.round(direction, 4)}  ratio {ratio:.6f}")

# %% [markdown]
# **What to notice.** With factor 100 the first direction is almost exactly feature 0 and the ratio is above 0.9999. After standardizing, the covariance matrix has ones on its diagonal and the answer no longer depends on the factor. Standardizing is a choice about what should count as large, not a correction.

# %%
redraw(f029.fig_feature_scale, "my_feature_scale.png", factor=3.0)          # <- edit me: try 1.5 or 0.5

# %% [markdown]
# **What to notice.** The arrow turns toward whichever axis has been stretched. Keep the factor small enough for the points to stay inside the picture.

# %% [markdown]
# ## Step 8: fit on the training rows only
#
# The cell fits the mean and the first direction on training rows, applies them to test rows, and then repeats with the test rows wrongly included in the fit. This example does not standardize. If training used scales, first divide each test feature's deviation by its stored training scale, with the same zero-variance-column policy, then project.
#
# **Say it aloud:** "The mean and the directions are parameters. They come from the training rows and are then held fixed."
#
# **Predict first:** will the two test scores keep their order when the fit is leaked?

# %%
train = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [3.0, 0.0]])
test = np.array([[9.0, 10.0], [11.0, 8.0]])          # <- edit me


def fit(data):
    mean = data.mean(axis=0)
    _, direction, _ = first_direction(data)
    return mean, direction


mean_train, dir_train = fit(train)
mean_all, dir_all = fit(np.vstack([train, test]))
print("train-only fit: mean", mean_train, " direction", np.round(dir_train, 4),
      " test scores", np.round((test - mean_train) @ dir_train, 4))
print("leaked fit    : mean", np.round(mean_all, 4), " direction", np.round(dir_all, 4),
      " test scores", np.round((test - mean_all) @ dir_all, 4))

# %% [markdown]
# **What to notice.** The leaked fit moves the mean and turns the direction toward the test rows, and here it even reverses the order of the two test scores. Any number computed downstream from those scores has used the test set. Training columns sum to zero up to rounding after subtracting their own means. Test columns transformed with the training mean need not: here their sums are `(14, 12)`. Do not refit the test mean to force zero sums.

# %% [markdown]
# ## Step 9: the largest stretch, the smallest stretch and the condition number
#
# The cell applies a matrix to many unit vectors, records the longest and shortest results, and compares with the singular values and with `np.linalg.cond`.
#
# **Say it aloud:** "Kappa two of A is sigma max over sigma min: the largest stretch over the smallest."
#
# **Predict first:** the determinant of the matrix below is 1. Is its condition number 1?

# %%
A = np.array([[1.0, 2.0],
              [0.0, 1.0]])          # <- edit me (keep it invertible)

angles = np.linspace(0.0, np.pi, 3601)
unit_vectors = np.stack([np.cos(angles), np.sin(angles)])          # shape (2, 3601)
stretches = np.linalg.norm(A @ unit_vectors, axis=0)
print("largest stretch :", round(float(stretches.max()), 4), "at", round(float(np.degrees(angles[stretches.argmax()])), 2), "degrees")
print("smallest stretch:", round(float(stretches.min()), 4), "at", round(float(np.degrees(angles[stretches.argmin()])), 2), "degrees")
print("singular values :", np.round(np.linalg.svd(A, compute_uv=False), 4))
print("condition number:", round(float(np.linalg.cond(A)), 4), "  determinant:", round(float(np.linalg.det(A)), 6))

fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.plot(np.degrees(angles), stretches, color="#0072B2", linewidth=2.2)
ax.axhline(stretches.max(), color="#D55E00", linestyle="--", linewidth=1.4, label="largest stretch = sigma_max")
ax.axhline(stretches.min(), color="#009E73", linestyle=":", linewidth=1.8, label="smallest stretch = sigma_min")
ax.set_xlabel("angle of the unit input vector, in degrees")
ax.set_ylabel("length of A x")
ax.set_title("How much A stretches each direction")
ax.set_ylim(0, None)
ax.grid(True, color="#dddddd")
ax.legend(loc="upper right")
plt.show()

# %% [markdown]
# **What to notice.** The scan and the SVD agree: 2.4142 and 0.4142 for the matrix above, ratio 5.8284, although the determinant is 1. The two extreme directions are 90 degrees apart. Try `[[0.001, 0], [0, 0.001]]`: a tiny determinant and condition number 1.

# %% [markdown]
# ## Step 10: a perturbation of the right side, exactly
#
# The cell solves a diagonal system with exact fractions before and after a change of the right side, and compares the relative changes with the bound.
#
# **Say it aloud:** "The relative change in x is at most kappa times the relative change in b, when only b changes."
#
# **Predict first:** with the perturbation in the second coordinate, what is the amplification? And in the first coordinate?

# %%
eps = Fraction(1, 1000)                       # <- edit me: the small diagonal entry
diagonal = [Fraction(1), eps]
b = [Fraction(1), Fraction(0)]
delta_b = [Fraction(0), eps]                  # <- edit me: try [eps, Fraction(0)]

x = [b[i] / diagonal[i] for i in range(2)]
x_new = [(b[i] + delta_b[i]) / diagonal[i] for i in range(2)]
delta_x = [x_new[i] - x[i] for i in range(2)]


def norm2(vector):
    return sum(c * c for c in vector)


kappa = max(diagonal) / min(diagonal)
amplification_squared = (norm2(delta_x) / norm2(x)) / (norm2(delta_b) / norm2(b))
print("x =", [str(c) for c in x], " delta x =", [str(c) for c in delta_x])
print("kappa =", kappa, "  amplification =", math.sqrt(amplification_squared))
print("within the bound:", amplification_squared <= kappa**2)

# %% [markdown]
# **What to notice.** No floating-point number took part in the solve: the amplification of 1000 is a property of the problem. For this right side the perturbation in the first coordinate is not amplified at all. Reaching the matrix bound requires suitable directions for both the original solution and the perturbation. The condition number alone does not predict typical amplification.

# %%
redraw(f029.fig_conditioning, "my_conditioning.png", d=(1.0, 0.25), radius=0.1)          # <- edit me: d = (1.0, 0.5)

# %% [markdown]
# **What to notice.** A circle of equally large errors in `b` becomes an ellipse of errors in `x`. The ratio of its half-axes is the condition number of the diagonal matrix.

# %% [markdown]
# ## Step 11: forward error and backward error in floating point
#
# The cell solves a nearly singular 2-by-2 system by elimination in floats, then measures the error against the exact solution of the stored data and the residual, both with exact fractions.
#
# **Say it aloud:** "Forward error compares answers. Backward error asks how much the data would have to change for my answer to be exact."
#
# **Predict first:** the residual will be near machine epsilon. Will the forward error be near machine epsilon too?

# %%
a11, a12, a21, a22 = 0.1, 0.3, 0.3, 0.9000000001          # <- edit me: change the last digits of a22
b1, b2 = 0.4, 1.2000000001

factor_ = a21 / a11
pivot = a22 - factor_ * a12
x2 = (b2 - factor_ * b1) / pivot
x1 = (b1 - a12 * x2) / a11

Af = [[Fraction(a11), Fraction(a12)], [Fraction(a21), Fraction(a22)]]
bf = [Fraction(b1), Fraction(b2)]
det = Af[0][0] * Af[1][1] - Af[0][1] * Af[1][0]
exact = [(bf[0] * Af[1][1] - Af[0][1] * bf[1]) / det, (Af[0][0] * bf[1] - Af[1][0] * bf[0]) / det]
err_vec = [Fraction(x1) - exact[0], Fraction(x2) - exact[1]]
res_vec = [bf[0] - (Af[0][0] * Fraction(x1) + Af[0][1] * Fraction(x2)),
           bf[1] - (Af[1][0] * Fraction(x1) + Af[1][1] * Fraction(x2))]
forward = math.sqrt(float(norm2(err_vec))) / math.sqrt(float(norm2(exact)))
backward = math.sqrt(float(norm2(res_vec))) / math.sqrt(float(norm2(bf)))
print("machine epsilon:", sys.float_info.epsilon)
print("computed x:", (x1, x2))
print(f"relative forward error {forward:.1e}   relative residual {backward:.1e}")
print(f"condition number {np.linalg.cond(np.array([[a11, a12], [a21, a22]])):.1e}")

# %% [markdown]
# **What to notice.** The residual is below machine epsilon and the forward error is about ten orders of magnitude larger. Their ratio is below the condition number, as the bound of Step 10 requires. This is backward error with `A` fixed. Allowing perturbations in both `A` and `b` uses a scale such as `‖A‖‖x̂‖ + ‖b‖` in the denominator. This run does not prove stability of the algorithm for all inputs. More accurate arithmetic can solve the stored system better: rounding the exact fractions to floats gives relative forward error about `3.7e-17`. It cannot recover information lost when the original data were rounded.

# %% [markdown]
# ## Step 12: the normal equations square the condition number
#
# The cell builds least-squares problems with a chosen condition number and a known generating parameter `theta`, solves each through `AᵀA` and directly with `np.linalg.lstsq`, and plots the two errors against that parameter. `y = M @ theta` rounds, so `theta` need not be the exact least-squares solution for the stored arrays. The errors combine data-generation and solver error.
#
# `np.median` returns the middle value in sorted order: the eighth for the 15 seeds below. For an even count it averages the middle two. `np.polyfit(x, y, 1)` fits `y ≈ slope × x + intercept` by least squares and returns `[slope, intercept]`, so `[0]` selects the slope. Here both coordinates are base-10 logarithms.
#
# **Say it aloud:** "Kappa of A transpose A is kappa of A squared."
#
# **Predict first:** on a plot with logarithmic axes, what are the slopes of the two error curves?

# %%
rows_, cols_ = 40, 6                   # <- edit me
exponents = [1, 2, 3, 4, 5, 6, 7]      # <- edit me: condition numbers 10**1 ... 10**7
seeds = 15                             # <- edit me

err_normal, err_direct = [], []
for e in exponents:
    en, ed = [], []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        Uq, _ = np.linalg.qr(rng.normal(size=(rows_, cols_)))
        Vq, _ = np.linalg.qr(rng.normal(size=(cols_, cols_)))
        M = Uq @ np.diag(np.logspace(0, -e, cols_)) @ Vq.T
        theta = rng.normal(size=cols_)
        y = M @ theta
        en.append(np.linalg.norm(np.linalg.solve(M.T @ M, M.T @ y) - theta) / np.linalg.norm(theta))
        ed.append(np.linalg.norm(np.linalg.lstsq(M, y, rcond=None)[0] - theta) / np.linalg.norm(theta))
    err_normal.append(float(np.median(en)))
    err_direct.append(float(np.median(ed)))

kappas = [10.0**e for e in exponents]
fig, ax = plt.subplots(figsize=(7.8, 4.6))
ax.loglog(kappas, err_normal, "o-", color="#D55E00", linewidth=2, label="normal equations (solve with AᵀA)")
ax.loglog(kappas, err_direct, "s--", color="#0072B2", linewidth=2, label="np.linalg.lstsq on A")
ax.set_xlabel("condition number of A")
ax.set_ylabel("median relative error against generating theta")
ax.set_title("Forming AᵀA costs about twice as many digits")
ax.grid(True, which="major", color="#dddddd")
ax.legend(loc="upper left")
plt.show()
slope_normal = float(np.polyfit(exponents, np.log10(err_normal), 1)[0])
slope_direct = float(np.polyfit(exponents, np.log10(err_direct), 1)[0])
# Whole numbers, as in the lesson: the second decimal of a fitted slope can differ between processors.
print("slope to the nearest whole number, normal equations:", round(slope_normal))
print("slope to the nearest whole number, lstsq           :", round(slope_direct))

# %% [markdown]
# **What to notice.** Circles (normal equations) rise about two decades per decade of condition number; squares (direct method) about one. These errors use the generating parameter, not an exact solution for the stored arrays. A slope near two for the direct method would refute this predicted contrast; it would not identify the library's internal operations. Check the data construction, residuals and solver. This is the lesson's small investigation, with the sizes and seeds open for you to change. Do not push the exponents past 7: beyond about `10⁸` the float `AᵀA` can be exactly singular and `np.linalg.solve` raises an error, which is the point of the lesson's three-row example.

# %% [markdown]
# ## Step 13: numerical rank with a stated tolerance
#
# The cell counts singular values above `max(atol, rtol·σ_max)` and compares with the exact count of nonzero values.
#
# **Say it aloud:** "Numerical rank under this tolerance", and never "zero" for "below the threshold".
#
# **Predict first:** for the values below with `rtol = 1e-6`, how many are counted? What about `rtol = 1e-9`?

# %%
singular_values = [1.0, 1e-8]          # <- edit me
atol, rtol = 0.0, 1e-6                 # <- edit me


def numerical_rank(values, atol=0.0, rtol=0.0):
    threshold = max(atol, rtol * max(values, default=0.0))
    return sum(1 for s in values if s > threshold), threshold


rank, threshold = numerical_rank(singular_values, atol, rtol)
print("exact rank:", sum(1 for s in singular_values if s != 0))
print("threshold:", threshold, " numerical rank:", rank)
scaled = [1000 * s for s in singular_values]
print("after multiplying the matrix by 1000:", numerical_rank(scaled, atol, rtol)[0])

# %% [markdown]
# **What to notice.** With a purely relative tolerance the count does not change when the matrix is rescaled. Set `atol = 1e-6, rtol = 0.0` and run again: the count for the rescaled matrix changes, because an absolute tolerance has units.

# %%
redraw(f029.fig_numerical_rank, "my_numerical_rank.png",
       sigma=[3.0, 1.2, 2e-4, 1e-4, 5e-5, 4e-15, 2e-15, 1e-15], rtols=(1e-12, 1e-2))          # <- edit me

# %% [markdown]
# **What to notice.** A threshold placed inside a gap gives a count that does not change when the threshold moves a little. Move one of the `rtols` to `1e-4`, into the middle group, and see how fragile the count becomes.

# %% [markdown]
# ## Try it 1
#
# Rows `(1, 4), (3, 0), (5, 2)`. By hand: the feature means, `C`, `S`, the eigenvalues, the first direction and its explained variance ratio. Then run the answer cell.

# %%
T1 = np.array([[1.0, 4.0], [3.0, 0.0], [5.0, 2.0]])
C1 = T1 - T1.mean(axis=0)
S1 = C1.T @ C1 / (T1.shape[0] - 1)
values1, vectors1 = np.linalg.eigh(S1)
d1 = vectors1[:, -1] * (-1.0 if vectors1[0, -1] < 0 else 1.0)
print("means:", T1.mean(axis=0))
print("C:", C1.tolist())
print("S:", S1.tolist())
print("eigenvalues, largest first:", np.round(values1[::-1], 6))
print("first direction:", np.round(d1, 4), " ratio:", round(float(values1[-1] / values1.sum()), 6))

# %% [markdown]
# **Worked answer.** Means `(3, 2)`. `C = (−2, 2), (0, −2), (2, 0)`. `S = [[4, −2], [−2, 4]]`. Eigenvalues 6 and 2. The covariance is negative, so the first direction is the anti-diagonal `(1, −1)/√2`, and the ratio is `6/8 = 0.75`.

# %% [markdown]
# ## Try it 2
#
# A colleague reports the explained ratio as `s[0] / s.sum()` with `s` the singular values. For the four-row example, what does that give, and what is the correct value?

# %%
s2 = np.linalg.svd(np.array([[2.0, 2.0], [-2.0, -2.0], [1.0, -1.0], [-1.0, 1.0]]), compute_uv=False)
print("singular values:", s2)
print("colleague's ratio:", round(float(s2[0] / s2.sum()), 6))
print("correct ratio    :", round(float(s2[0] ** 2 / np.sum(s2**2)), 6))

# %% [markdown]
# **Worked answer.** Singular values 4 and 2. The colleague gets `4/6 ≈ 0.667`. Variance is a squared quantity: the correct ratio is `16/20 = 0.8`.

# %% [markdown]
# ## Try it 3
#
# For `A = diag(2, 0.01)`: the condition number of `A` and of `AᵀA`. Then for `A = 0.01·I`.

# %%
for label, M3 in [("diag(2, 0.01)", np.diag([2.0, 0.01])), ("0.01 * I", 0.01 * np.eye(2))]:
    print(f"{label:<14} kappa(A) = {np.linalg.cond(M3):.6g}   kappa(A^T A) = {np.linalg.cond(M3.T @ M3):.6g}")

# %% [markdown]
# **Worked answer.** `κ(A) = 2/0.01 = 200` and `κ(AᵀA) = 4/0.0001 = 40000 = 200²`. For `0.01·I` both are 1: every direction is scaled equally, so relative errors are not amplified, although absolute errors are multiplied by 100 in a solve.

# %% [markdown]
# ## Try it 4
#
# Singular values `10, 0.001, 0` with `atol = 0`, `rtol = 0.0002`. Exact rank and numerical rank? Then with `rtol = 0.00005`.

# %%
for r4 in (0.0002, 0.00005):
    count, th = numerical_rank([10.0, 0.001, 0.0], 0.0, r4)
    print(f"rtol {r4:g}: threshold {th:g}, numerical rank {count}")
print("exact rank:", sum(1 for s in [10.0, 0.001, 0.0] if s != 0))

# %% [markdown]
# **Worked answer.** Exact rank 2. With `rtol = 0.0002` the threshold is 0.002 and only 10 exceeds it: numerical rank 1. With `rtol = 0.00005` the threshold is 0.0005, and 0.001 exceeds it: numerical rank 2. The count depends on the stated rule.

# %% [markdown]
# ## Try it 5
#
# Ten hidden states of width 768 are stacked as rows and centered. What is the largest possible rank of their covariance matrix? Check with random data.

# %%
rng5 = np.random.default_rng(0)
H5 = rng5.normal(size=(10, 768))
C5 = H5 - H5.mean(axis=0)
print("rank after centering:", int(np.linalg.matrix_rank(C5)), "  bound min(n, m - 1):", min(768, 10 - 1))
print("rank before centering:", int(np.linalg.matrix_rank(H5)))

# %% [markdown]
# **Worked answer.** At most `min(768, 9) = 9`. Centering makes every column sum to zero, which removes one of the ten directions available in observation space. A 768-by-768 covariance matrix estimated from ten observations has at least 759 zero eigenvalues.
