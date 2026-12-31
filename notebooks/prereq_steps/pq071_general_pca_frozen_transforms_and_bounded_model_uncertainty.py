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
# # Prereq 071 workbench: PCA by hand, frozen transforms, and the fan of directions
#
# Companion to [lesson 071](../../prereq/lessons/08_deeper_linear_algebra/071_general_pca_frozen_transforms_and_bounded_model_uncertainty.md). The notebook follows the lesson's order. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the rows of the small table, the number of kept directions, the held-out row, the size of the noise experiment, the unit of a feature, the sample size and bound of the budget, the error and the gap of the angle bound, and the spreads and sample size of the four-outcome law. Change one value, predict the new output, run again.
#
# **Run time:** a few seconds. The only files written are pictures inside a temporary folder that is removed at the end.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the tools. `Fraction` is exact arithmetic. `numpy` is the array library. The lesson's figures are drawn by `code/prereq_steps/figures/f071.py`; the cell loads that file by its path so the notebook draws the same pictures from your numbers.
#
# **Say it aloud:** "import numpy as np" makes the array library available under the name `np`.
#
# **Predict first:** the cell prints the names of the figure functions it found. The lesson shows seven figures. How many names will print?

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

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f071.py"
spec = importlib.util.spec_from_file_location("f071", script)
f071 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f071)

TMP = Path(tempfile.mkdtemp(prefix="pq071_"))
FIGURES = ["_centre", "_directions", "_variance_by_angle", "_leakage", "_direction_fan", "_budget_by_n",
           "_angle_bound_regions"]


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__.strip("_") + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


def fix_sign(v):
    """Return v or -v, whichever has a positive largest-magnitude entry (a printing convention only)."""
    return v if v[np.argmax(np.abs(v))] > 0 else -v


print([name.strip("_") for name in FIGURES if hasattr(f071, name)])

# %% [markdown]
# **What to notice.** Seven figure functions. `show(f071._centre, rows=...)` draws one of them with the numbers you give. Nothing was drawn yet.

# %% [markdown]
# ## Step 1: the table, its mean, and the centred table
#
# The cell computes the mean of each column with exact fractions, subtracts it from every row, and checks that each centred column sums to zero.
#
# **Say it aloud:** "mu hat sub j equals the sum over i of X sub i j, divided by n. C equals X minus one mu hat transpose."
#
# **Predict first:** for the lesson's table the mean is (4, 3). What is centred row 3? What do the two centred columns sum to?

# %%
rows = [[1, 1], [3, 3], [4, 3], [5, 5], [7, 3]]   # <- edit me: any rows of two numbers; at least two different rows

n, d = len(rows), len(rows[0])
mu = [Fraction(sum(r[j] for r in rows), n) for j in range(d)]
C = [[Fraction(r[j]) - mu[j] for j in range(d)] for r in rows]
print("n =", n, " d =", d, " mean =", [str(m) for m in mu])
for i, (r, c) in enumerate(zip(rows, C)):
    print(f"row {i}: {r} -> centred {[str(v) for v in c]}")
print("centred column sums:", [str(sum(c[j] for c in C)) for j in range(d)])
print("rank of C is at most min(d, n - 1) =", min(d, n - 1))
show(f071._centre, rows=rows)

# %% [markdown]
# **What to notice.** Centred row 3 is (1, 2). Both centred columns sum to 0, for any table you type: the mean is defined so that they do. In the picture the cloud keeps its shape; the star (the mean) moves to the origin.

# %% [markdown]
# ## Step 2: the covariance matrix entry by entry, and its eigenvalues
#
# The cell forms `C^T C` one dot product at a time, divides by `n - 1` to get the sample covariance `S`, and solves the 2 by 2 characteristic equation with the quadratic formula. The trace is the sum of diagonal entries. `math.hypot(*w1)` unpacks the two coordinates of `w1` and computes their Euclidean length: `sqrt(w1[0]**2 + w1[1]**2)`.
#
# **Say it aloud:** "S equals C transpose C over n minus one. Lambda solves lambda squared minus the trace times lambda plus the determinant equals zero."
#
# **Predict first:** for the lesson's table `S = [[5, 2], [2, 2]]`. What are the trace and the determinant? What are the two eigenvalues?

# %%
G = [[sum(c[j] * c[k] for c in C) for k in range(2)] for j in range(2)]
S_exact = [[G[j][k] / (n - 1) for k in range(2)] for j in range(2)]
print("C^T C =", [[str(v) for v in row] for row in G])
print("S     =", [[str(v) for v in row] for row in S_exact])

a, b, c = (float(S_exact[0][0]), float(S_exact[0][1]), float(S_exact[1][1]))
trace, det = a + c, a * c - b * b
disc = trace * trace - 4 * det
lam1, lam2 = (trace + math.sqrt(disc)) / 2, (trace - math.sqrt(disc)) / 2
print(f"trace = {trace:g}, determinant = {det:g}, discriminant = {disc:g}")
print(f"lambda_1 = {lam1:g}, lambda_2 = {lam2:g}")
w1 = (b, lam1 - a) if b != 0 else ((1.0, 0.0) if a >= c else (0.0, 1.0))
length = math.hypot(*w1)
v1_hand = np.array([w1[0] / length, w1[1] / length])
print("eigenvector for lambda_1 before scaling:", tuple(round(t, 6) for t in w1), " unit v1 =", np.round(fix_sign(v1_hand), 6))

# %% [markdown]
# **What to notice.** Trace 7, determinant 6, eigenvalues 6 and 1; the eigenvector `(2, 1)` scales to `(0.894427, 0.447214)`. The vector `(b, lambda - a)` solves the first row of `(S - lambda I) v = 0`. If you edit the table so that the two eigenvalues are equal, the discriminant is 0 and no first direction is singled out.

# %% [markdown]
# ## Step 3: the SVD route in NumPy
#
# The cell centres the table as a NumPy array, takes the thin SVD, and compares squared singular values over `n - 1` with the eigenvalues of Step 2.
#
# **Say it aloud:** "C equals U diag sigma V transpose. Lambda j equals sigma j squared over n minus one."
#
# **Predict first:** the singular values of the lesson's table are the square roots of which two numbers?

# %%
X = np.array(rows, dtype=float)
mu_np = X.mean(axis=0)
C_np = X - mu_np
U, s, Vt = np.linalg.svd(C_np, full_matrices=False)
print("shapes: U", U.shape, " s", s.shape, " Vt", Vt.shape)
print("singular values:", np.round(s, 6), " squared:", np.round(s**2, 6))
print("squared / (n - 1):", np.round(s**2 / (n - 1), 6), " (Step 2 gave", round(lam1, 6), "and", round(lam2, 6), ")")
print("direction 1:", np.round(fix_sign(Vt[0]), 6), " direction 2:", np.round(fix_sign(Vt[1]), 6))
print("same line as the hand eigenvector:", bool(np.isclose(abs(Vt[0] @ v1_hand), 1.0)))
print("np.cov(X, rowvar=False) =", np.cov(X, rowvar=False).tolist())

# %% [markdown]
# **What to notice.** The singular values are `sqrt(24)` and `sqrt(4)`; divided by `n - 1 = 4` their squares are 6 and 1. The direction is compared through `|v . w| = 1`, never entry by entry, because a library may return either sign.

# %% [markdown]
# ## Step 4: scores, reconstruction, and what is discarded
#
# The cell keeps `k` directions, computes each row's scores, rebuilds each row from its scores, and adds up the kept and the discarded squared lengths. The code stores directions as rows: `Vk = Vt[:k]` represents the mathematical `V_k^T`, not `V_k`. Thus `C_np @ Vk.T` computes the scores, and multiplying those scores by `Vk` reconstructs the rows. The later error functions use the same convention.
#
# **Say it aloud:** "Z equals C V sub k. C hat equals Z V sub k transpose. The discarded squared length is the sum of the squared singular values that were not kept."
#
# **Predict first:** with `k = 1` on the lesson's table, how much squared length is kept, how much is lost, and what is the ratio?

# %%
k = 1   # <- edit me: 0, 1 or 2

Vk = Vt[:k]
Z = C_np @ Vk.T
C_hat = Z @ Vk
X_hat = C_hat + mu_np
kept = float((Z**2).sum())
lost = float(((C_np - C_hat) ** 2).sum())
total = float((C_np**2).sum())
print("scores:\n", np.round(Z, 4))
print("reconstructed rows:\n", np.round(X_hat, 4))
print(f"kept {kept:.4f} + lost {lost:.4f} = {kept + lost:.4f}; total {total:.4f}")
print("explained variance ratio:", "undefined (total is zero)" if total == 0 else round(kept / total, 6))
show(f071._directions, rows=rows)

# %% [markdown]
# **What to notice.** Kept 24, lost 4, total 28, ratio `6/7 ≈ 0.857143` (six decimal places). In the picture each dashed segment is one row's discarded part and is perpendicular to the solid line. With `k = 0` every row is rebuilt as the mean; with `k = 2` nothing is lost.

# %% [markdown]
# ## Step 5: the projected variance as the direction turns
#
# The cell draws `v^T S v` for every unit direction `v = (cos theta, sin theta)`, using the `S` of your table.
#
# **Say it aloud:** "The sample variance of the rows projected on v equals v transpose S v. Its largest value over unit v is lambda one."
#
# **Predict first:** at which angle is the peak for the lesson's table, and how high is it? How far from the peak is the lowest point?

# %%
S_np = np.cov(X, rowvar=False)
theta = math.degrees(math.atan2(*fix_sign(Vt[0])[::-1]))
print("S =", S_np.tolist())
print(f"angle of direction 1: {theta:.2f} degrees; value there: {float(Vt[0] @ S_np @ Vt[0]):.4f}")
show(f071._variance_by_angle, S=S_np)

# %% [markdown]
# **What to notice.** The peak is at 26.57 degrees with height 6, and the lowest point is 90 degrees later with height 1. The two plain features (angles 0 and 90) are not at the peak.

# %% [markdown]
# ## Step 6: a held-out row, frozen fit against leaked fit
#
# The cell fits on the training rows, then transforms one held-out row with the stored mean and direction. It then commits the error on purpose: it fits on the training rows plus the held-out row, and reports the held-out row's error again.
#
# **Say it aloud:** "z equals V k transpose times the quantity x minus mu hat train." Here `x`, `mu` and `z` are columns. Transposing the formula gives the row score `(x - mu)^T V_k`. The code stores held-out rows in `h`, so `(h - mu_a) @ V_a.T` uses that row form.
#
# **Predict first:** for held-out (5, 6) the frozen squared error is 5. Will the leaked number be larger or smaller? Why?

# %%
held_out = [5, 6]   # <- edit me: any row of two numbers


def fit(table, k):
    table = np.asarray(table, dtype=float)
    if table.ndim != 2 or min(table.shape) < 1:
        raise ValueError("table must have at least one row and one feature")
    if not np.isfinite(table).all():
        raise ValueError("table must be finite")
    with np.errstate(over="ignore", invalid="ignore"):
        mean = table.mean(axis=0)
    if not np.isfinite(mean).all():
        raise ValueError("fitted mean is not finite")
    with np.errstate(over="ignore", invalid="ignore"):
        centred = table - mean
    if not np.isfinite(centred).all():
        raise ValueError("centred table is not finite")
    _, singular_values, directions = np.linalg.svd(centred, full_matrices=False)
    if not np.isfinite(singular_values).all() or not np.isfinite(directions).all():
        raise ValueError("SVD output is not finite")
    return mean, directions[:k]


def squared_error(table, mean, Vk):
    Cc = table - mean
    return ((Cc - Cc @ Vk.T @ Vk) ** 2).sum(axis=1)


h = np.array([held_out], dtype=float)
mu_a, V_a = fit(X, 1)
mu_b, V_b = fit(np.vstack([X, h]), 1)
z = (h - mu_a) @ V_a.T
print("frozen: training mean", mu_a, " score (up to sign)", round(abs(float(z[0, 0])), 6),
      " reconstruction", np.round(z @ V_a + mu_a, 6)[0])
print("held-out squared error, frozen fit:", round(float(squared_error(h, mu_a, V_a)[0]), 4))
print("held-out squared error, leaked fit:", round(float(squared_error(h, mu_b, V_b)[0]), 4))
print("leaked mean:", np.round(mu_b, 4), " leaked direction:", np.round(fix_sign(V_b[0]), 4))
show(f071._leakage, held_out=held_out, seeds=60)

# %% [markdown]
# **What to notice.** Frozen 5.0, leaked 2.1368. The leaked mean and the leaked direction both moved toward the held-out row, so its own residual shrank. (The two text labels in the left panel are placed for the lesson's row (5, 6); with another row they stay where they are and the lines move.) The right panel is Step 7's experiment with 60 seeds.
# The fitting helper rejects empty axes and non-finite input, intermediate values or SVD results. These are arithmetic checks; they do not establish statistical validity. Problem 5 in the lesson adds checks for the squared variation used in an explained ratio.

# %% [markdown]
# ## Step 7: how large the leakage error is on pure noise
#
# The cell draws tables of independent noise, splits them into training and held-out rows, and compares the held-out error under the frozen fit with the held-out error under the leaked fit.
#
# **Say it aloud:** "Split first. Fit on the training rows. Transform everything with the stored state."
#
# **Predict first:** in noise with `d = 20` and `k = 5`, about how much squared error per row should an honest transform leave? Will the leaked figure be above or below that?

# %%
n_train, n_test, d_noise, k_noise = 30, 10, 20, 5   # <- edit me
seeds = 100                                          # <- edit me

honest, leaked = [], []
for seed in range(seeds):
    rng = np.random.default_rng(seed)
    data = rng.standard_normal((n_train + n_test, d_noise))
    train, test = data[:n_train], data[n_train:]
    honest.append(squared_error(test, *fit(train, k_noise)).mean())
    leaked.append(squared_error(test, *fit(data, k_noise)).mean())
honest, leaked = np.array(honest), np.array(leaked)
print(f"d - k = {d_noise - k_noise}")
print(f"held-out, frozen fit: mean {honest.mean():.3f}")
print(f"held-out, leaked fit: mean {leaked.mean():.3f}")
print(f"leaked below honest in {int((leaked < honest).sum())} of {seeds} seeds")

# %% [markdown]
# **What to notice.** The honest figure is a little above `d - k = 15`; the leaked figure is near 9.4. Every fixed five-dimensional subspace captures five units of variance from this isotropic population. The noisy training mean adds expected residual `15/30 = 0.5`, so the honest expectation is `15.5`; the lesson derives this using independence of the Gaussian mean and centred data. Its density argument rotates observation coordinates, then factors their joint density into independent standard normal densities. The first rotated row determines the mean; the remaining rows determine the centred table and fitted projector. Noise in the directions adds no excess expectation. The leaked figure is artificially low because held-out rows helped choose the fit. Raise `n_train` to 3000 and the two figures come together: with much data the 10 held-out rows barely move the fit.

# %% [markdown]
# ## Step 8: the unit of a feature changes the first direction
#
# The cell multiplies one feature by a factor (a change of unit), fits again, then standardizes with the fitted standard deviations and fits once more.
#
# **Say it aloud:** "Standardizing divides each centred feature by its fitted standard deviation. It changes the PCA objective."
#
# **Predict first:** if feature 1 is multiplied by 100, toward which axis does the first direction turn? After standardizing, what is the first direction of any two positively correlated features?

# %%
factor = 100.0   # <- edit me: the unit change applied to feature 1


def first_direction_and_ratio(table):
    fit(table, 1)  # check the same finite, nonempty fitting contract before using this table
    sv, Vh = np.linalg.svd(table - table.mean(axis=0), full_matrices=False)[1:]
    with np.errstate(over="ignore", invalid="ignore"):
        squares = sv**2
        total = squares.sum()
    if not np.isfinite(total):
        raise ValueError("total squared variation is not finite")
    if total == 0:
        raise ValueError("total squared variation is zero; no ratio is reported")
    return np.round(fix_sign(Vh[0]), 4), np.round(squares / total, 4)


rescaled = X * np.array([1.0, factor])
print("original units:      ", *first_direction_and_ratio(X))
print("feature 1 rescaled:  ", *first_direction_and_ratio(rescaled))
print("standardized:        ", *first_direction_and_ratio(X / X.std(axis=0, ddof=1)))
print("rescaled, then std.: ", *first_direction_and_ratio(rescaled / rescaled.std(axis=0, ddof=1)))

# %% [markdown]
# **What to notice.** After the unit change the direction is almost exactly feature 1. After standardizing it is `(0.7071, 0.7071)` both times: standardizing removes the dependence on units by answering a different question, and its explained ratio (0.8162) differs from the raw one (0.8571).

# %% [markdown]
# ## Step 9: a population, a sample, and the budget delta
#
# The cell builds the lesson's four-outcome law, computes its covariance, draws one sample, and evaluates the Hoeffding budget `delta` for your `n`, `B` and `alpha`. The plot previews Step 10: if `g > delta`, the sine bound is `min(1, delta/(g - delta))`, which is below 1 exactly when `delta < g/2`. Here the population gap is 3.
#
# **Say it aloud:** "e one equals B times the square root of two log of four d over alpha, over n. Delta equals d e two plus two d B e one."
#
# **Predict first:** with `B = 3`, `alpha = 0.05` and `n = 400`, is `delta` smaller or larger than the gap 3? By what factor does `delta` change when `n` is multiplied by 100?

# %%
n_budget, B, alpha = 400, 3.0, 0.05   # <- edit me

outcomes = np.array([[1.0, 2.0], [2.2, 0.4], [-2.2, -0.4], [-1.0, -2.0]])
Sigma = outcomes.T @ outcomes / 4          # the mean is zero, so this is the population covariance
print("population covariance:", Sigma.tolist(), " eigenvalues:", np.round(np.linalg.eigvalsh(Sigma), 6))

rng = np.random.default_rng(3)
Y = outcomes[rng.integers(0, 4, size=n_budget)]
Sigma_hat = np.cov(Y, rowvar=False, bias=True)
actual = np.linalg.norm(Sigma_hat - Sigma, 2)
e1 = B * math.sqrt(2 * math.log(4 * 2 / alpha) / n_budget)
e2 = B * B * math.sqrt(2 * math.log(4 * 2 * 2 / alpha) / n_budget)
delta = 2 * e2 + 2 * 2 * B * e1
print(f"e1 = {e1:.4f}, e2 = {e2:.4f}, delta = {delta:.4f}")
print(f"actual operator-norm error of this sample: {actual:.4f}")
show(f071._budget_by_n, B=B, alpha=alpha, trials=60)

# %% [markdown]
# **What to notice.** `delta = 8.7916`, larger than the gap, while this sample's actual error is below 0.1. The budget is valid and conservative. In the picture all three lines are parallel on logarithmic axes: each falls like `1/sqrt(n)`, so 100 times the data divides `delta` by 10.

# %% [markdown]
# ## Step 10: the angle bound and its three outcomes
#
# The cell takes a covariance error budget `delta` and a gap `g`, checks the premise `g > delta` first, and then reports a useful bound, a trivial bound, or "inapplicable".
#
# **Say it aloud:** "The sine of the angle between u and u hat is at most the minimum of one and delta over g minus delta, for g greater than delta."
#
# **Predict first:** classify `(delta, g) = (0.1, 1)`, `(0.1, 0.15)` and `(0.1, 0.1)`.

# %%
cases = [(0.1, 1.0), (0.1, 0.15), (0.1, 0.1), (0.3, 3.0)]   # <- edit me: pairs (delta, g)

for dl, g in cases:
    if g <= dl:
        print(f"delta = {dl}, g = {g}: premise g > delta fails -> inapplicable")
        continue
    ratio = dl / (g - dl)
    kind = "useful" if ratio < 1 else "trivial"
    angle = math.degrees(math.asin(min(1.0, ratio)))
    print(f"delta = {dl}, g = {g}: ratio {ratio:.4f} -> sine <= {min(1.0, ratio):.4f} ({kind}; at most {angle:.1f} degrees)")
show(f071._angle_bound_regions, g=3.0)

# %% [markdown]
# **What to notice.** Useful (1/9), trivial (ratio 2, capped at 1), inapplicable. They are three different logical outcomes. The premise is tested before the division; without that test the third case would divide by zero and a case with `g < delta` would print a negative "bound".

# %% [markdown]
# ## Step 11: resample, re-fit, draw the fan (a plot you can change)
#
# The cell draws many fresh samples from the four-outcome law with your spreads and sample size, fits PCA to each, and draws every fitted first direction as a line through the origin.
#
# **Say it aloud:** "An estimated direction is one line from a fan. The fan's width is set by the sample size and the eigengap."
#
# **Predict first:** with spreads (2, 1) and `n = 20`, roughly how many degrees is a typical fitted line from the true line? What happens to the fan if you set the spreads to (1.1, 1)? To (1, 1)?

# %%
a_spread, b_spread = 2.0, 1.0   # <- edit me: try (1.1, 1.0) and (1.0, 1.0)
n_fan = 20                      # <- edit me: rows per sample
n_lines = 80                    # <- edit me: how many samples to draw

R = np.array([[0.8, -0.6], [0.6, 0.8]])
law = np.array([[a_spread, b_spread], [a_spread, -b_spread], [-a_spread, b_spread], [-a_spread, -b_spread]]) @ R.T
u_true = np.array([0.8, 0.6])
rng = np.random.default_rng(1)
fig, ax = plt.subplots(figsize=(6.2, 6.2))
angles = []
for _ in range(n_lines):
    sample = law[rng.integers(0, 4, size=n_fan)]
    v = np.linalg.svd(sample - sample.mean(axis=0), full_matrices=False)[2][0]
    ax.plot([-3 * v[0], 3 * v[0]], [-3 * v[1], 3 * v[1]], color="#0072B2", lw=0.9, alpha=0.45)
    angles.append(math.degrees(math.acos(min(1.0, abs(float(u_true @ v))))))
ax.plot([-3.4 * u_true[0], 3.4 * u_true[0]], [-3.4 * u_true[1], 3.4 * u_true[1]], color="black", lw=2.4, linestyle="--",
        label="reference line (4, 3)/5")
ax.scatter(law[:, 0], law[:, 1], s=120, color="#E69F00", edgecolor="black", zorder=4, label="the four outcomes")
ax.set_xlim(-3.6, 3.6)
ax.set_ylim(-3.6, 3.6)
ax.set_aspect("equal")
ax.grid(True, alpha=0.3)
ax.set_xlabel("feature 0")
ax.set_ylabel("feature 1")
ax.legend(loc="upper left", fontsize=9)
ax.set_title(f"spreads ({a_spread:g}, {b_spread:g}), gap {a_spread**2 - b_spread**2:.2f}, n = {n_fan}:\n"
             f"median angle to the reference line {np.median(angles):.1f} degrees")
plt.show()
print(f"median angle {np.median(angles):.2f} degrees, 90th percentile {np.percentile(angles, 90):.2f} degrees")

# %% [markdown]
# The **90th percentile** is a threshold intended to contain about 90 percent of these measured angles at or below it; ties can include more. NumPy interpolates between adjacent sorted values by default. This is a summary of this experiment, not a population guarantee.
#
# **What to notice.** With gap 3 and 20 rows the typical line is about 7 degrees off. With spreads (1.1, 1) the fan opens to tens of degrees. With (1, 1) there is no unique population top line. The four-point square still favors fitted lines near its two diagonals, each at 45 degrees to the reference. Equal population variance in every direction does not make the fitted line uniformly oriented; see the lesson's small investigation. The next cell draws the lesson's four-panel version.

# %%
show(f071._direction_fan, n_small=20, n_large=200, lines=60, seed=1)

# %% [markdown]
# ## Try it 1
#
# Fit PCA with `k = 1` to the rows `(0, 0), (4, 1), (4, 4), (4, 7)` by hand: mean, `C^T C`, eigenvalues, first direction, explained ratio. Then run the cell.

# %%
T1 = np.array([[0, 0], [4, 1], [4, 4], [4, 7]], dtype=float)
m1 = T1.mean(axis=0)
C1 = T1 - m1
s1, V1 = np.linalg.svd(C1, full_matrices=False)[1:]
print("mean:", m1, " C^T C:", (C1.T @ C1).tolist())
print("eigenvalues of C^T C:", np.round(s1**2, 6), " of S:", np.round(s1**2 / 3, 6))
print("first direction:", np.round(fix_sign(V1[0]), 6), " (1, 2)/sqrt(5) =", np.round(np.array([1, 2]) / 5**0.5, 6))
print("explained ratio:", round(float(s1[0] ** 2 / (s1**2).sum()), 6))
assert np.allclose(s1**2, [36, 6]) and np.isclose(abs(V1[0] @ np.array([1, 2]) / 5**0.5), 1.0)

# %% [markdown]
# **Worked answer.** Mean `(3, 3)`. Centred rows `(-3, -3), (1, -2), (1, 1), (1, 4)`. `C^T C = [[12, 12], [12, 30]]`: trace 42, determinant 216, discriminant 900, eigenvalues 36 and 6 (so 12 and 2 for `S`). First row of `C^T C - 36 I` is `(-24, 12)`, giving `(1, 2)`, unit `(1, 2)/sqrt(5)`. Ratio `36/42 = 6/7`.

# %% [markdown]
# ## Try it 2
#
# With the fit of Try it 1, transform and reconstruct the held-out row `(5, 2)`. What is its score, and what does that mean?

# %%
x_new = np.array([5.0, 2.0])
score = (x_new - m1) @ V1[0]
recon = m1 + score * V1[0]
print("score:", round(abs(float(score)), 10), " reconstruction:", np.round(recon, 6),
      " squared error:", round(float(((x_new - recon) ** 2).sum()), 6))
assert abs(score) < 1e-12 and np.allclose(recon, m1)

# %% [markdown]
# **Worked answer.** Centred: `(2, -1)`. Score: `(2 - 2)/sqrt(5) = 0`. Reconstruction: the training mean `(3, 3)`. Squared error 5. The row differs from the training mean only along the discarded direction, so a transform that keeps 6/7 of the training variance keeps none of this row.

# %% [markdown]
# ## Try it 3
#
# A table of 12 rows is centred and fitted as a whole, and then its last 3 rows are called "held out". Repair the pipeline and compare the two held-out errors.

# %%
rng = np.random.default_rng(0)
data3 = rng.standard_normal((12, 3)) * np.array([5.0, 1.0, 1.0]) + np.array([100.0, 0.0, -3.0])
data3[9:] += np.array([0.0, 6.0, 0.0])
train3, test3 = data3[:9], data3[9:]
faulty = squared_error(test3, *fit(data3, 1)).mean()      # fitted before the split
repaired = squared_error(test3, *fit(train3, 1)).mean()   # split first, fit on the training rows
print("faulty held-out error:", round(float(faulty), 3), " repaired:", round(float(repaired), 3))
assert repaired > faulty

# %% [markdown]
# **Worked answer.** Faulty 19.164, repaired 36.291. The held-out rows are shifted in feature 1; the faulty fit let the mean follow them and hid about half of the shift. The large honest number is the finding.

# %% [markdown]
# ## Try it 4
#
# For `d = 2`, `B = 1`, `n = 10000`, `alpha = 0.05` and a supplied gap `g = 1`, compute `e1`, `e2`, `delta` and the angle bound. Is the bound useful?

# %%
e1_t = math.sqrt(2 * math.log(160) / 10_000)
e2_t = math.sqrt(2 * math.log(320) / 10_000)
delta_t = 2 * e2_t + 4 * e1_t
bound_t = delta_t / (1.0 - delta_t)
print(f"e1 = {e1_t:.6f}, e2 = {e2_t:.6f}, delta = {delta_t:.6f}")
print(f"g > delta: {1.0 > delta_t}; sine bound {bound_t:.6f}; at most {math.degrees(math.asin(bound_t)):.2f} degrees")
assert 0 < bound_t < 1

# %% [markdown]
# **Worked answer.** `4d/alpha = 160` and `4d^2/alpha = 320`. `e1 ≈ 0.031860`, `e2 ≈ 0.033966`, `delta = 2 e2 + 4 e1 ≈ 0.195370` (six decimal places; keep unrounded thresholds in the calculation). The premise `1 > 0.195` holds, and `delta/(1 - delta) ≈ 0.242807`, below 1: useful, at most 14.05 degrees.

# %% [markdown]
# ## Try it 5
#
# Activations with a shared offset: 300 vectors in 10 dimensions, each equal to a constant vector of length 20 plus small noise. Compute the share of squares on the first singular direction without centring and the explained ratio with centring. Explain the difference.

# %%
rng = np.random.default_rng(5)
offset = np.zeros(10)
offset[0] = 20.0
acts = offset + rng.standard_normal((300, 10))
s_raw = np.linalg.svd(acts, compute_uv=False)
s_cen = np.linalg.svd(acts - acts.mean(axis=0), compute_uv=False)
raw_share = float(s_raw[0] ** 2 / (s_raw**2).sum())
cen_share = float(s_cen[0] ** 2 / (s_cen**2).sum())
print("without centring:", round(raw_share, 4), " with centring:", round(cen_share, 4))
assert raw_share > 0.9 and cen_share < 0.2

# %% [markdown]
# **Worked answer.** Without centring the first direction is close to the offset and holds about 98 percent of the squares. The raw squared-energy ratio mixes centred spread with the mean offset; the offset dominates here. The noise population has equal variance in all 10 directions, but a finite sample need not. In this sample the centred first direction holds a little over one tenth; isotropy alone does not guarantee nearly tied sample eigenvalues. Neither number establishes a meaningful dominant population direction of variation.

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
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [lesson](../../prereq/lessons/08_deeper_linear_algebra/071_general_pca_frozen_transforms_and_bounded_model_uncertainty.md) and work its "More practice, fully worked" section on paper.
