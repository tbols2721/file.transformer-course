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
# # Notebook pq069: singular-value perturbations and uncertainty-aware rank, step by step
#
# Companion to [lesson 069](../../prereq/lessons/08_deeper_linear_algebra/069_singular_value_perturbations_and_uncertainty_aware_rank.md) of the prerequisite course. The notebook follows the lesson's order. It is a workbench: change the numbers, run the cell again, and see what moves.
#
# **What you can change**
# - the 2-by-2 matrix `A` and the perturbation `E` (singular values by hand, shifts, the bound)
# - the number of random cases and the range of shapes in the test of Weyl's inequality (plotted)
# - the near-tie that makes singular vectors swing
# - the ideal product width, the noise level and the threshold of the spectrum experiment (plotted)
# - the observed scales and the budget `delta` of the interval example
# - the matrix, the data type and the tolerance passed to `np.linalg.matrix_rank`
# - the parameter `t` of the triangular family `[[t, 1], [0, t]]`
#
# Every value you can change is marked `# <- edit me`.
#
# **Run time:** a few seconds on a laptop CPU. Pictures are written only to a temporary folder that is deleted at the end.
#
# **How to use each step.** Before each code cell: what the cell does, a **Say it aloud** line, and a **Predict first** prompt. Write your prediction on paper before you run the cell. After the cell, **What to notice** says what the output means.

# %% [markdown]
# ## Step 0: imports, and the lesson's figure script
#
# This cell loads the standard library pieces, NumPy and Matplotlib. It also loads the lesson's figure script `code/prereq_steps/figures/f069.py` by its path, so that the lesson's pictures are drawn again here by the same code.
#
# **Say it aloud:** "import numpy as n p" means "load the NumPy library and call it np".
#
# **Predict first:** this cell prints one line. What do you expect a line that reports loaded tools to contain?

# %%
import importlib.util
import math
import tempfile
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display

spec = importlib.util.spec_from_file_location("f069", Path("../../code/prereq_steps/figures/f069.py"))
f069 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f069)

TMP = tempfile.TemporaryDirectory(prefix="pq069_")     # pictures go here, nowhere else
OUT = Path(TMP.name)


def show(draw):
    """Draw one of the lesson's figures into the temporary folder and display it."""
    display(Image(filename=str(draw(plt, OUT))))


print("loaded: fractions, math, numpy, matplotlib, and the figure script f069")

# %% [markdown]
# **What to notice.** Nothing mathematical has happened yet. `show(...)` is a helper: it asks the figure script to draw one picture and then displays the picture.

# %% [markdown]
# ## Step 1: both singular values of a 2-by-2 matrix, by the hand method
#
# The cell builds the Gram matrix (the table of dot products of the columns), takes its trace and determinant, solves the quadratic for its two eigenvalues, and takes square roots. This illustrates the hand formula; it is not a reliable general numerical SVD. On `diag(1, 1e-10)`, rounding and cancellation erase the small scale and return zero.
#
# **Say it aloud:** "sigma k of A is the k-th largest stretch factor of A; its square is an eigenvalue of A transpose A".
#
# **Predict first:** for `A = [[3, 0], [4, 5]]` the Gram matrix is `[[25, 20], [20, 25]]`. What are its trace and determinant? What must the product of the two singular values be?

# %%
def singular_values_2x2(M):
    """Illustrate the Gram formula; cancellation can erase small singular values."""
    g11 = M[0][0] ** 2 + M[1][0] ** 2
    g22 = M[0][1] ** 2 + M[1][1] ** 2
    g12 = M[0][0] * M[0][1] + M[1][0] * M[1][1]
    trace = g11 + g22
    det = g11 * g22 - g12 * g12
    root = math.sqrt(max(0.0, trace * trace - 4 * det))
    return math.sqrt((trace + root) / 2), math.sqrt(max(0.0, (trace - root) / 2))


A = [[3.0, 0.0],
     [4.0, 5.0]]                    # <- edit me

s1, s2 = singular_values_2x2(A)
print("singular values by hand method:", round(s1, 6), round(s2, 6))
print("singular values from NumPy:    ", np.round(np.linalg.svd(np.array(A), compute_uv=False), 6))
print("product:", round(s1 * s2, 6), "  |det A|:", abs(A[0][0] * A[1][1] - A[0][1] * A[1][0]))

# %% [markdown]
# **What to notice.** The hand method and NumPy agree: `6.708204` and `2.236068`, which are `3√5` and `√5`. The product of the singular values equals the size of the determinant, 15. Edit `A` to `[[5, 0], [0, 2]]` and check that you get 5 and 2.

# %% [markdown]
# ## Step 2: the picture of the two singular values
#
# The cell draws the lesson's first figure: the unit circle and the ellipse that `A` makes from it.
#
# **Say it aloud:** "the operator two-norm of A is the largest length of A x over unit vectors x".
#
# **Predict first:** at which angle on the unit circle is the input that `A` stretches most? (The lesson's scan found it.)

# %%
show(f069.circle_to_ellipse)

# %% [markdown]
# **What to notice.** The longest radius of the ellipse has length `σ₁ ≈ 6.708` and comes from the input at 45°. The shortest has length `σ₂ ≈ 2.236` and comes from the input at 135°. The two inputs are perpendicular.

# %% [markdown]
# ## Step 3: a perturbation, and the shift of each singular value
#
# The cell adds an error matrix `E` to `A`, computes the singular values before and after, and compares each shift with the operator norm of `E`.
#
# **Say it aloud:** "the absolute value of sigma k of A plus E, minus sigma k of A, is at most the operator two-norm of E".
#
# **Predict first:** with `E = [[0, 0.1], [0, 0]]` the bound is 0.1. Will both singular values move by 0.1? In the same direction?

# %%
E = [[0.0, 0.1],
     [0.0, 0.0]]                    # <- edit me

B = [[A[i][j] + E[i][j] for j in range(2)] for i in range(2)]
sA = singular_values_2x2(A)
sB = singular_values_2x2(B)
bound = singular_values_2x2(E)[0]
print("A + E =", B)
print(f"operator norm of E: {bound:.6f}")
for k in range(2):
    print(f"k = {k + 1}: {sA[k]:.6f} -> {sB[k]:.6f}   shift {abs(sB[k] - sA[k]):.6f}   within bound: {abs(sB[k] - sA[k]) <= bound}")

# %% [markdown]
# **What to notice.** `σ₁` rose by `0.022695` and `σ₂` fell by `0.066967`. Neither used the whole budget of 0.1. Now edit `E` to `[[0, 0], [0, -0.1]]` with `A = [[5, 0], [0, 2]]` (edit `A` in Step 1 and run it again): the second value moves by exactly 0.1.

# %% [markdown]
# ## Step 4: Weyl's inequality on thousands of random cases
#
# The cell draws random matrices `A` and random perturbations `E` of many sizes, and records the largest shift of any singular value and the operator norm of `E`. Then it plots one against the other.
#
# **Say it aloud:** "no singular value moves by more than the size of the perturbation".
#
# **Predict first:** on a plot of shift (vertical) against norm of `E` (horizontal), where can no point be? Will most points sit on the line or below it?

# %%
TRIALS = 5000                       # <- edit me
SMALLEST_SIDE = 2                   # <- edit me: try 1 and read the note below
LARGEST_SIDE = 6                    # <- edit me

rng = np.random.default_rng(69)
bounds, shifts = [], []
for _ in range(TRIALS):
    m = int(rng.integers(SMALLEST_SIDE, LARGEST_SIDE + 1))
    n = int(rng.integers(SMALLEST_SIDE, LARGEST_SIDE + 1))
    A_rand = rng.normal(size=(m, n))
    E_rand = rng.normal(size=(m, n)) * 10.0 ** rng.uniform(-6, 0)
    before = np.linalg.svd(A_rand, compute_uv=False)
    after = np.linalg.svd(A_rand + E_rand, compute_uv=False)
    bounds.append(np.linalg.norm(E_rand, 2))
    shifts.append(np.max(np.abs(after - before)))
bounds, shifts = np.array(bounds), np.array(shifts)

print("cases:", TRIALS)
print("cases with shift > bound:", int(np.sum(shifts > bounds)))
print(f"largest shift / bound: {np.max(shifts / bounds):.6f}")

fig, ax = plt.subplots(figsize=(7.5, 5.5))
ax.loglog(bounds, shifts, ".", color="#0072B2", ms=3, alpha=0.5, label="one random case")
line = np.array([bounds.min() * 0.5, bounds.max() * 2])
ax.loglog(line, line, "--", color="#D55E00", lw=2.5, label="shift = norm of E (the bound)")
ax.set_xlabel("operator norm of E (log scale)")
ax.set_ylabel("largest singular-value shift (log scale)")
ax.set_title("Weyl's inequality: every point is on or below the dashed line")
ax.grid(True, color="#dddddd")
ax.legend()
plt.show()

# %% [markdown]
# **What to notice.** No point is above the line, and the largest ratio is below 1. Most points are well below the line: a random error rarely lines up with a singular direction. If you set `SMALLEST_SIDE = 1`, some 1-by-1 cases report a shift above the bound by about `1e-16`: for a 1-by-1 matrix the inequality holds with equality when `a` and `e` have the same sign, and floating-point rounding then tips the comparison. The theorem is exact; a computed check is not.

# %% [markdown]
# ## Step 5: the lesson's picture of the same experiment
#
# **Say it aloud:** "the ratio of the shift to the norm of E never passes one".
#
# **Predict first:** in a histogram of that ratio over 20000 cases, where is the right-hand end?

# %%
show(f069.weyl_scatter)

# %% [markdown]
# **What to notice.** The histogram ends at 1. Its bulk lies between about 0.2 and 0.7.

# %% [markdown]
# ## Step 6: singular vectors are not stable near a tie
#
# The cell perturbs a matrix whose two singular values almost tie and measures how far the first right singular vector turns.
#
# **Say it aloud:** "the values move by at most the norm of E; the vectors have no such bound".
#
# **Predict first:** the perturbation has size one millionth. By how many degrees can a singular vector turn?

# %%
GAP = 1e-6                          # <- edit me: the difference between the two singular values
SIZE = 1e-6                         # <- edit me: the size of the perturbation

A_tie = np.diag([1.0, 1.0 + GAP])
E_tie = SIZE * np.array([[0.0, 1.0], [1.0, 0.0]])
_, s_before, Vt_before = np.linalg.svd(A_tie)
_, s_after, Vt_after = np.linalg.svd(A_tie + E_tie)
cosine = abs(float(Vt_before[0] @ Vt_after[0]))
print(f"largest value shift: {np.max(np.abs(s_after - s_before)):.3e}   norm of E: {np.linalg.norm(E_tie, 2):.3e}")
print(f"angle turned by the first right singular vector: {np.degrees(np.arccos(min(1.0, cosine))):.1f} degrees")

# %% [markdown]
# **What to notice.** The values moved by less than `1e-6`. The vector turned by 31.7 degrees. Set `GAP = 1e-2` and run again: with a wide gap the same perturbation turns the vector by a tiny angle. The gap between neighbouring singular values controls sensitivity to a perturbation of a given size. Distinct positive singular directions are unique up to sign; an exact tie permits different bases within the tied subspace. The absolute dot product removes arbitrary signs and gives the smaller angle between the lines; `min(1.0, cosine)` clips a possible rounding overshoot.

# %% [markdown]
# ## Step 7: the min-max formulas on random planes
#
# The cell draws the lesson's histogram for `A = diag(5, 2, 0)`: for 5000 random planes, the largest and the smallest stretch inside the plane.
#
# **Say it aloud:** "sigma k is the minimum over subspaces of dimension n minus k plus one of the maximum stretch inside the subspace".
#
# **Predict first:** can a plane in 3-dimensional space avoid every vector that `diag(5, 2, 0)` stretches by at least 2?

# %%
show(f069.minmax_planes)

# %% [markdown]
# **What to notice.** Every "max inside the plane" is at least 2 and every "min inside the plane" is at most 2. The value `σ₂ = 2` separates the two histograms.

# %% [markdown]
# ## Step 8: the distance to the nearest matrix of rank at most r
#
# The cell truncates the SVD of a 3-by-3 matrix after `r` terms and measures the operator-norm distance to the original.
#
# **Say it aloud:** "the minimum over matrices C of rank at most r of the norm of A minus C equals sigma r plus one of A".
#
# **Predict first:** the singular values are about 4.67, 3.03, 0.99. How far is the matrix from the nearest matrix of rank at most 2?

# %%
A3 = np.array([[4.0, 0.0, 2.0],
               [1.0, 3.0, 0.0],
               [0.0, 1.0, 1.0]])    # <- edit me

U, s, Vt = np.linalg.svd(A3)
print("singular values:", np.round(s, 6))
for r in range(4):
    A_r = (U[:, :r] * s[:r]) @ Vt[:r, :]
    print(f"r = {r}: distance {np.linalg.norm(A3 - A_r, 2):.6f}   sigma_(r+1) = {s[r] if r < 3 else 0.0:.6f}")

# %% [markdown]
# **What to notice.** In every row the printed distance agrees to six decimal places with the first singular value that was dropped. The full reconstruction has a small rounding error that prints as zero. A small last singular value means a matrix of lower rank is close by.

# %% [markdown]
# ## Step 9: a spectrum, a noise floor and a threshold you can move
#
# The cell stores a rounded product through a chosen width, adds noise, and plots the singular values of the noisy matrix on a log axis with your threshold drawn. This is the plot to play with.
#
# **Say it aloud:** "r sub delta is the number of singular values of B that are strictly greater than delta".
#
# **Predict first:** at the default `WIDTH = 3`, the exact factor check below establishes ideal rank 3. The noise has entries of size about `1e-6`. How many singular values will be above `delta = 1e-3`? Above `1e-9`? What will `np.linalg.matrix_rank` say with no tolerance given?

# %%
WIDTH = 3                       # <- edit me
NOISE = 1e-6                        # <- edit me: try 1e-2, 1.0, 0.0
DELTA = 1e-3                        # <- edit me: the threshold

rng = np.random.default_rng(5)
left = rng.normal(size=(8, WIDTH))
right = rng.normal(size=(WIDTH, 6))
A_true = left @ right
noise = NOISE * rng.normal(size=(8, 6))
B_obs = A_true + noise
s_obs = np.linalg.svd(B_obs, compute_uv=False)
default_tol = s_obs.max() * max(B_obs.shape) * np.finfo(s_obs.dtype).eps

print("singular values:", ["%.2e" % v for v in s_obs])
print(f"operator norm of the noise: {np.linalg.norm(noise, 2):.2e}")
print(f"count above DELTA = {DELTA:g}: {int(np.sum(s_obs > DELTA))}")
print(f"NumPy default tol = {default_tol:.2e}; matrix_rank = {np.linalg.matrix_rank(B_obs)}")

fig, ax = plt.subplots(figsize=(7.5, 5.5))
ax.semilogy(range(1, 7), np.maximum(s_obs, 1e-18), "o-", color="#0072B2", ms=10, label="singular values of the observed matrix")
ax.axhline(DELTA, color="#D55E00", ls="--", lw=2.5, label=f"your threshold {DELTA:g}: count {int(np.sum(s_obs > DELTA))}")
ax.axhline(default_tol, color="#555555", ls=":", lw=2.5, label=f"NumPy default {default_tol:.1e}: count {int(np.sum(s_obs > default_tol))}")
ax.set_xlabel("index k (1 = largest)")
ax.set_ylabel("singular value (log scale)")
ax.set_title("The reported rank is the number of points above the line")
ax.grid(True, color="#dddddd")
ax.legend(loc="center right")
plt.show()

# %% [markdown]
# **What to notice.** Three points stand far above the other three. Any threshold inside the gap counts 3; the NumPy default, far below the noise, counts 6. Raise `NOISE` to `1.0`: the gap closes and the threshold count no longer identifies the ideal rank from a clear gap. Set `NOISE = 0.0`: the last three values drop to rounding level (about `1e-16`) and the default tolerance now counts 3.

# %% [markdown]
# ### Check the exact factor ranks and explain the product rank
#
# SymPy is a library for exact symbolic arithmetic. `Matrix` holds the fractions made from each stored factor entry. `Fraction(float(x))` keeps that binary value exactly. `rref()` returns the reduced row-echelon matrix and its pivot-column indices; counting those pivots gives the exact rank. This cell checks the factors and distinguishes their exact product from the stored product.
#
# **Say it aloud:** "The right factor reaches every vector in the middle space; the left factor collapses no independent direction there."
#
# **Predict first:** for width 3, why does a rank-3 matrix with three columns have zero-dimensional nullspace? Can rounding the product change its exact rank?

# %%
from sympy import Matrix

def exact_matrix(array):
    return Matrix([[Fraction(float(x)) for x in row] for row in array])

L, R = exact_matrix(left), exact_matrix(right)
for name, factor in [("left", L), ("right", R)]:
    reduced, pivots = factor.rref()
    print(name, "shape:", factor.shape, "pivot columns (0-based):", pivots,
          "exact rank:", len(pivots))
print("exact rank of ideal product:", (L * R).rank())
print("exact rank of stored product:", exact_matrix(A_true).rank())
print("NumPy default numerical rank of stored product:", np.linalg.matrix_rank(A_true))

# %% [markdown]
# **What to notice.** At the default width, both factors have three pivots. The left factor `L` has three columns, so rank-nullity gives `dim ker(L) = 3 - 3 = 0`. The right factor `R` has three rows and rank 3, so its image is all of `ℝ³`. Therefore `image(LR) = L(ℝ³) = image(L)`, of dimension 3. This proves exact product rank 3; the general product-rank inequality alone gives only an upper bound. The independent exact product check agrees. Converting the stored `A_true` to fractions instead gives rank 6: that conversion preserves multiplication rounding. If you edit `WIDTH`, use the new pivot counts and shapes rather than assuming rank equals width.

# %% [markdown]
# ## Step 10: the lesson's spectrum picture
#
# **Say it aloud:** "the decision changes with the threshold; the matrix does not".
#
# **Predict first:** which of the four lines in the lesson's figure counts 1?

# %%
show(f069.spectrum_threshold)

# %% [markdown]
# **What to notice.** The dotted line at 5 passes through the top group and counts 1. The ideal product has rank 3, but its stored approximation can have additional nonzero scales. A certificate relative to the ideal product must include multiplication rounding, noise, addition rounding, and a separate bound on SVD error. The dashed line at `1e-3` counts 3. The two lowest lines count 6.

# %% [markdown]
# ## Step 11: intervals for the true singular values, with exact fractions
#
# The cell computes, for each observed scale, the interval `[max(0, s - delta), s + delta]` and whether the scale is certified positive.
#
# **Say it aloud:** "a scale is certified nonzero when it is strictly greater than the budget".
#
# **Predict first:** with scales 5, 1/5, 1/1000 and budget 1/100, which intervals contain zero? What happens at budget 1/1000 exactly?

# %%
SCALES = [Fraction(5), Fraction(1, 5), Fraction(1, 1000)]     # <- edit me
BUDGET = Fraction(1, 100)                                      # <- edit me: try Fraction(1, 1000), Fraction(1, 2000)

count = 0
for s_value in SCALES:
    low, high = max(Fraction(0), s_value - BUDGET), s_value + BUDGET
    certified = s_value > BUDGET
    count += certified
    print(f"observed {str(s_value):>6}: true value in [{low}, {high}]   certified positive: {certified}")
print("certified lower bound on the rank:", count)

# %% [markdown]
# **What to notice.** Two intervals stay away from zero; the third starts at zero. The rank is at least 2; rank 3 is not excluded. At `BUDGET = Fraction(1, 1000)` the third scale equals the budget and is not counted, because the test is strict.

# %%
show(f069.intervals)

# %% [markdown]
# **What to notice (picture).** Each panel has its own scale. The bottom bar touches zero: that scale could vanish within the budget.

# %% [markdown]
# ## Step 12: NumPy's default tolerance, reproduced by hand
#
# The cell computes `S.max() * max(M, N) * eps` and counts the singular values above it, then compares with `np.linalg.matrix_rank`.
#
# **Say it aloud:** "the default tolerance is the largest singular value times the larger dimension times machine epsilon".
#
# **Predict first:** for a 3-by-2 matrix with largest singular value 5, the tolerance is `15 * 2.22e-16`. Is a second singular value of `4e-15` counted? Is `3e-15`?

# %%
SECOND = 4e-15                      # <- edit me: try 3e-15, 1e-3
TOL = None                          # <- edit me: try 1e-2 (absolute); None means the default

M_rank = np.array([[5.0, 0.0], [0.0, SECOND], [0.0, 0.0]])
S = np.linalg.svd(M_rank, compute_uv=False)
tol = S.max() * max(M_rank.shape) * np.finfo(S.dtype).eps
print("eps:", np.finfo(S.dtype).eps, "  default tol by hand:", tol)
print("count above the default tol, by hand:", int(np.sum(S > tol)))
print("np.linalg.matrix_rank:", np.linalg.matrix_rank(M_rank) if TOL is None else np.linalg.matrix_rank(M_rank, tol=TOL))

# %% [markdown]
# **What to notice.** The default tolerance is `3.33e-15`. `4e-15` is above it (rank 2) and `3e-15` is below it (rank 1). The by-hand count and the library agree. This default estimates a rounding scale for numerical rank decisions; it is not a certified bound on each singular-value error. With `SECOND = 1e-3` and `TOL = 1e-2` the library returns 1: you moved the line above the second value.

# %% [markdown]
# ## Step 13: the triangular family, unpivoted and pivoted
#
# The cell compares, for `B_t = [[t, 1], [0, t]]`, the second diagonal entry of `R` without pivoting, the same after putting the longer column first, and the true `σ₂`.
#
# **Say it aloud:** "the diagonal of R is not a list of singular values".
#
# **Predict first:** for `t = 1e-3` the unpivoted diagonal is `(t, t)`. Is `σ₂` near `t` or near `t²`?

# %%
T = 1e-3                            # <- edit me: try 0.5, 1e-6

B_t = np.array([[T, 1.0], [0.0, T]])
sigma1 = (math.sqrt(1 + 4 * T * T) + 1) / 2
sigma2 = T * T / sigma1
_, R_plain = np.linalg.qr(B_t)
_, R_pivot = np.linalg.qr(B_t[:, [1, 0]])       # the longer column first
print(f"unpivoted second diagonal: {abs(R_plain[1, 1]):.6e}")
print(f"pivoted second diagonal:   {abs(R_pivot[1, 1]):.6e}")
print(f"sigma_2 (true distance to rank 1): {sigma2:.6e}")

# %%
show(f069.qr_diagonals)

# %% [markdown]
# **What to notice.** The unpivoted diagonal is `t`; `σ₂` is close to `t²`. The pivoted diagonal is close to `σ₂` in this family. Close is not equal, and this family is not a proof for all matrices.

# %% [markdown]
# ## Try it 1
#
# By the hand method, find the singular values of `[[2, 2], [-1, 1]]`. Then add `E = [[0.03, 0.04], [0, 0]]` and check Weyl's inequality for both values.

# %%
# Worked answer 1
A1 = [[2.0, 2.0], [-1.0, 1.0]]
E1 = [[0.03, 0.04], [0.0, 0.0]]
B1 = [[A1[i][j] + E1[i][j] for j in range(2)] for i in range(2)]
before, after, size = singular_values_2x2(A1), singular_values_2x2(B1), singular_values_2x2(E1)[0]
print("before:", [round(v, 6) for v in before], "  after:", [round(v, 6) for v in after], "  norm of E:", round(size, 6))
print("shifts:", [round(abs(a - b), 6) for a, b in zip(after, before)])

# %% [markdown]
# **Answer 1.** `AᵀA = [[5, 3], [3, 5]]` has eigenvalues 8 and 2, so the singular values are `2√2 ≈ 2.828427` and `√2 ≈ 1.414214`. `‖E‖₂ = 0.05`. The shifts are `0.049509` and `0.000006`: both within 0.05, and the first uses almost all of it.

# %% [markdown]
# ## Try it 2
#
# Build a perturbation of operator norm 0.1 that moves `σ₂` of `[[3, 0], [4, 5]]` by exactly 0.1.

# %%
# Worked answer 2
A2 = np.array([[3.0, 0.0], [4.0, 5.0]])
U2, s2_values, Vt2 = np.linalg.svd(A2)
E2 = -0.1 * np.outer(U2[:, 1], Vt2[1, :])
print("norm of E:", round(float(np.linalg.norm(E2, 2)), 6))
print("sigma_2 before and after:", round(float(s2_values[1]), 6), round(float(np.linalg.svd(A2 + E2, compute_uv=False)[1]), 6))

# %% [markdown]
# **Answer 2.** In exact arithmetic, `(u₂v₂ᵀ)v₂ = u₂` and `(u₂v₂ᵀ)v₁ = 0`. Thus `E = −0.1·u₂v₂ᵀ` subtracts 0.1 from the second coefficient, which stays positive and ordered here, and leaves the first alone. The rounded output shows: `σ₂` goes from `2.236068` to `2.136068`.

# %% [markdown]
# ## Try it 3
#
# For the observed matrix `diag(4, 0.5, 0.02)`, give the certified lower bound on the rank for the budgets 0.05, 0.02 and 0.01.

# %%
# Worked answer 3
observed = [Fraction(4), Fraction(1, 2), Fraction(1, 50)]
for budget in [Fraction(1, 20), Fraction(1, 50), Fraction(1, 100)]:
    print(f"budget {budget}: certified rank at least {sum(v > budget for v in observed)}")

# %% [markdown]
# **Answer 3.** 2, 2 and 3. At budget `1/50 = 0.02` the third scale equals the budget, and the strict test does not count it.

# %% [markdown]
# ## Try it 4
#
# A product through width 4 is stored in 32-bit floats. What rank does `matrix_rank` report by default, and with `tol=1e-10`? Explain the difference.

# %%
# Worked answer 4
rng4 = np.random.default_rng(3)
left4 = rng4.normal(size=(64, 4))
right4 = rng4.normal(size=(4, 64))
W32 = (left4 @ right4).astype(np.float32)
s32 = np.linalg.svd(W32, compute_uv=False)
print(f"sigma_4 = {s32[3]:.3e}   sigma_5 = {s32[4]:.3e}")
print("default:", np.linalg.matrix_rank(W32), "  tol=1e-10:", np.linalg.matrix_rank(W32, tol=1e-10))

# %% [markdown]
# **Answer 4.** Default numerical rank: 4. With `tol=1e-10`: 64. The factor check below gives exact ranks 4 and 4. The middle space is `ℝ⁴`, so the image argument from Step 9 gives ideal product rank 4. Its stored approximation has additional scales from multiplication and float32 rounding. The fifth computed scale is about `1e-6`; the two thresholds describe different resolutions of the same stored matrix.
#
# To check exact rank 64, first convert every stored entry into a fraction. Every denominator is a power of two. Their largest value, `2³⁴`, is a multiple of them all, so `M = 2³⁴ W32` has integer entries. Compute `det(M)` by exact Gaussian elimination and display its remainder after division by `1000003`. A remainder is what is left after whole multiples are removed: `17 = 2*7 + 3`, so `17 % 7 = 3`. A nonzero remainder proves that the integer determinant is nonzero. A zero remainder alone would be inconclusive: `14 % 7 = 0`, although 14 is nonzero.
#
# **Say it aloud:** "A nonzero determinant remainder proves full rank for the integer matrix. Nonzero scaling preserves rank, so it also proves full rank for the stored array."
#
# **Predict first:** why does multiplying all columns by the same nonzero scalar preserve their dependence relations?

# %%
print("exact factor ranks:", exact_matrix(left4).rank(), exact_matrix(right4).rank())
fractions = [[Fraction(float(x)) for x in row] for row in W32]
scale = max(x.denominator for row in fractions for x in row)
scaled = [[scale * x for x in row] for row in fractions]
all_integers = all(x.denominator == 1 for row in scaled for x in row)
print("largest denominator:", scale, "equals 2**34:", scale == 2**34)
print("every scaled entry is an integer:", all_integers)
assert all_integers
M = Matrix([[x.numerator for x in row] for row in scaled])
determinant = int(M.det(method="domain-ge"))
print("integer determinant modulo 1000003:", determinant % 1000003)
print("stored array has full exact rank:", determinant != 0, "dimension:", M.rows)

# %% [markdown]
# **What to notice.** The remainder is 557722, not zero, so `det(M) != 0` and `rank(M) = 64`. Since `M c = 0` exactly when `W32 c = 0`, scaling has preserved the nullspace and the rank. Thus the stored array has exact rank 64. This check first computes the integer determinant and then its remainder; it does not require elimination with remainders or a prime divisor. It establishes a property of this stored array, not an accuracy guarantee for an SVD. The new exact-arithmetic calls are documented in the lesson's Sources, items 11–12.

# %% [markdown]
# ## Try it 5
#
# Compute the entropy-based effective rank (Roy and Vetterli) of the spectrum `1, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01` and compare it with the threshold counts at 0.1 and 0.001.

# %%
# Worked answer 5
spectrum = [1.0] + [0.01] * 7
total = sum(spectrum)
if total <= 0 or any(v < 0 for v in spectrum):
    raise ValueError("singular values must be nonnegative with a positive total")
shares = [v / total for v in spectrum]
entropy = -sum(p * math.log(p) for p in shares if p > 0)
print("effective rank:", round(math.exp(entropy), 3))
print("count above 0.1:", sum(v > 0.1 for v in spectrum), "  count above 0.001:", sum(v > 0.001 for v in spectrum))

# %% [markdown]
# **Answer 5.** This definition requires a nonnegative spectrum with positive total; the all-zero spectrum is rejected because normalization would divide by zero. The effective rank is `1.446`; the threshold counts are 1 and 8. The entropy measure is one smooth number that needs no threshold and carries no guarantee; the count answers "how many values are above this line?" and, with a justified budget, certifies a lower bound on the true rank.

# %%
TMP.cleanup()
print("temporary folder removed")
