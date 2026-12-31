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
# # Notebook pq070: bidiagonal reduction, Jacobi rotations and a numerical SVD, step by step
#
# Companion to [lesson 070](../../prereq/lessons/08_deeper_linear_algebra/070_bidiagonalization_jacobi_and_numerical_svd.md) of the prerequisite course. The notebook follows the lesson's order. It is a workbench: change the numbers, run the cell again, and see what moves.
#
# **What you can change**
# - the vector that a Householder reflector sends to the first axis
# - the matrix that is reduced to bidiagonal form
# - the vector that a Givens rotation turns onto the first axis
# - the two columns that one Jacobi rotation makes perpendicular
# - the matrix and the number of rotations in the energy trace
# - the matrix and the sweep cap of the complete Jacobi SVD
# - the size and the seed of a random matrix whose convergence is plotted
# - the wide matrix that shows the correlation barrier
# - the column scales of the accuracy experiment
#
# Every value you can change is marked `# <- edit me`.
#
# **Run time:** a few seconds on a laptop CPU. Pictures are written only to a temporary folder that is deleted at the end.
#
# **How to use each step.** Before each code cell: what the cell does, a **Say it aloud** line, and a **Predict first** prompt. Write your prediction on paper before you run the cell. After the cell, **What to notice** says what the output means.

# %% [markdown]
# ## Step 0: imports, and the lesson's figure script
#
# This cell loads the standard library pieces, NumPy, SymPy and Matplotlib. It also loads the lesson's figure script `code/prereq_steps/figures/f070.py` by its path, so that the lesson's pictures are drawn again here by the same code.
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
import sympy as sp
from IPython.display import Image, display

spec = importlib.util.spec_from_file_location("f070", Path("../../code/prereq_steps/figures/f070.py"))
f070 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f070)

TMP = tempfile.TemporaryDirectory(prefix="pq070_")     # pictures go here, nowhere else
OUT = Path(TMP.name)
np.set_printoptions(precision=4, suppress=True)


def show(draw):
    """Draw one of the lesson's figures into the temporary folder and display it."""
    display(Image(filename=str(draw(plt, OUT))))


print("loaded: fractions, math, numpy, sympy, matplotlib, and the figure script f070")

# %% [markdown]
# **What to notice.** Nothing mathematical has happened yet. `show(...)` is a helper: it asks the figure script to draw one picture and then displays the picture.

# %% [markdown]
# ## Step 1: one Householder reflector, in exact fractions
#
# The cell builds the reflector `H = I - 2 v v^T / (v^T v)` with `v = x - target`, where `target` has the length of `x`, lies on the first axis, and has the sign opposite to the first entry of `x`.
#
# **Say it aloud:** "H equals the identity minus two v v transpose over v transpose v." By meaning: "the mirror that sends x to the first axis."
#
# **Predict first:** for `x = (3, 4)` the length is 5. What is `target`? What is `v`? What will `H x` be?

# %%
x = [Fraction(3), Fraction(4)]                      # <- edit me (keep the length a whole number, e.g. (5, 12), (8, 6))

length = math.isqrt(int(sum(e * e for e in x)))
assert length * length == sum(e * e for e in x), "choose x with a whole-number length"
target = [Fraction(-length if x[0] >= 0 else length)] + [Fraction(0)] * (len(x) - 1)
v = [a - b for a, b in zip(x, target)]
vtv = sum(e * e for e in v)
H = [[(1 if i == j else 0) - 2 * v[i] * v[j] / vtv for j in range(len(x))] for i in range(len(x))]
Hx = [sum(H[i][j] * x[j] for j in range(len(x))) for i in range(len(x))]
print("target =", [str(e) for e in target], "  v =", [str(e) for e in v])
print("H =", [[str(e) for e in row] for row in H])
print("H x =", [str(e) for e in Hx])

# %% [markdown]
# **What to notice.** With `x = (3, 4)`: `target = (-5, 0)`, `v = (8, 4)`, `H = [[-3/5, -4/5], [-4/5, 3/5]]` and `H x = (-5, 0)`. Every entry after the first is zero. That is the only job of a reflector in this lesson: make zeros without changing lengths.

# %% [markdown]
# ## Step 2: the lesson's picture of the worked reduction
#
# The cell draws the six stages of the 3-by-3 hand reduction.
#
# **Say it aloud:** "H one on the left, K one on the right, H two on the left, K two on the right, H three on the left."
#
# **Predict first:** after the first left step, which entries of column 1 are zero? After the first right step, which entry of row 1 is zero?

# %%
show(f070.bidiagonal_steps)

# %% [markdown]
# **What to notice.** Hatched green cells are the zeros a step made. The third grid has a `-3` below the diagonal in column 2: a right step may disturb a column that has not had its left step yet, and never one that has.

# %% [markdown]
# ## Step 3: bidiagonalize any matrix
#
# `np.copysign(a, b)` returns the magnitude of `a` with the sign of `b`, including the sign of `+0.0` or `-0.0` (lesson Sources, item 10). The cell defines `house` (a reflector as a NumPy array) and `bidiagonalize`, then runs them on a matrix you choose. It prints `B`, compares the singular values of `A` and `B`, and tests `U_L B V_R^T = A`.
#
# **Say it aloud:** "B equals U L transpose, A, V R."
#
# **Predict first:** the default matrix is 4-by-3. How many entries of `B` can be nonzero? Will the diagonal of `B` equal the singular values?

# %%
A_bidiag = np.array([[4.0, 0.0, 2.0],
                     [1.0, 3.0, 0.0],
                     [0.0, 1.0, 1.0],
                     [2.0, 1.0, 3.0]])              # <- edit me (any shape; try a wide one such as 2-by-4)


def house(xvec):
    norm = np.linalg.norm(xvec)
    if norm == 0.0:
        return np.eye(len(xvec))
    tgt = np.zeros(len(xvec))
    tgt[0] = -np.copysign(norm, xvec[0])
    w = xvec - tgt
    return np.eye(len(xvec)) - 2.0 * np.outer(w, w) / (w @ w)


def bidiagonalize(A):
    m, n = A.shape
    B = A.astype(float).copy()
    U_L, V_R = np.eye(m), np.eye(n)
    for k in range(min(m, n)):
        Hk = np.eye(m)
        Hk[k:, k:] = house(B[k:, k])
        B = Hk @ B
        U_L = U_L @ Hk
        if k + 1 < n:
            Kk = np.eye(n)
            Kk[k + 1:, k + 1:] = house(B[k, k + 1:])
            B = B @ Kk
            V_R = V_R @ Kk
    return U_L, B, V_R


U_L, B, V_R = bidiagonalize(A_bidiag)
print("B =")
print(np.round(B, 4) + 0.0)
print("singular values of A:", np.linalg.svd(A_bidiag, compute_uv=False))
print("singular values of B:", np.linalg.svd(B, compute_uv=False))
print("U_L B V_R^T equals A to 1e-12:", bool(np.linalg.norm(A_bidiag - U_L @ B @ V_R.T) < 1e-12))
print("nonzero entries: A", int(np.count_nonzero(A_bidiag)), "  B", int(np.sum(np.abs(B) > 1e-12)))

# %% [markdown]
# **What to notice.** For the default matrix `B` has 5 nonzero entries (3 on the diagonal, 2 above it) where `A` had 9, and the fourth row of `B` is zero. The singular values of `B` and `A` agree (`5.8081, 3.0328, 1.7516`), and they are not the diagonal of `B`. Specialized bidiagonal solvers use these two diagonals. The dense Jacobi code below generally fills other entries, so reducing to `B` does not by itself save work per sweep.

# %% [markdown]
# ## Step 4: a Givens rotation zeroes one entry
#
# Here `G` names the Givens rotation; later `G = C.T @ C` names the Gram matrix of column dot products. `math.hypot(x, y)` computes the length `sqrt(x*x + y*y)` with scaling to avoid overflow in intermediate squares (lesson Sources, items 3 and 11).
#
# The cell computes `c = x/r`, `s = y/r` and applies `G = [[c, s], [-s, c]]` to the vector `(x, y)`. Then it shows the lesson's picture for `(3, 4)`.
#
# **Say it aloud:** "c is x over r, s is y over r, and r is the length."
#
# **Predict first:** for `(3, 4)`: `r`, `c`, `s`, and the angle in degrees?

# %%
gx, gy = 3.0, 4.0                                   # <- edit me

r = math.hypot(gx, gy)
c, s = gx / r, gy / r
print(f"r = {r}, c = {c:.6f}, s = {s:.6f}, angle = {math.degrees(math.atan2(gy, gx)):.4f} degrees")
print("G (x, y) =", (round(c * gx + s * gy, 12), round(-s * gx + c * gy, 12) + 0.0))
show(f070.givens_rotation)

# %% [markdown]
# **What to notice.** For `(3, 4)`: `r = 5`, `c = 0.6`, `s = 0.8`, angle `53.1301` degrees, and `G (3, 4) = (5, 0)`. In the picture both arrows end on the same circle (the length is kept) and the green one lies on the axis (the second entry is zero).

# %% [markdown]
# ## Step 5: a Jacobi rotation zeroes a dot product
#
# The cell takes two columns `a` and `b`, computes `alpha = a.a`, `beta = b.b`, `gamma = a.b`, the tangent `t` by the range-conscious formula, then `c`, `s`, and the two new columns.
#
# **Say it aloud:** "t equals sign of d, times gamma, over absolute d plus hypot of d and gamma, where d is beta minus alpha over two."
#
# **Predict first:** for `a = (3, -2.4)`, `b = (4, 1.8)` the lesson found `t = 3/4`. What are `c` and `s`? What are the lengths of the new columns?

# %%
col_a = [3.0, -2.4]                                 # <- edit me
col_b = [4.0, 1.8]                                  # <- edit me


def jacobi_cs(alpha, beta, gamma):
    """Tangent, cosine and sine of the Jacobi rotation for one pair (gamma must not be zero)."""
    d = (beta - alpha) / 2.0
    t = math.copysign(1.0, d) * gamma / (abs(d) + math.hypot(d, gamma)) if d != 0.0 else 1.0
    c = 1.0 / math.sqrt(1.0 + t * t)
    return t, c, t * c


alpha = sum(v * v for v in col_a)
beta = sum(v * v for v in col_b)
gamma = sum(u * w for u, w in zip(col_a, col_b))
t, c, s = jacobi_cs(alpha, beta, gamma)
new_a = [c * u - s * w for u, w in zip(col_a, col_b)]
new_b = [s * u + c * w for u, w in zip(col_a, col_b)]
print(f"alpha = {alpha:.4f}  beta = {beta:.4f}  gamma = {gamma:.4f}")
print(f"t = {t:.6f}  c = {c:.6f}  s = {s:.6f}  angle = {math.degrees(math.atan(t)):.4f} degrees")
print("new a =", [round(v, 10) + 0.0 for v in new_a], "  new b =", [round(v, 10) + 0.0 for v in new_b])
print("new a . new b =", round(sum(u * w for u, w in zip(new_a, new_b)), 10) + 0.0)
print("lengths:", round(math.hypot(*new_a), 10), round(math.hypot(*new_b), 10))
show(f070.jacobi_pair)

# %% [markdown]
# **What to notice.** For the default columns: `alpha = 14.76`, `beta = 19.24`, `gamma = 7.68`, `t = 0.75`, `c = 0.8`, `s = 0.6`, angle `36.8699` degrees. The new columns are `(0, -3)` and `(5, 0)`, their dot product is 0, and their lengths 3 and 5 are the singular values of the 2-by-2 matrix. Each new column is a mix of both old ones.

# %% [markdown]
# ## Step 6: many columns, largest pair first, and the energy
#
# The cell applies largest-pair Jacobi rotations to a matrix and prints, after each one, the off-diagonal energy (the sum of the squares of all dot products between different columns, each pair counted twice), the value `old energy - 2 g_pq^2`, and the proved bound.
#
# **Say it aloud:** "The next energy equals the current energy minus two g p q squared."
#
# **Predict first:** the default matrix has Gram entries `g12 = 5`, `g13 = 14`, `g23 = 4`. What is the starting energy? Which pair goes first? What is the energy after that rotation?

# %%
A_energy = np.array([[4.0, 0.0, 2.0],
                     [1.0, 3.0, 0.0],
                     [0.0, 1.0, 1.0],
                     [2.0, 1.0, 3.0]])              # <- edit me
n_rotations = 6                                     # <- edit me


def rotate_pair(C, V, p, q):
    """One Jacobi rotation on columns p, q of C (and the same on V). Does nothing if they are perpendicular."""
    alpha, beta, gamma = C[:, p] @ C[:, p], C[:, q] @ C[:, q], C[:, p] @ C[:, q]
    if gamma == 0.0:
        return
    _, c, s = jacobi_cs(alpha, beta, gamma)
    J = np.array([[c, s], [-s, c]])
    C[:, [p, q]] = C[:, [p, q]] @ J                 # right-hand side is computed from the old columns
    V[:, [p, q]] = V[:, [p, q]] @ J


def off_energy(C):
    G = C.T @ C
    k = G.shape[0]
    return float(sum(G[i, j] ** 2 for i in range(k) for j in range(k) if i != j))


C_e, V_e = A_energy.copy(), np.eye(A_energy.shape[1])
n_e = A_energy.shape[1]
factor = 1 - 2 / (n_e * (n_e - 1))
energy = start = off_energy(C_e)
print(f"k = 0  energy = {energy:.3e}")
for k in range(1, n_rotations + 1):
    G = C_e.T @ C_e
    _, p, q = max(((abs(G[i, j]), i, j) for i in range(n_e) for j in range(i + 1, n_e)), key=lambda item: item[0])
    g_pq = G[p, q]
    rotate_pair(C_e, V_e, p, q)
    new_energy = off_energy(C_e)
    print(f"k = {k}  pair ({p + 1},{q + 1})  energy = {new_energy:.3e}  old - 2 g_pq^2 = {energy - 2 * g_pq ** 2:.3e}"
          f"  bound = {factor ** k * start:.3e}")
    energy = new_energy
print("column lengths, largest first:", np.sort(np.linalg.norm(C_e, axis=0))[::-1])
print("C = A V to 1e-12:", bool(np.linalg.norm(C_e - A_energy @ V_e) < 1e-12))
show(f070.energy_decay)

# %% [markdown]
# **What to notice.** Starting energy `2 (25 + 196 + 16) = 474`; the first pair is `(1,3)`; the energy after it is `474 - 2 * 196 = 82`. On each rotation line (`k >= 1`), "energy" equals "old - 2 g_pq^2" to the printed precision and is below "bound". At `k = 0` the energy and bound are equal, as the plotted markers show. After six rotations the energy is about `5e-24` while the bound is still about `41.6`: the theorem is safe and pessimistic. The invariant `C = A V` holds throughout.

# %% [markdown]
# ## Step 7: the complete one-sided Jacobi SVD, by sweeps, against NumPy
#
# The cell defines `jacobi_svd(A, cap)`: cyclic sweeps until the largest normalized correlation between two columns is at most `1e-12` or the cap is reached. It returns candidate `U`, column-length estimates, `V`, a flag, and the off-diagonal norm after each sweep. It requires finite positive computed column norms throughout and rejects zero or nonfinite norms; it does not implement zero-mode completion or range recovery. Then it compares with `np.linalg.svd`.
#
# **Say it aloud:** "Normalize the columns to get U, their lengths are sigma, and sort all three together."
#
# **Predict first:** with the default cap of 10, will the flag be `True`? Change the cap to 1 afterwards: which printed check fails, reconstruction or orthogonality of `U`?

# %%
A_svd = np.array([[4.0, 0.0, 2.0],
                  [1.0, 3.0, 0.0],
                  [0.0, 1.0, 1.0],
                  [2.0, 1.0, 3.0]])                 # <- edit me (rows >= columns, no zero column)
cap = 10                                            # <- edit me (try 0, 1, 2)


def max_correlation(C):
    norms = np.linalg.norm(C, axis=0)
    if not np.all(np.isfinite(norms)) or np.any(norms == 0.0):
        raise ValueError("Zero or nonfinite column norm: completion or range handling required")
    Z = C / norms
    G = Z.T @ Z
    return float(np.max(np.abs(G - np.diag(np.diag(G)))))


def jacobi_svd(A, cap, tol=1e-12):
    C, V = A.astype(float).copy(), np.eye(A.shape[1])
    n = A.shape[1]
    history = [math.sqrt(off_energy(C))]
    sweeps, passed = 0, max_correlation(C) <= tol
    while not passed and sweeps < cap:
        for p in range(n - 1):
            for q in range(p + 1, n):
                rotate_pair(C, V, p, q)
        sweeps += 1
        history.append(math.sqrt(off_energy(C)))
        passed = max_correlation(C) <= tol
    norms = np.linalg.norm(C, axis=0)
    order = np.argsort(-norms)
    return (C / norms)[:, order], norms[order], V[:, order], passed, history


U, sigma, V, passed, history = jacobi_svd(A_svd, cap)
print("converged:", passed, "  sweeps:", len(history) - 1)
print("Jacobi values:", np.round(sigma, 10))
print("NumPy values: ", np.round(np.linalg.svd(A_svd, compute_uv=False), 10))
print("reconstruction error below 1e-12:", bool(np.linalg.norm(A_svd - (U * sigma) @ V.T) < 1e-12))
u_defect = np.linalg.norm(U.T @ U - np.eye(U.shape[1]))
print("||U^T U - I|| =", f"{u_defect:.1e}" if u_defect > 1e-12 else "below 1e-12")

# %% [markdown]
# **What to notice.** With cap 10 the run converges in 3 sweeps and the values `5.8081, 3.0328, 1.7516` match NumPy. With cap 1 the reconstruction check still passes, the flag is `False`, the values are off in the third digit, and `||U^T U - I||` is about `8.3e-02`. Reconstruction does not detect an unfinished run; the flag and the `U` defect do.

# %% [markdown]
# ## Step 8: a plot you can change: convergence on a random matrix
#
# The cell builds a random matrix of the size you choose, runs `jacobi_svd`, and plots the off-diagonal norm after each sweep on a logarithmic axis.
#
# **Say it aloud:** "Off-diagonal norm against the number of sweeps, on a log scale."
#
# **Predict first:** the 4-by-3 example needed 3 sweeps. Will a 30-by-12 matrix need 3, about 6, or about 30? Will the curve be a straight line on the log axis, or bend downward?

# %%
rows, cols = 30, 12                                 # <- edit me (rows >= cols)
seed = 0                                            # <- edit me

A_rand = np.random.default_rng(seed).normal(size=(rows, cols))
_, sigma_r, _, passed_r, history_r = jacobi_svd(A_rand, cap=40)
print("converged:", passed_r, "  sweeps:", len(history_r) - 1)
print("off-diagonal norm after each sweep:", [f"{h:.1e}" if h > 1e-12 else "<1e-12" for h in history_r])
print("largest difference from NumPy below 1e-10:",
      bool(np.max(np.abs(sigma_r - np.linalg.svd(A_rand, compute_uv=False))) < 1e-10))

fig, ax = plt.subplots(figsize=(8, 4.8))
ax.semilogy(range(len(history_r)), [max(h, 1e-16) for h in history_r], "o-", color="#0072B2", lw=2, ms=8)
ax.set_xlabel("number of complete sweeps")
ax.set_ylabel("off-diagonal norm (log scale)")
ax.set_title(f"One-sided Jacobi on a random {rows}-by-{cols} matrix (seed {seed})")
ax.grid(True, which="major", color="#dddddd")
plt.show()

# %% [markdown]
# **What to notice.** With the default 30-by-12 matrix and seed 0 the run converges in 6 sweeps, not 30. The off-diagonal norm goes `72, 36, 9.1, 1.3, 0.14, 1.3e-04, 6.2e-12`: the first sweeps each remove less than one factor of ten, the last ones remove three and then seven. On the log axis the curve bends downward; a fixed factor per sweep would be a straight line. This is a measurement on one random matrix, not a theorem.

# %% [markdown]
# ## Step 9: a zero column, and the three shapes
#
# The default matrix has exact rank 2: column 3 is the sum of columns 1 and 2; a zero combination `a(1,2,1) + b(2,4,0)` forces `a = 0` from coordinate 3 and then `b = 0` from coordinate 1. This lower bound is needed as well as the column dependence. The cell runs Jacobi on this matrix with three columns, shows that one column of `C` shrinks to rounding level, and then prints the shapes of the full, thin and compact factors that NumPy gives for a 2-by-3 matrix of rank 1.
#
# **Say it aloud:** "A zero column cannot be normalized; its direction in V is sent to zero by A."
#
# **Predict first:** the third column of the default matrix is the sum of the first two. How many columns of `C` will have length above `1e-12`? For a 2-by-3 matrix, what are the shapes of the thin `U` and `Vt`?

# %%
A_def = np.array([[1.0, 2.0, 3.0],
                  [2.0, 4.0, 6.0],
                  [1.0, 0.0, 1.0]])                 # <- edit me

C_d, V_d = A_def.copy(), np.eye(3)
for _ in range(20):
    for p in range(2):
        for q in range(p + 1, 3):
            rotate_pair(C_d, V_d, p, q)
lengths = np.linalg.norm(C_d, axis=0)
print("column lengths of C:", [f"{v:.6f}" if v > 1e-12 else "below 1e-12" for v in lengths])
print("NumPy singular values:", np.round(np.linalg.svd(A_def, compute_uv=False), 6))
short = int(np.argmin(lengths))
direction = V_d[:, short] / V_d[np.argmax(np.abs(V_d[:, short])), short]
print("input direction of the shortest column:", np.round(direction, 6), "  A times it:", np.round(A_def @ direction, 10) + 0.0)

A_shape = np.array([[2.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
Uf, sf, Vtf = np.linalg.svd(A_shape)
Ut, st, Vtt = np.linalg.svd(A_shape, full_matrices=False)
print("full:", Uf.shape, sf.shape, Vtf.shape, "  thin:", Ut.shape, st.shape, Vtt.shape, "  compact: (2, 1) (1,) (1, 3)")

# %% [markdown]
# **What to notice.** Two columns of `C` have lengths `8.435449` and `0.918264`, the singular values; the third is below `1e-12`. The matching column of `V`, rescaled, is `(-1, -1, 1)` up to sign, and `A` times it is zero: it says "minus column 1 minus column 2 plus column 3 is zero". For the 2-by-3 matrix the full shapes are `(2, 2), (2,), (3, 3)` and the thin shapes `(2, 2), (2,), (2, 3)`.

# %% [markdown]
# ## Step 10: a wide matrix and the correlation barrier
#
# The cell runs sweeps on a wide matrix and prints the largest normalized correlation after each, then does the same on the transpose. Then it shows the lesson's picture of the barrier.
#
# **Say it aloud:** "Three nonzero columns in a plane: some pair has absolute cosine at least one half."
#
# **Predict first:** will the largest normalized correlation of the wide run go to 0? Will it for the transpose?

# %%
A_wide = np.array([[1.0, 2.0, 3.0],
                   [4.0, 5.0, 7.0]])                # <- edit me (more columns than rows)

for name, M in [("wide", A_wide), ("transpose", A_wide.T)]:
    C_w, V_w = M.copy(), np.eye(M.shape[1])
    for sweep in range(1, 4):
        for p in range(M.shape[1] - 1):
            for q in range(p + 1, M.shape[1]):
                rotate_pair(C_w, V_w, p, q)
        corr = max_correlation(C_w)
        print(f"{name:9s} sweep {sweep}: largest normalized correlation",
              f"{corr:.3f}" if corr > 1e-12 else "below 1e-12")
m_w, n_w = A_wide.shape
print("barrier sqrt((n-m)/(m(n-1))) =", round(math.sqrt((n_w - m_w) / (m_w * (n_w - 1))), 4))
show(f070.wide_barrier)

# %% [markdown]
# **What to notice.** On the wide matrix the correlation stays at `0.999` to `1.000`, above the barrier `0.5`: one column shrinks toward zero but keeps a direction, so a correlation test never passes. On the transpose the correlation is below `1e-12` after one sweep. For a wide matrix, factor the transpose and exchange the roles of `U` and `V`.

# %% [markdown]
# ## Step 11: the accuracy experiment
#
# The cell multiplies the columns of a fixed 4-by-3 matrix by the scales you choose, computes a 40-digit reference with SymPy, and prints the relative error of `np.linalg.svd` and of a Jacobi routine with a relative stopping test. The helper returns column-length estimates, the sweep count, a final convergence flag and the maximum normalized correlation. Check the flag before interpreting the estimates, including when the cap is exhausted. The final check normalizes nonzero columns separately; actual zero columns contribute zero scales. These ordinary dot products and norms are intended for the displayed moderate inputs, not every floating-point range.
#
# **Say it aloud:** "Relative error: the absolute error divided by the true value."
#
# **Predict first:** with scales `(1e-14, 1e-7, 1)`, which method keeps the two small singular values to near machine precision?

# %%
scales = [1e-14, 1e-7, 1.0]                         # <- edit me (try [1.0, 1e-7, 1e-14])


def jacobi_values_relative(A, max_sweeps=60):
    """Return column-length estimates, sweeps, a final convergence flag and correlation."""
    C = A.astype(float).copy()
    n = C.shape[1]
    sweeps_done = 0
    for _ in range(max_sweeps):
        rotated = False
        for p in range(n - 1):
            for q in range(p + 1, n):
                alpha, beta, gamma = C[:, p] @ C[:, p], C[:, q] @ C[:, q], C[:, p] @ C[:, q]
                if abs(gamma) <= 1e-15 * math.sqrt(alpha * beta):
                    continue
                rotated = True
                _, c, s = jacobi_cs(alpha, beta, gamma)
                C[:, [p, q]] = C[:, [p, q]] @ np.array([[c, s], [-s, c]])
        sweeps_done += 1
        if not rotated:
            break
    norms = np.linalg.norm(C, axis=0)
    if not np.all(np.isfinite(norms)):
        raise ValueError("Nonfinite column norm: range handling required")
    Z = C / np.where(norms > 0, norms, 1.0)  # values only: actual zero columns stay zero
    G = Z.T @ Z
    worst = float(np.max(np.abs(G - np.diag(np.diag(G)))))
    return np.sort(norms)[::-1], sweeps_done, worst <= 1e-15, worst


def reference_values(A):
    M = sp.Matrix([[sp.Rational(Fraction(float(v))) for v in row] for row in A.tolist()])
    lam = sp.symbols("lam")
    roots = sp.Poly((M.T * M - lam * sp.eye(M.shape[1])).det(), lam).nroots(n=40, maxsteps=200)
    return sorted((sp.sqrt(sp.re(root)) for root in roots), reverse=True)


A_acc = np.array([[1.0, 1, 1], [1, 2, 3], [1, 3, 6], [1, 4, 10]]) * np.array(scales)
exact = reference_values(A_acc)
from_numpy = np.linalg.svd(A_acc, compute_uv=False)
from_jacobi, sweeps_acc, converged_acc, worst_acc = jacobi_values_relative(A_acc)
print("converged:", converged_acc, "  sweeps:", sweeps_acc, "  final correlation <= 1e-15:", worst_acc <= 1e-15)
if not converged_acc:
    raise RuntimeError("Jacobi stopped with unfinished column-length estimates")
for k in range(3):
    e_n = float(abs(sp.Float(float(from_numpy[k]), 40) - exact[k]) / exact[k])
    e_j = float(abs(sp.Float(float(from_jacobi[k]), 40) - exact[k]) / exact[k])
    print(f"sigma_{k + 1} = {float(exact[k]):.6g}   numpy relative error:",
          f"{e_n:.0e}" if e_n >= 1e-15 else "below 1e-15",
          "  Jacobi relative error:", f"{e_j:.0e}" if e_j >= 1e-15 else "below 1e-15")

# %% [markdown]
# **What to notice.** With scales `(1e-14, 1e-7, 1)` NumPy's relative error is about `9e-09` and `1e-08` for the two small singular values and below `1e-15` for the largest; Jacobi is below `1e-15` for all three. With the scales in the opposite order both methods are below `1e-15` everywhere. The first result agrees with what the LAPACK Jacobi routine's documentation says about Jacobi's relative accuracy; the second shows that the standard routine does not always lose the small values. Two matrices are not a law.

# %% [markdown]
# ## Try it 1
#
# Find by hand the Givens rotation that turns `(-3, 4)` onto the first axis: `r`, `c`, `s`. Then check.

# %%
# Worked answer 1
x1, y1 = -3.0, 4.0
r1 = math.hypot(x1, y1)
c1, s1 = x1 / r1, y1 / r1
print("r =", r1, " c =", c1, " s =", s1)
print("G (x, y) =", (round(c1 * x1 + s1 * y1, 12), round(-s1 * x1 + c1 * y1, 12) + 0.0))

# %% [markdown]
# **Answer 1.** `r = 5`, `c = -3/5 = -0.6`, `s = 4/5 = 0.8`, and `G (-3, 4) = (5, 0)`. A negative `c` is fine: the rotation angle is `atan2(4, -3)`, more than a quarter turn.

# %% [markdown]
# ## Try it 2
#
# One Jacobi rotation on the columns of `[[1, 1], [1, 0]]`, that is `a = (1, 1)`, `b = (1, 0)`. Compute `alpha`, `beta`, `gamma`, `d`, `t` by hand, then the singular values.

# %%
# Worked answer 2
a2, b2 = [1.0, 1.0], [1.0, 0.0]
al2, be2, ga2 = 2.0, 1.0, 1.0
t2, c2, s2 = jacobi_cs(al2, be2, ga2)
na2 = [c2 * u - s2 * w for u, w in zip(a2, b2)]
nb2 = [s2 * u + c2 * w for u, w in zip(a2, b2)]
print(f"t = {t2:.6f}  c = {c2:.6f}  s = {s2:.6f}")
print("lengths of the new columns:", round(math.hypot(*na2), 6), round(math.hypot(*nb2), 6))
print("NumPy:", np.round(np.linalg.svd(np.array([[1.0, 1.0], [1.0, 0.0]]), compute_uv=False), 6))

# %% [markdown]
# **Answer 2.** `alpha = 2`, `beta = 1`, `gamma = 1`, `d = (1 - 2)/2 = -0.5`, `hypot(d, gamma) = sqrt(1.25) ≈ 1.118034`, `t = -1/(0.5 + sqrt(1.25)) ≈ -0.618034` (six decimal places). The new column lengths are `1.618034` and `0.618034`: the golden ratio and its reciprocal. NumPy agrees.

# %% [markdown]
# ## Try it 3
#
# Bidiagonalize the 3-by-2 matrix `[[1, 2], [3, 4], [5, 6]]` with the function from Step 3. Predict the positions of the nonzero entries of `B` and check that the singular values are unchanged.

# %%
# Worked answer 3
A3 = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
U3, B3, V3 = bidiagonalize(A3)
print(np.round(B3, 4) + 0.0)
print("singular values of A:", np.round(np.linalg.svd(A3, compute_uv=False), 6))
print("singular values of B:", np.round(np.linalg.svd(B3, compute_uv=False), 6))
print("U B V^T equals A to 1e-12:", bool(np.linalg.norm(A3 - U3 @ B3 @ V3.T) < 1e-12))

# %% [markdown]
# **Answer 3.** `B` is 3-by-2 with nonzero entries only at positions (1,1), (1,2) and (2,2): `-5.9161`, `7.4374`, `-0.8281`; the third row is zero. The singular values `9.5255` and `0.5143` are the same for `A` and `B`, and `U B V^T` gives `A` back.

# %% [markdown]
# ## Try it 4
#
# Run `jacobi_svd` on the 4-by-3 matrix of Step 7 with `cap=2`. Predict the flag. Then report the reconstruction check and `||U^T U - I||`.

# %%
# Worked answer 4
U4, s4, V4, passed4, hist4 = jacobi_svd(A_svd, cap=2)
print("converged:", passed4, "  values:", np.round(s4, 10))
print("reconstruction error below 1e-12:", bool(np.linalg.norm(A_svd - (U4 * s4) @ V4.T) < 1e-12))
print(f"||U^T U - I|| = {np.linalg.norm(U4.T @ U4 - np.eye(3)):.1e}")

# %% [markdown]
# **Answer 4.** The flag is `False`: the run in Step 7 needed 3 sweeps. The reconstruction check passes anyway. `||U^T U - I||` is `4.9e-06`, far above rounding level, and the printed values already agree with the converged ones to the four decimals shown. So a cap of 2 gives values that look finished; only the flag and the `U` defect say that the stopping test did not pass.

# %% [markdown]
# ## Try it 5
#
# Five unit vectors in three dimensions (`m = 3`, `n = 5`). Compute the barrier. Then search 20000 random sets of five unit vectors for the smallest "largest absolute cosine".

# %%
# Worked answer 5
m5, n5 = 3, 5
print("barrier:", round(math.sqrt((n5 - m5) / (m5 * (n5 - 1))), 4))
rng5 = np.random.default_rng(5)
best5 = 1.0
for _ in range(20000):
    Z5 = rng5.normal(size=(m5, n5))
    Z5 /= np.linalg.norm(Z5, axis=0)
    G5 = np.abs(Z5.T @ Z5 - np.eye(n5))
    best5 = min(best5, float(G5.max()))
print("smallest value found:", round(best5, 3))

# %% [markdown]
# **Answer 5.** The barrier is `sqrt(2/12) ≈ 0.4082` (four decimal places). The smallest value found in 20000 random sets is `0.544`. Every set is above the barrier, as the inequality requires; the search did not come close to it, and a random search cannot tell you whether the barrier is attained.

# %%
TMP.cleanup()
print("temporary folder removed")
