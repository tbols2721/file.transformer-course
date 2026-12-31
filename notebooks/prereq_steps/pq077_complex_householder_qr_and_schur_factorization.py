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
# # Notebook pq077: complex Householder QR and the Schur factorization, step by step
#
# Companion to [lesson 077](../../prereq/lessons/08_deeper_linear_algebra/077_complex_householder_qr_and_schur_factorization.md) of the prerequisite course. The notebook follows the lesson's order. It is a workbench: change the numbers, run the cell again, and see what moves.
#
# **What you can change**
# - the real vector of the mirror picture
# - the complex vector to reflect, in the hand calculation and in the complex-plane picture
# - the matrix factored by QR, and whether the accumulator is built in the right order
# - the 2 by 2 matrix and the eigenvalue taken first in the hand Schur factorization
# - the coupling `K` of the Schur-vector picture
# - the matrix `W = [[r, K], [0, r]]` whose powers are plotted
#
# Every value you can change is marked `# <- edit me`.
#
# **Run time:** a few seconds on a laptop CPU. Only the standard library, NumPy, SymPy and Matplotlib are used. Pictures are written only to a temporary folder that is deleted at the end.
#
# **How to use each step.** Before each code cell: what the cell does, a **Say it aloud** line, and a **Predict first** prompt. Write your prediction on paper before you run the cell. After the cell, **What to notice** says what the output means.

# %% [markdown]
# ## Step 0: imports, and the lesson's figure script
#
# This cell loads NumPy, SymPy and Matplotlib. It also loads the lesson's figure script `code/prereq_steps/figures/f077.py` by its path, so that the lesson's pictures are drawn again here by the same code, with your numbers. The script also holds the lesson's `reflector` function and the Schur program from the existence proof, and the notebook uses both.
#
# **Say it aloud:** "import numpy as np" means "load NumPy and call it n p".
#
# **Predict first:** this cell prints one line. What will it say?

# %%
import importlib.util
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from IPython.display import Image, display

spec = importlib.util.spec_from_file_location("f077", Path("../../code/prereq_steps/figures/f077.py"))
f077 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f077)

TMP = tempfile.TemporaryDirectory(prefix="pq077_")     # pictures go here, nowhere else
OUT = Path(TMP.name)
np.set_printoptions(precision=6, suppress=True)


def show(draw, **settings):
    """Draw one of the lesson's figures into the temporary folder, with your settings, and display it."""
    display(Image(filename=str(draw(plt, OUT, **settings))))


def adjoint(M):
    """The conjugate transpose M*."""
    return np.asarray(M).conj().T


print("ready: NumPy", np.__version__.split(".")[0] + ".x,", "SymPy and Matplotlib loaded; figure script f077 loaded")

# %% [markdown]
# **What to notice.** One line that says "ready". Nothing was written outside a temporary folder. `adjoint(M)` is the notebook's name for `M*`: transpose and conjugate.

# %% [markdown]
# ## Step 1: a real reflector is a mirror
#
# The cell builds the reflector for a real vector with two entries and draws it: the vector, its image on the first axis, the vector `v` that joins them, and the mirror line.
#
# **Say it aloud:** "H x equals alpha e one": H sends x to a vector whose only nonzero entry is the first.
#
# **Predict first:** for `x = (3, 4)`: what is `alpha`? What is `v`? Then change `x` to `(−3, 4)` and predict again before running.

# %%
x_real = (3.0, 4.0)                                    # <- edit me: any real vector with two entries, not (0, 0)

H, alpha, v = f077.reflector(np, x_real)
print("alpha =", alpha.real, "   v =", v.real, "   H x =", (H @ np.array(x_real)).real.round(12) + 0.0)
print("H =")
print(H.real)
show(f077.real_reflector, x=x_real)

# %% [markdown]
# **What to notice.** For `(3, 4)`: `alpha = −5`, `v = (8, 4)`, `Hx = (−5, 0)`. The image is on the circle of radius 5 (same length) and on the horizontal axis (second entry zero). The dashed mirror line meets `v` at a right angle. With `(−3, 4)` the target moves to `+5`: always the side opposite to the leading entry.

# %% [markdown]
# ## Step 2: the complex reflector, every number of the hand calculation
#
# The cell repeats the lesson's hand steps for a complex vector with Python's own complex numbers: length, phase, target, `v`, the two inner products, and `Hx` without forming `H`.
#
# **Say it aloud:** "alpha equals minus p times rho": the target has the length of the whole vector and the phase opposite to the leading entry.
#
# **Predict first:** for `x = (4i, 3)`: `rho`, `p`, `alpha`, `v`, `v*v`, `v*x`. All six are whole numbers or whole multiples of `i`.

# %%
x = [4j, 3 + 0j]                                       # <- edit me: a complex vector; 4j is Python's spelling of 4i

rho = sum(abs(entry) ** 2 for entry in x) ** 0.5
p = x[0] / abs(x[0]) if x[0] != 0 else 1.0
alpha = -p * rho
v = [x[0] - alpha] + list(x[1:])
v_star_v = sum(entry.conjugate() * entry for entry in v)
v_star_x = sum(a.conjugate() * b for a, b in zip(v, x))
factor = 2 * v_star_x / v_star_v
Hx = [a - b * factor for a, b in zip(x, v)]
print("rho =", rho, "  p =", p, "  alpha =", alpha)
print("v =", v)
print("v*v =", v_star_v, "  v*x =", v_star_x, "  2 (v*x)/(v*v) =", factor)
print("H x =", Hx)
print("without conjugates, 'v.v' =", sum(entry * entry for entry in v))

# %% [markdown]
# **What to notice.** `rho = 5`, `p = i`, `alpha = −5i`, `v = (9i, 3)`, `v*v = 90`, `v*x = 45`, so the factor is 1 and `Hx = x − v = (−5i, 0)`. The last line leaves the conjugates out and prints `−72`: a negative "squared length". That is the transpose mistake.

# %% [markdown]
# ## Step 3: the matrix H, exactly, and its three properties
#
# The cell builds `H = I − 2vv*/(v*v)` with SymPy, which keeps `i` and fractions exact, and tests Hermitian, not symmetric, and `H·H = I`.
#
# **Say it aloud:** "H equals its adjoint" is "H is Hermitian". "H times H equals the identity" is "H is its own inverse".
#
# **Predict first:** which entries of `H` are real? Which two are conjugates of each other?

# %%
xs = sp.Matrix([4 * sp.I, 3])                          # <- edit me: use sp.I for i

rho_s = sp.sqrt((xs.H * xs)[0])
p_s = xs[0] / sp.Abs(xs[0]) if xs[0] != 0 else sp.Integer(1)
vs = xs - (-p_s * rho_s) * sp.eye(len(xs))[:, 0]
Hs = (sp.eye(len(xs)) - 2 * vs * vs.H / (vs.H * vs)[0]).applyfunc(sp.simplify)
print("H =", Hs.tolist())
print("H x =", list((Hs * xs).applyfunc(sp.simplify)))
print("Hermitian (H* == H):", Hs.H == Hs, "   symmetric (H^T == H):", Hs.T == Hs,
      "   H H == I:", (Hs * Hs).applyfunc(sp.simplify) == sp.eye(len(xs)))

# %% [markdown]
# **What to notice.** `H = [[−4/5, −3i/5], [3i/5, 4/5]]`. The diagonal is real; the two off-diagonal entries are conjugates. Hermitian: yes. Symmetric: no. Its own inverse: yes.

# %% [markdown]
# ## Step 4: where the target sits in the complex plane
#
# The cell draws, for two vectors, the leading entry `x_1`, its phase `p`, the target `alpha` and `v_1 = x_1 − alpha`.
#
# **Say it aloud:** "the target is on the ray opposite to x one, at distance rho".
#
# **Predict first:** for the second vector, `(3 + 4i, 12)`: what is `rho`? On which line through zero do all four markers lie?

# %%
vectors = ((4j, 3), (3 + 4j, 12))                      # <- edit me: one or more vectors with a nonzero leading entry

show(f077.complex_phase, vectors=vectors)

# %% [markdown]
# **What to notice.** `rho = sqrt(25 + 144) = 13`. All four markers lie on the line through zero and `3 + 4i`. The red square (the target) is on the far side of zero from the blue circle (`x_1`); the green triangle (`v_1`) is at distance `|x_1| + rho = 18`: two moduli added, nothing subtracted.

# %% [markdown]
# ## Step 5: QR, one reflector at a time
#
# The cell runs the lesson's Householder QR on a matrix you choose, prints the matrix after each stage, and checks the three diagnostics. The switch `right_order` lets you build the accumulator the wrong way round.
#
# **Say it aloud:** "A accumulates on the left, Q accumulates on the right."
#
# **Predict first:** for the 3 by 2 matrix below: the modulus of the first diagonal entry of `R` (it is the length of column 1). Then set `right_order = False`: which of the two checks will fail, reconstruction or orthogonality?

# %%
A_qr = np.array([[4j, 1],
                 [3, 1j],
                 [0, 2]])                              # <- edit me: any complex or real matrix
right_order = True                                     # <- edit me: False builds Q in the wrong order

R = A_qr.astype(complex)
m, n = R.shape
Q = np.eye(m, dtype=complex)
for j in range(min(m, n)):
    H_hat = np.eye(m, dtype=complex)
    H_hat[j:, j:] = f077.reflector(np, R[j:, j])[0]    # diag(I, H_j)
    R = H_hat @ R                                      # on the left
    Q = Q @ H_hat if right_order else H_hat @ Q        # on the right (or, wrongly, on the left)
    print(f"after stage {j + 1}, moduli of the entries:")
    print(np.abs(R).round(6))
print("A = Q R:", np.allclose(Q @ R, A_qr), "   Q* Q = I:", np.allclose(adjoint(Q) @ Q, np.eye(m)))
print("diagonal of R:", np.diag(R).round(6) + 0.0)
show(f077.qr_staircase, matrix=A_qr.tolist())

# %% [markdown]
# **What to notice.** After stage 1 the first column is `(5, 0, 0)` in modulus: 5 is the length of `(4i, 3, 0)`. After stage 2 the second column is zero below the diagonal. The diagonal of `R` is complex: `−5i` and `−2.441311i`. With `right_order = False`, `Q*Q = I` still prints `True` and `A = QR` prints `False`: a wrongly ordered product of unitary matrices is still unitary, so only reconstruction catches the error.

# %% [markdown]
# ## Step 6: rephase Q and R together, and compare with NumPy
#
# The cell makes the diagonal of `R` real and nonnegative by multiplying each row of `R` by a conjugate phase and the matching column of `Q` by the phase. It does the same to NumPy's own QR and compares. Our QR uses Hermitian reflectors. NumPy's LAPACK routine uses complex unitary transformations that need not be Hermitian, applies their adjoints during elimination, and chooses real targets. The lesson's snippet 077-25 shows the difference on the scalar `i`.
#
# **Say it aloud:** "Q prime equals Q D, R prime equals D star R".
#
# **Predict first:** before rephasing, will our diagonal equal NumPy's? After rephasing both?

# %%
def rephase(Q, R):
    k = min(R.shape)
    d = np.ones(Q.shape[1], dtype=complex)
    for j in range(k):
        if R[j, j] != 0:
            d[j] = R[j, j] / abs(R[j, j])
    return Q * d, d.conj()[:R.shape[0], None] * R      # Q D and D* R


k = min(A_qr.shape)
Q_thin, R_thin = Q[:, :k], R[:k, :]
Q_ours, R_ours = rephase(Q_thin, R_thin)
Q_np, R_np = np.linalg.qr(A_qr, mode="reduced")
Q_np2, R_np2 = rephase(Q_np, R_np)
print("our diagonal:    ", np.diag(R_thin).round(6) + 0.0)
print("NumPy's diagonal:", np.diag(R_np).round(6) + 0.0)
print("after rephasing: R equal:", np.allclose(R_ours, R_np2), "  Q equal:", np.allclose(Q_ours, Q_np2),
      "  product still A:", np.allclose(Q_ours @ R_ours, A_qr))
print("changing only R:", np.allclose(Q_thin @ R_ours, A_qr))

# %% [markdown]
# **What to notice.** `Q` has shape `(m, ell)`, `R` has shape `(ell, n)` and `d` has shape `(ell,)`. Broadcasting matches `d` to the columns of `Q`; `d.conj()[:R.shape[0], None]` has shape `(ell, 1)` and scales the rows of `R`. (Run step 5 with `right_order = True` first.) The two diagonals differ by phases: ours is `(−5i, −2.441311i)`, NumPy's is `(−5, 2.441311)`. After the same rephasing, both `R` and `Q` agree. Changing only `R` prints `False`: the phase must go into `Q` as well.

# %% [markdown]
# ## Step 7: a 2 by 2 Schur factorization by hand
#
# The cell takes a real 2 by 2 matrix with real eigenvalues, picks one eigenvalue, finds its eigenvector, completes it to an orthonormal basis, and computes `T = Qᵀ A Q`.
#
# **Say it aloud:** "Q star A Q equals T": A, written in the coordinates given by the columns of Q, is upper triangular.
#
# **Predict first:** for `A = [[4, −1], [2, 1]]` with the eigenvalue 3 first: the diagonal of `T`, and the entry above it. Then set `take = 1` and predict again.

# %%
A2 = sp.Matrix([[4, -1],
                [2, 1]])                               # <- edit me: a real 2 by 2 matrix with real eigenvalues
take = 0                                               # <- edit me: 0 takes the larger eigenvalue first, 1 the smaller

values = sorted(A2.eigenvals().keys(), reverse=True)
if len(values) == 1:
    values = values * 2
lam = values[take]
null = (A2 - lam * sp.eye(2)).nullspace()[0]
q1 = null / null.norm()
q2 = sp.Matrix([-q1[1], q1[0]])
Q2 = q1.row_join(q2)
T2 = sp.simplify(Q2.T * A2 * Q2)
print("eigenvalue taken first:", lam, "   eigenvector:", list(null))
print("Q =", Q2.tolist())
print("T =", T2.tolist())
print("Q^T Q == I:", sp.simplify(Q2.T * Q2) == sp.eye(2), "   Q T Q^T == A:", sp.simplify(Q2 * T2 * Q2.T) == A2)
print("sum of squared entries: A", sum(e ** 2 for e in A2), "  T", sp.simplify(sum(e ** 2 for e in T2)))
print("residual of the second Schur vector, A q2 - t22 q2:", list(sp.simplify(A2 * q2 - T2[1, 1] * q2)))

# %% [markdown]
# **What to notice.** With 3 first: `T = [[3, −3], [0, 2]]`. With 2 first: `T = [[2, −3], [0, 3]]` (the sign of the coupling depends on the sign SymPy gives the eigenvector). The diagonal holds the eigenvalues in the order chosen; the sum of squared entries is 22 for both `A` and `T`. The last line is not zero: the second column of `Q` is not an eigenvector, and its residual is the coupling times `q_1`.

# %% [markdown]
# ## Step 8: the existence proof as a program, on any matrix
#
# The cell calls the lesson's induction program (one eigenvector, a unitary completion by a reflector, then the smaller block) on a real 4 by 4 matrix with eigenvalues `3`, `1 ± 2i`, `−1`, and draws the patterns.
#
# **Say it aloud:** "unitarily similar to upper triangular".
#
# **Predict first:** how many entries of `T` are below the diagonal, and what must each be? What must the diagonal contain?

# %%
A4, hidden, _ = f077.hidden_block_example(np)
Q4, T4 = f077.schur_by_induction(np, A4)               # <- edit me: replace A4 by any square matrix of yours

print("largest modulus below the diagonal of T is below 1e-10:", bool(np.abs(np.tril(T4, -1)).max() < 1e-10))
print("Q* Q = I:", np.allclose(adjoint(Q4) @ Q4, np.eye(4)), "   Q T Q* = A:", np.allclose(Q4 @ T4 @ adjoint(Q4), A4))
print("diagonal of T:", np.diag(T4).round(6) + 0.0)
print("trace of A:", round(float(np.trace(A4)), 6), "   sum of the diagonal:", np.trace(T4).round(6) + 0.0)
total = np.linalg.norm(A4) ** 2
diagonal_part = float(np.sum(np.abs(np.diag(T4)) ** 2))
print("squared Frobenius norm:", round(float(total), 6), "= diagonal part", round(diagonal_part, 6),
      "+ coupling part", round(float(np.linalg.norm(np.triu(T4, 1)) ** 2), 6))
show(f077.schur_patterns)

# %% [markdown]
# **What to notice.** Six entries lie below the diagonal and all are zero to rounding. The diagonal is `3, 1+2i, 1−2i, −1`; it adds to the trace, 4. The squared Frobenius norm splits into `9 + 5 + 5 + 1 = 20` from the eigenvalues and the rest from the coupling above the diagonal. In the picture, the second grid is a real Schur form: one cell below the diagonal is not zero, inside the 2 by 2 block of the conjugate pair.

# %% [markdown]
# ## Step 9: Schur vectors against eigenvectors
#
# The cell draws, for `T = [[1, K], [0, 2]]`, the two Schur vectors and the eigenvector for the eigenvalue 2, for the couplings you list.
#
# **Say it aloud:** "the first j Schur vectors span an invariant subspace"; only the first is promised to be an eigenvector.
#
# **Predict first:** for `K = 1`, the angle between the two eigenvectors. For `K = 3`?

# %%
couplings = (0.0, 1.0, 3.0)                            # <- edit me: three couplings K, each zero or positive

for K in couplings:
    T = np.array([[1.0, K], [0.0, 2.0]])
    e2 = np.array([0.0, 1.0])
    eigvec = np.array([K, 1.0])
    print(f"K = {K:g}: residual of e2 = {np.linalg.norm(T @ e2 - 2 * e2):g}   "
          f"residual of (K, 1) = {np.linalg.norm(T @ eigvec - 2 * eigvec):g}   "
          f"angle between eigenvectors = {np.degrees(np.arctan2(1.0, K)):.2f} degrees")
show(f077.schur_vs_eigen, couplings=couplings)

# %% [markdown]
# **What to notice.** For eigenvalue 2, solve `(1 − 2)c_1 + K c_2 = 0`. Taking `c_2 = 1` gives `c_1 = K`, hence `(K, 1)`. For a repeated diagonal value the equation is instead `K c_2 = 0`: if `K ≠ 0`, only the first eigenline remains; if `K = 0`, every nonzero vector is an eigenvector. In the first case the repeated eigenvalue is defective: its algebraic multiplicity is 2, but its eigenspace has dimension 1. The residual of the Schur vector `e_2` equals `K`. The vector `(K, 1)` has residual 0: it is the eigenvector. The angle is 90° at `K = 0`, 45° at `K = 1`, 18.43° at `K = 3`. The blue arrows (Schur vectors) never move.

# %% [markdown]
# ## Step 10: same eigenvalues, different growth (a plot you can change)
#
# The cell plots the 2-norm of `W^k` for `W = [[r, K], [0, r]]` and several couplings.
#
# **Say it aloud:** "the eigenvalues give the long-run rate; the coupling gives the hump before it".
#
# Here `N = [[0, K], [0, 0]]` is nilpotent: some positive integer power is zero, in this case `N² = 0`. Since `W = rI + N`, for `k ≥ 1` the commuting binomial sum `Σ_(j=0)^k binom(k,j) r^(k−j) N^j` keeps only `j = 0, 1`. Thus `W^k = r^k I + k r^(k−1) N`; every term with `j ≥ 2` contains `N² = 0`. At `k = 0`, `W^0 = I`. The restriction `0 < r < 1` below ensures eventual decay. At the boundary `r = 1`, the same formula gives `I + kN`: bounded when `K = 0`, unbounded when `K ≠ 0`, despite identical eigenvalues.
#
# **Predict first:** with `r = 0.9`: at which `k` is `k·r^(k−1)` largest? About how large is the peak for `K = 5`? Then try `r = 0.5` and `r = 0.99`.

# %%
radius = 0.9                                           # <- edit me: both eigenvalues of W; keep it between 0 and 1
couplings_W = (0.0, 1.0, 5.0)                          # <- edit me: up to four couplings K
steps = 120                                            # <- edit me

for K in couplings_W:
    W = np.array([[radius, K], [0.0, radius]])
    power, norms = np.eye(2), []
    for _ in range(steps):
        power = power @ W
        norms.append(np.linalg.norm(power, 2))
    print(f"K = {K:g}: peak {max(norms):.4f} at k = {int(np.argmax(norms)) + 1}; value at the last step {norms[-1]:.2e}")
show(f077.transient_growth, couplings=couplings_W, radius=radius, steps=steps)

# %% [markdown]
# **What to notice.** The printed peaks cover `k = 1, …, steps`; changing `steps` can truncate a later peak. For `r = 0.9` the peak is at `k = 9` for the displayed nonzero couplings, of size 19.38 for `K = 5` and 3.91 for `K = 1`; for `K = 0` there is no hump. For nonzero `K`, the curved tails approach the slope of the `K = 0` straight line but keep separating from it: their norms approach `|K|k r^(k−1)` in ratio. The logarithm includes an extra `log(k)` term. For the displayed nonzero couplings, `r = 0.99` moves the hump to `k = 99`; `r = 0.5` puts it near the first step.
#
# To certify a global peak, put `a = r^k`, `b = |K|k r^(k−1)`. The lesson derives `||W^k||₂ = (sqrt(b² + 4a²) + b)/2`, which increases with both nonnegative arguments. For `0 < r < 1`, `a` decreases at every step and `b` stops increasing once `k ≥ r/(1 − r)`. Include that point in the scan and compare its largest value with `||W^0||₂ = 1`. For the default `r = 0.9`, the decreasing tail starts at `k = 9`, so the displayed scan covers it. The initial value 1 beats every positive-time norm when `K = 0`.

# %% [markdown]
# ## Try it 1
#
# Build the reflector for `x = (12, 5i)` by hand, then check: `rho`, `alpha`, `v`, `H`.

# %%
x1 = sp.Matrix([12, 5 * sp.I])
rho1 = sp.sqrt((x1.H * x1)[0])
alpha1 = -(x1[0] / sp.Abs(x1[0])) * rho1
v1 = x1 - alpha1 * sp.Matrix([1, 0])
H1 = sp.eye(2) - 2 * v1 * v1.H / (v1.H * v1)[0]
print("rho =", rho1, "  alpha =", alpha1, "  v =", list(v1), "  v*v =", (v1.H * v1)[0])
print("H =", H1.tolist(), "  H x =", list(H1 * x1))

# %% [markdown]
# **Worked answer.** `x*x = 144 + 25 = 169`, so `rho = 13`. The leading entry 12 is real and positive, so `p = 1` and `alpha = −13`. `v = (25, 5i)`, `v*v = 625 + 25 = 650`. `H = [[−12/13, 5i/13], [−5i/13, 12/13]]` and `Hx = (−13, 0)`.

# %% [markdown]
# ## Try it 2
#
# For `v = (1, i)`, compute `v*v` and `vᵀv`. Then build `H` and apply it to `v` and to `(i, 1)`.

# %%
v2 = np.array([1, 1j])
print("v*v =", np.vdot(v2, v2), "   v^T v =", v2 @ v2)
H2 = np.eye(2) - 2 * np.outer(v2, v2.conj()) / np.vdot(v2, v2)
print("H =")
print(H2)
print("H v =", H2 @ v2, "   H (i, 1) =", H2 @ np.array([1j, 1]))

# %% [markdown]
# **Worked answer.** `v*v = 1 + (−i)(i) = 2`; `vᵀv = 1 + i² = 0`. A formula with `vᵀv` in the denominator divides by zero for this nonzero vector. With the right denominator, `H = [[0, i], [−i, 0]]`; `Hv = −v = (−1, −i)`; and `(i, 1)` is perpendicular to `v` (`v*(i, 1) = i − i = 0`), so `H` leaves it unchanged. This is exercise 5 of the lesson.

# %% [markdown]
# ## Try it 3
#
# Factor `A = [[3i, 4i], [4, −3]]` (the lesson's worked matrix) with the loop of step 5, rephase, and compare `Q'` with `A/5`.

# %%
A3 = np.array([[3j, 4j], [4, -3]])
R3, Q3 = A3.astype(complex), np.eye(2, dtype=complex)
for j in range(2):
    H_hat = np.eye(2, dtype=complex)
    H_hat[j:, j:] = f077.reflector(np, R3[j:, j])[0]
    R3, Q3 = H_hat @ R3, Q3 @ H_hat
print("R =")
print(R3.round(12) + 0.0)
Q3p, R3p = rephase(Q3, R3)
print("rephased R =")
print(R3p.round(12) + 0.0)
print("rephased Q equals A/5:", np.allclose(Q3p, A3 / 5))

# %% [markdown]
# **Worked answer.** The columns of `A` are perpendicular and have length 5, so `R = diag(−5i, 5)` with nothing above the diagonal. Rephasing with `D = diag(−i, 1)` gives `R' = 5I` and `Q' = A/5`. For a matrix with orthogonal columns, QR only normalises the columns.

# %% [markdown]
# ## Try it 4
#
# Find a Schur factorization of `M = [[1, 4], [1, 1]]` by hand with the eigenvalue 3 first. Check trace, determinant and the sum of squared entries.

# %%
M4 = sp.Matrix([[1, 4], [1, 1]])
q1_4 = sp.Matrix([2, 1]) / sp.sqrt(5)
q2_4 = sp.Matrix([-1, 2]) / sp.sqrt(5)
Q_4 = q1_4.row_join(q2_4)
T_4 = sp.simplify(Q_4.T * M4 * Q_4)
print("T =", T_4.tolist(), "   Q T Q^T == M:", sp.simplify(Q_4 * T_4 * Q_4.T) == M4)
print("trace:", M4.trace(), T_4.trace(), "  determinant:", M4.det(), T_4.det(),
      "  squared entries:", sum(e ** 2 for e in M4), sum(e ** 2 for e in T_4))

# %% [markdown]
# **Worked answer.** `t² − 2t − 3 = (t − 3)(t + 1)`. For 3: `(M − 3I)x = 0` gives `x = (2, 1)`. `q_1 = (2, 1)/sqrt(5)`, `q_2 = (−1, 2)/sqrt(5)`. `M q_2 = (7, 1)/sqrt(5)`, so `t_12 = 15/5 = 3` and `t_22 = −5/5 = −1`. `T = [[3, 3], [0, −1]]`. Trace 2, determinant −3, squared entries 19, for both.

# %% [markdown]
# ## Try it 5
#
# The real block `G = [[1, 4], [−1, 1]]` sits on the diagonal of a real Schur form. Find its eigenvalues from trace and determinant, decide whether it is normal, and find the modulus of the coupling in its complex Schur form.

# %%
G = np.array([[1.0, 4.0], [-1.0, 1.0]])
a = np.trace(G) / 2
b = np.sqrt(np.linalg.det(G) - a ** 2)
print(f"eigenvalues from trace and determinant: {a:g} +- {b:g} i")
print("normal:", np.allclose(G.T @ G, G @ G.T))
Qg, Tg = f077.schur_by_induction(np, G)
print("moduli of the complex Schur form:")
print(np.abs(Tg).round(6))
print("2-norm of G:", round(float(np.linalg.norm(G, 2)), 6), "   modulus of each eigenvalue:", round(float(np.hypot(a, b)), 6))

# %% [markdown]
# **Worked answer.** Trace 2 gives `a = 1`; determinant 5 gives `b = sqrt(5 − 1) = 2`: eigenvalues `1 ± 2i`, modulus `sqrt(5) ≈ 2.236`. `GᵀG = [[2, 3], [3, 17]]` and `GGᵀ = [[17, 3], [3, 2]]`: not normal. Squared entries 19, eigenvalue part `5 + 5 = 10`, so the coupling has modulus `sqrt(9) = 3`. The 2-norm of `G` is 4.193, well above 2.236: one application can stretch a vector by more than the eigenvalues suggest.

# %% [markdown]
# ## Clean up
#
# The last cell deletes the temporary folder with the pictures.
#
# **Say it aloud:** "clean up the temporary directory".
#
# **Predict first:** what does it print?

# %%
TMP.cleanup()
print("temporary folder removed")

# %% [markdown]
# **What to notice.** Nothing this notebook wrote is left on disk. To go further, return to the lesson's "More practice, fully worked" section: problems 3, 5 and 6 are about code.
