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
# # Prereq 075 workbench: complex inner products, Hermitian/unitary/normal matrices, and eigenpair residuals
#
# Companion to [lesson 075](../../prereq/lessons/08_deeper_linear_algebra/075_complex_inner_products_normal_spectra_and_eigenpair_residuals.md). The notebook follows the lesson's order. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the vector whose length is computed, the two vectors of the projection, the matrix that is tested for the three classes, the mixing angle and phase, the claimed eigenpair, the number of random trials, and `K` in the non-normal example. Change one value, predict the new output, run again.
#
# **Run time:** a few seconds. The only files written are pictures inside a temporary folder that is removed at the end.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the tools. `numpy` is the array library; `cmath` is the standard library's complex mathematics. The lesson's figures are drawn by `code/prereq_steps/figures/f075.py`; the cell loads that file by its path so the notebook draws the same pictures from your numbers.
#
# **Say it aloud:** "A dot conj dot T" is how the adjoint, A star, is written in NumPy.
#
# **Predict first:** the lesson shows six figures. How many figure functions will the cell find?

# %%
import cmath
import importlib.util
import math
import shutil
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f075.py"
spec = importlib.util.spec_from_file_location("f075", script)
f075 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f075)

TMP = Path(tempfile.mkdtemp(prefix="pq075_"))
FIGURES = ["_conjugate_length", "_spectra_classes", "_residual_vs_angle", "_bound_scatter", "_pseudospectra",
           "_rayleigh_slopes"]


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__.strip("_") + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


def adjoint(A):
    """The conjugate transpose A*."""
    return np.asarray(A).conj().T


def residual(A, value, vector):
    """|A v - value v| / |v| for a claimed eigenpair. The zero vector is refused."""
    vector = np.asarray(vector, dtype=complex)
    length = np.linalg.norm(vector)
    if length == 0:
        raise ValueError("the zero vector cannot be an eigenvector")
    return float(np.linalg.norm(np.asarray(A) @ vector - value * vector) / length)


print([name.strip("_") for name in FIGURES if hasattr(f075, name)])

# %% [markdown]
# **What to notice.** Six figure functions. `adjoint` and `residual` are the two helpers the later steps use; read their bodies now. Nothing was drawn yet.

# %% [markdown]
# ## Step 1: the length of a complex vector, wrongly and rightly
#
# The cell adds up the entries of a vector twice: once as `u_j * u_j` (no conjugate) and once as `conj(u_j) * u_j`. Then it draws both sums.
#
# **Say it aloud:** "The squared two-norm of u is u star u: the sum of u-j-bar times u-j."
#
# **Predict first:** for `u = (1, i)`, what does each sum give? Which one can be a squared length?

# %%
u = [1, 1j]        # <- edit me: any list of complex numbers, for example [3, 4j] or [1 + 1j, 2, -1j]
z = 3 + 4j         # <- edit me: one complex number for the left panel

wrong = sum(complex(e) * complex(e) for e in u)
right = sum(complex(e).conjugate() * complex(e) for e in u)
print("without the conjugate:", wrong)
print("with the conjugate:   ", right, " -> length", round(math.sqrt(right.real), 6))
print("np.dot  :", np.dot(np.array(u), np.array(u)))
print("np.vdot :", np.vdot(np.array(u), np.array(u)), "  np.linalg.norm:", round(float(np.linalg.norm(u)), 6))
show(f075._conjugate_length, z=z, u=u)

# %% [markdown]
# **What to notice.** Without the conjugate the sum is `0`: the squares `1` and `-1` cancel. With the conjugate it is `2`, and the length is `1.414214`. `np.dot` makes the error; `np.vdot` and `np.linalg.norm` do not. Try `u = [3, 4j]`: the wrong sum is `-7`, the right one `25`.

# %% [markdown]
# ## Step 2: inner product, projection, and phase
#
# The cell computes the inner product of two vectors in both orders, projects `v` on `u`, checks that the remainder is orthogonal to `u`, and then projects `u` on its own line with and without the conjugate.
#
# **Say it aloud:** "c equals the inner product of u and v over the inner product of u with itself. The remainder v minus c u is orthogonal to u."
#
# **Predict first:** for `u = (1, i)` and `v = (2, 0)`: what is `c`? What does the projection without the conjugate do to `u` itself?

# %%
u_vec = np.array([1, 1j])     # <- edit me
v_vec = np.array([2, 0j])     # <- edit me

print("<u, v> =", np.vdot(u_vec, v_vec), "   <v, u> =", np.vdot(v_vec, u_vec))
c = np.vdot(u_vec, v_vec) / np.vdot(u_vec, u_vec)
w = v_vec - c * u_vec
print("c =", c, "  projection:", c * u_vec, "  remainder:", w)
print("<u, remainder> =", np.round(np.vdot(u_vec, w), 12))
print("Cauchy-Schwarz:", round(abs(np.vdot(u_vec, v_vec)), 6), "<=", round(float(np.linalg.norm(u_vec) * np.linalg.norm(v_vec)), 6))
q = u_vec / np.linalg.norm(u_vec)
print("u projected on its own line, with conjugate:   ", np.round(q * np.vdot(q, u_vec), 12))
print("u projected on its own line, without conjugate:", np.round(q * np.dot(q, u_vec), 12))
gamma = cmath.exp(0.7j)
print("projector unchanged by the phase e^{0.7i}:", bool(np.allclose(np.outer(gamma * q, (gamma * q).conj()), np.outer(q, q.conj()))))

# %% [markdown]
# **What to notice.** `<u, v>` and `<v, u>` are conjugates of each other. `c = 1`, the remainder `(1, -i)` is orthogonal to `u`. With the conjugate, `u` projected on its own line is `u`; without it, the result is the zero vector. Multiplying `q` by a phase leaves the projector `q q*` unchanged.

# %% [markdown]
# ## Step 3: the adjoint moves a matrix across the inner product
#
# The cell forms `A*`, and compares `<Ax, y>` with `<x, A*y>` and with `<x, A^T y>`.
#
# **Say it aloud:** "The inner product of A x with y equals the inner product of x with A star y."
#
# **Predict first:** for the lesson's `A`, `x`, `y` the first two numbers are `6 - 6i`. Will the third agree?

# %%
A3 = np.array([[1, 1j], [2, 3 - 1j]])   # <- edit me
x3 = np.array([1, 1j])                  # <- edit me
y3 = np.array([1j, 2])                  # <- edit me

print("A* =\n", adjoint(A3))
print("<Ax, y>    =", np.vdot(A3 @ x3, y3))
print("<x, A* y>  =", np.vdot(x3, adjoint(A3) @ y3))
print("<x, A^T y> =", np.vdot(x3, A3.T @ y3))

# %% [markdown]
# **What to notice.** The first two agree (`6 - 6i`); the transpose gives `2 - 4i`. Make `A3` real and all three agree: for real matrices the adjoint is the transpose, which is why the error hides.

# %% [markdown]
# ## Step 4: Hermitian, unitary, normal: three tests and a plot you can change
#
# The cell runs the three tests on your matrix, computes its eigenvalues, and draws them in the complex plane with the real axis and the unit circle.
#
# **Say it aloud:** "Hermitian: A equals A star. Unitary: A star A equals the identity. Normal: A star A equals A A star."
#
# **Predict first:** for `H = [[2, i], [-i, 2]]`: which tests pass, and where are the eigenvalues? Then predict for `[[2, i], [i, 2]]`, for `[[0, -1], [1, 0]]` and for `[[0, 5], [0, 0]]`.

# %%
M = np.array([[2, 1j], [-1j, 2]])   # <- edit me: try [[2, 1j], [1j, 2]], [[0, -1], [1, 0]], [[0, 5], [0, 0]]

M = np.asarray(M, dtype=complex)
tests = {
    "Hermitian (A = A*)": np.allclose(M, adjoint(M)),
    "unitary (A* A = I)": np.allclose(adjoint(M) @ M, np.eye(len(M))),
    "normal (A* A = A A*)": np.allclose(adjoint(M) @ M, M @ adjoint(M)),
}
for name, passed in tests.items():
    print(f"{name:22s} {bool(passed)}")
eigenvalues, eigenvectors = np.linalg.eig(M)
print("eigenvalues:", np.round(eigenvalues, 6) + 0.0)
print("|<v1, v2>| for the two computed eigenvectors:", round(abs(np.vdot(eigenvectors[:, 0], eigenvectors[:, 1])), 6))

fig, ax = plt.subplots(figsize=(5.8, 5.8))
circle = np.linspace(0, 2 * np.pi, 400)
ax.plot(np.cos(circle), np.sin(circle), color="#777777", linestyle=":", label="unit circle (unitary)")
ax.axhline(0, color="black", lw=1.6, label="real axis (Hermitian)")
ax.axvline(0, color="black", lw=0.6)
ax.scatter(eigenvalues.real, eigenvalues.imag, s=160, color="#0072B2", marker="D", edgecolor="black", zorder=4, label="eigenvalues")
limit = max(2.0, float(np.abs(eigenvalues).max()) + 1.0)
ax.set_xlim(-limit, limit)
ax.set_ylim(-limit, limit)
ax.set_aspect("equal")
ax.grid(True, alpha=0.3)
ax.set_xlabel("real part")
ax.set_ylabel("imaginary part")
ax.legend(loc="upper left", fontsize=9)
ax.set_title("eigenvalues of your matrix in the complex plane")
plt.show()

# %% [markdown]
# **What to notice.** `H` is Hermitian and normal; its eigenvalues 1 and 3 are on the real axis and its eigenvectors are orthogonal (`0.0`). `[[2, i], [i, 2]]` is symmetric but not Hermitian: normal only, eigenvalues `2 ± i`. The rotation `[[0, -1], [1, 0]]` is unitary: eigenvalues `± i` on the circle. `[[0, 5], [0, 0]]` passes no test, and its two computed eigenvectors are nearly the same line (the printed modulus is 1.0). The next cell shows the lesson's figure of the three classes.

# %%
show(f075._spectra_classes)

# %% [markdown]
# ## Step 5: turn the dial between two eigenvectors
#
# The cell builds `x = cos(theta) q1 + e^{i beta} sin(theta) q2` for the Hermitian `H`, computes the Rayleigh value `x*Hx` and the residual, and marks your angle on the lesson's figure.
#
# **Say it aloud:** "rho equals x star H x. The residual is the norm of H x minus rho x."
#
# **Predict first:** at 45 degrees, what are `rho` and the residual? Does changing `beta` change either?

# %%
theta_degrees = 45.0   # <- edit me: 0 to 90
beta = 0.0             # <- edit me: any phase angle in radians

H = np.array([[2, 1j], [-1j, 2]])
q1 = np.array([1, 1j]) / np.sqrt(2)
q2 = np.array([1j, 1]) / np.sqrt(2)
t = math.radians(theta_degrees)
x5 = math.cos(t) * q1 + cmath.exp(1j * beta) * math.sin(t) * q2
rho5 = np.vdot(x5, H @ x5).real
print("x =", np.round(x5, 4), "  |x| =", round(float(np.linalg.norm(x5)), 6))
print("rho = x*Hx =", round(float(rho5), 6), "   formula 1 + 2 sin^2:", round(1 + 2 * math.sin(t) ** 2, 6))
print("residual   =", round(residual(H, rho5, x5), 6), "   formula sin(2 theta):", round(math.sin(2 * t), 6))
print("distance from rho to the nearest eigenvalue:", round(min(abs(rho5 - 1), abs(rho5 - 3)), 6))
show(f075._residual_vs_angle, mark_degrees=theta_degrees)

# %% [markdown]
# **What to notice.** At 45 degrees `rho = 2` and the residual is 1, the largest it gets. The phase `beta` changes the vector and none of the printed quantities. Try 5 degrees: the residual is `0.1736` and the distance to the eigenvalue only `0.0152`; the eigenvalue estimate is far better than the residual suggests.

# %% [markdown]
# ## Step 6: test a claimed eigenpair and build its repair matrix
#
# The cell computes the residual of a claimed pair, builds `E0 = -r x*/|x|^2`, and checks the exact-arithmetic repair identities numerically. The displayed zeros are rounded diagnostics, not exact-equality certificates.
#
# **Say it aloud:** "In exact arithmetic, E zero is minus r x star divided by the squared norm of x. Its norm is the residual norm divided by the norm of x."
#
# **Predict first:** for `A = diag(1, 3)`, `x = (3/5, 4i/5)`, `rho = 1`: what is the residual? Is `E0` Hermitian?

# %%
A6 = np.diag([1.0, 3.0]).astype(complex)   # <- edit me
x6 = np.array([3 / 5, 4j / 5])             # <- edit me: any nonzero vector
rho6 = 1.0                                 # <- edit me: any complex number

r6 = A6 @ x6 - rho6 * x6
E0 = -np.outer(r6, x6.conj()) / np.vdot(x6, x6).real
print("normalized residual:", round(residual(A6, rho6, x6), 6))
print("E0 =\n", np.round(E0, 6))
print("operator norm of E0:", round(float(np.linalg.norm(E0, 2)), 6), "  Frobenius norm:", round(float(np.linalg.norm(E0)), 6))
print("residual of the pair for A + E0:", round(residual(A6 + E0, rho6, x6), 12))
print("E0 Hermitian:", bool(np.allclose(E0, adjoint(E0))))
print("eigenvalues of A + E0:", np.round(np.linalg.eigvals(A6 + E0), 6) + 0.0)

# %% [markdown]
# **What to notice.** The residual is `1.6`, and both norms of `E0` are `1.6`. For `A + E0` the computed residual rounds to 0, and `rho = 1` is among its eigenvalues. `E0` is not Hermitian: the smallest repair does not keep the structure of `A`. Try `x6 = np.array([3, 4j])`: the normalized residual and `E0` do not change.

# %% [markdown]
# ## Step 7: the normal bound, attacked with random trials
#
# The cell builds random normal matrices `Q diag(lambda) Q*` with known eigenvalues, random claimed pairs, and counts how often the distance to the spectrum exceeds the residual.
#
# **Say it aloud:** "For a normal matrix, the distance from rho to the spectrum is at most the norm of r over the norm of x."
#
# **Predict first:** how many violations in 5000 trials?

# %%
trials = 5000   # <- edit me

rng = np.random.default_rng(2)
violations, closest = 0, np.inf
for _ in range(trials):
    n = int(rng.integers(2, 6))
    Qr = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))[0]
    lam = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    An = Qr @ np.diag(lam) @ adjoint(Qr)
    xn = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    rho_n = rng.standard_normal() + 1j * rng.standard_normal()
    res, dist = residual(An, rho_n, xn), float(np.abs(lam - rho_n).min())
    violations += dist > res + 1e-12
    closest = min(closest, res - dist)
print("trials:", trials, " violations:", int(violations), f" smallest (residual - distance): {closest:.6f}")
show(f075._bound_scatter, trials=400)

# %% [markdown]
# **What to notice.** No violations in these sampled inputs. Finite random trials need not detect an incorrect constant; `A = I`, `rho = 0`, `x = e1` attains distance = residual = 1 and rules out any coefficient below 1. In the picture every blue dot is on or under the diagonal. The red crosses are the non-normal matrix of Step 9: they are above the line, where a normal matrix cannot be.

# %% [markdown]
# ## Step 8: the eigenvector needs a gap
#
# For `A = diag(1, gap + 1)` and a vector at a chosen angle from the first eigenvector, the cell compares the true outside part (the sine of the angle) with the bound residual over separation.
#
# **Say it aloud:** "The norm of the part of x outside S is at most the norm of r over sep."
#
# **Predict first:** with angle 20 degrees and `rho = 1`: if the gap shrinks from 2 to 0.02, what happens to the residual, and what happens to the bound?

# %%
angle_degrees = 20.0   # <- edit me
gap = 2.0              # <- edit me: try 0.02

A8 = np.diag([1.0, 1.0 + gap]).astype(complex)
a8 = math.radians(angle_degrees)
x8 = np.array([math.cos(a8), 1j * math.sin(a8)])
res8 = residual(A8, 1.0, x8)
print(f"residual {res8:.6f}   separation {gap:.6f}   bound residual/sep {res8 / gap:.6f}   true outside part {math.sin(a8):.6f}")

# %% [markdown]
# **What to notice.** With gap 2: residual `0.684040`, bound `0.342020`, equal to the true outside part. With gap 0.02 the vector is as wrong as before (outside part `0.342020`), and the residual has dropped to `0.006840`. A small residual next to a small gap does not mean an accurate vector.

# %% [markdown]
# ## Step 9: a matrix that is not normal
#
# The cell builds `A_K = [[0, K], [0, 0]]`, the claimed value 1 and the vector `(K, 1)/sqrt(K^2 + 1)`, and prints the residual, the true distance to the spectrum, and the eigenvalues after the repair. Then it draws the regions where small residuals are possible.
#
# Why the smallest singular value gives the minimum residual, also for complex input: put `B = A - rho I`. The matrix `B*B` is Hermitian with nonnegative eigenvalues. In its orthonormal eigenbasis, `|Bx|^2 = x*B*Bx` for unit `x` is an average of those eigenvalues with weights `|c_j|^2`. Its minimum is the least eigenvalue, attained on a corresponding unit eigenvector. The square root is `sigma_min(B)`, so `min |Ax - rho x| = sigma_min(A - rho I)`.
#
# **Say it aloud:** "The residual tends to zero while the distance to the only eigenvalue stays one."
#
# **Predict first:** for `K = 5`: the residual? The smallest residual any vector can reach at `rho = 1`?

# %%
K = 5.0   # <- edit me: try 1, 10, 100

AK = np.array([[0.0, K], [0.0, 0.0]])
xK = np.array([K, 1.0]) / math.sqrt(K * K + 1)
rK = AK @ xK - xK
print("residual:", round(float(np.linalg.norm(rK)), 6), "  1/sqrt(K^2 + 1):", round(1 / math.sqrt(K * K + 1), 6))
print("distance from 1 to the spectrum:", float(np.abs(np.linalg.eigvals(AK) - 1).min()))
print("normality defect:", round(float(np.linalg.norm(AK.T @ AK - AK @ AK.T)), 4))
print("smallest possible residual at rho = 1:", round(float(np.linalg.svd(AK - np.eye(2), compute_uv=False)[-1]), 6))
print("eigenvalues after the repair:", np.round(np.sort(np.linalg.eigvals(AK - np.outer(rK, xK)).real), 6) + 0.0)
show(f075._pseudospectra, K=K, grid=121)

# %% [markdown]
# **What to notice.** For `K = 5` the residual is `0.196116` and the distance is `1.0`: the normal bound would claim `1 <= 0.196`, which is false. The matrix is not normal (defect `35.3553`). After a repair of size `0.196` the matrix has the eigenvalue 1. In the right panel the claimed value sits inside the region where a residual of 0.3 is possible. Raise `K` and the regions grow.

# %% [markdown]
# ## Step 10: residual diagnostics in two precisions
#
# The cell computes the eigenpairs of one Hermitian matrix in 64-bit and in 32-bit floating point and prints the largest relative residual of each.
#
# **Say it aloud:** "A small computed residual needs an evaluation-error estimate before it becomes a certificate. Precision alone sets no positive floor."
#
# **Predict first:** machine epsilon is about `2.2e-16` for 64-bit and `1.2e-7` for 32-bit floats. Roughly how large will each residual be?

# %%
rng = np.random.default_rng(4)
M10 = rng.standard_normal((6, 6)) + 1j * rng.standard_normal((6, 6))
G = M10 + adjoint(M10)
for dtype, name in [(np.complex128, "64-bit"), (np.complex64, "32-bit")]:
    Gd = G.astype(dtype)
    vals, vecs = np.linalg.eigh(Gd)
    worst = max(np.linalg.norm(Gd @ vecs[:, k] - vals[k] * vecs[:, k]) for k in range(6)) / np.linalg.norm(Gd, 2)
    eps = np.finfo(vals.dtype).eps
    print(f"{name}: machine epsilon {eps:.1e}; largest relative residual below 100 epsilon: {bool(worst < 100 * eps)};"
          f" exactly zero: {bool(worst == 0)}")

# %% [markdown]
# **What to notice.** In both precisions the residual is not zero and is within a factor 100 of machine epsilon. The Boolean tests establish upper thresholds, not a lower floor or a measured ratio between the two residuals. The relevant evaluation-error scale also depends on the matrix, candidate value, vector norm and dimension. Exact zero is possible in either precision: `A = [1]`, `x = [1]`, `rho = 1`.

# %% [markdown]
# ## Try it 1
#
# For `a = (2 - i, 3i)` and `b = (1 + i, 2)` compute by hand `|a|^2`, `|b|^2`, `<a, b>`, `<b, a>` and the unconjugated `a^T b`. Then run the cell.

# %%
a1 = np.array([2 - 1j, 3j])
b1 = np.array([1 + 1j, 2])
print("|a|^2 =", np.vdot(a1, a1).real, "  |b|^2 =", np.vdot(b1, b1).real)
print("<a, b> =", np.vdot(a1, b1), "  <b, a> =", np.vdot(b1, a1), "  a^T b =", a1 @ b1)
assert np.isclose(np.vdot(a1, b1), 1 - 3j) and np.isclose(a1 @ b1, 3 + 7j)

# %% [markdown]
# **Worked answer.** `|a|^2 = (4 + 1) + 9 = 14`. `|b|^2 = 2 + 4 = 6`. `<a, b> = (2 + i)(1 + i) + (-3i)(2) = (1 + 3i) - 6i = 1 - 3i`. `<b, a>` is its conjugate `1 + 3i`. `a^T b = (2 - i)(1 + i) + 6i = (3 + i) + 6i = 3 + 7i`, which is not an inner product.

# %% [markdown]
# ## Try it 2
#
# `M = [[1, 1 - i], [1 + i, 2]]`. Is it Hermitian? Find its eigenvalues by hand. Then compute the normalized residuals of the claimed pairs `(3, (1, 1 + i))` and `(3, (1, 1))`.

# %%
M2 = np.array([[1, 1 - 1j], [1 + 1j, 2]])
print("Hermitian:", bool(np.allclose(M2, adjoint(M2))), "  eigenvalues:", np.round(np.linalg.eigvalsh(M2), 6) + 0.0)
print("residual of (3, (1, 1 + i)):", round(residual(M2, 3, [1, 1 + 1j]), 6))
print("residual of (3, (1, 1)):    ", round(residual(M2, 3, [1, 1]), 6))
assert residual(M2, 3, [1, 1 + 1j]) < 1e-12 and np.isclose(residual(M2, 3, [1, 1]), math.sqrt(1.5))

# %% [markdown]
# **Worked answer.** The diagonal is real and the off-diagonal entries are conjugates: Hermitian. Trace 3, determinant `2 - (1 - i)(1 + i) = 0`, eigenvalues 0 and 3. `M(1, 1 + i) = (3, 3 + 3i) = 3(1, 1 + i)`: residual 0. `M(1, 1) = (2 - i, 3 + i)`, minus `(3, 3)` is `(-1 - i, i)` with norm `sqrt(3)`; divided by `|x| = sqrt(2)`: `1.224745`. The value 3 is right; the pair is poor because the vector is wrong.

# %% [markdown]
# ## Try it 3
#
# The function below is meant to test "Hermitian". Find the error, repair it, and show a matrix on which the two versions disagree.

# %%
def is_hermitian_faulty(A):
    return bool(np.allclose(A, np.asarray(A).T))            # the error: no conjugate


def is_hermitian(A):
    return bool(np.allclose(A, np.asarray(A).conj().T))     # repaired


H3 = np.array([[2, 1j], [-1j, 2]])
S3 = np.array([[2, 1j], [1j, 2]])
print("H: faulty", is_hermitian_faulty(H3), " repaired", is_hermitian(H3))
print("S: faulty", is_hermitian_faulty(S3), " repaired", is_hermitian(S3))
assert is_hermitian(H3) and not is_hermitian(S3)

# %% [markdown]
# **Worked answer.** The faulty version compares with the transpose, so it tests "symmetric". It rejects the Hermitian `H` and accepts the symmetric `S`, whose eigenvalues `2 ± i` are not real. The repair is `.conj().T`. For real input both versions agree, which is how the error survives real-only tests.

# %% [markdown]
# ## Try it 4
#
# For a fixed unit vector `x` and any square matrix `A`, which complex number `rho` makes `|Ax - rho x|` smallest? Guess, then run the cell, which tries 5000 other values.

# %%
rng = np.random.default_rng(11)
A4 = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
x4 = rng.standard_normal(4) + 1j * rng.standard_normal(4)
x4 = x4 / np.linalg.norm(x4)
best_rho = np.vdot(x4, A4 @ x4)
best = residual(A4, best_rho, x4)
others = [residual(A4, best_rho + rng.standard_normal() + 1j * rng.standard_normal(), x4) for _ in range(5000)]
print("x*Ax =", np.round(best_rho, 6), "  residual there:", round(best, 6), "  smallest residual among 5000 other values:", round(min(others), 6))
assert min(others) >= best

# %% [markdown]
# **Worked answer.** For an exactly unit `x`, the minimizing scalar is `rho_star = x*Ax`, the Rayleigh value. Here `rho_star` names the minimizer; the star in `x*` means conjugate transpose. `Ax - rho x` is the vector from a point on the line of `x` to `Ax`; the closest point of that line to `Ax` is the projection `x (x* A x)`. For any other `rho`, `|Ax - rho x|^2 = |Ax - rho_star x|^2 + |rho - rho_star|^2`. No assumption on `A` is needed. This is an exact-arithmetic proof; the cell's normalization and products are rounded, and its finite search checks only the sampled alternatives.

# %% [markdown]
# ## Try it 5
#
# Rotary position embedding on one pair of coordinates: the query pair at position `m` is multiplied by `e^{i m theta}`, the key pair at position `n` by `e^{i n theta}`, and the score is the real part of `conj(query) * key`. Show that the score depends only on `n - m`.

# %%
theta = 0.3
q5, k5 = 1.5 - 0.5j, 0.4 + 2.0j
scores = {}
for m, n in [(3, 7), (10, 14), (0, 4), (5, 6)]:
    scores[(m, n)] = ((q5 * cmath.exp(1j * m * theta)).conjugate() * (k5 * cmath.exp(1j * n * theta))).real
    print(f"m = {m:2d}, n = {n:2d}, n - m = {n - m}: score {scores[(m, n)]:.6f}")
assert np.isclose(scores[(3, 7)], scores[(10, 14)]) and np.isclose(scores[(3, 7)], scores[(0, 4)])

# %% [markdown]
# **Worked answer.** `conj(q e^{i m theta}) = conj(q) e^{-i m theta}`, so the score is `Re(conj(q) k e^{i (n - m) theta})`: only `n - m` appears. The three pairs with `n - m = 4` give `-3.127468`; the pair with `n - m = 1` gives `-1.327799`. The conjugate in the inner product is what cancels the absolute position.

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
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [lesson](../../prereq/lessons/08_deeper_linear_algebra/075_complex_inner_products_normal_spectra_and_eigenpair_residuals.md) and work its "More practice, fully worked" section on paper.
