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
# # Notebook pq078: the QR eigenvalue iteration, step by step
#
# Companion to [lesson 078](../../prereq/lessons/08_deeper_linear_algebra/078_qr_eigenvalue_iteration_convergence_deflation_and_limits.md) of the prerequisite course. The notebook follows the lesson's order. It is a workbench: change the numbers, run the cell again, and see what moves.
#
# **What you can change**
# - the 2-by-2 symmetric matrix of the exact QR step
# - the eigenvalues of the 3-by-3 test matrix (the rate plot follows them)
# - the matrices of the failure cases
# - the fixed shift
# - the matrix and the threshold of the deflation run
# - the two entries of the nonnormal example
#
# Every value you can change is marked `# <- edit me`.
#
# **Run time:** a few seconds on a laptop CPU. Pictures are written only to a temporary folder that is deleted at the end.
#
# **How to use each step.** Before each code cell: what the cell does, a **Say it aloud** line, and a **Predict first** prompt. Write your prediction on paper before you run the cell. After the cell, **What to notice** says what the output means.

# %% [markdown]
# ## Step 0: imports, and the lesson's figure script
#
# This cell loads the standard library pieces, NumPy and Matplotlib. It also loads the lesson's figure script `code/prereq_steps/figures/f078.py` by its path, so that the lesson's pictures are drawn again here by the same code.
#
# **Say it aloud:** "import numpy as n p" means "load the NumPy library and call it np".
#
# **Predict first:** this cell prints one line. What do you expect it to say?

# %%
import importlib.util
import math
import tempfile
from fractions import Fraction
from pathlib import Path

import matplotlib.patches  # the lesson's grid figures need this module loaded
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display

spec = importlib.util.spec_from_file_location("f078", Path("../../code/prereq_steps/figures/f078.py"))
f078 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f078)

TMP = tempfile.TemporaryDirectory(prefix="pq078_")     # pictures go here, nowhere else
OUT = Path(TMP.name)


def show(draw):
    """Draw one of the lesson's figures into the temporary folder and display it."""
    display(Image(filename=str(draw(plt, OUT))))


print("loaded: fractions, math, numpy, matplotlib, and the figure script f078")

# %% [markdown]
# **What to notice.** Nothing was computed yet. `show(...)` will draw a lesson figure; `OUT` is a temporary folder.

# %% [markdown]
# ## Step 1: one QR step in exact fractions
#
# The cell does one unshifted QR step on a symmetric 2-by-2 matrix `[[a, b], [b, d]]` with whole-number or fraction entries. It uses the trick from the lesson's section 4: `Q = G/rho` with `G = [[a, -b], [b, a]]` and `rho² = a² + b²`, so `Q^T A Q = G^T A G / rho²` needs no square root.
#
# **Say it aloud:** "A one equals Q transpose times A times Q": the same map in a rotated basis.
#
# **Predict first:** for `[[2, 1], [1, 2]]`, the trace is 4 and the determinant is 3. What will the trace and determinant of the new matrix be? Will the off-diagonal entry be larger or smaller than 1?

# %%
a, b, d = 2, 1, 2          # <- edit me: the symmetric matrix [[a, b], [b, d]]


def exact_step(A):
    (p, q), (r, s) = A
    rho2 = p * p + r * r
    G = [[p, -r], [r, p]]
    Gt = [[p, r], [-r, p]]
    AG = [[sum(A[i][l] * G[l][j] for l in range(2)) for j in range(2)] for i in range(2)]
    return [[sum(Gt[i][l] * AG[l][j] for l in range(2)) / rho2 for j in range(2)] for i in range(2)]


A0 = [[Fraction(a), Fraction(b)], [Fraction(b), Fraction(d)]]
A1 = exact_step(A0)
for name, M in [("A_0", A0), ("A_1", A1)]:
    print(name, "=", [[str(x) for x in row] for row in M],
          " trace", M[0][0] + M[1][1], " determinant", M[0][0] * M[1][1] - M[0][1] * M[1][0])

# %% [markdown]
# **What to notice.** The entries changed; trace and determinant did not. For the default matrix, `A_1 = [[14/5, 3/5], [3/5, 6/5]]`, the lesson's hand result. A 2-by-2 matrix's eigenvalues are fixed by its trace and determinant, so they did not change either.

# %% [markdown]
# ## Step 2: the lesson's picture of four iterates
#
# The cell draws the lesson's first figure: `A_0` to `A_3` for `[[2, 1], [1, 2]]` as grids of exact fractions.
#
# **Say it aloud:** "the off-diagonal entry goes one, three fifths, nine forty-firsts, twenty-seven over three hundred sixty-five".
#
# **Predict first:** each off-diagonal entry is roughly what fraction of the one before?

# %%
show(f078.matrix_sequence)

# %% [markdown]
# **What to notice.** Each orange entry is about one third of the one before; the blue diagonal moves toward `(3, 1)`; the trace and determinant above each grid stay 4 and 3.

# %% [markdown]
# ## Step 3: many steps, and the ratio per step (your own eigenvalues)
#
# The cell builds a symmetric 3-by-3 matrix with eigenvalues you choose, runs unshifted QR steps with NumPy, and plots the three entries below the diagonal on a logarithmic axis, together with straight lines for candidate ratios `|lambda_i / lambda_j|`. These are measured entry rates for this example, not a theorem for every eigenvector matrix or every early step.
#
# **Say it aloud:** "entry two one shrinks like lambda two over lambda one, per step".
#
# **Predict first:** with eigenvalues 4, 2, 1, which entry shrinks fastest, and by what factor per step? What happens to the picture if two eigenvalues have the same size, for example 4, 2, -2?

# %%
eigenvalues = [4.0, 2.0, 1.0]      # <- edit me: three eigenvalues, largest size first
steps = 25                         # <- edit me

V = np.array([[2.0, -2.0, 1.0], [2.0, 1.0, -2.0], [1.0, 2.0, 2.0]]) / 3.0     # orthonormal columns
Ak = V @ np.diag(eigenvalues) @ V.T
history = [(abs(Ak[1, 0]), abs(Ak[2, 1]), abs(Ak[2, 0]))]
for _ in range(steps):
    Q, R = np.linalg.qr(Ak)
    Ak = R @ Q
    history.append((abs(Ak[1, 0]), abs(Ak[2, 1]), abs(Ak[2, 0])))

l1, l2, l3 = (abs(x) for x in eigenvalues)
labels = [("|a21|", l2 / l1, "o", "#0072B2"), ("|a32|", l3 / l2, "^", "#009E73"), ("|a31|", l3 / l1, "s", "#D55E00")]
fig, ax = plt.subplots(figsize=(9, 5.5))
ks = np.arange(steps + 1)
for i, (name, ratio, marker, colour) in enumerate(labels):
    ys = np.maximum([h[i] for h in history], 1e-300)
    ax.semilogy(ks, ys, marker, color=colour, label=f"measured {name}")
    ax.semilogy(ks, ys[0] * ratio ** ks, "-", color=colour, lw=1, label=f"start x ({ratio:.3g})^k")
    print(f"{name}: predicted ratio {ratio:.4f}, measured ratio over the last 5 steps "
          f"{(history[-1][i] / max(history[-6][i], 1e-300)) ** 0.2:.4f}")
ax.set_xlabel("QR step k")
ax.set_ylabel("size of the entry (log scale)")
ax.set_title("Entries below the diagonal against the predicted ratios")
ax.set_ylim(1e-18, 10)
ax.grid(True, which="major", color="#dddddd")
ax.legend(fontsize=9)
plt.show()
print("diagonal after", steps, "steps:", np.diag(Ak).round(6).tolist())

# %% [markdown]
# **What to notice.** On a log axis a fixed factor per step is a straight line. With 4, 2, 1 the measured ratios are 0.5, 0.5 and 0.25, the ratios of the eigenvalue sizes. The markers run parallel to their lines (the lines start at the first value, and the first steps are not yet at the full rate). Try `[4.0, 2.0, -2.0]`: the entry between the two equal sizes stops shrinking.

# %% [markdown]
# ## Step 4: the lesson's rate picture
#
# The cell draws the lesson's second figure: the 2-by-2 example with predicted lines `2·(1/3)^k` and `2·(1/9)^k`, and the 3-by-3 example.
#
# **Say it aloud:** "in this example, successive ratios approach a third for the coupling and a ninth for the diagonal error".
#
# **Predict first:** why should the diagonal error shrink with the square of the off-diagonal ratio?

# %%
show(f078.offdiag_log)

# %% [markdown]
# **What to notice.** The red dashed line is twice as steep as the blue one. The diagonal entry is a Rayleigh quotient, and its error contains the small off-eigenvector part twice (the lesson's Step 3).

# %% [markdown]
# ## Step 5: the accumulated basis, and the wrong way to reconstruct
#
# The cell runs a few steps while accumulating `U = U @ Q`, then reconstructs the input with the accumulated `U` and with the latest `Q` only.
#
# **Say it aloud:** "U sub k times A sub k times U sub k transpose gives back A zero".
#
# **Predict first:** the latest `Q` is orthogonal. Will `Q A_k Q^T` give back the input?

# %%
A = np.array([[2.0, 1.0], [1.0, 2.0]])      # <- edit me
n_steps = 2                                 # <- edit me



def qr_positive(M):
    """Real QR with nonnegative R diagonal; strictly positive for nonsingular input."""
    Q, R = np.linalg.qr(M)
    signs = np.where(np.diag(R) < 0, -1.0, 1.0)
    return Q * signs, signs[:, None] * R


Ak, U = A.copy(), np.eye(len(A))
for _ in range(n_steps):
    Q, R = qr_positive(Ak)
    Ak = R @ Q
    U = U @ Q
with_U = np.linalg.norm(A - U @ Ak @ U.T) / np.linalg.norm(A)
with_Q = np.linalg.norm(A - Q @ Ak @ Q.T) / np.linalg.norm(A)
print(f"relative defect with the accumulated U: {with_U:.2e}")
print(f"relative defect with the latest Q only:  {with_Q:.4f}")

# %% [markdown]
# **What to notice.** `signs` has shape `(n,)`, so `Q * signs` scales columns. `signs[:, None]` keeps all signs and adds a length-one axis, making shape `(n, 1)`; multiplying `R` by it scales rows. The two sign changes cancel in `Q R`. With the defaults the second number is `0.4000`, the lesson's `2/5`. The latest `Q` undoes one step; the accumulated `U` undoes all of them. The cell uses the lesson's sign convention (nonnegative diagonal of `R`, strictly positive for nonsingular real input). With NumPy's own signs the wrong reconstruction is a different wrong matrix (relative defect `0.8`); the accumulated one is right under either convention.

# %% [markdown]
# ## Step 6: the cases that do not converge
#
# The cell runs 40 unshifted steps on several 2-by-2 matrices and prints the size of the below-diagonal entry, then draws the lesson's failure picture.
#
# **Say it aloud:** "equal moduli can cause stalling; the strict-gap theorem makes no prediction there".
#
# **Predict first:** the swap matrix `[[0, 1], [1, 0]]` is symmetric with real eigenvalues 1 and -1. Will the iteration converge on it?

# %%
cases = {                                    # <- edit me: add your own 2-by-2 matrices
    "[[2,1],[1,2]]": [[2, 1], [1, 2]],
    "quarter turn": [[0, -1], [1, 0]],
    "swap": [[0, 1], [1, 0]],
    "diag(1,3)": [[1, 0], [0, 3]],
    "diag(1,3) + 1e-10": [[1, 1e-10], [1e-10, 3]],
}
for name, M in cases.items():
    Ak = np.array(M, dtype=float)
    for _ in range(40):
        Q, R = np.linalg.qr(Ak)
        Ak = R @ Q
    moduli = sorted(np.abs(np.linalg.eigvals(np.array(M, dtype=float))).round(6).tolist(), reverse=True)
    print(f"{name:20s} eigenvalue moduli {moduli}  |below-diagonal| after 40 steps: {abs(Ak[1, 0]):.3e}"
          f"  diagonal {(np.diag(Ak) + 0.0).round(4).tolist()}")
show(f078.failures)

# %% [markdown]
# **What to notice.** The quarter turn and the swap keep a below-diagonal entry of size 1 for ever. Equal moduli can cause that, but do not force it: `[[2,1,0],[1,2,0],[0,0,1]]` has eigenvalues 3, 1, 1 and its leading 2-by-2 block still converges. `diag(1,3)` never moves (no overlap with the leading eigenvector); with `1e-10` off the diagonal it approaches diagonal form after an initial delay. Near step 21 the coupling is still about `0.82`; at step 40 the diagonal rounds to `(3, 1)` at four decimal places and the coupling is still about `3.29e-9`. These displays do not mean the matrix is exactly diagonal.

# %% [markdown]
# ## Step 7: Hessenberg form
#
# The cell draws the lesson's picture of zero patterns.
#
# **Say it aloud:** "h sub i j is zero whenever i is greater than j plus one".
#
# **Predict first:** how many entries of a 5-by-5 matrix does Hessenberg form force to zero?

# %%
show(f078.hessenberg_pattern)

# %% [markdown]
# **What to notice.** Six entries (3 + 2 + 1) are forced to zero. A QR step by rotations of neighbouring rows keeps them zero. The last grid shows a valid QR factorization of a singular matrix that does not.

# %% [markdown]
# ## Step 8: a fixed shift changes the ratio
#
# The cell runs the 2-by-2 symmetric step with a fixed shift and compares the measured ratio with `|near - shift| / |far - shift|`.
#
# **Say it aloud:** "the ratio is the smaller distance from the shift over the larger distance".
#
# **Predict first:** for eigenvalues 3 and 1 and shift 0.9, compute the ratio by hand. What happens at shift 2?

# %%
sigma = 0.9                                  # <- edit me: try 2.5, 1.99, 2.0

a, b, d = 2.0, 1.0, 2.0
sizes = [abs(b)]
for _ in range(8):
    a, b, d = f078.sym_step(a, b, d, sigma)
    sizes.append(abs(b))
near, far = sorted([abs(3 - sigma), abs(1 - sigma)])
print("sizes:", " ".join(f"{x:.2e}" for x in sizes))
print(f"measured ratio (last two): {sizes[-1] / sizes[-2] if sizes[-2] > 0 else float('nan'):.4f}"
      f"   predicted: {near / far if far > 0 else float('nan'):.4f}")
print(f"diagonal: ({a:.6f}, {d:.6f})")
show(f078.shift_effect)

# %% [markdown]
# **What to notice.** With shift 0.9 the ratio is `0.1/2.1 ≈ 0.0476`. With shift 2.5 the ratio is `1/3` again and the diagonal comes out as `(1, 3)`: the eigenvalue farther from the shift leads. With shift 2 the rotation QR used by `sym_step` flips the off-diagonal signs each step; their magnitude stays 1. Positive-diagonal QR would leave the matrix fixed, with the same stalled magnitude. In the picture, the curve for a shift read from the matrix drops faster and faster.

# %% [markdown]
# ## Step 9: deflation on a 3-by-3 matrix
#
# The cell runs shifted steps (nearest-block-root shift) on a symmetric tridiagonal matrix. When the norm of the last row left of the diagonal is at most `tau` times the sum of the last two diagonal magnitudes, it accepts the bottom-right entry as an eigenvalue estimate and continues with the leading block. At the budget limit it reports an unresolved block, whose diagonal is not an eigenvalue list.
#
# **Say it aloud:** "when the coupling is small enough by the declared rule, split the problem".
#
# **Predict first:** how many steps before the first split with the default matrix: about 3, about 30 or about 300?

# %%
T = np.array([[2.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 4.0]])    # <- edit me (symmetric tridiagonal)
tau = 1e-12                                                          # <- edit me

max_steps = 200                                                       # <- edit me
active, found, step = T.copy(), [], 0
while len(active) > 1:
    n = len(active)
    coupling = np.linalg.norm(active[n - 1, : n - 1])
    if coupling <= tau * (abs(active[n - 2, n - 2]) + abs(active[n - 1, n - 1])):
        print(f"   split at step {step}: accept {active[n - 1, n - 1]:.12f} (one-sided edit size {coupling:.1e})")
        found.append(active[n - 1, n - 1])
        active = active[: n - 1, : n - 1]
        continue
    if step >= max_steps:
        break
    shift = f078.nearest_block_root(active[n - 2, n - 2], active[n - 1, n - 2], active[n - 1, n - 1])
    Q, R = np.linalg.qr(active - shift * np.eye(n))
    active = R @ Q + shift * np.eye(n)
    step += 1
    print(f"step {step}: size {n}, last coupling {abs(active[n - 1, n - 2]):.3e}")
status = "complete" if len(active) == 1 else "capped"
if status == "complete":
    found.append(active[0, 0])
    unresolved = np.empty((0, 0))
else:
    unresolved = active.copy()
print("status:", status)
print("resolved estimates:", [round(float(x), 10) for x in sorted(found)])
print("unresolved block shape:", unresolved.shape)
print("eigvalsh:", np.linalg.eigvalsh(T).round(10).tolist())
show(f078.deflation)

# %% [markdown]
# **What to notice.** Three steps bring the last coupling from 1 to about `1e-17`; the problem splits; one more step finishes the 2-by-2 block. The resolved estimates agree with NumPy's symmetric routine. Completion means the declared threshold passed. The dense QR iterates need not stay exactly symmetric, so this agreement is measured, not certified by the exact normal-matrix bound. The printed edit norm is for deleting the last row segment; the upper-right column remains as `C`. Set `max_steps = 0` to see the capped status and the retained block. The separate figure uses its own fixed lesson example.

# %% [markdown]
# ## Step 10: a small edit with a large effect
#
# The cell erases the lower-left entry of `[[0, M], [eta, 0]]` and compares the eigenvalue movement with the size of the edit.
#
# **Say it aloud:** "the edit has size eta; the eigenvalues move by the square root of the quantity M times eta".
#
# **Predict first:** with `M = 1` and `eta = 1e-8`, by how much do the eigenvalues move?

# %%
M_entry = 1.0        # <- edit me
eta = 1e-8           # <- edit me

H = np.array([[0.0, M_entry], [eta, 0.0]])
before = np.abs(np.linalg.eigvals(H)).max()
print(f"edit size {eta:.1e}; eigenvalue movement {before:.1e}; movement / edit = {before / eta:.1f}")
print("H is normal:", bool(np.allclose(H @ H.T, H.T @ H)))

# %% [markdown]
# **What to notice.** The movement is `1e-4`, ten thousand times the edit. The matrix is not normal, so the bound "movement at most the edit size" does not apply. Set `M_entry = 1e-8` (making the matrix symmetric) and the ratio becomes 1.

# %% [markdown]
# ## Try it: five exercises
#
# Each exercise has a worked answer cell that runs. Try on paper first.
#
# ### Try it 1
# Do one exact QR step on `[[3, 4], [4, 3]]`. What are the new entries, the trace and the determinant?

# %%
A1 = exact_step([[Fraction(3), Fraction(4)], [Fraction(4), Fraction(3)]])
print([[str(x) for x in row] for row in A1], " trace", A1[0][0] + A1[1][1],
      " determinant", A1[0][0] * A1[1][1] - A1[0][1] * A1[1][0])

# %% [markdown]
# **Answer.** `[[171/25, -28/25], [-28/25, -21/25]]`, trace 6, determinant -7: the same as for the input, whose eigenvalues are 7 and -1.
#
# ### Try it 2
# For eigenvalues 7 and -1, what ratio per step do you expect for the below-diagonal entry? Measure it.

# %%
Ak = np.array([[3.0, 4.0], [4.0, 3.0]])
sizes = []
for _ in range(10):
    Q, R = np.linalg.qr(Ak)
    Ak = R @ Q
    sizes.append(abs(Ak[1, 0]))
print("measured ratio:", round(sizes[-1] / sizes[-2], 6), " predicted 1/7 =", round(1 / 7, 6))

# %% [markdown]
# **Answer.** `1/7 ≈ 0.142857`: only the moduli matter, so the negative sign of -1 changes nothing in the rate.
#
# ### Try it 3
# Compute the nearest block root for the block `[[5, 2], [2, 2]]` by hand, then with the lesson's function.

# %%
print("nearest block root:", f078.nearest_block_root(5.0, 2.0, 2.0), " (roots of the block are 6 and 1)")

# %% [markdown]
# **Answer.** `m = 7/2`, `delta = 3/2`, `rho = 5/2`; the roots are 6 and 1; the one nearer to `d = 2` is 1.
#
# ### Try it 4
# The trailing-diagonal shift stalls on `[[2, 1], [1, 2]]`. Show it, and show that the nearest-block-root shift does not.

# %%
for name, pick in [("trailing-diagonal", lambda a, b, d: d), ("nearest block root", f078.nearest_block_root)]:
    a, b, d = 2.0, 1.0, 2.0
    for _ in range(3):
        a, b, d = f078.sym_step(a, b, d, pick(a, b, d))
    print(f"{name:20s} after 3 steps: [[{a:g}, {b:g}], [{b:g}, {d:g}]]")

# %% [markdown]
# **Answer.** The trailing-diagonal shift is 2, at equal distance from both eigenvalues, and the off-diagonal entry keeps size 1 while the rotation QR step flips its sign. The nearest block root is 1 (tie rule: the lower root), an eigenvalue, and one step gives `diag(3, 1)`.
#
# ### Try it 5
# In `[[1, 100], [eps, 1]]`, how small must `eps` be for the eigenvalues to move by at most `1e-6` when `eps` is erased? Check your answer.

# %%
for eps in (1e-6, 1e-14):
    H = np.array([[1.0, 100.0], [eps, 1.0]])
    movement = np.abs(np.linalg.eigvals(H) - 1.0).max()
    print(f"eps = {eps:.0e}: eigenvalue movement {movement:.1e}  (formula 10*sqrt(eps) = {10 * math.sqrt(eps):.1e})")

# %% [markdown]
# **Answer.** The eigenvalues are `1 ± 10·sqrt(eps)`, so `eps ≤ 1e-14` is needed. At `eps = 1e-6` the movement is `1e-2`.

# %%
TMP.cleanup()
print("temporary folder removed")
