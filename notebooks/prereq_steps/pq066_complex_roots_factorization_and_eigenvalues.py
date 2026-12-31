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
# # Prereq 066 workbench: complex roots, factorization, and eigenvalues
#
# Companion to [lesson 066](../../prereq/lessons/08_deeper_linear_algebra/066_complex_roots_factorization_and_eigenvalues.md). The notebook follows the lesson's order. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the two complex numbers, the number whose roots are drawn, the polynomial, the cubic, the rotation angle, the DFT samples and cosine cycle count, the step size and the momentum coefficient. Change one value, predict the new output, run again.
#
# **Run time:** a few seconds. The only files written are pictures inside a temporary folder that is removed at the end.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the tools. `cmath` is the standard library's module for complex numbers, `numpy` is the array library. The lesson's figures are drawn by `code/prereq_steps/figures/f066.py`; the cell loads that file by its path so the notebook draws the same pictures from your numbers.
#
# **Say it aloud:** "import cmath" makes the complex-number functions available under the name `cmath`.
#
# **Predict first:** the cell prints the names of the figure functions it found. The lesson shows eight pictures. How many names do you expect?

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

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f066.py"
spec = importlib.util.spec_from_file_location("f066", script)
f066 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f066)

TMP = Path(tempfile.mkdtemp(prefix="pq066_"))


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__.strip("_") + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


def tidy(z, digits=6):
    """Round a complex number for printing, without a minus sign in front of zero."""
    z = complex(z)
    return complex(round(z.real, digits) + 0.0, round(z.imag, digits) + 0.0)


drawing = ["_complex_plane", "_roots_of_unity", "_modulus_landscape", "_descent_direction", "_rotation_eigen",
           "_recurrence_oscillation", "_dft_basis", "_dft_leakage"]
print([name.strip("_") for name in drawing if hasattr(f066, name)])

# %% [markdown]
# **What to notice.** Eight drawing functions, one per picture. `show(f066._complex_plane, z=1 + 2j, w=3 + 1j)` draws one of them with the values you give. Nothing was drawn yet.

# %% [markdown]
# ## Step 1: a complex number is a point; addition is arrows tip to tail
#
# The cell takes two complex numbers, prints their parts, their sum, the conjugate and the modulus of the first, and draws both with their sum and product.
#
# **Say it aloud:** "z equals one plus two i; w equals three plus i; z plus w is found by adding real parts and adding imaginary parts."
#
# **Predict first:** for `z = 1 + 2i` and `w = 3 + i`, write down `z + w`, the conjugate of z, and `|z|²`.

# %%
z = 1 + 2j   # <- edit me
w = 3 + 1j   # <- edit me
print("z =", z, " real part", z.real, " imaginary part", z.imag)
print("z + w =", z + w)
print("conjugate of z =", z.conjugate())
print("|z| =", round(abs(z), 6), "  |z|^2 =", round(abs(z) ** 2, 6), "  z * conj(z) =", z * z.conjugate())
print("triangle inequality: |z + w| =", round(abs(z + w), 6), "<= |z| + |w| =", round(abs(z) + abs(w), 6))
show(f066._complex_plane, z=z, w=w)

# %% [markdown]
# **What to notice.** The sum is `4 + 3i`: its arrow is the diagonal of the parallelogram in the left panel. `|z|² = 5` both ways. The length of the sum (5.0) is below the sum of the lengths (about 5.398): going directly is shorter than the detour. Try `w = 2 + 4j`, which points the same way as z; the two numbers in the last line become equal.

# %% [markdown]
# ## Step 2: multiplication multiplies lengths and adds angles
#
# The cell multiplies z and w, then converts all three numbers to polar form (length, angle) with `cmath.polar`.
#
# **Say it aloud:** "the modulus of a product is the product of the moduli; the angle of a product is the sum of the angles."
#
# **Predict first:** compute `(1 + 2i)(3 + i)` by distributing. The angles of z and w are about 63.4° and 18.4°. What is the angle of the product?

# %%
product = z * w
print("z * w =", product)
for name, value in [("z", z), ("w", w), ("z*w", product)]:
    r, angle = cmath.polar(value)
    print(f"{name:>3}: length {r:.6f}, angle {math.degrees(angle):.4f} degrees")
r_z, a_z = cmath.polar(z)
r_w, a_w = cmath.polar(w)
print("product of lengths:", round(r_z * r_w, 6), "  sum of angles:", round(math.degrees(a_z + a_w), 4))
print("i * z =", 1j * z, " (a quarter turn of z)")

# %% [markdown]
# **What to notice.** `1 + 7i`, with length `√50 ≈ 7.071068` (six decimal places) and angle about `81.8699` degrees (four decimal places). Multiply lengths and add angles before rounding; adding the displayed rounded angles gives `81.8698` degrees. The right panel of the picture above shows the three angles as arcs. Multiplying by `i` kept the length and added 90°. If you choose numbers whose angles add up to more than 180°, `cmath.polar` reports the product's angle minus 360°, because it always answers in the range from −180° to 180°.

# %% [markdown]
# ## Step 3: n-th roots sit at equal angles on a circle
#
# The cell finds all k-th roots of a number from its polar form and draws them, together with the cube and sixth roots of 1.
#
# **Say it aloud:** "the k-th roots of b have modulus the k-th root of the modulus of b, and angles: the angle of b plus a whole number of turns, divided by k."
#
# **Predict first:** the cube roots of −8. What is their common modulus? What are their three angles? How many of them are real?

# %%
target = -8 + 0j   # <- edit me
k = 3              # <- edit me
radius, angle = cmath.polar(target)
for j in range(k):
    root = cmath.rect(radius ** (1 / k), (angle + 2 * math.pi * j) / k)
    print(f"j = {j}: angle {math.degrees((angle + 2 * math.pi * j) / k):7.2f} degrees, root {tidy(root)}, "
          f"root**{k} = {tidy(root ** k)}")
print("Python's own (-8) ** (1/3):", tidy((-8) ** (1 / 3)))
show(f066._roots_of_unity, n_values=(3, 6), target=target, k=k)

# %% [markdown]
# **What to notice.** Modulus 2; angles 60°, 180°, 300°; one real root, −2. Each root cubed gives −8. Python's power operator returns the root at the smallest angle, `1 + 1.732051i`, not −2. Try `target = 2j, k = 2`: the two square roots of `2i` are `1 + i` and `−1 − i`.

# %% [markdown]
# ## Step 4: far from 0 the leading term wins
#
# The cell computes S (the sum of the sizes of all coefficients except the leading one), the threshold radius, and compares the smallest `|p|` found on several circles with the proof's lower bound. Then it draws the map of `|p|`.
#
# **Say it aloud:** "for r at least the maximum of one and two S over the modulus of the leading coefficient, the modulus of p is at least half the leading size times r to the n."
#
# **Predict first:** for `p(z) = 2z³ − 7z + 4`, what are S and the threshold? Is the lower bound at `r = 2` useful?

# %%
coefficients = [2, 0, -7, 4]   # <- edit me (highest power first)
lead = abs(coefficients[0])
S = sum(abs(c) for c in coefficients[1:])
n = len(coefficients) - 1
threshold = max(1.0, 2 * S / lead)
print("|a_n| =", lead, "  S =", S, "  threshold =", threshold, "  |p(0)| =", abs(coefficients[-1]))
angles = np.linspace(0, 2 * np.pi, 3600, endpoint=False)
for r in [1.0, 2.0, threshold, 2 * threshold]:
    smallest = float(np.abs(np.polyval(coefficients, r * np.exp(1j * angles))).min())
    print(f"r = {r:6.2f}: smallest |p| on the circle {smallest:12.3f}   bound {r ** n * (lead - S / r):12.3f}")
show(f066._modulus_landscape, coefficients=coefficients, half_width=3.0)

# %% [markdown]
# **What to notice.** `S = 11`, threshold 11. At `r = 1` and `r = 2` the bound is negative: true, and useless. From the threshold on, the sampled minimum is above the bound, and the bound is far above `|p(0)| = 4`. So the smallest value of `|p|` over the whole plane is inside the disk. In the left panel the three crosses are the roots; the contour labels rise in every direction away from them.

# %% [markdown]
# ## Step 5: a grid search approaches the infimum and cannot certify it
#
# The cell searches square grids of three sizes for the smallest `|p|`.
#
# **Say it aloud:** "the infimum is the greatest lower bound; it is a minimum only if some point attains it."
#
# **Predict first:** will a finer grid always find a smaller value? Will it always find it near the same place?

# %%
for points in [11, 101, 1001]:   # <- edit me
    axis = np.linspace(-3.0, 3.0, points)
    gx, gy = np.meshgrid(axis, axis, indexing="ij")
    grid = gx + 1j * gy
    size = np.abs(np.polyval(coefficients, grid))
    best = np.unravel_index(np.argmin(size), size.shape)
    print(f"grid {points:4d} x {points:4d}: smallest |p| {size[best]:.6f} at z = {grid[best]:.3f}")

# %% [markdown]
# **What to notice.** For the lesson's cubic the values fall (0.232, 0.045, 0.0073) and the location jumps from near 0.65 to near 1.46: two different roots. No grid reaches 0. The proof that the minimum exists and equals 0 does not come from a search.

# %% [markdown]
# ## Step 6: from a nonzero value there is a direction downhill
#
# For `q(w) = 1 + 2i w² + 3w³` the cell builds the unit direction u with `2i u² = −2`, and tabulates `|q(ru)|` against the proof's bound and against two other directions.
#
# **Say it aloud:** "choose u so that the first changing term points straight at zero; then take r small enough that the remaining terms cannot undo the gain."
#
# **Predict first:** the angle of `2i` is 90°. What angle must u have so that `2i u²` lands on the negative real axis? At `r = 1/4`, what is the hand bound `1 − 2r² + 3r³`?

# %%
b_k, k_index, K = 2j, 2, 3.0
u = cmath.rect(1.0, (math.pi - cmath.phase(b_k)) / k_index)
print("u =", tidy(u), "  angle", round(math.degrees(cmath.phase(u)), 4), "degrees   b_k * u**k =", tidy(b_k * u ** k_index))


def q(wv):
    return 1 + 2j * wv ** 2 + 3 * wv ** 3


for r in [0.4, 0.25, 0.1, 0.05]:   # <- edit me
    print(f"r = {r:4.2f}: along u {abs(q(r * u)):.6f}   bound 1 - 2r^2 + 3r^3 = {1 - 2 * r ** 2 + 3 * r ** 3:.6f}   "
          f"along 1: {abs(q(r)):.6f}   along i: {abs(q(r * 1j)):.6f}")
show(f066._descent_direction)

# %% [markdown]
# **What to notice.** u is at 45° and `2i u² = −2`. At `r = 0.25` the bound is `0.921875 = 59/64` and the actual value is lower, 0.842507. Along the directions 1 and i the value is above 1: those go uphill. At `r = 0.4` the printed triangle-inequality bound `1 − 2r² + 3r³ = 0.872` is still justified because `1 − 2r²` is nonnegative. The lesson's further simplification to `1 − r² = 0.84` requires `Kr ≤ c/2`, or `r ≤ 1/3`. Here `Kr = 1.2 > 1`, so that step of the proof does not apply, even though the actual value (about 0.560914) is below both bounds. The figure's thin curve uses the simplified bound and states its guaranteed range in the legend.

# %% [markdown]
# ## Step 7: divide out a root, then factor completely
#
# The cell divides a cubic by `z − alpha` with the bring-down, multiply, add recipe, prints each step, then solves the quadratic quotient with a complex square root.
#
# **Say it aloud:** "p of z equals z minus alpha times q of z, plus p of alpha; alpha is a root exactly when the remainder is zero."
#
# **Predict first:** for `z³ − 3z² + 4z − 2` and `alpha = 1`, write the four numbers of the division. What are the roots of the quotient?

# %%
cubic = [1, -3, 4, -2]   # <- edit me (highest power first)
alpha = 1                # <- edit me (try 2, which is not a root)
row = [cubic[0]]
print("bring down", row[0])
for coefficient in cubic[1:]:
    row.append(coefficient + alpha * row[-1])
    print(f"{coefficient} + ({alpha}) * ({row[-2]}) = {row[-1]}")
quotient, remainder = row[:-1], row[-1]
print("quotient", quotient, " remainder", remainder)
qa, qb, qc = quotient
disc = qb * qb - 4 * qa * qc
r_plus, r_minus = (-qb + cmath.sqrt(disc)) / (2 * qa), (-qb - cmath.sqrt(disc)) / (2 * qa)
print("discriminant of the quotient:", disc, "  its roots:", tidy(r_plus), tidy(r_minus))
print("numpy.roots on the cubic:", [tidy(v, 4) for v in sorted(np.roots(cubic), key=lambda v: (round(v.real, 6), round(v.imag, 6)))])

# %% [markdown]
# **What to notice.** The row is `1, −2, 2, 0`: quotient `z² − 2z + 2`, remainder 0. Discriminant −4, roots `1 ± i`. So the cubic is `(z − 1)(z − (1 + i))(z − (1 − i))`, and `numpy.roots` lists the same three numbers. With `alpha = 2` the remainder is 2, which is `p(2)`; the quotient's roots are then not roots of the cubic.

# %% [markdown]
# ## Step 8: real coefficients give conjugate pairs
#
# The cell evaluates a polynomial at a point and at its conjugate, for real coefficients and for a polynomial with a nonreal coefficient.
#
# **Say it aloud:** "p of z conjugate equals the conjugate of p of z, when the coefficients are real."
#
# **Predict first:** by hand, `p(2 + 3i) = −25 − 15i` for the cubic above. What is `p(2 − 3i)`? Does the same rule hold for `z − i`?

# %%
point = 2 + 3j   # <- edit me
print("real coefficients:    p(z) =", np.polyval(cubic, point), "  p(conj z) =", np.polyval(cubic, point.conjugate()))
nonreal = [1, -1j]
print("coefficients 1, -i:   p(z) =", np.polyval(nonreal, point), "  p(conj z) =", np.polyval(nonreal, point.conjugate()))

# %% [markdown]
# **What to notice.** For the real cubic the two values are conjugates: `−25 − 15i` and `−25 + 15i`. For `z − i` they are `2 + 2i` and `2 − 4i`: not conjugates. The mirror rule needs real coefficients.

# %% [markdown]
# ## Step 9: the eigenvalues of a rotation
#
# The cell builds the rotation by an angle you choose, finds its eigenvalues from the trace and the determinant with the quadratic formula, compares with NumPy, checks the eigenvector `(1, −i)`, and draws what the rotation does to real directions.
#
# **Say it aloud:** "the rotation by theta has eigenvalues cos theta plus i sin theta and cos theta minus i sin theta: modulus one, angles plus and minus theta."
#
# **Predict first:** for 60°, write the trace, the determinant, the discriminant and the two eigenvalues.

# %%
degrees = 60.0   # <- edit me (try 90, 180, 0)
theta = math.radians(degrees)
R = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
trace, det = float(R[0, 0] + R[1, 1]), float(R[0, 0] * R[1, 1] - R[0, 1] * R[1, 0])
disc = trace ** 2 - 4 * det
by_formula = [(trace + cmath.sqrt(disc)) / 2, (trace - cmath.sqrt(disc)) / 2]
print("trace", round(trace, 6), " determinant", round(det, 6), " discriminant", round(disc, 6))
print("eigenvalues by the quadratic formula:", [tidy(v) for v in by_formula])
print("moduli:", [round(abs(v), 6) for v in by_formula], " angles:", [round(math.degrees(cmath.phase(v)), 4) for v in by_formula])
print("numpy.linalg.eigvals:", [tidy(v) for v in np.linalg.eigvals(R)])
v = np.array([1, -1j])
print("R v =", [tidy(e) for e in R @ v], "  lambda v =", [tidy(e) for e in by_formula[0] * v])
show(f066._rotation_eigen, degrees=degrees)

# %% [markdown]
# **What to notice.** Trace 1, determinant 1, discriminant −3, eigenvalues `0.5 ± 0.866025i`, both of modulus 1, at ±60°. `R v` equals `lambda v` for `v = (1, −i)`. In the right panel no grey arrow is moved along its own line. With `degrees = 180` the eigenvalues become the real number −1 twice and every arrow is moved along its own line, to the opposite side.

# %% [markdown]
# ## Step 9b.1: a right cyclic shift reveals the DFT basis
#
# Read the lesson's new DFT part through the four-number inverse first. The shift sends `(x0,x1,x2,x3)` to `(x3,x0,x1,x2)`. With `ω = cis(2π/4) = e^(2πi/4) = i`, column k of V is `(1,ω^k,ω^(2k),ω^(3k))`. The complex inner product conjugates the first argument. Therefore `V.conjugate().T @ V = 4I`, and the expansion coefficient of column k is `X_k/4`. X itself gives coordinates in the scaled basis whose columns are `v_k/4`.
#
# The cell checks every eigenvector with exact SymPy arithmetic, forms the Gram matrix, computes the hand DFT and inverse, and draws the four patterns.
#
# SymPy is a Python library for symbolic mathematics. With integer inputs and its exact imaginary unit `sp.I`, these calculations stay exact. `import sympy as sp` gives it the short name `sp`; `sp.Matrix` builds a matrix and `sp.eye(4)` builds the four-by-four identity. `.applyfunc(sp.expand)` distributes products in each entry, so terms cancel before printing: `I*(-2 + 2*I)` expands to `-2 - 2*I`. See the lesson's sources for the official SymPy documentation.
#
# The lesson obtains the vector entries by solving the shift rows: `v_1 = v_0/λ`, `v_2 = v_1/λ`, `v_3 = v_2/λ`, then `v_3 = λv_0`. A nonzero vector requires `λ ≠ 0` and `v_0 ≠ 0`; choose `v_0 = 1` to get `(1,λ^(−1),λ^(−2),λ^(−3))`, with `λ⁴ = 1`. A negative integer power means a power of the reciprocal. Since `cis(θ)cis(−θ) = 1`, a unit number's reciprocal is its conjugate. The four choices `λ = i^(−k)` therefore give the columns below.
#
# **Say it aloud:** “A right shift multiplies pattern k by cis of minus two pi k over four. The forward coefficient is its inner product with x; the inverse divides by four.”
#
# **Predict first:** list the four shift eigenvalues. For `[1,2,3,4]`, calculate all four coefficients by hand, then predict the recovered samples. Why must the off-diagonal Gram entries be zero?

# %%
import sympy as sp

S = sp.Matrix([[0, 0, 0, 1], [1, 0, 0, 0],
               [0, 1, 0, 0], [0, 0, 1, 0]])
V = sp.Matrix(4, 4, lambda n, k: sp.I ** (n * k))
print("S^4 = I:", S ** 4 == sp.eye(4))
for k in range(4):
    v = V[:, k]
    lam = sp.I ** (-k)
    print("k =", k, "eigenvalue", lam, "S v = lambda v:", S * v == lam * v)
print("conjugate Gram matrix:", (V.conjugate().T * V).tolist())
x = sp.Matrix([1, 2, 3, 4])
X = V.conjugate().T * x
print("exact DFT:", list(X))
print("exact inverse:", list((V * X / 4).applyfunc(sp.expand)))

show(f066._dft_basis)

# %% [markdown]
# **What to notice.** The eigenvalues are `1, −i, −1, i`, in this column order. Each check compares the matrix-vector product `S * v` with scalar multiplication `lam * v`. The conjugate Gram matrix is `4I`. Because the inner product is linear in its second argument, `⟨v_j,Σ_k a_k v_k⟩ = Σ_k a_k⟨v_j,v_k⟩ = 4a_j`. This gives independence and the inverse's division by four. The coefficients are `10, −2+2i, −2, −2−2i`, and the inverse recovers `1,2,3,4` exactly. Blue circles show real parts, orange squares imaginary parts. Columns 1 and 3 rotate in opposite directions. The lesson proves why the finite root sum gives orthogonality for every positive integer N; this cell checks N = 4.

# %% [markdown]
# ## Step 9b.2: compute the same DFT with loops, a matrix, and an FFT
#
# The three blocks implement the same convention. `cmath.rect(1,angle)` is `cis(angle) = e^(i·angle)`. The forward angle has a minus sign; the inverse angle has a plus sign and the inverse includes `1/N`. Either angle is zero when k or n is zero. NumPy calls this normalization `backward`. The lesson quotes and links the official documentation.
#
# Change `samples` to another list of four small numbers. The known hand-answer comparisons will then test that old answer and can become false; the comparisons between implementations and the inverse should still pass. The absolute bound is `1e-12` for these small inputs.
#
# **Say it aloud:** “The bin loop fixes k; the sample loop sums over n. Matrix row k stores those same factors. FFT computes the same DFT.”
#
# **Predict first:** which rows of the result should be complex? What happens if you omit the division by N in the loop inverse?

# %%
samples = [1, 2, 3, 4]  # <- edit me; keep four small values

# Route A: direct sums
import cmath
import math

x = samples
N = len(x)
X = []
for k in range(N):
    total = 0j
    for n in range(N):
        angle = -2 * math.pi * k * n / N
        pattern = cmath.rect(1.0, angle)
        total += x[n] * pattern
    X.append(total)
back = []
for n in range(N):
    total = 0j
    for k in range(N):
        angle = 2 * math.pi * k * n / N
        total += X[k] * cmath.rect(1.0, angle)
    back.append(total / N)
expected = [10, -2 + 2j, -2, -2 - 2j]
bound = 1e-12
print("loops vs hand, max error < 1e-12:", max(abs(a - b) for a, b in zip(X, expected)) < bound)
print("inverse vs input, max error < 1e-12:", max(abs(a - b) for a, b in zip(back, x)) < bound)

# Route B: a matrix product
import cmath
import math
import numpy as np

x = np.array(samples, dtype=np.complex128)
N = len(x)
V = np.array([[cmath.rect(1.0, 2 * math.pi * n * k / N)
               for k in range(N)] for n in range(N)])
F = V.conjugate().T
X = F @ x
back = V @ X / N
loop = np.array([sum(x[n] * cmath.rect(1.0, -2 * math.pi * k * n / N)
                     for n in range(N)) for k in range(N)])
expected = np.array([10, -2 + 2j, -2, -2 - 2j])
bound = 1e-12
print("matrix shape:", F.shape, "input/output shapes:", x.shape, X.shape)
print("matrix vs hand < 1e-12:", bool(np.max(np.abs(X - expected)) < bound))
print("matrix vs loops < 1e-12:", bool(np.max(np.abs(X - loop)) < bound))
print("inverse vs input < 1e-12:", bool(np.max(np.abs(back - x)) < bound))
print("V* V vs N I < 1e-12:", bool(np.max(np.abs(F @ V - N * np.eye(N))) < bound))
print("inner product <v1, v3> < 1e-12:", bool(abs(np.vdot(V[:, 1], V[:, 3])) < bound))

# Route C: numpy.fft
import cmath
import math
import numpy as np

x = np.array(samples, dtype=np.complex128)
N = len(x)
loop = np.array([sum(x[n] * cmath.rect(1.0, -2 * math.pi * k * n / N)
                     for n in range(N)) for k in range(N)])
F = np.array([[cmath.rect(1.0, -2 * math.pi * k * n / N)
               for n in range(N)] for k in range(N)])
fast = np.fft.fft(x, norm="backward")
bound = 1e-12
print("fft vs loops < 1e-12:", bool(np.max(np.abs(fast - loop)) < bound))
print("fft vs matrix < 1e-12:", bool(np.max(np.abs(fast - F @ x)) < bound))
print("fft vs hand < 1e-12:", bool(np.max(np.abs(fast - [10, -2 + 2j, -2, -2 - 2j])) < bound))
print("ifft vs input < 1e-12:", bool(np.max(np.abs(np.fft.ifft(fast, norm="backward") - x)) < bound))

# %% [markdown]
# **What to notice.** Every printed comparison is true for the initial input. We check against a separately computed hand answer, not only against a round trip. `@` performs NumPy matrix multiplication; `*` would multiply arrays entry by entry. The inverse checks retain imaginary parts, so discarding them cannot hide an error. The bounds describe these runs, not every possible input length and scale.

# %% [markdown]
# ## Step 9b.3: interpret bins and check Parseval
#
# For real samples, bin `N−k` is the conjugate of bin k. Bin 0 is the sum. A cosine with three whole cycles in sixteen samples is half of pattern 3 plus half of pattern 13, so each coefficient is 8. Parseval for this convention is `sum |x_n|² = sum |X_k|² / N`.
#
# For `x_n = A cos(2πkn/N)` with real scale A, a distinct pair has magnitudes `N|A|/2`, giving amplitude `|A| = 2|X_k|/N`. At k = 0 or at k = N/2 for even N, the partners coincide: the single coefficient has magnitude `N|A|`, giving `|A| = |X_k|/N`. At the latter bin, +N/2 and −N/2 cycles produce the same sequence `(−1)^n`; the alternating sample values +1 and −1 themselves differ.
#
# The cell checks the bin prediction, conjugate symmetry, reconstruction, and total squared size. It also checks the four-number energies using exact integers and a Fraction before using NumPy.
#
# **Say it aloud:** “The multiplier of pattern k is X sub k divided by N. Away from the bins that pair with themselves, a real cosine uses two oppositely rotating patterns.”
#
# **Predict first:** which bins are nonzero, and what is their value? What are the two sides of Parseval for the four integers? What energy do you predict for this cosine?

# %%
import numpy as np

N = 16
n = np.arange(N)
x = np.cos(2 * np.pi * 3 * n / N)
X = np.fft.fft(x, norm="backward")
bound = 1e-10
expected = np.zeros(N, dtype=np.complex128)
expected[3] = expected[13] = 8
partners = (-np.arange(N)) % N
print("bins with magnitude > 1e-10:", np.flatnonzero(np.abs(X) > bound).tolist())
print("X3 and X13 equal 8 within 1e-10:", bool(np.max(np.abs(X[[3, 13]] - 8)) < bound))
print("all bins match prediction within 1e-10:", bool(np.max(np.abs(X - expected)) < bound))
print("X0 equals sum within 1e-10:", bool(abs(X[0] - x.sum()) < bound))
print("conjugate pairs within 1e-10:", bool(np.max(np.abs(X[partners] - X.conjugate())) < bound))
print("reconstructed cosine within 1e-10:", bool(np.max(np.abs(np.fft.ifft(expected) - x)) < bound))

from fractions import Fraction
import numpy as np

x = [1, 2, 3, 4]
parts = [(10, 0), (-2, 2), (-2, 0), (-2, -2)]
input_energy = sum(value ** 2 for value in x)
bin_energy = [real ** 2 + imag ** 2 for real, imag in parts]
print("input squares:", [value ** 2 for value in x])
print("coefficient squared moduli:", bin_energy)
print("exact energies:", input_energy, Fraction(sum(bin_energy), len(x)))
for name, values, predicted_energy in [("four integers", np.array(x), 30),
                                      ("cosine", np.cos(2 * np.pi * 3 * np.arange(16) / 16), 8)]:
    X = np.fft.fft(values)
    left = np.sum(np.abs(values) ** 2)
    right = np.sum(np.abs(X) ** 2) / len(values)
    print(name, "Parseval difference < 1e-10:", bool(abs(left - right) < 1e-10))
    print(name, "sample energy equals", predicted_energy, "within 1e-10:",
          bool(abs(left - predicted_energy) < 1e-10))

# %% [markdown]
# **What to notice.** Only bins 3 and 13 exceed `1e-10`; both equal 8 within that bound. All conjugate partners match. The integer energies are both 30: coefficient squared moduli `100,8,4,8` sum to 120, then divide by 4. For the cosine the exact coefficient prediction gives `(64+64)/16 = 8`; the new comparison checks its sample energy against 8 within `1e-10`. Parseval preserves finite-vector squared size; it does not identify a physical quantity without sample units.

# %% [markdown]
# ## Step 9b.4: catch missing scale, conjugation, and leakage
#
# This cell deliberately computes two wrong results before repairing them. Then it compares three whole cycles with an editable cycle count. Negative frequency means rotation in the opposite direction: bin 13 is −3 cycles per sixteen-sample record. A noninteger cycle count can spread across many DFT bins, even with no noise.
#
# The figure shows the samples above their coefficient magnitudes. At n = 16, compare the orange cross required by repetition with the grey continuation of the original cosine.
#
# **Say it aloud:** “A finite DFT describes one repeating record. A noninteger cycle count does not fit the integer-bin grid.”
#
# **Predict first:** what list will an unscaled inverse produce? What false squared length does omitting conjugation give for `(1,i,−1,−i)`? With 3.5 cycles, will bins other than 3 and 13 contain energy above one squared sample unit?

# %%
off_grid_cycles = 3.5  # <- edit me; try 3.0, then 3.25

import sympy as sp
import numpy as np

V = sp.Matrix(4, 4, lambda n, k: sp.I ** (n * k))
X = sp.Matrix([10, -2 + 2 * sp.I, -2, -2 - 2 * sp.I])
print("inverse without 1/N:", list((V * X).applyfunc(sp.expand)))
print("after dividing by 4:", list((V * X / 4).applyfunc(sp.expand)))
v1 = V[:, 1]
print("wrong squared length without conjugation:", (v1.T * v1)[0])
print("correct squared length:", (v1.conjugate().T * v1)[0])
N = 16
n = np.arange(N)
signed_cycles = (N * np.fft.fftfreq(N)).astype(int)
print("signed cycles per record:", signed_cycles.tolist())
print("bin 13 means cycles:", int(signed_cycles[13]))
for cycles in [3.0, off_grid_cycles]:
    values = np.cos(2 * np.pi * cycles * n / N)
    X = np.fft.fft(values)
    active = np.flatnonzero(np.abs(X) > 1e-10).tolist()
    outside = [k for k in range(N) if k not in (3, 13)]
    outside_energy = np.sum(np.abs(X[outside]) ** 2) / N
    print("cycles", cycles, "bins > 1e-10:", active)
    print("energy outside bins 3, 13 > 1:", bool(outside_energy > 1))

show(f066._dft_leakage, cycles=off_grid_cycles, N=16)

# %% [markdown]
# **What to notice.** The wrong inverse gives `[4,8,12,16]`; dividing by four repairs it. Missing conjugation gives a false squared length of zero; the correct squared length is four. NumPy's signed labels put −3 at bin 13. At 3.5 cycles all sixteen magnitudes exceed `1e-10`, and energy outside bins 3 and 13 exceeds one. At 3 cycles only that pair is active. This is leakage in the finite representation, not evidence for sixteen separate physical oscillators. Changing the cycle count redraws the figure. The lesson's final part connects the same `cis(pθ) = e^(ipθ)` patterns to sinusoidal and rotary position encodings without assuming those frequencies form a DFT grid.

# %% [markdown]
# ## Step 10: trace is the sum and determinant is the product, with multiplicity
#
# The cell takes the lesson's 3-by-3 matrix, which has a repeated eigenvalue and too few eigenvectors, and compares trace and determinant with the sum and product of the eigenvalues NumPy returns.
#
# **Say it aloud:** "the trace is the sum of the eigenvalues counted with algebraic multiplicity; the determinant is their product."
#
# **Predict first:** the eigenvalues are 2, 2 and −1. What are the trace and the determinant? How many independent eigenvectors belong to 2?

# %%
A = np.array([[2.0, 1.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, -1.0]])   # <- edit me
values = np.linalg.eigvals(A)
print("eigenvalues:", [tidy(e) for e in values])
print("trace", float(np.trace(A)), "  sum of eigenvalues", tidy(values.sum()))
print("determinant", round(float(np.linalg.det(A)), 6), "  product of eigenvalues", tidy(np.prod(values)))
for value in sorted(set(round(float(e.real), 6) for e in values)):
    rank = int(np.linalg.matrix_rank(A - value * np.eye(3)))
    print(f"eigenvalue {value}: independent eigenvectors = 3 - rank = {3 - rank}")

# %% [markdown]
# **What to notice.** Trace 3 = 2 + 2 − 1 and determinant −4 = 2 × 2 × (−1): the eigenvalue 2 is counted twice. It has only one independent eigenvector, so the matrix has two eigenvector directions in a three-dimensional space and cannot be diagonalized. The identities hold anyway.

# %% [markdown]
# ## Step 11: complex eigenvalues of a recurrence mean oscillation
#
# The cell builds the matrix of gradient descent with momentum on `L(θ) = θ²/2`, with positive curvature `λ = 1` and unique minimum at zero. It reads modulus and angle of its eigenvalues from the determinant and the trace, iterates twelve steps, and draws the spiral and the oscillating sequence.
#
# In the nonreal-pair regime, `θ_k = ρ^k(A cos(kφ) + B sin(kφ))`. The starting state gives `A = 1` and `θ_1 = 1 − eta_lam`, hence `B = (θ_1 − ρ cos φ)/(ρ sin φ)`. Define `C = √(A² + B²)`. Cauchy–Schwarz bounds the cosine/sine combination by C, so the plotted envelope is `±Cρ^k`. This formula requires a nonreal pair; repeated real eigenvalues need a separate analysis.
#
# **Say it aloud:** "lambda to the k has modulus rho to the k and angle k phi: in coordinates from the eigenvector pair, the state turns by phi each step and scales by rho. Those coordinates need not preserve Euclidean lengths and angles in the plotted plane."
#
# **Predict first:** with `eta_lam = 0.5` and `beta = 0.9`: the determinant is β. What is the modulus of the eigenvalues? Will `theta` cross zero?

# %%
eta_lam = 0.5   # <- edit me (step size times curvature)
beta = 0.9      # <- edit me (momentum coefficient)
M = np.array([[1 - eta_lam, -eta_lam * beta], [1.0, beta]])
trace, det = float(M[0, 0] + M[1, 1]), float(M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0])
disc = trace ** 2 - 4 * det
print("trace", round(trace, 6), " determinant", round(det, 6), " discriminant", round(disc, 6))
if disc < 0:
    rho, phi = math.sqrt(det), math.acos(trace / (2 * math.sqrt(det)))
    print(f"complex pair: modulus {rho:.6f}, angle {math.degrees(phi):.4f} degrees, one full turn every {360 / math.degrees(phi):.4f} steps")
    A = 1.0
    B = (1 - eta_lam - rho * math.cos(phi)) / (rho * math.sin(phi))
    C = math.hypot(A, B)
    print(f"envelope constant C = {C:.6f}; step-four bound C*rho^4 = {C * rho ** 4:.6f}")
else:
    print("real eigenvalues:", round((trace + math.sqrt(disc)) / 2, 6), round((trace - math.sqrt(disc)) / 2, 6))
state = np.array([1.0, 0.0])
values = []
for _ in range(13):
    values.append(round(float(state[0]), 5))
    state = M @ state
print("theta_0 .. theta_12:", values)
show(f066._recurrence_oscillation, eta_lam=eta_lam, beta=beta, steps=60, real_case=(0.05, 0.5))

# %% [markdown]
# **What to notice.** Determinant 0.9, so the modulus is `√0.9 ≈ 0.948683` (six decimal places); angle 42.4502°, a full phase turn in about 8.48 steps, not an exact integer period. `theta` crosses zero between steps 1 and 2 and again between 5 and 6. The left panel is a spiral into the origin; the right panel is the same run as a sequence. For these defaults, `B = −2/√41` and `C = √(45/41) ≈ 1.047645`. At step four, `|θ_4| = 0.842` exceeds `ρ^4 = 0.81` but stays below `Cρ^4 ≈ 0.848593` (six decimal places). This is why the multiplier C is needed. The comparison curve uses `beta = 0.5, eta_lam = 0.05`: its eigenvalues are real and it decays without crossing zero.
#
# The plotted quantity is θ, not the loss. Choose δ with `cos δ = A/C` and `sin δ = B/C`; then `θ_k = Cρ^k cos(kφ − δ)`. For this loss, squaring gives `L_k = (C²/4)ρ^(2k)[1 + cos(2kφ − 2δ)]`. Thus the loss envelope scales by `ρ² = β`, and the phase increment doubles before integer sampling. Full turns are invisible at integer samples, so this need not give a sampled period exactly half as long. The formula applies to the nonreal pair. At `eta_lam = 4, beta = 1`, the repeated eigenvalue is −1 and the same initial state gives `θ_k = (−1)^k(2k+1)`: growing alternating values despite modulus one, as the lesson derives.

# %% [markdown]
# ## Step 12: one more picture, the eigenvalues moving in the complex plane
#
# This plot is not in the lesson. For a fixed momentum coefficient it computes the two eigenvalues of the recurrence matrix for many values of `eta_lam` and marks them in the complex plane, together with the circle of radius `√β` and the unit circle.
#
# **Say it aloud:** "while the eigenvalues are complex, their modulus is the square root of beta, so they travel along a circle of that radius."
#
# **Predict first:** as `eta_lam` grows from 0 to 4, where do the two eigenvalues start, where do they leave the real axis, and where do they return to it?

# %%
beta_plot = 0.9                          # <- edit me
sweep = np.linspace(0.0, 4.0, 161)       # <- edit me (values of eta * lambda)
upper, lower = [], []
for el in sweep:
    eig = np.linalg.eigvals(np.array([[1 - el, -el * beta_plot], [1.0, beta_plot]]))
    eig = sorted(eig, key=lambda e: (e.imag, e.real))
    lower.append(eig[0])
    upper.append(eig[1])
upper, lower = np.array(upper), np.array(lower)
fig, ax = plt.subplots(figsize=(7.5, 7.0))
turn = np.linspace(0, 2 * np.pi, 400)
ax.plot(np.cos(turn), np.sin(turn), color="black", linewidth=1.0, label="unit circle (modulus 1)")
ax.plot(math.sqrt(beta_plot) * np.cos(turn), math.sqrt(beta_plot) * np.sin(turn), color="#777777", linestyle=":",
        linewidth=1.5, label="circle of radius sqrt(beta)")
ax.scatter(upper.real, upper.imag, c=sweep, cmap="cividis", marker="o", s=22, label="one eigenvalue")
points = ax.scatter(lower.real, lower.imag, c=sweep, cmap="cividis", marker="s", s=22, label="the other eigenvalue")
fig.colorbar(points, ax=ax, label="eta * lambda", shrink=0.8)
ax.axhline(0, color="black", linewidth=0.6)
ax.axvline(0, color="black", linewidth=0.6)
ax.set_aspect("equal")
ax.set_xlabel("real part")
ax.set_ylabel("imaginary part")
ax.set_title(f"Eigenvalues of the momentum recurrence, beta = {beta_plot:g}")
ax.legend(loc="upper left", fontsize=8)
plt.show()
complex_range = [float(el) for el in sweep if (1 - el + beta_plot) ** 2 < 4 * beta_plot]
print("complex eigenvalues for eta*lambda from", round(min(complex_range), 3), "to", round(max(complex_range), 3))
print("largest modulus at eta*lambda = 4:", round(float(max(abs(upper[-1]), abs(lower[-1]))), 6))

# %% [markdown]
# **What to notice.** At `eta_lam = 0` the eigenvalues are 1 and β on the real axis. They move toward each other, meet near `√β`, leave the real axis, and travel along the dotted circle as a conjugate pair (round markers above, square markers below). They meet again near `−√β` and split along the real axis; one of them then heads for −1. For `beta = 0.9` the pair is complex, on this grid of values, for `eta_lam` from 0.025 to 3.775 (the exact ends are `(1 ± √β)²`, about 0.003 and 3.797), and at `eta_lam = 4` one eigenvalue has modulus 1.5, above 1: the recurrence diverges there, past the limit `2 + 2β = 3.8` stated in the lesson's sources.

# %% [markdown]
# ## Try it 1
#
# By hand: compute `(2 − 3i)(1 + 4i)` and its modulus squared. Then run the cell.

# %%
answer = (2 - 3j) * (1 + 4j)
print("product:", answer, "  |product|^2 =", answer.real ** 2 + answer.imag ** 2, "  13 * 17 =", 13 * 17)

# %% [markdown]
# **Worked answer.** `2 + 8i − 3i − 12i² = 14 + 5i`. `|2 − 3i|² = 13`, `|1 + 4i|² = 17`, and `13 × 17 = 221 = 14² + 5²`.

# %% [markdown]
# ## Try it 2
#
# Find all fourth roots of −16 by hand from the polar form. The cell lists them.

# %%
for j in range(4):
    root = cmath.rect(2.0, (math.pi + 2 * math.pi * j) / 4)
    print(f"angle {45 + 90 * j} degrees: {tidy(root)}   fourth power {tidy(root ** 4)}")

# %% [markdown]
# **Worked answer.** −16 has modulus 16 and angle 180°. The roots have modulus 2 and angles 45°, 135°, 225°, 315°: `±√2 ± √2 i`, with `√2 ≈ 1.414214`. None is real.

# %% [markdown]
# ## Try it 3
#
# Factor `z³ − z² + 2` completely by hand: find an integer root, divide it out, solve the quadratic. The cell does the same steps.

# %%
p3 = [1, -1, 0, 2]
row = [p3[0]]
for coefficient in p3[1:]:
    row.append(coefficient + (-1) * row[-1])
print("division by z + 1:", row[:-1], " remainder", row[-1])
d3 = row[1] ** 2 - 4 * row[0] * row[2]
print("discriminant", d3, " roots", tidy((-row[1] + cmath.sqrt(d3)) / 2), tidy((-row[1] - cmath.sqrt(d3)) / 2))

# %% [markdown]
# **Worked answer.** `p(−1) = −1 − 1 + 2 = 0`. Division row `1, −2, 2, 0`: quotient `z² − 2z + 2` with roots `1 ± i`. So `z³ − z² + 2 = (z + 1)(z − (1 + i))(z − (1 − i))`. Sum of roots 1 = minus the coefficient of `z²`.

# %% [markdown]
# ## Try it 4
#
# The matrix `[[0, −2], [2, 0]]` has trace 0 and determinant 4. Without solving for eigenvectors, give its eigenvalues, their modulus and angle, and say what the matrix does to the plane.

# %%
A2 = np.array([[0.0, -2.0], [2.0, 0.0]])
eig2 = np.linalg.eigvals(A2)
print("eigenvalues:", [tidy(e) for e in eig2], " moduli:", [round(float(abs(e)), 6) for e in eig2],
      " angles:", [round(math.degrees(cmath.phase(e)), 4) for e in eig2])
print("A (1, 0) =", (A2 @ np.array([1.0, 0.0])).tolist())

# %% [markdown]
# **Worked answer.** `t² − 0t + 4 = 0` gives `t = ±2i`: modulus 2, angles ±90°. The matrix turns every vector a quarter turn and doubles its length: `(1, 0)` goes to `(0, 2)`.

# %% [markdown]
# ## Try it 5
#
# Eliminate the velocity: `ηv_k = θ_(k−1) − θ_k`, so `θ_(k+1) = (1 − ηλ)θ_k − β(θ_(k−1) − θ_k) = tr(M)θ_k − det(M)θ_(k−1)`. From `θ_0 = 1`, `v_0 = 0`, the first step is `θ_1 = 1 − ηλ`.
#
# Momentum with `eta_lam = 1` and `beta = 0.5`. By hand: trace, determinant, discriminant, modulus and angle of the eigenvalues, and the first six values of theta from `theta_0 = 1`, `v_0 = 0`.

# %%
tr5, det5 = 1 - 1.0 + 0.5, 0.5
lam5 = (tr5 + cmath.sqrt(tr5 ** 2 - 4 * det5)) / 2
print("trace", tr5, " determinant", det5, " discriminant", tr5 ** 2 - 4 * det5)
print("eigenvalue", tidy(lam5), " modulus", round(abs(lam5), 6), " angle", round(math.degrees(cmath.phase(lam5)), 4), "degrees")
seq = [1.0, 0.0]
for _ in range(4):
    seq.append(tr5 * seq[-1] - det5 * seq[-2])
print("theta_0 .. theta_5:", seq)

# %% [markdown]
# **Worked answer.** Trace 0.5, determinant 0.5, discriminant −1.75. Eigenvalues `0.25 ± 0.661438i`, modulus `√0.5 ≈ 0.707107` (six decimal places), angle 69.2952°. Values `1, 0, −0.5, −0.25, 0.125, 0.1875`. Plain gradient descent with `eta_lam = 1` would be at 0 after one step and stay there; momentum makes this direction oscillate.

# %% [markdown]
# ## Try it 6: predict a pulse, then test the shift theorem
#
# By hand, transform `[0,1,0,0]`, recover it, and check Parseval. Then predict what a right shift does to each coefficient. The cell compares a direct DFT with NumPy on a pulse, a constant list, and an alternating list; it checks the shift, inverse, and energy with bound `1e-10`.
#
# In `[x[-1], *x[:-1]]`, `x[-1]` selects the last entry and `x[:-1]` selects every earlier entry. The star unpacks those earlier entries into separate list slots. For `[1,2,3,4]` the result is `[4,1,2,3]`; omitting the star would make `[4,[1,2,3]]`. This is list unpacking, not multiplication.
#
# **Say it aloud:** “A right shift multiplies coefficient k by cis of minus two pi k over N; it preserves the magnitude.”
#
# **Predict first:** can a constant list alone detect a reversed phase sign? Which of the other inputs will expose that error?

# %%
import cmath
import math
import numpy as np

def direct_dft(values):
    N = len(values)
    return np.array([sum(values[n] * cmath.rect(1.0, -2 * math.pi * k * n / N)
                         for n in range(N)) for k in range(N)])

bound = 1e-10
for values in [[0, 1, 0, 0], [2, 2, 2, 2], [1, -1, 1, -1]]:
    x = np.array(values, dtype=np.complex128)
    N = len(x)
    X = direct_dft(x)
    shifted = np.array([x[-1], *x[:-1]])
    phases = np.array([cmath.rect(1.0, -2 * math.pi * k / N) for k in range(N)])
    print("input", values)
    print("  direct vs fft < 1e-10:", bool(np.max(np.abs(X - np.fft.fft(x))) < bound))
    print("  shift theorem < 1e-10:", bool(np.max(np.abs(direct_dft(shifted) - phases * X)) < bound))
    print("  inverse < 1e-10:", bool(np.max(np.abs(np.fft.ifft(X) - x)) < bound))
    print("  Parseval < 1e-10:", bool(abs(np.sum(np.abs(x)**2) - np.sum(np.abs(X)**2)/N) < bound))

# %% [markdown]
# **Worked answer / What to notice.** The pulse has coefficients `(1,−i,−1,i)`: every forward sum selects the factor at sample slot 1. Its inverse sums are `(0,4,0,0)`, then division by four recovers the input. Input energy is 1, coefficient squared sizes sum to 4, and `4/4 = 1`. The right-shift prediction is `Y_k = cis(−2πk/N) X_k = e^(−2πik/N) X_k`, from the eigenvalues. All four checks pass for all three inputs. A constant list uses only bin 0, where either sign gives 1. The displaced pulse exposes a reversed sign; the alternating list has only the self-conjugate bin 2 and also cannot distinguish the signs. Try a left shift while keeping the old right-shift formula: the pulse should fail. Then repair the formula's sign. The lesson's Problems 8 and 9 show every hand step and derive the shift rule.

# %% [markdown]
# ## Clean up
#
# The pictures were written to a temporary folder. This cell removes it.

# %%
shutil.rmtree(TMP)
print("temporary folder removed:", not TMP.exists())
