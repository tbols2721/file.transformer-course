# 075 Complex inner products, normal spectra, and eigenpair residuals

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each formula, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it. Three small objects are used from start to finish: the vectors `u = (1, i)` and `v = (i, 1)`, and the matrix `H = [[2, i], [−i, 2]]`. Keep your hand calculations for them.

## Prerequisites

[018 complex arithmetic](../../lessons/02_algebra/018_complex_numbers_and_rotations.md) supplies conjugation, modulus and phase. [025 bases and nullspaces](../../lessons/03_linear_algebra/025_spaces_bases_rank_and_nullspace.md) supplies finite-dimensional field algebra; [027 orthogonality](../../lessons/03_linear_algebra/027_orthogonality_least_squares_and_qr.md) supplies the real projection picture. [065 determinants](../../lessons/08_deeper_linear_algebra/065_determinants_from_multilinearity.md) already works over R or C, and [066 roots and eigenvalues](../../lessons/08_deeper_linear_algebra/066_complex_roots_factorization_and_eigenvalues.md) proves complex eigenvalue existence. We reuse that existence proof. [063 rounding](../../lessons/07_scientific_python/063_floating_point_rounding_and_error.md), [064 numerical contracts](../../lessons/07_scientific_python/064_numpy_dtypes_ownership_and_numerical_contracts.md), and [069 perturbations](../../lessons/08_deeper_linear_algebra/069_singular_value_perturbations_and_uncertainty_aware_rank.md) explain why exact identities and computed diagnostics need different claims.

Unless stated otherwise, n≥1, vectors are columns in C^n, and matrices are square n×n. Zero vectors are valid inputs to addition and inner products, but cannot be normalized. The empty space has no unit vector or eigenpair of the kind studied here. We use finite sums, not complex integration or an infinite-dimensional spectral theorem.

## Learning goals

Construct complex inner products, adjoints, orthogonal projections and unitary bases. Prove Hermitian and normal spectral decompositions using eigenvalue existence and invariant complements. Derive the exact minimal unstructured complex perturbation making a proposed eigenpair true. Determine when a residual bounds eigenvalue distance or a subspace error, including the separation and field assumptions. Explain a nonnormal example with arbitrarily small residual but fixed eigenvalue distance. Keep computed diagnostics conditional on their arithmetic and represented inputs.

## Mental model

A complex coordinate has two real components, but its squared length is one nonnegative real number: |a+ib|²=a²+b². Conjugation in a dot product produces that length. Omitting conjugation can make a nonzero vector appear to have zero squared length.

An eigenpair residual asks how far `Ax` is from `rho x`. It measures a mismatch of two vectors. We can repair that mismatch by changing the matrix, and can calculate the smallest unrestricted change. To turn the same mismatch into a distance from rho to an eigenvalue, we need geometry of the original matrix. A normal matrix has an orthonormal eigenbasis; a general matrix may have strongly coupled directions. A small backward change therefore has different forward implications in those two settings.

## Speaking the language

| Notation | Spoken reading | Meaning |
| --- | --- | --- |
| z̄ | “z bar” | Complex conjugate; a−ib when z=a+ib |
| x\* | “x star” | Conjugate transpose, a row when x is a column |
| ⟨u,v⟩=u\*v | “inner product of u and v” | Sum of conjugate(u_j) v_j; conjugate-linear in u |
| A\* | “A adjoint” or “A star” | Conjugate transpose of A, not ordinary transpose Aᵀ |
| ||x||₂ | “two norm of x” | sqrt(x\*x), the Euclidean length |
| Q\*Q=I | “Q star Q equals identity” | Orthonormal columns; square Q is unitary |
| A=A\* | “A equals its adjoint” | Hermitian, the complex version of real symmetric |
| A\*A=AA\* | “A star A equals A A star” | Normal; this is weaker than Hermitian |
| P_S | “projector onto S” | Orthogonal projection onto a stated subspace |
| r=Ax−rho x | “eigenpair residual” | Vector mismatch for candidate scalar rho and vector x |
| dist(rho,σ(A)) | “distance to the spectrum” | Minimum |rho−lambda| over the finite eigenvalues of A |
| sep | “separation” | Positive distance from rho to every excluded eigenvalue |
| lambda, rho | “lambda”, “rho” | Exact eigenvalue and proposed scalar, respectively |
| theta, beta, gamma | “theta”, “beta”, “gamma” | Line angle, relative phase angle, and a unit-modulus phase scalar |
| E, E_0 | “E”, “E sub zero” | A matrix perturbation and the constructed minimizer |
| epsilon_r, L | “epsilon sub r”, “L” | A supplied residual-evaluation error bound and positive vector-norm lower bound |

The symbol σ(A) here denotes the **spectrum**, the set of eigenvalues. It is not the list of singular values often written sigma_j in lesson 069. “Normal” is a matrix identity, not a probability distribution or a statement that a vector has norm one. A complex inner product can be complex; its self-product and its norm are real.

## Construct the conjugated geometry

Define `⟨u,v⟩=Σ_j ū_j v_j`. Expanding finite sums proves

`⟨au+bw,v⟩=ā⟨u,v⟩+b̄⟨w,v⟩`,

`⟨u,av+bw⟩=a⟨u,v⟩+b⟨u,w⟩`, and `⟨v,u⟩=overline(⟨u,v⟩)`.

Also `⟨u,u⟩=Σ|u_j|²≥0`, with equality precisely when all coordinates vanish. These properties explain why we conjugate the first slot. Other books sometimes conjugate the second slot; their projection formulas must change with that convention. We consistently use the first-slot convention.

For u≠0, choose `c=⟨u,v⟩/⟨u,u⟩` and put w=v−cu. Linearity in the second slot gives ⟨u,w⟩=0. Conjugate symmetry gives ⟨w,u⟩=0, so expansion yields

`||v||₂²=|c|²||u||₂²+||w||₂²`.

Substituting c and using nonnegativity proves **Cauchy–Schwarz**:

`|⟨u,v⟩|≤||u||₂||v||₂`.

If u=0 the inequality holds directly. For u≠0 equality holds exactly when w=0, that is, v is a scalar multiple of u; v=0 is allowed. This same expansion proves Pythagoras for any orthogonal pair. It also proves the triangle inequality: expand ||u+v||², bound its real cross term by 2|⟨u,v⟩|, and apply Cauchy–Schwarz to obtain ||u+v||≤||u||+||v||.

For a unit q, the projection of v onto its complex line is `q(q*v)`. It is the closest point on that line. Indeed, for any d∈C,

`v−dq=[v−q(q*v)]+q(q*v−d)`

is an orthogonal sum, whose squared norm is `||v−q(q*v)||²+|q*v−d|²`. The minimum is attained uniquely at d=q\*v. The coefficient is generally complex: replacing it by its real part changes the optimization problem.

### A nonzero vector with zero bilinear self-product

Take u=(1,i), v=(i,1). Then u\*u=2, v\*v=2 and u\*v=i−i=0. Their ordinary transposed products give uᵀu=1+i²=0 and uᵀv=2i. The first value cannot be a positive length squared. The second declares a correctly orthogonal pair nonorthogonal. For q=u/sqrt(2), projecting u using qᵀu would return zero, although u already lies in q's line.

Multiplying a unit q by any complex gamma with |gamma|=1 does not change its projector: `(gamma q)(gamma q)*=q q*`. It changes the coordinate coefficient to conjugate(gamma)q\*v, exactly compensating for the phase in the basis vector. A displayed phase is not a new eigenspace.

### Step by step: the length of a complex vector, done wrongly and then rightly

This part needs three facts from [lesson 018](../02_algebra/018_complex_numbers_and_rotations.md). A complex number is `z = a + bi` with real numbers `a` (the real part) and `b` (the imaginary part), and `i·i = −1`. Its **conjugate** is `z̄ = a − bi`: the same real part, the imaginary part with the sign changed. Its **modulus** `|z| = √(a² + b²)` is its distance from 0 in the plane. The fact that connects them is `z̄·z = a² + b² = |z|²`.

**Say it aloud.**

- `z̄` is read "z bar" or "the conjugate of z". In code it is `z.conjugate()`.
- `|z|` is read "the modulus of z" or "the absolute value of z". In code it is `abs(z)`.
- `⟨u,v⟩ = Σ_j ū_j v_j` is read "the inner product of u and v equals the sum over j of u-j-bar times v-j".
- `u*` is read "u star". It is the row of conjugated entries of `u`. So `u*v` is read "u star v" and means the same number as `⟨u,v⟩`.
- `‖u‖₂ = √(u*u)` is read "the two-norm of u is the square root of u star u".
- "Conjugate-linear in the first slot" is read as it is written. It means: a scalar pulled out of the first slot comes out conjugated.
- `|⟨u,v⟩| ≤ ‖u‖‖v‖` is read "the modulus of the inner product of u and v is at most the norm of u times the norm of v". Its name is the Cauchy–Schwarz inequality.

**How to think about it.** Ask what a length has to be. It has to be a real number, it has to be zero only for the zero vector, and it must not change when every entry is multiplied by the same number of modulus 1 (that multiplication turns each entry in its own plane and stretches nothing).

For one complex number the length is `|z|`, and `|z|² = z̄·z`. The product `z·z`, without the bar, is a different thing: it is another complex number, at twice the angle. For `z = 3 + 4i` it is `−7 + 24i`. That is not a size.

A complex vector is a list of complex numbers. Its squared length is the sum of the squared sizes of its entries, `Σ|u_j|² = Σ ū_j u_j`. The bar is there because the size of each entry needs it. Without the bar, the squares of different entries can point in opposite directions in the plane and cancel. The lesson's vector `u = (1, i)` is the smallest example: `1² = 1` and `i² = −1` cancel to 0, although the vector is not zero.

Once squared length is `u*u`, the inner product of two different vectors has to be `u*v`, with the same bar in the same place, so that the inner product of a vector with itself is its squared length. "Orthogonal" then means `u*v = 0`.

**Picture.**

![Two panels. Left: the complex plane with an arrow from 0 to 3 + 4i, a dashed arrow to its mirror image 3 − 4i below the real axis, and dotted lines marking the legs 3 and 4 of a right triangle; the length is 5. Right: two rows of arrows along a real axis. In the upper row an arrow goes from 0 to 1 and a second arrow comes back from 1 to 0, ending at a diamond at 0. In the lower row two arrows of length 1 follow each other and end at a diamond at 2.](../../figures/075_conjugate_length.png)

Look first at the left panel. The solid arrow is `z = 3 + 4i`: 3 to the right, 4 up. Its length is 5, by Pythagoras on the dotted legs. The dashed arrow is the conjugate `3 − 4i`, the mirror image in the horizontal axis. The title states the two products: `z·z = −7 + 24i`, which is not a length, and `z̄·z = 25`, which is the length squared.

Now the right panel. It shows the two ways of adding up the entries of `u = (1, i)`. Upper row: without the conjugate, term 0 is `1·1 = 1` (an arrow to the right) and term 1 is `i·i = −1` (an arrow back to the left). The sum ends at 0. Lower row: with the conjugate, term 0 is `1̄·1 = 1` and term 1 is `ī·i = (−i)(i) = 1`. Both arrows point right and the sum ends at 2. The second row is the squared length; the first row is the error this section is about.

**By hand, every step.** One complex number first: `z = 3 + 4i`.

1. The conjugate changes the sign of the imaginary part: `z̄ = 3 − 4i`.
2. `z·z = (3 + 4i)(3 + 4i)`. Multiply out the four products: `3·3 = 9`, `3·4i = 12i`, `4i·3 = 12i`, `4i·4i = 16i² = −16`.
3. Add: `9 − 16 = −7` and `12i + 12i = 24i`. So `z·z = −7 + 24i`.
4. `z̄·z = (3 − 4i)(3 + 4i)`. The four products: `9`, `12i`, `−12i`, `−16i² = +16`.
5. Add: `9 + 16 = 25` and `12i − 12i = 0`. So `z̄·z = 25`.
6. `|z| = √25 = 5`. Check with Pythagoras: `√(3² + 4²) = √25 = 5`.

**In Python, line by line.**

<!-- run:075-01 -->
```python
z = 3 + 4j                      # Python writes the imaginary unit as j
print("z            =", z)
print("real part    =", z.real)
print("imaginary    =", z.imag)
print("conjugate    =", z.conjugate())
print("z * z        =", z * z)
print("conj(z) * z  =", z.conjugate() * z)
print("abs(z)       =", abs(z))
print("abs(z)**2    =", abs(z) ** 2)
```
<!-- out:075-01 -->
```text
z            = (3+4j)
real part    = 3.0
imaginary    = 4.0
conjugate    = (3-4j)
z * z        = (-7+24j)
conj(z) * z  = (25+0j)
abs(z)       = 5.0
abs(z)**2    = 25.0
```

- Line 1: Python writes the imaginary unit as `j`, so `3 + 4j` is `3 + 4i`. The `j` must follow a number: `4j`, and for the unit itself `1j`.
- Lines 3 and 4: `.real` and `.imag` are the two real numbers, stored as floats.
- Line 5: `.conjugate()` returns `3 − 4i`.
- Line 6: `z * z` is `−7 + 24i`, as in step 3.
- Line 7: `z.conjugate() * z` is `25 + 0j`. The value is real, but the type is still complex.
- Lines 8 and 9: `abs(z)` is the modulus 5, a float.

**By hand, every step.** Now the vector `u = (1, i)`, the wrong way and the right way.

1. Entry 0 is `1`. Entry 1 is `i`.
2. **Wrong way**, no conjugate: `u₀·u₀ + u₁·u₁ = 1·1 + i·i`.
3. `1·1 = 1`. `i·i = −1`.
4. Sum: `1 + (−1) = 0`. A nonzero vector would have "squared length" 0. This cannot be a length.
5. **Right way**, with the conjugate: `ū₀·u₀ + ū₁·u₁`.
6. `ū₀ = 1` (a real number is its own conjugate), so `ū₀·u₀ = 1·1 = 1`.
7. `ū₁ = −i`, so `ū₁·u₁ = (−i)(i) = −i² = −(−1) = 1`.
8. Sum: `1 + 1 = 2`. So `‖u‖² = 2` and `‖u‖ = √2 ≈ 1.4142`.
9. Check against the sizes of the entries: `|1|² + |i|² = 1 + 1 = 2`. Same number.

**In Python, line by line.**

<!-- run:075-02 -->
```python
u = [1 + 0j, 0 + 1j]            # the vector (1, i)

wrong = 0
for entry in u:
    square = entry * entry
    print(f"entry {entry}: entry * entry = {square}")
    wrong = wrong + square
print("sum without conjugate =", wrong)

right = 0
for entry in u:
    square = entry.conjugate() * entry
    print(f"entry {entry}: conj(entry) * entry = {square}")
    right = right + square
print("sum with conjugate    =", right)
print("length                =", right.real ** 0.5)
```
<!-- out:075-02 -->
```text
entry (1+0j): entry * entry = (1+0j)
entry 1j: entry * entry = (-1+0j)
sum without conjugate = 0j
entry (1+0j): conj(entry) * entry = (1+0j)
entry 1j: conj(entry) * entry = (1+0j)
sum with conjugate    = (2+0j)
length                = 1.4142135623730951
```

- Line 1: the vector as a plain list of two complex numbers. `1 + 0j` is the number 1 stored as complex; `0 + 1j` is `i`.
- Lines 3 to 8: the wrong sum. Each entry is multiplied by itself. The printed terms are `1` and `−1`, and the sum is `0j`.
- Lines 10 to 15: the right sum. Each entry is multiplied by its conjugate. Both terms are `1` and the sum is `2`.
- Line 16: the sum is stored as the complex number `(2+0j)`, so `.real` takes the float 2.0 before the square root.

**By hand, every step.** The inner product of two different vectors, and the order of the slots. Take `u = (1, i)` and `w = (2 − i, 3i)`.

1. `⟨u, w⟩ = ū₀w₀ + ū₁w₁`. The bar is on the entries of the **first** vector.
2. `ū₀w₀ = 1·(2 − i) = 2 − i`.
3. `ū₁w₁ = (−i)(3i) = −3i² = 3`.
4. Sum: `⟨u, w⟩ = 2 − i + 3 = 5 − i`.
5. Now swap the slots: `⟨w, u⟩ = w̄₀u₀ + w̄₁u₁`.
6. `w̄₀ = 2 + i`, so `w̄₀u₀ = (2 + i)·1 = 2 + i`.
7. `w̄₁ = −3i`, so `w̄₁u₁ = (−3i)(i) = −3i² = 3`.
8. Sum: `⟨w, u⟩ = 5 + i`. This is the conjugate of `5 − i`. Swapping the slots conjugates the result, as the lesson states: `⟨v,u⟩ = overline(⟨u,v⟩)`.
9. The lesson's orthogonal pair: `u = (1, i)`, `v = (i, 1)`. `⟨u, v⟩ = 1·i + (−i)·1 = i − i = 0`. They are orthogonal.
10. The same pair without the bar: `uᵀv = 1·i + i·1 = 2i`. The unconjugated product says "not orthogonal". It is wrong.

**In Python, line by line.**

<!-- run:075-03 -->
```python
import numpy as np

u = np.array([1, 1j])
v = np.array([1j, 1])

print("np.dot(u, u)       =", np.dot(u, u))
print("u @ u              =", u @ u)
print("np.vdot(u, u)      =", np.vdot(u, u))
print("u.conj() @ u       =", u.conj() @ u)
print("np.linalg.norm(u)  =", np.linalg.norm(u))
print()
print("np.vdot(u, v)      =", np.vdot(u, v), "  <- the inner product: u and v are orthogonal")
print("np.dot(u, v)       =", np.dot(u, v), " <- no conjugate: not an inner product")
print()
w = np.array([2 - 1j, 3j])
print("np.vdot(u, w)      =", np.vdot(u, w))
print("np.vdot(w, u)      =", np.vdot(w, u), " <- the conjugate of the line above")
```
<!-- out:075-03 -->
```text
np.dot(u, u)       = 0j
u @ u              = 0j
np.vdot(u, u)      = (2+0j)
u.conj() @ u       = (2+0j)
np.linalg.norm(u)  = 1.4142135623730951

np.vdot(u, v)      = 0j   <- the inner product: u and v are orthogonal
np.dot(u, v)       = 2j  <- no conjugate: not an inner product

np.vdot(u, w)      = (5-1j)
np.vdot(w, u)      = (5+1j)  <- the conjugate of the line above
```

- Lines 3 and 4: NumPy arrays of complex numbers. Their `dtype` is `complex128`: two 64-bit floats per entry.
- Line 6: `np.dot(u, u)` does not conjugate. NumPy's documentation says so: for one-dimensional arrays it is the "inner product of vectors (without complex conjugation)" (source 2). The result is the wrong value 0.
- Line 7: `u @ u` is the same operation as `np.dot` here, and is wrong in the same way.
- Line 8: `np.vdot(u, u)` conjugates its **first** argument (source 1: "if the first argument is complex, it is replaced by its complex conjugate"). That is this lesson's convention. The result is 2.
- Line 9: `u.conj() @ u` writes the conjugate out. It is the code form of `u*u`.
- Line 10: `np.linalg.norm(u)` uses moduli and returns `√2`. It is the safe way to get a length.
- Lines 12 and 13: the orthogonal pair. `np.vdot` gives 0; `np.dot` gives `2j`.
- Lines 16 and 17: swapping the arguments of `np.vdot` conjugates the result, `5 − i` and `5 + i`, as in steps 4 and 8.

**Common mistake.** Writing `x @ x`, `np.dot(x, x)` or `x.T @ x` for a squared length. For real arrays they are right, so code that was correct for years becomes wrong, silently, the day a complex array arrives. No error is raised. The result can be zero, negative or complex. Repair: `np.vdot(x, x).real`, or `np.linalg.norm(x) ** 2`.

**Common mistake.** Putting the conjugate in the other slot and mixing formulas from two books. Many physics texts conjugate the first slot (as here and as `np.vdot`); many mathematics texts conjugate the second. Both are consistent on their own. The inner product of a vector with itself is the same in both. The inner product of two different vectors differs by a conjugate, and a projection coefficient copied from a book with the other convention is wrong. In this lesson the coefficient of `v` along a unit `q` is `q*v`, with `q` conjugated.

**How to think about it.** Projection. In [lesson 022](../03_linear_algebra/022_dot_products_norms_and_projections.md) the part of a real vector `v` along `u` is `c·u` with `c = (u·v)/(u·u)`. The complex formula is the same with the conjugated product: `c = ⟨u,v⟩/⟨u,u⟩`. The coefficient `c` can now be a complex number. The remainder `w = v − cu` is orthogonal to `u`, and Pythagoras holds: `‖v‖² = |c|²‖u‖² + ‖w‖²`.

**By hand, every step.** Complete the Cauchy–Schwarz argument above for `u ≠ 0`.

1. The denominator of `c` is `⟨u,u⟩ = ‖u‖² > 0`, a positive real number. Taking squared moduli gives `|c|² = |⟨u,v⟩|²/‖u‖⁴`.
2. Substitute this into Pythagoras and cancel one factor `‖u‖²`: `‖v‖² = |⟨u,v⟩|²/‖u‖² + ‖w‖²`.
3. Drop the nonnegative term `‖w‖²`: `‖v‖² ≥ |⟨u,v⟩|²/‖u‖²`.
4. Multiply by the positive number `‖u‖²`, which preserves the inequality: `‖u‖²‖v‖² ≥ |⟨u,v⟩|²`.
5. Take nonnegative square roots: `‖u‖‖v‖ ≥ |⟨u,v⟩|`. Read this as “the product of the lengths bounds the modulus of the inner product.” Equality holds exactly when the dropped remainder is zero. If `u = 0`, both sides are zero and no division is needed.

**By hand, every step.** Project `v = (2, 0)` on `u = (1, i)`. (This is the lesson's exercise 2.)

1. `⟨u, v⟩ = ū₀v₀ + ū₁v₁ = 1·2 + (−i)·0 = 2`.
2. `⟨u, u⟩ = 2` (computed above).
3. `c = 2/2 = 1`.
4. Projection: `c·u = (1, i)`.
5. Remainder: `w = v − cu = (2 − 1, 0 − i) = (1, −i)`.
6. Check orthogonality: `⟨u, w⟩ = 1·1 + (−i)(−i) = 1 + i² = 1 − 1 = 0`.
7. Check Pythagoras: `|c|²‖u‖² = 1·2 = 2`; `‖w‖² = |1|² + |−i|² = 2`; sum `4`. And `‖v‖² = |2|² + 0 = 4`. Equal.
8. Check Cauchy–Schwarz: `|⟨u,v⟩| = 2`, and `‖u‖‖v‖ = √2·2 ≈ 2.828`. `2 ≤ 2.828` holds.
9. Now the error. Let `q = u/√2` and project `u` on its own line. Right: `q(q*u)`, with `q*u = ⟨u,u⟩/√2 = 2/√2 = √2`, so `q·√2 = u`. The vector is returned unchanged, as it must be: it is already on the line.
10. Wrong: `q(qᵀu)`, with `qᵀu = (1·1 + i·i)/√2 = 0/√2 = 0`. The "projection" is the zero vector. A vector on the line was projected to nothing.

**In Python, line by line.**

<!-- run:075-04 -->
```python
import numpy as np

u = np.array([1, 1j])
v = np.array([2, 0j])

c = np.vdot(u, v) / np.vdot(u, u)        # <u, v> / <u, u>
p = c * u                                # the part of v along u
w = v - p                                # what is left
print("coefficient c      =", c)
print("projection c*u     =", p)
print("remainder w        =", w)
print("<u, w>             =", np.vdot(u, w))
print("|c|^2 |u|^2 + |w|^2 =", abs(c) ** 2 * np.vdot(u, u).real + np.vdot(w, w).real,
      "  and |v|^2 =", np.vdot(v, v).real)
print("Cauchy-Schwarz:    ", abs(np.vdot(u, v)), "<=", np.linalg.norm(u) * np.linalg.norm(v))

print()
q = u / np.linalg.norm(u)                # unit vector along u
print("project u on its own line, with the conjugate:    ", np.round(q * np.vdot(q, u), 12))
print("project u on its own line, without the conjugate: ", np.round(q * np.dot(q, u), 12))
```
<!-- out:075-04 -->
```text
coefficient c      = (1+0j)
projection c*u     = [1.+0.j 0.+1.j]
remainder w        = [1.+0.j 0.-1.j]
<u, w>             = 0j
|c|^2 |u|^2 + |w|^2 = 4.0   and |v|^2 = 4.0
Cauchy-Schwarz:     2.0 <= 2.8284271247461903

project u on its own line, with the conjugate:     [1.+0.j 0.+1.j]
project u on its own line, without the conjugate:  [0.+0.j 0.+0.j]
```

- Line 6: the coefficient uses `np.vdot` in the numerator and the denominator.
- Lines 7 and 8: the projection and the remainder, `(1, i)` and `(1, −i)`.
- Line 12: `np.vdot(u, w)` is 0: the remainder is orthogonal to `u`.
- Lines 13 and 14: both sides of Pythagoras are 4.
- Line 15: Cauchy–Schwarz, `2 ≤ 2.828...`.
- Lines 18 to 20: the unit vector `q`, then the two projections of `u` on its own line. With the conjugate the result is `u`. Without it the result is the zero vector, as in step 10.

**How to think about it.** Phase. A unit vector `q` and the vector `γq` with `|γ| = 1` span the same line. The number `γ` is called a **phase**; `e^{iφ}` is the usual way to write one. The coefficient of `v` changes with the phase (`(γq)*v = γ̄·q*v`), but the projected point `q(q*v)` does not, because `γ·γ̄ = |γ|² = 1`. The projector matrix `P = qq*` does not change either. So a phase is a choice of description, not a property of the line. An eigenvector returned by a library has an arbitrary phase, the complex version of the arbitrary sign of [lesson 028](../03_linear_algebra/028_symmetric_matrices_and_svd.md).

<!-- run:075-05 -->
```python
import cmath
import numpy as np

q = np.array([1, 1j]) / np.sqrt(2)
v = np.array([2, 1 - 1j])
P = np.outer(q, q.conj())                 # q q*
print("P = q q* =\n", np.round(P, 12))

for angle in (0.0, 0.7, cmath.pi / 2, cmath.pi):
    gamma = cmath.exp(1j * angle)         # a number of modulus 1
    g = gamma * q                         # the same line, another phase
    coefficient = np.vdot(g, v)
    same_projector = np.allclose(np.outer(g, g.conj()), P)
    same_point = np.allclose(g * coefficient, P @ v)
    print(f"phase {angle:.4f}: coefficient {coefficient:.4f}, same projector {same_projector}, same projected point {same_point}")
```
<!-- out:075-05 -->
```text
P = q q* =
 [[0.5+0.j  0. -0.5j]
 [0. +0.5j 0.5+0.j ]]
phase 0.0000: coefficient 0.7071-0.7071j, same projector True, same projected point True
phase 0.7000: coefficient 0.0853-0.9964j, same projector True, same projected point True
phase 1.5708: coefficient -0.7071-0.7071j, same projector True, same projected point True
phase 3.1416: coefficient -0.7071+0.7071j, same projector True, same projected point True
```

- Line 4: the unit vector `q = (1, i)/√2`.
- Line 6: `np.outer(q, q.conj())` builds `qq*`, the matrix whose entry `(j, k)` is `q_j·q̄_k`.
- Line 10: `cmath.exp(1j * angle)` is `e^{iφ}`, a number of modulus 1.
- Lines 12 to 15: for four phases the coefficient changes (four different printed values), while the projector and the projected point are the same each time.

**Why a researcher cares.** Complex vectors appear in machine learning wherever rotations or frequencies do: Fourier features, signal models, and rotary position embeddings, where a pair of real coordinates is treated as one complex number (Problem 6 in the practice section works this out). The single habit that prevents the commonest error is to never write an unconjugated self-product for a length, in NumPy or in PyTorch.

## Adjoint, unitary coordinates, and basis completion

Define `(A*)_ij=overline(A_ji)`. Expanding both sides gives the adjoint identity

`⟨Ax,y⟩=Σ_ij overline(a_ij x_j)y_i=⟨x,A*y⟩`.

Entries also give `(AB)*=B*A*` and `(A*)*=A`. For real A, A\*=Aᵀ; this special case does not justify substituting a transpose for an adjoint in a complex calculation.

If Q has orthonormal columns, Q\*Q=I. Hence ||Qz||²=z\*Q\*Qz=||z||². For square Q its columns are independent, since Qz=0 implies z=0. The field-algebra basis criterion from 025 makes it invertible, and Q\*Q=I implies Q\*=Q^−1 and QQ\*=I. Such a square matrix is **unitary**. Both Q and Q\* preserve lengths. A rectangular matrix with orthonormal columns preserves the lengths of its coordinate inputs, but QQ\* is a projector, not generally the ambient identity.

To construct an orthonormal basis from independent b_1,...,b_k, form

`w_j=b_j−Σ_(l<j) q_l(q_l*b_j)`, then `q_j=w_j/||w_j||`.

Taking q_l\* of w_j proves orthogonality. If w_j=0, b_j is in the span of previous columns, contradicting independence. Thus normalization is justified, and subtracting previous combinations preserves each successive span. This is complex Gram–Schmidt in exact arithmetic. With dependent input, a zero w_j signals dependence; one must skip or report it rather than divide by zero. Rounded w_j is not an exact dependence certificate.

A given orthonormal list shorter than n can be completed: some coordinate vector e_j lies outside its span, because if every e_j were in the span, all C^n would be in it. Subtract its projections, normalize the nonzero remainder, and repeat. This finite procedure terminates at n columns. It proves unitary completion without assuming a complex spectral decomposition.

For orthonormal columns W spanning S, `P_S=WW*`. The identities P_S\*=P_S and P_S²=P_S follow from W\*W=I. Its range is S, and v−P_Sv is orthogonal to every column of W. The closest-point argument above extends by an orthogonal coordinate sum. Replacing W by WU for a square unitary U leaves WW\* unchanged; a subspace is independent of that basis choice. For S=C^n, P_S=I and its outside projection is zero.

### Matrix norms needed for a perturbation claim

Define the induced norm `||E||₂=sup_{||y||=1}||Ey||` and Frobenius norm `||E||F=sqrt(Σ_ij|e_ij|²)`. Cauchy–Schwarz on each row gives ||Ey||²≤||E||F²||y||², so ||E||₂≤||E||F. The induced norm is not defined by the largest entry. For square unitary U,V, a change of unit-vector coordinates gives ||UEV||₂=||E||₂. Column length preservation by U, followed by row length preservation by V, also gives ||UEV||F=||E||F. No unproved complex SVD is needed for these facts.

### Step by step: the adjoint, a unitary matrix, Gram–Schmidt and two matrix norms

**Say it aloud.**

- `A*` is read "A star" or "A adjoint". It is the conjugate transpose: swap rows and columns, and conjugate every entry. In code: `A.conj().T`.
- `(A*)_ij = overline(A_ji)` is read "the i j entry of A star is the conjugate of the j i entry of A".
- `⟨Ax, y⟩ = ⟨x, A*y⟩` is read "the inner product of A x with y equals the inner product of x with A star y".
- `Q*Q = I` is read "Q star Q equals the identity". For a square `Q` the matrix is called **unitary**.
- `P_S = WW*` is read "the projector onto S is W W star".
- `‖E‖₂` is read "the two-norm of E" or "the operator norm of E". `‖E‖F` is read "the Frobenius norm of E".

**How to think about it.** The adjoint is the matrix that lets `A` change sides in an inner product. For real matrices that matrix is the transpose ([lesson 027](../03_linear_algebra/027_orthogonality_least_squares_and_qr.md)). For complex matrices the inner product conjugates its first slot, so when `A` moves from the first slot to the second, its entries have to be conjugated as well as transposed. In the standard complex inner-product geometry, adjoints replace the transposes in inner products, orthogonal projections and orthonormality: symmetric becomes Hermitian, orthogonal becomes unitary, `QᵀQ = I` becomes `Q*Q = I`. This is not a rule for every transpose identity. For example, `det(Aᵀ) = det(A)` still holds over the complex numbers, but `det(A*) = conjugate(det(A))`. For `A = [i]`, the two determinants are `i` and `−i`.

A unitary matrix is a change of coordinates that keeps every length and every inner product. It is the complex version of a rotation or reflection.

**By hand, every step.** The adjoint of `A = [[1, i], [2, 3 − i]]`, and the identity `⟨Ax, y⟩ = ⟨x, A*y⟩` for `x = (1, i)`, `y = (i, 2)`.

1. Transpose (swap rows and columns): `Aᵀ = [[1, 2], [i, 3 − i]]`.
2. Conjugate every entry: `A* = [[1, 2], [−i, 3 + i]]`.
3. `Ax`: entry 0 is `1·1 + i·i = 1 − 1 = 0`. Entry 1 is `2·1 + (3 − i)·i = 2 + 3i − i² = 2 + 3i + 1 = 3 + 3i`. So `Ax = (0, 3 + 3i)`.
4. `⟨Ax, y⟩`: conjugate the entries of `Ax`: `(0, 3 − 3i)`. Then `0·i + (3 − 3i)·2 = 6 − 6i`.
5. `A*y`: entry 0 is `1·i + 2·2 = 4 + i`. Entry 1 is `(−i)·i + (3 + i)·2 = 1 + 6 + 2i = 7 + 2i`. So `A*y = (4 + i, 7 + 2i)`.
6. `⟨x, A*y⟩`: conjugate the entries of `x`: `(1, −i)`. Then `1·(4 + i) + (−i)(7 + 2i) = 4 + i − 7i − 2i² = 4 − 6i + 2 = 6 − 6i`.
7. Steps 4 and 6 agree: `6 − 6i`.
8. The same with the transpose in place of the adjoint. `Aᵀy`: entry 0 is `1·i + 2·2 = 4 + i`; entry 1 is `i·i + (3 − i)·2 = −1 + 6 − 2i = 5 − 2i`. Then `⟨x, Aᵀy⟩ = 1·(4 + i) + (−i)(5 − 2i) = 4 + i − 5i + 2i² = 4 − 4i − 2 = 2 − 4i`. This is not `6 − 6i`. The transpose does not move `A` across the inner product.

**In Python, line by line.**

<!-- run:075-06 -->
```python
import numpy as np

A = np.array([[1, 1j],
              [2, 3 - 1j]])
print("A.T (transpose only) =\n", A.T)
print("A.conj().T (adjoint) =\n", A.conj().T)

x = np.array([1, 1j])
y = np.array([1j, 2])
left = np.vdot(A @ x, y)                     # <Ax, y>
right = np.vdot(x, A.conj().T @ y)           # <x, A* y>
wrong = np.vdot(x, A.T @ y)                  # <x, A^T y>
print("<Ax, y>      =", left)
print("<x, A* y>    =", right)
print("<x, A^T y>   =", wrong, " <- the transpose does not move A across the inner product")
```
<!-- out:075-06 -->
```text
A.T (transpose only) =
 [[1.+0.j 2.+0.j]
 [0.+1.j 3.-1.j]]
A.conj().T (adjoint) =
 [[1.-0.j 2.-0.j]
 [0.-1.j 3.+1.j]]
<Ax, y>      = (6-6j)
<x, A* y>    = (6-6j)
<x, A^T y>   = (2-4j)  <- the transpose does not move A across the inner product
```

- Lines 3 and 4: the matrix. A list with one complex entry makes the whole array complex.
- Line 5: `A.T` only swaps rows and columns. The entry `i` is still `i`.
- Line 6: `A.conj().T` is the adjoint. NumPy prints `1.-0.j` for the conjugate of `1`: the imaginary part is negative zero, which equals zero.
- Lines 10 to 12: the three inner products of the hand calculation, `6 − 6i`, `6 − 6i` and `2 − 4i`.

**By hand, every step.** The lesson's unitary matrix. Its columns are `q₁ = (1, i)/√2` and `q₂ = (i, 1)/√2`, so `Q = (1/√2)·[[1, i], [i, 1]]`.

1. `Q*Q` has entries `⟨q_j, q_k⟩`. Entry `(1, 1)`: `⟨q₁, q₁⟩ = (1·1 + (−i)(i))/2 = (1 + 1)/2 = 1`.
2. Entry `(1, 2)`: `⟨q₁, q₂⟩ = (1·i + (−i)·1)/2 = 0/2 = 0`.
3. Entry `(2, 1)` is the conjugate of entry `(1, 2)`: `0`.
4. Entry `(2, 2)`: `⟨q₂, q₂⟩ = ((−i)(i) + 1·1)/2 = (1 + 1)/2 = 1`.
5. So `Q*Q = I`: `Q` is unitary.
6. The unconjugated product `QᵀQ` has entries `q_jᵀq_k`. Entry `(1, 1)`: `(1·1 + i·i)/2 = 0`. Entry `(1, 2)`: `(1·i + i·1)/2 = i`. Entry `(2, 2)`: `(i·i + 1·1)/2 = 0`. So `QᵀQ = [[0, i], [i, 0]]`, which is not the identity.
7. Length check with `z = (1, 2i)`: `‖z‖² = |1|² + |2i|² = 1 + 4 = 5`.
8. `Qz = (1/√2)·(1·1 + i·2i, i·1 + 1·2i) = (1/√2)·(1 − 2, 3i) = (−1, 3i)/√2`.
9. `‖Qz‖² = (|−1|² + |3i|²)/2 = (1 + 9)/2 = 5`. The length is kept.

**In Python, line by line.**

<!-- run:075-07 -->
```python
import numpy as np

q1 = np.array([1, 1j]) / np.sqrt(2)
q2 = np.array([1j, 1]) / np.sqrt(2)
Q = np.column_stack([q1, q2])

print("Q* Q  =\n", np.round(Q.conj().T @ Q, 12))
print("Q^T Q =\n", np.round(Q.T @ Q, 12))

z = np.array([1, 2j])
print("z        =", z, "  squared length", np.vdot(z, z).real)
print("Q z      =", np.round(Q @ z, 6), "  squared length", round(np.vdot(Q @ z, Q @ z).real, 12))

W = Q[:, :1]                                  # one orthonormal column: a 2 by 1 matrix
print("W* W  =", np.round(W.conj().T @ W, 12))
print("W W*  =\n", np.round(W @ W.conj().T, 12))
```
<!-- out:075-07 -->
```text
Q* Q  =
 [[1.+0.j 0.-0.j]
 [0.+0.j 1.+0.j]]
Q^T Q =
 [[-0.+0.j  0.+1.j]
 [ 0.+1.j  0.+0.j]]
z        = [1.+0.j 0.+2.j]   squared length 5.0
Q z      = [-0.707107+0.j       0.      +2.12132j]   squared length 5.0
W* W  = [[1.+0.j]]
W W*  =
 [[0.5+0.j  0. -0.5j]
 [0. +0.5j 0.5+0.j ]]
```

- Line 5: `np.column_stack` puts the two vectors side by side as the columns of `Q`.
- Line 7: `Q.conj().T @ Q` rounds to the identity at twelve decimal places. This displayed agreement does not establish exact orthonormality of the stored columns.
- Line 8: `Q.T @ Q` rounds to `[[0, i], [i, 0]]` at twelve decimal places, matching the exact result of step 6.
- Lines 10 to 12: the displayed squared lengths are 5 before and after. Step 9 establishes exact length preservation for the mathematical matrix; the second printed length is rounded.
- Lines 14 to 16: `W` is the 2 by 1 matrix with the single column `q₁`. For the exact column, `W*W` is the 1 by 1 identity and `WW*` is the projector onto its line, not the 2 by 2 identity. The computed products display these values after rounding. This illustrates the lesson's exact statement about rectangular matrices: orthonormal columns give `W*W = I`, and `WW*` is a projector.

**By hand, every step.** Complex Gram–Schmidt on `b₁ = (1, i)`, `b₂ = (1, 0)` (the lesson's exercise 4).

1. `‖b₁‖ = √2`, so `q₁ = (1, i)/√2`.
2. The coefficient of `b₂` along `q₁` is `q₁*b₂ = (1·1 + (−i)·0)/√2 = 1/√2`.
3. Subtract: `w₂ = b₂ − q₁(q₁*b₂) = (1, 0) − (1/√2)·(1, i)/√2 = (1, 0) − (1/2, i/2) = (1/2, −i/2)`.
4. `‖w₂‖² = 1/4 + 1/4 = 1/2`, so `‖w₂‖ = 1/√2`.
5. `q₂ = w₂/‖w₂‖ = (1, −i)/√2`.
6. Check: `⟨q₁, q₂⟩ = (1·1 + (−i)(−i))/2 = (1 + i²)/2 = 0`.
7. Dependent input: if `b₂ = 2b₁`, the coefficient is `q₁*(2b₁) = 2√2`, and `w₂ = 2b₁ − q₁·2√2 = 2b₁ − 2b₁ = 0`. There is nothing to normalize. The code must report this and not divide by zero.

**In Python, line by line.**

<!-- run:075-08 -->
```python
import numpy as np


def gram_schmidt(columns, tolerance=1e-12):
    """Orthonormalize the columns in order. Report a dependent column instead of dividing by zero."""
    basis = []
    for j, b in enumerate(columns):
        w = b.astype(complex)
        for q in basis:
            w = w - q * np.vdot(q, b)          # subtract q (q* b)
        length = np.linalg.norm(w)
        print(f"column {j}: remainder {np.round(w, 6)}, length {length:.6f}")
        if length <= tolerance * np.linalg.norm(b):
            print(f"column {j}: depends on the earlier columns, skipped")
            continue
        basis.append(w / length)
    return basis


b1 = np.array([1, 1j])
b2 = np.array([1, 0])
basis = gram_schmidt([b1, b2])
print("q1 =", np.round(basis[0], 6))
print("q2 =", np.round(basis[1], 6))
print("<q1, q2> =", np.round(np.vdot(basis[0], basis[1]), 12))
print()
basis = gram_schmidt([b1, 2 * b1])
print("vectors kept:", len(basis))
```
<!-- out:075-08 -->
```text
column 0: remainder [1.+0.j 0.+1.j], length 1.414214
column 1: remainder [0.5+0.j  0. -0.5j], length 0.707107
q1 = [0.707107+0.j       0.      +0.707107j]
q2 = [0.707107+0.j       0.      -0.707107j]
<q1, q2> = 0j

column 0: remainder [1.+0.j 0.+1.j], length 1.414214
column 1: remainder [0.+0.j 0.+0.j], length 0.000000
column 1: depends on the earlier columns, skipped
vectors kept: 1
```

- Line 4: the function takes a list of vectors and a relative tolerance.
- Line 8: `w` starts as a complex copy of the column.
- Lines 9 and 10: for each earlier unit vector `q`, subtract `q·(q*b)`. The coefficient is `np.vdot(q, b)`: conjugate on `q`.
- Lines 13 to 15: if the remainder is tiny compared with the column itself, the column is reported as dependent and skipped. The test is relative: an absolute test would misjudge very large or very small vectors. In floating point the remainder of a dependent column is rarely an exact 0, which is why a tolerance is needed; the lesson's warning applies: "Rounded w_j is not an exact dependence certificate."
- Output: the remainders `(0.5, −0.5i)` and length `0.707107` match steps 3 and 4. In the second call the second column has remainder 0 and is skipped; one vector is kept.

**How to think about it.** Two sizes of a matrix. The **Frobenius norm** treats the matrix as one long list of entries: square the modulus of each entry, add, take the root. The **operator norm** (also called the induced 2-norm or spectral norm) asks a different question: what is the largest factor by which the matrix can stretch a vector? It is the largest `‖Ey‖` over unit vectors `y`. The operator norm is never larger than the Frobenius norm, and it is not the largest entry. Both are unchanged when the matrix is multiplied by unitary matrices on either side, because unitary matrices keep lengths. The largest entry does change.

**By hand, every step.** `E = [[1, i], [0, 1]]`.

1. Frobenius: `|1|² + |i|² + |0|² + |1|² = 1 + 1 + 0 + 1 = 3`, so `‖E‖F = √3 ≈ 1.7321`.
2. Largest entry modulus: 1.
3. Operator norm: it is the square root of the largest eigenvalue of `E*E`. [Lesson 029](../03_linear_algebra/029_pca_conditioning_and_numerical_rank.md) treats real matrices. The complex version is justified in the pseudospectrum part below, after we prove the Hermitian spectral theorem; use it here as a preview. `E* = [[1, 0], [−i, 1]]`.
4. `E*E`: entry `(1,1)` is `1·1 + 0·0 = 1`; entry `(1,2)` is `1·i + 0·1 = i`; entry `(2,1)` is `(−i)·1 + 1·0 = −i`; entry `(2,2)` is `(−i)(i) + 1·1 = 1 + 1 = 2`. So `E*E = [[1, i], [−i, 2]]`.
5. Trace `3`; determinant `1·2 − (i)(−i) = 2 − 1 = 1`. Eigenvalues solve `t² − 3t + 1 = 0`: `t = (3 ± √5)/2`, approximately `2.6180` and `0.3820` to four decimal places.
6. `‖E‖₂ = √((3 + √5)/2) ≈ 1.6180` to four decimal places.
7. Order check: `1 ≤ 1.6180 ≤ 1.7321`. The operator norm sits between the largest entry and the Frobenius norm here.

**In Python, line by line.**

<!-- run:075-09 -->
```python
import numpy as np

E = np.array([[1, 1j],
              [0, 1]])
frobenius = np.sqrt((np.abs(E) ** 2).sum())
print("largest entry modulus     =", np.abs(E).max())
print("Frobenius norm by hand    =", round(float(frobenius), 6), " NumPy:", round(float(np.linalg.norm(E)), 6))
print("operator norm (ord=2)     =", round(float(np.linalg.norm(E, 2)), 6))

best = 0.0
for k in range(3600):
    for phase in (1, 1j, -1, -1j):
        y = np.array([np.cos(np.pi * k / 3600), phase * np.sin(np.pi * k / 3600)])
        best = max(best, float(np.linalg.norm(E @ y)))
print("largest |E y| over a scan =", round(best, 6))

Q = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
print("after U E V with unitary U = V = Q:")
print("  operator norm  =", round(float(np.linalg.norm(Q @ E @ Q, 2)), 6))
print("  Frobenius norm =", round(float(np.linalg.norm(Q @ E @ Q)), 6))
print("  largest entry  =", round(float(np.abs(Q @ E @ Q).max()), 6))
```
<!-- out:075-09 -->
```text
largest entry modulus     = 1.0
Frobenius norm by hand    = 1.732051  NumPy: 1.732051
operator norm (ord=2)     = 1.618034
largest |E y| over a scan = 1.618034
after U E V with unitary U = V = Q:
  operator norm  = 1.618034
  Frobenius norm = 1.732051
  largest entry  = 1.5
```

- Line 5: the Frobenius norm written out: moduli squared, summed, square root.
- Line 7: `np.linalg.norm(E)` with no second argument is the Frobenius norm for a matrix (source 5).
- Line 8: `np.linalg.norm(E, 2)` is the operator norm, the largest singular value.
- Lines 10 to 15: a direct scan over unit vectors `y = (cos t, phase·sin t)` confirms the definition: the largest `‖Ey‖` found is `1.618034`.
- Lines 17 to 21: after multiplying by the unitary `Q` on both sides, the operator norm and the Frobenius norm are unchanged, and the largest entry has changed from 1 to 1.5.

**Common mistake.** Writing `A.T` where the mathematics says `A*`. For a real matrix `A.T` and `A.conj().T` are equal, so the error hides until the first complex input. Symptoms: a "unitary" test that fails for a unitary matrix (step 6 above), a projector that is not a projector, an inner product identity that does not hold. Repair: write `A.conj().T` for an adjoint, also for real matrices. The code stays right when the input becomes complex. This is not cost-free for a complex NumPy array: `A.conj()` computes conjugated entries in a new array, and `.T` is a view of that array (source 10). For a real NumPy array, `.conj()` can return the original array because no entries need to change.

**Common mistake.** Judging the size of a matrix by its largest entry. The lesson says "The induced norm is not defined by the largest entry." The snippet shows why the largest entry is a poor measure: it changes under a change of orthonormal coordinates, and the operator norm does not.

**Why a researcher cares.** A residual is a vector, a perturbation is a matrix, and every statement later in this lesson has the form "the size of this is at most the size of that". Which norm is used decides whether the statement is true. Papers that report "the weight change was small" or "the error matrix is small" should say in which norm, and code that tests it should use the same one.

## From a characteristic root to an invariant complement

Lesson 066 proves that the monic characteristic polynomial χ_A(t)=det(tI−A) has a complex root lambda. Lesson 065's complex-field inverse criterion implies lambda I−A is singular, so the nullspace contains v≠0 and Av=lambda v. Normalize v by its positive length. This is an existence argument; it does not specify a finite numerical eigensolver. Real basis/nullspace algebra transfers to C because it uses field addition, multiplication and nonzero division, not an ordering of scalars.

For a **Hermitian** A, v\*Av equals its own conjugate, because A\*=A. Yet v\*Av=lambda v\*v. Since v\*v>0 is real, lambda is real. If w is orthogonal to v, then

`⟨v,Aw⟩=⟨A*v,w⟩=⟨lambda v,w⟩=lambda⟨v,w⟩=0`.

Thus v's orthogonal complement is A-invariant. Complete v to a unitary Q=[v,W]. In these coordinates

`Q*AQ=[[lambda,0],[0,B]]`, with `B=W*AW` Hermitian.

The first column uses Av=lambda v; the first row uses complement invariance; B\*=B follows by adjoints. For n=1 the matrix is already its one real eigenvalue. Induction on n therefore constructs a unitary eigenbasis and real diagonal D, with `A=Q D Q*`. Repeated eigenvalues do not prevent this construction. They make the choice of eigenbasis within their eigenspace nonunique.

### Normal matrices: prove the extra step before using the theorem

Suppose A\*A=AA\*. For any lambda, B=A−lambda I satisfies

`B*B=A*A−lambda A*−conjugate(lambda)A+|lambda|²I`,

and BB\* is the same expression with AA\* in place of A\*A. Hence B is normal. For every z, ||Bz||²=z\*B\*Bz=z\*BB\*z=||B\*z||². If Av=lambda v, then Bv=0, so B\*v=0 and

`A*v=conjugate(lambda)v`.

For w orthogonal to v, the adjoint identity now proves invariance under both A and A\*: the inner products ⟨v,Aw⟩ and ⟨v,A\*w⟩ vanish. Thus unitary completion gives the same block diagonal form, and its smaller block is normal by multiplying block matrices. With the scalar base, induction proves

**Every finite complex normal matrix has a unitary eigenbasis: `A=Q diag(lambda_1,...,lambda_n)Q*`.**

Its eigenvalues may be complex. Hermitian matrices are normal, but normal matrices need not be Hermitian: a diagonal matrix with entry i is normal. This proof uses the existing complex eigenvalue existence theorem and invariant complements. It does not invoke a later Schur theorem or assume every matrix has a complete eigenbasis.

Eigenvectors for distinct eigenvalues of a normal A are orthogonal. If Au=lambda_u u and Av=lambda_v v, then

`lambda_v⟨u,v⟩=⟨u,Av⟩=⟨A*u,v⟩=lambda_u⟨u,v⟩`.

Their unequal scalars force ⟨u,v⟩=0. In contrast, nonnormal matrices may have dependent or nonorthogonal eigenvector directions; the induction's adjoint step can fail.

### Step by step: Hermitian, unitary and normal, each defined on a 2 by 2 example and tested

**Say it aloud.**

- `A = A*` is read "A equals its adjoint". Such a matrix is **Hermitian** (say "her-MISH-un").
- `A*A = I` is read "A star A equals the identity". A square matrix with this property is **unitary**.
- `A*A = AA*` is read "A star A equals A A star". Such a matrix is **normal**: it commutes with its own adjoint.
- `A = Q D Q*` is read "A equals Q D Q star". With `Q` unitary and `D` diagonal it is called a unitary diagonalization, or "a unitary eigenbasis".
- `A*v = λ̄v` is read "A star v equals lambda bar v".
- `σ(A)` is read "the spectrum of A": the set of its eigenvalues.

**How to think about it.** These are three tests you can run on any square matrix. Each is one matrix equation.

- **Hermitian** is the complex version of symmetric. The entry in row `j`, column `k` is the conjugate of the entry in row `k`, column `j`. The diagonal entries are their own conjugates, so they are real.
- **Unitary** is the complex version of orthogonal: the columns are orthonormal under the conjugated inner product.
- **Normal** is the weakest of the three and contains the other two. If `A = A*` then `A*A = AA = AA*`. If `A*A = I` for a square `A`, then `A* = A⁻¹` and `AA* = I` too. So every Hermitian matrix is normal and every unitary matrix is normal. A normal matrix need be neither.

Why does the weakest property get a name? Because it is the exact condition for the best possible structure: an orthonormal basis of eigenvectors. The section proves it in one direction (normal implies `A = QDQ*`). The other direction is a short calculation: if `A = QDQ*` then `A*A = QD̄DQ* = QDD̄Q* = AA*`, because diagonal matrices commute.

**By hand, every step.** Why the invariant complement gives a whole eigenbasis.

1. Write `v⊥ = {w : v*w = 0}`. A subspace is **A-invariant** when A sends every vector in it back into it: `A(v⊥) ⊆ v⊥`. Thus proving `v*Aw = 0` for every `w` with `v*w = 0` proves invariance.
2. For Hermitian `A`, the preceding argument gives a unit eigenvector `v` and real eigenvalue `λ`. Complete it to `Q = [v, W]` with `W*W = I` and `v*W = 0`. The columns of `W` form an orthonormal basis of `v⊥`.
3. Multiply the blocks: `Q*AQ = [[v*Av, v*AW], [W*Av, W*AW]]`. Here `v*Av = λ`. Also `W*Av = λW*v = 0`, because `Av = λv` and `W*v = 0`.
4. Each column `w` of `W` satisfies `v*Aw = (A*v)*w = (λv)*w = λv*w = 0`. The reality of `λ` is used when conjugating it. Hence `v*AW = 0` too.
5. Set `B = W*AW`. It has size `(n − 1) × (n − 1)` and `B* = W*A*W = W*AW = B`. The induction hypothesis gives `B = U D U*` with `U` unitary and `D` real diagonal. The base case `n = 1` needs no smaller block.
6. Complement invariance puts every column of `AW` in the span of `W`. The projector onto that span is `WW*`, so it leaves those columns unchanged: `AW = WW*AW`. Substitute `B = W*AW` to get `AW = W(W*AW) = WB`. Therefore `A(WU) = WBU = WUD`. The columns of `[v, WU]` are eigenvectors. They remain orthonormal: `(WU)*(WU) = U*U = I` and `v*WU = 0`. This constructs the basis of the original matrix.
7. For normal `A`, first use the original shifted-normal argument to obtain both `Av = λv` and `A*v = λ̄v`. For `w ∈ v⊥`, compute `⟨v, Aw⟩ = ⟨A*v, w⟩ = ⟨λ̄v, w⟩ = λ⟨v, w⟩ = 0`. Likewise `⟨v, A*w⟩ = ⟨Av, w⟩ = ⟨λv, w⟩ = λ̄⟨v, w⟩ = 0`. Conjugate-linearity in the first slot explains the two different scalars.
8. The same block calculation gives `T = Q*AQ = diag(λ, B)`. Unitarity gives `T*T = Q*A*AQ` and `TT* = Q*AA*Q`, so normality of `A` makes them equal. Block multiplication gives `T*T = diag(|λ|², B*B)` and `TT* = diag(|λ|², BB*)`; equating the lower blocks proves `B*B = BB*`. Induct on this smaller normal block and lift its basis by `W`, as in step 6. Its eigenvalues may now be complex.

Where the eigenvalues can be, class by class:

- Hermitian: on the real axis (proved in the section: `v*Av` equals its own conjugate).
- Unitary: on the unit circle. Reason: if `Qv = λv` then `‖v‖ = ‖Qv‖ = |λ|‖v‖`, so `|λ| = 1`.
- Normal: anywhere in the complex plane.
- Not normal: anywhere, and the eigenvectors need not be orthogonal; there may be too few of them to form a basis.

**Picture.**

![Three panels, each a complex plane with a dotted unit circle. Left, titled Hermitian: two round markers on the thick real axis at 1 and 3. Middle, titled Unitary: two square markers and two triangle markers on the thick unit circle, at 0.707 plus and minus 0.707i and at plus and minus i. Right, titled Normal: two diamond markers at i and at 2, and two downward triangles at 2 + i and 2 − i.](../../figures/075_spectra_classes.png)

Read the panels from left to right. Left: the Hermitian matrix `H = [[2, i], [−i, 2]]` has eigenvalues 1 and 3, both on the real axis, which is drawn thick. Middle: two unitary matrices. The squares are the eigenvalues of the lesson's `Q`, and the triangles are the eigenvalues `i` and `−i` of the real rotation by 90 degrees, `R = [[0, −1], [1, 0]]`. All four lie on the unit circle, drawn thick. Right: two normal matrices that are neither Hermitian nor unitary. The diamonds are `i` and `2` (the lesson's `Q diag(i, 2) Q*`), and the downward triangles are `2 + i` and `2 − i` (the matrix `S` below). These eigenvalues need not all lie on the real axis or all on the unit circle: `2` is real, `i` has modulus 1, and `2 ± i` lie on neither.

**By hand, every step.** Test `H = [[2, i], [−i, 2]]` for Hermitian, and find its eigenvalues and eigenvectors.

1. Transpose: `Hᵀ = [[2, −i], [i, 2]]`.
2. Conjugate: `H* = [[2, i], [−i, 2]]`. This is `H`. So `H` is Hermitian.
3. Note what was checked: the diagonal entries `2, 2` are real, and the off-diagonal entries `i` and `−i` are conjugates of each other. They are **not equal**; `H` is not symmetric.
4. Eigenvalues ([lesson 026](../03_linear_algebra/026_determinants_and_eigenvalues.md)): for a 2 by 2 matrix they solve `t² − (trace)t + (determinant) = 0`.
5. Trace: `2 + 2 = 4`.
6. Determinant: `2·2 − (i)(−i) = 4 − (−i²) = 4 − 1 = 3`.
7. `t² − 4t + 3 = (t − 1)(t − 3) = 0`. Eigenvalues `1` and `3`. Both real, as the theorem says they must be.
8. Eigenvector for `1`: solve `(H − 1·I)v = 0` with `H − I = [[1, i], [−i, 1]]`. First row: `v₀ + i·v₁ = 0`. Take `v₁ = i`: then `v₀ = −i·i = 1`. So `v = (1, i)`.
9. Check: `H(1, i) = (2·1 + i·i, −i·1 + 2·i) = (2 − 1, i) = (1, i)`. That is `1·(1, i)`.
10. Eigenvector for `3`: `H − 3I = [[−1, i], [−i, −1]]`. First row: `−v₀ + i·v₁ = 0`, so `v₀ = i·v₁`. Take `v₁ = 1`: `v = (i, 1)`.
11. Check: `H(i, 1) = (2i + i·1, −i·i + 2·1) = (3i, 1 + 2) = (3i, 3) = 3·(i, 1)`.
12. The two eigenvectors are `u` and `v` from the first section, and `⟨u, v⟩ = 0`: orthogonal, as the theorem says for distinct eigenvalues of a normal matrix.

**By hand, every step.** A matrix that is normal but neither Hermitian nor unitary: `S = [[2, i], [i, 2]]`.

1. `S* `: transpose gives `[[2, i], [i, 2]]` (it is symmetric); conjugate gives `S* = [[2, −i], [−i, 2]]`.
2. `S* ≠ S`, because the off-diagonal entries changed. Not Hermitian.
3. `S*S`: entry `(1,1)` is `2·2 + (−i)(i) = 4 + 1 = 5`. Entry `(1,2)` is `2·i + (−i)·2 = 0`. Entry `(2,1)` is `(−i)·2 + 2·i = 0`. Entry `(2,2)` is `(−i)(i) + 2·2 = 5`. So `S*S = 5I`.
4. `S*S ≠ I`. Not unitary.
5. `SS*`: entry `(1,1)` is `2·2 + i·(−i) = 5`. Entry `(1,2)` is `2·(−i) + i·2 = 0`. By the same arithmetic `SS* = 5I`.
6. `S*S = SS*`. Normal.
7. Eigenvalues: trace `4`, determinant `4 − i·i = 4 + 1 = 5`. `t² − 4t + 5 = 0` gives `t = (4 ± √(16 − 20))/2 = (4 ± 2i)/2 = 2 ± i`. Not real: consistent with "not Hermitian".
8. This is the trap of step 3 in the previous list, seen from the other side. `S` is symmetric (`S = Sᵀ`) and not Hermitian. For complex matrices "symmetric" gives none of the good properties. The lesson's exercise 7 asks what fails if the lower-left entry of `H` is `i`: the matrix becomes this `S`.

**By hand, every step.** A matrix that is not normal: `J = [[0, 1], [0, 0]]`.

1. `J* = [[0, 0], [1, 0]]`.
2. `J*J = [[0·0 + 0·0, 0·1 + 0·0], [1·0 + 0·0, 1·1 + 0·0]] = [[0, 0], [0, 1]]`.
3. `JJ* = [[0·0 + 1·1, 0·0 + 1·0], [0, 0]] = [[1, 0], [0, 0]]`.
4. They differ. `J` is not normal. Its only eigenvalue is 0 (trace 0, determinant 0), and `Jv = 0` forces `v₁ = 0`, so all eigenvectors lie on the single line of `(1, 0)`. There is no basis of eigenvectors at all.

**In Python, line by line.**

<!-- run:075-10 -->
```python
import numpy as np


def adjoint(A):
    return A.conj().T


def is_hermitian(A):
    return np.allclose(A, adjoint(A))


def is_unitary(A):
    return np.allclose(adjoint(A) @ A, np.eye(len(A)))


def is_normal(A):
    return np.allclose(adjoint(A) @ A, A @ adjoint(A))


Q = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
examples = {
    "H = [[2, i], [-i, 2]]": np.array([[2, 1j], [-1j, 2]]),
    "Q = [[1, i], [i, 1]]/sqrt(2)": Q,
    "R = [[0, -1], [1, 0]]": np.array([[0, -1], [1, 0]], dtype=complex),
    "N = Q diag(i, 2) Q*": Q @ np.diag([1j, 2]) @ adjoint(Q),
    "S = [[2, i], [i, 2]]": np.array([[2, 1j], [1j, 2]]),
    "J = [[0, 1], [0, 0]]": np.array([[0, 1], [0, 0]], dtype=complex),
}
print(f"{'matrix':30s} {'Hermitian':>9s} {'unitary':>8s} {'normal':>7s}   eigenvalues")
for name, A in examples.items():
    eigenvalues = np.round(np.linalg.eigvals(A), 6) + 0.0
    print(f"{name:30s} {str(is_hermitian(A)):>9s} {str(is_unitary(A)):>8s} {str(is_normal(A)):>7s}   {eigenvalues}")
```
<!-- out:075-10 -->
```text
matrix                         Hermitian  unitary  normal   eigenvalues
H = [[2, i], [-i, 2]]               True    False    True   [3.+0.j 1.+0.j]
Q = [[1, i], [i, 1]]/sqrt(2)       False     True    True   [0.707107+0.707107j 0.707107-0.707107j]
R = [[0, -1], [1, 0]]              False     True    True   [0.+1.j 0.-1.j]
N = Q diag(i, 2) Q*                False    False    True   [2.+0.j 0.+1.j]
S = [[2, i], [i, 2]]               False    False    True   [2.+1.j 2.-1.j]
J = [[0, 1], [0, 0]]               False    False   False   [0.+0.j 0.+0.j]
```

- Lines 4 and 5: `adjoint` is `A.conj().T`. Giving it a name keeps the three tests readable.
- Lines 8 to 17: the three tests. Each uses `np.allclose`, which compares with a small tolerance, because computed entries carry rounding error. This makes each test a numerical diagnostic, not a proof; the last section of the lesson returns to that difference.
- Lines 20 to 28: six examples. `N` is built as `Q diag(i, 2) Q*`.
- Line 31: `np.linalg.eigvals` returns the eigenvalues only. Adding `0.0` turns a printed `-0.` into `0.`.
- Output, row by row: `H` is Hermitian and normal with real eigenvalues. `Q` and `R` are unitary and normal with eigenvalues of modulus 1 (the exact eigenvalues of `Q` are `(1 ± i)/√2`, with squared modulus `1/2 + 1/2 = 1`; the coordinates rounded to three decimal places give `0.707² + 0.707² = 0.999698 ≈ 1`). `N` and `S` are normal only. `J` passes no test.

**In Python, line by line.** The consequences of normality, tested.

<!-- run:075-11 -->
```python
import numpy as np

H = np.array([[2, 1j], [-1j, 2]])
trace = (H[0, 0] + H[1, 1]).real
determinant = (H[0, 0] * H[1, 1] - H[0, 1] * H[1, 0]).real
root = (trace * trace - 4 * determinant) ** 0.5
print("trace", trace, " determinant", determinant, " eigenvalues by hand:", (trace - root) / 2, (trace + root) / 2)

values, vectors = np.linalg.eigh(H)
print("np.linalg.eigh eigenvalues:", values, " dtype:", values.dtype)
for k in range(2):
    v = vectors[:, k]
    print(f"  lambda = {values[k]:.6f}: |H v - lambda v| = {np.linalg.norm(H @ v - values[k] * v):.2e}")
print("inner product of the two eigenvectors:", np.round(np.vdot(vectors[:, 0], vectors[:, 1]), 12))

Q = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
N = Q @ np.diag([1j, 2]) @ Q.conj().T
v = Q[:, 0]
print("normal N: N v     =", np.round(N @ v, 6) + 0.0, "  i v       =", np.round(1j * v, 6) + 0.0)
print("normal N: N* v    =", np.round(N.conj().T @ v, 6) + 0.0, "  conj(i) v =", np.round(-1j * v, 6) + 0.0)

T = np.array([[1, 1], [0, 2]], dtype=complex)
v = np.array([1, 0], dtype=complex)
print("not normal T: T v  =", T @ v, "  (eigenvalue 1)")
print("not normal T: T* v =", T.conj().T @ v, "  not a multiple of v")
t_values, t_vectors = np.linalg.eig(T)
print("not normal T: eigenvalues", t_values.real, " |<v1, v2>| =", round(abs(np.vdot(t_vectors[:, 0], t_vectors[:, 1])), 6))
```
<!-- out:075-11 -->
```text
trace 4.0  determinant 3.0  eigenvalues by hand: 1.0 3.0
np.linalg.eigh eigenvalues: [1. 3.]  dtype: float64
  lambda = 1.000000: |H v - lambda v| = 0.00e+00
  lambda = 3.000000: |H v - lambda v| = 0.00e+00
inner product of the two eigenvectors: 0j
normal N: N v     = [ 0.      +0.707107j -0.707107+0.j      ]   i v       = [ 0.      +0.707107j -0.707107+0.j      ]
normal N: N* v    = [0.      -0.707107j 0.707107+0.j      ]   conj(i) v = [0.      -0.707107j 0.707107+0.j      ]
not normal T: T v  = [1.+0.j 0.+0.j]   (eigenvalue 1)
not normal T: T* v = [1.+0.j 1.+0.j]   not a multiple of v
not normal T: eigenvalues [1. 2.]  |<v1, v2>| = 0.707107
```

- Lines 4 to 7: the hand calculation of the eigenvalues of `H` from trace and determinant.
- Line 9: `np.linalg.eigh` is NumPy's routine for Hermitian (or real symmetric) matrices. It returns real eigenvalues "in ascending order" and unit eigenvectors as columns (source 4). The `dtype` of the eigenvalues is `float64`: real numbers.
- Lines 11 to 13: for each returned pair, the size of `Hv − λv`. Both are 0 here.
- Line 14: the two eigenvectors have inner product 0.
- Lines 16 to 20: the normal matrix `N` and its eigenvector `q₁` with eigenvalue `i`. `N*q₁` equals `ī·q₁ = −i·q₁`. This is the lesson's "extra step": for a normal matrix an eigenvector of `A` is also an eigenvector of `A*`, with the conjugated eigenvalue. Each rounded array has `+ 0.0` added, as in the previous snippet, so that a zero part prints as `+0.j` and never as `-0.j`. Why that matters here: a computed zero can carry a minus sign (lesson 063 has the float `-0.0`), and which sign it gets depends on the order of the rounded operations, which the compiled library behind `@` chooses separately for each processor family. Without the `+ 0.0`, on 2026-12-08, the second entry of `N v` printed as `-0.707107+0.j` on an x86_64 processor (the 64-bit Intel and AMD family) and as `-0.707107-0.j` on an aarch64 processor (the 64-bit ARM family), with the same NumPy version; the second entry of `N* v` printed as `0.707107+0.j` on the first and `0.707107-0.j` on the second. The value is the same, zero, and adding `0.0` turns `-0.0` into `0.0` (in round-to-nearest, `-0.0 + 0.0` is `+0.0`), so the lines now read the same on every machine.
- Lines 22 to 27: the upper triangular `T = [[1, 1], [0, 2]]` is not normal. `(1, 0)` is an eigenvector of `T` for eigenvalue 1, but `T*(1, 0) = (1, 1)` is not a multiple of `(1, 0)`. And its two unit eigenvectors have an inner product of modulus `0.707107`: they are 45 degrees apart, not orthogonal.

**Common mistake.** Testing "Hermitian" with `np.allclose(A, A.T)`. That tests "symmetric". It says `False` for the Hermitian `H` and `True` for the non-Hermitian `S`. Problem 3 in the practice section runs this error. Repair: `np.allclose(A, A.conj().T)`.

**Common mistake.** Reading "normal" as "normalized", or as the normal distribution. The lesson warns: "Normal" is a matrix identity, not a probability distribution or a statement that a vector has norm one. A matrix can be normal with huge entries, and a matrix with unit-length columns can fail to be normal (normalize each column of `T` separately to obtain `U = [[1, 1/√5], [0, 2/√5]]`). Each column of `U` has squared length 1, but `(U*U)₁₁ = 1` and `(UU*)₁₁ = 6/5`, so `U` is not normal. Dividing all of `T` by one norm would not make both columns unit length.

**Common mistake.** Assuming a real matrix has real eigenvalues. The real rotation `R = [[0, −1], [1, 0]]` has eigenvalues `i` and `−i`. Real eigenvalues are guaranteed for Hermitian matrices, which for real matrices means symmetric ones.

**Why a researcher cares.** A trained weight matrix has no automatic normality guarantee. First check its shape: a weight matrix can be rectangular, while normality here is defined for square matrices. For a real square `W`, check whether `WᵀW = WWᵀ`; nonsymmetry alone does not decide it. The real rotation `R = [[0, −1], [1, 0]]` is nonsymmetric and normal. If `W` is nonnormal, it has no orthonormal eigenbasis and this section's normal-only conclusions do not apply. Matrices that are Hermitian by construction do appear: covariance matrices ([lesson 071](071_general_pca_frozen_transforms_and_bounded_model_uncertainty.md)), Gram matrices `WᵀW`, Hessians of a loss. Before using any eigenvalue fact, ask which class the matrix is in. That question decides which routine to call (`eigh` or `eig`) and which theorems are available.

## Worked complex spectral coordinates

Let `q_1=(1,i)/sqrt(2)`, `q_2=(i,1)/sqrt(2)` and Q=[q_1,q_2]. The preceding inner products show Q is unitary. Multiplication gives

`Q diag(1,3) Q*=[[2,i],[−i,2]]=H`.

Directly, H(1,i)=(1,i) and H(i,1)=3(i,1). The imaginary off-diagonal entries are conjugates, not equal. H is Hermitian. With D=diag(i,2), the same Q gives a normal matrix with nonreal eigenvalue i; it is not Hermitian because a Hermitian eigenvalue must be real.

For `x=cos(theta)q_1+exp(i beta)sin(theta)q_2`, 0≤theta≤π/2, orthonormality gives ||x||=1. Its squared coordinate weights are cos²(theta) and sin²(theta), independent of beta. Under H its Rayleigh value is `rho=x*Hx=1+2sin²(theta)`, a real number between one and three. Expanding the two coordinates gives

`||Hx−rho x||=2sin(theta)cos(theta)`.

At theta=π/4, rho=2 and residual norm one. At either endpoint the residual is zero; the endpoints are different eigenlines. A small residual without identifying a target does not say which endpoint is approached. A repeated matrix 2I has zero residual at rho=2 for every unit vector, so it does not identify a preferred line at all.

### Exact executable conjugation audit

This tiny representation stores each Gaussian rational as `(real,imaginary)` with Fraction coordinates. It is exact finite arithmetic for these examples, not a general eigensolver. The function `ip` conjugates its first argument; `bilinear` deliberately does not.

```python
from fractions import Fraction as F

def add(a, b): return (a[0]+b[0], a[1]+b[1])
def mul(a, b): return (a[0]*b[0]-a[1]*b[1], a[0]*b[1]+a[1]*b[0])
def conj(a): return (a[0], -a[1])
def ip(u, v):
    result = (F(0), F(0))
    for a, b in zip(u, v): result = add(result, mul(conj(a), b))
    return result
def bilinear(u, v):
    result = (F(0), F(0))
    for a, b in zip(u, v): result = add(result, mul(a, b))
    return result
def show(z): return f"({z[0]},{z[1]})"
u = [(F(1), F(0)), (F(0), F(1))]
v = [(F(0), F(1)), (F(1), F(0))]
assert ip(u,u) == (F(2),F(0)) and ip(u,v) == (F(0),F(0))
assert bilinear(u,u) == (F(0),F(0))
print("u*u", show(ip(u,u)), "u*v", show(ip(u,v)))
print("u^T u", show(bilinear(u,u)), "u^T v", show(bilinear(u,v)))
H = [[(F(2),F(0)), (F(0),F(1))],
     [(F(0),F(-1)), (F(2),F(0))]]
def mv(A, x):
    return [ip([conj(a) for a in row], x) for row in A]
assert mv(H,u) == u
assert mv(H,v) == [mul((F(3),F(0)), z) for z in v]
print("Hermitian hand eigenvalues 1 3; both eigenvectors checked")
```

### Step by step: build `H` from its eigenpairs, mix the eigenvectors, and meet the residual

**Say it aloud.**

- `Q diag(1, 3) Q*` is read "Q times the diagonal matrix with entries one and three times Q star".
- `ρ = x*Hx` is read "rho equals x star H x". For a unit vector `x` this number is called the **Rayleigh quotient** or Rayleigh value of `x` (say "RAY-lee").
- `r = Hx − ρx` is read "r equals H x minus rho x". It is the **residual** of the claimed eigenpair `(ρ, x)`.
- `‖Hx − ρx‖ = 2 sin(θ) cos(θ)` is read "the norm of H x minus rho x equals two sine theta cosine theta".
- `e^{iβ}` is read "e to the i beta". It is the number of modulus 1 at angle `β`.

**How to think about it.** An eigenpair is a number `λ` and a nonzero vector `v` with `Av = λv`. Suppose someone hands you a pair `(ρ, x)` and claims it is an eigenpair. A program, a paper or your own derivation may be the source. There is one direct test: compute `Ax`, compute `ρx`, subtract. If the pair is exact, the difference is the zero vector. The difference `r = Ax − ρx` is called the residual, and its length `‖r‖` measures by how much the claimed pair fails the defining equation.

This test has three good properties. It needs only one matrix-vector product. It does not need to know how the pair was computed. And it needs no knowledge of the true eigenvalues. It is the honest check of any eigenvalue computation: whatever method produced the pair, the residual can be computed afterwards.

What the residual does **not** tell you directly is how far `ρ` is from a true eigenvalue or how far `x` is from a true eigenvector. Converting a small residual into those statements needs a theorem with premises. The remaining sections are about exactly that conversion.

The section's family `x(θ) = cos(θ)q₁ + e^{iβ}sin(θ)q₂` is a dial between the two eigenvectors of `H`. At `θ = 0` it is `q₁` (eigenvalue 1). At `θ = 90°` it is `q₂` up to the phase (eigenvalue 3). In between it is a mixture, and it is not an eigenvector.

**By hand, every step.** First rebuild `H` from its eigenpairs. `q₁ = (1, i)/√2`, `q₂ = (i, 1)/√2`.

1. `Q diag(1, 3) Q* = 1·q₁q₁* + 3·q₂q₂*`. Each `qq*` is a 2 by 2 matrix with entry `(j, k)` equal to `q_j·q̄_k`.
2. `q₁q₁*`: entries `(1·1̄, 1·ī, i·1̄, i·ī)/2 = (1, −i, i, 1)/2`. So `q₁q₁* = (1/2)[[1, −i], [i, 1]]`.
3. `q₂q₂*`: entries `(i·ī, i·1̄, 1·ī, 1·1̄)/2 = (1, i, −i, 1)/2`. So `q₂q₂* = (1/2)[[1, i], [−i, 1]]`.
4. `1·q₁q₁* + 3·q₂q₂* = (1/2)[[1 + 3, −i + 3i], [i − 3i, 1 + 3]] = (1/2)[[4, 2i], [−2i, 4]] = [[2, i], [−i, 2]]`.
5. That is `H`.

Now the mixture at `θ = 45°`, `β = 0`: `x = (q₁ + q₂)/√2`.

6. `q₁ + q₂ = (1 + i, i + 1)/√2`, so `x = (1 + i, 1 + i)/2`.
7. Length: `|1 + i|² = 2`, so `‖x‖² = (2 + 2)/4 = 1`. A unit vector.
8. `Hx` through the eigenpairs: `H(q₁ + q₂)/√2 = (1·q₁ + 3·q₂)/√2 = ((1, i) + 3(i, 1))/2 = (1 + 3i, 3 + i)/2`.
9. `Hx` directly, as a check: entry 0 is `2·(1 + i)/2 + i·(1 + i)/2 = (2 + 2i + i − 1)/2 = (1 + 3i)/2`. Entry 1 is `−i·(1 + i)/2 + 2·(1 + i)/2 = (−i + 1 + 2 + 2i)/2 = (3 + i)/2`. Same.
10. `ρ = x*Hx`: conjugate the entries of `x`: `(1 − i, 1 − i)/2`. Then `ρ = (1 − i)(1 + 3i)/4 + (1 − i)(3 + i)/4 = (1 − i)·(4 + 4i)/4 = (1 − i)(1 + i) = 1 − i² = 2`.
11. Formula check: `1 + 2 sin²(45°) = 1 + 2·(1/2) = 2`.
12. Residual: `Hx − 2x = ((1 + 3i) − 2(1 + i), (3 + i) − 2(1 + i))/2 = (−1 + i, 1 − i)/2`.
13. `‖r‖² = (|−1 + i|² + |1 − i|²)/4 = (2 + 2)/4 = 1`. So `‖r‖ = 1`.
14. Formula check: `2 sin(45°) cos(45°) = 2·(1/2) = 1`.

**By hand, every step.** The residual formula for every mixing angle, not only 45 degrees.

1. Put `c = cos θ`, `s = sin θ` and `z = e^{iβ}`. Then `x = cq₁ + zsq₂`, with `c² + s² = 1` and `|z| = 1`.
2. Apply the two eigenvalues: `Hx = cq₁ + 3zsq₂`. Orthonormality gives `ρ = x*Hx = c² + 3s² = 1 + 2s²`.
3. Subtract `ρx` coordinate by coordinate: `r = (1 − ρ)cq₁ + (3 − ρ)zsq₂ = −2s²cq₁ + 2zc²sq₂`.
4. Square the norm in this orthonormal basis: `‖r‖² = |−2s²c|² + |2zc²s|² = 4s⁴c² + 4c⁴s² = 4s²c²(s² + c²) = 4s²c²`.
5. Since `0 ≤ θ ≤ π/2`, both `s` and `c` are nonnegative. Taking the nonnegative square root gives `‖r‖ = 2sc`. The phase has disappeared through `|z|² = 1`; at 45 degrees this returns the independently calculated norm 1.

So halfway between the two eigenvectors the best available number is `ρ = 2`, which is at distance 1 from both eigenvalues, and the residual says so: it is 1.

**In Python, line by line.**

<!-- run:075-12 -->
```python
import numpy as np

q1 = np.array([1, 1j]) / np.sqrt(2)
q2 = np.array([1j, 1]) / np.sqrt(2)
Q = np.column_stack([q1, q2])
H = Q @ np.diag([1, 3]) @ Q.conj().T
print("Q diag(1, 3) Q* =\n", np.round(H, 12))

print(" theta(deg)  beta   |x|     rho      1+2sin^2   |Hx-rho x|  sin(2 theta)")
for degrees in (0, 15, 45, 75, 90):
    for beta in (0.0, 1.3):
        theta = np.radians(degrees)
        x = np.cos(theta) * q1 + np.exp(1j * beta) * np.sin(theta) * q2
        rho = np.vdot(x, H @ x)
        residual = np.linalg.norm(H @ x - rho * x)
        print(f"   {degrees:5d}     {beta:.1f}   {np.linalg.norm(x):.4f}  {rho.real:.4f}   {1 + 2 * np.sin(theta) ** 2:.4f}     "
              f"{residual:.4f}      {np.sin(2 * theta):.4f}")
```
<!-- out:075-12 -->
```text
Q diag(1, 3) Q* =
 [[2.+0.j 0.+1.j]
 [0.-1.j 2.+0.j]]
 theta(deg)  beta   |x|     rho      1+2sin^2   |Hx-rho x|  sin(2 theta)
       0     0.0   1.0000  1.0000   1.0000     0.0000      0.0000
       0     1.3   1.0000  1.0000   1.0000     0.0000      0.0000
      15     0.0   1.0000  1.1340   1.1340     0.5000      0.5000
      15     1.3   1.0000  1.1340   1.1340     0.5000      0.5000
      45     0.0   1.0000  2.0000   2.0000     1.0000      1.0000
      45     1.3   1.0000  2.0000   2.0000     1.0000      1.0000
      75     0.0   1.0000  2.8660   2.8660     0.5000      0.5000
      75     1.3   1.0000  2.8660   2.8660     0.5000      0.5000
      90     0.0   1.0000  3.0000   3.0000     0.0000      0.0000
      90     1.3   1.0000  3.0000   3.0000     0.0000      0.0000
```

- Lines 3 to 6: the eigenvectors, `Q`, and `H = Q diag(1, 3) Q*`. The printed matrix is `[[2, i], [−i, 2]]`.
- Line 13: the mixture `x`. `np.exp(1j * beta)` is `e^{iβ}`.
- Line 14: `np.vdot(x, H @ x)` is `x*Hx`. It comes back as a complex number whose imaginary part is zero up to rounding; `.real` is printed.
- Line 15: the residual norm.
- Output: for every angle the two values of `β` give identical rows. The relative phase changes the vector and changes nothing that is measured here. Columns 4 and 5 agree (`ρ = 1 + 2 sin²θ`), and columns 6 and 7 agree (`‖r‖ = sin 2θ`, the same as `2 sin θ cos θ`). The residual is 0 at both ends, and largest, 1, at 45 degrees.

**Picture.**

![A plot with the mixing angle from 0 to 90 degrees on the horizontal axis. A solid blue curve, the residual, rises from 0 to 1 at 45 degrees and falls back to 0. A dashed red curve, the distance from rho to the nearest eigenvalue, rises more slowly from 0 to 1 at 45 degrees, makes a corner, and falls to 0. The area between them is shaded. A dotted grey curve, rho, rises from 1 to 3. A black dot marks 45 degrees where residual and distance are both 1.](../../figures/075_residual_vs_angle.png)

Look first at the horizontal axis: it is the dial `θ`. At the left end `x` is the eigenvector for 1, at the right end the eigenvector for 3. The dotted grey curve is the Rayleigh value `ρ`, moving from 1 to 3. The solid blue curve is the residual. The dashed red curve is the distance from `ρ` to the nearer of the two eigenvalues. The red curve is never above the blue one: the eigenvalue error is at most the residual. They touch at 45 degrees (the black dot) and at both ends. Away from those points the red curve is far below the blue one; near the ends it hugs the axis while the blue curve leaves it at a slope. A later section proves the inequality, and the investigation near the end of the lesson measures how much smaller the red curve is.

**In Python, line by line.** The lesson's exact program, with its output now recorded.

<!-- run:075-13 -->
```python
from fractions import Fraction as F

def add(a, b): return (a[0]+b[0], a[1]+b[1])
def mul(a, b): return (a[0]*b[0]-a[1]*b[1], a[0]*b[1]+a[1]*b[0])
def conj(a): return (a[0], -a[1])
def ip(u, v):
    result = (F(0), F(0))
    for a, b in zip(u, v): result = add(result, mul(conj(a), b))
    return result
def bilinear(u, v):
    result = (F(0), F(0))
    for a, b in zip(u, v): result = add(result, mul(a, b))
    return result
def show(z): return f"({z[0]},{z[1]})"
u = [(F(1), F(0)), (F(0), F(1))]
v = [(F(0), F(1)), (F(1), F(0))]
assert ip(u,u) == (F(2),F(0)) and ip(u,v) == (F(0),F(0))
assert bilinear(u,u) == (F(0),F(0))
print("u*u", show(ip(u,u)), "u*v", show(ip(u,v)))
print("u^T u", show(bilinear(u,u)), "u^T v", show(bilinear(u,v)))
H = [[(F(2),F(0)), (F(0),F(1))],
     [(F(0),F(-1)), (F(2),F(0))]]
def mv(A, x):
    return [ip([conj(a) for a in row], x) for row in A]
assert mv(H,u) == u
assert mv(H,v) == [mul((F(3),F(0)), z) for z in v]
print("Hermitian hand eigenvalues 1 3; both eigenvectors checked")
```
<!-- out:075-13 -->
```text
u*u (2,0) u*v (0,0)
u^T u (0,0) u^T v (0,2)
Hermitian hand eigenvalues 1 3; both eigenvectors checked
```

- Line 1: `Fraction` is exact rational arithmetic ([lesson 063](../07_scientific_python/063_floating_point_rounding_and_error.md) explains why floats are not exact).
- Lines 3 to 5: a complex number is stored as a pair `(real, imaginary)` of fractions. `add` adds the parts. `mul` is the rule `(a + bi)(c + di) = (ac − bd) + (ad + bc)i`. `conj` changes the sign of the second part.
- Lines 6 to 9: `ip` is the inner product: it conjugates each entry of its **first** argument before multiplying.
- Lines 10 to 13: `bilinear` is the same loop without the conjugate. It is the wrong product, kept on purpose for comparison.
- Lines 15 and 16: `u = (1, i)` and `v = (i, 1)` as pairs.
- Lines 17 to 20: the asserts and the first two printed lines: `u*u = (2,0)` means `2 + 0i`; `u*v = (0,0)`; `uᵀu = (0,0)`, the wrong zero; `uᵀv = (0,2)`, that is `2i`.
- Lines 21 to 24: `H` as a table of pairs, and `mv`, the matrix-vector product. `mv` reuses `ip` and conjugates each row entry first, because `ip` will conjugate it a second time; two conjugations give back the entry.
- Lines 25 and 26: the asserts `Hu = u` and `Hv = 3v` are the residual test in exact arithmetic: the residuals are exactly zero.

**By hand, every step.** Three claimed eigenpairs of `H`, tested by their residuals.

1. Claim A: `(ρ, x) = (2, (1, 0))`. `Hx = (2·1 + i·0, −i·1 + 2·0) = (2, −i)`. `ρx = (2, 0)`. `r = (0, −i)`. `‖r‖ = 1`. `‖x‖ = 1`. Residual 1: the claim fails badly. (The diagonal entry 2 is not an eigenvalue.)
2. Claim B: `(3, (1, i))`. `Hx = (1, i)` (computed earlier). `ρx = (3, 3i)`. `r = (−2, −2i)`. `‖r‖ = √(4 + 4) = √8`. `‖x‖ = √2`. Normalized residual `√8/√2 = 2`. The value 3 is a true eigenvalue and the vector `(1, i)` is a true eigenvector, but they do not belong together. A pair is tested as a pair.
3. Claim C: `(1.01, (1, i))`. `Hx = (1, i)`. `ρx = (1.01, 1.01i)`. `r = (−0.01, −0.01i)`. `‖r‖ = 0.01·√2`. Normalized: `0.01`. The value is off by 0.01 and the residual is 0.01.
4. Claim C with the vector multiplied by 10: `r` is multiplied by 10 as well, `‖r‖ = 0.1·√2`, and `‖x‖ = 10√2`. Normalized residual `0.01`, unchanged. Dividing by `‖x‖` makes the test independent of the length of the vector.

**In Python, line by line.**

<!-- run:075-14 -->
```python
import numpy as np


def residual_norm(A, value, vector):
    """Return |A v - value v| / |v|. A zero vector is rejected: it is not an eigenvector."""
    length = np.linalg.norm(vector)
    if length == 0:
        raise ValueError("the zero vector cannot be an eigenvector")
    return float(np.linalg.norm(A @ vector - value * vector) / length)


H = np.array([[2, 1j], [-1j, 2]])
claims = [
    ("true pair", 1, np.array([1, 1j])),
    ("true pair", 3, np.array([1j, 1])),
    ("wrong vector", 2, np.array([1, 0])),
    ("right value, wrong vector", 3, np.array([1, 1j])),
    ("close value", 1.01, np.array([1, 1j])),
    ("same pair, vector times 10", 1.01, np.array([10, 10j])),
]
for label, value, vector in claims:
    print(f"{label:28s} value {value:<5} vector {str(vector):16s} residual {residual_norm(H, value, vector):.6f}")

try:
    residual_norm(H, 1, np.array([0, 0]))
except ValueError as error:
    print("zero vector:", error)
```
<!-- out:075-14 -->
```text
true pair                    value 1     vector [1.+0.j 0.+1.j]  residual 0.000000
true pair                    value 3     vector [0.+1.j 1.+0.j]  residual 0.000000
wrong vector                 value 2     vector [1 0]            residual 1.000000
right value, wrong vector    value 3     vector [1.+0.j 0.+1.j]  residual 2.000000
close value                  value 1.01  vector [1.+0.j 0.+1.j]  residual 0.010000
same pair, vector times 10   value 1.01  vector [10. +0.j  0.+10.j] residual 0.010000
zero vector: the zero vector cannot be an eigenvector
```

- Lines 4 to 9: `residual_norm` returns `‖Av − value·v‖/‖v‖`. It rejects the zero vector first, because `A·0 − ρ·0 = 0` for every `ρ`: the zero vector would pass any eigenvalue claim, and it is not an eigenvector.
- Lines 13 to 20: six claims, including the three computed by hand.
- Output: the two true pairs have residual 0; the hand values `1`, `2` and `0.01` appear; scaling the vector by 10 changes nothing; the zero vector is refused with a message.

**Common mistake.** Checking an eigenvalue and an eigenvector separately. Claim B above has a correct value and a correct vector and a residual of 2. Sorting eigenvalues without applying the same reordering to the columns of the eigenvector matrix produces exactly this error. Repair: reorder both with the same index array, and test `A @ V[:, k]` against `values[k] * V[:, k]` after any reordering.

**Common mistake.** Reporting `‖Ax − ρx‖` for a vector that is not normalized. The number then depends on the length of `x`, which carries no information. Divide by `‖x‖`. When matrices of different sizes are compared, also divide by nonzero `‖A‖`, so that "small" means small relative to the matrix. For `A = 0` use the explicit convention in Problem 5.

**Why a researcher cares.** Any claim of the form "this direction is an eigenvector of this matrix" or "this matrix has eigenvalue λ" in a paper or a notebook can be checked in one line, without trusting the method that produced it. If you compute eigenpairs with a library, an iterative method, or a GPU routine in reduced precision, compute the residuals and report the largest one.

## A residual is an exact matrix backward error

Fix A∈C^(n×n), a unit x∈C^n and rho∈C, with r=Ax−rho x. We ask for the smallest E∈C^(n×n) satisfying `(A+E)x=rho x`. These are unrestricted **complex** matrix perturbations, even if A happens to be real, Hermitian or normal. That constraint says Ex=−r. It immediately gives ||E||₂≥||r||, and ||E||F≥||E||₂≥||r||.

Construct `E_0=−r x*`. Since x\*x=1, E_0x=−r. For a unit y, ||E_0y||=||r|| |x\*y|≤||r|| by Cauchy–Schwarz; equality is attained at y=x. Thus ||E_0||₂=||r||. Its entry squares sum to

`||E_0||F²=Σ_ij |r_i|²|x_j|²=||r||²||x||²=||r||²`.

The lower bounds and this construction prove both exact minima. Zero residual gives E_0=0. For a nonzero unnormalized x, the corresponding construction is `E_0=−r x*/||x||²`, and both minima are `||r||/||x||`. For x=0, every scalar satisfies the zero-vector equation but there is no proposed eigenvector; reject that case rather than report a perfect eigenpair.

The minimizing E_0 need not retain matrix structure. For the scalar A=[0], x=[1], rho=i, it is E_0=[i] with norm one. No real or Hermitian scalar perturbation can make the eigenvalue i. A real-preserving or Hermitian-preserving backward-error problem is a different constrained minimization and is not proved by this construction.

### Step by step: what a residual proves without any assumption

**Say it aloud.**

- `(A + E)x = ρx` is read "A plus E, times x, equals rho x". In words: the pair is an exact eigenpair of a nearby matrix.
- `E₀ = −r x*` is read "E sub zero equals minus r x star". It is a column times a row: a matrix.
- `‖E₀‖₂ = ‖r‖` is read "the two-norm of E zero equals the norm of r".
- "Backward error" is read as written. It is the size of the smallest change to the **problem** that makes the computed answer exact.
- "Forward error" is the distance from the computed answer to the true answer.

**How to think about it.** There are two ways to judge an approximate answer ([lesson 068](068_numerical_elimination_pivoting_and_backward_error.md) introduced them for linear systems).

- Forward: how far is my answer from the true answer? For an eigenvalue: `|ρ − λ|`.
- Backward: for which nearby problem is my answer exactly right, and how near is that problem? For an eigenpair: how small a matrix `E` makes `(ρ, x)` an exact eigenpair of `A + E`?

This section answers the backward question completely, for every square matrix, with no premise on `A`: **the smallest such `E` has size exactly `‖r‖/‖x‖`**, in the operator norm and in the Frobenius norm. So the residual is not only a symptom. It is an exact measurement: the distance from `A` to the nearest matrix that has `(ρ, x)` as an eigenpair.

The argument has two halves, and it helps to name them.

- **No smaller change works.** `(A + E)x = ρx` rearranges to `Ex = ρx − Ax = −r`. For a unit `x`, any matrix that sends `x` to `−r` must have operator norm at least `‖−r‖ = ‖r‖`, because the operator norm is the largest stretch and this one vector is already stretched to length `‖r‖`.
- **A change of exactly that size exists.** `E₀ = −r x*` sends `x` to `−r·(x*x) = −r`, and it sends every vector orthogonal to `x` to zero. So its largest stretch is `‖r‖`.

Why this matters in practice: the entries of `A` are rarely exact. They carry rounding error, measurement error or training noise of some size `η`. If `η` describes an unrestricted complex operator-norm ball about `A`, and the exact normalized residual `‖r‖/‖x‖` is at most `η`, the pair is exact for some matrix in that ball. A smaller residual is still possible; it does not by itself reduce uncertainty in the intended matrix. For stored `A = [1]`, `x = [1]`, `ρ = 1.005` and `η = 0.01`, the residual is `0.005`; replacing `ρ` by 1 reduces it to zero. A real-only or structure-preserving uncertainty model needs its own perturbation argument.

**By hand, every step.** The lesson's example: `A = diag(1, 3)`, `x = (3/5, 4i/5)`, `ρ = 1`.

1. Is `x` a unit vector? `|3/5|² + |4i/5|² = 9/25 + 16/25 = 1`. Yes.
2. `Ax = (1·3/5, 3·4i/5) = (3/5, 12i/5)`.
3. `ρx = (3/5, 4i/5)`.
4. `r = Ax − ρx = (0, 12i/5 − 4i/5) = (0, 8i/5)`.
5. `‖r‖ = |8i/5| = 8/5 = 1.6`.
6. `x* = (3/5, −4i/5)`: the row of conjugated entries.
7. `E₀ = −r x*` has entry `(j, k) = −r_j·x̄_k`. Row 0: `r₀ = 0`, so both entries are 0.
8. Row 1, column 0: `−(8i/5)(3/5) = −24i/25`.
9. Row 1, column 1: `−(8i/5)(−4i/5) = 32i²/25 = −32/25`.
10. `E₀ = [[0, 0], [−24i/25, −32/25]]`.
11. Check `E₀x = −r`: row 0 gives 0. Row 1: `(−24i/25)(3/5) + (−32/25)(4i/5) = −72i/125 − 128i/125 = −200i/125 = −8i/5`. And `−r = (0, −8i/5)`. Equal.
12. Frobenius norm: `|−24i/25|² + |−32/25|² = 576/625 + 1024/625 = 1600/625 = 64/25`. Root: `8/5`. Equal to `‖r‖`.
13. So `(A + E₀)x = ρx` exactly, with `A + E₀ = [[1, 0], [−24i/25, 3 − 32/25]] = [[1, 0], [−0.96i, 1.72]]`.
14. `E₀` is not Hermitian: its `(0, 1)` entry is 0 and its `(1, 0)` entry is not. The nearby matrix `A + E₀` is not Hermitian and not normal, although `A` is both. The smallest repair does not respect the structure of `A`.

**In Python, line by line.**

<!-- run:075-15 -->
```python
import numpy as np

A = np.diag([1.0, 3.0]).astype(complex)
x = np.array([3 / 5, 4j / 5])
rho = 1.0

r = A @ x - rho * x
E0 = -np.outer(r, x.conj())                 # E0 = -r x*
print("|x| =", round(float(np.linalg.norm(x)), 12))
print("r   =", r, "  |r| =", round(float(np.linalg.norm(r)), 12))
print("E0  =\n", np.round(E0, 12))
print("E0 x + r           =", np.round(E0 @ x + r, 12))
print("(A + E0) x - rho x =", np.round((A + E0) @ x - rho * x, 12))
print("operator norm of E0  =", round(float(np.linalg.norm(E0, 2)), 12))
print("Frobenius norm of E0 =", round(float(np.linalg.norm(E0)), 12))
print("E0 Hermitian:", bool(np.allclose(E0, E0.conj().T)))
print("eigenvalues of A + E0:", np.round(np.linalg.eigvals(A + E0), 12))

rng = np.random.default_rng(1)
smaller = 0
for _ in range(20000):
    E = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
    E = E - np.outer(E @ x + r, x.conj())   # impose E x approximately -r; keep the remaining action random
    assert np.allclose(E @ x, -r)
    if np.linalg.norm(E, 2) < np.linalg.norm(r) - 1e-12:
        smaller += 1
print("random matrices with E x = -r and a smaller operator norm:", smaller, "of 20000")
```
<!-- out:075-15 -->
```text
|x| = 1.0
r   = [0.+0.j  0.+1.6j]   |r| = 1.6
E0  =
 [[-0.  -0.j   -0.  -0.j  ]
 [-0.  -0.96j -1.28-0.j  ]]
E0 x + r           = [0.+0.j 0.+0.j]
(A + E0) x - rho x = [0.+0.j 0.-0.j]
operator norm of E0  = 1.6
Frobenius norm of E0 = 1.6
E0 Hermitian: False
eigenvalues of A + E0: [1.72+0.j 1.  +0.j]
random matrices with E x = -r and a smaller operator norm: 0 of 20000
```

- Line 7: the residual vector, `(0, 1.6i)`.
- Line 8: `np.outer(r, x.conj())` is the column `r` times the row `x*`; the minus sign makes `E₀`.
- Lines 12 and 13: both checks round to zero vectors at twelve decimal places. They numerically check the exact-arithmetic identities `E₀x = −r` and `(A + E₀)x = ρx`; the display does not prove the stored vectors satisfy them exactly.
- Lines 14 and 15: the operator norm and the Frobenius norm of `E₀` are both `1.6`.
- Line 16: `E₀` is not Hermitian.
- Line 17: the eigenvalues of `A + E₀` are `1` and `1.72`. The claimed value `ρ = 1` is among them.
- Lines 19 to 28: an attack on the "no smaller change works" half. 20000 random matrices are each corrected to make `Ex ≈ −r`, checked by `np.allclose`. In exact arithmetic with an exactly unit `x`, the update `E′ = E − (Ex + r)x*` gives `E′x + r = (Ex + r)(1 − x*x) = 0`; it leaves the action on vectors orthogonal to `x` unchanged. Stored inputs and rounded operations need not make this exactly zero. In the first trial, the first entry of `E′x + r` is approximately `5.55·10⁻¹⁷ − 1.11·10⁻¹⁶i`, although the tolerance check passes. None has an operator norm below `‖r‖`. A random search cannot prove a minimum; the proof is the one-line argument above, and the search is a check that the code and the argument agree.

**How to think about it.** The same check applied to a library. `np.linalg.eig` computes eigenpairs of a general square matrix. Its documentation states the contract: the outputs "satisfy the equations `a @ eigenvectors[:,i] = eigenvalues[i] * eigenvectors[:,i]`" (source 3). The run below reports nonzero computed residuals below `10⁻¹³` for this random matrix. These are diagnostics; applying the exact backward theorem to stored data requires allowance for residual-evaluation error, as the final section explains.

The second half of the snippet calls the wrong routine on purpose. `np.linalg.eigh` is for Hermitian or real symmetric matrices. Its documentation says the calculation "is done with the lower triangular part" by default (source 4). The run below shows what that means for a matrix that is not symmetric: the routine raises no error and returns eigenpairs of a different matrix.

<!-- run:075-16 -->
```python
import numpy as np

rng = np.random.default_rng(0)
A = rng.standard_normal((5, 5)) + 1j * rng.standard_normal((5, 5))
values, vectors = np.linalg.eig(A)

print("eigenvalue             residual below 1e-13   residual exactly 0")
for k in range(5):
    v = vectors[:, k]
    residual = np.linalg.norm(A @ v - values[k] * v)
    print(f"{values[k]:+.6f}    {str(bool(residual < 1e-13)):>10s}            {str(bool(residual == 0)):>8s}")

B = np.array([[2.0, 1.0], [4.0, 2.0]])
bad_values, bad_vectors = np.linalg.eigh(B)        # wrong tool: B is not symmetric
good_values, good_vectors = np.linalg.eig(B)
print()
print("B =", B.tolist(), " symmetric:", bool(np.allclose(B, B.T)))
print("eigh says:", bad_values, " residuals:",
      [round(float(np.linalg.norm(B @ bad_vectors[:, k] - bad_values[k] * bad_vectors[:, k])), 4) for k in range(2)])
print("eig says: ", np.round(good_values, 12) + 0.0, " residuals:",
      [round(float(np.linalg.norm(B @ good_vectors[:, k] - good_values[k] * good_vectors[:, k])), 4) for k in range(2)])
```
<!-- out:075-16 -->
```text
eigenvalue             residual below 1e-13   residual exactly 0
-0.065095+3.034118j          True               False
+1.470004-2.017392j          True               False
-1.917587+0.163202j          True               False
+0.576003+1.148335j          True               False
+0.356474-0.476625j          True               False

B = [[2.0, 1.0], [4.0, 2.0]]  symmetric: False
eigh says: [-2.  6.]  residuals: [2.1213, 2.1213]
eig says:  [4.+0.j 0.+0.j]  residuals: [0.0, 0.0]
```

- Lines 3 to 5: a random 5 by 5 complex matrix with a fixed seed, and its computed eigenpairs. The eigenvalues are complex and in no particular order ("not necessarily ordered", source 3).
- Lines 7 to 11: each residual is below `10⁻¹³`, and none is exactly 0.
- Lines 13 to 15: `B = [[2, 1], [4, 2]]` is not symmetric. `eigh` reads the lower triangle (the entries 2, 4, 2), so it works on `[[2, 4], [4, 2]]`, whose eigenvalues are `2 − 4 = −2` and `2 + 4 = 6`.
- Lines 18 to 21: the true eigenvalues of `B` solve `t² − 4t + 0 = 0`: they are 0 and 4. The residuals, computed with the real `B`, expose the error: `2.1213` for both pairs from `eigh`, and `0.0` for the pairs from `eig`.
- By-hand check of one residual: the `eigh` pair for 6 is `v = (1, 1)/√2`. `Bv = (3, 6)/√2`, `6v = (6, 6)/√2`, difference `(−3, 0)/√2`, length `3/√2 ≈ 2.1213` to four decimal places.

**Common mistake.** Calling `eigh` because "it is faster and returns sorted real eigenvalues" on a matrix that is only nearly symmetric, or not symmetric at all. The output looks clean: real, sorted, orthonormal vectors. It is the answer to a different question. The residual against the original matrix catches it at once. Repair: symmetrize on purpose (`(A + A.conj().T)/2`) and say so, or call `eig`.

**Common mistake.** Reading the backward result as a forward result. "The residual is `10⁻⁸`" proves that `(ρ, x)` is an exact eigenpair of some matrix within `10⁻⁸` of `A`. It does not yet say that `ρ` is within `10⁻⁸` of an eigenvalue of `A`. For normal matrices the next section proves that it is. For other matrices it can be false by a wide margin, and the section after that shows a case.

**Common mistake.** Assuming the nearby matrix has the same structure. The lesson's scalar example: `A = [0]`, `x = [1]`, `ρ = i`. The repair is `E₀ = [i]`. No real number and no Hermitian 1 by 1 matrix (a real number) can make the eigenvalue `i`. If the question is "is `(ρ, x)` an eigenpair of a nearby **real** matrix" or "of a nearby **Hermitian** matrix", this construction does not answer it.

**Why a researcher cares.** Weights of a trained network are known only up to the noise of training: a different seed or one more step changes them. To compare an eigenpair residual with such input uncertainty, first express both in the same norm and state the allowed perturbation field and structure. A normalized exact residual below an unrestricted complex operator-norm uncertainty radius places the pair inside that uncertainty model; it does not identify the intended eigenpair. If someone reports eigenvalues without residuals, the report cannot be checked. The same reading applies to any computed decomposition: reconstruct, subtract, take the norm, and compare with the size of the uncertainty in the input.

## Normal residuals bound eigenvalue distance

Now require the original A to be normal and use its proved unitary eigenbasis. Write x=Qc, ||c||=1. Then

`r=Q diag(lambda_j−rho)c`, so `||r||²=Σ_j |lambda_j−rho|²|c_j|²`.

Let d=min_j|lambda_j−rho|. Every summand is at least d²|c_j|², and the weights sum to one. Thus

`dist(rho,σ(A))≤||r||`.

For nonzero unnormalized x the bound is ||r||/||x||. This guarantees proximity to **at least one** eigenvalue; it does not select a named eigenvalue or eigenvector. It refers to the original normal A. The rank-one perturbed matrix need not itself be normal.

For Hermitian A and rho=x\*Ax, the coordinate expression rho=Σlambda_j|c_j|² is real and lies between the least and greatest eigenvalues. Moreover x\*r=x\*Ax−rho=0. The Rayleigh residual is orthogonal to x, but can be nonzero. For complex normal A that is not Hermitian, the same weighted sum lies in the convex hull of its complex eigenvalues; calling it a real interval would be incorrect.

### Proper-subspace accuracy requires a gap

Choose a subspace S spanned by a declared set of eigenvectors of the normal A. For a proper S with a nonempty excluded index set, suppose

`sep=min_(j outside S)|lambda_j−rho|>0`.

The outside projection of x has squared norm Σ_outside|c_j|². The residual identity therefore implies

`||(I−P_S)x||≤||r||/sep`.

For S=C^n the left side is zero exactly; no minimum over an empty set or division is used. If sep=0 the displayed quotient is unavailable. For a repeated eigenvalue, a target consisting of only one arbitrary line inside its eigenspace leaves another identical eigenvalue outside; at that eigenvalue sep=0. The whole repeated eigenspace is the natural identifiable target.

For unit target eigenvector v, define the angle to its complex line by `cos(theta)=|v*x|`, theta∈[0,π/2]. Then ||(I−vv\*)x||=sin(theta). The absolute value removes phase. Expanding entry squares also gives `||xx*−vv*||F²=2(1−|v*x|²)`. This projector metric compares lines rather than arbitrary signs or phases. It still needs a gap to be inferred from a residual.

### A hand case attaining the subspace bound

Let A=diag(1,3), x=(3/5,4i/5), rho=1. Then ||x||=1 and r=(0,8i/5). The distance to the spectrum is zero: rho already equals an eigenvalue. Yet x has outside component 4/5 relative to S=span(e_1). Here sep=2, so ||r||/sep=(8/5)/2=4/5, exactly the outside component. Exact eigenvalue accuracy did not imply eigenvector accuracy.

The minimizing perturbation is `E_0=[[0,0],[−24i/25,−32/25]]`. Its Frobenius squared norm is 64/25; it is not Hermitian. Use exact rational real and imaginary parts to verify the constraints:

```python
from fractions import Fraction as F

x = [(F(3,5),F(0)), (F(0),F(4,5))]
r = [(F(0),F(0)), (F(0),F(8,5))]
def mul(a,b): return (a[0]*b[0]-a[1]*b[1], a[0]*b[1]+a[1]*b[0])
def add(a,b): return (a[0]+b[0],a[1]+b[1])
def conj(a): return (a[0],-a[1])
def neg(a): return (-a[0],-a[1])
def sq(a): return a[0]**2+a[1]**2
E = [[neg(mul(ri,conj(xj))) for xj in x] for ri in r]
Ex = []
for row in E:
    total = (F(0),F(0))
    for a,b in zip(row,x): total = add(total,mul(a,b))
    Ex.append(total)
assert Ex == [neg(z) for z in r]
assert sum(sq(z) for z in x) == 1
assert sum(sq(z) for row in E for z in row) == F(64,25)
assert E[1] == [(F(0),F(-24,25)),(F(-32,25),F(0))]
print("residual_squared", sum(sq(z) for z in r))
print("minimal_complex_backward_error 8/5; Frobenius_squared", sum(sq(z) for row in E for z in row))
print("eigenvalue_distance 0; outside_projection 4/5; gap_bound 4/5")
print("rank_one_constraint exact; Hermitian_preservation false")
```

### Step by step: from a small residual to a nearby eigenvalue, when the matrix is normal

**Say it aloud.**

- `dist(ρ, σ(A)) ≤ ‖r‖` is read "the distance from rho to the spectrum of A is at most the norm of r".
- `min_j |λ_j − ρ|` is read "the minimum over j of the modulus of lambda j minus rho".
- `x = Qc` is read "x equals Q c": `c` is the list of coordinates of `x` in the eigenbasis. `c = Q*x`.
- `sep` is read "sep" or "the separation": the distance from `ρ` to the nearest eigenvalue that is **not** in the target set.
- `‖(I − P_S)x‖ ≤ ‖r‖/sep` is read "the norm of the part of x outside S is at most the norm of r over sep".

**How to think about it.** This is the forward statement, and it has a premise: `A` is normal. Then `A = QDQ*` with `Q` unitary, and the whole calculation can be moved into the eigenbasis, where `A` is the diagonal matrix of eigenvalues.

In the eigenbasis `x` has coordinates `c₁, ..., c_n` with `Σ|c_j|² = ‖x‖² = 1`. Think of `|c_j|²` as weights that sum to 1. The matrix multiplies coordinate `j` by `λ_j`, so `Ax − ρx` has coordinates `(λ_j − ρ)c_j`. Because `Q` keeps lengths,

`‖r‖² = Σ_j |λ_j − ρ|² |c_j|²`.

Read the right side as a weighted average of the squared distances from `ρ` to the eigenvalues. An average is at least its smallest term. So the squared distance to the nearest eigenvalue is at most `‖r‖²`.

**How to think about it.** The **convex hull** of the eigenvalues is the set of all weighted sums `Σ_j α_jλ_j` with real weights `α_j ≥ 0` and `Σ_j α_j = 1`. Say “all averages of the eigenvalues with nonnegative weights.” For two distinct eigenvalues this is the line segment joining them in the complex plane. For example, equal weights on `i` and `2` give `(i + 2)/2 = 1 + i/2`, a point on that segment. The Rayleigh value `x*Ax = Σ_j λ_j|c_j|²` lies in this set because the squared coordinate moduli are precisely such weights. For Hermitian `A`, all the eigenvalues are real, so their convex hull is the real interval from the least to the greatest.

Where was "normal" used? In one place: `Q` is unitary, so the length of `r` equals the length of its coordinate vector. For a matrix that is not normal, an eigenvector basis (if one exists) is not orthonormal, changing to it can shrink or stretch lengths by a large factor, and the argument fails at that step. For a diagonalizable matrix `A = VDV⁻¹`, the Bauer–Fike theorem gives `dist(ρ, σ(A)) ≤ κ₂(V)‖r‖` for unit `x`. Here `κ₂(V) = ‖V‖₂‖V⁻¹‖₂`, and `V` contains the chosen eigenvectors (secondary source; not proved in this lesson). For normal `A` we can choose `V` unitary, giving `κ₂(V) = 1`. Other choices need not have that value: `A = D = diag(1, 3)` and `V = diag(2, 1)` still satisfy `A = VDV⁻¹`, but `‖V‖₂ = 2` and `‖V⁻¹‖₂ = 1`, so `κ₂(V) = 2`.

The theorem gives the distance to **some** eigenvalue. It does not say which one, and it says nothing yet about the vector.

**By hand, every step.** `H = [[2, i], [−i, 2]]` with eigenvalues 1, 3 and eigenvectors `q₁ = (1, i)/√2`, `q₂ = (i, 1)/√2`. Claimed pair: `ρ = 2.9`, `x = (i, 1.2)`. The vector is not normalized, so the bound is `‖r‖/‖x‖`.

1. `‖x‖² = |i|² + 1.2² = 1 + 1.44 = 2.44`.
2. Coordinates in the eigenbasis. `c₁ = q₁*x = (1̄·i + ī·1.2)/√2 = (i − 1.2i)/√2 = −0.2i/√2`.
3. `c₂ = q₂*x = (ī·i + 1̄·1.2)/√2 = (1 + 1.2)/√2 = 2.2/√2`.
4. Check the weights: `|c₁|² + |c₂|² = 0.04/2 + 4.84/2 = 0.02 + 2.42 = 2.44 = ‖x‖²`.
5. `‖r‖² = |1 − 2.9|²·|c₁|² + |3 − 2.9|²·|c₂|² = 3.61·0.02 + 0.01·2.42 = 0.0722 + 0.0242 = 0.0964`.
6. `‖r‖²/‖x‖² = 0.0964/2.44 = 241/6100 ≈ 0.039508` to six decimal places. Root: `‖r‖/‖x‖ = √(241/6100) ≈ 0.1988` to four decimal places.
7. Distance from `ρ = 2.9` to the spectrum: `min(|2.9 − 1|, |2.9 − 3|) = min(1.9, 0.1) = 0.1`.
8. The bound: `0.1 ≤ 0.1988`. It holds, with room: the small weight on the far eigenvalue 1 (distance 1.9) contributes most of the residual.

Equality case: `ρ = 2`, `x = (1, 0)`. `c₁ = 1/√2`, `c₂ = ī/√2 = −i/√2`, weights `1/2` and `1/2`. `‖r‖² = |1 − 2|²/2 + |3 − 2|²/2 = 1`. Distance: 1. The bound holds with equality, because `ρ` is equally far from both eigenvalues.

**In Python, line by line.**

<!-- run:075-17 -->
```python
import numpy as np

rng = np.random.default_rng(2)


def random_unitary(n):
    M = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    return np.linalg.qr(M)[0]


trials, violations, tightest = 20000, 0, np.inf
for _ in range(trials):
    n = int(rng.integers(2, 6))
    Q = random_unitary(n)
    eigenvalues = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    A = Q @ np.diag(eigenvalues) @ Q.conj().T            # normal by construction
    x = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    rho = rng.standard_normal() + 1j * rng.standard_normal()
    residual = np.linalg.norm(A @ x - rho * x) / np.linalg.norm(x)
    distance = np.abs(eigenvalues - rho).min()
    if distance > residual + 1e-12:
        violations += 1
    tightest = min(tightest, residual - distance)
print("trials:", trials)
print("cases with distance > residual:", violations)
print(f"smallest (residual - distance): {tightest:.6f}")

H = np.array([[2, 1j], [-1j, 2]])
print()
print("H with eigenvalues 1 and 3, claimed value rho, vector x:")
for rho, x in [(1.2, np.array([1, 1j])), (2.0, np.array([1, 0])), (2.9, np.array([1j, 1.2])), (5.0, np.array([1j, 1]))]:
    residual = np.linalg.norm(H @ x - rho * x) / np.linalg.norm(x)
    distance = min(abs(rho - 1), abs(rho - 3))
    print(f"  rho = {rho}: distance to spectrum {distance:.4f} <= residual {residual:.4f}: {bool(distance <= residual + 1e-12)}")
```
<!-- out:075-17 -->
```text
trials: 20000
cases with distance > residual: 0
smallest (residual - distance): 0.000008

H with eigenvalues 1 and 3, claimed value rho, vector x:
  rho = 1.2: distance to spectrum 0.2000 <= residual 0.2000: True
  rho = 2.0: distance to spectrum 1.0000 <= residual 1.0000: True
  rho = 2.9: distance to spectrum 0.1000 <= residual 0.1988: True
  rho = 5.0: distance to spectrum 2.0000 <= residual 2.0000: True
```

- Lines 6 to 8: `random_unitary` takes a random complex matrix and keeps the `Q` factor of its QR factorization ([lesson 027](../03_linear_algebra/027_orthogonality_least_squares_and_qr.md)), whose columns are orthonormal.
- Lines 12 to 16: one trial. A size between 2 and 5, a random unitary `Q`, random complex eigenvalues, and `A = Q diag(λ) Q*`. This matrix is normal by construction, and its eigenvalues are known without any eigenvalue routine.
- Lines 17 to 20: a random vector and a random complex `ρ`, the normalized residual, and the true distance to the spectrum.
- Lines 21 and 22: count a violation if the distance exceeds the residual by more than `10⁻¹²` (the allowance is for rounding in the computed residual).
- Output: 0 violations in 20000 trials. The smallest gap between residual and distance found was `0.000008`: random trials come close to equality, and never cross.
- Last four lines: the hand cases. `ρ = 2.9` gives `0.1000 ≤ 0.1988`. The other three are equality cases: an exact eigenvector with a wrong value (`ρ = 1.2` and `ρ = 5`), and the equal-distance case `ρ = 2`.

A simulation of 20000 trials checks the inequality on the sampled inputs; it need not expose an incorrect constant. The proof is the weighted-average argument. To test the constant, also use an exact equality case: `A = I₂`, `ρ = 0`, `x = e₁` gives both distance and residual equal to 1. Any proposed coefficient smaller than 1 fails on that case, even if it passes every random trial.

**Picture.**

![A scatter plot on logarithmic axes. Horizontal: the residual. Vertical: the distance from rho to the nearest eigenvalue. A black diagonal line marks distance equal to residual; the region above it is shaded and labelled forbidden for a normal matrix. Six hundred small blue dots all lie on or below the line, many close to it. Four large red crosses, labelled K = 1, 3, 10 and 30, lie at height 1 inside the shaded region, further left for larger K.](../../figures/075_bound_scatter.png)

**Moving picture.** [Complex length and the eigenpair residual](../../viz/pages/075_complex_length_and_residual.html) Start with z = 3 + 4i and the cancellation in u = (1, i), then draw residual discs for A = diag(1, 3). For Aₖ = [[0, K], [0, 0]], the disc around ρ = 1 shrinks while the only eigenvalue stays at zero. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, sliders for the complex number, the trial value, the unit vector and K, plus a matrix switch, 2 questions to answer before you look, and a Python program that prints the same numbers. First compute u*u and the squared residual for K = 3.

Look first at the black diagonal: on it, the distance to the spectrum equals the residual. The shaded region above it is where the distance would be larger than the residual. Every blue dot is one random normal matrix with one claimed pair; all 600 are on or under the line. Many sit close under it. The exact equality case above proves that the coefficient 1 cannot be reduced in general; closeness of sampled points does not prove that. Now the red crosses. They are the lesson's matrix `A_K = [[0, K], [0, 0]]`, which is not normal, with claimed value `ρ = 1`. Their distance to the spectrum is 1 for every `K`, and their residual is `1/√(K² + 1)`, smaller and smaller as `K` grows. They are inside the forbidden region. The next section computes them.

**How to think about it.** The vector needs more: a gap. Suppose the target is one eigenvector `v` with eigenvalue `λ₁`, and all other eigenvalues are at distance at least `sep > 0` from `ρ`. In the residual sum, drop the term of the target and keep the others:

`‖r‖² ≥ Σ_{j outside} |λ_j − ρ|² |c_j|² ≥ sep²·Σ_{j outside} |c_j|²`.

The last sum is the squared length of the part of `x` outside the target line, which is `sin²` of the angle between `x` and the line. So `sin(angle) ≤ ‖r‖/sep`. The pattern is the one from [lesson 071](071_general_pca_frozen_transforms_and_bounded_model_uncertainty.md): an error divided by a gap. A small residual with a small gap says little about the vector. With no gap (a repeated eigenvalue) it says nothing about a single line, and the right target is the whole eigenspace.

**By hand, every step.** The lesson's case: `A = diag(1, 3)`, `x = (3/5, 4i/5)`, `ρ = 1`, target `S = span(e₁)`.

1. Residual (from the previous part): `r = (0, 8i/5)`, `‖r‖ = 8/5`.
2. Distance from `ρ = 1` to the spectrum `{1, 3}`: 0. The eigenvalue claim is exactly right.
3. The part of `x` outside `S`: remove the `e₁` component. What is left is `(0, 4i/5)`, of length `4/5`.
4. The excluded eigenvalue is 3. `sep = |3 − 1| = 2`.
5. Bound: `‖r‖/sep = (8/5)/2 = 4/5`.
6. The outside part is `4/5` and the bound is `4/5`: equality.
7. Reading: the eigenvalue is exact and the vector is far from the eigenvector, 53.13 degrees away (`sin = 4/5`). Eigenvalue accuracy does not imply eigenvector accuracy, and the residual `8/5` reports the vector error honestly.

**In Python, line by line.**

<!-- run:075-18 -->
```python
import numpy as np

A = np.diag([1.0, 3.0]).astype(complex)
target = np.array([1, 0], dtype=complex)                 # eigenvector e1, eigenvalue 1; excluded eigenvalue 3

print("theta(deg)  rho      |r|      sep     |r|/sep   outside   bound holds")
for degrees in (5, 20, 53.13010235415598):
    theta = np.radians(degrees)
    x = np.array([np.cos(theta), 1j * np.sin(theta)])
    for rho in (1.0, np.vdot(x, A @ x).real):
        r = A @ x - rho * x
        sep = abs(3 - rho)
        outside = np.linalg.norm(x - target * np.vdot(target, x))
        bound = np.linalg.norm(r) / sep
        print(f"  {degrees:6.2f}   {rho:.4f}   {np.linalg.norm(r):.4f}   {sep:.4f}   {bound:.4f}    {outside:.4f}    {bool(outside <= bound + 1e-12)}")

D = np.diag([0.0, 2.0, 2.0]).astype(complex)
x = np.array([0, 1, 1]) / np.sqrt(2)
print()
print("diag(0, 2, 2), rho = 2, x = (0, 1, 1)/sqrt(2): residual", np.linalg.norm(D @ x - 2 * x))
print("  target span(e2):     outside part", round(float(np.linalg.norm(x - np.array([0, 1, 0]) * x[1])), 6), " separation 0: no bound")
print("  target span(e2, e3): outside part", round(float(abs(x[0])), 6), " separation 2: bound", np.linalg.norm(D @ x - 2 * x) / 2)
```
<!-- out:075-18 -->
```text
theta(deg)  rho      |r|      sep     |r|/sep   outside   bound holds
    5.00   1.0000   0.1743   2.0000   0.0872    0.0872    True
    5.00   1.0152   0.1736   1.9848   0.0875    0.0872    True
   20.00   1.0000   0.6840   2.0000   0.3420    0.3420    True
   20.00   1.2340   0.6428   1.7660   0.3640    0.3420    True
   53.13   1.0000   1.6000   2.0000   0.8000    0.8000    True
   53.13   2.2800   0.9600   0.7200   1.3333    0.8000    True

diag(0, 2, 2), rho = 2, x = (0, 1, 1)/sqrt(2): residual 0.0
  target span(e2):     outside part 0.707107  separation 0: no bound
  target span(e2, e3): outside part 0.0  separation 2: bound 0.0
```

- Lines 3 and 4: `A = diag(1, 3)` and the target eigenvector `e₁`.
- Lines 7 to 9: three angles; `x = (cos θ, i·sin θ)`. The angle `53.1301...` degrees gives `(3/5, 4i/5)`.
- Line 10: two choices of `ρ` for each `x`: the fixed value 1, and the Rayleigh value `x*Ax`.
- Lines 11 to 14: the residual, the separation `|3 − ρ|`, the outside part `‖x − e₁(e₁*x)‖`, and the bound.
- Output: with `ρ = 1` the outside part equals the bound in every row (`0.0872`, `0.3420`, `0.8000`). With the Rayleigh value the residual is smaller but the separation is smaller too, and the bound is a little looser. In the last row the bound is `1.3333`, above 1: it says nothing, since a sine never exceeds 1.
- Last three lines: the repeated eigenvalue. For `diag(0, 2, 2)`, `ρ = 2` and `x = (0, 1, 1)/√2` the residual is exactly 0. For the target line `span(e₂)` the outside part is `0.707107` and the separation is 0: no bound exists, and the zero residual says nothing about that line. For the target `span(e₂, e₃)`, the full eigenspace, the outside part is 0 and the bound is 0.

**By hand, every step.** Why the projector distance compares lines. Let `x` and `v` both have norm 1.

1. Entry `(j, k)` of `xx* − vv*` is `x_j x̄_k − v_j v̄_k`. By the Frobenius definition, square its modulus and sum over both indices.
2. Use `|a − b|² = |a|² + |b|² − 2 Re(a b̄)`. The first square sum is `Σ_jk |x_j|²|x_k|² = (Σ_j |x_j|²)(Σ_k |x_k|²) = 1`. The second is 1 by the same argument for `v`.
3. The cross sum is `Σ_jk x_j x̄_k v̄_j v_k = (Σ_j v̄_j x_j)(Σ_k x̄_k v_k) = (v*x)(x*v) = |v*x|²`. It is real, because the two factors are conjugates.
4. Thus `‖xx* − vv*‖F² = 1 + 1 − 2|v*x|² = 2 sin²θ`. For `x = (3/5, 4i/5)` and `v = e₁`, this is `2(1 − 9/25) = 32/25`. Directly the projector difference has entries `−16/25, −12i/25, 12i/25, 16/25`; their squared moduli also sum to `32/25`.

**In Python, line by line.** The lesson's exact program for the hand case, with its output now recorded.

<!-- run:075-19 -->
```python
from fractions import Fraction as F

x = [(F(3,5),F(0)), (F(0),F(4,5))]
r = [(F(0),F(0)), (F(0),F(8,5))]
def mul(a,b): return (a[0]*b[0]-a[1]*b[1], a[0]*b[1]+a[1]*b[0])
def add(a,b): return (a[0]+b[0],a[1]+b[1])
def conj(a): return (a[0],-a[1])
def neg(a): return (-a[0],-a[1])
def sq(a): return a[0]**2+a[1]**2
E = [[neg(mul(ri,conj(xj))) for xj in x] for ri in r]
Ex = []
for row in E:
    total = (F(0),F(0))
    for a,b in zip(row,x): total = add(total,mul(a,b))
    Ex.append(total)
assert Ex == [neg(z) for z in r]
assert sum(sq(z) for z in x) == 1
assert sum(sq(z) for row in E for z in row) == F(64,25)
assert E[1] == [(F(0),F(-24,25)),(F(-32,25),F(0))]
print("residual_squared", sum(sq(z) for z in r))
print("minimal_complex_backward_error 8/5; Frobenius_squared", sum(sq(z) for row in E for z in row))
print("eigenvalue_distance 0; outside_projection 4/5; gap_bound 4/5")
print("rank_one_constraint exact; Hermitian_preservation false")
```
<!-- out:075-19 -->
```text
residual_squared 64/25
minimal_complex_backward_error 8/5; Frobenius_squared 64/25
eigenvalue_distance 0; outside_projection 4/5; gap_bound 4/5
rank_one_constraint exact; Hermitian_preservation false
```

- Lines 3 and 4: `x = (3/5, 4i/5)` and `r = (0, 8i/5)` as pairs of fractions.
- Lines 5 to 9: complex arithmetic on pairs, as in the first exact program. `sq` is the squared modulus `a² + b²`.
- Line 10: `E` is `−r x*`: entry `(j, k)` is `neg(mul(r_j, conj(x_k)))`.
- Lines 11 to 16: `Ex` computed row by row, and the assert `Ex = −r`.
- Lines 17 to 19: the asserts `‖x‖² = 1`, `‖E‖F² = 64/25`, and the second row of `E` equal to `(−24i/25, −32/25)`.
- The printed lines state the residual squared `64/25`, the backward error `8/5`, the eigenvalue distance 0, the outside part `4/5` and the gap bound `4/5`. The last two printed lines are fixed text written by the lesson's author; the asserts above them are what the program verifies.

**Common mistake.** Using the normal bound without checking that the matrix is normal. The inequality `dist ≤ ‖r‖` is a theorem about normal matrices. For a general matrix it is false; the red crosses in the picture are counterexamples. Repair: test normality (and remember that a small computed defect `‖A*A − AA*‖` is a diagnostic, not a proof), or use only the backward statement of the previous part, which holds for every matrix.

**Common mistake.** Concluding "the eigenvector is accurate" from "the residual is small". The vector bound divides by the separation. If every excluded eigenvalue is at distance at least `10⁻⁶` from the candidate `ρ`, a normalized residual of `10⁻⁸` gives `sin θ ≤ 10⁻²`, hence `θ ≤ arcsin(10⁻²)`. The distance between two eigenvalues alone is not this separation. For `A = diag(0, 10⁻⁶)`, target `span(e₁)`, `ρ = 10⁻⁶` and unit `x = (0.01, √0.9999)`, the residual is `(−10⁻⁸, 0)`, yet the outside part is `√0.9999 ≈ 0.99995`. Here the excluded eigenvalue equals `ρ`, so `sep = 0` and the quotient bound is unavailable. With a repeated eigenvalue no single line is determined at all. Repair: report the separation next to the residual, and when eigenvalues cluster, compare subspaces (through projectors), not single vectors.

**Why a researcher cares.** Hessians, covariance matrices and Gram matrices are Hermitian, so this section applies to them in full: the normalized residual bounds distance to some eigenvalue, and residual over positive excluded-eigenvalue separation bounds the outside component of the normalized vector. For a target line that component is `sin θ`, not `θ`. To answer "is the top Hessian eigenvalue from my 20 power-iteration steps accurate?", also establish that the nearby eigenvalue is the largest. For `diag(1, 3)`, the pair `(1, e₁)` has zero residual and an error of 2 relative to the top eigenvalue ([lesson 076](076_power_inverse_and_rayleigh_quotient_iteration.md) builds the iteration). For a weight matrix that is not normal, only the backward statement is available without more work.

## A nonnormal witness defeats the forward inference

For K>0 let `A_K=[[0,K],[0,0]]`, rho=1 and `x_K=(K,1)/sqrt(K²+1)`. Its characteristic polynomial is t², so its only eigenvalue is zero and dist(1,σ(A_K))=1. But

`A_K x_K−x_K=(0,−1)/sqrt(K²+1)`.

Its residual norm tends to zero as K tends to infinity. Also A_K A_K\*=diag(K²,0), whereas A_K\* A_K=diag(0,K²), so it is not normal. The normal-distance conclusion would falsely assert `1≤1/sqrt(K²+1)`.

The backward conclusion remains true. Taking E=−r x\* makes one an eigenvalue of A_K+E with perturbation norm 1/sqrt(K²+1). This shows sensitivity of this nonnormal matrix, not an error in the residual calculation or the spectral theorem. A statement about unstructured matrix changes can survive while a normal-only forward inference fails.

We can check squared quantities exactly without trying to represent an irrational normalized vector. Put u=(K,1), residual Au−u=(0,−1), then divide squared norms by ||u||². The equivalent minimizing E has rational entries.

```python
from fractions import Fraction as F

for K in (1,3,99):
    u = [F(K),F(1)]
    Au = [F(K),F(0)]
    raw_residual = [a-b for a,b in zip(Au,u)]
    assert raw_residual == [F(0),F(-1)]
    denominator = sum(a*a for a in u)
    residual_squared = sum(a*a for a in raw_residual)/denominator
    E = [[F(0),F(0)],[F(K,denominator),F(1,denominator)]]
    assert [sum(a*b for a,b in zip(row,u)) for row in E] == [F(0),F(1)]
    assert sum(a*a for row in E for a in row) == residual_squared
    assert residual_squared < 1
    print("K",K,"distance_squared",1,"residual_squared",residual_squared,
          "normal_distance_control",False)
print("All rank-one repairs exact; original matrices nonnormal")
```

Here “control” deliberately tests the invalid inequality to demonstrate that the example detects its missing premise. It is not a failed attempt at a normal theorem. The **epsilon pseudospectrum** can be defined, for epsilon≥0, as those rho admitting a unit x with ||Ax−rho x||≤epsilon. The proved rank-one construction makes this equivalent to existence of a complex unstructured E with ||E||₂≤epsilon for which rho is an eigenvalue of A+E. Both directions follow from Ex=−r and the minimizing construction. A pseudospectral point need not be close to the original spectrum for a nonnormal A.

### Step by step: a tiny residual beside a wrong eigenvalue

**Say it aloud.**

- `A_K = [[0, K], [0, 0]]` is read "A sub K is the two by two matrix with K in the upper right corner and zeros elsewhere".
- `x_K = (K, 1)/√(K² + 1)` is read "x sub K is the vector K, one, divided by the square root of K squared plus one".
- "Witness" means an explicit example that shows a general claim is false.
- "The ε-pseudospectrum" is read "the epsilon pseudo-spectrum". It is the set of complex numbers `ρ` for which some unit vector has residual at most `ε`.

**How to think about it.** The previous part proved: for a normal matrix, residual small implies eigenvalue near. A careful reader asks whether the word "normal" is needed. The way to find out is to try to break the statement without it. This section builds a matrix that is not normal, a claimed eigenvalue `ρ = 1` that is at distance exactly 1 from the only true eigenvalue (0), and a unit vector whose residual is as small as you like.

How can that be? `A_K` sends `(K, 1)` to `(K, 0)`: almost the same vector, when `K` is large. So `(K, 1)` is "almost" an eigenvector with eigenvalue 1, in the sense of the residual. But `A_K` has no eigenvalue anywhere near 1. Apply it twice and everything is 0: `A_K² = 0`. The matrix is fragile: a change of size about `1/K` in the lower left entry creates eigenvalues near `±1`.

Both statements about the residual remain true together. The backward statement (previous part but one) holds: `ρ = 1` is an exact eigenvalue of a matrix within `1/√(K² + 1)` of `A_K`. The forward statement fails, because its premise fails.

**By hand, every step.** Take `K = 3`.

1. `A₃ = [[0, 3], [0, 0]]`. Its characteristic polynomial is `t² − (trace)t + determinant = t² − 0·t + 0 = t²`. The only eigenvalue is 0.
2. Distance from `ρ = 1` to the spectrum `{0}`: `|1 − 0| = 1`.
3. Normal? `A₃* = [[0, 0], [3, 0]]`. `A₃A₃* = [[9, 0], [0, 0]]`. `A₃*A₃ = [[0, 0], [0, 9]]`. Different. Not normal. The difference is `diag(9, −9)`, with Frobenius norm `√(81 + 81) = 9√2 ≈ 12.7279`.
4. The vector: `u = (3, 1)`, `‖u‖ = √(9 + 1) = √10`, `x = (3, 1)/√10`.
5. `A₃x = (0·3 + 3·1, 0)/√10 = (3, 0)/√10`.
6. `r = A₃x − 1·x = ((3, 0) − (3, 1))/√10 = (0, −1)/√10`.
7. `‖r‖ = 1/√10 ≈ 0.3162`.
8. The normal bound would claim: distance `≤` residual, that is `1 ≤ 0.3162`. False. So the bound does not hold for this matrix.
9. The repair matrix: `E₀ = −r x*`. Here everything is real, so `x* = xᵀ = (3, 1)/√10`. `−r = (0, 1)/√10`. `E₀ = (1/10)·[[0·3, 0·1], [1·3, 1·1]] = [[0, 0], [0.3, 0.1]]`.
10. `A₃ + E₀ = [[0, 3], [0.3, 0.1]]`. Trace `0.1`, determinant `0·0.1 − 3·0.3 = −0.9`. Eigenvalues solve `t² − 0.1t − 0.9 = 0`: `t = (0.1 ± √(0.01 + 3.6))/2 = (0.1 ± 1.9)/2`, that is `1` and `−0.9`.
11. So a change of size `‖E₀‖ = 1/√10 ≈ 0.316` moved the eigenvalues from `{0, 0}` to `{1, −0.9}`. With `K = 1000` the repair norm is `1/√1000001 ≈ 0.001000` (six decimal places), and the eigenvalues become `1` and `−1000000/1000001`, approximately `−0.999999`. The eigenvalues of `A_K` are extremely sensitive to perturbation.

**In Python, line by line.** The lesson's exact program, with its output now recorded.

<!-- run:075-20 -->
```python
from fractions import Fraction as F

for K in (1,3,99):
    u = [F(K),F(1)]
    Au = [F(K),F(0)]
    raw_residual = [a-b for a,b in zip(Au,u)]
    assert raw_residual == [F(0),F(-1)]
    denominator = sum(a*a for a in u)
    residual_squared = sum(a*a for a in raw_residual)/denominator
    E = [[F(0),F(0)],[F(K,denominator),F(1,denominator)]]
    assert [sum(a*b for a,b in zip(row,u)) for row in E] == [F(0),F(1)]
    assert sum(a*a for row in E for a in row) == residual_squared
    assert residual_squared < 1
    print("K",K,"distance_squared",1,"residual_squared",residual_squared,
          "normal_distance_control",False)
print("All rank-one repairs exact; original matrices nonnormal")
```
<!-- out:075-20 -->
```text
K 1 distance_squared 1 residual_squared 1/2 normal_distance_control False
K 3 distance_squared 1 residual_squared 1/10 normal_distance_control False
K 99 distance_squared 1 residual_squared 1/9802 normal_distance_control False
All rank-one repairs exact; original matrices nonnormal
```

- Line 3: three values of `K`.
- Lines 4 and 5: `u = (K, 1)` and `Au = (K, 0)`, written out by hand in the program.
- Lines 6 and 7: the raw residual `Au − u`, asserted to be `(0, −1)`.
- Lines 8 and 9: `‖u‖² = K² + 1` and the normalized residual squared, `1/(K² + 1)`: `1/2`, `1/10`, `1/9802`.
- Line 10: the repair matrix with rational entries, second row `(K/(K²+1), 1/(K²+1))`.
- Lines 11 to 13: asserts that `E·u = (0, 1)` (which cancels the residual), that `‖E‖F²` equals the residual squared, and that the residual squared is below 1, the squared distance to the spectrum.
- The printed `normal_distance_control False` records that the inequality "distance² ≤ residual²" is false in every row. It is a control: the program tests the invalid inference on purpose and confirms that it fails.

**In Python, line by line.** The same in floating point, for more values of `K`.

<!-- run:075-21 -->
```python
import numpy as np

print("     K    residual    distance   distance <= residual   normality defect   eigenvalues of A + E0")
for K in (1, 3, 10, 100, 1000):
    A = np.array([[0.0, K], [0.0, 0.0]])
    x = np.array([K, 1.0]) / np.sqrt(K * K + 1)
    rho = 1.0
    r = A @ x - rho * x
    residual = np.linalg.norm(r)
    distance = np.abs(np.linalg.eigvals(A) - rho).min()
    defect = np.linalg.norm(A.T @ A - A @ A.T)
    E0 = -np.outer(r, x)
    repaired = np.sort(np.linalg.eigvals(A + E0).real)
    print(f"{K:6d}   {residual:.6f}    {distance:.4f}         {str(bool(distance <= residual)):5s}           {defect:14.4f}     {np.round(repaired, 6) + 0.0}")
```
<!-- out:075-21 -->
```text
     K    residual    distance   distance <= residual   normality defect   eigenvalues of A + E0
     1   0.707107    1.0000         False                   1.4142     [-0.5  1. ]
     3   0.316228    1.0000         False                  12.7279     [-0.9  1. ]
    10   0.099504    1.0000         False                 141.4214     [-0.990099  1.      ]
   100   0.010000    1.0000         False               14142.1356     [-0.9999  1.    ]
  1000   0.001000    1.0000         False             1414213.5624     [-0.999999  1.      ]
```

- Lines 5 to 7: the matrix, the unit vector and the claimed value.
- Lines 8 and 9: the residual vector and its norm.
- Line 10: the true distance, computed from `np.linalg.eigvals(A)`. It is 1 in every row.
- Line 11: the normality defect `‖AᵀA − AAᵀ‖F = √2·K²`.
- Lines 12 and 13: the repair `E₀` and the eigenvalues of the repaired matrix.
- Output: the residual falls from `0.707` to `0.001` while the distance stays 1; the test `distance <= residual` is `False` in every row; the defect grows like `K²`; and the repaired matrix always has the eigenvalue 1, with the other near `−1` (for `K = 3`: `−0.9` and `1`, as computed by hand).

**How to think about it.** The pseudospectrum. For a fixed `ρ`, what is the smallest residual any unit vector can achieve? It is the smallest stretch of `B = A − ρI`. Here is why the singular-value interpretation from [lesson 029](../03_linear_algebra/029_pca_conditioning_and_numerical_rank.md) extends to complex matrices.

**By hand, every step.** The smallest and largest stretches of a square complex matrix `B`.

1. Set `G = B*B`. Taking adjoints gives `G* = B*B = G`, so `G` is Hermitian. Also `y*Gy = (By)*(By) = ‖By‖² ≥ 0` for every `y`.
2. By the Hermitian spectral theorem proved above, write `G = U diag(μ_j) U*` with `U` unitary. Each `μ_j` is nonnegative: for its unit eigenvector `u_j`, `μ_j = u_j*Gu_j = ‖Bu_j‖² ≥ 0`. Define the complex singular values as `σ_j(B) = √μ_j`, ordered from largest to smallest, as NumPy does (source 6).
3. For a unit vector `x = Uc`, the weights `|c_j|²` sum to 1. Thus `‖Bx‖² = x*B*Bx = Σ_j μ_j|c_j|² ≥ min_j μ_j`.
4. Choose `x` to be a column of `U` for a least eigenvalue. Its weight is 1 and all other weights are zero, so equality is attained. Therefore `min_{‖x‖=1} ‖Bx‖² = λ_min(B*B) = σ_min(B)²`. Taking nonnegative square roots proves the smallest-stretch claim, including the value zero for singular `B`.
5. The same weighted sum is at most `max_j μ_j`, with equality on a greatest-eigenvalue eigenvector. Hence `‖B‖₂ = √λ_max(B*B)`. This also justifies the earlier complex operator-norm example `E = [[1, i], [0, 1]]`.

**Say it aloud.** “The minimum length of B x over unit x is sigma min of B.” In meaning: choose the input direction that B stretches least. With `B = A − ρI`, this minimum is the smallest possible eigenpair residual at `ρ`. Thus a residual at most `ε` is possible exactly when `σ_min(A − ρI) ≤ ε`. By the backward theorem this is the same as the set of eigenvalues of all matrices within `ε` of `A`. That set is the `ε`-pseudospectrum.

For a normal matrix the `ε`-pseudospectrum is the union of discs of radius `ε` around the eigenvalues. That is the bound of the previous part, read as a picture. For a matrix that is not normal it can be much larger.

<!-- run:075-22 -->
```python
import numpy as np


def smallest_residual(A, rho):
    """The smallest |A x - rho x| over unit x is the smallest singular value of A - rho I."""
    return float(np.linalg.svd(A - rho * np.eye(len(A)), compute_uv=False)[-1])


normal = np.diag([0.0, 0.0])
print("rho = 1, both matrices have the single eigenvalue 0, so the distance to the spectrum is 1")
print("normal diag(0, 0):       smallest residual", smallest_residual(normal, 1.0))
for K in (1, 10, 100, 1000):
    A = np.array([[0.0, K], [0.0, 0.0]])
    s = smallest_residual(A, 1.0)
    witness = 1 / np.sqrt(K * K + 1)
    print(f"A_K with K = {K:4d}:      smallest residual {s:.8f}   witness residual {witness:.8f}")
```
<!-- out:075-22 -->
```text
rho = 1, both matrices have the single eigenvalue 0, so the distance to the spectrum is 1
normal diag(0, 0):       smallest residual 1.0
A_K with K =    1:      smallest residual 0.61803399   witness residual 0.70710678
A_K with K =   10:      smallest residual 0.09901951   witness residual 0.09950372
A_K with K =  100:      smallest residual 0.00999900   witness residual 0.00999950
A_K with K = 1000:      smallest residual 0.00100000   witness residual 0.00100000
```

- Lines 4 to 6: `smallest_residual` subtracts `ρI`, asks NumPy for the singular values only (`compute_uv=False`), and returns the last one. NumPy returns singular values in descending order (source 6), so the last is the smallest.
- Line 9: the 2 by 2 zero matrix is normal and has the single eigenvalue 0, as `A_K` does.
- Output: for the zero matrix the smallest possible residual at `ρ = 1` is exactly 1, the distance to the spectrum. For `A_K` it is `0.618` at `K = 1` and about `1/K` after that. The witness vector `x_K` is not the best possible vector, and it is close: `0.0995` against the optimum `0.0990` at `K = 10`.

**Picture.**

![Two panels, each a complex plane from −3 to 3 with a black dot at 0 marked as the only eigenvalue and a red cross at 1 marked as the claimed value. Left panel, the zero matrix: three small concentric circles around 0 with radii 0.1, 0.3 and 0.6, none reaching the cross; a box says smallest possible residual at rho = 1 is 1.000. Right panel, A_K with K = 5: three much larger concentric circles with radii about 0.7, 1.3 and 1.8; the cross at 1 lies inside the two outer circles; a box says smallest possible residual at rho = 1 is 0.193.](../../figures/075_pseudospectra.png)

Look first at the left panel: the zero matrix, which is normal. The three curves enclose the values of `ρ` for which a residual of at most 0.1, 0.3 and 0.6 is possible. They are circles of exactly those radii around the eigenvalue 0. The claimed value 1 (the cross) is outside all three: no vector gives a residual below 1 there. Now the right panel: `A_K` with `K = 5`, the same single eigenvalue 0. The three curves for the same residual levels are far larger: a residual of 0.1 is already possible up to distance about 0.7 from the eigenvalue. The cross at 1 is inside the curves for 0.3 and 0.6. The box gives the smallest possible residual at `ρ = 1`: `0.193`. A program that stops when the residual is below 0.2 could stop at `ρ = 1`, one full unit from the only eigenvalue.

**Common mistake.** Treating "the solver converged with a small residual" as "the eigenvalues are accurate" for a matrix that is not normal. The residual certifies the backward error only. Repair: for a non-normal matrix either estimate the sensitivity (the condition number of the eigenvector matrix, or the pseudospectrum at the scale of the input uncertainty), or state the claim in its backward form: "these are exact eigenvalues of a matrix within `ε` of `A`".

**Common mistake.** Blaming the residual, or the algorithm. Nothing was computed wrongly in this section. The residual is right, the repair is right, and the eigenvalue 0 is right. What fails is an inference whose premise (normality) does not hold. The lesson says it "shows sensitivity of this nonnormal matrix, not an error in the residual calculation or the spectral theorem."

**Why a researcher cares.** For a real-valued layer from `R^n` to `R^m`, the Jacobian is an `m × n` matrix; a linear layer with a `2 × 3` weight matrix has that same rectangular Jacobian. Normality applies here only to square matrices. Square recurrent weights, square Jacobians and attention products can be normal or nonnormal; establish the structure before using a normal-only bound. Their eigenvalues are often plotted and interpreted (for example, eigenvalue moduli below 1 are read as "signals decay"). For a strongly non-normal matrix, eigenvalues can mislead about behaviour: `A_K` has only the eigenvalue 0, and yet `A_K` stretches the vector `(0, 1)` to length `K`. Singular values measure stretching; eigenvalues do not. Treat eigenvalue plots of non-normal weight matrices with that in mind, and check how far the matrix is from normal before reading them.

## Computed evidence: what must be supplied

The exact theorems concern mathematical A,x,rho and exact residuals. A browser stores binary64 real and imaginary parts, forms trigonometric coordinates and evaluates finite arithmetic. Stored A may differ from an intended formula, and a computed residual r_hat may differ from the exact residual of the stored values. A displayed zero may also result from formatting or cancellation.

For a **supplied valid** enclosure `||r_hat−(Ax−rho x)||≤epsilon_r` and a supplied positive lower bound `||x||≥L`, the exact triangle inequality gives the normalized backward bound

`(||r_hat||+epsilon_r)/L`.

For original normal A it also bounds distance from the stated rho to its spectrum. A supplied proper-subspace separation then bounds its outside projection after normalization. These are conditional certificates: this lesson's browser does not produce those arithmetic enclosures or prove a stored matrix exactly normal from a small normality defect. If intended A differs from stored A by known norm delta_A and intended rho differs by delta_rho, the corresponding normalized residual can change by at most delta_A+delta_rho, before adding the residual-evaluation error. State which inputs the claim concerns.

The real scalar rounding constants of previous lessons do not automatically certify a complex product, norm, normalization or multi-operation residual. An implementation must declare its actual real-operation sequence or a reviewed complex model. Unit-norm defect, unitary defect, normality defect, reconstruction defect, residual, spectral distance in known cases and outside projection answer different questions. A finite comparison among them does not establish a general numerical stability theorem.

The interactive lab uses bounded analytic two-mode families and a scalar/zero branch. It shows the complex coordinate plane of eigenvalues and rho, the residual versus distance across mixing angles, a rank-one repair, and conjugated versus deliberately unconjugated projection. It does not run Python, solve a general eigenproblem, estimate arbitrary spectra, or certify all floating-point ranges. Predict how phase, repeated modes, a zero vector and the nonnormal witness change these quantities before moving the controls.

### Step by step: what a computer's small number does and does not certify

**Say it aloud.**

- `r_hat` is read "r hat": the residual vector as the computer evaluated it, as opposed to the exact residual of the stored numbers.
- `‖r_hat − (Ax − ρx)‖ ≤ ε_r` is read "the norm of r hat minus the exact residual is at most epsilon sub r". It is an **enclosure**: a proved bound on the evaluation error.
- `‖x‖ ≥ L` is read "the norm of x is at least L".
- `(‖r_hat‖ + ε_r)/L` is read "the norm of r hat plus epsilon sub r, all divided by L".
- "binary64" is the 64-bit floating-point format of [lesson 063](../07_scientific_python/063_floating_point_rounding_and_error.md); a Python `float`. A NumPy `complex128` is two of them.

**How to think about it.** Every theorem in this lesson is about exact numbers. A program holds rounded numbers. There are four separate places where the two can differ, and a careful claim says which of them it covers.

1. **The matrix.** The stored `A` may differ from the matrix you meant (the entry `1/3` is not stored exactly; computing `Q diag(1, 3) Q*` in floats does not generally guarantee exact Hermitian symmetry. In this lesson's example the stored result is exactly Hermitian: its diagonals are real and its off-diagonals are exact conjugates. Its stored diagonal `1.9999999999999996` and off-diagonal modulus `0.9999999999999999` still differ from the intended values 2 and 1).
2. **The pair.** The stored `ρ` and `x` are the output of some computation; they are what they are. This is not an error source for the residual test, which is a strength of the test: it judges the stored pair, however it was produced.
3. **The residual evaluation.** `A @ x - rho * x` is itself computed in floats, with rounding in every product and sum, and with cancellation ([lesson 063](../07_scientific_python/063_floating_point_rounding_and_error.md)): two nearly equal vectors are subtracted. The computed `r_hat` is not the exact residual of the stored numbers.
4. **The premise.** "A is normal" is an exact equation. A computed defect `‖A*A − AA*‖` of `10⁻¹⁵` does not prove it.

The section's formula handles item 3 when someone supplies a valid bound `ε_r` for the evaluation error: by the triangle inequality the exact residual is at most `‖r_hat‖ + ε_r`, and dividing by a lower bound `L` on `‖x‖` gives an upper bound on the normalized backward error. The words "supplied" and "valid" matter. This lesson does not compute `ε_r`; it says what must be provided before the word "certificate" is used.

A practical reading for everyday work, weaker than a certificate and honest about it: a computed residual near its evaluation-error scale needs more accurate evaluation or a valid enclosure before small differences between pairs can be trusted. A rough scale is `ε_machine(‖A‖ + |ρ|)‖x‖`, with factors depending on dimension and operation order. This is not a universal positive floor: exact zero is attainable for some represented pairs.

**By hand, every step.** The section's bound with the numbers of exercise 17: `‖r_hat‖ = 0.004`, `ε_r = 0.001`, `L = 0.99`.

1. Triangle inequality: `‖exact residual‖ ≤ ‖r_hat‖ + ‖r_hat − exact residual‖ ≤ 0.004 + 0.001 = 0.005`.
2. Normalize: the backward error is `‖exact residual‖/‖x‖`. A smaller `‖x‖` makes this larger, so use the lower bound: `≤ 0.005/0.99`.
3. `0.005/0.99 = 5/990 = 1/198 ≈ 0.0050505`.
4. What this bounds, with no further premise: the distance from the stored `A` to a matrix that has the stored pair as an exact eigenpair.
5. What it bounds if, in addition, the stored `A` is exactly normal: the distance from `ρ` to an eigenvalue of `A`, by the same number.
6. What it bounds if, in addition, a target subspace and a separation `sep > 0` are supplied: the outside part of the normalized `x`, by `(1/198)/sep`; use the exact fraction, since the displayed decimal rounded down.
7. If the intended matrix differs from the stored one by at most `δ_A` in operator norm and the intended value from the stored `ρ` by at most `δ_ρ`: for a unit `x`, `‖(A + ΔA)x − (ρ + Δρ)x‖ ≤ ‖Ax − ρx‖ + ‖ΔA‖ + |Δρ|`, so the bound grows by at most `δ_A + δ_ρ`.

**In Python, line by line.**

<!-- run:075-23 -->
```python
import numpy as np

H = np.array([[2, 1j], [-1j, 2]])
values, vectors = np.linalg.eigh(H)
eps = np.finfo(float).eps
print("machine epsilon:", eps)
for k in range(2):
    v = vectors[:, k]
    print(f"eigh pair {k}: value {float(values[k])}, residual below 10 eps: {bool(np.linalg.norm(H @ v - values[k] * v) < 10 * eps)}")

rng = np.random.default_rng(4)
M = rng.standard_normal((6, 6)) + 1j * rng.standard_normal((6, 6))
G = M + M.conj().T                                  # Hermitian
values, vectors = np.linalg.eigh(G)
largest = max(np.linalg.norm(G @ vectors[:, k] - values[k] * vectors[:, k]) for k in range(6))
scale = np.linalg.norm(G, 2) * eps
unitary_defect = np.linalg.norm(vectors.conj().T @ vectors - np.eye(6))
print("6 by 6 Hermitian matrix G, operator norm", round(float(np.linalg.norm(G, 2)), 4))
print("  largest residual is exactly zero:      ", bool(largest == 0))
print("  largest residual below 100 |G| eps:    ", bool(largest < 100 * scale))
print("  unitary defect |V* V - I| exactly zero:", bool(unitary_defect == 0), " below 100 eps:", bool(unitary_defect < 100 * eps))
print("  largest residual printed with 6 decimals:", f"{largest:.6f}")

r_hat, eps_r, L = 0.004, 0.001, 0.99
print()
print("supplied: |r_hat| =", r_hat, " enclosure eps_r =", eps_r, " lower bound L =", L)
print("normalized backward bound (|r_hat| + eps_r) / L =", (r_hat + eps_r) / L)
```
<!-- out:075-23 -->
```text
machine epsilon: 2.220446049250313e-16
eigh pair 0: value 1.0, residual below 10 eps: True
eigh pair 1: value 3.0, residual below 10 eps: True
6 by 6 Hermitian matrix G, operator norm 7.2401
  largest residual is exactly zero:       False
  largest residual below 100 |G| eps:     True
  unitary defect |V* V - I| exactly zero: False  below 100 eps: True
  largest residual printed with 6 decimals: 0.000000

supplied: |r_hat| = 0.004  enclosure eps_r = 0.001  lower bound L = 0.99
normalized backward bound (|r_hat| + eps_r) / L = 0.005050505050505051
```

- Line 5: machine epsilon for binary64, `2.22·10⁻¹⁶`, the spacing of floats near 1.
- Lines 7 to 9: the eigenpairs of the 2 by 2 `H` from `eigh`. The values print as `1.0` and `3.0`, and both residuals are below `10·ε`.
- Lines 11 to 14: a random 6 by 6 Hermitian matrix `G = M + M*` with a fixed seed, and its eigenpairs.
- Lines 15 to 17: the largest residual, the scale `‖G‖₂·ε`, and the unitary defect `‖V*V − I‖` of the computed eigenvector matrix.
- Output: the largest residual is not exactly zero, and it is below `100·‖G‖·ε`. The eigenvector matrix is not exactly unitary, and its defect is below `100·ε`. Printed with 6 decimals, the residual reads `0.000000`.
- That last printed line is the lesson's warning made visible: "A displayed zero may also result from formatting." The number is not zero; the format hid it. Print small numbers in scientific notation (`f"{value:.3e}"`), or test them against a stated threshold as the lines above it do.
- Last two lines: the supplied-enclosure arithmetic: `0.005050505...`.

**Common mistake.** Reading a printed `0.0` or `0.000000` as "exactly zero". Rounding for display and exact equality are different things. Repair: print with `:.3e`, or compare with an explicit tolerance and print the tolerance.

**Common mistake.** Writing "certified" or "proved" for a floating-point check. The snippet's residual being below `100·‖G‖·ε` is strong evidence that the computation went well. It is not a proof of anything, because the evaluation error of the residual itself was not bounded. The lesson's wording is the model: "conditional certificates", valid for a supplied enclosure.

**Common mistake.** Testing an exact property with `==` on floats, or concluding an exact property from `np.allclose`. `np.allclose(A.conj().T @ A, A @ A.conj().T)` returning `True` means the defect is below a tolerance. Whether "normal up to `10⁻⁸`" is good enough depends on what the conclusion is used for; the witness `A_K` of the previous part shows that the forward bound can fail badly for matrices that are far from normal, and a matrix can be close to one of those.

**Why a researcher cares.** Deep-learning code often runs in 32-bit floats, where machine epsilon is about `1.2·10⁻⁷`, and sometimes in 16-bit floats. Precision alone does not make an absolute residual of `10⁻⁶` a rounding floor. In binary32, `A = [1]`, `x = [1]`, `ρ = 1 + 2⁻²⁰` has residual norm `2⁻²⁰ ≈ 9.54·10⁻⁷`; changing `ρ` to 1 gives exactly zero at the same precision. Judge a residual against the scales of the matrix, candidate value and vector, and against its evaluation error. When a result depends on small eigenvalue differences, recompute the decisive quantities in 64-bit floats and report the residuals and the precision used.

## Translation practice

Translate “the matrix has a unitary eigenbasis” into the existence of square Q with Q\*Q=I and diagonal D such that A=QDQ\*. Specify the normal premise before using that existence theorem.

Translate “this candidate needs a matrix change of size at most epsilon” into a stated field and norm: there exists E∈C^(n×n), ||E||₂≤epsilon, with (A+E)x=rho x and ||x||=1. It does not require E to preserve realness, Hermitian structure or normality.

Translate “the vector is accurate” into a target subspace S, outside norm ||(I−P_S)x||, and, if inferred from a residual, a proved positive excluded-eigenvalue separation. State the whole-space and repeated-eigenspace branches rather than dividing by an undefined or zero gap.

## Exercises

1. For u=(1,i) and v=(i,1), calculate their two self-inner-products, cross-inner-product and ordinary transposed cross-product. Explain which could represent orthogonality.
2. For u=(1,i), v=(2,0), calculate the complex projection coefficient onto u, the projection and orthogonal remainder. Check the squared-norm decomposition and nearest-point claim.
3. Prove the triangle inequality from the complex Cauchy–Schwarz inequality. State its equality case for two nonzero vectors.
4. Apply exact complex Gram–Schmidt to b_1=(1,i), b_2=(1,0). Produce the second unit vector and check conjugated orthogonality. What happens if b_2 instead equals 2b_1?
5. Let Q have the columns (1,i)/sqrt(2), (i,1)/sqrt(2). Calculate Q\*Q and QᵀQ. Verify that Q preserves the norm of (1,2i).
6. Let P=qq\* for unit q. Prove that P is Hermitian and idempotent and show how changing q's phase preserves P. Explain why a two-column orthonormal matrix in C^3 does not have QQ\*=I_3.
7. For H=[[2,i],[−i,2]], calculate both hand eigenpairs and prove that H is Hermitian. What would fail if its lower-left entry were i instead?
8. Prove that a Hermitian eigenvalue is real and its eigenvector's orthogonal complement is invariant. Explain the induction base and where existence from 066 is used.
9. Prove the shifted-normal norm equality that makes a normal eigenvector also an adjoint eigenvector. Use it to justify the normal invariant-complement induction without Schur.
10. For normal A=Q diag(i,2)Q\* with the Q of exercise 5, evaluate the Rayleigh value and residual norm at x=(q_1+q_2)/sqrt(2). Compare spectral distance with residual norm.
11. For A=diag(1,3), x=(3/5,4i/5), rho=1, derive the rank-one minimizing perturbation, both minimal norms and the outside-projection bound for S=span(e_1).
12. Repeat the backward-error calculation using the unnormalized u=(3,4i) and rho=1. Show why ||Au−u|| alone is not the normalization-invariant answer. What must happen for u=0?
13. Derive the normal-distance bound from spectral coordinates. Explain why it guarantees proximity to some eigenvalue but does not identify a target line, using 2I as an example.
14. For A=diag(0,2,2), rho=2 and x=(0,1,1)/sqrt(2), compare target S=span(e_2) with S=span(e_2,e_3). State the gaps, projections and valid conclusions. Include S=C^3.
15. For A_K and x_K in the nonnormal witness, compute the normality defect in Frobenius norm, residual norm and spectral distance. Find an explicit perturbation making rho=1 an eigenvalue.
16. For scalar A=[0], x=[1], rho=i, compare unrestricted complex, real-preserving and Hermitian-preserving perturbation problems. Does a complex residual minimum certify a real perturbation?
17. Given ||r_hat||=0.004, a valid residual-evaluation enclosure 0.001 and ||x||≥0.99, calculate the normalized backward upper bound. Under which additional exact premise does it bound eigenvalue distance? What further information is needed for vector accuracy?
18. Prove the residual/perturbation equivalence defining the epsilon pseudospectrum for n≥1. Apply it to the nonnormal witness at epsilon=1/sqrt(K²+1). Distinguish it from the spectrum and from a browser's rounded stopping result.

## Worked solutions

1. u\*u=v\*v=2, u\*v=i−i=0, while uᵀv=i+i=2i. The conjugated zero cross-product establishes orthogonality; the bilinear cross-product is not the declared inner product. Also uᵀu=0 despite u≠0, so it cannot define this norm.
2. u\*v=2 and u\*u=2, so c=1. The projection is (1,i), remainder (1,−i), and their inner product is 1+(−i)(−i)=0. Their squared norms are two each, summing to ||v||²=4. For any complex d, ||v−du||²=2+2|1−d|², uniquely minimized at d=1. The line coefficient is computed relative to the unnormalized u.
3. Expansion gives ||u+v||²=||u||²+||v||²+2Re⟨u,v⟩≤(||u||+||v||)², by Re z≤|z| and Cauchy–Schwarz. Taking nonnegative square roots proves the inequality. For nonzero u,v equality requires dependence and a nonnegative real cross-product: v=t u with real t>0. A complex phase other than zero can make Cauchy–Schwarz equality hold without triangle equality.
4. q_1=(1,i)/sqrt(2). Its coefficient on b_2 is 1/sqrt(2); the remainder is (1/2,−i/2), norm 1/sqrt(2), and q_2=(1,−i)/sqrt(2). Then q_1\*q_2=(1+(−i)(−i))/2=0. If b_2=2b_1 the remainder is zero, so no second unit direction can be obtained from that dependent input. Completion would require another independent vector.
5. Q\*Q=I because each column has squared norm one and cross-product zero. Ordinary QᵀQ=[[0,i],[i,0]]. For z=(1,2i), Qz=(−1,i·3)/sqrt(2), with squared norm (1+9)/2=5, equal to ||z||². The zero diagonal of QᵀQ would fail this length interpretation.
6. (qq\*)\*=qq\* and (qq\*)²=q(q\*q)q\*=qq\*. Replacing q by gamma q with |gamma|=1 cancels gamma conjugate(gamma). A two-dimensional column span in C^3 has a nonzero orthogonal complement by basis completion; QQ\* annihilates that direction, whereas I_3 preserves it. Thus the two matrices differ.
7. H(1,i)=(1,i) and H(i,1)=3(i,1); normalization gives the hand unit eigenvectors. The diagonal entries are real and off-diagonal entries conjugate, so H\*=H. If both off-diagonal entries were i, the adjoint has both −i instead, so the matrix is not Hermitian. The previous eigenpair calculations and real-spectrum inference cannot simply be retained.
8. For Av=lambda v, v\*Av=lambda||v||² and Hermitian adjoint symmetry makes v\*Av real. Dividing by positive ||v||² makes lambda real. For w orthogonal to v, ⟨v,Aw⟩=⟨A\*v,w⟩=lambda⟨v,w⟩=0. Complete normalized v to a unitary basis; the remaining invariant block is Hermitian. A scalar Hermitian matrix is already one real eigenvalue. At each positive-size induction step, 066 supplies an eigenvalue/nonzero eigenvector, not a numerical iteration.
9. For B=A−lambda I the expansions of B\*B and BB\* differ only by A\*A−AA\*=0. Hence ||Bz||²=||B\*z||². An eigenvector v has Bv=0, so B\*v=0 and A\*v=conjugate(lambda)v. The adjoint identity then shows its complement invariant under A and A\*. Unitary coordinates give a normal smaller block, and the scalar base closes induction. This establishes the unitary spectral basis before any use of Schur or a normal residual bound.
10. The two unit spectral coefficients are 1/sqrt(2), so rho=(i+2)/2=1+i/2. Both eigenvalue differences from rho have modulus sqrt(5)/2. The weighted residual squared is 5/4, so its norm is sqrt(5)/2, equal to the distance to the spectrum here. A complex normal Rayleigh value need not be real. The pair is an equal-weight case attaining the distance bound, not a statement that arbitrary mixtures always attain it.
11. ||x||=1 and r=(0,8i/5), so E=−r x\* has second row (−24i/25,−32/25) and first row zero. Ex=−r. The induced and Frobenius minima both equal 8/5; Frobenius squared is 576/625+1024/625=64/25. Outside S, ||(I−P_S)x||=4/5. The excluded eigenvalue is three, separation |3−1|=2, yielding (8/5)/2=4/5. E is not Hermitian, which is permitted by the declared complex unstructured problem.
12. ||u||=5 and Au−u=(0,8i), so the invariant minimum is 8/5. E=−(Au−u)u\*/25 is the same matrix as exercise 11; rescaling a candidate vector does not change the minimizing matrix. The raw residual norm eight would change if u were multiplied again. For u=0 there is no eigenvector and the normalized question is rejected, even though its raw residual is zero.
13. With unit x=Qc, ||r||²=Σ|lambda_j−rho|²|c_j|²≥d²Σ|c_j|²=d². Thus d≤||r||. A repeated 2I at rho=2 has zero residual for every unit x. It names the eigenvalue accurately but cannot choose a preferred line within its whole eigenspace. A target-line accuracy theorem needs an identifiable subspace and a positive excluded gap.
14. For the one-line target span(e_2), the outside index e_3 has eigenvalue two and separation zero; its outside projection norm is 1/sqrt(2) despite zero residual, so no division by a positive gap is justified. For the full eigenvalue-two subspace, the sole excluded eigenvalue is zero, separation two, and the outside projection is zero, consistent with the bound. For C^3 the outside projection is identically zero and no excluded minimum exists.
15. A_K A_K\*−A_K\* A_K=diag(K²,−K²), Frobenius norm sqrt(2)K². The residual is (0,−1)/sqrt(K²+1), norm 1/sqrt(K²+1); the spectrum is {0}, distance from one is one. The minimizing E has second row (K/(K²+1),1/(K²+1)) and first row zero. Its action cancels the residual and its induced/Frobenius norm is 1/sqrt(K²+1). Small complex unstructured backward error coexists with the failed normal forward inequality because A_K is not normal.
16. The complex equation requires E=i, with norm one. A real scalar E cannot equal i; a Hermitian scalar is real and also cannot. Those constrained feasible sets are empty. The unrestricted complex result is therefore not a real or Hermitian certificate. The candidate x is valid and normalized; the problem is the requested perturbation field/structure.
17. The triangle inequality bounds exact residual norm by 0.005, giving normalized backward upper bound 0.005/0.99=1/198≈0.005050505. To infer spectral distance, the original matrix whose residual is enclosed must be exactly normal. To infer outside projection accuracy, also supply a target subspace in its eigenbasis and a proved positive excluded separation; divide the normalized bound by that separation. A measured small normality defect is not that exact premise.
18. If a unit x has residual norm≤epsilon, E=−r x\* has norm≤epsilon and (A+E)x=rho x. Conversely, if A+E has eigenvalue rho with nonzero eigenvector, normalize it to x; r=−Ex, so ||r||≤||E||≤epsilon. For the witness rho=1 belongs to this pseudospectrum at the stated epsilon, although the original spectrum is only {0}. A browser's rounded residual does not prove either exact inequality without the needed arithmetic enclosure and input interpretation.

## Checkpoint

Read a complex projection aloud and identify the conjugated slot. Complete an orthonormal list without invoking an eigensolver. Explain the invariant-complement step for Hermitian and normal matrices, including the scalar base. Construct a residual repair and state its field, norm and structure limits. Derive both normal forward bounds with their gap/full-space branches, then calculate the nonnormal witness that defeats the unrestricted forward claim.

Use the interaction to change relative and global phase, approach a repeated eigenvalue, choose the whole target space, and compare rho=1 against the nonnormal witness. Predict whether the change affects a coordinate, a projector, a residual, a spectral distance or a valid premise. The recorded stdout (not included in public edition) accompanies the exact executable blocks; the [course checker](../../tools/check_course.py) connects registered blocks with isolated output replay. Numerical eigenvalue iteration, Schur algorithms and polynomial root computation remain separate constructions and acceptance gates.

## Thinking like a researcher

### Questions to ask every time

Use this list whenever an eigenvalue, an eigenvector, a "unitary" or "orthogonal" matrix, or a complex array appears in a paper, a notebook or your own code.

1. **Are the numbers complex, or could they become complex?** If yes, use adjoints in inner-product, projection and orthonormality formulas, and conjugates in squared lengths. Check other transpose identities separately. Search the code for `.T`, `@` of a vector with itself, and `np.dot`.
2. **Which slot is conjugated?** This lesson and `np.vdot` conjugate the first. Check any formula copied from elsewhere.
3. **Which class is the matrix in?** Hermitian, unitary, normal, or none. Run the three tests. The answer decides the routine (`eigh` or `eig`) and the theorems.
4. **What is the residual of each claimed eigenpair?** `‖Av − λv‖/‖v‖`, and relative to `‖A‖` when comparing matrices. Was it reported?
5. **Is the claim backward or forward?** "Exact for a matrix within ε" holds for every matrix. "Within ε of a true eigenvalue" needs normality.
6. **Is an eigenvector being trusted?** Then what is the distance from `ρ` to every excluded eigenvalue? For a unit candidate and a target line, residual over positive separation bounds `sin θ`. Thus `θ ≤ arcsin(min(1, ‖r‖/sep))`. In the hand case `‖r‖/sep = 0.8`, but `θ ≈ 0.927295` radians, so it does not bound `θ` directly. With a repeated or clustered eigenvalue, compare subspaces.
7. **Is a vector compared entry by entry?** An eigenvector has an arbitrary phase (for real vectors: sign). Compare projectors or `|v*w|`.
8. **Is a displayed zero really zero?** Print in scientific notation. Compare with an evaluation-error scale that accounts for `‖A‖`, `|ρ|`, `‖x‖`, the dimension and the precision; this scale is not a universal positive floor.
9. **How far is the matrix from normal, and does the conclusion depend on eigenvalues?** For a strongly non-normal matrix, look at singular values or pseudospectra as well.

### Where this lives in real systems

Each pointer below was checked by opening the file on 2026-12-08.

- **Rotary position embeddings are complex multiplication.** [code/07_modern_blocks.py](../../../code/07_modern_blocks.py), function `rope` (line 60), rotates each pair of coordinates `(x1, x2)` by an angle `pos·θ_i` with `x1*cos − x2*sin` and `x1*sin + x2*cos`. Treating the pair as the complex number `x1 + i·x2`, that is multiplication by `e^{i·pos·θ}`. [Chapter 12, section 12.6](../../../tutorial/12_after_the_paper.md) states the consequence: "The attention score depends only on the relative distance". The RoFormer paper derives it with a conjugate: its equation (12) writes the score as `Re[(W_q x_m)(W_k x_n)* e^{i(m−n)θ}]`, "where Re[·] is the real part of a complex number and (W_k x_n)* represents the conjugate complex number" (source 7). Problem 6 below verifies the identity numerically. The rotation matrix is unitary for every real `θ`, and Hermitian exactly when `sin θ = 0` (integer multiples of `π`); its eigenvalues `e^{±iθ}` are on the unit circle.
- **`eigh` on a symmetric matrix.** [code/11_linear_algebra_lora.py](../../../code/11_linear_algebra_lora.py), line 204: `vals, vecs = np.linalg.eigh(S2)` for `S = [[2, 1], [1, 2]]`, described in [Chapter 17, section 17.5](../../../tutorial/17_linear_algebra_deeper.md). The input is symmetric, so `eigh` is the right routine, and the chapter notes "signs are arbitrary", the real case of this lesson's phase.
- **Covariance and PCA.** The covariance matrix of [lesson 071](071_general_pca_frozen_transforms_and_bounded_model_uncertainty.md) is real symmetric, so Hermitian: its eigenvalues are real and its eigenvectors orthogonal, and the residual bounds of this lesson apply to any computed principal direction.
- **Iterative eigenvalue methods.** [Lesson 076](076_power_inverse_and_rayleigh_quotient_iteration.md) builds power iteration and Rayleigh quotient iteration; the residual of this lesson is their stopping test, and the Rayleigh value `x*Ax` is the eigenvalue estimate they use.
- **Curvature and learning rates.** [Chapter 17, section 17.5](../../../tutorial/17_linear_algebra_deeper.md) notes that "the eigenvalues of the loss's Hessian ... set how large a learning rate you can use". A Hessian is symmetric; a top eigenvalue estimated by a few iterations comes with a residual, and for a symmetric matrix the normalized residual bounds distance to some eigenvalue. To infer error relative to the top eigenvalue, independently identify that nearby eigenvalue as the largest; zero residual at `(1, e₁)` for `diag(1, 3)` does not do that.

### A small investigation

**Question.** For a Hermitian matrix and a vector close to an eigenvector, how does the error of the eigenvalue estimate shrink as the residual shrinks? Does it matter which number is used as the estimate?

**Prediction, written before running.** The proved bound says distance to the nearest eigenvalue ≤ normalized residual. To interpret that distance as error relative to our chosen target, we must also check that the target is nearest. For the Rayleigh value `ρ = x*Ax` the target error should be much smaller than the residual. Reason: write `x = cos(t)·v + sin(t)·w` with `v` the target eigenvector (eigenvalue `λ`) and `w` another eigenvector (eigenvalue `μ`). Then `ρ = λcos²t + μsin²t`, so the error is `|μ − λ|·sin²t`, of order `t²`. The residual is `|μ − λ|·sin(t)cos(t)`, of order `t`. So the error should behave like the **square** of the residual: on logarithmic axes, slope 2. For a value that is off by `t` (not the Rayleigh value), error and residual are both of order `t`: slope 1.

**Method.** A random 6 by 6 Hermitian matrix (seed 7). Its eigenpairs from `eigh` serve as the reference. Mix the third eigenvector with the fifth at angles `t` from `10⁻¹` down to `3·10⁻⁴`. For each `t` record the residual divided by `‖x‖` and the target eigenvalue error for (a) the Rayleigh quotient `x*Ax/(x*x)`, (b) the value `λ + t`. The divisions account for the stored vector not having exactly unit norm. Fit a straight line to log(error) against log(residual).

**Check the target first.** Let `g` be the least distance from the target `λ` to any other eigenvalue. If `|ρ − λ| < g/2`, then every other eigenvalue `ν` satisfies `|ν − ρ| ≥ |ν − λ| − |ρ − λ| > g/2 > |ρ − λ|`. So the target is nearest. The code checks this condition against the computed reference spectrum for both candidates in every row. This is a numerical identification check, not a rigorous enclosure of the exact spectrum. Without identification, `A = diag(1, 3)`, target `λ = 1`, `x = e₂`, `ρ = 3` has residual 0 and target error 2; normality alone does not bound that target error.

**Criterion, decided before running.** The prediction is supported on these inputs if (a) the Rayleigh slope is between 1.9 and 2.1, (b) the other slope is between 0.9 and 1.1, and (c), after the target check passes, every target error is at most the normalized residual. If the target check fails, criterion (c) is unavailable. If it passes but (c) fails, inspect the arithmetic and code; the exact theorem does not remove rounding error from this numerical comparison.

<!-- run:075-24 -->
```python
import numpy as np

rng = np.random.default_rng(7)
M = rng.standard_normal((6, 6)) + 1j * rng.standard_normal((6, 6))
A = M + M.conj().T                                   # Hermitian, so its eigenvalues are real
values, vectors = np.linalg.eigh(A)
v = vectors[:, 2]                                    # target: the third eigenvector
direction = vectors[:, 4]                            # another eigenvector, orthogonal to v

angles = np.array([1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4])
half_gap = np.min(np.abs(np.delete(values, 2) - values[2])) / 2
target_nearest = True
rows = []
print("   angle    Rayleigh pair: residual, error     shifted pair: residual, error")
for t in angles:
    x = np.cos(t) * v + np.sin(t) * direction
    rayleigh = (np.vdot(x, A @ x) / np.vdot(x, x)).real
    shifted = values[2] + t                          # a claimed value that is off by t
    target_nearest &= max(abs(rayleigh - values[2]), abs(shifted - values[2])) < half_gap
    residual = np.linalg.norm(A @ x - rayleigh * x) / np.linalg.norm(x)
    rows.append((residual, abs(rayleigh - values[2]), np.linalg.norm(A @ x - shifted * x) / np.linalg.norm(x)))
    print(f"  {t:.0e}        {rows[-1][0]:.3e}  {rows[-1][1]:.3e}              {rows[-1][2]:.3e}  {t:.3e}")

rows = np.array(rows)
slope_rayleigh = np.polyfit(np.log(rows[:, 0]), np.log(rows[:, 1]), 1)[0]
slope_shifted = np.polyfit(np.log(rows[:, 2]), np.log(angles), 1)[0]
print(f"slope of log(error) against log(residual), Rayleigh value: {slope_rayleigh:.3f}")
print(f"slope of log(error) against log(residual), shifted value:  {slope_shifted:.3f}")
print("criterion (a) Rayleigh slope between 1.9 and 2.1:", bool(1.9 < slope_rayleigh < 2.1))
print("criterion (b) shifted slope between 0.9 and 1.1: ", bool(0.9 < slope_shifted < 1.1))
print("target nearest in every row (half-gap check):  ", bool(target_nearest))
if target_nearest:
    print("criterion (c) error <= residual in every row:    ", bool(np.all(rows[:, 1] <= rows[:, 0]) and np.all(angles <= rows[:, 2])))
else:
    print("criterion (c): unavailable; target identification failed")
```
<!-- out:075-24 -->
```text
   angle    Rayleigh pair: residual, error     shifted pair: residual, error
  1e-01        4.901e-01  4.917e-02              4.927e-01  1.000e-01
  3e-02        1.479e-01  4.439e-03              1.501e-01  3.000e-02
  1e-02        4.933e-02  4.933e-04              5.024e-02  1.000e-02
  3e-03        1.480e-02  4.440e-05              1.509e-02  3.000e-03
  1e-03        4.934e-03  4.934e-06              5.033e-03  1.000e-03
  3e-04        1.480e-03  4.440e-07              1.510e-03  3.000e-04
slope of log(error) against log(residual), Rayleigh value: 2.001
slope of log(error) against log(residual), shifted value:  1.003
criterion (a) Rayleigh slope between 1.9 and 2.1: True
criterion (b) shifted slope between 0.9 and 1.1:  True
target nearest in every row (half-gap check):   True
criterion (c) error <= residual in every row:     True

```

![A plot on logarithmic axes of eigenvalue error against residual. A dotted black line marks error equal to residual. An orange dashed line with square markers runs parallel to it, a little below. A blue solid line with round markers is steeper: it falls from about 0.05 at residual 0.5 to about 4 times ten to the minus 7 at residual 0.0015.](../../figures/075_rayleigh_slopes.png)

**Result.** The target check passes, and all three criteria hold in this run. The Rayleigh slope is 2.001: over this range, a tenfold reduction in residual corresponds to about a hundredfold reduction in target error. At residual `1.48·10⁻³` the Rayleigh value is wrong by only `4.4·10⁻⁷`. The shifted value has slope 1.003. In the picture, both curves are below the dotted line; interpreting it as a target-error bound uses the target identification above. The blue curve is steeper. The figure uses the raw residual of the nearly unit stored vectors; normalization leaves the plotted curves unchanged at this scale.

**What would have changed my mind.** A Rayleigh slope near 1 would have meant the `sin²t` calculation was wrong or the matrix was not Hermitian. What this investigation does not show: the constant in front of the square (it involves the gap `|μ − λ|`, and the estimate degrades when eigenvalues are close), and the non-Hermitian case, where the Rayleigh value has no such property in general. The squared behaviour is a known theorem for Hermitian matrices; it is observed here and not proved in this lesson.

### Say it in one minute

"For complex vectors the inner product conjugates one slot: u star v is the sum of u-j-bar times v-j. The conjugate is there so that a vector's product with itself is the sum of squared moduli, a real squared length; without it the vector one, i would have a false squared length of zero. The adjoint A star is the conjugate transpose, the matrix that moves A across the inner product. A matrix is Hermitian if it equals its adjoint, unitary if its adjoint is its inverse, and normal if it commutes with its adjoint. Normal is exactly the class with an orthonormal eigenbasis; Hermitian ones have real eigenvalues, unitary ones have eigenvalues on the unit circle. To check any claimed eigenpair I compute the residual, the norm of A x minus rho x, divided by the norm of x. That number is exactly the size of the smallest change to A that makes the pair exact, for any matrix. If A is normal, it also bounds the distance from rho to a true eigenvalue. It bounds the sine of the angle to a target eigenline only after dividing by the positive distance from rho to every excluded eigenvalue. If A is not normal, a tiny residual can sit next to an eigenvalue estimate that is wrong by one whole unit, so for such matrices I state the backward claim only, or I look at singular values."

## More practice, fully worked

Work each problem on paper before reading its solution.

### Problem 1 (routine, by hand)

Let `a = (2 − i, 3i)` and `b = (1 + i, 2)`. Compute `‖a‖`, `‖b‖`, `⟨a, b⟩`, `⟨b, a⟩` and the unconjugated product `aᵀb`. Check the Cauchy–Schwarz inequality.

**Worked solution.**

1. `‖a‖² = |2 − i|² + |3i|² = (4 + 1) + 9 = 14`. `‖a‖ = √14 ≈ 3.742`.
2. `‖b‖² = |1 + i|² + |2|² = 2 + 4 = 6`. `‖b‖ = √6 ≈ 2.449`.
3. `⟨a, b⟩ = ā₀b₀ + ā₁b₁`. `ā₀ = 2 + i`, `ā₁ = −3i`.
4. `ā₀b₀ = (2 + i)(1 + i) = 2 + 2i + i + i² = 1 + 3i`.
5. `ā₁b₁ = (−3i)(2) = −6i`.
6. `⟨a, b⟩ = 1 + 3i − 6i = 1 − 3i`.
7. `⟨b, a⟩` is the conjugate: `1 + 3i`. Check directly: `b̄₀a₀ + b̄₁a₁ = (1 − i)(2 − i) + 2·3i = (2 − i − 2i + i²) + 6i = (1 − 3i) + 6i = 1 + 3i`.
8. `aᵀb = a₀b₀ + a₁b₁ = (2 − i)(1 + i) + 3i·2 = (2 + 2i − i − i²) + 6i = (3 + i) + 6i = 3 + 7i`. A different number; it is not an inner product.
9. Cauchy–Schwarz: `|⟨a, b⟩| = √(1 + 9) = √10 ≈ 3.162`. `‖a‖‖b‖ = √84 ≈ 9.165`. `3.162 ≤ 9.165` holds.

### Problem 2 (by hand: classify and test a claimed eigenpair)

Let `M = [[1, 1 − i], [1 + i, 2]]`. (a) Is `M` Hermitian? (b) Find its eigenvalues. (c) Someone claims the eigenpair `(ρ, x) = (3, (1, 1 + i))`. Compute the normalized residual. (d) They then claim `(3, (1, 1))`. Compute its normalized residual and use the normal bound to say what it guarantees.

**Worked solution.**

1. (a) The diagonal entries 1 and 2 are real. The off-diagonal entries are `1 − i` and `1 + i`, conjugates of each other. So `M* = M`: Hermitian (and therefore normal).
2. (b) Trace `3`. Determinant `1·2 − (1 − i)(1 + i) = 2 − (1 − i²) = 2 − 2 = 0`. `t² − 3t = t(t − 3) = 0`. Eigenvalues `0` and `3`.
3. (c) `Mx`: entry 0 is `1·1 + (1 − i)(1 + i) = 1 + 2 = 3`. Entry 1 is `(1 + i)·1 + 2(1 + i) = 3 + 3i`. So `Mx = (3, 3 + 3i) = 3·(1, 1 + i)`.
4. `r = Mx − 3x = (0, 0)`. Residual 0: the claim is exactly right.
5. (d) `x = (1, 1)`. `Mx`: entry 0 is `1 + (1 − i) = 2 − i`. Entry 1 is `(1 + i) + 2 = 3 + i`.
6. `r = Mx − 3x = (2 − i − 3, 3 + i − 3) = (−1 − i, i)`.
7. `‖r‖² = |−1 − i|² + |i|² = 2 + 1 = 3`. `‖x‖² = 2`. Normalized residual `√(3/2) ≈ 1.2247`.
8. The normal bound guarantees an eigenvalue of `M` within `√(3/2) ≈ 1.2247` of `ρ = 3` (four decimal places). True (3 itself is one), and weak: the large residual comes from the vector, which is far from the eigenvector `(1, 1 + i)`. A large residual does not show the value is wrong; it shows the **pair** is poor.

### Problem 3 (find and repair the error)

A helper module tests whether a matrix is Hermitian with `np.allclose(A, A.T)` and computes vector lengths with `np.sqrt(np.dot(x, x))`. Both pass the unit tests, which use real arrays. Find the errors, show their effect on complex input, and repair them.

**Worked solution.**

<!-- run:075-25 -->
```python
import numpy as np


def is_hermitian_faulty(A):
    return np.allclose(A, A.T)               # the error: transpose without conjugate


def length_faulty(x):
    return np.sqrt(np.dot(x, x))             # the error: no conjugate


def is_hermitian(A):
    return np.allclose(A, A.conj().T)


def length(x):
    return np.sqrt(np.vdot(x, x).real)


H = np.array([[2, 1j], [-1j, 2]])            # Hermitian, not symmetric
S = np.array([[2, 1j], [1j, 2]])             # symmetric, not Hermitian
x = np.array([3, 4j])

print("matrix H: faulty test says", is_hermitian_faulty(H), " repaired test says", is_hermitian(H))
print("matrix S: faulty test says", is_hermitian_faulty(S), " repaired test says", is_hermitian(S))
print("eigenvalues of H:", np.round(np.linalg.eigvals(H), 6) + 0.0, " of S:", np.round(np.linalg.eigvals(S), 6) + 0.0)
print("length of (3, 4i): faulty", length_faulty(x), " repaired", length(x))
```
<!-- out:075-25 -->
```text
matrix H: faulty test says False  repaired test says True
matrix S: faulty test says True  repaired test says False
eigenvalues of H: [3.+0.j 1.+0.j]  of S: [2.+1.j 2.-1.j]
length of (3, 4i): faulty 2.6457513110645907j  repaired 5.0
```

1. `is_hermitian_faulty` compares with the transpose, with no conjugate. It tests "symmetric".
2. For the Hermitian `H = [[2, i], [−i, 2]]` it says `False`: wrong. For the symmetric, non-Hermitian `S = [[2, i], [i, 2]]` it says `True`: wrong again.
3. The printed eigenvalues show what is at stake: `H` has real eigenvalues 3 and 1; `S` has `2 + i` and `2 − i`. Code that calls `eigh` whenever the faulty test says `True` would call it on `S`.
4. `length_faulty` computes `√(x·x)` without a conjugate. For `x = (3, 4i)`: `3² + (4i)² = 9 − 16 = −7`, and the principal square root of `−7` is `i√7 ≈ 2.6458i` to four decimal places. A length that is an imaginary number.
5. The repairs: `A.conj().T` in the test, `np.vdot(x, x).real` in the length. The repaired length is `√(9 + 16) = 5`.
6. Why the unit tests passed: for real arrays the conjugate does nothing, so the faulty and repaired functions agree. A test suite for code that may see complex input needs a complex test case; `u = (1, i)` is the smallest one that fails loudly.

### Problem 4 (explain aloud)

A colleague says: "My eigensolver reports a residual of 1e-10 for every eigenpair of the layer's weight matrix, so the eigenvalues are right to ten digits." Speak for about forty seconds on what is and is not supported. Then compare with the model answer.

**Model answer.** "First, is 1e-10 a raw residual, a residual divided by the vector norm, or a relative residual also divided by the matrix norm? If the exact raw residual norm is 1e-10, the minimum unrestricted complex matrix change is 1e-10 divided by the vector norm, in operator norm. If it is already normalized by the vector norm, the minimum is 1e-10. A rounded report needs an evaluation-error bound before this becomes a certificate. For a normal matrix the normalized exact residual also bounds distance to some eigenvalue. A weight matrix has no automatic normality guarantee; if it is diagonalizable but nonnormal, an eigenvector condition number enters the forward bound. Some matrices have no eigenvector basis at all. I would ask about the matrix structure, the target eigenvalue, the normalization and the evaluation precision before claiming ten correct digits."

Check your spoken answer against five points: the backward formula divides by the vector norm; the perturbation is unrestricted and complex; the normal forward bound concerns some eigenvalue; a numerical certificate needs an evaluation enclosure; the matrix structure and target must be established.

For a scale check, take `A = [0]`, `x = [1/10]` and `ρ = 10⁻⁹`. Then `r = −10⁻¹⁰`, but `(A + E)x = ρx` requires `E = 10⁻⁹`. Multiplying by `‖x‖` would give the false bound `10⁻¹¹`.

### Problem 5 (coding)

Write `check_eigenpairs(A, values, vectors, tolerance)` that returns, for each claimed pair, the value, the relative residual `‖Av − λv‖/(‖A‖₂‖v‖)` and a pass/fail flag. For `A = 0`, define the relative residual as 0 when `λ = 0` and infinity otherwise. It must reject non-square input, treat a zero vector as a failure, and not depend on the phase or the length of the vectors. Write `is_normal(A)` with a relative tolerance. Test both.

**Worked solution.**

<!-- run:075-26 -->
```python
import numpy as np


def check_eigenpairs(A, values, vectors, tolerance=1e-10):
    """Return one report row per claimed pair: value, relative residual, pass or fail.

    vectors holds one claimed eigenvector per column. The residual is |A v - value v| / (|A|_2 |v|).
    """
    A = np.asarray(A, dtype=complex)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be a square matrix")
    vectors = np.asarray(vectors, dtype=complex)
    if vectors.shape != (A.shape[0], len(values)):
        raise ValueError("vectors must have one column per value")
    scale = np.linalg.norm(A, 2)
    report = []
    for k, value in enumerate(values):
        v = vectors[:, k]
        length = np.linalg.norm(v)
        if length == 0:
            report.append((value, float("inf"), False))        # the zero vector is never an eigenvector
            continue
        if scale == 0:
            report.append((value, 0.0 if value == 0 else float("inf"), bool(value == 0)))
            continue
        residual = np.linalg.norm(A @ v - value * v) / (scale * length)
        report.append((value, float(residual), bool(residual <= tolerance)))
    return report


def is_normal(A, tolerance=1e-10):
    A = np.asarray(A, dtype=complex)
    return bool(np.linalg.norm(A.conj().T @ A - A @ A.conj().T) <= tolerance * np.linalg.norm(A, 2) ** 2)


H = np.array([[2, 1j], [-1j, 2]])
values, vectors = np.linalg.eigh(H)
print("test 1, eigh output passes:        ", all(row[2] for row in check_eigenpairs(H, values, vectors)))
print("test 2, columns swapped fails:     ", [row[2] for row in check_eigenpairs(H, values, vectors[:, ::-1])])
print("test 3, phase change still passes: ", all(row[2] for row in check_eigenpairs(H, values, 1j * vectors)))
print("test 4, scaled vectors still pass: ", all(row[2] for row in check_eigenpairs(H, values, 1000 * vectors)))
print("test 5, zero vector fails:         ", check_eigenpairs(H, [1.0], np.zeros((2, 1)))[0][2])
print("test 6, value off by 1e-6 fails:   ", check_eigenpairs(H, [1.0 + 1e-6], vectors[:, :1])[0][2],
      " with tolerance 1e-5:", check_eigenpairs(H, [1.0 + 1e-6], vectors[:, :1], tolerance=1e-5)[0][2])
print("test 7, is_normal:                 ", is_normal(H), is_normal(np.array([[0, 5], [0, 0]])))
try:
    check_eigenpairs(np.ones((2, 3)), [1.0], np.ones((2, 1)))
except ValueError as error:
    print("test 8, non-square input:          ", error)
print("test 9, zero matrix:", check_eigenpairs(np.zeros((2, 2)), [0, 1], np.eye(2)))
```
<!-- out:075-26 -->
```text
test 1, eigh output passes:         True
test 2, columns swapped fails:      [False, False]
test 3, phase change still passes:  True
test 4, scaled vectors still pass:  True
test 5, zero vector fails:          False
test 6, value off by 1e-6 fails:    False  with tolerance 1e-5: True
test 7, is_normal:                  True False
test 8, non-square input:           A must be a square matrix
test 9, zero matrix: [(0, 0.0, True), (1, inf, False)]
```

1. The input is converted to complex so that real and complex matrices take the same path.
2. The shape checks come first: a square matrix, and one column per value.
3. `scale = np.linalg.norm(A, 2)` is the operator norm. Dividing the residual by `scale·‖v‖` makes the number dimensionless: it is unchanged when `v` is multiplied by a nonzero scalar, or when both `A` and the claimed value are multiplied by the same nonzero scalar. Scaling `A` alone changes the equation: for `A = [1]`, `λ = 1`, `v = [1]` the relative residual is 0; replacing only `A` by `[1000]` makes it `999/1000 = 0.999`.
4. A zero vector gets residual infinity and `False`. Without this branch the division would produce `nan`, and `nan <= tolerance` is `False` by accident; the explicit branch says why. A second branch handles `‖A‖₂ = 0`: for a nonzero vector, `λ = 0` is exact and gets 0; any other value gets infinity and fails. This is a declared convention for the otherwise undefined relative ratio, not division by zero.
5. `is_normal` compares the defect `‖A*A − AA*‖F` with `tolerance·‖A‖₂²`. The defect is quadratic in `A`, so the square of the norm is the matching scale.
6. Test 1: the output of `eigh` passes. Test 2: swapping the columns without swapping the values fails for both pairs (the mismatch error of the lesson). Tests 3 and 4: multiplying the vectors by `i` or by 1000 changes nothing. Test 5: the zero vector fails. Test 6: a value off by `10⁻⁶` fails at tolerance `10⁻¹⁰` and passes at `10⁻⁵`; the tolerance is part of the claim. Test 7: `H` is normal and `[[0, 5], [0, 0]]` is not. Test 8: a 2 by 3 input is refused. Test 9: the zero matrix accepts value 0 and rejects value 1 without a `nan`.

### Problem 6 (connects to machine learning)

Rotary position embeddings rotate each pair of coordinates of a query at position `m` by the angle `mθ` and of a key at position `n` by `nθ`. Show, for one pair of coordinates, that (a) the dot product of the rotated real pairs equals `Re(conj(q·e^{imθ})·k·e^{inθ})` with the pairs read as complex numbers, (b) the score depends only on `n − m`, and (c) the 2 by 2 rotation matrix is unitary for every real `θ`, Hermitian exactly when `sin θ = 0`, and has eigenvalues `e^{±iθ}`.

**Worked solution.**

1. Read the real pair `(a, b)` as the complex number `a + bi`. Rotating the pair by an angle `φ` gives `(a cos φ − b sin φ, a sin φ + b cos φ)`, which is the real and imaginary part of `(a + bi)(cos φ + i sin φ) = (a + bi)e^{iφ}` ([lesson 018](../02_algebra/018_complex_numbers_and_rotations.md)).
2. For two real pairs `(a, b)` and `(c, d)` read as `z = a + bi` and `w = c + di`: `z̄w = (a − bi)(c + di) = (ac + bd) + (ad − bc)i`. Its real part `ac + bd` is the real dot product. So the dot product of two real pairs is `Re(z̄w)`, the real part of this lesson's inner product.
3. (a) follows: the rotated query is `q·e^{imθ}`, the rotated key is `k·e^{inθ}`, and their real dot product is `Re(conj(q·e^{imθ})·k·e^{inθ})`.
4. (b) `conj(q·e^{imθ}) = q̄·e^{−imθ}`: the conjugate turns the phase backwards. So the score is `Re(q̄·k·e^{i(n−m)θ})`. Only `n − m` appears. This is equation (12) of the RoFormer paper (source 7), with the roles of the two positions written in this lesson's order. The conjugate in the inner product is the reason absolute positions cancel.
5. (c) `R = [[cos θ, −sin θ], [sin θ, cos θ]]` is real, so `R* = Rᵀ`. `RᵀR = I` (rows and columns are orthonormal: `cos² + sin² = 1`), so `R` is unitary. `R ≠ Rᵀ` unless `sin θ = 0`, so it is Hermitian exactly when `sin θ = 0`, including `R(0) = I`. Trace `2cos θ`, determinant 1: `t² − 2cos θ·t + 1 = 0` gives `t = cos θ ± i sin θ = e^{±iθ}`, both of modulus 1.

<!-- run:075-27 -->
```python
import cmath
import numpy as np

theta = 0.3


def rotate(pair, position):
    """Rotate a real pair (a, b) by the angle position * theta, with the 2 by 2 rotation matrix."""
    angle = position * theta
    R = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    return R @ pair


q = np.array([1.5, -0.5])
k = np.array([0.4, 2.0])
qc, kc = complex(q[0], q[1]), complex(k[0], k[1])       # the same pairs as complex numbers

print("  m   n   real rotation score   Re(conj(q e^{im theta}) k e^{in theta})")
for m, n in [(3, 7), (10, 14), (0, 4), (5, 6)]:
    real_score = rotate(q, m) @ rotate(k, n)
    complex_score = ((qc * cmath.exp(1j * m * theta)).conjugate() * (kc * cmath.exp(1j * n * theta))).real
    print(f"{m:3d} {n:3d}        {real_score:.6f}                    {complex_score:.6f}")

R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
values, vectors = np.linalg.eig(R)
print("rotation by theta = 0.3: R^T R = I:", bool(np.allclose(R.T @ R, np.eye(2))), " symmetric:", bool(np.allclose(R, R.T)))
print("eigenvalues:", np.round(values, 6), " e^{i theta} =", np.round(cmath.exp(1j * theta), 6))
print("moduli of the eigenvalues:", np.round(np.abs(values), 12))
print("largest eigenpair residual below 1e-14:", bool(max(np.linalg.norm(R @ vectors[:, j] - values[j] * vectors[:, j]) for j in range(2)) < 1e-14))
print("eigenvectors orthogonal under the conjugated product:", bool(abs(np.vdot(vectors[:, 0], vectors[:, 1])) < 1e-12),
      " under the unconjugated product:", bool(abs(np.dot(vectors[:, 0], vectors[:, 1])) < 1e-12))
```
<!-- out:075-27 -->
```text
  m   n   real rotation score   Re(conj(q e^{im theta}) k e^{in theta})
  3   7        -3.127468                    -3.127468
 10  14        -3.127468                    -3.127468
  0   4        -3.127468                    -3.127468
  5   6        -1.327799                    -1.327799
rotation by theta = 0.3: R^T R = I: True  symmetric: False
eigenvalues: [0.955336+0.29552j 0.955336-0.29552j]  e^{i theta} = (0.955336+0.29552j)
moduli of the eigenvalues: [1. 1.]
largest eigenpair residual below 1e-14: True
eigenvectors orthogonal under the conjugated product: True  under the unconjugated product: False
```

6. The first three rows have `n − m = 4` at different absolute positions and the same score, `−3.127468`, in both columns. The fourth row has `n − m = 1` and a different score. The two columns agree in every row: the real rotation and the complex formula are the same computation.
7. The rotation matrix passes the unitary test and fails the symmetric test. Its exact eigenvalues are `e^{±0.3i} ≈ 0.955336 ± 0.295520i` (six decimal places), of modulus 1. A real matrix with complex eigenvalues has complex eigenvectors; they are orthogonal under the conjugated product and not under the unconjugated one. That last line is this lesson's first section, met inside a transformer component.

### Problem 7 (hard: the Rayleigh value gives the smallest residual)

Let `A` be any square complex matrix and `x` a unit vector. Prove that among all complex numbers `ρ`, the residual `‖Ax − ρx‖` is smallest at `ρ* = x*Ax`, and that `‖Ax − ρx‖² = ‖Ax − ρ*x‖² + |ρ − ρ*|²` for every `ρ`.

**Say it aloud.** Here `ρ*` is read “rho star, the minimizing scalar”: its star is a label, not conjugation. In `x*`, the star is the conjugate-transpose operation. Thus `ρ*x` means `(ρ*)·x`, the minimizing scalar times `x`. The conjugate of a scalar `ρ` is written `ρ̄` in this problem.

**Worked solution.**

1. The set `{ρx}` over all complex `ρ` is the complex line spanned by `x`. Minimizing `‖Ax − ρx‖` over `ρ` asks for the point of that line closest to the vector `Ax`.
2. The first section of the lesson solved exactly this problem: for a unit `q` the closest point of the line of `q` to a vector `v` is `q(q*v)`, with coefficient `q*v`.
3. Put `q = x` and `v = Ax`. The best coefficient is `x*(Ax) = x*Ax = ρ*`.
4. For the identity, split `Ax − ρx = (Ax − ρ*x) + (ρ* − ρ)x`.
5. The first part is orthogonal to `x`: `x*(Ax − ρ*x) = x*Ax − ρ*·x*x = ρ* − ρ* = 0`.
6. The second part is a multiple of `x`. So the two parts are orthogonal, and Pythagoras (proved in the lesson for any orthogonal pair) gives `‖Ax − ρx‖² = ‖Ax − ρ*x‖² + |ρ* − ρ|²·‖x‖² = ‖Ax − ρ*x‖² + |ρ − ρ*|²`.
7. The right side is smallest exactly when `ρ = ρ*`. No premise on `A` was used: not Hermitian, not normal.
8. Consequences. For any matrix, the Rayleigh value is the best eigenvalue estimate a given vector can offer, in the sense of the residual. Its residual is orthogonal to `x`, as the lesson notes for the Hermitian case. And for a non-Hermitian `A` the Rayleigh value is in general complex.

<!-- run:075-28 -->
```python
import numpy as np

rng = np.random.default_rng(11)
A = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))      # any square matrix, not assumed normal
x = rng.standard_normal(4) + 1j * rng.standard_normal(4)
x = x / np.linalg.norm(x)

rho_star = np.vdot(x, A @ x)                                            # x* A x
best = np.linalg.norm(A @ x - rho_star * x)
print("x* A x =", np.round(rho_star, 6), "  residual there:", round(float(best), 6))
print("x* (A x - rho x) at that rho:", np.round(np.vdot(x, A @ x - rho_star * x), 12) + 0.0)

smaller = 0
for _ in range(20000):
    rho = rho_star + (rng.standard_normal() + 1j * rng.standard_normal())
    predicted = np.sqrt(best**2 + abs(rho - rho_star) ** 2)
    actual = np.linalg.norm(A @ x - rho * x)
    assert abs(predicted - actual) < 1e-10
    if actual < best:
        smaller += 1
print("other values of rho with a smaller residual:", smaller, "of 20000")
```
<!-- out:075-28 -->
```text
x* A x = (-0.36204-1.365968j)   residual there: 1.229824
x* (A x - rho x) at that rho: 0j
other values of rho with a smaller residual: 0 of 20000
```

9. The matrix is a random complex 4 by 4 matrix, with no special structure. The inner product of `x` with the computed residual rounds to `0j` at twelve decimal places; the display does not establish exact zero. Step 5 proves exact orthogonality for an exactly unit vector and its exact Rayleigh value. The stored normalization and inner product are rounded computations.
10. For 20000 random other values of `ρ`, the identity of step 6 holds to `10⁻¹⁰` (the `assert`), and none gives a smaller residual.

## Notebook

The companion notebook is the lesson's workbench: [pq075_complex_inner_products_normal_spectra_and_eigenpair_residuals.ipynb](../../../notebooks/prereq_steps/pq075_complex_inner_products_normal_spectra_and_eigenpair_residuals.ipynb) (source: the `.py` file of the same name beside it). It follows this lesson's order. You can change the vector whose length is computed wrongly and rightly; change a 2 by 2 matrix and watch the three class tests and the eigenvalues in the plane; turn the mixing angle and the phase and watch the residual; change a claimed eigenpair and see its residual, its repair matrix and the bound; and change `K` in the non-normal witness and watch the region of small residuals grow. Each code cell is preceded by what it does, a line to say aloud and a prediction to write down, and followed by what to notice. It ends with five exercises with worked answers that run.

## Sources

The original source checks are recorded in `runs/prereq_steps_20261208/075_sources_checked.md`. Checks for this repair, dated 2026-12-08, are recorded in `runs/prereq_steps_20261208/second_pass/075_disposition.md`; earlier checks remain historical records.

**Primary sources**

1. NumPy Developers. "numpy.vdot", NumPy v2.5 Manual. https://numpy.org/doc/stable/reference/generated/numpy.vdot.html (accessed 2026-12-08). "if the first argument is complex, it is replaced by its complex conjugate in the dot product calculation." Used in: the first part, and every inner product in the snippets.
2. NumPy Developers. "numpy.dot", NumPy v2.5 Manual. https://numpy.org/doc/stable/reference/generated/numpy.dot.html (accessed 2026-12-08). "If both a and b are 1-D arrays, it is inner product of vectors (without complex conjugation)." Used in: the wrong length in the first part; Problem 3.
3. NumPy Developers. "numpy.linalg.eig", NumPy v2.5 Manual. https://numpy.org/doc/stable/reference/generated/numpy.linalg.eig.html (accessed 2026-12-08). "The eigenvalues are not necessarily ordered"; the outputs "satisfy the equations `a @ eigenvectors[:,i] = eigenvalues[i] * eigenvectors[:,i]`"; implemented with LAPACK `_geev`. Used in: the backward-error part and the class table.
4. NumPy Developers. "numpy.linalg.eigh", NumPy v2.5 Manual. https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigh.html (accessed 2026-12-08). `UPLO`: "Specifies whether the calculation is done with the lower triangular part of a ('L', default) or the upper triangular part ('U')"; "The eigenvalues in ascending order"; "The eigenvalues of real symmetric or complex Hermitian matrices are always real." Used in: the class tests; the misuse of `eigh` in the backward-error part.
5. NumPy Developers. "numpy.linalg.norm", NumPy v2.5 Manual. https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html (accessed 2026-12-08). For matrices the default is the Frobenius norm and `ord=2` is the "2-norm (largest sing. value)". Used in: the two matrix norms; every residual norm.
6. NumPy Developers. "numpy.linalg.svd", NumPy v2.5 Manual. https://numpy.org/doc/2.5/reference/generated/numpy.linalg.svd.html (accessed 2026-12-08). Singular values are "sorted in descending order"; for the Gram matrices, "the corresponding (possibly non-zero) eigenvalues are given by `s**2`". Used in: the smallest possible residual in the non-normal part and its complex-case proof.
7. Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen and Yunfeng Liu. "RoFormer: Enhanced Transformer with Rotary Position Embedding." arXiv:2104.09864, 2021. https://arxiv.org/abs/2104.09864 (accessed 2026-12-08; section 3.2.1 read in the PDF). Equation (12): `f_q(x_m, m) = (W_q x_m)e^{imθ}` and `g(x_m, x_n, m − n) = Re[(W_q x_m)(W_k x_n)* e^{i(m−n)θ}]`, "where Re[·] is the real part of a complex number and (W_k x_n)* represents the conjugate complex number". Used in: Where this lives in real systems; Problem 6.
8. Python Software Foundation. "Built-in Types", section "Numeric Types — int, float, complex", Python 3.13 documentation. https://docs.python.org/3.13/library/stdtypes.html (accessed 2026-12-08). "Complex numbers have a real and imaginary part, which are each a floating-point number. To extract these parts from a complex number z, use z.real and z.imag."; appending `'j'` or `'J'` to a numeric literal yields an imaginary number; `c.conjugate()` is the "conjugate of the complex number c". Used in: the first snippet.
9. Python Software Foundation. "fractions — Rational numbers", Python 3.13 documentation. https://docs.python.org/3.13/library/fractions.html (accessed 2026-12-08). `Fraction(numerator, denominator)` "returns a new Fraction instance with a value equal to numerator/denominator". Used in: the lesson's three exact programs.
10. NumPy Developers. "numpy.conjugate", https://numpy.org/doc/2.5/reference/generated/numpy.conjugate.html, and "numpy.ndarray.T", https://numpy.org/doc/2.5/reference/generated/numpy.ndarray.T.html (accessed 2026-12-08). The first describes a "freshly-allocated array" when no output is supplied; the second says "View of the transposed array." Used in: the adjoint's allocation cost for complex arrays. A run with NumPy 2.5.4 also checked the real-array method's reuse of its input; see the repair record.

The mathematics of the lesson (the inner-product properties, the spectral theorem for normal matrices, the backward-error minimum and the two forward bounds) is proved in the lesson's own text, on top of lessons 018, 025, 027, 065 and 066, which its Prerequisites section links.

**Secondary sources to expand with**

- Wikipedia, "Bauer–Fike theorem", https://en.wikipedia.org/wiki/Bauer%E2%80%93Fike_theorem (accessed 2026-12-08): assumes a "diagonalizable matrix" and gives the residual bound with the condition number of its chosen eigenvector matrix. For normal `A`, choose a unitary eigenbasis to obtain factor 1; normality does not force every rescaled eigenbasis to be unitary.
- Wikipedia, "Pseudospectrum", https://en.wikipedia.org/wiki/Pseudospectrum (accessed 2026-12-08): the definition through perturbations `‖E‖ ≤ ε`, and the sentence "Knowledge of the pseudospectrum can be particularly useful for understanding non-normal operators and their eigenfunctions."
- Lloyd N. Trefethen and Mark Embree, *Spectra and Pseudospectra: The Behavior of Nonnormal Matrices and Operators* (Princeton University Press, 2005): the standard book on what eigenvalues of non-normal matrices do and do not say. (Book; not opened online. The title and year are taken from the bibliography of the Wikipedia page above.)
- Lloyd N. Trefethen and David Bau III, *Numerical Linear Algebra* (SIAM, 1997): the lectures on eigenvalue problems and on the Rayleigh quotient. (Book; not opened online.)
- The course's own [lesson 076](076_power_inverse_and_rayleigh_quotient_iteration.md), which uses the residual and the Rayleigh value inside iterations.

**Unverified**

- Nelson Elhage, Neel Nanda, Catherine Olsson and others, "A Mathematical Framework for Transformer Circuits" (2021), https://transformer-circuits.pub/2021/framework/index.html. The page opened, and its title, authors and date were read. The section that summarizes weight matrices by their eigenvalues lies beyond the part of the page that could be read, so no claim about it is made in this lesson. It is listed as a place where eigenvalues of non-symmetric weight products are interpreted, to be read with this lesson's cautions in mind.
- The statement in the investigation that the eigenvalue error of the Rayleigh value is of the order of the squared residual for Hermitian matrices is a standard textbook result. No online source for it was opened; the lesson derives the two-eigenvector case in the prediction and measures the slope.
