# 067 Numerical orthogonality, Householder QR, and least squares

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each formula, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it. The snippets marked "plain Python" use only the standard library; the snippets marked "NumPy" use the array library that lesson 064 introduced. The exact symbolic examples also use SymPy. Run them in the course environment, which has both packages. The added parts use one small example throughout, so that you can follow one set of numbers from the first mirror to the final least-squares answer: the vector `(2, 2, 1)`, the matrix `A = [[2, −4], [2, 1], [1, 3]]` and the observations `b = (1, 2, 3)`.

## Prerequisites

Review [022's real dot products and Cauchy–Schwarz inequality](../../lessons/03_linear_algebra/022_dot_products_norms_and_projections.md), [023's matrix products and transpose](../../lessons/03_linear_algebra/023_matrices_and_linear_maps.md), [024's elimination](../../lessons/03_linear_algebra/024_elimination_and_linear_systems.md), [025's rank and column spaces](../../lessons/03_linear_algebra/025_spaces_bases_rank_and_nullspace.md), [027's projection proof and exact QR](../../lessons/03_linear_algebra/027_orthogonality_least_squares_and_qr.md), [028's singular values](../../lessons/03_linear_algebra/028_symmetric_matrices_and_svd.md), [029's conditioning](../../lessons/03_linear_algebra/029_pca_conditioning_and_numerical_rank.md), [063's binary64 rounding model and cancellation](../../lessons/07_scientific_python/063_floating_point_rounding_and_error.md), and [064's shape, dtype, and ownership contracts](../../lessons/07_scientific_python/064_numpy_dtypes_ownership_and_numerical_contracts.md). Python lists, comprehensions, loops, functions, and imports come from [032's control flow](../../lessons/04_python/032_control_flow_and_invariants.md), [033's collections](../../lessons/04_python/033_collections_mutation_and_copying.md), [034's functions and contracts](../../lessons/04_python/034_functions_scope_and_contracts.md), [035's modules and testing](../../lessons/04_python/035_errors_modules_and_testing.md), and [036's file validation](../../lessons/04_python/036_files_and_data_validation.md). The examples below use only the standard library and each runs independently. The companion project uses the course NumPy environment for reference comparisons, with its separate stated contract.

**A correction to the text above.** The prerequisite paragraph says the examples use only the standard library. That describes the original examples. The added layer also imports NumPy and, in the exact line-fit and exact A_ε Gram-matrix examples, SymPy. Use the repository’s `.venv/bin/python` for these programs.

**About the browser references.** The original text refers to a separate interactive browser companion. That companion is not included in this checkout. Use the [paired notebook](../../../notebooks/prereq_steps/pq067_numerical_orthogonality_householder_qr_and_least_squares.ipynb) here: its editable inputs let you try the sign choices and shrink ε before comparing the diagnostics. The checkpoint’s references to browser controls describe that separate companion. This course has since added a moving picture of its own for the mirror and the sign choice, [Householder: a mirror and a sign choice](../../viz/pages/067_householder_reflection.html) (introduced in the step-by-step part below). It is a different page from the one the original text describes, so do not expect its controls to match that description.

Everything proved here concerns finite **real** matrices. Complex orthogonality uses a conjugate transpose and requires a different phase choice in reflector construction; replacing every transpose by itself is insufficient. Lesson 066 guarantees complex eigenvalue existence but does not justify such a numerical substitution.

The main least-squares derivation assumes A has m rows, n columns, m≥n≥1, and independent columns. We separately discuss zero active vectors, dependent columns, wide matrices, and numerical rejection. We teach exact algebra first, then distinguish the stored inputs, the computed factors, and the measurements made on those factors.

## Learning goals

Construct a real Householder reflector and prove its symmetry, orthogonality, and axis mapping. Explain why choosing an opposite-sign target avoids a particular cancellation. Derive full and thin QR with the order of every reflector specified. Solve a full-column-rank least-squares problem through transformed coordinates and triangular back substitution. Distinguish reconstruction error, orthogonality defect, stationarity, residual size, and parameter error. Interpret scoped binary64 experiments without turning them into an unconditional stability theorem or a rank certificate.

## Mental model

An orthogonal map changes coordinates while preserving Euclidean lengths and angles. QR repeatedly chooses such maps to turn the design matrix into a triangular staircase. The same coordinate changes applied to the observations split them into an explainable part and an unavoidable residual part. The triangular solve then chooses parameters that match the explainable coordinates.

Floating-point arithmetic complicates this picture in two ways. An intended input may already have been rounded, and the computed coordinate changes may only approximately preserve geometry. A reconstruction check asks whether the factors reproduce the stored design. An orthogonality check asks whether the coordinate system retains the geometry needed by the least-squares argument. Neither question is identical to whether the parameters are close to those of an intended unrounded problem.

## Speaking the language

| Symbol or term | Spoken reading | Meaning and shape |
| --- | --- | --- |
| `xᵀy` | “x transpose y” | Real dot product of equal-length column vectors. |
| `‖x‖₂` | “the two norm of x” | Square root of the sum of its squared coordinates. |
| `e₁` | “e sub one” | First standard basis vector in the current active dimension. |
| `H=I−2wwᵀ` | “H equals identity minus twice w w transpose” | Square reflector, with `wᵀw=1`. |
| reflector | “Householder reflector” | Fixes the hyperplane perpendicular to w and reverses its normal direction. |
| `Q_f` | “Q full” | m-by-m orthogonal matrix; both `Q_fᵀQ_f` and `Q_fQ_fᵀ` equal I. |
| `Q` | “thin Q” | m-by-n matrix with orthonormal columns when m≥n. |
| `R` | “R” | n-by-n upper triangular matrix in the tall full-column-rank setting. |
| `Q_f=[Q Q_⊥]` | “Q full is Q followed by Q perpendicular” | Orthogonal split; `Q_⊥` has m−n columns. |
| `r=b−Aθ` | “r equals b minus A theta” | Observation minus fitted output; an m-vector. |
| `θ̂`, `Q̂`, `R̂` | “theta hat,” “Q hat,” “R hat” | Computed quantities, without an implied exactness guarantee. |
| `‖M‖F` | “the Frobenius norm of M” | Square root of the sum of squared entries. |
| `‖M‖₂` | “the induced two norm of M” | Largest output length for a unit input, also the largest singular value. |
| `σ_min(A)` | “sigma minimum of A” | Smallest singular value for a full-column-rank tall matrix. |
| `κ₂(A)` | “kappa two of A” | `σ_max(A)/σ_min(A)`, a scale-independent sensitivity quantity. |
| `u` | “unit roundoff” | 2⁻⁵³ in binary64 nearest rounding, under lesson 063's model. |

“Orthogonal matrix” means a square matrix satisfying `QᵀQ=I`. “Orthonormal columns” also makes sense for a rectangular matrix. A thin Q has a left inverse Qᵀ, but when m>n the product QQᵀ is a projection rather than the m-by-m identity. “Stable sign” here describes avoiding cancellation in one construction, not a proved all-range guarantee for an entire program.

## A reflection comes from a direction, not a triangular formula

Choose a nonzero v∈ℝᵈ and let `w=v/‖v‖₂`. Define

```text
H = I − 2wwᵀ = I − 2vvᵀ/(vᵀv).
Hz = z − 2w(wᵀz).
```

The outer product wwᵀ is d-by-d. Its action is `wwᵀz=w(wᵀz)`: first obtain a scalar coordinate along w, then return the corresponding vector. This is why applying H requires one dot product and one scaled subtraction, rather than constructing all d² entries.

Every z splits as `z=z_⊥+cw`, with `c=wᵀz` and `wᵀz_⊥=0`. Then `Hz=z_⊥−cw`. The map preserves the component perpendicular to w and flips its component along w. The fixed set is a hyperplane, the set of vectors whose dot product with w is zero. In two dimensions it is a line; in three dimensions it is a plane.

Here are the exact algebraic properties, with their hypotheses visible. Because I and wwᵀ are symmetric, `Hᵀ=H`. Because `wᵀw=1`,

```text
H² = (I−2wwᵀ)(I−2wwᵀ)
   = I−4wwᵀ+4w(wᵀw)wᵀ
   = I.
```

Consequently `HᵀH=I`, H⁻¹=H, and applying the reflection twice restores the original vector. For all z,y,

```text
(Hz)ᵀ(Hy) = zᵀHᵀHy = zᵀy.
```

Thus H preserves inner products, lengths, angles between nonzero vectors, and distances. The minus sign in a reflected coordinate need not mean a numerical error: reversing one direction is the intended transformation.

If v=0 the displayed normalization divides by zero and is invalid. We handle that case separately with an identity transformation when no reflection is needed. A zero vector cannot supply a normal direction.

### Step by step: a reflection built from one direction

This section defines one kind of matrix, the **reflector**, and proves three facts about it. The steps below take them one at a time, in two dimensions, where you can draw everything.

#### Idea 1: what `Hz = z − 2w(wᵀz)` does to one vector

**Say it aloud.** Read `H = I − 2wwᵀ` symbol by symbol as "H equals the identity minus two w w transpose". By meaning: "H is the map that leaves a vector alone, except that it reverses the vector's part along the direction w". Read `Hz = z − 2w(wᵀz)` as "H z equals z minus two w times the number w transpose z". By meaning: "measure how far z reaches along w, then subtract that reach twice". Read `wᵀz` as "w transpose z" or "w dot z": it is one number. Read `wwᵀ` as "w w transpose": it is a matrix. Do not read `wwᵀ` as "w dot w". The order matters: row times column (`wᵀw`) is a number, column times row (`wwᵀ`) is a d-by-d matrix.

**How to think about it.**

1. *What kind of object is H?* A square matrix with d rows and d columns, where d is the length of w. As a map it takes a d-vector and returns a d-vector.
2. *What are its inputs?* One direction, given either as a unit vector w or as any nonzero vector v with `w = v/‖v‖₂`. Nothing else. The whole matrix is decided by one direction.
3. *What is fixed and what varies?* The direction v is fixed when the mirror is built. The vector z that is reflected varies.
4. *What is the smallest example?* In one dimension, `w = (1)` and `H = 1 − 2·1·1 = −1`: the reflection is "multiply by minus one". In two dimensions the mirror is a line through the origin.
5. *What would break it?* `v = 0`. A zero vector has no direction, and the formula `vvᵀ/(vᵀv)` would divide by zero.
6. *What is it not saying?* It does not say "negate every coordinate". Only the part of z along w changes sign. It also does not say "project": a projection removes the part along w once (`z − w(wᵀz)`); a reflection removes it twice.

Why "subtract twice"? Split z into the part along w and the rest. Subtracting the part along w once lands on the mirror. Subtracting it a second time goes the same distance past the mirror, to the mirror image.

**By hand, every step.** Take the normal direction `v = (1, 2)` and reflect `z = (3, 1)`. Use the form with v that needs no square root: `Hz = z − (2(vᵀz)/(vᵀv)) v`.

1. Compute `vᵀz = 1·3 + 2·1 = 3 + 2 = 5`. (Definition of the dot product, lesson 022.)
2. Compute `vᵀv = 1·1 + 2·2 = 1 + 4 = 5`. (Dot product of v with itself: the squared length.)
3. Compute the coefficient `2(vᵀz)/(vᵀv) = 2·5/5 = 2`. (Divide by the nonzero number 5.)
4. Scale v by the coefficient: `2·(1, 2) = (2, 4)`. (Scalar times vector.)
5. Subtract: `Hz = (3, 1) − (2, 4) = (3 − 2, 1 − 4) = (1, −3)`. (Vector subtraction, coordinate by coordinate.)

Check by a different route, the split into two parts:

6. The part of z along v is `((vᵀz)/(vᵀv)) v = (5/5)(1, 2) = (1, 2)`. (Projection onto a line, lesson 022.)
7. The rest is `z − (1, 2) = (2, −1)`. Its dot product with v is `1·2 + 2·(−1) = 0`, so it lies in the mirror. (Perpendicular means dot product zero.)
8. Keep the mirror part and flip the other: `(2, −1) − (1, 2) = (1, −3)`. The same answer.
9. Lengths: `‖z‖₂² = 9 + 1 = 10` and `‖Hz‖₂² = 1 + 9 = 10`. The length did not change.

In general symbols, steps 6 to 8 are the lesson's sentence "Every z splits as `z = z_⊥ + cw` … Then `Hz = z_⊥ − cw`", with `c w = (1, 2)` and `z_⊥ = (2, −1)`.

**Picture.** Look first at the dashed grey line: that is the mirror, the set of all vectors perpendicular to v. The green arrow is v, the normal direction; it is not in the mirror. The blue arrow is z and the red arrow is its image Hz. The orange square on the mirror is the part of z that lies in the mirror, `(2, −1)`. The dotted segment from z to Hz passes through that square: z is the square plus `(1, 2)`, and Hz is the square minus `(1, 2)`. Each arrow has its label beside it, so the picture does not depend on colour. Conclude that a reflector needs only the direction v, and that z and Hz are the same distance from the origin.

![The plane with a dashed mirror line, the normal vector v equal to (1, 2), the vector z equal to (3, 1) and its mirror image (1, −3); the part (2, −1) of z in the mirror is marked](../../figures/067_mirror.png)

**Moving picture.** [Householder: a mirror and a sign choice](../../viz/pages/067_householder_reflection.html) Reflect z = (3, 1) with v = (1, 2), then send x = (3, 4) to either (−5, 0) or (5, 0). Watch the same-sign normal shrink and inspect the lesson’s x = (1, 2⁻³⁰) rounding failure in the read-outs. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, an example choice, an angle slider and a sign switch, 2 questions to answer before you look, and a Python program that prints the same numbers. First compute Hz and the two normals for x = (3, 4) by hand.

**In Python, line by line.** Plain Python with exact fractions first.

<!-- run:067-01 -->
```python
from fractions import Fraction as F

v = [F(1), F(2)]          # the normal direction of the mirror (not unit length)
z = [F(3), F(1)]          # the vector to reflect

v_dot_z = sum(vi * zi for vi, zi in zip(v, z))
v_dot_v = sum(vi * vi for vi in v)
coefficient = 2 * v_dot_z / v_dot_v
Hz = [zi - coefficient * vi for zi, vi in zip(z, v)]

print("v . z =", v_dot_z)
print("v . v =", v_dot_v)
print("coefficient 2(v.z)/(v.v) =", coefficient)
print("Hz =", [str(t) for t in Hz])
print("squared length of z :", sum(t * t for t in z))
print("squared length of Hz:", sum(t * t for t in Hz))

along = [v_dot_z / v_dot_v * vi for vi in v]          # the part of z along v
across = [zi - ai for zi, ai in zip(z, along)]        # the part of z in the mirror
print("part along v :", [str(t) for t in along])
print("part in mirror:", [str(t) for t in across])
print("mirror part . v =", sum(a * b for a, b in zip(across, v)))
print("mirror part - along part =", [str(a - b) for a, b in zip(across, along)])
```
<!-- out:067-01 -->
```text
v . z = 5
v . v = 5
coefficient 2(v.z)/(v.v) = 2
Hz = ['1', '-3']
squared length of z : 10
squared length of Hz: 10
part along v : ['1', '2']
part in mirror: ['2', '-1']
mirror part . v = 0
mirror part - along part = ['1', '-3']
```

Line by line:

- `from fractions import Fraction as F` loads the exact rational number type and gives it the short name `F`. Say: "from fractions import Fraction as F".
- `v = [F(1), F(2)]` and `z = [F(3), F(1)]` are lists of two exact numbers each.
- `v_dot_z = sum(vi * zi for vi, zi in zip(v, z))`: `zip(v, z)` pairs the entries `(1, 3)` and `(2, 1)`; the generator multiplies each pair; `sum` adds the products. After this line `v_dot_z` holds 5. Say: "v dot z is the sum over matching entries of v i times z i".
- `v_dot_v` holds 5, the squared length of v.
- `coefficient = 2 * v_dot_z / v_dot_v` holds 2. This is the number of copies of v to subtract.
- `Hz = [zi - coefficient * vi for zi, vi in zip(z, v)]` builds the reflected vector entry by entry: `3 − 2·1 = 1` and `1 − 2·2 = −3`.
- The two "squared length" lines print 10 and 10: the check of step 9.
- `along` is the part of z along v, `(1, 2)`; `across` is the part in the mirror, `(2, −1)`. The line `mirror part . v = 0` is the test that `across` is perpendicular to v. The last line rebuilds Hz as `across − along` and prints `(1, −3)` again: the different route of steps 6 to 8.

Notice that no matrix was built. One dot product and one scaled subtraction were enough. That is the lesson's remark that applying H does not need all d² entries.

#### Idea 2: H as a matrix, and its three properties

**Say it aloud.** Read `Hᵀ = H` as "H transpose equals H", by meaning "H is symmetric: entry (i, j) equals entry (j, i)". Read `H² = I` as "H squared equals the identity", by meaning "reflecting twice returns every vector to where it started". Read `HᵀH = I` as "H transpose H equals the identity", by meaning "H is an orthogonal matrix: it preserves every dot product, so every length and every angle". Read `(Hz)ᵀ(Hy) = zᵀy` as "the dot product of H z with H y equals the dot product of z with y".

**How to think about it.** Three questions, in order. (1) Is it symmetric? Look at the formula: `I` is symmetric and `wwᵀ` is symmetric because its (i, j) entry `w_i w_j` equals its (j, i) entry `w_j w_i`. (2) Is it its own inverse? Geometrically yes: mirror twice and you are back. (3) Then orthogonality is free, because `HᵀH = HH = I` uses (1) and then (2). The single hypothesis that makes (2) work is `wᵀw = 1`. If the stored direction is not exactly of unit length, (2) fails; the "Common mistake" below shows it.

**By hand, every step.** Build the matrix for `v = (1, 2)` and check the three properties with fractions. Here `vᵀv = 5`, so `H = I − (2/5) vvᵀ`.

1. Outer product: `vvᵀ = [[1·1, 1·2], [2·1, 2·2]] = [[1, 2], [2, 4]]`. (Entry (i, j) is `v_i v_j`.)
2. Scale by 2/5: `(2/5)vvᵀ = [[2/5, 4/5], [4/5, 8/5]]`. (Scalar times matrix.)
3. Subtract from the identity: `H = [[1 − 2/5, 0 − 4/5], [0 − 4/5, 1 − 8/5]] = [[3/5, −4/5], [−4/5, −3/5]]`. (Entry by entry.)
4. Symmetric: the (1, 2) entry is `−4/5` and the (2, 1) entry is `−4/5`. Equal.
5. `H²`, entry (1, 1): `(3/5)(3/5) + (−4/5)(−4/5) = 9/25 + 16/25 = 25/25 = 1`. (Row 1 times column 1.)
6. `H²`, entry (1, 2): `(3/5)(−4/5) + (−4/5)(−3/5) = −12/25 + 12/25 = 0`.
7. `H²`, entry (2, 1): equal to entry (1, 2) by symmetry, so 0.
8. `H²`, entry (2, 2): `(−4/5)(−4/5) + (−3/5)(−3/5) = 16/25 + 9/25 = 1`. So `H² = I`.
9. Apply H to z as a check of Idea 1: `Hz = (3/5·3 − 4/5·1, −4/5·3 − 3/5·1) = (9/5 − 4/5, −12/5 − 3/5) = (1, −3)`. The same vector as before.

Now the general proof of `H² = I`, one move per line, with the hypothesis marked where it is used.

1. `H² = (I − 2wwᵀ)(I − 2wwᵀ)`. (Definition of H, written twice.)
2. `= I·I − I·2wwᵀ − 2wwᵀ·I + 2wwᵀ·2wwᵀ`. (Distributive law for matrix products: four terms.)
3. `= I − 2wwᵀ − 2wwᵀ + 4 w wᵀ w wᵀ`. (Multiplying by I changes nothing; `2·2 = 4`.)
4. `= I − 4wwᵀ + 4 w (wᵀw) wᵀ`. (Combine the two middle terms; regroup the last product, which is allowed because matrix multiplication is associative.)
5. `= I − 4wwᵀ + 4 w (1) wᵀ`. (**Here the hypothesis `wᵀw = 1` is used.** `wᵀw` is a number, so it can be pulled out.)
6. `= I − 4wwᵀ + 4wwᵀ = I`. (The last two terms cancel.)

And the proof that dot products are preserved:

1. `(Hz)ᵀ(Hy) = zᵀHᵀHy`. (Transpose of a product reverses the order: `(Hz)ᵀ = zᵀHᵀ`.)
2. `= zᵀ(HH)y`. (Symmetry: `Hᵀ = H`.)
3. `= zᵀ I y = zᵀy`. (`H² = I`, proved above.)

Put `y = z` to get `‖Hz‖₂² = ‖z‖₂²`: lengths are preserved. That is step 9 of Idea 1, `10 = 10`.

**In Python, line by line.** Now NumPy, where the matrix is built in one line.

<!-- run:067-02 -->
```python
import numpy as np

v = np.array([1.0, 2.0])
z = np.array([3.0, 1.0])

w = v / np.linalg.norm(v)                 # unit normal
H = np.eye(2) - 2.0 * np.outer(w, w)      # the 2-by-2 reflector as a full matrix

print("w =", w)
print("outer(w, w) =")
print(np.outer(w, w))
print("H =")
print(H)
print("H @ z =", H @ z)
print("H symmetric:", np.array_equal(H, H.T))
print("largest entry of |H @ H - I|:", np.max(np.abs(H @ H - np.eye(2))))
print("length of z, length of H @ z:", np.linalg.norm(z), np.linalg.norm(H @ z))

cheap = z - 2.0 * w * (w @ z)             # one dot product, one scaled subtraction
print("without forming H:", cheap)
```
<!-- out:067-02 -->
```text
w = [0.4472136  0.89442719]
outer(w, w) =
[[0.2 0.4]
 [0.4 0.8]]
H =
[[ 0.6 -0.8]
 [-0.8 -0.6]]
H @ z = [ 1. -3.]
H symmetric: True
largest entry of |H @ H - I|: 2.220446049250313e-16
length of z, length of H @ z: 3.1622776601683795 3.162277660168379
without forming H: [ 1. -3.]
```

Line by line:

- `import numpy as np` loads NumPy under the name `np`.
- `v = np.array([1.0, 2.0])` makes a one-axis float64 array of shape `(2,)`.
- `w = v / np.linalg.norm(v)`: `np.linalg.norm(v)` returns the two-norm `√5 ≈ 2.236`; dividing gives the unit normal `(0.4472…, 0.8944…)`. Say: "w is v divided by its length".
- `np.outer(w, w)` returns the 2-by-2 array whose (i, j) entry is `w[i] * w[j]`. It prints `[[0.2, 0.4], [0.4, 0.8]]`, which is `vvᵀ/5` from the hand steps.
- `H = np.eye(2) - 2.0 * np.outer(w, w)`: `np.eye(2)` is the 2-by-2 identity. `H` prints as `[[0.6, −0.8], [−0.8, −0.6]]`: the hand result `3/5, −4/5, −4/5, −3/5` in decimals.
- `H @ z` uses `@`, the matrix-product operator. It prints `[1. −3.]`.
- `np.array_equal(H, H.T)` compares H with its transpose entry by entry and prints `True`.
- `np.max(np.abs(H @ H - np.eye(2)))` prints `2.220446049250313e-16`, not zero. The stored `w` is a rounded version of `(1, 2)/√5`, so `wᵀw` is not exactly 1, and the float product `H @ H` rounds too. The number `2.2e-16` is the spacing of floats near 1 (lesson 063). This is the first sight of the lesson's theme: an exact identity becomes an approximate one in floating point.
- The two lengths print `3.1622776601683795` and `3.162277660168379`: the printed strings agree in their first 16 significant digits. The stored lengths differ by one spacing between floats near 3, about `4.4e-16`. Again rounding, not a failure of the mathematics.
- `cheap = z - 2.0 * w * (w @ z)` applies the reflection without forming H. `w @ z` between two one-axis arrays is the dot product.

**Common mistake.** Forgetting the division by `vᵀv`: writing `I − 2vvᵀ` with a vector v that is not of unit length. Run it:

<!-- run:067-03 -->
```python
from fractions import Fraction as F

v = [F(1), F(2)]
z = [F(3), F(1)]

# Wrong: I - 2 v v^T with v NOT divided by its length.
G = [[F(int(i == j)) - 2 * v[i] * v[j] for j in range(2)] for i in range(2)]
Gz = [sum(G[i][j] * z[j] for j in range(2)) for i in range(2)]
GtG = [[sum(G[k][i] * G[k][j] for k in range(2)) for j in range(2)] for i in range(2)]

print("G =", [[str(t) for t in row] for row in G])
print("Gz =", [str(t) for t in Gz])
print("squared length of z :", sum(t * t for t in z))
print("squared length of Gz:", sum(t * t for t in Gz))
print("G^T G =", [[str(t) for t in row] for row in GtG])

# Right: divide by v . v = 5.
H = [[F(int(i == j)) - 2 * v[i] * v[j] / 5 for j in range(2)] for i in range(2)]
HtH = [[sum(H[k][i] * H[k][j] for k in range(2)) for j in range(2)] for i in range(2)]
print("H =", [[str(t) for t in row] for row in H])
print("H^T H =", [[str(t) for t in row] for row in HtH])
```
<!-- out:067-03 -->
```text
G = [['-1', '-4'], ['-4', '-7']]
Gz = ['-7', '-19']
squared length of z : 10
squared length of Gz: 410
G^T G = [['17', '32'], ['32', '65']]
H = [['3/5', '-4/5'], ['-4/5', '-3/5']]
H^T H = [['1', '0'], ['0', '1']]
```

The wrong matrix `G` sends `z = (3, 1)` to `(−7, −19)`. The squared length jumps from 10 to 410, and `GᵀG` is `[[17, 32], [32, 65]]`, far from the identity. How to notice: check one length before and after, or check `HᵀH` against the identity once. The repair is the division by `vᵀv` (here 5), which gives the correct `H` in the last two lines. The lesson returns to this in "What a rounding argument must actually assume": a direction whose stored length is slightly wrong makes a matrix that is slightly non-orthogonal, by a computable amount.

**Why a researcher cares.** An orthogonal matrix changes coordinates without changing any length, so it cannot amplify an error that is already present. That is the reason numerical libraries build factorizations from reflections and rotations. The main tutorial's [Chapter 17, section 17.4](../../../tutorial/17_linear_algebra_deeper.md) introduces orthogonal matrices and uses a rotation (the other basic orthogonal map) to explain rotary position embeddings: there the property used is the same one proved here, `(Hz)ᵀ(Hy) = zᵀy`, a dot product that survives the change of coordinates. If you believe a matrix is orthogonal and it is not (the mistake above), every later statement of the form "this step preserves norms" is false, and the error grows silently with each product.

## Build a reflector that sends x to the first axis

Let x∈ℝᵈ be nonzero and `ρ=‖x‖₂`. Choose a target scalar α equal to either +ρ or −ρ. Set

```text
v=x−αe₁.
```

Provided v≠0, use H from the preceding construction. We prove that `Hx=αe₁`; a plausible plot is not a proof. First calculate

```text
vᵀx = xᵀx−αx₁ = ρ²−αx₁,
vᵀv = ρ²−2αx₁+α² = 2(ρ²−αx₁),
```

where α²=ρ². Since v≠0, its squared norm is positive, so the common expression is nonzero. Therefore `2(vᵀx)/(vᵀv)=1`, giving

```text
Hx=x−v=αe₁.
```

Either sign works **in exact arithmetic** when v≠0. If x already equals the chosen axis target, v=0 and the identity map already sends x there. For example, choosing α=ρ for x=(5,0) needs no reflection. Choosing α=−ρ instead gives v=(10,0) and the reflection flips the first coordinate. Both routes are algebraically legitimate.

For a predictable floating-point construction choose an opposite-sign target:

```text
s=+1 when x₁≥0, and s=−1 when x₁<0;
α=−sρ;
v₁=x₁+sρ,     v_i=x_i for i>1.
```

Now `|v₁|=|x₁|+ρ≥ρ>0`, so normalization has a nonzero first coordinate and that coordinate is obtained by adding magnitudes. At x₁=0 either sign may be used: |v₁|=ρ. The browser chooses s=+1 for both signed zeros; a Python implementation using `math.copysign` may choose s=−1 for −0.0. Both give valid exact reflectors for a nonzero x. At x=0 skip the transformation entirely, set α=0, and do not divide by a norm.

This proof concerns the exact real x. A computed norm can overflow, underflow, or round; a computed normalized direction is not exactly unit length. The sign argument removes one cancellation, not every possible numerical failure.

### Step by step: the reflector that sends a chosen vector to the first axis

The last section built a mirror from a direction. This section runs the question the other way: given a vector x, which mirror sends it onto the first coordinate axis? This is the single move that QR repeats.

#### Idea 1: the recipe `v = x − αe₁`

**Say it aloud.** Read `ρ = ‖x‖₂` as "rho equals the two-norm of x": rho is the length of x. Read `α = ±ρ` as "alpha equals plus or minus rho": alpha is the signed length that will appear in the first coordinate after the reflection. Read `v = x − αe₁` as "v equals x minus alpha e sub one". By meaning: "v is the arrow from the target point to x". Read `Hx = αe₁` as "H x equals alpha e sub one". By meaning: "the reflection moves x onto the first axis and makes every other coordinate zero". Do not say "H zeros out x": the first coordinate becomes ±‖x‖₂, never zero for a nonzero x, because a reflection cannot change a length.

**How to think about it.**

1. *What kind of object is each symbol?* x is a d-vector. ρ is a nonnegative number. α is a number, +ρ or −ρ. `e₁ = (1, 0, …, 0)` is a d-vector. v is a d-vector. H is a d-by-d matrix.
2. *Why must the target be `±ρ e₁` and nothing else?* A reflection preserves length. The only vectors on the first axis with length ρ are `(ρ, 0, …, 0)` and `(−ρ, 0, …, 0)`. So there are exactly two possible targets.
3. *Why is v the difference of x and the target?* A mirror that swaps two points of equal length must be perpendicular to the segment joining them. So the mirror's normal direction is the difference `x − αe₁`. Only the first coordinate of v differs from x.
4. *What would break it?* `v = 0`, which happens exactly when x is already the target (`x = αe₁`). Then no reflection is needed.
5. *What is it not saying?* It does not say the mirror is unique: there are two (one per sign). It does not say which sign is better in exact arithmetic; both are correct there. The preference comes only from floating point.

**By hand, every step.** One reflection done completely on the 3-vector `x = (2, 2, 1)`.

1. Squared length: `xᵀx = 2² + 2² + 1² = 4 + 4 + 1 = 9`. (Sum of squares.)
2. Length: `ρ = √9 = 3`. (Positive square root.)
3. Sign: `x₁ = 2 ≥ 0`, so `s = +1`. (The rule in the lesson's display.)
4. Target scalar: `α = −sρ = −3`. (Opposite sign to x₁.)
5. First entry of v: `v₁ = x₁ + sρ = 2 + 3 = 5`. (An addition of two positive numbers.)
6. Other entries: `v₂ = x₂ = 2`, `v₃ = x₃ = 1`. So `v = (5, 2, 1)`.
7. `vᵀv = 5² + 2² + 1² = 25 + 4 + 1 = 30`.
8. `vᵀx = 5·2 + 2·2 + 1·1 = 10 + 4 + 1 = 15`.
9. Coefficient: `2(vᵀx)/(vᵀv) = 2·15/30 = 1`. (Exactly one copy of v is subtracted.)
10. `Hx = x − 1·v = (2 − 5, 2 − 2, 1 − 1) = (−3, 0, 0)`. (Vector subtraction.)

The result is `αe₁ = (−3, 0, 0)`: length 3, the same as x, and zeros below the first entry.

Now the full matrix, `H = I − (2/30) vvᵀ = I − (1/15) vvᵀ`:

11. `vvᵀ = [[25, 10, 5], [10, 4, 2], [5, 2, 1]]`. (Entry (i, j) is `v_i v_j`; for example entry (1, 2) is `5·2 = 10`.)
12. Divide by 15: `[[25/15, 10/15, 5/15], [10/15, 4/15, 2/15], [5/15, 2/15, 1/15]] = [[5/3, 2/3, 1/3], [2/3, 4/15, 2/15], [1/3, 2/15, 1/15]]`.
13. Subtract from the identity, entry by entry: diagonal entries `1 − 5/3 = −2/3`, `1 − 4/15 = 11/15`, `1 − 1/15 = 14/15`; off-diagonal entries change sign.

```text
H = [−2/3   −2/3    −1/3 ]
    [−2/3   11/15   −2/15]
    [−1/3   −2/15   14/15]
```

Check by a different route, the matrix times x, row by row:

14. Row 1: `(−2/3)·2 + (−2/3)·2 + (−1/3)·1 = −4/3 − 4/3 − 1/3 = −9/3 = −3`.
15. Row 2: `(−2/3)·2 + (11/15)·2 + (−2/15)·1 = −20/15 + 22/15 − 2/15 = 0`.
16. Row 3: `(−1/3)·2 + (−2/15)·2 + (14/15)·1 = −10/15 − 4/15 + 14/15 = 0`.

The matrix route gives `(−3, 0, 0)` too.

Why was the coefficient in step 9 exactly 1? That is the lesson's proof. In general symbols, with `α² = ρ²`:

1. `vᵀx = (x − αe₁)ᵀx = xᵀx − α e₁ᵀx`. (Distribute the dot product.)
2. `= ρ² − αx₁`. (`xᵀx = ρ²` by the definition of ρ; `e₁ᵀx = x₁` because `e₁` picks out the first coordinate.)
3. `vᵀv = (x − αe₁)ᵀ(x − αe₁) = xᵀx − 2α e₁ᵀx + α² e₁ᵀe₁`. (Expand the square.)
4. `= ρ² − 2αx₁ + α²`. (`e₁ᵀe₁ = 1`.)
5. `= ρ² − 2αx₁ + ρ² = 2(ρ² − αx₁)`. (**Hypothesis `α² = ρ²` used here.**)
6. So `vᵀv = 2 vᵀx`, and `2(vᵀx)/(vᵀv) = 1`. (**Hypothesis `v ≠ 0` used here:** it makes `vᵀv > 0`, so the division is allowed.)
7. `Hx = x − 1·v = x − (x − αe₁) = αe₁`. (Substitute the definition of v.)

With the numbers: `ρ² − αx₁ = 9 − (−3)(2) = 15 = vᵀx`, and `2·15 = 30 = vᵀv`. Steps 7 and 8 of the hand calculation agree with the general formulas.

**In Python, line by line.** Plain Python with fractions, the same numbers.

<!-- run:067-04 -->
```python
from fractions import Fraction as F

x = [F(2), F(2), F(1)]
rho_squared = sum(t * t for t in x)
rho = F(3)                               # the square root of 9, checked on the next line
assert rho * rho == rho_squared
alpha = -rho                             # x[0] is positive, so the target has the opposite sign

v = [x[0] - alpha, x[1], x[2]]           # v = x - alpha e1
v_dot_v = sum(t * t for t in v)
v_dot_x = sum(a * b for a, b in zip(v, x))
print("rho^2 =", rho_squared, " rho =", rho, " alpha =", alpha)
print("v =", [str(t) for t in v])
print("v . v =", v_dot_v, "  v . x =", v_dot_x, "  2(v.x)/(v.v) =", 2 * v_dot_x / v_dot_v)

H = [[F(int(i == j)) - 2 * v[i] * v[j] / v_dot_v for j in range(3)] for i in range(3)]
print("H =")
for row in H:
    print("   ", [str(t) for t in row])

Hx = [sum(H[i][j] * x[j] for j in range(3)) for i in range(3)]
print("Hx =", [str(t) for t in Hx])
HH = [[sum(H[i][k] * H[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
print("H H = I:", HH == [[F(int(i == j)) for j in range(3)] for i in range(3)])
print("H symmetric:", all(H[i][j] == H[j][i] for i in range(3) for j in range(3)))
```
<!-- out:067-04 -->
```text
rho^2 = 9  rho = 3  alpha = -3
v = ['5', '2', '1']
v . v = 30   v . x = 15   2(v.x)/(v.v) = 1
H =
    ['-2/3', '-2/3', '-1/3']
    ['-2/3', '11/15', '-2/15']
    ['-1/3', '-2/15', '14/15']
Hx = ['-3', '0', '0']
H H = I: True
H symmetric: True
```

Line by line:

- `rho_squared = sum(t * t for t in x)` holds 9. `rho = F(3)` is typed by hand because `Fraction` has no square root; the `assert` on the next line stops the program if `3·3` were not 9. An `assert` is a check that must be true for the program to continue.
- `alpha = -rho` holds −3.
- `v = [x[0] - alpha, x[1], x[2]]` holds `(5, 2, 1)`. Python indexes from zero, so `x[0]` is the mathematical x₁.
- `v_dot_v` holds 30 and `v_dot_x` holds 15; the printed ratio is 1, step 9.
- `H = [[F(int(i == j)) - 2 * v[i] * v[j] / v_dot_v for j in range(3)] for i in range(3)]` builds the matrix entry by entry. `int(i == j)` is 1 on the diagonal and 0 elsewhere, so `F(int(i == j))` is the identity's entry. The printed rows match the hand matrix.
- `Hx` is the matrix-vector product written as a sum over j; it prints `['-3', '0', '0']`.
- `HH` is the matrix product H times H, and the comparison with the identity prints `True`. With fractions the answer is exactly the identity, with no `2.2e-16`.

#### Idea 2: one function that handles every case

**Say it aloud.** Read "`s = +1` when `x₁ ≥ 0`, and `s = −1` when `x₁ < 0`" as "s is the sign of x one, with zero counted as positive". Read `v₁ = x₁ + sρ` as "v one equals x one plus s rho". By meaning: "push the first coordinate further away from zero by the length of x". Read `|v₁| = |x₁| + ρ` as "the magnitude of v one is the magnitude of x one plus rho".

**How to think about it.** A function for general use must answer for every input, so list the cases before writing code: (a) x₁ positive, (b) x₁ negative, (c) x₁ zero but x nonzero, (d) x equal to zero, (e) x already on the axis. In case (d), every reflector fixes zero; for example `diag(−1, 1, 1)·0 = 0`. This recipe gives no nonzero normal, so the function chooses the identity, called "no reflection" here. In every other case `|v₁| = |x₁| + ρ ≥ ρ > 0` in exact arithmetic, so division by `vᵀv` is defined. Floating-point code also needs scaling to keep its intermediates in range. Case (e) with the opposite-sign rule still reflects (it flips the axis); that is allowed.

**In Python, line by line.** Plain Python floats first, then NumPy.

<!-- run:067-05 -->
```python
import math
import numpy as np

def reflector(x):
    """Return (v, alpha) with H = I - 2 v v^T/(v^T v) and H x = alpha e1.
    For x = 0 return (None, 0.0): no reflection is needed."""
    rho = math.sqrt(sum(t * t for t in x))
    if rho == 0.0:
        return None, 0.0
    s = 1.0 if x[0] >= 0 else -1.0
    alpha = -s * rho
    v = list(x)
    v[0] = x[0] + s * rho                 # adds two numbers of the same sign
    return v, alpha

def apply(v, z):
    """H z = z - 2 v (v.z)/(v.v), without forming H."""
    if v is None:
        return list(z)
    c = 2.0 * sum(a * b for a, b in zip(v, z)) / sum(a * a for a in v)
    return [zi - c * vi for zi, vi in zip(z, v)]

for x in [[2.0, 2.0, 1.0], [-2.0, 2.0, 1.0], [0.0, 3.0, 4.0], [0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]:
    v, alpha = reflector(x)
    print("x =", x, " v =", v, " alpha =", alpha, " Hx =", apply(v, x))

# The same construction in NumPy, on a random 6-vector.
rng = np.random.default_rng(0)
x = rng.standard_normal(6)
s = 1.0 if x[0] >= 0 else -1.0
v = x.copy()
v[0] += s * np.linalg.norm(x)
Hx = x - 2.0 * v * (v @ x) / (v @ v)
print("NumPy: first entry", round(float(Hx[0]), 12), " -s*norm", round(float(-s * np.linalg.norm(x)), 12))
print("NumPy: largest |entry| below the first:", float(np.max(np.abs(Hx[1:]))) < 1e-15)
```
<!-- out:067-05 -->
```text
x = [2.0, 2.0, 1.0]  v = [5.0, 2.0, 1.0]  alpha = -3.0  Hx = [-3.0, 0.0, 0.0]
x = [-2.0, 2.0, 1.0]  v = [-5.0, 2.0, 1.0]  alpha = 3.0  Hx = [3.0, 0.0, 0.0]
x = [0.0, 3.0, 4.0]  v = [5.0, 3.0, 4.0]  alpha = -5.0  Hx = [-5.0, 0.0, 0.0]
x = [0.0, 0.0, 0.0]  v = None  alpha = 0.0  Hx = [0.0, 0.0, 0.0]
x = [5.0, 0.0, 0.0]  v = [10.0, 0.0, 0.0]  alpha = -5.0  Hx = [-5.0, 0.0, 0.0]
NumPy: first entry -0.933861686899  -s*norm -0.933861686899
NumPy: largest |entry| below the first: True
```

Line by line:

- `def reflector(x):` defines a function that returns two things: the direction v and the target scalar alpha. The text in triple quotes is its documentation.
- `rho = math.sqrt(sum(t * t for t in x))` is the two-norm. (The section "Scaling is part of the algorithm's contract" shows when this line is not safe.)
- `if rho == 0.0: return None, 0.0` handles case (d) on these inputs. It tests the computed norm: squaring tiny nonzero entries can also produce zero by underflow. `None` is Python's "no value"; here it means "no reflection".
- `s = 1.0 if x[0] >= 0 else -1.0` is the sign rule; this is a conditional expression, read "one if x zero is at least zero, else minus one".
- `v = list(x)` copies x so that the caller's list is not changed (lesson 033: assignment alone would make a second name for the same list).
- `v[0] = x[0] + s * rho` changes only the first entry.
- `def apply(v, z):` applies the reflection to any vector z with one dot product `v·z`, one dot product `v·v`, and one scaled subtraction. If `v is None` it returns a copy of z: the identity map.
- The loop prints the five cases. For `(2, 2, 1)`: `v = (5, 2, 1)`, `alpha = −3`, `Hx = (−3, 0, 0)`, the hand result. For `(−2, 2, 1)`: `s = −1`, `v = (−5, 2, 1)`, `alpha = +3`. For `(0, 3, 4)`: the first entry is zero but the vector is not, `v = (5, 3, 4)`. For `(0, 0, 0)`: `None`. For `(5, 0, 0)`: already on the axis; the opposite-sign rule gives `v = (10, 0, 0)` and flips it to `(−5, 0, 0)`.
- The NumPy part builds the same thing for a random 6-vector. `rng = np.random.default_rng(0)` makes a random generator with the fixed seed 0, so the numbers are the same on every run. `v = x.copy()` is an owned copy (lesson 064). `v[0] += s * np.linalg.norm(x)` adds in place. `Hx = x - 2.0 * v * (v @ x) / (v @ v)` is the reflection in one line. The output shows the first entry equal to `−s‖x‖₂` to 12 printed digits and every other entry below `1e-15` in magnitude: zero up to rounding.

**Common mistake.** Choosing the target that equals x, then dividing by `vᵀv = 0`. For `x = (5, 0)` the same-sign target is `α = +5` and `v = (0, 0)`:

<!-- run:067-06 -->
```python
from fractions import Fraction as F

x = [F(5), F(0)]
for alpha in [F(5), F(-5)]:
    v = [x[0] - alpha, x[1]]
    try:
        c = 2 * sum(a * b for a, b in zip(v, x)) / sum(a * a for a in v)
        Hx = [xi - c * vi for xi, vi in zip(x, v)]
        print("alpha =", alpha, " v =", [str(t) for t in v], " Hx =", [str(t) for t in Hx])
    except ZeroDivisionError as e:
        print("alpha =", alpha, " v =", [str(t) for t in v], " ->", type(e).__name__ + ":", e)
```
<!-- out:067-06 -->
```text
alpha = 5  v = ['0', '0']  -> ZeroDivisionError: Fraction(1, 0)
alpha = -5  v = ['10', '0']  Hx = ['-5', '0']
```

The first line shows the failure: `ZeroDivisionError: Fraction(1, 0)`. (The text after the colon is the message Python's `fractions` module produces when a division asks for the fraction 1/0.) With floats the same code would compute `0.0/0.0`, which in plain Python also raises `ZeroDivisionError`, and in NumPy returns `nan` with a warning. How to notice: `v = [0, 0]` printed before the error. The repair: either use the identity when x already equals the target, or use the opposite-sign rule, for which v is never zero when x is nonzero (second line: `v = (10, 0)`, `Hx = (−5, 0)`).

**Why a researcher cares.** Every QR factorization that a library computes for you is a sequence of exactly this move. NumPy's documentation for `numpy.linalg.qr` says: "This is an interface to the LAPACK routines `dgeqrf`, `zgeqrf`, `dorgqr`, and `zungqr`", and the LAPACK routine `dgeqrf` documents its result as a product of "elementary reflectors" `H(i) = I − tau * v * v**T` (sources 1 and 7 in the Sources section). So when the main tutorial calls `np.linalg.qr` to get an orthonormal basis of a head's subspace ([Chapter 17, section 17.7](../../../tutorial/17_linear_algebra_deeper.md), and the call `torch.linalg.qr` at line 264 of [code/11_linear_algebra_lora.py](../../../code/11_linear_algebra_lora.py)), the work done underneath is the ten steps you did by hand above, once per column.

## Why the other sign can erase a useful coordinate

For x=(1,t), t small and nonzero, ρ=√(1+t²). Choosing the same-sign target +ρ makes

```text
v₁=1−√(1+t²)=−t²/(1+√(1+t²)),     v₂=t.
```

The rationalized expression is exact: multiply numerator and denominator by `1+√(1+t²)`. The magnitude of v₁ is about t²/2, although both terms in the direct subtraction are near one. If a binary64 norm rounds to one, computing `1−ρ̂` yields zero and loses that first coordinate. Choosing α=−ρ instead makes v₁ about two and retains its scale.

Cancellation does not imply that subtraction itself has a large relative rounding error when its operands are exact representable numbers. It reveals preceding operand errors or lost low-order information in a tiny difference, as lesson 063 explained. Here the computed norm is the rounded operand.

With t=2⁻³⁰, t²=2⁻⁶⁰ and the exact same-sign v₁ is about −2⁻⁶¹. The spacing near one is of order 2⁻⁵², so the increment of ρ above one is far below a rounding half-gap. Direct computation can lose v₁. The opposite-sign coordinate is about two. This demonstrates a specific numerical mechanism without claiming that every same-sign reflection has a large final error: the missing tail can itself be tiny relative to x.

### Step by step: what goes wrong with the other sign

The two signs are equally correct on paper. This section shows, with one family of vectors, how one of them loses information in floating point.

**Say it aloud.** Read `v₁ = 1 − √(1 + t²)` as "v one equals one minus the square root of one plus t squared". By meaning: "the difference between two numbers that are almost equal when t is small". Read `v₁ = −t²/(1 + √(1 + t²))` as "v one equals minus t squared over the quantity one plus the square root of one plus t squared". By meaning: "the same number, written with no subtraction of nearby values". The word for the first form's danger is **cancellation**: when two nearly equal numbers are subtracted, their leading digits cancel and only their uncertain trailing digits remain (lesson 063). Do not say "subtraction is inaccurate". For positive floats x and y with `y/2 ≤ x ≤ 2y`, subtraction is exact provided the result does not underflow (Sterbenz’s lemma, source 13). This is a sufficient condition, not a necessary one. Here the stored operands `1.0` and `rho` satisfy it; equal operands also subtract to zero exactly. The damage was done earlier, when the norm `√(1 + t²)` was rounded.

**How to think about it.**

1. *How big is the true answer?* For small t, `√(1 + t²) ≈ 1 + t²/2`, so `v₁ ≈ −t²/2`: tiny, and negative.
2. *How big are the numbers being subtracted?* Both about 1.
3. *How precisely is each stored?* The operand `1.0` is exact in binary64. The computed norm `rho` carries the rounding error. Half the spacing just above 1 is about `1.1e-16`: a useful error scale for a correctly rounded norm. The `math.hypot` call below has a documented error under one full spacing, not a universal half-spacing guarantee (source 9).
4. *What relative-error scale does that suggest?* About `1.1e-16` divided by `t²/2`; this is an estimate, not a guaranteed error. At `t = 1e-4` that is about `2e-8`. At `t = 1e-8` the magnitude of the true difference is about `5e-17`, below that scale; the computation below returns zero.
5. *What is the alternative?* Either rewrite the formula (rationalize), or choose the other target so that the first coordinate is `1 + √(1 + t²) ≈ 2`, a sum.
6. *What is it not saying?* It is not saying the final QR answer must be bad. The lesson is careful: the lost tail "can itself be tiny relative to x". The second snippet below measures what the loss does.

**By hand, every step.** The rationalization, one move per line.

1. Start: `v₁ = 1 − √(1 + t²)`.
2. Multiply by 1 written as `(1 + √(1 + t²))/(1 + √(1 + t²))`. (Allowed: the denominator is at least 2, never zero.)
3. Numerator: `(1 − √(1 + t²))(1 + √(1 + t²)) = 1² − (√(1 + t²))²`. (Difference of squares: `(a − b)(a + b) = a² − b²`.)
4. `= 1 − (1 + t²) = −t²`. (Squaring a square root of a nonnegative number returns the number.)
5. So `v₁ = −t²/(1 + √(1 + t²))`. (Exact identity, true for every real t.)

Check with a number that needs no rounding: `t = 3/4`. Then `1 + t² = 25/16`, `√(25/16) = 5/4`, so the first form gives `1 − 5/4 = −1/4`. The second form gives `−(9/16)/(1 + 5/4) = −(9/16)/(9/4) = −(9/16)(4/9) = −1/4`. Equal.

For `t = 2⁻³⁰` (the lesson's number): `t² = 2⁻⁶⁰`. The exact `√(1 + 2⁻⁶⁰)` lies between 1 and `1 + 2⁻⁶¹`. The floats nearest to 1 are 1 itself and `1 + 2⁻⁵²`. The exact value is far closer to 1, so the stored square root is exactly 1.0, and `1.0 − 1.0 = 0.0`. The true `v₁`, about `−2⁻⁶¹`, is gone.

**In Python, line by line.** Plain Python. The reference value uses the `decimal` module with 60 significant digits, so that it can serve as "the truth" for a 16-digit computation.

<!-- run:067-07 -->
```python
from decimal import Decimal, getcontext
import math

getcontext().prec = 60                    # 60 significant decimal digits for the reference

print("   t      direct 1 - rho     rationalized      reference (60 digits)  rel.err direct  rel.err rationalized")
for k in range(1, 10):
    t = 10.0 ** -k
    rho = math.hypot(1.0, t)
    direct = 1.0 - rho                            # subtracts two nearby numbers
    rationalized = -(t * t) / (1.0 + rho)         # no subtraction of nearby numbers
    td = Decimal(t)                               # the stored float t, exactly
    reference = Decimal(1) - (Decimal(1) + td * td).sqrt()
    err_direct = abs((Decimal(direct) - reference) / reference)
    err_rational = abs((Decimal(rationalized) - reference) / reference)
    print(f"1e-{k}   {direct: .6e}   {rationalized: .6e}   {float(reference): .6e}"
          f"         {float(err_direct):.1e}        {float(err_rational):.1e}")

print("spacing of floats just above 1:", math.ulp(1.0))
print("half of that spacing          :", math.ulp(1.0) / 2)
```
<!-- out:067-07 -->
```text
   t      direct 1 - rho     rationalized      reference (60 digits)  rel.err direct  rel.err rationalized
1e-1   -4.987562e-03   -4.987562e-03   -4.987562e-03         1.6e-14        4.1e-17
1e-2   -4.999875e-05   -4.999875e-05   -4.999875e-05         2.0e-12        7.1e-17
1e-3   -4.999999e-07   -4.999999e-07   -4.999999e-07         1.2e-10        2.1e-16
1e-4   -5.000000e-09   -5.000000e-09   -5.000000e-09         3.6e-09        1.3e-16
1e-5   -5.000000e-11   -5.000000e-11   -5.000000e-11         8.3e-08        1.9e-17
1e-6   -5.000445e-13   -5.000000e-13   -5.000000e-13         8.9e-05        5.8e-17
1e-7   -5.107026e-15   -5.000000e-15   -5.000000e-15         2.1e-02        2.5e-16
1e-8    0.000000e+00   -5.000000e-17   -5.000000e-17         1.0e+00        8.6e-17
1e-9    0.000000e+00   -5.000000e-19   -5.000000e-19         1.0e+00        5.3e-17
spacing of floats just above 1: 2.220446049250313e-16
half of that spacing          : 1.1102230246251565e-16
```

Line by line:

- `from decimal import Decimal, getcontext` loads Python's arbitrary-precision decimal type. `getcontext().prec = 60` sets its working precision to 60 significant digits.
- `t = 10.0 ** -k` is the float nearest to 10⁻ᵏ.
- `rho = math.hypot(1.0, t)` is the length of `(1, t)`. Python's documentation says of `math.hypot`: "Return the Euclidean norm, `sqrt(sum(x**2 for x in coordinates))`" (source 9).
- `direct = 1.0 - rho` is the same-sign first coordinate, computed by the subtraction.
- `rationalized = -(t * t) / (1.0 + rho)` is the rewritten form.
- `td = Decimal(t)` converts the stored float to a decimal exactly; `reference` is `1 − √(1 + t²)` with 60 digits.
- The two error columns are relative errors against the reference.

Read the output column by column. The direct column loses digits steadily: relative error `1.6e-14` at `t = 0.1`, `3.6e-09` at `t = 1e-4`, `2.1e-02` at `t = 1e-7`, and at `t = 1e-8` the computed value is `0.0`, relative error 1: every digit lost. The rationalized column stays near `1e-16` in every row. The estimate in step 4 above for `t = 1e-4` was about `2e-8`. It estimates the effect of a half-spacing norm error; the measured `3.6e-09` is smaller. It is not a certified upper limit for `math.hypot`, whose documented maximum error is under one ULP, meaning one spacing at the result (source 9). The last two lines print the spacing of floats above 1, `2.22e-16`, and half of it.

**Picture.** Look at the red circles first: they climb from the bottom left to the top right as t shrinks (the horizontal axis is reversed, so smaller t is to the right). Both axes are logarithmic. The red line reaches the top dotted line, relative error 1, near `t = 1e-8`. The blue squares, joined by a dashed line, stay beside the lower dotted line, the unit roundoff `u ≈ 1.1e-16`. Markers and line styles differ, so the two curves can be told apart without colour. Conclude that the two formulas are the same function of t on paper and very different programs.

![Log-log plot of the relative error of the computed v1 against t: the direct subtraction rises from 1e-14 to 1 as t shrinks to 1e-8, the rationalized formula stays near 1e-16](../../figures/067_cancellation.png)

Now measure what the lost coordinate does to the reflection itself.

<!-- run:067-08 -->
```python
import math

def apply(v, z):
    c = 2.0 * sum(a * b for a, b in zip(v, z)) / sum(a * a for a in v)
    return [zi - c * vi for zi, vi in zip(z, v)]

t = 2.0 ** -30
x = [1.0, t]
rho = math.hypot(1.0, t)

v_same = [x[0] - rho, x[1]]              # target +rho: the subtraction cancels
v_opposite = [x[0] + rho, x[1]]          # target -rho: an addition

print("v (same sign)    =", v_same)
print("v (opposite sign)=", v_opposite)
print("Hx (same sign)    =", apply(v_same, x), "   wanted", [rho, 0.0])
print("Hx (opposite sign)=", apply(v_opposite, x), "   wanted", [-rho, 0.0])
print("entry that should be zero, same sign    :", abs(apply(v_same, x)[1]))
print("entry that should be zero, opposite sign:", abs(apply(v_opposite, x)[1]))
print("unit roundoff u = 2^-53 =", 2.0 ** -53)
```
<!-- out:067-08 -->
```text
v (same sign)    = [0.0, 9.313225746154785e-10]
v (opposite sign)= [2.0, 9.313225746154785e-10]
Hx (same sign)    = [1.0, -9.313225746154785e-10]    wanted [1.0, 0.0]
Hx (opposite sign)= [-1.0, 0.0]    wanted [-1.0, 0.0]
entry that should be zero, same sign    : 9.313225746154785e-10
entry that should be zero, opposite sign: 0.0
unit roundoff u = 2^-53 = 1.1102230246251565e-16
```

Line by line:

- `v_same = [x[0] - rho, x[1]]` is the same-sign direction: its first entry prints as `0.0`.
- `v_opposite = [x[0] + rho, x[1]]` is the opposite-sign direction: first entry `2.0`.
- `apply(v_same, x)` returns `[1.0, −9.313225746154785e-10]`. The second entry was supposed to become zero. It is `−t`: the "mirror" built from `v = (0, t)` flips the second coordinate and nothing else.
- `apply(v_opposite, x)` returns `[−1.0, 0.0]`: the entry that should be zero is exactly zero.

The entry left behind, `9.3e-10`, is about eight million times the unit roundoff `1.1e-16`. Is that a large error? Relative to x, whose length is 1, it is small in everyday terms and large in floating-point terms: the opposite-sign reflector, run on the same input in the same arithmetic, left exactly `0.0` in that position. This is the precise sense of the lesson's caution. The same-sign choice did not produce nonsense. It produced a mirror that misses its target by `9.3e-10` where the other choice misses by nothing measurable.

**Common mistake.** Reading `direct == 0.0` as "the exact coordinate is zero". The first snippet’s high-precision reference column gives approximately `−5.0e-17` at `t = 1e-8`, not zero. A computed zero reports what the floating-point evaluation returned. It is evidence about the program. It is not a statement about the real numbers. The repair when you need the small quantity: compute it by a formula that does not cancel, as in the rationalized column.

**Why a researcher cares.** The same pattern (a small quantity obtained as the difference of two large, nearly equal ones) appears whenever a statistic is coded the way the algebra suggests. The main tutorial's [Chapter 40, section 40.2](../../../tutorial/40_numerics_and_mixed_precision.md), under "Catastrophic cancellation and stable reformulations", computes a variance as "mean of squares minus square of the mean" in 32-bit floats for the data `[10000, 10001, 10002]`: both terms round to `100020000.0` and the difference is zero, while the true variance is about 0.667. That is this section's `1.0 − 1.0 = 0.0` with different numbers, and the repair there is the same kind of repair as here: rearrange the formula so that the subtraction happens before the precision is lost. When a training log shows a quantity that is "exactly zero" where the mathematics says "small and nonzero", ask this section's first question: was it computed as a difference of nearly equal numbers?

## Worked example: reflect (3,4) exactly

Let x=(3,4), ρ=5, α=−5, and v=(8,4). Since `vᵀv=80`,

```text
H = I − vvᵀ/40
  = [−3/5  −4/5]
    [−4/5   3/5].
```

Multiplying gives Hx=(−5,0). The first column has squared length 9/25+16/25=1, the second has the same length, and their dot product is 12/25−12/25=0. Thus this direct calculation independently checks HᵀH=I. The input and output both have length five.

The normal direction is w=(2,1)/√5; H sends it to −w. A perpendicular direction (1,−2) is fixed. For example, H(1,−2)=(1,−2), while H(2,1)=(−2,−1). These checks distinguish reflecting across a line from simply negating every coordinate.

Predict all six exact results before execution. This block uses rational arithmetic, so it checks the reflector algebra without a tolerance policy.

```python
from fractions import Fraction as F

h = [[F(-3, 5), F(-4, 5)], [F(-4, 5), F(3, 5)]]
def apply(matrix, vector):
    return [sum(a*b for a, b in zip(row, vector)) for row in matrix]
def strings(vector):
    return [str(x) for x in vector]

print("Hx", strings(apply(h, [F(3), F(4)])))
print("fixed", strings(apply(h, [F(1), F(-2)])))
print("flipped", strings(apply(h, [F(2), F(1)])))
print("H twice", strings(apply(h, apply(h, [F(3), F(4)]))))
print("squared length", sum(x*x for x in apply(h, [F(3), F(4)])))
print("column dot", sum(h[i][0]*h[i][1] for i in range(2)))
```

Expected output:

```text
Hx ['-5', '0']
fixed ['1', '-2']
flipped ['-2', '-1']
H twice ['3', '4']
squared length 25
column dot 0
```

### Step by step: the worked example, every entry

**Say it aloud.** Read "`x = (3, 4)`, `ρ = 5`, `α = −5`, `v = (8, 4)`" as "x is three four; its length rho is five; the target scalar alpha is minus five; the mirror's normal v is eight four". Read `H = I − vvᵀ/40` as "H equals the identity minus v v transpose over forty". The 40 is `vᵀv/2 = 80/2`.

**How to think about it.** Ask the same questions as before, with these numbers. What is the target? `(−5, 0)`, because `x₁ = 3 ≥ 0` selects the opposite sign. What is the normal? The arrow from the target to x: `(3 − (−5), 4 − 0) = (8, 4)`. Which vectors should H leave alone? Those perpendicular to `(8, 4)`, for example `(1, −2)` because `8·1 + 4·(−2) = 0`. Which vector should H reverse? The normal itself, or any multiple such as `(2, 1)`. The lesson's six printed results are these predictions.

**By hand, every step.**

1. `ρ² = 3² + 4² = 9 + 16 = 25`, so `ρ = 5`.
2. `x₁ = 3 ≥ 0`, so `s = +1` and `α = −5`.
3. `v = (3 + 5, 4) = (8, 4)`.
4. `vᵀv = 64 + 16 = 80`, so `2/(vᵀv) = 2/80 = 1/40`.
5. `vvᵀ = [[64, 32], [32, 16]]`.
6. `vvᵀ/40 = [[64/40, 32/40], [32/40, 16/40]] = [[8/5, 4/5], [4/5, 2/5]]`. (Reduce each fraction: `64/40 = 8/5`, `32/40 = 4/5`, `16/40 = 2/5`.)
7. `H = [[1 − 8/5, −4/5], [−4/5, 1 − 2/5]] = [[−3/5, −4/5], [−4/5, 3/5]]`.
8. `Hx`: row 1 gives `(−3/5)·3 + (−4/5)·4 = −9/5 − 16/5 = −25/5 = −5`; row 2 gives `(−4/5)·3 + (3/5)·4 = −12/5 + 12/5 = 0`. So `Hx = (−5, 0)`.
9. `H(1, −2)`: row 1 gives `−3/5 + 8/5 = 5/5 = 1`; row 2 gives `−4/5 − 6/5 = −10/5 = −2`. Fixed.
10. `H(2, 1)`: row 1 gives `−6/5 − 4/5 = −2`; row 2 gives `−8/5 + 3/5 = −1`. Reversed.

Check by a different route: the cheap formula `Hx = x − (2(vᵀx)/(vᵀv))v`. `vᵀx = 24 + 16 = 40`, coefficient `2·40/80 = 1`, `Hx = (3, 4) − (8, 4) = (−5, 0)`. The same.

**Picture.** Two panels, one per sign. In each, the blue arrow is `x = (3, 4)`, the red arrow is the target on the first axis, the green arrow is `v = x − αe₁` drawn from the target to x, and the dashed line is the mirror, perpendicular to the green arrow. Look at the left panel first: the target is `(−5, 0)` and the green arrow is long, `(8, 4)`. In the right panel the target is `(5, 0)` and the green arrow is short, `(−2, 4)`. The panel titles show the arithmetic of the first entry: `3 − (−5) = 8` on the left, an addition of magnitudes; `3 − 5 = −2` on the right, a subtraction. Conclude that both mirrors are valid, and that the right-hand one is the one whose first entry shrinks toward zero when x is already close to the positive axis.

![Two panels showing x equal to (3, 4) reflected to (−5, 0) by the mirror with normal (8, 4), and to (5, 0) by the mirror with normal (−2, 4)](../../figures/067_two_targets.png)

**In Python, line by line.** The lesson's own block uses fractions. Here is the same example in NumPy floats, printed with 17 significant digits so that the rounding is visible.

<!-- run:067-09 -->
```python
import numpy as np

x = np.array([3.0, 4.0])
rho = np.linalg.norm(x)
alpha = -rho                               # x[0] > 0, so the target is -rho
v = x.copy()
v[0] = x[0] - alpha                        # 3 - (-5) = 8
H = np.eye(2) - 2.0 * np.outer(v, v) / (v @ v)

np.set_printoptions(precision=17, suppress=False)
print("rho =", rho, " alpha =", alpha, " v =", v, " v.v =", v @ v)
print("H =")
print(H)
print("H @ x =", H @ x)
print("H @ (1,-2) =", H @ np.array([1.0, -2.0]))
print("H @ (2, 1) =", H @ np.array([2.0, 1.0]))
print("H.T @ H - I =")
print(H.T @ H - np.eye(2))
print("stored -0.6 equals -3/5 exactly?", (-0.6).as_integer_ratio() == (-3, 5))
```
<!-- out:067-09 -->
```text
rho = 5.0  alpha = -5.0  v = [8. 4.]  v.v = 80.0
H =
[[-0.6000000000000001 -0.8               ]
 [-0.8                 0.6               ]]
H @ x = [-5.000000000000000e+00 -2.220446049250313e-16]
H @ (1,-2) = [ 1. -2.]
H @ (2, 1) = [-2. -1.]
H.T @ H - I =
[[2.220446049250313e-16 8.437694987151190e-17]
 [8.437694987151190e-17 0.000000000000000e+00]]
stored -0.6 equals -3/5 exactly? False
```

Line by line:

- `rho = np.linalg.norm(x)` is `5.0` exactly, because 25 has an exact square root.
- `v[0] = x[0] - alpha` is `3 − (−5) = 8`.
- `H = np.eye(2) - 2.0 * np.outer(v, v) / (v @ v)` is the matrix. With 17 digits printed, the (1, 1) entry is `−0.6000000000000001`, not `−0.6`. The fraction 3/5 has no exact binary representation, and `1 − 1.6` rounds differently from the literal `−0.6`.
- `H @ x` prints `[−5.0, −2.2e-16]`: the entry that is exactly zero on paper is one rounding unit away from zero.
- `H.T @ H - I` has entries of size `1e-16`: H is orthogonal up to rounding, not exactly.
- The last line asks whether the stored float `−0.6` is the fraction −3/5. `(-0.6).as_integer_ratio()` returns the exact numerator and denominator of the stored float; they are not `(−3, 5)`, so the answer is `False`.

**Common mistake.** Comparing float results with `==` and concluding the code is wrong. `H @ x == [-5, 0]` is false in the second entry here, although the computation is as accurate as float64 allows. How to notice: the difference is near `1e-16` times the size of the numbers. The repair: compare with a tolerance that you state (`abs(difference) <= 1e-12`), or do the check in fractions as the lesson's block does.

## QR applies reflections in a controlled order

Let A be m-by-n, m≥n. At step k, use coordinates k through m of column k of the current transformed matrix; coordinates before k are already triangular. Here k is one-based in the mathematics. Construct a reflector of active dimension m−k+1, then embed it in an m-by-m matrix `H_k=diag(I_(k−1),H_active)`. Left multiplication changes only rows k through m.

The embedded reflection zeros entries strictly below position (k,k). It preserves every earlier column's zeros: in an earlier column, its entire active suffix is zero, and a linear map sends zero to zero. This proves the triangular structure by induction. A zero active vector can use H_k=I; its column already has the needed zeros. No independence assumption is required just to carry out these exact transformations.

After n steps, write

```text
B=H_n⋯H₂H₁A = [R]
                    [0],
Q_f=H₁H₂⋯H_n.
```

R has n rows and n columns and is upper triangular. The lower block has m−n rows. Because each reflector is symmetric, `Q_fᵀ=H_n⋯H₁`; the inverse of a product reverses its order. Hence `A=Q_f B`. Products of orthogonal matrices are orthogonal, because `(UV)ᵀ(UV)=Vᵀ(UᵀU)V=I`.

Take the first n columns of Q_f as Q and the remaining columns as Q_⊥. Then

```text
A=QR,     QᵀQ=I_n,     QᵀQ_⊥=0,
Q_f=[Q Q_⊥],     QQᵀ+Q_⊥Q_⊥ᵀ=I_m.
```

This is **thin QR**, also called reduced QR. Q spans the column space when A has full column rank. If columns are dependent, Q may include extra directions because R has zero diagonal entries; then col(A) can be a proper subspace of col(Q). Claiming QQᵀ is the projection onto col(A) in that case would be incorrect.

When A has independent columns, R is invertible: `Aθ=0` iff `QRθ=0` iff `Rθ=0`, since multiplication by Qᵀ removes Q. Thus R has a trivial nullspace. An upper triangular square matrix is invertible exactly when all its diagonal entries are nonzero; solving backward from its last row establishes this criterion. Our sign convention can make diagonal entries negative. QR does not require a positive diagonal; changing corresponding signs of a Q column and an R row preserves A.

For a wide m-by-n matrix, m<n, only k=min(m,n)=m active steps exist. The resulting thin factors have Q of shape m-by-m and R of shape m-by-n, upper trapezoidal rather than square. There cannot be n independent columns in ℝᵐ. The full-column-rank least-squares derivation below therefore does not apply to a wide input.

### Step by step: a full QR factorization, one reflection at a time

This section turns one move (send a vector to the first axis) into a factorization of a whole matrix. The example is small enough to do completely by hand: three rows, two columns, and every number a fraction.

```text
A = [2  −4]
    [2   1]
    [1   3]
```

#### Idea 1: what "step k" works on

**Say it aloud.** Read `A = QR` as "A equals Q R". By meaning: "A is an orthonormal change of coordinates Q applied to a triangular matrix R". Read `H_k = diag(I_(k−1), H_active)` as "H sub k is the block-diagonal matrix with an identity of size k minus one, then the active reflector". By meaning: "H k leaves the first k minus one rows alone and reflects the rest". Read `B = H_n⋯H₂H₁A` as "B equals H n, and so on, H two H one A". The matrix nearest to A acts first: H₁, then H₂. Read `Q_f = H₁H₂⋯H_n` as "Q full equals H one H two up to H n": the same matrices in the opposite order.

**How to think about it.**

1. *What kind of object is each thing?* A is m-by-n (here 3-by-2). Each `H_k` is m-by-m (3-by-3). B is m-by-n with R (n-by-n, here 2-by-2) on top and zeros below. `Q_f` is m-by-m. The thin Q is the first n columns of `Q_f`, m-by-n.
2. *What does step k look at?* One column, and only its lower part: entries k through m of column k of the current matrix. That lower part is the "active vector". Step k sends it to the first axis of its own smaller space.
3. *What does step k change?* Rows k through m, in every column from k onward. Rows 1 through k−1 are finished and are not touched.
4. *Why do old zeros survive?* In an earlier column, rows k through m already hold zeros. A linear map sends the zero vector to the zero vector. So the reflection cannot disturb them.
5. *What would break it?* Nothing in exact arithmetic: a zero active vector means "skip this step". Dependent columns do not stop the factorization; they make a zero on R's diagonal.
6. *What is it not saying?* It is not saying Q is unique. Flipping the sign of a column of Q and of the matching row of R gives another valid factorization. That is why this lesson's R has negative diagonal entries and lesson 027's Gram–Schmidt R had positive ones.

**By hand, every step.** Two reflections.

*Reflection 1 (k = 1).* The active vector is all of column 1: `x = (2, 2, 1)`. This is the vector of the earlier hand calculation, so `v₁ = (5, 2, 1)`, `v₁ᵀv₁ = 30`, and `H₁x = (−3, 0, 0)`.

1. Apply H₁ to column 2, `a = (−4, 1, 3)`, with the cheap formula. `v₁ᵀa = 5·(−4) + 2·1 + 1·3 = −20 + 2 + 3 = −15`.
2. Coefficient: `2(v₁ᵀa)/(v₁ᵀv₁) = 2·(−15)/30 = −1`.
3. `H₁a = a − (−1)v₁ = a + v₁ = (−4 + 5, 1 + 2, 3 + 1) = (1, 3, 4)`.
4. Collect the two columns:

```text
H₁A = [−3  1]
      [ 0  3]
      [ 0  4]
```

Check: a reflection preserves each column's length. Column 2 before: `16 + 1 + 9 = 26`. After: `1 + 9 + 16 = 26`. Equal. It also preserves the dot product of the two columns. Before: `2·(−4) + 2·1 + 1·3 = −3`. After: `(−3)·1 + 0 + 0 = −3`. Equal.

*Reflection 2 (k = 2).* The active vector is column 2, rows 2 and 3: `x = (3, 4)`. This is the lesson's worked example: `ρ = 5`, `α = −5`, `v₂ = (8, 4)`, and the 2-by-2 active reflector is `[[−3/5, −4/5], [−4/5, 3/5]]`.

5. Embed it: H₂ is the 3-by-3 matrix with a 1 in the top-left corner and the active reflector in the lower-right block.

```text
H₂ = [1    0     0  ]
     [0  −3/5  −4/5 ]
     [0  −4/5   3/5 ]
```

6. Apply H₂ to `H₁A`. Row 1 is unchanged: `(−3, 1)`. In column 1, rows 2 and 3 hold `(0, 0)`, and the reflector sends `(0, 0)` to `(0, 0)`. In column 2, rows 2 and 3 hold `(3, 4)`, which the reflector sends to `(−5, 0)`.

```text
H₂H₁A = [−3   1]        R = [−3   1]
        [ 0  −5]            [ 0  −5]
        [ 0   0]
```

7. Build `Q_f = H₁H₂`. Multiply H₁ (from the earlier section) by H₂. Column 1 of the product is column 1 of H₁, because the first column of H₂ is `e₁`: `(−2/3, −2/3, −1/3)`. Column 2 is `−3/5` times column 2 of H₁ plus `−4/5` times column 3 of H₁:
   - row 1: `(−3/5)(−2/3) + (−4/5)(−1/3) = 6/15 + 4/15 = 10/15 = 2/3`;
   - row 2: `(−3/5)(11/15) + (−4/5)(−2/15) = −33/75 + 8/75 = −25/75 = −1/3`;
   - row 3: `(−3/5)(−2/15) + (−4/5)(14/15) = 6/75 − 56/75 = −50/75 = −2/3`.

   Column 3 is `−4/5` times column 2 of H₁ plus `3/5` times column 3 of H₁:
   - row 1: `(−4/5)(−2/3) + (3/5)(−1/3) = 8/15 − 3/15 = 5/15 = 1/3`;
   - row 2: `(−4/5)(11/15) + (3/5)(−2/15) = −44/75 − 6/75 = −50/75 = −2/3`;
   - row 3: `(−4/5)(−2/15) + (3/5)(14/15) = 8/75 + 42/75 = 50/75 = 2/3`.

```text
Q_f = [−2/3   2/3   1/3]      Q = first two columns,   Q_⊥ = last column = (1/3, −2/3, 2/3)
      [−2/3  −1/3  −2/3]
      [−1/3  −2/3   2/3]
```

Check by a different route, multiply Q by R and compare with A:

8. Column 1 of QR is `−3` times column 1 of Q: `−3·(−2/3, −2/3, −1/3) = (2, 2, 1)`. That is column 1 of A.
9. Column 2 of QR is `1` times column 1 of Q plus `−5` times column 2 of Q: `(−2/3, −2/3, −1/3) + (−10/3, 5/3, 10/3) = (−12/3, 3/3, 9/3) = (−4, 1, 3)`. That is column 2 of A.
10. Orthonormal columns: column 1 has squared length `4/9 + 4/9 + 1/9 = 1`; column 2 has `4/9 + 1/9 + 4/9 = 1`; their dot product is `−4/9 + 2/9 + 2/9 = 0`.

Where the order comes from. The triangular matrix is `B = H₂H₁A`. Multiply both sides on the left by H₂: `H₂B = H₂H₂H₁A = H₁A`, because `H₂H₂ = I`. Multiply by H₁: `H₁H₂B = H₁H₁A = A`. So `A = (H₁H₂)B`. The matrices come off in the reverse of the order they went on, like socks and shoes.

**Picture.** Three grids, read left to right. Each cell shows one matrix entry. Hatched cells are the zeros that have been made so far; lightly shaded cells are the ones that end up in R (on or above the diagonal). Look at the middle grid first: reflection 1 has hatched the two cells of column 1 below row 1. In the right grid, reflection 2 has hatched one more cell, in column 2 below row 2, and has left the two earlier zeros alone. Row 1 is identical in the middle and right grids: reflection 2 does not touch it. Conclude that the zeros form a staircase that grows by one column per reflection.

![Three grids for the matrices A, H1 A and H2 H1 A of the hand example, with the zeros created below the diagonal hatched](../../figures/067_qr_staircase.png)

**In Python, line by line.** Plain Python with fractions; every intermediate matrix is printed.

<!-- run:067-10 -->
```python
from fractions import Fraction as F

def show(name, M):
    print(name)
    for row in M:
        print("   [" + "  ".join(f"{str(t):>6}" for t in row) + " ]")

def matmul(X, Y):
    return [[sum(X[i][k] * Y[k][j] for k in range(len(Y))) for j in range(len(Y[0]))]
            for i in range(len(X))]

def embedded_reflector(m, k, v):
    """m-by-m matrix: identity on rows before k, I - 2 v v^T/(v^T v) on rows k..m-1."""
    H = [[F(int(i == j)) for j in range(m)] for i in range(m)]
    vv = sum(t * t for t in v)
    for i in range(len(v)):
        for j in range(len(v)):
            H[k + i][k + j] -= 2 * v[i] * v[j] / vv
    return H

A = [[F(2), F(-4)], [F(2), F(1)], [F(1), F(3)]]
show("A", A)

# Step 1: active vector = column 0, rows 0..2 = (2, 2, 1); its length is 3.
x = [A[i][0] for i in range(3)]
rho = F(3); assert rho * rho == sum(t * t for t in x)
v1 = [x[0] + rho, x[1], x[2]]             # x[0] > 0: add rho
H1 = embedded_reflector(3, 0, v1)
show("v1 = " + str([str(t) for t in v1]) + ",  H1", H1)
A1 = matmul(H1, A)
show("H1 A", A1)

# Step 2: active vector = column 1, rows 1..2 of H1 A = (3, 4); its length is 5.
x = [A1[i][1] for i in range(1, 3)]
rho = F(5); assert rho * rho == sum(t * t for t in x)
v2 = [x[0] + rho, x[1]]
H2 = embedded_reflector(3, 1, v2)
show("v2 = " + str([str(t) for t in v2]) + ",  H2", H2)
A2 = matmul(H2, A1)
show("H2 H1 A  (R on top, a zero row below)", A2)

Qf = matmul(H1, H2)
show("Q_f = H1 H2", Qf)
Q = [row[:2] for row in Qf]
R = A2[:2]
print("Q R == A:", matmul(Q, R) == A)
QtQ = matmul([list(c) for c in zip(*Qf)], Qf)
print("Q_f^T Q_f == I:", QtQ == [[F(int(i == j)) for j in range(3)] for i in range(3)])
```
<!-- out:067-10 -->
```text
A
   [     2      -4 ]
   [     2       1 ]
   [     1       3 ]
v1 = ['5', '2', '1'],  H1
   [  -2/3    -2/3    -1/3 ]
   [  -2/3   11/15   -2/15 ]
   [  -1/3   -2/15   14/15 ]
H1 A
   [    -3       1 ]
   [     0       3 ]
   [     0       4 ]
v2 = ['8', '4'],  H2
   [     1       0       0 ]
   [     0    -3/5    -4/5 ]
   [     0    -4/5     3/5 ]
H2 H1 A  (R on top, a zero row below)
   [    -3       1 ]
   [     0      -5 ]
   [     0       0 ]
Q_f = H1 H2
   [  -2/3     2/3     1/3 ]
   [  -2/3    -1/3    -2/3 ]
   [  -1/3    -2/3     2/3 ]
Q R == A: True
Q_f^T Q_f == I: True
```

Line by line:

- `show(name, M)` prints a matrix one row per line; `f"{str(t):>6}"` right-aligns each entry in a field six characters wide.
- `matmul(X, Y)` is the matrix product from lesson 023: entry (i, j) is the sum over k of `X[i][k] * Y[k][j]`.
- `embedded_reflector(m, k, v)` starts from the m-by-m identity and subtracts `2 v vᵀ/(vᵀv)` from the block that starts at row k and column k. With `k = 0` the block is the whole matrix; with `k = 1` it is the lower-right 2-by-2 block. (Python counts from 0, so the mathematical step k = 1 is `k = 0` in code.)
- Step 1: `x = [A[i][0] for i in range(3)]` reads column 0. `rho = F(3)` is checked by the `assert`. `v1 = [x[0] + rho, x[1], x[2]]` is `(5, 2, 1)`. `A1 = matmul(H1, A)` is the matrix after the first reflection; the output shows `[−3, 1], [0, 3], [0, 4]`.
- Step 2: `x = [A1[i][1] for i in range(1, 3)]` reads column 1, rows 1 and 2: `(3, 4)`. `v2` is `(8, 4)`. The printed H₂ has the 1 in its corner. `A2 = matmul(H2, A1)` is the triangular result.
- `Qf = matmul(H1, H2)` is the full Q, in the order derived above. `Q = [row[:2] for row in Qf]` keeps the first two columns of each row: the thin Q. `R = A2[:2]` keeps the first two rows.
- The last two lines print `True` twice: `QR` equals A exactly, and `Q_fᵀQ_f` equals the identity exactly. `zip(*Qf)` transposes a list of rows.

Now the same algorithm in NumPy for any matrix, compared with the library routine.

<!-- run:067-11 -->
```python
import numpy as np

def householder_qr(A, verbose=False):
    """Full QR by Householder reflections. Returns Q_f (m-by-m) and B = Q_f^T A (m-by-n)."""
    B = np.array(A, dtype=np.float64)      # an owned float64 copy
    m, n = B.shape
    Qf = np.eye(m)
    for k in range(min(m, n)):
        x = B[k:, k]
        rho = np.linalg.norm(x)
        if rho == 0.0:
            continue                       # computed zero norm: H_k = I; tiny entries can underflow
        s = 1.0 if x[0] >= 0 else -1.0
        v = x.copy()
        v[0] += s * rho
        beta = 2.0 / (v @ v)
        B[k:, :] -= beta * np.outer(v, v @ B[k:, :])      # B <- H_k B, rows k.. only
        Qf[:, k:] -= beta * np.outer(Qf[:, k:] @ v, v)    # Q_f <- Q_f H_k, columns k.. only
        B[k + 1:, k] = 0.0                 # these entries are zero in exact arithmetic
        if verbose:
            print(f"after reflection {k + 1}:")
            print(B)
    return Qf, B

np.set_printoptions(precision=6, suppress=True)
A = np.array([[2.0, -4.0], [2.0, 1.0], [1.0, 3.0]])
Qf, B = householder_qr(A, verbose=True)
print("Q_f =")
print(Qf)
Q, R = Qf[:, :2], B[:2, :]
print("largest |Q R - A| :", f"{np.max(np.abs(Q @ R - A)):.1e}")
print("largest |Q^T Q - I|:", f"{np.max(np.abs(Q.T @ Q - np.eye(2))):.1e}")

Qn, Rn = np.linalg.qr(A)                   # default mode='reduced'
print("np.linalg.qr reduced: Q shape", Qn.shape, " R shape", Rn.shape)
print(Rn)
print("same R as ours:", np.allclose(Rn, R), "  same Q:", np.allclose(Qn, Q))
Qc, Rc = np.linalg.qr(A, mode="complete")
print("np.linalg.qr complete: Q shape", Qc.shape, " R shape", Rc.shape)
print(Rc)
```
<!-- out:067-11 -->
```text
after reflection 1:
[[-3.  1.]
 [ 0.  3.]
 [ 0.  4.]]
after reflection 2:
[[-3.  1.]
 [ 0. -5.]
 [ 0.  0.]]
Q_f =
[[-0.666667  0.666667  0.333333]
 [-0.666667 -0.333333 -0.666667]
 [-0.333333 -0.666667  0.666667]]
largest |Q R - A| : 8.9e-16
largest |Q^T Q - I|: 2.2e-16
np.linalg.qr reduced: Q shape (3, 2)  R shape (2, 2)
[[-3.  1.]
 [ 0. -5.]]
same R as ours: True   same Q: True
np.linalg.qr complete: Q shape (3, 3)  R shape (3, 2)
[[-3.  1.]
 [ 0. -5.]
 [ 0.  0.]]

```

Line by line:

- `B = np.array(A, dtype=np.float64)` makes an owned float64 copy, so the caller's array is not changed.
- `for k in range(min(m, n)):` runs one reflection per column (for a tall matrix, n of them).
- `x = B[k:, k]` is the active vector: rows k to the end of column k. This is a view into B (lesson 064), which is why the next lines copy before changing.
- `if rho == 0.0: continue` skips an active vector whose computed norm is zero: `H_k = I`. Underflow can trigger this branch for a nonzero vector, so this educational loop assumes moderately scaled inputs.
- `v = x.copy(); v[0] += s * rho` builds the direction with the opposite-sign rule.
- `beta = 2.0 / (v @ v)` is the scalar `2/(vᵀv)`.
- `B[k:, :] -= beta * np.outer(v, v @ B[k:, :])` applies `H_k` to rows k onward of every column at once. `v @ B[k:, :]` is the row vector of dot products of v with each column's active part; `np.outer(v, …)` turns it into the matrix of corrections. Say: "subtract beta times v times v-transpose-B from the active rows". This is the cheap formula applied to all columns together.
- `Qf[:, k:] -= beta * np.outer(Qf[:, k:] @ v, v)` multiplies `Q_f` on the right by `H_k`, so that after the loop `Q_f = H₁H₂⋯H_n`.
- `B[k + 1:, k] = 0.0` writes exact zeros where the mathematics says zero, instead of keeping values like `−2.2e-16`.
- The printed matrices after reflections 1 and 2 are the hand results. `largest |Q R − A|` is `8.9e-16` and `largest |QᵀQ − I|` is `2.2e-16`: rounding level.
- `Qn, Rn = np.linalg.qr(A)` is the library routine. The NumPy documentation says of the default `mode='reduced'`: "returns Q, R with dimensions (…, M, K), (…, K, N)", where K is the smaller of M and N; here Q is 3-by-2 and R is 2-by-2. Its R equals ours, including the negative diagonal entries, and its Q equals ours (`np.allclose` compares with a small tolerance).
- `np.linalg.qr(A, mode="complete")` "returns Q, R with dimensions (…, M, M), (…, M, N)": the full `Q_f` (3-by-3) and the 3-by-2 matrix with R on top of a zero row.

**Compact storage.** An explicitly returned R has zeros below the diagonal. A compact factorization can store reflector directions in those positions instead. For the carried 3-by-2 matrix A, `h, tau = np.linalg.qr(A, mode="raw")` returns a 2-by-3 array `h` and two scaling factors in `tau`. The transpose `h.T` is `[[-3, 1], [0.4, −5], [0.2, 0.5]]` to the shown precision. Its entries on and above the diagonal hold R. Below them are the tails of the reflector directions normalized to start with 1: `(5, 2, 1)/5 = (1, 0.4, 0.2)` and `(8, 4)/8 = (1, 0.5)`. The `tau` values scale these directions in `H = I − tau·vvᵀ`; LAPACK calls that array `TAU`. These are stored reflectors, not failed zeros in R. [NumPy’s QR documentation](https://numpy.org/doc/stable/reference/generated/numpy.linalg.qr.html), opened 2026-12-08, says “The tau array contains scaling factors for the reflectors.” [LAPACK’s DGEQRF documentation](https://netlib.org/lapack/double/dgeqrf.f), opened 2026-12-08, says “the elements below the diagonal, with the array TAU, represent the orthogonal matrix Q”.

**Common mistake.** Reusing the order `H₂H₁` for Q. The order that triangularizes A is `H₂H₁`; the order that rebuilds A is `H₁H₂`. Run both:

<!-- run:067-12 -->
```python
import numpy as np

A = np.array([[2.0, -4.0], [2.0, 1.0], [1.0, 3.0]])

def embedded(m, k, v):
    H = np.eye(m)
    H[k:, k:] -= 2.0 * np.outer(v, v) / (v @ v)
    return H

H1 = embedded(3, 0, np.array([5.0, 2.0, 1.0]))
H2 = embedded(3, 1, np.array([8.0, 4.0]))
B = H2 @ H1 @ A                            # H1 first, then H2; tiny subdiagonal residuals print as -0.

np.set_printoptions(precision=4, suppress=True)
right = H1 @ H2                            # inverse of H2 H1
wrong = H2 @ H1                            # the order used on A, reused by mistake
print("B = H2 H1 A =")
print(B)
print("(H1 H2) B =")
print(right @ B)
print("(H2 H1) B =")
print(wrong @ B)
print("largest |(H1 H2) B - A|:", f"{np.max(np.abs(right @ B - A)):.1e}")
print("largest |(H2 H1) B - A|:", f"{np.max(np.abs(wrong @ B - A)):.1e}")
print("H1 H2 == H2 H1:", np.allclose(right, wrong))
```
<!-- out:067-12 -->
```text
B = H2 H1 A =
[[-3.  1.]
 [-0. -5.]
 [-0. -0.]]
(H1 H2) B =
[[ 2. -4.]
 [ 2.  1.]
 [ 1.  3.]]
(H2 H1) B =
[[ 2.      2.6667]
 [-2.      2.3333]
 [-1.      3.6667]]
largest |(H1 H2) B - A|: 1.8e-15
largest |(H2 H1) B - A|: 6.7e+00
H1 H2 == H2 H1: False

```

`(H₁H₂)B` returns A, with a largest error of `1.8e-15`. `(H₂H₁)B` returns a different matrix, wrong by up to `6.7`. The last line confirms that the two products are different matrices: reflections do not commute in general. How to notice: always check `‖QR − A‖` once. The repair: `Q_f` is the product in the order the reflections were created, `H₁H₂⋯H_n`; equivalently `Q_fᵀ = H_n⋯H₂H₁` is what was applied to A.

**Why a researcher cares.** A QR factorization is the standard way to get an orthonormal basis for the span of some vectors without squaring anything. The main tutorial uses it for exactly that in [Chapter 17, section 17.7](../../../tutorial/17_linear_algebra_deeper.md): the columns of Q from `np.linalg.qr` span the subspace a GPT-2 attention head reads from, and `P = UUᵀ` built from them is the projection onto that subspace, with the measured check `P² = P: 2.2e-16`. That `2.2e-16` is the same rounding-level orthogonality you saw in the last snippet. If the basis had come from a method that loses orthogonality (the next sections measure two), `UUᵀ` would not be a projection and the "what the head can see" measurement would be wrong by the size of the defect.

#### Idea 2: thin and full, and what happens when columns are dependent

**Say it aloud.** Read `Q_f = [Q Q_⊥]` as "Q full is Q followed by Q perp". Read `QQᵀ + Q_⊥Q_⊥ᵀ = I_m` as "Q Q transpose plus Q perp Q perp transpose equals the m-by-m identity". By meaning: "every vector is the sum of its part in the column space of Q and its part in the complement". Say "thin Q has orthonormal columns", not "thin Q is orthogonal": the word orthogonal is kept for square matrices.

**How to think about it.** Ask which of the two products is an identity. `QᵀQ` is n-by-n and always the identity. `QQᵀ` is m-by-m and is the identity only when Q is square. For the hand example, `QᵀQ = I₂`, and `QQᵀ = I₃ − Q_⊥Q_⊥ᵀ`, a projection. Then ask whether R is invertible: it is exactly when no diagonal entry is zero, which holds exactly when A's columns are independent. Here the diagonal is `(−3, −5)`: invertible.

**By hand, every step.** Verify the split for the hand example. `Q_⊥ = (1/3, −2/3, 2/3)`.

1. `Q_⊥Q_⊥ᵀ`, entry (1, 1): `(1/3)(1/3) = 1/9`.
2. `QQᵀ`, entry (1, 1): row 1 of Q is `(−2/3, 2/3)`, so `4/9 + 4/9 = 8/9`.
3. Sum: `8/9 + 1/9 = 1`. This is the (1, 1) entry of `I₃`.
4. Entry (1, 2): `QQᵀ` gives `(−2/3)(−2/3) + (2/3)(−1/3) = 4/9 − 2/9 = 2/9`; `Q_⊥Q_⊥ᵀ` gives `(1/3)(−2/3) = −2/9`; the sum is 0.

The other entries work the same way; the exact-fraction snippet above checked `Q_fᵀQ_f = I`, and for a square matrix that implies `Q_fQ_fᵀ = I`, which is this identity written in blocks.

For dependent columns, take `A = [[1, 2], [1, 2], [1, 2]]`, whose second column is twice the first. Reflection 1 sends column 1 to `(−√3, 0, 0)` and, by linearity, column 2 to `(−2√3, 0, 0)`. The active vector of step 2 is `(0, 0)`: skip. So `R = [[−√3, −2√3], [0, 0]]`, with a zero on the diagonal. The factorization exists; the triangular solve of the next section does not, because it would divide by that zero.

## Least squares is a Pythagorean decomposition in new coordinates

Given b∈ℝᵐ, minimize `‖b−Aθ‖₂²`. For full-column-rank tall A, use the exact full QR and define

```text
c=Q_fᵀb = [c₁],     c₁=Qᵀb ∈ ℝⁿ,
           [c₂]      c₂=Q_⊥ᵀb ∈ ℝ^(m−n).
```

Orthogonality preserves lengths, so

```text
‖b−Aθ‖₂² = ‖Q_fᵀb−Q_fᵀAθ‖₂²
          = ‖c₁−Rθ‖₂² + ‖c₂‖₂².
```

The second term is independent of θ. Since R is invertible, there is exactly one θ with `Rθ=c₁`; it makes the first term zero and uniquely minimizes the objective. The residual is `r=Q_⊥c₂`, its length is `‖c₂‖₂`, and `Aᵀr=RᵀQᵀQ_⊥c₂=0`. This recovers lesson 027's geometric normal-equation condition without forming AᵀA.

Back substitution solves the triangular system from its last equation upward:

```text
θ_n=c₁,n/R_nn,
θ_i=(c₁,i−Σ_(j=i+1)^n R_ij θ_j)/R_ii.
```

The sum uses parameters already computed. Dividing by a tiny diagonal can amplify preceding errors; dividing by zero is invalid. Avoiding an explicit inverse does not remove conditioning.

To compute c one can apply the stored reflectors directly to b: first H₁, then H₂, through H_n. This yields `H_n⋯H₁b=Q_fᵀb`, in the same order used on A. There is no need to form the full Q in a production solve. The teaching project and browser may form it explicitly to measure orthogonality; that choice changes work and storage, not the exact formula.

When m=n and A is invertible, c₂ is empty and the exact residual is zero for every b. When m>n, a nonzero c₂ represents data outside col(A). When R is singular, this triangular inverse argument fails: parameter minimizers can be nonunique and a rank-aware method is required. Merely continuing normalization does not solve the rank-deficient problem.

### Step by step: least squares through the same reflections

**Say it aloud.** Read `‖b − Aθ‖₂²` as "the squared two-norm of b minus A theta". By meaning: "the sum of the squared differences between the observations and the model's outputs". Read `c = Q_fᵀb` as "c equals Q full transpose b". By meaning: "the observations written in the new coordinates". Read `‖b − Aθ‖₂² = ‖c₁ − Rθ‖₂² + ‖c₂‖₂²` as "the squared misfit equals the squared two-norm of c one minus R theta, plus the squared two-norm of c two". By meaning: "the misfit splits into a part that the parameters can remove and a part that they cannot touch". Read `Rθ = c₁` as "R theta equals c one": the triangular system to solve. Say "theta minimizes the misfit", not "theta solves A theta equals b": with more equations than unknowns there is usually no exact solution.

**How to think about it.**

1. *What kind of problem is this?* A minimization over θ in ℝⁿ. The answer is a vector of n parameters.
2. *What are the shapes?* A is m-by-n, θ has n entries, b and `Aθ` have m entries, `c₁` has n, `c₂` has m − n.
3. *Why is changing coordinates allowed?* Because `Q_fᵀ` is orthogonal, it does not change the length of any vector. The misfit vector `b − Aθ` has the same length before and after.
4. *Why does the misfit split?* After the change of coordinates the model's output `Q_fᵀAθ` is `(Rθ, 0)`: it has zeros in its last m − n entries, whatever θ is. So the last m − n entries of the misfit are `c₂`, fixed. Squared length is a sum over entries, so it splits into the first n entries and the rest.
5. *Where is each hypothesis used?* "Orthogonal" is used for the length. "Triangular with nonzero diagonal" (independent columns) is used to solve `Rθ = c₁` exactly and uniquely.
6. *What is it not saying?* It is not saying the residual is zero. The smallest possible misfit is `‖c₂‖₂`, which is zero only if b lies in the column space of A.

**By hand, every step.** Use the factorization above with `b = (1, 2, 3)`.

First compute `c = H₂H₁b` by applying the two stored reflectors to b, in the order they were applied to A.

1. `v₁ᵀb = 5·1 + 2·2 + 1·3 = 5 + 4 + 3 = 12`.
2. Coefficient: `2·12/30 = 24/30 = 4/5`.
3. `H₁b = b − (4/5)v₁ = (1 − 4, 2 − 8/5, 3 − 4/5) = (−3, 2/5, 11/5)`. (`(4/5)·5 = 4`, `(4/5)·2 = 8/5`, `(4/5)·1 = 4/5`.)
4. H₂ acts on the last two entries, `(2/5, 11/5)`, with `v₂ = (8, 4)`: `v₂ᵀ(2/5, 11/5) = 16/5 + 44/5 = 60/5 = 12`.
5. Coefficient: `2·12/80 = 24/80 = 3/10`.
6. `(2/5, 11/5) − (3/10)(8, 4) = (2/5 − 12/5, 11/5 − 6/5) = (−10/5, 5/5) = (−2, 1)`.
7. So `c = (−3, −2, 1)`: `c₁ = (−3, −2)` and `c₂ = (1)`.

Now back substitution on `Rθ = c₁`, last equation first:

```text
[−3   1] [θ₁]   [−3]
[ 0  −5] [θ₂] = [−2]
```

8. Second equation: `−5θ₂ = −2`, so `θ₂ = (−2)/(−5) = 2/5`. (Divide by the nonzero diagonal entry −5.)
9. First equation: `−3θ₁ + 1·θ₂ = −3`. Substitute `θ₂ = 2/5`: `−3θ₁ = −3 − 2/5 = −17/5`. (Subtract `2/5` from both sides.)
10. `θ₁ = (−17/5)/(−3) = 17/15`. (Divide by the nonzero diagonal entry −3.)

So `θ = (17/15, 2/5)`, and the smallest misfit is `‖c₂‖₂ = 1`.

Check by a different route: compute the residual directly and test the two properties the lesson states.

11. `Aθ`: row 1 gives `2·(17/15) − 4·(2/5) = 34/15 − 24/15 = 10/15 = 2/3`; row 2 gives `34/15 + 6/15 = 40/15 = 8/3`; row 3 gives `17/15 + 18/15 = 35/15 = 7/3`.
12. `r = b − Aθ = (1 − 2/3, 2 − 8/3, 3 − 7/3) = (1/3, −2/3, 2/3)`. This equals `Q_⊥c₂ = 1·(1/3, −2/3, 2/3)`, as the lesson's formula `r = Q_⊥c₂` says.
13. `‖r‖₂² = 1/9 + 4/9 + 4/9 = 1`. Equal to `‖c₂‖₂² = 1`.
14. `Aᵀr`: column 1 gives `2·(1/3) + 2·(−2/3) + 1·(2/3) = 2/3 − 4/3 + 2/3 = 0`; column 2 gives `−4/3 − 2/3 + 6/3 = 0`. The residual is perpendicular to both columns of A.

The identity in general symbols, one move per line:

1. `‖b − Aθ‖₂² = ‖Q_fᵀ(b − Aθ)‖₂²`. (**Orthogonality of `Q_f` used here:** multiplying by `Q_fᵀ` preserves length.)
2. `= ‖Q_fᵀb − Q_fᵀAθ‖₂²`. (Distribute.)
3. `Q_fᵀA = B`, the matrix with R on top and m − n zero rows below. (This is `B = H_n⋯H₁A` with `Q_fᵀ = H_n⋯H₁`.)
4. So `Q_fᵀAθ` has first n entries `Rθ` and last m − n entries zero.
5. The difference has first n entries `c₁ − Rθ` and last m − n entries `c₂ − 0 = c₂`.
6. A squared length is the sum of the squared entries, so it is the sum over the first n entries plus the sum over the last m − n: `‖c₁ − Rθ‖₂² + ‖c₂‖₂²`.
7. The second term does not contain θ. The first is at least zero, and equals zero exactly when `Rθ = c₁`. (**Invertibility of R used here:** there is exactly one such θ.)

**In Python, line by line.** Plain Python with fractions: the reflectors are applied to b without forming any matrix.

<!-- run:067-13 -->
```python
from fractions import Fraction as F

def reflect(v, z):
    """H z for H = I - 2 v v^T/(v^T v), acting on the last len(v) entries of z."""
    k = len(z) - len(v)
    tail = z[k:]
    c = 2 * sum(a * b for a, b in zip(v, tail)) / sum(a * a for a in v)
    return z[:k] + [t - c * a for t, a in zip(tail, v)]

A = [[F(2), F(-4)], [F(2), F(1)], [F(1), F(3)]]
b = [F(1), F(2), F(3)]
v1 = [F(5), F(2), F(1)]
v2 = [F(8), F(4)]
R = [[F(-3), F(1)], [F(0), F(-5)]]

after_H1 = reflect(v1, b)
c = reflect(v2, after_H1)
print("H1 b      =", [str(t) for t in after_H1])
print("c = H2 H1 b =", [str(t) for t in c])
c1, c2 = c[:2], c[2:]
print("c1 =", [str(t) for t in c1], "  c2 =", [str(t) for t in c2])

# Back substitution on R theta = c1, last equation first.
theta = [F(0), F(0)]
theta[1] = c1[1] / R[1][1]
print("theta_2 = c1_2 / R_22 =", c1[1], "/", R[1][1], "=", theta[1])
theta[0] = (c1[0] - R[0][1] * theta[1]) / R[0][0]
print("theta_1 = (c1_1 - R_12 theta_2) / R_11 = (", c1[0], "-", R[0][1] * theta[1], ") /", R[0][0], "=", theta[0])

fitted = [sum(A[i][j] * theta[j] for j in range(2)) for i in range(3)]
r = [bi - fi for bi, fi in zip(b, fitted)]
print("fitted A theta =", [str(t) for t in fitted])
print("residual r     =", [str(t) for t in r])
print("||r||^2 =", sum(t * t for t in r), "  ||c2||^2 =", sum(t * t for t in c2))
print("A^T r =", [str(sum(A[i][j] * r[i] for i in range(3))) for j in range(2)])

# Different route: the normal equations A^T A theta = A^T b, solved by Cramer's rule.
g11 = sum(A[i][0] * A[i][0] for i in range(3)); g12 = sum(A[i][0] * A[i][1] for i in range(3))
g22 = sum(A[i][1] * A[i][1] for i in range(3))
h1 = sum(A[i][0] * b[i] for i in range(3)); h2 = sum(A[i][1] * b[i] for i in range(3))
det = g11 * g22 - g12 * g12
print("A^T A =", [[str(g11), str(g12)], [str(g12), str(g22)]], "  A^T b =", [str(h1), str(h2)])
print("normal-equation solution:", [str((h1 * g22 - g12 * h2) / det), str((g11 * h2 - g12 * h1) / det)])
```
<!-- out:067-13 -->
```text
H1 b      = ['-3', '2/5', '11/5']
c = H2 H1 b = ['-3', '-2', '1']
c1 = ['-3', '-2']   c2 = ['1']
theta_2 = c1_2 / R_22 = -2 / -5 = 2/5
theta_1 = (c1_1 - R_12 theta_2) / R_11 = ( -3 - 2/5 ) / -3 = 17/15
fitted A theta = ['2/3', '8/3', '7/3']
residual r     = ['1/3', '-2/3', '2/3']
||r||^2 = 1   ||c2||^2 = 1
A^T r = ['0', '0']
A^T A = [['9', '-3'], ['-3', '26']]   A^T b = ['9', '7']
normal-equation solution: ['17/15', '2/5']
```

Line by line:

- `reflect(v, z)` applies a reflector to the last `len(v)` entries of z. `k = len(z) - len(v)` is the number of leading entries to leave alone: 0 for `v1` (three entries), 1 for `v2` (two entries). `z[:k] + [...]` joins the untouched head to the reflected tail.
- `after_H1 = reflect(v1, b)` prints `(−3, 2/5, 11/5)`: hand step 3.
- `c = reflect(v2, after_H1)` prints `(−3, −2, 1)`: hand step 7.
- `c1, c2 = c[:2], c[2:]` splits c into its first two entries and the rest.
- The two `theta[...]` lines are back substitution; each prints the numbers it uses, so the output shows `−2 / −5 = 2/5` and `( −3 − 2/5 ) / −3 = 17/15`.
- `fitted`, `r` and the last lines of that block are hand steps 11 to 14: residual `(1/3, −2/3, 2/3)`, `‖r‖² = ‖c₂‖² = 1`, and `Aᵀr = (0, 0)`.
- The final block is a second route that this lesson warns about for floats but which is exact in fractions: form `AᵀA = [[9, −3], [−3, 26]]` and `Aᵀb = (9, 7)` and solve the 2-by-2 system by Cramer's rule (lesson 065). It prints the same `(17/15, 2/5)`.

Now NumPy: the QR route written out, then the library's one-call routine.

<!-- run:067-14 -->
```python
import numpy as np

A = np.array([[2.0, -4.0], [2.0, 1.0], [1.0, 3.0]])
b = np.array([1.0, 2.0, 3.0])

Q, R = np.linalg.qr(A)                     # thin QR: Q is 3-by-2, R is 2-by-2
c1 = Q.T @ b
theta = np.zeros(2)
for i in range(1, -1, -1):                 # back substitution: i = 1, then i = 0
    theta[i] = (c1[i] - R[i, i + 1:] @ theta[i + 1:]) / R[i, i]
print("R =", R.tolist())
print("c1 = Q^T b =", c1)
print("theta by QR and back substitution:", theta)
print("17/15 =", 17 / 15, "  2/5 =", 2 / 5)

solution, residual_ss, rank, singular_values = np.linalg.lstsq(A, b, rcond=None)
print("lstsq solution        :", solution)
print("lstsq sum of squares  :", residual_ss)
print("lstsq rank            :", rank)
print("lstsq singular values :", singular_values)
print("condition number sigma_max/sigma_min:", singular_values[0] / singular_values[-1])
print("np.linalg.cond(A)                   :", np.linalg.cond(A))
```
<!-- out:067-14 -->
```text
R = [[-3.0, 1.0000000000000002], [0.0, -5.0]]
c1 = Q^T b = [-3. -2.]
theta by QR and back substitution: [1.13333333 0.4       ]
17/15 = 1.1123456789005333   2/5 = 0.4
lstsq solution        : [1.13333333 0.4       ]
lstsq sum of squares  : [1.]
lstsq rank            : 2
lstsq singular values : [5.14916286 2.91309489]
condition number sigma_max/sigma_min: 1.7675918792439986
np.linalg.cond(A)                   : 1.7675918792439986
```

Line by line:

- `Q, R = np.linalg.qr(A)` is the thin factorization.
- `c1 = Q.T @ b` is `Qᵀb = (−3, −2)`.
- The `for i in range(1, -1, -1):` loop is back substitution for a 2-by-2 R; `range(1, -1, -1)` produces 1 then 0. `R[i, i + 1:] @ theta[i + 1:]` is the sum of the already-known terms of row i.
- The printed `R` has `1.0000000000000002` in its (1, 2) entry where the exact value is 1: one rounding unit. The solution prints as `[1.13333333 0.4]`, the decimals of `17/15` and `2/5`.
- `np.linalg.lstsq(A, b, rcond=None)` returns four things. The NumPy documentation describes them: `x`, "Least-squares solution"; `residuals`, "Sums of squared residuals: Squared Euclidean 2-norm for each column in `b - a @ x`"; `rank`, "Rank of matrix a"; `s`, "Singular values of a". The output shows the same solution, the sum of squares `[1.]` (the hand value `‖c₂‖² = 1`), rank 2, and the singular values `5.149…` and `2.913…`.
- The last two lines compute the condition number `σ_max/σ_min ≈ 1.7676` (four decimal places) two ways. This matrix is well conditioned, and the methods agree near float64 roundoff on this example.

**Common mistake.** Reading `lstsq`'s second return value as "the residual vector" or "the residual length". It is the sum of squares, and it is an array (here `[1.]`), and the documentation adds: "If the rank of a is < N or M <= N, this is an empty array." So for a square or rank-deficient problem `residual_ss[0]` raises `IndexError`. The repair: compute `r = b - A @ x` yourself when you need the residual, and take its norm.

**Why a researcher cares.** Least squares is the one learning problem with an exact answer, so it is the reference against which iterative training is checked. The main tutorial's code does this: [code/00_foundations.py](../../../code/00_foundations.py), line 114, calls `np.linalg.lstsq(A, y, rcond=None)[0]` under the comment "Compare with the exact best line (least squares)", after fitting the same line step by step. The machine-learning primer derives the normal equations in [section 3 of the classical ML foundations](../../../tutorial/00_classical_ml_foundations.md), and its code fixtures solve one small fit both ways: line 28 of [code/ml/ml1.py](../../../code/ml/ml1.py) is `np.linalg.solve(X.T@X, X.T@y)` and lines 33 to 34 are `np.linalg.qr(X, mode="reduced")` followed by `np.linalg.solve(R, Q.T@y)`. The data in those fixtures are the inputs 0, 1, 2 and targets 1, 2, 2: the line fit of the next section. The sections below measure when those two routes stop agreeing.

## Worked example: fit a line without a Gram matrix

Use the three observations from lesson 027: inputs 0,1,2 and targets b=(1,2,2). Parameters θ=(a,s) represent intercept a and slope s, with

```text
A=[1 0],     Q=[−1/√3   1/√2],     R=[−√3  −√3].
  [1 1]       [−1/√3      0   ]       [  0   −√2]
  [1 2]       [−1/√3  −1/√2]
```

The first reflection takes (1,1,1) to (−√3,0,0). After it, the active two entries of the second column are `(√3−1)/2` and `(√3+1)/2`; their squared sum is two. The opposite-sign second reflector therefore gives second diagonal −√2. The displayed thin Q can be checked independently by multiplying QR: its first column times −√3 is (1,1,1), and the second column equation gives (0,1,2). Both Q columns have length one and their dot product is zero.

Now

```text
c₁=Qᵀb=(−5/√3, −1/√2).
−√2 s=−1/√2          → s=1/2,
−√3 a−√3 s=−5/√3    → a+s=5/3 → a=7/6.
```

Take `q_⊥=(1,−2,1)/√6`; either its sign is allowed when completing Q to Q_f. Then `q_⊥ᵀb=−1/√6`, so SSE, the sum of squared errors, is 1/6. The residual itself is `(−1/6,1/3,−1/6)`. Its sum is zero because the intercept column is all ones; its input-weighted sum is zero because it is also orthogonal to (0,1,2). The squared residuals add to 1/6 rather than cancelling.

This example permits an independent exact comparison of QR-derived parameters with the earlier rational solution. Negative diagonal entries have not changed the fit.

### Step by step: the line fit, with the square roots kept exact

**Say it aloud.** Read "θ = (a, s)" as "theta is the pair a, s: intercept a and slope s". Read the model as "predicted target equals a plus s times input". Read `c₁ = Qᵀb = (−5/√3, −1/√2)` as "c one equals Q transpose b, which is minus five over root three, minus one over root two". Read "SSE" as "S S E", the sum of squared errors, `‖r‖₂²`.

**How to think about it.** The design matrix has one row per observation and one column per parameter. Column 1 is all ones (it multiplies the intercept). Column 2 holds the inputs 0, 1, 2 (it multiplies the slope). So row i of `Aθ` is `a + s·inputᵢ`. Ask before computing: is the fit exact? Three points lie on one line only if the middle one is the average of its neighbours; here `(1 + 2)/2 = 1.5 ≠ 2`, so the residual will not be zero.

**By hand, every step.** Reflection 1 on column 1, `x = (1, 1, 1)`.

1. `ρ = √(1 + 1 + 1) = √3`. `x₁ = 1 ≥ 0`, so `α = −√3`.
2. `v₁ = (1 + √3, 1, 1)`.
3. `v₁ᵀv₁ = (1 + √3)² + 1 + 1 = (1 + 2√3 + 3) + 2 = 6 + 2√3`. (Expand the square.)
4. Apply to column 2, `a = (0, 1, 2)`: `v₁ᵀa = 0 + 1 + 2 = 3`.
5. Coefficient: `2·3/(6 + 2√3) = 6/(6 + 2√3) = 3/(3 + √3)`. (Divide numerator and denominator by 2.)
6. Rationalize: `3/(3 + √3) = 3(3 − √3)/((3 + √3)(3 − √3)) = 3(3 − √3)/(9 − 3) = (3 − √3)/2`. (Difference of squares in the denominator.)
7. First entry of `H₁a`: `0 − ((3 − √3)/2)(1 + √3) = −(3 + 3√3 − √3 − 3)/2 = −(2√3)/2 = −√3`. (Expand `(3 − √3)(1 + √3)`.)
8. Second entry: `1 − (3 − √3)/2 = (2 − 3 + √3)/2 = (√3 − 1)/2`.
9. Third entry: `2 − (3 − √3)/2 = (4 − 3 + √3)/2 = (√3 + 1)/2`.

So after reflection 1 the matrix is `[[−√3, −√3], [0, (√3 − 1)/2], [0, (√3 + 1)/2]]`: the lesson's "active two entries".

10. Their squared sum: `((√3 − 1)/2)² + ((√3 + 1)/2)² = (3 − 2√3 + 1)/4 + (3 + 2√3 + 1)/4 = 8/4 = 2`. So the active vector has length `√2`, and since its first entry `(√3 − 1)/2 ≈ 0.366` is positive, the second diagonal of R is `−√2`.

So `R = [[−√3, −√3], [0, −√2]]`. Recover the columns of the displayed Q from `A = QR` before using them. Write A’s columns as `a₁ = (1, 1, 1)` and `a₂ = (0, 1, 2)`. The first column equation is `a₁ = −√3 q₁`, so `q₁ = (−1, −1, −1)/√3`. The second is `a₂ = −√3 q₁ − √2 q₂ = a₁ − √2 q₂`. Subtract a₂ and divide by √2: `q₂ = (a₁ − a₂)/√2 = (1, 0, −1)/√2`. The SymPy program below independently constructs the second reflector and multiplies `H₁H₂` to check these columns. Now compute `c₁ = Qᵀb` from `b = (1, 2, 2)`. Its first entry is `q₁ᵀb = (−1·1 − 1·2 − 1·2)/√3 = −5/√3`. Its second is `q₂ᵀb = (1·1 + 0·2 − 1·2)/√2 = −1/√2`. Now solve with `c₁ = (−5/√3, −1/√2)`:

11. Second equation: `−√2·s = −1/√2`, so `s = (1/√2)/√2 = 1/2`.
12. First equation: `−√3·a − √3·s = −5/√3`. Divide both sides by `−√3`: `a + s = 5/3`. (`(5/√3)/√3 = 5/3`.)
13. `a = 5/3 − 1/2 = 10/6 − 3/6 = 7/6`.

Check by a different route, the predictions and residuals:

14. Predictions `a + s·input`: `7/6`, `7/6 + 1/2 = 10/6 = 5/3`, `7/6 + 1 = 13/6`.
15. Residuals `b − prediction`: `1 − 7/6 = −1/6`, `2 − 5/3 = 1/3`, `2 − 13/6 = −1/6`.
16. SSE: `1/36 + 1/9 + 1/36 = 1/36 + 4/36 + 1/36 = 6/36 = 1/6`.
17. Sum of residuals: `−1/6 + 1/3 − 1/6 = 0`. Input-weighted sum: `0·(−1/6) + 1·(1/3) + 2·(−1/6) = 0`. Both columns of A are perpendicular to r.

**In Python, line by line.** SymPy keeps the square roots exact, so the program can print the lesson's Q and R symbol for symbol. SymPy is a library for symbolic mathematics; `sp.sqrt(3)` is the exact number √3, not a float.

<!-- run:067-15 -->
```python
import sympy as sp

A = sp.Matrix([[1, 0], [1, 1], [1, 2]])
b = sp.Matrix([1, 2, 2])

def embedded(m, k, v):
    H = sp.eye(m)
    H[k:, k:] = sp.eye(m - k) - 2 * v * v.T / (v.T * v)[0, 0]
    return H

# Step 1: active vector (1, 1, 1), length sqrt(3), first entry positive -> add sqrt(3).
x = A[:, 0]
v1 = x.copy(); v1[0] += sp.sqrt(3)
H1 = embedded(3, 0, v1)
A1 = sp.Matrix(sp.simplify(H1 * A))
print("H1 A =", A1.tolist())
print("active part of column 2:", [sp.radsimp(t) for t in A1[1:, 1]])
print("its squared length:", sp.simplify(A1[1, 1]**2 + A1[2, 1]**2))

# Step 2: active vector = rows 1..2 of column 1, length sqrt(2), first entry positive.
x = A1[1:, 1]
v2 = x.copy(); v2[0] += sp.sqrt(2)
H2 = embedded(3, 1, v2)
B = sp.Matrix(sp.simplify(H2 * A1))
print("H2 H1 A =", [[sp.simplify(sp.radsimp(t)) for t in B.row(i)] for i in range(3)])

Qf = sp.simplify(H1 * H2)
Q = Qf[:, :2]
print("Q =", [[sp.radsimp(t) for t in Q.row(i)] for i in range(3)])
c = sp.simplify(H2 * H1 * b)
print("c = Q_f^T b =", [sp.radsimp(t) for t in c])
R = sp.Matrix([[sp.simplify(sp.radsimp(t)) for t in B.row(i)] for i in range(2)])
print("R =", R.tolist())
theta = sp.simplify(R.inv() * c[:2, :])
print("theta =", list(theta))
print("SSE = c2^2 =", sp.simplify(c[2]**2))
print("third column of Q_f:", [sp.radsimp(t) for t in Qf[:, 2]])
```
<!-- out:067-15 -->
```text
H1 A = [[-sqrt(3), -sqrt(3)], [0, -1/2 + sqrt(3)/2], [0, 1/2 + sqrt(3)/2]]
active part of column 2: [-1/2 + sqrt(3)/2, 1/2 + sqrt(3)/2]
its squared length: 2
H2 H1 A = [[-sqrt(3), -sqrt(3)], [0, -sqrt(2)], [0, 0]]
Q = [[-sqrt(3)/3, sqrt(2)/2], [-sqrt(3)/3, 0], [-sqrt(3)/3, -sqrt(2)/2]]
c = Q_f^T b = [-5*sqrt(3)/3, -sqrt(2)/2, -sqrt(6)/6]
R = [[-sqrt(3), -sqrt(3)], [0, -sqrt(2)]]
theta = [7/6, 1/2]
SSE = c2^2 = 1/6
third column of Q_f: [sqrt(6)/6, -sqrt(6)/3, sqrt(6)/6]
```

Line by line:

- `sp.Matrix([[1, 0], [1, 1], [1, 2]])` is an exact matrix of integers.
- `embedded(m, k, v)` builds the m-by-m identity and replaces its lower-right block by `I − 2vvᵀ/(vᵀv)`. `(v.T * v)[0, 0]` takes the single entry of the 1-by-1 matrix `vᵀv`.
- `v1 = x.copy(); v1[0] += sp.sqrt(3)` is hand step 2.
- `A1 = sp.Matrix(sp.simplify(H1 * A))` multiplies and simplifies. The printed result is hand steps 7 to 9: `−√3` on top, then `−1/2 + √3/2` and `1/2 + √3/2`.
- The "squared length" line prints 2: hand step 10.
- `sp.radsimp(t)` moves square roots out of denominators, so that `−1/√3` prints as `−sqrt(3)/3`. The printed Q is the lesson's Q: first column `−√3/3 = −1/√3`, second column `(√2/2, 0, −√2/2) = (1/√2, 0, −1/√2)`.
- `c = Q_fᵀb` prints `−5√3/3 = −5/√3`, `−√2/2 = −1/√2`, and `−√6/6 = −1/√6`. The last is `c₂`.
- `theta` prints `[7/6, 1/2]` and `SSE` prints `1/6`.
- The third column of `Q_f` prints as `(√6/6, −√6/3, √6/6) = (1, −2, 1)/√6`: the lesson's `q_⊥`.

**Picture.** Look first at the three black circles: the observations. The blue line is the fitted line `7/6 + (1/2)·input`, printed in the legend as decimals. The orange squares are the fitted values on the line, one above or below each observation. The red dashed segments are the residuals, labelled with their signed values `−0.1667`, `+0.3333`, `−0.1667`. Conclude two things. The line passes through none of the three points; it balances them. And the residuals add to zero, which is the picture of "the residual is perpendicular to the column of ones".

![Three observations at inputs 0, 1 and 2 with the least-squares line and the three dashed residual segments labelled −0.1667, +0.3333 and −0.1667](../../figures/067_line_fit.png)

**Common mistake.** Reading the negative diagonal of R as a failure and "fixing" it by taking absolute values of R only. If the sign of a row of R is flipped, the matching column of Q must be flipped too; otherwise `QR ≠ A`. With `R' = [[√3, √3], [0, √2]]` and the unchanged Q, the first column of `QR'` is `√3·(−1/√3)(1, 1, 1) = (−1, −1, −1)`, not `(1, 1, 1)`. The repair: flip both or neither. The fit is the same either way, because `Rθ = Qᵀb` has each equation multiplied by −1 on both sides.

**Why a researcher cares.** This three-point fit is the smallest complete instance of "fit a linear readout to data". The same computation, with thousands of rows and hundreds of columns, is what a linear readout on frozen features is. The main tutorial's neural-network primer fits such a readout by least squares on random ReLU features to study double descent: [code/nn/nn3.py](../../../code/nn/nn3.py), line 270, calls `torch.linalg.lstsq(…, driver='gelsd', rcond=1e-10)`, and the comment on the line above it says why an SVD-based driver is used: the feature matrices are rank-deficient. So in that experiment the choice of solver is part of the method, for the reasons the rest of this lesson measures.

## Classical and modified Gram–Schmidt use different data in their dot products

In exact arithmetic both methods subtract a new column's components along earlier orthonormal q_i. **Classical Gram–Schmidt**, abbreviated CGS, calculates every coefficient from the original column:

```text
r_ij=q_iᵀa_j;
v=a_j−Σ_(i<j) r_ij q_i;
r_jj=‖v‖₂; q_j=v/r_jj.
```

**Modified Gram–Schmidt**, MGS, updates v after each projection and uses that current remainder in the next dot product:

```text
v=a_j;
for i=1,...,j−1:
    r_ij=q_iᵀv;
    v=v−r_ij q_i.
```

If the existing q_i are exactly orthonormal, `q_iᵀv=q_iᵀa_j`: every previously subtracted q_l has zero dot product with q_i. That proves exact equivalence. If orthogonality has already been perturbed, the equality no longer holds, so the two floating-point evaluations need not agree.

A second MGS pass subtracts any renewed components along the earlier q_i and **adds** its new coefficients to the existing R entries. Adding is necessary because the final column equation includes the removals from both passes. Reorthogonalization is useful, but a second pass is not an unconditional rescue: stored columns may already be dependent, scaling can lose tiny components, and normalization can still fail. Householder avoids this sequence of nearly dependent-column projection subtractions by applying length-preserving coordinate maps in exact arithmetic.

### Step by step: two orderings of the same subtractions

Lesson 027 built Q by Gram–Schmidt: subtract from each new column its components along the earlier q's, then normalize. This section compares two ways of ordering those subtractions. They are the same on paper. In floating point they are not.

**Say it aloud.** Read `r_ij = q_iᵀa_j` as "r i j equals q i transpose a j". By meaning: "how far the original column j reaches along the direction q i". Read `r_ij = q_iᵀv` (the modified version) as "r i j equals q i transpose v, where v is what is left of column j so far". Say "CGS" as "classical Gram–Schmidt" and "MGS" as "modified Gram–Schmidt". The one-sentence difference to say aloud: "classical measures every component on the original column; modified measures each component on the current remainder".

**How to think about it.**

1. *What is the same?* Both loop over the columns. Both subtract, for each earlier `q_i`, a multiple of `q_i`. Both then divide by the length of what remains.
2. *What is different?* Only which vector goes into the dot product: the untouched column `a_j`, or the partly cleaned remainder v.
3. *When are the two dot products equal?* When the earlier q's are exactly perpendicular to each other. Then the pieces already subtracted contribute zero to the next dot product.
4. *When do they differ?* When the earlier q's are not exactly perpendicular, which can happen in floating point. For exactly represented standard-basis columns, both algorithms retain zero cross dot products. Modified Gram–Schmidt then removes what is really left along `q_i`, including error introduced by the earlier subtractions. Classical Gram–Schmidt removes what should have been there on paper and leaves the error in place.
5. *What is it not saying?* It is not saying modified Gram–Schmidt gives orthonormal columns to rounding level. The measurements below show it does not. It loses orthogonality more slowly.

**By hand, every step.** Use the four-by-three family A_ε with three columns `a₁ = (1, ε, 0, 0)`, `a₂ = (1, 0, ε, 0)`, `a₃ = (1, 0, 0, ε)`, and follow what a float64 computation does when ε = 10⁻⁸. One rounding rule drives everything: `1 + ε² = 1 + 10⁻¹⁶` is closer to 1 than to the next float `1 + 2.2·10⁻¹⁶`, so it is stored as 1.

*Column 1 (both methods).*

1. `‖a₁‖₂ = √(1 + ε²)`, stored as `√1 = 1`. So `q₁ = (1, ε, 0, 0)`. (On paper `q₁` is slightly shorter; the stored one is not.)

*Column 2 (both methods; there is only one earlier q).*

2. `r₁₂ = q₁ᵀa₂ = 1·1 + ε·0 = 1`.
3. `v = a₂ − 1·q₁ = (1 − 1, 0 − ε, ε − 0, 0) = (0, −ε, ε, 0)`. (On paper the first entry is `ε²/(1 + ε²)`, not 0. That is the information the rounding in step 1 removed.)
4. `‖v‖₂ = ε√2`, so `q₂ = (0, −1, 1, 0)/√2`.

*Column 3, classical.*

5. `r₁₃ = q₁ᵀa₃ = 1`.
6. `r₂₃ = q₂ᵀa₃ = (0·1 + (−1)·0 + 1·0 + 0·ε)/√2 = 0`. (Computed from the original `a₃`, which has no component along `q₂`.)
7. `v = a₃ − 1·q₁ − 0·q₂ = (0, −ε, 0, ε)`.
8. `q₃ = (0, −1, 0, 1)/√2`.
9. Test: `q₂ᵀq₃ = ((−1)(−1) + 1·0 + 0·1)/2 = 1/2`. The two "orthonormal" vectors make an angle of 60 degrees.

*Column 3, modified.*

10. `r₁₃ = q₁ᵀa₃ = 1`, then `v = a₃ − q₁ = (0, −ε, 0, ε)`. (The same so far.)
11. `r₂₃ = q₂ᵀv = ((−1)(−ε) + 1·0)/√2 = ε/√2`. (Computed from the remainder v, which does have a component along `q₂`: the damage from step 3.)
12. `v ← v − (ε/√2) q₂ = (0, −ε, 0, ε) − (ε/2)(0, −1, 1, 0) = (0, −ε/2, −ε/2, ε)`.
13. `‖v‖₂ = ε√(1/4 + 1/4 + 1) = ε√(3/2)`, so `q₃ = (0, −1, −1, 2)/√6`.
14. Test: `q₂ᵀq₃ = ((−1)(−1) + 1·(−1) + 0)/(√2·√6) = 0`. Perpendicular.

One changed dot product (step 6 against step 11) separates a 30-degree departure from orthogonality from zero departure in this simplified hand calculation: the angle is 60 degrees instead of 90. The floating-point MGS result below has a remaining dot product of `1.110e-16`, not exactly zero.

Now the exact-arithmetic proof that the two coefficients agree, with the hypothesis marked:

1. Before the i-th subtraction, modified Gram–Schmidt holds `v = a_j − Σ_(l<i) r_lj q_l`. (What has been subtracted so far.)
2. `q_iᵀv = q_iᵀa_j − Σ_(l<i) r_lj (q_iᵀq_l)`. (Distribute the dot product.)
3. `= q_iᵀa_j − Σ_(l<i) r_lj · 0`. (**Hypothesis "the earlier q's are exactly orthonormal" used here:** `q_iᵀq_l = 0` for `l ≠ i`.)
4. `= q_iᵀa_j`. The modified coefficient equals the classical one.

Drop the hypothesis and step 3 fails: in the hand calculation, `q₁ᵀq₂ = −ε/√2 ≠ 0`, and the two methods part ways.

**In Python, line by line.** Plain Python lists and loops, on the same ε = 10⁻⁸.

<!-- run:067-16 -->
```python
import math

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def classical_gram_schmidt(columns):
    qs = []
    for a in columns:
        coefficients = [dot(q, a) for q in qs]            # every coefficient from the ORIGINAL column a
        v = list(a)
        for r, q in zip(coefficients, qs):
            v = [vi - r * qi for vi, qi in zip(v, q)]
        norm = math.sqrt(dot(v, v))
        qs.append([vi / norm for vi in v])
    return qs

def modified_gram_schmidt(columns):
    qs = []
    for a in columns:
        v = list(a)
        for q in qs:
            r = dot(q, v)                                 # coefficient from the CURRENT remainder v
            v = [vi - r * qi for vi, qi in zip(v, q)]
        norm = math.sqrt(dot(v, v))
        qs.append([vi / norm for vi in v])
    return qs

eps = 1e-8
columns = [[1.0, eps, 0.0, 0.0], [1.0, 0.0, eps, 0.0], [1.0, 0.0, 0.0, eps]]
print("1 + eps*eps == 1:", 1.0 + eps * eps == 1.0)
for name, method in [("classical", classical_gram_schmidt), ("modified ", modified_gram_schmidt)]:
    q1, q2, q3 = method(columns)
    print(name, "q2 =", [round(t, 4) for t in q2])
    print(name, "q3 =", [round(t, 4) for t in q3])
    print(name, f"q1.q2 = {dot(q1, q2): .3e}   q1.q3 = {dot(q1, q3): .3e}   q2.q3 = {dot(q2, q3): .3e}")
```
<!-- out:067-16 -->
```text
1 + eps*eps == 1: True
classical q2 = [0.0, -0.7071, 0.7071, 0.0]
classical q3 = [0.0, -0.7071, 0.0, 0.7071]
classical q1.q2 = -7.071e-09   q1.q3 = -7.071e-09   q2.q3 =  5.000e-01
modified  q2 = [0.0, -0.7071, 0.7071, 0.0]
modified  q3 = [0.0, -0.4082, -0.4082, 0.8165]
modified  q1.q2 = -7.071e-09   q1.q3 = -4.082e-09   q2.q3 =  1.110e-16
```

Line by line:

- `dot(a, b)` is the dot product of two lists.
- In `classical_gram_schmidt`, the line `coefficients = [dot(q, a) for q in qs]` computes every coefficient from the original column `a` before any subtraction happens. The loop under it then subtracts them all.
- In `modified_gram_schmidt`, the line `r = dot(q, v)` is inside the loop: it uses the current remainder `v`, which the previous pass of the loop has already changed.
- `norm = math.sqrt(dot(v, v))` and `qs.append([vi / norm for vi in v])` normalize and store the new direction.
- `columns` lists the three columns of the matrix (each inner list is one column, four entries long).
- The first output line confirms the rounding rule: `1 + eps*eps == 1` is `True`.
- Classical: `q3 = [0, −0.7071, 0, 0.7071]` and `q2.q3 = 5.000e-01`, hand step 9.
- Modified: `q3 = [0, −0.4082, −0.4082, 0.8165]`, which is `(0, −1, −1, 2)/√6`, and `q2.q3 = 1.110e-16`, hand step 14 up to rounding.
- Both methods show `q1.q2 = −7.071e-09`, which is `−ε/√2`: neither method repairs the non-orthogonality of `q₁` and `q₂`. Modified Gram–Schmidt is better, not perfect.

Now NumPy, over a range of ε > 0, with Householder as the third method. The columns defined above form A_ε. The next section derives its exact condition number, `κ₂(A_ε) = √(3 + ε²)/ε`; the program below evaluates that formula in float64.

<!-- run:067-17 -->
```python
import numpy as np

def cgs(A):
    m, n = A.shape
    Q = np.zeros((m, n)); R = np.zeros((n, n))
    for j in range(n):
        R[:j, j] = Q[:, :j].T @ A[:, j]        # all coefficients from the original column
        v = A[:, j] - Q[:, :j] @ R[:j, j]
        R[j, j] = np.linalg.norm(v)
        Q[:, j] = v / R[j, j]
    return Q, R

def mgs(A):
    m, n = A.shape
    Q = np.zeros((m, n)); R = np.zeros((n, n))
    for j in range(n):
        v = A[:, j].copy()
        for i in range(j):
            R[i, j] = Q[:, i] @ v              # coefficient from the current remainder
            v -= R[i, j] * Q[:, i]
        R[j, j] = np.linalg.norm(v)
        Q[:, j] = v / R[j, j]
    return Q, R

def defect(Q):
    return np.linalg.norm(Q.T @ Q - np.eye(Q.shape[1]), "fro")

print("   eps     kappa_2(A)    CGS defect   MGS defect   Householder defect")
for k in range(1, 9):
    eps = 10.0 ** -k
    A = np.array([[1.0, 1.0, 1.0], [eps, 0, 0], [0, eps, 0], [0, 0, eps]])
    kappa = np.sqrt(3 + eps**2) / eps          # evaluate the formula derived in the next section
    Qc, _ = cgs(A); Qm, _ = mgs(A); Qh, _ = np.linalg.qr(A)
    print(f"  1e-{k}    {kappa:9.2e}    {defect(Qc):9.2e}    {defect(Qm):9.2e}    {defect(Qh):9.2e}")
print("unit roundoff u =", 2.0 ** -53)
```
<!-- out:067-17 -->
```text
   eps     kappa_2(A)    CGS defect   MGS defect   Householder defect
  1e-1     1.73e+01     1.79e-14     2.51e-15     7.47e-16
  1e-2     1.73e+02     2.58e-12     3.65e-14     6.66e-16
  1e-3     1.73e+03     4.07e-11     5.76e-14     4.46e-16
  1e-4     1.73e+04     3.20e-09     4.53e-13     3.16e-16
  1e-5     1.73e+05     6.76e-08     9.57e-13     2.33e-16
  1e-6     1.73e+06     7.26e-05     1.03e-10     4.40e-16
  1e-7     1.73e+07     1.88e-02     2.66e-09     5.45e-16
  1e-8     1.73e+08     7.07e-01     1.15e-08     3.52e-16
unit roundoff u = 1.1102230246251565e-16

```

Line by line:

- `cgs(A)`: `R[:j, j] = Q[:, :j].T @ A[:, j]` computes all j coefficients of column j at once, from the original column `A[:, j]`. `Q[:, :j]` is the block of columns already built. `v = A[:, j] - Q[:, :j] @ R[:j, j]` subtracts all components in one matrix-vector product.
- `mgs(A)`: `v = A[:, j].copy()` takes an owned copy; inside `for i in range(j):`, `R[i, j] = Q[:, i] @ v` uses the current v and `v -= R[i, j] * Q[:, i]` updates it in place.
- `defect(Q)` is `‖QᵀQ − I‖` in the Frobenius norm. `np.linalg.norm(M, "fro")` is that norm; NumPy's documentation gives it as `||A||_F = [sum_{i,j} abs(a_{i,j})^2]^{1/2}`.
- The loop builds `A_ε` for ε = 10⁻¹ down to 10⁻⁸, evaluates the condition-number formula derived in the next section, and prints the three defects.

Read the table downward. The Householder column stays between `2e-16` and `8e-16` in every row. The modified column grows from `2.5e-15` to `1.2e-08`: roughly the unit roundoff `1.1e-16` times the condition number (`1.1e-16 × 1.7e8 ≈ 1.9e-8` in the last row). The classical column grows from `1.8e-14` to `0.71`: roughly the unit roundoff times the condition number squared, until it stops near 1 (in the row ε = 10⁻⁴, `1.11e-16 × (1.73e4)² ≈ 3.3e-8` (two significant digits in the result), and the measured value is `3.2e-09`, under that product). These are measurements on one family of matrices, not a theorem.

**Picture.** Both axes are logarithmic. The horizontal axis is the condition number of `A_ε`: columns closer to dependent are further right. The vertical axis is the orthogonality defect. Look at the three dotted grey guide lines first, labelled at the right: `u`, `u·κ` and `u·κ²`. Then find the three measured curves: blue triangles (Householder) lie along the flat `u` line; orange squares (modified Gram–Schmidt) follow the `u·κ` line; red circles (classical Gram–Schmidt) follow the `u·κ²` line and reach 1 at the right edge. The curves use different markers and line styles as well as colours. Conclude that on this family the three methods differ by whole powers of the condition number.

![Log-log plot of the orthogonality defect against the condition number for classical Gram–Schmidt, modified Gram–Schmidt and Householder, with guide lines u, u times kappa and u times kappa squared](../../figures/067_orthogonality_loss.png)

**Common mistake.** In a second orthogonalization pass, overwriting R's entries with the new coefficients. The second pass finds small corrections `s_ij`; the column equation `a_j = Σ r_ij q_i` needs the total removed along each `q_i`, which is the first-pass coefficient plus the correction. So the update is `R[i, j] += s_ij`. Writing `R[i, j] = s_ij` keeps Q fine and breaks `QR = A`: the reconstruction error becomes as large as the original coefficients. How to notice: check `‖QR − A‖`, not only `‖QᵀQ − I‖`.

**Why a researcher cares.** Orthogonalizing a set of nearly parallel vectors is common in practice: iterative eigenvalue methods, orthogonal weight parametrizations, and building a basis for a set of feature directions all do it. If your own loop uses the classical ordering, the table above says two basis vectors can meet at 60 degrees, a 30-degree departure from orthogonality, while every individual step looks innocent. The check costs one line, `np.linalg.norm(Q.T @ Q - np.eye(n))`, and the safe default is the library routine: the main tutorial takes its orthonormal bases from `torch.linalg.qr` (lines 264, 278 and 284 of [code/11_linear_algebra_lora.py](../../../code/11_linear_algebra_lora.py)), a library QR routine, and never builds a basis with a hand-written Gram–Schmidt loop.

## A nearly dependent family has an exact sensitivity calculation

The browser uses the four-by-three family

```text
A_ε=[1 1 1],     ε>0.
    [ε 0 0]
    [0 ε 0]
    [0 0 ε]
```

The lower block εI makes all three columns independent. Its Gram matrix is `A_εᵀA_ε=11ᵀ+ε²I`, where 1=(1,1,1)ᵀ. Acting on 1 gives `(3+ε²)1`. Acting on any vector perpendicular to 1 gives ε² times that vector. Thus the eigenvalues are 3+ε², ε², ε², and the singular values are `√(3+ε²), ε, ε`. Consequently

```text
κ₂(A_ε)=√(3+ε²)/ε.
```

This is an exact family formula, not a numerical SVD result. As ε shrinks the columns approach the same vector, though they remain exactly independent for every ε>0. The Gram matrix condition number is κ₂(A_ε)². Forming AᵀA can therefore put the small independent directions on a squared scale; even an accurately implemented solver cannot recover a diagonal ε² increment that was rounded out when the Gram matrix was formed.

Choose an intended parameter θ⋆=(1,−2,3). The vector

```text
n_ε=(−ε,1,1,1)/√(3+ε²)
```

has unit length and is orthogonal to each design column: the dot product is `−ε+ε=0` before normalization. For intended observations `b=A_εθ⋆+t n_ε`, exact least squares has unique minimizer θ⋆ and residual length |t|. This provides an analytic reference even when t≠0.

However, a program forms b in floating-point arithmetic. For small ε, small tail coordinates can be added to order-one noise and partly lost. Parameter disagreement with θ⋆ then includes **input formation error** as well as solver error. A reference solve on the stored A,b addresses the latter problem more directly; it cannot restore the intended real inputs. The project distinguishes these comparisons.

### Step by step: the family A_ε, its condition number, and the cost of forming AᵀA

**Say it aloud.** Read `A_εᵀA_ε = 11ᵀ + ε²I` as "A epsilon transpose A epsilon equals the all-ones matrix plus epsilon squared times the identity". Here `1` in bold-face usage means the column vector of ones, and `11ᵀ` ("one one transpose") is the 3-by-3 matrix with every entry 1. Read `κ₂(A_ε) = √(3 + ε²)/ε` as "kappa two of A epsilon equals the square root of three plus epsilon squared, over epsilon". By meaning: "the largest stretch divided by the smallest stretch; it grows like root three over epsilon as the columns close up". Say "the Gram matrix has the condition number squared", and say why: "its eigenvalues are the squares of A's singular values".

**How to think about it.**

1. *What kind of object is `A_ε`?* A 4-by-3 matrix for each positive number ε: a one-parameter family. All three columns start with 1; each has its own ε lower down.
2. *What varies and what is fixed?* ε varies. The shape and the pattern are fixed.
3. *Are the columns independent?* Yes for every ε > 0, because the lower 3-by-3 block is `εI`, which is invertible. They are nearly dependent when ε is small: all three are close to `(1, 0, 0, 0)`.
4. *How do I get singular values without a computer?* Singular values of A are the square roots of the eigenvalues of `AᵀA` (lesson 028). So find the eigenvalues of the 3-by-3 Gram matrix.
5. *What breaks when the Gram matrix is formed in floats?* Its diagonal entries are `1 + ε²`. If `ε² < 1.1·10⁻¹⁶`, that sum is stored as 1, and the stored Gram matrix is the all-ones matrix, which has rank 1. The information that made the columns independent is gone before any solver runs.
6. *What is it not saying?* It is not saying the problem is unsolvable in floats. A itself stores ε exactly enough. Only the squared form loses it.

**By hand, every step.** The Gram matrix.

1. Entry (i, j) of `AᵀA` is the dot product of column i with column j. (Definition of the matrix product with a transpose.)
2. Column i with itself: `1·1 + ε·ε = 1 + ε²`. (Each column has one 1 and one ε.)
3. Column i with a different column j: `1·1 + 0 = 1`. (The ε entries are in different rows, so their products are zero.)
4. So `AᵀA = [[1 + ε², 1, 1], [1, 1 + ε², 1], [1, 1, 1 + ε²]] = 11ᵀ + ε²I`.

Its eigenvalues.

5. Apply it to `1 = (1, 1, 1)`: `11ᵀ1 = 1·(1ᵀ1) = 3·1`, and `ε²I·1 = ε²·1`. So the result is `(3 + ε²)·1`: an eigenvector with eigenvalue `3 + ε²`.
6. Apply it to any z with `1ᵀz = 0`, for example `z = (1, −1, 0)`: `11ᵀz = 1·(1ᵀz) = 0`, and `ε²Iz = ε²z`. So the result is `ε²z`: an eigenvector with eigenvalue `ε²`.
7. The vectors perpendicular to `1` form a two-dimensional space, so `ε²` is an eigenvalue twice. Total: three eigenvalues `3 + ε²`, `ε²`, `ε²`.
8. Singular values of A: the positive square roots, `√(3 + ε²)`, `ε`, `ε`.
9. `κ₂(A_ε) = √(3 + ε²)/ε`. For ε = 10⁻⁴: `√(3.00000001)/10⁻⁴ ≈ 1.732·10⁴`.
10. `κ₂(AᵀA) = (3 + ε²)/ε² = κ₂(A_ε)²`. For ε = 10⁻⁴: `≈ 3·10⁸`.

Check with a concrete number, ε = 1: `AᵀA = [[2, 1, 1], [1, 2, 1], [1, 1, 2]]`. Times `(1, 1, 1)` gives `(4, 4, 4) = 4·(1, 1, 1)`, and `3 + 1 = 4`. Times `(1, −1, 0)` gives `(2 − 1, 1 − 2, 1 − 1) = (1, −1, 0) = 1·(1, −1, 0)`, and `ε² = 1`.

The left-null vector `n_ε = (−ε, 1, 1, 1)/√(3 + ε²)`:

11. Dot with column 1, before normalizing: `(−ε)·1 + 1·ε + 0 + 0 = 0`. Columns 2 and 3 work the same way.
12. Squared length of the numerator: `ε² + 1 + 1 + 1 = 3 + ε²`. Dividing by its square root gives length 1.

So `b = A_εθ⋆ + t n_ε` is "an exact fit plus a piece of length |t| that no choice of parameters can reach", and the exact minimizer is `θ⋆` with residual length `|t|`.

**In Python, line by line.** SymPy for the exact statements, NumPy for what a float computation stores.

<!-- run:067-18 -->
```python
import numpy as np
import sympy as sp

e = sp.symbols("epsilon", positive=True)
A = sp.Matrix([[1, 1, 1], [e, 0, 0], [0, e, 0], [0, 0, e]])
G = A.T * A
print("exact Gram matrix A^T A =", G.tolist())
print("exact eigenvalues {value: multiplicity}:", G.eigenvals())
ones = sp.Matrix([1, 1, 1]); across = sp.Matrix([1, -1, 0])
print("G (1,1,1)  =", list(sp.expand(G * ones)), "= (3 + eps^2) (1,1,1)")
print("G (1,-1,0) =", list(sp.expand(G * across)), "= eps^2 (1,-1,0)")

for eps in [1e-4, 1e-8]:
    Af = np.array([[1.0, 1.0, 1.0], [eps, 0, 0], [0, eps, 0], [0, 0, eps]])
    Gf = Af.T @ Af
    singular_values = np.linalg.svd(Af, compute_uv=False)
    print(f"eps = {eps:g}")
    print("   stored diagonal of A^T A minus 1:", (np.diag(Gf) - 1.0).tolist())
    print("   singular values of A:", " ".join(f"{s:.6e}" for s in singular_values))
    print(f"   kappa_2(A) = {singular_values[0] / singular_values[-1]:.3e}   formula {np.sqrt(3 + eps * eps) / eps:.3e}")
    print("   rank of A:", np.linalg.matrix_rank(Af), "   rank of the stored A^T A:", np.linalg.matrix_rank(Gf))
```
<!-- out:067-18 -->
```text
exact Gram matrix A^T A = [[epsilon**2 + 1, 1, 1], [1, epsilon**2 + 1, 1], [1, 1, epsilon**2 + 1]]
exact eigenvalues {value: multiplicity}: {epsilon**2 + 3: 1, epsilon**2: 2}
G (1,1,1)  = [epsilon**2 + 3, epsilon**2 + 3, epsilon**2 + 3] = (3 + eps^2) (1,1,1)
G (1,-1,0) = [epsilon**2, -epsilon**2, 0] = eps^2 (1,-1,0)
eps = 0.0001
   stored diagonal of A^T A minus 1: [9.99999993922529e-09, 9.99999993922529e-09, 9.99999993922529e-09]
   singular values of A: 1.732051e+00 1.000000e-04 1.000000e-04
   kappa_2(A) = 1.732e+04   formula 1.732e+04
   rank of A: 3    rank of the stored A^T A: 3
eps = 1e-08
   stored diagonal of A^T A minus 1: [0.0, 0.0, 0.0]
   singular values of A: 1.732051e+00 1.000000e-08 1.000000e-08
   kappa_2(A) = 1.732e+08   formula 1.732e+08
   rank of A: 3    rank of the stored A^T A: 1
```

Line by line:

- `e = sp.symbols("epsilon", positive=True)` creates a symbol that SymPy treats as an unknown positive number.
- `G = A.T * A` is the exact Gram matrix; it prints as the matrix of step 4.
- `G.eigenvals()` returns a dictionary from each eigenvalue to its multiplicity: `{epsilon**2 + 3: 1, epsilon**2: 2}`, steps 5 to 7.
- The two `G * …` lines are the hand checks of steps 5 and 6.
- In the loop, `Af` is the float matrix and `Gf = Af.T @ Af` is the float Gram matrix. `np.diag(Gf) - 1.0` prints what is left of ε² on the diagonal after storage. For ε = 10⁻⁴ it prints `9.99999993922529e-09`: the true value is `1e-08`, and only about eight digits of it survived the addition to 1. For ε = 10⁻⁸ it prints `0.0` three times: nothing survived.
- `np.linalg.svd(Af, compute_uv=False)` returns the singular values only. They match the formula: `1.732051`, `ε`, `ε`.
- `np.linalg.matrix_rank` counts singular values above a tolerance. For ε = 10⁻⁸ it reports rank 3 for A and rank 1 for the stored `AᵀA`.

Now the least-squares comparison as ε shrinks. The reference is computed by exact rational elimination on the stored inputs, then rounded to float64 on return. This removes input formation error from the comparison, but the reported discrepancies still include reference rounding and rounding in the norm. The function name and docstring below describe its exact intermediate solve, not the precision of its returned array.

**Follow one elimination.** An augmented matrix stores coefficients to the left of the vertical bar and the right-hand side to its right. Start with `[[0, 2 | 4], [2, 3 | 8]]`. Use one-based row and column numbers here, with Python indices in parentheses. In column 1 (index 0), `next(...)` finds row 2 (index 1) because its pivot is 2. Swap to get `[[2, 3 | 8], [0, 2 | 4]]`. Divide row 1 by its pivot 2: `[[1, 3/2 | 4], [0, 2 | 4]]`. Eliminate column 1 from row 2 by subtracting zero times row 1; it stays unchanged. At the next pivot, divide row 2 by 2 to get `[0, 1 | 2]`. Subtract `3/2` times row 2 from row 1: `[1, 0 | 1]`. The final two right-hand entries are the solution `(1, 2)`. Each loop in the program does these same moves with fractions.

<!-- run:067-19 -->
```python
from fractions import Fraction as F
import numpy as np

def exact_least_squares(A, b):
    """Exact minimizer for the STORED float inputs: solve A^T A x = A^T b in rational arithmetic."""
    m, n = A.shape
    Af = [[F(float(t)) for t in row] for row in A]
    bf = [F(float(t)) for t in b]
    M = [[sum(Af[k][i] * Af[k][j] for k in range(m)) for j in range(n)]
         + [sum(Af[k][i] * bf[k] for k in range(m))] for i in range(n)]
    for k in range(n):                                    # Gauss-Jordan elimination, exact
        p = next(i for i in range(k, n) if M[i][k] != 0)
        M[k], M[p] = M[p], M[k]
        M[k] = [t / M[k][k] for t in M[k]]
        for i in range(n):
            if i != k:
                M[i] = [a - M[i][k] * c for a, c in zip(M[i], M[k])]
    return np.array([float(M[i][n]) for i in range(n)])

def rel_err(x, ref):
    return np.linalg.norm(x - ref) / np.linalg.norm(ref)

def attempt(f):
    try:
        return f()
    except np.linalg.LinAlgError as e:
        return str(e)

theta_star = np.array([1.0, -2.0, 3.0])
print("   eps    kappa_2     QR         lstsq      normal eq. solve   inv(A^T A) A^T b")
for k in range(1, 9):
    eps = 10.0 ** -k
    A = np.array([[1.0, 1.0, 1.0], [eps, 0, 0], [0, eps, 0], [0, 0, eps]])
    b = A @ theta_star                                     # formed in float64, then FIXED as the stored input
    ref = exact_least_squares(A, b)
    Q, R = np.linalg.qr(A)
    by_qr = np.linalg.solve(R, Q.T @ b)
    by_lstsq = np.linalg.lstsq(A, b, rcond=None)[0]
    G, h = A.T @ A, A.T @ b
    by_normal = attempt(lambda: np.linalg.solve(G, h))
    by_inverse = attempt(lambda: np.linalg.inv(G) @ h)
    cells = [f"{rel_err(x, ref):.1e}" if not isinstance(x, str) else x
             for x in [by_qr, by_lstsq, by_normal, by_inverse]]
    print(f"  1e-{k}   {np.sqrt(3 + eps * eps) / eps:8.1e}   {cells[0]:9}  {cells[1]:9}  {cells[2]:17}  {cells[3]}")
```
<!-- out:067-19 -->
```text
   eps    kappa_2     QR         lstsq      normal eq. solve   inv(A^T A) A^T b
  1e-1    1.7e+01   1.2e-16    3.6e-16    4.2e-15            1.1e-14
  1e-2    1.7e+02   6.1e-16    5.4e-16    3.8e-13            4.7e-13
  1e-3    1.7e+03   5.9e-17    1.5e-16    1.1e-10            1.4e-10
  1e-4    1.7e+04   1.7e-16    4.6e-16    4.4e-09            6.8e-09
  1e-5    1.7e+05   1.9e-16    1.9e-16    2.2e-11            3.6e-07
  1e-6    1.7e+06   6.6e-17    1.2e-16    1.3e-04            9.7e-05
  1e-7    1.7e+07   3.6e-16    5.4e-16    4.8e-03            4.1e-03
  1e-8    1.7e+08   1.9e-16    2.7e-16    Singular matrix    Singular matrix
```

Line by line:

- `exact_least_squares(A, b)` converts every stored float to the fraction it exactly equals (`F(float(t))`), builds the normal equations `AᵀAx = Aᵀb` in fractions, and solves them by Gauss–Jordan elimination (lesson 024) with no rounding. Forming `AᵀA` is harmless in exact arithmetic; the danger is only in floats. The entries of M are then the true rational minimizer for the numbers the computer holds. The return expression `float(M[i][n])` rounds each component to float64. Thus `ref` is a rounded reference. For ε = 0.1 in this run, QR’s discrepancy against it is about `1.2234e-16`; retaining the fractions gives a squared relative error of about `2.4202e-32`. Taking its square root gives a relative error of about `1.5557e-16` (five significant digits in both values).
- `rel_err(x, ref)` is `‖x − ref‖₂/‖ref‖₂`.
- `attempt(f)` calls a function and, if NumPy raises `LinAlgError`, returns the error's message as text instead of stopping. `lambda: …` is a small unnamed function.
- `b = A @ theta_star` forms the observations in float64. From here on A and b are "the stored inputs".
- `by_qr`: thin QR, then `np.linalg.solve(R, Q.T @ b)` solves the small triangular system.
- `by_lstsq`: the library's least-squares routine.
- `by_normal`: forms `G = AᵀA` and `h = Aᵀb` in floats, then calls `np.linalg.solve(G, h)`.
- `by_inverse`: computes `np.linalg.inv(G)` and multiplies.

Read the table. The QR and `lstsq` columns have printed values between `5.9e-17` and `6.1e-16` in every row: agreement with the rounded reference near float64 roundoff at every ε. The normal-equation column starts at `4.2e-15` (in this output) and reaches `4.8e-03` at ε = 10⁻⁷: with κ ≈ 1.7·10⁷, this is about half a percent relative discrepancy. (The row ε = 10⁻⁵ shows `2.2e-11`, better than its neighbours: rounding errors are not monotone, and one lucky row is not a trend.) At ε = 10⁻⁸ both Gram-matrix routes stop with `Singular matrix`: the stored `AᵀA` is the all-ones matrix. The explicit-inverse column is of the same size as the normal-equation solve in most rows and worse at ε = 10⁻⁵ (`3.6e-07` against `2.2e-11`).

**On another machine.** The error columns of rows ε = 10⁻¹ to 10⁻⁷ belong to the machine that printed this table, an x86_64 processor (the 64-bit Intel and AMD family), on 2026-12-08. Why another processor prints other digits there, step by step. (1) `np.linalg.qr`, `lstsq`, `solve`, `inv` and the products `A.T @ A`, `A.T @ b` are long chains of sums of products, carried out by a compiled library whose inner loops are written separately for each processor family. On another processor the same products can be added in another order, or a product and a sum can be done as one fused multiply-add (`a·b + c` with one rounding at the end instead of two). (2) Every operation rounds its result to the nearest float, so a different order gives results that differ in the last bit, a relative change of about `u = 1.1·10⁻¹⁶`. (3) The solve then multiplies that change by the condition number of the matrix it works on: about κ for QR and `lstsq`, which work on A, and about κ² for the two Gram-matrix routes. At ε = 10⁻⁴, κ ≈ 1.7·10⁴ and κ² ≈ 3·10⁸, so a last-bit change can move the normal-equation error by about `u·κ² ≈ 3.3·10⁻⁸`: more than the error itself. That is why the two machines agree on the size of each error and not on its digits. On 2026-12-08 an aarch64 processor (the 64-bit ARM family), with the same NumPy version, printed for example:

| ε | normal eq. solve, x86_64 | normal eq. solve, aarch64 | `inv(A^T A) A^T b`, x86_64 | `inv(A^T A) A^T b`, aarch64 |
|---|---|---|---|---|
| `1e-1` | `4.2e-15` | `4.9e-15` | `1.1e-14` | `8.5e-15` |
| `1e-4` | `4.4e-09` | `5.0e-09` | `6.8e-09` | `2.0e-09` |
| `1e-5` | `2.2e-11` | `2.2e-11` | `3.6e-07` | `5.7e-07` |
| `1e-7` | `4.8e-03` | `4.8e-03` | `4.1e-03` | `2.1e-03` |

Its QR and `lstsq` columns also changed in some rows (QR `8.9e-17` instead of `1.2e-16` at ε = 10⁻¹), and stayed between `5.9e-17` and `6.1e-16`. The κ column and the last row, `Singular matrix` twice, were identical. What is the same on both machines: QR and `lstsq` stay at full float64 accuracy, below `u·κ` in every row; every Gram-matrix error is below `u·κ²`; the normal-equation error reaches `4.8e-03` at ε = 10⁻⁷; the row ε = 10⁻⁵ is the lucky one (`2.2e-11`) on both; the explicit inverse is worse than `solve` there by four powers of ten on both. What does not carry over: the digits of the other rows, and which of the two Gram-matrix routes is better in a given row (at ε = 10⁻⁴ the inverse is worse on one machine and better on the other). So the sentence "of the same size in most rows" is the safe reading, and the first value of the normal-equation column is marked "in this output".

One honest limit of this table: on this family the QR error does not grow with κ at all, which is better than the general expectation (error of order κ times the unit roundoff). The family is very structured. The plot below and the investigation at the end of the lesson use random matrices with chosen singular values, where the QR error does grow, in proportion to κ.

**Picture.** Both axes are logarithmic. The horizontal axis is the condition number of a random 12-by-3 design whose singular values range from 1 to 1/κ. The vertical axis compares computed parameters with a float64-rounded version of the exact rational minimizer for the stored inputs. The title’s "reference solved in exact fractions" describes the solve before that conversion. Look first at the dotted guides `u·κ` and `u·κ²` (the latter capped at 1). The QR curve grows more slowly overall than the two Gram-matrix curves. Individual points scatter; the guides show growth scales, not bounds or exact errors. Gaps mark failed solves. The dashed line marks the warning scale where `u·κ² = 1`. The trend is the conclusion shared by the recorded x86_64 and aarch64 runs. The digits of individual errors and their ranking in a particular row depend on the machine; do not infer a fixed number of correct digits from this picture.

![Recorded log-log parameter discrepancies against a rounded rational reference: QR grows more slowly overall than the two Gram-matrix routes; dotted lines show the u times kappa and u times kappa squared scales](../../figures/067_ls_error.png)

**Common mistake.** Judging a solver by comparing its answer with the `θ⋆` used to generate b. That comparison mixes two things: the solver's error and the rounding that happened when `b = A @ theta_star` was computed. The lesson calls the second "input formation error". The repair used above: fix the stored A and b, and compare with an exact or higher-precision minimizer of those stored inputs. If you cannot do that, say which reference you used.

**Why a researcher cares.** "Why does numerical code call `lstsq` or `solve` and never `inv`?" The table is the measured answer for least squares. Three facts, each visible above. (1) Forming `AᵀA` squares the condition number and can erase small directions through rounding before the solve. The amount lost depends on the input and arithmetic; squaring κ is a warning, not a fixed count of lost digits. (2) The explicit inverse is worse than `solve` in some printed rows and better in others: at ε = 10⁻⁶, `9.7e-05 < 1.3e-04`; at ε = 10⁻⁷, `4.1e-03 < 4.8e-03`. The table does not establish a universal ranking. Computing the whole inverse also does work that a single solve does not need. (3) `lstsq` and QR work on A directly. This matters in practice wherever features are correlated, which is the normal state of neural-network activations. The course's ridge-regression fixture, line 46 of [code/ml/ml1.py](../../../code/ml/ml1.py), does use the normal-equations form `np.linalg.solve(X.T@X + np.diag([0., 1.]), X.T@y)`: acceptable there because the matrix is 2-by-2 and well conditioned, and because the added penalty raises the smallest eigenvalue. [Section 6 of the classical ML foundations](../../../tutorial/00_classical_ml_foundations.md) explains the penalty. Problem 6 at the end of this lesson measures how much a penalty improves the conditioning, and what the augmented least-squares form of ridge regression looks like.

## Five measurements answer five different questions

Define a Frobenius norm by `‖M‖F²=Σ_ij M_ij²`. It is convenient for inspecting all matrix entries. Cauchy–Schwarz applied to each row gives `‖Mx‖₂²≤‖M‖F²‖x‖₂²`, so `‖M‖₂≤‖M‖F`. This permits a Frobenius defect bound to control an induced-norm defect, although it need not be sharp.

| Measurement | Definition | What it addresses |
| --- | --- | --- |
| relative reconstruction | `η_rec=‖Q̂R̂−A‖F/‖A‖F` | Factors reproduce this stored design, if A≠0. |
| orthogonality defect | `η_orth=‖Q̂ᵀQ̂−I‖F` | Computed columns approximate orthonormal coordinates. |
| residual length | `‖r̂‖₂`, where `r̂=b−Aθ̂` | This parameter's data mismatch, which may be irreducible. |
| stationarity | `‖Aᵀr̂‖₂` or `‖Aᵀr̂‖₂/(‖A‖F‖r̂‖₂)` | Approximate orthogonality of the residual to the design columns. |
| parameter discrepancy | `‖θ̂−θ_ref‖₂/‖θ_ref‖₂` | Agreement with a specified nonzero reference parameter. |

The reference may be an analytic intended minimizer, a high-precision minimizer for stored inputs, or another computed solve. State which. Two binary64 solvers agreeing is useful evidence, but neither becomes an exact oracle merely through agreement.

For A=0 the relative reconstruction denominator is zero; use an absolute norm or report the relative metric undefined. For r̂=0 the scaled stationarity denominator is zero; the unscaled expression is exactly zero in real arithmetic, but the ratio is undefined. A zero reference parameter similarly makes relative parameter discrepancy undefined. Do not silently replace any of these denominators by one and retain the original name of the metric.

Computing a diagnostic matrix product and its norm also rounds. A displayed number is generally an observed check, not a rigorously enclosed exact error. In particular, a small reconstruction error does not ensure small orthogonality defect. The least-squares proof uses both A=QR and QᵀQ=I.

In exact arithmetic, stationarity is sufficient for optimality: for any h,

```text
‖b−A(θ+h)‖₂² = ‖r−Ah‖₂²
              = ‖r‖₂²−2hᵀAᵀr+‖Ah‖₂².
```

If Aᵀr=0, every change adds a nonnegative squared norm. With full column rank it adds a positive amount whenever h≠0. A small computed stationarity number needs conditioning and rounding context before it becomes a parameter error statement.

### Step by step: five numbers, computed on one example, and what each can and cannot tell you

**Say it aloud.** Read `‖M‖F` as "the Frobenius norm of M": square every entry, add, take the square root. Read `η_rec = ‖Q̂R̂ − A‖F/‖A‖F` as "eta rec equals the Frobenius norm of Q hat R hat minus A, over the Frobenius norm of A". By meaning: "how far the computed factors are from reproducing the stored matrix, as a fraction of the matrix's size". Read `η_orth = ‖Q̂ᵀQ̂ − I‖F` as "eta orth equals the Frobenius norm of Q hat transpose Q hat minus the identity". By meaning: "how far the computed columns are from being orthonormal". Read `Aᵀr̂` as "A transpose r hat": the dot product of each column of A with the residual. Say "stationarity", meaning "the residual is perpendicular to every column". Do not say "the error is ten to the minus sixteen" without saying which of the five it is.

**How to think about it.** For each measurement ask three questions: what is compared with what, what is the denominator, and which claim does a small value support?

1. *Reconstruction.* Compares the product `Q̂R̂` with A. Denominator: the size of A. A small value supports "these factors multiply back to A". It says nothing about whether `Q̂` has orthonormal columns: `A = A·I` reconstructs perfectly with a "Q" that is A itself.
2. *Orthogonality defect.* Compares `Q̂ᵀQ̂` with I. No denominator (I has entries of size 1). A small value supports "multiplying a parameter-space vector by `Q̂` approximately preserves its length". The full square `Q_fᵀ` preserves observation-space lengths in the exact derivation. Thin `Qᵀ` instead discards the perpendicular component: `‖z‖₂² = ‖Qᵀz‖₂² + ‖Q_⊥ᵀz‖₂²`. In the carried example, `z = (1, −2, 2)/3` has squared length 1 but `Qᵀz = ((−2 + 4 − 2)/9, (2 + 2 − 4)/9) = (0, 0)`.
3. *Residual length.* The size of `b − Aθ̂`. It can be large for the best possible θ, if the data do not lie in the column space. So a large value is not evidence of a bad solver, and a small value is not evidence of accurate parameters.
4. *Stationarity.* The size of `Aᵀr̂`. Zero exactly at a minimizer. A small computed value needs conditioning before it says anything about θ.
5. *Parameter discrepancy.* Compares `θ̂` with a reference. It is the only one of the five that speaks about the parameters directly, and it is only as good as the reference.

**By hand, every step.** Use the hand example `A = [[2, −4], [2, 1], [1, 3]]`, `b = (1, 2, 3)`, exact minimizer `θ_ref = (17/15, 2/5)`, and a trial vector `θ̂ = (1, 0)`.

The Frobenius norm first, on a small matrix. For `M = [[1, 2], [3, 4]]`:

1. Square the entries: 1, 4, 9, 16.
2. Add: `1 + 4 + 9 + 16 = 30`.
3. `‖M‖F = √30 ≈ 5.477`.

For A: `4 + 16 + 4 + 1 + 1 + 9 = 35`, so `‖A‖F = √35 ≈ 5.916`.

Residual length for `θ̂ = (1, 0)`:

4. `Aθ̂` is 1 times column 1 plus 0 times column 2: `(2, 2, 1)`.
5. `r̂ = b − Aθ̂ = (1 − 2, 2 − 2, 3 − 1) = (−1, 0, 2)`.
6. `‖r̂‖₂ = √(1 + 0 + 4) = √5 ≈ 2.236`. (The minimum possible is 1, from the earlier section.)

Stationarity:

7. `Aᵀr̂`, first entry: column 1 of A dot `r̂` = `2·(−1) + 2·0 + 1·2 = 0`.
8. Second entry: column 2 dot `r̂` = `(−4)(−1) + 1·0 + 3·2 = 4 + 6 = 10`.
9. `‖Aᵀr̂‖₂ = 10`. Scaled: `10/(√35·√5) = 10/√175 ≈ 0.756`. Not small: `θ̂` is not a minimizer.

Parameter discrepancy:

10. `δ = θ̂ − θ_ref = (1 − 17/15, 0 − 2/5) = (−2/15, −2/5)`.
11. `‖δ‖₂² = 4/225 + 36/225 = 40/225 = 8/45`.
12. `‖θ_ref‖₂² = 289/225 + 36/225 = 325/225 = 13/9`.
13. Ratio: `√((8/45)/(13/9)) = √(8/65) ≈ 0.351`.

Now the lesson's proof that stationarity is sufficient for optimality, slowed down. Claim: if `Aᵀr = 0` for `r = b − Aθ`, then no other parameter vector `θ + h` has a smaller misfit.

1. `b − A(θ + h) = (b − Aθ) − Ah = r − Ah`. (Distribute A over the sum.)
2. `‖r − Ah‖₂² = (r − Ah)ᵀ(r − Ah)`. (Squared length is the dot product with itself.)
3. `= rᵀr − rᵀAh − (Ah)ᵀr + (Ah)ᵀ(Ah)`. (Expand the product: four terms.)
4. `(Ah)ᵀr = hᵀAᵀr`, and `rᵀAh` is the same number (a 1-by-1 matrix equals its transpose). So the two middle terms combine to `−2hᵀAᵀr`.
5. `= ‖r‖₂² − 2hᵀ(Aᵀr) + ‖Ah‖₂²`.
6. **Hypothesis `Aᵀr = 0` used here:** the middle term is zero. So `‖b − A(θ + h)‖₂² = ‖r‖₂² + ‖Ah‖₂² ≥ ‖r‖₂²`.
7. **Hypothesis "full column rank" used here:** `Ah = 0` only when `h = 0`, so for every `h ≠ 0` the inequality is strict, and the minimizer is unique.

Check the identity in step 5 with the numbers above, taking `θ = θ_ref` and `h = δ`: `‖r̂‖₂² = 5`; `‖r‖₂² = 1`; `Aδ = (4/3, −2/3, −4/3)` with `‖Aδ‖₂² = 16/9 + 4/9 + 16/9 = 4`; and `1 + 4 = 5`. It holds.

**In Python, line by line.** Plain Python fractions confirm every number of the hand calculation.

<!-- run:067-31 -->
```python
from fractions import Fraction as F
import math

A = [[F(2), F(-4)], [F(2), F(1)], [F(1), F(3)]]
b = [F(1), F(2), F(3)]
theta_ref = [F(17, 15), F(2, 5)]          # the exact minimizer from the hand calculation
theta_hat = [F(1), F(0)]                  # a trial parameter vector

def times(M, x):
    return [sum(M[i][j] * x[j] for j in range(len(x))) for i in range(len(M))]

def transpose_times(M, y):
    return [sum(M[i][j] * y[i] for i in range(len(M))) for j in range(len(M[0]))]

def sq(x):
    return sum(t * t for t in x)

r_hat = [bi - fi for bi, fi in zip(b, times(A, theta_hat))]
g = transpose_times(A, r_hat)
delta = [h - s for h, s in zip(theta_hat, theta_ref)]
frob_sq = sum(t * t for row in A for t in row)

print("||A||_F^2 =", frob_sq)
print("r_hat =", [str(t) for t in r_hat], "  ||r_hat||^2 =", sq(r_hat))
print("A^T r_hat =", [str(t) for t in g], "  ||A^T r_hat||^2 =", sq(g))
print("scaled stationarity =", round(math.sqrt(sq(g) / (frob_sq * sq(r_hat))), 6))
print("delta =", [str(t) for t in delta], "  ||delta||^2 =", sq(delta), "  ||theta_ref||^2 =", sq(theta_ref))
print("relative parameter discrepancy =", round(math.sqrt(sq(delta) / sq(theta_ref)), 6))
print("A delta =", [str(t) for t in times(A, delta)], "  ||A delta||^2 =", sq(times(A, delta)))
print("SSE(theta_hat) - SSE(theta_ref) =", sq(r_hat) - 1)
```
<!-- out:067-31 -->
```text
||A||_F^2 = 35
r_hat = ['-1', '0', '2']   ||r_hat||^2 = 5
A^T r_hat = ['0', '10']   ||A^T r_hat||^2 = 100
scaled stationarity = 0.755929
delta = ['-2/15', '-2/5']   ||delta||^2 = 8/45   ||theta_ref||^2 = 13/9
relative parameter discrepancy = 0.350823
A delta = ['4/3', '-2/3', '-4/3']   ||A delta||^2 = 4
SSE(theta_hat) - SSE(theta_ref) = 4
```

Line by line:

- `times(M, x)` is the matrix-vector product; `transpose_times(M, y)` is `Mᵀy`, computed by summing over the rows i for each column j, without building the transpose.
- `sq(x)` is the squared two-norm, kept exact. Square roots are taken only at the end, with `math.sqrt`, for the two printed ratios.
- The output lines give the squared Frobenius norm of A (just after hand step 3), hand steps 4 to 13, and the final check: `‖A‖F² = 35`, `r̂ = (−1, 0, 2)`, `Aᵀr̂ = (0, 10)`, scaled stationarity `0.755929`, discrepancy `0.350823`, `‖Aδ‖² = 4`, and the excess sum of squares 4.

Now NumPy, on a hard case: the nearly dependent family at ε = 10⁻⁸ with a residual of length 1, solved through three different QR factorizations. All five measurements are printed for each.

<!-- run:067-20 -->
```python
from fractions import Fraction as F
import numpy as np

def cgs(A):
    m, n = A.shape
    Q = np.zeros((m, n)); R = np.zeros((n, n))
    for j in range(n):
        R[:j, j] = Q[:, :j].T @ A[:, j]
        v = A[:, j] - Q[:, :j] @ R[:j, j]
        R[j, j] = np.linalg.norm(v)
        Q[:, j] = v / R[j, j]
    return Q, R

def mgs(A):
    m, n = A.shape
    Q = np.zeros((m, n)); R = np.zeros((n, n))
    for j in range(n):
        v = A[:, j].copy()
        for i in range(j):
            R[i, j] = Q[:, i] @ v
            v -= R[i, j] * Q[:, i]
        R[j, j] = np.linalg.norm(v)
        Q[:, j] = v / R[j, j]
    return Q, R

def exact_least_squares(A, b):
    m, n = A.shape
    Af = [[F(float(t)) for t in row] for row in A]
    bf = [F(float(t)) for t in b]
    M = [[sum(Af[k][i] * Af[k][j] for k in range(m)) for j in range(n)]
         + [sum(Af[k][i] * bf[k] for k in range(m))] for i in range(n)]
    for k in range(n):
        p = next(i for i in range(k, n) if M[i][k] != 0)
        M[k], M[p] = M[p], M[k]
        M[k] = [t / M[k][k] for t in M[k]]
        for i in range(n):
            if i != k:
                M[i] = [a - M[i][k] * c for a, c in zip(M[i], M[k])]
    return np.array([float(M[i][n]) for i in range(n)])

M = np.array([[1.0, 2.0], [3.0, 4.0]])
print("Frobenius norm of M:", np.linalg.norm(M, "fro"), "  sqrt(30) =", np.sqrt(30.0))
print("two-norm of M      :", np.linalg.norm(M, 2))

eps = 1e-8
A = np.array([[1.0, 1.0, 1.0], [eps, 0, 0], [0, eps, 0], [0, 0, eps]])
b = A @ np.array([1.0, -2.0, 3.0]) + np.array([-eps, 1.0, 1.0, 1.0]) / np.sqrt(3 + eps * eps)
reference = exact_least_squares(A, b)
print("float64-rounded rational minimizer for stored A, b:", reference)

print("method        reconstruct  orthogonality  residual   stationarity  parameter")
for name, factor in [("classical GS", cgs), ("modified GS ", mgs), ("Householder ", np.linalg.qr)]:
    Q, R = factor(A)
    theta = np.linalg.solve(R, Q.T @ b)
    r = b - A @ theta
    eta_rec = np.linalg.norm(Q @ R - A, "fro") / np.linalg.norm(A, "fro")
    eta_orth = np.linalg.norm(Q.T @ Q - np.eye(3), "fro")
    stationarity = np.linalg.norm(A.T @ r) / (np.linalg.norm(A, "fro") * np.linalg.norm(r))
    parameter = np.linalg.norm(theta - reference) / np.linalg.norm(reference)
    print(f"{name}   {eta_rec:.1e}      {eta_orth:.1e}        {np.linalg.norm(r):.6f}   {stationarity:.1e}       {parameter:.1e}")
```
<!-- out:067-20 -->
```text
Frobenius norm of M: 5.477225575051661   sqrt(30) = 5.477225575051661
two-norm of M      : 5.464985704219043
float64-rounded rational minimizer for stored A, b: [ 1. -2.  3.]
method        reconstruct  orthogonality  residual   stationarity  parameter
classical GS   8.3e-26      7.1e-01        1.000000   1.8e-16       6.8e-01
modified GS    1.4e-25      1.2e-08        1.000000   1.3e-16       4.4e-01
Householder    2.9e-24      3.5e-16        1.000000   9.5e-17       3.5e-09

```

Line by line:

- The first two printed lines check the Frobenius norm of `[[1, 2], [3, 4]]` against `√30`, and show the two-norm `5.465`, which is smaller, as the lesson's inequality `‖M‖₂ ≤ ‖M‖F` requires. `np.linalg.norm(M, 2)` for a matrix is, in the words of NumPy's documentation, the "2-norm (largest sing. value)".
- `b = A @ θ⋆ + n_ε` adds the unit left-null vector, so the exact residual has length 1.
- `reference = exact_least_squares(A, b)` is the float64-rounded rational-arithmetic minimizer for the stored inputs. It prints as `[1, −2, 3]` to the digits shown.
- For each method: `theta = np.linalg.solve(R, Q.T @ b)` is the QR least-squares recipe; `r = b - A @ theta` is the residual; the next four lines are the definitions from the lesson's table.

Read the table one column at a time.

- *Reconstruction*: printed values range from `8.3e-26` to `2.9e-24` across the three methods. All are far below `1e-16`: every method reproduces A almost exactly.
- *Orthogonality*: `0.71` for classical Gram–Schmidt, `1.2e-08` for modified, `3.5e-16` for Householder.
- *Residual*: `1.000000` for all three, to six decimals.
- *Stationarity*: about `1e-16` for all three.
- *Parameter*: `0.68` for classical, `0.44` for modified, `3.5e-09` for Householder.

So all three answers have tiny reconstruction and stationarity values and the same residual to six decimals, although two parameter discrepancies are of order one. Those checks do not expose the large parameter errors. Only the orthogonality defect and the parameter discrepancy show the difference. Why is the modified Gram–Schmidt answer so poor when its defect is only `1.2e-08`? The recipe computes `c₁ = Q̂ᵀb`. An error of size δ in `c₁` becomes an error of up to `δ/σ_min` in θ, and here `σ_min = ε = 10⁻⁸`. A defect of `10⁻⁸` divided by `10⁻⁸` is of order 1. The Householder answer has error `3.5e-09`, which is `10⁻¹⁶`-sized errors divided by the same `10⁻⁸`.

**Common mistake.** Reporting "the factorization is accurate to `1e-25`" from the reconstruction error and then using Q as if it were orthonormal. The classical Gram–Schmidt row is the counterexample: reconstruction `8.3e-26`, orthogonality defect `0.71`, parameters wrong by 68 percent. How to notice: always print both numbers. The repair: check `‖QᵀQ − I‖` before using any identity that depends on orthonormal columns, and use a Householder-based routine when the columns may be nearly dependent.

**Why a researcher cares.** In machine learning the analogue of "residual" is the training loss, and the analogue of "parameters" is the weights. The table shows three solutions with the same loss to six decimals and the same gradient-like quantity near `1e-16`, whose weights differ by order 1. When the features are nearly dependent, losses that differ can print the same rounded value. This is why "the loss matched" is not evidence that two training runs found the same weights, and why interpretability work that reads individual weights of a linear probe has to check the conditioning of the feature matrix first. The main tutorial's [Chapter 20, section 20.7](../../../tutorial/20_inside_a_trained_transformer.md) on probing warns that "a strong probe can find structure the model never uses"; nearly dependent features can make a probe’s unique least-squares weights highly sensitive to small changes. Exact dependence can make them nonunique. For this family, `‖A_εh‖₂² = (h₁ + h₂ + h₃)² + ε²(h₁² + h₂² + h₃²) > 0` for nonzero h and ε > 0. Thus the exact objective strictly increases away from its unique minimizer, even if the increase disappears in the printed loss.

## A small residual need not mean a small parameter error

Let θ⋆ be the exact unique least-squares minimizer for the specified full-column-rank A,b, and put δ=θ̂−θ⋆. Its exact residual r⋆ is orthogonal to col(A). Pythagoras gives

```text
‖b−Aθ̂‖₂²=‖r⋆‖₂²+‖Aδ‖₂²,
σ_min(A)‖δ‖₂≤‖Aδ‖₂.
```

Thus knowing the excess squared residual gives a parameter bound only after division by σ_min. When σ_min is tiny, a small excess objective can hide a large parameter discrepancy. If the minimum residual itself is large, an almost unchanged total residual can conceal even more.

A hand example is `A=diag(1,ε)`, b=(1,ε), θ⋆=(1,1). The parameter θ̂=(1,0) is distance one from θ⋆, but its residual length is ε and `Aᵀr̂=(0,ε²)`. Both measurements become tiny while the missed second parameter remains one unit wrong. There is no contradiction: moving the second parameter changes outputs only on the ε scale.

For a simpler sensitivity statement suppose b=Aθ⋆ exactly, and perturb only b by Δb while holding A fixed. The new exact least-squares parameters obey `Δθ=R⁻¹QᵀΔb`. Because `‖QᵀΔb‖₂≤‖Δb‖₂` and R has the same nonzero singular values as A,

```text
‖Δθ‖₂≤‖Δb‖₂/σ_min(A).
```

If θ⋆≠0 and b≠0, using `‖b‖₂≤‖A‖₂‖θ⋆‖₂` yields

```text
‖Δθ‖₂/‖θ⋆‖₂≤κ₂(A) ‖Δb‖₂/‖b‖₂.
```

The relative formula just stated assumes an exact-fit starting b and perturbation in b only. General noisy least-squares perturbation analysis, perturbing A, and rank changes require additional terms and hypotheses; we do not reuse this formula without them.

### Step by step: from residual to parameter error, and the factor that sits between them

**Say it aloud.** Read `δ = θ̂ − θ⋆` as "delta equals theta hat minus theta star": the parameter error. Read `‖b − Aθ̂‖₂² = ‖r⋆‖₂² + ‖Aδ‖₂²` as "the squared misfit at theta hat equals the smallest possible squared misfit plus the squared length of A delta". By meaning: "any extra misfit is exactly the size of the output change caused by the parameter error". Read `σ_min(A)‖δ‖₂ ≤ ‖Aδ‖₂` as "sigma min of A times the length of delta is at most the length of A delta". By meaning: "A shrinks no vector by more than the factor sigma min". Read `‖Δθ‖₂ ≤ ‖Δb‖₂/σ_min(A)` as "the change in theta is at most the change in b divided by sigma min".

**How to think about it.**

1. *Which quantity do I have, and which do I want?* I can compute residuals (outputs). I want a statement about parameters (inputs to A).
2. *What connects them?* The map A. Going from parameters to outputs multiplies by A. Going back divides by how much A stretches. The least stretch is `σ_min`.
3. *What is the worst case?* A parameter error δ pointing along the direction that A shrinks most. Then `‖Aδ‖ = σ_min‖δ‖`: a big δ makes a tiny change in output.
4. *So what does a small excess residual prove?* `‖δ‖ ≤ √(excess SSE)/σ_min`. With `σ_min = 10⁻⁸`, an excess of `10⁻¹⁶` still allows `‖δ‖ = 1`.
5. *What is it not saying?* It is not saying the parameter error is large whenever `σ_min` is small. It is an upper bound: it says the residual cannot rule a large error out.

**By hand, every step.** The lesson's example with ε = 1/1000: `A = diag(1, 1/1000)`, `b = (1, 1/1000)`, `θ⋆ = (1, 1)`, `θ̂ = (1, 0)`.

1. `Aθ⋆ = (1·1, (1/1000)·1) = (1, 1/1000) = b`. So `r⋆ = (0, 0)`: an exact fit.
2. `Aθ̂ = (1·1, (1/1000)·0) = (1, 0)`.
3. `r̂ = b − Aθ̂ = (0, 1/1000)`. Length `1/1000`.
4. `Aᵀr̂ = (1·0, (1/1000)(1/1000)) = (0, 1/1000000)`. Length `10⁻⁶`.
5. `δ = θ̂ − θ⋆ = (0, −1)`. Length 1.
6. `Aδ = (0, −1/1000)`. Length `1/1000`.
7. Pythagoras: `‖r̂‖² = 10⁻⁶` and `‖r⋆‖² + ‖Aδ‖² = 0 + 10⁻⁶`. Equal.
8. The bound: `σ_min = 1/1000` (the smaller diagonal entry), so `‖δ‖ ≤ ‖Aδ‖/σ_min = (1/1000)/(1/1000) = 1`. The actual `‖δ‖` is 1: the bound is attained. This is the worst case of point 3.

Now on the hand example of the earlier sections, where the numbers are less special: `θ̂ = (1, 0)` had `‖Aδ‖ = 2` and `‖δ‖ = √(8/45) ≈ 0.4216`. With `σ_min ≈ 2.9131`, the bound says `‖δ‖ ≤ 2/2.9131 ≈ 0.6866`. True, and not attained, because this δ does not point along A's weakest direction.

The proof of `‖Δθ‖₂ ≤ ‖Δb‖₂/σ_min(A)`, one move per line. Setting: A is fixed, has full column rank, and `A = QR` is its thin factorization. The least-squares parameters for a right-hand side b are `θ = R⁻¹Qᵀb`.

1. For `b + Δb` the parameters are `R⁻¹Qᵀ(b + Δb) = R⁻¹Qᵀb + R⁻¹QᵀΔb`. (The formula is linear in b.)
2. So `Δθ = R⁻¹QᵀΔb`. (Subtract.)
3. `‖QᵀΔb‖₂ ≤ ‖Δb‖₂`. (`QᵀΔb` holds the coordinates of the part of `Δb` inside the column space; dropping the part outside cannot lengthen a vector.)
4. `‖R⁻¹y‖₂ ≤ ‖y‖₂/σ_min(R)` for every y. (The largest stretch of `R⁻¹` is one over the smallest stretch of R.)
5. `σ_min(R) = σ_min(A)`. (`AᵀA = RᵀQᵀQR = RᵀR`, so A and R have the same singular values. **Orthonormal columns of Q used here.**)
6. Combine 2, 4, 3, 5: `‖Δθ‖₂ ≤ ‖QᵀΔb‖₂/σ_min(A) ≤ ‖Δb‖₂/σ_min(A)`.

**In Python, line by line.** Plain Python fractions for the diagonal example, then NumPy to try the bound on a thousand random perturbations.

<!-- run:067-21 -->
```python
from fractions import Fraction as F
import numpy as np

eps = F(1, 1000)
A = [[F(1), F(0)], [F(0), eps]]
b = [F(1), eps]
theta_star = [F(1), F(1)]
theta_hat = [F(1), F(0)]

def residual(theta):
    return [b[i] - sum(A[i][j] * theta[j] for j in range(2)) for i in range(2)]

r_star, r_hat = residual(theta_star), residual(theta_hat)
delta = [h - s for h, s in zip(theta_hat, theta_star)]
A_delta = [sum(A[i][j] * delta[j] for j in range(2)) for i in range(2)]
print("residual at theta_star:", [str(t) for t in r_star])
print("residual at theta_hat :", [str(t) for t in r_hat])
print("delta = theta_hat - theta_star:", [str(t) for t in delta])
print("A delta:", [str(t) for t in A_delta])
print("||r_hat||^2 =", sum(t * t for t in r_hat), "  ||r_star||^2 + ||A delta||^2 =",
      sum(t * t for t in r_star) + sum(t * t for t in A_delta))
print("A^T r_hat:", [str(sum(A[i][j] * r_hat[i] for i in range(2))) for j in range(2)])
print("sigma_min = eps =", eps, "  bound ||delta|| <= ||A delta|| / sigma_min =", (eps / eps))

# The sensitivity bound ||d theta|| <= ||d b|| / sigma_min, tried on 1000 random perturbations (NumPy).
rng = np.random.default_rng(0)
An = np.array([[2.0, -4.0], [2.0, 1.0], [1.0, 3.0]])
sigma_min = np.linalg.svd(An, compute_uv=False)[-1]
worst = 0.0
for _ in range(1000):
    db = rng.standard_normal(3)
    dtheta = np.linalg.lstsq(An, db, rcond=None)[0]       # least squares is linear in b
    worst = max(worst, np.linalg.norm(dtheta) * sigma_min / np.linalg.norm(db))
print("sigma_min of the 3-by-2 example:", round(float(sigma_min), 6))
print("largest ||d theta|| sigma_min / ||d b|| seen (must be <= 1):", round(worst, 6))
```
<!-- out:067-21 -->
```text
residual at theta_star: ['0', '0']
residual at theta_hat : ['0', '1/1000']
delta = theta_hat - theta_star: ['0', '-1']
A delta: ['0', '-1/1000']
||r_hat||^2 = 1/1000000   ||r_star||^2 + ||A delta||^2 = 1/1000000
A^T r_hat: ['0', '1/1000000']
sigma_min = eps = 1/1000   bound ||delta|| <= ||A delta|| / sigma_min = 1
sigma_min of the 3-by-2 example: 2.913095
largest ||d theta|| sigma_min / ||d b|| seen (must be <= 1): 0.998831
```

Line by line:

- `residual(theta)` computes `b − Aθ` for a 2-by-2 A.
- The first six printed lines are hand steps 1 to 7: the residual `(0, 1/1000)`, `δ = (0, −1)`, `Aδ = (0, −1/1000)`, both sides of Pythagoras equal to `1/1000000`, and `Aᵀr̂ = (0, 1/1000000)`.
- The line with `sigma_min` prints the bound value 1 (hand step 8).
- In the NumPy part, `rng.standard_normal(3)` draws a random perturbation `Δb`. `np.linalg.lstsq(An, db, rcond=None)[0]` is the change in the parameters caused by it: because least squares is linear in b, solving with `Δb` as the right-hand side gives `Δθ` directly.
- `worst` keeps the largest value of `‖Δθ‖·σ_min/‖Δb‖`. The inequality says this ratio never exceeds 1. The largest seen in 1000 trials is `0.998831`: under 1, and close to it, so the bound is nearly attained by some direction.

**Picture.** The axes are the two parameters, drawn at the same scale. The grey curves are level sets of the residual length for `A = diag(1, ε)` with ε = 0.1 (large enough to draw): every point on one curve has the same residual. Look at their shape first: tall, thin ellipses, ten times as tall as wide. The blue circle is the exact minimizer `(1, 1)`. The red square `(1, 0)` and the orange triangle `(1.1, 1)` both sit on the curve "residual 0.10", so they have the same residual. Their parameter errors are 1 and 0.1. Conclude that the residual measures distance in the output, and that along the direction A shrinks (here θ₂) a large parameter move changes the output very little.

![Level curves of the residual for A equal to diag(1, 0.1): thin vertical ellipses around the minimizer (1, 1); the points (1, 0) and (1.1, 1) lie on the same level curve](../../figures/067_flat_valley.png)

**Common mistake.** Reading digits of accuracy off the residual: "the residual is `1e-12`, so the parameters are right to 12 digits". With `σ_min = 10⁻⁸` the bound allows a parameter error of `10⁻¹²/10⁻⁸ = 10⁻⁴`: an absolute bound, not a count of significant digits. Relative accuracy also needs `‖θ⋆‖₂`, and rounding in the residual needs accounting. For example, with `A = diag(1, 10⁻⁸)`, `θ⋆ = (0, 10⁻⁴)`, `b = (0, 10⁻¹²)` and `θ̂ = (0, 0)`, the residual is `10⁻¹²` but the relative parameter error is `10⁻⁴/10⁻⁴ = 1`. How to notice: compute or estimate `σ_min` (or the condition number) alongside the residual. The repair: state the bound `‖δ‖ ≤ √(excess SSE)/σ_min` with all three numbers, or compare with a trusted reference.

**Why a researcher cares.** The condition number in this section is the same one the main tutorial uses for optimization: [Chapter 17, section 17.8](../../../tutorial/17_linear_algebra_deeper.md) defines `κ(W) = σ₁/σ_min` and describes a large κ as "a long narrow valley", where "a learning rate small enough for the stiff direction is painfully slow for the flat one". The picture above is that valley for a two-parameter least-squares problem. Two consequences for research. First, along the flat direction the loss barely changes, so gradient descent moves slowly there and early stopping leaves those parameter components near their starting values. Second, two runs can reach the same loss with different weights along flat directions, so comparing weights across seeds needs the same care as comparing θ̂ with θ⋆ here.

## What a rounding argument must actually assume

Lesson 063's basic model writes `fl(a op b)=(a op b)(1+δ)`, |δ|≤u, for scoped normal-range operations under nearest rounding. For q accumulated small factors, `γ_q=qu/(1−qu)` requires qu<1. Those statements do not directly prove a Householder QR theorem. Norm evaluation, reflector construction, many dot products, updates, scaling, and input/output representation all need accounting.

We can prove a smaller useful statement exactly. Suppose a stored direction w̃ has squared length `w̃ᵀw̃=1+e`. Treat the matrix `G=I−2w̃w̃ᵀ` as an **exact real expression of those stored coordinates**, ignoring the arithmetic used to apply it. Then

```text
GᵀG−I=4e w̃w̃ᵀ,
‖GᵀG−I‖₂=4|e|(1+e).
```

The first identity follows by the same expansion as the reflector proof, retaining e. The second uses `‖wwᵀ‖₂=‖w‖₂²`: Cauchy–Schwarz gives the upper bound, and a unit vector parallel to w attains it. If w=0, both sides are zero. This calculation isolates normalization error, not all implementation error. It does not bound the additional rounding from an evaluated dot product and scaled subtraction.

Another exact conditional statement concerns composition. Suppose square real matrices G_j satisfy `‖G_jᵀG_j−I‖₂≤d_j`, d_j≥0. Let `P_k=G_k⋯G₁`, P₀=I, and `E_k=P_kᵀP_k−I`. Then

```text
E_k=P_(k−1)ᵀ(G_kᵀG_k−I)P_(k−1)+E_(k−1),
‖E_k‖₂≤d_k(1+‖E_(k−1)‖₂)+‖E_(k−1)‖₂,
‖E_k‖₂≤Π_(j=1)^k(1+d_j)−1.
```

The inequality uses `‖P_(k−1)‖₂²=‖P_(k−1)ᵀP_(k−1)‖₂≤1+‖E_(k−1)‖₂`; induction supplies the product bound. For small d_j it suggests roughly additive defect, while the exact bound retains all products. It assumes exact multiplication of the given G_j. Constructing Q through rounded updates adds errors that this statement has not bounded.

A **backward error** interpretation asks whether a computed answer exactly solves a nearby problem. If an exactly orthogonal Q and exact R satisfy `A+ΔA=QR`, the reconstruction difference ΔA is a literal perturbation whose norm can be assessed. The usual stronger QR claim supplies a dimension-dependent bound on ΔA under a stated arithmetic model and distinguishes the represented Q from an exact orthogonal factor. Our measured defects and the two conditional proofs above are not a proof of that stronger theorem for the educational implementation.

Likewise, unit roundoff times condition number is a scale warning, not a complete universal formula for actual error. Dimensions, the operations used, representation, residual geometry, overflow/underflow, and rank decisions matter.

### Step by step: two small exact statements about imperfect reflectors

The lesson does not prove a full error theorem for Householder QR. It proves two smaller facts exactly and says what they leave out. The steps below do both proofs slowly and test them with numbers.

**Say it aloud.** Read `fl(a op b) = (a op b)(1 + δ), |δ| ≤ u` as "the floating-point result of a op b equals the exact result times one plus delta, where the magnitude of delta is at most u". By meaning: "each single operation is right to a relative error of at most the unit roundoff". Read `w̃ᵀw̃ = 1 + e` as "w tilde transpose w tilde equals one plus e": e is the amount by which the stored direction's squared length misses 1. Read `GᵀG − I = 4e w̃w̃ᵀ` as "G transpose G minus the identity equals four e times w tilde w tilde transpose". Read `‖E_k‖₂ ≤ Π(1 + d_j) − 1` as "the two-norm of E k is at most the product of the one plus d j's, minus one". Say "conditional bound" for a statement that holds under listed hypotheses, and name the hypotheses.

**How to think about it.**

1. *What is being modelled, and what is not?* The first fact models one error only: the stored direction is not exactly of unit length. It treats `G = I − 2w̃w̃ᵀ` as an exact matrix built from the stored numbers. It does not model the rounding that happens when G is applied to a vector.
2. *What is the size of e in practice?* A direction normalized in float64 has `|e|` of a few units of u. The snippet below measures one: `1.52u`.
3. *What does the second fact add?* It follows the defect through a product of several imperfect matrices. Each factor contributes its own defect `d_j`; the total is at most `Π(1 + d_j) − 1`, which for small `d_j` is close to the sum `d₁ + d₂ + …`.
4. *What would break the argument?* Using the bound for a Q that was formed by rounded matrix products. The proof multiplies the given matrices exactly.
5. *What is it not saying?* Neither fact is a stability theorem for a complete Householder QR program. The lesson says what such a theorem must account for: every norm, dot product, update and scaling, under a stated arithmetic model.

**By hand, every step.** First fact. Let `w̃ᵀw̃ = 1 + e` and `G = I − 2w̃w̃ᵀ`.

1. `Gᵀ = G`. (I and `w̃w̃ᵀ` are symmetric.)
2. `GᵀG = (I − 2w̃w̃ᵀ)(I − 2w̃w̃ᵀ) = I − 4w̃w̃ᵀ + 4w̃(w̃ᵀw̃)w̃ᵀ`. (The same expansion as in the reflector proof.)
3. `= I − 4w̃w̃ᵀ + 4(1 + e)w̃w̃ᵀ`. (**Here `w̃ᵀw̃ = 1 + e` replaces the earlier `wᵀw = 1`.**)
4. `= I + 4e w̃w̃ᵀ`. (`−4 + 4(1 + e) = 4e`.)
5. So `GᵀG − I = 4e w̃w̃ᵀ`.
6. `‖w̃w̃ᵀ‖₂ = ‖w̃‖₂² = 1 + e`. (For any unit x, `‖w̃(w̃ᵀx)‖₂ = |w̃ᵀx|‖w̃‖₂ ≤ ‖w̃‖₂²` by Cauchy–Schwarz, with equality when x points along `w̃`.)
7. `‖GᵀG − I‖₂ = 4|e|(1 + e)`.

With numbers: take `w̃ = 1.1·(3/5, 4/5) = (33/50, 44/50)`, a direction 10 percent too long.

8. `w̃ᵀw̃ = (33² + 44²)/50² = (1089 + 1936)/2500 = 3025/2500 = 121/100`. So `e = 21/100`.
9. `4e w̃w̃ᵀ`, entry (1, 1): `4·(21/100)·(33/50)² = (84/100)(1089/2500) = 91476/250000 = 22869/62500`.
10. `4|e|(1 + e) = 4·(21/100)·(121/100) = 10164/10000 = 2541/2500 = 1.0164`.

Second fact. Let `P_k = G_k P_(k−1)` and `E_k = P_kᵀP_k − I`.

1. `P_kᵀP_k = P_(k−1)ᵀ G_kᵀ G_k P_(k−1)`. (Transpose of a product reverses the order.)
2. Write `G_kᵀG_k = I + (G_kᵀG_k − I)`. Then `P_kᵀP_k = P_(k−1)ᵀP_(k−1) + P_(k−1)ᵀ(G_kᵀG_k − I)P_(k−1)`. (Distribute.)
3. Subtract I: `E_k = E_(k−1) + P_(k−1)ᵀ(G_kᵀG_k − I)P_(k−1)`.
4. Norms: `‖E_k‖₂ ≤ ‖E_(k−1)‖₂ + ‖P_(k−1)‖₂² d_k`. (Triangle inequality, and `‖XᵀYX‖₂ ≤ ‖X‖₂²‖Y‖₂`.)
5. `‖P_(k−1)‖₂² = ‖P_(k−1)ᵀP_(k−1)‖₂ = ‖I + E_(k−1)‖₂ ≤ 1 + ‖E_(k−1)‖₂`.
6. So `1 + ‖E_k‖₂ ≤ (1 + ‖E_(k−1)‖₂)(1 + d_k)`. (Add 1 to both sides of step 4 and factor.)
7. Start from `E₀ = 0` and apply step 6 k times: `1 + ‖E_k‖₂ ≤ Π_(j=1)^k (1 + d_j)`.

Here is the product inequality used in step 4. By the induced-norm definition, `‖ABz‖₂ ≤ ‖A‖₂‖Bz‖₂ ≤ ‖A‖₂‖B‖₂‖z‖₂`. Take the maximum over vectors z of length 1 to get `‖AB‖₂ ≤ ‖A‖₂‖B‖₂`. Apply it twice: `‖XᵀYX‖₂ ≤ ‖Xᵀ‖₂‖YX‖₂ ≤ ‖Xᵀ‖₂‖Y‖₂‖X‖₂`. To justify `‖Xᵀ‖₂ = ‖X‖₂`, write the real SVD from lesson 028 as `X = UΣVᵀ`. Transposing gives `Xᵀ = VΣᵀUᵀ`. The square orthogonal factors preserve length. Both Σ and Σᵀ stretch most by the same largest diagonal entry, even when Σ is rectangular. Thus X and Xᵀ have the same largest stretch, which is their induced two-norm. This gives `‖XᵀYX‖₂ ≤ ‖X‖₂²‖Y‖₂`.

For `d₁ = 0.01` and `d₂ = 0.02` (the lesson's exercise 13): `(1.01)(1.02) − 1 = 1.0302 − 1 = 0.0302`, slightly more than the sum 0.03.

**In Python, line by line.** Fractions for the first fact, NumPy for the norm and for the product bound.

<!-- run:067-22 -->
```python
from fractions import Fraction as F
import numpy as np

# A stored "unit" direction that is 10 percent too long: w = 1.1 * (3/5, 4/5).
w = [F(33, 50), F(44, 50)]
e = sum(t * t for t in w) - 1
G = [[F(int(i == j)) - 2 * w[i] * w[j] for j in range(2)] for i in range(2)]
GtG_minus_I = [[sum(G[k][i] * G[k][j] for k in range(2)) - F(int(i == j)) for j in range(2)] for i in range(2)]
claimed = [[4 * e * w[i] * w[j] for j in range(2)] for i in range(2)]
print("w.w =", sum(t * t for t in w), "  e =", e)
print("G^T G - I   =", [[str(t) for t in row] for row in GtG_minus_I])
print("4 e w w^T   =", [[str(t) for t in row] for row in claimed])
print("identity holds exactly:", GtG_minus_I == claimed)
print("4|e|(1+e) =", 4 * abs(e) * (1 + e), "=", float(4 * abs(e) * (1 + e)))
print("two-norm measured by NumPy:", round(float(np.linalg.norm(np.array(GtG_minus_I, dtype=float), 2)), 12))

# Composition: multiply three imperfect reflectors in float64; compare with the exact-product bound.
rng = np.random.default_rng(1)
P = np.eye(4)
bound = 1.0
print(" k    d_k         ||E_k||_2    product bound")
for k in range(1, 4):
    w = rng.standard_normal(4)
    w = w / np.linalg.norm(w) * (1.0 + 0.01 * k)       # squared length (1 + 0.01 k)^2, not 1
    Gk = np.eye(4) - 2.0 * np.outer(w, w)
    d = np.linalg.norm(Gk.T @ Gk - np.eye(4), 2)
    P = Gk @ P
    bound *= 1.0 + d
    E = np.linalg.norm(P.T @ P - np.eye(4), 2)
    print(f" {k}   {d:.6f}    {E:.6f}     {bound - 1.0:.6f}    {'ok' if E <= (bound - 1.0) * (1 + 1e-12) else 'VIOLATED'}")

# How large is e for a direction that was normalized in float64? Measure it exactly.
x = [3.0, 1.0, 4.0, 1.0, 5.0]
length = sum(t * t for t in x) ** 0.5
w = [t / length for t in x]
e = sum(F(t) * F(t) for t in w) - 1            # exact, because F(t) is the stored float exactly
print("exact e for a float-normalized direction:", f"{float(e):.3e}", "=", f"{float(e) / 2.0 ** -53:.2f}", "units of u")
```
<!-- out:067-22 -->
```text
w.w = 121/100   e = 21/100
G^T G - I   = [['22869/62500', '7623/15625'], ['7623/15625', '10164/15625']]
4 e w w^T   = [['22869/62500', '7623/15625'], ['7623/15625', '10164/15625']]
identity holds exactly: True
4|e|(1+e) = 2541/2500 = 1.0164
two-norm measured by NumPy: 1.0164
 k    d_k         ||E_k||_2    product bound
 1   0.082016    0.082016     0.082016    ok
 2   0.168129    0.170891     0.263934    ok
 3   0.258435    0.423765     0.590579    ok
exact e for a float-normalized direction: 1.684e-16 = 1.52 units of u

```

Line by line:

- `w = [F(33, 50), F(44, 50)]` is the too-long direction; `e` prints as `21/100` (hand step 8).
- `G` is `I − 2w̃w̃ᵀ` in fractions; `GtG_minus_I` is `GᵀG − I`; `claimed` is `4e w̃w̃ᵀ`. The two print the same entries, beginning with `22869/62500` (hand step 9), and `identity holds exactly` is `True`.
- `4|e|(1+e)` prints `2541/2500 = 1.0164`, and `np.linalg.norm(…, 2)`, the matrix two-norm, prints `1.0164`: the formula for the norm agrees with a direct computation.
- The loop builds three directions in ℝ⁴ whose lengths are 1.01, 1.02 and 1.03, forms each `G_k`, measures its defect `d_k`, multiplies it onto the running product P, and compares `‖PᵀP − I‖₂` with the product bound. For k = 1 the two are equal (`0.082016`); for k = 2 and 3 the measured defect (`0.170891`, `0.423765`) is under the bound (`0.263934`, `0.590579`). The comparison allows a relative slack of `1e-12`, because the matrices, their product and the diagnostic norms are all computed in floats. It is a numerical illustration, not exact multiplication of the stored factors or a proof for rounded updates.
- The last three lines normalize `(3, 1, 4, 1, 5)` in float64 and compute `e = w̃ᵀw̃ − 1` exactly in fractions (`F(t)` is the stored float t with no rounding). The result is `1.684e-16`, which is `1.52` units of u. So one reflector built from a float-normalized direction has an orthogonality defect of about `4e ≈ 7·10⁻¹⁶`, before any other rounding.

**Common mistake.** Quoting "error is about u times the condition number" as if it were a theorem that covers every algorithm. The lesson's last paragraph of this section says it is "a scale warning, not a complete universal formula". The earlier table is the evidence: on the same matrices, with the same u and κ, the orthogonality defect was `u` for Householder, about `uκ` for modified Gram–Schmidt, and about `uκ²` for classical. The algorithm is part of the statement. The repair: name the algorithm, the quantity bounded, and the hypotheses.

**Why a researcher cares.** The second fact is a statement about depth: a product of k maps that each miss orthogonality by d misses by at most `(1 + d)ᵏ − 1`, which is about `kd` while `kd` is small and grows exponentially after that. The main tutorial makes the matching point about deep networks in [Chapter 17, section 17.8](../../../tutorial/17_linear_algebra_deeper.md): "each layer multiplies by up to σ₁", so norms of activations and gradients can grow with depth unless something controls them. Careful initialization and normalization layers are ways to control the per-layer factor. When you read a claim that a network "preserves norm", ask the question this section asks: per layer, or for the whole product?

## Scaling is part of the algorithm's contract

Naively squaring a large finite coordinate can overflow although a scaled norm could remain finite. For x≠0 let `s=max_i |x_i|`, z=x/s, and calculate `ρ=s√(Σ_i z_i²)`. Each |z_i|≤1; this avoids squaring the original magnitudes. The norm result itself can still exceed the largest finite number. A small x can likewise lose information if its components are subnormal.

Since multiplying v by a nonzero scalar does not change `vvᵀ/(vᵀv)`, a reflector can be built from z with `α_z=−sign(z₁)‖z‖₂` and `v=z−α_z e₁`. It applies to x as well: `Hx=−sign(z₁)‖x‖₂e₁` in exact arithmetic. Constructing from scaled z also avoids overflowing x₁+sign(x₁)ρ in the reflector direction.

The project additionally scales its design by a global maximum magnitude before factorization and restores the output scale. Scaling is mathematically valid for a nonzero scalar, but a floating-point division can underflow small components to zero when the matrix has an extreme dynamic range. The published contract must acknowledge this information loss. Bounded browser controls demonstrate local behavior and do not test every possible finite binary64 matrix.

A rank-agnostic QR factorization can return factors for dependent inputs. A solver promising a unique tall least-squares parameter needs more: m≥n and sufficient column independence. In exact arithmetic `R_ii≠0` decides independence. In floating-point arithmetic a relative test such as `|R_ii|/max_ij|R_ij|≤τ` is a **heuristic rejection policy**. Read τ as “tau”: it is a chosen nonnegative dimensionless rejection threshold, not a singular value or a theorem-derived rank. The all-zero R case needs separate rejection because that denominator is zero. This policy may reject an exactly full-rank problem, depend on column order, and fail to identify every ill-conditioned problem. It is not a theorem that the numerical rank is the count of accepted diagonal entries.

Column pivoting or SVD can provide more informative rank-revealing methods, with their own tolerance and modeling choices. They are outside this project's solver. An accepted near-singular input does not carry an accuracy guarantee, and a rejected input does not prove exact dependence.

### Step by step: norms that overflow, and a rank test that is a policy

**A correction to the text above.** The scaled-reflector paragraph uses `sign(z₁)` without specifying its value at zero. Keep the earlier opposite-sign convention: let `s_z = +1` for `z₁ ≥ 0` and `s_z = −1` for `z₁ < 0`; then `α_z = −s_z‖z‖₂`, `v = z − α_z e₁`, and `Hx = −s_z‖x‖₂e₁`. The scale `s = max_i |x_i|` is a different number. Using the usual `sign(0) = 0` would fail: for `z = (0, 1)` it gives `v = (0, 1)` and `Hz = (0, −1)`, off the first axis. The stated convention gives `v = (1, 1)` and `Hz = (−1, 0)`. Handle the zero vector before dividing by the scale.

**Say it aloud.** Read `s = max_i |x_i|` as "s equals the largest magnitude among the entries of x". Read `ρ = s√(Σ_i z_i²)` with `z = x/s` as "rho equals s times the square root of the sum of the squares of the scaled entries". By meaning: "take the common size out first, compute the norm of what is left, put the size back". Read `|R_ii|/max_ij|R_ij| ≤ τ` as "the magnitude of R i i, divided by the largest magnitude in R, is at most tau". Say "heuristic rejection policy", not "rank test": the rule decides what the program refuses, and does not compute a rank.

**How to think about it.**

1. *What can go wrong in `√(x₁² + … + x_d²)`?* The squares. A float64 holds magnitudes up to about `1.8·10³⁰⁸`. If an entry is larger than about `1.3·10¹⁵⁴`, its square is too large, although the norm itself may be representable.
2. *What is the repair?* Divide by the largest magnitude first. Every scaled entry is at most 1 in magnitude, so its square is at most 1.
3. *Does scaling change the reflector?* No. `vvᵀ/(vᵀv)` is unchanged if v is multiplied by any nonzero number: the factor appears squared on top and squared underneath.
4. *What kind of statement is the τ rule?* A choice. It compares a diagonal entry of R with the largest entry of R and rejects at or below a threshold. Someone picked the threshold.
5. *What is it not saying?* A rejection does not prove the columns are dependent. An acceptance does not prove the answer is accurate.

**By hand, every step.** The scaled norm of `x = (3·10²⁰⁰, 4·10²⁰⁰)`.

1. Naive: `x₁² = 9·10⁴⁰⁰`. This exceeds `1.8·10³⁰⁸`, so the float result is infinity. The computation fails here.
2. Scaled: `s = max(3·10²⁰⁰, 4·10²⁰⁰) = 4·10²⁰⁰`.
3. `z = x/s = (3/4, 1) = (0.75, 1)`.
4. `z₁² + z₂² = 0.5625 + 1 = 1.5625`.
5. `√1.5625 = 1.25`. (Check: `1.25² = 1.5625`.)
6. `ρ = s·1.25 = 4·10²⁰⁰·1.25 = 5·10²⁰⁰`.

Check by a different route: `(3, 4)` has length 5, and multiplying a vector by `10²⁰⁰` multiplies its length by `10²⁰⁰`.

The reflector from z: `z₁ = 0.75 ≥ 0`, so `v = (0.75 + 1.25, 1) = (2, 1)`. Then `vᵀx = 2·3·10²⁰⁰ + 4·10²⁰⁰ = 10·10²⁰⁰`, `vᵀv = 5`, coefficient `2·10·10²⁰⁰/5 = 4·10²⁰⁰`, and `Hx = x − 4·10²⁰⁰·(2, 1) = (3 − 8, 4 − 4)·10²⁰⁰ = (−5·10²⁰⁰, 0)`. In this scaled calculation, the largest intermediate magnitude is `2·10²⁰¹`, the numerator `2(vᵀx)` before division by 5; it remains within the float64 range.

**In Python, line by line.** Plain Python, with NumPy's norm for comparison.

<!-- run:067-23 -->
```python
import math
import numpy as np

x = [3e200, 4e200]

naive_sum = x[0] * x[0] + x[1] * x[1]            # each square is about 1e401: too large for a float
print("naive sum of squares:", naive_sum)
print("naive norm          :", math.sqrt(naive_sum))

s = max(abs(t) for t in x)                       # the largest magnitude
z = [t / s for t in x]                           # every |z_i| <= 1
scaled_norm = s * math.sqrt(sum(t * t for t in z))
print("s =", s, " z =", z)
print("scaled norm         :", scaled_norm)
print("math.hypot          :", math.hypot(*x))
with np.errstate(over="ignore"):                 # silence NumPy's overflow warning for this one line
    print("np.linalg.norm      :", float(np.linalg.norm(np.array(x))))

try:
    print((3e200) ** 2)
except OverflowError as e:
    print("3e200 ** 2 ->", type(e).__name__ + ":", e)

# A reflector built from the scaled z works on x too.
rho_z = math.sqrt(sum(t * t for t in z))
v = [z[0] + rho_z, z[1]]                         # z[0] > 0
c = 2.0 * (v[0] * x[0] + v[1] * x[1]) / (v[0] * v[0] + v[1] * v[1])
print("H x =", [x[0] - c * v[0], x[1] - c * v[1]])

# The heuristic rank test: reject when |R_ii| / max|R_ij| <= tau.
tau = 1e-8
for diagonal in [[1.0, 1e-3], [1.0, 1e-9], [1e-9, 1e-9]]:
    biggest = max(abs(t) for t in diagonal)
    ratios = [abs(t) / biggest for t in diagonal]
    print("R diagonal", diagonal, " ratios", ratios, " ->", "reject" if min(ratios) <= tau else "accept")
```
<!-- out:067-23 -->
```text
naive sum of squares: inf
naive norm          : inf
s = 4e+200  z = [0.75, 1.0]
scaled norm         : 4.9999999999999995e+200
math.hypot          : 4.9999999999999995e+200
np.linalg.norm      : inf
3e200 ** 2 -> OverflowError: (34, 'Numerical result out of range')
H x = [-4.9999999999999995e+200, 0.0]
R diagonal [1.0, 0.001]  ratios [1.0, 0.001]  -> accept
R diagonal [1.0, 1e-09]  ratios [1.0, 1e-09]  -> reject
R diagonal [1e-09, 1e-09]  ratios [1.0, 1.0]  -> accept
```

Line by line:

- `naive_sum = x[0] * x[0] + x[1] * x[1]` overflows: float multiplication that exceeds the range returns `inf` (infinity) without raising an error. `math.sqrt(inf)` is `inf`.
- `s = max(abs(t) for t in x)` and `z = [t / s for t in x]` are hand steps 2 and 3.
- `scaled_norm` prints `4.9999999999999995e+200`. That is one rounding unit below `5e+200`: the literal `3e200` is not exactly `3·10²⁰⁰`, and the division and multiplication each round. The relative error is about `1e-16`.
- `math.hypot(*x)` gives the same value. `*x` unpacks the list into separate arguments. Python's documentation states that `math.hypot` returns the Euclidean norm; the output shows that it does not overflow here.
- `np.linalg.norm(np.array(x))` prints `inf`. In the NumPy version installed here (2.5.4) the two-norm of a vector is computed from a sum of squares without rescaling, and NumPy emits a `RuntimeWarning: overflow encountered in dot`. The line `with np.errstate(over="ignore"):` silences that warning for this one call so that the snippet's output stays clean. This is a measured behaviour of this version, on this input.
- `(3e200) ** 2` behaves differently from `3e200 * 3e200`: the power operator raises `OverflowError: (34, 'Numerical result out of range')`. The snippet catches it and prints the type and message.
- The reflector lines build v from the scaled z and apply it to the unscaled x: `H x = [−4.9999999999999995e+200, 0.0]`, the hand result up to rounding.
- The last loop applies the τ rule with `τ = 10⁻⁸` to three diagonal matrices, whose off-diagonal entries are zero. `(1, 10⁻³)`: accept. `(1, 10⁻⁹)`: reject. `(10⁻⁹, 10⁻⁹)`: accept, because the rule is relative: both entries are equally small, so the ratio is 1.

**Common mistake.** Treating the rule's output as a fact about rank. The matrix with R-diagonal `(1, 10⁻⁹)` is exactly full rank (both entries are nonzero), and the rule rejects it. The matrix with diagonal `(10⁻⁹, 10⁻⁹)` is accepted, and it is as well conditioned as the identity: `10⁻⁹·I` has condition number 1. The rule rejects when at least one diagonal magnitude is at most `10⁻⁸` times the largest magnitude anywhere in R. For `R = [[1, 10⁹], [0, 1]]`, the diagonals are equal, but both ratios are `10⁻⁹`, so it rejects. The determinant is 1: this is still an invertible matrix. Equality with the threshold also rejects. How to notice the mistake in writing: the sentence "the matrix is rank deficient" appears where the evidence is a threshold. The repair: report the ratio and the threshold, and say "rejected by policy".

**Why a researcher cares.** Overflow in a sum of squares is the everyday failure of half-precision training: a 16-bit float holds magnitudes only up to about 65504, so a gradient norm computed as "sum of squares, then square root" overflows as soon as one entry exceeds about 256. The main tutorial's [Chapter 40, section 40.3](../../../tutorial/40_numerics_and_mixed_precision.md), "Overflow, underflow and loss scaling", treats overflow and underflow in reduced precision. Its repair, loss scaling, is this section's idea in another place: multiply by a known factor so that intermediate values stay inside the representable range, then divide the factor back out. The second half matters whenever a library hides a threshold: `numpy.linalg.lstsq` has one, its `rcond` argument, documented as the "Cut-off ratio for small singular values of a", below which singular values "are treated as zero". A solver's answer on a nearly dependent problem depends on that number. Know it, and report it.

## Python: a cancellation and sensitivity check with explicit meanings

The first half uses a norm routine on x=(1,2⁻³⁰). It prints whether the direct same-sign coordinate disappeared and whether the rationalized expression retained a nonzero coordinate. Its expected output is scoped to the checked course Python environment. The second half uses exact fractions to show a one-unit parameter discrepancy alongside small residual and stationarity values. No approximate comparison is hidden in those rational checks.

```python
from fractions import Fraction as F
from math import hypot

t = 2.0**-30
rho = hypot(1.0, t)
same = 1.0 - rho
opposite = 1.0 + rho
rationalized = -(t*t)/(1.0 + rho)
print("same-sign coordinate rounded to zero", same == 0.0)
print("opposite-sign coordinate", opposite)
print("rationalized coordinate is negative", rationalized < 0.0)

eps = F(1, 1000)
theta_star = [F(1), F(1)]
theta_hat = [F(1), F(0)]
residual = [F(0), eps]
stationarity = [F(0), eps*eps]
print("parameter discrepancy", theta_star[1] - theta_hat[1])
print("residual length", residual[1])
print("stationarity length", stationarity[1])
```

Expected output:

```text
same-sign coordinate rounded to zero True
opposite-sign coordinate 2.0
rationalized coordinate is negative True
parameter discrepancy 1
residual length 1/1000
stationarity length 1/1000000
```

`same == 0.0` asks whether this computed coordinate was erased; it does not prove the exact coordinate is zero. The exact identity proves it is negative for nonzero t. `Fraction` accepts integer numerator and denominator and retains their exact ratio. `hypot` is used as an executed norm routine, without deriving its complete internal implementation here.

### Step by step: reading the lesson's program one line at a time

**A correction to the text above.** The original program’s label `parameter discrepancy` prints an absolute error of 1. The five-measurement table defines a relative discrepancy. Here `θ̂ − θ⋆ = (0, −1)`, so the absolute norm is 1, while `‖θ⋆‖₂ = √2` and the relative discrepancy is `1/√2 ≈ 0.7071` (four decimal places). The code and its historical output stay as printed; read that label as “absolute parameter discrepancy”.

**Say it aloud.** Read `t = 2.0**-30` as "t equals two point zero to the power minus thirty". Read `rho = hypot(1.0, t)` as "rho equals the hypotenuse of one and t": the length of the vector `(1, t)`. Read `same == 0.0` as "same is equal to zero point zero": a comparison that produces `True` or `False`, not an assignment. Read `F(1, 1000)` as "the fraction one over one thousand".

**How to think about it.** The program has two halves that answer two different questions, and they use two different kinds of number on purpose. The first half asks "what does float64 do?", so it uses floats and reports what was computed. The second half asks "what is true?", so it uses fractions, where there is no rounding to argue about. Before running it, predict each of the six printed lines from the sections above: the same-sign coordinate (lost), the opposite-sign coordinate (2), the sign of the rationalized coordinate (negative), the absolute parameter discrepancy (1), the residual length (ε), and the stationarity length (ε²).

**By hand, every step.**

1. `t = 2⁻³⁰ = 1/1073741824`. A power of two, so the float holds it exactly.
2. `t·t = 2⁻⁶⁰ = 1/1152921504606846976`. Also exact.
3. Exact `ρ² = 1 + 2⁻⁶⁰`. The exact ρ is between 1 and `1 + 2⁻⁶¹`.
4. The nearest floats to that value are 1 and `1 + 2⁻⁵²`. It is nearer to 1. So `rho = 1.0`.
5. `same = 1.0 − 1.0 = 0.0`. `opposite = 1.0 + 1.0 = 2.0`.
6. `rationalized = −2⁻⁶⁰/2 = −2⁻⁶¹ = −1/2305843009213693952`. Negative, and exact, because dividing a power of two by 2 is exact.
7. Second half: `θ⋆ − θ̂ = (1, 1) − (1, 0) = (0, 1)`; second entry 1.
8. Residual for `θ̂`: `b − Aθ̂ = (1, ε) − (1, 0) = (0, ε)`; second entry `1/1000`.
9. Stationarity: `Aᵀr̂ = (0, ε·ε) = (0, 1/1000000)`.

**In Python, line by line.** The lesson's block types the residual and stationarity vectors by hand. The version below computes them from A, b and `θ̂`, and prints the intermediate values that the lesson's block does not show.

<!-- run:067-24 -->
```python
from fractions import Fraction as F
from math import hypot

t = 2.0**-30
print("t        =", t, "=", F(t))
print("t * t    =", t * t, "=", F(t * t))
rho = hypot(1.0, t)
print("rho      =", repr(rho), "  rho == 1.0:", rho == 1.0)
print("exact rho^2 = 1 + t^2 =", F(1) + F(t) * F(t))
same = 1.0 - rho
opposite = 1.0 + rho
rationalized = -(t * t) / (1.0 + rho)
print("same         =", same)
print("opposite     =", opposite)
print("rationalized =", rationalized, "=", F(rationalized))

eps = F(1, 1000)
theta_star = [F(1), F(1)]
theta_hat = [F(1), F(0)]
A = [[F(1), F(0)], [F(0), eps]]
b = [F(1), eps]
residual = [b[i] - sum(A[i][j] * theta_hat[j] for j in range(2)) for i in range(2)]
stationarity = [sum(A[i][j] * residual[i] for i in range(2)) for j in range(2)]
print("residual recomputed from A, b, theta_hat:", [str(x) for x in residual])
print("A^T residual recomputed                 :", [str(x) for x in stationarity])
print("type of eps:", type(eps).__name__, "  eps * eps =", eps * eps)
```
<!-- out:067-24 -->
```text
t        = 9.313225746154785e-10 = 1/1073741824
t * t    = 8.673617379884035e-19 = 1/1152921504606846976
rho      = 1.0   rho == 1.0: True
exact rho^2 = 1 + t^2 = 1152921504606846977/1152921504606846976
same         = 0.0
opposite     = 2.0
rationalized = -4.336808689942018e-19 = -1/2305843009213693952
residual recomputed from A, b, theta_hat: ['0', '1/1000']
A^T residual recomputed                 : ['0', '1/1000000']
type of eps: Fraction   eps * eps = 1/1000000
```

Line by line:

- `F(t)` converts the float t to the fraction it exactly equals. It prints `1/1073741824`, confirming hand step 1: this float is exactly `2⁻³⁰`.
- `repr(rho)` gives the shortest decimal string that identifies the float; it prints `1.0`, and `rho == 1.0` is `True` (hand step 4).
- `F(1) + F(t) * F(t)` is the exact `ρ²`: the fraction `1152921504606846977/1152921504606846976`, one part in `2⁶⁰` above 1.
- `same` prints `0.0` and `opposite` prints `2.0` (hand step 5).
- `F(rationalized)` prints `−1/2305843009213693952`, which is `−2⁻⁶¹` (hand step 6). So the rationalized formula returned the correctly rounded value of the true coordinate, while the direct formula returned zero.
- `residual = [b[i] - sum(A[i][j] * theta_hat[j] for j in range(2)) for i in range(2)]` computes `b − Aθ̂` row by row and prints `['0', '1/1000']`.
- `stationarity = [sum(A[i][j] * residual[i] for i in range(2)) for j in range(2)]` computes `Aᵀr̂`: for each column j it sums over the rows i. It prints `['0', '1/1000000']`.
- The last line shows that `eps` is a `Fraction` and that `eps * eps` is the exact `1/1000000`.

**Common mistake.** Writing `F(0.001)` when you mean one thousandth. `Fraction(0.001)` converts the float `0.001`, which is not exactly 1/1000, and returns a fraction with a 16-digit numerator and a power of two in the denominator. The program would still run and every later "exact" value would be exactly wrong by a little. The lesson's block writes `F(1, 1000)`, two integers, for this reason. How to notice: print the fraction once. The repair: build fractions from integers or from strings (`F("0.001")`), never from float literals, unless the stored float is what you want (as in `F(t)` above, where the point is to see the stored value).

## Translation practice

Translate “QR reconstructs the matrix accurately” into a named norm, denominator, stored input, and tolerance policy. Translate “the new coordinates preserve lengths” into `QᵀQ=I` with the right shape; say whether the statement is exact or an observed approximate check. Translate “this fit cannot be improved by moving in any model direction” into `Aᵀ(b−Aθ)=0` in exact arithmetic.

Repair “a negative R diagonal means QR failed”: QR can use negative diagonal signs consistently. Repair “the matrix is full rank because no diagonal is exactly zero in float64”: an exact-zero comparison of computed entries is not a robust rank certificate. Repair “a residual of 10⁻¹² means twelve correct parameter digits”: supply conditioning, residual geometry, representation error, and a defined reference before making any such claim.

## Exercises

1. For w=(3/5,4/5), form H=I−2wwᵀ. Calculate Hw and H(−4/5,3/5), and verify H²=I without decimal arithmetic.
2. Construct the opposite-sign reflector for x=(−3,4). Give α, v, H, and Hx. Explain why its first coordinate computation avoids subtracting two positive magnitudes.
3. Analyze x=(0,0) and x=(0,2). State valid target and identity/reflection branches. Explain why `x₁=0` is different from `x=0`.
4. Prove the axis mapping for v=x−αe₁ when α²=‖x‖₂² and v≠0. Identify exactly where the nonzero assumption permits division. Give a nonzero x for which one sign produces v=0.
5. For x=(1,t), derive the rationalized expression for the same-sign v₁ and bound its magnitude between t²/(2+|t|) and t²/2 when |t|≤1. State what a rounded zero does and does not prove.
6. For a three-by-two design, specify the shapes of H₁,H₂,Q_f,Q,Q_⊥,R,c₁,c₂. Write the reflector order for transforming A and for constructing Q_f. Explain why H₂ preserves the zeros made in column one.
7. For the line-fit example, independently multiply QR, compute Qᵀb, solve both triangular equations, and calculate residual SSE and Aᵀr. Account for the negative diagonals.
8. Suppose A has dependent columns but QR returns n orthonormal Q columns. Must QQᵀb be the best fitted output in col(A)? Give a concrete counterexample with m=n=2 and explain the failure in the triangular solve.
9. Show exact equivalence of CGS and MGS coefficients when the earlier q_i are exactly orthonormal. State why their evaluated coefficients can differ when one earlier pair has a nonzero computed dot product. Explain what a second pass must add to R.
10. Derive the three singular values of A_ε and its condition number. Verify that n_ε is a unit left-null direction. For ε=1, calculate the exact least-squares residual length when t=3 and θ⋆=(1,−2,3).
11. Use A=diag(1,10⁻⁶), b=(1,10⁻⁶), and θ̂=(1,0). Calculate parameter discrepancy, residual length, unscaled stationarity, and scaled stationarity using the Frobenius denominator. Explain why all small residual-related numbers are compatible with a one-unit parameter error.
12. Let a stored direction be w̃=(1,1), without normalization. Form G=I−2w̃w̃ᵀ. Calculate GᵀG−I and its induced two norm; reconcile the result with `4|e|(1+e)`. What mistake would arise from assuming G is orthogonal?
13. If two exact matrices have orthogonality defects at most .01 and .02, use the proved composition bound. If Q is obtained by rounded matrix updates instead, identify the additional error source excluded from that bound.
14. A solver rejects when `|R_ii|/max|R_ij|≤10⁻⁸`. Apply this rule to `R=diag(1,10⁻⁹)` and to the exact column-swapped design represented by the same diagonal magnitudes in reverse order. Does rejection prove dependence? Explain why a fixed relative threshold is a policy and why more general examples can depend on column order.
15. For an exact full-rank least-squares solution θ⋆, prove the excess-SSE identity for θ̂=θ⋆+δ and the resulting bound `‖δ‖₂≤√(SSE(θ̂)−SSE(θ⋆))/σ_min(A)`. List the information a floating-point measurement needs before this can serve as a certified parameter bound.
16. A tall solve forms AᵀA and another uses Householder QR. State why squaring the condition number is a mathematical warning about normal equations, and why it alone does not prove which implementation is more accurate on every input. Design a fair experiment with one independent reference and at least three diagnostics.

## Worked solutions

1. Here `wwᵀ=[[9,12],[12,16]]/25`, so `H=[[7,−24],[−24,−7]]/25`. Multiplication gives Hw=(−3/5,−4/5)=−w. The perpendicular unit vector z=(−4/5,3/5) satisfies wᵀz=0, so Hz=z; multiplying the entries verifies that as well. Squaring H gives diagonal `(49+576)/625=1` and off-diagonal `(-168+168)/625=0`. Thus H²=I exactly.

2. ρ=5, s=−1, α=5, and v=(−8,4). The squared norm is 80, so `H=[[-3/5,4/5],[4/5,3/5]]`. Multiplying by (−3,4) gives (5,0). The first component is `−3−5=−8`, whose magnitude is the sum three plus five; its negative sign does not cause cancellation. Writing `x₁+sρ` makes this addition-of-magnitudes structure explicit.

3. For zero x, α=0 and H=I are a valid no-op; normalization is skipped. For x=(0,2), ρ=2 and one convention chooses s=+1, α=−2, v=(2,2). This gives `H=[[0,−1],[−1,0]]` and Hx=(−2,0). Choosing the other sign gives `H=[[0,1],[1,0]]` and Hx=(2,0). A zero first entry does not make the vector's norm zero, so x₁ alone cannot decide the identity branch.

4. Expand `vᵀx=ρ²−αx₁` and `vᵀv=2(ρ²−αx₁)` using α²=ρ². Because v≠0, vᵀv>0 and division by it is legal. The coefficient `2(vᵀx)/(vᵀv)` is one, hence Hx=x−v=αe₁. With x=(5,0), α=5 gives v=0; use identity instead. The opposite sign α=−5 gives a valid nonzero reflector normal.

5. Multiply `1−√(1+t²)` by the conjugate denominator to get `−t²/(1+√(1+t²))`. Since `1≤√(1+t²)≤1+|t|`, the denominator lies between two and `2+|t|`, giving the stated bounds for the nonnegative magnitude. The upper inequality follows by squaring the nonnegative sides: `(1+|t|)²≥1+t²`. A computed zero means the floating-point evaluation lost a coordinate; the exact coordinate remains negative for t≠0. At t=0 it is exactly zero.

6. H₁,H₂,Q_f are three-by-three. Q is three-by-two, Q_⊥ three-by-one, R two-by-two, c₁ two-by-one, c₂ one-by-one. The transformed design is `H₂H₁A`; Q_f is `H₁H₂`. H₂ has an identity on row one and a two-dimensional reflection on rows two and three. Column one's active suffix is already (0,0), which remains zero under the second reflection. This is why an operation chosen for column two does not undo column one's elimination.

7. Multiplying Q's first column by −√3 gives (1,1,1). Its second column equation is `−√3q₁−√2q₂=(1,1,1)−(1,0,−1)=(0,1,2)`. Dotting b with q₁ gives −5/√3, and with q₂ gives −1/√2. The second row solves s=1/2; the first becomes a+s=5/3, giving a=7/6. Predictions are (7/6,5/3,13/6), residuals (−1/6,1/3,−1/6), SSE 1/36+1/9+1/36=1/6. The column dot products are sum zero and `0·(−1/6)+1·(1/3)+2·(−1/6)=0`. Diagonal signs agree with the chosen Q and cancel consistently in the equations.

8. No. Let `A=[[1,0],[0,0]]`, Q=I₂, R=A, and b=(0,1). These are exact QR factors with two orthonormal Q columns, but QQᵀb=b is outside col(A)=span(1,0). The actual best fitted output is (0,0), with residual (0,1). The equation Rθ=Qᵀb requires `0=1` in its second row and cannot be solved. Minimization must retain that unmatched coordinate; arbitrary extra Q directions do not become model outputs when R is singular.

9. Before MGS's i-th subtraction, `v=a_j−Σ_(l<i)r_lj q_l`. Dotting with q_i gives `q_iᵀv=q_iᵀa_j−Σ_(l<i)r_lj(q_iᵀq_l)=q_iᵀa_j` under exact orthonormality. A nonzero computed `q_iᵀq_l` makes the correction term nonzero; rounding the dot product and subtraction adds further differences. In a second pass, each new removed component has coefficient s_ij, so R_ij becomes R_ij+s_ij. Overwriting with s_ij would lose the first-pass reconstruction coefficient.

10. The all-ones direction has Gram eigenvalue 3+ε², and its two-dimensional orthogonal complement has eigenvalue ε². Taking positive square roots yields `√(3+ε²),ε,ε`; their ratio is `√(3+ε²)/ε`. The numerator of n_ε has squared length ε²+3, so normalization gives length one. Each column dot product is `−ε+ε=0`. At ε=1, κ₂=2, and b=Aθ⋆+3n_ε has exact least-squares residual 3n_ε of length three, SSE nine, and unchanged parameters θ⋆.

11. The true exact solution is (1,1); parameter discrepancy has norm one. The residual is `(0,10⁻⁶)` of length 10⁻⁶. Stationarity vector is `(0,10⁻¹²)` of length 10⁻¹². Since `‖A‖F=√(1+10⁻¹²)`, scaled stationarity is `10⁻⁶/√(1+10⁻¹²)`, near 10⁻⁶. The parameter direction e₂ changes output by only 10⁻⁶ per unit; σ_min=10⁻⁶ and κ₂=10⁶. The diagnostics describe the small output sensitivity, rather than proving parameter accuracy.

12. Squared length is two, so e=1. `G=[[-1,−2],[−2,−1]]`; its square is `[[5,4],[4,5]]`, giving `GᵀG−I=[[4,4],[4,4]]`. This matrix has eigenvalue eight along (1,1) and zero along (1,−1), so its induced two norm is eight. The formula gives `4·1·2=8`. G multiplies its normal direction by −3 rather than −1, so treating it as length-preserving would invalidate the Pythagorean least-squares decomposition.

13. The bound is `(1+.01)(1+.02)−1=.0302`, rather than just .03. It applies to the exact product of those given matrices. Rounded updates that form Q introduce arithmetic discrepancies between the computed Q and that exact product, which require a separate bound; the composition calculation alone excludes them.

14. The maximum magnitude is one. The first diagonal's ratio is one and the second is 10⁻⁹, so the rule rejects. Reversing the two diagonal magnitudes still rejects this particular diagonal example: the maximum stays one and one ratio stays 10⁻⁹. Both matrices are exactly full rank because both diagonal entries are nonzero. This illustrates rejection of an ill-conditioned but independent design, not exact dependence. For general unpivoted QR, changing column order changes successive projected remainder norms and R diagonals, so a diagonal-based decision need not be invariant under permutations. A tolerance encodes how much small-direction uncertainty the interface accepts.

15. Since r⋆ is orthogonal to col(A), `r̂=r⋆−Aδ` has squared norm `‖r⋆‖₂²+‖Aδ‖₂²`. The excess SSE is thus nonnegative and equals `‖Aδ‖₂²`. The smallest-singular-value inequality gives `σ_min‖δ‖₂≤‖Aδ‖₂`, yielding the bound. To certify it numerically one needs reliable bounds on both residual sums, on their potentially cancelling difference, on a positive lower bound for σ_min of the same stored A, and on rounding in forming residuals. An approximate reference θ⋆ adds its own error. Displayed subtraction of two almost equal SSE values is not automatically a reliable upper bound.

16. AᵀA has eigenvalues σ_i(A)², so its spectral condition number is κ₂(A)² for full column rank. A rounded Gram matrix may lose the small directions before solving. This warning concerns sensitivity and one evaluation path; it does not prove universal rankings across arithmetic, implementations, dimensions, or inputs. A fair experiment gives both solvers the same finite float64 A,b, states formation and rank policy, compares with an analytic exact reference or a high-precision solve for those stored inputs, and measures residual length, stationarity, and parameter discrepancy. For QR also measure reconstruction and orthogonality. Include a well-conditioned control, a nearly dependent family, and a rejected dependent input, with recorded versions and tolerances. Agreement on a finite family remains scoped evidence.

**A correction to the text above.** Worked solution 11’s “parameter discrepancy has norm one” gives the absolute norm `‖θ̂ − θ⋆‖₂ = 1`. Exercise 11 asks for the table’s relative parameter discrepancy, which is `‖(0, −1)‖₂/‖(1, 1)‖₂ = 1/√2 ≈ 0.7071` (four decimal places). The residual and stationarity calculations are unchanged.

## Checkpoint

Explain the sequence `unit normal → exact reflector → triangularization → transformed least squares` aloud, giving shapes and hypotheses. On paper, reproduce the reflector for (−3,4) and the three-point line fit. In the browser, predict the effects of the sign choice and of shrinking ε before using the controls. Find a state where reconstruction and orthogonality tell different stories and explain why the triangular least-squares formula needs orthogonality.

Complete the [numerical QR project's derivation and exercises](../../projects/06_numerical_qr/README.md), trace its [implementation](../../projects/06_numerical_qr/qr.py), and inspect its observed report (not included in public edition) and raw evidence (not included in this public edition). Its accepted result is a scoped implementation and experiment, not a numerical-rank oracle or completion of numerical linear algebra. Next topics include rank-revealing methods, iterative methods, and the remaining mathematics map; new statistical and learning-theory work must build on these mathematical distinctions.

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever a QR factorization, an "orthogonal" matrix or a least-squares solve appears in a paper, a library call or your own code.

1. **What are the shapes?** Rows m, columns n. Is the matrix tall (m ≥ n)? Is Q thin (m-by-n) or full (m-by-m)? Which of `QᵀQ` and `QQᵀ` is an identity?
2. **Are the columns independent, and how nearly dependent are they?** Get the singular values or the condition number `κ₂ = σ_max/σ_min` before trusting any parameter.
3. **Which algorithm produced Q?** Householder, modified Gram–Schmidt, classical Gram–Schmidt, or a routine whose documentation you have read. The algorithm is part of the accuracy claim.
4. **Was `AᵀA` formed anywhere?** If so the effective condition number is κ², and at κ near `10⁸`, the warning scale `uκ² ≈ 1.1102` allows loss of all relative binary64 accuracy. It does not predict the actual error on every input.
5. **Which error is being reported?** Reconstruction, orthogonality defect, residual, stationarity or parameter discrepancy. Name it and its denominator.
6. **What is the reference?** An analytic answer for the intended problem, an exact or high-precision answer for the stored inputs, or another float solver. Say which.
7. **Does a small residual imply a small parameter error here?** Only after dividing by `σ_min`.
8. **Are any thresholds hidden?** `rcond`, a rank tolerance, a pivot threshold. Find the value and report it.
9. **Could a norm overflow or a difference cancel?** Look for sums of squares of large numbers and for subtractions of nearly equal numbers.
10. **Does a second route agree?** Multiply Q by R. Check `Aᵀr`. Solve a tiny instance in fractions.

### Where this lives in real systems

Each pointer below was checked by opening the file.

- **An orthonormal basis from QR.** [code/11_linear_algebra_lora.py](../../../code/11_linear_algebra_lora.py), line 264: `Ur, _ = torch.linalg.qr(WQh.double())`, with the comment "(768, 64) orthonormal basis of col(W_Q^h)". Lines 278 and 284 do the same for two other subspaces. [Chapter 17, section 17.7](../../../tutorial/17_linear_algebra_deeper.md) reports the projection built from it.
- **A computed least-squares reference for a fitted line.** [code/00_foundations.py](../../../code/00_foundations.py), line 114: `w_best, b_best = np.linalg.lstsq(A, y, rcond=None)[0]`.
- **The same three-point fit two ways.** [code/ml/ml1.py](../../../code/ml/ml1.py), line 28 (normal equations with `np.linalg.solve`) and lines 33 to 34 (`np.linalg.qr` then `np.linalg.solve(R, Q.T@y)`); lines 210 to 211 are the QR route inside a function that first checks full column rank. [Section 3 of the classical ML foundations](../../../tutorial/00_classical_ml_foundations.md) is titled "Least squares from calculus and the normal equations".
- **Ridge regression as a linear solve.** [code/ml/ml1.py](../../../code/ml/ml1.py), line 46: `np.linalg.solve(X.T@X + np.diag([0., 1.]), X.T@y)`. [Section 6 of the classical ML foundations](../../../tutorial/00_classical_ml_foundations.md), "Ridge regression and the geometry of a penalty", derives the equation `(XᵀX + λDᵀD)ŵ = Xᵀy`.
- **A least-squares readout on frozen features.** [code/nn/nn3.py](../../../code/nn/nn3.py), line 270: `torch.linalg.lstsq(a.cpu(), target.cpu(), driver='gelsd', rcond=1e-10)`, with the comment on line 269 "SVD on CPU is reliable for rank-deficient ReLU designs".
- **A probe that is not a linear solve.** [code/13_interpretability.py](../../../code/13_interpretability.py), line 215: `linear_probe` is a logistic-regression probe fitted with L-BFGS, an iterative method, because its loss is not a sum of squares. [Chapter 20, section 20.7](../../../tutorial/20_inside_a_trained_transformer.md) describes probing. A probe with a squared-error loss would be the least-squares problem of this lesson.
- **A second-order method that does need an inverse.** [code/quant/gptq_toy.py](../../../code/quant/gptq_toy.py), line 17: `inv=np.linalg.inv(h)`, after line 16 adds a damping multiple of the identity to the Hessian `h`. [Chapter 41, section 41.4](../../../tutorial/41_quantization_and_deployment.md) explains that the algorithm uses individual entries of the inverse Hessian and updates that inverse as coordinates are fixed. This is the exception that shows the rule: when the entries of the inverse are the thing you need, you compute it, and you damp the matrix first so that it is well conditioned.
- **Conditioning as a property of weights.** [Chapter 17, section 17.8](../../../tutorial/17_linear_algebra_deeper.md) measures `κ = 44.4` for one GPT-2 weight matrix.

### A small investigation

**Question.** How fast does the least-squares parameter error grow with the condition number, for QR and for the normal equations, on matrices that have no special structure?

**Prediction, written before running.** For random 12-by-3 matrices whose singular values run from 1 down to 1/κ, with an exact-fit right-hand side: the QR error should grow in proportion to κ (slope 1 on a log-log plot), and the normal-equation error in proportion to κ² (slope 2), because forming `AᵀA` squares the condition number. At κ = 10 both should be near `10⁻¹⁶`.

**Method.** Build `A = U diag(σ) Vᵀ` with random orthonormal U (12-by-3) and V (3-by-3) from a fixed seed, and σ spaced evenly in the logarithm from 1 to 1/κ, for κ = 10¹ to 10⁷. Form `b = A @ theta` in float64 and treat A and b as the stored inputs. Compute the exact minimizer for those stored inputs in rational arithmetic, then round its components to float64. Measure each method’s relative discrepancy against that rounded reference, and fit a straight line to log₁₀(error) against log₁₀(κ).

**Criterion, decided before running.** The prediction is confirmed if the fitted slope for QR lies between 0.5 and 1.5 and the fitted slope for the normal equations lies between 1.5 and 2.5. Either slope outside its interval refutes it.

<!-- run:067-25 -->
```python
from fractions import Fraction as F
import numpy as np

def exact_least_squares(A, b):
    """Exact minimizer for the stored float inputs, by rational Gauss-Jordan on the normal equations."""
    m, n = A.shape
    Af = [[F(float(t)) for t in row] for row in A]
    bf = [F(float(t)) for t in b]
    M = [[sum(Af[k][i] * Af[k][j] for k in range(m)) for j in range(n)]
         + [sum(Af[k][i] * bf[k] for k in range(m))] for i in range(n)]
    for k in range(n):
        p = next(i for i in range(k, n) if M[i][k] != 0)
        M[k], M[p] = M[p], M[k]
        M[k] = [t / M[k][k] for t in M[k]]
        for i in range(n):
            if i != k:
                M[i] = [a - M[i][k] * c for a, c in zip(M[i], M[k])]
    return np.array([float(M[i][n]) for i in range(n)])

rng = np.random.default_rng(7)
m, n = 12, 3
U, _ = np.linalg.qr(rng.standard_normal((m, n)))       # m-by-n with orthonormal columns
V, _ = np.linalg.qr(rng.standard_normal((n, n)))       # n-by-n orthogonal
theta = rng.standard_normal(n)

log_kappa, log_qr, log_ne = [], [], []
print(" kappa     QR error    normal-eq error")
for power in range(1, 8):
    kappa = 10.0 ** power
    sigma = np.logspace(0, -power, n)                  # singular values from 1 down to 1/kappa
    A = (U * sigma) @ V.T
    b = A @ theta
    ref = exact_least_squares(A, b)
    Q, R = np.linalg.qr(A)
    err_qr = np.linalg.norm(np.linalg.solve(R, Q.T @ b) - ref) / np.linalg.norm(ref)
    err_ne = np.linalg.norm(np.linalg.solve(A.T @ A, A.T @ b) - ref) / np.linalg.norm(ref)
    print(f" 1e{power}     {err_qr:.1e}     {err_ne:.1e}")
    log_kappa.append(power); log_qr.append(np.log10(err_qr)); log_ne.append(np.log10(err_ne))

slope_qr = np.polyfit(log_kappa, log_qr, 1)[0]
slope_ne = np.polyfit(log_kappa, log_ne, 1)[0]
print(f"fitted slope, QR              : {slope_qr:.2f}")
print(f"fitted slope, normal equations: {slope_ne:.2f}")
print("criterion (QR slope in [0.5, 1.5], normal slope in [1.5, 2.5]):",
      0.5 <= slope_qr <= 1.5 and 1.5 <= slope_ne <= 2.5)
```
<!-- out:067-25 -->
```text
 kappa     QR error    normal-eq error
 1e1     4.2e-16     1.8e-16
 1e2     4.6e-16     1.2e-14
 1e3     3.2e-15     2.3e-12
 1e4     1.6e-15     1.1e-10
 1e5     5.6e-14     3.7e-09
 1e6     6.4e-13     2.0e-06
 1e7     6.9e-12     1.7e-05
fitted slope, QR              : 0.72
fitted slope, normal equations: 1.88
criterion (QR slope in [0.5, 1.5], normal slope in [1.5, 2.5]): True
```

**Reading the slope calculation.** `np.polyfit(log_kappa, log_qr, 1)` fits a degree-one polynomial `y = slope·x + intercept`. NumPy returns `[slope, intercept]`, so `[0]` selects the slope. The inputs here are logarithms: a slope s means error proportional to `κ^s` in this fitted model. [NumPy’s polyfit documentation](https://numpy.org/doc/stable/reference/generated/numpy.polyfit.html), opened 2026-12-08, says “Polynomial coefficients, highest power first.”

**Result.** The fitted slopes are 0.72 for QR and 1.88 for the normal equations (in this output), so both parts of the criterion hold. At κ = 10⁷ the relative discrepancies are `6.9e-12` for QR and `1.7e-05` for the normal equations in this output. These vector-norm ratios do not assign an error to a particular digit of each component. The individual rows scatter around the trend (in this output the QR error is `3.2e-15` at 10³ and `1.6e-15` at 10⁴): rounding errors are not smooth functions of the input, and a slope fitted to seven points has an uncertainty that this single seed does not measure.

**On another machine.** Every number of this table except the κ column, and both fitted slopes, belong to the machine that printed it: an x86_64 processor (the 64-bit Intel and AMD family), on 2026-12-08. Why another processor prints others, step by step. (1) The matrix products, the QR factorization and the solves are sums of products done by a compiled library whose inner loops are written separately for each processor family; another processor may add the same products in another order, or do a product and a sum as one fused multiply-add (`a·b + c` rounded once instead of twice). (2) Each result is rounded to the nearest float, so a different order changes the last bit, a relative change of about `u = 1.1·10⁻¹⁶`. (3) This experiment exists to show that such a change is multiplied by about κ for QR and about κ² for the normal equations. At κ = 10⁷ that is `u·κ ≈ 1.1·10⁻⁹` and `u·κ² ≈ 1.1·10⁻²`, far more than the errors printed, so the digits of the errors are not fixed by the problem; only their growth is. On 2026-12-08 an aarch64 processor (the 64-bit ARM family), with the same NumPy version, printed:

| κ | QR error, x86_64 | QR error, aarch64 | normal-eq error, x86_64 | normal-eq error, aarch64 |
|---|---|---|---|---|
| `1e3` | `3.2e-15` | `2.0e-15` | `2.3e-12` | `4.0e-13` |
| `1e4` | `1.6e-15` | `2.5e-14` | `1.1e-10` | `2.1e-11` |
| `1e7` | `6.9e-12` | `6.8e-12` | `1.7e-05` | `1.2e-04` |
| fitted slope | `0.72` | `0.77` | `1.88` | `1.98` |

(every other row differed too), and the criterion line `True`. What is the same on both machines: the QR slope lies between 0.5 and 1.5 and below 1 (0.72 and 0.77), the normal-equation slope lies between 1.5 and 2.5 (1.88 and 1.98), so the prediction is confirmed on both; the QR relative discrepancy at κ = 10⁷ is near `7e-12` on both (`6.9e-12` and `6.8e-12`). What does not carry over: the digits of every row, the normal-equation discrepancy (`1.7e-05` versus `1.2e-04`), and the particular dip of the QR error from 10³ to 10⁴, which the aarch64 run does not show (there the normal-equation column has its own uneven step instead, a factor 500 from 10⁴ to 10⁵). These are relative vector-norm discrepancies, not errors assigned to a particular decimal place of every component. The general statement, that single rows scatter around the trend, holds on both.

**What would have changed my mind.** A QR slope near 2 would refute the predicted QR growth exponent; a normal-equation slope near 1 would refute its predicted quadratic growth. Neither result alone would settle which method is more accurate. Equal slopes can have very different error magnitudes: `E_QR = uκ` and `E_NE = 10⁶uκ` both have slope 1, yet their ratio is a million. The exponent describes growth; vertical separation describes relative error size. What this investigation does not show: behaviour when the residual is large (theory predicts an additional term for every method), behaviour for other shapes and seeds, or a guarantee for any particular matrix. The earlier table on the structured family `A_ε` is a reminder: there the QR error did not grow at all.

### Say it in one minute

"A Householder reflector is a mirror. It is fixed by one direction v: it keeps the part of a vector that lies in the mirror and flips the part along v, by the formula z minus two v times v-dot-z over v-dot-v. It is symmetric, it is its own inverse, and so it preserves lengths. To send a vector x to the first axis I take v equal to x minus alpha e-one, where alpha is plus or minus the length of x, and I choose the sign opposite to x-one so that the first entry of v is a sum and not a cancelling difference. QR applies one such mirror per column, each acting only on the rows from the diagonal down, and leaves a triangular matrix R; the product of the mirrors, in the order they were made, is the full square Q. For least squares I apply the same mirrors to b. The first n coordinates give a triangular system R theta equals c-one, solved from the bottom up, and the remaining coordinates are the residual that no parameters can remove. In floating point, how Q is built matters: on nearly dependent columns classical Gram–Schmidt loses orthogonality like the condition number squared, modified Gram–Schmidt like the condition number, and Householder stays at rounding level. Forming A-transpose-A squares the condition number, so I use a QR-based or SVD-based solver such as lstsq. And I never read parameter accuracy off a residual without dividing by the smallest singular value."

## More practice, fully worked

Work each problem on paper before reading its solution.

### Problem 1 (routine, by hand)

Construct the opposite-sign reflector for `x = (1, 2, 2)`. Give ρ, α, v, the full matrix H, and verify `Hx`.

**Solution.**

1. `ρ² = 1 + 4 + 4 = 9`, so `ρ = 3`.
2. `x₁ = 1 ≥ 0`, so `s = +1` and `α = −3`.
3. `v = (1 + 3, 2, 2) = (4, 2, 2)`.
4. `vᵀv = 16 + 4 + 4 = 24`, so `2/(vᵀv) = 1/12`.
5. `vvᵀ = [[16, 8, 8], [8, 4, 4], [8, 4, 4]]`.
6. `vvᵀ/12 = [[4/3, 2/3, 2/3], [2/3, 1/3, 1/3], [2/3, 1/3, 1/3]]`.
7. `H = I − vvᵀ/12`:

```text
H = [−1/3  −2/3  −2/3]
    [−2/3   2/3  −1/3]
    [−2/3  −1/3   2/3]
```

8. `Hx`, row 1: `−1/3 − 4/3 − 4/3 = −9/3 = −3`. Row 2: `−2/3 + 4/3 − 2/3 = 0`. Row 3: `−2/3 − 2/3 + 4/3 = 0`. So `Hx = (−3, 0, 0) = αe₁`.

Check by the cheap formula: `vᵀx = 4 + 4 + 4 = 12`, coefficient `2·12/24 = 1`, `Hx = x − v = (−3, 0, 0)`. Check the length: `‖x‖ = 3 = ‖Hx‖`.

### Problem 2 (by hand: a square system through QR)

Solve `Ax = b` for `A = [[3, 1], [4, 2]]`, `b = (5, 10)` using one Householder reflection and back substitution.

**Solution.** Column 1 is `(3, 4)`, the lesson's worked example, so `H = [[−3/5, −4/5], [−4/5, 3/5]]`.

1. `H` times column 1: `(−5, 0)`. (From the worked example.)
2. `H` times column 2, `(1, 2)`: row 1 gives `−3/5 − 8/5 = −11/5`; row 2 gives `−4/5 + 6/5 = 2/5`.
3. So `HA = [[−5, −11/5], [0, 2/5]]`: already upper triangular.
4. `Hb`: row 1 gives `(−3/5)·5 + (−4/5)·10 = −3 − 8 = −11`; row 2 gives `(−4/5)·5 + (3/5)·10 = −4 + 6 = 2`.
5. Back substitution, second equation: `(2/5)x₂ = 2`, so `x₂ = 5`.
6. First equation: `−5x₁ − (11/5)·5 = −11`, so `−5x₁ − 11 = −11`, `−5x₁ = 0`, `x₁ = 0`.

Check in the original equations: `3·0 + 1·5 = 5` and `4·0 + 2·5 = 10`. Both hold.

A note on the last diagonal entry. The lesson's rule "n steps" would apply a second reflector to the 1-entry active vector `(2/5)`; in one dimension the opposite-sign reflector is multiplication by −1, giving `R₂₂ = −2/5` and flipping the sign of Q's second column. Skipping that step leaves `R₂₂ = +2/5`. Both are valid QR factorizations and give the same x. The snippet shows that NumPy returns `R₂₂ = 0.4` for this matrix.

<!-- run:067-26 -->
```python
from fractions import Fraction as F
import numpy as np

A = [[F(3), F(1)], [F(4), F(2)]]
b = [F(5), F(10)]
H = [[F(-3, 5), F(-4, 5)], [F(-4, 5), F(3, 5)]]          # the reflector of the worked example

HA = [[sum(H[i][k] * A[k][j] for k in range(2)) for j in range(2)] for i in range(2)]
Hb = [sum(H[i][k] * b[k] for k in range(2)) for i in range(2)]
print("H A =", [[str(t) for t in row] for row in HA])
print("H b =", [str(t) for t in Hb])
x2 = Hb[1] / HA[1][1]
x1 = (Hb[0] - HA[0][1] * x2) / HA[0][0]
print("x =", [str(x1), str(x2)])
print("check A x =", [str(A[i][0] * x1 + A[i][1] * x2) for i in range(2)])

Q, R = np.linalg.qr(np.array([[3.0, 1.0], [4.0, 2.0]]))
print("NumPy R =", np.round(R, 12).tolist())
print("NumPy Q =", np.round(Q, 12).tolist())
```
<!-- out:067-26 -->
```text
H A = [['-5', '-11/5'], ['0', '2/5']]
H b = ['-11', '2']
x = ['0', '5']
check A x = ['5', '10']
NumPy R = [[-5.0, -2.2], [0.0, 0.4]]
NumPy Q = [[-0.6, -0.8], [-0.8, 0.6]]
```

### Problem 3 (find and repair the error)

A student writes this function to apply a reflector and tests it on `x = (3, 4)` with `v = (8, 4)`. The result is `(−1, 2)` instead of `(−5, 0)`. Find the error without looking at the answer below, using only the output.

<!-- run:067-27 -->
```python
import math

def apply_wrong(v, z):
    c = sum(a * b for a, b in zip(v, z)) / sum(a * a for a in v)        # the factor 2 is missing
    return [zi - c * vi for zi, vi in zip(z, v)]

def apply_right(v, z):
    c = 2 * sum(a * b for a, b in zip(v, z)) / sum(a * a for a in v)
    return [zi - c * vi for zi, vi in zip(z, v)]

x = [3.0, 4.0]
v = [8.0, 4.0]
for name, f in [("wrong", apply_wrong), ("right", apply_right)]:
    y = f(v, x)
    print(name, "result", y, " length", math.hypot(*y), " applied twice", f(v, y))
print("dot product of the wrong result with v:", sum(a * b for a, b in zip(apply_wrong(v, x), v)))
```
<!-- out:067-27 -->
```text
wrong result [-1.0, 2.0]  length 2.23606797749979  applied twice [-1.0, 2.0]
right result [-5.0, 0.0]  length 5.0  applied twice [3.0, 4.0]
dot product of the wrong result with v: 0.0
```

**Solution.** Three symptoms identify the bug. (1) The length changed: `‖(−1, 2)‖ = √5 ≈ 2.236` (three decimal places), but a reflection preserves the length 5. (2) Applying the function twice gives `(−1, 2)` again; a reflection applied twice returns the starting vector. A map that does nothing the second time is a projection. (3) The result has dot product 0 with v: it lies in the mirror. So the function subtracts the component along v once, landing on the mirror, when it should subtract it twice, landing on the far side. The coefficient is missing the factor 2: it must be `2(vᵀz)/(vᵀv)`. With the repair the result is `(−5, 0)`, the length is 5, and applying it twice returns `(3, 4)`.

### Problem 4 (explain aloud)

Explain to a colleague, in under a minute and without writing anything, why a tiny value of `‖QR − A‖` does not show that Q has orthonormal columns, and why the least-squares recipe `Rθ = Qᵀb` needs both.

**Model answer.** "Reconstruction asks whether Q times R gives back A. That can be true for a Q that is far from orthonormal: take Q equal to A and R equal to the identity, and the reconstruction error is zero. The least-squares recipe uses a different property. The full square Q-full-transpose preserves the length of the misfit. Splitting its coordinates gives the squared norm of Q-transpose b minus R theta, plus the squared norm of Q-perp-transpose b. The second term is independent of theta, so minimizing the first gives the triangular equation when R is invertible. Thin Q-transpose alone discards that perpendicular part and does not preserve an arbitrary observation-space length. This decomposition needs orthonormal columns and a full orthogonal completion. If Q's columns are not orthonormal, Q-transpose b is not the coordinate vector of the projection of b, and solving R theta equals Q-transpose b gives parameters for a different problem. I saw this measured: with classical Gram–Schmidt on a nearly dependent matrix the reconstruction error was ten to the minus twenty-five, the orthogonality defect was zero point seven, and the parameters were wrong by sixty-eight percent. So I always report both numbers."

### Problem 5 (coding)

Write a function `householder_least_squares(A, b)` in NumPy that returns the least-squares parameters and the residual length for a tall matrix with independent columns. It must not form Q, must not form `AᵀA`, and must raise `ValueError` when a column's active part is zero. Use moderately scaled finite inputs for which the norms, squared reflector lengths and updates neither overflow nor underflow. This is an educational algorithm with a scale restriction, not a general rank detector. Test it on a quadratic fit to five points against `np.linalg.lstsq`.

**Solution.**

<!-- run:067-28 -->
```python
import numpy as np

def householder_least_squares(A, b):
    """Minimize ||b - A theta||_2 for a tall full-column-rank A, without forming Q or A^T A."""
    R = np.array(A, dtype=np.float64)
    c = np.array(b, dtype=np.float64)
    m, n = R.shape
    for k in range(n):
        x = R[k:, k]
        rho = np.linalg.norm(x)
        if rho == 0.0:
            raise ValueError(f"column {k} has a zero active part: not full column rank")
        s = 1.0 if x[0] >= 0 else -1.0
        v = x.copy()
        v[0] += s * rho
        beta = 2.0 / (v @ v)
        R[k:, k:] -= beta * np.outer(v, v @ R[k:, k:])     # apply H_k to the remaining columns
        c[k:] -= beta * v * (v @ c[k:])                    # apply the same H_k to b
    theta = np.zeros(n)
    for i in range(n - 1, -1, -1):                         # back substitution
        theta[i] = (c[i] - R[i, i + 1:n] @ theta[i + 1:]) / R[i, i]
    return theta, float(np.linalg.norm(c[n:]))             # parameters and the residual length ||c2||

t = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
y = np.array([1.0, 2.7, 5.8, 6.6, 7.5])
A = np.column_stack([np.ones_like(t), t, t**2])            # columns: 1, t, t^2
theta, residual_length = householder_least_squares(A, y)
reference, ss, rank, sv = np.linalg.lstsq(A, y, rcond=None)
print("ours   :", np.round(theta, 10))
print("lstsq  :", np.round(reference, 10))
print("largest difference:", f"{np.max(np.abs(theta - reference)):.1e}")
print("our residual length:", round(residual_length, 10), "  sqrt of lstsq sum of squares:", round(float(np.sqrt(ss[0])), 10))
try:
    householder_least_squares(np.array([[0.0, 1.0], [0.0, 2.0], [0.0, 3.0]]), [1.0, 2.0, 3.0])
except ValueError as e:
    print(type(e).__name__ + ":", e)
```
<!-- out:067-28 -->
```text
ours   : [ 0.78285714  2.80428571 -0.27857143]
lstsq  : [ 0.78285714  2.80428571 -0.27857143]
largest difference: 3.1e-15
our residual length: 0.8370014508   sqrt of lstsq sum of squares: 0.8370014508
ValueError: column 0 has a zero active part: not full column rank
```

How it works, line by line:

- `R` and `c` are owned float64 copies of A and b; the function changes them in place and leaves the caller's arrays alone.
- For each column k: `x = R[k:, k]` is the active vector; a computed zero norm raises `ValueError` with the column number. That can reflect underflow rather than a zero vector.
- `v` is built with the opposite-sign rule; `beta = 2/(vᵀv)`.
- `R[k:, k:] -= beta * np.outer(v, v @ R[k:, k:])` applies the reflector to columns k onward (earlier columns are already zero in these rows, so they are skipped).
- `c[k:] -= beta * v * (v @ c[k:])` applies the same reflector to the right-hand side. This is the lesson's "apply the stored reflectors directly to b"; Q is never formed.
- After the loop the top n rows of R hold the triangular factor and `c[:n]` holds `c₁`. The second loop is back substitution. `c[n:]` holds `c₂`, and its norm is the residual length.
- The test fits `y ≈ θ₀ + θ₁t + θ₂t²`. Both routes give `(0.78285714, 2.80428571, −0.27857143)`; the largest difference is `3.1e-15`. The residual length `0.8370014508` equals the square root of `lstsq`'s sum of squares.
- The last three lines pass a matrix whose first column is zero; the function raises and the snippet prints `ValueError: column 0 has a zero active part: not full column rank`.

One limit to state: `rho == 0.0` tests a computed norm. For `A = [[1e-200], [0]]`, the nonzero entry’s square underflows, the computed norm is zero, and this function raises its rank error even though A has rank one. A small active vector that produces a nonzero norm can instead pass and still yield inaccurate parameters. The error message is not a rank certificate. The demonstration assumes the scale restriction stated in the problem; a general routine needs scaled reflector construction and a stated rejection policy. The earlier educational QR loop has the same norm limitation.

### Problem 6 (connects to machine learning)

Ridge regression minimizes `‖y − Xw‖₂² + λ‖w‖₂²` for a chosen λ > 0. (a) Show that this is an ordinary least-squares problem for a taller matrix. (b) Give the condition number of that matrix in terms of the singular values of X. (c) Measure, for three nearly identical features, how λ changes the conditioning and the agreement between `np.linalg.lstsq` on the augmented system and the normal-equations route.

**Solution.**

(a) Stack `√λ I` under X and zeros under y:

```text
X_aug = [  X  ]        y_aug = [y]
        [√λ I ]                [0]
```

1. `y_aug − X_aug w` has top block `y − Xw` and bottom block `0 − √λ w`.
2. Its squared length is the sum of the squared lengths of the blocks: `‖y − Xw‖₂² + ‖√λ w‖₂²`.
3. `‖√λ w‖₂² = λ‖w‖₂²`. So `‖y_aug − X_aug w‖₂² = ‖y − Xw‖₂² + λ‖w‖₂²`: the ridge objective.

So ridge regression is least squares with `X_aug` and `y_aug`, and every method of this lesson applies. Its normal equations are `X_augᵀX_aug w = X_augᵀy_aug`, which is `(XᵀX + λI)w = Xᵀy`: the familiar closed form.

(b) Let X have d columns. Use all d eigenvalues `μᵢ` of `XᵀX`, including zeros, and set `σᵢ = √μᵢ`. For a wide X this pads its usual singular-value list with zeros. Then `X_augᵀX_aug = XᵀX + λI` has eigenvalues `μᵢ + λ = σᵢ² + λ`. (Adding λI adds λ to every eigenvalue.) So the singular values of `X_aug` are `√(σᵢ² + λ)`, and

```text
κ₂(X_aug) = √((σ_max² + λ)/(σ_min² + λ)),      κ₂(XᵀX + λI) = κ₂(X_aug)².
```

When `λ` is much larger than `σ_min²`, the denominator is about λ: the smallest augmented singular value is about `√λ`. For the wide example `X = [[1, 0]]`, the usual singular-value list is `[1]`, but `XᵀX = diag(1, 0)`. At λ = 1 the augmented Gram matrix is `diag(2, 1)`, so its design has condition number `√2`, not 1.

(c) The variable and column label `w_qr` below are historical names retained with the recorded output. They mean the result of `np.linalg.lstsq(augmented, target, rcond=None)`, not an explicit QR measurement. Read `||w_qr - w_normal||` as the distance between augmented `lstsq` and the Gram solve. To measure QR separately, factor `augmented = QR` and solve `Rw = Qᵀtarget`; those operations are not called in this snippet.

<!-- run:067-29 -->
```python
import numpy as np

rng = np.random.default_rng(3)
n_examples, d = 40, 3
base = rng.standard_normal(n_examples)
# Three nearly identical features: each is the same base signal plus a little noise.
X = np.column_stack([base + 1e-7 * rng.standard_normal(n_examples) for _ in range(d)])
w_true = np.array([1.0, -2.0, 3.0])
y = X @ w_true + 0.01 * rng.standard_normal(n_examples)

print("kappa_2(X) =", f"{np.linalg.cond(X):.2e}")
print(" lambda    kappa(augmented)  kappa(X^T X + lambda I)   ||w_qr - w_normal||   w_qr")
for lam in [1e-12, 1e-8, 1e-4, 1.0]:
    augmented = np.vstack([X, np.sqrt(lam) * np.eye(d)])      # (n + d)-by-d
    target = np.concatenate([y, np.zeros(d)])
    w_qr = np.linalg.lstsq(augmented, target, rcond=None)[0]
    gram = X.T @ X + lam * np.eye(d)
    w_normal = np.linalg.solve(gram, X.T @ y)
    print(f" {lam:7.0e}     {np.linalg.cond(augmented):9.2e}         {np.linalg.cond(gram):9.2e}"
          f"              {np.linalg.norm(w_qr - w_normal):.1e}         {np.round(w_qr, 3).tolist()}")
print("sum of the true weights:", w_true.sum())
```
<!-- out:067-29 -->
```text
kappa_2(X) = 2.18e+07
 lambda    kappa(augmented)  kappa(X^T X + lambda I)   ||w_qr - w_normal||   w_qr
   1e-12      1.10e+07          1.22e+14              6.2e+01         [-5491.34, 4883.875, 609.466]
   1e-08      1.27e+05          1.62e+10              2.0e-07         [-0.145, 1.415, 0.731]
   1e-04      1.27e+03          1.62e+06              4.7e-11         [0.667, 0.667, 0.667]
   1e+00      1.28e+01          1.63e+02              7.3e-15         [0.663, 0.663, 0.663]
sum of the true weights: 2.0
```

Reading the output. Without a penalty, `κ₂(X) = 2.18e+07`. With `λ = 10⁻¹²` the augmented matrix still has κ near `1.1·10⁷` and the Gram form has `1.2·10¹⁴`; the two routes disagree by `62` in the weights (in this output), and the augmented-`lstsq` weights are `(−5491, 4884, 609)`: huge values of opposite sign on nearly identical features, which almost cancel. With `λ = 10⁻⁸` the condition numbers drop to `1.3·10⁵` and `1.6·10¹⁰`, the two routes agree to `2e-07` (in this output), and the weights are `(−0.145, 1.415, 0.731)`. With `λ = 10⁻⁴` the routes agree to `4.7e-11` (in this output) and the weights are `(0.667, 0.667, 0.667)`; with `λ = 1` they agree to `7.3e-15` (in this output) and the weights are `(0.663, 0.663, 0.663)`. In every row the Gram condition number is the square of the augmented one (for example `(1.27·10³)² ≈ 1.6·10⁶`), as part (b) says.

**On another machine.** The column `||w_qr - w_normal||` belongs to the machine that printed this output, an x86_64 processor (the 64-bit Intel and AMD family), on 2026-12-08. Why another processor prints other numbers there, step by step. (1) `X.T @ X`, `X.T @ y`, `np.linalg.solve` and `np.linalg.lstsq` are sums of products done by a compiled library whose inner loops are written separately for each processor family; another processor may add the same products in another order, or do a product and a sum as one fused multiply-add (`a·b + c` rounded once instead of twice). (2) Each result is rounded, so a different order changes the last bit, a relative change of about `u = 1.1·10⁻¹⁶`. (3) The normal-equation route multiplies such a change by the condition number of `XᵀX + λI`, printed in the third column. So the gap between the two routes should be of the size `u · κ(XᵀX + λI) · ‖w‖`: about `99`, `2.9e-06`, `2.1e-10` and `2.1e-14` for the four rows (computed from this snippet's own numbers). It is a size, not a value: different rounding gives a different gap of that size. On 2026-12-08 an aarch64 processor (the 64-bit ARM family), with the same NumPy version, printed:

| `λ` | `‖w_qr − w_normal‖`, x86_64 | `‖w_qr − w_normal‖`, aarch64 |
|---|---|---|
| `1e-12` | `6.2e+01` | `6.7e+01` |
| `1e-08` | `2.0e-07` | `4.5e-06` |
| `1e-04` | `4.7e-11` | `4.2e-10` |
| `1e+00` | `7.3e-15` | `4.1e-14` |

Every other number, including all weights `w_qr` and both condition-number columns, was identical. What is the same on both machines: the gap is huge (about 60) at `λ = 10⁻¹²`, shrinks by seven or more powers of ten at `λ = 10⁻⁸`, and by about four more with each further step; on both machines each gap is within a factor 15 of the size `u · κ(XᵀX + λI) · ‖w‖`. The modelling conclusion of the next paragraph uses only the weights and holds unchanged. What does not carry over: the particular gaps `62`, `2e-07`, `4.7e-11` and `7.3e-15`, which the paragraph above now marks as this output's.

The last column carries the modelling lesson. The true weights were `(1, −2, 3)`, whose sum is 2. The three features are nearly the same signal, so the data determine the sum of the weights well and their differences hardly at all. In every row the three printed weights add to about 2 (`−5491.34 + 4883.875 + 609.466 = 2.001`; `−0.145 + 1.415 + 0.731 = 2.001`; `3 × 0.667 = 2.001`; `3 × 0.663 = 1.989`). With `λ = 10⁻⁴` the penalty spreads that well-determined sum nearly equally, about `2/3` each, and gives up on the differences. With `λ = 1` it has begun to shrink the sum too. No row recovers `(1, −2, 3)`. A penalty improves conditioning by changing the question. Whether the new question is the one you want is a modelling decision, not a numerical one. [Section 6 of the classical ML foundations](../../../tutorial/00_classical_ml_foundations.md) makes the same point in words: "Redundant columns can produce unstable coefficients that cancel. Ridge trades fit for smaller slopes."

### Problem 7 (hard: rescue the same-sign choice)

Suppose a convention forces the same-sign target `α = +ρ` with `x₁ > 0` (for example, to keep R's diagonal positive). Derive a formula for `v₁ = x₁ − ρ` that does not subtract nearly equal numbers, and test it.

**Solution.**

1. `v₁ = x₁ − ρ`. Multiply and divide by `x₁ + ρ`, which is positive because `x₁ > 0` and `ρ ≥ 0`: `v₁ = (x₁ − ρ)(x₁ + ρ)/(x₁ + ρ)`.
2. Numerator: `x₁² − ρ²`. (Difference of squares.)
3. `ρ² = x₁² + x₂² + … + x_d²`. (Definition of the two-norm.) So `x₁² − ρ² = −(x₂² + … + x_d²)`.
4. `v₁ = −(x₂² + … + x_d²)/(x₁ + ρ)`.

Every operation in step 4 is a sum of nonnegative numbers, a sum of positive numbers, or a division: no cancellation. For `x = (1, t)` it reduces to the lesson's `−t²/(1 + √(1 + t²))`. If every entry after the first is zero, the formula gives `v₁ = 0` and `v = 0`: x is already the target, and the identity is used.

<!-- run:067-30 -->
```python
import math
from decimal import Decimal, getcontext

getcontext().prec = 60

def v1_direct(x):
    return x[0] - math.hypot(*x)                              # same-sign target: cancels when x[0] > 0

def v1_rewritten(x):
    tail = sum(t * t for t in x[1:])                          # x_2^2 + ... + x_d^2
    return -tail / (x[0] + math.hypot(*x))                    # no subtraction of nearby numbers

def v1_reference(x):
    xs = [Decimal(t) for t in x]
    return xs[0] - sum(t * t for t in xs).sqrt()

for x in [[1.0, 1e-3, 2e-3], [1.0, 1e-6, 2e-6], [1.0, 1e-9, 2e-9], [3.0, 4.0, 12.0]]:
    ref = v1_reference(x)
    e_direct = abs((Decimal(v1_direct(x)) - ref) / ref)
    e_rewritten = abs((Decimal(v1_rewritten(x)) - ref) / ref)
    print(f"x = {x}:  direct {v1_direct(x): .6e} (rel.err {float(e_direct):.1e})"
          f"   rewritten {v1_rewritten(x): .6e} (rel.err {float(e_rewritten):.1e})")
```
<!-- out:067-30 -->
```text
x = [1.0, 0.001, 0.002]:  direct -2.499997e-06 (rel.err 2.6e-11)   rewritten -2.499997e-06 (rel.err 3.3e-16)
x = [1.0, 1e-06, 2e-06]:  direct -2.500000e-12 (rel.err 8.3e-08)   rewritten -2.500000e-12 (rel.err 1.1e-16)
x = [1.0, 1e-09, 2e-09]:  direct  0.000000e+00 (rel.err 1.0e+00)   rewritten -2.500000e-18 (rel.err 5.2e-17)
x = [3.0, 4.0, 12.0]:  direct -1.000000e+01 (rel.err 0.0e+00)   rewritten -1.000000e+01 (rel.err 0.0e+00)
```

The direct subtraction loses digits as the tail of x shrinks: relative error `2.6e-11`, then `8.3e-08`, then 1 (the computed value is `0.0`). The rewritten formula’s errors are near roundoff on the first three examples and zero on the last. For `(3, 4, 12)`, where `ρ = 13` and nothing is nearly equal, both give exactly `−10`. The rewrite avoids cancellation on these examples. It still squares the unscaled tail and adds `x₁ + ρ`, so finite inputs can overflow or underflow in those intermediates. With `x = (10²⁰⁰, 10²⁰⁰)` this implementation returns `−inf`; with `x = (10⁻²⁰⁰, 10⁻²⁰⁰)` it returns `−0.0`, although the magnitude of the true coordinate `(1 − √2)x₁` is within the normal float64 range in both cases. Wider-range use needs scaling and a zero-direction check. The opposite-sign choice avoids the cancelling subtraction directly, but it too needs scaling.

## Notebook

The companion notebook is [pq067_numerical_orthogonality_householder_qr_and_least_squares.ipynb](../../../notebooks/prereq_steps/pq067_numerical_orthogonality_householder_qr_and_least_squares.ipynb). It follows this lesson in order. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the mirror's normal and the vector it reflects, the vector sent to the first axis, the small coordinate t of the cancellation experiment, the matrix and right-hand side of the QR least-squares solve, the smallest ε of the orthogonality comparison, and the size, seed and largest condition number of the least-squares error experiment. The notebook draws this lesson's figures live from your numbers and ends with five "Try it" exercises with worked answers that run. Its source of truth is the paired file `notebooks/prereq_steps/pq067_numerical_orthogonality_householder_qr_and_least_squares.py`.

## Sources

Every URL below was opened on 2026-12-08, and the cited statement was read on the page. NumPy pages are the "NumPy v2.5 Manual" served at `numpy.org/doc/stable`; the version installed here is NumPy 2.5.4 on Python 3.13.5.

**Primary sources**

1. NumPy Developers, "numpy.linalg.qr", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.linalg.qr.html>, accessed 2026-12-08. States "Compute the qr factorization of a matrix"; mode `'reduced'` "returns Q, R with dimensions (…, M, K), (…, K, N)" and `'complete'` "returns Q, R with dimensions (…, M, M), (…, M, N)"; "This is an interface to the LAPACK routines `dgeqrf`, `zgeqrf`, `dorgqr`, and `zungqr`." Used in the step-by-step parts on the reflector, on QR, and wherever `np.linalg.qr` is called.
2. NumPy Developers, "numpy.linalg.lstsq", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html>, accessed 2026-12-08. States "Return the least-squares solution to a linear matrix equation"; the four return values (`x` "Least-squares solution"; `residuals` "Sums of squared residuals: Squared Euclidean 2-norm for each column in `b - a @ x`. If the rank of a is < N or M <= N, this is an empty array"; `rank`; `s` "Singular values of a"); and `rcond`, "Cut-off ratio for small singular values of a". Used in the least-squares section, the scaling section and Problem 5.
3. NumPy Developers, "numpy.linalg.solve", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.linalg.solve.html>, accessed 2026-12-08. States that `LinAlgError` is raised "If a is singular or not square", and that "a must be square and of full-rank … if either is not true, use lstsq for the least-squares best 'solution' of the system/equation." Used for the triangular solves and for the `Singular matrix` rows of the comparison table.
4. NumPy Developers, "numpy.linalg.inv", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.linalg.inv.html>, accessed 2026-12-08. States "If a is detected to be singular, a LinAlgError is raised. If a is ill-conditioned, a LinAlgError may or may not be raised, and results may be inaccurate due to floating-point errors." Used for the explicit-inverse column of the comparison table.
5. NumPy Developers, "numpy.linalg.norm", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html>, accessed 2026-12-08. Gives the Frobenius norm as `||A||_F = [sum_{i,j} abs(a_{i,j})^2]^{1/2}` and `ord=2` for a matrix as "2-norm (largest sing. value)". Used in every defect and error measurement.
6. NumPy Developers, "numpy.linalg.cond" and "numpy.linalg.matrix_rank", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.linalg.cond.html> and <https://numpy.org/doc/stable/reference/generated/numpy.linalg.matrix_rank.html>, accessed 2026-12-08. `cond`: "The condition number of x is defined as the norm of x times the norm of the inverse of x"; with `p=None` it uses the "2-norm, computed directly using the SVD". `matrix_rank`: "Rank of the array is the number of singular values of the array that are greater than tol", with default `tol` equal to `S.max() * max(M, N) * eps`. Used in the least-squares section, the section on the family `A_ε` and Problem 6.
7. LAPACK, source file `dgeqrf.f` (comments), Netlib, <https://www.netlib.org/lapack/double/dgeqrf.f>, accessed 2026-12-08. States "DGEQRF computes a QR factorization of a real M-by-N matrix A: A = Q * R" and "The matrix Q is represented as a product of elementary reflectors Q = H(1) H(2) . . . H(k), where k = min(m,n). Each H(i) has the form H(i) = I - tau * v * v**T". Used for the statement that the library's QR is a product of Householder reflectors.
8. Python Software Foundation, "`fractions` — Rational numbers", Python 3.13 documentation, <https://docs.python.org/3.13/library/fractions.html>, accessed 2026-12-08. States that `Fraction(numerator, denominator)` "returns a new Fraction instance with a value equal to numerator/denominator", that "If denominator is zero, it raises a ZeroDivisionError", and that "Fraction(1.1) does not return Fraction(11, 10) as one might expect". Used in every exact snippet, in the zero-direction mistake, and in the last "Common mistake".
9. Python Software Foundation, "`math` — Mathematical functions", Python 3.13 documentation, <https://docs.python.org/3.13/library/math.html>, accessed 2026-12-08. `math.hypot`: "Return the Euclidean norm, `sqrt(sum(x**2 for x in coordinates))`"; "the maximum error is under 1 ulp". `math.ulp(x)`: "Return the value of the least significant bit of the float x". Used in the cancellation and scaling sections.
10. Python Software Foundation, "`decimal` — Decimal fixed-point and floating-point arithmetic", Python 3.13 documentation, <https://docs.python.org/3.13/library/decimal.html>, accessed 2026-12-08. States that the module "has a user alterable precision (defaulting to 28 places)" and that a float argument "is losslessly converted to its exact decimal equivalent". Used for the 60-digit reference values.
11. Nicholas J. Higham, "What Is a Householder Matrix?", blog post, 15 September 2020, <https://nhigham.com/2020/09/15/what-is-a-householder-matrix/>, accessed 2026-12-08. Defines a Householder matrix as an n-by-n orthogonal matrix of the form `P = I − (2/vᵀv)vvᵀ` with nonzero v; states that it is symmetric, orthogonal and involutory, and gives `Px = x − (2vᵀx/vᵀv)v`. Supports the definition and properties in the first two sections.
12. Nicholas J. Higham, "Seven Sins of Numerical Linear Algebra", blog post, 11 October 2022, <https://nhigham.com/2022/10/11/seven-sins-of-numerical-linear-algebra/>, accessed 2026-12-08. On forming `AᵀA`: "It squares the data, which can cause a loss of information in floating-point arithmetic", with an example in which a small ε is lost and the computed `AᵀA` is singular; on inverses: "it is faster and more accurate to solve a linear system by LU factorization". Supports the section on the family `A_ε` and the advice against `inv`.

13. Nicholas J. Higham, ASNA02 slides, “Subtraction”, Theorem 1 (Sterbenz), <https://www.maths.manchester.ac.uk/~higham/talks/asna02.pdf>, opened 2026-12-08, PDF page 6. For floats with `y/2 ≤ x ≤ 2y`, the theorem states “x − y is computed exactly (assuming x − y does not underflow)”. Used to state the sufficient conditions for exact subtraction in the cancellation section.

**Secondary sources to expand with**

- Lloyd N. Trefethen and David Bau III, *Numerical Linear Algebra*, SIAM, 1997 (the author's page <https://people.maths.ox.ac.uk/trefethen/text.html> describes it as "split into forty lectures, each about eight pages long" and offers the first five lectures). The standard short text for this lesson's whole subject: Householder triangularization, least squares, conditioning and stability, each in one lecture with proofs.
- Wikipedia, "Householder transformation", <https://en.wikipedia.org/wiki/Householder_transformation>: the reflection picture, the properties (eigenvalues ±1, determinant −1), the sign choice `α = −sgn(x₁)‖x‖₂` made to avoid "catastrophic cancellation", and the note that the transformation "was used in a 1958 paper by Alston Scott Householder".
- Wikipedia, "Gram–Schmidt process", section "Numerical stability", <https://en.wikipedia.org/wiki/Gram%E2%80%93Schmidt_process>: states that "the (classical) Gram–Schmidt process is numerically unstable", that the modified version "gives the same result as the original formula in exact arithmetic" and "introduces smaller errors in finite-precision arithmetic", and that "algorithms using Householder transformations are more stable than the stabilized Gram–Schmidt process".
- Alex Druinsky and Sivan Toledo, "How Accurate is inv(A)*b?", arXiv:1201.6035, 2012, <https://arxiv.org/abs/1201.6035>: a careful correction to the folklore. Its abstract states that "under reasonable assumptions on how the inverse is computed, x = inv(A)*b is as accurate as the solution computed by the best backward-stable solvers". Read it with lesson 068, which measures what the explicit inverse does lose: the small residual.

**Unverified**

- The growth rates "unit roundoff times κ" for modified Gram–Schmidt and "unit roundoff times κ²" for classical Gram–Schmidt, and "κ" against "κ²" for least squares by QR and by the normal equations, are reported here as measurements on the stated matrices. The theorems behind them (in the research literature and in the textbook above) were not opened for this layer, so the lesson's added text does not cite them as proved facts.
- Householder's 1958 paper was not opened: the publisher's page returned an access error. The date and attribution are given only as the Wikipedia article states them.
- The statement that `np.linalg.norm` of a vector overflows for entries near `10²⁰⁰` is a measurement on NumPy 2.5.4 on this machine; the documentation page does not describe the algorithm.
- SymPy's functions (`simplify`, `radsimp`, `eigenvals`) are shown by their output only; their documentation was not opened.

[Previous lesson: complex roots and eigenvalues](../../lessons/08_deeper_linear_algebra/066_complex_roots_factorization_and_eigenvalues.md) · [Course map](../../COURSE_MAP.md)
