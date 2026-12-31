# 069 Singular-value perturbations and uncertainty-aware numerical rank

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each formula, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it. Two words are used from the start, so here they are in one line each. A **perturbation** of a matrix `A` is a second matrix `E` of the same shape, usually with small entries, that is added to it: you wanted `A`, you hold `A + E`. A **singular value** of `A` is one of its stretch factors: the length of `Ax` for a particular unit-length input `x`. The first "Step by step" part computes both on numbers before any proof begins.

## Prerequisites

Use [025 on dimension and rank-nullity](../03_linear_algebra/025_spaces_bases_rank_and_nullspace.md),
[028 on singular values and SVD](../03_linear_algebra/028_symmetric_matrices_and_svd.md),
[029 on operator norms and conditioning](../03_linear_algebra/029_pca_conditioning_and_numerical_rank.md),
and [047's proved real spectral theorem](../05_calculus/047_hessians_extrema_and_the_spectral_theorem.md).
Review rounding and actual array contracts in
[063](../07_scientific_python/063_floating_point_rounding_and_error.md)
and [064](../07_scientific_python/064_numpy_dtypes_ownership_and_numerical_contracts.md).
Lesson [067's numerical QR chapter](067_numerical_orthogonality_householder_qr_and_least_squares.md) and the
[numerical QR project](../../projects/06_numerical_qr/README.md) explain unpivoted Householder
factorization and its diagonal rejection policy. This lesson derives the
missing perturbation theorem and gives a precise interpretation to a rank
threshold when a perturbation budget is actually supplied.

All matrices here are finite real matrices with m,n≥1. The uncertainty model
uses Euclidean/operator norms in declared coordinates. General numerical SVD
implementation and its error certification are future work; calling a library
does not itself supply a certified uncertainty budget.

## Learning goals

Prove both singular-value min–max characterizations using subspace dimensions.
Derive |σ_k(A+E)−σ_k(A)|≤‖E‖₂. Prove the operator-norm distance to the set of
rank-at-most-r matrices. Separate a certified lower bound on true rank from
a chosen effective-rank summary and an exact-rank assertion. Explain why
unpivoted QR diagonals can mislead, what a column pivot changes, and why
ordinary column pivoting is not by itself a strong rank-revealing guarantee.

## Mental model

A singular value is a stretching scale in an orthogonal input direction.
A perturbation budget δ lets every unit-input output move by at most δ.
No singular stretching scale can move by more than δ, even if its singular
vectors rotate. A stretching scale larger than δ therefore cannot disappear
within that uncertainty ball. A scale at or below δ can disappear in a
suitable perturbation, so the data alone cannot insist that it is nonzero.

This picture distinguishes distinguishable output scales from exact algebraic
dependence. It does not assign probabilities to perturbations or say that
every small scale is truly zero. It also does not mean each matrix entry has
independent error δ: the operator-norm budget constrains the whole map.

## Speaking the language

| Form | Spoken reading | Meaning and restriction |
| --- | --- | --- |
| ‖A‖₂ | “the operator two-norm of A” | max over unit x of ‖Ax‖₂; different from the entrywise Frobenius norm. |
| σ_k(A) | “singular value k of A” | A nonnegative stretching scale, ordered largest first, with the padding convention below. |
| S≤ℝⁿ | “S is a subspace of real n-space” | Closed under real sums and scalar multiples; it is not an entrywise inequality. |
| dim(S)=d | “S has dimension d” | Every basis has d independent directions. |
| min–max | “minimum of a maximum” | First inspect all unit vectors within one subspace, then choose the subspace. |
| ‖A−B‖₂≤δ | “A and B differ in operator norm by at most delta” | Every unit input sees output discrepancy at most δ. |
| rank≤r | “rank at most r” | At most r independent output directions; it does not mean exactly r. |
| certified lower bound | “a guaranteed minimum under the stated model” | Every matrix in the declared uncertainty set has at least that rank. |
| effective rank at δ | “number of scales larger than delta” | A chosen threshold summary, not an unconditional exact-rank theorem. |
| γ | “gamma” | A separately justified absolute bound on numerical singular-scale computation error. |
| Π | “capital pi” | A column-permutation matrix; multiplying BΠ reorders B's columns. |

When the formula uses all input directions, use n singular values
σ₁≥...≥σ_n≥0 from the n eigenvalues of AᵀA. The ordinary rectangular SVD list
has p=min(m,n) entries; when n>m, append n−m zeros. There are at most p
positive scales. This prevents falsely calling a wide map injective because
all p listed scales happen to be positive.

## The sphere extrema we actually need

Lesson 047 proves attainment of continuous extrema on finite-dimensional
unit spheres through bounded-coordinate subsequences and a closed limit.
The same proof applies to the unit sphere of any nonzero finite-dimensional
subspace S: choose an orthonormal basis of S and work in its coordinates.
The map x↦‖Ax‖ is continuous, so its minimum and maximum on that sphere
exist. We will prove attainment of the outer subspace optimization by
constructing explicit optimizing subspaces; no separate compactness theorem
for the set of all subspaces is being assumed.

If S,T are subspaces of ℝⁿ, then

```text
dim(S∩T) = dim(S)+dim(T)−dim(S+T)
          ≥ dim(S)+dim(T)−n.
```

For completeness, take a basis of S∩T and extend it separately to bases of
S and T. The union containing the common basis only once spans S+T.
It is independent: an equality of the extra S and extra T combinations
would put each in S∩T, forcing all those extra coefficients zero by the
extension-basis independence; the common coefficients then vanish too.
Counting this union proves the equality. If the two dimensions sum to
more than n, the intersection contains a nonzero vector, which may be
normalized to a unit vector.

### Step by step: the three objects of this lesson on numbers, then the two tools the proofs need

The section above is short and assumes a lot. This part first rebuilds, on one 2-by-2 matrix, the three objects that every later section uses: the singular values, the operator norm, and a perturbation. Then it slows down the two tools the section states: "a continuous function on a unit sphere has a largest and a smallest value", and the dimension count `dim(S∩T) ≥ dim(S)+dim(T)−n`.

One matrix is used throughout this lesson's added parts:

```text
A = [3 0]
    [4 5]
```

#### Idea 1: a singular value is a stretch factor, and you can compute it by hand

**Say it aloud.** Read `σ_k(A)` symbol by symbol as "sigma sub k of A". Read it by meaning as "the k-th largest stretch factor of the map A". Read `‖Ax‖` as "the norm of A x" or "the length of A x". Read `‖x‖ = 1` as "x has length one" or "x is a unit vector". Read `AᵀA` as "A transpose A"; by meaning it is "the table of dot products between the columns of A", called the **Gram matrix** of the columns. Do not read `σ_k` as "the k-th eigenvalue of A": singular values belong to every matrix, square or not, and they are never negative; eigenvalues belong to square matrices and can be negative or complex. The link between the two, from [lesson 028](../03_linear_algebra/028_symmetric_matrices_and_svd.md), is: the singular values of `A` are the nonnegative square roots of the eigenvalues of `AᵀA`.

**How to think about it.** Ask these questions in order.

1. *What kind of object is `A`?* A function. It takes a vector `x` with 2 components and returns the vector `Ax` with 2 components.
2. *What kind of object is `σ_k(A)`?* One nonnegative real number. A 2-by-2 matrix has two of them, written largest first: `σ₁ ≥ σ₂ ≥ 0`.
3. *What does it measure?* Feed `A` every input of length 1. The outputs have different lengths. The largest output length is `σ₁`. The smallest is `σ₂` (for a square matrix).
4. *What is fixed and what varies?* The matrix is fixed. The unit input `x` varies over the whole unit circle.
5. *What is the smallest example?* `A = diag(5, 2)`, the matrix with 5 and 2 on the diagonal and zeros elsewhere. The input `(1, 0)` is stretched to length 5, the input `(0, 1)` to length 2. So `σ₁ = 5`, `σ₂ = 2`.
6. *What is it not saying?* It does not say which input is stretched most; that is the job of the singular vectors. It does not say the entries of `A` are near `σ₁`.

**By hand, every step.** Find both singular values of `A = [[3, 0], [4, 5]]`.

1. Write the columns of `A`. Column 1 is `(3, 4)`. Column 2 is `(0, 5)`. (Reading a matrix by columns.)
2. Dot column 1 with itself: `3·3 + 4·4 = 9 + 16 = 25`. (Dot product, lesson 022.)
3. Dot column 1 with column 2: `3·0 + 4·5 = 0 + 20 = 20`.
4. Dot column 2 with itself: `0·0 + 5·5 = 25`.
5. Put the three numbers in a symmetric table. This is the Gram matrix `G = AᵀA = [[25, 20], [20, 25]]`. (Entry `(i, j)` of `AᵀA` is column `i` of `A` dotted with column `j` of `A`.)
6. Add the diagonal of `G`: `25 + 25 = 50`. This sum is the **trace**. (Definition of trace.)
7. Compute the determinant of `G`: `25·25 − 20·20 = 625 − 400 = 225`. (2-by-2 determinant: product of the diagonal minus product of the other two entries.)
8. The eigenvalues `λ` of a 2-by-2 matrix solve `λ² − (trace)·λ + (determinant) = 0`. Here: `λ² − 50λ + 225 = 0`. (Characteristic equation, lesson 026.)
9. Compute the discriminant: `50² − 4·225 = 2500 − 900 = 1600`. (Quadratic formula, lesson 013.)
10. Take its square root: `√1600 = 40`.
11. The two roots are `(50 + 40)/2 = 45` and `(50 − 40)/2 = 5`. (Quadratic formula.)
12. Take nonnegative square roots: `σ₁ = √45 = √(9·5) = 3√5 ≈ 6.708204` and `σ₂ = √5 ≈ 2.236068`. (Singular values are the square roots of the eigenvalues of `AᵀA`.)

Check by a different route. For a square matrix the product of the singular values equals the size of the determinant. `σ₁·σ₂ = √45·√5 = √225 = 15`. The determinant of `A` is `3·5 − 0·4 = 15`. The check agrees.

A second check: find the input that is stretched most. Subtract 45 from the diagonal of `G`: `[[−20, 20], [20, −20]]`. A vector `(a, b)` sent to zero by this table satisfies `−20a + 20b = 0`, so `a = b`. The unit vector in that direction is `v₁ = (1, 1)/√2`. Then `A·(1, 1) = (3·1 + 0·1, 4·1 + 5·1) = (3, 9)`. Its length is `√(9 + 81) = √90`. Divide by `√2` because the input was `(1, 1)/√2`: `√90/√2 = √45`. The stretch of `v₁` is `σ₁`.

**In Python, line by line.** The snippet repeats steps 1 to 12 with exact fractions. It uses plain Python only: `fractions.Fraction` for exact arithmetic and `math` for the two square roots at the end.

<!-- run:069-01 -->
```python
from fractions import Fraction
import math

A = [[Fraction(3), Fraction(0)],
     [Fraction(4), Fraction(5)]]

# Step 1: the Gram matrix G = A^T A, entry (i, j) = column i of A dotted with column j of A
G = [[sum(A[k][i] * A[k][j] for k in range(2)) for j in range(2)] for i in range(2)]
print("G = A^T A =", [[str(x) for x in row] for row in G])

# Step 2: trace and determinant of G
trace = G[0][0] + G[1][1]
det = G[0][0] * G[1][1] - G[0][1] * G[1][0]
print("trace =", trace, "  determinant =", det)

# Step 3: eigenvalues of G solve  lam^2 - trace*lam + det = 0
disc = trace * trace - 4 * det
root = math.isqrt(int(disc))                 # exact integer square root: 40 * 40 = 1600
print("discriminant =", disc, "  its square root =", root)
lam_big = (trace + root) / 2
lam_small = (trace - root) / 2
print("eigenvalues of G:", lam_big, lam_small)

# Step 4: singular values are the nonnegative square roots
sigma1 = math.sqrt(lam_big)
sigma2 = math.sqrt(lam_small)
print(f"sigma_1 = sqrt({lam_big}) = {sigma1:.6f}")
print(f"sigma_2 = sqrt({lam_small}) = {sigma2:.6f}")
print(f"check: sigma_1 * sigma_2 = {sigma1 * sigma2:.6f}, |det A| = {abs(3 * 5 - 0 * 4)}")
```
<!-- out:069-01 -->
```text
G = A^T A = [['25', '20'], ['20', '25']]
trace = 50   determinant = 225
discriminant = 1600   its square root = 40
eigenvalues of G: 45 5
sigma_1 = sqrt(45) = 6.708204
sigma_2 = sqrt(5) = 2.236068
check: sigma_1 * sigma_2 = 15.000000, |det A| = 15
```

- `A = [[Fraction(3), Fraction(0)], [Fraction(4), Fraction(5)]]`: a list of two rows. `A[k][i]` is the entry in row `k`, column `i`, both counted from 0. Say: "A is a list of rows".
- `G = [[sum(A[k][i] * A[k][j] for k in range(2)) for j in range(2)] for i in range(2)]`: for each pair `(i, j)` add up `A[k][i]·A[k][j]` over the rows `k`. That is column `i` dotted with column `j`. After this line `G` holds `[[25, 20], [20, 25]]`. Say: "G i j is the dot product of column i and column j".
- `trace = G[0][0] + G[1][1]` holds 50. `det = G[0][0] * G[1][1] - G[0][1] * G[1][0]` holds 225.
- `disc = trace * trace - 4 * det` holds 1600. `math.isqrt(int(disc))` is the exact integer square root, 40. An integer square root is used so that no rounding enters before the last step.
- `lam_big`, `lam_small`: the two eigenvalues of `G`, 45 and 5, still exact.
- `sigma1 = math.sqrt(lam_big)`: the first place where a float appears. `√45` is not a fraction, so from here on the printed digits are rounded.
- The last line checks `σ₁·σ₂` against `|det A|`.

**Picture.** Look first at the left panel: it shows every allowed input, the circle of unit vectors. Then look at the right panel: it shows where `A` sends that circle. The image is an ellipse. The solid blue arrow on the left is the input `v₁ = (1, 1)/√2`; the solid blue arrow on the right is its output `Av₁`, the longest radius of the ellipse, of length `σ₁ ≈ 6.708`. The dashed orange arrow on the left is `v₂ = (−1, 1)/√2`; on the right its output is the shortest radius, of length `σ₂ ≈ 2.236`. Conclude: the two singular values are the longest and shortest radii of the output ellipse, and the inputs that produce them are perpendicular to each other.

![Left: the unit circle with two perpendicular unit vectors at 45 and 135 degrees. Right: the ellipse that the matrix with rows 3, 0 and 4, 5 makes from the circle, with the longest radius of length 6.708 and the shortest radius of length 2.236 marked](../../figures/069_circle_to_ellipse.png)

#### Idea 2: the operator norm is the largest stretch factor

**Say it aloud.** Read `‖A‖₂` as "the operator two-norm of A" or "the spectral norm of A". By meaning: "the largest length that A can give to a unit-length input". In symbols, `‖A‖₂ = max over unit x of ‖Ax‖`, and it equals `σ₁(A)`. Do not say "the norm of A" without saying which norm. The **Frobenius norm** `‖A‖_F` is a different number: the square root of the sum of the squares of all entries. For our `A`: `‖A‖_F = √(9 + 0 + 16 + 25) = √50 ≈ 7.071`, while `‖A‖₂ = √45 ≈ 6.708`.

**How to think about it.** The operator norm answers one question: "what is the worst case, over all inputs of length 1, of the output length?" It is a guarantee: for every vector `x`, of any length, `‖Ax‖ ≤ ‖A‖₂·‖x‖`. That inequality is the only property of the operator norm that the proofs below use. The Frobenius norm is never smaller than the operator norm (a later section proves it), so a Frobenius bound is a valid but looser guarantee.

#### Idea 3: a continuous function on the unit circle has a largest and a smallest value

**Say it aloud.** The lesson says "the map x↦‖Ax‖ is continuous, so its minimum and maximum on that sphere exist". Read `x↦‖Ax‖` as "x maps to the norm of A x": the function whose input is a vector and whose output is the length of `Ax`. **Continuous** means: a small change of the input causes only a small change of the output. The **unit sphere** of a space is the set of its vectors of length 1; in the plane it is the unit circle. "Attained" means there is an actual vector at which the largest value occurs, not only values that creep toward a limit.

**How to think about it.**

1. *Why does existence need an argument at all?* Because some sets have no largest element. The numbers `0.9, 0.99, 0.999, …` are all below 1 and none of them is the largest. If the maximum of `‖Ax‖` were like that, `σ₁` would not be the stretch of any actual vector.
2. *What rules that out here?* Two facts about the unit sphere in finite dimensions: it is bounded (no coordinate exceeds 1 in size) and it is closed (a limit of unit vectors is a unit vector). [Lesson 047](../05_calculus/047_hessians_extrema_and_the_spectral_theorem.md) proves that a continuous function on such a set attains its extremes.
3. *What would break it?* Removing a point from the circle (then the set is not closed), or using an unbounded set such as a whole line.
4. *What is it not saying?* It does not say the maximizing vector is unique. If `x` gives the largest stretch then so does `−x`, because `‖A(−x)‖ = ‖Ax‖`.

**In Python, line by line.** The snippet walks around the unit circle and measures the stretch at each angle. This is plain Python with `math`. `math.hypot(a, b)` returns `√(a² + b²)`, the length of the vector `(a, b)`; the Python documentation describes it as the Euclidean norm.

<!-- run:069-02 -->
```python
import math

A = [[3.0, 0.0],
     [4.0, 5.0]]

def stretch(theta):
    x = (math.cos(theta), math.sin(theta))          # a unit vector at angle theta
    y = (A[0][0] * x[0] + A[0][1] * x[1],           # y = A x, first component
         A[1][0] * x[0] + A[1][1] * x[1])           # second component
    return math.hypot(y[0], y[1])                   # the length of A x

print("angle (degrees)   length of A x")
for degrees in [0, 30, 45, 60, 90, 120, 135, 150]:
    print(f"{degrees:>8}          {stretch(math.radians(degrees)):.6f}")

steps = 3600                                        # scan the circle in steps of 0.1 degree
lengths = [stretch(2 * math.pi * k / steps) for k in range(steps)]
print(f"largest length found:  {max(lengths):.6f}   (3*sqrt(5) = {3 * math.sqrt(5):.6f})")
print(f"smallest length found: {min(lengths):.6f}   (sqrt(5)   = {math.sqrt(5):.6f})")
print("angle of the largest: ", lengths.index(max(lengths)) / 10, "degrees")
print("angle of the smallest:", lengths.index(min(lengths)) / 10, "degrees")
```
<!-- out:069-02 -->
```text
angle (degrees)   length of A x
       0          5.000000
      30          6.505421
      45          6.708204
      60          6.505421
      90          5.000000
     120          2.771190
     135          2.236068
     150          2.771190
largest length found:  6.708204   (3*sqrt(5) = 6.708204)
smallest length found: 2.236068   (sqrt(5)   = 2.236068)
angle of the largest:  45.0 degrees
angle of the smallest: 135.0 degrees
```

- `def stretch(theta)`: a function of one angle. Inside, `x = (math.cos(theta), math.sin(theta))` is the unit vector at angle `theta` (lesson 017: every point of the unit circle is `(cos θ, sin θ)`).
- `y = (A[0][0] * x[0] + A[0][1] * x[1], …)`: the matrix-vector product written out, one output component per line.
- `return math.hypot(y[0], y[1])`: the length of `Ax`. Say: "stretch of theta is the length of A times the unit vector at angle theta".
- The first loop prints eight angles. The stretch rises from 5 at 0°, peaks at 45°, falls back to 5 at 90°, reaches its lowest value at 135°.
- `lengths = [stretch(2 * math.pi * k / steps) for k in range(steps)]`: 3600 angles, 0.1 degree apart. `max(lengths)` and `min(lengths)` are the largest and smallest stretch found.
- The scan finds `6.708204` and `2.236068`, the same six decimals as `3√5` and `√5` from the hand calculation, at 45° and 135°: the directions `v₁` and `v₂` of the picture.

A scan like this is evidence, not a proof: it tested 3600 vectors out of infinitely many. The proof is the hand calculation plus the theorem from lesson 047.

#### Idea 4: two subspaces that are too big to avoid each other

**Say it aloud.** Read `dim(S∩T) = dim(S)+dim(T)−dim(S+T)` as "the dimension of S intersect T equals the dimension of S plus the dimension of T minus the dimension of S plus T". By meaning: "count the independent directions of S, count those of T, and subtract the dimension of their sum; what remains counts the shared directions". Here `S∩T` ("S intersect T") is the set of vectors that lie in both subspaces. `S+T` ("S plus T", the **sum** of the subspaces) is the set of all `s + t` with `s` in `S` and `t` in `T`. Do not read `S+T` as the union: the union of two different lines through zero is two lines, which is not a subspace; their sum is the whole plane they span.

**How to think about it.**

1. *What kind of objects are these?* `S` and `T` are subspaces of `ℝⁿ` (lesson 025). `dim` of each is a whole number between 0 and `n`.
2. *What is the claim used for?* Only for its consequence: if `dim(S) + dim(T) > n`, then `S∩T` has dimension at least 1, so it contains a nonzero vector, which can be scaled to length 1. Every proof in this lesson gets its test vector this way.
3. *What is the smallest example?* Two different planes through zero in `ℝ³`. `2 + 2 − 3 = 1`: they must share at least a line. Two lines through zero in `ℝ³`: `1 + 1 − 3 = −1`, so the bound says nothing, and indeed two lines can meet only at zero.
4. *What would break it?* Sets that are not subspaces. Two parallel planes that miss the origin share nothing.

**By hand, every step.** Take `n = 3`. Let `S` be the floor plane, spanned by `(1, 0, 0)` and `(0, 1, 0)`. Let `T` be the plane spanned by `(1, 1, 1)` and `(0, 1, 2)`.

1. `dim(S) = 2`: its two spanning vectors are independent (neither is a multiple of the other).
2. `dim(T) = 2`: `(0, 1, 2)` is not a multiple of `(1, 1, 1)` because its first component is 0.
3. The bound: `dim(S∩T) ≥ 2 + 2 − 3 = 1`. So a nonzero common vector must exist. Now find it.
4. A vector of `T` is `a·(1, 1, 1) + b·(0, 1, 2) = (a, a + b, a + 2b)`. (Definition of span.)
5. A vector is in `S` exactly when its third component is 0. Set `a + 2b = 0`. (Definition of the floor plane.)
6. Choose `b = −1`. Then `a = 2`. (Solve the one equation.)
7. The vector is `(2, 2 − 1, 2 − 2) = (2, 1, 0)`. It is in `T` by step 4 and in `S` by step 5.
8. Its length is `√(4 + 1 + 0) = √5`. Divide by it: the unit vector `(2, 1, 0)/√5 ≈ (0.894427, 0.447214, 0)` lies in both planes.

Check by a different route: the equality form. `S + T` contains `(1, 0, 0)`, `(0, 1, 0)` and `(1, 1, 1)`; subtracting the first two from the third leaves `(0, 0, 1)`, so `S + T` is all of `ℝ³` and has dimension 3. Then `dim(S∩T) = 2 + 2 − 3 = 1`: the common vectors are exactly the multiples of `(2, 1, 0)`.

**In Python, line by line.** This snippet uses NumPy, taught in lessons 061 to 064. `np.linalg.matrix_rank` counts computed singular values above a threshold. Here that numerical count agrees with the exact number of independent columns; a later section explains the threshold.

<!-- run:069-03 -->
```python
import numpy as np

S = np.array([[1, 0, 0],
              [0, 1, 0]], dtype=float).T      # columns span S: the floor plane z = 0
T = np.array([[1, 1, 1],
              [0, 1, 2]], dtype=float).T      # columns span T: another plane through zero

dim_S = np.linalg.matrix_rank(S)
dim_T = np.linalg.matrix_rank(T)
both = np.hstack([S, T])                      # 3 rows, 4 columns: all four spanning vectors
dim_sum = np.linalg.matrix_rank(both)
print("dim S =", dim_S, "  dim T =", dim_T, "  dim(S + T) =", dim_sum)
print("dim(S ∩ T) = dim S + dim T - dim(S + T) =", dim_S + dim_T - dim_sum)
print("lower bound dim S + dim T - n =", dim_S + dim_T - 3)

w = 2 * T[:, 0] - 1 * T[:, 1]                 # the combination found by hand
print("w = 2*(1,1,1) - 1*(0,1,2) =", w)
print("w is in S (third component zero):", w[2] == 0)
unit = w / np.linalg.norm(w)
print("unit vector in S ∩ T:", np.round(unit, 6), "  length:", round(float(np.linalg.norm(unit)), 12))
```
<!-- out:069-03 -->
```text
dim S = 2   dim T = 2   dim(S + T) = 3
dim(S ∩ T) = dim S + dim T - dim(S + T) = 1
lower bound dim S + dim T - n = 1
w = 2*(1,1,1) - 1*(0,1,2) = [2. 1. 0.]
w is in S (third component zero): True
unit vector in S ∩ T: [0.894427 0.447214 0.      ]   length: 1.0
```

- `S = np.array([[1, 0, 0], [0, 1, 0]], dtype=float).T`: the two spanning vectors are typed as rows, and `.T` (transpose) turns them into columns. `S` has shape `(3, 2)`.
- `dim_S = np.linalg.matrix_rank(S)`: the dimension of the span of the columns, 2.
- `both = np.hstack([S, T])`: the four columns side by side, shape `(3, 4)`. Its column space is `S + T`. Say: "h-stack S and T".
- `dim_sum = np.linalg.matrix_rank(both)` is 3, so the intersection has dimension `2 + 2 − 3 = 1`.
- `w = 2 * T[:, 0] - 1 * T[:, 1]`: `T[:, 0]` is the first column of `T`. This is the combination from hand step 6.
- `unit = w / np.linalg.norm(w)`: divide by the length to get a unit vector.

**Common mistake.** Reading the bound as an equality. `dim(S) + dim(T) − n` is a lower bound for `dim(S∩T)`. Take `S = T =` the floor plane in `ℝ³`: the bound gives `2 + 2 − 3 = 1`, but `S∩T = S` has dimension 2. The original text says the same in worked solution 1: "It can be larger". The proofs below only ever need "at least 1".

## Prove the singular-value min–max formulas

The proved spectral theorem gives an orthonormal basis v₁,...,v_n for AᵀA,
with eigenvalues σ_i² ordered decreasingly. For x=Σ_i c_i v_i,

```text
‖Ax‖² = xᵀAᵀAx = Σ_i σ_i² c_i²,
‖x‖² = Σ_i c_i².
```

For k between 1 and n define V_first=span(v₁,...,v_k) and
V_tail=span(v_k,...,v_n). Their dimensions are k and n−k+1.
Every unit x in V_first satisfies ‖Ax‖≥σ_k; every unit x in V_tail
satisfies ‖Ax‖≤σ_k. The vector v_k attains equality in both.

Now take any S with dim(S)=n−k+1. Since dim(S)+dim(V_first)=n+1,
S intersects V_first in a nonzero direction. A unit vector in that
intersection has ‖Ax‖≥σ_k, so the maximum over S's sphere is at least σ_k.
Choosing S=V_tail makes that maximum exactly σ_k. We have proved

```text
σ_k(A) = min_(dim S = n−k+1) max_(x∈S, ‖x‖=1) ‖Ax‖.      (1)
```

For the other ordering, take any T of dimension k. Its intersection with
V_tail is nonzero by the same dimension count. A unit vector there has
‖Ax‖≤σ_k, so the minimum over T's sphere is at most σ_k. Choosing
T=V_first attains σ_k. Thus

```text
σ_k(A) = max_(dim T = k) min_(x∈T, ‖x‖=1) ‖Ax‖.           (2)
```

These **variational characterizations** describe singular values by
optimizing over vectors and subspaces. They do not depend on selecting
unique singular vectors: repeated values allow several optimizing
subspaces. At k=1, formula (1) uses S=ℝⁿ and gives ‖A‖₂=σ₁.
At k=n, formula (2) uses T=ℝⁿ and gives σ_n=min_unit‖Ax‖. For a wide
matrix this last value is zero because its nullspace is nontrivial.

### Step by step: the min–max formulas

This is the hardest section of the lesson. It proves two formulas that describe the `k`-th singular value without mentioning singular vectors. Everything later (the perturbation bound, the distance to low rank) is a short consequence. The plan here: read the formulas aloud, work every piece on `A = diag(5, 2, 0)`, then go through the proof one step at a time.

#### Idea 1: in the right coordinates, the squared stretch is a weighted sum

**Say it aloud.** Read `x = Σ_i c_i v_i` as "x equals the sum over i of c sub i times v sub i": x written in the orthonormal basis `v₁, …, v_n`, with coordinates `c₁, …, c_n`. Read `‖Ax‖² = Σ_i σ_i² c_i²` as "the squared length of A x equals the sum over i of sigma i squared times c i squared". By meaning: "each coordinate of x is stretched by its own factor, and the squared lengths add up, as in the Pythagorean theorem". Read `‖x‖² = Σ_i c_i²` as "the squared length of x is the sum of its squared coordinates".

**How to think about it.**

1. *Where do the `v_i` come from?* They are an orthonormal list of eigenvectors of the symmetric matrix `AᵀA`. The spectral theorem (lesson 047) says such a list exists. **Orthonormal** means each has length 1 and any two different ones have dot product 0.
2. *Why is the formula true?* `‖Ax‖² = (Ax)·(Ax) = xᵀAᵀAx`. Put `x = Σ c_i v_i`. Then `AᵀAx = Σ c_i σ_i² v_i`, because `AᵀA v_i = σ_i² v_i`. Dot with `x = Σ c_j v_j`: every cross term has `v_j·v_i = 0`, every matching term has `v_i·v_i = 1`. What remains is `Σ σ_i² c_i²`.
3. *What is the smallest example?* `A = diag(5, 2, 0)`. Then `AᵀA = diag(25, 4, 0)`, the basis is `e₁ = (1,0,0)`, `e₂ = (0,1,0)`, `e₃ = (0,0,1)`, and the coordinates `c_i` are the ordinary components of `x`.
4. *What is it not saying?* It does not say `A` is diagonal. It says the squared-length function `x ↦ ‖Ax‖²` looks diagonal in the basis `v_i`.

**By hand, every step.** `A = diag(5, 2, 0)`, so `σ₁ = 5`, `σ₂ = 2`, `σ₃ = 0`, and `n = 3`. Take `x = (0.6, 0.8, 0)`.

1. `‖x‖² = 0.6² + 0.8² + 0² = 0.36 + 0.64 + 0 = 1`. So `x` is a unit vector.
2. `Ax = (5·0.6, 2·0.8, 0·0) = (3, 1.6, 0)`. (A diagonal matrix scales each component.)
3. `‖Ax‖² = 3² + 1.6² + 0² = 9 + 2.56 = 11.56`.
4. By the formula: `σ₁²c₁² + σ₂²c₂² + σ₃²c₃² = 25·0.36 + 4·0.64 + 0·0 = 9 + 2.56 + 0 = 11.56`. The two routes agree.
5. `‖Ax‖ = √11.56 = 3.4`. It lies between `σ₂ = 2` and `σ₁ = 5`.

#### Idea 2: two special subspaces, one where the stretch is at least σ_k and one where it is at most σ_k

**Say it aloud.** Read `V_first = span(v₁, …, v_k)` as "V first is the span of v one through v k": all combinations of the `k` most-stretched directions. Read `V_tail = span(v_k, …, v_n)` as "V tail is the span of v k through v n": all combinations of the direction number `k` and every less-stretched one. Note that `v_k` belongs to both. `V_first` has dimension `k`. `V_tail` has dimension `n − k + 1`: count the indices `k, k+1, …, n`; there are `n − k + 1` of them.

**By hand, every step.** Keep `A = diag(5, 2, 0)` and take `k = 2`, so `σ_k = 2`. Then `V_first = span(e₁, e₂)` and `V_tail = span(e₂, e₃)`.

1. A unit vector in `V_first` is `(c₁, c₂, 0)` with `c₁² + c₂² = 1`.
2. Its squared stretch is `25c₁² + 4c₂²`. (Idea 1.)
3. Split `25c₁²` as `4c₁² + 21c₁²`: the squared stretch is `4c₁² + 4c₂² + 21c₁²`. (Arithmetic: `25 = 4 + 21`.)
4. Factor: `4(c₁² + c₂²) + 21c₁² = 4·1 + 21c₁² = 4 + 21c₁²`. (Distributive law; step 1.)
5. `21c₁² ≥ 0`, so the squared stretch is at least 4, and the stretch is at least 2. Equality holds when `c₁ = 0`, that is at `x = e₂`. So: **in `V_first` every unit vector is stretched by at least `σ₂`.**
6. A unit vector in `V_tail` is `(0, c₂, c₃)` with `c₂² + c₃² = 1`.
7. Its squared stretch is `4c₂² + 0·c₃² = 4c₂²`.
8. `c₂² ≤ c₂² + c₃² = 1`, so the squared stretch is at most 4 and the stretch is at most 2. Equality at `x = e₂`. So: **in `V_tail` every unit vector is stretched by at most `σ₂`.**

The general version replaces 25, 4, 0 by `σ₁², …, σ_n²`. In `V_first` every `σ_i²` that appears has `i ≤ k`, so it is at least `σ_k²`; in `V_tail` every one has `i ≥ k`, so it is at most `σ_k²`. This is the only place where the ordering `σ₁ ≥ σ₂ ≥ … ≥ σ_n` is used.

#### Idea 3: formula (1), "the smallest possible largest stretch"

**Say it aloud.** Read

```text
σ_k(A) = min_(dim S = n−k+1) max_(x∈S, ‖x‖=1) ‖Ax‖
```

symbol by symbol as "sigma k of A equals the minimum, over all subspaces S of dimension n minus k plus one, of the maximum, over unit vectors x in S, of the norm of A x". Read it by meaning as a two-player game: "an opponent picks a subspace S of dimension n − k + 1 and wants the stretch small; then I pick the most-stretched unit vector inside S. The best the opponent can do is hold me to σ_k." Read the inner part first: `max_(x∈S, ‖x‖=1) ‖Ax‖` is one number for each `S`, "the largest stretch available inside S". Then the outer `min` chooses the `S` that makes that number smallest. Do not read it as "the minimum of ‖Ax‖": the minimum is taken over subspaces, not over vectors.

**How to think about it.**

1. *What kind of object is on each side?* Left: one number. Right: one number, produced by two nested optimizations.
2. *What varies in the inner maximum?* The unit vector `x`, inside a fixed `S`. *In the outer minimum?* The subspace `S`, among all subspaces of one fixed dimension.
3. *Why that dimension?* `n − k + 1` is the smallest dimension that forces `S` to meet `V_first` (dimension `k`): `(n − k + 1) + k = n + 1 > n`. One dimension less and `S` could avoid `V_first` entirely.
4. *Check the two extreme cases.* `k = 1`: `S` has dimension `n`, so `S = ℝⁿ`, there is nothing to minimize over, and the formula says `σ₁ = max ‖Ax‖`, the operator norm. `k = n`: `S` has dimension 1, a line; the largest stretch on a line is the stretch of its unit vector; minimizing over lines gives the smallest stretch of any unit vector, `σ_n`.

**By hand, every step.** The proof, for `A = diag(5, 2, 0)`, `k = 2`, then in general. To show: the smallest possible "max over a 2-dimensional `S`" is exactly `σ₂ = 2`.

*Part A: no `S` does better than 2.*

1. Take any subspace `S` of `ℝ³` with `dim(S) = n − k + 1 = 2`. (The opponent's choice. Nothing else is assumed about `S`.)
2. `dim(S) + dim(V_first) = 2 + 2 = 4 > 3 = n`. (Count.)
3. So `S∩V_first` contains a unit vector `x₀`. (The dimension count of the previous section.)
4. `x₀` is in `V_first`, so `‖Ax₀‖ ≥ 2`. (Idea 2, step 5.)
5. `x₀` is in `S`, so the maximum of `‖Ax‖` over unit vectors of `S` is at least `‖Ax₀‖`. (A maximum is at least any one of the values.)
6. Chain steps 4 and 5: the maximum over `S` is at least 2. This holds for every allowed `S`.

*Part B: one `S` achieves exactly 2.*

7. Choose `S = V_tail = span(e₂, e₃)`. Its dimension is 2, so it is allowed.
8. Every unit vector in it is stretched by at most 2, and `e₂` by exactly 2. (Idea 2, step 8.) So the maximum over this `S` is exactly 2.

*Conclusion.*

9. Every allowed `S` gives a maximum of at least 2 (Part A), and one allowed `S` gives exactly 2 (Part B). So the minimum over `S` of the maximum is 2 `= σ₂`.

A concrete instance of Part A: let `S` be spanned by `(1, 0, 1)/√2` and `e₂`. A vector of `S` is `a·(1, 0, 1)/√2 + b·e₂ = (a/√2, b, a/√2)`. It lies in `V_first` when its third component is 0, that is `a = 0`. So `x₀ = e₂`, with `‖Ae₂‖ = 2`. The largest stretch in this `S` is at `a = 1, b = 0`: `A·(1, 0, 1)/√2 = (5/√2, 0, 0)`, length `5/√2 ≈ 3.5355`. That is above 2, as Part A promises.

Where each hypothesis is used: the orthonormal eigenvector basis (the spectral theorem) gives Idea 1; the ordering of the `σ_i` gives Idea 2; the dimension count gives step 3; attainment of the maximum on a sphere makes `max` over `S` a real, attained number in step 5.

#### Idea 4: formula (2), "the largest possible smallest stretch"

**Say it aloud.** Read `σ_k(A) = max_(dim T = k) min_(x∈T, ‖x‖=1) ‖Ax‖` as "sigma k of A equals the maximum, over subspaces T of dimension k, of the minimum, over unit vectors x in T, of the norm of A x". By meaning: "I pick a k-dimensional subspace T and want every unit vector in it stretched a lot; the opponent then picks the least-stretched unit vector in T. The best I can do is guarantee σ_k."

**By hand, every step.** Same matrix, `k = 2`.

1. Take any `T` with `dim(T) = 2`.
2. `dim(T) + dim(V_tail) = 2 + 2 = 4 > 3`, so `T∩V_tail` contains a unit vector `x₀`. (Dimension count.)
3. `‖Ax₀‖ ≤ 2` because `x₀` is in `V_tail`. (Idea 2, step 8.)
4. The minimum of `‖Ax‖` over unit vectors of `T` is at most `‖Ax₀‖ ≤ 2`. (A minimum is at most any one of the values.)
5. Choose `T = V_first`: every unit vector is stretched by at least 2 and `e₂` by exactly 2, so the minimum over this `T` is exactly 2.
6. So the maximum over `T` of the minimum is 2 `= σ₂`.

**In Python, line by line.** The snippet tests both formulas on 5000 random planes. For a plane with orthonormal basis `Q` (3 rows, 2 columns), every unit vector of the plane is `Qz` with `z` a unit vector of `ℝ²`, because `‖Qz‖ = ‖z‖` when the columns of `Q` are orthonormal. So the stretches available inside the plane are the stretches of the 3-by-2 matrix `AQ`: its largest singular value is "max over the plane" and its smallest is "min over the plane".

<!-- run:069-04 -->
```python
import numpy as np

A = np.diag([5.0, 2.0, 0.0])          # singular values 5, 2, 0; n = 3 input directions
k = 2                                 # we test the formulas for sigma_2 = 2
rng = np.random.default_rng(0)

def random_plane():
    """An orthonormal basis (3 rows, 2 columns) of a random 2-dimensional subspace of R^3."""
    M = rng.normal(size=(3, 2))
    Q, _ = np.linalg.qr(M)
    return Q

max_over_plane = []                   # formula (1): dim S = n - k + 1 = 2
min_over_plane = []                   # formula (2): dim T = k = 2
for _ in range(5000):
    Q = random_plane()
    s = np.linalg.svd(A @ Q, compute_uv=False)   # stretches of A restricted to the plane
    max_over_plane.append(s[0])
    min_over_plane.append(s[-1])

print("5000 random planes")
print(f"the first three planes: max {max_over_plane[0]:.4f} {max_over_plane[1]:.4f} {max_over_plane[2]:.4f}"
      f"   min {min_over_plane[0]:.4f} {min_over_plane[1]:.4f} {min_over_plane[2]:.4f}")
print(f"smallest 'max over the plane': {min(max_over_plane):.6f}   (never below sigma_2 = 2)")
print(f"largest  'min over the plane': {max(min_over_plane):.6f}   (never above sigma_2 = 2)")

tail = np.array([[0, 1, 0], [0, 0, 1]], dtype=float).T     # span(e2, e3)
first = np.array([[1, 0, 0], [0, 1, 0]], dtype=float).T    # span(e1, e2)
print("max over span(e2, e3):", np.linalg.svd(A @ tail, compute_uv=False)[0])
print("min over span(e1, e2):", np.linalg.svd(A @ first, compute_uv=False)[-1])
```
<!-- out:069-04 -->
```text
5000 random planes
the first three planes: max 2.0864 4.1613 5.0000   min 1.5369 1.6504 1.8367
smallest 'max over the plane': 2.000012   (never below sigma_2 = 2)
largest  'min over the plane': 2.000000   (never above sigma_2 = 2)
max over span(e2, e3): 2.0
min over span(e1, e2): 2.0
```

- `A = np.diag([5.0, 2.0, 0.0])`: the 3-by-3 diagonal matrix.
- `rng = np.random.default_rng(0)`: a random number generator with seed 0, so the run repeats exactly.
- `M = rng.normal(size=(3, 2))`: 3 rows, 2 columns of random numbers. Its two columns span a random plane.
- `Q, _ = np.linalg.qr(M)`: the QR factorization of lesson 067. `Q` has orthonormal columns spanning the same plane. The `_` is a name for a value we do not use (the triangular factor).
- `s = np.linalg.svd(A @ Q, compute_uv=False)`: the singular values of `AQ`, largest first. `compute_uv=False` asks for the values only. `s[0]` is the largest, `s[-1]` the last (smallest).
- The two `print` lines after the loop are the content of the theorem: across 5000 planes the smallest "max" was `2.000012` and the largest "min" was `2.000000`. Neither crossed 2.
- The last two lines evaluate the two optimal planes of the proof and get exactly 2.0.

**Picture.** Look first at the red dashed line at 2: that is `σ₂`. The solid blue bars count planes by their largest inside stretch; every blue bar is at or to the right of the line. The hatched orange bars count the same planes by their smallest inside stretch; every orange bar is at or to the left. The horizontal axis is a stretch (a length); the vertical axis is a number of planes. Conclude: `σ₂` is at once the lowest value a "max over a plane" can take and the highest value a "min over a plane" can take, and random planes rarely come close to either extreme.

![Histogram for 5000 random planes: hatched orange bars for the smallest stretch inside each plane lie between 0 and 2, solid blue bars for the largest stretch lie between 2 and 5, with a dashed vertical line at sigma two equals 2](../../figures/069_minmax_planes.png)

**Common mistake.** Using the wrong dimension in formula (1). With `dim S = k` instead of `n − k + 1` the formula gives a different singular value. For `A = diag(5, 2, 0)` and `k = 1`: the correct `S` has dimension 3 (all of `ℝ³`) and the result is `σ₁ = 5`. With `dim S = 1` the opponent picks the line through `e₃`, where the stretch is 0, and the "formula" returns `0 = σ₃`. To notice the mistake, test `k = 1`: the answer must be the operator norm.

**Why a researcher cares.** The min–max formulas are why singular values are trustworthy summaries of a weight matrix even when singular vectors are not. A statement such as "the top singular value of this layer is 42" ([Chapter 17, section 17.6](../../../tutorial/17_linear_algebra_deeper.md) reports `σ₁ = 42` for a GPT-2 matrix) is a statement about a maximum over all inputs, and the formulas say the same kind of statement exists for every `σ_k`, with no need to identify "the" `k`-th direction. For distinct positive singular values, each singular direction is well defined up to sign. Nearby values can make those directions very sensitive to perturbations: a later example shows a 31.7 degree swing from an error of size one millionth. At an exact tie, the individual directions within the tied subspace are not unique. The sorted singular values remain well defined in both cases.

## Derive the perturbation inequality

Let A and B be the same m-by-n shape, B=A+E, and δ=‖E‖₂. For every
unit vector x, the triangle inequality and its reverse give

```text
‖Bx‖ ≤ ‖Ax‖+δ,
‖Ax‖ ≤ ‖Bx‖+δ.
```

For every fixed allowed subspace S, taking maxima in the first inequality
gives max_S‖Bx‖≤max_S‖Ax‖+δ. Use the explicit minimizing tail subspace
for A in (1): σ_k(B)≤σ_k(A)+δ. Swap A,B; their difference has the same
operator norm, so σ_k(A)≤σ_k(B)+δ. Therefore

```text
|σ_k(A+E)−σ_k(A)| ≤ ‖E‖₂,     1≤k≤n.                     (3)
```

This is an absolute singular-value perturbation bound, often called a
singular-value Weyl inequality. **Lipschitz** here means the output change
is bounded by a constant times the input change; for each ordered singular
value that constant is one in operator norm. The proof did not compare
individual singular vectors, which need not be similarly stable near ties.

For A=diag(5,2), E=diag(0,−0.1), the second value changes from 2 to 1.9
and ‖E‖₂=0.1; equality holds. An absolute change of 0.1 has relative size
0.05 for a scale 2 but relative size 100 for a scale 10⁻³. The bound is
absolute. Dividing by an
original positive σ_k gives a relative bound δ/σ_k; dividing by zero is
undefined. Perturbation theory makes conditioning visible rather than
eliminating it.

### Step by step: the perturbation inequality (Weyl's inequality for singular values)

#### Idea 1: what a perturbation is, on numbers

**Say it aloud.** Read `B = A + E` as "B equals A plus E". By meaning: "B is the matrix we hold, A is the matrix we meant, and E is the error between them". Read `δ = ‖E‖₂` as "delta equals the operator two-norm of E": the largest length that the error matrix can give to a unit input. `E` is called the **perturbation** and `δ` its size.

**How to think about it.**

1. *What kind of object is `E`?* A matrix of the same shape as `A`. Entry by entry, `E = B − A`.
2. *Where do perturbations come from?* Rounding when numbers are stored (lesson 063). Measurement error in data. Quantization of model weights to fewer bits. A training update `ΔW` added to a weight `W`. In each case two matrices of one shape differ by a third.
3. *What does "small" mean?* It must be measured by a norm, and this lesson uses the operator norm. "Small" is always relative to the question: a `δ` of 0.1 is small next to a singular value of 6.7 and large next to one of 0.001.
4. *What is it not saying?* `‖E‖₂ ≤ δ` does not say every entry of `E` is at most `δ` in any useful sense for the reverse direction: entries of size `η` can combine into an operator norm as large as `√(mn)·η` (shown in a later section). It also says nothing about probability. It is a worst-case size.

**By hand, every step.** Let `A = [[3, 0], [4, 5]]` as before, and let one entry be wrong by 0.1: `E = [[0, 0.1], [0, 0]]`.

1. `A + E = [[3 + 0, 0 + 0.1], [4 + 0, 5 + 0]] = [[3, 0.1], [4, 5]]`. (Matrix addition is entry by entry.)
2. The operator norm of `E`. Its columns are `(0, 0)` and `(0.1, 0)`. The Gram matrix `EᵀE` is `[[0, 0], [0, 0.01]]`. Its eigenvalues are 0.01 and 0. So the singular values of `E` are `√0.01 = 0.1` and 0, and `δ = ‖E‖₂ = 0.1`.
3. The singular values of `A + E`. Columns: `(3, 4)` and `(0.1, 5)`.
4. Column 1 with itself: `9 + 16 = 25`.
5. Column 1 with column 2: `3·0.1 + 4·5 = 0.3 + 20 = 20.3`.
6. Column 2 with itself: `0.1² + 5² = 0.01 + 25 = 25.01`.
7. Trace: `25 + 25.01 = 50.01`. Determinant: `25·25.01 − 20.3² = 625.25 − 412.09 = 213.16`.
8. Discriminant: `50.01² − 4·213.16 = 2501.0001 − 852.64 = 1648.3601`. Its square root is `40.6000012…` (because `40.6² = 1648.36`).
9. Eigenvalues: `(50.01 + √1648.3601)/2 ≈ 45.3050006` and `(50.01 − √1648.3601)/2 ≈ 4.7049994` (seven decimal places).
10. Square roots: `σ₁(A+E) ≈ 6.730899`, `σ₂(A+E) ≈ 2.169101`.
11. Using the unrounded roots, the shifts are approximately `0.022695` and `0.066967` (six decimal places). Subtracting the displayed rounded scales gives the same printed six-place results here.
12. Compare with `δ = 0.1`: both shifts are smaller than 0.1.

Check by a different route: the determinant. `det(A + E) = 3·5 − 0.1·4 = 14.6`, and `σ₁·σ₂ = |det(A + E)| = 14.6`; the rounded product `6.730899·2.169101 ≈ 14.6000`. The check agrees.

Notice what happened: `σ₁` went up and `σ₂` went down, by different amounts, and neither by the full 0.1.

**In Python, line by line.** Plain Python again. The function illustrates the hand method on this example: Gram matrix, trace, determinant, quadratic formula, square roots. It is not a reliable general numerical SVD. Forming the Gram matrix and subtracting nearly equal numbers can erase a small singular value. On `diag(1, 10⁻¹⁰)`, the exact Gram eigenvalues are 1 and `10⁻²⁰`, but the function returns `(1.0, 0.0)`: `1 + 10⁻²⁰` rounds to 1 and the small root becomes `(1 − 1)/2 = 0`. Use a numerical SVD for experiments, and a separately justified error bound for certificates.

<!-- run:069-05 -->
```python
import math

def singular_values_2x2(M):
    """Illustrate the Gram formula; cancellation can erase small singular values."""
    g11 = M[0][0] ** 2 + M[1][0] ** 2              # column 1 dotted with column 1
    g22 = M[0][1] ** 2 + M[1][1] ** 2              # column 2 dotted with column 2
    g12 = M[0][0] * M[0][1] + M[1][0] * M[1][1]    # column 1 dotted with column 2
    trace = g11 + g22
    det = g11 * g22 - g12 * g12
    root = math.sqrt(trace * trace - 4 * det)
    return math.sqrt((trace + root) / 2), math.sqrt((trace - root) / 2)

A = [[3.0, 0.0], [4.0, 5.0]]          # the matrix we meant to have
E = [[0.0, 0.1], [0.0, 0.0]]          # the error: one entry is off by 0.1
B = [[A[i][j] + E[i][j] for j in range(2)] for i in range(2)]     # what we actually hold

print("A     =", A)
print("E     =", E)
print("A + E =", B)
sA = singular_values_2x2(A)
sB = singular_values_2x2(B)
sE = singular_values_2x2(E)
print(f"singular values of A:     {sA[0]:.6f}  {sA[1]:.6f}")
print(f"singular values of A + E: {sB[0]:.6f}  {sB[1]:.6f}")
print(f"operator norm of E (its largest singular value): {sE[0]:.6f}")
for k in range(2):
    shift = abs(sB[k] - sA[k])
    print(f"k = {k + 1}: shift = {shift:.6f}   bound = {sE[0]:.6f}   shift <= bound: {shift <= sE[0]}")
```
<!-- out:069-05 -->
```text
A     = [[3.0, 0.0], [4.0, 5.0]]
E     = [[0.0, 0.1], [0.0, 0.0]]
A + E = [[3.0, 0.1], [4.0, 5.0]]
singular values of A:     6.708204  2.236068
singular values of A + E: 6.730899  2.169101
operator norm of E (its largest singular value): 0.100000
k = 1: shift = 0.022695   bound = 0.100000   shift <= bound: True
k = 2: shift = 0.066967   bound = 0.100000   shift <= bound: True
```

- `def singular_values_2x2(M)`: takes a list of two rows. `g11`, `g22`, `g12` are the three different entries of the Gram matrix.
- `root = math.sqrt(trace * trace - 4 * det)`: the square root of the discriminant.
- `return math.sqrt((trace + root) / 2), math.sqrt((trace - root) / 2)`: a pair, largest first.
- `B = [[A[i][j] + E[i][j] for j in range(2)] for i in range(2)]`: entry-by-entry addition. Say: "B i j is A i j plus E i j".
- `sE[0]` is the largest singular value of `E`, its operator norm, 0.1.
- The loop prints, for `k = 1` and `k = 2`, the shift and the bound. Both lines end in `True`.

#### Idea 2: the inequality itself

**Say it aloud.** Read

```text
|σ_k(A+E) − σ_k(A)| ≤ ‖E‖₂,     1≤k≤n
```

symbol by symbol: "the absolute value of sigma k of A plus E, minus sigma k of A, is less than or equal to the operator two-norm of E, for every k from one to n". Each symbol:

- `A`: the original matrix, `m` rows and `n` columns, real entries.
- `E`: the perturbation, same shape.
- `A+E`: the perturbed matrix.
- `σ_k(·)`: the `k`-th singular value of the matrix in the brackets, counted from the largest (`k = 1`), with zeros appended when `n > m` so that there are `n` of them.
- `| · |`: absolute value, the size of the difference without its sign.
- `‖E‖₂`: the operator two-norm of `E`, its largest singular value.
- `1≤k≤n`: the statement is made once for each index; the same right-hand side serves all of them.

Read it by meaning: "no singular value can move by more than the size of the perturbation". Or: "each sorted singular value is a function of the matrix that changes at most as fast as the matrix does". This is what **Lipschitz with constant one** means.

How not to say it: not "the singular values change by `‖E‖₂`" (that is an upper limit, usually not reached); not "small relative change" (the bound is absolute; see the mistake below); not "the singular vectors change by at most `‖E‖₂`" (the inequality says nothing about vectors).

The name: the original text calls it "a singular-value Weyl inequality". Terence Tao's lecture notes on eigenvalue inequalities list "the Weyl inequalities" for eigenvalues of sums of symmetric matrices and set the singular-value forms, including `|σ_i(A+B) − σ_i(A)| ≤ ‖B‖_op`, as an exercise (Sources, item 1).

**How to think about it.**

1. *What kind of statement is it?* A theorem with hypotheses: real matrices of the same finite shape; singular values sorted; operator norm on the right.
2. *What is fixed and what varies?* `A` is fixed. `E` may be any matrix of that shape. The statement holds for all of them: it is a worst-case guarantee.
3. *Is it tight?* Yes, in the sense that equality can occur, so no smaller right-hand side would be true for all `E`. The original text's example is `A = diag(5, 2)`, `E = diag(0, −0.1)`: `‖E‖₂ = 0.1` and the second value goes from 2 to 1.9.
4. *What would break it?* Comparing unsorted lists; using a "norm" that can be smaller than the operator norm, such as the largest entry of `E` in absolute value.
5. *What is it not saying?* Nothing about relative change, nothing about vectors, nothing about which direction each value moves.

**By hand, every step.** The proof, slowed down. To show: for each `k`, `σ_k(B) ≤ σ_k(A) + δ` and `σ_k(A) ≤ σ_k(B) + δ`, where `B = A + E` and `δ = ‖E‖₂`. Allowed: formula (1) for any matrix; the triangle inequality for vector lengths (lesson 022); the defining property of the operator norm.

1. Take any unit vector `x`. Then `Bx = (A + E)x = Ax + Ex`. (Definition of `B`; distributive law for matrix times vector.)
2. `‖Bx‖ = ‖Ax + Ex‖ ≤ ‖Ax‖ + ‖Ex‖`. (Triangle inequality: the length of a sum is at most the sum of the lengths.)
3. `‖Ex‖ ≤ ‖E‖₂·‖x‖ = δ·1 = δ`. (Operator norm property; `x` has length 1. **This is where the operator norm is used.**)
4. Steps 2 and 3 together: `‖Bx‖ ≤ ‖Ax‖ + δ`, for every unit `x`.
5. Fix a subspace `S`. Let `x*` be a unit vector of `S` at which `‖Bx‖` is largest. (It exists: attainment on a sphere.) Then `max_S ‖Bx‖ = ‖Bx*‖ ≤ ‖Ax*‖ + δ ≤ max_S ‖Ax‖ + δ`. (Step 4 at `x*`; then a maximum is at least any one value.)
6. Choose `S` to be the tail subspace of `A` for index `k`: `S = V_tail(A)`, of dimension `n − k + 1`, where `max_S ‖Ax‖ = σ_k(A)`. (Idea 2 and Part B of the min–max proof.) Step 5 gives `max_S ‖Bx‖ ≤ σ_k(A) + δ` for this `S`.
7. Formula (1) applied to `B`: `σ_k(B)` is the minimum of `max_S ‖Bx‖` over all `S` of dimension `n − k + 1`. A minimum is at most the value at any one allowed `S`, in particular the `S` of step 6. So `σ_k(B) ≤ σ_k(A) + δ`. (**This is where the sorted index `k` is used**: the same dimension `n − k + 1` on both sides.)
8. Now swap the roles. `A = B + (−E)`, and `‖−E‖₂ = ‖E‖₂ = δ` because `‖(−E)x‖ = ‖Ex‖`. Steps 1 to 7 with `A` and `B` exchanged give `σ_k(A) ≤ σ_k(B) + δ`.
9. Step 7 says `σ_k(B) − σ_k(A) ≤ δ`. Step 8 says `σ_k(A) − σ_k(B) ≤ δ`, that is `σ_k(B) − σ_k(A) ≥ −δ`. A number between `−δ` and `δ` has absolute value at most `δ`. So `|σ_k(B) − σ_k(A)| ≤ δ`.

Notice what the proof never did: it never compared a singular vector of `A` with a singular vector of `B`. The subspace `V_tail(A)` was used as a test subspace for `B`, where it need not be special at all.

The numbers of Idea 1 fit: with `δ = 0.1`, `σ₁` moved by 0.022695 and `σ₂` by 0.066967.

**In Python, line by line.** Now NumPy, on 20000 random cases with shapes from 2-by-2 to 6-by-6 and perturbation sizes spread over six powers of ten. Then one perturbation built to reach the bound.

<!-- run:069-06 -->
```python
import numpy as np

rng = np.random.default_rng(69)
trials = 20000
worst_ratio = 0.0
violations = 0
for _ in range(trials):
    m = int(rng.integers(2, 7))                   # rows: 2 to 6
    n = int(rng.integers(2, 7))                   # columns: 2 to 6
    A = rng.normal(size=(m, n))
    E = rng.normal(size=(m, n)) * 10.0 ** rng.uniform(-6, 0)    # errors of very different sizes
    sA = np.linalg.svd(A, compute_uv=False)       # sorted, largest first
    sB = np.linalg.svd(A + E, compute_uv=False)
    bound = np.linalg.norm(E, 2)                  # operator two-norm of E
    shift = np.max(np.abs(sB - sA))               # the largest shift over all k
    worst_ratio = max(worst_ratio, shift / bound)
    if shift > bound:
        violations += 1

print("random cases tried:", trials)
print(f"largest observed shift / bound: {worst_ratio:.6f}")
print("cases where a shift exceeded the bound:", violations)

# A perturbation built to reach the bound: push against the second singular direction.
A = np.array([[3.0, 0.0], [4.0, 5.0]])
U, s, Vt = np.linalg.svd(A)
delta = 0.1
E = -delta * np.outer(U[:, 1], Vt[1, :])          # -delta * u_2 v_2^T
s_new = np.linalg.svd(A + E, compute_uv=False)
print(f"aligned case: norm of E = {np.linalg.norm(E, 2):.6f}, "
      f"sigma_2 moved from {s[1]:.6f} to {s_new[1]:.6f}, shift = {s[1] - s_new[1]:.6f}")
```
<!-- out:069-06 -->
```text
random cases tried: 20000
largest observed shift / bound: 0.999990
cases where a shift exceeded the bound: 0
aligned case: norm of E = 0.100000, sigma_2 moved from 2.236068 to 2.136068, shift = 0.100000
```

- `m = int(rng.integers(2, 7))`: a random whole number from 2 to 6 (the upper end 7 is excluded).
- `A = rng.normal(size=(m, n))`: a random matrix with entries from the standard normal distribution.
- `E = rng.normal(size=(m, n)) * 10.0 ** rng.uniform(-6, 0)`: a random matrix scaled by a random power of ten between `10⁻⁶` and `10⁰`.
- `sA = np.linalg.svd(A, compute_uv=False)`: singular values of `A`, sorted largest first (the NumPy documentation states the descending order).
- `bound = np.linalg.norm(E, 2)`: with the second argument `2`, `np.linalg.norm` of a matrix returns the operator two-norm.
- `shift = np.max(np.abs(sB - sA))`: subtract the two sorted lists position by position, take absolute values, keep the largest. This is the worst `k`.
- Output: 0 violations in 20000 cases; the largest ratio was `0.999990`, below 1.
- The aligned case: `U, s, Vt = np.linalg.svd(A)` returns the full factorization; `U[:, 1]` is the second left singular vector `u₂`, `Vt[1, :]` the second right singular vector `v₂`. `np.outer(u, v)` is the matrix `u vᵀ`. In exact arithmetic, `(u₂v₂ᵀ)v₂ = u₂(v₂ᵀv₂) = u₂`, while `(u₂v₂ᵀ)v_j = 0` for `j ≠ 2`, because right singular vectors are orthonormal. Thus `E = −δ·u₂v₂ᵀ` changes only the second SVD coefficient. Here `δ = 0.1 < √5`, so that coefficient stays nonnegative and second in order: the exact shift equals the bound. The computed endpoints print as `2.236068` and `2.136068`; those decimals are rounded.

**Picture.** Look first at the left panel. Each dot is one random pair `(A, E)`. The horizontal axis is the size of the perturbation, `‖E‖₂`; the vertical axis is the largest shift of any singular value; both axes are logarithmic, so equal distances mean equal factors. The dashed line is "shift equals `‖E‖₂`". The shaded region above it is where the theorem forbids a dot to be. No dot is there. Then look at the right panel: the same 20000 cases, as a histogram of shift divided by `‖E‖₂`. It stops at the dashed line at 1. Conclude two things: the bound is never broken, and for random perturbations the typical shift is well under the bound (four fifths of these cases have a ratio between 0.22 and 0.70). A bound that is reached only by specially aligned perturbations is still the right bound when you need a guarantee.

![Left: a log-log scatter of 20000 points, largest singular-value shift against the operator norm of the perturbation, all on or below the dashed line where the two are equal. Right: a histogram of their ratio, ending at 1](../../figures/069_weyl_scatter.png)

**Moving picture.** [Singular values and the uncertainty budget](../../viz/pages/069_singular_values_and_the_budget.html) The matrix with rows (3, 0) and (4, 5) turns the unit circle into an ellipse; changing its upper-right entry by 0.1 moves both singular values within the perturbation bound. The lesson’s diagonal example diag(3, 1) then shows distance 1 to rank one and the strict budget count. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, sliders for perturbation size, its two directions and the uncertainty budget, 2 questions to answer before you look, and a Python program that prints the same numbers. First find the operator norm of E = [[0, 0.1], [0, 0]], then count the singular values of diag(3, 1) strictly above a budget of 1.

**Common mistake.** Reading the bound as relative. The original text gives the numbers: a change of 0.1 is 5 percent of a singular value 2 and one hundred times a singular value `10⁻³`. Run the first case of Idea 1 again in your head with `A = diag(5, 0.001)` and `E = diag(0, −0.001)`: `‖E‖₂ = 0.001`, tiny next to 5, and it moves `σ₂` from 0.001 to 0, a 100 percent change that turns a rank-2 matrix into a rank-1 matrix. To notice the mistake, always compare `δ` with the particular `σ_k` you care about, not with `σ₁`.

**Common mistake.** Expecting the singular vectors to be as stable as the values. They are not, when two values are close:

<!-- run:069-07 -->
```python
import numpy as np

A = np.diag([1.0, 1.000001])                 # two singular values that almost tie
E = 1e-6 * np.array([[0.0, 1.0], [1.0, 0.0]])  # a perturbation of operator norm 1e-6

U_A, s_A, Vt_A = np.linalg.svd(A)
U_B, s_B, Vt_B = np.linalg.svd(A + E)

print("singular values of A:    ", np.round(s_A, 9))
print("singular values of A + E:", np.round(s_B, 9))
print(f"largest value shift: {np.max(np.abs(s_B - s_A)):.3e}   norm of E: {np.linalg.norm(E, 2):.3e}")

v_A = Vt_A[0]                                # first right singular vector of A
v_B = Vt_B[0]                                # first right singular vector of A + E
cosine = abs(float(v_A @ v_B))
angle = np.degrees(np.arccos(min(1.0, cosine)))
print("first right singular vector of A:    ", np.round(np.abs(v_A), 4))
print("first right singular vector of A + E:", np.round(np.abs(v_B), 4))
print(f"angle between them: {angle:.1f} degrees")
```
<!-- out:069-07 -->
```text
singular values of A:     [1.000001 1.      ]
singular values of A + E: [1.00000162 0.99999938]
largest value shift: 6.180e-07   norm of E: 1.000e-06
first right singular vector of A:     [0. 1.]
first right singular vector of A + E: [0.5257 0.8507]
angle between them: 31.7 degrees
```

The dot product of unit vectors is the cosine of their angle. A singular vector can be replaced by its negative without changing its line. Taking `abs(v_A @ v_B)` removes this arbitrary sign and gives the cosine of the smaller angle between the two lines, from 0 to 90 degrees. `arccos` recovers that angle in radians; `np.degrees` converts it to degrees. The `min(1.0, cosine)` clips a possible rounding overshoot above 1 before `arccos`. A small gap makes a direction sensitive; it does not make a distinct direction nonunique.

The values moved by `6.18e-07`, inside the bound `1e-06`. The first right singular vector moved from `(0, 1)` to `(0.5257, 0.8507)`, an angle of 31.7 degrees, caused by a perturbation of size one millionth. The reason: `A` was within `10⁻⁶` of a matrix with a tie (`diag(1, 1)`), and at a tie every direction is a singular direction, so a tiny push chooses among them freely. The original text says this in one clause: singular vectors "need not be similarly stable near ties". The repair is to compare subspaces or reconstructions, not individual vectors.

**Common mistake.** Treating a floating-point comparison as the theorem. The inequality is exact for real numbers. A computed check carries rounding. The smallest case shows it: a 1-by-1 matrix `[a]` has the single singular value `|a|`, and the theorem reads `||a + e| − |a|| ≤ |e|`.

<!-- run:069-08 -->
```python
a = 0.1          # a 1-by-1 "matrix": its only singular value is |a|
e = 0.2          # a 1-by-1 perturbation: its operator norm is |e|

shift = abs(abs(a + e) - abs(a))
bound = abs(e)
print("a + e   =", repr(a + e))
print("shift   =", repr(shift))
print("bound   =", repr(bound))
print("shift <= bound:", shift <= bound)
print("shift - bound =", shift - bound)

from fractions import Fraction
exact_shift = abs(abs(Fraction(1, 10) + Fraction(2, 10)) - abs(Fraction(1, 10)))
print("with exact fractions: shift =", exact_shift, "  shift <= bound:", exact_shift <= Fraction(2, 10))
```
<!-- out:069-08 -->
```text
a + e   = 0.30000000000000004
shift   = 0.20000000000000004
bound   = 0.2
shift <= bound: False
shift - bound = 2.7755575615628914e-17
with exact fractions: shift = 1/5   shift <= bound: True
```

In binary floating point `0.1 + 0.2` is stored as `0.30000000000000004` (lesson 063), so the computed shift is `2.8e-17` above the bound and the comparison prints `False`. With exact fractions the shift is `1/5` and the comparison is `True`. The theorem is not violated; the check is. This is why the original text introduces a separate symbol `γ` for the error of the computed singular values. When the 20000-case experiment above was run with shapes down to 1-by-1, 258 cases showed a computed shift above the computed bound; every one of them was a 1-by-1 matrix, and the largest excess was `2.0e-16`. With shapes from 2-by-2 up, none did.

**Why a researcher cares.** Every time a weight matrix is changed, this inequality limits what can happen to its spectrum. Quantization is the cleanest case: [Chapter 17, section 17.11](../../../tutorial/17_linear_algebra_deeper.md) describes rounding a frozen weight `W₀` as adding "a dense error matrix `E` with small spectral norm". Weyl's inequality turns that sentence into a guarantee: every singular value of the quantized weight is within `‖E‖₂` of the original, so the top stretch changes by at most that absolute amount. The condition number can still become infinite: `diag(5, 0.001)` has condition number 5000, but adding `diag(0, −0.001)` makes it singular. For a square matrix, if `σ_min(W₀) > δ = ‖E‖₂`, the denominator stays positive and `κ₂(W₀ + E) ≤ (σ₁(W₀) + δ)/(σ_min(W₀) − δ)`. Useful relative control requires the budget to be small compared with the smallest singular value. A fine-tuning update is the other case: `W₀ + ΔW` has singular values within `‖ΔW‖₂` of those of `W₀` (the investigation at the end of this lesson measures it). What goes wrong when this is misunderstood: a researcher sees that a small update "rotated the top singular vectors" and concludes that the layer changed a great deal, when the vectors were only close to a tie; or reports a relative change in a tiny singular value as if it were large evidence.

## Prove the operator-norm distance to low rank

Fix an integer r with 0≤r<p=min(m,n). Let C have rank at most r. By
rank-nullity, dim ker(C)≥n−r. The space
T=span(v₁,...,v_(r+1)) has dimension r+1, so its intersection with
ker(C) is nonzero. Choose a unit x in that intersection. Then Cx=0 and
‖Ax‖≥σ_(r+1), giving

```text
‖A−C‖₂ ≥ ‖(A−C)x‖₂ = ‖Ax‖₂ ≥ σ_(r+1)(A).
```

Truncate the SVD to the first r positive terms, calling the result A_r.
For any unit x=Σ_i c_i v_i,

```text
‖(A−A_r)x‖² = Σ_(i>r) σ_i² c_i² ≤ σ_(r+1)².
```

Equality is attained at v_(r+1) when that scale is positive; when it is
zero the entire residual map is zero. Thus

```text
min_(rank C ≤ r) ‖A−C‖₂ = σ_(r+1)(A).                   (4)
```

For r=0 this says the distance to the sole zero map is ‖A‖₂=σ₁.
For r≥p the distance is zero, since A itself has rank at most p. If r is
at least rank(A), A_r=A. The proof constructs an attaining minimizer;
it does not claim uniqueness when scales tie. Lesson 028's corresponding
Frobenius distance is √Σ_(i>r)σ_i². Changing the norm changes the error
objective, so those two formulas should not be interchanged.

### Step by step: the distance to the nearest matrix of lower rank

**Say it aloud.** Read

```text
min_(rank C ≤ r) ‖A−C‖₂ = σ_(r+1)(A)
```

symbol by symbol as "the minimum, over all matrices C of rank at most r, of the operator two-norm of A minus C, equals sigma r plus one of A". By meaning: "the closest you can get to A with a matrix of rank at most r is at distance σ_(r+1), the first singular value you had to give up". Read `A_r` as "A sub r", the **truncated SVD**: keep the first `r` terms `σ_i u_i v_iᵀ` of the singular value decomposition and drop the rest. Read `ker(C)` as "the kernel of C" or "the nullspace of C": the inputs that `C` sends to zero.

How not to say it: not "the distance to rank r" (the set is "rank at most r"; a matrix of smaller rank also counts); not "the error is the sum of the dropped singular values" (in the operator norm it is the largest dropped one; in the Frobenius norm it is the square root of the sum of their squares, as the last sentences of the section warn).

**How to think about it.**

1. *What kind of object is each side?* Left: the answer to an optimization over infinitely many matrices `C`. Right: one singular value of `A`.
2. *What is `r`?* A whole number chosen by you, `0 ≤ r < p = min(m, n)`. `r = 0` allows only the zero matrix.
3. *Why is this in a lesson about perturbations?* Because `A − C` is a perturbation. The formula answers: "how large a perturbation is needed to push `A` down to rank `r`?" Answer: exactly `σ_(r+1)(A)`. A small trailing singular value means a low-rank matrix is close by.
4. *What are the two halves of the proof?* "No `C` does better than `σ_(r+1)`" (a lower bound for every `C`) and "the truncation `A_r` achieves `σ_(r+1)`" (one `C` reaches it). The same two-part pattern as the min–max proof.
5. *What is it not saying?* The minimizer is not claimed to be unique.

**By hand, every step.** Take `A = diag(3, 1)`, so `σ₁ = 3`, `σ₂ = 1`, and `r = 1`. The claim: every matrix of rank at most 1 is at operator distance at least 1 from `A`, and some matrix is at distance exactly 1.

*The truncation reaches 1.*

1. `A_1` keeps the first term only: `A_1 = diag(3, 0)`. Its rank is 1.
2. `A − A_1 = diag(0, 1)`.
3. The singular values of `diag(0, 1)` are 1 and 0, so `‖A − A_1‖₂ = 1 = σ₂`.

*Another rank-one candidate does worse.* Try `C = [[3, 1], [0, 0]]`. Its second row is zero, so its rank is 1.

4. `A − C = [[3 − 3, 0 − 1], [0 − 0, 1 − 0]] = [[0, −1], [0, 1]]`.
5. Its columns are `(0, 0)` and `(−1, 1)`. Gram matrix: `[[0, 0], [0, 2]]`. Largest eigenvalue 2. So `‖A − C‖₂ = √2 ≈ 1.4142`, which is more than 1.

*Why no candidate can beat 1: the proof's test vector, for this `C`.*

6. `ker(C)`: `Cx = (3x₁ + x₂, 0)`, which is zero when `x₂ = −3x₁`. A unit vector in the kernel is `x = (1, −3)/√10`. (Rank-nullity, lesson 025: rank 1 with 2 columns leaves a kernel of dimension `2 − 1 = 1`.)
7. `T = span(v₁, v₂)` has dimension `r + 1 = 2`, which here is all of `ℝ²`, so `x` is in `T`. (In general `dim ker(C) + dim T ≥ (n − r) + (r + 1) = n + 1 > n` forces a common unit vector.)
8. `Ax = (3·1, 1·(−3))/√10 = (3, −3)/√10`. Its length is `√18/√10 = √1.8 ≈ 1.3416`.
9. `1.3416 ≥ σ₂ = 1`: every unit vector of `T` is stretched by at least `σ_(r+1)`. (Idea 2 of the min–max part, with `k = r + 1`.)
10. Because `Cx = 0`: `(A − C)x = Ax − Cx = Ax`. So `‖(A − C)x‖ = √1.8 ≈ 1.3416`.
11. `‖A − C‖₂ ≥ ‖(A − C)x‖ = √1.8 ≥ 1`. (The operator norm is at least the stretch of any one unit vector.)

Check against step 5: the true norm `√2` is at least `√1.8`; their four-decimal approximations are `1.4142` and `1.3416`. The proof does not find the norm; it finds one input that the candidate `C` kills and `A` does not, and that is enough.

**In Python, line by line.** A 3-by-3 matrix that is not diagonal. The snippet builds each truncation `A_r` from NumPy's SVD, measures its distance from `A`, and then tries 20000 rounded rank-one candidates to see whether any beats the truncation.

For a fixed nonzero matrix `C`, the scalar in the random search minimizes the **Frobenius** error. Expand the sum of squared entry errors:

`‖A − αC‖_F² = Σ_ij (A_ij − αC_ij)² = ‖A‖_F² − 2α Σ_ij A_ij C_ij + α² Σ_ij C_ij²`.

The coefficient of `α²` is positive when `C ≠ 0`. Complete the square: the minimum occurs at `α = (Σ_ij A_ij C_ij)/(Σ_ij C_ij²)`. This does not minimize the operator norm used to score the resulting candidate. The rounded outer products are numerical illustrations of rank-one candidates, not exact rank certificates.

<!-- run:069-09 -->
```python
import numpy as np

A = np.array([[4.0, 0.0, 2.0],
              [1.0, 3.0, 0.0],
              [0.0, 1.0, 1.0]])
U, s, Vt = np.linalg.svd(A)
print("singular values of A:", np.round(s, 6))

for r in [0, 1, 2, 3]:
    A_r = (U[:, :r] * s[:r]) @ Vt[:r, :]          # keep the first r terms of the SVD
    distance = np.linalg.norm(A - A_r, 2)         # operator two-norm of what was dropped
    next_sigma = s[r] if r < 3 else 0.0
    print(f"r = {r}: numerical rank of A_r = {np.linalg.matrix_rank(A_r)}, "
          f"||A - A_r||_2 = {distance:.6f}, sigma_(r+1) = {next_sigma:.6f}")

rng = np.random.default_rng(1)
best = np.inf
for _ in range(20000):                            # 20000 rounded approximations to rank-at-most-1 matrices
    u = rng.normal(size=3)
    v = rng.normal(size=3)
    C = np.outer(u, v)                            # exact outer product has rank at most one; storage rounds
    C = C * (np.sum(A * C) / np.sum(C * C))       # best scalar multiple in Frobenius norm, not operator norm
    best = min(best, np.linalg.norm(A - C, 2))
print(f"closest of 20000 rounded rank-one candidates: distance {best:.6f}  (sigma_2 = {s[1]:.6f})")
```
<!-- out:069-09 -->
```text
singular values of A: [4.672166 3.03221  0.988213]
r = 0: numerical rank of A_r = 0, ||A - A_r||_2 = 4.672166, sigma_(r+1) = 4.672166
r = 1: numerical rank of A_r = 1, ||A - A_r||_2 = 3.032210, sigma_(r+1) = 3.032210
r = 2: numerical rank of A_r = 2, ||A - A_r||_2 = 0.988213, sigma_(r+1) = 0.988213
r = 3: numerical rank of A_r = 3, ||A - A_r||_2 = 0.000000, sigma_(r+1) = 0.000000
closest of 20000 rounded rank-one candidates: distance 3.033185  (sigma_2 = 3.032210)
```

- `U, s, Vt = np.linalg.svd(A)`: `U` holds the left singular vectors as columns, `s` the singular values, `Vt` the right singular vectors as rows. `U @ np.diag(s) @ Vt` reconstructs `A` up to floating-point error.
- `A_r = (U[:, :r] * s[:r]) @ Vt[:r, :]`: `U[:, :r]` is the first `r` columns; multiplying by `s[:r]` scales column `i` by `σ_i` (NumPy broadcasting, lesson 062); `Vt[:r, :]` is the first `r` rows. The product is `Σ_(i≤r) σ_i u_i v_iᵀ`. Say: "A r is U's first r columns, scaled by the first r singular values, times the first r rows of V transpose".
- `distance = np.linalg.norm(A - A_r, 2)`: the operator norm of what was dropped.
- The four printed rows: the distance column agrees with the `sigma_(r+1)` column to six decimal places in every row, including `r = 0` (distance to the zero matrix is `σ₁`) and `r = 3` (distance printing as zero, since `A_3` reconstructs `A` up to rounding).
- In the loop, `C = np.outer(u, v)` is a rounded approximation to a random rank-one matrix. The next line rescales it by the best single multiple (the multiple that minimizes the Frobenius distance, a fair head start). The best of 20000 reaches `3.033185`; the truncation's `3.032210` is still lower. Random search gets close and never passes `σ₂`.

**Common mistake.** Swapping the two norms. For singular values 3, 1, 0.2 and `r = 1` the operator-norm distance is `σ₂ = 1` and the Frobenius-norm distance is `√(1² + 0.2²) = √1.04 ≈ 1.0198` (the original text's exercise 9). The same truncation is optimal in both norms, but the reported error differs, and a perturbation budget stated in one norm cannot be compared with a distance computed in the other without the inequality `‖E‖₂ ≤ ‖E‖_F`.

**Why a researcher cares.** This formula is the Eckart–Young statement that [Chapter 17, section 17.6](../../../tutorial/17_linear_algebra_deeper.md) uses to ask whether a pretrained weight matrix is compressible: keep the top `r` singular directions and the operator-norm error is `σ_(r+1)`. The chapter's finding for a GPT-2 matrix is that it is "**not** low-rank": keeping 128 of 768 directions leaves a large error. The low-rank adaptation method (LoRA) makes a different bet: Hu and co-authors "hypothesize the updates to the weights also have a low 'intrinsic rank' during adaptation" (Sources, item 4), which is a claim about the spectrum of the change `ΔW`, not of the weight. Formula (4) is how you would test either claim on a real matrix: compute the singular values and read off how far the matrix is from each rank.

## Observed matrix, true matrix, and a declared budget

Write B for an observed or stored matrix and A for an unknown true map.
Suppose the model supplies

```text
‖A−B‖₂ ≤ δ,     δ≥0.                                    (5)
```

Equation (3) puts each true singular value in
[max(0,σ_i(B)−δ), σ_i(B)+δ]. If σ_i(B)>δ, its lower endpoint is positive,
so every allowed A has that nonzero singular value. Therefore

```text
r_δ = #{i : σ_i(B)>δ}   implies   rank(A)≥r_δ.            (6)
```

The strict inequality matters. At σ_i(B)=δ, the corresponding value may
be reduced exactly to zero within budget. Equation (4) additionally shows
that a rank-at-most-r matrix lies within the closed δ-ball around B
exactly when σ_(r+1)(B)≤δ, with the r≥p boundary handled separately.
In fact the minimum achievable exact rank in the uncertainty ball is r_δ:
keep only singular values greater than δ, removing all the others. The
discarded operator norm is at most δ. Conversely (6) forbids a lower rank.

Calling r_δ the **effective rank at scale δ** is a useful summary, provided
the budget model and coordinates are stated. It does not prove rank(A)=r_δ.
For any δ>0, a lower-rank matrix can gain tiny missing singular scales
under an arbitrarily small perturbation. For example diag(1,0) and
diag(1,δ/2) lie within δ of each other but have ranks1 and2. Thus full
possible rank p generally cannot be excluded by a positive-radius norm
ball alone. More generally, complete the SVD bases from 028. For every
missing singular direction among the first p slots, add εu_i v_iᵀ with
0<ε<δ, leaving positive scales unchanged. The added map has operator norm
ε and fills all missing slots, producing a rank-p matrix within budget.
This proves the full possible rank is compatible for any δ>0, even when B
itself has smaller rank. Additional structural constraints, such as a supplied exact
rank-at-most-r model, are separate assumptions. If such a constraint is
combined with r_δ=r, it does imply exact rank r; without it, the conclusion
is only a lower bound and a compatible low-rank approximation.

### Step by step: observed matrix, true matrix, budget, and the count r_δ

#### Idea 1: three objects with three different statuses

**Say it aloud.** Read `‖A−B‖₂ ≤ δ` as "the operator two-norm of A minus B is at most delta". By meaning: "the unknown true matrix A is within distance delta of the matrix B that we hold". The number `δ` is the **budget**: an upper limit on the size of the error that someone has supplied and justified. Read `[max(0,σ_i(B)−δ), σ_i(B)+δ]` as "the closed interval from the larger of zero and sigma i of B minus delta, up to sigma i of B plus delta". Read `r_δ = #{i : σ_i(B)>δ}` as "r sub delta is the number of indices i for which sigma i of B is strictly greater than delta". The sign `#{…}` means "the number of elements of the set".

**How to think about it.**

1. *Which objects are known?* `B` is known: it is stored on the machine. `δ` is known: it is declared. `A` is unknown and stays unknown.
2. *What does the model say?* That `A` lies somewhere in a ball of radius `δ` around `B` (all matrices `A` with `‖A − B‖₂ ≤ δ`). Every conclusion must hold for every matrix in that ball, because any of them could be the true one.
3. *What can be concluded?* By inequality (3) with `E = A − B`: `|σ_i(A) − σ_i(B)| ≤ δ`, so `σ_i(A)` lies between `σ_i(B) − δ` and `σ_i(B) + δ`; and it is never negative, hence the `max(0, …)`.
4. *What is `r_δ`?* A whole number computed from `B` and `δ` alone. It counts the singular values of `B` that stand above the budget.
5. *What is it not saying?* `r_δ` is not "the rank of A". It is a guaranteed minimum for the rank of `A`.

**By hand, every step.** Why `σ_i(B) > δ` forces `σ_i(A) > 0`, and why the inequality must be strict. Use `B = diag(1, 0.001)`.

1. Take `δ = 0.0005`. `σ₁(B) = 1 > 0.0005` and `σ₂(B) = 0.001 > 0.0005`. So `r_δ = 2`.
2. Lower endpoints: `1 − 0.0005 = 0.9995 > 0` and `0.001 − 0.0005 = 0.0005 > 0`. Both true singular values are positive. A 2-by-2 matrix with two positive singular values has rank 2. So every allowed `A` has rank 2.
3. Now take `δ = 0.001`, the boundary. `σ₂(B) = 0.001` is not strictly greater than `δ`. So `r_δ = 1`.
4. Is a rank-1 matrix really allowed? Take `A = diag(1, 0)`. Then `A − B = diag(0, −0.001)`, with operator norm `0.001 ≤ δ`. Yes: it is in the ball, on its boundary.
5. So with `δ = 0.001` the true rank could be 1 (step 4) or 2 (`A = B` itself). The guarantee is "rank at least 1", which is `r_δ`.
6. If the rule were `σ_i(B) ≥ δ` it would count 2 at the boundary and claim "rank at least 2", which step 4 refutes.

The strict sign `>` is forced by the fact that the ball `‖A − B‖₂ ≤ δ` includes its boundary.

#### Idea 2: the minimum compatible rank, and the boundary cases

**Say it aloud.** The section proves two different kinds of statement. "For every allowed A, rank(A) ≥ r_δ" is a **for-all** statement. "There is an allowed A with rank exactly r_δ" is a **there-exists** statement. And a third: "there is an allowed A with the full rank p" (for any `δ > 0`). Say all three; the common error is to merge them into "the rank is r_δ".

**How to think about it.** Go down and up from `B`.

- *Going down.* Delete from `B` every singular value that is at most `δ` (truncate its SVD). What was deleted has operator norm equal to the largest deleted value, which is at most `δ` (formula (4)). So the truncation is inside the ball and has rank exactly `r_δ`. No matrix in the ball has smaller rank, by the guarantee. So `r_δ` is the minimum rank in the ball.
- *Going up.* For any `δ > 0`, add a tiny singular value `ε < δ` in every direction where `B` has a zero one. The result has full rank `p` and is within `ε` of `B`. So full rank is always in the ball too. The original text's example: `diag(1, 0)` and `diag(1, δ/2)` are within `δ` of each other and have ranks 1 and 2.

For `δ > 0`, every integer rank from `r_δ` through `p = min(m,n)` occurs. Here is the missing construction for a chosen rank `q` in that range. Let `s = rank(B)`. If `q ≤ s`, keep the first `q` singular values and delete the rest. Every deleted value is at most `δ`, because `q ≥ r_δ`, so the error is at most `δ`. If `q > s`, keep all `s` positive values and insert `ε`, with `0 < ε < δ`, in exactly `q − s` zero slots of the rectangular SVD. The added map has norm `ε` and the result has rank `q`. Thus a positive-radius ball alone cannot give an upper rank bound smaller than `p`. An independent structural model can. Two boundary cases determine the rank exactly: if `δ = 0`, only `A = B` is allowed; if `r_δ = p`, the lower bound and the dimensional upper bound both equal `p`.

**In Python, line by line.** An experiment where the truth is known. The snippet forms a product through width 3, stores its rounded approximation, adds noise with standard deviation `10⁻⁶` per entry, and then inspects the noisy matrix. The ideal product has rank 3 for these factors. Its stored approximation need not have exact rank 3.

<!-- run:069-10 -->
```python
import numpy as np

rng = np.random.default_rng(5)
left = rng.normal(size=(8, 3))                    # 8 rows, 3 columns
right = rng.normal(size=(3, 6))                   # 3 rows, 6 columns
A_true = left @ right                             # rounded 8-by-6 product; the ideal product has rank 3
noise = 1e-6 * rng.normal(size=(8, 6))            # a small error in every entry
B = A_true + noise                                # the matrix we observe

s = np.linalg.svd(B, compute_uv=False)
print("singular values of the observed matrix B, largest first:")
for i, value in enumerate(s, start=1):
    print(f"  sigma_{i} = {value:.3e}")
print(f"operator norm of the noise: {np.linalg.norm(noise, 2):.3e}")

print("threshold delta    count of sigma_i > delta")
for delta in [1e-9, 1e-7, 1e-5, 1e-3, 1.0, 5.0, 100.0]:
    print(f"  {delta:8.0e}          {int(np.sum(s > delta))}")
print("np.linalg.matrix_rank(B) with its default tolerance:", np.linalg.matrix_rank(B))
print("np.linalg.matrix_rank(A_true):", np.linalg.matrix_rank(A_true))
```
<!-- out:069-10 -->
```text
singular values of the observed matrix B, largest first:
  sigma_1 = 7.467e+00
  sigma_2 = 4.855e+00
  sigma_3 = 3.154e+00
  sigma_4 = 2.551e-06
  sigma_5 = 1.761e-06
  sigma_6 = 4.335e-07
operator norm of the noise: 3.930e-06
threshold delta    count of sigma_i > delta
     1e-09          6
     1e-07          6
     1e-05          3
     1e-03          3
     1e+00          3
     5e+00          1
     1e+02          0
np.linalg.matrix_rank(B) with its default tolerance: 6
np.linalg.matrix_rank(A_true): 3
```

- `left = rng.normal(size=(8, 3))`, `right = rng.normal(size=(3, 6))`, `A_true = left @ right`: the exact product `A_ideal` has rank at most 3. The exact check and shape argument below establish equality for these factors. The name `A_true` denotes its stored approximation, not an exact reference. Exact rational elimination on this stored array gives rank 6; NumPy's default numerical rank is 3.
- `noise = 1e-6 * rng.normal(size=(8, 6))`: a generated error array. The stored sum satisfies `B = A_ideal + F_product + noise + F_add`, where `F_product` and `F_add` are the multiplication and addition errors. If the ideal product is the true map, a certified data budget must bound all three terms.
- `s = np.linalg.svd(B, compute_uv=False)`: numerical estimates of the six singular values of `B`.
- The printed spectrum has a gap: three values between 3 and 8, then three between `4e-07` and `3e-06`. The computed noise norm is about `3.930e-06`. Weyl bounds the last three exact scales of `B` by `‖F_product‖₂ + ‖noise‖₂ + ‖F_add‖₂`, because the ideal product has three zero scales. The noise dominates at the displayed precision here; its measured norm alone is not a certified total budget.
- `int(np.sum(s > delta))`: `s > delta` is an array of `True`/`False`; `np.sum` counts the `True` entries. With computed scales and an arbitrary threshold, this is a numerical count. A certificate also needs justified data and SVD error budgets.
- The table: thresholds `1e-09` and `1e-07` count 6; thresholds from `1e-05` to `1` count 3; `5` counts 1; `100` counts 0. One matrix, four different answers.
- `np.linalg.matrix_rank(B)` prints 6. Its default threshold is about `1.3e-14`, far below the generated noise. It counts all six computed singular values above that rounding-scale threshold.

**By hand, every step.** Why is the ideal product's rank exactly 3? Write `L` and `R` for the two stored factors, treating their binary fractions as exact real numbers.

1. Exact row reduction finds three pivots in each factor, as the next snippet checks. Thus `rank(L) = rank(R) = 3`. A pivot here is a nonzero leading entry after exact elimination, not a singular value above a numerical threshold.
2. `L` has three columns, so it takes inputs in `ℝ³`. Rank-nullity gives `dim ker(L) = 3 − 3 = 0`. Therefore `Lz = 0` forces `z = 0`.
3. `R` has three rows, so its outputs lie in `ℝ³`. Its image has dimension 3 and therefore equals all of `ℝ³`.
4. Every output of `LR` is `L(Rx)`. Step 3 says that `Rx` ranges over all of `ℝ³`, so `image(LR) = L(ℝ³) = image(L)`.
5. The last image has dimension 3. Hence `rank(LR) = 3`. Equivalently, `L` preserves three independent directions: if `Σ_i c_i Lz_i = 0`, then `L(Σ_i c_i z_i) = 0`; step 2 forces `Σ_i c_i z_i = 0`, and independence of the `z_i` forces every `c_i = 0`.

**Say it aloud.** “The right factor reaches every vector in the three-dimensional middle space. The left factor collapses none of its independent directions. Their exact product therefore has rank three.” The inner dimension matters: the product-rank inequality alone gives only an upper bound. Rounding the product into `A_true` is a separate operation.

**In Python, line by line.** SymPy is a library for exact symbolic arithmetic. Here its `Matrix` holds rational entries, so row reduction uses exact fractions. `Fraction(float(x))` preserves the stored binary value of `x`; it does not recover an intended decimal or undo earlier rounding (Sources, items 11–12).

<!-- run:069-24 -->
```python
from fractions import Fraction
import numpy as np
from sympy import Matrix

def exact_matrix(array):
    return Matrix([[Fraction(float(x)) for x in row] for row in array])

rng = np.random.default_rng(5)
left = rng.normal(size=(8, 3))
right = rng.normal(size=(3, 6))
L, R = exact_matrix(left), exact_matrix(right)
for name, factor in [("left", L), ("right", R)]:
    reduced, pivots = factor.rref()
    print(name, "shape:", factor.shape, "pivot columns (0-based):", pivots,
          "exact rank:", len(pivots))
print("exact rank of ideal product:", (L * R).rank())
print("exact rank of stored product:", exact_matrix(left @ right).rank())
print("NumPy default numerical rank of stored product:", np.linalg.matrix_rank(left @ right))
```
<!-- out:069-24 -->
```text
left shape: (8, 3) pivot columns (0-based): (0, 1, 2) exact rank: 3
right shape: (3, 6) pivot columns (0-based): (0, 1, 2) exact rank: 3
exact rank of ideal product: 3
exact rank of stored product: 6
NumPy default numerical rank of stored product: 3
```

- `exact_matrix` converts each entry separately before building a SymPy matrix. The random generator repeats the same factors as snippet 069-10.
- `factor.rref()` returns the reduced row-echelon matrix and its pivot-column indices. `len(pivots)` counts the exact pivots; indices `(0, 1, 2)` mean the first three columns. Say: “row-reduce the factor and count its pivots.”
- `L * R` is matrix multiplication for SymPy matrices. The rank check independently confirms the image argument above.
- `exact_matrix(left @ right)` converts only after NumPy has rounded the product. It has exact rank 6, while `matrix_rank` reports numerical rank 3. Conversion to fractions preserves those rounding errors; it cannot remove them.

**Picture.** Look first at the six blue points: the singular values of the observed matrix, on a logarithmic vertical axis (each gridline is a factor of 1000). Three points sit near the top; three sit in the shaded band at the generated noise scale. The annotation also names arithmetic rounding; the plot does not certify the total error budget. Then look at the horizontal lines, each a different threshold `δ`, each with its own line style, and read its count in the legend. The dashed line at `1e-3` passes through the gap and counts 3. The dash-dotted line at `1e-7` and the NumPy default near `1e-14` pass below every point and count 6. The dotted line at 5 passes through the top group and counts 1. Conclude: the "numerical rank" is not a property of the matrix alone; it is the number of points above a line, and you choose the line. When the spectrum has a wide gap, every threshold inside the gap gives the same answer, and that stability is the evidence worth reporting.

![Six singular values on a logarithmic axis: three near 3 to 8 and three near one millionth, with four horizontal threshold lines at 5, one thousandth, one ten-millionth and NumPy's default near 1e-14, each labelled with the number of values above it](../../figures/069_spectrum_threshold.png)

**Common mistake.** Calling `np.linalg.matrix_rank` on measured or noisy data and reporting the result as "the rank". On the matrix above it returns 6, while the ideal product underlying the data has rank 3. The stored product itself can have additional nonzero singular values from rounding. No error is raised. To notice: print the whole spectrum before trusting any count, and look for the gap. For a numerical summary, use a stated threshold such as `np.linalg.matrix_rank(B, tol=1e-5)` and explain its relation to the noise. For a certified lower rank bound, also justify the total data budget and the error of the computed singular values.

**Why a researcher cares.** [Chapter 17, section 17.3](../../../tutorial/17_linear_algebra_deeper.md) counts the rank of attention matrices with exactly such a rule: the function `numerical_rank` in [code/11_linear_algebra_lora.py](../../../code/11_linear_algebra_lora.py) (line 54) returns the "number of singular values larger than rel_tol * (largest singular value)" with `rel_tol=1e-6`. The chapter reports 64 for one head, where the next singular value is more than six orders of magnitude lower (a wide gap, so the count is stable), and 766 instead of 768 for a 12-head sum, "because two singular values fall below our 10⁻⁶ relative tolerance" (no gap, so the count depends on the line). Those are the two situations of the picture. The same question appears when people measure the dimension of learned representations: Garrido and co-authors note that a hard-threshold rank "is too rigid for practical scenarios" and use a smooth measure instead (Sources, item 6; worked in the practice problems below).

## Work an uncertainty example exactly

Let B=diag(5,1/5,1/1000), δ=1/100. Its scales are 5, 0.2, 0.001.
The intervals for true scales are [4.99, 5.01], [0.19, 0.21], [0, 0.011].
At least two true scales are positive. Dropping the last diagonal gives
C=diag(5,1/5,0), rank 2 and operator discrepancy 0.001≤0.01. B itself
has rank 3 and discrepancy 0. Both ranks are compatible with the budget.
The correct interpretation is “minimum compatible rank 2; true rank at
least 2,” not “true rank equals 2.”

With δ=1/1000, equality still permits dropping the third scale, so the
minimum rank remains 2. With δ=1/2000, the third scale exceeds the budget;
all three directions are certified nonzero. With δ=5, even the zero map
is compatible: ‖B‖₂=5. With δ=0 only A=B is allowed, recovering exact rank 3.

### Step by step: the uncertainty example with every interval computed

**Say it aloud.** Read `B=diag(5,1/5,1/1000), δ=1/100` as "B is the diagonal matrix with entries five, one fifth and one thousandth; delta is one hundredth". Say the conclusion in full: "minimum compatible rank two; true rank at least two". The word **compatible** means "not ruled out by the data and the budget".

**How to think about it.** For each singular value of `B` ask one question: "is it strictly above the budget?" If yes, the true value is certainly positive. If no, the true value might be zero, and it might not be. Then count the "yes" answers.

**By hand, every step.** With `δ = 1/100`:

1. `σ₁(B) = 5`. Lower end: `5 − 1/100 = 500/100 − 1/100 = 499/100 = 4.99`. Upper end: `5 + 1/100 = 501/100 = 5.01`. (Common denominator 100.)
2. `σ₂(B) = 1/5 = 20/100`. Lower end: `20/100 − 1/100 = 19/100 = 0.19`. Upper end: `21/100 = 0.21`.
3. `σ₃(B) = 1/1000`. Subtract: `1/1000 − 1/100 = 1/1000 − 10/1000 = −9/1000`. A singular value cannot be negative, so the lower end is `max(0, −9/1000) = 0`. Upper end: `1/1000 + 10/1000 = 11/1000 = 0.011`.
4. Strict test: `5 > 1/100` yes; `1/5 > 1/100` yes; `1/1000 > 1/100` no. Count: `r_δ = 2`.
5. A rank-2 matrix inside the ball: `C = diag(5, 1/5, 0)`. `B − C = diag(0, 0, 1/1000)`, norm `1/1000 ≤ 1/100`.
6. A rank-3 matrix inside the ball: `B` itself, at distance 0.
7. A rank-1 matrix is not inside: by formula (4) the nearest matrix of rank at most 1 is at distance `σ₂(B) = 1/5`, and `1/5 > 1/100`.

Now move the budget and watch the count:

8. `δ = 1/1000`: the third test is `1/1000 > 1/1000`, false (equal is not greater). `r_δ = 2`.
9. `δ = 1/2000`: `1/1000 = 2/2000 > 1/2000`, true. `r_δ = 3`. The third interval is `[1/2000, 3/2000]`, which excludes zero.
10. `δ = 5`: `5 > 5` false, and the other two are smaller still. `r_δ = 0`. The zero matrix is in the ball because `‖B − 0‖₂ = 5 ≤ 5`.
11. `δ = 0`: every positive value passes. `r_δ = 3`, and the ball contains only `B`.

Check by a different route: the snippet below does the same arithmetic with exact fractions.

**In Python, line by line.** Plain Python with `fractions.Fraction`, so that the boundary case `1/1000` against `1/1000` is decided exactly.

<!-- run:069-11 -->
```python
from fractions import Fraction as F

scales = [F(5), F(1, 5), F(1, 1000)]              # sigma_1, sigma_2, sigma_3 of B = diag(5, 1/5, 1/1000)

def report(budget):
    print(f"budget delta = {budget}")
    count = 0
    for i, s in enumerate(scales, start=1):
        low = max(F(0), s - budget)               # a singular value is never negative
        high = s + budget
        certified = s > budget                    # strict: is the lower endpoint positive?
        count += certified
        print(f"  sigma_{i}(B) = {str(s):>6}: true value in [{low}, {high}]"
              f"  = [{float(low):g}, {float(high):g}]   certified positive: {certified}")
    print(f"  r_delta = {count}: every allowed true matrix has rank at least {count}")

for budget in [F(1, 100), F(1, 1000), F(1, 2000), F(5), F(0)]:
    report(budget)
```
<!-- out:069-11 -->
```text
budget delta = 1/100
  sigma_1(B) =      5: true value in [499/100, 501/100]  = [4.99, 5.01]   certified positive: True
  sigma_2(B) =    1/5: true value in [19/100, 21/100]  = [0.19, 0.21]   certified positive: True
  sigma_3(B) = 1/1000: true value in [0, 11/1000]  = [0, 0.011]   certified positive: False
  r_delta = 2: every allowed true matrix has rank at least 2
budget delta = 1/1000
  sigma_1(B) =      5: true value in [4999/1000, 5001/1000]  = [4.999, 5.001]   certified positive: True
  sigma_2(B) =    1/5: true value in [199/1000, 201/1000]  = [0.199, 0.201]   certified positive: True
  sigma_3(B) = 1/1000: true value in [0, 1/500]  = [0, 0.002]   certified positive: False
  r_delta = 2: every allowed true matrix has rank at least 2
budget delta = 1/2000
  sigma_1(B) =      5: true value in [9999/2000, 10001/2000]  = [4.9995, 5.0005]   certified positive: True
  sigma_2(B) =    1/5: true value in [399/2000, 401/2000]  = [0.1995, 0.2005]   certified positive: True
  sigma_3(B) = 1/1000: true value in [1/2000, 3/2000]  = [0.0005, 0.0015]   certified positive: True
  r_delta = 3: every allowed true matrix has rank at least 3
budget delta = 5
  sigma_1(B) =      5: true value in [0, 10]  = [0, 10]   certified positive: False
  sigma_2(B) =    1/5: true value in [0, 26/5]  = [0, 5.2]   certified positive: False
  sigma_3(B) = 1/1000: true value in [0, 5001/1000]  = [0, 5.001]   certified positive: False
  r_delta = 0: every allowed true matrix has rank at least 0
budget delta = 0
  sigma_1(B) =      5: true value in [5, 5]  = [5, 5]   certified positive: True
  sigma_2(B) =    1/5: true value in [1/5, 1/5]  = [0.2, 0.2]   certified positive: True
  sigma_3(B) = 1/1000: true value in [1/1000, 1/1000]  = [0.001, 0.001]   certified positive: True
  r_delta = 3: every allowed true matrix has rank at least 3
```

- `scales = [F(5), F(1, 5), F(1, 1000)]`: the three singular values as exact fractions. `F` is a short name for `Fraction`, set by `from fractions import Fraction as F`.
- `low = max(F(0), s - budget)`: the lower endpoint, never below zero.
- `certified = s > budget`: a `True`/`False` value. Say: "certified is whether s is strictly greater than the budget".
- `count += certified`: Python treats `True` as 1 and `False` as 0 in arithmetic, so this adds one for each certified value.
- The five blocks of output match hand steps 1 to 11. In the `1/1000` block the third value shows `certified positive: False`; in the `1/2000` block it shows `True`.

The same example with explicit candidate matrices, in NumPy:

<!-- run:069-12 -->
```python
import numpy as np

B = np.diag([5.0, 0.2, 0.001])                    # the observed matrix
delta = 0.01                                      # the declared budget

candidates = {
    "A = B (no error at all)":         np.diag([5.0, 0.2, 0.001]),
    "A = diag(5, 0.2, 0) (drop last)": np.diag([5.0, 0.2, 0.0]),
    "A = diag(5, 0.2, 0.011)":         np.diag([5.0, 0.2, 0.011]),
    "A = diag(5, 0, 0) (drop two)":    np.diag([5.0, 0.0, 0.0]),
}
for name, A in candidates.items():
    distance = np.linalg.norm(A - B, 2)
    allowed = distance <= delta * (1 + 1e-12)     # tiny slack: 0.011 - 0.001 is not exactly 0.01 in floats
    print(f"{name:34s} ||A - B||_2 = {distance:.4f}   allowed: {str(allowed):5s}  "
          f"rank(A) = {np.linalg.matrix_rank(A)}")
```
<!-- out:069-12 -->
```text
A = B (no error at all)            ||A - B||_2 = 0.0000   allowed: True   rank(A) = 3
A = diag(5, 0.2, 0) (drop last)    ||A - B||_2 = 0.0010   allowed: True   rank(A) = 2
A = diag(5, 0.2, 0.011)            ||A - B||_2 = 0.0100   allowed: True   rank(A) = 3
A = diag(5, 0, 0) (drop two)       ||A - B||_2 = 0.2000   allowed: False  rank(A) = 1
```

- Each candidate is a possible true matrix `A`. `np.linalg.norm(A - B, 2)` is its distance from the observation.
- Three candidates are allowed, with ranks 3, 2 and 3. The fourth, of rank 1, is at distance `0.2000` and is not allowed.
- The comment on the `allowed` line matters: `0.011 − 0.001` in floating point is not exactly `0.01`, so the comparison is given a relative slack of `10⁻¹²`. Without it, a matrix that sits exactly on the boundary of the ball could be reported as outside. That is the same rounding issue as the 1-by-1 example above; an exact check uses fractions.

**Picture.** Look at the three panels from top to bottom; each has its own horizontal scale, because the three values differ by factors of 25 and 200. In each panel the black dot is the observed singular value and the thick bar is the interval that must contain the true value. In the top two panels the bar stays away from zero: those scales are certified nonzero. In the bottom panel the bar starts at zero (the hatched grey region to the left is impossible because a singular value cannot be negative): this scale could be zero. Conclude: two bars exclude zero, so the true rank is at least 2; the third bar includes zero and also includes positive numbers, so the data cannot decide between rank 2 and rank 3.

![Three interval bars for the singular values 5, 0.2 and 0.001 with budget 0.01: the first two intervals, 4.99 to 5.01 and 0.19 to 0.21, exclude zero; the third, 0 to 0.011, starts at zero](../../figures/069_intervals.png)

**Common mistake.** Writing the conclusion as "the true rank is 2". The data support "at least 2", and both 2 and 3 are compatible. The wrong sentence is easy to produce because the code prints a single number. The repair is in the wording: report "certified lower bound 2 at budget 0.01; minimum compatible rank 2; rank 3 not excluded".

## Where does the budget come from

The theorem is conditional on a justified δ. A physical calibration,
measurement analysis, truncation model, or separately proved algorithmic
backward-error bound might supply one. A probability interval for a random
error needs its own probabilistic assumptions; the norm ball itself is
deterministic. A solver's finite-input validation does not create a bound
on measurement error. Choosing δ=10⁻⁶ because a graph looks convenient
creates a policy summary, not a certified statement about the true map.

If every entry error is bounded by η, then
‖E‖₂≤‖E‖_F≤√(mn)η. To prove the first inequality, for unit x use
Cauchy–Schwarz in each row: (Σ_j e_ij x_j)²≤Σ_j e_ij²; summing rows
gives ‖Ex‖²≤Σ_ij e_ij². The second follows by bounding each of mn
squares by η². This supplies a conservative budget in fixed coordinates.
For a 2-by-3 measurement with every entry error at most 0.001, δ=√6·0.001
is justified. An observed scale 0.01 remains positive because its lower
bound is about 0.0075505. A scale 0.001 is not certified nonzero by that
budget. Being uncertified is not the same as being proved zero.

If computed scales σ̂_i are only known to satisfy
|σ̂_i−σ_i(B)|≤γ, then combine the two errors by the triangle inequality:
|σ̂_i−σ_i(A)|≤γ+δ. Certify positivity only when σ̂_i>γ+δ. A library
SVD output without a proved/validated γ should be called a numerical
estimate. A measured reconstruction residual alone must not be relabeled
as a formal SVD certificate if approximate orthogonality or omitted errors
have not also been accounted for. Deriving full algorithm error guarantees
remains beyond this lesson.

### Step by step: where the budget comes from, and what NumPy's default assumes

#### Idea 1: from a bound on each entry to a bound on the operator norm

**Say it aloud.** Read `‖E‖₂ ≤ ‖E‖_F ≤ √(mn)·η` as "the operator two-norm of E is at most the Frobenius norm of E, which is at most the square root of m times n, times eta". By meaning: "if no entry of the error is larger than eta in size, then the error as a map cannot stretch a unit vector by more than root m n times eta". Here `η` ("eta") is the bound on each entry, `m` the number of rows, `n` the number of columns.

**How to think about it.**

1. *What is given?* A statement about entries: `|e_ij| ≤ η` for every row `i` and column `j`. This is what a measuring instrument or a rounding rule usually provides.
2. *What is needed?* A statement about the whole map: `‖E‖₂ ≤ δ`. The theorem of this lesson speaks only that language.
3. *How large is the gap?* A factor of up to `√(mn)`. For a 2-by-3 matrix that is `√6 ≈ 2.449`. For a 768-by-768 weight matrix it would be 768.
4. *Is the bound reached?* Yes, when all entries have the same size and sign (worked below). For entries with random signs it is usually far from reached.

**By hand, every step.** First inequality, `‖E‖₂ ≤ ‖E‖_F`, for a general `E` and a unit vector `x`.

1. Row `i` of `Ex` is `Σ_j e_ij x_j`, the dot product of row `i` of `E` with `x`.
2. Cauchy–Schwarz (lesson 022): `(Σ_j e_ij x_j)² ≤ (Σ_j e_ij²)·(Σ_j x_j²)`.
3. `Σ_j x_j² = ‖x‖² = 1`. So `(Σ_j e_ij x_j)² ≤ Σ_j e_ij²`.
4. Add over the rows `i`: `‖Ex‖² = Σ_i (row i of Ex)² ≤ Σ_i Σ_j e_ij² = ‖E‖_F²`.
5. Take square roots: `‖Ex‖ ≤ ‖E‖_F` for every unit `x`. The largest such `‖Ex‖` is `‖E‖₂`. So `‖E‖₂ ≤ ‖E‖_F`.

Second inequality, with numbers: `m = 2`, `n = 3`, `η = 0.001`.

6. There are `mn = 6` entries, each with `e_ij² ≤ η² = 0.000001`.
7. `‖E‖_F² ≤ 6·0.000001 = 0.000006`.
8. `‖E‖_F ≤ √0.000006 = √6·0.001 ≈ 0.00244949`.

The bound is reached. Take every entry equal to `0.001` and `x = (1, 1, 1)/√3`:

9. Each row of `Ex` is `0.001·(1 + 1 + 1)/√3 = 0.001·3/√3 = 0.001·√3`.
10. `‖Ex‖ = √(2·(0.001·√3)²) = 0.001·√6 ≈ 0.00244949`. Equal to the bound.

Now use the budget `δ = √6·0.001`:

11. Observed scale `0.01`: lower end `0.01 − √6·0.001 ≈ 0.00755051 > 0` (eight decimal places). Certified nonzero.
12. Observed scale `0.001`: `0.001 − √6·0.001 < 0`, so the lower end is 0. Not certified. Not proved zero either.

**In Python, line by line.**

<!-- run:069-13 -->
```python
import math
import numpy as np

eta = 0.001                                       # every entry of E is at most this large in size
m, n = 2, 3
bound = math.sqrt(m * n) * eta
print(f"entry bound eta = {eta}, shape {m} by {n}, sqrt(m*n)*eta = {bound:.8f}")

worst = np.full((m, n), eta)                      # every entry equal to +eta
print(f"all entries +eta:   operator norm = {np.linalg.norm(worst, 2):.8f}   "
      f"Frobenius norm = {np.linalg.norm(worst, 'fro'):.8f}")

rng = np.random.default_rng(2)
largest_op = 0.0
for _ in range(10000):
    E = rng.uniform(-eta, eta, size=(m, n))       # entries anywhere between -eta and +eta
    op = np.linalg.norm(E, 2)
    fro = np.linalg.norm(E, 'fro')
    assert op <= fro * (1 + 1e-12) and fro <= bound
    largest_op = max(largest_op, op)
print(f"10000 random error matrices: largest operator norm = {largest_op:.8f}  (bound {bound:.8f})")

for observed in [0.01, 0.001]:
    low = max(0.0, observed - bound)
    print(f"observed scale {observed}: lower endpoint {low:.8f}   certified positive: {observed > bound}")
```
<!-- out:069-13 -->
```text
entry bound eta = 0.001, shape 2 by 3, sqrt(m*n)*eta = 0.00244949
all entries +eta:   operator norm = 0.00244949   Frobenius norm = 0.00244949
10000 random error matrices: largest operator norm = 0.00215709  (bound 0.00244949)
observed scale 0.01: lower endpoint 0.00755051   certified positive: True
observed scale 0.001: lower endpoint 0.00000000   certified positive: False
```

- `worst = np.full((m, n), eta)`: a 2-by-3 array with every entry `0.001`. Its operator norm and Frobenius norm both print `0.00244949`: the bound is attained.
- `E = rng.uniform(-eta, eta, size=(m, n))`: entries drawn anywhere in `[−η, η]`.
- `assert op <= fro * (1 + 1e-12) and fro <= bound`: the chain of inequalities, checked on each of 10000 samples (with rounding slack on the first). An `assert` stops the program if its condition is false; the program finished, so it never was.
- The largest operator norm among the random samples is `0.00215709`, below the bound `0.00244949`. Random signs do not line up as the all-equal matrix does.
- The last loop reproduces hand steps 11 and 12.

#### Idea 2: two error sources add

**Say it aloud.** Read `|σ̂_i−σ_i(A)| ≤ γ+δ` as "the absolute value of sigma hat i minus sigma i of A is at most gamma plus delta". `σ̂_i` ("sigma hat i") is the number the computer printed. `γ` bounds the error of the computation; `δ` bounds the error of the data. By meaning: "the printed value is within gamma of the singular value of the stored matrix, which is within delta of the singular value of the true matrix".

**By hand, every step.** With `σ̂₂ = 0.008`, `δ = 0.005`, `γ = 0.002` (the original text's exercise 7):

1. Triangle inequality for numbers: `|σ̂ − σ(A)| ≤ |σ̂ − σ(B)| + |σ(B) − σ(A)| ≤ γ + δ`.
2. `γ + δ = 0.002 + 0.005 = 0.007`.
3. Lower end: `0.008 − 0.007 = 0.001 > 0`. Certified nonzero.
4. With `γ = 0.004`: `γ + δ = 0.009`, and `0.008 − 0.009 < 0`. Lower end 0. Not certified.

#### Idea 3: the default tolerance of `np.linalg.matrix_rank`, read from the documentation and reproduced by hand

The NumPy 2.5 manual page for `numpy.linalg.matrix_rank` (Sources, item 2; <https://numpy.org/doc/stable/reference/generated/numpy.linalg.matrix_rank.html>) gives the signature `linalg.matrix_rank(A, tol=None, hermitian=False, *, rtol=None)` and the summary "Return matrix rank of array using SVD method". Its description of the parameter `tol` reads:

> Threshold below which SVD values are considered zero. If *tol* is None, and `S` is an array with singular values for *M*, and `eps` is the epsilon value for datatype of `S`, then *tol* is set to `S.max() * max(M, N) * eps`.

Its Notes add: "By default, we identify singular values less than `S.max() * max(M, N) * eps` as indicating rank deficiency", and: "This default threshold is designed to detect rank deficiency accounting for the numerical errors of the SVD computation." And, on choosing your own: "if your data come from uncertain measurements with uncertainties greater than floating point epsilon, choosing a tolerance near that uncertainty may be preferable."

**Say it aloud.** Read `S.max() * max(M, N) * eps` as "the largest singular value, times the larger of the number of rows and the number of columns, times machine epsilon". **Machine epsilon** (`eps`) is, in the words of the NumPy manual page for `numpy.finfo`, "the difference between 1.0 and the next smallest representable float larger than 1.0"; for 64-bit floats it is `2**-52`, about `2.22e-16` (Sources, item 3). By meaning: "a computed singular value counts if it stands above this chosen estimate of the rounding scale".

**How to think about it.** NumPy's default tolerance estimates a rounding scale for numerical rank decisions. It is not, by itself, the certified `γ` of Idea 2. It also contains no data budget `δ`. The formula scales with the largest computed singular value; in exact arithmetic that scaling makes the count invariant under nonzero rescaling. Floating-point overflow, underflow, or rounding near the threshold can break that invariance. The comparison is strict: NumPy counts `S > tol`. To see why the threshold is not a universal error certificate, let `t = 2⁻¹⁰⁷⁴`, the smallest positive binary64 value, and `B = t·[[1,1],[0,1]]`. The exact singular values are `t(√5+1)/2` and `t(√5−1)/2`, both irrational and therefore not exactly representable. Locally the SVD prints `[1.e-323, 5.e-324]`, while `S.max() * 2 * eps` underflows to `0.0`. Zero cannot bound either nonzero computation error.

**By hand, every step.** For a 3-by-2 matrix whose largest singular value is 5, in 64-bit floats:

1. `S.max() = 5`.
2. `max(M, N) = max(3, 2) = 3`.
3. `eps = 2⁻⁵² ≈ 2.220446049250313 × 10⁻¹⁶`.
4. `5 × 3 = 15`.
5. `15 × 2.220446049250313 × 10⁻¹⁶ = 33.306690738754695 × 10⁻¹⁶ ≈ 3.3307 × 10⁻¹⁵`.
6. So a second singular value of `4 × 10⁻¹⁵` counts (it is above `3.33 × 10⁻¹⁵`), and one of `3 × 10⁻¹⁵` does not.

**In Python, line by line.**

<!-- run:069-14 -->
```python
import numpy as np

A = np.array([[5.0, 0.0],
              [0.0, 1e-14],
              [0.0, 0.0]])                        # M = 3 rows, N = 2 columns
S = np.linalg.svd(A, compute_uv=False)
M, N = A.shape
eps = np.finfo(S.dtype).eps
tol = S.max() * max(M, N) * eps                   # the documented default

print("singular values S:", S)
print("eps for", S.dtype, "=", eps, " = 2**-52:", eps == 2.0 ** -52)
print("tol = S.max() * max(M, N) * eps =", S.max(), "*", max(M, N), "*", eps, "=", tol)
print("count of S > tol, by hand:", int(np.sum(S > tol)))
print("np.linalg.matrix_rank(A): ", np.linalg.matrix_rank(A))

for small in [1e-14, 4e-15, 3e-15, 1e-15, 0.0]:
    A[1, 1] = small
    by_hand = int(np.sum(np.linalg.svd(A, compute_uv=False) > tol))
    print(f"second scale {small:.0e}: by hand {by_hand}, matrix_rank {np.linalg.matrix_rank(A)}")

A[1, 1] = 1e-3
print("second scale 1e-03 with tol=1e-2 :", np.linalg.matrix_rank(A, tol=1e-2))
print("second scale 1e-03 with tol=1e-4 :", np.linalg.matrix_rank(A, tol=1e-4))
print("second scale 1e-03 with rtol=1e-3:", np.linalg.matrix_rank(A, rtol=1e-3))
print("second scale 1e-03 with rtol=1e-5:", np.linalg.matrix_rank(A, rtol=1e-5))
```
<!-- out:069-14 -->
```text
singular values S: [5.e+00 1.e-14]
eps for float64 = 2.220446049250313e-16  = 2**-52: True
tol = S.max() * max(M, N) * eps = 5.0 * 3 * 2.220446049250313e-16 = 3.3306690738754696e-15
count of S > tol, by hand: 2
np.linalg.matrix_rank(A):  2
second scale 1e-14: by hand 2, matrix_rank 2
second scale 4e-15: by hand 2, matrix_rank 2
second scale 3e-15: by hand 1, matrix_rank 1
second scale 1e-15: by hand 1, matrix_rank 1
second scale 0e+00: by hand 1, matrix_rank 1
second scale 1e-03 with tol=1e-2 : 1
second scale 1e-03 with tol=1e-4 : 2
second scale 1e-03 with rtol=1e-3: 1
second scale 1e-03 with rtol=1e-5: 2
```

- `A` has 3 rows and 2 columns, with singular values 5 and `1e-14`.
- `eps = np.finfo(S.dtype).eps`: machine epsilon for the data type of `S`. The printed check `eps == 2.0 ** -52` is `True`.
- `tol = S.max() * max(M, N) * eps`: the documented formula. It prints `3.3306690738754696e-15`, the hand value of step 5.
- `int(np.sum(S > tol))` and `np.linalg.matrix_rank(A)` agree: 2.
- The loop lowers the second singular value. At `4e-15` both say 2; at `3e-15` both say 1. The switch happens between them, where hand step 6 put it. The by-hand count and the library agree in every row.
- The last four lines set the threshold by hand. `tol=` is an absolute threshold: with the second scale at `0.001`, `tol=1e-2` gives rank 1 and `tol=1e-4` gives rank 2. `rtol=` is relative to the largest singular value: `rtol=1e-3` means a threshold of `5 × 10⁻³`, giving 1; `rtol=1e-5` means `5 × 10⁻⁵`, giving 2. The decision changes with the threshold, and nothing else about the matrix changed.

**Common mistake.** Passing an absolute tolerance without looking at the scale of the matrix or its data type.

<!-- run:069-15 -->
```python
import numpy as np

W = 1e-20 * np.eye(2)                             # a tiny but perfectly invertible matrix
print("default tolerance:      rank =", np.linalg.matrix_rank(W))
print("absolute tol = 1e-10:   rank =", np.linalg.matrix_rank(W, tol=1e-10))

rng = np.random.default_rng(3)
W32 = (rng.normal(size=(64, 4)) @ rng.normal(size=(4, 64))).astype(np.float32)   # rounded width-4 product, then stored in float32
s32 = np.linalg.svd(W32, compute_uv=False)
print("float32 product through width 4: sigma_4 =", f"{s32[3]:.3e}", " sigma_5 =", f"{s32[4]:.3e}")
print("default tolerance:      rank =", np.linalg.matrix_rank(W32))
print("absolute tol = 1e-10:   rank =", np.linalg.matrix_rank(W32, tol=1e-10))
print("float32 eps =", np.finfo(np.float32).eps, "  float64 eps =", np.finfo(np.float64).eps)
```
<!-- out:069-15 -->
```text
default tolerance:      rank = 2
absolute tol = 1e-10:   rank = 0
float32 product through width 4: sigma_4 = 4.998e+01  sigma_5 = 1.078e-06
default tolerance:      rank = 4
absolute tol = 1e-10:   rank = 64
float32 eps = 1.1920929e-07   float64 eps = 2.220446049250313e-16
```

Two different targets expose the same habit. For the stored matrix `1e-20 * I`, exact rank is 2; a threshold of `1e-10` reports numerical rank 0 because every scale lies below it. The width-4 product has ideal rank 4, but rounding the product and storing it in float32 can add nonzero scales. Its fifth computed scale is about `1.078e-06`, and its default numerical rank is 4. A threshold of `1e-10` counts 64. The exact determinant check below proves rank 64 for this stored array. So 64 is not wrong as its exact rank, though it does not describe the intended rank-4 structure. Print the spectrum, data type, threshold, and which matrix your claim concerns.

**Say it aloud.** “An integer modulo a positive integer” means its remainder after division by that integer. For example, `17 = 2·7 + 3`, so `17 mod 7 = 3`. Python writes this `17 % 7`. A nonzero remainder proves that the original integer was nonzero. A zero remainder does not prove zero: `14 % 7 = 0`, although 14 is nonzero.

**By hand, every step.** To connect a remainder to the exact rank of `W32`:

1. Regard each stored float32 entry as an exact binary fraction. Every denominator is a power of two. The largest denominator in this array is `2³⁴`; every other denominator divides it.
2. Define `M = 2³⁴ W32` in exact arithmetic. Multiplying each fraction by `2³⁴` makes every entry an integer. For example, scaling `[[1/2, 1/4], [0, 1/2]]` by 4 gives `[[2, 1], [0, 2]]`, whose determinant is 4.
3. Compute the integer determinant of `M`. Its remainder after division by `1000003` is `557722`, as the snippet checks. Thus `det(M)` cannot be zero: zero would have remainder zero.
4. A square matrix has nonzero determinant exactly when it has full rank ([lesson 026](../03_linear_algebra/026_determinants_and_eigenvalues.md)). Therefore `rank(M) = 64`.
5. Multiplying a matrix by a nonzero scalar preserves its column dependencies: `Mc = 0` exactly when `W32 c = 0`, because the scalar can be divided out. Hence `rank(W32) = rank(M) = 64`.

This check computes the exact integer determinant first and then its remainder. It needs no theory of elimination with remainders, and the divisor need not be prime. It verifies this stored array. A different array needs its own check. For the ideal width-4 product, exact row reduction also finds four pivots in each factor below. The earlier image argument with middle space `ℝ⁴` then proves ideal rank 4.

**In Python, line by line.** The NumPy operations reproduce the stored array. All subsequent determinant arithmetic uses integers, via SymPy. The small fraction example checks the scaling argument separately.

<!-- run:069-25 -->
```python
from fractions import Fraction
import numpy as np
from sympy import Matrix

def exact_matrix(array):
    return Matrix([[Fraction(float(x)) for x in row] for row in array])

small = Matrix([[Fraction(1, 2), Fraction(1, 4)], [0, Fraction(1, 2)]])
print("small scaled matrix:", (4 * small).tolist(), "determinant:", (4 * small).det())
print("remainders 17 % 7 and 14 % 7:", 17 % 7, 14 % 7)

rng = np.random.default_rng(3)
left = rng.normal(size=(64, 4))
right = rng.normal(size=(4, 64))
W32 = (left @ right).astype(np.float32)
print("exact factor ranks:", exact_matrix(left).rank(), exact_matrix(right).rank())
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
```
<!-- out:069-25 -->
```text
small scaled matrix: [[2, 1], [0, 2]] determinant: 4
remainders 17 % 7 and 14 % 7: 3 0
exact factor ranks: 4 4
largest denominator: 17179869184 equals 2**34: True
every scaled entry is an integer: True
integer determinant modulo 1000003: 557722
stored array has full exact rank: True dimension: 64
```

- `fractions` keeps the exact stored values. Converting float32 to Python's wider float preserves each value here. `scale` takes the largest denominator; powers of two divide every larger power of two.
- `scaled` multiplies each fraction by that integer. The `all_integers` check verifies that every reduced denominator is 1 before the code uses its numerator as the integer entry of `M`.
- `M.det(method="domain-ge")` computes the determinant by exact Gaussian elimination on this integer matrix (Sources, item 12). Converting the result to Python `int` retains its exact value.
- `determinant % 1000003` displays a short remainder of that large integer. The nonzero remainder certifies nonzero determinant; the last line also tests the determinant directly. No singular-value threshold enters this proof.

**Why a researcher cares.** A numerical rank in a paper or a notebook is the output of a threshold; an exact rank is a different claim. A reader who is not told the threshold, the norm and the data type cannot reproduce the number or judge it. The rule in [code/11_linear_algebra_lora.py](../../../code/11_linear_algebra_lora.py) (line 54) makes all three explicit: a relative tolerance `rel_tol=1e-6`, applied to singular values computed after `M.double()` (a conversion to 64-bit floats). When you measure the rank of a low-rank adaptation update or of a matrix of activations, do the same, and report the gap in the spectrum beside the count.

## Why QR diagonal thresholds are not singular-value bounds

Take the already upper-triangular family

```text
B_t = [[t,1],[0,t]],   t>0.
```

Its unpivoted QR can use Q=I and R=B_t, so both diagonal magnitudes are t.
But det(B_tᵀB_t)=t⁴ and tr(B_tᵀB_t)=1+2t². Its singular values have
product t² and squared sum1+2t². Solving these two relations gives

```text
σ₁ = (√(1+4t²)+1)/2,
σ₂ = t²/σ₁ = (√(1+4t²)−1)/2.                           (7)
```

The quotient t²/σ₁ is the better floating-point expression for the small
value, because the subtractive expression cancels when t is tiny.
For t=10⁻³, the unpivoted pivots are10⁻³ while σ₂≈9.99999·10⁻⁷.
With budget δ=10⁻⁴, a diagonal cutoff sees both pivots above δ and might
declare2; the theorem permits a rank 1 matrix within budget. QR factorization
itself is valid. The invalid step is identifying its diagonal entries with
singular values or giving its threshold the theorem's meaning.

The QR project instead uses a relative diagonal ratio with a default
rounding-scale threshold. That is a documented solve-rejection policy, not
equation (6). To compare it with a supplied absolute cutoff δ one would
need to account for the chosen R scale and still confront the absence of
a general diagonal-to-singular-value guarantee.

### Step by step: why the diagonal of R is not a list of singular values

**Say it aloud.** Read `B_t = [[t,1],[0,t]]` as "B sub t is the two-by-two matrix with rows t, one and zero, t". It is a family: one matrix for each positive number `t`. Read `det(B_tᵀB_t)=t⁴` as "the determinant of B t transpose B t is t to the fourth". Read `σ₁ = (√(1+4t²)+1)/2` as "sigma one equals the square root of one plus four t squared, plus one, all over two". Read `σ₂ = t²/σ₁` as "sigma two equals t squared over sigma one". By meaning: the diagonal entries of this matrix are both `t`, and its smaller singular value is about `t²`, which for small `t` is far smaller.

**How to think about it.**

1. *What is a QR factorization?* `B = QR` with `Q` orthogonal and `R` upper triangular (lesson 067). `B_t` is already upper triangular, so `Q = I` and `R = B_t` is one valid factorization, and the diagonal of `R` is `(t, t)`.
2. *What is tempting?* To read the diagonal of `R` as "the sizes of the independent directions" and to count how many are above a threshold. That is cheaper than an SVD.
3. *What is the question to ask?* "How far is this matrix from a matrix of rank 1?" By formula (4) the answer is `σ₂`, and nothing else.
4. *What does the family show?* The diagonal says `t`. The truth is about `t²`. For `t = 10⁻³` their ratio is about 1000.
5. *What is it not saying?* It does not say QR is wrong: `B = QR` holds exactly. The invalid step is the interpretation of its diagonal.

**By hand, every step.** Take `t = 1/2` so every number is visible, then read off the general pattern.

1. `B = [[1/2, 1], [0, 1/2]]`. Columns: `(1/2, 0)` and `(1, 1/2)`.
2. Column 1 with itself: `1/4`. Column 1 with column 2: `1/2·1 + 0·1/2 = 1/2`. Column 2 with itself: `1 + 1/4 = 5/4`.
3. Gram matrix: `[[1/4, 1/2], [1/2, 5/4]]`. In general: `[[t², t], [t, 1 + t²]]`.
4. Trace: `1/4 + 5/4 = 3/2`. In general `1 + 2t²`. This is `σ₁² + σ₂²`. (The trace of `BᵀB` is the sum of its eigenvalues.)
5. Determinant: `1/4·5/4 − 1/2·1/2 = 5/16 − 4/16 = 1/16`. In general `t²(1 + t²) − t² = t⁴`. This is `σ₁²·σ₂²`. (The determinant is the product of the eigenvalues.)
6. So `σ₁σ₂ = √(1/16) = 1/4`. In general `σ₁σ₂ = t²`.
7. `(σ₁ − σ₂)² = σ₁² + σ₂² − 2σ₁σ₂ = 3/2 − 2·1/4 = 1`. In general `1 + 2t² − 2t² = 1`. So `σ₁ − σ₂ = 1`, for every `t`. (Expand the square; `σ₁ ≥ σ₂`.)
8. `(σ₁ + σ₂)² = σ₁² + σ₂² + 2σ₁σ₂ = 3/2 + 1/2 = 2`. In general `1 + 4t²`. So `σ₁ + σ₂ = √2`, in general `√(1 + 4t²)`.
9. Add steps 7 and 8 and halve: `σ₁ = (√2 + 1)/2 ≈ 1.2071`. In general `σ₁ = (√(1 + 4t²) + 1)/2`. This is formula (7).
10. Subtract and halve: `σ₂ = (√2 − 1)/2 ≈ 0.2071`. Or divide: `σ₂ = t²/σ₁ = (1/4)/((√2 + 1)/2) ≈ 0.2071`.

Check by a different route: `σ₁·σ₂ = (√2 + 1)(√2 − 1)/4 = (2 − 1)/4 = 1/4 = t²`. The check agrees.

For `t = 1/2` the diagonal entry `0.5` and `σ₂ ≈ 0.2071` are already different. As `t` shrinks, `σ₁` tends to 1 and `σ₂ = t²/σ₁` behaves like `t²`: the ratio diagonal over `σ₂` is `t/(t²/σ₁) = σ₁/t`, about `1/t`.

**In Python, line by line.**

<!-- run:069-16 -->
```python
import math
import numpy as np

t = 1e-3
B = np.array([[t, 1.0],
              [0.0, t]])
Q, R = np.linalg.qr(B)                            # unpivoted QR: B = Q R
s = np.linalg.svd(B, compute_uv=False)

sigma1 = (math.sqrt(1 + 4 * t * t) + 1) / 2       # formula (7)
sigma2_quotient = t * t / sigma1                  # the safe form
sigma2_subtract = (math.sqrt(1 + 4 * t * t) - 1) / 2

print("R from numpy.linalg.qr:")
print(R)
print("sizes of the diagonal of R:", abs(R[0, 0]), abs(R[1, 1]))
print(f"singular values from numpy: {s[0]:.12f}  {s[1]:.6e}")
print(f"formula (7): sigma_1 = {sigma1:.12f}  sigma_2 = t^2/sigma_1 = {sigma2_quotient:.6e}")
print(f"second diagonal of R / sigma_2 = {abs(R[1, 1]) / s[1]:.1f}")

delta = 1e-4
print(f"budget delta = {delta}: diagonals above delta: {int(abs(R[0, 0]) > delta) + int(abs(R[1, 1]) > delta)},"
      f" singular values above delta: {int(np.sum(s > delta))}")

print("cancellation in the subtractive form of sigma_2:")
for t in [1e-3, 1e-6, 1e-9]:
    sigma1 = (math.sqrt(1 + 4 * t * t) + 1) / 2
    print(f"  t = {t:.0e}: quotient form {t * t / sigma1:.6e}   subtractive form {(math.sqrt(1 + 4 * t * t) - 1) / 2:.6e}")
```
<!-- out:069-16 -->
```text
R from numpy.linalg.qr:
[[0.001 1.   ]
 [0.    0.001]]
sizes of the diagonal of R: 0.001 0.001
singular values from numpy: 1.000000999999  9.999990e-07
formula (7): sigma_1 = 1.000000999999  sigma_2 = t^2/sigma_1 = 9.999990e-07
second diagonal of R / sigma_2 = 1000.0
budget delta = 0.0001: diagonals above delta: 2, singular values above delta: 1
cancellation in the subtractive form of sigma_2:
  t = 1e-03: quotient form 9.999990e-07   subtractive form 9.999990e-07
  t = 1e-06: quotient form 1.000000e-12   subtractive form 9.999779e-13
  t = 1e-09: quotient form 1.000000e-18   subtractive form 0.000000e+00
```

- `Q, R = np.linalg.qr(B)`: NumPy's QR. For this upper triangular `B` it returns `R` equal to `B` itself.
- `abs(R[0, 0]), abs(R[1, 1])`: the sizes of the two diagonal entries, both `0.001`.
- The singular values from NumPy and from formula (7) agree: `1.000000999999` and `9.999990e-07`.
- The ratio line: the second diagonal is `1000.0` times `σ₂`.
- The budget line: with `δ = 0.0001`, two diagonal entries are above `δ`, and one singular value is. A diagonal count would say 2. The theorem says: certified rank at least 1, and a rank-1 matrix lies within the budget (at distance `σ₂ ≈ 10⁻⁶`).
- The last three lines compare the two algebraically equal expressions for `σ₂`. At `t = 1e-9` the subtractive form returns exactly `0.0` while the quotient form returns `1.000000e-18`.

**Common mistake.** Computing `σ₂` as `(√(1+4t²) − 1)/2` in floating point. For `t = 10⁻⁹`, `4t² = 4 × 10⁻¹⁸` is far below machine epsilon, so `1 + 4t²` is stored as exactly `1.0`, its square root is `1.0`, and the subtraction gives `0.0`: every digit is lost. At `t = 10⁻⁶` the subtractive form prints `9.999779e-13` against the correct `1.000000e-12` (the quotient result rounded to seven significant digits): only four significant digits agree. This is cancellation (lesson 063): subtracting two nearly equal numbers keeps their rounding errors and removes their leading digits. To notice it, compute the same quantity by a second formula. The repair is the quotient `t²/σ₁`, which only multiplies and divides numbers of ordinary size.

**Why a researcher cares.** Rank-revealing shortcuts are common in practice because a full SVD of a large matrix is expensive. This section is the warning attached to them: a triangular factor can hide a near-dependence completely. When a number is reported as "the rank" or "the conditioning" of a weight or activation matrix, ask which factorization produced it, and whether that factorization comes with an inequality relating it to singular values.

## What column pivoting changes, and what it leaves open

**Column-pivoted QR** chooses a column permutation Π before or during
orthogonalization: BΠ=QR. A permutation matrix merely reorders coordinates
and is orthogonal, so BΠ has the same singular values as B. A common greedy
rule selects the largest remaining column residual norm at each step.
Permuting columns changes the QR diagonal sequence, without changing the
underlying stretching scales. If a solve is performed in permuted coordinates,
its coefficients must be unpermuted afterward.

For B_t with small positive t, its second column has length√(1+t²), larger
than the first column's t. Choose it first. A unit first direction is
q₁=(1,t)/√(1+t²); projecting the remaining column (t,0) gives coefficient
t/√(1+t²). The orthogonal remainder is
(t³,−t²)/(1+t²), whose norm is t²/√(1+t²). Thus the two pivot magnitudes are

```text
|r₁₁|=√(1+t²),     |r₂₂|=t²/√(1+t²).
```

The second now reflects the small t² scale in this family. It is still not
exactly σ₂=t²/σ₁. This worked improvement does not prove all pivoted QR
factorizations are strongly rank revealing. A **rank-revealing guarantee**
would need explicit inequalities relating selected blocks/pivots to singular
values, with stated constants, assumptions, and a particular algorithm.
Some stronger methods use additional column exchanges; none is implemented
or universally certified here. Near tied column norms, pivot ordering can
also change under small perturbations. Our interactive 2-by-2 calculation
uses the analytic pivot for this family and is not a general CPQR library.

### Step by step: one column pivot, by hand

**Say it aloud.** Read `BΠ=QR` as "B times capital pi equals Q R". `Π` is a **permutation matrix**: a square matrix with exactly one 1 in each row and each column and zeros elsewhere. Multiplying `B` by it on the right reorders the columns of `B`. Read `|r₁₁|=√(1+t²)` as "the size of r one one is the square root of one plus t squared", and `|r₂₂|=t²/√(1+t²)` as "the size of r two two is t squared over the square root of one plus t squared". By meaning: "process the longest column first; then the second diagonal entry is what is left of the other column after removing its part along the first".

**How to think about it.**

1. *What does the diagonal of `R` measure?* `|r₁₁|` is the length of the first processed column. `|r₂₂|` is the length of the part of the second processed column that is perpendicular to the first. This is the Gram–Schmidt picture of lesson 067.
2. *Why does the order matter?* In `B_t` the columns are `(t, 0)` and `(1, t)`. Taken in the given order, the short column goes first, and the long column still has a perpendicular part of length `t`. Taken longest first, the short column is nearly parallel to the long one, and its perpendicular part is tiny.
3. *What does the permutation not change?* The singular values. Reordering columns reorders input coordinates, and `Π` is orthogonal, so `‖BΠx‖` over unit `x` takes the same set of values as `‖Bx‖`.
4. *What is it not saying?* The improved diagonal is still not `σ₂`, and nothing here proves that pivoting works for every matrix.

**By hand, every step.** `t = 1/2` again. Columns of `B`: `a = (1/2, 0)` and `b = (1, 1/2)`.

1. Lengths: `‖a‖ = 1/2`. `‖b‖ = √(1 + 1/4) = √(5/4) ≈ 1.1180`. The pivot rule picks `b` first. So `|r₁₁| = √(1 + t²) ≈ 1.1180`.
2. Unit vector along `b`: `q₁ = b/‖b‖ = (1, 1/2)/√(5/4)`.
3. Coefficient of `a` along `q₁`: `q₁·a = (1·1/2 + 1/2·0)/√(5/4) = (1/2)/√(5/4) ≈ 0.4472`. In general `t/√(1 + t²)`.
4. The part of `a` along `q₁`: `(q₁·a)·q₁ = (1/2)/(5/4)·(1, 1/2) = (2/5)·(1, 1/2) = (2/5, 1/5)`. (The two factors `√(5/4)` multiply to `5/4`.)
5. The remainder: `a − (2/5, 1/5) = (1/2 − 2/5, 0 − 1/5) = (1/10, −1/5)`. In general `(t³, −t²)/(1 + t²)`: with `t = 1/2`, `(1/8, −1/4)/(5/4) = (1/10, −1/5)`. The same.
6. Check that the remainder is perpendicular to `b`: `(1/10)·1 + (−1/5)·(1/2) = 1/10 − 1/10 = 0`.
7. Its length: `√(1/100 + 4/100) = √(5/100) = √5/10 ≈ 0.2236`. In general `t²/√(1 + t²)`: `(1/4)/1.1180 ≈ 0.2236`. So `|r₂₂| ≈ 0.2236`.
8. Compare: unpivoted second diagonal `0.5`; pivoted second diagonal `0.2236`; `σ₂ ≈ 0.2071`. The pivoted value is close to `σ₂` and not equal to it.

Check by a different route: the product of the diagonal sizes of `R` equals `|det B|` in any QR factorization of a square matrix. `(√5/2)(√5/10) = 5/20 = 1/4 = t² = |det B|`. The rounded decimals instead give `1.1180 × 0.2236 = 0.2499848 ≈ 0.25`. Unpivoted: `0.5 × 0.5 = 0.25`. Both agree; the pivot moved size from the second diagonal entry to the first.

**In Python, line by line.** NumPy's `np.linalg.qr` does not pivot. The snippet chooses the column order itself, builds the permutation matrix, and factors `BΠ`.

<!-- run:069-17 -->
```python
import math
import numpy as np

t = 1e-3
B = np.array([[t, 1.0],
              [0.0, t]])

lengths = [math.hypot(B[0, j], B[1, j]) for j in range(2)]      # length of each column
print("column lengths:", lengths)
order = sorted(range(2), key=lambda j: -lengths[j])              # longest column first
print("column order chosen by the pivot rule (0-based):", order)

P = np.zeros((2, 2))
for new_position, old_column in enumerate(order):
    P[old_column, new_position] = 1.0             # the permutation matrix Pi
print("permutation matrix Pi:")
print(P)
print("B @ Pi (columns reordered):")
print(B @ P)

Q, R = np.linalg.qr(B @ P)
print("sizes of the diagonal of R after pivoting:", f"{abs(R[0, 0]):.9f}", f"{abs(R[1, 1]):.6e}")
print("hand formulas: sqrt(1+t^2) =", f"{math.sqrt(1 + t * t):.9f}", "  t^2/sqrt(1+t^2) =", f"{t * t / math.sqrt(1 + t * t):.6e}")
s = np.linalg.svd(B, compute_uv=False)
s_perm = np.linalg.svd(B @ P, compute_uv=False)
print("singular values of B:     ", f"{s[0]:.9f}", f"{s[1]:.6e}")
print("singular values of B @ Pi:", f"{s_perm[0]:.9f}", f"{s_perm[1]:.6e}")
print(f"pivoted second diagonal / sigma_2 = {abs(R[1, 1]) / s[1]:.7f}")
```
<!-- out:069-17 -->
```text
column lengths: [0.001, 1.000000499999875]
column order chosen by the pivot rule (0-based): [1, 0]
permutation matrix Pi:
[[0. 1.]
 [1. 0.]]
B @ Pi (columns reordered):
[[1.    0.001]
 [0.001 0.   ]]
sizes of the diagonal of R after pivoting: 1.000000500 9.999995e-07
hand formulas: sqrt(1+t^2) = 1.000000500   t^2/sqrt(1+t^2) = 9.999995e-07
singular values of B:      1.000001000 9.999990e-07
singular values of B @ Pi: 1.000001000 9.999990e-07
pivoted second diagonal / sigma_2 = 1.0000005
```

- `lengths = [math.hypot(B[0, j], B[1, j]) for j in range(2)]`: the length of column `j`.
- `order = sorted(range(2), key=lambda j: -lengths[j])`: the column indices sorted by decreasing length. `key=lambda j: -lengths[j]` tells `sorted` to compare the indices by the negative of their column length, so the longest comes first. The result `[1, 0]` means "old column 1 first, then old column 0".
- The loop sets `P[old_column, new_position] = 1.0`. The result is `[[0, 1], [1, 0]]`, the matrix that swaps two columns.
- `B @ P` prints the matrix with its columns exchanged.
- After pivoting, the diagonal sizes are `1.000000500` and `9.999995e-07`, equal to the hand formulas on the next line.
- The singular values of `B` and of `B @ P` are the same two numbers: the permutation did not change them.
- The last line: the pivoted second diagonal divided by `σ₂` is `1.0000005`. Close to 1, not equal to 1.

**Picture.** Look first at the thick pale blue line: `σ₂(B_t)`, the true distance from `B_t` to the nearest rank-1 matrix, for `t` from `10⁻⁶` to 1; both axes are logarithmic. The red dashed line above it is the second diagonal entry of the unpivoted QR; their ratio is `σ₁/t`, approximately `1/t` for small `t`. At `t = 10⁻³` the separation is about three decades (a factor of 1000); the major gridlines are two decades apart. The green open squares are the second diagonal entry after the column pivot; they lie above the blue line and approach it for small `t`. At `t = 1`, the pivot is `1/√2 ≈ 0.707107`, while `σ₂ ≈ 0.618034`. The dotted horizontal line is a budget `δ = 10⁻⁴`. At `t = 10⁻³` the red dot is above the budget and the blue dot is below it: the unpivoted diagonal says "two directions above the noise" while a rank-1 matrix is within the budget. Conclude: in this family the unpivoted diagonal misleads by an arbitrarily large factor and one pivot recovers the small-scale trend in this family. The pivot is still not the singular value, and this picture proves no general rank-revealing guarantee.

![Log-log plot against t of three quantities: the unpivoted QR second diagonal equal to t as a dashed line, the smaller singular value close to t squared as a thick line, and the column-pivoted second diagonal as open squares just above the thick line, approaching it as t shrinks, with a horizontal budget line at one ten-thousandth](../../figures/069_qr_diagonals.png)

**Common mistake.** Forgetting to undo the permutation. If you solve a system using `BΠ = QR`, the solution vector comes out in the permuted column order. With the order `[1, 0]` above, the first computed coefficient belongs to the original second column. The original text says the coefficients "must be unpermuted afterward". To recover the original coordinates, name the computed vector `y`: `BΠy = b`. Set `x = Πy`; then `Bx = BΠy = b`. With `P[old_column, new_position] = 1`, this assigns `x[order[j]] = y[j]`. In NumPy, allocate `x = np.empty_like(y)` and scatter with `x[order] = y`; do not generally use `y[order]`. For `order = [2, 0, 1]` and `y = [10, 20, 30]`, the correct `x` is `[20, 30, 10]`. Multiply back with the original `B` to check.

## Predict, calculate, and inspect the browser experiment

The staged lab069 registers BookLabs['069'] and computes two analytic
2-by-2 families: diag(1,t) and B_t. Vary the separation exponent for
t=10^(−p), the operator budget δ=10^(−q) or zero, and a perturbation in
singular coordinates. The tables show B, the scales, uncertainty intervals,
the minimum compatible rank, both QR diagonal policies, and the distance
to a rank 1 map. A “cancel the smallest scale” choice constructs the
rank-reducing perturbation and reports whether its norm fits the budget.
A numerical display never silently turns an over-budget example into an
admissible one.

Before changing controls, predict which strict inequalities change at
σ₂=δ. Explain why changing only δ can change a certified rank lower bound
without changing B's exact rank. In the triangular family, compare the
unpivoted and pivoted diagonals with σ₂, then return to the theorem's actual
input scales. The visualized uncertainty intervals use the analytic family
scales evaluated in browser binary64; they are not a validated general SVD.
The plot varies a budget parameter, not a sample size or a probability.

One important boundary needs analytic reasoning beyond rounded scale values.
For B_t, σ₁−σ₂=1 exactly. When t=10⁻⁸, printing σ₁ in binary64 may show1,
but σ₁ is strictly above1. At δ=1 the certified minimum rank is therefore1,
not0, and adding error−1 to the first scale leaves the positive value σ₂.
The lab retains this excess using σ₁=1+σ₂ rather than subtracting a rounded
σ₁. Its integer-power controls also give an exact small-scale comparison:
σ₂>10^(−q) precisely when q>2p, since t²/φ≤σ₂<t² with φ=(1+√5)/2<10.
The analytic second CPQR pivot t²/√(1+t²) likewise lies strictly between
t²/10 and t² for 0<t≤1, giving the same count on these integer-power
budgets. This agreement is specific to the declared family/domain.
The diagram keeps the top rank throughout δ≤1 and labels printed scales
as rounded family evaluations. Exact guarantees must not be read from
insufficiently resolved printed digits.

### Step by step: the browser experiment's two families, computed here

The browser lab cannot be run from this page, but both of its matrix families have closed formulas, so every number it shows can be predicted and checked in Python first.

**Say it aloud.** Read `t=10^(−p)` as "t equals ten to the minus p" and `δ=10^(−q)` as "delta equals ten to the minus q". `p` is the **separation exponent**: larger `p` means a smaller `t`. `q` is the budget exponent: larger `q` means a tighter budget. Read `σ₂>10^(−q) precisely when q>2p` as "sigma two is greater than ten to the minus q exactly when q is greater than two p".

**How to think about it.**

1. *Family one, `diag(1, t)`.* Its singular values are 1 and `t` (for `0 < t ≤ 1`). `σ₂ = t > δ` means `10^(−p) > 10^(−q)`, that is `q > p`. Nothing is hidden: the diagonal shows the truth.
2. *Family two, `B_t`.* `σ₂` is close to `t²`, so the comparison is between `10^(−2p)` and `10^(−q)`, and the condition should be near `q > 2p`. The text claims it is exactly `q > 2p` for whole-number exponents. That needs a derivation, because `σ₂` is slightly less than `t²`.
3. *What changes a certified count?* Only the comparison `σ_i > δ`. Moving `δ` changes it without touching `B`; the exact rank of `B` (2 for every `t > 0`) never changes.

**By hand, every step.** When is `σ₂(B_t) > d`, for a budget `d > 0`? Use `σ₂ = (√(1+4t²) − 1)/2`.

1. `(√(1+4t²) − 1)/2 > d`. (The claim to rewrite.)
2. `√(1+4t²) − 1 > 2d`. (Multiply both sides by the positive number 2.)
3. `√(1+4t²) > 1 + 2d`. (Add 1 to both sides.)
4. `1 + 4t² > (1 + 2d)² = 1 + 4d + 4d²`. (Both sides of step 3 are positive, so squaring keeps the order; then expand the square.)
5. `4t² > 4d + 4d²`. (Subtract 1.)
6. `t² > d + d²`. (Divide by the positive number 4.)

Every step is reversible, so `σ₂ > d` exactly when `t² > d + d²`. This test uses only multiplication and addition, so it can be evaluated exactly with fractions.

Now put `t = 10^(−p)`, `d = 10^(−q)` with whole numbers `p ≥ 0`, `q ≥ 0`: the test is `10^(−2p) > 10^(−q) + 10^(−2q)`.

7. If `q ≤ 2p`: then `10^(−q) ≥ 10^(−2p)`, and adding the positive `10^(−2q)` makes the right side larger still. The test fails.
8. If `q > 2p`: then `q ≥ 2p + 1`, so `10^(−q) ≤ 10^(−2p)/10`. Also `2q > q`, so `10^(−2q) < 10^(−q) ≤ 10^(−2p)/10`. The right side is less than `2·10^(−2p)/10 = 10^(−2p)/5 < 10^(−2p)`. The test passes.

Two numerical instances. `p = 1, q = 2`: `t² = 0.01`, `d + d² = 0.01 + 0.0001 = 0.0101`; `0.01 > 0.0101` is false. `p = 1, q = 3`: `d + d² = 0.001 + 0.000001 = 0.001001`; `0.01 > 0.001001` is true.

**In Python, line by line.**

<!-- run:069-18 -->
```python
from fractions import Fraction as F
import math

# sigma_2 > d  is the same as  t^2 > d + d^2  (derived by hand in the text); integers and fractions only.
def sigma2_above(p, q):
    t = F(1, 10 ** p)
    d = F(1, 10 ** q)
    return t * t > d + d * d

print("rows: t = 10^-p.  columns: budget delta = 10^-q.  Entry: is sigma_2(B_t) > delta ?")
print("        " + "  ".join(f"q={q}" for q in range(1, 8)))
for p in range(1, 4):
    row = ["yes" if sigma2_above(p, q) else " no" for q in range(1, 8)]
    print(f"p = {p}:  " + "  ".join(row) + f"     (rule q > 2p means q > {2 * p})")

agree = all(sigma2_above(p, q) == (q > 2 * p) for p in range(0, 9) for q in range(0, 30))
print("exact test agrees with the rule q > 2p for p in 0..8 and q in 0..29:", agree)

# The boundary delta = 1 for t = 1e-8, in floating point and exactly.
t = 1e-8
sigma1_float = (math.sqrt(1 + 4 * t * t) + 1) / 2
print("float sigma_1 for t = 1e-8:", repr(sigma1_float), "  sigma_1 > 1 in floats:", sigma1_float > 1.0)
sigma2_float = t * t / sigma1_float
print("float sigma_2 = t^2 / sigma_1:", repr(sigma2_float), "  so sigma_1 = 1 + sigma_2 is above 1 by that amount")
print("1.0 + sigma_2 == 1.0 in floats:", 1.0 + sigma2_float == 1.0)
print("spacing of floats directly above 1.0:", math.ulp(1.0))
```
<!-- out:069-18 -->
```text
rows: t = 10^-p.  columns: budget delta = 10^-q.  Entry: is sigma_2(B_t) > delta ?
        q=1  q=2  q=3  q=4  q=5  q=6  q=7
p = 1:   no   no  yes  yes  yes  yes  yes     (rule q > 2p means q > 2)
p = 2:   no   no   no   no  yes  yes  yes     (rule q > 2p means q > 4)
p = 3:   no   no   no   no   no   no  yes     (rule q > 2p means q > 6)
exact test agrees with the rule q > 2p for p in 0..8 and q in 0..29: True
float sigma_1 for t = 1e-8: 1.0   sigma_1 > 1 in floats: False
float sigma_2 = t^2 / sigma_1: 1.0000000000000001e-16   so sigma_1 = 1 + sigma_2 is above 1 by that amount
1.0 + sigma_2 == 1.0 in floats: True
spacing of floats directly above 1.0: 2.220446049250313e-16
```

- `def sigma2_above(p, q)`: builds `t` and `d` as exact fractions and returns the truth of `t² > d + d²`, the test of hand step 6. No square root and no float is used.
- The table: row `p = 1` switches from "no" to "yes" between `q = 2` and `q = 3`; row `p = 2` between 4 and 5; row `p = 3` between 6 and 7. In each row the switch is where `q` passes `2p`.
- `agree = all(…)`: the exact test and the rule `q > 2p` are compared for 9 values of `p` and 30 of `q`, 270 pairs. `all` returns `True` only if every comparison is `True`.
- The last five lines are the boundary case the original text warns about. For `t = 10⁻⁸` the float value of `σ₁` prints as `1.0`, and the float comparison `sigma1 > 1` prints `False`. But step 7 of the hand derivation two sections up showed `σ₁ − σ₂ = 1` exactly, so `σ₁ = 1 + σ₂`, and `σ₂ ≈ 10⁻¹⁶` is positive. The true `σ₁` is above 1. The float cannot show it because the gap between 1.0 and the next float is `2.22e-16`, and `10⁻¹⁶` is less than half of that, so `1.0 + sigma2` rounds back to `1.0`.

**Common mistake.** Deciding a strict inequality at the boundary from printed or rounded values. With `t = 10⁻⁸` and budget `δ = 1`, the float test `sigma1 > delta` says `False` and a program would report a certified rank of 0. The exact statement is `σ₁ = 1 + σ₂ > 1 = δ`, so the certified rank is 1, as the original text says. To notice: whenever a compared value prints as exactly the threshold, distrust the comparison. The repair is to carry the small excess separately (here `σ₁ = 1 + σ₂`) or to compare with exact arithmetic, as `sigma2_above` does.

**Predict before you open the lab.** With the formulas above, fill in this table on paper for family two, then check it with the snippet's function: `p = 2` and `q = 3`, `4`, `5`. Predicted certified ranks: at `q = 3` and `q = 4` the count is 1 (only `σ₁`); at `q = 5` it is 2. For family one with `p = 2`: 1 at `q = 1` and `q = 2`, and 2 from `q = 3` on.

## Exact Python examples

These rational examples use independently specified diagonal scales. They
do not compute a general numerical SVD. Fences stay staged until the
integration owner registers exact example fixtures.

```python
from fractions import Fraction as F

scales = [F(5), F(1, 5), F(1, 1000)]
for budget in [F(0), F(1, 2000), F(1, 1000), F(1, 100), F(5)]:
    certified = sum(s > budget for s in scales)
    print(str(budget), certified)
print("rank-two distance", str(scales[2]))
print("rank-one distance", str(scales[1]))
```

Expected output:

```text
0 3
1/2000 3
1/1000 2
1/100 2
5 0
rank-two distance 1/1000
rank-one distance 1/5
```

Translate “certified scales must be strictly greater than the budget” into
`s > budget`, not `s >= budget`. The code names a supplied uncertainty model;
it does not prove that the model matches actual measurements.

```python
from fractions import Fraction as F

budget = F(1, 100)
scales = [F(5), F(1, 5), F(1, 1000)]
intervals = [(max(F(0), s - budget), s + budget) for s in scales]
print([(str(lo), str(hi)) for lo, hi in intervals])
print("rank-two model compatible", scales[2] <= budget)
print("rank-one model compatible", scales[1] <= budget)
```

Expected output:

```text
[('499/100', '501/100'), ('19/100', '21/100'), ('0', '11/1000')]
rank-two model compatible True
rank-one model compatible False
```

### Step by step: the two exact Python examples, line by line

The two code blocks of the section above are complete programs and their expected outputs are correct: both were run again for this layer, and the output matched character for character. This part walks through them.

**Say it aloud.** Read `certified = sum(s > budget for s in scales)` as "certified is the sum, over each s in scales, of whether s is greater than budget". By meaning: "count the scales that are strictly above the budget". Read `intervals = [(max(F(0), s - budget), s + budget) for s in scales]` as "intervals is the list, for each s in scales, of the pair: the larger of zero and s minus budget, and s plus budget".

**How to think about it.**

1. *Why `Fraction`?* Because the decision at `budget = 1/1000` compares `1/1000` with `1/1000`. With exact fractions equal values are equal. With floats, values that should be equal can differ in the last bit (the 1-by-1 example earlier).
2. *What does the program not do?* It does not compute an SVD. The scales are typed in. The comment in the original text says so: the code "names a supplied uncertainty model".
3. *What do the last two lines of the first program mean?* By formula (4), the distance from `diag(5, 1/5, 1/1000)` to the nearest matrix of rank at most 2 is the third scale, `1/1000`, and to rank at most 1 it is the second, `1/5`. In Python the list is indexed from 0, so `scales[2]` is `σ₃` and `scales[1]` is `σ₂`.

**In Python, line by line.** The snippet below is the first program with one more column: the count that the non-strict rule `>=` would give.

<!-- run:069-19 -->
```python
from fractions import Fraction as F

scales = [F(5), F(1, 5), F(1, 1000)]
print("budget   strict (s > budget)   not strict (s >= budget)")
for budget in [F(0), F(1, 2000), F(1, 1000), F(1, 100), F(5)]:
    strict = sum(s > budget for s in scales)
    loose = sum(s >= budget for s in scales)
    flag = "" if strict == loose else "   <- the two rules disagree"
    print(f"{str(budget):>6}   {strict}                     {loose}{flag}")
print("rank-two distance", str(scales[2]))
print("rank-one distance", str(scales[1]))
print("True + True + False =", True + True + False)
```
<!-- out:069-19 -->
```text
budget   strict (s > budget)   not strict (s >= budget)
     0   3                     3
1/2000   3                     3
1/1000   2                     3   <- the two rules disagree
 1/100   2                     2
     5   0                     1   <- the two rules disagree
rank-two distance 1/1000
rank-one distance 1/5
True + True + False = 2
```

- `from fractions import Fraction as F`: import the class and give it the short name `F`.
- `scales = [F(5), F(1, 5), F(1, 1000)]`: `F(1, 5)` is the exact fraction one fifth.
- `for budget in [F(0), F(1, 2000), F(1, 1000), F(1, 100), F(5)]`: five budgets, smallest first.
- `strict = sum(s > budget for s in scales)`: `s > budget` is `True` or `False`; `sum` adds them as 1 and 0. The last output line shows the mechanism on its own: `True + True + False` is `2`.
- `loose = sum(s >= budget for s in scales)`: the same with "greater than or equal".
- The two columns differ in exactly two rows: budget `1/1000` (where `σ₃` equals the budget) and budget `5` (where `σ₁` equals the budget). In both rows the strict count is the correct guarantee. At budget 5 the loose rule would claim "rank at least 1" although the zero matrix is within the budget.
- `str(budget)` turns a fraction into text such as `1/2000` for printing.

For the second program: `intervals` is a list of three pairs. `max(F(0), s - budget)` is the lower endpoint; for the third scale `1/1000 − 1/100` is negative, so the endpoint is `0`. The printed pairs `('499/100', '501/100')`, `('19/100', '21/100')`, `('0', '11/1000')` are the intervals computed by hand earlier. `scales[2] <= budget` is `True`: a rank-2 model is compatible. `scales[1] <= budget` is `False`: a rank-1 model is not.

**Common mistake.** Translating "above the noise" as `>=`. The two-row disagreement above is the whole difference, and it occurs only on the boundary, which is why tests on typical inputs do not catch it. Test the boundary on purpose: put a scale exactly equal to the budget and check that it is not counted.

## Translation practice

Translate “all allowed true maps retain at least two input stretching
directions” into rank(A)≥2 for every A satisfying (5), and state the positive
lower endpoints that justify it. Translate “there is an allowed rank 2 map”
into an existence assertion, supplying the truncated SVD construction.
These are different quantifiers; neither implies every allowed map has rank 2.

Repair “a small singular value is zero,” “QR diagonals are singular values,”
“the threshold is machine epsilon, therefore uncertainty is bounded,” and
“column pivoting proves rank is correct.” For each repair, name the exact
object, perturbation budget, norm, coordinate units, numerical algorithm
guarantee, or missing hypothesis.

## Exercises

1. Prove the subspace dimension inequality and apply it when n=5,
   dim(S)=3 and dim(T)=3. What is the minimum intersection dimension?
2. For diag(5,2,0), describe the minimizing subspace in formula (1) and
   maximizing subspace in formula (2) for k=2. Verify both objective values.
3. A has σ₂=0.3 and ‖E‖₂≤0.04. Give the allowed interval for σ₂(A+E).
   Find a diagonal example attaining each endpoint.
4. Let B=diag(5,0.2,0.001), δ=0.01. Give the minimum compatible rank,
   a rank 2 compatible map, a rank 3 compatible map, and the distance to rank 1.
5. Explain the strict boundary when B=diag(1,0.001), δ=0.001. Can the
   second true scale be zero? Does replacing > with ≥ preserve the guarantee?
6. A 2-by-3 observation has per-entry error≤0.001. Derive an operator
   budget, and decide which of the observed scales 0.01 and 0.001 are certified
   positive. State whether the uncertified scale has been proved zero.
7. Computed σ̂₂=0.008, observation uncertaintyδ=0.005 and certified numerical
   scale error γ=0.002. Give a true lower bound. Repeat with γ=0.004.
8. For B_t with t=0.001, compare unpivoted pivots, pivoted pivots, and the
   smaller singular value. Explain the misleading unpivoted cutoff at 10⁻⁴.
9. B has singular values3,1,0.2. Compare operator and Frobenius distances
   to rank-at-most1. Why does a theorem in one norm not prove the other claim?
10. Let B=[1,1], shape(1,2). Give the ordinary and padded singular lists,
    exact rank, nullspace direction, and minimum compatible rank for δ=0.5.
11. Construct matrices arbitrarily close to diag(1,0) with exact rank 2.
    Explain why a positive uncertainty ball cannot prove an upper rank 1
    bound without a structural assumption.
12. Suppose observed σ_r(B)>δ and an independent physical model says
    rank(A)≤r. Prove rank(A)=r. Which conclusion survives if the physical
    model is removed? Which survives if the δ bound is removed?

## Worked solutions

1. Extend a basis of S∩T to each subspace. Count the common basis once
   in a basis of S+T to obtain dim(S+T)=dim(S)+dim(T)−dim(S∩T).
   Since dim(S+T)≤n, rearrange. In the specified case the lower bound is
   3+3−5=1. It can be larger; the estimate does not force exactly one.
2. For k=2, choose S=span(e₂,e₃) of dimension2: a unit x there has
   ‖Ax‖²=4x₂²≤4, with maximum2 at e₂. Choose T=span(e₁,e₂), also
   dimension2: a unit x there has ‖Ax‖²=25x₁²+4x₂²≥4, with minimum2
   at e₂. Every allowed S intersects span(e₁,e₂), giving a max at least 2;
   every allowed T intersects span(e₂,e₃), giving a min at most2.
3. The interval is [0.26,0.34]. Take A=diag(1,0.3) and E=diag(0,−0.04)
   or diag(0,+0.04). The scales remain ordered, and each E has operator
   norm 0.04. The respective second values are 0.26 and 0.34. Endpoints are
   attainable, so a smaller unconditional interval would be unjustified.
4. Two scales exceed 0.01, so the minimum compatible rank is 2. The map
   diag(5,0.2,0) is rank 2 and distance 0.001; B is rank 3 and distance 0.
   Equation (4) gives distance 0.2 to rank≤1, greater than budget, so no
   rank 1 map is compatible. The permitted ranks2 and 3 are different exact
   possibilities within one declared observation ball.
5. Yes: E=diag(0,−0.001) has normδ and removes the second scale.
   Only the first scale is strictly larger than δ, so the guaranteed lower
   rank is 1. Using ≥ would count the second and falsely exclude this
   admissible rank 1 matrix. The closed uncertainty ball includes its boundary.
6. The sum of six squared entry errors is≤6·10⁻⁶, so Frobenius error≤√6·10⁻³
   and operator error no larger. Thus δ≈0.00244949;0.01 exceeds it,
   while 0.001 does not. The first true scale has positive lower endpoint
   about 0.00755051. The second could be nonzero or zero; failing the
   positivity certificate is an absence of that guarantee, not proof of zero.
7. The combined budget is 0.007, giving true lower bound max(0,0.008−0.007)
   =0.001, so that direction is guaranteed nonzero under both bounds.
   With γ=0.004 the combined budget is 0.009 and the lower bound is 0.
   The second calculation does not prove a zero singular value. If γ is
   merely guessed rather than justified, neither is a certified statement.
8. Both unpivoted pivots are0.001. Pivoted magnitudes are√(1+10⁻⁶)
   ≈1.0000005 and10⁻⁶/√(1+10⁻⁶)≈9.999995·10⁻⁷. The small singular
   value is10⁻⁶/[(√(1+4·10⁻⁶)+1)/2]≈9.99999·10⁻⁷. Both unpivoted
   diagonals exceed10⁻⁴, yet the true distance to rank 1 is only about 10⁻⁶,
   below that budget. Pivoting improves this family without equating its
   diagonals to singular values or proving a general guarantee.
9. Operator distance isσ₂=1. Frobenius distance is√(1²+0.2²)=√1.04
   ≈1.0198039. Operator norm asks for the largest unit-input output error;
   Frobenius aggregates all entry errors or squared singular tails. They
   constrain different quantities. The same truncated SVD attains both
   objectives, but its achieved errors and allowed perturbation sets differ.
10. The ordinary list is [√2]; the n=2 padded list is [√2,0]. Rank is1 and
    nullspace is span(1,−1). Since√2>0.5, minimum compatible rank is 1.
    Padding's zero scale remains an input-nullspace direction; the ordinary
    list being positive cannot imply a two-dimensional injective map into
    a one-dimensional output. No compatible rank0 map lies within budget.
11. For any ε>0 choose t with0<t<ε, and C=diag(1,t). Then rank(C)=2
    and ‖C−diag(1,0)‖₂=t<ε. Exact dependence is destroyed by arbitrarily
    small perturbations. A positive-radius ball around the rank 1 example
    contains full-rank alternatives; only separate structure could rule
    them out. The effective rank summarizes a resolution, not a proof of
    an upper bound on true exact rank.
12. Ordered scales and σ_r(B)>δ ensure the first r true scales remain
    positive by (3), so rank(A)≥r. Combine with rank(A)≤r to get equality.
    Removing the physical upper bound leaves only rank(A)≥r. Removing
    the perturbation bound leaves only the physical rank(A)≤r; the observed
    scale inequality cannot then transfer to the unknown A.

## Checkpoint

Prove the two min–max formulas and (3) without comparing singular vectors.
Construct the extremal rank-reducing perturbation and explain the strict
threshold boundary. Work the triangular QR counterexample and identify
exactly which inference fails. Then use the browser experiment to compare
an observed matrix's exact rank, its minimum compatible rank, and an
inadmissible cancellation beyond budget. Read the numerical QR project's
rank/range report as a policy statement rather than the theorem derived here.

Read the canonical textbook lesson and experiment (not included in public edition),
connected to the [numerical QR project](../../projects/06_numerical_qr/README.md). Numerical SVD
algorithms, certified algorithm errors, strongly rank-revealing methods,
singular-subspace perturbation bounds, and general PCA remain subsequent
work. This lesson supplies conditional singular-value/rank guarantees; it
does not close those further obligations.

[Previous lesson: numerical elimination](068_numerical_elimination_pivoting_and_backward_error.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever someone (including you) states a rank, a singular value, or "this matrix is low-rank".

1. **Which matrix exactly?** A weight, an update to a weight, a matrix of activations (rows are examples), a Gram matrix? Its shape, its data type, its scale.
2. **Stored or true?** Is the claim about the array in memory, or about something the array estimates? If the second, what is the error between them?
3. **Which norm measures the error?** Operator norm, Frobenius norm, or a bound on each entry? Convert to the operator norm before using this lesson's theorem (`‖E‖₂ ≤ ‖E‖_F ≤ √(mn)·η`).
4. **Where does the budget `δ` come from?** A measurement specification, a quantization step, a proved rounding bound, or a convenient guess? A guess gives a summary, not a guarantee.
5. **What does the whole spectrum look like?** Print or plot all singular values on a log axis before any count. Is there a gap? How wide?
6. **Which threshold produced the count, and is it strict?** Absolute or relative? NumPy's default (`S.max() * max(M, N) * eps`) estimates a rounding scale; it supplies neither a data budget nor a certified SVD error bound.
7. **Does the count change if the threshold moves by a factor of 10 either way?** If yes, report the range, not one number.
8. **Which direction does the guarantee run?** A justified budget certifies "rank at least `r_δ`". For `δ > 0`, the ball cannot give an upper bound smaller than `p`; that needs structure. For `δ = 0`, the rank is exactly `rank(B)`. If `r_δ = p`, the rank is exactly `p`.
9. **Is anyone reading a factorization's diagonal, or individual singular vectors, as if they were singular values?** Neither has the stability that sorted singular values have.

### Where this lives in real systems

Each pointer below was checked by opening the file on 2026-12-08.

- **A relative threshold, stated in code.** [code/11_linear_algebra_lora.py](../../../code/11_linear_algebra_lora.py), line 54: `def numerical_rank(M, rel_tol=1e-6)`, with line 57 `return int((s > rel_tol * s[0]).sum()), s`. A strict comparison against a threshold relative to the largest singular value, the same form as formula (6) with `δ = 10⁻⁶·σ₁`.
- **A count that is stable and a count that is not.** [Chapter 17, section 17.3](../../../tutorial/17_linear_algebra_deeper.md) reports rank 64 for one attention head's query-key product, with the 65th singular value many orders of magnitude below the 64th, and 766 (not 768) for the sum over 12 heads because two singular values fall under the tolerance. The first count would survive any reasonable threshold; the second would not.
- **The SVD and the distance to low rank.** [Chapter 17, section 17.6](../../../tutorial/17_linear_algebra_deeper.md) states the Eckart–Young theorem (this lesson's formula (4) in the operator norm, and lesson 028's Frobenius version) and measures a GPT-2 weight: not low-rank.
- **Low-rank adaptation (LoRA).** [Chapter 17, section 17.9](../../../tutorial/17_linear_algebra_deeper.md) derives LoRA: the update is parameterized by factors `B` and `A` through width `r`, so their exact product has rank at most `r`. A materialized floating-point product can have additional nonzero scales. That is a structural upper bound of the kind question 8 asks for. Line 503 of `code/11_linear_algebra_lora.py` prints the measured rank of a trained update with `numerical_rank(dW)`.
- **Quantization as a perturbation.** [Chapter 17, section 17.11](../../../tutorial/17_linear_algebra_deeper.md) describes rounding a weight as adding an error matrix with small spectral norm. Inequality (3) bounds what that does to every singular value.
- **A test that pins the count.** [code/test_lora.py](../../../code/test_lora.py), line 61: `test_qk_product_rank_at_most_dk`.

Two research uses outside this repository, each read in its primary source today:

- **Is the fine-tuning update low-rank?** Hu and co-authors propose LoRA, which "freezes the pre-trained model weights and injects trainable rank decomposition matrices into each layer", on the hypothesis that "the updates to the weights also have a low 'intrinsic rank' during adaptation"; their Table 6 discussion reports that "a rank as small as one suffices" for the two attention matrices they adapt on their datasets, and their section 7 compares the singular directions of updates learned at different ranks (Sources, item 4). Every one of those statements is about a spectrum, and every measurement of it involves a threshold or a subspace comparison of the kind this lesson treats.
- **How many dimensions does a representation use?** Roy and Vetterli define the *effective rank* of a matrix as the exponential of the Shannon entropy of its normalized singular values (Sources, item 5). Garrido and co-authors apply that measure, under the name RankMe, to the embedding matrices of self-supervised models, and describe it as a way to assess representations "without requiring any labels" (Sources, item 6). Note the clash of names: the original text of this lesson calls the threshold count `r_δ` the "effective rank at scale δ". The two quantities are different (practice problem 6 computes both). Say which one you mean.

### A small investigation

**Question.** A LoRA-style update `ΔW = BA` through width 4 is added to a 64-by-64 matrix `W₀`. What do the three spectra (of `ΔW`, of `W₀`, of `W₀ + ΔW`) show, and does storing the update in 32-bit floats change the measured rank?

**Prediction recorded for the original run, with its unsupported justification corrected.** (a) `ΔW` has exactly 4 singular values above rounding in 64-bit floats, and NumPy's default tolerance reports rank 4. (b) In 32-bit floats the fifth singular value is much larger (32-bit epsilon is about half a billion times 64-bit epsilon) but still below the default tolerance, which uses the 32-bit epsilon, so the default still reports 4. (c) `W₀ + ΔW` has full rank 64: adding a low-rank update does not make the sum low-rank. (d) No singular value of `W₀` moves by more than `‖ΔW‖₂` (Weyl). (e) As a hypothesis for this random draw, at least 56 of the 64 shifts are below one tenth of `‖ΔW‖₂`. This cutoff and count are chosen for this experiment; rank 4 alone does not imply them.

**Method.** `W₀` has independent normal entries scaled by `1/√64`. `B` is 64-by-4 with normal entries scaled by 0.05; `A` is 4-by-64 with normal entries. Compute the three spectra with `np.linalg.svd`; compute `np.linalg.matrix_rank` with its default tolerance; compare the sorted singular values of `W₀` and `W₀ + ΔW` position by position. One seed, fixed before the run.

**Criterion, decided before running.** The prediction is confirmed if: the reported rank of `ΔW` is 4 in both data types; the rank of `W₀ + ΔW` is 64; every shift is at most `‖ΔW‖₂`; and at least 56 of the 64 shifts are below `0.1·‖ΔW‖₂`. Any one failure refutes the corresponding part.

<!-- run:069-20 -->
```python
import numpy as np

rng = np.random.default_rng(2026)
d, r = 64, 4
W0 = rng.normal(size=(d, d)) / np.sqrt(d)         # a stand-in for a frozen pretrained weight
B = rng.normal(size=(d, r)) * 0.05                # d by r
A = rng.normal(size=(r, d))                       # r by d
dW = B @ A                                        # stored approximation to an ideal width-4 update

s0 = np.linalg.svd(W0, compute_uv=False)
sd = np.linalg.svd(dW, compute_uv=False)
s1 = np.linalg.svd(W0 + dW, compute_uv=False)

print("update dW, float64: sigma_4 =", f"{sd[3]:.3e}", " sigma_5 =", f"{sd[4]:.3e}",
      " matrix_rank =", np.linalg.matrix_rank(dW))
dW32 = dW.astype(np.float32)
sd32 = np.linalg.svd(dW32, compute_uv=False)
print("update dW, float32: sigma_4 =", f"{sd32[3]:.3e}", " sigma_5 =", f"{sd32[4]:.3e}",
      " matrix_rank =", np.linalg.matrix_rank(dW32))
print("W0 alone:      matrix_rank =", np.linalg.matrix_rank(W0), "  smallest singular value =", f"{s0[-1]:.3e}")
print("W0 + dW:       matrix_rank =", np.linalg.matrix_rank(W0 + dW), "  smallest singular value =", f"{s1[-1]:.3e}")

bound = sd[0]                                     # operator norm of the update
shift = np.abs(s1 - s0)
print(f"operator norm of dW: {bound:.4f}")
print(f"largest shift of any singular value of W0: {shift.max():.4f}  (at k = {int(shift.argmax()) + 1})")
print(f"smallest shift: {shift.min():.6f}")
print("every shift <= operator norm of dW:", bool(np.all(shift <= bound)))
small = int(np.sum(shift < 0.1 * bound))
print(f"singular values that moved by less than one tenth of the bound ({0.1 * bound:.4f}): {small} of {d}")
print("the five largest shifts:", np.round(np.sort(shift)[::-1][:5], 4))
```
<!-- out:069-20 -->
```text
update dW, float64: sigma_4 = 1.819e+00  sigma_5 = 4.445e-16  matrix_rank = 4
update dW, float32: sigma_4 = 1.819e+00  sigma_5 = 5.079e-08  matrix_rank = 4
W0 alone:      matrix_rank = 64   smallest singular value = 1.083e-02
W0 + dW:       matrix_rank = 64   smallest singular value = 4.457e-03
operator norm of dW: 4.3445
largest shift of any singular value of W0: 2.7207  (at k = 1)
smallest shift: 0.000082
every shift <= operator norm of dW: True
singular values that moved by less than one tenth of the bound (0.4345): 60 of 64
the five largest shifts: [2.7207 1.9774 1.2821 0.6685 0.1814]
```

**Result.** The computed measurements satisfy all five predictions for this draw. `ΔW` has `σ₄ = 1.819` and `σ₅ = 4.445e-16` in 64-bit floats, and `σ₅ = 5.079e-08` in 32-bit floats: the fifth value grew by a factor of about `10⁸` when the storage changed, and the default tolerance, which scales with the epsilon of the data type, reports 4 both times. `W₀ + ΔW` has reported numerical rank 64. The operator norm of the update is `4.3445`; the largest shift is `2.7207`, at `k = 1`; every shift is within the bound. For part (e): 60 of the 64 singular values moved by less than one tenth of the bound. The five largest shifts are `2.7207, 1.9774, 1.2821, 0.6685, 0.1814`: four larger shifts, then a drop in this draw.

**What interlacing does show.** Tao's Exercise 22 (Sources, item 1) gives `σ_(i+j−1)(A+B) ≤ σ_i(A) + σ_j(B)`. For an exact rank-4 update, set `j = 5` to obtain `σ_(i+4)(W₀ + ΔW) ≤ σ_i(W₀)`. Applying it again to `W₀ = (W₀ + ΔW) + (−ΔW)` gives `σ_(i+4)(W₀) ≤ σ_i(W₀ + ΔW)`, for `1 ≤ i ≤ 60`. These compare positions in ordered spectra. They do not imply that at least 56 shifts are below `0.1‖ΔW‖₂`: that would also require information about spectral gaps. A counterexample uses `W₀ = diag(6400, 6300, …, 100)` and an update with four disjoint 8-by-8 diagonal blocks filled with `1/8`, and zeros elsewhere. Each block has rank 1 and norm 1, so the update has rank 4 and norm 1. Computing its spectra gives 32 shifts between approximately `0.124596` and `0.125406`; only 32 shifts are below 0.1. Thus the 60 small shifts above are a measured result, not a rank theorem. For the stored random product, the fifth exact singular value may be nonzero; the corresponding inequality retains that extra term. This lesson quotes the stronger inequality without proving it.

**What would have changed my mind.** A default numerical rank other than 4 would refute the prediction for that data type and draw. It would not, by itself, prove that the tolerance ignores the data type. A computed shift above the computed update norm would require checking sorting, addition rounding, and SVD errors before claiming a contradiction of Weyl. Fewer than 56 small shifts would refute part (e) for this draw. The counterexample above already refutes its former universal justification. This investigation does not establish the ranks of real fine-tuning updates: the ideal update here was built through width 4, and the experiment uses one seed and one size.

### Say it in one minute

"A perturbation is an error matrix E added to a matrix A. Its size is its operator norm, the most it can stretch a unit vector. Weyl's inequality for singular values says that the k-th largest singular value of A plus E differs from the k-th largest of A by at most that size, for every k. The proof never looks at singular vectors: it writes each singular value as a min over subspaces of a max over unit vectors, and the triangle inequality moves each of those by at most the size of E. Two consequences. First, the distance from a matrix to the nearest matrix of rank at most r is its singular value number r plus one. Second, if I hold a matrix B that is within delta of the truth, then every singular value of B that is strictly above delta is certainly nonzero in the truth, so the true rank is at least the number of such values. For a positive budget, every rank from this minimum through the smaller matrix dimension is possible. A zero budget determines the rank exactly, as does a certified minimum equal to that dimension. A numerical rank is therefore a count of singular values above a threshold that I choose. NumPy's default threshold is the largest singular value times the larger dimension times machine epsilon; it estimates a rounding scale, but is not a certified computation-error bound and contains no data-uncertainty bound. So I plot the spectrum on a log axis, state my threshold and where it comes from, and report whether the count survives moving it."

## More practice, fully worked

Work each problem on paper before reading its solution.

### Problem 1 (routine, by hand)

`B = diag(4, 0.5, 0.02)` is observed, with budget `δ = 0.05` in the operator norm. Give the interval for each true singular value, the certified lower bound on the rank, a compatible matrix of minimum rank, and the distance from `B` to the nearest matrix of rank at most 1. Then repeat the count for `δ = 0.02` and `δ = 0.01`.

**Solution.**

1. `σ₁(B) = 4`: interval `[4 − 0.05, 4 + 0.05] = [3.95, 4.05]`.
2. `σ₂(B) = 0.5`: interval `[0.45, 0.55]`.
3. `σ₃(B) = 0.02`: `0.02 − 0.05 = −0.03 < 0`, so the interval is `[0, 0.07]`.
4. Strict tests against `0.05`: `4 > 0.05` yes; `0.5 > 0.05` yes; `0.02 > 0.05` no. `r_δ = 2`. The true rank is at least 2.
5. Minimum-rank compatible matrix: delete the third value. `C = diag(4, 0.5, 0)`, with `‖B − C‖₂ = 0.02 ≤ 0.05`. Rank 2.
6. Distance to rank at most 1: `σ₂(B) = 0.5` by formula (4). Since `0.5 > 0.05`, no matrix of rank 1 is compatible.
7. `δ = 0.02`: the third test is `0.02 > 0.02`, false. `r_δ = 2`. The matrix `C` of step 5 is on the boundary of the ball.
8. `δ = 0.01`: `0.02 > 0.01`, true. `r_δ = 3`. Third interval `[0.01, 0.03]`.

Check: the count can only stay the same or rise as `δ` falls. `2, 2, 3` for `δ = 0.05, 0.02, 0.01`. Consistent.

### Problem 2 (by hand, a perturbation that is not diagonal)

`A = [[2, 2], [−1, 1]]` and `E = [[0.03, 0.04], [0, 0]]`. Compute the singular values of `A` and `‖E‖₂` by hand, and state the interval that Weyl's inequality gives for each singular value of `A + E`.

**Solution.**

1. Columns of `A`: `(2, −1)` and `(2, 1)`.
2. Gram entries: `2·2 + (−1)(−1) = 5`; `2·2 + (−1)·1 = 3`; `2·2 + 1·1 = 5`. So `AᵀA = [[5, 3], [3, 5]]`.
3. Trace 10, determinant `25 − 9 = 16`. Equation `λ² − 10λ + 16 = 0`.
4. Discriminant `100 − 64 = 36`, square root 6. Roots `(10 + 6)/2 = 8` and `(10 − 6)/2 = 2`.
5. `σ₁(A) = √8 = 2√2 ≈ 2.8284`, `σ₂(A) = √2 ≈ 1.4142`. Check: product `√16 = 4`, and `det A = 2·1 − 2·(−1) = 4`.
6. Columns of `E`: `(0.03, 0)` and `(0.04, 0)`. Gram entries: `0.0009`, `0.0012`, `0.0016`.
7. Trace `0.0025`, determinant `0.0009·0.0016 − 0.0012² = 0.00000144 − 0.00000144 = 0`. Roots: `0.0025` and `0`.
8. `‖E‖₂ = √0.0025 = 0.05`. (`E` has one nonzero row, `(0.03, 0.04)`, of length 0.05: a rank-one matrix whose only stretch is that length.)
9. Intervals: `σ₁(A + E)` lies in the exact interval `[2√2 − 1/20, 2√2 + 1/20]`; `σ₂(A + E)` lies in `[√2 − 1/20, √2 + 1/20]`. Four-decimal enclosing intervals, rounded outward, are `[2.7784, 2.8785]` and `[1.3642, 1.4643]`.

Check by computing: `A + E = [[2.03, 2.04], [−1, 1]]` has Gram matrix `[[5.1209, 3.1412], [3.1412, 5.1616]]`, trace `10.2825`, determinant `4.07² = 16.5649`, eigenvalues approximately `8.282516` and `1.999984`, singular values approximately `2.877936` and `1.414208` (six decimal places). Both lie in their intervals. The first moved by about `0.0495`, almost the whole budget; the second moved by about `0.0000056`. The bound is the same for both indices; the actual shifts are not.

### Problem 3 (find and repair the error)

A report says: "The perturbation `E` is 2-by-2 with `‖E‖_F = 0.02`. That error is shared between two singular values, so each singular value of `A + E` is within `0.02/2 = 0.01` of the corresponding singular value of `A`."

**Solution.** The error is the sentence "shared between two singular values". Nothing divides the budget among the indices. Inequality (3) gives the same bound `‖E‖₂` to every `k`, and one singular value can take all of it.

Counterexample: `A = diag(5, 2)`, `E = diag(0, −0.02)`. Then `‖E‖_F = √(0 + 0 + 0 + 0.0004) = 0.02`. `A + E = diag(5, 1.98)`: `σ₂` moved by `0.02`, twice the claimed `0.01`.

Repair: "`‖E‖₂ ≤ ‖E‖_F = 0.02`, so each singular value of `A + E` is within `0.02` of the corresponding singular value of `A`." If the operator norm of `E` is known and smaller than its Frobenius norm, use it for a tighter bound.

### Problem 4 (explain aloud)

A colleague says: "I ran `np.linalg.matrix_rank` on my 512-by-768 matrix of activations and it returned 512, so the representation uses all 512 available dimensions." Explain aloud, in under a minute, what the number does and does not show.

**Model answer.** "The function counts singular values that are strictly above a threshold. You did not pass one, so it used the default: the largest singular value, times 768, times machine epsilon. In 64-bit floats that is about `1.7 × 10⁻¹³` times the largest singular value. So the result says: all 512 computed singular values are above that default threshold. This threshold is not a certified bound on SVD error. It does not say they are above the level of noise in your activations, and it does not say they are of comparable size. A spectrum that falls by ten orders of magnitude would also return 512. To support 'uses all dimensions' you would plot the singular values on a log axis, say what size of singular value you consider negligible and why, and report the count at that threshold, and whether it is stable when the threshold moves. You could also report a smooth measure such as the entropy-based effective rank next to it." (The number `1.7 × 10⁻¹³` is `768 × 2.22 × 10⁻¹⁶`.)

### Problem 5 (coding)

Write `default_tol(S, shape)` that reproduces NumPy's default threshold, and `certified_rank(B, delta, gamma=0.0)` that returns the number of computed singular values of `B` strictly above `delta + gamma` together with those values. Reject negative budgets. Test on `B = diag(5, 0.2, 0.001)`.

**Solution.**

<!-- run:069-21 -->
```python
import numpy as np

def default_tol(S, shape):
    """The default threshold of numpy.linalg.matrix_rank, written out."""
    return S.max() * max(shape) * np.finfo(S.dtype).eps

def certified_rank(B, delta, gamma=0.0):
    """Count computed singular values of B that stay positive under the budget delta + gamma.

    delta: bound on ||A - B||_2 (the data budget).  gamma: bound on the error of each computed value.
    This routine does not validate either bound or certify its own arithmetic.
    Returns (count, computed singular values)."""
    if delta < 0 or gamma < 0:
        raise ValueError("budgets must be nonnegative")
    S = np.linalg.svd(np.asarray(B, dtype=float), compute_uv=False)
    return int(np.sum(S > delta + gamma)), S

B = np.diag([5.0, 0.2, 0.001])
for delta in [0.0, 0.0005, 0.001, 0.01, 5.0]:
    count, S = certified_rank(B, delta)
    print(f"delta = {delta:<6}: count above delta + gamma = {count}")
count, S = certified_rank(B, 0.0005, gamma=0.0005)
print("delta = 0.0005 with gamma = 0.0005:", count)
print("default tol for B:", default_tol(S, B.shape))
print("agrees with matrix_rank:", int(np.sum(S > default_tol(S, B.shape))) == np.linalg.matrix_rank(B))
try:
    certified_rank(B, -1.0)
except ValueError as e:
    print(type(e).__name__ + ":", e)
```
<!-- out:069-21 -->
```text
delta = 0.0   : count above delta + gamma = 3
delta = 0.0005: count above delta + gamma = 3
delta = 0.001 : count above delta + gamma = 2
delta = 0.01  : count above delta + gamma = 2
delta = 5.0   : count above delta + gamma = 0
delta = 0.0005 with gamma = 0.0005: 2
default tol for B: 3.3306690738754696e-15
agrees with matrix_rank: True
ValueError: budgets must be nonnegative
```

Walk through it.

- `default_tol`: one line, the documented formula. `max(shape)` is the larger of the two dimensions; `np.finfo(S.dtype).eps` is the epsilon of the data type of the singular values.
- `certified_rank`: first the input check. A negative budget has no meaning, so the function raises `ValueError` instead of returning a number.
- `np.asarray(B, dtype=float)` converts the input to a 64-bit float array. `S > delta + gamma` is the strict comparison; `np.sum` counts.
- The five budgets give 3, 3, 2, 2, 0, the same counts as the exact-fraction program of the original text (which used the budgets 0, 1/2000, 1/1000, 1/100, 5).
- With `delta = 0.0005` and `gamma = 0.0005` the combined budget is `0.001`, and the third value `0.001` is not strictly above it: the count drops to 2.
- The last check confirms that counting above `default_tol` agrees with `np.linalg.matrix_rank`.
- The `try`/`except` block shows the rejection: the program prints the name of the exception and its message and continues.

What the function does not do: it does not justify `delta` or `gamma`, or validate its own rounded sum and comparisons. The default `gamma=0.0` assumes exact computed scales; it is not a guarantee supplied by NumPy. The returned number is a threshold count. To promote it to a certified lower bound, the caller must justify the data and SVD error bounds and evaluate the strict comparisons reliably, especially near equality. The diagonal example can also be checked against the exact-fraction example above.

### Problem 6 (connects to machine learning)

A nonzero matrix of representations has singular values `σ₁, …, σ_Q` with total `T = Σ_k σ_k > 0`. Roy and Vetterli's effective rank is `erank = exp(H)` with `p_k = σ_k/T` and `H = −Σ_k p_k ln p_k` (with `0·ln 0` taken as 0). Compute `erank` by hand for the spectra "four equal values and four zeros" and "one value 1 and seven values 0.01". Then compare `erank` with the threshold counts at `δ = 0.1` and `δ = 0.001` for four spectra in Python. What does each measure respond to?

**Solution.** The zero matrix is outside this definition: its total is zero, so normalization would require `0/0`. The convention for `0·ln 0` applies only after shares have been defined. First the terms. The numbers `p_k` are nonnegative and add to 1: each is the share of one singular value in the total. `H` is the **Shannon entropy** of those shares, a number that is 0 when one share is 1 and largest, `ln Q`, when all `Q` shares are equal. (Lesson 072 develops entropy; only this formula is needed here.) `exp(H)` turns it back into a count: `Q` equal shares give `exp(ln Q) = Q`.

*Four equal values and four zeros.*

1. Total: `4·1 + 4·0 = 4`. Shares: four of `1/4`, four of `0`.
2. `H = −4·(1/4)·ln(1/4) − 4·0 = −ln(1/4) = ln 4`. (The zero shares contribute 0 by the convention.)
3. `erank = exp(ln 4) = 4`.

*One value 1 and seven values 0.01.*

1. Total: `1 + 7·0.01 = 1.07`.
2. Shares: `1/1.07 ≈ 0.934579` once; `0.01/1.07 ≈ 0.009346` seven times.
3. First term: `−(1/1.07)·ln(1/1.07) ≈ 0.063232` (six decimal places).
4. The seven small terms together: `−7·(0.01/1.07)·ln(0.01/1.07) ≈ 0.305699` (six decimal places).
5. `H ≈ 0.063232 + 0.305699 = 0.368931`.
6. `erank = exp(H) ≈ 1.446` (three decimal places).

<!-- run:069-22 -->
```python
import math

def effective_rank(sigmas):
    """Roy and Vetterli's effective rank: exp of the entropy of the normalized singular values."""
    total = sum(sigmas)
    if total <= 0 or any(s < 0 for s in sigmas):
        raise ValueError("singular values must be nonnegative with a positive total")
    p = [s / total for s in sigmas]                       # p_k = sigma_k / (sum of all sigma)
    entropy = -sum(x * math.log(x) for x in p if x > 0)   # convention: 0 * log 0 = 0
    return math.exp(entropy)

def threshold_rank(sigmas, delta):
    return sum(s > delta for s in sigmas)

spectra = {
    "eight equal values":        [1.0] * 8,
    "four equal, four zero":     [1.0] * 4 + [0.0] * 4,
    "one large, seven small":    [1.0] + [0.01] * 7,
    "halving each time":         [0.5 ** k for k in range(8)],
}
print(f"{'spectrum':26s} erank   count > 0.1   count > 0.001")
for name, sigmas in spectra.items():
    print(f"{name:26s} {effective_rank(sigmas):5.3f}   {threshold_rank(sigmas, 0.1):^11d}   {threshold_rank(sigmas, 0.001):^13d}".rstrip())
try:
    effective_rank([0.0, 0.0])
except ValueError as e:
    print(type(e).__name__ + ":", e)

```
<!-- out:069-22 -->
```text
spectrum                   erank   count > 0.1   count > 0.001
eight equal values         8.000        8              8
four equal, four zero      4.000        4              4
one large, seven small     1.446        1              8
halving each time          3.899        4              8
ValueError: singular values must be nonnegative with a positive total
```

- `effective_rank`: the input must be a nonnegative spectrum with positive total; an all-zero spectrum raises `ValueError`. `total` is the sum of the singular values; `p` the list of shares; `entropy` skips zero shares (`if x > 0`), which implements the convention; the result is `math.exp(entropy)`.
- `threshold_rank`: the strict count of this lesson.
- Row 1 and row 2: all three measures agree (8 and 4) when the spectrum is a block of equal values followed by zeros.
- Row 3: `erank` is `1.446`, the count at `0.1` is 1, the count at `0.001` is 8. The threshold count jumps from 1 to 8 when the line crosses `0.01`; the entropy measure gives one number between them that moves smoothly if the small values grow.
- Row 4 (each value half the one before): `erank` is `3.899`, the counts are 4 and 8.

What each responds to. The threshold count `r_δ` responds to one question, "how many values are above this line?", and it comes with the guarantee of formula (6) when `δ` is a justified budget. The entropy effective rank responds to the shape of the whole spectrum, needs no threshold, and comes with no such guarantee: it is a description, not a certified bound. The two answer different questions, and Garrido and co-authors chose the smooth one for comparing trained models because the hard count "is too rigid for practical scenarios" (Sources, item 6).

### Problem 7 (harder: two changes in a row)

A weight matrix `A` is first rounded (error `E₁`) and then has some entries set to zero (error `E₂`), so the final matrix is `A + E₁ + E₂`. Prove that every singular value has moved by at most `‖E₁‖₂ + ‖E₂‖₂`, and check it on random 5-by-4 matrices.

**Solution.** To show: `|σ_k(A + E₁ + E₂) − σ_k(A)| ≤ ‖E₁‖₂ + ‖E₂‖₂` for every `k`.

1. Let `E = E₁ + E₂`. Inequality (3) gives `|σ_k(A + E) − σ_k(A)| ≤ ‖E‖₂`. (Weyl, with the single perturbation `E`.)
2. It remains to show `‖E₁ + E₂‖₂ ≤ ‖E₁‖₂ + ‖E₂‖₂`. Take any unit vector `x`.
3. `‖(E₁ + E₂)x‖ = ‖E₁x + E₂x‖ ≤ ‖E₁x‖ + ‖E₂x‖`. (Distributive law; triangle inequality for vectors.)
4. `‖E₁x‖ ≤ ‖E₁‖₂` and `‖E₂x‖ ≤ ‖E₂‖₂`. (Operator norm property, unit `x`.)
5. So `‖(E₁ + E₂)x‖ ≤ ‖E₁‖₂ + ‖E₂‖₂` for every unit `x`, and the largest such value, `‖E₁ + E₂‖₂`, obeys the same bound.
6. Chain steps 1 and 5.

An alternative route to the same result: apply inequality (3) twice, first from `A` to `A + E₁`, then from `A + E₁` to `A + E₁ + E₂`, and add the two bounds with the triangle inequality for numbers. Budgets from two sources add; no probabilistic independence is required.

<!-- run:069-23 -->
```python
import numpy as np

rng = np.random.default_rng(8)
A = rng.normal(size=(5, 4))
rounded = np.round(A, decimals=2)                # first operation: round to two decimal places
E1 = rounded - A                                 # measured first error
final = rounded.copy()
removed = np.abs(final) < 0.1
final[removed] = 0.0                             # second operation: zero the small entries
E2 = final - rounded                            # minus the removed value, zero elsewhere
print("entries set to zero:", int(np.sum(removed)))

s = lambda M: np.linalg.svd(M, compute_uv=False)
n1, n2, n12 = np.linalg.norm(E1, 2), np.linalg.norm(E2, 2), np.linalg.norm(E1 + E2, 2)
shift = np.max(np.abs(s(final) - s(A)))
print(f"||E1||_2 = {n1:.4f}   ||E2||_2 = {n2:.4f}   sum = {n1 + n2:.4f}")
print(f"||E1 + E2||_2 = {n12:.4f}   (triangle inequality: at most the sum: {n12 <= n1 + n2})")
print(f"largest shift of a singular value after both changes: {shift:.4f}")
print("shift <= ||E1 + E2||_2 <= ||E1||_2 + ||E2||_2:", bool(shift <= n12 <= n1 + n2))
```
<!-- out:069-23 -->
```text
entries set to zero: 2
||E1||_2 = 0.0072   ||E2||_2 = 0.0500   sum = 0.0572
||E1 + E2||_2 = 0.0537   (triangle inequality: at most the sum: True)
largest shift of a singular value after both changes: 0.0319
shift <= ||E1 + E2||_2 <= ||E1||_2 + ||E2||_2: True
```

- `s = lambda M: np.linalg.svd(M, compute_uv=False)`: a short function that returns the singular values of its argument.
- `rounded = np.round(A, decimals=2)` carries out the first operation. `E1 = rounded − A` measures its error. The mask `abs(final) < 0.1` selects entries for removal; at each selected entry `E2 = −rounded`, and elsewhere `E2 = 0`. The first output line counts the removed entries.
- `n1`, `n2`, `n12` are computed operator norms of the two error arrays and their sum. Their printed values show the triangle bound and the smaller norm of the combined error. The final line checks the singular-value shift against both bounds.
- The algebraic identity is `final = A + E₁ + E₂`. The array subtractions and SVDs also round; this numerical check illustrates the theorem and does not certify the errors of those computations.

The practical reading: the sum of budgets is safe and often pessimistic. If you can measure `‖E₁ + E₂‖₂` directly, that is the tighter bound.

## Notebook

The companion notebook is [pq069_singular_value_perturbations_and_uncertainty_aware_rank.ipynb](../../../notebooks/prereq_steps/pq069_singular_value_perturbations_and_uncertainty_aware_rank.ipynb). It follows this lesson in order. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the 2-by-2 matrix and its perturbation, the number and shapes of the random cases in the Weyl experiment, the ideal product width and the noise level of the spectrum experiment, the budget `δ`, the threshold passed to `matrix_rank`, and the parameter `t` of the triangular family. It draws the six figures of this lesson again from the same figure script, adds a spectrum plot whose noise level and threshold you can move, and ends with five "Try it" exercises with worked answer cells.

## Sources

Every URL below was opened on 2026-12-08, and the cited statement was read on the page.

**Primary sources**

1. Terence Tao, "254A, Notes 3a: Eigenvalues and sums of Hermitian matrices", lecture notes, 12 January 2010, <https://terrytao.wordpress.com/2010/01/12/254a-notes-3a-eigenvalues-and-sums-of-hermitian-matrices/>, accessed 2026-12-08. Names "the Weyl inequalities" for eigenvalues of a sum, states the eigenvalue stability bound `|λ_i(A+B) − λ_i(A)| ≤ ‖B‖_op` and that `A ↦ λ_i(A)` "is Lipschitz continuous on the space of Hermitian matrices", and sets the singular-value forms as Exercise 22: "Establish the Weyl inequality" `σ_(i+j−1)(A+B) ≤ σ_i(A) + σ_j(B)` and the bound `|σ_i(A+B) − σ_i(A)| ≤ ‖B‖_op`. Used for the name and statement of inequality (3) in "Step by step: the perturbation inequality". The proof given in this lesson is the original text's own.
2. NumPy Developers, "`numpy.linalg.matrix_rank`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.linalg.matrix_rank.html>, accessed 2026-12-08. Signature `linalg.matrix_rank(A, tol=None, hermitian=False, *, rtol=None)`; "Return matrix rank of array using SVD method"; the default `tol` "is set to `S.max() * max(M, N) * eps`"; `rtol` "Defaults to `max(M, N) * eps`"; "This default threshold is designed to detect rank deficiency accounting for the numerical errors of the SVD computation"; and the advice to choose "a tolerance near that uncertainty" for uncertain measurements. Used in "Step by step: where the budget comes from", snippets 069-14 and 069-15, and wherever `matrix_rank` is called. The strict comparison `S > tol` was read in the installed NumPy 2.5.4 source (`numpy/linalg/_linalg.py`).
3. NumPy Developers, "`numpy.finfo`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.finfo.html>, accessed 2026-12-08. Defines `eps` as "The difference between 1.0 and the next smallest representable float larger than 1.0" and gives `2**-52`, approximately `2.22e-16`, for 64-bit floats. Used for machine epsilon.
4. Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang and Weizhu Chen, "LoRA: Low-Rank Adaptation of Large Language Models", 2021, <https://arxiv.org/abs/2106.09685> (full text read at <https://ar5iv.labs.arxiv.org/html/2106.09685>), accessed 2026-12-08. Abstract: "freezes the pre-trained model weights and injects trainable rank decomposition matrices into each layer"; section 4.1: "we hypothesize the updates to the weights also have a low 'intrinsic rank' during adaptation" and `W₀ + ΔW = W₀ + BA`; the discussion of Table 6: "a rank as small as one suffices for adapting both"; section 7: a "normalized subspace similarity based on the Grassmann distance" between updates of different rank. Used in the "Why a researcher cares" blocks, "Where this lives in real systems" and the investigation.
5. Olivier Roy and Martin Vetterli, "The effective rank: a measure of effective dimensionality", 15th European Signal Processing Conference (EUSIPCO 2007), Poznań, 3 to 7 September 2007, <https://www.eurasip.org/Proceedings/Eusipco/Eusipco2007/Papers/a5p-h05.pdf>, accessed 2026-12-08. Section 2.1: the singular value distribution `p_k = σ_k/‖σ‖₁`, the convention `0 log 0 = 0`, and Definition 1, `erank(A) = exp{H(p₁, …, p_Q)}` with `H` the Shannon entropy. Used in "Where this lives in real systems" and Problem 6.
6. Quentin Garrido, Randall Balestriero, Laurent Najman and Yann LeCun, "RankMe: Assessing the downstream performance of pretrained self-supervised representations by their rank", 2022, <https://arxiv.org/abs/2210.02885> (full text read at <https://ar5iv.labs.arxiv.org/html/2210.02885>), accessed 2026-12-08. Abstract: assesses representations "without requiring any labels"; section 3.1: the threshold definition of rank "is too rigid for practical scenarios", and the measure used is a "smooth rank measure, originally introduced in (Roy & Vetterli, 2007)". Used in "Why a researcher cares" (budget section), "Where this lives in real systems" and Problems 4 and 6.
7. NumPy Developers, "`numpy.linalg.svd`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html>, accessed 2026-12-08. The singular values are returned "within each vector sorted in descending order"; with `full_matrices=False` a 2D array is factorized as `u @ np.diag(s) @ vh = (u * s) @ vh`. Used in every snippet that calls `np.linalg.svd`, and for the truncation `(U[:, :r] * s[:r]) @ Vt[:r, :]` in snippet 069-09.
8. Python Software Foundation, "`math` — Mathematical functions", Python 3.13 documentation, <https://docs.python.org/3.13/library/math.html>, accessed 2026-12-08. `math.hypot`: "Return the Euclidean norm, `sqrt(sum(x**2 for x in coordinates))`"; `math.ulp`: "Return the value of the least significant bit of the float x". Used in snippets 069-02, 069-17 and 069-18.
9. NumPy Developers, "`numpy.linalg.norm`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html>, accessed 2026-12-08. For a matrix, `ord=2` is the "2-norm (largest sing. value)" and `ord='fro'` (also the default `ord=None`) is the "Frobenius norm". Used wherever a snippet calls `np.linalg.norm(E, 2)` or `np.linalg.norm(E, 'fro')`.
10. NumPy Developers, "`numpy.linalg.qr`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.linalg.qr.html>, accessed 2026-12-08. "Factor the matrix a as qr, where q is orthonormal and r is upper-triangular." The page describes no column pivoting. Used in snippets 069-04, 069-16 and 069-17.
11. Python Software Foundation, "`fractions` — Rational numbers", Python 3.13 documentation, <https://docs.python.org/3.13/library/fractions.html>, accessed 2026-12-08. Constructing a fraction from a float returns one “with exactly the same value”. Used to preserve stored entries in snippets 069-24 and 069-25. The [expressions reference](https://docs.python.org/3.13/reference/expressions.html#binary-arithmetic-operations), also opened 2026-12-08, says `%` “yields the remainder”; used for the integer determinant check.
12. SymPy Developers, "Matrices (linear algebra)", SymPy 1.14.0 documentation, <https://docs.sympy.org/latest/modules/matrices/matrices.html>, accessed 2026-12-08. `rref` returns “reduced row-echelon form of matrix and indices of pivot vars”; the determinant option `domain-ge` uses the “Gaussian elimination method”. Used for exact row reduction and integer determinants in snippets 069-24 and 069-25.

**Secondary sources to expand with**

- Wikipedia, "Weyl's inequality", <https://en.wikipedia.org/wiki/Weyl%27s_inequality> (opened 2026-12-08): a short reference that states the singular-value perturbation bound as `|σ_k(M+Δ) − σ_k(M)| ≤ σ₁(Δ)` and notes that `σ₁(Δ)` is the spectral norm; also the eigenvalue form for Hermitian matrices that it comes from.
- The Notes section of the NumPy `matrix_rank` page (item 2 above): a compact discussion of alternative default thresholds and of when to replace them with a tolerance based on the uncertainty of your data.
- [Chapter 17](../../../tutorial/17_linear_algebra_deeper.md) of the main tutorial: rank, the SVD and LoRA measured on real GPT-2 and DistilBERT weights, with the code in `code/11_linear_algebra_lora.py`.

**Unverified**

- Standard textbooks treat this material (for example the perturbation theory chapters of Golub and Van Loan, *Matrix Computations*, and of Trefethen and Bau, *Numerical Linear Algebra*). They were not opened for this layer, so no statement here rests on them and no section or theorem number is given.
- The attribution of the eigenvalue inequality to Hermann Weyl's 1912 paper was seen only as a reference note on the Wikipedia page, not in the paper itself. The lesson uses the name as the original text and Tao's notes do and gives no date for it.
- The browser lab (`lab069`) was not run. The "Step by step" part for that section computes the lab's two families from their formulas; it does not check what the lab displays.
- The original text's link to the "canonical textbook lesson and experiment" was not opened.

[Previous lesson: numerical elimination](068_numerical_elimination_pivoting_and_backward_error.md) · [Course map](../../COURSE_MAP.md)
