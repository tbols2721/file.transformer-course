# 070 Constructing an SVD: bidiagonal reduction and Jacobi iteration

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each formula, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it. Five words are used from the start, so here they are in one line each. A matrix `Q` is **orthogonal** when it is square and `QᵀQ = I`; multiplying by it keeps every length and every angle, so it is a rotation, a reflection, or a mix of the two. A **reflection** flips space across a mirror; a **rotation** turns it. The **Gram matrix** of a matrix `C` is `CᵀC`, the table whose entry in row `i` and column `j` is the dot product of column `i` of `C` with column `j` of `C`. A **singular value decomposition** (SVD) of `A` is a way of writing `A = UΣVᵀ` with `U` and `V` orthogonal and `Σ` zero except for nonnegative numbers on its diagonal, the **singular values**; lesson 028 proved that one exists, and this lesson shows how to build one by steps a computer can carry out.

## Prerequisites

Review [022's inner products](../../lessons/03_linear_algebra/022_dot_products_norms_and_projections.md), [025's bases and rank](../../lessons/03_linear_algebra/025_spaces_bases_rank_and_nullspace.md), [028's exact SVD](../../lessons/03_linear_algebra/028_symmetric_matrices_and_svd.md), [037's completeness and subsequences](../../lessons/05_calculus/037_real_numbers_sequences_and_completeness.md), and [047's finite-dimensional subsequence and spectral arguments](../../lessons/05_calculus/047_hessians_extrema_and_the_spectral_theorem.md). [063](../../lessons/07_scientific_python/063_floating_point_rounding_and_error.md) supplies the scoped rounding model; [064](../../lessons/07_scientific_python/064_numpy_dtypes_ownership_and_numerical_contracts.md) supplies representation and ownership contracts. [067](067_numerical_orthogonality_householder_qr_and_least_squares.md) derives real Householder reflectors, and [068](068_numerical_elimination_pivoting_and_backward_error.md) separates arithmetic hypotheses from measured residuals. [069](069_singular_value_perturbations_and_uncertainty_aware_rank.md) proves singular-value perturbation and interprets uncertain rank.

We work over the real field with an m-by-n matrix A, m,n≥1. Complex SVD uses conjugate transposes and complex rotations and is not obtained by silently using these real formulas. Exact-arithmetic statements apply to rank-deficient, tall, square, and wide matrices. A finite floating-point implementation needs an additional convergence, normalization, tolerance, and failure contract.

## Learning goals

Derive an upper bidiagonal reduction by left and right Householder transformations, with all shapes and accumulation orders. Construct a one-sided maximal-pivot Jacobi iteration that makes column inner products small. Prove its exact off-diagonal-energy contraction, then use a joint subsequence to construct an SVD without asserting convergence of every singular-vector iterate. Handle zero columns, full/thin/compact factors, sorting, wide matrices, and repeated values. Interpret finite caps, tolerances, diagnostic defects, and rank policies separately from the exact limiting theorem.

## Mental model

The SVD chooses orthonormal input directions and orthonormal output directions so that A acts as separate nonnegative scalings. To discover those directions, we first may simplify A through length-preserving coordinate changes. Then we repeatedly mix pairs of columns until they become orthogonal. Orthogonal nonzero columns can be normalized into output directions; their lengths supply the scalings.

The pairwise iteration has an exact quantity that decreases geometrically. That does not automatically make every coordinate basis converge, especially when some scales repeat. The proof needs only a suitable limit along a subsequence. A capped float64 program computes a finite candidate whose reconstruction, orthogonality, and stopping evidence must be inspected independently.

## Speaking the language

| Notation or term | Spoken reading | Meaning here |
| --- | --- | --- |
| `A=UΣVᵀ` | “A equals U sigma V transpose” | Full real SVD; U m-by-m and V n-by-n orthogonal, Σ m-by-n nonnegative rectangular diagonal. |
| `p=min(m,n)` | “p is the smaller dimension” | Number of entries in the usual rectangular singular-value list, including zeros. |
| `r=rank(A)` | “r is the rank of A” | Number of positive singular values in exact arithmetic. |
| upper bidiagonal | “diagonal and first superdiagonal only” | Entries can be nonzero at (i,i) and (i,i+1), within the rectangular shape. |
| `B=U_Lᵀ A V_R` | “B equals U left transpose A V right” | Orthogonal two-sided reduction. |
| `C_k=A V_k` | “C sub k equals A V sub k” | Current columns in one-sided Jacobi; V_k n-by-n orthogonal. |
| `G_k=C_kᵀC_k` | “G sub k is the Gram matrix” | n-by-n symmetric positive semidefinite column-inner-product matrix. |
| `g_pq` | “g sub p q” | Dot product of current columns p and q. |
| `α`, `β`, `γ` | “alpha,” “beta,” “gamma” | Two selected column squared lengths and their mutual inner product. |
| `τ=(β−α)/(2γ)` | “tau equals beta minus alpha over two gamma” | Dimensionless rotation parameter, defined when γ≠0. |
| `t`, `c`, `s` | “t,” “cosine,” “sine” | t=s/c; c²+s²=1 in the exact rotation. |
| plane rotation J | “rotation in the p q plane” | Identity except for a two-by-two orthogonal block. |
| `ℰ_k=Σ_(i≠j)g_ij²` | “script E sub k, the off-diagonal energy” | Sum over ordered pairs, so each symmetric pair is counted twice. |
| `h_k=√ℰ_k` | “off-diagonal Frobenius norm” | A Gram-scale quantity; its units are squared input-entry units. |
| subsequence | “a selected infinite sequence of iterates” | Indices increase; convergence along it need not mean the whole sequence converges. |
| cap | “maximum permitted number of rotations” | An implementation stopping limit, not a proof of convergence at that limit. |

“One-sided” means rotating the columns on the right while recovering left directions by normalization. It does not mean that an SVD has only one orthogonal factor. “Bidiagonal” does not mean diagonal: an additional iteration still has work to do. A repeated singular value defines a subspace with multiple allowed orthonormal bases, not a uniquely identified collection of vector signs and angles.

## Two-sided Householder transformations produce a bidiagonal matrix

At step k, first reflect rows k through m to remove entries below A's current (k,k) position. As in lesson 067, the embedded left reflector H_k is m-by-m, fixes rows before k, and is symmetric orthogonal. A zero active column uses the identity branch. After this left operation, reflect columns k+1 through n to remove the current row-k entries beyond (k,k+1). The embedded right reflector K_k is n-by-n and fixes columns through k. For a row vector xᵀ, `xᵀH=(Hx)ᵀ` because a real Householder H is symmetric, so the same axis-mapping construction applies on the right.

At the start of step k, earlier rows have nonzeros only on their diagonal and superdiagonal, whose column indices are at most k. Their suffix from column k+1 onward is zero, so the right reflection preserves them. Earlier columns have zero entries in active rows; the left reflection preserves those zeros. The right reflection excludes column k and therefore preserves the zeros just made below its diagonal. This proves the bidiagonal structure by induction.

Let q=min(m,n). Apply each available left H_k and right K_k, skipping a right operation when its suffix is empty. The order is

```text
B=H_q⋯H₁ A K₁⋯K_q,
U_L=H₁⋯H_q,     V_R=K₁⋯K_q,
B=U_Lᵀ A V_R,     A=U_L B V_Rᵀ.
```

An absent K_k is the identity. Accumulate `U_L←U_L H_k` and `V_R←V_R K_k`: both products grow on their right. An implementation that updates only B but omits a corresponding accumulator may still produce a plausible bidiagonal matrix, yet cannot reconstruct A. This is a transform-bookkeeping defect, separate from roundoff.

For m≥n, upper bidiagonal B has n diagonal positions, n−1 superdiagonal positions, and zero rows below row n. For m<n, it has m diagonal positions and potentially m superdiagonal positions: the last active row can have a nonzero at (m,m+1). All columns beyond m+1 are zero under this convention. Some libraries choose a lower bidiagonal convention for wide matrices; that is a different legitimate reduction with different shapes and operation order. State the convention instead of treating a square sketch as universal.

### Step by step: one reflector by hand, then the whole reduction and what it is for

The section above describes a procedure in words and indices. This part does three things. It builds one Householder reflector on two numbers. It explains the bookkeeping (`H` on the left, `K` on the right, what "accumulate" means). Then it runs the procedure on three shapes and says what the result is good for.

**Say it aloud.** Read `H_k` as "H sub k", by meaning "the k-th left reflector". Read `K_k` as "K sub k", "the k-th right reflector". Read `B = H_q⋯H₁ A K₁⋯K_q` as "B equals H q through H one, times A, times K one through K q"; by meaning: "apply the left reflectors to the rows of A in order one, two, up to q, and the right reflectors to its columns in the same order". Read `U_L ← U_L H_k` as "U L becomes U L times H k". The arrow means "replace the stored value by". Read `B = U_Lᵀ A V_R` as "B equals U L transpose, A, V R". Do not say "B is diagonal": a **bidiagonal** matrix has two diagonals that may be nonzero, the main diagonal (positions `(i, i)`) and the one directly above it (positions `(i, i+1)`), called the **superdiagonal**.

**How to think about it.** Ask these questions in order.

1. *What kind of object is a Householder reflector?* A square matrix `H` that reflects space across a mirror plane through the origin. It is orthogonal (`HᵀH = I`) and symmetric (`Hᵀ = H`), so applying it twice returns the vector you started with.
2. *What is it used for here?* One job: given a vector `x`, pick the mirror so that `Hx` lies along the first axis. Then every entry of `Hx` after the first is 0. That is how zeros are made.
3. *What does multiplying on the left do, and on the right?* `HA` replaces each **column** of `A` by `H` times that column: it mixes rows. `AK` replaces each **row** of `A` by that row times `K`: it mixes columns.
4. *What is fixed and what varies?* The matrix `A` is given. The step number `k` runs from 1 to `q = min(m, n)`. At step `k` the left reflector touches only rows `k` to `m`, and the right reflector touches only columns `k+1` to `n`.
5. *What stays the same throughout?* The singular values. `B` and `A` have the same singular values because orthogonal factors do not change lengths. The entries change completely.
6. *What is it not saying?* It does not say `B` holds the singular values. Its entries can be negative, and its columns are still not perpendicular.

**By hand, every step.** Build the reflector that sends `x = (3, 4)` to the first axis.

1. Length of `x`: `√(3² + 4²) = √(9 + 16) = √25 = 5`.
2. Choose the target on the first axis with the same length. There are two candidates, `(5, 0)` and `(−5, 0)`. Lesson 067's rule: take the sign opposite to the first entry of `x`. The first entry is `+3`, so the target is `(−5, 0)`. (The reason for the rule: the next step subtracts, and subtracting numbers of opposite sign never cancels digits.)
3. The mirror's normal direction is `v = x − target = (3 − (−5), 4 − 0) = (8, 4)`.
4. `vᵀv = 8² + 4² = 64 + 16 = 80`.
5. The reflector is `H = I − 2vvᵀ/(vᵀv)`. The matrix `vvᵀ` has entries `v_i v_j`: `[[64, 32], [32, 16]]`. Multiply by `2/80 = 1/40`: `[[64/40, 32/40], [32/40, 16/40]] = [[8/5, 4/5], [4/5, 2/5]]`.
6. Subtract from the identity: `H = [[1 − 8/5, −4/5], [−4/5, 1 − 2/5]] = [[−3/5, −4/5], [−4/5, 3/5]]`.
7. Check `Hx`: first entry `(−3/5)(3) + (−4/5)(4) = −9/5 − 16/5 = −25/5 = −5`. Second entry `(−4/5)(3) + (3/5)(4) = −12/5 + 12/5 = 0`. So `Hx = (−5, 0)`: the second entry is now zero and the length is still 5.

That `H` is the block the next section calls "the first two-by-two block". "Embedded" means: put this small block inside a larger identity matrix so that it acts on the chosen rows and leaves the others alone.

Now the right-hand version. For a row, write the row as `xᵀ`. Because `H` is symmetric, `xᵀH = (Hx)ᵀ`: the row times `H` is the transpose of `H` times the column. So the same recipe that clears a column from the left clears a row from the right.

The order of the bookkeeping. Suppose two left steps and one right step were done: `B = H₂H₁AK₁`. To undo them, multiply on the left by `H₁H₂` (each `H` is its own inverse, and the last one applied must be undone first) and on the right by `K₁` (again its own inverse): `H₁H₂ B K₁ = A`. So `U_L = H₁H₂` and `V_R = K₁`, and `A = U_L B V_Rᵀ`. With two right steps the identity is `B = H₂H₁AK₁K₂`. Undo it as `H₁H₂ B K₂K₁ = A`: the adjacent `H₂H₂`, then `H₁H₁`, and the adjacent `K₂K₂`, then `K₁K₁`, cancel to identities. Thus `V_R = K₁K₂` and `V_Rᵀ = K₂K₁`; transposition reverses the product. Each new `H_k` is appended on the right of `U_L`, and each new `K_k` on the right of `V_R`. That is the meaning of "both products grow on their right".

**In Python, line by line.** First the single reflector, in exact fractions so that no rounding appears.

<!-- run:070-01 -->
```python
from fractions import Fraction as F

def reflector(x, target):
    """The Householder matrix H = I - 2 v v^T / (v^T v) with v = x - target. It sends x to target."""
    v = [xi - ti for xi, ti in zip(x, target)]
    vtv = sum(vi * vi for vi in v)
    n = len(x)
    return [[(1 if i == j else 0) - 2 * v[i] * v[j] / vtv for j in range(n)] for i in range(n)]

def apply(H, x):
    return [sum(H[i][j] * x[j] for j in range(len(x))) for i in range(len(H))]

x = [F(3), F(4)]
target = [F(-5), F(0)]                 # same length as x (5), on the first axis, opposite sign to x[0]
H = reflector(x, target)
print("v = x - target =", [str(a - b) for a, b in zip(x, target)])
print("H =", [[str(e) for e in row] for row in H])
print("H x =", [str(e) for e in apply(H, x)])
print("H (H x) =", [str(e) for e in apply(H, apply(H, x))], "  (reflecting twice returns x)")
HtH = [[sum(H[k][i] * H[k][j] for k in range(2)) for j in range(2)] for i in range(2)]
print("H^T H =", [[str(e) for e in row] for row in HtH], "  (H is orthogonal)")
y = [F(1), F(2)]
print("length squared of y:", sum(e * e for e in y), "  of H y:", sum(e * e for e in apply(H, y)))
```
<!-- out:070-01 -->
```text
v = x - target = ['8', '4']
H = [['-3/5', '-4/5'], ['-4/5', '3/5']]
H x = ['-5', '0']
H (H x) = ['3', '4']   (reflecting twice returns x)
H^T H = [['1', '0'], ['0', '1']]   (H is orthogonal)
length squared of y: 5   of H y: 5
```

Reading it: `reflector` is step 3 to step 6 above; the nested list comprehension builds entry `(i, j)` as "identity entry minus `2 v_i v_j / vᵀv`". The output repeats the hand result. The last two lines check the two properties used later: `HᵀH = I`, and a different vector `y = (1, 2)` keeps its squared length 5.

Now the whole reduction, for any shape, in NumPy. `B[k:, k]` is "column `k`, from row `k` down" and `B[k, k + 1:]` is "row `k`, from column `k + 1` to the end" (Python counts from 0, so its `k = 0` is the lesson's `k = 1`).

Before reading `house`, define `np.copysign(a, b)`: it returns the magnitude of `a` with the sign of `b` (Sources, item 10). It distinguishes signed zeros: `np.copysign(-3.0, +0.0)` returns `3.0`, and `np.copysign(-3.0, -0.0)` returns `-3.0`. Thus `-np.copysign(norm, x[0])` chooses a target opposite to the represented sign of the first entry, including its sign when zero. `math.copysign` later uses the same convention (Sources, item 3).

<!-- run:070-03 -->
```python
import numpy as np

def house(x):
    """Householder matrix that sends x to (-sign(x[0]) * ||x||, 0, ..., 0); identity if x is zero."""
    norm = np.linalg.norm(x)
    if norm == 0.0:
        return np.eye(len(x))
    target = np.zeros(len(x))
    target[0] = -np.copysign(norm, x[0])
    v = x - target
    return np.eye(len(x)) - 2.0 * np.outer(v, v) / (v @ v)

def bidiagonalize(A):
    """Return U_L, B, V_R with B = U_L^T A V_R upper bidiagonal and U_L, V_R orthogonal."""
    m, n = A.shape
    B = A.astype(float).copy()
    U_L, V_R = np.eye(m), np.eye(n)
    for k in range(min(m, n)):
        H = np.eye(m)
        H[k:, k:] = house(B[k:, k])              # acts on rows k..m-1, built from column k
        B = H @ B
        U_L = U_L @ H                            # accumulate on the right
        if k + 1 < n:
            K = np.eye(n)
            K[k + 1:, k + 1:] = house(B[k, k + 1:])   # acts on columns k+1..n-1, built from row k
            B = B @ K
            V_R = V_R @ K
    return U_L, B, V_R

np.set_printoptions(precision=4, suppress=True)
for A in [np.array([[3.0, 0, 5], [4, 5, 0], [0, 0, 5]]),
          np.array([[4.0, 0, 2], [1, 3, 0], [0, 1, 1], [2, 1, 3]]),
          np.array([[1.0, 2, 3, 4], [5, 6, 7, 9]])]:
    U_L, B, V_R = bidiagonalize(A)
    print("shape", A.shape, "-> B =")
    print(np.round(B, 4) + 0.0)
    outside = B.copy()
    for i in range(min(B.shape)):
        outside[i, i] = 0.0
        if i + 1 < B.shape[1]:
            outside[i, i + 1] = 0.0
    print("  every entry outside the two diagonals is below 1e-12 in size:", bool(np.abs(outside).max() < 1e-12))
    print("  singular values of A:", np.linalg.svd(A, compute_uv=False))
    print("  singular values of B:", np.linalg.svd(B, compute_uv=False))
    print("  U_L B V_R^T equals A to 1e-12:", bool(np.linalg.norm(A - U_L @ B @ V_R.T) < 1e-12),
          "  nonzero entries: A", int(np.count_nonzero(A)), " B", int(np.sum(np.abs(B) > 1e-12)))
```
<!-- out:070-03 -->
```text
shape (3, 3) -> B =
[[-5.  5.  0.]
 [ 0. -3. -4.]
 [ 0.  0. -5.]]
  every entry outside the two diagonals is below 1e-12 in size: True
  singular values of A: [7.727  6.1483 1.5787]
  singular values of B: [7.727  6.1483 1.5787]
  U_L B V_R^T equals A to 1e-12: True   nonzero entries: A 5  B 5
shape (4, 3) -> B =
[[-4.5826  3.244   0.    ]
 [ 0.      2.3813 -0.9007]
 [ 0.      0.      2.8274]
 [ 0.      0.      0.    ]]
  every entry outside the two diagonals is below 1e-12 in size: True
  singular values of A: [5.8081 3.0328 1.7516]
  singular values of B: [5.8081 3.0328 1.7516]
  U_L B V_R^T equals A to 1e-12: True   nonzero entries: A 9  B 5
shape (2, 4) -> B =
[[-5.099  13.6846  0.      0.    ]
 [ 0.     -2.7291 -0.532   0.    ]]
  every entry outside the two diagonals is below 1e-12 in size: True
  singular values of A: [14.8272  1.0749]
  singular values of B: [14.8272  1.0749]
  U_L B V_R^T equals A to 1e-12: True   nonzero entries: A 8  B 4
```

What to read in the output. The 3-by-3 case reproduces the matrix `B` of the next section. The 4-by-3 case shows a zero fourth row ("zero rows below row `n`"). The 2-by-4 case has nonzeros at `(1,1), (1,2), (2,2), (2,3)` and a zero fourth column, as the last paragraph of the section says. In every case the singular values of `B` equal those of `A`, and `U_L B V_Rᵀ` gives `A` back.

**What bidiagonalization is for.** Look at the count of nonzero entries on the 4-by-3 line: `A` has 9, `B` has 5. A bidiagonal matrix with `n` columns has at most `n` diagonal entries and `n − 1` superdiagonal entries, `2n − 1` numbers, however many rows it has. For a 1000-by-1000 matrix that is 1,999 numbers instead of 1,000,000. The reduction takes a fixed number of steps (`q` left reflections and at most `q` right ones); nothing in it iterates or needs a stopping test. Specialized bidiagonal SVD solvers exploit the diagonal and superdiagonal representation. For example, LAPACK's `DBDSQR` stores these in arrays of lengths `n` and `n − 1` (Sources, item 12). Computing singular vectors also needs storage and updates for their factors. The dense one-sided Jacobi routines below generally fill entries outside the two diagonals, so applying them to `B` does not by itself give this saving per iteration. LAPACK's standard path uses a reduction followed by a specialized bidiagonal solver (Sources, item 2). Why not reduce all the way to diagonal in a fixed number of steps? Try it: a right reflector that started at column `k` instead of `k + 1` would mix column `k` with the later columns and put nonzeros back below the diagonal, as worked solution 1 says. One extra diagonal is the price of this finite reduction procedure.

**Common mistake.** Updating `B` and forgetting an accumulator, or accumulating on the wrong side (`U_L = H @ U_L`). The matrix `B` still looks right. The mistake shows only when you test `U_L B V_Rᵀ` against `A`. The section "Python: verify both reduction accumulators exactly" and its step-by-step part below run that test.

**Common mistake.** Reading the entries of `B` as singular values. In the 3-by-3 output the diagonal of `B` is `−5, −3, −5`; the singular values are `7.727, 6.1483, 1.5787`.

**Why a researcher cares.** NumPy's ordinary dense SVD path includes a bidiagonal reduction. It need not be the first stage: for a very tall matrix the driver can first use QR to reduce the dimensions (Sources, item 2). NumPy's page says "The decomposition is performed using LAPACK routine `_gesdd`" (Sources, item 1). Knowing this tells you what you are paying for: a full dense decomposition path, even if you later keep only the three largest singular values.

## Worked reduction: nontrivial left and right transformations

Use

```text
A=[3 0 5].
  [4 5 0]
  [0 0 5]
```

The first active column (3,4,0) has norm five. The opposite-sign left reflection has first two-by-two block `[[-3/5,−4/5],[−4/5,3/5]]` and fixes coordinate three. It produces rows (−5,−4,−3), (0,3,−4), (0,0,5).

The first row's remaining suffix is (−4,−3), also of length five. Its opposite-sign right reflector has block `[[-4/5,−3/5],[−3/5,4/5]]` on columns two and three. Multiplication gives

```text
[−5  5  0].
[ 0  0 −5]
[ 0 −3  4]
```

The second left reflector maps (0,−3) to (−3,0); its active block exchanges the two coordinates. The second right reflector flips the final column, mapping the row-two suffix 4 to −4. Finally the third left reflector flips its active coordinate. The final upper bidiagonal matrix is

```text
B=[−5  5  0].
  [ 0 −3 −4]
  [ 0  0 −5]
```

Negative bidiagonal entries are allowed; they are not singular values. The exact accumulated U_L and V_R recover the original A. Bidiagonalization preserves singular values because both coordinate changes are orthogonal, but it has not yet made B's columns orthogonal: the superdiagonal still couples them.

This hand route uses the exact leading zero at the second left reflection, with the positive-zero sign convention. In a floating-point reduction, that entry can instead be a tiny negative represented number, so the declared copysign rule chooses another legitimate target and changes some bidiagonal signs. Preserve the represented sign rather than snapping a small entry to zero to force the rational fixture. Computed hand checks should compare bidiagonal magnitudes and structure, both accumulated factors' orthogonality, and complete reconstruction; the exact signed rational proof remains a separate check. A different signed B can therefore pass those computed checks without being a literal match to this signed example.

### Step by step: the worked reduction, one transformation at a time

**Say it aloud.** Read "the first active column (3,4,0)" as "the part of column one from row one down". "Active" means "the part this step is allowed to touch". Read "suffix" as "the rest of the row, after the entries this step must keep". Say the five transformations in order: "H one on the left, K one on the right, H two on the left, K two on the right, H three on the left."

**How to think about it.**

1. *What is the goal of each left step?* Zeros below the diagonal in one column.
2. *What is the goal of each right step?* Zeros to the right of the superdiagonal in one row.
3. *What must each step not destroy?* The zeros already made. Check this after every step.
4. *How do I check a whole step at once?* The sum of the squares of all entries must not change, because orthogonal transformations preserve lengths.

**By hand, every step.**

*Step 1, left (`H₁`).* The active column is `(3, 4, 0)`. Its length is `√(9 + 16 + 0) = 5`. Only the first two entries are nonzero, so the reflector is the 2-by-2 block built above, `[[−3/5, −4/5], [−4/5, 3/5]]`, acting on rows 1 and 2, with row 3 untouched. `H₁A` replaces the rows by combinations of the old rows:

```text
new row 1 = (−3/5)(3, 0, 5) + (−4/5)(4, 5, 0) = (−9/5 − 16/5,  0 − 4,  −3 + 0) = (−5, −4, −3)
new row 2 = (−4/5)(3, 0, 5) + ( 3/5)(4, 5, 0) = (−12/5 + 12/5, 0 + 3,  −4 + 0) = ( 0,  3, −4)
new row 3 = (0, 0, 5)                                                              unchanged
```

Column 1 is now `(−5, 0, 0)`.

*Step 1, right (`K₁`).* Row 1 is `(−5, −4, −3)`. Keep `−5` (diagonal). The suffix is `(−4, −3)`, of length `√(16 + 9) = 5`. Its first entry is negative, so the target is `(+5, 0)`. Then `v = (−4 − 5, −3 − 0) = (−9, −3)`, `vᵀv = 81 + 9 = 90`, `vvᵀ = [[81, 27], [27, 9]]`, times `2/90 = 1/45` gives `[[9/5, 3/5], [3/5, 1/5]]`, and the block is `I` minus that: `[[−4/5, −3/5], [−3/5, 4/5]]`. It acts on columns 2 and 3. Each row's last two entries `(y, z)` become `(−4y/5 − 3z/5, −3y/5 + 4z/5)`:

```text
row 1: (−4, −3) → (16/5 + 9/5,  12/5 − 12/5) = (5, 0)
row 2: ( 3, −4) → (−12/5 + 12/5, −9/5 − 16/5) = (0, −5)
row 3: ( 0,  5) → (0 − 3,        0 + 4)       = (−3, 4)
```

The matrix is now rows `(−5, 5, 0)`, `(0, 0, −5)`, `(0, −3, 4)`. Column 1 was not touched, so its zeros survived.

*Step 2, left (`H₂`).* The active column is column 2 from row 2 down: `(0, −3)`, length 3. The first entry is an exact zero; the convention treats its sign as positive, so the target is `(−3, 0)`. `v = (0 − (−3), −3 − 0) = (3, −3)`, `vᵀv = 18`, `vvᵀ = [[9, −9], [−9, 9]]`, times `2/18 = 1/9` gives `[[1, −1], [−1, 1]]`, and `I` minus that is `[[0, 1], [1, 0]]`: the block that exchanges rows 2 and 3. Rows: `(−5, 5, 0)`, `(0, −3, 4)`, `(0, 0, −5)`.

The matrix already has upper bidiagonal structure after `H₂`. The fixed loop still applies the remaining nonempty reflectors, even when their active vector has only one entry. In one dimension a nonzero `x` has target `−x`, so `v = 2x` and `H = 1 − 2v²/v² = −1`. These last two steps change signs without making new zeros. A routine could skip these scalar reflections and still return a valid bidiagonalization, provided its accumulators match that choice.

*Step 2, right (`K₂`).* Row 2's suffix after its diagonal position starts at the superdiagonal position `(2, 3)` and contains the single number `4`. A 1-by-1 reflector with target `−4` is the number `−1`: column 3 changes sign. Rows: `(−5, 5, 0)`, `(0, −3, −4)`, `(0, 0, 5)`. (Row 1 has a 0 in column 3, so it does not change. That is the induction argument in the section above, seen on numbers.)

*Step 3, left (`H₃`).* The active column is the single number `5`; target `−5`; the reflector is `−1` on row 3. Rows: `(−5, 5, 0)`, `(0, −3, −4)`, `(0, 0, −5)`. This is `B`.

*Check.* Sum of squares of `A`: `9 + 25 + 16 + 25 + 25 = 100`. Sum of squares of `B`: `25 + 25 + 9 + 16 + 25 = 100`.

**In Python, line by line.** Each `multiply` below is one transformation; `multiply(h1, a)` is `H₁A` (left) and `multiply(stage, k1)` is the current matrix times `K₁` (right).

<!-- run:070-02 -->
```python
from fractions import Fraction as F

def matrix(rows):
    return [[F(x) for x in row] for row in rows]
def transpose(a):
    return [list(col) for col in zip(*a)]
def multiply(a, b):
    return [[sum(x * y for x, y in zip(row, col)) for col in zip(*b)] for row in a]
def show(name, a):
    print(name)
    for row in a:
        print("   ", "  ".join(f"{str(x):>5}" for x in row))

a = matrix([[3, 0, 5], [4, 5, 0], [0, 0, 5]])
h1 = matrix([[F(-3, 5), F(-4, 5), 0], [F(-4, 5), F(3, 5), 0], [0, 0, 1]])
k1 = matrix([[1, 0, 0], [0, F(-4, 5), F(-3, 5)], [0, F(-3, 5), F(4, 5)]])
h2 = matrix([[1, 0, 0], [0, 0, 1], [0, 1, 0]])
k2 = matrix([[1, 0, 0], [0, 1, 0], [0, 0, -1]])
h3 = matrix([[1, 0, 0], [0, 1, 0], [0, 0, -1]])

show("A", a)
stage = multiply(h1, a);      show("after H1 on the left (column 1 cleared below the diagonal)", stage)
stage = multiply(stage, k1);  show("after K1 on the right (row 1 cleared beyond the superdiagonal)", stage)
stage = multiply(h2, stage);  show("after H2 on the left (column 2 cleared below the diagonal)", stage)
stage = multiply(stage, k2);  show("after K2 on the right (sign of column 3 flipped)", stage)
stage = multiply(h3, stage);  show("after H3 on the left (sign of row 3 flipped): this is B", stage)

def frob2(m):
    return sum(x * x for row in m for x in row)
print("sum of squares of all entries: A", frob2(a), "  B", frob2(stage))
```
<!-- out:070-02 -->
```text
A
        3      0      5
        4      5      0
        0      0      5
after H1 on the left (column 1 cleared below the diagonal)
       -5     -4     -3
        0      3     -4
        0      0      5
after K1 on the right (row 1 cleared beyond the superdiagonal)
       -5      5      0
        0      0     -5
        0     -3      4
after H2 on the left (column 2 cleared below the diagonal)
       -5      5      0
        0     -3      4
        0      0     -5
after K2 on the right (sign of column 3 flipped)
       -5      5      0
        0     -3     -4
        0      0      5
after H3 on the left (sign of row 3 flipped): this is B
       -5      5      0
        0     -3     -4
        0      0     -5
sum of squares of all entries: A 100   B 100
```

**Picture.** Look first at the top left grid: the starting matrix, with the two entries that must go (the 4 below the diagonal and the 5 in the corner) drawn dotted orange. Then follow the grids in reading order. In each one, a green hatched cell is a zero that this step made; blue cells are the positions a bidiagonal matrix is allowed to fill. Notice the third grid: the right step cleared the corner but put a `−3` below the diagonal in column 2. That is expected: column 2 has not had its left step yet. The picture shows that after `H₂` every orange cell is gone, and that the last two steps change only signs.

![Six grids showing the 3-by-3 matrix after each Householder transformation, ending in an upper bidiagonal matrix](../../figures/070_bidiagonal_steps.png)

**Common mistake.** Forcing the computed `B` to match this signed `B`. The NumPy run in the previous part did reproduce `−5, 5, −3, −4, −5`, but only because every intermediate entry happened to be an exact zero where the hand route assumed one. The last paragraph of the section explains that a tiny negative number in place of that zero flips some signs, and that the result is still a valid reduction. Compare absolute values, structure, orthogonality and reconstruction; do not compare signs.

**Why a researcher cares.** The check used here (sum of squares unchanged, zeros where promised, original recovered from the factors) is the model for testing any factorization code you write or receive, for instance a custom low-rank routine inside a training script. A factorization is tested by its invariants, never by matching one printed example.

For the next section, `hypot(d, γ)` means `√(d² + γ²)`, the length of the vector `(d, γ)`. Python's `math.hypot` computes that length using scaling to avoid overflow in the intermediate squares (Sources, items 3 and 11). For example, `hypot(10²⁰⁰, 10²⁰⁰)` is about `1.4142 × 10²⁰⁰` even though directly squaring either input overflows in float64. The final norm must still fit in the floating-point range.

## A plane rotation makes two chosen columns perpendicular

Take current columns a,b and define their two-by-two Gram block

```text
α=aᵀa,     β=bᵀb,     γ=aᵀb,
G_pair=[α γ].
       [γ β]
```

Apply the rotation block `J=[[c,s],[−s,c]]`, c²+s²=1. The new columns are `a'=ca−sb` and `b'=sa+cb`. Their dot product is

```text
γ' = cs(α−β)+(c²−s²)γ.
```

If γ=0 they are already perpendicular and no rotation is needed. Otherwise set `τ=(β−α)/(2γ)` and use t=s/c. The condition γ'=0 becomes

```text
1−t²−2τt=0.
```

Choose the root of magnitude at most one:

```text
t=sign(τ)/( |τ|+√(1+τ²) ) when τ≠0;
t=1 when τ=0;
c=1/√(1+t²),     s=tc.
```

For τ>0 rationalizing `−τ+√(1+τ²)` gives the displayed small root; for τ<0 rationalizing the negative root gives the same signed formula. For τ=0 both ±1 solve the equation and our convention selects +1. Thus |t|≤1 and c is nonzero. The two columns become orthogonal in exact arithmetic.

An equivalent range-conscious formula sets `d=(β−α)/2` and, for d≠0,

```text
t=sign(d) γ/( |d|+hypot(d,γ) ).
```

It avoids forming a potentially enormous ratio τ and its square. If d=0 and γ≠0, use t=1; if γ=0, skip. This rearrangement addresses one range/cancellation issue. It does not prove that computed dot products, norms, rotations, or very small column signals are accurate for every float64 input.

### Step by step: one rotation chosen by hand, first to zero an entry, then to zero a dot product

Two different jobs use the same 2-by-2 rotation matrix. The first job is the easier one and is taught first: choose the angle so that one entry of a vector becomes zero. This is called a **Givens rotation**. The second job is the one this section is about: choose the angle so that two columns become perpendicular. This is called a **Jacobi rotation**.

#### Part 1: a Givens rotation zeroes one entry

In this part only, `G` names the Givens rotation. Elsewhere in the lesson `G = CᵀC` names a Gram matrix. The Givens `G` has entries `c, s, −s, c`; the Gram `G` contains column dot products. In Part 2 we return to `J` for the rotation and `G_pair` for its Gram block.

**Say it aloud.** Read `G = [[c, s], [−s, c]]` as "G is the two-by-two matrix with rows c, s and minus s, c". Read `c² + s² = 1` as "c squared plus s squared equals one"; by meaning, "c and s are the cosine and sine of one angle". Read `atan2(y, x)` as "a-tan-two of y and x": the angle of the point `(x, y)` measured from the positive first axis.

**How to think about it.**

1. *What kind of object is `G`?* A rotation of the plane, so an orthogonal matrix. It keeps lengths.
2. *What do I want?* `G(x, y) = (r, 0)`: the rotated vector lies on the first axis.
3. *What must `r` be?* Lengths are kept, so `r = √(x² + y²)`.
4. *What is the smallest example?* `(x, y) = (3, 4)`.

**By hand, every step.** Find `c` and `s` so that `G(3, 4) = (r, 0)`.

1. `r = √(3² + 4²) = √25 = 5`.
2. The second entry of `G(x, y)` is `−s·x + c·y`. Set it to zero: `−3s + 4c = 0`, so `s/c = 4/3`.
3. Use `c² + s² = 1` with `s = (4/3)c`: `c² + (16/9)c² = 1`, so `(25/9)c² = 1`, `c² = 9/25`, `c = 3/5` (taking the positive root), and `s = (4/3)(3/5) = 4/5`.
4. Shortcut for next time: `c = x/r = 3/5`, `s = y/r = 4/5`.
5. The angle: `tan θ = s/c = 4/3`, so `θ = atan2(4, 3) ≈ 0.9273` radians. In degrees: `0.9273 × 180/π ≈ 53.13°`.
6. Check the first entry: `c·x + s·y = (3/5)(3) + (4/5)(4) = 9/5 + 16/5 = 25/5 = 5`. Check the second: `−(4/5)(3) + (3/5)(4) = −12/5 + 12/5 = 0`.

So `G` turns the plane clockwise by 53.13°, the angle the vector made with the first axis, and the vector lands on that axis.

**In Python, line by line.**

<!-- run:070-04 -->
```python
import math

x, y = 3.0, 4.0                         # the vector (3, 4); we want to turn it onto the first axis

r = math.hypot(x, y)                    # its length
c = x / r                               # cosine of the angle of the vector
s = y / r                               # sine of the angle of the vector
theta = math.atan2(y, x)                # the angle itself, in radians
print(f"r = {r}, c = {c}, s = {s}")
print(f"theta = atan2(4, 3) = {theta:.6f} radians = {math.degrees(theta):.4f} degrees")
print(f"check: cos(theta) = {math.cos(theta):.6f}, sin(theta) = {math.sin(theta):.6f}, c^2 + s^2 = {c * c + s * s}")

# Rotation by -theta (clockwise): G = [[c, s], [-s, c]]
new_x = c * x + s * y
new_y = -s * x + c * y
print("G (3, 4) =", (round(new_x, 12), round(new_y, 12) + 0.0), "  <- first entry: the length; second entry: zero")
print("size of the second entry before rounding the display is below 1e-15:", abs(new_y) < 1e-15)

# The same G applied to another vector keeps its length
u = (1.0, 2.0)
Gu = (c * u[0] + s * u[1], -s * u[0] + c * u[1])
print("G (1, 2) =", tuple(round(v, 10) for v in Gu), "  lengths:", math.hypot(*u), round(math.hypot(*Gu), 12))
```
<!-- out:070-04 -->
```text
r = 5.0, c = 0.6, s = 0.8
theta = atan2(4, 3) = 0.927295 radians = 53.1301 degrees
check: cos(theta) = 0.600000, sin(theta) = 0.800000, c^2 + s^2 = 1.0
G (3, 4) = (5.0, 0.0)   <- first entry: the length; second entry: zero
size of the second entry before rounding the display is below 1e-15: True
G (1, 2) = (2.2, 0.4)   lengths: 2.23606797749979 2.2360679775
```

`math.hypot(x, y)` returns `√(x² + y²)` (Sources, item 3). The last line applies the same `G` to `(1, 2)`: the entries change to `(2.2, 0.4)` but the length `2.236…` does not.

**Picture.** Look first at the solid blue arrow, the vector `(3, 4)`. The red arc at the origin is its angle, 53.13°. The grey curved arrow shows the rotation: clockwise by that same angle, along the dotted circle of radius 5. The dashed green arrow is the result, `(5, 0)`. The picture shows why the length is unchanged (both arrows end on the same circle) and why the second entry is zero (the green arrow lies on the axis).

![The vector (3, 4) rotated clockwise by its own angle of 53.13 degrees onto the first axis, becoming (5, 0)](../../figures/070_givens_rotation.png)

Givens rotations are named after Wallace Givens, who "introduced them to numerical analysts in the 1950s" (Sources, secondary). Like Householder reflectors they make zeros; a Givens rotation makes one zero at a time and touches only two rows or two columns.

#### Part 2: a Jacobi rotation zeroes a dot product

**Say it aloud.** Read `α = aᵀa` as "alpha equals a transpose a", by meaning "alpha is the squared length of column a". Read `γ = aᵀb` as "gamma is a dot b". Read `γ' = cs(α−β) + (c²−s²)γ` as "gamma prime equals c s times alpha minus beta, plus c squared minus s squared, times gamma"; by meaning, "the dot product of the two new columns". Read `τ = (β−α)/(2γ)` as "tau equals beta minus alpha, over two gamma". Read `t = s/c` as "t is s over c", "the tangent of the rotation angle". Do not say "rotate the columns in space": the two columns are mixed with each other (each new column is a combination of the two old ones); the output space is not turned.

**How to think about it.**

1. *What kind of objects are `a` and `b`?* Two columns of the current matrix, vectors with `m` entries each.
2. *What kind of objects are `α, β, γ`?* Three numbers. They are all the rotation needs to know about the columns.
3. *What is being chosen?* One angle, through `c` and `s`.
4. *What is the target?* `γ' = 0`: new columns perpendicular.
5. *What is not changed?* `α' + β' = α + β`: the total squared length of the pair.
6. *What does the smallest example look like?* Two columns with two entries each, below.
7. *How does this differ from Givens?* Givens zeroes an **entry** of a vector. Jacobi zeroes an **entry of the Gram matrix**, that is, a dot product.

**By hand, every step.** Use `A = [[3, 4], [−12/5, 9/5]]`, so `a = (3, −12/5)` and `b = (4, 9/5)`.

*First, where the formula for `γ'` comes from.* The new columns are `a' = ca − sb` and `b' = sa + cb`. Multiply out the dot product term by term:

```text
a'·b' = (ca − sb)·(sa + cb)
      = cs (a·a) + c² (a·b) − s² (b·a) − sc (b·b)
      = cs α + c² γ − s² γ − cs β
      = cs (α − β) + (c² − s²) γ.
```

*Second, from `γ' = 0` to the equation for `t`.* Here `γ ≠ 0`; the zero case already needs no rotation. If `c = 0`, then `s² = 1` and `γ' = cs(α − β) + (c² − s²)γ = −γ ≠ 0`. Thus no solution with `γ' = 0` has `c = 0`. Divide by `c²` without losing a solution and write `t = s/c`: `t(α − β) + (1 − t²)γ = 0`. Divide by `γ` (allowed, `γ ≠ 0`): `1 − t² − t(β − α)/γ = 0`. Since `(β − α)/γ = 2τ`, this is `1 − t² − 2τt = 0`, or `t² + 2τt − 1 = 0`.

*Third, the numbers.*

1. `α = 3² + (12/5)² = 9 + 144/25 = 225/25 + 144/25 = 369/25` (that is 14.76).
2. `β = 4² + (9/5)² = 16 + 81/25 = 400/25 + 81/25 = 481/25` (19.24).
3. `γ = (3)(4) + (−12/5)(9/5) = 12 − 108/25 = 300/25 − 108/25 = 192/25` (7.68). Not zero, so a rotation is needed.
4. `τ = (β − α)/(2γ) = (112/25)/(384/25) = 112/384 = 7/24`.
5. `1 + τ² = 1 + 49/576 = 625/576`, and `√(625/576) = 25/24`.
6. The quadratic formula for `t² + 2τt − 1 = 0` gives `t = −τ ± √(τ² + 1) = −7/24 ± 25/24`. The two roots are `18/24 = 3/4` and `−32/24 = −4/3`. Their product is `−1`, so one has size at most 1 and the other at least 1. Take the small one: `t = 3/4`.
7. The lesson's formula gives the same root without subtracting: `t = sign(τ)/(|τ| + √(1 + τ²)) = 1/(7/24 + 25/24) = 1/(32/24) = 24/32 = 3/4`.
8. `1 + t² = 1 + 9/16 = 25/16`, `√(25/16) = 5/4`, so `c = 1/(5/4) = 4/5` and `s = tc = (3/4)(4/5) = 3/5`.
9. The angle: `atan(3/4) ≈ 36.87°`.
10. New first column: `a' = (4/5)(3, −12/5) − (3/5)(4, 9/5) = (12/5 − 12/5, −48/25 − 27/25) = (0, −75/25) = (0, −3)`.
11. New second column: `b' = (3/5)(3, −12/5) + (4/5)(4, 9/5) = (9/5 + 16/5, −36/25 + 36/25) = (5, 0)`.
12. Check: `a'·b' = (0)(5) + (−3)(0) = 0`. Squared lengths: `9 + 25 = 34`, and before, `369/25 + 481/25 = 850/25 = 34`.

The lengths of the new columns, 3 and 5, are the singular values of `A`. One rotation finished the job because there is only one pair of columns.

Why take the small root? Both roots make the columns perpendicular. The small root is the smaller turn (at most 45°), and it keeps `|t| ≤ 1`, so `c ≥ 1/√2` and nothing in the formulas can blow up. The other root, `−4/3`, is the same rotation followed by a further quarter turn that swaps the two columns and flips one sign.

**In Python, line by line.** Exact fractions again, so that every printed value equals the hand value.

<!-- run:070-05 -->
```python
from fractions import Fraction as F
import math

a = [F(3), F(-12, 5)]                   # first column of A = [[3, 4], [-12/5, 9/5]]
b = [F(4), F(9, 5)]                     # second column

alpha = a[0] * a[0] + a[1] * a[1]       # a . a
beta = b[0] * b[0] + b[1] * b[1]        # b . b
gamma = a[0] * b[0] + a[1] * b[1]       # a . b
print("alpha =", alpha, "  beta =", beta, "  gamma =", gamma)

tau = (beta - alpha) / (2 * gamma)
print("tau = (beta - alpha) / (2 gamma) =", tau)
print("1 + tau^2 =", 1 + tau * tau, "  its square root = 25/24:", F(25, 24) ** 2 == 1 + tau * tau)

t = 1 / (abs(tau) + F(25, 24))          # sign(tau) = +1 here
print("t =", t, "  check 1 - t^2 - 2 tau t =", 1 - t * t - 2 * tau * t)
print("1 + t^2 =", 1 + t * t, "  so c = 1 / (5/4) = 4/5")
c = F(4, 5)
s = t * c
print("c =", c, "  s = t c =", s, "  c^2 + s^2 =", c * c + s * s)
print(f"angle = atan(t) = {math.degrees(math.atan(t)):.4f} degrees")

new_a = [c * a[i] - s * b[i] for i in range(2)]     # a' = c a - s b
new_b = [s * a[i] + c * b[i] for i in range(2)]     # b' = s a + c b
print("a' =", [str(v) for v in new_a], "  b' =", [str(v) for v in new_b])
print("a' . b' =", new_a[0] * new_b[0] + new_a[1] * new_b[1])
print("lengths squared: a'", sum(v * v for v in new_a), "  b'", sum(v * v for v in new_b),
      "  sum", sum(v * v for v in new_a) + sum(v * v for v in new_b), "= alpha + beta =", alpha + beta)
other = -tau - F(25, 24)
print("the other root of the quadratic:", other, "  product of the two roots:", t * other)
```
<!-- out:070-05 -->
```text
alpha = 369/25   beta = 481/25   gamma = 192/25
tau = (beta - alpha) / (2 gamma) = 7/24
1 + tau^2 = 625/576   its square root = 25/24: True
t = 3/4   check 1 - t^2 - 2 tau t = 0
1 + t^2 = 25/16   so c = 1 / (5/4) = 4/5
c = 4/5   s = t c = 3/5   c^2 + s^2 = 1
angle = atan(t) = 36.8699 degrees
a' = ['0', '-3']   b' = ['5', '0']
a' . b' = 0
lengths squared: a' 9   b' 25   sum 34 = alpha + beta = 34
the other root of the quadratic: -4/3   product of the two roots: -1
```

**Picture.** Look first at the left panel: the two columns of `A` as arrows, solid blue for `a` and dashed orange for `b`, with 62.9° between them. Then the right panel: the two new columns. The red square marks the right angle. Read the labels under the arrows: each new column is a combination of both old ones, `0.8a − 0.6b` and `0.6a + 0.8b`. The line above the panels states the invariant: the squared lengths add to 34 before and after.

![Left: the two columns of A at 62.9 degrees. Right: after one Jacobi rotation the columns are (0, −3) and (5, 0), at 90 degrees](../../figures/070_jacobi_pair.png)

**Moving picture.** [Mix columns until their dot product vanishes](../../viz/pages/070_jacobi_rotation.html) Mix the columns of A = [[3, 4], [−12/5, 9/5]] until their dot product vanishes at θ = atan(3/4). Their lengths become 3 and 5; then follow the energy of the lesson’s 4-by-3 matrix through 3 cyclic sweeps. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, an angle slider, an exact-angle button and a sweep-rotation slider, 2 questions to answer before you look, and a Python program that prints the same numbers. First compute a′ = (4/5)a − (3/5)b and b′ = (3/5)a + (4/5)b by hand.

**Common mistake.** Overwriting the first column and then using the new first column to compute the second. Both new columns must be computed from the two **old** columns.

<!-- run:070-06 -->
```python
import math

a = [3.0, -2.4]
b = [4.0, 1.8]
c, s = 0.8, 0.6

# Correct: compute both new columns from the OLD a and b.
right_a = [c * a[i] - s * b[i] for i in range(2)]
right_b = [s * a[i] + c * b[i] for i in range(2)]
dot = right_a[0] * right_b[0] + right_a[1] * right_b[1]
print("correct  a' =", [round(v, 12) for v in right_a], " b' =", [round(v, 12) for v in right_b],
      " a'.b' =", round(dot, 12))

# Wrong: overwrite a first, then use the NEW a to compute b.
wrong_a = a[:]
wrong_b = b[:]
for i in range(2):
    wrong_a[i] = c * wrong_a[i] - s * wrong_b[i]
    wrong_b[i] = s * wrong_a[i] + c * wrong_b[i]      # bug: wrong_a[i] was already replaced
dot = wrong_a[0] * wrong_b[0] + wrong_a[1] * wrong_b[1]
print("wrong    a' =", [round(v, 12) for v in wrong_a], " b' =", [round(v, 12) for v in wrong_b],
      " a'.b' =", round(dot, 12))
total_before = sum(v * v for v in a) + sum(v * v for v in b)
total_wrong = sum(v * v for v in wrong_a) + sum(v * v for v in wrong_b)
print("sum of squared lengths: before", round(total_before, 12), "  after the wrong update", round(total_wrong, 12))
```
<!-- out:070-06 -->
```text
correct  a' = [0.0, -3.0]  b' = [5.0, 0.0]  a'.b' = 0.0
wrong    a' = [0.0, -3.0]  b' = [3.2, -0.36]  a'.b' = 1.08
sum of squared lengths: before 34.0   after the wrong update 19.3696
```

The wrong update gives `b' = (3.2, −0.36)`: the dot product is `1.08`, not 0, and the total squared length fell from 34 to 19.3696. A drop in total squared length is the signature of this bug, because a true rotation cannot change it.

**Common mistake.** Forming `τ` when `γ` is tiny. The section's last paragraph gives the cure; here it is on numbers.

<!-- run:070-07 -->
```python
import math

alpha, beta, gamma = 1.0, 3.0, 1e-200     # two columns that are almost perpendicular already

tau = (beta - alpha) / (2.0 * gamma)
print("tau =", tau)
print("tau * tau =", tau * tau)
t_tau = math.copysign(1.0, tau) / (abs(tau) + math.sqrt(1.0 + tau * tau))
print("t from the tau formula:", t_tau)

d = (beta - alpha) / 2.0
t_safe = math.copysign(1.0, d) * gamma / (abs(d) + math.hypot(d, gamma))
print("d =", d, "  hypot(d, gamma) =", math.hypot(d, gamma))
print("t from the range-conscious formula:", t_safe)

# With ordinary numbers the two formulas agree.
alpha, beta, gamma = 369 / 25, 481 / 25, 192 / 25
tau = (beta - alpha) / (2.0 * gamma)
d = (beta - alpha) / 2.0
print("ordinary case:", round(math.copysign(1.0, tau) / (abs(tau) + math.sqrt(1.0 + tau * tau)), 12),
      round(math.copysign(1.0, d) * gamma / (abs(d) + math.hypot(d, gamma)), 12))
```
<!-- out:070-07 -->
```text
tau = 1e+200
tau * tau = inf
t from the tau formula: 0.0
d = 1.0   hypot(d, gamma) = 1.0
t from the range-conscious formula: 5e-201
ordinary case: 0.75 0.75
```

With `γ = 10⁻²⁰⁰`, `τ = 10²⁰⁰` is a legal float but `τ²` overflows to `inf`, and the first formula returns `t = 0.0`: no rotation at all. The second formula never divides by `γ` and never squares a huge number: `hypot(d, γ)` is computed without overflow, and `t = 5 × 10⁻²⁰¹`. In the ordinary case both give `0.75`. (`math.copysign(1.0, d)` is "1 with the sign of d"; Sources, item 3.)

## The one-sided maximal-pivot Jacobi invariant

Initialize C₀=A and V₀=I_n. At each step choose p<q with largest `|g_pq|`, using a specified tie rule, and construct the rotation J_k just derived, embedded in those two column positions. Update

```text
C_(k+1)=C_k J_k,     V_(k+1)=V_k J_k.
```

By induction C_k=A V_k and V_kᵀV_k=I. Hence `G_k=V_kᵀ(AᵀA)V_k`; its eigenvalues and the singular values of A are unchanged. Also `‖C_k‖F=‖A‖F`, so all column coordinates remain bounded. This proof uses exact orthogonal updates. Computed products may satisfy these invariants only approximately, which is why the reconstruction and orthogonality diagnostics matter.

The method can operate directly on A, or on a bidiagonal B. In the latter case, if `B=U_B Σ V_Bᵀ`, recover

```text
A=(U_L U_B) Σ (V_R V_B)ᵀ.
```

Both reduction accumulators must participate. Bidiagonal reduction is a useful coordinate simplification; the Jacobi contraction proof does not depend on already being bidiagonal.

### Step by step: the whole method in plain Python, one rotation at a time

Now there are more than two columns. One rotation fixes one pair and may spoil pairs fixed earlier, so the method repeats. This part builds the method from a few small functions, with no NumPy, on a 4-by-3 matrix used for the rest of the lesson:

```text
A = [4 0 2]
    [1 3 0]
    [0 1 1]
    [2 1 3]
```

**Say it aloud.** Read `C_k = A V_k` as "C sub k equals A times V sub k"; by meaning, "the current columns are the original columns mixed by all the rotations so far". Read `C_(k+1) = C_k J_k` as "C k plus one equals C k times J k". Read `G_k = V_kᵀ(AᵀA)V_k` as "G k equals V k transpose, A transpose A, V k". Read `‖C_k‖F` as "the Frobenius norm of C k": the square root of the sum of the squares of all its entries. "Pivot" here means "the pair of columns chosen for this rotation"; "maximal pivot" means "choose the pair whose dot product is largest in size".

**How to think about it.**

1. *What is stored?* Two matrices: `C` (starts as a copy of `A`) and `V` (starts as the identity). Nothing else.
2. *What happens in one step?* Compute the Gram matrix of `C`. Find its largest off-diagonal entry in size; that names a pair `(p, q)`. Rotate columns `p` and `q` of `C` so that they become perpendicular. Apply the same rotation to columns `p` and `q` of `V`.
3. *What stays true after every step (the invariant)?* `C = AV`, `VᵀV = I`, and the sum of squares of the entries of `C` equals that of `A`.
4. *What is `V` for?* It remembers the mixing. At the end the columns of `V` are the input directions (right singular vectors).
5. *What is it not saying?* It does not say a pair, once made perpendicular, stays perpendicular. Rotating pair (1,2) later changes column 1, and with it the dot product of columns 1 and 3.

**By hand, every step.** The first step on the 4-by-3 matrix. Its columns are `a₁ = (4, 1, 0, 2)`, `a₂ = (0, 3, 1, 1)`, `a₃ = (2, 0, 1, 3)`.

1. Gram matrix, entry by entry. `g₁₁ = 16 + 1 + 0 + 4 = 21`. `g₂₂ = 0 + 9 + 1 + 1 = 11`. `g₃₃ = 4 + 0 + 1 + 9 = 14`. `g₁₂ = 0 + 3 + 0 + 2 = 5`. `g₁₃ = 8 + 0 + 0 + 6 = 14`. `g₂₃ = 0 + 0 + 1 + 3 = 4`. The matrix is symmetric, so `g₂₁ = 5`, `g₃₁ = 14`, `g₃₂ = 4`.
2. Largest off-diagonal entry in size: `g₁₃ = 14`. The pivot pair is `(p, q) = (1, 3)`.
3. For that pair `α = g₁₁ = 21`, `β = g₃₃ = 14`, `γ = g₁₃ = 14`.
4. `d = (β − α)/2 = (14 − 21)/2 = −3.5`.
5. `hypot(d, γ) = √(3.5² + 14²) = √(12.25 + 196) = √208.25 ≈ 14.4309`.
6. `t = sign(d)·γ/(|d| + hypot(d, γ)) = −14/(3.5 + √208.25) ≈ −0.7808` (four decimal places).
7. `t² ≈ 0.6096` and `√(1 + t²) ≈ 1.2687`, so `c = 1/√(1 + t²) ≈ 0.7882` and `s = tc ≈ −0.6154` (four decimal places; compute with the unrounded `t`).
8. New column 1 is `c·a₁ − s·a₃`, new column 3 is `s·a₁ + c·a₃`; column 2 is not touched.

The program does these eight steps, then repeats them with the new columns.

**In Python, line by line.** Read the six helper functions first.

- `column(M, j)` returns column `j` of a matrix stored as a list of rows.
- `dot(x, y)` is the dot product.
- `gram(C)` builds `CᵀC` from dot products of columns.
- `off_energy(G)` adds the squares of all entries off the diagonal (the next section calls this `ℰ`).
- `largest_pair(G)` returns the pivot pair; on a tie it keeps the first pair found, which is the "specified tie rule".
- `rotate(C, V, p, q)` is steps 3 to 8 above, using the range-conscious formula. Inside the loop, `old_p, old_q = row[p], row[q]` reads both old values **before** either is replaced; that line is the cure for the overwrite mistake of the previous part.

<!-- run:070-08 -->
```python
import math

def column(M, j):
    return [row[j] for row in M]

def dot(x, y):
    return sum(a * b for a, b in zip(x, y))

def gram(C):
    """G = C^T C: entry (i, j) is column i of C dotted with column j of C."""
    n = len(C[0])
    return [[dot(column(C, i), column(C, j)) for j in range(n)] for i in range(n)]

def off_energy(G):
    """Sum of the squares of all off-diagonal entries (each pair counted twice)."""
    n = len(G)
    return sum(G[i][j] ** 2 for i in range(n) for j in range(n) if i != j)

def largest_pair(G):
    """The pair p < q whose Gram entry is largest in size (first such pair on a tie)."""
    n = len(G)
    best, best_pair = -1.0, None
    for p in range(n):
        for q in range(p + 1, n):
            if abs(G[p][q]) > best:
                best, best_pair = abs(G[p][q]), (p, q)
    return best_pair

def rotate(C, V, p, q):
    """Rotate columns p and q of C so that they become perpendicular; do the same to V."""
    a, b = column(C, p), column(C, q)
    alpha, beta, gamma = dot(a, a), dot(b, b), dot(a, b)
    if gamma == 0.0:
        return
    d = (beta - alpha) / 2.0
    t = math.copysign(1.0, d) * gamma / (abs(d) + math.hypot(d, gamma)) if d != 0.0 else 1.0
    c = 1.0 / math.sqrt(1.0 + t * t)
    s = t * c
    for M in (C, V):
        for row in M:
            old_p, old_q = row[p], row[q]            # read both old values first
            row[p] = c * old_p - s * old_q
            row[q] = s * old_p + c * old_q

A = [[4.0, 0.0, 2.0],
     [1.0, 3.0, 0.0],
     [0.0, 1.0, 1.0],
     [2.0, 1.0, 3.0]]
C = [row[:] for row in A]                            # C_0 = A (a copy)
V = [[1.0 if i == j else 0.0 for j in range(3)] for i in range(3)]   # V_0 = I

G = gram(C)
energy = off_energy(G)
start_energy = energy
print("Gram matrix of the columns of A:", G)
print(f"k = 0                             energy = {energy:.3e}")
for k in range(1, 7):
    p, q = largest_pair(G)
    g_pq = G[p][q]
    rotate(C, V, p, q)
    G = gram(C)
    new_energy = off_energy(G)
    print(f"k = {k}  pair ({p + 1},{q + 1})  g_pq = {g_pq:+.3e}  energy = {new_energy:.3e}"
          f"  old - 2 g_pq^2 = {energy - 2 * g_pq ** 2:.3e}  bound (2/3)^k E_0 = {(2 / 3) ** k * start_energy:.3e}")
    energy = new_energy

lengths = sorted((math.sqrt(G[j][j]) for j in range(3)), reverse=True)
print("column lengths of C, largest first:", [round(x, 10) for x in lengths])
```
<!-- out:070-08 -->
```text
Gram matrix of the columns of A: [[21.0, 5.0, 14.0], [5.0, 11.0, 4.0], [14.0, 4.0, 14.0]]
k = 0                             energy = 4.740e+02
k = 1  pair (1,3)  g_pq = +1.400e+01  energy = 8.200e+01  old - 2 g_pq^2 = 8.200e+01  bound (2/3)^k E_0 = 3.160e+02
k = 2  pair (1,2)  g_pq = +6.403e+00  energy = 1.148e-02  old - 2 g_pq^2 = 1.148e-02  bound (2/3)^k E_0 = 2.107e+02
k = 3  pair (2,3)  g_pq = +7.292e-02  energy = 8.436e-04  old - 2 g_pq^2 = 8.436e-04  bound (2/3)^k E_0 = 1.404e+02
k = 4  pair (1,3)  g_pq = +2.054e-02  energy = 1.194e-07  old - 2 g_pq^2 = 1.194e-07  bound (2/3)^k E_0 = 9.363e+01
k = 5  pair (1,2)  g_pq = +2.444e-04  energy = 5.356e-14  old - 2 g_pq^2 = 5.356e-14  bound (2/3)^k E_0 = 6.242e+01
k = 6  pair (2,3)  g_pq = -1.636e-07  energy = 5.310e-24  old - 2 g_pq^2 = 5.310e-24  bound (2/3)^k E_0 = 4.161e+01
column lengths of C, largest first: [5.8081056309, 3.0327644401, 1.7516417532]
```

What to read in the output. The first line is the Gram matrix computed by hand. Line `k = 1` chooses pair `(1,3)` with `g_pq = 14`, as predicted. The pairs then cycle `(1,2)`, `(2,3)`, `(1,3)`, …: a pair made perpendicular does not stay that way, but each return finds a much smaller dot product. After six rotations the off-diagonal energy is `5.3 × 10⁻²⁴`, and the lengths of the three columns of `C` are `5.8081056309`, `3.0327644401`, `1.7516417532`. Those are the singular values of `A` (the next part compares them with NumPy). The two rightmost columns of the printout belong to the next section.

**Common mistake.** Rotating `C` and forgetting to rotate `V`, or rotating `V` with a different `c, s`. The column lengths still come out right, so the singular values look correct, but `C = AV` is false and the factorization cannot be assembled. `rotate` avoids this by looping `for M in (C, V)` so that both receive exactly the same update.

**Common mistake.** Thinking the method needs a bidiagonal matrix. The last paragraph of the section says it does not, and the run above started from `A` itself. Bidiagonalizing first is an optional coordinate change, with the bookkeeping `A = (U_L U_B) Σ (V_R V_B)ᵀ`. It does not automatically save work in these dense Jacobi routines. For the displayed `B`, the largest pivot is columns 1 and 2: `α = 25`, `β = 34`, `γ = −25`, so `d = 4.5` and `t = −25/(4.5 + √645.25)`. This gives `s ≈ −0.641423` and a new entry below the diagonal, `B₂₁ = c·0 − s·(−3) = 3s ≈ −1.924269` (six decimal places). One rotation has already destroyed bidiagonal structure.

**Why a researcher cares.** One-sided Jacobi is a production algorithm, not only a teaching device. LAPACK ships it as the routine `DGESVJ`, whose own header says it "computes the singular value decomposition (SVD) of a real" matrix and names the method "one-sided Jacobi SVD algorithm" (Sources, item 4). The reason to keep a slower method in a library is accuracy for small singular values, which the investigation at the end of this lesson tests.

## Prove a geometric decrease of exact off-diagonal energy

Let `ℰ_k=Σ_(i≠j)g_ij²`. Orthogonal two-sided transformations preserve the Frobenius norm of G: left multiplication preserves every column length, and right multiplication preserves the Frobenius norm by applying the same fact to the transpose. In the selected pivot block, diagonal sum α+β and determinant αβ−γ² are preserved. After its off-diagonal term vanishes, the new diagonal squares sum to

```text
α'²+β'²=(α+β)²−2(αβ−γ²)=α²+β²+2γ².
```

All other diagonal entries are unchanged. Since total squared Frobenius norm is unchanged, off-diagonal energy decreases by exactly 2γ²:

```text
ℰ_(k+1)=ℰ_k−2g_pq².
```

For n≥2 there are n(n−1) ordered off-diagonal entries. A maximal squared entry is at least their average, giving

```text
ℰ_(k+1)≤(1−2/[n(n−1)])ℰ_k.
```

If n=2 the factor is zero: one exact nontrivial rotation finishes the pair. If n=1 there are no pairs and ℰ₀=0. If ℰ_k=0 at any stage, the columns are already orthogonal and iteration can stop. For n>2, writing `q_n=1−2/[n(n−1)]` gives `ℰ_k≤q_n^kℰ₀→0`, since 0<q_n<1. This is a convergence proof for the exact energy, not a proof that the whole V_k sequence converges.

The pivot rule matters: the estimate uses a largest pair. A sweep or random pair rule may also converge under additional arguments, but that is not the theorem just proved. A floating-point stopping threshold and finite cap do not replace the largest-pair hypothesis or establish the exact contraction in rounded arithmetic.

### Step by step: the energy that must fall, on numbers, then sweeps and the comparison with NumPy

**Say it aloud.** Read `ℰ_k = Σ_(i≠j) g_ij²` as "script E sub k equals the sum, over all i not equal to j, of g i j squared"; by meaning, "add up the squares of every dot product between two different columns, counting each pair twice". Read `ℰ_(k+1) = ℰ_k − 2g_pq²` as "the next energy equals the current energy minus two times g p q squared". Read `ℰ_(k+1) ≤ (1 − 2/[n(n−1)])ℰ_k` as "the next energy is at most one minus two over n times n minus one, times the current energy". For `n = 3` say "at most two thirds of the current energy". "Geometric decrease" means "multiplied by a fixed factor below one at every step".

**How to think about it.**

1. *What kind of object is `ℰ`?* One nonnegative number. It is zero exactly when all columns are mutually perpendicular.
2. *Why track it?* It is a single number that measures how far the columns are from the goal, and each rotation lowers it by an amount we can compute.
3. *What are the two facts?* An equality (the drop is exactly `2γ²`) and an inequality (so the energy falls by at least a fixed fraction, if the largest pair is chosen).
4. *Why does the largest pair give a fixed fraction?* The largest of several numbers is at least their average.
5. *What is it not saying?* Nothing about which pair order is fastest, nothing about rounding, and nothing about the columns of `V` settling down.

**By hand, every step.** First the equality on the 2-by-2 example, then both facts on the 4-by-3 example.

*The 2-by-2 example.* Before the rotation the Gram matrix is `[[369/25, 192/25], [192/25, 481/25]]`; after, `[[9, 0], [0, 25]]`.

1. Diagonal sum before: `369/25 + 481/25 = 34`. After: `9 + 25 = 34`. Preserved.
2. Determinant before: `(369)(481)/625 − (192)²/625 = (177489 − 36864)/625 = 140625/625 = 225`. After: `9 × 25 = 225`. Preserved.
3. The identity `α'² + β'² = (α' + β')² − 2α'β'`, with the off-diagonal entry now zero so that `α'β'` is the determinant: `34² − 2(225) = 1156 − 450 = 706`. Directly: `81 + 625 = 706`.
4. Before: `α² + β² = (136161 + 231361)/625 = 367522/625 = 588.0352`. The difference `706 − 588.0352 = 117.9648`, and `2γ² = 2(36864/625) = 117.9648`. The diagonal squares gained exactly `2γ²`.
5. Energy before: `2γ² = 117.9648` (the pair counted twice). Energy after: 0. The energy lost exactly what the diagonal gained, because the sum of the squares of all four Gram entries, `588.0352 + 117.9648 = 706`, did not change.

*The 4-by-3 example.*

1. Energy at the start: `2(g₁₂² + g₁₃² + g₂₃²) = 2(25 + 196 + 16) = 2(237) = 474`.
2. The pivot is `g₁₃ = 14`. Predicted new energy: `474 − 2(196) = 474 − 392 = 82`. The program printed `8.200e+01` at `k = 1`.
3. The average argument: there are `n(n − 1) = 3 × 2 = 6` ordered off-diagonal positions. Their squares add to 474, so their average is `474/6 = 79`. The largest square, 196, is at least the average, 79. So the drop `2 × 196 = 392` is at least `2 × 79 = 158 = (2/6)·474`, and the new energy is at most `474 − 158 = 316 = (2/3)·474`. The printed bound at `k = 1` is `3.160e+02`.
4. The bound after `k` rotations is `(2/3)ᵏ·474`. After six: `474 × 64/729 ≈ 41.61`. The measured energy after six rotations was `5.3 × 10⁻²⁴`.

So the theorem is true and, in this example, very pessimistic. Look again at the output of the program in the previous part: the column "old − 2 g_pq²" equals the column "energy" on every line (the equality), and "energy" is below "bound" on every line (the inequality).

**Sweeps: what practical codes do instead of searching for the largest pair.** Finding the largest pair costs a look at every pair. A **sweep** rotates every pair once in a fixed order: `(1,2), (1,3), …, (1,n), (2,3), …, (n−1,n)`. For `n` columns one sweep is `n(n − 1)/2` rotations (3 rotations for `n = 3`). The section's last paragraph is careful: the proof above is for the largest-pair rule only. Sweeps also work in practice; that is an observation here, measured below, not a theorem of this lesson.

**In Python, line by line.** A one-sided Jacobi demonstration in plain Python, by sweeps, and then the comparison with `np.linalg.svd`. It requires finite positive final column norms and does not complete zero modes. It returns candidate factors, column-length estimates, the off-norm history, a flag for its global stopping test, and the final maximum normalized correlation. Passing that global test does not by itself establish that short columns have good normalized geometry; the later stopping-contract section shows why. New lines to read:

- `off_norm(C)` is `h = √ℰ`, the "off-diagonal norm".
- `jacobi_svd` runs sweeps until `h` is tiny compared with the total squared length of the columns, or until `max_sweeps` is reached.
- `sigma = [...]`: these are column-length estimates; inspect the stopping flag and normalized geometry before treating them as singular values.
- `order = sorted(range(n), key=lambda j: -sigma[j])` lists the column numbers from longest to shortest.
- `U = [[C[i][j] / sigma[j] for j in order] ...]`: each column of `C` divided by its length, in the sorted order. The guard rejects zero or nonfinite lengths; the next section teaches zero-mode completion.
- `Vs` takes the columns of `V` in the **same** order.

<!-- run:070-09 -->
```python
import math
import numpy as np

def column(M, j):
    return [row[j] for row in M]

def dot(x, y):
    return sum(a * b for a, b in zip(x, y))

def rotate(C, V, p, q):
    """Make columns p and q of C perpendicular (same rotation applied to V). Returns |a.b| before."""
    a, b = column(C, p), column(C, q)
    alpha, beta, gamma = dot(a, a), dot(b, b), dot(a, b)
    if gamma == 0.0:
        return 0.0
    d = (beta - alpha) / 2.0
    t = math.copysign(1.0, d) * gamma / (abs(d) + math.hypot(d, gamma)) if d != 0.0 else 1.0
    c = 1.0 / math.sqrt(1.0 + t * t)
    s = t * c
    for M in (C, V):
        for row in M:
            old_p, old_q = row[p], row[q]
            row[p] = c * old_p - s * old_q
            row[q] = s * old_p + c * old_q
    return abs(gamma)

def off_norm(C):
    """Square root of the off-diagonal energy of C^T C."""
    n = len(C[0])
    return math.sqrt(sum(dot(column(C, i), column(C, j)) ** 2 for i in range(n) for j in range(n) if i != j))

def jacobi_svd(A, max_sweeps=30, tol=1e-14):
    """Return candidate U, column-length estimates, V, off-norm history, a stopping flag and correlation.
    Require rows >= columns and finite positive final norms; no zero-mode completion.
    The flag reports the global off-norm test, not a normalized-correlation guarantee."""
    m, n = len(A), len(A[0])
    C = [row[:] for row in A]
    V = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    history = [off_norm(C)]
    for sweep in range(max_sweeps):
        for p in range(n - 1):                       # one sweep = every pair p < q once, in order
            for q in range(p + 1, n):
                rotate(C, V, p, q)
        history.append(off_norm(C))
        scale = sum(dot(column(C, j), column(C, j)) for j in range(n))
        if history[-1] <= tol * scale:               # off-norm tiny next to the total squared length
            break
    sigma = [math.sqrt(dot(column(C, j), column(C, j))) for j in range(n)]
    if not all(math.isfinite(value) and value > 0.0 for value in sigma):
        raise ValueError("Zero or nonfinite column norm: completion or range handling required")
    scale = sum(dot(column(C, j), column(C, j)) for j in range(n))
    passed = history[-1] <= tol * scale             # final check, even at cap zero
    order = sorted(range(n), key=lambda j: -sigma[j])            # largest estimate first
    U = [[C[i][j] / sigma[j] for j in order] for i in range(m)]  # normalized columns of C
    Vs = [[V[i][j] for j in order] for i in range(n)]            # the SAME order for the columns of V
    worst = max((abs(dot(column(U, p), column(U, q)))
                 for p in range(n) for q in range(p + 1, n)), default=0.0)
    return U, [sigma[j] for j in order], Vs, history, passed, worst

A = [[4.0, 0.0, 2.0],
     [1.0, 3.0, 0.0],
     [0.0, 1.0, 1.0],
     [2.0, 1.0, 3.0]]
U, sigma, V, history, passed, worst = jacobi_svd(A)
print("global off-norm test passed:", passed, "  largest normalized correlation below 1e-12:", worst < 1e-12)
if not passed:
    raise RuntimeError("Jacobi stopped with unfinished column-length estimates")
for sweep, h in enumerate(history):
    shown = f"{h:.3e}" if h > 1e-12 else "below 1e-12"
    print(f"after sweep {sweep}: off-diagonal norm = {shown}")
print("Jacobi singular values:", [round(x, 10) for x in sigma])

U, sigma, V = np.array(U), np.array(sigma), np.array(V)      # NumPy from here on, for the checks
reference = np.linalg.svd(np.array(A), compute_uv=False)
print("NumPy  singular values:", [round(float(x), 10) for x in reference])
print("largest difference from NumPy below 1e-12:", bool(np.max(np.abs(sigma - reference)) < 1e-12))
print("||A - U diag(sigma) V^T|| below 1e-12:", bool(np.linalg.norm(np.array(A) - (U * sigma) @ V.T) < 1e-12))
print("||U^T U - I|| below 1e-12:", bool(np.linalg.norm(U.T @ U - np.eye(3)) < 1e-12),
      "  ||V^T V - I|| below 1e-12:", bool(np.linalg.norm(V.T @ V - np.eye(3)) < 1e-12))
```
<!-- out:070-09 -->
```text
global off-norm test passed: True   largest normalized correlation below 1e-12: True
after sweep 0: off-diagonal norm = 2.177e+01
after sweep 1: off-diagonal norm = 1.391e+00
after sweep 2: off-diagonal norm = 8.669e-05
after sweep 3: off-diagonal norm = below 1e-12
Jacobi singular values: [5.8081056309, 3.0327644401, 1.7516417532]
NumPy  singular values: [5.8081056309, 3.0327644401, 1.7516417532]
largest difference from NumPy below 1e-12: True
||A - U diag(sigma) V^T|| below 1e-12: True
||U^T U - I|| below 1e-12: True   ||V^T V - I|| below 1e-12: True
```

The off-diagonal norm after each sweep: `21.77`, `1.391`, `8.669 × 10⁻⁵`, then rounding level. The Jacobi singular values agree with NumPy's to the ten digits printed, the product `U diag(σ) Vᵀ` reproduces `A`, and both `U` and `V` have orthonormal columns. NumPy returns singular values "sorted in descending order" (Sources, item 1), which is why the Jacobi values are sorted before comparing.

**Picture.** Look first at the left panel. Blue circles are the measured energy after each largest-pair rotation, on a logarithmic vertical axis, so each gridline is a factor of ten thousand. Red open squares with a dashed line are the proved bound `(2/3)ᵏ·474`. The blue circle and red square coincide at `k = 0` (both 474); the blue points lie strictly below the red squares at the plotted steps `k = 1, …, 6`. The gap grows enormously: the bound falls by a factor of 1.5 per rotation, the measurement by many orders of magnitude. Then the right panel: the off-diagonal norm after each full sweep. Notice that the drop per sweep grows: about one order of magnitude, then four, then at least seven. The picture shows that the proved rate is a safe lower limit on progress, not a description of typical speed.

![Left: measured off-diagonal energy per rotation far below the proved geometric bound. Right: off-diagonal norm after each sweep, falling to rounding level in three sweeps](../../figures/070_energy_decay.png)

**Common mistake.** Quoting the proved factor for a method that does not choose the largest pair, or quoting it for floating-point arithmetic. The bound belongs to exact arithmetic and the largest-pair rule. For the sweep run above we have a measurement on one matrix, and should say so.

**Common mistake.** Forgetting that `ℰ` counts each pair twice. With one pair of columns and `γ = 7.68`, the energy is `2γ² = 117.9648`, not `γ² = 58.9824`. The original program prints `energy before 73728/625`, and `73728/625 = 117.9648`.

**Why a researcher cares.** "A quantity that provably falls at every step" is the standard shape of a convergence argument, and the gap between the proved rate and the observed rate is the standard shape of what such arguments leave unsaid. The same two-part reading applies to optimization results quoted for training: a guaranteed worst-case rate under stated hypotheses, and a much faster measured behaviour that the theorem does not explain. Keep the two apart when you report either.

## A joint subsequence constructs an actual SVD

The entries of V_k are bounded by one, and the entries of C_k are bounded by ‖A‖F. A finite-dimensional bounded sequence has a coordinatewise convergent subsequence by the extraction argument in lessons 037/047. Apply it jointly to the entries of (C_k,V_k). Along that subsequence let the limits be C and V.

Matrix products and finite sums are continuous, so

```text
VᵀV=I,     C=A V,     CᵀC is diagonal.
```

The last claim follows because every off-diagonal Gram entry has squared magnitude at most ℰ_k→0. V is square orthogonal and invertible. Therefore rank(C)=rank(A), without assuming that rank is continuous under arbitrary limits.

Let σ_j=‖C_column_j‖₂. The positive-length columns are mutually orthogonal; normalizing them gives orthonormal output directions u_j. Their number r equals rank(A) and cannot exceed min(m,n). Sort these σ_j decreasingly by a column permutation, moving the corresponding C and V columns together. The remaining zero columns supply input nullspace directions. They cannot be normalized.

Complete the r known output directions to an orthonormal basis of ℝᵐ: extend the independent list to a basis using the basis-extension result, then apply exact Gram–Schmidt to the additional directions. Call the resulting m-by-m matrix U. After sorting V, let Σ be m-by-n rectangular diagonal with the r positive σ values and all other entries zero. Then C=UΣ and

```text
A=UΣVᵀ.
```

This constructs an SVD from the exact Jacobi limit along a subsequence. It does not claim that individual iterates V_k approach one chosen V, that a finite iterate is an exact SVD, or that the chosen singular vectors are unique.

### Step by step: what a subsequence is, and how the three factors are assembled

This section has two halves. The first is a proof device (a convergent subsequence). The second is a construction (normalize, sort, complete). The device is slowed down first, because the word "subsequence" carries the whole argument.

**Say it aloud.** Read "a jointly convergent subsequence of `(C_k, V_k)`" as "a selection of step numbers along which every entry of C and every entry of V approaches a limit, the same selection for both". Read `σ_j = ‖C_column_j‖₂` as "sigma j is the length of column j of C". Read `C = UΣ` as "C equals U sigma": column `j` of `C` is `σ_j` times column `j` of `U`. Read `A = UΣVᵀ` as "A equals U sigma V transpose".

**How to think about it.**

1. *What is a sequence?* An endless list indexed by `k = 0, 1, 2, …`. Here each item is a pair of matrices `(C_k, V_k)`.
2. *What is a subsequence?* Keep infinitely many items, in their original order, and drop the rest. Example: from `x_k = (−1)ᵏ`, which is `1, −1, 1, −1, …`, keep the even `k`: `1, 1, 1, …`.
3. *Why would anyone need one?* The full list `1, −1, 1, −1, …` has no limit. The subsequence `1, 1, 1, …` has the limit 1. A list of numbers that stays inside a bounded interval always has **some** subsequence with a limit (lesson 037), even when the full list wanders.
4. *Why might `V_k` wander?* The energy theorem controls dot products of columns of `C`. It says nothing about `V_k` coming to rest. When two singular values are equal, many different `V` are equally good, and nothing proved here stops the iterates from drifting among them.
5. *Why is a subsequence enough?* The goal is to show that an SVD **exists** and is reached in the limit by this process. One limit point is all that needs.
6. *Why "jointly"?* If `C` converged along one selection of steps and `V` along another, the relation `C = AV` could not be passed to the limit. Choosing one selection for all entries of both keeps them matched.
7. *What is it not saying?* It does not say the program's last iterate is the limit. A program stops after finitely many steps and holds an approximation.

**By hand, every step.** Assemble `U`, `Σ`, `V` for `A = [[3, 4], [−12/5, 9/5]]`, where one rotation already gave the exact limit: `C = [[0, 5], [−3, 0]]` and `V = J = [[4/5, 3/5], [−3/5, 4/5]]`.

1. Column lengths of `C`: column 1 is `(0, −3)`, length 3; column 2 is `(5, 0)`, length 5. So the raw list is `(3, 5)`.
2. Sort decreasing: `(5, 3)`. That swaps columns 1 and 2. Do the same swap to `C` and to `V`: `C = [[5, 0], [0, −3]]`, `V = [[3/5, 4/5], [4/5, −3/5]]`.
3. Normalize each column of `C` by its length: `u₁ = (5, 0)/5 = (1, 0)`, `u₂ = (0, −3)/3 = (0, −1)`. So `U = [[1, 0], [0, −1]]`.
4. `Σ = [[5, 0], [0, 3]]`.
5. Check `UΣ`: `[[1·5, 0], [0, −1·3]] = [[5, 0], [0, −3]] = C`.
6. Check `UΣVᵀ = CVᵀ`. `Vᵀ = [[3/5, 4/5], [4/5, −3/5]]` (this `V` is symmetric). Row 1 of `C` times `Vᵀ`: `(5·3/5 + 0, 5·4/5 + 0) = (3, 4)`. Row 2: `(0 + (−3)(4/5), 0 + (−3)(−3/5)) = (−12/5, 9/5)`. That is `A`.

The `−1` in `U` is not an error. `u₂` must point along `(0, −3)`, which points down.

*When a column has length zero.* Take `A = [[1, 2, 3], [2, 4, 6], [1, 0, 1]]`. Its third column is the sum of the first two, so its rank is at most 2. The first two columns are independent: if `a(1, 2, 1) + b(2, 4, 0) = 0`, the third coordinate gives `a = 0`, and the first then gives `2b = 0`, so `b = 0`. Thus the rank is at least 2 and hence exactly 2. Three orthogonal columns of `C` with rank 2 means one of them is the zero vector. A zero vector cannot be divided by its length (0/0). So: normalize the two nonzero columns to get `u₁, u₂`; then **complete** to a basis of `ℝ³` by taking the standard vectors `e₁, e₂, e₃` in turn, subtracting from each its components along the `u` vectors already found, and keeping the first result that is not zero, normalized. That subtraction is one Gram–Schmidt step (lesson 027). The singular value for the completed direction is 0.

**In Python, line by line.** NumPy is used from here on for brevity; the rotation is the same one, written with column slices: `C[:, [p, q]] @ J` multiplies the two chosen columns by the 2-by-2 block, reading both old columns before writing.

<!-- run:070-10 -->
```python
import numpy as np

A = np.array([[1.0, 2.0, 3.0],
              [2.0, 4.0, 6.0],
              [1.0, 0.0, 1.0]])          # column 3 = column 1 + column 2: rank 2

# One-sided Jacobi in NumPy: the same rotation as before, written with array slices.
C, V = A.copy(), np.eye(3)
for sweep in range(20):
    for p in range(2):
        for q in range(p + 1, 3):
            alpha, beta, gamma = C[:, p] @ C[:, p], C[:, q] @ C[:, q], C[:, p] @ C[:, q]
            if gamma == 0.0:
                continue
            d = (beta - alpha) / 2.0
            t = np.copysign(1.0, d) * gamma / (abs(d) + np.hypot(d, gamma)) if d != 0.0 else 1.0
            c = 1.0 / np.sqrt(1.0 + t * t)
            s = t * c
            J = np.array([[c, s], [-s, c]])
            C[:, [p, q]] = C[:, [p, q]] @ J
            V[:, [p, q]] = V[:, [p, q]] @ J

norms = np.linalg.norm(C, axis=0)                     # length of each column of C
order = np.argsort(-norms)                            # largest first
C, V, norms = C[:, order], V[:, order], norms[order]  # the same permutation for all three
print("column lengths of C:", [f"{x:.6f}" if x > 1e-12 else "below 1e-12" for x in norms])

r = int(np.sum(norms > 1e-12))                        # number retained by this chosen cutoff
U = np.zeros((3, 3))
U[:, :r] = C[:, :r] / norms[:r]                       # normalize the retained columns only
candidate = np.eye(3)                                 # complete U: Gram-Schmidt on e1, e2, e3
filled = r
for e in candidate.T:
    w = e - U[:, :filled] @ (U[:, :filled].T @ e)     # remove the part along the columns we have
    if np.linalg.norm(w) > 1e-8 and filled < 3:
        U[:, filled] = w / np.linalg.norm(w)
        filled += 1
Sigma = np.zeros((3, 3))
Sigma[:r, :r] = np.diag(norms[:r])                    # the dropped column gets a chosen zero scale

print("rank found:", r)
print("singular values:", np.round(np.diag(Sigma), 6), "  NumPy:", np.round(np.linalg.svd(A, compute_uv=False), 6))
print("U^T U = I:", bool(np.allclose(U.T @ U, np.eye(3))), "  V^T V = I:", bool(np.allclose(V.T @ V, np.eye(3))))
print("A = U Sigma V^T:", bool(np.allclose(A, U @ Sigma @ V.T)))
print("last column of V (input direction sent to zero):", np.round(V[:, 2] / V[2, 2], 6))
print("A times that direction:", np.round(A @ (V[:, 2] / V[2, 2]), 10))
```
<!-- out:070-10 -->
```text
column lengths of C: ['8.435449', '0.918264', 'below 1e-12']
rank found: 2
singular values: [8.435449 0.918264 0.      ]   NumPy: [8.435449 0.918264 0.      ]
U^T U = I: True   V^T V = I: True
A = U Sigma V^T: True
last column of V (input direction sent to zero): [-1. -1.  1.]
A times that direction: [0. 0. 0.]
```

Line by line after the loop: `norms` are the column lengths; `order` sorts them; the next line applies one permutation to `C`, `V` and `norms` together. `r` counts columns retained by the absolute cutoff `1e-12`. This is a truncation policy, not a test of exact rank or of whether division is possible: a positive column below the cutoff still has a direction. The exact rank 2 was proved above from dependence and independence. The program assigns the dropped scale zero and checks the resulting approximate reconstruction. The `for e in candidate.T` loop is the completion. The output reports a threshold count of 2 under the label "rank found". The scales agree with NumPy to the displayed precision, and the orthogonality and reconstruction checks pass their floating-point tolerances. The last two lines show what the zero column means: the matching column of `V`, rescaled, is `(−1, −1, 1)`, and `A` times it is zero, because `−(column 1) − (column 2) + (column 3) = 0`. Zero columns of `C` name the input directions that `A` sends to zero (the nullspace of lesson 025).

**Common mistake.** Dividing a zero column by a tiny substitute such as `1e-300` to avoid a division error. The result is still the zero vector, not a unit vector, and `U` is then not orthogonal. Worked solution 16 says the same. The branch must be explicit: count nonzero columns, normalize those, complete the rest.

**Common mistake.** Reading the theorem as "the iterates `V_k` converge". The section's last sentence rules that reading out. What converges for certain is the energy, to zero.

**Why a researcher cares.** The proof technique here (bounded iterates, extract a convergent subsequence, pass identities to the limit by continuity) is how existence results are proved without knowing the limit in advance. The practical lesson is separate: when you compare singular **vectors** between two runs, two libraries or two checkpoints, differences can be legitimate. The next part shows how much freedom there is.

## Full, thin, compact, zero, and repeated modes

For the full SVD, U is m-by-m, V n-by-n, Σ m-by-n. Let p=min(m,n). The thin SVD uses their first p columns and a p-by-p diagonal: `A=U_p Σ_p V_pᵀ`, with U_p m-by-p and V_p n-by-p. If r<p, those factors include zero singular modes and corresponding orthonormal completions. The compact rank-r factorization retains only positive modes: `A=U_r Σ_r V_rᵀ`. For A=0 this compact product is an empty sum, while full and thin factors still require valid orthonormal bases and zero Σ.

For a wide matrix, n>m, C has n orthogonal columns but at most m can be nonzero. Input zero modes beyond the thin list belong to the remaining columns of full V. There cannot be n orthonormal output directions in ℝᵐ. Do not normalize every C column and pretend this yields an m-by-n matrix with n orthonormal columns.

Positive repeated singular values permit common rotations within the paired left/right subspaces: replacing U_block by U_block W and V_block by V_block W for an orthogonal W preserves the product because σI commutes with W. Individual vector signs can likewise change together. Zero left and right modes have independent basis freedom, because they contribute zero to the reconstruction. Comparing literal singular-vector entries between two valid implementations is therefore not a general correctness test.

### Step by step: three shapes for one factorization, and how much the factors can differ

**Say it aloud.** Read `p = min(m, n)` as "p is the smaller of m and n". Read `A = U_p Σ_p V_pᵀ` as "A equals U p, sigma p, V p transpose": the **thin** SVD, which keeps `p` columns. Read `A = U_r Σ_r V_rᵀ` as the **compact** SVD, which keeps only the `r` columns with positive singular values. A "mode" is one triple: a singular value with its output direction and its input direction.

**How to think about it.**

1. *What changes between full, thin and compact?* Only how many columns are kept: `m` and `n`; `p` and `p`; `r` and `r`. The product is the same matrix `A` in all three.
2. *Why can columns be dropped?* A column of `U` that meets only zeros of `Σ` contributes nothing to the product.
3. *Which one does a library return?* NumPy: with `full_matrices=True` (the default) the shapes are `(M, M)` and `(N, N)`; otherwise `(M, K)` and `(K, N)` with `K = min(M, N)` (Sources, item 1). Neither is the compact form. In exact arithmetic, compact factors retain all positive values. A numerical threshold instead selects a truncated approximation; it need not identify exact zeros.
4. *What is unique?* The singular values. Not the vectors.

**By hand, every step.** `A = [[2, 0, 0], [0, 0, 0]]`: `m = 2`, `n = 3`, `p = 2`, `r = 1`.

1. Full: `U = I₂` (2-by-2), `Σ = [[2, 0, 0], [0, 0, 0]]` (2-by-3), `V = I₃` (3-by-3). Product: `I₂ Σ I₃ = Σ = A`.
2. Thin: keep the first `p = 2` columns of `U` and `V` and the 2-by-2 block of `Σ`. `U_p = I₂`, `Σ_p = [[2, 0], [0, 0]]`, `V_p` is 3-by-2 with columns `e₁, e₂`. Product: `Σ_p V_pᵀ = [[2, 0], [0, 0]]·[[1, 0, 0], [0, 1, 0]] = [[2, 0, 0], [0, 0, 0]]`.
3. Compact: keep `r = 1` column. `U_r = (1, 0)ᵀ`, `Σ_r = [2]`, `V_r = (1, 0, 0)ᵀ`. Product: `2·(1, 0)ᵀ(1, 0, 0) = [[2, 0, 0], [0, 0, 0]]`.
4. Count the zero modes. Output side: `e₂` (one direction never reached). Input side: `e₂` and `e₃` (two directions sent to zero).

*Repeated values.* `A = 2I₂`. For any orthogonal `W`: `W(2I)Wᵀ = 2WWᵀ = 2I`. So `U = W, Σ = 2I, V = W` is a valid SVD for every rotation `W`. There are infinitely many, and no entry of `U` is determined by `A`.

**In Python, line by line.**

<!-- run:070-11 -->
```python
import numpy as np

A = np.array([[2.0, 0.0, 0.0],
              [0.0, 0.0, 0.0]])          # m = 2 rows, n = 3 columns, rank r = 1

U, s, Vt = np.linalg.svd(A)                               # full
print("full:    U", U.shape, " s", s.shape, " Vt", Vt.shape, "  s =", s)
U_thin, s_thin, Vt_thin = np.linalg.svd(A, full_matrices=False)   # thin
print("thin:    U", U_thin.shape, " s", s_thin.shape, " Vt", Vt_thin.shape)
r = int(np.sum(s > 1e-12))
U_r, s_r, Vt_r = U[:, :r], s[:r], Vt[:r, :]               # retained modes under the chosen threshold
print("compact: U", U_r.shape, " s", s_r.shape, " Vt", Vt_r.shape)

Sigma = np.zeros((2, 3))
Sigma[:2, :2] = np.diag(s)
print("full reconstructs A:   ", bool(np.allclose(U @ Sigma @ Vt, A)))
print("thin reconstructs A:   ", bool(np.allclose((U_thin * s_thin) @ Vt_thin, A)))
print("compact reconstructs A:", bool(np.allclose((U_r * s_r) @ Vt_r, A)))

# Repeated singular values: A = 2 I has many valid singular vector choices.
theta = 0.7
W = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
A2 = 2.0 * np.eye(2)
print("W (2 I) W^T equals 2 I for a rotation W:", bool(np.allclose(W @ (2.0 * np.eye(2)) @ W.T, A2)))
print("W differs from the identity:", bool(not np.allclose(W, np.eye(2))))
```
<!-- out:070-11 -->
```text
full:    U (2, 2)  s (2,)  Vt (3, 3)   s = [2. 0.]
thin:    U (2, 2)  s (2,)  Vt (2, 3)
compact: U (2, 1)  s (1,)  Vt (1, 3)
full reconstructs A:    True
thin reconstructs A:    True
compact reconstructs A: True
W (2 I) W^T equals 2 I for a rotation W: True
W differs from the identity: True
```

`U[:, :r]` is "the first `r` columns of `U`"; `Vt[:r, :]` is "the first `r` rows of `Vt`", because NumPy returns `Vᵀ`, with the input directions as rows. `(U_r * s_r) @ Vt_r` scales column `j` of `U_r` by `s_r[j]` and multiplies; it is `U_r Σ_r V_rᵀ` without building `Σ`. All three shapes reproduce `A`. The last two lines are the repeated-value freedom: a rotation `W` by 0.7 radians gives another valid pair of factors for `2I`.

**Common mistake.** Testing an SVD routine by comparing its `U` and `V` entry by entry with another library's. With a repeated singular value, or a zero one, or only a sign flip, two correct routines disagree. Compare singular values, the reconstruction `UΣVᵀ`, and orthogonality; for a repeated value compare the projector `U_block U_blockᵀ` onto the subspace.

**Common mistake.** For a wide matrix, normalizing every column of `C` and calling the result `U`. A 2-by-3 matrix has output space `ℝ²`, which holds at most 2 orthonormal vectors. The section after next shows what a program does when asked for 3.

**Why a researcher cares.** In low-rank adaptation the update is stored in compact form by construction: Hu and co-authors write the adapted weight as `W₀ + ΔW = W₀ + BA` with `B` of shape `d × r` and `A` of shape `r × k` (Sources, item 6), which has the shape pattern of `U_r Σ_r` times `V_rᵀ`. The nonuniqueness above has a direct consequence there: `B` and `A` are not determined by `ΔW` (replace `B` by `BM` and `A` by `M⁻¹A` for any invertible `M`), so comparing two trained adapters factor by factor is meaningless; compare the products or the subspaces. [Chapter 17, section 17.9](../../../tutorial/17_linear_algebra_deeper.md) derives LoRA, and line 211 of [code/11_linear_algebra_lora.py](../../../code/11_linear_algebra_lora.py) calls `torch.linalg.svd(Wfc, full_matrices=False)`, the thin form.

## What an exact finite iterate can establish

For an exact finite C=A V, let G=CᵀC and D be its diagonal part. Write E=G−D, so `‖E‖₂≤‖E‖F=h`. The eigenvalue variational argument from lesson 069, applied to Rayleigh quotients of these symmetric matrices, gives `|λ_j(G)−λ_j(D)|≤‖E‖₂`: every unit-vector quotient differs by at most ‖E‖₂, and taking the same nested minima/maxima preserves that bound.

G and D are positive semidefinite, and D's eigenvalues are sorted squared column norms. For a,b≥0, `|√a−√b|≤√|a−b|`, because `√(b+d)≤√b+√d` for d≥0, as squaring shows. Thus the sorted column-norm estimates satisfy

```text
|σ_j(A)−sorted_column_norm_j(C)|≤√‖E‖₂≤√h=ℰ^(1/4),
```

using n values with forced trailing zeros for a wide matrix, then restricting to the usual p-list. This bound is exact and can be extremely loose for small singular values. It controls absolute value error, not relative value error or vector error.

If all retained column lengths are at least a positive s_min, their normalized U columns have off-diagonal dot products `g_ij/(σ_iσ_j)`, so the Frobenius orthogonality defect is at most `h/s_min²`. A small absolute Gram off-diagonal norm can therefore conceal poor geometry among very short columns. Normalized correlation tests answer a different question from a global absolute stopping scale.

These statements treat the finite C,V and their products exactly. A computed Gram matrix, rounded rotation, or measured norm adds further errors. They do not turn a displayed off-diagonal number into a certified singular-value enclosure without additional error bounds.

### Step by step: how good is an unfinished run?

**A correction to the text above.** The denominator `σ_iσ_j` in the normalized-column formula must mean the product of the current column lengths, not the true singular values `σ_i(A), σ_j(A)` used just above it. Write `ℓ_i = ‖c_i‖₂ > 0` for a retained column's length. Then `u_i = c_i/ℓ_i` gives `u_iᵀu_j = (c_iᵀc_j)/(ℓ_iℓ_j) = g_ij/(ℓ_iℓ_j)`. Before the two-column example's rotation, the length product is `√((369/25)(481/25))`, whereas the true singular-value product is `5·3 = 15`; these are different. Only the current lengths are bounded below by the stated `s_min`.

A program stops after finitely many rotations. The columns of its `C` are not exactly perpendicular. This section asks what the column lengths are then worth as estimates of the singular values.

**Say it aloud.** Read `E = G − D` as "E equals G minus D", "the off-diagonal part of the Gram matrix". Read `‖E‖₂ ≤ ‖E‖F = h` as "the operator norm of E is at most its Frobenius norm, which is h". Read `|σ_j(A) − sorted_column_norm_j(C)| ≤ √h` as "the j-th singular value and the length of the j-th longest column differ by at most the square root of h". Read `ℰ^(1/4)` as "the fourth root of the energy". Read `h/s_min²` as "h over s min squared".

**How to think about it.**

1. *What do I have?* A matrix `C = AV` whose columns are nearly perpendicular, and one number `h` that says how nearly.
2. *What do I want?* A guarantee: how far can each column length be from the true singular value?
3. *Where does the square root come from?* `h` lives on the scale of **squared** lengths (it is built from dot products). Singular values are lengths. Going from squares to lengths takes a square root, and the square root of a small number is much larger than the number: `√10⁻⁸ = 10⁻⁴`.
4. *What kind of error does it bound?* Absolute error. For a singular value of size `10⁻¹²` an absolute error of `10⁻⁴` says nothing.
5. *What is it not saying?* Nothing about vectors, nothing about relative error, nothing about rounding in the computation of `h` itself.

Two facts connect the estimate to the earlier results. First, let `e_iᵀ` be row `i` of `E` and `x` a unit vector. Cauchy–Schwarz gives `(e_iᵀx)² ≤ ‖e_i‖₂²‖x‖₂² = ‖e_i‖₂²`. Summing rows gives `‖Ex‖₂² ≤ Σ_i ‖e_i‖₂² = ‖E‖F²`. Taking the largest value over unit `x` gives `‖E‖₂ ≤ ‖E‖F`. Second, `C = AV` with orthogonal `V` gives `G = Vᵀ(AᵀA)V`. If `AᵀA v = λv`, then `G(Vᵀv) = VᵀAᵀA v = λ(Vᵀv)`. The invertible map `Vᵀ` carries an eigenbasis to an eigenbasis, so the eigenvalues of `G` are the same `σ_j(A)²`, including the padded zeros for wide `A`.

**By hand, every step.** Use the 2-by-2 example **before** its rotation, as if the program had stopped at zero rotations.

1. `G = [[14.76, 7.68], [7.68, 19.24]]`, so `D = [[14.76, 0], [0, 19.24]]` and `E = [[0, 7.68], [7.68, 0]]`.
2. `h = ‖E‖F = √(7.68² + 7.68²) = 7.68·√2 ≈ 10.861`.
3. Eigenvalues: of `D`, sorted decreasing, `19.24` and `14.76`. Of `G`: the squared singular values `25` and `9`.
4. Eigenvalue differences: `|25 − 19.24| = 5.76` and `|9 − 14.76| = 5.76`. Both are at most `‖E‖₂`, which for this `E` is `7.68`. The first inequality holds.
5. Square roots. Column lengths sorted: `√19.24 ≈ 4.386` and `√14.76 ≈ 3.842`. True singular values: 5 and 3. Errors from the unrounded lengths: `|5 − √19.24| ≈ 0.614` and `|3 − √14.76| ≈ 0.842` (three decimal places).
6. The bound: `√h = √(7.68√2) ≈ 3.296` (three decimal places). Both errors are below it.
7. The small fact used, `|√a − √b| ≤ √|a − b|`, on these numbers: `|√25 − √19.24| ≈ 0.614` (three decimal places) and `√|25 − 19.24| = √5.76 = 2.4`. True, with room.

*The second estimate.* Suppose two retained columns have lengths at least `s_min = 10⁻⁴` and `h = 10⁻¹²`. Write their positive lengths as `ℓ₁, ℓ₂`. Their normalized dot product is `g₁₂/(ℓ₁ℓ₂)`, with denominator at least `10⁻⁴ × 10⁻⁴ = 10⁻⁸`. The **Frobenius orthogonality defect** is `‖UᵀU − I‖F`, which counts both off-diagonal positions. For two columns, `h = √(g₁₂² + g₂₁²) = √2|g₁₂|` and `‖UᵀU − I‖F = √2|g₁₂|/(ℓ₁ℓ₂) = h/(ℓ₁ℓ₂)`. The two factors of `√2` are already included in the two norms. Therefore the defect is at most `10⁻¹²/10⁻⁸ = 10⁻⁴`: eight digits of the "tiny" `h` were spent on the division. For any retained set `R`, the same argument gives `‖UᵀU − I‖F² = Σ_(i,j∈R, i≠j) g_ij²/(ℓ_i²ℓ_j²) ≤ h²/s_min⁴`, since each length is at least `s_min` and the retained sum is at most the full off-diagonal energy.

**In Python, line by line.** The 4-by-3 matrix, cyclic order, six rotations. Before each rotation the program prints `h`, the bound `√h`, and the true largest error of the sorted column lengths (true values from NumPy).

<!-- run:070-12 -->
```python
import math
import numpy as np

A = np.array([[4.0, 0.0, 2.0],
              [1.0, 3.0, 0.0],
              [0.0, 1.0, 1.0],
              [2.0, 1.0, 3.0]])
true_sigma = np.linalg.svd(A, compute_uv=False)

C = A.copy()
print("rotations   h = off-diagonal norm   bound sqrt(h)   actual largest error of sorted column norms")
count = 0
for sweep in range(2):
    for p in range(2):
        for q in range(p + 1, 3):
            G = C.T @ C
            h = math.sqrt(sum(G[i, j] ** 2 for i in range(3) for j in range(3) if i != j))
            estimate = np.sort(np.linalg.norm(C, axis=0))[::-1]
            error = np.max(np.abs(estimate - true_sigma))
            print(f"{count:>5}       {h:.3e}             {math.sqrt(h):.3e}       {error:.3e}"
                  f"   within bound: {error <= math.sqrt(h) + 1e-15}")
            alpha, beta, gamma = G[p, p], G[q, q], G[p, q]
            if gamma != 0.0:
                d = (beta - alpha) / 2.0
                t = math.copysign(1.0, d) * gamma / (abs(d) + math.hypot(d, gamma)) if d != 0.0 else 1.0
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                C[:, [p, q]] = C[:, [p, q]] @ np.array([[c, s], [-s, c]])
            count += 1
```
<!-- out:070-12 -->
```text
rotations   h = off-diagonal norm   bound sqrt(h)   actual largest error of sorted column norms
    0       2.177e+01             4.666e+00       1.565e+00   within bound: True
    1       2.059e+01             4.538e+00       1.236e+00   within bound: True
    2       2.350e+00             1.533e+00       8.577e-02   within bound: True
    3       1.391e+00             1.180e+00       6.182e-03   within bound: True
    4       3.101e-01             5.569e-01       4.503e-04   within bound: True
    5       1.213e-02             1.101e-01       3.427e-06   within bound: True
```

Read the table by rows. The bound holds on every line. It is also loose on every line, and looser as the run proceeds: at 5 rotations the bound is `0.11` and the actual error is `3.4 × 10⁻⁶`. That looseness is what "can be extremely loose" in the section means. The bound is a guarantee you can state without knowing the answer; the actual error is something you can see only because this example has a reference.

**Common mistake.** Reporting `h` itself as the accuracy of the singular values. `h = 10⁻⁸` supports the statement "each singular value is within `10⁻⁴`", by this theorem, and no stronger one.

**Common mistake.** Treating a printed `h` as exact. The program computed `G` in floating point. The theorem is about the exact `G` of the stored `C`. The section's last paragraph makes the same separation.

**Why a researcher cares.** Small singular values of weight or activation matrices are where questions about rank are decided, and they are the values an absolute guarantee covers worst. When a paper reports a numerical rank from a threshold on singular values, ask whether the values near the threshold are known to a relative accuracy that makes the count meaningful. Demmel and Veselić showed that the Jacobi method "computes small eigenvalues of symmetric positive definite matrices with a uniformly better relative accuracy bound than QR, divide and conquer, traditional bisection, or any algorithm which first involves tridiagonalizing the matrix", and state "similar results for using one-sided Jacobi for the singular value decomposition of a general matrix" (Sources, item 5). That result is about relative accuracy, the kind this section's bound does not give.

## Wide finite iterates have a normalized-correlation barrier

Suppose a finite wide iterate has n>m nonzero columns and normalize all of them to form Z. Its Gram matrix G=ZᵀZ has diagonal ones, trace n, and rank at most m. Let its nonnegative eigenvalues be λ_i. Cauchy–Schwarz on at most m nonzero eigenvalues gives

```text
‖G‖F²=Σ_i λ_i²≥(Σ_i λ_i)²/m=n²/m.
```

Subtract the n diagonal squares: ordered off-diagonal energy is at least `n(n−m)/m`. Dividing by the number n(n−1) of ordered off-diagonal positions gives

```text
max_(i≠j)|g_ij|≥√((n−m)/(m(n−1))).
```

For m=2,n=3 the maximum normalized correlation is at least one half. All three nonzero columns cannot become arbitrarily close to perpendicular in a two-dimensional output space, even if one has a minuscule norm. The exact limit theorem forces zero columns; a finite positive column is not automatically already zero. A raw wide Jacobi primitive can therefore reach a cap or stagnate honestly instead of declaring all its positive columns orthogonal.

The same argument uses exact rank instead of ambient dimension. If there are N nonzero columns and their exact rank is r<N, normalization preserves rank, and Cauchy–Schwarz on at most r positive Gram eigenvalues gives maximum normalized correlation at least `√((N−r)/(r(N−1)))`. This also applies to a tall rank-deficient matrix; transposing wide inputs removes the ambient dimension barrier, not every rank-deficient positive-column barrier. A rounded invariant C≈AV does not prove rank(C)=rank(A): tiny arithmetic perturbations can change rank. Use the theorem with the exact real rank of the specified C, not an unproved rank transferred from the intended input. A numerical failure or explicit approximation policy remains separate from a declaration that a positive raw column is zero.

A higher-level numerical SVD can avoid that dimension barrier by applying Jacobi to the transpose when the input is wide. Given A=U_L B V_Rᵀ, compute the tall transposed problem

```text
Bᵀ=U_T Σ_T V_Tᵀ,
A=(U_L V_T) Σ_Tᵀ (V_R U_T)ᵀ.
```

For m<n, U_T has thin shape n-by-m and V_T m-by-m. The original thin left factor U_L V_T is m-by-m; the original thin right factor V_R U_T is n-by-m. There are only m raw scales, matching the usual p-list. For full original V, complete U_T to an n-by-n orthonormal basis before multiplying by V_R. The transpose exchanges left and right recovery roles, not just the number of rows in an array.

This branch avoids silently discarding dimension-forced positive modes in a finite wide iterate. Represented zero columns and positive weak modes still need their own completion and geometry checks. Optional deliberate truncation is a different approximation: it must retain raw norms, dropped indices, discarded energy, and reconstruction error. An effective-rank estimate from lesson 069 is metadata about resolution and uncertainty; it does not silently modify a raw factorization.

### Step by step: three arrows in a plane cannot all be perpendicular

**Say it aloud.** Read "normalized correlation" as "the dot product of two columns after each has been scaled to length one"; it is the cosine of the angle between them. Read `max_(i≠j)|g_ij| ≥ √((n−m)/(m(n−1)))` as "the largest absolute off-diagonal entry is at least the square root of n minus m, over m times n minus one". For `m = 2, n = 3` say "at least one half". "Wide" means more columns than rows (`n > m`); "tall" means more rows than columns.

**How to think about it.**

1. *What are the objects?* `n` unit vectors living in a space of dimension `m`, with `n > m`.
2. *What is the claim?* They cannot all be mutually perpendicular, and more than that, some pair must have a cosine of at least a specific size.
3. *What is the smallest example?* Three arrows in a plane. Two can be perpendicular. The third must lean toward one of them or its opposite.
4. *Why does this matter for Jacobi?* The method tries to make all `n` columns perpendicular. For a wide matrix that can happen only by some columns becoming exactly zero. A finite run leaves them tiny but not zero, and a tiny nonzero column still has a direction.
5. *What is it not saying?* It is not an obstacle to computing the SVD of a wide matrix. Transpose first and the obstacle is gone.

**By hand, every step.** `m = 2`, `n = 3`. `Z` has three unit columns in `ℝ²`; `G = ZᵀZ` is 3-by-3.

1. Diagonal of `G`: each entry is a unit vector dotted with itself, 1. So the trace (sum of the diagonal) is 3.
2. The trace equals the sum of the eigenvalues: `λ₁ + λ₂ + λ₃ = 3`.
3. The rank of `G` is at most `m = 2` (it is built from vectors in a plane), so at most two eigenvalues are nonzero: `λ₁ + λ₂ = 3`, `λ₃ = 0`.
4. Cauchy–Schwarz for two numbers: `(λ₁ + λ₂)² ≤ 2(λ₁² + λ₂²)`. So `λ₁² + λ₂² ≥ 9/2 = 4.5`.
5. The spectral theorem gives `G = QΛQᵀ`, where `Q` is orthogonal and `Λ` is diagonal with the eigenvalues. Orthogonal multiplication on either side preserves the Frobenius norm, as proved in the energy section. Thus `‖G‖F² = ‖Λ‖F² = Σ_i λ_i²`: the sum of squared entries equals the sum of squared eigenvalues. So the nine squared entries of `G` add to at least 4.5.
6. The three diagonal entries contribute `1 + 1 + 1 = 3`. The six off-diagonal entries contribute at least `4.5 − 3 = 1.5`.
7. The largest of six numbers is at least their average: the largest squared off-diagonal entry is at least `1.5/6 = 0.25`.
8. Take the square root: some pair has `|cosine| ≥ 0.5`. The formula agrees: `√((3 − 2)/(2·(3 − 1))) = √(1/4) = 1/2`.

Can 1/2 be attained? Arrows at 0°, 120° and 240°: every pair is 120° apart, and `cos 120° = −1/2`.

**In Python, line by line.**

<!-- run:070-13 -->
```python
import math
import numpy as np

m, n = 2, 3
barrier = math.sqrt((n - m) / (m * (n - 1)))
print(f"m = {m}, n = {n}: barrier sqrt((n-m)/(m(n-1))) = {barrier}")

angles = [0.0, 120.0, 240.0]                           # three unit vectors in the plane
Z = np.array([[math.cos(math.radians(a)) for a in angles],
              [math.sin(math.radians(a)) for a in angles]])
G = Z.T @ Z
print("Gram matrix of the three directions at 0, 120, 240 degrees:")
print(np.round(G, 6))
print("largest |off-diagonal| =", round(float(np.max(np.abs(G - np.diag(np.diag(G))))), 6))

rng = np.random.default_rng(0)
smallest = 1.0
for _ in range(100000):                                # random triples of unit vectors in the plane
    theta = rng.uniform(0, 2 * math.pi, size=3)
    Z = np.vstack([np.cos(theta), np.sin(theta)])
    G = Z.T @ Z
    worst = max(abs(G[0, 1]), abs(G[0, 2]), abs(G[1, 2]))
    smallest = min(smallest, worst)
print(f"100000 random triples: smallest 'largest |correlation|' found = {smallest:.4f} (never below 0.5)")
```
<!-- out:070-13 -->
```text
m = 2, n = 3: barrier sqrt((n-m)/(m(n-1))) = 0.5
Gram matrix of the three directions at 0, 120, 240 degrees:
[[ 1.  -0.5 -0.5]
 [-0.5  1.  -0.5]
 [-0.5 -0.5  1. ]]
largest |off-diagonal| = 0.5
100000 random triples: smallest 'largest |correlation|' found = 0.5045 (never below 0.5)
```

The Gram matrix of the three directions has every off-diagonal entry equal to `−0.5`, so the largest size is exactly the barrier. Among 100,000 random triples the smallest "largest |correlation|" found was `0.5045`: close to one half, never below it.

**Picture.** Look first at the left panel: three arrows from the origin to the unit circle, 120° apart, drawn solid, dashed and dotted. No pair is perpendicular; every pair has cosine `−1/2`. Then the right panel: a histogram of the largest pairwise |cosine| for 100,000 random triples. The dashed orange line marks 1/2. Notice that no bar lies to its left and that most triples are far to the right, near 1: a typical triple has two arrows nearly parallel or opposite. The proved floor is 1/2. It is attained when the three lines through the arrows are evenly spaced by 60° within a half-turn. Each arrow may independently point either way along its line: reversing it changes dot-product signs but preserves their absolute values. For example, arrows at 0°, 60° and 120° have pairwise dot products `1/2`, `−1/2` and `1/2`, so they attain the same floor without being evenly spaced around the full circle.

![Left: three unit vectors 120 degrees apart. Right: histogram of the largest pairwise cosine over random triples, never below one half](../../figures/070_wide_barrier.png)

Now the consequence for the method. Run Jacobi sweeps directly on a wide 2-by-3 matrix, then on its transpose. The correlation helper below requires finite positive computed norms and rejects other cases; the displayed runs satisfy that restriction.

<!-- run:070-14 -->
```python
import numpy as np

def sweep(C):
    """One cyclic sweep of one-sided Jacobi on the columns of C (in place)."""
    n = C.shape[1]
    for p in range(n - 1):
        for q in range(p + 1, n):
            alpha, beta, gamma = C[:, p] @ C[:, p], C[:, q] @ C[:, q], C[:, p] @ C[:, q]
            if gamma == 0.0:
                continue
            d = (beta - alpha) / 2.0
            t = np.copysign(1.0, d) * gamma / (abs(d) + np.hypot(d, gamma)) if d != 0.0 else 1.0
            c = 1.0 / np.sqrt(1.0 + t * t)
            s = t * c
            C[:, [p, q]] = C[:, [p, q]] @ np.array([[c, s], [-s, c]])

def max_correlation(C):
    """Largest |cosine| between two different columns, each column normalized on its own."""
    norms = np.linalg.norm(C, axis=0)
    if not np.all(np.isfinite(norms)) or np.any(norms == 0.0):
        raise ValueError("Zero or nonfinite column norm: this correlation demonstration needs positive norms")
    Z = C / norms
    G = Z.T @ Z
    return float(np.max(np.abs(G - np.diag(np.diag(G)))))

A = np.array([[1.0, 2.0, 3.0],
              [4.0, 5.0, 7.0]])              # wide: 2 rows, 3 columns

print("wide input, 3 columns in a 2-dimensional output space")
C = A.copy()
for k in range(1, 4):
    sweep(C)
    norms = np.sort(np.linalg.norm(C, axis=0))[::-1]
    third = f"{norms[2]:.1e}" if norms[2] > 1e-12 else "below 1e-12 (but not zero)"
    print(f"  after sweep {k}: column lengths {norms[0]:.6f} {norms[1]:.6f} {third}"
          f"   largest normalized correlation {max_correlation(C):.3f}")
print("  barrier for m = 2, n = 3: 0.5")

print("the transpose: 2 columns in a 3-dimensional output space")
C = A.T.copy()
for k in range(1, 4):
    sweep(C)
    norms = np.sort(np.linalg.norm(C, axis=0))[::-1]
    print(f"  after sweep {k}: column lengths {norms[0]:.6f} {norms[1]:.6f}"
          f"   largest normalized correlation below 1e-12: {max_correlation(C) < 1e-12}")
print("  NumPy singular values of A:", np.round(np.linalg.svd(A, compute_uv=False), 6))
```
<!-- out:070-14 -->
```text
wide input, 3 columns in a 2-dimensional output space
  after sweep 1: column lengths 10.181461 0.442044 3.8e-01   largest normalized correlation 0.999
  after sweep 2: column lengths 10.181472 0.581063 1.8e-04   largest normalized correlation 1.000
  after sweep 3: column lengths 10.181472 0.581063 below 1e-12 (but not zero)   largest normalized correlation 1.000
  barrier for m = 2, n = 3: 0.5
the transpose: 2 columns in a 3-dimensional output space
  after sweep 1: column lengths 10.181472 0.581063   largest normalized correlation below 1e-12: True
  after sweep 2: column lengths 10.181472 0.581063   largest normalized correlation below 1e-12: True
  after sweep 3: column lengths 10.181472 0.581063   largest normalized correlation below 1e-12: True
  NumPy singular values of A: [10.181472  0.581063]
```

On the wide input the third column shrinks at every sweep, to `1.8 × 10⁻⁴` and then below `10⁻¹²`, but it never becomes exactly zero in this run, and the largest normalized correlation stays at 1.000: far above the floor of 0.5, nowhere near "perpendicular". A stopping test on normalized correlation would never pass. The two long columns do carry the right singular values, `10.181472` and `0.581063`. On the transpose (3 rows, 2 columns) one sweep passes the test, with the same two values. That is the route the section recommends: for a wide matrix, work on the transpose, then exchange the roles of the left and right factors.

**Common mistake.** Transposing the matrix and forgetting to exchange the factors. If `Aᵀ = U_T Σ V_Tᵀ` then `A = V_T Σᵀ U_Tᵀ`: the left factor of `A` is the **right** factor of `Aᵀ`.

**Common mistake.** Declaring the tiny third column "zero" without saying so. Dropping it is a decision (a truncation). The section's last paragraph requires that the decision be recorded with the raw length, the dropped index, and the reconstruction error.

**Why a researcher cares.** The same counting argument is why `n` feature directions packed into `m < n` dimensions must interfere. If a layer of width `m` represents `n > m` unit-length features, some pair has `|cosine| ≥ √((n − m)/(m(n − 1)))`; for `n` much larger than `m` this is close to `1/√m`. That number is a floor on interference, derived here from rank alone. It is a consequence of this section's inequality, stated here as an application; no outside source is cited for it.

## A computed stopping contract must name its evidence

In exact arithmetic the off-diagonal energy tends to zero, and a jointly convergent subsequence constructs SVD factors; convergence of the entire basis sequence is not asserted. A usable finite implementation must specify accepted shapes/dtypes, owned copies, scaling, pivot ties, arithmetic order, a tolerance, an iteration cap, and a failure result. One rotation is one iteration here; a full sweep is a different counting unit.

Useful finite diagnostics are `‖A−UΣVᵀ‖F/‖A‖F`, `‖UᵀU−I‖F`, `‖VᵀV−I‖F`, the C≈AV invariant, Gram off-diagonal norm, and maximum normalized column correlation. A zero A needs an absolute reconstruction check rather than division by zero. Normalized correlation can be computed by dotting separately normalized nonzero columns; dividing γ by a product of tiny norms can itself underflow. Zero norms are explicit branches, not a request to divide by a tiny substitute.

If Gram computations report γ=0 while separately normalized nonzero columns still have large correlation, the program has not demonstrated orthogonalization. Report stagnation or range failure. If the cap is reached before the declared gates hold, return a nonconverged candidate with diagnostics. A small absolute Gram number alone must not be promoted to a positive-column orthogonality result.

Global max-absolute scaling and local scaled norms reduce some overflow/underflow risks. They can still erase nonzero represented components at extreme dynamic range; restored singular scales can overflow. Detect/report those cases or explicitly limit the domain. The exact contraction theorem is not an all-range stability guarantee for those operations. No finite test suite supplies the missing operation-level proof by itself.

Zero-mode completion also has arithmetic errors. A computed set of normalized columns may be slightly nonorthogonal, so completing it with additional vectors needs checks. Repeated scales require comparison of invariant subspaces or projectors when appropriate, rather than literal vector entries. Two numerical implementations agreeing on singular values is useful evidence but is not automatically an exact oracle for a tiny scale.

### Step by step: what a finished run must report, and one test that lies

**Say it aloud.** Read `‖A − UΣVᵀ‖F/‖A‖F` as "the Frobenius norm of A minus U sigma V transpose, divided by the Frobenius norm of A"; by meaning, "the relative reconstruction error". Read `‖UᵀU − I‖F` as "the Frobenius norm of U transpose U minus the identity", "how far the columns of U are from orthonormal". A "contract" is a written statement of what a function accepts, what it returns, and what it reports when it cannot finish. A "cap" is the largest number of iterations allowed.

**How to think about it.**

1. *What can go wrong silently?* The loop ends because the cap was reached, and the caller reads the returned numbers as an SVD.
2. *What separates "finished" from "stopped"?* A flag in the result, set only when the stopping test passed.
3. *Which check catches which failure?* Reconstruction catches wrong bookkeeping (a missing accumulator, a wrong sort). It does **not** catch an unfinished run, as the program below shows. Orthogonality of `U` catches an unfinished run. Normalized correlation catches short columns that an absolute test would wave through.
4. *What is the unit of counting?* Say whether a cap counts rotations or sweeps.

**By hand, every step.** Why reconstruction cannot detect an unfinished run. At any stage `C = AV` with `V` orthogonal. Normalize the columns: `C = UΣ` where `Σ` holds the column lengths and `U` the unit columns. Then `UΣVᵀ = CVᵀ = AVVᵀ = A`. Each equality holds whether or not the columns of `C` are perpendicular. So `A = UΣVᵀ` at **every** iteration, including iteration zero, where `V = I`, `Σ` is the list of column lengths of `A`, and `U` is `A` with normalized columns. What fails at iteration zero is `UᵀU = I`.

The test that lies. Two columns `a = (10⁻⁷, 0)` and `b = (10⁻⁷, 10⁻⁷)`.

1. Raw dot product: `a·b = 10⁻⁷ × 10⁻⁷ + 0 × 10⁻⁷ = 10⁻¹⁴`.
2. An absolute test "`|a·b| ≤ 10⁻¹²`" passes: `10⁻¹⁴ ≤ 10⁻¹²`.
3. Lengths: `‖a‖ = 10⁻⁷`, `‖b‖ = √2 × 10⁻⁷`.
4. Normalized: `a/‖a‖ = (1, 0)`, `b/‖b‖ = (1/√2, 1/√2)`. Their dot product is `1/√2 ≈ 0.7071`.
5. The angle is `45°`. The columns are nowhere near perpendicular; the absolute test passed only because the columns are short.

**In Python, line by line.** A Jacobi routine that returns its evidence. The stopping test is the largest normalized correlation; the cap counts sweeps; the result is a dictionary that includes `converged`. This demonstration requires finite, strictly positive computed column norms. It rejects zero or nonfinite norms before testing convergence or dividing by them, because it does not implement zero-mode completion or recovery from range failure. It returns column-length estimates and diagnostics; `U` and `V` are computed locally and are not returned.

<!-- run:070-15 -->
```python
import numpy as np

def one_sided_jacobi(A, cap_sweeps, corr_tol=1e-12):
    """Return column-length estimates, a stopping flag, a sweep count and diagnostics, not U or V.
    Require finite positive computed column norms; zero-mode completion is not implemented."""
    m, n = A.shape
    C, V = A.astype(float).copy(), np.eye(n)
    sweeps_done, passed = 0, False
    while True:
        norms = np.linalg.norm(C, axis=0)
        if not np.all(np.isfinite(norms)) or np.any(norms == 0.0):
            raise ValueError("Zero or nonfinite column norm: completion or range handling required")
        Z = C / norms                                    # every norm was checked before division
        G = Z.T @ Z
        worst = float(np.max(np.abs(G - np.diag(np.diag(G)))))
        if worst <= corr_tol:
            passed = True
            break
        if sweeps_done >= cap_sweeps:
            break                                          # cap reached: stop, and say so
        for p in range(n - 1):
            for q in range(p + 1, n):
                alpha, beta, gamma = C[:, p] @ C[:, p], C[:, q] @ C[:, q], C[:, p] @ C[:, q]
                if gamma == 0.0:
                    continue
                d = (beta - alpha) / 2.0
                t = np.copysign(1.0, d) * gamma / (abs(d) + np.hypot(d, gamma)) if d != 0.0 else 1.0
                c = 1.0 / np.sqrt(1.0 + t * t)
                J = np.array([[c, t * c], [-t * c, c]])
                C[:, [p, q]] = C[:, [p, q]] @ J
                V[:, [p, q]] = V[:, [p, q]] @ J
        sweeps_done += 1
    order = np.argsort(-norms)
    sigma, U, V = norms[order], (C / norms)[:, order], V[:, order]
    return {"converged": passed, "sweeps": sweeps_done, "sigma": sigma,
            "reconstruction": np.linalg.norm(A - (U * sigma) @ V.T) / np.linalg.norm(A),
            "U_defect": np.linalg.norm(U.T @ U - np.eye(n)),
            "V_defect": np.linalg.norm(V.T @ V - np.eye(n)),
            "max_correlation": worst}

A = np.array([[4.0, 0.0, 2.0], [1.0, 3.0, 0.0], [0.0, 1.0, 1.0], [2.0, 1.0, 3.0]])
for cap in [0, 1, 10]:
    result = one_sided_jacobi(A, cap)
    defect = f"{result['U_defect']:.1e}" if result['U_defect'] > 1e-12 else "below 1e-12"
    corr = f"{result['max_correlation']:.1e}" if result['max_correlation'] > 1e-12 else "below 1e-12"
    print(f"cap {cap:>2}: converged {result['converged']}, sweeps {result['sweeps']}, column lengths {np.round(result['sigma'], 4)}")
    print(f"        reconstruction error below 1e-12: {bool(result['reconstruction'] < 1e-12)}"
          f"   ||V^T V - I|| below 1e-12: {bool(result['V_defect'] < 1e-12)}")
    print(f"        ||U^T U - I|| = {defect}   largest normalized correlation = {corr}")
print("NumPy singular values:", np.round(np.linalg.svd(A, compute_uv=False), 4))
try:
    one_sided_jacobi(np.diag([1.0, 0.0]), 0)
except ValueError as error:
    print(type(error).__name__ + ":", error)
```
<!-- out:070-15 -->
```text
cap  0: converged False, sweeps 0, column lengths [4.5826 3.7417 3.3166]
        reconstruction error below 1e-12: True   ||V^T V - I|| below 1e-12: True
        ||U^T U - I|| = 1.3e+00   largest normalized correlation = 8.2e-01
cap  1: converged False, sweeps 1, column lengths [5.8047 3.0389 1.7521]
        reconstruction error below 1e-12: True   ||V^T V - I|| below 1e-12: True
        ||U^T U - I|| = 8.3e-02   largest normalized correlation = 5.4e-02
cap 10: converged True, sweeps 3, column lengths [5.8081 3.0328 1.7516]
        reconstruction error below 1e-12: True   ||V^T V - I|| below 1e-12: True
        ||U^T U - I|| = below 1e-12   largest normalized correlation = below 1e-12
NumPy singular values: [5.8081 3.0328 1.7516]
ValueError: Zero or nonfinite column norm: completion or range handling required
```

Read the three blocks. With cap 0 the routine returns at once: "column lengths" `4.5826, 3.7417, 3.3166` (these are `√21, √14, √11`, the lengths of the columns of `A`, not singular values), reconstruction error below `10⁻¹²`, `V` orthogonal, and `‖UᵀU − I‖ = 1.3`. Reconstruction passed on a result that is not an SVD, as the hand argument predicted. With cap 1 the values are closer (`5.8047` against `5.8081`) and `U` is still off by `0.083`. With cap 10 the test passes after 3 sweeps and every diagnostic is at rounding level. Reconstruction and `V` orthogonality pass in all three cases. The convergence flag, `U` defect and maximum normalized correlation distinguish the unfinished runs from the completed run; the correlation directly controls the flag.

The final line shows the zero-norm rejection on `diag(1, 0)`. The routine refuses this unsupported completion case before it can claim convergence or form `0/0`.

Now the absolute test on short columns.

<!-- run:070-16 -->
```python
import math

C = [[1e-7, 1e-7],
     [0.0, 1e-7]]                        # two very short columns at 45 degrees to each other

a = [row[0] for row in C]
b = [row[1] for row in C]
gamma = sum(x * y for x, y in zip(a, b))                 # raw Gram off-diagonal entry
na, nb = math.hypot(*a), math.hypot(*b)
correlation = sum((x / na) * (y / nb) for x, y in zip(a, b))   # normalize first, then dot

print("raw Gram off-diagonal entry a.b =", gamma)
print("absolute test |a.b| <= 1e-12:", abs(gamma) <= 1e-12, "  <- would stop and call the columns orthogonal")
print("normalized correlation =", round(correlation, 6))
print("normalized test |corr| <= 1e-12:", abs(correlation) <= 1e-12)
print("angle between the columns:", round(math.degrees(math.acos(correlation)), 4), "degrees")
```
<!-- out:070-16 -->
```text
raw Gram off-diagonal entry a.b = 9.999999999999998e-15
absolute test |a.b| <= 1e-12: True   <- would stop and call the columns orthogonal
normalized correlation = 0.707107
normalized test |corr| <= 1e-12: False
angle between the columns: 45.0 degrees
```

**Common mistake.** Checking only `‖A − UΣVᵀ‖`. It is necessary and it is blind to non-convergence.

**Common mistake.** Returning the same type of result on success and on reaching the cap, with no flag. The caller cannot tell them apart. The original program in the last section of this lesson returns a boolean first for this reason.

**Why a researcher cares.** Iterative linear algebra inside training and analysis code fails quietly in this way: an eigenvalue or SVD routine that hit its iteration limit, a power iteration for a spectral norm run for a fixed small number of steps. Before trusting a spectrum, find out what the routine reports when it does not converge. LAPACK's Jacobi routine documents such a report: its header describes a return code for the case where the routine "did not converge in the maximal allowed number (30) of sweeps", and adds "The output may still be useful" (Sources, item 4).

## Python: verify both reduction accumulators exactly

The next block performs the rational hand reduction using its explicitly derived reflectors. All products use Fraction arithmetic. The two deliberate omissions test whether recovery uses each accumulator; a bidiagonal-looking intermediate alone cannot pass these checks.

```python
from fractions import Fraction as F

def matrix(rows):
    return [[F(x) for x in row] for row in rows]
def transpose(a):
    return [list(col) for col in zip(*a)]
def multiply(a, b):
    return [[sum(x*y for x, y in zip(row, col)) for col in zip(*b)] for row in a]

a = matrix([[3, 0, 5], [4, 5, 0], [0, 0, 5]])
h1 = matrix([[F(-3, 5), F(-4, 5), 0], [F(-4, 5), F(3, 5), 0], [0, 0, 1]])
h2 = matrix([[1, 0, 0], [0, 0, 1], [0, 1, 0]])
h3 = matrix([[1, 0, 0], [0, 1, 0], [0, 0, -1]])
k1 = matrix([[1, 0, 0], [0, F(-4, 5), F(-3, 5)], [0, F(-3, 5), F(4, 5)]])
k2 = matrix([[1, 0, 0], [0, 1, 0], [0, 0, -1]])
left = multiply(multiply(h1, h2), h3)
right = multiply(k1, k2)
b = multiply(multiply(transpose(left), a), right)
recovered = multiply(multiply(left, b), transpose(right))
print("bidiagonal B", [[str(x) for x in row] for row in b])
print("both accumulators recover A", recovered == a)
print("omitting left detected", multiply(b, transpose(right)) != a)
print("omitting right detected", multiply(left, b) != a)
```

Expected output:

```text
bidiagonal B [['-5', '5', '0'], ['0', '-3', '-4'], ['0', '0', '-5']]
both accumulators recover A True
omitting left detected True
omitting right detected True
```

### Step by step: the accumulator program, line by line

The program above has no comments. This part reads it.

**Say it aloud.** Read `left = multiply(multiply(h1, h2), h3)` as "left is h one times h two, times h three"; by meaning, "U L, with each new reflector appended on the right". Read `b = multiply(multiply(transpose(left), a), right)` as "b is left transpose times a, times right": `B = U_Lᵀ A V_R`. Read `recovered == a` as "recovered is equal to a, entry for entry"; with `Fraction` entries this is exact equality, not "equal up to rounding".

**How to think about it.**

1. *What does each helper do?* `matrix(rows)` turns every entry into a `Fraction`. `transpose(a)` uses `zip(*a)`: `*a` passes the rows as separate arguments, and `zip` then groups first entries together, second entries together, and so on, which are the columns. `multiply(a, b)` pairs each row of `a` with each column of `b` (`zip(*b)` again) and sums the products.
2. *Where do `h1, h2, h3, k1, k2` come from?* They are the five transformations worked by hand earlier, each written as a full 3-by-3 matrix (the small block placed inside an identity).
3. *What do the last two prints test?* Each leaves one accumulator out of the recovery and checks that the result is then **not** `A`. A test that can fail is worth more than one that cannot.

**By hand, every step.** Compute `U_L = H₁H₂H₃` by acting on columns. Multiplying a matrix on the right by `H₂` (the exchange of coordinates 2 and 3) swaps its columns 2 and 3. Multiplying on the right by `H₃` (the sign flip of coordinate 3) negates its column 3.

1. `H₁` has rows `(−3/5, −4/5, 0)`, `(−4/5, 3/5, 0)`, `(0, 0, 1)`.
2. Swap columns 2 and 3: rows `(−3/5, 0, −4/5)`, `(−4/5, 0, 3/5)`, `(0, 1, 0)`.
3. Negate column 3: rows `(−3/5, 0, 4/5)`, `(−4/5, 0, −3/5)`, `(0, 1, 0)`. This is `U_L`.
4. `V_R = K₁K₂`: `K₁` has rows `(1, 0, 0)`, `(0, −4/5, −3/5)`, `(0, −3/5, 4/5)`; negating column 3 gives rows `(1, 0, 0)`, `(0, −4/5, 3/5)`, `(0, −3/5, −4/5)`.
5. One entry of `U_L B V_Rᵀ` as a check, the top left one. Row 1 of `U_L` times `B`: `(−3/5)(−5, 5, 0) + 0·(0, −3, −4) + (4/5)(0, 0, −5) = (3, −3, −4)`. Dot with column 1 of `V_Rᵀ`, which is row 1 of `V_R`, `(1, 0, 0)`: `3`. The top left entry of `A` is 3.
6. Check entry `(1, 3)`, where a transpose mistake cannot hide. Dot `(3, −3, −4)` with column 3 of `V_Rᵀ`, which is row 3 of `V_R`, `(0, −3/5, −4/5)`: `0 + 9/5 + 16/5 = 5 = A₁₃`. Using column 3 of `V_R` instead gives `−9/5 + 16/5 = 7/5`, which is wrong. A product uses a row of its left factor and a column of its right factor.

**In Python, line by line.** The same matrices, printed, with one more wrong version: the reflectors multiplied in the reverse order.

<!-- run:070-17 -->
```python
from fractions import Fraction as F

def matrix(rows):
    return [[F(x) for x in row] for row in rows]
def transpose(a):
    return [list(col) for col in zip(*a)]
def multiply(a, b):
    return [[sum(x * y for x, y in zip(row, col)) for col in zip(*b)] for row in a]

a = matrix([[3, 0, 5], [4, 5, 0], [0, 0, 5]])
h1 = matrix([[F(-3, 5), F(-4, 5), 0], [F(-4, 5), F(3, 5), 0], [0, 0, 1]])
h2 = matrix([[1, 0, 0], [0, 0, 1], [0, 1, 0]])
h3 = matrix([[1, 0, 0], [0, 1, 0], [0, 0, -1]])
k1 = matrix([[1, 0, 0], [0, F(-4, 5), F(-3, 5)], [0, F(-3, 5), F(4, 5)]])
k2 = matrix([[1, 0, 0], [0, 1, 0], [0, 0, -1]])

left = multiply(multiply(h1, h2), h3)             # U_L = H1 H2 H3: each new H goes on the right
right = multiply(k1, k2)                          # V_R = K1 K2
b = multiply(multiply(transpose(left), a), right)
print("U_L =", [[str(x) for x in row] for row in left])
print("V_R =", [[str(x) for x in row] for row in right])
print("B   =", [[str(x) for x in row] for row in b])
identity = matrix([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
print("U_L^T U_L = I:", multiply(transpose(left), left) == identity,
      "  V_R^T V_R = I:", multiply(transpose(right), right) == identity)
print("U_L B V_R^T == A:", multiply(multiply(left, b), transpose(right)) == a)

wrong_left = multiply(multiply(h3, h2), h1)       # the factors in the reverse order
print("reverse order H3 H2 H1 is a different matrix:", wrong_left != left)
print("it still is orthogonal:", multiply(transpose(wrong_left), wrong_left) == identity)
print("but it does not recover A:", multiply(multiply(wrong_left, b), transpose(right)) != a)
```
<!-- out:070-17 -->
```text
U_L = [['-3/5', '0', '4/5'], ['-4/5', '0', '-3/5'], ['0', '1', '0']]
V_R = [['1', '0', '0'], ['0', '-4/5', '3/5'], ['0', '-3/5', '-4/5']]
B   = [['-5', '5', '0'], ['0', '-3', '-4'], ['0', '0', '-5']]
U_L^T U_L = I: True   V_R^T V_R = I: True
U_L B V_R^T == A: True
reverse order H3 H2 H1 is a different matrix: True
it still is orthogonal: True
but it does not recover A: True
```

`U_L` and `V_R` match the hand computation. The reverse-order product `H₃H₂H₁` is a different matrix; it is still orthogonal, so an orthogonality check would pass it; and it does not recover `A`. That is the sentence "a transform-bookkeeping defect, separate from roundoff" seen in a run: nothing was rounded here, and the answer is still wrong.

**Common mistake.** Writing the accumulation as `left = multiply(h, left)`. That builds `H₃H₂H₁`, which is `U_Lᵀ`, not `U_L`. Only the reconstruction test tells them apart.

## Python: one exact Jacobi pair and consistent sorting

For `A=[[3,4],[−12/5,9/5]]`, the Gram entries are α=369/25, β=481/25, γ=192/25, so τ=7/24 and t=3/4. The chosen rotation has c=4/5,s=3/5 and gives C=[[0,5],[−3,0]]. Its column lengths are three and five. Sorting requires moving both the C and V columns: sorting only the lengths breaks reconstruction.

```python
from fractions import Fraction as F

def transpose(a):
    return [list(col) for col in zip(*a)]
def multiply(a, b):
    return [[sum(x*y for x, y in zip(row, col)) for col in zip(*b)] for row in a]

a = [[F(3), F(4)], [F(-12, 5), F(9, 5)]]
j = [[F(4, 5), F(3, 5)], [F(-3, 5), F(4, 5)]]
gram = multiply(transpose(a), a)
c = multiply(a, j)
before = 2 * gram[0][1]**2
after = 2 * multiply(transpose(c), c)[0][1]**2
u = [[F(1), F(0)], [F(0), F(-1)]]
v = [[j[i][1], j[i][0]] for i in range(2)]
sigma = [[F(5), F(0)], [F(0), F(3)]]
print("Gram", [[str(x) for x in row] for row in gram])
print("rotated C", [[str(x) for x in row] for row in c])
print("energy before", before)
print("energy after", after)
print("sorted reconstruction", multiply(multiply(u, sigma), transpose(v)) == a)
raw_u = [[F(0), F(1)], [F(-1), F(0)]]
print("sorting scales alone detected", multiply(multiply(raw_u, sigma), transpose(j)) != a)
```

Expected output:

```text
Gram [['369/25', '192/25'], ['192/25', '481/25']]
rotated C [['0', '5'], ['-3', '0']]
energy before 73728/625
energy after 0
sorted reconstruction True
sorting scales alone detected True
```

The left sign in U's second column is necessary to recover the negative entry in C. It is a valid singular-vector sign, not a rounding discrepancy.

### Step by step: the sorting program, line by line

**Say it aloud.** Read `v = [[j[i][1], j[i][0]] for i in range(2)]` as "v is j with its two columns exchanged". Read `before = 2 * gram[0][1]**2` as "before is two times the off-diagonal Gram entry squared", the off-diagonal energy. "Consistent sorting" means: one permutation, applied to the singular values, to the columns of `U`, and to the columns of `V`.

**How to think about it.**

1. *Why sort at all?* Convention: singular values are listed largest first, so that "the first singular vector" means the same thing to everyone.
2. *What is tied together?* The triple `(σ_j, u_j, v_j)`. `A` is the sum of the pieces `σ_j u_j v_jᵀ`. Moving a `σ` without its `u` and `v` builds different pieces.
3. *What does `raw_u` test?* The wrong version: `Σ` sorted, `U` and `V` left in the old order.

**By hand, every step.** The sorted pieces: `5·(1, 0)ᵀ(3/5, 4/5) = [[3, 4], [0, 0]]` and `3·(0, −1)ᵀ(4/5, −3/5) = [[0, 0], [−12/5, 9/5]]`. Their sum is `[[3, 4], [−12/5, 9/5]] = A`.

The mismatched pieces: `Σ = diag(5, 3)` with the unsorted `U = [[0, 1], [−1, 0]]` and `V = J`. First piece: `5·(0, −1)ᵀ(4/5, −3/5) = [[0, 0], [−4, 3]]`. Second: `3·(1, 0)ᵀ(3/5, 4/5) = [[9/5, 12/5], [0, 0]]`. Sum: `[[9/5, 12/5], [−4, 3]]`, which is not `A`.

**In Python, line by line.** Both roots of the quadratic, then the sort, then the mismatch.

<!-- run:070-18 -->
```python
from fractions import Fraction as F

def transpose(a):
    return [list(col) for col in zip(*a)]
def multiply(a, b):
    return [[sum(x * y for x, y in zip(row, col)) for col in zip(*b)] for row in a]
def text(m):
    return [[str(x) for x in row] for row in m]

a = [[F(3), F(4)], [F(-12, 5), F(9, 5)]]
for name, c, s in [("small root t = 3/4 ", F(4, 5), F(3, 5)), ("other root t = -4/3", F(3, 5), F(-4, 5))]:
    j = [[c, s], [-s, c]]
    cmat = multiply(a, j)
    gram = multiply(transpose(cmat), cmat)
    print(name, " J =", text(j), " C = A J =", text(cmat), " C^T C =", text(gram))

# Sorting: lengths 3 and 5 come out in the order (3, 5). Largest first means swapping columns 1 and 2.
j = [[F(4, 5), F(3, 5)], [F(-3, 5), F(4, 5)]]
cmat = multiply(a, j)
order = [1, 0]                                            # new column 0 is old column 1
c_sorted = [[row[k] for k in order] for row in cmat]
v_sorted = [[row[k] for k in order] for row in j]         # the SAME order for V
sigma = [F(5), F(3)]
u = [[c_sorted[i][k] / sigma[k] for k in range(2)] for i in range(2)]   # divide each column by its length
print("sorted C =", text(c_sorted), " U =", text(u), " V =", text(v_sorted))
sigma_matrix = [[sigma[0], F(0)], [F(0), sigma[1]]]
print("U Sigma V^T == A:", multiply(multiply(u, sigma_matrix), transpose(v_sorted)) == a)

u_unsorted = [[cmat[i][k] / [F(3), F(5)][k] for k in range(2)] for i in range(2)]
print("sorting sigma only (U, V left in the old order) == A:",
      multiply(multiply(u_unsorted, sigma_matrix), transpose(j)) == a)
```
<!-- out:070-18 -->
```text
small root t = 3/4   J = [['4/5', '3/5'], ['-3/5', '4/5']]  C = A J = [['0', '5'], ['-3', '0']]  C^T C = [['9', '0'], ['0', '25']]
other root t = -4/3  J = [['3/5', '-4/5'], ['4/5', '3/5']]  C = A J = [['5', '0'], ['0', '3']]  C^T C = [['25', '0'], ['0', '9']]
sorted C = [['5', '0'], ['0', '-3']]  U = [['1', '0'], ['0', '-1']]  V = [['3/5', '4/5'], ['4/5', '-3/5']]
U Sigma V^T == A: True
sorting sigma only (U, V left in the old order) == A: False
```

The first two lines show the two roots side by side. The small root gives `C` with column lengths in the order `(3, 5)`; the other root gives `(5, 3)` with different signs. Both have a diagonal `CᵀC`. The next lines sort the small-root result: `order = [1, 0]` is the permutation, applied to `C` and to `V`, and the reconstruction is exact. The last line is the mismatch: `False`.

**Common mistake.** `sigma.sort(reverse=True)` on its own line. It reorders one list and leaves the two matrices behind. With NumPy use one index array for all three: `order = np.argsort(-sigma)`, then `sigma[order]`, `U[:, order]`, `V[:, order]`.

## Python: a cap is a failure contract, not convergence evidence

This bounded two-column float64 example performs the actual signed rotation and updates V from old copies. Its chosen tolerance is an observed normalized-column criterion. It is not a general library or a proof of rounded Jacobi convergence. Printing six decimals reports a display choice rather than six certified digits.

```python
from math import hypot, sqrt

def two_columns(a, cap):
    cmat = [row.copy() for row in a]
    vmat = [[1.0, 0.0], [0.0, 1.0]]
    rotations = 0
    while True:
        x = [row[0] for row in cmat]
        y = [row[1] for row in cmat]
        nx, ny = hypot(*x), hypot(*y)
        corr = abs(sum((a/nx)*(b/ny) for a, b in zip(x, y))) if nx and ny else 0.0
        if corr <= 1e-12:
            return True, rotations, sorted([nx, ny], reverse=True)
        if rotations >= cap:
            return False, rotations, sorted([nx, ny], reverse=True)
        alpha = sum(a*a for a in x)
        beta = sum(b*b for b in y)
        gamma = sum(a*b for a, b in zip(x, y))
        if gamma == 0.0:
            return False, rotations, sorted([nx, ny], reverse=True)
        d = (beta-alpha)/2.0
        t = ((1.0 if d > 0 else -1.0)*gamma/(abs(d)+hypot(d, gamma))) if d else 1.0
        cosine = 1.0/sqrt(1.0+t*t)
        sine = t*cosine
        for matrix in [cmat, vmat]:
            for row in matrix:
                old0, old1 = row
                row[0] = cosine*old0-sine*old1
                row[1] = sine*old0+cosine*old1
        rotations += 1

for cap in [0, 1]:
    passed, rotations, scales = two_columns([[3.0, 4.0], [-2.4, 1.8]], cap)
    print("cap", cap, "criterion passed", passed, "rotations", rotations)
    print("displayed scales", [f"{x:.6f}" for x in scales])
```

Expected output:

```text
cap 0 criterion passed False rotations 0
displayed scales ['4.386342', '3.841875']
cap 1 criterion passed True rotations 1
displayed scales ['5.000000', '3.000000']
```

The first returned norms are lengths of nonorthogonal columns, so they must not be described as an accepted SVD. The accepted one-step criterion concerns this finite checked example only; input decimals and diagnostic computations both round. A zero cap succeeds legitimately only when the initial geometry already meets the stated criterion.

### Step by step: the capped program, line by line, on four inputs

**Say it aloud.** Read `two_columns(a, cap)` as "two columns of a, with at most cap rotations". Read the returned triple as "passed, rotations, scales": whether the stopping test passed, how many rotations were done, and the two column lengths sorted. Read `corr <= 1e-12` as "the normalized correlation is at most ten to the minus twelve".

**How to think about it.**

1. *What is the order of the tests inside the loop?* First: is the stopping criterion met? If so return `True`. Second: is the cap used up? If so return `False`. Only then rotate. So a cap of 0 can still return `True`, when the input already satisfies the criterion.
2. *What does `if nx and ny else 0.0` do?* A float is "true" when it is not zero. If either column has length zero the correlation is set to 0: a zero column is perpendicular to everything, and no division is attempted.
3. *What does `row.copy()` protect?* The caller's matrix. The function works on its own copy (lesson 033).
4. *What does `old0, old1 = row` protect?* The rotation: both old entries are read before either is overwritten.
5. *What is `hypot(*x)`?* `*x` unpacks the list into separate arguments; `hypot` returns the length without overflow in the squares (Sources, item 3).

**By hand, every step.** Trace `cap = 0` on `[[3, 4], [−2.4, 1.8]]`.

1. `x = (3, −2.4)`, `y = (4, 1.8)`. `nx = √(9 + 5.76) = √14.76 ≈ 3.841875`. `ny = √(16 + 3.24) = √19.24 ≈ 4.386342`.
2. `nx·ny = √(14.76·19.24) ≈ 16.8518`, so `corr = |x·y|/(nx·ny) = 7.68/√(14.76·19.24) ≈ 0.4557` (four decimal places).
3. `0.4557 ≤ 10⁻¹²`? No.
4. `rotations ≥ cap`, that is `0 ≥ 0`? Yes. Return `False`, 0 rotations, and the sorted lengths, displayed to six decimal places as `[4.386342, 3.841875]`.

Those two numbers are the lengths of the original columns. They are not 5 and 3. The check: `cos⁻¹(0.4557) ≈ 62.9°`, the angle drawn in the picture of the two columns earlier.

**In Python, line by line.** The function is copied unchanged from the original program; four inputs replace its one.

<!-- run:070-19 -->
```python
from math import hypot, sqrt

def two_columns(a, cap):
    cmat = [row.copy() for row in a]
    vmat = [[1.0, 0.0], [0.0, 1.0]]
    rotations = 0
    while True:
        x = [row[0] for row in cmat]
        y = [row[1] for row in cmat]
        nx, ny = hypot(*x), hypot(*y)
        corr = abs(sum((a/nx)*(b/ny) for a, b in zip(x, y))) if nx and ny else 0.0
        if corr <= 1e-12:
            return True, rotations, sorted([nx, ny], reverse=True)
        if rotations >= cap:
            return False, rotations, sorted([nx, ny], reverse=True)
        alpha = sum(a*a for a in x)
        beta = sum(b*b for b in y)
        gamma = sum(a*b for a, b in zip(x, y))
        if gamma == 0.0:
            return False, rotations, sorted([nx, ny], reverse=True)
        d = (beta-alpha)/2.0
        t = ((1.0 if d > 0 else -1.0)*gamma/(abs(d)+hypot(d, gamma))) if d else 1.0
        cosine = 1.0/sqrt(1.0+t*t)
        sine = t*cosine
        for matrix in [cmat, vmat]:
            for row in matrix:
                old0, old1 = row
                row[0] = cosine*old0-sine*old1
                row[1] = sine*old0+cosine*old1
        rotations += 1

cases = {
    "the lesson's matrix":          [[3.0, 4.0], [-2.4, 1.8]],
    "already perpendicular columns": [[0.0, 5.0], [-3.0, 0.0]],
    "equal column lengths (d = 0)":  [[1.0, 2.0], [2.0, 1.0]],
    "a zero column":                 [[1.0, 0.0], [2.0, 0.0]],
}
for name, matrix in cases.items():
    for cap in [0, 1]:
        passed, rotations, scales = two_columns(matrix, cap)
        print(f"{name:30s} cap {cap}: passed {str(passed):5s} rotations {rotations}  scales {[f'{x:.6f}' for x in scales]}")
```
<!-- out:070-19 -->
```text
the lesson's matrix            cap 0: passed False rotations 0  scales ['4.386342', '3.841875']
the lesson's matrix            cap 1: passed True  rotations 1  scales ['5.000000', '3.000000']
already perpendicular columns  cap 0: passed True  rotations 0  scales ['5.000000', '3.000000']
already perpendicular columns  cap 1: passed True  rotations 0  scales ['5.000000', '3.000000']
equal column lengths (d = 0)   cap 0: passed False rotations 0  scales ['2.236068', '2.236068']
equal column lengths (d = 0)   cap 1: passed True  rotations 1  scales ['3.000000', '1.000000']
a zero column                  cap 0: passed True  rotations 0  scales ['2.236068', '0.000000']
a zero column                  cap 1: passed True  rotations 0  scales ['2.236068', '0.000000']
```

Read each pair of lines. The lesson's matrix: cap 0 fails, cap 1 passes with scales 5 and 3. Columns that are already perpendicular: cap 0 passes with 0 rotations; this is the legitimate success at cap 0 that the section's last sentence describes. Equal column lengths: `d = 0`, so the branch `t = 1` runs (a 45° rotation), and one rotation gives 3 and 1. A zero column: the criterion passes at once, with scales `2.236068` and `0`; whether a caller should accept a zero scale is a rank question for the caller, and the function reports the raw value.

**Common mistake.** Reading `scales` without reading `passed`. On the first line of the output the scales are `4.386342, 3.841875` and `passed` is `False`. A caller that unpacks only the third item has two wrong singular values and no warning.

**Why a researcher cares.** Any number in a table that came from an iterative routine carries a hidden second column: did the routine finish? When you write such a routine, return that column. When you use one, read it.

## Translation practice

Translate “the columns have separated” into a Gram off-diagonal or normalized-correlation criterion with its scale. Translate “the iteration converges” into the exact quantity, pivot rule, arithmetic, and limit notion actually proved. Translate “the SVD has rank two” into exact rank, raw represented scales, or a supplied uncertainty budget; these statements need different evidence.

Repair “all singular vectors converge because energy decreases”: the proof constructs a joint subsequence, not a limit for the entire basis. Repair “a wide matrix has n orthonormal left columns”: it has at most m nonzero left directions. Repair “tiny raw scales can be dropped because their contribution is inconvenient”: omission needs an explicit approximation contract and measured or bounded loss. Repair “sorting singular values is harmless bookkeeping”: paired vector columns must follow the same permutation.

## Exercises

1. Derive the active blocks and accumulator orders for two-sided upper bidiagonal reduction. Explain why the right operation starts at column k+1 rather than k.
2. Reproduce each rational transformation in the three-by-three hand reduction. Verify its final B and recovery, and identify which earlier zeros each transformation preserves.
3. Specify the possible nonzero positions of a two-by-four upper bidiagonal B. How many extra input zero modes does its full SVD have beyond its thin list, regardless of rank?
4. Expand `(ca−sb)ᵀ(sa+cb)` and derive the quadratic equation for t. Prove that the selected signed root has |t|≤1 and handles τ=0.
5. For the rational two-column example, compute α,β,γ,τ,t,c,s,C. Verify both the zero dot product and the unchanged total column squared norm.
6. Prove ℰ_new=ℰ_old−2γ² using Frobenius preservation and the pivot block's trace/determinant. Why is the pair counted twice?
7. Derive the maximal-pivot contraction for n=3 and n=4. Give the branches for n=1,n=2, and initial ℰ=0. Is the same proof valid for an arbitrary repeatedly chosen pair?
8. For n=3 and ℰ₀=81, give the geometric upper bound after four rotations. How many rotations suffice for the bound to be at most one? State why this count is not a rounded implementation cap guarantee.
9. Explain every step of the joint-subsequence proof, including why rank(C)=rank(A) follows without continuity of rank. What stronger convergence claim is deliberately not proved?
10. Construct full, thin, and compact SVD shapes for m=2,n=3,r=1. Give an explicit SVD for A=[[2,0,0],[0,0,0]], including output zero completion and input nullspace.
11. Let A=2I₂. Show that every orthogonal W gives U=W,V=W,Σ=2I₂ as a valid SVD. What comparison remains meaningful when two implementations return different vectors?
12. Derive the normalized-correlation barrier for m=2,n=3. Give three unit planar directions attaining maximum absolute pair correlation one half.
13. For a wide three-by-five reduction, write the tall-transpose thin factor shapes and the recovered original U,V. Which accumulator becomes associated with the original left factor?
14. Prove the exact finite-iterate absolute singular-value estimate from G−D. If h=10⁻⁸, what error bound follows, and why does it not imply good relative accuracy of a 10⁻¹² scale?
15. For two retained columns of lengths at least 10⁻⁴ and Gram off-diagonal Frobenius norm h=10⁻¹², bound their normalized orthogonality defect. Explain why choosing a global absolute tolerance alone can hide weak directions.
16. Describe the zero-column normalization/completion branch and the zero-matrix full/thin factorization. Why is replacing a zero divisor by a tiny number not a valid construction?
17. Explain how sorting only σ, omitting one reduction accumulator, and updating a second rotated column from an already overwritten first column each break a different invariant. Propose a detecting check for each.
18. Define a numerical SVD experiment that separates analytic scale controls, capped convergence failure, normalized weak-column geometry, tall/wide recovery, deliberate truncation, repeated-vector nonuniqueness, and input/range errors. What remains unproved after those finite controls pass?

## Worked solutions

1. Left H_k acts on rows k..m and right K_k on columns k+1..n. Left accumulation is U_L←U_LH_k and right accumulation V_R←V_RK_k, giving B=U_LᵀAV_R. Starting the right operation at k would mix the just-eliminated column with later columns and could recreate entries below its diagonal. Starting at k+1 preserves that entire column and previous rows' zero suffixes.

2. H₁ produces rows(−5,−4,−3),(0,3,−4),(0,0,5). K₁ on columns2/3 gives rows(−5,5,0),(0,0,−5),(0,−3,4). H₂ swaps rows2/3, then K₂ flips column3, then H₃ flips row3, yielding B rows(−5,5,0),(0,−3,−4),(0,0,−5). Multiplying U_LBV_Rᵀ reverses those operations and gives A. Earlier zero active suffixes stay zero; the final row/column flips do not mix locations. The exact Fraction example verifies every recovered entry.

3. Possible positions are(1,1),(1,2),(2,2),(2,3); column4 is zero. The thin singular list has p=2, while full V has4 columns, so there are2 input modes beyond the thin list, necessarily zero. Any rank deficiency adds more zero modes within the thin list.

4. Expansion gives csα+c²γ−s²γ−scβ. Put s=tc and divide by positive c² to get γ(1−t²)+t(α−β)=0, hence1−t²−2τt=0 forγ≠0. The roots are−τ±√(1+τ²). Rationalizing the root with small magnitude gives sign(τ)/(abs(τ)+√(1+τ²)), whose denominator is at least1; forτ=0 choose t=1. Then c=(1+t²)⁻¹/² and s=tc ensure c²+s²=1.

5. α=9+144/25=369/25; β=16+81/25=481/25; γ=12−108/25=192/25. τ=(112/25)/(384/25)=7/24, so√(1+τ²)=25/24, t=3/4,c=4/5,s=3/5. Rotating gives columns(0,−3),(5,0), dot zero. Their squared norm sum is9+25=34, matching α+β=850/25=34. Sorting pairs yields scales5,3 and the displayed signed factors.

6. Orthogonal similarity preserves total Gram Frobenius squared norm. The pivot block's diagonal sum and determinant are unchanged, so after its off-diagonal vanishes its diagonal square sum increases by2γ². Other diagonal entries do not change. The decrease in off-diagonal square sum is therefore2γ². Symmetry gives equal positions(p,q) and(q,p); the energy definition counts both.

7. There are n(n−1) ordered positions, so maxγ²≥ℰ/[n(n−1)]. Subtracting2γ² gives factors2/3 for n3 and5/6 for n4. With n1 no pair exists; with n2 one nontrivial exact rotation zeros the only pair; with ℰ0 no rotation is needed. Arbitrarily repeating one pair may ignore other nonzero pairs, so the maximal-pair average bound is unavailable and this contraction proof fails.

8. After four rotations the bound is81(2/3)⁴=16. After k rotations it is81(2/3)^k. Since k10 gives about1.405 and k11 about.936, eleven suffice. This is an exact energy bound under the maximal-pair rule, not a guarantee that a rounded program meets a normalized-correlation criterion after eleven rotations. Gram energy and column normalization have different scales.

9. V_k entries are bounded by1, C_k entries by‖A‖F. Joint finite-coordinate subsequence extraction gives(C,V). Continuous multiplication preserves C=AV and VᵀV=I; off-diagonal energy tending to zero gives CᵀC diagonal. V remains invertible, so multiplying fixed A by V preserves rank exactly. Rank continuity is neither assumed nor generally true. Positive orthogonal C columns normalize, zeros complete, and consistent sorting gives A=UΣVᵀ. The whole V_k sequence's convergence to a uniquely chosen basis is not proved.

10. Full U2×2,V3×3,Σ2×3; thin U2×2,V3×2,Σ2×2; compact U2×1,V3×1,Σ1×1. Take full U=I₂,V=I₃ andΣ=[[2,0,0],[0,0,0]]. Thin uses V's first2 columns and diag(2,0). Compact uses e₁ in output and input with scale2. Output e₂ completes the zero mode; input e₂,e₃ form the nullspace. No zero column is normalized.

11. UΣVᵀ=W(2I)Wᵀ=2I. Every orthogonal W is valid, so individual vectors are not identifiable from A's repeated scale. Singular values, reconstruction, orthogonality, and the relevant full repeated-value subspace/projector can be compared. Sign or vector-entry disagreement is not itself a defect.

12. For normalized Z with3 columns inℝ², traceG=3,rankG≤2, andΣλ²≥9/2. Subtract diagonal square sum3 to get off-energy≥3/2. Among6 ordered positions the largest square is≥1/4, so maxcorrelation≥1/2. Unit directions at angles0°,120°,240° have pair dot products−1/2 and attain the bound.

13. B is3×5, so Bᵀ is5×3. Its thin U_T is5×3,V_T3×3,Σ_T3×3. Original thin U=U_LV_T is3×3 and V=V_RU_T is5×3. The transposed Jacobi right accumulator V_T becomes part of the original left factor; normalized transposed output columns U_T become part of the original right. Full original V uses an additional2-column completion of U_T.

14. Each unit Rayleigh quotient changes by at most‖G−D‖₂. Applying the same min–max characterization bounds every eigenvalue difference by that norm. Taking nonnegative square roots bounds sorted scale differences by√‖G−D‖₂≤√h. With h10⁻⁸ the bound is10⁻⁴, enormously larger than a10⁻¹² scale; relative accuracy of that weak mode is not established. Rounded Gram evaluation needs an additional error bound before using this exact result.

15. The normalized off-diagonal dot products divide by column-length products at least10⁻⁸. The Frobenius defect is therefore at most10⁻¹²/10⁻⁸=10⁻⁴. A global Gram threshold can look tiny while this normalized geometry is inadequate for a tighter orthogonality requirement. The formula assumes exact quantities and a valid positive lower bound on retained column lengths.

16. A zero C column contributes zero reconstruction and supplies a right-null direction; choose missing output directions by orthonormal completion of the positive columns. For A0, choose any full U,V orthogonal andΣ0, or their first p columns for thin factors. Dividing zero by a small substitute still yields a zero vector, whose length is zero, not a unit output direction. A raw numerical nearzero column is a separate conditioning/policy issue, not automatically the exact zero branch.

17. Sorting onlyσ mismatches scalings with directions; check reconstruction and paired permutation indices. Omitting U_L or V_R loses a coordinate change; check original A≈UΣVᵀ rather than only reduced B. An overwritten first column makes the second update differ from right multiplication by an orthogonal J; check norm/Gram energy and C≈AV using an independently computed product. Each deliberate wrong control should fail its named invariant rather than merely produce another accepted number.

18. Use identical owned finitefloat64 inputs, exact rational handcases and analytic diagonal/rotated scales, zero/repeated modes, paired tall/wide transposes, a rawwide correlation barrier case, weakpositive columns, cap0 on nonorthogonal data, and explicit scaling-loss/nonfinite rejection. Record source/input hashes, precision/order/ties, tolerance/cap/iteration count, stopping reason, reconstruction, both factor orthogonality defects, Gram energy, normalized correlations, all raw scales, every deliberate omission and its energy, and independent reference discrepancies. Compare repeated subspaces rather than vector entries. Finite passes do not prove rounded Jacobi convergence for all inputs, certify exact rank or weak-vector accuracy, or complete numerical linear algebra.

## Checkpoint

Derive both transformation invariants, the signed Jacobi rotation, and the maximal-pair contraction. Explain why the limiting argument uses a joint subsequence and how it completes zero and wide modes. Work the rational rotation and consistently sort its factors.

In the browser, predict which diagnostics detect a missing accumulator, an insufficient cap, and a premature absolute-Gram stop among weak columns. Compare the finite iterate with its exact geometric envelope without claiming a rounded theorem. Read the numerical SVD project's code, reviewed protocol, controls, and recorded evidence when published; its finite implementation is separate from this exact proof. Next, general numerical PCA must teach centering, trained versus held-out transforms, repeated-axis ambiguity, and statistical uncertainty as separate obligations.

[Previous lesson: perturbation and rank uncertainty](069_singular_value_perturbations_and_uncertainty_aware_rank.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever a singular value decomposition is computed, reported or compared.

1. **Which matrix exactly?** Shape (tall or wide), data type, scale. Is it a weight, an update to a weight, or a matrix of activations?
2. **Which routine computed it, and by which family of method?** A bidiagonal reduction followed by an iteration (NumPy's default), a Jacobi method, or something approximate (randomized, power iteration)?
3. **Did it finish?** What does the routine return when its iteration limit is reached, and was that checked?
4. **Which invariants were tested?** Reconstruction `‖A − UΣVᵀ‖/‖A‖`, orthogonality of `U` and of `V`, sorted nonnegative singular values. Reconstruction alone does not show convergence.
5. **Which form is this: full, thin, compact or truncated?** State the shapes. Exact compact factors retain every positive mode. If a numerical cutoff was used, report that truncation policy separately from exact rank.
6. **Are singular vectors being compared across runs?** If yes, are there repeated or nearly equal singular values, and is the comparison made on subspaces instead of entries and signs?
7. **Are the small singular values trusted?** To absolute or to relative accuracy? Does the conclusion depend on values many orders of magnitude below the largest?
8. **Is anything sorted?** If so, was the same permutation applied to values and to both sets of vectors?
9. **What is proved and what is measured?** A rate from a theorem (exact arithmetic, stated pivot rule) or a rate seen in one run?

### Where this lives in real systems

Each pointer below was checked by opening the file on 2026-12-08.

- **The SVD of a real weight.** [Chapter 17, section 17.6](../../../tutorial/17_linear_algebra_deeper.md) introduces the SVD and measures a GPT-2 weight matrix, with the finding that it is not low-rank. The call is at line 211 of [code/11_linear_algebra_lora.py](../../../code/11_linear_algebra_lora.py): `torch.linalg.svd(Wfc, full_matrices=False)`, the thin form of this lesson.
- **A rank from a threshold.** The same file, lines 54 to 57, defines `numerical_rank(M, rel_tol=1e-6)`, which counts singular values above a relative threshold. [Section 17.3](../../../tutorial/17_linear_algebra_deeper.md) uses it for the rank of a query-key product. Lesson 069 treats what such a count certifies.
- **LoRA.** [Chapter 17, section 17.9](../../../tutorial/17_linear_algebra_deeper.md) derives low-rank adaptation: the update is stored as a product `BA` through a width `r`. Line 503 of the code prints the measured rank of a trained update with `numerical_rank(dW)`.
- **A test of the best low-rank approximation.** [code/test_lora.py](../../../code/test_lora.py), line 91: `test_eckart_young_error_monotone_and_formula`, which checks the error of the truncated SVD against the singular values.

Research uses outside this repository, each read in its primary source today:

- **Low-rank structure of fine-tuning updates.** Hu and co-authors propose LoRA, which "freezes the pre-trained model weights and injects trainable rank decomposition matrices into each layer", on the hypothesis that "the updates to the weights also have a low 'intrinsic rank' during adaptation" (Sources, item 6). Testing that hypothesis on a trained model means computing the spectrum of an update matrix and deciding which singular values count. Every question in the list above applies.
- **Effective rank of representations.** Roy and Vetterli define the effective rank as the exponential of the Shannon entropy of the normalized singular values (Sources, item 7). Garrido and co-authors apply it to embedding matrices of self-supervised models under the name RankMe, to assess representations "without requiring any labels" (Sources, item 8). The input to that measure is a full list of singular values, including the small ones; practice problem 6 computes it with this lesson's Jacobi code.
- **Which SVD routine.** LAPACK's Users' Guide describes the standard drivers as a reduction to bidiagonal form followed by an iteration on the bidiagonal matrix (Sources, item 2); the reduction routine `DGEBRD` "reduces a general real M-by-N matrix A to upper or lower bidiagonal form B" using "elementary reflectors", which are Householder reflectors (Sources, item 9). LAPACK also ships the one-sided Jacobi routine `DGESVJ` (Sources, item 4), whose header states that the "relative accuracy of the computed singular values" is "as guaranteed by the theory of Demmel and Veselic", the paper in Sources, item 5. NumPy's `np.linalg.svd` uses the first family (Sources, item 1).

### A small investigation

**Question.** Is plain one-sided Jacobi more accurate than `np.linalg.svd` for the tiny singular values of a matrix whose columns have very different scales?

**Prediction, written before running.** Yes. Take a well-behaved 4-by-3 matrix `B₀` and multiply its columns by `1`, `10⁻⁷`, `10⁻¹⁴`. The three singular values will be near those three scales. The prediction: one-sided Jacobi, with a stopping test that is relative to the column lengths, gets all three to a relative error near machine epsilon (about `10⁻¹⁶`), while `np.linalg.svd` gets the largest to that accuracy and loses many digits of the smallest. The reasoning: a method that first reduces the matrix by orthogonal transformations makes absolute errors of size about `10⁻¹⁶` times the largest singular value, and `10⁻¹⁶ × 2` is not small next to `10⁻¹⁴`.

**Method.** `B₀ = [[1,1,1],[1,2,3],[1,3,6],[1,4,10]]`, column scales `(1, 10⁻⁷, 10⁻¹⁴)`. Reference singular values to 40 digits: form the Gram matrix of the stored floating-point entries in exact rational arithmetic with SymPy, find the roots of its characteristic polynomial to 40 digits, take square roots. Compare `np.linalg.svd` and the plain-Python Jacobi routine against that reference, by relative error. No random numbers.

The helper returns column-length estimates, the sweep count, a convergence flag and the final maximum normalized correlation. The flag comes from a fresh check of the final columns, including after a zero cap or an exhausted cap. An absence of rotations alone does not set it. The comparison checks the flag before interpreting the estimates. These teaching routines use ordinary dot products and norms within the displayed inputs' range; they are not all-range implementations. Zero columns contribute zero scales in this values-only helper and need no output-direction completion.

**Criterion, decided before reading the result.** The prediction counts as confirmed only if, for the smallest singular value, NumPy's relative error is above `10⁻¹⁰` and Jacobi's is below `10⁻¹³`. If both are below `10⁻¹³` the prediction is refuted for this matrix.

<!-- run:070-20 -->
```python
import math
import numpy as np
import sympy as sp
from fractions import Fraction

def jacobi_singular_values(A, max_sweeps=60):
    """Return sorted column-length estimates, sweeps, a convergence flag and final correlation.
    Cyclic sweeps in plain float64; a cap can return an unfinished candidate."""
    C = [list(map(float, row)) for row in A]
    n = len(C[0])
    sweeps_done = 0
    for sweep in range(max_sweeps):
        rotated = False
        for p in range(n - 1):
            for q in range(p + 1, n):
                a = [row[p] for row in C]
                b = [row[q] for row in C]
                alpha, beta, gamma = math.fsum(x * x for x in a), math.fsum(x * x for x in b), math.fsum(x * y for x, y in zip(a, b))
                if abs(gamma) <= 1e-15 * math.sqrt(alpha * beta):     # already perpendicular RELATIVE to their lengths
                    continue
                rotated = True
                d = (beta - alpha) / 2.0
                t = math.copysign(1.0, d) * gamma / (abs(d) + math.hypot(d, gamma)) if d != 0.0 else 1.0
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                for row in C:
                    old_p, old_q = row[p], row[q]
                    row[p] = c * old_p - s * old_q
                    row[q] = s * old_p + c * old_q
        sweeps_done += 1
        if not rotated:
            break
    norms = [math.sqrt(math.fsum(row[j] ** 2 for row in C)) for j in range(n)]
    if not all(math.isfinite(value) for value in norms):
        raise ValueError("Nonfinite column norm: range handling required")
    # Zero columns have zero scale; they need no normalization in this values-only routine.
    worst = max((abs(math.fsum((row[p] / norms[p]) * (row[q] / norms[q]) for row in C))
                 for p in range(n) for q in range(p + 1, n) if norms[p] > 0 and norms[q] > 0),
                default=0.0)
    return sorted(norms, reverse=True), sweeps_done, worst <= 1e-15, worst

def show(value):
    return f"{value:.0e}" if value >= 1e-15 else "below 1e-15"

def reference(A):
    """Singular values to 40 digits: exact rational Gram matrix, then high-precision polynomial roots."""
    M = sp.Matrix([[sp.Rational(Fraction(x)) for x in row] for row in A])   # the stored doubles, exactly
    lam = sp.symbols("lam")
    roots = sp.Poly((M.T * M - lam * sp.eye(M.shape[1])).det(), lam).nroots(n=40, maxsteps=200)
    return sorted((sp.sqrt(sp.re(r)) for r in roots), reverse=True)

def compare(scales):
    B0 = np.array([[1.0, 1, 1], [1, 2, 3], [1, 3, 6], [1, 4, 10]])
    A = B0 * np.array(scales)                        # column j of B0 multiplied by scales[j]
    exact = reference(A.tolist())
    numpy_values = np.linalg.svd(A, compute_uv=False)
    jacobi_values, sweeps, converged, worst = jacobi_singular_values(A.tolist())
    print("column scales", scales, "  Jacobi sweeps:", sweeps)
    print("  converged:", converged, "  final normalized correlation <= 1e-15:", worst <= 1e-15)
    if not converged:
        raise RuntimeError("Jacobi stopped with unfinished column-length estimates")
    print("  k   reference value   relative error numpy.linalg.svd   relative error one-sided Jacobi")
    for k in range(3):
        e_numpy = float(abs(sp.Float(float(numpy_values[k]), 40) - exact[k]) / exact[k])
        e_jacobi = float(abs(sp.Float(jacobi_values[k], 40) - exact[k]) / exact[k])
        print(f"  {k + 1}   {float(exact[k]):>15.6g}   {show(e_numpy):>20}             {show(e_jacobi):>20}")

compare([1.0, 1e-7, 1e-14])        # the planned experiment: scales decreasing left to right
compare([1e-14, 1e-7, 1.0])        # the follow-up: the same scales in the opposite order
```
<!-- out:070-20 -->
```text
column scales [1.0, 1e-07, 1e-14]   Jacobi sweeps: 2
  converged: True   final normalized correlation <= 1e-15: True
  k   reference value   relative error numpy.linalg.svd   relative error one-sided Jacobi
  1                 2            below 1e-15                      below 1e-15
  2       2.23607e-07            below 1e-15                      below 1e-15
  3             1e-14            below 1e-15                      below 1e-15
column scales [1e-14, 1e-07, 1.0]   Jacobi sweeps: 3
  converged: True   final normalized correlation <= 1e-15: True
  k   reference value   relative error numpy.linalg.svd   relative error one-sided Jacobi
  1            12.083            below 1e-15                      below 1e-15
  2       1.03036e-07                  9e-09                      below 1e-15
  3       3.59211e-15                  1e-08                      below 1e-15
```

**Result.** The prediction was wrong for the planned matrix. With scales `(1, 10⁻⁷, 10⁻¹⁴)` both methods give all three singular values, including the one of size `10⁻¹⁴`, to a relative error below `10⁻¹⁵`. `np.linalg.svd` lost nothing.

A follow-up, chosen after seeing that result (so it is exploratory, not a test of a prediction made in advance): the same three scales in the opposite order, `(10⁻¹⁴, 10⁻⁷, 1)`. There the two methods separate. Jacobi again gives every value to below `10⁻¹⁵`. `np.linalg.svd` gives the largest to below `10⁻¹⁵`, the middle one (`1.03 × 10⁻⁷`) to a relative error of about `9 × 10⁻⁹`, and the smallest (`3.59 × 10⁻¹⁵`) to about `1 × 10⁻⁸`: roughly half of the sixteen digits are gone.

**What this shows and what it does not.** It shows one matrix on which plain Jacobi is far more accurate than NumPy's default routine for small singular values, and one matrix, with the same column scales in another order, on which there is no difference. So "bidiagonalization-based SVD always loses the small singular values of a column-scaled matrix" is false, and so was the reasoning in the prediction: the size of the error of the standard routine depends on more than the ratio of largest to smallest singular value. It is consistent with what the LAPACK Jacobi routine's header says about Jacobi: the condition number that decides its accuracy is "essentially min_{D=diag} kappa(A*D)" (Sources, item 4), that is, the condition number after the best rescaling of the columns, which for this matrix is small whichever order the scales come in. It does not show why the standard routine did well in the first order; that would need a reading of its error analysis, which was not done here. It is two matrices, one size, one machine, one NumPy build.

**What would change my mind.** If a second reference computed another way (for example, the same Jacobi iteration run in 60-digit arithmetic) disagreed with the SymPy reference in the digits that matter, the comparison would be void. If the Jacobi routine's accuracy collapsed when the relative stopping test `|γ| ≤ 10⁻¹⁵·√(αβ)` was replaced by an absolute one, that would show that the stopping criterion matters for these matrices and this rotation algorithm. The comparison keeps the rotations fixed, so it cannot establish that the rotations make no contribution to accuracy.

### Say it in one minute

"To compute an SVD you first may simplify the matrix, then iterate. The simplification is bidiagonalization: Householder reflections applied alternately on the left and on the right clear everything except the diagonal and the one above it, in a fixed number of steps, without changing the singular values. It cannot go all the way to diagonal; that last part needs an iteration. The iteration in this lesson is one-sided Jacobi. Take two columns, compute their squared lengths alpha and beta and their dot product gamma, and mix the two columns by a plane rotation whose tangent t solves t squared plus two tau t minus one equals zero, with tau equal to beta minus alpha over two gamma. Take the root of size at most one. The new columns are perpendicular. Repeat over pairs, and apply every rotation to a second matrix V as well. The sum of squared dot products over ordered pairs of different columns, counting each pair twice, falls by exactly two gamma squared at each exact rotation, so with the largest pair chosen each time it falls geometrically. When the columns are perpendicular, their lengths are the singular values, the normalized columns are U, and V is V. Sort all three together. Zero columns cannot be normalized; they are completed. A program stops after finitely many steps, so it must report whether its stopping test passed; reconstruction of A does not tell you that, orthogonality of U does. And two correct routines can return different singular vectors."

## More practice, fully worked

Seven problems. Try each before reading its solution.

### Problem 1 (routine, by hand)

Find the Givens rotation `G = [[c, s], [−s, c]]` that turns the first column of `A = [[5, 1], [12, 2]]` onto the first axis, and compute `GA`.

**Solution.**

1. First column: `(x, y) = (5, 12)`. `r = √(25 + 144) = √169 = 13`.
2. `c = x/r = 5/13 ≈ 0.3846`, `s = y/r = 12/13 ≈ 0.9231`. The angle is `atan2(12, 5) ≈ 67.38°`.
3. `GA`: new row 1 is `c·(row 1) + s·(row 2) = (5/13)(5, 1) + (12/13)(12, 2) = ((25 + 144)/13, (5 + 24)/13) = (13, 29/13)`.
4. New row 2 is `−s·(row 1) + c·(row 2) = (−12/13)(5, 1) + (5/13)(12, 2) = ((−60 + 60)/13, (−12 + 10)/13) = (0, −2/13)`.
5. `GA = [[13, 29/13], [0, −2/13]] ≈ [[13, 2.2308], [0, −0.1538]]`. The entry below the diagonal is zero.
6. Check by sum of squares: before, `25 + 1 + 144 + 4 = 174`. After, `169 + 841/169 + 4/169 = 169 + 845/169 = 169 + 5 = 174`.

<!-- run:070-21 -->
```python
import math

def givens(x, y):
    """Return c, s, r with c*x + s*y = r and -s*x + c*y = 0 (c = 1, s = 0 when both are zero)."""
    r = math.hypot(x, y)
    if r == 0.0:
        return 1.0, 0.0, 0.0
    return x / r, y / r, r

A = [[5.0, 1.0],
     [12.0, 2.0]]
c, s, r = givens(A[0][0], A[1][0])          # built from the first column (5, 12)
print("c =", round(c, 12), " s =", round(s, 12), " r =", r,
      " angle =", round(math.degrees(math.atan2(A[1][0], A[0][0])), 4), "degrees")

# G A: new row 1 = c*row1 + s*row2, new row 2 = -s*row1 + c*row2 (both from the OLD rows)
row1, row2 = A[0][:], A[1][:]
R = [[c * row1[j] + s * row2[j] for j in range(2)],
     [-s * row1[j] + c * row2[j] for j in range(2)]]
print("G A =", [[round(v, 12) + 0.0 for v in row] for row in R])
print("sum of squares before:", sum(v * v for row in A for v in row),
      " after:", round(sum(v * v for row in R for v in row), 9))
```
<!-- out:070-21 -->
```text
c = 0.384615384615  s = 0.923076923077  r = 13.0  angle = 67.3801 degrees
G A = [[13.0, 2.230769230769], [0.0, -0.153846153846]]
sum of squares before: 174.0  after: 174.0
```

### Problem 2 (by hand, the case τ = 0)

Apply one Jacobi rotation to the columns of `A = [[1, 2], [2, 1]]`. Give `α, β, γ, t, c, s`, the new columns and the singular values.

**Solution.**

1. `a = (1, 2)`, `b = (2, 1)`. `α = 1 + 4 = 5`, `β = 4 + 1 = 5`, `γ = 2 + 2 = 4`.
2. `β − α = 0`, so `τ = 0` and `d = 0`. The formula with `sign(τ)` does not apply; the convention is `t = 1`. (The equation `1 − t² − 0 = 0` has the roots `+1` and `−1`; the convention takes `+1`.)
3. `c = 1/√(1 + 1) = 1/√2 ≈ 0.7071`, `s = tc = 1/√2`. The rotation is by 45°.
4. `a' = c·a − s·b = ((1 − 2)/√2, (2 − 1)/√2) = (−1/√2, 1/√2)`. Length: `√(1/2 + 1/2) = 1`.
5. `b' = s·a + c·b = ((1 + 2)/√2, (2 + 1)/√2) = (3/√2, 3/√2)`. Length: `√(9/2 + 9/2) = 3`.
6. `a'·b' = −3/2 + 3/2 = 0`. Singular values, sorted: 3 and 1. Check: `1² + 3² = 10 = α + β`.

<!-- run:070-22 -->
```python
import math

def jacobi_pair(a, b):
    """One Jacobi rotation for two columns a and b (lists). Returns t, c, s, new a, new b."""
    alpha = sum(x * x for x in a)
    beta = sum(x * x for x in b)
    gamma = sum(x * y for x, y in zip(a, b))
    if gamma == 0.0:
        return 0.0, 1.0, 0.0, a[:], b[:]
    d = (beta - alpha) / 2.0
    t = math.copysign(1.0, d) * gamma / (abs(d) + math.hypot(d, gamma)) if d != 0.0 else 1.0
    c = 1.0 / math.sqrt(1.0 + t * t)
    s = t * c
    return t, c, s, [c * x - s * y for x, y in zip(a, b)], [s * x + c * y for x, y in zip(a, b)]

t, c, s, a2, b2 = jacobi_pair([1.0, 2.0], [2.0, 1.0])          # columns of [[1, 2], [2, 1]]
print("t =", t, " c =", round(c, 12), " s =", round(s, 12))
print("a' =", [round(v, 12) for v in a2], " b' =", [round(v, 12) for v in b2])
print("a'.b' =", round(sum(x * y for x, y in zip(a2, b2)), 12) + 0.0)
print("lengths:", round(math.hypot(*a2), 12), round(math.hypot(*b2), 12))
```
<!-- out:070-22 -->
```text
t = 1.0  c = 0.707106781187  s = 0.707106781187
a' = [-0.707106781187, 0.707106781187]  b' = [2.12132034356, 2.12132034356]
a'.b' = 0.0
lengths: 1.0 3.0
```

### Problem 3 (find and repair the error)

A student assembles the factors after a converged Jacobi run like this, and finds that `U @ np.diag(sigma) @ V.T` is not `A`:

```text
norms = np.linalg.norm(C, axis=0)
sigma = np.sort(norms)[::-1]
U = C / norms
```

What is wrong, and what is the repair?

**Solution.** `np.sort(norms)[::-1]` reorders the singular values. `U = C / norms` keeps the columns of `U` in the old order, and `V` was not touched at all. Unless the lengths happened to be in decreasing order already, `sigma[j]` no longer belongs to `U[:, j]` and `V[:, j]`. The repair is one permutation used three times:

```text
norms = np.linalg.norm(C, axis=0)
order = np.argsort(-norms)
sigma = norms[order]
U = (C / norms)[:, order]
V = V[:, order]
```

The hand computation in "Step by step: the sorting program, line by line" shows the size of the effect: with only `Σ` sorted, the product was `[[9/5, 12/5], [−4, 3]]` in place of `[[3, 4], [−12/5, 9/5]]`. There is a second, quieter problem in the student's lines: `C / norms` divides by zero if a column has length zero. That needs the explicit completion branch.

### Problem 4 (explain aloud)

A colleague says: "My SVD function hit its iteration limit, but `‖A − UΣVᵀ‖` came out around `10⁻¹⁵`, so the result is fine." Reply in a few spoken sentences.

**Model answer.** "The reconstruction would be `10⁻¹⁵` even if your function had done no iterations. In one-sided Jacobi the working matrix C always equals A times V with V orthogonal, and you form U and sigma by normalizing the columns of C, so U sigma V transpose is C V transpose, which is A, at every step. What an unfinished run breaks is the orthogonality of U: the columns of C are not yet perpendicular. So compute U transpose U minus the identity. If that is large, your sigmas are column lengths, not singular values. In the example in the lesson, zero sweeps gave reconstruction below ten to the minus twelve and a U defect of 1.3. And have the function return a flag that says whether its stopping test passed."

### Problem 5 (coding)

Write a program that takes a random 5-by-4 matrix of small whole numbers, applies eight largest-pair Jacobi rotations, and checks at each rotation both the equality `ℰ_new = ℰ_old − 2g_pq²` and the inequality `ℰ_new ≤ (5/6)·ℰ_old`.

**Solution.** For `n = 4` the factor is `1 − 2/(4·3) = 1 − 1/6 = 5/6 ≈ 0.8333`.

<!-- run:070-25 -->
```python
import numpy as np

rng = np.random.default_rng(7)
C = rng.integers(-3, 4, size=(5, 4)).astype(float)      # 5 rows, 4 columns, small whole numbers
n = C.shape[1]
factor = 1 - 2 / (n * (n - 1))                           # 5/6 for n = 4

def energy(G):
    return float(sum(G[i, j] ** 2 for i in range(n) for j in range(n) if i != j))

G = C.T @ C
e = energy(G)
print(f"n = {n}, proved factor = {factor:.4f}, starting energy = {e:.1f}")
for k in range(1, 9):
    pairs = [(abs(G[p, q]), p, q) for p in range(n) for q in range(p + 1, n)]
    _, p, q = max(pairs, key=lambda item: item[0])
    gamma = G[p, q]
    d = (G[q, q] - G[p, p]) / 2.0
    t = np.copysign(1.0, d) * gamma / (abs(d) + np.hypot(d, gamma)) if d != 0.0 else 1.0
    c = 1.0 / np.sqrt(1.0 + t * t)
    C[:, [p, q]] = C[:, [p, q]] @ np.array([[c, t * c], [-t * c, c]])
    G = C.T @ C
    new_e = energy(G)
    equality = abs(new_e - (e - 2 * gamma ** 2)) <= 1e-9 * max(1.0, e)
    print(f"k = {k}  pair ({p + 1},{q + 1})  energy {new_e:12.6f}  ratio to previous {new_e / e:.4f}"
          f"  equality holds: {equality}  ratio <= factor: {new_e / e <= factor}")
    e = new_e
```
<!-- out:070-25 -->
```text
n = 4, proved factor = 0.8333, starting energy = 1230.0
k = 1  pair (1,3)  energy   430.000000  ratio to previous 0.3496  equality holds: True  ratio <= factor: True
k = 2  pair (2,4)  energy   230.000000  ratio to previous 0.5349  equality holds: True  ratio <= factor: True
k = 3  pair (3,4)  energy    59.902096  ratio to previous 0.2604  equality holds: True  ratio <= factor: True
k = 4  pair (1,2)  energy    17.623106  ratio to previous 0.2942  equality holds: True  ratio <= factor: True
k = 5  pair (1,4)  energy     3.574139  ratio to previous 0.2028  equality holds: True  ratio <= factor: True
k = 6  pair (1,3)  energy     1.950139  ratio to previous 0.5456  equality holds: True  ratio <= factor: True
k = 7  pair (2,3)  energy     0.734502  ratio to previous 0.3766  equality holds: True  ratio <= factor: True
k = 8  pair (2,4)  energy     0.040148  ratio to previous 0.0547  equality holds: True  ratio <= factor: True
```

Both checks hold on every line. The measured ratios run from `0.05` to `0.55`, all well below the proved `0.8333`. The equality check allows `1e-9 * max(1.0, e)`: relative tolerance `10⁻⁹` when the previous energy `e` is at least one, and absolute tolerance `10⁻⁹` when it is below one. Before rotation eight, `e ≈ 0.734502`, so the absolute branch applies. The program works in floating point; the theorem is exact, the check of it here is approximate.

### Problem 6 (connects to machine learning)

A LoRA-style update `ΔW = BA` is built through width `r = 2` for a 12-by-12 weight `W₀`. Using this lesson's Jacobi code, compute the singular values of `ΔW`, of `W₀` and of `W₀ + ΔW`. For each, report the number of singular values above `10⁻¹⁰` times the largest, and the effective rank of Roy and Vetterli: with `p_k = σ_k/(σ₁ + … + σ_n)`, it is `exp(−Σ p_k ln p_k)`, with the convention that a term with `p_k = 0` counts as 0. Predict first: which matrix has the smallest effective rank, and is the effective rank of the sum closer to 2 or to 12?

**Solution.**

<!-- run:070-23 -->
```python
import numpy as np

def jacobi_values(M, sweeps=30):
    """Return column-length estimates, sweeps, a convergence flag and final correlation.
    For rows >= columns; an exhausted cap can return an unfinished candidate."""
    C = M.astype(float).copy()
    n = C.shape[1]
    sweeps_done = 0
    for _ in range(sweeps):
        rotated = False
        for p in range(n - 1):
            for q in range(p + 1, n):
                alpha, beta, gamma = C[:, p] @ C[:, p], C[:, q] @ C[:, q], C[:, p] @ C[:, q]
                if abs(gamma) <= 1e-15 * np.sqrt(alpha * beta):
                    continue
                rotated = True
                d = (beta - alpha) / 2.0
                t = np.copysign(1.0, d) * gamma / (abs(d) + np.hypot(d, gamma)) if d != 0.0 else 1.0
                c = 1.0 / np.sqrt(1.0 + t * t)
                C[:, [p, q]] = C[:, [p, q]] @ np.array([[c, t * c], [-t * c, c]])
        sweeps_done += 1
        if not rotated:
            break
    norms = np.linalg.norm(C, axis=0)
    if not np.all(np.isfinite(norms)):
        raise ValueError("Nonfinite column norm: range handling required")
    Z = C / np.where(norms > 0, norms, 1.0)          # leave actual zero columns zero
    G = Z.T @ Z
    worst = float(np.max(np.abs(G - np.diag(np.diag(G)))))
    return np.sort(norms)[::-1], sweeps_done, worst <= 1e-15, worst

def effective_rank(values):
    """Roy and Vetterli: exp of the Shannon entropy of the singular values divided by their sum."""
    p = values / values.sum()
    p = p[p > 0]                                   # convention 0 log 0 = 0
    return float(np.exp(-(p * np.log(p)).sum()))

rng = np.random.default_rng(70)
W0 = rng.normal(size=(12, 12)) / np.sqrt(12)       # a stand-in for a pretrained weight
B = 0.5 * rng.normal(size=(12, 2))                 # LoRA factors with r = 2
A = rng.normal(size=(2, 12))
dW = B @ A                                         # exact BA has rank <= 2; this stored product is rounded

for name, M in [("update dW = B A", dW), ("W0", W0), ("W0 + dW", W0 + dW)]:
    mine, sweeps_done, converged, worst = jacobi_values(M)
    print(f"{name:16s} converged: {converged}  sweeps: {sweeps_done}  final correlation <= 1e-15: {worst <= 1e-15}")
    if not converged:
        raise RuntimeError("Jacobi stopped with unfinished column-length estimates")
    reference = np.linalg.svd(M, compute_uv=False)
    count = int(np.sum(mine > 1e-10 * mine[0]))
    print(f"{name:16s} largest {mine[0]:.4f}  third {mine[2]:.4f}  count above 1e-10 * largest: {count:2d}"
          f"  effective rank {effective_rank(mine):.2f}  agrees with NumPy to 1e-10: "
          f"{bool(np.max(np.abs(mine - reference)) < 1e-10)}")
```
<!-- out:070-23 -->
```text
update dW = B A  converged: True  sweeps: 10  final correlation <= 1e-15: True
update dW = B A  largest 7.6839  third 0.0000  count above 1e-10 * largest:  2  effective rank 1.93  agrees with NumPy to 1e-10: True
W0               converged: True  sweeps: 8  final correlation <= 1e-15: True
W0               largest 1.7492  third 1.2074  count above 1e-10 * largest: 12  effective rank 9.29  agrees with NumPy to 1e-10: True
W0 + dW          converged: True  sweeps: 8  final correlation <= 1e-15: True
W0 + dW          largest 7.5778  third 1.3539  count above 1e-10 * largest: 12  effective rank 6.08  agrees with NumPy to 1e-10: True
```

For this run, 2 singular-value estimates of the update exceed the chosen relative threshold; the third prints as `0.0000`. Exact multiplication through width 2 gives rank at most 2. It does not guarantee that two values exceed this threshold. Floating-point multiplication can introduce additional small nonzero singular values. For example, `diag(1, 10⁻¹²)` has exact rank 2 but only one value above `10⁻¹⁰` times the largest. The threshold count therefore reports directions above the chosen cutoff, not all nonzero directions.

The update's effective rank is `1.93`: its two dominant singular values carry unequal shares of the total. Effective rank measures how evenly the singular-value mass is distributed; it is at most the number of positive values, with equality only when those values are equal. That number need not equal a threshold count. `W₀` has all 12 estimates above the threshold and effective rank `9.29`. The sum `W₀ + ΔW` still has 12 above the threshold: adding this update does not make the sum numerically low-rank at this cutoff. Its effective rank is `6.08`; more of the mass is concentrated in the leading values. All three spectra agree with `np.linalg.svd` to `10⁻¹⁰`. This is a synthetic example with one seed; it says nothing about trained adapters.

### Problem 7 (harder: is the barrier always attained?)

For `m = 2` and `n = 4`, compute the barrier `√((n − m)/(m(n − 1)))`. Then find the smallest possible value of the largest |cosine| among four unit vectors in the plane. Are the two numbers equal?

**Solution.**

1. The barrier: `√((4 − 2)/(2·3)) = √(2/6) = √(1/3) ≈ 0.5774`.
2. A direct argument for the plane. The cosine's absolute value depends only on the lines through the vectors, so each vector can be given an angle in `[0°, 180°)`. Four such angles split the half-turn of 180° into four gaps (the last gap wraps around from the largest angle to 180° plus the smallest). The gaps add to 180°, so the smallest gap is at most `180°/4 = 45°`. Two lines 45° or less apart have `|cosine| ≥ cos 45° = 1/√2 ≈ 0.7071`.
3. That value is attained by the angles 0°, 45°, 90°, 135°: neighbouring lines are 45° apart (`|cos| = 1/√2 ≈ 0.7071`), and lines two steps apart are perpendicular.
4. So the true minimum is `1/√2 ≈ 0.7071`, which is larger than the barrier `1/√3 ≈ 0.5774` (four decimal places). The barrier is a valid lower bound that no arrangement reaches in this case.
5. Why it is not reached: equality in the "largest is at least the average" step would need all six pairs to have the same |cosine|, equal to `1/√3 ≈ 0.5774`. Step 2 shows that four lines in a plane cannot do that: some pair always has |cosine| at least `0.7071`.

<!-- run:070-24 -->
```python
import math
import numpy as np

m, n = 2, 4
print("barrier for m = 2, n = 4:", round(math.sqrt((n - m) / (m * (n - 1))), 6))

def worst(angles):
    """Largest |cosine| between two of the unit vectors at the given angles (radians)."""
    return max(abs(math.cos(angles[i] - angles[j])) for i in range(len(angles)) for j in range(i + 1, len(angles)))

even = [math.radians(a) for a in (0, 45, 90, 135)]
print("four directions 45 degrees apart: largest |cosine| =", round(worst(even), 6))

rng = np.random.default_rng(1)
best = 1.0
for _ in range(200000):
    best = min(best, worst(rng.uniform(0, math.pi, size=4)))
print("200000 random sets of four directions: smallest value found =", round(best, 3))
```
<!-- out:070-24 -->
```text
barrier for m = 2, n = 4: 0.57735
four directions 45 degrees apart: largest |cosine| = 0.707107
200000 random sets of four directions: smallest value found = 0.71
```

The random search finds nothing below `0.71`, in agreement with step 2. The lesson to keep: an inequality proved by averaging tells you a floor; whether the floor is reached is a separate question, and for `m = 2, n = 3` it was, for `m = 2, n = 4` it is not.

## Notebook

The companion notebook is [pq070_bidiagonalization_jacobi_and_numerical_svd.ipynb](../../../notebooks/prereq_steps/pq070_bidiagonalization_jacobi_and_numerical_svd.ipynb). It follows this lesson in order. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the vector for the Householder reflector and for the Givens rotation, the two columns for the Jacobi rotation, the matrix and the number of rotations for the energy trace, the matrix and the sweep cap for the full Jacobi SVD, the wide matrix, and the column scales of the accuracy experiment. It draws the five figures of this lesson again from the same figure script, adds a plot of the off-diagonal norm per sweep for a random matrix whose size and seed you can change, and ends with five "Try it" exercises with worked answer cells.

## Sources

Every URL below was opened on 2026-12-08, and the cited statement was read on the page.

**Primary sources**

1. NumPy Developers, "`numpy.linalg.svd`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html>, accessed 2026-12-08. The singular values are returned "sorted in descending order"; with `full_matrices=True` the factors have shapes `(..., M, M)` and `(..., N, N)`, otherwise `(..., M, K)` and `(..., K, N)` with `K = min(M, N)`; "The decomposition is performed using LAPACK routine `_gesdd`". Used wherever a snippet calls `np.linalg.svd`, in "Step by step: three shapes for one factorization", and for the statement that NumPy's routine belongs to the bidiagonalization family.
2. E. Anderson and co-authors, *LAPACK Users' Guide*, third edition, section "Singular Value Decomposition" (computational routines), <https://www.netlib.org/lapack/lug/node53.html>, accessed 2026-12-08. "The matrix A is reduced to bidiagonal form"; the reduction "is performed by the subroutine xGEBRD"; "The SVD of the bidiagonal matrix is computed either by subroutine xBDSQR or by subroutine xBDSDC"; the drivers named are xGESVD and xGESDD. Used in "What bidiagonalization is for" and in "Where this lives in real systems".
3. Python Software Foundation, "`math` — Mathematical functions", Python 3.13 documentation, <https://docs.python.org/3.13/library/math.html>, accessed 2026-12-08. `math.hypot`: "Return the Euclidean norm, `sqrt(sum(x**2 for x in coordinates))`"; `math.atan2(y, x)`: "Return `atan(y / x)`, in radians. The result is between `-pi` and `pi`"; `math.copysign(x, y)`: a float with the magnitude of `x` and the sign of `y`. Used in the Givens and Jacobi snippets.
4. LAPACK, source file `dgesvj.f` (header comments), <https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/dgesvj.f>, accessed 2026-12-08. "DGESVJ computes the singular value decomposition (SVD) of a real" M-by-N matrix; "one-sided Jacobi SVD algorithm"; the return code for the case where the routine "did not converge in the maximal allowed number (30) of sweeps"; "The relative accuracy of the computed singular values and the accuracy of the computed singular vectors (in angle metric) is as guaranteed by the theory of Demmel and Veselic"; "The condition number that determines the accuracy in the full rank case is essentially min_{D=diag} kappa(A*D)". Used in the "Why a researcher cares" blocks of the Jacobi and stopping-contract parts and in the investigation.
5. James Demmel and Krešimir Veselić, "Jacobi's method is more accurate than QR", LAPACK Working Note 15, <https://www.netlib.org/lapack/lawnspdf/lawn15.pdf>, accessed 2026-12-08 (abstract read). Jacobi's method "(with a proper stopping criterion) computes small eigenvalues of symmetric positive definite matrices with a uniformly better relative accuracy bound than QR, divide and conquer, traditional bisection, or any algorithm which first involves tridiagonalizing the matrix"; "We prove similar results for using one-sided Jacobi for the singular value decomposition of a general matrix." Used in "Step by step: how good is an unfinished run?" and in the investigation. Only the abstract was read; no theorem of the paper is used.
6. Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang and Weizhu Chen, "LoRA: Low-Rank Adaptation of Large Language Models", 2021, <https://arxiv.org/abs/2106.09685> (full text read at <https://ar5iv.labs.arxiv.org/html/2106.09685>), accessed 2026-12-08. Abstract: "freezes the pre-trained model weights and injects trainable rank decomposition matrices into each layer"; section 4.1: "we hypothesize the updates to the weights also have a low 'intrinsic rank' during adaptation", and `W₀ + ΔW = W₀ + BA` with `B` of shape `d × r`, `A` of shape `r × k`. Used in the "Why a researcher cares" block on shapes, in "Where this lives in real systems" and in Problem 6.
7. Olivier Roy and Martin Vetterli, "The effective rank: a measure of effective dimensionality", 15th European Signal Processing Conference (EUSIPCO 2007), <https://www.eurasip.org/Proceedings/Eusipco/Eusipco2007/Papers/a5p-h05.pdf>, accessed 2026-12-08. Section 2.1: `p_k = σ_k/‖σ‖₁`, the convention `0 log 0 = 0`, and Definition 1, `erank(A) = exp{H(p₁, …, p_Q)}`. Used in "Where this lives in real systems" and Problem 6.
8. Quentin Garrido, Randall Balestriero, Laurent Najman and Yann LeCun, "RankMe: Assessing the downstream performance of pretrained self-supervised representations by their rank", 2022, <https://arxiv.org/abs/2210.02885> (full text read at <https://ar5iv.labs.arxiv.org/html/2210.02885>), accessed 2026-12-08. Abstract: assesses representations "without requiring any labels"; the measure is the one "originally introduced in (Roy & Vetterli, 2007)". Used in "Where this lives in real systems".
9. LAPACK, source file `dgebrd.f` (header comments), <https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/dgebrd.f>, accessed 2026-12-08. "DGEBRD reduces a general real M-by-N matrix A to upper or lower bidiagonal form B by an orthogonal transformation: Q**T * A * P = B", with the factors stored as "a product of elementary reflectors". Used in "Where this lives in real systems".

10. NumPy Developers, "`numpy.copysign`", NumPy v2.5 Manual, <https://numpy.org/doc/2.5/reference/generated/numpy.copysign.html>, opened 2026-12-08: "Change the sign of x1 to that of x2, element-wise." Used to define the first Householder snippet's sign rule; signed-zero cases were also run locally.
11. Python Software Foundation, CPython 3.13 `Modules/mathmodule.c`, the norm implementation, <https://raw.githubusercontent.com/python/cpython/3.13/Modules/mathmodule.c>, opened 2026-12-08: "lossless scaling using a power-of-two scaling factor". Used for the intermediate-square overflow explanation of `math.hypot`; the final norm can still exceed the representable range.

12. LAPACK, `DBDSQR` source, <https://www.netlib.org/lapack/double/dbdsqr.f>, opened 2026-12-08. Its input arrays hold "the n diagonal elements" and "the N-1 offdiagonal elements" of the bidiagonal matrix. Used to distinguish a specialized bidiagonal representation from the dense Jacobi arrays in "What bidiagonalization is for". The factor arrays require separate storage.

**Secondary sources to expand with**

- Wikipedia, "Givens rotation", <https://en.wikipedia.org/wiki/Givens_rotation> (opened 2026-12-08): "a Givens rotation is a rotation in the plane spanned by two coordinates axes"; named after Wallace Givens, who "introduced them to numerical analysts in the 1950s". A short reference for the matrix form and for the stable computation of `c` and `s`.
- [Chapter 17](../../../tutorial/17_linear_algebra_deeper.md) of the main tutorial: the SVD, the best low-rank approximation and LoRA measured on real weights, with the code in `code/11_linear_algebra_lora.py`.
- [Lesson 067](067_numerical_orthogonality_householder_qr_and_least_squares.md) of this course: the derivation of the Householder reflector and its sign rule, used here without re-deriving it.
- The references listed in the header of `dgesvj.f` (item 4 above) for the fast production form of the Jacobi SVD.

**Unverified**

- Standard textbooks treat this material (for example Golub and Van Loan, *Matrix Computations*, and Trefethen and Bau, *Numerical Linear Algebra*). They were not opened for this layer, so no statement here rests on them.
- The original paper on bidiagonal reduction for the SVD (Golub and Kahan, 1965) and the historical origin of the Jacobi method were not opened. The lesson uses the names "Householder", "Givens" and "Jacobi" as the original text and the LAPACK sources do, and gives no dates for them except the one quoted from the Givens rotation page.
- Only the abstract of the Demmel and Veselić paper was read. The investigation's follow-up result is consistent with that abstract but is not a check of the paper's theorems.
- Why `np.linalg.svd` was fully accurate for one column order and not the other in the investigation was not determined.
- What `torch.linalg.svd` calls internally was not checked; the lesson says only that the repository's code calls it with `full_matrices=False`.
- The browser lab named in the Checkpoint was not run, and the original text's reference to a "numerical SVD project" was not followed.

[Previous lesson: perturbation and rank uncertainty](069_singular_value_perturbations_and_uncertainty_aware_rank.md) · [Course map](../../COURSE_MAP.md)
