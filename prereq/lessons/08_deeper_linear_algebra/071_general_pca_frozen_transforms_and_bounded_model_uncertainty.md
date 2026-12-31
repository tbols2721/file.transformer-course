# 071 General PCA, frozen transforms, and bounded-model uncertainty

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each formula, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it. One small table of five rows and two columns is used from start to finish, so keep your hand calculations.

## Prerequisites

Read [028 on SVD and optimal low rank](../03_linear_algebra/028_symmetric_matrices_and_svd.md),
[029 on PCA and conditioning](../03_linear_algebra/029_pca_conditioning_and_numerical_rank.md),
[055 on covariance and sample divisors](../06_probability/055_variance_covariance_and_correlation.md),
and [058 on finite-valued Hoeffding and data reuse](../06_probability/058_concentration_and_laws_of_large_numbers.md).
The [069 perturbation chapter](069_singular_value_perturbations_and_uncertainty_aware_rank.md) supplies the
singular-value perturbation and uncertainty-budget distinction. Read [070 on numerical SVD construction](070_bidiagonalization_jacobi_and_numerical_svd.md) for the exact
construction and its bounded interactive lab. The general runnable SVD
implementation and PCA program require separate project acceptance and
are not asserted delivered by this lesson.

The general algebra below applies to real data matrices of arbitrary finite
shape. The probability theorem has a narrower, declared domain: iid
observations of a fixed finite-valued feature vector, with every coordinate
bounded in magnitude by a supplied B. It does not assume normality, use
the central limit theorem, or establish bootstrap/general real-data inference.

## Learning goals

Derive PCA for arbitrary observation and feature dimensions. Connect direct
centered-matrix SVD with covariance eigenvectors, scores, reconstruction,
explained variance, zero/tied directions, and a frozen held-out transform.
Separate empirical, unbiased sample, and population covariance. Prove a
simultaneous bounded-model covariance error budget and a sign-invariant
top-direction perturbation bound under an explicit eigengap. Explain when
the probability/angle statement becomes uninformative or inapplicable.

## Mental model

PCA chooses coordinates that retain the most squared centered variation.
The mean supplies a location, orthonormal directions supply an orientation,
and selected directions supply a lower-dimensional projection. A fitted
transform is saved state: later points use that same location and orientation.
Refitting it on a new table defines a different coordinate system.

A second picture treats the empirical covariance as one possible estimate
of a population map. A supplied sampling model gives a probability that
its discrepancy is small. A positive gap separates the leading population
direction from alternatives. Even a small discrepancy can change a direction
substantially when that separation collapses. Neither a scatterplot nor
a high explained-variance percentage proves prediction quality or a reliable
population direction.

## Speaking the language

| Form | Spoken reading | Object and meaning |
| --- | --- | --- |
| X∈ℝ^(n×d) | “X is an n by d real matrix” | n observation rows and d feature columns; axis meanings are part of the model. |
| μ̂ | “mu hat” | The fitted training feature mean, a d-vector. |
| C=X−1μ̂ᵀ | “C equals X minus one mu hat transpose” | Center each row with the same fitted mean; 1 is an n-vector of ones. |
| V_k | “V sub k” | d-by-k matrix of selected orthonormal feature directions. |
| Z=CV_k | “Z equals C V sub k” | n-by-k score table; each row's coordinates in the selected directions. |
| Σ | “capital sigma” | Population covariance here; a summation sign with indices is a different operation. |
| Σ̂_n | “sigma hat sub n” | Divisor-n empirical covariance CᵀC/n. |
| S | “S” | Divisor-(n−1) sample covariance for n>1; state the target/divisor each time. |
| α | “alpha” | A prescribed failure-probability allowance, strictly between zero and one. |
| δ | “delta” | A covariance operator-error budget; it has squared feature units. |
| g=λ₁−λ₂ | “g equals lambda one minus lambda two” | The true population top eigenvalue gap; positive g identifies a unique top line. |
| sin∠(u,û) | “sine of the angle between u and u hat” | Unoriented, sign-invariant direction discrepancy, with angle in [0,π/2]. |

Two eigenvectors differing only by sign describe the same PCA line. A
**subspace** may remain meaningful when no unique basis within it exists.
This lesson proves a single separated top-line bound; general separated
multi-dimensional subspace perturbation is a further theorem.

## Fit a general finite table before interpreting a population

Let n≥1,d≥1, and X contain finite real entries. Define μ̂_j=Σ_i X_ij/n and
C_ij=X_ij−μ̂_j. Each centered column sums to zero. Therefore its column
space lies in the (n−1)-dimensional space perpendicular to the all-ones
vector, and rank(C)≤min(d,n−1). At n=1, C is zero.

Take a thin SVD C=U diag(σ) Vᵀ, with p=min(n,d) singular slots,
σ₁≥...≥σ_p≥0, U of shape(n,p), and V of shape(d,p). For 0≤k≤p choose
V_k from its first k columns. If k=0, the projection is the zero map and
the reconstruction is just the mean. If k exceeds the positive rank, added
zero modes retain no additional variation; they require a supplied
orthonormal completion, not division by a zero singular value.

For n>1, S=CᵀC/(n−1). Its positive eigenvalues are λ_j=σ_j²/(n−1),
with the corresponding V columns as feature directions. For n=1 the
divisor-(n−1) object is undefined and must be rejected or omitted; divisor-n
empirical covariance is the zero matrix and remains defined. A wide SVD's
p-slot list does not list every input-nullspace direction. Use 028's padded
convention if claiming all d covariance eigenvalues.

An orthonormal V_k defines P_k=V_kV_kᵀ. Scores and centered reconstruction
are Z=CV_k and Ĉ=ZV_kᵀ=CP_k. Its discarded Frobenius squared magnitude is
Σ_(j>k) σ_j². Restoring μ̂ gives reconstructed rows. This identity follows
by expanding in orthonormal singular directions; it is not an empirical
claim about future data or labels.

### Step by step: fit PCA to one small table, by hand and then in Python

The section above states the whole fitting procedure in four short paragraphs. This part does every one of its operations on one table of five rows and two columns. Nothing is skipped. The same table is used through the rest of the lesson, so keep your paper.

**The table.** Five observations (rows), two features (columns):

```text
        feature 0   feature 1
row 0       1           1
row 1       3           3
row 2       4           3
row 3       5           5
row 4       7           3
```

In the lesson's symbols `n = 5` and `d = 2`, and the table is the matrix `X` with shape `(5, 2)`.

**Words used below, each defined once.**

- **Principal component analysis (PCA)**: a procedure that takes a table of numbers and returns (1) the mean of each column, (2) a list of perpendicular unit directions in feature space, ordered by how much of the table's spread lies along each one, and (3) the amount of spread along each direction.
- **To centre** a table: to subtract from every row the same vector of column means.
- **Fitted state**: the numbers a procedure computed from data and stored. For PCA the fitted state is the mean vector and the directions.
- **Score** of a row on a direction: the dot product of the centred row with the unit direction. It is one number: how far along the direction the row lies.

#### Idea 1: the fitted mean `μ̂` and the centred table `C`

**Say it aloud.** `μ̂_j = Σ_i X_ij / n`.

- Symbol by symbol: "mu hat sub j equals the sum over i of X sub i j, divided by n."
- By meaning: "the fitted mean of feature j is the total of column j divided by the number of rows."
- `C_ij = X_ij − μ̂_j`: "C sub i j equals X sub i j minus mu hat sub j"; by meaning, "entry i, j of the centred table is the original entry minus the mean of its own column."
- The hat on `μ̂` is spoken: "mu hat". A hat means "computed from this table". Plain `μ` (no hat) is kept for the mean of a population, which this lesson meets later. Do not read `μ̂` as "the mean of the feature" without saying of which rows.
- How not to say it: "subtract the mean" with no owner. There are two means here (one per column), and later there will be training rows and held-out rows. Always say whose mean.

**How to think about it.**

1. What kind of object is `μ̂`? A vector with `d` entries, one per feature. Here it has 2 entries.
2. What kind of object is `C`? A table with the same shape as `X`: `(5, 2)`.
3. What is fixed and what varies? The table is fixed. The index `j` (which column) varies from 0 to 1; inside each column the index `i` (which row) varies from 0 to 4.
4. What are the units? The mean of a column has the units of that column. If feature 0 is in metres, `μ̂_0` is in metres and so is every entry of column 0 of `C`.
5. What would break it? `n = 0` (division by zero). A non-finite entry (infinity or "not a number") would spread into the mean and then into every centred entry of that column.
6. What is the smallest example? `n = 1`: the mean is the single row, and the centred table is one row of zeros.
7. What is it not saying? Centring does not rescale anything and does not rotate anything. It moves the cloud of points so that its balance point is the origin.

**By hand, every step.**

1. Add column 0: `1 + 3 + 4 + 5 + 7`. Left to right: `1 + 3 = 4`; `4 + 4 = 8`; `8 + 5 = 13`; `13 + 7 = 20`. (Addition.)
2. Divide by `n = 5`: `20 / 5 = 4`. So `μ̂_0 = 4`. (Definition of the mean.)
3. Add column 1: `1 + 3 + 3 + 5 + 3`. `1 + 3 = 4`; `4 + 3 = 7`; `7 + 5 = 12`; `12 + 3 = 15`. (Addition.)
4. Divide by 5: `15 / 5 = 3`. So `μ̂_1 = 3`, and `μ̂ = (4, 3)`. (Definition of the mean.)
5. Centre row 0: `(1 − 4, 1 − 3) = (−3, −2)`. (Definition of `C`: subtract the column's mean from each entry.)
6. Centre row 1: `(3 − 4, 3 − 3) = (−1, 0)`.
7. Centre row 2: `(4 − 4, 3 − 3) = (0, 0)`. This row is the mean itself.
8. Centre row 3: `(5 − 4, 5 − 3) = (1, 2)`.
9. Centre row 4: `(7 − 4, 3 − 3) = (3, 0)`.
10. Check by a different route. The lesson says each centred column sums to zero. Column 0 of `C`: `−3 + (−1) + 0 + 1 + 3 = 0`. Column 1 of `C`: `−2 + 0 + 0 + 2 + 0 = 0`. Both hold. If either sum were not zero, a subtraction above would be wrong.

Why must each centred column sum to zero? In symbols, for a fixed column `j`:

1. `Σ_i C_ij = Σ_i (X_ij − μ̂_j)`. (Definition of `C`.)
2. `= Σ_i X_ij − Σ_i μ̂_j`. (A sum of differences is the difference of the sums.)
3. `= Σ_i X_ij − n μ̂_j`. (`μ̂_j` does not depend on `i`; adding it `n` times gives `n μ̂_j`.)
4. `= Σ_i X_ij − n (Σ_i X_ij / n)`. (Definition of `μ̂_j`.)
5. `= Σ_i X_ij − Σ_i X_ij = 0`. (The factor `n` cancels the divisor `n`, which is allowed because `n ≥ 1`.)

**The rank bound, slowed down.** The original text says "its column space lies in the (n−1)-dimensional space perpendicular to the all-ones vector, and rank(C) ≤ min(d, n−1)". Unpack it.

- The **all-ones vector** `1` has `n` entries, all equal to 1. The dot product of `1` with a column of `C` is the sum of that column's entries. Step 5 above says that sum is zero. A zero dot product means "perpendicular". So every column of `C` is perpendicular to `1`.
- The vectors perpendicular to one nonzero vector in `n` dimensions form a space of dimension `n − 1` (lesson 027). Every column of `C` lies in it, so the columns can span at most `n − 1` dimensions.
- `C` has only `d` columns, so they can span at most `d` dimensions.
- The **rank** is the dimension spanned by the columns (lesson 025). It is at most both numbers, so `rank(C) ≤ min(d, n − 1)`.
- For this table: `min(2, 4) = 2`. With `n = 1`: `min(d, 0) = 0`, so `C` is the zero table. That is the "At n = 1, C is zero" sentence.
- Where each fact was used: centring gave the perpendicularity; the count of columns gave `d`. Without centring the bound is `min(d, n)`. It is one larger only when `d ≥ n`; otherwise it is unchanged. Here both bounds are 2: `min(2, 4) = min(2, 5) = 2`.

**In Python, line by line.** Plain Python with exact fractions. No NumPy yet.

<!-- run:071-01 -->
```python
from fractions import Fraction as F

X = [[1, 1], [3, 3], [4, 3], [5, 5], [7, 3]]
n = len(X)
d = len(X[0])
print("n =", n, "rows, d =", d, "columns")

mu = []
for j in range(d):
    column = [F(row[j]) for row in X]
    total = sum(column)
    mu.append(total / n)
    print(f"column {j}: values {[str(v) for v in column]}, sum {total}, mean {total}/{n} = {mu[j]}")

C = []
for i, row in enumerate(X):
    centred = [F(row[j]) - mu[j] for j in range(d)]
    C.append(centred)
    print(f"row {i}: {row} - {[str(m) for m in mu]} = {[str(c) for c in centred]}")

for j in range(d):
    print(f"sum of centred column {j}:", sum(row[j] for row in C))
print("rank of C is at most min(d, n - 1) =", min(d, n - 1))
```
<!-- out:071-01 -->
```text
n = 5 rows, d = 2 columns
column 0: values ['1', '3', '4', '5', '7'], sum 20, mean 20/5 = 4
column 1: values ['1', '3', '3', '5', '3'], sum 15, mean 15/5 = 3
row 0: [1, 1] - ['4', '3'] = ['-3', '-2']
row 1: [3, 3] - ['4', '3'] = ['-1', '0']
row 2: [4, 3] - ['4', '3'] = ['0', '0']
row 3: [5, 5] - ['4', '3'] = ['1', '2']
row 4: [7, 3] - ['4', '3'] = ['3', '0']
sum of centred column 0: 0
sum of centred column 1: 0
rank of C is at most min(d, n - 1) = 2
```

- `from fractions import Fraction as F` makes exact rational numbers available under the short name `F`. Say: "from fractions import Fraction as F".
- `X = [[1, 1], ...]` binds the name `X` to a list of five rows; each row is a list of two integers.
- `n = len(X)` is 5 (the number of rows). `d = len(X[0])` is 2 (the length of the first row).
- `mu = []` starts an empty list for the means. The loop `for j in range(d)` runs with `j = 0` and then `j = 1`.
- `column = [F(row[j]) for row in X]` collects entry `j` of every row as exact fractions. For `j = 0` it is `[1, 3, 4, 5, 7]`.
- `total = sum(column)` is 20, then `mu.append(total / n)` stores `20/5 = 4`. Because `total` is a `Fraction`, the division is exact. After the loop `mu` is `[Fraction(4, 1), Fraction(3, 1)]`.
- The second loop builds `C` one row at a time. `centred = [F(row[j]) - mu[j] for j in range(d)]` is "this row's entry minus that column's mean, for each column". Say: "centred is the list of row j minus mu j, for j in range d."
- `sum(row[j] for row in C)` adds column `j` of `C`; both sums print 0, the check from step 10.
- `min(d, n - 1)` is the rank bound, 2.

**Picture.**

![Two panels. Left: five blue circles at (1,1), (3,3), (4,3), (5,5), (7,3) with a red star at the mean (4,3) and dashed arrows from the star to each circle. Right: the same five points as green squares after centring, at (-3,-2), (-1,0), (0,0), (1,2), (3,0), with the red star at the origin.](../../figures/071_centre.png)

Look first at the red star in the left panel: it is the mean `(4, 3)`. Each dashed arrow runs from the star to a data row; that arrow is the row minus the mean, which is the centred row. The right panel draws the arrows' tips with the star moved to the origin. The horizontal axis is feature 0 and the vertical axis is feature 1 in both panels; circles are raw rows and squares are centred rows. Conclude: the cloud keeps its shape and size. Only its position changed.

#### Idea 2: the matrix `CᵀC`, entry by entry, and the two covariance matrices

**Say it aloud.** `S = CᵀC / (n − 1)`.

- Symbol by symbol: "S equals C transpose C, divided by n minus one."
- By meaning: "entry j, k of S is the sum over rows of (centred feature j times centred feature k), divided by one less than the number of rows." It is the sample covariance of features j and k (lesson 055). On the diagonal (`j = k`) it is the sample variance of feature j.
- `Σ̂_n = CᵀC / n`: "sigma hat sub n equals C transpose C over n." It is the same sums with divisor `n`: the empirical covariance.
- How not to say it: "the covariance" with no divisor. The two matrices differ by the factor `n/(n − 1)`, which is `5/4` here. Say "sample covariance, divisor n minus one" or "empirical covariance, divisor n".

**How to think about it.**

1. What kind of object? `C` has shape `(n, d)`, so `Cᵀ` has shape `(d, n)` and the product `CᵀC` has shape `(d, d)`. Here it is 2 by 2, whatever `n` is.
2. What does entry `(j, k)` mean? Take column `j` of `C` and column `k` of `C`, multiply them entry by entry, and add. It is the dot product of two columns.
3. What are the units? Units of feature j times units of feature k. A diagonal entry has squared units.
4. Is it symmetric? Yes. Entry `(j, k)` and entry `(k, j)` are the same dot product, because multiplication of numbers commutes.
5. What would break it? `n = 1` makes the divisor `n − 1` zero, so `S` is undefined. `Σ̂_n` is still defined (it is the zero matrix).
6. What is it not saying? `S` describes these five rows. Whether it is close to the covariance of a population is a separate question with its own assumptions, taken up later in the lesson.

**By hand, every step.** Write the centred columns side by side: column 0 is `(−3, −1, 0, 1, 3)` and column 1 is `(−2, 0, 0, 2, 0)`.

1. Entry `(0, 0)`: square each entry of column 0 and add. `(−3)² = 9`; `(−1)² = 1`; `0² = 0`; `1² = 1`; `3² = 9`. Sum: `9 + 1 + 0 + 1 + 9 = 20`. (Dot product of column 0 with itself.)
2. Entry `(0, 1)`: multiply column 0 by column 1, row by row. `(−3)(−2) = 6`; `(−1)(0) = 0`; `(0)(0) = 0`; `(1)(2) = 2`; `(3)(0) = 0`. Sum: `6 + 0 + 0 + 2 + 0 = 8`. (Dot product of column 0 with column 1.)
3. Entry `(1, 0)`: the same products in the other order, so also `8`. (Multiplication commutes.)
4. Entry `(1, 1)`: square each entry of column 1 and add. `4 + 0 + 0 + 4 + 0 = 8`.
5. So `CᵀC = [[20, 8], [8, 8]]`.
6. Divide every entry by `n − 1 = 4`: `S = [[5, 2], [2, 2]]`. (Definition of the sample covariance.)
7. Divide every entry of `CᵀC` by `n = 5` instead: `Σ̂_n = [[4, 8/5], [8/5, 8/5]]`. (Definition of the empirical covariance.)
8. Check by a different route: the sample variance of feature 0 from lesson 055's formula is "sum of squared deviations divided by n − 1" = `20/4 = 5`, which is entry `(0, 0)` of `S`. The sample variance of feature 1 is `8/4 = 2`, which is entry `(1, 1)`.

**In Python, line by line.**

<!-- run:071-02 -->
```python
from fractions import Fraction as F

C = [[-3, -2], [-1, 0], [0, 0], [1, 2], [3, 0]]
n, d = len(C), len(C[0])

G = [[F(0)] * d for _ in range(d)]
for j in range(d):
    for k in range(d):
        products = [row[j] * row[k] for row in C]
        G[j][k] = F(sum(products))
        print(f"G[{j}][{k}] = sum of column {j} times column {k} = {products} -> {G[j][k]}")

S = [[G[j][k] / (n - 1) for k in range(d)] for j in range(d)]
Sn = [[G[j][k] / n for k in range(d)] for j in range(d)]
print("G = C^T C          =", [[str(v) for v in row] for row in G])
print("S = G / (n - 1)    =", [[str(v) for v in row] for row in S])
print("Sigma_hat_n = G / n =", [[str(v) for v in row] for row in Sn])
print("symmetric:", G[0][1] == G[1][0])
```
<!-- out:071-02 -->
```text
G[0][0] = sum of column 0 times column 0 = [9, 1, 0, 1, 9] -> 20
G[0][1] = sum of column 0 times column 1 = [6, 0, 0, 2, 0] -> 8
G[1][0] = sum of column 1 times column 0 = [6, 0, 0, 2, 0] -> 8
G[1][1] = sum of column 1 times column 1 = [4, 0, 0, 4, 0] -> 8
G = C^T C          = [['20', '8'], ['8', '8']]
S = G / (n - 1)    = [['5', '2'], ['2', '2']]
Sigma_hat_n = G / n = [['4', '8/5'], ['8/5', '8/5']]
symmetric: True
```

- `C = [...]` is the centred table from Idea 1, typed in as integers.
- `G = [[F(0)] * d for _ in range(d)]` builds a 2 by 2 table of exact zeros. The name `G` stands for the matrix `CᵀC` (it is often called the Gram matrix of the columns).
- The two nested loops visit every pair `(j, k)`. `products = [row[j] * row[k] for row in C]` is the list of row-by-row products of column `j` and column `k`; the printed lists are steps 1 to 4 above.
- `G[j][k] = F(sum(products))` stores the dot product.
- `S = [[G[j][k] / (n - 1) ...` divides each entry by 4. `Sn` divides by 5.
- The last line checks symmetry: `G[0][1] == G[1][0]` is `True`.

#### Idea 3: eigenvalues and eigenvectors of the 2 by 2 matrix `S`

An **eigenvector** of a square matrix `S` is a nonzero vector `v` whose image `Sv` is a multiple of itself: `Sv = λv`. The multiple `λ` is its **eigenvalue** (lesson 026). For a symmetric matrix the eigenvalues are real and eigenvectors for different eigenvalues are perpendicular (lesson 028).

**Say it aloud.** `Sv = λv`.

- Symbol by symbol: "S v equals lambda v."
- By meaning: "S sends the direction v to a multiple of the same direction; lambda is the stretch factor."
- `det(S − λI) = 0`: "the determinant of S minus lambda times the identity equals zero"; by meaning, "lambda is a number for which S minus lambda I squashes some nonzero vector to zero."
- How not to say it: "the eigenvector". A multiple of an eigenvector is again an eigenvector for the same eigenvalue. Say "an eigenvector" or "the eigenvector line", and after normalising, "a unit eigenvector, fixed up to sign".

**How to think about it.**

1. What kind of object is `λ`? A number, with the units of `S` (squared feature units).
2. What kind of object is `v`? A vector in feature space with `d` entries. It is a direction, so only its line matters.
3. How many are there? A 2 by 2 symmetric matrix has two real eigenvalues, counted with repetition, and two perpendicular eigenvector lines when the eigenvalues differ.
4. What would break uniqueness? A tie `λ₁ = λ₂`. Then every direction is an eigenvector and no first direction is singled out.
5. What is the plan? (a) Write the characteristic equation. (b) Solve the quadratic. (c) For each root, solve `(S − λI)v = 0`. (d) Scale to unit length.

**By hand, every step.** `S = [[5, 2], [2, 2]]`.

1. Form `S − λI`: subtract `λ` from each diagonal entry. `[[5 − λ, 2], [2, 2 − λ]]`. (Definition of `λI`.)
2. Take the determinant of a 2 by 2 matrix `[[a, b], [c, d]]`, which is `ad − bc`: `(5 − λ)(2 − λ) − (2)(2)`. (Lesson 026.)
3. Expand the product: `(5)(2) − 5λ − 2λ + λ² = 10 − 7λ + λ²`. (Distributive law, twice.)
4. Subtract `(2)(2) = 4`: `λ² − 7λ + 6`. (Arithmetic: `10 − 4 = 6`.)
5. Set it to zero: `λ² − 7λ + 6 = 0`. This is the characteristic equation. Recall from lesson 070 that the **trace**, written `tr(S)`, is the sum of the diagonal entries of a square matrix. Here `tr(S) = 5 + 2 = 7`, and the determinant is `5·2 − 2·2 = 6`.
6. Quadratic formula with `a = 1, b = −7, c = 6`: discriminant `b² − 4ac = 49 − 24 = 25`. Its square root is `5`. (Lesson 013.)
7. `λ = (7 + 5)/2 = 6` or `λ = (7 − 5)/2 = 1`. Order them: `λ₁ = 6`, `λ₂ = 1`.
8. Check: the roots add to `7` (the trace) and multiply to `6` (the determinant).
9. Eigenvector for `λ₁ = 6`. `S − 6I = [[−1, 2], [2, −4]]`. Write the unknown vector as `(x, y)`. The first row gives `−x + 2y = 0`. (Definition: `(S − λI)v = 0`.) Here `x, y` name coordinates; `v₁, v₂` below name whole unit eigenvectors.
10. Solve it: `x = 2y`. Choose `y = 1`, so `x = 2`. An eigenvector is `w₁ = (2, 1)`. (Any nonzero choice of `y` gives a vector on the same line.)
11. Check with the second row: `2(2) − 4(1) = 0`. It holds, as it must: the two rows of `S − 6I` are multiples of each other because the determinant is zero.
12. Check against the definition: `S w₁ = (5·2 + 2·1, 2·2 + 2·1) = (12, 6) = 6·(2, 1)`. It holds.
13. Eigenvector for `λ₂ = 1`. `S − I = [[4, 2], [2, 1]]`. First row: `4x + 2y = 0`, so `y = −2x`. Choose `x = −1`, so `y = 2`. An eigenvector is `w₂ = (−1, 2)`.
14. Check: `S w₂ = (5·(−1) + 2·2, 2·(−1) + 2·2) = (−1, 2) = 1·(−1, 2)`. It holds.
15. Perpendicular? `w₁ · w₂ = (2)(−1) + (1)(2) = 0`. Yes.
16. Scale to unit length. The length of `w₁` is `√(2² + 1²) = √5`. So `v₁ = (2, 1)/√5 ≈ (0.894427, 0.447214)`. The length of `w₂` is also `√5`, so `v₂ = (−1, 2)/√5 ≈ (−0.447214, 0.894427)`.

These are the **principal directions** of the table. `v₁` is the first one because its eigenvalue is the larger. The original text reaches the same objects through the SVD of `C`; Idea 4 shows the two routes agree.

**In Python, line by line.**

<!-- run:071-03 -->
```python
from fractions import Fraction as F
import math

S = [[F(5), F(2)], [F(2), F(2)]]
a, b, c = S[0][0], S[0][1], S[1][1]

trace = a + c
det = a * c - b * b
disc = trace * trace - 4 * det
root = math.isqrt(int(disc))
print("trace =", trace, " determinant =", det, " discriminant =", disc, " square root =", root)
assert root * root == disc

lam1 = (trace + root) / 2
lam2 = (trace - root) / 2
print("lambda_1 =", lam1, " lambda_2 =", lam2)
print("check: sum", lam1 + lam2, "= trace;", "product", lam1 * lam2, "= determinant")

for lam in (lam1, lam2):
    top_row = (a - lam, b)
    w = (b, lam - a)
    Sw = (a * w[0] + b * w[1], b * w[0] + c * w[1])
    print(f"lambda = {lam}: first row of S - lambda I is {tuple(str(t) for t in top_row)};"
          f" w = {tuple(str(t) for t in w)}; S w = {tuple(str(t) for t in Sw)};"
          f" lambda w = {tuple(str(lam * t) for t in w)}")

w1, w2 = (2, 1), (-1, 2)
print("w1 . w2 =", w1[0] * w2[0] + w1[1] * w2[1])
length = math.sqrt(w1[0] ** 2 + w1[1] ** 2)
print("length of w1 = sqrt(5) =", round(length, 6))
print("v1 =", tuple(round(t / length, 6) for t in w1), " v2 =", tuple(round(t / length, 6) for t in w2))
```
<!-- out:071-03 -->
```text
trace = 7  determinant = 6  discriminant = 25  square root = 5
lambda_1 = 6  lambda_2 = 1
check: sum 7 = trace; product 6 = determinant
lambda = 6: first row of S - lambda I is ('-1', '2'); w = ('2', '1'); S w = ('12', '6'); lambda w = ('12', '6')
lambda = 1: first row of S - lambda I is ('4', '2'); w = ('2', '-4'); S w = ('2', '-4'); lambda w = ('2', '-4')
w1 . w2 = 0
length of w1 = sqrt(5) = 2.236068
v1 = (0.894427, 0.447214)  v2 = (-0.447214, 0.894427)
```

- `a, b, c = S[0][0], S[0][1], S[1][1]` names the three distinct entries of the symmetric matrix: `a = 5`, `b = 2`, `c = 2`.
- `trace = a + c` is 7; `det = a * c - b * b` is 6; `disc = trace * trace - 4 * det` is 25.
- `math.isqrt(int(disc))` is the integer square root, 5. The `assert` stops the program if 25 were not a perfect square, so the exact route is only used when it is valid.
- `lam1`, `lam2` are the two roots 6 and 1, still exact fractions.
- In the loop, `top_row = (a - lam, b)` is the first row of `S − λI`. The vector `w = (b, lam - a)` solves `(a − λ)w₀ + b·w₁ = 0`, because `(a − λ)·b + b·(λ − a) = 0`. For `λ = 6` it is `(2, 1)`. For `λ = 1` it is `(2, −4)`, which is `−2` times the hand choice `(−1, 2)`: the same line.
- `Sw` multiplies `S` by `w`; the print shows `S w` beside `λ w`, and they match.
- `math.sqrt(...)` is floating point; `round(..., 6)` keeps six decimals for display.

#### Idea 4: the thin SVD of `C` gives the same directions without forming `CᵀC`

The **singular value decomposition (SVD)** writes a matrix as `C = U diag(σ) Vᵀ` (lesson 028). The columns of `V` are perpendicular unit vectors in feature space `ℝ^d`. The columns of `U` are perpendicular unit vectors in observation space `ℝ^n`. For `σ_j > 0`, the corresponding columns of `U` span the column space of `C`, and those of `V` span its row space. The **singular values** `σ₁ ≥ σ₂ ≥ … ≥ 0` are the stretch factors. **Thin** means only `p = min(n, d)` columns are kept in `U` and `V`.

**Say it aloud.** `C = U diag(σ) Vᵀ`.

- Symbol by symbol: "C equals U times diag sigma times V transpose."
- By meaning: "to apply C to a feature vector, first take its coordinates along the columns of V, then stretch coordinate j by sigma j, then use those numbers as weights on the columns of U."
- `λ_j = σ_j² / (n − 1)`: "lambda j equals sigma j squared over n minus one"; by meaning, "the sample variance along direction j is the squared singular value divided by n minus one."
- How not to say it: "the singular values are the variances". They are not. Squared singular values are sums of squares along the directions; dividing by `n − 1` makes them variances.

**How to think about it.**

1. Why is `λ_j = σ_j²/(n − 1)`? Substitute the SVD into `CᵀC`.
2. What are the shapes? Here `p = min(5, 2) = 2`, so `U` is `(5, 2)`, `σ` has 2 entries, `V` is `(2, 2)`.
3. What is fixed up to sign? Each pair (column of `U`, column of `V`) can be negated together without changing `C`. A library may return either sign.
4. What would break the directions? Tied singular values (any rotation inside the tie is valid) and zero singular values (the directions for a zero singular value are not determined by `C`).

**By hand, every step.** Why the squared singular values are the eigenvalues of `CᵀC`:

1. `CᵀC = (U diag(σ) Vᵀ)ᵀ (U diag(σ) Vᵀ)`. (Substitute the SVD for both factors.)
2. `= V diag(σ) Uᵀ U diag(σ) Vᵀ`. (The transpose of a product reverses the order; `diag(σ)` is its own transpose.)
3. `= V diag(σ) I diag(σ) Vᵀ`. (The columns of `U` are orthonormal, so `UᵀU = I`.)
4. `= V diag(σ²) Vᵀ`. (A diagonal matrix times itself squares each diagonal entry.)
5. Multiply both sides on the right by `V`: `CᵀC V = V diag(σ²)`. (`VᵀV = I` because the columns of `V` are orthonormal.)
6. Read column `j`: `CᵀC v_j = σ_j² v_j`. So `v_j` is an eigenvector of `CᵀC` with eigenvalue `σ_j²`. (Definition of eigenvector.)
7. Divide by `n − 1`: `S v_j = (σ_j²/(n − 1)) v_j`. (Definition of `S`.)

For this table: the eigenvalues of `CᵀC = [[20, 8], [8, 8]]` are `4·6 = 24` and `4·1 = 4` (four times those of `S`). So `σ₁ = √24 ≈ 4.898979` and `σ₂ = √4 = 2`. Check: `σ₁² + σ₂² = 28`, and the sum of all squared entries of `C` is `9 + 4 + 1 + 0 + 0 + 0 + 1 + 4 + 9 + 0 = 28`.

**In Python, line by line.** NumPy now. Everything above was plain Python.

<!-- run:071-04 -->
```python
import numpy as np

X = np.array([[1, 1], [3, 3], [4, 3], [5, 5], [7, 3]], dtype=float)
n, d = X.shape
mu = X.mean(axis=0)
C = X - mu
print("mu =", mu)

U, s, Vt = np.linalg.svd(C, full_matrices=False)
print("shapes: U", U.shape, " s", s.shape, " Vt", Vt.shape)
print("singular values s      =", np.round(s, 6))
print("s squared              =", np.round(s**2, 6))
print("s squared / (n - 1)    =", np.round(s**2 / (n - 1), 6))


def fix_sign(v):
    """Return v or -v, whichever has a positive largest-magnitude entry."""
    return v if v[np.argmax(np.abs(v))] > 0 else -v


for j in range(d):
    print(f"direction {j + 1} (row {j} of Vt, sign fixed):", np.round(fix_sign(Vt[j]), 6))

S = np.cov(X, rowvar=False)
print("np.cov(X, rowvar=False) =", S.tolist())
w, V = np.linalg.eigh(S)
print("eigh eigenvalues (ascending):", np.round(w, 6))
print("eigh top direction (last column, sign fixed):", np.round(fix_sign(V[:, -1]), 6))
print("two routes agree within 1e-12:",
      float(np.max(np.abs(fix_sign(V[:, -1]) - fix_sign(Vt[0])))) < 1e-12)
print("U^T U = I:", np.allclose(U.T @ U, np.eye(d)), "  Vt Vt^T = I:", np.allclose(Vt @ Vt.T, np.eye(d)))
print("U diag(s) Vt rebuilds C:", np.allclose(U @ np.diag(s) @ Vt, C))
```
<!-- out:071-04 -->
```text
mu = [4. 3.]
shapes: U (5, 2)  s (2,)  Vt (2, 2)
singular values s      = [4.898979 2.      ]
s squared              = [24.  4.]
s squared / (n - 1)    = [6. 1.]
direction 1 (row 0 of Vt, sign fixed): [0.894427 0.447214]
direction 2 (row 1 of Vt, sign fixed): [-0.447214  0.894427]
np.cov(X, rowvar=False) = [[5.0, 2.0], [2.0, 2.0]]
eigh eigenvalues (ascending): [1. 6.]
eigh top direction (last column, sign fixed): [0.894427 0.447214]
two routes agree within 1e-12: True
U^T U = I: True   Vt Vt^T = I: True
U diag(s) Vt rebuilds C: True
```

- `X = np.array(..., dtype=float)` builds a NumPy array of shape `(5, 2)` holding floating-point numbers.
- `mu = X.mean(axis=0)` averages down the rows, one result per column. `axis=0` names the axis that disappears. Say: "mu is X dot mean over axis zero."
- `C = X - mu` subtracts the length-2 vector from every row. NumPy matches the vector against the last axis; this is called broadcasting (lesson 062).
- `U, s, Vt = np.linalg.svd(C, full_matrices=False)` computes the thin SVD. `full_matrices=False` asks for the thin shapes. The third result is `Vᵀ`, not `V`: its rows are the directions. The NumPy manual says the singular values are "sorted in descending order" (source 1).
- `s**2 / (n - 1)` prints `[6. 1.]`: the eigenvalues found by hand.
- `fix_sign` returns `v` or `−v`, so that the entry of largest size is positive. It only chooses a representative of the line for printing.
- `np.cov(X, rowvar=False)` is the sample covariance with divisor `n − 1`; `rowvar=False` says "columns are the variables" (source 3).
- `np.linalg.eigh(S)` is the eigenvalue routine for symmetric matrices. It returns eigenvalues in ascending order (source 2), so the top direction is the last column, `V[:, -1]`.
- The last three print calls check that the `eigh` and SVD top directions agree within `1e-12`, that `U` and `Vt` are orthonormal, and that `U diag(s) Vt` rebuilds `C`.

**Common mistake.** Three wrong moves that each run without an error message.

<!-- run:071-05 -->
```python
import numpy as np


def fix_sign(v):
    """Choose one whole-vector sign for printing; keep relative coordinate signs."""
    return v if v[np.argmax(np.abs(v))] > 0 else -v

X = np.array([[1, 1], [3, 3], [4, 3], [5, 5], [7, 3]], dtype=float)

wrong = np.cov(X)                       # mistake 1: rows treated as variables
right = np.cov(X, rowvar=False)
print("np.cov(X) has shape", wrong.shape, "-- a 5 by 5 matrix about rows, not features")
print("np.cov(X, rowvar=False) has shape", right.shape, "and equals", right.tolist())

_, s_raw, Vt_raw = np.linalg.svd(X, full_matrices=False)          # mistake 2: no centring
_, s_c, Vt_c = np.linalg.svd(X - X.mean(axis=0), full_matrices=False)
mean_direction = X.mean(axis=0) / np.linalg.norm(X.mean(axis=0))
print("first direction without centring:", np.round(fix_sign(Vt_raw[0]), 4),
      " share of squares:", round(float(s_raw[0] ** 2 / (s_raw**2).sum()), 4))
print("direction of the mean (4, 3)/5:  ", mean_direction)
print("first direction with centring:   ", np.round(fix_sign(Vt_c[0]), 4),
      " share of squares:", round(float(s_c[0] ** 2 / (s_c**2).sum()), 4))

v_a = Vt_c[0]
v_b = -Vt_c[0]                          # mistake 3: comparing directions entry by entry
print("entrywise equal:", bool(np.allclose(v_a, v_b)), "  same line (|dot| = 1):", bool(np.isclose(abs(v_a @ v_b), 1.0)))
print("same projector v v^T:", bool(np.allclose(np.outer(v_a, v_a), np.outer(v_b, v_b))))

mixed = np.array([-1.0, 2.0]) / np.sqrt(5.0)
print("mixed-sign direction:", np.round(fix_sign(mixed), 4))
print("entrywise abs changes its line, |dot| =", round(float(abs(mixed @ np.abs(mixed))), 4))
```
<!-- out:071-05 -->
```text
np.cov(X) has shape (5, 5) -- a 5 by 5 matrix about rows, not features
np.cov(X, rowvar=False) has shape (2, 2) and equals [[5.0, 2.0], [2.0, 2.0]]
first direction without centring: [0.8144 0.5802]  share of squares: 0.9702
direction of the mean (4, 3)/5:   [0.8 0.6]
first direction with centring:    [0.8944 0.4472]  share of squares: 0.8571
entrywise equal: False   same line (|dot| = 1): True
same projector v v^T: True
mixed-sign direction: [-0.4472  0.8944]
entrywise abs changes its line, |dot| = 0.6
```

- Mistake 1: `np.cov(X)` without `rowvar=False`. NumPy's default treats each row as a variable (source 3). The result has shape `(5, 5)`. How to notice: print the shape; a covariance of features must be `(d, d)`. Repair: `rowvar=False`, or compute `C.T @ C / (n - 1)` yourself.
- Mistake 2: SVD of `X` without centring. The first direction is then `(0.8144, 0.5802)`, close to the direction of the mean `(0.8, 0.6)`, and it appears to hold 97 percent of the squares. That ratio concerns squared distance from the origin, which includes both centred spread and the mean offset. Closeness to the mean direction happens in this example; it is not a general identity. How to notice: inspect the centring step, rather than relying on alignment with the mean. Repair: subtract the fitted mean first.
- Mistake 3: comparing two directions entry by entry. `v` and `−v` are the same line, and the comparison says `False`. Repair: compare `|v · w|` with 1, or compare the projectors `v vᵀ` and `w wᵀ`. The final two lines also show why entrywise absolute values are not a repair: `(-1, 2)/√5` and `(1, 2)/√5` have absolute dot product `3/5 = 0.6`, not 1, so they are different lines. `fix_sign` flips the whole vector if its largest-magnitude coordinate is negative; it preserves relative coordinate signs and is only a display convention.

**By hand, every step.** Why an uncentred first direction need not be the mean direction:

1. Write `X = C + 1μ̂ᵀ`, with `Cᵀ1 = 0` because each centred column sums to zero.
2. Expand `XᵀX = CᵀC + Cᵀ1μ̂ᵀ + μ̂1ᵀC + μ̂1ᵀ1μ̂ᵀ`.
3. The middle terms vanish and `1ᵀ1 = n`, so `XᵀX = CᵀC + nμ̂μ̂ᵀ`.
4. Thus for a unit direction `v`, `‖Xv‖² = ‖Cv‖² + n(μ̂ᵀv)²`. The maximiser balances centred variation and the offset. A dominant offset can pull it toward the mean.
5. Counterexample: rows `(1, 10)` and `(1, −10)` have mean `(1, 0)`, centred rows `(0, 10)` and `(0, −10)`, and `XᵀX = diag(2, 200)`. The leading direction `(0, 1)` is perpendicular to the mean. Check directly: the squared scores total 200 vertically and 2 horizontally.

#### Idea 5: scores, reconstruction, and what is discarded

**Say it aloud.** `Z = C V_k`, `Ĉ = Z V_kᵀ = C P_k` with `P_k = V_k V_kᵀ`.

- Symbol by symbol: "Z equals C V sub k"; "C hat equals Z V sub k transpose, which equals C P sub k"; "P sub k equals V sub k V sub k transpose."
- By meaning: "the scores are the coordinates of each centred row along the k kept directions; the reconstruction puts those coordinates back on the directions; P k is the matrix that does both at once: it projects onto the kept directions."
- `Σ_(j>k) σ_j²`: "the sum over j greater than k of sigma j squared"; by meaning, "the total squared length thrown away is the sum of the squared singular values that were not kept."
- How not to say it: "the reconstruction error is the smallest singular value". For `k = 1`, `d = 2` the discarded squared amount is `σ₂²`, a square, and in general it is a sum of several squares.

**How to think about it.**

1. Shapes: `V_k` is `(d, k)`; `Z` is `(n, k)`; `Ĉ` is `(n, d)` again.
2. With `k = 1` here: `V₁` is the single column `v₁ = (2, 1)/√5`, each row gets one score, and every reconstructed row lies on the line through the origin along `v₁`.
3. What is fixed and what varies? `v₁` and `μ̂` are fixed (the fitted state). The row varies.
4. What is `k = 0`? No directions kept: every score list is empty, every centred reconstruction is zero, and restoring the mean gives the mean for every row.
5. What is it not saying? "Small reconstruction error" is a statement about these rows and this squared-distance objective. It is not a statement about new rows or about labels.

**By hand, every step.** The score of a centred row `c = (c₀, c₁)` on `v₁` is `c · v₁ = (2c₀ + c₁)/√5`. Keep `√5` as a symbol.

1. Row 0, `c = (−3, −2)`: `2(−3) + (−2) = −8`. Score `−8/√5`. (Dot product.)
2. Row 1, `c = (−1, 0)`: `2(−1) + 0 = −2`. Score `−2/√5`.
3. Row 2, `c = (0, 0)`: score `0`.
4. Row 3, `c = (1, 2)`: `2(1) + 2 = 4`. Score `4/√5`.
5. Row 4, `c = (3, 0)`: `2(3) + 0 = 6`. Score `6/√5`.
6. Sum of squared scores: `(64 + 4 + 0 + 16 + 36)/5 = 120/5 = 24`. This equals `σ₁² = 24`. (The square of `√5` in the denominator is 5.)
7. Reconstruct row 3 in centred coordinates: score times direction, `(4/√5)·(2, 1)/√5 = (4/5)(2, 1) = (8/5, 4/5)`. (The two factors `√5` multiply to 5, so no square root remains.)
8. Residual of row 3: `(1, 2) − (8/5, 4/5) = (−3/5, 6/5)`. (Subtract entry by entry.)
9. The residual is perpendicular to `v₁`: `(−3/5)(2) + (6/5)(1) = 0`. (Check of the projection.)
10. Restore the mean: `(4, 3) + (8/5, 4/5) = (28/5, 19/5) = (5.6, 3.8)`. That is the reconstructed row 3.
11. Do the same for the other rows (the program below prints all five). Squared residual lengths: row 0, `(1/5)² + (−2/5)² = 5/25 = 1/5`; row 1, `1/5`; row 2, `0`; row 3, `(9 + 36)/25 = 9/5`; row 4, `9/5`. Sum: `1/5 + 1/5 + 0 + 9/5 + 9/5 = 20/5 = 4`. This equals `σ₂² = 4`.
12. Check by a different route (Pythagoras): kept `24` plus lost `4` is `28`, the total squared length of the centred rows found in Idea 4.
13. Share kept: `24/28 = 6/7 ≈ 0.857`. The same ratio from eigenvalues: `λ₁/(λ₁ + λ₂) = 6/7`.

A shortcut for steps 7 and 8: the projector `P₁ = v₁v₁ᵀ = [[4, 2], [2, 1]]/5` has rational entries, so `Ĉ = C P₁` can be computed with fractions and no square root.

**In Python, line by line.**

<!-- run:071-06 -->
```python
from fractions import Fraction as F

mu = [F(4), F(3)]
C = [[F(-3), F(-2)], [F(-1), F(0)], [F(0), F(0)], [F(1), F(2)], [F(3), F(0)]]
w1 = [F(2), F(1)]                      # v1 = w1 / sqrt(5)
P = [[w1[j] * w1[k] / 5 for k in range(2)] for j in range(2)]   # v1 v1^T, exact
print("P = v1 v1^T =", [[str(p) for p in row] for row in P])

kept = F(0)
lost = F(0)
for i, c in enumerate(C):
    t = w1[0] * c[0] + w1[1] * c[1]            # score times sqrt(5)
    recon_c = [P[j][0] * c[0] + P[j][1] * c[1] for j in range(2)]
    resid = [c[j] - recon_c[j] for j in range(2)]
    recon_x = [mu[j] + recon_c[j] for j in range(2)]
    kept += t * t / 5
    lost += resid[0] ** 2 + resid[1] ** 2
    print(f"row {i}: centred {[str(v) for v in c]}  score {t}/sqrt(5)"
          f"  centred reconstruction {[str(v) for v in recon_c]}"
          f"  residual {[str(v) for v in resid]}  restored {[str(v) for v in recon_x]}")

total = sum(c[0] ** 2 + c[1] ** 2 for c in C)
print("sum of squared scores (kept)      =", kept)
print("sum of squared residuals (lost)   =", lost)
print("total squared centred length      =", total, "= kept + lost:", kept + lost == total)
print("explained variance ratio, k = 1   =", kept / total)
```
<!-- out:071-06 -->
```text
P = v1 v1^T = [['4/5', '2/5'], ['2/5', '1/5']]
row 0: centred ['-3', '-2']  score -8/sqrt(5)  centred reconstruction ['-16/5', '-8/5']  residual ['1/5', '-2/5']  restored ['4/5', '7/5']
row 1: centred ['-1', '0']  score -2/sqrt(5)  centred reconstruction ['-4/5', '-2/5']  residual ['-1/5', '2/5']  restored ['16/5', '13/5']
row 2: centred ['0', '0']  score 0/sqrt(5)  centred reconstruction ['0', '0']  residual ['0', '0']  restored ['4', '3']
row 3: centred ['1', '2']  score 4/sqrt(5)  centred reconstruction ['8/5', '4/5']  residual ['-3/5', '6/5']  restored ['28/5', '19/5']
row 4: centred ['3', '0']  score 6/sqrt(5)  centred reconstruction ['12/5', '6/5']  residual ['3/5', '-6/5']  restored ['32/5', '21/5']
sum of squared scores (kept)      = 24
sum of squared residuals (lost)   = 4
total squared centred length      = 28 = kept + lost: True
explained variance ratio, k = 1   = 6/7
```

- `w1 = [F(2), F(1)]` is the unnormalised direction; the comment records that `v₁ = w1/√5`.
- `P = [[w1[j] * w1[k] / 5 ...` builds `v₁v₁ᵀ` exactly: each entry is a product of two entries of `w1` divided by 5.
- In the loop, `t` is the score multiplied by `√5` (an integer), `recon_c` is the row times `P` (the centred reconstruction), `resid` is what was discarded, and `recon_x` adds the mean back.
- `kept += t * t / 5` accumulates squared scores; `lost += ...` accumulates squared residual lengths.
- The last four lines print 24, 4, the check `24 + 4 = 28`, and the ratio `6/7`.

**Picture.**

![Centred rows as green squares, a solid blue line through the origin along direction (2,1) and a dotted orange line along (-1,2). Each square is joined by a dashed red segment to a blue cross on the blue line. Thick arrows from the origin show v1 with length 2.45 and v2 with length 1.](../../figures/071_directions_projections.png)

Look first at the solid line: it is the line of the first principal direction `v₁`. Each green square is a centred row and the blue cross joined to it is its projection, the part that is kept. The dashed red segment is the residual, the part that is discarded; every dashed segment is perpendicular to the solid line. The two thick arrows are `v₁` and `v₂` drawn with lengths `√6 ≈ 2.45` and `√1 = 1`, the standard deviations along the two directions. The axes are the two centred features. Conclude: the solid line is the line through the mean for which the dashed segments are shortest in total squared length (4 out of 28).

**Why a researcher cares.** Every PCA plot of model activations is this computation with `d` equal to the model width: one vector per row, a mean subtracted, the top two directions kept, and the two scores plotted. Three questions decide what the plot means, and all three were answered by hand above: which rows were used to fit the mean and directions, whether the rows were centred, and how much squared length the two kept directions hold. The main tutorial applies the SVD route to a weight matrix in [Chapter 17, section 17.6](../../../tutorial/17_linear_algebra_deeper.md) with the call at [code/11_linear_algebra_lora.py](../../../code/11_linear_algebra_lora.py) line 211, and defines PCA with the same symbols in [the linear algebra foundations, item 24](../../../tutorial/00_math_foundations_2_linear_algebra.md#pca). A plot made from uncentred activations can put a dominant shared offset near its first axis (mistake 2 above). That axis maximises a mixture of centred spread and offset; it need not reveal variation among inputs.

For the general proof next, let `W = span(w₁, …, w_k)`, the set of linear combinations of the chosen orthonormal directions. Its orthogonal projector is `P_W = Σ_(j=1)^k w_j w_jᵀ`: it keeps each component along those directions. Thus `P_W v_i = Σ_j (v_iᵀw_j) w_j`. Here `W` names a subspace; in the later NumPy snippet `W` instead stores its basis as matrix columns.

## Derive the variance objective in general dimensions

In this sample-variance section assume n>1. For a unit feature direction v,
projected centered scores Cv have zero
mean and sample variance ‖Cv‖²/(n−1)=vᵀSv. The spectral theorem makes
its largest possible value λ₁. For k orthonormal directions w₁,...,w_k,
the retained total variance is Σ_j w_jᵀS w_j.

Expand in a complete covariance eigenbasis v_i. Put
t_i=Σ_j(v_iᵀw_j)²=‖P_W v_i‖², so 0≤t_i≤1 and Σ_i t_i=k. The
objective is Σ_i λ_i t_i. As in 028's low-rank proof, moving weight from a
smaller λ to an unfilled larger λ cannot decrease it. More explicitly,
for 1≤k<d, the weight missing from the first k slots equals the tail weight;
each missing first-slot value is at least λ_k and every tail value is at
most λ_k. Hence Σ_i λ_i t_i≤Σ_(i≤k) λ_i. Choosing w_j=v_j attains it.
This proves the simultaneous k-direction optimum, including tied scales;
it does not identify a unique basis when eigenvalues tie.
For k=0 the retained objective is zero; for k=d the full trace is retained.
The general variational statement allows 0≤k≤d; when k exceeds a thin SVD's
p slots, complete the feature eigenbasis with zero-mode directions as in 028.

For total centered variance T=tr(S)>0, the k-direction **explained variance
ratio** is Σ_(j≤k) λ_j/T, equivalently Σ_(j≤k)σ_j²/Σ_jσ_j².
If T=0 all observations are identical and the ratio is undefined. Reporting
zero or100 percent would invent a meaningful division by zero. The ratio
is a property of this table, chosen feature scale, and objective; it is not
classification accuracy or a percentage of all useful information.

### Step by step: why the top eigenvector is the direction of largest projected variance

The section above proves two things: one direction of largest projected variance is the top eigenvector, and the best `k` perpendicular directions are the top `k` eigenvectors. It then defines the explained variance ratio. This part slows each of them down on the table from the previous part, where `S = [[5, 2], [2, 2]]`, `λ₁ = 6`, `λ₂ = 1`.

#### Idea 1: the projected variance of one direction is `vᵀSv`

**Say it aloud.** `‖Cv‖²/(n − 1) = vᵀSv`.

- Symbol by symbol: "the norm of C v, squared, over n minus one, equals v transpose S v."
- By meaning: "project every centred row on the unit direction v; the sample variance of those n scores is the number v transpose S v."
- `vᵀSv` alone is read "v transpose S v". It is a single number, called a quadratic form in `v`.
- How not to say it: "the variance of v". `v` is a direction, not data. The variance belongs to the scores `Cv`.

**How to think about it.**

1. What kind of object is `Cv`? A vector with `n` entries: one score per row.
2. Why do the scores have mean zero? Their sum is `1ᵀCv = (1ᵀC)v = 0ᵀv = 0`, because each column of `C` sums to zero. So their sample variance is the sum of their squares divided by `n − 1`, with no further centring.
3. What is fixed and what varies? `S` is fixed by the table. The unit vector `v` varies over all directions. In two dimensions a unit vector is `(cos θ, sin θ)` for an angle `θ`, so one number `θ` varies.
4. What is required of `v`? Unit length. Without that constraint `vᵀSv` could be made as large as you like by scaling `v`.
5. What does the lesson assume here? `n > 1`, so the divisor `n − 1` is not zero.

**By hand, every step.** First the identity, then numbers.

1. `‖Cv‖² = (Cv)ᵀ(Cv)`. (The squared length of a vector is its dot product with itself.)
2. `= vᵀCᵀCv`. (Transpose of a product reverses the order.)
3. Divide by `n − 1`: `‖Cv‖²/(n − 1) = vᵀ (CᵀC/(n − 1)) v = vᵀSv`. (Definition of `S`; a scalar can be moved inside.)
4. Numbers, direction `v = (1, 0)` (feature 0 alone): `Sv = (5, 2)`; `vᵀSv = 1·5 + 0·2 = 5`. That is the sample variance of feature 0.
5. Direction `v = (0, 1)`: `Sv = (2, 2)`; `vᵀSv = 2`. The sample variance of feature 1.
6. Direction `v = (1, 1)/√2` (45 degrees): `S(1, 1) = (7, 4)`; `(1, 1)·(7, 4) = 11`; divide by `(√2)² = 2`: `5.5`.
7. Direction `v₁ = (2, 1)/√5`: `S(2, 1) = (12, 6)`; `(2, 1)·(12, 6) = 30`; divide by 5: `6`. This equals `λ₁`.
8. Direction `v₂ = (−1, 2)/√5`: `S(−1, 2) = (−1, 2)`; `(−1, 2)·(−1, 2) = 5`; divide by 5: `1`. This equals `λ₂`.
9. General formula for `v = (cos θ, sin θ)`: `vᵀSv = 5cos²θ + 2·2·cos θ sin θ + 2 sin²θ`. (Multiply out `[c, s]·[[5, 2], [2, 2]]·[c, s]`; the off-diagonal entry 2 appears twice.)
10. Check step 6 with the formula at `θ = 45°`: `cos²θ = sin²θ = cos θ sin θ = 1/2`, so `5/2 + 4/2 + 2/2 = 11/2 = 5.5`. It agrees.

Why can no direction beat `λ₁`? Write any unit `v` in the eigenvector basis: `v = αv₁ + βv₂` with `α² + β² = 1` (possible because `v₁, v₂` are an orthonormal basis; lesson 028's spectral theorem supplies such a basis for every symmetric matrix).

1. `Sv = αSv₁ + βSv₂ = 6αv₁ + 1βv₂`. (Linearity; definition of eigenvector.)
2. `vᵀSv = (αv₁ + βv₂)·(6αv₁ + βv₂) = 6α² + β²`. (The cross terms contain `v₁·v₂ = 0`; `v₁·v₁ = v₂·v₂ = 1`.)
3. `6α² + β² ≤ 6α² + 6β² = 6(α² + β²) = 6`. (Replace the smaller weight 1 by the larger weight 6; `β² ≥ 0`.)
4. Equality needs `β = 0`, so `v = ±v₁`. This is where `λ₁ > λ₂` is used: with a tie, every `v` gives equality.
5. The same argument with the inequality reversed gives `vᵀSv ≥ 1`, with equality at `±v₂`.

**In Python, line by line.** Plain Python and `math`.

<!-- run:071-07 -->
```python
import math

S = [[5.0, 2.0], [2.0, 2.0]]


def projected_variance(theta_degrees):
    t = math.radians(theta_degrees)
    v = (math.cos(t), math.sin(t))
    Sv = (S[0][0] * v[0] + S[0][1] * v[1], S[1][0] * v[0] + S[1][1] * v[1])
    return v[0] * Sv[0] + v[1] * Sv[1]


for theta in range(0, 181, 15):
    value = projected_variance(theta)
    print(f"theta = {theta:3d} degrees   v^T S v = {value:.4f}   {'#' * round(value * 6)}")

best = math.degrees(math.atan2(1, 2))
print(f"angle of (2, 1): {best:.4f} degrees   v^T S v = {projected_variance(best):.4f}")
print(f"angle of (-1, 2): {best + 90:.4f} degrees   v^T S v = {projected_variance(best + 90):.4f}")
grid = [projected_variance(k / 100) for k in range(0, 18000)]
print(f"largest on a 0.01-degree grid: {max(grid):.6f} at {grid.index(max(grid)) / 100} degrees")
print(f"smallest on a 0.01-degree grid: {min(grid):.6f} at {grid.index(min(grid)) / 100} degrees")
```
<!-- out:071-07 -->
```text
theta =   0 degrees   v^T S v = 5.0000   ##############################
theta =  15 degrees   v^T S v = 5.7990   ###################################
theta =  30 degrees   v^T S v = 5.9821   ####################################
theta =  45 degrees   v^T S v = 5.5000   #################################
theta =  60 degrees   v^T S v = 4.4821   ###########################
theta =  75 degrees   v^T S v = 3.2010   ###################
theta =  90 degrees   v^T S v = 2.0000   ############
theta = 105 degrees   v^T S v = 1.2010   #######
theta = 120 degrees   v^T S v = 1.0179   ######
theta = 135 degrees   v^T S v = 1.5000   #########
theta = 150 degrees   v^T S v = 2.5179   ###############
theta = 165 degrees   v^T S v = 3.7990   #######################
theta = 180 degrees   v^T S v = 5.0000   ##############################
angle of (2, 1): 26.5651 degrees   v^T S v = 6.0000
angle of (-1, 2): 116.5651 degrees   v^T S v = 1.0000
largest on a 0.01-degree grid: 6.000000 at 26.57 degrees
smallest on a 0.01-degree grid: 1.000000 at 116.57 degrees
```

- `projected_variance(theta_degrees)` converts the angle to radians (`math.radians`), builds `v = (cos t, sin t)`, multiplies `S` by `v` by hand, and returns the dot product `v · Sv`.
- The first loop prints the value every 15 degrees with a bar of `#` characters, a text picture of the curve.
- `math.atan2(1, 2)` is the angle whose tangent is `1/2`, the angle of the vector `(2, 1)`: 26.5651 degrees. The value there is 6.0000. Ninety degrees later the value is 1.0000.
- The last two lines scan a grid of 18,000 angles and report the largest and smallest values found: 6.000000 and 1.000000, at the grid points nearest to the two eigenvector angles.

**Picture.**

![A smooth curve of projected variance against direction angle from 0 to 180 degrees. It starts at 5 at angle 0, rises to a peak of 6 at 26.57 degrees marked with a triangle, falls through 2 at 90 degrees to a minimum of 1 at 116.57 degrees marked with an inverted triangle, and returns to 5 at 180 degrees. Dashed and dotted horizontal lines mark 6 and 1.](../../figures/071_variance_by_angle.png)

Look first at the triangle at the top: the curve peaks at 26.57 degrees with height 6, the largest eigenvalue. The horizontal axis is the angle of the unit direction; the vertical axis is the sample variance of the rows projected on that direction. The two black dots are the plain features (angles 0 and 90, variances 5 and 2). The inverted triangle is the minimum, height 1, exactly 90 degrees after the maximum. Conclude: PCA's first direction is the top of this curve, and neither original feature is at the top.

#### Idea 2: `k` directions at once, and the weights `t_i`

**Say it aloud.** `t_i = Σ_j (v_iᵀw_j)² = ‖P_W v_i‖²`, with `0 ≤ t_i ≤ 1` and `Σ_i t_i = k`; the objective is `Σ_i λ_i t_i`.

- Symbol by symbol: "t sub i equals the sum over j of the square of v i transpose w j, which equals the squared norm of P sub W applied to v i."
- By meaning: "t i is the share of eigenvector i that lies inside the chosen k-dimensional subspace W. It is between zero (perpendicular to W) and one (inside W)."
- "The objective is the sum over i of lambda i times t i": the retained variance is a weighted sum of eigenvalues, and the chosen subspace only decides the weights.
- How not to say it: "pick the k largest features". The directions `w_j` are combinations of features, not features.

**How to think about it.**

1. What is being chosen? `k` orthonormal directions `w₁, …, w_k` in `d` dimensions.
2. What is the budget? The weights `t_i` are each at most 1 and they add up to exactly `k`. Think of `k` units of weight poured into `d` slots, each slot holding at most 1.
3. What maximises `Σ λ_i t_i` under that budget? Fill the slots with the largest `λ` first: `t₁ = … = t_k = 1`, the rest 0. That gives `λ₁ + … + λ_k`.
4. Which choice of directions gives those weights? `w_j = v_j`.
5. What is not claimed? Uniqueness. If `λ_k = λ_(k+1)`, weight can be moved between those two slots without changing the total.

**By hand, every step.** The proof, restated with every reason. To show: for orthonormal `w₁..w_k`, `Σ_j w_jᵀSw_j ≤ λ₁ + … + λ_k`. May assume: `S` symmetric with orthonormal eigenvectors `v₁..v_d` and eigenvalues `λ₁ ≥ … ≥ λ_d` (spectral theorem, lesson 028), and `1 ≤ k < d`. At `k = 0` the retained sum is zero; at `k = d` every direction is kept and the sum is the full trace.

1. Expand each `w_j` in the eigenbasis: `w_j = Σ_i (v_iᵀw_j) v_i`. (Any vector is the sum of its components along an orthonormal basis.)
2. `w_jᵀSw_j = Σ_i λ_i (v_iᵀw_j)²`. (Same calculation as `6α² + β²` above, with `d` terms.)
3. Sum over `j`: `Σ_j w_jᵀSw_j = Σ_i λ_i Σ_j (v_iᵀw_j)² = Σ_i λ_i t_i`. (Swap the two finite sums; definition of `t_i`.)
4. `t_i ≥ 0`. (A sum of squares.)
5. Expand the squared projection length: `‖P_W v_i‖² = ‖Σ_j (v_iᵀw_j)w_j‖² = Σ_j Σ_l (v_iᵀw_j)(v_iᵀw_l)(w_jᵀw_l) = Σ_j (v_iᵀw_j)² = t_i`. Orthonormality removes all terms with `j ≠ l` and makes each remaining `w_jᵀw_j` equal 1. Pythagoras gives `1 = ‖v_i‖² = ‖P_W v_i‖² + ‖v_i − P_W v_i‖² ≥ t_i`. Thus `t_i ≤ 1`. (Lesson 027.)
6. `Σ_i t_i = Σ_j Σ_i (v_iᵀw_j)² = Σ_j ‖w_j‖² = k`. (Swap sums; the squared components of `w_j` in an orthonormal basis add to its squared length, which is 1.)
7. The weight missing from the first `k` slots is `Σ_(i≤k) (1 − t_i) = k − Σ_(i≤k) t_i = Σ_(i>k) t_i`. (Step 6.) Call this amount `m`.
8. `Σ_(i≤k) λ_i − Σ_i λ_i t_i = Σ_(i≤k) λ_i(1 − t_i) − Σ_(i>k) λ_i t_i`. (Split the second sum at `k`.)
9. `≥ λ_k Σ_(i≤k)(1 − t_i) − λ_k Σ_(i>k) t_i`. (For `i ≤ k`, `λ_i ≥ λ_k` and `1 − t_i ≥ 0`; for `i > k`, `λ_i ≤ λ_k` and `t_i ≥ 0`. This is where the ordering of the eigenvalues is used.)
10. `= λ_k m − λ_k m = 0`. (Step 7.) So `Σ_i λ_i t_i ≤ Σ_(i≤k) λ_i`.
11. Equality: choose `w_j = v_j`. Then `t_i = 1` for `i ≤ k` and 0 otherwise.

Small numbers: `d = 3`, eigenvalues `5, 3, 1`, `k = 2`. The best total is `5 + 3 = 8`. A subspace with weights `t = (1, 0.5, 0.5)` gives `5 + 1.5 + 0.5 = 7`. A subspace with weights `t = (0, 1, 1)` gives `0 + 3 + 1 = 4`, the worst.

**In Python, line by line.** NumPy.

<!-- run:071-08 -->
```python
import numpy as np

lam = np.array([5.0, 3.0, 1.0])          # eigenvalues of S = diag(5, 3, 1); eigenvectors are e1, e2, e3
S = np.diag(lam)
k = 2
rng = np.random.default_rng(0)

print("best possible with k = 2:", lam[:k].sum())
for trial in range(4):
    A = rng.standard_normal((3, k))
    W, _ = np.linalg.qr(A)               # columns of W: k orthonormal directions
    t = (W**2).sum(axis=1)               # t_i = sum_j (e_i . w_j)^2
    objective = np.trace(W.T @ S @ W)    # sum_j w_j^T S w_j
    print(f"trial {trial}: t = {np.round(t, 4)}  sum t = {t.sum():.4f}"
          f"  sum lambda_i t_i = {(lam * t).sum():.4f}  trace form = {objective:.4f}")

W_best = np.eye(3)[:, :k]
t_best = (W_best**2).sum(axis=1)
print("w_j = e_j: t =", t_best, " objective =", (lam * t_best).sum())
```
<!-- out:071-08 -->
```text
best possible with k = 2: 8.0
trial 0: t = [0.1097 0.9931 0.8972]  sum t = 2.0000  sum lambda_i t_i = 4.4250  trace form = 4.4250
trial 1: t = [0.674  0.7977 0.5283]  sum t = 2.0000  sum lambda_i t_i = 6.2913  trace form = 6.2913
trial 2: t = [1.     0.8433 0.1567]  sum t = 2.0000  sum lambda_i t_i = 7.6866  trace form = 7.6866
trial 3: t = [0.6142 0.6367 0.7491]  sum t = 2.0000  sum lambda_i t_i = 5.7300  trace form = 5.7300
w_j = e_j: t = [1. 1. 0.]  objective = 8.0
```

- `S = np.diag(lam)` is the diagonal matrix with entries 5, 3, 1. Its eigenvectors are the coordinate axes `e₁, e₂, e₃`, which keeps the example readable.
- `rng = np.random.default_rng(0)` creates a random generator with the fixed seed 0, so the output is the same every run.
- `A = rng.standard_normal((3, k))` is a 3 by 2 table of random numbers. `W, _ = np.linalg.qr(A)` replaces its columns by an orthonormal pair spanning the same plane (lesson 027's QR factorisation); `_` discards the second result.
- `t = (W**2).sum(axis=1)` squares every entry of `W` and adds along each row. Row `i` of `W` holds `e_i · w_j` for each `j`, so this is `t_i`.
- `np.trace(W.T @ S @ W)` is `Σ_j w_jᵀSw_j`, the retained variance computed directly. The two columns of numbers agree in every trial, and none exceeds 8.
- The last two lines use `w_j = e_j`: `t = [1, 1, 0]` and the total is 8.0.

#### Idea 3: the explained variance ratio

**Say it aloud.** `Σ_(j≤k) λ_j / T` with `T = tr(S)`.

- Symbol by symbol: "the sum over j up to k of lambda j, divided by T, where T is the trace of S."
- By meaning: "the share of the table's total sample variance that lies along the first k principal directions."
- How not to say it: "PCA explains 86 percent of the data". It is 86 percent of the summed squared centred length of this table, at this feature scaling. It is not 86 percent of the information, of the labels, or of anything about new rows.

**How to think about it.**

1. What kind of object? A number between 0 and 1, with no unit (squared units divided by the same squared units).
2. Why is the divisor irrelevant? `λ_j = σ_j²/(n − 1)` for every `j`, so the factor `1/(n − 1)` cancels in the ratio: `Σ_(j≤k) σ_j² / Σ_j σ_j²`.
3. What would break it? `T = 0`: every row equals the mean, the ratio is `0/0`, and it is undefined. Report "undefined", not 0 and not 100 percent.
4. What is the trace doing? `tr(S)` is the sum of the diagonal, the sum of the feature variances, `5 + 2 = 7` here. It also equals the sum of the eigenvalues, `6 + 1 = 7`.

**By hand, every step.**

1. `T = tr(S) = 5 + 2 = 7`. (Sum of the diagonal.)
2. `k = 1`: `λ₁/T = 6/7 ≈ 0.857143`.
3. Same ratio from singular values: `σ₁²/(σ₁² + σ₂²) = 24/28 = 6/7`. (Divide numerator and denominator by 4.)
4. `k = 2`: `(6 + 1)/7 = 1`. `k = 0`: `0/7 = 0`.
5. Check: `6/7 + 1/7 = 1`; the kept and discarded shares add to one.

**In Python, line by line.**

<!-- run:071-09 -->
```python
import numpy as np


def explained_ratio(singular_values, k):
    """Share of total squared centred variation kept by the first k directions."""
    s = np.asarray(singular_values, dtype=float)
    if not np.isfinite(s).all():
        raise ValueError("singular values must be finite")
    with np.errstate(over="ignore", invalid="ignore"):
        s2 = s ** 2
        total = s2.sum()
    if not np.isfinite(total):
        raise ValueError("total squared variation is not finite")
    if total == 0.0:
        if np.any(s != 0.0):
            raise ValueError("squared variation underflowed to zero")
        raise ValueError("total variance is zero: the ratio is undefined")
    return s2[:k].sum() / total


s = np.array([24.0**0.5, 2.0])
for k in range(0, 3):
    print(f"k = {k}: ratio = {explained_ratio(s, k):.6f}")
print("exact value for k = 1: 24/28 = 6/7 =", round(6 / 7, 6))

constant = np.array([[2.0, 5.0], [2.0, 5.0], [2.0, 5.0]])
C = constant - constant.mean(axis=0)
s0 = np.linalg.svd(C, compute_uv=False)
print("singular values of a constant table:", s0)
with np.errstate(invalid="ignore"):
    careless = (s0[:1] ** 2).sum() / (s0**2).sum()
print("careless division gives:", careless)
try:
    explained_ratio(s0, 1)
except ValueError as e:
    print(type(e).__name__ + ":", e)
```
<!-- out:071-09 -->
```text
k = 0: ratio = 0.000000
k = 1: ratio = 0.857143
k = 2: ratio = 1.000000
exact value for k = 1: 24/28 = 6/7 = 0.857143
singular values of a constant table: [0. 0.]
careless division gives: nan
ValueError: total variance is zero: the ratio is undefined
```

- `explained_ratio` checks that the singular values and their squared sum are finite before dividing. It distinguishes an all-zero spectrum from nonzero values whose squares underflowed to zero. An all-zero spectrum has an undefined ratio. The range checks reject arithmetic this direct squaring route cannot represent (Sources, items 16–17).
- `s2[:k].sum()` adds the first `k` squared singular values; for `k = 0` the slice is empty and the sum is 0.0.
- The loop prints the ratio for `k = 0, 1, 2`.
- `constant` is a table whose three rows are equal. Its centred table is all zeros, so both singular values are 0.
- `np.errstate(invalid="ignore")` silences NumPy's warning for the next line only, so the careless division `0.0/0.0` can be shown: it returns `nan` ("not a number").
- The `try` block calls the careful function on the same input and prints the exception's type and message.

**Common mistake.** Computing the ratio without checking `T`. The careless line above printed `nan` and the program continued. A `nan` then spreads through later arithmetic and can appear in a table as an empty cell or as 0 after a careless format. How to notice: test `total == 0` before dividing. Repair: return "undefined" (the function raises `ValueError`) and decide in the caller what to report.

**Why a researcher cares.** Papers on model internals report "the top k principal components explain p percent of the variance" of some set of activations. Before you repeat such a number, ask which rows were used, whether they were centred, and what a baseline gives. Ethayarajh (2019, source 7) defines a "maximum explainable variance" as `σ₁²/Σσ_i²` for the matrix of a word's contextual vectors and then subtracts a baseline computed on randomly sampled word vectors, because in those models "even for a random assortment of words, the principal component would be able to explain a large proportion of the variance". The ratio is a property of one table, one scaling and one objective, as the section above says. The main tutorial makes the same warning for a label: [classical ML foundations, item 23](../../../tutorial/00_classical_ml_foundations.md#pca) states "Retaining large input variation need not retain label information."

For a single held-out observation below, `x` and its fitted mean `μ̂` are column vectors in `ℝ^d`. The row score is `(x − μ̂)ᵀV_k`; transposing it gives the column score `z = V_kᵀ(x − μ̂)`. The transpose moves `V_k` to the left because transposing a product reverses its order. These are the same scores in two orientations. Table formulas such as `Z = CV_k` still store observations as rows.

## A worked training and held-out transform

Use the four training rows(2,2),(−2,−2),(1,−1),(−1,1). Their mean is zero,
CᵀC=[[10,6],[6,10]], singular scales4 and 2, and covariance eigenvalues
16/3 and 4/3 with the sample divisor. Let v₁=(1,1)/√2. The training scores
are(2√2,−2√2,0,0), retained ratio 4/5, and centered rank-one reconstruction
leaves the first two rows while replacing the last two by zero.

For a held-out point x=(3,1), frozen score z=v₁ᵀ(x−μ̂)=2√2 and reconstructed
point μ̂+v₁z=(2,2). Its discarded vector is(1,−1), with squared length2.
The training direction and mean are unchanged. Negating v₁ negates z but
leaves the reconstruction unchanged. This is the correct sign-invariant
comparison for an implementation; direct equality of eigenvector entries
would reject an equally valid sign choice.

With nonzero training mean μ̂=(10,−2), a held-out point(13,−1) has the
same centered displacement(3,1), score2√2, and reconstruction(12,0).
Subtracting a fresh mean computed from that one held-out point would make
its centered displacement zero, replacing the frozen transform by a new
fit and discarding its actual location relative to training data.

### Step by step: the four-row example, a held-out row, and the first look at leakage

The section above gives the answers for a four-row table in one paragraph and then transforms a held-out point. This part derives each number, then repeats the held-out step on the five-row table, then commits the classic error on purpose.

**Two words.** **Training rows** are the rows used to compute the fitted state (the mean and the directions). A **held-out row** is a row that was kept away from fitting, so that it can stand in for data the fitted transform has never seen.

#### Idea 1: derive the four-row example

**Say it aloud.** The rows are `(2, 2), (−2, −2), (1, −1), (−1, 1)`. "C transpose C equals the matrix with rows ten, six and six, ten." "Singular scales four and two." "Sample covariance eigenvalues sixteen thirds and four thirds."

- By meaning: the squared lengths along the two principal directions total 16 and 4; dividing by `n − 1 = 3` turns them into variances.
- The original says "singular scales". That is the lesson's phrase for singular values. Say "singular values four and two".

**How to think about it.**

1. Is the table already centred? Check the column sums before anything else.
2. Which numbers are sums of squares (16, 4), which are their square roots (4, 2), and which are variances (16/3, 4/3)? Keep the three apart.
3. What is the retained ratio? A ratio of sums of squares, `16/20`.

**By hand, every step.**

1. Column 0 sum: `2 + (−2) + 1 + (−1) = 0`. Column 1 sum: `2 + (−2) + (−1) + 1 = 0`. The mean is `(0, 0)`, so `C = X`. (Definition of the mean.)
2. Entry `(0, 0)` of `CᵀC`: `2² + (−2)² + 1² + (−1)² = 4 + 4 + 1 + 1 = 10`.
3. Entry `(0, 1)`: `(2)(2) + (−2)(−2) + (1)(−1) + (−1)(1) = 4 + 4 − 1 − 1 = 6`.
4. Entry `(1, 1)`: `4 + 4 + 1 + 1 = 10`. So `CᵀC = [[10, 6], [6, 10]]`.
5. Characteristic equation: trace `20`, determinant `10·10 − 6·6 = 64`, so `t² − 20t + 64 = 0`.
6. Discriminant: `400 − 256 = 144`, square root `12`. Roots: `(20 + 12)/2 = 16` and `(20 − 12)/2 = 4`.
7. Singular values: `√16 = 4` and `√4 = 2`. (Idea 4 of the previous part: eigenvalues of `CᵀC` are squared singular values.)
8. Sample covariance eigenvalues: `16/3` and `4/3`. (Divide by `n − 1 = 3`.)
9. Eigenvector for 16: `CᵀC − 16I = [[−6, 6], [6, −6]]`, first row `−6x + 6y = 0`, so `x = y`. Unit vector `v₁ = (1, 1)/√2`.
10. Scores `c · v₁ = (c₀ + c₁)/√2`: `(2 + 2)/√2 = 4/√2 = 2√2`; `−4/√2 = −2√2`; `(1 − 1)/√2 = 0`; `(−1 + 1)/√2 = 0`. (`4/√2 = 4√2/2 = 2√2`: multiply numerator and denominator by `√2`.)
11. Sum of squared scores: `8 + 8 + 0 + 0 = 16`. It equals the top eigenvalue of `CᵀC`.
12. Retained ratio: `16/(16 + 4) = 16/20 = 4/5`.
13. Rank-one reconstruction, score times `v₁`: row 0, `2√2·(1, 1)/√2 = (2, 2)`, unchanged. Row 1, `(−2, −2)`, unchanged. Rows 2 and 3 have score 0 and are replaced by `(0, 0)`.
14. Check: the discarded squared length is `‖(1, −1)‖² + ‖(−1, 1)‖² = 2 + 2 = 4 = σ₂²`.

#### Idea 2: transform a held-out row with the stored state

**Say it aloud.** `z = v₁ᵀ(x − μ̂)` and `x̂ = μ̂ + v₁z`.

- Symbol by symbol: "z equals v one transpose times the quantity x minus mu hat"; "x hat equals mu hat plus v one times z."
- By meaning: "subtract the training mean from the new row, take its coordinate along the training direction; to reconstruct, go that far along the training direction from the training mean."
- How not to say it: "centre the held-out row". That sentence does not say with which mean, and the wrong reading (its own mean) is the bug shown below. Say "subtract the training mean".

**How to think about it.**

1. Which quantities come from the training rows? `μ̂` and `v₁`. They are stored numbers now. They do not change when a new row arrives.
2. Which quantity comes from the held-out row? Only `x`.
3. What does the answer mean? `z` locates the new row in the training coordinate system. The residual `x − x̂` is the part of the new row that the training direction cannot express.
4. What changes if `v₁` is negated? `z` changes sign; `v₁z` does not, since both factors change sign.

**By hand, every step.** Held-out `x = (3, 1)`, stored `μ̂ = (0, 0)`, stored `v₁ = (1, 1)/√2`.

1. Subtract the training mean: `(3 − 0, 1 − 0) = (3, 1)`.
2. Score: `(3 + 1)/√2 = 4/√2 = 2√2`.
3. Reconstruct: `(0, 0) + 2√2·(1, 1)/√2 = (2, 2)`. (`2√2/√2 = 2`.)
4. Discarded vector: `(3, 1) − (2, 2) = (1, −1)`. Squared length `1 + 1 = 2`.
5. Check: the discarded vector is perpendicular to `v₁`: `1·1 + (−1)·1 = 0`.
6. Negate the direction: `v₁' = (−1, −1)/√2`. Score: `(−3 − 1)/√2 = −2√2`. Reconstruction: `(−2√2)(−1, −1)/√2 = (2, 2)`. The same point.

Now the version with a nonzero training mean, `μ̂ = (10, −2)`, and held-out `x = (13, −1)`:

7. Subtract the training mean: `(13 − 10, −1 − (−2)) = (3, 1)`. The same centred displacement as before.
8. Score `2√2`; centred reconstruction `(2, 2)`; restore the training mean: `(10 + 2, −2 + 2) = (12, 0)`.
9. Discarded vector `(13, −1) − (12, 0) = (1, −1)`, squared length 2.

On the five-row table (`μ̂ = (4, 3)`, `v₁ = (2, 1)/√5`), with held-out `x = (5, 6)`:

10. Subtract the training mean: `(5 − 4, 6 − 3) = (1, 3)`.
11. Score: `(2·1 + 3)/√5 = 5/√5 = √5 ≈ 2.236`.
12. Centred reconstruction: `√5·(2, 1)/√5 = (2, 1)`. Restore the mean: `(6, 4)`.
13. Discarded vector: `(5, 6) − (6, 4) = (−1, 2)`. Squared length `1 + 4 = 5`.
14. Check: `(−1, 2)` is the second principal direction's line, perpendicular to `(2, 1)`.

**In Python, line by line.** Plain Python with fractions; `√2` is kept out of the arithmetic by using the projector.

<!-- run:071-10 -->
```python
from fractions import Fraction as F

rows = [[F(2), F(2)], [F(-2), F(-2)], [F(1), F(-1)], [F(-1), F(1)]]
n = len(rows)
mu = [sum(r[j] for r in rows) / n for j in range(2)]
C = [[r[j] - mu[j] for j in range(2)] for r in rows]
G = [[sum(c[j] * c[k] for c in C) for k in range(2)] for j in range(2)]
print("mean =", [str(m) for m in mu], "  C^T C =", [[str(g) for g in row] for row in G])

trace, det = G[0][0] + G[1][1], G[0][0] * G[1][1] - G[0][1] * G[1][0]
print("eigenvalues of C^T C solve t^2 -", trace, "t +", det, "= 0  ->  16 and 4:",
      16 * 16 - trace * 16 + det == 0, 4 * 4 - trace * 4 + det == 0)
print("sample covariance eigenvalues:", F(16, n - 1), "and", F(4, n - 1))

P = [[F(1, 2), F(1, 2)], [F(1, 2), F(1, 2)]]        # v1 v1^T for v1 = (1, 1)/sqrt(2)


def frozen(x, mean):
    """Score (times sqrt(2)), reconstruction and squared residual of x, using the stored mean and P."""
    c = [x[j] - mean[j] for j in range(2)]
    score_times_root2 = c[0] + c[1]
    recon = [mean[j] + P[j][0] * c[0] + P[j][1] * c[1] for j in range(2)]
    resid2 = sum((x[j] - recon[j]) ** 2 for j in range(2))
    return score_times_root2, recon, resid2


for name, x, mean in [("held-out (3, 1), training mean (0, 0)", [F(3), F(1)], mu),
                      ("held-out (13, -1), training mean (10, -2)", [F(13), F(-1)], [F(10), F(-2)])]:
    t, recon, resid2 = frozen(x, mean)
    print(f"{name}: score = {t}/sqrt(2), reconstruction = {[str(v) for v in recon]}, squared residual = {resid2}")

x = [F(13), F(-1)]
t, recon, resid2 = frozen(x, x)                       # the bug: the held-out point is its own mean
print(f"re-centred on itself: score = {t}/sqrt(2), reconstruction = {[str(v) for v in recon]}, squared residual = {resid2}")
```
<!-- out:071-10 -->
```text
mean = ['0', '0']   C^T C = [['10', '6'], ['6', '10']]
eigenvalues of C^T C solve t^2 - 20 t + 64 = 0  ->  16 and 4: True True
sample covariance eigenvalues: 16/3 and 4/3
held-out (3, 1), training mean (0, 0): score = 4/sqrt(2), reconstruction = ['2', '2'], squared residual = 2
held-out (13, -1), training mean (10, -2): score = 4/sqrt(2), reconstruction = ['12', '0'], squared residual = 2
re-centred on itself: score = 0/sqrt(2), reconstruction = ['13', '-1'], squared residual = 0
```

- The first block recomputes the mean and `CᵀC` of the four rows and checks that 16 and 4 solve `t² − 20t + 64 = 0` by substituting them.
- `P = [[F(1, 2), F(1, 2)], [F(1, 2), F(1, 2)]]` is `v₁v₁ᵀ` for `v₁ = (1, 1)/√2`: each entry is `(1/√2)(1/√2) = 1/2`.
- `frozen(x, mean)` takes a row and a stored mean. `c` is the row minus the stored mean. `score_times_root2 = c[0] + c[1]` is the score multiplied by `√2`. `recon` is the stored mean plus `P` applied to `c`. `resid2` is the squared length of what is left.
- The loop runs the two held-out cases of the original text. Both print score `4/sqrt(2)`, which is `2√2`, and squared residual 2.
- The last call passes the held-out row as its own mean. That is the bug of the next idea.

#### Idea 3: the bug, committed on purpose

**Common mistake.** Re-centring the held-out data with its own mean. With one held-out row the mean of the held-out data is the row itself. The last line of the output above shows the result: centred displacement zero, score `0/sqrt(2)`, reconstruction equal to the row, squared residual 0. The transform now reports "perfect reconstruction" for any single row whatever. How to notice: the reported error is exactly zero, and it stays zero if you replace the held-out row by any other row. Repair: subtract the stored training mean.

**Common mistake.** Fitting on training and held-out rows together, then reporting the held-out error. This is called **leakage**: information from the held-out row has leaked into the fitted state.

The small helpers in the leakage and scale experiments assume the displayed nonempty finite tables and representable arithmetic. They isolate those experiments. `FrozenPCA` and Problem 5 below add explicit input and arithmetic refusals.

In this snippet, `Vk` stores the directions as rows: `Vk = Vt[:k]` represents the mathematical `V_kᵀ`, with shape `(k, d)`. Thus `C @ Vk.T @ Vk` is `C V_k V_kᵀ`, with the same projector as before.

<!-- run:071-11 -->
```python
import numpy as np


def fix_sign(v):
    """Choose one whole-vector sign for printing; keep relative coordinate signs."""
    return v if v[np.argmax(np.abs(v))] > 0 else -v

train = np.array([[1, 1], [3, 3], [4, 3], [5, 5], [7, 3]], dtype=float)
held_out = np.array([[5, 6]], dtype=float)


def fit(X, k):
    """Return the stored state of a PCA fit: the mean and the first k directions (as rows)."""
    mu = X.mean(axis=0)
    _, _, Vt = np.linalg.svd(X - mu, full_matrices=False)
    return mu, Vt[:k]


def squared_error(X, mu, Vk):
    """Squared reconstruction error of each row of X under the stored (mu, Vk)."""
    C = X - mu
    recon = C @ Vk.T @ Vk
    return ((C - recon) ** 2).sum(axis=1)


mu_a, V_a = fit(train, k=1)                                  # correct: training rows only
mu_b, V_b = fit(np.vstack([train, held_out]), k=1)           # the bug: the held-out row helped to fit

print("fit on training rows only:  mean", mu_a, " direction", np.round(fix_sign(V_a[0]), 4))
print("fit on all six rows (bug):  mean", np.round(mu_b, 4), " direction", np.round(fix_sign(V_b[0]), 4))
print("held-out squared error, frozen training fit:", round(float(squared_error(held_out, mu_a, V_a)[0]), 4))
print("held-out squared error, leaked fit:         ", round(float(squared_error(held_out, mu_b, V_b)[0]), 4))
```
<!-- out:071-11 -->
```text
fit on training rows only:  mean [4. 3.]  direction [0.8944 0.4472]
fit on all six rows (bug):  mean [4.1667 3.5   ]  direction [0.7894 0.6139]
held-out squared error, frozen training fit: 5.0
held-out squared error, leaked fit:          2.1368
```

- `fit(X, k)` returns the stored state: the column means and the first `k` rows of `Vt`.
- `squared_error(X, mu, Vk)` centres with the stored mean, projects with the stored directions (`C @ Vk.T @ Vk` is `C P_k`), and returns each row's squared residual length.
- `mu_a, V_a = fit(train, k=1)` is the correct fit. `np.vstack([train, held_out])` stacks the six rows into one table; fitting on it is the bug.
- The honest number is `5.0`, the value found by hand in step 13. The leaked number is `2.1368`.

The held-out row did two things to the leaked fit. It pulled the mean from `(4, 3)` to `(4.1667, 3.5)`, toward itself. It turned the direction from `(0.8944, 0.4472)` to `(0.7894, 0.6139)`, toward itself. Both moves shorten its own residual. The number `2.1368` is therefore not a measurement of how well a transform fitted elsewhere describes a new row. It is a measurement on a row that helped choose the transform.

**Picture.**

![Left panel: five blue training points and a red diamond at the held-out row (5,6). A solid green line through the training mean and a dashed purple line through the six-row mean; dotted segments from the diamond to each line are labelled squared error 5.00 (frozen) and 2.14 (leaked). Right panel: three box plots of mean squared reconstruction error over 200 noise tables: training rows 8.42, held-out rows with leaked fit 9.44, held-out rows with frozen fit 15.36, with a dashed line at 15.](../../figures/071_leakage.png)

**Moving picture.** [Fit on training rows, then freeze](../../viz/pages/071_fit_on_train_then_freeze.html) The four-row example projects (3, 1) to (2, 2); the five-row example shows why including (5, 6) in the fit changes its coordinate and residual. A separate four-outcome population shows the angle cone from a supplied covariance budget and a known eigengap. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, a training-table choice, a leakage switch, and sliders for the covariance budget and the population spread, 2 questions to answer before you look, and a Python program that prints the same numbers. First compute the frozen score of (3, 1) and the sine bound for g = 3 and δ = 1.

Look first at the left panel. The red diamond is the held-out row. The solid line is the frozen fit from the five training rows; the dashed line is the leaked fit from all six rows. The two stars are the two fitted means. The dotted segment from the diamond to each line is the held-out residual: the dashed line has turned toward the diamond, so its dotted segment is shorter (squared length 2.14 against 5.00). The right panel belongs to the next part. Conclude from the left panel: the held-out number changed because the held-out row took part in the fit, and it changed in the flattering direction.

**Why a researcher cares.** Every probe, every PCA plot of activations and every normalisation step has fitted state. The main tutorial's probe in [code/13_interpretability.py](../../../code/13_interpretability.py), line 228, computes `mu, sd = X[:ntr].mean(0), X[:ntr].std(0) + 1e-6` from the training rows only (`ntr` is the number of training rows) and applies those stored numbers to all rows on line 229. [Chapter 20, section 20.7](../../../tutorial/20_inside_a_trained_transformer.md) reports that probe's accuracy on the 30 percent of examples held out. Chapter 20 itself uses the logit lens, ablation and linear probes; it does not run PCA or an SVD on activations. If the mean and standard deviation on line 228 were computed from all rows, the held-out accuracy would rest on statistics that include the held-out rows, which is the error produced above.

## Save the fitting state and the scale choice

A PCA model must retain fitted mean, optional feature scales, selected
orthonormal components, axis ordering, and the variance/divisor convention.
Transform later rows using that stored state. Fit the mean/directions on
training data; evaluate downstream procedures on separately declared data.
Recomputing a mean or scaling from evaluation data changes the operation
and may leak information into a selection pipeline.

Standardizing a feature means dividing its centered coordinate by a
declared positive scale. It changes the PCA objective: raw large-unit
features no longer dominate solely because of their units. A zero fitted
variance cannot supply a positive standard deviation; declare a policy such
as dropping that feature or retaining it with a supplied fixed scale.
Silently dividing by zero is not a policy. Reconstruction must undo the
same scaling before restoring the mean. Orthogonality in standardized
coordinates is not generally orthogonality in the original coordinates.

Direct SVD of C avoids explicitly forming CᵀC, whose condition number
squares on its nonzero full-rank subspace. It does not make tiny scales,
rounded centering, or estimator uncertainty disappear. A general program
should reject nonfinite input/intermediate/output values, preserve caller
storage, handle zero/tied/rectangular modes, and report reconstruction and
orthogonality as separate metrics. Numerical SVD070 supplies its own
stopping/range contract; fitting PCA does not broaden that guarantee.

### Step by step: fit once, freeze, and state the scale

The section above makes three points: a PCA model is stored state that later rows reuse; standardizing changes the question PCA answers; and the SVD of `C` is numerically safer than forming `CᵀC`. This part does each one with numbers.

#### Idea 1: what "frozen" means, and how large the leakage error can be

**Say it aloud.** "Fit on the training rows. Store the mean, the scales, the directions, the order of the features and the divisor. Transform every later row with the stored numbers."

- `z = V_kᵀ(x − μ̂_train)`: "z equals V sub k transpose times the quantity x minus mu hat train." By meaning: "the coordinates of the new row in the coordinate system that the training rows defined."
- How not to say it: "run PCA on the test set". That sentence describes a new fit, which defines a new coordinate system.

**How to think about it.**

1. What is the transform, as an object? A function from a row to `k` numbers. Its parameters are `μ̂` (and the scales) and `V_k`. Once fitted it is a fixed function.
2. Who is allowed to set the parameters? Only the training rows. The scikit-learn documentation states the rule as "never call `fit` on the test data" (source 4).
3. Why does it matter? Any number computed on held-out rows is meant to estimate what happens on rows the procedure has never seen. If the held-out rows helped set the parameters, they are no longer such rows.
4. When is the damage large? When the fit is flexible relative to the amount of data: many features, few rows, several kept directions. The experiment below uses 20 features and 40 rows.
5. What would break the rule silently? A helper that computes a mean or a standard deviation inside the transform step. Nothing fails; the numbers are wrong.

**By hand, every step.** The tiny case gave frozen squared error 5 and leaked error 2.1368. Count the freedom in the fit, but distinguish a coordinate system from the reconstruction it defines. This count alone does not predict the size of leakage bias.

1. A stored mean in `d` dimensions has `d` numbers: 20 when `d = 20`.
2. An ordered orthonormal basis of `k` directions has `dk − k(k + 1)/2` continuous parameters. There are `dk` entries; the `k` unit-length conditions and `k(k − 1)/2` pairwise perpendicularity conditions remove `k(k + 1)/2` degrees of freedom.
3. With `d = 20`, `k = 5`, the basis count is `100 − 15 = 85`. Together with the mean that is 105 parameters of the stored coordinate system.
4. Reconstruction uses `P = V_k V_kᵀ`. Replace the basis by `V_k Q`, where `Q` is a `k`-by-`k` orthogonal matrix. Then `(V_k Q)(V_k Q)ᵀ = V_k QQᵀV_kᵀ = P`. Scores rotate, but reconstructed rows and their errors stay the same.
5. Those internal basis rotations have `k(k − 1)/2` continuous parameters: use step 2 with `d = k`. Subtract them to count subspace choices: `dk − k(k + 1)/2 − k(k − 1)/2 = k(d − k)`. Here that is `5·15 = 75`, not 85.
6. Even the full mean is unnecessary for reconstruction alone: `x̂ = Px + (I − P)μ̂`. Only its `d − k` perpendicular coordinates matter. The affine reconstruction therefore has `k(d − k) + (d − k) = 90` parameters here. Scores still need the full stored mean.
7. Check the direction count in `d = 2`, `k = 1`: both basis and line need one angle, since there is no continuous internal rotation of a one-dimensional line. The counts describe freedom to fit data; the experiment below measures its effect on held-out error.

**In Python, line by line.** NumPy. The data are isotropic noise: no population subspace captures more variance than another of the same dimension. Leakage can create an apparent extra gain.

In this snippet, `Vk` stores the directions as rows: `Vk = Vt[:k]` represents the mathematical `V_kᵀ`, with shape `(k, d)`. Thus `C @ Vk.T @ Vk` is `C V_k V_kᵀ`, with the same projector as before.

<!-- run:071-12 -->
```python
import numpy as np


def fit(X, k):
    mu = X.mean(axis=0)
    _, _, Vt = np.linalg.svd(X - mu, full_matrices=False)
    return mu, Vt[:k]


def mean_squared_error(X, mu, Vk):
    C = X - mu
    return float(((C - C @ Vk.T @ Vk) ** 2).sum(axis=1).mean())


n_train, n_test, d, k = 30, 10, 20, 5
honest, leaked, on_train = [], [], []
for seed in range(200):
    rng = np.random.default_rng(seed)
    data = rng.standard_normal((n_train + n_test, d))        # pure noise: no structure to find
    train, test = data[:n_train], data[n_train:]
    mu_a, V_a = fit(train, k)
    mu_b, V_b = fit(data, k)                                 # the bug
    honest.append(mean_squared_error(test, mu_a, V_a))
    leaked.append(mean_squared_error(test, mu_b, V_b))
    on_train.append(mean_squared_error(train, mu_a, V_a))

honest, leaked, on_train = map(np.array, (honest, leaked, on_train))
print(f"error with no PCA structure at all would be about d - k = {d - k} per row (plus the mean's error)")
print(f"training rows, training fit:       mean {on_train.mean():.3f}")
print(f"held-out rows, frozen training fit: mean {honest.mean():.3f}")
print(f"held-out rows, leaked fit:          mean {leaked.mean():.3f}")
print(f"leaked is lower than honest in {int((leaked < honest).sum())} of {len(honest)} seeds")
print(f"mean difference honest - leaked: {(honest - leaked).mean():.3f}")
```
<!-- out:071-12 -->
```text
error with no PCA structure at all would be about d - k = 15 per row (plus the mean's error)
training rows, training fit:       mean 8.418
held-out rows, frozen training fit: mean 15.362
held-out rows, leaked fit:          mean 9.440
leaked is lower than honest in 200 of 200 seeds
mean difference honest - leaked: 5.922
```

- `fit` and `mean_squared_error` are the functions of the previous part; the second returns the mean over rows.
- The loop runs 200 seeds. `rng.standard_normal((n_train + n_test, d))` draws a 40 by 20 table of independent standard normal numbers. `train` is the first 30 rows and `test` the last 10.
- `fit(train, k)` is the correct fit; `fit(data, k)` uses all 40 rows, which is the bug.
- Three errors are recorded per seed: held-out rows under the frozen fit, held-out rows under the leaked fit, and training rows under the training fit.
- `map(np.array, (...))` converts the three lists to arrays so that `.mean()` and comparisons work.

Read the output. For isotropic noise with covariance `I_d`, every fixed `k`-dimensional subspace leaves expected squared residual `d − k = 15` when the true mean is used. The frozen fit reports 15.362 on held-out rows. Its expectation is slightly above 15 because the fitted mean is noisy; no direction has an advantage over another under this population. The leaked fit reports 9.440 on the same rows, close to the training-row figure of 8.418. The leaked number is lower in 200 of 200 seeds, by 5.922 on average. It falsely suggests that these five fitted directions will capture more than the five units of population variance that any five-dimensional subspace captures.

Here is the exact expectation behind the comparison. Condition on a training fit with projector `P` and mean `μ̂`. An independent held-out row `x` has mean zero and covariance `I_d`. Expanding the square gives `E‖(I − P)(x − μ̂)‖² = d − k + ‖(I − P)μ̂‖²`: the cross term has expectation zero, and each of the `d − k` discarded unit directions has variance 1. For this independent standard normal training table, the fitted mean is independent of the centred table. Here is the density argument that this claim needs; it is specific to this normal model.

1. A standard normal number has density `φ(t) = exp(−t²/2)/√(2π)`, mean zero and variance one (Sources, item 19). A density gives probabilities by integration, as in lesson 057. A **joint density** does this for all coordinates together, by integrating over a region of their joint space.
2. Write the training table as `T`, with `n = n_train` rows. Independence of its entries gives joint density `∏_(i,j) φ(T_ij) = (2π)^(−nd/2) exp(−‖T‖_F²/2)`. The product sign means multiply one factor for each entry. It depends only on the sum of squared entries.
3. Choose a fixed orthogonal observation-space matrix `Q` whose first row is `1ᵀ/√n`, and set `H = QT`. Orthogonality preserves squared length in every column, so `‖H‖_F² = ‖T‖_F²`. It also preserves volume: `|det Q| = 1`. Thus changing coordinates adds no volume factor to this density.
4. The density in the new coordinates is therefore `(2π)^(−nd/2) exp(−Σ_(i,j) H_ij²/2) = ∏_(i,j) φ(H_ij)`. It factors into one density per entry. Integrating over separate coordinate intervals gives a product of their probabilities: this is independence, not merely zero covariance.
5. The first row of `H` is `√n μ̂ᵀ`. The remaining rows determine `C`: replace the first row of `H` by zeros and multiply by `Qᵀ`. The first row is independent of all remaining rows, so `μ̂` is independent of `C` and of the projector `P` fitted from `C` alone.
6. Each mean coordinate averages `n` independent variance-one numbers, so its variance is `1/n`; different feature means are independent. Hence `Cov(μ̂) = I_d/n`. Conditional on `P`, each discarded unit direction has mean-coordinate variance `1/n`, giving `E‖(I − P)μ̂‖² = (d − k)/n`.
7. Here the extra term is `15/30 = 0.5`, so the honest expectation is `15.5`. The finite simulation's `15.362` need not equal it. The later bounded finite-valued theorem does not assume or require this Gaussian independence.

**Picture.** The right panel of the figure in the previous part shows these three sets of 200 numbers as box plots: training rows with the training fit (mean 8.42), held-out rows with the leaked fit (mean 9.44), held-out rows with the frozen fit (mean 15.36), and a dashed line at `d − k = 15`. Look at the middle box: it sits beside the training box, not beside the honest box. Conclude: leakage makes held-out rows look like training rows.

#### Idea 2: the stored state, written as code

**Say it aloud.** "A PCA model must retain the fitted mean, optional feature scales, the selected orthonormal components, the axis ordering, and the variance-divisor convention."

- By meaning: the stored mean, numerical scales, ordered components and feature order reproduce the scores. The variance-divisor convention explains the reported variances. With stored positive scales in the diagonal matrix `D`, the score is `z = V_kᵀD⁻¹(x − μ̂)`; no variance divisor appears. In the unstandardized five-row example, using `S` or `(4/5)S` leaves the direction unchanged, and `(5, 6)` has score `(2·1 + 3)/√5 = √5` under either convention. Keep the divisor as metadata; it is not an extra input to this frozen score.

**How to think about it.**

1. Mean: without it, later rows cannot be centred the same way.
2. Scales: if features were divided by fitted standard deviations, the same divisors must be used later and undone at reconstruction.
3. Components: the directions, in order.
4. Axis ordering: which column is which feature. A transform fitted on columns `(height, weight)` and applied to `(weight, height)` runs without error and is wrong.
5. Divisor: whether stored variances used `n` or `n − 1`.
6. What must the object refuse? Transforming before fitting; fitting on non-finite input; standardizing a feature whose fitted variance is zero.

**By hand, every step.** Standardize the five-row table.

1. Fitted variances (diagonal of `S`): 5 and 2. Fitted standard deviations: `√5 ≈ 2.236068` and `√2 ≈ 1.414214`. (Square roots of the sample variances.)
2. Divide each centred column by its standard deviation. The covariance matrix of the result has ones on the diagonal. Its off-diagonal entry is `2/(√5·√2) = 2/√10 ≈ 0.632456`. That is the correlation of the two features (lesson 055). So the matrix is `[[1, r], [r, 1]]` with `r = 2/√10`.
3. Eigenvalues of `[[1, r], [r, 1]]`: trace 2, determinant `1 − r²`; characteristic equation `λ² − 2λ + 1 − r² = 0`, so `(λ − 1)² = r²` and `λ = 1 ± r`. Here they are approximately `1.632456` and `0.367544` (six decimal places).
4. Eigenvector for `1 + r`: `[[−r, r], [r, −r]]`, first row `−rx + ry = 0`, so `x = y`: direction `(1, 1)/√2`. For any two standardized features with positive correlation the first direction is the 45-degree line.
5. Explained ratio: `(1 + r)/2 ≈ 0.816228` (six decimal places). Before standardizing it was `6/7 ≈ 0.857`. The question changed, so the answer changed.
6. Held-out `(5, 6)` in standardized coordinates: `(1/√5, 3/√2) ≈ (0.447214, 2.121320)`. Score on `(1, 1)/√2`: `z = (1/√5 + 3/√2)/√2 ≈ 1.816228`. Keep the exact expression for the next step; the display has six decimal places.
7. Reconstruct in standardized coordinates: `z·(1, 1)/√2 ≈ (1.284267, 1.284267)`. Undo the scaling: multiply the unrounded coordinates by `(√5, √2)` to get approximately `(2.871708, 1.816228)`. Restore the mean: `(9/2 + 3√10/4, 9/2 + √10/10) ≈ (6.871708, 4.816228)`. All displays have six decimal places. (Order matters: undo the scale first, then add the mean, the reverse of the forward order.)
8. Check: the program below prints the same reconstruction.

**In Python, line by line.**

<!-- run:071-13 -->
```python
import numpy as np


def fix_sign(v):
    """Choose one whole-vector sign for printing; keep relative coordinate signs."""
    return v if v[np.argmax(np.abs(v))] > 0 else -v


class FrozenPCA:
    """PCA whose fitted state is stored once and then only read."""

    def __init__(self, k, standardize=False):
        self.k = k
        self.standardize = standardize
        self.fitted = False

    def fit(self, X):
        self.fitted = False
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a table with shape (n, d)")
        if not np.isfinite(X).all():
            raise ValueError("input contains a value that is not finite")
        n, d = X.shape
        if n < 1 or d < 1:
            raise ValueError("X must have at least one row and one feature")
        with np.errstate(over="ignore", invalid="ignore"):
            mean = X.mean(axis=0)
        if not np.isfinite(mean).all():
            raise ValueError("fitted mean is not finite")
        with np.errstate(over="ignore", invalid="ignore"):
            C = X - mean
        if not np.isfinite(C).all():
            raise ValueError("centred table is not finite")
        if self.standardize:
            if n < 2:
                raise ValueError("a standard deviation with divisor n - 1 needs n > 1")
            with np.errstate(over="ignore", invalid="ignore"):
                scale = C.std(axis=0, ddof=1)
            if not np.isfinite(scale).all():
                raise ValueError("fitted scale is not finite")
            if (scale == 0).any():
                raise ValueError(f"feature(s) {np.flatnonzero(scale == 0).tolist()} have zero variance; "
                                 "drop them or supply a scale")
        else:
            scale = np.ones(d)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            scaled = C / scale
        if not np.isfinite(scaled).all():
            raise ValueError("scaled table is not finite")
        _, s, Vt = np.linalg.svd(scaled, full_matrices=False)
        if not np.isfinite(s).all() or not np.isfinite(Vt).all():
            raise ValueError("SVD output is not finite")
        self.mean_, self.scale_ = mean, scale
        self.components_ = Vt[: self.k]
        self.singular_values_ = s
        self.divisor_ = "n - 1"
        self.n_ = n
        self.fitted = True
        return self

    def transform(self, X):
        if not self.fitted:
            raise RuntimeError("call fit on training rows first")
        X = np.asarray(X, dtype=float)
        if not np.isfinite(X).all():
            raise ValueError("input contains a value that is not finite")
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            C = (X - self.mean_) / self.scale_
        if not np.isfinite(C).all():
            raise ValueError("transformed coordinates are not finite")
        with np.errstate(over="ignore", invalid="ignore"):
            Z = C @ self.components_.T
        if not np.isfinite(Z).all():
            raise ValueError("scores are not finite")
        return Z

    def inverse_transform(self, Z):
        if not self.fitted:
            raise RuntimeError("call fit on training rows first")
        Z = np.asarray(Z, dtype=float)
        if not np.isfinite(Z).all():
            raise ValueError("scores are not finite")
        with np.errstate(over="ignore", invalid="ignore"):
            X = (Z @ self.components_) * self.scale_ + self.mean_
        if not np.isfinite(X).all():
            raise ValueError("reconstruction is not finite")
        return X


train = np.array([[1, 1], [3, 3], [4, 3], [5, 5], [7, 3]], dtype=float)
held_out = np.array([[5, 6]], dtype=float)

model = FrozenPCA(k=1).fit(train)
z = model.transform(held_out)
print("stored mean:", model.mean_, " stored scale:", model.scale_)
print("stored direction (up to sign):", np.round(fix_sign(model.components_[0]), 6))
print("held-out score (up to sign):", round(abs(float(z[0, 0])), 6), " = sqrt(5):", round(5**0.5, 6))
print("held-out reconstruction:", np.round(model.inverse_transform(z)[0], 6))
print("state after transform is unchanged: mean", model.mean_, " n used to fit:", model.n_)

std_model = FrozenPCA(k=1, standardize=True).fit(train)
print("standardized: scale", np.round(std_model.scale_, 6),
      " direction (up to sign)", np.round(np.abs(std_model.components_[0]), 6))
print("standardized held-out reconstruction:", np.round(std_model.inverse_transform(std_model.transform(held_out))[0], 6))

for bad, label in [(np.array([[1.0, 2.0], [3.0, 2.0], [5.0, 2.0]]), "constant second feature"),
                   (np.array([[1.0, np.nan], [3.0, 2.0]]), "a NaN entry"),
                   (np.empty((0, 2)), "zero rows"), (np.empty((2, 0)), "zero features"),
                   (np.array([[1e200, 0], [-1e200, 1]]), "scale overflow")]:
    try:
        FrozenPCA(k=1, standardize=True).fit(bad)
    except ValueError as e:
        print(f"{label}: ValueError: {e}")
try:
    FrozenPCA(k=1).transform(held_out)
except RuntimeError as e:
    print("transform before fit: RuntimeError:", e)
```
<!-- out:071-13 -->
```text
stored mean: [4. 3.]  stored scale: [1. 1.]
stored direction (up to sign): [0.894427 0.447214]
held-out score (up to sign): 2.236068  = sqrt(5): 2.236068
held-out reconstruction: [6. 4.]
state after transform is unchanged: mean [4. 3.]  n used to fit: 5
standardized: scale [2.236068 1.414214]  direction (up to sign) [0.707107 0.707107]
standardized held-out reconstruction: [6.871708 4.816228]
constant second feature: ValueError: feature(s) [1] have zero variance; drop them or supply a scale
a NaN entry: ValueError: input contains a value that is not finite
zero rows: ValueError: X must have at least one row and one feature
zero features: ValueError: X must have at least one row and one feature
scale overflow: ValueError: fitted scale is not finite
transform before fit: RuntimeError: call fit on training rows first
```

- `class FrozenPCA:` defines a new kind of object. `__init__` stores the two choices made before any data are seen: `k` and whether to standardize. `self.fitted = False` records that no state exists yet.
- `fit` requires a finite two-dimensional table with at least one row and one feature. It checks the mean, centred table, scales, scaled table and returned SVD factors before publishing fitted state. `self.fitted` stays false after a failed fit. A trailing underscore marks "computed from data"; scikit-learn uses the same convention (`mean_`, `components_`; source 5).
- If standardizing, `C.std(axis=0, ddof=1)` is the standard deviation with divisor `n − 1` (`ddof=1` means "subtract 1 from the divisor"). A zero scale raises `ValueError` and names the feature, which is the "declare a policy" sentence of the original text made concrete. Otherwise the scales are ones.
- `np.linalg.svd(scaled, full_matrices=False)` is the SVD route. `Vt[: self.k]` keeps the first `k` rows. These examples supply a valid integer `k`; Problem 5 adds a numerical-rank policy.
- `transform` refuses to run before `fit`. It subtracts the stored mean, divides by the stored scale, and multiplies by the stored directions. It assigns nothing to `self`: transforming cannot change the state.
- `inverse_transform` multiplies scores by the directions, multiplies by the scale, then adds the mean.
- The printed checks cover score `√5`, reconstruction `(6, 4)`, the standardized results, and refusals for a constant feature, NaN, either empty axis, scale overflow and transformation before fitting. The transform and inverse also reject non-finite results. A finite input alone does not guarantee representable intermediate arithmetic.

#### Idea 3: the scale choice changes the answer

**Say it aloud.** "Standardizing a feature means dividing its centred coordinate by a declared positive scale. It changes the PCA objective."

- By meaning: PCA maximises summed squared length. A feature recorded in small units has large numbers and therefore large squared lengths. The units decide which direction comes first unless the features are put on a common scale.

**How to think about it.**

1. What happens if feature 1 is recorded in centimetres instead of metres? Its numbers are multiplied by 100 and its variance by 10,000.
2. What does PCA do then? The first direction turns toward feature 1.
3. Is standardizing always right? No. It is a choice. It makes every feature count equally, which is wrong when the features share a unit and their different sizes are meaningful (the coordinates of one activation vector, for example).
4. What must be reported? Which choice was made.

**In Python, line by line.**

<!-- run:071-14 -->
```python
import numpy as np

train = np.array([[1, 1], [3, 3], [4, 3], [5, 5], [7, 3]], dtype=float)


def first_direction(X):
    C = X - X.mean(axis=0)
    _, s, Vt = np.linalg.svd(C, full_matrices=False)
    v = Vt[0]
    return (v if v[np.argmax(np.abs(v))] > 0 else -v), s**2 / (s**2).sum()


v, ratio = first_direction(train)
print("original units:            direction", np.round(v, 4), " ratios", np.round(ratio, 4))

rescaled = train * np.array([1.0, 100.0])          # second feature now in units 100 times smaller
v, ratio = first_direction(rescaled)
print("second feature times 100:  direction", np.round(v, 4), " ratios", np.round(ratio, 4))

scale = train.std(axis=0, ddof=1)
print("fitted standard deviations:", np.round(scale, 6), " (sqrt(5) and sqrt(2))")
v, ratio = first_direction(train / scale)
print("standardized:              direction", np.round(v, 4), " ratios", np.round(ratio, 4))
v2, ratio2 = first_direction(rescaled / rescaled.std(axis=0, ddof=1))
print("rescaled then standardized: direction", np.round(v2, 4), " ratios", np.round(ratio2, 4))
```
<!-- out:071-14 -->
```text
original units:            direction [0.8944 0.4472]  ratios [0.8571 0.1429]
second feature times 100:  direction [0.01   0.9999]  ratios [9.999e-01 1.000e-04]
fitted standard deviations: [2.236068 1.414214]  (sqrt(5) and sqrt(2))
standardized:              direction [0.7071 0.7071]  ratios [0.8162 0.1838]
rescaled then standardized: direction [0.7071 0.7071]  ratios [0.8162 0.1838]
```

- `first_direction` returns the sign-fixed first direction and the two explained ratios.
- `train * np.array([1.0, 100.0])` multiplies column 1 by 100, a change of units.
- In the original units the first direction is `(0.8944, 0.4472)`. After the change of units it is `(0.01, 0.9999)`: almost entirely feature 1, with a ratio of 0.9999.
- `train.std(axis=0, ddof=1)` gives `√5` and `√2`. After standardizing, the direction is `(0.7071, 0.7071)`, and it is the same whether or not the units were changed first. Standardizing removes the dependence on units; it does so by answering a different question.

**Common mistake.** Reading "orthogonal directions" in standardized coordinates as orthogonal in the original coordinates. The standardized directions `(1, 1)/√2` and `(−1, 1)/√2` are perpendicular. Multiply each coordinate by its fitted scale `(√5, √2)`. The mapped vectors are `(√5/√2, √2/√2) = (√(5/2), 1)` and `(−√(5/2), 1)`, whose dot product is `−5/2 + 1 = −3/2`, not zero. How to notice: compute the dot product after undoing the scale. Repair: state in which coordinates a direction is orthogonal.

#### Idea 4: why the SVD of `C` is preferred to the eigenvalues of `CᵀC`

**Say it aloud.** "Forming C transpose C squares the condition number." For full column rank `C`, the **condition number** is `σ_max/σ_min` (lesson 029), with `σ_min > 0`. The singular values of `CᵀC` are the squares, so its condition number is the square. Centring gives `rank(C) ≤ min(d, n − 1)`: if `n ≤ d`, or features are dependent, `C` has a nonzero input-nullspace and no finite condition number for inversion on all feature directions. We may instead restrict to its positive singular modes and use the smallest positive singular value. The squaring statement then applies on that nonzero subspace, as the original section specifies. For a zero matrix there is no positive mode to use.

**How to think about it.**

1. Floating-point numbers hold about 16 significant decimal digits (lesson 063).
2. If `σ_min/σ_max` is `10⁻⁸`, the ratio of squares is `10⁻¹⁶`: at the edge of what the format can hold next to 1.
3. So information about the small direction can be rounded away when `CᵀC` is formed, before any eigenvalue routine runs.
4. What does the SVD not fix? Uncertainty in the data and rounding in the centring step. The original text says so, and that stays true.

**By hand, every step.** The matrix `A = [[1, 1], [ε, 0], [0, ε]]` with `ε = 10⁻⁸`.

1. `AᵀA` entry `(0, 0)`: `1·1 + ε·ε + 0·0 = 1 + ε²`. Entry `(0, 1)`: `1·1 + ε·0 + 0·ε = 1`. Entry `(1, 1)`: `1 + ε²`. So `AᵀA = [[1 + ε², 1], [1, 1 + ε²]]`.
2. Exact eigenvalues of `[[a, b], [b, a]]` are `a + b` and `a − b`: here `2 + ε²` and `ε²`.
3. Exact singular values: `√(2 + ε²) ≈ 1.41421356` and `ε = 10⁻⁸`.
4. In floating point, `ε² = 10⁻¹⁶`, and `1 + 10⁻¹⁶` rounds to exactly `1`. (The spacing between floats near 1 is about `2.2 × 10⁻¹⁶`, so `10⁻¹⁶` is below half a step.)
5. The stored matrix is `[[1, 1], [1, 1]]`, whose eigenvalues are `2` and `0`. The small singular value has become `0`. The loss happened in step 4, while forming the matrix.

**In Python, line by line.**

<!-- run:071-15 -->
```python
import numpy as np

eps = 1e-8
A = np.array([[1.0, 1.0], [eps, 0.0], [0.0, eps]])

s = np.linalg.svd(A, compute_uv=False)
print("singular values from the SVD of A:", s)
print("condition number of A:", s[0] / s[1])

G = A.T @ A
print("A^T A as stored:", G.tolist())
print("1 + eps**2 == 1 in floating point:", 1.0 + eps**2 == 1.0)
w = np.linalg.eigvalsh(G)
print("eigenvalues of the stored A^T A:", w)
print("square roots (negative values clipped to 0):", np.sqrt(np.clip(w, 0, None)))
print("true small singular value:", eps, "  SVD route:", s[1], "  A^T A route:", float(np.sqrt(max(w[0], 0.0))))
```
<!-- out:071-15 -->
```text
singular values from the SVD of A: [1.41421356e+00 1.00000000e-08]
condition number of A: 141421356.23730955
A^T A as stored: [[1.0, 1.0], [1.0, 1.0]]
1 + eps**2 == 1 in floating point: True
eigenvalues of the stored A^T A: [0. 2.]
square roots (negative values clipped to 0): [0.         1.41421356]
true small singular value: 1e-08   SVD route: 9.999999999999999e-09   A^T A route: 0.0
```

- `np.linalg.svd(A, compute_uv=False)` returns only the singular values. The second one is `1e-08`, correct to the last digit shown.
- `G = A.T @ A` forms the product; the printout shows all four stored entries are exactly `1.0`, and the next line confirms `1.0 + eps**2 == 1.0` is `True`.
- `np.linalg.eigvalsh(G)` returns the eigenvalues of the stored symmetric matrix: `0` and `2`.
- The last line puts the three values side by side: true `1e-08`, SVD route `9.999999999999999e-09`, `AᵀA` route `0.0`.

**Why a researcher cares.** The tutorial's own PCA experiment in [classical ML foundations, the research-move block after item 23](../../../tutorial/00_classical_ml_foundations.md) fits with `PCA(2,svd_solver='full').fit(X[t]).transform(X)`, where `t` is the slice of training rows: fit on the training slice, then transform everything with the frozen state. The same file states the rule in [item 2, "Splits, leakage, and fitting authority"](../../../tutorial/00_classical_ml_foundations.md#splits): "means, vocabularies, projections, and imputers also learn from data." In interpretability work the usual forms of this error are: fitting PCA or a normalisation on all prompts and then reporting that held-out prompts "separate"; choosing the layer or the number of components by looking at the held-out plot; and standardizing each prompt set with its own statistics, which removes exactly the shift between the sets that the comparison was meant to show.

## Population covariance and an empirical estimator

Now specify a fixed finite-valued feature vector Y∈ℝᵈ with |Y_j|≤B.
Population mean μ=E[Y] and raw second moment M=E[YYᵀ] are finite sums.
Population covariance is Σ=M−μμᵀ=E[(Y−μ)(Y−μ)ᵀ], a PSD matrix by 055.
Given n iid observations, define μ̂=Σ_i Y_i/n, M̂=Σ_i Y_iY_iᵀ/n, and

```text
Σ̂_n = M̂−μ̂μ̂ᵀ = (1/n) Σ_i (Y_i−μ̂)(Y_i−μ̂)ᵀ.
```

The equality follows by expansion, because Σ_iY_i=nμ̂. The centered
definition is PSD in exact arithmetic and often preferable numerically
to subtracting large nearby raw moments. Here the raw-moment expression
helps derive the error bound; it is not a prescription to use a cancellation-
prone covariance algorithm on every numerical dataset.

The feature definition, coordinate units, support bound, sampling model,
and n are fixed before applying the next theorem. Estimating a PCA direction
from this same covariance is allowed: a matrix norm bound holds for all
directions simultaneously. Selecting arbitrary new feature maps from the
same sample is a different adaptive operation and is not covered by this
fixed-feature theorem. A transform fitted elsewhere can be treated as
conditionally fixed on an independent estimation sample, with its own
verified support bound.

### Step by step: a population you can hold in your hand, and its sample estimate

Up to here every number described one table. The section above introduces a **population**: a rule that produces rows at random, with its own mean `μ` and covariance `Σ` (no hats). A table is then one **sample** from it, and `μ̂`, `Σ̂_n` are estimates. This part builds a population small enough to compute exactly.

**The population used from here on.** A feature vector `Y` with four possible values, each with probability `1/4`. It is built as the lesson's browser-experiment section describes: two independent fair signs `s₁, s₂ ∈ {+1, −1}` multiply fixed spreads `a = 2` and `b = 1`, and the result is rotated by the rotation with cosine `4/5` and sine `3/5`. That rotation is chosen because its entries are fractions.

**Words.** **Finite-valued** means `Y` takes one of finitely many values. **iid** means "independent and identically distributed": each observation is drawn from the same rule and no draw affects another. **Bounded by B** means every coordinate of every possible value has size at most `B`.

#### Idea 1: `μ`, `M` and `Σ` as finite sums

**Say it aloud.** `μ = E[Y]`, `M = E[YYᵀ]`, `Σ = M − μμᵀ = E[(Y − μ)(Y − μ)ᵀ]`.

- Symbol by symbol: "mu equals the expectation of Y"; "M equals the expectation of Y Y transpose"; "capital sigma equals M minus mu mu transpose, which equals the expectation of the quantity Y minus mu times its transpose."
- By meaning: "mu is the probability-weighted average value; M is the probability-weighted average of the products of pairs of coordinates; Sigma is the population covariance matrix."
- `YYᵀ` is a column times a row, a `d` by `d` matrix (an **outer product**). `YᵀY` would be a single number. Say "Y Y transpose", never "Y squared".
- Here `Σ` is a matrix named capital sigma. It is not a summation sign. The lesson's language table makes the same warning.

**How to think about it.**

1. What kind of object is `E[Y]`? For a finite-valued `Y` it is a finite sum: each possible value times its probability (lesson 054). No data are involved.
2. What is random and what is fixed? `Y` is random. `μ`, `M`, `Σ` are fixed numbers determined by the rule.
3. What are the units of `Σ`? Squared feature units, as for `S`.
4. What is it not saying? `Σ` is a property of the rule. A sample's `Σ̂_n` will differ from it, by an amount the next sections bound.

**By hand, every step.**

1. The rotation matrix is `R = [[4/5, −3/5], [3/5, 4/5]]`. Apply it to the spread vector `(2, 1)`: first entry `(4/5)(2) + (−3/5)(1) = 8/5 − 3/5 = 5/5 = 1`; second entry `(3/5)(2) + (4/5)(1) = 6/5 + 4/5 = 2`. Outcome `(1, 2)`. (Matrix times vector.)
2. Apply it to `(2, −1)`: `(8/5 + 3/5, 6/5 − 4/5) = (11/5, 2/5)`.
3. The other two spread vectors are the negatives of these, so their outcomes are `(−11/5, −2/5)` and `(−1, −2)`. (A matrix times `−x` is minus the matrix times `x`.)
4. `μ`: each outcome has probability `1/4`. First coordinate: `(1/4)(1 + 11/5 − 11/5 − 1) = 0`. Second: `(1/4)(2 + 2/5 − 2/5 − 2) = 0`. So `μ = (0, 0)`.
5. `M` entry `(0, 0)`: `(1/4)(1² + (11/5)² + (11/5)² + 1²) = (1/4)(1 + 121/25 + 121/25 + 1) = (1/4)(292/25) = 73/25`. (`1 = 25/25`, so the sum is `(25 + 121 + 121 + 25)/25 = 292/25`.)
6. `M` entry `(0, 1)`: `(1/4)(1·2 + (11/5)(2/5) + (11/5)(2/5) + 1·2) = (1/4)(2 + 22/25 + 22/25 + 2) = (1/4)(144/25) = 36/25`.
7. `M` entry `(1, 1)`: `(1/4)(4 + 4/25 + 4/25 + 4) = (1/4)(208/25) = 52/25`.
8. `Σ = M − μμᵀ = M`, because `μ = 0`: `Σ = [[73/25, 36/25], [36/25, 52/25]]`.
9. Eigenvalues: trace `73/25 + 52/25 = 125/25 = 5`; determinant `(73·52 − 36·36)/625 = (3796 − 1296)/625 = 2500/625 = 4`. Characteristic equation `λ² − 5λ + 4 = 0`, roots `4` and `1`.
10. Check by a different route: `Σ = R diag(a², b²) Rᵀ = R diag(4, 1) Rᵀ`, so the eigenvalues must be `a² = 4` and `b² = 1`, and the top eigenvector must be the first column of `R`, `u = (4/5, 3/5)`. Verify: `Σu = (73·4 + 36·3, 36·4 + 52·3)/125 = (400, 300)/125 = (16/5, 12/5) = 4u`. It holds.
11. The **eigengap** is `g = λ₁ − λ₂ = 4 − 1 = 3`.
12. The bound: the largest coordinate size among the outcomes is `11/5 = 2.2`. The lesson uses `B = a + b = 3`, which is valid because `3 ≥ 2.2`. A bound need not be the smallest possible one; it must be true.

#### Idea 2: the two formulas for the empirical covariance agree

**Say it aloud.** `Σ̂_n = M̂ − μ̂μ̂ᵀ = (1/n) Σ_i (Y_i − μ̂)(Y_i − μ̂)ᵀ`.

- Symbol by symbol: "sigma hat sub n equals M hat minus mu hat mu hat transpose, which equals one over n times the sum over i of the quantity Y i minus mu hat, times its transpose."
- By meaning: "the empirical covariance can be computed from the raw second moments and the mean, or from the centred rows; the results are identical."
- Here `Σ_i` is a summation over the observations and `Σ̂_n` is a matrix. Two different uses of the same letter in one line: say "the sum over i" for the first and "sigma hat" for the second.

**How to think about it.**

1. Why two forms? The raw-moment form splits the error of `Σ̂_n` into an error of `M̂` and an error of `μ̂`, which the next section bounds separately. The centred form is the one to compute with.
2. Why is the raw form risky in floating point? If the mean is large, `M̂` and `μ̂μ̂ᵀ` are two large nearly equal numbers and their difference loses digits (lesson 063). The original text warns about exactly this.
3. What hypothesis does the identity use? Only `Σ_i Y_i = nμ̂`, the definition of the mean.

**By hand, every step.** The identity, for one entry `(j, k)`. Write `y_i` for coordinate `j` of observation `i` and `w_i` for coordinate `k`, with means `ȳ` and `w̄`.

1. `(1/n) Σ_i (y_i − ȳ)(w_i − w̄)`. (The centred form.)
2. `= (1/n) Σ_i (y_i w_i − y_i w̄ − ȳ w_i + ȳ w̄)`. (Distributive law.)
3. `= (1/n)Σ_i y_i w_i − w̄ (1/n)Σ_i y_i − ȳ (1/n)Σ_i w_i + ȳ w̄`. (Constants come out of the sums; the last term is added `n` times and divided by `n`.)
4. `= (1/n)Σ_i y_i w_i − w̄ȳ − ȳw̄ + ȳw̄`. (Definition of the means: `(1/n)Σ_i y_i = ȳ`.)
5. `= (1/n)Σ_i y_i w_i − ȳ w̄`. (Two of the three equal terms cancel.) That is entry `(j, k)` of `M̂ − μ̂μ̂ᵀ`.

**In Python, line by line.** Plain Python with exact fractions.

<!-- run:071-16 -->
```python
from fractions import Fraction as F
import random

a, b = F(2), F(1)                                   # spreads
R = [[F(4, 5), F(-3, 5)], [F(3, 5), F(4, 5)]]       # rotation with cosine 4/5 and sine 3/5

outcomes = []
for s1 in (1, -1):
    for s2 in (1, -1):
        raw = [s1 * a, s2 * b]
        y = [R[0][0] * raw[0] + R[0][1] * raw[1], R[1][0] * raw[0] + R[1][1] * raw[1]]
        outcomes.append(y)
        print(f"signs ({s1:+d}, {s2:+d}): spread vector {[str(v) for v in raw]} -> outcome y = {[str(v) for v in y]}")

p = F(1, 4)                                         # each outcome has probability 1/4
mu = [sum(p * y[j] for y in outcomes) for j in range(2)]
M = [[sum(p * y[j] * y[k] for y in outcomes) for k in range(2)] for j in range(2)]
Sigma = [[M[j][k] - mu[j] * mu[k] for k in range(2)] for j in range(2)]
print("population mean mu     =", [str(v) for v in mu])
print("second moment M        =", [[str(v) for v in row] for row in M])
print("population covariance  =", [[str(v) for v in row] for row in Sigma])
trace, det = Sigma[0][0] + Sigma[1][1], Sigma[0][0] * Sigma[1][1] - Sigma[0][1] ** 2
print("trace =", trace, " determinant =", det, " -> eigenvalues 4 and 1; gap g = 3")
u = [F(4, 5), F(3, 5)]
print("Sigma u =", [str(Sigma[j][0] * u[0] + Sigma[j][1] * u[1]) for j in range(2)], "= 4 u for u = (4/5, 3/5)")
print("largest |coordinate| =", max(abs(v) for y in outcomes for v in y), " bound used: B = a + b =", a + b)

random.seed(7)
n = 12
sample = [outcomes[random.randrange(4)] for _ in range(n)]
mu_hat = [sum(y[j] for y in sample) / n for j in range(2)]
M_hat = [[sum(y[j] * y[k] for y in sample) / n for k in range(2)] for j in range(2)]
raw_form = [[M_hat[j][k] - mu_hat[j] * mu_hat[k] for k in range(2)] for j in range(2)]
centred_form = [[sum((y[j] - mu_hat[j]) * (y[k] - mu_hat[k]) for y in sample) / n for k in range(2)]
                for j in range(2)]
print("a sample of", n, ": mu_hat =", [str(v) for v in mu_hat])
print("M_hat - mu_hat mu_hat^T =", [[str(v) for v in row] for row in raw_form])
print("centred form            =", [[str(v) for v in row] for row in centred_form])
print("the two forms agree exactly:", raw_form == centred_form)
```
<!-- out:071-16 -->
```text
signs (+1, +1): spread vector ['2', '1'] -> outcome y = ['1', '2']
signs (+1, -1): spread vector ['2', '-1'] -> outcome y = ['11/5', '2/5']
signs (-1, +1): spread vector ['-2', '1'] -> outcome y = ['-11/5', '-2/5']
signs (-1, -1): spread vector ['-2', '-1'] -> outcome y = ['-1', '-2']
population mean mu     = ['0', '0']
second moment M        = [['73/25', '36/25'], ['36/25', '52/25']]
population covariance  = [['73/25', '36/25'], ['36/25', '52/25']]
trace = 5  determinant = 4  -> eigenvalues 4 and 1; gap g = 3
Sigma u = ['16/5', '12/5'] = 4 u for u = (4/5, 3/5)
largest |coordinate| = 11/5  bound used: B = a + b = 3
a sample of 12 : mu_hat = ['1/3', '2/3']
M_hat - mu_hat mu_hat^T = [['488/225', '316/225'], ['316/225', '512/225']]
centred form            = [['488/225', '316/225'], ['316/225', '512/225']]
the two forms agree exactly: True
```

- `R` holds the rotation as fractions. The double loop over `s1` and `s2` builds the four outcomes and prints them: the values from steps 1 to 3.
- `mu = [sum(p * y[j] for y in outcomes) ...` is the finite sum "probability times value" for each coordinate.
- `M[j][k] = sum(p * y[j] * y[k] ...)` is the expectation of the product of coordinates `j` and `k`.
- `Sigma` subtracts `μ_j μ_k`. The trace and determinant give 5 and 4.
- `random.seed(7)` fixes the random draws. `random.randrange(4)` returns 0, 1, 2 or 3 with equal probability; the list comprehension draws `n = 12` outcomes.
- `raw_form` is `M̂ − μ̂μ̂ᵀ`; `centred_form` is the average of the centred products. The comparison `raw_form == centred_form` is exact because every number is a `Fraction`, and it prints `True`.
- This sample has `μ̂ = (1/3, 2/3)`, not the population's `(0, 0)`, and `Σ̂_n` differs from `Σ`. That difference is the subject of the next three sections.

**Common mistake.** Treating a hat quantity as the population quantity. In the output above the population mean is `(0, 0)` and the mean of this sample of 12 is `(1/3, 2/3)`. Writing "the mean is (1/3, 2/3)" without "of this sample" claims something false about the rule. How to notice: ask of every symbol "is this computed from the rule or from the table?" Repair: keep the hat, in notation and in speech.

**Why a researcher cares.** "The top principal component of the residual stream" is a hat quantity: it was computed from the prompts someone chose. The population it is supposed to describe (all prompts of some kind) is usually not stated, and the theorem in the coming sections applies only when the features are fixed before the sample is drawn. The original text marks the boundary: choosing new feature maps after looking at the sample "is a different adaptive operation". Selecting a layer, a token position or a subset of prompts because the plot looked clean is such a choice.

## Prove a covariance operator-error budget

Suppose every sample-mean entry error is at most e₁ and every raw-second-
moment entry error at most e₂. Then ‖μ̂−μ‖₂≤√d e₁ and
‖M̂−M‖₂≤‖M̂−M‖_F≤d e₂, since there are d² entries. Both means have
norm at most√d B, because each of their coordinates lies in[−B,B].

For vectors a,b, the rank-one matrix abᵀ has operator norm‖a‖‖b‖:
Cauchy–Schwarz gives ‖abᵀx‖≤‖a‖‖b‖ for unit x, and b/‖b‖ attains
equality when b≠0; if either vector is zero the norm is zero. Decompose

```text
μ̂μ̂ᵀ−μμᵀ = (μ̂−μ)μ̂ᵀ + μ(μ̂−μ)ᵀ.
```

The triangle and rank-one bounds give norm at most
‖μ̂−μ‖(‖μ̂‖+‖μ‖)≤2dB e₁. Therefore

```text
‖Σ̂_n−Σ‖₂ ≤ d e₂ + 2dB e₁ = δ.                         (1)
```

No independence between μ̂ and M̂ was assumed or needed. This is a
deterministic implication of simultaneous coordinate error bounds. It
does not assert those entry bounds hold on every sample.

### Step by step: from entry errors to one number `δ` for the whole matrix

The section above proves inequality (1): if every entry of `μ̂` is within `e₁` of `μ` and every entry of `M̂` is within `e₂` of `M`, then the covariance matrix error, measured in the operator norm, is at most `δ = d e₂ + 2dB e₁`. No probability is involved yet. This part defines each norm, does each step, and checks every inequality on a sample.

**Three norms, each defined.**

- The **Euclidean norm** of a vector `x`, written `‖x‖` or `‖x‖₂`: the square root of the sum of its squared entries. Its length.
- The **Frobenius norm** of a matrix `A`, written `‖A‖_F`: the square root of the sum of all its squared entries (lesson 028). It treats the matrix as one long vector.
- The **operator norm** of a matrix `A`, written `‖A‖₂`: the largest value of `‖Ax‖` over all unit vectors `x`. It is the largest singular value of `A` (lesson 029). It answers "how much can `A` lengthen a vector?"

**Say it aloud.** `‖Σ̂_n − Σ‖₂ ≤ d e₂ + 2dB e₁ = δ`.

- Symbol by symbol: "the operator norm of sigma hat n minus sigma is at most d times e two, plus two d B times e one, which we call delta."
- By meaning: "if every entry of the sample mean and of the sample second-moment matrix is within its allowance, then in every direction at once the estimated covariance differs from the true one by at most delta."
- `‖μ̂ − μ‖₂ ≤ √d e₁`: "the length of the mean error is at most root d times e one."
- `‖M̂ − M‖₂ ≤ ‖M̂ − M‖_F ≤ d e₂`: "the operator norm is at most the Frobenius norm, which is at most d times e two."
- How not to say it: "delta is the error". `δ` is a ceiling on the error, valid when the entry allowances hold. The actual error is usually much smaller, as the numbers below show.

**How to think about it.**

1. What kind of statement is (1)? An implication: IF the entry errors are within `e₁` and `e₂`, THEN the matrix error is within `δ`. It is deterministic. It says nothing about how often the IF part holds.
2. What are the units? `e₁` has feature units, `B` has feature units, `e₂` has squared feature units. So `2dBe₁` and `de₂` both have squared feature units, and so does `δ`, matching a covariance.
3. Why the operator norm? Because a direction's projected variance is `vᵀΣv`, and `|vᵀ(Σ̂ − Σ)v| ≤ ‖Σ̂ − Σ‖₂` for every unit `v`. One number controls all directions at once. That is why estimating a direction from the same sample is allowed.
4. Where does `d` enter? Through counting entries: a vector has `d` of them, a matrix `d²`.
5. What would break it? An unbounded feature: then no `B` exists.
6. What is it not saying? It does not use or need independence between `μ̂` and `M̂`. The original text stresses this.

**By hand, every step.** Each step with its reason. Assume `|μ̂_j − μ_j| ≤ e₁` for all `j` and `|M̂_jk − M_jk| ≤ e₂` for all `j, k`.

1. `‖μ̂ − μ‖² = Σ_j (μ̂_j − μ_j)² ≤ Σ_j e₁² = d e₁²`. (Each of the `d` squared entries is at most `e₁²`.)
2. Take square roots: `‖μ̂ − μ‖ ≤ √d e₁`. (The square root is increasing on nonnegative numbers.)
3. `‖M̂ − M‖_F² = Σ_jk (M̂_jk − M_jk)² ≤ d² e₂²`, so `‖M̂ − M‖_F ≤ d e₂`. (There are `d²` entries.)
4. `‖A‖₂ ≤ ‖A‖_F` for every matrix `A`. Reason: for a unit `x`, entry `j` of `Ax` is the dot product of row `j` with `x`, at most the length of row `j` by the Cauchy–Schwarz inequality (lesson 027: `|a · b| ≤ ‖a‖‖b‖`). Squaring and adding over rows gives `‖Ax‖² ≤ Σ_j ‖row j‖² = ‖A‖_F²`.
5. So `‖M̂ − M‖₂ ≤ d e₂`. (Steps 3 and 4.)
6. `‖μ‖ ≤ √d B` and `‖μ̂‖ ≤ √d B`. (Each coordinate of `Y` lies in `[−B, B]`, so each coordinate of an average of values of `Y` does too; then count as in step 1.)
7. The rank-one fact: `‖abᵀ‖₂ = ‖a‖‖b‖`. Reason: `abᵀx = a(bᵀx)`, a multiple of `a` by the number `b · x`, so `‖abᵀx‖ = ‖a‖ |b · x| ≤ ‖a‖‖b‖` for unit `x` (Cauchy–Schwarz), with equality at `x = b/‖b‖`.
8. The decomposition: `μ̂μ̂ᵀ − μμᵀ = (μ̂ − μ)μ̂ᵀ + μ(μ̂ − μ)ᵀ`. Verify by expanding the right side: `μ̂μ̂ᵀ − μμ̂ᵀ + μμ̂ᵀ − μμᵀ`; the two middle terms cancel. (Distributive law.)
9. `‖μ̂μ̂ᵀ − μμᵀ‖₂ ≤ ‖(μ̂ − μ)μ̂ᵀ‖₂ + ‖μ(μ̂ − μ)ᵀ‖₂`. (Triangle inequality for the operator norm: the norm of a sum is at most the sum of the norms.)
10. `= ‖μ̂ − μ‖‖μ̂‖ + ‖μ‖‖μ̂ − μ‖ = ‖μ̂ − μ‖(‖μ̂‖ + ‖μ‖)`. (Step 7, twice; then factor.)
11. `≤ √d e₁ · (√d B + √d B) = 2dB e₁`. (Steps 2 and 6; `√d · √d = d`.)
12. `Σ̂_n − Σ = (M̂ − M) − (μ̂μ̂ᵀ − μμᵀ)`. (Subtract `Σ = M − μμᵀ` from `Σ̂_n = M̂ − μ̂μ̂ᵀ`.)
13. `‖Σ̂_n − Σ‖₂ ≤ ‖M̂ − M‖₂ + ‖μ̂μ̂ᵀ − μμᵀ‖₂ ≤ d e₂ + 2dB e₁`. (Triangle inequality; steps 5 and 11.)

Small numbers: `d = 2`, `B = 3`, and suppose `e₁ = 1/100`, `e₂ = 1/50`. Then `d e₂ = 2/50 = 4/100`, `2dB e₁ = 2·2·3/100 = 12/100`, and `δ = 16/100 = 4/25`. This is the first line of the lesson's second Python program.

Controlling only diagonal moment errors does not control off-diagonal errors at the same tolerance. Keep the support assumption: each product lies in `[−B², B²]`, so `|M̂_jk − M_jk| ≤ |M̂_jk| + |M_jk| ≤ 2B²`. The error is bounded, but need not be small. For a uniform population on `(1, 1), (1, −1), (−1, 1), (−1, −1)`, `B = 1`, `μ = 0` and `M = I`. The possible sample `(1, 1), (−1, −1)` has `μ̂ = 0` and `M̂ = [[1, 1], [1, 1]]`. All mean and diagonal errors are zero, yet `M̂ − M = [[0, 1], [1, 0]]` has eigenvalues `1, −1` and operator norm 1. Thus diagonal-only zero allowances cannot imply `δ = 0`. The proof needs bounds on every entry; symmetry lets the two off-diagonal positions share a bound.

**In Python, line by line.** NumPy, on one sample of 400 draws from the four-outcome population.

<!-- run:071-17 -->
```python
import numpy as np

outcomes = np.array([[1.0, 2.0], [2.2, 0.4], [-2.2, -0.4], [-1.0, -2.0]])
Sigma = np.array([[73.0, 36.0], [36.0, 52.0]]) / 25.0
mu = np.zeros(2)
M = Sigma + np.outer(mu, mu)
d, B = 2, 3.0

rng = np.random.default_rng(3)
n = 400
Y = outcomes[rng.integers(0, 4, size=n)]
mu_hat = Y.mean(axis=0)
M_hat = Y.T @ Y / n
Sigma_hat = M_hat - np.outer(mu_hat, mu_hat)

e1 = np.abs(mu_hat - mu).max()
e2 = np.abs(M_hat - M).max()
print(f"largest mean-entry error   e1 = {e1:.5f}")
print(f"largest moment-entry error e2 = {e2:.5f}")

op = lambda A: np.linalg.norm(A, 2)        # operator norm: the largest singular value
print(f"||mu_hat - mu||          = {np.linalg.norm(mu_hat - mu):.5f}  <=  sqrt(d) e1 = {np.sqrt(d) * e1:.5f}")
print(f"||M_hat - M||_2          = {op(M_hat - M):.5f}  <=  Frobenius {np.linalg.norm(M_hat - M):.5f}"
      f"  <=  d e2 = {d * e2:.5f}")
outer_gap = np.outer(mu_hat, mu_hat) - np.outer(mu, mu)
split = np.outer(mu_hat - mu, mu_hat) + np.outer(mu, mu_hat - mu)
print("outer-product split is exact:", np.allclose(outer_gap, split))
print(f"||mu_hat mu_hat^T - mu mu^T||_2 = {op(outer_gap):.5f}  <=  2 d B e1 = {2 * d * B * e1:.5f}")
delta = d * e2 + 2 * d * B * e1
print(f"||Sigma_hat - Sigma||_2  = {op(Sigma_hat - Sigma):.5f}  <=  delta = d e2 + 2 d B e1 = {delta:.5f}")

a_vec, b_vec = np.array([3.0, 4.0]), np.array([1.0, 2.0])
print(f"rank-one check: ||a b^T||_2 = {op(np.outer(a_vec, b_vec)):.6f},"
      f" ||a|| ||b|| = {np.linalg.norm(a_vec) * np.linalg.norm(b_vec):.6f}")
```
<!-- out:071-17 -->
```text
largest mean-entry error   e1 = 0.03200
largest moment-entry error e2 = 0.06720
||mu_hat - mu||          = 0.04123  <=  sqrt(d) e1 = 0.04525
||M_hat - M||_2          = 0.07000  <=  Frobenius 0.09899  <=  d e2 = 0.13440
outer-product split is exact: True
||mu_hat mu_hat^T - mu mu^T||_2 = 0.00170  <=  2 d B e1 = 0.38400
||Sigma_hat - Sigma||_2  = 0.07045  <=  delta = d e2 + 2 d B e1 = 0.51840
rank-one check: ||a b^T||_2 = 11.180340, ||a|| ||b|| = 11.180340
```

- `outcomes` holds the four possible rows as decimals (`11/5 = 2.2`, `2/5 = 0.4`). `Sigma` is the exact population covariance; `mu` is the zero vector; `M = Sigma + np.outer(mu, mu)`.
- `rng.integers(0, 4, size=n)` draws 400 integers from 0 to 3 (the upper end is excluded; source 6). Indexing `outcomes[...]` with them picks 400 rows: the sample `Y`, shape `(400, 2)`.
- `M_hat = Y.T @ Y / n` is the average of the outer products of the rows. `np.outer(a, b)` is `abᵀ`.
- `e1` and `e2` are the largest entry errors that this sample really has: 0.03200 and 0.06720.
- `op = lambda A: np.linalg.norm(A, 2)` defines a one-line function for the operator norm. For a matrix, `np.linalg.norm(A, 2)` is the largest singular value; `np.linalg.norm(A)` with no second argument is the Frobenius norm.
- Each printed line is one inequality of the proof with both sides evaluated: step 2, steps 3 to 5, step 8 (exact), steps 9 to 11, and step 13.
- The last line checks the rank-one fact on `a = (3, 4)`, `b = (1, 2)`: both sides are `5·√5 ≈ 11.180340`.

Read the last inequality: the actual error is 0.07045 and the budget from this sample's own entry errors is 0.51840, seven times larger. Most of the slack is in the term `2dBe₁`, which assumes the worst about the size of the means (`√d B`) when here `μ = 0`.

**Common mistake.** Using the Frobenius norm where the operator norm is meant, or the reverse. `np.linalg.norm(A)` returns the Frobenius norm of a matrix by default; the operator norm needs the argument `2`. In the output above the two differ: `0.07000` (operator) against `0.09899` (Frobenius) for the same matrix `M̂ − M`. How to notice: for a diagonal matrix `diag(3, 4)` the operator norm is 4 and the Frobenius norm is 5. Repair: write the norm's name in the code and in the text.

**Why a researcher cares.** Claims that two sets of activations "have the same principal directions" are claims about two estimated covariance matrices. The comparison is meaningful only against the size of the estimation error of each. Inequality (1) is the simplest tool that gives such a size from stated assumptions, and it shows the price: the budget grows with `d`, and at model width (hundreds or thousands of features) an entry-counting bound of this kind is far too loose to certify a direction. That is a real limit of this theorem, and the reason sharper matrix concentration results exist.

## Supply probability to the coordinate bounds

Assume B>0 and choose 0<α<1. Each coordinate Y_j lies in[−B,B] and
each product Y_jY_k lies in[−B²,B²]. Across observations, each such scalar
sequence is iid and finite valued, so 058's proved Hoeffding applies:

```text
P(|μ̂_j−μ_j|≥e₁) ≤ 2exp(−n e₁²/(2B²)),
P(|M̂_jk−M_jk|≥e₂) ≤ 2exp(−n e₂²/(2B⁴)).
```

Take

```text
e₁ = B √(2ln(4d/α)/n),
e₂ = B² √(2ln(4d²/α)/n).
```

The first tail bound equalsα/(2d); summing over d mean errors gives
failure at mostα/2. The second equalsα/(2d²); summing over d² moment
errors gives at mostα/2. The union of both kinds has probability at mostα.
Events may be dependent; the union bound does not need their independence.
Thus with probability at least 1−α over the stipulated iid acquisition
experiment, all coordinate bounds hold and (1) follows. Counting symmetric
entries twice and using a full interval for nonnegative squares is
conservative but valid. Tightening that count is optional, not necessary
for the theorem stated here.

If B=0, every feature is exactly zero, both means/covariances are zero,
and δ=0 directly. Handle this branch without dividing by B. A large δ
can make the guarantee numerically uninformative; a valid probability
bound need not provide a useful directional conclusion.

The probability statement concerns random possible datasets with fixed
population Σ. It is not a posterior probability that a fixed unknown Σ
has changed after observation, and it does not guarantee success for every
manually selected table. A rare possible dataset can lie outside the
high-probability event. Repeating one recorded observation n times does
not establish independence or earn an n-observation bound.

### Step by step: where the probability comes from

The section above attaches a probability to the entry allowances `e₁` and `e₂`. It uses **Hoeffding's inequality** from lesson 058, which bounds how far an average of independent bounded numbers can be from its expectation, and the **union bound**, which says the probability that at least one of several bad events happens is at most the sum of their probabilities.

**Say it aloud.** `P(|μ̂_j − μ_j| ≥ e₁) ≤ 2exp(−n e₁²/(2B²))`.

- Symbol by symbol: "the probability that the absolute value of mu hat j minus mu j is at least e one is at most two times e to the power minus n e one squared over two B squared."
- By meaning: "over all the samples of size n that could have been drawn, the share in which the sample mean of feature j misses its true mean by e one or more is at most this number; the number shrinks very fast as n grows."
- `e₁ = B √(2 ln(4d/α)/n)`: "e one equals B times the square root of two times the natural log of four d over alpha, divided by n."
- `α` is "alpha", the allowed failure probability, for example 0.05.
- How not to say it: "there is a 95 percent chance that Σ is within δ of our estimate". After the sample is drawn, `Σ̂_n` is a fixed matrix and `Σ` was always fixed. The 95 percent is a property of the sampling procedure: at least 95 percent of possible samples give a `Σ̂_n` within `δ` of `Σ`.

**How to think about it.**

1. What is random? The sample. `μ`, `M`, `Σ`, `B`, `d`, `n`, `α` are fixed before sampling.
2. Which scalar sequences does Hoeffding apply to? For each `j`, the `n` numbers `Y_1j, …, Y_nj`, which lie in `[−B, B]`, an interval of length `2B`. For each pair `(j, k)`, the `n` products `Y_ij Y_ik`, which lie in `[−B², B²]`, an interval of length `2B²`. Each sequence is iid because the observations are.
3. How many events are there? `d` mean entries and `d²` moment entries. Each gets a slice of the failure allowance: `α/(2d)` for each mean entry, `α/(2d²)` for each moment entry.
4. Do the events need to be independent of each other? No. The union bound holds for any events. Features inside one observation may depend on each other freely.
5. What would break it? Dependent observations (for example, the same row repeated), unbounded features, or features chosen after looking at the sample.
6. What is it not saying? That `δ` is small. The inequality is valid for any `n`; whether it is useful depends on the numbers.

**By hand, every step.** First the algebra that produces `e₁`, then numbers. Hoeffding for an average of `n` iid values in an interval of length `L`: `P(|average − expectation| ≥ e) ≤ 2exp(−2ne²/L²)` (lesson 058).

1. For a mean entry, `L = 2B`: `2exp(−2ne₁²/(2B)²) = 2exp(−2ne₁²/(4B²)) = 2exp(−ne₁²/(2B²))`. (Square `2B`; cancel a factor 2.) This is the lesson's first display.
2. Require this to equal `α/(2d)`: `2exp(−ne₁²/(2B²)) = α/(2d)`.
3. Divide both sides by 2: `exp(−ne₁²/(2B²)) = α/(4d)`.
4. Take natural logarithms: `−ne₁²/(2B²) = ln(α/(4d)) = −ln(4d/α)`. (`ln(1/x) = −ln x`.)
5. Multiply both sides by `−2B²/n`: `e₁² = 2B² ln(4d/α)/n`.
6. Take the positive square root: `e₁ = B√(2 ln(4d/α)/n)`. (`B > 0` is assumed; this is where it is used.)
7. For a moment entry, `L = 2B²`, and the same six steps with `B²` in place of `B` and `α/(2d²)` in place of `α/(2d)` give `e₂ = B²√(2 ln(4d²/α)/n)`.
8. Union bound: `d` mean events, each of probability at most `α/(2d)`, total at most `d · α/(2d) = α/2`. `d²` moment events, each at most `α/(2d²)`, total at most `α/2`. All together at most `α/2 + α/2 = α`.
9. Therefore with probability at least `1 − α`, no entry misses its allowance, and inequality (1) gives `‖Σ̂_n − Σ‖₂ ≤ δ`.

Numbers for the four-outcome population: `d = 2`, `B = 3`, `α = 0.05`, `n = 400`.

10. `4d/α = 8/0.05 = 160`; `ln 160 ≈ 5.075174`.
11. `2 ln(160)/400 ≈ 0.0253758691`; square root `≈ 0.159298`; times `B = 3`: `e₁ ≈ 0.4778941532`. Compute with the unrounded logarithm; the final display has ten decimal places.
12. `4d²/α = 16/0.05 = 320`; `ln 320 ≈ 5.768321`; `2 ln(320)/400 ≈ 0.0288416050`; square root `≈ 0.169828`; times `B² = 9`: `e₂ ≈ 1.5284534678`. Again use the unrounded logarithm; the final display has ten decimal places.
13. `δ = d e₂ + 2dB e₁ = 2e₂ + 12e₁ ≈ 8.7916` (four decimal places, computed from the unrounded thresholds). The two terms are `2e₂ ≈ 3.0569069356` and `12e₁ ≈ 5.7347298387`. If we round first, we instead get `2(1.5285) + 12(0.4779) = 3.0570 + 5.7348 = 8.7918`; that is a different calculation.
14. Check with the exact threshold: `e₁² = 18 ln(160)/400`, so `2exp(−400e₁²/18) = 2exp(−ln 160) = 2/160 = 0.0125 = α/(2d)`. It agrees without rounding inside the exponential.

The eigenvalues of `Σ` are 4 and 1. A covariance error budget of about 8.79 gives no useful directional guarantee for this gap. The program below shows how large `n` must be before this theorem gives directional information.

It previews the angle bound proved in “Prove an angle bound using a true eigengap” below. If `‖Σ̂_n − Σ‖₂ ≤ δ` and the true gap `g` exceeds `δ`, that result gives `sin(angle) ≤ min(1, δ/(g − δ))`. Here the known population gap is `g = 4 − 1 = 3`, so the denominator in the code is `3 − δ`. The bound is below 1 exactly when `δ < g − δ`, or `δ < g/2`. At `δ ≥ g`, the premise fails and we do not divide. The plot uses these same thresholds.

**In Python, line by line.**

<!-- run:071-18 -->
```python
import math
import numpy as np


def thresholds(d, B, n, alpha):
    e1 = B * math.sqrt(2 * math.log(4 * d / alpha) / n)
    e2 = B * B * math.sqrt(2 * math.log(4 * d * d / alpha) / n)
    return e1, e2, d * e2 + 2 * d * B * e1


d, B, alpha = 2, 3.0, 0.05
e1, e2, delta = thresholds(d, B, 400, alpha)
print(f"n = 400: e1 = {e1:.4f}, e2 = {e2:.4f}, delta = {delta:.4f}")
tail1 = 2 * math.exp(-400 * e1**2 / (2 * B**2))
tail2 = 2 * math.exp(-400 * e2**2 / (2 * B**4))
print(f"tail bound per mean entry   = {tail1:.6f}  (alpha / (2 d)   = {alpha / (2 * d):.6f})")
print(f"tail bound per moment entry = {tail2:.6f}  (alpha / (2 d^2) = {alpha / (2 * d * d):.6f})")
print(f"union bound: {d} * {tail1:.6f} + {d * d} * {tail2:.6f} = {d * tail1 + d * d * tail2:.6f}")

outcomes = np.array([[1.0, 2.0], [2.2, 0.4], [-2.2, -0.4], [-1.0, -2.0]])
Sigma = np.array([[73.0, 36.0], [36.0, 52.0]]) / 25.0
rng = np.random.default_rng(11)
trials, inside, errors = 2000, 0, []
for _ in range(trials):
    Y = outcomes[rng.integers(0, 4, size=400)]
    mu_hat = Y.mean(axis=0)
    M_hat = Y.T @ Y / 400
    ok = np.abs(mu_hat).max() < e1 and np.abs(M_hat - Sigma).max() < e2
    inside += ok
    errors.append(np.linalg.norm(M_hat - np.outer(mu_hat, mu_hat) - Sigma, 2))
errors = np.array(errors)
print(f"{trials} simulated samples of n = 400: all entry bounds held in {inside} of them")
print(f"guaranteed share: at least {1 - alpha:.2f}; observed share: {inside / trials:.4f}")
print(f"actual operator error: median {np.median(errors):.4f}, largest {errors.max():.4f}; delta = {delta:.4f}")

print("how delta shrinks with n (gap g = 3):")
for n in (100, 400, 10_000, 100_000, 1_000_000):
    _, _, dl = thresholds(d, B, n, alpha)
    verdict = "inapplicable (delta >= g)" if dl >= 3 else ("trivial (bound >= 1)" if dl / (3 - dl) >= 1
                                                           else f"sine <= {dl / (3 - dl):.4f}")
    print(f"  n = {n:>9,}: delta = {dl:8.4f}   {verdict}")
```
<!-- out:071-18 -->
```text
n = 400: e1 = 0.4779, e2 = 1.5285, delta = 8.7916
tail bound per mean entry   = 0.012500  (alpha / (2 d)   = 0.012500)
tail bound per moment entry = 0.006250  (alpha / (2 d^2) = 0.006250)
union bound: 2 * 0.012500 + 4 * 0.006250 = 0.050000
2000 simulated samples of n = 400: all entry bounds held in 2000 of them
guaranteed share: at least 0.95; observed share: 1.0000
actual operator error: median 0.0712, largest 0.3706; delta = 8.7916
how delta shrinks with n (gap g = 3):
  n =       100: delta =  17.5833   inapplicable (delta >= g)
  n =       400: delta =   8.7916   inapplicable (delta >= g)
  n =    10,000: delta =   1.7583   trivial (bound >= 1)
  n =   100,000: delta =   0.5560   sine <= 0.2275
  n = 1,000,000: delta =   0.1758   sine <= 0.0623
```

- `thresholds(d, B, n, alpha)` returns `e₁`, `e₂` and `δ` from the formulas. `math.log` is the natural logarithm.
- `tail1` and `tail2` substitute the thresholds back into the two tail bounds; they print `0.012500` and `0.006250`, the intended slices, and the union bound line adds them to `0.050000`.
- The loop simulates 2000 samples of size 400. For each one, `ok` is `True` when every mean entry and every moment entry is inside its allowance (`mu` is zero and `M` equals `Sigma` for this population). `inside += ok` counts them: Python treats `True` as 1.
- `errors` collects the actual operator-norm error of `Σ̂_n` for each sample.
- The final loop prints `δ` for five sample sizes and classifies the result against the gap `g = 3` using the angle bound of a later section.

Read the output. The guarantee was "at least 95 percent of samples"; the simulation found 100 percent (2000 of 2000). The guarantee is true and far from tight. The actual error had median 0.0712 and never exceeded 0.3706, while `δ ≈ 8.7916` (four decimal places). And `δ` falls like `1/√n`: multiplying `n` by 100 (from 100 to 10,000, or from 10,000 to 1,000,000) divides `δ` by 10.

**Picture.**

![Log-log plot of covariance error against sample size from 100 to 1,000,000. A solid line with squares, the Hoeffding budget, falls from about 18 to 0.18. A dashed line with triangles, the largest actual error in 300 simulations, and a dotted line with circles, the median actual error, run parallel to it about two orders of magnitude lower. Horizontal lines mark the gap 3 and half the gap 1.5.](../../figures/071_budget_by_n.png)

Look first at the three falling lines: they are parallel. On axes that are both logarithmic a quantity proportional to `1/√n` is a straight line of slope `−1/2`, so all three fall at that rate. The horizontal axis is the sample size; the vertical axis is the operator-norm error. Squares are the guaranteed budget `δ`; triangles are the largest error seen in 300 simulated samples; circles are the median error. The two horizontal lines are the gap `g = 3` and half the gap. Conclude: the budget crosses below `g/2` only after about `n = 14,000`, while the real errors were below `g/2` from the first sample size on. The theorem is safe and conservative; it is not a description of typical behaviour.

**Common mistake.** Repeating rows to raise `n`. Take 4 observations and copy each one 100 times. The table has 400 rows, and the formula for `e₁` with `n = 400` gives `0.4779`. The 400 rows are not independent: once you know the first copy you know the other 99. The theorem's hypothesis (iid) fails, so the bound for `n = 400` has not been earned; the honest sample size is 4, for which `e₁ = 3√(2 ln 160/4) ≈ 4.779`, ten times larger. How to notice: ask how the rows were produced, not how many there are. Repair: use the number of independent draws. Token positions inside one prompt, or prompts made from one template, raise the same question.

**Why a researcher cares.** The same two tools, a concentration inequality for each quantity and a union bound over all quantities examined, are behind every correction for looking at many things at once. The main tutorial applies them to evaluation in [Chapter 63](../../../tutorial/63_evaluating_research_claims.md), whose multiple-comparison methods (Bonferroni and others) are union bounds over hypotheses. Here `d²` counts raw-second-moment entries. Once their matrix-error bound holds, it controls every unit direction in this fixed feature space: `|vᵀEv| ≤ ‖v‖‖Ev‖ ≤ ‖E‖₂ ≤ δ`, with `E = Σ̂_n − Σ`. This is one event for all `v`, including a direction chosen from the sample. Inspecting more directions adds no failure events. Additional feature maps or layers need their own simultaneous error control.

## Account for the n−1 estimator rather than changing a denominator silently

For n>1, S=nΣ̂_n/(n−1), and 055 proves E[S]=Σ under iid finite moments.
Unbiasedness concerns an average over possible samples; it does not bound
one realization's error. To transfer (1), note
S−Σ̂_n=Σ̂_n/(n−1). Exact PSD empirical covariance has

```text
‖Σ̂_n‖₂ ≤ tr(Σ̂_n)
          = (1/n)Σ_i ‖Y_i‖²−‖μ̂‖² ≤ dB².
```

Therefore, on the same concentration event,

```text
‖S−Σ‖₂ ≤ δ + dB²/(n−1).                                (2)
```

S and Σ̂_n have the same eigenvectors because their factor is positive,
although eigenvalues, explained units, and the covariance-error budget
differ. At n=1 the unbiased estimator is undefined, while Σ̂_1=0 is
defined. Calling it zero sample covariance with an n−1 divisor would
silently change the target.

### Step by step: the two divisors, side by side

The section above compares `S` (divisor `n − 1`) with `Σ̂_n` (divisor `n`) and extends the budget to `S`, giving inequality (2).

**Say it aloud.** `S = nΣ̂_n/(n − 1)`, and `‖S − Σ‖₂ ≤ δ + dB²/(n − 1)`.

- Symbol by symbol: "S equals n times sigma hat n, over n minus one"; "the operator norm of S minus sigma is at most delta plus d B squared over n minus one."
- By meaning: "S is the empirical covariance scaled up by n over n minus one. Its distance from the true covariance is at most the distance of the empirical covariance plus the size of that scaling correction."
- `E[S] = Σ`: "the expectation of S equals sigma." By meaning: "averaged over all possible samples, S is exactly right." This is what **unbiased** means.
- How not to say it: "S is unbiased, so it is accurate." Unbiased is a statement about an average over samples. One sample's `S` can be far from `Σ`.

**How to think about it.**

1. What kind of objects? Both are `d` by `d` symmetric matrices computed from the same centred table.
2. How are they related? By one positive number, `n/(n − 1)`. Multiplying a matrix by a positive number multiplies every eigenvalue by that number and leaves every eigenvector where it was.
3. So what is the same and what differs? Same: principal directions, explained variance ratios. Different: the eigenvalues themselves, by the factor `n/(n − 1)`.
4. What would break it? `n = 1`: the divisor `n − 1` is zero and `S` is undefined. `Σ̂_1` is the zero matrix and is defined.
5. What is the **trace**? The sum of the diagonal entries; it equals the sum of the eigenvalues. A **positive semidefinite (PSD)** matrix has all eigenvalues `≥ 0` (lesson 055 shows covariance matrices are PSD). For a PSD matrix the largest eigenvalue, which is its operator norm, is at most the sum of all of them, the trace.

**By hand, every step.**

1. `S = CᵀC/(n − 1)` and `Σ̂_n = CᵀC/n`, so `CᵀC = nΣ̂_n` and `S = nΣ̂_n/(n − 1)`. (Substitute.)
2. `S − Σ̂_n = (n/(n − 1) − 1)Σ̂_n = ((n − (n − 1))/(n − 1))Σ̂_n = Σ̂_n/(n − 1)`. (Common denominator.)
3. `‖Σ̂_n‖₂ ≤ tr(Σ̂_n)`. (PSD: the largest eigenvalue is at most the sum of the nonnegative eigenvalues.)
4. `tr(Σ̂_n) = (1/n)Σ_i ‖Y_i − μ̂‖²`. (The diagonal entry `j` is the average squared deviation of feature `j`; add over `j`.)
5. `= (1/n)Σ_i ‖Y_i‖² − ‖μ̂‖²`. (The identity of the previous part, applied to each diagonal entry: average of squares minus square of the average.)
6. `≤ (1/n)Σ_i ‖Y_i‖² ≤ dB²`. (Drop the nonnegative `‖μ̂‖²`; each of the `d` coordinates of `Y_i` has square at most `B²`.)
7. So `‖S − Σ̂_n‖₂ = ‖Σ̂_n‖₂/(n − 1) ≤ dB²/(n − 1)`. (Steps 2, 3, 6.)
8. `‖S − Σ‖₂ ≤ ‖S − Σ̂_n‖₂ + ‖Σ̂_n − Σ‖₂ ≤ dB²/(n − 1) + δ`. (Triangle inequality; inequality (1) on the event where the entry bounds hold.)

Numbers with `d = 2`, `B = 3`, `n = 101`: `dB²/(n − 1) = 2·9/100 = 18/100 = 9/50`. With `δ = 4/25 = 8/50` the total is `17/50`. These are the last two lines of the lesson's second Python program.

On the five-row table: `S = [[5, 2], [2, 2]]` with eigenvalues 6 and 1; `Σ̂_n = (4/5)S = [[4, 8/5], [8/5, 8/5]]` with eigenvalues `24/5 = 4.8` and `4/5 = 0.8`. Ratio in both cases: `6/7`. Directions in both cases: `(2, 1)/√5` and `(−1, 2)/√5`.

**In Python, line by line.**

<!-- run:071-19 -->
```python
import numpy as np

outcomes = np.array([[1.0, 2.0], [2.2, 0.4], [-2.2, -0.4], [-1.0, -2.0]])
rng = np.random.default_rng(5)
n, d, B = 6, 2, 3.0
Y = outcomes[rng.integers(0, 4, size=n)]
C = Y - Y.mean(axis=0)
Sigma_n = C.T @ C / n
S = C.T @ C / (n - 1)
print("Sigma_hat_n =", np.round(Sigma_n, 4).tolist())
print("S           =", np.round(S, 4).tolist())
print("S equals n / (n - 1) times Sigma_hat_n:", np.allclose(S, n / (n - 1) * Sigma_n))

w_n, V_n = np.linalg.eigh(Sigma_n)
w_s, V_s = np.linalg.eigh(S)
print("eigenvalues of Sigma_hat_n:", np.round(w_n, 4), "  of S:", np.round(w_s, 4),
      "  ratio:", np.round(w_s / w_n, 4))
print("same top direction (up to sign):", np.isclose(abs(V_n[:, -1] @ V_s[:, -1]), 1.0))
print("explained ratio, k = 1:", round(w_n[-1] / w_n.sum(), 6), "and", round(w_s[-1] / w_s.sum(), 6))

op = lambda A: np.linalg.norm(A, 2)
print(f"||S - Sigma_hat_n||_2 = {op(S - Sigma_n):.4f} = ||Sigma_hat_n||_2 / (n - 1) = {op(Sigma_n) / (n - 1):.4f}")
print(f"||Sigma_hat_n||_2 = {op(Sigma_n):.4f} <= trace = {np.trace(Sigma_n):.4f} <= d B^2 = {d * B * B:.1f}")
print(f"allowance d B^2 / (n - 1) = {d * B * B / (n - 1):.4f}")

one = outcomes[:1]
C1 = one - one.mean(axis=0)
print("n = 1: Sigma_hat_1 =", (C1.T @ C1 / 1).tolist())
with np.errstate(invalid="ignore", divide="ignore"):
    print("n = 1: C^T C / (n - 1) =", (C1.T @ C1 / 0).tolist())
```
<!-- out:071-19 -->
```text
Sigma_hat_n = [[2.6356, 1.2267], [1.2267, 1.92]]
S           = [[3.1627, 1.472], [1.472, 2.304]]
S equals n / (n - 1) times Sigma_hat_n: True
eigenvalues of Sigma_hat_n: [1.     3.5556]   of S: [1.2    4.2667]   ratio: [1.2 1.2]
same top direction (up to sign): True
explained ratio, k = 1: 0.780488 and 0.780488
||S - Sigma_hat_n||_2 = 0.7111 = ||Sigma_hat_n||_2 / (n - 1) = 0.7111
||Sigma_hat_n||_2 = 3.5556 <= trace = 4.5556 <= d B^2 = 18.0
allowance d B^2 / (n - 1) = 3.6000
n = 1: Sigma_hat_1 = [[0.0, 0.0], [0.0, 0.0]]
n = 1: C^T C / (n - 1) = [[nan, nan], [nan, nan]]
```

- A sample of `n = 6` rows is drawn from the four-outcome population, small enough that the factor `n/(n − 1) = 1.2` is visible.
- `Sigma_n = C.T @ C / n` and `S = C.T @ C / (n - 1)`; `np.allclose` confirms `S = (n/(n − 1))Σ̂_n` up to rounding.
- `np.linalg.eigh` on each: the eigenvalue ratio is `[1.2 1.2]`, the top directions agree up to sign, and the explained ratio is `0.780488` for both.
- The next three lines evaluate steps 2 to 7: `‖S − Σ̂_n‖₂ ≈ 0.7111` (four decimal places), which equals `‖Σ̂_n‖₂/(n − 1)`; and `3.5556 ≤ 4.5556 ≤ 18.0`.
- The last block uses a single row. `C1` is one row of zeros. Dividing by `n = 1` gives the zero matrix. Dividing by `n − 1 = 0` is shown inside `np.errstate`, which silences the warning: every entry is `nan`.

**Common mistake.** Reporting "sample covariance zero" for a single observation. The program's last line shows what the divisor `n − 1` gives at `n = 1`: `nan` in every entry, because `0/0` has no value. The zero matrix is the answer to a different question (divisor `n`). How to notice: `n − 1 = 0`. Repair: for `n = 1` either report `Σ̂_1 = 0` and say "divisor n", or report that `S` is undefined. Do not switch divisors without saying so.

**Why a researcher cares.** Libraries disagree by default. `np.cov` divides by `n − 1` ("Default normalization (False) is by (N - 1)", source 3). `np.std` divides by `n` unless `ddof=1` is passed ("By default ddof is zero", source 11). scikit-learn's PCA reports variances with "n_samples - 1 degrees of freedom" (source 5). With thousands of rows the factor is invisible. With the 5 to 50 prompts of a typical small interpretability experiment it is a 2 to 25 percent difference in every reported variance, and two people who "computed the same thing" get different numbers. State the divisor.

## Prove an angle bound using a true eigengap

Let Σ have ordered eigenvalues λ₁≥λ₂≥...≥λ_d and unit leading eigenvector
u. For d≥2 assume true gap g=λ₁−λ₂>0, identifying its top line uniquely.
Let Σ̂ be an exact PSD estimate with ‖Σ̂−Σ‖₂≤δ, and let û be any unit
top eigenvector with eigenvalue λ̂₁. Write E=Σ̂−Σ and P=I−uuᵀ. Since
λ̂₁=max_unit vᵀΣ̂v≥uᵀΣ̂u≥λ₁−δ, if g>δ then
λ̂₁−λ₂≥g−δ>0.

Project the estimate's eigenvector equation to the orthogonal complement:

```text
(λ̂₁I−Σ) P û = P E û.
```

P commutes with Σ because u is an eigenvector of the symmetric map.
On u's complement, the spectral basis has eigenvalues at mostλ₂, so
every coefficient of (λ̂₁I−Σ) has magnitude at leastλ̂₁−λ₂. Consequently

```text
(g−δ) ‖P û‖ ≤ ‖(λ̂₁I−Σ)P û‖ ≤ ‖E‖₂ ≤ δ.
```

For the unoriented angle, ‖P û‖=√(1−(uᵀû)²)=sin∠(u,û). We obtain

```text
sin∠(u,û) ≤ min(1, δ/(g−δ)),      g>δ.                  (3)
```

When δ≥g/2 but stillδ<g, the ratio is at least 1 and the estimate gives no
nontrivial angular information. When g≤δ the displayed denominator theorem
is inapplicable; do not show a negative/zero-denominator bound. At d=1 the
sole nonzero coordinate line has no direction choice, so no λ₂/gap formula
is needed. A zero covariance still carries no nonzero spread.

The matrix error bound may have probability 1−α under the preceding model;
on that event (3) is a deterministic consequence for the direction estimated
from that same sample. A rounded eigensolver needs an additional numerical
error analysis before its computed vector can receive this exact certificate.
The theorem does not automatically certify the numerical outputs of 070.

### Step by step: how far the top direction can turn

The section above proves inequality (3): if the estimated covariance is within `δ` of the true one, and the true top eigenvalue is separated from the second by a gap `g > δ`, then the sine of the angle between the true and estimated top directions is at most `δ/(g − δ)`. This part restates the proof with every reason and checks each line with numbers.

**Say it aloud.** `sin∠(u, û) ≤ min(1, δ/(g − δ))`, valid when `g > δ`.

- Symbol by symbol: "the sine of the angle between u and u hat is at most the minimum of one and delta over the quantity g minus delta, for g greater than delta."
- By meaning: "the estimated top direction is tilted away from the true one by an angle whose sine is at most the covariance error divided by what is left of the gap."
- `g = λ₁ − λ₂`: "g equals lambda one minus lambda two", the eigengap of the true covariance.
- `P = I − uuᵀ`: "P equals the identity minus u u transpose"; by meaning, "the matrix that removes the component along u and keeps the rest."
- How not to say it: "the angle is delta over g". The statement is an upper bound on the sine, with `g − δ` in the denominator, and it holds only under the premise `g > δ`.

**How to think about it.**

1. What kind of objects? `u` and `û` are unit vectors, known only up to sign. The angle between two lines through the origin lies between 0 and 90 degrees, so its sine lies between 0 and 1. The sine is `√(1 − (uᵀû)²)`, which does not change if either vector is negated.
2. What is known and what is unknown? In a real problem `Σ`, `u`, `g` are unknown population quantities; `Σ̂`, `û` are computed. The theorem connects them if `δ` and `g` are supplied.
3. What is fixed and what varies? Fix `Σ` (so `u` and `g`). The perturbation `E = Σ̂ − Σ` varies over all symmetric matrices with `‖E‖₂ ≤ δ`. The bound holds for the worst of them.
4. What would break it? `g ≤ δ`: a perturbation of size `δ` can then close the gap completely, and no direction is guaranteed. The next section builds that perturbation.
5. What is the smallest example? `d = 2`. In `d = 1` there is one line and nothing to estimate.
6. What is it not saying? It gives no information about the second direction on its own, nothing about subspaces of dimension two or more, and nothing about a computed eigenvector that carries rounding error.

**By hand, every step.** To show: `(g − δ)‖Pû‖ ≤ δ`. May assume: `Σ` symmetric with eigenvalues `λ₁ ≥ λ₂ ≥ … ≥ λ_d`, unit top eigenvector `u`, gap `g = λ₁ − λ₂ > δ`; `Σ̂` symmetric with `‖Σ̂ − Σ‖₂ ≤ δ`; `û` a unit top eigenvector of `Σ̂` with eigenvalue `λ̂₁`. Write `E = Σ̂ − Σ`.

1. `λ̂₁ = max over unit v of vᵀΣ̂v`. (The previous part on the variance objective, applied to `Σ̂`.)
2. `λ̂₁ ≥ uᵀΣ̂u`. (`u` is one particular unit vector; the maximum is at least its value.)
3. `uᵀΣ̂u = uᵀΣu + uᵀEu = λ₁ + uᵀEu`. (`Σ̂ = Σ + E`; `Σu = λ₁u` and `uᵀu = 1`.)
4. `uᵀEu ≥ −‖E‖₂ ≥ −δ`. (`|uᵀEu| ≤ ‖u‖‖Eu‖ ≤ ‖E‖₂` by Cauchy–Schwarz and the definition of the operator norm.)
5. So `λ̂₁ ≥ λ₁ − δ`, and `λ̂₁ − λ₂ ≥ λ₁ − δ − λ₂ = g − δ > 0`. (This is where `g > δ` is used.)
6. The eigenvector equation of the estimate: `Σ̂û = λ̂₁û`, that is `(Σ + E)û = λ̂₁û`.
7. Rearrange: `(λ̂₁I − Σ)û = Eû`. (Subtract `Σû` from both sides.)
8. Multiply on the left by `P`: `P(λ̂₁I − Σ)û = PEû`.
9. `P` commutes with `Σ`: `PΣ = Σ − uuᵀΣ = Σ − u(Σu)ᵀ = Σ − λ₁uuᵀ`, and `ΣP = Σ − Σuuᵀ = Σ − λ₁uuᵀ`. They are equal. (`Σ` symmetric gives `uᵀΣ = (Σu)ᵀ`; `Σu = λ₁u`.) So `P(λ̂₁I − Σ) = (λ̂₁I − Σ)P`.
10. The displayed equation of the lesson: `(λ̂₁I − Σ)Pû = PEû`. (Steps 8 and 9.)
11. Expand `Pû` in the eigenvectors `u₂, …, u_d` of `Σ` that are perpendicular to `u`: `Pû = Σ_(i≥2) c_i u_i`. (`Pû` has no component along `u`.)
12. `(λ̂₁I − Σ)Pû = Σ_(i≥2) (λ̂₁ − λ_i) c_i u_i`. (Each `u_i` is an eigenvector.) Each factor satisfies `λ̂₁ − λ_i ≥ λ̂₁ − λ₂ ≥ g − δ`. (For `i ≥ 2`, `λ_i ≤ λ₂`; then step 5.)
13. `‖(λ̂₁I − Σ)Pû‖² = Σ_(i≥2) (λ̂₁ − λ_i)² c_i² ≥ (g − δ)² Σ_(i≥2) c_i² = (g − δ)²‖Pû‖²`. (Orthonormal `u_i`: squared length is the sum of squared coefficients.)
14. `‖PEû‖ ≤ ‖Eû‖ ≤ ‖E‖₂‖û‖ ≤ δ`. (A projection does not lengthen a vector; definition of the operator norm; `‖û‖ = 1`.)
15. Combine 10, 13, 14: `(g − δ)‖Pû‖ ≤ δ`, so `‖Pû‖ ≤ δ/(g − δ)`.
16. `‖Pû‖² = ‖û‖² − (uᵀû)² = 1 − (uᵀû)²`. (Pythagoras: `û` is the sum of its component along `u`, of length `|uᵀû|`, and `Pû`.) So `‖Pû‖ = sin∠(u, û)`.
17. A sine is never above 1, hence `sin∠(u, û) ≤ min(1, δ/(g − δ))`.

Numbers: `g = 3`, `δ = 0.3`: `0.3/2.7 = 1/9 ≈ 0.1111`, an angle of at most `arcsin(1/9) ≈ 6.4` degrees. `δ = 1`: `1/2`, at most 30 degrees. `δ = 1.4`: `1.4/1.6 = 0.875`, at most about 61 degrees. `δ = 1.5 = g/2`: `1.5/1.5 = 1`, no information.

Where each hypothesis was used: symmetry of `Σ` in step 9 and for the orthonormal eigenvectors in step 11; `‖E‖₂ ≤ δ` in steps 4 and 14; `g > δ` in step 5; "top eigenvector of `Σ̂`" in step 1.

**In Python, line by line.** NumPy, with the four-outcome population's `Σ` (eigenvalues 4 and 1, `g = 3`, `u = (0.8, 0.6)`).

<!-- run:071-20 -->
```python
import numpy as np

Sigma = np.array([[73.0, 36.0], [36.0, 52.0]]) / 25.0     # eigenvalues 4 and 1, top direction (4, 3)/5
u = np.array([0.8, 0.6])
g = 3.0
rng = np.random.default_rng(2)


def top(A):
    w, V = np.linalg.eigh(A)
    return w[-1], V[:, -1]


for delta in (0.3, 1.0, 1.4):
    worst = 0.0
    for _ in range(2000):
        A = rng.standard_normal((2, 2))
        E = (A + A.T) / 2
        E *= delta / np.linalg.norm(E, 2)                 # now the operator norm of E is exactly delta
        lam_hat, u_hat = top(Sigma + E)
        sine = np.sqrt(max(0.0, 1.0 - (u @ u_hat) ** 2))
        worst = max(worst, sine)
    bound = min(1.0, delta / (g - delta))
    print(f"delta = {delta}: largest sine seen in 2000 perturbations = {worst:.4f}   bound (3) = {bound:.4f}")

A = np.array([[0.2, -0.9], [-0.9, 0.1]])
E = A * (0.3 / np.linalg.norm(A, 2))
lam_hat, u_hat = top(Sigma + E)
P = np.eye(2) - np.outer(u, u)
left = (lam_hat * np.eye(2) - Sigma) @ P @ u_hat
right = P @ E @ u_hat
print("one perturbation, step by step:")
print("  lambda_hat_1 =", round(lam_hat, 6), ">= lambda_1 - delta =", 4 - 0.3)
print("  (lambda_hat I - Sigma) P u_hat =", np.round(left, 6))
print("  P E u_hat                      =", np.round(right, 6))
print("  ||P u_hat|| =", round(float(np.linalg.norm(P @ u_hat)), 6),
      "  sqrt(1 - (u . u_hat)^2) =", round(float(np.sqrt(1 - (u @ u_hat) ** 2)), 6))
print("  (g - delta) ||P u_hat|| =", round(float((g - 0.3) * np.linalg.norm(P @ u_hat)), 6),
      "<= ||left side|| =", round(float(np.linalg.norm(left)), 6), "<= delta = 0.3")
```
<!-- out:071-20 -->
```text
delta = 0.3: largest sine seen in 2000 perturbations = 0.1003   bound (3) = 0.1111
delta = 1.0: largest sine seen in 2000 perturbations = 0.3539   bound (3) = 0.5000
delta = 1.4: largest sine seen in 2000 perturbations = 0.5595   bound (3) = 0.8750
one perturbation, step by step:
  lambda_hat_1 = 3.803174 >= lambda_1 - delta = 3.7
  (lambda_hat I - Sigma) P u_hat = [-0.057148  0.076198]
  P E u_hat                      = [-0.057148  0.076198]
  ||P u_hat|| = 0.033978   sqrt(1 - (u . u_hat)^2) = 0.033978
  (g - delta) ||P u_hat|| = 0.091741 <= ||left side|| = 0.095247 <= delta = 0.3
```

- `top(A)` returns the largest eigenvalue and its unit eigenvector, using `np.linalg.eigh` (ascending order, so index `-1`).
- For each `δ`, 2000 random symmetric matrices are built: `A` random, `(A + A.T) / 2` symmetric, then scaled so that the operator norm is exactly `δ`.
- `sine = np.sqrt(max(0.0, 1.0 - (u @ u_hat) ** 2))` is the sign-invariant sine of step 16; `max(0.0, …)` guards against a tiny negative number from rounding.
- The largest sine seen stays below the bound in every case: `0.1003 ≤ 0.1111`, `0.3539 ≤ 0.5`, `0.5595 ≤ 0.875`.
- The second block fixes one perturbation of norm 0.3 and prints the proof's quantities: `λ̂₁ ≈ 3.803174`, above 3.7 (step 5; six decimal places); the two sides of step 10 as vectors, equal to six decimals; `‖Pû‖` computed two ways (step 16); and the chain of step 15: `0.091741 ≤ 0.095247 ≤ 0.3`.

**Picture.**

![Plot of the sine bound against delta divided by g. A black curve rises from 0 and reaches 1 at delta/g = 0.5, then stays at 1 until delta/g = 1. Three shaded regions with different hatch patterns are labelled USEFUL (delta below g/2), TRIVIAL (between g/2 and g) and INAPPLICABLE (delta at least g). A dashed line with circles shows the largest sine found over a sweep of perturbations: it lies below the black curve in the first region and jumps to 1 immediately after 0.5.](../../figures/071_angle_bound_regions.png)

Look first at the black curve: it is the bound `min(1, δ/(g − δ))`. The horizontal axis is `δ/g`, the error budget as a share of the gap; the vertical axis is the sine of the angle between the true and estimated top lines. The three regions carry different hatching and a text label each. The circles are the largest sine found when a perturbation of that size is swept through 360 orientations. Conclude three things. In the left region the bound is below 1 and the circles lie under it: the theorem is informative. Immediately past `δ/g = 0.5` the circles jump to 1: a perturbation larger than half the gap can make the two eigenvalues cross, so the bound's value of 1 there is not pessimism. In the right region the theorem states nothing.

**Common mistake.** Evaluating `δ/(g − δ)` without checking `g > δ`. With `δ = 0.4`, `g = 0.3` the expression is `0.4/(−0.1) = −4`, and `min(1, −4) = −4`: a negative "bound" on a sine, which a program will print without complaint. How to notice: a sine bound outside `[0, 1]`. Repair: test the premise first and return "inapplicable" when it fails. The program in the next part does this.

**Why a researcher cares.** A PCA eigenvector's stability can be bounded using covariance estimation error and its separating eigengap. Class-mean directions and supervised probes require bounds for their own estimators. For example, give equal probability to `(1, 1), (1, −1), (−1, 1), (−1, −1)` and assign the class by the first coordinate. The covariance is `I`, with gap zero, yet the class means are `(1, 0)` and `(−1, 0)`. Their difference `(2, 0)` defines a unique line. Estimating that nonzero difference is a separate problem from identifying a covariance eigenvector. Yu, Wang and Samworth (2014, source 8) give the standard general form for statisticians: for a population eigenvector `v` and its sample version `v̂`, `sin Θ(v̂, v) ≤ 2‖Σ̂ − Σ‖_op / min(λ_(j−1) − λ_j, λ_j − λ_(j+1))`, with only population gaps in the denominator. For the top direction that is `2δ/g`. The lesson's bound `δ/(g − δ)` is smaller than `2δ/g` exactly when `δ < g/2`, which is the region where it is informative; the cited result covers every eigenvector and whole subspaces, which this lesson does not. In practice, nearly equal eigenvalues can make individual directions sensitive to sampling error. Compare the error budget with the separating gap; closeness alone does not establish actual instability. A story told about "PC2" may not survive a new sample. Report the spectrum next to any direction you interpret.

## Work the gap-collapse failure explicitly

Let Σ=diag(1+g,1), g>0, with top line e₁. Take
E=diag(−g/2,+g/2), which has operator norm g/2. Then
Σ+E=(1+g/2)I: every unit vector is a top eigenvector. Equation (3)
permits sinangle≤1, so it does not select a direction. Even a small absolute
perturbation can destroy uniqueness when the gap is equally small.

With E=diag(−g,+g), normg, the top line of Σ+E is e₂, a 90-degree change.
Now g>δ fails, so the angle theorem supplies no guarantee. With g=0,
the original population itself has no unique top line; reporting error
relative to one arbitrary basis vector misstates what is identifiable.
A stable repeated-eigenvalue subspace statement needs its own gap from
the remaining spectrum and a separately proved subspace theorem.

For example δ=0.1,g=1 gives bound 1/9 on sine; δ=0.1,g=0.15 gives a
ratio 2 and thus only the trivial bound 1; δ=0.1,g=0.1 makes (3) inapplicable.
These are different logical outcomes, even if all numeric entries are finite.

### Step by step: build the perturbation that defeats the estimate

The section above constructs, for a two-dimensional covariance with gap `g`, a perturbation of size `g/2` that removes the top direction's uniqueness and one of size `g` that turns it by 90 degrees. This part does the arithmetic with `g = 1/4` and classifies the three numerical cases of the last paragraph.

**Say it aloud.** `Σ = diag(1 + g, 1)`, `E = diag(−g/2, +g/2)`, `Σ + E = (1 + g/2)I`.

- Symbol by symbol: "sigma equals the diagonal matrix with entries one plus g and one"; "E equals the diagonal matrix with entries minus g over two and plus g over two"; "sigma plus E equals one plus g over two, times the identity."
- By meaning: "take a little variance from the larger direction and give it to the smaller one until they are equal; the result has the same variance in every direction."
- `e₁`, `e₂` here are the coordinate axes `(1, 0)` and `(0, 1)`: "e one, e two". They are unrelated to the entry allowances `e₁`, `e₂` of the earlier sections. The original text uses the same letters for both; the context (vector or number) tells them apart.
- How not to say it: "the direction changed by a small amount because the perturbation was small". The perturbation is small in absolute size and large compared with the gap. Only the comparison with the gap matters.

**How to think about it.**

1. What kind of object is `E`? A symmetric matrix: one possible value of `Σ̂ − Σ`.
2. What is its operator norm? For a diagonal matrix, the largest absolute diagonal entry.
3. What are the eigenvectors of a multiple of the identity? Every nonzero vector: `(cI)v = cv`. So "the top eigenvector" does not exist as a single line.
4. Three different outcomes must be kept apart: a **useful** bound (ratio below 1), a **trivial** bound (the premise holds and the ratio is at least 1, so the theorem says only "sine ≤ 1"), and an **inapplicable** theorem (the premise `g > δ` fails, so nothing is stated).
5. What is it not saying? It does not say such a perturbation will occur. It says that a budget of that size does not exclude it.

**By hand, every step.** `g = 1/4`, `Σ = diag(5/4, 1)`.

1. Half-gap perturbation: `E = diag(−1/8, +1/8)`. Norm: `max(|−1/8|, |1/8|) = 1/8 = g/2`.
2. `Σ + E = diag(5/4 − 1/8, 1 + 1/8) = diag(10/8 − 1/8, 8/8 + 1/8) = diag(9/8, 9/8)`. (Common denominator 8.) Both entries equal `1 + g/2 = 9/8`.
3. Every unit vector is a top eigenvector of `(9/8)I`. Bound (3) with `δ = g/2`: `(g/2)/(g − g/2) = (g/2)/(g/2) = 1`. The theorem allows a sine of 1, in agreement.
4. Whole-gap perturbation: `E = diag(−1/4, +1/4)`, norm `1/4 = g`.
5. `Σ + E = diag(5/4 − 1/4, 1 + 1/4) = diag(1, 5/4)`. The larger entry is now second, so the top eigenvector is `e₂ = (0, 1)`, perpendicular to `e₁`: a 90-degree change, sine 1.
6. Here `δ = g`, so the premise `g > δ` fails and (3) is inapplicable. Do not compute `δ/(g − δ) = (1/4)/0`.
7. A small perturbation for contrast: `E = diag(−1/32, +1/32)`, norm `1/32 = g/8`. `Σ + E = diag(39/32, 33/32)`. The top eigenvector is still `e₁`. Bound: `(1/32)/(1/4 − 1/32) = (1/32)/(7/32) = 1/7`. The actual sine is 0, below the bound.
8. The three cases of the last paragraph. `δ = 0.1, g = 1`: `0.1/0.9 = 1/9`: useful. `δ = 0.1, g = 0.15`: premise `0.15 > 0.1` holds; ratio `0.1/0.05 = 2`; `min(1, 2) = 1`: trivial. `δ = 0.1, g = 0.1`: premise fails: inapplicable.

**In Python, line by line.** Exact fractions, so that "equal" means equal.

<!-- run:071-21 -->
```python
from fractions import Fraction as F

g = F(1, 4)
Sigma = [[1 + g, F(0)], [F(0), F(1)]]


def add(A, B):
    return [[A[i][j] + B[i][j] for j in range(2)] for i in range(2)]


def describe(name, E):
    A = add(Sigma, E)
    norm_E = max(abs(E[0][0]), abs(E[1][1]))            # operator norm of a diagonal matrix
    print(f"{name}: E = diag({E[0][0]}, {E[1][1]}), norm {norm_E};  Sigma + E = diag({A[0][0]}, {A[1][1]})")
    if A[0][0] > A[1][1]:
        print("   top line: e1 (unchanged)")
    elif A[0][0] == A[1][1]:
        print("   tie: every unit vector is a top eigenvector; no single direction is selected")
    else:
        print("   top line: e2, at 90 degrees to e1")
    delta = norm_E
    if delta >= g:
        print(f"   delta = {delta} >= g = {g}: bound (3) is inapplicable")
    else:
        ratio = delta / (g - delta)
        print(f"   delta/(g - delta) = {ratio}; bound on the sine = {min(F(1), ratio)}"
              + ("  (trivial)" if ratio >= 1 else ""))


describe("small", [[-g / 8, F(0)], [F(0), g / 8]])
describe("half the gap", [[-g / 2, F(0)], [F(0), g / 2]])
describe("the whole gap", [[-g, F(0)], [F(0), g]])

for delta, gap in [(F(1, 10), F(1)), (F(1, 10), F(15, 100)), (F(1, 10), F(1, 10))]:
    if gap <= delta:
        print(f"delta = {delta}, g = {gap}: premise g > delta fails -> inapplicable")
    else:
        ratio = delta / (gap - delta)
        print(f"delta = {delta}, g = {gap}: ratio = {ratio} -> sine <= {min(F(1), ratio)}"
              + ("  (trivial bound)" if ratio >= 1 else "  (useful bound)"))
```
<!-- out:071-21 -->
```text
small: E = diag(-1/32, 1/32), norm 1/32;  Sigma + E = diag(39/32, 33/32)
   top line: e1 (unchanged)
   delta/(g - delta) = 1/7; bound on the sine = 1/7
half the gap: E = diag(-1/8, 1/8), norm 1/8;  Sigma + E = diag(9/8, 9/8)
   tie: every unit vector is a top eigenvector; no single direction is selected
   delta/(g - delta) = 1; bound on the sine = 1  (trivial)
the whole gap: E = diag(-1/4, 1/4), norm 1/4;  Sigma + E = diag(1, 5/4)
   top line: e2, at 90 degrees to e1
   delta = 1/4 >= g = 1/4: bound (3) is inapplicable
delta = 1/10, g = 1: ratio = 1/9 -> sine <= 1/9  (useful bound)
delta = 1/10, g = 3/20: ratio = 2 -> sine <= 1  (trivial bound)
delta = 1/10, g = 1/10: premise g > delta fails -> inapplicable
```

- `g = F(1, 4)` is a fraction; with floats, `1.25 - 0.125 == 1 + 0.125` happens to hold, but other values of `g` would not compare exactly. Fractions remove the doubt.
- `add(A, B)` adds two 2 by 2 matrices entry by entry.
- `describe` forms `Σ + E`, computes the norm of the diagonal `E`, and then branches on the three possible orders of the two diagonal entries: greater (top line `e₁`), equal (tie), smaller (top line `e₂`).
- The second `if` tests the premise `delta >= g` first and only then divides. `min(F(1), ratio)` applies the cap at 1.
- The final loop classifies the three `(δ, g)` pairs of the original text as useful, trivial or inapplicable.

**Common mistake.** Reporting an angle between "the" population eigenvector and the estimate when the population has a tie. With `g = 0` every unit vector is a top eigenvector of `Σ`. Pick `u = e₁` and an estimate `û = e₂`; the "error" is 90 degrees. Pick `u = e₂` and the same estimate has error 0. Both choices of `u` are equally valid, so the number means nothing. How to notice: equal population eigenvalues mean a tie. A positive gap below the error budget instead means that this budget does not certify a reliable estimate; it does not erase the unique population line. Repair: at a tie, compare subspaces (the plane spanned by the tied directions), not individual vectors; this needs a gap between the tied group and the rest, and a subspace theorem that this lesson does not prove.

**Why a researcher cares.** An **isotropic** population has covariance `cI` for some nonnegative `c`: every unit direction has variance `c`. Randomness and high dimension do not imply isotropy. Independent fair signs in `Y = (10s₁, s₂, …, s_d)` give covariance `diag(100, 1, …, 1)` and top gap 99 for any `d ≥ 2`. Even an isotropic population can give a sample with widely separated eigenvalues: the four-sign population has covariance `I`, but its possible two-row sample `(1, 1), (−1, −1)` has divisor-`n` covariance `[[1, 1], [1, 1]]`, with eigenvalues 2 and 0. Sample eigenvalue spread depends on the law, sample size and dimension. Isotropy leaves no preferred population top line; it does not prescribe how two sample fits will align. Before interpreting the k-th principal direction of a set of activations, look at the eigenvalues on both sides of it. A zero separating population gap prevents identification of an individual eigenvector line. A positive gap identifies it, even if small; a useful perturbation certificate needs an error budget small relative to every adjacent gap. For the top line this lesson proves the sufficient condition `δ < g/2`. Failure of this condition alone proves neither non-identifiability nor actual instability. For example, `Σ = diag(1.000001, 1)` has a unique top line `(1, 0)` and gap `0.000001`; with `Σ̂ = Σ` and `δ = 0`, its angle error is zero.

## Conditional budget example

For d=2,B=1,n=10000,α=0.05, the formulas give
e₁=√(2ln160/10000) and e₂=√(2ln320/10000). The exact stated δ is
2e₂+4e₁. If a separately known population model supplies gapg=1, evaluate
δ and δ/(1−δ) before deciding whether the bound is useful. If the true gap
is unknown, observing a large sample gap is not the same supplied premise.

If a certified covariance errorδ and exact observed gapĝ=λ̂₁−λ̂₂ are
available,069's PSD eigenvalue consequence gives g≥ĝ−2δ. Hence ĝ>3δ
is sufficient to ensure g>δ and yields the conservative bound
sinangle≤δ/(ĝ−3δ). That bound needs the certifiedδ and an exact or separately
error-controlled observed gap. It is not permission to treat arbitrary
rounded eigenvalues as a population certificate.

### Step by step: evaluate the budget and decide whether it says anything

The section above leaves two calculations to the reader: "evaluate δ and δ/(1−δ) before deciding whether the bound is useful", and the version that starts from an observed gap. This part carries both out.

**Say it aloud.** `e₁ = √(2 ln 160/10000)`, `e₂ = √(2 ln 320/10000)`, `δ = 2e₂ + 4e₁`.

- Symbol by symbol: "e one equals the square root of two times the natural log of one hundred sixty, over ten thousand."
- By meaning: with `d = 2`, `B = 1`, `α = 0.05`, `n = 10000`, these are the per-entry allowances and the matrix budget that hold for at least 95 percent of samples.
- `g ≥ ĝ − 2δ`: "g is at least g hat minus two delta." By meaning: "the true gap is at least the observed gap minus twice the covariance error budget."
- `ĝ > 3δ`: "g hat is greater than three delta", the condition under which the observed-gap route gives a conclusion.
- How not to say it: "the sample gap is large, so the direction is reliable". An observed gap is evidence about the true gap only together with a certified `δ`.

**How to think about it.**

1. Where do 160 and 320 come from? `4d/α = 8/0.05 = 160` and `4d²/α = 16/0.05 = 320`.
2. Where do the coefficients 2 and 4 come from? `δ = d e₂ + 2dB e₁` with `d = 2`, `B = 1`: `2e₂ + 4e₁`.
3. Which premise is supplied and which is computed? `δ` is computed from `d, B, n, α`. The gap `g = 1` is supplied by "a separately known population model". The theorem needs both.
4. Why can each eigenvalue move by at most `δ`? Lesson 069 proves that singular values move by at most the operator norm of the perturbation; for PSD matrices the eigenvalues are the singular values. So `|λ̂_i − λ_i| ≤ δ` for each `i`.
5. What is the observed-gap route? If only `ĝ = λ̂₁ − λ̂₂` is known, bound the true gap from below, then use (3).

**By hand, every step.**

1. `ln 160 ≈ 5.075174`. `2 × 5.075174 = 10.150348`. Divide by `10000`: `0.0010150348`. Square root: `e₁ ≈ 0.031860`. (A calculator is needed for the logarithm and the root; check: `0.03186² ≈ 0.001015`.)
2. `ln 320 ≈ 5.768321`. `2 × 5.768321 = 11.536642`. Divide by `10000`: `0.0011536642`. Square root: `e₂ ≈ 0.033966`.
3. Keep the unrounded thresholds: `δ = 2√(2 ln 320/10000) + 4√(2 ln 160/10000) ≈ 0.195370` (six decimal places). Rounding each threshold first gives the different sum `2(0.033966) + 4(0.031860) = 0.195372`.
4. Premise: is `g = 1` greater than `δ ≈ 0.1954`? Yes; the gap exceeds the unrounded budget too.
5. `δ/(g − δ) ≈ 0.242807` (six decimal places, using the unrounded `δ`). The displayed intermediate fraction is `0.195370/0.804630`. This is below 1: a useful bound.
6. As an angle: `arcsin(0.242807) ≈ 14.05` degrees. With 10,000 independent bounded observations in two dimensions and a gap equal to `B²` (one squared feature unit), the theorem gives an angle bound of about 14.05 degrees on its high-probability event.
7. The observed-gap route. Each eigenvalue moves by at most `δ`, so `λ₁ ≥ λ̂₁ − δ` and `λ₂ ≤ λ̂₂ + δ`. (Point 4 above.)
8. Subtract: `g = λ₁ − λ₂ ≥ (λ̂₁ − δ) − (λ̂₂ + δ) = ĝ − 2δ`.
9. To use (3) we need `g > δ`. It is enough that `ĝ − 2δ > δ`, that is `ĝ > 3δ`.
10. Then `g − δ ≥ ĝ − 3δ > 0`, so `δ/(g − δ) ≤ δ/(ĝ − 3δ)`. (A smaller positive denominator gives a larger fraction.)
11. Numbers: `ĝ = 0.8`, `δ = 0.1`. True gap at least `0.8 − 0.2 = 0.6`. `ĝ > 3δ` is `0.8 > 0.3`: true. Bound: `0.1/(0.8 − 0.3) = 0.1/0.5 = 0.2`.
12. Other observed gaps with `δ = 0.1`: `ĝ = 0.4` gives `0.1/0.1 = 1`, trivial. `ĝ = 0.3` is not above `3δ`: no conclusion. `ĝ = 0.2`: no conclusion.
13. Check of step 11 against the direct route: with the true gap known only to be at least 0.6, (3) gives `0.1/(0.6 − 0.1) = 0.2`. The same number, as it must be.

**In Python, line by line.**

<!-- run:071-22 -->
```python
import math
from fractions import Fraction as F

d, B, n, alpha = 2, 1.0, 10_000, 0.05
e1 = B * math.sqrt(2 * math.log(4 * d / alpha) / n)
e2 = B * B * math.sqrt(2 * math.log(4 * d * d / alpha) / n)
delta = d * e2 + 2 * d * B * e1
print(f"4d/alpha = {4 * d / alpha:.0f}, ln = {math.log(4 * d / alpha):.6f};  4d^2/alpha = {4 * d * d / alpha:.0f},"
      f" ln = {math.log(4 * d * d / alpha):.6f}")
print(f"e1 = {e1:.6f}   e2 = {e2:.6f}")
print(f"delta = 2 e2 + 4 e1 = {delta:.6f}")
gap = 1.0
print(f"supplied gap g = {gap}: g > delta is {gap > delta}; delta / (g - delta) = {delta / (gap - delta):.6f}")
print(f"angle bound: at most {math.degrees(math.asin(delta / (gap - delta))):.2f} degrees")

delta_c, gap_hat = F(1, 10), F(8, 10)
gap_low = gap_hat - 2 * delta_c
print(f"observed gap {gap_hat}, certified delta {delta_c}: true gap >= {gap_hat} - 2 * {delta_c} = {gap_low}")
print(f"observed gap > 3 delta: {gap_hat > 3 * delta_c};  sine <= delta / (observed gap - 3 delta) ="
      f" {delta_c / (gap_hat - 3 * delta_c)}")
for gh in (F(8, 10), F(4, 10), F(3, 10), F(2, 10)):
    if gh > 3 * delta_c:
        r = delta_c / (gh - 3 * delta_c)
        print(f"  observed gap {gh}: ratio {r} -> sine <= {min(F(1), r)}")
    else:
        print(f"  observed gap {gh}: not above 3 delta = {3 * delta_c} -> no conclusion from this route")
```
<!-- out:071-22 -->
```text
4d/alpha = 160, ln = 5.075174;  4d^2/alpha = 320, ln = 5.768321
e1 = 0.031860   e2 = 0.033966
delta = 2 e2 + 4 e1 = 0.195370
supplied gap g = 1.0: g > delta is True; delta / (g - delta) = 0.242807
angle bound: at most 14.05 degrees
observed gap 4/5, certified delta 1/10: true gap >= 4/5 - 2 * 1/10 = 3/5
observed gap > 3 delta: True;  sine <= delta / (observed gap - 3 delta) = 1/5
  observed gap 4/5: ratio 1/5 -> sine <= 1/5
  observed gap 2/5: ratio 1 -> sine <= 1
  observed gap 3/10: not above 3 delta = 3/10 -> no conclusion from this route
  observed gap 1/5: not above 3 delta = 3/10 -> no conclusion from this route
```

- The first block evaluates steps 1 to 6 with `math.log`, `math.sqrt` and `math.asin`; `math.degrees` converts radians to degrees.
- `gap > delta` is tested and printed before the division.
- The second block uses fractions for `δ = 1/10` and `ĝ = 8/10`, so the results print as `3/5` and `1/5` exactly.
- The loop walks four observed gaps and prints either a bound or "no conclusion from this route". The test `gh > 3 * delta_c` comes first; the division happens only inside the branch where it is valid.

**Common mistake.** Using a library's tolerance as `δ`. An eigenvalue routine may stop when a residual is below `10⁻¹²`. That number describes the arithmetic of the routine on the matrix it was given. It says nothing about how far the sample covariance is from the population covariance, which is what `δ` in this section means. Substituting it into `δ/(ĝ − 3δ)` gives a tiny, meaningless "bound". How to notice: ask where `δ` came from; if no sampling model and no sample size entered its computation, it is not this `δ`. Repair: obtain `δ` from a stated model (as in the previous sections) or do not claim a population direction.

**Why a researcher cares.** The pattern of this section is the pattern of an honest uncertainty statement: (a) a model, stated before looking; (b) a budget computed from the model; (c) a premise check; (d) a conclusion that may be "useful", "trivial" or "none". Most published PCA figures of model activations stop before (a). That does not make them wrong; it makes them descriptions of one sample. Marks and Tegmark (2023, source 9) present PCA plots as one of three lines of evidence, and add probes that transfer between datasets and interventions on the forward pass, because the plot alone does not establish what the direction is.

## Browser experiment contract

The planned071 lab uses a finite four-outcome law: independent fair signs
multiply fixed spreads(a,b), then a fixed planar rotation. Its population
mean is zero and covariance is Rdiag(a²,b²)Rᵀ. BoundB=a+b covers every
coordinate. Selected outcome counts define an observed empirical table,
training mean/covariance and a frozen held-out transform. Every count table
is a possible iid realization, but selecting it manually is not random
sampling. Confidence remains conditional on the stipulated iid acquisition
model; deliberately rare tables can fall outside the guaranteed event.

The experiment must show actual toy covariance discrepancy beside δ,
supplied true gap, conditional angle bound, realized sign-invariant direction
error when identifiable, and explicit repeated/zero-mode failures. Its
bounded analytic2D eigencalculation does not implement general numerical
SVD/PCA, and printed results are rounded illustrations rather than rigorous
machine enclosures. Canonical reading routes must survive every control
rerender and retain these full source proofs and solutions.

### Step by step: the four-outcome law, run as an experiment

The section above is a specification for an interactive lab: a four-outcome law, selected outcome counts, and the quantities the lab must show. This part runs that law in Python and draws what the uncertainty of an estimated direction looks like.

**Say it aloud.** "Independent fair signs multiply fixed spreads a and b, then a fixed planar rotation. The population covariance is R diag(a squared, b squared) R transpose. The bound B equals a plus b covers every coordinate."

- By meaning: the law has exactly four possible rows, the corners of a rotated rectangle with half-sides `a` and `b`. Its long axis is the true top direction when `a > b`.
- "Selecting a count table manually is not random sampling": choosing how many times each outcome appears is allowed as an exploration, but the 95 percent statement is about tables produced by random draws.

**How to think about it.**

1. What kind of object is a sample here? A list of `n` rows, each one of the four outcomes. It is fully described by four counts that add to `n`.
2. What is known exactly? Everything about the population: `μ = 0`, `Σ = R diag(a², b²)Rᵀ`, top direction `u = (4/5, 3/5)`, gap `g = a² − b²`. With `a = 2, b = 1` these were computed by hand two parts ago: `Σ = [[73/25, 36/25], [36/25, 52/25]]`, `g = 3`.
3. What varies from sample to sample? The counts, and with them `μ̂`, `Σ̂_n` and the fitted first direction `v̂₁`.
4. How do you see the variation? **Resample, re-fit, draw.** Draw a new sample of `n` rows from the law, fit PCA, draw the first direction as a line through the origin. Repeat many times. The bundle of lines is called a fan here. A narrow fan means the direction is well determined at this `n`; a wide fan means it is not.
5. What controls the width? The sample size `n` and the gap `g`, as bound (3) says: error over gap.
6. What if you have one sample and cannot draw new ones from the law? You can redraw rows from your own sample with replacement and re-fit. That is called the **bootstrap** (Efron, 1979; see Sources). Sampling with replacement can duplicate some rows and omit others, so their counts change. Merely permuting the rows keeps every count, the mean and the covariance unchanged; that cannot measure this sensitivity. For example, drawing row indices `(0, 0, 2)` from a three-row table repeats row 0 and omits row 1. The original text states that this lesson does not establish bootstrap inference; the fan from a bootstrap is a diagnostic, not a certificate.

**By hand, every step.** Why `B = a + b` covers every coordinate, and why the true gap is `a² − b²`.

1. An outcome is `R(s₁a, s₂b)ᵀ`. Its first coordinate is `(4/5)s₁a − (3/5)s₂b`. (First row of `R`.)
2. Its size is at most `(4/5)a + (3/5)b`. (Triangle inequality; `|s₁| = |s₂| = 1`.)
3. `(4/5)a + (3/5)b ≤ a + b`. (`4/5 ≤ 1` and `3/5 ≤ 1`, with `a, b ≥ 0`.) The second coordinate is handled the same way. So `B = a + b` is a valid bound for any rotation, because the entries of a rotation matrix have size at most 1.
4. With `a = 2`, `b = 1`: the bound gives 3; the actual largest coordinate is `(4/5)(2) + (3/5)(1) = 11/5 = 2.2`.
5. Before rotation the two coordinates are `s₁a` and `s₂b`: independent, mean zero, variances `a²` and `b²` (a fair sign times `a` has square `a²` always). Covariance `diag(a², b²)`.
6. Rotating the vector by `R` turns the covariance into `R diag(a², b²)Rᵀ`. (For `Y = RW`, `E[YYᵀ] = R E[WWᵀ] Rᵀ`: constants come out of an expectation.)
7. `R` is orthogonal, so the eigenvalues are still `a²` and `b²`, and the eigenvectors are the columns of `R`. Gap: `a² − b²`. For `(2, 1)`: 3. For `(1.1, 1)`: `1.21 − 1 = 0.21`.

**In Python, line by line.** NumPy. A **90th percentile** is a threshold intended to put about 90 percent of measured angles at or below it; ties can put more there. NumPy's default interpolates between adjacent sorted values (Sources, item 18). For angles `1, 2, …, 10` degrees it gives `9.1` degrees: nine of the ten are at or below it. This describes the measured angles, not a population guarantee.

<!-- run:071-23 -->
```python
import numpy as np


def make_law(a, b):
    """The four-outcome law: fair signs times spreads (a, b), rotated by the 3-4-5 rotation."""
    R = np.array([[0.8, -0.6], [0.6, 0.8]])
    raw = np.array([[a, b], [a, -b], [-a, b], [-a, -b]])
    return raw @ R.T


def first_direction(Y):
    C = Y - Y.mean(axis=0)
    _, _, Vt = np.linalg.svd(C, full_matrices=False)
    return Vt[0]


u = np.array([0.8, 0.6])
rng = np.random.default_rng(1)
for a, b in [(2.0, 1.0), (1.1, 1.0)]:
    outcomes = make_law(a, b)
    for n in (20, 200):
        angles = []
        for _ in range(500):
            Y = outcomes[rng.integers(0, 4, size=n)]
            v = first_direction(Y)
            cosine = min(1.0, abs(float(u @ v)))          # sign-invariant
            angles.append(np.degrees(np.arccos(cosine)))
        q = np.percentile(angles, [50, 90, 100])
        print(f"spreads ({a}, {b}), gap {a * a - b * b:.2f}, n = {n:3d}:"
              f" angle to the true line: median {q[0]:5.2f}, 90th percentile {q[1]:5.2f}, largest {q[2]:5.2f} degrees")

outcomes = make_law(2.0, 1.0)
Y = outcomes[rng.integers(0, 4, size=20)]
fitted = first_direction(Y)
boot = []
for _ in range(500):
    rows = rng.integers(0, 20, size=20)                   # 20 row numbers drawn with replacement
    v = first_direction(Y[rows])
    boot.append(np.degrees(np.arccos(min(1.0, abs(float(fitted @ v))))))
print(f"one sample of 20, re-fitted on 500 resamples of its own rows:"
      f" median angle to its own fit {np.median(boot):.2f}, 90th percentile {np.percentile(boot, 90):.2f} degrees")
print(f"that sample's own angle to the true line: {np.degrees(np.arccos(abs(float(u @ fitted)))):.2f} degrees")
```
<!-- out:071-23 -->
```text
spreads (2.0, 1.0), gap 3.00, n =  20: angle to the true line: median  7.10, 90th percentile 14.04, largest 23.27 degrees
spreads (2.0, 1.0), gap 3.00, n = 200: angle to the true line: median  1.88, 90th percentile  4.22, largest  8.54 degrees
spreads (1.1, 1.0), gap 0.21, n =  20: angle to the true line: median 28.49, 90th percentile 39.80, largest 90.00 degrees
spreads (1.1, 1.0), gap 0.21, n = 200: angle to the true line: median 12.49, 90th percentile 25.13, largest 34.89 degrees
one sample of 20, re-fitted on 500 resamples of its own rows: median angle to its own fit 5.83, 90th percentile 13.50 degrees
that sample's own angle to the true line: 1.56 degrees
```

- `make_law(a, b)` builds the four outcomes: `raw` holds the four sign combinations times the spreads, and `raw @ R.T` rotates each row (a row vector times `Rᵀ` is the rotated row).
- `first_direction(Y)` centres with the sample's own mean (this is a fit, so that is correct here) and returns the first row of `Vt`.
- The double loop runs two laws (gap 3.00 and gap 0.21) and two sample sizes (20 and 200). For each, 500 fresh samples are drawn with `rng.integers(0, 4, size=n)`.
- `cosine = min(1.0, abs(float(u @ v)))` is the sign-invariant cosine of the angle between the fitted line and the true line; `min(1.0, …)` guards `arccos` against a value like `1.0000000002`.
- `np.percentile(angles, [50, 90, 100])` returns the median, the 90th percentile and the largest angle.
- The last block is the bootstrap: one sample `Y` of 20 rows; `rng.integers(0, 20, size=20)` draws 20 row numbers with replacement; `Y[rows]` is the resampled table; its first direction is compared with the original fit `fitted`.

Read the output. With gap 3 and `n = 20` the fitted line is typically 7 degrees from the truth; with `n = 200`, about 2 degrees. Ten times the data divided the typical angle by about 3.8, close to `√10 ≈ 3.16`. With gap 0.21 the typical angle at `n = 20` is 28 degrees, and one of the 500 samples gave a direction 90 degrees from the truth. The bootstrap line shows the caution in point 6: this particular sample's fit was 1.56 degrees from the truth, while its bootstrap resamples spread by a median of 5.83 degrees around the fit. The bootstrap spread describes how sensitive the fit is to the rows; it is not the error of this fit, which you cannot know without the population.

**Picture.**

![Four panels in a two by two grid. Each shows the four possible outcomes as orange circles, the true top line as a thick dashed black line, and 60 thin blue lines, the first directions fitted to 60 fresh samples. Top row, spreads (2,1): a moderate fan at n = 20 (median 6.9 degrees) and a tight bundle at n = 200 (median 2.0 degrees). Bottom row, spreads (1.1,1): lines spread over almost all directions at n = 20 (median 32.9 degrees) and a wide fan at n = 200 (median 11.1 degrees).](../../figures/071_direction_fan.png)

Look first at the top-left panel. The four orange circles are the only rows the law can produce. The thick dashed line is the true top direction `(4, 3)/5`. Each thin line is the first principal direction fitted to one fresh sample of 20 rows. The axes are the two features. Move right: with 200 rows per sample the fan closes. Move down: with spreads `(1.1, 1)` the rectangle of outcomes is almost a square, the gap is 0.21, and at `n = 20` the fitted lines point almost anywhere. Conclude: an estimated direction comes with a fan, and the fan's width is set by the sample size and the eigengap. A single PCA plot shows one line from the fan. (The medians in the panel titles come from the figure's own 60 samples per panel, so they differ a little from the 500-sample medians printed above.)

**Common mistake.** Judging stability from one fit. One sample from the bottom-left panel gives one line, drawn as confidently as any other. Nothing in a single fit warns you. How to notice: you cannot, from one fit. Repair: re-fit on fresh samples if you can generate them (new prompts, new seeds); otherwise re-fit on bootstrap resamples and on disjoint halves of the data, report the spread of the direction (the sign-invariant angle), and report the gap `λ̂₁ − λ̂₂` beside it.

**Why a researcher cares.** In interpretability work the "sample" is a set of prompts, and a direction found by PCA is one draw from a fan whose width nobody has shown you. Two checks are cheap: split the prompts in two disjoint halves, fit on each, and report the angle between the two first directions; and report the first few eigenvalues so that a reader can see the gaps. A direction that moves by 30 degrees between halves should not carry a name.

## Exact Python calculations

These staged examples make exact independent calculations for the frozen
transform and a conditional supplied-entry-error budget. They do not run a
general SVD or infer iid acquisition from a finite table.

```python
from fractions import Fraction as F

training_mean = [F(10), F(-2)]
heldout = [F(13), F(-1)]
centered = [x - mean for x, mean in zip(heldout, training_mean)]
projection = [[F(1, 2), F(1, 2)], [F(1, 2), F(1, 2)]]
displacement = [sum(p * x for p, x in zip(row, centered)) for row in projection]
reconstructed = [mean + x for mean, x in zip(training_mean, displacement)]
residual = [x - y for x, y in zip(heldout, reconstructed)]
print("centered", [str(x) for x in centered])
print("reconstructed", [str(x) for x in reconstructed])
print("squared residual", str(sum(x*x for x in residual)))
print("training mean", [str(x) for x in training_mean])
```

Expected output:

```text
centered ['3', '1']
reconstructed ['12', '0']
squared residual 2
training mean ['10', '-2']
```

The projection is v₁v₁ᵀ for v₁=(1,1)/√2, so rational entries suffice even
though the unit vector and score include√2. The training mean remains
unchanged and no fitting operation uses the held-out point.

```python
from fractions import Fraction as F

d, B, n = 2, F(3), 101
e1, e2, gap = F(1, 100), F(1, 50), F(1)
delta = d*e2 + 2*d*B*e1
correction = d*B*B/(n-1)
print("conditional empirical budget", str(delta))
print("conditional sine bound", str(delta/(gap-delta)))
print("unbiased divisor allowance", str(correction))
print("conditional unbiased budget", str(delta+correction))
```

Expected output:

```text
conditional empirical budget 4/25
conditional sine bound 4/21
unbiased divisor allowance 9/50
conditional unbiased budget 17/50
```

Here e₁,e₂ are supplied hypothetical simultaneous entry bounds. They are
not the numerical Hoeffding values for n=101,α=0.05. A probability claim
needs its own valid connection to those hypotheses. This deliberate
separation prevents an exact arithmetic example from inventing a statistical
certificate.

### Step by step: read the two exact programs line by line

The section above gives two programs that use exact fractions. Here each is repeated in the checker's format, so that its output is verified whenever this lesson is checked, and then read line by line.

**Say it aloud.** First program: "the held-out row minus the training mean is three, one; the projection matrix applied to it gives two, two; adding the training mean gives twelve, zero; the squared residual is two." Second program: "delta equals d times e two plus two d B times e one, which is four twenty-fifths; the sine bound is delta over gap minus delta, four twenty-firsts; the divisor allowance is d B squared over n minus one, nine fiftieths; their sum is seventeen fiftieths."

**How to think about it.**

1. Why fractions? The checks are identities between rational numbers. Exact arithmetic makes "equal" mean equal, with no tolerance to choose.
2. Why does the first program need no square root? The direction `(1, 1)/√2` enters only through the projector `v₁v₁ᵀ`, whose entries are `1/2`.
3. What does each program not do? Neither fits anything. The first is handed a training mean and a projector. The second is handed `e₁` and `e₂`. The text after the second program stresses that these `e₁, e₂` are "supplied hypothetical" values and not Hoeffding thresholds.
4. How far are they from Hoeffding thresholds? For `d = 2`, `B = 3`, `n = 101`, `α = 0.05` the formulas give `e₁ = 3√(2 ln 160/101) ≈ 0.951` and `e₂ = 9√(2 ln 320/101) ≈ 3.042`, about 95 and 152 times the supplied `1/100` and `1/50`. The example's numbers were chosen to make the arithmetic readable.

**By hand, every step.** First program.

1. `centered`: `13 − 10 = 3` and `−1 − (−2) = −1 + 2 = 1`. Result `(3, 1)`.
2. `displacement`, first entry: `(1/2)(3) + (1/2)(1) = 3/2 + 1/2 = 2`. Second entry: the second row of the projector is the same, so also `2`. Result `(2, 2)`.
3. `reconstructed`: `10 + 2 = 12` and `−2 + 2 = 0`. Result `(12, 0)`.
4. `residual`: `13 − 12 = 1` and `−1 − 0 = −1`. Squared length `1² + (−1)² = 2`.
5. Check: the residual `(1, −1)` is perpendicular to `(1, 1)`: `1 − 1 = 0`.

Second program.

6. `delta = d*e2 + 2*d*B*e1 = 2(1/50) + 2·2·3·(1/100) = 2/50 + 12/100 = 4/100 + 12/100 = 16/100 = 4/25`.
7. `delta/(gap − delta) = (4/25)/(1 − 4/25) = (4/25)/(21/25) = 4/21`. (Dividing by a fraction multiplies by its reciprocal; the 25s cancel.) The premise `gap > delta` holds: `1 > 4/25`.
8. `correction = d*B*B/(n − 1) = 2·9/100 = 18/100 = 9/50`.
9. `delta + correction = 4/25 + 9/50 = 8/50 + 9/50 = 17/50`.
10. Check in decimals: `0.16 + 0.18 = 0.34 = 17/50`.

**In Python, line by line.** The first program, unchanged.

<!-- run:071-24 -->
```python
from fractions import Fraction as F

training_mean = [F(10), F(-2)]
heldout = [F(13), F(-1)]
centered = [x - mean for x, mean in zip(heldout, training_mean)]
projection = [[F(1, 2), F(1, 2)], [F(1, 2), F(1, 2)]]
displacement = [sum(p * x for p, x in zip(row, centered)) for row in projection]
reconstructed = [mean + x for mean, x in zip(training_mean, displacement)]
residual = [x - y for x, y in zip(heldout, reconstructed)]
print("centered", [str(x) for x in centered])
print("reconstructed", [str(x) for x in reconstructed])
print("squared residual", str(sum(x*x for x in residual)))
print("training mean", [str(x) for x in training_mean])
```
<!-- out:071-24 -->
```text
centered ['3', '1']
reconstructed ['12', '0']
squared residual 2
training mean ['10', '-2']
```

- `from fractions import Fraction as F`: exact rationals under the name `F`.
- `training_mean = [F(10), F(-2)]` and `heldout = [F(13), F(-1)]`: two lists of two fractions. The training mean is given, not computed from the held-out row.
- `centered = [x - mean for x, mean in zip(heldout, training_mean)]`: `zip` pairs the entries of the two lists; the comprehension subtracts each pair. Say: "centered is x minus mean, for x and mean paired from heldout and training mean."
- `projection` is the 2 by 2 projector, written as a list of rows.
- `displacement = [sum(p * x for p, x in zip(row, centered)) for row in projection]`: for each row of the projector, multiply entries with `centered` and add. This is the matrix-times-vector product written with loops.
- `reconstructed` adds the training mean back, entry by entry. `residual` subtracts the reconstruction from the held-out row.
- `str(x)` turns a `Fraction` into text such as `'3'`, so the lists print without the word `Fraction`.
- The last line prints the training mean again: it is unchanged, which is the point of a frozen transform.

The second program, unchanged.

<!-- run:071-25 -->
```python
from fractions import Fraction as F

d, B, n = 2, F(3), 101
e1, e2, gap = F(1, 100), F(1, 50), F(1)
delta = d*e2 + 2*d*B*e1
correction = d*B*B/(n-1)
print("conditional empirical budget", str(delta))
print("conditional sine bound", str(delta/(gap-delta)))
print("unbiased divisor allowance", str(correction))
print("conditional unbiased budget", str(delta+correction))
```
<!-- out:071-25 -->
```text
conditional empirical budget 4/25
conditional sine bound 4/21
unbiased divisor allowance 9/50
conditional unbiased budget 17/50
```

- `d, B, n = 2, F(3), 101` assigns three names at once. `B` is a fraction so that later divisions stay exact.
- `e1, e2, gap = F(1, 100), F(1, 50), F(1)`: the supplied entry allowances and the supplied gap.
- `delta = d*e2 + 2*d*B*e1`: inequality (1). Python multiplies before adding, as in mathematics.
- `correction = d*B*B/(n-1)`: the extra allowance of inequality (2). `B*B` is `B²`; `n-1` is 100.
- The four `print` lines show `4/25`, `4/21`, `9/50`, `17/50`, the values of steps 6 to 9.

**Common mistake.** Reading the second program's output as a statistical guarantee. The program never mentions `α`, never checks that `e₁, e₂` hold with any probability, and never tests `gap > delta` before dividing (it happens to hold). If you change `gap` to `F(1, 10)` the program prints a "sine bound" of `(4/25)/(1/10 − 4/25) = −8/3`: a negative number, with no error. How to notice: a sine bound outside `[0, 1]`. Repair: test the premise, as the program in the gap-collapse part does.

**Why a researcher cares.** Small exact programs like these are how you test a numerical pipeline: compute a case by hand with fractions, then require the floating-point code to match it to a stated tolerance. The main tutorial's code checks itself the same way (for example the SVD checks printed by [code/11_linear_algebra_lora.py](../../../code/11_linear_algebra_lora.py), lines 213 to 215, which print how far `UᵀU` and `VᵀV` are from the identity and how far `UΣVᵀ` is from the matrix).

**Notation for the exercises.** Exercise 1 calls the SVD factor `Σ_diagonal`: it means `diag(σ₁, …, σ_p)` in `C = U diag(σ) Vᵀ`, not population covariance `Σ`. Read it as “the diagonal matrix of singular values.” For a `(7, 5)` table, `p = 5`, so this thin-SVD factor has shape `(5, 5)`; its diagonal entries are singular values, not covariance eigenvalues.

## Translation practice

Translate “evaluate a held-out row using the fitted training coordinates”
into z=V_kᵀ(x−μ̂_train), not a new μ̂_test or V_test. Translate “95 percent
coverage under the declared finite iid law” into a probability over possible
samples that ‖Σ̂_n−Σ‖₂≤δ; do not attach that probability to a newly random
population after seeing one table.

Repair “unbiased means accurate,” “high explained variance means high
prediction accuracy,” “duplicated rows increase independent sample size,”
“the PCA basis must match entrywise,” and “a positive observed eigenvalue
gap proves a population direction is reliable.” Name the lost model,
objective, sign/subspace, or error-budget condition in each repair.

## Exercises

1. For X of shape(7,5), give shapes of μ̂,C,U,Σ_diagonal,V,V₃,Z and the
   reconstructed table. Bound the centered rank.
2. Derive the four-row worked example's mean, covariance, principal scores,
   explained ratio and frozen held-out reconstruction of(3,1).
3. Negate one fitted principal direction. Show how scores and reconstruction
   change. What if the top two eigenvalues tie?
4. Training mean is(10,−2), fitted top direction(1,1)/√2, and held-out row
   is(13,−1). Compute its score/reconstruction, then show the error caused
   by recentering that one held-out row.
5. Prove the covariance budget from e₁/e₂ using the outer-product
   decomposition. Which independence assumptions occur in this step?
6. Derive the two Hoeffding entry thresholds and the α/2+α/2 union bound.
   Can within-observation features or estimation errors be dependent?
7. For B=0, what are μ,Σ,Σ̂_n,δ and the explained-variance ratio? What
   changes for a nonzero constant feature vector?
8. Show S and Σ̂_n share directions and derive the additional unbiased-
   covariance budget. Why does n=1 require separate handling?
9. Prove (3). Evaluate its conclusion for(δ,g)=(0.1,1),(0.1,0.15),
   and(0.1,0.1), keeping “trivial” and “inapplicable” distinct.
10. Construct the in-budget gap-collapse and 90-degree examples above.
    Explain why comparison of individual eigenvectors is wrong at a tie.
11. A table has singular scales4,2,1. Give explained ratio for k=2 and
    Frobenius reconstruction error. Does that ratio establish task quality?
12. An exact observed covariance gapĝ=0.8 and certifiedδ=0.1 are supplied.
    Derive a true gap lower bound and conservative angle guarantee. What
    changes ifδ is only an undocumented library tolerance?

## Worked solutions

1. μ̂ has shape(5,), C(7,5), thinU(7,5), diagonalΣ(5,5), V(5,5),
   V₃(5,3), Z(7,3), and reconstructedX(7,5). Centering gives rank at
   most min(5,6)=5; the dimensions do not prove actual full rank. With
   an ordinary diagonal vector representation, singular scales have
   shape(5,) instead of(5,5); the program must state which it stores.
2. Coordinate sums are zero. CᵀC=[[10,6],[6,10]], with eigenvalues16
   and 4 and directions(1,1)/√2,(1,−1)/√2. Divide by 3 for sample
   covariance. Scores along the first are 2√2,−2√2,0,0; retained ratio
   is 16/(16+4)=4/5. The held-out score is(3+1)/√2=2√2, reconstructed
   row(2,2), discarded square length(1²+(-1)²)=2.
3. Score z_j changes sign. The product z_jv_j does not because both
   factors change sign; all reconstructions and variance ratios stay the
   same. At a tied eigenvalue, any orthonormal basis of that tied space
   is valid. Comparing projectors/subspaces is more appropriate than
   basis entries; choosing only part of a tie can change a valid retained
   subspace without changing the optimal variance objective.
4. Centered row(3,1), score2√2, reconstructed displacement(2,2), restored
   row(12,0). Recomputing the mean from the single held-out row gives
   centered0, score0 and reconstruction equal to that held-out mean;
   it no longer measures the row in training coordinates.
5. Mean discrepancy norm≤√d e₁; raw moment discrepancy≤d e₂ by
   Frobenius counting. Each mean norm≤√dB. The displayed decomposition
   and rank-one operator formula give outer-product discrepancy≤2dB e₁.
   Triangle inequality yieldsδ. This deterministic implication uses no
   independence. The sampling hypotheses enter the probability assigned
   to the coordinate event in the next step.
6. Coordinate range length2B gives tail2exp(−n e₁²/(2B²)); setting it
   toα/(2d) gives e₁=B√(2ln(4d/α)/n). Product range length2B² gives
   e₂=B²√(2ln(4d²/α)/n) at per-entry failureα/(2d²). Summing d and
   d² tails givesα. Within one observation features may be dependent;
   mean/moment error events may also be dependent. Each fixed scalar
   sequence across observations needs the stipulated iid acquisition.
7. All features zero implies zero means/covariances andδ=0. Explained
   ratio has zero denominator and is undefined. A nonzero constant vector
   has nonzero mean but centered covariance stillzero; no variation is
   available to explain. A supplied boundB>0 may give a conservative
   positive confidence budget despite the actual constant covariance
   being exact zero; known determinism can be handled more sharply.
8. For n>1, S=nΣ̂_n/(n−1), a positive scalar multiple, preserving
   eigenvectors and explained ratios. DifferenceΣ̂_n/(n−1) has norm≤dB²/(n−1)
   from PSD trace≤dB²; add that toδ by triangle inequality. At n=1
   denominator0 makes S undefined, while centering producesΣ̂_1=0.
9. Project the exact leading estimate equation withP=I−uuᵀ. Complement
   eigenvalues≤λ₂ and λ̂₁≥λ₁−δ give expansion factors≥g−δ, so
   (g−δ)‖Pû‖≤‖E û‖≤δ. Sign-invariant sine is‖Pû‖. The first
   pair gives 1/9; the second gives ratio 2 and only sine≤1; the third
   lacksg>δ and is inapplicable. A finite printed ratio cannot replace
   those premise checks.
10. E=diag(−g/2,g/2) has normg/2 and yields(1+g/2)I, permitting any
    leading unit vector. E=diag(−g,g) has normg and yieldsdiag(1,1+g),
    whose top direction is perpendicular to e₁. At a tie individual
    directions are unidentifiable, so an error relative to one arbitrary
    population basis vector is not a meaningful identification guarantee.
11. Ratio=(16+4)/(16+4+1)=20/21; discarded Frobenius norm is 1. These
    summarize centered reconstruction and the chosen scale. A low-variance
    discarded direction may carry every useful label distinction, so no
    task-performance conclusion follows without task evaluation.
12. Each eigenvalue shifts by at mostδ for exact PSD covariance maps,
    so trueg≥ĝ−2δ=0.6. Sinceĝ>3δ, sine≤δ/(ĝ−3δ)=0.1/0.5=0.2
    is conservative. An undocumented tolerance does not establish a
    covariance discrepancy bound or a sampling model; without a validδ,
    those transfer guarantees cannot be claimed.

## Checkpoint

Derive the general PCA shapes and projection identities, transform a held-
out row with frozen training state, and explain sign/tie/zero boundaries.
Prove the covariance budget and name exactly where finite-valued iid
sampling enters. Derive the angle inequality and distinguish a useful bound,
a valid trivial bound, and a failed premise. Explain why selecting a rare
possible count table does not refute a high-probability theorem, and why
duplicating it does not prove iid acquisition. General real-data inference,
dependent/unbounded models, bootstrap/CLT, adaptive feature guarantees and
separated-subspace perturbation remain further work.

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever a PCA, an SVD of data, a "direction" or an "explained variance" appears in a paper, a notebook or your own code.

1. **What are the rows and what are the columns?** State `n` and `d` and what one row is (a prompt, a token position, an image). Check the shape of the covariance: it must be `(d, d)`.
2. **Which rows fitted the state?** Name the training rows. Every later row must be transformed with the stored mean, scales and directions.
3. **Was the table centred, and with whose mean?** Without centring, the first direction maximises squared distance from the origin, combining centred variation with the mean offset. It need not follow the mean.
4. **Was any feature rescaled?** Raw units, standardized, or something else. The first direction depends on it.
5. **Which divisor?** `n` or `n − 1`. State it beside every variance.
6. **What are the eigenvalues, and where are the gaps?** A zero separating population gap prevents identification of an individual line. A small positive gap still identifies the line, but reliable estimation needs error control relative to that gap. Zero total variance makes the explained ratio undefined.
7. **Is a direction being compared entry by entry?** Compare lines, not vectors: use `|v · w|`, the sine of the angle, or the projectors.
8. **Is this a statement about the table or about a population?** For a population statement, name the sampling model, the bound `B`, `n`, `α`, the budget `δ` and the gap, and check the premise `g > δ` before quoting an angle.
9. **How wide is the fan?** Re-fit on fresh samples, on disjoint halves, or on bootstrap resamples, and report the spread of the direction.
10. **What does the conclusion need beyond variance?** High explained variance is not predictive accuracy and not evidence that a model uses the direction. That needs a task evaluation or an intervention.

### Where this lives in real systems

Each pointer below was checked by opening the file on 2026-12-08.

- **PCA defined with the same symbols.** [Linear algebra foundations, item 24](../../../tutorial/00_math_foundations_2_linear_algebra.md#pca): scores `Z = CV_k`, reconstruction, and the sentence "Freeze μ, V_k for held-out data."
- **PCA from variance maximisation and the SVD, with its limit stated.** [Classical ML foundations, item 23](../../../tutorial/00_classical_ml_foundations.md#pca): "Retaining large input variation need not retain label information."
- **The freeze rule in running code.** The same file's research-move block fits with `PCA(2,svd_solver='full').fit(X[t]).transform(X)`, where `t` is the training slice. [Item 2](../../../tutorial/00_classical_ml_foundations.md#splits) states why: "means, vocabularies, projections, and imputers also learn from data."
- **Frozen standardisation inside a probe.** [code/13_interpretability.py](../../../code/13_interpretability.py), line 228: `mu, sd = X[:ntr].mean(0), X[:ntr].std(0) + 1e-6`, computed on the training rows, applied to all rows on line 229, with accuracy measured on the held-out rows on line 242.
- **Reading a trained model's residual stream.** [Chapter 20](../../../tutorial/20_inside_a_trained_transformer.md) uses attention patterns, the logit lens, ablation and linear probes (section 20.7). It does not run PCA or an SVD on activations. Its section 20.13 states the limit that applies to PCA plots as well: a description of an intermediate state does not show that the model uses it; "Only an intervention ... speaks to importance."
- **The SVD route on a real weight matrix.** [Chapter 17, section 17.6](../../../tutorial/17_linear_algebra_deeper.md) and [code/11_linear_algebra_lora.py](../../../code/11_linear_algebra_lora.py), line 211: `U, Sv, Vh = torch.linalg.svd(Wfc, full_matrices=False)`. That is an SVD of weights, not of data, so nothing is centred there.
- **Many comparisons, one allowance.** [Chapter 63](../../../tutorial/63_evaluating_research_claims.md) covers the Bonferroni, Holm and Benjamini–Hochberg corrections; Bonferroni is the union bound used in this lesson to split `α` over `d + d²` entries.

**PCA on model activations: what the primary sources did and what can be concluded.** Three papers that were opened for this lesson (details in Sources):

- Marks and Tegmark, "The Geometry of Truth" (source 9), take residual-stream vectors of an LLM at one layer and one token position for true and false statements, "center the activations by subtracting off their mean" for each dataset, and plot the top two principal components. True and false statements separate. The same paper reports where the picture fails: for some pairs of datasets the separating axes are "approximately orthogonal", and with a different token position "the top PCs instead capture variation in the token itself". The authors do not rest the claim on the plots; they add probes that transfer across datasets and causal interventions.
- Ethayarajh (source 7) measures how much of the variance of a word's contextual vectors the first principal component holds, and subtracts a baseline from random words, because the vectors are anisotropic (they share a common direction), so the raw ratio is inflated.
- Hewitt and Liang (source 10) show for supervised probes that a high accuracy can come from the probe's capacity and not from the representation, and propose control tasks. The caution carries over: a method that finds structure must be shown not to find it where there is none.

What can be concluded from a PCA of activations: where the variance of that set of vectors lies; whether a property separates along high-variance directions for those inputs; how many directions hold most of the squared length. What cannot be concluded from it alone: that the model uses the direction (that needs an intervention); that the direction means the named property and not something correlated with it in the chosen inputs; that the direction would be the same for other inputs (that needs a held-out set and the fan); that a property absent from the top components is absent from the representation (a low-variance direction can carry it; Problem 6 below builds such a case).

### A small investigation

**Question.** At a fixed sample size, how does the error of the estimated first direction depend on the eigengap, and what happens at a tie?

**Original prediction, written before the first run.** Retained here so its mistaken symmetry assumption can be checked against the result. Bound (3) is of the form error over gap, so at fixed `n` the typical angle should grow as the gap shrinks. At a tie (`a = b`) the population has no top line: the four outcomes form a square, every direction has the same variance, and the fitted direction is decided by sampling noise alone. An angle to an arbitrary reference line, for a line with no preferred orientation, should have median 45 degrees. With a large gap (`a = 3`, gap 8) and `n = 100` the angle should be small, below 2 degrees.

**Method.** The four-outcome law with `b = 1` and `a` in `3, 2, 1.5, 1.2, 1.1, 1.0` (gaps `8, 3, 1.25, 0.44, 0.21, 0`). For each law draw 2000 samples of `n = 100` rows, fit PCA to each, and record the sign-invariant angle between the fitted first direction and the reference line `(4, 3)/5`. Report the median angle and the share of samples with an angle beyond 30 degrees.

**Criterion, decided before running.** The prediction is confirmed if (a) the median angle increases at every step as the gap shrinks, (b) the median at the tie is between 40 and 50 degrees, and (c) the median at gap 8 is below 2 degrees. Any one failure refutes it.

<!-- run:071-26 -->
```python
import numpy as np


def angles_for(a, b, n, trials, rng):
    R = np.array([[0.8, -0.6], [0.6, 0.8]])
    outcomes = np.array([[a, b], [a, -b], [-a, b], [-a, -b]]) @ R.T
    u = np.array([0.8, 0.6])
    out = []
    for _ in range(trials):
        Y = outcomes[rng.integers(0, 4, size=n)]
        C = Y - Y.mean(axis=0)
        v = np.linalg.svd(C, full_matrices=False)[2][0]
        out.append(np.degrees(np.arccos(min(1.0, abs(float(u @ v))))))
    return np.array(out)


rng = np.random.default_rng(71)
n, trials = 100, 2000
print(f"n = {n} rows per sample, {trials} samples per law; b = 1 in every law")
medians = {}
for a in (3.0, 2.0, 1.5, 1.2, 1.1, 1.0):
    ang = angles_for(a, 1.0, n, trials, rng)
    medians[a] = float(np.median(ang))
    gap = a * a - 1.0
    print(f"a = {a}: gap = {gap:4.2f}   median angle = {medians[a]:6.2f} degrees"
          f"   share of samples beyond 30 degrees = {np.mean(ang > 30):.3f}")
order = [medians[a] for a in (3.0, 2.0, 1.5, 1.2, 1.1, 1.0)]
print("(a) median angle grows at every step as the gap shrinks:", all(x < y for x, y in zip(order, order[1:])))
print("(b) at the tie the median angle is between 40 and 50 degrees:", 40 < medians[1.0] < 50)
print("(c) at gap 8 the median angle is below 2 degrees:", medians[3.0] < 2)
```
<!-- out:071-26 -->
```text
n = 100 rows per sample, 2000 samples per law; b = 1 in every law
a = 3.0: gap = 8.00   median angle =   1.49 degrees   share of samples beyond 30 degrees = 0.000
a = 2.0: gap = 3.00   median angle =   2.49 degrees   share of samples beyond 30 degrees = 0.000
a = 1.5: gap = 1.25   median angle =   4.87 degrees   share of samples beyond 30 degrees = 0.000
a = 1.2: gap = 0.44   median angle =   9.97 degrees   share of samples beyond 30 degrees = 0.004
a = 1.1: gap = 0.21   median angle =  17.61 degrees   share of samples beyond 30 degrees = 0.111
a = 1.0: gap = 0.00   median angle =  45.00 degrees   share of samples beyond 30 degrees = 0.960
(a) median angle grows at every step as the gap shrinks: True
(b) at the tie the median angle is between 40 and 50 degrees: True
(c) at gap 8 the median angle is below 2 degrees: True
```

**Result.** All three numerical criteria hold, but they do not test the prediction's claim of no preferred fitted orientation. The median angle rises from 1.49 degrees at gap 8 to 17.61 degrees at gap 0.21, and at the tie it is 45.00 degrees. At the tie 96 percent of samples are more than 30 degrees from the reference line. There is no unique population top line to estimate: `(4, 3)/5` is one choice among equally valid population directions. The fitted lines nevertheless have preferred orientations, set by the four-outcome sampling law. At gap 0.21, 11.1 percent of samples of 100 rows already give a direction more than 30 degrees off.

Why the tied fits favor the square's diagonals:

1. Before rotation, a row is `(s₁, s₂)` with independent signs `±1`. Set `c = (1/n)Σ s₁s₂` and let `s̄₁, s̄₂` be the sample means. Since each squared coordinate is 1, the divisor-`n` covariance is `[[1 − s̄₁², c − s̄₁s̄₂], [c − s̄₁s̄₂, 1 − s̄₂²]]`.
2. Each of `c`, `s̄₁`, and `s̄₂` averages independent signs with variance 1, so its standard deviation is `1/√n`. The off-diagonal fluctuation is typically of that size; the squared-mean corrections typically have size `1/n`. This comparison describes typical scales, not every possible sample.
3. With equal diagonal entries and a nonzero off-diagonal entry `c`, the top direction is `(1, 1)/√2` for `c > 0` and `(1, −1)/√2` for `c < 0`. Small diagonal differences usually leave a direction near one of these square diagonals. For example, outcome counts `(30, 20, 20, 30)` give zero mean and covariance `[[1, 1/5], [1/5, 1]]`: its top line is exactly a diagonal. Rotating back puts that line at 45 degrees to `(4, 3)/5`.
4. A uniformly oriented line would give an acute angle uniform from 0 to 90 degrees and a share `(90 − 30)/90 = 2/3` beyond 30 degrees. The observed `0.960` instead reflects concentration near 45 degrees. Equal population variance in every direction does not imply a rotationally invariant sampling law. A square has only discrete rotation symmetries.

**What changed my mind.** The median at the tie was not enough to test uniform orientation: the share beyond 30 degrees exposed the mistaken assumption. Preferred sample directions can be real features of the sampling law, even when the population covariance is the identity. If a median had failed to grow at one positive gap, that would have refuted this experiment's monotonic prediction, not bound (3), which is an upper bound rather than a claim about medians. What this investigation does not show: how the angle scales in higher dimension, or for laws that are not this four-outcome law.

### Say it in one minute

"PCA takes a table with one observation per row, subtracts the column means, and finds perpendicular unit directions ordered by the sample variance of the rows projected on them. Those directions are the eigenvectors of the covariance matrix, and I compute them from the SVD of the centred table: the squared singular values divided by n minus one are the variances. Keeping the first k directions gives each row k scores; the squared length thrown away is the sum of the remaining squared singular values. The fitted mean and directions are stored state. I fit them on training rows and then freeze them: a held-out row is centred with the training mean and projected on the training directions. If held-out rows take part in the fit, the evaluation no longer tests a transform fitted independently of those rows, and performance can look overly optimistic; on pure noise I measured 9.4 where the honest figure was 15.4. An estimated direction is uncertain. A bound on its error depends on covariance estimation error relative to the gap between the top two eigenvalues. A small gap relative to that error allows a wide fan, and at a tie there is no unique population top direction, even if the sampling law favors some fitted orientations. A direction's sign is arbitrary, so I compare lines, not vectors. And explained variance is a property of one table at one scaling; it is not accuracy, and it is not evidence that a model uses the direction."

## More practice, fully worked

Work each problem on paper before reading its solution.

### Problem 1 (routine, by hand)

Fit PCA with `k = 1` to the four rows `(0, 0), (4, 1), (4, 4), (4, 7)`. Give the mean, the centred rows, `CᵀC`, `S`, both eigenvalues of `S`, the first direction, the four scores and the explained variance ratio.

**Worked solution.**

1. Column sums: `0 + 4 + 4 + 4 = 12` and `0 + 1 + 4 + 7 = 12`. Mean: `(12/4, 12/4) = (3, 3)`.
2. Centred rows: `(−3, −3), (1, −2), (1, 1), (1, 4)`. Check: column sums `−3 + 1 + 1 + 1 = 0` and `−3 − 2 + 1 + 4 = 0`.
3. `CᵀC` entry `(0, 0)`: `9 + 1 + 1 + 1 = 12`. Entry `(0, 1)`: `9 − 2 + 1 + 4 = 12`. Entry `(1, 1)`: `9 + 4 + 1 + 16 = 30`. So `CᵀC = [[12, 12], [12, 30]]`.
4. `S = CᵀC/(n − 1) = CᵀC/3 = [[4, 4], [4, 10]]`.
5. Eigenvalues of `CᵀC`: trace `42`, determinant `12·30 − 12·12 = 360 − 144 = 216`. Discriminant `42² − 4·216 = 1764 − 864 = 900`, root `30`. Eigenvalues `(42 + 30)/2 = 36` and `(42 − 30)/2 = 6`.
6. Eigenvalues of `S`: `36/3 = 12` and `6/3 = 2`. Check: trace of `S` is `14 = 12 + 2`.
7. Eigenvector for 36: `CᵀC − 36I = [[−24, 12], [12, −6]]`; first row `−24x + 12y = 0`, so `y = 2x`: `w = (1, 2)`. Check: `CᵀC(1, 2) = (12 + 24, 12 + 60) = (36, 72) = 36(1, 2)`.
8. Unit direction: `‖(1, 2)‖ = √5`, so `v₁ = (1, 2)/√5 ≈ (0.447, 0.894)`.
9. Scores `(c₀ + 2c₁)/√5`: `(−3 − 6)/√5 = −9/√5`; `(1 − 4)/√5 = −3/√5`; `(1 + 2)/√5 = 3/√5`; `(1 + 8)/√5 = 9/√5`.
10. Check: sum of squared scores `(81 + 9 + 9 + 81)/5 = 180/5 = 36`, the top eigenvalue of `CᵀC`.
11. Explained variance ratio: `36/42 = 6/7 ≈ 0.857`.

### Problem 2 (by hand, a frozen transform)

Using the fitted state of Problem 1 (`μ̂ = (3, 3)`, `v₁ = (1, 2)/√5`), transform and reconstruct the held-out row `(5, 2)`. Then say what the result means.

**Worked solution.**

1. Subtract the training mean: `(5 − 3, 2 − 3) = (2, −1)`.
2. Score: `(2 + 2(−1))/√5 = 0/√5 = 0`.
3. Reconstruction: `μ̂ + 0·v₁ = (3, 3)`.
4. Residual: `(5, 2) − (3, 3) = (2, −1)`, squared length `4 + 1 = 5`.
5. Check: `(2, −1)·(1, 2) = 2 − 2 = 0`. The centred held-out row is perpendicular to the training direction.

Meaning: this row differs from the training mean only along the direction the fit discarded. The one-dimensional transform maps it to the same score as the training mean, and its whole displacement is residual. A transform that keeps 6/7 of the training variance can keep none of a particular new row. The explained variance ratio is a statement about the training table.

### Problem 3 (find and repair the error)

A pipeline computes the mean and the first direction from a table of 12 rows, then takes the last 3 rows as "held out" and reports their mean squared reconstruction error. Find the error, show its effect, and repair it.

**Worked solution.** The error is the order: the fit happens before the split, so the held-out rows contribute to the mean and the direction. In the data below the held-out rows are shifted in feature 1, as a new batch of data might be.

In this snippet, `Vk` stores the directions as rows: `Vk = Vt[:k]` represents the mathematical `V_kᵀ`, with shape `(k, d)`. Thus `C @ Vk.T @ Vk` is `C V_k V_kᵀ`, with the same projector as before.

<!-- run:071-27 -->
```python
import numpy as np

np.set_printoptions(suppress=True)
rng = np.random.default_rng(0)
data = rng.standard_normal((12, 3)) * np.array([5.0, 1.0, 1.0]) + np.array([100.0, 0.0, -3.0])
data[9:] += np.array([0.0, 6.0, 0.0])          # the last three rows (held out) are shifted in feature 1
train, test = data[:9], data[9:]


def fit(X, k):
    mu = X.mean(axis=0)
    return mu, np.linalg.svd(X - mu, full_matrices=False)[2][:k]


def error(X, mu, Vk):
    C = X - mu
    return float(((C - C @ Vk.T @ Vk) ** 2).sum(axis=1).mean())


# the faulty pipeline: centre and fit on everything, then split
mu_all, V_all = fit(data, k=1)
print("faulty  : mean used", np.round(mu_all, 3), " held-out error", round(error(test, mu_all, V_all), 3))

# the repaired pipeline: split first, fit on the training rows, freeze
mu_tr, V_tr = fit(train, k=1)
print("repaired: mean used", np.round(mu_tr, 3), " held-out error", round(error(test, mu_tr, V_tr), 3))
print("the faulty mean of feature 1 moved toward the held-out rows by",
      round(float(mu_all[1] - mu_tr[1]), 3))
```
<!-- out:071-27 -->
```text
faulty  : mean used [99.376  1.409 -3.111]  held-out error 19.164
repaired: mean used [99.941 -0.071 -3.194]  held-out error 36.291
the faulty mean of feature 1 moved toward the held-out rows by 1.48
```

1. The faulty pipeline calls `fit(data, k=1)` on all 12 rows. Its mean for feature 1 is `1.409`, pulled toward the shifted held-out rows.
2. The repaired pipeline splits first and calls `fit(train, k=1)` on the 9 training rows. Its mean for feature 1 is `−0.071`.
3. The reported held-out errors are `19.164` (faulty) and `36.291` (repaired). The faulty figure is about half the honest one.
4. The honest figure is large because the held-out rows really are shifted away from the training rows. That shift is the finding. The faulty pipeline hid half of it by letting the mean follow the held-out rows.

Leakage need not improve each held-out row. As a counterexample, fit on `(−1, 0), (1, 0)` and evaluate `(−2, 0), (2, 0), (0, −10), (0, 10)`. Both the training and combined means are zero. The training Gram matrix is `diag(2, 0)`, so the fitted line is horizontal and the held-out squared errors are `(0, 0, 100, 100)`. Fitting all six rows gives Gram matrix `diag(10, 200)`, a vertical line and errors `(4, 4, 0, 0)`. The average drops from 50 to 2, while the first two errors rise. The evaluation has lost its independence regardless of which individual metrics improve.

Rule: split first; fit on the training rows; transform everything with the stored state.

### Problem 4 (explain aloud)

A colleague says: "The first two principal components explain 95 percent of the variance of the layer-10 activations, so the layer is basically two-dimensional and those two directions are what the model uses." Speak for about forty seconds on what is and is not supported. Then compare with the model answer.

**Model answer.** "The 95 percent says that, for the prompts you used, 95 percent of the summed squared distance from the mean lies in a two-dimensional plane. That is a fact about that table. Before I lean on it I want to know four things. Were the activations centred? If not, the first component balances the mean offset and centred spread, and a large shared offset can dominate a figure like that. Which prompts were used, and does the plane stay the same on a disjoint set of prompts? What are the next eigenvalues: is there a gap after the second, or does the spectrum fall slowly? And at what scale: were coordinates standardized? Even if all of that holds, 'the model uses these directions' is a causal claim, and variance is not use. A direction with one percent of the variance can decide the output, and a high-variance direction can be ignored downstream. To support 'uses' I would intervene: remove or shift the component along the direction and measure the change in the output."

Check your spoken answer against five points: it said what the 95 percent is a ratio of; it asked about centring; it asked about held-out prompts; it asked about the gap; it separated variance from use and named an intervention.

### Problem 5 (coding)

Write `pca_fit(X, k)`, `pca_transform(state, X)` and `pca_inverse(state, Z)` using the SVD route. `pca_fit` must require a finite table with `n ≥ 1` and `d ≥ 1`, reject non-finite intermediate or returned values, reject an integer `k` larger than the numerical rank of the centred table, and report an explained ratio of `None` when all singular values are zero. Direct squaring must refuse overflow or complete underflow rather than report a false ratio. Test it without ever comparing a direction entry by entry.

**Worked solution.**

<!-- run:071-28 -->
```python
import numpy as np


def pca_fit(X, k):
    """Fit PCA by the SVD of the centred table. Returns a dict holding the whole fitted state."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be a table with shape (n, d)")
    if not np.isfinite(X).all():
        raise ValueError("X contains a value that is not finite")
    n, d = X.shape
    if n < 1 or d < 1:
        raise ValueError("X must have at least one row and one feature")
    with np.errstate(over="ignore", invalid="ignore"):
        mean = X.mean(axis=0)
    if not np.isfinite(mean).all():
        raise ValueError("fitted mean is not finite")
    with np.errstate(over="ignore", invalid="ignore"):
        C = X - mean
    if not np.isfinite(C).all():
        raise ValueError("centred table is not finite")
    _, s, Vt = np.linalg.svd(C, full_matrices=False)
    if not np.isfinite(s).all() or not np.isfinite(Vt).all():
        raise ValueError("SVD output is not finite")
    tol = max(n, d) * np.finfo(float).eps * (s[0] if s.size and s[0] > 0 else 1.0)
    rank = int((s > tol).sum())
    if not 0 <= k <= rank:
        raise ValueError(f"k = {k} is outside 0..{rank} (the numerical rank of the centred table)")
    with np.errstate(over="ignore", invalid="ignore"):
        s2 = s**2
        total = float(s2.sum())
    if not np.isfinite(total):
        raise ValueError("total squared variation is not finite")
    if total == 0.0 and np.any(s != 0.0):
        raise ValueError("squared variation underflowed to zero")
    return {"mean": mean, "components": Vt[:k], "singular_values": s, "n": n, "rank": rank,
            "explained_ratio": None if total == 0.0 else float(s2[:k].sum() / total)}


def pca_transform(state, X):
    X = np.asarray(X, dtype=float)
    if not np.isfinite(X).all():
        raise ValueError("X contains a value that is not finite")
    with np.errstate(over="ignore", invalid="ignore"):
        C = X - state["mean"]
    if not np.isfinite(C).all():
        raise ValueError("centred table is not finite")
    with np.errstate(over="ignore", invalid="ignore"):
        Z = C @ state["components"].T
    if not np.isfinite(Z).all():
        raise ValueError("scores are not finite")
    return Z


def pca_inverse(state, Z):
    Z = np.asarray(Z, dtype=float)
    if not np.isfinite(Z).all():
        raise ValueError("scores are not finite")
    with np.errstate(over="ignore", invalid="ignore"):
        X = Z @ state["components"] + state["mean"]
    if not np.isfinite(X).all():
        raise ValueError("reconstruction is not finite")
    return X


X = np.array([[1, 1], [3, 3], [4, 3], [5, 5], [7, 3]], dtype=float)
state = pca_fit(X, k=1)
P = state["components"].T @ state["components"]                     # sign-free comparison
print("test 1, projector equals [[4, 2], [2, 1]] / 5:", np.allclose(P, np.array([[4, 2], [2, 1]]) / 5))
print("test 2, explained ratio equals 6/7:", np.isclose(state["explained_ratio"], 6 / 7))
print("test 3, held-out (5, 6) reconstructs to (6, 4):",
      np.allclose(pca_inverse(state, pca_transform(state, [[5, 6]])), [[6, 4]]))
kept = (pca_transform(state, X) ** 2).sum()
lost = ((X - pca_inverse(state, pca_transform(state, X))) ** 2).sum()
print("test 4, kept + lost = total:", np.isclose(kept + lost, ((X - X.mean(axis=0)) ** 2).sum()),
      f"({kept:.6f} + {lost:.6f})")

wide = np.array([[1, 0, 2, 0, 1], [0, 1, 0, 2, 1], [2, 2, 1, 1, 0]], dtype=float)     # n = 3, d = 5
print("test 5, wide table: rank of centred table =", pca_fit(wide, k=0)["rank"], "<= n - 1 = 2")
for bad_k in (3, -1):
    try:
        pca_fit(wide, k=bad_k)
    except ValueError as e:
        print("test 6, ValueError:", e)
print("test 7, k = 0 reconstructs every row as the mean:",
      np.allclose(pca_inverse(pca_fit(X, 0), pca_transform(pca_fit(X, 0), X)), X.mean(axis=0)))
print("test 8, constant table has ratio None:", pca_fit(np.ones((4, 2)), k=0)["explained_ratio"])
for label, bad in [("zero rows", np.empty((0, 2))), ("zero features", np.empty((2, 0))),
                   ("squared-sum overflow", [[1e200, 0], [-1e200, 0]]),
                   ("mean overflow", [[1e308, 0], [1e308, 0]]),
                   ("centred subtraction overflow", [[-1.7e308], [1.7e308], [1.7e308]]),
                   ("squared-sum underflow", [[1e-200, 0], [-1e-200, 0]])]:
    try:
        pca_fit(bad, k=0)
    except ValueError as e:
        print(f"test 9, {label}: ValueError: {e}")
    else:
        raise AssertionError(f"{label} must be refused")
print("test 10, one row remains valid with k = 0:", pca_fit([[2, 5]], 0)["explained_ratio"])
```
<!-- out:071-28 -->
```text
test 1, projector equals [[4, 2], [2, 1]] / 5: True
test 2, explained ratio equals 6/7: True
test 3, held-out (5, 6) reconstructs to (6, 4): True
test 4, kept + lost = total: True (24.000000 + 4.000000)
test 5, wide table: rank of centred table = 2 <= n - 1 = 2
test 6, ValueError: k = 3 is outside 0..2 (the numerical rank of the centred table)
test 6, ValueError: k = -1 is outside 0..2 (the numerical rank of the centred table)
test 7, k = 0 reconstructs every row as the mean: True
test 8, constant table has ratio None: None
test 9, zero rows: ValueError: X must have at least one row and one feature
test 9, zero features: ValueError: X must have at least one row and one feature
test 9, squared-sum overflow: ValueError: total squared variation is not finite
test 9, mean overflow: ValueError: fitted mean is not finite
test 9, centred subtraction overflow: ValueError: centred table is not finite
test 9, squared-sum underflow: ValueError: squared variation underflowed to zero
test 10, one row remains valid with k = 0: None
```

1. `pca_fit` checks the number of dimensions (`X.ndim != 2`), both nonempty axes and input finiteness before arithmetic. It also checks the mean, centred table, SVD results and total squared variation. `np.errstate` only silences warnings around operations whose results are checked immediately; it does not make the arithmetic valid.
2. The numerical rank counts singular values above a tolerance `max(n, d) · eps · σ₁`, where `eps = np.finfo(float).eps` is the spacing of floats near 1 (lesson 063). Lesson 029 explains why a rank decision needs a stated threshold.
3. `k` outside `0..rank` raises `ValueError`. This is the lesson's "added zero modes ... require a supplied orthonormal completion": the function refuses to invent directions for zero singular values.
4. The state is a dictionary holding the mean, the components, the singular values, `n`, the rank and the ratio.
5. Test 1 compares the projector `V_k V_kᵀ` (computed as `components.T @ components` because `components` stores `V_kᵀ`, with directions as rows) with `[[4, 2], [2, 1]]/5`. A projector does not change when a direction is negated, so the test cannot fail because of a sign choice.
6. Tests 2 to 4 use the hand results: ratio `6/7`, held-out `(5, 6)` to `(6, 4)`, and `24 + 4 = 28`.
7. Test 5 is a wide table (`n = 3`, `d = 5`): the centred rank is 2, equal to the bound `min(d, n − 1) = 2`. Test 6 shows the two refusals. Tests 7 and 8 are the `k = 0` and zero-variance boundaries.
8. Test 9 supplies finite inputs whose means, centred differences or squared singular values exceed the arithmetic range, as well as empty tables and complete squared-sum underflow. Each raises `ValueError`. For rows `(1e200, 0), (−1e200, 0)`, the mathematical squared singular values are `(2 × 10^400, 0)` and the ratio at `k = 1` is 1. Direct float64 squaring overflows; refusing this range is the chosen policy. Test 10 keeps the legitimate single-row boundary, with zero centred variation and ratio `None`.

### Problem 6 (connects to machine learning)

Build synthetic "activations" with three ingredients: a large offset shared by every vector, a high-variance direction unrelated to a binary label, and a low-variance direction that carries the label. Show what PCA reports with and without centring, and whether the top principal direction predicts the label on held-out rows.

**Worked solution.**

<!-- run:071-29 -->
```python
import numpy as np

rng = np.random.default_rng(20)
n, d = 400, 50
label = rng.integers(0, 2, size=n)                       # 0 or 1, the property we care about
offset = np.zeros(d); offset[0] = 30.0                   # every vector shares a large constant part
nuisance = np.zeros(d); nuisance[1] = 1.0                # a direction with large spread, unrelated to the label
signal = np.zeros(d); signal[2] = 1.0                    # a direction with small spread that carries the label

acts = (offset
        + np.outer(rng.standard_normal(n) * 3.0, nuisance)
        + np.outer((2 * label - 1) * 1.0, signal)
        + rng.standard_normal((n, d)) * 0.5)

train, test = np.arange(0, 300), np.arange(300, 400)

s_raw, Vt_raw = np.linalg.svd(acts[train], full_matrices=False)[1:]
print("no centring: first direction is close to the shared offset, |entry 0| =", round(abs(float(Vt_raw[0, 0])), 4),
      " share of squares =", round(float(s_raw[0] ** 2 / (s_raw**2).sum()), 4))

mu = acts[train].mean(axis=0)                            # fitted on training rows only, then frozen
s, Vt = np.linalg.svd(acts[train] - mu, full_matrices=False)[1:]
ratio = s**2 / (s**2).sum()
print("centred: first direction is close to the nuisance, |entry 1| =", round(abs(float(Vt[0, 1])), 4),
      " explained ratio =", round(float(ratio[0]), 4))
print("centred: second direction, |entry 2| (the signal) =", round(abs(float(Vt[1, 2])), 4),
      " explained ratio =", round(float(ratio[1]), 4))


def held_out_accuracy(direction):
    """Classify by the sign of the frozen score; orient the sign on the training rows only."""
    z_train = (acts[train] - mu) @ direction
    sign = 1.0 if z_train[label[train] == 1].mean() > z_train[label[train] == 0].mean() else -1.0
    z_test = sign * ((acts[test] - mu) @ direction)
    return float(((z_test > 0).astype(int) == label[test]).mean())


diff = acts[train][label[train] == 1].mean(axis=0) - acts[train][label[train] == 0].mean(axis=0)
diff /= np.linalg.norm(diff)
print("held-out accuracy from the score on principal direction 1:", held_out_accuracy(Vt[0]))
print("held-out accuracy from the score on principal direction 2:", held_out_accuracy(Vt[1]))
print("held-out accuracy from the difference-of-class-means direction:", held_out_accuracy(diff))
```
<!-- out:071-29 -->
```text
no centring: first direction is close to the shared offset, |entry 0| = 1.0  share of squares = 0.9759
centred: first direction is close to the nuisance, |entry 1| = 0.9972  explained ratio = 0.4117
centred: second direction, |entry 2| (the signal) = 0.9634  explained ratio = 0.0576
held-out accuracy from the score on principal direction 1: 0.48
held-out accuracy from the score on principal direction 2: 0.97
held-out accuracy from the difference-of-class-means direction: 0.92
```

1. The table has 400 rows and 50 columns. Entry 0 of every row is near 30 (the shared offset). Entry 1 varies with standard deviation 3 and is unrelated to the label. Entry 2 is `+1` or `−1` according to the label. Every entry also receives noise of standard deviation 0.5.
2. Without centring, the first singular direction is close to the offset (`|entry 0|` rounds to `1.0`) and holds 97.59 percent of the squares. This ratio includes both centred spread and the mean offset; the offset dominates this example.
3. With the training mean subtracted, the first principal direction is close to the nuisance direction (explained ratio 0.4117). The label direction is second, with ratio 0.0576.
4. Held-out accuracy when classifying by the sign of the frozen score: 0.48 on direction 1 (chance is 0.50), 0.97 on direction 2, and 0.92 on the difference of the two class means (a direction fitted with the labels, on training rows only).
5. Everything fitted (the mean, the directions, the orientation of the sign, the class means) used rows 0 to 299. Rows 300 to 399 were only transformed.

Conclusions. A plot of the top two components would show the label only because it happens to be second here; make the nuisance two-dimensional and the label drops to third and leaves the plot. "Explains 41 percent" for direction 1 and "predicts the label at chance" hold together. And the 97.59 percent without centring is the anisotropy effect that Ethayarajh (source 7) subtracts with a baseline.

### Problem 7 (hard: the bound against the exact answer)

Let `Σ = diag(1 + g, 1)` and `E = [[0, ε], [ε, 0]]` with `0 < ε < g`. Find the top eigenvector of `Σ + E` exactly, show that the sine of its angle to `e₁` is `sin(½·arctan(2ε/g))`, and compare with bound (3).

**Worked solution.**

1. `‖E‖₂ = ε`: the eigenvalues of `[[0, ε], [ε, 0]]` are `+ε` and `−ε` (trace 0, determinant `−ε²`), and for a symmetric matrix the operator norm is the largest absolute eigenvalue. So `δ = ε`.
2. `Σ + E = [[1 + g, ε], [ε, 1]]`. Trace `2 + g`; determinant `1 + g − ε²`.
3. Discriminant: `(2 + g)² − 4(1 + g − ε²) = 4 + 4g + g² − 4 − 4g + 4ε² = g² + 4ε²`.
4. Top eigenvalue: `λ̂₁ = ((2 + g) + √(g² + 4ε²))/2 = 1 + g/2 + √(g²/4 + ε²)`.
5. Eigenvector from the first row of `Σ + E − λ̂₁I`: `(1 + g − λ̂₁)w₀ + εw₁ = 0`. Take `w = (ε, λ̂₁ − 1 − g)`.
6. Write the unit eigenvector as `(cos θ, sin θ)`. Then `tan θ = w₁/w₀ = (λ̂₁ − 1 − g)/ε = (−g/2 + √(g²/4 + ε²))/ε`.
7. Use the double-angle identity `tan 2θ = 2 tan θ/(1 − tan²θ)`. Put `r = √(g²/4 + ε²)`, so `tan θ = (r − g/2)/ε`. Then `1 − tan²θ = (ε² − (r − g/2)²)/ε² = (ε² − r² + gr − g²/4)/ε² = (gr − g²/2)/ε² = g(r − g/2)/ε²`, using `r² = g²/4 + ε²`. So `tan 2θ = 2((r − g/2)/ε)·ε²/(g(r − g/2)) = 2ε/g`.
8. Fix the quadrant before inverting the tangent. Step 5 gives both entries of `w` positive, because `√(g² + 4ε²) > g > 0`. Rationalizing the ratio gives `w₁/w₀ = 2ε/(√(g² + 4ε²) + g)`, strictly between 0 and 1 since the denominator exceeds `2ε`. Thus `0 < θ < π/4` and `0 < 2θ < π/2`, where tangent is one-to-one. Hence `θ = ½·arctan(2ε/g)` and the sine of the angle to `e₁` is `sin(½·arctan(2ε/g))`.
9. For small `ε/g`: `arctan(x) ≈ x` and `sin(x) ≈ x`, so the sine is about `ε/g`. Bound (3) gives `ε/(g − ε)`, which is also about `ε/g`: the bound is nearly attained by this perturbation when `ε` is small.
10. As `ε → g/2`: the exact sine is `sin(½·arctan(1)) = sin(22.5°) ≈ 0.383`, while the bound tends to 1. The bound must cover every perturbation of that size, including the diagonal one of the gap-collapse section, which this off-diagonal `E` is not.

In the code, `math.hypot(*w)` means `math.hypot(w[0], w[1])`: `*w` unpacks the tuple into separate arguments (Sources, item 15). `hypot` returns the Euclidean length `√(w[0]² + w[1]²)` (Sources, item 14). Thus `abs(w[1]) / math.hypot(*w)` divides the second coordinate's magnitude by the vector's length, giving the sine after normalization. Read it aloud: “absolute second coordinate divided by the length of w.”

<!-- run:071-30 -->
```python
import math

g = 1.0
print("Sigma = diag(1 + g, 1) with g = 1;  E = [[0, eps], [eps, 0]], operator norm eps")
for eps in (0.05, 0.1, 0.3, 0.45, 0.49):
    lam_hat = 1 + g / 2 + math.sqrt(g * g / 4 + eps * eps)        # larger root of the 2 by 2 characteristic equation
    w = (eps, lam_hat - (1 + g))                                  # eigenvector from the first row
    sine = abs(w[1]) / math.hypot(*w)                             # component along e2, after normalising
    theta_formula = 0.5 * math.atan2(2 * eps, g)                  # tan(2 theta) = 2 eps / g
    bound = eps / (g - eps)
    print(f"eps = {eps:4.2f}: lambda_hat = {lam_hat:.6f}  sine = {sine:.6f}  sin(atan(2 eps / g) / 2) = "
          f"{math.sin(theta_formula):.6f}  bound eps/(g - eps) = {bound:.6f}  bound / sine = {bound / sine:.3f}")
```
<!-- out:071-30 -->
```text
Sigma = diag(1 + g, 1) with g = 1;  E = [[0, eps], [eps, 0]], operator norm eps
eps = 0.05: lambda_hat = 2.002494  sine = 0.049814  sin(atan(2 eps / g) / 2) = 0.049814  bound eps/(g - eps) = 0.052632  bound / sine = 1.057
eps = 0.10: lambda_hat = 2.009902  sine = 0.098538  sin(atan(2 eps / g) / 2) = 0.098538  bound eps/(g - eps) = 0.111111  bound / sine = 1.128
eps = 0.30: lambda_hat = 2.083095  sine = 0.266934  sin(atan(2 eps / g) / 2) = 0.266934  bound eps/(g - eps) = 0.428571  bound / sine = 1.606
eps = 0.45: lambda_hat = 2.172681  sine = 0.358264  sin(atan(2 eps / g) / 2) = 0.358264  bound eps/(g - eps) = 0.818182  bound / sine = 2.284
eps = 0.49: lambda_hat = 2.200071  sine = 0.378013  sin(atan(2 eps / g) / 2) = 0.378013  bound eps/(g - eps) = 0.960784  bound / sine = 2.542
```

The two middle columns agree to six decimals at every `ε`: the formula of step 8 is confirmed. The last column is the ratio of bound to truth: 1.057 at `ε = 0.05`, rising to 2.542 at `ε = 0.49`. For this family the bound is tight for small perturbations and loose near half the gap.

## Notebook

The companion notebook is the lesson's workbench: [pq071_general_pca_frozen_transforms_and_bounded_model_uncertainty.ipynb](../../../notebooks/prereq_steps/pq071_general_pca_frozen_transforms_and_bounded_model_uncertainty.ipynb) (source: the `.py` file of the same name beside it). It follows this lesson's order. You can change the five-row table and watch the mean, the covariance, the eigenvalues, the directions and the projections move; change the held-out row and compare the frozen and leaked numbers; change the spreads and the sample size of the four-outcome law and watch the fan of directions open and close; and change `n`, `B` and `α` in the budget. Each code cell is preceded by what it does, a line to say aloud and a prediction to write down, and followed by what to notice. It ends with five exercises with worked answers that run.

## Sources

The original source checks are recorded in `runs/prereq_steps_20261208/071_sources_checked.md`. Items 14–15 were checked by the first repair, as recorded in `runs/prereq_steps_20261208/neon_review/071_disposition.md`. Items 16–19 were opened for the second repair; its record is `runs/prereq_steps_20261208/second_pass/071_disposition.md`. The dates and limitations below identify each check; the second repair does not claim a fresh check of inherited sources.

**Primary sources**

1. NumPy Developers. "numpy.linalg.svd", NumPy v2.5 Manual. https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html (accessed 2026-12-08). Thin shapes with `full_matrices=False`; singular values "sorted in descending order"; "The rows of vh are the eigenvectors of AᴴA". Used in: the SVD route in the first part, and every later `np.linalg.svd` call.
2. NumPy Developers. "numpy.linalg.eigh", NumPy v2.5 Manual. https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigh.html (accessed 2026-12-08). "The eigenvalues in ascending order"; column `i` is the eigenvector of eigenvalue `i`. Used in: the comparison of the two routes; the angle-bound experiments.
3. NumPy Developers. "numpy.cov", NumPy v2.5 Manual. https://numpy.org/doc/stable/reference/generated/numpy.cov.html (accessed 2026-12-08). `rowvar=True` by default ("each row represents a variable"); "Default normalization (False) is by (N - 1)". Used in: the `rowvar` mistake; the divisor discussion.
4. scikit-learn developers. "Common pitfalls and recommended practices", section "Data leakage", scikit-learn 1.9.1 documentation. https://scikit-learn.org/stable/common_pitfalls.html (accessed 2026-12-08). "The general rule is to never call `fit` on the test data"; "Using all the data, e.g., `fit(X)`, can result in overly optimistic scores." Used in: the freeze rule. (scikit-learn is not used by this lesson's snippets; its documentation is cited for the rule.)
5. scikit-learn developers. "sklearn.decomposition.PCA", scikit-learn 1.9.1 documentation. https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html (accessed 2026-12-08). "The input data is centered but not scaled for each feature before applying the SVD"; `mean_` is "estimated from the training set"; variance "uses n_samples - 1 degrees of freedom"; `transform` projects on components "previously extracted from a training set". Used in: the stored-state part; the divisor discussion.
6. NumPy Developers. "numpy.random.Generator.integers", NumPy v2.5 Manual. https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.integers.html (accessed 2026-12-08). "Return random integers from low (inclusive) to high (exclusive)". Used in: every sampling snippet.
7. Kawin Ethayarajh. "How Contextual are Contextualized Word Representations? Comparing the Geometry of BERT, ELMo, and GPT-2 Embeddings." arXiv:1909.00512, 2019. https://arxiv.org/abs/1909.00512 (accessed 2026-12-08). Definition 3 (maximum explainable variance `σ₁²/Σσ_i²`), section 3.4 (the anisotropy baseline). Used in: the explained-ratio part; Thinking like a researcher; Problem 6.
8. Yi Yu, Tengyao Wang and Richard J. Samworth. "A useful variant of the Davis–Kahan theorem for statisticians." arXiv:1405.0680, 2014. https://arxiv.org/abs/1405.0680 (accessed 2026-12-08). Corollary 3: `sin Θ(v̂, v) ≤ 2‖Σ̂ − Σ‖_op / min(λ_(j−1) − λ_j, λ_j − λ_(j+1))`. Used in: the angle-bound part, as the standard general statement beside the lesson's own bound (3).
9. Samuel Marks and Max Tegmark. "The Geometry of Truth: Emergent Linear Structure in LLM Representations of True/False Datasets." arXiv:2310.06824 (version 3, 2024; published at COLM 2024). https://arxiv.org/abs/2310.06824 (accessed 2026-12-08). Section 4 (PCA of residual-stream activations, centring, the cases of misalignment, footnote 3 on token position) and the abstract's three lines of evidence. Used in: the conditional-budget part; Thinking like a researcher.
10. John Hewitt and Percy Liang. "Designing and Interpreting Probes with Control Tasks." arXiv:1909.03368, 2019. https://arxiv.org/abs/1909.03368 (accessed 2026-12-08). Control tasks and selectivity. Used in: Thinking like a researcher.
11. NumPy Developers. "numpy.std", NumPy v2.5 Manual. https://numpy.org/doc/stable/reference/generated/numpy.std.html (accessed 2026-12-08). "The divisor used in calculations is N - ddof ... By default ddof is zero." Used in: the standardisation code (`ddof=1`); the divisor discussion.
12. NumPy Developers. "numpy.linalg.norm", NumPy v2.5 Manual. https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html (accessed 2026-12-08). For matrices the default is the Frobenius norm and `ord=2` is the "2-norm (largest sing. value)". Used in: the operator-norm budget.
13. Python Software Foundation. "fractions — Rational numbers", Python 3.13 documentation. https://docs.python.org/3.13/library/fractions.html (accessed 2026-12-08). `Fraction(numerator, denominator)` "returns a new Fraction instance with a value equal to numerator/denominator". Used in: every exact snippet.

14. Python Software Foundation. “math — Mathematical functions”, Python 3.13 documentation. https://docs.python.org/3.13/library/math.html#math.hypot (opened 2026-12-08 for this repair). “Return the Euclidean norm”. Used in Problem 7 to explain `math.hypot(*w)`.
15. Python Software Foundation. “More Control Flow Tools”, section 4.9.5, Python 3.13 tutorial. https://docs.python.org/3.13/tutorial/controlflow.html#unpacking-argument-lists (opened 2026-12-08 for this repair). “unpack the arguments out of a list or tuple”. Used in Problem 7 and the notebook to explain `*w`.

16. NumPy Developers. “numpy.isfinite”, NumPy v2.5 Manual. https://numpy.org/doc/2.5/reference/generated/numpy.isfinite.html (opened 2026-12-08 for the second repair). “Test element-wise for finiteness”. Used in the fitting and ratio guards.
17. NumPy Developers. “numpy.errstate”, NumPy v2.5 Manual. https://numpy.org/doc/2.5/reference/generated/numpy.errstate.html (opened 2026-12-08 for the second repair). “Context manager for floating-point error handling.” Used to suppress arithmetic warnings only where explicit checks reject the non-finite result.
18. NumPy Developers. “numpy.percentile” and “numpy.quantile”, NumPy v2.5 Manual. https://numpy.org/doc/2.5/reference/generated/numpy.percentile.html and https://numpy.org/doc/2.5/reference/generated/numpy.quantile.html (opened 2026-12-08 for the second repair). The quantile notes describe “interpolating between adjacent elements”. Used to define the measured 90th-percentile angle.
19. NumPy Developers. “numpy.random.Generator.normal”, NumPy v2.5 Manual. https://numpy.org/doc/2.5/reference/random/generated/numpy.random.Generator.normal.html (opened 2026-12-08 for the second repair). “The probability density for the Gaussian distribution” precedes `p(x) = exp(−(x−μ)²/(2σ²))/√(2πσ²)`. Used with `μ = 0`, `σ = 1` in the joint-density derivation. The second repair's source checks are recorded in `runs/prereq_steps_20261208/second_pass/071_disposition.md`; it does not recheck the inherited bibliography.

The mathematics of the lesson (the spectral theorem, the SVD, covariance, Hoeffding's inequality and the singular-value perturbation bound) is proved in the course's own lessons 028, 029, 055, 058 and 069, which this lesson's Prerequisites section links.

**Secondary sources to expand with**

- Lloyd N. Trefethen and David Bau III, *Numerical Linear Algebra* (SIAM, 1997): the SVD, its geometry, and how it is computed. (Book; not opened online for this lesson.)
- Gilbert Strang, *Introduction to Linear Algebra*, the chapter on the SVD and principal components: a slower route to the same decomposition. (Book; not opened online.)
- Jonathon Shlens, "A Tutorial on Principal Component Analysis", arXiv:1404.1100 (https://arxiv.org/abs/1404.1100): a derivation of PCA from the covariance matrix and from the SVD, with its assumptions listed. For this lesson an automatic summary of the paper was read through alphaXiv, not the PDF itself; treat this entry as a reading suggestion only.
- Wikipedia, "Bootstrapping (statistics)", https://en.wikipedia.org/wiki/Bootstrapping_(statistics) (accessed 2026-12-08): the resampling procedure, with the attribution "The bootstrap was first described by Bradley Efron in 'Bootstrap methods: another look at the jackknife' (1979)".
- The main tutorial's [Chapter 20](../../../tutorial/20_inside_a_trained_transformer.md), section 20.13, on what descriptive tools do not show.

**Unverified**

- Ian T. Jolliffe and Jorge Cadima, "Principal component analysis: a review and recent developments", *Philosophical Transactions of the Royal Society A*, 2016. The publisher's page returned HTTP 403 and the PubMed Central copy returned a verification screen, so the article could not be opened. It is listed as a likely good review; nothing in this lesson relies on it. The attribution of PCA to Pearson (1901) and Hotelling (1933) is not stated in this lesson because no source for it could be opened.
- Bradley Efron, "Bootstrap Methods: Another Look at the Jackknife", *The Annals of Statistics* 7(1), 1979. The Project Euclid page returned no readable text. The year and title above are taken from the Wikipedia page listed under secondary sources.
