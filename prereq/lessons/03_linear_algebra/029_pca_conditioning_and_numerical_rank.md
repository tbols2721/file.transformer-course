# 029 PCA conditioning and numerical rank

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. After each section there is a "Step by step" part that slows the section down: how to say each formula aloud, which questions to ask about it, the arithmetic by hand with one operation per step, the same calculation in Python explained line by line, and a picture. Run every snippet yourself, and write down your prediction of the output before you run it. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it. The snippets begin in plain Python (lists, loops and `fractions.Fraction`, which stores exact fractions) and then repeat the calculation in NumPy, the array library that the step-by-step part of [lesson 021](021_vectors_and_shapes.md) introduced.

New to the Python in these snippets? Read [Python for the step-by-step layer](../../references/000_python_for_the_step_by_step_layer.md) first; its lookup table says what every construct used here means.

## Prerequisites

Complete lesson 028. You need means, matrix shapes, symmetric PSD matrices, orthonormal eigenvectors, SVD, and least squares. This lesson defines descriptive variance for a finite dataset. Probabilistic interpretation, estimation uncertainty, and population claims will require the later statistics track.

## Learning goals

Center a data matrix and derive a principal component from a variance objective. Calculate reconstruction error and explained variance for a small dataset. Distinguish exact rank from numerical rank. Bound sensitivity in a linear solve and explain why forming normal equations can worsen floating-point difficulties.

## Fix the data orientation before calculating

Let X have m rows of observations and n columns of features. Entry X_ij is feature j in observation i. Define the mean of feature j as `μ_j=(1/m)Σ_i X_ij`, and centered entries `C_ij=X_ij−μ_j`. Use m≥2 for the variance normalization below.

The **sample covariance matrix** here is the descriptive matrix `S=CᵀC/(m−1)`. Its diagonal entry S_jj is the sum of squared deviations of feature j divided by m−1, called its sample variance. Off-diagonal entries multiply centered feature deviations before summing; they measure signed joint variation. These are arithmetic definitions on a finite table. Calling this an unbiased estimator of a population covariance would require additional sampling assumptions not supplied by the table alone.

S is n-by-n and symmetric PSD because it is a positive multiple of a Gram matrix. It has at most min(n,m−1) rank: centered columns lie in the subspace of ℝᵐ perpendicular to the all-ones vector. Centering therefore removes at least one available observation-space direction.

### Step by step: the data table, its means, the centered table and the covariance matrix

This part takes the section above one idea at a time: which way the table is laid out, what a feature mean is, what centering does, how each entry of `S = CᵀC/(m−1)` is computed, why `S` is symmetric and positive semidefinite, and why its rank cannot exceed `min(n, m−1)`.

One small dataset is used through this part and the next. It has three observations and two features:

```text
            feature 0   feature 1
row 0           2           1
row 1           4           5
row 2           6           3
```

#### Idea 1: rows are observations, columns are features

**Say it aloud.** Read `X_ij` symbol by symbol as "X sub i j". Read it by meaning as "the value of feature j in observation i". Read "X is m by n" as "X has m rows and n columns: m observations, n features". For the table above say "X is three by two: three observations, two features." Do not say "X is two by three" because the table has two columns; the row count is always said first.

**How to think about it.** Ask these questions in order.

1. *What kind of object is this?* `X` is a matrix: a rectangular table of numbers. It is data, not a map that you intend to apply to vectors. That is a change from lessons 023 to 028, where a matrix was usually a linear map.
2. *What does one row mean?* One row is one **observation**: one thing that was measured (one person, one image, one token). Row 1 of the table is the observation `(4, 5)`.
3. *What does one column mean?* One column is one **feature**: one kind of measurement taken on every observation (height, brightness, one coordinate of an embedding). Column 0 of the table is `(2, 4, 6)`.
4. *What is fixed and what varies?* `m` and `n` are fixed by the table. The index `i` runs over rows and the index `j` over columns.
5. *What would break it?* The other orientation. Some books and some library functions put features in rows and observations in columns. Every formula in this lesson then changes: `CᵀC` becomes `CCᵀ`. The lesson's title for this section is an instruction: fix the orientation before you calculate.
6. *What is it not saying?* The orientation says nothing about which rows are similar or which features matter. It is a storage convention.

In Python the mathematical entry `X_ij` with `i` counted from 1 is `X[i-1][j-1]`. This layer counts rows and columns from 0, as Python does, so "row 0" is the first row and `X[1][0]` is the 4 in the table.

#### Idea 2: the mean of a feature, and centering

**Say it aloud.** Read `μ_j = (1/m) Σ_i X_ij` symbol by symbol as "mu sub j equals one over m times the sum over i of X sub i j". The Greek letter `μ` is "mu" (pronounced "mew"). By meaning: "the mean of feature j is the total of column j divided by the number of rows." Read `C_ij = X_ij − μ_j` as "C sub i j equals X sub i j minus mu sub j", and by meaning "each entry minus the mean of its own column". The matrix `C` is "the centered data". Do not say "subtract the mean" without saying which mean: there is one mean per feature, not one mean for the whole table.

**How to think about it.**

1. *What kind of object is `μ_j`?* One number for each feature. Together the `n` means form a vector `μ` with `n` components, which is a point in feature space: the **mean observation**, also called the centroid.
2. *What kind of object is `C`?* A matrix with the same shape as `X`. Entry `C_ij` is a **deviation**: how far observation `i` is above (positive) or below (negative) the mean in feature `j`.
3. *What is fixed and what varies?* The sum `Σ_i` runs down a column: `j` is held fixed and `i` varies. Each column gets its own sum.
4. *What does centering do to the picture?* It moves the whole cloud of points so that its mean observation sits at the origin. It does not rotate the cloud, stretch it, or change any distance between two observations.
5. *What would break it?* `m = 0` (no rows; division by zero). The lesson asks for `m ≥ 2` because the next formula divides by `m − 1`.
6. *What is the smallest example?* One feature, two rows: values 3 and 7. Mean 5. Centered values −2 and 2.

**By hand, every step.** Center the table above.

1. Add column 0: `2 + 4 + 6 = 12`. (Sum over `i` with `j = 0`.)
2. Divide by the number of rows, `m = 3`: `μ_0 = 12/3 = 4`. (Definition of the mean.)
3. Add column 1: `1 + 5 + 3 = 9`. (Sum over `i` with `j = 1`.)
4. Divide by 3: `μ_1 = 9/3 = 3`. (Definition of the mean.)
5. Row 0, feature 0: `C_00 = 2 − 4 = −2`. (Definition of `C`, using the mean of column 0.)
6. Row 0, feature 1: `C_01 = 1 − 3 = −2`. (Using the mean of column 1.)
7. Row 1: `C_10 = 4 − 4 = 0` and `C_11 = 5 − 3 = 2`.
8. Row 2: `C_20 = 6 − 4 = 2` and `C_21 = 3 − 3 = 0`.

The centered table is

```text
C = [-2  -2]
    [ 0   2]
    [ 2   0].
```

Check by a different route: every column of a centered table sums to zero. Column 0: `−2 + 0 + 2 = 0`. Column 1: `−2 + 2 + 0 = 0`. Both agree.

Why the check always works, in symbols, one step at a time. Fix a feature `j`.

1. `Σ_i C_ij = Σ_i (X_ij − μ_j)`. (Definition of `C`.)
2. `= Σ_i X_ij − Σ_i μ_j`. (A sum of differences is the difference of the sums.)
3. `= Σ_i X_ij − m μ_j`. (`μ_j` does not depend on `i`, so adding it `m` times gives `m μ_j`.)
4. `= Σ_i X_ij − m · (1/m) Σ_i X_ij`. (Definition of `μ_j`.)
5. `= Σ_i X_ij − Σ_i X_ij = 0`. (`m · (1/m) = 1` because `m ≠ 0`.)

So the deviations of each feature always sum to zero. This fact is used twice below: in the rank bound, and to show that scores have mean zero.

**In Python, line by line.** Plain Python first: lists and loops, with `Fraction` so that a mean such as `7/3` would stay exact.

<!-- run:029-01 -->
```python
from fractions import Fraction

X = [[2, 1],
     [4, 5],
     [6, 3]]
m = len(X)        # number of observations (rows)
n = len(X[0])     # number of features (columns)
print("m =", m, " n =", n)

mu = []
for j in range(n):
    column_total = 0
    for i in range(m):
        column_total = column_total + X[i][j]
    mu.append(Fraction(column_total, m))
    print(f"feature {j}: total {column_total}, mean {mu[j]}")

C = [[X[i][j] - mu[j] for j in range(n)] for i in range(m)]
for i in range(m):
    print(f"row {i}: {X[i]} minus the means gives {[str(c) for c in C[i]]}")

for j in range(n):
    print(f"column {j} of C sums to {sum(C[i][j] for i in range(m))}")
```
<!-- out:029-01 -->
```text
m = 3  n = 2
feature 0: total 12, mean 4
feature 1: total 9, mean 3
row 0: [2, 1] minus the means gives ['-2', '-2']
row 1: [4, 5] minus the means gives ['0', '2']
row 2: [6, 3] minus the means gives ['2', '0']
column 0 of C sums to 0
column 1 of C sums to 0
```

- `from fractions import Fraction` loads the exact-fraction type. Say: "from fractions import Fraction."
- `X = [[2, 1], [4, 5], [6, 3]]` is a list of three rows; each row is a list of two numbers. `X[1]` is the row `[4, 5]` and `X[1][0]` is `4`. Say `X[i][j]` as "X at i, then at j".
- `m = len(X)` counts the rows, 3. `n = len(X[0])` counts the entries of the first row, 2. Say: "m is the length of X; n is the length of row zero."
- `for j in range(n):` runs its body once for `j = 0` and once for `j = 1`: one pass per feature.
- The inner loop `for i in range(m):` walks down column `j`. `column_total = column_total + X[i][j]` adds one entry to the running total. After the inner loop, `column_total` holds 12 for `j = 0` and 9 for `j = 1`.
- `mu.append(Fraction(column_total, m))` stores the exact mean. After both passes `mu` is the list `[Fraction(4, 1), Fraction(3, 1)]`, printed as `4` and `3`.
- `C = [[X[i][j] - mu[j] for j in range(n)] for i in range(m)]` is a list comprehension inside a list comprehension. Read it from the right: "for each row index i, build the list of `X[i][j] - mu[j]` for each column index j." The index on `mu` is `j`, the column index. Writing `mu[i]` there is the error to watch for.
- The last loop adds each column of `C` and prints 0 twice: the check from the hand calculation.

Now the same in NumPy. Three NumPy features are used. `X.mean(axis=0)` takes a mean along axis 0; axis 0 is the row index, so the mean runs down each column and leaves one number per column. `X - mu` subtracts a one-axis array of length `n` from an `m`-by-`n` array; NumPy repeats `mu` for every row (this rule is called **broadcasting**, and [lesson 030](030_tensors_shapes_and_contractions.md) studies it). `A @ B` is the matrix product and `C.T` is the transpose.

<!-- run:029-02 -->
```python
import numpy as np

X = np.array([[2.0, 1.0],
              [4.0, 5.0],
              [6.0, 3.0]])
m, n = X.shape
print("X.shape =", X.shape)

mu = X.mean(axis=0)
print("mu =", mu, " shape", mu.shape)

C = X - mu
print("C =")
print(C)
print("column sums of C:", C.sum(axis=0))

S = C.T @ C / (m - 1)
print("S =")
print(S)
print("np.cov agrees:", np.allclose(S, np.cov(X, rowvar=False)))

wrong = np.cov(X)
print("np.cov(X) without rowvar=False has shape", wrong.shape)
```
<!-- out:029-02 -->
```text
X.shape = (3, 2)
mu = [4. 3.]  shape (2,)
C =
[[-2. -2.]
 [ 0.  2.]
 [ 2.  0.]]
column sums of C: [0. 0.]
S =
[[4. 2.]
 [2. 4.]]
np.cov agrees: True
np.cov(X) without rowvar=False has shape (3, 3)
```

- `X = np.array([...])` builds a 3-by-2 array of floats. `X.shape` is the tuple `(3, 2)`: rows first, then columns.
- `m, n = X.shape` unpacks the tuple: `m` is 3 and `n` is 2.
- `mu = X.mean(axis=0)` is `[4. 3.]` with shape `(2,)`. Say: "mu is the mean of X along axis zero." The axis you name is the axis that disappears: axis 0 had length 3 and is gone; the result has one entry per column. `X.mean(axis=1)` would give three row means, which is not what the lesson defines.
- `C = X - mu` subtracts 4 from every entry of column 0 and 3 from every entry of column 1. Say: "C is X minus mu, with mu reused for every row."
- `C.sum(axis=0)` adds down each column and prints `[0. 0.]`.
- `S = C.T @ C / (m - 1)` is the covariance matrix of Idea 3 below. `C.T` has shape `(2, 3)`, `C` has shape `(3, 2)`, and the product has shape `(2, 2)`. Say: "S is C transpose times C, divided by m minus one."
- `np.cov(X, rowvar=False)` is NumPy's own covariance function. `rowvar=False` tells it that columns are the variables (features). Its default divisor is `m − 1` (primary source 2). `np.allclose` compares two float arrays within a small tolerance and returns one boolean.
- The last two lines show what happens when `rowvar=False` is forgotten: `np.cov(X)` treats each of the three rows as a variable and returns a 3-by-3 matrix. No error is raised. The shape is the only warning.

**Picture.** Look at the left panel first: the three observations as points, with feature 0 on the horizontal axis and feature 1 on the vertical axis. The cross marks the mean observation `(4, 3)`. The dashed arrows from the cross to the points are the deviations: the rows of `C`. Then look at the right panel: the same three points after centering. The cross is now at the origin and the arrows are unchanged in length and direction. Conclude that centering is a shift of the whole cloud and that it changes no distance between observations.

![Two panels: three data points with their mean marked and deviation arrows drawn from the mean, and the same points after centering with the mean at the origin](../../figures/029_centering.png)

#### Idea 3: the sample covariance matrix, entry by entry

**Say it aloud.** Read `S = CᵀC/(m−1)` symbol by symbol as "S equals C transpose C over m minus one". By meaning: "for every pair of features, multiply their deviations row by row, add the products, and divide by one less than the number of rows." Read `S_jj` as "S sub j j", by meaning "the sample variance of feature j". Read `S_jk` with `j ≠ k` as "the sample covariance of features j and k". Do not read `CᵀC` as "C squared": `C` is 3-by-2 and cannot be multiplied by itself.

**How to think about it.**

1. *What kind of object is `S`?* A square matrix, `n`-by-`n`: one row and one column per feature. The number of observations `m` does not appear in its shape.
2. *What is one entry?* By the definition of the matrix product (lesson 023), `(CᵀC)_jk = Σ_i C_ij C_ik`: the dot product of column `j` of `C` with column `k` of `C`.
3. *What do the signs mean?* A product `C_ij C_ik` is positive when observation `i` is on the same side of the mean in both features, and negative when it is on opposite sides. A positive `S_jk` means that the same-side rows outweigh the opposite-side rows.
4. *What are the units?* If feature `j` is in metres and feature `k` in seconds, `S_jk` is in metre-seconds and `S_jj` in square metres. The entries of `S` do not all have the same unit unless the features do.
5. *Why `m − 1` and not `m`?* The lesson defines it this way and calls the result the sample covariance. Both divisors are in use; the choice changes every entry of `S` by the same factor `m/(m−1)` and changes no direction found later. The lesson is careful not to claim more: the statement that `m − 1` gives an "unbiased estimator" needs assumptions about how the rows were sampled, which the statistics track supplies.
6. *What would break it?* `m = 1`: division by zero. Forgetting to center: the result then measures something else (the "Common mistake" of the next part shows it).

**By hand, every step.** Compute `CᵀC` and `S` for the centered table. The columns of `C` are `c_0 = (−2, 0, 2)` and `c_1 = (−2, 2, 0)`.

1. Entry `(0,0)`: `c_0 · c_0 = (−2)(−2) + (0)(0) + (2)(2)`. (Dot product of column 0 with itself.)
2. `= 4 + 0 + 4 = 8`.
3. Entry `(0,1)`: `c_0 · c_1 = (−2)(−2) + (0)(2) + (2)(0)`. (Column 0 with column 1.)
4. `= 4 + 0 + 0 = 4`.
5. Entry `(1,0)`: `c_1 · c_0 = 4`. (A dot product does not depend on the order of its two vectors.)
6. Entry `(1,1)`: `c_1 · c_1 = (−2)(−2) + (2)(2) + (0)(0) = 4 + 4 + 0 = 8`.
7. So `CᵀC = [[8, 4], [4, 8]]`.
8. Divide every entry by `m − 1 = 2`: `S = [[4, 2], [2, 4]]`. (Definition of `S`.)

Read the result: the sample variance of feature 0 is 4, the sample variance of feature 1 is 4, and their sample covariance is 2.

Check by a different route: compute the variance of feature 0 straight from its definition, the sum of squared deviations divided by `m − 1`. The deviations are −2, 0, 2. Their squares are 4, 0, 4. The sum is 8. `8/2 = 4`. It agrees with `S_00`.

**In Python, line by line.** The triple loop below is the definition of `CᵀC` written out. Nothing is hidden inside a library call.

<!-- run:029-03 -->
```python
from fractions import Fraction

C = [[-2, -2],
     [0, 2],
     [2, 0]]
m, n = 3, 2

G = [[0, 0], [0, 0]]              # G will hold C-transpose times C
for j in range(n):
    for k in range(n):
        terms = [C[i][j] * C[i][k] for i in range(m)]
        G[j][k] = sum(terms)
        print(f"G[{j}][{k}] = sum of column {j} times column {k} = {terms} -> {G[j][k]}")

S = [[Fraction(G[j][k], m - 1) for k in range(n)] for j in range(n)]
print("C^T C =", G)
print("S     =", [[str(v) for v in row] for row in S])
print("symmetric:", S[0][1] == S[1][0])
```
<!-- out:029-03 -->
```text
G[0][0] = sum of column 0 times column 0 = [4, 0, 4] -> 8
G[0][1] = sum of column 0 times column 1 = [4, 0, 0] -> 4
G[1][0] = sum of column 1 times column 0 = [4, 0, 0] -> 4
G[1][1] = sum of column 1 times column 1 = [4, 4, 0] -> 8
C^T C = [[8, 4], [4, 8]]
S     = [['4', '2'], ['2', '4']]
symmetric: True
```

- `G = [[0, 0], [0, 0]]` makes a 2-by-2 table of zeros to fill in. The name `G` stands for **Gram matrix**: the matrix of all dot products between the columns of `C` (lesson 027 used this word for `AᵀA`).
- `for j in range(n):` and `for k in range(n):` visit every pair of features: `(0,0)`, `(0,1)`, `(1,0)`, `(1,1)`.
- `terms = [C[i][j] * C[i][k] for i in range(m)]` is the list of row-by-row products for this pair. For the pair `(0,1)` it is `[4, 0, 0]`: row 0 contributes `(−2)(−2) = 4`, row 1 contributes `0 · 2 = 0`, row 2 contributes `2 · 0 = 0`.
- `G[j][k] = sum(terms)` adds them. Say: "G at j k is the sum over rows of C at i j times C at i k."
- `S = [[Fraction(G[j][k], m - 1) ...` divides each entry by `m − 1` exactly.
- `S[0][1] == S[1][0]` prints `True`: the matrix is symmetric.

**Common mistake.** Taking the mean along the wrong axis. The code runs and the shapes can even match, so no error message warns you.

<!-- run:029-04 -->
```python
import numpy as np

X = np.array([[2.0, 1.0],
              [4.0, 5.0],
              [6.0, 3.0]])

wrong = X - X.mean(axis=1, keepdims=True)
print("row means:", X.mean(axis=1))
print("wrong (each row minus its own mean):")
print(wrong)
print("column sums:", wrong.sum(axis=0), " row sums:", wrong.sum(axis=1))

right = X - X.mean(axis=0)
print("right column sums:", right.sum(axis=0))

try:
    X - X.mean(axis=1)
except ValueError as e:
    print(type(e).__name__ + ":", e)
```
<!-- out:029-04 -->
```text
row means: [1.5 4.5 4.5]
wrong (each row minus its own mean):
[[ 0.5 -0.5]
 [-0.5  0.5]
 [ 1.5 -1.5]]
column sums: [ 1.5 -1.5]  row sums: [0. 0. 0.]
right column sums: [0. 0.]
ValueError: operands could not be broadcast together with shapes (3,2) (3,) 
```

The first result, `wrong`, used `axis=1`: it subtracted each row's own mean from that row. Its columns no longer sum to zero (they sum to `1.5` and `−1.5`), and each of its rows sums to zero instead. The row-centered table answers a different question ("how does each feature of this observation compare with the observation's own average?") and is not the `C` of this lesson. How to notice: after centering, print the column sums; they must all be zero up to rounding. The repair is `axis=0` for a table whose rows are observations. The option `keepdims=True` was needed to make the wrong version run at all: without it, `X.mean(axis=1)` has shape `(3,)`, which cannot be subtracted from a `(3, 2)` array, and NumPy raises the `ValueError` shown on the last line. Why the one fails and the other runs: NumPy lines up the shapes from the right. A `(3,)` array is lined up with the last axis of the `(3, 2)` array, which has length 2, and 3 against 2 does not match. `keepdims=True` keeps the reduced axis as an axis of length 1 (primary source 1), so `X.mean(axis=1, keepdims=True)` has shape `(3, 1)`: one row per observation, one column, holding `1.5`, `4.5`, `4.5`. Lined up from the right, 1 against 2 is allowed, because an axis of length 1 is repeated to the needed length, and 3 against 3 matches. So each row's mean is subtracted from both entries of that row. (Lesson 030 states the full broadcasting rule.) A table with as many rows as columns would not have raised that error.

#### Idea 4: S is symmetric and positive semidefinite

The section says that `S` is "symmetric PSD because it is a positive multiple of a Gram matrix". Here is that sentence as a proof with every step shown. Lesson 028 defined both words: `S` is **symmetric** when `Sᵀ = S`, and a symmetric `S` is **positive semidefinite** (PSD) when `xᵀSx ≥ 0` for every vector `x`.

**Say it aloud.** Read `xᵀSx ≥ 0` as "x transpose S x is greater than or equal to zero". By meaning: "the quadratic form of S is never negative, whichever vector is put in."

**How to think about it.** What is to be shown: two things, symmetry and `xᵀSx ≥ 0` for all `x` in `ℝⁿ`. What may be assumed: `S = CᵀC/(m−1)` with `m ≥ 2`, and the rules of the transpose from lesson 023: `(AB)ᵀ = BᵀAᵀ` and `(Aᵀ)ᵀ = A`.

**By hand, every step.** Symmetry first.

1. `Sᵀ = (CᵀC/(m−1))ᵀ`. (Definition of `S`.)
2. `= (CᵀC)ᵀ/(m−1)`. (The transpose of a scalar multiple is the scalar multiple of the transpose.)
3. `= Cᵀ(Cᵀ)ᵀ/(m−1)`. (Transpose of a product reverses the order.)
4. `= CᵀC/(m−1)`. (Transposing twice returns the matrix.)
5. `= S`. (Definition of `S`.)

Now the sign. Let `x` be any vector in `ℝⁿ`.

1. `xᵀSx = xᵀCᵀCx/(m−1)`. (Definition of `S`.)
2. `= (Cx)ᵀ(Cx)/(m−1)`. (`xᵀCᵀ = (Cx)ᵀ`, the product rule for transposes read backwards.)
3. `= ‖Cx‖²/(m−1)`. (For any vector `y`, `yᵀy` is the sum of the squares of its components, which is `‖y‖²`.)
4. `‖Cx‖² ≥ 0`. (A sum of squares of real numbers is not negative.)
5. `m − 1 > 0`. (This is where the hypothesis `m ≥ 2` is used.)
6. So `xᵀSx ≥ 0`. (A nonnegative number divided by a positive number is nonnegative.)

Concrete check with the example: take `x = (1, −1)`. `Cx` has entries `(−2)(1) + (−2)(−1) = 0`, `(0)(1) + (2)(−1) = −2`, `(2)(1) + (0)(−1) = 2`, so `‖Cx‖² = 0 + 4 + 4 = 8` and `xᵀSx = 8/2 = 4`. By the other route: `Sx = (4·1 + 2·(−1), 2·1 + 4·(−1)) = (2, −2)` and `xᵀ(Sx) = (1)(2) + (−1)(−2) = 4`. The two agree.

What it is not saying: PSD allows `xᵀSx = 0` for a nonzero `x`. That happens exactly when `Cx = 0`: some combination of the features is the same constant in every observation. Then `S` is not positive definite.

#### Idea 5: the rank of S is at most min(n, m − 1)

**Say it aloud.** Read `rank(S) ≤ min(n, m−1)` as "the rank of S is at most the smaller of n and m minus one". By meaning: "a covariance matrix built from m observations cannot have more than m minus one independent directions, however many features there are."

**How to think about it.** This matters whenever there are more features than observations, which is the usual case for embeddings: 10 sentences with 768 features each give a 768-by-768 matrix `S` of rank at most 9. What is to be shown: `rank(S) ≤ n` and `rank(S) ≤ m − 1`. What may be assumed: every column of `C` sums to zero (Idea 2); the rank–nullity theorem of [lesson 025](025_spaces_bases_rank_and_nullspace.md) (for a matrix with `p` columns, rank plus nullity equals `p`), and the fact from the same lesson that a subspace has dimension at most that of the space containing it.

**By hand, every step.**

1. Let `J` be the 1-by-`m` matrix `[1 1 ... 1]`. For a vector `y` in `ℝᵐ`, the product `Jy` is the one-component vector holding `y_1 + y_2 + ... + y_m`, the sum of the components of `y`. (Definition of matrix times vector.)
2. Let `W` be the nullspace of `J`: the set of all `y` in `ℝᵐ` whose components sum to zero. Every column of `C` sums to zero (Idea 2), so every column of `C` is in `W`.
3. `J` is not the zero matrix and has one row, so `rank(J) = 1`. (Its column space is all of `ℝ¹`.)
4. `J` has `m` columns, so `dim W = nullity(J) = m − rank(J) = m − 1`. (Rank–nullity.)
5. The column space of `C` is spanned by vectors of `W`, so it is a subspace of `W`, and a subspace cannot have a larger dimension than the space that contains it. Therefore `rank(C) = dim col(C) ≤ dim W = m − 1`.
6. `rank(C) ≤ n`, because `C` has `n` columns and the rank is the number of independent columns. So `rank(C) ≤ min(n, m−1)`.
7. `S` and `C` have the same nullspace. If `Cx = 0` then `Sx = CᵀCx/(m−1) = 0`. In the other direction, if `Sx = 0` then `xᵀSx = 0`, so `‖Cx‖²/(m−1) = 0` (Idea 4), so `Cx = 0`.
8. `S` and `C` both have `n` columns and equal nullity, so they have equal rank. (Rank–nullity applied to each.) Therefore `rank(S) = rank(C) ≤ min(n, m−1)`.

Where each hypothesis is used: centering in step 2; `m ≥ 2` in step 7, to divide by `m − 1`. Without centering the bound would be `min(n, m)`.

The section's last sentence, "centering therefore removes at least one available observation-space direction", is steps 2 to 5 in words: the columns of `C` are vectors in `ℝᵐ` whose components sum to zero, which is the same as being perpendicular to the all-ones vector, so they span at most `m − 1` dimensions, not `m`.

**In Python, line by line.** A table with two observations and four features: the bound is `min(4, 1) = 1`.

<!-- run:029-05 -->
```python
import numpy as np

X = np.array([[1.0, 2.0, 3.0, 4.0],
              [3.0, 2.0, 5.0, 0.0]])
m, n = X.shape
C = X - X.mean(axis=0)
S = C.T @ C / (m - 1)
print("m =", m, " n =", n, " so S is", S.shape)
print("C =")
print(C)
print("rank of C:", np.linalg.matrix_rank(C))
print("rank of S:", np.linalg.matrix_rank(S))
print("bound min(n, m-1) =", min(n, m - 1))
ones = np.ones(m)
print("ones @ C =", ones @ C)
```
<!-- out:029-05 -->
```text
m = 2  n = 4  so S is (4, 4)
C =
[[-1.  0. -1.  2.]
 [ 1.  0.  1. -2.]]
rank of C: 1
rank of S: 1
bound min(n, m-1) = 1
ones @ C = [0. 0. 0. 0.]
```

- `X` has shape `(2, 4)`: `m = 2`, `n = 4`. More features than observations.
- `C = X - X.mean(axis=0)` centers it. With two rows, each centered column is `(−d, d)`: the two rows of `C` are negatives of each other.
- `S` is 4-by-4, yet `np.linalg.matrix_rank(S)` prints 1. The function counts the singular values above a tolerance; the last section of this lesson examines that tolerance. Say: "the rank of S is one."
- `ones @ C` multiplies the all-ones vector by `C` from the left, which adds the rows of `C`. It prints four zeros: every column of `C` sums to zero, which is step 2 of the proof.

**Why a researcher cares.** Every analysis of hidden states starts with these choices: which axis is the observation axis, whether to center, and which divisor to use. A residual-stream matrix with one row per token and one column per model dimension is an `X` in this lesson's orientation. The main tutorial's linear-algebra foundations give the same definitions in [section 24, "PCA: fitting coordinates to data"](../../../tutorial/00_math_foundations_2_linear_algebra.md#pca). The rank bound is the reason a covariance matrix estimated from fewer observations than features is always singular; a paper that inverts such a matrix without saying how it was regularized has left out a step.

## A principal direction maximizes projected variance

For a unit feature-space direction v∈ℝⁿ, each observation's coordinate along it is the corresponding entry of Cv. These are **scores**. Their mean is zero, and their sample variance is:

```text
‖Cv‖²/(m−1) = vᵀSv.
```

**Principal component analysis**, PCA, chooses orthonormal directions maximizing this projected variance successively. By the spectral theorem, write `S=QΛQᵀ` with eigenvalues `λ₁≥...≥λ_n≥0`. For a unit v, let a=Qᵀv; orthogonality gives Σa_i²=1. Then:

```text
vᵀSv = Σ_i λ_i a_i² ≤ λ₁ Σ_i a_i² = λ₁.
```

The first eigenvector attains equality. Constraining the next direction to be perpendicular to it leaves the remaining coordinates and makes λ₂ the next maximum. This derives PCA's variance objective from the symmetric decomposition, rather than treating an eigensolver as the definition of insight.

If C=UΣVᵀ, the right singular vectors in V are these feature directions and `λ_i=σ_i²/(m−1)`. For k selected directions in V_k, scores are Z=CV_k, shape m-by-k. Reconstruct the centered data by `C_hat=ZV_kᵀ=CV_kV_kᵀ`; then add the feature means to recover the data's original location.

### Step by step: scores, projected variance, and why the best direction is an eigenvector

This part slows down five ideas: what a unit direction and a score are, why the variance of the scores equals `vᵀSv`, the proof that no unit direction beats the top eigenvector, what "successively" means for the second direction, and how the singular value decomposition of `C` gives the same directions together with scores and a reconstruction. It uses the three-row dataset of the previous part: `C = [[−2, −2], [0, 2], [2, 0]]`, `S = [[4, 2], [2, 4]]`, `m = 3`.

#### Idea 1: a unit direction and the score of an observation along it

**Say it aloud.** Read `v ∈ ℝⁿ` as "v in R n": v is a vector with n real components. A **unit vector** has length one: `‖v‖ = 1`. Read `Cv` as "C v" or "C times v". By meaning: "for each observation, the dot product of its centered row with v". Entry `i` of `Cv` is the **score** of observation `i` along `v`. Do not say "the projection of the data" for `Cv`: `Cv` is a list of `m` numbers (coordinates along `v`), and the projected points are those numbers times `v`.

**How to think about it.**

1. *What kind of object is `v`?* A vector in feature space: it has one component per feature, `n` in all. It is a direction you choose to look along. It is not an observation.
2. *What kind of object is `Cv`?* A vector with `m` components, one per observation. Shape check: `C` is `m`-by-`n`, `v` is `n`-by-1, the product is `m`-by-1.
3. *What does one score measure?* Lesson 027 showed that for a unit vector `v`, the dot product `c · v` is the signed length of the shadow of `c` on the line through `v`. A score of −2.8 means "2.8 units from the mean, on the side opposite to where `v` points".
4. *Why must `v` have length one?* If `v` is replaced by `5v`, every score is multiplied by 5 and the variance of the scores by 25. Without a fixed length the question "which direction gives the largest variance" has no answer: you could always double `v`. The unit length removes that freedom.
5. *What is fixed and what varies?* The data `C` is fixed. The direction `v` varies over all unit vectors: in two dimensions, over the points of the unit circle.

**By hand, every step.** Take `v = (3/5, 4/5)`.

1. Check the length: `(3/5)² + (4/5)² = 9/25 + 16/25 = 25/25 = 1`. So `‖v‖ = 1`. (Definition of length.)
2. Score of row 0, `(−2, −2)`: `(−2)(3/5) + (−2)(4/5) = −6/5 − 8/5 = −14/5`. (Dot product.)
3. Score of row 1, `(0, 2)`: `(0)(3/5) + (2)(4/5) = 8/5`.
4. Score of row 2, `(2, 0)`: `(2)(3/5) + (0)(4/5) = 6/5`.
5. Mean of the scores: `(−14/5 + 8/5 + 6/5)/3 = 0/3 = 0`.
6. Squares of the scores: `196/25`, `64/25`, `36/25`. Their sum: `296/25`.
7. Sample variance of the scores: divide by `m − 1 = 2`: `296/50 = 148/25 = 5.92`.

The mean in step 5 is zero for every `v`, and here is why. `Σ_i (Cv)_i = Σ_i Σ_j C_ij v_j` (definition of `Cv`) `= Σ_j v_j Σ_i C_ij` (the order of two finite sums can be exchanged, and `v_j` does not depend on `i`) `= Σ_j v_j · 0 = 0` (each column of `C` sums to zero). Because the mean is zero, the variance of the scores is the sum of their squares divided by `m − 1`, with nothing to subtract first.

#### Idea 2: the variance of the scores equals vᵀSv

**Say it aloud.** Read `‖Cv‖²/(m−1) = vᵀSv` as "the norm of C v, squared, over m minus one, equals v transpose S v". By meaning: "the sample variance of the scores along v can be read off the covariance matrix, without going back to the data."

**How to think about it.** The left side needs the data: `m` rows. The right side needs only `S`, an `n`-by-`n` summary. So `S` holds the projected variance of the data along every direction at once. The function `v ↦ vᵀSv` is the quadratic form of `S` from lesson 028.

**By hand, every step.** In symbols first.

1. The scores have mean zero (Idea 1), so their sample variance is `Σ_i (Cv)_i² / (m−1)`. (Definition of sample variance for a list with mean zero.)
2. `Σ_i (Cv)_i² = ‖Cv‖²`. (Definition of the norm.)
3. `‖Cv‖² = (Cv)ᵀ(Cv)`. (`yᵀy = ‖y‖²`.)
4. `= vᵀCᵀCv`. (Transpose of a product.)
5. Divide by `m − 1`: `‖Cv‖²/(m−1) = vᵀ (CᵀC/(m−1)) v = vᵀSv`. (Definition of `S`.)

With the numbers, for `v = (3/5, 4/5)`:

1. `Sv`, first component: `4 · 3/5 + 2 · 4/5 = 12/5 + 8/5 = 20/5 = 4`.
2. `Sv`, second component: `2 · 3/5 + 4 · 4/5 = 6/5 + 16/5 = 22/5`.
3. `vᵀ(Sv) = (3/5)(4) + (4/5)(22/5) = 12/5 + 88/25 = 60/25 + 88/25 = 148/25`.

It equals the variance found in Idea 1, step 7, by the other route.

**In Python, line by line.** Plain Python with exact fractions, for four unit directions.

<!-- run:029-06 -->
```python
from fractions import Fraction as F

C = [[-2, -2], [0, 2], [2, 0]]
S = [[4, 2], [2, 4]]
m = 3

def report(name, v):
    length_squared = v[0] * v[0] + v[1] * v[1]
    scores = [row[0] * v[0] + row[1] * v[1] for row in C]
    mean = sum(scores) / m
    variance = sum(z * z for z in scores) / (m - 1)
    Sv = [S[0][0] * v[0] + S[0][1] * v[1], S[1][0] * v[0] + S[1][1] * v[1]]
    quadratic_form = v[0] * Sv[0] + v[1] * Sv[1]
    print(name)
    print("  length squared:", length_squared)
    print("  scores:", [str(z) for z in scores], " mean:", mean)
    print("  variance of scores:", variance, " v^T S v:", quadratic_form)

report("v = (1, 0)", [F(1), F(0)])
report("v = (0, 1)", [F(0), F(1)])
report("v = (3/5, 4/5)", [F(3, 5), F(4, 5)])
report("v = (4/5, -3/5)", [F(4, 5), F(-3, 5)])
```
<!-- out:029-06 -->
```text
v = (1, 0)
  length squared: 1
  scores: ['-2', '0', '2']  mean: 0
  variance of scores: 4  v^T S v: 4
v = (0, 1)
  length squared: 1
  scores: ['-2', '2', '0']  mean: 0
  variance of scores: 4  v^T S v: 4
v = (3/5, 4/5)
  length squared: 1
  scores: ['-14/5', '8/5', '6/5']  mean: 0
  variance of scores: 148/25  v^T S v: 148/25
v = (4/5, -3/5)
  length squared: 1
  scores: ['-2/5', '-6/5', '8/5']  mean: 0
  variance of scores: 52/25  v^T S v: 52/25
```

- `from fractions import Fraction as F` gives the type the short name `F`, so `F(3, 5)` is the exact number three fifths.
- `def report(name, v):` defines a function with two inputs: a label and a direction.
- `length_squared = v[0] * v[0] + v[1] * v[1]` is `‖v‖²`. It prints 1 for all four directions, so all four are unit vectors.
- `scores = [row[0] * v[0] + row[1] * v[1] for row in C]` computes one dot product per row of `C`. Say: "the scores are, for each row of C, the row dotted with v."
- `mean = sum(scores) / m` is 0 every time.
- `variance = sum(z * z for z in scores) / (m - 1)` is the left side of the identity.
- `Sv = [...]` is the matrix `S` times the vector `v`, written out for two components, and `quadratic_form = v[0] * Sv[0] + v[1] * Sv[1]` is `vᵀSv`, the right side.
- The two printed numbers agree on every line: `4` and `4`, `4` and `4`, `148/25` and `148/25`, `52/25` and `52/25`.

Notice also that `(3/5, 4/5)` and `(4/5, −3/5)` are perpendicular, and their variances add to `148/25 + 52/25 = 200/25 = 8`, the same total as `4 + 4` for the two coordinate directions. The total variance is shared out among perpendicular directions; a direction that takes more leaves less for the other.

#### Idea 3: no unit direction beats the top eigenvector

This is the proof in the section, with every step. The section's display is `vᵀSv = Σ_i λ_i a_i² ≤ λ₁ Σ_i a_i² = λ₁`.

**Say it aloud.** Read `S = QΛQᵀ` as "S equals Q lambda Q transpose". `Λ` is the capital Greek letter lambda, used for the diagonal matrix of eigenvalues; `λ₁` is "lambda one", the largest eigenvalue. Read the display as "v transpose S v equals the sum over i of lambda i times a i squared, which is at most lambda one times the sum of a i squared, which equals lambda one". By meaning: "the projected variance is a weighted average of the eigenvalues, with weights that are not negative and add to one, so it cannot exceed the largest eigenvalue."

**How to think about it.** What is to be shown: for every unit vector `v`, `vᵀSv ≤ λ₁`, and some unit vector reaches `λ₁`. What may be assumed: `S` is symmetric (shown in the previous part), so the spectral theorem of lesson 028 gives `S = QΛQᵀ` with `Q` orthogonal (`QᵀQ = QQᵀ = I`) and `Λ` diagonal with entries `λ₁ ≥ λ₂ ≥ ... ≥ λ_n`; and all `λ_i ≥ 0` because `S` is PSD. The idea of the proof: change coordinates so that `S` becomes diagonal. In the new coordinates the quadratic form has no cross terms, and the largest coefficient wins.

**By hand, every step.** Let `v` be any unit vector.

1. Define `a = Qᵀv`. (A choice of new coordinates: `a_i` is the dot product of `v` with the `i`-th eigenvector, which is column `i` of `Q`.)
2. `v = Qa`. (Multiply step 1 on the left by `Q` and use `QQᵀ = I`.)
3. `Σ_i a_i² = aᵀa = (Qᵀv)ᵀ(Qᵀv) = vᵀQQᵀv = vᵀv = 1`. (Transpose of a product; `QQᵀ = I`; `v` is a unit vector. This is where the unit length is used.)
4. `vᵀSv = vᵀQΛQᵀv`. (Spectral theorem.)
5. `= (Qᵀv)ᵀ Λ (Qᵀv) = aᵀΛa`. (Transpose of a product; definition of `a`.)
6. `= Σ_i λ_i a_i²`. (`Λ` is diagonal, so `Λa` has components `λ_i a_i`, and the dot product with `a` gives `λ_i a_i²` summed over `i`.)
7. For each `i`: `λ_i a_i² ≤ λ₁ a_i²`. (`λ_i ≤ λ₁` by the ordering, and `a_i² ≥ 0`; multiplying an inequality by a nonnegative number keeps its direction.)
8. Add over `i`: `Σ_i λ_i a_i² ≤ λ₁ Σ_i a_i² = λ₁ · 1 = λ₁`. (Step 7 summed; step 3.)
9. Equality is reached: take `v = q₁`, the first column of `Q`. Then `a = Qᵀq₁ = (1, 0, ..., 0)` because the columns of `Q` are orthonormal, and `Σ_i λ_i a_i² = λ₁`.

So the maximum of `vᵀSv` over unit vectors is `λ₁`, reached at the eigenvector `q₁` (and at `−q₁`).

Now with the numbers. First find the eigenvalues and eigenvectors of `S = [[4, 2], [2, 4]]` by the method of lesson 026.

1. `det(S − λI) = (4 − λ)(4 − λ) − (2)(2)`. (Determinant of a 2-by-2 matrix.)
2. `= 16 − 8λ + λ² − 4 = λ² − 8λ + 12`. (Expand the product; collect terms.)
3. `= (λ − 6)(λ − 2)`. (Two numbers with product 12 and sum 8 are 6 and 2.)
4. The eigenvalues are `λ₁ = 6` and `λ₂ = 2`. (Roots of the characteristic polynomial, largest first.)
5. For `λ₁ = 6`: `S − 6I = [[−2, 2], [2, −2]]`. The equation `−2x + 2y = 0` gives `y = x`. A solution is `(1, 1)`, with length `√2`. The unit eigenvector is `q₁ = (1, 1)/√2`.
6. For `λ₂ = 2`: `S − 2I = [[2, 2], [2, 2]]`. The equation `2x + 2y = 0` gives `y = −x`. The unit eigenvector is `q₂ = (1, −1)/√2`.
7. Check `q₁`: `S(1, 1) = (4 + 2, 2 + 4) = (6, 6) = 6 · (1, 1)`. Check `q₂`: `S(1, −1) = (4 − 2, 2 − 4) = (2, −2) = 2 · (1, −1)`. Both agree.

Then the bound for `v = (3/5, 4/5)`:

1. `a₁ = q₁ · v = (3/5 + 4/5)/√2 = (7/5)/√2`, so `a₁² = (49/25)/2 = 49/50`.
2. `a₂ = q₂ · v = (3/5 − 4/5)/√2 = (−1/5)/√2`, so `a₂² = (1/25)/2 = 1/50`.
3. `a₁² + a₂² = 50/50 = 1`. (As step 3 of the proof requires.)
4. `λ₁a₁² + λ₂a₂² = 6 · 49/50 + 2 · 1/50 = 294/50 + 2/50 = 296/50 = 148/25`.
5. `148/25 = 5.92 ≤ 6 = λ₁`.

The value `148/25` is the same number as in Ideas 1 and 2: a third route to it. The direction `(3/5, 4/5)` puts 98 percent of its weight (`49/50`) on the first eigenvector, so its variance is close to 6 and still below it.

**In Python, line by line.** First a scan over directions in plain Python (the `math` module only), then the eigenvector calculation in NumPy.

<!-- run:029-07 -->
```python
import math

S = [[4.0, 2.0], [2.0, 4.0]]

best_angle, best_value = None, -1.0
worst_angle, worst_value = None, float("inf")
for degrees in range(0, 180, 15):
    t = math.radians(degrees)
    v = (math.cos(t), math.sin(t))
    value = v[0] * (S[0][0] * v[0] + S[0][1] * v[1]) + v[1] * (S[1][0] * v[0] + S[1][1] * v[1])
    bar = "#" * round(value * 5)
    print(f"{degrees:>3} degrees  v = ({v[0]:+.3f}, {v[1]:+.3f})  v^T S v = {value:.3f}  {bar}")
    if value > best_value:
        best_angle, best_value = degrees, value
    if value < worst_value:
        worst_angle, worst_value = degrees, value
print(f"largest : {best_value:.3f} at {best_angle} degrees")
print(f"smallest: {worst_value:.3f} at {worst_angle} degrees")
```
<!-- out:029-07 -->
```text
  0 degrees  v = (+1.000, +0.000)  v^T S v = 4.000  ####################
 15 degrees  v = (+0.966, +0.259)  v^T S v = 5.000  #########################
 30 degrees  v = (+0.866, +0.500)  v^T S v = 5.732  #############################
 45 degrees  v = (+0.707, +0.707)  v^T S v = 6.000  ##############################
 60 degrees  v = (+0.500, +0.866)  v^T S v = 5.732  #############################
 75 degrees  v = (+0.259, +0.966)  v^T S v = 5.000  #########################
 90 degrees  v = (+0.000, +1.000)  v^T S v = 4.000  ####################
105 degrees  v = (-0.259, +0.966)  v^T S v = 3.000  ###############
120 degrees  v = (-0.500, +0.866)  v^T S v = 2.268  ###########
135 degrees  v = (-0.707, +0.707)  v^T S v = 2.000  ##########
150 degrees  v = (-0.866, +0.500)  v^T S v = 2.268  ###########
165 degrees  v = (-0.966, +0.259)  v^T S v = 3.000  ###############
largest : 6.000 at 45 degrees
smallest: 2.000 at 135 degrees
```

- `import math` loads the standard mathematics module. `math.radians(degrees)` converts degrees to radians, the unit that `math.cos` and `math.sin` expect (lesson 017).
- `for degrees in range(0, 180, 15):` visits 0, 15, 30, ..., 165. It stops before 180 because the direction at 180 degrees is the negative of the direction at 0, and `v` and `−v` give the same variance.
- `v = (math.cos(t), math.sin(t))` is the unit vector at angle `t` from the horizontal axis: `cos² + sin² = 1`, so it has length one for every `t`.
- `value = v[0] * (...) + v[1] * (...)` is `vᵀSv` written out: the first bracket is the first component of `Sv`, the second bracket the second component.
- `bar = "#" * round(value * 5)` repeats the character `#` five times per unit of variance, to draw a rough bar chart in text.
- The two `if` statements keep the largest and smallest value seen. The scan finds the largest value 6.000 at 45 degrees, the direction `(1, 1)/√2`, and the smallest 2.000 at 135 degrees, the direction `(−1, 1)/√2`. These are `λ₁` and `λ₂` at `q₁` and `−q₂`.

A scan is evidence, not proof: it tried twelve directions. The proof above covers all of them.

<!-- run:029-08 -->
```python
import numpy as np

S = np.array([[4.0, 2.0], [2.0, 4.0]])
eigenvalues, Q = np.linalg.eigh(S)
print("eigh returns ascending eigenvalues:", eigenvalues)
order = np.argsort(eigenvalues)[::-1]
lam = eigenvalues[order]
Q = Q[:, order]
Q = Q * np.where(Q[0] < 0, -1.0, 1.0)   # sign convention: first component of each direction not negative
print("lambda, largest first:", lam)
print("Q (columns are unit eigenvectors):")
print(np.round(Q, 4))
print("Q^T Q =")
print(np.round(Q.T @ Q, 12) + 0.0)
first = np.array([-0.5, 0.0, 0.5])
print("np.sign of", first, "is", np.sign(first), "; np.where(first < 0, -1.0, 1.0) is", np.where(first < 0, -1.0, 1.0))
print("np.round(-1e-17, 12) is", np.round(-1e-17, 12), "; adding 0.0 gives", np.round(-1e-17, 12) + 0.0)

v = np.array([0.6, 0.8])
a = Q.T @ v
print("a = Q^T v =", np.round(a, 4))
print("a squared =", np.round(a**2, 4), " sum =", round(float(np.sum(a**2)), 12))
print("sum of lambda_i a_i^2 =", round(float(np.sum(lam * a**2)), 12))
print("v^T S v              =", round(float(v @ S @ v), 12))
print("bound lambda_1        =", round(float(lam[0]), 12))
```
<!-- out:029-08 -->
```text
eigh returns ascending eigenvalues: [2. 6.]
lambda, largest first: [6. 2.]
Q (columns are unit eigenvectors):
[[ 0.7071  0.7071]
 [ 0.7071 -0.7071]]
Q^T Q =
[[1. 0.]
 [0. 1.]]
np.sign of [-0.5  0.   0.5] is [-1.  0.  1.] ; np.where(first < 0, -1.0, 1.0) is [-1.  1.  1.]
np.round(-1e-17, 12) is -0.0 ; adding 0.0 gives 0.0
a = Q^T v = [ 0.9899 -0.1414]
a squared = [0.98 0.02]  sum = 1.0
sum of lambda_i a_i^2 = 5.92
v^T S v              = 5.92
bound lambda_1        = 6.0
```

- `np.linalg.eigh(S)` computes eigenvalues and eigenvectors of a symmetric matrix. The "h" stands for Hermitian, the complex-number version of symmetric. It returns the eigenvalues in ascending order, `[2. 6.]`, and a matrix whose column `i` is the unit eigenvector of eigenvalue `i` (primary source 3). The lesson's convention is largest first, so the next lines reorder.
- `order = np.argsort(eigenvalues)[::-1]` gives the positions that sort the eigenvalues, then reverses them: `[1, 0]`. `lam = eigenvalues[order]` is `[6. 2.]` and `Q = Q[:, order]` reorders the columns in the same way. Reordering the values without the columns is a common error.
- `Q = Q * np.where(Q[0] < 0, -1.0, 1.0)` multiplies each column by −1 if its first entry is negative and by 1 otherwise, so that no direction has a negative first component. `Q[0]` is the first row of `Q`: the first entry of every column. `np.where(condition, a, b)` builds an array that holds `a` where the condition is true and `b` where it is false (primary source 11). Say: "Q gets Q times minus one where the first row is negative, and one elsewhere." An eigenvector's sign is arbitrary (the section "Conventions and boundaries matter" returns to this), and fixing a convention makes the printed output the same on every machine.
- Why not the shorter `np.sign(Q[0])`? The first new output line shows it: `np.sign` returns −1, 0 or 1, and for an entry that is exactly `0.0` it returns `0.0`. Multiplying a column by 0 would replace that eigenvector by the zero vector. The `np.where` version returns 1 there and leaves the column as it is. (When the first entry is zero, this convention does not decide the sign; the largest-entry convention of Problem 5 below does.)
- `Q.T @ Q` prints the identity matrix: the columns of `Q` are orthonormal. The `+ 0.0` turns a possible `-0.` into `0.` in the printout. Floats have two zeros, `0.0` and `-0.0`, which compare equal and print differently. An off-diagonal entry of `Q.T @ Q` can come out as a tiny negative number such as `-1e-17` instead of 0; rounding it to 12 decimals gives a zero that keeps the minus sign, `-0.0`, and adding `0.0` gives `0.0`. The last new output line shows both steps.
- `a = Q.T @ v` is the vector of coordinates of `v` in the eigenvector basis: `[0.9899, −0.1414]`. These are `7/(5√2)` and `−1/(5√2)` from the hand calculation.
- `a**2` squares each entry: `[0.98, 0.02]`, which is `49/50` and `1/50`. They sum to 1.
- `np.sum(lam * a**2)` is `Σ_i λ_i a_i²` and `v @ S @ v` is `vᵀSv`. Both print `5.92`, below the bound `6.0`.

**Picture.** Look at the left panel first. The three centered observations are the dots. The solid line through the origin is one direction `v`, drawn at 20 degrees. Each dotted segment drops from an observation to the line at a right angle; the square where it lands is the projected point, and its signed distance from the origin is the score. Now look at the right panel: the horizontal axis is the angle of `v` in degrees and the vertical axis is the projected variance `vᵀSv`. The curve rises to its maximum 6 at 45 degrees (marked with a triangle and the label λ₁) and falls to its minimum 2 at 135 degrees (marked with a square and the label λ₂). The vertical dashed line marks the 20-degree direction drawn on the left. Conclude that the projected variance is a smooth function of the direction, that its largest and smallest values are the two eigenvalues, and that the two extreme directions are 90 degrees apart.

![Left: three centered points projected at right angles onto a line through the origin. Right: projected variance against the angle of the line, with maximum 6 at 45 degrees and minimum 2 at 135 degrees](../../figures/029_projected_variance.png)

**Moving picture.** [PCA keeps the most variation along one line](../../viz/pages/029_pca_principal_axis.html) Turn a line through the three centered rows (−2, −2), (0, 2) and (2, 0), then compare your best angle with the top eigenvector of S. The page labels both conventions: projected variance plus perpendicular MSE uses divisor m = 3 and totals 16/3; the lesson’s sample variance uses m − 1 = 2 and has total 8. Open the file in a browser (double-click it; it needs no server and no internet). It has 7 steps with a line to say aloud at each, an angle slider and a final comparison button, 2 questions to answer before you look, and a Python program that prints the same numbers. First calculate the scores and sample variance for v = (1, 0) by hand.

#### Idea 4: the second direction, and what "successively" means

**Say it aloud.** "The second principal direction is the unit vector, perpendicular to the first, along which the projected variance is largest." Without the perpendicularity constraint, maximizing again can return the first direction or its negative. If those two vectors are excluded and the largest eigenvalue is not tied, there is no distinct direction with a next-highest variance. In this example, `v(t) = cos(t)q₁ + sin(t)q₂` has variance `6cos²(t) + 2sin²(t) = 6 − 4sin²(t)`. For `0 < t < π/2`, replacing `t` by `t/2` gives a larger variance, still below 6. A direction can always get closer to the first without becoming perpendicular to it.

**How to think about it.** The first direction is found with one constraint (unit length). The second is found with two (unit length, and perpendicular to `q₁`). The third with three, and so on. Each new constraint removes one coordinate from the sum in the proof.

**By hand, every step.** Suppose `v` is a unit vector with `q₁ · v = 0`.

1. `a₁ = q₁ · v = 0`. (Definition of `a`, and the constraint.)
2. `vᵀSv = Σ_i λ_i a_i² = λ₂a₂² + λ₃a₃² + ... + λ_na_n²`. (Step 6 of the proof; the first term is zero.)
3. `a₂² + ... + a_n² = 1`. (Step 3 of the proof, with `a₁ = 0`.)
4. `vᵀSv ≤ λ₂ (a₂² + ... + a_n²) = λ₂`. (Same argument as steps 7 and 8, with `λ₂` as the largest remaining eigenvalue.)
5. Equality at `v = q₂`.

In the two-feature example the constraint leaves no freedom: the only unit vectors perpendicular to `(1, 1)/√2` are `(1, −1)/√2` and its negative. The variance along them is `λ₂ = 2`. In the scan above, that is the value at 135 degrees.

A fact worth keeping: the eigenvalues add up to the total variance. `λ₁ + λ₂ = 6 + 2 = 8` and `S_00 + S_11 = 4 + 4 = 8`. The sum of the diagonal entries of a square matrix is called its **trace**, and lesson 026 showed that the trace equals the sum of the eigenvalues. PCA does not create or destroy variance; it re-assigns the same total to new perpendicular directions, as unequally as possible.

#### Idea 5: the SVD of C gives directions, scores and a reconstruction

**Say it aloud.** Read `C = UΣVᵀ` as "C equals U sigma V transpose". Here `Σ` is the capital Greek letter sigma used as the name of a diagonal matrix of singular values; it is not a summation sign. Context tells them apart: a summation sign has an index under or beside it. Read `λ_i = σ_i²/(m−1)` as "lambda i equals sigma i squared over m minus one". Read `Z = CV_k` as "Z equals C times V sub k", by meaning "the scores of every observation along the first k directions". Read `C_hat = ZV_kᵀ` as "C hat equals Z times V k transpose", by meaning "rebuild each centered row from its k scores".

**How to think about it.**

1. *What kinds of objects are these?* `V_k` is `n`-by-`k`: its `k` columns are the first `k` directions. `Z` is `m`-by-`k`: row `i` holds the `k` scores of observation `i`. `C_hat` is `m`-by-`n`: the same shape as `C`, though its rank is at most `k`.
2. *Why do the right singular vectors of `C` equal the eigenvectors of `S`?* Lesson 028 built the SVD from the eigenvectors of `AᵀA`. Here `A = C`, and `CᵀC = (m−1)S`. Multiplying a matrix by the positive number `m − 1` multiplies each eigenvalue by `m − 1` and keeps the eigenvectors. The eigenvalues of `CᵀC` are `σ_i²`, so `σ_i² = (m−1)λ_i`.
3. *Why use the SVD and not `eigh(S)`?* Both give the same directions in exact arithmetic. The SVD works on `C` directly and never forms `CᵀC`; the section "Numerical algorithms add their own errors" explains why that can matter.
4. *What is the reconstruction?* `C_hat = C V_k V_kᵀ`. The matrix `V_k V_kᵀ` is the projection onto the span of the `k` directions (lesson 027: `QQᵀ` projects onto the span of orthonormal columns). Each centered row is replaced by its shadow in that span.
5. *What is it not saying?* `Z` is not the data in fewer features chosen from the original ones. Each score mixes all `n` original features.

**By hand, every step.** Keep `k = 1` direction, `v₁ = (1, 1)/√2`.

1. Score of row 0: `(−2)(1/√2) + (−2)(1/√2) = −4/√2 = −2√2 ≈ −2.8284`. (`4/√2 = 4√2/2 = 2√2`.)
2. Score of row 1: `(0)(1/√2) + (2)(1/√2) = 2/√2 = √2 ≈ 1.4142`.
3. Score of row 2: `(2)(1/√2) + (0)(1/√2) = √2 ≈ 1.4142`.
4. Variance of the scores: `((−2√2)² + (√2)² + (√2)²)/2 = (8 + 2 + 2)/2 = 6 = λ₁`.
5. Singular value: `σ₁² = (m−1)λ₁ = 2 · 6 = 12`, so `σ₁ = √12 = 2√3 ≈ 3.4641`. And `σ₂² = 2 · 2 = 4`, so `σ₂ = 2`.
6. Reconstruct row 0: score times direction: `−2√2 · (1, 1)/√2 = (−2, −2)`.
7. Reconstruct row 1: `√2 · (1, 1)/√2 = (1, 1)`.
8. Reconstruct row 2: `(1, 1)`.
9. Add the means `(4, 3)` back: `(2, 1)`, `(5, 4)`, `(5, 4)`.
10. Errors in centered form: row 0: `(−2, −2) − (−2, −2) = (0, 0)`. Row 1: `(0, 2) − (1, 1) = (−1, 1)`, squared length 2. Row 2: `(2, 0) − (1, 1) = (1, −1)`, squared length 2. Total squared error: 4.

Check by a different route: the discarded direction has `σ₂² = 4`. Lesson 028 showed that the squared error of the best rank-`k` approximation is the sum of the squares of the discarded singular values. `4 = 4`. It agrees.

**In Python, line by line.**

<!-- run:029-09 -->
```python
import numpy as np

X = np.array([[2.0, 1.0], [4.0, 5.0], [6.0, 3.0]])
m = X.shape[0]
mu = X.mean(axis=0)
C = X - mu

U, sigma, Vt = np.linalg.svd(C, full_matrices=False)
signs = np.where(Vt[:, 0] < 0, -1.0, 1.0)   # sign convention: first component not negative
Vt = Vt * signs[:, None]
U = U * signs
print("shapes: U", U.shape, " sigma", sigma.shape, " Vt", Vt.shape)
print("singular values:", np.round(sigma, 6))
print("sigma^2 / (m-1):", np.round(sigma**2 / (m - 1), 6))
print("rows of Vt (the directions):")
print(np.round(Vt, 4))

k = 1
V_k = Vt[:k].T
print("V_k shape:", V_k.shape)
Z = C @ V_k
print("scores Z, shape", Z.shape)
print(np.round(Z, 4))
C_hat = Z @ V_k.T
print("C_hat =")
print(np.round(C_hat, 4))
X_hat = C_hat + mu
print("X_hat = C_hat + mu =")
print(np.round(X_hat, 4))
print("squared error:", round(float(np.sum((C - C_hat) ** 2)), 6),
      " sigma_2 squared:", round(float(sigma[1] ** 2), 6))
```
<!-- out:029-09 -->
```text
shapes: U (3, 2)  sigma (2,)  Vt (2, 2)
singular values: [3.464102 2.      ]
sigma^2 / (m-1): [6. 2.]
rows of Vt (the directions):
[[ 0.7071  0.7071]
 [ 0.7071 -0.7071]]
V_k shape: (2, 1)
scores Z, shape (3, 1)
[[-2.8284]
 [ 1.4142]
 [ 1.4142]]
C_hat =
[[-2. -2.]
 [ 1.  1.]
 [ 1.  1.]]
X_hat = C_hat + mu =
[[2. 1.]
 [5. 4.]
 [5. 4.]]
squared error: 4.0  sigma_2 squared: 4.0
```

- `np.linalg.svd(C, full_matrices=False)` returns three arrays. `U` has shape `(3, 2)`; `sigma` is a one-axis array of the singular values, largest first, shape `(2,)`; `Vt` has shape `(2, 2)` and is `Vᵀ`, already transposed: its **rows** are the directions (primary source 4). `full_matrices=False` asks for the compact shapes.
- The three lines after it fix the signs. `signs = np.where(Vt[:, 0] < 0, -1.0, 1.0)` reads the first entry of each direction (column 0 of `Vt` holds the first entry of every row) and gives −1 where it is negative and 1 elsewhere, as in snippet 029-08. Multiplying row `i` of `Vt` and column `i` of `U` by the same number `±1` leaves the product `UΣVᵀ` unchanged, because `(−1)(−1) = 1`. (With `np.sign`, an entry that is exactly 0 would give the factor 0 and delete the `i`-th term of the product.)
- `signs` has shape `(2,)`. NumPy lines up the last axis of `signs` with the last axis of the other array. So `U * signs` multiplies column `i` of `U` by `signs[i]`: that is what `U` needs, because its directions are columns. `Vt` holds its directions in rows, so it needs row `i` multiplied by `signs[i]`. Writing `None` as an index inserts a new axis of length 1 (primary source 12): `signs[:, None]` has shape `(2, 1)`, one row per sign. Broadcasting (lesson 030) then repeats that single column across the columns of `Vt`, so row `i` of `Vt` is multiplied by `signs[i]`. Say `signs[:, None]` as "signs, all rows, with a new axis". `Vt * signs` without `[:, None]` would run without error and multiply the columns of `Vt` instead, the wrong thing.
- `sigma**2 / (m - 1)` prints `[6. 2.]`: the eigenvalues of `S`.
- `V_k = Vt[:k].T` takes the first `k` rows of `Vt` and transposes them, so that the directions are the columns of an `n`-by-`k` array. Its shape is `(2, 1)`. Forgetting the `.T` here is a frequent source of shape errors.
- `Z = C @ V_k` has shape `(3, 1)`: one score per observation. Say: "Z is C times V k."
- `C_hat = Z @ V_k.T` has shape `(3, 2)`. `X_hat = C_hat + mu` adds the feature means back to every row.
- The last line prints the squared error 4.0 beside `σ₂² = 4.0`.

**Common mistake.** Two errors, both silent. The first is running the eigenvector calculation on data that were not centered. The second is using a direction that is not a unit vector.

<!-- run:029-10 -->
```python
import numpy as np

X = np.array([[2.0, 1.0], [4.0, 5.0], [6.0, 3.0]]) + np.array([20.0, 0.0])
m = X.shape[0]
print("feature means:", X.mean(axis=0))

M = X.T @ X / (m - 1)
values, vectors = np.linalg.eigh(M)
v_wrong = vectors[:, -1]
print("NOT centered: largest eigenvalue", round(float(values[-1]), 3),
      " direction", np.round(v_wrong * np.where(v_wrong[0] < 0, -1.0, 1.0), 4))
mean_direction = X.mean(axis=0) / np.linalg.norm(X.mean(axis=0))
print("unit vector toward the mean:      ", np.round(mean_direction, 4))

C = X - X.mean(axis=0)
S = C.T @ C / (m - 1)
values, vectors = np.linalg.eigh(S)
v_right = vectors[:, -1]
print("centered:     largest eigenvalue", round(float(values[-1]), 3),
      " direction", np.round(v_right * np.where(v_right[0] < 0, -1.0, 1.0), 4))

v = np.array([3.0, 4.0])
print("v = (3, 4) is not a unit vector: v^T S v =", float(v @ S @ v),
      " after dividing by its length 5:", round(float((v / 5) @ S @ (v / 5)), 12))
```
<!-- out:029-10 -->
```text
feature means: [24.  3.]
NOT centered: largest eigenvalue 881.997  direction [0.992  0.1262]
unit vector toward the mean:       [0.9923 0.124 ]
centered:     largest eigenvalue 6.0  direction [0.7071 0.7071]
v = (3, 4) is not a unit vector: v^T S v = 148.0  after dividing by its length 5: 5.92
```

The data here are the same three observations with 20 added to feature 0, so the cloud has the same shape and sits far from the origin. The uncentered matrix `XᵀX/(m−1)` has its largest eigenvalue 881.997 along the direction `(0.992, 0.1262)`, which is almost the unit vector that points from the origin to the mean, `(0.9923, 0.124)`. It describes where the cloud is, not how it varies. After centering, the direction is `(0.7071, 0.7071)` with eigenvalue 6, the same answer as before the shift: centered PCA does not change when a constant is added to a feature. How to notice the error: the first "component" explains almost everything and is parallel to the mean vector. The last line shows the second error: `v = (3, 4)` has length 5, and `vᵀSv = 148` is 25 times the true projected variance 5.92. The repair is to divide by the length first.

**Why a researcher cares.** The main tutorial uses exactly this decomposition on model weights and activations. [Chapter 17, section 17.6](../../../tutorial/17_linear_algebra_deeper.md) states the SVD and the best low-rank approximation theorem (Eckart–Young) and measures both on the weight matrix `mlp.c_fc.weight` of GPT-2. [Section 23 of the classical machine-learning foundations](../../../tutorial/00_classical_ml_foundations.md#pca) defines the first principal component as the unit vector maximizing `‖Xv‖²/n` for centered `X` (it divides by `n` where this lesson divides by `m − 1`; the directions are the same). Watch the letters: that page's notation line says "`n` observations, `d` features", so its `n` is this lesson's `m` (the number of rows) and its `d` is this lesson's `n` (the number of features). In this lesson's letters its objective is `‖Cv‖²/m`. When this is misunderstood, the typical research error is to plot "the top two principal components of the hidden states" without centering, to see one dominant component, and to interpret it as structure when it is the mean activation.

## A four-row example has exact eigenstructure

Take rows (2,2),(−2,−2),(1,−1),(−1,1). Feature means are zero, so C=X. Compute:

```text
CᵀC = [10  6]       S = (1/3)[10  6]
       [ 6 10]               [ 6 10].
```

The unit directions are `v₁=(1,1)/√2` and `v₂=(1,−1)/√2`, with covariance eigenvalues 16/3 and 4/3. C's singular values are four and two. The first component's scores are `2√2,−2√2,0,0`. Retaining it reconstructs rows (2,2),(−2,−2),(0,0),(0,0).

The total squared centered magnitude is twenty. Squared reconstruction error is four, all from the two discarded rows' second-direction components. The **explained variance ratio** for the first component is `(16/3)/(20/3)=4/5`, or 80%. The same number is one minus `4/20`, the fraction of total squared centered magnitude discarded.

This says how much of this dataset's centered variation the projection retains. It does not say it retains 80% of all information, preserves every label-relevant feature, or gives 80% accuracy on a task. A lower-variance direction can carry a crucial predictive distinction.

### Step by step: the four-row example, number by number

The section states eleven numbers in three short paragraphs. This part derives each one: the means, `CᵀC`, `S`, the two directions, the eigenvalues, the singular values, the scores, the reconstruction, the total, the error and the ratio. Then it examines the three things the ratio does not say.

The data, with observations in rows:

```text
          feature 0   feature 1
row 0         2           2
row 1        -2          -2
row 2         1          -1
row 3        -1           1
```

Here `m = 4` and `n = 2`.

#### Idea 1: from the table to the covariance matrix

**Say it aloud.** "Four observations, two features. Both feature means are zero, so the table is already centered: C equals X."

**By hand, every step.**

1. Mean of feature 0: `(2 + (−2) + 1 + (−1))/4 = 0/4 = 0`. (Definition of the mean.)
2. Mean of feature 1: `(2 + (−2) + (−1) + 1)/4 = 0/4 = 0`.
3. Both means are zero, so `C_ij = X_ij − 0 = X_ij`: `C = X`. (Definition of centering.)
4. `(CᵀC)_00`: column 0 with itself: `2² + (−2)² + 1² + (−1)² = 4 + 4 + 1 + 1 = 10`.
5. `(CᵀC)_01`: column 0 with column 1: `(2)(2) + (−2)(−2) + (1)(−1) + (−1)(1) = 4 + 4 − 1 − 1 = 6`.
6. `(CᵀC)_10 = 6`. (Symmetry.)
7. `(CᵀC)_11`: column 1 with itself: `2² + (−2)² + (−1)² + 1² = 10`.
8. `S = CᵀC/(m − 1) = (1/3)[[10, 6], [6, 10]]`, so `S = [[10/3, 2], [2, 10/3]]`. (Divide each entry by 3.)

Read step 5 as a count of agreement: rows 0 and 1 have both features on the same side of the mean and contribute `+4` each; rows 2 and 3 have them on opposite sides and contribute `−1` each. The same-side rows are larger, so the covariance is positive.

#### Idea 2: the directions, the eigenvalues and the singular values

**Say it aloud.** Read `v₁ = (1,1)/√2` as "v one equals one one over root two": the vector with both components equal to one over the square root of two. By meaning: "the diagonal direction, scaled to length one."

**How to think about it.** A 2-by-2 symmetric matrix with equal diagonal entries, `[[a, b], [b, a]]`, always has eigenvectors `(1, 1)` and `(1, −1)`, with eigenvalues `a + b` and `a − b`. You can see it by multiplying: `[[a, b], [b, a]](1, 1) = (a + b, a + b)`. It is worth recognizing this pattern; both of this lesson's examples have it.

**By hand, every step.**

1. `S(1, 1) = (10/3 + 2, 2 + 10/3) = (16/3, 16/3) = (16/3)(1, 1)`. So `(1, 1)` is an eigenvector with eigenvalue `λ₁ = 16/3`. (Definition of eigenvector.)
2. `S(1, −1) = (10/3 − 2, 2 − 10/3) = (4/3, −4/3) = (4/3)(1, −1)`. So `(1, −1)` is an eigenvector with eigenvalue `λ₂ = 4/3`.
3. The length of `(1, 1)` is `√(1 + 1) = √2`. Divide by it: `v₁ = (1, 1)/√2`. In the same way `v₂ = (1, −1)/√2`. (A principal direction must be a unit vector.)
4. Singular values of `C`: `σ₁² = (m − 1)λ₁ = 3 · 16/3 = 16`, so `σ₁ = 4`. `σ₂² = 3 · 4/3 = 4`, so `σ₂ = 2`. (`λ_i = σ_i²/(m−1)`, solved for `σ_i`.)

Check by a different route: the eigenvalues of `CᵀC = [[10, 6], [6, 10]]` are `10 + 6 = 16` and `10 − 6 = 4` by the pattern above, and their square roots are 4 and 2. Also the trace check: `λ₁ + λ₂ = 16/3 + 4/3 = 20/3`, and `S_00 + S_11 = 10/3 + 10/3 = 20/3`.

#### Idea 3: scores, reconstruction, error and the explained variance ratio

**Say it aloud.** Read "explained variance ratio" as "the fraction of the total variance that lies along the kept directions". Read `(16/3)/(20/3) = 4/5` as "sixteen thirds divided by twenty thirds equals four fifths". Say the result as "the first component explains eighty percent of the variance of this dataset". Do not say "PCA keeps eighty percent of the information" and do not say "eighty percent accuracy".

**How to think about it.**

1. *What kind of object is the ratio?* A number between 0 and 1 with no unit: a share (lesson 005). Its numerator is the variance along the kept directions; its denominator is the total variance, the sum of all eigenvalues.
2. *Why are there two formulas for it?* Because of the Pythagorean theorem. Each centered row splits into a kept part (its shadow on the kept directions) and a discarded part, and the two parts are perpendicular. So (squared length) = (kept squared length) + (discarded squared length), row by row, and the same holds for the totals. "Fraction kept" is therefore "one minus fraction discarded".
3. *What would break it?* A total of zero: the ratio is `0/0`. The next section treats that case.

**By hand, every step.** Scores along `v₁ = (1, 1)/√2`: the score of a row `(x, y)` is `(x + y)/√2`.

1. Row 0, `(2, 2)`: `(2 + 2)/√2 = 4/√2 = 2√2`. (`4/√2 = 4√2/2`, multiplying numerator and denominator by `√2`.)
2. Row 1, `(−2, −2)`: `−4/√2 = −2√2`.
3. Row 2, `(1, −1)`: `(1 − 1)/√2 = 0`.
4. Row 3, `(−1, 1)`: `0`.

Reconstruction: score times `v₁`. A score `z` gives the row `z · (1, 1)/√2`.

5. Row 0: `2√2 · (1, 1)/√2 = (2, 2)`.
6. Row 1: `(−2, −2)`.
7. Rows 2 and 3: `0 · v₁ = (0, 0)`.

Error and total:

8. Row 0 error: `(2, 2) − (2, 2) = (0, 0)`, squared length 0. Row 1: 0.
9. Row 2 error: `(1, −1) − (0, 0) = (1, −1)`, squared length `1 + 1 = 2`. Row 3: `(−1, 1)`, squared length 2.
10. Squared reconstruction error: `0 + 0 + 2 + 2 = 4`.
11. Total squared centered magnitude: `(4 + 4) + (4 + 4) + (1 + 1) + (1 + 1) = 20`.
12. Ratio by eigenvalues: `λ₁/(λ₁ + λ₂) = (16/3)/(20/3) = 16/20 = 4/5`. (Dividing two fractions with the same denominator gives the quotient of the numerators.)
13. Ratio by error: `1 − 4/20 = 16/20 = 4/5`.

The two routes agree, and they must: the total 20 is `σ₁² + σ₂² = 16 + 4`, and the error 4 is `σ₂²`.

**In Python, line by line.** The first snippet is exact: `Fraction` for the rational numbers and SymPy for the square root. **SymPy** is a Python library for exact symbolic mathematics; `sp.sqrt(2)` is the exact number `√2`, not a decimal approximation of it.

<!-- run:029-11 -->
```python
from fractions import Fraction as F
import sympy as sp

rows = [(2, 2), (-2, -2), (1, -1), (-1, 1)]
m = len(rows)
means = [F(sum(r[j] for r in rows), m) for j in range(2)]
print("feature means:", [str(x) for x in means])

G = [[sum(r[j] * r[k] for r in rows) for k in range(2)] for j in range(2)]
S = [[F(G[j][k], m - 1) for k in range(2)] for j in range(2)]
print("C^T C =", G)
print("S =", [[str(x) for x in row] for row in S])

for name, d in [("(1, 1)", (1, 1)), ("(1, -1)", (1, -1))]:
    Sd = (S[0][0] * d[0] + S[0][1] * d[1], S[1][0] * d[0] + S[1][1] * d[1])
    print(f"S times {name} = ({Sd[0]}, {Sd[1]}) = {Sd[0] / d[0]} times {name}")

root2 = sp.sqrt(2)
scores = [sp.simplify((x + y) / root2) for x, y in rows]
print("scores along v1 = (1, 1)/sqrt(2):", scores)

total = 0
error = 0
for (x, y), z in zip(rows, scores):
    hat = (sp.simplify(z / root2), sp.simplify(z / root2))
    e = (x - hat[0]) ** 2 + (y - hat[1]) ** 2
    print(f"row ({x:>2}, {y:>2}) -> reconstruction ({hat[0]}, {hat[1]})  squared error {e}")
    total += x * x + y * y
    error += e
print("total squared centered magnitude:", total)
print("squared reconstruction error:", error)
print("explained variance ratio, eigenvalue route:", F(16, 3) / (F(16, 3) + F(4, 3)))
print("explained variance ratio, error route     :", 1 - F(int(error), total))
```
<!-- out:029-11 -->
```text
feature means: ['0', '0']
C^T C = [[10, 6], [6, 10]]
S = [['10/3', '2'], ['2', '10/3']]
S times (1, 1) = (16/3, 16/3) = 16/3 times (1, 1)
S times (1, -1) = (4/3, -4/3) = 4/3 times (1, -1)
scores along v1 = (1, 1)/sqrt(2): [2*sqrt(2), -2*sqrt(2), 0, 0]
row ( 2,  2) -> reconstruction (2, 2)  squared error 0
row (-2, -2) -> reconstruction (-2, -2)  squared error 0
row ( 1, -1) -> reconstruction (0, 0)  squared error 2
row (-1,  1) -> reconstruction (0, 0)  squared error 2
total squared centered magnitude: 20
squared reconstruction error: 4
explained variance ratio, eigenvalue route: 4/5
explained variance ratio, error route     : 4/5
```

- `rows` is a list of four tuples. `means` is computed with a list comprehension over the two features: for each `j`, add `r[j]` over the rows and divide by `m`. Both are 0.
- `G` is `CᵀC`, built by a comprehension inside a comprehension: for each pair `(j, k)`, the sum over rows of `r[j] * r[k]`. It prints `[[10, 6], [6, 10]]`.
- `S` divides each entry by `m − 1 = 3` exactly: `10/3` and `2`.
- The `for name, d in [...]` loop multiplies `S` by `(1, 1)` and by `(1, −1)` and prints the result and the factor: `16/3` and `4/3`. It is the eigenvector check of the hand calculation.
- `root2 = sp.sqrt(2)` is the exact square root. `scores = [sp.simplify((x + y) / root2) for x, y in rows]` computes the four scores; `sp.simplify` rewrites `4/sqrt(2)` as `2*sqrt(2)`.
- In the loop over rows, `hat` is the reconstruction `z · (1/√2, 1/√2)`, and `e` is the squared error of that row. `total += x * x + y * y` is shorthand for `total = total + x * x + y * y`.
- The last two lines compute the ratio by both routes and print `4/5` twice.

The second snippet does the same in NumPy for `k = 0`, 1 and 2 kept directions.

<!-- run:029-12 -->
```python
import numpy as np

X = np.array([[2.0, 2.0], [-2.0, -2.0], [1.0, -1.0], [-1.0, 1.0]])
m = X.shape[0]
C = X - X.mean(axis=0)
U, sigma, Vt = np.linalg.svd(C, full_matrices=False)
signs = np.where(Vt[:, 0] < 0, -1.0, 1.0)
Vt, U = Vt * signs[:, None], U * signs

print("singular values:", np.round(sigma, 6))
eigenvalues = sigma**2 / (m - 1)
print("covariance eigenvalues:", np.round(eigenvalues, 6))
ratio = eigenvalues / eigenvalues.sum()
print("explained variance ratio:", np.round(ratio, 6))
print("cumulative:", np.round(np.cumsum(ratio), 6))

for k in (0, 1, 2):
    V_k = Vt[:k].T
    C_hat = C @ V_k @ V_k.T
    err = float(np.sum((C - C_hat) ** 2))
    print(f"k = {k}: V_k shape {V_k.shape}, squared error {err:.6f}, "
          f"retained fraction {1 - err / float(np.sum(C**2)):.6f}")
```
<!-- out:029-12 -->
```text
singular values: [4. 2.]
covariance eigenvalues: [5.333333 1.333333]
explained variance ratio: [0.8 0.2]
cumulative: [0.8 1. ]
k = 0: V_k shape (2, 0), squared error 20.000000, retained fraction 0.000000
k = 1: V_k shape (2, 1), squared error 4.000000, retained fraction 0.800000
k = 2: V_k shape (2, 2), squared error 0.000000, retained fraction 1.000000
```

- The first six lines repeat the pattern from the previous part: center, take the SVD, fix the signs.
- `eigenvalues = sigma**2 / (m - 1)` prints `[5.333333 1.333333]`: `16/3` and `4/3`.
- `ratio = eigenvalues / eigenvalues.sum()` divides each eigenvalue by the total. It prints `[0.8 0.2]`. `np.cumsum(ratio)` is the running total, `[0.8 1.]`: the fraction explained by the first one, then by the first two.
- In the loop, `V_k = Vt[:k].T` keeps `k` directions. For `k = 0` its shape is `(2, 0)`: two rows and no columns. NumPy handles the empty case, and the reconstruction is the zero matrix, with error 20 and retained fraction 0.
- For `k = 2` the error is 0 and the retained fraction is 1: two perpendicular directions in a two-feature space reproduce every row. This is exercise 4 of the lesson.

**Picture.** Look first at the four dots: the four observations. The solid line is the first principal direction, the diagonal. Rows 0 and 1 lie on the line, so their reconstructions (the hollow squares) coincide with them. Rows 2 and 3 are off the line; each dotted segment joins the observation to its reconstruction at the origin, and its length is `√2`. The labels give each row's squared error. Then read the bar on the right: the total 20 split into the kept 16 and the discarded 4. Conclude that the explained variance ratio is the kept share of that bar, and that the whole error comes from the two rows that lie along the discarded direction.

![The four observations, the diagonal first principal direction, the reconstruction of each observation, and a bar splitting the total squared magnitude 20 into 16 kept and 4 discarded](../../figures/029_four_rows.png)

#### Idea 4: what the 80 percent does not say

**How to think about it.** The ratio is a statement about squared distances in this dataset, in the units the features happen to have. It says nothing about any task. A direction with small variance can be the only direction that separates two classes.

**In Python, line by line.** Four observations with a label each. The label is not used by PCA.

<!-- run:029-13 -->
```python
rows = [(3, 1), (-3, 1), (3, -1), (-3, -1)]
labels = ["up", "up", "down", "down"]

total_0 = sum(x * x for x, y in rows)
total_1 = sum(y * y for x, y in rows)
cross = sum(x * y for x, y in rows)
print(f"C^T C = [[{total_0}, {cross}], [{cross}, {total_1}]]")
print("explained variance ratio of direction (1, 0):", total_0 / (total_0 + total_1))

print("score on kept direction (1, 0)   | label")
for (x, y), label in zip(rows, labels):
    print(f"  {x:>3}                             | {label}")
print("score on dropped direction (0, 1) | label")
for (x, y), label in zip(rows, labels):
    print(f"  {y:>3}                             | {label}")
```
<!-- out:029-13 -->
```text
C^T C = [[36, 0], [0, 4]]
explained variance ratio of direction (1, 0): 0.9
score on kept direction (1, 0)   | label
    3                             | up
   -3                             | up
    3                             | down
   -3                             | down
score on dropped direction (0, 1) | label
    1                             | up
    1                             | up
   -1                             | down
   -1                             | down
```

- The rows are `(3, 1)`, `(−3, 1)`, `(3, −1)`, `(−3, −1)`. Both feature means are zero.
- `total_0`, `total_1` and `cross` are the three distinct entries of `CᵀC`: 36, 4 and 0. The matrix is diagonal, so the principal directions are the coordinate directions, and the first is `(1, 0)` with explained variance ratio `36/40 = 0.9`.
- The first table prints the score on the kept direction beside the label. Scores `3` and `−3` both occur with "up" and both occur with "down". The kept 90 percent carries nothing about the label.
- The second table prints the score on the dropped direction. It is `1` for every "up" and `−1` for every "down". The discarded 10 percent carries the whole label.

So here "keep 90 percent of the variance" discards all of the label-relevant structure. This is the sentence in the section, "a lower-variance direction can carry a crucial predictive distinction", as a concrete table.

**Common mistake.** Dividing by the wrong total. A frequent version computes the ratio from singular values without squaring them: `σ₁/(σ₁ + σ₂) = 4/(4 + 2) = 2/3`, about 67 percent, where the correct value is `σ₁²/(σ₁² + σ₂²) = 16/20 = 80` percent. Variance is a squared quantity, so the singular values must be squared. How to notice: recompute the ratio as one minus the squared reconstruction error over the total squared magnitude; the two routes must agree, and `1 − 4/20` is `4/5`, not `2/3`.

**Why a researcher cares.** The main tutorial measured this failure. In the classical machine-learning foundations, the experiment ["measure the curse of dimensionality"](../../../tutorial/00_classical_ml_foundations.md#do-curse) hides two informative coordinates among 98 nuisance coordinates, all with the same variance, and classifies with five nearest neighbours. Its recorded mean accuracies are 0.638 with all 100 coordinates, 0.988 with the two informative coordinates, and 0.511 after keeping the top two principal components: lower than doing nothing. Variance and usefulness are different things, and a report that says "we kept 95 percent of the variance" has not yet said anything about the task.

## Conventions and boundaries matter

Negating a component direction negates its scores but leaves reconstruction unchanged. If leading eigenvalues are equal, several choices of basis for the tied subspace are equally optimal. If all data rows are identical, all centered variances are zero; an explained-variance ratio has zero denominator and is undefined. Do not silently report a meaningful percentage in that case.

Feature scaling also changes the objective. Multiplying one feature by 100 multiplies its diagonal covariance contribution by 10,000 and changes cross terms by 100. Centering removes an offset; it does not remove a scale. A possible standardized feature divides its centered values by a positive scale such as its sample standard deviation, the square root of its sample variance. Zero-variance columns need separate handling. Choosing scale changes what variation the method prioritizes.

In a predictive experiment, estimate means, scales, and PCA directions using training data only, then apply those fixed transformations to validation or test observations. Using future evaluation observations to select the representation changes the information available during model selection. This is one example of **data leakage**; the full data and evaluation tracks will examine it systematically.

### Step by step: signs, ties, zero variance, feature scale and leakage

The section lists five ways in which two correct PCA calculations can print different numbers, or in which a calculation can print a number that means nothing. This part runs each one.

#### Idea 1: the sign of a direction is arbitrary

**Say it aloud.** "If v is a principal direction, so is minus v. The scores change sign; the reconstruction does not."

**How to think about it.** A direction in PCA is a line through the origin, and a line has two unit vectors on it, `v` and `−v`. Nothing in the objective prefers one: `(−v)ᵀS(−v) = vᵀSv`. So the sign of a component vector, and of every score along it, is an accident of the algorithm. What is not arbitrary: the line, the projected variance, the reconstruction.

**By hand, every step.** Why the reconstruction is unchanged. A centered row `c` has score `z = c · v` along `v` and reconstruction `z v`.

1. With `−v` the score is `c · (−v) = −(c · v) = −z`. (A dot product is linear in each vector.)
2. The reconstruction is `(−z)(−v) = z v`. (The product of two negatives is positive.)

In matrix form: `C(−v)(−v)ᵀ = Cvvᵀ`. Concrete case, row `(2, 2)` of the four-row example with `v = (1, 1)/√2`: the score is `2√2` and the reconstruction `(2, 2)`. With `−v`: score `−2√2`, reconstruction `−2√2 · (−1, −1)/√2 = (2, 2)`.

#### Idea 2: tied eigenvalues leave a whole subspace of equally good choices

**Say it aloud.** "When the two largest eigenvalues are equal, there is no first direction. Every unit vector in their eigenspace gives the same variance." Do not say "the algorithm found the first principal component" in that case; say "it returned one of infinitely many equally good bases".

**How to think about it.** Go back to the proof: `vᵀSv = Σ_i λ_i a_i²`. If `λ₁ = λ₂ = λ`, any unit `v` with `a₃ = ... = a_n = 0` gives `λ(a₁² + a₂²) = λ`. The maximum is reached on a whole circle of directions. Near-ties can make individual directions unstable: with `λ₁ = 5.01` and `λ₂ = 5.00`, a small change in the data can rotate the reported first direction by a large angle. Stability of their joint subspace also needs a gap between the second and third eigenvalues that is large relative to the covariance perturbation. In a two-feature problem their joint subspace is the entire feature space.

Check why the extra gap matters. For `S = diag(5.01, 5.00, 4.999)`, the first two coordinate axes span the top-two subspace. Add `diag(0, 0, 0.002)`. The third diagonal entry becomes `5.001`, greater than `5.00`, so the retained plane now uses the first and third axes. One retained axis has been replaced by a perpendicular one, although the relative operator-norm change is only `0.002/5.01 = 1/2505 ≈ 0.0003992` (seven decimal places). Compare subspaces and check their separation from the directions left out.

#### Idea 3: zero total variance makes the ratio undefined

**Say it aloud.** "If every row is the same, every centered entry is zero, the total variance is zero, and the explained variance ratio is zero over zero: undefined." Do not say "the ratio is zero" or "the ratio is one hundred percent".

**How to think about it.** The ratio's denominator is the total squared centered magnitude. Lesson 005's rule applies: before dividing, name the denominator and ask whether it can be zero. Here it is zero exactly when all observations are identical. A program must decide what to return in that case and say so.

**In Python, line by line.** One snippet for Ideas 1, 2 and 3.

<!-- run:029-14 -->
```python
import numpy as np

C = np.array([[2.0, 2.0], [-2.0, -2.0], [1.0, -1.0], [-1.0, 1.0]])
v = np.array([1.0, 1.0]) / np.sqrt(2.0)

for name, d in [("v", v), ("-v", -v)]:
    scores = C @ d
    C_hat = np.outer(scores, d)
    print(f"{name:>2}: scores {np.round(scores, 4) + 0.0}")
    print(f"    reconstruction rows {(np.round(C_hat, 4) + 0.0).tolist()}")

T = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
S_tie = T.T @ T / 3
print("tied covariance:", np.round(S_tie, 4).tolist())
for degrees in (0, 30, 60, 90):
    t = np.radians(degrees)
    d = np.array([np.cos(t), np.sin(t)])
    print(f"  direction at {degrees:>2} degrees: variance {float(d @ S_tie @ d):.4f}")

def explained_ratio(C, v):
    total = float(np.sum(C**2))
    if total == 0.0:
        return None
    return float(np.sum((C @ v) ** 2)) / total

same = np.array([[5.0, 7.0], [5.0, 7.0], [5.0, 7.0]])
C_same = same - same.mean(axis=0)
print("identical rows, total centered magnitude:", float(np.sum(C_same**2)))
print("guarded ratio:", explained_ratio(C_same, v))
try:
    print(sum(z * z for z in [0, 0, 0]) / sum(c * c for c in [0, 0, 0]))
except ZeroDivisionError as e:
    print(type(e).__name__ + ":", e)
with np.errstate(invalid="ignore"):
    print("unguarded NumPy division:", np.float64(0.0) / np.float64(0.0))
```
<!-- out:029-14 -->
```text
 v: scores [ 2.8284 -2.8284  0.      0.    ]
    reconstruction rows [[2.0, 2.0], [-2.0, -2.0], [0.0, 0.0], [0.0, 0.0]]
-v: scores [-2.8284  2.8284  0.      0.    ]
    reconstruction rows [[2.0, 2.0], [-2.0, -2.0], [0.0, 0.0], [0.0, 0.0]]
tied covariance: [[0.6667, 0.0], [0.0, 0.6667]]
  direction at  0 degrees: variance 0.6667
  direction at 30 degrees: variance 0.6667
  direction at 60 degrees: variance 0.6667
  direction at 90 degrees: variance 0.6667
identical rows, total centered magnitude: 0.0
guarded ratio: None
ZeroDivisionError: division by zero
unguarded NumPy division: nan
```

- `C` is the four-row example and `v` its first direction. `np.outer(scores, d)` builds the matrix whose row `i` is `scores[i]` times `d`: the reconstruction `Z V_kᵀ` for one direction. The **outer product** of vectors `s` and `d` is the matrix with entries `s_i d_j` (lesson 028).
- The loop runs with `v` and then with `−v`. The printed scores have opposite signs: `2.8284, −2.8284` and `−2.8284, 2.8284`. The printed reconstruction rows are identical. The `+ 0.0` in the print statements turns `-0.` into `0.`.
- `T` holds four observations at `(±1, 0)` and `(0, ±1)`. Its covariance `S_tie` is `(2/3)` times the identity matrix. The loop prints the variance along four directions: `0.6667` every time. There is a tie, and no direction is preferred.
- `explained_ratio(C, v)` computes the kept fraction and returns `None` when the total is zero. `None` is Python's value for "no result"; a caller must handle it and cannot mistake it for a percentage.
- `same` has three identical rows; after centering every entry is 0 and the total is `0.0`. The guarded function returns `None`.
- The `try` block does the unguarded division with plain Python numbers and prints the real error: `ZeroDivisionError: division by zero`.
- The last two lines do the unguarded division with NumPy floats. NumPy does not raise an exception: it returns `nan`, "not a number", and (unless told otherwise, as the `np.errstate` line does here) prints a warning. A `nan` then spreads through every later calculation.

**Common mistake.** Reporting the `nan`, or replacing it with `0.0` or `1.0` to make a plot work. Both hide the fact that the question had no answer. The repair is the guard in `explained_ratio`, plus a sentence in the report: "the ratio is undefined for constant data". This guard assumes that `C` was centered correctly. Even identical stored rows can get a slightly different mean from a rounded sum: the mean of three stored `0.1` values here is `0.10000000000000002`. For identical rows, use a copy of the first row as the mean, so every deviation is exactly zero. Problem 5 implements and tests this case. Do not replace exact row equality with approximate equality without defining a tolerance; that could erase genuine small variation.

#### Idea 4: the scale of a feature changes the answer

**Say it aloud.** "Multiplying a feature by one hundred multiplies its variance by ten thousand and its covariances with the other features by one hundred." By meaning: "PCA looks for large numbers, and a change of unit changes which numbers are large."

**How to think about it.**

1. *What changes when a column of `X` is multiplied by a constant `s`?* The column mean is multiplied by `s`, so the centered column is multiplied by `s`.
2. *What happens to `S`?* The diagonal entry of that feature has two factors of the column: it is multiplied by `s²`. An off-diagonal entry in its row or column has one factor: multiplied by `s`. Entries that do not involve the feature are unchanged.
3. *What is it not?* It is not a rotation or a shift of the cloud. Centering removes shifts. No step of PCA removes a stretch.
4. *What is the usual response?* **Standardizing**: divide each centered feature by its sample standard deviation (the square root of its sample variance), so that every feature has variance one. The covariance matrix of standardized features is called the **correlation matrix**. Standardizing is a choice, not a correction: it declares that every feature deserves equal weight, which is wrong when the features share a unit and their different spreads are meaningful.
5. *What would break it?* A feature with zero variance: its standard deviation is zero and the division is undefined. Remove such a column or leave it unscaled, and say which.

**By hand, every step.** Use the three-row dataset with `C = [[−2, −2], [0, 2], [2, 0]]` and `S = [[4, 2], [2, 4]]`. Multiply feature 0 by 100.

1. Centered column 0 becomes `(−200, 0, 200)`. (Each deviation times 100.)
2. `S_00 = ((−200)² + 0² + 200²)/2 = (40000 + 0 + 40000)/2 = 40000`. That is `4 × 100²`.
3. `S_01 = ((−200)(−2) + (0)(2) + (200)(0))/2 = 400/2 = 200`. That is `2 × 100`.
4. `S_11 = 4`, unchanged.
5. New `S = [[40000, 200], [200, 4]]`. The total variance is 40004, and feature 0 alone holds `40000/40004`, more than 99.99 percent.

Now standardize the original data. The sample standard deviations are `√4 = 2` and `√4 = 2`.

6. Standardized `S_00 = 4/(2 · 2) = 1` and `S_11 = 1`. (A variance is divided by the square of the scale.)
7. Standardized `S_01 = 2/(2 · 2) = 1/2`. (A covariance is divided by the product of the two scales.)
8. Correlation matrix `[[1, 1/2], [1/2, 1]]`, with eigenvalues `1 + 1/2 = 3/2` and `1 − 1/2 = 1/2` by the equal-diagonal pattern. The ratio is `(3/2)/2 = 3/4`.

**In Python, line by line.**

<!-- run:029-15 -->
```python
import numpy as np

def first_direction(X):
    mu = X[0].copy() if np.all(X == X[0]) else X.mean(axis=0)
    C = X - mu
    S = C.T @ C / (X.shape[0] - 1)
    values, vectors = np.linalg.eigh(S)
    v = vectors[:, -1]
    v = v * np.where(v[0] < 0, -1.0, 1.0)
    total = values.sum()
    return S, v, None if total == 0.0 else values[-1] / total

X = np.array([[2.0, 1.0], [4.0, 5.0], [6.0, 3.0]])
S, v, ratio = first_direction(X)
print("original units       S =", S.tolist(), " v1 =", np.round(v, 4), " ratio", round(float(ratio), 4))

X100 = X * np.array([100.0, 1.0])
S, v, ratio = first_direction(X100)
print("feature 0 times 100  S =", S.tolist(), " v1 =", np.round(v, 4), " ratio", round(float(ratio), 6))

C = X - X.mean(axis=0)
std = np.sqrt((C**2).sum(axis=0) / (X.shape[0] - 1))
print("sample standard deviations:", std)
Xs = C / std
S, v, ratio = first_direction(Xs)
print("standardized         S =", np.round(S, 4).tolist(), " v1 =", np.round(v, 4), " ratio", round(float(ratio), 4))

C100 = X100 - X100.mean(axis=0)
std100 = np.sqrt((C100**2).sum(axis=0) / (X.shape[0] - 1))
print("standardized data are the same after the unit change:", np.allclose(C100 / std100, Xs))
```
<!-- out:029-15 -->
```text
original units       S = [[4.0, 2.0], [2.0, 4.0]]  v1 = [0.7071 0.7071]  ratio 0.75
feature 0 times 100  S = [[40000.0, 200.0], [200.0, 4.0]]  v1 = [1.    0.005]  ratio 0.999925
sample standard deviations: [2. 2.]
standardized         S = [[1.0, 0.5], [0.5, 1.0]]  v1 = [0.7071 0.7071]  ratio 0.75
standardized data are the same after the unit change: True
```

- `first_direction(X)` centers, forms `S`, calls `eigh`, takes the last column (the largest eigenvalue, because `eigh` sorts ascending), fixes its sign, and returns `S`, the direction and the explained ratio. The index `-1` means "last". `np.all(X == X[0])` asks whether every stored row equals the first; in that case a copy of that row is the mean (primary source 15). If the total variance is zero, the ratio is `None` and the returned direction has no preferred status.
- First line of output: the original data. Direction `(0.7071, 0.7071)`, ratio `6/8 = 0.75`.
- `X100 = X * np.array([100.0, 1.0])` multiplies column 0 by 100 and column 1 by 1 (broadcasting again: the length-2 array is reused for every row). The new `S` is `[[40000, 200], [200, 4]]` as computed by hand. The first direction is now `(1, 0.005)`: almost exactly feature 0. The ratio is `0.999925`.
- `std = np.sqrt((C**2).sum(axis=0) / (X.shape[0] - 1))` is the sample standard deviation of each feature: `[2. 2.]`.
- `Xs = C / std` divides each centered column by its standard deviation. Its covariance is `[[1, 0.5], [0.5, 1]]` and the direction returns to the diagonal with ratio 0.75.
- The last line standardizes the rescaled data and compares: `True`. Standardized data do not depend on the units of the features.

**Picture.** Both panels show the same three observations, centered, with equal scales on the two axes. On the left the features are in their original units; the arrow is the first principal direction, at 45 degrees. On the right feature 0 has been multiplied by 3 (a smaller factor than 100, so that the picture stays readable): the cloud is three times wider, and the arrow has turned toward the horizontal axis. The text in each panel gives the direction and the explained ratio. Conclude that the first principal direction is a property of the data and of the units together.

![Two panels with equal axis scales: the first principal direction of three centered points before and after feature 0 is multiplied by three; the direction turns toward the stretched axis](../../figures/029_feature_scale.png)

#### Idea 5: fit on training data only

**Say it aloud.** "The means, the scales and the directions are parameters. They are estimated from the training rows and then held fixed." Read **data leakage** as "information from the evaluation data reaching a choice that was supposed to be made without it".

**How to think about it.** PCA has learned quantities: `μ` (n numbers), possibly the scales (n numbers), and `V_k` (n times k numbers). They are part of the model. Without standardization, a test row is transformed as `z = (x − μ_train) V_k`. If training used standardization, first form `u_j = (x_j − μ_train,j)/s_train,j` for each retained feature, then use `z = uV_k`. Say: "subtract the stored training mean, divide by the stored training scale, then project." Apply the same zero-variance-column policy as in training: omit those columns, or use scale 1 to leave them unscaled. The test row does not get a vote on the means, scales or directions. If it does, the representation has been tuned to the test set, and the test result no longer measures performance on unseen data.

For the preceding three-row example, `μ = (4, 3)`, the scales are `(2, 2)`, and the first standardized direction is `(1, 1)/√2`. A test row `(6, 3)` becomes `((6−4)/2, (3−3)/2) = (1, 0)`, with score `1/√2`. Omitting the division gives `(2, 0)` and score `√2`, twice as large. The snippet below uses no standardization.

**In Python, line by line.**

<!-- run:029-16 -->
```python
import numpy as np

train = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [3.0, 0.0]])
test = np.array([[9.0, 10.0], [11.0, 8.0]])

def fit(X):
    mu = X.mean(axis=0)
    C = X - mu
    values, vectors = np.linalg.eigh(C.T @ C / (X.shape[0] - 1))
    v = vectors[:, -1]
    return mu, v * np.where(v[0] < 0, -1.0, 1.0)

mu_train, v_train = fit(train)
print("fitted on training rows only: mean", mu_train, " direction", np.round(v_train, 4))
print("  test scores:", np.round((test - mu_train) @ v_train, 4))

everything = np.vstack([train, test])
mu_all, v_all = fit(everything)
print("fitted on training AND test rows (leak): mean", np.round(mu_all, 4), " direction", np.round(v_all, 4))
print("  test scores:", np.round((test - mu_all) @ v_all, 4))
```
<!-- out:029-16 -->
```text
fitted on training rows only: mean [3. 3.]  direction [0.4472 0.8944]
  test scores: [8.9443 8.0498]
fitted on training AND test rows (leak): mean [5.3333 5.    ]  direction [0.7221 0.6917]
  test scores: [6.1066 6.1674]
```

- `train` has four rows and `test` has two. `fit(X)` returns the feature means and the first direction of whatever rows it is given.
- `mu_train, v_train = fit(train)` uses the training rows only: mean `(3, 3)`, direction `(0.4472, 0.8944)`, which is `(1, 2)/√5`.
- `(test - mu_train) @ v_train` centers the test rows with the **training** mean and projects them on the **training** direction. The scores are `8.9443` and `8.0498`.
- `np.vstack([train, test])` stacks the two tables into one with six rows. Fitting on it gives a different mean, `(5.3333, 5)`, and a different direction, `(0.7221, 0.6917)`: the two test rows are far from the training cloud and have pulled both toward themselves.
- The leaked scores are `6.1066` and `6.1674`. They differ from the correct ones, and the order of the two test rows has reversed: the first test row had the larger score under the correct procedure and has the smaller score under the leaked one.

**Common mistake.** Calling a library's "fit and transform" function on the full dataset before splitting it. How to notice: search the code for the place where the mean is computed and check which rows reach it. The repair is to split first, fit on the training part, and apply the stored parameters to the rest.

**Why a researcher cares.** Three of these five points decide whether a published figure can be reproduced. A direction reported without its sign convention can come out negated on another machine. A "first principal component" from a near-tie is unstable under a change of random seed. A PCA of activations whose dimensions have very different scales mostly reports the largest-scale dimensions. The main tutorial's foundations state the same rules in [section 24](../../../tutorial/00_math_foundations_2_linear_algebra.md#pca): it tells you to freeze μ and V_k for held-out data, and its exercise 3 asks why feature rescaling changes PCA.

## Small singular values describe inverse sensitivity

For a real invertible square A, the Euclidean operator norm is its largest singular value, σ_max: it is the largest possible output norm for a unit input. Its inverse's operator norm is 1/σ_min. The **2-norm condition number** is `κ₂(A)=σ_max/σ_min≥1`.

Here is the derivation of the norm facts. In SVD input coordinates write `x=Σ_i a_i v_i` with `‖x‖²=Σ_i a_i²`. Then `‖Ax‖²=Σ_i σ_i² a_i²≤σ_max²‖x‖²`, and choosing x as a unit largest-singular-value direction attains equality. For an invertible square matrix every σ_i is positive, and `A⁻¹u_i=v_i/σ_i`. Its largest stretch is therefore 1/σ_min. The same upper-bound argument applies to rectangular A by including its nullspace coordinates with zero stretch; it justifies the norm inequality used below.

If Ax=b and the right side changes to b+δb while A remains fixed, then `δx=A⁻¹δb`. For x≠0, the norm inequalities give:

```text
‖δx‖ ≤ ‖A⁻¹‖ ‖δb‖
‖b‖ ≤ ‖A‖ ‖x‖
‖δx‖/‖x‖ ≤ κ₂(A) ‖δb‖/‖b‖.
```

This is a worst-case relative bound for this perturbation model. It does not say every perturbation is amplified maximally, and it does not include simultaneous changes in A without a further argument.

For A=diag(1,ε), 0<ε<1, take b=(1,0), giving x=(1,0). Change b by (0,ε); the solution changes by (0,1). A relative input change ε causes a relative solution change one, attaining amplification 1/ε. All arithmetic can be exact; ill-conditioning is a property of the mathematical problem, not merely a floating-point bug.

In contrast, A=εI scales all directions equally and has κ₂=1 despite a small determinant and large absolute inverse scale. It can amplify absolute perturbations by 1/ε while preserving relative perturbation ratios. Specify absolute or relative sensitivity and the scale of the original quantities.

### Step by step: the operator norm, the condition number and the sensitivity bound

The subject changes here. The first half of the lesson asked which directions of a dataset matter. This half asks a question about solving `Ax = b`: if `b` is slightly wrong, how wrong can `x` be? The same tool answers both: the singular values. This part slows down four ideas: the operator norm, the norm of the inverse, the condition number, and the bound with its two examples.

#### Idea 1: the operator norm is the largest stretch

**Say it aloud.** Read `‖A‖` (with a matrix inside the bars) as "the operator norm of A" or "the two-norm of A". By meaning: "the largest factor by which A can lengthen a vector". Read `σ_max` as "sigma max", the largest singular value. Do not read `‖A‖` as "the size of the entries of A": a matrix with small entries can have a large inverse, and the operator norm is about what the matrix does to vectors, not about how its entries look.

**How to think about it.**

1. *What kind of object is `‖A‖`?* One nonnegative number attached to a matrix.
2. *How is it defined?* Apply `A` to every unit vector `x` and record the length `‖Ax‖`. The largest value is `‖A‖`. Because `A(cx) = cAx`, the same number is the largest value of `‖Ax‖/‖x‖` over all nonzero `x`: the largest stretch factor.
3. *What inequality does it give?* For every vector `x`: `‖Ax‖ ≤ ‖A‖ ‖x‖`. This is the only property of the norm that the bound below uses.
4. *How is it computed?* The section proves that it equals `σ_max`.
5. *What is the smallest example?* `A = diag(3, 1/2)`. It triples the first coordinate and halves the second. The largest stretch is 3, along `(1, 0)`.

**By hand, every step.** The proof that `‖Ax‖ ≤ σ_max ‖x‖`, with equality for some `x`. What may be assumed: the SVD of lesson 028. There is an orthonormal basis `v₁, ..., v_n` of the input space and orthonormal vectors `u_i` in the output space with `Av_i = σ_i u_i` (and `Av_i = 0` when `σ_i = 0`).

1. Write `x = Σ_i a_i v_i`. (Every vector has coordinates in a basis; `a_i = v_i · x` because the basis is orthonormal.)
2. `‖x‖² = Σ_i a_i²`. (Pythagorean theorem for an orthonormal basis, lesson 027.)
3. `Ax = Σ_i a_i Av_i = Σ_i a_i σ_i u_i`. (Linearity of `A`; `Av_i = σ_i u_i`.)
4. `‖Ax‖² = Σ_i σ_i² a_i²`. (The `u_i` with `σ_i > 0` are orthonormal, so the Pythagorean theorem applies again; terms with `σ_i = 0` contribute zero.)
5. `σ_i² a_i² ≤ σ_max² a_i²` for each `i`. (`σ_i ≤ σ_max` and `a_i² ≥ 0`.)
6. `‖Ax‖² ≤ σ_max² Σ_i a_i² = σ_max² ‖x‖²`. (Sum step 5; use step 2.)
7. `‖Ax‖ ≤ σ_max ‖x‖`. (Square roots of nonnegative numbers keep the order.)
8. Equality: take `x = v₁`, the direction of the largest singular value. Then `‖Av₁‖ = ‖σ_max u₁‖ = σ_max`.

This is the same argument as the PCA proof: a sum of nonnegative weights times values cannot exceed the largest value. There the values were eigenvalues of `S`; here they are squared singular values of `A`.

A matrix that is not diagonal: `A = [[1, 2], [0, 1]]`.

1. `AᵀA = [[1, 0], [2, 1]] [[1, 2], [0, 1]] = [[1·1 + 0·0, 1·2 + 0·1], [2·1 + 1·0, 2·2 + 1·1]] = [[1, 2], [2, 5]]`. (Matrix product, entry by entry.)
2. `det(AᵀA − λI) = (1 − λ)(5 − λ) − 4 = λ² − 6λ + 1`. (Determinant; expand.)
3. Roots: `λ = (6 ± √(36 − 4))/2 = (6 ± √32)/2 = 3 ± 2√2`. (Quadratic formula; `√32 = 4√2`.)
4. Singular values: `σ = √(3 ± 2√2) = √2 ± 1`. (Check: `(√2 ± 1)² = 2 ± 2√2 + 1 = 3 ± 2√2`.)
5. `σ_max = √2 + 1 ≈ 2.4142` and `σ_min = √2 − 1 ≈ 0.4142`.

**In Python, line by line.** Plain Python first: try 3600 unit vectors and record the longest and shortest output.

<!-- run:029-17 -->
```python
import math

A = [[1.0, 2.0],
     [0.0, 1.0]]

largest, smallest = 0.0, float("inf")
at_largest = at_smallest = None
steps = 3600
for step in range(steps):
    t = math.pi * step / steps
    x = (math.cos(t), math.sin(t))
    Ax = (A[0][0] * x[0] + A[0][1] * x[1], A[1][0] * x[0] + A[1][1] * x[1])
    stretch = math.hypot(Ax[0], Ax[1])
    if stretch > largest:
        largest, at_largest = stretch, 180 * step / steps
    if stretch < smallest:
        smallest, at_smallest = stretch, 180 * step / steps

print(f"largest  stretch {largest:.4f} at {at_largest:.2f} degrees")
print(f"smallest stretch {smallest:.4f} at {at_smallest:.2f} degrees")
print(f"ratio {largest / smallest:.4f}")
print(f"sqrt(2) + 1 = {math.sqrt(2) + 1:.4f},  sqrt(2) - 1 = {math.sqrt(2) - 1:.4f},  3 + 2 sqrt(2) = {3 + 2 * math.sqrt(2):.4f}")
print("determinant:", A[0][0] * A[1][1] - A[0][1] * A[1][0])
```
<!-- out:029-17 -->
```text
largest  stretch 2.4142 at 67.50 degrees
smallest stretch 0.4142 at 157.50 degrees
ratio 5.8284
sqrt(2) + 1 = 2.4142,  sqrt(2) - 1 = 0.4142,  3 + 2 sqrt(2) = 5.8284
determinant: 1.0
```

- `steps = 3600` unit vectors, at angles from 0 to a little below 180 degrees in steps of 0.05 degrees. `math.pi * step / steps` is the angle in radians.
- `x = (math.cos(t), math.sin(t))` is a unit vector. `Ax` is the matrix times that vector, written out for two components.
- `stretch = math.hypot(Ax[0], Ax[1])` is the length of `Ax`; `math.hypot(a, b)` returns `√(a² + b²)`. Because `x` has length one, this is the stretch factor.
- The two `if` statements keep the largest and smallest stretch and the angles where they occur.
- The output: largest `2.4142` at 67.5 degrees, smallest `0.4142` at 157.5 degrees (90 degrees apart, as singular directions must be), ratio `5.8284`. The next line prints the exact values from the hand calculation for comparison.
- The determinant is 1.0. The matrix preserves area, yet it stretches one direction by 2.41 and shrinks another to 0.41.

#### Idea 2: the norm of the inverse is one over the smallest singular value

**Say it aloud.** Read `‖A⁻¹‖ = 1/σ_min` as "the norm of A inverse equals one over sigma min". By meaning: "the direction that A shrinks the most is the direction that undoing A stretches the most."

**How to think about it.** `A` sends `v_i` to `σ_i u_i`. Its inverse must send `u_i` back to `v_i/σ_i`. So the inverse has singular values `1/σ_i`, and the largest of those belongs to the smallest `σ_i`. A hypothesis is needed: `A` must be square and invertible, which means every `σ_i > 0`. If some `σ_i = 0`, there is no inverse and `1/σ_i` is undefined.

**By hand, every step.**

1. `Av_i = σ_i u_i`. (SVD.)
2. Apply `A⁻¹` to both sides: `v_i = σ_i A⁻¹u_i`. (`A⁻¹A = I`; a scalar passes through a linear map.)
3. Divide by `σ_i`: `A⁻¹u_i = v_i/σ_i`. (This is where `σ_i ≠ 0` is used.)
4. So `A⁻¹` has singular values `1/σ_i`, with the roles of the `u_i` and the `v_i` exchanged. Its largest singular value is `1/σ_min`.
5. By Idea 1 applied to `A⁻¹`: `‖A⁻¹‖ = 1/σ_min`.

For `A = [[1, 2], [0, 1]]`: `1/σ_min = 1/(√2 − 1)`. Multiply numerator and denominator by `√2 + 1`: `(√2 + 1)/((√2 − 1)(√2 + 1)) = (√2 + 1)/(2 − 1) = √2 + 1 ≈ 2.4142`.

#### Idea 3: the condition number

**Say it aloud.** Read `κ₂(A) = σ_max/σ_min` as "kappa two of A equals sigma max over sigma min". `κ` is the Greek letter kappa. By meaning: "the ratio between the largest and the smallest stretch of A". Say "the condition number of A is about six" or "A is ill-conditioned" (large `κ`) or "well-conditioned" (`κ` near 1). Do not say "A is nearly singular because its determinant is small": the determinant is a different quantity, as the snippet below shows.

**How to think about it.**

1. *What kind of object is it?* A number with no unit, at least 1. It is at least 1 because `σ_max ≥ σ_min`.
2. *Why a ratio?* Because the question is about relative changes. Multiplying `A` by 1000 multiplies both `σ_max` and `σ_min` by 1000 and leaves `κ` unchanged.
3. *What does `κ = 1` mean?* Every direction is stretched by the same factor. Orthogonal matrices and nonzero multiples of the identity (`cI` with `c ≠ 0`) have `κ = 1`: every singular value of `cI` is `|c| > 0`, so `κ₂ = |c|/|c| = 1`. The zero matrix `0 · I` is excluded: its singular values are all 0, it has no inverse, and `σ_max/σ_min` would be `0/0`. (NumPy's `np.linalg.cond` returns `inf` for it, not 1.)
4. *What is it not?* It is not the determinant. It is not a property of an algorithm. It is not a statement about any one perturbation; it is the worst case.

**By hand, every step.** For `A = [[1, 2], [0, 1]]`:

1. `κ₂ = σ_max/σ_min = (√2 + 1)/(√2 − 1)`. (Definition.)
2. `= (√2 + 1)(√2 + 1)`. (`1/(√2 − 1) = √2 + 1`, from Idea 2.)
3. `= 2 + 2√2 + 1 = 3 + 2√2 ≈ 5.8284`. (Expand the square.)

Check by a different route: the scan above measured the ratio `5.8284`.

**In Python, line by line.**

<!-- run:029-18 -->
```python
import numpy as np

A = np.array([[1.0, 2.0],
              [0.0, 1.0]])
sigma = np.linalg.svd(A, compute_uv=False)
print("singular values:", np.round(sigma, 4))
print("sigma_max / sigma_min:", round(float(sigma[0] / sigma[-1]), 4))
print("np.linalg.cond(A)    :", round(float(np.linalg.cond(A)), 4))

A_inv = np.linalg.inv(A)
print("A inverse:", A_inv.tolist())
sigma_inv = np.linalg.svd(A_inv, compute_uv=False)
print("largest singular value of A inverse:", round(float(sigma_inv[0]), 4),
      " 1 / sigma_min:", round(float(1 / sigma[-1]), 4))

for name, M in [("0.001 * I", 0.001 * np.eye(2)),
                ("diag(1, 0.001)", np.diag([1.0, 0.001])),
                ("[[1, 1000], [0, 1]]", np.array([[1.0, 1000.0], [0.0, 1.0]]))]:
    print(f"{name:<20} determinant {np.linalg.det(M):.6g}   condition number {np.linalg.cond(M):.6g}")
```
<!-- out:029-18 -->
```text
singular values: [2.4142 0.4142]
sigma_max / sigma_min: 5.8284
np.linalg.cond(A)    : 5.8284
A inverse: [[1.0, -2.0], [0.0, 1.0]]
largest singular value of A inverse: 2.4142  1 / sigma_min: 2.4142
0.001 * I            determinant 1e-06   condition number 1
diag(1, 0.001)       determinant 0.001   condition number 1000
[[1, 1000], [0, 1]]  determinant 1   condition number 1e+06
```

- `np.linalg.svd(A, compute_uv=False)` returns only the singular values, largest first: `[2.4142 0.4142]`.
- `sigma[0] / sigma[-1]` is the largest over the smallest. `np.linalg.cond(A)` is NumPy's function for the condition number; its default is the 2-norm, computed from the SVD (primary source 5). The two lines print the same value.
- `np.linalg.inv(A)` is the inverse matrix, `[[1, −2], [0, 1]]`. Its largest singular value is `2.4142`, equal to `1/σ_min`.
- The loop prints the determinant and the condition number of three matrices. `0.001 * I` has a tiny determinant, `1e-06`, and condition number 1. `diag(1, 0.001)` has determinant `0.001` and condition number 1000. `[[1, 1000], [0, 1]]` has determinant 1 and condition number about one million. The determinant does not rank these matrices by sensitivity; the condition number does.

#### Idea 4: the bound, and the two examples

**Say it aloud.** Read `‖δx‖/‖x‖ ≤ κ₂(A) ‖δb‖/‖b‖` as "the norm of delta x over the norm of x is at most kappa two of A times the norm of delta b over the norm of b". `δ` is the Greek letter delta; `δb` is one symbol, "delta b", a small change in `b`, not `δ` times `b`. By meaning: "the relative change in the solution is at most the condition number times the relative change in the right side." Add the scope every time: "when only b changes and A stays fixed, and in the worst case."

**How to think about it.**

1. *What are the objects?* `A` is a fixed invertible matrix. `b` is the right side and `x` the solution of `Ax = b`. `δb` is a change in `b`; `δx` is the change it causes in `x`. `‖δb‖/‖b‖` is a relative change (lesson 005): the size of the change divided by the size of the thing changed.
2. *What kind of statement is it?* An inequality that holds for every `b ≠ 0` and every `δb`. It is an upper limit. Most perturbations are amplified less.
3. *Where does each factor of `κ` come from?* `‖A⁻¹‖` comes from the worst direction for `δb`. `‖A‖` comes from the worst direction for `x`: the bound is tight only when `b` is as large as possible for the size of `x`.
4. *What would break it?* `x = 0` (division by zero on the left; then `b = 0` too). A singular `A` (no inverse). A change in `A` itself (the bound does not cover it).

**By hand, every step.** The derivation.

1. `Ax = b` and `A(x + δx) = b + δb`. (The original system and the perturbed system. `δx` is defined as the change in the solution.)
2. Subtract the first equation from the second: `Aδx = δb`. (Linearity: `A(x + δx) − Ax = Aδx`.)
3. `δx = A⁻¹δb`. (Multiply both sides on the left by `A⁻¹`; `A` is invertible.)
4. `‖δx‖ ≤ ‖A⁻¹‖ ‖δb‖`. (The operator-norm inequality applied to the matrix `A⁻¹` and the vector `δb`.)
5. `‖b‖ = ‖Ax‖ ≤ ‖A‖ ‖x‖`. (The same inequality applied to `A` and `x`.)
6. `1/‖x‖ ≤ ‖A‖/‖b‖`. (Divide step 5 by the positive number `‖x‖ ‖b‖`. Here `x ≠ 0` is used, and `b ≠ 0` follows from it because `A` is invertible.)
7. Multiply step 4 by step 6: `‖δx‖/‖x‖ ≤ ‖A⁻¹‖ ‖A‖ ‖δb‖/‖b‖`. (Both inequalities have nonnegative sides, so they can be multiplied.)
8. `‖A‖ ‖A⁻¹‖ = σ_max · (1/σ_min) = κ₂(A)`. (Ideas 1 and 2.)

Now the first example with numbers: `A = diag(1, ε)` with `ε = 1/1000`, so `κ₂ = 1/(1/1000) = 1000`. `b = (1, 0)`.

1. Solve `Ax = b`: the equations are `1 · x₁ = 1` and `ε · x₂ = 0`. So `x = (1, 0)`. (A diagonal system: divide each right side by its diagonal entry.)
2. Change `b` by `δb = (0, ε) = (0, 1/1000)`. The new right side is `(1, 1/1000)`.
3. Solve again: `x₁ = 1` and `x₂ = (1/1000)/(1/1000) = 1`. New solution `(1, 1)`. So `δx = (0, 1)`.
4. Relative change of `b`: `‖δb‖/‖b‖ = (1/1000)/1 = 1/1000`.
5. Relative change of `x`: `‖δx‖/‖x‖ = 1/1 = 1`.
6. Amplification: `1 ÷ (1/1000) = 1000 = κ₂`. The bound is reached exactly.

Why it is reached: `b = (1, 0)` lies along the direction that `A` stretches most (step 5 of the derivation is an equality), and `δb = (0, ε)` lies along the direction that `A⁻¹` stretches most (step 4 is an equality).

Change `b` in the other coordinate: `δb = (ε, 0)`.

7. New solution: `x₁ = 1 + 1/1000`, `x₂ = 0`. So `δx = (1/1000, 0)`.
8. Relative change of `x`: `1/1000`. Amplification: `(1/1000) ÷ (1/1000) = 1`.

The same matrix, the same size of perturbation, and no amplification. The condition number is a worst case over directions.

The second example: `A = εI = diag(1/1000, 1/1000)`, `κ₂ = 1`, `b = (1, 0)`.

9. Solution: `x = (1000, 0)`.
10. `δb = (0, 1/1000)` gives `δx = (0, 1)`. The absolute change was multiplied by 1000.
11. Relative change of `x`: `1/1000`. Relative change of `b`: `1/1000`. Amplification 1.

The inverse of `εI` magnifies everything by 1000, the solution and the error alike, so their ratio is unchanged. That is why the section ends with "specify absolute or relative sensitivity".

**In Python, line by line.** Exact fractions, so that no rounding is involved: the amplification is a property of the mathematics.

<!-- run:029-19 -->
```python
from fractions import Fraction as F

def solve_diagonal(d, b):
    return [b[0] / d[0], b[1] / d[1]]

def norm_squared(v):
    return v[0] * v[0] + v[1] * v[1]

eps = F(1, 1000)
d = [F(1), eps]                      # A = diag(1, eps)
kappa = max(d) / min(d)
b = [F(1), F(0)]
x = solve_diagonal(d, b)
print("kappa =", kappa, "  x =", [str(c) for c in x])

for name, db in [("the second coordinate", [F(0), eps]),
                 ("the first coordinate", [eps, F(0)]),
                 ("both coordinates", [eps * F(3, 5), eps * F(4, 5)])]:
    x_new = solve_diagonal(d, [b[0] + db[0], b[1] + db[1]])
    dx = [x_new[0] - x[0], x_new[1] - x[1]]
    rel_in_sq = norm_squared(db) / norm_squared(b)
    rel_out_sq = norm_squared(dx) / norm_squared(x)
    amplification_sq = rel_out_sq / rel_in_sq
    print(f"change b in {name}: db = {[str(c) for c in db]}, dx = {[str(c) for c in dx]}")
    print(f"    (relative change of b)^2 = {rel_in_sq}, (relative change of x)^2 = {rel_out_sq}, "
          f"amplification^2 = {amplification_sq}, within bound: {amplification_sq <= kappa**2}")

d2 = [eps, eps]                      # A = eps * I
x2 = solve_diagonal(d2, b)
x2_new = solve_diagonal(d2, [b[0], b[1] + eps])
dx2 = [x2_new[0] - x2[0], x2_new[1] - x2[1]]
print("eps * I: kappa =", max(d2) / min(d2), " x =", [str(c) for c in x2], " dx =", [str(c) for c in dx2])
print("    absolute amplification |dx| / |db| =", dx2[1] / eps,
      "  relative amplification^2 =", (norm_squared(dx2) / norm_squared(x2)) / (eps * eps / norm_squared(b)))
```
<!-- out:029-19 -->
```text
kappa = 1000   x = ['1', '0']
change b in the second coordinate: db = ['0', '1/1000'], dx = ['0', '1']
    (relative change of b)^2 = 1/1000000, (relative change of x)^2 = 1, amplification^2 = 1000000, within bound: True
change b in the first coordinate: db = ['1/1000', '0'], dx = ['1/1000', '0']
    (relative change of b)^2 = 1/1000000, (relative change of x)^2 = 1/1000000, amplification^2 = 1, within bound: True
change b in both coordinates: db = ['3/5000', '1/1250'], dx = ['3/5000', '4/5']
    (relative change of b)^2 = 1/1000000, (relative change of x)^2 = 16000009/25000000, amplification^2 = 16000009/25, within bound: True
eps * I: kappa = 1  x = ['1000', '0']  dx = ['0', '1']
    absolute amplification |dx| / |db| = 1000   relative amplification^2 = 1
```

- `solve_diagonal(d, b)` solves a diagonal system: each component of `b` divided by the matching diagonal entry. `norm_squared(v)` returns `v₁² + v₂²`. The snippet compares squared norms throughout, because the square root of a fraction is usually not a fraction.
- `d = [F(1), eps]` holds the diagonal of `A`. `kappa = max(d) / min(d)` is 1000.
- The loop tries three perturbations of the same length `ε`: along the second coordinate, along the first, and along `(3/5, 4/5)`. For each, `x_new` is the new solution and `dx` the change.
- `rel_in_sq` is `(‖δb‖/‖b‖)²` and `rel_out_sq` is `(‖δx‖/‖x‖)²`. Their quotient is the squared amplification. It prints `1000000` (amplification 1000, the bound), `1` (no amplification), and `16000009/25`, which is about 640000 (amplification about 800).
- `amplification_sq <= kappa**2` is `True` each time: the bound holds.
- The last block is `εI`. It prints `kappa = 1`, the solution `(1000, 0)`, the absolute amplification 1000 and the squared relative amplification 1.

The third perturbation is instructive: its component along the sensitive direction is `4/5` of its length, and its amplification is `4/5` of 1000, to within a tiny correction. That result also depends on the chosen right side `b = (1, 0)`. A component along a sensitive direction can be strongly amplified in absolute size; it does not by itself make the relative amplification close to `κ`.

Keep `A = diag(1, 1/1000)` but choose `b = (0, 1)`. Now `x = (0, 1000)`. For any unit direction `(a, c)` and nonzero size `t`, take `δb = t(a, c)`. Then `δx = t(a, 1000c)`. Dividing the relative output change by the relative input change gives `√(a²/1000000 + c²) ≤ √(a² + c²) = 1`. With `(a, c) = (3/5, 4/5)`, its square is `16000009/25000000` and the amplification is about `0.800000225` (nine decimal places). No perturbation direction reaches the matrix bound 1000 for this right side. Typical behaviour depends on the right side, the perturbation distribution and the dimension.

The next snippet tests the bound on the non-diagonal matrix with random data, in NumPy.

<!-- run:029-20 -->
```python
import numpy as np

A = np.array([[1.0, 2.0],
              [0.0, 1.0]])
kappa = np.linalg.cond(A)
rng = np.random.default_rng(0)

worst = 0.0
for trial in range(2000):
    x = rng.normal(size=2)
    b = A @ x
    db = rng.normal(size=2) * 1e-3
    dx = np.linalg.solve(A, b + db) - x
    amplification = (np.linalg.norm(dx) / np.linalg.norm(x)) / (np.linalg.norm(db) / np.linalg.norm(b))
    worst = max(worst, amplification)
print(f"kappa = {kappa:.4f}")
print(f"largest amplification in 2000 random trials = {worst:.3f}")
print("never above kappa:", worst <= kappa)

U, sigma, Vt = np.linalg.svd(A)
x = Vt[0]                 # the input direction that A stretches most
b = A @ x
db = 1e-3 * U[:, 1]       # the output direction that A inverse stretches most
dx = np.linalg.solve(A, b + db) - x
amplification = (np.linalg.norm(dx) / np.linalg.norm(x)) / (np.linalg.norm(db) / np.linalg.norm(b))
print(f"amplification for the worst-case pair = {amplification:.4f}")
```
<!-- out:029-20 -->
```text
kappa = 5.8284
largest amplification in 2000 random trials = 5.825
never above kappa: True
amplification for the worst-case pair = 5.8284
```

- `rng = np.random.default_rng(0)` creates a random number generator with the fixed seed 0, so every run draws the same numbers.
- Each trial draws a solution `x`, forms `b = A @ x`, draws a small perturbation `db`, solves the perturbed system with `np.linalg.solve`, and measures the amplification. `np.linalg.norm` is the Euclidean length.
- The largest amplification in 2000 trials is `5.825`, a little below `κ = 5.8284`. No trial exceeds the bound.
- The last block builds the worst case on purpose. `Vt[0]` is the input direction that `A` stretches most; `U[:, 1]` is the output direction along which `A⁻¹` stretches most. The amplification is `5.8284`: the bound is attained.

**Picture.** Look at the left panel first: the right side `b = (1, 0)` as a dot, and around it a small circle of radius 0.1. Every point of that circle is a possible perturbed right side `b + δb`; all the perturbations have the same length. Two of them are marked: a triangle for the perturbation along the second coordinate and a square for the one along the first. Now look at the right panel, drawn to the same scale: the solution `x = (1, 0)` and the set of perturbed solutions for `A = diag(1, 1/4)`. The circle has become an ellipse four times taller than wide. The triangle has moved four times as far from the centre as the square. Conclude that `A⁻¹` turns a circle of equal-sized errors into an ellipse; that its longest half-axis is `‖A⁻¹‖ × 0.1 = (1/σ_min) × 0.1 = 4 × 0.1 = 0.4` and its shortest is `(1/σ_max) × 0.1 = 1 × 0.1 = 0.1`; and that the condition number is the ratio of the two, `0.4/0.1 = 4 = κ₂`. The condition number does not give the length of the longest half-axis: that is `1/σ_min` times the radius. Here the two numbers happen to agree (stretch 4, `κ₂ = 4`) only because `σ_max = 1`. For `A = (1/4)I` the circle would become a circle of radius 0.4, stretched 4 times in every direction, with `κ₂ = 1`.

![Left: a circle of perturbed right-hand sides around b. Right: the corresponding solutions form an ellipse four times taller than wide around x, for A equal to diag(1, 1/4)](../../figures/029_conditioning.png)

**Common mistake.** Using the determinant as a test for trouble: "the determinant is 1e-6, so the system is ill-conditioned" or "the determinant is 1, so the system is safe". Snippet 029-18 printed both failures: `0.001 · I` has determinant `1e-06` and condition number 1, and `[[1, 1000], [0, 1]]` has determinant 1 and condition number about `1e+06`. How to notice: the determinant changes when the whole matrix is multiplied by a constant (by the constant to the power `n`), and relative sensitivity does not. The repair is to compute the singular values or call `np.linalg.cond`.

**Why a researcher cares.** The condition number of a weight matrix says how unequally a layer treats directions, and the condition number of a loss surface's curvature says how hard gradient descent has to work. [Chapter 17, section 17.8](../../../tutorial/17_linear_algebra_deeper.md) measures `κ = 42.105/0.949 = 44.4` for a weight matrix of GPT-2 and connects it to training; the code is [code/11_linear_algebra_lora.py](../../../code/11_linear_algebra_lora.py), line 295, which prints `Sv[0] / Sv[-1]`. [Chapter 18, section 18.2](../../../tutorial/18_optimization_deep_dive.md) studies the function `½(x² + 100y²)`, whose curvatures 1 and 100 give condition number 100 (`KAPPA = 100.0` on line 65 of [code/12_optimization_experiments.py](../../../code/12_optimization_experiments.py)). The main tutorial's foundations restate this section's theorem in [section 29, "Conditioning and numerical rank"](../../../tutorial/00_math_foundations_2_linear_algebra.md#conditioning). When this is misunderstood, a researcher blames the optimizer or the hardware for an answer that moves when the input moves slightly, when the problem itself is sensitive.

## Numerical algorithms add their own errors

An algorithm may introduce rounding errors even for a well-conditioned problem. **Forward error** compares the computed answer to the exact answer for the supplied data. **Backward error** asks how much the supplied data would need to change so that the computed answer were exact. A small backward error can still accompany a large forward error when the problem is ill-conditioned.

For full-column-rank rectangular A, define κ₂(A)=σ_max/σ_min using its positive singular values. The normal-equation matrix has eigenvalues σ_i², so `κ₂(AᵀA)=κ₂(A)²`. Forming it also rounds dot products in floating-point arithmetic. This explains why a mathematically valid normal-equation derivation need not be the most accurate numerical implementation. The exact Fraction project teaches equations and sensitivity without pretending its approach settles floating-point solver design.

### Step by step: forward error, backward error, and why the normal equations square the condition number

The previous section was about the mathematical problem: all arithmetic was exact. This section adds the computer. This part slows down three ideas: what a floating-point number can and cannot store, the two ways of measuring an algorithm's error, and the identity `κ₂(AᵀA) = κ₂(A)²` with an example in which forming `AᵀA` destroys the answer.

#### Idea 1: floating-point numbers and machine epsilon

**Say it aloud.** "A float stores about sixteen significant decimal digits. Machine epsilon is the gap between one and the next larger float."

**How to think about it.** Python's `float` type stores a number in 64 bits, and only finitely many numbers fit. The result of every arithmetic operation is rounded to the nearest number that can be stored. The spacing of storable numbers near 1 is called **machine epsilon**; Python's documentation defines it as the "difference between 1.0 and the least value greater than 1.0 that is representable as a float" (primary source 7), and on this machine it is `2⁻⁵² ≈ 2.22 × 10⁻¹⁶`, as the snippet below prints. A sum `1 + t` with `t` smaller than half of that spacing rounds back to exactly 1: the small part is lost. This single fact is the cause of everything in this section.

#### Idea 2: forward error and backward error

**Say it aloud.** "Forward error: how far is my computed answer from the true answer? Backward error: how far is the problem that my answer solves exactly from the problem I was given?" Do not say "the residual is tiny, so the answer is accurate": a tiny residual is a statement about backward error.

**How to think about it.**

1. *What are the objects?* The data (`A` and `b`), the exact solution `x` for those data, and the computed solution `x̂` ("x hat") that the program returned.
2. *Forward error* compares answers: `‖x̂ − x‖/‖x‖`. It is what you want to know, and you usually cannot compute it, because you do not have `x`.
3. *Backward error* compares problems. Compute the **residual** `r = b − Ax̂`. Then `Ax̂ = b − r` exactly: `x̂` solves the system with `A` fixed and right side changed by `−r`. The relative size `‖r‖/‖b‖` measures backward error when only `b` may change. In floats, computing the residual can itself round; the snippet below evaluates it with exact fractions.
4. *How are they linked?* By the bound of the previous section, with `δb = −r` and `δx = x̂ − x`: forward error `≤ κ₂(A) ×` (relative residual). This bounds the forward error; it does not determine it. A backward-stable solver allowing changes in both `A` and `b` instead controls a scaled residual such as `‖r‖/(‖A‖‖x̂‖ + ‖b‖)`. Say: "residual size divided by the combined matrix-times-solution scale and right-side scale." This need not make the `b`-only quantity `‖r‖/‖b‖` near machine epsilon.
5. *What is it not saying?* A large forward error alone does not show that the algorithm is poor. A large `κ` permits a large forward error even with a small backward error. More accurate arithmetic can reduce solver error for the stored data. It cannot recover information already lost when uncertain input data were rounded.

For the distinction in item 4, let `A = diag(10⁻⁶, 1)`, `b = (1, 1)`, and `η = 2⁻⁵²`. Change only the lower-left entry of `A` from 0 to `η`. The relative matrix change is `η`. Solving the changed system exactly gives `x̂ = (10⁶, 1 − 10⁶η)`, with residual `(0, 10⁶η)` for the original system. The `b`-only backward error is `10⁶η/√2 ≈ 1.57 × 10⁻¹⁰` (three significant digits). A matrix change at machine-epsilon scale therefore need not give a `b`-only backward error at that scale.

**In Python, line by line.** A 2-by-2 system solved by elimination in floats, then judged with exact fractions.

<!-- run:029-21 -->
```python
import math
import sys
from fractions import Fraction as F

print("machine epsilon:", sys.float_info.epsilon)
print("equal to 2**-52:", sys.float_info.epsilon == 2**-52)
print("1.0 + epsilon == 1.0     :", 1.0 + sys.float_info.epsilon == 1.0)
print("1.0 + epsilon / 2 == 1.0 :", 1.0 + sys.float_info.epsilon / 2 == 1.0)

a11, a12, a21, a22 = 0.1, 0.3, 0.3, 0.9000000001
b1, b2 = 0.4, 1.2000000001

# Gaussian elimination in floating point: subtract (a21 / a11) times row 1 from row 2.
factor = a21 / a11
pivot = a22 - factor * a12
right = b2 - factor * b1
x2 = right / pivot
x1 = (b1 - a12 * x2) / a11
print("computed x:", (x1, x2))

# The exact solution for the numbers that were actually stored.
A = [[F(a11), F(a12)], [F(a21), F(a22)]]
b = [F(b1), F(b2)]
det = A[0][0] * A[1][1] - A[0][1] * A[1][0]
exact = [(b[0] * A[1][1] - A[0][1] * b[1]) / det, (A[0][0] * b[1] - A[1][0] * b[0]) / det]
print("exact x for the stored data:", (float(exact[0]), float(exact[1])))

def norm(v):
    return math.sqrt(float(v[0] * v[0] + v[1] * v[1]))

error = [F(x1) - exact[0], F(x2) - exact[1]]
residual = [b[0] - (A[0][0] * F(x1) + A[0][1] * F(x2)),
            b[1] - (A[1][0] * F(x1) + A[1][1] * F(x2))]
forward = norm(error) / norm(exact)
backward = norm(residual) / norm(b)
print(f"relative forward error : {forward:.1e}")
print(f"relative residual      : {backward:.1e}")
print(f"ratio forward / residual: {forward / backward:.1e}")

import numpy as np
print(f"condition number of A  : {np.linalg.cond(np.array([[a11, a12], [a21, a22]])):.1e}")
```
<!-- out:029-21 -->
```text
machine epsilon: 2.220446049250313e-16
equal to 2**-52: True
1.0 + epsilon == 1.0     : False
1.0 + epsilon / 2 == 1.0 : True
computed x: (1.0000066613228058, 0.9999977795590649)
exact x for the stored data: (1.0000041633302204, 0.9999986122232599)
relative forward error : 1.9e-06
relative residual      : 2.9e-17
ratio forward / residual: 6.3e+10
condition number of A  : 1.0e+11
```

- The first four output lines show machine epsilon. `sys.float_info.epsilon` is `2.220446049250313e-16`, and the comparison with `2**-52` prints `True`. `1.0 + epsilon == 1.0` is `False` (the sum is the next float after 1), and `1.0 + epsilon / 2 == 1.0` is `True` (the sum rounded back to 1).
- The matrix is `[[0.1, 0.3], [0.3, 0.9000000001]]`. Its second row is almost three times its first, so it is almost singular.
- The five lines after the comment solve the system: the first three (`factor`, `pivot`, `right`) are the elimination step of Gaussian elimination from lesson 024 on a 2-by-2 system, and the last two (`x2`, `x1`) are back substitution. `factor = a21 / a11` is the multiple of row 1 to subtract from row 2. `pivot` is what is left of `a22`, and `right` what is left of `b2`. Then `x2 = right / pivot` and `x1` by back substitution. Every operation is rounded.
- The computed solution is `(1.0000066613228058, 0.9999977795590649)`.
- `F(a11)` converts a stored float to the exact fraction it holds (a float is always a fraction with a power of two as denominator). `A` and `b` then hold the stored data exactly. `det` and `exact` solve that system in exact arithmetic with the closed formula for two equations: for the matrix `[[a, b], [c, d]]` and right side `(p, q)`, the solution is `x₁ = (pd − bq)/(ad − bc)` and `x₂ = (aq − cp)/(ad − bc)`. (Eliminate `x₂` by taking `d` times the first equation minus `b` times the second; eliminate `x₁` in the same way.) The exact solution of the stored system is `(1.0000041633302204, 0.9999986122232599)` when printed as floats.
- `error` is the computed solution minus the exact one; `residual` is `b − Ax̂`, computed exactly. `norm` returns the Euclidean length as a float.
- The relative forward error is `1.9e-06`: the computed answer is right to about six digits, although floats carry sixteen.
- The relative residual is `2.9e-17`: smaller than machine epsilon. The computed answer solves an almost identical system.
- Their ratio is `6.3e+10`, and the condition number, printed on the last line, is `1.0e+11`. The ratio is below `κ`, as the bound requires, and close to it.

Read the result as a sentence: "this run has small backward error with A fixed, yet the ill-conditioned problem allows a much larger forward error." One run does not establish that the algorithm is backward stable for every input. Nor is its forward error unavoidable: round the exact fractions already computed to floats, then measure against those fractions. The relative forward error is about `3.7 × 10⁻¹⁷` (two significant digits), far below the elimination result `1.9 × 10⁻⁶`. A useful rule of thumb, not an equality: with `κ ≈ 10ᵏ`, worst-case amplification of a relative error can cost about `k` decimal digits. It does not say every solve loses that many.

Notice also that neither solution is `(1, 1)`, although the numbers were chosen so that `(1, 1)` solves the system as typed in decimal. The decimals `0.1`, `0.3` and `0.9000000001` are not stored exactly, and with `κ ≈ 10¹¹` those changes of about `10⁻¹⁷` in the data move the solution by a few times `10⁻⁶`. That is uncertainty in the data, the third kind of error that the lesson's Checkpoint asks you to keep distinct.

#### Idea 3: the Gram matrix has the squared condition number

**Say it aloud.** Read `κ₂(AᵀA) = κ₂(A)²` as "kappa two of A transpose A equals kappa two of A, squared". By meaning: "forming the normal equations turns a condition number of ten thousand into one hundred million."

**How to think about it.** Lesson 027 derived the least-squares solution from the **normal equations** `AᵀAθ = Aᵀy`. They are correct mathematics. As a recipe for a computer they have a cost: the matrix to be solved with is `AᵀA`, whose condition number is the square of that of `A`. The worst-case rule of thumb therefore allows roughly twice as many lost digits; it does not predict every solve. And if `κ(A)²` exceeds `1/ε_machine ≈ 4.5 × 10¹⁵`, that is `κ(A)` above about `6.7 × 10⁷`, the floating-point `AᵀA` can be exactly singular although `A` has independent columns. Methods that work on `A` itself (QR from lesson 027, or the SVD) avoid the squaring.

**By hand, every step.** The identity. What may be assumed: `A` has full column rank, so all its singular values are positive; `A = UΣVᵀ` with `UᵀU = I` and `V` orthogonal (lesson 028).

1. `AᵀA = (UΣVᵀ)ᵀ(UΣVᵀ)`. (Substitute the SVD.)
2. `= VΣᵀUᵀUΣVᵀ`. (Transpose of a product reverses the order.)
3. `= VΣ²Vᵀ`. (`UᵀU = I`, and `Σ` is diagonal so `ΣᵀΣ = Σ²`.) This is the compact SVD of lesson 028, the shapes that `full_matrices=False` returns: for an `m`-by-`n` matrix `A` with `m ≥ n`, `U` is `m`-by-`n` with orthonormal columns, and `Σ` is square, `n`-by-`n`, with `σ₁, ..., σ_n` on its diagonal. So `ΣᵀΣ = Σ²` is the `n`-by-`n` diagonal matrix with entries `σ_i²`. (In the full SVD, `Σ` is `m`-by-`n` with zero rows below the diagonal block; `ΣᵀΣ` is then still the `n`-by-`n` matrix with diagonal entries `σ_i²`, so the step holds either way.)
4. This is an orthogonal diagonalization of `AᵀA`: its eigenvalues are `σ_i²`. (Spectral form, lesson 028.)
5. `AᵀA` is symmetric PSD, so its singular values equal its eigenvalues: `σ_i²`. (Lesson 028.)
6. `κ₂(AᵀA) = σ_max²/σ_min² = (σ_max/σ_min)² = κ₂(A)²`. (Definition; a quotient of squares is the square of the quotient.)

With numbers, exercise 5 of the lesson: `A = diag(2, 0.01)`. `κ₂(A) = 2/0.01 = 200`. `AᵀA = diag(4, 0.0001)`. `κ₂(AᵀA) = 4/0.0001 = 40000 = 200²`.

Now an example in which the squaring is fatal. Let `δ = 10⁻⁸` and

```text
A = [1  1]
    [δ  0]
    [0  δ].
```

1. `(AᵀA)_00 = 1·1 + δ·δ + 0·0 = 1 + δ²`. (Column 0 with itself.)
2. `(AᵀA)_01 = 1·1 + δ·0 + 0·δ = 1`. (Column 0 with column 1.)
3. `(AᵀA)_11 = 1 + δ²`. So `AᵀA = [[1 + δ², 1], [1, 1 + δ²]]`.
4. Its eigenvalues are `(1 + δ²) + 1 = 2 + δ²` and `(1 + δ²) − 1 = δ²`. (The equal-diagonal pattern from the four-row example.)
5. So `σ_max = √(2 + δ²) ≈ 1.414` and `σ_min = δ = 10⁻⁸`, and `κ₂(A) ≈ 1.414 × 10⁸`.
6. `κ₂(AᵀA) = (2 + δ²)/δ² ≈ 2 × 10¹⁶`, which is more than `1/ε_machine ≈ 4.5 × 10¹⁵`.
7. In floats, `δ² = 10⁻¹⁶` is less than half of machine epsilon (`1.11 × 10⁻¹⁶`), so `1 + δ²` rounds to exactly `1`. The computed `AᵀA` is `[[1, 1], [1, 1]]`, which is singular: its determinant is `1·1 − 1·1 = 0`.

The columns of `A` are independent (the exact determinant of `AᵀA` is `(1 + δ²)² − 1 = 2δ² + δ⁴ ≈ 2 × 10⁻¹⁶`, not zero). The information that they are independent sat in `δ²`, and the rounding of one addition removed it.

**In Python, line by line.**

<!-- run:029-22 -->
```python
from fractions import Fraction as F
import numpy as np

delta = 1e-8
A = [[1.0, 1.0],
     [delta, 0.0],
     [0.0, delta]]

G = [[sum(A[i][j] * A[i][k] for i in range(3)) for k in range(2)] for j in range(2)]
print("A^T A in floating point:", G)
print("1.0 + delta * delta == 1.0:", 1.0 + delta * delta == 1.0)
print("float determinant of A^T A:", G[0][0] * G[1][1] - G[0][1] * G[1][0])

d = F(delta)
G_exact = [[1 + d * d, F(1)], [F(1), 1 + d * d]]
det_exact = G_exact[0][0] * G_exact[1][1] - G_exact[0][1] * G_exact[1][0]
print(f"exact determinant of A^T A: {float(det_exact):.3e}")

sigma = np.linalg.svd(np.array(A), compute_uv=False)
kappa = sigma[0] / sigma[1]
print(f"kappa(A) = {kappa:.3e},  kappa(A)^2 = {kappa**2:.3e},  1 / machine epsilon = {1 / np.finfo(float).eps:.3e}")

b = np.array(A) @ np.array([1.0, 1.0])
theta, residuals, rank, _ = np.linalg.lstsq(np.array(A), b, rcond=None)
print("np.linalg.lstsq on A itself: theta =", np.round(theta, 6), " rank used:", rank)
try:
    print(np.linalg.solve(np.array(G), np.array(A).T @ b))
except np.linalg.LinAlgError as e:
    print("normal equations in floating point ->", type(e).__name__ + ":", e)
```
<!-- out:029-22 -->
```text
A^T A in floating point: [[1.0, 1.0], [1.0, 1.0]]
1.0 + delta * delta == 1.0: True
float determinant of A^T A: 0.0
exact determinant of A^T A: 2.000e-16
kappa(A) = 1.414e+08,  kappa(A)^2 = 2.000e+16,  1 / machine epsilon = 4.504e+15
np.linalg.lstsq on A itself: theta = [1. 1.]  rank used: 2
normal equations in floating point -> LinAlgError: Singular matrix
```

- `A` is a list of three rows with `delta = 1e-8`. `G` is `AᵀA` computed in floats with the comprehension pattern used earlier. It prints `[[1.0, 1.0], [1.0, 1.0]]`.
- `1.0 + delta * delta == 1.0` is `True`: the rounding described in step 7.
- The float determinant of `AᵀA` is `0.0`. The exact determinant, computed with `F(delta)` (the fraction stored for `1e-8`), is `2.000e-16`.
- `np.linalg.svd(np.array(A), compute_uv=False)` gives the singular values of `A` itself. `κ(A)` is `1.414e+08`; its square `2.000e+16` exceeds `1/ε_machine = 4.504e+15`. `np.finfo(float)` is NumPy's table of facts about a floating-point type (primary source 10), here `float`, the 64-bit type; its attribute `.eps` is that type's machine epsilon, the same number `2⁻⁵²` as `sys.float_info.epsilon` in snippet 029-21. Say: "n p dot f-info of float, dot eps." `np.finfo(np.float32).eps` would give the 32-bit value `2⁻²³ ≈ 1.19 × 10⁻⁷`.
- `b = A @ (1, 1)` builds a right side whose exact least-squares solution is `θ = (1, 1)`.
- `np.linalg.lstsq(A, b, rcond=None)` solves the least-squares problem working on `A` directly; NumPy's documentation describes it as computing the vector that approximately solves `a @ x = b` and returns the solution, the residuals, the rank and the singular values of `a` (primary source 6). It returns `[1. 1.]` and reports rank 2.
- `np.linalg.solve(G, A.T @ b)` tries the normal equations with the float `AᵀA`. NumPy raises `LinAlgError: Singular matrix`. The `try` block catches the exception and prints its type and message.

**Common mistake.** Writing `theta = np.linalg.inv(A.T @ A) @ A.T @ y` because that is how the formula looks on paper. For well-conditioned `A` it works, and that is why the habit survives. How to notice the danger: print `np.linalg.cond(A)` and compare its square with `1e16`. The repair is `np.linalg.lstsq(A, y, rcond=None)`, or a QR factorization, both of which work with `A` and not with `AᵀA`.

**Why a researcher cares.** The same squaring appears whenever code forms `XᵀX`: a covariance matrix for PCA, a Gram matrix for least squares, a kernel matrix. Computing PCA from the SVD of the centered data `C`, as snippet 029-09 did, avoids forming `CᵀC`. The main tutorial's foundations fit a line with `np.linalg.lstsq` and not with an explicit inverse: see [code/00_foundations.py](../../../code/00_foundations.py), line 114, `w_best, b_best = np.linalg.lstsq(A, y, rcond=None)[0]`. In research, the symptom of ignoring this is a result that changes between `float32` and `float64`, or between two machines, and is then explained as "numerical noise" without the condition number being measured.

## Numerical rank uses an explicit scale threshold

Exact rank counts nonzero singular values. A **numerical rank** counts singular values larger than a chosen tolerance relative to units, scale, and uncertainty. One explicit convention might be `σ_i > max(atol, rtol·σ_max)`, with nonnegative absolute tolerance atol and relative tolerance rtol. This is a specified rule for an experiment, not a universal mathematical definition or a claim about every library's default.

For diag(1,10^−8), exact rank is two. Under atol=0 and rtol=10^−6, numerical rank is one. Uniformly scaling the matrix by a nonzero scalar leaves this purely relative decision unchanged. Adding an absolute tolerance can change the decision when units change. Dropping a small singular direction regularizes inverse sensitivity by choosing to ignore part of the signal; it can also remove real structure.

### Step by step: exact rank, numerical rank, and the tolerance you must state

This part slows down three ideas: why exact rank is the wrong question for measured or computed numbers, the threshold rule `σ_i > max(atol, rtol·σ_max)` evaluated by hand, and the difference between a relative and an absolute tolerance when units change.

#### Idea 1: why counting nonzero singular values is not enough

**Say it aloud.** "Exact rank counts the singular values that are not zero. Numerical rank counts the singular values that are larger than a threshold that I state." Follow the lesson's own instruction from "Speaking the language": do not say "zero" when you mean "below the chosen threshold".

**How to think about it.**

1. *What kind of object is a rank?* A whole number: a count. A count cannot change gradually. The singular values can: a singular value of `10⁻⁸` and one of `0` give ranks that differ by one, although the matrices differ by a tiny amount.
2. *Why does that matter?* Measurements have noise, and floating-point results have rounding. A singular value that is exactly zero in the mathematics comes out of a program as something like `10⁻¹⁷`. A test `σ != 0` then counts it. Exact rank is discontinuous, so it cannot be computed reliably from inexact numbers.
3. *What replaces it?* A decision rule: choose a threshold, and count the singular values above it. The count then depends on the threshold. Numerical rank is a property of the pair (matrix, tolerance), and a number reported without its tolerance is incomplete.
4. *What is it not?* The lesson says it directly: this is "a specified rule for an experiment, not a universal mathematical definition or a claim about every library's default".

#### Idea 2: the rule, by hand

**Say it aloud.** Read `σ_i > max(atol, rtol·σ_max)` as "sigma i is greater than the larger of a-tol and r-tol times sigma max". `atol` is the **absolute tolerance**: a fixed size, in the same units as the entries of the matrix. `rtol` is the **relative tolerance**: a fraction of the largest singular value, with no unit.

**By hand, every step.** The section's example: `diag(1, 10⁻⁸)` with `atol = 0` and `rtol = 10⁻⁶`.

1. The singular values of a diagonal matrix with positive entries are the entries: `σ₁ = 1`, `σ₂ = 10⁻⁸`. (Lesson 028.)
2. Exact rank: both are nonzero, so the exact rank is 2.
3. `rtol · σ_max = 10⁻⁶ × 1 = 10⁻⁶`.
4. Threshold: `max(0, 10⁻⁶) = 10⁻⁶`.
5. Is `σ₁ = 1 > 10⁻⁶`? Yes. Count it.
6. Is `σ₂ = 10⁻⁸ > 10⁻⁶`? No: `10⁻⁸` is one hundredth of `10⁻⁶`. Do not count it.
7. Numerical rank under this tolerance: 1.

Scale the matrix by 1000: `diag(1000, 10⁻⁵)`.

8. `rtol · σ_max = 10⁻⁶ × 1000 = 10⁻³`. Threshold `10⁻³`.
9. `1000 > 10⁻³`: count. `10⁻⁵ > 10⁻³`? No.
10. Numerical rank 1, unchanged. Both the singular values and the threshold were multiplied by 1000, so every comparison came out the same.

Exercise 6 of the lesson, as a third case: singular values 10, 0.001, 0 with `rtol = 0.0002`. Threshold `0.0002 × 10 = 0.002`. `10 > 0.002` yes; `0.001 > 0.002` no; `0 > 0.002` no. Numerical rank 1; exact rank 2.

Now an absolute tolerance and a change of units. A matrix measured in metres has singular values 2.0 and 0.003, and `atol = 0.01`, `rtol = 0`.

11. Threshold `max(0.01, 0) = 0.01`. `2.0 > 0.01` yes; `0.003 > 0.01` no. Numerical rank 1.
12. Express the same measurements in millimetres: every entry is multiplied by 1000, so the singular values are 2000 and 3. Keep the number `atol = 0.01`.
13. `2000 > 0.01` yes; `3 > 0.01` yes. Numerical rank 2.

The same physical data gave rank 1 and rank 2. The number 0.01 meant "one centimetre" in the first case and "one hundredth of a millimetre" in the second. An absolute tolerance has units, and it must be converted with the data.

**In Python, line by line.** Plain Python: the rule is a comparison and a count.

<!-- run:029-23 -->
```python
def numerical_rank(singular_values, atol=0.0, rtol=0.0):
    if atol < 0 or rtol < 0:
        raise ValueError("tolerances must be nonnegative")
    largest = max(singular_values, default=0.0)
    threshold = max(atol, rtol * largest)
    kept = [s for s in singular_values if s > threshold]
    return len(kept), threshold

def exact_rank(singular_values):
    return sum(1 for s in singular_values if s != 0)

cases = [
    ("diag(1, 1e-8), rtol 1e-6", [1.0, 1e-8], 0.0, 1e-6),
    ("the same matrix times 1000", [1000.0, 1e-5], 0.0, 1e-6),
    ("diag(1, 1e-8), rtol 1e-9", [1.0, 1e-8], 0.0, 1e-9),
    ("exercise 6: 10, 0.001, 0", [10.0, 0.001, 0.0], 0.0, 0.0002),
    ("metres: 2.0, 0.003, atol 0.01", [2.0, 0.003], 0.01, 0.0),
    ("millimetres: 2000, 3, atol 0.01", [2000.0, 3.0], 0.01, 0.0),
    ("zero matrix", [0.0, 0.0], 0.0, 1e-6),
]
for name, values, atol, rtol in cases:
    rank, threshold = numerical_rank(values, atol, rtol)
    print(f"{name:<32} exact rank {exact_rank(values)}  threshold {threshold:<8.3g} numerical rank {rank}")
```
<!-- out:029-23 -->
```text
diag(1, 1e-8), rtol 1e-6         exact rank 2  threshold 1e-06    numerical rank 1
the same matrix times 1000       exact rank 2  threshold 0.001    numerical rank 1
diag(1, 1e-8), rtol 1e-9         exact rank 2  threshold 1e-09    numerical rank 2
exercise 6: 10, 0.001, 0         exact rank 2  threshold 0.002    numerical rank 1
metres: 2.0, 0.003, atol 0.01    exact rank 2  threshold 0.01     numerical rank 1
millimetres: 2000, 3, atol 0.01  exact rank 2  threshold 0.01     numerical rank 2
zero matrix                      exact rank 0  threshold 0        numerical rank 0
```

- `def numerical_rank(singular_values, atol=0.0, rtol=0.0):` takes a list of singular values and two tolerances with default value zero.
- The `if` rejects negative tolerances by raising `ValueError`; the lesson requires both to be nonnegative.
- `largest = max(singular_values, default=0.0)` is `σ_max`. The `default` covers an empty list (a matrix with no rows or no columns).
- `threshold = max(atol, rtol * largest)` is the rule's right side.
- `kept = [s for s in singular_values if s > threshold]` keeps the values that pass. The comparison is strict (`>`), as in the lesson.
- The function returns the count and the threshold, so that the caller can report both.
- `exact_rank` counts values that are not zero.
- The seven cases print the exact rank, the threshold and the numerical rank. Rows 1 and 2 are the section's example and its rescaling: numerical rank 1 both times. Row 3 tightens `rtol` to `10⁻⁹`: the threshold falls below `10⁻⁸` and the numerical rank becomes 2. Row 4 is exercise 6. Rows 5 and 6 are the unit change: rank 1 in metres, rank 2 in millimetres with the same `atol`. Row 7 is the zero matrix: the threshold is 0, nothing is strictly greater than it, and the rank is 0.

The format `{threshold:<8.3g}` prints the threshold left-aligned in eight characters with three significant digits; the letter `g` chooses ordinary or exponent notation by size.

#### Idea 3: what a library does by default

**How to think about it.** A library function that returns a rank has to pick a tolerance when you give none. NumPy's `np.linalg.matrix_rank` documents its default: singular values above `S.max() * max(M, N) * eps` are counted, where `S.max()` is the largest singular value, `M` and `N` are the numbers of rows and columns, and `eps` is machine epsilon for the array's number type (primary source 8). That default is a relative tolerance of about `10⁻¹⁵` for small matrices of 64-bit floats (for a 3-by-3 matrix, `3 × 2⁻⁵² ≈ 6.7 × 10⁻¹⁶`), and of a few times `10⁻⁷` for small matrices of 32-bit floats, whose machine epsilon is `2⁻²³ ≈ 1.19 × 10⁻⁷` (for a 3-by-3 matrix, `3 × 2⁻²³ ≈ 3.6 × 10⁻⁷`). In either type it separates "rounding noise" from "everything else". It is not designed to separate measurement noise from signal; for that you must supply your own tolerance.

**In Python, line by line.**

<!-- run:029-24 -->
```python
import numpy as np

A = np.array([[0.1, 0.2, 0.3],
              [0.4, 0.5, 0.6],
              [0.5, 0.7, 0.9]])
print("row 2 equals row 0 + row 1 in exact arithmetic; in floats:", (A[0] + A[1] == A[2]).tolist())

sigma = np.linalg.svd(A, compute_uv=False)
print("two largest singular values:", np.round(sigma[:2], 4))
print("smallest singular value is exactly 0.0:", bool(sigma[2] == 0.0))
print("smallest singular value is below 1e-15:", bool(sigma[2] < 1e-15))

eps = np.finfo(float).eps
default_tol = sigma.max() * max(A.shape) * eps
print(f"NumPy's default tolerance: sigma_max * max(M, N) * eps = {default_tol:.2e}")
print("np.linalg.matrix_rank(A)            :", int(np.linalg.matrix_rank(A)))
print("count of sigma > default tolerance  :", int(np.sum(sigma > default_tol)))
print("count of sigma != 0 (the wrong test):", int(np.sum(sigma != 0)))
print("matrix_rank(A, rtol=0.2)            :", int(np.linalg.matrix_rank(A, rtol=0.2)))
```
<!-- out:029-24 -->
```text
row 2 equals row 0 + row 1 in exact arithmetic; in floats: [True, True, False]
two largest singular values: [1.5663 0.0813]
smallest singular value is exactly 0.0: False
smallest singular value is below 1e-15: True
NumPy's default tolerance: sigma_max * max(M, N) * eps = 1.04e-15
np.linalg.matrix_rank(A)            : 2
count of sigma > default tolerance  : 2
count of sigma != 0 (the wrong test): 3
matrix_rank(A, rtol=0.2)            : 1
```

- The third row of `A` was typed as the sum of the first two: `0.1 + 0.4 = 0.5`, `0.2 + 0.5 = 0.7`, `0.3 + 0.6 = 0.9`. In exact arithmetic the rows are dependent and the rank is 2.
- `(A[0] + A[1] == A[2]).tolist()` compares the float sums with the stored third row, entry by entry: `[True, True, False]`. The float `0.3 + 0.6` is not the float `0.9`. So in floats the third row is not exactly the sum of the first two.
- The two largest singular values are `1.5663` and `0.0813`.
- The smallest singular value is not exactly `0.0`, and it is below `1e-15`. (The snippet prints these two facts and not the value itself, because the last digits of a number that small differ between machines.)
- `default_tol` is NumPy's documented default, computed by hand: `1.04e-15`.
- `np.linalg.matrix_rank(A)` returns 2, and counting the singular values above `default_tol` gives 2 as well: the documented rule reproduces the function.
- Counting `sigma != 0` gives 3: the wrong test counts the rounding noise.
- `np.linalg.matrix_rank(A, rtol=0.2)` uses a relative tolerance of 0.2: the threshold is `0.2 × 1.5663 ≈ 0.313`, the second singular value `0.0813` falls below it, and the rank is 1. The same matrix has rank 3, 2 or 1 depending on the stated rule.

**Picture.** The horizontal axis numbers the singular values of one matrix from largest to smallest; the vertical axis is their size on a logarithmic scale. The labelled grid lines are at `10⁻¹⁶, 10⁻¹⁴, ..., 10⁰`: each grid line is one hundred times (two powers of ten) the one below it, and equal heights on the page mean equal factors. Look first at the dots: they fall in three groups, two large values, three middle values near `10⁻⁴`, and three near `10⁻¹⁵`. Then look at the two horizontal lines: the dashed line is the threshold for `rtol = 10⁻¹²` and the dotted line the threshold for `rtol = 10⁻²`. Dots above a line are counted by that rule. The first rule counts five and the second counts two. Conclude that a gap in the singular values is what makes a numerical rank meaningful: a threshold placed inside a gap gives a stable count, and the choice between the two gaps is a decision about what counts as signal.

![Singular values of one matrix on a logarithmic axis in three groups, with two horizontal threshold lines; five values lie above the lower threshold and two above the higher one](../../figures/029_numerical_rank.png)

**Common mistake.** Testing a float for exact zero: `if np.linalg.det(A) == 0:` or `rank = np.sum(sigma != 0)`. Snippet 029-24 shows the result: the count is 3 for a matrix whose exact rank is 2. How to notice: the answer changes when the same matrix is typed with different but mathematically equal decimals. The repair is a threshold comparison, with the tolerance stated in the report.

**Why a researcher cares.** The main tutorial counts the numerical rank of an attention head's query-key matrix. [code/11_linear_algebra_lora.py](../../../code/11_linear_algebra_lora.py), lines 54 to 57, defines `numerical_rank(M, rel_tol=1e-6)` as the number of singular values larger than `rel_tol` times the largest one: this lesson's rule with `atol = 0`. [Chapter 17, section 17.3](../../../tutorial/17_linear_algebra_deeper.md) prints the result for a 512-by-512 product of two 512-by-64 matrices: numerical rank 64, with the line `singular values 62..66: ['5.74e-01', '5.59e-01', '9.65e-08', '9.50e-08', '9.44e-08']`. The labels 62 to 66 are Python positions counted from 0 (the code prints `s[62:67]`), so these are the 63rd to the 67th values when counting from 1. The drop from `0.56` (position 63, the 64th value) to `9.65 × 10⁻⁸`, about `10⁻⁷` (position 64, the 65th value), is the gap: 64 values lie above it, which is the numerical rank 64; the `10⁻⁷` values are at the size of the rounding of the 32-bit floats in which the product was computed, and an exact-zero test would have reported a rank far above 64. Claims such as "the update is low-rank" or "the representation has collapsed to k dimensions" are numerical-rank claims, and each needs its tolerance.

## Python calculation

Predict the reconstruction and sensitive solve first. The PCA example's first projection matrix has all entries 1/2, so it can be evaluated without a numerical eigensolver.

```python
from fractions import Fraction as F

rows = [(2, 2), (-2, -2), (1, -1), (-1, 1)]
reconstruction = [(F(x+y, 2), F(x+y, 2)) for x, y in rows]
error = sum((x-u)**2 + (y-v)**2
            for (x, y), (u, v) in zip(rows, reconstruction))
total = sum(x*x + y*y for x, y in rows)
print(error)
print(1 - error / total)
epsilon = F(1, 1000000)
delta_b = epsilon
delta_x = delta_b / epsilon
print(delta_b)
print(delta_x)
```

Expect `4`, `4/5`, `1/1000000`, `1`. The last two values are changes in the second coordinates of b and x for the diagonal example. Repeat with a perturbation only in the first coordinate and explain why it does not receive the same amplification.

### Step by step: the lesson's program, line by line, and the repeat it asks for

**Say it aloud.** "The program checks two results from the lesson with exact fractions: the reconstruction error 4 and ratio four fifths of the four-row example, and the amplification one over epsilon of the diagonal solve."

**How to think about it.** The section says the first projection matrix "has all entries 1/2". That sentence replaces an eigensolver, so it deserves a derivation. The projection onto the line through a unit vector `v` is the matrix `P = vvᵀ` (lesson 027), with entries `P_jk = v_j v_k`.

**By hand, every step.** With `v = (1, 1)/√2`:

1. `P_00 = v_0 v_0 = (1/√2)(1/√2) = 1/2`. (`√2 · √2 = 2`.)
2. `P_01 = v_0 v_1 = 1/2`, `P_10 = 1/2`, `P_11 = 1/2`. (All components of `v` are equal.)
3. So `P = [[1/2, 1/2], [1/2, 1/2]]`.
4. A centered row `(x, y)`, written as a column, is sent to `P(x, y) = (x/2 + y/2, x/2 + y/2) = ((x + y)/2, (x + y)/2)`. (Matrix times vector.)

So the reconstruction of a row `(x, y)` is the pair with both entries equal to the row's average `(x + y)/2`. The square roots have cancelled, and the whole calculation can be done with fractions. Check with row `(2, 2)`: `(4/2, 4/2) = (2, 2)`. With row `(1, −1)`: `(0/2, 0/2) = (0, 0)`. Both match the section "A four-row example has exact eigenstructure".

**In Python, line by line.** The program below is the lesson's program with prints added, and with the repeat that the last sentence of the section asks for: a perturbation in the first coordinate.

<!-- run:029-25 -->
```python
from fractions import Fraction as F

rows = [(2, 2), (-2, -2), (1, -1), (-1, 1)]
reconstruction = [(F(x + y, 2), F(x + y, 2)) for x, y in rows]
for row, hat in zip(rows, reconstruction):
    print(row, "->", (str(hat[0]), str(hat[1])))
error = sum((x - u) ** 2 + (y - v) ** 2
            for (x, y), (u, v) in zip(rows, reconstruction))
total = sum(x * x + y * y for x, y in rows)
print("error:", error, " total:", total, " ratio:", 1 - error / total)

epsilon = F(1, 1000000)
print("perturb the SECOND coordinate of b by epsilon:")
delta_b = epsilon
delta_x = delta_b / epsilon          # second equation: epsilon * x2 = b2
print("  change in b2:", delta_b, " change in x2:", delta_x, " factor:", delta_x / delta_b)
print("perturb the FIRST coordinate of b by epsilon:")
delta_b = epsilon
delta_x = delta_b / 1                # first equation: 1 * x1 = b1
print("  change in b1:", delta_b, " change in x1:", delta_x, " factor:", delta_x / delta_b)
```
<!-- out:029-25 -->
```text
(2, 2) -> ('2', '2')
(-2, -2) -> ('-2', '-2')
(1, -1) -> ('0', '0')
(-1, 1) -> ('0', '0')
error: 4  total: 20  ratio: 4/5
perturb the SECOND coordinate of b by epsilon:
  change in b2: 1/1000000  change in x2: 1  factor: 1000000
perturb the FIRST coordinate of b by epsilon:
  change in b1: 1/1000000  change in x1: 1/1000000  factor: 1
```

- `from fractions import Fraction as F`: exact fractions under the short name `F`.
- `rows` holds the four centered observations.
- `reconstruction = [(F(x + y, 2), F(x + y, 2)) for x, y in rows]`: for each row, `for x, y in rows` unpacks the two features into `x` and `y`, and the pair `((x + y)/2, (x + y)/2)` is step 4 above. `F(x + y, 2)` is the exact fraction with numerator `x + y` and denominator 2. The first loop prints each row beside its reconstruction.
- `error = sum(... for (x, y), (u, v) in zip(rows, reconstruction))`: `zip` pairs each row with its reconstruction; `(x, y), (u, v)` unpacks both; the expression adds the squared differences of both features. The result is 4. Here `u, v` are the reconstructed features: the name `v` in this line is not the direction vector.
- `total = sum(x * x + y * y for x, y in rows)` is the total squared centered magnitude, 20.
- `1 - error / total` is `1 − 4/20`. Because `error` is a `Fraction`, the division is exact and the result prints as `4/5`. With plain integers, `4 / 20` would have produced the float `0.2`.
- `epsilon = F(1, 1000000)` is the small diagonal entry of `A = diag(1, ε)`.
- First case, the lesson's: the second equation of the system is `ε x₂ = b₂`, so a change `delta_b` in `b₂` changes `x₂` by `delta_b / epsilon`. With `delta_b = epsilon` the change is 1, and the factor is 1000000, which is `1/ε = κ₂(A)`.
- Second case, the repeat: the first equation is `1 · x₁ = b₁`, so a change in `b₁` changes `x₁` by the same amount. The factor is 1.

The answer to the section's question, "explain why it does not receive the same amplification": the first coordinate is divided by the diagonal entry 1, and the second by `ε`. A perturbation is amplified by `1/σ` of the direction it lies along. Only a perturbation with a part along the direction of the smallest singular value is amplified by the large factor.

**Common mistake.** Reading the program's last two printed values as "the error in `b`" and "the error in `x`" for whole vectors. They are changes in single coordinates. The relative amplification needs the norms of `b` and `x` as well: `‖b‖ = 1` and `‖x‖ = 1` here, which is why the coordinate changes and the relative changes happen to be the same numbers. With `b = (5, 0)` the coordinate changes would be the same and the relative changes five times smaller on both sides.

## Mental model

PCA chooses orthogonal coordinates that prioritize the variation in a centered dataset. Conditioning asks how strongly a problem's answer can respond to changes in its inputs. Numerical rank makes an explicit decision about which scales to treat as meaningful. Each concept depends on an objective, a norm, and a scale; none supplies an automatic judgment of scientific relevance.

## Speaking the language

Say “observation rows,” “feature columns,” “centered scores,” “explained variance on this dataset,” “squared reconstruction error,” “relative condition number,” and “numerical rank under this tolerance.” Avoid saying “zero” when you mean “below the chosen threshold.”

## Translation practice

“Retain k feature directions” becomes `Z=CV_k` followed by `C_hat=ZV_kᵀ`. “Count singular values above a threshold” becomes a comparison under a named tolerance convention. Repair “a stable algorithm fixes an ill-conditioned problem”: it can control algorithmic error but cannot remove intrinsic sensitivity without changing the estimation problem.

## Exercises

1. Center rows (1,2),(3,4),(5,6). Find CᵀC and sample covariance.
2. For covariance diag(9,1), find the first principal direction and explained variance ratio.
3. Why is centering required before interpreting CᵀC as the covariance used here?
4. In the four-row example, what are the rank-two reconstruction error and total explained variance?
5. For diag(2,0.01), compute κ₂ and the condition number of its Gram matrix.
6. For singular values 10,0.001,0 and atol=0,rtol=0.0002, find exact and numerical ranks.
7. Explain how a perfectly accurate algorithm can yield a sensitive solution when input measurements are uncertain.
8. Give two reasons a PCA component vector from another implementation may differ while the represented solution is equivalent.

## Worked solutions

1. Mean (3,4); centered rows (−2,−2),(0,0),(2,2). CᵀC has all entries eight, and division by m−1=2 gives covariance entries four.
2. Direction (1,0) up to sign; ratio 9/10. Eigenvalues are nine and one.
3. Without centering, the products include the feature means' contribution and measure second moments about the chosen origin, a different objective. Translating all observations would change them.
4. Zero reconstruction error and ratio one, since the two nonzero singular directions reproduce all centered rows.
5. κ₂=2/0.01=200. The Gram matrix has condition number 40,000.
6. Exact rank two. Threshold is 0.002, so only ten exceeds it; numerical rank one.
7. The exact solution itself changes strongly with allowed input perturbations. Removing algorithmic error does not determine which uncertain measured input was the true one.
8. A direction's sign can flip along with its scores, or an orthonormal basis can rotate within an eigenspace with repeated eigenvalue. Compare the relevant subspace or reconstruction as well as individual entries.

**A correction to the text above.** Exercise 4 asks for the "total explained variance", and solution 4 answers "ratio one". These are two different numbers. The explained variance of the two kept directions is the sum of their eigenvalues, `λ₁ + λ₂ = 16/3 + 4/3 = 20/3`, which equals the total variance (the total squared centered magnitude 20 divided by `m − 1 = 3`). The explained variance ratio is that sum divided by the total variance, `(20/3)/(20/3) = 1`. So the full answer to exercise 4 is: reconstruction error 0, explained variance `20/3`, explained variance ratio 1. (Checked with `fractions.Fraction`: `F(16, 3) + F(4, 3)` is `20/3`.)

## Checkpoint

Compute the first PCA direction in the example, reconstruct the retained component, and account for the discarded squared error. Then state a numerical-rank threshold with its units and explain an exact ill-conditioned solve. Keep descriptive dataset variation, algorithmic rounding, and uncertainty about measurements distinct.

[Previous lesson](028_symmetric_matrices_and_svd.md) · [Next lesson](030_tensors_shapes_and_contractions.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever a principal component, an explained-variance figure, a condition number or a rank appears in a paper, in a log or in your own code.

1. **Which axis holds the observations?** Say "rows are observations, columns are features" or the reverse, and check the shape. `S` must come out `n`-by-`n` with `n` the number of features.
2. **Was the data centered, and with which mean?** One mean per feature, computed from the training rows. The training columns then sum to zero up to rounding; validation and test columns need not. In snippet 029-16 the correctly transformed test rows are `(6, 7)` and `(8, 5)`, whose column sums are `(14, 12)`. Do not refit the mean on test rows to force their sums to zero.
3. **What units and scales do the features have?** Decide whether to standardize, and say so. Check for zero-variance features before dividing.
4. **Which divisor?** `m − 1` or `m`. It changes the eigenvalues by a constant factor and no direction.
5. **Is the explained variance ratio defined, and of what is it a fraction?** The denominator is the total centered squared magnitude of this dataset. It is not accuracy and not information.
6. **Are the leading eigenvalues well separated?** If two are close, compare their joint subspace and check its gap from the omitted directions before claiming stability. State the sign convention.
7. **For a solve: what is the condition number, and relative to which perturbation?** Compute `σ_max/σ_min`. State whether you mean relative or absolute sensitivity.
8. **Where could error come from?** Keep three sources apart: uncertainty in the data, sensitivity of the problem (`κ`), and rounding in the algorithm (backward error).
9. **Does the code form `AᵀA`?** If so, the condition number has been squared. Prefer a method that works on `A`.
10. **For a rank: what is the tolerance, and is it relative or absolute?** Report the count with its threshold, and look for a gap in the singular values.

### Where this lives in real systems

Each pointer below was checked by opening the file.

- **The same definitions in the main tutorial.** [Mathematics foundations 2, section 24](../../../tutorial/00_math_foundations_2_linear_algebra.md#pca) defines the centered table, the scores `Z = CV_k` and the reconstruction. [Section 29](../../../tutorial/00_math_foundations_2_linear_algebra.md#conditioning) states the sensitivity bound and a numerical-rank policy `max(atol, rtol·σ_max)`.
- **A numerical-rank function in the repository.** [code/11_linear_algebra_lora.py](../../../code/11_linear_algebra_lora.py), lines 54 to 57: `numerical_rank(M, rel_tol=1e-6)` returns the number of singular values larger than `rel_tol * s[0]`.
- **Numerical rank of an attention head.** [Chapter 17, section 17.3](../../../tutorial/17_linear_algebra_deeper.md) reports numerical rank 64 for the 512-by-512 product `W_Q W_Kᵀ` of one head, with the singular values on both sides of the gap printed.
- **The spectrum of a trained weight matrix.** [Chapter 17, section 17.6](../../../tutorial/17_linear_algebra_deeper.md) decomposes GPT-2's `mlp.c_fc.weight` and reports `σ₁ = 42.105` and `σ₇₆₈ = 0.949`. Section 17.8 turns those into the condition number 44.4.
- **Conditioning of an optimization problem.** [Chapter 18, section 18.2](../../../tutorial/18_optimization_deep_dive.md) runs three optimizers on a quadratic bowl with condition number 100; [code/12_optimization_experiments.py](../../../code/12_optimization_experiments.py), line 65, sets `KAPPA = 100.0`.
- **Least squares without an explicit inverse.** [code/00_foundations.py](../../../code/00_foundations.py), line 114, calls `np.linalg.lstsq(A, y, rcond=None)`.
- **PCA that does not help a task.** [Classical machine-learning foundations, "measure the curse of dimensionality"](../../../tutorial/00_classical_ml_foundations.md#do-curse): PCA to two components scores a mean of 0.511 where all coordinates score 0.638.

### A small investigation

**Question.** The lesson says that forming the normal equations "can worsen floating-point difficulties" because `κ₂(AᵀA) = κ₂(A)²`. How large is the effect in practice, as a function of `κ`?

**Prediction, written before running.** For least-squares problems with a known generating parameter and condition number `κ` from `10¹` to `10⁷`: solving through the normal equations should give a relative error against that parameter that grows like `κ²` times machine epsilon, so the base-10 logarithm of the error should rise by about 2 for each factor of ten in `κ`. Solving with a method that works on `A` itself (`np.linalg.lstsq`) should give an error that grows like `κ`: a slope of about 1. At `κ = 10⁷` the normal equations should have about 2 correct digits left (`10¹⁴ × 10⁻¹⁶ = 10⁻²`) and the direct method about 9.

**Method.** Build 40-by-6 matrices with prescribed singular values spaced evenly on a logarithmic scale from 1 down to `1/κ`: `A = U diag(σ) Vᵀ` with `U` and `V` taken from QR factorizations of seeded random matrices (lesson 027: the Q factor has orthonormal columns). Draw a generating parameter vector `θ`, set `y = A @ theta`, solve both ways, and record `‖θ̂ − θ‖/‖θ‖`. The multiplication that makes `y` rounds, so `θ` need not be the exact least-squares solution for the stored `A` and `y`. This error combines data-generation error and solver error. Measuring solver forward error alone would require an accurate reference solution for those stored arrays. Use 25 seeds per `κ` and take the **median**: sort the 25 errors and select the thirteenth (index 12), so one unusually large error does not set the reported size. With an even count, the median averages the two middle values (primary source 13). Fit a line to `log₁₀(error)` against `log₁₀(κ)`.

**Criterion, decided before running.** The prediction is confirmed if (a) the fitted slope for the normal equations is between 1.5 and 2.5, (b) the fitted slope for `lstsq` is between 0.5 and 1.5, and (c) `lstsq` is at least as accurate as the normal equations at every `κ`. Any one failure refutes it.

<!-- run:029-26 -->
```python
import numpy as np

def matrix_with_condition(kappa, rng, m=40, n=6):
    U, _ = np.linalg.qr(rng.normal(size=(m, n)))      # m-by-n, orthonormal columns
    V, _ = np.linalg.qr(rng.normal(size=(n, n)))      # n-by-n, orthogonal
    sigma = np.logspace(0, -np.log10(kappa), n)       # from 1 down to 1/kappa
    return U @ np.diag(sigma) @ V.T

def relative_error(theta_hat, theta):
    return np.linalg.norm(theta_hat - theta) / np.linalg.norm(theta)

eps = np.finfo(float).eps                             # machine epsilon of a 64-bit float, 2**-52
exponents = [1, 2, 3, 4, 5, 6, 7]
median_normal, median_direct = [], []
print("kappa   kappa^2 * eps   normal equations below it   kappa * eps   lstsq below it")
for k in exponents:
    errors_normal, errors_direct = [], []
    for seed in range(25):
        rng = np.random.default_rng(seed)
        A = matrix_with_condition(10.0**k, rng)
        theta = rng.normal(size=A.shape[1])
        y = A @ theta
        errors_normal.append(relative_error(np.linalg.solve(A.T @ A, A.T @ y), theta))
        errors_direct.append(relative_error(np.linalg.lstsq(A, y, rcond=None)[0], theta))
    median_normal.append(np.median(errors_normal))
    median_direct.append(np.median(errors_direct))
    kappa = 10.0**k
    normal_below = str(bool(median_normal[-1] < kappa**2 * eps))
    direct_below = str(bool(median_direct[-1] < kappa * eps))
    print(f"10^{k}    {kappa**2 * eps:.1e}         {normal_below:<5}                       {kappa * eps:.1e}       {direct_below}")

slope_normal = np.polyfit(exponents, np.log10(median_normal), 1)[0]
slope_direct = np.polyfit(exponents, np.log10(median_direct), 1)[0]
print(f"slope of log10(error) against log10(kappa), to the nearest whole number: "
      f"normal equations {round(slope_normal)}, lstsq {round(slope_direct)}")
print("at kappa = 10^7, lstsq error smaller by a factor above 10^6:", bool(median_normal[-1] > 1e6 * median_direct[-1]))
print("criterion (a) normal-equation slope between 1.5 and 2.5:", bool(1.5 < slope_normal < 2.5))
print("criterion (b) lstsq slope between 0.5 and 1.5:          ", bool(0.5 < slope_direct < 1.5))
print("criterion (c) lstsq at least as accurate at every kappa: ",
      all(d <= s for d, s in zip(median_direct, median_normal)))
```
<!-- out:029-26 -->
```text
kappa   kappa^2 * eps   normal equations below it   kappa * eps   lstsq below it
10^1    2.2e-14         True                        2.2e-15       True
10^2    2.2e-12         True                        2.2e-14       True
10^3    2.2e-10         True                        2.2e-13       True
10^4    2.2e-08         True                        2.2e-12       True
10^5    2.2e-06         True                        2.2e-11       True
10^6    2.2e-04         True                        2.2e-10       True
10^7    2.2e-02         True                        2.2e-09       True
slope of log10(error) against log10(kappa), to the nearest whole number: normal equations 2, lstsq 1
at kappa = 10^7, lstsq error smaller by a factor above 10^6: True
criterion (a) normal-equation slope between 1.5 and 2.5: True
criterion (b) lstsq slope between 0.5 and 1.5:           True
criterion (c) lstsq at least as accurate at every kappa:  True
```

What the summary lines of the snippet do:

- `eps = np.finfo(float).eps` is machine epsilon for 64-bit floats, `2⁻⁵² ≈ 2.2 × 10⁻¹⁶` (primary source 10).
- For each `κ`, the table prints the two estimates from the prediction, `κ²·eps` for the normal equations and `κ·eps` for `lstsq`, and whether the median error of each method is below its estimate. `str(bool(...))` turns the comparison into the text `True` or `False`, so that `:<5` can pad it to five characters.
- `round(slope_normal)` rounds the fitted slope to the nearest whole number.
- `np.polyfit(x, y, 1)` fits a straight line `y ≈ slope × x + intercept` by least squares and returns `[slope, intercept]`; `[0]` selects the slope (primary source 14). Here `x` is `exponents = log₁₀(κ)` and `y` is the logarithm of each median. Say: "fit a degree-one polynomial to the logged errors, then select its slope."
- The line for `κ = 10⁷` tests whether the normal-equation error is more than `10⁶` times the `lstsq` error.

Why the table prints comparisons and not the errors themselves. The errors are rounding-level quantities, and their exact size depends on the order in which the processor performs and rounds the operations. An earlier version of this snippet printed the power of ten of each median, rounded down (`np.floor(np.log10(...))`). At `κ = 10⁷` the normal-equation median sits close to `10⁻³`, so that version printed `about 10^-4` on one machine and `about 10^-3` on another (an aarch64 processor). Rounding down also hid how close the value was to the next power. These comparisons are less sensitive to small changes in rounding than printing a rounded power of ten. Their agreement is still an observation to check on each machine, not a guarantee for every implementation.

**Result.** All three parts of the criterion hold for errors measured against the generating parameter `θ`. These are not isolated solver forward errors for the stored arrays. At every `κ` in the table, the median normal-equation error is below `κ²·eps` and the median `lstsq` error is below `κ·eps`. The first estimate grows by two orders of magnitude per row, from `2.2 × 10⁻¹⁴` at `κ = 10` to `2.2 × 10⁻²` at `κ = 10⁷`; the second by one order per row, from `2.2 × 10⁻¹⁵` to `2.2 × 10⁻⁹`. The fitted slopes, rounded to whole numbers, are 2 for the normal equations and 1 for `lstsq`, as predicted, and the criterion lines confirm that they lie in the stated ranges. At `κ = 10⁷` the direct method is more accurate by a factor of more than `10⁶`. The prediction "about 2 correct digits left" for the normal equations and "about 9" for the direct method at `κ = 10⁷` came from these two estimates; because the measured errors are below the estimates, at least that many digits were kept. The `κ²·eps` and `κ·eps` estimates are upper-bound-style estimates, not predictions of the exact error.

**What would have changed my mind.** Equal slopes, or a slope near 2 for `lstsq`, would refute the predicted contrast for this experiment. I would then check the data construction, residuals and solver. A slope alone cannot identify the library's internal operations or show that squaring the condition number never matters. What this investigation does not show: solver error separated from data-generation error, behaviour for other singular-value patterns, problems with substantial residuals (the rounding in `y` here can already create a small residual), or behaviour in 32-bit floats, where machine epsilon is about `10⁻⁷` and the same failures arrive at much smaller `κ`.

### Say it in one minute

"PCA starts from a table with observations in rows and features in columns. I subtract each feature's mean, so the cloud is centered. The covariance matrix is C transpose C over m minus one: it is symmetric and positive semidefinite, and for any unit direction v, v transpose S v is the variance of the data projected on v. That quadratic form is largest at the top eigenvector of S, and its value there is the top eigenvalue; that is the first principal direction, and the next ones are the next eigenvectors, each perpendicular to the earlier ones. The same directions are the right singular vectors of the centered data, with eigenvalue equal to singular value squared over m minus one. Keeping k directions gives scores and a reconstruction, and the explained variance ratio is the kept eigenvalues over all of them. It describes this dataset's variance, not information and not accuracy, and it changes with feature scaling. The second half is about solving linear systems. The condition number is the largest singular value over the smallest. It bounds how much a relative error in the right side can grow in the solution, in the worst case. That is a property of the problem, separate from rounding in the algorithm. Forming A transpose A squares the condition number, so I solve least squares on A directly. And rank on a computer needs a stated tolerance: I count singular values above a threshold and I report the threshold."

## More practice, fully worked

Work each problem on paper before reading its solution.

### Problem 1 (routine, by hand)

Rows are observations: `(1, 4)`, `(3, 0)`, `(5, 2)`. Find the feature means, the centered table `C`, `CᵀC`, the sample covariance `S`, its eigenvalues and unit eigenvectors, and the explained variance ratio of the first direction.

**Worked solution.**

1. Mean of feature 0: `(1 + 3 + 5)/3 = 9/3 = 3`. Mean of feature 1: `(4 + 0 + 2)/3 = 6/3 = 2`. (Definition of the mean.)
2. Centered rows: `(1 − 3, 4 − 2) = (−2, 2)`; `(3 − 3, 0 − 2) = (0, −2)`; `(5 − 3, 2 − 2) = (2, 0)`. (Each entry minus its column's mean.)
3. Check: column 0 sums to `−2 + 0 + 2 = 0`; column 1 sums to `2 − 2 + 0 = 0`.
4. `(CᵀC)_00 = (−2)² + 0² + 2² = 8`. `(CᵀC)_01 = (−2)(2) + (0)(−2) + (2)(0) = −4`. `(CᵀC)_11 = 2² + (−2)² + 0² = 8`. So `CᵀC = [[8, −4], [−4, 8]]`.
5. `S = CᵀC/(m − 1) = CᵀC/2 = [[4, −2], [−2, 4]]`.
6. The diagonal entries are equal, so the eigenvectors are `(1, 1)` and `(1, −1)`. `S(1, −1) = (4 + 2, −2 − 4) = (6, −6) = 6 · (1, −1)`: eigenvalue 6. `S(1, 1) = (4 − 2, −2 + 4) = (2, 2) = 2 · (1, 1)`: eigenvalue 2.
7. Largest first: `λ₁ = 6` with `v₁ = (1, −1)/√2`; `λ₂ = 2` with `v₂ = (1, 1)/√2`.
8. Explained variance ratio of the first direction: `6/(6 + 2) = 6/8 = 3/4`.

The covariance is negative: feature 1 tends to be below its mean when feature 0 is above. The first direction is therefore the anti-diagonal `(1, −1)`, not the diagonal.

### Problem 2 (by hand, reconstruction)

For the data of Problem 1, keep the first direction only. Find the scores, the reconstructed centered rows, the reconstructed data rows, and the squared reconstruction error. Check the error against a singular value.

**Worked solution.**

1. The score of a centered row `(x, y)` along `v₁ = (1, −1)/√2` is `(x − y)/√2`.
2. Row `(−2, 2)`: `(−2 − 2)/√2 = −4/√2 = −2√2`. Row `(0, −2)`: `(0 + 2)/√2 = √2`. Row `(2, 0)`: `2/√2 = √2`.
3. Reconstruction is score times `v₁`. `−2√2 · (1, −1)/√2 = (−2, 2)`. `√2 · (1, −1)/√2 = (1, −1)`, for both remaining rows.
4. Add the means `(3, 2)`: `(1, 4)`, `(4, 1)`, `(4, 1)`.
5. Errors in centered form: `(−2, 2) − (−2, 2) = (0, 0)`. `(0, −2) − (1, −1) = (−1, −1)`, squared length 2. `(2, 0) − (1, −1) = (1, 1)`, squared length 2.
6. Squared reconstruction error: `0 + 2 + 2 = 4`.
7. Check: `σ₂² = (m − 1)λ₂ = 2 · 2 = 4`. It agrees. Also: total squared magnitude `8 + 4 + 4 = 16`, and `1 − 4/16 = 3/4`, the ratio of Problem 1.

The exact check in Python, for Problems 1 and 2 together:

<!-- run:029-27 -->
```python
from fractions import Fraction as F

X = [(1, 4), (3, 0), (5, 2)]
m = len(X)
mu = [F(sum(r[j] for r in X), m) for j in range(2)]
C = [[r[j] - mu[j] for j in range(2)] for r in X]
G = [[sum(c[j] * c[k] for c in C) for k in range(2)] for j in range(2)]
S = [[g / (m - 1) for g in row] for row in G]
print("mu =", [str(v) for v in mu])
print("C =", [[str(v) for v in row] for row in C])
print("C^T C =", [[str(v) for v in row] for row in G])
print("S =", [[str(v) for v in row] for row in S])
for d in [(1, -1), (1, 1)]:
    Sd = [S[0][0] * d[0] + S[0][1] * d[1], S[1][0] * d[0] + S[1][1] * d[1]]
    print(f"S times {d} = ({Sd[0]}, {Sd[1]}), eigenvalue {Sd[0] / d[0]}")

P = [[F(1, 2), F(-1, 2)], [F(-1, 2), F(1, 2)]]     # v v^T for v = (1, -1)/sqrt(2)
error = 0
for c in C:
    hat = [P[0][0] * c[0] + P[0][1] * c[1], P[1][0] * c[0] + P[1][1] * c[1]]
    e = (c[0] - hat[0]) ** 2 + (c[1] - hat[1]) ** 2
    error += e
    print(f"row {[str(v) for v in c]} -> {[str(v) for v in hat]}, squared error {e}")
total = sum(c[0] ** 2 + c[1] ** 2 for c in C)
print("error", error, " total", total, " explained ratio", 1 - error / total)
```
<!-- out:029-27 -->
```text
mu = ['3', '2']
C = [['-2', '2'], ['0', '-2'], ['2', '0']]
C^T C = [['8', '-4'], ['-4', '8']]
S = [['4', '-2'], ['-2', '4']]
S times (1, -1) = (6, -6), eigenvalue 6
S times (1, 1) = (2, 2), eigenvalue 2
row ['-2', '2'] -> ['-2', '2'], squared error 0
row ['0', '-2'] -> ['1', '-1'], squared error 2
row ['2', '0'] -> ['1', '-1'], squared error 2
error 4  total 16  explained ratio 3/4
```

The projection matrix `P = v₁v₁ᵀ` has entries `±1/2`: `P_00 = (1/√2)(1/√2) = 1/2`, `P_01 = (1/√2)(−1/√2) = −1/2`, and so on. Using it avoids square roots, as the lesson's own program did.

### Problem 3 (find and repair the error)

A colleague computes "the fraction of variance explained by the first component" with these two lines, for a data array `X` with observations in rows:

```text
C = X - X.mean()
ratio = s[0] / s.sum()        # s = singular values of C
```

Find both errors, repair them, and show the effect on the data `(11, 2), (9, −2), (12, 1), (8, −1)`.

**Worked solution.**

1. `X.mean()` with no axis is the mean of all entries of the table: one number. Subtracting it does not center the features. Here it is `(11 + 2 + 9 − 2 + 12 + 1 + 8 − 1)/8 = 40/8 = 5`, and the columns then sum to `20` and `−20`, not zero. The repair is `X.mean(axis=0)`, which gives the feature means `(10, 0)`.
2. `s[0] / s.sum()` divides singular values. Variance is proportional to the squares of the singular values. The repair is `s[0]**2 / np.sum(s**2)`.
3. By hand with the repair: centered rows `(1, 2), (−1, −2), (2, 1), (−2, −1)`. `CᵀC = [[1 + 1 + 4 + 4, 2 + 2 + 2 + 2], [8, 4 + 4 + 1 + 1]] = [[10, 8], [8, 10]]`. Eigenvalues `10 + 8 = 18` and `10 − 8 = 2`. Ratio `18/20 = 9/10`.

<!-- run:029-28 -->
```python
import numpy as np

X = np.array([[11.0, 2.0], [9.0, -2.0], [12.0, 1.0], [8.0, -1.0]])

# The colleague's version: two errors.
C_wrong = X - X.mean()
s_wrong = np.linalg.svd(C_wrong, compute_uv=False)
print("grand mean subtracted:", X.mean(), " column sums after it:", C_wrong.sum(axis=0))
print("colleague's ratio:", round(float(s_wrong[0] / s_wrong.sum()), 4))

# The repaired version.
C = X - X.mean(axis=0)
s = np.linalg.svd(C, compute_uv=False)
print("feature means subtracted:", X.mean(axis=0), " column sums after it:", C.sum(axis=0))
print("singular values:", np.round(s, 4))
print("repaired ratio:", round(float(s[0] ** 2 / np.sum(s**2)), 4))

V1 = np.linalg.svd(C, full_matrices=False)[2][:1].T
check = 1 - np.sum((C - C @ V1 @ V1.T) ** 2) / np.sum(C**2)
print("check by reconstruction error:", round(float(check), 4))
```
<!-- out:029-28 -->
```text
grand mean subtracted: 5.0  column sums after it: [ 20. -20.]
colleague's ratio: 0.7701
feature means subtracted: [10.  0.]  column sums after it: [0. 0.]
singular values: [4.2426 1.4142]
repaired ratio: 0.9
check by reconstruction error: 0.9
```

The colleague's number is `0.7701`; the correct one is `0.9`. The last line confirms the repaired value by the other route, one minus the reconstruction error over the total. The two errors pull in different directions (a wrong centering usually inflates the first component; unsquared singular values deflate the ratio), so the wrong answer can look plausible. The check that catches both: after centering, print the column sums; and compare the ratio with the reconstruction route.

### Problem 4 (explain aloud)

Without writing, explain to a colleague how a perfectly accurate algorithm can give an unreliable solution to `Ax = b`. Speak for about thirty seconds. Then compare with the model answer.

**Model answer.** "There are three separate things. The data, the problem and the algorithm. Suppose the algorithm is perfect: it returns the exact solution for the b it was given. But b came from a measurement, so the true b is somewhere within a small distance of it. The exact solutions for all those nearby right sides can be far apart: their spread, relative to the solution, can be as large as the condition number times the relative uncertainty in b. The condition number is the largest singular value of A over the smallest. So with a condition number of a million and measurements good to one part in a million, the solution can be wrong by a hundred percent, with no rounding at all. A better algorithm cannot fix that, because it is a property of the question. What can change it is changing the question: better measurements, a different parameterization, or regularization, which gives up part of the signal in exchange for stability."

Check your spoken answer against four points: it separated data uncertainty from algorithmic error; it named the condition number and what it bounds; it said the bound is a worst case or gave a concrete size; it said what can and cannot reduce the sensitivity.

### Problem 5 (coding)

Write a function `pca(X, k)` that fits PCA on the rows of `X` with the SVD and returns the feature means, the `k` directions as columns, the scores, and the explained variance ratio of each kept direction. It must refuse an input that does not have two axes, fewer than two observations, and a `k` outside `0..min(m−1, n)`. It must return `None` for the ratio when the total variance is zero. Fix the sign of each direction by a stated convention. Test it on the four-row example, on a shifted copy, and on each bad input.

**Worked solution.**

<!-- run:029-29 -->
```python
import numpy as np

def pca(X, k):
    """Fit PCA on the rows of X. Return the feature means, the k directions (columns),
    the scores, and the explained variance ratio of each kept direction (None if undefined)."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"X must have two axes, got shape {X.shape}")
    m, n = X.shape
    if m < 2:
        raise ValueError("need at least two observations")
    if not 0 <= k <= min(m - 1, n):
        raise ValueError(f"k must be between 0 and min(m-1, n) = {min(m - 1, n)}")
    mu = X[0].copy() if np.all(X == X[0]) else X.mean(axis=0)
    C = X - mu
    U, sigma, Vt = np.linalg.svd(C, full_matrices=False)
    for i in range(len(sigma)):                       # sign convention
        j = np.argmax(np.abs(Vt[i]))
        if Vt[i, j] < 0:
            Vt[i], U[:, i] = -Vt[i], -U[:, i]
    V_k = Vt[:k].T
    Z = C @ V_k
    total = float(np.sum(sigma**2))
    ratio = None if total == 0.0 else sigma[:k] ** 2 / total
    return mu, V_k, Z, ratio

def reconstruct(mu, V_k, Z):
    return Z @ V_k.T + mu

X = [[2, 2], [-2, -2], [1, -1], [-1, 1]]
mu, V_k, Z, ratio = pca(X, 1)
print("mu:", mu, " V_k shape:", V_k.shape, " Z shape:", Z.shape)
print("direction:", np.round(V_k[:, 0], 4), " ratio:", np.round(ratio, 4))
print("reconstruction:", (np.round(reconstruct(mu, V_k, Z), 4) + 0.0).tolist())

X_shifted = np.array(X) + np.array([100.0, -50.0])
mu2, V2, Z2, ratio2 = pca(X_shifted, 1)
print("after a shift: same direction:", np.allclose(V2, V_k), " same scores:", np.allclose(Z2, Z))

print("constant data ->", pca([[5, 7], [5, 7], [5, 7]], 1)[3])
print("constant decimal data ->", pca([[0.1], [0.1], [0.1]], 1)[3])
tiny = [[0.1], [0.1], [0.10000000000000002]]
print("distinct nearby rows retain a defined ratio:", pca(tiny, 1)[3] is not None)
for bad in ([1, 2, 3], [[1, 2]]):
    try:
        pca(bad, 1)
    except ValueError as e:
        print("ValueError:", e)
try:
    pca(X, 3)
except ValueError as e:
    print("ValueError:", e)
```
<!-- out:029-29 -->
```text
mu: [0. 0.]  V_k shape: (2, 1)  Z shape: (4, 1)
direction: [0.7071 0.7071]  ratio: [0.8]
reconstruction: [[2.0, 2.0], [-2.0, -2.0], [0.0, 0.0], [0.0, 0.0]]
after a shift: same direction: True  same scores: True
constant data -> None
constant decimal data -> None
distinct nearby rows retain a defined ratio: True
ValueError: X must have two axes, got shape (3,)
ValueError: need at least two observations
ValueError: k must be between 0 and min(m-1, n) = 2
```

Walk through the function. `np.asarray(X, dtype=float)` accepts a list of lists and makes a float array. `X.ndim` is the number of axes; the first check rejects a one-axis input such as `[1, 2, 3]`. The second check enforces `m ≥ 2`. The third uses the rank bound of this lesson: at most `min(m − 1, n)` directions carry variance. `np.all(X == X[0])` checks exact equality of all stored rows with the first. If they are identical, `mu` is a copy of that row; otherwise it is the column mean. This avoids rounding a sum of identical values into a different mean. `C` and the SVD then follow the lesson. The loop fixes signs: for each direction it finds the component with the largest absolute value (`np.argmax(np.abs(Vt[i]))`) and flips the direction, with the matching column of `U`, if that component is negative. `V_k = Vt[:k].T` puts the kept directions in columns. `ratio` is `σ_i²` over the sum of all `σ²`, or `None` when that sum is zero. `reconstruct` computes `Z V_kᵀ + μ`.

The tests: the four-row example gives direction `(0.7071, 0.7071)`, ratio `0.8` and the reconstruction of the lesson. Shifting every row by `(100, −50)` leaves the direction and the scores unchanged, because centering removes the shift. Identical integer rows and identical stored decimal rows both return `None`. The nearby but distinct rows in `tiny` keep a defined ratio: exact equality does not erase their small variation. The three bad inputs raise `ValueError` with a message that names the problem.

### Problem 6 (connects to machine learning)

(a) You collect the hidden state of a model at 10 token positions. Each hidden state has 768 numbers. You stack them as rows of a matrix `H`, center it, and form the 768-by-768 covariance matrix. Without computing anything, what is the largest rank it can have? (b) An attention head multiplies two matrices of shapes `(d, r)` and `(r, d)` with `r` much smaller than `d`. What is the largest possible exact rank of the `d`-by-`d` product, and what will a test for exactly nonzero singular values report when the product is computed in 32-bit floats? Check both with `d = 32`, `r = 4`.

**Worked solution.**

1. (a) `m = 10` observations and `n = 768` features. By the rank bound, `rank(S) ≤ min(n, m − 1) = min(768, 9) = 9`. The covariance matrix has 768 eigenvalues and at least 759 of them are zero. Without centering the bound would be 10.
2. (b) Every column of a product `AB` is a combination of the columns of `A`, so the rank of the product is at most the number of columns of `A`, which is `r` (lesson 025). The exact rank is at most 4.
3. In floats, the other `d − r` singular values come out as rounding noise, not as exact zeros. A test `s != 0` counts them. A relative threshold such as `10⁻⁶ σ_max` separates the 4 real ones from the noise, provided there is a gap.

<!-- run:029-30 -->
```python
import numpy as np

rng = np.random.default_rng(0)

tokens, width = 10, 768
H = rng.normal(size=(tokens, width))               # one row per token, one column per dimension
C = H - H.mean(axis=0)
sigma = np.linalg.svd(C, compute_uv=False)
print("C shape:", C.shape, " number of singular values:", sigma.shape[0])
print("rank of centered activations (default tolerance):", int(np.linalg.matrix_rank(C)))
print("bound min(n, m - 1):", min(width, tokens - 1))
print("rank without centering:", int(np.linalg.matrix_rank(H)))

d, r = 32, 4
Wq = rng.normal(size=(d, r)).astype(np.float32)
Wk = rng.normal(size=(d, r)).astype(np.float32)
M = Wq @ Wk.T                                       # (32, 32), a product through width 4
s = np.linalg.svd(M.astype(np.float64), compute_uv=False)
print("M shape:", M.shape)
print("singular values above 1e-6 * largest:", int(np.sum(s > 1e-6 * s[0])))
print("singular values that are not exactly zero: more than 4?", bool(np.sum(s != 0) > 4))
print("gap: s[3] / s[4] is larger than 1e5:", bool(s[3] / s[4] > 1e5))
```
<!-- out:029-30 -->
```text
C shape: (10, 768)  number of singular values: 10
rank of centered activations (default tolerance): 9
bound min(n, m - 1): 9
rank without centering: 10
M shape: (32, 32)
singular values above 1e-6 * largest: 4
singular values that are not exactly zero: more than 4? True
gap: s[3] / s[4] is larger than 1e5: True
```

The centered 10-by-768 matrix has rank 9 and the uncentered one rank 10, as predicted. The 32-by-32 product has 4 singular values above `10⁻⁶` times the largest, more than 4 that are not exactly zero, and a ratio of more than `10⁵` between the 4th and the 5th. `.astype(np.float32)` converts an array to 32-bit floats, the type most neural-network code uses. This is the calculation of [chapter 17, section 17.3](../../../tutorial/17_linear_algebra_deeper.md) in miniature.

### Problem 7 (hard: a nearly singular symmetric matrix)

Let `A = [[1, 1], [1, 1 + ε]]` with `ε = 1/100`. (a) Find the eigenvalues of `A` and its condition number, and compare with the estimate `4/ε`. (b) Solve `Ax = b` for `b = (2, 2)` and for `b = (2, 2.01)`. Compute the amplification of the relative change and compare it with `κ₂`. (c) Explain why the amplification is below `κ₂`.

**Worked solution.**

1. `A` is symmetric, so by lesson 028 its singular values are the absolute values of its eigenvalues.
2. Trace: `1 + 1.01 = 2.01`. Determinant: `1 · 1.01 − 1 · 1 = 0.01`. The characteristic polynomial is `λ² − 2.01λ + 0.01`. (For a 2-by-2 matrix it is `λ² − (trace)λ + det`.)
3. Discriminant: `2.01² − 4 · 0.01 = 4.0401 − 0.04 = 4.0001`. Its square root is about `2.000025`.
4. `λ = (2.01 ± √4.0001)/2 ≈ (2.01 ± 2.000025)/2`: `λ_big ≈ 2.0050125` and `λ_small ≈ 0.0049875` (seven decimal places). Both are positive.
5. `κ₂ = λ_big/λ_small ≈ 402.01`. The estimate `4/ε = 400` is within one percent. (Where the estimate comes from: for small `ε` the large eigenvalue is close to the trace, 2, and the small one is close to det/trace, `ε/2`; their quotient is `4/ε`.)
6. Solve with `b = (2, 2)`. Subtract the first equation from the second: `ε x₂ = 0`, so `x₂ = 0`; then `x₁ = 2 − 0 = 2`. `x = (2, 0)`.
7. Solve with `b = (2, 2.01)`. Subtract: `ε x₂ = 0.01`, so `x₂ = 0.01/0.01 = 1`; then `x₁ = 2 − 1 = 1`. New `x = (1, 1)`. `δx = (−1, 1)`.
8. Relative change of `b`: `‖(0, 0.01)‖/‖(2, 2)‖ = 0.01/√8 ≈ 0.00354`.
9. Relative change of `x`: `‖(−1, 1)‖/‖(2, 0)‖ = √2/2 ≈ 0.70711`.
10. Amplification, using the exact values before rounding: `(√2/2)/(0.01/√8) = 200`.
11. (c) Write the amplification as a product of two factors: `(‖δx‖/‖δb‖) × (‖b‖/‖x‖)`. The derivation of the bound replaced the first factor by its largest possible value `‖A⁻¹‖ = 1/λ_small ≈ 200.5` and the second by its largest possible value `‖A‖ = λ_big ≈ 2.005`.
12. First factor here: `‖δx‖/‖δb‖ = √2/0.01 ≈ 141.4`. That is about `1/√2` of 200.5. Reason: the line that `A⁻¹` stretches most is close to the line through `(1, −1)/√2`. The perturbation `(0, 0.01)` makes an acute angle of about 45 degrees with it, so the magnitude of its component along that line is about `cos 45° = 1/√2` of its length.
13. Second factor here: `‖b‖/‖x‖ = √8/2 ≈ 1.414`. That is about `1/√2` of 2.005. Reason: the direction that `A` stretches most is close to `(1, 1)/√2`, and `x = (2, 0)` makes an angle of about 45 degrees with it.
14. Product: `141.4 × 1.414 ≈ 200`, about half of `κ₂ ≈ 402`. Each of the two inequalities in the derivation was slack by a factor of about `√2`.

The numbers, checked in Python (exact fractions for the solves, floats for the square roots):

<!-- run:029-31 -->
```python
import math
from fractions import Fraction as F

eps = F(1, 100)
trace = 2 + eps
det = eps
disc = float(trace * trace - 4 * det)
lam_big = (float(trace) + math.sqrt(disc)) / 2
lam_small = (float(trace) - math.sqrt(disc)) / 2
print(f"eigenvalues: {lam_big:.7f} and {lam_small:.7f}")
print(f"kappa = {lam_big / lam_small:.2f},  estimate 4 / eps = {float(4 / eps):.0f}")

def solve(b):
    # [[1, 1], [1, 1 + eps]] x = b: subtract row 1 from row 2
    x2 = (b[1] - b[0]) / eps
    return [b[0] - x2, x2]

b = [F(2), F(2)]
db = [F(0), eps]
x = solve(b)
x_new = solve([b[0] + db[0], b[1] + db[1]])
dx = [x_new[0] - x[0], x_new[1] - x[1]]
print("x =", [str(v) for v in x], " new x =", [str(v) for v in x_new], " dx =", [str(v) for v in dx])
rel_b = math.sqrt(float(db[0] ** 2 + db[1] ** 2)) / math.sqrt(float(b[0] ** 2 + b[1] ** 2))
rel_x = math.sqrt(float(dx[0] ** 2 + dx[1] ** 2)) / math.sqrt(float(x[0] ** 2 + x[1] ** 2))
print(f"relative change of b {rel_b:.5f}, of x {rel_x:.5f}, amplification {rel_x / rel_b:.1f}")
```
<!-- out:029-31 -->
```text
eigenvalues: 2.0050125 and 0.0049875
kappa = 402.01,  estimate 4 / eps = 400
x = ['2', '0']  new x = ['1', '1']  dx = ['-1', '1']
relative change of b 0.00354, of x 0.70711, amplification 200.0
```

The lesson to keep: reaching the bound requires both norm inequalities to be tight. For this symmetric positive definite example, the original right side and its perturbation must lie in the corresponding extreme eigendirections. A measured amplification below `κ` does not contradict the bound. Predicting typical amplification also requires the original right side and a distribution for the perturbations; the condition number alone does not supply either.

## Notebook

The companion notebook is [pq029_pca_conditioning_and_numerical_rank.ipynb](../../../notebooks/prereq_steps/pq029_pca_conditioning_and_numerical_rank.ipynb). It follows this lesson in order. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the data table, the direction `v`, the number of kept directions `k`, the scale applied to a feature, the small diagonal entry `ε`, the perturbation, and the tolerances of the numerical rank. The notebook draws this lesson's figures live, adds plots that redraw from your numbers (the projected-variance curve for your data, the ellipse of perturbed solutions for your matrix, the error of the two least-squares methods against the condition number), and ends with five "Try it" exercises with worked answers that run. Its source of truth is the paired file `notebooks/prereq_steps/pq029_pca_conditioning_and_numerical_rank.py`.

## Sources

Every URL below was opened on 2026-12-08, and the cited statement was read on the page. The mathematics of this lesson (the variance objective, the spectral argument, the sensitivity bound) is derived in the lesson itself from lessons 025 to 028; the sources below support the statements about library behaviour and give places to read further.

**Primary sources**

1. NumPy Developers, "`numpy.mean`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.mean.html>, accessed 2026-12-08. States that `axis` is the "axis or axes along which the means are computed" and that with `keepdims` "the axes which are reduced are left in the result as dimensions with size one". Used in "Step by step: the data table, its means, the centered table and the covariance matrix", snippets 029-02 and 029-04.
2. NumPy Developers, "`numpy.cov`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.cov.html>, accessed 2026-12-08. States that with `rowvar` True (the default) "each row represents a variable, with observations in the columns", and that the "default normalization (False) is by `(N - 1)`". Used in snippet 029-02.
3. NumPy Developers, "`numpy.linalg.eigh`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigh.html>, accessed 2026-12-08. States that it returns "the eigenvalues in ascending order" and that "the column `eigenvectors[:, i]` is the normalized eigenvector corresponding to the eigenvalue `eigenvalues[i]`". Used in snippets 029-08, 029-10, 029-15 and 029-16.
4. NumPy Developers, "`numpy.linalg.svd`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html>, accessed 2026-12-08. States that the singular values are "sorted in descending order", gives the shapes for `full_matrices=False`, the factorization `u @ np.diag(s) @ vh`, and that "the rows of vh are the eigenvectors of AᴴA". Used in snippets 029-09, 029-12 and later.
5. NumPy Developers, "`numpy.linalg.cond`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.linalg.cond.html>, accessed 2026-12-08. States that the default `p=None` is the "2-norm, computed directly using the SVD", and defines the condition number as "the norm of x times the norm of the inverse of x". Used in "Step by step: the operator norm, the condition number and the sensitivity bound", snippets 029-18 and 029-20.
6. NumPy Developers, "`numpy.linalg.lstsq`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html>, accessed 2026-12-08. States that it "computes the vector x that approximately solves the equation `a @ x = b`" and returns the solution, the residuals, the rank and the singular values of `a`. Used in snippets 029-22 and 029-26.
7. Python Software Foundation, "`sys` — System-specific parameters and functions", Python 3.13 documentation, <https://docs.python.org/3.13/library/sys.html>, accessed 2026-12-08. Defines `sys.float_info.epsilon` as the "difference between 1.0 and the least value greater than 1.0 that is representable as a float". Used in "Step by step: forward error, backward error, and why the normal equations square the condition number", snippet 029-21.
8. NumPy Developers, "`numpy.linalg.matrix_rank`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.linalg.matrix_rank.html>, accessed 2026-12-08. States that the rank "is the number of singular values of the array that are greater than tol", that the default `tol` is `S.max() * max(M, N) * eps`, and that `rtol` was added in version 2.0.0. Used in "Step by step: exact rank, numerical rank, and the tolerance you must state", snippets 029-05, 029-24 and 029-30.
9. Python Software Foundation, "`fractions` — Rational numbers", Python 3.13 documentation, <https://docs.python.org/3.13/library/fractions.html>, accessed 2026-12-08. States that a `Fraction` built from a `float` has "exactly the same value", with the example that `Fraction(1.1)` is not `Fraction(11, 10)`. Used in snippets 029-21 and 029-22, which convert stored floats to exact fractions.
10. NumPy Developers, "`numpy.finfo`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.finfo.html>, accessed 2026-12-08. Describes `finfo` as "Machine limits for floating point types" and `eps` as "The difference between 1.0 and the next smallest representable float larger than 1.0", with "`eps = 2**-52`" for 64-bit floats. Used in snippets 029-22, 029-24 and 029-26 and in "Idea 3: what a library does by default".
11. NumPy Developers, "`numpy.sign`" and "`numpy.where`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.sign.html> and <https://numpy.org/doc/stable/reference/generated/numpy.where.html>, accessed 2026-12-08. `sign` "returns `-1 if x < 0, 0 if x==0, 1 if x > 0`"; `where` returns "elements chosen from x or y depending on condition" ("Where True, yield x, otherwise yield y"). Used for the sign convention of snippets 029-08 to 029-16.
12. NumPy Developers, "Indexing on ndarrays", NumPy v2.5 Manual, <https://numpy.org/doc/stable/user/basics.indexing.html>, accessed 2026-12-08. Section "Dimensional indexing tools": each `newaxis` "serves to expand the dimensions of the resulting selection by one unit-length dimension", and "`newaxis` is an alias for `None`". Used for `signs[:, None]` in snippets 029-09 and 029-12.
13. NumPy Developers, "`numpy.median`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.median.html>, accessed 2026-12-08. Defines the odd-count median as the "middle value of a sorted copy"; for an even count it averages the two middle values. Used in the small investigation and notebook Step 12.
14. NumPy Developers, "`numpy.polyfit`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.polyfit.html>, accessed 2026-12-08. Describes a "Least squares polynomial fit" and returns "Polynomial coefficients, highest power first." With degree 1 these are the slope and intercept. Used in the small investigation and notebook Step 12.
15. NumPy Developers, "`numpy.all`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.all.html>, accessed 2026-12-08. "Test whether all array elements along a given axis evaluate to True." With no axis it checks all dimensions. Used for exact row equality in snippets 029-15 and 029-29.

**Secondary sources to expand with**

- Marc Peter Deisenroth, A. Aldo Faisal and Cheng Soon Ong, *Mathematics for Machine Learning* (Cambridge University Press, 2020), free at <https://mml-book.github.io/>: chapter 4, "Matrix Decompositions", and chapter 10, "Dimensionality Reduction with Principal Component Analysis", derive PCA from the maximum-variance and the reconstruction viewpoints with machine-learning notation.
- Nicholas J. Higham, "What Is a Condition Number?" (2020), <https://nhigham.com/2020/03/19/what-is-a-condition-number/>: a short article by a numerical analyst; it defines a condition number as a measure of "the sensitivity of the solution to small perturbations in the input data" for general problems, of which `κ(A) = ‖A‖ ‖A⁻¹‖` is the case of a linear system.
- Wikipedia, "Condition number", <https://en.wikipedia.org/wiki/Condition_number>: reference page; it states the rule of thumb used in this lesson, that with `κ(A) = 10ᵏ` up to `k` digits of accuracy may be lost, and the formula `σ_max/σ_min`.
- Wikipedia, "Principal component analysis", <https://en.wikipedia.org/wiki/Principal_component_analysis>: reference page with the history (it attributes the invention to Karl Pearson in 1901 and the later independent development and the name to Harold Hotelling), the remark that "PCA is sensitive to the scaling of the variables", and the link to the SVD.

**Unverified**

- The estimate that worst-case amplification with `κ ≈ 10ᵏ` can cost about `k` decimal digits is a rule of thumb. It does not predict the error of a particular solve. Snippet 029-21 measures solver error for stored data; snippet 029-26 compares with a generating parameter and combines data-generation and solver error.
- Lloyd N. Trefethen and David Bau, *Numerical Linear Algebra* (SIAM, 1997), is the standard textbook treatment of conditioning, backward stability and least-squares algorithms. It is named from general knowledge as further reading; no page of it was opened today, so nothing in the lesson rests on it.

[Previous lesson](028_symmetric_matrices_and_svd.md) · [Next lesson](030_tensors_shapes_and_contractions.md) · [Course map](../../COURSE_MAP.md)
