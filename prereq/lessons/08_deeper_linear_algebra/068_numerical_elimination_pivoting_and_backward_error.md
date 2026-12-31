# 068 Numerical elimination, partial pivoting, and backward error

<!-- steps-layer: 2026-12-08 -->

**How to use this lesson.** The original text of this lesson is compact: it states each result once, in the notation a numerical analyst would use. Around it, a step-by-step layer has been added. After each section you will find a subsection titled "Step by step". It says the formulas aloud, explains how to picture them, carries out one small example by hand with no step left out, and then runs the same example in Python with the real output printed under the code. Read the original section first, then its step-by-step subsection, then the original section again. One system of three equations is carried through the whole layer: `A = [[2, 1, 1], [4, −6, 0], [−2, 9, 2]]`, `b = (3, 16, −14)`, with solution `x = (1, −2, 3)`. It is the lesson's own worked example. Every number in an output block was produced by running the code shown above it (Python 3.13.5, NumPy 2.5.4). Words used here and taught earlier: matrix product (lesson 023), elimination (024), condition number (029), floating-point rounding and unit roundoff (063), NumPy arrays (064), `Fraction` for exact arithmetic (used in lesson 067). The end of the lesson has a section on how a researcher uses these ideas, more worked problems, a notebook to experiment in, and the sources.

## Prerequisites

Use [023's matrix products](../../lessons/03_linear_algebra/023_matrices_and_linear_maps.md), [024's exact elimination](../../lessons/03_linear_algebra/024_elimination_and_linear_systems.md), [025's rank and nullspaces](../../lessons/03_linear_algebra/025_spaces_bases_rank_and_nullspace.md), [029's conditioning](../../lessons/03_linear_algebra/029_pca_conditioning_and_numerical_rank.md), [063's floating-point model](../../lessons/07_scientific_python/063_floating_point_rounding_and_error.md), and [064's array contracts](../../lessons/07_scientific_python/064_numpy_dtypes_ownership_and_numerical_contracts.md). [067's numerical QR lesson](067_numerical_orthogonality_householder_qr_and_least_squares.md) separates reconstruction, geometry, residuals, and parameters; the present lesson makes a different algorithm's error statements precise. Review [032's loop invariants](../../lessons/04_python/032_control_flow_and_invariants.md) and [034's functions](../../lessons/04_python/034_functions_scope_and_contracts.md) for the code.

We study a finite real n-by-n matrix A and a real n-vector b, n≥1. Exact solution claims assume A is nonsingular. Numerical conditional bounds assume nonzero computed pivots, finite intermediates, a stated nearest-rounding model, and no underflow that invalidates that model. Rectangular elimination and rank-deficient solves need additional contracts. We do not infer these hypotheses merely because a program returned a vector.

## Learning goals

Derive PA=LU for elimination with partial row pivoting, including the invariant for previously stored multipliers. Solve by a permutation, forward substitution, and back substitution. Prove an exact multiplier bound and an exact worst-case growth bound, then exhibit a family attaining it under a specified tie rule. Derive conditional componentwise factorization and triangular-solve backward-error bounds from arithmetic recurrences. Derive residual-based minimum normwise and componentwise perturbation measures, and distinguish both from forward parameter error and conditioning.

## Mental model

Elimination subtracts combinations of earlier equations to expose one new variable at a time. A pivot is the current coefficient used as a divisor. Partial pivoting chooses a large available divisor **within the current column**, moving that equation into the pivot position. The multipliers record which combinations were subtracted; keeping those records allows an exact triangular factorization.

Numerically, there are three separate questions. Does the elimination create large intermediate entries? Do the computed factors and solution exactly describe a nearby input problem? Does that nearby problem have nearly the same solution as the original? Growth affects arithmetic amplification, backward error measures nearby-problem agreement, and conditioning connects perturbations to solution changes. A small pivot alone does not answer all three questions.

## Speaking the language

| Symbol or term | Spoken reading | Meaning here |
| --- | --- | --- |
| pivot `a_kk^(k)` | “the current pivot at step k” | Divisor in the active matrix after earlier eliminations and the current row choice. |
| multiplier `l_ik` | “ell sub i k” | Current active entry divided by the pivot; coefficient of the row subtraction. |
| partial pivoting | “partial row pivoting” | Choose a largest magnitude in rows k through n of column k. |
| permutation matrix P | “P” | Reorders rows; one 1 in each row and column, zeros elsewhere. |
| `PA=LU` | “P A equals L U” | L unit lower triangular, U upper triangular. |
| unit lower triangular | “ones on the diagonal, zeros above it” | “Unit” describes the diagonal, not column lengths. |
| `ρ` | “rho, the growth factor” | Largest magnitude in all active elimination matrices divided by the largest input entry magnitude. |
| `|A|` | “entrywise absolute A” | Absolute value of each entry, not determinant or a matrix norm. |
| `|L||U|` | “absolute L times absolute U” | Ordinary matrix product of two entrywise absolute matrices. |
| `‖x‖∞` | “the infinity norm of x” | Maximum absolute coordinate. |
| `‖A‖∞` | “the induced infinity norm of A” | Maximum absolute row sum. |
| `r=b−Ax̂` | “the residual” | Exact residual of a stated trial vector, before diagnostic rounding. |
| `η∞`, `η_c` | “eta infinity,” “eta componentwise” | Minimum relative perturbation sizes under two specified models. |
| `u`, `γ_q` | “unit roundoff,” “gamma q” | `u=2⁻⁵³` for binary64 nearest rounding; `γ_q=qu/(1−qu)` requires qu<1. |
| `κ∞(A)` | “kappa infinity of A” | `‖A‖∞‖A⁻¹‖∞` for nonsingular A. |

For a real matrix A, determinant notation often uses vertical bars too. Here |A| always means entrywise absolute values when it occurs inside an error inequality. Say “the absolute-value matrix” to avoid ambiguity. A hat denotes a computed quantity, not a proof of its accuracy.

## Triangular equations preserve information when pivots are nonzero

For U upper triangular, solve Ux=y from the last row upward:

```text
x_i=(y_i−Σ_(j=i+1)^n U_ij x_j)/U_ii,    i=n,n−1,...,1.
```

For L lower triangular, solve Ly=c from the first row downward:

```text
y_i=(c_i−Σ_(j=1)^(i−1) L_ij y_j)/L_ii,    i=1,2,...,n.
```

When L is unit lower triangular, L_ii=1 and that last division can be skipped. Each sum uses already available coordinates; this is the algorithm's dependency order. If a diagonal divisor is zero, the formula is invalid. A triangular system can then be inconsistent or have nonunique solutions; it cannot be repaired by silently replacing that divisor by a small positive number.

A triangular matrix with all diagonal entries nonzero has a unique solution for every right-hand side: these recurrences construct it, and applying the same recurrences to the zero right-hand side proves that the nullspace is trivial. Tiny nonzero divisors can magnify errors, but exact uniqueness and numerical sensitivity are different claims.

### Step by step: solving a triangular system, one unknown at a time

**Say it aloud.** `Ux = y`: "U x equals y; U is upper triangular, so every entry below its diagonal is zero." The recurrence `x_i = (y_i − Σ_(j>i) U_ij x_j)/U_ii`: "x sub i equals y sub i, minus the sum of U i j times x j over the columns to the right of the diagonal, all divided by the diagonal entry U i i." The words "back substitution" mean: start with the last equation and work upward. "Forward substitution" means: start with the first equation and work downward.

**How to think about it.** A triangular system is a system that has already been untangled. Look at the last row of an upper triangular system: it contains one unknown, so it can be solved by one division. The row above it contains two unknowns, and one of them is now known. Move the known one to the other side and divide again. Each row hands you one new unknown, provided you visit the rows in the right order. Nothing has to be solved "simultaneously".

The diagonal entries are the divisors. That is why the section insists they are nonzero: a zero divisor does not mean "a very large answer", it means the row says either `0 = 0` (no information about that unknown) or `0 = something nonzero` (a contradiction).

**By hand, every step.** Use the two triangular matrices that elimination will produce for the running example in the next section:

```text
L = [ 1    0    0 ]      U = [ 2   1    1  ]      b = (3, 16, −14)
    [ 2    1    0 ]          [ 0  −8   −2  ]
    [−1  −5/4   1 ]          [ 0   0   1/2 ]
```

Forward substitution on `Ly = b`. Write the three equations out:

```text
row 1:      y₁                 =   3
row 2:    2·y₁ +      y₂        =  16
row 3:   −1·y₁ − (5/4)·y₂ + y₃ = −14
```

1. Row 1 has one unknown. `y₁ = 3`.
2. Row 2: the part already known is `2·y₁ = 2·3 = 6`. Subtract it: `y₂ = 16 − 6 = 10`.
3. Row 3: the part already known is `−1·y₁ − (5/4)·y₂ = −3 − 12.5 = −15.5 = −31/2`. Subtract it: `y₃ = −14 − (−31/2) = −14 + 15.5 = 1.5 = 3/2`.

So `y = (3, 10, 3/2)`. No division was needed because L has ones on its diagonal.

Back substitution on `Ux = y`. Write the three equations out:

```text
row 1:   2·x₁ + 1·x₂ +   1·x₃   =  3
row 2:         −8·x₂ −   2·x₃   = 10
row 3:                 (1/2)·x₃ = 3/2
```

1. Row 3 has one unknown. `x₃ = (3/2)/(1/2) = 3`.
2. Row 2: the known part is `−2·x₃ = −6`. Subtract it: `10 − (−6) = 16`. Divide by the diagonal entry −8: `x₂ = 16/(−8) = −2`.
3. Row 1: the known part is `1·x₂ + 1·x₃ = −2 + 3 = 1`. Subtract it: `3 − 1 = 2`. Divide by 2: `x₁ = 1`.

So `x = (1, −2, 3)`. Check in the original equations: `2·1 + 1·(−2) + 1·3 = 3`, `4·1 − 6·(−2) + 0 = 16`, `−2·1 + 9·(−2) + 2·3 = −14`. All three match b.

**In Python, line by line.** The two functions below are the two recurrences. `range(i)` is the columns `0 … i−1` (to the left of the diagonal); `range(i + 1, n)` is the columns to the right; `range(n − 1, −1, −1)` counts `n−1, n−2, …, 0`. Python counts from zero, so the program's `y[0]` is the page's `y₁`; the printed labels add one.

<!-- run:068-01 -->
```python
from fractions import Fraction as F

def forward_substitution(L, c, show=False):
    """Solve L y = c for lower triangular L, first row first."""
    n = len(c)
    y = [F(0)] * n
    for i in range(n):
        known = sum(L[i][j] * y[j] for j in range(i))          # uses y_0 .. y_(i-1), already computed
        y[i] = (c[i] - known) / L[i][i]
        if show:
            print(f"  y_{i + 1} = (({c[i]}) - ({known})) / ({L[i][i]}) = {y[i]}")
    return y

def back_substitution(U, y, show=False):
    """Solve U x = y for upper triangular U, last row first."""
    n = len(y)
    x = [F(0)] * n
    for i in range(n - 1, -1, -1):
        known = sum(U[i][j] * x[j] for j in range(i + 1, n))   # uses x_(i+1) .. x_(n-1), already computed
        x[i] = (y[i] - known) / U[i][i]
        if show:
            print(f"  x_{i + 1} = (({y[i]}) - ({known})) / ({U[i][i]}) = {x[i]}")
    return x

L = [[F(1), F(0), F(0)], [F(2), F(1), F(0)], [F(-1), F(-5, 4), F(1)]]
U = [[F(2), F(1), F(1)], [F(0), F(-8), F(-2)], [F(0), F(0), F(1, 2)]]
b = [F(3), F(16), F(-14)]

print("forward substitution, L y = b:")
y = forward_substitution(L, b, show=True)
print("back substitution, U x = y:")
x = back_substitution(U, y, show=True)
print("x =", [str(t) for t in x])
print("check L y =", [str(sum(L[i][j] * y[j] for j in range(3))) for i in range(3)])
print("check U x =", [str(sum(U[i][j] * x[j] for j in range(3))) for i in range(3)])
```
<!-- out:068-01 -->
```text
forward substitution, L y = b:
  y_1 = ((3) - (0)) / (1) = 3
  y_2 = ((16) - (6)) / (1) = 10
  y_3 = ((-14) - (-31/2)) / (1) = 3/2
back substitution, U x = y:
  x_3 = ((3/2) - (0)) / (1/2) = 3
  x_2 = ((10) - (-6)) / (-8) = -2
  x_1 = ((3) - (1)) / (2) = 1
x = ['1', '-2', '3']
check L y = ['3', '16', '-14']
check U x = ['3', '10', '3/2']
```

Each printed line is one of the hand steps above: the right-hand side, minus the known part, divided by the diagonal entry. The last two lines multiply back, which is an independent check: `L y` returns b and `U x` returns y.

**Common mistake.** Replacing a zero diagonal entry by a small number "so the division works". The run below shows what a zero diagonal means, and what the replacement does.

<!-- run:068-02 -->
```python
from fractions import Fraction as F

def back_substitution(U, y):
    n = len(y)
    x = [F(0)] * n
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - sum(U[i][j] * x[j] for j in range(i + 1, n))) / U[i][i]
    return x

U = [[F(1), F(1)], [F(0), F(0)]]            # a zero on the diagonal
for y in [[F(2), F(0)], [F(2), F(1)]]:
    try:
        print("y =", [str(t) for t in y], "-> x =", back_substitution(U, y))
    except ZeroDivisionError as e:
        print("y =", [str(t) for t in y], "->", type(e).__name__ + ":", e)

# What the two systems really are:
print("y = (2, 0): x1 + x2 = 2 and 0 = 0  -> many solutions, e.g. (2, 0), (0, 2), (5, -3)")
print("y = (2, 1): x1 + x2 = 2 and 0 = 1  -> no solution")

# The 'repair' that must not be made: replace the zero by a small number.
U_patched = [[F(1), F(1)], [F(0), F(1, 10**12)]]
print("patched, y = (2, 1): x =", [str(t) for t in back_substitution(U_patched, [F(2), F(1)])])
```
<!-- out:068-02 -->
```text
y = ['2', '0'] -> ZeroDivisionError: Fraction(1, 0)
y = ['2', '1'] -> ZeroDivisionError: Fraction(1, 0)
y = (2, 0): x1 + x2 = 2 and 0 = 0  -> many solutions, e.g. (2, 0), (0, 2), (5, -3)
y = (2, 1): x1 + x2 = 2 and 0 = 1  -> no solution
patched, y = (2, 1): x = ['-999999999998', '1000000000000']
```

`Fraction` refuses to divide by zero and raises `ZeroDivisionError`, which is the correct behaviour: with `y = (2, 0)` the system has infinitely many solutions, with `y = (2, 1)` it has none. Patching the zero to `10⁻¹²` makes the code return `(−999999999998, 1000000000000)` for the system that has no solution at all. The number looks like an answer. It is an artefact of the patch: change `10⁻¹²` to `10⁻⁹` and the "answer" changes by a factor of a thousand.

**Why a researcher cares.** An LU-based direct solver ends with triangular solves. A zero computed diagonal divisor prevents those solves, but does not prove that the stored matrix is singular when its entries are treated as exact numbers. Rounding during elimination can create that zero; Problem 5 gives a counterexample. Conversely, nonzero computed pivots do not guarantee accurate answers for a nearly singular matrix. LAPACK's `dgesv` documentation describes the failure as "U(i,i) is exactly zero": it refers to the computed factor U, not an exact rank certificate for A.

## Exact elimination records its row combinations

At step k, eliminate rows i>k with multiplier `l_ik=a_ik^(k)/a_kk^(k)`:

```text
row_i ← row_i − l_ik row_k.
```

The new entry in position (i,k) is exactly zero. Later steps act on lower rows whose earlier columns are already zero, so those zeros persist. Without row exchanges, the resulting upper triangular U satisfies A=LU, where L stores the multipliers with diagonal ones. The inverse row operation adds `l_ik row_k` back; collecting those inverse operations gives L.

One can verify the factorization entry by entry. For i≤j, the U entry results after i−1 earlier row updates:

```text
A_ij=Σ_(k<i) L_ik U_kj + U_ij.
```

For i>j, the multiplier results after j−1 earlier updates and division:

```text
A_ij=Σ_(k<j) L_ik U_kj + L_ij U_jj.
```

Because L has zero entries above its diagonal and U below its diagonal, these are exactly the entries of LU. This view will also let us account for rounded updates.

### Step by step: elimination by hand, with every multiplier written down

**Say it aloud.** `l_ik = a_ik/a_kk`: "ell i k equals the entry in row i, column k, divided by the pivot." `row_i ← row_i − l_ik row_k`: "row i becomes row i minus ell i k times row k." `A = LU`: "A equals L times U, where L holds the multipliers and U is the triangular matrix that elimination leaves."

**How to think about it.** Elimination has one move: subtract a multiple of one equation from another. The multiple is chosen so that one coefficient becomes zero. That choice is forced: to remove the entry `a_ik` using the pivot `a_kk`, the multiple must be `a_ik/a_kk`, because `a_ik − (a_ik/a_kk)·a_kk = 0`.

Subtracting a multiple of one equation from another does not change the solutions (lesson 024), so the final triangular system has the same solution as the original.

The second idea is bookkeeping. If you write down every multiplier, you can undo every move: add back what was subtracted. The table of multipliers is L. So `A = LU` is not a new fact about matrices; it is the sentence "A is what you get when you start from U and put back every subtraction, and L is the list of what to put back."

**By hand, every step.** Start from

```text
A = [ 2   1   1 ]
    [ 4  −6   0 ]
    [−2   9   2 ]
```

*Step 1: use row 1 to clear column 1.* The pivot is the top-left entry, 2.

1. Multiplier for row 2: `l₂₁ = 4/2 = 2`.
2. New row 2 = row 2 − 2·row 1 = `(4, −6, 0) − (4, 2, 2) = (0, −8, −2)`.
3. Multiplier for row 3: `l₃₁ = −2/2 = −1`.
4. New row 3 = row 3 − (−1)·row 1 = row 3 + row 1 = `(−2, 9, 2) + (2, 1, 1) = (0, 10, 3)`.

```text
after step 1:  [ 2   1   1 ]
               [ 0  −8  −2 ]
               [ 0  10   3 ]
```

*Step 2: use row 2 to clear column 2.* The pivot is now −8, the diagonal entry of the current matrix (not of the original A, where that entry was −6).

5. Multiplier for row 3: `l₃₂ = 10/(−8) = −5/4`.
6. New row 3 = row 3 − (−5/4)·row 2 = row 3 + (5/4)·row 2 = `(0, 10, 3) + (0, −10, −5/2) = (0, 0, 1/2)`.

```text
U = [ 2   1    1  ]        L = [ 1    0    0 ]
    [ 0  −8   −2  ]            [ 2    1    0 ]
    [ 0   0   1/2 ]            [−1  −5/4   1 ]
```

L has ones on the diagonal and each multiplier in the position of the zero it created: `l₂₁ = 2` in row 2, column 1; `l₃₁ = −1` in row 3, column 1; `l₃₂ = −5/4` in row 3, column 2.

*Check `LU = A` row by row.* Row 1 of LU is `1·(row 1 of U) = (2, 1, 1)`. Row 2 is `2·(2, 1, 1) + 1·(0, −8, −2) = (4, 2, 2) + (0, −8, −2) = (4, −6, 0)`. Row 3 is `−1·(2, 1, 1) − (5/4)·(0, −8, −2) + (0, 0, 1/2) = (−2, −1, −1) + (0, 10, 5/2) + (0, 0, 1/2) = (−2, 9, 2)`. All three rows match A.

Read row 3 of that check again: it is the entry formula of the section, `A_ij = Σ_(k<j) L_ik U_kj + …`, with numbers in it. For the entry in row 3, column 3: `L₃₁U₁₃ + L₃₂U₂₃ + U₃₃ = (−1)(1) + (−5/4)(−2) + 1/2 = −1 + 5/2 + 1/2 = 2`.

**Picture.** The three matrices of the hand calculation, with the zeros that each step creates.

![Three grids showing the matrix A, the matrix after step 1 with two zeros in column 1, and the matrix after step 2 with a third zero in column 2; the multipliers 2, −1 and −5/4 are written above the grids](../../figures/068_elimination_staircase.png)

Read it left to right. The shaded cell is the pivot of the next step. The hatched cells are zeros that have been made and will not be touched again: step 2 changes row 3 only, and it subtracts a multiple of row 2, whose first entry is already zero, so the zero in row 3, column 1 stays zero.

**In Python, line by line.** First in exact fractions, printing every multiplier and every intermediate matrix. `U[i][k] / U[k][k]` is the multiplier; the list comprehension is the row update.

<!-- run:068-03 -->
```python
from fractions import Fraction as F

def show(name, M):
    print(name)
    for row in M:
        print("   [" + "  ".join(f"{str(t):>5}" for t in row) + " ]")

A = [[F(2), F(1), F(1)], [F(4), F(-6), F(0)], [F(-2), F(9), F(2)]]
n = 3
U = [row.copy() for row in A]                                  # will become upper triangular
L = [[F(int(i == j)) for j in range(n)] for i in range(n)]     # starts as the identity
show("start", U)

for k in range(n - 1):                                         # k = 0, 1: the pivot column
    print(f"step {k + 1}: pivot = U[{k + 1}][{k + 1}] = {U[k][k]}")
    for i in range(k + 1, n):                                  # every row below the pivot row
        multiplier = U[i][k] / U[k][k]
        L[i][k] = multiplier
        print(f"   multiplier l_{i + 1}{k + 1} = {U[i][k]} / {U[k][k]} = {multiplier};"
              f"  row {i + 1} <- row {i + 1} - ({multiplier}) * row {k + 1}")
        U[i] = [U[i][j] - multiplier * U[k][j] for j in range(n)]
    show(f"after step {k + 1}", U)

show("L (the multipliers, with ones on the diagonal)", L)
product = [[sum(L[i][k] * U[k][j] for k in range(n)) for j in range(n)] for i in range(n)]
print("L U == A:", product == A)
```
<!-- out:068-03 -->
```text
start
   [    2      1      1 ]
   [    4     -6      0 ]
   [   -2      9      2 ]
step 1: pivot = U[1][1] = 2
   multiplier l_21 = 4 / 2 = 2;  row 2 <- row 2 - (2) * row 1
   multiplier l_31 = -2 / 2 = -1;  row 3 <- row 3 - (-1) * row 1
after step 1
   [    2      1      1 ]
   [    0     -8     -2 ]
   [    0     10      3 ]
step 2: pivot = U[2][2] = -8
   multiplier l_32 = 10 / -8 = -5/4;  row 3 <- row 3 - (-5/4) * row 2
after step 2
   [    2      1      1 ]
   [    0     -8     -2 ]
   [    0      0    1/2 ]
L (the multipliers, with ones on the diagonal)
   [    1      0      0 ]
   [    2      1      0 ]
   [   -1   -5/4      1 ]
L U == A: True
```

The printed multipliers and matrices are the six hand steps. The last line multiplies L by U with exact fractions and compares the result with A entry by entry.

The same algorithm in NumPy, followed by the two triangular solves. `U[i, k:] -= L[i, k] * U[k, k:]` updates the whole row from column k onward in one statement. `L[i, :i] @ y[:i]` is the dot product of the known part.

<!-- run:068-04 -->
```python
import numpy as np

A = np.array([[2.0, 1.0, 1.0], [4.0, -6.0, 0.0], [-2.0, 9.0, 2.0]])
b = np.array([3.0, 16.0, -14.0])
n = len(b)

U = A.copy()                               # float64 copy; A itself is not changed
L = np.eye(n)
for k in range(n - 1):
    for i in range(k + 1, n):
        L[i, k] = U[i, k] / U[k, k]        # the multiplier
        U[i, k:] -= L[i, k] * U[k, k:]     # row i <- row i - multiplier * row k (columns k onward)
print("L =")
print(L)
print("U =")
print(U)
print("largest |L U - A|:", np.max(np.abs(L @ U - A)))

y = np.zeros(n)
for i in range(n):                         # forward substitution (L has ones on its diagonal)
    y[i] = b[i] - L[i, :i] @ y[:i]
x = np.zeros(n)
for i in range(n - 1, -1, -1):             # back substitution
    x[i] = (y[i] - U[i, i + 1:] @ x[i + 1:]) / U[i, i]
print("y =", y)
print("x =", x)
print("np.linalg.solve:", np.linalg.solve(A, b))
```
<!-- out:068-04 -->
```text
L =
[[ 1.    0.    0.  ]
 [ 2.    1.    0.  ]
 [-1.   -1.25  1.  ]]
U =
[[ 2.   1.   1. ]
 [ 0.  -8.  -2. ]
 [ 0.   0.   0.5]]
largest |L U - A|: 0.0
y = [ 3.  10.   1.5]
x = [ 1. -2.  3.]
np.linalg.solve: [ 1. -2.  3.]
```

`largest |L U - A|: 0.0` says that for this matrix every float operation happened to be exact (all the numbers are small multiples of powers of two). `np.linalg.solve` returns the same solution. The numpy.org page for [`numpy.linalg.solve`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.solve.html) (NumPy v2.5 Manual) says: "The solutions are computed using LAPACK routine `_gesv`." That routine performs the elimination of this section with the row exchanges of the next one.

**Common mistake.** Dividing the wrong way round, or using an entry of the original A as the pivot after it has changed. In step 2 the pivot is −8, the current entry, and the multiplier is `10/(−8)`. Using the original entries `9/(−6) = −3/2` gives new row 3 = `(0, 10, 3) + (3/2)(0, −8, −2) = (0, −2, 0)`: the entry that should have become zero is −2. If a multiplier does not produce an exact zero in exact arithmetic, the multiplier is wrong.

## Partial pivoting changes equation order, not variables

Before step k, choose an index p in k,...,n maximizing the magnitude of the active column-k entry. Exchange current rows k and p. If ties occur, our implementation chooses the first available row. This is **partial** pivoting because the search is within one column; it is not a search of every remaining entry and it does not reorder variables.

A row permutation P acts by `(Pb)_i=b_(perm_i)`, using a recorded row-order list perm. The same P must act on A and b. A column permutation would instead change the variable order and need different bookkeeping. Here all variable indices stay fixed.

The final factorization is PA=LU, and solving Ax=b becomes

```text
Ly=Pb,     Ux=y.
```

There is no need to form an inverse or explicitly allocate the permutation matrix: use the row-order list to apply P to b. In exact arithmetic this solves the original equations because multiplying by P⁻¹ restores their order.

If the entire active pivot column is zero, partial pivoting cannot supply a nonzero divisor. For a square nonsingular exact matrix that cannot happen: elimination and row exchanges are invertible operations, while a zero active column in the block triangular matrix makes that transformed matrix singular. Thus exact partial pivoting completes for nonsingular A. A **computed** zero pivot can instead reflect singular stored input, underflow, or arithmetic loss; it is a numerical failure report with a stated contract, not automatic knowledge of an intended unrounded matrix's rank.

### Step by step: what a row exchange is, and how it is stored

**Say it aloud.** `PA = LU`: "P A equals L U: the rows of A, taken in the order P says, factor into L times U." `(Pb)_i = b_(perm_i)`: "entry i of P b is entry perm-i of b", where `perm` is a list of row numbers. `Ly = Pb, Ux = y`: "solve L y equals P b, then U x equals y."

**How to think about it.** The order in which equations are written on the page carries no information. "x₁ + x₂ = 2 and 3x₁ − x₂ = 5" is the same system as "3x₁ − x₂ = 5 and x₁ + x₂ = 2". Elimination, however, uses the equations in the order given: the first equation's first coefficient is the first pivot. Partial pivoting is permission to reorder the equations as you go, so that the divisor at each step is the largest one available in the current column.

Two things must not be confused:

- **Reordering equations (rows).** The unknowns keep their names and their positions. The right-hand side must be reordered the same way, because each equation carries its own right-hand side with it.
- **Reordering unknowns (columns).** This renames the variables. Partial pivoting never does it.

The permutation is stored as a list. `perm = [1, 2, 0]` (counting from zero) means "the new first row is old row 1, the new second row is old row 2, the new third row is old row 0". The matrix P is the same information written as a matrix: row i of P has a single 1, in column `perm[i]`.

"Partial" is a statement about where the search looks: down one column, from the diagonal to the bottom. It does not look at the other columns.

**By hand, every step.** Take `perm = [1, 2, 0]`. Build P: row 0 has its 1 in column 1, row 1 in column 2, row 2 in column 0.

```text
P = [ 0  1  0 ]
    [ 0  0  1 ]
    [ 1  0  0 ]
```

Multiply `P` by `b = (3, 16, −14)`. Row 0 of P picks out entry 1 of b: 16. Row 1 picks entry 2: −14. Row 2 picks entry 0: 3. So `Pb = (16, −14, 3)`, which is `(b[1], b[2], b[0])`.

Multiply P by A: each row of P picks out one whole row of A. `PA` has rows `(4, −6, 0)`, `(−2, 9, 2)`, `(2, 1, 1)`: old rows 1, 2, 0.

The solution does not move. `x = (1, −2, 3)` satisfies the reordered equations: `4·1 − 6·(−2) = 16`, `−2 + 9·(−2) + 2·3 = −14`, `2 − 2 + 3 = 3`. Same three equations, same x, different order.

**In Python, line by line.** `A[perm]` with a list inside the brackets selects rows in the listed order (lesson 064 calls this integer-array indexing). It gives the same result as `P @ A` without building P.

<!-- run:068-05 -->
```python
import numpy as np

A = np.array([[2, 1, 1], [4, -6, 0], [-2, 9, 2]])
b = np.array([3, 16, -14])
perm = [1, 2, 0]                 # new row 0 is old row 1, new row 1 is old row 2, new row 2 is old row 0

P = np.zeros((3, 3), dtype=int)
for new_row, old_row in enumerate(perm):
    P[new_row, old_row] = 1
print("P =")
print(P)
print("P @ A =")
print(P @ A)
print("A[perm] gives the same rows:", np.array_equal(P @ A, A[perm]))
print("P @ b =", P @ b, "  b[perm] =", b[perm])
print("P.T @ P =")
print(P.T @ P)

x = np.array([1, -2, 3])
print("A @ x      =", A @ x, "  equals b:", np.array_equal(A @ x, b))
print("(P A) @ x  =", (P @ A) @ x, "  equals P b:", np.array_equal((P @ A) @ x, P @ b))

# A column permutation is a different thing: it reorders the unknowns.
print("A[:, perm] @ x =", A[:, perm] @ x, "  (not b)")
print("A[:, perm] @ x[perm] =", A[:, perm] @ x[perm], "  (b again: the unknowns were reordered too)")
```
<!-- out:068-05 -->
```text
P =
[[0 1 0]
 [0 0 1]
 [1 0 0]]
P @ A =
[[ 4 -6  0]
 [-2  9  2]
 [ 2  1  1]]
A[perm] gives the same rows: True
P @ b = [ 16 -14   3]   b[perm] = [ 16 -14   3]
P.T @ P =
[[1 0 0]
 [0 1 0]
 [0 0 1]]
A @ x      = [  3  16 -14]   equals b: True
(P A) @ x  = [ 16 -14   3]   equals P b: True
A[:, perm] @ x = [ 5  6 -1]   (not b)
A[:, perm] @ x[perm] = [  3  16 -14]   (b again: the unknowns were reordered too)
```

The first block of output is P, then `P @ A`, then the confirmation that `A[perm]` is the same thing. `P.T @ P` is the identity: the transpose of a permutation matrix undoes it, which is why "multiplying by P⁻¹ restores their order" in the section is the same as multiplying by `Pᵀ`. The last two lines show the column case: `A[:, perm] @ x` is not b, because reordering columns without reordering the unknowns pairs each coefficient with the wrong unknown.

**Common mistake.** Applying the row order to A and forgetting to apply it to b. The factorization is then of `PA`, the right-hand side is still b, and the triangular solves return the solution of a different system, with no error message. A worked find-and-repair version is Problem 3 in "More practice".

## Earlier L prefixes must move with later row exchanges

Swapping rows of U while forgetting earlier multipliers in L is a subtle factorization error. The invariant before step k is

```text
P_k A = L_k U_k,
```

where U_k contains the current upper and active blocks, and L_k has stored multipliers in columns before k and an identity in its unprocessed lower-right block. In block form, with an already processed leading block of size k−1,

```text
L_k = [L₁₁  0],     U_k = [U₁₁ U₁₂].
      [L₂₁  I]           [ 0   B  ]
```

Let S swap two active rows, leaving the leading block fixed. The new row order is `P_new=S P_k`, and the current matrix becomes `U_new=S U_k`. To retain the invariant define `L_new=S L_k Sᵀ`; then

```text
L_new U_new = S L_k Sᵀ S U_k = S L_k U_k = S P_k A.
```

The conjugation leaves L₁₁ and the active identity unchanged and swaps rows of L₂₁. Therefore only the already stored columns 1,...,k−1 of the two active L rows are exchanged. Swapping all of L's rows would move diagonal ones into incorrect places. Swapping none would lose the history of earlier row combinations.

After eliminating the current active column, the new multipliers enter column k of L. Induction gives the final PA=LU. This is an ownership invariant: each stored multiplier belongs to the equation row that produced it, and that history follows subsequent equation reordering.

### Step by step: why a late row exchange moves part of L

**Say it aloud.** `P_k A = L_k U_k`: "at the start of step k, the reordered A equals the current L times the current U." `L_new = S L_k Sᵀ`: "the new L is S times L times S transpose: swap two rows of L, and swap the same two columns."

The block display above uses **one-based** indices. Before step k, rows and columns `1 … k−1` are processed; `k … n` are active. Each block takes the following rows and columns of its own current matrix:

| Block | Rows | Columns | Shape |
| --- | --- | --- | --- |
| `L₁₁`, `U₁₁` | `1 … k−1` | `1 … k−1` | `(k−1)` by `(k−1)` |
| `L₂₁` | `k … n` | `1 … k−1` | `(n−k+1)` by `(k−1)` |
| `U₁₂` | `1 … k−1` | `k … n` | `(k−1)` by `(n−k+1)` |
| `B` and the active `I` | `k … n` | `k … n` | `(n−k+1)` by `(n−k+1)` |

For `n = 3`, `k = 2`, the leading blocks are 1-by-1, `L₂₁` is 2-by-1, `U₁₂` is 1-by-2, and B is 2-by-2. At k = 1 the processed blocks are empty. The next paragraph switches to Python's zero-based k; its earlier columns are therefore `0 … k−1`.

**How to think about it.** Each stored multiplier is a note attached to an equation: "from this equation, 1/2 of the first pivot row was subtracted." When two equations later change places, their notes must go with them. If the notes stay behind, L describes a history that belongs to the other equation.

Which entries of L are "notes already written"? Only the columns before the current one. At the start of step k (counting from zero), columns `0 … k−1` of L hold multipliers, and the rest of L is still the identity. So a swap of rows k and p at step k exchanges entries `L[k][0 … k−1]` with `L[p][0 … k−1]` and nothing else. The diagonal ones are not notes; they stay.

The formula `S L Sᵀ` says the same thing in matrix language. `S L` swaps two rows of L, which moves the notes but also moves the two diagonal ones off the diagonal. Multiplying by `Sᵀ` on the right swaps the same two columns, which puts those ones back on the diagonal and touches nothing in the earlier columns (the two swapped columns are k and p, both at or beyond the current column).

**By hand, every step.** In the running example, the first step exchanges rows 0 and 1 and produces multipliers `1/2` (for the equation that started as row 0) and `−1/2` (for the equation that started as row 2):

```text
L = [  1    0   0 ]      current matrix = [ 4  −6   0 ]
    [ 1/2   1   0 ]                       [ 0   4   1 ]
    [−1/2   0   1 ]                       [ 0   6   2 ]
```

At the second step the largest entry in the active column `(4, 6)` is 6, in row 2. Exchange rows 1 and 2 of the current matrix. The notes in column 0 of L for those two rows are `1/2` and `−1/2`; exchange them:

```text
L = [  1    0   0 ]      current matrix = [ 4  −6   0 ]
    [−1/2   1   0 ]                       [ 0   6   2 ]
    [ 1/2   0   1 ]                       [ 0   4   1 ]
```

Check the invariant by multiplying L by the current matrix. Row 1: `−(1/2)(4, −6, 0) + (0, 6, 2) = (−2, 9, 2)`, which is the original third row of A. Row 2: `(1/2)(4, −6, 0) + (0, 4, 1) = (2, 1, 1)`, the original first row. The row order is now (old 1, old 2, old 0), and `L × current = PA` holds.

Without the exchange of notes, row 1 would be `(1/2)(4, −6, 0) + (0, 6, 2) = (2, 3, 2)`, which is not a row of A at all.

**By hand, every step.** The row swap preserves the invariant. Why does the next elimination preserve it too? Return to **one-based** k. Call the matrices just after the swap `L_s`, `U_s`, and `P_s`, so `P_s A = L_s U_s`.

1. Let m be the n-vector whose entries through k are zero and whose entry i below k is the multiplier `m_i = (U_s)_ik/(U_s)_kk`. Let `e_k` have a 1 in position k and zeros elsewhere. The pivot must be nonzero for this division.
2. Define `E = I − m e_kᵀ`. Multiplying `E U_s` subtracts `m_i` times row k from row i. This is precisely the elimination, so set `U_next = E U_s`.
3. Since `e_kᵀm = m_k = 0`, the product `(m e_kᵀ)(m e_kᵀ)` is zero. Multiply the brackets to check `(I − m e_kᵀ)(I + m e_kᵀ) = I`. Thus `E⁻¹ = I + m e_kᵀ`.
4. Set `L_next = L_s E⁻¹`. Its product with the new U is `L_s E⁻¹ E U_s = L_s U_s = P_s A`. That proves the invariant after elimination.
5. Because `L_s` has an identity in its active block and m is zero in its processed coordinates, `L_s m = m`. Hence `L_next = L_s + m e_kᵀ`: only column k gains the multipliers. Earlier columns and diagonal ones stay in place.

For the matrices just displayed after the late swap, k = 2 and `m = (0, 0, 2/3)`. The new U row 3 is `(0, 4, 1) − (2/3)(0, 6, 2) = (0, 0, −1/3)`; the new L row 3 is `(1/2, 2/3, 1)`. Multiplying the completed L and U returns the same reordered A, as the exact program below checks. At the final column m is zero, so no further elimination is needed.

**In Python, line by line.** The function's second argument selects the rule: `"prefix"` (correct), `"none"` (leave L alone) or `"whole"` (swap entire rows of L).

<!-- run:068-06 -->
```python
from fractions import Fraction as F

def lu(A, prefix_rule):
    """Elimination with partial pivoting. prefix_rule: 'prefix' (correct), 'none', or 'whole'."""
    n = len(A)
    U = [row.copy() for row in A]
    L = [[F(int(i == j)) for j in range(n)] for i in range(n)]
    perm = list(range(n))
    for k in range(n):
        p = max(range(k, n), key=lambda i: abs(U[i][k]))       # first row with the largest |entry|
        if p != k:
            U[k], U[p] = U[p], U[k]
            perm[k], perm[p] = perm[p], perm[k]
            if prefix_rule == "prefix":
                for j in range(k):                             # only the columns already filled
                    L[k][j], L[p][j] = L[p][j], L[k][j]
            elif prefix_rule == "whole":
                L[k], L[p] = L[p], L[k]                        # wrong: moves the diagonal ones too
        for i in range(k + 1, n):
            L[i][k] = U[i][k] / U[k][k]
            U[i] = [U[i][j] - L[i][k] * U[k][j] for j in range(n)]
    return perm, L, U

A = [[F(2), F(1), F(1)], [F(4), F(-6), F(0)], [F(-2), F(9), F(2)]]
for rule in ["prefix", "none", "whole"]:
    perm, L, U = lu(A, rule)
    LU = [[sum(L[i][k] * U[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    PA = [A[i] for i in perm]
    print(f"rule = {rule}")
    print("   L  =", [[str(t) for t in row] for row in L])
    print("   LU =", [[str(t) for t in row] for row in LU])
    print("   PA =", [[str(t) for t in row] for row in PA], "  PA == LU:", PA == LU)
```
<!-- out:068-06 -->
```text
rule = prefix
   L  = [['1', '0', '0'], ['-1/2', '1', '0'], ['1/2', '2/3', '1']]
   LU = [['4', '-6', '0'], ['-2', '9', '2'], ['2', '1', '1']]
   PA = [['4', '-6', '0'], ['-2', '9', '2'], ['2', '1', '1']]   PA == LU: True
rule = none
   L  = [['1', '0', '0'], ['1/2', '1', '0'], ['-1/2', '2/3', '1']]
   LU = [['4', '-6', '0'], ['2', '3', '2'], ['-2', '7', '1']]
   PA = [['4', '-6', '0'], ['-2', '9', '2'], ['2', '1', '1']]   PA == LU: False
rule = whole
   L  = [['0', '1', '0'], ['-1/2', '0', '1'], ['1/2', '2/3', '0']]
   LU = [['0', '6', '2'], ['-2', '3', '-1/3'], ['2', '1', '4/3']]
   PA = [['4', '-6', '0'], ['-2', '9', '2'], ['2', '1', '1']]   PA == LU: False
```

Only `rule = prefix` gives `PA == LU: True`. With `none`, row 2 of the product is `(2, 3, 2)`, the wrong row computed by hand above. With `whole`, L is no longer lower triangular: its first row is `(0, 1, 0)`.

**Common mistake.** Testing a factorization only by "the code ran and the triangular solves returned numbers". Both wrong rules run without any exception. The test that catches them is the product: multiply L by U and compare with the rows of A in the recorded order.

**Why a researcher cares.** LAPACK-style routines return the multipliers and U packed into one array, plus a pivot list, and leave it to the caller to interpret them. If you ever unpack such an output by hand (for a custom solver, or to inspect a Hessian, the matrix of a loss's second partial derivatives), this invariant is what tells you whether your unpacking is right.

## Worked example: a later pivot requires a prefix swap

Take

```text
A=[ 2   1  1],     b=(3,16,−14).
  [ 4  −6  0]
  [−2   9  2]
```

The first pivot is four, so exchange rows one and two. Multipliers are 1/2 for the original first row and −1/2 for the original third row. The active rows become (0,4,1) and (0,6,2). The second pivot search chooses six, requiring a second exchange. The earlier L multipliers therefore exchange positions: its second row receives −1/2 and its third row receives 1/2. The new second-column multiplier is 4/6=2/3, leaving the final pivot `1−(2/3)·2=−1/3`.

The final row order is original rows (2,3,1), and

```text
L=[  1    0   0],     U=[4 −6    0].
  [−1/2   1   0]       [0  6    2]
  [ 1/2  2/3  1]       [0  0  −1/3]
```

Multiply LU row by row: row one is (4,−6,0); row two is `−(1/2)U_row1+U_row2=(−2,9,2)`; row three is `(1/2)U_row1+(2/3)U_row2+U_row3=(2,1,1)`. These match PA exactly.

Now Pb=(16,−14,3). Forward substitution gives y=(16,−6,−1). Back substitution gives x₃=3, x₂=−2, x₁=1. Direct substitution into the original A produces b, independently checking the permutation direction and both triangular solves.

### Step by step: the whole worked example, every entry

**Say it aloud.** "The row order is two, three, one" means: the first row of `PA` is the second row of A, the second row of `PA` is the third row of A, the third row of `PA` is the first row of A. In zero-based Python that list is `[1, 2, 0]`.

**How to think about it.** The example has three stages, and it helps to predict each before computing it. Stage one: look down column 1 of A, `(2, 4, −2)`. The largest magnitude is 4, so the second equation goes first. Stage two: after clearing column 1, look down what is left of column 2. Stage three: solve two triangular systems with the reordered right-hand side.

**By hand, every step.**

*Step 1.* Column 1 is `(2, 4, −2)`; magnitudes 2, 4, 2; the largest is in row 2. Exchange rows 1 and 2:

```text
[ 4  −6   0 ]    <- old row 2
[ 2   1   1 ]    <- old row 1
[−2   9   2 ]    <- old row 3
```

Multipliers: `2/4 = 1/2` and `−2/4 = −1/2`. Both have magnitude at most 1, as partial pivoting guarantees.

- New row 2 = `(2, 1, 1) − (1/2)(4, −6, 0) = (2, 1, 1) − (2, −3, 0) = (0, 4, 1)`.
- New row 3 = `(−2, 9, 2) − (−1/2)(4, −6, 0) = (−2, 9, 2) + (2, −3, 0) = (0, 6, 2)`.

*Step 2.* The active column is `(4, 6)`; the largest is 6, in row 3. Exchange rows 2 and 3, and exchange the stored multipliers `1/2` and `−1/2` with them (previous section). Multiplier: `4/6 = 2/3`.

- New row 3 = `(0, 4, 1) − (2/3)(0, 6, 2) = (0, 4, 1) − (0, 4, 4/3) = (0, 0, −1/3)`.

```text
L = [  1    0   0 ]      U = [ 4  −6    0  ]      row order: old rows 2, 3, 1
    [−1/2   1   0 ]          [ 0   6    2  ]
    [ 1/2  2/3  1 ]          [ 0   0  −1/3 ]
```

*Solve.* `Pb` takes b in the row order: `(16, −14, 3)`.

Forward substitution, `Ly = Pb`:
1. `y₁ = 16`.
2. `y₂ = −14 − (−1/2)(16) = −14 + 8 = −6`.
3. `y₃ = 3 − (1/2)(16) − (2/3)(−6) = 3 − 8 + 4 = −1`.

Back substitution, `Ux = y`:
1. `x₃ = (−1)/(−1/3) = 3`.
2. `x₂ = (−6 − 2·3)/6 = −12/6 = −2`.
3. `x₁ = (16 − (−6)(−2) − 0·3)/4 = (16 − 12)/4 = 1`.

`x = (1, −2, 3)`: the same solution as elimination without row exchanges gave earlier. The factors are different (`U` had diagonal `2, −8, 1/2` before and has `4, 6, −1/3` now); the solution of a nonsingular system does not depend on the route.

A check on the two diagonals: the product of the pivots is `2·(−8)·(1/2) = −8` without exchanges and `4·6·(−1/3) = −8` with them. Lesson 026 gave the rules behind this: adding a multiple of one row to another leaves the determinant unchanged, swapping two rows changes its sign, and the determinant of a triangular matrix is the product of its diagonal. Here two exchanges were made, so the sign changed twice, and both routes give `det A = −8`.

**In Python, line by line.** This is the lesson's program from the section "Python: exact pivot bookkeeping", with a print after each step so that the three stages above can be compared with it. The indices in the printout are zero-based.

<!-- run:068-07 -->
```python
from fractions import Fraction as F

def show(name, M):
    print("   " + name + " = " + str([[str(t) for t in row] for row in M]))

a = [[F(x) for x in row] for row in [[2, 1, 1], [4, -6, 0], [-2, 9, 2]]]
b = [F(3), F(16), F(-14)]
n = len(a)
u = [row.copy() for row in a]
l = [[F(int(i == j)) for j in range(n)] for i in range(n)]
perm = list(range(n))
for k in range(n):
    column = [str(u[i][k]) for i in range(k, n)]
    pivot = max(range(k, n), key=lambda i: abs(u[i][k]))
    print(f"k = {k}: active column {column}, largest magnitude in row index {pivot}")
    if pivot != k:
        u[k], u[pivot] = u[pivot], u[k]
        perm[k], perm[pivot] = perm[pivot], perm[k]
        for j in range(k):
            l[k][j], l[pivot][j] = l[pivot][j], l[k][j]
        print(f"   swapped rows {k} and {pivot}; perm = {perm}; swapped {k} earlier L entries")
    for i in range(k + 1, n):
        l[i][k] = u[i][k] / u[k][k]
        for j in range(k + 1, n):
            u[i][j] -= l[i][k] * u[k][j]
        u[i][k] = F(0)
    show("u", u)
    show("l", l)

y = [F(0)] * n
x = [F(0)] * n
for i in range(n):
    y[i] = b[perm[i]] - sum(l[i][j] * y[j] for j in range(i))
for i in range(n - 1, -1, -1):
    x[i] = (y[i] - sum(u[i][j] * x[j] for j in range(i + 1, n))) / u[i][i]
print("P b =", [str(b[i]) for i in perm])
print("y   =", [str(t) for t in y])
print("x   =", [str(t) for t in x])
```
<!-- out:068-07 -->
```text
k = 0: active column ['2', '4', '-2'], largest magnitude in row index 1
   swapped rows 0 and 1; perm = [1, 0, 2]; swapped 0 earlier L entries
   u = [['4', '-6', '0'], ['0', '4', '1'], ['0', '6', '2']]
   l = [['1', '0', '0'], ['1/2', '1', '0'], ['-1/2', '0', '1']]
k = 1: active column ['4', '6'], largest magnitude in row index 2
   swapped rows 1 and 2; perm = [1, 2, 0]; swapped 1 earlier L entries
   u = [['4', '-6', '0'], ['0', '6', '2'], ['0', '0', '-1/3']]
   l = [['1', '0', '0'], ['-1/2', '1', '0'], ['1/2', '2/3', '1']]
k = 2: active column ['-1/3'], largest magnitude in row index 2
   u = [['4', '-6', '0'], ['0', '6', '2'], ['0', '0', '-1/3']]
   l = [['1', '0', '0'], ['-1/2', '1', '0'], ['1/2', '2/3', '1']]
P b = ['16', '-14', '3']
y   = ['16', '-6', '-1']
x   = ['1', '-2', '3']
```

At `k = 0` the active column is `['2', '4', '-2']` and the pivot is in row index 1. At `k = 1` the active column is `['4', '6']`, the pivot is in row index 2, and "swapped 1 earlier L entries" is the prefix exchange: compare `l` after `k = 0` (first column `1, 1/2, −1/2`) with `l` after `k = 1` (first column `1, −1/2, 1/2`).

**Common mistake.** Reading "row order (2, 3, 1)" as "old row 1 went to position 2, old row 2 went to position 3". It is the other direction: position 1 holds old row 2. The two readings are inverse permutations of each other, and for a three-cycle like this one they differ. Problem 3 shows what the wrong reading does to the solution.

## Why selecting a large active pivot helps

In exact partial pivoting, `|a_ik^(k)|≤|a_kk^(k)|` for every i>k. Therefore `|l_ik|≤1`. This bounds one local source of amplification: a row update will not multiply the pivot row by a huge coefficient just because a much larger divisor was available in another row of that column.

Without pivoting, consider `A_δ=[[δ,1],[1,1]]`, 0<δ<1, and intended x=(1,1). The first multiplier is 1/δ, and the second U diagonal is `1−1/δ`, whose magnitude can be huge. Partial pivoting exchanges the rows, making the first multiplier δ instead; the final pivot becomes 1−δ. For small δ the pivoted intermediate entries stay of order one.

This matrix is not necessarily ill-conditioned just because its first entry is tiny: as δ→0 it approaches the invertible matrix `[[0,1],[1,1]]`. A tiny multiple of the identity similarly has tiny pivots but condition number one. An absolute pivot threshold without an input scale can confuse small magnitude with dependence.

Pivoting cannot eliminate all growth and cannot change the conditioning of the specified original problem merely by changing its row order. In the infinity norm, row permutation preserves both `‖A‖∞` and `‖A⁻¹‖∞`, the latter because its inverse is A⁻¹Pᵀ and permuting columns preserves each absolute row sum. Hence κ∞ is unchanged.

### Step by step: the tiny pivot, failing for real and then repaired

**Say it aloud.** `|l_ik| ≤ 1`: "the magnitude of every multiplier is at most one." `A_δ = [[δ, 1], [1, 1]]`: "A delta, the two-by-two matrix with delta in the top-left corner and ones elsewhere." `κ∞`: "kappa infinity, the condition number in the infinity norm."

**How to think about it.** Write the system out as two equations in two unknowns:

```text
equation 1:   δ·x₁ + x₂ = 1 + δ
equation 2:     x₁ + x₂ = 2
```

Its solution is `x₁ = 1, x₂ = 1` (substitute: `δ + 1 = 1 + δ` and `1 + 1 = 2`).

When δ is tiny, equation 1 says almost nothing about `x₁`: it reads "x₂ is about 1, give or take δ times x₁". Equation 2 is the one that connects `x₁` to `x₂`. Elimination without row exchanges uses equation 1 as the pivot equation, that is, it uses the equation that knows least about `x₁` to remove `x₁` from the other one. To do so it must multiply equation 1 by `1/δ`, a huge number. Equation 2's own coefficients, which are of size 1, are then added to numbers of size `1/δ`, and floating point keeps only about 16 significant digits of the sum. The information that was in equation 2 is rounded away.

Partial pivoting uses equation 2 as the pivot equation. The multiplier is δ, a tiny number. No large intermediate is created in this example. The small terms still round away, but the solution error stays tiny.

The matrix itself is harmless: its condition number is about 4 (computed below). So this is not a hard problem that every method would get wrong. It is an ordinary problem and one bad order of operations.

**Picture.** The two equations as lines in the plane.

![Two lines in the plane: a nearly horizontal line for equation 1 and a diagonal line for equation 2, crossing at the point (1, 1); a red square at (0, 1) marks the answer computed without pivoting](../../figures/068_two_lines.png)

**Moving picture.** [A tiny pivot and a row exchange](../../viz/pages/068_tiny_pivot_and_row_exchange.html) The system δ x₁ + x₂ = 1 + δ, x₁ + x₂ = 2 has exact solution (1, 1). A toy decimal calculation shows the multiplier, disappearing digits and coefficient growth before and after a row exchange. Open the file in a browser (double-click it; it needs no server and no internet). It has 7 steps with a line to say aloud at each, sliders for significant digits, pivot size and operation, and a row-exchange switch, 2 questions to answer before you look, and a Python program that prints the same numbers. First calculate the exact multiplier and U₂₂ for δ = 1/1000 in both row orders.

The solution is the crossing point (green circle). Equation 1 is the nearly flat line: moving along it changes `x₁` a lot and the equation's value hardly at all. The red square is the answer that elimination without pivoting returns when δ is tiny. It lies on equation 1's line to within δ, and it misses equation 2 by a full unit. (The picture uses δ = 0.05 so that the slope is visible; the failure appears when δ is below about `10⁻¹⁶`.)

**By hand, every step.** First in exact arithmetic with `δ = 1/1000`, so that the fractions stay readable.

*Without pivoting.* Pivot `δ = 1/1000`. Multiplier `l₂₁ = 1/δ = 1000`. New second row: `(1, 1) − 1000·(1/1000, 1) = (0, 1 − 1000) = (0, −999)`. So `U = [[1/1000, 1], [0, −999]]`: the largest entry grew from 1 to 999.

*With partial pivoting.* Compare `|δ| = 1/1000` with `|1| = 1`: exchange the rows. Pivot 1. Multiplier `l₂₁ = δ/1 = 1/1000`. New second row: `(1/1000, 1) − (1/1000)(1, 1) = (0, 999/1000)`. So `U = [[1, 1], [0, 999/1000]]`: nothing is larger than 1.

*Condition number.* `det A = δ·1 − 1·1 = −999/1000`. `A⁻¹ = (1/det)·[[1, −1], [−1, δ]] = (1000/999)·[[−1, 1], [1, −1/1000]]`. Largest absolute row sum of A: `1 + 1 = 2`. Largest absolute row sum of `A⁻¹`: `(1000/999)(1 + 1) = 2000/999`. So `κ∞ = 2 · 2000/999 = 4000/999 ≈ 4.004`.

<!-- run:068-08 -->
```python
from fractions import Fraction as F

# Exercise 4 of the lesson, in exact arithmetic, for one concrete delta.
delta = F(1, 1000)
A = [[delta, F(1)], [F(1), F(1)]]

# No pivoting: the pivot is delta.
m = A[1][0] / A[0][0]
U = [A[0], [F(0), A[1][1] - m * A[0][1]]]
print("no pivoting:  multiplier =", m, "  U =", [[str(t) for t in row] for row in U])
print("              largest |U| entry =", max(abs(t) for row in U for t in row))

# Partial pivoting: swap the rows first, so the pivot is 1.
B = [A[1], A[0]]
m = B[1][0] / B[0][0]
U = [B[0], [F(0), B[1][1] - m * B[0][1]]]
print("pivoting:     multiplier =", m, "  U =", [[str(t) for t in row] for row in U])
print("              largest |U| entry =", max(abs(t) for row in U for t in row))

# The matrix is not badly conditioned.
det = A[0][0] * A[1][1] - A[0][1] * A[1][0]
inverse = [[A[1][1] / det, -A[0][1] / det], [-A[1][0] / det, A[0][0] / det]]
norm = lambda M: max(sum(abs(t) for t in row) for row in M)
print("kappa_inf(A) =", norm(A) * norm(inverse), "=", float(norm(A) * norm(inverse)))
tiny = [[delta, F(0)], [F(0), delta]]
tiny_inverse = [[1 / delta, F(0)], [F(0), 1 / delta]]
print("kappa_inf(delta * I) =", norm(tiny) * norm(tiny_inverse), "  (pivots", delta, "and", delta, ")")
```
<!-- out:068-08 -->
```text
no pivoting:  multiplier = 1000   U = [['1/1000', '1'], ['0', '-999']]
              largest |U| entry = 999
pivoting:     multiplier = 1/1000   U = [['1', '1'], ['0', '999/1000']]
              largest |U| entry = 1
kappa_inf(A) = 4000/999 = 4.004004004004004
kappa_inf(delta * I) = 1   (pivots 1/1000 and 1/1000 )
```

The last line is the section's other warning: `δ·I` has both pivots equal to `1/1000` and condition number exactly 1. A small absolute pivot alone does not establish near singularity. Choosing a pivot small compared with another available entry in its active column can create a large multiplier. That comparison controls the elimination step; it does not measure conditioning. For example, `[[1, 1], [1, 1 + ε]]`, with `0 < ε < 1`, has pivots `1, ε` under the first-row tie rule. Each is a largest available magnitude in its active column. Yet its inverse is `(1/ε)[[1 + ε, −1], [−1, 1]]`, so `κ∞ = (2 + ε)²/ε`, which grows without bound as ε shrinks.

Now in floating point, with `δ = 10⁻²⁰`, tracing each operation by hand. Recall from lesson 063 that float64 keeps about 16 significant decimal digits, so `10²⁰ + 1` and `10²⁰ − 1` and `10²⁰ − 2` are all stored as `10²⁰`.

1. The right-hand side `1 + δ = 1 + 10⁻²⁰` is stored as `1.0`. (The stored problem therefore differs slightly from the intended one. Its exact solution differs from (1, 1) by about `10⁻²⁰`, which is far below what a float can show.)
2. Multiplier: `m = 1/δ = 10²⁰`.
3. `U₂₂ = 1 − m·1 = 1 − 10²⁰`. Exact value `−99999999999999999999`. Stored value `−10²⁰`. **The "1" that came from equation 2 has been rounded away.**
4. `c₂ = 2 − m·1 = 2 − 10²⁰`. Exact value `−99999999999999999998`. Stored value `−10²⁰`. **The "2" from equation 2 has been rounded away too.**
5. `x₂ = c₂/U₂₂ = (−10²⁰)/(−10²⁰) = 1`. This happens to be right.
6. `x₁ = (b₁ − 1·x₂)/δ = (1 − 1)/10⁻²⁰ = 0/10⁻²⁰ = 0`. The true numerator is about `δ = 10⁻²⁰`, which would give `x₁ = 1`; the computed numerator is exactly 0.

Result: `(0, 1)`. After steps 3 and 4 the second equation reads `−10²⁰·x₂ = −10²⁰`. Together with the stored first equation `δx₁ + x₂ = 1`, it has the unique solution `(0, 1)`. Its coefficient determinant is `−δ·10²⁰ ≠ 0`: no equation has become redundant. Rounding damaged the transformed coefficients and right-hand side enough to change the solution. Multiplying the first equation by `−10²⁰` would retain an `x₁` coefficient `−δ·10²⁰`, close to −1; the second equation has coefficient zero there.

With the rows exchanged: `m = δ = 10⁻²⁰`; `U₂₂ = 1 − 10⁻²⁰·1`, stored as `1`; `c₂ = 1 − 10⁻²⁰·2`, stored as `1`; `x₂ = 1`; `x₁ = (2 − 1)/1 = 1`. Result `(1, 1)`. Here too something was rounded away (the terms of size `10⁻²⁰`), and it does not matter, because what was lost is tiny compared with what was kept.

**In Python, line by line.** The same trace, executed. Each print is one of the numbered steps.

<!-- run:068-10 -->
```python
from fractions import Fraction as F

delta = 1e-20
a = [[delta, 1.0], [1.0, 1.0]]
b = [1.0 + delta, 2.0]
print("stored b[0] == 1.0:", b[0] == 1.0)

print("--- no pivoting: the pivot is delta ---")
m = a[1][0] / a[0][0]
print("multiplier m = 1 / delta =", m)
product = m * a[0][1]
print("m * a12 =", product)
u22 = a[1][1] - product
print("U22 = 1 - m*a12 =", u22, "  exact value: 1 - 1e20 =", F(1) - F(m))
c2 = b[1] - m * b[0]
print("c2  = 2 - m*b1  =", c2, "  exact value: 2 - 1e20 =", F(2) - F(m))
x2 = c2 / u22
print("x2 = c2 / U22 =", x2)
numerator = b[0] - a[0][1] * x2
print("b1 - a12*x2 =", numerator, "  (the true value of 1 + delta - x2 is about delta)")
x1 = numerator / a[0][0]
print("x1 = (b1 - a12*x2) / delta =", x1)

print("--- partial pivoting: swap the equations, the pivot is 1 ---")
m = a[0][0] / a[1][0]
print("multiplier m = delta / 1 =", m)
u22 = a[0][1] - m * a[1][1]
c2 = b[0] - m * b[1]
print("U22 = 1 - delta*1 =", u22, "  c2 = b1 - delta*2 =", c2)
x2 = c2 / u22
x1 = (b[1] - a[1][1] * x2) / a[1][0]
print("x2 =", x2, "  x1 = (2 - x2) / 1 =", x1)
```
<!-- out:068-10 -->
```text
stored b[0] == 1.0: True
--- no pivoting: the pivot is delta ---
multiplier m = 1 / delta = 1e+20
m * a12 = 1e+20
U22 = 1 - m*a12 = -1e+20   exact value: 1 - 1e20 = -99999999999999999999
c2  = 2 - m*b1  = -1e+20   exact value: 2 - 1e20 = -99999999999999999998
x2 = c2 / U22 = 1.0
b1 - a12*x2 = 0.0   (the true value of 1 + delta - x2 is about delta)
x1 = (b1 - a12*x2) / delta = 0.0
--- partial pivoting: swap the equations, the pivot is 1 ---
multiplier m = delta / 1 = 1e-20
U22 = 1 - delta*1 = 1.0   c2 = b1 - delta*2 = 1.0
x2 = 1.0   x1 = (2 - x2) / 1 = 1.0
```

`U22 = 1 - m*a12 = -1e+20` beside its exact value `-99999999999999999999` is the moment of the loss. Then the table for a range of δ, with the error measured against the exact solution of the stored system. The reference uses Cramer's rule in `Fraction` arithmetic. Here is why its two numerators work. Write the equations as `p x₁ + q x₂ = e` and `r x₁ + s x₂ = f`, and assume `D = ps − qr ≠ 0`.

1. Multiply the first equation by s and the second by q, then subtract: `(ps − qr)x₁ = es − qf`.
2. Multiply the second equation by p and the first by r, then subtract: `(ps − qr)x₂ = pf − er`.
3. Divide by D: `x₁ = (es − qf)/D`, `x₂ = (pf − er)/D`. These are the two return values of `exact_solution` below. Substitution gives numerators `eD` and `fD` in the original equations, checking both results.

<!-- run:068-09 -->
```python
from fractions import Fraction as F

def solve_2x2(a, b, pivot):
    """Eliminate x1 from the second equation, then back-substitute. Floats in, floats out."""
    rows = [row.copy() for row in a]
    rhs = b.copy()
    if pivot and abs(rows[1][0]) > abs(rows[0][0]):
        rows[0], rows[1] = rows[1], rows[0]
        rhs[0], rhs[1] = rhs[1], rhs[0]
    m = rows[1][0] / rows[0][0]
    u22 = rows[1][1] - m * rows[0][1]
    c2 = rhs[1] - m * rhs[0]
    x2 = c2 / u22
    x1 = (rhs[0] - rows[0][1] * x2) / rows[0][0]
    return [x1, x2], m, u22

def exact_solution(a, b):
    """The exact solution for the STORED floats, by Cramer's rule in rational arithmetic."""
    (p, q), (r, s) = [[F(t) for t in row] for row in a]
    e, f = F(b[0]), F(b[1])
    det = p * s - q * r
    return [(e * s - q * f) / det, (p * f - e * r) / det]

print("  delta    multiplier   U22 (no pivot)    x computed without pivoting       error      x computed with pivoting          error")
for k in [4, 8, 12, 16, 20]:
    delta = 10.0 ** -k
    a = [[delta, 1.0], [1.0, 1.0]]
    b = [1.0 + delta, 2.0]
    exact = exact_solution(a, b)
    plain, m, u22 = solve_2x2(a, b, pivot=False)
    pivoted, _, _ = solve_2x2(a, b, pivot=True)
    err_plain = max(abs(F(plain[i]) - exact[i]) for i in range(2))
    err_pivot = max(abs(F(pivoted[i]) - exact[i]) for i in range(2))
    fmt = lambda v: f"[{v[0]:.12f}, {v[1]:.12f}]"
    print(f"  1e-{k:<3}   {m:9.1e}    {u22: .6e}    {fmt(plain)}  {float(err_plain):.1e}    {fmt(pivoted)}  {float(err_pivot):.1e}")
```
<!-- out:068-09 -->
```text
  delta    multiplier   U22 (no pivot)    x computed without pivoting       error      x computed with pivoting          error
  1e-4       1.0e+04    -9.999000e+03    [1.000000000000, 1.000000000000]  1.1e-13    [1.000000000000, 1.000000000000]  1.1e-17
  1e-8       1.0e+08    -1.000000e+08    [0.999999993923, 1.000000000000]  6.1e-09    [1.000000000000, 1.000000000000]  6.1e-17
  1e-12      1.0e+12    -1.000000e+12    [0.999866855977, 1.000000000000]  1.3e-04    [1.000000000000, 1.000000000000]  1.3e-16
  1e-16      1.0e+16    -1.000000e+16    [2.220446049250, 1.000000000000]  1.2e+00    [1.000000000000, 1.000000000000]  1.0e-16
  1e-20      1.0e+20    -1.000000e+20    [0.000000000000, 1.000000000000]  1.0e+00    [1.000000000000, 1.000000000000]  1.0e-20
```

Read down the "error" column for the unpivoted method: `1.1e-13`, `6.1e-09`, `1.3e-04`, `1.2`, `1.0`. The error initially grows roughly in proportion to `1/δ`, then reaches order one: at least one coordinate is badly wrong. This maximum error does not describe the accuracy of every coordinate. At `δ = 10⁻¹⁶` the unpivoted answer for `x₁` is `2.22…`, not even between 0 and 1. The pivoted method's error stays at or below about `10⁻¹⁶` in every row.

![Log-log plot of the solution error against the pivot size delta: unpivoted errors rise toward order one, while pivoted errors stay near rounding scale or below it; errors below 1e-18 appear at that plotting floor](../../figures/068_tiny_pivot.png)

The horizontal axis is δ, getting smaller to the right. The red curve (no pivoting) follows the dotted guide `u/δ`: the rounding error of one operation, `u ≈ 1.1·10⁻¹⁶`, multiplied by the multiplier `1/δ`. The blue curve (partial pivoting) stays near rounding scale or below it in these examples. For sufficiently small δ its error is far below u: the table gives `10⁻²⁰` at `δ = 10⁻²⁰`. The figure draws errors below `10⁻¹⁸` at that plotting floor, so those plotted heights are not the actual errors.

**Common mistake.** Concluding "small pivots are dangerous, so reject any pivot below `10⁻¹²`". The snippet's last line shows why that is wrong: `δ·I` has tiny pivots and is perfectly conditioned, and a fixed threshold would reject it. The opposite error also happens: Problem 7 in "More practice" multiplies equation 1 by `10²⁰`, so that its first coefficient is 1 and no longer looks small, and partial pivoting then fails in the same way as no pivoting did here. The test "largest in its column" depends on how the rows are scaled.

**Why a researcher cares.** This is the smallest complete example of a numerically unstable algorithm applied to a well-conditioned problem. The distinction matters whenever a result is wrong: the problem may be sensitive, the algorithm may amplify rounding, or both may happen. A condition number measures sensitivity; growth and backward-error checks assess the computation. Higher precision can improve a solve of the stored problem. Regularization changes the problem and needs a reason tied to the application.

## Exact growth can still be exponential

Let `M₀=max_ij |A_ij|`, assumed positive. Let M_k be the maximum magnitude after k exact elimination steps, including the remaining active matrix and already formed U rows. Define `ρ=max_(k=0,...,n−1) M_k/M₀`. This tracks elimination entries, not the right-hand side and not the stored multiplier block.

Under exact partial pivoting, an updated active entry satisfies

```text
|a_ij^(k+1)| = |a_ij^(k)−l_ik a_kj^(k)|
             ≤ |a_ij^(k)|+|l_ik| |a_kj^(k)|
             ≤ 2M_(k−1).
```

Row exchanges do not change the maximum magnitude, and earlier U rows already obey the preceding maximum bound. Thus each of at most n−1 eliminating steps at most doubles the maximum, proving `ρ≤2^(n−1)`. The indices denote each successive active state; the bound is independent of the chosen tie among largest pivots.

The bound can be attained. Define W_n to have diagonal ones, entries −1 below the diagonal, zero entries above the diagonal except for a last column of ones. For n=4,

```text
W₄=[ 1  0  0  1].
   [−1  1  0  1]
   [−1 −1  1  1]
   [−1 −1 −1  1]
```

With first-available-row tie preference, no swaps occur. All elimination multipliers are −1. The last column starts at one, then adds the preceding pivot-row last-column value at each step. Inductively U's last-column values are `1,2,4,...,2^(n−1)`. All other diagonal entries are one, and other upper entries are zero. Therefore ρ=2^(n−1), meeting the bound.

This proves that bounded multipliers do not imply uniformly small intermediate growth. It does **not** prove that every solve with W_n has large error: the shown powers, additions, and multipliers are exactly representable in binary64 for small n. Growth supplies a potential amplification factor, not a lower bound on actual rounding error. Other tie rules may yield different paths for this family.

### Step by step: the growth factor, computed entry by entry

**Say it aloud.** `ρ`: "rho, the growth factor: the largest entry that ever appears during elimination, divided by the largest entry of the original matrix." `ρ ≤ 2^(n−1)`: "rho is at most two to the power n minus one." `W_n`: "W n, the matrix that reaches that bound."

**How to think about it.** Partial pivoting bounds each multiplier by 1. That bounds one step: a new entry is `old − multiplier × pivot-row entry`, and with `|multiplier| ≤ 1` its magnitude is at most `|old| + |pivot-row entry|`, at most twice the current largest entry. So one step can double the largest entry, and no more.

Doubling once is harmless. Doubling at every one of `n − 1` steps is a factor `2^(n−1)`. The bound says this is the worst that can happen; the matrix `W_n` is built so that it does happen, in its last column.

Keep two questions apart. "Can the entries grow?" is a question about the elimination path, answered by ρ. "Is the solution sensitive to the data?" is a question about the matrix, answered by κ. `W_n` has enormous growth and a small condition number, as a later section computes.

**By hand, every step.** Eliminate `W₄`. In every column the diagonal entry is 1 and the entries below it are −1, all of magnitude 1, so the tie rule (first row wins) keeps the rows in place and every multiplier is `−1/1 = −1`. Subtracting `(−1) × pivot row` means **adding the pivot row**.

```text
start            after step 1     after step 2     after step 3
[ 1  0  0  1]    [1  0  0  1]     [1  0  0  1]     [1  0  0  1]
[−1  1  0  1]    [0  1  0  2]     [0  1  0  2]     [0  1  0  2]
[−1 −1  1  1]    [0 −1  1  2]     [0  0  1  4]     [0  0  1  4]
[−1 −1 −1  1]    [0 −1 −1  2]     [0  0 −1  4]     [0  0  0  8]
```

Step 1: add row 1 to rows 2, 3, 4. Their last entries become `1 + 1 = 2`. Step 2: add row 2 to rows 3 and 4. Their last entries become `2 + 2 = 4`. Step 3: add row 3 to row 4. Its last entry becomes `4 + 4 = 8`. The largest entry after each step is `1, 2, 4, 8`, so `ρ = 8/1 = 8 = 2³`.

For the running 3-by-3 example the largest entry of A is 9. With partial pivoting the matrices after each step have largest entries 6 and 6 (from the worked example: entries `4, −6, 0, 0, 4, 1, 0, 6, 2` and then `4, −6, 0, 0, 6, 2, 0, 0, −1/3`). So `ρ = max(9, 6, 6)/9 = 1`: no growth.

**In Python, line by line.** `growth` performs the elimination in exact fractions and records the largest magnitude after every step.

<!-- run:068-11 -->
```python
from fractions import Fraction as F

def growth(A):
    """Exact elimination with partial pivoting (first largest row). Returns (rho, list of step maxima)."""
    n = len(A)
    U = [[F(t) for t in row] for row in A]
    biggest = lambda M: max(abs(t) for row in M for t in row)
    maxima = [biggest(U)]
    for k in range(n - 1):
        p = max(range(k, n), key=lambda i: abs(U[i][k]))
        U[k], U[p] = U[p], U[k]
        for i in range(k + 1, n):
            m = U[i][k] / U[k][k]
            U[i] = [U[i][j] - m * U[k][j] for j in range(n)]
        maxima.append(biggest(U))
    return max(maxima) / maxima[0], maxima

def wilkinson(n):
    return [[1 if (i == j or j == n - 1) else (-1 if i > j else 0) for j in range(n)] for i in range(n)]

for row in wilkinson(4):
    print("   ", row)
for n in range(2, 9):
    rho, maxima = growth(wilkinson(n))
    print(f"n = {n}: largest entry after each step {[str(t) for t in maxima]}  growth = {rho}  2^(n-1) = {2 ** (n - 1)}")

rho, maxima = growth([[2, 1, 1], [4, -6, 0], [-2, 9, 2]])
print("the 3-by-3 worked example: maxima", [str(t) for t in maxima], " growth =", rho)
```
<!-- out:068-11 -->
```text
    [1, 0, 0, 1]
    [-1, 1, 0, 1]
    [-1, -1, 1, 1]
    [-1, -1, -1, 1]
n = 2: largest entry after each step ['1', '2']  growth = 2  2^(n-1) = 2
n = 3: largest entry after each step ['1', '2', '4']  growth = 4  2^(n-1) = 4
n = 4: largest entry after each step ['1', '2', '4', '8']  growth = 8  2^(n-1) = 8
n = 5: largest entry after each step ['1', '2', '4', '8', '16']  growth = 16  2^(n-1) = 16
n = 6: largest entry after each step ['1', '2', '4', '8', '16', '32']  growth = 32  2^(n-1) = 32
n = 7: largest entry after each step ['1', '2', '4', '8', '16', '32', '64']  growth = 64  2^(n-1) = 64
n = 8: largest entry after each step ['1', '2', '4', '8', '16', '32', '64', '128']  growth = 128  2^(n-1) = 128
the 3-by-3 worked example: maxima ['9', '6', '6']  growth = 1
```

Each row lists the largest entry after each step, which doubles every time, and the growth equals `2^(n−1)` for every n tried. The last line is the running example: maxima 9, 6, 6 and growth 1.

The section warns that growth "supplies a potential amplification factor, not a lower bound on actual rounding error". The next run tests what happens to `W_n` in floating point when the right-hand side is not made of small integers. It solves `W_n x = b` with `np.linalg.solve` (elimination with partial pivoting) and, for comparison, through the QR factorization of lesson 067, and reports the error against the vector used to build b.

<!-- run:068-12 -->
```python
import numpy as np

def wilkinson(n):
    W = np.eye(n) - np.tril(np.ones((n, n)), -1)      # ones on the diagonal, -1 below it
    W[:, -1] = 1.0                                     # last column all ones
    return W

rng = np.random.default_rng(0)
print("  n    2^(n-1)     kappa_2(W)   error of solve (LU)   error via QR")
for n in [10, 20, 30, 40, 50, 60]:
    W = wilkinson(n)
    x_true = rng.standard_normal(n)
    b = W @ x_true
    x_lu = np.linalg.solve(W, b)                       # LU with partial pivoting (LAPACK gesv)
    Q, R = np.linalg.qr(W)
    x_qr = np.linalg.solve(R, Q.T @ b)
    err = lambda x: np.linalg.norm(x - x_true, np.inf) / np.linalg.norm(x_true, np.inf)
    print(f"  {n:2d}   {2.0 ** (n - 1):9.2e}   {np.linalg.cond(W):8.2f}      {err(x_lu):9.2e}          {err(x_qr):9.2e}")
print("unit roundoff u =", 2.0 ** -53)
```
<!-- out:068-12 -->
```text
  n    2^(n-1)     kappa_2(W)   error of solve (LU)   error via QR
  10    5.12e+02       4.38       1.84e-14           6.81e-16
  20    5.24e+05       8.83       5.44e-13           6.69e-16
  30    5.37e+08      13.32       3.81e-09           1.25e-15
  40    5.50e+11      17.81       1.26e-05           2.12e-15
  50    5.63e+14      22.31       6.80e-03           7.51e-16
  60    5.76e+17      26.80       5.39e-01           2.78e-15
unit roundoff u = 1.1102230246251565e-16
```

The condition number of `W_n` grows slowly (26.8 at n = 60), so this is a well-conditioned problem at every size shown. Even so, the elimination solver's error grows from `1.8e-14` at n = 10 to `0.54` at n = 60, so the relative infinity-norm error is about 54%. This is a large vector error, but some coordinates remain accurate. The QR route stays near `10⁻¹⁵`. The growth factor at n = 60 is `5.8·10¹⁷`, larger than `1/u ≈ 9·10¹⁵`. So on this family, with a generic right-hand side, the potential amplification is realized. (The reference here is the vector `x_true` used to form b in floating point, so the stored b is not exactly `W x_true`; the table includes that formation error as well as solver error. An exact rational solve of the stored n = 60 system differs from `x_true` by about `2.78·10⁻¹⁶` in relative infinity norm. The LU error against that stored-system solution still rounds to `0.539`. Input formation does not explain the large error here.)

![Log-log plot of the growth factor against the matrix size n: the curve for W_n climbs to about ten to the thirty-eighth at n equal to 128, and the curve for random matrices stays below ten](../../figures/068_growth.png)

The red curve is `W_n`, on the bound `2^(n−1)`. The blue curve near the bottom is the mean growth of 20 random matrices of each size, with a band from the smallest to the largest. The vertical axis is logarithmic; the gap at n = 128 is 37 powers of ten. The investigation in "Thinking like a researcher" measures the blue curve more carefully.

**Common mistake.** Two opposite ones. First: "partial pivoting keeps multipliers below 1, so entries cannot grow." `W_n` refutes it. Second: "the worst case is `2^(n−1)`, so elimination is useless for n = 100." The measured growth of ordinary matrices is a small number. Nick Higham's note on the growth factor says of partial pivoting that the growth factor "is usually of modest size in practice". The bound is attained by a matrix built for that purpose.

**Why a researcher cares.** A worst-case bound and typical behaviour can differ by dozens of orders of magnitude, and both are true statements. Papers quote whichever suits their argument. When you read "the algorithm is stable in practice" or "unstable in the worst case", ask which of the two is being claimed and whether your matrices look like the typical case or like the constructed one.

## Norms define the scale of a perturbation

For vectors let `‖x‖∞=max_i|x_i|`. For matrices use `‖A‖∞=max_i Σ_j|A_ij|`. The triangle inequality gives `‖Ax‖∞≤‖A‖∞‖x‖∞`. This is the induced norm: for A≠0, choose a row attaining the largest absolute row sum and take x_j to be the sign of that row's entry, so `‖x‖∞=1` and that row's dot product attains the sum. For A=0 every unit vector gives output norm zero. The inequality also implies submultiplicativity `‖AB‖∞≤‖A‖∞‖B‖∞`.

An entrywise statement retains more information than a norm bound. For example, `|E|≤η|A|` requires every `|E_ij|≤η|A_ij|`; a zero A entry cannot change at all in that model. In contrast `‖E‖∞≤η‖A‖∞` permits changes to any row or zero entry, provided its total magnitude fits the global scale. Neither model is the universally correct one: the choice depends on how input uncertainty and arithmetic error are being interpreted.

### Step by step: the infinity norms, computed on one vector and one matrix

**Say it aloud.** `‖x‖∞`: "the infinity norm of x: the largest absolute value among its entries." `‖A‖∞`: "the infinity norm of A: the largest absolute row sum." `‖Ax‖∞ ≤ ‖A‖∞‖x‖∞`: "the norm of A x is at most the norm of A times the norm of x." `|E| ≤ η|A|`: "every entry of E is at most eta times the matching entry of A, in absolute value."

**How to think about it.** A norm turns a vector or a matrix into one nonnegative number that says "how big". The infinity norm of a vector asks: what is the worst single coordinate? That is the natural question for errors ("how wrong is the worst unknown?").

The matrix norm is built from the vector norm. It answers: by what factor can A enlarge a vector, at most, when sizes are measured by the worst coordinate? For the infinity norm the answer is the largest absolute row sum. The reason: coordinate i of `Ax` is `Σ_j A_ij x_j`. If every `|x_j| ≤ 1`, this sum is at most `Σ_j |A_ij|`, and it reaches that value when each `x_j` is `+1` or `−1` with the sign of `A_ij`.

The vertical bars `|A|` are a different object: not a number but a matrix of the same shape, with each entry replaced by its absolute value. An entrywise inequality `|E| ≤ η|A|` is `n²` inequalities at once.

**By hand, every step.** Take `x = (3, −7, 2)` and

```text
A = [ 1  −2   3 ]
    [−4   5   0 ]
    [ 1   1   1 ]
```

1. `‖x‖∞ = max(|3|, |−7|, |2|) = 7`.
2. Absolute row sums of A: `1 + 2 + 3 = 6`, `4 + 5 + 0 = 9`, `1 + 1 + 1 = 3`. So `‖A‖∞ = 9`.
3. `Ax`: row 1 gives `3 + 14 + 6 = 23`; row 2 gives `−12 − 35 + 0 = −47`; row 3 gives `3 − 7 + 2 = −2`. So `‖Ax‖∞ = 47`.
4. The inequality: `47 ≤ 9 · 7 = 63`. It holds, with room to spare.
5. The vector that leaves no room: take the signs of row 2, the row with the largest sum. Row 2 is `(−4, 5, 0)`, so `s = (−1, +1, +1)` (the sign chosen for a zero entry does not matter). Then row 2 of `As` is `4 + 5 + 0 = 9`, and `‖s‖∞ = 1`. So `‖As‖∞ = 9 = ‖A‖∞ · 1`: the bound is reached.

**In Python, line by line.** In NumPy the infinity norm is requested with `np.inf` as the second argument. The numpy.org page for [`numpy.linalg.norm`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html) lists, for `ord = inf`, "max(sum(abs(x), axis=1))" for matrices and "max(abs(x))" for vectors.

<!-- run:068-13 -->
```python
from fractions import Fraction as F
import numpy as np

x = [F(3), F(-7), F(2)]
A = [[F(1), F(-2), F(3)], [F(-4), F(5), F(0)], [F(1), F(1), F(1)]]

norm_x = max(abs(t) for t in x)
row_sums = [sum(abs(t) for t in row) for row in A]
norm_A = max(row_sums)
Ax = [sum(row[j] * x[j] for j in range(3)) for row in A]
print("||x||_inf =", norm_x)
print("absolute row sums of A:", [str(t) for t in row_sums], "  ||A||_inf =", norm_A)
print("A x =", [str(t) for t in Ax], "  ||A x||_inf =", max(abs(t) for t in Ax),
      "  bound ||A||_inf ||x||_inf =", norm_A * norm_x)

# The vector that attains the bound: signs of the row with the largest absolute sum.
worst_row = row_sums.index(norm_A)
signs = [F(1) if t >= 0 else F(-1) for t in A[worst_row]]
A_signs = [sum(row[j] * signs[j] for j in range(3)) for row in A]
print("row with the largest sum:", [str(t) for t in A[worst_row]], "  sign vector:", [str(t) for t in signs])
print("A @ signs =", [str(t) for t in A_signs], "  its inf-norm:", max(abs(t) for t in A_signs))

An = np.array([[1.0, -2.0, 3.0], [-4.0, 5.0, 0.0], [1.0, 1.0, 1.0]])
print("NumPy: norm(x, inf) =", np.linalg.norm(np.array([3.0, -7.0, 2.0]), np.inf),
      "  norm(A, inf) =", np.linalg.norm(An, np.inf))
print("NumPy: entrywise |A| =")
print(np.abs(An))
```
<!-- out:068-13 -->
```text
||x||_inf = 7
absolute row sums of A: ['6', '9', '3']   ||A||_inf = 9
A x = ['23', '-47', '-2']   ||A x||_inf = 47   bound ||A||_inf ||x||_inf = 63
row with the largest sum: ['-4', '5', '0']   sign vector: ['-1', '1', '1']
A @ signs = ['0', '9', '1']   its inf-norm: 9
NumPy: norm(x, inf) = 7.0   norm(A, inf) = 9.0
NumPy: entrywise |A| =
[[1. 2. 3.]
 [4. 5. 0.]
 [1. 1. 1.]]
```

**Common mistake.** Calling `np.linalg.norm(A)` with no second argument and treating the result as `‖A‖∞`. With no argument NumPy returns the Frobenius norm (the square root of the sum of squares of all entries), which for this A is `√58 ≈ 7.6`, not 9. The perturbation proofs in this lesson use infinity norms; pass `np.inf` when checking those bounds. Other experiments use different norms: `np.linalg.norm(v)` gives the Euclidean vector norm, and `np.linalg.cond(A)` defaults to the spectral condition number `κ₂`. For `(3, 4)` the Euclidean norm is 5 and the infinity norm is 4. The ridge weight gaps, probe lengths and Newton gradient norms below are Euclidean; their default condition numbers are `κ₂`. Match the norms before comparing a measurement with a theorem.

## The arithmetic model is a hypothesis, not an observation

For the next two error proofs assume every multiplication, subtraction, and division is rounded to nearest with

```text
fl(z)=z(1+δ),     |δ|≤u,
```

applied to that operation's exact real result. Assume finite represented inputs, no overflow, no underflow that violates the relative model, nonzero computed diagonal divisors, and nu<1. Exact zero results can be represented with δ=0. This model covers the scoped operations studied in lesson 063; subnormal relative-error failures and exceptional values need separate analysis.

We need a product lemma allowing both direct and inverse factors. If there are at most q factors, each `(1+δ)` or `1/(1+δ)`, with |δ|≤u and qu<1, their positive product C lies between `1−qu` and `1/(1−qu)`. Indeed, each direct or inverse factor lies between 1−u and 1/(1−u). The inequality `(1−u)^q≥1−qu` follows by induction: it holds with equality for q=0, and multiplying the inductive lower bound by 1−u gives `1−(q+1)u+qu²≥1−(q+1)u`. Taking positive reciprocals supplies the upper bound. Consequently

```text
|C−1|≤γ_q=qu/(1−qu).
```

The bound is deliberately conservative. Cancellation in an exact difference is allowed here; the dangerous assumption would be asserting this relative model outside its range. We will bound errors relative to sums of absolute terms, rather than relative to a potentially tiny final difference.

### Step by step: the rounding model and the product lemma, with numbers

**Say it aloud.** `fl(z) = z(1 + δ), |δ| ≤ u`: "the floating-point result of z equals z times one plus delta, where delta is at most u in magnitude." `γ_q = qu/(1 − qu)`: "gamma q equals q u over one minus q u." (This δ is a rounding error. It is unrelated to the δ of the tiny-pivot example; the lesson uses the same letter for both.)

**How to think about it.** The model replaces "what the hardware does" by one sentence: every single operation returns the exact answer multiplied by a factor within u of 1. For float64, `u = 2⁻⁵³ ≈ 1.1·10⁻¹⁶` (lesson 063). It is a hypothesis because overflow invalidates it and subnormal results may violate its uniform relative bound; lesson 063 states the range assumptions for `+`, `−`, `×`, `/`. Entering the subnormal range need not cause an error: binary64 computes `2⁻¹⁰²²/2 = 2⁻¹⁰²³` exactly, so that operation has relative error zero.

A computation with q operations collects q such factors. Some multiply (`×(1 + δ)`), and some end up dividing (`÷(1 + δ)`) when an equation is solved backward for an input. The product lemma answers: how far from 1 can a product of q such factors be? The answer `γ_q` is, for small `qu`, about `qu`: the errors of q operations add up, at worst, to q times one error.

**By hand, every step.** Take a deliberately large `u = 1/100` and `q = 3`, so that the numbers can be seen.

1. Each factor `(1 + δ)` lies between `1 − u = 0.99` and `1 + u = 1.01`. Each inverse factor `1/(1 + δ)` lies between `1/1.01 ≈ 0.990099` and `1/0.99 ≈ 1.010101`. Both kinds lie between `0.99` and `1/0.99`.
2. The smallest possible product of three: `0.99³ = 0.970299`. The lemma's lower bound is `1 − qu = 1 − 0.03 = 0.97`. Indeed `0.970299 ≥ 0.97`.
3. The largest possible product of three: `(1/0.99)³ = 1/0.970299 ≈ 1.030610`. The lemma's upper bound is `1/(1 − qu) = 1/0.97 ≈ 1.030928`. Indeed `1.030610 ≤ 1.030928`.
4. So `|C − 1|` is at most `max(1 − 0.970299, 1/0.970299 − 1) = 29701/970299 ≈ 0.030610` (rounded to six decimal places), and `γ₃ = 0.03/0.97 = 3/97 ≈ 0.030928`. The bound holds and is a little generous.

The one inequality the proof uses is `(1 − u)^q ≥ 1 − qu`. Check it for q = 2: `(1 − u)² = 1 − 2u + u²`, which is `1 − 2u` plus the nonnegative number `u²`.

**In Python, line by line.** The program tries every corner case: each of the three δ equal to `+u` or `−u`, and each factor either direct or inverse (`itertools.product` generates all combinations, 8 × 8 = 64 of them).

<!-- run:068-14 -->
```python
from fractions import Fraction as F
from itertools import product

u = F(1, 100)                 # a large pretend unit roundoff, so the numbers are visible
q = 3
gamma = q * u / (1 - q * u)
lowest, highest = None, None
for deltas in product([-u, u], repeat=q):            # every corner: each delta is -u or +u
    for kinds in product(["direct", "inverse"], repeat=q):
        C = F(1)
        for d, kind in zip(deltas, kinds):
            C = C * (1 + d) if kind == "direct" else C / (1 + d)
        lowest = C if lowest is None or C < lowest else lowest
        highest = C if highest is None or C > highest else highest
print("q =", q, " u =", u, " gamma_q = q u / (1 - q u) =", gamma, "=", float(gamma))
print("smallest product C:", lowest, "=", float(lowest), "  lemma's lower bound 1 - q u =", float(1 - q * u))
print("largest  product C:", highest, "=", float(highest), "  lemma's upper bound 1/(1 - q u) =", float(1 / (1 - q * u)))
print("largest |C - 1|:", float(max(1 - lowest, highest - 1)), " <= gamma_q:", max(1 - lowest, highest - 1) <= gamma)

u64 = F(1, 2**53)             # binary64, round to nearest
for n in [3, 100, 10**6]:
    g = n * u64 / (1 - n * u64)
    print(f"binary64: gamma_{n} = {float(g):.3e}")
```
<!-- out:068-14 -->
```text
q = 3  u = 1/100  gamma_q = q u / (1 - q u) = 3/97 = 0.030927835051546393
smallest product C: 970299/1000000 = 0.970299   lemma's lower bound 1 - q u = 0.97
largest  product C: 1000000/970299 = 1.0306101521283646   lemma's upper bound 1/(1 - q u) = 1.0309278350515463
largest |C - 1|: 0.030610152128364557  <= gamma_q: True
binary64: gamma_3 = 3.331e-16
binary64: gamma_100 = 1.110e-14
binary64: gamma_1000000 = 1.110e-10
```

The smallest and largest products are the two hand values, `0.970299` and `1.0306…`, and both lie inside the lemma's interval. The last three lines put in the real `u = 2⁻⁵³`: `γ₃ ≈ 3.3·10⁻¹⁶`, `γ₁₀₀ ≈ 1.1·10⁻¹⁴`, and even a million operations give `γ ≈ 1.1·10⁻¹⁰`. In practice `γ_n` is "n times the unit roundoff".

**Common mistake.** Reading the model as "every computed number is accurate to 16 digits". The model is about one operation applied to its actual inputs. If the inputs already carry errors and the operation subtracts nearly equal numbers, the result of that one operation is exact to within u **for those inputs**, and can still have no correct digit as an approximation to the intended quantity. Step 3 of the tiny-pivot trace was an example: `1 − 10²⁰` was rounded with relative error `10⁻²⁰`, well inside the model, and that rounding destroyed the answer.

## Derive a componentwise LU backward-error bound

Follow the history of one final entry of PA. Prefix row swaps move earlier histories consistently, so its initial value is `a=(PA)_ij`. Let q earlier updates contribute exact products `t_k=L̂_ik Û_kj`. In ordinary separate multiply/subtract evaluation,

```text
z₀=a,
z_k=(z_(k−1)−t_k(1+μ_k))(1+δ_k),     k=1,...,q,
```

where |μ_k|,|δ_k|≤u. Treat the stored L̂ and Û entries as exact real numbers while accounting for the operations that produced them. Expanding the recurrence gives

```text
z_q=a Π_(r=1)^q(1+δ_r)
    −Σ_(k=1)^q t_k(1+μ_k) Π_(r=k)^q(1+δ_r).
```

Divide by the positive first product and solve for a:

```text
a=z_q/Π_(r=1)^q(1+δ_r)
  +Σ_(k=1)^q t_k (1+μ_k)/Π_(r=1)^(k−1)(1+δ_r).
```

For i≤j, q=i−1 and z_q=Û_ij, so the first coefficient has at most q inverse factors. For i>j, q=j−1 and the computed division obeys `L̂_ij=(z_q/Û_jj)(1+λ)`, |λ|≤u. Therefore `z_q=L̂_ij Û_jj/(1+λ)`, adding one inverse factor. Each coefficient of every LU product differs from one by at most γ_n: the first has at most n factors, and the k-th earlier-product coefficient has one direct factor and k−1 inverse factors.

Subtract the corresponding entry of L̂Û, apply the product lemma and triangle inequality, and obtain

```text
|PA−L̂Û| ≤ γ_n |L̂||Û|     entry by entry.
```

This is a **conditional componentwise factorization backward-error bound**. It proves that the computed factors exactly factor a nearby row-permuted matrix, whose perturbation is controlled relative to `|L̂||Û|`. That scale is not generally |A|: intermediate growth and cancellation can make it much larger.

The proof assumes separate multiplication and subtraction recurrences. A fused multiply-add, alternative reduction order, or different factorization kernel may satisfy a useful bound too, but requires accounting for its own evaluation. A measured factorization residual does not prove these operation-level assumptions. The bound also does not certify that a particular implementation swaps L prefixes correctly; that is an algorithmic invariant to test independently.

### Step by step: one entry's history, then the bound checked by exact arithmetic

**Say it aloud.** `|PA − L̂Û| ≤ γ_n |L̂||Û|`: "the absolute value of each entry of P A minus L-hat U-hat is at most gamma n times the matching entry of absolute-L-hat times absolute-U-hat." The hats mean "as computed".

**How to think about it.** A forward analysis would ask: how far are the computed L̂ and Û from the exact L and U? That question is hard and its answer can be bad. The backward question is: the computed L̂ and Û are the exact factors of **some** matrix; how far is that matrix from `PA`? Multiply the computed factors together exactly and compare with `PA`. The section proves that the difference is small, entry by entry, relative to `|L̂||Û|`.

The proof follows one entry through its life. During elimination the entry at position (i, j) starts as `a`, and at each earlier step k a product `L̂_ik Û_kj` is subtracted from it. Each product is rounded once (factor `1 + μ_k`) and each subtraction is rounded once (factor `1 + δ_k`). Write those recurrences down, then solve them backward for `a`. The result says: `a` equals the sum of the same products `L̂_ik Û_kj`, each multiplied by a coefficient that is a product of at most n rounding factors. By the product lemma each coefficient is within `γ_n` of 1. So `a` differs from the exact sum `Σ_k L̂_ik Û_kj` by at most `γ_n Σ_k |L̂_ik||Û_kj|`.

The right-hand side is the entry of `|L̂||Û|`, not `|A|`. If the products `L̂_ik Û_kj` are large and cancel each other to give a small `a`, the bound is large compared with `a`.

**By hand, every step.** Take one entry with `q = 2` earlier updates and write each move on its own line. Let `t₁, t₂` be the two exact products.

```text
z₁ = (a − t₁(1 + μ₁))(1 + δ₁)                       first update: one rounded product, one rounded subtraction
z₂ = (z₁ − t₂(1 + μ₂))(1 + δ₂)                      second update
```

Substitute the first line into the second:

```text
z₂ = a(1 + δ₁)(1 + δ₂) − t₁(1 + μ₁)(1 + δ₁)(1 + δ₂) − t₂(1 + μ₂)(1 + δ₂)
```

Divide every term by `(1 + δ₁)(1 + δ₂)` and move the t-terms to the other side:

```text
a = z₂ / [(1 + δ₁)(1 + δ₂)]  +  t₁(1 + μ₁)  +  t₂(1 + μ₂)/(1 + δ₁)
```

Count the rounding factors in each coefficient: the coefficient of `z₂` has 2 (both inverse); the coefficient of `t₁` has 1; the coefficient of `t₂` has 2 (one direct, one inverse). Each count is at most `q = 2 ≤ n`. If the entry is below the diagonal, `z₂` is then divided by the pivot to give the multiplier, which adds one more factor to the first coefficient: 3 factors, still at most n for a 3-by-3 matrix. This is exercise 9 of the lesson, and it is the whole mechanism of the proof.

Now a number. With `n = 3` and float64, `γ₃ ≈ 3.3·10⁻¹⁶`. For the running example the entry (3, 3) of `|L||U|` is `|1/2|·0 + |2/3|·2 + 1·|−1/3| = 4/3 + 1/3 = 5/3`. The bound says the computed factors reproduce that entry of `PA` (which is 1) to within `3.3·10⁻¹⁶ × 5/3 ≈ 5.6·10⁻¹⁶`.

**In Python, line by line.** The check below factors a random 6-by-6 matrix in float64 with separate multiply and subtract (the evaluation order the proof assumes), converts the computed L̂ and Û to exact fractions (`Fraction(float)` is the stored number exactly), multiplies them exactly, and compares each entry of `|PA − L̂Û|` with `γ_n (|L̂||Û|)` at the same position.

<!-- run:068-15 -->
```python
from fractions import Fraction as F
import numpy as np

def lu_partial(A):
    """LU with partial pivoting in float64, with separate multiply and subtract. Returns perm, L, U."""
    U = np.array(A, dtype=np.float64)
    n = U.shape[0]
    L = np.eye(n)
    perm = list(range(n))
    for k in range(n - 1):
        p = k + int(np.argmax(np.abs(U[k:, k])))
        if p != k:
            U[[k, p]] = U[[p, k]]
            L[[k, p], :k] = L[[p, k], :k]
            perm[k], perm[p] = perm[p], perm[k]
        for i in range(k + 1, n):
            L[i, k] = U[i, k] / U[k, k]
            for j in range(k + 1, n):
                U[i, j] = U[i, j] - L[i, k] * U[k, j]
            U[i, k] = 0.0
    return perm, L, U

def exact(M):
    return [[F(float(t)) for t in row] for row in M]

rng = np.random.default_rng(5)
n = 6
A = rng.standard_normal((n, n))
perm, L, U = lu_partial(A)
Ae, Le, Ue = exact(A), exact(L), exact(U)

u = F(1, 2**53)
gamma_n = n * u / (1 - n * u)
worst = F(0)
largest_error = F(0)
for i in range(n):
    for j in range(n):
        error = abs(Ae[perm[i]][j] - sum(Le[i][k] * Ue[k][j] for k in range(n)))        # |PA - L U|, exact
        scale = sum(abs(Le[i][k]) * abs(Ue[k][j]) for k in range(n))                     # (|L||U|)_ij
        largest_error = max(largest_error, error)
        if scale:
            worst = max(worst, error / (gamma_n * scale))
print("largest multiplier |L_ik|:", float(np.max(np.abs(np.tril(L, -1)))))
print("largest exact entry of |PA - L U|:", f"{float(largest_error):.3e}")
print("gamma_n =", f"{float(gamma_n):.3e}")
print("largest ratio  |PA - LU|_ij / (gamma_n (|L||U|)_ij):", f"{float(worst):.4f}", " (the bound says <= 1)")
```
<!-- out:068-15 -->
```text
largest multiplier |L_ik|: 0.8438667011024906
largest exact entry of |PA - L U|: 3.049e-16
gamma_n = 6.661e-16
largest ratio  |PA - LU|_ij / (gamma_n (|L||U|)_ij): 0.1844  (the bound says <= 1)
```

The largest ratio is `0.1844`: every entry is within the bound, and the worst entry uses about a fifth of it. This is one matrix; the proof is what covers all matrices that satisfy the model's hypotheses.

**Common mistake.** Quoting the bound as "LU with partial pivoting reproduces A to relative accuracy `γ_n`". The scale is `|L̂||Û|`. When the growth factor is large, `|L̂||Û|` is far larger than `|A|`, and the bound allows a large error relative to A. The next subsection measures that ratio on the tiny-pivot system.

## Triangular solves have a parallel conditional bound

For a computed triangular solve T x̂=c, one row first accumulates the sequential differences `z₀=c_i`, `z_k=fl(z_(k−1)−fl(T_ij x̂_j))`, then divides by T_ii. The same expansion and inversion of the final division gives

```text
c_i=Σ_j T_ij x̂_j C_ij,     |C_ij−1|≤γ_n,
```

over that row's nonzero triangular positions. Define `E_ij=T_ij(C_ij−1)` on those positions and zero elsewhere. Then

```text
(T+E)x̂=c,     |E|≤γ_n|T|.
```

The coefficients are constructed from rounding factors, not by dividing residuals by x̂_j; zero solution coordinates cause no problem. For a unit-diagonal forward solve that skips division, the count is no larger. Thus both forward and back substitution satisfy the bound under the same hypotheses.

Combine factorization and the two triangular solves, using g=γ_n:

```text
PA+E_F=L̂Û,                   |E_F|≤g|L̂||Û|,
(L̂+E_L)ŷ=Pb,                 |E_L|≤g|L̂|,
(Û+E_U)x̂=ŷ,                 |E_U|≤g|Û|.
```

Substitution gives `(PA+E)x̂=Pb`, with

```text
E=E_F+E_L Û+L̂ E_U+E_L E_U,
|E|≤(3g+g²)|L̂||Û|.
```

Multiplying by Pᵀ provides a perturbation to the original A while leaving b fixed. The bound describes the complete factor-and-solve evaluation under the model; it does not establish small forward error. It also excludes errors in forming the input A,b and in diagnostic computations.

Partial pivoting helps control this bound's scale. Under the same division model, choosing a maximum **computed** active entry gives `|L̂_ik|≤1+u`, assuming a nonzero pivot. Nevertheless Û may grow. One can inspect `‖|L̂||Û|‖∞/‖A‖∞` as the conditional bound's amplification scale. Substituting the exact growth bound directly into a computed-arithmetic theorem without checking its hypotheses would mix two different claims.

### Step by step: the three error sources combined, and where the constant 3g + g² comes from

**Say it aloud.** `(T + E)x̂ = c, |E| ≤ γ_n|T|`: "the computed x-hat solves a triangular system whose matrix is T plus E exactly, and each entry of E is at most gamma n times the matching entry of T." `|E| ≤ (3g + g²)|L̂||Û|`: "the total perturbation is at most three g plus g squared, times absolute-L-hat times absolute-U-hat."

**By hand, every step.** First fill in the coefficients of one triangular row. List the q off-diagonal columns in the order the program visits them as `j₁, …, j_q`. For the forward loop this is `1, …, i−1`; for the back-substitution loop below it is `i+1, …, n`. Let `t_k = T_(i,j_k) x̂_(j_k)`, an exact product of stored values.

1. The computed running differences obey `z₀ = c_i` and `z_k = (z_(k−1) − t_k(1 + μ_k))(1 + δ_k)`. Apply the preceding section's expansion to this row:

   ```text
   c_i = z_q / Π_(r=1)^q(1 + δ_r)
       + Σ_(k=1)^q t_k (1 + μ_k) / Π_(r=1)^(k−1)(1 + δ_r).
   ```

2. The final rounded division gives `x̂_i = (z_q/T_ii)(1 + λ)`. Invert that operation: `z_q = T_ii x̂_i/(1 + λ)`. The diagonal divisor is nonzero by hypothesis.
3. Substitute for z_q. The coefficients in `c_i = Σ_j T_ij x̂_j C_ij` are now explicit:

   ```text
   C_ii      = 1 / [(1 + λ) Π_(r=1)^q(1 + δ_r)],
   C_(i,j_k) = (1 + μ_k) / Π_(r=1)^(k−1)(1 + δ_r).
   ```

4. The diagonal coefficient has `q + 1` inverse factors. Off-diagonal coefficient k has one direct factor and `k−1` inverse factors, for k factors total. Since `q ≤ n−1`, every count is at most n. The product lemma therefore gives `|C_ij − 1| ≤ γ_n`. An empty product is 1; this also covers q = 0. When a unit-diagonal solve skips division, omit `1 + λ` and the count is smaller.
5. For q = 2 the row is `c_i = T_ii x̂_i/[(1 + λ)(1 + δ₁)(1 + δ₂)] + t₁(1 + μ₁) + t₂(1 + μ₂)/(1 + δ₁)`. Its counts are 3, 1 and 2. Substituting the two recurrences for z₁ and z₂ cancels all rounding factors and recovers c_i, an independent algebraic check.
6. Define `E_ij = T_ij(C_ij − 1)` on these triangular positions and zero elsewhere. Then `T_ij + E_ij = T_ij C_ij`, proving `(T + E)x̂ = c` row by row. This construction never divides by a solution coordinate; `x̂_j = 0` causes no problem.

**Say it aloud.** "C i j is the rounding-factor coefficient of the stored product T i j times x-hat j. The diagonal coefficient includes the inverse of the final division's rounding factor."

**How to think about it.** Solving `Ax = b` by elimination has three computed stages: factor, forward-substitute, back-substitute. Each stage is "backward accurate" in the same sense: its computed output is the exact output for slightly different triangular factors. Chain the three statements and the computed x̂ is the exact solution of `(PA + E)x̂ = Pb` for one combined E.

The algebra is a product of two brackets. Stage 2 says `(L̂ + E_L)ŷ = Pb`. Stage 3 says `ŷ = (Û + E_U)x̂`. Substitute: `(L̂ + E_L)(Û + E_U)x̂ = Pb`. Expand the product into four terms: `L̂Û + E_L Û + L̂ E_U + E_L E_U`. Stage 1 says `L̂Û = PA + E_F`. So the matrix multiplying x̂ is `PA + E_F + E_L Û + L̂ E_U + E_L E_U`.

**By hand, every step.** Bound each of the four error terms, entry by entry, with `g = γ_n`:

1. `|E_F| ≤ g|L̂||Û|` (the factorization bound).
2. `|E_L Û| ≤ |E_L||Û| ≤ g|L̂||Û|` (because `|E_L| ≤ g|L̂|`).
3. `|L̂ E_U| ≤ |L̂||E_U| ≤ g|L̂||Û|` (because `|E_U| ≤ g|Û|`).
4. `|E_L E_U| ≤ |E_L||E_U| ≤ g|L̂| · g|Û| = g²|L̂||Û|`.

Add: `g + g + g + g² = 3g + g²`. With `n = 3` in float64, `g ≈ 3.3·10⁻¹⁶` and `g² ≈ 10⁻³¹`, so the constant is `≈ 10⁻¹⁵`; the `g²` term is there for completeness and has no visible effect.

What the statement gives is a residual bound in the permuted row order. Put `r = b − Ax̂`. From `(PA + E)x̂ = Pb`, subtract `PAx̂` to get `Pr = Ex̂`. Therefore `|(Pr)_i| ≤ (3g + g²)(|L̂||Û||x̂|)_i`. To restore the original equation order, apply `Pᵀ`: `|r| ≤ (3g + g²)Pᵀ|L̂||Û||x̂|`. Read it as "undo the row permutation on the bound as well as on the residual". A global infinity norm is unchanged by row permutation; individual row bounds must follow their equations.

**In Python, line by line.** `check` factors and solves in float64, then computes the exact residual of each row of `PA x̂ = Pb` in fractions and divides it by the bound for that row. It also prints the amplification scale the section mentions, here as `max(|L̂||Û|)/max|A|`.

<!-- run:068-16 -->
```python
from fractions import Fraction as F
import numpy as np

def lu_solve(A, b, pivot=True):
    """Factor and solve in float64. Returns perm, L, U, x."""
    U = np.array(A, dtype=np.float64)
    n = U.shape[0]
    L = np.eye(n)
    perm = list(range(n))
    for k in range(n - 1):
        p = k + int(np.argmax(np.abs(U[k:, k]))) if pivot else k
        if p != k:
            U[[k, p]] = U[[p, k]]
            L[[k, p], :k] = L[[p, k], :k]
            perm[k], perm[p] = perm[p], perm[k]
        for i in range(k + 1, n):
            L[i, k] = U[i, k] / U[k, k]
            for j in range(k + 1, n):
                U[i, j] = U[i, j] - L[i, k] * U[k, j]
            U[i, k] = 0.0
    y = np.zeros(n)
    for i in range(n):
        s = b[perm[i]]
        for j in range(i):
            s = s - L[i, j] * y[j]
        y[i] = s
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        s = y[i]
        for j in range(i + 1, n):
            s = s - U[i, j] * x[j]
        x[i] = s / U[i, i]
    return perm, L, U, x

def check(name, A, b, pivot):
    n = len(b)
    perm, L, U, x = lu_solve(A, b, pivot)
    Ae = [[F(float(t)) for t in row] for row in A]
    be = [F(float(t)) for t in b]
    xe = [F(float(t)) for t in x]
    u = F(1, 2**53)
    g = n * u / (1 - n * u)
    worst = F(0)
    for i in range(n):
        residual = abs(be[perm[i]] - sum(Ae[perm[i]][j] * xe[j] for j in range(n)))      # |Pb - PA x|, exact
        scale = sum(abs(F(float(L[i, k]))) * abs(F(float(U[k, j]))) * abs(xe[j])
                    for k in range(n) for j in range(n))                                # (|L||U||x|)_i
        if scale:
            worst = max(worst, residual / ((3 * g + g * g) * scale))
    size = float(np.max(np.abs(L) @ np.abs(U))) / float(np.max(np.abs(A)))
    print(f"{name:28} x = {np.round(x, 6).tolist()}  ratio to bound = {float(worst):.1e}  max(|L||U|)/max|A| = {size:.1e}")

rng = np.random.default_rng(5)
A = rng.standard_normal((4, 4))
x_true = [1, -2, 3, -4]
b = np.array([float(sum(F(float(A[i, j])) * x_true[j] for j in range(4))) for i in range(4)])   # A x_true, rounded once
check("random 4-by-4, pivoting", A, b, True)
delta = 1e-20
check("tiny pivot, no pivoting", np.array([[delta, 1.0], [1.0, 1.0]]), np.array([1.0, 2.0]), False)
check("tiny pivot, pivoting", np.array([[delta, 1.0], [1.0, 1.0]]), np.array([1.0, 2.0]), True)
```
<!-- out:068-16 -->
```text
random 4-by-4, pivoting      x = [1.0, -2.0, 3.0, -4.0]  ratio to bound = 2.9e-02  max(|L||U|)/max|A| = 2.4e+00
tiny pivot, no pivoting      x = [0.0, 1.0]  ratio to bound = 7.5e-06  max(|L||U|)/max|A| = 2.0e+20
tiny pivot, pivoting         x = [1.0, 1.0]  ratio to bound = 1.5e-05  max(|L||U|)/max|A| = 1.0e+00
```

Three rows, three lessons:

- *Random matrix with pivoting.* The answer is right, the residual uses 3% of the bound, and `|L̂||Û|` is only 2.4 times as large as A.
- *Tiny pivot, no pivoting.* The answer `(0, 1)` is wrong, **and the bound still holds** (ratio `7.5e-06`, far below 1). The theorem is not violated. It promises a small residual relative to `|L̂||Û|`, and here that scale is `2·10²⁰` times the size of A, so the promise is worthless: a perturbation of size `10²⁰·10⁻¹⁶ = 10⁴` to a matrix whose entries are of size 1 is no longer "a nearby problem".
- *Tiny pivot, with pivoting.* The scale ratio is 1, and the answer is right.

In this tiny-pivot example, partial pivoting keeps `|L̂||Û|` at the input scale. It often helps this way, but bounded multipliers do not guarantee modest growth. For the exact factors of `W₄`, entry (4, 4) of `|L||U|` is `1 + 2 + 4 + 8 = 15`, while that entry of `|W₄|` is 1. In general this entry is `2ⁿ − 1`. The theorem retains that amplification scale; it cannot promise a small backward error relative to A on every input.

Why `b` is built with fractions in this snippet. The line `b = np.array([float(sum(F(float(A[i, j])) * x_true[j] for j in range(4))) for i in range(4)])` computes each entry of `A x_true` exactly as a fraction and rounds it to a float once, with `float(...)`. Say it: "b is A times x-true, summed exactly and rounded once". The obvious line `b = A @ np.array([1.0, -2.0, 3.0, -4.0])` does the same sum in floats, rounding after each product and each addition, inside NumPy's compiled library, whose inner loops are written separately for each processor family and may add the terms in another order or as fused multiply-adds (`a·b + c` rounded once instead of twice). An earlier version of this snippet used that line. On 2026-12-08 it printed `ratio to bound = 8.0e-02` on an x86_64 processor (the 64-bit Intel and AMD family) and `2.9e-02` on an aarch64 processor (the 64-bit ARM family) with the same NumPy version: the exact residual is a quantity of only a few rounding errors, so a change of one float spacing in one entry of `b` is enough to move it. The likely cause, checked on the x86_64 machine: there `A @ x` and the once-rounded sum differ by one spacing in the second entry and agree in the other three, and the snippet run with the once-rounded `b` prints `2.9e-02`, the aarch64 value. Both values are far below 1, so the theorem's promise held on both machines; only the share of the bound used, 8% or 3%, depended on the machine. With `b` rounded once, the steps that decide the first two printed numbers are exact fraction arithmetic or one float operation at a time in `lu_solve`, and one float operation is correctly rounded, the same on every machine that follows the IEEE 754 standard (lesson 063, Idea 4: "correctly rounded"). The last column comes from a matrix product of nonnegative numbers, printed to two digits (`2.437...` here, far from a rounding edge). So the three lines above are expected to print the same on any such machine; the first now shows the value the aarch64 machine printed.

**Common mistake.** Reading "backward stable" as a property of an algorithm alone. The conditional bound holds with and without pivoting. Whether it is useful depends on the size of `|L̂||Û|` for the matrix at hand, which is controlled by the growth factor.

**Why a researcher cares.** Statements of this shape ("the computed answer is the exact answer to a nearby problem") are the standard guarantee of numerical linear algebra, and they are what library documentation relies on. The netlib source of the LAPACK routine [`dgesv`](https://www.netlib.org/lapack/double/dgesv.f) states the method in one sentence: "The LU decomposition with partial pivoting and row interchanges is used to factor A as A = P * L * U, where P is a permutation matrix, L is unit lower triangular, and U is upper triangular." This identifies the library's algorithm, not a guarantee of modest growth. This section's proof applies to its stated scalar evaluation model; another kernel needs its own rounding analysis. A small bound relative to A also requires control of the factor scale. The step from one to the other is the condition number, in the sections that follow.

## Residuals yield an exact minimum normwise perturbation

Given a specified real trial x̂, define its exact residual r=b−Ax̂. Consider simultaneous perturbations satisfying

```text
(A+E)x̂=b+f,
‖E‖∞≤η‖A‖∞,     ‖f‖∞≤η‖b‖∞.
```

The least possible nonnegative η is

```text
η∞=‖r‖∞/(‖A‖∞‖x̂‖∞+‖b‖∞),
```

when the denominator is positive. First prove necessity: `r=Ex̂−f`, so its norm is at most `η(‖A‖∞‖x̂‖∞+‖b‖∞)`.

For sufficiency put `D=‖A‖∞‖x̂‖∞+‖b‖∞` and `a=‖A‖∞‖x̂‖∞/D`. If x̂≠0, choose j with `|x̂_j|=‖x̂‖∞`, set `E_ij=a r_i/x̂_j`, all other E entries zero, and `f_i=−(1−a)r_i`. Then Ex̂−f=r and

```text
‖E‖∞=η∞‖A‖∞,     ‖f‖∞=η∞‖b‖∞.
```

If x̂=0, a=0 and E=0, f=−r give the same construction whenever D>0. If A=0, the construction also uses E=0. When D=0, Ax̂=0 and b=0, so r=0 exactly; define η∞=0 for this already satisfied problem. A computed ratio with numerator and denominator zero must be handled explicitly, not obtained by floating-point division.

This η∞ allows both A and b to change with the **same** relative tolerance. A matrix-only or right-hand-side-only backward error has a different denominator and contract. State the perturbation model whenever naming a backward error.

### Step by step: backward error as one number, computed and then attained

**Say it aloud.** `r = b − Ax̂`: "the residual r equals b minus A times x-hat: what is left over when the trial vector is put into the equations." `η∞ = ‖r‖∞/(‖A‖∞‖x̂‖∞ + ‖b‖∞)`: "eta infinity equals the norm of the residual, divided by the norm of A times the norm of x-hat, plus the norm of b."

**How to think about it.** Suppose someone hands you a vector x̂ and claims it solves `Ax = b`. Unless the residual is exactly zero, it does not. The backward-error question is a generous way to grade it: **is x̂ the exact solution of a slightly different system?** If changing A and b by one part in `10¹⁶` makes x̂ exactly right, and A and b were themselves only stored to one part in `10¹⁶`, then the solver perturbation is no larger than that input uncertainty. This still does not prove that its forward error for the stored system is the smallest attainable.

The number `η∞` is the smallest relative change, applied to both A and b, that makes x̂ exact. The formula has a clear shape: the numerator `‖r‖` is how much the equations are missed; the denominator `‖A‖‖x̂‖ + ‖b‖` is how much room a relative change of size 1 would give (a change of A by `η‖A‖` moves `Ax̂` by up to `η‖A‖‖x̂‖`; a change of b by `η‖b‖` moves b by that much).

The section proves two things, and both are needed for the word "smallest". *Necessity*: no smaller η can work. *Sufficiency*: this η does work, shown by writing down an explicit E and f.

Backward error needs no knowledge of the true solution. It can be computed from A, b and x̂ alone. That is its practical value.

**By hand, every step.** One system is used for this section and the next two, so that the three numbers can be compared at the end:

```text
A = [ 1    1   ]      b = (2, 2.01)      exact solution x = (1, 1)      trial vector x̂ = (2, 0)
    [ 1   1.01 ]
```

(Check the exact solution: `1 + 1 = 2`, `1 + 1.01 = 2.01`.) The trial vector is far from the solution: its first coordinate is 2 instead of 1, its second 0 instead of 1.

1. `Ax̂`: row 1 gives `1·2 + 1·0 = 2`; row 2 gives `1·2 + 1.01·0 = 2`.
2. Residual: `r = b − Ax̂ = (2 − 2, 2.01 − 2) = (0, 0.01)`. So `‖r‖∞ = 0.01`. The trial vector misses the equations by very little.
3. `‖A‖∞ = max(1 + 1, 1 + 1.01) = 2.01`. `‖x̂‖∞ = 2`. `‖b‖∞ = 2.01`.
4. Denominator: `D = 2.01·2 + 2.01 = 6.03`.
5. `η∞ = 0.01/6.03 = 1/603 ≈ 0.00166`.

So a change of about one part in 600 to A and b makes `(2, 0)` an exact solution, although `(2, 0)` is wrong by 100% in each coordinate.

Now build the perturbation that attains it, following the section's recipe.

6. `a = ‖A‖‖x̂‖/D = 4.02/6.03 = 2/3`. This is the share of the residual that the change in A will absorb; b absorbs the remaining `1/3`.
7. The largest coordinate of x̂ is the first, `x̂₁ = 2`. Put all of E in column 1: `E_i1 = a·r_i/x̂₁`. Row 1: `(2/3)·0/2 = 0`. Row 2: `(2/3)(0.01)/2 = 1/300`. So `E = [[0, 0], [1/300, 0]]`.
8. `f = −(1 − a)r = −(1/3)(0, 0.01) = (0, −1/300)`.
9. Check `(A + E)x̂ = b + f`. Row 2 of the left side: `(1 + 1/300)·2 + 1.01·0 = 2 + 1/150 = 301/150`. Row 2 of the right side: `2.01 − 1/300 = 603/300 − 1/300 = 602/300 = 301/150`. Equal. Row 1 is `2 = 2`.
10. Sizes: `‖E‖∞ = 1/300`, and `(1/300)/2.01 = 1/603`. `‖f‖∞ = 1/300`, and `(1/300)/2.01 = 1/603`. Both relative changes equal `η∞` exactly.

**In Python, line by line.** The same ten steps in `Fraction` arithmetic. `max(range(2), key=lambda k: abs(x_hat[k]))` finds the coordinate where x̂ is largest.

<!-- run:068-17 -->
```python
from fractions import Fraction as F

A = [[F(1), F(1)], [F(1), F(101, 100)]]
b = [F(2), F(201, 100)]
x_hat = [F(2), F(0)]                      # a trial vector; the exact solution is (1, 1)

r = [b[i] - sum(A[i][j] * x_hat[j] for j in range(2)) for i in range(2)]
norm_A = max(sum(abs(t) for t in row) for row in A)
norm_x = max(abs(t) for t in x_hat)
norm_b = max(abs(t) for t in b)
norm_r = max(abs(t) for t in r)
D = norm_A * norm_x + norm_b
eta = norm_r / D
print("r =", [str(t) for t in r], "  ||r|| =", norm_r)
print("||A|| =", norm_A, "  ||x_hat|| =", norm_x, "  ||b|| =", norm_b, "  D =", D)
print("eta_inf = ||r|| / D =", eta, "=", float(eta))

# The perturbation that attains it (the lesson's construction).
a = norm_A * norm_x / D
j = max(range(2), key=lambda k: abs(x_hat[k]))             # a coordinate where |x_hat| is largest
E = [[a * r[i] / x_hat[j] if k == j else F(0) for k in range(2)] for i in range(2)]
f = [-(1 - a) * r[i] for i in range(2)]
print("a =", a, "  E =", [[str(t) for t in row] for row in E], "  f =", [str(t) for t in f])
left = [sum((A[i][k] + E[i][k]) * x_hat[k] for k in range(2)) for i in range(2)]
right = [b[i] + f[i] for i in range(2)]
print("(A + E) x_hat =", [str(t) for t in left], "  b + f =", [str(t) for t in right], "  equal:", left == right)
norm_E = max(sum(abs(t) for t in row) for row in E)
norm_f = max(abs(t) for t in f)
print("||E|| / ||A|| =", norm_E / norm_A, "  ||f|| / ||b|| =", norm_f / norm_b)
```
<!-- out:068-17 -->
```text
r = ['0', '1/100']   ||r|| = 1/100
||A|| = 201/100   ||x_hat|| = 2   ||b|| = 201/100   D = 603/100
eta_inf = ||r|| / D = 1/603 = 0.001658374792703151
a = 2/3   E = [['0', '0'], ['1/300', '0']]   f = ['0', '-1/300']
(A + E) x_hat = ['2', '301/150']   b + f = ['2', '301/150']   equal: True
||E|| / ||A|| = 1/603   ||f|| / ||b|| = 1/603
```

`equal: True` is step 9, done for both rows with exact fractions. The last line is step 10.

**Common mistake.** Reporting `‖r‖` alone as "the error". A residual of `0.01` means nothing until it is divided by a scale: here the scale is 6.03. For a system whose entries are of size `10⁶` a residual of `0.01` would be a backward error of about `10⁻⁹`. Always say which denominator was used: `‖A‖‖x̂‖ + ‖b‖` (this section), `‖b‖` alone (the relative residual of a later section), or something else. They are different numbers.

**Why a researcher cares.** Nick Higham's note "What Is Backward Error?" puts the definition in one sentence: "the backward error is how much the data must be perturbed to produce the approximate solution". It is the right yardstick when your data are themselves uncertain, which in machine learning they always are: weights are stored in float32 or float16, activations are computed with rounding, datasets are noisy. A backward error below a justified input-uncertainty budget is useful evidence. A better solve may still improve accuracy for the stored system; its value for the intended problem depends on which input uncertainties matter.

## Componentwise backward error retains each row's own scale

Now instead require `|E|≤η|A|` and `|f|≤η|b|` entrywise. Let

```text
d_i=(|A||x̂|+|b|)_i=Σ_j |A_ij||x̂_j|+|b_i|.
```

Necessity follows from `|r_i|≤ηd_i`. Thus the least possible η is

```text
η_c=max_i |r_i|/d_i,
```

with a zero-over-zero row assigned zero when r_i=0. For these exact quantities, d_i=0 implies r_i=0. A nonzero residual paired with a zero denominator in some approximate diagnostic would have no finite interpretation under this model.

For sufficiency, when d_i>0 set `t_i=r_i/d_i`,

```text
E_ij=t_i |A_ij| sign(x̂_j),     f_i=−t_i |b_i|,
```

using sign(0)=0. Then `Ex̂−f=r` row by row, and the entrywise magnitudes satisfy the required bounds. For d_i=0 choose that row of E and f to be zero. This proves the minimum rather than merely proposing a diagnostic formula.

Nonzero row scaling leaves η_c invariant in exact arithmetic: for a diagonal row scale S, the residual row scales by S_ii and its denominator by |S_ii|, so their absolute ratio is unchanged. Normwise η∞ need not be invariant because its denominator uses maxima over the whole matrix and vectors. Row scaling may still change the numerical elimination path and rounding; invariance of this exact error model is not invariance of the computed algorithm.

### Step by step: the same idea with every entry graded on its own scale

**Say it aloud.** `d_i = Σ_j |A_ij||x̂_j| + |b_i|`: "d sub i is the sum over j of absolute A i j times absolute x-hat j, plus absolute b i." `η_c = max_i |r_i|/d_i`: "eta c is the largest, over the rows, of absolute r i divided by d i."

**How to think about it.** The normwise measure uses one scale for the whole system: the largest row sum, the largest entry of b. If one equation has coefficients of size 1 and another has coefficients of size `10⁻⁶`, the normwise measure lets the small equation be changed by amounts as large as the big equation's scale, which can wipe the small equation out entirely.

The componentwise measure gives every entry its own budget: entry `A_ij` may change by at most `η|A_ij|`. Consequences: a zero entry must stay zero (its budget is zero), and each row is graded against its own size `d_i`. Each coefficient's budget contributes `η|A_ij||x̂_j|` to that row's possible change; the right-hand side contributes `η|b_i|`. Sum those contributions, then take the largest row ratio. This is not a normwise budget applied separately to each row. For row 2 of the example below, that alternative would use `(1 + 1.01)·2 + 2.01 = 6.03`; the componentwise denominator is `1·2 + 1.01·0 + 2.01 = 4.01`. The ratios are `1/603` and `1/401`, respectively.

**By hand, every step.** Same system: `A = [[1, 1], [1, 1.01]]`, `b = (2, 2.01)`, `x̂ = (2, 0)`, `r = (0, 0.01)`.

1. `d₁ = |1|·|2| + |1|·|0| + |2| = 2 + 0 + 2 = 4`.
2. `d₂ = |1|·|2| + |1.01|·|0| + |2.01| = 2 + 0 + 2.01 = 4.01`.
3. Ratios: `|r₁|/d₁ = 0/4 = 0`; `|r₂|/d₂ = 0.01/4.01 = 1/401 ≈ 0.00249`.
4. `η_c = max(0, 1/401) = 1/401`.

The attaining perturbation: `t = (0, 1/401)`. Row 1 of E and f is zero. Row 2: `E₂ⱼ = t₂|A₂ⱼ| sign(x̂ⱼ)`, so `E₂₁ = (1/401)(1)(+1) = 1/401` and `E₂₂ = (1/401)(1.01)(0) = 0`, because `sign(0) = 0`. `f₂ = −t₂|b₂| = −2.01/401 = −201/40100`.

Check row 2: `(1 + 1/401)·2 = 804/401`. And `2.01 + f₂ = 2.01(1 − 1/401) = 2.01·400/401 = 804/401`. Equal.

Here `η_c = 1/401` and `η∞ = 1/603` are of similar size, because the two rows of this system have similar scales. The next section shows a system where they differ by a factor of two thousand.

*Row scaling.* Multiply equation 2 by 1000: its residual becomes `1000·0.01 = 10` and its denominator `1000·4.01 = 4010`. The ratio `10/4010 = 1/401` is unchanged. That is the invariance the section states.

**In Python, line by line.** `sign(t)` is written as `(t > 0) - (t < 0)`, which gives 1, 0 or −1. The function returns the residual, the denominators, `η_c` and the attaining E and f.

<!-- run:068-18 -->
```python
from fractions import Fraction as F

def sign(t):
    return (t > 0) - (t < 0)

def componentwise(A, b, x_hat):
    n = len(b)
    r = [b[i] - sum(A[i][j] * x_hat[j] for j in range(n)) for i in range(n)]
    d = [sum(abs(A[i][j]) * abs(x_hat[j]) for j in range(n)) + abs(b[i]) for i in range(n)]
    t = [r[i] / d[i] if d[i] else F(0) for i in range(n)]
    E = [[t[i] * abs(A[i][j]) * sign(x_hat[j]) for j in range(n)] for i in range(n)]
    f = [-t[i] * abs(b[i]) for i in range(n)]
    return r, d, max(abs(v) for v in t), E, f

A = [[F(1), F(1)], [F(1), F(101, 100)]]
b = [F(2), F(201, 100)]
x_hat = [F(2), F(0)]
r, d, eta_c, E, f = componentwise(A, b, x_hat)
print("r =", [str(v) for v in r], "  d =", [str(v) for v in d], "  eta_c =", eta_c, "=", float(eta_c))
print("E =", [[str(v) for v in row] for row in E], "  f =", [str(v) for v in f])
left = [sum((A[i][j] + E[i][j]) * x_hat[j] for j in range(2)) for i in range(2)]
print("(A + E) x_hat =", [str(v) for v in left], "  b + f =", [str(b[i] + f[i]) for i in range(2)])
print("|E| <= eta_c |A| entrywise:", all(abs(E[i][j]) <= eta_c * abs(A[i][j]) for i in range(2) for j in range(2)),
      "  |f| <= eta_c |b|:", all(abs(f[i]) <= eta_c * abs(b[i]) for i in range(2)))

# Row scaling: multiply the second equation by 1000. The componentwise value must not change.
A2 = [A[0], [1000 * v for v in A[1]]]
b2 = [b[0], 1000 * b[1]]
print("after scaling row 2 by 1000: eta_c =", componentwise(A2, b2, x_hat)[2])
```
<!-- out:068-18 -->
```text
r = ['0', '1/100']   d = ['4', '401/100']   eta_c = 1/401 = 0.0024937655860349127
E = [['0', '0'], ['1/401', '0']]   f = ['0', '-201/40100']
(A + E) x_hat = ['2', '804/401']   b + f = ['2', '804/401']
|E| <= eta_c |A| entrywise: True   |f| <= eta_c |b|: True
after scaling row 2 by 1000: eta_c = 1/401
```

The two entrywise checks print `True`, and the last line confirms that scaling row 2 by 1000 leaves `η_c = 1/401`.

**Common mistake.** Computing `|r_i|/d_i` in floating point for a row where both are zero, and getting `nan` with a warning. The code above handles it with `if d[i] else F(0)`: a row whose denominator is zero has, in exact arithmetic, a zero residual, and contributes ratio 0. In a float diagnostic, test the denominator before dividing.

## Worked example: a tiny normwise error and a full row mismatch

Let `A=diag(1,ε)`, b=(1,ε), 0<ε≤1, and trial x̂=(1,0). The exact solution is (1,1). The residual is (0,ε), so the normwise simultaneous backward error is ε/2: both `‖A‖∞` and `‖b‖∞` and `‖x̂‖∞` equal one.

The componentwise denominators are two and ε. Hence η_c=1: the second equation's entire right-hand side remains unexplained at its own scale. Multiply the second row by 1/ε, producing A'=I and b'=(1,1). The trial vector is unchanged; now η∞=1/2 while η_c remains one. Normwise and componentwise models answer different questions about allowable changes, rather than contradicting one another.

The one-unit forward solution error is compatible with small normwise backward error because κ∞(A)=1/ε. A backward error must be combined with conditioning and its specified perturbation model before making a forward-accuracy claim.

### Step by step: two backward errors of the same trial vector, 2000 times apart

**Say it aloud.** "Eta infinity is epsilon over two; eta c is one." "After scaling the second row, eta infinity is one half and eta c is still one."

**How to think about it.** The system is two unrelated equations: `1·x₁ = 1` and `ε·x₂ = ε`. The trial `x̂ = (1, 0)` solves the first exactly and ignores the second completely: it says `x₂ = 0` when the equation says `x₂ = 1`. Is that a good answer?

- The normwise judge looks at the whole system on one scale. The second equation is tiny (size ε), so ignoring it costs a residual of size ε against a scale of 2. Verdict: nearly perfect.
- The componentwise judge looks at each equation on its own scale. The second equation's residual is ε against a scale of ε. Verdict: that equation is 100% unexplained.

Neither is wrong. They answer different questions: "is this the solution of a system that is close in overall size?" and "is this the solution of a system in which every coefficient is close?"

**By hand, every step.** Take `ε = 1/1000`.

*Before scaling.* `A = diag(1, 1/1000)`, `b = (1, 1/1000)`, `x̂ = (1, 0)`.
1. `Ax̂ = (1, 0)`. `r = b − Ax̂ = (0, 1/1000)`. `‖r‖∞ = 1/1000`.
2. `‖A‖∞ = 1`, `‖x̂‖∞ = 1`, `‖b‖∞ = 1`. `D = 1·1 + 1 = 2`. `η∞ = (1/1000)/2 = 1/2000`.
3. `d₁ = 1·1 + 0 + 1 = 2`. `d₂ = 0·1 + (1/1000)·0 + 1/1000 = 1/1000`. Ratios: `0/2 = 0` and `(1/1000)/(1/1000) = 1`. `η_c = 1`.

*After multiplying row 2 by 1000.* `A' = I`, `b' = (1, 1)`, same `x̂`.
4. `r' = (0, 1)`. `D = 1·1 + 1 = 2`. `η∞ = 1/2`.
5. `d₁ = 2`, `d₂ = 0 + 0 + 1 = 1`. `η_c = max(0/2, 1/1) = 1`.

`η∞` went from `1/2000` to `1/2`, a factor of 1000, by rewriting one equation in different units. `η_c` stayed at 1.

*Forward error and conditioning.* The exact solution is `(1, 1)`; the forward error of `(1, 0)` is 1 (100%). Before scaling, `A⁻¹ = diag(1, 1000)`, so `κ∞ = 1·1000 = 1000`. The product `κ∞ · η∞ = 1000/2000 = 1/2` alone does not bound the forward error 1. The simultaneous-perturbation bound derived next includes `1 + ‖x̂‖∞/‖x‖∞ = 2`, giving `1000·(1/2000)·2 = 1`.

**In Python, line by line.**

<!-- run:068-19 -->
```python
from fractions import Fraction as F

def both_errors(A, b, x_hat):
    n = len(b)
    r = [b[i] - sum(A[i][j] * x_hat[j] for j in range(n)) for i in range(n)]
    norm_A = max(sum(abs(v) for v in row) for row in A)
    D = norm_A * max(abs(v) for v in x_hat) + max(abs(v) for v in b)
    d = [sum(abs(A[i][j]) * abs(x_hat[j]) for j in range(n)) + abs(b[i]) for i in range(n)]
    eta_inf = max(abs(v) for v in r) / D if D else F(0)
    eta_c = max((abs(r[i]) / d[i] if d[i] else F(0)) for i in range(n))
    return r, D, d, eta_inf, eta_c

eps = F(1, 1000)
x_hat = [F(1), F(0)]
for name, A, b in [("before scaling", [[F(1), F(0)], [F(0), eps]], [F(1), eps]),
                   ("after scaling ", [[F(1), F(0)], [F(0), F(1)]], [F(1), F(1)])]:
    r, D, d, eta_inf, eta_c = both_errors(A, b, x_hat)
    print(name, " r =", [str(v) for v in r], " D =", D, " d =", [str(v) for v in d],
          " eta_inf =", eta_inf, " eta_c =", eta_c)
```
<!-- out:068-19 -->
```text
before scaling  r = ['0', '1/1000']  D = 2  d = ['2', '1/1000']  eta_inf = 1/2000  eta_c = 1
after scaling   r = ['0', '1']  D = 2  d = ['2', '1']  eta_inf = 1/2  eta_c = 1
```

The two rows are the hand calculation: `eta_inf = 1/2000` and `eta_c = 1` before scaling; `1/2` and `1` after.

**Common mistake.** Treating "backward error `10⁻¹²`" as a complete statement. It is complete only with its model: normwise or componentwise, perturbing A only or A and b, in which norm. The lesson's program for this example uses `ε = 10⁻¹²` and gets a normwise value of `5·10⁻¹³` for a vector that has one of its two coordinates entirely wrong.

**Why a researcher cares.** Features and equations in machine-learning systems routinely live on scales that differ by many orders of magnitude (a learning-rate schedule in `10⁻⁵`, token counts in `10⁶`, logits of size 10). A global residual norm is dominated by the largest-scale rows. If the small-scale rows matter, measure them on their own scale or rescale the system first.

## Conditioning converts a specified residual into a forward bound

For nonsingular A let x be the exact solution of Ax=b. Then `A(x−x̂)=r`, giving

```text
‖x−x̂‖∞≤‖A⁻¹‖∞‖r‖∞.
```

If b≠0, then x≠0 and `‖b‖∞≤‖A‖∞‖x‖∞`, so

```text
‖x−x̂‖∞/‖x‖∞≤κ∞(A) ‖r‖∞/‖b‖∞.
```

This is an exact bound for the same specified stored-input problem if those stored values are treated as real numbers. It requires a reliable residual and a condition-number bound. An approximate floating-point residual can hide small discrepancies through cancellation, and an approximate inverse norm is not automatically a certified upper bound.

For general perturbations to both A and b, stronger forward bounds involve the size of A⁻¹E and a condition ensuring I+A⁻¹E remains invertible. We do not substitute η_c or η∞ into this displayed residual formula without deriving the needed relation. Input conditioning, elimination growth, and diagnostic rounding remain distinct.

### Step by step: forward error, backward error and condition number on one system, tied by one inequality

**Say it aloud.** `‖x − x̂‖∞ ≤ ‖A⁻¹‖∞‖r‖∞`: "the error in x is at most the norm of A inverse times the norm of the residual." `κ∞(A) = ‖A‖∞‖A⁻¹‖∞`: "kappa infinity of A is the norm of A times the norm of A inverse." The relative bound: "the relative error is at most kappa times the relative residual."

**How to think about it.** Three numbers describe a computed solution, and they answer three different questions.

- **Forward error**: how far is x̂ from the true x? This is what you want to know, and it needs the true x, which you do not have.
- **Backward error** (or residual): how badly does x̂ miss the equations? This you can compute.
- **Condition number**: how much can the solution move when the equations are changed a little? This is a property of A alone, independent of any algorithm.

The link is one line of algebra. Since `Ax = b` and `r = b − Ax̂`, subtracting gives `A(x − x̂) = r`: **the error is the solution of the same system with the residual as right-hand side.** So `x − x̂ = A⁻¹r`, and the size of `A⁻¹` decides how much a small residual can hide. If `A⁻¹` is large, a tiny residual is compatible with a large error.

Higham's note on backward error states the rule of thumb: the forward error is at most roughly the condition number times the backward error. The inequality below is an exact version of it.

**By hand, every step.** Same system once more: `A = [[1, 1], [1, 1.01]]`, `b = (2, 2.01)`, `x = (1, 1)`, `x̂ = (2, 0)`, `r = (0, 0.01)`, `η∞ = 1/603`.

1. *Forward error.* `x − x̂ = (1 − 2, 1 − 0) = (−1, 1)`. `‖x − x̂‖∞ = 1`. `‖x‖∞ = 1`. Relative forward error: `1/1 = 1`, that is, 100%.
2. *The inverse.* `det A = 1·1.01 − 1·1 = 0.01`. For a 2-by-2 matrix `[[p, q], [s, t]]` the inverse is `(1/det)·[[t, −q], [−s, p]]`: swap the diagonal entries, negate the other two, divide by the determinant. So `A⁻¹ = 100·[[1.01, −1], [−1, 1]] = [[101, −100], [−100, 100]]`. Verify by multiplying: row 1 of `A·A⁻¹` is `(1·101 + 1·(−100), 1·(−100) + 1·100) = (1, 0)`; row 2 is `(1·101 + 1.01·(−100), 1·(−100) + 1.01·100) = (0, 1)`.
3. *Check the error equation.* `A⁻¹r = (101·0 − 100·0.01, −100·0 + 100·0.01) = (−1, 1)`. This is `x − x̂` from step 1. The residual `0.01` was multiplied by 100.
4. *Norms.* `‖A‖∞ = 2.01`. `‖A⁻¹‖∞ = max(101 + 100, 100 + 100) = 201`.
5. *Condition number.* `κ∞ = 2.01 · 201 = 404.01`.
6. *Relative residual.* `‖r‖∞/‖b‖∞ = 0.01/2.01 = 1/201 ≈ 0.005`.
7. *The bound.* `κ∞ · ‖r‖∞/‖b‖∞ = 404.01/201 = 2.01`.
8. *The inequality.* Forward error `1 ≤ 2.01`. It holds.

Read the three numbers together: the equations are missed by half a percent (step 6), the condition number is about 400 (step 5), so the solution may be wrong by up to `400 × 0.5% = 200%` (step 7), and it is in fact wrong by 100% (step 1).

*The same inequality written with η∞.* The lesson warns against substituting `η∞` into the residual bound without a derivation. Here is the derivation, one move per line.

```text
‖x − x̂‖ ≤ ‖A⁻¹‖ ‖r‖                               (the error equation, step 3)
‖r‖ = η∞ (‖A‖‖x̂‖ + ‖b‖)                           (the definition of η∞, rearranged)
‖b‖ = ‖Ax‖ ≤ ‖A‖‖x‖                               (the norm inequality)
so ‖r‖ ≤ η∞ ‖A‖ (‖x̂‖ + ‖x‖)
so ‖x − x̂‖ ≤ ‖A⁻¹‖‖A‖ η∞ (‖x̂‖ + ‖x‖) = κ∞ η∞ (‖x̂‖ + ‖x‖)
divide by ‖x‖:      ‖x − x̂‖/‖x‖ ≤ κ∞ · η∞ · (1 + ‖x̂‖/‖x‖)
```

All norms are infinity norms. In words: **forward error ≤ condition number × backward error × (1 + ‖x̂‖/‖x‖)**, and the last factor is about 2 whenever x̂ is a reasonable approximation. With the numbers: `404.01 × (1/603) × (1 + 2/1) = 404.01 × 3/603 = 2.01`, and `1 ≤ 2.01`.

**In Python, line by line.** All of the above in exact fractions.

<!-- run:068-20 -->
```python
from fractions import Fraction as F

A = [[F(1), F(1)], [F(1), F(101, 100)]]
b = [F(2), F(201, 100)]
x = [F(1), F(1)]                          # the exact solution
x_hat = [F(2), F(0)]                      # the trial vector

det = A[0][0] * A[1][1] - A[0][1] * A[1][0]
A_inv = [[A[1][1] / det, -A[0][1] / det], [-A[1][0] / det, A[0][0] / det]]
inf_norm = lambda M: max(sum(abs(t) for t in row) for row in M)
vec_norm = lambda v: max(abs(t) for t in v)

r = [b[i] - sum(A[i][j] * x_hat[j] for j in range(2)) for i in range(2)]
kappa = inf_norm(A) * inf_norm(A_inv)
forward = vec_norm([x[i] - x_hat[i] for i in range(2)]) / vec_norm(x)
relative_residual = vec_norm(r) / vec_norm(b)

print("det =", det, "  A_inv =", [[str(t) for t in row] for row in A_inv])
print("||A|| =", inf_norm(A), "  ||A_inv|| =", inf_norm(A_inv), "  kappa_inf =", kappa, "=", float(kappa))
print("forward error  ||x - x_hat|| / ||x|| =", forward)
print("relative residual  ||r|| / ||b||     =", relative_residual, "=", float(relative_residual))
print("bound  kappa * ||r|| / ||b||         =", kappa * relative_residual, "=", float(kappa * relative_residual))
print("forward error <= bound:", forward <= kappa * relative_residual)
print("absolute form: ||x - x_hat|| =", vec_norm([x[i] - x_hat[i] for i in range(2)]),
      " <= ||A_inv|| ||r|| =", inf_norm(A_inv) * vec_norm(r))

# One inequality that ties all three numbers together (derived in the text):
eta = vec_norm(r) / (inf_norm(A) * vec_norm(x_hat) + vec_norm(b))
tie = kappa * eta * (1 + vec_norm(x_hat) / vec_norm(x))
print("eta_inf =", eta, "  kappa * eta_inf * (1 + ||x_hat||/||x||) =", tie, "=", float(tie))
print("forward error <= kappa * eta_inf * (1 + ||x_hat||/||x||):", forward <= tie)
```
<!-- out:068-20 -->
```text
det = 1/100   A_inv = [['101', '-100'], ['-100', '100']]
||A|| = 201/100   ||A_inv|| = 201   kappa_inf = 40401/100 = 404.01
forward error  ||x - x_hat|| / ||x|| = 1
relative residual  ||r|| / ||b||     = 1/201 = 0.004975124378109453
bound  kappa * ||r|| / ||b||         = 201/100 = 2.01
forward error <= bound: True
absolute form: ||x - x_hat|| = 1  <= ||A_inv|| ||r|| = 201/100
eta_inf = 1/603   kappa * eta_inf * (1 + ||x_hat||/||x||) = 201/100 = 2.01
forward error <= kappa * eta_inf * (1 + ||x_hat||/||x||): True
```

The exact inverse routine below starts from `[H | I]`. Each row operation is left multiplication by an invertible elementary matrix. If their product is M, the augmented matrix becomes `[MH | M]`. Gauss–Jordan elimination makes the left block I, so `MH = I`, and nonsingularity gives `M = H⁻¹`. Thus the right block is the inverse. For example, reducing `[[2, 1], [1, 1]]` beside I gives right block `[[1, −1], [−1, 2]]`; multiplying it by the starting matrix gives I.

Then the same inequality on a family of real computations. The Hilbert matrix has entries `H_ij = 1/(i + j − 1)` (with i and j counted from 1); it is a standard example of a matrix whose condition number grows very fast with its size. For each n the program solves `Hx = b` with `np.linalg.solve`, then computes in exact rational arithmetic, for the stored floats: the true solution, the residual, the condition number, the backward error, the forward error, and both bounds.

<!-- run:068-21 -->
```python
from fractions import Fraction as F
import numpy as np

def exact_inverse(M):
    """Gauss-Jordan in rational arithmetic."""
    n = len(M)
    T = [list(row) + [F(int(i == j)) for j in range(n)] for i, row in enumerate(M)]
    for k in range(n):
        p = next(i for i in range(k, n) if T[i][k] != 0)
        T[k], T[p] = T[p], T[k]
        T[k] = [t / T[k][k] for t in T[k]]
        for i in range(n):
            if i != k:
                T[i] = [a - T[i][k] * c for a, c in zip(T[i], T[k])]
    return [row[n:] for row in T]

inf_norm = lambda M: max(sum(abs(t) for t in row) for row in M)
vec_norm = lambda v: max(abs(t) for t in v)

print("  n   kappa_inf    backward eta   forward error   kappa*||r||/||b||   kappa*eta*(1+||xh||/||x||)   both hold")
for n in range(2, 13):
    H = np.array([[1.0 / (i + j + 1) for j in range(n)] for i in range(n)])     # Hilbert matrix, as stored
    b = H @ np.ones(n)
    x_hat = np.linalg.solve(H, b)
    He = [[F(float(t)) for t in row] for row in H]                              # the stored floats, exactly
    be = [F(float(t)) for t in b]
    xe = [F(float(t)) for t in x_hat]
    H_inv = exact_inverse(He)
    x = [sum(H_inv[i][j] * be[j] for j in range(n)) for i in range(n)]          # exact solution of the stored system
    r = [be[i] - sum(He[i][j] * xe[j] for j in range(n)) for i in range(n)]     # exact residual
    kappa = inf_norm(He) * inf_norm(H_inv)
    eta = vec_norm(r) / (inf_norm(He) * vec_norm(xe) + vec_norm(be))
    forward = vec_norm([x[i] - xe[i] for i in range(n)]) / vec_norm(x)
    bound = kappa * vec_norm(r) / vec_norm(be)
    tie = kappa * eta * (1 + vec_norm(xe) / vec_norm(x))
    print(f" {n:2d}   {float(kappa):9.2e}    {float(eta):9.2e}      {float(forward):9.2e}       {float(bound):9.2e}              {float(tie):9.2e}            {forward <= bound and forward <= tie}")
print("unit roundoff u =", 2.0 ** -53)
```
<!-- out:068-21 -->
```text
  n   kappa_inf    backward eta   forward error   kappa*||r||/||b||   kappa*eta*(1+||xh||/||x||)   both hold
  2    2.70e+01     3.70e-17       1.11e-16        2.00e-15               2.00e-15            True
  3    7.48e+02     1.51e-17       1.33e-15        2.26e-14               2.26e-14            True
  4    2.84e+04     8.88e-18       1.16e-13        5.04e-13               5.04e-13            True
  5    9.44e+05     3.00e-17       3.12e-13        5.66e-11               5.66e-11            True
  6    2.91e+07     6.91e-17       1.05e-10        4.02e-09               4.02e-09            True
  7    9.85e+08     5.02e-17       3.66e-09        9.89e-08               9.89e-08            True
  8    3.39e+10     9.03e-17       4.12e-09        6.11e-06               6.11e-06            True
  9    1.10e+12     1.41e-17       1.81e-06        3.10e-05               3.10e-05            True
 10    3.54e+13     9.31e-17       1.12e-04        6.58e-03               6.58e-03            True
 11    1.23e+15     3.95e-17       9.21e-04        9.74e-02               9.73e-02            True
 12    4.04e+16     7.29e-17       1.35e-02        6.59e+00               5.86e+00            True
unit roundoff u = 1.1102230246251565e-16
```

Read the columns from left to right.

- `kappa_inf` grows from 27 to `4·10¹⁶`.
- `backward eta` stays below `10⁻¹⁶`, under one unit roundoff, in every row (between `9·10⁻¹⁸` and `9·10⁻¹⁷` in this output): **the solver does its job equally well on every one of these problems**, in the sense that x̂ exactly solves a system within one unit roundoff of the stored one.
- `forward error` grows from `1.1·10⁻¹⁶` to `1.4·10⁻²` in this output: at n = 12 only about two digits of the answer are right.
- Both bounds exceed the forward error in every row (`both hold: True`), by a factor between about 4 and 1500 in this output.

**On another machine.** The columns `backward eta`, `forward error` and the two bounds, from n = 3 on, belong to the machine that printed this table: an x86_64 processor (the 64-bit Intel and AMD family), on 2026-12-08. Why another processor prints other numbers there, step by step. (1) `H @ np.ones(n)` and `np.linalg.solve` are sums of products done by a compiled library whose inner loops are written separately for each processor family; another processor may add the same products in another order, or do a product and a sum as one fused multiply-add (`a·b + c` rounded once instead of twice). (2) Each operation rounds, so a different order gives a different `b` and a different x̂ in the last bits; the backward error, a quantity of a few rounding errors, changes with them. (3) For each stored system, relative forward error is bounded by `κ∞‖r‖∞/‖b‖∞`, using its exact residual. In terms of the table's simultaneous backward error, the bound is `κ∞η∞(1 + ‖x̂‖∞/‖x‖∞)`, as derived above. The condition number reaches `4·10¹⁶` at n = 12, so last-bit changes can permit substantial forward error; the bound does not require that error to occur. On 2026-12-08 an aarch64 processor (the 64-bit ARM family), with the same NumPy version, printed for example:

| n | `kappa_inf` | backward eta, x86_64 | backward eta, aarch64 | forward error, x86_64 | forward error, aarch64 |
|---|---|---|---|---|---|
| 3 | `7.48e+02` | `1.51e-17` | `2.52e-18` | `1.33e-15` | `1.67e-15` |
| 8 | `3.39e+10` | `9.03e-17` | `7.93e-17` | `4.12e-09` | `7.32e-08` |
| 12 | `4.04e+16` | `7.29e-17` | `1.42e-17` | `1.35e-02` | `9.26e-02` |

with `True` in the last column of every row and the same `kappa_inf` column. What is the same on both machines: the backward error stays below `10⁻¹⁶` in every row; the forward error grows with κ by fourteen or more powers of ten; both bounds hold in every row. What does not carry over: the range `9·10⁻¹⁸` to `9·10⁻¹⁷` (the aarch64 run has `2.52e-18` at n = 3); "two digits right" at n = 12 (the aarch64 forward error `9.26e-02` leaves about one); and the factor "between about 4 and 1500", which is between about 2.3 and 80 on the aarch64 run. That is why those three statements above now say "in this output". The "Common mistake" below reads the x86_64 row n = 12: there the forward error is `10⁻²`; on the aarch64 run it is close to `10⁻¹`, and the argument is the same.

![Log-log plot of Hilbert-system errors against condition number: backward errors remain near rounding scale, forward errors grow overall, and every forward error remains below its residual-based bound](../../figures/068_error_triangle.png)

**Picture.** Read the horizontal axis as `κ∞` and the vertical axis as relative error, both on logarithmic scales. Blue circles with a dashed line show backward errors near rounding scale. Orange-red squares show forward errors that grow overall as κ increases. Grey triangles show the residual-based bound above every forward error. The dotted `u·κ` line is a scale guide, not an equality or a lower bound. The plotted points record one machine's run; the two machines agree on these trends, not on individual error values or the gap at each point.

**Common mistake.** Treating the forward error of about `10⁻²` as either proof of a broken solver or proof that no solver can improve it. The small backward error says x̂ exactly solves a nearby stored-input problem. The large condition number permits substantial forward error; it does not force this particular error. For the same stored n = 12 system, rounding each coordinate of the rational reference once to float64 gives relative forward error about `6.78·10⁻¹⁷`, versus `1.35·10⁻²` for this solve. That is a storage-accuracy comparison, not a cheap replacement algorithm. Here `κ∞u ≈ 4.49`; this upper-bound scale does not specify a number of correct digits. Errors introduced before storing the data are a separate comparison.

**Why a researcher cares.** This is the diagnostic to run when a linear solve inside a larger method gives suspicious numbers. Compute the backward error (cheap, needs no reference). If it is near u, the solve has small backward error for this input; estimate κ before judging forward accuracy. A large κ motivates testing higher precision or a justified regularization, rescaling or reformulation. A large backward error calls for checking the algorithm, input range and diagnostic arithmetic; another algorithm can help, but its success must be measured. [Chapter 17, section 17.8](../../../tutorial/17_linear_algebra_deeper.md) defines the condition number as `σ₁/σ_min`, measures `κ = 44.4` for one GPT-2 weight matrix, and describes what a large κ does to gradient descent: "a long narrow valley".

## Python: exact pivot bookkeeping and both triangular solves

The next block implements the three-by-three worked example using `Fraction`. `u` starts as owned row copies; `l` starts as an identity matrix; `perm` starts as the original row order. `max(..., key=...)` returns the first index attaining a maximal key, implementing the stated tie rule. Only earlier L columns exchange at a later swap. `range(n-1,-1,-1)` visits the last index down through zero for back substitution.

Predict the row order, factors, y, and x first. The multiplication check uses the original rows selected by perm, so it detects a prefix-swap error rather than only repeating the solve's equations.

```python
from fractions import Fraction as F

a = [[F(x) for x in row] for row in [[2, 1, 1], [4, -6, 0], [-2, 9, 2]]]
b = [F(3), F(16), F(-14)]
n = len(a)
u = [row.copy() for row in a]
l = [[F(int(i == j)) for j in range(n)] for i in range(n)]
perm = list(range(n))
for k in range(n):
    pivot = max(range(k, n), key=lambda i: abs(u[i][k]))
    if u[pivot][k] == 0:
        raise ValueError("zero pivot")
    if pivot != k:
        u[k], u[pivot] = u[pivot], u[k]
        perm[k], perm[pivot] = perm[pivot], perm[k]
        for j in range(k):
            l[k][j], l[pivot][j] = l[pivot][j], l[k][j]
    for i in range(k + 1, n):
        l[i][k] = u[i][k] / u[k][k]
        for j in range(k + 1, n):
            u[i][j] -= l[i][k] * u[k][j]
        u[i][k] = F(0)

product = [[sum(l[i][k] * u[k][j] for k in range(n))
            for j in range(n)] for i in range(n)]
y = [F(0)] * n
x = [F(0)] * n
for i in range(n):
    y[i] = b[perm[i]] - sum(l[i][j] * y[j] for j in range(i))
for i in range(n - 1, -1, -1):
    x[i] = (y[i] - sum(u[i][j] * x[j] for j in range(i + 1, n))) / u[i][i]

print("row order", [i + 1 for i in perm])
print("L", [[str(t) for t in row] for row in l])
print("U", [[str(t) for t in row] for row in u])
print("PA equals LU", product == [a[i] for i in perm])
print("forward y", [str(t) for t in y])
print("solution x", [str(t) for t in x])
print("original equations", [sum(row[j] * x[j] for j in range(n)) for row in a] == b)
```

Expected output:

```text
row order [2, 3, 1]
L [['1', '0', '0'], ['-1/2', '1', '0'], ['1/2', '2/3', '1']]
U [['4', '-6', '0'], ['0', '6', '2'], ['0', '0', '-1/3']]
PA equals LU True
forward y ['16', '-6', '-1']
solution x ['1', '-2', '3']
original equations True
```

This exact teaching code accepts the supplied square matrix; it is not a general validated input API. A numerical library must separately check shapes, allowed dtypes, finiteness, ownership, scaling, pivot rejection, and supported rank. Python `Fraction` calculations also have growing integer costs and do not model float64 rounding.

### Step by step: reading the program one line at a time

**Say it aloud.** `max(range(k, n), key=lambda i: abs(u[i][k]))`: "among the row numbers k up to n minus one, return the one whose entry in column k has the largest absolute value; on a tie, the first." `l[k][j], l[pivot][j] = l[pivot][j], l[k][j]`: "exchange these two entries of l."

**How to think about it.** The program is the worked example with nothing added. Match each block to a sentence of the mathematics:

| Lines | What they do | Where it was derived |
| --- | --- | --- |
| `u = [row.copy() for row in a]` | a separate copy of A to overwrite; `a` stays intact for the final check | (lesson 033: copying a list of lists needs a copy of each row) |
| `l = [[F(int(i == j)) …]]` | L starts as the identity | "Earlier L prefixes" |
| `perm = list(range(n))` | the row order starts as `[0, 1, 2]` | "Partial pivoting" |
| `pivot = max(…)` | search column k from row k down | "Partial pivoting" |
| `if u[pivot][k] == 0: raise` | the whole active column is zero: singular | "Partial pivoting", last paragraph |
| the three swaps | rows of u, entries of perm, the first k entries of two rows of l | "Earlier L prefixes" |
| `l[i][k] = u[i][k] / u[k][k]` | the multiplier | "Exact elimination" |
| `u[i][j] -= l[i][k] * u[k][j]` | the row update, for columns right of k | "Exact elimination" |
| `u[i][k] = F(0)` | the eliminated entry, set to its known value | |
| `y[i] = b[perm[i]] − …` | forward substitution on `Pb` | "Triangular equations" |
| `x[i] = (y[i] − …) / u[i][i]` | back substitution | "Triangular equations" |

The traced run of this program, with a print after every step, is snippet 068-07 above.

**In Python, line by line.** Four small language points the program depends on, each shown by itself.

<!-- run:068-36 -->
```python
rows = [2, 4, -2]
print("largest magnitude, first winner :", max(range(3), key=lambda i: abs(rows[i])))

ties = [1, -1, -1, -1]                      # the first column of W_4: every magnitude is 1
print("all magnitudes equal            :", max(range(4), key=lambda i: abs(ties[i])))

# A different tie rule gives a different (still valid) elimination path.
last = max(reversed(range(4)), key=lambda i: abs(ties[i]))
print("the same search, last winner    :", last)

print("range(3, -1, -1) visits         :", list(range(3, -1, -1)))
identity = [[int(i == j) for j in range(3)] for i in range(3)]
print("int(i == j) builds the identity :", identity)
shared = [[0] * 2] * 2                      # NOT two rows: the same row object twice
shared[0][0] = 7
print("the [[0]*2]*2 trap              :", shared)
```
<!-- out:068-36 -->
```text
largest magnitude, first winner : 1
all magnitudes equal            : 0
the same search, last winner    : 3
range(3, -1, -1) visits         : [3, 2, 1, 0]
int(i == j) builds the identity : [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
the [[0]*2]*2 trap              : [[7, 0], [7, 0]]
```

1. `max(..., key=...)` returns the **first** index with the largest key: for `[2, 4, −2]` it returns 1.
2. When every magnitude is equal it returns the first, 0. That is the tie rule under which `W₄` needs no exchanges.
3. Searching the reversed range returns the last winner, 3. A different tie rule is a different algorithm with a different (still valid) factorization.
4. `range(3, −1, −1)` is `3, 2, 1, 0`.
5. `int(i == j)` turns `True`/`False` into `1`/`0`.
6. The last line is a trap the program avoids: `[[0] * 2] * 2` makes one row and refers to it twice, so changing one entry changes "both rows". The program builds each row with its own inner comprehension.

**Common mistake.** Checking the result with `product == a` instead of `product == [a[i] for i in perm]`. The factorization is of `PA`. Comparing `LU` with A in its original order would report `False` for a correct factorization whenever any exchange happened.

## Python: growth and conditioning can be different sizes

For W₄ the exact infinity condition number is four while the exact elimination growth factor is eight. The supplied inverse is an independently checkable mathematical certificate for this small matrix; it is not an instruction to compute inverses for numerical solves. Multiplication verifies every inverse column, and row sums determine both norms.

```python
from fractions import Fraction as F

n = 4
w = [[F(1 if j == n - 1 or i == j else -1 if i > j else 0)
      for j in range(n)] for i in range(n)]
l = [[F(1 if i == j else -1 if i > j else 0)
      for j in range(n)] for i in range(n)]
u = [[F(2**i if j == n - 1 else 1 if i == j else 0)
      for j in range(n)] for i in range(n)]
inverse = [[F(1, 2), F(-1, 4), F(-1, 8), F(-1, 8)],
           [F(0), F(1, 2), F(-1, 4), F(-1, 4)],
           [F(0), F(0), F(1, 2), F(-1, 2)],
           [F(1, 2), F(1, 4), F(1, 8), F(1, 8)]]
def multiply(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(n))
             for j in range(n)] for i in range(n)]
def matrix_inf(a):
    return max(sum(abs(x) for x in row) for row in a)
identity = [[F(int(i == j)) for j in range(n)] for i in range(n)]
print("W equals LU", multiply(l, u) == w)
print("U last column", [str(row[-1]) for row in u])
print("growth", max(abs(x) for row in u for x in row))
print("inverse verified", multiply(w, inverse) == identity)
print("matrix infinity norm", matrix_inf(w))
print("inverse infinity norm", matrix_inf(inverse))
print("condition number", matrix_inf(w) * matrix_inf(inverse))
```

Expected output:

```text
W equals LU True
U last column ['1', '2', '4', '8']
growth 8
inverse verified True
matrix infinity norm 4
inverse infinity norm 1
condition number 4
```

Growth and conditioning are different functions of the matrix and algorithm. This one case proves they are not identical, without establishing that the condition number stays small for every growth-producing family or that growth alone forces a bad solve.

### Step by step: growth 8, condition number 4, and what happens for larger n

**Say it aloud.** "For W four, the growth factor is eight and the condition number is four." "The inverse is verified by multiplying it by W and getting the identity."

**How to think about it.** The program is a counterexample, and it is built to be checkable by hand. It does not compute L, U or the inverse; it **states** them and verifies each by multiplication. A stated inverse that passes `W × inverse = I` is a certificate: you do not need to trust the method that found it.

Growth is read from U (its last column is 1, 2, 4, 8). The condition number is read from row sums of W and of its inverse.

**By hand, every step.**

1. Row sums of `W₄`: `|1| + 0 + 0 + |1| = 2`, then `1 + 1 + 0 + 1 = 3`, then `1 + 1 + 1 + 1 = 4`, then `4`. `‖W₄‖∞ = 4`.
2. Row sums of the stated inverse: row 1 is `1/2 + 1/4 + 1/8 + 1/8 = 1`; row 2 is `0 + 1/2 + 1/4 + 1/4 = 1`; row 3 is `0 + 0 + 1/2 + 1/2 = 1`; row 4 is `1/2 + 1/4 + 1/8 + 1/8 = 1`. `‖W₄⁻¹‖∞ = 1`.
3. `κ∞ = 4 · 1 = 4`.
4. Verify one row of `W × inverse`. Row 1 of W is `(1, 0, 0, 1)`, so row 1 of the product is (row 1 of the inverse) + (row 4 of the inverse) `= (1/2, −1/4, −1/8, −1/8) + (1/2, 1/4, 1/8, 1/8) = (1, 0, 0, 0)`. That is row 1 of the identity.
5. Growth: the largest entry of U is 8 and the largest entry of W is 1, so `ρ = 8`.

**In Python, line by line.** The lesson's program handles n = 4. The run below computes the exact inverse by Gauss–Jordan elimination in fractions for several n, to see the pattern.

<!-- run:068-22 -->
```python
from fractions import Fraction as F

def wilkinson(n):
    return [[F(1 if (i == j or j == n - 1) else (-1 if i > j else 0)) for j in range(n)] for i in range(n)]

def inverse(M):
    n = len(M)
    T = [list(row) + [F(int(i == j)) for j in range(n)] for i, row in enumerate(M)]
    for k in range(n):
        p = next(i for i in range(k, n) if T[i][k] != 0)
        T[k], T[p] = T[p], T[k]
        T[k] = [t / T[k][k] for t in T[k]]
        for i in range(n):
            if i != k:
                T[i] = [a - T[i][k] * c for a, c in zip(T[i], T[k])]
    return [row[n:] for row in T]

norm = lambda M: max(sum(abs(t) for t in row) for row in M)
print("  n   growth 2^(n-1)   ||W||_inf   ||W^-1||_inf   kappa_inf")
for n in [2, 4, 8, 16, 32]:
    W = wilkinson(n)
    W_inv = inverse(W)
    print(f" {n:2d}   {2 ** (n - 1):14d}   {str(norm(W)):>9}   {str(norm(W_inv)):>12}   {str(norm(W) * norm(W_inv)):>9}")
print("first row of the inverse of W_4:", [str(t) for t in inverse(wilkinson(4))[0]])
```
<!-- out:068-22 -->
```text
  n   growth 2^(n-1)   ||W||_inf   ||W^-1||_inf   kappa_inf
  2                2           2              1           2
  4                8           4              1           4
  8              128           8              1           8
 16            32768          16              1          16
 32       2147483648          32              1          32
first row of the inverse of W_4: ['1/2', '-1/4', '-1/8', '-1/8']
```

For every n tried, `‖W_n⁻¹‖∞ = 1` and `κ∞ = n`, while the growth is `2^(n−1)`. At n = 32 the condition number is 32 and the growth factor is over two billion. (This table is a computation for five sizes; it suggests `κ∞(W_n) = n` in general and does not prove it.)

**Common mistake.** Using the growth factor as a stand-in for the condition number, or the reverse. The Hilbert matrix of the previous section is the opposite case: no remarkable growth and an enormous κ. All four combinations of small/large growth and small/large κ occur.

## Python: a normwise model can hide an entire small row

This block keeps the residual and both error formulas rational. It evaluates the same trial vector before and after scaling one equation, with no reference solve and no tolerance needed.

```python
from fractions import Fraction as F

eps = F(1, 10**12)
x = [F(1), F(0)]
def errors(a, b):
    residual = [b[i] - sum(a[i][j] * x[j] for j in range(2)) for i in range(2)]
    norm_a = max(sum(abs(t) for t in row) for row in a)
    norm_x = max(abs(t) for t in x)
    norm_b = max(abs(t) for t in b)
    norm_r = max(abs(t) for t in residual)
    d = [sum(abs(a[i][j]) * abs(x[j]) for j in range(2)) + abs(b[i])
         for i in range(2)]
    ratios = [abs(residual[i]) / d[i] if d[i] else F(0) for i in range(2)]
    return norm_r / (norm_a * norm_x + norm_b), max(ratios)

before = errors([[F(1), F(0)], [F(0), eps]], [F(1), eps])
after = errors([[F(1), F(0)], [F(0), F(1)]], [F(1), F(1)])
print("before normwise", before[0])
print("before componentwise", before[1])
print("after normwise", after[0])
print("after componentwise", after[1])
print("componentwise unchanged", before[1] == after[1])
```

Expected output:

```text
before normwise 1/2000000000000
before componentwise 1
after normwise 1/2
after componentwise 1
componentwise unchanged True
```

The denominator policy in this small function handles zero component rows according to the exact proof. A broader interface must also handle a zero global denominator and invalid input values explicitly.

### Step by step: the function `errors`, one line at a time

**Say it aloud.** "Before scaling: normwise one over two trillion, componentwise one. After scaling: normwise one half, componentwise one."

**How to think about it.** The function `errors(a, b)` computes both backward errors of the fixed trial vector `x = (1, 0)` for whatever system it is given. It is called twice: on `diag(1, ε)` and on the identity (the same equations after dividing the second by ε). Nothing is solved, and no floating point is used, so the output is exact.

Line by line:

- `residual = [b[i] − sum(a[i][j] * x[j] …)]` is `r = b − Ax̂`.
- `norm_a = max(sum(abs(t) for t in row) for row in a)` is the largest absolute row sum.
- `norm_x`, `norm_b`, `norm_r` are largest absolute entries.
- `d = [… + abs(b[i]) …]` is the componentwise denominator `d_i`.
- `ratios = [abs(residual[i]) / d[i] if d[i] else F(0) …]` divides only when `d_i` is nonzero.
- The function returns the pair `(η∞, η_c)`.

**By hand, every step.** With `ε = 10⁻¹²` the arithmetic is that of the worked example above, with `10⁻¹²` in place of `1/1000`:

1. Before: `r = (0, 10⁻¹²)`, `D = 2`, `η∞ = 10⁻¹²/2 = 1/(2·10¹²)`, printed as `1/2000000000000`. `d = (2, 10⁻¹²)`, `η_c = 1`.
2. After: `r = (0, 1)`, `D = 2`, `η∞ = 1/2`. `d = (2, 1)`, `η_c = 1`.

The printed output of the lesson's program matches these four values.

**Common mistake.** Feeding floats to a function like this and reading the result as exact. With floats, forming the dot product and then subtracting can introduce rounding. In the next section the dot-product sum `1 + 2⁻⁶⁰` rounds to 1; the final subtraction `1 − 1 = 0` is exact. The diagnostic loses the nonzero residual during the sum, before that subtraction. The program is exact because every input is a `Fraction`.

## Python: rounded input and rounded diagnostics remain visible limits

Use δ=2⁻⁶⁰, exactly representable in binary64. Forming the intended first observation 1+δ rounds it to one in the checked nearest-rounding environment. The stored-input exact solution is therefore `(1/(1−δ),(1−2δ)/(1−δ))`, not precisely (1,1). Its difference from (1,1) is tiny, while unpivoted elimination can miss the first parameter by about one.

The next comparison uses the same stored A,b for both rules. Partial pivoting's displayed zero residual is itself rounded; the exact residual of (1,1) for those stored inputs has first coordinate −δ. That zero therefore cannot be labeled a certified exact solve.

```python
delta = 2.0**-60
a = [[delta, 1.0], [1.0, 1.0]]
b = [1.0 + delta, 2.0]
print("first observation rounded to one", b[0] == 1.0)
for partial in [False, True]:
    rows = [row.copy() for row in a]
    rhs = b.copy()
    if partial and abs(rows[1][0]) > abs(rows[0][0]):
        rows[0], rows[1] = rows[1], rows[0]
        rhs[0], rhs[1] = rhs[1], rhs[0]
    multiplier = rows[1][0] / rows[0][0]
    rows[1][1] -= multiplier * rows[0][1]
    rhs[1] -= multiplier * rhs[0]
    x2 = rhs[1] / rows[1][1]
    x1 = (rhs[0] - rows[0][1] * x2) / rows[0][0]
    residual = [b[i] - (a[i][0] * x1 + a[i][1] * x2) for i in range(2)]
    print("partial" if partial else "unpivoted", "x", [x1, x2], "residual", residual)
```

Expected output:

```text
first observation rounded to one True
unpivoted x [0.0, 1.0] residual [0.0, 1.0]
partial x [1.0, 1.0] residual [0.0, 0.0]
```

This is a scoped execution demonstrating the predicted mechanism. It does not establish a universal accuracy ranking, a robust rank policy, or the arithmetic model for every finite input. The browser's δ control, Wilkinson family, and row-scale control explore these mechanisms separately.

### Step by step: a displayed zero that is not zero

**Say it aloud.** "Delta is two to the minus sixty. One plus delta is stored as one." "The displayed residual is zero, zero; the exact residual is minus delta, zero."

**How to think about it.** Three different problems are in play, and the section is careful to keep them apart.

1. The **intended** problem: `δx₁ + x₂ = 1 + δ`, `x₁ + x₂ = 2`, with solution exactly `(1, 1)`.
2. The **stored** problem: the same with right-hand side `1` in the first equation, because `1 + 2⁻⁶⁰` is not a float64 number and rounds to 1. Its exact solution is `(1/(1 − δ), (1 − 2δ)/(1 − δ))`, which differs from `(1, 1)` by about `δ ≈ 8.7·10⁻¹⁹`.
3. The **diagnosed** problem: when the program computes a residual in floats to check its answer, that computation rounds too.

The solver can only ever see problem 2. A residual check computed in floats sees problem 3.

**By hand, every step.** Solve the stored problem exactly. Subtract the first equation from the second: `(1 − δ)x₁ = 2 − 1 = 1`, so `x₁ = 1/(1 − δ)`. Then `x₂ = 2 − x₁ = (2 − 2δ − 1)/(1 − δ) = (1 − 2δ)/(1 − δ)`. For small δ, `1/(1 − δ) ≈ 1 + δ`, so `x₁ − 1 ≈ δ` and `x₂ − 1 ≈ −δ`.

Now the exact residual of the pivoted answer `(1, 1)` in the stored first equation: `1 − (δ·1 + 1·1) = −δ`. Not zero. In floats, `δ·1 + 1 = 2⁻⁶⁰ + 1` rounds to `1`, and `1 − 1 = 0`. The displayed residual is `0.0`.

**In Python, line by line.** The run computes both residuals for both answers: once in float arithmetic (what the lesson's program displays) and once in `Fraction` arithmetic on the same stored numbers.

<!-- run:068-23 -->
```python
from fractions import Fraction as F

delta = 2.0 ** -60
a = [[delta, 1.0], [1.0, 1.0]]
b = [1.0 + delta, 2.0]
d = F(delta)

# Exact solution of the STORED system  delta*x1 + x2 = 1,  x1 + x2 = 2.
x_exact = [1 / (1 - d), (1 - 2 * d) / (1 - d)]
print("exact x1 - 1 =", float(x_exact[0] - 1), "   exact x2 - 1 =", float(x_exact[1] - 1))

for name, x in [("unpivoted", [0.0, 1.0]), ("partial  ", [1.0, 1.0])]:
    shown = [b[i] - (a[i][0] * x[0] + a[i][1] * x[1]) for i in range(2)]                  # float arithmetic
    exact = [F(b[i]) - (F(a[i][0]) * F(x[0]) + F(a[i][1]) * F(x[1])) for i in range(2)]   # rational arithmetic
    error = max(abs(F(x[i]) - x_exact[i]) for i in range(2))
    print(name, " displayed residual", shown, "  exact residual", [float(t) for t in exact],
          "  exact error", float(error))
print("delta =", delta)
```
<!-- out:068-23 -->
```text
exact x1 - 1 = 8.673617379884035e-19    exact x2 - 1 = -8.673617379884035e-19
unpivoted  displayed residual [0.0, 1.0]   exact residual [0.0, 1.0]   exact error 1.0
partial    displayed residual [0.0, 0.0]   exact residual [-8.673617379884035e-19, 0.0]   exact error 8.673617379884035e-19
delta = 8.673617379884035e-19
```

For the pivoted answer the displayed residual is `[0.0, 0.0]` and the exact residual is `[-8.67e-19, 0.0]`; its exact error is `δ/(1 − δ) ≈ 8.67·10⁻¹⁹`, about δ. That error is far below anything float64 can represent near 1, so the answer `(1, 1)` is as good as float64 allows. It is still not "exactly solved", and the displayed zeros do not show that.

For the unpivoted answer both residuals are `[0.0, 1.0]`: equation 1 is satisfied and equation 2 is missed by 1, the situation drawn in the two-lines picture.

**Common mistake.** Writing `assert residual == [0.0, 0.0]` as a correctness test and concluding the solve is exact when it passes. A float residual of zero means "the residual is below what this float computation can see". For an exact-zero certificate, compute the residual exactly on the stored inputs, as this run does. Higher finite precision can improve a diagnostic, but a zero there is still rounded; a rigorous error bound is needed for a certified claim. The same example with `δ = 2⁻¹²⁰` has exact first residual `−2⁻¹²⁰` even though `1 + δ` rounds to 1 in a binary format with 113 significant bits.

**Why a researcher cares.** Reported metrics are computed with the same finite arithmetic as the thing they measure. A loss that prints as `0.0`, a gradient norm that prints as `0.0`, an "exact match" between two implementations: each is a statement about a rounded diagnostic. When a claim depends on something being exactly zero or exactly equal, check how the diagnostic itself was computed.

## Translation practice

Translate “we picked a large pivot” into a comparison restricted to one active column and a tie rule. Translate “the factorization is backward accurate” into a perturbation equation, a norm or entrywise scale, and the arithmetic assumptions. Translate “the residual is small” into a defined exact or measured residual, denominator, and reference problem.

Repair “partial pivoting makes the condition number small”: it chooses the elimination path; row permutation does not improve κ∞ of the original equations. Repair “multipliers at most one imply no growth”: W_n disproves it. Repair “normwise backward error of 10⁻¹² means every equation is accurate to twelve relative digits”: the row-scale example disproves that interpretation. Repair “a displayed zero residual proves the stored equations are solved exactly”: rounding in residual evaluation can hide an exact discrepancy.

## Exercises

1. Solve `L y=(2,5,1)` with `L=[[1,0,0],[2,1,0],[−1,3,1]]`, then solve `U x=y` with `U=[[2,1,0],[0,−1,2],[0,0,3]]`. Give each intermediate coordinate and check both products.
2. For the three-by-three worked example, multiply the supplied LU and verify the row order. What wrong second row would result if L's earlier multipliers were not swapped at the second pivot?
3. Prove the active-row swap invariant using S L Sᵀ. Explain why it swaps only earlier L prefixes, and why swapping entire L rows is incorrect.
4. For `A_δ=[[δ,1],[1,1]]`, derive unpivoted and partial-pivoting L,U for 0<δ<1. Compare multiplier sizes and the largest U entries as δ→0.
5. Prove |l_ik|≤1 in exact partial pivoting. Under the stated division model, replace that claim by a bound on computed multipliers. Identify why an overflow or underflow model failure invalidates that extension.
6. Derive the exact growth bound ρ≤2^(n−1). For W₅ with the first-row tie rule, give every last-column U entry, the growth, and every below-diagonal L entry. Does this force a large computed solution error?
7. Verify the given W₄ inverse by checking all rows of its product with W₄, then calculate κ∞. Compare this with growth and explain why they need not agree.
8. Prove the mixed direct/inverse rounding-factor lemma. For q=2 and u=.01, give the conservative interval for C and the γ₂ bound. Explain why qu<1 is necessary to use this expression.
9. Expand two sequential updates `z₁=(a−t₁(1+μ₁))(1+δ₁)`, `z₂=(z₁−t₂(1+μ₂))(1+δ₂)`. Solve for a and count factors in each coefficient. Add a final division and explain why the LU proof can use γ_n.
10. Derive a componentwise triangular-solve perturbation without dividing by any solution coordinate. What happens when one x̂_j is zero? Which model assumptions remain necessary?
11. Combine `PA+E_F=L̂Û`, `(L̂+E_L)ŷ=Pb`, and `(Û+E_U)x̂=ŷ`. Derive the constant 3g+g² entry by entry, assuming the three bounds in the lesson. Is the scale necessarily |A|?
12. For A=diag(1,10⁻⁶), b=(1,10⁻⁶), and x̂=(1,0), calculate η∞, η_c, κ∞, and relative forward error in the infinity norm. Then scale row two by 10⁶ and recalculate both backward errors.
13. Construct explicit perturbations attaining η_c for `A=[[2,0],[1,3]]`, b=(2,5), x̂=(1,1). Verify `(A+E)x̂=b+f` and entrywise relative bounds.
14. Explain the zero-denominator cases for both backward-error models. For A=0, b≠0, x̂ arbitrary, calculate η∞ and η_c on nonzero b rows. What is the allowed matrix perturbation in either model?
15. Prove the residual-to-forward bound in the infinity norm for nonsingular A and b≠0. Why does it require the exact residual of the same problem? Use the small-pivot Python example to show a displayed zero can fail that requirement.
16. Design a fair elimination experiment comparing pivoted and unpivoted rules. Specify identical stored inputs, an independent reference, factor and solve diagnostics, growth tracking, and failure cases. Explain what a finite passing experiment would still not establish.

## Worked solutions

1. Forward substitution gives y₁=2, y₂=5−2·2=1, y₃=1−(−1)·2−3·1=0. Back substitution gives x₃=0/3=0, x₂=(1−2·0)/(−1)=−1, x₁=(2−1·(−1))/2=3/2. Multiplying Ly gives (2,5,−2+3+0)=(2,5,1); Ux gives (3−1,1,0)=(2,1,0)=y. The negative U diagonal changes the sign of x₂ consistently and is not a failure.

2. Rows of LU are (4,−6,0), (−2,9,2), and (2,1,1), matching original rows two, three, one. If the first-column L coefficients stayed in their unswapped positions, row two would instead be `(1/2)(4,−6,0)+(0,6,2)=(2,3,2)`, failing the original-row identity. The solve might still produce plausible numbers, so checking only successful division would miss this algorithmic bug.

3. Starting from P_k A=L_k U_k and a swap S restricted to active rows, let P_new=S P_k, U_new=S U_k, L_new=S L_k Sᵀ. Since SᵀS=I, the new product is S L_k U_k=S P_k A. In the block L, S acts on L₂₁'s rows and conjugates the active identity to itself; the leading block is untouched. Thus stored prefixes follow row histories while the diagonal and future identity stay fixed. Swapping entire L rows would change that identity and no longer implement S L Sᵀ.

4. Unpivoted `L=[[1,0],[1/δ,1]]`, `U=[[δ,1],[0,1−1/δ]]`, P=I. The multiplier and final pivot magnitude grow like 1/δ. Pivoted P exchanges the rows, `L=[[1,0],[δ,1]]`, `U=[[1,1],[0,1−δ]]`. Its multiplier tends to zero and all U magnitudes are at most one for 0<δ<1. Both factorizations are exact and valid; their floating-point evaluation can differ substantially.

5. Selecting a maximum nonzero active-column magnitude makes the exact ratio magnitude at most one. With stored active values and nearest-rounded division, the computed ratio is the exact stored ratio times 1+δ, |δ|≤u, so its magnitude is at most 1+u. Overflow would prevent a finite relative factor; underflow can violate the uniform relative bound. These cases are excluded, rather than repaired by the algebra.

6. Each row update satisfies `|new|≤|old|+|multiplier||pivot-row entry|≤2M`, and row permutations leave M unchanged. At most n−1 eliminating steps give `ρ≤2^(n−1)`. For W₅ the last column of U is (1,2,4,8,16), growth16, and all entries below L's diagonal are −1. No large computed error is forced: for this small size the integer powers, additions, and multipliers are exactly represented, so the potential growth need not introduce rounding error at all.

7. W₄ times the inverse combines its rows as inverse-row1+inverse-row4, −inverse-row1+inverse-row2+inverse-row4, −inverse-row1−inverse-row2+inverse-row3+inverse-row4, and −inverse-row1−inverse-row2−inverse-row3+inverse-row4. These yield the four standard basis rows. Each inverse row has absolute sum one; W₄'s largest absolute row sum is four. Therefore κ∞=4 while elimination growth is8. Conditioning measures solution sensitivity of the specified input map; growth measures this elimination path's intermediate scale.

8. Each allowed factor lies in `[1−u,1/(1−u)]`; a product of q lies in `[(1−u)^q,(1−u)^(−q)]`. Bernoulli gives the lower bound1−qu and consequently the upper bound1/(1−qu). For q2,u.01 this conservative interval is [.98,1/.98], approximately [.98,1.020408]. The deviation bound is γ₂=.02/.98=1/49≈.020408. The expression uses a positive denominator and its proof divides by1−qu, so it cannot be used with qu≥1.

9. Expansion gives `z₂=a(1+δ₁)(1+δ₂)−t₁(1+μ₁)(1+δ₁)(1+δ₂)−t₂(1+μ₂)(1+δ₂)`. Rearranging gives `a=z₂/[(1+δ₁)(1+δ₂)]+t₁(1+μ₁)+t₂(1+μ₂)/(1+δ₁)`. Coefficients have two, one, and two factors respectively. If z₂ becomes a stored product through final division, an additional inverse rounding factor enters its coefficient, giving three factors in that term. In LU there are q earlier updates, q≤n−1; the lower multiplier division adds at most one, so γ_n bounds every coefficient's deviation. Upper entries need no final division.

10. Expand one row's sequential dot-product subtractions and invert its final rounded division. This writes `c_i=Σ_j T_ij x̂_j C_ij` with |C_ij−1|≤γ_n. Define E_ij=T_ij(C_ij−1), keeping triangular zeros. Then (T+E)x̂=c and |E|≤γ_n|T|. A zero x̂_j simply gives a zero product contribution; no construction divides by x̂_j. Nonzero computed diagonal divisors, finite intermediates, the scoped relative rounding model, and nu<1 are still necessary.

11. Substitution yields `(L̂+E_L)(Û+E_U)x̂=Pb`. Replace L̂Û by PA+E_F and expand to get E=E_F+E_LÛ+L̂E_U+E_LE_U. The four absolute entrywise bounds are g|L̂||Û|, g|L̂||Û|, g|L̂||Û|, and g²|L̂||Û|. Their sum gives (3g+g²)|L̂||Û|. This scale can substantially exceed |PA| when multiplication cancels large factor terms or U grows; no entrywise relative-to-|A| theorem follows without additional analysis.

12. Residual=(0,10⁻⁶), all three global norms in the denominator are one, so η∞=5·10⁻⁷. Componentwise denominators are (2,10⁻⁶), giving η_c=1. A⁻¹=diag(1,10⁶), so κ∞=10⁶. The exact solution and trial both have infinity norm one; their difference has norm one, giving relative forward error one. After row scaling A'=I and b'=(1,1), η∞=1/2 while η_c=1. The exact input map changed its row units, but the relative per-row mismatch did not.

13. Residual b−Ax̂=(0,1). The componentwise denominators are (4,9), so η_c=1/9 and t=(0,1/9). Take `E=[[0,0],[1/9,1/3]]`, f=(0,−5/9). Then (A+E)x̂=(2,40/9), while b+f=(2,40/9). The second-row E entries are exactly1/9 times |A|'s entries, f₂ has magnitude1/9 times |b₂|, and the other row is unchanged. This attains the lower bound rather than merely bounding it from above.

14. A zero global denominator means b=0 and either A=0 or x̂=0, which makes Ax̂=0; the exact residual is zero and η∞ is defined as zero. A zero component denominator implies each |A_ij||x̂_j| and |b_i| is zero, so that row residual is zero and its ratio is assigned zero. For A=0,b≠0, the residual is b. Normwise η∞=1; every nonzero b row has componentwise ratio1, so η_c=1. In both models allowed matrix perturbation is zero because its permitted scale is zero. The right-hand side must change to zero for the trial to solve the perturbed system.

15. Since x solves Ax=b, A(x−x̂)=r. Multiplying by A⁻¹ and using the induced norm inequality gives the absolute bound. From `‖b‖∞≤‖A‖∞‖x‖∞` with b≠0, divide to obtain the relative bound with κ∞. The exact algebra uses b−Ax̂, not its rounded display. In the small-pivot example the pivoted trial (1,1) has exact stored-input residual(−δ,0), but the first dot product rounds δ+1 to1, so the displayed residual is(0,0). Substituting that display as an exact zero would falsely claim zero forward error.

16. Form one finite stored A,b and give owned copies to both rules. Include a well-conditioned small-pivot family, a moderate control, W_n with a stated tie rule, a dependent input causing zero-pivot rejection, and an extreme dynamic-range case outside the model. Use exact rational stored-value arithmetic or a sufficiently high-precision reference with its own error control. Check PA−LU and prefix-swap history, the original-equation residual and both backward-error models, parameter discrepancy against the reference, and peak active-entry/input growth. State arithmetic/reduction order, versions, finite-range assumptions, and rejection thresholds. A finite pass does not prove all-range stability, certify rank for every input, or establish learner mastery; the conditional theorem and its hypotheses remain separate.

## Checkpoint

Reproduce PA=LU for the three-by-three hand example, including its later L-prefix swap, and solve both triangular systems. Explain why partial pivoting bounds exact multipliers but permits the Wilkinson growth family. Derive one row of the sequential-update backward-error proof, naming every modeled operation and the factor count.

In the browser, predict the small-pivot multiplier, growth sequence, and both row-scale errors before moving controls. Demonstrate η∞≪η_c, then explain the perturbation model allowing that discrepancy. Finally explain why a conditional backward-error bound, an observed residual, and a forward-accuracy bound are three different results. Compare with [067's QR diagnostics](067_numerical_orthogonality_householder_qr_and_least_squares.md) without inferring a universal algorithm ranking from either finite experiment.

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever a linear system is solved in a paper, in a library call or in your own code.

1. **What is the system?** Name A, b and the unknown. Is A square? Is it expected to be nonsingular? If it is tall, decide whether you need an exact solution of consistent equations or a least-squares fit (lesson 067). For `A = [[1], [2]]`, `b = (3, 6)` has the unique exact solution 3; `b = (3, 7)` is inconsistent. Shape alone does not choose the task. This lesson's solver handles square systems.
2. **Which problem is being solved: the intended one or the stored one?** Determine how forming and storing A and b changed the intended values. Under the stated range assumptions, unit roundoff bounds one correctly rounded basic operation on its actual operands; it does not automatically bound the total relative error of input formation. For example, binary64 forms `1 + 1 = 2` exactly, but computes `(10¹⁶ + 1) − 10¹⁶` as 0, while the exact result is 1.
3. **What is the condition number, in which norm?** It describes worst-case sensitivity. Losing about `log₁₀ κ` of the roughly 16 available float64 digits is a scale estimate, not a prediction of the error for a particular right-hand side.
4. **Which algorithm, with which pivoting?** `np.linalg.solve` uses elimination with partial pivoting. A hand-written elimination without row exchanges is a different algorithm.
5. **Was an inverse formed?** If so, was the inverse itself needed, or only its product with a vector?
6. **Which error is being reported?** Residual, normwise backward error, componentwise backward error, or forward error. Name the denominator.
7. **How was the diagnostic computed?** In the same floating-point arithmetic, in higher precision, or exactly? A float residual of zero is not a proof.
8. **Are the rows on comparable scales?** If not, a normwise residual hides the small rows and "largest in its column" may pick a poor pivot.
9. **Is there a threshold hidden anywhere?** A pivot tolerance, an `rcond`, a damping term added to the diagonal. Find its value and its scale.
10. **Does the answer survive a second route?** Substitute it back. Solve a tiny instance in fractions. Solve by QR and compare.

### Where this lives in real systems

**Why numerical code calls `solve` and not `inv`: three measurements.**

*Accuracy.* The run below builds 8-by-8 systems with chosen condition numbers, solves each with `np.linalg.solve(A, b)` and with `np.linalg.inv(A) @ b`, and computes the backward error and the forward error of both answers in exact rational arithmetic on the stored floats.

<!-- run:068-24 -->
```python
from fractions import Fraction as F
import numpy as np

def exact_solve(A, b):
    """Exact solution of the stored float system, by rational Gauss-Jordan."""
    n = len(b)
    T = [[F(float(t)) for t in A[i]] + [F(float(b[i]))] for i in range(n)]
    for k in range(n):
        p = next(i for i in range(k, n) if T[i][k] != 0)
        T[k], T[p] = T[p], T[k]
        T[k] = [t / T[k][k] for t in T[k]]
        for i in range(n):
            if i != k:
                T[i] = [a - T[i][k] * c for a, c in zip(T[i], T[k])]
    return [T[i][n] for i in range(n)]

def errors(A, b, x_hat, x_exact):
    """Exact normwise backward error and exact relative forward error of x_hat."""
    n = len(b)
    Ae = [[F(float(t)) for t in row] for row in A]
    be = [F(float(t)) for t in b]
    xe = [F(float(t)) for t in x_hat]
    r = [be[i] - sum(Ae[i][j] * xe[j] for j in range(n)) for i in range(n)]
    norm_A = max(sum(abs(t) for t in row) for row in Ae)
    eta = max(abs(t) for t in r) / (norm_A * max(abs(t) for t in xe) + max(abs(t) for t in be))
    forward = max(abs(xe[i] - x_exact[i]) for i in range(n)) / max(abs(t) for t in x_exact)
    return float(eta), float(forward)

rng = np.random.default_rng(11)
n = 8
print("   kappa_2     solve: backward   forward     inv @ b: backward   forward")
for power in [2, 4, 6, 8, 10, 12]:
    U, _ = np.linalg.qr(rng.standard_normal((n, n)))
    V, _ = np.linalg.qr(rng.standard_normal((n, n)))
    A = U @ np.diag(np.logspace(0, -power, n)) @ V.T      # singular values from 1 down to 10^-power
    b = A @ rng.standard_normal(n)
    x_exact = exact_solve(A, b)
    eta_s, fwd_s = errors(A, b, np.linalg.solve(A, b), x_exact)
    eta_i, fwd_i = errors(A, b, np.linalg.inv(A) @ b, x_exact)
    print(f"   1e+{power:02d}        {eta_s:9.1e}     {fwd_s:9.1e}          {eta_i:9.1e}     {fwd_i:9.1e}")
print("unit roundoff u =", f"{2.0 ** -53:.1e}")
```
<!-- out:068-24 -->
```text
   kappa_2     solve: backward   forward     inv @ b: backward   forward
   1e+02          1.0e-17       1.2e-15            1.5e-16       9.8e-16
   1e+04          1.8e-17       6.3e-14            3.1e-14       1.6e-12
   1e+06          2.0e-17       1.0e-11            2.0e-12       4.8e-11
   1e+08          1.9e-17       2.2e-10            7.6e-13       2.8e-10
   1e+10          1.2e-17       6.2e-08            5.5e-10       3.8e-08
   1e+12          1.7e-17       1.7e-06            1.4e-07       4.6e-05
unit roundoff u = 1.1e-16
```

The backward error of `solve` stays near `10⁻¹⁷` in every row. The backward error of `inv(A) @ b` grows with the condition number: `1.5e-16`, `3.1e-14`, `2.0e-12`, and at `κ = 10¹²` it is `1.4e-07`, ten orders of magnitude worse than `solve`. The forward errors of the two are much closer: in this output within a factor of about 30 of each other in every row, with `inv` the worse one in four of the six rows.

**On another machine.** Every error in this table belongs to the machine that printed it: an x86_64 processor (the 64-bit Intel and AMD family), on 2026-12-08. Why another processor prints other numbers, step by step. (1) The matrix products that build `A` and `b`, the factorization inside `solve`, and the inverse inside `inv` are sums of products done by a compiled library whose inner loops are written separately for each processor family; another processor may add the same products in another order, or do a product and a sum as one fused multiply-add (`a·b + c` rounded once instead of twice). (2) Each operation rounds, so the stored `A` and `b` and both answers differ in their last bits between machines. (3) Conditioning can amplify small changes in the data and arithmetic. The first column gives a target spectral condition number `κ₂`, while the reported forward and backward errors use infinity norms. That column is a sensitivity guide, not a multiplier that can be inserted into the infinity-norm bound. To bound those forward errors, use `κ∞` with the exact relative residual, or with `η∞(1 + ‖x̂‖∞/‖x‖∞)`. On 2026-12-08 an aarch64 processor (the 64-bit ARM family), with the same NumPy version, printed for example:

| `kappa_2` | solve backward | solve forward | inv @ b backward | inv @ b forward |
|---|---|---|---|---|
| `1e+02`, x86_64 | `1.0e-17` | `1.2e-15` | `1.5e-16` | `9.8e-16` |
| `1e+02`, aarch64 | `2.9e-17` | `1.4e-15` | `7.7e-17` | `2.0e-15` |
| `1e+12`, x86_64 | `1.7e-17` | `1.7e-06` | `1.4e-07` | `4.6e-05` |
| `1e+12`, aarch64 | `1.4e-17` | `2.6e-07` | `3.1e-07` | `4.1e-05` |

(every row differed). What is the same on both machines: the backward error of `solve` stays near `10⁻¹⁷` in every row (between `1.0e-17` and `2.9e-17`); that of `inv @ b` grows with κ and is about ten orders of magnitude larger at `κ = 10¹²`; the forward errors of the two routes grow together with κ. What does not carry over: the factor "about 30" and the count "four of the six rows". On the aarch64 run `inv` has the larger forward error in all six rows, by a factor up to about 160 (`4.1e-05` against `2.6e-07`). So which route has the smaller forward error in a given row is decided by rounding, while the backward-error gap is a property of the algorithms. The sentence above now says "in this output".

![Two log-log panels for a separate random-system experiment: solve has backward errors near rounding scale while inverse multiplication has larger errors overall; forward errors for both routes tend to increase with condition number](../../figures/068_solve_vs_inv.png)

**Picture.** Both horizontal axes show the target spectral condition number `κ₂`; both vertical axes show relative error. Blue circles are `solve`; orange-red squares with a dashed line are `inv @ b`. The left panel shows normwise backward error, and the right panel shows forward error against the exact stored-system solution. The dotted `u·κ` line is a guide. This is a separate random experiment: the figure visits powers 1 through 13, while the table visits 2, 4, 6, 8, 10 and 12. The extra random draws change the systems even at shared powers. Read the trend shared across machines: solve's backward errors stay near rounding scale, inverse multiplication's backward errors tend to grow, and both forward errors tend to grow with κ. Individual values and which route wins a forward-error comparison can change. The right panel is the reason the folklore "inv is inaccurate" needs care: for forward error the two are comparable here. Druinsky and Toledo's paper "How Accurate is inv(A)*b?" makes that point: under reasonable assumptions on how the inverse is computed, `inv(A)*b` is as accurate in the forward sense as a backward-stable solver. In these measurements inverse multiplication has larger normwise backward errors overall. Whether a residual-based test accepts them depends on its scale and tolerance. The table's first inverse answer has `η∞ = 1.5·10⁻¹⁶`, so it does solve a very nearby system under the stated model. Its last value, `1.4·10⁻⁷`, passes a requirement `η∞ ≤ 10⁻⁶` and fails `η∞ ≤ 10⁻⁸`.

The numpy.org page for [`numpy.linalg.inv`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.inv.html) carries its own warning: "If a is ill-conditioned, a LinAlgError may or may not be raised, and results may be inaccurate due to floating-point errors."

*Work.* Timing output is not reproducible from run to run, so the run below counts multiplications and divisions instead, for the textbook algorithms: one factorization plus two triangular solves, against one factorization plus n pairs of triangular solves (one per column of the inverse) plus the final product.

<!-- run:068-25 -->
```python
def count_solve(n):
    """Multiplications and divisions used by LU (no pivot search counted) plus two triangular solves."""
    ops = 0
    for k in range(n - 1):
        for i in range(k + 1, n):
            ops += 1                     # the multiplier: one division
            ops += n - k - 1             # the row update: one multiplication per remaining column
    ops += n * (n - 1) // 2              # forward substitution (unit diagonal: no divisions)
    ops += n * (n - 1) // 2 + n          # back substitution: multiplications plus n divisions
    return ops

def count_inverse_then_multiply(n):
    """The same LU, then n right-hand sides (the columns of I) to form the inverse, then inverse @ b."""
    ops = 0
    for k in range(n - 1):
        for i in range(k + 1, n):
            ops += 1 + (n - k - 1)
    ops += n * (n * (n - 1) // 2)        # n forward substitutions
    ops += n * (n * (n - 1) // 2 + n)    # n back substitutions
    ops += n * n                         # the product inverse @ b
    return ops

print("    n     solve     inverse, then multiply    ratio")
for n in [3, 10, 100, 1000]:
    s, i = count_solve(n), count_inverse_then_multiply(n)
    print(f" {n:4d}  {s:10d}   {i:12d}              {i / s:.2f}")
```
<!-- out:068-25 -->
```text
    n     solve     inverse, then multiply    ratio
    3          17             44              2.59
   10         430           1430              3.33
  100      343300        1343300              3.91
 1000   334333000     1334333000              3.99
```

Forming the inverse and multiplying costs about four times as many multiplications as solving, for large n, by this count. (A careful inverse routine exploits the zeros in the columns of the identity and gets the ratio down to about three; either way the inverse is several times the work and gives nothing extra for one right-hand side.) Higham's "Seven Sins of Numerical Linear Algebra" lists inverting a matrix among them: "it is faster and more accurate to solve a linear system by LU factorization".

*Many right-hand sides.* If the same A must be used with many vectors b, the efficient tool is still not the inverse: factor once, then run two triangular solves per b. `np.linalg.solve(A, B)` accepts a matrix B whose columns are the right-hand sides.

**Where linear solves appear in machine learning.**

*Ridge regression.* The ridge weights solve `(XᵀX + λI)w = Xᵀy`. For `λ > 0`, the stacked residual is `[Xw − y; √λ w]`. Squared Euclidean length adds the squares of every coordinate, so

```text
‖[X; √λI]w − [y; 0]‖₂² = ‖Xw − y‖₂² + λ‖w‖₂².
```

This is the ridge objective. Its gradient is `2Xᵀ(Xw − y) + 2λw`; setting it to zero gives the stated ridge equations. The **Hessian** is the matrix of second partial derivatives, or the derivative of the gradient ([lesson 047](../05_calculus/047_hessians_extrema_and_the_spectral_theorem.md)). Here it is the constant matrix `2G`, where `G = XᵀX + λI`. A real symmetric matrix is **positive definite** when `vᵀGv > 0` for every nonzero v ([lesson 028](../03_linear_algebra/028_symmetric_matrices_and_svd.md)). Check that definition here:

```text
vᵀGv = vᵀXᵀXv + λvᵀv
     = (Xv)ᵀ(Xv) + λvᵀv
     = ‖Xv‖₂² + λ‖v‖₂² > 0    for v ≠ 0 and λ > 0.
```

The first term is nonnegative; the second is positive even if Xv = 0. Thus G has no nonzero null vector and is invertible. There is a unique stationary point w* solving the ridge equations. Expand the objective `J(w) = ‖Xw − y‖₂² + λ‖w‖₂²` at `w* + v`: its linear term is `2vᵀ(Gw* − Xᵀy) = 0`, leaving `J(w* + v) − J(w*) = vᵀGv > 0` for nonzero v. This proves that w* is the unique global minimizer. The run compares three routes on features that are nearly copies of each other: `solve` on that system, an explicit inverse, and least squares on the stacked matrix `[X; √λ I]` (the route of lesson 067, which never forms `XᵀX`).

<!-- run:068-26 -->
```python
import numpy as np

rng = np.random.default_rng(4)
n_examples, n_features = 60, 4
base = rng.standard_normal(n_examples)
# Four features; the last two are nearly copies of the first.
X = np.column_stack([base, rng.standard_normal(n_examples),
                     base + 1e-6 * rng.standard_normal(n_examples),
                     base + 1e-6 * rng.standard_normal(n_examples)])
y = X @ np.array([1.0, 2.0, 0.0, 0.0]) + 0.1 * rng.standard_normal(n_examples)

print("kappa_2(X) =", f"{np.linalg.cond(X):.2e}", "   kappa_2(X^T X) =", f"{np.linalg.cond(X.T @ X):.2e}")
print("  lambda   kappa(X^T X + lambda I)   ||w_solve - w_stacked||   ||w_inv - w_stacked||   w from solve")
for lam in [1e-10, 1e-6, 1e-2, 1.0]:
    G = X.T @ X + lam * np.eye(n_features)             # the ridge system matrix
    rhs = X.T @ y
    w_solve = np.linalg.solve(G, rhs)                  # LU with partial pivoting
    w_inv = np.linalg.inv(G) @ rhs                     # explicit inverse
    stacked = np.vstack([X, np.sqrt(lam) * np.eye(n_features)])
    target = np.concatenate([y, np.zeros(n_features)])
    w_stacked = np.linalg.lstsq(stacked, target, rcond=None)[0]     # never forms X^T X
    print(f"  {lam:6.0e}      {np.linalg.cond(G):9.2e}             {np.linalg.norm(w_solve - w_stacked):9.1e}"
          f"               {np.linalg.norm(w_inv - w_stacked):9.1e}        {np.round(w_solve, 3).tolist()}")
```
<!-- out:068-26 -->
```text
kappa_2(X) = 3.14e+06    kappa_2(X^T X) = 9.88e+12
  lambda   kappa(X^T X + lambda I)   ||w_solve - w_stacked||   ||w_inv - w_stacked||   w from solve
   1e-10       1.48e+12               5.5e-01                 5.5e-01        [-6249.467, 1.984, 7131.411, -880.938]
   1e-06       1.75e+08               3.9e-09                 1.1e-08        [-0.404, 1.984, 1.378, 0.03]
   1e-02       1.75e+04               1.7e-12                 1.8e-12        [0.335, 1.984, 0.335, 0.335]
   1e+00       1.76e+02               1.7e-14                 2.2e-14        [0.333, 1.951, 0.333, 0.333]
```

With `λ = 10⁻¹⁰` the system matrix has `κ ≈ 1.5·10¹²`; the `solve` route differs from the stacked route by `0.55` in the weights (in this output), and the weights are `(−6249, 1.98, 7131, −881)`: huge values of opposite sign on three features that are nearly the same signal. With `λ = 10⁻²` the condition number is `1.75·10⁴`, the routes agree to `10⁻¹²`, and the three nearly identical features share the weight equally, `0.335` each. The penalty λ is doing numerical work as well as statistical work: it sets the condition number of the system that is solved. In the repository, [code/ml/ml1.py](../../../code/ml/ml1.py), line 46, solves a ridge system this way: `np.linalg.solve(X.T@X + np.diag([0., 1.]), X.T@y)`, and [section 6 of the classical ML foundations](../../../tutorial/00_classical_ml_foundations.md) derives the equation.

**On another machine.** The two gap columns, and the weights in the row `λ = 10⁻¹⁰`, belong to the machine that printed this output: an x86_64 processor (the 64-bit Intel and AMD family), on 2026-12-08. Why another processor prints other numbers there, step by step. (1) `X.T @ X`, `X.T @ y`, `solve`, `inv` and `lstsq` are sums of products done by a compiled library whose inner loops are written separately for each processor family; another processor may add the same products in another order, or do a product and a sum as one fused multiply-add (`a·b + c` rounded once instead of twice). (2) Each operation can round, so different evaluation orders can change the computed `G` and right side. A unit-roundoff bound on one operation does not bound their total relative formation error. (3) The second column gives `κ₂(G)`, which describes Euclidean-norm sensitivity. The heuristic scale `u · κ₂(G) · ‖w‖₂` is about `1.6`, `4.7e-08`, `4.0e-12` and `4.0e-14` for these four rows (computed from this snippet's own numbers). This is a comparison scale, not a prediction or a proved bound on the gap. A bound would need the actual formation and solve perturbations and their amplification. On 2026-12-08 an aarch64 processor (the 64-bit ARM family), with the same NumPy version, printed:

| `λ` | `‖w_solve − w_stacked‖`, x86_64 | same, aarch64 | `‖w_inv − w_stacked‖`, x86_64 | same, aarch64 |
|---|---|---|---|---|
| `1e-10` | `5.5e-01` | `6.6e-01` | `5.5e-01` | `6.6e-01` |
| `1e-06` | `3.9e-09` | `2.5e-08` | `1.1e-08` | `2.7e-08` |
| `1e-02` | `1.7e-12` | `1.6e-12` | `1.8e-12` | `2.1e-12` |
| `1e+00` | `1.7e-14` | `1.8e-14` | `2.2e-14` | `2.0e-14` |

and, in the first row, the weights `[-6249.574, 1.984, 7131.519, -880.939]` instead of `[-6249.467, 1.984, 7131.411, -880.938]`. Every other number, including both condition-number lines and the weights of the last three rows, was identical. What is the same on both machines: at `λ = 10⁻¹⁰` the routes disagree by more than half a unit in the weights (`0.55` and `0.66`) and the weights are huge with opposite signs; the gaps shrink as λ grows, to about `10⁻¹²` at `λ = 10⁻²`; every gap on both machines is below the size `u · κ(G) · ‖w‖` and within a factor of about 12 of it; the shared weight `0.335` at `λ = 10⁻²` is the same. What does not carry over: the gap `0.55` and the decimals of the first row's weights, which depend on rounding exactly because that system is so badly conditioned. The paragraph above now marks `0.55` as this output's; its short form of the weights, `(−6249, 1.98, 7131, −881)`, is within 1 of both machines' values in every entry.

*Linear probes.* A probe asks whether a property can be read from a model's activations by a linear map. With a squared-error loss, fitting the probe is a least-squares problem. The run makes synthetic "activations" in which one hidden direction encodes a label, and recovers that direction.

<!-- run:068-27 -->
```python
import numpy as np

rng = np.random.default_rng(8)
n_tokens, width = 400, 16
direction = rng.standard_normal(width)
direction /= np.linalg.norm(direction)                 # the hidden direction that encodes the label
labels = rng.integers(0, 2, n_tokens) * 2.0 - 1.0      # -1 or +1 for each token
activations = rng.standard_normal((n_tokens, width)) + 1.5 * np.outer(labels, direction)

train, test = slice(0, 300), slice(300, 400)
design = np.column_stack([activations, np.ones(n_tokens)])           # a column of ones for the bias
weights, _, rank, _ = np.linalg.lstsq(design[train], labels[train], rcond=None)
predicted = np.sign(design @ weights)
print("design shape:", design[train].shape, "  rank:", int(rank), "  kappa_2:", f"{np.linalg.cond(design[train]):.2f}")
print("train accuracy:", float(np.mean(predicted[train] == labels[train])))
print("test accuracy :", float(np.mean(predicted[test] == labels[test])))
probe = weights[:width] / np.linalg.norm(weights[:width])
print("cosine between the probe direction and the hidden direction:", round(float(probe @ direction), 3))

# The same weights from the normal equations: fine here, because kappa is small.
G = design[train].T @ design[train]
w_normal = np.linalg.solve(G, design[train].T @ labels[train])
print("largest difference from the normal-equation solve:", f"{np.max(np.abs(w_normal - weights)):.1e}")
```
<!-- out:068-27 -->
```text
design shape: (300, 17)   rank: 17   kappa_2: 2.11
train accuracy: 0.9123456789005333
test accuracy : 0.92
cosine between the probe direction and the hidden direction: 0.965
largest difference from the normal-equation solve: 5.3e-16
```

The design has condition number 2.11, the probe reaches 92% test accuracy, and the fitted direction has cosine 0.965 with the hidden one. On a design this well conditioned the normal equations give the same weights to `5·10⁻¹⁶`. Real activations are often far from well conditioned (many near-duplicate directions), and then the choice of route matters; Problem 6 shows the rank-deficient case. In the repository, [code/nn/nn3.py](../../../code/nn/nn3.py), line 270, fits a least-squares readout with `torch.linalg.lstsq(..., driver='gelsd', rcond=1e-10)`, and [code/13_interpretability.py](../../../code/13_interpretability.py), line 215, defines a probe with a logistic loss, which is fitted iteratively and is not one linear solve.

*Second-order methods.* When the Hessian H is nonsingular, a Newton step solves `H s = g`, where g is the gradient, and moves to `w − s`. Smoothness alone does not make H invertible or guarantee a decrease. For `ℓ(w) = (w² − 1)²` at `w = 1/4`, `g = −15/16`, `H = −13/4`, and `s = 15/52`. The new point is `−1/26`; the loss rises from `225/256` to `455625/456976`. Convergence to a minimum needs additional assumptions and may require damping or a step-length search. The run does this for a small logistic regression. The loss is the average of `−log(probability of the correct label)`; a later lesson, 073, treats that loss; here we derive the derivatives used by the code. Let `N ≥ 1` be the number of observations and `y_i ∈ {0, 1}` the label of observation i. The model assigns probability p_i to label 1 and `1 − p_i` to label 0. Thus the loss is `−log p_i` when `y_i = 1` and `−log(1 − p_i)` when `y_i = 0`. The average loss is `ℓ = (1/N)Σ_(i=1)^N ℓ_i`.

1. For observation i let `z_i = x_iᵀw` and `p_i = 1/(1 + exp(−z_i))`, where `x_iᵀ` is row i of X. Differentiating gives `dp_i/dz_i = p_i(1 − p_i)`.
2. Its loss is `ℓ_i = −y_i log p_i − (1 − y_i)log(1 − p_i)`. Differentiate with respect to p: `dℓ_i/dp_i = −y_i/p_i + (1 − y_i)/(1 − p_i)`.
3. Apply the chain rule: multiply by `p_i(1 − p_i)` to get `dℓ_i/dz_i = −y_i(1 − p_i) + (1 − y_i)p_i = p_i − y_i`.
4. Since `∂z_i/∂w_j = X_ij`, averaging gives `g_j = Σ_i X_ij(p_i − y_i)/N`, or `g = Xᵀ(p − y)/N`.
5. Differentiate once more: `H_jk = Σ_i X_ij p_i(1 − p_i)X_ik/N`. This is `Xᵀ diag(p(1 − p)) X/N`, the code's Hessian. The vector gradient norm below is Euclidean and `kappa(H)` is `κ₂(H)`.

<!-- run:068-28 -->
```python
import numpy as np

rng = np.random.default_rng(2)
X = np.column_stack([rng.standard_normal(200), rng.standard_normal(200), np.ones(200)])
true_w = np.array([2.0, -1.0, 0.5])
y = (rng.random(200) < 1.0 / (1.0 + np.exp(-X @ true_w))).astype(float)     # 0/1 labels

def loss_gradient_hessian(w):
    p = 1.0 / (1.0 + np.exp(-X @ w))                   # predicted probabilities
    loss = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    gradient = X.T @ (p - y) / len(y)
    hessian = (X.T * (p * (1 - p))) @ X / len(y)       # X^T diag(p(1-p)) X / N
    return loss, gradient, hessian

w = np.zeros(3)
print("step   loss        ||gradient||   kappa(H)")
for step in range(7):
    loss, g, H = loss_gradient_hessian(w)
    print(f"  {step}    {loss:.8f}   {np.linalg.norm(g):.2e}      {np.linalg.cond(H):.1f}")
    w = w - np.linalg.solve(H, g)                      # Newton step: solve H s = g, never form inv(H)
print("weights:", np.round(w, 4).tolist())
```
<!-- out:068-28 -->
```text
step   loss        ||gradient||   kappa(H)
  0    0.69314718   3.23e-01      1.2
  1    0.45096180   7.50e-02      1.8
  2    0.42196736   1.77e-02      2.5
  3    0.41935081   1.86e-03      2.9
  4    0.41931651   2.70e-05      3.0
  5    0.41931651   5.95e-09      3.0
  6    0.41931651   2.79e-16      3.0
weights: [1.94, -1.1428, 0.5151]
```

The gradient norm falls `3.2e-01`, `7.5e-02`, `1.8e-02`, `1.9e-03`, `2.7e-05`, `6.0e-09`, `2.8e-16`: once close, each step roughly squares the error. Each step is one call to `np.linalg.solve(H, g)`; the inverse Hessian is never formed. The condition number `κ₂(H)` (3.0 here) measures the step's sensitivity in Euclidean norm. Actual accuracy also depends on forming g and H and on the solve's backward error. In the repository, [code/ml/ml1.py](../../../code/ml/ml1.py), lines 125 and 126, compute a Gaussian-process mean and variance with `np.linalg.solve(C, y)` and `np.linalg.solve(C, k)`, and the matching passage of the [classical ML foundations](../../../tutorial/00_classical_ml_foundations.md) says it in five words: "Compute solves, not explicit inverses." One place does need the inverse itself: [code/quant/gptq_toy.py](../../../code/quant/gptq_toy.py), line 17, calls `np.linalg.inv(h)` after adding a damping multiple of the identity to h on the line before, because that quantization algorithm reads individual entries of the inverse Hessian ([Chapter 41, section 41.4](../../../tutorial/41_quantization_and_deployment.md)). The damping term is the same device as ridge's λ: it bounds the condition number before the inversion.

*Conditioning of weight matrices.* [Chapter 17, section 17.8](../../../tutorial/17_linear_algebra_deeper.md) measures `κ = 44.4` for one GPT-2 weight matrix and connects large κ to slow gradient descent. That spectral condition number `κ₂ = σ₁/σ_min` describes stretching in the Euclidean norm. A square nonsingular solve needs the condition number for the norm used in its error bound: use `κ₂` with Euclidean norms, or compute `κ∞` for the infinity-norm bounds derived here. They need not agree. For `A = [[1, 1], [0, 1]]`, the inverse is `[[1, −1], [0, 1]]`, so `κ∞ = 2·2 = 4`, while `κ₂ = (3 + √5)/2 ≈ 2.618` (three decimal places).

### A small investigation

**Question.** The bound says the growth factor of partial pivoting can reach `2^(n−1)`. How large is it for matrices with no special structure, and how does it change with n?

**Prediction, written before running.** For matrices with independent standard normal entries the growth factor should be far below `2^(n−1)`: a small number that increases slowly with n, like a power `n^p` with p below 1, and nothing like a doubling per step.

**Method.** For n = 8, 16, 32, 64, 128, 256, draw 20 matrices from a fixed seed, run elimination with partial pivoting in float64, record the largest magnitude seen at any step divided by the largest magnitude of the input, and report the mean and the largest of the 20. Fit a straight line to log(mean growth) against log(n); its slope is the exponent p.

**Criterion, decided before running.** The prediction is confirmed if the fitted exponent is between 0 and 1 and the largest growth at n = 256 is below 1000. It is refuted if the exponent exceeds 1 or any growth exceeds 1000.

<!-- run:068-29 -->
```python
import numpy as np

def growth_factor(A):
    """Growth factor of elimination with partial pivoting, measured in float64."""
    U = np.array(A, dtype=np.float64)
    n = U.shape[0]
    start = np.max(np.abs(U))
    largest = start
    for k in range(n - 1):
        p = k + int(np.argmax(np.abs(U[k:, k])))
        U[[k, p]] = U[[p, k]]
        multipliers = U[k + 1:, k] / U[k, k]
        U[k + 1:, k:] -= np.outer(multipliers, U[k, k:])
        largest = max(largest, np.max(np.abs(U)))
    return largest / start

rng = np.random.default_rng(0)
sizes = [8, 16, 32, 64, 128, 256]
print("    n   mean growth   largest growth   2^(n-1)")
means = []
for n in sizes:
    values = [growth_factor(rng.standard_normal((n, n))) for _ in range(20)]
    means.append(np.mean(values))
    print(f"  {n:3d}    {np.mean(values):8.2f}       {np.max(values):8.2f}       {2.0 ** (n - 1):.1e}")
slope = np.polyfit(np.log(sizes), np.log(means), 1)[0]
print("fitted exponent p in  mean growth ~ n^p :", round(float(slope), 2))
```
<!-- out:068-29 -->
```text
    n   mean growth   largest growth   2^(n-1)
    8        1.35           1.96       1.3e+02
   16        2.03           3.27       3.3e+04
   32        2.84           4.89       2.1e+09
   64        4.22           5.89       9.2e+18
  128        6.27           8.56       1.7e+38
  256        9.38          11.98       5.8e+76
fitted exponent p in  mean growth ~ n^p : 0.56
```

**Result.** The fitted exponent is 0.56 and the largest growth seen at n = 256 is 11.98, against a bound of `5.8·10⁷⁶`. Both parts of the criterion hold. The mean growth is 1.35 at n = 8 and 9.38 at n = 256.

**What would have changed my mind.** A growth of thousands at n = 256, or an exponent above 1, would have meant that ordinary matrices behave more like `W_n` than the folklore says. What this does not show: other distributions of entries (structured matrices, matrices from differential equations, matrices with entries of widely varying size) can behave differently; 20 samples say little about rare events; and the growth factor was measured in float64, so for these well-behaved cases it is an accurate estimate, not an exact value.

### Say it in one minute

"To solve A x equals b, elimination subtracts multiples of earlier equations from later ones until the system is triangular, then solves from the last equation upward. The multiples are the multipliers; stored in a matrix L they give A equals L U. Before each step, partial pivoting chooses an entry of largest absolute value among the active rows of the current column and moves its equation into the pivot position, so in exact arithmetic every multiplier is at most one in magnitude; that gives P A equals L U. Without it, a tiny pivot produces a huge multiplier, and adding huge numbers to ordinary ones rounds the ordinary ones away. Even with pivoting, entries can double at every step, so the worst-case growth is two to the n minus one, though ordinary matrices show growth of a few units. The guarantee for the computed answer is backward: it exactly solves a nearby system, with nearby measured relative to absolute L times absolute U. Backward error can be computed from the residual. How far the answer is from the true solution is a different question, and the bridge is the condition number: relative forward error is bounded by kappa infinity times the relative residual. For the simultaneous backward error, the bound also includes one plus the ratio of the computed solution norm to the true solution norm. So I check the residual to judge the solver, and the condition number to judge the problem."

## More practice, fully worked

Work each problem on paper before reading its solution.

### Problem 1 (routine, by hand)

Solve by elimination with partial pivoting, writing every multiplier:

```text
 x₁ + 2x₂ +  x₃ = 0
2x₁ + 2x₂ + 3x₃ = 3
−x₁ − 3x₂       = 2
```

**Solution.**

*Step 1.* Column 1 is `(1, 2, −1)`. The largest magnitude is 2, in row 2. Exchange rows 1 and 2. Rows are now `(2, 2, 3)`, `(1, 2, 1)`, `(−1, −3, 0)`.

- `l₂₁ = 1/2`. Row 2 becomes `(1, 2, 1) − (1/2)(2, 2, 3) = (0, 1, −1/2)`.
- `l₃₁ = −1/2`. Row 3 becomes `(−1, −3, 0) + (1/2)(2, 2, 3) = (0, −2, 3/2)`.

*Step 2.* The active column is `(1, −2)`. The largest magnitude is 2, in row 3. Exchange rows 2 and 3, and exchange their stored multipliers: row 2 now carries `−1/2`, row 3 carries `1/2`.

- `l₃₂ = 1/(−2) = −1/2`. Row 3 becomes `(0, 1, −1/2) + (1/2)(0, −2, 3/2) = (0, 0, −1/2 + 3/4) = (0, 0, 1/4)`.

Row order: old rows 2, 3, 1. `L = [[1, 0, 0], [−1/2, 1, 0], [1/2, −1/2, 1]]`, `U = [[2, 2, 3], [0, −2, 3/2], [0, 0, 1/4]]`.

*Solve.* `Pb = (3, 2, 0)`. Forward: `y₁ = 3`; `y₂ = 2 + (1/2)(3) = 7/2`; `y₃ = 0 − (1/2)(3) + (1/2)(7/2) = −3/2 + 7/4 = 1/4`. Back: `x₃ = (1/4)/(1/4) = 1`; `x₂ = (7/2 − (3/2)(1))/(−2) = 2/(−2) = −1`; `x₁ = (3 − 2(−1) − 3(1))/2 = 2/2 = 1`.

`x = (1, −1, 1)`. Check: `1 − 2 + 1 = 0`; `2 − 2 + 3 = 3`; `−1 + 3 + 0 = 2`.

<!-- run:068-30 -->
```python
from fractions import Fraction as F

A = [[F(1), F(2), F(1)], [F(2), F(2), F(3)], [F(-1), F(-3), F(0)]]
b = [F(0), F(3), F(2)]
n = 3
U = [row.copy() for row in A]
L = [[F(int(i == j)) for j in range(n)] for i in range(n)]
perm = list(range(n))
for k in range(n - 1):
    p = max(range(k, n), key=lambda i: abs(U[i][k]))
    print(f"step {k + 1}: column entries {[str(U[i][k]) for i in range(k, n)]} -> pivot row {p + 1}")
    if p != k:
        U[k], U[p] = U[p], U[k]
        perm[k], perm[p] = perm[p], perm[k]
        for j in range(k):
            L[k][j], L[p][j] = L[p][j], L[k][j]
    for i in range(k + 1, n):
        L[i][k] = U[i][k] / U[k][k]
        print(f"   l_{i + 1}{k + 1} = {U[i][k]} / {U[k][k]} = {L[i][k]}")
        U[i] = [U[i][j] - L[i][k] * U[k][j] for j in range(n)]
    print("   U =", [[str(t) for t in row] for row in U])
print("row order (1-based):", [i + 1 for i in perm])
print("L =", [[str(t) for t in row] for row in L])
y = [F(0)] * n
for i in range(n):
    y[i] = b[perm[i]] - sum(L[i][j] * y[j] for j in range(i))
x = [F(0)] * n
for i in range(n - 1, -1, -1):
    x[i] = (y[i] - sum(U[i][j] * x[j] for j in range(i + 1, n))) / U[i][i]
print("P b =", [str(b[i]) for i in perm], "  y =", [str(t) for t in y], "  x =", [str(t) for t in x])
print("A x =", [str(sum(A[i][j] * x[j] for j in range(n))) for i in range(n)], "  b =", [str(t) for t in b])
```
<!-- out:068-30 -->
```text
step 1: column entries ['1', '2', '-1'] -> pivot row 2
   l_21 = 1 / 2 = 1/2
   l_31 = -1 / 2 = -1/2
   U = [['2', '2', '3'], ['0', '1', '-1/2'], ['0', '-2', '3/2']]
step 2: column entries ['1', '-2'] -> pivot row 3
   l_32 = 1 / -2 = -1/2
   U = [['2', '2', '3'], ['0', '-2', '3/2'], ['0', '0', '1/4']]
row order (1-based): [2, 3, 1]
L = [['1', '0', '0'], ['-1/2', '1', '0'], ['1/2', '-1/2', '1']]
P b = ['3', '2', '0']   y = ['3', '7/2', '1/4']   x = ['1', '-1', '1']
A x = ['0', '3', '2']   b = ['0', '3', '2']
```

### Problem 2 (by hand: three numbers and the inequality)

For `A = [[1.1, 1], [1, 1]]`, `b = (2.1, 2)` the exact solution is `x = (1, 1)`. For the trial vector `x̂ = (0, 2)` compute the residual, `η∞`, `η_c`, `κ∞`, the relative forward error, and check the bound `forward ≤ κ∞‖r‖∞/‖b‖∞`.

**Solution.**

1. `Ax̂ = (1.1·0 + 1·2, 1·0 + 1·2) = (2, 2)`. `r = (2.1 − 2, 2 − 2) = (0.1, 0)`. `‖r‖∞ = 0.1`.
2. `‖A‖∞ = max(2.1, 2) = 2.1`. `‖x̂‖∞ = 2`. `‖b‖∞ = 2.1`. `D = 2.1·2 + 2.1 = 6.3`. `η∞ = 0.1/6.3 = 1/63 ≈ 0.0159`.
3. `d₁ = 1.1·0 + 1·2 + 2.1 = 4.1`. `d₂ = 0 + 2 + 2 = 4`. `η_c = max(0.1/4.1, 0/4) = 1/41 ≈ 0.0244`.
4. `det A = 1.1 − 1 = 0.1`. `A⁻¹ = 10·[[1, −1], [−1, 1.1]] = [[10, −10], [−10, 11]]`. `‖A⁻¹‖∞ = max(20, 21) = 21`. `κ∞ = 2.1·21 = 44.1`.
5. Forward error: `x − x̂ = (1, −1)`, norm 1; `‖x‖∞ = 1`; relative forward error 1.
6. Bound: `κ∞·‖r‖∞/‖b‖∞ = 44.1 × 0.1/2.1 = 2.1`. `1 ≤ 2.1` holds.

The equations are missed by under 5% (`0.1/2.1`), and the answer is wrong by 100%. The relative residual is `1/21`, so the observed amplification is `1/(1/21) = 21`. The condition number `44.1` bounds that amplification; it need not equal it.

<!-- run:068-31 -->
```python
from fractions import Fraction as F

A = [[F(11, 10), F(1)], [F(1), F(1)]]
b = [F(21, 10), F(2)]                 # exact solution (1, 1)
x = [F(1), F(1)]
x_hat = [F(0), F(2)]

norm_v = lambda v: max(abs(t) for t in v)
norm_m = lambda M: max(sum(abs(t) for t in row) for row in M)
r = [b[i] - sum(A[i][j] * x_hat[j] for j in range(2)) for i in range(2)]
det = A[0][0] * A[1][1] - A[0][1] * A[1][0]
A_inv = [[A[1][1] / det, -A[0][1] / det], [-A[1][0] / det, A[0][0] / det]]
D = norm_m(A) * norm_v(x_hat) + norm_v(b)
d = [sum(abs(A[i][j]) * abs(x_hat[j]) for j in range(2)) + abs(b[i]) for i in range(2)]
kappa = norm_m(A) * norm_m(A_inv)
forward = norm_v([x[i] - x_hat[i] for i in range(2)]) / norm_v(x)
print("r =", [str(t) for t in r])
print("||A|| =", norm_m(A), "  A_inv =", [[str(t) for t in row] for row in A_inv], "  ||A_inv|| =", norm_m(A_inv))
print("kappa_inf =", kappa)
print("eta_inf =", norm_v(r), "/", D, "=", norm_v(r) / D, "=", round(float(norm_v(r) / D), 5))
print("d =", [str(t) for t in d], "  eta_c =", max(abs(r[i]) / d[i] for i in range(2)), "=",
      round(float(max(abs(r[i]) / d[i] for i in range(2))), 5))
print("forward error =", forward, "  bound kappa*||r||/||b|| =", kappa * norm_v(r) / norm_v(b),
      "  holds:", forward <= kappa * norm_v(r) / norm_v(b))
```
<!-- out:068-31 -->
```text
r = ['1/10', '0']
||A|| = 21/10   A_inv = [['10', '-10'], ['-10', '11']]   ||A_inv|| = 21
kappa_inf = 441/10
eta_inf = 1/10 / 63/10 = 1/63 = 0.01587
d = ['41/10', '4']   eta_c = 1/41 = 0.02439
forward error = 1   bound kappa*||r||/||b|| = 21/10   holds: True
```

### Problem 3 (find the mistake and repair it)

A colleague has correct factors for the running example (`perm = [1, 2, 0]`, and the L and U of the worked example) and solves `Ax = b` with them. The answer is wrong. Two versions of the code are shown as "bug 1" and "bug 2" below. Find each mistake and repair it.

**Solution.** The factors satisfy `PA = LU`, so the system to solve is `LUx = Pb`. The triangular solves must receive `Pb`, whose entry i is `b[perm[i]]`.

- *Bug 1* passes b in its original order. That solves `LUx = b`, which is `PAx = b`: the equations of A paired with the wrong right-hand sides.
- *Bug 2* tries to permute, and writes `scattered[perm] = b`. That statement puts `b[i]` at position `perm[i]`, which is the inverse permutation `Pᵀb`. For a permutation that swaps two rows the two directions coincide, which is why this bug survives tests on 2-by-2 examples. For the three-cycle here they differ.
- *Repair*: `b[perm]`, which reads `b[perm[i]]` into position i.

<!-- run:068-32 -->
```python
import numpy as np

A = np.array([[2.0, 1.0, 1.0], [4.0, -6.0, 0.0], [-2.0, 9.0, 2.0]])
b = np.array([3.0, 16.0, -14.0])
perm = [1, 2, 0]                                     # row order found by the factorization
L = np.array([[1.0, 0.0, 0.0], [-0.5, 1.0, 0.0], [0.5, 2.0 / 3.0, 1.0]])
U = np.array([[4.0, -6.0, 0.0], [0.0, 6.0, 2.0], [0.0, 0.0, -1.0 / 3.0]])

def triangular_solves(rhs):
    y = np.zeros(3)
    for i in range(3):
        y[i] = rhs[i] - L[i, :i] @ y[:i]
    x = np.zeros(3)
    for i in range(2, -1, -1):
        x[i] = (y[i] - U[i, i + 1:] @ x[i + 1:]) / U[i, i]
    return x

def report(name, x):
    print(f"{name:34} x = {np.round(x, 4).tolist()}   ||b - A x||_inf = {np.max(np.abs(b - A @ x)):.1e}")

report("bug 1: b used in original order", triangular_solves(b))
scattered = np.zeros(3)
scattered[perm] = b                                  # puts b[i] at position perm[i]: the inverse permutation
report("bug 2: inverse permutation", triangular_solves(scattered))
report("repaired: (Pb)_i = b[perm[i]]", triangular_solves(b[perm]))
```
<!-- out:068-32 -->
```text
bug 1: b used in original order    x = [-35.625, -24.25, 81.5]   ||b - A x||_inf = 3.0e+01
bug 2: inverse permutation         x = [34.0, 25.0, -77.0]   ||b - A x||_inf = 3.0e+01
repaired: (Pb)_i = b[perm[i]]      x = [1.0, -2.0, 3.0]   ||b - A x||_inf = 0.0e+00
```

Both bugs return a vector with residual 30; the repaired version returns `(1, −2, 3)` with residual 0. The residual check `‖b − Ax‖` uses the original A and b, so it does not depend on the permutation bookkeeping being right. That independence is what makes it a useful test.

### Problem 4 (explain aloud)

Without writing formulas, answer each in two or three sentences, aloud, as if to a colleague. Then compare with the model answers.

(a) Why does partial pivoting not improve the condition number?
(b) A solver returns x̂ with backward error `10⁻¹⁶` and the true error turns out to be `10⁻⁴`. Is the solver broken?
(c) Why can the growth bound `2^(n−1)` be true and yet irrelevant for most matrices?

**Solution.**

(a) "The condition number belongs to the matrix: it measures how much the solution moves when the data move. Reordering the equations does not change the solution or its sensitivity. Pivoting changes the elimination path and bounds the exact multipliers. It often reduces rounding amplification, but large intermediate growth can still damage a well-conditioned solve, as the Wilkinson example shows."

(b) "Those two errors alone do not show that the solver is broken. Under the simultaneous infinity-norm model, the backward error says it exactly solves a nearby system. The larger forward error requires enough sensitivity, but does not determine the condition number. Measure or bound that number separately before choosing more precision or a change to the problem."

To check the inference, let e be the relative forward error and η the simultaneous normwise backward error. The triangle inequality gives `‖x̂‖∞/‖x‖∞ ≤ 1 + e`. The bound derived earlier therefore gives `e ≤ κ∞η(2 + e)`. Rearrange: `κ∞ ≥ e/[η(2 + e)]`. With the stated errors this is `κ∞ ≥ 10¹⁶/20001 ≈ 5.00·10¹¹` (three significant digits), a lower bound only. For a counterexample to an estimate near `10¹²`, take exact `A = diag(1, 10⁻²⁰)`, `b = (1, 10⁻²⁰)` and `x̂ = (1 + 2.0001·10⁻¹⁶, 1.0001)`. Their errors are the stated values, yet `κ∞ = 10²⁰`.

(c) "A bound says what cannot be exceeded; it says nothing about what usually happens. The matrix that reaches the bound is constructed so that every step doubles the last column. In the experiment in this lesson, random matrices of size 256 had growth near ten, against a bound near ten to the seventy-six."

### Problem 5 (coding)

Write `lu_solve(A, b)` in NumPy: elimination with partial pivoting, multipliers stored in place, right-hand side updated as you go. It must copy its inputs, reject non-square shapes, non-finite values and a zero pivot column with `ValueError`, and be tested against `np.linalg.solve` on random systems.

**Solution.**

<!-- run:068-33 -->
```python
import numpy as np

def lu_solve(A, b):
    """Solve A x = b by elimination with partial pivoting. Raises ValueError on bad input."""
    A = np.array(A, dtype=np.float64)                # an owned float64 copy
    b = np.array(b, dtype=np.float64)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or b.shape != (A.shape[0],):
        raise ValueError(f"need a square matrix and a matching vector, got {A.shape} and {b.shape}")
    if not (np.all(np.isfinite(A)) and np.all(np.isfinite(b))):
        raise ValueError("inputs must be finite")
    n = A.shape[0]
    for k in range(n):
        p = k + int(np.argmax(np.abs(A[k:, k])))     # first largest magnitude in the active column
        if A[p, k] == 0.0:
            raise ValueError(f"zero computed pivot column at step {k}: numerical elimination cannot continue")
        if p != k:
            A[[k, p]] = A[[p, k]]                    # swap whole rows (multipliers are stored in place)
            b[[k, p]] = b[[p, k]]
        A[k + 1:, k] /= A[k, k]                      # multipliers, stored below the diagonal
        A[k + 1:, k + 1:] -= np.outer(A[k + 1:, k], A[k, k + 1:])
        b[k + 1:] -= A[k + 1:, k] * b[k]             # forward substitution, done as we go
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - A[i, i + 1:] @ x[i + 1:]) / A[i, i]
    return x

print("worked example:", lu_solve([[2, 1, 1], [4, -6, 0], [-2, 9, 2]], [3, 16, -14]).tolist())
print("tiny pivot    :", lu_solve([[1e-20, 1], [1, 1]], [1, 2]).tolist())
rng = np.random.default_rng(1)
worst = 0.0
for trial in range(200):
    n = int(rng.integers(1, 30))
    A, b = rng.standard_normal((n, n)), rng.standard_normal(n)
    reference = np.linalg.solve(A, b)
    worst = max(worst, np.max(np.abs(lu_solve(A, b) - reference)) / np.max(np.abs(reference)))
print("200 random systems, largest relative difference from np.linalg.solve:", f"{worst:.1e}")
for bad_A, bad_b in [([[1, 2], [2, 4]], [1, 2]), ([[1, 2, 3], [4, 5, 6]], [1, 2]), ([[1, float("nan")], [0, 1]], [1, 2])]:
    try:
        lu_solve(bad_A, bad_b)
    except ValueError as e:
        print("ValueError:", e)
```
<!-- out:068-33 -->
```text
worked example: [0.9999999999999991, -2.0000000000000004, 3.000000000000001]
tiny pivot    : [1.0, 1.0]
200 random systems, largest relative difference from np.linalg.solve: 1.5e-13
ValueError: zero computed pivot column at step 1: numerical elimination cannot continue
ValueError: need a square matrix and a matching vector, got (2, 3) and (2,)
ValueError: inputs must be finite

```

Notes on the code. `np.array(A, dtype=np.float64)` makes an owned copy, so the caller's array is never modified. Whole rows of the working array are exchanged, including the multipliers already stored below the diagonal in earlier columns: storing L in place makes the prefix exchange automatic. The worked example prints `0.9999999999999991` instead of `1.0`: the multiplier `2/3` is not a float64 number, and the solution carries rounding of a few units of `10⁻¹⁶`, as the backward-error bound allows. On 200 random systems of sizes 1 to 29 the largest relative difference from NumPy is `1.5·10⁻¹³`. The three rejected inputs are a singular matrix, a non-square matrix, and a matrix containing `nan`. The first rejection reports a zero computed pivot, not a general singularity certificate. For `A = [[3.0, 1.0], [1.0, 1.0/3.0]]`, the stored last entry is `q = 6004799503160661/18014398509481984`. Its exact determinant is `3q − 1 = −1/18014398509481984 ≠ 0`, but this solver computes multiplier q and final pivot `q − q·1 = 0.0`. It rejects that nonsingular stored matrix too.

What the tests do not show: agreement with `np.linalg.solve` on random matrices is agreement between two float computations, not a certificate of accuracy, and random matrices are well conditioned compared with what applications produce.

### Problem 6 (machine learning: a probe on redundant features)

A least-squares probe is fitted on 5 features. In the ideal construction, feature 5 is feature 1 plus feature 2 and the target is feature 1 minus feature 3. The floating-point code rounds both operations. Fit it by `solve` on the normal equations and by `lstsq`. Explain what each returns.

**Solution.**

<!-- run:068-34 -->
```python
import numpy as np

rng = np.random.default_rng(6)
activations = rng.standard_normal((50, 5))
activations[:, 4] = activations[:, 0] + activations[:, 1]       # the sum is rounded to float64
targets = activations[:, 0] - activations[:, 2]

G = activations.T @ activations
print("numerical rank of the design:", int(np.linalg.matrix_rank(activations)), "of", activations.shape[1], "columns")
print("kappa_2 of the Gram matrix:", f"{np.linalg.cond(G):.1e}")
w_solve = np.linalg.solve(G, activations.T @ targets)
print("solve on the normal equations:", (np.round(w_solve, 3) + 0.0).tolist())
w_lstsq, _, rank, _ = np.linalg.lstsq(activations, targets, rcond=None)
print("lstsq (reported rank", str(int(rank)) + "):   ", (np.round(w_lstsq, 3) + 0.0).tolist())
for name, w in [("solve", w_solve), ("lstsq", w_lstsq)]:
    print(f"{name}: residual {np.linalg.norm(activations @ w - targets):.1e}   length of w {np.linalg.norm(w):.3f}")
```
<!-- out:068-34 -->
```text
numerical rank of the design: 4 of 5 columns
kappa_2 of the Gram matrix: 2.3e+16
solve on the normal equations: [1.591, 0.591, -1.0, 0.0, -0.591]
lstsq (reported rank 4):    [0.667, -0.333, -1.0, 0.0, 0.333]
solve: residual 3.7e-15   length of w 2.056
lstsq: residual 4.6e-15   length of w 1.291

```

The ideal design has rank 4; NumPy reports numerical rank 4 for the stored design, using a singular-value cutoff. These are different claims. Exact rational arithmetic on the stored floats gives `X[0, 0] + X[0, 1] − X[0, 4] = −1/4503599627370496`; the relation fails in 26 of 50 rows. The determinant of the first five stored rows is nonzero, about `1.98513·10⁻¹⁷`. Thus the stored design has exact rank 5, and its exact Gram matrix is nonsingular. Forming the Gram matrix in floats introduces further rounding. Its computed condition number is `2.3·10¹⁶` in this output. Nonzero computed pivots let `solve` return, without certifying accuracy. Both computed vectors fit the stored targets approximately, with residuals near `10⁻¹⁵`.

For the **ideal** design and target, all exact fits form the family `w(c) = (1 + c, c, −1, 0, −c)`: adding `c·(1, 1, 0, 0, −1)` leaves predictions unchanged. The x86_64 recording machine's printed `solve` vector is near the member with `c = 0.591`; the aarch64 run's is near the member with `c = −0.382`. Both print the same `lstsq` vector, near the member with `c = −1/3`. These rounded vectors are not exact solutions of the stored data or exact members of that family.

Why does `−1/3` minimize length? Square the coordinates and add: `‖w(c)‖₂² = (1 + c)² + c² + 1 + c² = 2 + 2c + 3c² = 3(c + 1/3)² + 5/3`. The square is nonnegative and vanishes at `c = −1/3`. The ideal minimum length is `√(5/3) ≈ 1.291` (three decimal places). NumPy's `lstsq` treats the small singular direction as zero under its cutoff and returns an approximation to that minimum-length fit. The `solve` vector depends strongly on rounding.

**On another machine.** The present program of snippet 068-34, including its repaired comment and numerical-rank label, ran on aarch64 (the 64-bit ARM processor family) on 2026-12-08. The record is spark_head_prereq_23_snippets_after_a71ed439.txt (local/historical artifact omitted), made from commit `a71ed439`. Four lines differed from the x86_64 recording machine (the 64-bit Intel and AMD family): the Gram condition number, the `solve` weights, and both residual lines. The `solve` weights change in their leading digits. The sensitivity mechanism is the one established above. Step by step. (1) In the ideal construction before rounding, the exact Gram matrix is singular: it sends the vector `(1, 1, 0, 0, −1)` to zero, and the normal equations have infinitely many solutions, `(1, 0, −1, 0, 0) + c·(1, 1, 0, 0, −1)` for every number c. (2) In floats, the stored feature 5 is already a rounded sum, and `G = activations.T @ activations` and its right side are sums of products done by a compiled library whose inner loops are written separately for each processor family; another processor may add the same products in another order, or do a product and a sum as one fused multiply-add (`a·b + c` rounded once instead of twice). Each operation rounds, so the computed `G` differs from the ideal singular Gram matrix, and this perturbation differs between machines. (3) Elimination on that `G` meets, at its last step, a pivot that would be zero for the ideal exact construction but is nonzero after rounding, about `u` times the size of `G`'s entries. The resulting Gram systems have large computed condition numbers. Dividing by this small pivot makes the returned weights sensitive to these rounding changes. These are all four differing lines from the present aarch64 run:

```text
kappa_2 of the Gram matrix: 1.3e+16
solve on the normal equations: [0.618, -0.382, -1.0, 0.0, 0.382]
solve: residual 2.0e-15   length of w 1.294
lstsq: residual 5.0e-15   length of w 1.291
```

The other two lines were identical: `numerical rank of the design: 4 of 5 columns` and the `lstsq` weights with reported rank 4. Its printed `solve` answer is close to the ideal family member with `c = −0.382`. What is the same on both machines: the reported numerical rank is 4 of 5; the computed condition number is about `1/u` (`2.3·10¹⁶` and `1.3·10¹⁶`, with `1/u ≈ 9.0·10¹⁵`); `solve` raises no error; both routes fit the targets to about `10⁻¹⁵`; `lstsq` returns `(0.667, −0.333, −1, 0, 0.333)` with length 1.291, close to the ideal minimum, and the `solve` answer is longer on both machines (2.056 and 1.294: the length is smallest at `c = −1/3`, and the aarch64 answer happens to lie close to it). What does not carry over: the `solve` weights themselves and their length. Feature 1's printed weight is `1.591` on x86_64 and `0.618` on aarch64. That difference shows that the individual `solve` weights are sensitive to rounding; their predictions remain close.

For probing this matters directly: exact redundancy makes individual weights nonunique; near redundancy makes them sensitive. Neither machine's printed `solve` weight is a stable attribution to feature 1. The numpy.org page for [`numpy.linalg.solve`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.solve.html) says that a "must be square and of full-rank" and to "use lstsq for the least-squares best 'solution'" otherwise. A zero computed pivot can trigger `LinAlgError`; absence of that failure does not certify the stored matrix's rank or forward accuracy.

### Problem 7 (hard: when partial pivoting is fooled)

Take the tiny-pivot system with `δ = 10⁻²⁰` and multiply its first equation by `10²⁰`: `x₁ + 10²⁰x₂ = 10²⁰`, `x₁ + x₂ = 2`. The solution is unchanged: `(1, 1)` to within `10⁻²⁰`. (a) Trace partial pivoting by hand in float64. (b) Explain the failure. (c) Repair it.

**Solution.**

(a) Column 1 is `(1, 1)`: a tie, so no exchange. Multiplier `1/1 = 1`. `U₂₂ = 1 − 1·10²⁰`, stored as `−10²⁰`. `c₂ = 2 − 1·10²⁰`, stored as `−10²⁰`. `x₂ = 1`. `x₁ = (10²⁰ − 10²⁰·1)/1 = 0`. Result `(0, 1)`: the same wrong answer as elimination without pivoting gave on the unscaled system.

(b) Partial pivoting compares entries within a column. Multiplying a row by a constant changes that comparison without changing the solution. After the scaling, the first row's leading 1 looks as large as the second row's, although relative to its own row (`1` against `10²⁰`) it is as tiny as before. The multiplier is 1, well within the bound, and the damage is done by the entry `10²⁰` that was already in the matrix: adding it to 1 and to 2 rounds them away. Note also that the scaled matrix has `κ∞ ≈ 10²⁰` (computed below), so by the standards of this lesson the answer `(0, 1)` is not a failure of the backward-error guarantee for the scaled problem; the scaled problem is a badly posed version of a well-posed one.

(c) Row equilibration: divide each row by its largest magnitude before factoring, then pivot. That returns the system to `10⁻²⁰x₁ + x₂ = 1`, `x₁ + x₂ = 2`, where partial pivoting works.

<!-- run:068-35 -->
```python
import numpy as np

def solve_2x2_partial(A, b):
    rows, rhs = [list(A[0]), list(A[1])], list(b)
    if abs(rows[1][0]) > abs(rows[0][0]):                 # partial pivoting: compare within column 1 only
        rows[0], rows[1] = rows[1], rows[0]
        rhs[0], rhs[1] = rhs[1], rhs[0]
    m = rows[1][0] / rows[0][0]
    x2 = (rhs[1] - m * rhs[0]) / (rows[1][1] - m * rows[0][1])
    return [(rhs[0] - rows[0][1] * x2) / rows[0][0], x2]

# Multiply the first equation of  delta x1 + x2 = 1,  x1 + x2 = 2  by 1/delta, with delta = 1e-20.
A = [[1.0, 1e20], [1.0, 1.0]]
b = [1e20, 2.0]
print("partial pivoting on the scaled system:", solve_2x2_partial(A, b))
print("np.linalg.solve on the scaled system :", np.linalg.solve(np.array(A), np.array(b)).tolist())
print("kappa_inf of the scaled matrix:", f"{np.linalg.cond(np.array(A), np.inf):.1e}")

# Repair: divide each row by its largest magnitude first (row equilibration), then pivot.
scales = [max(abs(t) for t in row) for row in A]
A_scaled = [[t / s for t in row] for row, s in zip(A, scales)]
b_scaled = [t / s for t, s in zip(b, scales)]
print("rows after equilibration:", A_scaled, b_scaled)
print("partial pivoting after equilibration :", solve_2x2_partial(A_scaled, b_scaled))
print("kappa_inf after equilibration:", f"{np.linalg.cond(np.array(A_scaled), np.inf):.1f}")
```
<!-- out:068-35 -->
```text
partial pivoting on the scaled system: [0.0, 1.0]
np.linalg.solve on the scaled system : [0.0, 1.0]
kappa_inf of the scaled matrix: 1.0e+20
rows after equilibration: [[1e-20, 1.0], [1.0, 1.0]] [1.0, 2.0]
partial pivoting after equilibration : [1.0, 1.0]
kappa_inf after equilibration: 4.0
```

`np.linalg.solve` returns `(0, 1)` on the scaled system too: it uses the same partial pivoting. After equilibration the condition number is 4.0 and the answer is `(1, 1)`. The lesson's remark that "row scaling may still change the numerical elimination path" is this example.

What to take from it: a solver's guarantee is relative to the problem as you stored it. Putting the rows (and columns) of a system on comparable scales before solving is part of posing the problem, and no pivoting rule does it for you.

## Notebook

The notebook [pq068_numerical_elimination_pivoting_and_backward_error.ipynb](../../../notebooks/prereq_steps/pq068_numerical_elimination_pivoting_and_backward_error.ipynb) follows this lesson in order and lets you change the numbers: the matrix and right-hand side of the elimination, the pivot size δ, the size of `W_n`, the trial vector whose backward and forward errors are computed, the size of the Hilbert system, and the seed and size of the solve-against-inverse experiment. It redraws the lesson's figures from your values, and ends with five exercises with worked answers. It is paired with a plain-text copy, `pq068_numerical_elimination_pivoting_and_backward_error.py`, in the same folder.

## Sources

Every URL below was opened on 2026-12-08. The record of which sentence on each page supports which claim is in runs/prereq_steps_20261208/068_sources_checked.md (local/historical artifact omitted).

**Primary sources**

1. NumPy Developers, *NumPy v2.5 Manual*, [`numpy.linalg.solve`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.solve.html): "The solutions are computed using LAPACK routine `_gesv`."; a "must be square and of full-rank"; raises `LinAlgError` "If a is singular or not square."
2. NumPy Developers, *NumPy v2.5 Manual*, [`numpy.linalg.inv`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.inv.html): "If a is ill-conditioned, a LinAlgError may or may not be raised, and results may be inaccurate due to floating-point errors."
3. NumPy Developers, *NumPy v2.5 Manual*, [`numpy.linalg.norm`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html): for `ord = inf`, "max(sum(abs(x), axis=1))" for matrices and "max(abs(x))" for vectors; with `ord = None`, the Frobenius norm for matrices.
4. NumPy Developers, *NumPy v2.5 Manual*, [`numpy.linalg.cond`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.cond.html): "The condition number of x is defined as the norm of x times the norm of the inverse of x".
5. NumPy Developers, *NumPy v2.5 Manual*, [`numpy.linalg.lstsq`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html) and [`numpy.linalg.matrix_rank`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.matrix_rank.html): "Return the least-squares solution to a linear matrix equation."; "Rank of the array is the number of singular values of the array that are greater than tol."
6. LAPACK, source of [`dgesv`](https://www.netlib.org/lapack/double/dgesv.f) at netlib.org: "The LU decomposition with partial pivoting and row interchanges is used to factor A as A = P * L * U, where P is a permutation matrix, L is unit lower triangular, and U is upper triangular."
7. Python Software Foundation, *Python 3.13 documentation*, [`fractions`](https://docs.python.org/3.13/library/fractions.html): `Fraction(float)` is the exact value of the stored float ("the argument to Fraction(1.1) is not exactly equal to 11/10").
8. Nicholas J. Higham, ["What Is the Growth Factor for Gaussian Elimination?"](https://nhigham.com/2020/07/14/what-is-the-growth-factor-for-gaussian-elimination/), 14 July 2020: the definition of the growth factor, the bound `2^(n−1)` for partial pivoting and the matrix that attains it, and the remark that the growth factor "is usually of modest size in practice".
9. Nicholas J. Higham, ["What Is Backward Error?"](https://nhigham.com/2020/03/25/what-is-backward-error/), 25 March 2020: "the backward error is how much the data must be perturbed to produce the approximate solution"; the rule of thumb relating forward error, condition number and backward error.
10. Nicholas J. Higham, ["What Is a Condition Number?"](https://nhigham.com/2020/03/19/what-is-a-condition-number/), 19 March 2020: "A condition number of a problem measures the sensitivity of the solution to small perturbations in the input data."; `κ(A) = ‖A‖‖A⁻¹‖`.
11. Nicholas J. Higham, ["Seven Sins of Numerical Linear Algebra"](https://nhigham.com/2022/10/11/seven-sins-of-numerical-linear-algebra/), 11 October 2022: "it is faster and more accurate to solve a linear system by LU factorization".
12. Alex Druinsky and Sivan Toledo, ["How Accurate is inv(A)*b?"](https://arxiv.org/abs/1201.6035), arXiv:1201.6035, 2012: "under reasonable assumptions on how the inverse is computed, x = inv(A)*b is as accurate as the solution computed by the best backward-stable solvers."

**Secondary sources to expand with**

- Wikipedia, ["LU decomposition"](https://en.wikipedia.org/wiki/LU_decomposition): the factorization "with partial pivoting", `PA = LU`; solving by forward and backward substitution; the cost of about `(2/3)n³` operations.
- Wikipedia, ["Pivot element"](https://en.wikipedia.org/wiki/Pivot_element): a second small-pivot example in four-digit arithmetic, and scaled pivoting, in which "the algorithm selects as the pivot element the entry that is largest relative to the entries in its row" (the idea behind the repair in Problem 7).
- Lloyd N. Trefethen and David Bau, *Numerical Linear Algebra*, SIAM, 1997; the author's page for the book is at <https://people.maths.ox.ac.uk/trefethen/text.html>. A textbook treatment of elimination, pivoting, stability and conditioning.

**Unverified**

- The formulas for `η∞` and `η_c` are proved in the lesson's own text and checked here by exact arithmetic on examples. They are known in the literature as the Rigal–Gaches and Oettli–Prager results; no page stating them under those names was opened, so the attribution is unverified.
- The statement that a careful inverse routine costs about three times the work of a solve is a standard operation count that was not checked against a source; the factor of about four printed in this lesson is a count of the plain algorithm written in the snippet.
- `κ∞(W_n) = n` was computed for n = 2, 4, 8, 16, 32 and not proved.
- That the average growth factor of random matrices follows a power of n is a measurement in this lesson (exponent 0.56 on one seed, sizes 8 to 256). Published studies of this question were not opened.
- The LAPACK routine named in the NumPy documentation is `_gesv`; that the double-precision build of NumPy used here calls `dgesv` specifically was inferred from the naming convention, not checked in NumPy's source.

[Previous lesson: numerical QR](067_numerical_orthogonality_householder_qr_and_least_squares.md) · [Next lesson: singular-value perturbations](069_singular_value_perturbations_and_uncertainty_aware_rank.md) · [Course map](../../COURSE_MAP.md)
