# 028 Symmetric matrices quadratic forms and SVD

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each formula, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it.

New to the Python in these snippets? Read [Python for the step-by-step layer](../../references/000_python_for_the_step_by_step_layer.md) first; its lookup table says what every construct used here means.

## Prerequisites

Complete lessons 021–027. You need eigenvalues, transpose, orthonormal bases, projections, rank, and least squares. All matrices are real unless stated otherwise. This lesson states the finite-dimensional spectral theorem, explains its mechanism, and derives consequences that you can verify on concrete matrices.

## Learning goals

Interpret a quadratic form and distinguish positive definite from positive semidefinite. Use orthogonal diagonalization of a symmetric matrix. Construct a small singular value decomposition, connect singular values to rank and directional scaling, and use a pseudoinverse with its precise least-squares meaning.

## Symmetry links left and right action

A real square matrix S is **symmetric** when Sᵀ=S. Its entries obey S_ij=S_ji. For vectors u,v, `uᵀSv=(Su)ᵀv`, since transposing Su gives uᵀSᵀ. This identity distinguishes symmetric matrices from arbitrary square matrices.

The real scalar `q(x)=xᵀSx` is a **quadratic form**. For S=[[2,1],[1,2]], expansion gives `2x₁²+2x₁x₂+2x₂²`. The off-diagonal entry contributes twice because the two symmetric cross terms coincide. A symmetric S is **positive semidefinite** (PSD) if q(x)≥0 for every x; it is **positive definite** (PD) if q(x)>0 for every nonzero x.

The zero vector always gives q(0)=0, so requiring positivity there would exclude every quadratic form. PSD allows nonzero directions with value zero. The matrix [[1,1],[1,1]] is PSD since its form is `(x₁+x₂)²`, but not PD: (1,−1) gives zero. diag(1,−1) is **indefinite**, since its form takes both positive and negative values.

For any real rectangular A, `AᵀA` is symmetric PSD because `xᵀAᵀAx=‖Ax‖²`. It is PD exactly when A has independent columns. This is the least-squares invertibility argument in a new vocabulary.

### Step by step: symmetric matrices, quadratic forms, and the words PSD, PD and indefinite

This part takes the section above one idea at a time: what symmetry says entry by entry; the identity `uᵀSv = (Su)ᵀv` and a matrix for which it fails; how to expand a quadratic form term by term; how to classify a form as positive definite, positive semidefinite or indefinite; and why `AᵀA` is always positive semidefinite.

Three matrices appear all through this lesson. Meet them now.

- `S = [[2, 1], [1, 2]]`: symmetric, from [lesson 026](026_determinants_and_eigenvalues.md), with eigenvalues 3 and 1.
- `A = [[3, 0], [4, 5]]`: square and *not* symmetric. It is added by this layer because its singular value decomposition has small exact numbers and can be drawn.
- `A = [[1, 1], [1, 1], [0, 0]]`: the lesson's 3-by-2 matrix of rank one. When both appear in one place, the text says "the 2-by-2 example" and "the 3-by-2 example".

#### Idea 1: what symmetry says

**Say it aloud.** Read `Sᵀ = S` as "S transpose equals S". By meaning: "the entry in row i, column j equals the entry in row j, column i; the matrix is its own mirror image across the main diagonal". Read `S_ij = S_ji` as "S sub i j equals S sub j i". Only a square matrix can be symmetric, because `Sᵀ` has the shape of `S` with rows and columns exchanged.

**How to think about it.**

1. *What kind of statement is it?* A true-or-false property of one square matrix. To test it, compare each entry above the diagonal with its partner below. The diagonal entries are their own partners and need no test.
2. *How many free numbers does a symmetric n-by-n matrix have?* The diagonal (`n` numbers) and the entries above it (`n(n−1)/2` numbers). For `n = 2`: three numbers, `[[a, b], [b, d]]`.
3. *Where do symmetric matrices come from?* Tables in which the order of the pair does not matter. The table of dot products `a_i·a_j` among a list of vectors is symmetric, because `a_i·a_j = a_j·a_i`. That table is the Gram matrix `AᵀA` of [lesson 027](027_orthogonality_least_squares_and_qr.md).
4. *What is it not saying?* Symmetric does not mean "all entries equal" or "invertible" or "positive". `[[0, 1], [1, 0]]` and `[[1, 0], [0, −1]]` are symmetric.

#### Idea 2: the identity uᵀSv = (Su)ᵀv

**Say it aloud.** Read `uᵀSv = (Su)ᵀv` as "u transpose S v equals S u, transposed, times v". By meaning: "to take the dot product of u with S v, I may move S to the other vector: it is the dot product of S u with v". In dot-product notation: `u·(Sv) = (Su)·v`.

**By hand, every step.** What is to be shown: for a symmetric `S` and any `u`, `v`, `uᵀSv = (Su)ᵀv`.

1. `(Su)ᵀ = uᵀSᵀ`. (The transpose of a product is the product of the transposes in the opposite order, lesson 023.)
2. `Sᵀ = S`. (Hypothesis: `S` is symmetric. This is the only place it is used.)
3. So `(Su)ᵀ = uᵀS`. (Steps 1 and 2.)
4. Multiply both sides on the right by `v`: `(Su)ᵀv = uᵀSv`.

For a general square `M` the same steps stop at step 1 and give `(Mu)ᵀv = uᵀMᵀv`: the matrix moves across the dot product only if it is transposed on the way. Symmetry is the case in which the transpose changes nothing.

Numbers. `S = [[2, 1], [1, 2]]`, `u = (1, 2)`, `v = (3, −1)`.

1. `Sv = (2·3 + 1·(−1), 1·3 + 2·(−1)) = (5, 1)`.
2. `u·(Sv) = 1·5 + 2·1 = 7`.
3. `Su = (2·1 + 1·2, 1·1 + 2·2) = (4, 5)`.
4. `(Su)·v = 4·3 + 5·(−1) = 12 − 5 = 7`. The two numbers agree.

A matrix that is not symmetric: `M = [[1, 2], [0, 1]]`, same `u` and `v`.

1. `Mv = (1·3 + 2·(−1), 0·3 + 1·(−1)) = (1, −1)`, so `u·(Mv) = 1 − 2 = −1`.
2. `Mu = (1·1 + 2·2, 0·1 + 1·2) = (5, 2)`, so `(Mu)·v = 15 − 2 = 13`.
3. `−1 ≠ 13`. The identity fails.

**In Python, line by line.** Plain Python: lists and loops.

<!-- run:028-01 -->
```python
def matvec(M, x):
    return [sum(M[i][j] * x[j] for j in range(len(x))) for i in range(len(M))]

def dot(u, v):
    return sum(a * b for a, b in zip(u, v))

def transpose(M):
    return [list(row) for row in zip(*M)]

u = [1, 2]
v = [3, -1]
for name, M in [("S = [[2, 1], [1, 2]] (symmetric)", [[2, 1], [1, 2]]),
                ("M = [[1, 2], [0, 1]] (not symmetric)", [[1, 2], [0, 1]])]:
    print(name)
    print("  equals its transpose:", M == transpose(M))
    Mv = matvec(M, v)
    Mu = matvec(M, u)
    print(f"  M v = {Mv},  u . (M v) = {dot(u, Mv)}")
    print(f"  M u = {Mu},  (M u) . v = {dot(Mu, v)}")
    print("  the two numbers agree:", dot(u, Mv) == dot(Mu, v))
```
<!-- out:028-01 -->
```text
S = [[2, 1], [1, 2]] (symmetric)
  equals its transpose: True
  M v = [5, 1],  u . (M v) = 7
  M u = [4, 5],  (M u) . v = 7
  the two numbers agree: True
M = [[1, 2], [0, 1]] (not symmetric)
  equals its transpose: False
  M v = [1, -1],  u . (M v) = -1
  M u = [5, 2],  (M u) . v = 13
  the two numbers agree: False
```

- `matvec(M, x)` is a matrix times a vector: for each row `i`, the sum over `j` of `M[i][j] * x[j]`.
- `transpose(M)` uses `zip(*M)`, which regroups the rows of `M` into its columns. `M == transpose(M)` is the test for symmetry.
- The loop runs twice, with the symmetric `S` and then with the non-symmetric `M`.
- `dot(u, Mv)` is `u·(Mv)` and `dot(Mu, v)` is `(Mu)·v`. The output shows 7 and 7 for `S`, and −1 and 13 for `M`.

#### Idea 3: a quadratic form, expanded term by term

**Say it aloud.** Read `q(x) = xᵀSx` as "q of x equals x transpose S x". By meaning: "a single number made from the vector x: every product of two components of x, each weighted by the matching entry of S, all added". The word "quadratic" says that every term has degree two: a component squared, or a product of two components. A "form" is a function with only such terms: no linear term and no constant.

**How to think about it.**

1. *What kind of object?* `x` is a vector with `n` components. `Sx` is a vector. `xᵀ(Sx)` is a row times a column: one real number. So `q` takes a vector and returns a number.
2. *What is the general expansion?* `xᵀSx = Σ_i Σ_j x_i S_ij x_j`: one term for every cell of the matrix. The cell in row `i`, column `j` contributes `S_ij x_i x_j`.
3. *Why does the off-diagonal entry "count twice"?* The cells `(1, 2)` and `(2, 1)` both produce the product `x₁x₂`. Their coefficients add: `S₁₂ + S₂₁`. For a symmetric matrix that is `2S₁₂`.
4. *What scales how?* `q(cx) = (cx)ᵀS(cx) = c²·xᵀSx`. Doubling `x` multiplies `q` by four. In particular `q(−x) = q(x)` and `q(0) = 0`.
5. *What is the smallest example?* `n = 1`: `S = [a]`, `q(x) = ax²`. Positive `a` gives a parabola opening upward, negative `a` downward, `a = 0` a flat line. The three classes of this section are the `n`-dimensional versions of those three cases, plus mixtures.

**By hand, every step.** Expand `xᵀSx` for `S = [[2, 1], [1, 2]]` and `x = (x₁, x₂)`.

1. `Sx = (2x₁ + 1x₂, 1x₁ + 2x₂)`. (Matrix times vector.)
2. `xᵀ(Sx) = x₁(2x₁ + x₂) + x₂(x₁ + 2x₂)`. (Dot product of `x` with `Sx`.)
3. `= 2x₁² + x₁x₂ + x₂x₁ + 2x₂²`. (Distribute.)
4. `= 2x₁² + 2x₁x₂ + 2x₂²`. (`x₂x₁ = x₁x₂`; add the two cross terms.)

Evaluate at `x = (1, −1)`: `2·1 + 2·1·(−1) + 2·1 = 2 − 2 + 2 = 2`. Check by the other route, `Sx` first: `S(1, −1) = (2 − 1, 1 − 2) = (1, −1)`, and `(1, −1)·(1, −1) = 2`. The same.

The general 2-by-2 pattern, worth knowing by sight: `[[a, b], [b, d]]` has the form `a x₁² + 2b x₁x₂ + d x₂²`. Read the diagonal as the square coefficients, and *twice* the off-diagonal entry as the cross coefficient. Going backward, from a form to its matrix, the cross coefficient is *halved*: the form `4x₁² − 4x₁x₂ + x₂²` has matrix `[[4, −2], [−2, 1]]` (exercise 2).

#### Idea 4: positive definite, positive semidefinite, indefinite

**Say it aloud.** "S is positive semidefinite when x transpose S x is greater than or equal to zero for every x." "S is positive definite when x transpose S x is greater than zero for every nonzero x." The abbreviations are said as letters: "P S D", "P D". "Indefinite" means "the form takes a positive value somewhere and a negative value somewhere". These words are used for *symmetric* matrices.

**How to think about it.**

1. *What kind of statement?* A "for every x" statement. One example cannot prove it; one counterexample can disprove it. To prove PSD, rewrite the form as a sum of squares with nonnegative coefficients. To disprove PD, exhibit one nonzero `x` with `q(x) ≤ 0`.
2. *Why "nonzero" in the definition of PD?* `q(0) = 0` always. Without the word "nonzero" no matrix could qualify.
3. *How are the classes related?* Every PD matrix is PSD. PSD and not PD means: never negative, and zero for some nonzero direction. There are also negative definite and negative semidefinite matrices (the same with the signs reversed); the lesson does not need them.
4. *What does the class tell you?* Picture the graph of `q` over the plane. PD: a bowl with a single lowest point at the origin. PSD and not PD: a trough, flat along a line. Indefinite: a saddle, rising in some directions and falling in others. These descriptions are exact for the quadratic form `q`. For a general loss, its matrix of second derivatives describes only the quadratic part of its local change. A zero quadratic term need not mean a flat loss; the research note below gives two counterexamples.

**By hand, every step.** Classify the three matrices of the section.

`S = [[2, 1], [1, 2]]`, form `2x₁² + 2x₁x₂ + 2x₂²`. Complete the square in `x₁` (lesson 013).

1. Factor 2 out of the terms that contain `x₁`: `2(x₁² + x₁x₂) + 2x₂²`.
2. `x₁² + x₁x₂ = (x₁ + x₂/2)² − x₂²/4`. (Completing the square: half of the coefficient `x₂` is `x₂/2`.)
3. Substitute: `2(x₁ + x₂/2)² − x₂²/2 + 2x₂² = 2(x₁ + x₂/2)² + (3/2)x₂²`.
4. Both terms are squares with positive coefficients, so `q(x) ≥ 0`.
5. `q(x) = 0` forces `x₂ = 0` (second term) and then `x₁ + 0 = 0` (first term), so `x = 0`. Therefore `q(x) > 0` for every nonzero `x`: positive definite.

`[[1, 1], [1, 1]]`, form `x₁² + 2x₁x₂ + x₂²`.

1. `x₁² + 2x₁x₂ + x₂² = (x₁ + x₂)²`. (The square of a sum, lesson 011.)
2. A square is never negative: PSD.
3. At `x = (1, −1)`: `(1 − 1)² = 0` with `x ≠ 0`. Not PD.
4. This matrix is also **singular**: it has no inverse, because it sends the nonzero vector `(1, −1)` to `(1 − 1, 1 − 1) = (0, 0)` (lessons 024 and 025: a square matrix with a nonzero null vector is not invertible). Exercise 7 asks why a PSD matrix can be singular, and this is an example. Two words to keep apart: a *singular matrix* is a square matrix with no inverse, while a *singular value* (later in this lesson) is a stretch factor that every matrix has, invertible or not. The shared word does not connect the ideas, except that a square matrix is singular exactly when one of its singular values is zero.

`diag(1, −1) = [[1, 0], [0, −1]]`, form `x₁² − x₂²`.

1. At `x = (1, 0)`: `1 − 0 = 1 > 0`.
2. At `x = (0, 1)`: `0 − 1 = −1 < 0`.
3. Both signs occur: indefinite.

**In Python, line by line.** Plain Python. The first function prints every term of the double sum; the second part evaluates each form at six test vectors.

<!-- run:028-02 -->
```python
def quadratic_form(S, x):
    """x^T S x as a double sum, printing every term."""
    total = 0
    for i in range(len(x)):
        for j in range(len(x)):
            term = x[i] * S[i][j] * x[j]
            print(f"    x{i + 1} * S[{i + 1}][{j + 1}] * x{j + 1} = {x[i]} * {S[i][j]} * {x[j]} = {term}")
            total += term
    return total

S = [[2, 1], [1, 2]]
x = [1, -1]
print("S =", S, " x =", x)
q = quadratic_form(S, x)
print("  x^T S x =", q)
print("  formula 2 x1^2 + 2 x1 x2 + 2 x2^2 =", 2 * x[0] ** 2 + 2 * x[0] * x[1] + 2 * x[1] ** 2)

def q_of(S, x):
    return sum(x[i] * S[i][j] * x[j] for i in range(2) for j in range(2))

tests = [[1, 0], [0, 1], [1, 1], [1, -1], [2, -1], [-3, 2]]
for name, S in [("[[2, 1], [1, 2]]", [[2, 1], [1, 2]]), ("[[1, 1], [1, 1]]", [[1, 1], [1, 1]]),
                ("diag(1, -1)", [[1, 0], [0, -1]])]:
    values = [q_of(S, x) for x in tests]
    print(f"S = {name}: q at {tests} = {values}")
```
<!-- out:028-02 -->
```text
S = [[2, 1], [1, 2]]  x = [1, -1]
    x1 * S[1][1] * x1 = 1 * 2 * 1 = 2
    x1 * S[1][2] * x2 = 1 * 1 * -1 = -1
    x2 * S[2][1] * x1 = -1 * 1 * 1 = -1
    x2 * S[2][2] * x2 = -1 * 2 * -1 = 2
  x^T S x = 2
  formula 2 x1^2 + 2 x1 x2 + 2 x2^2 = 2
S = [[2, 1], [1, 2]]: q at [[1, 0], [0, 1], [1, 1], [1, -1], [2, -1], [-3, 2]] = [2, 2, 6, 2, 6, 14]
S = [[1, 1], [1, 1]]: q at [[1, 0], [0, 1], [1, 1], [1, -1], [2, -1], [-3, 2]] = [1, 1, 4, 0, 1, 1]
S = diag(1, -1): q at [[1, 0], [0, 1], [1, 1], [1, -1], [2, -1], [-3, 2]] = [1, -1, 0, 0, 3, 5]
```

- `quadratic_form(S, x)` has two nested loops, one over rows `i` and one over columns `j`. Each pass computes `term = x[i] * S[i][j] * x[j]`, prints it, and adds it with `total += term` (short for `total = total + term`).
- For `x = [1, -1]` the four terms are `2, −1, −1, 2`: the two diagonal cells and the two off-diagonal cells. Their sum is 2, and the expanded formula gives 2 as well.
- `q_of(S, x)` is the same double sum written as one generator expression with two `for` clauses.
- The last three lines list the values of each form at the same six vectors. First matrix: all values positive (`2, 2, 6, 2, 6, 14`). Second: none negative, and one zero, at `[1, -1]`. Third: `1`, `−1`, zeros and positives, so both signs.
- A caution about what this output shows. Six positive values do not prove a matrix is PD; the proof is the sum of squares above. A single zero or negative value at a nonzero vector *does* prove a matrix is not PD.

**Picture.** Each panel is a map of one quadratic form over the plane, seen from above. The axes are the two components `x₁` and `x₂`. A curve joins all points `x` at which `q(x)` has the value written on the curve; such a curve is called a **level curve**. Solid blue curves are positive values and dashed red curves are negative values. Look first at the left panel: the level curves are closed ellipses around the origin, and the value grows outward (1, 3, 6, 10). That is a bowl: positive definite. Middle panel: the level curves are parallel straight lines, and on the dash-dot red line through the origin, in direction `(1, −1)`, the value is 0. That is a trough: positive semidefinite, not definite. Right panel: hyperbolas, positive (solid) to the left and right, negative (dashed) above and below, with `q = 0` on the two dotted diagonals. That is a saddle: indefinite. Conclude: the class of `S` is the shape of its level curves.

![Three contour maps of quadratic forms: ellipses for the positive definite matrix [[2,1],[1,2]], parallel lines for the semidefinite matrix [[1,1],[1,1]], and hyperbolas for the indefinite matrix diag(1,−1)](../../figures/028_quadratic_forms.png)

**Common mistake.** Deciding the class from the signs of the entries. "All entries of `[[1, 2], [2, 1]]` are positive, so it is positive definite." Test it: the form is `x₁² + 4x₁x₂ + x₂²`, and at `x = (1, −1)` it equals `1 − 4 + 1 = −2`. The matrix is indefinite. In the other direction, `[[2, −1], [−1, 2]]` has negative entries and is positive definite: its form is `2x₁² − 2x₁x₂ + 2x₂² = 2(x₁ − x₂/2)² + (3/2)x₂²`. How to notice the mistake: positive definiteness is about the values `xᵀSx`, and those involve products of components that can be negative. The repair: complete the square, or use the eigenvalue test of the next section.

#### Idea 5: AᵀA is always positive semidefinite

**Say it aloud.** Read `xᵀAᵀAx = ‖Ax‖²` as "x transpose, A transpose, A, x equals the squared norm of A x". By meaning: "the quadratic form of the Gram matrix measures the squared length of the output that x produces".

**By hand, every step.** What is to be shown: for any real `m`-by-`n` matrix `A`, the `n`-by-`n` matrix `AᵀA` is symmetric and PSD, and it is PD exactly when the columns of `A` are independent.

1. `(AᵀA)ᵀ = Aᵀ(Aᵀ)ᵀ = AᵀA`. (Transpose of a product in reverse order; transposing twice returns `A`.) So `AᵀA` is symmetric.
2. `xᵀAᵀAx = (Ax)ᵀ(Ax)`. (`xᵀAᵀ = (Ax)ᵀ`, and regroup.)
3. `(Ax)ᵀ(Ax) = ‖Ax‖² ≥ 0`. (A vector dotted with itself is its squared norm, a sum of squares.) So `AᵀA` is PSD.
4. `xᵀAᵀAx = 0` exactly when `‖Ax‖ = 0`, that is when `Ax = 0`. (The norm is zero only for the zero vector.)
5. The columns of `A` are independent exactly when `Ax = 0` only for `x = 0`. (Definition, lesson 025.)
6. So: independent columns ⇔ the form is zero only at `x = 0` ⇔ `AᵀA` is PD.

This is the argument of lesson 027 that the normal equations have a unique solution, in the new words.

Numbers. `A = [[1, 0], [1, 1], [1, 2]]` (the design matrix of lesson 027). `AᵀA = [[3, 3], [3, 5]]`. Take `x = (1, −1)`.

1. Form: `3·1 + 2·3·1·(−1) + 5·1 = 3 − 6 + 5 = 2`. (Pattern `a x₁² + 2b x₁x₂ + d x₂²`.)
2. `Ax = (1·1 + 0·(−1), 1 − 1, 1 − 2) = (1, 0, −1)`, and `‖Ax‖² = 1 + 0 + 1 = 2`. The same.

**In Python, line by line.** Plain Python with exact fractions.

<!-- run:028-03 -->
```python
from fractions import Fraction as F

A = [[1, 0], [1, 1], [1, 2]]

def gram(A):
    n = len(A[0])
    return [[sum(row[i] * row[j] for row in A) for j in range(n)] for i in range(n)]

G = gram(A)
print("A^T A =", G, " symmetric:", G[0][1] == G[1][0])
for x in [[1, 0], [0, 1], [1, -1], [F(1, 2), -3]]:
    Ax = [row[0] * x[0] + row[1] * x[1] for row in A]
    form = sum(x[i] * G[i][j] * x[j] for i in range(2) for j in range(2))
    norm_sq = sum(value * value for value in Ax)
    print(f"x = {[str(c) for c in x]}: x^T (A^T A) x = {form},  ||A x||^2 = {norm_sq}")

B = [[1, 1], [1, 1], [0, 0]]            # dependent columns
GB = gram(B)
x = [1, -1]
print("B^T B =", GB, " x = [1, -1]: x^T (B^T B) x =", sum(x[i] * GB[i][j] * x[j] for i in range(2) for j in range(2)),
      " (zero for a nonzero x: PSD, not PD)")
```
<!-- out:028-03 -->
```text
A^T A = [[3, 3], [3, 5]]  symmetric: True
x = ['1', '0']: x^T (A^T A) x = 3,  ||A x||^2 = 3
x = ['0', '1']: x^T (A^T A) x = 5,  ||A x||^2 = 5
x = ['1', '-1']: x^T (A^T A) x = 2,  ||A x||^2 = 2
x = ['1/2', '-3']: x^T (A^T A) x = 147/4,  ||A x||^2 = 147/4
B^T B = [[2, 2], [2, 2]]  x = [1, -1]: x^T (B^T B) x = 0  (zero for a nonzero x: PSD, not PD)
```

- `gram(A)` builds `AᵀA` entry by entry: entry `(i, j)` is the sum over the rows of `row[i] * row[j]`, the dot product of column `i` with column `j`.
- The loop evaluates both sides of the identity at four vectors, one of them with a fractional component. The two printed numbers agree on every line.
- `B` is the 3-by-2 example of this lesson. Its columns are equal, so they are dependent. At `x = [1, -1]` the form of `BᵀB` is 0 for a nonzero `x`: PSD and not PD, as step 6 says.

**Why a researcher cares.** Three places where this section's words are used without explanation in machine-learning papers. (1) Every **covariance matrix** and every **Gram matrix** (kernel matrix, attention-score matrix of the form `XXᵀ`) is PSD by the argument of Idea 5; a computed "covariance" with a negative eigenvalue signals a bug or rounding trouble. [Lesson 029](029_pca_conditioning_and_numerical_rank.md) builds PCA on this. (2) The **Hessian** of a loss is its matrix of second derivatives. It is symmetric when those derivatives are continuous in a neighborhood of the point ([lesson 047](../05_calculus/047_hessians_extrema_and_the_spectral_theorem.md)). A **stationary point** is a point where every first derivative is zero: no direction has a first-order change. At such a point a PD Hessian implies a strict local minimum, and an indefinite Hessian implies a saddle. A PSD Hessian with a zero eigenvalue is inconclusive. (3) In the main tutorial, [17.5 Eigenvalues and eigenvectors](../../../tutorial/17_linear_algebra_deeper.md#175-eigenvalues-and-eigenvectors-briefly) uses the same matrix `[[2, 1], [1, 2]]` as this lesson and says that the eigenvalues of the loss's Hessian "set how large a learning rate you can use". For an exactly quadratic loss, a nullspace direction of its PSD quadratic term is flat at a stationary point. For a general loss, zero Hessian curvature does not imply constant loss. For example, `f(x, y) = x² + y⁴` and `g(x, y) = x² − y⁴` both have zero first derivatives and Hessian `diag(2, 0)` at the origin. Yet `f(0, t) = t⁴ > 0` for nonzero `t`, and `f` has a strict minimum there; `g(0, t) = −t⁴ < 0` while `g(t, 0) = t² > 0`, so `g` has a saddle. The stationary-point condition also matters: `h(x, y) = x + x² + y²` has Hessian `2I`, but `h(−1/10, 0) = −1/10 + 1/100 = −9/100 < h(0, 0) = 0`. It has no minimum at the origin. These polynomial values check the shapes without needing calculus; lesson 047 derives the derivative tests.

## Symmetric maps have orthogonal eigenvector coordinates

The **real spectral theorem** states that every real symmetric n-by-n matrix has an orthonormal basis of real eigenvectors. Thus `S=QΛQᵀ`, where Q is square with `QᵀQ=QQᵀ=I` and Λ is real diagonal. Such a Q is called **orthogonal**; its columns and rows are orthonormal.

Several parts of the theorem can already be inspected. If Su=λu and Sv=μv with λ≠μ, then symmetry gives `λuᵀv=(Su)ᵀv=uᵀSv=μuᵀv`; hence uᵀv=0. Also the orthogonal complement of one eigenvector is preserved by S: if uᵀv=0, then `uᵀSv=(Su)ᵀv=λuᵀv=0`. Once a real unit eigenvector exists, this permits an induction on the remaining dimension.

Why does such a first vector exist? A full proof can maximize the continuous form xᵀSx over the unit sphere and show the maximizer is an eigenvector. Existence of a maximum uses compactness; the stationary-point argument uses calculus. At this point in the learning sequence, existence is explicitly accepted. After teaching those analysis prerequisites, [lesson 047](../05_calculus/047_hessians_extrema_and_the_spectral_theorem.md) proves sphere compactness through subsequences and completes the eigenbasis proof. Computing and checking a supplied decomposition does not require assuming an algorithm produced it correctly.

For S=[[2,1],[1,2]], unit eigenvectors `(1,1)/√2` and `(1,−1)/√2` have eigenvalues three and one. Expressing x=Qz gives `xᵀSx=zᵀΛz=3z₁²+z₂²`. The matrix is PD. In general, a symmetric matrix is PSD exactly when every eigenvalue is nonnegative, and PD exactly when each is positive: the displayed sum proves both directions by testing eigenvector coordinates.

### Step by step: the spectral theorem, used and checked

This part reads the theorem slowly, verifies it on `S = [[2, 1], [1, 2]]` with every product written out, slows down the two short proofs the section gives, says exactly which part is accepted without proof here, and derives the eigenvalue test for PSD and PD.

#### Idea 1: what the theorem says

**Say it aloud.** Read `S = QΛQᵀ` as "S equals Q, capital lambda, Q transpose". By meaning, right to left, because the rightmost factor acts first on a vector: "express the vector in the eigenvector basis; multiply each coordinate by its eigenvalue; return to the original coordinates". `Λ` is the capital Greek letter lambda; it is the diagonal matrix with the eigenvalues `λ₁, ..., λ_n` on its diagonal. Read `QᵀQ = QQᵀ = I` as "Q transpose Q and Q Q transpose are both the identity". By meaning: "Q is square with orthonormal columns, so its transpose is its inverse". Such a `Q` is called an **orthogonal matrix**. The name is historical and a little misleading: its columns are ortho*normal*, not merely orthogonal.

**How to think about it.**

1. *What kind of statement?* An existence theorem with a "for every": for every real symmetric `n`-by-`n` matrix there exist `n` real eigenvectors that are orthonormal. The hypothesis is one word, *symmetric*. The conclusion has three parts: the eigenvalues are real; there are enough eigenvectors for a basis; and they can be chosen perpendicular with length one.
2. *Compare with lesson 026.* There, `A = PDP⁻¹` needed a basis of eigenvectors, which a matrix may or may not have (`[[1, 1], [0, 1]]` has too few; the quarter-turn has no real ones). For a symmetric matrix none of those failures can happen, and in addition `P⁻¹` becomes `Qᵀ`: no inverse needs to be computed, only a transpose.
3. *Why is `Q⁻¹ = Qᵀ` for a square `Q` with orthonormal columns?* Lesson 027 showed `QᵀQ = I` (the table of dot products among the columns). For a *square* `Q` the other product follows. If `Qx = 0` then `x = QᵀQx = Qᵀ0 = 0`, so `Q` has a trivial nullspace, and a square matrix with a trivial nullspace is invertible (lessons 024 and 025). Multiply `QᵀQ = I` on the right by `Q⁻¹`: `Qᵀ = Q⁻¹`. Then `QQᵀ = QQ⁻¹ = I`. For a tall `Q` this second equation was false; for a square one it is true.
4. *What is it not saying?* It does not say the eigenvectors are unique: each may be multiplied by −1, and when an eigenvalue repeats, any orthonormal basis of its eigenspace will do. It says nothing about matrices that are not symmetric.
5. *What is "spectral"?* The set of eigenvalues of a matrix is called its **spectrum**.

**By hand, every step.** Verify the theorem for `S = [[2, 1], [1, 2]]`. Lesson 026 found eigenvalue 3 with eigenvector `(1, 1)` and eigenvalue 1 with eigenvector `(1, −1)`.

1. Normalize. `‖(1, 1)‖ = √2`, so `q₁ = (1, 1)/√2`. `‖(1, −1)‖ = √2`, so `q₂ = (1, −1)/√2`.
2. Orthogonal: `q₁·q₂ = (1·1 + 1·(−1))/2 = 0`.
3. `Q` has columns `q₁, q₂`: `Q = (1/√2)[[1, 1], [1, −1]]`. `Λ = [[3, 0], [0, 1]]`.
4. `QᵀQ`: entry (1,1) is `q₁·q₁ = (1 + 1)/2 = 1`; entry (1,2) is `q₁·q₂ = 0`; entry (2,2) is `q₂·q₂ = (1 + 1)/2 = 1`. So `QᵀQ = I`.
5. Rebuild `S`. A useful way to multiply `QΛQᵀ` is as a sum of outer products, one per eigenvalue: `QΛQᵀ = λ₁q₁q₁ᵀ + λ₂q₂q₂ᵀ`. (Column `i` of `QΛ` is `λ_i q_i`; a matrix product is the sum over `i` of column `i` of the left factor times row `i` of the right factor.)
6. `q₁q₁ᵀ = (1/2)[[1, 1], [1, 1]]`. (Entry `(r, c)` is component `r` times component `c` of `q₁`.)
7. `q₂q₂ᵀ = (1/2)[[1, −1], [−1, 1]]`.
8. `3q₁q₁ᵀ + 1q₂q₂ᵀ = [[3/2 + 1/2, 3/2 − 1/2], [3/2 − 1/2, 3/2 + 1/2]] = [[2, 1], [1, 2]]`. That is `S`.

Each `q_iq_iᵀ` is the projection matrix onto the line of `q_i` (lesson 027). So step 8 reads: "S is 3 times the projection onto the first eigenvector line plus 1 times the projection onto the second." Check with the projections alone: `q₁q₁ᵀ + q₂q₂ᵀ = (1/2)[[2, 0], [0, 2]] = I`, as it must be, because the two lines together span the plane.

#### Idea 2: eigenvectors for different eigenvalues are orthogonal

**Say it aloud.** "If S u equals lambda u and S v equals mu v, with lambda different from mu, and S is symmetric, then u and v are orthogonal." `μ` is the Greek letter mu, said "mew".

**By hand, every step.** What is to be shown: `uᵀv = 0`. What may be assumed: `Sᵀ = S`, `Su = λu`, `Sv = μv`, `λ ≠ μ`.

1. Compute the number `uᵀSv` in two ways. First way: `uᵀSv = uᵀ(Sv) = uᵀ(μv) = μ(uᵀv)`. (Hypothesis `Sv = μv`; a scalar comes out of a dot product.)
2. Second way: `uᵀSv = (Su)ᵀv`. (The identity of the previous section. This is where symmetry is used.)
3. `(Su)ᵀv = (λu)ᵀv = λ(uᵀv)`. (Hypothesis `Su = λu`.)
4. The two ways give the same number: `λ(uᵀv) = μ(uᵀv)`.
5. Subtract: `(λ − μ)(uᵀv) = 0`.
6. `λ − μ ≠ 0`, so divide by it: `uᵀv = 0`. (This is where `λ ≠ μ` is used.)

Numbers: `u = (1, 1)` with `λ = 3` and `v = (1, −1)` with `μ = 1`. `uᵀSv = (1, 1)·(1, −1) = 0` by the first way (`Sv = v`), and `(Su)ᵀv = (3, 3)·(1, −1) = 0` by the second. Both sides are `3·0 = 1·0`.

What happens without symmetry: `M = [[2, 1], [0, 3]]` has eigenvalue 2 with eigenvector `(1, 0)` and eigenvalue 3 with eigenvector `(1, 1)`. Their dot product is 1, not 0. Step 2 is not available for `M`.

#### Idea 3: the part that is proved here, and the part that is accepted

**How to think about it.** The section is careful about what it proves. Sort the claims.

- *Proved in this section:* eigenvectors of a symmetric matrix for different eigenvalues are orthogonal (Idea 2). And: if `u` is an eigenvector, then `S` maps the set of vectors orthogonal to `u` into itself.
- *Accepted here, proved in lesson 047:* that a real symmetric matrix has at least one real eigenvector at all. The proof needs facts about continuous functions on a sphere that the course teaches later.
- *How the two combine:* once one unit eigenvector `u` exists, restrict attention to the vectors orthogonal to `u`. That set is a subspace of dimension `n − 1`, `S` maps it into itself, and `S` is still symmetric there. "Symmetric there" means the following. Choose an orthonormal basis `b₁, ..., b_{n−1}` of that subspace. Because `Sb_j` stays in the subspace, it is the combination `Sb_j = Σ_i (b_iᵀSb_j) b_i` (lesson 027: coordinates in an orthonormal basis are dot products). So the `(n − 1)`-by-`(n − 1)` matrix `C` with entries `C_ij = b_iᵀSb_j` describes what `S` does inside the subspace, in the coordinates of the `b`'s. It is symmetric: `C_ij = b_iᵀSb_j = (Sb_i)ᵀb_j` (symmetry identity) `= b_jᵀSb_i = C_ji` (a dot product does not depend on the order). An eigenvector `c` of `C` gives the eigenvector `c₁b₁ + ... + c_{n−1}b_{n−1}` of `S`, which lies in the subspace. So the same reasoning gives an eigenvector inside it, orthogonal to `u`. Repeat `n` times. This is a proof by induction on the dimension.

**By hand, every step.** The invariance claim. To be shown: if `Su = λu` and `uᵀv = 0`, then `uᵀ(Sv) = 0`, that is, `Sv` is again orthogonal to `u`.

1. `uᵀ(Sv) = (Su)ᵀv`. (Symmetry identity.)
2. `= (λu)ᵀv = λ(uᵀv)`. (`u` is an eigenvector.)
3. `= λ·0 = 0`. (Hypothesis `uᵀv = 0`.)

Numbers: `u = (1, 1)`. The vectors orthogonal to `u` are the multiples of `(1, −1)`. `S(1, −1) = (1, −1)`: still a multiple of `(1, −1)`, so still orthogonal to `u`. For 2-by-2 matrices that finishes the theorem: the orthogonal complement of the first eigenvector is one line, `S` maps that line into itself, and a nonzero vector that is mapped into its own line is an eigenvector.

For a 2-by-2 symmetric matrix the accepted part can also be checked directly. `[[a, b], [b, d]]` has characteristic polynomial `λ² − (a + d)λ + (ad − b²)`. The quadratic formula (lesson 013) needs the discriminant `(a + d)² − 4(ad − b²) = a² − 2ad + d² + 4b² = (a − d)² + 4b²`. That is a sum of two squares, never negative. So the roots are real, for every symmetric 2-by-2 matrix. (For the quarter-turn `[[0, −1], [1, 0]]`, which is not symmetric, the discriminant is `0 − 4 = −4`, and there are no real roots.)

#### Idea 4: the quadratic form in eigenvector coordinates, and the eigenvalue test

**Say it aloud.** Read `xᵀSx = zᵀΛz = λ₁z₁² + ... + λ_nz_n²` with `z = Qᵀx` as "x transpose S x equals z transpose lambda z, which is the sum of each eigenvalue times the square of the matching coordinate". By meaning: "in eigenvector coordinates the form has no cross terms; it is a weighted sum of squares, and the weights are the eigenvalues".

**By hand, every step.** The general derivation.

1. Put `z = Qᵀx`. Then `x = Qz`. (Multiply `z = Qᵀx` by `Q` and use `QQᵀ = I`.)
2. `xᵀSx = (Qz)ᵀ(QΛQᵀ)(Qz)`. (Substitute `x = Qz` and `S = QΛQᵀ`.)
3. `= zᵀQᵀQΛQᵀQz`. (`(Qz)ᵀ = zᵀQᵀ`.)
4. `= zᵀΛz`. (`QᵀQ = I`, twice.)
5. `= λ₁z₁² + ... + λ_nz_n²`. (`Λ` is diagonal, so the double sum of the previous section keeps only the cells `i = j`.)
6. Also `‖z‖² = zᵀz = xᵀQQᵀx = xᵀx = ‖x‖²`: changing to eigenvector coordinates does not change length, and `z = 0` exactly when `x = 0`.

Numbers. `x = (2, 0)`. Directly: `2·2² + 2·2·0 + 2·0² = 8`. In eigenvector coordinates: `z₁ = q₁·x = 2/√2 = √2` and `z₂ = q₂·x = 2/√2 = √2`. Then `3z₁² + 1z₂² = 3·2 + 2 = 8`. The same. And `‖z‖² = 2 + 2 = 4 = ‖x‖²`.

The eigenvalue test. Claim: a symmetric `S` is PSD exactly when every `λ_i ≥ 0`, and PD exactly when every `λ_i > 0`.

1. Suppose every `λ_i ≥ 0`. Then `xᵀSx = Σ λ_iz_i²` is a sum of nonnegative terms, so it is `≥ 0`: PSD.
2. Suppose every `λ_i > 0` and `x ≠ 0`. Then `z ≠ 0` (step 6 above), so some `z_i² > 0`, and the sum is `> 0`: PD.
3. Suppose some `λ_k < 0`. Test the form at `x = q_k`: then `z` has a 1 in position `k` and zeros elsewhere, so `xᵀSx = λ_k < 0`. Not PSD.
4. Suppose some `λ_k = 0`. At `x = q_k ≠ 0` the form is `0`. Not PD.

Steps 1 and 2 are one direction; steps 3 and 4 are the other ("testing eigenvector coordinates", in the lesson's words). Apply the test: `[[2, 1], [1, 2]]` has eigenvalues 3 and 1, both positive: PD. `[[1, 1], [1, 1]]` has trace 2 and determinant 0, so eigenvalues 2 and 0: PSD, not PD. `diag(1, −1)` has eigenvalues 1 and −1: indefinite. These agree with the sum-of-squares classification of the previous section.

**In Python, line by line.** First plain Python with `math`: the eigenvalues from the quadratic formula, the eigenvectors, the rebuild and the form in both coordinate systems.

<!-- run:028-04 -->
```python
import math

S = [[2.0, 1.0], [1.0, 2.0]]

# Eigenvalues of a symmetric 2-by-2 matrix [[a, b], [b, d]] from the characteristic polynomial
# lambda^2 - (a + d) lambda + (a d - b^2) = 0, solved with the quadratic formula.
a, b, d = S[0][0], S[0][1], S[1][1]
trace = a + d
det = a * d - b * b
disc = trace * trace - 4 * det
print("trace =", trace, " det =", det, " discriminant =", disc, " (= (a - d)^2 + 4 b^2 =", (a - d) ** 2 + 4 * b * b, ")")
lam1 = (trace + math.sqrt(disc)) / 2
lam2 = (trace - math.sqrt(disc)) / 2
print("eigenvalues:", lam1, lam2)

def unit(v):
    n = math.sqrt(v[0] ** 2 + v[1] ** 2)
    return [v[0] / n, v[1] / n]

# For b != 0, (b, lambda - a) solves the first row of (S - lambda I) v = 0.
q1 = unit([b, lam1 - a])
q2 = unit([b, lam2 - a])
print("q1 =", [round(c, 6) for c in q1], " q2 =", [round(c, 6) for c in q2])
print("q1 . q2 =", round(q1[0] * q2[0] + q1[1] * q2[1], 12))

# Rebuild S = lam1 q1 q1^T + lam2 q2 q2^T entry by entry.
rebuilt = [[lam1 * q1[i] * q1[j] + lam2 * q2[i] * q2[j] for j in range(2)] for i in range(2)]
print("lam1 q1 q1^T + lam2 q2 q2^T =", [[round(c, 12) for c in row] for row in rebuilt])

# The quadratic form in eigenvector coordinates z = Q^T x.
x = [2.0, 0.0]
z = [q1[0] * x[0] + q1[1] * x[1], q2[0] * x[0] + q2[1] * x[1]]
direct = sum(x[i] * S[i][j] * x[j] for i in range(2) for j in range(2))
print("x =", x, " z = Q^T x =", [round(c, 6) for c in z])
print("x^T S x =", direct, "  lam1 z1^2 + lam2 z2^2 =", round(lam1 * z[0] ** 2 + lam2 * z[1] ** 2, 12))
```
<!-- out:028-04 -->
```text
trace = 4.0  det = 3.0  discriminant = 4.0  (= (a - d)^2 + 4 b^2 = 4.0 )
eigenvalues: 3.0 1.0
q1 = [0.707107, 0.707107]  q2 = [0.707107, -0.707107]
q1 . q2 = 0.0
lam1 q1 q1^T + lam2 q2 q2^T = [[2.0, 1.0], [1.0, 2.0]]
x = [2.0, 0.0]  z = Q^T x = [1.414214, 1.414214]
x^T S x = 8.0   lam1 z1^2 + lam2 z2^2 = 8.0
```

- `a, b, d` are the three free entries of the symmetric matrix. `trace` and `det` are the two coefficients of the characteristic polynomial, and `disc` is the discriminant. The print shows that it equals `(a − d)² + 4b²`.
- `lam1` and `lam2` are the two roots, `3.0` and `1.0`.
- `unit(v)` divides a vector by its length. The comment explains the eigenvector formula: write a candidate vector as `w = (α, β)` so its scalar components have different names from the eigenvectors. The first row of `(S − λI)w = 0` is `(a − λ)α + bβ = 0`. The choice `w = (b, λ − a)` satisfies it, since `(a − λ)b + b(λ − a) = 0`. The second row gives `b² + (d − λ)(λ − a) = b² − (a − λ)(d − λ) = 0`, because the characteristic equation is `(a − λ)(d − λ) − b² = 0`. Since `b ≠ 0` here, `w` is nonzero and can be normalized. If `b = 0`, the matrix is diagonal and the coordinate vectors supply an eigenbasis instead. For `λ = 3`: `w = (1, 1)`. For `λ = 1`: `w = (1, −1)`.
- `rebuilt` computes `λ₁q₁q₁ᵀ + λ₂q₂q₂ᵀ` entry by entry and prints `[[2.0, 1.0], [1.0, 2.0]]`.
- `z` holds the eigenvector coordinates of `x = (2, 0)`: both print `1.414214`, which is `√2` rounded to six decimal places. The last line prints 8.0 by both routes.

Now NumPy's routine for symmetric matrices, `np.linalg.eigh` (the "h" stands for Hermitian, the complex relative of symmetric). Throughout the NumPy snippets, a printed `True` from `np.allclose` means agreement within its tolerances, even when the print label uses `==`. It does not mean entrywise exact equality. The default test is `abs(a − b) ≤ 1e-8 + 1e-5·abs(b)` for each pair of entries; choose tolerances that fit the scale of the problem.

<!-- run:028-05 -->
```python
import numpy as np

np.set_printoptions(precision=6, suppress=True)
S = np.array([[2.0, 1.0], [1.0, 2.0]])
eigenvalues, Q = np.linalg.eigh(S)
print("eigenvalues (ascending):", eigenvalues)
print("Q (columns are unit eigenvectors):")
print(Q)
print("Q.T @ Q == I:", np.allclose(Q.T @ Q, np.eye(2)), "  Q @ Q.T == I:", np.allclose(Q @ Q.T, np.eye(2)))
Lambda = np.diag(eigenvalues)
print("Q @ Lambda @ Q.T == S:", np.allclose(Q @ Lambda @ Q.T, S))
for i in range(2):
    print(f"S @ q{i + 1} == {eigenvalues[i]:.0f} * q{i + 1}:", np.allclose(S @ Q[:, i], eigenvalues[i] * Q[:, i]))

# Largest first, as the SVD convention orders things.
order = np.argsort(eigenvalues)[::-1]
print("order of indices, largest eigenvalue first:", order)
print("eigenvalues, largest first:", eigenvalues[order])

for name, M in [("[[2, 1], [1, 2]]", S), ("[[1, 1], [1, 1]]", np.array([[1.0, 1.0], [1.0, 1.0]])),
                ("diag(1, -1)", np.diag([1.0, -1.0])), ("diag(-1, -2)", np.diag([-1.0, -2.0]))]:
    values = np.linalg.eigvalsh(M)
    smallest, largest = float(values[0]), float(values[-1])
    if smallest > 1e-12:
        kind = "positive definite"
    elif smallest > -1e-12:
        kind = "positive semidefinite, not definite"
    elif largest > 1e-12:
        kind = "indefinite"                          # one eigenvalue below zero and one above
    elif largest < -1e-12:
        kind = "negative definite"
    else:
        kind = "negative semidefinite, not definite"
    print(f"{name}: eigenvalues {np.round(values, 6) + 0.0} -> {kind}")
```
<!-- out:028-05 -->
```text
eigenvalues (ascending): [1. 3.]
Q (columns are unit eigenvectors):
[[-0.707107  0.707107]
 [ 0.707107  0.707107]]
Q.T @ Q == I: True   Q @ Q.T == I: True
Q @ Lambda @ Q.T == S: True
S @ q1 == 1 * q1: True
S @ q2 == 3 * q2: True
order of indices, largest eigenvalue first: [1 0]
eigenvalues, largest first: [3. 1.]
[[2, 1], [1, 2]]: eigenvalues [1. 3.] -> positive definite
[[1, 1], [1, 1]]: eigenvalues [0. 2.] -> positive semidefinite, not definite
diag(1, -1): eigenvalues [-1.  1.] -> indefinite
diag(-1, -2): eigenvalues [-2. -1.] -> negative definite
```

- `eigenvalues, Q = np.linalg.eigh(S)` returns the eigenvalues in *ascending* order, `[1. 3.]`, and a matrix whose column `i` is a unit eigenvector for `eigenvalues[i]`. So the first column goes with 1 and the second with 3: the opposite of the order used by hand.
- The printed `Q` has first column `(−0.707107, 0.707107)`. That is `−q₂` in the hand notation: the routine chose the opposite sign. Both are unit eigenvectors for the eigenvalue 1.
- The four `True` lines check `QᵀQ = I`, `QQᵀ = I`, `QΛQᵀ = S` and `Sq_i = λ_iq_i`. `np.diag(eigenvalues)` builds the diagonal matrix `Λ` from the vector of eigenvalues. `Q[:, i]` is column `i`.
- `np.argsort(eigenvalues)` returns the indices that would sort the array in ascending order; `[::-1]` reverses them. `eigenvalues[order]` is then largest first. To reorder the eigenvectors the same way, write `Q[:, order]`.
- The last block classifies four matrices from their smallest and largest eigenvalues, with a small tolerance in place of an exact comparison with zero. `np.linalg.eigvalsh` returns only the eigenvalues, in ascending order, so `values[0]` is the smallest and `values[-1]` the largest. The smallest eigenvalue alone decides "positive definite" and "positive semidefinite". It does not decide "indefinite": a negative smallest eigenvalue means the form is negative somewhere, and the form is indefinite only if it is also positive somewhere, that is, if the largest eigenvalue is positive. `diag(−1, −2)` shows the difference: its smallest eigenvalue is `−2`, but its form `−x₁² − 2x₂²` is never positive, so it is negative definite (the "same with the signs reversed" class of the quadratic-form section), not indefinite. Testing only the smallest eigenvalue would have printed "indefinite" for it. The `+ 0.0` turns a float "negative zero" into `0.0` for printing.

**Picture.** The left panel shows three unit vectors before `S` is applied: the eigenvectors `q₁` (solid blue) and `q₂` (solid red), and the vector `x = (1, 0)` (dashed green), which is not an eigenvector. The grey circle is the set of all unit vectors. The two thin dotted lines are the eigenvector directions. The right panel shows where `S` sends each of them. Look first at the blue arrow: it stays on its dotted line and becomes three times as long. The red arrow stays on its line with the same length. The green arrow leaves its original direction: `S(1, 0) = (2, 1)`. The grey circle becomes an ellipse whose long axis lies on the first eigenvector line (half-length 3) and whose short axis lies on the second (half-length 1). Conclude: a symmetric matrix stretches the plane along two perpendicular lines, by its eigenvalues, and does nothing else. (The figure draws `q₂` as `(−1, 1)/√2`, the opposite sign to the lesson's `(1, −1)/√2`. Both lie on the same line, and both are valid.)

![Left: the unit circle with the eigenvectors q1 and q2 of S = [[2,1],[1,2]] and the vector x = (1, 0). Right: their images under S; q1 is tripled on its own line, q2 is unchanged, x turns to (2, 1), and the circle becomes an ellipse with half-axes 3 and 1 along the eigenvector lines](../../figures/028_symmetric_circle.png)

**Common mistake.** Assuming the conclusions of the theorem for a matrix that is not symmetric, or calling the symmetric routine without checking symmetry.

<!-- run:028-06 -->
```python
import numpy as np

M = [[2, 1], [0, 3]]                    # NOT symmetric: M[0][1] = 1 and M[1][0] = 0

def apply(M, v):
    return [M[0][0] * v[0] + M[0][1] * v[1], M[1][0] * v[0] + M[1][1] * v[1]]

# Triangular, so the eigenvalues are the diagonal entries 2 and 3 (lesson 026).
v_two, v_three = [1, 0], [1, 1]
print("M (1, 0) =", apply(M, v_two), "= 2 * (1, 0)")
print("M (1, 1) =", apply(M, v_three), "= 3 * (1, 1)")
print("dot product of the two eigenvectors:", v_two[0] * v_three[0] + v_two[1] * v_three[1], " (not zero: not orthogonal)")

# The mistake: calling the routine for symmetric matrices on a matrix that is not symmetric.
values, vectors = np.linalg.eigh(np.array(M, dtype=float))
print("np.linalg.eigh(M) returns eigenvalues", values, "and eigenvectors")
print(np.abs(vectors))
print("these are the eigenvectors of [[2, 0], [0, 3]]: the entry above the diagonal was never read")
print("check before calling eigh: M equals its transpose?", M == [list(row) for row in zip(*M)])
```
<!-- out:028-06 -->
```text
M (1, 0) = [2, 0] = 2 * (1, 0)
M (1, 1) = [3, 3] = 3 * (1, 1)
dot product of the two eigenvectors: 1  (not zero: not orthogonal)
np.linalg.eigh(M) returns eigenvalues [2. 3.] and eigenvectors
[[1. 0.]
 [0. 1.]]
these are the eigenvectors of [[2, 0], [0, 3]]: the entry above the diagonal was never read
check before calling eigh: M equals its transpose? False
```

- `M = [[2, 1], [0, 3]]` is triangular, so its eigenvalues are its diagonal entries 2 and 3 (lesson 026). The first two prints verify the eigenvectors `(1, 0)` and `(1, 1)` by multiplying.
- Their dot product is 1: eigenvectors of a non-symmetric matrix need not be orthogonal.
- `np.linalg.eigh` raises no error on `M`. It returns the eigenvalues 2 and 3 with the eigenvectors `(1, 0)` and `(0, 1)`: an orthonormal pair, and the second one is *wrong* for `M`, since `M(0, 1) = (1, 3)`, which is not a multiple of `(0, 1)`. The routine reads only the lower triangle of its input and assumes the rest by symmetry, so it worked on `[[2, 0], [0, 3]]`.
- How to notice: the snippet keeps `M` as a Python list, so `M.T` would raise `AttributeError: 'list' object has no attribute 'T'`. First convert it with `M_array = np.asarray(M, dtype=float)`, then test `np.allclose(M_array, M_array.T)` before calling `eigh`; here the result is `False`. This checks symmetry within a tolerance; the list comparison printed above checks these integer entries exactly. The repair for a matrix that is not symmetric: use `np.linalg.eig` (no "h"), and do not expect orthogonal eigenvectors.

**Why a researcher cares.** Symmetric matrices are where eigenvalues are safe to interpret. For a loss with continuous second derivatives, `xᵀHx = Σ λ_iz_i²` says the curvature along eigenvector `i` is `λ_i`. On the quadratic loss `(1/2)xᵀHx` with `H` positive definite (every `λ_i > 0`), the largest eigenvalue limits the stable constant learning rate, and the ratio of largest to smallest measures the spread of curvatures that can cause slow zig-zagging. For a general smooth loss this is a local quadratic model, not a global step-size guarantee. Without that condition the ratio means nothing of the kind: for `H = diag(3, 0)` it is `3/0`, undefined, and for `H = diag(1, −10)` it is `−0.1`; at a stationary point this indefinite Hessian implies a saddle. On the quadratic `(1/2)xᵀHx` one gradient step with learning rate `η` multiplies the coordinate along eigenvector `i` by `1 − ηλ_i`; along the second eigenvector that factor is `1 + 10η`, larger than 1 for every positive `η`, so gradient descent moves away from the point there, and no zig-zag toward a minimum is being measured. The main tutorial states this in [17.5](../../../tutorial/17_linear_algebra_deeper.md#175-eigenvalues-and-eigenvectors-briefly) and uses `np.linalg.eigh` on this very matrix, reporting eigenvalues `[1. 3.]` with eigenvectors `[−1, 1]/√2` and `[1, 1]/√2` and the remark "signs are arbitrary": the same order and the same sign as the output above. The weight matrices of a Transformer, by contrast, are not symmetric and usually not square, so papers that analyse them use singular values. Reading an "eigenvalue spectrum" plot, first ask: of which symmetric matrix (`WᵀW`? a Hessian? a covariance?).

## Singular values extend directional scaling to rectangular maps

A rectangular m-by-n matrix need not have ordinary eigenvalues. But AᵀA is a symmetric n-by-n PSD matrix. Its orthonormal eigenvectors v_i have eigenvalues λ_i≥0. Their nonnegative square roots supply the singular values, ordered from largest to smallest. The conventional singular-value list has min(m,n) entries; when n>m, AᵀA has n−m additional zero eigenvalues beyond that list. One may use an n-entry zero-padded list when discussing all input directions, but should state that convention. The positive singular values are the same in either convention.

For σ_i>0, define `u_i=Av_i/σ_i`. Then u_i has norm one, and distinct such vectors are orthogonal:

```text
u_iᵀu_j = v_iᵀAᵀAv_j/(σ_iσ_j)
        = λ_j v_iᵀv_j/(σ_iσ_j).
```

This equals one for i=j and zero otherwise. V's columns are input directions; U's columns are corresponding output directions. The map satisfies `Av_i=σ_i u_i`. A zero singular value means Av_i=0, a nullspace direction.

With r=rank(A), retain the r positive singular values and their vectors. The **compact singular value decomposition**, SVD, is:

```text
A = U_r Σ_r V_rᵀ,
U_r: m-by-r,  Σ_r: r-by-r diagonal,  V_r: n-by-r.
```

To see why it reconstructs A, expand any input in the full orthonormal eigenbasis of AᵀA. Positive-singular-value directions contribute σ_i u_i times their coordinates; zero directions contribute nothing. Thus A equals `Σ_{i=1}^r σ_i u_i v_iᵀ`. Each **outer product** u_i v_iᵀ is a matrix mapping x to u_i(v_iᵀx). A full SVD extends U and V to square orthogonal matrices and uses an m-by-n diagonal-shaped Σ, including zeros.

The extension can be constructed with the finite basis-extension argument of lesson 025. Append vectors outside the current span, then apply Gram–Schmidt. The already orthonormal starting vectors remain unchanged; each appended vector has a nonzero remainder because it was outside the preceding span. Normalizing each remainder completes the orthonormal basis. V already has the full eigenbasis of AᵀA available; U's additional directions complete the output space.

Handle rank zero explicitly: A is the zero matrix, there are no positive singular values, and the outer-product sum is the empty sum, the zero matrix of shape m-by-n. No division by a zero singular value occurs. One may represent the compact factors with zero-length inner dimensions, but our concrete Python list examples do not depend on an empty-matrix storage convention.

### Step by step: singular values and the SVD of a rectangular matrix

This part builds the singular value decomposition from the previous section's theorem, one step at a time, on the 2-by-2 example `A = [[3, 0], [4, 5]]`. It derives why the output directions are orthonormal, counts singular values under both conventions, rebuilds `A` from outer products, and shows what the three factors do to the unit circle.

#### Idea 1: the plan

**Say it aloud.** Read `Av_i = σ_iu_i` as "A v-i equals sigma-i u-i". By meaning: "the map sends the unit input direction v-i to the unit output direction u-i, stretched by the factor sigma-i". `σ` is the Greek letter sigma (lower case); `Σ` is capital sigma, used here for the diagonal matrix of singular values. In `UΣVᵀ` the symbol `Σ` is a matrix, not the summation sign. Elsewhere in this lesson the same symbol `Σ` is also used as the summation sign (as in `Σ_{i=1}^r`); read the definition and the role of the subscript. In `Σ_{i=1}^r σ_iu_iv_iᵀ`, the changing index `i` says which terms to add; `Σ_i` is shorthand for such a sum when its range has been stated. In `U_rΣ_rV_rᵀ`, the fixed rank `r` labels the `r`-by-`r` diagonal matrix `Σ_r`, read "sigma sub r". A subscript alone does not make `Σ` a sum. The `σ_i` are **singular values**, the `v_i` **right singular vectors** (they sit on the right in `UΣVᵀ` and live in the input space), the `u_i` **left singular vectors** (output space).

**How to think about it.**

1. *What problem is being solved?* A rectangular matrix maps `ℝⁿ` to `ℝᵐ`, two different spaces. "Av is a multiple of v" cannot even be asked when `m ≠ n`. The replacement question is: are there perpendicular input directions whose images are also perpendicular? If so, in those two bases the map is a stretch of each coordinate and nothing else.
2. *Where do the input directions come from?* From the symmetric PSD matrix `AᵀA` (`n`-by-`n`). The spectral theorem gives it orthonormal eigenvectors `v₁, ..., v_n` with eigenvalues `λ_i ≥ 0`.
3. *Why those?* Because `‖Av_i‖² = v_iᵀAᵀAv_i = v_iᵀ(λ_iv_i) = λ_i`. The eigenvalue of `AᵀA` is the *squared length* of the image of `v_i`. So the length of `Av_i` is `√λ_i`. That number is the singular value `σ_i`.
4. *Where do the output directions come from?* Divide each image by its length: `u_i = Av_i/σ_i`, for the `i` with `σ_i > 0`.
5. *What must still be proved?* That the `u_i` are orthogonal to each other. That is the displayed calculation in the section.
6. *What is fixed and what is chosen?* The singular values are determined by `A`. The vectors are determined up to sign, and up to more freedom when singular values repeat.

**By hand, every step.** The orthonormality of the `u_i`. To be shown: `u_iᵀu_j` is 1 when `i = j` and 0 otherwise, for indices with positive singular values. Assumed: `AᵀAv_j = λ_jv_j`, the `v`'s orthonormal, `σ_i = √λ_i > 0`, `u_i = Av_i/σ_i`.

1. `u_iᵀu_j = (Av_i/σ_i)ᵀ(Av_j/σ_j)`. (Definition of the `u`'s.)
2. `= (v_iᵀAᵀ)(Av_j)/(σ_iσ_j)`. (Transpose of a product; the scalars come out.)
3. `= v_iᵀ(AᵀAv_j)/(σ_iσ_j)`. (Regroup.)
4. `= v_iᵀ(λ_jv_j)/(σ_iσ_j)`. (`v_j` is an eigenvector of `AᵀA`.)
5. `= λ_j(v_iᵀv_j)/(σ_iσ_j)`. (The scalar `λ_j` comes out.)
6. If `i ≠ j`: `v_iᵀv_j = 0`, so the result is 0. (The `v`'s are orthogonal.)
7. If `i = j`: `v_iᵀv_i = 1` and `λ_i/(σ_iσ_i) = λ_i/λ_i = 1`. (The `v`'s have length one; `σ_i² = λ_i`.)

Now the 2-by-2 example in full: `A = [[3, 0], [4, 5]]`.

1. `AᵀA`. The columns of `A` are `a₁ = (3, 4)` and `a₂ = (0, 5)`. Entry (1,1): `a₁·a₁ = 9 + 16 = 25`. Entry (1,2): `a₁·a₂ = 0 + 20 = 20`. Entry (2,2): `a₂·a₂ = 0 + 25 = 25`. So `AᵀA = [[25, 20], [20, 25]]`.
2. Characteristic polynomial: `(25 − λ)² − 20·20 = 0`. (Determinant of `AᵀA − λI`, lesson 026.)
3. `(25 − λ)² = 400`, so `25 − λ = 20` or `25 − λ = −20`. (Square roots of both signs.)
4. `λ = 5` or `λ = 45`. Order them largest first: `λ₁ = 45`, `λ₂ = 5`. Check with the trace: `45 + 5 = 50 = 25 + 25`.
5. Singular values: `σ₁ = √45 = √(9·5) = 3√5 ≈ 6.708` and `σ₂ = √5 ≈ 2.236`.
6. Write a candidate eigenvector as `w = (α, β)`, with scalar components `α` and `β`. For `λ₁ = 45`, `(AᵀA − 45I)w = 0` gives `−20α + 20β = 0`, so `β = α`. The second row is the negative of the first. Normalize a nonzero choice to get the whole vector `v₁ = (1, 1)/√2`.
7. For `λ₂ = 5`, both rows give `20α + 20β = 0`, so `β = −α`. Choose and normalize `w = (−1, 1)` to get `v₂ = (−1, 1)/√2`. (The sign is a choice. This one makes the picture below a pure rotation.)
8. `Av₁ = (3·1 + 0·1, 4·1 + 5·1)/√2 = (3, 9)/√2`.
9. Its length: `√(9 + 81)/√2 = √90/√2 = √45 = 3√5`. That equals `σ₁`, as point 3 of the plan said it must.
10. `u₁ = Av₁/σ₁ = (3, 9)/(√2·3√5) = (3, 9)/(3√10) = (1, 3)/√10`.
11. `Av₂ = (3·(−1) + 0, 4·(−1) + 5·1)/√2 = (−3, 1)/√2`. Length: `√10/√2 = √5 = σ₂`.
12. `u₂ = Av₂/σ₂ = (−3, 1)/(√2·√5) = (−3, 1)/√10`.
13. Check: `u₁·u₂ = (1·(−3) + 3·1)/10 = 0`. `u₁·u₁ = (1 + 9)/10 = 1`. `u₂·u₂ = (9 + 1)/10 = 1`.

Result: `A = UΣVᵀ` with `U = (1/√10)[[1, −3], [3, 1]]`, `Σ = [[3√5, 0], [0, √5]]`, `V = (1/√2)[[1, −1], [1, 1]]`.

Check by a different route. For a square matrix, `|det A|` must equal the product of the singular values: `det(A) = det(U)det(Σ)det(Vᵀ)`, and a square orthogonal matrix has determinant `±1` (lesson 027). `det A = 3·5 − 0·4 = 15`, and `σ₁σ₂ = 3√5·√5 = 15`. Agreed.

#### Idea 2: A as a sum of outer products

**Say it aloud.** Read `A = Σ_{i=1}^r σ_iu_iv_iᵀ` as "A equals the sum, for i from one to r, of sigma-i times u-i times v-i transpose". By meaning: "A is a sum of r simple matrices; each one reads the coordinate of the input along v-i and writes that amount, scaled by sigma-i, along u-i". Here the leading `Σ` is the summation sign.

**How to think about it.** An **outer product** `uvᵀ` is a column times a row. It is an `m`-by-`n` matrix whose entry `(r, c)` is `u_r v_c`. Applied to a vector: `(uvᵀ)x = u(vᵀx)`, the number `v·x` times the vector `u`. Every column of `uvᵀ` is a multiple of `u`, so it has rank one (when `u` and `v` are nonzero). Why does the sum rebuild `A`? Take any input `x` and write it in the orthonormal basis of the `v`'s: `x = (v₁ᵀx)v₁ + ... + (v_nᵀx)v_n`. Apply `A`, which is linear: `Ax = (v₁ᵀx)Av₁ + ... + (v_nᵀx)Av_n`. Replace each `Av_i` by `σ_iu_i`, and drop the terms with `σ_i = 0`, for which `Av_i = 0`. What is left is `Σ_{i≤r} σ_iu_i(v_iᵀx)`, which is the sum of outer products applied to `x`. Two matrices that agree on every `x` are equal.

**By hand, every step.** Rebuild the 2-by-2 example.

1. `u₁v₁ᵀ = (1/√10)(1/√2)·[[1·1, 1·1], [3·1, 3·1]] = (1/√20)[[1, 1], [3, 3]]`.
2. `σ₁/√20 = 3√5/(2√5) = 3/2`. (`√20 = √(4·5) = 2√5`.)
3. `σ₁u₁v₁ᵀ = (3/2)[[1, 1], [3, 3]] = [[3/2, 3/2], [9/2, 9/2]]`.
4. `u₂v₂ᵀ = (1/√20)·[[(−3)(−1), (−3)(1)], [(1)(−1), (1)(1)]] = (1/√20)[[3, −3], [−1, 1]]`.
5. `σ₂/√20 = √5/(2√5) = 1/2`.
6. `σ₂u₂v₂ᵀ = (1/2)[[3, −3], [−1, 1]] = [[3/2, −3/2], [−1/2, 1/2]]`.
7. Add: `[[3/2 + 3/2, 3/2 − 3/2], [9/2 − 1/2, 9/2 + 1/2]] = [[3, 0], [4, 5]]`. That is `A`.

**In Python, line by line.** Plain Python with `math`, following the hand steps.

<!-- run:028-07 -->
```python
import math
from fractions import Fraction as F

A = [[3, 0], [4, 5]]

# Step 1: the Gram matrix A^T A.
G = [[sum(A[k][i] * A[k][j] for k in range(2)) for j in range(2)] for i in range(2)]
print("A^T A =", G)

# Step 2: its eigenvalues from lambda^2 - trace*lambda + det = 0.
trace = G[0][0] + G[1][1]
det = G[0][0] * G[1][1] - G[0][1] * G[1][0]
root = math.isqrt(trace * trace - 4 * det)
lam = [F(trace + root, 2), F(trace - root, 2)]
print("trace =", trace, " det =", det, " eigenvalues =", [str(value) for value in lam])
sigma = [math.sqrt(value) for value in lam]
print("singular values =", [round(value, 6) for value in sigma], " (3*sqrt(5) =", round(3 * math.sqrt(5), 6),
      ", sqrt(5) =", round(math.sqrt(5), 6), ")")

# Step 3: right singular vectors (eigenvectors of A^T A), then u_i = A v_i / sigma_i.
s = 1 / math.sqrt(2)
V = [[s, s], [-s, s]]                     # V[i] is v_(i+1): v1 = (1, 1)/sqrt 2, v2 = (-1, 1)/sqrt 2
U = []
for i in range(2):
    Av = [A[0][0] * V[i][0] + A[0][1] * V[i][1], A[1][0] * V[i][0] + A[1][1] * V[i][1]]
    u = [Av[0] / sigma[i], Av[1] / sigma[i]]
    U.append(u)
    print(f"A v{i + 1} = {[round(c, 6) for c in Av]},  length {math.hypot(*Av):.6f},  u{i + 1} = {[round(c, 6) for c in u]}")
print("hand values: 1/sqrt(10) =", round(1 / math.sqrt(10), 6), " 3/sqrt(10) =", round(3 / math.sqrt(10), 6))
print("u1 . u2 =", round(U[0][0] * U[1][0] + U[0][1] * U[1][1], 12) + 0.0)

# Step 4: rebuild A as the sum of two outer products sigma_i u_i v_i^T.
pieces = [[[sigma[i] * U[i][r] * V[i][c] for c in range(2)] for r in range(2)] for i in range(2)]
for i in range(2):
    print(f"sigma{i + 1} u{i + 1} v{i + 1}^T =", [[round(c, 6) for c in row] for row in pieces[i]])
total = [[round(pieces[0][r][c] + pieces[1][r][c], 9) for c in range(2)] for r in range(2)]
print("sum =", total)
```
<!-- out:028-07 -->
```text
A^T A = [[25, 20], [20, 25]]
trace = 50  det = 225  eigenvalues = ['45', '5']
singular values = [6.708204, 2.236068]  (3*sqrt(5) = 6.708204 , sqrt(5) = 2.236068 )
A v1 = [2.12132, 6.363961],  length 6.708204,  u1 = [0.316228, 0.948683]
A v2 = [-2.12132, 0.707107],  length 2.236068,  u2 = [-0.948683, 0.316228]
hand values: 1/sqrt(10) = 0.316228  3/sqrt(10) = 0.948683
u1 . u2 = 0.0
sigma1 u1 v1^T = [[1.5, 1.5], [4.5, 4.5]]
sigma2 u2 v2^T = [[1.5, -1.5], [-0.5, 0.5]]
sum = [[3.0, 0.0], [4.0, 5.0]]
```

- `G` is `AᵀA`, built as dot products of columns: `sum(A[k][i] * A[k][j] for k in range(2))` runs down column `i` and column `j` together.
- `math.isqrt` is the exact integer square root; the discriminant `50² − 4·225 = 1600` has root 40, so the eigenvalues are `(50 + 40)/2 = 45` and `(50 − 40)/2 = 5`, held as exact fractions.
- `sigma` holds their square roots as floats, `6.708204` and `2.236068`.
- `V[i]` is the `i`-th right singular vector. Here `V` is only a list of the two vectors, one per inner list. Read as a matrix (a list of rows, the convention of the other snippets), it would have the `v`'s as its *rows*, which is `Vᵀ`, the layout NumPy calls `Vh`, not the matrix `V` of the hand result, whose *columns* are the `v`'s. The code never uses it as a matrix, so nothing goes wrong here; the next snippet and the common mistake below return to the difference. The loop computes `Av`, prints its length (which equals `sigma[i]`), and divides by `sigma[i]` to get `u`.
- `pieces[i]` is the matrix `σ_iu_iv_iᵀ`, built entry by entry as `sigma[i] * U[i][r] * V[i][c]`. The two printed pieces are those of hand steps 3 and 6, and their sum is `A`.

The same with NumPy.

<!-- run:028-08 -->
```python
import numpy as np

np.set_printoptions(precision=6, suppress=True)
A = np.array([[3.0, 0.0], [4.0, 5.0]])
U, s, Vh = np.linalg.svd(A)
print("U.shape, s.shape, Vh.shape =", U.shape, s.shape, Vh.shape)
print("s =", s, " s**2 =", s ** 2)
print("eigenvalues of A.T @ A, largest first:", np.linalg.eigvalsh(A.T @ A)[::-1])
print("U @ np.diag(s) @ Vh == A:", np.allclose(U @ np.diag(s) @ Vh, A))
print("U.T @ U == I:", np.allclose(U.T @ U, np.eye(2)), "  Vh @ Vh.T == I:", np.allclose(Vh @ Vh.T, np.eye(2)))
for i in range(2):
    v = Vh[i]                  # row i of Vh is the right singular vector v_(i+1)
    u = U[:, i]                # column i of U is the left singular vector u_(i+1)
    print(f"A @ v{i + 1} == s[{i}] * u{i + 1}:", np.allclose(A @ v, s[i] * u))
print("|U| =")
print(np.abs(U))
print("|Vh| =")
print(np.abs(Vh))
print("|det A| =", round(abs(float(np.linalg.det(A))), 6), "  product of singular values =", round(float(s[0] * s[1]), 6))

# What the unit circle becomes: the longest and shortest images.
angles = np.linspace(0.0, 2.0 * np.pi, 3601)
circle = np.vstack([np.cos(angles), np.sin(angles)])       # each column is a unit vector
lengths = np.linalg.norm(A @ circle, axis=0)
print("longest image of a unit vector:", round(float(lengths.max()), 4), "  shortest:", round(float(lengths.min()), 4))
```
<!-- out:028-08 -->
```text
U.shape, s.shape, Vh.shape = (2, 2) (2,) (2, 2)
s = [6.708204 2.236068]  s**2 = [45.  5.]
eigenvalues of A.T @ A, largest first: [45.  5.]
U @ np.diag(s) @ Vh == A: True
U.T @ U == I: True   Vh @ Vh.T == I: True
A @ v1 == s[0] * u1: True
A @ v2 == s[1] * u2: True
|U| =
[[0.316228 0.948683]
 [0.948683 0.316228]]
|Vh| =
[[0.707107 0.707107]
 [0.707107 0.707107]]
|det A| = 15.0   product of singular values = 15.0
longest image of a unit vector: 6.7082   shortest: 2.2361
```

- `U, s, Vh = np.linalg.svd(A)` returns three things. `s` is a 1-D array of singular values in descending order, not a matrix. `Vh` is `Vᵀ`, already transposed: its *rows* are the right singular vectors.
- `s**2` prints `[45. 5.]`, the eigenvalues of `AᵀA`, confirmed on the next line by `np.linalg.eigvalsh(A.T @ A)[::-1]`.
- `U @ np.diag(s) @ Vh` rebuilds `A`: here `np.diag(s)` turns the vector into the diagonal matrix `Σ`.
- In the loop, `Vh[i]` is row `i` of `Vh`, the vector `v_{i+1}`; `U[:, i]` is column `i` of `U`, the vector `u_{i+1}`. Both checks `A v = σ u` print `True`.
- The absolute values `|U|` and `|Vh|` are printed to compare magnitudes in this example, whose singular values are distinct. They do not validate signs or a general SVD; use the orthonormality and reconstruction checks above. To six decimal places, `1/√10 ≈ 0.316228`, `3/√10 ≈ 0.948683`, and `1/√2 ≈ 0.707107`.
- `|det A|` and the product of the singular values both print 15.
- The last four lines sample 3601 unit vectors around the circle as the columns of `circle`, apply `A` to all of them at once, and take the length of each image (`axis=0` means "down each column"). The sampled longest and shortest lengths print as `6.7082` and `2.2361`; they agree with `σ₁` and `σ₂` to four decimal places. Sampling alone does not prove these are the extrema; problem 7 gives the largest-stretch proof.

**Picture.** Four panels, read left to right; they apply `Vᵀ`, then `Σ`, then `U` to the unit circle, which is how `A = UΣVᵀ` acts on a vector. Three vectors are followed through all panels: `v₁` (solid blue), `v₂` (dashed red) and `x = (1, 0)` (dotted green). First panel: the unit circle and the two input directions, at 45° and 135°. Second panel, after `Vᵀ`: everything has turned 45° clockwise, so `v₁` lies on the horizontal axis and `v₂` on the vertical axis; the circle is still a circle, because a rotation does not change lengths. Third panel, after `Σ` (the axes now run to ±7): the horizontal coordinate is multiplied by `σ₁ ≈ 6.71` and the vertical one by `σ₂ ≈ 2.24`; the circle becomes an ellipse lying along the axes. Fourth panel, after `U`: the ellipse is turned about 71.6° anticlockwise. The blue arrow is now `σ₁u₁ = Av₁` and the red one is `σ₂u₂ = Av₂`: the long and short half-axes of the ellipse. The green arrow ends at `Ax = (3, 4)`, the first column of `A`. Conclude: every matrix does this to the unit sphere of its input space: rotate (or reflect), stretch along perpendicular axes, rotate (or reflect) again. The singular values are the half-lengths of the resulting ellipse.

![Four panels showing the unit circle and the vectors v1, v2 and x = (1, 0): at the start; after the rotation V transpose; after the stretch by 6.71 and 2.24; after the rotation U, where the circle has become a tilted ellipse with half-axes sigma1 u1 and sigma2 u2](../../figures/028_svd_unit_circle.png)

**Moving picture.** [SVD turns a circle into an ellipse](../../viz/pages/028_svd_circle_to_ellipse.html) For A = [[3, 0], [4, 5]], follow the unit circle through Vᵀ, Σ and U. The half-axis lengths become 3√5 and √5, and their product equals |det A| = 15. Open the file in a browser (double-click it; it needs no server and no internet). It has 6 steps with a line to say aloud at each, a slider through the three moves and a switch to follow x = (1, 0), 2 questions to answer before you look, and a Python program that prints the same numbers. First compute AᵀA and its eigenvalues 45 and 5 by hand.

#### Idea 3: how many singular values, and the two conventions

**Say it aloud.** "An m-by-n matrix has min of m and n singular values in the usual convention. A-transpose-A has n eigenvalues. When n is greater than m, the extra n minus m eigenvalues are zero."

**How to think about it.** Count carefully, because library output follows the first convention and the derivation follows the second.

1. `AᵀA` is `n`-by-`n`, so it has `n` eigenvalues, hence `n` square roots.
2. The rank of `A` is at most `min(m, n)` (lesson 025), and the number of *positive* singular values equals the rank `r`. So at most `min(m, n)` of them are positive. Why the count equals the rank: let `p` be the number of positive singular values, ordered first, so `σ₁, ..., σ_p > 0` and `Av_i = 0` for `i > p`. (a) Every output `Ax` is a combination of `u₁, ..., u_p`: write `x = (v₁ᵀx)v₁ + ... + (v_nᵀx)v_n` in the orthonormal basis of the `v`'s, apply `A`, and replace `Av_i` by `σ_iu_i` for `i ≤ p` and by `0` for `i > p`, giving `Ax = σ₁(v₁ᵀx)u₁ + ... + σ_p(v_pᵀx)u_p`. (b) Each `u_i` with `i ≤ p` is itself an output: `u_i = A(v_i/σ_i)`. By (a) and (b), `u₁, ..., u_p` span exactly `col(A)`. (c) They are orthonormal (the calculation in "By hand" of Idea 1), and orthonormal vectors are independent (lesson 027: take the dot product of a vanishing combination with each `u_j`). So `u₁, ..., u_p` is a basis of `col(A)`, and `p = dim col(A) = rank(A)`. This is what the section's "With r = rank(A), retain the r positive singular values" relies on.
3. If `n > m` (a wide matrix: more inputs than outputs), the nullspace has dimension at least `n − m` (rank plus nullity equals `n`, lesson 025), so at least `n − m` of the `v_i` are sent to zero. Those are the "additional zero eigenvalues beyond that list".
4. The usual convention lists `min(m, n)` values. The positive ones are the same in both conventions, and those are the ones that carry the map.
5. Shapes of the three forms of the SVD of an `m`-by-`n` matrix of rank `r`. **Compact**: `U_r` is `m`-by-`r`, `Σ_r` is `r`-by-`r`, `V_r` is `n`-by-`r`; only positive singular values. **Thin** (NumPy's `full_matrices=False`): `k = min(m, n)` columns, zeros included. **Full**: `U` is `m`-by-`m`, `Σ` is `m`-by-`n` with the singular values on its diagonal and zeros elsewhere, `V` is `n`-by-`n`; both `U` and `V` are square orthogonal matrices.
6. *Rank zero.* The zero matrix has no positive singular value. The sum of outer products has no terms; an empty sum is the zero matrix. Nothing is divided by zero, because no `u_i` is ever formed.

**In Python, line by line.** NumPy, on a wide matrix and on the zero matrix.

<!-- run:028-09 -->
```python
import numpy as np

np.set_printoptions(precision=6, suppress=True)

wide = np.array([[1.0, 1.0]])                  # 1 row, 2 columns: m = 1, n = 2
U, s, Vh = np.linalg.svd(wide)
print("wide A = [1 1]: shapes U", U.shape, " s", s.shape, " Vh", Vh.shape)
print("  singular values:", s, " (one value: min(m, n) = 1; sqrt(2) =", round(float(np.sqrt(2.0)), 6), ")")
print("  eigenvalues of A^T A (2-by-2), largest first:", np.linalg.eigvalsh(wide.T @ wide)[::-1] + 0.0,
      " (two values: one extra zero)")
print("  A @ (second row of Vh) =", wide @ Vh[1] + 0.0, " (an input direction the map sends to zero)")

zero = np.zeros((3, 2))                        # the rank-zero case
U, s, Vh = np.linalg.svd(zero)
print("zero 3-by-2 matrix: singular values", s, " rank", int(np.linalg.matrix_rank(zero)))
print("  pseudoinverse shape", np.linalg.pinv(zero).shape, " all entries zero:", bool(np.all(np.linalg.pinv(zero) == 0.0)))
```
<!-- out:028-09 -->
```text
wide A = [1 1]: shapes U (1, 1)  s (1,)  Vh (2, 2)
  singular values: [1.414214]  (one value: min(m, n) = 1; sqrt(2) = 1.414214 )
  eigenvalues of A^T A (2-by-2), largest first: [2. 0.]  (two values: one extra zero)
  A @ (second row of Vh) = [0.]  (an input direction the map sends to zero)
zero 3-by-2 matrix: singular values [0. 0.]  rank 0
  pseudoinverse shape (2, 3)  all entries zero: True
```

- `wide` is 1-by-2. `np.linalg.svd` returns `U` of shape `(1, 1)`, one singular value printed as `1.414214 ≈ √2` (six decimal places), and `Vh` of shape `(2, 2)`.
- `AᵀA` is 2-by-2 with eigenvalues 2 and 0: one more than the singular-value list, and the extra one is zero.
- The second row of `Vh` is the input direction that the map sends to zero; the product prints `[0.]`.
- For the 3-by-2 zero matrix both singular values are 0, the rank is 0, and `np.linalg.pinv` returns a 2-by-3 matrix of zeros (the pseudoinverse is the subject of a later section).

**Common mistake.** Calling the singular values "the eigenvalues of A". The lesson's translation practice repairs this sentence. For the 2-by-2 example the difference is concrete: `A = [[3, 0], [4, 5]]` is triangular, so its eigenvalues are its diagonal entries 3 and 5 (lesson 026). Its singular values are `3√5 ≈ 6.71` and `√5 ≈ 2.24`. No eigenvalue equals a singular value. What they share is the product: `3·5 = 15 = 3√5·√5`, the absolute determinant. (With the rounded decimals, `6.71·2.24 = 15.0304`; the extra `0.0304` comes from rounding `σ₁` and `σ₂` to two decimals, so write `6.71·2.24 ≈ 15`, not `=`.) How to notice: singular values are never negative and exist for every shape; eigenvalues need a square matrix and can be negative or complex. The repair: "the singular values are the square roots of the eigenvalues of `AᵀA`". They equal the absolute values of the eigenvalues of `A` only in special cases, for example when `A` is symmetric (exercise 3).

**Why a researcher cares.** The main tutorial decomposes a real weight matrix this way. [17.6 The SVD and the Eckart–Young theorem](../../../tutorial/17_linear_algebra_deeper.md#176-the-svd-and-the-eckartyoung-theorem) takes GPT-2's layer-0 MLP input matrix (768 by 3072), calls `torch.linalg.svd(Wfc, full_matrices=False)` (`code/11_linear_algebra_lora.py`, line 211), and prints the shapes `U (768, 768), Sigma (768,), V^T (768, 3072)`, the checks `||U^T U - I||_max = 6.9e-15`, and singular values from `sigma_1 = 42.105` down to `sigma_768 = 0.949`. Every item on that list is something this section taught you to read: 768 singular values because `min(768, 3072) = 768`; `Sigma` returned as a vector; `V^T` returned already transposed. One warning when you cross between the two texts: the tutorial multiplies row vectors on the left (`xW`), so there the columns of `U` are the *input* directions and the rows of `Vᵀ` the *output* directions, the reverse of this lesson's column convention. Before you interpret a singular vector, check which side the vectors are multiplied on.

## Construct an SVD by hand

Take A=[[1,1],[1,1],[0,0]], a 3-by-2 matrix. Then AᵀA=[[2,2],[2,2]], with eigenvalues four and zero. Choose `v₁=(1,1)/√2`, `v₂=(1,−1)/√2`. The only positive singular value is two, and `u₁=Av₁/2=(1,1,0)/√2`. The compact factorization is:

```text
A = 2 u₁ v₁ᵀ.
```

Every entry can be checked by multiplication. Its rank is one, its nullspace is span(v₂), and its output column space is span(u₁). A unit input in direction v₁ becomes a vector of length two; a unit input in direction v₂ disappears.

Changing the signs of both u₁ and v₁ leaves their outer product unchanged. Repeated singular values also allow different orthonormal bases within the corresponding subspaces. A decomposition is not generally unique in its individual vectors; the reconstructed map is the object that must agree.

### Step by step: the lesson's rank-one SVD, with every entry

This part repeats the construction on the 3-by-2 example `A = [[1, 1], [1, 1], [0, 0]]`, where one singular value is zero, extends the compact factorization to a full one, and looks at what is and is not unique.

**Say it aloud.** Read `A = 2u₁v₁ᵀ` as "A equals two times u-one v-one transpose". By meaning: "A reads the coordinate of the input along v-one, doubles it, and writes it along u-one. It does nothing else."

**How to think about it.** Before computing, look at the matrix and predict.

1. *Shape.* 3 rows, 2 columns: inputs in `ℝ²`, outputs in `ℝ³`. At most `min(3, 2) = 2` singular values.
2. *Rank.* The two columns are equal, so the rank is 1. Expect one positive singular value and one zero.
3. *Nullspace.* `A(θ₁, θ₂) = (θ₁ + θ₂, θ₁ + θ₂, 0)`. This is zero when `θ₂ = −θ₁`: the direction `(1, −1)`. Expect `v₂` along `(1, −1)`.
4. *Column space.* Every output is a multiple of `(1, 1, 0)`. Expect `u₁` along `(1, 1, 0)`.
5. *The singular value.* The input direction orthogonal to the nullspace is `(1, 1)/√2`. Its image is `(2, 2, 0)/√2`, of length `√(4 + 4)/√2 = 2`. Expect `σ₁ = 2`.

The computation below confirms each prediction. Predicting first, from rank, nullspace and column space, is how an experienced reader checks an SVD.

**By hand, every step.**

1. `AᵀA`. Each column of `A` is `(1, 1, 0)`, and `(1, 1, 0)·(1, 1, 0) = 2`. All four entries are 2: `AᵀA = [[2, 2], [2, 2]]`.
2. Characteristic polynomial: `(2 − λ)² − 2·2 = λ² − 4λ + 4 − 4 = λ² − 4λ = λ(λ − 4)`.
3. Roots: `λ₁ = 4`, `λ₂ = 0`. (A product is zero when a factor is zero.)
4. `σ₁ = √4 = 2`. `λ₂ = 0` gives no positive singular value.
5. Write the candidate as `w = (α, β)`. For eigenvalue 4, `(AᵀA − 4I)w = 0` gives `−2α + 2β = 0`, so `β = α`; the second row is the negative of the first. Normalize to obtain `v₁ = (1, 1)/√2`.
6. For eigenvalue 0, both rows give `2α + 2β = 0`, so `β = −α`. Normalize the choice `w = (1, −1)` to obtain `v₂ = (1, −1)/√2`.
7. `Av₁ = (1 + 1, 1 + 1, 0)/√2 = (2, 2, 0)/√2`.
8. `u₁ = Av₁/σ₁ = (2, 2, 0)/(2√2) = (1, 1, 0)/√2`.
9. `Av₂ = (1 − 1, 1 − 1, 0)/√2 = (0, 0, 0)`. A nullspace direction: no `u₂` is defined from it.
10. Compact SVD: `U_r` is the 3-by-1 column `u₁`, `Σ_r = [2]`, `V_r` is the 2-by-1 column `v₁`.

Check every entry of `2u₁v₁ᵀ`.

11. Entry `(r, c)` of `u₁v₁ᵀ` is (component `r` of `u₁`) × (component `c` of `v₁`).
12. Rows 1 and 2: `(1/√2)(1/√2) = 1/2` in both columns. Row 3: `0·(1/√2) = 0`.
13. `u₁v₁ᵀ = [[1/2, 1/2], [1/2, 1/2], [0, 0]]`.
14. Times 2: `[[1, 1], [1, 1], [0, 0]]`. That is `A`.

The full SVD, to see what "extend to square orthogonal matrices" means here.

15. `V` already has two orthonormal columns, `v₁` and `v₂`: it is 2-by-2 and orthogonal.
16. `U` must be 3-by-3. It has `u₁ = (1, 1, 0)/√2`. Choose any two more unit vectors orthogonal to it and to each other, for example `u₂ = (1, −1, 0)/√2` and `u₃ = (0, 0, 1)`. Checks: `u₁·u₂ = (1 − 1)/2 = 0`; `u₁·u₃ = 0`; `u₂·u₃ = 0`.
17. `Σ` is 3-by-2 with the singular values on its diagonal: `Σ = [[2, 0], [0, 0], [0, 0]]`.
18. `UΣVᵀ = 2u₁v₁ᵀ + 0·u₂v₂ᵀ = A`. The extra vectors are multiplied by zero. They complete the bases; they do not change the map.

The lesson says the extension can be made by appending vectors outside the current span and applying Gram–Schmidt (lesson 027). Here: append `(1, 0, 0)`. Subtract its projection on `u₁`: `(1, 0, 0) − (1/√2)(1, 1, 0)/√2 = (1, 0, 0) − (1/2, 1/2, 0) = (1/2, −1/2, 0)`. Normalize: `(1, −1, 0)/√2 = u₂`. Then append `(0, 0, 1)`, which is already orthogonal to both: `u₃`.

**In Python, line by line.** Plain Python first.

<!-- run:028-10 -->
```python
import math
from fractions import Fraction as F

A = [[1, 1], [1, 1], [0, 0]]

# A^T A, entry (i, j) = column i of A dotted with column j of A.
G = [[sum(row[i] * row[j] for row in A) for j in range(2)] for i in range(2)]
print("A^T A =", G)
trace = G[0][0] + G[1][1]
det = G[0][0] * G[1][1] - G[0][1] * G[1][0]
print("characteristic polynomial: lambda^2 -", trace, "lambda +", det, " -> roots", (trace + math.isqrt(trace ** 2 - 4 * det)) // 2,
      "and", (trace - math.isqrt(trace ** 2 - 4 * det)) // 2)

s = 1 / math.sqrt(2)
v1, v2 = [s, s], [s, -s]
Av1 = [row[0] * v1[0] + row[1] * v1[1] for row in A]
Av2 = [row[0] * v2[0] + row[1] * v2[1] for row in A]
sigma1 = math.sqrt(4)
u1 = [value / sigma1 for value in Av1]
print("A v1 =", [round(c, 6) for c in Av1], " sigma1 =", sigma1, " u1 =", [round(c, 6) for c in u1])
print("A v2 =", [round(c, 6) + 0.0 for c in Av2], " (v2 is a nullspace direction)")

rebuilt = [[sigma1 * u1[r] * v1[c] for c in range(2)] for r in range(3)]
print("2 u1 v1^T =", [[round(c, 12) for c in row] for row in rebuilt])

# The same in exact arithmetic: u1 v1^T has entries (1/sqrt 2)(1/sqrt 2) = 1/2 where both factors are nonzero.
exact = [[2 * F(1, 2) * (1 if r < 2 else 0) for c in range(2)] for r in range(3)]
print("exact:", [[str(c) for c in row] for row in exact], " equals A:", exact == A)
```
<!-- out:028-10 -->
```text
A^T A = [[2, 2], [2, 2]]
characteristic polynomial: lambda^2 - 4 lambda + 0  -> roots 4 and 0
A v1 = [1.414214, 1.414214, 0.0]  sigma1 = 2.0  u1 = [0.707107, 0.707107, 0.0]
A v2 = [0.0, 0.0, 0.0]  (v2 is a nullspace direction)
2 u1 v1^T = [[1.0, 1.0], [1.0, 1.0], [0.0, 0.0]]
exact: [['1', '1'], ['1', '1'], ['0', '0']]  equals A: True
```

- `G` is `AᵀA`, printed as `[[2, 2], [2, 2]]`.
- The next print shows the characteristic polynomial `λ² − 4λ + 0` and its roots 4 and 0, from the quadratic formula with the exact integer square root.
- `Av1` is `(1.414214, 1.414214, 0)`, `sigma1` is 2.0, and `u1` is `(0.707107, 0.707107, 0)`: hand steps 7 and 8.
- `Av2` is the zero vector: `v₂` spans the nullspace.
- `rebuilt` is `2u₁v₁ᵀ` in floats, and `exact` is the same matrix in fractions, using `(1/√2)(1/√2) = 1/2`. The last print confirms that it equals `A` exactly.

Now NumPy, with the three forms of the SVD and one mistake.

<!-- run:028-11 -->
```python
import numpy as np

np.set_printoptions(precision=6, suppress=True)
A = np.array([[1.0, 1.0], [1.0, 1.0], [0.0, 0.0]])

U, s, Vh = np.linalg.svd(A)                          # full SVD (the default)
print("full:    U", U.shape, " s", s.shape, " Vh", Vh.shape)
print("s =", s + 0.0)
Sigma = np.zeros((3, 2))
Sigma[:2, :2] = np.diag(s)                           # the 3-by-2 "diagonal-shaped" Sigma
print("Sigma =")
print(Sigma + 0.0)
print("U @ Sigma @ Vh == A:", np.allclose(U @ Sigma @ Vh, A))

Uc, sc, Vhc = np.linalg.svd(A, full_matrices=False)  # thin SVD: K = min(M, N) = 2 columns
print("thin:    U", Uc.shape, " s", sc.shape, " Vh", Vhc.shape)
print("(Uc * sc) @ Vhc == A:", np.allclose((Uc * sc) @ Vhc, A))

r = int(np.sum(s > 1e-12))                           # numerical rank: singular values above a threshold
Ur, sr, Vr = U[:, :r], s[:r], Vh[:r].T
print("compact: rank", r, " U_r", Ur.shape, " Sigma_r", (r, r), " V_r", Vr.shape)
print("|u1| =", np.abs(Ur[:, 0]), " |v1| =", np.abs(Vr[:, 0]))
print("sigma1 * u1 v1^T == A:", np.allclose(sr[0] * np.outer(Ur[:, 0], Vr[:, 0]), A))

try:
    U @ np.diag(s) @ Vh                              # the mistake: a 2-by-2 diag between a 3-by-3 U and a 2-by-2 Vh
except ValueError as e:
    print("ValueError:", str(e)[:90])
```
<!-- out:028-11 -->
```text
full:    U (3, 3)  s (2,)  Vh (2, 2)
s = [2. 0.]
Sigma =
[[2. 0.]
 [0. 0.]
 [0. 0.]]
U @ Sigma @ Vh == A: True
thin:    U (3, 2)  s (2,)  Vh (2, 2)
(Uc * sc) @ Vhc == A: True
compact: rank 1  U_r (3, 1)  Sigma_r (1, 1)  V_r (2, 1)
|u1| = [0.707107 0.707107 0.      ]  |v1| = [0.707107 0.707107]
sigma1 * u1 v1^T == A: True
ValueError: matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature (n?,
```

- `np.linalg.svd(A)` with default arguments returns the *full* SVD: `U` is 3-by-3 and `Vh` is 2-by-2. `s` has two entries, `[2. 0.]`.
- `Sigma = np.zeros((3, 2))` then `Sigma[:2, :2] = np.diag(s)` builds the 3-by-2 diagonal-shaped matrix by hand; NumPy does not return it. `U @ Sigma @ Vh` rebuilds `A`.
- `full_matrices=False` returns the *thin* form: `U` is 3-by-2. `(Uc * sc) @ Vhc` multiplies column `i` of `Uc` by `sc[i]` (broadcasting) and then by `Vhc`; it is a shorter way to write `U Σ Vᵀ`.
- `r = int(np.sum(s > 1e-12))` counts the singular values above a threshold. `s > 1e-12` is an array of `True`/`False`; summing counts the `True` entries. This is the *numerical* rank. The slices `U[:, :r]`, `s[:r]`, `Vh[:r].T` keep the first `r` columns of `U`, the first `r` singular values, and the first `r` rows of `Vh` turned into columns: the *compact* form.
- `np.outer(u, v)` is the outer product `uvᵀ`. The line confirms `σ₁u₁v₁ᵀ = A`.
- The last block runs the mistake below and prints the start of the error message.

**Common mistake.** Three mistakes with library output, all common and all visible above.

1. *Treating `s` as the matrix `Σ`.* `U @ np.diag(s) @ Vh` with the full factors of a non-square matrix fails: `U` is 3-by-3 and `np.diag(s)` is 2-by-2, and the output above shows the `ValueError` about mismatched dimensions. The repair: use `full_matrices=False`, or build the `m`-by-`n` `Σ` as the snippet does.
2. *Treating `Vh` as `V`.* The right singular vectors are the **rows** of `Vh`. Writing `Vh[:, 0]` for `v₁` takes a column of `Vᵀ`, which is the first *row* of `V`, while `v₁` is the first *column* of `V`. The two differ unless the first row of `V` happens to equal its first column. That happens when `V` is symmetric, and it can also happen when `V` is not: the orthogonal matrix `V = [[1, 0, 0], [0, 0, −1], [0, 1, 0]]` is not symmetric, yet its first row and first column are both `(1, 0, 0)`. So a test on one example can pass by luck. No error is raised. The check `A @ v ≈ s[0] * u` catches it.
3. *Comparing singular vectors entry by entry between two programs.* Check orthonormality and reconstruction within a stated tolerance first. For a nonrepeated positive singular value, compare its paired term `σ_iu_iv_iᵀ`, which survives a paired sign flip. For a repeated value, compare the sum of all terms in that group, or the corresponding subspaces. Absolute entries alone cannot validate the factors: changing `U = I` to `U = −I` while keeping `Σ = V = I` preserves every absolute entry but reconstructs `−I`. Conversely, `U = V = R = (1/√2)[[1, −1], [1, 1]]` and `Σ = I` reconstruct `I`, since `RRᵀ = I`. Its first outer product is `(1/2)[[1, 1], [1, 1]]`, different from `[[1, 0], [0, 0]]` for `U = V = I`, although both decompositions are valid.

**How to think about it.** Why is the decomposition not unique, and what *is* determined?

- *Sign.* `(−u₁)(−v₁)ᵀ = u₁v₁ᵀ`. The pair can be flipped together. Flipping one alone negates the term `σ₁u₁v₁ᵀ` and leaves the other terms alone. For this section's rank-one example, `A = 2u₁v₁ᵀ` has no other term, so that turns `A` into `−A`. For a matrix of higher rank the result is neither `A` nor `−A`: for `A = [[3, 0], [4, 5]]`, negating `u₁` alone gives `−[[3/2, 3/2], [9/2, 9/2]] + [[3/2, −3/2], [−1/2, 1/2]] = [[0, −3], [−5, −4]]`.
- *Repeated singular values.* If `σ₁ = σ₂`, any rotation of the pair `v₁, v₂` within their plane, with the matching rotation of `u₁, u₂`, gives another valid SVD. The identity matrix is the extreme case: every orthonormal basis works.
- *Zero singular values and the full form.* The extra columns of `U` and `V` (here `u₂`, `u₃`, and `v₂` up to sign) can be any orthonormal basis of the relevant subspace.
- *Determined:* the singular values; the subspaces (column space, nullspace, and the span of the singular vectors that share one singular value); and each term `σ_iu_iv_iᵀ` when `σ_i` is not repeated. As the lesson says: "the reconstructed map is the object that must agree".

**Why a researcher cares.** Interpretability work often inspects "the top singular direction" of a weight matrix or of a matrix of activations. A nonrepeated positive singular value fixes its input and output lines; the signs of the paired unit vectors can flip together. Tiny does not mean undetermined: for `A = diag(1, 10⁻¹²)`, `AᵀA = diag(1, 10⁻²⁴)` has distinct eigenvalues, and the tiny value still fixes the line `span((0, 1))`. Nearly equal but distinct values also determine directions exactly, as in `diag(1, 1 − 10⁻⁶)`. Small gaps can make those directions sensitive to perturbations, including rounding. Exactly repeated values allow different bases within the same singular subspace. Zero values determine nullspaces, whose bases can vary; `diag(1, 0)` has the fixed nullspace `span((0, 1))`. Report singular values and the relevant subspaces, and test their sensitivity too: a group's subspace can be sensitive if its values are close to values outside the group. The main tutorial compares two heads' read *subspaces* through the singular values of `Ur.T @ Ur1` (`code/11_linear_algebra_lora.py`, line 285), not through individual basis vectors, for this reason.

## The pseudoinverse selects a least-squares parameter vector

For the compact SVD, define the **Moore–Penrose pseudoinverse** `A⁺=V_r Σ_r⁻¹ U_rᵀ`, reciprocating only positive singular values. This formula yields a matrix of shape n-by-m. Multiplying `θ*=A⁺y` gives a least-squares minimizer with minimum Euclidean norm among all parameter minimizers.

The reason follows from orthogonal coordinates. Project y onto the output directions u_i, then divide each reachable coordinate by its nonzero σ_i to recover an input coordinate. Unreachable output components remain residual. Nullspace input components do not change the output, so choosing them all zero minimizes input norm by the Pythagorean identity.

For A=0, define A⁺ as the zero matrix of shape n-by-m. Every parameter vector gives fitted output zero and squared residual ‖y‖²; θ*=0 is the unique minimum-norm parameter vector. This covers the rank-zero boundary without attempting to invert an empty or zero diagonal entry.

For the example A and y=(2,4,5), the projection onto col(A) is (3,3,0). Any θ with θ₁+θ₂=3 gives that fitted output. Minimum norm chooses θ=(3/2,3/2); adding (t,−t) increases its squared norm by 2t². Residual y−Aθ=(−1,1,5), squared error 27. A pseudoinverse provides a selection criterion, not evidence that observations uniquely identified the parameters.

### Step by step: the pseudoinverse, one coordinate at a time

This part builds `A⁺` for the 3-by-2 example with every entry, uses it on `y = (2, 4, 5)`, slows down the proof that the answer is the shortest minimizer, and shows what goes wrong when a tiny singular value is reciprocated.

#### Idea 1: what the pseudoinverse is for

**Say it aloud.** Read `A⁺` as "A plus" or "A pseudoinverse". Read `A⁺ = V_rΣ_r⁻¹U_rᵀ` as "A plus equals V-r, sigma-r inverse, U-r transpose". By meaning, right to left: "take the coordinates of y along the output directions; divide each by its singular value; use the results as coordinates along the input directions". Read `θ* = A⁺y` as "theta star equals A plus y". "Moore–Penrose" is the name of two mathematicians, said "moor PEN-rose".

**How to think about it.**

1. *What problem is being solved?* Lesson 027 solved "make `Aθ` as close to `y` as possible" when the columns of `A` are independent: there is one minimizer, `(AᵀA)⁻¹Aᵀy`. When the columns are dependent, `AᵀA` has no inverse and there are infinitely many minimizers. A rule is needed that returns one of them. The pseudoinverse's rule is: of all minimizers, return the shortest.
2. *Why is `Σ_r⁻¹` safe?* `Σ_r` is `r`-by-`r` diagonal with the *positive* singular values. Its inverse is the diagonal matrix of their reciprocals. No zero is ever reciprocated, because zeros are not in `Σ_r`.
3. *Shape.* `V_r` is `n`-by-`r`, `Σ_r⁻¹` is `r`-by-`r`, `U_rᵀ` is `r`-by-`m`. The product is `n`-by-`m`: the shape of `Aᵀ`, not of `A`. It takes an output-space vector `y` (length `m`) to an input-space vector `θ` (length `n`).
4. *As a sum.* `A⁺ = Σ_{i≤r} (1/σ_i) v_iu_iᵀ`. Compare `A = Σ_{i≤r} σ_i u_iv_iᵀ`: the roles of `u` and `v` are exchanged and each `σ_i` is replaced by `1/σ_i`.
5. *When `A` is square and invertible*, `r = n = m` and `A⁺ = VΣ⁻¹Uᵀ = A⁻¹`. (Check: `(UΣVᵀ)(VΣ⁻¹Uᵀ) = UΣΣ⁻¹Uᵀ = UUᵀ = I`.) When `A` has independent columns, `A⁺ = (AᵀA)⁻¹Aᵀ`, the formula of lesson 027. The pseudoinverse extends both.
6. *What is it not?* It is not an inverse in general. `A⁺A` and `AA⁺` are projections, not identities: `AA⁺ = U_rU_rᵀ` projects onto the column space, and `A⁺A = V_rV_rᵀ` projects onto the row space (the span of the `v_i` with positive singular value).

**By hand, every step.** `A = [[1, 1], [1, 1], [0, 0]]`, with `σ₁ = 2`, `u₁ = (1, 1, 0)/√2`, `v₁ = (1, 1)/√2` from the previous section.

1. `r = 1`, so `A⁺ = (1/σ₁)v₁u₁ᵀ = (1/2)v₁u₁ᵀ`.
2. `v₁u₁ᵀ` is 2-by-3. Entry `(i, j)` = (component `i` of `v₁`) × (component `j` of `u₁`).
3. Columns 1 and 2: `(1/√2)(1/√2) = 1/2`. Column 3: `(1/√2)·0 = 0`.
4. `v₁u₁ᵀ = [[1/2, 1/2, 0], [1/2, 1/2, 0]]`.
5. `A⁺ = (1/2)·that = [[1/4, 1/4, 0], [1/4, 1/4, 0]]`.

Apply it to `y = (2, 4, 5)`.

6. `θ*₁ = (1/4)·2 + (1/4)·4 + 0·5 = 1/2 + 1 = 3/2`. `θ*₂` is the same row: `3/2`.
7. Fitted output: `Aθ* = (3/2 + 3/2, 3/2 + 3/2, 0) = (3, 3, 0)`.
8. Residual: `y − Aθ* = (2 − 3, 4 − 3, 5 − 0) = (−1, 1, 5)`.
9. Squared error: `1 + 1 + 25 = 27`.
10. Check that `(3, 3, 0)` is the projection of `y` onto the column space (lesson 027: the residual must be orthogonal to every column). Both columns are `(1, 1, 0)`: `(1, 1, 0)·(−1, 1, 5) = −1 + 1 + 0 = 0`. Yes.

The same in the three stages of the lesson's second paragraph.

11. *Project y onto the output direction.* `u₁·y = (2 + 4 + 0)/√2 = 6/√2 = 3√2`.
12. *Divide by the singular value.* `3√2/2`.
13. *Use it as the coordinate along `v₁`.* `θ* = (3√2/2)·(1, 1)/√2 = (3/2)(1, 1) = (3/2, 3/2)`. The same.
14. *Unreachable output components remain residual.* `y` minus its part along `u₁` is `(2, 4, 5) − 3√2·(1, 1, 0)/√2 = (2, 4, 5) − (3, 3, 0) = (−1, 1, 5)`.

#### Idea 2: why this is the shortest minimizer

**Say it aloud.** "Every minimizer is theta-star plus a nullspace vector. Theta-star is orthogonal to the nullspace. So by Pythagoras, adding a nullspace vector can only make it longer."

**By hand, every step.** What is to be shown: if `θ` is any least-squares minimizer, then `‖θ‖ ≥ ‖θ*‖`, with equality only for `θ = θ*`.

1. All minimizers have the same fitted output, the projection `p` of `y` onto the column space. (Lesson 027: the closest point of a subspace is unique.)
2. `θ*` is itself a minimizer, because `Aθ* = p`: `Aθ* = AA⁺y`, and `AA⁺ = (U_rΣ_rV_rᵀ)(V_rΣ_r⁻¹U_rᵀ) = U_rΣ_r(V_rᵀV_r)Σ_r⁻¹U_rᵀ = U_rΣ_rΣ_r⁻¹U_rᵀ = U_rU_rᵀ` (`V_rᵀV_r = I` because the columns of `V_r` are orthonormal). `u₁, ..., u_r` is an orthonormal basis of `col(A)` (Idea 3 of the SVD part), so `U_rU_rᵀy` is the projection `p` of `y` onto `col(A)` (lesson 027: `QQᵀy` with orthonormal columns in `Q`). So `Aθ = Aθ* = p`, hence `A(θ − θ*) = 0`: the difference `z = θ − θ*` lies in the nullspace of `A`.
3. `θ* = A⁺y` is a combination of the `v_i` with `i ≤ r`. (Formula `A⁺ = Σ (1/σ_i)v_iu_iᵀ`: every term outputs a multiple of `v_i`.)
4. The nullspace is spanned by the `v_i` with `i > r`. (Those are the directions with `Av_i = 0`, and there are `n − r` of them, which is the nullity.)
5. The `v_i` are orthonormal, so `θ*` is orthogonal to `z`. (Steps 3 and 4.)
6. `‖θ‖² = ‖θ* + z‖² = ‖θ*‖² + ‖z‖²`. (Pythagoras for orthogonal vectors, lesson 027.)
7. `‖z‖² ≥ 0`, with equality only when `z = 0`. So `‖θ‖² ≥ ‖θ*‖²`, with equality only when `θ = θ*`.

Numbers. The nullspace of the example is spanned by `(1, −1)`. Every minimizer is `θ = (3/2 + t, 3/2 − t)`.

1. Fitted output: `θ₁ + θ₂ = 3/2 + t + 3/2 − t = 3`, so `Aθ = (3, 3, 0)` for every `t`.
2. `θ*·(1, −1) = 3/2 − 3/2 = 0`: orthogonal to the nullspace direction.
3. `‖θ‖² = (3/2 + t)² + (3/2 − t)² = 9/4 + 3t + t² + 9/4 − 3t + t² = 9/2 + 2t²`.
4. Smallest at `t = 0`, where it is `9/2`. For `t = 1`: `θ = (5/2, 1/2)`, squared norm `25/4 + 1/4 = 13/2 = 9/2 + 2`. Agreed.

**In Python, line by line.** Plain Python with exact fractions.

<!-- run:028-12 -->
```python
from fractions import Fraction as F

# Compact SVD of A = [[1,1],[1,1],[0,0]]: sigma1 = 2, u1 = (1,1,0)/sqrt2, v1 = (1,1)/sqrt2.
# A+ = V_r Sigma_r^-1 U_r^T = (1/2) v1 u1^T. Entry (i, j) = (1/2) * v1[i] * u1[j] = (1/2)(1/2) = 1/4 where u1[j] != 0.
u1_pattern = [1, 1, 0]          # u1 = pattern / sqrt 2
v1_pattern = [1, 1]             # v1 = pattern / sqrt 2
A_plus = [[F(1, 2) * F(v1_pattern[i] * u1_pattern[j], 2) for j in range(3)] for i in range(2)]
print("A+ =", [[str(c) for c in row] for row in A_plus], " shape 2-by-3")

def apply(M, x):
    return [sum(M[i][j] * x[j] for j in range(len(x))) for i in range(len(M))]

A = [[1, 1], [1, 1], [0, 0]]
y = [2, 4, 5]
theta = apply(A_plus, y)
fitted = apply(A, theta)
residual = [yi - fi for yi, fi in zip(y, fitted)]
print("theta* = A+ y =", [str(c) for c in theta])
print("fitted A theta* =", [str(c) for c in fitted], " residual =", [str(c) for c in residual],
      " squared error =", sum(c * c for c in residual))
print("A^T residual =", [str(sum(A[k][i] * residual[k] for k in range(3))) for i in range(2)])

print("  t    theta = theta* + t(1,-1)   fitted          squared norm of theta")
for t in [F(0), F(1, 2), F(1), F(-2)]:
    candidate = [theta[0] + t, theta[1] - t]
    norm_sq = candidate[0] ** 2 + candidate[1] ** 2
    print(f"{str(t):>4}    ({str(candidate[0]):>4}, {str(candidate[1]):>4})              "
          f"{[str(c) for c in apply(A, candidate)]}   {norm_sq}  (= 9/2 + 2 t^2 = {F(9, 2) + 2 * t * t})")
```
<!-- out:028-12 -->
```text
A+ = [['1/4', '1/4', '0'], ['1/4', '1/4', '0']]  shape 2-by-3
theta* = A+ y = ['3/2', '3/2']
fitted A theta* = ['3', '3', '0']  residual = ['-1', '1', '5']  squared error = 27
A^T residual = ['0', '0']
  t    theta = theta* + t(1,-1)   fitted          squared norm of theta
   0    ( 3/2,  3/2)              ['3', '3', '0']   9/2  (= 9/2 + 2 t^2 = 9/2)
 1/2    (   2,    1)              ['3', '3', '0']   5  (= 9/2 + 2 t^2 = 5)
   1    ( 5/2,  1/2)              ['3', '3', '0']   13/2  (= 9/2 + 2 t^2 = 13/2)
  -2    (-1/2,  7/2)              ['3', '3', '0']   25/2  (= 9/2 + 2 t^2 = 25/2)
```

- `u1_pattern` and `v1_pattern` hold the singular vectors without their factor `1/√2`. The product of two such factors is `1/2`, which is written as the denominator 2 in `F(v1_pattern[i] * u1_pattern[j], 2)`; the leading `F(1, 2)` is `1/σ₁`. This keeps every number an exact fraction.
- `apply(M, x)` is matrix times vector.
- `theta = apply(A_plus, y)` gives `3/2, 3/2`. `fitted`, `residual` and the squared error 27 follow.
- `A^T residual` prints two zeros: the residual is orthogonal to both columns, so the fitted output is the projection.
- The table adds `t(1, −1)` for four values of `t`. The fitted output is `(3, 3, 0)` on every line; only the squared norm changes, and it equals `9/2 + 2t²`.

Now NumPy.

<!-- run:028-13 -->
```python
import numpy as np

np.set_printoptions(precision=6, suppress=True)
A = np.array([[1.0, 1.0], [1.0, 1.0], [0.0, 0.0]])
y = np.array([2.0, 4.0, 5.0])

A_plus = np.linalg.pinv(A)
print("np.linalg.pinv(A) =")
print(A_plus + 0.0)
print("shape", A_plus.shape)
print("A+ @ y =", A_plus @ y)
theta_lstsq = np.linalg.lstsq(A, y)[0]
print("np.linalg.lstsq(A, y)[0] =", theta_lstsq)

# The same matrix from the SVD, reciprocating only singular values above a threshold.
U, s, Vh = np.linalg.svd(A, full_matrices=False)
keep = s > 1e-12 * s[0]
reciprocal = np.zeros_like(s)
reciprocal[keep] = 1.0 / s[keep]
A_plus_svd = (Vh.T * reciprocal) @ U.T
print("built from the SVD, equal to pinv:", np.allclose(A_plus_svd, A_plus))

# A matrix with independent columns: the pseudoinverse equals (A^T A)^-1 A^T.
B = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
print("full column rank: pinv(B) == solve(B^T B, B^T):", np.allclose(np.linalg.pinv(B), np.linalg.solve(B.T @ B, B.T)))
print("pinv(B) @ (1, 2, 2) =", np.linalg.pinv(B) @ np.array([1.0, 2.0, 2.0]), " (7/6 and 1/2)")
print("pinv(B) @ B == I:", np.allclose(np.linalg.pinv(B) @ B, np.eye(2)),
      "  B @ pinv(B) == I:", np.allclose(B @ np.linalg.pinv(B), np.eye(3)))
```
<!-- out:028-13 -->
```text
np.linalg.pinv(A) =
[[0.25 0.25 0.  ]
 [0.25 0.25 0.  ]]
shape (2, 3)
A+ @ y = [1.5 1.5]
np.linalg.lstsq(A, y)[0] = [1.5 1.5]
built from the SVD, equal to pinv: True
full column rank: pinv(B) == solve(B^T B, B^T): True
pinv(B) @ (1, 2, 2) = [1.166667 0.5     ]  (7/6 and 1/2)
pinv(B) @ B == I: True   B @ pinv(B) == I: False
```

- `np.linalg.pinv(A)` returns the 2-by-3 matrix with entries `0.25` and `0`. `A_plus @ y` is `[1.5 1.5]`.
- `np.linalg.lstsq(A, y)[0]` returns the same vector. Its documentation states that when several solutions minimize the error, the one with the smallest 2-norm is returned.
- The next block builds the pseudoinverse from the thin SVD. `keep = s > 1e-12 * s[0]` marks the singular values treated as positive. `reciprocal[keep] = 1.0 / s[keep]` reciprocates only those; the others stay 0. `(Vh.T * reciprocal) @ U.T` is `V · diag(reciprocal) · Uᵀ`.
- For `B`, the design matrix of lesson 027 with independent columns, `pinv(B)` equals `(BᵀB)⁻¹Bᵀ` (computed with `solve`, which avoids forming an inverse), and `pinv(B) @ (1, 2, 2)` is `(7/6, 1/2)`, the least-squares line of lesson 027.
- The last line: `pinv(B) @ B` is the 2-by-2 identity, and `B @ pinv(B)` is *not* the 3-by-3 identity. It is the projection onto the column space of `B`.

**Picture.** The axes are the two parameters `θ₁` and `θ₂`. Every point of the plane is one parameter vector. The solid blue line is the set of all least-squares minimizers, `θ₁ + θ₂ = 3`: every point on it gives the same fitted output `(3, 3, 0)` and the same error 27. Look first at that line, then at the green dot: it is `θ* = (3/2, 3/2)`, the point of the line closest to the origin. The solid green arrow from the origin to it meets the line at a right angle; it lies on the dotted green line, the row space of `A` (the multiples of `(1, 1)`). The grey dash-dot circle around the origin, of radius `‖θ*‖ = √(9/2) ≈ 2.12`, touches the line at that one point; every other point of the line is outside the circle, so it is longer. The three blue squares, at `(1/2, 5/2)`, `(3, 0)` and `(4, −1)`, are other minimizers, each reached from `θ*` by adding a multiple of the nullspace direction `(1, −1)`; the orange arrow from `θ*` to `(3, 0)`, drawn along the blue line, shows one such step (`t = 3/2`). The dashed orange line through the origin is the nullspace itself, parallel to the line of minimizers. Conclude: the data fix the line; the pseudoinverse adds the rule "nearest to the origin". The rule comes from the method, not from the observations.

![The plane of parameters: the line theta1 + theta2 = 3 of all minimizers, the minimum-norm point (3/2, 3/2) with a perpendicular arrow from the origin, the circle of radius 2.12 touching the line, three other minimizers marked as squares along the line, and the nullspace line through the origin](../../figures/028_pseudoinverse_choice.png)

**Common mistake.** Reciprocating a singular value that is tiny and positive only because of noise or rounding.

<!-- run:028-14 -->
```python
import numpy as np

np.set_printoptions(precision=4, suppress=True)
tiny = 1e-10
A = np.array([[1.0, 1.0], [1.0, 1.0 + tiny], [0.0, 0.0]])    # columns nearly, not exactly, dependent
y = np.array([2.0, 4.0, 5.0])
U, s, Vh = np.linalg.svd(A, full_matrices=False)
print("singular values:", f"{s[0]:.4f}", f"{s[1]:.0e}")

naive = (Vh.T * (1.0 / s)) @ U.T @ y            # reciprocates the tiny singular value too
print("reciprocating every singular value: theta has entries of size", f"{np.max(np.abs(naive)):.0e}")
fitted = A @ naive
print("  its fitted output:", np.round(fitted, 3) + 0.0)

threshold = 1e-6 * s[0]
keep = s > threshold
reciprocal = np.zeros_like(s)
reciprocal[keep] = 1.0 / s[keep]
truncated = (Vh.T * reciprocal) @ U.T @ y
print("treating singular values below 1e-6 * s[0] as zero: theta =", np.round(truncated, 6))
print("  its fitted output:", np.round(A @ truncated, 3) + 0.0)
print("squared errors:", round(float(np.sum((y - fitted) ** 2)), 3), "against", round(float(np.sum((y - A @ truncated) ** 2)), 3))
```
<!-- out:028-14 -->
```text
singular values: 2.0000 5e-11
reciprocating every singular value: theta has entries of size 2e+10
  its fitted output: [2. 4. 0.]
treating singular values below 1e-6 * s[0] as zero: theta = [1.5 1.5]
  its fitted output: [3. 3. 0.]
squared errors: 25.0 against 27.0
```

- The matrix is the 3-by-2 example with one entry changed by `1e-10`. Its columns are no longer exactly dependent. The singular values print as `2.0000` and `5e-11`.
- `naive` applies `V·diag(1/s)·Uᵀ` with *both* reciprocals. `1/(5e-11)` is `2e10`, and the resulting `θ` has entries of that size. Its fitted output rounds to `(2, 4, 0)` at three decimal places: the large parameters nearly reproduce the first two targets. The squared error rounds to 25, smaller than 27. These rounded prints do not establish exact equality.
- `keep = s > threshold` selects singular values above `1e-6 * s[0]`. `reciprocal` starts as zeros, and `reciprocal[keep] = 1.0 / s[keep]` divides only by the selected entries. In contrast, `np.where(s > threshold, 1.0 / s, 0.0)` evaluates every reciprocal before choosing entries. With `s = np.array([2.0, 0.0])` and division warnings raised as errors, that expression raises `FloatingPointError: divide by zero encountered in divide`; masked assignment gives `[0.5, 0.0]`. For `truncated`, `θ` rounds to `(1.5, 1.5)` at six decimal places; its fitted output and squared error round to `(3, 3, 0)` and 27 at three decimal places.
- Which is right? They solve different mathematical problems: the first targets the unregularized least-squares answer for the perturbed matrix, while the second discards its smallest singular direction. Both calculations use floating-point arithmetic. As inference, the first is alarming: a change of `1e-10` in one entry of `A` moved the parameters from `1.5` to `2e10`. If the `1e-10` is measurement noise, the huge parameters fit the noise. How to notice: print the singular values before solving, and look at the ratio of the largest to the smallest. The repair: choose a threshold, state it, and treat smaller singular values as zero. `np.linalg.pinv` has an argument for it (`rcond`, with `rtol` as the newer name), and `np.linalg.matrix_rank` uses a default tolerance of the largest singular value times `max(m, n)` times the machine epsilon. **Machine epsilon** is the gap between `1.0` and the next larger number a 64-bit float can store, `2⁻⁵² ≈ 2.22 × 10⁻¹⁶` (`np.finfo(float).eps`); [lesson 029](029_pca_conditioning_and_numerical_rank.md) studies it. This is what the lesson's "Speaking the language" means by "exact algebraic rank or a thresholded numerical estimate". [Lesson 029](029_pca_conditioning_and_numerical_rank.md) studies the choice.

**Why a researcher cares.** Modern networks have far more parameters than training examples, so "many parameter vectors fit the data equally well" is the normal situation. Which one the training procedure returns is then a property of the procedure. For `L(θ) = (1/2)‖Aθ − y‖²` with `A ≠ 0`, gradient descent started at zero converges to `A⁺y` in exact arithmetic if its constant learning rate satisfies `0 < η < 2/σ₁²`. Starting at zero alone is not enough. Here is the algebra behind the condition.

1. The gradient-descent rule for this loss is `θ_{t+1} = θ_t − ηAᵀ(Aθ_t − y)`: subtract a multiple of the gradient, the vector of first derivatives. This previews the calculus derived in [lesson 048](../05_calculus/048_convexity_smoothness_and_gradient_descent.md).
2. For `σ_i > 0`, set `c_{i,t} = v_iᵀθ_t` and `b_i = u_iᵀy`. Multiplying the update by `v_iᵀ` gives `c_{i,t+1} = c_{i,t} − η(σ_i²c_{i,t} − σ_ib_i)`, using `Av_i = σ_iu_i` and `u_iᵀA = σ_iv_iᵀ`.
3. The target coordinate is `c_i* = b_i/σ_i`. Subtract it: `c_{i,t+1} − c_i* = (1 − ησ_i²)(c_{i,t} − c_i*)`. Each step multiplies that error by the same factor.
4. The stated step bound makes `−1 < 1 − ησ_i² < 1` for every positive singular value. Powers of a number with absolute value less than one tend to zero, so every such coordinate tends to `b_i/σ_i`.
5. A nullspace coordinate never changes: `v_iᵀAᵀ = (Av_i)ᵀ = 0`. Starting at zero keeps it zero. The limit is therefore `Σ_{i≤r}(b_i/σ_i)v_i = A⁺y`. If `A = 0`, every update is zero, so the zero start stays zero; no step bound involving `σ₁` is needed.

The scalar counterexample makes the missing condition visible. With `A = [1]`, `y = [1]` and `η = 2`, the update is `θ_{t+1} = 2 − θ_t`; a zero start gives `0, 2, 0, 2, …`, not convergence to 1. The bound above is a sufficient guarantee for every target; a special target may converge with a different step. With a nonzero start and a convergent step, only its initial nullspace component survives in the limit. The practical reading of the lesson's last sentence, "a selection criterion, not evidence that observations uniquely identified the parameters": when a paper interprets fitted weights (a probe direction, a regression coefficient), ask whether the data determined them or the solver's tie-breaking rule did. The main tutorial's [17.8 Norms and conditioning](../../../tutorial/17_linear_algebra_deeper.md#178-norms-and-conditioning-practical-notes) reports the condition number `κ = σ₁/σ_min = 44.4` for the GPT-2 matrix; the snippet above shows what a ratio of `4e10` does.

## Low rank approximations retain the largest singular directions

For a nonnegative integer k, keep at most the first k terms: `A_k=Σ_{i=1}^{min(k,r)} σ_i u_i v_iᵀ`, with rank at most k. The **Frobenius norm** is `‖A‖_F=√(Σ_ij A_ij²)`, the Euclidean norm of all entries together. Orthogonality of the outer products gives `‖A−A_k‖_F²=Σ_{k<i≤r} σ_i²`; an empty sum is zero.

The outer products are orthonormal under the matrix inner product `⟨M,N⟩_F=Σ_ab M_ab N_ab`: for outer products the sum separates into `(u_iᵀu_j)(v_iᵀv_j)`. Thus the residual identity above follows from the same sum-of-squares argument as orthogonal vectors.

We can also prove global optimality using only finite-dimensional projection, conditional on the spectral theorem already stated. Let B be any matrix of rank at most k, and let P be the orthogonal projection onto B's column space. Since PB=B, each column of `(I−P)A` is perpendicular to the corresponding column of `PA−B`. Summing Pythagorean identities over columns gives:

```text
‖A−B‖_F² = ‖(I−P)A‖_F² + ‖PA−B‖_F²
          ≥ ‖A‖_F² − ‖PA‖_F².
```

Write `t_i=‖Pu_i‖²`, so 0≤t_i≤1, and put `s_i=σ_i²` in decreasing order. The orthogonality of the v_i makes `‖PA‖_F²=Σ_i s_i t_i`: cross terms vanish even though the Pu_i need not be mutually orthogonal. If B's column space has an orthonormal basis q₁,...,q_d, then `t_i=Σ_j(q_jᵀu_i)²`. Complete the u_i to an orthonormal basis of the output space. Summing over that full basis gives `Σ_i t_i=Σ_j‖q_j‖²=d`; summing only over the r positive singular directions gives at most d≤k.

For 1≤k<r, at most k units of weight t_i can be distributed, each at most one. To verify that the largest k values capture the most, compare the missing weight in the first k positions with the tail:

```text
Σ_{i≤k} s_i(1−t_i)
 ≥ s_k (k−Σ_{i≤k} t_i)
 ≥ s_k Σ_{i>k} t_i
 ≥ Σ_{i>k} s_i t_i.
```

Rearranging gives `Σ_i s_i t_i≤Σ_{i≤k}s_i`. Therefore every allowed B has squared error at least `Σ_{i>k}σ_i²`, and A_k attains that bound. If k=0, only B=0 is allowed; if k≥r, A itself achieves zero error. This proves that truncated SVD is a best rank-at-most-k approximation in Frobenius norm. It does not assert uniqueness when singular values tie, or prove the earlier spectral existence theorem.

Choosing low rank is a tradeoff about reconstruction under a particular norm. A discarded small singular direction can still matter for a downstream task. Later model-compression experiments must evaluate task behavior, not only matrix reconstruction.

### Step by step: low-rank approximation and why truncating the SVD is best

This part defines the Frobenius norm by counting entries, shows by hand that the outer products `u_iv_iᵀ` are orthonormal as matrices, computes `A₁` and its error for the 2-by-2 example, and then walks through the section's optimality proof one inequality at a time, with the numbers of the example beside each step.

#### Idea 1: the Frobenius norm and the matrix inner product

**Say it aloud.** Read `‖A‖_F` as "the Frobenius norm of A" ("fro-BAY-nee-us"). By meaning: "the length of A when all its entries are written out as one long vector". Read `⟨M, N⟩_F` as "the Frobenius inner product of M and N". By meaning: "multiply matching entries and add: the dot product of the two matrices read as long vectors". Read `A_k` as "A sub k", "the rank-k truncation of A".

**How to think about it.**

1. *What kind of objects?* `‖A‖_F` is one nonnegative number. `⟨M, N⟩_F` is one number, defined for two matrices of the same shape. `A_k` is a matrix of the same shape as `A`.
2. *Why is nothing new needed?* An `m`-by-`n` matrix has `mn` entries. Listing them gives a vector in `ℝ^{mn}`. The Frobenius norm and inner product are the ordinary norm and dot product of that vector, so everything known about vectors applies: Pythagoras for orthogonal matrices, and the squared norm of a sum of orthonormal pieces is the sum of the squared coefficients.
3. *Column form.* `‖A‖_F²` is also the sum of the squared lengths of the columns of `A` (group the entries by column). The proof below uses this.
4. *What does `A_k` keep?* The `k` terms `σ_iu_iv_iᵀ` with the largest singular values. `k` is chosen by you; `r` is the rank of `A`. If `k ≥ r`, all terms are kept and `A_k = A`. If `k = 0`, no term is kept and `A₀` is the zero matrix.

**By hand, every step.** First, the inner product of two outer products. To be shown: `⟨u_iv_iᵀ, u_jv_jᵀ⟩_F = (u_iᵀu_j)(v_iᵀv_j)`.

1. Entry `(a, b)` of `u_iv_iᵀ` is `(u_i)_a(v_i)_b`. Entry `(a, b)` of `u_jv_jᵀ` is `(u_j)_a(v_j)_b`.
2. The inner product is the sum over all `a` and `b` of the products: `Σ_a Σ_b (u_i)_a(v_i)_b(u_j)_a(v_j)_b`.
3. Group the factors that depend on `a` and those that depend on `b`: `[Σ_a (u_i)_a(u_j)_a]·[Σ_b (v_i)_b(v_j)_b]`. (A double sum of a product of an `a`-part and a `b`-part factors.)
4. The first bracket is `u_iᵀu_j` and the second is `v_iᵀv_j`.
5. For `i ≠ j` both are 0; for `i = j` both are 1. So the matrices `u_iv_iᵀ` are orthonormal under this inner product.

Consequence, by the sum-of-squares argument for orthonormal vectors: `‖Σ_i c_iu_iv_iᵀ‖_F² = Σ_i c_i²`. With `c_i = σ_i`: `‖A‖_F² = σ₁² + ... + σ_r²`. And `A − A_k = Σ_{i>k} σ_iu_iv_iᵀ`, so `‖A − A_k‖_F² = Σ_{k<i≤r} σ_i²`.

Numbers, for the 2-by-2 example `A = [[3, 0], [4, 5]]`, with `σ₁² = 45`, `σ₂² = 5`.

1. `‖A‖_F² = 9 + 0 + 16 + 25 = 50`. And `σ₁² + σ₂² = 45 + 5 = 50`. Agreed.
2. `A₁ = σ₁u₁v₁ᵀ = [[3/2, 3/2], [9/2, 9/2]]` (from the earlier section).
3. `‖A₁‖_F² = 9/4 + 9/4 + 81/4 + 81/4 = 180/4 = 45 = σ₁²`.
4. `A − A₁ = [[3/2, −3/2], [−1/2, 1/2]]`, and `‖A − A₁‖_F² = 9/4 + 9/4 + 1/4 + 1/4 = 20/4 = 5 = σ₂²`.
5. The two pieces are orthogonal as matrices: `(3/2)(3/2) + (3/2)(−3/2) + (9/2)(−1/2) + (9/2)(1/2) = 9/4 − 9/4 − 9/4 + 9/4 = 0`.
6. Pythagoras: `50 = 45 + 5`.
7. In ordinary units, the error is `‖A − A₁‖_F = √5 ≈ 2.24` against `‖A‖_F = √50 ≈ 7.07`: a relative error of `√(5/50) = √0.1 ≈ 0.316`.

Compare with other rank-one matrices. "Keep the first column, zero the second", `B = [[3, 0], [4, 0]]`: the difference is `[[0, 0], [0, 5]]`, squared error 25. "Keep the second row", `B = [[0, 0], [4, 5]]`: difference `[[3, 0], [0, 0]]`, squared error 9. Both are worse than 5.

**In Python, line by line.** Plain Python with exact fractions.

<!-- run:028-15 -->
```python
from fractions import Fraction as F

A = [[3, 0], [4, 5]]

def frob_sq(M):
    return sum(entry * entry for row in M for entry in row)

def frob_inner(M, N):
    return sum(M[i][j] * N[i][j] for i in range(len(M)) for j in range(len(M[0])))

# From the hand SVD: sigma1 u1 v1^T = (3/2)[[1,1],[3,3]] and sigma2 u2 v2^T = (1/2)[[3,-3],[-1,1]].
A1 = [[F(3, 2), F(3, 2)], [F(9, 2), F(9, 2)]]
rest = [[F(3, 2), F(-3, 2)], [F(-1, 2), F(1, 2)]]
print("A1 + rest == A:", [[A1[i][j] + rest[i][j] for j in range(2)] for i in range(2)] == A)
print("||A||_F^2 =", frob_sq(A), " = sigma1^2 + sigma2^2 = 45 + 5")
print("||A1||_F^2 =", frob_sq(A1), "  ||A - A1||_F^2 =", frob_sq(rest))
print("Frobenius inner product <A1, A - A1> =", frob_inner(A1, rest), " (the two pieces are orthogonal)")

# Other rank-one candidates B, and their squared errors.
candidates = {
    "keep column 1 of A: [[3,0],[4,0]]": [[3, 0], [4, 0]],
    "keep column 2 of A: [[0,0],[0,5]]": [[0, 0], [0, 5]],
    "keep row 2 of A:    [[0,0],[4,5]]": [[0, 0], [4, 5]],
    "all entries 3:      [[3,3],[3,3]]": [[3, 3], [3, 3]],
}
for name, B in candidates.items():
    difference = [[A[i][j] - B[i][j] for j in range(2)] for i in range(2)]
    print(f"{name}: squared error {frob_sq(difference)}")
print("truncated SVD A1: squared error", frob_sq(rest), " (the smallest possible, sigma2^2)")
```
<!-- out:028-15 -->
```text
A1 + rest == A: True
||A||_F^2 = 50  = sigma1^2 + sigma2^2 = 45 + 5
||A1||_F^2 = 45   ||A - A1||_F^2 = 5
Frobenius inner product <A1, A - A1> = 0  (the two pieces are orthogonal)
keep column 1 of A: [[3,0],[4,0]]: squared error 25
keep column 2 of A: [[0,0],[0,5]]: squared error 25
keep row 2 of A:    [[0,0],[4,5]]: squared error 9
all entries 3:      [[3,3],[3,3]]: squared error 14
truncated SVD A1: squared error 5  (the smallest possible, sigma2^2)
```

- `frob_sq(M)` adds the squares of all entries: one loop over rows and one over the entries of each row.
- `frob_inner(M, N)` adds the products of matching entries.
- `A1` and `rest` are the two outer-product pieces from the hand SVD, as exact fractions. The first print confirms that they add up to `A`.
- The next three prints are hand steps 1 to 5: 50, 45, 5, and inner product 0.
- `candidates` is a dictionary from a description to a rank-one matrix. The loop subtracts each from `A` and prints its squared error: 25, 25, 9, 14. The truncated SVD's 5 is smaller than all of them.

Four candidates do not prove that 5 is the smallest possible. The proof follows.

#### Idea 2: the optimality proof, slowly

**Say it aloud.** The theorem (Eckart–Young, said "ECK-art young"): "Among all matrices of rank at most k, the truncated SVD A-k is as close to A as any, in Frobenius norm. The squared distance is the sum of the squares of the discarded singular values."

**How to think about it.** The proof has five moves. Know the plan before reading the algebra.

1. *Reduce to a choice of subspace.* Any competitor `B` of rank at most `k` has a column space of some dimension `d ≤ k`. Whatever `B` is, it cannot do better than the best matrix whose column space is contained in that subspace, which is `PA`: project every column of `A` onto it. Its columns need not span the whole subspace. For `A = diag(1, 1, 0)` and the subspace `span((0, 0, 1))`, `P = diag(0, 0, 1)` gives `PA = 0`. A matrix with exactly that column space has a nonzero third row `wᵀ` and squared error `2 + ‖w‖² > 2`; shrinking `w` approaches 2, but only the excluded zero matrix attains it.
2. *So the question becomes:* which subspace of dimension at most `k` captures the most of `A`, that is, makes `‖PA‖_F²` largest?
3. *Measure the capture direction by direction.* `‖PA‖_F² = Σ_i σ_i² t_i`, where `t_i = ‖Pu_i‖²` is the fraction of the output direction `u_i` that lies inside the subspace. Each `t_i` is between 0 and 1.
4. *There is a budget.* The `t_i` add up to at most `d ≤ k`. A `k`-dimensional subspace has `k` "units" to spend.
5. *Spend the budget on the largest weights.* With weights `σ₁² ≥ σ₂² ≥ ...`, the sum `Σ σ_i²t_i` is largest when `t₁ = ... = t_k = 1` and the rest are 0. That subspace is the span of `u₁, ..., u_k`, and the resulting `PA` is `A_k`.

What kind of statement is this? A "for every `B`" inequality together with one `B` that attains it. What it does not say: that `A_k` is the *only* best approximation (ties between singular values allow others), or that the result holds for every way of measuring error (this proof is for the Frobenius norm).

**By hand, every step.** Each move, with its reasons. Alongside, the 2-by-2 example with `k = 1` and one particular competitor column space: the line spanned by `q = (0, 1)`, so `P = qqᵀ = [[0, 0], [0, 1]]`.

*Move 1.* To be shown: `‖A − B‖_F² = ‖(I − P)A‖_F² + ‖PA − B‖_F²`.

1. Write `A − B = (A − PA) + (PA − B)`. (Add and subtract `PA`.)
2. Look at one column. Column `c` of `A − PA` is `(I − P)a_c`, the part of `a_c` orthogonal to the subspace. (Lesson 027: `I − P` projects onto the orthogonal complement.)
3. Column `c` of `PA − B` is `Pa_c − b_c`. Both `Pa_c` and `b_c` lie in the subspace (`b_c` is a column of `B`, and the subspace *is* the column space of `B`), so their difference does too.
4. A vector orthogonal to the subspace and a vector inside it are orthogonal. Pythagoras for column `c`: `‖a_c − b_c‖² = ‖(I − P)a_c‖² + ‖Pa_c − b_c‖²`.
5. Add over all columns. (The squared Frobenius norm is the sum of the squared column lengths.)
6. The second term is `≥ 0`, so `‖A − B‖_F² ≥ ‖(I − P)A‖_F²`.
7. Pythagoras again, for each column of `A = PA + (I − P)A`: `‖A‖_F² = ‖PA‖_F² + ‖(I − P)A‖_F²`. So `‖(I − P)A‖_F² = ‖A‖_F² − ‖PA‖_F²`.

Example: `PA = [[0, 0], [4, 5]]` (the second row of `A` is kept). `‖PA‖_F² = 16 + 25 = 41`. So every `B` with this column space has squared error at least `50 − 41 = 9`. That is the candidate "keep row 2" above, which has error exactly 9.

*Move 3.* To be shown: `‖PA‖_F² = Σ_i σ_i²t_i` with `t_i = ‖Pu_i‖²`.

1. `PA = Σ_i σ_i(Pu_i)v_iᵀ`. (Apply `P` to each term of `A = Σ σ_iu_iv_iᵀ`.)
2. The Frobenius inner product of two terms factors as before: `⟨(Pu_i)v_iᵀ, (Pu_j)v_jᵀ⟩_F = ((Pu_i)ᵀ(Pu_j))(v_iᵀv_j)`.
3. For `i ≠ j` the second factor `v_iᵀv_j` is 0. So the cross terms vanish, whatever `(Pu_i)ᵀ(Pu_j)` is. (This is the lesson's remark: the `Pu_i` need not be orthogonal to each other; the `v_i` are, and that suffices.)
4. For `i = j`: `‖Pu_i‖²·1 = t_i`.
5. So `‖PA‖_F² = Σ_i σ_i²t_i`.
6. `0 ≤ t_i ≤ 1`, because a projection never lengthens a vector (`‖u_i‖² = ‖Pu_i‖² + ‖(I − P)u_i‖²`) and `‖u_i‖ = 1`.

Example: `Pu₁ = (0, 3/√10)`, so `t₁ = 9/10`. `Pu₂ = (0, 1/√10)`, so `t₂ = 1/10`. `σ₁²t₁ + σ₂²t₂ = 45·(9/10) + 5·(1/10) = 40.5 + 0.5 = 41`. That matches `‖PA‖_F² = 41`.

*Move 4.* To be shown: `Σ_i t_i ≤ d`, summing over the `r` positive singular directions.

1. Let `q₁, ..., q_d` be an orthonormal basis of the subspace. Then `Pu_i = Σ_j (q_jᵀu_i)q_j` and `t_i = ‖Pu_i‖² = Σ_j (q_jᵀu_i)²`. (Lesson 027: projection with an orthonormal basis, and the squared norm of a combination of orthonormal vectors.)
2. Complete `u₁, ..., u_r` to an orthonormal basis `u₁, ..., u_m` of the whole output space, and define `t_i` the same way for the added vectors.
3. Sum over all `m`: `Σ_i t_i = Σ_j Σ_i (q_jᵀu_i)²`. (Exchange the order of the two sums.)
4. For a fixed `j`, `Σ_i (q_jᵀu_i)²` is the sum of the squared coordinates of `q_j` in the orthonormal basis `u₁, ..., u_m`, which is `‖q_j‖² = 1`.
5. So the sum over all `m` is `d`. Each `t_i ≥ 0`, so the sum over only the first `r` is at most `d`, and `d ≤ k`.

Example: `t₁ + t₂ = 9/10 + 1/10 = 1 = d`. The line has one unit of budget, and it spent `9/10` on the first direction and `1/10` on the second.

*Move 5.* Assume `1 ≤ k < r`, as the section does; the sums over `i` run over the `r` positive singular directions. To be shown: if `0 ≤ t_i ≤ 1`, `Σ_i t_i ≤ k` and `s₁ ≥ s₂ ≥ ... ≥ s_r > 0` (where `s_i = σ_i²`), then `Σ_i s_it_i ≤ s₁ + ... + s_k`. The hypothesis is used in steps 1 and 2: `s_k` must exist, and the sum over `i ≤ k` must have `k` terms; both need `k ≤ r` (the case `k = r` is covered below with `k ≥ r`). The two cases it leaves out need no inequality, as the section says. If `k = 0`, the only matrix of rank at most 0 is `B = 0`, with squared error `‖A‖_F²`, and `A₀ = 0`. If `k ≥ r`, `A_k = A` has error 0, which nothing can beat. (Without `k < r` step 2 below would be false: for `r = 1` and `k = 2` the sum over `i ≤ k` has only the term `i = 1`, so it is `1 − t₁`, not `2 − t₁`.) The section's chain of three inequalities compares what is *missing* in the first `k` positions with what is *spent* in the tail.

1. `Σ_{i≤k} s_i(1 − t_i) ≥ s_k Σ_{i≤k} (1 − t_i)`. (For `i ≤ k`, `s_i ≥ s_k`, and `1 − t_i ≥ 0`.)
2. `Σ_{i≤k} (1 − t_i) = k − Σ_{i≤k} t_i`. (There are `k` ones, because `k ≤ r`.)
3. `k − Σ_{i≤k} t_i ≥ Σ_{i>k} t_i`. (Rearranged, this says `k ≥ Σ_{all i} t_i`: the budget.)
4. `s_k Σ_{i>k} t_i ≥ Σ_{i>k} s_it_i`. (For `i > k`, `s_k ≥ s_i`, and `t_i ≥ 0`.)
5. Chain steps 1 to 4: `Σ_{i≤k} s_i(1 − t_i) ≥ Σ_{i>k} s_it_i`.
6. Expand the left side: `Σ_{i≤k} s_i − Σ_{i≤k} s_it_i ≥ Σ_{i>k} s_it_i`.
7. Move the middle sum to the right: `Σ_{i≤k} s_i ≥ Σ_{i≤k} s_it_i + Σ_{i>k} s_it_i = Σ_i s_it_i`.

Example (`k = 1`, `s = (45, 5)`, `t = (9/10, 1/10)`). Step 1: missing weight `45·(1 − 9/10) = 4.5`. Step 4: tail spending `5·(1/10) = 0.5`. `4.5 ≥ 0.5`. In words: moving the `1/10` of budget from direction 2 to direction 1 would gain `45/10` and lose `5/10`.

*Conclusion.* For every `B` of rank at most `k`:

`‖A − B‖_F² ≥ ‖A‖_F² − ‖PA‖_F² = Σ_i s_i − Σ_i s_it_i ≥ Σ_i s_i − Σ_{i≤k} s_i = Σ_{i>k} σ_i²`,

and `B = A_k` has exactly this error, by Idea 1. For the example: every rank-one `B` has squared error at least 5, and `A₁` has squared error 5.

**In Python, line by line.** NumPy. For a rank-one competitor the column space is a line through the origin at some angle `φ`. The snippet tries twelve angles.

<!-- run:028-16 -->
```python
import math
import numpy as np

A = np.array([[3.0, 0.0], [4.0, 5.0]])
total = float(np.sum(A * A))                      # ||A||_F^2 = 50

# Every rank-one B has a column space spanned by one unit vector q = (cos phi, sin phi).
# For that column space the best B is P A with P = q q^T, and its squared error is ||A||_F^2 - ||P A||_F^2.
print(" phi (deg)   ||P A||_F^2   squared error")
best = None
for degrees in range(0, 180, 15):
    phi = math.radians(degrees)
    q = np.array([math.cos(phi), math.sin(phi)])
    PA = np.outer(q, q) @ A
    captured = float(np.sum(PA * PA))
    error = total - captured
    print(f"   {degrees:>3}        {captured:8.4f}      {error:8.4f}")
    if best is None or error < best[1]:
        best = (degrees, error)

angle_u1 = math.degrees(math.atan2(3.0, 1.0))     # u1 = (1, 3)/sqrt(10)
q = np.array([1.0, 3.0]) / math.sqrt(10.0)
PA = np.outer(q, q) @ A
print(f"at the direction of u1 (phi = {angle_u1:.4f} deg): captured {float(np.sum(PA * PA)):.4f}, error {total - float(np.sum(PA * PA)):.4f}")
print("smallest error on the 15-degree grid:", f"{best[1]:.4f}", "at", best[0], "degrees; sigma2^2 = 5 is never beaten")
```
<!-- out:028-16 -->
```text
 phi (deg)   ||P A||_F^2   squared error
     0          9.0000       41.0000
    15         17.1436       32.8564
    30         27.3923       22.6077
    45         37.0000       13.0000
    60         43.3923        6.6077
    75         44.8564        5.1436
    90         41.0000        9.0000
   105         32.8564       17.1436
   120         22.6077       27.3923
   135         13.0000       37.0000
   150          6.6077       43.3923
   165          5.1436       44.8564
at the direction of u1 (phi = 71.5651 deg): captured 45.0000, error 5.0000
smallest error on the 15-degree grid: 5.1436 at 75 degrees; sigma2^2 = 5 is never beaten
```

- `total` is `‖A‖_F² = 50`: `A * A` squares every entry and `np.sum` adds them.
- For each angle, `q` is the unit vector `(cos φ, sin φ)`, `np.outer(q, q)` is the projection matrix `P = qqᵀ`, and `PA` is the best `B` with that column space (Move 1).
- `captured` is `‖PA‖_F²` and `error` is `50 − captured`.
- The table: at 0° the error is 41; it falls to `5.1436` at 75° and rises again to 9 at 90° (the line `q = (0, 1)` of the hand example). No row is below 5.
- The second-to-last line evaluates the direction of `u₁ = (1, 3)/√10`, at `71.5651°`: captured 45, error 5.

A larger matrix, all values of `k`:

<!-- run:028-17 -->
```python
import numpy as np

np.set_printoptions(precision=4, suppress=True)
rng = np.random.default_rng(0)
A = rng.normal(size=(6, 4))
U, s, Vh = np.linalg.svd(A, full_matrices=False)
print("singular values:", s)
print("||A||_F^2 =", round(float(np.sum(A * A)), 6), "  sum of s**2 =", round(float(np.sum(s ** 2)), 6))

print(" k   rank(A_k)   ||A - A_k||_F^2   sum of s[k:]**2   error of keeping the first k columns of A")
for k in range(0, 5):
    A_k = (U[:, :k] * s[:k]) @ Vh[:k]
    error = float(np.sum((A - A_k) ** 2))
    tail = float(np.sum(s[k:] ** 2))
    columns_only = A.copy()
    columns_only[:, k:] = 0.0
    error_columns = float(np.sum((A - columns_only) ** 2))
    print(f" {k}       {np.linalg.matrix_rank(A_k)}          {error:8.4f}          {tail:8.4f}          {error_columns:8.4f}")
```
<!-- out:028-17 -->
```text
singular values: [3.0361 2.0335 1.8563 0.8954]
||A||_F^2 = 17.600662   sum of s**2 = 17.600662
 k   rank(A_k)   ||A - A_k||_F^2   sum of s[k:]**2   error of keeping the first k columns of A
 0       0           17.6007           17.6007           17.6007
 1       1            8.3829            8.3829           11.0842
 2       2            4.2476            4.2476            7.3195
 3       3            0.8017            0.8017            2.6563
 4       4            0.0000            0.0000            0.0000
```

- `rng = np.random.default_rng(0)` creates a random generator with a fixed seed, so the same 6-by-4 matrix is produced on every run.
- `(U[:, :k] * s[:k]) @ Vh[:k]` is `A_k`: the first `k` columns of `U`, each scaled by its singular value, times the first `k` rows of `Vh`. For `k = 0` the slices are empty and the product is the zero matrix.
- The table compares `‖A − A_k‖_F²` with `sum of s[k:]**2`, the sum of the squares of the discarded singular values. The two columns agree on every row: `17.6007, 8.3829, 4.2476, 0.8017, 0`.
- The last column is a different rank-`k` approximation: keep the first `k` columns of `A` and zero the rest. Its error is larger on every row with `0 < k < 4` (`11.0842` against `8.3829`, and so on).
- `np.linalg.matrix_rank(A_k)` confirms that `A_k` has rank `k`.

**Picture.** Left panel: the horizontal axis is the angle `φ` of the competitor's column space, from 0° to 180°; the vertical axis is the squared error of the best rank-one matrix with that column space. Look first at the dashed red line at height 5: it is `σ₂²`, the bound of the theorem. The solid blue curve touches it at one place, the green dot at `φ ≈ 71.57°`, the direction of `u₁`, and is above it everywhere else. The orange square marks the worst direction, `u₂`, with error `45 = σ₁²`. Right panel: a different, made-up matrix with singular values 5, 2, 1. The bars show the squared error left after keeping `k` directions: `30, 5, 1, 0`. Keeping one direction removes `25/30`, about 83 percent, of the squared size. Conclude: the error of a truncated SVD is read off the singular values alone, and when they fall quickly a low rank captures most of the matrix.

![Left: squared error of the best rank-one approximation as a function of the direction of its column space, with minimum 5 at 71.57 degrees and maximum 45. Right: bars 30, 5, 1, 0 for the squared error after keeping 0, 1, 2 or 3 singular directions of a matrix with singular values 5, 2, 1](../../figures/028_low_rank_error.png)

**Common mistake.** Two, one arithmetical and one of interpretation.

1. *Adding singular values instead of their squares.* Exercise 5: singular values 5, 2, 1, keep the first. The squared Frobenius error is `2² + 1² = 5`, and the error is `√5 ≈ 2.24`. Adding `2 + 1 = 3` is wrong. So is reporting 5 as "the error" without the word "squared". How to notice: check with a matrix you can compute, as the snippets do.
2. *Reading a small reconstruction error as "nothing important was lost".* The lesson's last paragraph warns about this. The Frobenius norm weighs every entry equally. A direction with a small singular value can be the one a later layer reads. The repair: after compressing, measure the quantity you care about (loss, accuracy), in addition to the matrix error.

**Why a researcher cares.** This theorem is behind two things you will meet often.

*Pretrained weights are not low-rank.* The main tutorial's [17.6](../../../tutorial/17_linear_algebra_deeper.md#176-the-svd-and-the-eckartyoung-theorem) applies the formula of this section to GPT-2's 768-by-3072 matrix: `‖W‖_F = 216.839`, and the best rank-128 approximation has relative Frobenius error `0.7589`, with the measured value and the value from the tail formula `sqrt(sum_{i>r} sigma_i^2)/||W||_F` printed side by side and equal. Keeping one sixth of the directions (128 of 768) still leaves a relative error of about three quarters. The tutorial's conclusion: "pretrained weight matrices are not low-rank". `code/test_lora.py` (line 91, `test_eckart_young_error_monotone_and_formula`) checks the formula in the test suite.

*LoRA assumes the change is low-rank.* [17.9 LoRA, derived](../../../tutorial/17_linear_algebra_deeper.md#179-lora-derived) writes the fine-tuned weight as `W = W₀ + (α/r)BA`, where `B` has `r` columns and `A` has `r` rows. A product `BA` of that shape has rank at most `r`, so at most `r` positive singular values (problem 6 below computes an example). The tutorial's sentence: "What LoRA bets on is that the *change* during fine-tuning is low-rank." By the theorem of this section, the best any rank-`r` update can do in approximating a full update `ΔW` is the tail `√(Σ_{i>r} σ_i(ΔW)²)`. If "rank 8 is enough" means approximating a specified full update in Frobenius norm, choose an error tolerance and test that tail. If it means preserving task performance, measure that performance. The full update's singular values alone do not decide it. For example, `ΔW = I₂` and `C = diag(1, 0)` agree on every task input `x = (t, 0)`: both output `(t, 0)`. Yet `ΔW` has singular values 1 and 1, with no decay, and `‖ΔW − C‖_F = 1`. A rank-one update suffices for these inputs despite the matrix error. If you misread this, you may conclude from "LoRA works" that the weights themselves are low-rank, which the measurement above contradicts.

## Python calculation

Predict the rank-one reconstruction and pseudoinverse solution. This block uses exact fractions for A⁺y in the hand example without requiring a numerical SVD routine.

```python
from fractions import Fraction as F

y = [2, 4, 5]
theta = [F(y[0] + y[1], 4), F(y[0] + y[1], 4)]
fitted = [theta[0] + theta[1], theta[0] + theta[1], F(0)]
residual = [target - prediction for target, prediction in zip(y, fitted)]
print([str(value) for value in theta])
print([str(value) for value in fitted])
print(sum(value**2 for value in residual))
```

Expect `['3/2', '3/2']`, `['3', '3', '0']`, `27`. Explain why changing y's third coordinate cannot change θ for this A, though it changes the residual loss.

### Step by step: the Python block, line by line

This part reads the block above one line at a time, connects each line to the hand calculation, and answers the question that closes the section.

**Say it aloud.** "Theta is y-one plus y-two, over four, in both components. The fitted output is theta-one plus theta-two, twice, and then zero. The residual is target minus prediction."

**How to think about it.** The block does not call an SVD routine. It uses the pseudoinverse found by hand, `A⁺ = [[1/4, 1/4, 0], [1/4, 1/4, 0]]`, written out as arithmetic. Predict the three printed lines before reading on: `θ = ((2 + 4)/4, (2 + 4)/4) = (3/2, 3/2)`; fitted `(3, 3, 0)`; squared error `(−1)² + 1² + 5² = 27`.

**By hand, every step.** Where the formula `(y₁ + y₂)/4` comes from.

1. `θ* = A⁺y`. Row 1 of `A⁺` is `(1/4, 1/4, 0)`.
2. `θ*₁ = (1/4)y₁ + (1/4)y₂ + 0·y₃ = (y₁ + y₂)/4`.
3. Row 2 is the same, so `θ*₂ = (y₁ + y₂)/4`.
4. `y₃` is multiplied by 0 in both rows. It does not appear in `θ*`.
5. Fitted output: `Aθ* = (θ*₁ + θ*₂, θ*₁ + θ*₂, 0) = ((y₁ + y₂)/2, (y₁ + y₂)/2, 0)`. The first two fitted values are the *average* of the first two targets, and the third is always 0.
6. Residual: `(y₁ − (y₁ + y₂)/2, y₂ − (y₁ + y₂)/2, y₃) = ((y₁ − y₂)/2, (y₂ − y₁)/2, y₃)`.
7. Squared error: `(y₁ − y₂)²/4 + (y₁ − y₂)²/4 + y₃² = (y₁ − y₂)²/2 + y₃²`. For `y = (2, 4, 5)`: `4/2 + 25 = 27`.

Why changing `y₃` cannot change `θ`. Three ways to say the same thing.

- *From the matrix.* The third row of `A` is `(0, 0)`. The third fitted value is `0·θ₁ + 0·θ₂ = 0` for every `θ`. No choice of parameters can move it, so the third target cannot influence which parameters are best.
- *From the geometry.* The column space is the line spanned by `u₁ = (1, 1, 0)/√2`. Its third component is 0. Changing `y₃` moves `y` along `(0, 0, 1)`, which is orthogonal to the column space, so the projection of `y` onto the column space does not move.
- *From the formula.* The third column of `A⁺` is zero (step 4).

The squared error does change: it contains `y₃²` (step 7). The third observation is pure residual. A data point that the model cannot respond to adds to the loss and teaches the parameters nothing.

**In Python, line by line.** The block of the section, read line by line:

- `from fractions import Fraction as F` imports the exact fraction type under the short name `F`.
- `y = [2, 4, 5]` is the target vector, a list of three integers.
- `theta = [F(y[0] + y[1], 4), F(y[0] + y[1], 4)]` builds `(y₁ + y₂)/4` twice. `F(6, 4)` is stored in lowest terms as `3/2`. Python indexes from 0, so `y[0]` is `y₁`.
- `fitted = [theta[0] + theta[1], theta[0] + theta[1], F(0)]` is `Aθ`, written out row by row.
- `residual = [target - prediction for target, prediction in zip(y, fitted)]` pairs each target with its prediction and subtracts. `zip` walks the two lists together.
- `print([str(value) for value in theta])` converts each fraction to text so that it prints as `'3/2'`; printing the fractions directly would show `Fraction(3, 2)`.
- `print(sum(value**2 for value in residual))` adds the squared residuals: 27.

The same block wrapped in a function, run for four target vectors.

<!-- run:028-18 -->
```python
from fractions import Fraction as F

def run(y):
    theta = [F(y[0] + y[1], 4), F(y[0] + y[1], 4)]
    fitted = [theta[0] + theta[1], theta[0] + theta[1], F(0)]
    residual = [target - prediction for target, prediction in zip(y, fitted)]
    return theta, fitted, sum(value ** 2 for value in residual)

for y in [[2, 4, 5], [2, 4, 0], [2, 4, -100], [3, 4, 5]]:
    theta, fitted, loss = run(y)
    print(f"y = {y}: theta = {[str(v) for v in theta]}, fitted = {[str(v) for v in fitted]}, squared error = {loss}")

A_plus = [[F(1, 4), F(1, 4), F(0)], [F(1, 4), F(1, 4), F(0)]]
print("third column of A+:", [str(row[2]) for row in A_plus], " -> the third target is multiplied by zero")
```
<!-- out:028-18 -->
```text
y = [2, 4, 5]: theta = ['3/2', '3/2'], fitted = ['3', '3', '0'], squared error = 27
y = [2, 4, 0]: theta = ['3/2', '3/2'], fitted = ['3', '3', '0'], squared error = 2
y = [2, 4, -100]: theta = ['3/2', '3/2'], fitted = ['3', '3', '0'], squared error = 10002
y = [3, 4, 5]: theta = ['7/4', '7/4'], fitted = ['7/2', '7/2', '0'], squared error = 51/2
third column of A+: ['0', '0']  -> the third target is multiplied by zero
```

- `run(y)` is the lesson's block with `y` as an argument. It returns three values: the parameters, the fitted output, and the squared error.
- The first three target vectors differ only in `y₃`: 5, 0, −100. `theta` and `fitted` are identical on all three lines. The squared error is 27, 2 and 10002: by step 7, `2 + y₃²`.
- The fourth changes `y₁` from 2 to 3. Now `θ = (7/4, 7/4)`, the fitted values are `7/2` (the average of 3 and 4), and the squared error is `1/2 + 25 = 51/2`.
- The last line prints the third column of `A⁺`: two zeros.

**Common mistake.** Taking the formula `(y₁ + y₂)/4` as general. It is the pseudoinverse of *this* matrix. For another `A` the block would have to be rederived. Compare the two routes on a different matrix before trusting a hand-specialized formula: the general route is `np.linalg.pinv(A) @ y`, shown two sections above. A second mistake: reading "squared error 27" as a poor fit that better parameters could improve. Of the minimum squared error 27, 25 comes from the third target and 2 from the incompatible first two targets. No parameter choice can remove either part. Put `s = θ₁ + θ₂`: the squared error is `(2 − s)² + (4 − s)² + 25 = 2s² − 12s + 45 = 2(s − 3)² + 27`. Only the term `2(s − 3)²` can be removed by improving the parameters. At the optimum it is zero. The remaining first-two-target residual `(−1, 1, 0)` is orthogonal to the reachable line: `(−1, 1, 0)·(1, 1, 0) = 0`.

**Why a researcher cares.** Splitting an error into "the part the model class cannot reach" and "the part better parameters could remove" is a habit worth forming on this three-row example, because the same split is made, with much more effort, for real models: a loss that stays high may mean the optimizer has not finished, or that the model cannot represent the target at all. The two call for different fixes. And the zero column of `A⁺` shows how to ask "which observations shaped these parameters?" for linear least squares: since `θ* = A⁺y`, the effect of observation `j` on the fitted parameters is column `j` of `A⁺`, and here the third observation has none.

## Mental model

Symmetric matrices have orthogonal coordinates in which their action is scalar multiplication. SVD describes any rectangular map by orthogonal input directions, nonnegative scale factors, and orthogonal output directions. Zero scales explain lost information; small scales explain why inversion can amplify noise. The factorization describes a linear map, not every nonlinear network's global behavior.

## Speaking the language

Say “positive semidefinite,” “quadratic form,” “orthogonal diagonalization,” “singular value,” “left and right singular vectors,” “compact SVD,” and “minimum-norm least-squares solution.” State whether “rank” means exact algebraic rank or a thresholded numerical estimate.

## Translation practice

“The map stretches input direction v by σ toward output direction u” becomes Av=σu. Repair “singular values are eigenvalues of A”: their squares are eigenvalues of AᵀA; A may not even be square. Repair “the pseudoinverse recovers all inputs”: a nontrivial nullspace prevents unique recovery from outputs.

## Exercises

1. Classify diag(3,0), diag(3,−1), and diag(3,2) as PSD, PD, or indefinite.
2. Write the quadratic form of [[4,−2],[−2,1]] and find its null direction.
3. Find singular values of diag(−3,2). Explain why the negative eigenvalue does not give a negative singular value.
4. For A=[1 1], find its only positive singular value and the minimum-norm solution of Aθ=4.
5. If singular values are 5,2,1, what is the squared Frobenius error after retaining only the first direction?
6. A is m-by-n with compact rank r. State shapes of U_r,Σ_r,V_rᵀ,A⁺.
7. Why can a PSD matrix still be singular? Give an example and a nonzero null vector.
8. For the displayed 3-by-2 example, add t(1,−1) to θ=(3/2,3/2). Show why fitted values remain the same and parameter norm increases unless t=0.

## Worked solutions

1. PSD but not PD; indefinite; PD, respectively. These follow by inspecting the diagonal coefficients in the quadratic forms.
2. `4x₁²−4x₁x₂+x₂²=(2x₁−x₂)²`. Nullspace span(1,2), so PSD but not PD.
3. Three and two, ordered decreasingly. AᵀA has diagonal nine and four, whose nonnegative square roots define singular values.
4. AᵀA=[[1,1],[1,1]] has eigenvalues two and zero, so singular value √2. All θ₁+θ₂=4 fit; minimum norm is (2,2).
5. `2²+1²=5`, with Frobenius norm error √5.
6. m-by-r, r-by-r, r-by-n, n-by-m.
7. PSD allows zero eigenvalues. diag(1,0) annihilates (0,1).
8. The coordinate sum remains three. Squared norm becomes `(3/2+t)²+(3/2−t)²=9/2+2t²`, minimized uniquely at t=0.

## Checkpoint

Reconstruct the rank-one example and identify its visible output direction and invisible input direction. Explain why the pseudoinverse fits the closest reachable output and selects the shortest parameter vector, and why that choice does not remove a nonidentifiability in the data.

[Previous lesson](027_orthogonality_least_squares_and_qr.md) · [Next lesson](029_pca_conditioning_and_numerical_rank.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

When a symmetric matrix, a quadratic form, an SVD, a pseudoinverse or a low-rank approximation appears, ask these in order.

1. **What are the shapes?** `A` is `m`-by-`n`: inputs have `n` components, outputs `m`. `AᵀA` is `n`-by-`n`, `AAᵀ` is `m`-by-`m`, `A⁺` is `n`-by-`m`. How many singular values does the library return (`min(m, n)`)?
2. **Is the matrix symmetric?** Check before using any statement from the spectral theorem and before calling `eigh`. If it is not, the tool is the SVD.
3. **Which side do vectors multiply on?** Column convention (`Ax`, this lesson) or row convention (`xW`, the main tutorial and GPT-2's `Conv1D` weights)? The answer decides whether `U` or `V` holds the input directions. Check how the weight is stored, not only how the formula is written: PyTorch's `nn.Linear` stores its weight as an `(out_features, in_features)` array and computes `xWᵀ`, so for its weight the input directions are in `V` and the output directions in `U`, as in this lesson; GPT-2's `Conv1D` stores an `(in, out)` array and computes `xW`, so there the roles are swapped (`code/11_linear_algebra_lora.py`, lines 117 and 137, says both).
4. **Eigenvalues or singular values? Of which matrix?** "Spectrum" can mean either. Singular values are never negative and always sorted; eigenvalues of a non-symmetric matrix can be negative or complex.
5. **What is the rank, and by which definition?** Exact, or the number of singular values above a threshold? What is the threshold, and who chose it?
6. **Is a singular value zero, tiny or repeated?** Zero: information is lost and the pseudoinverse must not reciprocate it. Tiny: reciprocating it amplifies noise. Repeated: the subspace is determined, but its orthonormal basis is a choice. Nearly equal but distinct: the directions are determined up to paired signs, but small perturbations can change them substantially. A simple positive value remains determined even when it is tiny.
7. **What is fixed and what is a convention?** Signs of singular vectors, the order of eigenvalues (`eigh`: ascending; `svd`: descending), `V` versus `Vh`, full versus thin shapes.
8. **Did the data decide, or did the method?** Among unpenalized least-squares minimizers, minimum norm or a convergent optimizer's initial nullspace component can select a parameter vector. Adding a penalty to the loss can also change the fitted output; it need not merely break a tie.
9. **Which norm measures the error, and is it the quantity I care about?** Frobenius error treats all entries alike; the task may not.
10. **What would falsify the claim?** First state the error metric and tolerance. For a nonzero matrix and a claim of relative Frobenius error at most `ε` at rank `k`, a falsifier is `√(Σ_{i>k}σ_i² / Σ_iσ_i²) > ε`. No visible gap at `k` is needed: `diag(100, 1, 1)` at `k = 2` has `σ₂/σ₃ = 1`, yet the best relative error is `1/√10002 ≈ 0.009999` (six decimal places), below one percent. The zero matrix already has exact rank 0; relative error divides by zero there. For a claim about task performance, test the task metric against its own stated tolerance.

### Where this lives in real systems

- **A weight matrix decomposed.** [tutorial 17.6](../../../tutorial/17_linear_algebra_deeper.md#176-the-svd-and-the-eckartyoung-theorem) runs `torch.linalg.svd(Wfc, full_matrices=False)` on GPT-2's 768-by-3072 matrix (`code/11_linear_algebra_lora.py`, line 211; the Eckart–Young check is lines 211 to 234). It reports `sigma_1 = 42.105`, `sigma_768 = 0.949`, `||W||_F = 216.839` and a rank-128 relative error of `0.7589`.
- **Subspaces a head reads and writes.** [tutorial 17.7](../../../tutorial/17_linear_algebra_deeper.md#177-projections-and-subspaces-what-a-head-reads-and-writes) builds the projection `P = UUᵀ` of lesson 027 from an orthonormal basis and compares two subspaces through singular values (`torch.linalg.svdvals(Ur.T @ Ur1)`, line 285 of the same file).
- **Conditioning.** [tutorial 17.8](../../../tutorial/17_linear_algebra_deeper.md#178-norms-and-conditioning-practical-notes) defines the condition number as `σ₁/σ_min` and computes `42.105/0.949 ≈ 44.4` (to one decimal; the quotient rounded to three decimal places is 44.368). The largest singular value is also the "spectral norm", the largest factor by which the matrix can stretch a vector (problem 7 below).
- **LoRA.** [tutorial 17.9](../../../tutorial/17_linear_algebra_deeper.md#179-lora-derived) trains a rank-`r` update `BA` in place of a full matrix: for a 768-by-768 layer with `r = 8`, 12,288 trainable numbers against 589,824. The LoRA paper's abstract describes the method as one that "injects trainable rank decomposition matrices into each layer of the Transformer architecture".
- **Probes with more features than examples.** [tutorial 20.7](../../../tutorial/20_inside_a_trained_transformer.md#207-tool-5-probing) fits a linear probe on residual vectors with 768 components. Its first property has 288 balanced examples, 70 percent of them used for fitting (`ntr = int(0.7 * len(idx))` in `linear_probe`, `code/13_interpretability.py`, line 215): about 201 rows against 768 columns. A 201-by-768 matrix has rank at most 201, so its nullspace has dimension at least 567: many weight vectors give identical outputs on the training rows. The function adds a penalty `l2 * (w ** 2).sum()` to the loss, which prefers short weight vectors. This penalty can change the fitted outputs as well as prefer short weights; it is not only a tie-break among unpenalized minimizers. The probe's *accuracy* is a measurement, and the particular weight *direction* it returns depends in part on the penalty.

### A small investigation

**Question.** If a matrix is "a rank-2 signal plus noise", can the SVD tell that the signal has rank 2, and does truncating to rank 2 recover the signal?

**Prediction, written before running.** Build a 20-by-15 matrix of exact rank 2 with singular values 10 and 6, and add independent normal noise of standard deviation 0, 0.01, 0.1 and 1.0 to every entry. (a) With noise of these sizes, `np.linalg.matrix_rank` will report 15, the largest possible, because noise has a component in every direction. `matrix_rank` does not compute the exact algebraic rank: it counts the singular values above its default tolerance, the largest singular value times `max(m, n)` times machine epsilon, here about `10 · 20 · 2.2 × 10⁻¹⁶ ≈ 4.4 × 10⁻¹⁴`. Call its answer the *default-tolerance rank*. Noise far below that tolerance would not be counted, although the exact rank of `signal + noise` would still be 15; the noise sizes here, 0.01 and up, are far above it. (b) The third singular value will grow in proportion to the noise size. A 20-by-15 matrix of unit normal noise has a largest singular value of roughly `√20 + √15 ≈ 8.3` (a standard estimate, used here as a guide and not proved), so at noise 1.0 the noise will be as large as the second signal direction and the gap will close. (c) While the ratio `s₂/s₃` is large, truncating to rank 2 will recover the signal with a small relative miss; when the ratio is near 1 it will not.

**Method.** `signal = 10·u₁v₁ᵀ + 6·u₂v₂ᵀ` with orthonormal `u`'s and `v`'s obtained from QR factorizations of random matrices. For each noise size compute the singular values of `signal + noise`, the default-tolerance rank from `np.linalg.matrix_rank`, the count of singular values above the fixed threshold 1.5, and the relative Frobenius distance between the rank-2 truncation and the noiseless signal. One seed.

**Criterion, decided before running.** Call the rank "visible" when `s₂/s₃ > 5`. The prediction is supported if, for every noise size with a visible gap, the rank-2 truncation misses the signal by less than 10 percent, and if the gap is not visible at noise 1.0.

**Result.**

<!-- run:028-19 -->
```python
import numpy as np

rng = np.random.default_rng(0)
m, n = 20, 15

def orthonormal_columns(rows, count):
    Q, _ = np.linalg.qr(rng.normal(size=(rows, count)))
    return Q

U0 = orthonormal_columns(m, 2)
V0 = orthonormal_columns(n, 2)
signal = 10.0 * np.outer(U0[:, 0], V0[:, 0]) + 6.0 * np.outer(U0[:, 1], V0[:, 1])     # exact rank 2
print("rank of the signal:", int(np.linalg.matrix_rank(signal)))

for noise_size in [0.0, 0.01, 0.1, 1.0]:
    W = signal + noise_size * rng.normal(size=(m, n))
    U, s, Vh = np.linalg.svd(W, full_matrices=False)
    W2 = (U[:, :2] * s[:2]) @ Vh[:2]
    relative = float(np.linalg.norm(W2 - signal) / np.linalg.norm(signal))
    gap = "inf" if s[2] < 1e-12 else f"{s[1] / s[2]:.1f}"
    print(f"noise {noise_size:<4}: s1 = {s[0]:.2f}, s2 = {s[1]:.2f}, s3 = {s[2]:.2f}, s2/s3 = {gap:>5}, "
          f"matrix_rank {int(np.linalg.matrix_rank(W)):>2}, values above 1.5: {int(np.sum(s > 1.5))}, "
          f"rank-2 truncation misses the signal by {100 * relative:.1f}%")
```
<!-- out:028-19 -->
```text
rank of the signal: 2
noise 0.0 : s1 = 10.00, s2 = 6.00, s3 = 0.00, s2/s3 =   inf, matrix_rank  2, values above 1.5: 2, rank-2 truncation misses the signal by 0.0%
noise 0.01: s1 = 10.00, s2 = 6.00, s3 = 0.07, s2/s3 =  82.4, matrix_rank 15, values above 1.5: 2, rank-2 truncation misses the signal by 0.6%
noise 0.1 : s1 = 10.15, s2 = 5.91, s3 = 0.70, s2/s3 =   8.5, matrix_rank 15, values above 1.5: 2, rank-2 truncation misses the signal by 6.3%
noise 1.0 : s1 = 11.27, s2 = 7.85, s3 = 6.63, s2/s3 =   1.2, matrix_rank 15, values above 1.5: 12, rank-2 truncation misses the signal by 100.8%
```

All three parts held. (a) The default-tolerance rank (`matrix_rank`) is 2 without noise and 15 at every nonzero noise size, including 0.01. (b) `s₃` is `0.07`, `0.70`, `6.63` for noise 0.01, 0.1, 1.0: proportional to the noise, and `6.63/1.0` is of the size the estimate `8.3` suggested (somewhat smaller). (c) With gaps of 82.4 and 8.5 the truncation misses the signal by 0.6 and 6.3 percent. At noise 1.0 the gap is 1.2 and the truncation misses by 100.8 percent: it is further from the signal than the zero matrix would be (which misses by exactly 100 percent). The thresholded count stays at 2 until the last row, where 12 singular values exceed 1.5.

**What would have changed my mind.** If `matrix_rank` had stayed at 2 under noise of size 0.01, the claim "a rank that counts every singular value above rounding level does not measure the signal's rank on noisy data" would be wrong. If the truncation had missed badly while the gap was large, "a visible gap means the truncation is trustworthy" would be wrong. Limits of this evidence: one seed, one shape, one kind of noise. The 10 percent and factor-5 criteria were chosen for this experiment and are not general rules. A fair next step: repeat over several seeds and look at how the miss varies.

### Say it in one minute

"A symmetric matrix is its own transpose. Every real symmetric matrix has an orthonormal basis of eigenvectors, so it can be written Q lambda Q-transpose: change to eigenvector coordinates, scale each coordinate by its eigenvalue, change back. Its quadratic form, x-transpose S x, becomes a weighted sum of squares with the eigenvalues as weights, so the matrix is positive semidefinite exactly when no eigenvalue is negative. A-transpose-A is always of this kind. Its eigenvectors are the right singular vectors of A, and the square roots of its eigenvalues are the singular values. Dividing each image A v whose singular value is positive by that singular value gives the left singular vectors, which are again orthonormal; a zero singular value means A v is zero, and nothing is divided by it. So any matrix, of any shape, is U sigma V-transpose: make an orthogonal change of input coordinates, scale with sigma, then make an orthogonal change of output coordinates; either orthogonal change may include a reflection; the unit sphere becomes an ellipsoid whose half-axes are the singular values. The pseudoinverse reciprocates only the positive singular values; applied to a target it gives the least-squares solution of smallest norm, which is a choice made by the method when the data leave a nullspace direction undetermined. Keeping the k largest singular terms gives the closest matrix of rank at most k in Frobenius norm, and the squared error is the sum of the squares of the singular values that were dropped."

## More practice, fully worked

### Problem 1 (routine, by hand)

`S = [[3, 1], [1, 3]]`. Find its eigenvalues and an orthonormal basis of eigenvectors, write `S = QΛQᵀ`, classify `S`, and evaluate the quadratic form at `x = (1, 2)` in two ways.

**Solution.**

1. Characteristic polynomial: `(3 − λ)² − 1 = 0`, so `3 − λ = 1` or `3 − λ = −1`.
2. `λ = 2` or `λ = 4`. Check: trace `2 + 4 = 6 = 3 + 3`; determinant `2·4 = 8 = 9 − 1`.
3. Write a candidate as `w = (α, β)`. For `λ = 4`, `(S − 4I)w = 0` gives `−α + β = 0`; the second row is its negative. Choose `w = (1, 1)` and normalize: `q₁ = (1, 1)/√2`.
4. For `λ = 2`, both rows give `α + β = 0`. Choose `w = (1, −1)` and normalize: `q₂ = (1, −1)/√2`.
5. `q₁·q₂ = (1 − 1)/2 = 0`. `Q = (1/√2)[[1, 1], [1, −1]]`, `Λ = diag(4, 2)`.
6. Rebuild: `4q₁q₁ᵀ + 2q₂q₂ᵀ = 2[[1, 1], [1, 1]] + 1[[1, −1], [−1, 1]] = [[3, 1], [1, 3]]`. Correct.
7. Both eigenvalues are positive: positive definite.
8. Form, directly: `3x₁² + 2x₁x₂ + 3x₂²` at `(1, 2)`: `3 + 4 + 12 = 19`.
9. Form, in eigenvector coordinates: `z₁ = q₁·x = 3/√2`, `z₂ = q₂·x = (1 − 2)/√2 = −1/√2`. `4z₁² + 2z₂² = 4·(9/2) + 2·(1/2) = 18 + 1 = 19`. The same.

### Problem 2 (by hand, a full SVD)

Find an SVD of `A = [[2, 2], [−1, 1]]` and verify it by rebuilding `A` from outer products.

**Solution.**

1. Columns: `a₁ = (2, −1)`, `a₂ = (2, 1)`. `AᵀA`: `a₁·a₁ = 5`, `a₁·a₂ = 4 − 1 = 3`, `a₂·a₂ = 5`. So `AᵀA = [[5, 3], [3, 5]]`.
2. `(5 − λ)² − 9 = 0`, so `5 − λ = ±3`: `λ₁ = 8`, `λ₂ = 2`.
3. `σ₁ = √8 = 2√2`, `σ₂ = √2`.
4. Write a candidate as `w = (α, β)`. For 8: `−3α + 3β = 0`, so normalize `w = (1, 1)` to get `v₁ = (1, 1)/√2`; the other row is the negative of the first. For 2: both rows give `3α + 3β = 0`, so normalize `w = (1, −1)` to get `v₂ = (1, −1)/√2`.
5. `Av₁ = (2 + 2, −1 + 1)/√2 = (4, 0)/√2 = (2√2, 0)`. Length `2√2 = σ₁`. `u₁ = (1, 0)`.
6. `Av₂ = (2 − 2, −1 − 1)/√2 = (0, −2)/√2 = (0, −√2)`. Length `√2 = σ₂`. `u₂ = (0, −1)`.
7. `u₁·u₂ = 0`.
8. `σ₁u₁v₁ᵀ = 2√2·(1/√2)·[[1, 1], [0, 0]] = [[2, 2], [0, 0]]`.
9. `σ₂u₂v₂ᵀ = √2·(1/√2)·[[0, 0], [−1·1, −1·(−1)]] = [[0, 0], [−1, 1]]`.
10. Sum: `[[2, 2], [−1, 1]] = A`.
11. Second check: `|det A| = |2·1 − 2·(−1)| = 4`, and `σ₁σ₂ = 2√2·√2 = 4`.

What to notice: the rows of `A` are orthogonal to each other (`(2, 2)·(−1, 1) = 0`), which is why the `u`'s came out as coordinate vectors, and the singular values are the lengths of the rows, `√8` and `√2`. The minus sign in `u₂` is forced by the choice of `v₂`; choosing `v₂ = (−1, 1)/√2` would give `u₂ = (0, 1)`.

### Problem 3 (find and repair the error)

(The **Jacobian** of a layer is the matrix that says how each output changes, to first order, when each input changes by a small amount; for a linear layer it is the layer's own matrix. [Lesson 045](../05_calculus/045_multivariable_derivatives_and_jacobians.md) defines it. In this problem only the matrix matters.)

A report says: "The Jacobian of this layer is `J = [[0, 2], [0, 0]]`. Both of its eigenvalues are 0, so the layer cannot amplify any input; its gain is zero." Find the error and repair the statement.

**Solution.** The eigenvalues are computed correctly: `J` is triangular with zeros on the diagonal. The error is the step from eigenvalues to "cannot amplify". How much a matrix can stretch a vector is measured by its singular values. Compute them.

<!-- run:028-20 -->
```python
import math
import numpy as np

J = [[0, 2], [0, 0]]

# Eigenvalues: J is triangular, so they are the diagonal entries.
print("eigenvalues of J:", [J[0][0], J[1][1]])

# Singular values: square roots of the eigenvalues of J^T J.
JtJ = [[sum(J[k][i] * J[k][j] for k in range(2)) for j in range(2)] for i in range(2)]
print("J^T J =", JtJ, " (diagonal, so its eigenvalues are", JtJ[1][1], "and", JtJ[0][0], ")")
print("singular values of J:", [math.sqrt(JtJ[1][1]), math.sqrt(JtJ[0][0])])

x = [0, 1]
Jx = [J[0][0] * x[0] + J[0][1] * x[1], J[1][0] * x[0] + J[1][1] * x[1]]
print("J (0, 1) =", Jx, ": a unit input becomes an output of length", math.hypot(*Jx))
print("NumPy: eigenvalues", np.linalg.eigvals(np.array(J, dtype=float)).real + 0.0,
      " singular values", np.linalg.svd(np.array(J, dtype=float), compute_uv=False))
```
<!-- out:028-20 -->
```text
eigenvalues of J: [0, 0]
J^T J = [[0, 0], [0, 4]]  (diagonal, so its eigenvalues are 4 and 0 )
singular values of J: [2.0, 0.0]
J (0, 1) = [2, 0] : a unit input becomes an output of length 2.0
NumPy: eigenvalues [0. 0.]  singular values [2. 0.]
```

- `JtJ` is `JᵀJ = [[0, 0], [0, 4]]`, diagonal, with eigenvalues 4 and 0, so the singular values are 2 and 0.
- The input `(0, 1)` has length 1 and its image `(2, 0)` has length 2: the layer doubles this input.
- NumPy agrees: eigenvalues `[0. 0.]`, singular values `[2. 0.]`.

Repair: "Both eigenvalues of `J` are 0, and its singular values are 2 and 0: the layer doubles the length of inputs along `(0, 1)` and sends inputs along `(1, 0)` to zero." How one could have noticed: `J` is not symmetric, so its eigenvalues do not determine how much it stretches. They give only a lower bound: if `Jv = λv` for a real `λ` and a unit vector `v`, then `‖Jv‖ = |λ|`, so the largest stretch `σ₁` is at least `|λ|`. Small or zero eigenvalues do not rule out large stretching, and here the bound is `σ₁ ≥ 0`, which says nothing. Also, the matrix has an entry 2, which already shows that some input is mapped to something of length 2. The general lesson: for a non-symmetric matrix, eigenvalues describe what happens under *repeated* application to the same space (here `J·J = 0`), and singular values describe the gain of *one* application.

### Problem 4 (explain aloud)

Explain to a colleague, in under a minute and without writing, why "the pseudoinverse gives *the* solution" is a misleading sentence when the design matrix has dependent columns.

**Model answer.** "When the columns are dependent there is a direction in parameter space that the outputs cannot see: move the parameters along it and every prediction stays the same. So the data cannot tell those parameter vectors apart; there is a whole line or plane of them with identical error. The pseudoinverse returns the one closest to the origin. That is a rule we added, minimum norm. A different tie-breaking rule restricted to the same minimizers can select another point. With a convergent learning rate, changing gradient descent's initial nullspace component changes the selected minimizer; changing only its row-space component does not. Adding a penalty to the loss can instead change the fitted output. So I would say 'the minimum-norm least-squares solution', and I would not interpret the individual parameter values as something the data measured. What the data did determine is the fitted output, and the component of the parameters orthogonal to the nullspace."

**By hand, every step.** A penalty need not preserve the least-squares fit. For `A = [1 1]` and target 4, minimize `(θ₁ + θ₂ − 4)² + θ₁² + θ₂²`. Set `s = θ₁ + θ₂` and `d = θ₁ − θ₂`, so `θ₁² + θ₂² = (s² + d²)/2`. The objective becomes `(s − 4)² + (s² + d²)/2 = (3/2)(s − 8/3)² + d²/2 + 16/3`. Both squares are minimized at `s = 8/3`, `d = 0`, hence `θ₁ = θ₂ = 4/3`. The fitted value is `8/3`, not 4: the penalized answer is outside the original minimizer line.

### Problem 5 (coding)

Write `svd_from_gram(A)` that returns a compact SVD built the way this lesson derives it: eigen-decompose `AᵀA`, sort largest first, take square roots, keep the positive ones, and set `u_i = Av_i/σ_i`. Test it on both example matrices.

**Solution.**

<!-- run:028-21 -->
```python
import numpy as np

def svd_from_gram(A, threshold=1e-10):
    """Compact SVD built the way the lesson derives it: eigenvectors of A^T A, then u_i = A v_i / sigma_i.

    For teaching. Forming A^T A squares the sensitivity (lesson 027); library SVD routines avoid it."""
    eigenvalues, V = np.linalg.eigh(A.T @ A)           # ascending order
    order = np.argsort(eigenvalues)[::-1]              # largest first
    eigenvalues, V = eigenvalues[order], V[:, order]
    sigma = np.sqrt(np.clip(eigenvalues, 0.0, None))   # clip: rounding can give a tiny negative eigenvalue
    r = int(np.sum(sigma > threshold * sigma[0])) if sigma[0] > 0 else 0
    V_r, sigma_r = V[:, :r], sigma[:r]
    U_r = (A @ V_r) / sigma_r                          # divides column i by sigma_i
    return U_r, sigma_r, V_r

np.set_printoptions(precision=6, suppress=True)
for name, A in [("[[3, 0], [4, 5]]", np.array([[3.0, 0.0], [4.0, 5.0]])),
                ("[[1, 1], [1, 1], [0, 0]]", np.array([[1.0, 1.0], [1.0, 1.0], [0.0, 0.0]]))]:
    U_r, sigma_r, V_r = svd_from_gram(A)
    print(f"A = {name}: rank {len(sigma_r)}, singular values {sigma_r}")
    print("  shapes U_r, V_r:", U_r.shape, V_r.shape)
    print("  U_r^T U_r == I:", np.allclose(U_r.T @ U_r, np.eye(len(sigma_r))),
          "  rebuilds A:", np.allclose((U_r * sigma_r) @ V_r.T, A))
    print("  library singular values:", np.linalg.svd(A, compute_uv=False) + 0.0)
```
<!-- out:028-21 -->
```text
A = [[3, 0], [4, 5]]: rank 2, singular values [6.708204 2.236068]
  shapes U_r, V_r: (2, 2) (2, 2)
  U_r^T U_r == I: True   rebuilds A: True
  library singular values: [6.708204 2.236068]
A = [[1, 1], [1, 1], [0, 0]]: rank 1, singular values [2.]
  shapes U_r, V_r: (3, 1) (2, 1)
  U_r^T U_r == I: True   rebuilds A: True
  library singular values: [2. 0.]
```

- `np.linalg.eigh(A.T @ A)` returns ascending eigenvalues; `np.argsort(eigenvalues)[::-1]` gives the order largest first, and both the eigenvalues and the *columns* of `V` are reordered with it.
- `np.clip(eigenvalues, 0.0, None)` replaces any slightly negative value produced by rounding with 0 before the square root.
- `r` counts the singular values above a relative threshold; the `if` guards the zero matrix.
- `(A @ V_r) / sigma_r` computes all `Av_i` at once as columns and divides column `i` by `sigma_r[i]` (broadcasting along the last axis).
- Output: rank 2 with singular values `6.708204, 2.236068` for the 2-by-2 example, and rank 1 with singular value 2 for the 3-by-2 example, with orthonormality and reconstruction checked within the tolerances of `np.allclose` in both cases. These Boolean checks do not establish exact equality. The library lists `[2. 0.]` for the second matrix, because it returns `min(m, n)` values, zeros included.
- The docstring's warning matters: forming `AᵀA` squares the ratio of largest to smallest singular value, so small singular values are computed with less accuracy this way. Library routines work on `A` directly. Use this function to understand the construction, and the library to compute.

### Problem 6 (connects to machine learning)

A LoRA update for a layer with 8 inputs and 6 outputs uses rank `r = 2`: `ΔW = BA` with `B` of shape 6-by-2 and `A` of shape 2-by-8. (a) How many positive singular values can `ΔW` have? (b) What is the Frobenius error of its best rank-1 approximation? (c) Count trainable numbers for the full matrix and for the factors, here and for the sizes used in the main tutorial.

**Solution.** (a) Every column of `BA` is a combination of the 2 columns of `B`, so the column space has dimension at most 2 and the rank is at most 2: at most 2 positive singular values. (b) By the theorem of this lesson, the squared error of the best rank-1 approximation is the sum of the squares of the discarded singular values; with rank 2 that is `σ₂²`, so the error is `σ₂`. (c) Full: `d_out·d_in`. Factored: `r·d_out + r·d_in = r(d_in + d_out)`. The two are equal at `r = d_out·d_in/(d_in + d_out)`.

<!-- run:028-22 -->
```python
import numpy as np

np.set_printoptions(precision=4, suppress=True)
rng = np.random.default_rng(0)
d_out, d_in, r = 6, 8, 2
B = rng.normal(size=(d_out, r))             # (6, 2)
A = rng.normal(size=(r, d_in))              # (2, 8)
delta_W = B @ A                             # (6, 8): the weight update in factored form
s = np.linalg.svd(delta_W, compute_uv=False)
print("shape of the update:", delta_W.shape, " singular values:", s + 0.0)
print("values above 1e-10:", int(np.sum(s > 1e-10)), " -> rank", int(np.linalg.matrix_rank(delta_W)), "(at most r =", r, ")")

U, s, Vh = np.linalg.svd(delta_W, full_matrices=False)
rank_one = s[0] * np.outer(U[:, 0], Vh[0])
print("best rank-1 approximation: Frobenius error", round(float(np.linalg.norm(delta_W - rank_one)), 4),
      " = second singular value", round(float(s[1]), 4))

def counts(d_out, d_in, r):
    return d_out * d_in, r * (d_in + d_out)

for d_out, d_in, r in [(6, 8, 2), (768, 768, 8), (768, 768, 384), (768, 3072, 128)]:
    full, low = counts(d_out, d_in, r)
    print(f"{d_out} x {d_in}, r = {r:>3}: full {full:>9,}  factored {low:>9,}  ratio {full / low:6.2f}  "
          f"break-even rank {d_out * d_in / (d_out + d_in):.1f}")
```
<!-- out:028-22 -->
```text
shape of the update: (6, 8)  singular values: [5.6101 2.5527 0.     0.     0.     0.    ]
values above 1e-10: 2  -> rank 2 (at most r = 2 )
best rank-1 approximation: Frobenius error 2.5527  = second singular value 2.5527
6 x 8, r =   2: full        48  factored        28  ratio   1.71  break-even rank 3.4
768 x 768, r =   8: full   589,824  factored    12,288  ratio  48.00  break-even rank 384.0
768 x 768, r = 384: full   589,824  factored   589,824  ratio   1.00  break-even rank 384.0
768 x 3072, r = 128: full 2,359,296  factored   491,520  ratio   4.80  break-even rank 614.4
```

- `delta_W = B @ A` is 6-by-8. `np.linalg.svd(..., compute_uv=False)` returns only the singular values: `5.6101`, `2.5527` and four zeros. A 6-by-8 matrix could have six positive ones; this one has two.
- The best rank-1 approximation is `s[0] * np.outer(U[:, 0], Vh[0])`, and its Frobenius error equals the second singular value, `2.5527`.
- The table: for 6-by-8 with `r = 2`, 48 against 28. For 768-by-768 with `r = 8`: 589,824 against 12,288, a ratio of 48, as in tutorial 17.9. At `r = 384` the two counts are equal: the break-even rank for a square 768 layer. For 768-by-3072 with `r = 128`: 2,359,296 against 491,520, the pair of numbers printed in tutorial 17.6, with break-even rank `614.4`.

What this does not show: whether a rank-2 update is *enough* for a given task. Task sufficiency requires an evaluation of the trained model on the task. The singular values of a specified full update answer a different question: how closely a low-rank matrix can approximate that update in Frobenius norm. The `I₂` example in the LoRA discussion shows why the two questions can give different answers.

### Problem 7 (hard: the largest singular value is the largest stretch)

Prove that for every vector `x`, `‖Ax‖ ≤ σ₁‖x‖`, with equality at `x = v₁`. Then explain why `σ₁ ≤ ‖A‖_F`.

**Solution.**

1. Let `v₁, ..., v_n` be an orthonormal basis of eigenvectors of `AᵀA` with eigenvalues `σ₁² ≥ σ₂² ≥ ... ≥ 0` (using the convention with `n` values, zeros included).
2. Write `x = c₁v₁ + ... + c_nv_n` with `c_i = v_iᵀx`. Then `‖x‖² = c₁² + ... + c_n²`. (Orthonormal basis, lesson 027.)
3. `‖Ax‖² = xᵀAᵀAx`. (Idea 5 of the first section.)
4. `AᵀAx = Σ_i c_iσ_i²v_i`. (Each `v_i` is an eigenvector.)
5. `xᵀ(AᵀAx) = Σ_i c_i²σ_i²`. (Dot product of `Σ c_jv_j` with `Σ c_iσ_i²v_i`; the cross terms vanish by orthonormality.)
6. `Σ_i c_i²σ_i² ≤ σ₁² Σ_i c_i² = σ₁²‖x‖²`. (Each `σ_i² ≤ σ₁²`, and `c_i² ≥ 0`.)
7. Take square roots: `‖Ax‖ ≤ σ₁‖x‖`.
8. Equality at `x = v₁`: `c₁ = 1`, the others 0, and `‖Av₁‖ = σ₁`.
9. `‖A‖_F² = σ₁² + ... + σ_r² ≥ σ₁²`. (The identity of the low-rank section; the other terms are nonnegative.) So `σ₁ ≤ ‖A‖_F`, with equality exactly when the rank is at most 1.

Numbers, from the 2-by-2 example: the earlier NumPy snippet sampled 3601 unit vectors and found a longest sampled image of length `6.7082 ≈ σ₁` (four decimal places), and `‖A‖_F = √50 ≈ 7.07 ≥ 6.71`. For the GPT-2 matrix of tutorial 17.6 the two numbers are far apart, `42.105` against `216.839`, because 768 singular values contribute to the Frobenius norm and only the largest sets the maximal stretch. The number `σ₁` is called the **spectral norm** or operator 2-norm of `A`; tutorial 17.8 uses it under that name.

## Notebook

The companion notebook is [pq028_symmetric_matrices_and_svd.ipynb](../../../notebooks/prereq_steps/pq028_symmetric_matrices_and_svd.ipynb). It follows this lesson in order: the symmetry identity, quadratic forms and their classification, the spectral decomposition, the SVD built by hand and by NumPy, the pseudoinverse, low-rank approximation, and the rank-under-noise experiment. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the symmetric matrix whose level curves are drawn, the matrix whose action on the unit circle is drawn, the target vector of the pseudoinverse example, the rank `k` kept, and the noise size. It redraws the lesson's five figures with the same code, adds plots that redraw themselves from your numbers, and ends with five "Try it" exercises, each with a worked answer cell that runs. Its source of truth is the paired file `pq028_symmetric_matrices_and_svd.py` beside it.

## Sources

All pages were opened on 2026-12-08. The version line of each NumPy page read "NumPy v2.5 Manual"; the snippets ran with NumPy 2.5.4 and Python 3.13.5.

**Primary sources**

Sources opened for the second repair (access date recorded as 2026-12-08):

- Python 3.13, [Expressions, Calls](https://docs.python.org/3.13/reference/expressions.html#calls): "All argument expressions are evaluated before the call is attempted." This explains why `np.where` does not guard division in its arguments.
- NumPy 2.5, [numpy.where](https://numpy.org/doc/stable/reference/generated/numpy.where.html): "Return elements chosen from x or y depending on condition." This is selection from evaluated inputs.
- NumPy 2.5, [numpy.asarray](https://numpy.org/doc/stable/reference/generated/numpy.asarray.html): "Convert the input to an array." Used before accessing the transpose of a matrix held as a list.
- NumPy 2.5, [numpy.allclose](https://numpy.org/doc/stable/reference/generated/numpy.allclose.html): "Returns True if two arrays are element-wise equal within a tolerance." Used to distinguish a numerical reconstruction check from exact equality.
- OpenStax, [Calculus Volume 3, 4.7 Maxima/Minima Problems](https://openstax.org/books/calculus-volume-3/pages/4-7-maxima-minima-problems): "the test is inconclusive" when the second-derivative discriminant is zero. Supports the two-variable Hessian preview; lesson 047 supplies the general theory. The gradient-descent convergence condition above is derived in this lesson by the coordinate recurrence.

The earlier layer's source list follows.

- NumPy, `numpy.linalg.svd`: <https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html>. Supports: `full_matrices` defaults to `True`, giving shapes `(..., M, M)` and `(..., N, N)`, otherwise `(..., M, K)` and `(..., K, N)` with `K = min(M, N)`; the singular values are "sorted in descending order"; "The rows of vh are the eigenvectors of A^H A and the columns of u are the eigenvectors of A A^H"; `LinAlgError` "If SVD computation does not converge."
- NumPy, `numpy.linalg.eigh`: <https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigh.html>. Supports: "eigenvalues in ascending order"; "The column eigenvectors[:, i] is the normalized eigenvector"; `UPLO` defaults to `'L'`, so only the lower triangle is read.
- NumPy, `numpy.linalg.pinv`: <https://numpy.org/doc/stable/reference/generated/numpy.linalg.pinv.html>. Supports: "Compute the (Moore-Penrose) pseudo-inverse of a matrix", calculated "using its singular-value decomposition (SVD) and including all large singular values", with a cutoff argument for small singular values.
- NumPy, `numpy.linalg.lstsq`: <https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html>. Supports: with several minimizing solutions, "the one with the smallest 2-norm" is returned.
- NumPy, `numpy.linalg.matrix_rank`: <https://numpy.org/doc/stable/reference/generated/numpy.linalg.matrix_rank.html>. Supports: the rank is "the number of singular values of the array that are greater than tol", with default tolerance `S.max() * max(M, N) * eps`.
- Python, `fractions`: <https://docs.python.org/3.13/library/fractions.html>. Supports: `Fraction` is exact rational arithmetic.
- Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang and Weizhu Chen, "LoRA: Low-Rank Adaptation of Large Language Models", arXiv:2106.09685, submitted 17 June 2021: <https://arxiv.org/abs/2106.09685>. Supports: the abstract's description that LoRA "injects trainable rank decomposition matrices into each layer of the Transformer architecture". Only the abstract page was opened.
- This repository, opened for the pointers above: `tutorial/17_linear_algebra_deeper.md` (sections 17.5 to 17.9), `tutorial/20_inside_a_trained_transformer.md` (section 20.7), `code/11_linear_algebra_lora.py`, `code/13_interpretability.py`, `code/test_lora.py`.

**Secondary sources to expand with**

- Gilbert Strang, MIT OpenCourseWare 18.06SC *Linear Algebra* (Fall 2011), Unit III "Positive Definite Matrices and Applications": <https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/pages/positive-definite-matrices-and-applications/>. The unit page lists the sessions "Symmetric Matrices and Positive Definiteness", "Positive Definite Matrices and Minima", "Singular Value Decomposition" and "Left and Right Inverses; Pseudoinverse": lectures on each topic of this lesson.
- Wikipedia, "Singular value decomposition": <https://en.wikipedia.org/wiki/Singular_value_decomposition>. Its geometric section is headed "Rotation/reflection, coordinate scaling, rotation/reflection"; orthogonal factors can include reflections. It also describes compact and thin forms and SVD nonuniqueness. Reopened for this repair, access date recorded as 2026-12-08.
- Wikipedia, "Low-rank approximation": <https://en.wikipedia.org/wiki/Low-rank_approximation>. Gives the name "Eckart–Young–Mirsky theorem", the history ("originally solved by Erhard Schmidt", "later rediscovered by C. Eckart and G. Young"), and the uniqueness condition "The minimizer D^∗ is unique if and only if σk > σk+1".
- Wikipedia, "Moore–Penrose inverse": <https://en.wikipedia.org/wiki/Moore%E2%80%93Penrose_inverse>. History ("independently described by E. H. Moore in 1920", Arne Bjerhammar in 1951, Roger Penrose in 1955), the computation from the SVD by "taking the reciprocal of each non-zero element on the diagonal", and the practical rule that "only elements larger than some small tolerance are taken to be nonzero".
- Marc Peter Deisenroth, A. Aldo Faisal and Cheng Soon Ong, *Mathematics for Machine Learning* (Cambridge University Press, 2020), book page <https://mml-book.github.io/>. Its chapter 4 is titled "Matrix Decompositions". Only the book's landing page with the chapter list was opened; see below.

**Unverified**

- The estimate `√m + √n` for the largest singular value of an `m`-by-`n` matrix of independent standard normal entries, used as a guide in the investigation. No source was opened; the experiment's own number (6.63 for 20-by-15) is what the lesson relies on.
- Section and theorem numbers inside *Mathematics for Machine Learning*: the PDF was too large for the fetch tool, so no page inside the book is cited.
- Lloyd N. Trefethen and David Bau, *Numerical Linear Algebra* (SIAM, 1997), the usual reference for the SVD and its computation: the publisher's page returned HTTP 403, so nothing is quoted from it.
- The original paper of Eckart and Young (1936) was not opened; the attribution rests on the Wikipedia article above.
