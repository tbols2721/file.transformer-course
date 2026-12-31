# 078 QR eigenvalue iteration: convergence, deflation and limits

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each numbered section is followed by a "Step by step" part that slows it down: how to say each formula, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it.

## Prerequisites

[075 complex geometry, normal spectra and eigenpair residuals](075_complex_inner_products_normal_spectra_and_eigenpair_residuals.md) supplies unitary coordinates, orthogonal projectors, the normal spectral theorem and the direction of the normal residual bound. [077 complex QR and Schur existence](077_complex_householder_qr_and_schur_factorization.md) supplies full QR, complex Householder transformations and the distinction between a Schur vector and an eigenvector. Read its full factorization proofs, worked solutions and textbook explorations. [076 power and inverse iteration](076_power_inverse_and_rayleigh_quotient_iteration.md) supplies spectral filtering, phase-independent convergence and shift limitations. Read its exact proofs and compare the bounded analytic explorations with the shift arguments here. These chapters connect exact geometry to bounded explorations; they do not supply a general numerical eigensolver.

[065 determinants](065_determinants_from_multilinearity.md) and [066 complex roots and eigenvalue existence](066_complex_roots_factorization_and_eigenvalues.md) supply the characteristic polynomial and existence of a complex eigenvector. [067 numerical orthogonality and QR](067_numerical_orthogonality_householder_qr_and_least_squares.md), [063 floating-point rounding](../07_scientific_python/063_floating_point_rounding_and_error.md) and [064 numerical contracts](../07_scientific_python/064_numpy_dtypes_ownership_and_numerical_contracts.md) supply the distinction between exact transformations and stored diagnostics.

The destination is an exact iteration theorem with explicit hypotheses, followed by exact structural and perturbation results that explain computed stopping policies. No general numerical eigensolver, browser QR engine or project study is delivered by this source. A future implementation needs its own arithmetic, convergence, failure and provenance contract.

## Learning goals

- Reconstruct the original matrix with the accumulated unitary basis, and distinguish exact similarity from a convergence claim.
- State normality, strict nonzero modulus gaps and every leading overlap condition before using the flag convergence theorem. Read its graph, projector and matrix-entry bounds without asserting convergence of raw column phases.
- Explain why the adjacent-reflector QR policy preserves Hessenberg form, including singular input, and why an arbitrary singular completion need not.
- Separate exact block deflation from a nonzero perturbation. Name its norm, its structural constraints and the direction allowed by a normal spectral bound.
- Compare fixed shifted QR with inverse filtering, retain the nearest-block-root tie and zero branches, and distinguish a declared stored stopping rule from a proved eigenvalue error.

## Mental model

A Schur existence proof starts with an eigenvector whose existence we know but whose coordinates we have not computed. QR iteration takes a different route: repeatedly factor the current matrix, then reverse the two factors. The reversal is a change of basis, so the eigenvalues stay fixed while the visible entries move.

The basis changes accumulate. Their leading subspaces behave like simultaneous power iterations. Under a normal spectral decomposition, strict modulus gaps and an overlap condition, these nested subspaces approach the eigenvector flags. We will prove the implication all the way from powers to projectors to matrix entries. The theorem does not cover every matrix. Equal moduli, missing overlap and arbitrary completions of singular factors supply explicit limits.

Deflation means splitting off a block after a coupling vanishes, or deliberately replacing a small coupling by zero. Exact zero is an invariant-subspace statement. A nonzero replacement is a perturbation, with a computable size. Small perturbation size alone does not give small eigenvalue movement for a nonnormal matrix.

## Speaking the language

Indices for matrix coordinates start at 1; iteration indices start at 0.

| Notation | Spoken reading | Meaning |
| --- | --- | --- |
| A_k | “A sub k” | Square matrix at iteration k, with A_0=A |
| Q_k, R_k | “Q sub k”, “R sub k” | Full unitary and upper triangular factors of A_k, or of a declared shifted matrix |
| U_k | “U sub k” | Accumulated basis, with U_0=I |
| Q* | “Q adjoint” | Conjugate transpose, not just transpose |
| sigma_k | “sigma sub k” | Scalar shift selected at step k |
| p_k(t) | “p sub k of t” | Product of k scalar linear factors t−sigma_l |
| E_j | “E sub j” | n-by-j matrix [e_1,...,e_j] of coordinate columns |
| V, D | “V”, “D” | Unitary eigenvector basis and diagonal eigenvalue matrix of a normal A |
| C_j, F_j | “C sub j”, “F sub j” | Top j rows and remaining rows of V*E_j |
| Z_{k,j} | “Z sub k comma j” | Graph from the target first j coordinates to the remaining coordinates |
| P_{k,j}, P_j | “P sub k comma j”, “P sub j” | Orthogonal projectors onto the current and target leading j-dimensional subspaces |
| r_j, K_j | “r sub j”, “K sub j” | Modulus ratio and overlap constant in a flag bound |
| L_{k,j} | “L sub k comma j” | Rank-one projector onto the jth accumulated column |
| delta_{k,j}, epsilon_{k,j} | “delta sub k comma j”, “epsilon sub k comma j” | Upper bounds for flag and line-projector errors |
| D_j | “capital D sub j” | Maximum distance from lambda_j to an eigenvalue, a spectral separation scale, not a matrix block |
| H | “H” | An upper Hessenberg matrix: h_ij=0 for i>j+1 |
| eta | “eta” | A subdiagonal coupling to be removed; it may be complex |
| \|\|M\|\|₂, \|\|M\|\|F | “operator two norm”, “Frobenius norm” | Largest length amplification, and square root of the sum of squared entry moduli |
| span(B) | “column span of B” | Set of complex linear combinations of B's columns |
| dist(z,spec(A)) | “distance of z to the spectrum of A” | Minimum modulus of z−lambda over eigenvalues of A |

All projectors in this chapter are orthogonal projectors with respect to the conjugated complex inner product. A **flag** is a nested sequence of subspaces: the first line lies in the first plane, and so on. A graph of a matrix Z is the subspace of vectors (a,Za), where a ranges over its top-coordinate space. Neither a graph nor a flag is a plotted scalar time series.

## 1. Reversing QR is unitary similarity

Let A∈C^{n×n}. First suppose n≥1. At step k choose an exact full factorization

`A_k=Q_k R_k`, with `Q_k*Q_k=Q_k Q_k*=I` and R_k upper triangular.

Define

`A_{k+1}=R_k Q_k`.

Since R_k=Q_k*A_k,

`A_{k+1}=Q_k* A_k Q_k`.

No inverse of A_k or R_k was used. Rank deficiency does not invalidate this identity. Define the accumulated basis in the order

`U_0=I`, and `U_{k+1}=U_k Q_k`.

Each U_k is unitary. Induction gives

`A_k=U_k* A U_k`, equivalently `A=U_k A_k U_k*`.

The initial case is A_0=A. For the induction step insert the preceding expression into Q_k*A_k Q_k and group U_k Q_k. Multiplying the latest Q_k alone loses the earlier basis changes.

The characteristic polynomial is unchanged:

`det(tI−Q* A Q)=det(Q*(tI−A)Q)=det(Q*)det(tI−A)det(Q)=det(tI−A)`.

Here det(Q*)det(Q)=det(Q*Q)=1. Thus eigenvalues, including algebraic multiplicities, are preserved in exact arithmetic. Trace is also preserved: for conformable square products,

`trace(XY)=Σ_i Σ_j x_ij y_ji=Σ_j Σ_i y_ji x_ij=trace(YX)`.

Taking X=Q* A and Y=Q gives trace(Q* A Q)=trace(A). Determinant is preserved by the same multiplicativity argument. These exact invariants do not say that individual entries, or the latest QR diagonal, are eigenvalues.

For n=0, the empty matrix has empty factors and empty spectrum; its characteristic polynomial and determinant use the accepted empty convention 1 and its trace is 0. There are no transformations to perform. We will state nonempty convergence hypotheses only when their indices exist.

### Shifted reversal needs its shift restored

Choose a complex scalar sigma_k and factor

`A_k−sigma_k I=Q_k R_k`.

The correct step is

`A_{k+1}=R_k Q_k+sigma_k I=Q_k* A_k Q_k`.

This remains valid even if the shifted matrix is singular. Omitting the restoration gives a matrix similar to A_k−sigma_k I, whose eigenvalues are shifted by −sigma_k. A shift may be selected from the current entries; once selected it is a scalar constant for this exact step. The identity proves similarity, not convergence of an adaptive policy.

### Step by step: one QR step, and why it is a similarity

This part does one complete step of the iteration by hand on the smallest useful matrix, then asks why the eigenvalues cannot change, then repeats the step in Python. Every matrix here is real. For a real matrix `Q`, the adjoint `Q*` (conjugate transpose) is the transpose `Q^T`, because conjugating a real number does nothing. So read `Q*` as `Q^T` in this part.

Three words first, each used all through the lesson.

- A **QR factorization** of a square matrix `A` writes it as a product `A = Q R`. `Q` has orthonormal columns (each column has length 1, and different columns have dot product 0), so `Q^T Q = I`. `R` is **upper triangular**: every entry below its diagonal is zero. [Lesson 027](../03_linear_algebra/027_orthogonality_least_squares_and_qr.md) built `Q` and `R` by the Gram–Schmidt process, and [lesson 067](067_numerical_orthogonality_householder_qr_and_least_squares.md) built them with reflectors.
- Two square matrices `A` and `B` are **similar** when `B = S^{-1} A S` for some invertible `S`. It is the same linear map written in a different basis. When `S` is orthogonal (real) or unitary (complex), `S^{-1} = S*`, and the similarity is called a **unitary similarity**.
- One **QR step** takes `A`, factors it as `Q R`, and returns the product in the other order, `R Q`.

#### Idea 1: factor, then multiply in the other order

**Say it aloud.** Read `A_k = Q_k R_k` as "A sub k equals Q sub k times R sub k". By meaning: "the matrix at step k, split into an orthonormal part and an upper triangular part". Read `A_{k+1} = R_k Q_k` as "A sub k plus one equals R sub k times Q sub k". By meaning: "the next matrix is the same two factors multiplied in the opposite order". Do not say "A sub k plus one equals A sub k": matrix multiplication does not commute, so `R Q` and `Q R` are different matrices in general.

**How to think about it.** Ask these questions in order.

1. *What kind of object is each symbol?* `A_k`, `Q_k`, `R_k` are square matrices of the same size. `k` is a counter of steps, starting at 0. It is not a power and not a matrix index.
2. *What is fixed and what varies?* The starting matrix `A_0 = A` is fixed. Each step makes new factors and a new matrix.
3. *What does a step cost?* One factorization and one matrix product.
4. *What would break it?* Nothing breaks the step itself: every square matrix has a QR factorization, even a singular one (lesson 077).
5. *What is the smallest example?* A 2-by-2 symmetric matrix. Take `A = [[2, 1], [1, 2]]`, the matrix of the lesson's section 4.
6. *What is it not saying?* It does not say the new matrix is closer to anything. That is a separate claim with its own conditions (section 3).

**By hand, every step.** Factor `A = [[2, 1], [1, 2]]` by Gram–Schmidt, then reverse the factors. The columns of `A` are `a_1 = (2, 1)` and `a_2 = (1, 2)`.

1. Squared length of the first column: `2·2 + 1·1 = 5`. (Dot product of `a_1` with itself.)
2. Length of the first column: `sqrt(5)`. This is `r_11`. (Square root of step 1.)
3. First column of `Q`: `q_1 = a_1 / sqrt(5) = (2/sqrt(5), 1/sqrt(5))`. (Divide a vector by its length to get length 1.)
4. Component of `a_2` along `q_1`: `r_12 = q_1 · a_2 = (2·1 + 1·2)/sqrt(5) = 4/sqrt(5)`. (Dot product.)
5. That component as a vector: `r_12 q_1 = (4/sqrt(5))·(2/sqrt(5), 1/sqrt(5)) = (8/5, 4/5)`. (Scalar times vector; `sqrt(5)·sqrt(5) = 5`.)
6. Remove it from `a_2`: `w = (1, 2) − (8/5, 4/5) = (−3/5, 6/5)`. (Subtract entry by entry.)
7. Squared length of `w`: `9/25 + 36/25 = 45/25 = 9/5`. (Dot product of `w` with itself.)
8. Length of `w`: `sqrt(9/5) = 3/sqrt(5)`. This is `r_22`. (Square root.)
9. Second column of `Q`: `q_2 = w / (3/sqrt(5)) = (−3/5, 6/5)·(sqrt(5)/3) = (−1/sqrt(5), 2/sqrt(5))`. (Divide by the length; `sqrt(5)/5 = 1/sqrt(5)`.)
10. Collect the factors, with the common `1/sqrt(5)` pulled out in front:

    `Q = (1/sqrt(5)) [[2, −1], [1, 2]]`, and `R = (1/sqrt(5)) [[5, 4], [0, 3]]`.

    (`r_11 = sqrt(5) = 5/sqrt(5)`, `r_12 = 4/sqrt(5)`, `r_22 = 3/sqrt(5)`, and the entry below the diagonal of `R` is 0.)
11. Check the factorization. The two factors `1/sqrt(5)` multiply to `1/5`:

    `Q R = (1/5) [[2·5 + (−1)·0, 2·4 + (−1)·3], [1·5 + 2·0, 1·4 + 2·3]] = (1/5) [[10, 5], [5, 10]] = [[2, 1], [1, 2]]`. (Row times column, four times.)
12. Now the other order:

    `R Q = (1/5) [[5·2 + 4·1, 5·(−1) + 4·2], [0·2 + 3·1, 0·(−1) + 3·2]] = (1/5) [[14, 3], [3, 6]]`.

    So `A_1 = [[14/5, 3/5], [3/5, 6/5]]`. This is the row `k = 1` of the lesson's table in section 4.

Check by a different route. The lesson says `R Q = Q^T A Q`. Compute the right side without using `R`:

1. `A Q = (1/sqrt(5)) [[2·2 + 1·1, 2·(−1) + 1·2], [1·2 + 2·1, 1·(−1) + 2·2]] = (1/sqrt(5)) [[5, 0], [4, 3]]`.
2. `Q^T (A Q) = (1/5) [[2·5 + 1·4, 2·0 + 1·3], [(−1)·5 + 2·4, (−1)·0 + 2·3]] = (1/5) [[14, 3], [3, 6]]`.

The two routes agree.

#### Idea 2: the eigenvalues did not change, and why

**Say it aloud.** Read `A_{k+1} = Q_k* A_k Q_k` as "A sub k plus one equals Q sub k adjoint, times A sub k, times Q sub k". By meaning: "the next matrix is the old matrix seen in the basis whose vectors are the columns of Q". Read `det(tI − Q* A Q) = det(tI − A)` as "the determinant of t times the identity minus Q adjoint A Q equals the determinant of t I minus A". By meaning: "the two matrices have the same characteristic polynomial, so the same eigenvalues with the same multiplicities".

**How to think about it.** There are three separate reasons to believe the eigenvalues are unchanged, from weakest to strongest. Keep them apart.

1. *Two numbers agree.* The **trace** (sum of the diagonal entries) and the determinant are unchanged. For a 2-by-2 matrix these two numbers fix the characteristic polynomial `t² − (trace) t + (determinant)`, so they fix both eigenvalues. For larger matrices they do not.
2. *The algebra.* `R = Q^T A` because `Q^T Q = I`. So `R Q = Q^T A Q`. That is a similarity with `S = Q`, and similar matrices have the same characteristic polynomial.
3. *The eigenvectors, directly.* If `A v = λ v`, put `y = Q^T v`. Then `A_1 y = Q^T A Q Q^T v = Q^T A v = λ Q^T v = λ y`. (The middle step uses `Q Q^T = I`.) So `y` is an eigenvector of `A_1` for the same `λ`. The eigenvalue is the same; the eigenvector has new coordinates.

What it is not saying: the diagonal entries of `A_1` are not the eigenvalues. Only their sum is tied to the eigenvalues.

**By hand, every step.** Check all three reasons with numbers.

1. Trace of `A`: `2 + 2 = 4`. Trace of `A_1`: `14/5 + 6/5 = 20/5 = 4`. Equal.
2. Determinant of `A`: `2·2 − 1·1 = 3`. Determinant of `A_1`: `(14/5)(6/5) − (3/5)(3/5) = 84/25 − 9/25 = 75/25 = 3`. Equal.
3. Characteristic polynomial of both: `t² − 4t + 3 = (t − 3)(t − 1)`. Eigenvalues 3 and 1.
4. An eigenvector of `A` for 3 is `v = (1, 1)`: `A v = (2 + 1, 1 + 2) = (3, 3) = 3 v`.
5. Its new coordinates: `Q^T v = (1/sqrt(5)) (2·1 + 1·1, (−1)·1 + 2·1) = (1/sqrt(5)) (3, 1)`. Drop the scalar; use `y = (3, 1)`.
6. Apply `A_1`: `A_1 y = (1/5)(14·3 + 3·1, 3·3 + 6·1) = (1/5)(45, 15) = (9, 3) = 3·(3, 1)`. So `A_1 y = 3 y`.

The diagonal of `A_1` is `(14/5, 6/5) = (2.8, 1.2)`. It is not `(3, 1)`. It is closer to `(3, 1)` than the diagonal `(2, 2)` of `A` was, and section 3 explains why.

**In Python, line by line.** The snippet below repeats the hand calculation in exact arithmetic. It is plain Python: lists of `fractions.Fraction` values, no NumPy. The square root never appears, because the two factors `1/sqrt(5)` always meet and multiply to `1/5`.

<!-- run:078-01 -->
```python
from fractions import Fraction

# A = Q R with Q = Qn / sqrt(5) and R = Rn / sqrt(5). Qn and Rn hold whole numbers.
A = [[Fraction(2), Fraction(1)], [Fraction(1), Fraction(2)]]
Qn = [[Fraction(2), Fraction(-1)], [Fraction(1), Fraction(2)]]
Rn = [[Fraction(5), Fraction(4)], [Fraction(0), Fraction(3)]]


def matmul(X, Y):
    return [[sum(X[i][l] * Y[l][j] for l in range(2)) for j in range(2)] for i in range(2)]


def show(name, M):
    print(name, "=", [[str(x) for x in row] for row in M])


QR = [[x / 5 for x in row] for row in matmul(Qn, Rn)]      # (Qn/sqrt5)(Rn/sqrt5) = Qn Rn / 5
show("Q R", QR)
QtQ = [[x / 5 for x in row] for row in matmul([[Qn[j][i] for j in range(2)] for i in range(2)], Qn)]
show("Q^T Q", QtQ)
A1 = [[x / 5 for x in row] for row in matmul(Rn, Qn)]      # the other order
show("R Q", A1)

for name, M in [("A ", A), ("A1", A1)]:
    trace = M[0][0] + M[1][1]
    det = M[0][0] * M[1][1] - M[0][1] * M[1][0]
    print(name, "trace", trace, " determinant", det, " characteristic polynomial: t^2 -", trace, "t +", det)
```
<!-- out:078-01 -->
```text
Q R = [['2', '1'], ['1', '2']]
Q^T Q = [['1', '0'], ['0', '1']]
R Q = [['14/5', '3/5'], ['3/5', '6/5']]
A  trace 4  determinant 3  characteristic polynomial: t^2 - 4 t + 3
A1 trace 4  determinant 3  characteristic polynomial: t^2 - 4 t + 3
```

- `from fractions import Fraction` loads exact rational numbers. Say: "from fractions import Fraction".
- `A`, `Qn`, `Rn` are lists of two rows. `Qn` holds the whole-number part of `Q`, so `Q = Qn / sqrt(5)`; the same for `Rn`.
- `matmul(X, Y)` builds the 2-by-2 product. For each row `i` and column `j` it adds `X[i][l] * Y[l][j]` over `l = 0, 1`. Say: "entry i j is row i of X dotted with column j of Y".
- `show` prints a matrix with each `Fraction` turned into text such as `14/5`.
- `QR = [[x / 5 for x in row] for row in matmul(Qn, Rn)]` multiplies the whole-number parts and divides every entry by 5. After it, `QR` holds `[[2, 1], [1, 2]]`: the factorization is right.
- The `QtQ` line builds the transpose of `Qn` with `Qn[j][i]`, multiplies, and divides by 5. The result is the identity, so the columns of `Q` are orthonormal.
- `A1 = ... matmul(Rn, Qn)` is the reversed product. It holds `[[14/5, 3/5], [3/5, 6/5]]`.
- The loop prints trace and determinant for `A` and `A1`. Both lines show 4 and 3.

**Picture.** Look first at the orange boxes, left to right. They hold the off-diagonal entry after 0, 1, 2 and 3 steps: `1`, `3/5`, `9/41`, `27/365`. It shrinks. Then look at the blue boxes: the diagonal moves from `(2, 2)` toward `(3, 1)`. Then read the line above each grid: the trace is 4 and the determinant is 3 in all four. Conclude: a QR step moves the entries and leaves the eigenvalues alone, and in this example the entries move toward a diagonal matrix that shows the eigenvalues.

![Four 2-by-2 grids showing the matrices A_0 to A_3 as exact fractions, with trace 4 and determinant 3 written above each](../../figures/078_matrix_sequence.png)

**Moving picture.** [Reverse QR factors and watch the coupling](../../viz/pages/078_qr_iteration.html) Follow A = [[2, 1], [1, 2]] from QR to RQ while the diagonal approaches (3, 1). Compare the below-diagonal magnitude with the swap matrix’s stalled run and with the lesson’s fixed shift 0.9. Open the file in a browser (double-click it; it needs no server and no internet). It has 7 steps with a line to say aloud at each, a step slider, a matrix choice and a fixed-shift switch, 2 questions to answer before you look, and a Python program that prints the same numbers. First multiply the lesson’s RQ by hand and obtain the below-diagonal entry 3/5.

**Common mistake.** Multiplying the factors back in the same order. `Q @ R` rebuilds the matrix that was factored, so a loop that does this never changes anything. It produces no error message. The way to notice it is to print the matrix after a few rounds.

<!-- run:078-15 -->
```python
import numpy as np

A = np.array([[2.0, 1.0], [1.0, 2.0]])

wrong = A.copy()
right = A.copy()
for k in range(10):
    Q, R = np.linalg.qr(wrong)
    wrong = Q @ R                  # the same order: this rebuilds the matrix that was factored
    Q, R = np.linalg.qr(right)
    right = R @ Q                  # the other order: this is the QR step

print("ten rounds of Q @ R:", wrong.round(6).tolist())
print("ten rounds of R @ Q:", right.round(6).tolist())
```
<!-- out:078-15 -->
```text
ten rounds of Q @ R: [[2.0, 1.0], [1.0, 2.0]]
ten rounds of R @ Q: [[3.0, 3.4e-05], [3.4e-05, 1.0]]
```

The first line is the starting matrix again. The second line has moved almost all the way to `diag(3, 1)`. The repair is one character order: `R @ Q`. (`@` is Python's matrix product for NumPy arrays; say "R at Q" or "R matmul Q".)

#### Idea 3: a shifted step, and putting the shift back

**Say it aloud.** Read `A_k − sigma_k I = Q_k R_k` as "A sub k minus sigma sub k times the identity equals Q sub k R sub k". By meaning: "subtract the same number sigma from every diagonal entry, then factor". Read `A_{k+1} = R_k Q_k + sigma_k I` as "the next matrix is R Q plus sigma times the identity". By meaning: "reverse the factors, then add sigma back to every diagonal entry".

**How to think about it.** A **shift** is one number `sigma` subtracted from the diagonal before factoring. Why would the eigenvalues survive? Subtracting `sigma I` moves every eigenvalue by `−sigma` (if `A v = λ v` then `(A − sigma I) v = (λ − sigma) v`). The reversed product is similar to the shifted matrix, so it has the moved eigenvalues. Adding `sigma I` moves them back. The algebra, one operation per line:

1. `R = Q^T (A − sigma I)`. (Multiply `A − sigma I = Q R` on the left by `Q^T`; `Q^T Q = I`.)
2. `R Q = Q^T (A − sigma I) Q`. (Multiply on the right by `Q`.)
3. `R Q = Q^T A Q − sigma Q^T Q`. (Distributive law.)
4. `R Q = Q^T A Q − sigma I`. (`Q^T Q = I`.)
5. `R Q + sigma I = Q^T A Q`. (Add `sigma I` to both sides.)

No inverse of `A − sigma I` was used, so the result holds even when `sigma` is an eigenvalue and the shifted matrix is singular.

**In Python, line by line.** This snippet uses NumPy. `np.linalg.qr` returns the two factors of a matrix. The shift is `0.9`.

<!-- run:078-02 -->
```python
import numpy as np

A = np.array([[2.0, 1.0], [1.0, 2.0]])
sigma = 0.9
I = np.eye(2)

Q, R = np.linalg.qr(A - sigma * I)
print("Q =", Q.round(6).tolist())
print("R =", R.round(6).tolist())
print("diagonal of R:", np.diag(R).round(6).tolist())

restored = R @ Q + sigma * I
forgotten = R @ Q

print("with the shift added back:", restored.round(6).tolist())
print("  eigenvalues:", np.linalg.eigvalsh(restored).round(6).tolist())
print("without adding it back:   ", forgotten.round(6).tolist())
print("  eigenvalues:", np.linalg.eigvalsh(forgotten).round(6).tolist())
print("eigenvalues of A:", np.linalg.eigvalsh(A).round(6).tolist())
print("largest entry of |Q^T A Q - restored|:", float(np.abs(Q.T @ A @ Q - restored).max()) < 1e-14)
```
<!-- out:078-02 -->
```text
Q = [[-0.73994, -0.672673], [-0.672673, 0.73994]]
R = [[-1.486607, -1.47988], [0.0, 0.141261]]
diagonal of R: [-1.486607, 0.141261]
with the shift added back: [[2.995475, -0.095023], [-0.095023, 1.004525]]
  eigenvalues: [1.0, 3.0]
without adding it back:    [[2.095475, -0.095023], [-0.095023, 0.104525]]
  eigenvalues: [0.1, 2.1]
eigenvalues of A: [1.0, 3.0]
largest entry of |Q^T A Q - restored|: True
```

- `np.array([[2.0, 1.0], [1.0, 2.0]])` makes a 2-by-2 array of floats (`float64`, the 64-bit binary numbers of lesson 063).
- `I = np.eye(2)` is the 2-by-2 identity.
- `np.linalg.eigvalsh(M)` computes the eigenvalues of a real symmetric or complex Hermitian matrix, in ascending order, without eigenvectors (source 6). Say: "compute the symmetric matrix's eigenvalues". Here `A` is real symmetric, and an exact orthogonal QR similarity preserves symmetry; subtracting a real shift does too. That is why this routine fits the three matrices in this example. Floating-point products may lose exact symmetry: by default the routine reads the lower triangle and treats the upper triangle as its mirror. It does not check symmetry; section 7 shows why that matters.
- `Q, R = np.linalg.qr(A - sigma * I)` factors the shifted matrix. Say: "Q and R get the QR factors of A minus sigma I".
- The printed diagonal of `R` starts with a negative number. NumPy's routine does not promise a positive diagonal for `R`; its documentation says only that it computes the factorization. The lesson's convention (positive diagonal) differs from NumPy's result by the sign of a column of `Q` and the matching row of `R`. Both are valid factorizations, and both give a matrix similar to `A`.
- `restored = R @ Q + sigma * I` is the correct shifted step. Its eigenvalues print as 1 and 3.
- `forgotten = R @ Q` omits the last term. Its eigenvalues print as 0.1 and 2.1: each is an eigenvalue of `A` minus 0.9. This is the second **common mistake** of this section, and its symptom is eigenvalues that are all off by the same amount.
- The last line compares `Q.T @ A @ Q` with `restored` entry by entry and prints `True` when the largest difference is below `1e-14`.

**Why a researcher cares.** Library eigenvalue routines are built from exactly these similarity steps. `np.linalg.eigvals` calls the LAPACK routine `_geev` (NumPy documentation), and LAPACK's guide describes its method: reduce the matrix to upper Hessenberg form, then reduce that to Schur form with the routine `xHSEQR`, whose source describes a "multishift QR iteration" with a "deflation window". Section 17.5 of the main tutorial, [chapter 17](../../../tutorial/17_linear_algebra_deeper.md), finds the eigenvalues 3 and 1 of this same matrix `[[2, 1], [1, 2]]` with `np.linalg.eigh` ([code/11_linear_algebra_lora.py](../../../code/11_linear_algebra_lora.py), line 204). When a result from such a routine looks wrong, the first two questions come from this section: is the matrix I passed the one I meant (similarity preserves the eigenvalues of what was passed, not of what was intended), and am I reading an invariant (eigenvalues, trace, determinant) or a basis-dependent quantity (entries, eigenvector signs)?

## 2. Accumulated QR factors and simultaneous powers

The equation A_k=U_k*A U_k and the factorization A_k=Q_k R_k imply

`A U_k=U_k A_k=U_{k+1} R_k`.

Repeated substitution yields

`A^k=U_k S_k`, where `S_0=I` and `S_k=R_{k−1} R_{k−2} ... R_0`.

For example A²=A U_1 R_0=U_2 R_1 R_0. The order of the triangular factors is the reverse of their time labels. Their product is upper triangular.

In a shifted sequence,

`(A−sigma_k I)U_k=U_{k+1} R_k`.

Since all factors A−sigma_l I are polynomials in the same A, they commute. Consequently

`p_k(A)=U_k S_k`, with `p_k(t)=∏_{l=0}^{k−1}(t−sigma_l)`.

This formula uses the actual selected scalar shifts. It does not require that they were prescribed independently of A. The empty product for k=0 is 1.

Now inspect the first j columns. An upper triangular S_k has

`S_k E_j=[S_k(1:j,1:j); 0]`.

If that leading j-by-j block is invertible, its columns span the first j coordinate space, so

`span(A^k E_j)=span(U_k E_j)`

in the unshifted case, and likewise with p_k(A) in the shifted case. A sufficient condition for every j is invertibility of every triangular factor. Invertible A makes each unshifted A_k and R_k invertible. Nonsingularity of every A−sigma_l I suffices for the shifted sequence. Some particular leading spans may agree under weaker conditions, but the general implication requires the invertible leading block.

If A=diag(0,1), k≥1 and j=1, then A^k e_1=0. Its span has dimension 0, while U_k e_1 is a unit column and spans a line. The similarity identity still holds; the simultaneous-power span assertion fails. Keep these two assertions separate.

### Step by step: the accumulated basis and why QR iteration is power iteration in disguise

This part explains the one idea that makes the whole method understandable: after `k` steps, `A^k = U_k S_k`, where `U_k` is the product of all the `Q` factors. If `A` is invertible, the columns of `U_k` form an orthonormal basis for the column space of `A^k`. For a leading `j`-column span, the corresponding leading block of `S_k` must be invertible. [Lesson 076](076_power_inverse_and_rayleigh_quotient_iteration.md) showed that multiplying a vector by `A` again and again turns it toward the eigenvector whose eigenvalue has the largest modulus. QR iteration does that to every column at once and keeps the columns orthonormal.

#### Idea 1: the accumulated basis U_k

**Say it aloud.** Read `U_{k+1} = U_k Q_k` as "U sub k plus one equals U sub k times Q sub k". By meaning: "the total change of basis so far, extended by the newest one on the right". Read `A_k = U_k* A U_k` as "A sub k equals U sub k adjoint times A times U sub k". By meaning: "the current matrix is the original matrix written in the basis made of the columns of U sub k".

**How to think about it.**

1. *What kind of object is `U_k`?* A square matrix with orthonormal columns: a product of orthogonal (or unitary) matrices is orthogonal (or unitary), because `(U Q)* (U Q) = Q* U* U Q = Q* Q = I`. Here `*` is the conjugate transpose; it becomes `T` for the real matrices in the calculations below. For example, the scalar matrix `[i]` has `U* U = 1` but `U^T U = −1`.
2. *Why multiply on the right?* Step 0 gives `A_1 = Q_0^T A Q_0`. Step 1 gives `A_2 = Q_1^T A_1 Q_1 = Q_1^T Q_0^T A Q_0 Q_1 = (Q_0 Q_1)^T A (Q_0 Q_1)`. The oldest factor stays nearest to `A`, so each new factor goes on the outside, which is the right end of `U`.
3. *What would break it?* Using only the newest `Q_k`. That relates `A_{k+1}` to `A_k`, one step back, not to the original `A`. Section 4 measures the size of that error.
4. *What is it not saying?* It does not say `U_k` approaches a limit. Section 5 shows a case where `A_k` is constant and `U_k` keeps turning.

#### Idea 2: A^k = U_k S_k

**Say it aloud.** Read `A^k = U_k S_k` as "A to the power k equals U sub k times S sub k". By meaning: "U sub k and S sub k are a QR factorization of the k-th power of A". Read `S_k = R_{k−1} R_{k−2} ... R_0` as "S sub k is the product of the R factors with the newest on the left and R sub zero on the right". Do not read the product in time order; the order is reversed.

**How to think about it.** The derivation has one key line, `A U_k = U_{k+1} R_k`. Its steps:

1. `A_k = U_k^T A U_k`. (Idea 1.)
2. `U_k A_k = A U_k`. (Multiply both sides on the left by `U_k`; `U_k U_k^T = I`.)
3. `A U_k = U_k Q_k R_k`. (Replace `A_k` by its factorization `Q_k R_k`.)
4. `A U_k = U_{k+1} R_k`. (Definition `U_{k+1} = U_k Q_k`.)

Now use it repeatedly, starting from `U_0 = I`:

- `A = A U_0 = U_1 R_0`.
- `A² = A (U_1 R_0) = (A U_1) R_0 = U_2 R_1 R_0`.
- `A³ = A (U_2 R_1 R_0) = (A U_2) R_1 R_0 = U_3 R_2 R_1 R_0`.

Each new `R` appears on the left of the older ones. A product of upper triangular matrices is upper triangular, so `S_k` is upper triangular and `A^k = U_k S_k` is a QR factorization of `A^k`.

In the notation `S_k(1:j,1:j)` above, the mathematical indices include `1, ..., j` in both directions. The Python slice for that block is `S[:j, :j]`: Python starts at 0 and excludes the endpoint.

Why does that matter? Look at the first column. `S_k` is upper triangular, so its first column is `(s_11, 0, ..., 0)`. Then the first column of `A^k` is `s_11` times the first column of `U_k`. If `s_11` is not zero, the first column of `U_k` is `A^k e_1` scaled to length 1. That is the power iteration of lesson 076 started from `e_1 = (1, 0, ..., 0)`. In the same way, when the leading `j`-by-`j` block of `S_k` is invertible, the first `j` columns of `U_k` span the same subspace as the first `j` columns of `A^k`.

**By hand, every step.** Verify `A² = U_2 S_2` for `A = [[2, 1], [1, 2]]`, and compute `S_2` two ways.

1. `A² = [[2·2 + 1·1, 2·1 + 1·2], [1·2 + 2·1, 1·1 + 2·2]] = [[5, 4], [4, 5]]`. (Row times column.)
2. First column of `A²`: `(5, 4)`. Its squared length: `25 + 16 = 41`. Its length: `sqrt(41)`.
3. First column of `U_2`: `(5, 4)/sqrt(41)`. (Power iteration: the first column of `A²`, scaled to length 1.)
4. Second column of `U_2`: a unit vector orthogonal to the first, `(−4, 5)/sqrt(41)`. (Check: `5·(−4) + 4·5 = 0`.) So `U_2 = (1/sqrt(41)) [[5, −4], [4, 5]]`, as the lesson's section 4 states.
5. `S_2 = U_2^T A² = (1/sqrt(41)) [[5·5 + 4·4, 5·4 + 4·5], [(−4)·5 + 5·4, (−4)·4 + 5·5]] = (1/sqrt(41)) [[41, 40], [0, 9]]`. The entry below the diagonal is 0: upper triangular.

Second route: multiply the `R` factors, newest on the left.

6. `R_0 = (1/sqrt(5)) [[5, 4], [0, 3]]`. (From the step-by-step part of section 1.)
7. `Q_1 = (1/sqrt(205)) [[14, −3], [3, 14]]`. (First column of `A_1 = (1/5)[[14, 3], [3, 6]]` is `(14, 3)/5`; `14² + 3² = 205`.)
8. `R_1 = Q_1^T A_1 = (1/(5 sqrt(205))) [[14·14 + 3·3, 14·3 + 3·6], [(−3)·14 + 14·3, (−3)·3 + 14·6]] = (1/(5 sqrt(205))) [[205, 60], [0, 75]]`.
9. `R_1 R_0 = (1/(5 sqrt(205) sqrt(5))) [[205·5, 205·4 + 60·3], [0, 75·3]] = (1/(5 sqrt(1025))) [[1025, 1000], [0, 225]]`.
10. `sqrt(1025) = sqrt(25·41) = 5 sqrt(41)`, so the factor in front is `1/(25 sqrt(41))`, and `R_1 R_0 = (1/sqrt(41)) [[41, 40], [0, 9]]`. (Divide each entry by 25.)

Both routes give the same `S_2`.

**In Python, line by line.** This snippet uses NumPy and runs three steps. It keeps every `R`, accumulates `U`, and tests the identity with the factors in the right order and in the wrong order. It ends with the lesson's singular example `diag(0, 1)`.

<!-- run:078-03 -->
```python
import numpy as np

np.set_printoptions(precision=6, suppress=True)
A = np.array([[2.0, 1.0], [1.0, 2.0]])


def qr_positive(M):
    """Real QR with nonnegative R diagonal; strictly positive for nonsingular input."""
    Q, R = np.linalg.qr(M)
    signs = np.where(np.diag(R) < 0, -1.0, 1.0)
    return Q * signs, signs[:, None] * R


Ak = A.copy()
U = np.eye(2)
Rs = []
for k in range(3):
    Q, R = qr_positive(Ak)
    Rs.append(R)
    Ak = R @ Q
    U = U @ Q
    print(f"after step {k + 1}: below-diagonal entry {Ak[1, 0]:.6f}")

S_right = Rs[2] @ Rs[1] @ Rs[0]          # newest factor on the left
S_wrong = Rs[0] @ Rs[1] @ Rs[2]          # oldest factor on the left
A3 = A @ A @ A
print("A^3 =", A3.tolist())
print("U_3 S_3 with S_3 = R_2 R_1 R_0:", (U @ S_right).round(6).tolist())
print("U_3 times R_0 R_1 R_2:        ", (U @ S_wrong).round(6).tolist())
print("first column of A^3, made unit length:", (A3[:, 0] / np.linalg.norm(A3[:, 0])).round(6).tolist())
print("first column of U_3:                  ", U[:, 0].round(6).tolist())

B = np.diag([0.0, 1.0])
Q, R = qr_positive(B)
print("diag(0,1): B e_1 =", (B @ np.array([1.0, 0.0])).tolist(), " but the first column of Q is", (Q[:, 0] + 0.0).tolist())
print("diag(0,1): R =", R.tolist(), " leading entry of R is zero:", R[0, 0] == 0.0)
```
<!-- out:078-03 -->
```text
after step 1: below-diagonal entry 0.600000
after step 2: below-diagonal entry 0.219512
after step 3: below-diagonal entry 0.073973
A^3 = [[14.0, 13.0], [13.0, 14.0]]
U_3 S_3 with S_3 = R_2 R_1 R_0: [[14.0, 13.0], [13.0, 14.0]]
U_3 times R_0 R_1 R_2:         [[14.0, 3.180822], [13.0, 4.882192]]
first column of A^3, made unit length: [0.732793, 0.680451]
first column of U_3:                   [0.732793, 0.680451]
diag(0,1): B e_1 = [0.0, 0.0]  but the first column of Q is [1.0, 0.0]
diag(0,1): R = [[0.0, 0.0], [0.0, 1.0]]  leading entry of R is zero: True
```

- `qr_positive(M)` calls `np.linalg.qr` and then repairs signs so that the diagonal of `R` is nonnegative on real input. For nonsingular input it is strictly positive; the zero in the singular example stays zero. `signs` holds `−1` where a diagonal entry of `R` is negative and `+1` elsewhere. `Q * signs` flips those columns of `Q`; `signs[:, None] * R` flips the matching rows of `R`. The product `Q R` is unchanged because each `−1` appears twice.
- `signs` has shape `(n,)`. In `Q * signs`, NumPy matches this axis to the columns of the `(n, n)` array: entry `(i, j)` becomes `Q[i, j] * signs[j]`. In `signs[:, None]`, `:` keeps all signs and `None` adds an axis of length 1, giving shape `(n, 1)`. Multiplication then repeats each row's sign across its columns: entry `(i, j)` of `signs[:, None] * R` is `signs[i] * R[i, j]`. This matching of shapes is **broadcasting** (sources 11–12). Say: "keep all signs, add a column axis, then scale each row of R". For example, `[-1, 1]` becomes `[[-1], [1]]`.
- In the loop, `Rs.append(R)` stores the factor, `Ak = R @ Q` is the step, and `U = U @ Q` extends the accumulated basis on the right.
- `S_right = Rs[2] @ Rs[1] @ Rs[0]` puts the newest factor on the left. `U @ S_right` reproduces `A³ = [[14, 13], [13, 14]]`.
- `S_wrong = Rs[0] @ Rs[1] @ Rs[2]` uses time order. `U @ S_wrong` has the right first column and a wrong second column. The first column survives because the first column of any product of upper triangular matrices is the product of the top-left entries, in either order. The second column depends on the order.
- The next two lines show the power-iteration reading: the first column of `A³`, scaled to length 1, equals the first column of `U_3`.
- For `B = diag(0, 1)`, `B e_1` is the zero vector, yet the first column of `Q` is a unit vector. The leading entry of `R` is zero, so the condition "leading block invertible" fails and the first column of `Q` says nothing about the direction of `B e_1`.

**Common mistake.** Writing `S_k = R_0 R_1 ... R_{k−1}` because that is the order in which the factors were computed. The snippet above shows the result: `[[14.0, 3.180822], [13.0, 4.882192]]` instead of `[[14.0, 13.0], [13.0, 14.0]]`. The wrong second column is the sign to look for. The repair is to derive the order from `A U_k = U_{k+1} R_k` instead of from memory: the new `R` lands on the left.

**Why a researcher cares.** The same structure appears when a few leading eigenvectors of a very large matrix are wanted and a full factorization is too expensive: multiply a block of vectors by the matrix, re-orthonormalize with QR, and repeat. The lesson's mental model calls this simultaneous power iteration, and this section shows that unshifted QR iteration gives the same leading subspaces as that procedure, started from the columns of the identity, when the leading-block invertibility conditions hold. The leading eigenvalue of a loss Hessian (the matrix of second derivatives of the loss) controls the largest stable step size of gradient descent: section 18.2 of [chapter 18](../../../tutorial/18_optimization_deep_dive.md) states that plain gradient descent is stable along a direction with curvature `λ` only when the step size times `λ` is below 2. Problem 6 at the end of this lesson runs that connection.

## 3. A complete normal-matrix convergence theorem

Here is a sufficient theorem, with every premise visible. Let n≥2 and let A be normal. By the accepted normal spectral theorem choose

`A=V D V*`, `D=diag(lambda_1,...,lambda_n)`, and `V*V=I`.

Assume the ordered eigenvalues satisfy

`|lambda_1|>|lambda_2|>...>|lambda_n|>0`.

For every j=1,...,n−1, split the coordinates of the first j starting columns as

`V*E_j=[C_j; F_j]`, with `C_j∈C^{j×j}` and `F_j∈C^{(n−j)×j}`,

and assume **C_j is invertible**. This is an initial overlap condition, stronger than saying each column has some nonzero overlap with the leading eigenvector. It requires the first j starting columns to have independent projections onto the first j eigenvectors.

Run exact unshifted full QR iteration using any full unitary QR choices. Then the accumulated leading flag projectors converge to those of V, and A_k tends entrywise, and hence in Frobenius norm, to D. The raw columns of U_k need not converge because their complex phases may keep rotating.

We prove the theorem in three steps.

### Step 1: the power subspace is a small graph

Set D_top=diag(lambda_1,...,lambda_j) and D_bottom=diag(lambda_{j+1},...,lambda_n). In eigenvector coordinates,

`V* A^k E_j=[D_top^k C_j; D_bottom^k F_j]`.

The top block is invertible. Multiplication on the right by its inverse does not change the column space. Thus this space is the graph of

`Z_{k,j}=D_bottom^k F_j C_j^{-1} D_top^{-k}`.

For a diagonal matrix, the operator two norm is the largest diagonal modulus: squared output length is a weighted sum of coordinate squared lengths, and a coordinate vector attains the maximum. Submultiplicativity follows from applying the two length bounds successively. Therefore

`||Z_{k,j}||₂ ≤ K_j r_j^k`,

where

`K_j=||F_j C_j^{-1}||₂`, and `r_j=|lambda_{j+1}|/|lambda_j|<1`.

Indeed the largest bottom modulus is |lambda_{j+1}| and the largest inverse top modulus is 1/|lambda_j|. A poorly conditioned C_j can make K_j large, delaying a useful small bound even when r_j<1. The graph formula and the power-span result identify this graph with span(V*U_k E_j).

### Step 2: turn the graph into an orthogonal projector

For any Z of these dimensions, write W=[I_j;Z] and M=I_j+Z*Z. For nonzero a,

`a* M a=||a||₂²+||Za||₂²>0`.

So M is invertible. It is Hermitian and all its eigenvalues are at least 1; the accepted Hermitian spectral theorem gives B=M^{-1} Hermitian with ||B||₂≤1. Define

`P(Z)=W B W*`.

It is Hermitian. Since W*W=M,

`P(Z)²=W B M B W*=W B W*=P(Z)`.

Its range lies in span(W), and P(Z)W=W. Therefore its range is exactly the graph. For a Hermitian idempotent P, the vectors Px and (I−P)x are orthogonal, because P(I−P)=0. This proves P(Z) is the orthogonal projector onto that graph, rather than merely some algebraic projection.

The target top-coordinate projector is P(0)=diag(I_j,0). In blocks,

`P(Z)−P(0)=[[B−I, BZ*],[ZB, ZBZ*]]`.

The relation B(I+Z*Z)=I gives B−I=−BZ*Z. With z=||Z||₂, the four block norms are at most z², z, z and z². Embedding a rectangular block into its corresponding rows and columns preserves its operator norm; the triangle inequality then gives the useful, deliberately loose bound

`||P(Z)−P(0)||₂≤2z+2z²`.

Returning to the original coordinates preserves this norm under multiplication by V and V*. Define

`P_{k,j}=U_k E_j E_j* U_k*`, and `P_j=V E_j E_j* V*`.

Then

`||P_{k,j}−P_j||₂≤delta_{k,j}=2K_j r_j^k+2K_j² r_j^{2k} →0`.

The right side may exceed 1 for early iterations; it is an upper bound, not a probability or measured angle. For j=0 use P_{k,0}=P_0=0 and delta_{k,0}=0. For j=n use P_{k,n}=P_n=I and delta_{k,n}=0. No nonexistent r_0, r_n or eigenvalue lambda_{n+1} is introduced.

### Step 3: nested flags give individual lines and matrix entries

Write u_{k,j} and v_j for the jth columns of U_k and V. Orthonormality makes

`L_{k,j}=P_{k,j}−P_{k,j−1}=u_{k,j}u_{k,j}*`,

and `P_j−P_{j−1}=v_jv_j*`.

Thus

`||L_{k,j}−v_jv_j*||₂≤epsilon_{k,j}=delta_{k,j}+delta_{k,j−1}→0`.

Let w_{k,j}=(I−v_jv_j*)u_{k,j} be the component outside the target eigenvector line. Since L_{k,j}u_{k,j}=u_{k,j},

`w_{k,j}=(L_{k,j}−v_jv_j*)u_{k,j}`, so `||w_{k,j}||₂≤epsilon_{k,j}`.

Normality gives both (A−lambda_j I)v_j=0 and v_j*(A−lambda_j I)=0. It also gives

`||A−lambda_j I||₂=D_j=max_i |lambda_i−lambda_j|`.

Decomposing u_{k,j} along v_j plus w_{k,j} therefore yields the diagonal bound

`|(A_k)_{jj}−lambda_j|=|u_{k,j}*(A−lambda_j I)u_{k,j}|`

`=|w_{k,j}*(A−lambda_j I)w_{k,j}|≤D_j epsilon_{k,j}²`.

For i≠j, u_{k,i}*u_{k,j}=0, and hence

`|(A_k)_{ij}|=|u_{k,i}*(A−lambda_j I)u_{k,j}|≤D_j epsilon_{k,j}`.

Every epsilon tends to zero. There are finitely many entries, so summing their squared errors proves Frobenius convergence A_k→D. No claim that U_k itself converges was needed.

When n=1, every similarity by a scalar unit phase leaves A=[a] unchanged; the desired diagonal is already present, including a=0. The nonempty flag conditions and strict-gap theorem are unnecessary. When A=0 in larger dimension, every A_k is zero; no ordered strict-modulus theorem applies and no relative error with denominator ||A|| is defined.

### Step by step: the convergence theorem, one hypothesis and one step at a time

The section above proves a theorem in three compressed steps. This part restates what is assumed and what is concluded, follows each step on the 2-by-2 example with numbers, and then measures the predicted rates in Python.

#### Idea 1: what the theorem assumes and what it concludes

**Say it aloud.** Read `|lambda_1| > |lambda_2| > ... > |lambda_n| > 0` as "the modulus of lambda one is greater than the modulus of lambda two, and so on down to lambda n, whose modulus is greater than zero". By meaning: "the eigenvalues have all different sizes, none is zero, and they are numbered from largest size to smallest". The **modulus** `|z|` of a complex number is its distance from 0; for a real number it is the absolute value. Read `r_j = |lambda_{j+1}| / |lambda_j|` as "r sub j equals the modulus of lambda sub (j plus one), divided by the modulus of lambda sub j". By meaning: "the size ratio of two neighbouring eigenvalues; it is below 1 and appears in a geometric upper bound for the graph error; it need not be the exact ratio of successive matrix-entry errors".

**How to think about it.** List the hypotheses and ask of each one "what does it buy?"

1. *`A` is normal.* Normal means `A* A = A A*`. Every real symmetric matrix is normal, because then `A* = A`. Lesson 075 proved that a normal matrix has an orthonormal basis of eigenvectors: `A = V D V*` with `V` unitary and `D` diagonal. *Used in:* writing every vector in eigenvector coordinates without distorting lengths (Step 1), and in the entry bounds (Step 3).
2. *Strictly decreasing moduli.* *Used in:* `r_j < 1`, so `r_j^k` goes to 0. If two moduli are equal, that ratio is 1 and this bound does not force decay. The theorem makes no prediction there; some such matrices still converge.
3. *The last modulus is positive.* Then `A` is invertible, every `R_k` is invertible, and the columns of `U_k` span the same spaces as the columns of `A^k` (section 2). *Used in:* identifying the QR basis with the power basis.
4. *Every `C_j` is invertible.* `C_j` holds the coordinates of the first `j` starting vectors `e_1, ..., e_j` along the first `j` eigenvectors. *Used in:* dividing by `C_j` in Step 1. If the start has no component along a leading eigenvector, powers of `A` can never produce one.

The conclusion has two parts, and a third thing it does not conclude:

- the projector onto the first `j` columns of `U_k` approaches the projector onto the first `j` eigenvectors, for every `j`;
- `A_k` approaches the diagonal matrix `D`, entry by entry;
- the columns of `U_k` themselves need not approach anything (their signs or complex phases can keep changing).

A **projector** onto a subspace is the matrix that sends each vector to its closest point in that subspace (lesson 075). For a unit vector `u`, the projector onto the line through `u` is `u u*`. It does not change when `u` is replaced by `−u`, which is why the theorem speaks about projectors and not about columns.

#### Idea 2: Step 1 on the example, the power subspace as a small graph

**Say it aloud.** Read `Z_{k,j} = D_bottom^k F_j C_j^{-1} D_top^{-k}` as "Z sub k comma j equals D bottom to the k, times F sub j, times C sub j inverse, times D top to the minus k". By meaning: "how much of the unwanted eigenvectors is mixed in, per unit of the wanted ones, after k multiplications by A". Read `||Z_{k,j}||₂ ≤ K_j r_j^k` as "the operator two norm of Z is at most K sub j times r sub j to the k". By meaning: "the unwanted mixture shrinks at least as fast as a geometric sequence with ratio r sub j".

**How to think about it.** Work in eigenvector coordinates, where `A` acts as the diagonal matrix `D`. A vector with coordinates `(top, bottom)` becomes `(lambda_1^k · top, lambda_2^k · bottom)` after `k` multiplications. The direction of a vector is unchanged by dividing it by its top coordinate, which gives `(1, z)` with `z = bottom/top`. That one number `z` records the direction. It is multiplied by `lambda_2/lambda_1` at every step. A subspace written as "all vectors `(a, Z a)`" is called the **graph** of `Z`; for one vector in the plane, `Z` is the single number `z`, and the graph is the line through `(1, z)`.

**The matrix step behind the scalar example.** The top block `D_top^k C_j` is `j`-by-`j`. Its inverse is `C_j^{-1} D_top^{-k}`, in that order: `(D_top^k C_j)(C_j^{-1} D_top^{-k}) = I`, and the reverse product is also `I`. Right-multiply the whole stacked matrix by this inverse. The top becomes `I`; the bottom becomes `D_bottom^k F_j C_j^{-1} D_top^{-k}`. This is `Z_{k,j}`. Changing the order would require commuting matrices, which is not assumed.

**By hand, every step.** `A = [[2, 1], [1, 2]]`, `lambda_1 = 3` with `v_1 = (1, 1)/sqrt(2)`, `lambda_2 = 1` with `v_2 = (1, −1)/sqrt(2)`, `j = 1`.

1. `V = (1/sqrt(2)) [[1, 1], [1, −1]]`. (Eigenvectors as columns.)
2. Coordinates of the start `e_1 = (1, 0)`: `V^T e_1 = (1/sqrt(2)) (1, 1)`. So `C_1 = 1/sqrt(2)` (top) and `F_1 = 1/sqrt(2)` (bottom).
3. `C_1` is not zero, so the overlap hypothesis holds. `K_1 = |F_1 / C_1| = 1`.
4. `r_1 = |lambda_2| / |lambda_1| = 1/3`.
5. `Z_{k,1} = 1^k · (1/sqrt(2)) · sqrt(2) · 3^{−k} = 3^{−k}`. (Substitute into the formula; `D_bottom = 1`, `D_top = 3`.)
6. Check at `k = 1` by a different route. `A e_1 = (2, 1)`. Its eigenvector coordinates: `V^T (2, 1) = (1/sqrt(2)) (2 + 1, 2 − 1) = (1/sqrt(2)) (3, 1)`. Bottom over top: `1/3`. Equal to `3^{−1}`.
7. Check at `k = 2`. `A² e_1 = (5, 4)`. Coordinates: `(1/sqrt(2)) (9, 1)`. Bottom over top: `1/9 = 3^{−2}`.

#### Idea 3: Step 2 on the example, from the graph to a projector

**Say it aloud.** Read `||P(Z) − P(0)||₂ ≤ 2z + 2z²` as "the operator two norm of P of Z minus P of zero is at most two z plus two z squared". By meaning: "if the mixture z is small, the projector onto the current subspace is close to the projector onto the target subspace, and the distance is at most about twice z".

**How to think about it.** Why change from `Z` to a projector? `Z` exists only in eigenvector coordinates and only while the top block is invertible. A projector is defined for every subspace, and its difference from another projector is a matrix whose norm is a distance between subspaces. The proof's formula `P(Z) = W (I + Z*Z)^{-1} W*` with `W = [I; Z]` is "project onto the columns of `W`", the least-squares projector of lesson 027 written for this `W`.

**By hand, every step.** Take `k = 2`, so `z = 1/9`.

1. `W = (1, 1/9)` as a column. `W^T W = 1 + 1/81 = 82/81`. (This is `I + Z*Z`.)
2. `P(z) = W W^T / (82/81) = (81/82) [[1, 1/9], [1/9, 1/81]] = [[81/82, 9/82], [9/82, 1/82]]`.
3. Target: `P(0) = [[1, 0], [0, 0]]`.
4. Difference: `P(z) − P(0) = [[−1/82, 9/82], [9/82, 1/82]]`.
5. Square the difference: top-left `(1/82)² + (9/82)² = 82/82² = 1/82`; top-right `(−1/82)(9/82) + (9/82)(1/82) = 0`; bottom-right `81/82² + 1/82² = 1/82`. So the square is `(1/82) I`.
6. The difference is symmetric and its square is `(1/82) I`, so both its eigenvalues have modulus `1/sqrt(82)`, and its operator norm is `1/sqrt(82) ≈ 0.1104`.
7. The theorem's bound: `2z + 2z² = 2/9 + 2/81 = 20/81 ≈ 0.2469`. The true value is below the bound, as it must be. The bound is loose by a factor of about 2.2 here.
8. Check in the original coordinates. First column of `U_2` is `u = (5, 4)/sqrt(41)`, so `u u^T = [[25/41, 20/41], [20/41, 16/41]]`. Target `v_1 v_1^T = [[1/2, 1/2], [1/2, 1/2]]`. Difference: `[[9/82, −1/82], [−1/82, −9/82]]`. Its square is again `(1/82) I`. Same norm, as the proof says: changing coordinates by `V` does not change the norm.

#### Idea 4: Step 3 on the example, from projectors to matrix entries

**Say it aloud.** Read `|(A_k)_{jj} − lambda_j| ≤ D_j epsilon_{k,j}²` as "the distance from the j-th diagonal entry of A sub k to lambda j is at most D sub j times epsilon sub k j squared". Read `|(A_k)_{ij}| ≤ D_j epsilon_{k,j}` as "the modulus of an off-diagonal entry in column j is at most D sub j times epsilon sub k j". By meaning: "off-diagonal entries are as small as the subspace error; diagonal entries are wrong only by the square of it".

**The missing projector step.** Matrix multiplication gives `P_{k,j} = sum_{l=1}^j u_{k,l} u_{k,l}*`. Subtract `P_{k,j−1}`, the same sum ending at `j−1`: every earlier term cancels, leaving `u_{k,j} u_{k,j}*`. The target projectors made from `V` work the same way. At `j=1`, the earlier sum is empty and equals zero.

**The left-eigenvector step.** From `A = V D V*` and `v_j* = e_j* V*`, obtain `v_j* A = e_j* V* V D V* = e_j* D V* = lambda_j e_j* V* = lambda_j v_j*`. Thus `v_j* (A − lambda_j I) = 0`, as well as `(A − lambda_j I) v_j = 0`. Write `u = c v_j + w` and expand `u* (A − lambda_j I) u`: the term with `v_j` twice and the two cross terms vanish. Only the term with `w` twice survives.

**How to think about it.** Why is the diagonal error squared? The diagonal entry is `u* A u`, the Rayleigh quotient of the column `u` (lesson 076). Write `u = (component along v_j) + w`, where `w` is the small part outside the eigenvector line. In `u* (A − lambda_j I) u`, every term that contains the eigenvector part vanishes, because `(A − lambda_j I) v_j = 0` and, for a normal matrix, `v_j* (A − lambda_j I) = 0` too. What is left is `w* (A − lambda_j I) w`, which contains `w` twice. An off-diagonal entry `u_i* (A − lambda_j I) u_j` loses only the terms with `v_j` on the right, so `w` appears once. This is where normality is used a second time: without `v_j* (A − lambda_j I) = 0` the diagonal error would be first order.

**By hand, every step.** Still `k = 2`, `j = 1`. First obtain the entries we will compare with the bounds. Section 2 gave `U_2 = G/sqrt(41)` with `G = [[5, −4], [4, 5]]`. Multiply `A G = [[14, −3], [13, 6]]`, then `G^T (A G) = [[122, 9], [9, 42]]`. Thus `A_2 = U_2^T A U_2 = [[122/41, 9/41], [9/41, 42/41]]`. Section 4 also derives this matrix by a second QR step.

1. `D_1 = max_i |lambda_i − lambda_1| = |1 − 3| = 2`.
2. Use the exact line-projector error from Idea 3 in place of the looser `epsilon`: `1/sqrt(82)`.
3. Off-diagonal bound: `2 · (1/sqrt(82)) ≈ 0.2209`. The actual entry of `A_2` is `9/41 ≈ 0.2195`. Below the bound, and close to it.
4. Diagonal bound: `2 · (1/82) = 1/41`. The actual error is `3 − 122/41 = 123/41 − 122/41 = 1/41`. Equal to the bound.
5. Rate check: the off-diagonal went `3/5 → 9/41`, a factor `(9/41)/(3/5) = 45/123 ≈ 0.366`, near `1/3`. The diagonal error went `1/5 → 1/41`, a factor `5/41 ≈ 0.122`, near `1/9 = (1/3)²`.

**Rate versus exact step ratio.** Write `b_k` for the off-diagonal entry `(A_k)_{21}` in this example `A = [[2, 1], [1, 2]]`, with positive-diagonal QR. Section 4 derives `b_k = 2s/(s² + 1)` with `s = 3^k`. Divide numerator and denominator by `s²` to obtain `b_k = 2·3^{−k}/(1 + 9^{−k})`. Therefore `b_{k+1}/b_k = (1/3)(1 + 9^{−k})/(1 + 9^{−(k+1)})`. At `k=0` this is `3/5`, not `1/3`. It tends to `1/3` as `k` grows. The theorem bounds errors; a limiting rate does not fix each early step.

**In Python, line by line.** First in plain Python with only `math`: one QR step written out for a 2-by-2 matrix, repeated twelve times, with the ratio of each value to the one before.

<!-- run:078-04 -->
```python
import math


def qr_step(a, b, c, d):
    """One unshifted QR step on [[a, b], [c, d]] in plain Python. Returns the four entries of R Q."""
    rho = math.sqrt(a * a + c * c)          # length of the first column
    cs, sn = a / rho, c / rho               # Q = [[cs, -sn], [sn, cs]]
    r11 = rho
    r12 = cs * b + sn * d                   # first column of Q dotted with the second column of A
    r22 = -sn * b + cs * d                  # second column of Q dotted with the second column of A
    return (r11 * cs + r12 * sn, -r11 * sn + r12 * cs, r22 * sn, r22 * cs)


a, b, c, d = 2.0, 1.0, 1.0, 2.0
previous_off, previous_err = c, 3.0 - a
print(" k   below-diagonal   ratio to previous   3 - top-left   ratio to previous")
print(f"{0:2d}   {c:14.6e}   {'':17s}   {3.0 - a:12.6e}")
for k in range(1, 13):
    a, b, c, d = qr_step(a, b, c, d)
    print(f"{k:2d}   {c:14.6e}   {c / previous_off:17.6f}   {3.0 - a:12.6e}   {(3.0 - a) / previous_err:17.6f}")
    previous_off, previous_err = c, 3.0 - a
print("predicted ratios: 1/3 =", round(1 / 3, 6), "and 1/9 =", round(1 / 9, 6))
```
<!-- out:078-04 -->
```text
 k   below-diagonal   ratio to previous   3 - top-left   ratio to previous
 0     1.000000e+00                       1.000000e+00
 1     6.000000e-01            0.600000   2.000000e-01            0.200000
 2     2.195122e-01            0.365854   2.439024e-02            0.121951
 3     7.397260e-02            0.336986   2.739726e-03            0.112329
 4     2.468760e-02            0.333740   3.047851e-04            0.111247
 5     8.230313e-03            0.333378   3.386960e-05            0.111126
 6     2.743479e-03            0.333338   3.763346e-06            0.111113
 7     9.144946e-04            0.333334   4.181502e-07            0.111111
 8     3.048316e-04            0.333333   4.646115e-08            0.111111
 9     1.016105e-04            0.333333   5.162350e-09            0.111111
10     3.387018e-05            0.333333   5.735949e-10            0.111111
11     1.129006e-05            0.333333   6.373346e-11            0.111112
12     3.763353e-06            0.333333   7.082335e-12            0.111124
predicted ratios: 1/3 = 0.333333 and 1/9 = 0.111111
```

- `qr_step(a, b, c, d)` takes the four entries of `[[a, b], [c, d]]`.
- `rho = math.sqrt(a * a + c * c)` is the length of the first column.
- `cs, sn = a / rho, c / rho` are the entries of the unit first column. `Q = [[cs, -sn], [sn, cs]]` is a rotation: its second column is the first one turned by a quarter turn. This `Q` equals the Gram–Schmidt `Q` of section 1 (for `A`: `cs = 2/sqrt(5)`, `sn = 1/sqrt(5)`).
- `r11`, `r12`, `r22` are the entries of `R = Q^T A`; the entry below the diagonal is 0 by construction and is not stored.
- The returned tuple is `R Q` written out: `(r11*cs + r12*sn, -r11*sn + r12*cs, r22*sn, r22*cs)`.
- In the loop, `c` is the below-diagonal entry and `3.0 - a` is the error of the top-left entry. Each is divided by its previous value.
- Read the output down the third column: `0.600000, 0.365854, 0.336986, ...` settles at `0.333333`. Read the last column: it settles at `0.111111`. These are `1/3` and `1/9`.
- The very last ratio, `0.111124`, drifts. At that point `3 − a` is about `7e−12`, and `3.0` is exactly representable, while the computed `a` has accumulated rounding error (lesson 063). The spacing near 3 is `2^{−51} ≈ 4.44e−16`; spacing is not an error bound for `a`. Comparing this stored `a` with the exact `3 − 2/(3^{24} + 1)` gives an error of about `−9.22e−16`. That error is large relative to the small difference `3 − a`. That drift is rounding, not a change in the mathematics.

Now NumPy on a 3-by-3 symmetric matrix built to have eigenvalues 4, 2 and 1.

<!-- run:078-05 -->
```python
import numpy as np

# A symmetric 3-by-3 matrix built to have eigenvalues 4, 2, 1.
V = np.array([[2.0, -2.0, 1.0], [2.0, 1.0, -2.0], [1.0, 2.0, 2.0]]) / 3.0     # orthonormal columns
D = np.diag([4.0, 2.0, 1.0])
A = V @ D @ V.T
print("A =", A.round(6).tolist())
print("V^T V is the identity:", bool(np.allclose(V.T @ V, np.eye(3))))

Ak = A.copy()
rows = []
for k in range(1, 31):
    Q, R = np.linalg.qr(Ak)
    Ak = R @ Q
    rows.append((abs(Ak[1, 0]), abs(Ak[2, 1]), abs(Ak[2, 0])))
    if k in (5, 10, 15, 20, 25, 30):
        print(f"k={k:2d}  |a21|={rows[-1][0]:.3e}  |a32|={rows[-1][1]:.3e}  |a31|={rows[-1][2]:.3e}")

for name, i, predicted in [("a21", 0, 2 / 4), ("a32", 1, 1 / 2), ("a31", 2, 1 / 4)]:
    measured = (rows[19][i] / rows[9][i]) ** (1 / 10)       # average ratio per step between k=10 and k=20
    print(f"{name}: measured ratio per step {measured:.4f}, predicted {predicted:.4f}")
print("diagonal after 30 steps:", np.diag(Ak).round(8).tolist())
```
<!-- out:078-05 -->
```text
A = [[2.777778, 1.111111, 0.222222], [1.111111, 2.444444, 0.888889], [0.222222, 0.888889, 1.777778]]
V^T V is the identity: True
k= 5  |a21|=6.245e-02  |a32|=3.125e-02  |a31|=4.878e-04
k=10  |a21|=1.953e-03  |a32|=9.766e-04  |a31|=4.768e-07
k=15  |a21|=6.104e-05  |a32|=3.052e-05  |a31|=4.657e-10
k=20  |a21|=1.907e-06  |a32|=9.537e-07  |a31|=4.547e-13
k=25  |a21|=5.960e-08  |a32|=2.980e-08  |a31|=4.441e-16
k=30  |a21|=1.863e-09  |a32|=9.313e-10  |a31|=4.337e-19
a21: measured ratio per step 0.5000, predicted 0.5000
a32: measured ratio per step 0.5000, predicted 0.5000
a31: measured ratio per step 0.2500, predicted 0.2500
diagonal after 30 steps: [4.0, 2.0, 1.0]
```

- `V` has orthonormal columns (the check prints `True`), so `A = V @ D @ V.T` is symmetric with eigenvalues 4, 2, 1.
- The loop does 30 unshifted steps and stores the absolute values of the three entries below the diagonal.
- `measured = (rows[19][i] / rows[9][i]) ** (1 / 10)` is the average factor per step between step 10 and step 20: the tenth root of the total factor over ten steps.
- The three measured factors are `0.5000`, `0.5000`, `0.2500`. Entry `(2,1)` shrinks like `|lambda_2/lambda_1| = 2/4`, entry `(3,2)` like `|lambda_3/lambda_2| = 1/2`, and entry `(3,1)` like `|lambda_3/lambda_1| = 1/4`.
- The theorem of this lesson proves a bound for each column, governed by the neighbouring ratios `r_j`. The finer pattern "entry `(i, j)` shrinks like `|lambda_i/lambda_j|`" is what this run measured; this lesson does not prove it, and the measurement agrees with the theorem's bounds (`1/4` is faster than the bound `1/2` for column 1).

**Picture.** Look at the left panel first. The horizontal axis is the step number `k`. The vertical axis is a size on a logarithmic scale: read the tick labels. Adjacent labelled horizontal gridlines in these panels are a factor of 100 apart, such as `10^0`, `10^{−2}`, `10^{−4}`. A geometric sequence is a straight line on such an axis, and its slope shows the ratio. Blue circles are the measured below-diagonal entry; the blue solid line is the prediction `2·(1/3)^k`. Red squares are the measured diagonal error; the red dashed line is `2·(1/9)^k`, twice as steep. Markers sit on their lines from about step 2 on. In the right panel (the 3-by-3 matrix), circles and triangles run parallel to the solid grey line (ratio 1/2) and squares run parallel to the dashed grey line (ratio 1/4). Conclude: these runs approach geometric decay, with ratios tending to the displayed eigenvalue ratios. In the left panel the diagonal-error ratio tends to the square of the off-diagonal ratio. Early steps need not have those exact ratios.

![Two log-scale plots of entry sizes against the QR step number, with measured markers lying on predicted straight lines](../../figures/078_offdiag_log.png)

**Common mistake.** Expecting the columns of the accumulated `U_k` to settle, and testing convergence by comparing `U_k` with `U_{k−1}`. With NumPy's own sign choice, the first column changes sign at every step on this matrix:

<!-- run:078-16 -->
```python
import numpy as np

A = np.array([[2.0, 1.0], [1.0, 2.0]])
Ak = A.copy()
U = np.eye(2)
print("step   first column of U        projector onto that column (u u^T)")
for k in range(1, 9):
    Q, R = np.linalg.qr(Ak)        # NumPy's own sign choice; no sign repair
    Ak = R @ Q
    U = U @ Q
    u = U[:, 0]
    P = np.outer(u, u)
    if k >= 5:
        print(f"{k:4d}   ({u[0]:+.6f}, {u[1]:+.6f})   [[{P[0, 0]:.6f}, {P[0, 1]:.6f}], [{P[1, 0]:.6f}, {P[1, 1]:.6f}]]")
print("target projector v v^T for v = (1,1)/sqrt(2): [[0.5, 0.5], [0.5, 0.5]]")
```
<!-- out:078-16 -->
```text
step   first column of U        projector onto that column (u u^T)
   5   (-0.710011, -0.704191)   [[0.504115, 0.499983], [0.499983, 0.495885]]
   6   (+0.708076, +0.706136)   [[0.501372, 0.499998], [0.499998, 0.498628]]
   7   (-0.707430, -0.706783)   [[0.500457, 0.500000], [0.500000, 0.499543]]
   8   (+0.707215, +0.706999)   [[0.500152, 0.500000], [0.500000, 0.499848]]
target projector v v^T for v = (1,1)/sqrt(2): [[0.5, 0.5], [0.5, 0.5]]
```

The column flips between about `(−0.707, −0.707)` and `(+0.707, +0.707)`, so `U_k − U_{k−1}` never becomes small. The projector `u u^T` in the right-hand column approaches `[[0.5, 0.5], [0.5, 0.5]]` steadily. To notice the mistake, print the column and its projector side by side, as here. The repair is to test a quantity that does not depend on sign or phase: the projector, or the entries of `A_k` below the diagonal.

**Why a researcher cares.** A convergence factor that is a ratio of eigenvalues appears all through optimization. Section 18.2 of [chapter 18](../../../tutorial/18_optimization_deep_dive.md) follows gradient descent on a surface with curvatures 1 and 100: along a direction with curvature `λ`, one step multiplies the coordinate by `1 − ηλ`, and the slow direction sets the speed. Here the slow pair of eigenvalues sets the speed in the same way. When eigenvalues are close in size (`r_j` near 1), an unshifted method needs very many steps; the investigation at the end of this lesson measures 1320 steps for a ratio of 0.99. Reading a log-scale error plot and naming the factor behind its slope is a skill used in every training-curve discussion.

## 4. A hand calculation through the entire iteration

Take the positive definite real matrix

`A=[[2,1],[1,2]]`.

Its orthonormal eigenvectors are v_1=(1,1)/sqrt(2) and v_2=(1,−1)/sqrt(2), with eigenvalues 3 and 1. For j=1, C_1=F_1=1/sqrt(2), K_1=1 and r_1=1/3. The exact graph is Z_{k,1}=3^{-k}.

Declare the QR convention R's diagonal positive real. For this nonsingular real example it gives the first accumulated column along A^k e_1 and the orientation-preserving second column. Put s=3^k, a=(s+1)/2 and b=(s−1)/2. Spectral coordinates give

`A^k e_1=(a,b)`, and `U_k=[[a,−b],[b,a]]/sqrt(a²+b²)`.

Direct multiplication yields

`A_k=[[3−2/(s²+1), 2s/(s²+1)],[2s/(s²+1), 1+2/(s²+1)]]`.

This confirms the theorem quantitatively: the off-diagonal is of order 3^{-k}, while each diagonal error is of order 3^{-2k}. The exact projector difference for a one-dimensional graph has norm 1/sqrt(s²+1), as can also be verified by squaring its 2-by-2 difference matrix.

| k | First diagonal | Second diagonal | Off-diagonal |
| --- | --- | --- | --- |
| 0 | 2 | 2 | 1 |
| 1 | 14/5 | 6/5 | 3/5 |
| 2 | 122/41 | 42/41 | 9/41 |
| 3 | 1094/365 | 366/365 | 27/365 |

At the first step,

`Q_0=[[2,−1],[1,2]]/sqrt(5)`,

`R_0=[[sqrt(5),4/sqrt(5)],[0,3/sqrt(5)]]`.

Multiplying R_0 Q_0 gives A_1 above. At the second step,

`U_2=[[5,−4],[4,5]]/sqrt(41)`,

and the latest factor is

`Q_1=U_1*U_2=[[14,−3],[3,14]]/sqrt(205)`.

Both Q_1 and U_2 are exactly orthogonal, but they have different meanings. U_2 A_2 U_2*=A_0. In contrast Q_1 A_2 Q_1*=A_1. Its difference from A_0 has entries (4/5,−2/5;−2/5,−4/5), and squared Frobenius norm 8/5. Since ||A_0||F²=10, the relative Frobenius defect is 2/5. Perfect orthogonality of the latest factor does not certify correct accumulation.

The following executable example evaluates only the hand formula just proved. It does not factor a matrix or discover an eigenvalue.

```python-stage
from fractions import Fraction
for k in range(4):
    s = 3 ** k
    d = s * s + 1
    a11 = 3 - Fraction(2, d)
    a22 = 1 + Fraction(2, d)
    off = Fraction(2 * s, d)
    print(k, str(a11), str(a22), str(off))
```

Expected output:

```text
0 2 2 1
1 14/5 6/5 3/5
2 122/41 42/41 9/41
3 1094/365 366/365 27/365
```

### Step by step: where the closed formulas come from, and a second step by hand

The section above states formulas for `A^k e_1`, `U_k` and `A_k` and a table. This part derives each formula with no step skipped, does the second QR step by hand as a check, and then runs the iteration itself in exact fractions (the lesson's own code block evaluates the formula; the snippet here performs the steps).

#### Idea 1: the power A^k e_1 from eigenvector coordinates

**Say it aloud.** Read `A^k e_1 = (a, b)` with `a = (s+1)/2`, `b = (s−1)/2`, `s = 3^k` as "A to the k applied to e one is the vector a comma b, where a is the quantity s plus one, divided by two, b is the quantity s minus one, divided by two, and s is three to the k". By meaning: "the first column of the k-th power, found by splitting the start into two eigenvectors and scaling each by its eigenvalue k times".

**How to think about it.** Powers of a matrix are laborious in ordinary coordinates and short along eigenvectors: `A^k v = lambda^k v`. So write the starting vector as a sum of eigenvectors, scale each part, and add.

**By hand, every step.**

1. Unscaled eigenvectors: `p = (1, 1)` for eigenvalue 3 and `q = (1, −1)` for eigenvalue 1. (Section 1 checked `A p = 3p`; `A q = (2 − 1, 1 − 2) = (1, −1) = q`.)
2. Split the start: `e_1 = (1, 0) = (1/2) p + (1/2) q`. (Check: `(1/2 + 1/2, 1/2 − 1/2) = (1, 0)`.)
3. Apply `A^k` to each part: `A^k e_1 = (1/2) 3^k p + (1/2) 1^k q`. (Linearity, then `A^k v = lambda^k v`.)
4. Write `s = 3^k`: `A^k e_1 = ((s + 1)/2, (s − 1)/2) = (a, b)`. (Add the two vectors entry by entry.)
5. Check at `k = 2`: `s = 9`, `(a, b) = (5, 4)`. Section 2 found the first column of `A²` to be `(5, 4)`.

Two facts used below: `a + b = s` and `a − b = 1`. So `a² − b² = (a − b)(a + b) = s`, `ab = (s² − 1)/4`, and `a² + b² = (s² + 1)/2`.

#### Idea 2: the matrix A_k from the accumulated basis

**Say it aloud.** Read `A_k = [[3 − 2/(s²+1), 2s/(s²+1)], [2s/(s²+1), 1 + 2/(s²+1)]]` row by row: "three minus two over the quantity s squared plus one; two s over the quantity s squared plus one; the same; one plus two over the quantity s squared plus one". By meaning: "the diagonal is the eigenvalues 3 and 1 with a correction of size about two over nine to the k; the off-diagonal is about two over three to the k".

**How to think about it.** `A_k = U_k^T A U_k`, so entry `(i, j)` of `A_k` is `u_i^T A u_j`, where `u_i` is column `i` of `U_k`. The first column is `A^k e_1` scaled to length 1 (section 2). Write `n = sqrt(a² + b²)` for the length of `(a, b)`. In the plane there are two unit vectors orthogonal to `(a, b)/n`: the counterclockwise quarter turn `(−b, a)/n` and its negative `(b, −a)/n`. Here `det(A) = 3 > 0`. Positive-diagonal QR gives `det(S_k) > 0`, because the diagonal of the triangular product is positive. Taking determinants in `A^k = U_k S_k` gives `3^k = det(U_k) det(S_k)`, so `det(U_k) > 0`. An orthogonal matrix has determinant `+1` or `−1`; thus `det(U_k) = +1`, selecting `(−b, a)/n`. This choice belongs to this matrix and convention. Problem 1 has negative determinant and distinguishes rotation QR from positive-diagonal QR.

**By hand, every step.** Let `n² = a² + b²`, `u_1 = (a, b)/n`, `u_2 = (−b, a)/n`.

1. `A (a, b) = (2a + b, a + 2b)`. (Row times column.)
2. Top-left entry: `u_1^T A u_1 = (a(2a + b) + b(a + 2b))/n² = (2a² + 2ab + 2b²)/n²`. (Dot product, then collect.)
3. Split it: `= 2 + 2ab/n²`. (Because `2a² + 2b² = 2n²`.)
4. Substitute: `2ab/n² = ((s² − 1)/2) / ((s² + 1)/2) = (s² − 1)/(s² + 1) = 1 − 2/(s² + 1)`.
5. So the top-left entry is `3 − 2/(s² + 1)`.
6. Off-diagonal entry: `u_2^T A u_1 = (−b(2a + b) + a(a + 2b))/n² = (a² − b²)/n²`. (The terms `−2ab` and `+2ab` cancel.)
7. Substitute: `(a² − b²)/n² = s / ((s² + 1)/2) = 2s/(s² + 1)`.
8. Bottom-right entry: the trace is 4 at every step (section 1), so it is `4 − (3 − 2/(s² + 1)) = 1 + 2/(s² + 1)`.
9. Size for large `k`: `2s/(s² + 1)` is a little below `2s/s² = 2/s = 2·3^{−k}`, and `2/(s² + 1)` is a little below `2·9^{−k}`. These are the two straight lines of the picture in section 3.

Check by a different route: do the second QR step directly on `A_1 = (1/5) [[14, 3], [3, 6]]`.

1. First column of `A_1`: `(14, 3)/5`. Squared length of `(14, 3)`: `196 + 9 = 205`.
2. `Q_1 = (1/sqrt(205)) [[14, −3], [3, 14]]`. (Unit first column; second column a quarter turn from it.)
3. Let `M = [[14, 3], [3, 6]]` and `G = [[14, −3], [3, 14]]`, so that `A_2 = Q_1^T A_1 Q_1 = G^T M G / (5 · 205)`.
4. `M G = [[14·14 + 3·3, 14·(−3) + 3·14], [3·14 + 6·3, 3·(−3) + 6·14]] = [[205, 0], [60, 75]]`.
5. `G^T (M G) = [[14·205 + 3·60, 14·0 + 3·75], [(−3)·205 + 14·60, (−3)·0 + 14·75]] = [[3050, 225], [225, 1050]]`.
6. Divide by `5 · 205 = 1025`: `3050/1025 = 122/41`, `225/1025 = 9/41`, `1050/1025 = 42/41`. (Cancel 25 from each.)
7. Formula at `s = 9`: `3 − 2/82 = 122/41`, `18/82 = 9/41`, `1 + 2/82 = 42/41`. The direct step and the formula agree with each other and with the table row `k = 2`.

**In Python, line by line.** The trick in step 3 above removes the square root: `Q = G/rho` with `rho² = a² + c²`, so `Q^T A Q = G^T A G / rho²`, which needs only additions, multiplications and one division. So the whole iteration can run in exact fractions.

<!-- run:078-06 -->
```python
from fractions import Fraction


def exact_step(A):
    """One unshifted QR step on a 2-by-2 matrix of Fractions, with no square root.

    Q = G / rho with G = [[a, -c], [c, a]] and rho^2 = a^2 + c^2, so Q^T A Q = G^T A G / rho^2.
    """
    (a, b), (c, d) = A
    rho2 = a * a + c * c
    G = [[a, -c], [c, a]]
    Gt = [[a, c], [-c, a]]
    AG = [[sum(A[i][l] * G[l][j] for l in range(2)) for j in range(2)] for i in range(2)]
    return [[sum(Gt[i][l] * AG[l][j] for l in range(2)) / rho2 for j in range(2)] for i in range(2)]


A = [[Fraction(2), Fraction(1)], [Fraction(1), Fraction(2)]]
print("k  first diagonal  second diagonal  off-diagonal  formula 2s/(s^2+1)")
for k in range(6):
    s = 3 ** k
    print(k, str(A[0][0]), str(A[1][1]), str(A[1][0]), str(Fraction(2 * s, s * s + 1)), sep="   ")
    A = exact_step(A)

# Reconstruction: the accumulated basis U_2 against the latest factor Q_1 (both scaled to whole numbers).
A0 = [[Fraction(2), Fraction(1)], [Fraction(1), Fraction(2)]]
A2 = [[Fraction(122, 41), Fraction(9, 41)], [Fraction(9, 41), Fraction(42, 41)]]


def rebuild(G, scale2, M):
    Gt = [[G[j][i] for j in range(2)] for i in range(2)]
    GM = [[sum(G[i][l] * M[l][j] for l in range(2)) for j in range(2)] for i in range(2)]
    return [[sum(GM[i][l] * Gt[l][j] for l in range(2)) / scale2 for j in range(2)] for i in range(2)]


with_U2 = rebuild([[5, -4], [4, 5]], 41, A2)
with_Q1 = rebuild([[14, -3], [3, 14]], 205, A2)
print("U_2 A_2 U_2^T =", [[str(x) for x in row] for row in with_U2])
print("Q_1 A_2 Q_1^T =", [[str(x) for x in row] for row in with_Q1])
defect2 = sum((with_Q1[i][j] - A0[i][j]) ** 2 for i in range(2) for j in range(2))
norm2 = sum(A0[i][j] ** 2 for i in range(2) for j in range(2))
print("squared defect", defect2, " squared norm of A_0", norm2, " squared relative defect", defect2 / norm2)
```
<!-- out:078-06 -->
```text
k  first diagonal  second diagonal  off-diagonal  formula 2s/(s^2+1)
0   2   2   1   1
1   14/5   6/5   3/5   3/5
2   122/41   42/41   9/41   9/41
3   1094/365   366/365   27/365   27/365
4   9842/3281   3282/3281   81/3281   81/3281
5   88574/29525   29526/29525   243/29525   243/29525
U_2 A_2 U_2^T = [['2', '1'], ['1', '2']]
Q_1 A_2 Q_1^T = [['14/5', '3/5'], ['3/5', '6/5']]
squared defect 8/5  squared norm of A_0 10  squared relative defect 4/25
```

- `exact_step(A)` unpacks the four entries with `(a, b), (c, d) = A`. `rho2 = a * a + c * c` is the squared length of the first column. `G` and its transpose `Gt` are written out.
- `AG` is the product `A G`, and the returned matrix is `Gt (A G)` with every entry divided by `rho2`.
- The loop prints `A_k` for `k = 0, ..., 5` beside the formula's off-diagonal value `2s/(s² + 1)`. The columns agree in every row. Rows 0 to 3 are the lesson's table; rows 4 and 5 (`81/3281` and `243/29525`) are the values used in the lesson's worked solution 10.
- `rebuild(G, scale2, M)` computes `G M G^T / scale2`, which is `U M U^T` when `U = G/sqrt(scale2)`.
- `with_U2` uses the accumulated basis `U_2 = [[5, −4], [4, 5]]/sqrt(41)` and returns `[[2, 1], [1, 2]]`: the original matrix.
- `with_Q1` uses only the latest factor `Q_1 = [[14, −3], [3, 14]]/sqrt(205)` and returns `[[14/5, 3/5], [3/5, 6/5]]`: that is `A_1`, one step back, not `A_0`.
- The last line measures the mismatch: squared defect `8/5`, squared norm of `A_0` equal to `10`, ratio `4/25`. The relative defect is `sqrt(4/25) = 2/5`, the lesson's number.

**Common mistake.** Reconstructing the input from the current matrix with the latest `Q` only. The symptom is the one printed above: the "reconstruction" is a valid earlier iterate, it is symmetric, it has the right trace and determinant, and it is wrong by 40 percent in relative Frobenius norm. An orthogonality test on `Q_1` passes, so that test cannot catch it. The check that catches it is `||A_0 − U A_k U^T||`, with `U` updated as `U = U @ Q` at every step.

**Say it aloud.** For the pair of statements in the lesson: read `U_2 A_2 U_2* = A_0` as "U two times A two times U two adjoint gives back A zero", and `Q_1 A_2 Q_1* = A_1` as "Q one times A two times Q one adjoint gives back A one". By meaning: "the accumulated basis undoes all steps; the latest factor undoes one".

**How to think about it.** Which object answers which question? "Are these two neighbouring iterates consistent?" is answered by `Q_k`. "Is this iterate still the matrix I started with?" is answered by `U_k`. A test is only evidence for the question it answers.

**Why a researcher cares.** The same error pattern appears in training code whenever a running product or running sum must be kept: an exponential moving average, an accumulated gradient, a composed coordinate transform. A check on the latest factor (the last batch, the last update) can pass while the accumulated state is wrong. The habit this section builds is to test the end-to-end identity against the original input.

## 5. What each hypothesis prevents

**Equal moduli.** For J=[[0,−1],[1,0]], the positive-diagonal real QR has Q=J and R=I. Reversal leaves J unchanged. Its complex eigenvalues are i and −i, with equal moduli. Exact similarity and exact orthogonality hold, but the visible matrix never becomes complex diagonal under this real iteration. J itself is an allowable real 2-by-2 Schur block.

**Missing leading overlap.** For A=diag(1,3), order the target spectrum by decreasing modulus as (3,1). Then V exchanges the coordinate axes, and the top entry of V*e_1 is 0. Positive-diagonal QR leaves A fixed. There is a strict modulus gap, but the flag-overlap premise fails. The theorem does not promise the reordered diagonal.

**Singular powers.** For diag(0,1), the first power column vanishes as discussed above. A unit QR column cannot represent its zero-dimensional span through an invertible triangular block.

**Persistent phase.** For A=diag(3i,1), a QR convention with positive real R diagonal has Q=diag(i,1), R=diag(3,1), and every A_k=A. The accumulated U_k=diag(i^k,1) has no limit: the first column cycles through four phases. Its line projector is constant. Matrix convergence and projector convergence do not imply convergence of the raw basis.

**Nonnormal geometry.** A general complex Schur factor exists, but the orthonormal eigenbasis used in the proof need not exist for a nonnormal A. The normal graph theorem cannot simply be relabelled as a theorem for every matrix. Jordan factors and conditioning require different hypotheses and proofs.

### Step by step: producing each failure for real

The section above names five ways the theorem's conclusion can fail when a hypothesis is removed. This part computes the first ones by hand, runs all of them, and adds one more that matters in practice: a real symmetric matrix on which the unshifted iteration never converges.

**Say it aloud.** Each example is read as a sentence with the same shape: "this hypothesis is false, every exact identity still holds, and this conclusion fails". For the quarter turn `J = [[0, −1], [1, 0]]`: "the two eigenvalues, i and minus i, have equal modulus; similarity still holds; the matrix never becomes triangular". Do not say "the QR algorithm failed" without saying which hypothesis was missing and which conclusion was lost.

**How to think about it.** For each example, ask four questions in this order.

1. *What are the eigenvalues and their moduli?* (Hypothesis 2: strictly different sizes.)
2. *Is any eigenvalue zero?* (Hypothesis 3: invertibility.)
3. *Does the start overlap the leading eigenvectors?* (Hypothesis 4: `C_j` invertible.)
4. *Which object am I watching: the matrix `A_k`, a projector, or a raw column of `U_k`?* (The conclusion is about the first two only.)

| Example | Eigenvalues | Moduli | What fails | What is observed |
| --- | --- | --- | --- | --- |
| `[[2, 1], [1, 2]]` | 3, 1 | 3, 1 | nothing | `A_k → diag(3, 1)` |
| quarter turn `[[0, −1], [1, 0]]` | `i`, `−i` | 1, 1 | strict moduli | `A_k` stays as it is |
| swap `[[0, 1], [1, 0]]` | 1, −1 | 1, 1 | strict moduli | `A_k` stays as it is |
| `diag(1, 3)` | 3, 1 | 3, 1 | overlap `C_1 = 0` | `A_k` stays `diag(1, 3)`: diagonal, in the other order |
| `diag(3i, 1)` | `3i`, 1 | 3, 1 | nothing for `A_k` | `A_k` constant; first column of `U_k` cycles |

**By hand, every step.** Three of the rows.

*The quarter turn.* Columns of `J`: `a_1 = (0, 1)`, `a_2 = (−1, 0)`.

1. Length of `a_1`: `sqrt(0 + 1) = 1`. So `r_11 = 1` and `q_1 = (0, 1)`.
2. `r_12 = q_1 · a_2 = 0·(−1) + 1·0 = 0`.
3. `w = a_2 − 0·q_1 = (−1, 0)`. Its length is 1, so `r_22 = 1` and `q_2 = (−1, 0)`.
4. `Q` has columns `q_1`, `q_2`: `Q = [[0, −1], [1, 0]] = J`. `R = [[1, 0], [0, 1]] = I`.
5. `R Q = I J = J`. The step returns the matrix it was given. Every later step does the same.
6. Why no real method could do better: the characteristic polynomial is `t² − (0)t + (0·0 − (−1)·1) = t² + 1`, with roots `i` and `−i`. A real triangular matrix has real diagonal entries, which would be real eigenvalues. So no real orthogonal similarity can make `J` triangular.

*The swap.* `P = [[0, 1], [1, 0]]` is symmetric.

1. `a_1 = (0, 1)`: `r_11 = 1`, `q_1 = (0, 1)`.
2. `r_12 = q_1 · a_2 = 0·1 + 1·0 = 0`. `w = a_2 = (1, 0)`, `r_22 = 1`, `q_2 = (1, 0)`.
3. `Q = [[0, 1], [1, 0]] = P`, `R = I`, and `R Q = P`. Stuck again.
4. Eigenvalues: `t² − 0·t + (0 − 1) = t² − 1`, roots `1` and `−1`. Both real, both of modulus 1. The matrix is symmetric, hence normal, with real eigenvalues, and the unshifted iteration still does nothing, because only the moduli matter and they are equal.
5. A shift repairs it. Take `sigma = 1`: `P − I = [[−1, 1], [1, −1]]`. First column `(−1, 1)`, length `sqrt(2)`, `q_1 = (−1, 1)/sqrt(2)`.
6. `r_12 = q_1 · (1, −1) = (−1 − 1)/sqrt(2) = −sqrt(2)`.
7. `w = (1, −1) − (−sqrt(2)) (−1, 1)/sqrt(2) = (1, −1) + (−1, 1) = (0, 0)`. So `r_22 = 0`: the shifted matrix is singular, because the shift is an eigenvalue. Choose `q_2 = (1, 1)/sqrt(2)`, a unit vector orthogonal to `q_1`.
8. `R = [[sqrt(2), −sqrt(2)], [0, 0]]`, `Q = (1/sqrt(2)) [[−1, 1], [1, 1]]`.
9. `R Q = (1/sqrt(2)) [[sqrt(2)·(−1) + (−sqrt(2))·1, sqrt(2)·1 + (−sqrt(2))·1], [0, 0]] = [[−2, 0], [0, 0]]`.
10. Add the shift back: `[[−2 + 1, 0], [0, 0 + 1]] = [[−1, 0], [0, 1]]`. Diagonal after one step, with the eigenvalues `−1` and `1` on it.

*The missing overlap.* `A = diag(1, 3)`.

1. `a_1 = (1, 0)`: `r_11 = 1`, `q_1 = (1, 0)`. `r_12 = 0`. `w = (0, 3)`, `r_22 = 3`, `q_2 = (0, 1)`.
2. `Q = I`, `R = A`, `R Q = A`. Nothing moves.
3. The eigenvector for the larger eigenvalue 3 is `(0, 1)`. The start `e_1 = (1, 0)` has component `0` along it. So `C_1 = 0`, and powers of `A` applied to `e_1` stay on the eigenvector for 1 for ever.

**In Python, line by line.** The snippet uses NumPy with complex numbers so that `diag(3i, 1)` can run. Python writes the imaginary unit as `j`: `3j` is `3i`.

<!-- run:078-07 -->
```python
import numpy as np


def qr_positive(M):
    """Full QR with the diagonal of R made real and nonnegative (the lesson's convention)."""
    Q, R = np.linalg.qr(M)
    d = np.diag(R)
    size = np.abs(d)
    phase = np.where(size > 0, d / np.where(size > 0, size, 1), 1)
    return Q * phase, np.conj(phase)[:, None] * R      # the product Q R is unchanged


def fmt(z):
    """A complex number as short text: 3, -1, 2i, 0.707."""
    z = complex(z)
    re, im = round(z.real, 3) + 0.0, round(z.imag, 3) + 0.0
    if im == 0:
        return f"{re:g}"
    if re == 0:
        return f"{im:g}i"
    return f"{re:g}{im:+g}i"


def run(name, A, steps):
    Ak = np.array(A, dtype=complex)
    U = np.eye(2, dtype=complex)
    for _ in range(steps):
        Q, R = qr_positive(Ak)
        Ak = R @ Q
        U = U @ Q
    moduli = sorted((abs(x) for x in np.linalg.eigvals(np.array(A, dtype=complex))), reverse=True)
    print(name)
    print("   eigenvalue moduli:", [f"{m:g}" for m in moduli])
    print(f"   A after {steps} steps: [[{fmt(Ak[0, 0])}, {fmt(Ak[0, 1])}], [{fmt(Ak[1, 0])}, {fmt(Ak[1, 1])}]]"
          f"   |below-diagonal| = {abs(Ak[1, 0]):.3e}")
    print(f"   first column of U after {steps} steps: ({fmt(U[0, 0])}, {fmt(U[1, 0])})")


run("1. [[2,1],[1,2]]: every premise holds", [[2, 1], [1, 2]], 40)
run("2. quarter turn [[0,-1],[1,0]]: equal moduli", [[0, -1], [1, 0]], 40)
run("3. swap [[0,1],[1,0]]: symmetric, equal moduli", [[0, 1], [1, 0]], 40)
run("4. diag(1,3): gap present, no overlap with the leading eigenvector", [[1, 0], [0, 3]], 40)
run("5. diag(1,3) with 1e-10 placed off the diagonal", [[1, 1e-10], [1e-10, 3]], 40)
run("6. diag(3i,1) after 40 steps", [[3j, 0], [0, 1]], 40)
run("7. diag(3i,1) after 41 steps", [[3j, 0], [0, 1]], 41)
```
<!-- out:078-07 -->
```text
1. [[2,1],[1,2]]: every premise holds
   eigenvalue moduli: ['3', '1']
   A after 40 steps: [[3, 0], [0, 1]]   |below-diagonal| = 1.645e-19
   first column of U after 40 steps: (0.707, 0.707)
2. quarter turn [[0,-1],[1,0]]: equal moduli
   eigenvalue moduli: ['1', '1']
   A after 40 steps: [[0, -1], [1, 0]]   |below-diagonal| = 1.000e+00
   first column of U after 40 steps: (1, 0)
3. swap [[0,1],[1,0]]: symmetric, equal moduli
   eigenvalue moduli: ['1', '1']
   A after 40 steps: [[0, 1], [1, 0]]   |below-diagonal| = 1.000e+00
   first column of U after 40 steps: (1, 0)
4. diag(1,3): gap present, no overlap with the leading eigenvector
   eigenvalue moduli: ['3', '1']
   A after 40 steps: [[1, 0], [0, 3]]   |below-diagonal| = 0.000e+00
   first column of U after 40 steps: (1, 0)
5. diag(1,3) with 1e-10 placed off the diagonal
   eigenvalue moduli: ['3', '1']
   A after 40 steps: [[3, 0], [0, 1]]   |below-diagonal| = 3.290e-09
   first column of U after 40 steps: (0, 1)
6. diag(3i,1) after 40 steps
   eigenvalue moduli: ['3', '1']
   A after 40 steps: [[3i, 0], [0, 1]]   |below-diagonal| = 0.000e+00
   first column of U after 40 steps: (1, 0)
7. diag(3i,1) after 41 steps
   eigenvalue moduli: ['3', '1']
   A after 41 steps: [[3i, 0], [0, 1]]   |below-diagonal| = 0.000e+00
   first column of U after 41 steps: (1i, 0)
```

- `qr_positive` repairs the factors so that the diagonal of `R` is real and not negative. `phase` is `d/|d|` for each nonzero diagonal entry `d` of `R` (a complex number of modulus 1) and `1` for a zero entry. Columns of `Q` are multiplied by `phase` and rows of `R` by its conjugate, which leaves `Q R` unchanged. As with `signs[:, None]` in section 2, `np.conj(phase)[:, None]` has shape `(n, 1)`: it scales rows. `Q * phase` uses shape `(n,)` to scale columns. The conjugate is needed because a unit phase times its conjugate is 1.
- `fmt` turns a complex number into short text. Adding `0.0` after rounding turns a negative zero into zero.
- `run` does the stated number of steps, accumulating `U`, then prints the moduli of the eigenvalues (from `np.linalg.eigvals`), the final matrix, the size of its below-diagonal entry, and the first column of `U`.
- Case 1 converges: below-diagonal `1.645e-19`, first column `(0.707, 0.707)`, the eigenvector `(1, 1)/sqrt(2)`.
- Cases 2 and 3 have moduli `['1', '1']` and a below-diagonal entry still equal to 1 after 40 steps.
- Case 4 stays at `[[1, 0], [0, 3]]`. Case 5 is the same matrix with `1e-10` placed in the two off-diagonal positions. Now the start has a component of size about `1e-10` along the leading eigenvector, and after 40 steps the matrix rounds to `[[3, 0], [0, 1]]` at three decimal places. Its below-diagonal entry still has magnitude `3.290e-09`: the run is approaching the ordered target. The missing-overlap failure holds only when the overlap is exactly zero.
- Cases 6 and 7: the matrix `diag(3i, 1)` never changes, and the first column of `U` is `(1, 0)` after 40 steps and `(1i, 0)` after 41. `U_k = diag(i^k, 1)`: `i^40 = 1`, `i^41 = i`. The column never settles; its projector `diag(1, 0)` never moves.

**Picture.** Look first at the two flat lines at height 1 (red squares and orange crosses, drawn on top of each other): the quarter turn and the swap. Their below-diagonal entry is 1 at every step. Next the blue circles: after the early steps, nearly straight descent with ratios approaching 1/3, crossing the grey line that marks the round-off level of `float64`. Last the green triangles, the perturbed `diag(1, 3)`: the coupling starts at `1e-10`, initially grows with ratios near 3 while the component along the leading eigenvector takes over, reaches about 1 around step 21, and then decays with ratios approaching `1/3`. Conclude: equal moduli can stop the method, as the two stalled examples show, while a tiny overlap delays it by a number of steps that can be predicted, `log(1e10)/log(3) ≈ 21`.

![Log-scale plot of the below-diagonal entry against the step number for four matrices: one falls steadily, two stay at one, and one rises and then falls](../../figures/078_failures.png)

**A limit of these examples.** Equal moduli do not force stalling. Take `[[2,1,0],[1,2,0],[0,0,1]]`, whose eigenvalues are 3, 1, 1. Positive-diagonal QR preserves the blocks. Its first iterate is `[[14/5,3/5,0],[3/5,6/5,0],[0,0,1]]`, and the leading 2-by-2 block converges by the earlier calculation. The limit is `diag(3,1,1)`, despite the repeated modulus.

**Common mistake.** Treating "the eigenvalues are preserved at every step" as evidence that the iteration is converging. Cases 2 and 3 preserve trace, determinant and eigenvalues perfectly and make no progress. A second form of the same mistake: treating a diagonal `A_k` as "converged to the ordered eigenvalues". Case 4 is diagonal from the start and has the smaller eigenvalue first. To notice either one, print the below-diagonal entry over several steps (is it shrinking?) and print the diagonal (is it in the order the claim says?). A shift repairs the stalled examples in the hand calculation above; section 8 treats shifts.

**Why a researcher cares.** Real matrices with complex-conjugate eigenvalue pairs are common: a rotation, a recurrent weight matrix, the Jacobian of a dynamical system. For those, the honest end state of a real method is a block triangular matrix with 2-by-2 blocks on the diagonal (the real Schur form of lesson 077), and LAPACK's `DHSEQR` documents its result as "upper quasi-triangular" for that reason. Reporting "did not converge" for such a block, or reporting "converged" for a stalled run, are both errors of the kind this section trains against. A method that stalls without an error message is a general hazard in numerical work, and the defence is the same everywhere: plot the quantity that should shrink.

## 6. Upper Hessenberg structure

A square H is upper Hessenberg when entries strictly below its first subdiagonal vanish: h_ij=0 whenever i>j+1. Upper triangular is a stronger condition. A dense QR step on a large matrix would do work that can be avoided after a structural reduction, but we establish the exact structure before making any operation-count or floating-point promise.

### Exact reduction by embedded reflectors

At column k, where 1≤k≤n−2, choose a complex reflector on rows k+1,...,n to send the column tail to a multiple of its first coordinate. Embed it as W_k=diag(I_k,H_tail). Replace the current matrix B by

`B_new=W_k* B W_k`.

The left multiplication annihilates rows k+2,...,n of column k. Right multiplication fixes column k because W_k e_k=e_k. For an earlier column l<k, its entries in rows k+1,...,n are already zero: its possible lowest nonzero row is l+1≤k. The left multiplication mixes only these zero entries, and the right multiplication fixes every column l≤k. Therefore all earlier Hessenberg zeros survive. Starting with no earlier columns, induction reaches an upper Hessenberg matrix after at most n−2 stages. Each W_k is unitary, so right accumulation retains a unitary similarity to the original A.

For n≤2 every matrix is already upper Hessenberg. A zero column tail uses the identity reflector, not a division by zero. The result is structural; it is not a Schur form and need not have small subdiagonals.

### A specified QR policy preserves Hessenberg form

For upper Hessenberg H, choose QR by consecutive adjacent reflectors, each acting only on coordinates j,j+1, for j=1,...,n−1, followed by any required scalar unit phase. At step j the active column has support only in these two coordinates below the earlier eliminated entries. The previous left adjacent operations cannot have introduced an entry below row j+1 into this column: the operation at l<j mixes only rows l,l+1≤j. Eliminate its lower entry by the exact complex reflector. If both active entries vanish, choose the identity on that pair. Thus the declared policy applies even on singular H.

The product Q=H_1 H_2 ... H_{n−1} D_scalar is itself upper Hessenberg. To see this, apply it to e_j from right to left. Factors with index l>j fix e_j; the jth factor can reach row j+1; earlier factors touch no row larger than j+1. The scalar final phase does not change support. Thus q_ij=0 for i>j+1. R is upper triangular, and

`(RQ)_{ij}=Σ_{l=i}^n r_il q_lj=0` whenever `i>j+1`.

Consequently the reversed matrix is upper Hessenberg. Adding sigma I in a shifted step preserves this pattern too.

The policy matters on singular input. Let H=diag(0,0,1), and choose another valid full QR with

`Q=[[3/5,0,4/5],[0,1,0],[−4/5,0,3/5]]`.

Then R=Q*H has only its third column nonzero, namely (−4/5,0,3/5), so R is upper triangular and H=QR. But RQ=Q*H Q has entry (3,1)=−12/25, violating upper Hessenberg form. This is a valid singular QR with an unrestricted completion. It does not follow the adjacent policy. Shape preservation must be stated with the factor-selection policy, not with the words “any QR.”

### Step by step: making the Hessenberg zeros and keeping them

This part performs the reduction to Hessenberg form by hand on a 3-by-3 matrix, then shows which kind of QR step keeps the zeros and which does not.

#### Idea 1: what "upper Hessenberg" means

**Say it aloud.** Read `h_ij = 0 whenever i > j + 1` as "h sub i j is zero whenever i is greater than j plus one". By meaning: "every entry more than one row below the diagonal is zero; the diagonal and the one line of entries directly under it may be anything". That line under the diagonal is the **first subdiagonal**: the entries `h_21, h_32, ..., h_{n,n−1}`. Do not say "Hessenberg means almost diagonal": everything above the diagonal may be nonzero.

**How to think about it.**

1. *What kind of statement is it?* A statement about positions, not about sizes. A Hessenberg matrix can have large subdiagonal entries.
2. *Smallest example?* For `n = 3` exactly one entry is forced to zero, the corner `h_31`. For `n ≤ 2` no entry is forced, so every matrix qualifies.
3. *How does it relate to triangular?* Upper triangular means zero for `i > j`. Hessenberg allows one more line. Upper triangular implies Hessenberg, not the reverse.
4. *What happens with symmetry?* A symmetric Hessenberg matrix is zero above the first superdiagonal too, by reflection. Only three lines remain: it is **tridiagonal**.
5. *Why want it?* A QR step on a full matrix must create `n(n−1)/2` zeros below the diagonal. A QR step on a Hessenberg matrix must create only `n − 1`, one per column. And the eigenvalue iteration will try to shrink only the `n − 1` subdiagonal entries.

#### Idea 2: the reduction, one reflector

**Say it aloud.** Read `B_new = W_k* B W_k` as "B new equals W sub k adjoint times B times W sub k". By meaning: "apply the same reflector from both sides, so the result is similar to B; the left factor makes the zeros and the right factor must not destroy them".

**How to think about it.** Why not reflect the whole first column and make the matrix triangular in one pass? Because the reflector must be applied on the right as well, to keep a similarity. A reflector that mixes row 1 would, on the right, mix column 1 into the other columns and refill the zeros. A reflector that acts only on rows `2, ..., n` leaves column 1 alone when it is applied on the right. That is why this direct, finite stage stops at Hessenberg form, one line short of triangular. Shrinking the remaining subdiagonal line is the work of the iteration.

**By hand, every step.** `A = [[4, 3, 4], [3, 2, 1], [4, 1, 6]]`. Here `n = 3`, so one stage (`k = 1`) is needed. A **reflector** (lesson 067) is `I − 2 v v^T/(v^T v)`: the mirror image across the plane perpendicular to `v`.

1. Tail of column 1 (rows 2 and 3): `x = (3, 4)`.
2. Its length: `sqrt(9 + 16) = 5`.
3. Reflector vector: `v = x + 5 e_1 = (3 + 5, 4) = (8, 4)`. (Add the length to the first entry, with the sign of that entry, so that no subtraction of nearly equal numbers occurs; lesson 067.)
4. `v^T v = 64 + 16 = 80`.
5. `v v^T = [[64, 32], [32, 16]]`, and `2 v v^T / 80 = [[8/5, 4/5], [4/5, 2/5]]`.
6. `H_tail = I − that = [[1 − 8/5, −4/5], [−4/5, 1 − 2/5]] = [[−3/5, −4/5], [−4/5, 3/5]]`.
7. Check what it does to the tail: `H_tail (3, 4) = (−9/5 − 16/5, −12/5 + 12/5) = (−5, 0)`. The second entry is now 0 and the length 5 is kept.
8. Embed it: `W = [[1, 0, 0], [0, −3/5, −4/5], [0, −4/5, 3/5]]`. It leaves coordinate 1 alone. It is symmetric, so `W^T = W`.
9. Left multiplication `W^T A` mixes rows 2 and 3 and leaves row 1 as it is.
   - New row 2: `(−3/5)(3, 2, 1) + (−4/5)(4, 1, 6) = (−9/5 − 16/5, −6/5 − 4/5, −3/5 − 24/5) = (−5, −2, −27/5)`.
   - New row 3: `(−4/5)(3, 2, 1) + (3/5)(4, 1, 6) = (−12/5 + 12/5, −8/5 + 3/5, −4/5 + 18/5) = (0, −1, 14/5)`.
   - So `W^T A = [[4, 3, 4], [−5, −2, −27/5], [0, −1, 14/5]]`. The corner entry `(3, 1)` is 0.
10. Right multiplication by `W` mixes columns 2 and 3 and leaves column 1, `(4, −5, 0)`, as it is. The zero survives.
    - New column 2: `(−3/5)·(3, −2, −1) + (−4/5)·(4, −27/5, 14/5) = (−9/5 − 16/5, 6/5 + 108/25, 3/5 − 56/25) = (−5, 138/25, −41/25)`.
    - New column 3: `(−4/5)·(3, −2, −1) + (3/5)·(4, −27/5, 14/5) = (−12/5 + 12/5, 8/5 − 81/25, 4/5 + 42/25) = (0, −41/25, 62/25)`.
11. Result: `W^T A W = [[4, −5, 0], [−5, 138/25, −41/25], [0, −41/25, 62/25]]`.
12. Check by a different route: the trace must be unchanged. Before: `4 + 2 + 6 = 12`. After: `4 + 138/25 + 62/25 = 4 + 200/25 = 12`.

The input was symmetric, the result is symmetric, and it is Hessenberg; so it is tridiagonal, as Idea 1 predicted. The entry `(1, 3)` became 0 without being targeted.

**In Python, line by line.** The same reduction in exact fractions, plain Python.

<!-- run:078-08 -->
```python
from fractions import Fraction as F


def matmul(X, Y):
    return [[sum(X[i][l] * Y[l][j] for l in range(len(Y))) for j in range(len(Y[0]))] for i in range(len(X))]


def transpose(X):
    return [[X[j][i] for j in range(len(X))] for i in range(len(X[0]))]


def show(name, M):
    print(name)
    for row in M:
        print("   ", "  ".join(f"{str(x):>8s}" for x in row))


A = [[F(4), F(3), F(4)], [F(3), F(2), F(1)], [F(4), F(1), F(6)]]

# Reflector for the tail (3, 4) of column 1. Its length is 5. v = tail + 5 e_1 = (8, 4).
v = [F(8), F(4)]
vv = v[0] * v[0] + v[1] * v[1]
Ht = [[(1 if i == j else 0) - 2 * v[i] * v[j] / vv for j in range(2)] for i in range(2)]
show("tail reflector", Ht)
print("tail reflector times (3, 4):", [str(Ht[i][0] * 3 + Ht[i][1] * 4) for i in range(2)])

W = [[F(1), F(0), F(0)], [F(0), Ht[0][0], Ht[0][1]], [F(0), Ht[1][0], Ht[1][1]]]
left = matmul(transpose(W), A)
show("W^T A (rows 2 and 3 mixed)", left)
H = matmul(left, W)
show("W^T A W (then columns 2 and 3 mixed)", H)
print("entry (3,1) is zero:", H[2][0] == 0)
print("trace before", A[0][0] + A[1][1] + A[2][2], " trace after", H[0][0] + H[1][1] + H[2][2])
```
<!-- out:078-08 -->
```text
tail reflector
        -3/5      -4/5
        -4/5       3/5
tail reflector times (3, 4): ['-5', '0']
W^T A (rows 2 and 3 mixed)
           4         3         4
          -5        -2     -27/5
           0        -1      14/5
W^T A W (then columns 2 and 3 mixed)
           4        -5         0
          -5    138/25    -41/25
           0    -41/25     62/25
entry (3,1) is zero: True
trace before 12  trace after 12
```

- `F` is a short name for `Fraction`. `matmul` and `transpose` work for any sizes; `show` prints a matrix in aligned columns.
- `v = [F(8), F(4)]` and `vv = 80` are steps 3 and 4. The list comprehension for `Ht` writes `I − 2 v v^T/(v^T v)` entry by entry: `(1 if i == j else 0)` is the identity entry.
- The printed check `['-5', '0']` is step 7.
- `W` embeds `Ht` in the lower-right corner. `left = matmul(transpose(W), A)` is step 9, `H = matmul(left, W)` is step 10.
- The last two lines confirm that entry `(3,1)` is exactly zero and that the trace is 12 before and after.

#### Idea 3: a QR step that keeps the pattern

**Say it aloud.** Read `(RQ)_{ij} = Σ_{l=i}^n r_il q_lj = 0 whenever i > j+1` as "entry i j of R Q is the sum over l from i to n of r sub i l times q sub l j, and it is zero whenever i is greater than j plus one". By meaning: "a triangular matrix times a Hessenberg matrix is Hessenberg".

**How to think about it.** Two questions. First, why does the sum start at `l = i`? Because `R` is upper triangular: `r_il = 0` for `l < i`. Second, why is every remaining term zero when `i > j + 1`? Each remaining `l` satisfies `l ≥ i > j + 1`, and `Q` is Hessenberg, so `q_lj = 0`. So everything rests on one fact: **`Q` must itself be Hessenberg**. The lesson obtains such a `Q` by a stated policy: eliminate the subdiagonal entries one at a time, each with an orthogonal matrix that touches only two neighbouring rows `j` and `j + 1`.

The lesson uses reflectors on those two rows. The snippet below uses a **plane rotation** instead, which serves the same purpose and is quicker to write. For a pair `(a, c)` with `rho = sqrt(a² + c²) > 0`, the rotation `G = [[a/rho, c/rho], [−c/rho, a/rho]]` sends `(a, c)` to `(rho, 0)`:

1. First entry: `(a/rho)·a + (c/rho)·c = (a² + c²)/rho = rho`.
2. Second entry: `(−c/rho)·a + (a/rho)·c = 0`.
3. `G` is orthogonal: its rows have length `sqrt(a² + c²)/rho = 1` and dot product `(a/rho)(−c/rho) + (c/rho)(a/rho) = 0`.

When `a = c = 0` there is nothing to eliminate and the policy uses the identity on that pair.

**In Python, line by line.** NumPy. A 4-by-4 Hessenberg matrix, the rotation policy, and then the lesson's singular counterexample.

<!-- run:078-09 -->
```python
import numpy as np

np.set_printoptions(precision=4, suppress=True)


def rotation_qr(H):
    """QR of an upper Hessenberg matrix by rotations of neighbouring rows (j, j+1) only."""
    n = len(H)
    R = H.astype(float).copy()
    Q = np.eye(n)
    for j in range(n - 1):
        a, c = R[j, j], R[j + 1, j]
        rho = np.hypot(a, c)
        if rho == 0.0:
            continue                          # both entries are zero: use the identity on this pair
        G = np.eye(n)
        G[j, j], G[j, j + 1], G[j + 1, j], G[j + 1, j + 1] = a / rho, c / rho, -c / rho, a / rho
        R = G @ R                             # rows j and j+1 are mixed; entry (j+1, j) becomes zero
        Q = Q @ G.T
    return Q, R


def below_band(M):
    """Largest |entry| strictly below the first subdiagonal."""
    n = len(M)
    return max((abs(M[i, j]) for i in range(n) for j in range(n) if i > j + 1), default=0.0)


H = np.array([[4.0, 1.0, 2.0, 3.0], [3.0, 2.0, 1.0, 5.0], [0.0, 2.0, 6.0, 1.0], [0.0, 0.0, 1.0, 3.0]])
Q, R = rotation_qr(H)
print("Q (upper Hessenberg):")
print(Q + 0.0)
print("reconstruction error |H - Q R|:", float(np.abs(H - Q @ R).max()) < 1e-14)
print("below the band, in H:", below_band(H), " in Q:", below_band(Q), " in R Q:", below_band(R @ Q))

Hs = np.diag([0.0, 0.0, 1.0])
Q, R = rotation_qr(Hs)
print("singular diag(0,0,1), rotation policy: below the band in R Q =", below_band(R @ Q))

Qbad = np.array([[0.6, 0.0, 0.8], [0.0, 1.0, 0.0], [-0.8, 0.0, 0.6]])
Rbad = Qbad.T @ Hs
print("another valid QR of diag(0,0,1): R =")
print(Rbad + 0.0)
print("Q R equals H:", bool(np.allclose(Qbad @ Rbad, Hs)), " R is upper triangular:", bool(np.allclose(np.tril(Rbad, -1), 0)))
print("entry (3,1) of R Q:", round(float((Rbad @ Qbad)[2, 0]), 4), "= -12/25 =", -12 / 25)
```
<!-- out:078-09 -->
```text
Q (upper Hessenberg):
[[ 0.8    -0.2683  0.5098 -0.1676]
 [ 0.6     0.3578 -0.6797  0.2235]
 [ 0.      0.8944  0.4248 -0.1397]
 [ 0.      0.      0.3124  0.95  ]]
reconstruction error |H - Q R|: True
below the band, in H: 0.0  in Q: 0.0  in R Q: 1.509313852872984e-16
singular diag(0,0,1), rotation policy: below the band in R Q = 0.0
another valid QR of diag(0,0,1): R =
[[ 0.   0.  -0.8]
 [ 0.   0.   0. ]
 [ 0.   0.   0.6]]
Q R equals H: True  R is upper triangular: True
entry (3,1) of R Q: -0.48 = -12/25 = -0.48
```

- `rotation_qr(H)` starts with `R` equal to a float copy of `H` and `Q` equal to the identity. For each column `j` it reads the diagonal entry `a` and the subdiagonal entry `c`, builds the rotation `G` inside an identity matrix at rows and columns `j, j+1`, and replaces `R` by `G @ R`. That mixes rows `j` and `j+1` only and makes entry `(j+1, j)` zero. `Q = Q @ G.T` collects the inverse rotations, so that `H = Q R` at the end.
- `np.hypot(a, c)` computes the length `sqrt(a² + c²)` and avoids unnecessary overflow from explicitly squaring large inputs when the length is representable. It cannot represent a length beyond the floating-point range: two inputs equal to the largest finite float64 value give `inf`. Source 10 defines the operation; the range limit was checked in Python.
- `below_band(M)` returns the largest absolute value among the entries with `i > j + 1`.
- `np.tril(M, k)` returns the lower triangle through diagonal offset `k`, replacing entries above it by zero in a copy (source 13). Offset `0` includes the main diagonal; `−1` starts one row below it, so `np.tril(Rbad, -1)` keeps only entries strictly below the main diagonal. `np.allclose(..., 0)` checks that these entries are close to zero. Offset `−2` would keep only entries below the Hessenberg band.
- The printed `Q` has zeros in positions `(3,1)`, `(4,1)`, `(4,2)`: it is upper Hessenberg, as the support argument in the lesson says.
- "below the band" is `0.0` for `H`, `0.0` for `Q`, and `1.5e-16` for `R Q`. That last number is rounding at the level of `float64`; in exact arithmetic it is zero.
- For the singular `diag(0, 0, 1)` the rotation policy gives exactly `0.0` below the band.
- `Qbad` is the lesson's other valid `Q`. The snippet confirms `Q R = H` and that `R` is upper triangular, then prints entry `(3,1)` of `R Q`: `−0.48`, which is `−12/25`. The pattern is broken.

**Picture.** Read the four grids from left to right. White boxes are zeros. Blue boxes lie on or above the diagonal. Orange boxes are the first subdiagonal, which Hessenberg form allows. Red boxes lie below it, where Hessenberg form demands zeros. Grid 1 is a full matrix with six red boxes. Grid 2 is Hessenberg: the red positions are now white. Grid 3 is the result of one QR step by rotations of neighbouring rows: the pattern is the same. Grid 4 is `diag(0, 0, 1)` after a QR step with the unrestricted `Q`: a red box with `−0.48` in the corner. Conclude: the zero pattern is kept by the stated policy, not by QR factorization as such.

![Four matrix grids showing zero patterns: full, upper Hessenberg, Hessenberg after a rotation QR step, and a broken pattern from an unrestricted factorization of a singular matrix](../../figures/078_hessenberg_pattern.png)

**Common mistake.** Stating "a QR step preserves Hessenberg form" with no condition, and then relying on a general-purpose factorization for singular input. For an invertible matrix the QR factors are fixed up to signs (or phases) of the columns of `Q`, so every valid `Q` is Hessenberg and the short statement is true. For a singular matrix some columns of `Q` are free choices, and the snippet shows a free choice that breaks the pattern, with entry `(3,1) = −0.48`. To notice the problem, measure the largest entry below the band after each step, as `below_band` does. The repair is to state and use the neighbouring-rows policy.

**Why a researcher cares.** Structure is where the speed of numerical linear algebra comes from. LAPACK's guide describes the symmetric case as: reduce the symmetric matrix to tridiagonal form, then run the iteration on the tridiagonal matrix; and the general case as: reduce to upper Hessenberg form, then reduce that to Schur form. The same idea, "spend one pass to reach a sparse pattern, then iterate cheaply while keeping the pattern", is behind many fast algorithms that a researcher will meet. An implementation that updates only the two affected rows of `R` uses about `4n` multiplications per rotation; updating the two affected columns of `Q` costs about another `4n`. With `n − 1` rotations that is work proportional to `n²`. The demonstration above instead builds full matrices and calls both `G @ R` and `Q @ G.T`. Ordinary dense multiplication counts about `2(n − 1)n³` scalar multiplications for these calls, proportional to `n⁴`; zeros in the arrays do not turn them into two-row updates. Forming the final `R @ Q` is additional work. The demonstration teaches the pattern, but does not implement the efficient updates. A method whose statement holds "for any valid factorization" on paper and whose code path depends on a particular choice is also a common source of bugs that appear only on degenerate inputs, such as a weight matrix that has lost rank.

## 7. Deflation: exact structure and measured perturbation

Suppose H is upper Hessenberg and h_{r+1,r}=0, with 1≤r<n. All lower-left block entries across that split are then zero: the only one that could have been nonzero under the Hessenberg pattern was precisely h_{r+1,r}. Thus

`H=[[B,C],[0,D]]`.

Its first r coordinate vectors span an invariant subspace. By the block triangular determinant identity from 065,

`det(tI−H)=det(tI−B)det(tI−D)`.

The spectrum is the union of the two diagonal-block spectra, with algebraic multiplicities. The upper-right C may be nonzero. This is a block split, not an assertion that both orthogonal blocks are invariant independently.

If the coupling eta=h_{r+1,r} is nonzero and a policy replaces it by zero, the edited matrix is H+E with

`E=−eta e_{r+1}e_r*`.

For a unit vector x, ||Ex||₂=|eta||x_r|≤|eta|, with equality at e_r. Exactly one entry is nonzero. Therefore

`||E||₂=||E||F=|eta|`.

If A=U H U*, the corresponding original-coordinate perturbation is Δ=U E U*. Unitary length preservation gives ||Δ||₂=||E||₂; the Frobenius norm is also preserved because summing squared column norms is preserved by left unitary multiplication and summing squared row norms is preserved by right unitary multiplication.

If H is Hermitian, deleting only one off-diagonal entry breaks Hermitian symmetry. A structure-preserving edit deletes both eta and its conjugate:

`E_H=−eta e_{r+1}e_r*−conjugate(eta)e_r e_{r+1}*`.

On the corresponding two-coordinate plane E_H²=|eta|² I, and on its complement E_H=0. Hence ||E_H||₂=|eta| and ||E_H||F=sqrt(2)|eta|. This separate formula must accompany a Hermitian deflation claim.

### The direction of a normal eigenvalue bound

Suppose the **original** A is normal, B=A+Δ, and Bx=mu x with ||x||₂=1. Then

`Ax−mu x=−Δx`, so `dist(mu,spec(A))≤||Δx||₂≤||Δ||₂`

by the accepted normal residual theorem. Thus every edited eigenvalue lies near at least one original eigenvalue. B need not be normal for this direction. To assert the reverse direction by the same argument requires that B be normal as well. Even two directional nearest-distance bounds are statements about sets; they do not, by this argument alone, match eigenvalues by index or preserve the count inside each overlapping neighborhood.

For arbitrary nonnormal input, consider

`H=[[0,M],[eta,0]]`, with real `M>0`, `eta>0`.

Its characteristic polynomial is t²−M eta, so its eigenvalues are ±sqrt(M eta). Deleting eta costs operator norm eta and leaves a nilpotent matrix with both eigenvalues zero. For M=1 and eta=10^{-8}, the movement is 10^{-4}, much larger than 10^{-8}. This exact example invalidates an unrestricted eigenvalue-movement bound equal to the deflation size. It does not invalidate the perturbation norm calculation.

### Step by step: splitting the problem, and what a small entry does and does not license

**Deflation** is the step that turns one eigenvalue problem into two smaller ones. This part separates the exact case (an entry that is zero) from the practical case (an entry that is small and is replaced by zero), computes the size of that replacement, and runs a complete deflating iteration on a 3-by-3 matrix.

#### Idea 1: an exact zero splits the characteristic polynomial

**Say it aloud.** Read `H = [[B, C], [0, D]]` as "H is the block matrix with B and C in the top row and zero and D in the bottom row". By meaning: "the first input coordinates cannot feed into the last output coordinates; the last inputs may still feed into the first outputs through C". Read `det(tI − H) = det(tI − B) det(tI − D)` as "the characteristic polynomial of H is the product of the characteristic polynomials of B and D". By meaning: "the eigenvalues of H are those of B together with those of D".

**How to think about it.**

1. *What kind of object is each block?* `B` is `r`-by-`r`, `D` is `(n−r)`-by-`(n−r)`, both square. `C` is `r`-by-`(n−r)` and need not be square.
2. *Why is the whole lower-left block zero when only one entry was assumed zero?* In a Hessenberg matrix the lower-left block touches the first subdiagonal in exactly one position, its top-right corner `h_{r+1,r}`. Every other position in that block is more than one row below the diagonal, so it was already zero.
3. *What does `C` do?* Block multiplication gives `H(x, y) = (Bx + Cy, Dy)`. So `C` sends the last input coordinates into the first output coordinates. It does not affect the eigenvalues, but it does affect the eigenvectors.
4. *What is it not saying?* It does not say the last `n − r` coordinate vectors span an invariant subspace. Only the first `r` do.

**By hand, every step.** `H = [[2, 1, 5], [1, 2, 7], [0, 0, 4]]`, with `r = 2`: `B = [[2, 1], [1, 2]]`, `C = (5, 7)` as a column, `D = [4]`, and `h_32 = 0`.

1. `tI − H = [[t − 2, −1, −5], [−1, t − 2, −7], [0, 0, t − 4]]`.
2. Expand the determinant along the last row, which has one nonzero entry: `det(tI − H) = (t − 4) · det [[t − 2, −1], [−1, t − 2]]`. (Cofactor expansion; the sign for position `(3,3)` is `+`.)
3. `det [[t − 2, −1], [−1, t − 2]] = (t − 2)² − 1 = t² − 4t + 3 = (t − 3)(t − 1)`.
4. So `det(tI − H) = (t − 4)(t − 3)(t − 1)`. Eigenvalues: 3 and 1 from `B`, and 4 from `D`. The numbers 5 and 7 in `C` never entered.
5. Invariant subspace check: `H e_1 = (2, 1, 0)` and `H e_2 = (1, 2, 0)`. Both have third coordinate 0, so `H` maps `span(e_1, e_2)` into itself.
6. The complement is not invariant: `H e_3 = (5, 7, 4)`, which is not a multiple of `e_3`. The eigenvector for 4 is not `e_3`; `C` bends it.

#### Idea 2: replacing a small entry by zero is a perturbation with a known size

**Say it aloud.** Read `E = −eta e_{r+1} e_r*` as "E equals minus eta times e sub r plus one times e sub r adjoint". By meaning: "the matrix that is zero everywhere except for minus eta in row r plus one, column r; adding it to H erases that one entry". Read `||E||₂ = ||E||F = |eta|` as "the operator two norm of E and the Frobenius norm of E both equal the modulus of eta".

**How to think about it.** Keep three statements apart; they are often merged into one sentence that is false.

1. *The edit has size `|eta|`.* Always true. It is arithmetic.
2. *Every eigenvalue of the edited matrix lies within `|eta|` of some eigenvalue of the original.* True when the original matrix is normal (the residual theorem of lesson 075). Not true in general.
3. *The eigenvalues moved by at most `|eta|`, matched one to one.* Not given by this argument, even for normal matrices.

**A correction to the text above.** The family introduced as a nonnormal example includes a normal case. For `H = [[0,M],[eta,0]]` with positive `M` and `eta`, `H H^T − H^T H = diag(M² − eta², eta² − M²)`. It is nonnormal unless `M = eta`. The small-coupling example has `M != eta`.

For a symmetric (or Hermitian) matrix there is one more point. Erasing only the entry below the diagonal leaves its mirror image above the diagonal, and the matrix is no longer symmetric. The edit that keeps symmetry erases both.

**By hand, every step.** Three small calculations.

*The size of a one-sided edit*, with `eta = 3/100`, `n = 2`, `r = 1`.

1. `E = [[0, 0], [−3/100, 0]]`.
2. For `x = (x_1, x_2)`: `E x = (0, −(3/100) x_1)`. Its length is `(3/100)|x_1|`.
3. Over unit vectors, `|x_1| ≤ 1`, with equality at `x = e_1`. So `||E||₂ = 3/100`.
4. Frobenius norm: `sqrt(0 + 0 + (3/100)² + 0) = 3/100`. Equal, because `E` has one nonzero entry.

*The size of a paired edit.*

1. `E_H = [[0, −3/100], [−3/100, 0]]`.
2. `E_H² = [[9/10000, 0], [0, 9/10000]] = (3/100)² I`.
3. `E_H` is symmetric and its square is `(3/100)² I`, so its eigenvalues are `±3/100` and `||E_H||₂ = 3/100`.
4. Frobenius norm: `sqrt(2 · 9/10000) = sqrt(2) · 3/100`. Larger by the factor `sqrt(2)`, because there are two nonzero entries.

*A nonnormal matrix where a small edit moves the eigenvalues a lot.* `H = [[0, 4], [1/100, 0]]`.

1. Characteristic polynomial: `t² − (0)t + (0·0 − 4·(1/100)) = t² − 1/25`. Eigenvalues `±1/5`.
2. Erase the `1/100`: the matrix `[[0, 4], [0, 0]]` is triangular with diagonal `(0, 0)`. Both eigenvalues are 0.
3. Edit size: `1/100`. Movement of each eigenvalue: `1/5`. Ratio: `(1/5)/(1/100) = 20`.
4. Normality test: `H H^T = [[16, 0], [0, 1/10000]]` and `H^T H = [[1/10000, 0], [0, 16]]`. They differ, so `H` is not normal, and statement 2 above gives no bound.
5. Compare the symmetric matrix `S = [[0, 1/100], [1/100, 0]]`: eigenvalues `±1/100`; after the paired edit both are 0; movement `1/100`, exactly the edit size.

**In Python, line by line.** First the two-by-two comparison in NumPy, with the lesson's values `M = 1` and `eta = 1e-8`.

<!-- run:078-11 -->
```python
import numpy as np

M, eta = 1.0, 1e-8

H = np.array([[0.0, M], [eta, 0.0]])            # not normal
H_edit = np.array([[0.0, M], [0.0, 0.0]])
print("nonnormal H:   edit size", eta)
print("   eigenvalues before:", np.sort(np.linalg.eigvals(H).real).tolist())
print("   eigenvalues after: ", np.linalg.eigvals(H_edit).real.tolist())
print("   movement:", float(np.abs(np.linalg.eigvals(H)).max()), " movement / edit size:",
      round(float(np.abs(np.linalg.eigvals(H)).max()) / eta))
print("   H H^T =", (H @ H.T).tolist(), "  H^T H =", (H.T @ H).tolist())

S = np.array([[0.0, eta], [eta, 0.0]])          # symmetric, so normal; delete both couplings
S_edit = np.zeros((2, 2))
print("symmetric S:   paired edit, operator norm", float(np.linalg.norm(S - S_edit, 2)))
print("   eigenvalues before:", np.linalg.eigvalsh(S).tolist())
print("   eigenvalues after: ", np.linalg.eigvalsh(S_edit).tolist())
print("   movement:", float(np.abs(np.linalg.eigvalsh(S)).max()), " movement / edit size:",
      round(float(np.abs(np.linalg.eigvalsh(S)).max()) / eta))
```
<!-- out:078-11 -->
```text
nonnormal H:   edit size 1e-08
   eigenvalues before: [-0.0001, 0.0001]
   eigenvalues after:  [0.0, 0.0]
   movement: 0.0001  movement / edit size: 10000
   H H^T = [[1.0, 0.0], [0.0, 1.0000000000000001e-16]]   H^T H = [[1.0000000000000001e-16, 0.0], [0.0, 1.0]]
symmetric S:   paired edit, operator norm 1e-08
   eigenvalues before: [-1e-08, 1e-08]
   eigenvalues after:  [0.0, 0.0]
   movement: 1e-08  movement / edit size: 1
```

- `H` is not symmetric, so its eigenvalues come from the general routine `np.linalg.eigvals`; `.real` drops the zero imaginary parts.
- For `H`, the edit has size `1e-08` and the eigenvalues move from `±0.0001` to `0`: movement divided by edit size is `10000`.
- The two products `H @ H.T` and `H.T @ H` are printed to show that they differ: `H` is not normal.
- `S` is symmetric, so `np.linalg.eigvalsh` (the routine for symmetric matrices) applies. `np.linalg.norm(..., 2)` is the operator two norm. The movement divided by the edit size is `1`.

Now a complete run: shifted QR steps on a symmetric tridiagonal 3-by-3 matrix, with a declared threshold, deflating when the last coupling passes the test. The shift used is the "nearest block root" of section 8; here it is a tool, explained in the next section. The exact eigenvalues of `T = [[2, 1, 0], [1, 3, 1], [0, 1, 4]]` are `3 − sqrt(3)`, `3` and `3 + sqrt(3)`. Here is the characteristic polynomial calculation.

1. Expand `det(tI − T)` along its first row: `(t − 2)((t − 3)(t − 4) − 1) − (t − 4)`. The last term comes from the off-diagonal cofactor.
2. Multiply the inner factors: `(t − 3)(t − 4) − 1 = t² − 7t + 11`.
3. Distribute `t − 2`: `(t − 2)(t² − 7t + 11) = t³ − 7t² + 11t − 2t² + 14t − 22 = t³ − 9t² + 25t − 22`.
4. Subtract `t − 4`: the polynomial is `t³ − 9t² + 24t − 18`.
5. Its value at `t = 3` is `27 − 81 + 72 − 18 = 0`, so `t − 3` is a factor. Dividing gives `t² − 6t + 6`. Check by multiplying: `(t − 3)(t² − 6t + 6) = t³ − 9t² + 24t − 18`.
6. Complete the square: `t² − 6t + 6 = (t − 3)² − 3`. Its roots are `3 ± sqrt(3)`; the first factor gives the remaining root `3`.

<!-- run:078-10 -->
```python
import math

import numpy as np

T = np.array([[2.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 4.0]])
TAU = 1e-12                                    # declared threshold factor


def nearest_block_root(a, b, d):
    """Root of [[a, b], [b, d]] nearest d; the lower root on a tie (the lesson's section 8)."""
    delta = (a - d) / 2
    rho = math.hypot(delta, b)
    if rho + abs(delta) == 0.0:
        return d
    sign = 1.0 if delta >= 0 else -1.0
    return d - sign * b * b / (rho + abs(delta))


def shifted_step(M, sigma):
    Q, R = np.linalg.qr(M - sigma * np.eye(len(M)))
    return R @ Q + sigma * np.eye(len(M))


found = []
active = T.copy()
step = 0
while len(active) > 1:
    n = len(active)
    coupling = np.linalg.norm(active[n - 1, : n - 1])  # whole last row left of the diagonal
    limit = TAU * (abs(active[n - 2, n - 2]) + abs(active[n - 1, n - 1]))
    if coupling <= limit:
        print(f"   deflate: row norm {coupling:.3e} <= limit {limit:.3e}; accept {active[n - 1, n - 1]:.12f}; "
              f"one-sided edit size {coupling:.3e}")
        found.append(active[n - 1, n - 1])
        active = active[: n - 1, : n - 1]      # keep the leading block and go on with it
        continue
    sigma = nearest_block_root(active[n - 2, n - 2], active[n - 1, n - 2], active[n - 1, n - 1])
    active = shifted_step(active, sigma)
    step += 1
    print(f"step {step}: size {n}, shift {sigma:.12f}, last coupling {abs(active[n - 1, n - 2]):.3e}")
found.append(active[0, 0])

print("found:   ", [f"{x:.12f}" for x in sorted(found)])
print("expected:", [f"{x:.12f}" for x in (3 - math.sqrt(3), 3.0, 3 + math.sqrt(3))])

plain = T.copy()
count = 0
while np.linalg.norm(plain[2, :2]) > TAU * (abs(plain[1, 1]) + abs(plain[2, 2])):
    Q, R = np.linalg.qr(plain)
    plain = R @ Q
    count += 1
print("unshifted steps before the first deflation:", count)
```
<!-- out:078-10 -->
```text
step 1: size 3, shift 4.618033988750, last coupling 9.451e-02
step 2: size 3, shift 4.731820361205, last coupling 1.207e-05
step 3: size 3, shift 4.732050807568, last coupling 8.272e-18
   deflate: row norm 8.272e-18 <= limit 7.719e-12; accept 4.732050807569; one-sided edit size 8.272e-18
step 4: size 2, shift 3.000000000000, last coupling 6.135e-18
   deflate: row norm 6.135e-18 <= limit 4.268e-12; accept 3.000000000000; one-sided edit size 6.135e-18
found:    ['1.267949192431', '3.000000000000', '4.732050807569']
expected: ['1.267949192431', '3.000000000000', '4.732050807569']
unshifted steps before the first deflation: 33
```

- `TAU = 1e-12` is the declared threshold factor. The threshold is `TAU · (|diagonal above| + |diagonal below|)`. This dense implementation tests the norm of the whole last row left of the diagonal. On an exact Hessenberg matrix that norm is just the last coupling; after rounding it also includes entries below the band.
- `nearest_block_root(a, b, d)` returns the eigenvalue of the symmetric matrix `[[a, b], [b, d]]` closest to `d`, in the rationalized form of section 8. If rounding has broken symmetry, this is a symmetric surrogate built from the stored lower triangle, not the exact trailing block.
- `shifted_step(M, sigma)` is one shifted QR step with the shift added back.
- `active` is the block still being worked on. The `while` loop runs until it has size 1.
- Inside the loop, `coupling` is the norm of the last row left of the diagonal and `limit` is its threshold. If the test passes, `deflate:` prints that norm, the limit, the accepted eigenvalue estimate and the one-sided edit norm. Deleting that row segment makes the matrix block upper triangular; its operator edit norm is the row norm. The upper-right column is retained conceptually as `C`, while the extracted eigenvalue estimate is stored; and `active = active[: n - 1, : n - 1]` keeps the leading block. Otherwise one shifted step is done and printed.
- Read the output: after steps 1, 2, 3 the last coupling is `9.451e-02`, `1.207e-05`, `8.272e-18`. The third is below the limit `7.719e-12`, so the problem splits and `4.732050807569` is accepted. One more step on the 2-by-2 block brings its coupling to `6.135e-18`, and `3.000000000000` is accepted. The remaining 1-by-1 block is the third eigenvalue.
- `found` and `expected` agree to all twelve printed decimals.
- The last lines repeat the first deflation with no shift: it takes 33 steps to pass the same test, against 3 with the shift.

What the run does and does not show. The input is exactly symmetric, but the stored matrices after dense floating-point QR steps need not be. At the first split, the stored `(1,3)` entry is about `7.65e−17` while `(3,1)` is zero; the exact normality test on those stored values fails. The printed size belongs to the one-sided row deletion. Deleting both the stored last row and last column would instead have operator norm about `8.14e−17`. For an exactly symmetric pre-edit matrix, a paired deletion of one coupling `eta` has operator norm `|eta|` and permits statement 2. This run has not established those exact premises, so the small edit alone does not certify eigenvalue error. Agreement with the exact values is an observation for this matrix. The threshold rule itself is a declared policy, as the lesson says, not a theorem about eigenvalue error.

**Picture.** Left panel: the horizontal axis counts shifted steps; the vertical axis is the size of a coupling on a log scale. Red circles are `|t_32|`, the coupling between the last row and the rest. It falls from 1 to below the grey threshold line in three steps, and the first green dotted line marks the split from size 3 to size 2. Blue squares are `|t_21|`, the coupling inside the leading block; it barely moves during the first three steps, because the shift is aimed at the last row, and then falls below the threshold in one step once the work moves to the 2-by-2 block. Right panel: the shape of the matrix after the first split. The white boxes are the zeros that separate the block `B` from the entry `D`. The one-sided row deletion leaves the grey `C` column in place; those stored entries need not be zero. A paired deletion on an exactly symmetric matrix would also zero `C`. Either block triangular shape splits the eigenvalues. Conclude: deflation removes one finished eigenvalue at a time, and the iteration continues on a smaller matrix.

![Left: log-scale plot of two couplings against the shifted QR step with a threshold line and two split markers. Right: a 3-by-3 block pattern with blocks B, C, D and zeros](../../figures/078_deflation.png)

**Common mistake.** In a symmetric matrix, erasing only one of the two mirror-image entries. NumPy's symmetric routine reads one triangle of the matrix and ignores the other, so an edit made in the triangle it does not read changes nothing, and no error is raised.

<!-- run:078-17 -->
```python
import numpy as np

S = np.array([[2.0, 0.3, 0.0], [0.3, 1.0, 1e-3], [0.0, 1e-3, 5.0]])
print("eigenvalues of S:               ", np.linalg.eigvalsh(S).round(9).tolist())

upper_only = S.copy()
upper_only[1, 2] = 0.0                 # delete the entry above the diagonal only
print("upper entry deleted, symmetric? ", bool(np.array_equal(upper_only, upper_only.T)))
print("eigvalsh of that matrix:        ", np.linalg.eigvalsh(upper_only).round(9).tolist())
print("eigvals (general) of it:        ", np.sort(np.linalg.eigvals(upper_only).real).round(9).tolist())

paired = S.copy()
paired[1, 2] = paired[2, 1] = 0.0      # delete the entry and its mirror image
print("paired edit, symmetric?         ", bool(np.array_equal(paired, paired.T)))
print("eigvalsh after the paired edit: ", np.linalg.eigvalsh(paired).round(9).tolist())
shift = np.abs(np.linalg.eigvalsh(paired) - np.linalg.eigvalsh(S)).max()
print(f"largest eigenvalue movement {shift:.1e}  <=  edit size 1.0e-03: {bool(shift <= 1e-3)}")
```
<!-- out:078-17 -->
```text
eigenvalues of S:                [0.916904583, 2.083095165, 5.000000252]
upper entry deleted, symmetric?  False
eigvalsh of that matrix:         [0.916904583, 2.083095165, 5.000000252]
eigvals (general) of it:         [0.916904811, 2.083095189, 5.0]
paired edit, symmetric?          True
eigvalsh after the paired edit:  [0.916904811, 2.083095189, 5.0]
largest eigenvalue movement 2.5e-07  <=  edit size 1.0e-03: True
```

- After the entry above the diagonal is erased, the matrix is not symmetric (`False`).
- `np.linalg.eigvalsh` returns exactly the eigenvalues of the unedited `S`. Its documentation states that the calculation uses the lower triangular part by default (`UPLO='L'`), so the upper edit was never seen.
- The general routine `np.linalg.eigvals` does see the edit.
- The paired edit keeps symmetry. The **largest** movement between sorted eigenvalues is about `2.5e-07`; the three movements, computed before rounding the displayed eigenvalues, are about `2.3e-07`, `2.4e-08` and `2.5e-07` (two significant figures). The original eigenvalue gaps exceed 1, while all three movements are below `1.0e-03`, so each edited eigenvalue's nearest original eigenvalue is its sorted counterpart in this example. Thus this measurement also satisfies statement 2's nearest-spectrum bound `1.0e-03`. It does not turn that set-distance argument into a general theorem about indexed matching.

To notice the mistake, test `np.array_equal(M, M.T)` before calling a symmetric routine. The repair is the paired edit `M[i, j] = M[j, i] = 0.0`.

**Why a researcher cares.** "Small enough to treat as zero" is a decision made constantly in machine learning: pruning small weights, truncating small singular values for a low-rank approximation (chapter 17 of the main tutorial truncates the singular values of GPT-2 weight matrices and measures the damage), dropping small terms of an expansion. This section gives the correct form of the question: the size of the edit is known exactly, and the size of its effect depends on the structure of what is being edited. For normal matrices the effect on eigenvalues is bounded by the edit; for nonnormal ones it can be thousands of times larger, as the factor `10000` above shows. Weight matrices of neural networks are in general not normal, so a bound proved for symmetric matrices must not be carried over to them without a separate argument.

## 8. Shifts are policies with separate claims

A trailing-diagonal shift sigma_k=(A_k)_{nn} is the Rayleigh quotient of the current last coordinate vector. It is cheap to describe. It may be exactly an eigenvalue, making the shifted factor singular; the similarity formula still exists, but the simultaneous-polynomial span theorem may fail. An implementation must declare its singular branches and stopping policy.

For a Hermitian trailing 2-by-2 block

`B=[[a,b],[conjugate(b),d]]`, with real a,d,

put m=(a+d)/2 and delta=(a−d)/2. Expanding det(tI−B) gives

`(t−m)²−delta²−|b|²`,

so its two real roots are m±rho, with rho=sqrt(delta²+|b|²). To choose the one nearest d=m−delta, define sign_+(delta)=1 when delta≥0 and −1 when delta<0. Then

`mu=m−sign_+(delta)rho`.

For delta>0 the lower root is closer, since its distance from d is rho−delta whereas the upper distance is rho+delta. For delta<0 the upper root is closer by the same comparison with |delta|. For delta=0 the two distances tie, and the declared choice is the lower root. This tie convention is part of the policy.

The exact rationalized expression is

`mu=d−sign_+(delta)|b|²/(rho+|delta|)`

when rho+|delta|>0, because rho−|delta|=|b|²/(rho+|delta|). If b=0 and delta=0, define mu=d directly. When b=0 and delta≠0 the expression also gives mu=d. Rationalization avoids an exact subtraction of nearby nonnegative quantities in the formula, but a stored implementation still needs range and rounding analysis. This source grants no general computed guarantee for it.

For a **fixed** sigma such that A−sigma I is nonsingular, shifted QR is unshifted QR on A−sigma I, followed by adding sigma back. If A is normal and the shifted eigenvalue moduli are strictly ordered with the required overlaps, the same flag proof applies, ordering the leading modes by decreasing |lambda−sigma|. Power filtering makes distant modes dominate the leading columns. Inverse iteration in 076 instead filters by reciprocals and makes the closest mode dominate. Adaptive shifts are not a fixed polynomial power, and the theorem here gives no blanket convergence rate for a trailing-diagonal or nearest-block-root policy.

### Step by step: what a shift does, measured

This part computes the two shift formulas by hand, predicts the effect of a fixed shift from the theorem of section 3, and measures three policies on the same 2-by-2 problem, including one case where a popular shift stalls.

#### Idea 1: a fixed shift changes the ratio

**Say it aloud.** Read "shifted QR is unshifted QR on `A − sigma I`, followed by adding sigma back" as it stands, and add the consequence in words: "so the ratio that governs convergence is no longer the ratio of the eigenvalue sizes; it is the ratio of their distances from sigma". In symbols, for two eigenvalues: `|lambda_far − sigma|` in the denominator and `|lambda_near − sigma|` in the numerator, where "near" and "far" are measured from `sigma`.

**How to think about it.**

1. *What kind of object is `sigma`?* One number (real or complex). In this idea it is chosen once and kept.
2. *What does the theorem of section 3 say about `A − sigma I`?* Its eigenvalues are `lambda_i − sigma`. If their moduli are all different and nonzero, and the overlap conditions hold, the iteration converges, with the eigenvalues ordered on the diagonal by decreasing distance from `sigma`.
3. *What follows for the choice of `sigma`?* Put `sigma` close to one eigenvalue. That eigenvalue's distance becomes small, the ratio becomes small, and the last diagonal entry converges fast to that eigenvalue.
4. *What would break it?* A `sigma` at equal distance from two eigenvalues: equal moduli again, and this particular example does not converge. For eigenvalues 3 and 1 that is `sigma = 2`.
5. *How does this compare with inverse iteration?* Inverse iteration (lesson 076) with shift `sigma` turns a single vector toward the eigenvector whose eigenvalue is closest to `sigma`. Shifted QR orders the diagonal by decreasing distance, so the farthest eigenvalue leads in the first column and the closest one appears last, in the bottom-right corner. Same shift, opposite ends.

**By hand, every step.** `A = [[2, 1], [1, 2]]`, eigenvalues 3 and 1.

1. No shift: moduli 3 and 1. Ratio `1/3 ≈ 0.3333`. Order on the diagonal: `(3, 1)`.
2. Shift `sigma = 9/10`: shifted eigenvalues `3 − 9/10 = 21/10` and `1 − 9/10 = 1/10`. Ratio `(1/10)/(21/10) = 1/21 ≈ 0.0476`. Order: `(3, 1)`, because 3 is farther from `0.9`.
3. Shift `sigma = 5/2`: shifted eigenvalues `3 − 5/2 = 1/2` and `1 − 5/2 = −3/2`. Moduli `1/2` and `3/2`. Ratio `(1/2)/(3/2) = 1/3`. Order: `(1, 3)`, because 1 is farther from `2.5`. The order on the diagonal has reversed.
4. Shift `sigma = 2`: shifted eigenvalues `1` and `−1`. Equal moduli. `A − 2I = [[0, 1], [1, 0]]` is the swap matrix of section 5. With positive-diagonal QR, `Q = [[0, 1], [1, 0]]` and `R = I`, so adding the shift back leaves `A` unchanged. The rotation choice instead uses `Q = [[0, −1], [1, 0]]` and `R = diag(1, −1)`, giving `R Q + 2I = [[2, −1], [−1, 2]]`. Its next step flips the signs back. Either choice keeps the coupling magnitude at 1.

#### Idea 2: shifts read from the matrix

**Say it aloud.** Read `sigma_k = (A_k)_{nn}` as "sigma sub k equals the bottom-right entry of A sub k". By meaning: "use the current best guess for the last eigenvalue as the shift". This is called the trailing-diagonal shift in the lesson; it is the Rayleigh quotient `e_n^T A_k e_n` of the last coordinate vector. Read `mu = m − sign_+(delta) rho` as "mu equals m minus the sign of delta times rho, where the sign of zero is taken as plus one". By meaning: "of the two eigenvalues of the trailing 2-by-2 block, the one nearer to its bottom-right entry; on a tie, the lower one".

**How to think about it.**

1. *Why should a shift from the matrix help?* If `A_k` approaches a diagonal matrix, its bottom-right entry approaches an eigenvalue. This motivates choosing it as a shift: it may suppress the trailing component more strongly. The fixed-shift theorem does not prove a rate for these changing shifts. The runs below measure the improvement and a stall.
2. *Why use the 2-by-2 block instead of one entry?* The bottom-right entry ignores the coupling next to it. The eigenvalue of the trailing 2-by-2 block uses it. The difference decides the case in step 4 of the hand calculation above.
3. *What is fixed and what varies?* The policy (the rule for choosing) is fixed. The number `sigma_k` changes at every step, so "unshifted QR on a fixed `A − sigma I`" no longer describes the run, and the theorem of section 3 gives no rate. The lesson is careful about this, and so the rates below are measurements.
4. *What must a policy state?* What happens on a tie, and what happens when a square root or a division would involve zero.

**By hand, every step.** The nearest block root for the block `[[a, b], [b, d]] = [[5, 2], [2, 2]]`.

1. `m = (a + d)/2 = 7/2`. (Midpoint of the diagonal.)
2. `delta = (a − d)/2 = 3/2`. (Half the difference.)
3. `rho = sqrt(delta² + b²) = sqrt(9/4 + 4) = sqrt(25/4) = 5/2`.
4. Roots: `m ± rho = 7/2 ± 5/2`, that is 6 and 1. (Check: trace `6 + 1 = 7 = 5 + 2`; determinant `6·1 = 6 = 5·2 − 2·2`.)
5. Distances from `d = 2`: `|6 − 2| = 4` and `|1 − 2| = 1`. The nearer root is 1.
6. Formula: `delta = 3/2 ≥ 0`, so `sign_+ = 1` and `mu = m − rho = 7/2 − 5/2 = 1`. Agrees.
7. Rationalized form: `mu = d − sign_+ · b²/(rho + |delta|) = 2 − 4/(5/2 + 3/2) = 2 − 4/4 = 1`. Agrees.
8. Connect the midpoints: `m = (a + d)/2 = d + (a − d)/2 = d + delta`. The sign definition gives `delta = sign_+(delta)|delta|`, including at zero.
9. Substitute and factor: `m − sign_+(delta)rho = d + sign_+(delta)|delta| − sign_+(delta)rho = d − sign_+(delta)(rho − |delta|)`.
10. When `rho + |delta| > 0`, multiply and divide the last difference by this sum: `rho − |delta| = (rho − |delta|)(rho + |delta|)/(rho + |delta|) = (rho² − delta²)/(rho + |delta|) = b²/(rho + |delta|)`. The last equality uses `rho² = delta² + b²`. Substitution into step 9 gives the rationalized form in step 7. If the denominator is zero, both `delta` and `b` are zero; use `mu = d` instead.

**A correction to the text above.** The rationalization avoids subtracting `rho − |delta|` when these two numbers are close. It does not remove every possible cancellation from the formula. The denominator `rho + |delta|` adds nonnegative numbers, but the final subtraction from `d` can still cancel when the chosen root is near zero. For `a = 4`, `d = 1`, `b = 1.9999`, calculation with 60-digit decimal arithmetic gives `rho ≈ 2.499920000720` and `b²/(rho + |delta|) ≈ 0.999920000720` (12 decimal places). Thus the last operation subtracts two numbers near 1, giving `mu ≈ 0.000079999280`. At `b = 2` it is exactly `1 − 1 = 0`, as in Exercise 21's block with `|b| = 2`.

Now the tie. For `[[2, 1], [1, 2]]`: `m = 2`, `delta = 0`, `rho = sqrt(0 + 1) = 1`, roots 3 and 1, both at distance 1 from `d = 2`. The policy takes `sign_+(0) = 1`, so `mu = 2 − 1 = 1`.

**In Python, line by line.** Plain Python with `math`. `qr_step` is the 2-by-2 symmetric step of section 3 with a shift subtracted first and added back at the end.

<!-- run:078-12 -->
```python
import math


def qr_step(a, b, d, sigma):
    """One shifted QR step on the symmetric matrix [[a, b], [b, d]], shift added back. Plain Python."""
    a, d = a - sigma, d - sigma
    rho = math.hypot(a, b)
    if rho == 0.0:
        return a + sigma, b, d + sigma
    cs, sn = a / rho, b / rho
    r12 = cs * b + sn * d
    r22 = -sn * b + cs * d
    return rho * cs + r12 * sn + sigma, r22 * sn, r22 * cs + sigma


def run(name, pick_shift, steps=8):
    a, b, d = 2.0, 1.0, 2.0
    line = []
    for _ in range(steps):
        a, b, d = qr_step(a, b, d, pick_shift(a, b, d))
        line.append(abs(b))
    print(f"{name:28s}", " ".join(f"{x:9.2e}" for x in line), f"  diagonal ({a:.6f}, {d:.6f})")


print(f"{'|below-diagonal| after step':28s}", " ".join(f"{k:9d}" for k in range(1, 9)))
run("no shift", lambda a, b, d: 0.0)
run("fixed shift 0.9", lambda a, b, d: 0.9)
run("fixed shift 2.5", lambda a, b, d: 2.5)

print("predicted ratio per step, no shift:        |1| / |3|          =", round(1 / 3, 4))
print("predicted ratio per step, shift 0.9:       |1-0.9| / |3-0.9|  =", round(0.1 / 2.1, 4))
print("predicted ratio per step, shift 2.5:       |3-2.5| / |1-2.5|  =", round(0.5 / 1.5, 4))

# The trailing-diagonal shift needs a start where the two diagonal entries differ.
a, b, d = 2.0, 1.0, 1.0
print("trailing-diagonal shift on [[2,1],[1,1]]:")
for k in range(1, 6):
    old = abs(b)
    a, b, d = qr_step(a, b, d, d)
    print(f"   step {k}: |below-diagonal| {abs(b):.3e}   old value cubed {old ** 3:.3e}   diagonal ({a:.12f}, {d:.12f})")
print("   exact eigenvalues:", f"{(3 + math.sqrt(5)) / 2:.12f}", f"{(3 - math.sqrt(5)) / 2:.12f}")


def nearest_block_root(a, b, d):
    """Root of [[a, b], [b, d]] nearest d; the lower root on a tie."""
    delta = (a - d) / 2
    rho = math.hypot(delta, b)
    if rho + abs(delta) == 0.0:
        return d
    sign = 1.0 if delta >= 0 else -1.0
    return d - sign * b * b / (rho + abs(delta))


for name, pick in [("trailing-diagonal shift", lambda a, b, d: d), ("nearest-block-root shift", nearest_block_root)]:
    a, b, d = 2.0, 1.0, 2.0
    print(f"{name} on [[2,1],[1,2]]:")
    for k in range(1, 4):
        sigma = pick(a, b, d)
        a, b, d = qr_step(a, b, d, sigma)
        print(f"   step {k}: shift {sigma:g}, matrix [[{a:g}, {b:g}], [{b:g}, {d:g}]]")
```
<!-- out:078-12 -->
```text
|below-diagonal| after step          1         2         3         4         5         6         7         8
no shift                      6.00e-01  2.20e-01  7.40e-02  2.47e-02  8.23e-03  2.74e-03  9.14e-04  3.05e-04   diagonal (3.000000, 1.000000)
fixed shift 0.9               9.50e-02  4.54e-03  2.16e-04  1.03e-05  4.90e-07  2.33e-08  1.11e-09  5.29e-11   diagonal (3.000000, 1.000000)
fixed shift 2.5               6.00e-01  2.20e-01  7.40e-02  2.47e-02  8.23e-03  2.74e-03  9.14e-04  3.05e-04   diagonal (1.000000, 3.000000)
predicted ratio per step, no shift:        |1| / |3|          = 0.3333
predicted ratio per step, shift 0.9:       |1-0.9| / |3-0.9|  = 0.0476
predicted ratio per step, shift 2.5:       |3-2.5| / |1-2.5|  = 0.3333
trailing-diagonal shift on [[2,1],[1,1]]:
   step 1: |below-diagonal| 5.000e-01   old value cubed 1.000e+00   diagonal (2.500000000000, 0.500000000000)
   step 2: |below-diagonal| 2.941e-02   old value cubed 1.250e-01   diagonal (2.617647058824, 0.382352941176)
   step 3: |below-diagonal| 5.091e-06   old value cubed 2.544e-05   diagonal (2.618033988738, 0.381966011262)
   step 4: |below-diagonal| 2.639e-17   old value cubed 1.320e-16   diagonal (2.618033988750, 0.381966011250)
   step 5: |below-diagonal| 3.677e-51   old value cubed 1.838e-50   diagonal (2.618033988750, 0.381966011250)
   exact eigenvalues: 2.618033988750 0.381966011250
trailing-diagonal shift on [[2,1],[1,2]]:
   step 1: shift 2, matrix [[2, -1], [-1, 2]]
   step 2: shift 2, matrix [[2, 1], [1, 2]]
   step 3: shift 2, matrix [[2, -1], [-1, 2]]
nearest-block-root shift on [[2,1],[1,2]]:
   step 1: shift 1, matrix [[3, 0], [0, 1]]
   step 2: shift 1, matrix [[3, 0], [0, 1]]
   step 3: shift 1, matrix [[3, 0], [0, 1]]
```

- `qr_step(a, b, d, sigma)` works on the symmetric matrix `[[a, b], [b, d]]`. It subtracts `sigma` from `a` and `d`, does the rotation step, and adds `sigma` back to the two diagonal entries it returns. If the first column is zero (`rho == 0.0`) it returns the matrix unchanged: that is the identity choice for a zero column.
- `run(name, pick_shift)` starts from `[[2, 1], [1, 2]]`, calls `pick_shift(a, b, d)` to get the shift for each step, and prints `|b|` after each of 8 steps and the final diagonal. `lambda a, b, d: 0.9` is a function that ignores its inputs and returns `0.9`.
- First three rows of output. No shift: `6.00e-01, 2.20e-01, 7.40e-02, ...`, a factor near `1/3` each time, diagonal `(3, 1)`. Fixed shift 0.9: `9.50e-02, 4.54e-03, 2.16e-04, ...`; `4.54e-03 / 9.50e-02 ≈ 0.0478`, the predicted `1/21`; after 8 steps the coupling is `5.29e-11` against `3.05e-04` with no shift. Fixed shift 2.5: the same sizes as no shift, and the diagonal is `(1, 3)`: the order reversed, as predicted.
- The block "trailing-diagonal shift on `[[2,1],[1,1]]`" uses a start whose two diagonal entries differ. The coupling goes `5.000e-01, 2.941e-02, 5.091e-06, 2.639e-17, 3.677e-51`. Beside each value is the cube of the previous one. The ratio of the two columns settles near `0.2`: `5.091e-06 / 2.544e-05 ≈ 0.200`, `2.639e-17 / 1.320e-16 ≈ 0.200`. So each coupling is about one fifth of the cube of the one before. This is called **cubic** convergence: the number of correct digits roughly triples per step. Lesson 076 proved a local cubic bound for Rayleigh quotient iteration on Hermitian matrices; this run shows the same behaviour in the QR setting, as a measurement.
- The values below about `1e-16` are products of small stored numbers. They are below the precision of the diagonal entries beside them, which have already reached all twelve printed digits at step 4.
- The block "trailing-diagonal shift on `[[2,1],[1,2]]`": the shift is `2` at every step and the matrix alternates between `[[2, -1], [-1, 2]]` and `[[2, 1], [1, 2]]`. The coupling keeps size 1 for ever. This is the rotation choice in step 4 of the first hand calculation: `qr_step` fixes `Q = [[cs, −sn], [sn, cs]]`, with determinant `+1`, instead of requiring a positive diagonal in `R`. That choice explains the alternating signs. The shift sits at equal distance from both eigenvalues under either convention.
- The last block uses the nearest block root on the same start. The tie rule gives shift `1`, which is an eigenvalue; the shifted matrix is singular; and one step gives `[[3, 0], [0, 1]]` exactly.

**Picture.** The axes are the step number and the size of the below-diagonal entry on a log scale. Blue circles (no shift) and green squares (fixed shift 0.9) are both straight lines; the green one is steeper because its ratio is `1/21` instead of `1/3`. Orange crosses (trailing-diagonal shift on `[[2,1],[1,2]]`) stay at height 1: stalled. Red triangles (trailing-diagonal shift on `[[2,1],[1,1]]`) curve downward, each drop about three times as long as the one before on this axis, and pass the round-off level at step 4. Conclude: a fixed shift keeps linear convergence and changes its ratio; a shift read from the matrix changes the kind of convergence; and a shift policy can stall on a symmetric start unless it uses more than the last diagonal entry.

![Log-scale plot of the below-diagonal entry against the step for four runs: two straight lines of different slope, one flat line, and one curve that drops faster and faster](../../figures/078_shift_effect.png)

**Common mistake.** Concluding from "shift near an eigenvalue" that the first diagonal entry will converge to that eigenvalue, by analogy with inverse iteration. The run with shift `2.5` shows the opposite: the shift is nearer to 3, and the first diagonal entry converges to 1, the eigenvalue farther from the shift. The wrong expectation produces a silent mislabelling of eigenvalues, not an error message. To notice it, print the whole diagonal, as the snippet does. The repair is the rule from Idea 1: the diagonal is ordered by decreasing distance from the shift, so the eigenvalue nearest the shift appears last.

**Why a researcher cares.** The step from a fixed ratio per step (linear convergence) to digits that multiply per step (quadratic or cubic convergence) is the same step that separates first-order from second-order optimization methods; [lesson 079](079_polynomial_root_residuals_conditioning_and_newton_methods.md) measures it for Newton's method. The stalled run is a reminder that an adaptive rule can have a fixed point that is not a solution: the trailing-diagonal shift on `[[2,1],[1,2]]` returns the same shift for ever. Adaptive learning-rate rules have the same kind of risk, and the defence is the same: test the rule on small cases designed to have ties and symmetry.

## 9. A computed contract must name the evidence

The preceding proofs are exact. Stored float64 or complex128 factors are different objects. A future computed run should bind the stored input A_hat, each accepted Q_hat and shift, the accumulated U_hat, its factorization order, its matrix updates and every stopping decision to the actual source and arithmetic policy. Retain failed attempted steps as well as accepted states; a budget exhausted before a declared stopping condition is an unresolved cap, not convergence.

Relevant observed diagnostics include:

- Factor reconstruction for the actual shifted input: ||A_hat_k−sigma_hat_k I−Q_hat_k R_hat_k||F.
- Orthogonality/unitarity of both latest Q_hat_k and accumulated U_hat_k, using their actual adjoints.
- Reconstruction of the **original stored input**: ||A_hat_0−U_hat_k A_hat_k U_hat_k*||F.
- Entries below the Hessenberg band, and the active subdiagonal entries or declared real 2-by-2 blocks.
- The size and structure of every actual zeroing edit, including the separate Hermitian paired formula.

A relative diagnostic must declare its denominator and a zero-denominator branch. Dividing by ||A_hat||F is undefined for A_hat=0. A subdiagonal rule such as |h_{r+1,r}|≤tau(|h_rr|+|h_{r+1,r+1}|), with nonnegative declared tau, is an operational threshold, not an eigenvalue error theorem. If both adjacent diagonals vanish its right side is zero, even when another matrix entry is large. An absolute fallback or global scale is an additional policy that must be named and recorded, not silently substituted.

Small observed reconstruction and unitarity defects are useful evidence about a stored factorization. They do not prove exact rank, all-eigenvalue convergence, a uniform floating-point theorem or a normality premise for the original real-world problem. A real implementation may correctly keep a conjugate pair in a real 2-by-2 block. Calling every remaining subdiagonal a failure would contradict real Schur geometry. Conversely, calling a capped unstructured matrix “Schur” because its diagonal looks stable would invent a stopping claim.

This chapter's desktop explorations use only declared exact families and hand structural oracles. They neither run a general numerical QR engine nor supply recorded numerical project outcomes.

### Step by step: measuring a real run, and saying only what the measurements support

The section above lists what a computed run should record. This part runs a small `float64` iteration and measures the factorization, orthogonality and reconstruction diagnostics in items 1–3. It reports the active subdiagonal entries from item 4 and a combined maximum over all entries below the diagonal, rather than a separate maximum below the Hessenberg band. There are no zeroing edits to report for item 5. The output labelled `5.` is an additional comparison with `eigvalsh`, not a zeroing-edit diagnostic. The run stops at its step budget with a result that looks finished and is not.

**Say it aloud.** Read `||A_hat_0 − U_hat_k A_hat_k U_hat_k*||F` as "the Frobenius norm of A hat zero minus U hat k times A hat k times U hat k adjoint". The hat is read "hat" and means "the stored floating-point array", as opposed to the exact matrix. By meaning: "how far the stored current matrix, carried back through the stored accumulated basis, is from the stored input". Read `|h_{r+1,r}| ≤ tau (|h_rr| + |h_{r+1,r+1}|)` as "the modulus of the coupling is at most tau times the sum of the moduli of the two diagonal entries next to it". By meaning: "the coupling is small compared with its neighbours on the diagonal, by a factor that the program declared in advance".

**How to think about it.** For each number a run prints, ask three questions.

1. *Which two objects does it compare?* A factor against the matrix it factored; `Q^T Q` against the identity; the reconstructed input against the stored input.
2. *What would make it small while the answer is still wrong?* Reconstruction and orthogonality are small for every valid similarity, including a stalled or unfinished run. They test the bookkeeping, not the convergence.
3. *What is it divided by, and can that be zero?* A relative error needs a nonzero denominator or a stated rule for the zero case.

Then sort every statement in a report into one of three kinds: an exact theorem (with its hypotheses), a measured diagnostic (with the run that produced it), or a declared policy (a threshold, a step budget). The section's warning is against moving a statement from the second or third kind into the first.

**By hand, every step.** The local threshold rule at a place where both neighbouring diagonal entries are zero.

1. Suppose `h_rr = 0`, `h_{r+1,r+1} = 0`, the coupling is `10^{−12}`, and `tau = 10^{−12}`.
2. Right side of the rule: `tau · (|0| + |0|) = 10^{−12} · 0 = 0`.
3. Test: is `10^{−12} ≤ 0`? No. The rule does not deflate.
4. The coupling is tiny in absolute terms, and the rule still refuses, because it compares the coupling only with its two neighbours. Whether refusing is right depends on the rest of the matrix: in `[[0, 1], [10^{−12}, 0]]` the eigenvalues are `±10^{−6}` (from `t² − 10^{−12}`), a million times the coupling, and erasing the coupling would move them to 0.
5. A relative reconstruction error `||A_0 − U A_k U^T||F / ||A_0||F` for `A_0 = 0`: numerator 0, denominator 0. The quotient is undefined. A program must state what it reports in that case.

**In Python, line by line.** NumPy. A random symmetric 6-by-6 matrix with a fixed seed, 40 steps with the trailing-diagonal shift and no deflation, then the diagnostics described above. Output labels 1–3 match the list; label 4 reports subdiagonals and their combined maximum with below-band entries; label 5 compares the diagonal with library eigenvalues.

<!-- run:078-13 -->
```python
import numpy as np

rng = np.random.default_rng(0)
B = rng.standard_normal((6, 6))
A0 = (B + B.T) / 2                               # a stored symmetric float64 matrix
norm_A0 = np.linalg.norm(A0)                     # Frobenius norm; nonzero here

Ak = A0.copy()
U = np.eye(6)
worst_factor = 0.0
for k in range(40):
    sigma = Ak[5, 5]
    Q, R = np.linalg.qr(Ak - sigma * np.eye(6))
    worst_factor = max(worst_factor, np.linalg.norm(Ak - sigma * np.eye(6) - Q @ R))
    Ak = R @ Q + sigma * np.eye(6)
    U = U @ Q
    last_Q = Q

print(f"1. worst factor reconstruction ||A_k - sigma I - Q R||_F over 40 steps: {worst_factor:.1e}")
print(f"2. orthogonality of the latest Q:      ||Q^T Q - I||_F = {np.linalg.norm(last_Q.T @ last_Q - np.eye(6)):.1e}")
print(f"   orthogonality of the accumulated U: ||U^T U - I||_F = {np.linalg.norm(U.T @ U - np.eye(6)):.1e}")
print(f"3. original reconstruction ||A_0 - U A_k U^T||_F / ||A_0||_F = {np.linalg.norm(A0 - U @ Ak @ U.T) / norm_A0:.1e}")
print(f"   same with the latest Q in place of U:                      {np.linalg.norm(A0 - last_Q @ Ak @ last_Q.T) / norm_A0:.1e}")
print("4. |subdiagonal entries| now:", " ".join(f"{abs(Ak[i + 1, i]):.1e}" for i in range(5)))
print(f"   largest |entry| below the diagonal anywhere: {np.abs(np.tril(Ak, -1)).max():.1e}")
print("5. diagonal of A_k, sorted:", np.sort(np.diag(Ak)).round(6).tolist())
print("   numpy.linalg.eigvalsh:  ", np.linalg.eigvalsh(A0).round(6).tolist())

tau = 1e-12
h_rr, h_next, coupling = 0.0, 0.0, 1e-12
print("local rule with both diagonals zero: limit =", tau * (abs(h_rr) + abs(h_next)), " accepts:",
      coupling <= tau * (abs(h_rr) + abs(h_next)))
```
<!-- out:078-13 -->
```text
1. worst factor reconstruction ||A_k - sigma I - Q R||_F over 40 steps: 1.3e-15
2. orthogonality of the latest Q:      ||Q^T Q - I||_F = 4.6e-16
   orthogonality of the accumulated U: ||U^T U - I||_F = 4.4e-15
3. original reconstruction ||A_0 - U A_k U^T||_F / ||A_0||_F = 3.1e-15
   same with the latest Q in place of U:                      1.5e+00
4. |subdiagonal entries| now: 1.7e-09 9.5e-03 2.1e-05 1.5e-29 0.0e+00
   largest |entry| below the diagonal anywhere: 9.5e-03
5. diagonal of A_k, sorted: [-2.003712, -0.987967, 0.276103, 0.491337, 1.500141, 1.815108]
   numpy.linalg.eigvalsh:   [-2.003712, -0.987999, 0.276103, 0.491337, 1.500141, 1.81514]
local rule with both diagonals zero: limit = 0.0  accepts: False
```

- `rng = np.random.default_rng(0)` makes a random generator with seed 0, so the matrix is the same on every run. `B + B.T` is symmetric; dividing by 2 keeps the scale.
- `norm_A0 = np.linalg.norm(A0)` is the Frobenius norm (NumPy's default for a matrix). It is the declared denominator, and it is not zero here.
- In the loop, `sigma = Ak[5, 5]` is the trailing-diagonal shift. `worst_factor` keeps the largest factor-reconstruction error seen. `U = U @ Q` accumulates; `last_Q = Q` remembers the newest factor only.
- Line 1 of the output, `1.3e-15`: every factorization reproduced its input to rounding level.
- Line 2: the latest `Q` and the accumulated `U` are orthogonal to rounding level (`4.6e-16` and `4.4e-15`). The accumulated one is a little worse, because it is a product of 40 rounded factors.
- Line 3: the original input is reconstructed to `3.1e-15` relative error with `U`, and to `1.5e+00` with the latest `Q`: an error larger than the matrix itself. This is the mistake of section 4, now measured on a 6-by-6 run.
- Line 4: the five subdiagonal entries after 40 steps. One of them is still `9.5e-03`. As explained in section 6, `np.tril(Ak, -1)` keeps every entry strictly below the main diagonal, including those below the Hessenberg band. Its maximum combines these two regions; it is not a separate below-band measurement.
- Line 5: the diagonal of `A_k`, sorted, beside the eigenvalues from `np.linalg.eigvalsh`. Four of six agree to six decimals. Two do not: `-0.987967` against `-0.987999`, and `1.815108` against `1.81514`.
- The last line is the by-hand case: limit `0.0`, accepts `False`.

**Common mistake.** Reporting this run as converged because the diagnostics on lines 1 to 3 are at rounding level and the diagonal "looks stable". The output above shows what that claim would cost: two eigenvalues wrong in the fifth decimal, while every similarity diagnostic is perfect. The sign that should stop the claim is on line 4: a coupling of `9.5e-03` is unresolved. The run reached its budget of 40 steps; under the declared rule it is capped, not converged. The repair has two parts: test each coupling against the declared threshold before reading an eigenvalue off the diagonal, and deflate when the test passes so that the shift moves on to the next unresolved block (the run in section 7 does both).

**Why a researcher cares.** This is the pattern of an honest experimental report in any field, including machine learning: say which numbers are theorems, which are measurements from a named run, and which are choices. A training run that stops at its step budget with a loss that "looks flat" is the same situation as line 4 above; so is an evaluation whose bookkeeping checks pass while the quantity of interest was never tested. Chapter 17 of the main tutorial reads eigenvalues and singular values of real weight matrices from library routines; knowing what those routines can and cannot certify is part of reading such numbers correctly.

## Translation practice

Turn each informal claim into a statement with its mathematical object, premises and conclusion. Use the full answers to check which part is proved and which part needs further evidence.

1. “QR keeps the eigenvalues, so it must converge.” What is preserved at each exact step, and what additional hypotheses give this chapter's ordered diagonal limit?
2. “That subdiagonal is small enough to be zero.” Distinguish an exact Hessenberg split from an edit, and state what a normal-matrix eigenvalue bound can conclude.
3. “A shift near an eigenvalue makes it the leading QR mode.” Compare fixed shifted QR and inverse iteration. State why the same shift does not imply the same target.
4. “The latest Q is unitary, so it reconstructs the input.” Identify the correct accumulated object and explain what a finite reconstruction diagnostic does and does not establish.

**Full answers.**

1. With A_k=Q_k R_k, reversal gives A_{k+1}=Q_k* A_k Q_k. The characteristic polynomial, with multiplicities, is unchanged. In a shifted step one must add the selected scalar shift back. Similarity alone supplies no convergence: the quarter-turn example keeps its matrix unchanged. For n≥2 the stated diagonal-limit theorem additionally assumes normal A, strictly decreasing positive eigenvalue moduli and invertible C_j for every j=1,…,n−1. These premises control the accumulated leading subspaces and their orthogonal projectors. The graph bounds give line-projector and entry bounds, hence A_k tends to the ordered diagonal. Raw unitary columns may retain rotating phases, as diag(3i,1) demonstrates. Empty and scalar matrices retain their separate direct branches.

2. Exact h_{r+1,r}=0, together with the Hessenberg zeros, gives H=[[B,C],[0,D]], an invariant leading coordinate subspace and a product of the two block characteristic polynomials. The upper-right C need not vanish. Deleting a nonzero eta instead gives E=−eta e_{r+1}e_r*, with operator and Frobenius norms |eta|. A Hermitian-preserving deletion must also remove the conjugate entry; its operator norm is |eta| and Frobenius norm sqrt(2)|eta|. For original normal A and edited B=A+Δ, each edited eigenvalue mu satisfies dist(mu,spec(A))≤||Δ||₂. Reversing this argument requires B normal too, and these set-distance statements alone do not give an indexed multiplicity pairing. On nonnormal input the displayed two-by-two example invalidates a universal eigenvalue-movement bound equal to the edit size. A stored threshold is a declared policy, not exact zero or that universal bound.

3. A fixed shift replaces the power filter by (A−sigma I)^k. Under nonsingularity, normality, strictly ordered shifted moduli and the corresponding leading overlaps, larger |lambda−sigma| dominates the leading QR columns. Inverse iteration instead filters by reciprocal moduli and, with a nonzero target component, favors the closest eigenvalue. Thus the same shift has opposite leading-mode order in these two mechanisms. If a shift is an eigenvalue, similarity still holds but the general invertible leading-span implication can fail. An adaptive trailing or nearest-block-root policy is not the fixed-power theorem; its tie, singular and stopping branches must remain explicit, and no blanket convergence rate follows here.

4. The cumulative basis is U_0=I and U_{k+1}=U_k Q_k, so A_k=U_k* A_0 U_k. The latest Q_k relates only the adjacent pair A_k and A_{k+1}. In the hand example, Q_1 reconstructs A_1 from A_2, while U_2 reconstructs A_0. Unitarity of Q_1 does not replace the missing earlier factor. For stored factors, a small defect ||A_hat_0−U_hat_k A_hat_k U_hat_k*||F is an observed reconstruction diagnostic for that recorded input and accumulation. It is not proof of exact arithmetic, rank or all-eigenvalue convergence. A relative form needs a nonzero denominator or a named zero-input branch; a run stopped at its finite cap remains capped under its declared criterion.

## Exercises

1. Prove exact shifted similarity and preservation of characteristic polynomial without assuming A−sigma I invertible. What spectrum does a step that omits shift restoration have?

2. Derive the order of U_3 and S_3 in A³=U_3 S_3. Explain why R_0 R_1 R_2 is not the product justified by the recurrence.

3. Prove the leading-span equality from an invertible leading triangular block. Exhibit its failure for A=diag(0,1) at j=1 and k=1.

4. Let A be normal with eigenvalues 5,2,1/2 and suppose ||F_1 C_1^{-1}||₂=3. Give the graph bound and the flag-projector bound at k=2. State exactly which starting overlap premise you used.

5. For an arbitrary graph matrix Z, prove directly that W(I+Z*Z)^{-1}W* is Hermitian, idempotent and fixes every column of W=[I;Z]. Why does this identify an orthogonal projector?

6. For scalar real Z=z≥0, compute the 2-by-2 graph projector difference from diag(1,0), square it, and obtain its exact operator norm. Compare it with the bound 2z+2z² at z=1/3.

7. Suppose the theorem gives delta_{k,j}=0.04 and delta_{k,j−1}=0.03, and D_j=10. Bound the outside component, diagonal error and every off-diagonal entry in column j. Does this prove a raw column phase converges?

8. Verify A_1 for [[2,1],[1,2]] by multiplying the displayed R_0 and Q_0. Verify its trace and determinant and distinguish its diagonal entries from its exact eigenvalues.

9. In the same example, verify U_2 and Q_1. Find the squared relative Frobenius reconstruction defect if Q_1 replaces U_2 in reconstruction from A_2.

10. Derive the iteration index sufficient for the hand-example off-diagonal to be at most 1/100, using the simpler bound 2·3^{-k}. Then inspect the exact formula to see whether one fewer step suffices.

11. Analyze QR iteration on the quarter-turn J with positive real R diagonal. Identify the theorem premise that fails and explain why a real 2-by-2 Schur block is still legitimate.

12. Analyze A=diag(1,3) with the eigenvalues ordered (3,1). Compute C_1. Does a modulus gap alone force the declared ordered target?

13. For A=diag(3i,1), derive Q_k, R_k, U_k and A_k with positive real R diagonal. Which objects converge, and which do not?

14. Prove exact Hessenberg reduction preserves earlier column zeros. Include n=2 and a zero active tail.

15. Prove RQ is upper Hessenberg when R is upper triangular and Q is upper Hessenberg. Explain the adjacent-reflector support argument that makes this policy valid on singular input.

16. Verify the singular full QR counterexample H=diag(0,0,1) with the displayed Q. Compute R and the violating entry of RQ. What broad claim does it disprove?

17. Suppose an upper Hessenberg H has h_{4,3}=0 in dimension 6. State its diagonal-block shapes, invariant coordinate subspace and characteristic polynomial factorization. May the upper-right block be nonzero?

18. For eta=3+4i, compare one-sided and Hermitian paired deflation perturbation norms. Explain why conjugating the perturbation back by a unitary leaves both norms unchanged.

19. Let normal A and B=A+Δ have ||Δ||₂≤0.02. Derive the nearest-original-spectrum bound for each B eigenvalue. What additional premise gives the reverse bound? What matching claim is still unproved?

20. For H=[[0,9],[1/10000,0]], compute the eigenvalues before and after deleting the subdiagonal and compare movement with perturbation size. State which normal-bound premise fails.

21. For a=4,d=1,b=2i in a Hermitian trailing block, compute the nearest-d root using both the direct and rationalized formulas. Handle separately a=d=2,b=0 and a=d=2,b=i.

22. A normal matrix has eigenvalues 1,4,10. With a fixed shift sigma=2, order the leading shifted-QR target modes by modulus. Contrast inverse iteration's closest mode, and state the required QR overlap and nonsingularity conditions.

23. At a proposed deflation point h_rr=h_{r+1,r+1}=0 and |h_{r+1,r}|=10^{-12}, evaluate the local threshold tau(|h_rr|+|h_{r+1,r+1}|) for tau>0. Can a large distant matrix entry make this rule accept? Describe what additional recorded policy would be needed.

24. State the honest outcomes for n=0, scalar A=[0] with shift 0, a zero matrix relative reconstruction diagnostic and a finite computed run reaching its cap with a nonzero unresolved coupling. Separate mathematical existence from a reported operational stop.

## Worked solutions

1. R=Q*(A−sigma I), so RQ+sigma I=Q*A Q−sigma Q*Q+sigma I=Q*A Q. Determinant multiplicativity gives det(tI−Q*A Q)=det(Q*)det(tI−A)det(Q)=det(tI−A), since det(Q*Q)=1. No inverse of A−sigma I enters. Without restoration, RQ=Q*(A−sigma I)Q, so each eigenvalue is lambda−sigma, with the same algebraic multiplicity. Rank deficiency of the shifted factor does not change this conclusion.

2. U_3=Q_0 Q_1 Q_2 and S_3=R_2 R_1 R_0. The recurrence A U_k=U_{k+1}R_k gives A³=A U_2 R_1 R_0=U_3 R_2 R_1 R_0. Reversing this last product requires commutation of the R factors, which is not assumed. Upper triangular matrices need not commute; for example [[1,1],[0,1]] and diag(1,2) have different upper-right products. The cumulative Q factors have their own forward time order.

3. Write S E_j=[T;0] with T invertible. Then U S E_j=(U E_j)T. Right multiplication by invertible T preserves the column span, giving the equality. For A=diag(0,1), A e_1=0 and span(A e_1)={0}. In any full unitary QR the first U column has norm 1, so span(U e_1) is a one-dimensional line. Invertibility of T fails; exact similarity remains true.

4. r_1=2/5. At k=2, z≤3(2/5)²=12/25. The projector bound is 2z+2z²≤24/25+288/625=888/625. It is a valid loose upper bound greater than 1, not a measured probability. The relevant top scalar C_1 must be nonzero; the supplied finite inverse constant presupposes that. The whole n=3 theorem additionally requires invertible C_2. This one flag calculation alone does not establish that other premise.

5. M=I+Z*Z is positive definite, so its Hermitian inverse B exists. P*=W B* W*=P and P²=W B(W*W)B W*=W B M B W*=P. Also PW=W B M=W. Thus range(P)=span(W): one inclusion follows from the outer W, the other from fixing W. A Hermitian idempotent has orthogonal range and kernel because (Px)*((I−P)y)=x*P(I−P)y=0. Therefore P is the orthogonal projector onto the graph.

6. P(z)=(1/(1+z²))[[1,z],[z,z²]]. Subtracting diag(1,0) gives (1/(1+z²))[[-z²,z],[z,z²]]. Its square is (z²/(1+z²))I. Because the difference is Hermitian, each eigenvalue modulus and its operator norm equal z/sqrt(1+z²). At z=1/3 this is 1/sqrt(10), whereas the loose bound is 2/3+2/9=8/9. Both vanish with z; the exact formula is much sharper here.

7. epsilon≤0.04+0.03=0.07, so ||w||₂≤0.07. The diagonal error is at most 10(0.07)²=0.049, and every off-diagonal entry in column j is at most 10·0.07=0.7. These are deterministic upper bounds, not measured errors. Projector control is unchanged when a column is multiplied by any unit phase, so it proves no raw phase convergence.

8. Multiplication gives first row (2+4/5,−1+8/5)=(14/5,3/5) and second row (3/5,6/5). Its trace is 4. Its determinant is (84−9)/25=3. The characteristic polynomial t²−4t+3 factors (t−3)(t−1), so the eigenvalues are 3 and 1. The diagonal 14/5 and 6/5 is neither of these eigenvalues individually, even though their sum has the correct trace.

9. For k=2, s=9 gives (a,b)=(5,4), hence U_2=[[5,−4],[4,5]]/sqrt(41). Multiplying U_1*U_2 with U_1=[[2,−1],[1,2]]/sqrt(5) gives Q_1=[[14,−3],[3,14]]/sqrt(205). The latest-factor reconstruction equals A_1. A_1−A_0=[[4/5,−2/5],[−2/5,−4/5]], whose squared Frobenius norm is 2·16/25+2·4/25=8/5. Dividing by ||A_0||F²=10 gives squared relative defect 4/25, hence relative defect 2/5. Orthogonality of Q_1 is not the failed property; accumulation is.

10. The sufficient inequality 2·3^{-k}≤1/100 is 3^k≥200. Since 3^4=81 and 3^5=243, k=5 suffices. At k=4 the exact off-diagonal is 162/6562=81/3281. Comparing with 1/100 gives 8100>3281, so k=4 does not suffice. At k=5 the exact value is 486/59050=243/29525<1/100 because 24300<29525. Exact rational comparisons avoid rounding at the target boundary.

11. J*J=I, so Q=J and R=I is the positive-diagonal QR. RQ=J; all iterates stay J. Its characteristic polynomial is t²+1 with roots ±i, both modulus 1. The strict modulus premise fails. Over real coordinates a real triangular matrix would have real diagonal eigenvalues, so a complex conjugate pair instead belongs in a real 2-by-2 Schur block. Stationarity here is compatible with that real block form, not with a promised complex diagonal limit.

12. The ordered eigenvector matrix is V=[[0,1],[1,0]], so V*e_1=(0,1) and C_1=[0]. It is not invertible. Positive-diagonal QR gives Q=I and R=A, leaving every A_k=diag(1,3). A modulus gap without the required initial leading overlap cannot force the target diag(3,1). The unchanged A_k is already diagonal but has a different order.

13. Q_k=diag(i,1) and R_k=diag(3,1) for every k, since A_k=A. Thus U_k=diag(i^k,1). A_k and all leading line projectors are constant. U_k has subsequences with first diagonal 1,i,−1,−i and therefore no full limit. The raw first column does not converge, even though its line and associated eigenvalue coordinate are exact from the start.

14. W_k=diag(I_k,H_tail) fixes e_l for l≤k. An earlier Hessenberg column l<k has zero entries in all active rows k+1,...,n, because those row indices exceed l+1. Left multiplication mixes only zeros there; right multiplication leaves that column untouched. In column k the tail reflector annihilates rows k+2,...,n, and right multiplication fixes e_k, so the new zeros persist. This proves the induction. For n=2 no reduction stage exists because every 2-by-2 matrix already has the pattern. A zero tail chooses H_tail=I and avoids division.

15. In (RQ)_ij only l≥i can contribute because R is upper triangular. If i>j+1 then every such l also exceeds j+1, and Q_lj=0. The entry is zero. In the adjacent construction, H_l with l>j fixes e_j, H_j can introduce row j+1, and earlier H_l touch no larger row. Therefore Q is upper Hessenberg. A zero active pair uses an identity pair reflector; the same support proof works without invertibility. An arbitrary singular full QR need not satisfy this support premise.

16. The displayed Q is orthogonal because its first and third columns are an orthonormal rotation pair and its middle column is e_2. R=Q*H has columns 1 and 2 zero and column 3 equal (−4/5,0,3/5), so it is upper triangular and QR=H. In RQ, entry (3,1) is (3/5)(−4/5)=−12/25. Since 3>1+1 this violates the Hessenberg pattern. The example disproves preservation by an unrestricted choice of full QR on singular Hessenberg input; it does not contradict preservation by the declared adjacent policy.

17. The leading block B is 3-by-3 and D is 3-by-3; C is 3-by-3. Hessenberg structure and h_{4,3}=0 force the entire lower-left block to zero. The invariant subspace is span(e_1,e_2,e_3). The characteristic polynomial is det(tI_3−B)det(tI_3−D). C may be nonzero, so later coordinates may feed the leading block and the coordinate complement need not be invariant.

18. |eta|=5. One-sided E has operator norm 5 and Frobenius norm 5. The Hermitian paired edit has operator norm 5 and Frobenius norm 5sqrt(2), because it has two entries of modulus 5 and its active-plane square is 25I. For Δ=U E U*, length preservation on both sides gives the same operator norm. Summing squared column lengths after a left unitary and squared row lengths after a right unitary gives the same Frobenius norm. The paired edit is required if Hermitian structure is to be preserved.

19. Choose a unit eigenvector x of B for mu. Then Ax−mu x=−Δx, so the normal residual theorem gives dist(mu,spec(A))≤||Δx||₂≤0.02. If B is also normal, choosing a unit eigenvector of A and reversing the role of the perturbation gives dist(lambda,spec(B))≤0.02 for every original lambda. These are nearest-set statements. This argument does not construct a one-to-one eigenvalue pairing or prove multiplicity counts in overlapping neighborhoods.

20. The polynomial is t²−9/10000, so the roots are ±3/100. After deletion the matrix is strictly upper triangular and both roots are 0. The edit has operator norm 1/10000, while each root moves 3/100, a factor 300 larger. The original matrix is not normal: H H* and H* H have exchanged unequal diagonal entries 81 and 10^{-8}. Thus the original-normal premise needed for the forward normal residual bound fails.

21. m=5/2, delta=3/2 and rho=sqrt(9/4+4)=5/2. The nearest-d root is m−rho=0; the other is 5. Rationalization gives 1−4/(5/2+3/2)=1−1=0. For a=d=2 and b=0, rho+|delta|=0, so use the separate mu=d=2 branch. For a=d=2 and b=i, delta=0 and rho=1; both roots 1 and 3 are equally distant from d=2, and sign_+(0)=1 selects 1. The formula is a declared nearest-block-root policy, not a convergence proof for a whole matrix.

22. The shifted eigenvalues are −1,2,8, with descending moduli 8,2,1. Under the theorem's leading overlap premises, shifted QR therefore orders the original target modes as 10,4,1. Inverse iteration on A−2I instead magnifies reciprocal moduli 1,1/2,1/8, so a nonzero component in the closest eigenvector selects lambda=1. QR requires the leading coordinate blocks in that reordered eigenbasis to be invertible and the shifted matrix nonsingular; 2 is not an eigenvalue here. A shift does not give QR's first line the same target as inverse iteration.

23. The threshold is tau·0=0. The coupling 10^{-12} is positive, so the rule does not accept, no matter how large a distant entry is. A separate absolute threshold, a global matrix scale or a declared combined criterion could alter the outcome, but its values, arithmetic, zero branches and actual decision would have to be recorded. They cannot be inferred from this purely local rule. A positive coupling is a perturbative deletion rather than exact deflation.

24. At n=0 use empty factors, empty spectrum, trace 0 and determinant 1; there is no iteration or target ratio. For scalar [0] with shift 0, the shifted factor is zero, and any unit phase Q with R=0 gives the restored matrix [0]; the span/invertibility theorem is unnecessary. For a larger zero input, absolute reconstruction can be zero but a ratio with denominator ||A||F=0 is undefined and needs an explicit branch. A finite run hitting its cap with an unresolved nonzero coupling is capped/unresolved under its declared criterion. Schur existence and an exact conditional convergence theorem do not turn that operational outcome into computed success.

## Checkpoint

You should be able to reconstruct the original matrix using the cumulative basis, identify the extra invertibility required to turn QR into power flags, and follow the graph-to-projector-to-entry proof under normality, modulus gaps and overlap. You should also be able to name an explicit failure when one premise is removed, distinguish adjacent-policy Hessenberg preservation from arbitrary singular QR completion, and report the exact size and structure of a deflation edit without granting an unjustified eigenvalue accuracy claim.

The next mathematical question is how a polynomial residual relates to a root and how coefficient perturbations, scaling, Newton steps and root multiplicity change that relation. It requires its own exact proof and computed contract.

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever an eigenvalue iteration, or any iterative similarity method, appears in a paper, a library or your own code.

1. **What is preserved exactly at every step?** Name the identity (`A_{k+1} = Q_k* A_k Q_k`) and what it preserves (eigenvalues, trace, determinant). Name what it does not preserve (entries, raw eigenvector columns).
2. **What is claimed to converge, and to what?** A matrix, a subspace (through its projector), or a vector? In which order are the eigenvalues claimed to appear?
3. **Which hypotheses does that claim need?** Normal matrix? Eigenvalue moduli all different? No zero eigenvalue? Overlap of the start with the leading eigenvectors? Check each one for the matrix in hand.
4. **What ratio governs the speed?** For unshifted steps, the ratio of neighbouring eigenvalue moduli. For a fixed shift, the ratio of distances from the shift. How many steps does that predict for the tolerance wanted?
5. **Is a shift used, and is it restored?** What is the policy on ties and on singular shifted matrices? Is there a known start on which the policy stalls?
6. **What structure is assumed, and what keeps it?** Hessenberg or tridiagonal form is kept by a particular factorization policy, not by every valid factorization.
7. **When an entry is set to zero, what is the size of the edit, and what bounds its effect?** The edit size is arithmetic. The eigenvalue effect needs normality or a separate argument.
8. **Which numbers in the report are theorems, which are measurements, which are declared choices?** Was the stopping rule met, or was the step budget reached?

### Where this lives in real systems

Each pointer below was checked by opening the file.

- **The same 2-by-2 matrix in the main tutorial.** [Chapter 17, section 17.5](../../../tutorial/17_linear_algebra_deeper.md) finds the eigenvalues 3 and 1 of `[[2, 1], [1, 2]]`. The call is in [code/11_linear_algebra_lora.py](../../../code/11_linear_algebra_lora.py), line 204: `vals, vecs = np.linalg.eigh(S2)`.
- **What that call runs.** NumPy's documentation states that `eigh` and `eigvalsh` use the LAPACK routines `_syevd` and `_heevd`, and that `eigvals` uses `_geev`. LAPACK's guide describes the symmetric path as reduction to tridiagonal form followed by an eigenvalue method for the tridiagonal matrix (the implicitly shifted QR algorithm in `xSTEQR`; a divide and conquer method in `xSTEDC`, which the guide says the drivers with names ending in `-EVD` use), and the general path as reduction to Hessenberg form followed by `xHSEQR`. So a symmetric call in NumPy shares the tridiagonal reduction of this lesson's section 6 and then uses a different method for the tridiagonal problem; a general call uses shifted QR iteration with deflation.
- **QR factorization as a tool in the Transformer code.** [code/11_linear_algebra_lora.py](../../../code/11_linear_algebra_lora.py), line 264: `Ur, _ = torch.linalg.qr(WQh.double())` builds an orthonormal basis of the column space of an attention head's query matrix, used in [section 17.7](../../../tutorial/17_linear_algebra_deeper.md) to measure what a head reads and writes.
- **Hessian eigenvalues and the step size.** [Chapter 18, section 18.2](../../../tutorial/18_optimization_deep_dive.md) uses a surface with curvatures 1 and 100 (condition number 100) and states that plain gradient descent is stable only if the step size times the curvature is below 2 in every direction. [The calculus foundations chapter](../../../tutorial/00_math_foundations_3_calculus_optimization.md) computes the eigenvalues of a small Hessian with `np.linalg.eigvalsh(H)`.
- **Hessians in this course.** [Lesson 047](../05_calculus/047_hessians_extrema_and_the_spectral_theorem.md) proves the real spectral theorem (every real symmetric matrix has an orthonormal basis of eigenvectors), the symmetric case of the factorization `A = V D V*` used in section 3.

### A small investigation

**Question.** For a symmetric 2-by-2 matrix with eigenvalues 1 and `x`, does the unshifted iteration shrink the below-diagonal entry by the factor `|x|` per step, for values of `x` from 0.1 to 0.99 and for negative `x`? And can the number of steps to reach `1e-8` be predicted from that factor alone?

**Prediction, written before running.** The theorem of section 3 gives the ratio `r_1 = |x|/1`. So the measured ratio near the end of each run should be `|x|`, including for `x = −0.5` (only the modulus matters). If the entry behaves like `start · |x|^k`, the number of steps to reach `1e-8` is the smallest `k` with `start · |x|^k ≤ 1e-8`, that is `ceil(log(1e-8/start)/log|x|)`. For `x = −1` the moduli are equal and the iteration should never reach the tolerance.

**Method.** Build `A = V diag(1, x) V^T` with `V` the rotation by 30 degrees, so every run starts with the same eigenvectors. Run unshifted steps until the below-diagonal entry is at most `1e-8` or 5000 steps have passed. Record the ratio of the last two values and the step count.

**Criterion, decided before running.** The prediction is confirmed if (a) every measured ratio is within 0.5 percent of `|x|`; (b) every measured step count is within 5 percent of the predicted count, or within 2 steps of it; (c) the run with `x = −1` does not reach the tolerance in 5000 steps. One failure refutes it.

<!-- run:078-14 -->
```python
import math

import numpy as np

angle = math.radians(30)
V = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])

print("second eigenvalue   predicted ratio   measured ratio   predicted steps   measured steps")
for second in [0.1, 0.5, 0.9, 0.99, -0.5, -1.0]:
    A = V @ np.diag([1.0, second]) @ V.T
    start = abs(A[1, 0])
    ratio = abs(second)
    predicted = math.inf if ratio == 1 else math.ceil(math.log(1e-8 / start) / math.log(ratio))
    Ak, steps, history = A.copy(), 0, [start]
    while abs(Ak[1, 0]) > 1e-8 and steps < 5000:
        Q, R = np.linalg.qr(Ak)
        Ak = R @ Q
        steps += 1
        history.append(abs(Ak[1, 0]))
    measured = history[-1] / history[-2]
    reached = str(steps) if abs(Ak[1, 0]) <= 1e-8 else f"not reached in {steps}"
    print(f"{second:16.2f}   {ratio:15.4f}   {measured:14.4f}   {predicted!s:>15}   {reached:>14}")
```
<!-- out:078-14 -->
```text
second eigenvalue   predicted ratio   measured ratio   predicted steps   measured steps
            0.10            0.1000           0.1000                 8                8
            0.50            0.5000           0.5000                25               25
            0.90            0.9000           0.9000               146              148
            0.99            0.9900           0.9900              1292             1320
           -0.50            0.5000           0.5000                26               27
           -1.00            1.0000           1.0000               inf   not reached in 5000
```

**Result.** (a) holds: the measured ratios are `0.1000`, `0.5000`, `0.9000`, `0.9900`, `0.5000`, equal to `|x|` to four decimals. (b) holds: 8 against 8, 25 against 25, 148 against 146 (1.4 percent), 1320 against 1292 (2.2 percent), 27 against 26 (one step). (c) holds: `x = −1` is not reached in 5000 steps and its ratio is `1.0000`. The measured counts are never below the predicted ones. The simple model `start · |x|^k` is slightly optimistic, because in the first steps the entry does not yet shrink at the full rate (the first ratios in the table of section 3 were `0.6` and `0.366` before settling at `0.333`).

**What would have changed my mind.** A ratio for `x = −0.5` different from `0.5` would have meant the sign of an eigenvalue matters and the modulus rule is wrong. A step count far above the prediction for `x = 0.99` would have meant that something other than the ratio controls the run. What this investigation does not show: anything about matrices that are not normal, about sizes above 2, or about shifted steps.

### Say it in one minute

"The QR eigenvalue iteration factors a matrix as Q times R and multiplies the factors in the other order. The new matrix is Q adjoint times the old one times Q: a unitary similarity, so the eigenvalues never change. That alone proves nothing about convergence. The convergence comes from a second fact: the k-th power factors as the accumulated Q product times a triangular matrix. With the leading-block invertibility conditions, its leading column spans are those of simultaneous power iteration. For a normal matrix whose eigenvalues have different, nonzero sizes, and invertible leading overlap blocks, the matrix tends to a diagonal one, with geometric error bounds governed by neighbouring eigenvalue-size ratios. Individual entries need not shrink by an exact fixed ratio at every step. Equal sizes can stall it; I can show that with a rotation or with the swap matrix. A shift subtracts a number from the diagonal before factoring and adds it back after; it replaces sizes by distances from the shift, and a shift read from the trailing block can speed convergence. A tie rule matters, but it does not guarantee progress on every input. Hessenberg form permits cheap steps when the implementation exploits the pattern, and a specific factorization policy keeps it. When the last coupling is small I set it to zero and split the problem. The size of that edit is exact; its effect on eigenvalues is bounded by the edit for a normal matrix and can be far larger otherwise. And in a report I keep three things apart: what is proved, what was measured, and what was a declared threshold."

## More practice, fully worked

### Problem 1 (routine, by hand)

Do one unshifted QR step on `A = [[3, 4], [4, 3]]` using a rotation for `Q`. Verify the trace and determinant, find the eigenvalues, and say what ratio the below-diagonal entry will shrink by in the long run.

**Solution.**

1. First column `(3, 4)`. Length `sqrt(9 + 16) = 5`.
2. `Q = (1/5) [[3, −4], [4, 3]]`. (Unit first column; second column a quarter turn from it.)
3. `R = Q^T A = (1/5) [[3·3 + 4·4, 3·4 + 4·3], [(−4)·3 + 3·4, (−4)·4 + 3·3]] = (1/5) [[25, 24], [0, −7]]`.
4. The entry below the diagonal of `R` is 0, so this is a valid factorization. The second diagonal entry is negative. That is allowed; the lesson's positive-diagonal convention would flip the sign of the second column of `Q` and of the second row of `R`.
5. `R Q = (1/25) [[25·3 + 24·4, 25·(−4) + 24·3], [0·3 + (−7)·4, 0·(−4) + (−7)·3]] = (1/25) [[171, −28], [−28, −21]]`.
6. Trace: before `3 + 3 = 6`; after `171/25 − 21/25 = 150/25 = 6`.
7. Determinant: before `9 − 16 = −7`; after `(171·(−21) − (−28)(−28))/625 = (−3591 − 784)/625 = −4375/625 = −7`.
8. Characteristic polynomial `t² − 6t − 7 = (t − 7)(t + 1)`. Eigenvalues 7 and −1, moduli 7 and 1.
9. Long-run ratio: `1/7`. The first step went from 4 to `28/25 = 1.12` in size, a factor `0.28`; later factors approach `1/7 ≈ 0.143`.
10. The diagonal `171/25 = 6.84` and `−21/25 = −0.84` is already near `(7, −1)`.

### Problem 2 (by hand, a prediction)

A real symmetric matrix has eigenvalues 8, 4 and 1, and the overlap conditions hold. (a) What are the neighbouring ratios in the theorem? Do those premises identify the slowest nonzero entry below the diagonal? (b) If a quantity shrinks by exactly `1/2` each step, after how many steps has it fallen by a factor of one million?

**Solution.**

1. Neighbouring ratios: `r_1 = 4/8 = 1/2` and `r_2 = 1/4`.
2. (a) These premises do not identify the slowest nonzero entry. Consider `A = [[8,0,0],[0,5/2,3/2],[0,3/2,5/2]]`. Its ordered eigenvectors are `e_1`, `(0,1,1)/sqrt(2)`, `(0,−1,1)/sqrt(2)`. Then `C_1 = [1]` and `C_2 = diag(1,1/sqrt(2))` are invertible.
3. QR steps that preserve these blocks keep `a_21 = a_31 = 0`. The lower 2-by-2 block has `|a_32| = 3·4^k/(16^k + 1)`, whose successive ratios tend to `1/4`. Here `(3,2)` is the only nonzero entry below the diagonal. The measured pattern from section 3 was for a different matrix; it is not a universal consequence of the theorem.
4. (b) Need `(1/2)^k ≤ 10^{−6}`, that is `2^k ≥ 10^6`.
5. `2^{19} = 524288 < 10^6` and `2^{20} = 1048576 ≥ 10^6`. So `k = 20`.
6. Check with logarithms: `log(10^6)/log(2) ≈ 19.93` (two decimal places), and the next whole number is 20.

Problem 5 measures a particular matrix with this spectrum.

### Problem 3 (find and repair the error)

A colleague accumulates the basis with `U = Q @ U` and reports: "U is orthogonal to rounding error, so the accumulation is right." Run the check that tests the claim, explain the result, and repair the code.

**Solution.** The right test is reconstruction of the input, `||A − U A_k U^T|| / ||A||`, not orthogonality of `U`.

<!-- run:078-20 -->
```python
import numpy as np

A = np.array([[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]])


def run(accumulate):
    Ak, U = A.copy(), np.eye(3)
    for _ in range(5):
        Q, R = np.linalg.qr(Ak)
        Ak = R @ Q
        U = accumulate(U, Q)
    return np.linalg.norm(A - U @ Ak @ U.T) / np.linalg.norm(A), np.linalg.norm(U.T @ U - np.eye(3))


for name, rule in [("U = Q @ U (as written)", lambda U, Q: Q @ U), ("U = U @ Q (repaired)  ", lambda U, Q: U @ Q)]:
    defect, orth = run(rule)
    print(f"{name}: relative reconstruction defect {defect:.3f}   U orthogonal to 1e-12: {bool(orth < 1e-12)}")
```
<!-- out:078-20 -->
```text
U = Q @ U (as written): relative reconstruction defect 0.066   U orthogonal to 1e-12: True
U = U @ Q (repaired)  : relative reconstruction defect 0.000   U orthogonal to 1e-12: True
```

Both versions give an orthogonal `U`, because any product of orthogonal matrices is orthogonal, in any order. Only the correct accumulation reconstructs the input to rounding level: the relative defect rounds to `0.066` with `Q @ U` and `0.000` with `U @ Q` at three decimal places. The displayed zero does not establish an exactly zero defect. The reason is the derivation in section 2: `A_2 = Q_1^T Q_0^T A Q_0 Q_1`, so the matrix that undoes two steps is `Q_0 Q_1`, with the newest factor on the right. `Q @ U` builds `Q_1 Q_0`. The repair is `U = U @ Q`.

### Problem 4 (explain aloud)

Explain to a colleague, in under a minute and without writing anything, why "QR iteration preserves the eigenvalues" and "QR iteration converges" are different claims, and give one example where the first holds and the second fails.

**Model answer.** "Each step replaces A by Q adjoint A Q. That is the same linear map in a rotated basis, so the eigenvalues are identical at every step. This is true for every square matrix and every valid factorization. Convergence is a claim about the entries: that the part below the diagonal goes to zero. It needs more: in the theorem I know, a normal matrix whose eigenvalues all have different nonzero sizes, and invertible leading overlap blocks. Take the matrix zero one, one zero. It is symmetric, with eigenvalues plus one and minus one, the same size. Its positive-diagonal QR factorization has Q equal to the matrix itself and R equal to the identity, so R times Q gives the same matrix back. A rotation QR flips the off-diagonal signs instead, keeping their size at one. Eigenvalues preserved, no progress at all, for ever. A shift of one fixes it in a single step."

### Problem 5 (coding)

Write a function that counts unshifted QR steps until every entry below the diagonal of a 3-by-3 matrix is at most a tolerance. Apply it to a symmetric matrix with eigenvalues 8, 4, 1 and tolerance `1e-6`. Before running, predict the count from the slowest ratio and the starting size.

**Solution.** Prediction for the chosen `V`: use `1/2` as a candidate slowest rate, based on the earlier measured example. Model the largest entry as `start · (1/2)^k` and solve for when it reaches `1e-6`. This is a heuristic count, not a theorem about every matrix with this spectrum or about the early steps.

<!-- run:078-18 -->
```python
import math

import numpy as np

V = np.array([[2.0, -2.0, 1.0], [2.0, 1.0, -2.0], [1.0, 2.0, 2.0]]) / 3.0
A = V @ np.diag([8.0, 4.0, 1.0]) @ V.T


def largest_below(M):
    return max(abs(M[1, 0]), abs(M[2, 0]), abs(M[2, 1]))


def steps_to(M, tol, limit=10_000):
    """Return (steps, final matrix, tolerance reached); a cap is not convergence."""
    Mk, k = M.copy(), 0
    while largest_below(Mk) > tol and k < limit:
        Q, R = np.linalg.qr(Mk)
        Mk = R @ Q
        k += 1
    return k, Mk, largest_below(Mk) <= tol


start = largest_below(A)
slowest = max(4 / 8, 1 / 4, 1 / 8)
predicted = math.ceil(math.log(1e-6 / start) / math.log(slowest))
measured, final, converged = steps_to(A, 1e-6)
print("tolerance reached:", bool(converged))
if not converged:
    raise RuntimeError("step budget exhausted; final block is unresolved")
print(f"largest entry below the diagonal at the start: {start:.6f}")
print(f"candidate ratio: {slowest}   predicted steps: {predicted}   measured steps: {measured}")
print("diagonal at the end:", np.diag(final).round(6).tolist())
```
<!-- out:078-18 -->
```text
tolerance reached: True
largest entry below the diagonal at the start: 2.444444
candidate ratio: 0.5   predicted steps: 22   measured steps: 22
diagonal at the end: [8.0, 4.0, 1.0]
```

- `V` is the orthonormal matrix used in section 3, so `A` is symmetric with eigenvalues 8, 4, 1.
- `largest_below(M)` returns the largest absolute value among the three entries below the diagonal.
- `steps_to(M, tol)` repeats `Q, R = np.linalg.qr(Mk)` and `Mk = R @ Q` while that largest value exceeds `tol`, counting steps; `limit` stops a run that would never end. The returned Boolean reports whether the tolerance was reached, and the caller checks it before treating the diagonal as the converged result.
- `predicted = math.ceil(math.log(1e-6 / start) / math.log(slowest))` solves `start · slowest^k ≤ 1e-6` for the smallest whole `k`.
- Output: the start is `2.444444`, so the prediction is 22 (two more than Problem 2's 20, because the start is above 1), and the measured count is 22. The final diagonal rounds to `[8.0, 4.0, 1.0]` at six decimal places.

### Problem 6 (connects to machine learning)

For the least-squares loss `L(w) = (1/(2n)) ||X w − y||²`, the Hessian is `H = X^T X / n` (lesson 047 defines the Hessian as the matrix of second partial derivatives). Gradient descent `w ← w − eta · gradient` is stable only when `eta · lambda < 2` for every eigenvalue `lambda` of `H` (chapter 18, section 18.2). Compute the eigenvalues of `H` with this lesson's method (shifted QR steps with deflation), compare with NumPy, and test the stability limit by running gradient descent slightly below and slightly above it.

**Solution.**

<!-- run:078-19 -->
```python
import numpy as np

rng = np.random.default_rng(1)
X = rng.standard_normal((50, 3)) * np.array([3.0, 1.0, 0.3])     # three input features on different scales
y = X @ np.array([1.0, -2.0, 0.5])
H = X.T @ X / 50                    # Hessian of the loss L(w) = (1/(2*50)) * ||X w - y||^2


def eigenvalues_by_qr(S, tau=1e-13, max_steps=200):
    """Real symmetric input: return status, resolved estimates, unresolved block, steps."""
    active, found, steps = S.copy(), [], 0
    while len(active) > 1:
        n = len(active)
        row = np.linalg.norm(active[n - 1, : n - 1])  # one-sided deletion norm
        if row <= tau * np.abs(np.diag(active)).max():
            found.append(active[n - 1, n - 1])
            active = active[: n - 1, : n - 1].copy()
            continue
        if steps >= max_steps:
            return "capped", sorted(found), active.copy(), steps
        a, b, d = active[n - 2, n - 2], active[n - 1, n - 2], active[n - 1, n - 1]
        delta = (a - d) / 2
        rho = np.hypot(delta, b)
        sigma = d if rho + abs(delta) == 0 else d - (1.0 if delta >= 0 else -1.0) * b * b / (rho + abs(delta))
        Q, R = np.linalg.qr(active - sigma * np.eye(n))
        active = R @ Q + sigma * np.eye(n)
        steps += 1
    if len(active) == 1:
        found.append(active[0, 0])
    return "complete", sorted(found), np.empty((0, 0)), steps


status, eigs, unresolved, steps = eigenvalues_by_qr(H)
print("Hessian result:", status)
if status != "complete":
    raise RuntimeError("unresolved Hessian block; cannot use its diagonal as eigenvalues")
print("eigenvalues by our QR iteration:", [round(float(x), 6) for x in eigs], f"({steps} steps)")
print("numpy.linalg.eigvalsh:          ", np.linalg.eigvalsh(H).round(6).tolist())
largest = eigs[-1]
print(f"largest curvature {largest:.6f}; step-size limit 2 / largest = {2 / largest:.6f}; "
      f"condition number {largest / eigs[0]:.1f}")

for factor in (0.95, 1.05):
    eta = factor * 2 / largest
    w = np.zeros(3)
    for _ in range(200):
        w = w - eta * (X.T @ (X @ w - y) / 50)
    loss = float(np.sum((X @ w - y) ** 2) / 100)
    print(f"step size {factor:.2f} x limit: loss after 200 steps = {loss:.3e}")

# A positive definite matrix on which this simple shift policy stalls.
S = np.array([[2.0, 0.0, 1.0], [0.0, 2.0, 0.0], [1.0, 0.0, 2.0]])
status, resolved, unresolved, steps = eigenvalues_by_qr(S)
print("stalling example:", status, "after", steps, "steps")
print("resolved estimates:", resolved, "unresolved block shape:", unresolved.shape)
print("independent eigenvalues:", np.linalg.eigvalsh(S).tolist())
```
<!-- out:078-19 -->
```text
Hessian result: complete
eigenvalues by our QR iteration: [0.068557, 0.787443, 6.859891] (3 steps)
numpy.linalg.eigvalsh:           [0.068557, 0.787443, 6.859891]
largest curvature 6.859891; step-size limit 2 / largest = 0.291550; condition number 100.1
step size 0.95 x limit: loss after 200 steps = 5.264e-06
step size 1.05 x limit: loss after 200 steps = 1.243e+17
stalling example: capped after 200 steps
resolved estimates: [] unresolved block shape: (3, 3)
independent eigenvalues: [1.0, 2.0, 3.0]
```

- `X` has 50 rows and 3 columns whose scales are 3, 1 and 0.3, so the curvatures differ a lot. `y` is made from known weights `(1, −2, 0.5)`, so the smallest possible loss is 0.
- `eigenvalues_by_qr` is the loop of section 7 for a full symmetric matrix: it tests the norm of the whole last row left of the diagonal against a declared threshold (`tau` times the largest absolute diagonal entry). A passing test yields a one-sided deflation as in section 7. Otherwise it does a nearest-block-root step if budget remains. The return includes `status`, sorted resolved estimates, the unresolved block, and the step count. A budget limit returns `"capped"`; it never labels an unresolved block's diagonal as eigenvalues. The caller requires `"complete"` before using the estimates for a step-size limit. Completion means this declared threshold passed, not a certified error bound.
- After the status line, the three eigenvalue estimates agree with `np.linalg.eigvalsh` to six decimals, after 3 steps.
- The largest curvature is `6.859891`, so the step-size limit is `2/6.859891 ≈ 0.291550` (six decimal places). The condition number (largest over smallest eigenvalue) is `100.1`.
- With a step size 5 percent below the limit, the loss after 200 steps is `5.264e-06`. With a step size 5 percent above it, the loss is `1.243e+17`: the iteration diverges.

The final test matrix is symmetric positive definite: its characteristic polynomial is `(t − 2)((t − 2)² − 1)`, so its eigenvalues are 1, 2, 3. This simple shift policy reaches its budget with a 3-by-3 block unresolved. The program reports that failure; its diagonal entries are not accepted as answers.

What this shows: the largest eigenvalue of the Hessian, a number this lesson's method computes, decides whether training with a fixed step size converges or blows up. What it does not show: anything about a Transformer's loss, whose Hessian is not constant and is far too large to store; there, a full factorization is impossible, and methods that need only products of the matrix with a vector, such as the power iteration of lesson 076, are the kind of tool that remains usable.

### Problem 7 (hard: how small is small enough?)

Let `H = [[1, 100], [eps, 1]]` with `eps > 0`. A program replaces `eps` by zero. (a) Find the eigenvalues before and after. (b) How small must `eps` be for the eigenvalues to move by at most `10^{−6}`? (c) What would the normal-matrix bound have suggested, and why does it not apply?

**Solution.**

1. Characteristic polynomial: `(t − 1)² − 100·eps`. (Determinant of `[[t − 1, −100], [−eps, t − 1]]`.)
2. Eigenvalues before: `t = 1 ± sqrt(100·eps) = 1 ± 10·sqrt(eps)`.
3. After the edit the matrix is `[[1, 100], [0, 1]]`, triangular, with both eigenvalues equal to 1.
4. (a) Each eigenvalue moves by `10·sqrt(eps)`.
5. (b) Need `10·sqrt(eps) ≤ 10^{−6}`, so `sqrt(eps) ≤ 10^{−7}`, so `eps ≤ 10^{−14}`.
6. At `eps = 10^{−14}` the edit has size `10^{−14}` and the movement is `10^{−6}`: one hundred million times the edit.
7. (c) The bound for a normal original matrix says each edited eigenvalue lies within the edit size of the original spectrum. If it applied, `eps ≤ 10^{−6}` would be enough. At `eps = 10^{−6}` the true movement is `10·10^{−3} = 10^{−2}`, ten thousand times more than that.
8. For `eps > 0`, `H H^T − H^T H = diag(10000 − eps², eps² − 10000)`. Thus `H` is nonnormal unless `eps = 100`. The bound does not apply to the small `eps` values in (b) and (c). At the permitted exception `eps = 100`, `H` is symmetric and normal, and the bound does apply.
9. Check of step 2 at `eps = 1/100`: eigenvalues `1 ± 1`, that is 2 and 0. Trace `2 + 0 = 2 = 1 + 1`; determinant `2·0 = 0 = 1·1 − 100·(1/100)`.

## Notebook

The companion notebook is [pq078_qr_eigenvalue_iteration_convergence_deflation_and_limits.ipynb](../../../notebooks/prereq_steps/pq078_qr_eigenvalue_iteration_convergence_deflation_and_limits.ipynb). It follows this lesson in order. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the 2-by-2 matrix for the exact step, the eigenvalues of the 3-by-3 test matrix, the fixed shift, the matrix and threshold of the deflation run, and the coupling of the nonnormal example. The notebook draws this lesson's figures live, adds a rate plot that follows your eigenvalues, and ends with five "Try it" exercises with worked answer cells.

## Sources

The source list records checks made on 2026-12-08. For the second review repair, source 6 was reopened at its versioned URL, and sources 11–13 were opened for the added explanations. The other entries retain the earlier source-check record.

**Primary sources**

1. J. G. F. Francis, "The QR Transformation: A Unitary Analogue to the LR Transformation, Part 1", *The Computer Journal*, volume 4, issue 3, 1961, pages 265–271, <https://academic.oup.com/comjnl/article/4/3/265/380632>, accessed 2026-12-08. The original paper of the method. Only the abstract page was readable; it states that the algorithm is similar to the LR transformation with all transformations unitary, and that first reducing the matrix to almost triangular form greatly reduces the work. Used for the attribution of the method and for the role of Hessenberg form (sections 1 and 6).
2. E. Anderson and others, *LAPACK Users' Guide*, third edition, SIAM, section "Eigenvalues, Eigenvectors and Schur Factorization", <https://www.netlib.org/lapack/lug/node50.html>, accessed 2026-12-08. States that a general matrix is reduced to upper Hessenberg form "which is zero below the first subdiagonal" by `xGEHRD`, that the Hessenberg matrix is reduced to Schur form by `xHSEQR`, and that the eigenvalues are obtained from the diagonal of the Schur form. Used in the "Why a researcher cares" parts of sections 1 and 6 and in "Where this lives in real systems".
3. The same guide, section "Symmetric Eigenproblems", <https://www.netlib.org/lapack/lug/node48.html>, accessed 2026-12-08. States that a real symmetric or complex Hermitian matrix is reduced to real tridiagonal form, that `xSTEQR` "uses the implicitly shifted QR algorithm", and that `xSTEDC` uses a divide and conquer algorithm and is used by drivers with names ending in `-EVD`. Used in section 6 and in "Where this lives in real systems".
4. LAPACK source file `dhseqr.f`, <https://www.netlib.org/lapack/double/dhseqr.f>, accessed 2026-12-08. Its header states that `DHSEQR` computes the eigenvalues of a Hessenberg matrix and the Schur form `T`, "an upper quasi-triangular matrix", and its comments refer to the "number of simultaneous shifts in a multishift QR iteration" and to a "deflation window". Used in sections 1 and 5.
5. NumPy Developers, "`numpy.linalg.qr`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.linalg.qr.html>, accessed 2026-12-08. States "Compute the qr factorization of a matrix", the default mode `'reduced'`, and that it is an interface to the LAPACK routines `dgeqrf`, `zgeqrf`, `dorgqr` and `zungqr`. The page makes no statement about the signs of the diagonal of `R`. Used in every NumPy snippet and in the remark on signs in section 1.
6. NumPy Developers, "`numpy.linalg.eigvalsh`", NumPy v2.5 Manual, <https://numpy.org/doc/2.5/reference/generated/numpy.linalg.eigvalsh.html>, reopened 2026-12-08 for this second repair. It accepts a "complex Hermitian or real symmetric matrix" and returns "eigenvalues in ascending order" without eigenvectors. The default is `UPLO='L'`; the routine reads that triangle and uses LAPACK `_syevd` or `_heevd`. Used in sections 1, 7 and 9.
7. NumPy Developers, "`numpy.linalg.eigvals`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigvals.html>, accessed 2026-12-08. States that it computes the eigenvalues of a general matrix and is implemented with the `_geev` LAPACK routines. Used in sections 1, 5 and 7.
8. Python Software Foundation, "`math` — Mathematical functions", Python 3.13 documentation, <https://docs.python.org/3.13/library/math.html>, accessed 2026-12-08. States that `math.hypot(*coordinates)` returns the Euclidean norm `sqrt(sum(x**2 for x in coordinates))`. Used in snippets 078-10 and 078-12.
9. Python Software Foundation, "`fractions` — Rational numbers", Python 3.13 documentation, <https://docs.python.org/3.13/library/fractions.html>, accessed 2026-12-08. The `Fraction` type used in the exact snippets 078-01, 078-06 and 078-08.

10. NumPy Developers, "`numpy.hypot`", <https://numpy.org/doc/2.5/reference/generated/numpy.hypot.html>, opened 2026-12-08 for this repair. The page says "Given the “legs” of a right triangle, return its hypotenuse." and "Equivalent to `sqrt(x1**2 + x2**2)`, element-wise." Used for the meaning of `hypot` in section 6; the finite-range limit was checked by execution.

11. NumPy Developers, "Indexing on ndarrays", NumPy v2.5 Manual, <https://numpy.org/doc/2.5/user/basics.indexing.html>, opened 2026-12-08 for this second repair. "`newaxis` is an alias for `None`"; it inserts a length-one axis. Used for `[:, None]` in sections 2 and 5.
12. NumPy Developers, "Broadcasting", NumPy v2.5 Manual, <https://numpy.org/doc/2.5/user/basics.broadcasting.html>, opened 2026-12-08 for this second repair. Shape comparison "starts with the trailing (i.e. rightmost) dimension"; equal dimensions or dimensions of size 1 are compatible. Used for row and column scaling in sections 2 and 5.
13. NumPy Developers, "`numpy.tril`", NumPy v2.5 Manual, <https://numpy.org/doc/2.5/reference/generated/numpy.tril.html>, opened 2026-12-08 for this second repair. "k = 0 (the default) is the main diagonal"; negative offsets lie below it. Used for triangular diagnostics in sections 6 and 9.

**Secondary sources to expand with**

- Wikipedia, "QR algorithm", <https://en.wikipedia.org/wiki/QR_algorithm>: a short overview. It states that the algorithm "was developed in the late 1950s by John G. F. Francis and by Vera N. Kublanovskaya, working independently", describes the basic step ("multiply the factors in the reverse order, and iterate"), and discusses Hessenberg form, shifts and deflation in practical implementations.
- Wikipedia, "Hessenberg matrix", <https://en.wikipedia.org/wiki/Hessenberg_matrix>: the definition (`a_{i,j} = 0` for `i > j + 1`), the statement that "the product of a Hessenberg matrix with a triangular matrix is again Hessenberg", and the reduction by Householder transformations in `n − 2` steps.
- L. N. Trefethen and D. Bau, *Numerical Linear Algebra*, SIAM, 1997, book page <https://people.maths.ox.ac.uk/trefethen/text.html>: the standard textbook treatment of this lesson's topics. Only the book's web page was opened, not the chapters.

**Unverified**

- The pattern "entry `(i, j)` below the diagonal shrinks like `|lambda_i/lambda_j|` per step" is measured in snippet 078-05 for one matrix and is consistent with this lesson's theorem. No source stating it in general was opened, and the lesson does not prove it.
- Cubic convergence of the trailing-diagonal shift is measured in snippet 078-12 for one 2-by-2 matrix. Lesson 076 proves a local cubic bound for Rayleigh quotient iteration; no source was opened for a general theorem about shifted QR, and none is claimed.
- The full text of Francis's paper was behind a paywall; only its abstract was read.
