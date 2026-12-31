# ML02 Linear regression, residual geometry and an accepted QR solve

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. After each section there is a "Step by step" part that slows the section down: how to say each formula aloud, which questions to ask about it, every calculation and proof by hand with one operation per step, the same calculation in Python explained line by line (plain Python and `fractions.Fraction` first, then NumPy and SymPy), and a picture. Run every snippet yourself and predict its output before you run it. Two small data sets carry the whole layer. The **five-point data set** `x=[0,1,2,3,4]`, `y=[1,3,2,5,4]` is used to fit a line three ways. The **three-point fixture** of worked example 1, `x=[0,1,2]`, `y=[1,2,2]`, is small enough for every projection, norm and back-substitution to be done by hand; [lesson 027](../../../lessons/03_linear_algebra/027_orthogonality_least_squares_and_qr.md) uses the same three points, so you can compare.

Numerical examples here remain declared hand fixtures and small development
controls. The separately accepted first finite-regression study is retained in
the linked learner package; use its protocol and report when reading those observations.

## Prerequisites

Read [ML01](ml01_supervised_tasks_risk_and_splits.md),
[021 shapes](../../../lessons/03_linear_algebra/021_vectors_and_shapes.md),
[022 projections](../../../lessons/03_linear_algebra/022_dot_products_norms_and_projections.md),
[023 matrix maps](../../../lessons/03_linear_algebra/023_matrices_and_linear_maps.md),
[025 rank](../../../lessons/03_linear_algebra/025_spaces_bases_rank_and_nullspace.md),
[027 least squares](../../../lessons/03_linear_algebra/027_orthogonality_least_squares_and_qr.md),
[045 multivariable derivatives and gradients](../../../lessons/05_calculus/045_multivariable_derivatives_and_jacobians.md),
[063 rounding](../../../lessons/07_scientific_python/063_floating_point_rounding_and_error.md),
[064 ndarray contracts](../../../lessons/07_scientific_python/064_numpy_dtypes_ownership_and_numerical_contracts.md)
and [067 numerical Householder QR](../../../lessons/08_deeper_linear_algebra/067_numerical_orthogonality_householder_qr_and_least_squares.md).
The [accepted project 06 protocol](../../../projects/06_numerical_qr/PROTOCOL.md)
states the implementation's narrower machine contract.

## Learning goals

Translate an affine regression equation into an ordered design matrix. Derive
least-squares stationarity and uniqueness under full column rank. Compute
coefficients, fitted values, residuals and error by hand. Explain why QR uses
an orthogonal projection without forming a normal-equation solve, and distinguish
exact identifiability, a numerical rank heuristic and population prediction risk.

## A linear parameter model may have nonlinear features

For one feature, the prediction is `raw(x)=a+b x`, with intercept a and slope b.
The parameter vector is θ=[a,b], in that order. “Linear regression” means the
prediction is linear in its coefficients when the features are fixed; it may
use fixed nonlinear features such as x². This first module uses only a constant
and raw x; it does not select polynomial degree or fit a scaler.

For m observations, design A has shape(m,2), row i equal to [1,x_i]. Targets
y have shape(m,), parameters θ shape(2,), and fitted values Aθ shape(m,).
The column of ones is an intercept feature; adding it does not add another
observed measurement. Order is part of the contract: interpreting [a,b] as
[b,a] silently changes predictions even if both numbers were correctly computed.

### Step by step: a model that is linear in its coefficients, and its design matrix

This part slows down four ideas: what "linear in the coefficients" means, how a list of observations becomes the design matrix A, the shapes of every object, and why the order of the coefficients is part of the contract.

**Say it aloud.**

- `raw(x)=a+b x`. Symbol by symbol: "raw of x equals a plus b times x." By meaning: "the raw prediction is an intercept plus a slope times the input." "Raw" means "before any clipping": ML01 clips predictions to [0, 4] for evaluation; the fit itself uses the unclipped value.
- `θ=[a,b]`. "Theta is the vector a, b, in that order." θ is the Greek letter theta. Say "the intercept first, the slope second".
- `A` has shape `(m,2)`. "A is m by two": m rows, one per observation, and two columns, one per coefficient.
- Row i of A is `[1,x_i]`. "Row i of A is one, x sub i."
- `Aθ`. "A times theta", or "A applied to theta". By meaning: "every row's prediction, all at once".
- Say "the model is linear in θ". Do not say "the model is a straight line" when the features include x²: the curve can bend, but the coefficients still enter only by multiplication and addition.

**How to think about it.**

1. What kind of object is each thing? x and y are lists of m numbers. A is a table of numbers with m rows and 2 columns. θ is a list of 2 numbers. Aθ is a list of m numbers.
2. What does "linear in the coefficients" mean exactly? If you fix the features, the prediction for one row is `A_(i,1)θ₁+A_(i,2)θ₂`: each coefficient is multiplied by a fixed number, and the products are added. Doubling θ doubles every prediction; adding two coefficient vectors adds their predictions. That is the definition of linear (lesson 023). It says nothing about how a feature depends on x.
3. What is fixed and what varies? When we fit, A and y are fixed (they come from the data) and θ varies. When we predict, θ is fixed and x varies.
4. What would break it? A feature that depends on θ, such as `exp(θ₂ x)`: then the prediction is not linear in θ, and nothing in this lesson applies.
5. What is the smallest example? One observation `(x₁,y₁)=(2,2)`: A is the 1-by-2 table `[[1,2]]`, and `Aθ=a+2b`.
6. What is it NOT saying? A column of ones is not a measurement. It is a fixed feature whose coefficient is the intercept.

**By hand, every step.** Build the design for the five-point data set `x=[0,1,2,3,4]`, `y=[1,3,2,5,4]`.

1. There are m=5 observations, so A has 5 rows.
2. The model has 2 coefficients (a and b), so A has 2 columns.
3. Column 1 multiplies a. The prediction contains a once in every row, so column 1 is `[1,1,1,1,1]`.
4. Column 2 multiplies b. The prediction contains `b x_i` in row i, so column 2 is x itself: `[0,1,2,3,4]`.
5. So `A=[[1,0],[1,1],[1,2],[1,3],[1,4]]`, shape (5,2).
6. Try θ=[1.4, 0.8]. Row 1: `1·1.4+0·0.8=1.4`. Row 2: `1·1.4+1·0.8=2.2`. Row 3: `1.4+1.6=3.0`. Row 4: `1.4+2.4=3.8`. Row 5: `1.4+3.2=4.6`. So `Aθ=[1.4,2.2,3.0,3.8,4.6]`.
7. Shape check: (5,2) times (2,) gives (5,): the inner sizes 2 and 2 match and cancel (lesson 021).
8. A nonlinear feature: add the column `x²=[0,1,4,9,16]`. Now A has shape (5,3) and θ has 3 entries `[a,b,c]`; the prediction `a+b x+c x²` is a parabola in x but is still linear in `[a,b,c]`.

**In Python, line by line.** First the rows in plain Python, then the same table in NumPy with its shapes.

<!-- run:ML02-01 -->
```python
import numpy as np

x = [0, 1, 2, 3, 4]                      # one feature, five observations
y = [1, 3, 2, 5, 4]                      # five targets

# Plain Python: each row of the design is [1, x_i]: an intercept column, then the feature.
A_rows = [[1, xi] for xi in x]
for i, row in enumerate(A_rows):
    print("row", i, ":", row)

# NumPy: the same table, with its shape.
A = np.column_stack([np.ones(len(x)), x])
print("A shape", A.shape, " y shape", np.array(y).shape)

theta = np.array([1.4, 0.8])             # [a, b]: intercept first, slope second
print("A @ theta =", A @ theta, " shape", (A @ theta).shape)

# A fixed nonlinear feature keeps the model linear in its parameters.
A_quad = np.column_stack([np.ones(len(x)), x, np.square(x)])
print("design with x^2 column, shape", A_quad.shape)
print(A_quad)
```

<!-- out:ML02-01 -->
```text
row 0 : [1, 0]
row 1 : [1, 1]
row 2 : [1, 2]
row 3 : [1, 3]
row 4 : [1, 4]
A shape (5, 2)  y shape (5,)
A @ theta = [1.4 2.2 3.  3.8 4.6]  shape (5,)
design with x^2 column, shape (5, 3)
[[ 1.  0.  0.]
 [ 1.  1.  1.]
 [ 1.  2.  4.]
 [ 1.  3.  9.]
 [ 1.  4. 16.]]
```

- Line 7: a list comprehension. For each `xi` in x it builds the two-element list `[1, xi]`. Say: "A rows is the list of one, x i, for each x i in x."
- Lines 8 and 9: `enumerate` gives the position i (from 0) with each row.
- Line 12: `np.ones(len(x))` is five ones; `np.column_stack` puts the two lists side by side as columns. The result is a (5, 2) array of floats.
- Line 13: `.shape` is the tuple of sizes. y is (5,): one axis of length 5, not a 5-by-1 table.
- Line 15: the coefficient vector in the order the columns were stacked.
- Line 16: `@` is matrix multiplication. Compare with step 6 of the hand calculation: 1.4, 2.2, 3.0, 3.8, 4.6.
- Line 19: `np.square(x)` squares each entry; the third column is x².

**Common mistake.** Reading `[a,b]` as `[b,a]`. Both numbers are right; their roles are swapped. Exercise 10 asks for the result; here it is computed, and then made in a second way, by stacking the design columns in the other order.

<!-- run:ML02-02 -->
```python
from fractions import Fraction

x = [0, 1, 2]
theta = [Fraction(7, 6), Fraction(1, 2)]          # the fitted vector, in the order [a, b]

right = [theta[0] + theta[1] * xi for xi in x]      # a + b x
a_wrong, b_wrong = theta[1], theta[0]               # the mistake: read [a, b] as [b, a]
wrong = [a_wrong + b_wrong * xi for xi in x]
print("correct order [a, b]:", [str(v) for v in right])
print("swapped order [b, a]:", [str(v) for v in wrong])
print("rows that agree:", [i for i in range(3) if right[i] == wrong[i]])

# The same mistake made by building the design with its columns in the other order.
import numpy as np
A_good = np.column_stack([np.ones(3), x])
A_swapped = np.column_stack([x, np.ones(3)])
coef_good = np.linalg.lstsq(A_good, [1.0, 2.0, 2.0], rcond=None)[0]
coef_swapped = np.linalg.lstsq(A_swapped, [1.0, 2.0, 2.0], rcond=None)[0]
print("coefficients from [1, x]:", np.round(coef_good, 6), "  from [x, 1]:", np.round(coef_swapped, 6))
print("predicting with A_good and the swapped-design coefficients:", np.round(A_good @ coef_swapped, 6))
```

<!-- out:ML02-02 -->
```text
correct order [a, b]: ['7/6', '5/3', '13/6']
swapped order [b, a]: ['1/2', '5/3', '17/6']
rows that agree: [1]
coefficients from [1, x]: [1.166667 0.5     ]   from [x, 1]: [0.5      1.166667]
predicting with A_good and the swapped-design coefficients: [0.5      1.666667 2.833333]
```

Read the output. The swapped coefficients agree with the right ones at row 1 (x=1), because there `a+b·1=b+a·1`. A test that checks only that one row passes, and the model is still wrong at every other input. `np.linalg.lstsq` (the library least-squares solver, used here only as a reference) returns coefficients in the order of the columns it was given; it cannot know which order you meant. How to notice the mistake: always check predictions at two or more distinct inputs, and store the coefficients with their names (`{"intercept": ..., "slope": ...}`), not as a bare pair.

**Why a researcher cares.** A linear probe reads a property from fixed internal activations using an affine score `z=Xw+b`: X has one feature column per activation unit, w holds their weights, and b is the intercept. The score is linear in the combined coefficients `[b,w]`, even when the fixed features came from a nonlinear network. A probe fitted by squared error is a least-squares fit. The `linear_probe` in `code/13_interpretability.py` lines 215 to 243 instead fits a binary classifier with logistic loss and an L2 weight penalty.

**How to think about it.** For a binary label y in {0,1}, logistic loss measures how little probability the classifier assigns to the observed label. Convert the score z to `p=1/(1+exp(−z))`, the probability assigned to label 1. The loss is `−log(p)` if y=1 and `−log(1−p)` if y=0; log is the natural logarithm. At z=0, p=1/2, so either label gives loss `log(2)≈0.693147` (rounded to six decimal places). Say: "minus the log of the probability assigned to the observed label." The cited code averages this loss and adds `l2·Σ_j w_j²`, an **L2 penalty** that charges for large weights; its default l2 is 0.01. Its score is linear in the coefficients, but its probability and its decision `z>0` are not. This lesson's squared-loss normal equations and residual-orthogonality proof do not apply to that objective. The column-order requirement still applies: a probe's weights need the same activation order during fitting and use.

## Glossary and spoken notation

| Symbol/term | Read aloud | Role |
| --- | --- | --- |
| Aᵀr | “A transpose applied to residual r” | Dot products of each feature column with residual |
| θhat | “theta hat” | Fitted coefficient vector, not the true generating mechanism |
| r=y−Aθ | “observed minus fitted residual” | Stored sign convention in this lesson/project |
| SSE=‖r‖² | “sum of squared errors” | Sum, not mean; target units squared |
| MSE=SSE/m | “mean squared error” | Empirical average on the specified rows |
| Thin QR | “thin Q R factorization” | For tall full-rank A, Q(m,2), R(2,2) with QᵀQ=I |
| Stationarity | “zero first-order parameter sensitivity” | Aᵀr=0 in exact least squares |
| Identifiability | “different parameters make distinguishable fitted values” | Full column rank for this unregularized finite design |
| rank_rtol | “rank relative tolerance” | An accepted solver's rejection policy, not a rank theorem |

The residual sign differs from ML01's loss error g−y, but its squared loss is
the same. Preserve one sign in derivative and diagnostic calculations.

### Step by step: every symbol of the glossary, computed on the fixture

This part takes the nine rows of the table one at a time, says each symbol aloud, and computes it on the three-point fixture `x=[0,1,2]`, `y=[1,2,2]` with the fitted coefficients `θhat=[7/6,1/2]` from worked example 1.

**Say it aloud.**

- `Aᵀr`: "A transpose r". By meaning: "the dot product of each column of A with the residual", one number per column. The small raised T is the **transpose**: the rows of `Aᵀ` are the columns of A (lesson 023).
- `θhat`: "theta hat". The hat marks a value computed from data. Say "the fitted coefficients", never "the true coefficients": nothing here says the data came from a line.
- `r=y−Aθ`: "r equals y minus A theta". By meaning: "observed minus fitted". The sign is a choice of this lesson. ML01 used `g(x)−y`, the opposite sign; the square is the same.
- `SSE=‖r‖²`: "S S E equals the squared norm of r", the **sum** of the squared residuals. The double bars `‖ ‖` are the Euclidean length (lesson 022); squaring it removes the square root.
- `MSE=SSE/m`: "M S E equals S S E over m", the **mean** of the squared residuals.
- "Thin QR": "Q is m by two with orthonormal columns, R is two by two and upper triangular." Orthonormal means: each column has length 1, and different columns have dot product 0. Upper triangular means: every entry below the diagonal is 0.
- "Stationarity": "the gradient is zero", here `Aᵀr=0`. "Stationary" means "a small change of θ does not change the loss to first order".
- "Identifiability": "different coefficient vectors give different fitted values". For this design it holds exactly when the columns of A are independent (full column rank, lesson 025).
- `rank_rtol`: "rank relative tolerance". A number in a solver's rejection rule, defined in the boundary section.

**How to think about it.**

1. Which of these are numbers and which are lists? θhat, r and `Aᵀr` are lists (vectors) of lengths 2, m and 2. SSE, MSE and rank_rtol are single numbers. Q and R are tables.
2. Which are in target units? r is in the units of y. SSE and MSE are in units of y squared. θhat has mixed units: a is in y units; b is in y units per x unit.
3. Which depend on the rows used? All of r, SSE, MSE and θhat. Say "training residual" and "training MSE" to keep that visible.
4. What is SSE NOT? It is not an average. A data set with twice as many rows has roughly twice the SSE for the same quality of fit. Compare data sets by MSE.

**By hand, every step.**

1. Fitted values `Aθhat`: row 1 `7/6+0·1/2=7/6`; row 2 `7/6+1/2=7/6+3/6=10/6=5/3`; row 3 `7/6+2·1/2=7/6+6/6=13/6`.
2. Residuals `r=y−Aθhat`: `1−7/6=6/6−7/6=−1/6`; `2−5/3=6/3−5/3=1/3`; `2−13/6=12/6−13/6=−1/6`.
3. `Aᵀr`, first entry (column of ones): `1·(−1/6)+1·(1/3)+1·(−1/6)=−1/6+2/6−1/6=0`.
4. `Aᵀr`, second entry (column x): `0·(−1/6)+1·(1/3)+2·(−1/6)=0+2/6−2/6=0`.
5. So `Aᵀr=[0,0]`: θhat is stationary.
6. SSE: `(−1/6)²+(1/3)²+(−1/6)²=1/36+4/36+1/36=6/36=1/6`.
7. MSE: `(1/6)/3=1/18≈0.0556`.
8. Shapes of the thin QR: A is (3,2), so Q is (3,2) and R is (2,2).
9. Rank: the two columns `[1,1,1]` and `[0,1,2]` are not multiples of each other (a multiple of `[1,1,1]` has three equal entries), so the rank is 2: full column rank, identifiable.
10. Here m is the number of rows (3), and n is the number of design columns (2). For float64, eps is the spacing from 1 to the next larger representable number: `eps=2⁻⁵²`. The rank_rtol default is `max(m,n)·eps=3·2⁻⁵²≈6.66×10⁻¹⁶`. This is a dimensionless tolerance, not a measured rank.

**In Python, line by line.**

<!-- run:ML02-03 -->
```python
from fractions import Fraction

import numpy as np

A = [[1, 0], [1, 1], [1, 2]]
y = [1, 2, 2]
theta_hat = [Fraction(7, 6), Fraction(1, 2)]                    # theta hat: fitted, not "true"

fitted = [row[0] * theta_hat[0] + row[1] * theta_hat[1] for row in A]
r = [yi - fi for yi, fi in zip(y, fitted)]                      # r = y - A theta: observed minus fitted
At_r = [sum(A[i][j] * r[i] for i in range(3)) for j in range(2)]  # entry j: column j dotted with r
sse = sum(ri * ri for ri in r)
print("theta hat =", [str(t) for t in theta_hat])
print("r = y - A theta hat =", [str(v) for v in r])
print("A^T r =", [str(v) for v in At_r], "  (stationarity: both zero)")
print("SSE = ||r||^2 =", sse, "   MSE = SSE/m =", sse / 3)

Q, R = np.linalg.qr(np.array(A, dtype=float))                   # thin QR
print("thin QR shapes: Q", Q.shape, " R", R.shape, "  Q^T Q = I:", np.allclose(Q.T @ Q, np.eye(2)))
print("rank of A:", np.linalg.matrix_rank(np.array(A, dtype=float)), " (full column rank: identifiable)")
print("rank_rtol default = max(m, n) * eps =", max(3, 2) * np.finfo(np.float64).eps)
```

<!-- out:ML02-03 -->
```text
theta hat = ['7/6', '1/2']
r = y - A theta hat = ['-1/6', '1/3', '-1/6']
A^T r = ['0', '0']   (stationarity: both zero)
SSE = ||r||^2 = 1/6    MSE = SSE/m = 1/18
thin QR shapes: Q (3, 2)  R (2, 2)   Q^T Q = I: True
rank of A: 2  (full column rank: identifiable)
rank_rtol default = max(m, n) * eps = 6.661338147750939e-16
```

- Line 9: one fitted value per row, `row[0]·a+row[1]·b`. With Fractions the result is exact.
- Line 10: `zip(y, fitted)` pairs each target with its fitted value; the residual is target minus fitted.
- Line 11: entry j of `Aᵀr` is `Σ_i A[i][j]·r[i]`: walk down column j and multiply by r. This is the definition of the transpose product written as a loop.
- Line 18: `np.linalg.qr` returns the thin factorization by default (mode "reduced", NumPy documentation, primary sources).
- Line 19: `np.allclose` is true when two arrays agree to small tolerances; it checks `QᵀQ=I` up to rounding.
- Line 20: `np.linalg.matrix_rank` counts singular values above a tolerance (lesson 029 explains singular values). It is a numerical decision; for this small integer design it agrees with step 9.
- Line 21: `np.finfo(np.float64).eps` is `2⁻⁵²`, the gap between 1.0 and the next larger float64.

**Why a researcher cares.** These symbols are the vocabulary of every fitting log you will read. When a fitting script prints "loss", ask which of SSE or MSE it means and on which rows. When it prints coefficients, ask in which order. The glossary's last row matters most: a rejection by `rank_rtol` is a policy decision of the code, not a fact about the data, and a report should say so.

## Derive least squares without trusting a library

Minimize `L(θ)=‖y−Aθ‖²=Σ_i(y_i−Σ_k A_(i,k)θ_k)²`. For parameter j,
the squared-error chain rule from 045 gives the component derivative
`∂L/∂θ_j=−2Σ_i A_(i,j)(y_i−Σ_k A_(i,k)θ_k)`, with the other coefficients
held fixed. The **gradient** ∇L, read “gradient of L,” is the ordered vector
of those partial derivatives, matching θ's column order. Collecting them gives
`∇L(θ)=−2Aᵀ(y−Aθ)`. Thus a stationary fit satisfies the normal equations
`AᵀA θ=Aᵀy`. These are mathematical identities, not an instruction to invert
AᵀA in numerical code.

Suppose θhat satisfies Aᵀrhat=0. For any perturbation d,

```text
‖y−A(θhat+d)‖² = ‖rhat−Ad‖²
                   = ‖rhat‖² − 2 dᵀAᵀrhat + ‖Ad‖²
                   = ‖rhat‖² + ‖Ad‖².
```

This proves a global minimum. If A has full column rank, Ad=0 implies d=0,
so the minimizer is unique. If A is rank deficient, a nonzero null-space d
gives the same predictions and loss: parameters are not unique. The proof
does not supply a machine-precision rank decision or prove that fitting
this model yields low population risk.

For the one-feature intercept design, two distinct observed x values make the
columns independent: if a+b x_i=0 for every row, subtracting two distinct-row
equations gives b=0 then a=0. If all x values coincide, infinitely many
intercept/slope pairs can produce the same constant fit on those rows.

### Step by step: least squares three ways for five points, the gradient, and the proof of the minimum

This part slows down the derivation: the loss written out for five points, its two partial derivatives by hand, the normal equations solved by hand, two more routes to the same line, the perturbation proof one line at a time, and why two distinct x values make the answer unique.

**Say it aloud.**

- `L(θ)=‖y−Aθ‖²`. "L of theta equals the squared norm of y minus A theta." By meaning: "the loss of a coefficient vector is the sum of its squared residuals", the SSE as a function of θ.
- `∂L/∂θ_j`. "The partial derivative of L with respect to theta j": how fast L changes when θ_j alone changes and every other coefficient is held fixed (lesson 045).
- `∇L(θ)=−2Aᵀ(y−Aθ)`. "The gradient of L at theta equals minus two times A transpose times, open parenthesis, y minus A theta, close parenthesis." By meaning: "form the observed-minus-fitted residual first, then take its dot product with each column and multiply by minus two."
- `AᵀAθ=Aᵀy`. "A transpose A theta equals A transpose y": the **normal equations**. "Normal" here means "perpendicular", because they say the residual is perpendicular to every column.
- `‖rhat−Ad‖²=‖rhat‖²+‖Ad‖²`. "The squared norm of r hat minus A d equals the squared norm of r hat plus the squared norm of A d": Pythagoras.

**How to think about it.**

1. What varies? Only θ. A and y are the data, fixed for the whole derivation.
2. What kind of object is L? A function from two numbers (a, b) to one number. Its graph over the (a, b) plane is a bowl (the right panel of the picture below).
3. What does the gradient say? It points in the direction in which L rises fastest. At the bottom of the bowl it is zero in every direction.
4. Why is "gradient zero" not yet a proof of the minimum? A zero gradient also happens at a maximum or a saddle. The perturbation argument closes that gap: it shows that every other θ is worse or equal.
5. What would break uniqueness? A direction d with `Ad=0` and `d≠0`: moving θ along d changes nothing. That happens exactly when the columns are dependent.
6. What is it NOT saying? Nothing here says the line predicts new data well. The derivation is about the rows you fitted.

**By hand, every step: the loss and its gradient for five points.** Data `x=[0,1,2,3,4]`, `y=[1,3,2,5,4]`, residual `r_i=y_i−a−b x_i`.

1. Write the loss: `L(a,b)=Σ_i (y_i−a−b x_i)²`, five terms.
2. Differentiate one term with respect to a, holding b fixed. The chain rule: the derivative of `u²` is `2u` times the derivative of u, and the derivative of `u=y_i−a−b x_i` with respect to a is −1. So the term contributes `2r_i·(−1)=−2r_i`.
3. Add the five terms: `∂L/∂a=−2Σ_i r_i`.
4. With respect to b: the derivative of `u` with respect to b is `−x_i`, so the term contributes `2r_i·(−x_i)`, and `∂L/∂b=−2Σ_i x_i r_i`.
5. These two numbers are `−2` times `[1,1,1,1,1]·r` and `−2` times `x·r`: that is `−2Aᵀr`, the general formula with A's two columns.
6. Evaluate at `(a,b)=(1,0)`: residuals `y−1=[0,2,1,4,3]`. `Σr=0+2+1+4+3=10`, so `∂L/∂a=−20`. `Σx r=0·0+1·2+2·1+3·4+4·3=0+2+2+12+12=28`, so `∂L/∂b=−56`.
7. Both derivatives are negative: sufficiently small increases in either a or b lower the loss. Here `(1,0)` is the parameter point `(a,b)`, not a point on the data plot. Its model is the horizontal line `ŷ=1`, below four of the five targets; at x=1 it predicts 1, not 0.

**By hand, every step: way 1, the normal equations.**

1. `AᵀA` holds the dot products among the columns. Ones with ones: `1+1+1+1+1=5`. Ones with x: `Σx=0+1+2+3+4=10`. x with x: `Σx²=0+1+4+9+16=30`. So `AᵀA=[[5,10],[10,30]]`.
2. `Aᵀy` holds the dot products of the columns with y. Ones with y: `Σy=1+3+2+5+4=15`. x with y: `Σxy=0·1+1·3+2·2+3·5+4·4=0+3+4+15+16=38`. So `Aᵀy=[15,38]`.
3. The equations: `5a+10b=15` and `10a+30b=38`.
4. Divide the first by 5: `a+2b=3`, so `a=3−2b`.
5. Put this into the second: `10(3−2b)+30b=38`, which is `30−20b+30b=38`, so `10b=8` and `b=4/5`.
6. Back into step 4: `a=3−2·4/5=15/5−8/5=7/5`.
7. Fitted values `7/5+(4/5)x`: `7/5, 11/5, 15/5=3, 19/5, 23/5`.
8. Residuals: `1−7/5=−2/5`, `3−11/5=4/5`, `2−3=−1`, `5−19/5=6/5`, `4−23/5=−3/5`.
9. Check `Aᵀr=0`. Sum: `(−2+4−5+6−3)/5=0/5=0`. x-weighted: `(0·(−2)+1·4+2·(−5)+3·6+4·(−3))/5=(0+4−10+18−12)/5=0`.
10. SSE: `(4+16+25+36+9)/25=90/25=18/5=3.6`.

**By hand: why the centered slope formula works.**

Define `xbar=(1/m)Σ_i x_i` and `ybar=(1/m)Σ_i y_i`, with m>0. Say "x bar, the mean input" and "y bar, the mean target." Each mean is the sum over the m observations divided by m. For the five points, these are `10/5=2` and `15/5=3`.

1. The first normal equation is `Σ(y_i−a−b x_i)=0`. Divide by m: `ybar−a−b xbar=0`, hence `a=ybar−b xbar`.
2. Substitute into each residual: `y_i−(ybar−b xbar)−b x_i=(y_i−ybar)−b(x_i−xbar)` (distributive law).
3. The second normal equation becomes `Σx_i[(y_i−ybar)−b(x_i−xbar)]=0`.
4. Write `x_i=(x_i−xbar)+xbar`. The extra terms are `xbar·Σ(y_i−ybar)−b xbar·Σ(x_i−xbar)=0−0=0`, because deviations from a mean sum to zero.
5. What remains is `Σ(x_i−xbar)(y_i−ybar)−bΣ(x_i−xbar)²=0`. Move the second term to the other side.
6. If the inputs are not all equal, `Σ(x_i−xbar)²>0`. Divide by it to get `b=Σ(x_i−xbar)(y_i−ybar)/Σ(x_i−xbar)²`, then recover `a=ybar−b xbar`.

**By hand: way 2, centered sums.** `xbar=10/5=2`, `ybar=15/5=3`. Deviations `x−2=[−2,−1,0,1,2]`, `y−3=[−2,0,−1,2,1]`. Products: `4+0+0+2+2=8`. Squares of x deviations: `4+1+0+1+4=10`. Slope `8/10=4/5`. Intercept `ybar−slope·xbar=3−8/5=7/5`. The same line, checked against the normal-equation solution above.

**By hand: way 3, QR,** is done for the three-point fixture in the QR section below, because its square roots are short. In Python all three ways run on the five points.

**By hand, every step: the perturbation proof.** What is to be shown: if `Aᵀrhat=0`, then no other θ has a smaller loss. What may be assumed: `rhat=y−Aθhat` and `Aᵀrhat=0`.

1. Take any other coefficient vector and write it as `θhat+d`, where d is the difference. (Every vector can be written so: `d=θ−θhat`.)
2. Its residual is `y−A(θhat+d)=y−Aθhat−Ad=rhat−Ad`. (Distributive law for the matrix product.)
3. Expand the squared norm: `‖rhat−Ad‖²=(rhat−Ad)·(rhat−Ad)=rhat·rhat−2(Ad)·rhat+(Ad)·(Ad)`. (Like `(u−v)²=u²−2uv+v²`, with dot products.)
4. Rewrite the middle term: `(Ad)·rhat=dᵀAᵀrhat`. (The dot product `(Ad)·rhat` is `(Ad)ᵀrhat=dᵀAᵀrhat`, because the transpose of a product reverses the order.)
5. Use the assumption: `Aᵀrhat=0`, so the middle term is `dᵀ0=0`.
6. So `‖rhat−Ad‖²=‖rhat‖²+‖Ad‖²`.
7. `‖Ad‖²` is a sum of squares, so it is at least 0. Hence the loss at `θhat+d` is at least the loss at θhat. θhat is a **global** minimum: no θ anywhere is better.
8. Where was full rank used? Nowhere yet. It is used only for uniqueness: equality in step 7 needs `‖Ad‖=0`, that is `Ad=0`. With independent columns, `Ad=0` forces `d=0`, so every other θ is strictly worse.

Check on the five points with `d=(1/5,−1/10)`: `Ad=1/5−x/10=[2/10,1/10,0,−1/10,−2/10]`, `‖Ad‖²=(4+1+0+1+4)/100=1/10`. The proof predicts `L(θhat+d)=18/5+1/10=37/10`.

**By hand: why two distinct x values give independent columns.** Suppose `a+b x_i=0` for every row, with `x_1≠x_2`. Subtract row 1 from row 2: `b(x_2−x_1)=0`. Since `x_2−x_1≠0`, `b=0`. Then row 1 says `a=0`. So only `d=0` gives `Ad=0`.

**In Python, line by line.** First way 1 exactly, then the gradient, a numerical check of the gradient, and the perturbation identity, then all three ways side by side.

<!-- run:ML02-04 -->
```python
from fractions import Fraction

import numpy as np

x = [0, 1, 2, 3, 4]
y = [1, 3, 2, 5, 4]
m = len(x)

# The four sums that make up A^T A and A^T y for the design with rows [1, x_i].
S1, Sx, Sxx = m, sum(x), sum(xi * xi for xi in x)
Sy, Sxy = sum(y), sum(xi * yi for xi, yi in zip(x, y))
print("A^T A =", [[S1, Sx], [Sx, Sxx]], "  A^T y =", [Sy, Sxy])

# Solve  S1 a + Sx b = Sy  and  Sx a + Sxx b = Sxy  by elimination.
det = S1 * Sxx - Sx * Sx
b = Fraction(S1 * Sxy - Sx * Sy, det)
a = Fraction(Sy - Sx * b, S1)
print("determinant =", det, "  b =", b, "  a =", a)

fitted = [a + b * xi for xi in x]
resid = [yi - fi for yi, fi in zip(y, fitted)]
print("fitted   =", [str(f) for f in fitted])
print("residual =", [str(r) for r in resid])
print("sum of residuals =", sum(resid), "  sum of x * residual =", sum(xi * r for xi, r in zip(x, resid)))
print("SSE =", sum(r * r for r in resid))

A = np.column_stack([np.ones(m), x])
print("np.linalg.solve(A.T @ A, A.T @ y) =", np.linalg.solve(A.T @ A, A.T @ np.array(y, dtype=float)))
```

<!-- out:ML02-04 -->
```text
A^T A = [[5, 10], [10, 30]]   A^T y = [15, 38]
determinant = 50   b = 4/5   a = 7/5
fitted   = ['7/5', '11/5', '3', '19/5', '23/5']
residual = ['-2/5', '4/5', '-1', '6/5', '-3/5']
sum of residuals = 0   sum of x * residual = 0
SSE = 18/5
np.linalg.solve(A.T @ A, A.T @ y) = [1.4 0.8]
```

- Lines 10 and 11: the five sums of step 1 and step 2, one per entry of `AᵀA` and `Aᵀy`.
- Lines 15 to 17: elimination in closed form. Multiplying the first equation by `Sx` and the second by `S1` and subtracting removes a; the result is `b=(S1·Sxy−Sx·Sy)/(S1·Sxx−Sx²)`. `det` is the determinant of `AᵀA` (lesson 026); it is not zero because the x values are not all equal.
- Line 17: the first equation solved for a: `a=(Sy−Sx·b)/S1`.
- Line 24: the two entries of `Aᵀr`. Both print 0 exactly, because Fractions do not round.
- Line 28: the same solve in floating point. Fine here; the QR section shows when it is not.

<!-- run:ML02-05 -->
```python
from fractions import Fraction

x = [0, 1, 2, 3, 4]
y = [1, 3, 2, 5, 4]


def loss(a, b):
    """L(theta) = sum of (y_i - a - b x_i)^2."""
    return sum((yi - a - b * xi) ** 2 for xi, yi in zip(x, y))


def gradient(a, b):
    """dL/da = -2 sum r_i ;  dL/db = -2 sum x_i r_i ;  r_i = y_i - a - b x_i."""
    r = [yi - a - b * xi for xi, yi in zip(x, y)]
    return -2 * sum(r), -2 * sum(xi * ri for xi, ri in zip(x, r))


a_hat, b_hat = Fraction(7, 5), Fraction(4, 5)
print("gradient at (a, b) = (1, 0):", gradient(1, 0))
print("gradient at the fit (7/5, 4/5):", [str(g) for g in gradient(a_hat, b_hat)])

h = Fraction(1, 1000)                        # central differences: a check of each partial derivative at (1, 0)
print("central differences at (1, 0):", (loss(1 + h, 0) - loss(1 - h, 0)) / (2 * h),
      (loss(1, h) - loss(1, -h)) / (2 * h))

d = (Fraction(1, 5), Fraction(-1, 10))        # any perturbation of the fitted coefficients
Ad = [d[0] + d[1] * xi for xi in x]
print("L(fit) =", loss(a_hat, b_hat), "  L(fit + d) =", loss(a_hat + d[0], b_hat + d[1]),
      "  L(fit) + ||A d||^2 =", loss(a_hat, b_hat) + sum(v * v for v in Ad))
```

<!-- out:ML02-05 -->
```text
gradient at (a, b) = (1, 0): (-20, -56)
gradient at the fit (7/5, 4/5): ['0', '0']
central differences at (1, 0): -20 -56
L(fit) = 18/5   L(fit + d) = 37/10   L(fit) + ||A d||^2 = 37/10
```

- Lines 7 to 9: the loss, written exactly as step 1.
- Lines 12 to 15: the gradient formulas of steps 3 and 4.
- Line 19: compare with step 6: (−20, −56).
- Line 20: at the fitted coefficients both partial derivatives are exactly 0.
- Lines 22 to 24: a **central difference**, `(L(a+h)−L(a−h))/(2h)`, approximates a derivative without any calculus. For a quadratic it is exact in exact arithmetic for every nonzero h. To see the cancellation, write `f(t)=αt²+βt+γ`. Then `f(t+h)−f(t−h)=α[(t²+2th+h²)−(t²−2th+h²)]+β[(t+h)−(t−h)]+γ−γ=4αth+2βh`. Divide by `2h≠0`: `2αt+β=f′(t)`. The snippet uses exact Fractions, so it prints −20 and −56 exactly. Floating-point evaluation can still round; h=0 would divide by zero. This is a useful check whenever you derive a gradient by hand.
- Lines 26 to 29: the perturbation identity of step 6. The two numbers on the right agree: 37/10.

<!-- run:ML02-06 -->
```python
from fractions import Fraction

import numpy as np

x = [0, 1, 2, 3, 4]
y = [1, 3, 2, 5, 4]
m = len(x)

# Way 1: the normal equations, solved exactly (Cramer's rule for a 2 x 2 system).
S1, Sx, Sxx, Sy, Sxy = m, sum(x), sum(v * v for v in x), sum(y), sum(a * b for a, b in zip(x, y))
det = S1 * Sxx - Sx * Sx
way1 = (Fraction(Sy * Sxx - Sx * Sxy, det), Fraction(S1 * Sxy - Sx * Sy, det))

# Way 2: centered sums. slope = sum (x - xbar)(y - ybar) / sum (x - xbar)^2 ; intercept = ybar - slope xbar.
xbar, ybar = Fraction(sum(x), m), Fraction(sum(y), m)
slope = sum((a - xbar) * (b - ybar) for a, b in zip(x, y)) / sum((a - xbar) ** 2 for a in x)
way2 = (ybar - slope * xbar, slope)

# Way 3: QR in floating point, then back-substitution.
A = np.column_stack([np.ones(m), x])
Q, R = np.linalg.qr(A)
c = Q.T @ np.array(y, dtype=float)
b = c[1] / R[1, 1]
a = (c[0] - R[0, 1] * b) / R[0, 0]

print("way 1, normal equations :", [str(v) for v in way1])
print("way 2, centered sums    :", [str(v) for v in way2], "  xbar =", xbar, " ybar =", ybar)
print("way 3, QR               :", [round(float(a), 12), round(float(b), 12)])
print("library check, lstsq    :", np.round(np.linalg.lstsq(A, np.array(y, dtype=float), rcond=None)[0], 12))
```

<!-- out:ML02-06 -->
```text
way 1, normal equations : ['7/5', '4/5']
way 2, centered sums    : ['7/5', '4/5']   xbar = 2  ybar = 3
way 3, QR               : [1.4, 0.8]
library check, lstsq    : [1.4 0.8]
```

- Line 12: **Cramer's rule** for two equations: `a=(Sy·Sxx−Sx·Sxy)/det` and `b=(S1·Sxy−Sx·Sy)/det`. It is the elimination of ML02-04 written for both unknowns at once.
- Lines 15 to 17: way 2, exactly the hand calculation above.
- Lines 20 to 24: way 3. `Q.T @ y` is `Qᵀy`; then the last equation `R[1,1]·b=c[1]` gives b and the first `R[0,0]·a+R[0,1]·b=c[0]` gives a. The QR section explains every piece.
- Line 29: `np.linalg.lstsq` "Return[s] the least-squares solution to a linear matrix equation" (NumPy documentation); it agrees with the three ways.

**Picture.**

![Left: the five points, the fitted line 7/5 + 4x/5 and the five vertical residuals with their values. Right: contour lines of SSE over the intercept and slope, a set of nested ellipses, with the minimum at (7/5, 4/5) and an arrow showing minus the gradient at (1, 0).](../../../figures/ML02_five_points.png)

**Moving picture.** [Residuals and the least-squares bowl](../../../viz/pages/ML02_residuals_and_the_bowl.html) It links the five points to a line and a point in the SSE bowl, whose minimum is (7/5, 4/5). Residual squares, both residual sums and R² = 0.64 show what the fit proves on these rows. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, intercept and slope sliders, a residual-square switch and a coordinate choice, 2 questions to answer before you look, and a Python program that prints the same numbers. Solve the two normal equations by hand first.

Look at the left panel first: each orange segment is one residual, and the line is placed so that the sum of the squared orange lengths, 18/5, is as small as possible. The positive and negative residuals balance (their sum is zero). Then the right panel: every point of the plane is a candidate line (a, b), and the contour lines join candidates with equal SSE. The ellipses are nested around one lowest point, the fitted line. The orange arrow at (1, 0) is minus the gradient, (20, 56) scaled down: it points toward larger b and a, downhill in loss toward the inside of the bowl. Conclude: the normal equations find the single bottom of this bowl, and the bowl has a single bottom because the columns are independent.

**Why a researcher cares.** Many neural networks use gradient-based optimizers. Their losses need not be quadratic bowls or have unique minima. A single affine output neuron `f(x)=a+bx` trained with squared error on the five points is exactly this lesson's quadratic bowl; QR can find its minimum without gradient updates. Hand gradients and central differences remain useful checks of differentiable losses, but a zero gradient alone does not prove a minimum outside this least-squares argument. [The classical-ML chapter, section 3](../../../../tutorial/00_classical_ml_foundations.md) derives these normal equations from calculus, and section 5 reaches the same line by gradient descent. `code/ml/ml1.py` lines 25 to 29 solve the normal equations for the three-point fixture in one line, `np.linalg.solve(X.T@X, X.T@y)`; the QR section below explains when that line is safe.

## Worked example 1: the accepted hand regression fixture

Take x=[0,1,2], y=[1,2,2]. These are algebraic raw-array hand-audit rows:
(0,1) and(1,2) are outside the principal six-point support, so they cannot
be principal train/validation/test role datasets. Then

```text
A = [[1,0],[1,1],[1,2]]
AᵀA = [[3,3],[3,5]],    Aᵀy=[5,6].
```

The equations are `3a+3b=5` and `3a+5b=6`. Subtract to obtain 2b=1,
so b=1/2 and a=7/6. The fitted values are [7/6,5/3,13/6], and observed-minus-
fitted residuals are [−1/6,1/3,−1/6]. Their sum is zero, and their x-weighted
sum is `0(−1/6)+1(1/3)+2(−1/6)=0`: both feature columns are orthogonal to r.

SSE=`1/36+1/9+1/36=1/6`; MSE=`(1/6)/3=1/18`. ML01's constant fit 5/3
had MSE 2/9. The line improves this observed training objective by factor 4,
but the fixture supplies no held-out evidence.

Centered coordinates give another derivation: xbar=1,ybar=5/3,
`Σ(x−xbar)²=2`, `Σ(x−xbar)(y−ybar)=1`, hence slope 1/2 and
intercept ybar−slope*xbar=7/6. This closed one-feature formula is used for
a browser illustration; the Python fitting route instead imports accepted
Householder QR. Two computational routes sharing a fixture are not universal
independence or a proof of every numerical state.

### Step by step: worked example 1, the residual geometry, and R²

This part redoes worked example 1 with every operation shown, draws the residual as a perpendicular, turns the example's "improves by factor 4" into the number R², and says what R² does and does not tell you.

**Say it aloud.**

- "The residual is orthogonal to both columns": "ones dot r is zero and x dot r is zero". Orthogonal means "dot product zero", which in two or three dimensions is a right angle (lesson 022).
- `ybar`: "y bar", the mean of the targets.
- `TSS=Σ(y_i−ybar)²`: "total sum of squares": the SSE of the best constant, the mean (ML01 showed the mean is the best constant).
- `R²=1−SSE/TSS`: "R squared equals one minus S S E over T S S". By meaning: "the fraction of the constant model's squared error that the fitted model removes, on these rows."
- Say "training R² is three quarters". Do not say "the model explains 75 percent of the truth": R² on the fitted rows is a statement about those rows.

**How to think about it.**

1. What does the column picture say? Each column of A and the target y are vectors with one entry per observation; for three observations they are arrows in three-dimensional space. Every fitted output `Aθ=a·[1,1,1]+b·[0,1,2]` lies in the plane spanned by the two columns. Least squares picks the point of that plane closest to y.
2. Why is the residual perpendicular? The closest point of a plane to a point above it is found by dropping a perpendicular (lesson 027, "the closest point of a subspace"). `Aᵀr=0` is that statement written as two dot products.
3. What is R² measuring? The mean is the model with only the column of ones. Adding the column x cannot increase the optimal training SSE (the old fit is still available, with b=0). R² is how much it was lowered, as a fraction.
4. What can make training R² large without a good model? More columns. With as many independent columns as rows the fit is exact and, for nonconstant targets, R²=1, whatever the columns mean.
5. What would make R² undefined? `TSS=0`: all targets equal. Then there is nothing to explain and the ratio divides by zero.
6. What is it NOT saying? R² does not say the line is the right family, does not say anything about inputs outside the data, and on new rows it can be negative.

**By hand, every step.** Fixture `x=[0,1,2]`, `y=[1,2,2]`, `θhat=[7/6,1/2]`, residuals `[−1/6,1/3,−1/6]` (glossary step-by-step).

1. Ones dot r: `−1/6+1/3−1/6=−1/6+2/6−1/6=0`.
2. x dot r: `0·(−1/6)+1·(1/3)+2·(−1/6)=0+1/3−1/3=0`.
3. Fitted dot r: the fitted vector is `a·ones+b·x`, so its dot product with r is `a·0+b·0=0`. By numbers: `(7/6)(−1/6)+(5/3)(1/3)+(13/6)(−1/6)=−7/36+20/36−13/36=0`.
4. Pythagoras: y = fitted + r, with fitted ⟂ r, so `‖y‖²=‖fitted‖²+‖r‖²`. Left: `1+4+4=9`. Right: `49/36+100/36+169/36=318/36=53/6`, plus `1/6`, gives `54/6=9`.
5. `ybar=(1+2+2)/3=5/3`.
6. TSS: deviations `1−5/3=−2/3`, `2−5/3=1/3`, `1/3`. Squares `4/9+1/9+1/9=6/9=2/3`. That is ML01's constant fit: SSE 2/3, MSE 2/9.
7. SSE of the line: `1/6` (glossary step-by-step, step 6).
8. `R²=1−(1/6)/(2/3)=1−(1/6)·(3/2)=1−3/12=1−1/4=3/4`.
9. Connect to the original text: "the line improves this observed training objective by factor 4" is `MSE_constant/MSE_line=(2/9)/(1/18)=4`, and `R²=1−1/4`. The same fact in two forms.
10. The five points: `ybar=3`, deviations `[−2,0,−1,2,1]`, TSS `4+0+1+4+1=10`, SSE `18/5`, `R²=1−3.6/10=0.64`.

**By hand: why 0 ≤ R² ≤ 1 on the training rows, when there is a column of ones.** What is to be shown: `TSS=SSE+‖fitted−ybar·1‖²`, where `1` is the column of ones. What may be assumed: `Aᵀr=0`, the column of ones is a column of A, and `TSS>0` (the targets are not all equal).

1. `y−ybar·1=(fitted−ybar·1)+r`. (Add and subtract the fitted vector.)
2. `fitted−ybar·1` is a combination of the columns of A (fitted is `Aθhat`, and `ybar·1` is ybar times a column of A), so it is perpendicular to r (it is `Av` for some v, and `(Av)·r=vᵀAᵀr=0`).
3. Pythagoras: `‖y−ybar·1‖²=‖fitted−ybar·1‖²+‖r‖²`, that is `TSS=‖fitted−ybar·1‖²+SSE`.
4. Both terms are at least 0, so `0≤SSE≤TSS`, and `0≤R²≤1`. Where was the column of ones used? In step 2. Without it, this argument no longer guarantees the identity, and training R² can be negative (Problem 7 below). The identity can still hold: when ybar=0, `fitted−ybar·1=fitted`, which is perpendicular to r at any least-squares optimum.

**By hand: no intercept does not force the identity to fail.** Take the sole design column `x=[0,1,2]` and targets `y=[−1,0,1]`. Their mean is zero. The fitted slope is `(xᵀy)/(xᵀx)=(0+0+2)/(0+1+4)=2/5`. Thus fitted values are `[0,2/5,4/5]` and residuals are `[−1,−2/5,1/5]`. Their squares give `SSE=1+4/25+1/25=6/5`; the squared fitted norm is `4/25+16/25=4/5`. The TSS identity holds: `2=6/5+4/5`. Problem 7 gives a case where it fails.

**In Python, line by line.**

<!-- run:ML02-07 -->
```python
from fractions import Fraction

x = [0, 1, 2]
y = [1, 2, 2]
a, b = Fraction(7, 6), Fraction(1, 2)
ones = [1, 1, 1]

fitted = [a + b * xi for xi in x]
r = [yi - fi for yi, fi in zip(y, fitted)]
dot = lambda u, v: sum(ui * vi for ui, vi in zip(u, v))
print("fitted =", [str(f) for f in fitted], " residual =", [str(v) for v in r])
print("ones . r =", dot(ones, r), "  x . r =", dot(x, r), "  fitted . r =", dot(fitted, r))

ybar = Fraction(sum(y), 3)
tss = sum((yi - ybar) ** 2 for yi in y)                  # total sum of squares around the mean
sse = dot(r, r)                                          # sum of squared residuals around the line
print("ybar =", ybar, " TSS =", tss, " SSE =", sse, " R^2 = 1 - SSE/TSS =", 1 - sse / tss)
print("Pythagoras: ||y||^2 =", dot(y, y), " ||fitted||^2 + ||r||^2 =", dot(fitted, fitted) + sse)

xbar = Fraction(sum(x), 3)
sxy = sum((xi - xbar) * (yi - ybar) for xi, yi in zip(x, y))
sxx = sum((xi - xbar) ** 2 for xi in x)
print("centered route: slope =", sxy / sxx, " intercept =", ybar - (sxy / sxx) * xbar)
```

<!-- out:ML02-07 -->
```text
fitted = ['7/6', '5/3', '13/6']  residual = ['-1/6', '1/3', '-1/6']
ones . r = 0   x . r = 0   fitted . r = 0
ybar = 5/3  TSS = 2/3  SSE = 1/6  R^2 = 1 - SSE/TSS = 3/4
Pythagoras: ||y||^2 = 9  ||fitted||^2 + ||r||^2 = 9
centered route: slope = 1/2  intercept = 7/6
```

- Line 10: `lambda u, v: ...` defines a small unnamed function; `dot(u, v)` is the dot product `Σ u_i v_i`.
- Line 12: steps 1 to 3. All three are 0 exactly.
- Lines 14 to 17: steps 5 to 8. `1 - sse / tss` with Fractions gives `3/4` exactly.
- Line 18: step 4, Pythagoras: 9 and 9.
- Lines 20 to 23: the original text's centered route: `Σ(x−xbar)(y−ybar)=1`, `Σ(x−xbar)²=2`, slope 1/2, intercept 7/6.

**Picture.**

![Left: a three-dimensional plot whose axes are the three observations. A blue plane is spanned by the green column of ones and the purple column x. The black target y and the blue fitted vector nearly coincide; a short orange residual joins them. Right: the same plane seen edge-on as a horizontal band, the fitted vector along it, y above it, and the orange residual dropping vertically onto the plane with a right-angle mark, together with the two dot products and the Pythagoras check.](../../../figures/ML02_residual_geometry.png)

In the left panel find the blue plane first: it holds every output `a+b x` that the model can make for these three inputs. The black arrow y sticks out of the plane slightly; the blue arrow is its closest point in the plane. The residual is short (length `√(1/6)≈0.408`), so the right panel turns the picture until the plane is seen edge-on: now the plane is the horizontal band, and the residual is the vertical segment from y down to it, meeting it at a right angle. Conclude: least squares is a perpendicular drop, and `Aᵀr=0` is how you check the right angle with numbers.

![Left: the three fixture points, the dashed mean line at 5/3 with grey segments from each point to it, and the blue fitted line with orange segments from each point to it. Right: a bar chart of training R squared for the five-point line, 0.640, and with one, two and three added columns of random noise, 0.689, 0.989 and 1.000.](../../../figures/ML02_r_squared.png)

Left panel: the grey segments are the deviations from the mean (their squares add to TSS = 2/3); the orange ones are the residuals from the line (squares add to SSE = 1/6). R² compares the two totals. Right panel: the bars are the training R² of the five-point fit as columns of pure random noise are added. They rise to 1, although the noise columns have nothing to do with y. Conclude: training R² measures fit to the rows you used, and adding columns cannot decrease its optimum, even when the columns carry no useful information.

**What R² does not say, computed.** The next snippet does three things: it adds noise columns to the five-point design (the right panel above), and it computes a **population** R², `1−R(g)/Var(Y)`, for two rules under ML01's six-point law, where `R(g)` is the population risk and `Var(Y)=5/3` is the risk of the best constant.

<!-- run:ML02-08 -->
```python
from fractions import Fraction

import numpy as np

x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
y = np.array([1.0, 3.0, 2.0, 5.0, 4.0])


def r_squared(A, y):
    theta = np.linalg.lstsq(A, y, rcond=None)[0]
    sse = np.sum((y - A @ theta) ** 2)
    return 1 - sse / np.sum((y - y.mean()) ** 2)


A = np.column_stack([np.ones(5), x])
print("training R^2 of the line:", round(r_squared(A, y), 6))
rng = np.random.default_rng(0)
junk = rng.standard_normal((5, 3))                      # draw once; retain earlier columns
for k in (1, 2, 3):
    print(f"plus {k} noise column(s): training R^2 = {r_squared(np.column_stack([A, junk[:, :k]]), y):.6f}")

# Population R^2 under the six-point law: 1 - R(g) / Var(Y), with Var(Y) = 5/3.
var_y = Fraction(5, 3)
for name, g in (("best rule 1 + x", lambda x: 1 + x), ("line fitted on (0,2),(1,1),(2,2), which is 5/3 + 0 x", lambda x: Fraction(5, 3))):
    risk = sum(Fraction(1, 6) * (g(xx) - (1 + xx + e)) ** 2 for xx in (0, 1, 2) for e in (-1, 1))
    print(f"{name}: population risk {risk}, population R^2 = {1 - risk / var_y}")
```

<!-- out:ML02-08 -->
```text
training R^2 of the line: 0.64
plus 1 noise column(s): training R^2 = 0.689119
plus 2 noise column(s): training R^2 = 0.988877
plus 3 noise column(s): training R^2 = 1.000000
best rule 1 + x: population risk 1, population R^2 = 2/5
line fitted on (0,2),(1,1),(2,2), which is 5/3 + 0 x: population risk 16/9, population R^2 = -1/15
```

- Lines 9 to 12: R² for any design, using the library solver as a reference.
- Lines 17 and 18: a seeded generator draws one 5-by-3 table. Line 20 takes its first k columns. Each design retains every earlier column, so the old fit is still available with the new coefficient set to zero.
- Line 20: with 2 + k columns and 5 rows; at k = 3 there are 5 independent columns, the residual is zero (up to rounding) and R² prints 1.000000.
- Lines 23 to 26: population R². The best rule 1 + x has risk 1 (the noise) and population R² `1−1/(5/3)=2/5`: even the perfect rule "explains" only 40 percent, because the rest is noise that no rule can remove. The line fitted on the three rows `(0,2),(1,1),(2,2)` is flat (`Σ(x−1)(y−5/3)=(−1)(1/3)+0+(1)(1/3)=0`), its risk is `16/9`, larger than `Var(Y)=15/9`, so its population R² is `1−16/15=−1/15`: negative. A fitted model can do worse on new data than the plain mean.

So R² says: on these rows, this fraction of the constant model's squared error is gone. It does not say: the family is right, the fit will hold on new rows, the coefficients mean anything, or the remaining error could be removed. [ISLP section 3.2.2](https://www.statlearning.com/) (primary sources) states the training-set fact directly: "R2 will always increase when more variables are added to the model", because adding a variable lowers the residual sum of squares "on the training data (though not necessarily the testing data)". (Strictly, it never decreases; it can stay the same.) For an exact equality case on the five-point data, add `z=[3,0,0,0,−2]`. It is independent of the intercept and x: an affine sequence that vanishes at x=1 and x=2 must vanish everywhere, but z does not. Yet `zᵀr=3(−2/5)+(−2)(−3/5)=0`. The old residual is still perpendicular to every column, so the old fit remains optimal: `SSE=18/5` and `R²=16/25=0.64`.

**Common mistake.** Leaving out the column of ones. Exercise 9 and [preflight.py](../projects/01_finite_regression/preflight.py) lines 87 to 89 compute this "wrong no-intercept route" on purpose; here it is with the check that exposes it.

<!-- run:ML02-09 -->
```python
from fractions import Fraction

x = [0, 1, 2]
y = [1, 2, 2]

# The mistake: forget the column of ones and fit y = b x through the origin.
b = Fraction(sum(a * c for a, c in zip(x, y)), sum(a * a for a in x))   # x.y / x.x
r = [c - b * a for a, c in zip(x, y)]
print("slope without intercept:", b)
print("residuals:", [str(v) for v in r], "  SSE =", sum(v * v for v in r))
print("x . r =", sum(a * v for a, v in zip(x, r)), "  but sum of r =", sum(r), "(not zero: no column of ones to be orthogonal to)")
print("with the intercept: SSE = 1/6, sum of r = 0")
```

<!-- out:ML02-09 -->
```text
slope without intercept: 6/5
residuals: ['1', '4/5', '-2/5']   SSE = 9/5
x . r = 0   but sum of r = 7/5 (not zero: no column of ones to be orthogonal to)
with the intercept: SSE = 1/6, sum of r = 0
```

The slope 6/5 is the least-squares answer for a different family, lines through the origin. Its residual is perpendicular to x, its only column, but the residuals no longer add to zero: they add to `7/5`, so on average the targets lie above the fitted line. How to notice it: an unweighted least-squares optimum with an intercept has residual sum zero on its fitting rows, up to rounding. If that check fails, inspect the design, the coefficients, the solve, and which rows were scored. It does not identify a missing intercept by itself: keep the fixture's column of ones but use wrong coefficients `[0,0]`, and the residual sum is `1+2+2=5`. The implication needs both an intercept and stationarity on the fitting rows.

**Why a researcher cares.** For least-squares regression probes on network activations, the "noise columns can raise R²" effect is a trap: a probe with thousands of activation columns and a few thousand examples can reach a high training R² on a target the network does not represent. The remedy is the one ML01 teaches: report R² on held-out rows, next to a baseline. A classification probe instead needs a metric for its classification task; the cited `linear_probe` reports held-out accuracy. [Chapter 42, section 42.1](../../../../tutorial/42_evaluation.md) states the general rule, that a score "estimates a property of a request population"; a training R² establishes no performance on new rows.

## QR computes the projection and triangular coefficients

For tall full-column-rank A=QR, QᵀQ=I and R is invertible upper triangular.
Split y into its column-space projection QQᵀy and perpendicular remainder:

`‖y−QRθ‖²=‖Qᵀy−Rθ‖²+‖(I−QQᵀ)y‖²`.

The second term cannot be changed by θ. Set `Rθ=Qᵀy` and solve by backward
substitution. Q is not absent: using the first two entries of y instead of
Qᵀy solves a different triangular problem.

For our fixture, an exact orthonormal basis is
`q₁=(1,1,1)/√3`, `q₂=(−1,0,1)/√2`. Then

```text
R = [[√3, √3], [0, √2]]
Qᵀy = [5/√3, 1/√2].
```

The second row gives b=1/2; the first gives a+b=5/3, hence a=7/6.
Signs of Q columns and corresponding R rows can both be reversed without
changing A or fitted predictions. Comparing Q entrywise to one hand convention
is therefore weaker than checking the required factorization identities.

QR avoids forming AᵀA as the algorithmic solve. The singular values of AᵀA
are squares of those of full-rank A, so its 2-norm condition number is the
square of A's. This warns about conditioning; it is not a universal finite-
precision failure theorem for every normal-equation implementation.

### Step by step: Gram–Schmidt by hand, back-substitution, NumPy's QR, and why QR is preferred

This part builds the Q and R of the section by hand with Gram–Schmidt, showing every projection and norm; proves the split of the loss into two terms; solves `Rθ=Qᵀy` by back-substitution; matches the result with `numpy.linalg.qr`, including its different signs; and then measures why QR is preferred: the normal equations square the condition number.

**Say it aloud.**

- `A=QR`. "A equals Q R." By meaning: "the columns of A rewritten in an orthonormal basis (the columns of Q), with the coordinates stored in the triangular R."
- `QᵀQ=I`. "Q transpose Q is the identity": the columns of Q have length 1 and are perpendicular to each other.
- `QQᵀy`. "Q Q transpose y": the orthogonal projection of y onto the column space. Note the order: `QᵀQ` is the 2-by-2 identity; `QQᵀ` is a 3-by-3 projection matrix, not the identity.
- `‖y−QRθ‖²=‖Qᵀy−Rθ‖²+‖(I−QQᵀ)y‖²`. "The squared norm of y minus Q R theta equals the squared norm of Q transpose y minus R theta, plus the squared norm of the vector obtained by applying I minus Q Q transpose to y." By meaning: "the loss splits into a part θ can make zero and a part θ cannot touch." Apply the matrix to y first, then square the vector length. On the fixture this last term is `rᵀr=1/36+1/9+1/36=1/6`, a scalar.
- `proj_q(v)=(q·v)q` for a unit vector q: "the projection of v onto q is q dot v, times q": the shadow of v on the line through q.
- `κ₂(A)=σ_max/σ_min`. "Kappa two of A": the 2-norm **condition number**, the ratio of the largest to the smallest stretch of A (lesson 029). σ (sigma) are the **singular values**: the lengths of the longest and shortest output `Av` over unit inputs v.
- Say "the normal equations square the condition number". Do not say "the normal equations are wrong": they are exact mathematics; the trouble is the rounding of a computer.

**How to think about it.**

1. What problem does Gram–Schmidt solve? The columns `a₁=[1,1,1]` and `a₂=[0,1,2]` are independent but not perpendicular (`a₁·a₂=3`). Perpendicular unit columns make least squares easy, because then the coordinates of y are plain dot products. Gram–Schmidt replaces the columns by perpendicular unit vectors spanning the same plane, and R records how to get the old columns back.
2. Why is R upper triangular? `q₁` is built from `a₁` alone, so `a₁` needs only `q₁`: column 1 of R has one nonzero entry. `a₂` needs `q₁` and `q₂`: column 2 has two.
3. Why does back-substitution work? The last equation of `Rθ=Qᵀy` contains only the last unknown. Solve it, substitute upward, repeat.
4. What can change without changing anything that matters? The sign of a column of Q, if the matching row of R changes sign too. NumPy uses Householder reflections (lesson 067), and its R often has negative diagonal entries.
5. What is the cost of the normal equations? Forming `AᵀA` squares the condition number in exact arithmetic. For the nearly consistent examples below, `eps·κ²` for normal equations and `eps·κ` for QR are useful error guides. They are not universal bounds. A general least-squares problem with a nonzero residual can itself amplify changes in A by order `κ²`, even with QR; the counterexample below shows how.
6. What is it NOT saying? QR does not make an ill-conditioned problem well-conditioned. It only avoids making it worse.

**By hand, every step: Gram–Schmidt on the 3-by-2 fixture.**

1. First column: `a₁=[1,1,1]`. Its squared norm: `1²+1²+1²=3`. Its norm: `r₁₁=‖a₁‖=√3≈1.7321`.
2. Normalize: `q₁=a₁/√3=[1/√3,1/√3,1/√3]`. Check: `‖q₁‖²=3·(1/3)=1`.
3. Second column: `a₂=[0,1,2]`. Its coefficient along q₁: `r₁₂=q₁·a₂=(0+1+2)/√3=3/√3`.
4. Simplify: `3/√3=3√3/3=√3`. (Multiply top and bottom by √3.)
5. The shadow of a₂ on q₁: `r₁₂q₁=√3·[1/√3,1/√3,1/√3]=[1,1,1]`.
6. Remove it: `v₂=a₂−r₁₂q₁=[0−1,1−1,2−1]=[−1,0,1]`.
7. Check that v₂ is perpendicular to q₁: `q₁·v₂=(−1+0+1)/√3=0`.
8. Its norm: `r₂₂=‖v₂‖=√(1+0+1)=√2≈1.4142`.
9. Normalize: `q₂=v₂/√2=[−1/√2,0,1/√2]`.
10. Check orthonormality: `q₁·q₂=0` (step 7, divided by √2); `‖q₂‖²=1/2+0+1/2=1`.
11. Collect: `Q=[q₁ q₂]` (3 by 2) and `R=[[r₁₁,r₁₂],[0,r₂₂]]=[[√3,√3],[0,√2]]`.
12. Check `QR=A`. Column 1 of QR is `r₁₁q₁=√3·q₁=[1,1,1]=a₁`. Column 2 is `r₁₂q₁+r₂₂q₂=[1,1,1]+√2·[−1/√2,0,1/√2]=[1,1,1]+[−1,0,1]=[0,1,2]=a₂`.

**By hand, every step: the split of the loss.** What is to be shown: `‖y−QRθ‖²=‖Qᵀy−Rθ‖²+‖(I−QQᵀ)y‖²`. What may be assumed: `QᵀQ=I`.

1. Write `y=QQᵀy+(I−QQᵀ)y`. (Add and subtract `QQᵀy`.)
2. Then `y−QRθ=Q(Qᵀy−Rθ)+(I−QQᵀ)y`. (Group the two terms that start with Q.)
3. The two pieces are perpendicular: `(Qu)ᵀ(I−QQᵀ)y=uᵀ(Qᵀ−QᵀQQᵀ)y=uᵀ(Qᵀ−Qᵀ)y=0`, for any u. (`QᵀQ=I` used in the middle.)
4. Pythagoras: `‖y−QRθ‖²=‖Q(Qᵀy−Rθ)‖²+‖(I−QQᵀ)y‖²`.
5. Q preserves length: `‖Qu‖²=uᵀQᵀQu=uᵀu=‖u‖²`. So the first term is `‖Qᵀy−Rθ‖²`.
6. The second term has no θ. The first term is zero when `Rθ=Qᵀy`, which has exactly one solution because R is triangular with nonzero diagonal. That θ is the least-squares solution.

**By hand, every step: solve `Rθ=Qᵀy`.**

1. `q₁·y=(1+2+2)/√3=5/√3`.
2. `q₂·y=(−1·1+0·2+1·2)/√2=(−1+2)/√2=1/√2`.
3. The equations: `√3·a+√3·b=5/√3` and `√2·b=1/√2`.
4. Last equation first: `b=(1/√2)/√2=1/(√2·√2)=1/2`.
5. First equation, divided by √3: `a+b=5/(√3·√3)=5/3`.
6. Substitute `b=1/2`: `a=5/3−1/2=10/6−3/6=7/6`. The same coefficients as the normal equations.

**By hand: the condition numbers of A and of AᵀA.** `AᵀA=[[3,3],[3,5]]` (worked example 1).

1. Its eigenvalues solve `det(AᵀA−λI)=0`: `(3−λ)(5−λ)−9=0`, that is `λ²−8λ+15−9=λ²−8λ+6=0` (lesson 026).
2. Quadratic formula: `λ=(8±√(64−24))/2=(8±√40)/2=4±√10`. So `λ_max≈7.1623`, `λ_min≈0.8377`.
3. The singular values of A are the square roots of these eigenvalues (lesson 028): `σ_max≈2.6762`, `σ_min≈0.9153`.
4. `κ₂(A)=σ_max/σ_min≈2.9240`.
5. `AᵀA` is symmetric with positive eigenvalues, so its singular values are its eigenvalues, and `κ₂(AᵀA)=λ_max/λ_min≈8.5497`.
6. Since `λ=σ²`, `κ₂(AᵀA)=σ_max²/σ_min²=κ₂(A)²`: `2.9240²≈8.5497`. This holds for every full-column-rank A, because step 3 holds for every A.

**In Python, line by line.** First Gram–Schmidt exactly, with SymPy (a Python library for exact symbolic algebra: `sp.sqrt(3)` is the exact √3, not a decimal).

<!-- run:ML02-10 -->
```python
import sympy as sp

a1 = sp.Matrix([1, 1, 1])                 # first column of A: the intercept column
a2 = sp.Matrix([0, 1, 2])                 # second column: the feature x
y = sp.Matrix([1, 2, 2])

r11 = sp.sqrt(a1.dot(a1))                 # norm of a1
q1 = a1 / r11                             # first orthonormal direction
r12 = q1.dot(a2)                          # coefficient of a2 along q1
v2 = a2 - r12 * q1                        # what is left of a2 after removing its q1 part
r22 = sp.sqrt(v2.dot(v2))
q2 = v2 / r22
print("r11 = ||a1|| =", r11, "   q1 =", list(q1))
print("r12 = q1 . a2 =", r12, "   r12 q1 =", list(r12 * q1))
print("v2 = a2 - r12 q1 =", list(v2), "   r22 = ||v2|| =", r22, "   q2 =", list(q2))
print("q1 . q2 =", sp.simplify(q1.dot(q2)), "   q1 . q1 =", q1.dot(q1), "   q2 . q2 =", sp.simplify(q2.dot(q2)))

Q = sp.Matrix.hstack(q1, q2)
R = sp.Matrix([[r11, r12], [0, r22]])
print("Q R == A:", sp.simplify(Q * R - sp.Matrix.hstack(a1, a2)) == sp.zeros(3, 2))
c = Q.T * y
print("Q^T y =", [sp.nsimplify(v) for v in c])
b = c[1] / R[1, 1]                         # back-substitution: last equation first
a = (c[0] - R[0, 1] * b) / R[0, 0]
print("b =", sp.simplify(b), "   a =", sp.simplify(a))
```

<!-- out:ML02-10 -->
```text
r11 = ||a1|| = sqrt(3)    q1 = [sqrt(3)/3, sqrt(3)/3, sqrt(3)/3]
r12 = q1 . a2 = sqrt(3)    r12 q1 = [1, 1, 1]
v2 = a2 - r12 q1 = [-1, 0, 1]    r22 = ||v2|| = sqrt(2)    q2 = [-sqrt(2)/2, 0, sqrt(2)/2]
q1 . q2 = 0    q1 . q1 = 1    q2 . q2 = 1
Q R == A: True
Q^T y = [5*sqrt(3)/3, sqrt(2)/2]
b = 1/2    a = 7/6
```

- Lines 3 to 5: `sp.Matrix([...])` with one list is a column vector.
- Lines 7 to 12: steps 1 to 9 of Gram–Schmidt, one line each. SymPy prints `sqrt(3)/3` for `1/√3`; they are equal (step 4's trick).
- Line 16: step 10. `sp.simplify` reduces an exact expression to its simplest form.
- Lines 18 to 20: `hstack` puts columns side by side. The comparison `== sp.zeros(3, 2)` is exact: `QR−A` is exactly the zero matrix.
- Lines 21 to 25: `Qᵀy` and back-substitution, the hand steps 1 to 6 above. `5*sqrt(3)/3` is `5/√3`.

Now NumPy, in floating point. NumPy's `qr` calls LAPACK Householder routines (NumPy documentation); its signs differ from the hand convention.

<!-- run:ML02-11 -->
```python
import numpy as np

A = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
y = np.array([1.0, 2.0, 2.0])

Q, R = np.linalg.qr(A)                     # reduced ("thin") QR: Q is 3 x 2, R is 2 x 2
print("Q =\n", np.round(Q, 6))
print("R =\n", np.round(R, 6))
print("hand values: sqrt(3) approx", round(np.sqrt(3), 6), " sqrt(2) approx", round(np.sqrt(2), 6))
print("Q^T Q =\n", np.round(Q.T @ Q, 12))
print("max |QR - A| < 1e-15:", np.abs(Q @ R - A).max() < 1e-15)

c = Q.T @ y
theta = np.zeros(2)
for i in (1, 0):                           # back-substitution, from the last row up
    theta[i] = (c[i] - R[i, i + 1:] @ theta[i + 1:]) / R[i, i]
    print(f"row {i}: theta[{i}] approx ({c[i]:.6f} - {R[i, i + 1:] @ theta[i + 1:]:.6f}) / {R[i, i]:.6f} approx {theta[i]:.6f}")
print("theta from QR =", theta, "  7/6 approx", 7 / 6)

signs = np.sign(np.diag(R))                # flip each column of Q and row of R with a negative diagonal
Q2, R2 = Q * signs, signs[:, None] * R
print("after the sign repair: R =\n", np.round(R2, 6) + 0.0)
print("Q2 R2 still equals A:", np.allclose(Q2 @ R2, A))
```

<!-- out:ML02-11 -->
```text
Q =
 [[-0.57735   0.707107]
 [-0.57735   0.      ]
 [-0.57735  -0.707107]]
R =
 [[-1.732051 -1.732051]
 [ 0.       -1.414214]]
hand values: sqrt(3) approx 1.732051  sqrt(2) approx 1.414214
Q^T Q =
 [[1. 0.]
 [0. 1.]]
max |QR - A| < 1e-15: True
row 1: theta[1] approx (-0.707107 - 0.000000) / -1.414214 approx 0.500000
row 0: theta[0] approx (-2.886751 - -0.866025) / -1.732051 approx 1.166667
theta from QR = [1.16666667 0.5       ]   7/6 approx 1.1666666666666667
after the sign repair: R =
 [[1.732051 1.732051]
 [0.       1.414214]]
Q2 R2 still equals A: True
```

- Line 6: the default mode is "reduced": Q is (3, 2) and R is (2, 2).
- Lines 7 and 8: compare with the hand values. Every entry of R is the hand value with a minus sign, and so are the entries of Q: `−0.57735≈−1/√3`, `0.707107≈1/√2` (rounded to six decimal places). Column 2 of Q is `−q₂`, and row 2 of R is minus the hand row.
- Line 11: the reconstruction check `QR=A`, printed as true or false so that the output does not depend on the last bits of rounding.
- Lines 15 to 17: back-substitution as a loop. `R[i, i + 1:] @ theta[i + 1:]` is the sum of the already-known terms in row i (an empty sum, 0, for the last row). Row 1 gives b: `(−0.707107−0)/(−1.414214)=0.5`. Row 0 gives a: `(−2.886751−(−0.866025))/(−1.732051)≈1.166667` using six-decimal displayed inputs; the loop uses their unrounded floating-point values. The minus signs cancel in each division.
- Lines 20 to 23: the sign repair of Exercise 5. `np.sign(np.diag(R))` is `[−1,−1]`. `Q * signs` multiplies column j of Q by `signs[j]`; `signs[:, None] * R` multiplies row j of R by `signs[j]` (broadcasting, lesson 062). The product is unchanged because each column-row pair is multiplied by `(−1)·(−1)=1`. Now R has the positive diagonal of the hand calculation. (Adding `0.0` turns a printed `-0.` into `0.`: in floating point, 0 has a sign.)

The condition numbers, by the hand formula and by NumPy:

<!-- run:ML02-12 -->
```python
import math

import numpy as np

# A^T A for the fixture is [[3, 3], [3, 5]]. Its eigenvalues solve  lambda^2 - 8 lambda + 6 = 0.
trace, det = 3 + 5, 3 * 5 - 3 * 3
lam_big = (trace + math.sqrt(trace ** 2 - 4 * det)) / 2
lam_small = (trace - math.sqrt(trace ** 2 - 4 * det)) / 2
print("eigenvalues of A^T A:", round(lam_big, 6), round(lam_small, 6), "  4 +- sqrt(10)")
print("singular values of A = their square roots:", round(math.sqrt(lam_big), 6), round(math.sqrt(lam_small), 6))
kappa_A = math.sqrt(lam_big / lam_small)
print("cond(A) =", round(kappa_A, 6), "  cond(A^T A) =", round(lam_big / lam_small, 6), "  cond(A)^2 =", round(kappa_A ** 2, 6))

A = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
print("NumPy: singular values", np.round(np.linalg.svd(A, compute_uv=False), 6),
      " cond(A)", round(np.linalg.cond(A), 6), " cond(A^T A)", round(np.linalg.cond(A.T @ A), 6))
```

<!-- out:ML02-12 -->
```text
eigenvalues of A^T A: 7.162278 0.837722   4 +- sqrt(10)
singular values of A = their square roots: 2.676243 0.915272
cond(A) = 2.923988   cond(A^T A) = 8.549704   cond(A)^2 = 8.549704
NumPy: singular values [2.676243 0.915272]  cond(A) 2.923988  cond(A^T A) 8.549704
```

- Line 6: for a 2-by-2 matrix, `λ²−(trace)λ+det=0`, where the trace is the sum of the diagonal.
- Lines 7 and 8: the quadratic formula, steps 1 and 2.
- Line 11: `κ₂(A)=σ_max/σ_min=√(λ_max/λ_min)`.
- Line 15: `np.linalg.svd(A, compute_uv=False)` returns only the singular values; `np.linalg.cond` with no second argument is the 2-norm condition number "computed directly using the SVD" (NumPy documentation). Both agree with the hand values.

**The experiment: nearly collinear columns, float64 and float32.** For the fixture, κ≈2.9 and both methods are fine. To see the difference, make the columns nearly parallel. Take m=20 inputs `x=c+t`, with t evenly spaced from 0 to 1 and a shift c. When c is large, the column x is close to c times the column of ones: the two columns point almost the same way, and κ grows roughly like `c²` (the table below prints it: each factor 10 in c multiplies κ by about 100). The intended generating relation is `y=1+2x`, with coefficients `[1,2]`. The experiment measures distance from those coefficients, including rounding of the stored inputs as well as the solve.

**How to think about it.** Separate the arrays' storage dtype from the precision used inside a library call. In the installed NumPy 2.5.4, `np.linalg.qr` and `np.linalg.solve` use float64 internally for these real float32 inputs, then cast their returned arrays to float32 (primary source 12). The matrix products `Ad.T @ Ad`, `Ad.T @ yd` and `Q.T @ yd` operate on float32 arrays and return float32 arrays in that branch. It therefore mixes precisions. Below, the table and plot label "float32" means the input/result storage dtype, not an entirely single-precision algorithm. A float32 output alone does not reveal a library's internal precision.

<!-- run:ML02-13 -->
```python
import numpy as np

theta_true = np.array([1.0, 2.0])
m = 20
t = np.linspace(0.0, 1.0, m)
print(" shift c   cond(A)     cond(A^T A)  | float64 err NE   err QR    | float32 err NE   err QR")
for c in (0.0, 10.0, 100.0, 1000.0, 10000.0):
    x = c + t                                       # inputs far from 0: the two columns nearly parallel
    A = np.column_stack([np.ones(m), x])
    y = A @ theta_true                              # exact targets: the true answer is known
    row = [c, np.linalg.cond(A), np.linalg.cond(A.T @ A)]
    for dtype in (np.float64, np.float32):
        Ad, yd = A.astype(dtype), y.astype(dtype)
        ne = np.linalg.solve(Ad.T @ Ad, Ad.T @ yd)
        Q, R = np.linalg.qr(Ad)
        qr = np.linalg.solve(R, Q.T @ yd)
        rel = lambda est: np.linalg.norm(est.astype(np.float64) - theta_true) / np.linalg.norm(theta_true)
        row += [rel(ne), rel(qr)]
    print(f"{row[0]:7.0f} {row[1]:9.3e} {row[2]:12.3e}  | {row[3]:14.2e} {row[4]:9.2e}  | {row[5]:14.2e} {row[6]:9.2e}")
print("float64 eps", np.finfo(np.float64).eps, " float32 eps", np.finfo(np.float32).eps)
```

<!-- out:ML02-13 -->
```text
 shift c   cond(A)     cond(A^T A)  | float64 err NE   err QR    | float32 err NE   err QR
      0 4.183e+00    1.750e+01  |       1.49e-16  2.81e-16  |       5.25e-07  0.00e+00
     10 3.669e+02    1.346e+05  |       2.14e-12  3.63e-14  |       1.60e-03  2.68e-06
    100 3.328e+04    1.108e+09  |       1.03e-09  2.64e-14  |       7.76e-01  5.56e-04
   1000 3.298e+06    1.088e+13  |       1.94e-07  1.15e-10  |       2.98e+02  1.21e-01
  10000 3.295e+08    1.087e+17  |       3.58e-03  2.42e-08  |       5.61e+03  1.94e-01
float64 eps 2.220446049250313e-16  float32 eps 1.1920929e-07
```

- Line 5: `np.linspace(0.0, 1.0, m)` gives m evenly spaced numbers from 0 to 1 inclusive.
- Line 10: `[1,2]` are the intended generating coefficients. The comment "exact targets" refers to that mathematical construction. Floating-point multiplication and the separate casts of A and y can perturb it: the stored arrays need not have zero residual at `[1,2]`.
- Line 13: `astype(dtype)` converts to float64 or float32. float32 stores about 7 significant decimal digits (lesson 063); its eps is `2⁻²³≈1.19×10⁻⁷`.
- Line 14: the matrix products use the selected array dtype. For float32 arrays, `solve` then solves the rounded normal equations internally in float64 and casts the coefficients back to float32. Promotion cannot recover information lost in the products.
- Lines 15 and 16: with float32 input, QR computes internally in float64, then returns float32 Q and R. `Q.T @ yd` uses those float32 arrays; the triangular solve again computes in float64 and returns float32 coefficients. The float64 branch keeps float64 throughout (`np.linalg.solve` accepts any square matrix; a triangular one is a special case).
- Line 17: the **relative error** `‖θ_computed−θ_true‖/‖θ_true‖`, measured in float64 to reduce measurement rounding. It compares with the intended coefficients and includes input representation error as well as solver error.

Read the table row by row. In exact arithmetic, `κ₂(AᵀA)=κ₂(A)²`. The computed columns only approximate this identity: forming the Gram matrix and estimating its condition number both round. At c=10000 the displayed `cond(A)` squared is `(3.295×10⁸)²=1.0857025×10¹⁷`, while the other column prints `1.087×10¹⁷`; the unrounded computations also differ. In float64 at c = 10000 the normal equations keep about 2 or 3 correct digits (error `3.6e−3`) and QR about 8 (error `2.4e−8`). In float32 the normal equations have at most one correct digit left at c = 100 (error 0.78 in this run; another machine printed 0.16, see below) and none at c = 1000 (error about 300), while QR still has 3 to 4 digits at c = 100 (`5.6e−4`). Compare with the rule of thumb: in float32 at c = 100, `eps·κ(A)≈1.2e−7·3.3e4≈4e−3` and `eps·κ(A)²≈1.3e2`; the measured errors are below these estimates, as a rule of thumb that gives an order of size, not an exact value, allows.

**On another machine.** The two condition-number columns and the last line were the same on both machines that have run this program. The four error columns are not: they belong to the machine that recorded them, an x86_64 processor (the 64-bit Intel and AMD family) with torch 2.15.0 installed, on 2026-12-08. On the same day an aarch64 machine (the 64-bit ARM family) with the same NumPy version printed, among others, these rows:

```text
      0 4.183e+00    1.750e+01  |       1.49e-16  9.93e-17  |       5.25e-07  0.00e+00
    100 3.328e+04    1.108e+09  |       1.42e-09  7.54e-13  |       1.64e-01  5.56e-04
  10000 3.295e+08    1.087e+17  |       3.98e-03  7.62e-09  |       5.61e+03  1.93e-01
```

Why the error columns differ while the condition numbers agree, step by step:

1. Forming `AᵀA`, `Aᵀy`, Q and R takes many sums of products. The linear-algebra libraries under NumPy choose the order of those sums (they split the work into blocks that suit the processor) and whether to fuse a multiply and an add into one rounded operation. Every partial result is rounded, so two processors produce `AᵀA`, Q and R that differ in the last bit.
2. The amplification depends on the least-squares problem, including the residual and the direction of the perturbation. For these nearly consistent examples, `eps·κ` for QR and `eps·κ²` for normal equations are useful guides. They do not bound every least-squares problem; the residual-dependent example below has order `κ²` sensitivity even with QR.
3. Sensitivity and rounding both matter. The intended problem is the same on both machines, but the sizes and directions of the small rounding changes differ. This explains why the broad loss of accuracy as c grows can agree without equal errors at each c. The digits of the error, and sometimes even its factor (0.78 against 0.16 for float32 at c = 100, `2.4e−8` against `7.6e−9` for float64 QR at c = 10000), differ.
4. There are no random numbers in the program; the differences come from rounding alone.

What is the same on both machines: the condition numbers; at c = 0 both methods are at rounding level in each precision; from c = 10 on, the normal-equation error is at least 50 times the QR error in both precisions (the smallest ratio on either machine is 59, float64 at c = 10 on the first); float32 normal equations have no correct digit at c = 1000 (about 300 on both) while float32 QR keeps about one (0.12 and 0.08); every measured error is below its rule-of-thumb estimate. Those are the conclusions of the experiment, and they hold on both. What does not carry over is an error's exact value, and at c = 0 which method happens to be the more accurate: there both errors are a few units of eps, and the order between them is a coin toss of rounding. Read an error from an ill-conditioned solve as an order of size, never as a number to compare digit by digit.

**Check the stored inputs exactly.** At c=0, convert each stored float32 value to its exact rational value. The next snippet checks the residual of the intended coefficients without rounding the subtraction.

<!-- run:ML02-23 -->
```python
from fractions import Fraction

import numpy as np

A = np.column_stack([np.ones(20), np.linspace(0.0, 1.0, 20)])
y = A @ np.array([1.0, 2.0])
A32, y32 = A.astype(np.float32), y.astype(np.float32)
xs = [Fraction(float(x)) for x in A32[:, 1]]  # exact rational value of each stored float
ys = [Fraction(float(v)) for v in y32]
residual = [v - 1 - 2*x for x, v in zip(xs, ys)]
print("stored row 1: x =", xs[1], " y =", ys[1])
print("row 1 residual at [1, 2]:", residual[1])
print("sum of stored residuals at [1, 2]:", sum(residual))
```

<!-- out:ML02-23 -->
```text
stored row 1: x = 7064091/134217728  y = 9271619/8388608
row 1 residual at [1, 2]: -3/67108864
sum of stored residuals at [1, 2]: 3/67108864
```

The assignments to A and y construct the arrays as ML02-13 does. `Fraction(float(x))` preserves each float32 value exactly because float64 can represent it. The residual list then uses exact rational subtraction. Its nonzero sum means `[1,2]` does not satisfy stationarity for these stored rows. This is input representation error before either solver runs.

**By hand: a nonzero residual can change the sensitivity.** Let `A=[[1,0],[0,s],[0,0]]`, `y=[1,0,1]`, with `0<s<1`. Its columns are perpendicular, with lengths 1 and s, so `κ₂(A)=1/s`. The minimizing coefficients are `[1,0]` and the residual is `[0,0,1]`.

1. Change only the bottom-right matrix entry to η. The loss becomes `(1−θ₁)²+s²θ₂²+(1−ηθ₂)²`.
2. The first term is minimized at `θ₁=1`. Differentiate the other terms: `2s²θ₂−2η(1−ηθ₂)=0`.
3. Rearrange: `(s²+η²)θ₂=η`. Since the divisor is positive, `θ₂=η/(s²+η²)`.
4. For `|η|≪s`, this is approximately `η/s²=ηκ₂(A)²`. The matrix change has relative 2-norm `|η|`, and the original coefficient vector has norm 1, so this is also the relative coefficient change.
5. With `s=10⁻⁴` and `η=10⁻¹²`, the coefficient change is about `10⁻⁴`; `ηκ` would be only `10⁻⁸`. QR correctly solves the changed problem. A stable algorithm cannot undo the problem's sensitivity.

**In Python, line by line.**

<!-- run:ML02-22 -->
```python
import numpy as np

s, eta = 1e-4, 1e-12
A = np.array([[1.0, 0.0], [0.0, s], [0.0, 0.0]])
y = np.array([1.0, 0.0, 1.0])
changed = A.copy()
changed[2, 1] = eta
Q, R = np.linalg.qr(changed)
theta = np.linalg.solve(R, Q.T @ y)
print(f"cond(A) = {np.linalg.cond(A):.0f}")
print(f"relative matrix change = {np.linalg.norm(changed-A, 2)/np.linalg.norm(A, 2):.1e}")
print(f"QR coefficient 2 = {theta[1]:.6e}")
print(f"formula eta/(s*s+eta*eta) = {eta/(s*s+eta*eta):.6e}")
print(f"eta * cond(A) = {eta*np.linalg.cond(A):.1e}")
```

<!-- out:ML02-22 -->
```text
cond(A) = 10000
relative matrix change = 1.0e-12
QR coefficient 2 = 1.000000e-04
formula eta/(s*s+eta*eta) = 1.000000e-04
eta * cond(A) = 1.0e-08
```

The first arrays define the original problem. Copying A and changing one entry isolates the perturbation. QR and back-substitution solve the changed problem. The printed formula checks that solution independently, while the last line shows why `eta * cond(A)` is too small as a general sensitivity rule.

**Picture.**

![Left: the plane of the two columns drawn in the coordinates q1 and q2. The green arrow a1 lies along q1 with length root 3. The purple arrow a2 reaches the point (root 3, root 2); a dashed orange segment drops from it perpendicular to the q1 axis, labelled v2 with length root 2, and its foot is labelled r12 q1 = (1, 1, 1).](../../../figures/ML02_gram_schmidt.png)

Find the q₁ axis first: a₁ lies on it, with length √3 (that is r₁₁). The arrow a₂ does not; its shadow on the q₁ axis has length √3 (that is r₁₂), and what is left, the dashed orange segment, is perpendicular to q₁ with length √2 (that is r₂₂). Conclude: R is the table of these three lengths, and Gram–Schmidt is "subtract the shadow, then rescale" done once per column.

![Two log-log panels labelled by input/result storage dtype, float64 and float32; both use float64 internally for NumPy QR and solves. Relative coefficient error is plotted against the condition number of the design. Orange circles show normal-equation errors and blue squares show QR errors. Dotted lines show eps times cond squared and eps times cond as guides, not fitted trends or universal bounds. In float32 the orange curve passes error 1 near cond 10 to the 4.](../../../figures/ML02_conditioning.png)

Read the axes first: across, the condition number of the design, from about 10 to `10¹⁰`; up, the relative error from the intended coefficients. Error 1 means an error vector as long as that coefficient vector. Orange points show normal equations; blue points show QR. The panel titles name input/result storage; both use float64 inside NumPy's QR and solves. Only the dotted guides have fixed log-log slopes 2 and 1. The measured curves fluctuate, and the gap below each guide changes with κ. QR is more accurate at the sampled points here; this figure does not establish a universal factor of two in digits lost.

**Common mistake.** Leaving Q out, or changing Q without R. The original text warns that "using the first two entries of y instead of Qᵀy solves a different triangular problem"; [preflight.py](../projects/01_finite_regression/preflight.py) line 86 computes exactly that wrong solve, `np.linalg.solve(r, y[:2])`, as a negative control. Here it is, with the second mistake of Exercise 5.

<!-- run:ML02-14 -->
```python
import numpy as np

A = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
y = np.array([1.0, 2.0, 2.0])
Q, R = np.linalg.qr(A)

right = np.linalg.solve(R, Q.T @ y)        # R theta = Q^T y
wrong = np.linalg.solve(R, y[:2])          # forgot Q: uses the first two targets instead
print("R theta = Q^T y   ->", np.round(right, 6))
print("R theta = y[:2]   ->", np.round(wrong, 6))

Q_bad = Q.copy()
Q_bad[:, 1] *= -1                          # flip one column of Q, leave R alone
print("Q_bad still orthonormal:", np.allclose(Q_bad.T @ Q_bad, np.eye(2)),
      "  Q_bad R reproduces A:", np.allclose(Q_bad @ R, A))
print("solution with Q_bad:", np.round(np.linalg.solve(R, Q_bad.T @ y), 6))
```

<!-- out:ML02-14 -->
```text
R theta = Q^T y   -> [1.166667 0.5     ]
R theta = y[:2]   -> [ 0.836863 -1.414214]
Q_bad still orthonormal: True   Q_bad R reproduces A: False
solution with Q_bad: [ 2.166667 -0.5     ]
```

Both wrong answers are confident numbers with no error message. The flipped column passes the orthogonality check and fails the reconstruction check: that is why Exercise 5's solution says "orthogonality alone would not catch the unrepaired reconstruction error". How to notice: after any QR, check both `QᵀQ≈I` and `QR≈A`, and after any solve, check `Aᵀr≈0`.

**Why a researcher cares.** Mixed precision is normal in deep learning: weights and activations are often stored in 16- or 32-bit floats. When fitting a least-squares probe or regression on correlated features, inspect both storage and internal computation precision. This NumPy experiment demonstrates one specific mixture; its measured errors do not automatically transfer to another implementation or objective. `code/ml/ml1.py` lines 30 to 35 solve the fixture through QR, `np.linalg.solve(R, Q.T@y)`, and its `qr_fit` function (lines 203 to 211) uses the same route. [Lesson 029](../../../lessons/03_linear_algebra/029_pca_conditioning_and_numerical_rank.md) derives `κ₂(AᵀA)=κ₂(A)²` and the digits-lost rule of thumb; [lesson 067](../../../lessons/08_deeper_linear_algebra/067_numerical_orthogonality_householder_qr_and_least_squares.md) builds the Householder QR that NumPy and the accepted solver use, and explains why classical Gram–Schmidt, the hand method above, loses orthogonality in floating point (Wikipedia states that "the (classical) Gram–Schmidt process is numerically unstable"); [lesson 077](../../../lessons/08_deeper_linear_algebra/077_complex_householder_qr_and_schur_factorization.md) extends Householder QR to complex matrices. [Tutorial 17.8](../../../../tutorial/17_linear_algebra_deeper.md#178-norms-and-conditioning-practical-notes) computes a condition number for a real GPT-2 weight matrix.

## Worked example 2: change units while preserving the model

Replace x by u=1000x. The same line is
`a+(b/1000)u`, so coefficients become [7/6,1/2000], while fitted values,
residuals and SSE stay unchanged in exact arithmetic. A large numerical
change in slope can be a change of units, not improved prediction.

Replace x by x+10 instead. Since x=(x+10)−10, the coefficients become
`[a−10b,b]=[−23/6,1/2]`. Again predictions on translated inputs remain the
same. Thus coefficient magnitude alone is not an invariant performance measure.
A train-fitted scaler would additionally have state and ownership; future ML03
teaches that pipeline, not this hand change of coordinates.

Extrapolating our original fit to x=100 gives 307/6≈51.1667. The six-point
population has support only 0,1,2, so that query is outside the task. Algebra
can calculate the value but cannot give it a population guarantee. Clipping
it to 4 defines another decision rule; it does not justify the extrapolation.

### Step by step: changing units and origin, and extrapolation

This part slows down the two coordinate changes of worked example 2, checks that predictions do not change, shows a side effect the original text does not mention (the condition number does change), and works through the extrapolation to x=100.

**Say it aloud.**

- `u=1000x`. "u equals one thousand x": the same input measured in a unit a thousand times smaller (for example millimetres instead of metres, if x were in metres).
- `a+(b/1000)u`. "a plus b over one thousand, times u."
- `x=(x+10)−10`. "x equals x plus ten, minus ten": the trick that rewrites the old line in the new coordinate.
- Say "the coefficients changed; the fitted function did not". Do not say "the slope became smaller, so x matters less".

**How to think about it.**

1. What is invariant? The function from an input (a physical quantity) to a prediction. Its formula depends on how you write the input.
2. What changes? The coefficients, and also the conditioning of the design (see the Python output).
3. What would break the equivalence? Inconsistent transforms, a zero scale, or numerical error after an ill-conditioned coordinate change. Learning the mean and scale from data does not itself break the algebra. Once `μ` and `s≠0` are fixed, `z=(x−μ)/s` gives `a+bx=(a+bμ)+(bs)z`. For the fixture, `μ=1`, `s=√(2/3)`, so the transformed coefficients are `[5/3,√(2/3)/2]` and all predictions agree. ML03's rule to fit the transform on training rows concerns evaluation discipline, not this algebraic equivalence.
4. What is extrapolation? Predicting at an input outside the range of the data. The formula gives a number; nothing in the data supports it.

**By hand, every step.**

1. Unit change. In the old line `a+bx`, replace x by `u/1000`: `a+b·u/1000=a+(b/1000)u`. New coefficients `[7/6,(1/2)/1000]=[7/6,1/2000]`.
2. Check at x=2, so u=2000: old `7/6+1=13/6`; new `7/6+2000/2000=7/6+1=13/6`. The same.
3. Origin change. Let `s=x+10`, so `x=s−10`. Then `a+bx=a+b(s−10)=(a−10b)+bs`. New coefficients `[7/6−10·1/2,1/2]=[7/6−5,1/2]=[7/6−30/6,1/2]=[−23/6,1/2]`.
4. Check at x=0, so s=10: old `7/6`; new `−23/6+10/2=−23/6+30/6=7/6`. The same.
5. Extrapolation to x=100: `7/6+100/2=7/6+50=7/6+300/6=307/6≈51.1667`.
6. Why 51.1667 has no support: under ML01's six-point law, x is 0, 1 or 2 and every target is between 0 and 4. The rule `a+bx` was only ever compared with data at x in {0, 1, 2}.

**In Python, line by line.**

<!-- run:ML02-15 -->
```python
from fractions import Fraction

import numpy as np

x = [0, 1, 2]
y = [1, 2, 2]
a, b = Fraction(7, 6), Fraction(1, 2)

u = [1000 * xi for xi in x]                       # the same input in other units
a_u, b_u = a, b / 1000
s = [xi + 10 for xi in x]                         # the same input with its origin moved
a_s, b_s = a - 10 * b, b
print("original:  coefficients", [str(a), str(b)], " predictions", [str(a + b * xi) for xi in x])
print("u = 1000x: coefficients", [str(a_u), str(b_u)], " predictions", [str(a_u + b_u * ui) for ui in u])
print("s = x + 10: coefficients", [str(a_s), str(b_s)], " predictions", [str(a_s + b_s * si) for si in s])
print("extrapolation to x = 100:", a + b * 100, "approx", round(float(a + b * 100), 4))

for name, col in (("x", x), ("1000 x", u), ("x + 10", s)):
    A = np.column_stack([np.ones(3), np.array(col, dtype=float)])
    print(f"cond of the design with column {name:7s}: {np.linalg.cond(A):12.3f}")
```

<!-- out:ML02-15 -->
```text
original:  coefficients ['7/6', '1/2']  predictions ['7/6', '5/3', '13/6']
u = 1000x: coefficients ['7/6', '1/2000']  predictions ['7/6', '5/3', '13/6']
s = x + 10: coefficients ['-23/6', '1/2']  predictions ['7/6', '5/3', '13/6']
extrapolation to x = 100: 307/6 approx 51.1667
cond of the design with column x      :        2.924
cond of the design with column 1000 x :     2041.242
cond of the design with column x + 10 :      150.229
```

- Lines 9 to 12: the two coordinate changes and the coefficients from steps 1 and 3, derived by algebra, not by refitting.
- Lines 13 to 15: all three print the same predictions `7/6, 5/3, 13/6`.
- Lines 18 to 20: the condition number of each design. The same model has `κ≈2.9`, `≈2041` and `≈150` in the three coordinate systems. Moving the inputs away from 0 makes the column x nearly parallel to the column of ones (the experiment of the QR section did this on purpose); stretching one column makes the two columns very different in length. Both raise κ, so both cost digits in floating point.

**Why a researcher cares.** Coefficient sizes are often read as "importance": a large weight means a feature matters. Step 1 shows that a unit change alone can multiply a coefficient by any factor. Before comparing coefficients across features, put the features on comparable scales, and say how. The condition numbers explain why fitting code standardizes inputs (subtract a mean, divide by a spread): it does not change what a linear model can fit, but it makes the computation better conditioned. ML03 teaches that a standardizer fitted on data is part of the model and must be fitted on the training rows only. Extrapolation is the regression form of a problem every model has: a language model asked about inputs unlike its training text still returns an output, and the output's confidence says nothing about its support.

## Boundary: exact rank and numerical rejection are different

If x=[1,1,1] and y=[1,2,2], every fitted row is a+b. Only a+b=5/3 is
identified; choosing a=5/3,b=0 is one of infinitely many solutions. Our
accepted unregularized least-squares adapter rejects this design rather than
silently choosing a pseudoinverse or a regularized model.

The accepted solver additionally rejects when
`abs(R_ii)/max(abs(R)) <= rank_rtol`, with default `max(m,n)*float64_eps`.
This unpivoted, scale-sensitive diagonal rule is a **heuristic**. Rejection
does not prove exact dependence, and acceptance does not certify every input
coordinate or a justified universal numerical rank. Never lower the threshold
or resample a principal seed merely to obtain a fit. Record rejection and stop
before principal selection/test, as the protocol specifies.

Inputs must be nonempty finite base float64 ndarrays; masked arrays, subclasses,
booleans, malformed shapes and nonfinite arithmetic are rejected by the stated
contracts. Caller arrays are preserved. The accepted solver documents scale-
ratio underflow/overflow limits; finite input is not a promise of a representable
solution. General subnormal accuracy, pivoted rank revelation and numerical SVD
are not new claims supplied by this adapter.

### Step by step: an exactly rank-deficient design, and a numerical rejection rule

This part slows down the two kinds of failure: exact rank deficiency, where infinitely many coefficient vectors fit equally well, and the accepted solver's numerical rule, which rejects some designs that are exactly full rank and is sensitive to units.

**Say it aloud.**

- "Only a+b is identified": "the data determine the sum a plus b, and nothing else."
- `abs(R_ii)/max(abs(R)) <= rank_rtol`. "The absolute value of R i i, divided by the largest absolute entry of R, is at most rank r tol." By meaning: "some diagonal entry of R is tiny compared with the largest entry of R."
- `max(m,n)*float64_eps`. "The larger of m and n, times float64 epsilon."
- Say "the solver rejected the design under its rank policy". Do not say "the design has rank 1" unless you have shown it exactly.

**How to think about it.**

1. What does a zero diagonal entry of R mean? In exact two-column QR with a nonzero first column, `abs(R₂₂)` is the length of what remains of column 2 after removing its projection onto column 1. Our positive-diagonal hand convention makes `R₂₂` itself that length. NumPy printed `R₂₂≈−1.414214` in ML02-11; its absolute value approximates the remainder length √2. An exactly zero remainder means column 2 is a multiple of column 1. A small computed entry needs a numerical policy, as below.
2. Why use a ratio? A diagonal entry of `10⁻¹²` is tiny next to an entry of 1, but not next to an entry of `10⁻¹²`. Dividing by the largest entry of R makes the rule ignore the overall scale of A.
3. Why is the rule still scale-sensitive? It divides by one number for the whole matrix. If one column is measured in very large units, its numerical entries and diagonal entry can be small compared with the other column's entries, although the columns are far from parallel. A unit `10²⁰` times larger gives numbers `10⁻²⁰` times as large; on the fixture the remainder norm becomes `10⁻²⁰√2` and the diagonal ratio becomes `10⁻²⁰√(2/3)≈8.165×10⁻²¹`.
4. What does rejection protect against? Solving `Rθ=Qᵀy` divides by `R_ii`. A tiny `R_ii` turns rounding noise into huge coefficients.
5. What is it NOT saying? A rejection does not prove the columns are exactly dependent, and an acceptance does not prove the coefficients are accurate.

**By hand, every step: x=[1,1,1].**

1. `A=[[1,1],[1,1],[1,1]]`: both columns are `[1,1,1]`.
2. Every fitted value is `a·1+b·1=a+b`, the same number for every row.
3. The best constant for `y=[1,2,2]` is the mean 5/3 (ML01), so least squares requires `a+b=5/3` and nothing more.
4. Three solutions: `[5/3,0]`, `[2/3,1]`, `[0,5/3]`. Each gives fitted values `[5/3,5/3,5/3]` and SSE `(1−5/3)²+2(2−5/3)²=4/9+2/9=6/9=2/3`.
5. The null space: `Ad=0` means `d₁+d₂=0`, so `d=t·[1,−1]` for any t. Adding such a d to a solution gives another solution.
6. `AᵀA=[[3,3],[3,3]]`, determinant `9−9=0`: the normal equations have no unique solution, and `np.linalg.solve` raises an error.
7. Gram–Schmidt: `q₁=[1,1,1]/√3`, `r₁₂=q₁·a₂=√3`, `v₂=a₂−√3q₁=[0,0,0]`, so `r₂₂=0`. Back-substitution would divide by 0.

**By hand: the rule on a nearly dependent design.** Take `x=[1,1,1+δ]` with a small δ>0. Use the positive-diagonal Gram–Schmidt convention for these exact formulas; the numerical rule uses absolute values, so it also permits the other QR signs.

1. `R₁₁=√3` (column 1 is still `[1,1,1]`) and `R₁₂=q₁·a₂=(3+δ)/√3`, so the largest entry of R is about √3.
2. `v₂=a₂−R₁₂q₁=[1,1,1+δ]−((3+δ)/3)[1,1,1]=[−δ/3,−δ/3,2δ/3]`.
3. `R₂₂=‖v₂‖=δ·√(1/9+1/9+4/9)=δ·√(6/9)=δ·√6/3≈0.8165δ`.
4. The exact ratio for row 2 is `δ√2/(3+δ)`. For small positive δ this is approximately `(√2/3)δ≈0.471δ`; the last coefficient is rounded to three significant digits.
5. With m=3, n=2: `rank_rtol=3·2⁻⁵²≈6.66×10⁻¹⁶`. Using the small-δ approximation gives a rejection scale near `δ≈(6.66×10⁻¹⁶)/0.471≈1.4×10⁻¹⁵`. Actual rejection uses the computed R, not this rounded estimate.
6. Stored rank depends on whether `float(1+δ)` differs from 1, not just whether δ differs from zero. With `δ=1e-15`, Python prints `1+δ` as `1.000000000000001`; its stored difference from 1 is about `1.11022×10⁻¹⁵`. That design is exactly full rank as stored, yet the rule rejects it. With `δ=1e-16`, δ is nonzero but `1+δ` rounds to 1: the stored columns are identical. Use the actual stored difference in the algebra above. Rejection is not proof of dependence.

**In Python, line by line.**

<!-- run:ML02-16 -->
```python
import numpy as np

A = np.array([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]])     # x = [1, 1, 1]: the two columns are equal
y = np.array([1.0, 2.0, 2.0])
print("A^T A =", (A.T @ A).tolist(), "  determinant =", np.linalg.det(A.T @ A))
try:
    np.linalg.solve(A.T @ A, A.T @ y)
except np.linalg.LinAlgError as e:
    print(type(e).__name__ + ":", e)
Q, R = np.linalg.qr(A)
print("R =", (np.round(R, 6) + 0.0).tolist())
for theta in ([5 / 3, 0.0], [2 / 3, 1.0], [0.0, 5 / 3]):
    print("theta", np.round(theta, 4), "-> predictions", np.round(A @ np.array(theta), 4), " SSE", round(float(np.sum((y - A @ np.array(theta)) ** 2)), 4))
```

<!-- out:ML02-16 -->
```text
A^T A = [[3.0, 3.0], [3.0, 3.0]]   determinant = 0.0
LinAlgError: Singular matrix
R = [[-1.732051, -1.732051], [0.0, 0.0]]
theta [1.6667 0.    ] -> predictions [1.6667 1.6667 1.6667]  SSE 0.6667
theta [0.6667 1.    ] -> predictions [1.6667 1.6667 1.6667]  SSE 0.6667
theta [0.     1.6667] -> predictions [1.6667 1.6667 1.6667]  SSE 0.6667
```

- Lines 6 to 9: `try`/`except` runs the solve and, if it raises `LinAlgError`, prints the error instead of stopping. NumPy documents that `solve` raises `LinAlgError` "If a is singular or not square".
- Line 11: `R₂₂` prints as 0 after rounding to 6 places: step 7. (In floating point it is a tiny number or exactly zero, depending on rounding; the solver's rule exists for that reason.)
- Lines 12 and 13: step 4. Three different θ, the same predictions and the same SSE.

<!-- run:ML02-17 -->
```python
import numpy as np


def diagonal_rule(A, rank_rtol=None):
    """The accepted solver's rejection test (qr.py, least_squares): reject if any |R_ii| / max|R| <= rank_rtol."""
    m, n = A.shape
    if rank_rtol is None:
        rank_rtol = max(m, n) * np.finfo(np.float64).eps
    R = np.linalg.qr(A)[1]
    ratios = np.abs(np.diag(R)) / np.abs(R).max()
    return ratios, rank_rtol, bool(np.any(ratios <= rank_rtol))


for delta in (1.0, 1e-8, 1e-15, 0.0):
    x = np.array([1.0, 1.0, 1.0 + delta])
    A = np.column_stack([np.ones(3), x])
    ratios, tol, reject = diagonal_rule(A)
    print(f"x3 = 1 + {delta:.0e}: |R_ii|/max|R| = {ratios[0]:.3e}, {ratios[1]:.3e}; rank_rtol = {tol:.3e}; reject: {reject}")

for unit in (1.0, 1e-20):                         # the fixture's x measured in a unit 10^20 times larger
    A = np.column_stack([np.ones(3), unit * np.array([0.0, 1.0, 2.0])])
    ratios, tol, reject = diagonal_rule(A)
    print(f"fixture, x column times {unit:.0e}: ratios {ratios[0]:.3e}, {ratios[1]:.3e}; reject: {reject}")
```

<!-- out:ML02-17 -->
```text
x3 = 1 + 1e+00: |R_ii|/max|R| = 7.500e-01, 3.536e-01; rank_rtol = 6.661e-16; reject: False
x3 = 1 + 1e-08: |R_ii|/max|R| = 1.000e+00, 4.714e-09; rank_rtol = 6.661e-16; reject: False
x3 = 1 + 1e-15: |R_ii|/max|R| = 1.000e+00, 5.658e-16; rank_rtol = 6.661e-16; reject: True
x3 = 1 + 0e+00: |R_ii|/max|R| = 1.000e+00, 1.809e-17; rank_rtol = 6.661e-16; reject: True
fixture, x column times 1e+00: ratios 1.000e+00, 8.165e-01; reject: False
fixture, x column times 1e-20: ratios 1.000e+00, 8.165e-21; reject: True
```

- Lines 4 to 11: a re-typing of the rule only, mirroring `prereq/projects/06_numerical_qr/qr.py` lines 138 and 139 (`rscale = float(np.max(np.abs(r)))` and the `np.any(...) <= rank_rtol` test). It uses NumPy's QR, not the accepted Householder code, so the last digits of the ratios can differ from the accepted solver's.
- Lines 14 to 18: steps 1 to 6 for several δ. At δ=10⁻⁸ the ratio is `4.7×10⁻⁹`, about `0.471δ` as step 4 predicts, and the design is accepted although its condition number is about `4×10⁸`. At δ=10⁻¹⁵ it is rejected although exactly full rank. At δ=0 the ratio is not exactly 0 (rounding leaves about `10⁻¹⁷`), and the rule correctly rejects.
- Lines 20 to 23: the perfectly ordinary fixture, with the x column multiplied by `10⁻²⁰` (a change of units, as in worked example 2). Ratio `8.165×10⁻²¹`: rejected. The rule is scale-sensitive: the same model in other units is refused.

**Picture.**

![Contour lines of SSE over intercept and slope for x = [1, 1, 1]: parallel straight lines instead of ellipses. A thick blue line a + b = 5/3 marks the floor of the valley, with the three solutions (5/3, 0), (2/3, 1) and (0, 5/3) marked on it, and a purple double arrow along the direction (1, -1).](../../../figures/ML02_rank_deficient.png)

Compare with the right panel of the five-point picture: there the contours were closed ellipses around one point. Here they are parallel lines, and the lowest set is a whole line, a + b = 5/3. Every point of it has SSE 2/3. Moving along the purple direction (1, −1) does not change the loss at all. Conclude: when the columns are dependent, the fit (the fitted values) is unique but the coefficients are not, and a solver must state how it selects coefficients. This project chooses rejection; a documented minimum-norm convention is another valid choice.

**How to think about it.** A **one-hot encoding** gives each category its own indicator column: an entry is 1 if the row has that category and 0 otherwise. For rows `[blue,red,blue]`, ordered columns `[blue,red]` give rows `[1,0]`, `[0,1]`, `[1,0]`. Each row has exactly one category, so exactly one entry is 1. The columns `[1,0,1]` and `[0,1,0]` therefore add to `[1,1,1]`, the intercept column. Including all three columns creates a dependence. This example assumes every row belongs to one of the listed categories; [ML03](ml03_features_and_owned_preprocessing.md) teaches how to handle unseen categories and store the column order.

**Why a researcher cares.** Dependent or nearly dependent columns are common in practice: a feature recorded in two units, one-hot columns plus an intercept (the one-hot columns add up to the column of ones), or activations of a network layer, which are often concentrated in far fewer directions than there are units. The Moore–Penrose pseudoinverse selects the unique least-squares coefficient vector with smallest Euclidean norm. Here `a+b=5/3`, so `a²+b²=a²+(5/3−a)²=2(a−5/6)²+25/18`, uniquely minimized at `a=b=5/6`. This is a specified extra convention, not an arbitrary choice. Numerical rank thresholds can still affect a computed answer near a rank boundary. NumPy's `lstsq` documents the same minimum-norm selection when minimizers are not unique (primary source 4). Lesson 029, section "Numerical rank uses an explicit scale threshold", explains why any numerical rank decision needs a stated threshold; `code/ml/ml1.py` line 208 rejects with `np.linalg.matrix_rank`, a different rule from the accepted solver's, and the two rules can disagree on borderline designs.

## Code, protocol and development evidence

[models.py](../projects/01_finite_regression/models.py) constructs columns
[1,x] from a validated training dataset and imports accepted project 06
`least_squares`; it does not edit or reimplement that numerical algorithm.
[preflight.py](../projects/01_finite_regression/preflight.py) compares the
hand coefficients/residuals/SSE with exact constants, prints numerical
diagnostics and exercises labeled negative controls. The [protocol](../projects/01_finite_regression/PROTOCOL.md)
retains raw fit diagnostics separately from clipped normalized evaluation loss.
[test_project.py](../projects/01_finite_regression/test_project.py) checks
role/state and representation boundaries from an external working directory.
Read the separately accepted retained report (not included in public edition)
and results (not included in this public edition).

The browser coefficient/residual companion varies the three hand observations
and one-feature input spacing. It is JavaScript illustration, not Python QR
execution, a frozen study replay or a universal rank certificate.

### Step by step: reading the project code, and refitting the retained study's line

This part reads the project's fitting path from the training rows to the coefficients, then redoes the retained study's affine fit from the counts in its report: once exactly, once with a short QR re-typing, and compares both with the stored numbers.

**Say it aloud.**

- "models.py builds the design `[1,x]` and calls the accepted `least_squares`": "the project builds the table and hands it to a solver that was checked separately."
- "preflight compares with exact constants": "before any real data, the code is run on the hand fixture and its output is compared with 7/6, 1/2, the residuals and 1/6."
- "a negative control": a run that must fail or give a known wrong answer, to show that a check can detect a fault.

**How to think about it.**

1. Where does each number come from? Training rows → design (models.py line 80) → tolerance (line 81) → solver (line 82, `solve_design`, which calls `QR.least_squares`, lines 34 to 36) → coefficients stored in order `[a,b]` (line 83).
2. What is checked before the study? preflight.py lines 55 to 65 fit the fixture and measure the largest difference from the exact coefficients, residuals and SSE; line 86 computes the "Q absent" wrong solve of the QR section; lines 87 to 89 the no-intercept wrong route of worked example 1.
3. Why re-derive a retained number? A number you can reproduce by a second route is a number you understand. If the routes disagree, one of them has a bug, or the record is not what you think it is.
4. What is it NOT saying? Reproducing the coefficients says nothing about whether the line is a good model; ML01's selection and test steps decide that.

**By hand, every step: the retained study's normal equations.** The report (not included in public edition) gives the training counts: (0,0) 7 rows, (0,2) 18, (1,1) 9, (1,3) 10, (2,2) 5, (2,4) 11; 60 rows in total.

1. Ones with ones: `m=7+18+9+10+5+11=60`.
2. Ones with x: rows with x=1 count 1 each, rows with x=2 count 2 each: `(9+10)·1+(5+11)·2=19+32=51`.
3. x with x: `(9+10)·1+(5+11)·4=19+64=83`.
4. Ones with y: `7·0+18·2+9·1+10·3+5·2+11·4=0+36+9+30+10+44=129`.
5. x with y: `9·1·1+10·1·3+5·2·2+11·2·4=9+30+20+88=147`.
6. So `AᵀA=[[60,51],[51,83]]` and `Aᵀy=[129,147]`, as the report states.
7. Determinant: `60·83−51·51=4980−2601=2379`.
8. `b=(60·147−51·129)/2379=(8820−6579)/2379=2241/2379`. Divide top and bottom by 3: `747/793`.
9. `a=(129−51b)/60`. With `b=747/793`: `51·747=38097`, `129·793=102297`, so `a=(102297−38097)/(793·60)=64200/47580=1070/793` (divide by 60).
10. As decimals: `a≈1.349306`, `b≈0.941992`.

**In Python, line by line.** The solver below is a short re-typing of the accepted `least_squares` (prereq/projects/06_numerical_qr/qr.py lines 116 to 150): the same rejection rule and the same back-substitution loop, but NumPy's QR in place of the accepted Householder code and without its input checks and scaling.

<!-- run:ML02-18 -->
```python
from fractions import Fraction

import numpy as np

# Training counts of the retained study, from REPORT.md: (x, y) -> number of training rows.
counts = {(0, 0): 7, (0, 2): 18, (1, 1): 9, (1, 3): 10, (2, 2): 5, (2, 4): 11}
rows = [xy for xy, n in counts.items() for _ in range(n)]
x = np.array([r[0] for r in rows], dtype=np.float64)
y = np.array([r[1] for r in rows], dtype=np.float64)
A = np.column_stack([np.ones(len(rows)), x])          # intercept first, as models.py line 80 builds it
print("rows:", len(rows), "  A^T A =", (A.T @ A).astype(int).tolist(), "  A^T y =", (A.T @ y).astype(int).tolist())

det = 60 * 83 - 51 * 51
b = Fraction(60 * 147 - 51 * 129, det)
a = Fraction(129 - 51 * b, 60)
print("exact: a =", a, "approx", float(a), "  b =", b, "approx", float(b))


def least_squares(A, y, rank_rtol=None):
    """QR least squares with the accepted solver's diagonal rejection rule (a short re-typing, not the original)."""
    m, n = A.shape
    rank_rtol = max(m, n) * np.finfo(np.float64).eps if rank_rtol is None else rank_rtol
    Q, R = np.linalg.qr(A)
    if np.any(np.abs(np.diag(R)) / np.abs(R).max() <= rank_rtol):
        raise ValueError("rank policy rejects a zero or small diagonal pivot")
    c = Q.T @ y
    theta = np.zeros(n)
    for i in range(n - 1, -1, -1):                     # back-substitution, as in qr.py's loop
        theta[i] = (c[i] - R[i, i + 1:] @ theta[i + 1:]) / R[i, i]
    return theta


theta = least_squares(A, y)
retained = [1.3493064312736442, 0.9419924337957122]
print("QR here :", theta.tolist())
print("retained:", retained)
print("largest difference:", float(np.max(np.abs(theta - retained))), "  default rank_rtol:", max(A.shape) * np.finfo(np.float64).eps)
```

<!-- out:ML02-18 -->
```text
rows: 60   A^T A = [[60, 51], [51, 83]]   A^T y = [129, 147]
exact: a = 1070/793 approx 1.3493064312736445   b = 747/793 approx 0.9419924337957125
QR here : [1.3493064312736445, 0.9419924337957125]
retained: [1.3493064312736442, 0.9419924337957122]
largest difference: 3.3306690738754696e-16   default rank_rtol: 1.3322676295501878e-14
```

- Line 7: a nested comprehension repeats each (x, y) pair as many times as its count: 60 rows.
- Line 11: steps 1 to 6.
- Lines 13 to 16: steps 7 to 9 with Fractions: `1070/793` and `747/793`.
- Lines 19 to 30: the re-typed solver. Line 24 is the rejection rule of the boundary section; lines 28 and 29 are the loop of qr.py lines 149 and 150.
- Lines 33 to 37: the retained coefficients are copied from the report (`[1.3493064312736442, 0.9419924337957122]`). The two routes differ by `3.3×10⁻¹⁶`, which is in the last binary digits of a number near 1 (the spacing of float64 numbers between 1 and 2 is `2.2×10⁻¹⁶`). The QR here happens to equal the float64 value of the exact fraction; the accepted Householder code rounds differently in the last digit. Both are correct to rounding; neither is "more true" in a way that matters for the study.

**Why a researcher cares.** Reproducing a stored number from its inputs, by a route that does not share code with the original, is the basic check of [Chapter 49 on reproducing papers](../../../../tutorial/49_reproducing_papers.md) applied to one line of a report. Expect agreement to rounding, not to every digit: two correct float64 computations of the same quantity often differ in the last place, and a comparison with a tolerance of a few `eps` times the size of the numbers is the right test. A difference of `10⁻⁶` here would have meant a different data set or a bug.

## Mental model and translation practice

Regression projects a target vector onto a permitted feature-column space.
Coefficients describe that projection in an ordered basis; residuals describe
what that basis cannot fit on those rows. Say “training residual” before
inferring a population error. “Insert an intercept” translates to a column
of ones; “preserve feature order” means matching [intercept,slope] in fitting,
serialization and prediction. Repair “a tiny residual proves Q is orthogonal”:
reconstruction and orthogonality need separate checks. Repair “rank_rtol found
the true rank”: it applied a stated numerical rejection policy.

### Step by step: the mental model in one picture, and the two repairs

**A correction to the text above.** The phrase "in an ordered basis" assumes independent feature columns. In general, coefficients weight an ordered list of columns. Independent columns form a basis of their column space, so their weights are unique. Dependent columns do not form a basis, although the fitted vector is still unique: with both columns `[1,1,1]`, coefficients `[5/3,0]` and `[2/3,1]` both give `[5/3,5/3,5/3]`, as the boundary section computed.

This part restates the mental model as a sequence you can say, then shows in code the first repair of the section: a tiny reconstruction error does not prove that Q is orthogonal.

**Say it aloud.** Explain the model in five steps, and check each against this lesson.

1. "The data give me a target vector y and a table of feature columns A." (Design section.)
2. "The outputs the model can make are the combinations Aθ: a subspace, the column space." (Residual geometry.)
3. "Least squares drops a perpendicular from y to that subspace; the foot is the fitted vector, the perpendicular is the residual." (`Aᵀr=0`.)
4. "The coefficients weight the ordered feature columns to give that foot. Independent columns form a basis and give unique weights; dependent columns allow several coefficient vectors for the same fitted vector." (Boundary section.)
5. "For full column rank, QR finds the same foot using an orthonormal basis and a triangular solve, without forming A transpose A." (QR section.)

**How to think about it.** For each claim you meet, ask which object it is about: the rows (training residual, training R²), the subspace (fitted values), the ordered columns and their weights (coefficients), the algorithm (QR, rank_rtol) or the population (risk). Most errors in reports come from moving a statement from one of these to another without saying so: a training residual reported as an error rate, a coefficient read as an effect, a solver's rejection read as a fact about the data.

**By hand: why both checks are needed.** A factorization claim has two parts: `QR=A` (reconstruction) and `QᵀQ=I` (orthonormality).

1. Take `Q=A` and `R=I` (the 2-by-2 identity). Then `QR=AI=A`: reconstruction error 0.
2. But `QᵀQ=AᵀA=[[3,3],[3,5]]`, not I: the largest entry of `QᵀQ−I` is `5−1=4`.
3. Solving `Rθ=Qᵀy` gives `θ=Aᵀy=[5,6]`, which is wrong (the right answer is `[7/6,1/2]`). The split of the loss needed `QᵀQ=I`.
4. The reverse: swap the two columns of an orthonormal Q. The result is still orthonormal, but its product with the old R is not A.

<!-- run:ML02-19 -->
```python
import numpy as np

A = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
y = np.array([1.0, 2.0, 2.0])

# A fake factorization: Q = A, R = I. The product is A exactly, but Q is not orthonormal.
Q_fake, R_fake = A.copy(), np.eye(2)
print("reconstruction error max|Q R - A| :", np.abs(Q_fake @ R_fake - A).max())
print("orthogonality error max|Q^T Q - I|:", np.abs(Q_fake.T @ Q_fake - np.eye(2)).max())
theta_fake = np.linalg.solve(R_fake, Q_fake.T @ y)
print("R theta = Q^T y gives", theta_fake, " instead of [7/6, 1/2]")

# The reverse failure: an orthonormal Q whose product with R is not A.
Q, R = np.linalg.qr(A)
Q_turned = Q[:, ::-1]                          # columns swapped: still orthonormal
print("swapped columns: orthogonality error below 1e-15:", np.abs(Q_turned.T @ Q_turned - np.eye(2)).max() < 1e-15,
      "  reconstruction error", round(float(np.abs(Q_turned @ R - A).max()), 6))
```

<!-- out:ML02-19 -->
```text
reconstruction error max|Q R - A| : 0.0
orthogonality error max|Q^T Q - I|: 4.0
R theta = Q^T y gives [5. 6.]  instead of [7/6, 1/2]
swapped columns: orthogonality error below 1e-15: True   reconstruction error 2.224745
```

- Line 7: `np.eye(2)` is the 2-by-2 identity.
- Lines 8 and 9: steps 1 and 2: reconstruction perfect, orthogonality error 4.
- Lines 10 and 11: step 3: `[5, 6]`.
- Line 15: `Q[:, ::-1]` takes all rows and the columns in reverse order.
- Lines 16 and 17: step 4: orthonormal to rounding, but the reconstruction is off by more than 2.

The second repair of the section, "rank_rtol found the true rank", was computed in the boundary section (ML02-17): the rule rejected an exactly full-rank design and accepted one with condition number about `4×10⁸`.

**Why a researcher cares.** Every numerical claim in a paper or a log should come with the checks that would catch its failure. For a factorization that means two residuals, not one; for a fit it means `Aᵀr≈0`, residuals summing to zero when there is an intercept, and predictions checked at more than one input. Saying the explanation above before reading a regression result helps you notice which of the five objects a claim is really about.

## Exercises

1. Write shapes for a four-row, one-feature intercept regression, including its residual.
2. Fit x=[0,1,2],y=[0,1,2] by hand and verify Aᵀr=0.
3. Recover the accepted fixture's slope using centered sums, then its intercept.
4. For its exact Q,R above, compute Qᵀy and perform backward substitution.
5. Why can reversing one Q column alone invalidate the factorization? How can that sign change be repaired?
6. Replace x by 2x and derive new coefficients without refitting.
7. Replace x by x+3 and derive the equivalent coefficient vector.
8. For x=[1,1,1], show two different coefficient vectors with the same optimal predictions.
9. Fit the accepted hand targets with no intercept, using only column x. Find the slope and SSE.
10. Swap the accepted intercept and slope when predicting. Calculate all three wrong fitted values.
11. Does Aᵀr=0 prove low future population risk? Does a numerical rank rejection prove exact dependence?
12. Explain why a masked ndarray must not be silently converted while preserving a claim about the original input.

## Worked solutions

1. A(4,2), y(4,), θ(2,), fitted and residual(4,); Q(4,2), R(2,2) for thin tall QR.
2. θ=[0,1], fitted[0,1,2], residual zeros and Aᵀr=[0,0], SSE 0. Distinct x values ensure unique coefficients.
3. xbar 1, ybar 5/3; centered products sum 1, centered x squares 2. Slope 1/2, intercept 5/3−1/2=7/6.
4. First dot product 5/√3; second 1/√2. The second triangular equation gives b=(1/√2)/√2=1/2. First gives a=5/3−1/2=7/6.
5. QR's contribution from that column changes sign unless its R row changes too. Flip both; their two signs cancel in the product. Orthogonality alone would not catch the unrepaired reconstruction error.
6. New slope 1/4, unchanged intercept 7/6; at u=2x, `(1/4)u=(1/2)x`.
7. New intercept 7/6−3/2=−1/3, slope 1/2. Substituting u=x+3 verifies the original predictions.
8. [5/3,0] and [2/3,1] both sum to 5/3. The null-space direction[1,−1] leaves fitted values unchanged; parameters are not identified.
9. Slope=(xᵀy)/(xᵀx)=6/5. Fitted[0,6/5,12/5], residual[1,4/5,−2/5], SSE 1+16/25+4/25=9/5. This is a different family, not the original intercept fit.
10. Wrong coefficients[1/2,7/6] give[1/2,5/3,17/6]. One row happens to agree, showing why a single prediction check is insufficient.
11. No: stationarity concerns the observed objective and feature design. No: numerical policy can conservatively reject an exactly full-rank but unsupported problem; accepted diagnostics are not rank certification.
12. A mask carries meaning about missing/excluded values and subclasses can change arithmetic/indexing. Silently stripping them changes the modeled input. Rejection preserves the explicit base-float64 contract.

## Checkpoint

Derive uniqueness from residual orthogonality, solve the fixture through QR,
state residual/feature order and raw-versus-clipped metrics, and explain a
rank/domain rejection. Inspect the accepted learner package without generating principal
streams. Return to [ML01](ml01_supervised_tasks_risk_and_splits.md) for its
population and evaluation premises before treating any fit as a learning result.
## Thinking like a researcher

### Questions to ask every time

1. Which rows produced this fit, and are the reported residuals, MSE or R² computed on the same rows? (A training number says nothing about new rows.)
2. In what order are the coefficients stored, and is that order written next to the numbers?
3. Is there a column of ones? At an unweighted optimum on the fitting rows, do the residuals add to zero? If not, inspect the design, coefficients, solve and row selection.
4. Was `Aᵀr≈0` checked, relative to the size of A and r?
5. How was the solve done: normal equations, QR, SVD or a library call that does not say? What are the storage dtypes and the internal computation precision?
6. What is the condition number of the design? Would standardizing the columns change it a lot?
7. Are any columns exactly or nearly dependent? If the solver rejected the design, under which rule and threshold?
8. Are the inputs at which predictions are made inside the range of the training inputs?
9. If coefficients are compared or read as effects, are the features in comparable units?

### Where this lives in real systems

- `code/ml/ml1.py` lines 25 to 29 solve the three-point fixture by the normal equations, and lines 30 to 35 by QR, `np.linalg.solve(R, Q.T@y)`; the function `qr_fit` (lines 203 to 211) rejects designs that are not full column rank with `np.linalg.matrix_rank` before the QR solve. Run both routes and you have ML02-06 in four lines.
- The project's [models.py](../projects/01_finite_regression/models.py) lines 76 to 83 build the design `[1,x]`, set `rank_rtol=max(m,n)·eps`, and call the accepted QR solver of [project 06](../../../projects/06_numerical_qr/PROTOCOL.md).
- `code/13_interpretability.py` line 215 defines `linear_probe`, a logistic-regression probe fitted to GPT-2 residual-stream activations. The ordered-design view applies to its affine score. The code fits penalized logistic loss and reports held-out accuracy; this lesson's least-squares stationarity and R² arguments do not directly describe that classifier.
- [The classical-ML chapter, sections 3 and 4](../../../../tutorial/00_classical_ml_foundations.md) derive the normal equations from calculus and solve them by QR; section 6 adds ridge regression, the standard remedy for nearly dependent columns.
- [Tutorial 17.8](../../../../tutorial/17_linear_algebra_deeper.md#178-norms-and-conditioning-practical-notes) computes norms and a condition number for real model weights.

### A small investigation

**Question.** At what condition number do the normal-equation and QR routes with float32 arrays lose coefficient accuracy in this NumPy implementation? Both use float64 internally for QR and solves; the matrix products and returned factors/coefficients use float32.

**Prediction, written before running.** For this nearly consistent family, use the heuristic guides `eps·κ²` for the normal equations and `eps·κ` for QR. "No correct digit" means a relative error near 1. So the normal equations should fail near `κ≈1/√eps₃₂=1/√(1.19×10⁻⁷)≈2.9×10³`, and QR near `κ≈1/eps₃₂≈8.4×10⁶`. I expect both measured breaking points within a factor of 10 of these.

**Method.** The design of ML02-13, `[1, c+t]` with 20 inputs and targets computed from `1+2x` before casting. The reference is the intended coefficient vector `[1,2]`; rounding can change the exact minimizer for the stored inputs. Shift c through 31 values evenly spaced on a log scale from 1 to `10⁵`. Record the first κ at which each method's relative error exceeds 0.5.

<!-- run:ML02-20 -->
```python
import numpy as np

theta_true = np.array([1.0, 2.0])
t = np.linspace(0.0, 1.0, 20)
eps32 = float(np.finfo(np.float32).eps)
print("predicted breaking point 1/sqrt(eps32) =", round(1 / np.sqrt(eps32), 1))
first = {"normal equations": None, "QR": None}
for c in np.geomspace(1.0, 1e5, 31):
    A = np.column_stack([np.ones(20), c + t])
    y = A @ theta_true
    kappa = np.linalg.cond(A)
    A32, y32 = A.astype(np.float32), y.astype(np.float32)
    Q, R = np.linalg.qr(A32)
    estimates = {"normal equations": np.linalg.solve(A32.T @ A32, A32.T @ y32),
                 "QR": np.linalg.solve(R, Q.T @ y32)}
    for name, est in estimates.items():
        err = np.linalg.norm(est.astype(np.float64) - theta_true) / np.linalg.norm(theta_true)
        if first[name] is None and err > 0.5:
            first[name] = (kappa, err)
for name, hit in first.items():
    print(f"{name:17s}:", "never above 0.5" if hit is None else f"error first above 0.5 at cond(A) = {hit[0]:.3e} (error {hit[1]:.2f})")
```

<!-- out:ML02-20 -->
```text
predicted breaking point 1/sqrt(eps32) = 2896.3
normal equations : error first above 0.5 at cond(A) = 1.552e+04 (error 0.69)
QR               : error first above 0.5 at cond(A) = 3.296e+07 (error 2.44)
```

- Line 8: `np.geomspace(1.0, 1e5, 31)` gives 31 numbers from 1 to `10⁵` with a constant ratio between neighbours.
- Lines 13 to 15: both methods use float32 arrays, with float64 inside NumPy's QR and solves, as explained for ML02-13. These measurements concern that mixture of precisions.
- Lines 18 and 19: record only the first crossing of 0.5 for each method.

**Result.** The normal equations first exceed error 0.5 at `κ≈1.55×10⁴`, about 5 times later than the predicted `2.9×10³`. QR first exceeds it at `κ≈3.3×10⁷`, about 4 times later than the predicted `8.4×10⁶`. The prediction holds within the stated factor of 10 for both methods, and the ratio of the two breaking points, about `2×10³`, is close to the predicted `1/√eps₃₂≈2.9×10³`: the ratio agrees roughly with this heuristic on the sampled family, not on every least-squares problem.

**What it means, and what it does not.** Both measured crossings occur later than the heuristic predicts. In [the conditioning picture](../../../figures/ML02_conditioning.png), the normal-equation errors lie below `eps·κ²`, but the gap is not a constant factor of ten. At its last point, `κ≈3.295×10¹⁰`, the float64 guide is about 241082 and the measured error about 1.273: a ratio near 189401. In float32 the ratio is about `9.68×10¹⁰`. This experiment tests one design family and targets generated from a line before rounding. Its measured crossings favor QR here. It does not measure an entirely single-precision QR algorithm or prove square-root-related failure thresholds in general; a nonzero residual can change the sensitivity itself, as ML02-22 shows.

**On another machine.** The two error values in brackets, `0.69` and `2.44`, belong to the machine that recorded them (an x86_64 processor with torch 2.15.0 installed, 2026-12-08). On the same day an aarch64 machine with the same NumPy version printed:

```text
normal equations : error first above 0.5 at cond(A) = 1.552e+04 (error 0.97)
QR               : error first above 0.5 at cond(A) = 3.296e+07 (error 0.61)
```

The breaking points are the same; the errors at them are not. The reason is the one explained after ML02-13: at a crossing the coefficient error is large relative to the reference vector, and the answer reflects the particular rounding perturbations and the problem's sensitivity. Its error is not determined by the method name alone. A second warning belongs here. A breaking point found as "the first grid value where the error exceeds 0.5" is read off a noisy curve. On the recording machine the QR error was 0.25 at the grid value before the crossing (κ ≈ 1.53 × 10⁷) and 0.29 at the one after it (κ ≈ 7.1 × 10⁷): the curve crosses 0.5 and comes back below it. A machine whose rounding falls differently could report the crossing one grid value earlier or later. That would still be within the stated factor of 10 of the prediction, so the result above holds on both machines; but it is why the breaking point is reported as an approximate κ and compared with a prediction only to within a factor of 10. To make such a measurement firmer, a researcher repeats it on several designs (for example several random sets of inputs t) and reports the range of breaking points, not one crossing.

**Study it further.** Rerun with float64 (change both casts to `np.float64`). The normal-equation heuristic predicts a κ scale about `√(eps₃₂/eps₆₄)≈2.3×10⁴` times larger; a crossing may fall outside the current grid. Test that prediction; center the inputs (`x−mean(x)`) and observe that κ stays near 3.295 over this shift range; add noise to y and measure how the error changes. The exact centered inputs are `t_i−1/2`, where `t_i=i/19`. Their squared sum is `Σ(i/19−1/2)²=2470/361−190/19+20/4=35/19`. The centered design has orthogonal columns with squared norms 20 and 35/19, so `κ₂=√(20/(35/19))=√(76/7)≈3.295`. Independence from c is an exact-arithmetic statement: very large floating-point shifts can erase input differences before centering.

### Say it in one minute

"Linear regression puts my observations in a design matrix, one row per observation and one column per coefficient, with a column of ones for the intercept, and looks for the coefficient vector whose outputs are closest to the targets in squared distance. Setting the gradient to zero gives the normal equations, A-transpose-A theta equals A-transpose y, and a Pythagoras argument shows that any solution is a global minimum and that it is unique when the columns are independent. Geometrically the fitted vector is the foot of the perpendicular from y to the column space, so the residual is orthogonal to every column; that is the check I run after every fit. To compute it I do not form A-transpose-A, because that squares the condition number and in float32 can destroy every digit; I factor A as Q times R, with Q orthonormal and R upper triangular, and solve R theta equals Q-transpose y by back-substitution. R squared tells me what fraction of the mean's squared error the fit removes on the fitted rows; with an intercept and nonconstant targets, its optimum cannot decrease when columns are added, but it can stay unchanged and says nothing about new rows. And a solver's rank rejection is a policy with a threshold, not a proof that the columns are dependent."

## More practice, fully worked

### Problem 1 (routine, by hand)

Fit `y=a+bx` to `x=[0,1,2,3]`, `y=[0,1,1,2]` by the normal equations. Give the residuals, SSE and training R².

**Solution.**

1. Sums: `m=4`, `Σx=0+1+2+3=6`, `Σx²=0+1+4+9=14`, `Σy=0+1+1+2=4`, `Σxy=0+1+2+6=9`.
2. Equations: `4a+6b=4` and `6a+14b=9`.
3. Determinant `4·14−6·6=56−36=20`.
4. `b=(4·9−6·4)/20=(36−24)/20=12/20=3/5`.
5. `a=(4−6·3/5)/4=(20/5−18/5)/4=(2/5)/4=1/10`.
6. Fitted `1/10+(3/5)x`: `1/10, 7/10, 13/10, 19/10`.
7. Residuals: `0−1/10=−1/10`, `1−7/10=3/10`, `1−13/10=−3/10`, `2−19/10=1/10`. Sum `0`. x-weighted `0+3/10−6/10+3/10=0`.
8. SSE `(1+9+9+1)/100=20/100=1/5`.
9. `ybar=1`, TSS `1+0+0+1=2`, `R²=1−(1/5)/2=1−1/10=9/10`.

### Problem 2 (by hand, Gram–Schmidt and back-substitution)

Solve Problem 1 again through QR, by hand.

**Solution.**

1. `a₁=[1,1,1,1]`, `r₁₁=√4=2`, `q₁=[1/2,1/2,1/2,1/2]`.
2. `r₁₂=q₁·a₂=(0+1+2+3)/2=3`.
3. `v₂=a₂−3q₁=[0,1,2,3]−[3/2,3/2,3/2,3/2]=[−3/2,−1/2,1/2,3/2]`.
4. `r₂₂=√(9/4+1/4+1/4+9/4)=√(20/4)=√5`, `q₂=v₂/√5`.
5. `q₁·y=(0+1+1+2)/2=2`. `q₂·y=(0·(−3/2)+1·(−1/2)+1·(1/2)+2·(3/2))/√5=(0−1/2+1/2+3)/√5=3/√5`.
6. Back-substitution, last row: `√5·b=3/√5`, so `b=3/5`.
7. First row: `2a+3b=2`, so `2a=2−9/5=1/5` and `a=1/10`. The same as Problem 1.

### Problem 3 (find and repair the error)

A student runs Gram–Schmidt on the fixture and writes: "`r₁₂=a₁·a₂=3`, so `v₂=a₂−3q₁=[0,1,2]−3[1,1,1]/√3=[−√3,1−√3,2−√3]`." Find the error and repair it.

**Solution.** The coefficient of a₂ along the unit vector q₁ is `q₁·a₂`, not `a₁·a₂`. The student used the dot product with the unnormalized column. Check: `q₁·v₂=(−√3+1−√3+2−√3)/√3=(3−3√3)/√3=√3−3≈−1.27`, not 0, so v₂ is not perpendicular to q₁. Repair: either `r₁₂=q₁·a₂=√3` and subtract `√3q₁=[1,1,1]`, or use the unnormalized form `(a₁·a₂)/(a₁·a₁)·a₁=(3/3)[1,1,1]=[1,1,1]`. Both give `v₂=[−1,0,1]`. How to notice: always check `q₁·v₂=0` before normalizing.

### Problem 4 (explain aloud)

A colleague reports "training R² = 0.98 for a least-squares regression probe with 500 activation columns fitted on 520 examples, so the layer encodes the label." Explain in four sentences what is wrong and what to report instead.

**Solution.** "Adding columns cannot decrease optimal training R² for nonconstant targets, and many columns can fit random labels well, though the column count alone guarantees no particular score. ML02-08 reached R² = 1 on five rows with an intercept and x column plus three noise columns; that training fit proves no ability to predict new labels. The claim needs R² on held-out rows that played no part in the fit, next to the same probe fitted on random columns or shuffled labels as a baseline. Check the design's condition number before interpreting its coefficients; many columns alone do not establish ill-conditioning."

### Problem 5 (coding)

Write a function that computes a thin QR by classical Gram–Schmidt for any full-column-rank design, a back-substitution function, and use them on the five-point data. Check the answer three ways.

<!-- run:ML02-21 -->
```python
import numpy as np


def gram_schmidt_qr(A):
    """Thin QR by classical Gram-Schmidt: column j minus its parts along the earlier q's, then normalized."""
    m, n = A.shape
    Q, R = np.zeros((m, n)), np.zeros((n, n))
    for j in range(n):
        v = A[:, j].copy()
        for i in range(j):
            R[i, j] = Q[:, i] @ A[:, j]        # coefficient of column j along q_i
            v = v - R[i, j] * Q[:, i]          # remove that part
        R[j, j] = np.linalg.norm(v)            # what is left has this length
        Q[:, j] = v / R[j, j]
    return Q, R


def back_substitute(R, c):
    n = len(c)
    theta = np.zeros(n)
    for i in range(n - 1, -1, -1):
        theta[i] = (c[i] - R[i, i + 1:] @ theta[i + 1:]) / R[i, i]
    return theta


x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
y = np.array([1.0, 3.0, 2.0, 5.0, 4.0])
A = np.column_stack([np.ones(5), x])
Q, R = gram_schmidt_qr(A)
theta = back_substitute(R, Q.T @ y)
print("R =\n", np.round(R, 6))
print("theta =", np.round(theta, 12), "  hand: [7/5, 4/5]")
print("reconstruction and orthonormality below 1e-14; stationarity below 1e-12: QR = A", np.abs(Q @ R - A).max() < 1e-14, "  Q^T Q = I", np.abs(Q.T @ Q - np.eye(2)).max() < 1e-14,
      "  A^T r = 0", np.abs(A.T @ (y - A @ theta)).max() < 1e-12)
```

<!-- out:ML02-21 -->
```text
R =
 [[2.236068 4.472136]
 [0.       3.162278]]
theta = [1.4 0.8]   hand: [7/5, 4/5]
reconstruction and orthonormality below 1e-14; stationarity below 1e-12: QR = A True   Q^T Q = I True   A^T r = 0 True
```

**Solution notes.** Line 11 is step 3 of the hand Gram–Schmidt for each earlier direction; line 12 removes that part; lines 13 and 14 are steps 8 and 9. For the five points `R=[[√5, 10/√5],[0, √10]]`: `‖a₁‖=√5≈2.236068`, `q₁·a₂=10/√5=2√5≈4.472136`, and `v₂=x−2·[1,1,1,1,1]=[−2,−1,0,1,2]` has length `√10≈3.162278`. The three checks are the three of the mental-model section: reconstruction, orthonormality and the stationarity certificate. For badly conditioned designs, replace line 11's `A[:, j]` by `v` (modified Gram–Schmidt, lesson 067), or use Householder QR.

### Problem 6 (connects to machine learning: a negative population R²)

Under ML01's six-point law, fit a line to the three training rows `(0,2),(1,1),(2,2)`. Compute its population risk and its population R², `1−R(g)/Var(Y)`.

**Solution.**

1. `xbar=1`, `ybar=5/3`. Centered products: `(−1)(2−5/3)+0·(1−5/3)+(1)(2−5/3)=−1/3+0+1/3=0`. So the slope is 0 and the intercept is `5/3`: the line is the constant 5/3.
2. Population risk: noise 1 plus the mass-weighted squared distance from the conditional mean `1+x` (ML01): x=0: `(5/3−1)²=4/9`; x=1: `(5/3−2)²=1/9`; x=2: `(5/3−3)²=16/9`. Average `(4+1+16)/27=21/27=7/9`. Risk `1+7/9=16/9`.
3. `Var(Y)`: Y=1+X+E with X and E independent, so `Var(Y)=Var(X)+Var(E)=2/3+1=5/3=15/9`.
4. Population R² `=1−(16/9)/(15/9)=1−16/15=−1/15`.
5. Meaning: in population risk, this fitted line does worse than predicting the population mean. Its training R² is 0 (it equals the training mean), and its population R² is −1/15. ML02-08 printed the population value, not a held-out sample score.
6. A held-out sample has its own mean and R². For the valid rows `(0,0),(0,2),(1,3)`, the mean is `5/3`, exactly the model's constant. Thus `SSE=TSS=25/9+1/9+16/9=14/3` and held-out `R²=0`. It need not equal −1/15 or be negative. If every held-out target is equal, TSS is zero and this formula is undefined.

### Problem 7 (hard: R² without an intercept)

Prove that training R² can be negative when the design has no column of ones, using the fixture's no-intercept fit.

**Solution.**

1. What is to be shown: there is a least-squares fit without a column of ones whose SSE exceeds TSS.
2. The no-intercept fit of the fixture (ML02-09): slope `6/5`, residuals `[1,4/5,−2/5]`, SSE `1+16/25+4/25=45/25=9/5`.
3. TSS of the fixture: `2/3` (worked example 1 step-by-step, step 6).
4. `R²=1−(9/5)/(2/3)=1−27/10=−17/10`.
5. Why the proof of `0≤R²≤1` fails: step 2 of that proof needed `ybar·1` to be a combination of the columns of A, so that `fitted−ybar·1` is perpendicular to r. Without the column of ones, `ybar·1=[5/3,5/3,5/3]` is not a multiple of `x=[0,1,2]`, and here `r·1=7/5≠0`, so the Pythagoras split of TSS does not hold. Conclude: R² as `1−SSE/TSS` compares with the mean, and a model family that cannot represent the mean can do worse than it even on the training rows.

## Notebook

The companion notebook is [pqML02_linear_regression_with_qr.ipynb](../../../../notebooks/prereq_steps/pqML02_linear_regression_with_qr.ipynb) (source of truth: `pqML02_linear_regression_with_qr.py` in the same folder, in Jupytext percent format). It follows this lesson's order: the design matrix, the normal equations for five points, the gradient and the bowl, the residual geometry, R², Gram–Schmidt and back-substitution, NumPy's QR and its signs, the conditioning experiment in float64 and float32, coordinate changes, and the rank-deficient design. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the data points, the shift that controls the condition number, the precision, and the number of noise columns. The notebook draws this lesson's six figures live from `code/prereq_steps/figures/fML02.py`, redraws the fit with its residuals and the conditioning curve for your own settings, and ends with five "Try it" exercises, each with a worked answer cell that runs. Open it with `.venv/bin/jupyter lab notebooks/prereq_steps/pqML02_linear_regression_with_qr.ipynb` from the repository root.

## Sources

The original layer's source checks are recorded in `runs/prereq_steps_20261208/ML02_sources_checked.md`. The first repair's NumPy and LAPACK source checks are recorded in `runs/prereq_steps_20261208/neon_review/ML02_disposition.md`. The second repair opened NumPy's QR and solve documentation, the NumPy 2.5.4 implementation, and PyTorch's logistic-loss documentation on 2026-12-08; its evidence is in `runs/prereq_steps_20261208/second_pass/ML02_disposition.md`. Other entries retain their earlier source records and are not claimed as rechecked by the second repair.

**Primary sources**

1. G. James, D. Witten, T. Hastie, R. Tibshirani and J. Taylor, *An Introduction to Statistical Learning with Applications in Python* (2023), free PDF from <https://www.statlearning.com/>. Accessed 2026-12-08. Section 3.1.1: "The least squares approach chooses β̂0 and β̂1 to minimize the RSS". Section 3.1.3, equation (3.17): `R2=(TSS−RSS)/TSS=1−RSS/TSS`, with TSS "the total sum of squares"; the R² statistic "always takes on a value between 0 and 1, and is independent of the scale of Y" (a statement about least-squares fits with an intercept on their training data; Problems 6 and 7 show the cases where it fails). Section 3.2.2: "R2 will always increase when more variables are added to the model", because the residual sum of squares decreases "on the training data (though not necessarily the testing data)". Used in: the worked example 1 step-by-step part, ML02-08, Problems 4, 6 and 7.
2. NumPy Developers, *NumPy v2.5 Manual*, `numpy.linalg.qr`, <https://numpy.org/doc/2.5/reference/generated/numpy.linalg.qr.html>. Accessed 2026-12-08. "Compute the qr factorization of a matrix"; mode "reduced" returns Q and R "with dimensions (…, M, K), (…, K, N)"; "This is an interface to the LAPACK routines dgeqrf, zgeqrf, dorgqr, and zungqr." Used in: ML02-03, ML02-06, ML02-11, ML02-13.
3. NumPy v2.5 Manual, `numpy.linalg.cond`, <https://numpy.org/doc/2.5/reference/generated/numpy.linalg.cond.html>. Accessed 2026-12-08. "Compute the condition number of a matrix"; for the default `p=None`: "2-norm, computed directly using the SVD". Used in: ML02-12, ML02-13, ML02-15, ML02-20.
4. NumPy v2.5 Manual, `numpy.linalg.lstsq`, <https://numpy.org/doc/2.5/reference/generated/numpy.linalg.lstsq.html>. Accessed 2026-12-08. "Return the least-squares solution to a linear matrix equation"; x "minimizes the Euclidean 2-norm ||b - ax||"; `rcond` is a "Cut-off ratio for small singular values of a" whose default "uses the machine precision times max(M, N)". Used in: ML02-02, ML02-06, ML02-08. Reopened 2026-12-08: "the one with the smallest 2-norm" supports the minimum-norm convention in the rank-boundary explanation.
5. NumPy v2.5 Manual, `numpy.linalg.solve`, <https://numpy.org/doc/2.5/reference/generated/numpy.linalg.solve.html>. Accessed 2026-12-08. "Solve a linear matrix equation, or system of linear scalar equations"; raises `LinAlgError` "If a is singular or not square". Used in: ML02-04, ML02-13, ML02-16.
6. NumPy v2.5 Manual, `numpy.finfo`, <https://numpy.org/doc/2.5/reference/generated/numpy.finfo.html>. Accessed 2026-12-08. `eps`: "The difference between 1.0 and the next smallest representable float larger than 1.0", with "eps = 2**-52, approximately 2.22e-16" for 64-bit floats. Used in: ML02-03, ML02-13, ML02-17, ML02-18, ML02-20.
7. "Gram–Schmidt process", Wikipedia, <https://en.wikipedia.org/wiki/Gram%E2%80%93Schmidt_process>. Accessed 2026-12-08. The projection of v onto u "is the orthogonal projection of 𝐯 onto the line spanned by 𝐮"; "the (classical) Gram–Schmidt process is numerically unstable", because "the vectors 𝐮k are often not quite orthogonal, due to rounding errors". Used in: the QR step-by-step part and Problem 5.
8. "QR decomposition", Wikipedia, <https://en.wikipedia.org/wiki/QR_decomposition>. Accessed 2026-12-08. "a decomposition of a matrix A into a product A = QR of an orthonormal matrix Q and an upper triangular matrix R"; "If A is invertible, then the factorization is unique if we require the diagonal elements of R to be positive"; "QR decomposition is often used to solve the linear least squares (LLS) problem". Used in: the sign discussion of ML02-11.
9. "Numerical methods for linear least squares", Wikipedia, <https://en.wikipedia.org/wiki/Numerical_methods_for_linear_least_squares>. Accessed 2026-12-08. Orthogonal decomposition methods "are more numerically stable because they avoid forming the product X^T X". Used in: the QR step-by-step part. (The identity `κ₂(AᵀA)=κ₂(A)²` is proved in this lesson and in lesson 029; this page does not state it.)
10. Python Software Foundation, *The Python Standard Library*, version 3.13, "fractions", <https://docs.python.org/3.13/library/fractions.html>. Accessed 2026-12-08. "The fractions module provides support for rational number arithmetic." Used in: every exact snippet.

11. LAPACK Users' Guide, "Error Bounds for Linear Least Squares Problems", <https://netlib.org/lapack/lug/node82.html>. Opened 2026-12-08. Its example computes `ERRBD = EPSMCH*( 2.0E0/(RCOND*COST) + TANT / RCOND**2 )`, with `SINT = RNORM / BNORM` and `TANT = SINT / COST`. The residual norm therefore contributes to the coefficient error guide, including a term proportional to inverse reciprocal-condition-number squared. Used in: the conditioning explanation and ML02-22. The lesson's counterexample derives this sensitivity directly.

12. NumPy Developers, [NumPy 2.5.4 linear-algebra implementation](https://raw.githubusercontent.com/numpy/numpy/v2.5.4/numpy/linalg/_linalg.py), opened 2026-12-08. `_commonType` says "always double or cdouble"; for these real float32 arrays it selects float64 computation and float32 results. QR converts to the computation type and casts its factors back; `solve` uses a double-precision signature and casts its answer back. The installed source and dtype checks agree. Used in: ML02-13, ML02-20, the conditioning figure and notebook; this is version-specific implementation evidence.
13. PyTorch, [BCEWithLogitsLoss, version 2.15](https://docs.pytorch.org/docs/2.15/generated/torch.nn.BCEWithLogitsLoss.html), opened 2026-12-08. "This loss combines a Sigmoid layer and the BCELoss in one single class." Its unreduced formula supports the binary logistic-loss definition above. The L2 penalty and held-out accuracy are verified separately in the repository's `linear_probe` implementation.

**Secondary sources to expand with**

- [Lesson 027](../../../lessons/03_linear_algebra/027_orthogonality_least_squares_and_qr.md) in this course, which treats the same three-point fixture with projection matrices and an exact residual check.
- [Lesson 029](../../../lessons/03_linear_algebra/029_pca_conditioning_and_numerical_rank.md), sections "Numerical algorithms add their own errors" and "Numerical rank uses an explicit scale threshold", for the condition number, forward and backward error, and numerical rank.
- [Lesson 067](../../../lessons/08_deeper_linear_algebra/067_numerical_orthogonality_householder_qr_and_least_squares.md), for Householder QR, classical against modified Gram–Schmidt, and scaling.
- The *Introduction to Statistical Learning* book above (primary source 1), chapter 3, for regression with several features, interactions and the assessment of a linear model, with labs in Python.

**Unverified**

- No universal error bound or failure threshold is established by these plots. `eps·κ` is a heuristic for QR in the nearly consistent experiments here; the LAPACK source and ML02-22 show why a nonzero residual needs more care.
- That NumPy's `qr` returns negative diagonal entries of R for the fixture is observed in ML02-11 on NumPy 2.5.4; the NumPy documentation makes no promise about signs.
