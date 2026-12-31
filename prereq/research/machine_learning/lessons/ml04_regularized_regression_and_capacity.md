# ML04 Ridge, feature capacity and conditional bias/variance

<!-- steps-layer: 2026-12-08 -->

This lesson now has a step-by-step layer, added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that goes through the same ideas slowly. Every part follows the same pattern: how to say the symbols aloud, the questions to ask yourself, a calculation by hand with every step written out, a short Python program you can run, a picture, a common mistake, and why a researcher cares. Every printed number in these parts comes from running the program shown beside it; each program runs on its own, in an empty folder, using only the Python standard library, NumPy and SymPy. Four examples run through the whole layer. The first is the lesson's own three rows, t=[−1,0,1] with targets y=[1,2,2]. Lesson 027 fits an ordinary line to the same rows, written there as x=[0,1,2]. The second is a two-feature example on which ridge is computed by hand for λ=0, 1 and 10. The third is a pair of almost identical feature columns, where the penalty repairs the conditioning. The fourth is a set of 12 noisy points used to show how capacity and the bias/variance trade-off look in data. The end of the lesson adds a researcher's checklist, an investigation, six fully worked practice problems, a companion notebook and the sources that were checked.

All examples below are declared hand calculations. Derive each result before using the browser companion.
The regularized-regression proposal (not included in public edition)
does not implement or authorize a study. Shrinkage, interpolation or a favorable
validation row does not establish predictive superiority.

## Prerequisites

Read [ML02 QR regression](ml02_linear_regression_with_qr.md)
and [ML03 owned features](ml03_features_and_owned_preprocessing.md).
Review [028 quadratic forms](../../../lessons/03_linear_algebra/028_symmetric_matrices_and_svd.md),
[045 gradients](../../../lessons/05_calculus/045_multivariable_derivatives_and_jacobians.md),
[047 Hessians](../../../lessons/05_calculus/047_hessians_extrema_and_the_spectral_theorem.md)
and [048 convexity](../../../lessons/05_calculus/048_convexity_smoothness_and_gradient_descent.md).
The conditional bias/variance section additionally uses [054 expectation](../../../lessons/06_probability/054_expectation_and_conditional_expectation.md)
and [055 variance/covariance](../../../lessons/06_probability/055_variance_covariance_and_correlation.md).
The [accepted numerical QR protocol](../../../projects/06_numerical_qr/PROTOCOL.md)
defines a numerical solver contract; its rank policy is not a mathematical rank oracle.

## Learning goals

Derive ridge with an explicitly unpenalized intercept. Connect the objective to
augmented least squares, prove uniqueness under precise conditions, and inspect
feature units and the sum-versus-mean penalty convention. Distinguish training
capacity, validation selection and conditional prediction risk. Derive a local
bias/variance tradeoff only under its stated fixed-design sampling assumptions.

## Glossary and spoken notation

| Symbol/term | Read aloud | Meaning |
| --- | --- | --- |
| A=[ones,F] | “design A, intercept then ordered features” | m×(d+1) design matrix |
| θ=(a,w) | “theta is intercept a and feature weights w” | d+1 coefficients |
| D=[0,I_d] | “D ignores the intercept and selects every feature weight” | d×(d+1) penalty map |
| λ | “lambda” | Nonnegative, declared penalty strength |
| Ridge | “squared-weight regularization” | Adds λ‖w‖² to the data objective |
| Capacity | “permitted family of prediction functions” | Not a claim about risk from parameter count alone |
| Bias / variance | “mean error” / “spread of the fitted random quantity” | Requires a specified distribution and conditioning |
| Fixed design | “condition on these input rows” | Training inputs treated as known in the local derivation |

The feature map and column order are part of the family. Two encodings can
represent the same unpenalized functions while imposing different penalties.
The hyperparameter λ is chosen before fitting or on validation, then frozen;
it is not an extra coefficient optimized by looking at test performance.

### Step by step: the glossary, read aloud and built in code

This part turns each glossary row into an object you can print. The aim is that when you meet `‖y−Aθ‖²+λ‖Dθ‖²` later, you can see each symbol as a concrete array with a known shape.

**Say it aloud.**

- `A=[ones,F]`: "A is a column of ones followed by the feature columns F, in their declared order". A has m rows (one per training record) and d+1 columns (the intercept, then d features).
- `θ=(a,w)`: "theta is the intercept a followed by the weight vector w". θ has d+1 entries; the first one multiplies the ones column.
- `D=[0,I_d]`: "D is a zero column followed by the d-by-d identity". It has d rows and d+1 columns. Read `Dθ` as "theta with its first entry removed", that is, w.
- `‖Dθ‖²`: "the squared length of D theta", which is `w₁²+…+w_d²`. The intercept does not appear.
- `λ‖Dθ‖²`: "lambda times the squared length of the weights": the price paid for large weights.
- λ: "lambda", a number chosen before fitting, never a coefficient fitted on the same data.
- Do not read "capacity" as "the number of parameters". The glossary defines it as the set of prediction functions the model is allowed to produce. Two models with the same parameter count can allow different sets of functions: for example, one with features [t, t²] and one with features [t, 2t].

**How to think about it.**

1. What is fixed and what is chosen? The feature map, the column order, D, and λ are fixed by the procedure. θ is the only thing the fit chooses.
2. What shape is each object? Ask this before any formula. `Aθ` needs A with d+1 columns and θ with d+1 entries; `Dθ` needs D with d+1 columns and returns d entries.
3. What does D do, in words? It selects the coordinates that pay a price. A zero in its first column means "the intercept is free".
4. Why does the column order matter? The penalty `λΣw_j²` treats every column the same. If you swap two columns, w is still identified, but if you rescale one column (change its units) the same function needs a different weight and therefore pays a different price. The lesson's units section proves this.
5. Why "fixed design"? In the bias/variance part, the training inputs t_i are held fixed and only the noise is redrawn. Saying "fixed design" aloud reminds you which quantity is random.
6. Smallest example: three rows, two features, below.

**By hand, every step.** Take `F=[[−1,2],[0,−1],[1,−1]]` (m=3 rows, d=2 features), θ=(5, 3, −2), targets y=[1,2,2] and λ=1.

1. Build A by putting a 1 in front of each row of F: `A=[[1,−1,2],[1,0,−1],[1,1,−1]]`. Shape 3×3 (m×(d+1)).
2. Build D: d=2 rows, d+1=3 columns, first column zero, then the 2×2 identity: `D=[[0,1,0],[0,0,1]]`.
3. `Dθ`: first row `0·5+1·3+0·(−2)=3`; second row `0·5+0·3+1·(−2)=−2`. So `Dθ=(3,−2)=w`. The intercept 5 is gone.
4. `‖Dθ‖²=3²+(−2)²=9+4=13`.
5. `Aθ`, row by row: `5−3+2·(−2)=−2`; `5+0+(−1)(−2)=7`; `5+3+(−1)(−2)=10`.
6. Residuals `y−Aθ`: `1−(−2)=3`; `2−7=−5`; `2−10=−8`.
7. SSE: `3²+(−5)²+(−8)²=9+25+64=98`.
8. The objective: `J_sum=SSE+λ‖Dθ‖²=98+1·13=111`.
9. Check of the intercept rule: changing a from 5 to 6 changes every prediction by 1 and therefore changes the SSE, but it leaves `‖Dθ‖²=13` unchanged. The penalty never sees a.

**In Python, line by line.**

<!-- run:ML04-01 -->
```python
# The glossary's objects on a small example: design A, coefficients theta, penalty map D.
# Mirrors the lesson's glossary rows A=[ones,F], theta=(a,w), D=[0,I_d]; no repository file is imported.
from fractions import Fraction as Fr

F = [[Fr(-1), Fr(2)], [Fr(0), Fr(-1)], [Fr(1), Fr(-1)]]       # m = 3 rows, d = 2 ordered features
A = [[Fr(1)] + row for row in F]                              # intercept column first, then the features
d = len(F[0])
D = [[Fr(0)] + [Fr(int(i == j)) for j in range(d)] for i in range(d)]   # d rows, d + 1 columns
theta = [Fr(5), Fr(3), Fr(-2)]                                # (a, w1, w2)

def matvec(M, v):
    return [sum(mij * vj for mij, vj in zip(row, v, strict=True)) for row in M]

print("A =", [[str(x) for x in row] for row in A], " shape", len(A), "x", len(A[0]))
print("D =", [[str(x) for x in row] for row in D], " shape", len(D), "x", len(D[0]))
Dtheta = matvec(D, theta)
print("D theta =", [str(x) for x in Dtheta], "  (the intercept 5 is dropped)")
print("||D theta||^2 =", sum(x * x for x in Dtheta))
lam = Fr(1)
y = [Fr(1), Fr(2), Fr(2)]
r = [yi - fi for yi, fi in zip(y, matvec(A, theta), strict=True)]
print("A theta =", [str(x) for x in matvec(A, theta)], " residuals y - A theta =", [str(x) for x in r])
sse = sum(x * x for x in r)
print("SSE =", sse, "  lambda ||D theta||^2 =", lam * sum(x * x for x in Dtheta), "  J_sum =", sse + lam * sum(x * x for x in Dtheta))
```

<!-- out:ML04-01 -->
```text
A = [['1', '-1', '2'], ['1', '0', '-1'], ['1', '1', '-1']]  shape 3 x 3
D = [['0', '1', '0'], ['0', '0', '1']]  shape 2 x 3
D theta = ['3', '-2']   (the intercept 5 is dropped)
||D theta||^2 = 13
A theta = ['-2', '7', '10']  residuals y - A theta = ['3', '-5', '-8']
SSE = 98   lambda ||D theta||^2 = 13   J_sum = 111
```

- Line 5: F as exact fractions, three rows and two columns.
- Line 6: each row of A is `[1]` followed by the row of F. This is "intercept then ordered features".
- Line 8: row i of D has a 0 in the first place and then a 1 in place i+1. That is `[0, I_d]`.
- Lines 11 and 12: a matrix-vector product written as one dot product per row. `strict=True` makes `zip` raise an error if a row and the vector have different lengths, so a shape mistake cannot pass silently.
- Lines 16 to 18: `D theta = ['3', '-2']` and `||D theta||^2 = 13`, as in steps 3 and 4.
- Lines 21 to 24: the residuals 3, −5, −8, SSE 98 and `J_sum = 111`, as in steps 6 to 8.

**Common mistake.** Writing the penalty as `λ‖θ‖²` "because it is shorter". That is `λ(a²+‖w‖²)`, a different objective: it pulls the intercept toward zero. For the example above, `‖θ‖²=25+13=38`, not 13. The lesson calls this the "wrong-objective control", and practice problem 2 at the end shows what it does to predictions. To catch it, print D (or the penalty matrix) and check that its first column is zero.

**Why a researcher cares.** In neural-network training, the same choice appears as "which parameters get weight decay". `make_optimizer` in `code/lab_gpt/train_gpt.py`, lines 72 to 81, decays tensors with `p.dim() >= 2` unless their name is exactly `embed.weight`. The remaining tensors get `weight_decay: 0.0`. That second group plays the role of the zero first column of D. `build_param_groups` in `code/12_optimization_experiments.py`, lines 506 to 519, uses a different rule: it skips nontrainable parameters, then excludes trainable parameters from decay when `p.dim() < 2` or their name contains `lut` or `norm`. It does not inspect whether a parameter belongs to an embedding layer. A two-dimensional embedding named `embed.weight` therefore receives decay 0.1 from `build_param_groups` at its default setting, but decay 0.0 from `make_optimizer`. Until 2026-12-09 the former's docstring promised to exclude embeddings more broadly than its code does; it now states the rule by name. When you read a training script, inspect its grouping condition before interpreting its λ.

## Define the objective, including the intercept convention

For nonempty m-row data and d ordered features, our convention is SUM SSE:

`J_sum(a,w)=Σ_i(y_i−a−F_i w)²+λΣ_(j=1)^d w_j²`, with λ≥0.

The intercept a is absent from the penalty. In matrix notation,

`J_sum(θ)=‖y−Aθ‖²+λ‖Dθ‖²`, `D=[0,I_d]`.

A different convention is mean loss plus penalty:

`J_mean(θ)=(1/m)‖y−Aθ‖²+λ_mean‖Dθ‖²`.

Multiplying J_mean by m preserves its minimizers; it matches our J_sum when
`λ_sum=m λ_mean`. Reusing the same numeric λ in both conventions changes the
fit. State the convention before comparing a book formula with software.

The component derivative from 045 is

`∂J/∂θ_j=−2Σ_i A_ij(y_i−Σ_k A_ikθ_k)+2λ(DᵀDθ)_j`.

Read ∇J as the ordered vector of these partial derivatives. Stationarity is

`(AᵀA+λDᵀD)θ=Aᵀy`.

For the intercept component the penalty derivative is zero. Penalizing it
would instead fit another objective; it can shrink the overall response level.
We will derive the same equation by algebra so the calculus is a check, not
an unexplained requirement.

### Step by step: the penalty, its gradient and the closed form, on two features for λ = 0, 1 and 10

This part derives ridge by hand: first the penalty, then the gradient, then the closed form `(XᵀX+λI)⁻¹Xᵀy`. It computes the weights for λ=0, 1 and 10 on a two-feature example small enough to do on paper. It then checks the gradient numerically, checks the SUM and MEAN conventions, and shows that weight decay in gradient descent computes the same thing.

**Say it aloud.**

- `J_sum(a,w)=Σ_i(y_i−a−F_iw)²+λΣ_j w_j²`: "J sum equals the sum of squared residuals plus lambda times the sum of squared weights".
- `∂J/∂θ_j`: "the partial derivative of J with respect to theta j": how fast J changes when only θ_j moves.
- `(AᵀA+λDᵀD)θ=Aᵀy`: "A transpose A plus lambda D transpose D, times theta, equals A transpose y". These are the ridge normal equations.
- `(XᵀX+λI)⁻¹Xᵀy_c`: "the inverse of X transpose X plus lambda I, times X transpose y centered". For this model with a free intercept, X contains centered features and y_c is y minus its mean. The intercept in these centered coordinates equals the mean of y. Since `Xᵀones=0`, `Xᵀy_c=Xᵀy`; centering y explicitly is optional for the weight calculation.
- `λ_sum=mλ_mean`: "lambda sum equals m times lambda mean".
- Say "solve the system", not "invert the matrix". The inverse is notation; in code you solve.

**How to think about it.**

1. What does each term want? The SSE wants the predictions close to y. The penalty wants every weight close to zero. λ sets the exchange rate between the two.
2. Where is the minimum? Where every partial derivative is zero, because J is a convex quadratic in θ (lesson 048). The algebraic proof in the next section shows this without calculus.
3. Why does the intercept drop out when the features are centered? Its equation is `Σ_i r_i=0`, where r_i are the residuals. With `Σ_iF_ij=0` for every j, that equation gives a=ȳ, whatever w is.
4. What does λ do to the matrix? It adds λ to each diagonal entry that belongs to a feature. On centered features, adding λI makes the condition number of the feature block nonincreasing and shrinks its fitted directions. This does not guarantee a smaller condition number for the full matrix with its unpenalized intercept.
5. Which convention is in use? Before comparing two λ values, ask whether each is a SUM or a MEAN coefficient. If one is MEAN, multiply it by m to compare.
6. Smallest example: two centered features and three rows, below.

**By hand, every step.** Features `X=[[−1,−1],[0,1],[1,0]]` (each column sums to zero), targets y=[−1,3,4].

1. Mean of y: `(−1+3+4)/3=6/3=2`. So a=2 (step 3 above), and the centered targets are `y_c=y−2=[−3,1,2]`.
2. With a fixed at 2, the remaining objective is `J(w)=‖y_c−Xw‖²+λ‖w‖²`.
3. Gradient of the first term, one coordinate at a time: `∂/∂w_j Σ_i(y_ci−Σ_kX_ikw_k)²=Σ_i 2(y_ci−Σ_kX_ikw_k)(−X_ij)`. In matrix form: `−2Xᵀ(y_c−Xw)`.
4. Gradient of the penalty: `∂/∂w_j λΣ_kw_k²=2λw_j`. In matrix form: `2λw`.
5. Set the sum to zero: `−2Xᵀy_c+2XᵀXw+2λw=0`. Divide by 2 and collect the terms in w: `(XᵀX+λI)w=Xᵀy_c`. Hence `w=(XᵀX+λI)⁻¹Xᵀy_c` whenever the matrix is invertible (for λ>0 it always is; see the next section).
6. `XᵀX`: column 1 with itself `1+0+1=2`; column 1 with column 2 `(−1)(−1)+0·1+1·0=1`; column 2 with itself `1+1+0=2`. So `XᵀX=[[2,1],[1,2]]`.
7. `Xᵀy_c`: column 1 `(−1)(−3)+0·1+1·2=5`; column 2 `(−1)(−3)+1·1+0·2=4`. So `Xᵀy_c=(5,4)`.
8. The 2×2 inverse rule: `[[p,q],[q,s]]⁻¹=(1/(ps−q²))·[[s,−q],[−q,p]]`.
9. λ=0: matrix `[[2,1],[1,2]]`, determinant `4−1=3`. `w₁=(2·5−1·4)/3=6/3=2`, `w₂=(2·4−1·5)/3=3/3=1`.
10. λ=1: matrix `[[3,1],[1,3]]`, determinant `9−1=8`. `w₁=(3·5−4)/8=11/8`, `w₂=(3·4−5)/8=7/8`.
11. λ=10: matrix `[[12,1],[1,12]]`, determinant `144−1=143`. `w₁=(12·5−4)/143=56/143`, `w₂=(12·4−5)/143=43/143`.
12. The weight table:

| λ | w₁ | w₂ | ‖w‖² | SSE |
| --- | --- | --- | --- | --- |
| 0 | 2 | 1 | 5 | 0 |
| 1 | 11/8 = 1.375 | 7/8 = 0.875 | 2.65625 | 0.96875 |
| 10 | 56/143 ≈ 0.391608 | 43/143 ≈ 0.300699 | 0.243777 | 8.401389 |

13. Read the table: as λ grows, ‖w‖² falls (5, 2.66, 0.24) and the SSE rises (0, 0.97, 8.40). At λ=0 the fit is exact because this square design is invertible: `det([[1,−1,−1],[1,0,1],[1,1,0]])=−3`. Substituting `(a,w₁,w₂)=(2,2,1)` gives `(−1,3,4)`. Counting rows and coefficients alone is not enough; repeated columns can prevent an exact fit. The intercept stays 2 for every λ.
14. The SSE at λ=1, checked by hand: predictions of y_c are `−11/8−7/8=−18/8`, `7/8`, `11/8`; residuals `−3+18/8=−6/8`, `1−7/8=1/8`, `2−11/8=5/8`; SSE `(36+1+25)/64=62/64=0.96875`.

**In Python, line by line.**

<!-- run:ML04-02 -->
```python
# Ridge by hand on two centered features, for lambda = 0, 1, 10: w = (X^T X + lambda I)^(-1) X^T y_c.
# Self-contained; the intercept is unpenalized and equals the mean of y because every feature column sums to 0.
from fractions import Fraction as Fr
import numpy as np

X = [[-1, -1], [0, 1], [1, 0]]          # column sums: 0 and 0
y = [-1, 3, 4]                          # mean 2
m = len(y)
ybar = Fr(sum(y), m)
yc = [Fr(v) - ybar for v in y]
G = [[sum(X[i][j] * X[i][k] for i in range(m)) for k in range(2)] for j in range(2)]   # X^T X
c = [sum(X[i][j] * yc[i] for i in range(m)) for j in range(2)]                        # X^T y_c
print("column sums:", [sum(r[j] for r in X) for j in range(2)], " ybar =", ybar, " y_c =", [str(v) for v in yc])
print("X^T X =", G, "  X^T y_c =", [str(v) for v in c])

print(f"{'lambda':>6} {'det':>6} {'w1':>8} {'w2':>8} {'w1 (dec)':>9} {'w2 (dec)':>9} {'||w||^2':>9} {'SSE':>9}")
for lam in (0, 1, 10):
    a11, a12, a22 = G[0][0] + lam, G[0][1], G[1][1] + lam
    det = a11 * a22 - a12 * a12
    w1 = (a22 * c[0] - a12 * c[1]) / det        # 2 x 2 inverse: (1/det) [[a22, -a12], [-a12, a11]]
    w2 = (a11 * c[1] - a12 * c[0]) / det
    sse = sum((yc[i] - w1 * X[i][0] - w2 * X[i][1]) ** 2 for i in range(m))
    print(f"{lam:>6} {str(det):>6} {str(w1):>8} {str(w2):>8} {float(w1):>9.6f} {float(w2):>9.6f} {float(w1*w1+w2*w2):>9.6f} {float(sse):>9.6f}")

Xn, yn = np.array(X, float), np.array(y, float)
for lam in (0, 1, 10):
    w = np.linalg.solve(Xn.T @ Xn + lam * np.eye(2), Xn.T @ (yn - yn.mean()))
    print("numpy, lambda", lam, ":", np.round(w, 6), " intercept", yn.mean())
```

<!-- out:ML04-02 -->
```text
column sums: [0, 0]  ybar = 2  y_c = ['-3', '1', '2']
X^T X = [[2, 1], [1, 2]]   X^T y_c = ['5', '4']
lambda    det       w1       w2  w1 (dec)  w2 (dec)   ||w||^2       SSE
     0      3        2        1  2.000000  1.000000  5.000000  0.000000
     1      8     11/8      7/8  1.375000  0.875000  2.656250  0.968750
    10    143   56/143   43/143  0.391608  0.300699  0.243777  8.401389
numpy, lambda 0 : [2. 1.]  intercept 2.0
numpy, lambda 1 : [1.375 0.875]  intercept 2.0
numpy, lambda 10 : [0.391608 0.300699]  intercept 2.0
```

- Lines 6 to 10: the data, its mean 2 and the centered targets.
- Lines 11 and 12: `XᵀX` and `Xᵀy_c` written as sums, as in steps 6 and 7.
- Lines 18 to 21: the 2×2 inverse rule of step 8 applied to `XᵀX+λI`, in exact fractions.
- Line 22: the SSE on the centered targets. With the intercept equal to ȳ this is the full SSE.
- Lines 25 to 28: the same weights from `np.linalg.solve`, the way you would compute them in practice.

Now check the gradient formula numerically, and the two conventions, on the full design A=[ones, X] with D=[0, I].

<!-- run:ML04-03 -->
```python
# The gradient of J_sum, checked against central finite differences; then SUM versus MEAN conventions.
# Mirrors the lesson's component derivative dJ/dtheta_j = -2 sum_i A_ij (y_i - A_i theta) + 2 lambda (D^T D theta)_j.
import numpy as np

X = np.array([[-1.0, -1.0], [0.0, 1.0], [1.0, 0.0]])
y = np.array([-1.0, 3.0, 4.0])
m = len(y)
A = np.column_stack([np.ones(m), X])
D = np.hstack([np.zeros((2, 1)), np.eye(2)])
lam = 1.0

def J_sum(th):
    r = y - A @ th
    return r @ r + lam * (D @ th) @ (D @ th)

def grad(th):
    return -2 * A.T @ (y - A @ th) + 2 * lam * D.T @ D @ th

th = np.array([0.5, -1.0, 2.0])
h = 1e-6
fd = np.array([(J_sum(th + h * e) - J_sum(th - h * e)) / (2 * h) for e in np.eye(3)])
print("analytic gradient:", np.round(grad(th), 6))
print("finite difference:", np.round(fd, 6))
print("D^T D =\n", D.T @ D)

# Stationarity: solve (A^T A + lambda D^T D) theta = A^T y.
th_star = np.linalg.solve(A.T @ A + lam * D.T @ D, A.T @ y)
print("theta* =", np.round(th_star, 6), "  gradient at theta* =", np.round(grad(th_star), 12) + 0.0)

# SUM versus MEAN: J_mean = SSE/m + lambda_mean ||w||^2 has the same minimizer when lambda_sum = m lambda_mean.
def solve(lam_sum):
    return np.linalg.solve(A.T @ A + lam_sum * D.T @ D, A.T @ y)

lam_mean = lam / m
print("lambda_sum = 1           ->", np.round(solve(1.0), 6))
print("lambda_mean = 1/3 (x m)  ->", np.round(solve(m * lam_mean), 6))
print("lambda_mean = 1 reused   ->", np.round(solve(m * 1.0), 6), " (three times stronger)")
```

<!-- out:ML04-03 -->
```text
analytic gradient: [ -9. -12.   2.]
finite difference: [ -9. -12.   2.]
D^T D =
 [[0. 0. 0.]
 [0. 1. 0.]
 [0. 0. 1.]]
theta* = [2.    1.375 0.875]   gradient at theta* = [0. 0. 0.]
lambda_sum = 1           -> [2.    1.375 0.875]
lambda_mean = 1/3 (x m)  -> [2.    1.375 0.875]
lambda_mean = 1 reused   -> [2.    0.875 0.625]  (three times stronger)
```

- Lines 12 to 17: `J_sum` and its gradient, written as in the lesson's component formula.
- Line 21: a central finite difference, `(J(θ+he_j)−J(θ−he_j))/(2h)`, for each coordinate j. It agrees with the formula: (−9, −12, 2). By hand at θ=(0.5,−1,2): `Aθ=(−0.5,2.5,−0.5)`, residuals `(−0.5,0.5,4.5)`, `Aᵀr=(4.5,5,1)`, `−2Aᵀr=(−9,−10,−2)`, penalty gradient `2λDᵀDθ=(0,−2,4)`, total `(−9,−12,2)`.
- Line 24: `DᵀD` is the identity with its top-left 1 replaced by 0. That zero is the unpenalized intercept.
- Line 28: the solution (2, 1.375, 0.875) of the normal equations, where the gradient is zero.
- Lines 34 to 37: λ_mean=1/3 multiplied by m=3 gives the same answer as λ_sum=1. Reusing the number 1 as a MEAN coefficient means λ_sum=3, a different fit (0.875, 0.625).

**Picture.**

![Left: grey reference contours of the data SSE in the plane of the two weights w1 and w2, centred on the exact fit (2, 1); orange dotted circles of equal weight length; a blue curve of ridge solutions running from (2, 1) at lambda 0 through (1.375, 0.875) at lambda 1 and (0.392, 0.301) at lambda 10 toward the origin. Each orange circle passes through its marked solution; the SSE contours through those solutions are not drawn. Right: the same two weights plotted against lambda on a logarithmic axis, both falling from their lambda-0 values 2 and 1 toward zero.](../../../figures/ML04_ridge_contours.png)

Read the left panel this way: each dotted circle passes through one marked ridge solution. For λ>0, the SSE contour through that solution would be tangent to its circle: stationarity gives `∇SSE=−2λw`, parallel to the circle's normal w. Those particular SSE contours are not drawn. The grey curves show reference levels 0.25, 1, 2.5, 5, 9, 14 and 20; the marked solutions have SSE 0, 31/32 and 171800/20449 (the last is approximately 8.401389 to six decimal places). At λ=0, SSE is minimized at the single point (2,1); its zero-level set is not an ellipse with a tangent. As λ grows, the marked weight length shrinks and the solution follows the blue curve toward zero. The curve bends because the features are correlated (`XᵀX` has off-diagonal entry 1).

**Common mistake.** Using the short formula on raw features while intending to fit a free intercept. Center the feature columns first, or use the full system `(AᵀA+λDᵀD)θ=Aᵀy`. With centered X, `Xᵀ(y−ȳ·ones)=Xᵀy`, so the weights do not require explicit target centering. Here both right sides are `(5,4)`, even though ȳ=2. The raw-feature formula is valid for a deliberately intercept-free model; that is a different model.

**Why a researcher cares.** Plain gradient descent with decay of the old parameters is a step on an L2-penalized objective. For a diagonal zero/one mask M, `θ_new=θ−α[∇L(θ)+κMθ]` is the gradient step for `L(θ)+(κ/2)θᵀMθ`. For linear regression with `L=‖y−Aθ‖²/m`, multiplying the objective by m gives ridge with `λ_sum=mκ/2`. If the steps converge, they reach that ridge solution. A general network loss is not linear squared-error regression and need not have its unique closed-form solution. That decay step is the decoupled rule in `code/12_optimization_experiments.py`, line 224 (`w = w * (1 - lr * weight_decay)`, inside `adam_step` with `decoupled=True`). The coupled L2 rule `g = g + weight_decay * w` is on line 214 of the same file.

<!-- run:ML04-04 -->
```python
# Weight decay is ridge: gradient descent on the MEAN data loss with a decoupled decay step w <- (1 - alpha kappa) w
# reaches the ridge solution with lambda_sum = m kappa / 2. Mirrors the decay rule of code/12_optimization_experiments.py
# (adam_step, decoupled=True: w = w * (1 - lr * weight_decay)) but uses plain gradient descent, where both rules agree.
import numpy as np

X = np.array([[-1.0, -1.0], [0.0, 1.0], [1.0, 0.0]])
y = np.array([-1.0, 3.0, 4.0])
m = len(y)
A = np.column_stack([np.ones(m), X])
mask = np.array([0.0, 1.0, 1.0])          # decay the feature weights, not the intercept

kappa = 2.0 / 3.0                         # weight_decay per unit learning rate
alpha = 0.1                               # learning rate
th = np.zeros(3)
for step in range(2000):
    g = -2 * A.T @ (y - A @ th) / m       # gradient of the mean data loss SSE/m
    th = th * (1 - alpha * kappa * mask)  # decoupled decay of the old weights
    th = th - alpha * g                   # data step
print("after 2000 decayed steps:", np.round(th, 6))

lam_sum = m * kappa / 2
D = np.diag(mask)
ridge = np.linalg.solve(A.T @ A + lam_sum * D, A.T @ y)
print("lambda_sum = m kappa / 2 =", lam_sum, " closed-form ridge:", np.round(ridge, 6))

# The same run with the penalty inside the gradient (coupled L2 on the mean loss with coefficient kappa / 2).
th2 = np.zeros(3)
for step in range(2000):
    g = -2 * A.T @ (y - A @ th2) / m + kappa * mask * th2
    th2 = th2 - alpha * g
print("coupled L2 inside the gradient:", np.round(th2, 6))
# Decay applied after the data step (shrinking the updated vector) has a different fixed point.
th3 = np.zeros(3)
for step in range(2000):
    g = -2 * A.T @ (y - A @ th3) / m
    th3 = (1 - alpha * kappa * mask) * (th3 - alpha * g)
print("decay after the data step:     ", np.round(th3, 6))
```

<!-- out:ML04-04 -->
```text
after 2000 decayed steps: [2.    1.375 0.875]
lambda_sum = m kappa / 2 = 1.0  closed-form ridge: [2.    1.375 0.875]
coupled L2 inside the gradient: [2.    1.375 0.875]
decay after the data step:      [2.       1.346642 0.863884]
```

- Lines 10 to 18: the decay mask excludes the intercept; each step first shrinks the old weights by `1−ακ`, then takes the data step.
- Line 21: why `λ_sum=mκ/2`. At the fixed point, θ does not change, so `ακMθ+αg=0`, that is, `−(2/m)Aᵀ(y−Aθ)+κMθ=0`. Multiplying by m/2 gives `(AᵀA+(mκ/2)M)θ=Aᵀy`, the ridge equations with `λ_sum=3·(2/3)/2=1`.
- Lines 27 to 31: adding `κθ` to the gradient instead gives the same result. For plain gradient descent the two rules are the same update. This is the equivalence stated by Loshchilov and Hutter, and lesson NN10 section 2 derives it.
- Lines 33 to 37: shrinking after the data step stops somewhere else, (1.346642, 0.863884). Its fixed point satisfies `(1−ακ)g+κθ=0` on the decayed coordinates. That is ridge with the effective coefficient `κ/(1−ακ)=5/7`, so `λ_sum=15/14`. The order of operations is part of the definition. Under Adam the coupled and decoupled rules differ even in the correct order; NN10 section 3 and `tutorial/18_optimization_deep_dive.md` §18.3(e) ("AdamW: why L2 regularization is not weight decay under Adam") work through that case.

## Algebraic proof and exact uniqueness condition

Suppose θ* satisfies the displayed stationary equation. For any displacement h,
expand the two squared norms:

`J(θ*+h)−J(θ*)`
`=−2hᵀAᵀ(y−Aθ*)+2λhᵀDᵀDθ*+‖Ah‖²+λ‖Dh‖²`
`=‖Ah‖²+λ‖Dh‖²`.

Thus θ* is a minimizer. For λ>0 it is unique exactly when
`ker(A)∩ker(D)={0}`: a nonzero vector in that intersection leaves the objective
unchanged; if the intersection contains only zero, every nonzero displacement
strictly increases the objective. Equivalently, AᵀA+λDᵀD is positive definite,
so the finite-dimensional square system has a unique solution.

For our particular A=[ones,F] with m≥1 and D=[0,I_d], Dh=0 forces every
nonintercept component of h to zero. Then Ah=h_0·ones, which vanishes only
when h_0=0. The intersection condition therefore holds for λ>0 even if feature
columns repeat or are zero. If some nonintercept coordinates are also unpenalized,
that conclusion no longer follows without checking the intersection condition.

For λ=0 the objective is ordinary least squares and uniqueness requires
ker(A)={0}, that is, independent design columns. Empty data cannot identify
our unpenalized intercept. Mathematical positive definiteness does not promise
a numerically acceptable QR pivot or finite intermediate arithmetic.

### Step by step: the expansion, the uniqueness condition, and the condition number before and after the penalty

This part slows the proof down to one line per step, checks it symbolically, and shows both sides of the uniqueness condition on a design with a repeated column. It then measures what the penalty does to the condition number of a nearly collinear design, the quantity defined in lesson 029, and what that does to fitted weights.

**Say it aloud.**

- `J(θ*+h)−J(θ*)=‖Ah‖²+λ‖Dh‖²`: "moving away from theta star by h raises J by the squared length of A h plus lambda times the squared length of D h".
- `ker(A)`: "the kernel of A", meaning all vectors h with Ah=0. These are the directions that change no prediction.
- `ker(A)∩ker(D)={0}`: "the only vector in both kernels is zero". In words: no nonzero direction is invisible both to the data and to the penalty.
- "Positive definite": `hᵀMh>0` for every nonzero h. For `M=AᵀA+λDᵀD`, `hᵀMh=‖Ah‖²+λ‖Dh‖²`.
- `κ(M)=σ_max/σ_min`: "kappa of M, the largest singular value over the smallest" (lesson 029). For a symmetric positive definite M, the singular values are the eigenvalues.
- Do not say "λ makes the matrix invertible" without the condition. It does so for this D because the intercept is the only unpenalized coordinate and the ones column identifies it. If other coordinates were also unpenalized, it would not follow.

**How to think about it.**

1. What does the proof compare? Any candidate θ*+h against θ*. If every other candidate is at least as bad, θ* is a minimizer.
2. Where do the cross terms go? They are `−2hᵀ(Aᵀ(y−Aθ*)−λDᵀDθ*)`. The bracket is zero exactly because θ* satisfies the normal equations.
3. When is the increase zero? Only when both `Ah=0` and `λDh=0`, which for λ>0 means Dh=0. So the minimizer is unique exactly when no nonzero h has both.
4. How does the penalty help conditioning? Every eigenvalue μ of `XᵀX` becomes `μ+λ`. A tiny eigenvalue (a nearly invisible direction) is lifted by λ; a large one barely changes in relative terms. For the centered feature block the ratio `(μ_max+λ)/(μ_min+λ)` is nonincreasing wherever defined; it is constant when the two extreme eigenvalues are equal. The full matrix can behave differently. For `t=[−1,0,1]`, it is `diag(3,2+λ)`: its condition numbers at λ=0, 1 and 10 are 3/2, 1 and 4. Positive λ still gives a unique mathematical minimizer on nonempty data with this intercept rule.
5. Why do we care about the condition number? Fix a nonsingular system `Mθ=c` with c≠0, and change only its right side by δc. Then `δθ=M⁻¹δc`, so `‖δθ‖₂≤‖M⁻¹‖₂‖δc‖₂`. Also `‖c‖₂=‖Mθ‖₂≤‖M‖₂‖θ‖₂`. Combining these bounds gives `‖δθ‖₂/‖θ‖₂≤κ₂(M)‖δc‖₂/‖c‖₂`. Here `M=AᵀA+λDᵀD` and `c=Aᵀy`. The bound concerns relative changes in c, not in the original targets y. Perturbing the design changes M too and needs a separate bound.
6. Smallest examples: the two-feature design of the previous part for the expansion; three rows with a repeated column for uniqueness; two almost equal columns for conditioning.

The distinction between y and c matters even when κ=1. With `A=[ones,t]`, `t=[−1,0,1]` and λ=1, M is 3I. Set `y=[1−δ,−2,1+δ]` and add `δy=δt`, with δ>0. The coefficients change from `(0,2δ/3)` to `(0,4δ/3)`: their relative change is 1. But `‖δy‖₂/‖y‖₂=δ/√(3+δ²)`, approximately 5.7735×10⁻⁷ at δ=10⁻⁶ (five significant digits). The relative change in c=Aᵀy is 1, so the stated bound holds for c.

**By hand, every step.** Part A, the expansion. Write r*=y−Aθ*.

1. `y−A(θ*+h)=r*−Ah`.
2. `‖r*−Ah‖²=‖r*‖²−2hᵀAᵀr*+‖Ah‖²` (expand `(u−v)ᵀ(u−v)`).
3. `‖D(θ*+h)‖²=‖Dθ*‖²+2hᵀDᵀDθ*+‖Dh‖²`.
4. Add step 2 to λ times step 3, then subtract `J(θ*)=‖r*‖²+λ‖Dθ*‖²`: `−2hᵀAᵀr*+2λhᵀDᵀDθ*+‖Ah‖²+λ‖Dh‖²`.
5. The normal equations say `Aᵀr*=λDᵀDθ*` (move `AᵀAθ*` to the right side of `(AᵀA+λDᵀD)θ*=Aᵀy`). So the two linear terms cancel.
6. What remains is `‖Ah‖²+λ‖Dh‖²≥0`. So θ* is a minimizer.
7. On the two-feature design, `A=[[1,−1,−1],[1,0,1],[1,1,0]]` and λ=1: `Ah=(h₀−h₁−h₂, h₀+h₂, h₀+h₁)`. Squaring and adding gives `3h₀²+2h₁²+2h₂²+2h₁h₂`. Adding `‖Dh‖²=h₁²+h₂²` gives `3h₀²+3h₁²+3h₂²+2h₁h₂`. This is the expression the program prints.

Part B, uniqueness with a repeated column. `A=[ones, x, x]` with x=[−1,0,1], y=[1,2,2].

1. Take `h=(0,1,−1)`. Each row of Ah is `0+x_i−x_i=0`, so `Ah=0`: h is in ker(A).
2. `Dh=(1,−1)≠0`, so h is not in ker(D).
3. At λ=0 the increase along h is `‖Ah‖²=0`. The line θ*+s·h, for every number s, is a line of minimizers. For example, `(5/3, 1/2, 0)` and `(5/3, 1/2+7, −7)=(5/3, 7.5, −7)` both have SSE 1/6.
4. At λ=1 the increase along s·h is `0+1·‖D(s·h)‖²=2s²>0` for s≠0. The minimizer is unique.
5. Which one? By symmetry the two copies must get equal weights w, so the model is a+2wx. Define `S=Σx_i²=1+0+1=2` and `C=Σx_iy_i=−1+0+2=1`. Since x is centered, a=ȳ=5/3. Set b=2w: the penalty is `λ(w²+w²)=(λ/2)b²`. The terms depending on b are `Sb²−2Cb+(λ/2)b²`. Their derivative is `2Sb−2C+λb`. Setting it to zero gives `b=C/(S+λ/2)=1/(2+1/2)=2/5`, so each copy has w=b/2=1/5=0.2.
6. Eigenvalues: `AᵀA=[[3,0,0],[0,2,2],[0,2,2]]` has eigenvalues 3, 4 and 0. Adding `DᵀD` gives `[[3,0,0],[0,3,2],[0,2,3]]` with eigenvalues 3, 5 and 1, all positive.

Part C, conditioning. `x1=[−2,−1,0,1,2]` and `x2=x1+0.01·[1,−1,0,−1,1]`. Both columns sum to zero.

1. `x1·x1=4+1+0+1+4=10`. Write v=[1,−1,0,−1,1]: `x1·v=−2+1+0−1+2=0`, so `x1·x2=10`, and `x2·x2=10+2·0.01·0+0.0001·(v·v)=10+0.0004`.
2. `XᵀX=[[10,10],[10,10.0004]]`. Trace 20.0004, determinant `10·10.0004−100=0.004`.
3. Eigenvalues solve `μ²−20.0004μ+0.004=0`: approximately 20.0002 and 0.0002 (their product must be 0.004 and their sum 20.0004).
4. κ at λ=0: divide the unrounded eigenvalues, giving `κ≈100,002.00003` (five decimal places). Dividing the rounded values in step 3 instead gives `20.0002/0.0002=100,001`; do not treat that as the unrounded ratio.
5. κ at λ=1: `21.0002/1.0002≈21.0`. At λ=10: `30.0002/10.0002≈3.0`.
6. Meaning: along the direction (1,−1)/√2 the data barely vary (eigenvalue 0.0002), so the data cannot tell w₁ from w₂; only their sum is well determined.

**In Python, line by line.**

<!-- run:ML04-05 -->
```python
# The algebraic proof, checked: J(theta* + h) - J(theta*) = ||A h||^2 + lambda ||D h||^2, exactly, for every h.
# Then uniqueness: a repeated feature column breaks lambda = 0 but not lambda > 0. Self-contained.
import sympy as sp
import numpy as np

# Symbolic check on a general 3-row, 2-feature design with symbols for the displacement.
A = sp.Matrix([[1, -1, -1], [1, 0, 1], [1, 1, 0]])
y = sp.Matrix([-1, 3, 4])
D = sp.Matrix([[0, 1, 0], [0, 0, 1]])
lam = sp.Integer(1)
J = lambda th: ((y - A * th).T * (y - A * th))[0] + lam * ((D * th).T * (D * th))[0]
th_star = (A.T * A + lam * D.T * D).solve(A.T * y)
h = sp.Matrix(sp.symbols("h0 h1 h2"))
diff = sp.expand(J(th_star + h) - J(th_star))
target = sp.expand(((A * h).T * (A * h))[0] + lam * ((D * h).T * (D * h))[0])
print("theta* =", list(th_star))
print("J(theta*+h) - J(theta*) =", diff)
print("equals ||Ah||^2 + lambda ||Dh||^2:", sp.simplify(diff - target) == 0)

# A repeated column: F = [x, x]. The null vector h = (0, 1, -1) satisfies A h = 0.
x = np.array([-1.0, 0.0, 1.0])
yy = np.array([1.0, 2.0, 2.0])
A2 = np.column_stack([np.ones(3), x, x])
D2 = np.hstack([np.zeros((2, 1)), np.eye(2)])
hnull = np.array([0.0, 1.0, -1.0])
print("A h for h = (0, 1, -1):", A2 @ hnull, "  D h:", D2 @ hnull)
for lam2 in (0.0, 1.0):
    M = A2.T @ A2 + lam2 * D2.T @ D2
    ev = np.linalg.eigvalsh(M)
    print(f"lambda = {lam2}: eigenvalues of A^T A + lambda D^T D = {np.round(ev, 6) + 0.0}, rank {np.linalg.matrix_rank(M)}")
# At lambda = 0 two different coefficient vectors give the same SSE.
t1 = np.array([5 / 3, 0.5, 0.0])
t2 = t1 + 7 * hnull
for t in (t1, t2):
    r = yy - A2 @ t
    print("theta", np.round(t, 4), " SSE", round(r @ r, 6), " penalty ||w||^2", round(t[1:] @ t[1:], 4))
# At lambda = 1 the solve succeeds and splits the weight equally between the copies.
print("lambda = 1 solution:", np.round(np.linalg.solve(A2.T @ A2 + D2.T @ D2, A2.T @ yy), 6))
```

<!-- out:ML04-05 -->
```text
theta* = [2, 11/8, 7/8]
J(theta*+h) - J(theta*) = 3*h0**2 + 3*h1**2 + 2*h1*h2 + 3*h2**2
equals ||Ah||^2 + lambda ||Dh||^2: True
A h for h = (0, 1, -1): [0. 0. 0.]   D h: [ 1. -1.]
lambda = 0.0: eigenvalues of A^T A + lambda D^T D = [0. 3. 4.], rank 2
lambda = 1.0: eigenvalues of A^T A + lambda D^T D = [1. 3. 5.], rank 3
theta [1.6667 0.5    0.    ]  SSE 0.166667  penalty ||w||^2 0.25
theta [ 1.6667  7.5    -7.    ]  SSE 0.166667  penalty ||w||^2 105.25
lambda = 1 solution: [1.666667 0.2      0.2     ]
```

- Lines 11 to 15: J as a SymPy expression, θ* from the normal equations, and the difference expanded with symbolic h.
- Line 18: the difference minus `‖Ah‖²+λ‖Dh‖²` simplifies to 0 for every h. That is Part A in one line.
- Lines 25 and 26: `Ah=0` and `Dh=(1,−1)` for the repeated column, as in Part B, steps 1 and 2.
- Lines 27 to 30: eigenvalues 0, 3, 4 (rank 2) at λ=0, and 1, 3, 5 (rank 3) at λ=1.
- Lines 32 to 36: two coefficient vectors with the same SSE 1/6, one with penalty 0.25 and one with penalty 105.25. At λ=0 the data cannot choose between them.
- Line 38: at λ=1 the unique solution gives each copy 0.2, as in step 5.

<!-- run:ML04-06 -->
```python
# Condition number before and after the penalty on a nearly collinear design (lessons 029 and ML02 define kappa).
# kappa(X^T X + lambda I) = (s_max^2 + lambda) / (s_min^2 + lambda), where s are the singular values of X.
import numpy as np

x1 = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
x2 = x1 + 0.01 * np.array([1.0, -1.0, 0.0, -1.0, 1.0])    # almost a copy of x1; both columns sum to 0
X = np.column_stack([x1, x2])
G = X.T @ X
ev = np.linalg.eigvalsh(G)
print("X^T X =", np.round(G, 6).tolist())
print("eigenvalues of X^T X:", ev, "  = squared singular values:", np.linalg.svd(X, compute_uv=False) ** 2)
print(f"{'lambda':>8} {'kappa(X^T X + lambda I)':>24} {'(ev_max+lam)/(ev_min+lam)':>27}")
for lam in (0.0, 1e-4, 1e-2, 1.0, 10.0):
    k = np.linalg.cond(G + lam * np.eye(2))
    print(f"{lam:>8g} {k:>24.6g} {(ev.max() + lam) / (ev.min() + lam):>27.6g}")

# What the condition number does to fitted weights: refit under 2000 fresh noise draws (true w = (1, 1)).
rng = np.random.default_rng(0)
W = {0.0: [], 1.0: []}
for _ in range(2000):
    y = x1 + x2 + 0.5 * rng.standard_normal(5)
    yc = y - y.mean()
    for lam in W:
        W[lam].append(np.linalg.solve(G + lam * np.eye(2), X.T @ yc))
for lam, ws in W.items():
    ws = np.array(ws)
    print(f"lambda = {lam}: mean w = {np.round(ws.mean(axis=0), 3)}, std of w1 = {ws[:, 0].std():.3f}, "
          f"std of w1 + w2 = {ws.sum(axis=1).std():.3f}")
```

<!-- out:ML04-06 -->
```text
X^T X = [[10.0, 10.0], [10.0, 10.0004]]
eigenvalues of X^T X: [1.99998e-04 2.00002e+01]   = squared singular values: [2.00002e+01 1.99998e-04]
  lambda  kappa(X^T X + lambda I)   (ev_max+lam)/(ev_min+lam)
       0                   100002                      100002
  0.0001                  66668.1                     66668.1
    0.01                  1961.78                     1961.78
       1                   20.996                      20.996
      10                  2.99996                     2.99996
lambda = 0.0: mean w = [0.637 1.366], std of w1 = 24.960, std of w1 + w2 = 0.159
lambda = 1.0: mean w = [0.954 0.954], std of w1 = 0.076, std of w1 + w2 = 0.151
```

- Lines 5 to 11: the design, its Gram matrix and its eigenvalues, which equal the squared singular values of X.
- Lines 13 to 15: `np.linalg.cond` (by default the 2-norm ratio computed with the SVD) agrees with `(μ_max+λ)/(μ_min+λ)` in every row.
- Lines 18 to 24: 2000 targets drawn from the same law `y=x1+x2+noise`, with ridge fitted at λ=0 and λ=1 each time.
- Lines 25 to 28: at λ=0 the standard deviation of w₁ is 24.96, although the true w₁ is 1; the standard deviation of w₁+w₂ is only 0.159. At λ=1 the standard deviation of w₁ is 0.076, and the mean is 0.954 instead of 1. The penalty buys a large drop in variance for a small bias.

**Picture.**

![Left: the condition number of X-transpose-X plus lambda I against lambda, both on logarithmic axes, flat at about 100,002 for tiny lambda and falling to 21 at lambda 1 and 3 at lambda 10. Right: 2000 refitted weight pairs; at lambda 0 they spread along the line w1 + w2 = 2 from about -60 to 60, at lambda 1 they form a tight cluster near (0.95, 0.95), shown in a zoomed inset.](../../../figures/ML04_condition.png)

**Common mistake.** Reading a large weight in a model with nearly collinear features as "this feature matters a lot". At λ=0 the weights above swing by ±50 from one noise draw to the next, while their sum stays near 2. Only the well-determined combination carries information. How to notice: compute the condition number of `XᵀX` (or of the standardized design) before interpreting weights; if it is in the thousands, look at the eigenvector of the smallest eigenvalue to see which combination is not identified.

**Why a researcher cares.** Lesson 029 shows that forming `XᵀX` squares the condition number of X (`κ₂(AᵀA)=κ₂(A)²`). The next section's augmented system avoids that squaring. The same lift happens in any model trained with an L2 penalty. Adding `(λ/2)‖θ‖²` to a loss adds `λI` to its Hessian on the penalized coordinates, so, when every coordinate is penalized, every curvature eigenvalue μ becomes μ+λ, exactly as in Part C. For gradient descent, the condition number of the Hessian sets how many steps are needed (lesson ML03's investigation measured steps growing like the square of the scale ratio, that is, in proportion to κ). An L2 penalty therefore changes how fast training converges near a minimum, as well as which minimum is found.

## Augmented least squares preserves the same objective

Stack the original design and penalty rows:

`A_aug=[A; √λ D]`, `y_aug=[y; 0_d]`.

Then `‖y_aug−A_augθ‖²=‖y−Aθ‖²+λ‖Dθ‖²` by expanding the stacked rows.
The penalty block's first column is zero, so the intercept remains unpenalized
in the actual matrix passed to a QR solver. Using √λ I_(d+1) instead penalizes
the intercept too and is a labeled wrong-objective control.

At λ>0 and m≥1, A_aug has m+d rows and d+1 columns, so it is tall or square;
the intersection proof gives exact full column rank. At λ=0, appending zero
rows cannot repair missing rank. The accepted QR API still has its base float64,
shape/ownership/masked-array, scale-ratio and heuristic rank_rtol contracts.
It may reject a mathematically unique augmented problem at an unsupported scale.
Record that rejection; do not silently retune the threshold or label it a proof
of true dependence.

### Step by step: stacking the penalty under the data and solving it as ordinary least squares

This part builds the augmented system for the lesson's hand rows, solves it three ways, and shows the wrong-objective control the lesson names. It also shows why a QR solver applied to the augmented matrix is better conditioned than the normal equations.

**Say it aloud.**

- `A_aug=[A; √λD]`: "A augmented: the rows of A, then the rows of root lambda times D, stacked underneath".
- `y_aug=[y; 0_d]`: "y followed by d zeros".
- `‖y_aug−A_augθ‖²=‖y−Aθ‖²+λ‖Dθ‖²`: "the augmented residual length squared is the SSE plus the penalty".
- "Tall": more rows than columns. A_aug has m+d rows and d+1 columns.
- `√λI_(d+1)`: "root lambda times the identity of size d plus one". This is the wrong control because it adds a penalty row for the intercept too.

**How to think about it.**

1. What is an extra row? A pretend observation. The row `[0, √λ]` with target 0 says "the slope times √λ should be close to 0". Its squared residual is `(0−√λb)²=λb²`, which is exactly the penalty.
2. Why does the first entry of the penalty rows have to be zero? Because it multiplies the intercept. A nonzero entry there creates a pretend observation that pulls a toward 0.
3. Why does this help a solver? QR works on A_aug directly. The normal equations instead form `A_augᵀA_aug`, whose condition number is `κ(A_aug)²`. Avoiding this squaring helps numerical accuracy. The sensitivity of the least-squares coefficients to changes in the original targets also depends on the targets' direction relative to the design; κ alone is not a relative-error bound for that perturbation.
4. Does augmentation repair a rank problem at λ=0? No. Appending rows of zeros adds nothing, so a dependent column stays dependent.
5. Smallest example: the lesson's three rows at λ=1, below.

**By hand, every step.** t=[−1,0,1], y=[1,2,2], A=[ones, t], D=[0,1], λ=1.

1. `√λD=[0,1]`. Stack it under A: `A_aug=[[1,−1],[1,0],[1,1],[0,1]]`, `y_aug=[1,2,2,0]`. These are the lesson's rows.
2. `A_augᵀA_aug`: first column with itself `1+1+1+0=3`; first with second `−1+0+1+0=0`; second with itself `1+0+1+1=3`. So `[[3,0],[0,3]]`.
3. `A_augᵀy_aug`: first column `1+2+2+0=5`; second column `−1+0+2+0=1`.
4. Solve: a=5/3, b=1/3. These match the lesson's centered hand ridge.
5. Augmented residuals: `1−(5/3−1/3)=−1/3`; `2−5/3=1/3`; `2−(5/3+1/3)=0`; `0−1·(1/3)=−1/3`.
6. The last residual is `−b`, and its square `1/9` is the penalty `λb²`. The first three squares give SSE `1/9+1/9+0=2/9`. The total is `1/3=J_sum`.
7. The two residual checks from the lesson: `Σr_i=−1/3+1/3+0=0` (the intercept equation) and `Σt_ir_i−λb=(1/3+0+0)−1/3=0` (the slope equation, data plus penalty).
8. The wrong control: stack `√λI₂=[[1,0],[0,1]]` instead, with targets [0,0]. Now `A_badᵀA_bad=[[4,0],[0,3]]` and `A_badᵀy_bad=(5,1)`, so a=5/4 and b=1/3. The intercept has been pulled from 5/3 to 5/4.
9. Conditioning: here `A_augᵀA_aug=3I`, so `κ=1`; all three solvers below print the same coefficients to six decimal places. On the nearly collinear design of the previous part with λ=1e−4, `κ(X_aug)≈258.2016869` (seven decimal places) and `κ(XᵀX+λI)=κ(X_aug)²≈66,668.1` (one decimal place). Square the unrounded condition number: `258²=66,564`, not 66,668.

**In Python, line by line.**

<!-- run:ML04-07 -->
```python
# Augmented least squares: stack sqrt(lambda) D under A and zeros under y, then solve ordinary least squares.
# Mirrors the lesson's A_aug = [A; sqrt(lambda) D], y_aug = [y; 0_d] on its hand rows t = [-1, 0, 1], y = [1, 2, 2].
import numpy as np

t = np.array([-1.0, 0.0, 1.0])
y = np.array([1.0, 2.0, 2.0])
A = np.column_stack([np.ones(3), t])
D = np.array([[0.0, 1.0]])
lam = 1.0

A_aug = np.vstack([A, np.sqrt(lam) * D])
y_aug = np.concatenate([y, [0.0]])
print("A_aug =", A_aug.tolist(), "  y_aug =", y_aug.tolist())

theta_lstsq = np.linalg.lstsq(A_aug, y_aug, rcond=None)[0]
Q, R = np.linalg.qr(A_aug)                              # reduced QR: Q is 4 x 2, R is 2 x 2 upper triangular
theta_qr = np.linalg.solve(R, Q.T @ y_aug)
theta_normal = np.linalg.solve(A.T @ A + lam * D.T @ D, A.T @ y)
print("lstsq:", np.round(theta_lstsq, 6), " QR:", np.round(theta_qr, 6), " normal equations:", np.round(theta_normal, 6))

r_aug = y_aug - A_aug @ theta_qr
print("augmented residuals:", np.round(r_aug, 6), "  last one equals -b:", np.isclose(r_aug[-1], -theta_qr[1]))
print("||r_aug||^2 =", round(r_aug @ r_aug, 6), "  SSE + lambda b^2 =", round(r_aug[:3] @ r_aug[:3] + lam * theta_qr[1] ** 2, 6))
print("sum r =", round(r_aug[:3].sum(), 12) + 0.0, "  sum t r - lambda b =", round(t @ r_aug[:3] - lam * theta_qr[1], 12) + 0.0)

# Wrong-objective control: sqrt(lambda) I_(d+1) also penalizes the intercept.
A_bad = np.vstack([A, np.sqrt(lam) * np.eye(2)])
y_bad = np.concatenate([y, [0.0, 0.0]])
theta_bad = np.linalg.lstsq(A_bad, y_bad, rcond=None)[0]
print("intercept penalized too:", np.round(theta_bad, 6), " (a = 5/4 instead of 5/3)")

# Conditioning: kappa(A_aug)^2 = kappa(A_aug^T A_aug) = kappa(A^T A + lambda D^T D).
print("kappa(A_aug) =", round(np.linalg.cond(A_aug), 6), "  squared:", round(np.linalg.cond(A_aug) ** 2, 6),
      "  kappa(A^T A + lambda D^T D) =", round(np.linalg.cond(A_aug.T @ A_aug), 6))

# The same identity on the nearly collinear design of snippet ML04-06, where it matters.
x1 = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
X = np.column_stack([x1, x1 + 0.01 * np.array([1.0, -1.0, 0.0, -1.0, 1.0])])
lam2 = 1e-4
X_aug = np.vstack([X, np.sqrt(lam2) * np.eye(2)])
print("collinear design, lambda = 1e-4: kappa(X_aug) =", round(np.linalg.cond(X_aug), 3),
      "  kappa(X^T X + lambda I) =", round(np.linalg.cond(X.T @ X + lam2 * np.eye(2)), 1))
```

<!-- out:ML04-07 -->
```text
A_aug = [[1.0, -1.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]   y_aug = [1.0, 2.0, 2.0, 0.0]
lstsq: [1.666667 0.333333]  QR: [1.666667 0.333333]  normal equations: [1.666667 0.333333]
augmented residuals: [-0.333333  0.333333  0.       -0.333333]   last one equals -b: True
||r_aug||^2 = 0.333333   SSE + lambda b^2 = 0.333333
sum r = 0.0   sum t r - lambda b = 0.0
intercept penalized too: [1.25     0.333333]  (a = 5/4 instead of 5/3)
kappa(A_aug) = 1.0   squared: 1.0   kappa(A^T A + lambda D^T D) = 1.0
collinear design, lambda = 1e-4: kappa(X_aug) = 258.202   kappa(X^T X + lambda I) = 66668.1
```

- Lines 11 and 12: the stacked matrix and target, as in step 1.
- Lines 15 to 19: three solvers agree on (5/3, 1/3). Line 16 uses NumPy's reduced QR factorization (Q has orthonormal columns, R is upper triangular); line 17 solves `Rθ=Qᵀy_aug`, the route of lesson 027.
- Lines 21 to 24: the residuals of step 5, the last one equal to −b, and the two checks of step 7.
- Lines 27 to 30: the wrong control gives a=1.25.
- Lines 33 and 34: `κ(A_aug)=1` here (step 9).
- Lines 37 to 42: on the collinear design, 258.202 against 66,668.1. The second number is the square of the first, up to rounding.

**Common mistake.** Building the augmented rows with `np.sqrt(lam) * np.eye(d + 1)` because "ridge adds λI". Snippet ML04-07, lines 27 to 30, shows the symptom: the intercept moves toward zero. If the targets are shifted by a constant (for example a change of units from °C to K), the predictions no longer shift by that constant. How to notice: add 100 to every target and refit. The intercept must rise by exactly 100 and the weights must not change; practice problem 2 does this.

**Why a researcher cares.** Stacking pretend observations is a general trick. Any quadratic penalty `λ‖Pθ‖²` can be passed to a least-squares solver as extra rows `√λP` with zero targets. This lets you reuse a least-squares solver and keeps the intercept rule visible in the matrix; it does not guarantee a well-conditioned augmented problem. The lesson's warning still applies: a QR solver with a rank threshold may reject a problem that is mathematically unique if its columns differ in scale by many orders of magnitude. Record that rejection rather than adjusting the threshold until it passes. ML03's train-owned standardization, applied before the penalty, is the usual way to keep column scales comparable.

## Worked example: centered hand ridge, every objective term

Take raw x=[0,1,2], targets y=[1,2,2], and fixed centered feature t=x−1.
These are algebra rows; they are not the first project's six-point principal law.
Their y mean is 5/3, Σt=0, S=Σt²=2 and C=Σt y=1. For a+b t,
intercept stationarity gives a=ybar=5/3, and slope stationarity gives

`b=C/(S+λ)=1/(2+λ)`.

At λ=0, b=1/2. At λ=1, b=1/3, predictions are [4/3,5/3,2], residuals
y−fit are [−1/3,1/3,0], SSE=2/9, penalty λb²=1/9 and J_sum=1/3.
The raw-x intercept is a−b=4/3; the centered intercept remains 5/3. A mean-loss
implementation with λ_mean=1/3 produces the same coefficients; its objective
value is J_sum/3=1/9.

Inspect the augmented rows at λ=1:

`A_aug=[[1,−1],[1,0],[1,1],[0,1]]`, `y_aug=[1,2,2,0]`.

The last residual is −b; its square contributes the penalty. Its intercept
entry is zero. The normal residual checks are `Σ_i r_i=0` and
`Σ_i t_i r_i−λb=0`, not Σt_i r_i=0 for a nonzero ridge penalty.

Complete the square in b: the data SSE is
`1/6+2(b−1/2)²`. The penalty trades a larger observed SSE for smaller squared
weight. No universal risk benefit follows from that change in objective.

### Step by step: the three hand rows at five values of λ, every term exact

This part repeats the lesson's worked example for λ = 0, 1/2, 1, 2 and 10. Seeing a whole row of numbers per λ shows the trade the penalty makes: as the slope shrinks, the SSE rises and the penalty first rises and then falls. The part also links the λ=0 row to lesson 027, which fits the same three points.

**Say it aloud.**

- `ȳ`: "y bar", the mean of the targets, 5/3 here.
- `S=Σt_i²`: "S, the sum of the squared centered inputs" (2 here). `C=Σt_iy_i`: "C, the cross sum of inputs and targets" (1 here).
- `b=C/(S+λ)`: "b equals C over S plus lambda". The penalty adds λ to the denominator, nothing else.
- `1/6+2(b−1/2)²`: "one sixth plus two times b minus one half, squared". This is the SSE written as a function of b.
- "The raw-x intercept": the intercept when the model is written in x instead of t. Because t=x−1, `a+bt=(a−b)+bx`.

**How to think about it.**

1. Which coordinates are we in? The centered ones, t=x−1. Centering makes `Σt=0`, so the intercept equation gives a=ȳ for every λ.
2. What does λ do to b, in one line? It divides C by a larger number. Since C and S are positive here, b shrinks toward 0 as λ grows, and it never changes sign.
3. Why does the SSE go up? Because b=1/2 is the least-squares slope, and the SSE is a parabola in b with its minimum there. Any other b, including the shrunk one, has a larger SSE.
4. Why does the penalty not always go up? It is `λb²=λ/(2+λ)²`. Its first factor grows while its second shrinks, so it rises and then falls: 0, 2/25, 1/9, 1/8, 5/72.
5. What does the MEAN convention change? The objective's value, by a factor of m. With `λ_mean=λ_sum/m` the coefficients are identical.
6. Smallest example: the lesson's three rows, in the table below.

**By hand, every step.** t=[−1,0,1], y=[1,2,2].

1. `ȳ=(1+2+2)/3=5/3`. `Σt=0`. `S=1+0+1=2`. `C=(−1)(1)+0·2+1·2=1`.
2. λ=0: `b=1/2`. Predictions `5/3−1/2=7/6`, `5/3`, `5/3+1/2=13/6`. Residuals `1−7/6=−1/6`, `1/3`, `2−13/6=−1/6`. SSE `1/36+1/9+1/36=1/6`. In x coordinates the intercept is `5/3−1/2=7/6`: this is lesson 027's line `7/6+x/2`, with the same residuals.
3. λ=1/2: `b=1/(5/2)=2/5`. Predictions `5/3∓2/5`: `19/15`, `5/3`, `31/15`. Residuals `−4/15`, `1/3`, `−1/15`. SSE `16/225+25/225+1/225=42/225=14/75`. Penalty `(1/2)(4/25)=2/25`. J `14/75+6/75=20/75=4/15`.
4. λ=1: `b=1/3`. Predictions `4/3`, `5/3`, `2`. Residuals `−1/3`, `1/3`, `0`. SSE `2/9`. Penalty `1/9`. J `1/3`. The raw intercept is `5/3−1/3=4/3`.
5. λ=2: `b=1/4`. Predictions `17/12`, `5/3`, `23/12`. Residuals `−5/12`, `1/3`, `1/12`. SSE `(25+16+1)/144=42/144=7/24`. Penalty `2/16=1/8`. J `7/24+3/24=10/24=5/12`.
6. λ=10: `b=1/12`. Residuals `−7/12`, `1/3`, `1/4`. SSE `(49+16+9)/144=74/144=37/72`. Penalty `10/144=5/72`. J `42/72=7/12`.
7. The completed square, checked at λ=1: `1/6+2(1/3−1/2)²=1/6+2/36=1/6+1/18=4/18=2/9`. It matches step 4.
8. Where the completed square comes from: `SSE(b)=Σ(y_i−ȳ−bt_i)²=Σ(y_i−ȳ)²−2bC+b²S`. Here `Σ(y_i−ȳ)²=4/9+1/9+1/9=2/3`, so `SSE=2/3−2b+2b²=2(b−1/2)²+2/3−1/2=2(b−1/2)²+1/6`.
9. The two residual checks at λ=1: `Σr=0` and `Σt_ir_i=1/3=λb`. The ordinary least-squares condition `Σt_ir_i=0` fails on purpose; the penalty's gradient takes up the difference.
10. MEAN convention with `λ_mean=1/3`: `b=C/(S+mλ_mean)=1/(2+1)=1/3`, the same slope. `J_mean=SSE/3+λ_mean·b²=(2/9)/3+(1/3)(1/9)=2/27+1/27=1/9=J_sum/3`.

**In Python, line by line.**

<!-- run:ML04-08 -->
```python
# The worked centered hand ridge, every objective term, exactly, for several lambda.
# Mirrors the lesson's rows t = x - 1 = [-1, 0, 1], y = [1, 2, 2] and the formula b = C / (S + lambda).
from fractions import Fraction as Fr

t = [Fr(-1), Fr(0), Fr(1)]
y = [Fr(1), Fr(2), Fr(2)]
m = len(y)
ybar = sum(y) / m
S = sum(v * v for v in t)
C = sum(ti * yi for ti, yi in zip(t, y))
print("ybar =", ybar, " sum t =", sum(t), " S =", S, " C =", C)
print(f"{'lambda':>6} {'b':>5} {'predictions':>18} {'residuals':>16} {'SSE':>6} {'penalty':>7} {'J_sum':>6} {'1/6+2(b-1/2)^2':>15} {'raw a':>6}")
for lam in (Fr(0), Fr(1, 2), Fr(1), Fr(2), Fr(10)):
    a = ybar
    b = C / (S + lam)
    pred = [a + b * ti for ti in t]
    res = [yi - p for yi, p in zip(y, pred)]
    sse = sum(r * r for r in res)
    pen = lam * b * b
    assert sum(res) == 0 and sum(ti * r for ti, r in zip(t, res)) - lam * b == 0
    print(f"{str(lam):>6} {str(b):>5} {str([str(p) for p in pred]):>18} {str([str(r) for r in res]):>16} "
          f"{str(sse):>6} {str(pen):>7} {str(sse + pen):>6} {str(Fr(1, 6) + 2 * (b - Fr(1, 2)) ** 2):>15} {str(a - b):>6}")

# The MEAN convention with lambda_mean = 1/3 gives the same coefficients and an objective three times smaller.
lam_mean = Fr(1, 3)
b_mean = C / (S + m * lam_mean)
sse = sum((yi - ybar - b_mean * ti) ** 2 for ti, yi in zip(t, y))
print("mean convention: b =", b_mean, " J_mean =", sse / m + lam_mean * b_mean ** 2)
```

<!-- out:ML04-08 -->
```text
ybar = 5/3  sum t = 0  S = 2  C = 1
lambda     b        predictions        residuals    SSE penalty  J_sum  1/6+2(b-1/2)^2  raw a
     0   1/2 ['7/6', '5/3', '13/6'] ['-1/6', '1/3', '-1/6']    1/6       0    1/6             1/6    7/6
   1/2   2/5 ['19/15', '5/3', '31/15'] ['-4/15', '1/3', '-1/15']  14/75    2/25   4/15           14/75  19/15
     1   1/3 ['4/3', '5/3', '2'] ['-1/3', '1/3', '0']    2/9     1/9    1/3             2/9    4/3
     2   1/4 ['17/12', '5/3', '23/12'] ['-5/12', '1/3', '1/12']   7/24     1/8   5/12            7/24  17/12
    10  1/12 ['19/12', '5/3', '7/4'] ['-7/12', '1/3', '1/4']  37/72    5/72   7/12           37/72  19/12
mean convention: b = 1/3  J_mean = 1/9
```

- Lines 8 to 11: ȳ, Σt, S and C, as in step 1.
- Lines 13 to 19: for each λ, the slope `C/(S+λ)`, the predictions, residuals, SSE and penalty.
- Line 20: both residual checks are asserted for every λ, so the program would stop if any row broke the normal equations.
- Lines 21 and 22: the table row. The column `1/6+2(b-1/2)^2` equals the SSE column in every row (step 8). The last column is the raw-x intercept a−b.
- Lines 25 to 28: the MEAN convention gives b=1/3 and `J_mean=1/9`, as in step 10.

**Common mistake.** Reporting the penalized objective J as "the training error". At λ=1 the training SSE is 2/9 and the objective is 1/3; they measure different things. NN10, section 1, gives the rule this layer follows: report data loss, penalty and total separately, and compare candidate λ values on data loss only.

**Why a researcher cares.** The completed square shows the trade in this one-feature model. Near λ=0, `λ/(S+λ)` is approximately λ/S, so the slope displacement is proportional to λ to first order. The excess SSE squares that displacement and is therefore proportional to λ² to leading order. This explains the small training-SSE cost of weak ridge here. It does not establish a network's response to AdamW: that optimizer applies a separate decay update, and its training path needs its own analysis.

## Units change a coefficient penalty

Let u=s t with fixed positive unit multiplier s. The same function uses
b_u=b_t/s. Penalizing λ b_u² is the same as penalizing (λ/s²)b_t², so preserving
the original SUM-SSE penalty needs `λ_u=s² λ_t`. With s=2 and λ_t=1, use
λ_u=4: b_u=1/6, giving b_u u=(1/3)t. Keeping λ_u=1 instead gives b_u=2/9,
so the t slope is 4/9 and the predictor differs.

With both t and t², u=s t gives coefficients b_u=b_t/s and c_u=c_t/s².
For λ_t>0, a scalar λ adjustment cannot preserve both equal-weight original
penalty forms unless s=1. With λ_t=0 all coefficient penalties remain zero
under any positive unit scaling. The equivalent penalty is
`λ_t(s² b_u²+s⁴ c_u²)`, a declared nonuniform penalty map. Standardizing a feature
and then forgetting that state is not a neutral implementation detail.

### Step by step: why a change of units changes what the penalty does

This part works the lesson's unit change u=2t by hand, then shows the two-feature case where no single λ can undo the change. That case is the reason ridge is almost always applied to standardized features, with the standardization statistics owned by the training split (lesson ML03).

**Say it aloud.**

- `u=st`: "u equals s times t", the same feature measured in a unit s times smaller (for example centimetres instead of decimetres when s=10).
- `b_u=b_t/s`: "the slope per unit of u is the slope per unit of t divided by s". Both describe the same line.
- `λ_u=s²λ_t`: "lambda in u units equals s squared times lambda in t units".
- `λ_t(s²b_u²+s⁴c_u²)`: "the original penalty, written in the new coordinates": the linear coefficient is weighted by s² and the quadratic one by s⁴.
- "Nonuniform penalty map": a penalty that puts different weights on different coefficients, `Σ_j λ_jw_j²`, instead of one λ for all.

**How to think about it.**

1. What stays the same under a unit change? The prediction function. The line `b_tt` and the line `b_uu` are the same line when `b_u=b_t/s`.
2. What changes? The number that the penalty squares. With s=2, `b_u` is half of `b_t`, so `b_u²` is a quarter of `b_t²`. The same λ therefore charges a quarter of the price for the same function.
3. How to restore the original fit? Multiply λ by s², so that `λ_ub_u²=s²λ_t(b_t/s)²=λ_tb_t²`.
4. Why does one λ not suffice for [t, t²]? Under u=st the linear coefficient scales by 1/s and the quadratic by 1/s². Restoring the first needs `λ·s²`, restoring the second needs `λ·s⁴`. One number cannot be both unless s=1.
5. What does that mean in practice? The units in which you record the features decide which function ridge prefers. Standardizing each feature column with training statistics removes that dependence, because standardized features have no units.
6. Smallest example: the lesson's three rows, below.

**By hand, every step.** t=[−1,0,1], y=[1,2,2], s=2, so u=[−2,0,2].

1. In t units with λ_t=1: `b_t=C/(S+1)=1/3`.
2. In u units: `Σu y=−2+0+4=2` and `Σu²=4+0+4=8`.
3. With `λ_u=s²λ_t=4`: `b_u=2/(8+4)=1/6`. Back in t units the slope is `s·b_u=2/6=1/3`. Same function.
4. With the old number `λ_u=1`: `b_u=2/(8+1)=2/9`. In t units, `s·b_u=4/9`. A larger slope: the same λ was a weaker penalty in u units.
5. Two features, t and the centered square `z=t²−2/3=[1/3,−2/3,1/3]`. They are orthogonal to each other and to the ones column (`Σt=0`, `Σz=0`, `Σtz=−1/3+0+1/3=0`), so each slope solves its own one-feature problem: `b=Σty/(Σt²+λ_b)` and `c=Σzy/(Σz²+λ_c)`.
6. Original units, λ=1 on both: `b=1/3`; `Σzy=1/3−4/3+2/3=−1/3`, `Σz²=1/9+4/9+1/9=2/3`, so `c=(−1/3)/(2/3+1)=−1/5`.
7. New units: the columns become `u=2t` and `4z`. Sums: `Σ(4z)y=−4/3`, `Σ(4z)²=16·2/3=32/3`.
8. One scalar λ=4 (restores b): `b` in t units is 1/3, but `c_u=(−4/3)/(32/3+4)=(−4/3)/(44/3)=−1/11`, so c in t units is `4·(−1/11)=−4/11`, not −1/5.
9. One scalar λ=16 (restores c): `c_u=(−4/3)/(32/3+16)=−1/20`, so c in t units is `−4/20=−1/5`; but `b_u=2/(8+16)=1/12`, so b in t units is 1/6, not 1/3.
10. Penalties `s²=4` on b and `s⁴=16` on c restore both: this is the lesson's declared nonuniform penalty map.

**In Python, line by line.**

<!-- run:ML04-09 -->
```python
# Units change a coefficient penalty: u = s t with s = 2. Mirrors the lesson's section "Units change a coefficient penalty".
from fractions import Fraction as Fr

t = [Fr(-1), Fr(0), Fr(1)]
y = [Fr(1), Fr(2), Fr(2)]
s = Fr(2)
u = [s * v for v in t]

def slope(col, lam):                         # centered column, unpenalized intercept: b = sum(col y) / (sum(col^2) + lam)
    return sum(c * v for c, v in zip(col, y)) / (sum(c * c for c in col) + lam)

b_t = slope(t, Fr(1))
for lam_u in (s * s * 1, Fr(1)):
    b_u = slope(u, lam_u)
    print(f"lambda_u = {lam_u}: b_u = {b_u}, slope per unit of t = s b_u = {s * b_u}, "
          f"same function as lambda_t = 1 (b_t = {b_t})? {s * b_u == b_t}")
print("sum u y =", sum(c * v for c, v in zip(u, y)), " sum u^2 =", sum(c * c for c in u))

# Two features t and t^2: centered z = t^2 - 2/3. Unit change multiplies them by s and s^2.
z = [v * v - Fr(2, 3) for v in t]
def ridge2(c1, c2, lam1, lam2):
    # c1 and c2 are orthogonal to each other and to ones here, so each slope solves its own 1-D problem
    assert sum(a * b for a, b in zip(c1, c2)) == 0
    return slope(c1, lam1), slope(c2, lam2)
b, c = ridge2(t, z, Fr(1), Fr(1))
print("original units, lambda = 1:   b =", b, " c =", c)
bu, cu = ridge2(u, [s * s * v for v in z], Fr(1), Fr(1))
print("u units, same lambda = 1:     b in t units =", s * bu, " c in t units =", s * s * cu)
bu, cu = ridge2(u, [s * s * v for v in z], s ** 2, s ** 4)
print("u units, penalty s^2, s^4:    b in t units =", s * bu, " c in t units =", s * s * cu)
for lam in (Fr(4), Fr(16)):
    bu, cu = ridge2(u, [s * s * v for v in z], lam, lam)
    print(f"u units, one scalar lambda={lam}: b in t units = {s * bu}, c in t units = {s * s * cu}")
```

<!-- out:ML04-09 -->
```text
lambda_u = 4: b_u = 1/6, slope per unit of t = s b_u = 1/3, same function as lambda_t = 1 (b_t = 1/3)? True
lambda_u = 1: b_u = 2/9, slope per unit of t = s b_u = 4/9, same function as lambda_t = 1 (b_t = 1/3)? False
sum u y = 2  sum u^2 = 8
original units, lambda = 1:   b = 1/3  c = -1/5
u units, same lambda = 1:     b in t units = 4/9  c in t units = -16/35
u units, penalty s^2, s^4:    b in t units = 1/3  c in t units = -1/5
u units, one scalar lambda=4: b in t units = 1/3, c in t units = -4/11
u units, one scalar lambda=16: b in t units = 1/6, c in t units = -1/5
```

- Lines 9 and 10: the one-feature ridge slope for a centered column. It is the lesson's `b=C/(S+λ)` with the column as an argument.
- Lines 12 to 16: λ_u=4 reproduces the original function (`True`); λ_u=1 does not (`False`, slope 4/9). These are steps 3 and 4.
- Lines 20 to 24: the two orthogonal columns. Line 23 asserts their orthogonality, since the separate formulas are only valid when it holds.
- Lines 27 to 33: the same λ=1 in new units changes both coefficients; λ_b=4 and λ_c=16 restore both; each single scalar restores only one (steps 8 to 10).

**Common mistake.** Comparing ridge weights or "tuned λ" values across two datasets, or two versions of a pipeline, whose features were recorded in different units or standardized with different statistics. The λ chosen in one is not the λ of the other. How to notice: before reusing a λ, check that the feature transform (its saved means and scales, as in ML03's owned standardizer) is the same object. If it is not, select λ again on validation.

**Why a researcher cares.** NN10 ("Connect objective units to ML04", worked example 2) repeats this calculation for a network's input feature. Inside a network, normalisation layers make the issue harder to see: a weight matrix with no bias, whose output goes straight into a LayerNorm, can be multiplied by any positive number without changing the LayerNorm's output (apart from the small ε inside the square root). Weight decay on that matrix then changes its scale but not the function the two layers compute together. The mathematics is this section's: a penalty on a coefficient is only meaningful once the units of the thing it multiplies are fixed.

## Worked example: feature degree and a deliberately constructed validation control

Use the same three hand rows but ordered features [t,t²]. The objective is

`Σ_i(y_i−a−b t_i−c t_i²)²+λ(b²+c²)`.

Eliminate the intercept using a=ybar−(2/3)c. The t column is orthogonal to
ones and to t². Center t² to z=t²−2/3=[1/3,−2/3,1/3]; then Σz²=2/3 and
Σz y=−1/3. Hence

`b=1/(2+λ)`, `c=(−1/3)/(2/3+λ)`, `a=5/3−(2/3)c`.

At λ=0 this yields a=2,b=1/2,c=−1/2, fitting all three targets exactly.
At λ=1 it gives a=9/5,b=1/3,c=−1/5, SSE=26/225,
penalty=34/225 and objective=4/15. Both feature coefficients are penalized;
the intercept is not.

Declare two validation control rows at t=−2 and t=2 with targets 2/3 and 8/3.
They were deliberately constructed to illustrate an extrapolation failure,
not sampled to estimate model performance. The unregularized hand line predicts
both exactly, giving validation MSE zero. The interpolating quadratic predicts
[−1,1]; both residuals are 5/3, giving validation MSE 25/9. Zero training loss
does not force a favorable validation loss.

### Step by step: the quadratic by hand, the control rows, and choosing λ on a validation split

This part has three pieces. First it redoes the lesson's quadratic and its two constructed control rows exactly, with a picture. Then it chooses λ the way a study should: on a validation split, with the test split touched once afterwards. It draws the weight path against λ on a logarithmic axis. Finally it measures, by simulation, how optimistic a number becomes when λ is chosen on the test split.

**Say it aloud.**

- `Σ_i(y_i−a−bt_i−ct_i²)²+λ(b²+c²)`: "the SSE of the quadratic plus lambda times the sum of b squared and c squared". The intercept a is not in the penalty.
- `z=t²−2/3`: "z, the squared input minus its training mean 2/3". Centering t² makes it orthogonal to the ones column.
- "Validation split": rows set aside to choose settings such as λ or the degree. "Test split": rows set aside to measure the one frozen choice, once.
- "Weight path": the curve of each fitted weight against λ.
- "Selected on validation, reported on test": the only order in which the test number keeps the meaning ML01 gave it, an estimate for a fixed predictor.

**How to think about it.**

1. Why can a=ȳ−(2/3)c? Write the model with the centered column z: `a'+bt+cz`. Then a'=ȳ because t and z both sum to zero. Expanding `cz=ct²−(2/3)c` gives the uncentered intercept `a=ȳ−(2/3)c`.
2. Why are b and c found separately? Because t and z are orthogonal to each other (`Σtz=0`) and to the ones column. The normal equations then split into one equation per coefficient.
3. What do the control rows test? Extrapolation to t=±2, outside the training range [−1,1]. They were constructed to lie on the λ=0 line, so they show a possible failure; they are not a sample of real performance.
4. How is λ chosen honestly? Fix the grid of λ values, the feature transform and a tie rule in advance. Fit on training rows for each λ, compute the validation error, take the smallest, then refit nothing and look at the test rows once.
5. What would change if the test rows were used to choose? The reported number would be the minimum of 25 noisy test errors. A minimum of noisy numbers is lower on average than any one of them, so it is optimistic.
6. Smallest examples: the three rows and two control rows by hand; then 25 training rows with 8 features for selection.

**By hand, every step.** Part A, the quadratic. t=[−1,0,1], y=[1,2,2].

1. `t²=[1,0,1]`, mean 2/3, so `z=[1/3,−2/3,1/3]`. Check: `Σz=0`.
2. `Σz²=1/9+4/9+1/9=6/9=2/3`. `Σzy=1/3−4/3+2/3=−1/3`. `Σtz=−1/3+0+1/3=0`.
3. `b=Σty/(Σt²+λ)=1/(2+λ)` and `c=Σzy/(Σz²+λ)=(−1/3)/(2/3+λ)`.
4. λ=0: b=1/2, `c=(−1/3)/(2/3)=−1/2`, `a=5/3−(2/3)(−1/2)=5/3+1/3=2`. The quadratic `2+t/2−t²/2` gives 1, 2, 2 at t=−1, 0, 1: zero residuals.
5. λ=1: b=1/3, `c=(−1/3)/(5/3)=−1/5`, `a=5/3+2/15=27/15=9/5`.
6. Residuals at λ=1: at t=−1, `1−(9/5−1/3−1/5)=1−19/15=−4/15`; at t=0, `2−9/5=1/5`; at t=1, `2−(9/5+1/3−1/5)=2−29/15=1/15`.
7. SSE `16/225+9/225+1/225=26/225`. Penalty `1/9+1/25=25/225+9/225=34/225`. Objective `60/225=4/15`.
8. Control rows: t=−2 and t=2 with targets 2/3 and 8/3. The λ=0 line `5/3+t/2` gives `5/3−1=2/3` and `5/3+1=8/3`: exact, MSE 0.
9. The λ=0 quadratic gives `2−1−2=−1` at t=−2 and `2+1−2=1` at t=2. Residuals `2/3−(−1)=5/3` and `8/3−1=5/3`. MSE `(25/9+25/9)/2=25/9`.

Part B, choosing λ. A larger example, built so that the answer is not visible by eye: 8 correlated features (correlation `0.6^|i−j|` between features i and j), true weights `(3,−2,1.5,0,0,1,0,−0.5)`, noise standard deviation 2, 25 training rows, 25 validation rows and 1000 test rows.

1. Standardize every feature with the training rows' mean and standard deviation (ML03). Apply the same frozen transform to validation and test.
2. Fix the grid in advance: 25 values from 10⁻³ to 10³, evenly spaced on a log scale. Fix the tie rule: the smaller λ wins.
3. For each λ, fit ridge with an unpenalized intercept on the training rows and record the training and validation MSE.
4. The program's table shows training MSE rising with λ (3.5065 at 10⁻³, 4.9103 at 10, 11.1384 at 10³). Validation MSE first falls (8.5451 to 7.2940) and then rises (13.3575).
5. The smallest validation MSE on the grid is 6.9793, at λ≈5.623. Freeze it.
6. Compute the test MSE once: 6.3387. The noise variance is 4, so no predictor could expect to go below 4 on new rows.

**In Python, line by line.**

<!-- run:ML04-10 -->
```python
# Feature degree and the constructed validation control, exactly. Mirrors the lesson's worked example with [t, t^2].
from fractions import Fraction as Fr

t = [Fr(-1), Fr(0), Fr(1)]
y = [Fr(1), Fr(2), Fr(2)]
ybar = sum(y) / 3
z = [v * v - Fr(2, 3) for v in t]                    # centered t^2
print("z =", [str(v) for v in z], " sum z =", sum(z), " sum z^2 =", sum(v * v for v in z),
      " sum z y =", sum(a * b for a, b in zip(z, y)), " sum t z =", sum(a * b for a, b in zip(t, z)))

def fit(lam):
    b = sum(a * v for a, v in zip(t, y)) / (sum(a * a for a in t) + lam)
    c = sum(a * v for a, v in zip(z, y)) / (sum(a * a for a in z) + lam)
    a = ybar - Fr(2, 3) * c                          # intercept for the uncentered column t^2
    return a, b, c

for lam in (Fr(0), Fr(1)):
    a, b, c = fit(lam)
    res = [yi - a - b * ti - c * ti * ti for ti, yi in zip(t, y)]
    sse = sum(r * r for r in res)
    pen = lam * (b * b + c * c)
    print(f"lambda = {lam}: a = {a}, b = {b}, c = {c}; residuals {[str(r) for r in res]}; "
          f"SSE = {sse}, penalty = {pen}, objective = {sse + pen}")

tv, yv = [Fr(-2), Fr(2)], [Fr(2, 3), Fr(8, 3)]       # the declared validation control rows
line = (ybar, Fr(1, 2))                              # the unregularized hand line in centered t
a, b, c = fit(Fr(0))
for name, f in (("line", lambda q: line[0] + line[1] * q), ("quadratic", lambda q: a + b * q + c * q * q)):
    pred = [f(q) for q in tv]
    mse = sum((yy - p) ** 2 for yy, p in zip(yv, pred)) / 2
    print(f"{name:9s} predicts {[str(p) for p in pred]} at t = -2, 2; validation MSE = {mse}")
```

<!-- out:ML04-10 -->
```text
z = ['1/3', '-2/3', '1/3']  sum z = 0  sum z^2 = 2/3  sum z y = -1/3  sum t z = 0
lambda = 0: a = 2, b = 1/2, c = -1/2; residuals ['0', '0', '0']; SSE = 0, penalty = 0, objective = 0
lambda = 1: a = 9/5, b = 1/3, c = -1/5; residuals ['-4/15', '1/5', '1/15']; SSE = 26/225, penalty = 34/225, objective = 4/15
line      predicts ['2/3', '8/3'] at t = -2, 2; validation MSE = 0
quadratic predicts ['-1', '1'] at t = -2, 2; validation MSE = 25/9
```

- Lines 7 to 9: z and its sums, as in Part A steps 1 and 2.
- Lines 11 to 15: the two separate slope formulas and the uncentered intercept.
- Lines 17 to 23: λ=0 fits exactly; λ=1 gives a=9/5, b=1/3, c=−1/5 with SSE 26/225, penalty 34/225 and objective 4/15.
- Lines 25 to 31: the control rows: line MSE 0, quadratic MSE 25/9.

**Picture.**

![The three training rows as black dots at t = -1, 0, 1; the lambda-0 line, the lambda-0 interpolating quadratic and the lambda-1 quadratic drawn from t = -2.4 to 2.4; two purple squares at (-2, 2/3) and (2, 8/3) lie on the line; orange arrows mark the quadratic's misses of 5/3 at both control rows.](../../../figures/ML04_hand_quadratic.png)

**Build the covariance table first.** `np.arange(d)` lists the feature indices 0 through 7. `np.subtract.outer(indices, indices)` subtracts every second-list entry from every first-list entry, producing an 8×8 table with entry `i−j`. Its top-left 3×3 block is `[[0,−1,−2],[1,0,−1],[2,1,0]]`. `np.abs` turns differences into distances `|i−j|`; `0.6 ** ...` raises 0.6 to each distance. The diagonal entries of C are `0.6⁰=1`, adjacent entries are 0.6, and entries two positions apart are `0.6²=0.36`. Say: "C at row i, column j is zero point six to the absolute difference of i and j."

**The covariance step.** A Cholesky factor L satisfies `LLᵀ=C`. A column r of independent unit-variance normal draws has covariance I, so `Cov(Lr)=LILᵀ=C`. The code stores each draw as a row, hence `rᵀLᵀ`, written `R @ L.T`. Entry by entry, `Cov(X_i,X_j)=Σ_k L_ik L_jk=C_ij`. For two features, `C=[[1,0.6],[0.6,1]]` has `L=[[1,0],[0.6,0.8]]`: the second feature is `0.6r₁+0.8r₂`, with variance `0.36+0.64=1` and covariance 0.6 with r₁.

<!-- run:ML04-11 -->
```python
# Choose lambda on a validation split, then touch the test split once. Features are standardized with
# training statistics only (lesson ML03); the intercept is unpenalized (D = [0, I]). Self-contained, seed 0.
import numpy as np

rng = np.random.default_rng(0)
d = 8
w_true = np.array([3.0, -2.0, 1.5, 0.0, 0.0, 1.0, 0.0, -0.5])
C = 0.6 ** np.abs(np.subtract.outer(np.arange(d), np.arange(d)))      # correlated features
L = np.linalg.cholesky(C)

def draw(n):
    X = rng.standard_normal((n, d)) @ L.T
    return X, 1.0 + X @ w_true + 2.0 * rng.standard_normal(n)

Xtr, ytr = draw(25)
Xva, yva = draw(25)
Xte, yte = draw(1000)
mu, s = Xtr.mean(axis=0), Xtr.std(axis=0)                             # owned by the training split
Ztr, Zva, Zte = (Xtr - mu) / s, (Xva - mu) / s, (Xte - mu) / s

def ridge(Z, y, lam):
    A = np.column_stack([np.ones(len(y)), Z])
    Dm = np.eye(A.shape[1])
    Dm[0, 0] = 0.0
    return np.linalg.solve(A.T @ A + lam * Dm, A.T @ y)

def mse(th, Z, y):
    return float(np.mean((y - th[0] - Z @ th[1:]) ** 2))

grid = np.logspace(-3, 3, 25)
rows = []
for lam in grid:
    th = ridge(Ztr, ytr, lam)
    rows.append((lam, mse(th, Ztr, ytr), mse(th, Zva, yva), np.linalg.norm(th[1:])))
print(f"{'lambda':>9} {'train MSE':>10} {'val MSE':>9} {'||w||':>7}")
for lam, tr, va, nw in rows[::4]:
    print(f"{lam:>9.3g} {tr:>10.4f} {va:>9.4f} {nw:>7.4f}")
best = min(rows, key=lambda r: (r[2], r[0]))          # ties broken toward the smaller lambda, declared in advance
lam_star = best[0]
print(f"selected on validation: lambda = {lam_star:.4g} (validation MSE {best[2]:.4f})")
th = ridge(Ztr, ytr, lam_star)                       # frozen: same training rows, same feature state
print("test MSE, computed once for the frozen choice:", round(mse(th, Zte, yte), 4))
print("weights at lambda = 1e-3:", np.round(ridge(Ztr, ytr, 1e-3)[1:], 2))
print("weights at selected     :", np.round(th[1:], 2))
print("weights at lambda = 1e3 :", np.round(ridge(Ztr, ytr, 1e3)[1:], 2))
```

<!-- out:ML04-11 -->
```text
   lambda  train MSE   val MSE   ||w||
    0.001     3.5065    8.5451  3.9145
     0.01     3.5065    8.5294  3.9099
      0.1     3.5073    8.3825  3.8654
        1     3.5607    7.5401  3.5135
       10     4.9103    7.2940  2.0541
      100     9.0869   11.1061  0.5083
    1e+03    11.1384   13.3575  0.0659
selected on validation: lambda = 5.623 (validation MSE 6.9793)
test MSE, computed once for the frozen choice: 6.3387
weights at lambda = 1e-3: [ 1.79 -1.56  2.27 -0.75  0.2   1.09 -1.66  0.01]
weights at selected     : [ 1.29 -0.74  1.55 -0.29 -0.08  0.84 -0.97 -0.31]
weights at lambda = 1e3 : [ 0.04  0.01  0.04  0.    0.01  0.02 -0.02 -0.01]
```

- Lines 11 to 17: the data law; rows are drawn in a fixed order from one seeded generator, so the run is repeatable.
- Lines 18 and 19: the feature statistics come from the training rows only and are applied to all three splits.
- Lines 21 to 25: ridge with `Dm[0, 0] = 0`, the unpenalized intercept.
- Lines 30 to 37: the grid and the table (every fourth row is printed).
- Line 38: the selection rule: smallest validation MSE, ties to the smaller λ. Both parts were written before looking at any result.
- Lines 41 and 42: the frozen choice is evaluated on the test rows once.
- Lines 43 to 45: weights at three λ values. They shrink toward zero, but not all at the same rate. Weight 5 changes sign (0.2 at λ=10⁻³, −0.08 at the selected λ), and weight 8 grows in size (0.01 to −0.31), so "each weight moves steadily toward zero" is false. Practice problem 6 proves the true statement: the length ‖w‖ always falls as λ grows.

**Picture.**

![Left: the eight standardized-feature weights against lambda on a logarithmic axis from 0.001 to 1000, all going to zero at large lambda, four of them crossing zero on the way: w2, w4, w5 and w8; w5 crosses twice; a dashed vertical line marks the chosen lambda 5.62. Right: training MSE rising steadily with lambda and validation MSE dipping to its lowest value near lambda 5.6 before rising; the 25 grid values compared are marked.](../../../figures/ML04_lambda_path.png)

**Common mistake.** Choosing λ (or the degree) by the test score and then reporting that same test score. Snippet ML04-12 repeats the whole experiment 1000 times and compares the reported test MSE with the selected model's MSE on 2000 fresh rows.

<!-- run:ML04-12 -->
```python
# The mistake: choosing lambda by the test score and reporting that same score. Repeated 1000 times, the reported
# number is compared with the selected model's error on 2000 fresh rows. Same data law as ML04-11; seed 1.
import numpy as np

rng = np.random.default_rng(1)
d = 8
w_true = np.array([3.0, -2.0, 1.5, 0.0, 0.0, 1.0, 0.0, -0.5])
L = np.linalg.cholesky(0.6 ** np.abs(np.subtract.outer(np.arange(d), np.arange(d))))
grid = np.logspace(-3, 3, 25)

def draw(n):
    X = rng.standard_normal((n, d)) @ L.T
    return X, 1.0 + X @ w_true + 2.0 * rng.standard_normal(n)

def path(Z, y):
    A = np.column_stack([np.ones(len(y)), Z])
    Dm = np.eye(d + 1)
    Dm[0, 0] = 0.0
    return [np.linalg.solve(A.T @ A + lam * Dm, A.T @ y) for lam in grid]

def mse(th, Z, y):
    return float(np.mean((y - th[0] - Z @ th[1:]) ** 2))

gap = {"select on validation, report test": [], "select on test, report test": []}
for _ in range(1000):
    Xtr, ytr = draw(25)
    Xva, yva = draw(25)
    Xte, yte = draw(25)
    Xnew, ynew = draw(2000)
    mu, s = Xtr.mean(axis=0), Xtr.std(axis=0)
    Z = [(M - mu) / s for M in (Xtr, Xva, Xte, Xnew)]
    thetas = path(Z[0], ytr)
    k_val = int(np.argmin([mse(th, Z[1], yva) for th in thetas]))
    k_test = int(np.argmin([mse(th, Z[2], yte) for th in thetas]))
    for name, k in (("select on validation, report test", k_val), ("select on test, report test", k_test)):
        gap[name].append(mse(thetas[k], Z[2], yte) - mse(thetas[k], Z[3], ynew))
for name, g in gap.items():
    g = np.array(g)
    print(f"{name:34s}: mean(reported - fresh) = {g.mean():+.3f}  (standard error {g.std(ddof=1) / np.sqrt(len(g)):.3f})")
```

<!-- out:ML04-12 -->
```text
select on validation, report test : mean(reported - fresh) = +0.077  (standard error 0.056)
select on test, report test       : mean(reported - fresh) = -0.376  (standard error 0.052)
```

- Lines 33 and 34: two selection rules on the same fitted path: by validation MSE, or by test MSE.
- Line 36: for each rule, the reported test MSE minus the error on fresh rows. A negative mean means the report looks better than the truth.
- The output: selecting on validation gives +0.077 (standard error 0.056), consistent with no bias. Selecting on test gives −0.376 (standard error 0.052): optimistic by about seven standard errors. The size depends on how many candidates were compared and how noisy the test split is; here there were 25 candidates and 25 test rows.

**Why a researcher cares.** Every hyperparameter of a network, including weight decay, learning rate, dropout and the checkpoint chosen by early stopping, is a λ in the sense of this section. `code/03_train_tiny_gpt.py` keeps the best checkpoint by validation loss (line 149, `if vl < best:`, followed by a copy of the model state). That is selection on the validation split, so the validation loss of the kept checkpoint is itself optimistic, and only a separate test split could give an unbiased number. The rule "freeze every choice before the test" is what lets a paper's single test number mean what it says.

## Capacity nesting is a training statement with a precise objective

The constant, affine and quadratic families are nested: setting new coefficients
to zero embeds the smaller family in the larger one. Therefore the minimum
training SSE cannot increase when λ=0, provided the minimization is actually
performed. This set-inclusion proof does not need a probability model.

For λ>0 with a compatible penalty on old coefficients, the minimum penalized
training objective also cannot increase by that embedding argument. It does
not separately order raw training SSE, validation loss or population risk.
More parameters, different units, regularization and numerical rejection each
change the comparison. A rejected solve has no valid minimum to compare.

If degree or λ is selected on validation, then all candidates, feature state,
penalties, solver rules, selected settings and tie rules must be frozen before
the delayed test. Comparing every candidate on test and choosing a winner changes
the selected predictor after test access and invalidates ML01's fixed-predictor
held-out argument. A continuous ridge coefficient family is not finite-class PAC.

### Step by step: capacity as polynomial degree on 12 noisy points, the U shape, and what nesting does and does not order

This part makes the capacity statement concrete. Twelve noisy points are fitted with polynomials of degree 0 to 11. Training error is drawn against degree, and so is error on fresh rows from the same law. The training curve can only fall; the held-out curve falls and then rises, the U shape. The part then shows, in exact arithmetic, the lesson's warning that with a penalty only the penalized objective is ordered by nesting, not the raw SSE.

**Say it aloud.**

- "Nested families": "every function the smaller family can produce, the larger family can produce too". Degree-3 polynomials are degree-5 polynomials whose t⁴ and t⁵ coefficients are zero.
- "Minimum training SSE cannot increase": "the best fit available in a larger family is at least as good, on the training rows, as the best fit available in a smaller one".
- "Held-out MSE": the mean squared error on rows that were not used to fit, drawn from the same law.
- "Noise floor σ²": the error that even the true mean function would make on new rows, because the new targets carry their own noise.
- "Interpolate": pass through every training point exactly. With 12 distinct inputs, degree 11 (12 coefficients) always can.

**How to think about it.**

1. What does the training curve measure? How well each family can match these 12 targets. Nesting guarantees it never goes up as the degree increases.
2. What does the held-out curve measure? How well the fitted function predicts new targets. Nothing guarantees it goes down.
3. Why does it fall at first? Low degrees cannot follow the true curve sin(πt), so they miss systematically (bias). Each added power lets the fit follow the curve better.
4. Why does it rise later? High degrees have enough freedom to follow the noise in these 12 particular targets. On new targets the noise is different, so the extra wiggles become errors (variance). Next section measures both parts.
5. Why average over many datasets? One dataset gives one noisy curve. Averaging over 400 datasets drawn from the same law shows the expected shape. The minimum is a property of this law, this noise level and these 12 inputs, not a universal best degree.
6. What survives with a penalty? Only the statement about the penalized objective J. Adding a feature cannot raise the minimum of J, because setting the new weight to zero is always allowed and adds no penalty. The raw SSE can rise: the larger family may lower J by moving weight to a cheaper feature at some cost in fit.

**By hand, every step.** Part A, the setup.

1. Inputs: 12 points evenly spaced on [−1,1] (`t=−1, −1+2/11, …, 1`), the same for every dataset (fixed design).
2. Targets: `y_i=sin(πt_i)+ε_i` with ε_i drawn independently with mean 0 and standard deviation 0.3, so σ²=0.09.
3. Fresh rows: 401 evenly spaced inputs on [−1,1], with new noise of the same size.
4. For each degree k from 0 to 11, the design has columns `1, t, …, t^k` and the fit is ordinary least squares. The inputs are already on a scale from −1 to 1, so the powers stay between −1 and 1 and the design is usable up to degree 11 (ML03 measured the condition numbers that raw large inputs would give).
5. Nesting by hand, for one step: the degree-k least-squares coefficients, followed by a zero, form a feasible degree-(k+1) coefficient vector with the same predictions and therefore the same SSE. The degree-(k+1) minimum is at most that SSE.

Part B, reading the measured table (means over 400 datasets).

1. Degree 0 (a constant): training 0.5351, held-out 0.5985. Both large: a constant cannot follow sin(πt).
2. Degrees 1 and 2: about 0.32 on both. A line catches the overall rise; the t² term adds almost nothing to the mean signal. An odd function obeys `f(−t)=−f(t)`; an even feature obeys `g(−t)=g(t)`. On symmetric pairs, `g(t)f(t)+g(−t)f(−t)=0`. Both t² and its centered version are even. Thus their inner products with sin(πt) and with the linear feature cancel on this symmetric design. Noise can still give the quadratic a nonzero fitted coefficient.
3. Degree 3: training 0.0676, held-out 0.1232. The cubic term follows the S shape. This is the lowest held-out error.
4. Degrees 4 to 9: training keeps falling (0.0593 down to 0.0152), held-out creeps up (0.1299 to 0.2069).
5. Degrees 10 and 11: training 0.0077 and 0.0000; held-out 0.4184 and 3.2211. The interpolating polynomial swings far from the curve between and beyond the training points, especially near the ends of the interval.
6. Training MSE at degree 3 (0.0676) is below the noise floor 0.09. A training error below σ² is a sign of fitting noise, because even the true function would score about σ² on average.

Part C, a penalty breaks the raw SSE order. t=[−1,0,1], y=[−2,−2,2], λ=1, first with feature t alone, then with an added feature u=[−2,1,2].

1. One feature: ȳ=−2/3, `Σty=2+0+2=4`, `Σt²=2`, so `b=4/(2+1)=4/3`. Residuals: at t=−1, `−2−(−2/3−4/3)=0`; at t=0, `−2+2/3=−4/3`; at t=1, `2−(−2/3+4/3)=4/3`. SSE `32/9≈3.5556`. J `32/9+16/9=16/3≈5.3333`.
2. Two features: `A=[[1,−1,−2],[1,0,1],[1,1,2]]`. `AᵀA+DᵀD=[[3,0,1],[0,3,4],[1,4,10]]` and `Aᵀy=(−2,4,6)`.
3. Solve. Equation 1: `3a+w₂=−2`, so `a=(−2−w₂)/3`. Equation 2: `3w₁+4w₂=4`, so `w₁=(4−4w₂)/3`. Substitute into equation 3, `a+4w₁+10w₂=6`: `(−2−w₂+16−16w₂)/3+10w₂=6`, so `14+13w₂=18` and `w₂=4/13`. Then `w₁=12/13` and `a=−10/13`.
4. Residuals: `−2+30/13=4/13`, `−2+6/13=−20/13`, `2−10/13=16/13`. SSE `(16+400+256)/169=672/169≈3.9763`. Penalty `(144+16)/169=160/169`. J `832/169=64/13≈4.9231`.
5. Compare: J fell from 5.3333 to 4.9231, as nesting promises. The SSE rose from 3.5556 to 3.9763. The larger family used the new feature to cut the penalty (weight on t from 4/3 to 12/13) and accepted a worse fit to do so.
6. At λ=0 both orders hold: the SSE falls from 8/3 to 0.

**In Python, line by line.**

<!-- run:ML04-13 -->
```python
# Capacity: polynomial degree 0..11 on 12 noisy points. Training MSE can only fall (nested families, lambda = 0);
# held-out MSE on fresh rows from the same law falls, then rises: the U shape. Self-contained, seed 0.
import numpy as np

def f(t):
    return np.sin(np.pi * t)                       # the true conditional mean (unknown in practice)

sigma = 0.3                                        # noise standard deviation; sigma^2 = 0.09 is the floor
t = np.linspace(-1.0, 1.0, 12)                     # fixed training inputs, already on a [-1, 1] scale
t_new = np.linspace(-1.0, 1.0, 401)                # fresh inputs inside the same range
rng = np.random.default_rng(0)
reps = 400
train = np.zeros((reps, 12))
held = np.zeros((reps, 12))
for r in range(reps):
    y = f(t) + sigma * rng.standard_normal(12)
    y_new = f(t_new) + sigma * rng.standard_normal(401)
    for deg in range(12):
        P = np.vander(t, deg + 1, increasing=True)            # columns 1, t, ..., t^deg
        c = np.linalg.lstsq(P, y, rcond=None)[0]
        train[r, deg] = np.mean((y - P @ c) ** 2)
        held[r, deg] = np.mean((y_new - np.vander(t_new, deg + 1, increasing=True) @ c) ** 2)

print("first dataset, training MSE never increases:", bool(np.all(np.diff(train[0]) <= 1e-12)))
print(f"{'degree':>6} {'train MSE (mean)':>17} {'held-out MSE (mean)':>20}")
for deg in range(12):
    print(f"{deg:>6} {train[:, deg].mean():>17.4f} {held[:, deg].mean():>20.4f}")
best = int(np.argmin(held.mean(axis=0)))
print("lowest mean held-out MSE at degree", best, "; noise floor sigma^2 =", sigma ** 2)
```

<!-- out:ML04-13 -->
```text
first dataset, training MSE never increases: True
degree  train MSE (mean)  held-out MSE (mean)
     0            0.5351               0.5985
     1            0.3225               0.3210
     2            0.3148               0.3271
     3            0.0676               0.1232
     4            0.0593               0.1299
     5            0.0443               0.1306
     6            0.0375               0.1381
     7            0.0294               0.1501
     8            0.0220               0.1662
     9            0.0152               0.2069
    10            0.0077               0.4184
    11            0.0000               3.2211
lowest mean held-out MSE at degree 3 ; noise floor sigma^2 = 0.09
```

- Lines 5 to 10: the true mean, the noise level and the fixed inputs (Part A, steps 1 to 3).
- Lines 15 to 22: for each of 400 datasets and each degree, a least-squares polynomial fit (line 19 builds the columns 1, t, …, t^k with `np.vander(..., increasing=True)`), its training MSE and its MSE on the 401 fresh rows.
- Line 24: on the first dataset, the training MSE never increases with degree. Nesting, checked.
- Lines 26 to 29: the table of Part B and the degree with the lowest mean held-out error.

**Picture.**

![Left: the 12 noisy training points of the first dataset, the true curve sin(pi t), and fitted polynomials of degree 1 (a straight line), 3 (close to the true curve) and 11 (passing through every point and swinging sharply near both ends). Right: mean training MSE falling steadily with degree to zero at degree 11 (drawn as an arrow below the axis), and mean held-out MSE falling to its lowest value at degree 3 and then rising to above 3 at degree 11, on a logarithmic axis, with the noise floor 0.09 drawn as a dotted line.](../../../figures/ML04_capacity_u.png)

**Moving picture.** [Ridge shrinkage and polynomial capacity](../../../viz/pages/ML04_ridge_shrinkage_and_capacity.html) It fits the lesson’s first 12 noisy points with polynomials of degree 0 to 11 and compares training and validation MSE on the first held-out rows. Ridge shrinks the weight norm, while a fan of 40 refits shows the effect of redrawn training noise. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, degree and logarithmic penalty sliders, ridge and refit switches, 2 questions to answer before you look, and a Python program that prints the same numbers. Derive the centered hand slope 1/(2+λ) before moving the penalty slider.

<!-- run:ML04-14 -->
```python
# Nesting with a penalty: adding a feature can only lower the minimum PENALIZED objective, but the raw training SSE
# can rise. Exact arithmetic on t = [-1, 0, 1], y = [-2, -2, 2], new feature u = [-2, 1, 2], lambda = 1.
import sympy as sp

def ridge(cols, y, lam):
    A = sp.Matrix([[1] + [c[i] for c in cols] for i in range(len(y))])
    Dm = sp.diag(0, *([1] * len(cols)))
    Y = sp.Matrix(y)
    th = (A.T * A + lam * Dm).solve(A.T * Y)
    r = Y - A * th
    sse = (r.T * r)[0]
    pen = lam * sum(v ** 2 for v in th[1:])
    return list(th), sp.nsimplify(sse), sp.nsimplify(sse + pen)

t, u, y = [-1, 0, 1], [-2, 1, 2], [-2, -2, 2]
for lam in (0, 1):
    for name, cols in (("[t]", [t]), ("[t, u]", [t, u])):
        th, sse, J = ridge(cols, y, sp.Integer(lam))
        print(f"lambda = {lam}, features {name:6s}: theta = {[str(v) for v in th]}, SSE = {sse} ({float(sse):.6f}), "
              f"penalized objective = {J} ({float(J):.6f})")
```

<!-- out:ML04-14 -->
```text
lambda = 0, features [t]   : theta = ['-2/3', '2'], SSE = 8/3 (2.666667), penalized objective = 8/3 (2.666667)
lambda = 0, features [t, u]: theta = ['0', '6', '-2'], SSE = 0 (0.000000), penalized objective = 0 (0.000000)
lambda = 1, features [t]   : theta = ['-2/3', '4/3'], SSE = 32/9 (3.555556), penalized objective = 16/3 (5.333333)
lambda = 1, features [t, u]: theta = ['-10/13', '12/13', '4/13'], SSE = 672/169 (3.976331), penalized objective = 64/13 (4.923077)
```

- Lines 5 to 13: an exact ridge solver with an unpenalized intercept; it returns the coefficients, the raw SSE and the penalized objective.
- Line 15: the data of Part C.
- The output: at λ=1, J goes from 16/3 to 64/13 (down) while the SSE goes from 32/9 to 672/169 (up), as in Part C steps 1 to 5.

**Common mistake.** Choosing the degree that gives the lowest training error. By the nesting argument, the largest degree always wins that comparison, so the comparison says nothing about new data. The degree must be chosen on validation rows, or by a criterion fixed in advance, with the same custody rules as λ in the previous part.

**Why a researcher cares.** The U shape is the classical picture, but it is not a law. In the tutorial chapter [Neural Networks Foundations, Part 3, §4](../../../../tutorial/00_nn_foundations_3_generalization_and_generative_models.md#double-descent), held-out error rises near the interpolation threshold (here, degree 11 with 12 points) and then falls again as capacity grows further. That is double descent, and its §2 warns against "turning a familiar curve shape into a law". Two facts from this part carry over: training error alone cannot rank models of different capacity, and the measured curve belongs to one data law, one sample size and one noise level.

## Conditional bias and variance: declare the sampling assumptions first

Fix nonempty training inputs t_i with Σt_i=0 and S=Σt_i²>0. Assume

`Y_i=α+β t_i+ε_i`, `E[ε | fixed design]=0`,
`Cov(ε | fixed design)=σ²I`, with finite second moments.

This is a correctly specified affine conditional mean and equal uncorrelated
noise variance. Gaussian noise is unnecessary for the following second-moment
calculation. Independent noise is stronger than the covariance premise. These
assumptions are not asserted for the earlier arbitrary hand target rows.

Ridge gives `ahat=Ybar=α+εbar` and

`bhat=(βS+Σ_i t_i ε_i)/(S+λ)`.

Thus E[bhat]=βS/(S+λ), slope bias is −βλ/(S+λ), and
`Var(bhat)=σ²S/(S+λ)²`. Also Var(ahat)=σ²/m. Their covariance is

`Cov(εbar,Σ_i t_i ε_i/(S+λ))`
`=σ²Σ_i t_i/[m(S+λ)]=0`.

The zero covariance comes from centered design and the declared covariance
matrix; it is not automatic for arbitrary heteroskedastic/correlated noise.
At fixed query t*, the fitted mean prediction ahat+bhat t* has bias
`−βλ t*/(S+λ)` and variance
`σ²/m+σ²S t*²/(S+λ)²`.

The expected squared error against the true conditional mean is bias²+variance,
by expanding around the mean of that fitted random prediction. Only when adding
a NEW test target `α+βt*+ε*` with mean-zero variance σ² noise independent of all
fitting noise do we add irreducible σ². Fresh independent test noise is required
for that last target-error statement; it was not needed to compute the earlier
conditional moments of the fitted coefficients.

### Step by step: bias and variance, derived and then measured by refitting many times

**A correction to the text above.** The text says fresh independent test noise is required. Independence is sufficient, but zero covariance with the fitted prediction P is enough. For mean-zero ε* with variance σ², expand the square: `E[(P−f*−ε*)²]=E[(P−f*)²]+σ²−2Cov(P,ε*)`. Only the last term must vanish. For example, let training noise ε₁ take `−√(3/2),0,√(3/2)` with equal probabilities, and set `ε*=√2(ε₁²−1)`. Then ε* takes `1/√2,−√2,1/√2`, with mean 0, variance 1 and covariance 0 with ε₁. Keep the other training noises independent of this pair. The ridge prediction is linear in the training noises, so its covariance with ε* is zero despite the dependence.

This part derives the lesson's fixed-design formulas one line at a time. It then checks every formula by refitting ridge on 200,000 resampled training sets, so that "the expectation over training data" becomes an average you can compute. Finally it measures bias and variance for the 12-point polynomials of the previous part, which shows where the U shape comes from.

**Say it aloud.**

- `Y_i=α+βt_i+ε_i`: "Y i equals alpha plus beta t i plus noise epsilon i". Capital Y because it is random: each new training set redraws the ε's.
- `E[ε | fixed design]=0`: "the noise has mean zero, given the inputs".
- `Cov(ε | fixed design)=σ²I`: "the noises are uncorrelated and all have variance sigma squared".
- `bhat`: "b hat", the fitted slope, a random variable because it depends on the random Y's.
- "Bias of bhat": `E[bhat]−β`, "the average fitted slope minus the true slope". "Variance of bhat": `E[(bhat−E[bhat])²]`, "how much the fitted slope moves from one training set to another".
- `bias²+variance`: "the mean squared error of the fitted mean prediction around the true mean".
- Do not say "the model has high variance" without saying what is redrawn. Here only the noise is redrawn; the inputs and λ are fixed.

**How to think about it.**

1. What is random? Only ε. The inputs t_i, λ, the formula for bhat and the query t* are all fixed.
2. Why is bhat easy to analyse? It is a linear function of the Y's: `bhat=Σt_iY_i/(S+λ)`. Means and variances of linear combinations follow from two rules: `E[Σc_iε_i]=0` and `Var(Σc_iε_i)=σ²Σc_i²`, the second using uncorrelated noise with equal variance.
3. Where does the bias come from? From the λ in the denominator. Without it, `E[bhat]=βS/S=β`.
4. Where does the variance reduction come from? The same denominator, squared: `σ²S/(S+λ)²` is smaller than `σ²/S`.
5. Why is the intercept variance untouched? `ahat=Ȳ` does not involve λ, because the intercept is not penalized and the design is centered.
6. How do you measure an expectation over training sets? Draw many training sets from the same law, refit on each, and average. The average of 200,000 refits approximates the expectation closely; differences in the third decimal are simulation noise.

**By hand, every step.** Fixed design with `Σt_i=0` and `S=Σt_i²>0`.

1. Intercept: `ahat=Ȳ=(1/m)Σ(α+βt_i+ε_i)=α+β(Σt_i)/m+ε̄=α+ε̄`.
2. Slope numerator: `Σt_iY_i=αΣt_i+βΣt_i²+Σt_iε_i=0+βS+Σt_iε_i`.
3. So `bhat=(βS+Σt_iε_i)/(S+λ)`.
4. Mean: `E[bhat]=(βS+Σt_iE[ε_i])/(S+λ)=βS/(S+λ)`.
5. Bias: `βS/(S+λ)−β=β(S−S−λ)/(S+λ)=−βλ/(S+λ)`.
6. Variance: `Var(Σt_iε_i)=σ²Σt_i²=σ²S`, so `Var(bhat)=σ²S/(S+λ)²`.
7. `Var(ahat)=Var(ε̄)=σ²·m/m²=σ²/m`.
8. Covariance: `Cov(ε̄, Σt_iε_i)=Σ_iΣ_j(1/m)t_jCov(ε_i,ε_j)=(σ²/m)Σt_j=0`.
9. Prediction at t*: `ahat+bhat·t*`. Its mean is `α+βSt*/(S+λ)`, so its bias is `−βλt*/(S+λ)`.
10. Its variance: `Var(ahat)+t*²Var(bhat)+2t*Cov=σ²/m+σ²St*²/(S+λ)²+0`.
11. The decomposition. Write the fitted prediction as P with mean μ_P and true mean f*. Then `E[(P−f*)²]=E[(P−μ_P)²]+2(μ_P−f*)E[P−μ_P]+(μ_P−f*)²`. The middle term is zero because `E[P−μ_P]=0`. So the error is variance plus bias².
12. A new target `Y*=f*+ε*` with ε* independent of the training noise: `E[(P−Y*)²]=E[(P−f*)²]−2E[(P−f*)ε*]+E[ε*²]`. Independence and `E[ε*]=0` make the middle term zero. So the target error is bias²+variance+σ².
13. Numbers for t=[−1,0,1] (m=3, S=2), β=1, σ²=1, t*=1. λ=0: `E[bhat]=1`, `Var(bhat)=1/2`, prediction variance `1/3+1/2=5/6`. λ=1: `E[bhat]=2/3`, `Var(bhat)=2/9`, bias² `1/9`, variance `1/3+2/9=5/9`, total `2/3`. The target errors are `5/6+1=11/6` and `2/3+1=5/3`.

**In Python, line by line.**

**Many least-squares fits in one call.** In the polynomial part below, `Yp` has shape `(4000,12)`: one dataset per row and one target per training input. For degree k, `P` has shape `(12,k+1)`, with one column per polynomial coefficient. Transposing gives `Yp.T` shape `(12,4000)`. NumPy treats each of its columns as a separate right side: `coef[:,r]` minimizes `‖P @ coef[:,r]−Yp[r]‖²` for dataset r. Thus `coef` has shape `(k+1,4000)`. No coefficient vector is shared across datasets; only P is shared. The query design has shape `(1,k+1)`, so multiplying it by `coef` gives `pred` shape `(1,4000)`, one prediction per fit. For degree 3 these shapes are `(12,4)`, `(12,4000)`, `(4,4000)` and `(1,4000)`. Say: "one design, one target column and one coefficient column per fit."

<!-- run:ML04-15 -->
```python
# Bias and variance by refitting on many resampled training sets (fixed design: the inputs stay, the noise is redrawn).
# Model of the lesson: Y_i = alpha + beta t_i + eps_i, t = [-1, 0, 1], Cov(eps) = sigma^2 I. Seed 0.
import numpy as np

rng = np.random.default_rng(0)
t = np.array([-1.0, 0.0, 1.0])
alpha, beta, sigma = 5 / 3, 1.0, 1.0
m, S = len(t), float(t @ t)
t_star = 1.0
reps = 200_000
eps = sigma * rng.standard_normal((reps, m))          # one row per resampled training set
Y = alpha + beta * t + eps
eps_new = sigma * rng.standard_normal(reps)          # fresh test noise, independent of the training noise
for lam in (0.0, 1.0):
    a_hat = Y.mean(axis=1)
    b_hat = Y @ t / (S + lam)
    pred = a_hat + b_hat * t_star
    truth = alpha + beta * t_star
    print(f"lambda = {lam}:")
    print(f"  E[b_hat]   simulated {b_hat.mean():.4f}  formula beta S/(S+lam) = {beta * S / (S + lam):.4f}")
    print(f"  Var(b_hat) simulated {b_hat.var():.4f}  formula sigma^2 S/(S+lam)^2 = {sigma**2 * S / (S + lam) ** 2:.4f}")
    print(f"  Var(a_hat) simulated {a_hat.var():.4f}  formula sigma^2/m = {sigma**2 / m:.4f};"
          f"  Cov(a_hat, b_hat) simulated {np.cov(a_hat, b_hat)[0, 1]:+.4f}  formula 0")
    bias2, var = (pred.mean() - truth) ** 2, pred.var()
    mse_mean = np.mean((pred - truth) ** 2)
    mse_target = np.mean((pred - (truth + eps_new)) ** 2)
    print(f"  at t* = 1: bias^2 {bias2:.4f}, variance {var:.4f}, sum {bias2 + var:.4f}; "
          f"E(pred - true mean)^2 {mse_mean:.4f}; E(pred - new target)^2 {mse_target:.4f}")

# Random training sets for the 12-point polynomial of snippet ML04-13: bias^2 and variance at t* = 0.5 by degree.
t12 = np.linspace(-1.0, 1.0, 12)
f = lambda q: np.sin(np.pi * q)
rng2 = np.random.default_rng(1)
Yp = f(t12) + 0.3 * rng2.standard_normal((4000, 12))
print("12-point polynomial, t* = 0.5, 4000 refits (true mean f(0.5) = 1):")
for deg in (1, 3, 5, 9, 11):
    P = np.vander(t12, deg + 1, increasing=True)
    coef = np.linalg.lstsq(P, Yp.T, rcond=None)[0]                  # all 4000 fits at once
    pred = np.vander(np.array([0.5]), deg + 1, increasing=True) @ coef
    print(f"  degree {deg:>2}: bias^2 {(pred.mean() - 1.0) ** 2:.4f}, variance {pred.var():.4f}")
```

<!-- out:ML04-15 -->
```text
lambda = 0.0:
  E[b_hat]   simulated 0.9979  formula beta S/(S+lam) = 1.0000
  Var(b_hat) simulated 0.5020  formula sigma^2 S/(S+lam)^2 = 0.5000
  Var(a_hat) simulated 0.3335  formula sigma^2/m = 0.3333;  Cov(a_hat, b_hat) simulated -0.0012  formula 0
  at t* = 1: bias^2 0.0000, variance 0.8331, sum 0.8331; E(pred - true mean)^2 0.8331; E(pred - new target)^2 1.8325
lambda = 1.0:
  E[b_hat]   simulated 0.6653  formula beta S/(S+lam) = 0.6667
  Var(b_hat) simulated 0.2231  formula sigma^2 S/(S+lam)^2 = 0.2222
  Var(a_hat) simulated 0.3335  formula sigma^2/m = 0.3333;  Cov(a_hat, b_hat) simulated -0.0008  formula 0
  at t* = 1: bias^2 0.1110, variance 0.5550, sum 0.6660; E(pred - true mean)^2 0.6660; E(pred - new target)^2 1.6647
12-point polynomial, t* = 0.5, 4000 refits (true mean f(0.5) = 1):
  degree  1: bias^2 0.4135, variance 0.0124
  degree  3: bias^2 0.0018, variance 0.0242
  degree  5: bias^2 0.0000, variance 0.0305
  degree  9: bias^2 0.0001, variance 0.0643
  degree 11: bias^2 0.0000, variance 0.1518
```

- Lines 11 and 12: 200,000 training sets at once, one per row. Each row has the same inputs and its own noise.
- Line 13: one fresh test noise per training set, drawn independently, for the target error of step 12.
- Lines 15 and 16: the ridge estimates for every training set at once (the intercept is the row mean; the slope is `Σt_iY_i/(S+λ)`).
- Lines 20 to 23: simulated mean, variance and covariance next to the formulas of steps 4 to 8. For example, at λ=1, `E[bhat]` is 0.6653 against 2/3≈0.6667, and `Var(bhat)` is 0.2231 against 2/9≈0.2222.
- Lines 24 to 28: at t*=1, bias² 0.1110 and variance 0.5550 (formulas 1/9 and 5/9); their sum equals the directly averaged squared error 0.6660, as step 11 says; adding fresh noise gives 1.6647 (formula 5/3).
- Lines 31 to 40: the 12-point polynomials of the previous part, now refitted on 4000 noise draws and evaluated at t*=0.5, where the true mean is `sin(π/2)=1`. Degree 1 has bias² 0.4135 and variance 0.0124. Degree 3 has bias² 0.0018 and variance 0.0242. From degree 5 on, bias² is about zero while the variance grows: 0.0305, then 0.0643, then 0.1518 at degree 11. The falling side of the U is bias; the rising side is variance.

**Picture.**

![Left and centre: 40 fitted lines, each from a training set with redrawn noise, for lambda 0 and lambda 1, with the true mean line 5/3 + t in black and the average fitted line dashed; at lambda 0 the average line lies on the true line and the fan is wide; at lambda 1 the average line is flatter (slope 2/3) and the fan is narrower. Right: exact bias squared rising with lambda, variance falling toward the intercept's share 1/3, and their sum dipping from 5/6 to a minimum of 2/3 at lambda 1 before rising.](../../../figures/ML04_bias_variance.png)

**Common mistake.** Estimating "variance" by retraining one model with different random seeds on the same data, then calling it the variance of the bias/variance decomposition. The tutorial's §2 makes this point: varying seeds on one dataset "measures a different source of variability from resampling data". In this section the training noise is resampled. For a model with no random initialisation, such as ridge, retraining with different seeds gives zero spread and tells you nothing.

**Why a researcher cares.** The tutorial chapter [Neural Networks Foundations, Part 3, §2](../../../../tutorial/00_nn_foundations_3_generalization_and_generative_models.md#bias-variance) proves the same identity for any learning procedure and works a four-outcome example by hand. That example is reproduced at the end of the next part's program. What this part adds is a model simple enough that bias and variance have closed forms, so a simulation can be checked against them. Use the same pattern on any new estimator: derive what you can, simulate it, and compare the two before trusting either.

## Worked conditional risk and its limits

For m=3,S=2,β=1,σ²=1,t*=1, λ=0 has zero bias and variance 1/3+1/2=5/6.
At λ=1, squared bias is 1/9 and variance is 1/3+2/9=5/9, so mean-prediction
error is 2/3. Adding independent test noise gives 11/6 versus 5/3.
This is a consequence of this specified fixed-design model, not an observed
benchmark result or a guarantee for every population/query.

If σ²=0 but β≠0 and t*≠0, λ=0 has zero fitted-mean error and positive λ
adds bias. If β=0, shrinkage can reduce the slope variance but leaves the
unpenalized intercept variance σ²/m. At t*=0, this derivation's prediction
variance is σ²/m regardless of λ. Distribution shift, misspecified mean,
heteroskedastic/correlated noise or data-selected λ require different reasoning.

### Step by step: the error decomposition by hand for one test point, and the cases where shrinkage cannot help

This part computes the lesson's worked risk exactly for λ = 0, 1 and 4, then the three limiting cases the lesson lists. It ends with the four-outcome example from the tutorial, where every squared error can be listed and averaged by hand.

**Say it aloud.**

- "Mean-prediction error": `E[(P−f*)²]`, "the expected squared distance between the fitted prediction and the true mean". It equals bias² plus variance.
- "Target error": `E[(P−Y*)²]`, "the expected squared distance to a new target". It adds σ², the noise of the new target.
- "Irreducible": σ² is the part no fitting procedure can remove, because it belongs to the new target itself.
- `t*=0`: "the query at the training centre". There the slope is multiplied by zero.

**How to think about it.**

1. Which terms depend on λ? The bias² `(βλt*/(S+λ))²` grows with λ. The slope part of the variance `σ²St*²/(S+λ)²` shrinks with λ. The intercept part `σ²/m` and the new-target noise σ² do not change.
2. When can a positive λ help? Only when there is variance to remove (σ²>0) and the query uses the slope (t*≠0). Then a small λ removes variance faster than it adds bias, because the bias enters squared.
3. When can it only hurt? When σ²=0 (nothing to remove) and β≠0, t*≠0 (the shrinkage adds bias).
4. When does it make no difference? At t*=0 the prediction is ahat alone, which λ does not touch.
5. Is more λ always better once some λ helps? No. At λ=4 the error returns to its λ=0 value 5/6; beyond that it is worse. The investigation at the end of the lesson finds the best λ in general.
6. Smallest example: the lesson's m=3, S=2, β=1, σ²=1, t*=1.

**By hand, every step.**

1. Formulas: `bias²=(βλt*/(S+λ))²`; `variance=σ²/m+σ²St*²/(S+λ)²`.
2. λ=0: bias² 0; variance `1/3+2·1/4=1/3+1/2=5/6`. Target error `5/6+1=11/6`.
3. λ=1: bias² `(1/3)²=1/9`; variance `1/3+2/9=5/9`; sum `1/9+5/9=6/9=2/3`. Target error `5/3`.
4. λ=4: bias² `(4/6)²=4/9`; variance `1/3+2/36=1/3+1/18=7/18`; sum `8/18+7/18=15/18=5/6`. The same as λ=0.
5. σ²=0, λ=1: variance 0, bias² 1/9. Worse than λ=0, whose error is 0.
6. β=0, λ=1: bias² 0 (shrinking a zero slope costs nothing), variance 5/9. Here every positive λ helps, and as λ→∞ the error approaches the intercept variance 1/3, never below it.
7. t*=0: bias² 0 and variance `σ²/m=1/3` for every λ.
8. The four-outcome example at one point (tutorial §2): two equally likely fitted predictions 1 and 3, true mean 3, new-target noise ±1/2 equally likely.
9. Mean prediction `(1+3)/2=2`. Variance `((1−2)²+(3−2)²)/2=1`. Bias² `(2−3)²=1`. Noise `((1/2)²+(1/2)²)/2=1/4`.
10. The four squared errors, one for each pair of prediction and noise: `(1−2.5)²=9/4`, `(1−3.5)²=25/4`, `(3−2.5)²=1/4`, `(3−3.5)²=1/4`.
11. Their average: `(9+25+1+1)/16=36/16=9/4`. And `1+1+1/4=9/4`. The decomposition holds in every term.

**In Python, line by line.**

<!-- run:ML04-16 -->
```python
# The worked conditional risk, exactly, and its limiting cases. Mirrors the lesson's formulas
# bias = -beta lambda t*/(S + lambda) and variance = sigma^2/m + sigma^2 S t*^2/(S + lambda)^2.
from fractions import Fraction as Fr

def risk(m, S, beta, sigma2, t_star, lam):
    bias = -beta * lam * t_star / (S + lam)
    var = sigma2 / m + sigma2 * S * t_star ** 2 / (S + lam) ** 2
    return bias ** 2, var, bias ** 2 + var, bias ** 2 + var + sigma2

cases = [("worked example", dict(m=3, S=2, beta=1, sigma2=1, t_star=1)),
         ("sigma^2 = 0", dict(m=3, S=2, beta=1, sigma2=0, t_star=1)),
         ("beta = 0", dict(m=3, S=2, beta=0, sigma2=1, t_star=1)),
         ("t* = 0", dict(m=3, S=2, beta=1, sigma2=1, t_star=0))]
print(f"{'case':>15} {'lambda':>6} {'bias^2':>7} {'variance':>9} {'mean-pred err':>14} {'target err':>11}")
for name, kw in cases:
    kw = {k: Fr(v) for k, v in kw.items()}
    for lam in (Fr(0), Fr(1), Fr(4)):
        b2, v, e, te = risk(lam=lam, **kw)
        print(f"{name:>15} {str(lam):>6} {str(b2):>7} {str(v):>9} {str(e):>14} {str(te):>11}")

# The decomposition at one test point, by hand: two equally likely fitted predictions and two noise values.
preds, truth, noise = [Fr(1), Fr(3)], Fr(3), [Fr(-1, 2), Fr(1, 2)]
mean_pred = sum(preds) / 2
var = sum((p - mean_pred) ** 2 for p in preds) / 2
bias2 = (mean_pred - truth) ** 2
sig2 = sum(e * e for e in noise) / 2
errs = [(p - (truth + e)) ** 2 for p in preds for e in noise]
print("predictions", [str(p) for p in preds], "mean", mean_pred, "| variance", var, "bias^2", bias2, "noise", sig2)
print("four squared errors", [str(e) for e in errs], "average", sum(errs) / 4, "= variance + bias^2 + noise =", var + bias2 + sig2)
```

<!-- out:ML04-16 -->
```text
           case lambda  bias^2  variance  mean-pred err  target err
 worked example      0       0       5/6            5/6        11/6
 worked example      1     1/9       5/9            2/3         5/3
 worked example      4     4/9      7/18            5/6        11/6
    sigma^2 = 0      0       0         0              0           0
    sigma^2 = 0      1     1/9         0            1/9         1/9
    sigma^2 = 0      4     4/9         0            4/9         4/9
       beta = 0      0       0       5/6            5/6        11/6
       beta = 0      1       0       5/9            5/9        14/9
       beta = 0      4       0      7/18           7/18       25/18
         t* = 0      0       0       1/3            1/3         4/3
         t* = 0      1       0       1/3            1/3         4/3
         t* = 0      4       0       1/3            1/3         4/3
predictions ['1', '3'] mean 2 | variance 1 bias^2 1 noise 1/4
four squared errors ['9/4', '25/4', '1/4', '1/4'] average 9/4 = variance + bias^2 + noise = 9/4
```

- Lines 5 to 8: the lesson's formulas, returning bias², variance, their sum, and the sum plus σ².
- Lines 10 to 19: the four cases at λ = 0, 1 and 4, in exact fractions. The rows reproduce steps 2 to 7.
- Lines 22 to 29: the four-outcome example of steps 8 to 11. The average of the four listed squared errors equals variance plus bias² plus noise, 9/4.

**Common mistake.** Reading "λ=1 gives 2/3 < 5/6" as "ridge beats least squares". The comparison holds for this fixed design, this β, this σ², this query and a λ chosen with knowledge of β and σ². In a real study λ is chosen from data, which adds its own variability, and the inputs may come from a distribution different from the training rows. The lesson's last paragraph lists the cases that need different reasoning.

**Why a researcher cares.** Two habits follow from this part. First, report the decomposition only with its assumptions: what was redrawn, what was fixed, and whether the new target's noise is independent of training. Second, check the limiting cases before trusting a formula or a simulation: σ²=0, β=0 and t*=0 each give a value you can predict without computing anything, as in steps 5 to 7. A simulation that fails one of them has a bug.

## Python translation and development proposal

This exact hand block computes the λ=1 centered line; it is not a solver or study.

```python
from fractions import Fraction
t = [Fraction(-1), Fraction(0), Fraction(1)]
y = [Fraction(1), Fraction(2), Fraction(2)]
lam = Fraction(1)
a = sum(y) / len(y)
b = sum(x*v for x, v in zip(t, y)) / (sum(x*x for x in t) + lam)
residual = [v-a-b*x for x, v in zip(t, y)]
sse = sum(r*r for r in residual)
penalty = lam*b*b
print(a, b, sse, penalty, sse+penalty)
```

Expected `5/3 1/3 2/9 1/9 1/3`. The
development-only proposal (not included in public edition)
names augmented-QR contracts, hand oracles, wrong-objective/λ-convention controls
and separate implementation/evidence gates. Browser formulas do not execute
the accepted Python solver, certify rank or prove an uncertainty claim.

### Step by step: the hand block run as written, then a general solver with its checks

This part runs the lesson's exact block unchanged and reads it line by line. It then writes a general ridge function for any number of features, using the augmented least-squares route of the earlier section, with the input checks that a development solver needs.

**Say it aloud.**

- `Fraction(-1)`: "the exact rational number minus one". Fractions never round, so `1/3` stays `1/3`.
- `sum(x*v for x, v in zip(t, y))`: "the sum, over matching pairs of t and y, of t times y", that is, C.
- `sum(x*x for x in t) + lam`: "S plus lambda".
- `ridge_fit(F, y, lam)`: "fit ridge to feature matrix F and targets y with penalty lambda, intercept free".
- "Raise, do not guess": when the input cannot define a unique answer, the function stops with an error rather than returning a number.

**How to think about it.**

1. What does the hand block assume? That t is already centered (`Σt=0`). Only then is `a=ȳ` and `b=C/(S+λ)` correct.
2. What should a general solver accept? Any number of features and any column sums. Building the intercept column itself is safer than relying on the caller to center.
3. Which inputs have no unique answer? No rows (the intercept is not identified), λ<0 (the objective may have no minimum), non-finite values, and λ=0 with dependent columns.
4. Does an unpenalized intercept make ridge care about where the feature's zero is? No. Shifting a feature column by a constant changes only the intercept, which is free, so the fitted function is the same. Scaling a column does change the fit (the units section). The program shows the first fact: raw x and centered t give the same slope.
5. Smallest example: the lesson's rows, below.

**By hand, every step.**

1. The block's t is `[−1,0,1]` and y is `[1,2,2]`, both as Fractions; λ=1.
2. `a=sum(y)/len(y)=5/3`.
3. `b=C/(S+λ)=1/(2+1)=1/3`.
4. Residuals `[1−5/3+1/3, 2−5/3, 2−5/3−1/3]=[−1/3,1/3,0]`.
5. `sse=1/9+1/9+0=2/9`; `penalty=1·(1/3)²=1/9`; total `1/3`. The program prints `5/3 1/3 2/9 1/9 1/3`, the lesson's expected line.
6. The same data in raw x=[0,1,2]: the model `a+bx` equals `(a+b)+b(x−1)=(a+b)+bt`. The penalty only sees b, so the best b is still 1/3 and `a+b=5/3`, giving `a=4/3`.
7. A repeated raw column [x, x] at λ=1: each copy gets 1/5 (the earlier uniqueness part, step 5), and the intercept becomes `5/3−2·(1/5)·1=19/15≈1.266667`.

**In Python, line by line.**

<!-- run:ML04-17 -->
```python
from fractions import Fraction
t = [Fraction(-1), Fraction(0), Fraction(1)]
y = [Fraction(1), Fraction(2), Fraction(2)]
lam = Fraction(1)
a = sum(y) / len(y)
b = sum(x*v for x, v in zip(t, y)) / (sum(x*x for x in t) + lam)
residual = [v-a-b*x for x, v in zip(t, y)]
sse = sum(r*r for r in residual)
penalty = lam*b*b
print(a, b, sse, penalty, sse+penalty)
```

<!-- out:ML04-17 -->
```text
5/3 1/3 2/9 1/9 1/3
```

- Line 1: exact rational arithmetic.
- Lines 2 to 4: the data and λ as Fractions. If you write `lam = 1` instead, the program still works, because a Fraction plus an int is a Fraction.
- Line 5: the intercept is the mean of y. That relies on `Σt=0`.
- Line 6: `b=C/(S+λ)`. `zip(t, y)` pairs the entries in order.
- Line 7: the residuals `y−a−bt`.
- Lines 8 to 10: SSE, penalty and their sum, printed as exact fractions.

<!-- run:ML04-18 -->
```python
# A general ridge solver with an unpenalized intercept, by augmented least squares, with input checks.
# It generalizes the lesson's hand block (one centered feature) to any number of features. Self-contained.
import numpy as np

def ridge_fit(F, y, lam):
    """Minimize ||y - a - F w||^2 + lam ||w||^2 (SUM convention, intercept a unpenalized). Returns (a, w)."""
    F = np.asarray(F, dtype=float)
    y = np.asarray(y, dtype=float)
    if F.ndim != 2 or y.ndim != 1 or F.shape[0] != y.shape[0]:
        raise ValueError(f"shapes F {F.shape} and y {y.shape} do not describe the same rows")
    if F.shape[0] == 0:
        raise ValueError("no rows: the intercept is not identified")
    if not (np.isfinite(lam) and lam >= 0):
        raise ValueError(f"lambda must be finite and nonnegative, got {lam}")
    if not (np.all(np.isfinite(F)) and np.all(np.isfinite(y))):
        raise ValueError("non-finite input")
    m, d = F.shape
    A = np.column_stack([np.ones(m), F])
    D = np.hstack([np.zeros((d, 1)), np.eye(d)])             # first column zero: the intercept is not penalized
    A_aug = np.vstack([A, np.sqrt(lam) * D])
    y_aug = np.concatenate([y, np.zeros(d)])
    theta, _, rank, _ = np.linalg.lstsq(A_aug, y_aug, rcond=None)
    if rank < d + 1:
        raise np.linalg.LinAlgError(f"augmented design is numerically rank deficient at the solver tolerance: {rank} < {d + 1}")
    return theta[0], theta[1:]

x = np.array([0.0, 1.0, 2.0])                                 # raw x; the hand block used t = x - 1
y = np.array([1.0, 2.0, 2.0])
for F, name in ((x[:, None] - 1.0, "centered t"), (x[:, None], "raw x")):
    a, w = ridge_fit(F, y, 1.0)
    print(f"{name:10s}: a = {a:.6f}, w = {np.round(w, 6)}")
a, w = ridge_fit(np.column_stack([x, x]), y, 1.0)            # repeated column: fine for lambda > 0
print("repeated column, lambda = 1:", round(a, 6), np.round(w, 6))
for bad in ((np.column_stack([x, x]), y, 0.0), (x[:, None], y, -1.0), (np.zeros((0, 1)), np.zeros(0), 1.0)):
    try:
        ridge_fit(*bad)
    except (ValueError, np.linalg.LinAlgError) as e:
        print(type(e).__name__ + ":", e)
# A unique mathematical solution can still fail this numerical rank check.
large = np.array([[-1e16], [0.0], [1e16]])
try:
    ridge_fit(large, y, 1.0)
except np.linalg.LinAlgError as e:
    print("large scale:", e)
print("exact normal diagonal:", [3, 2 * 10 ** 32 + 1])
```

<!-- out:ML04-18 -->
```text
centered t: a = 1.666667, w = [0.333333]
raw x     : a = 1.333333, w = [0.333333]
repeated column, lambda = 1: 1.266667 [0.2 0.2]
LinAlgError: augmented design is numerically rank deficient at the solver tolerance: 2 < 3
ValueError: lambda must be finite and nonnegative, got -1.0
ValueError: no rows: the intercept is not identified
large scale: augmented design is numerically rank deficient at the solver tolerance: 1 < 2
exact normal diagonal: [3, 200000000000000000000000000000001]
```

- Lines 9 to 16: the checks. A shape mismatch, zero rows, a negative or infinite λ, and non-finite data each raise `ValueError` with a message saying which rule failed.
- Lines 18 to 21: the intercept column, D with a zero first column, and the augmented system. This is the earlier section's construction, written once.
- Lines 22 to 24: `np.linalg.lstsq` returns the numerical rank of A_aug. A rank below d+1 means this solver rejects the problem at its current tolerance. It does not prove mathematical nonuniqueness. NumPy compares each singular value with a threshold relative to the largest; scale disparities can trigger rejection even when the exact minimizer is unique.
- Lines 29 to 31: centered t gives a=5/3, raw x gives a=4/3, both with slope 1/3 (steps 2, 3 and 6).
- Lines 32 and 33: the repeated column at λ=1 is accepted: a=1.266667 and weights 0.2, 0.2 (step 7).
- Lines 34 to 38: the three input examples rejected: a repeated column at λ=0 (rank 2 < 3), λ=−1, and no rows.
- The last block adds `F=[−10¹⁶,0,10¹⁶]ᵀ` with λ=1. Its exact normal diagonal has two positive entries, 3 and `2·10³²+1`, so its minimizer is unique. The numerical solver still rejects it at rank 1. Review the feature scaling and penalty units; do not infer dependence from this refusal.

**Common mistake.** Trusting the hand block's formula `a=ȳ` on uncentered features. With raw x=[0,1,2], `a=ȳ=5/3` and `b=Σxy/(Σx²+λ)=6/6=1` give predictions 5/3, 8/3 and 11/3, far above the targets. That formula needs `Σx=0`. The general solver avoids the trap by building the intercept column and solving for it.

**Why a researcher cares.** The lesson draws a line between a hand oracle (exact, tiny, checks the mathematics) and a solver (general, numerical, has contracts). Both are needed. The hand block is the test oracle: any general implementation must reproduce `5/3 1/3 2/9 1/9 1/3` on these rows. `ridge_fit` above passes that test (lines 29 to 31). The lesson's development proposal asks for the same pattern: hand oracles, wrong-objective controls such as the penalized intercept, and explicit refusals.

## Mental model and checkpoints

Say “fit data plus a price on these exact feature coefficients.” Read the
intercept convention, column units and SUM/MEAN objective before reading λ.
Translate a ridge normal-equation residual into both data and penalty terms.
Explain why positive λ identifies a zero training feature's coefficient through
regularization, not learned evidence about unseen categories. Such a coefficient
zero is a convention induced by the penalty. A well-defined numerical answer
still needs validated preprocessing, sampling assumptions and held-out authority.

### Step by step: speaking the checkpoints, and the coefficient of a feature never seen in training

This part turns the checkpoint paragraph into questions you can ask aloud, and works its hardest claim. A feature that is zero on every training row gets coefficient zero under positive λ. That zero comes from the penalty, not from evidence in the data.

**Say it aloud.**

- "Fit data plus a price on these exact feature coefficients": the one-line summary of ridge. Each word carries information. "These exact" means the declared D, in the declared units.
- "A train-zero feature": a column that is 0 on every training row, for example the indicator of a category that never appears in training (ML03's UNKNOWN column).
- "Identified through regularization": the coefficient has a unique value only because the penalty chooses one; the data would accept any value.
- The checkpoint questions, in order: Is the intercept penalized? What are the column units? Is λ a SUM or a MEAN coefficient? Only then: what is λ?

**How to think about it.**

1. Does the SSE depend on the train-zero coefficient? No. That coefficient multiplies a column of zeros, so it changes no training prediction.
2. What does the penalty do with it? It adds `λw²`, which is smallest at w=0. With nothing in the data pulling the other way, the minimum is at w=0.
3. What happens at λ=0? The matrix `AᵀA` has a zero row and column, so it is singular. A direct solve fails; a minimum-norm solver such as `lstsq` returns 0 by its own convention, which is also not evidence.
4. What does that mean for a test row of the unknown category? Its prediction is the same as a known row with the same other features. The model has said nothing about the category; it has fallen back to "no effect" because the penalty prefers small weights.
5. Smallest example: the lesson's rows plus a zero column, below.

**By hand, every step.** t=[−1,0,1], y=[1,2,2], an extra column u=[0,0,0].

1. `A=[[1,−1,0],[1,0,0],[1,1,0]]`. `AᵀA=[[3,0,0],[0,2,0],[0,0,0]]`: the last row and column are zero.
2. `Aᵀy=(5,1,0)`.
3. Here the square mask `M=diag(0,1,1)` equals the earlier rectangular selector’s `DᵀD`. Since each diagonal entry is 0 or 1, `M²=M`. The code below calls this square mask `D`; its `lam * D` is the same penalty term as the earlier `λDᵀD`. At λ=1 the matrix is `[[3,0,0],[0,3,0],[0,0,1]]`. Solve each line: a=5/3, b=1/3, `w_u=0/1=0`.
4. λ=10⁻⁸: the matrix is `[[3,0,0],[0,2+10⁻⁸,0],[0,0,10⁻⁸]]`; `w_u=0/10⁻⁸=0` still. The slope is essentially the least-squares 1/2.
5. λ=0: the last equation reads `0·w_u=0`, true for every w_u. The system has infinitely many solutions.
6. SSE for `w_u=0`, 5 or −100 with a=5/3, b=1/2: all equal 1/6, because the column is zero.
7. A test row with t=1 and u=1 at λ=1: `5/3+1/3+0·1=2`, the same as the known row t=1.

**In Python, line by line.**

<!-- run:ML04-19 -->
```python
# A feature that is zero on every training row (an unknown-category indicator, lesson ML03) under ridge.
# Mirrors the lesson's mental-model claim: positive lambda sets its coefficient to zero by convention.
import numpy as np

t = np.array([-1.0, 0.0, 1.0])
y = np.array([1.0, 2.0, 2.0])
unknown = np.zeros(3)                                         # indicator of a category never seen in training
A = np.column_stack([np.ones(3), t, unknown])
D = np.diag([0.0, 1.0, 1.0])
for lam in (1.0, 1e-8):
    th = np.linalg.solve(A.T @ A + lam * D, A.T @ y)
    print(f"lambda = {lam:g}: theta = {np.round(th, 6) + 0.0}")
try:
    np.linalg.solve(A.T @ A, A.T @ y)
except np.linalg.LinAlgError as e:
    print("lambda = 0, solve:", type(e).__name__, "-", e)
th_ls = np.linalg.lstsq(A, y, rcond=None)[0]
print("lambda = 0, lstsq minimum-norm choice:", np.round(th_ls, 6) + 0.0)
# The SSE does not depend on the third coefficient at all: every value fits equally well.
for w3 in (0.0, 5.0, -100.0):
    th = np.array([5 / 3, 0.5, w3])
    print(f"w_unknown = {w3:>6}: SSE = {np.sum((y - A @ th) ** 2):.6f}")
# A test row of the unknown category gets the same prediction as a known row with the same t.
print("prediction for a test row (t = 1, unknown = 1) at lambda = 1:",
      round(float(np.array([1.0, 1.0, 1.0]) @ np.linalg.solve(A.T @ A + D, A.T @ y)), 6))
```

<!-- out:ML04-19 -->
```text
lambda = 1: theta = [1.666667 0.333333 0.      ]
lambda = 1e-08: theta = [1.666667 0.5      0.      ]
lambda = 0, solve: LinAlgError - Singular matrix
lambda = 0, lstsq minimum-norm choice: [1.666667 0.5      0.      ]
w_unknown =    0.0: SSE = 0.166667
w_unknown =    5.0: SSE = 0.166667
w_unknown = -100.0: SSE = 0.166667
prediction for a test row (t = 1, unknown = 1) at lambda = 1: 2.0
```

- Lines 7 to 9: the zero column and a D that penalizes both feature weights.
- Lines 10 to 12: at λ=1 and at λ=10⁻⁸ the unknown coefficient is 0 (steps 3 and 4).
- Lines 13 to 16: at λ=0, `np.linalg.solve` raises `LinAlgError: Singular matrix` (step 5).
- Lines 17 and 18: `lstsq` returns 0 for it, by choosing the smallest-norm solution.
- Lines 20 to 22: three very different values give the same SSE, 0.166667 (step 6).
- Lines 24 and 25: the unknown-category test row gets prediction 2.0 (step 7).

**Common mistake.** Reporting "the effect of an unseen category is zero" from a ridge fit. The zero is the penalty's default. The data carry no information about that category, so the honest statement is "not estimated". How to notice: count the training rows in which each column is nonzero before reading its coefficient. A column with zero support has a coefficient set by convention.

**Adam's stored moments.** For each parameter coordinate, the default AdamW update keeps two running averages of its data gradients g_k. Number these updates k=1,2,…, with `m_0=v_0=0`. The first moment is `m_k=β₁m_(k−1)+(1−β₁)g_k`; it tracks signed gradients. The second is `v_k=β₂v_(k−1)+(1−β₂)g_k²`; it tracks squared gradients, not variance about their mean. Here m_k is optimizer state, distinct from the number of data rows m. The fixed coefficients satisfy `0≤β₁,β₂<1`. Each update retains a fraction of the old average and adds a fraction of the new value. Bias correction divides the states by `1−β₁^k` and `1−β₂^k` to correct their zero initialization. The adaptive step uses `−η m_hat/(√v_hat+ε)`, where η is the learning rate, the hats mean bias-corrected moments, and ε>0. If every g_k is zero and both states start at zero, both recurrences stay zero, so this adaptive step is zero. A zero gradient after earlier nonzero gradients need not have that effect: stored momentum may still move the parameter.

**Why a researcher cares.** An unused embedding row can receive pure decay if its dense gradient row is explicitly zero and its Adam moments start at zero and stay zero. Under AdamW with constant learning rate η, that row then follows `θ_T=(1−ηλ)^Tθ₀`. A whole parameter with `grad=None` is different: PyTorch skips its optimizer step, including decay. [PyTorch’s zero-grad documentation](https://docs.pytorch.org/docs/2.15/generated/torch.optim.Optimizer.zero_grad.html) says it “skips the step altogether” for None [from docs; opened 2026-12-08]. `code/lab_gpt/train_gpt.py` excludes `embed.weight` from decay. `code/03_train_tiny_gpt.py` passes every parameter to AdamW with `weight_decay=0.1`; its embedding is also the output layer, so a token absent from the inputs need not have a zero gradient row. Practice problem 5 isolates an explicit zero gradient with zero initial moments, and distinguishes it from None.

## Exercises

1. Write D and augmented rows for A=[ones,x,u] with unpenalized intercept.
2. Convert λ_sum=6 with m=12 to the equivalent mean-loss penalty.
3. Prove the ker(A)∩ker(D) uniqueness condition and apply it to nonempty ones.
4. Why does λ=0 not repair repeated feature columns? Why can positive λ
   identify an unknown-category coefficient without observing that category?
5. Compute the centered hand line at λ=1, including residuals/SSE/penalty.
6. Check its data-plus-penalty stationarity, and contrast an intercept penalty.
7. Change units to u=2t; compute equivalent λ_u and coefficient, and the result
   if the old numeric λ is mistakenly retained.
8. Derive the hand quadratic coefficients and objective at λ=1.
9. Compare the λ=0 line/quadratic on the declared validation control.
10. Prove nested-family minimum training SSE cannot increase, then state which
    claim survives for compatible positive penalties.
11. Derive slope bias/variance and intercept-slope covariance under fixed design.
12. For m=3,S=2,β=1,σ²=1,t*=1, compare λ=0 and 1 fitted-mean and target error.

## Complete solutions

1. D rows are [0,1,0] and [0,0,1]. Append [0,√λ,0],[0,0,√λ] to A and two
   zeros to y. The first penalty column is zero; adding √λ in it would penalize a.
2. λ_mean=6/12=1/2. Multiplication of the whole mean-loss objective by 12 gives
   the sum objective. Retaining 6 in the mean convention is twelve times stronger.
3. The perturbation difference is ‖Ah‖²+λ‖Dh‖². For λ>0 it vanishes precisely
   on the intersection of kernels. With D=[0,I], h=(h_0,0,...,0); nonempty
   A's ones column forces h_0=0. At λ=0, uniqueness instead requires ker(A)={0}.
4. Repeated columns produce a nonzero h with Ah=0, leaving ordinary SSE unchanged.
   For positive ridge a train-zero feature affects only its λw_j² term, minimized
   at w_j=0. This identifies a penalty convention, not an observed effect for
   unseen categories; the later unknown behavior still lacks such training evidence.
5. a=5/3,b=1/3; predictions [4/3,5/3,2], residuals [−1/3,1/3,0]. SSE=2/9,
   λb²=1/9, objective=1/3. In raw x coordinates intercept is 4/3.
6. Sum r=0. Sum t r=1/3=λb, so Aᵀr−λDᵀDθ=[0,0]. An intercept penalty
   would change its equation to Σr−λa=0; the shown fit would fail that equation.
7. λ_u=4,b_u=1/6 preserves b_t=1/3. With λ_u=1, `Σu y=2`, `Σu²=8`, so
   b_u=2/9 and b_t=4/9; it is a different fitted function.
8. Center t² by 2/3, obtaining squared sum 2/3 and target cross sum −1/3.
   b=1/3,c=−1/5,a=9/5. Residuals are [−4/15,1/5,1/15]; SSE=26/225,
   penalty=1/9+1/25=34/225, objective=60/225=4/15.
9. The line predicts [2/3,8/3], giving MSE zero. The interpolating quadratic
   predicts [−1,1], giving two target-minus-fit residuals 5/3 and MSE 25/9.
   The declared labels are constructed controls, not held-out performance evidence.
10. Embed a smaller-family minimizer by zeroing new coefficients; it remains a
    feasible candidate in the larger family. Its minimum SSE cannot be larger.
    With compatible λ>0 penalties the minimum TOTAL penalized objective obeys
    that argument. Raw SSE, validation loss and population risk are not ordered by it.
11. Substitute Y=α+βt+ε and Σt=0 into the ridge formula. Expectation yields
    E[bhat]=βS/(S+λ) and bias −βλ/(S+λ). Conditional covariance σ²I gives
    Var(Σtε)=σ²S and Var(εbar)=σ²/m. Their covariance is σ²Σt/[m(S+λ)]=0.
12. λ=0 gives bias² 0 and variance 5/6. λ=1 gives bias² 1/9 and variance 5/9,
    total 2/3. Add independent new target-noise variance 1 for 11/6 and 5/3.
    Without that independence or the stated affine/constant-variance model, this
    target-risk calculation is not justified.

### Step by step: checking the twelve solutions by exact arithmetic

**A correction to the text above.** Solution 12 says the target-risk calculation needs independence. As derived in the bias/variance correction, mean-zero new noise with variance 1 and `Cov(P,ε*)=0` suffices. Independence is one way to ensure that covariance vanishes. The stated training-noise model is still needed for the fitted-prediction formulas.

This part checks every numerical and algebraic claim of the twelve solutions with SymPy, and slows down the three solutions that compress the most: 3 (uniqueness), 6 (stationarity with the penalty) and 11 (the moments).

**Say it aloud.**

- Solution 3: "the increase is A h squared plus lambda D h squared; with lambda positive it is zero only on the intersection of the kernels; D h zero leaves only h nought; the ones column then forces h nought to zero."
- Solution 6: "the residuals sum to zero; the residuals weighted by t sum to lambda b, not to zero."
- Solution 11: "substitute the model into b hat; the mean drops the noise; the variance keeps sigma squared times the sum of squared weights; the covariance has the sum of t, which is zero."
- "Exact check": a comparison of rational numbers or simplified symbolic expressions, with no rounding tolerance.

**How to think about it.**

1. What can a program check? Every number (fractions compare exactly) and every identity that SymPy can simplify to zero. It cannot check a sentence such as "this identifies a penalty convention, not an observed effect". That part stays with you.
2. Which solutions are general proofs, not numbers? 3, 10 and 11. For those the program checks an instance (a particular design) or a symbolic identity in λ, σ and β, which is evidence for the general argument but not a replacement for it.
3. How is a variance computed symbolically? `bhat` is linear in the noises e1, e2, e3, so its variance under uncorrelated equal-variance noise is σ² times the sum of the squared coefficients. The derivative of bhat with respect to each e_i is that coefficient.
4. Smallest example: each solution's own data.

**By hand, every step.** The three compressed solutions.

1. Solution 3, step by step. From the algebraic proof, `J(θ*+h)−J(θ*)=‖Ah‖²+λ‖Dh‖²`. With λ>0 this is zero exactly when `Ah=0` and `Dh=0`. With `D=[0,I]`, `Dh=0` says `h=(h₀,0,…,0)`. Then `Ah=h₀·ones`, and a nonempty ones column is nonzero, so `h₀=0`. Only h=0 is left, so the minimizer is unique.
2. Solution 6, step by step. At λ=1 the residuals are `[−1/3,1/3,0]`. `Σr=0`. `Σt_ir_i=(−1)(−1/3)+0+0=1/3`, and λb=1/3. The full condition `Aᵀr−λDᵀDθ=0` reads `(0−0, 1/3−1/3)=(0,0)`. If the intercept were penalized, its equation would become `Σr−λa=0`, that is `0−5/3=0`, which fails. The shown fit is not the minimizer of that other objective.
3. Solution 11, step by step. `bhat=Σt_i(α+βt_i+e_i)/(2+λ)` for t=[−1,0,1]. Setting every e_i to 0 gives the mean `2β/(2+λ)`. The coefficient of e_i is `t_i/(2+λ)`, so the variance is `σ²(1+0+1)/(2+λ)²=2σ²/(2+λ)²`. The covariance with `ahat=(Σe_i)/3+α` is `σ²Σ_i(t_i/(2+λ))(1/3)=σ²·0=0`.

**In Python, line by line.**

<!-- run:ML04-20 -->
```python
# Exact checks of the lesson's twelve complete solutions (the numerical and algebraic parts). Self-contained.
import sympy as sp

R = sp.Rational
lam, s0, s1, s2 = sp.symbols("lambda h0 h1 h2")
ok = {}
# 1. D and the augmented rows for A = [ones, x, u].
D = sp.Matrix([[0, 1, 0], [0, 0, 1]])
x, u, yv = sp.Matrix([0, 1, 2]), sp.Matrix([1, 0, 1]), sp.Matrix([1, 2, 2])
A = sp.Matrix.hstack(sp.ones(3, 1), x, u)
A_aug, y_aug = sp.Matrix.vstack(A, sp.sqrt(lam) * D), sp.Matrix.vstack(yv, sp.zeros(2, 1))
th = sp.Matrix(sp.symbols("a w1 w2"))
lhs = sp.expand(((y_aug - A_aug * th).T * (y_aug - A_aug * th))[0])
rhs = sp.expand(((yv - A * th).T * (yv - A * th))[0] + lam * ((D * th).T * (D * th))[0])
ok[1] = sp.simplify(lhs - rhs) == 0 and list(A_aug[3, :]) == [0, sp.sqrt(lam), 0]
# 2. lambda_mean = 6/12.
ok[2] = R(6, 12) == R(1, 2)
# 3. Kernel intersection: D h = 0 forces h = (h0, 0, 0); then A h = h0 * ones = 0 forces h0 = 0.
h = sp.Matrix([s0, s1, s2])
sol = sp.solve(list(D * h) + list(A * h), [s0, s1, s2], dict=True)
ok[3] = sol == [{s0: 0, s1: 0, s2: 0}]
# 4. Repeated columns: A h = 0 for h = (0, 1, -1); a train-zero column minimizes lam w^2 at w = 0.
Arep = sp.Matrix.hstack(sp.ones(3, 1), x, x)
w = sp.symbols("w")
ok[4] = list(Arep * sp.Matrix([0, 1, -1])) == [0, 0, 0] and sp.solve(sp.diff(lam * w ** 2, w), w) == [0]
# 5 and 6. Centered line at lambda = 1, and its stationarity.
t, y = [-1, 0, 1], [1, 2, 2]
a, b = R(5, 3), R(1, 3)
res = [yi - a - b * ti for ti, yi in zip(t, y)]
ok[5] = res == [R(-1, 3), R(1, 3), 0] and sum(r * r for r in res) == R(2, 9) and b ** 2 == R(1, 9) and a - b == R(4, 3)
ok[6] = sum(res) == 0 and sum(ti * r for ti, r in zip(t, res)) == R(1, 3) == 1 * b and sum(res) - 1 * a != 0
# 7. Units u = 2t.
uu = [2 * ti for ti in t]
b_u4 = sum(p * q for p, q in zip(uu, y)) / (sum(p * p for p in uu) + R(4))
b_u1 = sum(p * q for p, q in zip(uu, y)) / (sum(p * p for p in uu) + R(1))
ok[7] = (b_u4, 2 * b_u4, b_u1, 2 * b_u1) == (R(1, 6), R(1, 3), R(2, 9), R(4, 9))
# 8. Quadratic at lambda = 1.
aq, bq, cq = R(9, 5), R(1, 3), R(-1, 5)
resq = [yi - aq - bq * ti - cq * ti ** 2 for ti, yi in zip(t, y)]
sse = sum(r * r for r in resq)
ok[8] = resq == [R(-4, 15), R(1, 5), R(1, 15)] and sse == R(26, 225) and bq ** 2 + cq ** 2 == R(34, 225) and sse + R(34, 225) == R(4, 15)
# 9. Validation control.
line = lambda q: R(5, 3) + R(1, 2) * q
quad = lambda q: 2 + R(1, 2) * q - R(1, 2) * q ** 2
ok[9] = [line(-2), line(2)] == [R(2, 3), R(8, 3)] and [quad(-2), quad(2)] == [-1, 1] and ((R(2, 3) + 1) ** 2 + (R(8, 3) - 1) ** 2) / 2 == R(25, 9)
# 10. Nesting (numerical illustration on the hand rows): minimum SSE of constant, line, quadratic.
def min_sse(deg):
    P = sp.Matrix([[ti ** k for k in range(deg + 1)] for ti in t])
    c = (P.T * P).solve(P.T * sp.Matrix(y))
    r = sp.Matrix(y) - P * c
    return (r.T * r)[0]
sses = [min_sse(k) for k in (0, 1, 2)]
ok[10] = sses == [R(2, 3), R(1, 6), 0] and sses[0] >= sses[1] >= sses[2]
# 11. Bias, variance and covariance under fixed design, symbolically.
al, be, sg, L, S, m = sp.symbols("alpha beta sigma lambda S m", positive=True)
e1, e2, e3 = sp.symbols("e1 e2 e3")
tt = [-1, 0, 1]
bhat = sum(ti * (al + be * ti + ei) for ti, ei in zip(tt, (e1, e2, e3))) / (2 + L)
mean_b = bhat.subs({e1: 0, e2: 0, e3: 0})
var_b = sg ** 2 * sum(sp.diff(bhat, ei) ** 2 for ei in (e1, e2, e3))         # uncorrelated, equal variance
cov_ab = sg ** 2 * sum(sp.diff(bhat, ei) * R(1, 3) for ei in (e1, e2, e3))
ok[11] = sp.simplify(mean_b - be * 2 / (2 + L)) == 0 and sp.simplify(var_b - sg ** 2 * 2 / (2 + L) ** 2) == 0 and cov_ab == 0
# 12. The numbers.
risk = lambda l: ((l / (2 + l)) ** 2, R(1, 3) + 2 / (2 + R(l)) ** 2)
ok[12] = risk(0) == (0, R(5, 6)) and risk(R(1)) == (R(1, 9), R(5, 9)) and sum(risk(R(1))) == R(2, 3) and (R(5, 6) + 1, R(2, 3) + 1) == (R(11, 6), R(5, 3))
for k, v in ok.items():
    print(f"solution {k:>2}: {'ok' if v else 'MISMATCH'}")
```

<!-- out:ML04-20 -->
```text
solution  1: ok
solution  2: ok
solution  3: ok
solution  4: ok
solution  5: ok
solution  6: ok
solution  7: ok
solution  8: ok
solution  9: ok
solution 10: ok
solution 11: ok
solution 12: ok
```

- Lines 8 to 15 (solution 1): for a sample design `A=[ones,x,u]`, the augmented squared residual equals SSE plus λ‖w‖² as a symbolic identity in λ, and the first penalty row is `[0, √λ, 0]`.
- Line 17 (solution 2): `6/12=1/2`.
- Lines 19 to 21 (solution 3): solving `Dh=0` and `Ah=0` together leaves only h=0, on the same sample design.
- Lines 23 to 25 (solution 4): `(0,1,−1)` is a null vector of the repeated-column design, and `λw²` has its only stationary point at w=0.
- Lines 27 to 31 (solutions 5 and 6): residuals, SSE, penalty, raw intercept 4/3, and both stationarity checks, including the failed intercept-penalty equation.
- Lines 33 to 36 (solution 7): `b_u=1/6` with λ_u=4, and `2/9` (slope 4/9 in t) with λ_u=1.
- Lines 38 to 41 (solution 8): the quadratic's residuals, SSE 26/225, penalty 34/225 and objective 4/15.
- Lines 43 to 45 (solution 9): line predictions 2/3 and 8/3, quadratic predictions −1 and 1, MSE 25/9.
- Lines 47 to 53 (solution 10): the minimum SSE of the constant, line and quadratic fits on the hand rows is 2/3, 1/6, 0. It never increases.
- Lines 55 to 62 (solution 11): the symbolic mean, variance and covariance of step 3.
- Lines 64 and 65 (solution 12): bias² and variance for λ=0 and 1, the total 2/3, and the target errors 11/6 and 5/3.
- Every line prints `ok`.

**Common mistake.** Checking solution 6 with the ordinary least-squares condition `Σt_ir_i=0` and concluding the fit is wrong. With a penalty, the slope condition is `Σt_ir_i=λb`. A residual check that ignores the penalty will report a correct ridge fit as broken, or, worse, a "fix" will turn it back into least squares.

**Why a researcher cares.** Writing one exact check per claim takes less time than finding one wrong number in a paper later. When a solution changes, the check fails immediately and names the solution. The same habit scales up: a test that asserts the hand oracle `5/3 1/3 2/9 1/9 1/3` should sit next to any ridge implementation you rely on.

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever you meet a penalty, a weight decay or a capacity claim, in your own code or in a paper.

1. **Objective.** Write the whole objective down. Is the data term a SUM or a MEAN? Is the penalty `λ‖w‖²` or `(λ/2)‖w‖²`? Convert any λ to one convention before comparing.
2. **Which coordinates pay.** What is D? Is the intercept (or a bias, or a normalisation gain) excluded? Is that exclusion written in the code, and does it match the paper?
3. **Units.** In what units are the penalized features? Were they standardized, and with statistics from which rows (ML03)?
4. **Uniqueness and conditioning.** For λ=0, are the columns independent? For λ>0, is `ker(A)∩ker(D)={0}`? What is the condition number before and after the penalty?
5. **Solver.** Is the system solved by QR on the augmented matrix, or by forming `AᵀA`? Does the solver report rank, and what happens when it refuses?
6. **Selection.** How was λ (or the degree) chosen? On which split, over which grid, with which tie rule, all fixed before any test row was read?
7. **Order of operations.** For weight decay: is it coupled (added to the gradient) or decoupled (applied to the weights)? Before or after the data step? With which optimizer?
8. **Claim.** Is the reported improvement a training-objective statement, a validation result for a selected setting, or a test result for a frozen predictor? Which sampling assumptions does any bias/variance statement rely on?

### Where this lives in real systems

Every pointer below was opened and checked on 2026-12-08.

- Decoupled versus coupled decay in one function: `code/12_optimization_experiments.py`, `adam_step`, lines 208 to 225. Line 214, `g = g + weight_decay * w`, is L2 inside the gradient; line 224, `w = w * (1 - lr * weight_decay)`, is the decoupled AdamW step. The docstring says it "matches torch.optim.Adam / AdamW step for step".
- Which parameters are decayed (the training-code version of D): `build_param_groups`, lines 506 to 519 of the same file, and `make_optimizer` in `code/lab_gpt/train_gpt.py`, lines 72 to 79, which `code/01_first_taste.py` calls on line 209 with `weight_decay=0.1`. Both exclude biases and normalisation gains.
- A script that decays everything: `code/03_train_tiny_gpt.py` lines 120 and 121, `torch.optim.AdamW(model.parameters(), ..., weight_decay=0.1)`. For the model in that file, 42 one-dimensional tensors (biases and LayerNorm gains and biases, 6,912 numbers in all) are decayed toward zero. This is the training-code analogue of the lesson's penalized-intercept control. Practice problem 5 computes its size.
- Validation-based selection of a checkpoint: `code/03_train_tiny_gpt.py` line 149 keeps the model state with the lowest validation loss.
- What decay does over a whole run, and why modern pre-training uses weight decay 0.1 with AdamW: [Chapter 18, section 18.7](../../../../tutorial/18_optimization_deep_dive.md). Why L2 and decay differ under Adam: section 18.3(e) of the same chapter.
- Penalty masks, the plain-SGD equivalence and its hypotheses, and Adam's coupled and decoupled routes worked by hand: [NN10](../../neural_networks/10_regularization_dropout_and_stopping.md), sections 1 to 3. Its section "Connect objective units to ML04" converts this lesson's λ_sum to its half-square convention, `λ=2λ_sum/m`.
- Bias and variance for any learner, double descent and the role of weight decay in grokking: [Neural Networks Foundations, Part 3](../../../../tutorial/00_nn_foundations_3_generalization_and_generative_models.md), sections 2, 4 and 5.
- Least squares, normal equations and QR on the same three rows: [lesson 027](../../../lessons/03_linear_algebra/027_orthogonality_least_squares_and_qr.md), "Fit a line from three observations". Condition numbers and why `AᵀA` squares them: [lesson 029](../../../lessons/03_linear_algebra/029_pca_conditioning_and_numerical_rank.md), "Small singular values describe inverse sensitivity" and "Numerical algorithms add their own errors".
- In libraries: scikit-learn's `Ridge` minimizes `‖Xw−y‖²+α‖w‖²`, the SUM convention, with α playing the role of λ_sum. PyTorch's `SGD(weight_decay=κ)` adds `κθ` to the gradient, and `AdamW` applies `θ←θ−γλθ` outside the adaptive scaling.

### A small investigation

The worked risk found error 2/3 at λ=1 and the same 5/6 at λ=0 and λ=4. Where is the best λ in general, and what does it depend on?

- **Prediction, written before running.** For S>0, differentiate `E(λ)=σ²/m+t*²(β²λ²+σ²S)/(S+λ)²`. The derivative simplifies to `E′(λ)=2t*²S(β²λ−σ²)/(S+λ)³`. If β≠0 and t*≠0, it changes from negative to positive at `λ*=σ²/β²` (or is positive for λ>0 when σ²=0). This optimal SUM penalty does not depend on m or S. If β=0 and σ²>0 at a nonzero query, the derivative stays negative: the infimum is approached as λ→∞, with no finite minimizer. If β=σ²=0, every λ ties. At t*=0, every λ ties regardless of β. The prediction here: with β=1 and t*=1, refitting will put the minimum at 0.25, 1 and 4 for σ²=0.25, 1 and 4.
- **Method.** The lesson's fixed design t=[−1,0,1], α=5/3, β=1, t*=1. For each σ², draw 100,000 training sets, compute the ridge prediction at t* for 81 values of λ from 0.01 to 100 (20 per factor of ten), and average the squared distance to the true mean.
- **Criterion, decided before running.** The prediction passes if, for every σ², the measured minimizing λ is within one grid step (a factor of 10^0.05≈1.12) of σ²/β².

<!-- run:ML04-21 -->
```python
# Investigation: under the lesson's fixed-design model, the lambda that minimizes the mean-prediction error at any
# query t* != 0 is sigma^2 / beta^2 when beta != 0 and S > 0. Prediction first, then measurement by refitting.
import numpy as np

t = np.array([-1.0, 0.0, 1.0])
m, S = len(t), float(t @ t)
beta, alpha, t_star = 1.0, 5 / 3, 1.0
grid = np.logspace(-2, 2, 81)                        # 0.01 ... 100, 20 points per decade
rng = np.random.default_rng(0)
print(f"{'sigma^2':>8} {'predicted lambda*':>18} {'measured lambda*':>17} {'error there':>12} {'error at lambda=0':>18}")
for sigma2 in (0.25, 1.0, 4.0):
    eps = np.sqrt(sigma2) * rng.standard_normal((100_000, m))
    Y = alpha + beta * t + eps
    a_hat = Y.mean(axis=1)
    Ct = Y @ t
    err = [np.mean((a_hat + Ct / (S + lam) * t_star - (alpha + beta * t_star)) ** 2) for lam in grid]
    k = int(np.argmin(err))
    err0 = np.mean((a_hat + Ct / S * t_star - (alpha + beta * t_star)) ** 2)
    print(f"{sigma2:>8} {sigma2 / beta ** 2:>18.3f} {grid[k]:>17.3f} {err[k]:>12.4f} {err0:>18.4f}")

# The exact curve, for comparison: E(lambda) = sigma^2/m + t*^2 (beta^2 lambda^2 + sigma^2 S) / (S + lambda)^2.
for sigma2 in (0.25, 1.0, 4.0):
    E = sigma2 / m + t_star ** 2 * (beta ** 2 * grid ** 2 + sigma2 * S) / (S + grid) ** 2
    print(f"sigma^2 = {sigma2}: exact minimizer on the grid {grid[int(np.argmin(E))]:.3f}, minimum {E.min():.4f}")
```

<!-- out:ML04-21 -->
```text
 sigma^2  predicted lambda*  measured lambda*  error there  error at lambda=0
    0.25              0.250             0.251       0.1951             0.2091
     1.0              1.000             1.000       0.6642             0.8299
     4.0              4.000             3.981       1.9999             3.3429
sigma^2 = 0.25: exact minimizer on the grid 0.251, minimum 0.1944
sigma^2 = 1.0: exact minimizer on the grid 1.000, minimum 0.6667
sigma^2 = 4.0: exact minimizer on the grid 3.981, minimum 2.0000
```

- **Result.** The measured minimizers are 0.251, 1.000 and 3.981. The grid does not contain 0.25 or 4 exactly, and its nearest points are 10^−0.6≈0.251 and 10^0.6≈3.981, so all three are within one grid step. The prediction passes. The simulated minimum errors (0.1951, 0.6642, 1.9999) agree with the exact ones (0.1944, 0.6667, 2.0000) to within simulation noise.
- **What it means.** For nonzero β and t*, more noise or a smaller absolute slope increases the optimal SUM penalty σ²/β². A smaller S gives stronger fractional shrinkage at the same λ, not necessarily a larger optimal λ. With β=σ²=1, the three input rows have S=2; duplicating those inputs with fresh noise gives m=6 and S=4. Both designs have λ_sum*=1, but their slope multipliers are 2/3 and 4/5. Their equivalent MEAN penalties are 1/3 and 1/6. In practice σ² and β are unknown, so choose λ on validation data and state the loss convention.
- **What it does not show.** It holds for this one-feature, fixed-design, correctly specified model with uncorrelated equal-variance noise. With several features the best penalty generally differs per direction, and one λ is a compromise.

![Exact mean-prediction error at t* = 1 against lambda on logarithmic axes for sigma squared 0.25, 1 and 4, each curve with a single minimum; measured minima from 100,000 refits are marked at lambda 0.251, 1 and 3.98, on dotted vertical lines at the predicted values 0.25, 1 and 4.](../../../figures/ML04_investigation.png)

### Say it in one minute

"Ridge prices the squared length of the feature weights and leaves the intercept free. Its normal equation is `(AᵀA+λDᵀD)θ=Aᵀy`. For nonempty data, positive λ gives a unique mathematical solution. Adding λI to the centered feature block makes its condition number nonincreasing; the full matrix can become worse conditioned. Shrinkage trades bias against variance. In our one-feature model, λ*=σ²/β² requires nonzero slope and query. With zero slope and positive noise, larger λ keeps helping. The penalty depends on feature units, so I standardize with training statistics, select on validation, and use test once. Plain gradient descent with decay adds an L2 penalty. For linear regression with mean squared-error loss, convergence gives ridge with λ_sum=mκ/2. A general network loss has no such ridge solution. AdamW decouples decay from adaptive scaling; PyTorch skips parameters whose gradient is None."

## More practice, fully worked

### Problem 1 (routine, by hand)

On the two-feature example (`XᵀX=[[2,1],[1,2]]`, `Xᵀy_c=(5,4)`), compute the ridge weights at λ=2. Then compute them a second way, through the eigen-directions of `XᵀX`, and say what ridge does along each direction.

**Solution.**

1. `XᵀX+2I=[[4,1],[1,4]]`, determinant `16−1=15`.
2. `w₁=(4·5−1·4)/15=16/15`, `w₂=(4·4−1·5)/15=11/15`.
3. Eigen-directions of `[[2,1],[1,2]]`: `v₁=(1,1)/√2` with eigenvalue 3 (check: `[[2,1],[1,2]](1,1)=(3,3)`), and `v₂=(1,−1)/√2` with eigenvalue 1 (check: `(2−1,1−2)=(1,−1)`).
4. Coordinates of `Xᵀy_c` along them: `v₁·(5,4)=9/√2` and `v₂·(5,4)=1/√2`.
5. `XᵀX+λI` has the same eigenvectors with eigenvalues `3+λ` and `1+λ`, so solving divides each coordinate by its eigenvalue: `(9/√2)/(3+2)` along v₁ and `(1/√2)/(1+2)` along v₂.
6. Back to (w₁, w₂): `w=(9/5)·(1,1)/2+(1/3)·(1,−1)/2`, that is `w₁=(9/5+1/3)/2=(27+5)/30=16/15` and `w₂=(9/5−1/3)/2=(27−5)/30=11/15`. The same.
7. Compared with λ=0 (where the divisors are 3 and 1), ridge multiplies the v₁ component by `3/(3+λ)` and the v₂ component by `1/(1+λ)`. At λ=2: 3/5 and 1/3. The direction with less data variation (eigenvalue 1) is shrunk more.

<!-- run:ML04-22 -->
```python
# Practice 1: the two-feature example at lambda = 2, by the 2 x 2 inverse and by the eigen-directions of X^T X.
from fractions import Fraction as Fr
import numpy as np

G = [[2, 1], [1, 2]]
c = [5, 4]                                   # X^T y_c from snippet ML04-02
lam = 2
a11, a12, a22 = G[0][0] + lam, G[0][1], G[1][1] + lam
det = a11 * a22 - a12 * a12
w = (Fr(a22 * c[0] - a12 * c[1], det), Fr(a11 * c[1] - a12 * c[0], det))
print("det =", det, " w =", [str(v) for v in w])

# Eigen-directions: v1 = (1, 1)/sqrt 2 with eigenvalue 3, v2 = (1, -1)/sqrt 2 with eigenvalue 1.
# Coordinates of X^T y_c along them: (5 + 4)/sqrt 2 and (5 - 4)/sqrt 2. Ridge divides each by (eigenvalue + lambda).
k1, k2 = Fr(9, 3 + lam), Fr(1, 1 + lam)      # coefficient (times sqrt 2) along v1 and v2
w_eig = ((k1 + k2) / 2, (k1 - k2) / 2)       # back to (w1, w2): v1 k1/sqrt2 + v2 k2/sqrt2
print("via eigen-directions:", [str(v) for v in w_eig], " agree:", w == w_eig)
for lam2 in (0, 1, 2, 10):
    print(f"lambda = {lam2:>2}: shrink factor along v1 = 3/(3+lambda) = {Fr(3, 3 + lam2)}, "
          f"along v2 = 1/(1+lambda) = {Fr(1, 1 + lam2)}")
ev, V = np.linalg.eigh(np.array(G, float))
V = V * np.sign(V[0])                          # an eigenvector's sign is arbitrary; fix the first entry positive
print("numpy eigenvalues:", ev, " eigenvectors (columns, first entry made positive):\n", np.round(V, 6))
```

<!-- out:ML04-22 -->
```text
det = 15  w = ['16/15', '11/15']
via eigen-directions: ['16/15', '11/15']  agree: True
lambda =  0: shrink factor along v1 = 3/(3+lambda) = 1, along v2 = 1/(1+lambda) = 1
lambda =  1: shrink factor along v1 = 3/(3+lambda) = 3/4, along v2 = 1/(1+lambda) = 1/2
lambda =  2: shrink factor along v1 = 3/(3+lambda) = 3/5, along v2 = 1/(1+lambda) = 1/3
lambda = 10: shrink factor along v1 = 3/(3+lambda) = 3/13, along v2 = 1/(1+lambda) = 1/11
numpy eigenvalues: [1. 3.]  eigenvectors (columns, first entry made positive):
 [[ 0.707107  0.707107]
 [-0.707107  0.707107]]
```

- Lines 8 to 11: the 2×2 inverse rule gives 16/15 and 11/15.
- Lines 15 to 17: the eigen-direction route gives the same fractions.
- Lines 18 to 20: the shrink factors for λ = 0, 1, 2, 10.
- Lines 21 to 23: NumPy's eigenvectors; line 22 fixes the sign, because an eigenvector is defined only up to sign.

### Problem 2 (find and repair the error)

A colleague's ridge function is `np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ y)` with `A=[ones, F]`. On the lesson's rows it returns a=1.25, b=1/3. Find the error, explain the symptom, and repair it.

**Solution.**

1. The error: `np.eye(A.shape[1])` has a 1 in its top-left entry, so the intercept is penalized. The objective solved is `‖y−Aθ‖²+λ(a²+‖w‖²)`, not the lesson's.
2. The symptom, by hand: the intercept equation becomes `Σr_i=λa`. With centered t and b=1/3, `Σr_i=5−3a`, so `5−3a=a`, giving a=5/4. The mean residual is `(5−3·5/4)/3=5/12≈0.4167`, not zero.
3. A sharper symptom: shift every target by 100. The correct fit moves its intercept by exactly 100 (to 101.6667) and keeps b. The buggy fit's intercept becomes 76.25 and its mean residual 25.4167: the penalty pulls harder the farther the targets are from zero.
4. The repair: use `D=I` with `D[0,0]=0`, or the augmented rows of the lesson with a zero first column.

<!-- run:ML04-23 -->
```python
# Practice 2: find the error. This "ridge" adds lambda * I to the whole Gram matrix, so it penalizes the intercept.
import numpy as np

def ridge_buggy(F, y, lam):
    A = np.column_stack([np.ones(len(y)), F])
    return np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ y)

def ridge_fixed(F, y, lam):
    A = np.column_stack([np.ones(len(y)), F])
    D = np.eye(A.shape[1])
    D[0, 0] = 0.0                                             # the intercept is not penalized
    return np.linalg.solve(A.T @ A + lam * D, A.T @ y)

t = np.array([[-1.0], [0.0], [1.0]])
y = np.array([1.0, 2.0, 2.0])
for shift in (0.0, 100.0):
    yy = y + shift                                            # the same data in other units of the target
    tb, tf = ridge_buggy(t, yy, 1.0), ridge_fixed(t, yy, 1.0)
    print(f"targets + {shift:>5}: buggy theta = {np.round(tb, 4)}, mean residual {round(float(np.mean(yy - tb[0] - t[:, 0] * tb[1])), 10) + 0.0:+.4f}"
          f" | fixed theta = {np.round(tf, 4)}, mean residual {round(float(np.mean(yy - tf[0] - t[:, 0] * tf[1])), 10) + 0.0:+.4f}")
```

<!-- out:ML04-23 -->
```text
targets +   0.0: buggy theta = [1.25   0.3333], mean residual +0.4167 | fixed theta = [1.6667 0.3333], mean residual +0.0000
targets + 100.0: buggy theta = [76.25    0.3333], mean residual +25.4167 | fixed theta = [101.6667   0.3333], mean residual +0.0000
```

- Lines 4 to 6: the buggy version; lines 8 to 12: the repaired one.
- Lines 16 to 20: both versions on the original and the shifted targets. Only the repaired version has mean residual 0 in both cases.

### Problem 3 (coding)

Write ridge through the singular value decomposition `X=U diag(s) Vᵀ` of the centered feature matrix, check it against `solve`, and compute the effective degrees of freedom `df(λ)=Σ_j s_j²/(s_j²+λ)` on the nearly collinear design.

**Solution.**

Use the unique ridge solution for λ>0. At λ=0, choose the minimum-norm least-squares solution: keep only positive singular values and set null-space coefficients to zero. This avoids `0/0` for a zero singular value. The numerical example below has full column rank, so all its singular values are positive.

1. Substitute `X=U diag(s)Vᵀ` into `(XᵀX+λI)w=Xᵀy_c`. `XᵀX=V diag(s²)Vᵀ` and `Xᵀy_c=V diag(s)Uᵀy_c`.
2. Multiply on the left by Vᵀ (V is orthogonal): `(diag(s²)+λI)Vᵀw=diag(s)Uᵀy_c`.
3. Each line is a scalar equation: `(s_j²+λ)(Vᵀw)_j=s_j(Uᵀy_c)_j`. So `w=V diag(s_j/(s_j²+λ))Uᵀy_c`.
4. Write `h_j=s_j²/(s_j²+λ)` and `H=U diag(h_j)Uᵀ`, so the centered fitted values are `Xw=Hy_c`. Each h_j lies between 0 and 1. For λ=0, keep only the positive singular values as specified above.
5. For fixed X and λ, define the full fit's **effective degrees of freedom** as `Σ_i ∂ŷ_i/∂y_i`: add how much each fitted training value changes per unit change in its own target, holding the other targets fixed. This is a sensitivity measure, not a count of nonzero coefficients. If `ŷ=H_total y`, then `ŷ_i=Σ_k (H_total)_ik y_k`; differentiating with respect to y_i gives `(H_total)_ii`. Summing these diagonal entries gives `trace(H_total)`. Read "trace" as "sum of the diagonal entries."
6. For the feature part, `H_ii=Σ_j h_j U_ij²`. Sum over i: `trace(H)=Σ_j h_j Σ_i U_ij²=Σ_j h_j`, because each column of U has squared length 1. This derives `df(λ)=Σ_j s_j²/(s_j²+λ)`.
7. The full predictor is `ŷ=ȳ·ones+Hy_c`. Since X is centered, its positive-singular-value columns of U are orthogonal to ones, so `H ones=0` and `Hy_c=Hy`. Thus `H_total=ones·onesᵀ/m+H`. The intercept matrix has m diagonal entries equal to 1/m, so its trace is 1 and the total is `1+df(λ)`. For the earlier two-feature example at λ=1, feature df is `3/4+1/2=5/4`; total df is `9/4`. At λ=0, feature df is rank(X), hence 2 for this full-rank example. These formulas hold λ fixed; selecting λ from y changes the fitting rule.
8. On the collinear design, `s₁²≈20.0002` and `s₂²≈0.0002`. At λ=0.01 the second direction contributes approximately `0.0002/0.0102≈0.02`, so df≈1.02: one direction is effectively switched off. The final contribution and df are rounded to two decimal places; the program uses unrounded singular values.

<!-- run:ML04-24 -->
```python
# Practice 3 and 6: ridge through the SVD of the centered feature matrix. With X = U diag(s) V^T,
# w(lambda) = V diag(s / (s^2 + lambda)) U^T y_c. ||w|| falls and SSE rises as lambda grows. Self-contained.
import numpy as np

x1 = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
X = np.column_stack([x1, x1 + 0.01 * np.array([1.0, -1.0, 0.0, -1.0, 1.0])])   # the collinear design of ML04-06
y = np.array([-3.9, -2.1, 0.2, 1.8, 4.1])
yc = y - y.mean()
U, s, Vt = np.linalg.svd(X, full_matrices=False)
print("singular values s:", np.round(s, 6), "  s^2:", np.round(s ** 2, 6))

def w_svd(lam):
    return Vt.T @ ((s / (s ** 2 + lam)) * (U.T @ yc))

lams = [0.0, 1e-4, 1e-2, 1.0, 10.0, 100.0]
print(f"{'lambda':>7} {'||w||':>10} {'SSE':>9} {'df = sum s^2/(s^2+lambda)':>27} {'matches solve':>14}")
norms, sses = [], []
for lam in lams:
    w = w_svd(lam)
    w_solve = np.linalg.solve(X.T @ X + lam * np.eye(2), X.T @ yc)
    sse = float(np.sum((yc - X @ w) ** 2))
    df = float(np.sum(s ** 2 / (s ** 2 + lam)))
    norms.append(np.linalg.norm(w))
    sses.append(sse)
    print(f"{lam:>7g} {np.linalg.norm(w):>10.4f} {sse:>9.5f} {df:>27.6f} {str(np.allclose(w, w_solve, rtol=1e-6)):>14}")
print("||w|| decreasing:", bool(np.all(np.diff(norms) < 0)), "  SSE increasing:", bool(np.all(np.diff(sses) > 0)))
```

<!-- out:ML04-24 -->
```text
singular values s: [4.472158 0.014142]   s^2: [2.00002e+01 2.00000e-04]
 lambda      ||w||       SSE   df = sum s^2/(s^2+lambda)  matches solve
      0    16.3313   0.04450                    2.000000           True
 0.0001    10.9379   0.05038                    1.666659           True
   0.01     1.4423   0.09540                    1.019108           True
      1     1.3403   0.18724                    0.952581           True
     10     0.9382   4.49856                    0.666689           True
    100     0.2346  27.60468                    0.166670           True
||w|| decreasing: True   SSE increasing: True
```

- Lines 12 and 13: the formula of step 3, in one line.
- Line 20: the check against `solve`, printed as `True` in every row.
- Line 22: df(λ): 2.000000 at λ=0, 1.019108 at λ=0.01, 0.952581 at λ=1, 0.166670 at λ=100.
- Line 26: ‖w‖ decreases and the SSE increases along the whole list. Problem 6 proves both statements.

### Problem 4 (explain aloud)

A colleague says: "I tried 30 weight-decay values and report the one with the best test loss. I also rescaled one input feature from metres to millimetres halfway through, but kept the same weight decay." Explain, in about a minute, what is wrong with each part and what to do instead.

**Solution (a model answer to say aloud).**

"Choosing among 30 settings by test loss and then reporting that test loss gives the minimum of 30 noisy numbers. That minimum is lower on average than the error of the chosen setting on new data; in our simulation with 25 candidates the report was too low by about 0.38 in MSE. The test number no longer measures a fixed predictor. Choose on a validation split, freeze the choice, then evaluate on test once. If there are too few rows, use cross-validation inside the training data for the choice, and keep the test split untouched.

"For a coefficient L2 penalty, the unit change matters because the penalty squares the coefficient. With u=1000t, the same function uses b_u=b_t/1000, so the same λ charges one millionth as much for that coefficient. Multiplying that coefficient's L2 penalty strength by 1000² preserves its contribution to the objective. AdamW instead applies a separate decay update; that conversion does not preserve an AdamW training procedure. State the optimizer and objective before changing a penalty. Standardize features with training statistics and choose settings on validation for the declared pipeline."

To check the distinction, use Problem 5's control: explicit zero gradients and zero initial Adam moments. One AdamW step gives `1000b_u,new=1000(1−ηκ)b_u=(1−ηκ)b_t`. The same κ preserves this pure-decay contribution to the prediction. With η=0.001 and κ=0.1 the multiplier is 0.9999; replacing κ by 1000²κ gives −99. This check concerns pure decay; nonzero gradients and optimizer state require analysis of the whole update.

### Problem 5 (connects to machine learning: weight decay in this repository's training code)

`code/03_train_tiny_gpt.py` passes every parameter to `AdamW(lr=3e-3, weight_decay=0.1)` with 100 warmup steps and cosine decay over 1000 steps (lines 120 to 124). Consider a parameter that starts at 1, has an explicit zero gradient tensor at every optimizer step, and starts with zero Adam moments. Distinguish this controlled case from `grad=None`, which PyTorch skips. What fraction of its value is left after the run? What would `make_optimizer` in `code/lab_gpt/train_gpt.py` do differently?

**Solution.**

1. AdamW's decoupled step multiplies each decayed parameter by `1−η_kλ` at step k (PyTorch's AdamW: `θ_t←θ_{t−1}−γλθ_{t−1}`). With an explicit zero gradient tensor on every step and zero initial moments, the two recurrences in "Adam's stored moments" stay zero. Their bias-corrected values are also zero, so the adaptive part of the update is zero and only the decay acts.
2. The learning rate at step k is `3e-3·f(k)`, with `f(k)=min((k+1)/100, (1+cos(πk/1000))/2)` (the `LambdaLR` rule on lines 123 and 124; the scheduler steps after the optimizer, so the first step uses f(0)).
3. The fraction left is `Π_k(1−0.1·η_k)`. Since each factor is close to 1, it is close to `exp(−0.1·Ση_k)`.
4. The program finds `Ση_k=1.355297`, so the fraction left is 0.873241 (the exponential approximation gives 0.873253).
5. So a LayerNorm gain in this explicit-zero-gradient control would drift from 1 to about 0.87, toward 0, the value the penalty prefers, instead of staying at its neutral value 1. This is the lesson's penalized-intercept control in another form: the decay pulls a parameter whose natural reference point is not zero.
6. For a longer run (Llama-style η=3·10⁻⁴, λ=0.1 for 100,000 constant steps) the factor is `(1−3·10⁻⁵)^100000≈e^{−3}≈0.0498`.
7. `make_optimizer` (lines 72 to 79) puts every tensor with fewer than two dimensions, and the embedding, in a group with `weight_decay: 0.0`. Those parameters are never decayed: that is the lesson's D with a zero for the intercept. In real training the gains do receive gradients, so the actual drift in `03_train_tiny_gpt.py` is a balance between data and decay; this calculation isolates the decay part, as the tutorial's §18.7 does. With `grad=None` throughout, PyTorch would instead leave the parameter at 1.

<!-- run:ML04-25 -->
```python
# Practice 5: pure decay with explicit zero gradient tensors and initially zero Adam moments, under the schedule of
# code/03_train_tiny_gpt.py (AdamW, lr 3e-3, weight_decay 0.1, warmup 100, cosine over 1000 steps, lines 120-124).
import math

lr0, wd, warm, steps = 3e-3, 0.1, 100, 1000

def lr_factor(s):                                  # the LambdaLR rule on lines 123-124
    return min((s + 1) / warm, 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))

keep = 1.0
lr_sum = 0.0
for k in range(steps):                             # step k uses lr0 * lr_factor(k) (the scheduler steps after opt.step)
    lr = lr0 * lr_factor(k)
    keep *= 1 - lr * wd                            # decoupled decay: w <- w (1 - lr wd)
    lr_sum += lr
print(f"sum of learning rates over {steps} steps = {lr_sum:.6f}")
print(f"fraction of an explicit-zero-gradient weight kept after {steps} steps = {keep:.6f}  (exp(-wd * sum lr) = {math.exp(-wd * lr_sum):.6f})")
# A LayerNorm gain starts at 1. With explicit zero gradients and zero initial moments, decay alone gives:
print(f"LayerNorm gain 1.0 -> {keep:.6f}; with the Llama-style values lr 3e-4, wd 0.1 for 100000 constant steps: "
      f"{(1 - 3e-4 * 0.1) ** 100000:.6f}")
```

<!-- out:ML04-25 -->
```text
sum of learning rates over 1000 steps = 1.355297
fraction of an explicit-zero-gradient weight kept after 1000 steps = 0.873241  (exp(-wd * sum lr) = 0.873253)
LayerNorm gain 1.0 -> 0.873241; with the Llama-style values lr 3e-4, wd 0.1 for 100000 constant steps: 0.049785
```

- Lines 7 and 8: the learning-rate factor, copied from the script's `LambdaLR` rule.
- Lines 12 to 15: the product of decay factors and the sum of learning rates over 1000 steps.
- Lines 16 to 20: 1.355297, 0.873241, and the long-run factor 0.049785.

### Problem 6 (hard: prove that ‖w(λ)‖ falls and the SSE rises as λ grows)

For centered X and y_c, prove that the length of the ridge weights `‖w(λ)‖` never increases and the SSE `‖y_c−Xw(λ)‖²` never decreases as λ grows. Then say when each change is strict, and why a single coordinate of w need not move monotonically.

**Solution.**

1. Use the SVD and the minimum-norm convention at λ=0 from Problem 3. Without that convention, `X=[t,t]` and y_c=0 admit the λ=0 minimizer w=(1,−1), with `Xw=0` but `‖w‖²=2`. We select zero null-space coefficients. Write `c_j=u_jᵀy_c`, the coordinate of y_c along the j-th left singular vector, for each j with `s_j>0`.
2. `w(λ)=Σ_j (s_jc_j/(s_j²+λ))v_j`, and the v_j are orthonormal, so `‖w(λ)‖²=Σ_j s_j²c_j²/(s_j²+λ)²`.
3. Each term has a fixed numerator and a denominator that grows with λ. So each term is nonincreasing in λ, strictly decreasing when `c_j≠0`. Hence ‖w‖ never increases, and strictly decreases unless every c_j is zero (in which case w=0 for all λ).
4. For the SSE, split `y_c=Σ_jc_ju_j+r_⊥`, where r_⊥ is the part of y_c orthogonal to the column space of X.
5. `Xw(λ)=Σ_j c_j(s_j²/(s_j²+λ))u_j`. So the residual is `y_c−Xw=r_⊥+Σ_j c_j(λ/(s_j²+λ))u_j`.
6. The u_j and r_⊥ are mutually orthogonal, so `SSE(λ)=‖r_⊥‖²+Σ_j c_j²λ²/(s_j²+λ)²`.
7. Each fraction `λ/(s_j²+λ)=1−s_j²/(s_j²+λ)` increases with λ. So the SSE never decreases, and strictly increases unless every c_j is zero.
8. Why a single coordinate can move the other way: coordinate k of w is `Σ_j V_kj s_jc_j/(s_j²+λ)`. This is a sum of terms with different signs that shrink at different rates. If a term that cancels another shrinks faster, the coordinate can cross zero or grow in size. The weight path of ML04-11 shows both: weight 5 crosses zero, and weight 8 grows from 0.01 to −0.31 before going to zero.
9. Numerical check: Problem 3's program prints `||w|| decreasing: True` and `SSE increasing: True` on the collinear design, for λ from 0 to 100.

## Notebook

The companion notebook is [pqML04_regularized_regression_and_capacity.ipynb](../../../../notebooks/prereq_steps/pqML04_regularized_regression_and_capacity.ipynb). Its source of truth is `pqML04_regularized_regression_and_capacity.py` in the same folder, in Jupytext percent format. It follows this lesson's order: the glossary objects, ridge on two features for any λ with its contour picture, the gradient check, weight decay converging to ridge, the uniqueness and conditioning experiment, the augmented system, the hand rows at any λ, the unit change, the quadratic and its control rows, λ chosen on validation with the weight path, the degree U-curve, bias and variance by refitting, and the λ*=σ²/β² investigation. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and followed by "What to notice". Values you can change are marked `# <- edit me`, including λ, the near-collinearity of the two columns, the noise level, the number of training points and the polynomial degrees. The notebook draws this lesson's figures live from `code/prereq_steps/figures/fML04.py` and ends with five "Try it" exercises, each with a worked answer cell that runs. Open it with `.venv/bin/jupyter lab notebooks/prereq_steps/pqML04_regularized_regression_and_capacity.ipynb` from the repository root.

## Sources

The original layer recorded the sources below on 2026-12-08. The first repair re-opened the AdamW and NumPy `lstsq` pages and checked the additional pages below on 2026-12-08; these entries retain that provenance.

- [PyTorch `Optimizer.zero_grad`](https://docs.pytorch.org/docs/2.15/generated/torch.optim.Optimizer.zero_grad.html): None “skips the step altogether”, as distinguished from an explicit zero gradient.
- [NumPy `cholesky`](https://numpy.org/doc/2.5/reference/generated/numpy.linalg.cholesky.html): returns a factor in `L * L.H`; for real matrices this is `LLᵀ`.
- The re-opened [NumPy `lstsq`](https://numpy.org/doc/2.5/reference/generated/numpy.linalg.lstsq.html) specifies a “Cut-off ratio for small singular values of a.” Numerical rank uses this relative threshold.

The first repair's boundary calculations and CPU AdamW check are recorded in its disposition (local/historical artifact omitted).

The second review's calculations, source checks and verdicts are in the second-review disposition (local/historical artifact omitted). Sources opened for this job, dated 2026-12-08:

- NumPy Developers, [NumPy 2.5 `ufunc.outer`](https://numpy.org/doc/2.5/reference/generated/numpy.ufunc.outer.html): “Apply the ufunc op to all pairs”. Used to explain the index-difference table before ML04-11.
- NumPy Developers, [NumPy 2.5 `lstsq`](https://numpy.org/doc/2.5/reference/generated/numpy.linalg.lstsq.html): “the solutions are in the K columns of x.” Used to explain the shapes and separate fits in ML04-15.
- PyTorch Contributors, [PyTorch 2.15 `AdamW`](https://docs.pytorch.org/docs/2.15/generated/torch.optim.AdamW.html): “running averages of gradient and its square”. Its algorithm gives the m_k and v_k recurrences and separate decay update used in "Adam's stored moments" and Problems 4–5.

**Primary sources**

1. scikit-learn 1.9.1, [Linear Models, section 1.1.2 Ridge regression](https://scikit-learn.org/stable/modules/linear_model.html) [the objective `min_w ‖Xw−y‖²₂+α‖w‖²₂` (the SUM convention) and "the larger the value of α, the greater the amount of shrinkage and thus the coefficients become more robust to collinearity"].
2. scikit-learn 1.9.1, [Underfitting vs. Overfitting](https://scikit-learn.org/stable/auto_examples/model_selection/plot_underfitting_overfitting.html) [polynomial degree as capacity: degree 1 "is not sufficient to fit the training samples. This is called underfitting"; "for higher degrees the model will overfit the training data, i.e. it learns the noise of the training data"].
3. Ilya Loshchilov and Frank Hutter, [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101) (ICLR 2019) [the abstract: L2 regularization and weight decay "are equivalent for standard stochastic gradient descent" when rescaled by the learning rate, "but as we demonstrate this is not the case for adaptive gradient algorithms, such as Adam"].
4. PyTorch 2.15, [torch.optim.SGD](https://docs.pytorch.org/docs/2.15/generated/torch.optim.SGD.html) [the algorithm line `g_t←g_t+λθ_{t−1}`; `weight_decay` described as "weight decay (L2 penalty) (default: 0)"].
5. PyTorch 2.15, [torch.optim.AdamW](https://docs.pytorch.org/docs/2.15/generated/torch.optim.AdamW.html) [the decoupled step `θ_t←θ_{t−1}−γλθ_{t−1}`; "weight decay does not accumulate in the momentum nor variance"; default `weight_decay` 1e−2].
6. NumPy 2.5, [numpy.linalg.cond](https://numpy.org/doc/2.5/reference/generated/numpy.linalg.cond.html) [with `p=None` the condition number uses the 2-norm "computed directly using the SVD"].
7. NumPy 2.5, [numpy.linalg.lstsq](https://numpy.org/doc/2.5/reference/generated/numpy.linalg.lstsq.html) [returns the solution, residuals, "Rank of matrix a" and singular values; "If there are multiple minimizing solutions, the one with the smallest 2-norm ||x|| is returned"].
8. NumPy 2.5, [numpy.linalg.qr](https://numpy.org/doc/2.5/reference/generated/numpy.linalg.qr.html) [mode 'reduced' (the default) returns Q of shape (M, K) and R of shape (K, N) with K=min(M, N); R is upper triangular].
9. NumPy 2.5, [numpy.vander](https://numpy.org/doc/2.5/reference/generated/numpy.vander.html) [with `increasing=True` the columns are `x^0, x^1, …, x^(N−1)`].

**Secondary sources to expand with**

- Trevor Hastie, Robert Tibshirani and Jerome Friedman, *The Elements of Statistical Learning*, 2nd edition, [free PDF from the authors' page](https://hastie.su.domains/ElemStatLearn/main.html) (corrected 12th printing, January 2017). Section 3.4.1 treats ridge regression, including the unpenalized intercept, the SVD view of Problem 3 and the effective degrees of freedom. Only the landing page was opened; the PDF link on the download page did not load in this session, so the section contents are cited from general knowledge (see Unverified).
- Wikipedia, [Ridge regression](https://en.wikipedia.org/wiki/Ridge_regression) [the closed form `(XᵀX+λI)⁻¹XᵀY`; a common positive λ added to every diagonal entry makes the positive-definite feature block’s condition number nonincreasing; this does not apply to arbitrary additions or the unpenalized intercept; the original papers: A. E. Hoerl and R. W. Kennard, "Ridge Regression: Biased Estimation for Nonorthogonal Problems", *Technometrics* 12(1), 55 to 67, 1970].

**Unverified**

- The Hoerl and Kennard (1970) paper itself: its publisher page returned HTTP 403, so the citation details come from the Wikipedia page above.
- The contents of ESL section 3.4.1 (intercept left out of the penalty, effective degrees of freedom `df(λ)=Σ d_j²/(d_j²+λ)`): stated from general knowledge; every formula used in this layer is derived and checked by a program here instead.
- The double-descent behaviour mentioned in the capacity part is quoted from the repository's tutorial chapter, not re-run here.

## Continue

Return to [ML03 feature state](ml03_features_and_owned_preprocessing.md) to trace
the units/schema behind a penalty. Later classical ML chapters will teach
task-specific model families and selection/calibration under separately reviewed
protocols. These staged hand mechanisms do not deliver those later obligations.

<!-- steps: none needed --> This section only points to the related lessons; there is no new idea in it to slow down.
