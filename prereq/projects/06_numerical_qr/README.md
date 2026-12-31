# Project 06: numerical orthogonality and handwritten Householder QR

This project turns the exact projection geometry of
[lesson 027](../../lessons/03_linear_algebra/027_orthogonality_least_squares_and_qr.md)
into a real float64 program. It implements reflections, factorization, a
triangular solve, and least squares. It measures what survives rounding, with
independent hand calculations and NumPy implementation comparisons. All code
uses the existing course environment; no extra installation is needed.

## Prerequisites and learning route

First derive least squares and exact Gram–Schmidt in lesson 027, then explain
conditioning in [lesson 029](../../lessons/03_linear_algebra/029_pca_conditioning_and_numerical_rank.md).
Read [lesson 063](../../lessons/07_scientific_python/063_floating_point_rounding_and_error.md)
for rounding, cancellation, and finite range, and
[lesson 064](../../lessons/07_scientific_python/064_numpy_dtypes_ownership_and_numerical_contracts.md)
for ndarray shape, dtype, ownership, and explicit tolerances. Follow
lesson 067 in the offline textbook (not included in public edition),
its orthogonality/sign experiments, this guide's derivations, the handwritten
implementation, prediction before execution, [the fixed protocol](PROTOCOL.md),
observed evidence (not included in public edition), then the exercises below. The complete
[lesson source](../../lessons/08_deeper_linear_algebra/067_numerical_orthogonality_householder_qr_and_least_squares.md)
preserves the proofs and worked solutions behind the visual experiments.

You should finish able to derive a reflection, explain why its sign matters,
trace each trailing-block update, distinguish thin Q from a square orthogonal
matrix, solve a full-column-rank least-squares problem, and explain why a tiny
reconstruction error can coexist with very poor orthogonality. You must also
state the numeric range and rank-policy restrictions before trusting a solve.

## Objects, shapes, and spoken notation

A is a real m-by-n matrix; its columns are directions in real m-dimensional
space. An orthogonal square matrix H satisfies HᵀH=I, so it preserves dot
products and lengths in exact arithmetic. An orthonormal-column matrix Q
instead satisfies QᵀQ=I_k. The product QQᵀ projects onto its column space;
when k<m it is not the m-by-m identity.

Read `A=QR` as “A equals Q times R,” and mean that R gives each input column's
coordinates along Q's orthonormal directions. Read `H=I−2vvᵀ/(vᵀv)` as “identity
minus twice v outer v divided by v dot v,” with the restriction v≠0. The
**outer product** vvᵀ has entry v_i v_j. Read `Rθ=Qᵀb` as “R theta equals Q
transpose b”: the target b is expressed in Q's column coordinates before
solving for coefficients θ. `Q.T @ b` contracts the row coordinate; it does
not select b's first n entries.

The implementation returns thin factors with k=min(m,n): Q.shape=(m,k),
R.shape=(k,n). For tall matrices k=n; for wide matrices k=m. Wide QR is
supported, but wide least squares is rejected: this project does not teach or
implement a minimum-norm underdetermined solve.

## Reflection proof before code

For a nonzero vector v, define P=vvᵀ/(vᵀv). Multiplying gives Pᵀ=P and
P²=P, since the middle factor vᵀv cancels its nonzero denominator. Thus

```text
HᵀH = (I−2P)(I−2P) = I−4P+4P² = I.
```

For a vector z perpendicular to v, Pz=0 and Hz=z. For z=cv, Pz=z and
Hz=−z. This explains the name **reflection**: the component along the normal
direction v changes sign and every perpendicular component stays fixed.
This is a proof about real arithmetic. A stored float64 H only approximately
satisfies these identities after rounding.

To eliminate the tail of a nonzero x∈ℝᵖ, choose a scalar α with |α|=‖x‖₂
and set v=x−αe₁. Here e₁=(1,0,...,0)ᵀ. If v≠0, expand

```text
vᵀx = ‖x‖²−αx₁ = α²−αx₁,
vᵀv = ‖x‖²−2αx₁+α² = 2(α²−αx₁).
```

Consequently 2(vᵀx)/(vᵀv)=1 and Hx=x−v=αe₁. Choosing
α=−sign(x₁)‖x‖, with sign(0)=+1, makes |v₁|=|x₁|+‖x‖, avoiding subtraction
of close positive magnitudes. The program uses `math.copysign` and also
handles negative signed zero; either zero sign gives a valid stable
reflection. A zero x is skipped because there is no tail to eliminate and
normalizing v=0 would divide by zero.

For x=(3,4), α=−5 and v=(8,4). Normalizing gives v̂=(2,1)/√5, so
H=I−2v̂v̂ᵀ=[[-3/5,−4/5],[−4/5,3/5]]. Direct multiplication gives
Hx=(−5,0). For a one-column A, Q is H's first column (−3/5,−4/5)ᵀ and
R=(−5); QR restores (3,4)ᵀ. The negative diagonal is harmless.

For x=(1,10⁻¹²), float64 can round ‖x‖ to 1. Choosing α=+1 produces
v=(0,10⁻¹²), which flips only the tail and fails to eliminate it. Choosing
α=−1 produces v=(2,10⁻¹²), retaining the dominant first entry and a useful
reflection. This is cancellation in the construction of an algorithm, not
evidence that the mathematical QR factorization does not exist.

## Scaled norms and finite range

For s=max_i|x_i|>0,

```text
‖x‖₂ = s √Σ_i (x_i/s)².
```

Each scaled magnitude is at most one. For (3·10²⁰⁰,4·10²⁰⁰), direct squares
overflow although the correct norm 5·10²⁰⁰ is finite. Scaling makes the squares
9/16 and 1, and restores 4·10²⁰⁰·5/4. For (3·10⁻³⁰⁰,4·10⁻³⁰⁰), direct
squares underflow, while the same scaling returns 5·10⁻³⁰⁰. Scaling does not
make an unrepresentable true norm finite: (1.7·10³⁰⁸,1.7·10³⁰⁸) is rejected.

`householder_qr` first scales the entire matrix by max(abs(A)). Each active
column is additionally scaled before constructing its reflection. This
protects the small fixture updates from premature overflow. It also has a
limit: for diag(10³⁰⁸,10⁻¹⁰⁰), dividing the second entry by10³⁰⁸ underflows
to zero. QR loses that individually representable input entry, and the scaled
reconstruction diagnostic also hides its discrepancy. The report preserves
this case. The program allows underflow; it does not promise coordinatewise
accuracy over arbitrary dynamic ranges. NumPy's numerical reference is not a
certificate of such a promise either.

## Why the block algorithm gives QR

At step j, act on rows j through m−1. Extend the local reflection by identity
on earlier rows; call this square matrix H_j. It leaves earlier processed
columns unchanged, because their tails are already zero. After k steps,

```text
R_full = H_(k−1) ... H_1 H_0 A,
Q_full = H_0 H_1 ... H_(k−1),
A = Q_full R_full.
```

Every H_j is symmetric and its own inverse. Reversing the product when
inverting is essential. The implementation updates work by left multiplying
the reflection and updates Q_full by right multiplying it. Its lines
`work[j:,j:] -= 2*outer(v,v@work[j:,j:])` and
`q[:,j:] -= 2*outer(q[:,j:]@v,v)` implement these two different contractions.
The vector v is already unit length. The active slices encode the identity
blocks rather than constructing each full H_j explicitly.

For a tall A, the bottom m−n rows of R_full are zero, so dropping those rows
and the last m−n columns of Q_full preserves A=QR. For a wide A, k=m and no
Q columns are dropped; R is upper trapezoidal. An upper **trapezoidal** matrix
has zeros where row index exceeds column index, even when it is not square.
Dependence can produce zero diagonals; it does not prevent QR. The stored
tail is explicitly set to zero after each reflection, expressing the ideal
elimination invariant while reconstruction measures the actual discrepancy.

This teaching implementation explicitly stores the full m-by-m Q. For tall
matrices its Q updates cost O(m²n), beyond the O(mn²) trailing-factor work,
and its storage includes O(m²). Production QR commonly stores reflectors and
applies them as needed. No performance comparison is made here.

## Derive least squares and solve it

For full-column-rank tall A=QR, Q has n orthonormal columns and square R is
invertible. Write b=QQᵀb+(I−QQᵀ)b. The second term is perpendicular to the
first and to every Qz. Pythagoras gives

```text
‖b−QRθ‖² = ‖Qᵀb−Rθ‖² + ‖(I−QQᵀ)b‖².
```

The second term does not depend on θ; the first is minimized to zero by
Rθ=Qᵀb. The solution is unique because R is invertible. With residual
r=b−Aθ, the geometric condition is Aᵀr=0. This proof avoids forming AᵀA.
The normal equations have condition number κ₂(A)² for full column rank,
because their eigenvalues are squares of A's singular values; lesson029
supplies these singular-value definitions. QR avoids that squaring in the
solve, although conditioning of the original problem still matters.

For R=[[r₀₀,r₀₁],[0,r₁₁]], **backward substitution** first computes
θ₁=c₁/r₁₁, then θ₀=(c₀−r₀₁θ₁)/r₀₀. Generally
θ_i=(c_i−Σ_(j>i)r_ijθ_j)/r_ii, in descending i order. The loop invariant is
that all entries used from θ's tail have already been solved. The program
scales R and b before these computations and rescales θ afterward. It
rejects a rescaling ratio that overflows or rounds to zero; even a finite
mathematical answer may lie outside this chosen intermediate-range contract.

## Work the regression independently

Let A=[[1,0],[1,1],[1,2]] and b=(1,2,2)ᵀ. Choose the convenient exact basis
q₁=(1,1,1)/√3, q₂=(−1,0,1)/√2. Then

```text
R = [[√3,√3],[0,√2]],    Qᵀb = (5/√3,1/√2).
```

The last equation gives θ₂=1/2, and the first gives θ₁=5/3−1/2=7/6.
The fitted vector is (7/6,5/3,13/6), residual
(−1/6,1/3,−1/6), and squared residual is 1/6. The residual sums to zero and
its dot product with (0,1,2) is zero, exactly the two normal-equation
conditions. The implementation may choose different Q column signs and
matching R row signs; coefficient θ and fitted outputs must agree.

## Classical versus modified Gram–Schmidt

Both methods are mathematically identical with exact orthonormal previous
columns. Classical GS computes r_ij=q_iᵀa_j from the original a_j and then
subtracts all r_ij q_i. Modified GS repeatedly computes r_ij=q_iᵀv from the
current residual v and subtracts that projection immediately. Once rounding
has made previous q_i slightly nonorthogonal, the operands and rounded
projections differ. Neither method here repeats projections to repair that
loss; **reorthogonalization** would be an additional pass.

The declared Lauchli matrix has first row all ones and lower block 10⁻⁸I₈.
Its columns share a dominant first entry and differ only in small tails.
Directly AᵀA=J+ε²I, where J is the8-by-8 all-ones matrix. The unit all-ones
direction has eigenvalue8+ε², while its seven perpendicular directions have
eigenvalue ε². Thus κ₂(A)=√(8+ε²)/ε≈2.8284·10⁸. Float64 can lose ε² when
forming the diagonal 1+ε² of AᵀA. Forming normal equations can therefore
destroy information that is still present in A's stored small tails.

On this fixed input classical GS reconstructs A closely yet loses mutual
orthogonality dramatically. Modified GS improves orthogonality, and
Householder retains orthogonality near float64 rounding scale. These are
measured finite results; this guide does not prove general method error
bounds or assert the ordering for every input and implementation.

## Diagnostics and acceptance are different claims

The factorization diagnostics are Frobenius norms (square root of the sum
of squared entries): E_o=‖QᵀQ−I‖_F and E_r=‖A−QR‖_F/‖A‖_F. The
program scales A and R before forming E_r. For A=0 the relative ratio is
undefined, so it uses absolute ‖QR‖_F instead; correct zero factors give zero.

Least squares records E_b=‖r‖₂/‖b‖₂ and normalized stationarity
E_s=‖Aᵀr‖₂/(‖A‖_F‖r‖₂), computing the contraction from individually scaled
A and r. For exact r=0 it defines E_s=0; with b=0, r=0 it defines E_b=0.
If b=0 but r≠0, E_b is undefined and rejected. A near-zero residual can make
the angular E_s large relative to its tiny denominator, so this experiment
gates it on the inconsistent hand regression with a substantial residual,
not universally on every exact-fit fixture. E_b measures fit quality, not
algorithm correctness: noisy data may have a large unavoidable residual.

Low E_r says stored factors multiply close to A in one aggregate scale. It
does not say Q is orthonormal, all small coordinates are retained, R is
invertible, or the solution's forward error is small. Low stationarity is
also weaker than correct coefficients on a poorly conditioned problem.
Independent expected coefficients and the wrong controls make these gaps
visible. The protocol declares tolerances before its review-amended replay and
retains a separate review amendment for the discovered range defect.

## Rank is a policy here

The solver rejects |R_ii|/max|R| <= max(m,n)·eps by default, where
eps=2⁻⁵² is float64's spacing above one. This is an unpivoted diagonal
heuristic. It rejects a zero matrix and the declared dependent fixture;
it is not a proof of algebraic rank or a singular-value threshold. For
diag(1,10⁻¹⁸), it rejects even though the exact matrix is invertible. Rescaling
the second column to one changes the decision without changing exact rank.
Users may request rank_rtol=0 to reject only zero stored pivots, accepting
greater sensitivity; that choice does not restore information already lost
to input rounding, global underflow, or a poor numerical factorization.

## Run, inspect, and trace the Python

Run from the course root:

```bash
.venv/bin/python -B projects/06_numerical_qr/experiment.py --check
.venv/bin/python -B projects/06_numerical_qr/test_qr.py
```

`qr.py` holds
the implementation; `experiment.py` calls NumPy reference algorithms only
for comparisons; `test_qr.py` checks contracts, ownership, hand values,
independent solves, rejected ranges, evidence tampering, and external-directory
execution. results.json (not included in this public edition) preserves values and source hashes.
`--check` recomputes and compares the entire saved record and returns a
nonzero status on a mismatch. It never overwrites evidence.

Predict this computation before executing the [complete example script](demo.py).
From the repository root, run:

```console
.venv/bin/python -B projects/06_numerical_qr/demo.py
```

The script lives beside `qr.py`, so Python resolves the displayed `from qr`
import without a `PYTHONPATH` change or an implicit working-directory step.
From any other directory, use the absolute interpreter and script paths:

```console
/home/learner/file.oai/.venv/bin/python -B /home/learner/file.oai/projects/06_numerical_qr/demo.py
```

The script performs these visible operations, then asserts the hand-derived
coefficients, residual, squared error and factorization diagnostics using the
accepted numerical tolerances. NumPy's printed float representation is
illustrative, not a universal exact stdout fixture. This example replay is
separate from the source-hashed frozen experiment above.

```python-stage
import numpy as np
from qr import householder_qr, least_squares, qr_metrics
a = np.array([[1., 0.], [1., 1.], [1., 2.]])
b = np.array([1., 2., 2.])
q, r = householder_qr(a)
theta = least_squares(a, b)
print(q.shape, r.shape)   # (3,2), (2,2)
print(theta)             # approximately [7/6,1/2]
print(qr_metrics(a, q, r))
```

Interpret the dots and operators: `.shape` describes axis counts; `.copy()`
allocates owned storage; `@` contracts coordinates; `np.outer` builds the
rank-one matrix update; `*` rescales entries. The factorizer reads caller
arrays, copies them, and mutates its own work buffers. It accepts read-only
and noncontiguous inputs without writing through them. It requires type exactly
np.ndarray and rejects masked/matrix subclasses, lists, float32, integers,
complex arrays, empty axes, and nonfinite inputs rather
than silently converting the mathematical problem.

## Mental model and translation practice

Think of successive reflections as changing coordinates while preserving
real lengths. Each stage aligns the current column with the next coordinate
axis; the zeros express a growing triangular constraint. This mental model
explains the exact factorization, but a floating-point implementation only
approximately preserves lengths and may lose tiny coordinates.

Translate “remove a column's component in the current direction” into
v←v−q(qᵀv), then into `v -= q * (q @ v)`. Translate “map a target into the
orthonormal column coordinates” into c=Qᵀb and `c = q.T @ b`. Repair these
sentences: “Q has an inverse because QᵀQ=I”; “the residual is small so the
coefficients are accurate”; “all finite inputs guarantee a finite solution”;
and “a rank threshold measures exact dependence.” Explain the missing shape,
conditioning, range, or policy assumption in each repair.

## Exercises

1. For x=(3,4), derive α,v,v̂,H,Hx and a one-column QR. Verify H²=I.
2. For x=(1,10⁻¹²), explain the harmful sign choice and compute the first
   entry of v under each choice. What changes for x=(−1,10⁻¹²)?
3. Derive the scaled norm of (3·10²⁰⁰,4·10²⁰⁰) without squaring either large
   input. Does scaling guarantee correctness for diag(10³⁰⁸,10⁻¹⁰⁰)?
4. Give thin Q and R shapes for A shapes (5,2), (2,5), and (3,3). State
   which corresponding least-squares problems this solver accepts.
5. Solve the three-observation regression by QR, calculate its residual,
   squared error, and relative residual, and check Aᵀr=0 by hand.
6. Explain why the product order for Q reverses the left-reflection product
   defining R. What fails if Q's columns are reversed while R stays fixed?
7. For the declared Lauchli A, derive AᵀA's eigenvalues and κ₂(A). Prove
   that b=(0,ε,−ε,0,...,0) has unique exact coefficient (1,−1,0,...,0).
8. Compare classical and modified GS's projection operands. Can a small
   reconstruction error establish that an obtained Q is orthonormal?
9. For diag(1,10⁻¹⁸), compute the default rank ratio and threshold, then
   change the second column scale. Explain the different decisions. What
   does allowing rank_rtol=0 establish?
10. Design an ownership and evidence audit. Include read-only slices,
    source changes, wrong answers, and an external-working-directory run.

## Full worked solutions

1. ‖x‖=5; α=−5, v=(8,4), ‖v‖=4√5, v̂=(2,1)/√5.
   H=[[-3/5,−4/5],[−4/5,3/5]], Hx=(−5,0). Squaring gives diagonals
   (9+16)/25=1 and off-diagonals12/25−12/25=0. Q=(−3/5,−4/5)ᵀ,
   R=(−5), so QR=(3,4)ᵀ. These are exact rational checks of the geometry.
2. Rounding the norm to1, α=+1 yields v₁=0 and a direction that only flips
   the tiny tail. α=−1 yields v₁=2. For negative first entry, use α=+1 and
   v₁=−2; choosing α=−1 causes v₁=0. The stable rule chooses the opposite
   sign to x₁, so the first difference adds magnitudes in both cases.
3. s=4·10²⁰⁰, scaled vector=(3/4,1), norm factor = √(9/16+1)=5/4, so the
   restored norm is 5·10²⁰⁰. No large square is formed. For the diagonal
   matrix the scaled second entry is10⁻⁴⁰⁸ and rounds to zero. A finite
   true entry may therefore be lost by a global scaling operation; the
   experiment records that limitation and its misleading aggregate metric.
4. The respective (Q,R) shapes are ((5,2),(2,2)), ((2,2),(2,5)), and
   ((3,3),(3,3)). The first and third least-squares shapes are allowed
   provided the rank/range policies pass and b has shape (5,) or (3,).
   The wide case is rejected. Shape alone does not ensure independent
   columns. In the tall case QQᵀ has shape (5,5) and rank 2, so it is not I₅.
5. Use the displayed Q,R: √2 θ₂=1/√2 gives θ₂=1/2; √3(θ₁+θ₂)=5/√3
   gives θ₁=7/6. Residual=(-1/6,1/3,-1/6), with square sum1/6 and norm
   1/√6. Since ‖b‖=3, relative residual=1/(3√6)≈0.1360827635.
   Its sum is 0 and (0,1,2) dot r=1/3−2/6=0. Thus stationarity is exact
   in real arithmetic despite a nonzero residual; the data do not lie on
   a line, and the nonzero residual is the best achievable fit error.
6. R=H_last...H₀A; multiply by its inverse product H₀...H_last because
   H_j⁻¹=H_j. This is Q. Reversing Q's column order preserves its column
   orthogonality but changes which basis vector each fixed row of R weights.
   To preserve QR one must permute R's rows correspondingly. The wrong
   control omits that matching row permutation and fails reconstruction.
7. AᵀA=J+ε²I. J times the all-ones vector is8 times that vector, while
   any vector with zero entry sum is sent to zero. Eigenvalues are
   8+ε² once and ε² seven times; singular values are their positive square
   roots. The condition ratio is√(8+ε²)/ε. For θ=(1,−1,0,...,0), its sum
   is 0 and εIθ supplies exactly the declared small tail, so Aθ=b. The
   lower identity block with ε≠0 implies A has independent columns; thus
   this exact zero-residual solution is unique. Floating-point forward
   coefficient accuracy is a separate experiment, gated at 10⁻⁶ here.
8. Classical uses q_iᵀa_j for all previous i; modified uses q_iᵀv where v
   has already had earlier projections removed. In exact arithmetic q_i's
   mutual orthogonality makes them equal. In rounded arithmetic the
   operands differ. No: the reported classical result has reconstruction
   below 10⁻¹³ but orthogonality error greater than 3. Independent metrics
   must check both claims, and the wrong reconstruction-only control
   demonstrates their logical separation on the predeclared fixture.
9. The diagonal ratio for the second pivot is10⁻¹⁸; threshold is
   2·2⁻⁵²≈4.44089·10⁻¹⁶, so rejection occurs despite nonzero determinant.
   Scaling column two by10¹⁸ gives I₂, ratio1 and acceptance, with the
   same algebraic rank. Threshold zero establishes only that stored
   diagonal pivots are nonzero under this unpivoted procedure. It does not
   bound sensitivity, prove the input's intended exact rank, or restore
   information lost earlier. For rejected problems this project returns
   an exception, not a minimum-norm or regularized substitute.
10. Save the entire caller backing array, pass a read-only noncontiguous
    slice, and compare the backing array afterward. Check that returned
    Q,R,θ do not overlap caller storage. Derive small expected values by
    hand and compare a different NumPy algorithm; include a deliberately
    permuted Q with unchanged R and require failure. Hash implementation,
    tests, experiment, and protocol; reject changed hashes or runtime before
    accepting saved values. Launch the experiment from a temporary external
    directory, require return code zero and empty stderr, parse JSON, and
    compare with the saved record. A complete trace demonstrates these
    declared cases; it does not prove every future input is correctly handled.

## Checkpoint

Derive the reflection and hand fit unaided, explain the shapes and both
matrix-product orders, predict which checks reject every wrong control,
and describe the range and rank limitations in your own words. Explain why
the observed Lauchli result teaches a rounding failure that the exact
Gram–Schmidt proof cannot rule out. Then inspect the source hashes and run
the evidence check before accepting the report. Numerical SVD/eigenvalue
algorithms, pivoted QR, general rank thresholds, general PCA, and broad
backward-error proofs remain future mathematics work.

Observed report (not included in public edition) · [Protocol](PROTOCOL.md) · [Source](qr.py) ·
[Experiment](experiment.py) · [Tests](test_qr.py)
