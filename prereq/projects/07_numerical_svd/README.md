# Project 07: implement numerical SVD and inspect its failure contracts

This project turns the exact mathematics of
[lesson 070](../../lessons/08_deeper_linear_algebra/070_bidiagonalization_jacobi_and_numerical_svd.md)
into a real float64 implementation. The fixed principal science has independent
results acceptance (local/historical artifact omitted): 24 declared
inputs, 96 attempts, and 909 passing gate groups. That includes 12 correctly
unresolved attempts and 8 correctly rejected range cases. The learner guide,
hand demo, and read-only portability package have independent staging acceptance
(`9abe379e76e86266afecab810c5984181975a5d5060f6b25f7a6f846b524b3c8`).
Actual canonical relocation and textbook delivery require separate publication receipts.

## Prerequisites and learning route

Start with exact orthogonality, QR and least squares in
[lesson 027](../../lessons/03_linear_algebra/027_orthogonality_least_squares_and_qr.md),
then singular directions and conditioning in
[lesson 029](../../lessons/03_linear_algebra/029_pca_conditioning_and_numerical_rank.md).
Learn rounding and finite range in
[lesson 063](../../lessons/07_scientific_python/063_floating_point_rounding_and_error.md)
and array ownership in
[lesson 064](../../lessons/07_scientific_python/064_numpy_dtypes_ownership_and_numerical_contracts.md).
Derive Householder reflections in
[lesson 067](../../lessons/08_deeper_linear_algebra/067_numerical_orthogonality_householder_qr_and_least_squares.md)
and explain uncertainty-aware rank in
[lesson 069](../../lessons/08_deeper_linear_algebra/069_singular_value_perturbations_and_uncertainty_aware_rank.md).
Then follow 070 in the textbook (not included in public edition),
the derivations below, [svd.py](svd.py), predictions before the
[hand demo](demo.py), the [fixed protocol](PROTOCOL.md),
observed report (not included in public edition), exercises and complete solutions.

You should finish able to derive one Jacobi rotation, trace both reduction
accumulators, recover wide factors with the correct shapes, and distinguish
exact theory, stored input, raw stopping, recovered-factor acceptance, and
deliberate approximation. A small reconstruction error alone is insufficient.

## Objects, shapes, and spoken notation

Let A be a real m-by-n matrix and p=min(m,n). A column is a vector in real
m-dimensional space. Its Euclidean norm is `sqrt(sum(x_i*x_i))`. The Frobenius
norm of a matrix uses the same sum over all entries. A transpose exchanges row
and column indices. The matrix product `A @ V` forms linear combinations of
A's columns; it is not entrywise multiplication.

Read `A=U Σ Vᵀ` as “A equals U times Sigma times V transpose.” The columns
of U and V are orthonormal directions: `UᵀU=I` and `VᵀV=I` in thin form.
Sigma is diagonal with nonnegative singular values. The program stores only
its p diagonal entries as a one-dimensional array `singular_values`, called s
below. Multiplying `U * s` scales column j by s_j using broadcasting.

| Input shape | Thin U | s | Thin Vt | Full U | Full Vt |
| --- | --- | --- | --- | --- | --- |
| (5,2) | (5,2) | (2,) | (2,2) | (5,5) | (2,2) |
| (2,5) | (2,2) | (2,) | (2,5) | (2,2) | (5,5) |
| (3,3) | (3,3) | (3,) | (3,3) | (3,3) | (3,3) |

For either shape mode reconstruct with `(U[:, :p] * s) @ Vt[:p, :]`.
For thin U with p<m, `UUᵀ` is a projection, not the m-by-m identity.
“Thin” retains p slots including represented zero modes; “compact” usually
retains only positive modes. This API does not return a compact variable-width SVD.
Repeated singular values allow rotations within their common subspace. A sign
flip of corresponding U and V columns also preserves A. Compare subspace
projectors or reconstruction, rather than demanding identical signed vectors.

## Two-sided reflections before code

For a nonzero active vector x, let `α=−copysign(‖x‖,x₁)` and
`v=(x−αe₁)/‖x−αe₁‖`. The reflection is `H=I−2vvᵀ`. Since vᵀv=1,
`HᵀH=I−4vvᵀ+4v(vᵀv)vᵀ=I`. Expanding v's numerator shows Hx=αe₁.
Choosing α opposite to the first stored sign adds magnitudes in x₁−α,
avoiding cancellation. The zero vector uses identity. `copysign` distinguishes
+0 and −0; either reflected target sign is valid, but the branch must be explicit.

At step k, a left reflection eliminates the column tail below the diagonal.
A right reflection then eliminates that row beyond its superdiagonal. Earlier
columns/rows already satisfy the required zeros. For every shape the target is
**upper bidiagonal**, meaning entries may remain only at `(i,i)` and `(i,i+1)`.
A wide matrix's last active row can retain its superdiagonal; a 1-by-3 matrix
may have nonzeros at (0,0) and (0,1), even though only one singular value is needed.

After all steps,

```text
B = H_last ... H_1 A K_1 ... K_last = U_leftᵀ A V_right
U_left = H_1 ... H_last,       V_right = K_1 ... K_last
A = U_left B V_rightᵀ.
```

Both accumulators are necessary. The code updates the work matrix on the left
and right, while accumulating each orthogonal factor on its right. In Python,
`2*np.outer(v, v @ block)` implements a left reflection update;
`2*np.outer(block @ v, v)` implements a right update. Here `outer` means the
matrix of all pairwise products, and the active slices extend a local reflection
by identity outside its working block. Eliminated entries are explicitly stored
as zero; reconstruction diagnostics measure the rounded departure from exact algebra.

For the hand matrix

```text
A = [[3,0,5], [4,5,0], [0,0,5]],
```

the specified exact rational route produces
`B=[[-5,5,0],[0,-3,-4],[0,0,-5]]`. The exact route has a zero active leading
entry at a later step. The float64 route can instead store a tiny negative
entry there and legitimately choose B's other signs. The approved floating
gate checks `|B|=[[5,5,0],[0,3,4],[0,0,5]]`, upper structure, both factor
orthogonalities and full reconstruction. It never snaps tiny entries to zero
to force the original signed answer. See the
sign supplement (local/historical artifact omitted).

## Derive a rotation and work it by hand

Choose old columns a,b. Their Gram quantities are
`α=aᵀa`, `β=bᵀb`, `γ=aᵀb`. A Gram matrix contains column dot products.
Apply `J=[[c,s],[-s,c]]` on the right:

```text
a' = c a − s b,       b' = s a + c b,       c²+s²=1.
a'ᵀb' = cs(α−β) + (c²−s²)γ.
```

With t=s/c, perpendicularity requires
`γ(1−t²)+t(α−β)=0`. Put d=(β−α)/2. For d≠0 use the bounded root
`t=sign(d)*γ/(abs(d)+hypot(d,γ))`; then `c=1/sqrt(1+t²)`, `s=tc`.
`hypot` computes a scaled square root of two squares. For d=0 and γ≠0,
t=1; for γ=0, identity suffices. Use independent old copies for a' and b'.
Using new a' to compute b' performs a different nonorthogonal operation.

For `a=(3,−12/5)`, `b=(4,9/5)`,

```text
α=369/25, β=481/25, γ=192/25, d=56/25,
hypot(d,γ)=200/25, t=192/256=3/4, c=4/5, s=3/5,
C=[a',b']=[[0,5],[-3,0]], raw norms=[3,5].
```

Sorting gives [5,3]. Apply that same column permutation to C and accumulated V.
Then normalize each retained positive C column to form U. Sorting only the
singular values changes which direction receives each weight and breaks A=UΣVᵀ.

## Exact contraction and the rounded stopping contract

One-sided Jacobi maintains `C=A V` in exact arithmetic; every rotation updates
C and V with the same J. The program selects a pair with maximum absolute Gram
offdiagonal, using one common matrix scale and a lexicographic tie rule. A local
pair scale is used only after selecting that pair. Using different scales to
rank pairs would change the specified maximum.

Let `O=Σ_(i≠j)(c_iᵀc_j)²`. A selected exact rotation removes two symmetric
γ² terms while preserving the sums associated with other pairs. Thus
`O'=O−2γ²`. For N≥2 columns a maximal pair has
`γ²≥O/[N(N−1)]`, giving contraction factor `1−2/[N(N−1)]`.
N=1 has no pair; N=2 removes its only pair in one exact step. The full
[lesson proof](../../lessons/08_deeper_linear_algebra/070_bidiagonalization_jacobi_and_numerical_svd.md)
constructs a joint subsequence limit of directions and scales. It does not prove
that every rounded finite iterate passes the program's stopping criterion.

The implemented stop is the maximum absolute normalized dot product between
**every positive represented column**, at most `correlation_tol=1e-12`.
Normalize each column separately before taking dot products. Forming
`γ/(‖a‖‖b‖)` can underflow its denominator. Absolute Gram products also
underflow: two 1e-200 columns may have squared products stored as zero while
their normalized correlation is about 0.7071. When the rounded maximal Gram
pivot is zero but normalized correlation is too large, stop honestly with
`zero_rounded_gram_pivot`, raw=false and accepted=false.

Why wide raw Jacobi needs care: if N nonzero columns have exact rank r<N,
normalize them and form their Gram matrix G. It has trace N and rank r;
Cauchy–Schwarz on its eigenvalues gives `trace(G²)≥N²/r`. Subtracting its
N unit diagonal squares and averaging the N(N−1) offdiagonal entries yields

```text
max_(i≠j) |u_iᵀu_j| ≥ sqrt((N−r)/(r(N−1))).
```

For wide m-by-N columns r≤m, so the ambient lower bound replaces r by m.
For a 2-by-3 all-positive iterate this is at least 1/2. The obstruction also
applies to exactly rank-deficient tall columns. A rounded invariant `C≈AV`
does not establish that C has exactly A's rank: rounded C can drift outside
A's original exact span. A heuristic rank estimate cannot justify removing modes.

## Recover tall and wide factors

For tall/square inputs use Jacobi on reduced B. If `B=Q Σ Rᵀ`, recover
`U=U_left Q`, `V=V_right R`. For **wide** input use Bᵀ, avoiding its
dimension-forced all-positive-column correlation barrier. If
`Bᵀ=Q_T Σ R_Tᵀ`, then

```text
B=R_T Σ Q_Tᵀ,       U=U_left R_T,       V=V_right Q_T.
```

R_T is m-by-m and Q_T is n-by-m in thin form. Complete Q_T to n-by-n for
full V. Direct `svd_direct` uses A or Aᵀ with the same recovery rule; it
shares the Jacobi kernel, so it is an algorithm-path control, not an independent
rotation implementation. NumPy's SVD is the separate numerical reference.

For represented-zero or deliberately discarded slots, the program tries ordered
coordinate vectors and performs two modified Gram–Schmidt passes. A residual
must exceed `16*max(rows,desired_columns)*float64_eps`. This is a numerical
completion policy, not a rank test. Retained positive directions are never
silently dropped or reorthogonalized. Failed completion or orthogonality returns
accepted=false. Transposing a wide problem does not cure all dependent positive modes.

## Scaling, approximation, and acceptance

Before reducing A, scale by s=max(abs(A)); s=0 has its own zero branch.
Locally scale vectors before squaring, using
`‖x‖=max(abs(x))*sqrt(sum((x/max(abs(x)))²))`. This avoids some premature
overflow and underflow, not every finite-range failure. For diag(1e308,1e-100),
global scaling erases the individually representable small entry and the API
raises ValueError. For a row containing two float64 maxima, the singular value
overflows even though the entries are finite; that also raises ValueError.

By default `truncate_rtol=None` discards no positive raw mode. A requested
cutoff compares **exact rational values of stored original-unit floats**:
drop a positive raw value x iff `x <= largest_raw * truncate_rtol`.
`as_integer_ratio` and integer cross-products avoid rounded quotients/products.
Equality is included; cutoff zero preserves even `nextafter(0,1)`.
This is a policy on computed stored scales, not a theorem about intended exact data.
Discarded original indices, raw scales, column arrays and Frobenius energy are retained.

For diag(4,1,.25), cutoff .25 drops 1 and .25, returning [4,0,0] while raw
scales remain [4,1,.25]. Discarded Frobenius norm is √17/4 and relative
reconstruction error is √17/√273, about 0.24954. This is an authorized
approximation, not an accurate untruncated factorization.

Normalize reconstruction by ‖A/s‖. Acceptance requires all nine source gates:
raw Jacobi convergence, successful completion, reconstruction no larger than
`recovery_rtol + discarded_relative_fro`, U and V orthogonality each within
`recovery_rtol`, both Jacobi and reduction invariants within that tolerance,
finite factors, and exact shapes. The default recovery tolerance is 1e-10.
Truncation never rescues unresolved raw convergence, even if it discards every mode.

## API and tracing the program

| Operation | Main owned outputs | Meaning |
| --- | --- | --- |
| `bidiagonalize(A)` | B, U_left, V_right, diagnostics | upper B and both recovery factors |
| `jacobi_columns(A, correlation_tol=1e-12, max_rotations=10000)` | C, V, all raw norms, history, converged/reason | raw iteration, no sorting or drops |
| `svd(A, recovery_rtol=1e-10, truncate_rtol=None, full_matrices=False)` | U, singular_values, Vt, raw/drop metadata, accepted/gates | reduced B/Bᵀ route; also accepts Jacobi settings |
| `svd_direct(A, ...)` | same recovery outputs | A/Aᵀ algorithm-path control |

Require type exactly np.ndarray, float64 dtype, finite entries, two nonempty
axes. Lists, integer/float32/complex arrays and subclasses are rejected. Numeric
tolerances accept finite nonnegative Python/NumPy real scalars excluding bool;
caps require nonnegative integers excluding bool. `full_matrices` requires an
actual Python bool, not an integer or np.bool_. Unsupported arithmetic/range
raises ValueError; numerical nonconvergence returns inspectable accepted=false.
Readonly or strided input is copied. Returned arrays are owned and do not alias A.

Trace [svd.py](svd.py) in this order: `_scaled` and `_reflector`,
`bidiagonalize`, `jacobi_rotation`, `_geometry` and `jacobi_columns`,
`_at_relative_cutoff`, `_complete_columns`, and `_svd_recover`.
`@` contracts axes, `*` rescales entries, `.copy()` allocates owned storage,
`[:, order]` permutes matching columns, and `Vt` is the returned V transpose.
Read `accepted` and `raw_jacobi_converged` before consuming the factors.

The short example below is a teaching extract, not a separately accepted
principal fixture. The complete executable [demo.py](demo.py) has independent
hand assertions and [exact-output evidence](DEMO_EVIDENCE.json).

```python
from pathlib import Path
from types import ModuleType
import hashlib
import numpy as np
project = Path("/home/learner/file.oai/projects/07_numerical_svd")
source_path = project / "svd.py"
source = source_path.read_bytes()
assert hashlib.sha256(source).hexdigest() == "7a0c730ceafd2d8c1f046f1bc10fd0e17450cd96b26a88ec94e66541959d4fb3"
module = ModuleType("project07_readme_svd")
module.__file__ = str(source_path)
exec(compile(source, str(source_path), "exec"), module.__dict__)
svd = module.svd
a = np.array([[3., 4.], [-12/5, 9/5], [0., 0.]], dtype=np.float64)
result = svd(a)
assert result["accepted"]
u, s, vt = result["U"], result["singular_values"], result["Vt"]
reconstructed = (u * s) @ vt        # approximately a; shapes (3,2)@(2,2)
```

## Execute the demo and inspect existing evidence

Using the existing environment, from the repository root:

```console
.venv/bin/python -B projects/07_numerical_svd/demo.py
.venv/bin/python -B projects/07_numerical_svd/test_svd_development.py
.venv/bin/python -B projects/07_numerical_svd/replay_portable.py
```

The demo resolves its colocated module through `Path(__file__)`, checking the
reviewed implementation hash before executing its exact bytes. No PYTHONPATH
change or implicit working-directory step is needed. From another directory:

```console
/home/learner/file.oai/.venv/bin/python -I -B /home/learner/file.oai/projects/07_numerical_svd/demo.py
/home/learner/file.oai/.venv/bin/python -I -B /home/learner/file.oai/projects/07_numerical_svd/replay_portable.py
```

`replay_portable.py` defaults to inspection: it checks the six accepted byte
hashes, copied original approval/acceptance receipts, source/plan binding, and
journal consistency without importing principal fixtures or decomposing them.
Its full `--replay` mode has independent read-only portability acceptance;
that mode compares the complete observation and never writes. Actual canonical-path
replay remains a separate publication gate.

The following accepted original staging command is retained as historical
guidance, not the canonical relocated replay command:

```console
.venv/bin/python -B staging/math/project07/experiment.py --check staging/math/project07/results.json --approval staging/math/reviews/project07-prestudy-approval.json
```

The immutable journal (not included in this public edition) has a historical `.json` filename but
contains 368 newline-delimited hash-chained JSON events, not one JSON document.
Use `experiment.read_record(path)` to validate it and obtain the final observation.
The initial `--write` was authorized and executed once; it refuses existing output.
No new write, seed search, retune or result replacement is part of these instructions.
Exact runtime-bound replay and finite mathematical acceptance are distinct checks.
See [the historical relocation plan](PUBLICATION_MAPPING.md) for receipt-path
provenance. The canonical read-only replay command, after publication clearance, is:

```console
.venv/bin/python -B projects/07_numerical_svd/replay_portable.py --replay
/home/learner/file.oai/.venv/bin/python -I -B /home/learner/file.oai/projects/07_numerical_svd/replay_portable.py --replay
```

These commands require the byte-identical accepted package and matching runtime.
They never authorize a new principal write or retune.

## Exercises

1. Give thin/full factor shapes for (5,2) and (2,5). Is thin UUᵀ identity?
2. Derive HᵀH=I and Hx=αe₁. Why choose α opposite to x₁? What if x=0?
3. Explain both accumulator product orders and reconstruct the hand matrix.
4. Derive the pair perpendicularity equation, then t,c,s,C for the rational pair.
5. Explain exactly why using updated a' to calculate b' is incorrect.
6. Prove O'=O−2γ² and the maximal-pair contraction. Does it prove rounded stopping?
7. Derive the 2-by-3 correlation bound and its rank-deficient tall extension.
8. Derive the wide Bᵀ factor swap with dimensions, including full V completion.
9. Compute raw/returned scales and discarded error for diag(4,1,.25) at cutoff .25.
10. Explain why smallest_subnormal/2 is a dangerous zero-cutoff test. Repair it.
11. Classify cap-zero, zero-rounded-Gram, global-scaling-loss, and restoration-overflow cases.
12. Design an ownership and evidence audit. What can two agreeing float64 methods establish?

## Full worked solutions

1. For (5,2), thin U=(5,2), s=(2,), Vt=(2,2); full U=(5,5), Vt=(2,2).
   For (2,5), thin U=(2,2), s=(2,), Vt=(2,5); full U=(2,2), Vt=(5,5).
   Thin UUᵀ is rank-2 projection for the tall case, not I₅. The wide thin U
   is square and orthogonal, so UUᵀ=I₂ in exact arithmetic.
2. Expand `(I−2vvᵀ)²` using vᵀv=1 to get I. With unnormalized w=x−αe₁,
   `wᵀx=‖x‖²−αx₁` and `wᵀw=2(‖x‖²−αx₁)` when α²=‖x‖².
   Hence subtracting `2w(wᵀx)/(wᵀw)` gives αe₁. Opposite signs avoid a
   first-entry cancellation; x=0 is skipped rather than divided by its norm.
3. Invert `H_last...H_1` by reversing its order, since each H is its own
   inverse. Thus U_left=H_1...H_last. The right product is V_right=K_1...K_last;
   multiply B by its transpose on the right to cancel it. Omitting either
   factor leaves the matrix in changed coordinates and fails reconstruction.
4. Expanding a'ᵀb' gives `cs(α−β)+(c²−s²)γ`. Divide by c² to get the
   stated quadratic. The displayed α,β,γ yield d=56/25 and t=3/4,
   c=4/5,s=3/5. Direct multiplication yields a'=(0,−3), b'=(5,0),
   norms [3,5]. Permute both directions and scales to obtain [5,3].
5. The wrong b is `s(ca−sb)+cb=sca+(c−s²)b`, instead of `sa+cb`.
   It applies neither the intended J nor an orthogonal transform. For the
   hand pair, wrong a=(0,−3), wrong b=(3.2,−.36), giving dot product 1.08.
6. Orthogonal mixing preserves squared contributions with all other columns;
   selected offdiagonal γ appears twice and is eliminated, so the energy
   decreases by 2γ². The maximum is at least O/[N(N−1)]. Rounded zero pivots,
   underflow, dependence and weak normalization are outside this exact argument.
7. N=3,m=2 gives sqrt((3−2)/(2(3−1)))=1/2. Generally use exact rank r<N
   in the trace/Cauchy–Schwarz proof. For exactly dependent tall columns this
   remains positive. Approximate C≈AV cannot transfer the exact input rank.
8. Transpose `Bᵀ=Q_TΣR_Tᵀ` to get `B=R_TΣQ_Tᵀ`. Multiply by both
   reduction factors: U_left R_T is m-by-m and V_right Q_T is n-by-m.
   For full V extend Q_T to n-by-n; keep only its first p=m columns in reconstruction.
9. Ratios are 1,.25,.0625. Equality drops the last two, so returned [4,0,0]
   while raw remains [4,1,.25]. Discarded norm is sqrt(1+1/16)=√17/4;
   total norm √(16+1+1/16)=√273/4. Relative error is √17/√273.
10. The mathematical ratio is positive but rounds to zero, falsely satisfying
    a zero cutoff. Convert stored x, reference and cutoff to integer ratios;
    compare cross-products exactly. A zero right side cannot include positive x.
    A positive authorized cutoff may still deliberately discard that tiny mode.
11. Cap-zero and zero-rounded-Gram return raw=false/accepted=false, retaining
    candidate factors and all scales. The former exhausts a declared budget;
    the latter has poor normalized geometry despite zero absolute Gram products.
    Scaling loss and unrepresentable restored norm raise ValueError before an
    accepted factorization. All four are retained expected observations, not retries.
12. Preserve a caller backing array, test readonly strided views and nonaliasing,
    and compare original versus postcall input hashes for every fresh attempt.
    Validate source/plan/receipt/runtime hashes and every journal event before
    exact replay. Use hand answers, an independent algorithm, and executed wrong
    controls. Agreement is evidence on these stored inputs; it proves neither
    universal convergence nor exact rank or all-range relative accuracy.

## Checkpoint

Derive the rational rotation unaided; explain wide recovery and completion;
predict which gate rejects each wrong control; and explain why all 909 groups
can pass while 20 attempts do not yield accepted factors. Distinguish raw scales
from authorized returned approximations and explain the exact zero-cutoff fix.
Inspect the report (not included in public edition) and independent acceptance (local/historical artifact omitted)
before trusting a recorded claim. General PCA, broad numerical stability theorems,
performance benchmarking and future project studies retain separate scope.

## Canonical publication evidence

The canonical execution receipt (not included in public edition) binds actual root/external hand-demo commands and the complete read-only replay. Independent copy/log review (not included in public edition) and actual desktop source/code/report/protocol/navigation review (not included in public edition) accept the separate canonical delivery scope. The fixed protocol and archived proposal retain their original DEVELOPMENT/pending wording as history; this later acceptance does not alter their bytes, selection, stopping rules or observations. Return to the textbook project path (not included in public edition).
