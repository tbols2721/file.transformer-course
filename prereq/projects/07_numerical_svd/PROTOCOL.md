# Project 07 numerical SVD — DEVELOPMENT draft protocol

Prepared 2026-10-04. **Not approved, not frozen, and not authorization for the
principal study.** Hand calculations and named unit checks are implementation
development, not a results/report artifact. This draft records the verified
brief SHA-256 `2a0c4305f3960187a259c638cf2b964bf4c03e5f970aaf5b81586a4c67767962`.
The verified mandatory wide-policy supplement is
`staging/math/reviews/070_PROJECT_WIDE_ROUTE.md`, SHA-256
`207524af461b8e3de44e72f7ff72c899fc8b82cdf2e3711adf2fef2b52079c3f`.
Both the unchanged brief and this supplement bind the development contract.
Independent protocol acceptance remains required before freezing or executing
the principal study.

Additional verified guidance is bound without editing those original notes:

- `staging/math/reviews/070_PROJECT_RANK_OBSTRUCTION.md`:
  `55916b3f6752c080ec66aad33e39dd87c1a4ca46c702dcb3b949b9e0ffc077eb`.
- `staging/math/reviews/PROJECT07_PROTOCOL_DRAFT_REVIEW.md`:
  `ada519901e663681225b6e0ec4fcaa4f47f83f4d0a958ca2f389dd9c54339f75`.
- `staging/math/reviews/070_PROJECT_SIGN_BRANCH.md`:
  `2090054b54f4fd395c9e69869f93fe4e72a30a1e88112b955c38f516e7ce2f5d`.

The construction source, `fixtures.py`, specifies the final 24 ordered
principal inputs. It has not been used to execute a principal decomposition.
This is a concrete freeze candidate, still awaiting independent source/protocol
acceptance. Do not change its gates to conceal a principal failure.

## Scope and representation

Implement real CPU float64 upper-bidiagonal reduction, capped maximal-pivot
one-sided Jacobi, and factor recovery without using NumPy's decomposition
algorithms. NumPy supplies array operations; `np.linalg.svd` is a separately
implemented float64 development/reference route, never the implementation.
Accept only type exactly `np.ndarray`, dtype exactly float64, finite entries,
two nonempty axes. Reject subclasses, complex/integer/float32 arrays, Boolean
numeric settings, invalid shapes/settings, and nonfinite arithmetic. Inputs and public
outputs are owned copies, including read-only or strided caller arrays.

Use global max-absolute scaling before reductions. A nonzero stored component
erased by scaling is a range-loss rejection; neither aggregate reconstruction
nor an effective-rank threshold may hide it. Use locally scaled reflector
vectors and norms. Restored output/scales that overflow or erase a positive
scaled quantity fail explicitly. This is a conservative finite-range interface,
not a guarantee to decompose every finite float64 matrix accurately.

## Implemented candidate API and inspectable metadata

`bidiagonalize(a)` returns a dictionary with owned `B`, `U_left`, `V_right`,
`input_scale`, and diagnostics. All shapes use **upper** bidiagonal B, even wide
inputs. Reconstruction is `a ≈ U_left @ B @ V_right.T`. U_left and V_right
accumulate transformations on their right. At zero leading entry use
`math.copysign`, including its negative-zero semantics; the zero active vector
uses the identity. Store the analytically eliminated entries as exact zeros.
Report structural, relative reconstruction and both orthogonality defects.

`jacobi_columns(a, *, correlation_tol=1e-12, max_rotations=10000)` returns owned
`C`, `V`, all raw norms in original units, scaled C/norm metadata, actual plane
rotation count/history, and a **raw Jacobi convergence flag/reason**. Its invariant
is `C ≈ a @ V`. It does not sort, drop, or reclassify positive raw columns.
Nonnegative finite tolerance and a nonnegative integer cap are required. A
rotation is one pair transformation, not one sweep.

`svd(a, *, correlation_tol=1e-12, max_rotations=10000,
recovery_rtol=1e-10, truncate_rtol=None, full_matrices=False)` is implemented
under the resolved mandatory supplement. Return owned `U`, `singular_values`, `Vt`
and explicit recovery metadata. Thin shapes are `(m,p)`, `(p,)`, `(p,n)`,
p=min(m,n); full U and Vt are `(m,m)` and `(n,n)`. Deliberate truncation
keep raw scales separately and use explicitly zeroed *returned* scales, with
every dropped index/value and discarded-column Frobenius energy reported.
No heuristic effective-rank threshold silently modifies the raw factorization.
Raw Jacobi convergence and acceptance of recovered factors are separate fields;
the following concrete acceptance rule awaits independent approval.

`svd_direct` has the same settings and recovery contract but bypasses
bidiagonalization, using A/A.T. It is an algorithm-path control sharing Jacobi
arithmetic, not an independent implementation of the rotation kernel.

Numeric tolerances accept Python int/float and NumPy integer/floating scalars,
excluding Python/NumPy bool. Conversion must yield a finite nonnegative Python
float; huge Python integers fail with ValueError rather than leaking
OverflowError. Caps accept nonnegative Python/NumPy integers only, excluding
bool. `full_matrices` instead requires type exactly Python bool; integers and
`np.bool_` are rejected. `truncate_rtol=None` disables all positive-scale drops.

When requested, truncation drops a positive restored original-unit raw scale
iff its exact stored-float value is **<= largest restored original-unit raw
scale * truncate_rtol**, including equality. Interpret the product and comparison
as exact rational arithmetic on those finite stored floats, not a rounded
float64 product or quotient. Convert each Python float with `as_integer_ratio`
and compare integer cross-products. Thus cutoff zero preserves every positive
raw scale, including the smallest subnormal; positive cutoffs also avoid rounded
quotient equality and product overflow/underflow. The saved original-unit
reference scale and cutoff define the threshold. This decision concerns computed
stored scales, not a guarantee of exact input singular values. The zero-input
branch has no positive scales to drop. Returned
S keeps length p and explicitly zeroes the authorized dropped entries; raw
scales, sorted raw scales, original indices, and discarded column arrays remain
separate. Represented zero modes are recorded separately from positive drops.

### Pre-study development correction: subnormal truncation boundary

The independent primary reviewer found that the earlier 19-method development
suite missed a truncation defect. For a 5x2 matrix with orthogonal columns
`(1,1,1,1,0)` and `(0,0,0,0,nextafter(0,1))`, direct Jacobi recovers stored raw
scales `[2,5e-324]`. The old rounded quotient `5e-324/2` underflowed to zero,
so `truncate_rtol=0` incorrectly returned `[2,0]`, recorded a positive drop,
and accepted the approximation. That behavior was a bug, not an authorized
zero-cutoff approximation, and the earlier unit pass did not validate it.

Before any principal study, replace the quotient decision with the exact
stored-float comparison above. Two new development methods check the exact
zero/subnormal cutoffs, strict/equality boundaries including a rounded quotient
false equality, and overflowing-product controls; the reviewer's matrix and its
transpose exercise direct thin/full recovery with no cutoff, zero cutoff, and
a deliberately positive subnormal cutoff. Zero cutoff now returns both positive
scales and no discarded modes; the positive cutoff reports the intentional tiny
drop. All 21 development methods pass, with zero skips. No principal fixture
decompositions were executed and no results/report artifact was produced.
The proposed 24-input principal inventory, 96 attempts, and 909 named gate groups
remain unchanged; `fixtures.py` remains byte-identical. This code/test/protocol
amendment requires renewed independent pre-study review before clearance.

Let A_s=A/max(abs(A)) for nonzero A. Normalize reconstruction and discarded
column Frobenius norm by norm(A_s). The permitted reconstruction error is
`recovery_rtol + discarded_relative_fro`, with discarded term zero by default.
This deliberate approximation budget does not relax U/V orthogonality, raw
Jacobi convergence, or invariant gates. Report discarded norms both in A's
globally scaled units and original units; unrepresentable restored norms reject.

Completion preserves every retained positive direction. For represented-zero
and deliberately dropped slots, try canonical coordinate vectors in increasing
order, apply two modified Gram–Schmidt passes against existing directions,
and accept a residual only above `16*max(rows,desired_columns)*float64_eps`.
This is a numerical basis-completion threshold, **not** an input-rank decision.
It never drops or repairs positive modes. Failure returns zero placeholders with
completion=false and accepted=false; even a completed candidate must pass both
orthogonality gates. Store completion residuals, coordinates and threshold.

## Rotation, pivot and stopping policy

For the selected old columns a,b, form locally scaled alpha=aᵀa, beta=bᵀb,
gamma=aᵀb. With d=(beta-alpha)/2, use
`t=sign(d)*gamma/(abs(d)+hypot(d,gamma))` when d is nonzero; use t=1 at d=0
and nonzero gamma, and identity at gamma=0. Set c=1/sqrt(1+t²), s=tc;
apply a'=ca-sb and b'=sa+cb from **independent old copies**, and the same
rotation to V. Select the maximum absolute Gram off-diagonal with lexicographic
tie break. No sweep-count reinterpretation or rounded denominator shortcut.

Compute normalized correlations by separately normalizing nonzero columns;
never divide by a potentially underflowing product of norms. Raw success requires
every such correlation <= correlation_tol, including weak positive columns.
Zero represented columns are skipped. n=1/no-pair and zero-matrix branches are
explicit. Cap exhaustion, rounded-zero Gram pivot with unresolved normalized
correlation, nonfinite arithmetic, and an unchanged rotation with unresolved
geometry must report failure/stagnation instead of convergence.

Report Gram off-diagonal Frobenius norm in globally scaled units and the input
scale, as well as original-unit diagnostics when representable. An original-unit
diagnostic outside float64 range must be labelled unavailable rather than an
Infinity. Absolute Gram energy and normalized geometry answer different questions.
The exact maximal-pair energy contraction is not asserted as a rounded stopping
theorem.

## Wide policy resolved by lead/reviewer and verified supplement

For default wide SVD, Jacobi acts on **B.T**, which is tall. If
`B.T = U_T @ diag(s) @ V_T.T`, recover thin
`U = U_left @ V_T`, `V = V_right @ U_T`. There are m raw Jacobi scales and
no dimension-forced omission of positive modes. Extend the right directions for
full V by the taught basis completion/two-pass modified Gram–Schmidt approach.
For tall/square inputs, Jacobi acts on B and ordinary recovery uses
`U_left @ U_B` and `V_right @ V_B`.

Direct decomposition controls use A for tall inputs and A.T for wide inputs,
then swap/recover the wide factors consistently. The raw `jacobi_columns(wide)`
primitive remains an honest potentially nonconverging diagnostic. More than m
nonzero columns in R^m cannot have arbitrarily small pair correlations: for n>m
the maximum is at least sqrt((n-m)/(m(n-1))). A retained-only gate must not be
renamed raw Jacobi convergence. No default forced-positive omission is allowed.

The same correlation obstruction applies to tall rank-deficient matrices whose
n nonzero columns lie in an exact r<n dimensional span: replace m by r in the
bound. Transposing wide inputs does not solve that separate issue. Rounded C may
drift outside the exact input span; a small C−AV invariant residual or a heuristic
rank estimate does not prove equal exact ranks. Positive weak modes remain
positive metadata, and unresolved geometry may honestly prevent acceptance.

## Development inventory, separate from the principal freeze candidate

The following hand/unit fixtures may run during development. They do not create
principal evidence or freeze the study. Final named principal inventory and
gates require independent acceptance before execution.

1. Exact sign-route A=[[3,0,5],[4,5,0],[0,0,5]], expected upper B
   [[-5,5,0],[0,-3,-4],[0,0,-5]]. Both recovery accumulators are required.
2. Rational rotation A=[[3,4],[-12/5,9/5]], expected t=3/4,c=4/5,s=3/5,
   C=[[0,5],[-3,0]], sorted singular values [5,3]. Hand tolerances 1e-13;
   compare reconstructions/projectors, not signed singular-vector equality.
3. Tall hand matrix [[3,0],[0,4],[0,0]] and its wide transpose;
   diagonal distinct [7,3,1], repeated [3,3,1], and zero [5,0,0] scales;
   zero (3,2)/(2,3), and duplicate [[1,1],[2,2],[3,3]] columns. Record
   acceptance or honest unresolved positive weak modes, never assume rank from
   a chosen threshold. Thin/full shapes and completion are separate checks.
4. An intentionally nonorthogonal input [[1,1],[0,1]] at cap zero must return
   raw nonconvergence. A two-dimensional three-column wide diagnostic
   [[1,0,1],[0,1,1]] tests the all-positive-column geometry boundary.
5. Weak correlated columns [[1,1e-200],[0,1e-200]] distinguish tiny absolute
   Gram signal from large normalized correlation. Explicit truncation is a
   separate authorized approximation, with complete discarded raw scales and
   energy. Test global scaling loss on diag(1e308,1e-100) and restoration
   overflow on [[float64_max,float64_max]].
6. Validate input/type/shape/cap/tolerance failure, independent ownership,
   read-only/strided inputs, zero completion, lexicographic pair choice,
   rotation update order and consistently sorted factor columns.
The 21 named methods in `test_svd_development.py` must all pass without skips
or expected failures. They cover exact rational signed reduction, signed-zero
reflectors, actual omitted transforms/in-place/sorting controls, primitive
failure/scale contracts, thin/full tall/wide recovery, represented-zero
completion, repeated projectors, weak positive modes, explicit truncation and
the conservative raw-failure acceptance rule. Their execution remains labelled
DEVELOPMENT until the principal protocol/source has independent acceptance.

Deliberate implementation controls must actually execute wrong computations:
omit left or right bidiagonal recovery; rotate b after a has already changed;
sort scales without corresponding directions; accept cap-zero nonorthogonality;
and use absolute Gram stopping alone on the weak correlated fixture. Each must
fail its corresponding reconstruction, invariant, orthogonality or convergence
gate. The unit development suite may contain these controls before principal
approval; their results are not a principal report.

Development sign-path finding (retained before any principal execution): the
normalized-reflector float64 reduction on the exact hand matrix can produce a
tiny negative rounded active leading value where the exact route has zero.
`copysign` then yields the valid alternative B signs [-5,+5; +3,+4; +5], despite
accurate reconstruction and magnitudes. The verified sign supplement resolves
the FLOAT64 gate as magnitudes, upper structure, both orthogonality defects and
complete reconstruction; no small-entry snapping is permitted. Exact Fraction
arithmetic separately verifies the original signed B. Neither check is relabelled
as a literal signed-float64 fixture match.
Exact zero-leading reflector development checks separately retain the brief's
documented positive-zero convention.

## Principal input and attempt inventory — freeze candidate

`fixtures.py:principal_cases()` defines exactly these 24 IDs, in this order.
All settings not explicitly overridden are correlation_tol=1e-12,
max_rotations=10000, recovery_rtol=1e-10, truncate_rtol=None. Each case is
attempted by both reduced `svd` and direct `svd_direct`, in both thin and full
modes: 96 attempts. No additional seed/input/parameter search is allowed.

| Case ID | Stored input construction | Required outcome |
| --- | --- | --- |
| rational_rotation | [[3,4],[-12/5,9/5]] | accepted |
| bidiagonal_hand | [[3,0,5],[4,5,0],[0,0,5]] | accepted |
| tall_axis | [[3,0],[0,4],[0,0]] | accepted |
| wide_axis | tall_axis.T | accepted |
| single_column | [[3],[4],[0]] | accepted |
| single_row | single_column.T | accepted |
| distinct_diagonal | diag(7,3,1) | accepted |
| repeated_diagonal | diag(3,3,1) | accepted |
| zero_modes | diag(5,0,0) | accepted |
| zero_tall | zeros(3,2) | accepted |
| zero_wide | zeros(2,3) | accepted |
| exact_dependent_sparse | [[1,1],[0,0],[0,0]] | accepted; zeros reported, no threshold deflation |
| moderate_tall | formula below, shape(5,3) | accepted |
| moderate_wide | formula below, shape(3,5) | accepted |
| moderate_square | formula below, shape(4,4) | accepted |
| clustered_diagonal | diag(1,1-1e-8,.5) | accepted |
| rational_conditioned | fixed P diag(1,1e-4,1e-8) Q.T below | accepted |
| weak_diagonal | diag(1,1e-200) | accepted; weak scale stays positive |
| deliberate_truncation | diag(4,1,.25), truncate_rtol=.25 | accepted approximation; returned [4,0,0] |
| cap_zero | [[1,1],[0,1]], max_rotations=0 | accepted=false, raw=false, rotation_cap |
| zero_rounded_gram | [[1,0,0],[0,1e-200,1e-200],[0,0,1e-200]] | accepted=false, raw=false, zero_rounded_gram_pivot |
| cap_zero_truncated | cap_zero input/settings, truncate_rtol=1 | accepted=false, raw=false despite dropping all |
| global_scaling_loss | diag(1e308,1e-100) | ValueError range-loss rejection |
| singular_restoration_overflow | [[float64_max,float64_max]] | ValueError restoration/range rejection |

For moderate inputs, use zero-based indices with NumPy float64 ufuncs:
`A[i,j]=sin((i+1)*(j+2))+cos((i+2)*(j+1))/3`.
For the conditioned construction, use
`P=[[3/5,-4/5,0],[4/5,3/5,0],[0,0,1]]`,
`Q=[[1,0,0],[0,3/5,-4/5],[0,4/5,3/5]]`, and **exactly** the evaluation order
`(P @ diag([1.,1e-4,1e-8])) @ Q.T` with base float64 arrays.
Record actual stored entries as round-trippable decimal values and float.hex
strings; hash canonical JSON of shape plus row-major float.hex entries. The
rational ideal has singular values [1,1e-4,1e-8]; it is distinct from the rounded
stored matrix used by every numerical method. No input is modified to force a
preferred result after execution.

## Concrete acceptance, comparison and counted gates

Conservative acceptance requires **raw Jacobi convergence**, acceptable
recovered-factor orthogonality and reconstruction/invariant gates. Deliberate
truncation does not turn unresolved raw geometry into accepted convergence.
If a future separately reviewed retained-geometry/invariant/error-budget policy
allows accepting an approximate recovery with unresolved raw modes, it must use
a different explicitly documented acceptance condition while preserving raw
nonconvergence. That policy is not assumed here.

Candidate acceptance uses exactly its nine declared source gates: raw success,
completion success, reconstruction <= the explicitly saved approximation budget,
U and V orthogonality each <= recovery_rtol, Jacobi invariant <= recovery_rtol,
reduction reconstruction <= recovery_rtol, finite factors and exact shapes.
No failed candidate can be accepted from its reconstruction alone.

The 76 required-success attempts each have ten recorded gate groups:
expected acceptance; raw success; shapes/finiteness; reconstruction budget;
both orthogonality defects <=1e-10; both invariants <=1e-10; raw/drop metadata
consistency; independent NumPy singular-value comparison; independent ownership;
and zero/completion accounting. Compare sorted **raw** scales with NumPy's
`np.linalg.svd(A,full_matrices=...)`, so deliberate zeroed returned scales do not
fail the raw-reference comparison or conceal its original modes. Divide both
raw/reference scales by max(abs(A)) for nonzero A (zero convention uses absolute
zeros); require every coordinate to satisfy
`abs(a-b)<=1e-12+1e-10*max(abs(a),abs(b))` with finite discrepancy/allowance.
Thus 76*10=760 success gate groups.

The 12 required-nonconverged attempts each have eight groups: accepted=false;
raw=false; expected stopping reason/counter; finite correctly shaped candidates;
all p raw scales retained; no silent positive-scale erasure; invariant <=1e-10;
and input/output ownership. That is 96 failure gate groups. The eight required
rejections each have two groups (ValueError and unchanged input), giving 16.
These 872 attempt groups do not count as independent statistical trials.

Supplementary gates are fixed as follows (37 groups, total **909**):

- Nine bidiagonal-hand groups: exact Fraction signed route; float64 |B|
  coordinate error <=1e-13; exact off-band zeros; left/right orthogonality
  each <=1e-13; complete reconstruction <=1e-13; isolated +0 and -0 targets;
  and zero-vector identity branch.
- Four rational single-rotation groups: t/c/s match [3/4,4/5,3/5], C matches
  [[0,5],[-3,0]], sorted norms [5,3], and invariant <=1e-13.
- Two raw-wide diagnostic groups on [[1,0,1],[0,1,1]], cap=10: truthful
  all-column convergence/reason metadata; and the ambient correlation bound
  >=.5-1e-13 when all three computed columns are positive (otherwise exact
  represented-zero columns must be explicitly retained). No guaranteed failure
  is inferred by transferring exact input rank through a rounded invariant.
- Six actual wrong controls: omitted left and omitted right recovery each
  fail reconstruction 1e-13; rational wrong in-place update fails invariant/
  orthogonality 1e-13; unpaired sorting fails reconstruction 1e-13; cap-zero
  acceptance ignoring correlations fails the raw criterion; absolute-Gram-only
  acceptance on zero_rounded_gram fails normalized correlation 1e-12.
- Four weak_diagonal attempts additionally require the positive 1e-200 scale
  to have relative discrepancy <=1e-13 from its stated float64 value.
- Eight rational_conditioned groups: each of its four attempts compares the
  smallest scale with the rational ideal 1e-8 AND with NumPy's stored-matrix
  reference, each at relative allowance 1e-6. These are separate finite checks,
  not an assertion that the stored and ideal matrices are identical.
- Four repeated_diagonal attempts compare both repeated-mode U/V projectors
  with diag(1,1,0), Frobenius discrepancy <=1e-10. Signed vectors are not gated.

Every named group and all 21 unit tests must pass without skipping a weak or
failed observation. A principal failure is retained and investigated; do not
change seeds, caps, fixtures or tolerances to hide it. The separate NumPy route
shares float64/NumPy and is not an exact oracle or universal stability proof.

Principal evidence will preserve all declared inputs and input hashes, source
hashes, runtime/platform, settings, rotation counts/reasons/history, raw/returned
scales, every truncation/omission, reconstruction, orthogonality, invariant,
absolute Gram and normalized correlations, reference discrepancies, and every
rejection/failure. Exact replay and mathematical tolerance checks are distinct.
No results.json or REPORT.md is authorized at this development stage.

Open before freeze: independent implementation/protocol acceptance binding the
candidate source and this exact fixture/gate inventory, including completion and
the explicit approximation budget. The exact proof in lesson 070, development
unit execution and an eventually approved finite study remain distinct evidence.
