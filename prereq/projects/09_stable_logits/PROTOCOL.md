# 073 finite-logit numerical component protocol

Fixed before principal execution on 2026-10-04. This protocol concerns
finite-dimensional exact proofs, a handwritten stable float64 vector
normalizer/log-loss helper, and a bounded three-class teaching component.
It does not certify a general optimizer or extend finite-logit support to
stored underflow zeros. 072 remains a separately authored prerequisite.

## Mathematical and representation contract

K≥2 finite real logits define strictly positive exact probabilities.
Targets have nonnegative entries and exact unit sum. Common-shift identities
apply to real arithmetic; forming shifted inputs in float64 can first alter
their differences. The helper accepts type exactly np.ndarray, float64,
shape(K,), K≥2, finite logits. Caller values are copied, including read-only
and noncontiguous arrays; subclasses, casts, empty axes and nonfinite values
are rejected. The target has the same ordinary representation/shape,
nonnegative finite entries and exact unit sum of its stored binary64 values
(check using exact rational conversion). This deliberately excludes three
copies of the stored approximation to one-third. No silent normalization.

Compute d=z−max(z), s=sum(exp(d)), logp=d−log(s), p=exp(d)/s.
Require all differences/aggregates/log probabilities/loss outputs finite.
Reject unsupported subtraction range with ValueError. Permit exponential or
division underflow and report both zero counts explicitly. These diagnostics
describe stored probabilities; the exact support remains all K classes.
Loss uses log(s)+sum(t_i(−d_i)), retaining zero-target contributions safely.
Computed gradients/Hessians are rounded illustrations, not positivity,
rank, stationarity or attained-optimum certificates.

Pre-execution independent review clarification: exercise12 now separates
the computed-zero observation from the exact support theorem establishing
nonattainment. The helper's public scalar field is explicitly named
centered_log_normalizer=log(sum exp(centered)), not the original A(z).
These wording/interface clarifications occurred before any principal run
and changed no numerical allowance or defect criterion.

## Predeclared references and gates

1. Uniform three-class logits: p=1/3, logp=−log 3,
   H=I/3−11ᵀ/9. Check the null vector and orthogonal-direction curvature.
2. z=(log 2,0,0), t=(1/2,1/4,1/4): p=t, zero gradient,
   entropy/log loss=(3/2)log 2 and the exact rational Hessian.
3. Binary z=(0,−1000), t=(0,1): p_small underflows to stored0;
   stable logp_small and loss are near−1000 and1000, respectively.
   Compare to independent Decimal scalar references at520-digit precision.
4. z=(0,1,2) and z+(1000,1000,1000): stable log probabilities agree
   within5e-13 absolute allowance; direct exponentials are nonfinite.
5. z=(10^308,10^308): stable log probabilities equal−log 2 within1e-15.
   The rounded subtract-A formula yields0 and must fail normalization.
   z=(10^308,−10^308) must reject nonfinite centered differences.
6. z=(0,1,2)+10^16 has stored differences(−2,−2,0), whereas its
   intended real differences are(−2,−1,0). Compare stable output to the
   stored-input reference; never gate against an unrecoverable intended input.
7. t=(1/2,1/2,0), z=(0,0,−40): the exact loss gap is
   log(1+exp(−40)/2)>0. Direct rounded loss subtraction can return0;
   independent Decimal and the analytic log1p expression preserve the gap.
8. Underflow at a=1000 can make a one-hot-target computed gradient0
   despite the exact finite-logit gradient being nonzero. Require the
   attainment status to remain “no finite minimizer” for every target zero.
9. Verify range/rejection, shape/dtype/subclass/target representation,
   ownership/read-only/noncontiguous acceptance, and finite returned arrays.
   Independently compare ordinary cases with direct Decimal formulas.

Use Decimal80-digit ordinary references and520-digit tail references.
Compare probabilities/log probabilities/loss/Hessian/variance identities
with5e-13 absolute and relative allowances on moderate domains. Use1e-15
for the tied huge-logit log probabilities and1e-12 for quadratic-form
identities. Exact shape, representation, support/attainment and rejection
decisions have no numeric tolerance. Small analytic loss gaps use relative
1e-13 comparisons against high-precision reference; they are not inferred
from subtracting rounded aggregate losses.

The UI sweeps independent integer scores in[−10,10], three target choices,
families free / zero-tail / one-tail / opposite-extreme, tail parameter
a∈{0,1,10,40,100,1000}, and offsets0,1000,10^16,10^308. UI controls may
use a continuous a slider; endpoint/declared-state sweeps are sufficient
for the source-bound numerical inventory. Render defaults, every individual
endpoint/selection and combined overflow/underflow/rounding states. All
displayed values are rounded, not rigorous numerical interval enclosures.

## Deliberate defects and browser gates

Controls must detect naive exponential overflow, log of an underflowed
probability, subtract-A cancellation, accepting overflowing differences,
calling a boundary infimum a finite optimizer, full-space positive
definiteness, and claiming invariance after shifted inputs changed their
represented differences. Retain original failed gate discoveries and
document any amendment rather than presenting revised gates as original.

Execute each source example independently and preserve exact stdout.
Hash source, helper, protocol, fixtures and harnesses into saved evidence;
replay rejects changed source/runtime/results. Actual desktop browser
checks exercise every control, reset/explanation, underflow and
unsupported-range cases, intended/stored labels, support/attainment status
and canonical post-rerender routes. Independent review audits every proof
and full solution, representation contract, defect sensitivity and actual
reading/interaction behavior, including keyboard access and readable math.
The user's 2026-10-04 clarification removes new phone-specific QA gates;
this scope refinement occurred before execution, not after a failed gate.
General probability or optimization claims
are outside this bounded component's execution evidence.

## Execution diagnostics

The first author harness execution stopped before numerical gates because
the Node VM omitted the LabKit global alias after loading the shared helper.
The exact failure and original harness hash are retained in
`diagnostics_initial_harness.json`. Restoring that binding changes no
mathematical contract, numeric allowance or defect criterion.

After the first successful replay, the author inspected the Python hand
tests and found NumPy's default relative allowance was still active beside
the explicit absolute allowance. Those hand assertions now explicitly use
relative1e-15 and absolute1e-15, and the rational entropy check uses14
decimal places. This tightens the implemented checks to the intended hand
precision; it changes no computed formula. Record the refreshed hash-bound
replay rather than presenting this as the unmodified first run.

## Additional project09 relocation/demo scope

Root subsequently reserved `projects/09_stable_logits` for the same helper,
tests, protocol/report/results and a new README/colocated CLI. The helper
formula and original component gates remain unchanged. Before demo execution,
declare the default(0,1,2), last-class-one-hot exact formatted output and the
binary(0,−1000), target(0,1) output as two CLI fixtures; run from both root
and an external directory with isolated imports. Reject opposite-extreme
range, approximate-third targets and malformed CLI decimals honestly.
The demo/tests resolve their sibling helper by explicit __file__ paths,
not an implicit working-directory import. New README/demo and final path
conversions require independent review before freeze/publication. Preserve
this scope extension and refreshed hashes rather than relabeling it as the
original pre-reservation inventory.
