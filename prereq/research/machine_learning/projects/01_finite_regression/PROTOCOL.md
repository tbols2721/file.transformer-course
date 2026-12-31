# Finite regression: staged protocol and development-only clearance boundary

Version 3, 2026-10-04. Implements the accepted staged ML plan bound to
SHA256 `1dc765ffcf68a9bb7a968e5138ee5b116effeaec7d57af6c9e0fe549ffcf805d`.
**No principal generation/execution is authorized by this file or preflight.**
The parent must obtain independent xhigh protocol and implementation clearance
before separately authorizing principal streams. No REPORT/results.json exists.

## Mathematical task and future principal choices

The ideal finite population draws X uniformly from 0,1,2, independent noise −1/+1
each with probability 1/2, and Y=1+X+noise. Its six positive joint masses are 1/6. Mean response
is 1+X; conditional variance 1. The mathematical sampling model is iid with
replacement; deterministic PRNG records would not prove that premise.

Future reviewed principal roles: 60 train draws, seed 77101; 60 validation draws,
seed 77202; 738 test draws, seed 77303. Distinct role:draw-index IDs; repeated
feature/target values are permitted. Test generation is delayed until selection
is sealed. The actual generator/runner is implemented for review; these streams
are **not generated or authorized in this stage**.
No shuffling, centering, scaling, feature search or refit on train+validation.

Fit candidates in tie-break order: train empirical mean, then affine QR with
ordered columns [intercept,x]. Import accepted project 06 QR without modification.
Use default rank_rtol=max(m,n)*eps; retain its base float64, finite arithmetic,
scale-ratio and heuristic-rank limitations. A solve rejection is recorded and
stops the future study before selection/test; do not retry thresholds/seeds.

Raw fit objective is ordinary squared loss. Evaluated prediction is clip(raw,0,4)
and the selection/test estimand is **clipped normalized squared risk**, with
loss=(clip(raw)−y)²/16. Reject nonfinite raw predictions **before** clipping;
validate finite y in [0,4]. Principal rows must additionally be in the exact
six-point support. Never infer an arbitrary-target bound from clipping alone.
Raw SSE/MSE diagnostics remain separately named; they do not acquire a bound.

Evaluate completed candidates on validation once. Select minimum mean clipped
normalized loss; exact ties by declared order. Seal actual model parameters,
training/validation records+fingerprints, both candidate records/validation
predictions, selection/tie rule, clip/loss definition, identity preprocessing,
QR policy, source/runtime metadata and all fit/selection settings into canonical
JSON bytes and SHA256. Do not inspect population/test risk to choose a model.
Only a fully validated sealed selection triggers the delayed one-use
test factory; consume that gate before invoking the factory so a failed factory
does not permit test reuse. Public checks are workflow contracts, not security
against deliberate introspection or manual regeneration of public seeds.

For the one selected predictor, only after selection/test evaluate exact
population risk by enumerating the six stipulated outcomes as a declared audit.
It never changes selection or thresholds. Preserve weak outcomes; no model-win
or target-performance gate is imposed.

## Conditional uncertainty

Condition on **all** train/validation data, fit/selection randomness, preprocessing,
candidate selection, coefficients, solver/settings and prediction/loss choices.
Under fresh independent iid test draws from the unchanged finite law, the now-
fixed loss is finite-valued and in [0,1]. For n=738, delta=.05, radius is
sqrt(log(2/delta)/(2n)); clip interval to[0,1]. This is fixed-sample repeated-
sampling coverage, not a posterior probability. It does not cover unrestricted
raw MSE, post-test choices, multiple-model simultaneous coverage, risk differences,
dependent/shifted samples or deterministic PRNG output absent the ideal model.
The continuous coefficient family is not a finite hypothesis class for PAC.
Tiny fixed development records demonstrate arithmetic/guards only; any interval
calculation on them is explicitly not statistical coverage evidence.

## Declared development fixtures and independent oracles

1. Hand regression: x=[0,1,2],y=[1,2,2], A rows[1,x]. Exact θ=[7/6,1/2],
   fitted[7/6,5/3,13/6], observed-minus-fitted residual[-1/6,1/3,-1/6],
   SSE1/6,MSE1/18,Aᵀr0. Coefficients/residual/SSE absolute error≤1e-14;
   normalized stationarity≤1e-13. The constant fit5/3 has SSE2/3,MSE2/9.
   Independent Fraction arithmetic supplies hand constants; NumPy lstsq adds
   a separate float64 implementation comparison, not an exact proof.
2. Exact finite law: six outcomes above plus x3,y0,mass0 display row. Conditional
   means[1,2,3],variances1; zero-mass mean/variance arbitrary0 and skipped
   contributions. Predictor1+x has raw risk1; fixed constant2 has risk5/3,
   normalized values1/16,5/48. Changing finite g(3) leaves risk unchanged.
   Joint masses must be nonnegative finite and total1 within1e-12; the code
   explicitly normalizes accepted roundoff-sized total discrepancy. It records
   the supplied total and normalization rule. Empty/negative/non-unit laws fail.
3. Tiny support-valid role/control records, **not principal samples**:
   train[(0,0),(1,1),(2,2)], validation[(0,2),(2,2)], test[(0,0),(1,3),(2,4)].
   Fit constant1 and line x; clipped normalized validation losses1/16 and1/8
   select the constant. Training/validation/test identities are disjoint;
   train/test contain a legitimate repeated(0,0) feature/target pair. Source
   constants, not PRNGs, create these records. Their purposes are explicitly
   development_control; accepted QR hand rows are raw-array hand_fixture audits,
   never role-tagged population datasets. In particular(0,1) and(1,2) in that
   accepted oracle are not supported by the principal six-point population.

## Nine control categories and preflight gates

Execute actual public rejection/detection paths rather than inspect source:

1. Reject fitting validation/test datasets.
2. Reject test-role selection; reject candidate/training-fingerprint mismatch.
3. Reject unsealed test with zero factory calls; one sealed call succeeds;
   second call fails without another factory invocation. A failed first factory
   invocation must also consume access: exactly one call on that failure, then
   a retry rejected before any second factory call.
4. No-intercept slope 6/5 and SSE 9/5 fail expected coefficients/SSE; swapped coefficients
   fail hand predictions even though one row coincides.
5. Solving R against the first targets rather than Qᵀy fails hand coefficients.
6. Zero-mass contributions do not divide by zero or change risk; negative/non-unit
   laws and malformed/nonfinite quantities are rejected.
7. Declared clipping obeys[0,1] boundaries; out-of-range/nonfinite targets and
   nonfinite raw predictions fail, and wrong finite-support rows fail validation.
8. Accepted QR rejects dependent columns, nonfinite/overflow cases, masked/subclass
   representations and malformed/boolean/out-of-range rank_rtol. Caller storage
   remains unchanged. Accepting rank is never labeled universal certification.
9. Altering sealed bytes, source hashes, selected model/fingerprint/validation
   outcomes or derived metrics fails verification; prediction rows reconstruct
   the stored clipped mean and raw diagnostics where explicitly computed.

Preflight must pass hand comparisons, finite-law direct/decomposed comparisons,
all actual controls, strict schemas/roles/source binding and strict finite JSON.
Unit tests enumerate named methods and run without skips/expected failures from
the course root and an external working directory using existing .venv Python-B.
No observed counts are invented here: a development preflight record identifies
its actual gate inventory and scope at runtime. No principal dataset, results,
report or confidence claim is written by preflight. The runnable-gate amendment
below binds actual execution APIs; no review receipt or principal authorization
is supplied by tests/preflight. The CLI rejects missing/mismatched approval
before output creation or any generator/factory call.

## Runnable-gate amendment: actual frozen implementation before clearance

`runner.generate_role` uses a fresh standard-library Random(seed) per declared
role; each row draws randrange(3), then randrange(2) mapped to noise −1/+1.
It constructs Y=1+X+noise and a role/purpose/seed/draw-index identity. It validates
every generated row against the exact six-point support. Its development branch
permits only 1..8 rows and nonprincipal seeds. The sole generator unit fixture
is two train-role development rows at seed 88011; it is not a principal stream.
The actual principal branch validates approval before constructing its PRNG.

`runner.run_principal` requires an exact structured receipt: schema 1; matching
study scope; implementation_accepted=true; separately execution_authorized=true;
the complete scientific source_sha256 map; frozen plan_sha256; exact settings
including all three role counts/seeds, loss, law, selection and delta; and an
independent reviewer identity plus exact review artifact path/hash. No marker
substring substitutes for any field. Approval is copied to owned canonical
state. The actual imported backend/QR snapshot and current scientific files
must agree, both at entry and immediately before each role factory. Public
schema/hash verification remains a workflow guard, not signed authentication.

Scientific inventory is an explicit list of project-local basenames, including
all executed code, this protocol, preflight and tests, plus accepted_qr/qr.py.
Missing inventory files fail. It excludes new reports, lesson navigation,
browser assets and historical stage paths; those have separate provenance.
Later relocation must preserve scientific bytes and stable inventory keys.
No study record is rewritten to accommodate publication. Its current source
binding and saved runtime can be replayed from stored data without PRNG draws.

The real common runner reserves an output with exclusive creation only after
approval validation. A pre-existing output fails before any factory; it is never
overwritten. The journal records owned canonical role snapshots/fingerprints,
factory counts, each completed constant/affine candidate, raw training residuals/
SSE/MSE, bounded training predictions, complete validation selection/seal, only
selected-model test predictions, and the post-test selected population audit.
The test factory remains delayed until all fitting/selection is sealed. Each
method receives independently allocated arithmetic arrays; immutable owned
role snapshots are fingerprinted before and checked after operations. Repeated
feature/target values across roles are allowed; identities remain disjoint.

If affine fitting fails after the constant completes, retain the constant and
affine-failure envelope and stop before validation/selection/test. Any later
generation, test or serialization failure retains completed state and an explicit
stage/type/message/stop-policy journal. Never choose a fallback, retune a rank
threshold, retry a seed or consume another test. If a later in-memory payload
cannot be serialized as finite JSON, retain the last finite committed checkpoint
and add its failure envelope. Storage I/O failures can prevent new writes;
previous committed bytes are the available evidence, not a durability guarantee.

Full record replay validates exact schema/scope/settings, source/runtime/approval
custody, role data and seal, both candidate/training and validation predictions,
selected test records/metrics, event/factory/failure envelope and bound arithmetic.
It enumerates post-test population risk using Fraction values of the recorded
float-evaluated predictions: exact rational risk for those predictions, distinct
from evaluating ideal real coefficients. Floating loss enumeration is also
recorded and named separately. No test labels enter the other candidate's score.

Tiny injected development factories exercise this SAME runner/writer/replay
without principal counts/seeds: complete success, existing-output refusal,
affine failure retaining constant, failed test factory, unexpected owned-state
mutation, nonfinite later serialization, changed loaded/source approval and
tampering of model/data/prediction/metric/envelope custody. The implementation
review must inspect these actual paths before any principal clearance.

## Checked-source execution amendment

Version 2 candidate inventory 7bb3d23b was independently NOT ACCEPTED: restored
same-size/timestamp source could execute a stale .pyc while a post-import hash
reported clean source. Python -B prevents cache writes, not cache reads. A source
that changed itself during import could similarly execute one body while its
post-import marker described a different file. The exact old 12-key candidate
and QR bytes are retained in a read-only historical archive; that rejection is
not erased or represented as acceptance.

The added source_loader.py is part of the explicit scientific inventory.
Entrypoint shims read and compile/execute its exact bytes, without importing its
bytecode cache, and reject loader drift immediately afterward. The loader captures
the complete local scientific closure and accepted QR BEFORE initializing any
backend. It replaces pre-existing backend sys.modules objects, compiles the
captured bytes directly, records the hashes of those exact bytes, and checks
the entire captured source set after each module and after complete initialization.
It never blesses an arbitrary already-imported object with a current disk hash.
On initialization failure it removes partial backend objects rather than allowing
a later import to reuse them.

The executed closure includes data, risk, models, inventory, workflow, runner,
preflight, experiment, verify and test_project, plus the checked loader and QR.
Loading definitions does not run their study/test entrypoints or factories.
Protocol is source-bound but is not executable. The scientific namespace thus
has 13 source keys, of which 12 are actually compiled Python sources. Seals,
runner records and development preflight store both complete source hashes and
the separately named hashes of bytes actually compiled/executed. Entry and
pre-output/pre-factory/phase checks compare those executed hashes against the
current complete scientific files. Installed standard library and NumPy remain
recorded runtime dependencies; this local-byte claim does not certify their
entire installed dependency closure or form a security boundary against deliberate
interpreter/loader tampering.

Development regression controls reproduce the old failure using temporary
copies only: stale equal-size/timestamp QR, risk and loader caches are ignored;
pre-existing backend modules are replaced; risk or loader source changes during
execution reject. No principal PRNG, seed/count, factory or output is used by
these probes. Current code/protocol requires a fresh independent scientific
review and exact receipt; historical teaching/browser acceptance is separate.

## Evidence and review handoff

Development preflight JSON records runtime/NumPy/platform, source/dependency
SHA256, independent hand comparisons and control outcomes. Optional explicit
output is named development evidence, never results.json; --check compares
complete saved preflight JSON without rewriting it. Include the complete tests,
exercise solutions and browser fixture outputs in independent review.

Before principal clearance, xhigh review must inspect both proofs/all solutions,
the exact hand constants, accepted QR adapter contract, bounded target/support/raw
validation, sealing completeness, counted one-use factory and all rejection
paths. Actual browser control/reset/explanation/links/order/narrow rendering
review follows component completion and is coordinated by the parent. Current
user scope is desktop browser only; no new phone-specific layout or QA gate
is required. Review desktop readability, accessibility, mathematical working,
native controls/reset, discovery and coherent navigation. Publication
and source snapshot/manifests/status remain with the integration owner.
