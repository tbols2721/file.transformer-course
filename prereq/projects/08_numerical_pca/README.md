# Numerical PCA: fit training coordinates, reuse them on later rows

This learner entry connects general numerical PCA to its derivation, a small
worked program, and the accepted fixed study. The implementation and original
records live in the retained scientific archive (not included in public edition).
The separate report (not included in public edition) states what the study observed, including
weak-mode disagreements that remain visible despite aggregate gate passes.
This additive learner entry has independent teaching, installed-path hand-demo
and canonical desktop acceptance. It requires the surrounding repository; it is not a
standalone Python package.

## Learn the mathematics before running the program

Read [028 on SVD and optimal low rank](../../lessons/03_linear_algebra/028_symmetric_matrices_and_svd.md),
[069 on perturbations and numerical rank](../../lessons/08_deeper_linear_algebra/069_singular_value_perturbations_and_uncertainty_aware_rank.md),
[070 on constructing a numerical SVD](../../lessons/08_deeper_linear_algebra/070_bidiagonalization_jacobi_and_numerical_svd.md),
and [071 on general PCA and frozen transforms](../../lessons/08_deeper_linear_algebra/071_general_pca_frozen_transforms_and_bounded_model_uncertainty.md).
Then read the archive's full derivation and ten worked solutions (not included in public edition),
its PCA implementation (not included in public edition), and the
handwritten SVD dependency (not included in public edition). The SVD implementation has
its own accepted science receipt (local/historical artifact omitted).

The PCA archive deliberately preserves its pre-study header, source docstrings
and paragraphs saying gates/results were pending. Those describe the original
source freeze; they were not rewritten after the study. Current PCA science
status is recorded by the actual
independent result acceptance (not included in public edition),
bound to the original source, plan, root release, results and journal. Source
acceptance and learner/canonical publication are separate decisions.

An observation is a row; a feature is a column, with fixed order and units.
Fit learns a mean μ (“mu”), positive feature scales s, and orthonormal
component columns V_k. For training X, define D=diag(s) and
C=(X−1μᵀ)D⁻¹. The thin SVD has p=min(n,d) singular slots, with
0≤k≤p retained. Later rows Y use the stored state:

```text
scores(Y)       = (Y−1μᵀ)D⁻¹ V_k
inverse(scores) = scores V_kᵀ D + 1μᵀ
reconstruct(Y)  = (Y−1μᵀ)D⁻¹ V_k V_kᵀ D + 1μᵀ.
```

This is a train-owned coordinate system. Recomputing the mean or deviations
from Y produces a different transform. A single later row centered at itself
would have zero scores, losing its displacement from the learned mean.
A retained component's sign may change if its scores change with it;
projection and reconstruction are invariant to that paired sign choice.
Cutting through a tied group may permit distinct optimal projectors.

## A divisor states which quantity is being calculated

For n>1, divisor-(n−1) sample covariance is CᵀC/(n−1). Divisor-n empirical
covariance is CᵀC/n. Both are defined quantities; multiplying the covariance
by a positive scalar preserves directions and explained-energy ratios but
changes the eigenvalues. This API explicitly selects `"n-1"` or `"n"`.
Its optional `"standard"` feature scaling always uses training sample
standard deviations, hence requires n≥2 even when covariance reporting
uses divisor n. A zero training deviation is handled by declared unit-scale
or rejection policy.

The inspected ML03 train-owned preprocessing chapter (not included in public edition)
uses an empirical training variance with divisor m, then scales that training
column to squared mean one. It is explicitly a staged teaching candidate
and links a future pipeline proposal; this guide does not assert that pipeline
is delivered. Its denominator serves a different declared preprocessing
quantity from this PCA project's sample-deviation scale. Neither denominator
is universally correct for every task. For a nonconstant column of n rows,
`sample variance = n/(n−1) × empirical variance`; its sample deviation is
√(n/(n−1)) times the empirical deviation. At n=1 empirical centered variance
is zero, sample variance is undefined, and sample-deviation standardization
cannot use an n−1 denominator.

With unequal feature scales, standardized PCA need not minimize unweighted
original-unit reconstruction error. It optimizes squared residual in its
standardized coordinates. Cases with exact reconstruction can have zero
error in both coordinate systems; unequal scales alone do not prove failure
of raw-unit optimality.

## Derive the demo by hand

The [demo](demo.py) uses training rows
(13,−2), (7,−2), (10,−1), (10,−3). Their mean is (10,−2), giving centered
rows (3,0), (−3,0), (0,1), (0,−1). Thus

```text
CᵀC = diag(18,2).
singular values = (3√2,√2).
sample covariance eigenvalues = (6,2/3).
explained ratios = (9/10,1/10).
top projector = diag(1,0).
```

The strict top spectral separation fixes the horizontal line, although its
unit vector may have either sign. Training score squares are (9,9,0,0).
For held-out rows (14,1) and (8,−6), subtract the same training mean to
obtain (4,3) and (−2,−4). Horizontal projection gives (4,0) and (−2,0),
so reconstruction restores (14,−2) and (8,−2). Held-out score squares are
16 and 4; residual squares are 9 and 16. These predictions were recorded
before either author demo invocation in [demo evidence](DEMO_EVIDENCE.json).
The comparison checks ten analytic arrays at absolute allowance 10⁻¹²
for this small example, with no relative allowance. It does not create a
general error bound or confidence level.

The demo loads the exact accepted PCA source bytes from the scientific
archive, rather than relying on `import pca` resolving in the current
working directory. The PCA code then checks its exact SVD dependency bytes.
The demo makes one tiny fit per invocation, transforms and reconstructs
both later rows, and verifies original caller bytes are unchanged. It
neither imports the principal runner nor recollects the fixed study.

Using the existing workspace environment, run from the repository root:

```bash
.venv/bin/python -I -B projects/08_numerical_pca/demo.py
```

From any other directory, the complete path is:

```bash
/home/learner/file.oai/.venv/bin/python -I -B /home/learner/file.oai/projects/08_numerical_pca/demo.py
```

Expected stdout in the recorded Python 3.14.8 / NumPy 2.5.3 environment:

```text
training mean: 10.000000 -2.000000
sample covariance eigenvalues: 6.000000 0.666667
explained ratios: 0.900000 0.100000
training score squares: 9.000000 9.000000 0.000000 0.000000
held-out score squares: 16.000000 4.000000
held-out reconstruction 1: 14.000000 -2.000000
held-out reconstruction 2: 8.000000 -2.000000
held-out residual squares: 9.000000 16.000000
caller inputs unchanged: True
```

Six decimal places are a rounded display. The program compares unformatted
arrays with the declared analytic references; an identical display alone
would not certify small underlying error. The two author commands returned
zero and matched stdout exactly; independent learner-runtime review remains
a separate gate. After approved publication, the additive map changes only
the two demo command paths to the canonical learner location. The scientific
archive paths remain intentionally retained.

## Understand the program's representation and failure contract

`fit_pca(X,k,scaling="none",zero_scale="unit",covariance_divisor="n-1",
solver_options=None)` accepts ordinary base native-float64 NumPy arrays,
finite entries, nonempty observation/feature axes, and a plain integer k in
0,…,min(n,d). Boolean k, lists, masks, subclasses, complex/integer/float32
arrays and malformed dimensions are rejected. Ordinary strided/read-only
arrays are copied; model arrays own their stored values and are read-only
against accidental mutation. That flag is not a security boundary.

The methods `transform(model,Y)`, `inverse_transform(model,scores)` and
`reconstruct(model,Y)` revalidate representation, geometry, solver acceptance,
scales and deterministic covariance/ratio metadata in the current runtime.
They preserve caller inputs. At k=0, scores have no component columns and
inverse reconstruction repeats the training mean. At n=1, divisor-n
covariance is zero, divisor-(n−1) covariance is undefined (`None`), and
standardization rejects. A zero-variation fit has undefined explained
ratios (`None`); it does not report a fraction of zero variation.
Zero or tied directions need not have a preferred basis. An arbitrary
zero direction can nevertheless project later displacements.

Prevalidation rejection calls no SVD. A fit that reaches decomposition
calls the accepted solver once, with no truncation, full-matrix expansion,
retry, larger-cap recovery or NumPy decomposition fallback. The complete
returned solver candidate is retained on failure. A subsequent covariance
range rejection can carry an accepted SVD candidate while rejecting the
PCA model. Finite inputs do not ensure representable centering, scaling,
restored units or reported covariance; those failures are explicit.

The ten development tests (not included in public edition) and
seventeen recording boundary tests (not included in public edition)
have separate source-bound review evidence. These are useful bounded checks,
not a new study or a universal numerical theorem. Their direct root recipes are:

```bash
.venv/bin/python -I -B staging/math/project08/test_pca.py
.venv/bin/python -I -B staging/math/project08/test_observability.py
```

Their complete external-directory recipes are:

```bash
/home/learner/file.oai/.venv/bin/python -I -B /home/learner/file.oai/staging/math/project08/test_pca.py
/home/learner/file.oai/.venv/bin/python -I -B /home/learner/file.oai/staging/math/project08/test_observability.py
```

## Read the accepted study without fitting again

Read the fixed protocol (not included in public edition),
31-case original results (not included in public edition),
103-event journal (not included in public edition),
independent acceptance (not included in public edition),
and source-bound execution handoff (not included in public edition).
The original pre-study approval (not included in public edition)
and root release (not included in public edition) authorized
one initial collection, already performed. A stored replay checks the existing
record; it does not authorize another collection.

The declared read-only root recipe is:

```bash
.venv/bin/python -I -B staging/math/project08/experiment.py --validate-record staging/math/project08/principal_initial_results.json --replay-record --journal staging/math/project08/principal_initial_journal.jsonl --clearance staging/math/reviews/project08-prestudy-approval.json --approved-plan staging/math/project08/preflight_portability_final.json
```

From another directory, use all complete paths:

```bash
/home/learner/file.oai/.venv/bin/python -I -B /home/learner/file.oai/staging/math/project08/experiment.py --validate-record /home/learner/file.oai/staging/math/project08/principal_initial_results.json --replay-record --journal /home/learner/file.oai/staging/math/project08/principal_initial_journal.jsonl --clearance /home/learner/file.oai/staging/math/reviews/project08-prestudy-approval.json --approved-plan /home/learner/file.oai/staging/math/project08/preflight_portability_final.json
```

Replay validates nested exact dtype/shape/float-hex/byte records and compares
stored model transforms, gates and metrics against the unchanged case
inventory. It makes zero fit or handwritten SVD calls, using a library
reference only where declared. Both original root/external author replays
returned valid, complete and no discrepancies; the independent reviewer
also replayed stored evidence and tested refusals. An internally valid
record is not by itself independent mathematical acceptance; the linked
result ledger provides that separate scoped decision.

## Checkpoint

Explain why a held-out row uses the training mean and scales. Derive the
demo's projector and squared residuals without running it. Distinguish
sample covariance, empirical covariance and a preprocessing variance.
Explain zero/tied branches and why exact rank is not a count of small
positive represented scales. Read the report's two weak-mode examples and
identify which relative gates do apply to analytic-positive singulars.
A deterministic fit, tiny demo or accepted reconstruction gate supplies
no iid acquisition model, population confidence guarantee or general
prediction claim. The fixed-feature bounded iid theorem in 071 also needs
its sampling, event and eigengap premises, plus a justified numerical bridge
before applying an exact-eigenvector theorem to a computed direction.

## Canonical learner publication

Independent canonical learner review (not included in public edition) binds the exact additive map, actual root/external tiny hand-demo execution (not included in public edition) and original-app desktop guide/code/report/071/return path. Original scientific sources and first observations remain at historical stage paths. No new principal attempt or full 31-case replay accompanies this publication.
