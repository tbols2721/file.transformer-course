# Nature 1986 six-bit symmetry — frozen local protocol v1

Declared 2026-10-04 before principal training. Root selected Nature Figure 1,
not the family-tree study, a generic XOR exercise, or the companion chapter's
different 1,208-presentation result. An independent reviewer must clear this
protocol and numerical/control fixtures before the first principal execution.
Preserve every first observation and any failed execution history. No accuracy
threshold, seed preference or loss-decrease requirement determines delivery.

## Data, ownership and published/local conventions

Enumerate all 64 vectors in lexicographic product order over (0,1)^6. Target 1
means equality with the reversed vector, giving 8 positives and 56 negatives.
Store finite plain float64 X(64,6), y(64,1). Training covers the complete domain;
there is no held-out partition, confidence interval or unseen-data claim.

Use a fully connected 6–2–1 sigmoid network with 17 owned float64 coordinates:
W1(6,2), b1(2,), W2(2,1), b2(1,). Flat order is W1 row-major, b1, W2, b2.
Use one NumPy default_rng(seed), drawing uniform[-.3,.3] into the entire flat
17-vector, including bias coordinates. The bias draw rule and NumPy generator
are explicit local conventions; the historical seed and bias initialization
details are not recovered. Velocity starts at zero.

The objective is E=.5*SUM_cases(p-y)^2, not BCE and not a mean. At each sweep
evaluate one full-domain gradient at the unchanged previous parameters, then
commit v_new=.9*v-.1*g_sum and theta_new=theta+v_new simultaneously. One sweep
means one such update. Sigmoid forward uses overflow-safe positive/negative
branches. Reject malformed/nonfinite inputs or arithmetic before commit.

## Fixed runs and records

Run seeds [0,1,2,3,4], exactly 1,425 sweeps each. No retries, early stopping,
best-seed selection, hyperparameter change or extension after observing results.
Record EVERY sweep with:

- loss_before: E(theta_(s-1)); gradient_norm_before: ||g(theta_(s-1))||2.
- loss_after: E(theta_s); velocity_norm_after: ||v_s||2.
- sweep: the committed positive update count s.

Save snapshots at sweeps [0,1,25,100,500,1000,1425], where 0 is initialization
and positive numbers mean that many completed updates. Each snapshot includes
parameters, velocity, hidden activations, all 64 probabilities, half-SSE and
metrics. Every final record includes all parameters, velocity, predictions,
confusion counts, both class recalls, accuracy and error count. Classification
uses probability>=.5, including ties. An always-negative baseline has 56/64
accuracy and positive recall 0; do not summarize learning by accuracy alone.

For every seed, serialize a checkpoint at sweep 500 into canonical JSON bytes
(sorted keys, fixed separators, allow_nan=False), restore a fresh state and run
the 925 remaining updates. Require exact equality of every suffix trace row,
every remaining snapshot and the final checkpoint. This is a replay of the
same declared trajectory, not an extra candidate or performance selection.
Checkpoint parameters, velocity, committed sweep, budget and data fingerprint;
principal updates consume no further RNG after initialization.

## Supplied Figure 1 snapshot — separate evidence

Evaluate the rounded published coordinates without training. In input order
top-to-bottom, hidden rows are [14.2,-3.6,7.2,-7.2,3.6,-14.2] and
[-14.2,3.6,-7.1,7.1,-3.6,14.2], hidden biases [-1.1,-1.1], output weights
[-8.8,-8.8] and output bias 6.4. Transpose the hidden rows into W1(6,2).
Report every output and class metric. A correct supplied snapshot is not a
learned-run success and does not recover original unrounded coordinates.

## Frozen gradient, update and representation fixtures

Compare every one of the 17 manual gradient coordinates with an independent
existing array-tape route and centered finite differences. Tape sigmoid is
(tanh(a/2)+1)/2; half-SSE is composed from sub/mul/sum. Do not call the manual
loss_gradient inside the tape or numerical-loss evaluator.

Fixtures, all evaluated on the complete fixed domain:

1. Moderate: theta=linspace(-.23,.31,17), float64.
2. Saturation: W1=linspace(-12,12,12).reshape(6,2), b1=[-15,15],
   W2=[[8],[-9]], b2=[.4], all float64.

Use h=[1e-4,1e-5,1e-6] for all 17 centered coordinate differences at EACH
fixture. Tape/manual loss and gradient comparison use atol=1e-12, rtol=1e-10;
finite differences use atol=1e-7, rtol=1e-5. Compare coordinatewise with
abs(a-b)<=atol+rtol*max(abs(a),abs(b)); require finite values/discrepancies and
record each coordinate, error and allowance. All steps must pass; do not select
the most favorable h afterward. This makes 10 gradient/loss groups: two
loss+tape and two gradient+tape groups, plus six numerical-gradient groups.

Momentum hand fixture: theta=linspace(-.2,.2,17), velocity=linspace(.04,-.04,17),
gradient=linspace(-.3,.1,17). Require independently computed exact arrays for
v_new and theta_new. Test output probability invariance after swapping hidden
columns/biases/output rows, and test known symmetric/non-symmetric cases in
the supplied Figure 1 snapshot. These are algebra/representation tests, not
requirements for a unique coordinate pattern in learned networks.

## Seven negative controls, fixed before principal execution

Require actual detection/rejection of each:

1. Missing output sigmoid derivative while retaining half-SSE: the moderate
   fixture gradient disagrees with independent tape/finite differences.
2. Overwritten shared case contributions (last row only): the full-domain
   gradient comparison fails.
3. Mean gradient with unchanged epsilon: known update differs by factor 64 in
   its gradient contribution; reject against the sum-gradient step fixture.
4. Wrong gradient sign: the momentum hand fixture fails.
5. Previous gradient substituted for stored velocity: nonzero-velocity hand
   recurrence differs from the specified state transition.
6. Reset velocity at a nonzero-velocity interior tiny-fixture checkpoint:
   continuation differs from uninterrupted trace/state.
7. Manifest violations: flipped symmetry label, duplicate/missing vector or
   an unreported extra update must each fail the data/budget audit (one control
   group records all three rejection outcomes).

A broken training implementation need not fail learning; control success is
detection by the stated independent numerical/state/manifest check.

## Runtime, execution history and review

Use root .venv/bin/python, CPython 3.14.8/NumPy 2.5.3, and set
OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1, MKL_NUM_THREADS=1 before importing
NumPy. Record executable/prefix/platform, NumPy build/loaded BLAS evidence and
observed backend thread count when inspectable; environment declarations alone
are not described as measured thread counts. No package/global environment
change is required. Run meaningful named unit tests without skips, all frozen
audits/controls, exact data and budget checks, five resumes and source-hashed
full evidence. Test replay from repository root and an external directory.

Retain each completed uninterrupted trajectory before its resume verification.
If a training or resume calculation raises, retain every already observed trace
row/snapshot and the last committed checkpoint alongside failure metadata.
This is in-process exception preservation, not power-loss crash durability.
The first principal record must be retained. Later source/evidence repairs are
dated and compared against it; never replace a weak scientific outcome. Source
hashes cover SOURCE.md, this protocol, local implementation/verifier/tests and
the imported tape. Exclude README.md, REPORT.md, pedagogy/navigation, output JSON
and history: navigation may evolve independently, and output exclusions avoid
recursive hashing. This source-inventory convention was finalized before the
first principal execution. Pedagogy files are independently reviewed and registered
separately; frozen algorithm evidence does not depend on later prose edits.

This recreates a small published task/algorithm under declared local random
conventions. It is neither the original seeded trajectory, a global convergence
proof, a generalization result, family-tree reproduction nor biological evidence.
