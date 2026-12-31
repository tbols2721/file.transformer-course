# Historical perceptron: source and recreation boundary

This source note identifies the historical mechanism and the explicitly local conventions used in the [tutorial](TUTORIAL.md) and retained report (not included in public edition). Original planning and page-reading receipts remain preserved at their historical paths; the scalar implementation and one finite local study are now available.

## Primary source and the selected mechanism

Frank Rosenblatt, *The perceptron: A probabilistic model for information storage and organization in the brain*, Psychological Review 65(6), 386–408 (1958). [Original Stanford-hosted scan](https://web.stanford.edu/class/psych209a/ReadingsByDate/01_30/Rosenblatt58Perceptron.pdf). Hosting provides access; it does not establish an open license. Keep links and original explanations rather than distributing the scan or source figures.

The source distinguishes sensory, association and response stages; one association stage can be omitted. Fixed association thresholds admit activation at equality. Response source sets may overlap. Figure 2 uses feedback inhibiting a response's source-set complement. The analysis separates predominant activity from postdominant feedback. Alpha gives an active association cell one value increment per unit time; inactive cells gain zero. One reinforced source-set gain equals its active-cell count. Alpha is not conditional on classification error, and the membership-summing table note concerns beta/gamma. Printed 397 separately analyzes probabilistic learning curves; reproducing that analysis is outside this local recreation. [Printed 389–392 and 397](https://web.stanford.edu/class/psych209a/ReadingsByDate/01_30/Rosenblatt58Perceptron.pdf#page=4).

## What was actually checked

The prior primary transcription (not included in public edition) and source evidence receipt (not included in public edition) preserve page locators and the earlier visual-reading method. This author reopened the primary PDF with the web tool and personally inspected the existing rendered images for printed 389, 390, 391, 392 and 397. This is actual visual reading of glyphs, not a claim based on OCR alone. The local PDF and viewed image bytes were rehashed; identities are retained in PRIMARY_READING_RECEIPT.json (not included in public edition). PDF pages are one-based; printed 391 is PDF page 6. No PDF, image or extracted source text is added to the repository.

Especially important: Table 1 uses `N_ar` for active cells and `N_Ar` for total cells. The alpha cell gain is owned by the cell, not separately by each membership. A shared cell's single increment can contribute to two source-set totals. Source-set complement means complement in the whole association bank. It need not be the other response's entire set.

## Reproduction boundary and feasibility

The local scalar implementation reconstructs a selected historical gain mechanism under explicit local phase conventions. It does not reproduce a published benchmark, probabilistic curves, their large-system assumptions, biological behavior or Mark I hardware. Its six-bit task, sixteen association units, teacher forcing, discrete scores, initialization, split, schedule and comparisons are local conventions. The original proposal protocol (not included in public edition) and frozen executed protocol (not included in public edition) preserve those definitions and their dated filename/status provenance.

The first teaching goal is to derive a finite state transition, not to train a modern differentiable network. Threshold inequalities, set intersections/complements, finite sums and indexed recurrences suffice. Exact rational fixtures can independently check every state without autodiff or Adam. A later local map comparison can test whether its specified representation exposes a chosen signal; it cannot prove that the original biological theory is correct.

The working paper program (not included in public edition) already identifies this mechanism. The local definitions make timing and ownership choices inspectable. An optional modern mistake-update perceptron would need its own source and derivation and would be explicitly a different algorithm. None is proposed for implementation in this first scope.

## Prerequisites and gaps to teach locally

Use [proofs and counterexamples](../../lessons/02_algebra/010_proofs_and_counterexamples.md), [recurrences](../../lessons/02_algebra/015_sequences_sums_and_recurrences.md), [vectors and shapes](../../lessons/03_linear_algebra/021_vectors_and_shapes.md), [dot products](../../lessons/03_linear_algebra/022_dot_products_norms_and_projections.md), [control flow](../../lessons/04_python/032_control_flow_and_invariants.md), [mutation and copying](../../lessons/04_python/033_collections_mutation_and_copying.md), and [function contracts](../../lessons/04_python/034_functions_scope_and_contracts.md). [NN01](../../research/neural_networks/01_neurons_and_representations.md) already distinguishes representability from learning. [NN07](../../research/neural_networks/07_minibatches_and_held_out_evaluation.md) supplies evaluation custody; its iid bounds must not be applied to an exhaustive, deliberately chosen pattern-family split.

For discussion of the historical probabilistic setting, read [finite sample spaces](../../lessons/06_probability/051_sample_spaces_events_and_probability.md) and [conditioning and independence](../../lessons/06_probability/052_conditional_probability_bayes_and_independence.md). The prescribed pseudorandom map stream is a reproducible computation; mathematical independent random origins are an additional idealized model assumption.

The [full tutorial](TUTORIAL.md) defines response source sets, overlap, complementary inhibition, phase timing, teacher forcing versus endogenous dominance, and persistent alpha gains. No derivative or gradient-descent law is needed for alpha. The [paper 04 tutorial](../04_backpropagation/TUTORIAL.md) supplies a comparison: its learned parameters and chain rule belong to a different mechanism. Its retained outcomes do not predict the local alpha-study outcomes.

## Read the implementation and evidence

Read the scalar model (not included in public edition) through the [math-first code guide](CODE_GUIDE.md), then inspect the all-outcome report (not included in public edition). Primary reading, rational teaching, implementation and stored-result receipts remain distinct evidence. A local mechanism reconstruction is not a proof of the full historical biological or probabilistic theory.