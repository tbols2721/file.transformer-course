# Notebook reconstruction demonstration — frozen protocol 1

Declared on 2026-10-04 before the first principal training run of this notebook
reconstruction. This is separate from the accepted paper experiment. Preserve
every first observation; no accuracy/loss threshold, seed search, checkpoint
selection, or test-driven repair of hyperparameters determines success.

The finite population contains all 336 sequences of length 2, 3, or 4 over data
IDs 3–6. PAD0 fills unused array positions, BOS1 starts the shifted decoder,
and EOS2 terminates each reversed target. One NumPy generator with seed1701
permutes the population once. Select the first64 identities for training, next24
for validation, next24 for test;224 remain unused. Source identities are unique
and all selected partitions are disjoint. Source arrays are(N,4), labels(N,5).
All positions through EOS contribute to the valid-target mean; trailing PAD
positions do not. Input-key masks are separate from this loss selection.

The principal model has width16, two heads, feed-forward width32, and two layers
per encoder and decoder. Use untied embeddings, NumPy float64, post-normalization,
fixed sinusoidal positions, and dropout.1 on embedding sums and residual branches.
No attention-probability dropout is used in this demonstration. Initialize701,
sample minibatches with generator702, and use independent dropout generator703.
Every accepted update samples eight distinct training identities without
replacement within that update; across updates, identities can recur. This is
not an epoch permutation or an exact token-budget match to the paper.

Run exactly120 updates. Label smoothing uses epsilon.1, gold mass.9, zero PAD mass,
and .1/(V−2) on every other non-PAD class, including BOS. Gold BOS is forbidden.
Adam uses beta1=.9, beta2=.98, epsilon1e−9. The schedule is
`D^(-1/2) min(step^(-1/2), step*warmup^(-3/2))`, first step1, factor1,
with educational warmup20; the original paper used4000. Clip the whole owned
gradient vector to norm1. This clipping rule, tiny widths, vocabulary, data, and
short budget are explicit educational choices, not original WMT settings.

Select final update120 in advance. Validation and test are evaluated only after
this fixed final checkpoint; neither changes the budget, seeds, architecture,
schedule, smoothing, or selected model. Report unsmoothed teacher-forced CE and
token accuracy separately from greedy generated-prefix EOS-aware exact sequence
and token matches. Greedy generation suppresses PAD/BOS after full-vocabulary
log-softmax, without renormalizing, and allows at most six emitted tokens. EOS
counts in the reference sequence. Missing/extra tokens prevent exact equality;
missing reference positions count as errors in the token denominator.

Store the full training trace, split identities, initial/final metrics, final
parameter hash, runtime and protocol/source hashes. Report a fixed training-only
constant-target baseline and the unchanged-source-plus-EOS baseline; neither
selects or replaces the model. Rotate test sources by one row while preserving
labels as a separately declared matching-source diagnostic. This corruption
comparison is not a retrained ablation or a claim that every component is needed.

Fit the constant-target baseline by counting complete non-PAD target tuples in
the training partition only, including EOS. Select the most frequent tuple;
break equal counts by ascending lexicographic token tuple. Repeat that exact
sequence, length, and EOS for every validation/test source. Do not estimate a
new length or any token from validation/test labels. Record this tuple/count.

Numerical gates concern finite values, exact shapes, disjoint identities,
correct token counts, fixed update count, gradient checks, and reproducible
execution. Accuracy is an observation. The study does not recreate translation,
BLEU, natural-language understanding, a new alphabet, or longer-length transfer.
Learner-directed modifications belong to explicitly separate experiments;
they must not silently replace this frozen demonstration record.
