# Chapter 53: ML interview practice — 60 questions with model answers

These are teaching prompts and reference answers, not leaked questions or a lab's
scoring rubric. Preparation advice is my estimate. Explain, derive, give a failure
case, then propose a test. A memorized answer alone does not demonstrate the skill.
Technical basis: repository Chapters 6–10, 15–25, 31–37 and the paper explainers
linked below. Chapters 39–44 (Part V) are the deeper companions.

## Attention and transformers

### Q01. What do Q, K and V do?
**Answer:** A query is compared with keys to determine normalized weights; those
weights combine values. Learned projections let compatibility and retrieved content
use different representations. Trace the sequence and head dimensions before multiplying.

### Q02. Why divide scores by sqrt(d_k)?
**Answer:** Under independent zero-mean unit-variance coordinates, a dot product's
variance grows with d_k. Scaling controls score variance and softmax saturation.
The assumptions need not hold exactly for learned activations; inspect their distribution.

### Q03. What does a causal mask prevent?
**Answer:** It prevents a query from attending to future positions. Target shifting
is also required: predicting the current input token leaks the answer even with a
correct causal mask. Test that changing a future token leaves earlier logits unchanged.

### Q04. Why multiple heads?
**Answer:** Heads provide distinct learned similarity and value subspaces. Their
outputs are concatenated and projected. This does not imply each head has a unique
human-interpretable function; ablation and interactions must be tested.

### Q05. Why is position information needed?
**Answer:** Content-only self-attention is permutation equivariant absent masks or
other order signals. Positional encodings make order available. Causality introduces
structure but does not make an explicit position mechanism redundant in general.

### Q06. Pre-norm versus post-norm?
**Answer:** They place normalization before a sublayer or after residual addition.
Pre-norm preserves a direct residual gradient path; training behavior also depends
on initialization and schedule. Compare matched training recipes, not isolated labels.

### Q07. Does FlashAttention approximate attention?
**Answer:** Dense FlashAttention changes execution and memory traffic while retaining
softmax attention mathematically. Floating-point order can change outputs slightly.
It avoids storing full score/probability matrices; dense arithmetic remains quadratic
in sequence length. See [explainer](../../paper/explainers/dao_flashattention_2205.14135.md).

### Q08. What is the transformer's FFN doing?
**Answer:** It applies learned nonlinear feature transformations independently at
each token position; attention mixes information across positions. The combination
matters. A key-value-memory interpretation can be useful but is not a complete theory.

## Optimization

### Q09. Why accumulate gradients?
**Answer:** To form an effective batch from smaller microbatches without holding all
activations at once. Normalize by the intended sample/token count, step once, and
account for distributed averaging; summing already averaged unequal batches is biased.

### Q10. AdamW versus L2 with Adam?
**Answer:** AdamW applies weight decay separately from the adaptive gradient update.
An L2 penalty enters the gradient and is rescaled by Adam's moments, so it is not
generally equivalent. Parameter grouping and decay exclusions must be explicit.

### Q11. Why warm up?
**Answer:** Warmup limits early update magnitudes while activations and optimizer
statistics settle. It can help stability, but is not a universal cure. Inspect loss,
gradient norms and update norms before declaring the schedule responsible.

### Q12. What does clipping change?
**Answer:** Global norm clipping rescales an oversized gradient while preserving its
direction. It changes the update, not the underlying loss. Log clipping frequency;
persistent clipping may hide a bad learning rate or numerical bug.

### Q13. What is a fair optimizer comparison?
**Answer:** Match data, model, evaluation, budget axis and tuning effort. Tune each
optimizer appropriately within the declared budget, then confirm on held-out runs.
Using one optimizer's favorable schedule for all competitors can mislead.

### Q14. Why can larger batches hurt a fixed-budget comparison?
**Answer:** They alter gradient noise and, at fixed tokens, reduce optimizer steps.
The schedule and learning rate may need adjustment. Separate equal-token from
equal-update and equal-wall-time comparisons.

### Q15. Training loss decreases but validation worsens. What next?
**Answer:** Check split leakage, data drift, metric definitions and evaluation mode;
then test overfitting with learning curves and controlled regularization/data changes.
Do not infer a single cause from the curve alone.

## Numerics

### Q16. Why subtract the maximum in softmax?
**Answer:** Adding a common offset leaves softmax unchanged algebraically. Subtracting
the maximum bounds exponentials above by one, preventing positive overflow. A row
with every score masked needs explicit treatment to avoid undefined normalization.

### Q17. bf16 versus fp16?
**Answer:** bf16 allocates more bits to the exponent and fewer to the significand
than fp16. This broadens range while reducing precision near a given magnitude.
Neither replaces careful reduction precision or numerical checks.

### Q18. What does loss scaling fix?
**Answer:** It can protect small low-precision gradients from underflow by scaling
the loss, then unscaling gradients before clipping and stepping. It cannot repair
forward overflow or invalid data; nonfinite steps need appropriate handling.

### Q19. Why can equivalent kernels disagree?
**Answer:** Floating-point addition is not associative. Different tilings and reduction
orders accumulate different rounding errors. Compare to a higher-precision reference
using justified tolerances and task-level checks.

### Q20. How do you localize a NaN?
**Answer:** Find the first nonfinite tensor with staged checks from inputs through
forward, loss, backward and optimizer state. Reproduce a small batch, increase
precision, and inspect offending operations rather than replacing NaNs silently.

### Q21. Is quantization just casting?
**Answer:** It maps values into a restricted representation with scales and often
zero points, grouping and calibration choices. Errors depend on distribution and
outliers. Evaluate end-to-end quality and real memory, including metadata and caches.

## Data

### Q22. Why deduplicate before splitting?
**Answer:** Copies crossing train and evaluation splits can inflate apparent
generalization. Cluster related documents before splitting when possible; exact
hashes alone miss near-duplicates and semantic contamination.

### Q23. What does packing change?
**Answer:** It fills token blocks with multiple examples for efficiency. Boundaries,
attention masks, position handling and loss masks determine whether examples can
condition on one another. State the intended training objective explicitly.

### Q24. Why store tokenizer revision?
**Answer:** Tokenization defines IDs, sequence lengths and the model's prediction
units. A changed tokenizer can invalidate checkpoints and perplexity comparisons.
Store special-token conventions and preprocessing along with vocabulary revision.

### Q25. Can perplexities from different tokenizers be ranked directly?
**Answer:** Usually not: per-token uncertainty uses different units. Use a common
representation or an explicitly normalized measure, and account for preprocessing.
Lower per-token perplexity alone need not mean a better text model.

### Q26. What must data provenance capture?
**Answer:** Source, acquisition revision/date, permissions, transformations, exclusions,
splits and checksums. A checksum identifies bytes, not permission or representativeness.
Keep the chain from raw material to the exact training token stream.

### Q27. How detect a broken dataloader?
**Answer:** Inspect decoded batches, boundaries, labels, masks and sample IDs; test
coverage and duplication across workers/ranks. Overfit a small controlled set.
A smoothly falling loss can coexist with repeatedly training on the wrong subset.

## Distributed training

### Q28. What does DDP synchronize?
**Answer:** Standard data parallelism replicates model state and reduces gradients
across ranks. It does not automatically partition your dataset correctly; each
rank must receive the intended distinct examples with compatible step counts.

### Q29. What does state sharding save?
**Answer:** Depending on the scheme, it distributes optimizer states, gradients and
parameters across devices. Communication and temporary materialization remain.
Account for peak memory, not merely persistent shards.

### Q30. Data versus tensor parallelism?
**Answer:** Data parallel workers process different data with replicated parameters;
tensor parallel workers divide operations/weights of one model. The latter often
requires communication within layers and depends strongly on interconnect behavior.

### Q31. Why can more GPUs make a small job slower?
**Answer:** Communication, synchronization, launch overhead and load imbalance can
exceed saved compute. Match the workload axis, measure steady intervals, and inspect
collectives before extrapolating large-model scaling from a small model.

### Q32. What belongs in a resumable checkpoint?
**Answer:** Model, optimizer, scheduler, scaler if used, step counters, RNG and data
position/sampler state, plus immutable configuration and data identifiers. Verify
interrupted versus uninterrupted execution under controlled conditions.

### Q33. Why can gradient accumulation deadlock?
**Answer:** Ranks may enter different collective sequences or take different numbers
of microsteps. Ensure consistent control flow and correct synchronization boundaries.
A local exception can leave other ranks waiting for a collective that never arrives.

### Q34. How compare distributed losses fairly?
**Answer:** Aggregate loss sums and valid-token counts, then divide globally. An
unweighted mean of per-rank means is wrong when valid counts differ. Confirm that
padding, accumulation and gradient reduction implement the same intended objective.

## Inference

### Q35. What does a KV cache save?
**Answer:** It reuses keys and values of previous positions during autoregressive
decoding. It does not eliminate current-query attention over that history; cache
memory grows with layers, KV heads, head width, context and active sequences.

### Q36. Prefill versus decode?
**Answer:** Prefill processes the prompt; decode produces successive output tokens
conditioned on prior tokens. Their parallelism and bottlenecks differ. Measure
time to first token and inter-token latency separately under representative load.

### Q37. Why continuous batching?
**Answer:** It lets completed requests leave and new requests enter between generation
iterations, reducing idle capacity from unequal lengths. Scheduling must balance
throughput, fairness, cache pressure and tail latency.

### Q38. What does paged attention solve?
**Answer:** It manages KV cache blocks without demanding a single contiguous region
per sequence, enabling efficient allocation and sharing. It does not remove cache
capacity limits. See [explainer](../../paper/explainers/kwon_vllm_pagedattention_2309.06180.md).

### Q39. Does GQA change weight memory or cache memory?
**Answer:** Sharing keys/values across multiple query heads directly reduces KV cache
relative to full multi-head attention at the same query-head count. Projection
parameter counts also change; whole-model weight savings depend on architecture.

### Q40. When can speculative decoding help?
**Answer:** A cheap draft proposes tokens and a target verifies them. Benefit depends
on draft cost, acceptance and workload. A correct acceptance procedure can preserve
the target sampling distribution; arbitrary accepting/rejecting does not.

### Q41. Why is tokens/second an incomplete requirement?
**Answer:** It omits input/output distinction, aggregate/per-request rate, lengths,
concurrency, latency quantiles, quality and hardware. A server can hit throughput
while making individual users wait too long.

## Evaluation

### Q42. Validation versus final test?
**Answer:** Validation informs choices; the final test estimates performance of the
selected procedure on held-out data. Repeatedly selecting on a test set makes it
part of development, even if its filename still says test.

### Q43. Why paired evaluation?
**Answer:** Comparing systems on the same items controls item difficulty and exposes
disagreements. Uncertainty should preserve pairing and the relevant sampling unit;
multiple variants from one document are not independent observations.

### Q44. What does a bootstrap interval assume?
**Answer:** Resampling approximates variability under a chosen sampling model. It
requires representative units and appropriate handling of dependence, such as
cluster resampling. It does not repair contamination or an invalid metric.

### Q45. Why repeat seeds?
**Answer:** Training randomness can change results. Multiple seeds characterize some
recipe variability, while evaluation-item uncertainty is a different source.
Report both when material; selecting the best seed biases the claimed procedure.

### Q46. How validate a model judge?
**Answer:** Compare with carefully collected human judgments, examine disagreement
slices, order effects and sensitivity to response style. Pin judge revision and
prompt. Agreement on easy items alone does not establish validity on hard ones.

### Q47. What is calibration?
**Answer:** Confidence is calibrated when predictions assigned a given confidence
are correct at roughly that frequency for the evaluated distribution. Good accuracy
does not imply calibration; check bins and proper scoring rules with uncertainty.

### Q48. What would make you distrust an improvement?
**Answer:** Unmatched budgets, contamination, inconsistent preprocessing, selection
across many trials, disappearing gains across seeds or important slice regressions.
Investigate these before declaring the method better generally.

## Post-training

### Q49. What does SFT optimize?
**Answer:** Usually token negative log-likelihood on demonstrations, often masking
prompt tokens. The chat template and loss mask define which continuations are
rewarded; a mask bug changes the objective even when the code runs.

### Q50. What does a reward model learn?
**Answer:** It fits a proxy for observed preferences or task reward under a training
distribution. It is not an oracle for human values. Optimization can exploit its
errors, so hold out evaluations and inspect failure cases.

### Q51. Why penalize divergence from a reference policy?
**Answer:** A KL term can constrain movement away from a reference while optimizing
reward. This helps manage drift but cannot guarantee safety or correctness. State
the direction, estimator and coefficient of the KL being used.

### Q52. What does DPO need?
**Answer:** Preference pairs, a policy and typically reference-policy log probabilities.
It increases the preferred-versus-rejected relative log-probability margin against
the reference. Winning-answer likelihood need not rise in absolute terms.

### Q53. What makes a verifiable reward useful and dangerous?
**Answer:** An executable checker gives scalable task feedback, but the policy may
exploit checker bugs or irrelevant shortcuts. Separate training and held-out checkers,
test adversarial edge cases, and distinguish reward from the intended objective.

### Q54. Why can reasoning gains depend on inference budget?
**Answer:** Longer sampling or search changes opportunities to find a correct answer.
Compare quality against tokens, latency or cost under the same selection protocol.
A better best-of-many score is not automatically a better single-sample policy.

## Safety

### Q55. What is a threat model?
**Answer:** An explicit account of assets, adversary goals/capabilities, access and
failure consequences. It defines what an evaluation is testing. Without it, a
collection of alarming examples cannot establish the scope of a vulnerability.

### Q56. Does a refusal benchmark establish safety?
**Answer:** No. It measures behavior under its prompts and scoring rule. Assess
harmful compliance, benign over-refusal, adaptive attacks and relevant deployment
conditions. Passing one test does not justify a universal safety claim.

### Q57. Why distinguish capability from propensity?
**Answer:** A system may be able to perform an action yet usually not choose it under
a given policy and environment. Test both what it can do under elicitation and
what it actually does in realistic settings, with clearly bounded claims.

### Q58. Does a probe show causal use of a feature?
**Answer:** Decodability establishes information accessible to the probe, not that
the model uses it for the behavior. Use controls and interventions, while checking
that interventions do not merely cause broad distribution shift or damage.

### Q59. How evaluate a safety mitigation fairly?
**Answer:** Compare attack success and benign utility under matched access and budgets;
include adaptive tests and held-out cases. A mitigation that blocks every request
has a different tradeoff from one that discriminates harmful use successfully.

### Q60. How communicate a discovered vulnerability?
**Answer:** Preserve reproducible evidence, scope impact cautiously, and use the
maintainer's disclosure process with appropriate access controls. Share enough for
verification without exposing private data or enabling unnecessary harm. Separate
observed behavior from speculation about deployment-wide impact.

## Reading anchors

- [Attention](../../paper/explainers/attention_is_all_you_need_1706.03762.md)
- [Adam](../../paper/explainers/kingma_adam_1412.6980.md)
- [Mixed precision](../../paper/explainers/micikevicius_mixed_precision_1710.03740.md)
- [ZeRO](../../paper/explainers/rajbhandari_zero_1910.02054.md)
- [DPO](../../paper/explainers/rafailov_dpo_2305.18290.md)
- [Probe controls](../../paper/explainers/hewitt_liang_control_tasks_probes_1909.03368.md)

[from docs] Primary papers supporting the linked explainers (fetched for this chapter):
[Transformer](https://arxiv.org/abs/1706.03762),
[FlashAttention](https://arxiv.org/abs/2205.14135),
[PagedAttention](https://arxiv.org/abs/2309.06180).
Other answers are tutorial synthesis and proposed interview explanations (my estimate),
not statements of any employer's questions or acceptance criteria.
