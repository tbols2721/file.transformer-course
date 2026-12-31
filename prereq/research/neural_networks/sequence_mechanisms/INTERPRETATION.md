# Reading loss and memory evidence in the first NN14 study

This learner supplement explains the first-study report (not included in public edition) and its literal saved study (local/historical artifact omitted), SHA `d819e2c10d1af4c30e63fdc48ada69c5698a171af8be9305b74dbb606a61e641`. The finite negative study and this teaching page have separate accepted reviews. The constructed seven-logit example is hypothetical and establishes no observed cause of the study’s constant predictions. No model, sampler, evaluation or study was run to write it.

## 1. The objects: logits, probabilities, decisions, and targets

Read [072: finite entropy, cross-entropy, and KL divergence](../../../lessons/09_information_and_learning/072_finite_entropy_cross_entropy_and_kl_divergence.md) for distributions and average surprise. Read [073: stable log-sum-exp, softmax, and log loss](../../../lessons/09_information_and_learning/073_stable_log_sum_exp_softmax_and_log_loss.md) for logits and stable evaluation. Here we use real-arithmetic formulas, not a numerical implementation.

The task has seven possible output classes: four data symbols `0,1,2,3`, QUERY `4`, BLANK `5`, and PAD `6`. A **logit** \(\ell_j\) is a real score for class \(j\); it need not be a probability. The exponential \(e^{\ell_j}\) is positive. The **normalizer**

\[
Z=\sum_{j=0}^{6}e^{\ell_j}
\]

turns scores into a probability distribution \(p_j=e^{\ell_j}/Z\). Say “probability of class j equals exponential score j divided by the sum of all exponential scores.” The natural logarithm \(\ln\) is inverse to the exponential. Natural-log loss is measured in **nats**.

For a single correct target \(y\), cross-entropy loss is

\[
-\ln p_y=\ln Z-\ell_y.
\]

It measures probability assigned to the correct label. With empirical target proportions \(q_j\), average cross-entropy is \(-\sum_jq_j\ln p_j\); a zero target proportion contributes zero. Here queried targets are balanced among the four data symbols, so \(q_0=q_1=q_2=q_3=1/4\) and the other three proportions are zero. We derive that balance in section 3 instead of assuming independent tokens.

An **argmax decision** selects the largest score: \(\hat y=\arg\max_j\ell_j\). Dividing all positive exponential scores by the same Z does not change their ordering. Accuracy asks whether this discrete decision equals the target; CE inspects the full probability distribution. A distribution can change substantially without its largest component changing. Argmax is a decision rule, not a sample from that distribution.

## 2. An exact input-independent seven-logit counterexample

Construct a predictor that reads no payload or recurrent state. Give class 1 logit \(a>0\), each of the other three data classes logit 0, and each of the three nondata classes logit \(-b\), where \(b\geq0\). It produces the same seven scores at every queried position in every episode:

\[
\ell=(0,a,0,0,-b,-b,-b),\qquad
Z=3+e^a+3e^{-b}.
\]

Class 1 is the unique argmax for every allowed b. With balanced data targets its average CE is

\[
L(a,b)=\ln(3+e^a+3e^{-b})-a/4.
\]

To reconstruct this expression, three quarters of targets have logit 0 and one quarter have logit a; average target logit is a/4. Every target contributes the same log-normalizer. The three nondata classes receive zero target mass, but their probabilities still enter Z and compete with the correct data class.

Hold a fixed and differentiate with respect to b:

\[
\frac{\partial L}{\partial b}
=-\frac{3e^{-b}}{3+e^a+3e^{-b}}<0.
\]

Increasing b suppresses nondata probability and strictly lowers loss for every finite b. It neither changes the argmax nor gives this predictor any payload dependence. This is a mathematical possibility, not an explanation established for the actual trained networks.

### Worked reconstruction A: a = ln 2, b = 0

Here \(e^a=2\), \(e^{-b}=1\), and \(Z=3+2+3=8\). Class 1 has probability 2/8=1/4. Each other data and each nondata class has probability 1/8. The seven probabilities sum to \(1/4+6/8=1\).

One quarter of targets see probability 1/4; three quarters see probability 1/8. Therefore

\[
L_A=\tfrac14\ln4+\tfrac34\ln8
=\tfrac14(2\ln2)+\tfrac34(3\ln2)
=\tfrac{11}{4}\ln2.
\]

The unique hard prediction is class 1 throughout.

### Worked reconstruction B: a = ln 2, b = ln 3

Now \(e^{-b}=1/3\), so \(Z=3+2+1=6\). Class 1 has probability 1/3; each other data class has probability 1/6; each nondata class has probability 1/18. Check the sum: \(1/3+3/6+3/18=1\).

\[
L_B=\tfrac14\ln3+\tfrac34\ln6
=\ln3+\tfrac34\ln2
=\ln6-\tfrac14\ln2.
\]

The exact reduction is

\[
L_A-L_B=2\ln2-\ln3=\ln(4/3)>0.
\]

The hard outputs are still class 1 at all three queries: `[1,1,1]`. No input symbol was read or retained. We have changed the allocation of probability among seven classes, not the predictor's access to episode information.

### What this witness does and does not explain

The first study's saved predictions are constant `[1,1,1]` for all tested payloads, delays, configurations, and seeds. Its validation CE decreased, and its hard accuracies remained weak. The constructed logits show why loss decrease alone cannot establish memory. They do **not** establish that the actual training trajectory had logits of this form or that nondata suppression caused its loss decrease: per-row logits and per-row CE were not archived. We neither recover those unavailable values nor call a model again.

The analytic four-data-symbol uniform baseline has CE ln 4 and assigns zero probability to nondata classes. Its hard class-0 accuracy is a separate decision convention. A learned seven-class head with finite logits assigns positive mass to all seven classes. This distinction matters when interpreting its CE relative to the analytic distribution baseline; it does not excuse weak payload predictions.

## 3. Correlated triples: enumerate before multiplying probabilities

Let the payload be \((a,b,c)\) with each coordinate in \(\{0,1,2,3\}\). This a and b are payload symbols, separate from the real logit parameters in section 2. The held-out payload bucket is

\[
(a+b+c)\bmod4=3.
\]

For each chosen a and b there is exactly one c in the four-symbol set satisfying the equation. Thus the bucket contains \(4\times4=16\) triples. Here is the complete inventory; every row has sum congruent to 3 modulo 4.

| a | b | c | a | b | c |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 3 | 2 | 0 | 1 |
| 0 | 1 | 2 | 2 | 1 | 0 |
| 0 | 2 | 1 | 2 | 2 | 3 |
| 0 | 3 | 0 | 2 | 3 | 2 |
| 1 | 0 | 2 | 3 | 0 | 0 |
| 1 | 1 | 1 | 3 | 1 | 3 |
| 1 | 2 | 0 | 3 | 2 | 2 |
| 1 | 3 | 3 | 3 | 3 | 1 |

Each value of a appears four times, once for each b. Each value of b appears four times, once for each a. For a fixed c and each a, exactly one b solves the modular equation, so each c also appears four times. Every queried position therefore has a uniform marginal: 4/16=1/4 for each data symbol. Across the three positions, each symbol occurs 12 times among 48 targets.

A constant class-1 predictor has 12/48=1/4 token accuracy. Its entire predicted triple is correct only for the single payload `(1,1,1)`: exact-triple accuracy 1/16. The expression \((1/4)^3=1/64\) would require independence of the three correctness events. It is invalid here. If the first two target coordinates equal 1, the modular law forces the third coordinate to equal 1; the events are correlated. Equivalently,

\[
P(a=1,b=1,c=1)=P(a=1)P(b=1\mid a=1)P(c=1\mid a=b=1)
=\tfrac14\cdot\tfrac14\cdot1=\tfrac1{16}.
\]

Constant `(0,0,0)` is excluded: its sum is 0, placing it in bucket 0. Its held-out exact-triple accuracy is zero, despite the same 1/4 token accuracy. The identity of the fixed hard prediction affects triple accuracy when coordinates are constrained.

### Connect the inventory to the saved counts

Test_seen repeats these 16 payloads at four delays 0,1,2,4: 64 episodes, 192 queried tokens. Constant `[1,1,1]` gets 4 complete triples and 48 tokens correct: 4/64=1/16, 48/192=1/4. Test_long repeats them at delays 8,10: 32 episodes, 96 queried tokens; it gets 2 triples and 24 tokens correct. At each individual delay the counts are 1/16 triples and 12/48 tokens. These are precisely the counts reported for all twelve selected models in the saved record.

The hard class-0 frequency baseline instead has zero correct held-out triples at every delay. The last-symbol buffer repeats c at all three queries: its third query is always right, and the first and second are each right on four of the sixteen payloads. Its token accuracy is \((4+4+16)/48=1/2\). It gets a triple right exactly when a=b=c. The modular constraint \(3a\bmod4=3\) has the single solution a=1, so its exact-triple accuracy is again 1/16. The full payload protocol oracle stores all three symbols and gets all queries right; it is an algorithmic baseline, not a trained network.

## 4. Connect the interpretation to recurrence and Transformer code

In the [NN14 chapter](../14_sequence_networks_and_temporal_gradients.md) and [complete task code guide](TASK_GUIDE.md), a Boolean state mask and a loss weight have different jobs. PAD's false state mask selects the identity state branch. Active BLANK has zero output loss weight but a true state mask: recurrence still advances. QUERY has a true state mask and a positive output weight. A model may change scores for frequent target classes while failing to retain the three payload symbols. Neither masking nor weighting makes low CE sufficient evidence for payload memory.

For a connected reconstruction in the delivered Transformer materials:

- [Notebook 07: token loss, smoothing, and tying](../../../documents/03_transformer/notebooks/07_token_loss_smoothing_and_tying.ipynb) links distribution-level loss to target selection and parameter sharing. Its [backward implementation](../../../documents/03_transformer/notebooks/backward.py), `token_cross_entropy` at line 108, uses an explicit selected-token loss policy and optional smoothing. Those conventions must be read rather than silently assumed equal to NN14's query weights.
- [Notebook 10: greedy, beam, EOS, and failures](../../../documents/03_transformer/notebooks/10_greedy_beam_eos_and_failures.ipynb) connects probabilities to discrete decoding decisions and their failure modes.
- The [original scoped Transformer model](../../../documents/03_transformer/model.py) contains `token_cross_entropy` at line 116, which computes mean negative log probability using shifted log-sum-exp, and `greedy` at line 340, which repeatedly takes argmax without target labels. That simple original greedy method emits a fixed length and has no EOS or padding convention; do not transfer the notebook's richer policies to it implicitly.
- [Notebook reconstruction guide](../../../documents/03_transformer/notebooks/README.md) explains the ordinary reading and practice route. This page does not run those notebooks or extend their recorded evidence.

The shared lesson is to inspect both the probabilities used by the objective and the discrete decisions used by the task metric. These links do not claim equivalence between delayed copying, autoregressive translation, greedy decoding, or beam search.

## 5. Four interpretation questions with complete solutions

### Question 1: Does lower CE prove retained information?

Keep a=ln 2 fixed and change b from 0 to ln 3 in section 2. Find the two normalizers, the CE change, and the three-query hard outputs. Decide whether the predictor demonstrates memory.

**Solution.** The normalizers are 8 and 6. Average target logit remains ln 2/4, so the loss reduction is ln 8−ln 6=ln(4/3). The class-1 logit ln 2 exceeds all other data logits 0 and all nondata logits −b in both cases, giving `[1,1,1]` before and after. The constructed predictor is input-independent by definition and demonstrates no payload memory. CE decrease alone does not identify memory or the actual trained mechanism.

### Question 2: Why is cubing token accuracy wrong?

For the sixteen bucket-3 payloads, compare a fixed class-1 decision at each query with a fixed class-0 decision. Give correct token and complete-triple counts, and identify the missing assumption in `(1/4)^3`.

**Solution.** Each symbol appears four times in each position. Either fixed decision is right on twelve of the forty-eight targets, hence token accuracy 1/4. `(1,1,1)` belongs to bucket 3 and is one complete payload, hence class 1 gets one of sixteen triples right. `(0,0,0)` belongs to bucket 0, hence class 0 gets no held-out triple right. The correctness events across positions are not independent because c is determined by a and b modulo 4. For class 1 the conditional probability of a correct third position given two correct positions is 1, not 1/4.

### Question 3: What do BLANK and zero weight permit?

An episode has payload `(0,1,2)`, two BLANK positions, three queries, and PAD to length sixteen. Explain why zero loss weight on BLANK does not freeze the hidden state, and what evidence would be needed before interpreting CE reduction as memory.

**Solution.** Its active positions are the first eight: three payload, two BLANK, three queries. The state mask is true on both BLANK positions, so recurrent forward equations still update hidden state (and cell state for LSTM). Loss weight is zero there, removing a direct logit-loss seed, not future gradients through the recurrent path. False PAD masks freeze the state instead. To support memory, predictions must depend on the preceding payload and correctly reproduce its three coordinates across held-out identities/delays, with suitable baselines and the frozen selection policy. A lower distribution-level objective or a constant prediction is insufficient. The actual saved first study supplies constant predictions, not successful copying.

### Question 4: Transfer the lesson to a decoder

Suppose two distributions have the same unique highest-probability token but different probability assigned to the correct target. Can cross-entropy change while greedy output stays fixed? Does a greedy failure prove that all other decoding policies fail?

**Solution.** Yes. Greedy output depends only on which score is largest. CE is −ln of the correct-target probability and changes when that probability changes, even if its rank does not. Section 2 is an exact witness. A failure under greedy does not evaluate beam search, sampling, or a different length/EOS policy; each policy requires its own declared task and evidence. Conversely, trying another decoder does not retroactively prove that a trained model retained the information needed by this delayed-copy task. The present study's constant outputs and fixed budget remain the recorded result.

## Checkpoint

You can distinguish a logit from a probability, a probability from an argmax decision, and token accuracy from complete-triple accuracy. You can derive a loss decrease with no information retention, enumerate correlated targets before computing joint success, and keep state masks separate from output loss weights. The constructed counterexample is explanatory algebra; the saved first study is evidence about twelve specific runs. Neither is a general impossibility theorem, a causal reconstruction of uncaptured logits, or an invitation to relabel a failed learning result as successful memory.


## Reading and provenance

Return to the [complete chapter](../14_sequence_networks_and_temporal_gradients.md) or [task code guide](TASK_GUIDE.md). The interpretation review (not included in public edition) accepts this finite algebra and all four solved questions; the study review (not included in public edition) separately accepts its saved negative outcome. Neither review supplies uncaptured logits, a causal training diagnosis or a broader successful memory result.
