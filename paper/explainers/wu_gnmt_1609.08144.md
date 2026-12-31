# Google’s Neural Machine Translation System: Bridging the Gap between Human and Machine Translation
**Yonghui Wu et al. (the full team is listed on the PDF’s first page), 2016** · arXiv 1609.08144 · `paper/01_foundations/wu_gnmt_1609.08144.pdf`
**Read this when you reach:** Chapter 07 (the recurrent comparator); Chapter 21 (decoding choices) · **Difficulty:** 4 · **Time:** ~8 min

## The problem (what was broken before)

A translation system must be accurate, fast enough to train and serve, robust to rare words, and unlikely to omit source content. Earlier neural translation results did not automatically solve all these requirements at production scale. The paper presents GNMT, a complete engineering and modeling recipe rather than one isolated mathematical trick.

Its central architecture is a deep LSTM encoder–decoder with attention. The practical problems include sequential computation, large vocabularies, and a tendency for probability-based decoding to prefer short or incomplete outputs. The tutorial encounters GNMT both as a baseline the Transformer beat and as the source of a decoding heuristic it retained.

## The key idea, in plain words

Combine a deeper recurrent model with residual connections, subword wordpieces, an attention placement that permits more parallel work, and efficient inference arithmetic. Then adjust beam-search scoring to account for output length and source coverage.

Wordpieces represent words as sequences of reusable units. Beam search retains several partial translations at each generation step. A coverage penalty uses accumulated attention to discourage leaving source positions unattended. These components address different failure modes; changing one does not automatically fix the others.

## The method, step by step

The decoding score in §7 is:
\[
s(Y,X)=\frac{\log P(Y\mid X)}{lp(Y)}+cp(X;Y),\qquad
lp(Y)=\left(\frac{5+|Y|}{6}\right)^\alpha.
\]
The coverage term is:
\[
cp(X;Y)=\beta\sum_{i=1}^{|X|}\log\left(\min\left(\sum_{j=1}^{|Y|}p_{i,j},1\right)\right).
\]

- \(X,Y\): source and candidate target sequences; \(|X|,|Y|\): their lengths.
- \(P(Y\mid X)\): model's conditional sequence probability.
- \(s\): beam-search ranking score; \(lp\): positive length-normalization factor.
- \(\alpha\): strength of length normalization.
- \(p_{i,j}\): attention weight on source position \(i\) at target step \(j\).
- \(cp\): coverage penalty; \(\beta\): its strength.
- \(\min\): caps accumulated attention at one before taking the log.

First encode the source with stacked LSTMs. The system uses eight encoder and eight decoder layers; the first encoder layer is bidirectional. During decoding, attention connects the bottom decoder layer to the top encoder representation, allowing higher decoder layers to proceed with less dependence on later attention computations. Residual connections help train the stack.

Next expand the beam with predicted next tokens. Accumulate log probabilities and source attention. Rank candidates using the adjusted score rather than only raw sequence probability. Because log probabilities are negative, dividing by a factor greater than one makes a score less negative. This reduces a raw-probability preference for short candidates without adding literal words.

Illustrative arithmetic: a target of length 7 has \(lp=(12/6)^{0.6}\), about 1.516. A log probability of −6 becomes about −3.96 before coverage. If one source position receives total attention 0.5, its coverage contribution at \(\beta=0.2\) is \(0.2\log0.5\), about −0.139. Coverage above one contributes zero after clipping. These are teaching inputs, not a reported decoding result.

The Transformer adopts the length penalty, not this complete recurrent architecture or necessarily its coverage penalty. Tutorial \(Q,K,V\) describe projected attention tensors; GNMT's \(p_{i,j}\) are alignment weights. They are not vocabulary probabilities.

## What they showed (numbers)

Table 5 reports WMT14 English–German single-model results averaged across runs. The word model reaches 23.12 BLEU with CPU decoding time 0.2972 seconds per sentence. The 32,000-wordpiece model reaches 24.61 and 0.1882 seconds. Character modeling gives 22.62 and 0.8011 seconds in its listed configuration: finer units are not cost-free.

For English–French, the text reports wordpiece BLEU of 38.95 averaged over eight separately trained models, with a best individual run of 39.37. Averaging scores across runs is not ensembling their predictions. The decoding ablation in Table 2 starts at development BLEU 30.3 when both penalty strengths are zero and reaches 31.4 with \(\alpha=0.2,\beta=0.2\). The abstract's average 60% error reduction concerns a human side-by-side evaluation of isolated simple sentences against Google's production phrase-based system; it is not a 60% BLEU increase.

## Why it matters and what came after

[LSTM](hochreiter_lstm_web.md) explains the recurrent cell; [ResNet](he_resnet_1512.03385.md) explains additive shortcuts. [BPE](sennrich_bpe_1508.07909.md) is a related subword approach, but should not be equated with GNMT's exact wordpiece algorithm. The [Transformer](attention_is_all_you_need_1706.03762.md) compares against GNMT and retains its length-normalized beam scoring while changing the sequence-processing architecture.

## Where it shows up in this tutorial

[Chapter 21.12](../../tutorial/21_the_annotated_paper.md#2112-6-results) discusses the GNMT-derived length penalty and translation comparisons. Chapter 10.8 introduces inference, and Chapter 23.8 runs greedy and beam decoding using `code/wmt14/translate.py`. The underlying `beam_search` in `code/transformer.py` implements length normalization. Do not label it a full reproduction of GNMT's recurrent model and coverage machinery.

## How to read the paper

Read the abstract and architecture diagram, then §7's score and Table 2. Inspect the word/character/wordpiece comparisons before the reinforcement-learning refinement. Reinforcement learning here refines translation using a reward rather than only token likelihood. Save low-level distributed training details for later. Compute how dividing two negative scores by their length factors changes their ranking.

## Common misreadings

Length normalization is a ranking heuristic, not a calibrated sequence probability. Coverage measures attention accumulation, not guaranteed semantic completeness. A mean score across training runs is not an ensemble score. Finally, the paper's human comparison has a defined setting and does not establish equivalence to human translation in every domain.

## ✅ Check yourself (3 questions, answers in italics)

1. Why does raw log probability often favor shorter outputs? *Each additional token adds a nonpositive term.*
2. What happens when accumulated coverage exceeds one? *Clipping makes that position's penalty zero.*
3. Does the Transformer inherit GNMT's LSTM stack? *No; it adopts selected training and decoding ideas.*
