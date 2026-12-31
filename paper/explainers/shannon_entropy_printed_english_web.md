# Prediction and Entropy of Printed English
**Claude E. Shannon, 1951** · The Bell System Technical Journal · `paper/01_foundations/shannon_entropy_printed_english_web.pdf`
**Read this when you reach:** Chapter 16 (entropy, perplexity, and compression) · **Difficulty:** 4 · **Time:** ~8 min

## The problem (what was broken before)

Counting individual letter frequencies reveals some predictability in English, but misses most structure. A reader uses spelling, grammar, and the developing meaning of a sentence to guess what comes next. How much uncertainty remains when all that context is available?

Shannon investigates the entropy of printed English: the average information per letter under a statistical description of the language. A bit is information measured using base-two logarithms. Entropy connects prediction to compression, because predictable symbols can be represented with shorter descriptions. The question is about statistical uncertainty, not about how profound or meaningful a sentence is.

## The key idea, in plain words

Ask people to guess the next letter given preceding text. Record whether they succeed on the first guess, second guess, and so on. Human readers already possess substantial language knowledge, so their guesses offer a way to study longer-range statistics without enumerating every possible passage.

Then analyze an ideal predictor, which orders letters by their true conditional probabilities. Guess-rank frequencies yield bounds on conditional entropy. The theoretical predictor and the human experimental predictor are distinct: the bounds' interpretation depends on how well humans approximate the ideal ordering.

## The method, step by step

The paper builds a sequence of conditional entropies:
\[
F_N=-\sum_{i,j}p(b_i,j)\log_2 p_{b_i}(j),\qquad
H=\lim_{N\to\infty}F_N.
\]

- \(N\): block length; \(b_i\): a block of \(N-1\) preceding letters.
- \(j\): possible next letter; \(i\): index over preceding blocks.
- \(p(b_i,j)\): joint probability of that preceding block and next letter.
- \(p_{b_i}(j)\): probability of \(j\) conditioned on block \(b_i\).
- \(F_N\): average remaining uncertainty with that finite context.
- \(H\): limiting entropy rate; \(\log_2\): logarithm measured in bits.

First consider a short context for which letter frequencies can be counted. For each possible context, assign probabilities to next letters and compute their weighted surprise. Average across contexts. Increase the context length: an ideal statistical description can use more information, so its conditional uncertainty cannot increase. Finite human samples, however, need not produce a monotonic sequence of estimates.

For long contexts, the experiment obtains guess ranks rather than the whole conditional distribution. The paper relates those rank frequencies to ideal prediction and derives upper and lower bounds. This step is why “human guessing accuracy” is not simply inserted into the entropy formula as though all wrong answers were equally likely.

Illustrative example: after one particular context, suppose two possible next symbols each have probability 0.5. Each has surprise one bit, and that context's entropy is one bit. If one becomes certain, entropy becomes zero. These are teaching distributions, not estimates of English.

A coding exercise follows directly from the definition:

```python
bits = 0.0
for true_next, context in examples:
    bits += -log2(model_probability(true_next, context))
bits_per_character = bits / len(examples)
```

That code measures model cross-entropy on observations, not the true language entropy unless the model probabilities match the data distribution. Cross-entropy means average surprise assigned by a chosen model. The distinction maps directly to Transformer evaluation: model loss estimates prediction quality, and its exponential gives perplexity in the matching logarithm base. Character and subword units are different denominators.

## What they showed (numbers)

The introduction reports that earlier statistics extending over at most eight letters gave roughly 2.3 bits per letter and about 50% redundancy. Redundancy means the fraction of maximum alphabet uncertainty removed by statistical constraints. The new longer-context analysis places literary English around one bit per letter and roughly 75% redundancy, with important dependence on text and context.

§2 gives a 26-letter, no-space approximation of 4.7 bits for equiprobable letters and 4.14 bits using individual letter frequencies. These are different approximations, not modern model scores. The final experimental table uses a 27-symbol alphabet and context conditions extending to 100 letters. Its final upper entry extracts as `13`, so the commonly read 1.3-bit upper value is **(unverified)** here; the lower entry is `.6`, or 0.6. The paper explicitly discusses sampling error and the gap between human and ideal predictors. It has no neural-network baseline or component ablation.

## Why it matters and what came after

[Subword tokenization](sennrich_bpe_1508.07909.md) changes the units in which model predictions are measured. [Adam](kingma_adam_1412.6980.md) is one way to optimize those predictive models. The [Transformer](attention_is_all_you_need_1706.03762.md) reports per-wordpiece perplexity. Shannon's framework helps interpret such scores, but his human character estimates cannot be directly compared with wordpiece perplexity or translation BLEU.

## Where it shows up in this tutorial

[Chapter 16.8](../../tutorial/16_probability_and_information_theory.md#168-language-modelling-is-compression) cites the historical estimate. Sections 16.5–16.7 develop entropy, cross-entropy, and perplexity using `code/10_information_theory.py`. Its experiments measure toy or trained-model quantities; they do not reproduce Shannon's human study. The unverified upper-bound extraction noted here is relevant to that chapter's historical citation.

## How to read the paper

Read the introduction, §2's entropy definitions, the guessing experiment, and §6's caveats. Figure 4 helps connect context length to bounds, but the scanned plot is difficult to read precisely. Save the majorization and rectangular-decomposition arguments for later; they justify the rank-based bounds. Compute the entropy of a two-symbol distribution, then change the prediction model while leaving the true distribution fixed.

## Common misreadings

Entropy does not measure semantic importance. A human guess rank is not a complete probability estimate. The result is not an exact universal constant for English. Lastly, lower training loss need not mean the measured test cross-entropy equals the true entropy rate; finite data, model errors, and unit choices all matter.

## ✅ Check yourself (3 questions, answers in italics)

1. Why does context help an ideal predictor? *It can condition next-letter probabilities on more information.*
2. What does a model's cross-entropy measure? *Average surprise under that model's probabilities.*
3. Can character entropy and wordpiece perplexity be compared directly? *No; their units and logarithmic quantities must first be reconciled.*
