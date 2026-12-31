# 074 Finite hypothesis classes, uniform convergence, and empirical risk minimization

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each content section is followed by a "Step by step" part that slows it down: how to say each formula, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it. This is the course's first result from learning theory, so the added parts move slowly: every quantifier ("for every", "there exists", "with probability at least") is read aloud, and every probability is computed on a world small enough to list in full. The added parts use one running example of their own, the "threshold world" introduced in the first step-by-step part, beside the lesson's three-outcome example. In this lesson `log` and `ln` both mean the natural logarithm. The letters **ERM**, used from the Mental model on, stand for **empirical risk minimization**, the last three words of the title: return the rule in the class whose average loss on the sample is smallest. Idea 4 of the first step-by-step part defines it in full, with its tie rule.

## Prerequisites

Use [051's finite probability laws and union bound](../../lessons/06_probability/051_sample_spaces_events_and_probability.md), [052's mutual independence](../../lessons/06_probability/052_conditional_probability_bayes_and_independence.md), [054's expectation](../../lessons/06_probability/054_expectation_and_conditional_expectation.md), [019's finite counting](../../lessons/02_algebra/019_counting_and_combinatorics.md), and [014's logarithms](../../lessons/02_algebra/014_exponentials_and_logarithms.md). [058](../../lessons/06_probability/058_concentration_and_laws_of_large_numbers.md) proves the finite-valued Hoeffding lemma and concentration bound used here. The proof below reconstructs their application to learning and identifies the selection quantifiers explicitly.

The hypothesis class is finite and fixed before the relevant sample. Observations and loss values are finite-valued, and the sample is iid under a stated law. Arbitrary continuous classes, VC dimension, Rademacher complexity, unbounded losses, dependent sampling, general measure theory, and distribution shift require separate arguments. This lesson supplies a complete finite learning guarantee; it does not rename that broader theory as finished.

## Learning goals

Distinguish population risk, random empirical risk, and one observed loss table. Derive a uniform Hoeffding/union bound over a fixed finite class, and use its single simultaneous event to analyze a sample-dependent empirical risk minimizer. Prove the 2ε excess-risk bound and its sufficient sample complexity. Handle zero loss range, one hypothesis, ties, confidence limits, and optimization slack. Explain precisely why an adaptive class cannot be treated as one prespecified rule. Derive an independent held-out evaluation guarantee by conditioning on training outcomes. Enumerate an exact small learning law and compare actual probabilities with upper bounds.

## Mental model

We compare a finite list of prediction rules using average sample loss. Each average can differ from that rule's population loss. If one event keeps **every** rule's error small, selecting a rule after seeing the sample is safe on that event: the selected rule was already among the rules covered. The uniform theorem pays for the whole fixed list, including candidates that did not win.

Two approximations enter the ERM comparison. The winner's empirical loss approximates its population loss, and the best population rule's empirical loss approximates its own population loss. That is why the excess-risk guarantee has 2ε. A single observed low training loss does not supply the simultaneous event, and the best rule in a finite class need not be a good rule for the real task.

## Speaking the language

| Notation or term | Spoken reading | Meaning |
| --- | --- | --- |
| `Z₁,…,Z_n ∼ iid P` | “Z one through Z n are iid under P” | Independent observations with the same stated finite law. |
| `H={h₁,…,h_M}` | “script H, the hypothesis class” | A nonempty finite ordered set fixed before this sample. |
| hypothesis | “candidate prediction rule” | A rule h; it need not be a probabilistic hypothesis test. |
| `ℓ(h,z)` | “ell of h and z” | Loss of rule h on observation z, in [0,B]. |
| `R(h)=E_P[ℓ(h,Z)]` | “population risk of h” | Expected loss under the specified observation law. |
| `R̂_S(h)` | “R hat S of h” | Empirical mean loss on sample S. |
| `ĥ(S)` | “h hat selected from S” | Sample-dependent ERM winner, using the stated tie rule. |
| `h*` | “h star” | A population minimizer within H, not necessarily a perfect rule. |
| `G_ε` | “G epsilon, the uniform good event” | Every class member's empirical/population discrepancy is at most ε. |
| `sup`, `max` | “supremum,” “maximum” | Here the finite class has an attained maximum; no infinite-class measurability issue is being assumed away. |
| excess risk | “risk above the best in this class” | R(ĥ)−min_(h∈H)R(h), always nonnegative. |
| `δ` | “delta, failure probability budget” | A number in (0,1), chosen for a sampling guarantee. |
| PAC | “probably approximately correct” | A probability at least 1−δ of excess at most a prescribed accuracy α, under stated assumptions. |
| held out | “kept independent of selection” | Evaluation observations whose labels were not used to choose the evaluated rule. |

The same symbol H elsewhere can denote entropy. Here H is a set of rules; R is an expectation of a loss. Probability is over samples, not over a fixed unknown risk becoming random after data are read. A finite label space does not by itself mean a learner's actual hypothesis class is finite or fixed; we specify both separately.

## Fix the learning problem before drawing the sample

Let Z be a nonempty finite observation space, P a probability law on it, H={h₁,…,h_M} a nonempty finite ordered class, and `ℓ:H×Z→[0,B]` a fixed loss table with finite B≥0. An observation may encode both features and its label. For classification, zero/one loss is one when a prediction is wrong and zero when right, giving B=1. More general nonnegative bounded losses are also allowed. Log loss with unrestricted zero prediction can be infinite and is not covered by this bounded-loss contract.

For each fixed h, define

```text
R(h)=Σ_(z∈Z)P(z)ℓ(h,z),
R̂_S(h)=(1/n)Σ_(j=1)^n ℓ(h,Z_j),      n≥1.
```

The law and fixed table make R(h) a deterministic number. R̂_S(h) is a random variable before sampling. After observing s, R̂_s(h) is one realized number. Each fixed h's loss observations are iid finite-valued variables in [0,B]. Losses for different hypotheses on the same observation usually are dependent; that will not invalidate a union bound.

Finite H ensures empirical and population minima exist. Define ERM to choose the **first** h in the declared order with minimal empirical risk. This tie rule makes ĥ(S) a specified function of the sample. Choose h* as the first population minimizer as well. No differentiable objective or iterative optimizer is needed for this finite exact comparison. Calling a numerical optimizer “ERM” requires that it attain the minimum or that its optimization error be explicitly bounded. Two rounded displayed risks can tie while their exact values differ; choosing from that display alone does not certify exact ERM or a particular optimization slack.

### Step by step: fix the learning problem before drawing the sample

The section above names six objects in three paragraphs: an observation space, a law, a hypothesis class, a loss, a population risk and an empirical risk. This part builds each one for a world small enough to write down completely, and computes every number by hand.

#### The threshold world (the running example of the added parts)

- **Observation.** One observation is a pair `z = (x, y)`. The **feature** `x` is one of the numbers 1, 2, 3, 4. The **label** `y` is 0 or 1. So the **observation space** `Z` is the set of 8 possible pairs: `(1,0), (1,1), (2,0), (2,1), (3,0), (3,1), (4,0), (4,1)`.
- **Law.** The **law** `P` says how probable each pair is. Here: `x` is equally likely to be 1, 2, 3 or 4 (probability 1/4 each). The "clean" label is 1 when `x ≥ 3` and 0 otherwise. The recorded label equals the clean label with probability 3/4 and is flipped with probability 1/4 (label noise). So a pair with the clean label has probability `1/4 × 3/4 = 3/16`, and a pair with the flipped label has probability `1/4 × 1/4 = 1/16`. Check: four clean pairs and four flipped pairs give `4 × 3/16 + 4 × 1/16 = 12/16 + 4/16 = 1`.
- **Hypothesis class.** Five rules, listed in full. Rule `h_θ` ("h sub theta") predicts 1 when `x ≥ θ` and 0 otherwise, for `θ = 1, 2, 3, 4, 5`. So `h_1` always predicts 1, `h_5` always predicts 0, and `h_3` predicts the clean label.
- **Loss.** Zero-one loss: `ℓ(h, (x, y))` is 0 when `h`'s prediction for `x` equals `y`, and 1 when it does not. Every loss value lies in `[0, 1]`, so the bound `B` of the section is 1.

Nothing here is learned yet. This is the stage on which learning will be studied.

#### Idea 1: a hypothesis and a hypothesis class

**Say it aloud.** `H = {h₁, …, h_M}`: "script H is the set of rules h one through h M." Why "script": textbooks print the class in a script (calligraphic) letter, `ℋ`, and the observation space as `𝒵`, so that they cannot be confused with other uses of the letters H and Z. This plain-text file writes them as `H` and `Z`; the spoken reading keeps the textbook's "script H" and "script Z". (A `Z` with a subscript, `Z_j`, is one observation, not the space.) By meaning: "the complete list of prediction rules the learner is allowed to return, written down before any data are seen." `M` is the number of rules; say "the size of the class". Here `M = 5`. Do not say "the hypothesis" for the whole class, and do not confuse a hypothesis here with a hypothesis in a statistical test: here a **hypothesis** is one prediction rule, a function from features to predicted labels.

**How to think about it.**

- *What kind of object is one hypothesis?* A function. Its input is a feature `x`; its output is a predicted label. Because `x` has only four values, a rule is fully described by a row of four predictions.
- *What kind of object is the class?* A finite set of such functions. Two things about it matter for this lesson: its size `M`, and the fact that it was chosen before the sample.
- *What is NOT in the class?* Every other function. There are `2⁴ = 16` different functions from `{1, 2, 3, 4}` to `{0, 1}` (two choices for each of four inputs). The class contains 5 of them. For example, the rule "predict 1 exactly when x is 2" is not a threshold rule, and the learner cannot return it.
- *What does choosing a class commit you to?* The learner can do no better than the best rule in the class. If every rule in the class is poor, the theory in this lesson still holds, and the learner is still poor. The section says this in its last sentence of the Mental model: "the best rule in a finite class need not be a good rule for the real task."

**Picture.**

![A grid with one row per threshold rule and one column per feature value, each cell showing the rule's prediction 0 or 1; above the columns the probability that the label is 1; to the right each rule's true risk](../../figures/074_hypothesis_class.png)

Look at the grid first: each row is one rule, each column is one feature value, and each cell is that rule's prediction (hatched cells predict 1). The staircase shape is the meaning of "threshold": moving down a row moves the step one column to the right. Above the grid is the world: the probability that the recorded label is 1 for each `x`. To the right is each rule's true risk, computed in Idea 2. Conclude: the class is a finite list that can be seen whole, and the row for `h_3` matches the world's majority label in every column, which is why its risk is the smallest.

#### Idea 2: the true (population) risk of one fixed rule

The section defines `R(h) = Σ_{z∈Z} P(z) ℓ(h, z)`.

**Say it aloud.** "R of h equals the sum over all observations z in script Z of P of z times ell of h and z." By meaning: "the probability-weighted average loss of rule h over the whole world; for zero-one loss, the probability that h is wrong on a fresh observation." The names **true risk**, **population risk** and **expected loss** mean the same thing here. Do not say "the error of h on the data": no data appear in this formula.

**How to think about it.** What kind of object is `R(h)`? One number for each rule, fixed by the world and the rule. Nothing random is left in it: the average over the world has already been taken. Can it be computed in practice? Only if the law `P` is known, which in real learning it is not; that is the whole difficulty. Here the world was built by hand, so `R(h)` can be computed exactly, and that is what makes this a laboratory. For zero-one loss the sum reduces to "add `P(z)` over the observations on which the rule is wrong", because the loss is 1 there and 0 elsewhere.

**By hand, every step.** The true risk of `h_3` (predict 1 when `x ≥ 3`).

1. `x = 1`: `h_3` predicts 0. It is wrong when `y = 1`. `P((1,1)) = 1/16` (a flipped label).
2. `x = 2`: predicts 0. Wrong when `y = 1`. `P((2,1)) = 1/16`.
3. `x = 3`: predicts 1. Wrong when `y = 0`. `P((3,0)) = 1/16`.
4. `x = 4`: predicts 1. Wrong when `y = 0`. `P((4,0)) = 1/16`.
5. Add: `R(h_3) = 1/16 + 1/16 + 1/16 + 1/16 = 4/16 = 1/4`.

The true risk of `h_2` (predict 1 when `x ≥ 2`).

1. `x = 1`: predicts 0. Wrong when `y = 1`: `1/16`.
2. `x = 2`: predicts 1. Wrong when `y = 0`. For `x = 2` the clean label is 0, so `(2,0)` has probability `3/16`.
3. `x = 3`: predicts 1. Wrong when `y = 0`: `1/16`.
4. `x = 4`: predicts 1. Wrong when `y = 0`: `1/16`.
5. Add: `R(h_2) = 1/16 + 3/16 + 1/16 + 1/16 = 6/16 = 3/8`.

Check by a different route. `h_3` predicts the clean label for every `x`, so it is wrong exactly when the label was flipped, which has probability 1/4. That agrees with step 5. `h_2` differs from `h_3` only at `x = 2`, where it is wrong with probability 3/4, not 1/4: its risk is `1/4 + (1/4)(3/4 − 1/4) = 1/4 + 1/8 = 3/8`. That agrees too.

All five risks: `R(h_1) = 1/2`, `R(h_2) = 3/8`, `R(h_3) = 1/4`, `R(h_4) = 3/8`, `R(h_5) = 1/2`. The best rule in the class is `h* = h_3` ("h star"), and its risk is `1/4`, not 0. The rule `h_3` is wrong exactly when the label is flipped. Other rules can be right on a flipped label: at `(x, y) = (1, 1)`, `h_1` predicts 1 and has loss 0. But no rule that predicts from `x` alone can have true risk below `1/4`. At each `x`, predicting the clean label gives error probability `1/4`; predicting its opposite gives `3/4`. Averaging the smallest conditional error over the four equally likely inputs gives `(1/4)(1/4 + 1/4 + 1/4 + 1/4) = 1/4`. The lesson calls this setting **agnostic**: nothing assumes that a perfect rule exists.

**In Python, line by line.** Plain Python with `fractions.Fraction`, so every probability is exact.

<!-- run:074-01 -->
```python
from fractions import Fraction

# The world. An observation is a pair (x, y): a feature x in {1, 2, 3, 4} and a label y in {0, 1}.
# x is uniform. The "clean" label is 1 when x >= 3; the recorded label is flipped with probability 1/4.
law = {}
for x in (1, 2, 3, 4):
    clean = 1 if x >= 3 else 0
    law[(x, clean)] = Fraction(1, 4) * Fraction(3, 4)
    law[(x, 1 - clean)] = Fraction(1, 4) * Fraction(1, 4)
print("number of possible observations:", len(law), "  total probability:", sum(law.values()))

# The hypothesis class: five threshold rules, listed in full.
thresholds = (1, 2, 3, 4, 5)

def predict(theta, x):
    return 1 if x >= theta else 0

print("rule   predictions on x = 1, 2, 3, 4")
for theta in thresholds:
    print(f"h_{theta}    ", [predict(theta, x) for x in (1, 2, 3, 4)])

def loss(theta, z):
    x, y = z
    return 0 if predict(theta, x) == y else 1

print("true risk of each rule: add P(z) over the observations z on which the rule is wrong")
for theta in thresholds:
    wrong = [z for z in sorted(law) if loss(theta, z) == 1]
    risk = sum(law[z] for z in wrong)
    print(f"h_{theta}: wrong on {wrong}")
    print(f"      R(h_{theta}) = {' + '.join(str(law[z]) for z in wrong)} = {risk}")
```
<!-- out:074-01 -->
```text
number of possible observations: 8   total probability: 1
rule   predictions on x = 1, 2, 3, 4
h_1     [1, 1, 1, 1]
h_2     [0, 1, 1, 1]
h_3     [0, 0, 1, 1]
h_4     [0, 0, 0, 1]
h_5     [0, 0, 0, 0]
true risk of each rule: add P(z) over the observations z on which the rule is wrong
h_1: wrong on [(1, 0), (2, 0), (3, 0), (4, 0)]
      R(h_1) = 3/16 + 3/16 + 1/16 + 1/16 = 1/2
h_2: wrong on [(1, 1), (2, 0), (3, 0), (4, 0)]
      R(h_2) = 1/16 + 3/16 + 1/16 + 1/16 = 3/8
h_3: wrong on [(1, 1), (2, 1), (3, 0), (4, 0)]
      R(h_3) = 1/16 + 1/16 + 1/16 + 1/16 = 1/4
h_4: wrong on [(1, 1), (2, 1), (3, 1), (4, 0)]
      R(h_4) = 1/16 + 1/16 + 3/16 + 1/16 = 3/8
h_5: wrong on [(1, 1), (2, 1), (3, 1), (4, 1)]
      R(h_5) = 1/16 + 1/16 + 3/16 + 3/16 = 1/2
```

Line by line:

- `law = {}` starts an empty **dictionary**: a table from keys to values. Here a key is an observation `(x, y)` and its value is `P((x, y))`.
- `clean = 1 if x >= 3 else 0` is a conditional expression: the clean label for this `x`.
- `law[(x, clean)] = Fraction(1, 4) * Fraction(3, 4)` stores `3/16` for the pair with the clean label; the next line stores `1/16` for the pair with the flipped label `1 - clean`.
- `sum(law.values())` adds all eight probabilities; the output confirms the total is 1.
- `def predict(theta, x):` is rule `h_θ` as a function. The class is the tuple `thresholds = (1, 2, 3, 4, 5)` together with this function.
- The first loop prints each rule's row of four predictions: the grid of the picture.
- `def loss(theta, z):` unpacks `z` into `x, y` and returns 0 or 1: the zero-one loss.
- `wrong = [z for z in sorted(law) if loss(theta, z) == 1]` lists the observations on which the rule is wrong, in sorted order.
- `risk = sum(law[z] for z in wrong)` adds their probabilities. The printed line shows the sum term by term; for `h_3` it is `1/16 + 1/16 + 1/16 + 1/16 = 1/4`, the hand calculation.

#### Idea 3: the empirical risk on a sample, and the three kinds of quantity

The section defines `R̂_S(h) = (1/n) Σ_{j=1}^n ℓ(h, Z_j)`.

**Say it aloud.** "R hat sub S of h equals one over n times the sum from j equals 1 to n of ell of h and Z sub j." By meaning: "the average loss of rule h over the n sample observations"; for zero-one loss, as in the threshold world, "the fraction of the n sample observations on which rule h is wrong." The hat means "computed from data". The names **empirical risk**, **training error** and **sample average loss** mean the same thing here. `Z₁,…,Z_n ∼ iid P` reads "Z one through Z n are independent and identically distributed with law P": each observation is drawn from the same law `P`, and no draw influences another.

**How to think about it.** The section's key sentences are: "The law and fixed table make R(h) a deterministic number. R̂_S(h) is a random variable before sampling. After observing s, R̂_s(h) is one realized number." Three kinds of quantity, one formula. Ask of every symbol in this lesson which kind it is.

- *Deterministic*: fixed by the world; no sample involved. `R(h_3) = 1/4`.
- *Random*: a function of a sample not yet drawn. It has a probability distribution. `R̂_S(h_3)` could turn out to be `0/8, 1/8, …, 8/8`.
- *Realized*: the value after a particular sample is in hand. One number. On the sample below, `R̂_s(h_3) = 2/8`.

The capital `S` is the random sample; the lower-case `s` is one realized sample. Probability statements in this lesson are always about the capital `S`: about what happens across all the samples that could be drawn.

**By hand, every step.** A sample of `n = 8` observations, the one the snippet below draws:
`(2,0), (1,0), (3,1), (1,0), (3,0), (2,0), (1,0), (3,0)`.

Empirical risk of `h_3` (predicts 0 for `x = 1, 2`; predicts 1 for `x = 3, 4`):

1. `(2,0)`: predicts 0, label 0. Right. Loss 0.
2. `(1,0)`: predicts 0, label 0. Right. Loss 0.
3. `(3,1)`: predicts 1, label 1. Right. Loss 0.
4. `(1,0)`: right. Loss 0.
5. `(3,0)`: predicts 1, label 0. Wrong. Loss 1.
6. `(2,0)`: right. Loss 0.
7. `(1,0)`: right. Loss 0.
8. `(3,0)`: predicts 1, label 0. Wrong. Loss 1.
9. Add the losses: `0+0+0+0+1+0+0+1 = 2`. Divide by `n = 8`: `R̂_s(h_3) = 2/8 = 1/4`.

Empirical risk of `h_4` (predicts 1 only for `x = 4`): the sample has no `x = 4`, so `h_4` predicts 0 every time, and it is wrong only when the label is 1. Only `(3,1)` has label 1. So one error, `R̂_s(h_4) = 1/8`. The same holds for `h_5`, which always predicts 0: `R̂_s(h_5) = 1/8`.

Check by a different route: count labels. The sample has seven labels 0 and one label 1. A rule that predicts 0 on every sample point makes exactly one error. `h_4` and `h_5` both do that on this sample. The check agrees.

#### Idea 4: empirical risk minimization, the tie rule, and `h*`

**Say it aloud.** `ĥ(S)`: "h hat of S", "the rule selected from the sample S". **Empirical risk minimization**, ERM, means: return a rule in the class whose empirical risk is smallest. `h*`: "h star", "a rule in the class whose true risk is smallest". Do not say "the best model" without saying best by which risk: `ĥ` is best on the sample, `h*` is best in the world, and they can be different rules.

**How to think about it.** Why does the section insist on a tie rule ("the first h in the declared order")? Because `ĥ(S)` must be a function: one sample in, one rule out. Without a tie rule, "the minimizer" is not defined when two rules tie, as `h_4` and `h_5` do above. Why does a finite class matter here? A finite list of numbers always has a smallest one, so a minimizer exists. What kind of object is `ĥ(S)`? Random: it depends on the sample. And `R(ĥ(S))`, the true risk of the selected rule, is random too, because which rule is plugged into `R` depends on the sample. This is the quantity the whole lesson is about.

**By hand, every step.** On the sample above:

1. Empirical risks: `h_1`: 7/8. `h_2`: 4/8. `h_3`: 2/8. `h_4`: 1/8. `h_5`: 1/8. (The first two are computed the same way; the snippet prints all the loss lists.)
2. Smallest: `1/8`, reached by `h_4` and `h_5`.
3. Tie rule: take the first in the declared order. `ĥ(s) = h_4`.
4. True risk of the winner: `R(h_4) = 3/8`.
5. Best in class: `h* = h_3` with `R(h_3) = 1/4`.
6. **Excess risk** of the winner: `R(ĥ(s)) − R(h*) = 3/8 − 1/4 = 3/8 − 2/8 = 1/8`.

So on this sample ERM did not return the best rule. The winner looked excellent on the sample (1 error in 8) and is worse in the world (3/8) than `h_3` (1/4). The rest of the lesson answers one question: how often, and by how much, can this happen?

**In Python, line by line.** Plain Python. `random.Random(7)` creates a random-number generator with the fixed seed 7, so the "random" sample is the same on every run.

<!-- run:074-02 -->
```python
from fractions import Fraction
import random

law = {}
for x in (1, 2, 3, 4):
    clean = 1 if x >= 3 else 0
    law[(x, clean)] = Fraction(3, 16)
    law[(x, 1 - clean)] = Fraction(1, 16)
outcomes = sorted(law)
thresholds = (1, 2, 3, 4, 5)

def loss(theta, z):
    x, y = z
    return 0 if (1 if x >= theta else 0) == y else 1

true_risk = {theta: sum(law[z] for z in outcomes if loss(theta, z)) for theta in thresholds}

rng = random.Random(7)
n = 8
sample = rng.choices(outcomes, weights=[float(law[z]) for z in outcomes], k=n)
print("sample of", n, "observations (x, y):", sample)

print("rule  losses on the sample        errors  empirical  true   |difference|")
empirical = {}
for theta in thresholds:
    losses = [loss(theta, z) for z in sample]
    empirical[theta] = Fraction(sum(losses), n)
    gap = abs(empirical[theta] - true_risk[theta])
    print(f"h_{theta}   {losses}  {sum(losses)}       {str(empirical[theta]):<9}  {str(true_risk[theta]):<5}  {gap}")

winner = min(thresholds, key=lambda theta: (empirical[theta], theta))
best = min(thresholds, key=lambda theta: (true_risk[theta], theta))
print("ERM winner on this sample: h_%d  (empirical risk %s, true risk %s)" % (winner, empirical[winner], true_risk[winner]))
print("best rule in the class:    h_%d  (true risk %s)" % (best, true_risk[best]))
print("excess risk of the winner:", true_risk[winner] - true_risk[best])
print("largest |empirical - true| over the class:", max(abs(empirical[t] - true_risk[t]) for t in thresholds))
```
<!-- out:074-02 -->
```text
sample of 8 observations (x, y): [(2, 0), (1, 0), (3, 1), (1, 0), (3, 0), (2, 0), (1, 0), (3, 0)]
rule  losses on the sample        errors  empirical  true   |difference|
h_1   [1, 1, 0, 1, 1, 1, 1, 1]  7       7/8        1/2    3/8
h_2   [1, 0, 0, 0, 1, 1, 0, 1]  4       1/2        3/8    1/8
h_3   [0, 0, 0, 0, 1, 0, 0, 1]  2       1/4        1/4    0
h_4   [0, 0, 1, 0, 0, 0, 0, 0]  1       1/8        3/8    1/4
h_5   [0, 0, 1, 0, 0, 0, 0, 0]  1       1/8        1/2    3/8
ERM winner on this sample: h_4  (empirical risk 1/8, true risk 3/8)
best rule in the class:    h_3  (true risk 1/4)
excess risk of the winner: 1/8
largest |empirical - true| over the class: 3/8
```

Line by line:

- `outcomes = sorted(law)` is the list of the 8 possible observations in a fixed order.
- `true_risk = {theta: ... for theta in thresholds}` is a **dictionary comprehension**: it builds the table rule → true risk. `sum(law[z] for z in outcomes if loss(theta, z))` adds `P(z)` where the loss is 1 (in Python the number 1 counts as true in an `if`).
- `rng = random.Random(7)` is the seeded generator.
- `rng.choices(outcomes, weights=[...], k=n)` draws `n = 8` observations independently, each with the probabilities given by `weights`. This is the iid sampling of the theory.
- `losses = [loss(theta, z) for z in sample]` is the list of 0s and 1s for one rule; `Fraction(sum(losses), n)` is its empirical risk.
- `winner = min(thresholds, key=lambda theta: (empirical[theta], theta))` is ERM with the tie rule. `min` with a `key` compares the pairs `(empirical risk, θ)`; when two empirical risks are equal, the smaller `θ` wins. `lambda theta: ...` is a short unnamed function.
- `best = min(thresholds, key=lambda theta: (true_risk[theta], theta))` is `h*`.

Read the table: the column "empirical" is realized, the column "true" is deterministic. The last line of output is the largest gap between them over the class, `3/8`; it will be the central quantity of the next section.

**Picture.**

![Bar chart with two bars per rule: true risk and empirical risk on one sample of eight; the ERM winner h_4 has empirical risk 0.125 and true risk 0.375; h_3 has the smallest true risk 0.250](../../figures/074_empirical_vs_true.png)

Look at the pair of bars for `h_4` first: the dotted bar (empirical risk on this sample) is at 0.125, and the striped bar (true risk) is at 0.375. The sample flattered `h_4`. Now compare across rules: the dotted bars are lowest for `h_4` and `h_5`, so ERM picks `h_4` (first of the tie); the striped bars are lowest for `h_3`. The horizontal axis lists the rules; the vertical axis is risk; stripes mean "fixed by the world", dots mean "this sample". Conclude: each rule's empirical risk misses its true risk by its own amount, and ERM tends to pick a rule whose miss happened to be downward.

**Common mistake.** Computing a true risk as the plain average of the loss over the possible observations, forgetting the weights `P(z)`. It looks natural: "the rule is wrong on 4 of the 8 possible observations, so its risk is 1/2."

<!-- run:074-19 -->
```python
from fractions import Fraction

outcomes = [(x, y) for x in (1, 2, 3, 4) for y in (0, 1)]
prob = {(x, y): Fraction(3, 16) if y == (1 if x >= 3 else 0) else Fraction(1, 16) for x, y in outcomes}

def loss(theta, z):
    x, y = z
    return 0 if (1 if x >= theta else 0) == y else 1

print("rule  wrong: plain average over the 8 observations   right: average weighted by P(z)")
for theta in (1, 2, 3, 4, 5):
    plain = Fraction(sum(loss(theta, z) for z in outcomes), len(outcomes))
    weighted = sum(prob[z] * loss(theta, z) for z in outcomes)
    print(f"h_{theta}   {str(plain):<46}  {weighted}")
```
<!-- out:074-19 -->
```text
rule  wrong: plain average over the 8 observations   right: average weighted by P(z)
h_1   1/2                                             1/2
h_2   1/2                                             3/8
h_3   1/2                                             1/4
h_4   1/2                                             3/8
h_5   1/2                                             1/2
```

The wrong column says every rule has risk 1/2: each threshold rule is wrong on exactly four of the eight pairs. The right column gives `1/2, 3/8, 1/4, 3/8, 1/2`. How to notice: the wrong answer cannot tell `h_3` from `h_1`, although `h_3` agrees with the likely label everywhere. Equal outcome probabilities make the plain average correct for every loss table. With unequal probabilities it can still agree for a particular rule: for `h_1`, `4/8 = 1/2` agrees with `3/16 + 3/16 + 1/16 + 1/16 = 1/2`. That coincidence also occurs for `h_5`; it does not justify using the plain average for the other rules. The repair is the definition: weight each observation's loss by its probability.

**Why a researcher cares.** Every claim that "the model generalizes" is a claim about `R(ĥ(S))`, a quantity no experiment observes directly. The training loss printed by a training loop is `R̂_S(ĥ(S))`: the empirical risk of a rule that was chosen because its empirical risk was small. The main tutorial sets out the same three objects (population risk, empirical risk, the gap) in [Neural-network foundations 3, section 1](../../../tutorial/00_nn_foundations_3_generalization_and_generative_models.md), and [Chapter 42, section 42.1](../../../tutorial/42_evaluation.md) asks of every reported number "what are we measuring, and how uncertain is it?" When this section is skipped, papers report a number without saying which of the three kinds it is; a reader then cannot tell a training-set figure from a test-set figure, or a single run from an expectation over runs.

## From one fixed rule to one event covering all rules

For B>0, lesson 058's finite-valued Hoeffding lemma gives, for X∈[0,B] and every real t,

```text
E[exp(t(X−E[X]))] ≤ exp(t²B²/8).
```

The preceding lesson derives it from the curvature of the log moment-generating function: its second derivative is a variance under tilted finite weights, at most B²/4; its value and first derivative at zero vanish; Taylor then gives the quadratic bound. The finite-valued hypothesis justifies differentiating the finite sum.

For a **fixed** h put X_j=ℓ(h,Z_j). Independence across observations factors the exponential expectation. For t>0 and ε>0, Markov gives

```text
P(R̂_S(h)−R(h)≥ε)
 ≤ exp(−tnε) E[exp(tΣ_j(X_j−R(h)))]
 ≤ exp(−tnε+n t²B²/8).
```

The exponent is minimized at t=4ε/B², yielding `exp(−2nε²/B²)`. Applying the same argument to the negative centered sum and union-bounding the two tails gives

```text
P(|R̂_S(h)−R(h)|≥ε) ≤ 2 exp(−2nε²/B²).
```

Now define the simultaneous event

```text
G_ε={S: for every h∈H, |R̂_S(h)−R(h)|≤ε}.
```

Its complement is the union of M events whose deviations are **greater** than ε. Each is contained in the corresponding ≥ε event bounded above. The finite union bound therefore gives

```text
P(G_εᶜ) ≤ min{1, 2M exp(−2nε²/B²)}.
```

This is the finite-class uniform convergence bound. The hypotheses need not make independent errors, and distinct h can even have identical loss rows. The union bound may then overcount badly, but it remains valid. “Uniform” means simultaneous over every h in the stated class, not uniform sampling of hypotheses or observations.

The quantifier order is essential: choose H and the loss table first; draw S; then ask whether **all** discrepancies are small in that draw. The thresholds and failure budgets in these probability statements are fixed design choices, not values retrospectively selected from the same observed loss table. The theorem does not say every possible sample is good. It says the bad samples' probability under P^n is bounded. P^n denotes the finite iid product law on ordered samples.

### Step by step: from one fixed rule to one event covering all rules

This section contains the two tools of the lesson, Hoeffding's inequality and the union bound, and joins them into the lesson's main statement. The section does this in about fifteen lines. This part takes five ideas in turn: the question for one rule; Hoeffding's inequality read slowly; where it comes from; the union bound; and the event that covers all rules at once.

#### Idea 1: the question for one fixed rule

Fix one rule, say `h_3`, before any data. Its true risk is `R(h_3) = 1/4`. Draw a sample of `n` observations. How far can the empirical risk `R̂_S(h_3)` be from `1/4`, and with what probability?

**Say it aloud.** `P(|R̂_S(h) − R(h)| ≥ ε)`: "the probability that the absolute difference between R hat S of h and R of h is at least epsilon." By meaning: "the probability, under the sampling law `P^n`, that this rule's training error misses its true error by epsilon or more": in the long run, the fraction of samples *drawn from P* on which that happens. Do not say "the fraction of all possible samples": that counts every possible sample once. Equal sample probabilities make this counting rule valid for every event. With unequal probabilities it can agree for a particular event by coincidence, but it is not a general way to compute probability. In the threshold world they are not. For `h_3`, `n = 100` and `ε = 0.1`, the probability under `P^100` is `0.027510` (the second snippet of Idea 3 below prints it), while counting each of the `8¹⁰⁰` possible samples once gives `0.999105` (the same snippet), because `h_3` is wrong on four of the eight possible observations (the Common mistake of the previous part, at the scale of whole samples). The Greek letter `ε` (epsilon) is the **tolerance**: a positive number chosen in advance, such as `0.1`.

**How to think about it.** What is random? Only the sample. What is fixed? The rule, `n` and `ε`. For zero-one loss, each sample observation is an error with probability `R(h)` and not an error with probability `1 − R(h)`, independently. So the number of errors in the sample has the binomial distribution of lesson 056, with `n` trials and success probability `R(h)`. That means the probability in question can be computed exactly in the toy world. In a real problem `R(h)` is unknown, and one needs an inequality that holds whatever `R(h)` is. Hoeffding's inequality is such a statement: it uses only the facts that the losses are independent and lie in `[0, B]`.

#### Idea 2: Hoeffding's inequality, read slowly

The section's statement, for a fixed rule `h` with losses in `[0, B]`, `B > 0`:

```text
P(|R̂_S(h) − R(h)| ≥ ε) ≤ 2 exp(−2nε²/B²).
```

**Say it aloud.** "For a fixed rule h, for every sample size n and every tolerance epsilon greater than zero: the probability that the empirical risk differs from the true risk by at least epsilon is at most two times e to the minus two n epsilon squared over B squared." By meaning: "the chance of a miss of size epsilon shrinks exponentially as the sample grows." Read the quantifiers in order: *for a rule fixed before sampling*; *for every n*; *for every ε > 0*; then a probability *over samples*. Do not read it as "the empirical risk is within epsilon of the true risk": that holds on most samples, not on all.

**How to think about it.**

- *What kind of statement is it?* An upper bound on a probability. The true probability can be much smaller; it is never larger.
- *What does the right side depend on?* Only `n`, `ε` and `B`. It does not depend on `R(h)`, on the law `P`, or on which rule `h` is. That is its strength (it needs no knowledge of the world) and the reason it is loose (it must cover the worst world).
- *How does it scale?* The exponent is `−2nε²/B²`. Doubling `n` squares the exponential factor. Halving `ε` requires four times the `n` for the same bound, because `ε` enters squared.
- *Which hypotheses are needed?* The losses on different observations are independent; they have the same law; each lies in `[0, B]`; and the rule was fixed before the sample was drawn. Drop the last one and the statement fails (the section "Why choosing the class afterward changes the experiment" gives the counterexample).
- *What is it NOT saying?* It gives no information when the right side is 1 or more. A probability is always at most 1, so a bound of 1.5 is true and empty. Such a bound is called **vacuous**.

**By hand, every step.** The bound for `n = 100`, `ε = 0.1`, `B = 1`.

1. `ε² = 0.1 × 0.1 = 0.01`.
2. `2nε² = 2 × 100 × 0.01 = 2`.
3. Divide by `B² = 1`: the exponent is `−2`.
4. `exp(−2) ≈ 0.135335`.
5. Multiply by 2: `2 exp(−2) ≈ 2 × 0.1353353 = 0.2706706 ≈ 0.270671`. (Seven digits of `exp(−2)` are carried so that the six-digit result is right; `2 × 0.135335` would give `0.270670`.)

So for any one fixed rule, the probability that a sample of size 100 drawn from `P` gives an empirical risk off by 0.1 or more is at most about 27 percent. For `n = 500`: `2nε² = 10`, `exp(−10) ≈ 0.0000454`, bound `≈ 0.0000908`. Five times the data took the bound from 27 percent to less than one hundredth of a percent.

Check by a different route: for `h_3` (true risk 1/4) and `n = 100` the exact binomial probability is computed in the snippet below as `0.0275`. It is below `0.2707`, as the inequality requires.

#### Idea 3: where Hoeffding's inequality comes from

**A correction to the text above.** The section says "The preceding lesson derives it from the curvature of the log moment-generating function". The lesson that precedes this one is 073 (stable log-sum-exp and softmax), and it does not contain this lemma. The derivation is in lesson 058, in its section "Prove the finite-valued exponential moment bound" and the step-by-step part after it, "Hoeffding's lemma, with every derivative written out", which is the lesson the section's own first line and the Prerequisites cite. Read "the preceding lesson" as "lesson 058".

**What the section's one-sentence summary of that proof means.** Each phrase names one step of lesson 058's proof. Write `μ = E[X]`.

- "The log moment-generating function" is `ψ(t) = ln E[exp(t(X − μ))]` ("psi of t"). The lemma says `ψ(t) ≤ t²B²/8`; taking `exp` of both sides gives the displayed inequality.
- "Its value and first derivative at zero vanish": `ψ(0) = ln E[exp(0)] = ln 1 = 0`, and `ψ′(0) = E[X − μ] = 0`.
- "Its second derivative is a variance under tilted finite weights": differentiating twice gives `ψ″(t)` = the variance of `X` when each value `x` is given the new weights `P(x) e^{tx} / Σ_{x′} P(x′) e^{tx′}` in place of `P(x)` (the weights are "tilted" toward large `x` when `t > 0`). The new weights are still a probability law on the same values, which lie in `[0, B]`, and a variable confined to an interval of length `B` has variance at most `B²/4` (lesson 058). So `ψ″(t) ≤ B²/4` for every `t`.
- "Taylor then gives the quadratic bound": Taylor's theorem with remainder (lesson 042) gives `ψ(t) = ψ(0) + tψ′(0) + (t²/2)ψ″(ξ)` for some `ξ` between 0 and `t`. The first two terms are 0 and `ψ″(ξ) ≤ B²/4`, so `ψ(t) ≤ (t²/2)(B²/4) = t²B²/8`.
- "The finite-valued hypothesis justifies differentiating the finite sum": `E[exp(t(X − μ))]` is a finite sum of exponentials, and a finite sum can be differentiated term by term. For infinitely many values that step would need a separate argument.

Lesson 058 proves the lemma for a variable in any interval `[a, b]`, with `(b − a)²` in place of `B²`; this lesson uses the case `[0, B]`.

The section proves the inequality in five lines, citing lesson 058 for the lemma. Here is the same proof with one operation per step. What is to be shown: `P(R̂_S(h) − R(h) ≥ ε) ≤ exp(−2nε²/B²)` (one side; the other side is the same argument). What may be assumed: the hypotheses listed in Idea 2, Markov's inequality (lesson 058: for a nonnegative random variable `Y` and `a > 0`, `P(Y ≥ a) ≤ E[Y]/a`), and the exponential-moment lemma displayed at the top of the section.

**By hand, every step.** Write `X_j = ℓ(h, Z_j)` for the loss on observation `j`, and `μ = R(h)` for its mean.

1. `R̂_S(h) − μ ≥ ε` is the same event as `Σ_j (X_j − μ) ≥ nε`. (Multiply both sides by `n > 0`; `n R̂_S(h) = Σ_j X_j` and `nμ = Σ_j μ`.)
2. Pick any number `t > 0`. The event is the same as `t Σ_j (X_j − μ) ≥ tnε`. (Multiplying by a positive number keeps the inequality.)
3. The event is the same as `exp(t Σ_j (X_j − μ)) ≥ exp(tnε)`. (`exp` is increasing, so it keeps the order.) The reason for this step: the left side is now a nonnegative random variable, so Markov's inequality applies to it.
4. Markov's inequality with `Y = exp(t Σ_j (X_j − μ))` and `a = exp(tnε)`: the probability is at most `E[Y] / exp(tnε) = exp(−tnε) E[Y]`.
5. `Y` is a product: `exp(t Σ_j (X_j − μ)) = Π_j exp(t(X_j − μ))`. (`exp` of a sum is the product of the `exp`s.)
6. The factors are independent, because the observations are. The expectation of a product of independent variables is the product of the expectations (lesson 054). So `E[Y] = Π_j E[exp(t(X_j − μ))]`. **This is where independence across observations is used.**
7. The lemma bounds each factor: `E[exp(t(X_j − μ))] ≤ exp(t²B²/8)`. **This is where the range `[0, B]` is used.**
8. There are `n` equal factors: `E[Y] ≤ exp(t²B²/8)^n = exp(n t²B²/8)`.
9. Combine steps 4 and 8: the probability is at most `exp(−tnε + n t²B²/8)`.
10. Step 9 holds for every `t > 0`, so use the `t` that makes the exponent smallest. The exponent `g(t) = −tnε + n t²B²/8` is an upward parabola in `t`. Its derivative is `g′(t) = −nε + n t B²/4` (the derivative of `t` is 1 and of `t²` is `2t`, lesson 039). Set it to zero: `t = 4ε/B²`. Two checks. (i) Step 2 required `t > 0`, and `4ε/B² > 0` because `ε > 0` and `B > 0`, so this `t` is allowed. (ii) The same point without calculus, by completing the square (lesson 013): `g(t) = (nB²/8)(t − 4ε/B²)² − 2nε²/B²`. (Multiply out: `(nB²/8)(t² − 8εt/B² + 16ε²/B⁴) = nB²t²/8 − nεt + 2nε²/B²`, and subtracting `2nε²/B²` leaves `g(t)`.) A square is never negative, so `g(t)` is smallest when the square is zero, at `t = 4ε/B²`, and the smallest value is `−2nε²/B²`; step 11 gets the same value by substitution.
11. Substitute. First term: `−(4ε/B²) nε = −4nε²/B²`. Second term: `n (16ε²/B⁴) B²/8 = 2nε²/B²`. Sum: `−4nε²/B² + 2nε²/B² = −2nε²/B²`.
12. So `P(R̂_S(h) − R(h) ≥ ε) ≤ exp(−2nε²/B²)`.
13. The other side, `P(R(h) − R̂_S(h) ≥ ε)`. Put `Y_j = B − X_j`. Each `Y_j` also lies in `[0, B]` (if `0 ≤ X_j ≤ B` then `0 ≤ B − X_j ≤ B`), the `Y_j` are independent with a common law, and their mean is `B − μ`. So steps 1 to 12 apply to the `Y_j` word for word, with the lemma in step 7 used in exactly the form stated, for a variable in `[0, B]`. Now `Y_j − (B − μ) = μ − X_j`, so "the average of the `Y_j` is at least `ε` above its mean" is the same event as "`R̂_S(h)` is at least `ε` below `R(h)`". Its probability is therefore at most the same number, `exp(−2nε²/B²)`. (Writing `−X_j` in place of `B − X_j` also works, because lesson 058 proves the lemma for any interval `[a, b]` and `−X_j` lies in `[−B, 0]`, an interval of the same length `B`; the form displayed in this lesson covers only `[0, B]`, which is why `B − X_j` is used here.)
14. "Off by at least `ε`" means "too high by `ε`, or too low by `ε`". The probability of "A or B" is at most `P(A) + P(B)` (the union bound of Idea 4). So the two-sided probability is at most `2 exp(−2nε²/B²)`.

**Where "h is fixed" is used.** In step 6. The losses `X_1, …, X_n` of one rule chosen in advance are independent. If the rule were chosen by looking at the sample, its losses on that sample would not be independent draws any more: they were selected for being small.

**In Python, line by line.** Two snippets. The first evaluates the exponent of step 9 for several `t` and confirms step 10.

<!-- run:074-16 -->
```python
from math import exp

n, eps, B = 100, 0.1, 1.0
best_t = 4 * eps / B ** 2
print("exponent(t) = -t n eps + n t^2 B^2 / 8, for n = 100, eps = 0.1, B = 1")
for t in (0.1, 0.2, 0.3, best_t, 0.5, 0.6, 0.8):
    exponent = -t * n * eps + n * t ** 2 * B ** 2 / 8
    print(f"  t = {t:.1f}   exponent = {exponent:8.4f}   bound exp(exponent) = {exp(exponent):.6f}")
print("smallest exponent is at t = 4 eps / B^2 =", best_t)
print("its value -2 n eps^2 / B^2 =", f"{-2 * n * eps ** 2 / B ** 2:.4f}", "  one-sided bound:", f"{exp(-2 * n * eps ** 2 / B ** 2):.6f}", "  two-sided:", f"{2 * exp(-2 * n * eps ** 2 / B ** 2):.6f}")
```
<!-- out:074-16 -->
```text
exponent(t) = -t n eps + n t^2 B^2 / 8, for n = 100, eps = 0.1, B = 1
  t = 0.1   exponent =  -0.8750   bound exp(exponent) = 0.416862
  t = 0.2   exponent =  -1.5000   bound exp(exponent) = 0.223130
  t = 0.3   exponent =  -1.8750   bound exp(exponent) = 0.153355
  t = 0.4   exponent =  -2.0000   bound exp(exponent) = 0.135335
  t = 0.5   exponent =  -1.8750   bound exp(exponent) = 0.153355
  t = 0.6   exponent =  -1.5000   bound exp(exponent) = 0.223130
  t = 0.8   exponent =   0.0000   bound exp(exponent) = 1.000000
smallest exponent is at t = 4 eps / B^2 = 0.4
its value -2 n eps^2 / B^2 = -2.0000   one-sided bound: 0.135335   two-sided: 0.270671
```

- `best_t = 4 * eps / B ** 2` is the minimizing `t` of step 10; here `0.4`.
- The loop computes the exponent `−tnε + nt²B²/8` for seven values of `t`. Each one gives a valid bound `exp(exponent)`.
- Read the column of exponents: it falls to `−2.0000` at `t = 0.4` and rises again on either side, symmetric (`−1.8750` at both `0.3` and `0.5`). At `t = 0.8` the exponent is 0 and the bound is 1: a badly chosen `t` gives a vacuous bound, and the proof is free to choose the best one.
- The last line prints `−2nε²/B² = −2`, the one-sided bound `0.135335` and the two-sided bound `0.270671`, the hand value of Idea 2.

The second snippet compares the bound with the exact binomial probability. `math.comb(n, k)` is the number of ways to choose `k` items from `n` (lesson 019); `comb(n, k) r^k (1 − r)^(n − k)` is the probability of exactly `k` errors in `n` observations when each is an error with probability `r` (lesson 056).

<!-- run:074-03 -->
```python
from math import comb, exp

def exact_two_sided_tail(n, risk, eps):
    """P(|k/n - risk| >= eps) when the number of errors k is Binomial(n, risk)."""
    total = 0.0
    for k in range(n + 1):
        if abs(k / n - risk) >= eps - 1e-12:
            total += comb(n, k) * risk ** k * (1 - risk) ** (n - k)
    return total

eps = 0.1
print("one fixed rule, eps = 0.1, losses in [0, 1]")
print("   n   Hoeffding 2exp(-2 n eps^2)   exact, R = 1/4   exact, R = 1/2")
for n in (10, 20, 50, 100, 200, 500):
    bound = min(1.0, 2 * exp(-2 * n * eps ** 2))
    print(f"{n:4d}   {bound:.2e}                     {exact_two_sided_tail(n, 0.25, eps):.2e}         {exact_two_sided_tail(n, 0.5, eps):.2e}")

# The wrong reading: count each of the 8**100 possible samples once, as if all were equally probable.
# h_3 is wrong on 4 of the 8 observations, so comb(100, k) * 4**k * 4**(100 - k) samples have k errors.
same_weight = sum(comb(100, k) * 4 ** 100 for k in range(101) if abs(k / 100 - 0.25) >= eps - 1e-12) / 8 ** 100
print("h_3, n = 100: probability under P^100 =", f"{exact_two_sided_tail(100, 0.25, eps):.6f}",
      "  fraction of all 8^100 samples, each counted once =", f"{same_weight:.6f}")
```
<!-- out:074-03 -->
```text
one fixed rule, eps = 0.1, losses in [0, 1]
   n   Hoeffding 2exp(-2 n eps^2)   exact, R = 1/4   exact, R = 1/2
  10   1.00e+00                     4.68e-01         7.54e-01
  20   1.00e+00                     4.39e-01         5.03e-01
  50   7.36e-01                     1.00e-01         2.03e-01
 100   2.71e-01                     2.75e-02         5.69e-02
 200   3.66e-02                     1.44e-03         5.69e-03
 500   9.08e-05                     4.38e-07         8.94e-06
h_3, n = 100: probability under P^100 = 0.027510   fraction of all 8^100 samples, each counted once = 0.999105
```

- `exact_two_sided_tail(n, risk, eps)` loops over every possible number of errors `k` from 0 to `n`, and adds the probability of `k` when the empirical risk `k/n` is at least `eps` away from `risk`. The small `1e-12` protects the comparison against float rounding when `k/n − risk` is meant to equal `eps` exactly.
- The table has one row per sample size: the Hoeffding bound (capped at 1) and the exact probability for a rule of true risk 1/4 and for one of true risk 1/2.
- The last three statements compute the wrong reading of Idea 1's "Say it aloud". Of the `8¹⁰⁰` ordered samples, those with errors of `h_3` at exactly `k` chosen positions number `4^k × 4^(100−k)` (four observations on which `h_3` is wrong, four on which it is right), and there are `comb(100, k)` ways to choose the positions. `same_weight` adds these counts over the `k` with `|k/100 − 1/4| ≥ 0.1` and divides by `8 ** 100`. The last line prints it beside the true probability: `0.999105` against `0.027510`. Counting samples as if they were equally probable turns a rare event into an almost certain one.

Read across a row. At `n = 100` the bound is `0.271`, and the exact probabilities are `0.0275` and `0.0569`: the bound is about ten times and five times too large. At `n = 500` the bound is `9.08e-05` against `4.38e-07` and `8.94e-06`. The bound is valid in every row and loose in every row, and it is looser for the rule with risk 1/4. That is expected: the inequality uses only the range `[0, 1]` of the loss and so must also cover a rule with risk 1/2, whose losses vary the most.

**Picture.**

![Three falling lines on a logarithmic vertical axis against sample size: the Hoeffding bound on top, the exact probability for a rule of risk one half below it, and the exact probability for a rule of risk one quarter lowest](../../figures/074_hoeffding_tail.png)

Look at the top line first, the Hoeffding bound: flat at 1 for small `n` (vacuous), then a straight falling line. On a logarithmic vertical axis a straight line means "multiplied by a constant factor for each fixed increase of `n`": exponential decay. The two lower lines are the exact probabilities (circles for true risk 1/2, squares for 1/4). Both stay under the bound at every `n`, and the vertical distance between a lower line and the top line is the looseness, read in powers of ten. The small steps in the lower lines come from the fact that an empirical risk can only be a multiple of `1/n`. Conclude: Hoeffding has the right shape (exponential in `n`) and a pessimistic constant.

#### Idea 4: the union bound, used in the open

**Say it aloud.** `P(A ∪ B) ≤ P(A) + P(B)`: "the probability of A or B is at most the probability of A plus the probability of B." For `M` events: "the probability that at least one of them happens is at most the sum of their probabilities." The symbol `∪` is "union": the event that at least one of the listed events happens.

**How to think about it.** Why "at most" and not "equals"? Outcomes that lie in both events are counted twice by the sum and once by the union. When does equality hold? When no outcome lies in two of the events. What does the bound need? Nothing: no independence, no knowledge of how the events overlap. That is why it is the tool of choice when the overlap is unknown, and why it can overcount badly when the events overlap a great deal.

**By hand, every step.** A die with faces 1 to 6, equally likely. `A` = "the face is 1, 2 or 3". `B` = "the face is 3 or 4".

1. `P(A) = 3/6`.
2. `P(B) = 2/6`.
3. `A ∪ B` = "the face is 1, 2, 3 or 4". `P(A ∪ B) = 4/6`.
4. Sum: `P(A) + P(B) = 3/6 + 2/6 = 5/6`.
5. Compare: `4/6 ≤ 5/6`. The bound holds. The difference `1/6` is the probability of face 3, the one outcome in both events, counted twice in step 4.

#### Idea 5: the good event, its complement, and the uniform bound

The section defines `G_ε = {S: for every h∈H, |R̂_S(h) − R(h)| ≤ ε}` and proves `P(G_εᶜ) ≤ min{1, 2M exp(−2nε²/B²)}`.

**Say it aloud.** "G epsilon is the set of samples S such that for every rule h in the class, the empirical risk of h on S is within epsilon of the true risk of h." By meaning: "the samples on which no rule in the class is misjudged by more than epsilon." `G_εᶜ` is "G epsilon complement": the samples not in `G_ε`. The bound: "the probability that the sample is not good is at most the smaller of one and two M times e to the minus two n epsilon squared over B squared." The word **uniform** means "for all rules of the class at the same time, with one tolerance". It does not mean a uniform distribution.

**How to think about it.** The statement has a quantifier inside a probability. Keep the two orders apart:

- "For every rule `h`: with high probability, `h` is estimated well." Each rule has its own set of bad samples. This is Hoeffding, once per rule.
- "With high probability: for every rule `h`, `h` is estimated well." One set of good samples that works for all rules simultaneously. This is `G_ε`, and it is the stronger statement.

Why is the second one needed? Because the learner will pick a rule after seeing the sample, and the pick will depend on the sample. A guarantee that holds for all rules at once covers whichever rule is picked. What is the price? The factor `M`. And what is the complement of "every rule is good"? "At least one rule is bad." That turns an intersection into a union, which is what the union bound handles.

**By hand, every step.** What is to be shown: `P(G_εᶜ) ≤ 2M exp(−2nε²/B²)`.

1. For each rule `h`, name its bad event: `B_h` = "`|R̂_S(h) − R(h)| > ε`". (Strictly greater, because `G_ε` uses "at most `ε`".)
2. A sample is in `G_ε` when no `B_h` happens. So a sample is outside `G_ε` when at least one `B_h` happens: `G_εᶜ = B_{h₁} ∪ B_{h₂} ∪ … ∪ B_{h_M}`. (The negation of "for every h, good" is "there exists an h that is bad", lesson 009.)
3. Union bound: `P(G_εᶜ) ≤ P(B_{h₁}) + … + P(B_{h_M})`.
4. Each `B_h` (miss greater than `ε`) is contained in the event "miss at least `ε`", so `P(B_h) ≤ P(|R̂_S(h) − R(h)| ≥ ε)`. (A smaller event has a smaller or equal probability, lesson 051.)
5. Each rule `h` in the list was fixed before sampling, so Hoeffding applies to it: `P(B_h) ≤ 2 exp(−2nε²/B²)`. **This is where "the class is fixed in advance" is used: every member of the list is a fixed rule.**
6. There are `M` terms, each at most the same number: `P(G_εᶜ) ≤ M × 2 exp(−2nε²/B²)`.
7. A probability is at most 1, so the bound can be capped: `min{1, 2M exp(−2nε²/B²)}`.

With numbers, threshold world, `M = 5`, `n = 200`, `ε = 0.1`: `2nε² = 4`; `exp(−4) ≈ 0.0183156`; `2M = 10`; bound `10 exp(−4) ≈ 10 × 0.0183156 = 0.183156`. The unrounded bound is `0.1831563…`, at most `0.183157`, so: with probability at least `1 − 0.183157 = 0.816843`, a sample of 200 estimates all five rules to within 0.1. When a lower bound on a probability is rounded, round it down (here to `0.816` if three digits are wanted); rounding up to `0.817` would claim slightly more than the bound proves, because `1 − 0.1831563… = 0.8168436…` is below `0.817`.

Equivalently, step 2 to step 6 read as a statement with both quantifiers visible: **with probability at least `1 − 2M exp(−2nε²/B²)` over the draw of the sample, for every rule `h` in the class, `|R̂_S(h) − R(h)| ≤ ε`.**

**In Python, line by line.** For `n = 8` the threshold world is small enough to compute every probability in the proof exactly. A sample of 8 observations is summarized by a **count table**: how many times each of the 8 possible observations occurred. The snippet lists all count tables, gives each its exact probability, and adds up the probabilities of the events `B_h` and of their union.

The probability of one count table, in two steps. (1) One ordered sample with counts `c_1, …, c_8` (`c_z` draws of observation `z`) has probability `P(z_1)^{c_1} × … × P(z_8)^{c_8}`: the draws are independent, so their probabilities multiply (lesson 052). (2) The number of ordered samples with those counts is `n!/(c_1! × … × c_8!)`: it is the number of distinct arrangements of a word with `c_1` copies of one letter, `c_2` of another, and so on (lesson 019, "arrangements of repeated letters"). Every one of those orderings has the same probability, so the count table has probability `[n!/(c_1! … c_8!)] × P(z_1)^{c_1} … P(z_8)^{c_8}`. This is the **multinomial** probability. The section "Work a complete three-outcome learning law" below states it for three outcomes and works one case by hand.

<!-- run:074-04 -->
```python
from fractions import Fraction
from math import exp, factorial

# Threshold world: 8 observations (x, y); clean label 1 when x >= 3; flipped with probability 1/4.
outcomes = [(x, y) for x in (1, 2, 3, 4) for y in (0, 1)]
sixteenths = [3 if y == (1 if x >= 3 else 0) else 1 for x, y in outcomes]      # P(z) = sixteenths / 16
thresholds = (1, 2, 3, 4, 5)
loss = {t: [0 if (1 if x >= t else 0) == y else 1 for x, y in outcomes] for t in thresholds}
risk = {t: Fraction(sum(s for s, l in zip(sixteenths, loss[t]) if l), 16) for t in thresholds}

def count_tables(n, parts):
    """Every way to split n observations into counts for `parts` outcomes."""
    if parts == 1:
        yield (n,)
        return
    for first in range(n + 1):
        for rest in count_tables(n - first, parts - 1):
            yield (first,) + rest

n, eps = 8, Fraction(1, 4)
bad = {t: Fraction(0) for t in thresholds}
any_bad = Fraction(0)
total = Fraction(0)
tables = 0
for counts in count_tables(n, 8):
    ways = factorial(n)
    numerator = 1
    for c, s in zip(counts, sixteenths):
        ways //= factorial(c)
        numerator *= s ** c
    weight = Fraction(ways * numerator, 16 ** n)
    total += weight
    tables += 1
    some = False
    for t in thresholds:
        empirical = Fraction(sum(c for c, l in zip(counts, loss[t]) if l), n)
        if abs(empirical - risk[t]) > eps:
            bad[t] += weight
            some = True
    if some:
        any_bad += weight

print("count tables enumerated:", tables, "  total probability:", total)
print("n = 8, eps = 1/4.  B_h is the event |empirical risk of h - true risk of h| > 1/4")
for t in thresholds:
    print(f"  P(B_h{t}) = {float(bad[t]):.6f}")
one_rule = 2 * exp(-2 * n * float(eps) ** 2)
print("largest single P(B_h)         :", f"{float(max(bad.values())):.6f}")
print("exact P(some rule is bad)     :", f"{float(any_bad):.6f}")
print("sum of the five P(B_h)        :", f"{float(sum(bad.values())):.6f}")
print("Hoeffding for one rule        :", f"{one_rule:.6f}")
print("5 x Hoeffding (uniform bound) :", f"{5 * one_rule:.6f}", " capped at 1 ->", f"{min(1.0, 5 * one_rule):.6f}")
```
<!-- out:074-04 -->
```text
count tables enumerated: 6435   total probability: 1
n = 8, eps = 1/4.  B_h is the event |empirical risk of h - true risk of h| > 1/4
  P(B_h1) = 0.070312
  P(B_h2) = 0.059305
  P(B_h3) = 0.027298
  P(B_h4) = 0.059305
  P(B_h5) = 0.070312
largest single P(B_h)         : 0.070312
exact P(some rule is bad)     : 0.173155
sum of the five P(B_h)        : 0.286532
Hoeffding for one rule        : 0.735759
5 x Hoeffding (uniform bound) : 3.678794  capped at 1 -> 1.000000
```

Line by line:

- `sixteenths` holds `P(z)` for each observation as a whole number of sixteenths (3 for a clean pair, 1 for a flipped pair).
- `loss[t]` is rule `h_t`'s row of the loss table: eight 0s and 1s. `risk[t]` is its true risk.
- `count_tables(n, parts)` is a **generator**: a function that produces values one at a time with `yield`. It produces every way to write `n` as an ordered sum of `parts` nonnegative whole numbers, by choosing the first count and then splitting the rest (it calls itself; lesson 015 on recurrences).
- `ways` is the number of ordered samples with these counts: `n!` divided by the factorial of each count. `numerator` multiplies `P(z)` once per occurrence, in sixteenths. `weight = Fraction(ways * numerator, 16 ** n)` is the exact probability of the count table.
- `empirical = Fraction(sum(c for c, l in zip(counts, loss[t]) if l), n)` adds the counts of the observations on which rule `t` is wrong and divides by `n`.
- `if abs(empirical - risk[t]) > eps:` is the event `B_h`; its probability accumulates in `bad[t]`. `some` records whether any rule was bad for this count table; that accumulates in `any_bad`.

Read the output from the top. 6435 count tables, total probability exactly 1. Then the proof, in numbers:

- each `P(B_h)` is small: between `0.027` and `0.070`;
- the exact probability that some rule is bad is `0.173155`: larger than any single `P(B_h)`, because five events together cover more samples than one;
- the sum of the five is `0.286532`, larger than the union, as the union bound says (step 3);
- Hoeffding for one rule is `0.735759`, larger than every exact `P(B_h)` (step 5);
- five times Hoeffding is `3.678794`, capped to `1`: at `n = 8` the final bound is vacuous, although each step that led to it is true.

**Picture.**

![Left: five bars, the exact probability of each rule's bad event. Right: three bars on a logarithmic axis, the exact probability that some rule is bad, the sum of the five probabilities, and five times the Hoeffding bound, with a dashed line at probability one](../../figures/074_union_bound.png)

**Moving picture.** [One fixed rule or the best of many](../../viz/pages/074_one_rule_or_the_best_of_many.html) The lesson’s five threshold rules share one sample of eight observations: h₄ wins with empirical risk 1/8 and true risk 3/8. Seeded samples show the largest gap, the simultaneous confidence radius, and the signed gap after selecting a winner. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, sliders for class size and sample size, a sample choice, and switches for confidence bands and the selection histogram, 2 questions to answer before you look, and a Python program that prints the same numbers. First subtract 3/8 from 1/8, then work out how the radius changes when the sample size quadruples.

Look at the right panel. Its three bars are the three numbers of the proof, in order: the exact probability that some rule is bad (`0.1732`), the sum of the five separate probabilities (`0.2865`), and five times the Hoeffding bound (`3.6788`). Each bar is taller than the one before; the first step up is the union bound's double counting of overlaps, and the second, much larger step is Hoeffding's pessimism. The dashed line marks probability 1; the third bar is above it, so the bound is vacuous at this `n`. The left panel shows the five separate probabilities; `h_3` has the smallest, because its losses vary least. The vertical axis on the right is logarithmic. Conclude: the uniform bound loses a little at the union step and a lot at the Hoeffding step, and both losses are the price of knowing nothing about the world.

**Common mistake.** Swapping the quantifiers: reading "each rule is misjudged with probability at most 0.07" as "the probability that any rule is misjudged is at most 0.07". The output above has both numbers for `n = 8`, `ε = 1/4`: the largest single `P(B_h)` is `0.070312`, and the exact probability that some rule is bad is `0.173155`, more than twice as large. With 5 rules the gap is a factor of about 2.5; with thousands of rules it is the difference between a guarantee and none. How to notice: ask where the words "for every h" sit, inside the probability or outside it. The repair is the union bound: pay the factor `M` (or compute the union exactly, as here).

A second mistake, which the section warns against in one sentence: believing the union bound needs the rules' errors to be independent. It does not. `h_4` and `h_5` make almost the same errors, their bad events overlap heavily, and the bound still holds; it only overcounts more.

**Why a researcher cares.** Every time many things are measured on one dataset and the best one is reported, this section is in play: many hyperparameter settings scored on one validation set, many checkpoints of one run, many metrics, many subgroups. One measurement has Hoeffding-sized error. The best of `M` measurements needs the uniform statement, and its error bar grows like the square root of `log M` (next section). The main tutorial's [Chapter 42, section 42.4](../../../tutorial/42_evaluation.md) discusses what happens when evaluation information leaks into selection, and [Neural-network foundations 3, section 1](../../../tutorial/00_nn_foundations_3_generalization_and_generative_models.md) states the one-rule Hoeffding bound for a test set. The research error this prevents is specific: quoting the one-rule confidence interval for a number that was selected as the best of many.

## Derive the ERM excess-risk bound on that same event

Fix any sample s∈G_ε. The event covers ĥ(s), even though this index was selected after s was observed, because it covers every member of the predeclared H. It also covers the fixed h*. Hence

```text
R(ĥ(s)) ≤ R̂_s(ĥ(s))+ε
         ≤ R̂_s(h*)+ε
         ≤ R(h*)+2ε.
```

The middle inequality is exact empirical minimization; the other two are two instances of the **same** uniform event. Therefore

```text
P(R(ĥ(S))−min_(h∈H)R(h)>2ε)
 ≤ P(G_εᶜ)
 ≤ min{1,2M exp(−2nε²/B²)}.
```

The selected rule's excess event is a subset of the uniform failure event, not generally equal to it. Uniform evaluation can fail while the learner still selects the population-best rule. An observed s can also violate the uniform condition while satisfying the numerical 2ε comparison by coincidence. Only the proved event inclusion is used for the probability bound.

If an algorithm returns a class member h̃(s) with known empirical slack η≥0,

```text
R̂_s(h̃(s)) ≤ min_(h∈H)R̂_s(h)+η,
```

the same chain adds η and yields excess at most 2ε+η on G_ε. It is a conditional guarantee using a valid slack bound, not evidence that a fixed number of gradient steps supplied that bound.

### Step by step: derive the ERM excess-risk bound on that same event

The previous section controlled how well each rule is *estimated*. This section turns that into a statement about the rule that is *selected*. It is the first place in the lesson where a rule chosen after seeing the data appears inside an inequality, and the argument that makes this legitimate is short enough to miss.

#### Idea 1: the three-step chain on one good sample

**Say it aloud.** The chain

```text
R(ĥ(s)) ≤ R̂_s(ĥ(s)) + ε ≤ R̂_s(h*) + ε ≤ R(h*) + 2ε
```

reads: "the true risk of the winner is at most the empirical risk of the winner plus epsilon; which is at most the empirical risk of h star plus epsilon; which is at most the true risk of h star plus two epsilon." By meaning: "on a good sample, the selected rule is at most two epsilon worse than the best rule in the class." The quantity `R(ĥ) − R(h*)` is the **excess risk**: how much worse than the best available rule.

**How to think about it.** There are four numbers on a line: two true risks (of the winner and of `h*`) and two empirical risks (of the same two rules). What is known about how they relate?

- True and empirical risk of *the same rule* are within `ε` of each other. That is what "the sample is in `G_ε`" means, and it holds for every rule in the class, so in particular for the winner and for `h*`.
- The winner's empirical risk is the smallest empirical risk in the class. So it is at most the empirical risk of `h*`. That is what "ERM" means.

Nothing else is used. The chain walks from the winner's true risk to the winner's empirical risk (first fact), across to `h*`'s empirical risk (second fact), and up to `h*`'s true risk (first fact again). Why `2ε` and not `ε`? Because the first fact is used twice, for two different rules, and in the unlucky case the two errors point in opposite directions: the winner looks `ε` better than it is, and `h*` looks `ε` worse than it is.

Why may the first fact be used for `ĥ(s)`, a rule that was chosen by looking at `s`? Because `G_ε` says "for every rule in the class". Whichever rule ERM returns, it is one of the `M` rules, and the event already covers it. No property of the selection is needed except that it selects from the fixed list.

**By hand, every step.** A real sample from the threshold world with `n = 40`, `ε = 1/10` (the snippet below draws it). Its empirical risks are `h_1`: 17/40, `h_2`: 11/40, `h_3`: 12/40, `h_4`: 16/40, `h_5`: 23/40.

1. Is the sample in `G_ε`? Compare each empirical risk with the true risk. `h_1`: `|17/40 − 20/40| = 3/40`. `h_2`: `|11/40 − 15/40| = 4/40`. `h_3`: `|12/40 − 10/40| = 2/40`. `h_4`: `|16/40 − 15/40| = 1/40`. `h_5`: `|23/40 − 20/40| = 3/40`. The tolerance is `1/10 = 4/40`. Every gap is at most `4/40`. Yes, the sample is good.
2. ERM: the smallest empirical risk is `11/40`, for `h_2`. So `ĥ(s) = h_2`. The best rule is `h* = h_3`.
3. Step 1 of the chain, the uniform event used for the winner: `R(h_2) ≤ R̂_s(h_2) + ε`. Numbers: `3/8 = 0.375 ≤ 11/40 + 4/40 = 15/40 = 0.375`. True (with equality: the winner's gap is exactly `ε`).
4. Step 2, ERM: `R̂_s(h_2) + ε ≤ R̂_s(h_3) + ε`. Numbers: `0.375 ≤ 12/40 + 4/40 = 16/40 = 0.400`. True, because `11/40 ≤ 12/40`.
5. Step 3, the uniform event used for `h*`: `R̂_s(h_3) + ε ≤ R(h_3) + 2ε`. Numbers: `0.400 ≤ 10/40 + 8/40 = 18/40 = 0.450`. True, because `R̂_s(h_3) = 12/40 ≤ R(h_3) + ε = 14/40`.
6. Read off the ends: `R(ĥ(s)) = 0.375 ≤ 0.450 = R(h*) + 2ε`. The excess risk is `3/8 − 1/4 = 1/8 = 0.125`, which is at most `2ε = 0.2`.

Check by a different route: compute the excess directly, without the chain. `R(h_2) − R(h_3) = 3/8 − 2/8 = 1/8`. And `1/8 = 0.125 ≤ 0.2`. The conclusion agrees.

**In Python, line by line.**

<!-- run:074-18 -->
```python
from fractions import Fraction
import random

law = {}
for x in (1, 2, 3, 4):
    clean = 1 if x >= 3 else 0
    law[(x, clean)] = Fraction(3, 16)
    law[(x, 1 - clean)] = Fraction(1, 16)
outcomes = sorted(law)
thresholds = (1, 2, 3, 4, 5)

def loss(theta, z):
    x, y = z
    return 0 if (1 if x >= theta else 0) == y else 1

risk = {t: sum(law[z] for z in outcomes if loss(t, z)) for t in thresholds}
n, eps = 40, Fraction(1, 10)
rng = random.Random(150)
sample = rng.choices(outcomes, weights=[float(law[z]) for z in outcomes], k=n)
empirical = {t: Fraction(sum(loss(t, z) for z in sample), n) for t in thresholds}
winner = min(thresholds, key=lambda t: (empirical[t], t))
star = min(thresholds, key=lambda t: (risk[t], t))

print("n = 40, eps = 1/10")
print("rule  empirical  true   |difference|  within eps?")
for t in thresholds:
    gap = abs(empirical[t] - risk[t])
    print(f"h_{t}   {str(empirical[t]):<9}  {str(risk[t]):<5}  {str(gap):<12}  {gap <= eps}")
in_G = all(abs(empirical[t] - risk[t]) <= eps for t in thresholds)
print("sample is in G_eps:", in_G)
print(f"ERM winner h_{winner}, best rule h_{star}")
a, b, c, d = risk[winner], empirical[winner] + eps, empirical[star] + eps, risk[star] + 2 * eps
print(f"R(winner) = {a} = {float(a):.4f}")
print(f"  <= empirical(winner) + eps = {empirical[winner]} + {eps} = {b} = {float(b):.4f}   {a <= b}")
print(f"  <= empirical(best) + eps   = {empirical[star]} + {eps} = {c} = {float(c):.4f}   {b <= c}")
print(f"  <= R(best) + 2 eps         = {risk[star]} + {2 * eps} = {d} = {float(d):.4f}   {c <= d}")
print("excess risk of the winner:", a - risk[star], " at most 2 eps =", 2 * eps, ":", a - risk[star] <= 2 * eps)
```
<!-- out:074-18 -->
```text
n = 40, eps = 1/10
rule  empirical  true   |difference|  within eps?
h_1   17/40      1/2    3/40          True
h_2   11/40      3/8    1/10          True
h_3   3/10       1/4    1/20          True
h_4   2/5        3/8    1/40          True
h_5   23/40      1/2    3/40          True
sample is in G_eps: True
ERM winner h_2, best rule h_3
R(winner) = 3/8 = 0.3750
  <= empirical(winner) + eps = 11/40 + 1/10 = 3/8 = 0.3750   True
  <= empirical(best) + eps   = 3/10 + 1/10 = 2/5 = 0.4000   True
  <= R(best) + 2 eps         = 1/4 + 1/5 = 9/20 = 0.4500   True
excess risk of the winner: 1/8  at most 2 eps = 1/5 : True
```

Line by line:

- The first block rebuilds the threshold world: `law`, `loss`, `risk`.
- `rng = random.Random(150)` and `rng.choices(...)` draw a sample of 40 with a fixed seed.
- `empirical = {t: Fraction(sum(loss(t, z) for z in sample), n) for t in thresholds}` is each rule's empirical risk as an exact fraction (the fractions print in lowest terms: `3/10` is `12/40`).
- The table prints, for each rule, the gap and whether it is within `ε`. `in_G = all(...)` is `True` only when every rule passes.
- `winner` and `star` are `ĥ(s)` and `h*`, both with the first-of-a-tie rule.
- `a, b, c, d` are the four expressions of the chain. Each printed line ends with the truth of one inequality.

All three inequalities print `True`, and the last line confirms the excess `1/8` is at most `2ε = 1/5`.

**Picture.**

![A number line from 0.20 to 0.50 with four marked points: the true risk of the best rule at 0.250, the empirical risk of the winner at 0.275, the empirical risk of the best rule at 0.300 and the true risk of the winner at 0.375; three horizontal segments below show the three steps, ending at the guarantee 0.450](../../figures/074_erm_chain.png)

Look at the four markers on the line first. The diamond on the right is what we care about, the winner's true risk, `0.375`. The circle on the left is the best achievable, `0.250`. The square and the triangle between them are the two empirical risks; the square (winner) is left of the triangle (`h*`), which is why ERM chose the winner. Below the line, the three segments are the three steps: step 1 has zero length here (the winner's gap is exactly `ε`), step 2 moves from `0.375` to `0.400`, step 3 from `0.400` to `0.450`, the dashed line. Conclude: the diamond can never be to the right of the dashed line on a good sample, and here it is well to the left of it.

#### Idea 2: from "on every good sample" to a probability

**Say it aloud.** `P(R(ĥ(S)) − min_{h∈H} R(h) > 2ε) ≤ P(G_εᶜ) ≤ min{1, 2M exp(−2nε²/B²)}`: "the probability that the excess risk of the selected rule exceeds two epsilon is at most the probability that the sample is not good, which is at most the smaller of one and two M e to the minus two n epsilon squared over B squared."

**How to think about it.** Idea 1 proved an implication about samples: *if* the sample is in `G_ε`, *then* the excess is at most `2ε`. Turn it around (the contrapositive, lesson 009): *if* the excess is more than `2ε`, *then* the sample is not in `G_ε`. So the set of samples with large excess is contained in the set of bad samples. A contained set has a smaller or equal probability. That is the entire step from the chain to the probability bound. The section adds a caution: contained, not equal. Many samples are outside `G_ε` and still give a small excess, or even the best rule; the bound charges for all of them.

**By hand, every step.**

1. Chain (Idea 1): `S ∈ G_ε` implies `R(ĥ(S)) − R(h*) ≤ 2ε`.
2. Contrapositive: `R(ĥ(S)) − R(h*) > 2ε` implies `S ∉ G_ε`.
3. As events: `{excess > 2ε} ⊆ G_εᶜ`.
4. Monotonicity of probability: `P(excess > 2ε) ≤ P(G_εᶜ)`.
5. Previous section: `P(G_εᶜ) ≤ min{1, 2M exp(−2nε²/B²)}`.
6. Chain the two: `P(excess > 2ε) ≤ min{1, 2M exp(−2nε²/B²)}`.

Read with every quantifier: **for a class and loss fixed in advance, for every `n ≥ 1` and every `ε > 0`: with probability at least `1 − 2M exp(−2nε²/B²)` over the sample, the rule returned by ERM has true risk at most `2ε` above the smallest true risk in the class.**

**In Python, line by line.** The snippet checks the containment exactly, by enumerating every count table of the threshold world for `n = 12` and `ε = 1/12`. (The values are chosen so that the event "excess greater than `2ε = 1/6`" is not empty: it means the winner is `h_1` or `h_5`, whose excess is `1/4`.) To stay fast it keeps each probability as a whole number, the numerator over the common denominator `16¹²`.

<!-- run:074-05 -->
```python
from fractions import Fraction
from math import exp, factorial

outcomes = [(x, y) for x in (1, 2, 3, 4) for y in (0, 1)]
sixteenths = [3 if y == (1 if x >= 3 else 0) else 1 for x, y in outcomes]
thresholds = (1, 2, 3, 4, 5)
loss = {t: [0 if (1 if x >= t else 0) == y else 1 for x, y in outcomes] for t in thresholds}
risk = {t: Fraction(sum(s for s, l in zip(sixteenths, loss[t]) if l), 16) for t in thresholds}
best_risk = min(risk.values())

def count_tables(n, parts):
    if parts == 1:
        yield (n,)
        return
    for first in range(n + 1):
        for rest in count_tables(n - first, parts - 1):
            yield (first,) + rest

n, eps = 12, Fraction(1, 12)
weight_of = {"not good": 0, "excess big": 0, "good and excess big": 0, "not good, excess small": 0}
winner_weight = {t: 0 for t in thresholds}
training_sum = 0     # sum of weight * (errors of the winner)
true_sum = Fraction(0)
for counts in count_tables(n, 8):
    weight = factorial(n)                       # an integer; the probability is weight / 16**n
    for c, s in zip(counts, sixteenths):
        weight = weight // factorial(c) * s ** c
    errors = {t: sum(c for c, l in zip(counts, loss[t]) if l) for t in thresholds}
    winner = min(thresholds, key=lambda t: (errors[t], t))
    good = all(abs(Fraction(errors[t], n) - risk[t]) <= eps for t in thresholds)
    excess_big = risk[winner] - best_risk > 2 * eps
    winner_weight[winner] += weight
    training_sum += weight * errors[winner]
    true_sum += weight * risk[winner]
    if not good:
        weight_of["not good"] += weight
    if excess_big:
        weight_of["excess big"] += weight
    if good and excess_big:
        weight_of["good and excess big"] += weight
    if not good and not excess_big:
        weight_of["not good, excess small"] += weight

scale = 16 ** n
print("n = 12, eps = 1/12, so 2 eps = 1/6")
print("P(ERM picks each rule):", {f"h_{t}": round(w / scale, 4) for t, w in winner_weight.items()})
print("P(sample in G_eps and excess > 2 eps) =", Fraction(weight_of["good and excess big"], scale), " (the chain forbids this)")
print("P(excess > 2 eps)                     =", f"{weight_of['excess big'] / scale:.6f}")
print("P(not G_eps)                          =", f"{weight_of['not good'] / scale:.6f}")
print("P(not G_eps and excess <= 2 eps)      =", f"{weight_of['not good, excess small'] / scale:.6f}")
print("uniform bound 2 M exp(-2 n eps^2)     =", f"{2 * 5 * exp(-2 * n * float(eps) ** 2):.6f}", " capped at 1 -> 1.000000")
print("average training risk of the winner:", f"{training_sum / scale / n:.6f}")
print("average true risk of the winner    :", f"{float(true_sum / scale):.6f}")
print("true risk of the best rule         :", f"{float(best_risk):.6f}")
```
<!-- out:074-05 -->
```text
n = 12, eps = 1/12, so 2 eps = 1/6
P(ERM picks each rule): {'h_1': 0.0978, 'h_2': 0.1836, 'h_3': 0.5965, 'h_4': 0.0874, 'h_5': 0.0348}
P(sample in G_eps and excess > 2 eps) = 0  (the chain forbids this)
P(excess > 2 eps)                     = 0.132595
P(not G_eps)                          = 0.876455
P(not G_eps and excess <= 2 eps)      = 0.743860
uniform bound 2 M exp(-2 n eps^2)     = 8.464817  capped at 1 -> 1.000000
average training risk of the winner: 0.218256
average true risk of the winner    : 0.317016
true risk of the best rule         : 0.250000
```

Line by line:

- `weight = weight // factorial(c) * s ** c` builds the multinomial numerator step by step: divide by each count's factorial, multiply by `P(z)` in sixteenths once per occurrence. (The integer division `//` is exact at every step. After the first `k` counts have been processed, the running value is `n!/(c_1! … c_k!)` times the whole number `s_1^{c_1} … s_k^{c_k}`. The first factor is a whole number, because it equals `C(n, c_1) × C(n − c_1, c_2) × … × C(n − c_1 − … − c_{k−1}, c_k) × (n − c_1 − … − c_k)!`, a product of binomial coefficients and one factorial. The next division, by `c_{k+1}!`, turns that first factor into `n!/(c_1! … c_{k+1}!)`, which is a whole number by the same product. So `c_{k+1}!` divides the first factor, and therefore divides the running value, which is that factor times a whole number.)
- `errors[t]` is the number of sample observations on which rule `t` is wrong.
- `winner = min(thresholds, key=lambda t: (errors[t], t))` is ERM with the tie rule.
- `good` tests membership in `G_ε` with exact fractions. `excess_big` tests `excess > 2ε`.
- Four running totals collect the probability of: not good; excess big; good and excess big; not good and excess small.
- `training_sum` and `true_sum` accumulate the winner's training errors and true risk, to print their averages.

Read the output. `P(sample in G_eps and excess > 2 eps) = 0`, exactly: no good sample has a large excess, which is the chain. `P(excess > 2 eps) = 0.132595` is below `P(not G_eps) = 0.876455`, which is the containment; and `0.743860` of the probability lies in samples that are not good and still have small excess, which is why containment is not equality. The Hoeffding-and-union bound is `8.46`, capped to 1: valid and vacuous at `n = 12`.

The last three lines are for the Common mistake below.

#### Idea 3: an optimizer that only gets close

**Say it aloud.** "If the returned rule's empirical risk is within eta of the smallest empirical risk, the excess is at most two epsilon plus eta, on the good event." `η` is the Greek letter eta.

**How to think about it.** Real training does not search a finite list exhaustively; it runs an optimizer that stops somewhere. The section's point is that the chain needs only one fact about the returned rule: how far its empirical risk is above the minimum. If that distance `η` is known, the middle step of the chain becomes `R̂_s(h̃) ≤ R̂_s(h*) + η`, and `η` is carried through to the end. If `η` is not known, the chain has a gap, and running the optimizer for a fixed number of steps does not fill it.

**By hand, every step.**

1. Uniform event for the returned rule `h̃`: `R(h̃) ≤ R̂_s(h̃) + ε`.
2. Slack: `R̂_s(h̃) ≤ min_h R̂_s(h) + η ≤ R̂_s(h*) + η`. (The minimum over the class is at most the value at `h*`.)
3. Uniform event for `h*`: `R̂_s(h*) ≤ R(h*) + ε`.
4. Add up: `R(h̃) ≤ R(h*) + 2ε + η`.

With numbers: in the sample of Idea 1, suppose a careless search returned `h_4` (empirical risk `16/40`) when the minimum was `11/40`. Then `η = 5/40 = 0.125`, and the guarantee is `R(h_4) ≤ 0.25 + 0.2 + 0.125 = 0.575`. The actual `R(h_4) = 0.375` satisfies it.

**Common mistake.** Reporting the winner's empirical (training) risk as if it were its true risk. The last three lines of the output above give the exact averages over all samples of size 12: the winner's training risk averages `0.218256`; the winner's true risk averages `0.317016`; the best rule's true risk is `0.250000`. So on average the training risk of the selected rule is *below* even the best rule's true risk, while its true risk is *above* it. The selected rule looks better than any rule in the class really is. The cause is selection: ERM picks the rule whose empirical risk came out lowest, and a low empirical risk is partly a good rule and partly a lucky sample. How to notice: the reported number is the minimum of several noisy numbers. The repair is in the section "Independent held-out evaluation": estimate the selected rule's risk on observations that played no part in selecting it.

**Why a researcher cares.** The chain is the template for almost every generalization argument: (true risk of what you chose) ≤ (its empirical risk) + (a uniform deviation term), and then (its empirical risk) ≤ (the comparator's empirical risk) because you optimized. In deep learning the first step is where the difficulty lies: the "class" covered by the uniform term is the set of all networks the training procedure could have produced, and for that set the deviation term from this lesson is enormous (see "Thinking like a researcher" below). The optimism measured in the Common mistake is the reason a training loss is never reported as the result: [Neural-network foundations 3, section 1](../../../tutorial/00_nn_foundations_3_generalization_and_generative_models.md) says "choosing the predictor to minimize those same observations changes the random variable". In this repository, [code/lab_gpt/train_gpt.py](../../../code/lab_gpt/train_gpt.py) lines 51 to 54 (`split_data`) hold out the last 10 percent of the tokens for validation, and lines 227 to 229 save `best.pt` whenever the validation loss reaches a new minimum: a selection among checkpoints made on the held-out data, which the held-out section returns to.

## Confidence radius and sufficient sample complexity

Choose 0<δ<1. For B>0, set

```text
ε_n = B √(ln(2M/δ)/(2n)).
```

Substitution gives `2M exp(−2nε_n²/B²)=δ`. With probability at least 1−δ, all risks are estimated within ε_n and ERM excess is at most 2ε_n. Risks always lie in [0,B], so excess is deterministically at most B; one may use min(B,2ε_n) as the numerical excess upper bound on the good event. If ε_n exceeds B, the confidence radius is a valid but uninformative comparison of already bounded risks.

For a desired excess α>0, choose ε=α/2 and solve:

```text
2M exp(−nα²/(2B²))≤δ,
n ≥ (2B²/α²) ln(2M/δ).
```

A sufficient integer sample size is the ceiling, with n≥1. It is sufficient, not proved necessary or optimal. In this finite setting this is an **agnostic PAC** guarantee: the target is closeness to the best rule in H, whether or not H contains a zero-risk rule. It does not assume realizability, and it does not compare to an unrestricted Bayes optimum.

For B=1, M=3, α=1/4, δ=1/20, the expression is `32 ln120≈153.199736`; n=154 suffices. A 95-percent sampling guarantee does not say that after one draw the realized winner has a newly computed 95-percent probability of being within α of a fixed unknown risk. It states that under the assumed sampling law, at most δ of possible draws have excess greater than α.

### Edge cases and limits

If B=0, every loss is zero, all empirical/population risks and excess risks are zero, and G_ε holds for every ε≥0. No B division or logarithmic sample calculation is needed. n=0 is excluded because an average with no observations needs a different definition.

If M=1, there is no selection among rules and excess relative to that class is exactly zero for every sample. Estimating its population risk can still have error: the two-sided one-rule Hoeffding bound has factor two, not zero. The class-relative learning task and the evaluation task are different.

If α≥B, excess≤B≤α holds deterministically for every rule in H, even without a concentration calculation. If ε≥B, the uniform event holds deterministically because every discrepancy is at most B. If δ tends to zero while 0<α<B and other parameters stay fixed, the displayed sufficient sample size grows without bound. δ=0 cannot be inserted into ln(2M/δ) to obtain a finite confidence-one guarantee. Special constant-loss or zero-range cases may still have exact guarantees, so no impossibility theorem for every problem is asserted.

The theorem is for fixed n. Repeatedly inspecting a sample and stopping when a desired bound or winner appears requires a sampling-plan argument, such as a declared finite union over possible sample sizes or a sequentially valid method. It is not justified by retrospectively inserting the realized stopping time into this fixed-n formula.

### Step by step: confidence radius and sufficient sample complexity

The bound `2M exp(−2nε²/B²)` relates four quantities: the sample size `n`, the tolerance `ε`, the class size `M`, and a failure probability. Until now `n` and `ε` were given and the failure probability came out. This section turns the formula around twice: fix the failure probability and `n`, solve for `ε`; then fix the failure probability and the wanted accuracy, solve for `n`.

#### Idea 1: the failure budget `δ` and the confidence radius `ε_n`

**Say it aloud.** `ε_n = B √(ln(2M/δ)/(2n))`: "epsilon sub n equals B times the square root of a fraction: on top, the natural log of two M over delta; on the bottom, two n." Do not say "the square root of the natural log of two M over delta, divided by two n": a listener can hear the division outside the square root, `B √(ln(2M/δ)) / (2n)`, or inside the logarithm, `B √(ln((2M/δ)/(2n)))`, and both are wrong. By meaning: "the tolerance that the bound can promise for all M rules at once, from n observations, allowing a failure probability of delta." `δ` (delta) is the **failure budget**: the largest probability, under the sampling law `P^n`, that the guarantee is allowed to fail. `1 − δ` is the **confidence**. `ε_n` is the **confidence radius**.

**How to think about it.** What kind of object is `δ`? A number between 0 and 1 that you choose before the experiment, such as `0.05`. It is not computed from data. What happens to `ε_n` as each input changes? More data: `n` is under the square root in the bottom, so four times the data halves the radius. A larger class: `M` is inside a logarithm, so even a thousand times more rules adds only `ln 1000 ≈ 6.9` under the root. A smaller failure budget: `δ` is inside the same logarithm, so demanding `δ = 0.005` in place of `0.05` adds only `ln 10 ≈ 2.3`. The data requirement is driven mainly by the accuracy wanted, and only mildly by the class size and the confidence.

**By hand, every step.** Solve `2M exp(−2nε²/B²) = δ` for `ε`.

1. Divide both sides by `2M`: `exp(−2nε²/B²) = δ/(2M)`.
2. Take the natural logarithm of both sides: `−2nε²/B² = ln(δ/(2M))`. (Both sides are positive, so the logarithm exists; `ln(exp(x)) = x`.)
3. Use `ln(a/b) = −ln(b/a)`: `−2nε²/B² = −ln(2M/δ)`.
4. Multiply both sides by `−1`: `2nε²/B² = ln(2M/δ)`. (The right side is positive because `2M/δ > 1`.)
5. Multiply both sides by `B²/(2n)`: `ε² = B² ln(2M/δ)/(2n)`.
6. Take the positive square root (`ε > 0`): `ε = B √(ln(2M/δ)/(2n))`.

With numbers: threshold world, `M = 5`, `δ = 0.05`, `n = 200`, `B = 1`.

1. `2M/δ = 10/0.05 = 200`.
2. `ln 200 ≈ 5.298317`.
3. `2n = 400`. `5.298317/400 = 0.01324579…` (keep these digits: step 4 needs them).
4. `√0.01324579 ≈ 0.115090`. (Rounding step 3 to `0.013246` first would give `√0.013246 ≈ 0.115091`, wrong in the last place.)

So with probability at least 0.95, a sample of 200 estimates all five risks to within `0.1151`, and the ERM winner's excess risk is at most `2 × 0.1151 = 0.2302`. The radius is rounded *up* (`0.115090… → 0.1151`), because a guarantee "within `ε`" stays true when `ε` is made larger; rounding down to `0.115` is not justified by substituting into this bound, since `10 exp(−400 × 0.115²) ≈ 0.0504176`, above `δ = 0.05`. A bound above the budget does not prove that the actual failure probability exceeds it. Here the guarantee remains true even at `0.115`: each empirical risk is `k/200`, and the five true risks are `100/200, 75/200, 50/200, 75/200, 100/200`. Every discrepancy is therefore a multiple of `1/200 = 0.005`. The two radii lie between the same adjacent possible gaps: `23/200 = 0.115 < ε_n < 24/200 = 0.12`. Because the good event includes its boundary, both radii admit exactly the gaps at most `23/200`. Thus `G_0.115 = G_ε_n`, whose probability is at least `0.95`. This extra argument uses the discrete risk values of this world; rounding the radius up is safe without it. Check by a different route: substitute back. With the unrounded radius, `2nε² = 400 × ln(200)/400 = ln 200`; `exp(−ln 200) = 1/200 = 0.005`; `2M × 0.005 = 10 × 0.005 = 0.05 = δ`. The check agrees. (With the rounded `0.01324579`, `400 × 0.01324579 = 5.298316`, which differs from `ln 200` only in the sixth decimal place.)

#### Idea 2: how many observations are enough

**Say it aloud.** `n ≥ (2B²/α²) ln(2M/δ)`: "n at least two B squared over alpha squared, times the natural log of two M over delta." By meaning: "a sample size that is enough for the ERM winner to be within alpha of the best rule in the class, with probability at least one minus delta." `α` (alpha) is the wanted bound on the excess risk. The smallest such `n` given by the formula is called a **sufficient sample size**; the function that returns it is the **sample complexity** bound.

**How to think about it.** "Sufficient" is a one-directional word. The formula says: with this many observations, the guarantee holds. It does not say: with fewer, it fails. The investigation at the end tests nine sample sizes in the threshold world. For the uniform-failure event `G_0.1ᶜ`, `n = 150` is the first tested size whose simulated frequency is at most `0.05`, compared with the bound's sufficient `265`: roughly half. This is an estimate on a sparse grid, not an exact minimum. The learner's event, excess risk greater than `0.2`, is different: its simulated frequency is already below `0.05` at `n = 25`. What is the comparator? The best rule *in the class*, not the best rule conceivable. This kind of guarantee is called **agnostic PAC**: "probably" (with probability at least `1 − δ`) "approximately correct" (within `α`), and "agnostic" because nothing is assumed about how good the best rule in the class is.

Two words in the section's last sentence need definitions. **Realizability** is the assumption that the class contains a rule with true risk zero (a rule that is never wrong). The threshold world is not realizable: its best rule, `h_3`, has risk `1/4`. The **Bayes optimum** is the smallest true risk of *any* rule at all, inside the class or outside it. In the threshold world it is also `1/4`: for each `x` the recorded label agrees with the clean label with probability `3/4`, so no rule can be wrong less often than `1/4` at that `x`, and `h_3`, which predicts the clean label everywhere, reaches that. In another class, without `h_3`, the best rule in the class would be worse than the Bayes optimum, and this lesson's guarantee would compare only with the best rule in the class. Exercise 18 asks about both words.

What does "95 percent" mean here? The section is careful: it is a statement about the procedure, over the draws of the sample. Before sampling, the probability under `P^n` that the sample leads to a winner within `α` of the best is at least 0.95: in the long run, at least 95 percent of samples *drawn from P* do (not 95 percent of all possible samples counted equally; see Idea 1 of the uniform-convergence part). After one sample is drawn and one winner is in hand, that winner either is or is not within `α`; nothing in this lesson assigns a probability to that.

**By hand, every step.** The excess is at most `2ε` on the good event, so to get excess at most `α`, use `ε = α/2`.

1. Requirement: `2M exp(−2n(α/2)²/B²) ≤ δ`.
2. Simplify the exponent: `(α/2)² = α²/4`, so `2n × α²/4 = nα²/2`. Requirement: `2M exp(−nα²/(2B²)) ≤ δ`.
3. Divide by `2M`: `exp(−nα²/(2B²)) ≤ δ/(2M)`.
4. Take logarithms (the logarithm is increasing, so the direction is kept): `−nα²/(2B²) ≤ ln(δ/(2M)) = −ln(2M/δ)`.
5. Multiply by `−1`, which reverses the inequality: `nα²/(2B²) ≥ ln(2M/δ)`.
6. Multiply by `2B²/α²` (positive): `n ≥ (2B²/α²) ln(2M/δ)`.
7. `n` is a whole number, so take the ceiling: the smallest integer at or above the right side. The ceiling of `x` is written `⌈x⌉` and read "the ceiling of x" (lesson 014); for example `⌈264.9⌉ = 265` and `⌈265⌉ = 265`.

With numbers: threshold world, `M = 5`, `δ = 0.05`, `α = 0.2`. `2/α² = 2/0.04 = 50`. `50 × 5.298317 = 264.91585`. Ceiling: `n = ⌈264.91585⌉ = 265`.

The section's example: `B = 1`, `M = 3`, `α = 1/4`, `δ = 1/20`. `2B²/α² = 2/(1/16) = 32`. `2M/δ = 6 × 20 = 120`. `ln 120 ≈ 4.787492`. `32 × 4.787492 = 153.199744`; with the unrounded logarithm, `32 ln 120 = 153.199736…`, the section's value (the two differ only because `ln 120` was rounded to six places before multiplying by 32). Ceiling: `n = 154` either way. Check: the bound at `n = 154` is `6 exp(−154/32) = 6 exp(−4.8125)`; `exp(−4.8125) ≈ 0.0081275`, and `6 × 0.0081275 = 0.048765`, which is at most `0.05`. (Seven decimal places of `exp(−4.8125)` are needed here: `6 × 0.008128 = 0.048768` would be off in the last place.)

**In Python, line by line.**

<!-- run:074-06 -->
```python
from math import ceil, exp, log, sqrt

def radius(n, M, delta, B=1.0):
    return B * sqrt(log(2 * M / delta) / (2 * n))

def sufficient_n(alpha, M, delta, B=1.0):
    return ceil((2 * B * B / alpha ** 2) * log(2 * M / delta))

M, delta = 5, 0.05
print("log(2 M / delta) = log(200) =", f"{log(2 * M / delta):.6f}")
print("confidence radius eps_n for M = 5, delta = 0.05")
for n in (50, 200, 800, 3200):
    eps = radius(n, M, delta)
    print(f"  n = {n:5d}   eps_n = {eps:.6f}   check 2 M exp(-2 n eps^2) = {2 * M * exp(-2 * n * eps ** 2):.6f}")

print("sufficient n for excess at most alpha, delta = 0.05")
print("  M          alpha = 0.2   alpha = 0.1   alpha = 0.05")
for M in (1, 5, 100, 10**4, 10**6, 10**9):
    row = [sufficient_n(alpha, M, delta) for alpha in (0.2, 0.1, 0.05)]
    print(f"  {M:<10d} {row[0]:>10d} {row[1]:>13d} {row[2]:>14d}")

print("the lesson's example: B = 1, M = 3, alpha = 1/4, delta = 1/20")
value = 32 * log(120)
print("  32 log(120) =", f"{value:.6f}", " ceiling:", ceil(value), " bound at that n:", f"{6 * exp(-ceil(value) / 32):.6f}")
```
<!-- out:074-06 -->
```text
log(2 M / delta) = log(200) = 5.298317
confidence radius eps_n for M = 5, delta = 0.05
  n =    50   eps_n = 0.230181   check 2 M exp(-2 n eps^2) = 0.050000
  n =   200   eps_n = 0.115090   check 2 M exp(-2 n eps^2) = 0.050000
  n =   800   eps_n = 0.057545   check 2 M exp(-2 n eps^2) = 0.050000
  n =  3200   eps_n = 0.028773   check 2 M exp(-2 n eps^2) = 0.050000
sufficient n for excess at most alpha, delta = 0.05
  M          alpha = 0.2   alpha = 0.1   alpha = 0.05
  1                 185           738           2952
  5                 265          1060           4239
  100               415          1659           6636
  10000             645          2580          10320
  1000000           876          3501          14004
  1000000000       1221          4883          19530
the lesson's example: B = 1, M = 3, alpha = 1/4, delta = 1/20
  32 log(120) = 153.199736  ceiling: 154  bound at that n: 0.048765
```

Line by line:

- `radius(n, M, delta, B=1.0)` is the formula for `ε_n`; `B=1.0` is a default argument.
- `sufficient_n(alpha, M, delta, B=1.0)` is the sample-size formula; `ceil` rounds up to a whole number.
- The first table prints `ε_n` for four sample sizes, each four times the previous one, and substitutes back: the check column is `0.050000` every time.
- The second table prints the sufficient `n` for six class sizes and three accuracies.
- The last lines reproduce the section's `153.199736`, `154` and `0.048765`.

Read the first table: each time `n` is multiplied by 4, `ε_n` halves (`0.230`, `0.115`, `0.058`, `0.029`). Read the second table along a row: halving `α` multiplies `n` by about 4 (`265 → 1060 → 4239`). Read it down a column: from `M = 5` to `M = 10⁹`, a factor of two hundred million in class size, `n` grows from 265 to 1221, a factor of less than 5. One row needs a comment. For `M = 1` the formula prints 185, and the section's edge-case paragraph says the truth is better: with one rule there is nothing to select, the excess is zero for every sample, and any `n ≥ 1` meets the guarantee. The formula is sufficient, not necessary; the `M = 1` row is the plainest case of that.

**Picture.**

![Three straight rising lines of sufficient sample size against class size expressed as a power of ten, one line per accuracy 0.2, 0.1 and 0.05; the line for 0.05 is far above the others](../../figures/074_sample_size.png)

Look at the horizontal axis first: it is the class size as a power of ten, from one rule on the left to a billion rules on the right. On this axis each line is straight: the sufficient `n` grows by the same amount for every factor of ten in `M`. That is logarithmic growth. Then compare the three lines (solid with circles for `α = 0.2`, dashed with squares for `0.1`, dotted with triangles for `0.05`): each halving of `α` lifts the line by a factor of four. Conclude: accuracy is expensive (inverse square), class size is cheap (logarithm).

#### Idea 3: the edge cases, one at a time

The subsection "Edge cases and limits" lists six special inputs. For each, ask the same two questions: is the guarantee true for a trivial reason, or is the input outside the formula?

**Say it aloud.** "If B equals zero, every loss is zero." "If M equals one, the excess is zero for every sample." "If alpha is at least B, the excess is at most alpha for every rule." "Delta equal to zero cannot be put into the logarithm." "n equal to zero is excluded."

**How to think about it.**

- `B = 0`: all losses are 0, so all risks are 0 and equal. Trivially true; the formula would divide by `B²` in the exponent, so the case is handled separately.
- `M = 1`: one rule. ERM returns it; it is also `h*`; excess is exactly 0. Trivially true. But *estimating* that one rule's risk still has error: the one-rule Hoeffding bound `2 exp(−2nε²/B²)` (for `B > 0`) applies, with its factor 2. Two different tasks: choosing among rules, and measuring a rule.
- `α ≥ B`: every risk lies in `[0, B]`, so any two risks differ by at most `B ≤ α`. Trivially true.
- `ε ≥ B`: empirical and true risk both lie in `[0, B]`, so they differ by at most `B ≤ ε`. `G_ε` contains every sample.
- `δ → 0`: `ln(2M/δ)` grows without bound; `δ = 0` is not allowed in the formula. Certainty costs infinitely many observations in this bound.
- `n = 0`: an average over no observations is not defined here.
- Stopping when the result looks good (last paragraph): the theorem is for an `n` fixed in advance. Looking at the data to decide when to stop makes `n` depend on the sample, and the theorem's event is no longer the event that occurred.

**Common mistake.** Using the base-10 logarithm where the formula has the natural logarithm. The formula came from undoing `exp`, and only `ln` undoes `exp`.

<!-- run:074-15 -->
```python
from math import ceil, exp, log, log10

M, delta, alpha = 5, 0.05, 0.2
right = ceil((2 / alpha ** 2) * log(2 * M / delta))
wrong = ceil((2 / alpha ** 2) * log10(2 * M / delta))
for name, n in (("natural log", right), ("log base 10", wrong)):
    bound = 2 * M * exp(-n * alpha ** 2 / 2)
    print(f"{name:<12}: n = {n:4d}   failure bound 2 M exp(-n alpha^2 / 2) = {bound:.6f}   at most delta = {delta}: {bound <= delta}")
print("ratio of the two logarithms:", f"{log(200) / log10(200):.6f}", " = log(10) =", f"{log(10):.6f}")
```
<!-- out:074-15 -->
```text
natural log : n =  265   failure bound 2 M exp(-n alpha^2 / 2) = 0.049916   at most delta = 0.05: True
log base 10 : n =  116   failure bound 2 M exp(-n alpha^2 / 2) = 0.982736   at most delta = 0.05: False
ratio of the two logarithms: 2.302585  = log(10) = 2.302585
```

With the natural logarithm, `n = 265` and the failure bound is `0.049916`, within the budget. With `log10`, `n = 116`, and the failure bound at that `n` is `0.982736`: the "guarantee" allows failure 98 percent of the time. The two logarithms differ by the constant factor `ln 10 ≈ 2.302585`, so the wrong `n` is too small by that factor. How to notice: substitute the computed `n` back into `2M exp(−nα²/2)` and compare with `δ`; the snippet does that in its last column. The same substitution catches rounding `153.2` down to 153 (the section "Python: sufficient counts and a sample event" runs it).

**Why a researcher cares.** The shape `√(log(M/δ)/n)` is the error bar of any "best of `M`" result, and its three dependences are worth knowing by heart: inverse square root in the data, square root of a logarithm in the number of things compared, square root of a logarithm in the confidence. A test set of 10,000 examples supports comparing a thousand models to within about 2.3 percentage points (Problem 6 below computes it), and under this bound a ten times smaller radius, 0.23 points, needs a hundred times the data. The other half of the lesson is the word "sufficient": these formulas give safe sample sizes, not required ones, and for neural networks the "safe" size is far beyond any dataset (the last part of "Thinking like a researcher"). The edge-case list is a research habit in miniature: before trusting a formula, try the inputs at its boundary. The paragraph on stopping rules is the theory behind a practical rule: decide the evaluation set and its size before looking at results.

## Work a complete three-outcome learning law

Let P(z₁)=1/2, P(z₂)=1/3, P(z₃)=1/6. Consider fixed binary-loss rows

```text
             z₁  z₂  z₃
h₁            0   1   1
h₂            1   0   1
h₃            1   1   0.
```

They describe a finite decision problem: h_i is correct only on outcome i. A concrete feature/label realization can produce such rows, but the risk argument needs only the declared loss table. Population risks are R₁=1/2, R₂=2/3, R₃=5/6, so h*=h₁.

For observed counts (c₁,c₂,c₃) with total n, empirical risks are `(1−c₁/n,1−c₂/n,1−c₃/n)`. ERM selects the largest count, breaking ties by the first rule. At n=4, counts (1,3,0) select h₂ with empirical risk 1/4 but population risk 2/3. The class optimum has population risk 1/2, giving excess 1/6. The three discrepancies are 1/4, 5/12, and 1/6. Thus ε=1/4 does not give the uniform good event, even though the winner's excess 1/6 is below 2ε=1/2.

For counts (2,2,0), h₁ and h₂ both have empirical risk 1/2 and the first-rule tie selects h₁. Its excess is zero. Changing a tie rule can change the selected-risk distribution, but every exact ERM tie rule still obeys the proved event argument.

To calculate exact probabilities, group the ordered iid records by their counts. A count triple has probability

```text
[n!/(c₁!c₂!c₃!)] (1/2)^c₁ (1/3)^c₂ (1/6)^c₃.
```

The combinatorial coefficient counts records producing those counts. Summing over all nonnegative triples of total n gives one. Losses depend only on counts, so their event probabilities can be enumerated this way without simulation. The analytical upper bound and actual probability need not be close.

### Step by step: work a complete three-outcome learning law

This section is the lesson's own worked example: three possible observations, three rules, and a sample of four. It is small enough that every possible sample can be listed. This part lists them.

**Say it aloud.** The loss table reads row by row: "h one has loss zero on z one and loss one on z two and z three", and so on: "rule i is right only on outcome i." `R₁ = 1/2`: "the true risk of h one is one half." The count triple `(c₁, c₂, c₃)`: "c one draws were z one, c two were z two, c three were z three." The probability formula `[n!/(c₁!c₂!c₃!)] (1/2)^c₁ (1/3)^c₂ (1/6)^c₃` reads "n factorial over the product of the three count factorials, times one half to the c one, one third to the c two, one sixth to the c three": "the number of orderings with these counts, times the probability of any one such ordering." This is the **multinomial** probability, the three-outcome version of the binomial of lesson 056.

**How to think about it.**

- *What does a sample look like?* An ordered list of four outcomes, such as `(z₂, z₁, z₂, z₂)`. There are `3⁴ = 81` ordered lists.
- *What do the rules' empirical risks depend on?* Only on how many times each outcome occurred, not on the order. So the 81 lists can be grouped by their counts. There are 15 different count triples with total 4.
- *Why is the empirical risk of `h_i` equal to `1 − c_i/n`?* `h_i` is right exactly on outcome `z_i`. It is right `c_i` times and wrong `n − c_i` times. So its error fraction is `(n − c_i)/n = 1 − c_i/n`.
- *Who wins?* The smallest empirical risk belongs to the largest count. ERM picks the rule of the most frequent outcome, the first one in a tie.
- *Why is this example useful?* Because everything that is a bound elsewhere is an exact number here. The section's last sentence states the lesson of the example: "The analytical upper bound and actual probability need not be close."

**By hand, every step.** True risks first. `h_1` is wrong on `z₂` and `z₃`: `R₁ = P(z₂) + P(z₃) = 1/3 + 1/6 = 2/6 + 1/6 = 3/6 = 1/2`. `h_2` is wrong on `z₁` and `z₃`: `R₂ = 1/2 + 1/6 = 3/6 + 1/6 = 4/6 = 2/3`. `h_3` is wrong on `z₁` and `z₂`: `R₃ = 1/2 + 1/3 = 3/6 + 2/6 = 5/6`. Shortcut and check: `R_i = 1 − P(z_i)`: `1 − 1/2`, `1 − 1/3`, `1 − 1/6`. The same three numbers. So `h* = h_1`.

Now the counts `(1, 3, 0)`: one `z₁`, three `z₂`, no `z₃`.

1. Empirical risks: `1 − 1/4 = 3/4`, `1 − 3/4 = 1/4`, `1 − 0/4 = 1`.
2. Winner: the smallest is `1/4`, so `ĥ = h_2`.
3. True risk of the winner: `R₂ = 2/3`. Excess: `2/3 − 1/2 = 4/6 − 3/6 = 1/6`.
4. Gaps between empirical and true risk: `h_1`: `|3/4 − 1/2| = 1/4`. `h_2`: `|1/4 − 2/3| = |3/12 − 8/12| = 5/12`. `h_3`: `|1 − 5/6| = 1/6`.
5. Largest gap: `5/12`. With `ε = 1/4 = 3/12`: `5/12 > 3/12`, so this sample is not in `G_ε`.
6. And yet the excess `1/6` is below `2ε = 1/2`. The chain's conclusion holds on this sample although its hypothesis does not: the good event is sufficient for a small excess, not necessary.

The probability of the counts `(1, 3, 0)`:

1. How many ordered lists have one `z₁` and three `z₂`? Choose which of the 4 positions holds the `z₁`: 4 ways. By the formula: `4!/(1! 3! 0!) = 24/(1 × 6 × 1) = 4`. (`0! = 1`.)
2. Probability of one such list, for example `(z₁, z₂, z₂, z₂)`: `(1/2)(1/3)(1/3)(1/3) = 1/54`. (Independent draws: multiply.)
3. Total: `4 × 1/54 = 4/54 = 2/27`.

Check: `2/27 ≈ 0.0741`. This is the value in the section's exercise 10 and in the table below.

**In Python, line by line.** The snippet does not use the multinomial formula. It lists all 81 ordered samples, multiplies out the probability of each, and groups them by counts; the formula's coefficients then appear in the "records" column as counts of actual lists.

<!-- run:074-07 -->
```python
from fractions import Fraction
from itertools import product

p = {1: Fraction(1, 2), 2: Fraction(1, 3), 3: Fraction(1, 6)}
risk = {i: 1 - p[i] for i in (1, 2, 3)}          # h_i is wrong unless the outcome is z_i
n, eps = 4, Fraction(1, 4)

by_counts = {}
records = 0
for record in product((1, 2, 3), repeat=n):       # every ordered sample of 4 outcomes
    records += 1
    weight = Fraction(1)
    for outcome in record:
        weight *= p[outcome]
    counts = tuple(record.count(i) for i in (1, 2, 3))
    ways, total = by_counts.get(counts, (0, Fraction(0)))
    by_counts[counts] = (ways + 1, total + weight)

print("ordered records:", records, "  different count triples:", len(by_counts))
print("counts     records  probability  empirical risks      winner  largest gap  in G?")
bad = Fraction(0)
for counts in sorted(by_counts, reverse=True):
    ways, weight = by_counts[counts]
    empirical = [1 - Fraction(c, n) for c in counts]
    winner = min((1, 2, 3), key=lambda i: (empirical[i - 1], i))
    gap = max(abs(empirical[i - 1] - risk[i]) for i in (1, 2, 3))
    good = gap <= eps
    if not good:
        bad += weight
    shown = ", ".join(str(e) for e in empirical)
    print(f"{str(counts):<10} {ways:>4}     {str(weight):<11}  {shown:<19}  h_{winner}     {str(gap):<11}  {'yes' if good else 'no'}")
print("total probability:", sum(w for _, w in by_counts.values()))
print("P(not G) for eps = 1/4:", bad)
```
<!-- out:074-07 -->
```text
ordered records: 81   different count triples: 15
counts     records  probability  empirical risks      winner  largest gap  in G?
(4, 0, 0)     1     1/16         0, 1, 1              h_1     1/2          no
(3, 1, 0)     4     1/6          1/4, 3/4, 1          h_1     1/4          yes
(3, 0, 1)     4     1/12         1/4, 1, 3/4          h_1     1/3          no
(2, 2, 0)     6     1/6          1/2, 1/2, 1          h_1     1/6          yes
(2, 1, 1)    12     1/6          1/2, 3/4, 3/4        h_1     1/12         yes
(2, 0, 2)     6     1/24         1/2, 1, 1/2          h_1     1/3          no
(1, 3, 0)     4     2/27         3/4, 1/4, 1          h_2     5/12         no
(1, 2, 1)    12     1/9          3/4, 1/2, 3/4        h_2     1/4          yes
(1, 1, 2)    12     1/18         3/4, 3/4, 1/2        h_3     1/3          no
(1, 0, 3)     4     1/108        3/4, 1, 1/4          h_3     7/12         no
(0, 4, 0)     1     1/81         1, 0, 1              h_2     2/3          no
(0, 3, 1)     4     2/81         1, 1/4, 3/4          h_2     1/2          no
(0, 2, 2)     6     1/54         1, 1/2, 1/2          h_2     1/2          no
(0, 1, 3)     4     1/162        1, 3/4, 1/4          h_3     7/12         no
(0, 0, 4)     1     1/1296       1, 1, 0              h_3     5/6          no
total probability: 1
P(not G) for eps = 1/4: 7/18
```

Line by line:

- `p = {1: Fraction(1, 2), 2: Fraction(1, 3), 3: Fraction(1, 6)}` is the law; `risk[i] = 1 - p[i]`.
- `product((1, 2, 3), repeat=n)` from `itertools` produces every ordered list of `n = 4` outcomes: 81 of them.
- `weight *= p[outcome]` multiplies the probabilities of the four draws: the probability of this ordered list.
- `counts = tuple(record.count(i) for i in (1, 2, 3))` is the count triple of the list.
- `by_counts.get(counts, (0, Fraction(0)))` looks up the running pair (number of lists, total probability) for this triple, starting from zero if the triple is new; the next line stores the updated pair.
- In the second loop, `empirical`, `winner`, `gap` and `good` are computed for each triple as in the hand calculation.

Read the table. The "records" column holds the multinomial coefficients `1, 4, 4, 6, 12, …`, and they add to 81. The row `(1, 3, 0)` shows 4 records, probability `2/27`, empirical risks `3/4, 1/4, 1`, winner `h_2`, largest gap `5/12`, not in `G`: every hand value. The row `(2, 2, 0)` shows the tie of the section: empirical risks `1/2, 1/2, 1`, and the first-rule tie-break gives `h_1`. Only four of the fifteen triples are in `G` for `ε = 1/4`; their probabilities add to `1/6 + 1/6 + 1/6 + 1/9 = 11/18`, so `P(not G) = 7/18`, the "uniform failure probability" that the section's first Python program prints.

**Picture.**

![A triangle of fifteen markers, one for each count triple of a sample of four; circles where ERM picks h_1, squares where it picks h_2, triangles where it picks h_3; filled markers for samples in the good event and hollow ones otherwise; each labelled with its counts and probability](../../figures/074_counts_triangle.png)

Each marker is one count triple; the bottom-left corner is "all four draws are `z₁`", the bottom-right corner "all four are `z₂`", the top "all four are `z₃`". Look at the marker shapes first: circles (ERM picks `h_1`) fill the left side, squares (`h_2`) the right, triangles (`h_3`) the top. The winner is the rule of the nearest corner, because the nearest corner is the outcome with the largest count. Three markers sit exactly halfway between two corners, `(2, 2, 0)`, `(2, 0, 2)` and `(0, 2, 2)`: these are the ERM ties, and the tie rule gives them to the lower-numbered rule (`h_1` for the first two, `h_2` for the third), which is why they are drawn as a circle, a circle and a square. Then look at filled against hollow: only four markers are filled, the samples in the good event for `ε = 1/4`, and they sit together near the point where the counts are close to their expected values `(2, 4/3, 2/3)`. The label under each marker gives the counts and the exact probability. Conclude: the good event is a small region around "the sample looks like the world", and most of the hollow markers still lead to a reasonable winner.

**Common mistake.** Treating the 15 count triples as equally likely, and computing a probability as "favourable triples over 15". For "the sample is in `G`" that gives `4/15 ≈ 0.267`. The table gives the exact value: the four good triples have probabilities `1/6, 1/6, 1/6, 1/9`, total `11/18 ≈ 0.611`. The wrong answer is less than half the right one. Two things make triples unequal: different numbers of orderings (1 for `(4,0,0)`, 12 for `(2,1,1)`), and different probabilities per ordering (`z₁` is three times as likely as `z₃`). How to notice: the "probability" column of the table is not constant. The repair is the multinomial weight, or direct enumeration of ordered samples as in the snippet.

**Why a researcher cares.** A fully enumerable example is a test instrument. Every claim in a learning-theory argument can be checked against it exactly: the bound must be at least the exact value, the containment of events must hold with no exceptions, the probabilities must add to one. When a new bound or a new estimator is proposed, running it first on a world like this one finds algebra errors and reversed inequalities before any expensive experiment. The main tutorial uses the same method ("exact enumeration, without a neural-network training claim") for its capacity example in [Neural-network foundations 3, section 3](../../../tutorial/00_nn_foundations_3_generalization_and_generative_models.md).

## Why choosing the class afterward changes the experiment

A selected member of a fixed H is allowed because the uniform event already covers it. A singleton H_S chosen from the observed sample is different: the one-fixed-rule Hoeffding proof cannot treat its loss row as independent of the sample that selected it. Declaring only the final winner after a broad search does not make M=1 in the earlier theorem.

Here is a numerical counterexample to that invalid substitution. There are eight feature values, drawn iid uniformly, each with true label zero. A learner predicts zero on every observed feature value and one on every feature value not observed. For n=4, its training loss is always zero. Its population risk is the fraction of the eight values not observed.

If all four observations are distinct, risk is exactly 1/2. If any repeat occurs, fewer than four values were observed and risk is greater than 1/2. There are 8·7·6·5 ordered distinct records among 8⁴ records, so

```text
P(R(ĥ)−R̂_S(ĥ)>1/2)
 = 1−(8·7·6·5)/8⁴ = 151/256 ≈0.589844.
```

The incorrectly applied single-fixed-rule bound would be `2exp(−2·4·(1/2)²)=2exp(−2)≈0.270671`, smaller than the actual failure probability. The prerequisite failed, not Hoeffding. The actual fixed class of all binary functions on eight inputs has M=2⁸=256 and includes every possible selected memorizer. Its valid uniform bound is min(1,512exp(−2))=1, which asserts no nontrivial accuracy here.

Its expected selected risk is `(7/8)^4=2401/4096`: each of the eight feature values is unseen with probability (7/8)^4, and averaging its unseen indicator gives the same value by linearity. The fixed class also contains the always-zero rule with risk zero. Zero empirical risk therefore coexists with substantial excess risk.

Infinite or unrestricted classes need their own complexity argument. One can sometimes condition on independently generated training information, freeze a finite candidate class, and apply this theorem to a new sample. One cannot merely call a dependent class “fixed” after the observations it used.

### Step by step: why choosing the class afterward changes the experiment

Every theorem so far began "for a class fixed before the sample". This section shows what goes wrong without that phrase, with a learner that builds its rule out of the sample itself.

**Say it aloud.** "A singleton H sub S chosen from the observed sample": "a class with one member, where the member was picked by looking at the data." `P(R(ĥ) − R̂_S(ĥ) > 1/2) = 151/256`: "the probability that the true risk of the learned rule exceeds its training risk by more than one half is 151 over 256." The key phrase: "the prerequisite failed, not Hoeffding."

**How to think about it.**

- *What is the learner?* A memorizer. There are 8 possible feature values, and the true label of every one of them is 0. The learner predicts 0 on every feature value it saw in training and 1 on every value it did not see.
- *What is its training risk?* Zero, on every sample: on values it saw, it predicts 0, which is right.
- *What is its true risk?* It is wrong on exactly the values it did not see. Features are uniform, so its true risk is the fraction of the 8 values that are missing from the sample.
- *Why is Hoeffding with `M = 1` not applicable?* Hoeffding needs the rule to be fixed before the sample. Here the rule is a different function for different samples: it is built from the sample. Its losses on the training points are not independent draws from its loss distribution; they are all 0 by construction.
- *What fixed class covers the learner?* A convenient containing class is all `2⁸ = 256` binary rules on the 8 values. With `n = 4`, the memorizer itself can output only rules whose zero-prediction set has between 1 and 4 members: that set is exactly the set of observed features. Every such subset can occur. So the number of possible outputs is `C(8,1) + C(8,2) + C(8,3) + C(8,4) = 8 + 28 + 56 + 70 = 162`. Using the larger fixed class of 256 is valid and keeps the always-zero comparator, which this memorizer cannot output after four draws. Its uniform bound is 1 at `n = 4`.
- *What is the lesson not saying?* It does not say large classes cannot be learned, or that this theorem is the last word. It says this theorem charges for every rule the procedure could have produced, and that "I am only reporting one model" does not reduce the charge.

**By hand, every step.** First a version small enough to list completely: 3 feature values (call them 0, 1, 2), a training sample of `n = 2`.

1. There are `3² = 9` ordered samples: `(0,0), (0,1), (0,2), (1,0), (1,1), (1,2), (2,0), (2,1), (2,2)`. Each has probability `1/9`.
2. Samples with two different values: `(0,1), (0,2), (1,0), (1,2), (2,0), (2,1)`. Six of them. The learner saw 2 of the 3 values; 1 is unseen; true risk `1/3`.
3. Samples with a repeated value: `(0,0), (1,1), (2,2)`. Three of them. The learner saw 1 value; 2 are unseen; true risk `2/3`.
4. Training risk: 0 in all nine cases.
5. Mean true risk: `(6 × 1/3 + 3 × 2/3)/9 = (2 + 2)/9 = 4/9`.
6. `P(true risk − training risk > 1/2)`: the gap is `2/3 > 1/2` in the three repeat cases and `1/3` otherwise. Probability `3/9 = 1/3`.

Check the mean by a different route (the section's argument): each value is unseen when both draws miss it, probability `(2/3)² = 4/9`; the true risk is the average of the three "unseen" indicators, so its mean is `4/9`. It agrees.

Now the section's case: 8 values, `n = 4`.

1. Ordered samples: `8⁴ = 4096`.
2. Samples with four different values: `8 × 7 × 6 × 5 = 1680`. (8 choices for the first draw, 7 remaining for the second, and so on; lesson 019.) For these, 4 values are unseen: true risk `4/8 = 1/2`. The gap is exactly `1/2`, which is not greater than `1/2`.
3. All other samples have a repeat, so at most 3 different values were seen, at least 5 are unseen: true risk at least `5/8 > 1/2`.
4. Number of samples with a repeat: `4096 − 1680 = 2416`.
5. `P(gap > 1/2) = 2416/4096`. Divide top and bottom by 16: `151/256 ≈ 0.589844`.
6. The misapplied one-rule bound: `2 exp(−2 × 4 × (1/2)²) = 2 exp(−2) ≈ 0.270671`.
7. Compare: the actual probability `0.590` is larger than the "bound" `0.271`. A true upper bound cannot be exceeded, so the bound was not applicable.
8. The valid bound with `M = 256`: `2 × 256 × exp(−2) = 512 × 0.135335 ≈ 69.3`, capped to 1.

**In Python, line by line.**

<!-- run:074-08 -->
```python
from fractions import Fraction
from itertools import product

def memorizer(values, n, threshold):
    """All true labels are 0. The learner predicts 0 on seen feature values and 1 on unseen ones."""
    total = values ** n
    risk_sum = Fraction(0)
    bad = 0
    rows = []
    for sample in product(range(values), repeat=n):
        seen = set(sample)
        risk = Fraction(values - len(seen), values)      # fraction of feature values never seen
        risk_sum += risk
        bad += risk > threshold                          # training risk is 0, so the gap is the risk
        rows.append((sample, sorted(seen), risk))
    return rows, risk_sum / total, Fraction(bad, total)

rows, mean_risk, p_bad = memorizer(values=3, n=2, threshold=Fraction(1, 2))
print("3 feature values, n = 2: every possible sample")
for sample, seen, risk in rows:
    print(f"  sample {sample}  seen {seen}  training risk 0  true risk {risk}")
print("  mean true risk:", mean_risk, "  P(true risk - training risk > 1/2):", p_bad)

rows, mean_risk, p_bad = memorizer(values=8, n=4, threshold=Fraction(1, 2))
print("8 feature values, n = 4:", len(rows), "samples")
print("  mean true risk:", mean_risk, "=", f"{float(mean_risk):.6f}")
print("  P(true risk - training risk > 1/2):", p_bad, "=", f"{float(p_bad):.6f}")
print("  distinct-value samples: 8*7*6*5 =", 8 * 7 * 6 * 5, " of", 8 ** 4)
```
<!-- out:074-08 -->
```text
3 feature values, n = 2: every possible sample
  sample (0, 0)  seen [0]  training risk 0  true risk 2/3
  sample (0, 1)  seen [0, 1]  training risk 0  true risk 1/3
  sample (0, 2)  seen [0, 2]  training risk 0  true risk 1/3
  sample (1, 0)  seen [0, 1]  training risk 0  true risk 1/3
  sample (1, 1)  seen [1]  training risk 0  true risk 2/3
  sample (1, 2)  seen [1, 2]  training risk 0  true risk 1/3
  sample (2, 0)  seen [0, 2]  training risk 0  true risk 1/3
  sample (2, 1)  seen [1, 2]  training risk 0  true risk 1/3
  sample (2, 2)  seen [2]  training risk 0  true risk 2/3
  mean true risk: 4/9   P(true risk - training risk > 1/2): 1/3
8 feature values, n = 4: 4096 samples
  mean true risk: 2401/4096 = 0.586182
  P(true risk - training risk > 1/2): 151/256 = 0.589844
  distinct-value samples: 8*7*6*5 = 1680  of 4096
```

Line by line:

- `memorizer(values, n, threshold)` enumerates every ordered training sample with `product(range(values), repeat=n)`.
- `seen = set(sample)` is the set of different feature values in the sample; a **set** keeps each value once.
- `risk = Fraction(values - len(seen), values)` is the fraction of values not seen: the learner's true risk.
- `bad += risk > threshold` adds 1 when the comparison is true (Python counts `True` as 1).
- The function returns the rows (for printing), the mean risk and the probability of the bad event.

The first block prints all nine samples of the small case, with true risks `1/3` and `2/3` as listed by hand, mean `4/9` and probability `1/3`. The second block gives the section's numbers: mean true risk `2401/4096 ≈ 0.586`, probability `151/256 ≈ 0.590`, and the count `1680` of distinct-value samples.

**Picture.**

![Three lines against training sample size from 1 to 7: the actual probability that the memorizer's true risk exceeds its training risk by more than one half, the misapplied one-rule bound below it for sizes 2 to 6, and the valid whole-class bound at one](../../figures/074_memorizer.png)

Look at the solid line with circles (the actual probability, by exact enumeration) and the dashed line with crosses (the one-rule Hoeffding formula). For `n` from 2 to 6 the solid line is above the dashed one, and the double-headed arrows mark the violation. A valid upper bound must lie on or above the actual probability, so the dashed line is not a bound for this learner. The dotted line with squares at height 1 is the valid bound for the whole class of 256 rules: always above the actual probability, and uninformative. The horizontal axis is the training sample size; the vertical axis is the probability of a gap larger than 1/2. Conclude: counting only the reported rule gives a number that is false; counting the whole class gives a number that is true and useless; a better theory would be needed to say something both true and useful here.

**Common mistake.** "I trained many models, picked one, and I report only that one, so `M = 1`." The step-by-step part of the section "Python: expose the invalid adaptive singleton" runs the table behind the picture: at `n = 4` the actual failure probability is `0.589844` and the `M = 1` formula says `0.270671`. How to notice: ask whether the rule could have been written down before the sample was drawn. If the answer is no, the class is everything the procedure could have returned. The repair has two forms: use a class that was fixed in advance and pay for its size, or evaluate the selected rule on fresh data (next section).

**Why a researcher cares.** A neural network trained to zero training error on its training set is in the memorizer's position: its training error says almost nothing by itself, because the training procedure could have fitted many other labelings too. Zhang, Bengio, Hardt, Recht and Vinyals (Sources, item 3) showed this for real image classifiers, which "easily fit a random labeling of the training data". The honest class for such a network is enormous, and the bound of this lesson, applied to it, is vacuous (computed in "Thinking like a researcher"). In practice this is why no result is reported on training data, and why the main tutorial's [Chapter 42, section 42.4](../../../tutorial/42_evaluation.md) treats any path by which test information reaches training or selection as contamination of the claim.

## Independent held-out evaluation has a different conditional proof

Let T be a finite-valued training record, A(T) a specified selected rule with losses in [0,B], and V an independent iid holdout sample of m≥1 observations from the same P. No holdout labels are used in A. Condition on any training outcome t with positive probability. The selected rule A(t) is then fixed, and independence makes the conditional holdout law still P^m. For ε>0 and B>0 the one-rule bound gives

```text
P(|R̂_V(A(t))−R(A(t))|>ε | T=t)
 ≤ min(1,2exp(−2mε²/B²)).
```

Multiply by P(T=t) and sum the finite conditional probabilities. Their weights total one, so the **same** bound holds without conditioning for A(T). This evaluates the selected rule's risk; it does not by itself compare it with the best rule in an arbitrary training search class.

Selecting another winner using holdout labels changes the role of V. A finite candidate list fixed conditional on T can receive a corresponding conditional union bound before holdout selection. An unrestricted search or repeated tuning with those labels needs a different argument or a fresh independent evaluation split. Duplicating evaluation rows or changing the deployment law also violates premises rather than improving confidence by increasing a row count.

### Step by step: independent held-out evaluation has a different conditional proof

The previous section showed that a rule built from a sample cannot be judged on that sample with a one-rule bound. This section gives the standard repair: judge it on other observations, kept apart. The proof is short, and it is a different proof from the uniform one; it needs no factor `M`.

**Say it aloud.** `P(|R̂_V(A(t)) − R(A(t))| > ε | T = t) ≤ min(1, 2 exp(−2mε²/B²))`: "the probability that the holdout risk of the rule A of t differs from its true risk by more than epsilon, given that the training record T equals t, is at most the smaller of one and two e to the minus two m epsilon squared over B squared." Here `T` is the training data, `A(T)` is the rule the training procedure returns ("A" for algorithm), `V` is the **holdout sample** of `m` observations (also called a validation or test set, depending on its use), and the vertical bar reads "given" (conditional probability, lesson 052).

**How to think about it.**

- *What is the idea?* Once the training data are fixed, the rule `A(t)` is a fixed rule. If the holdout observations are independent of the training data, they are fresh iid draws as far as that rule is concerned. So the one-rule Hoeffding bound applies to it, with `m` in place of `n`.
- *Where is independence used?* In "the conditional holdout law is still `P^m`": knowing the training data tells you nothing about the holdout draws. Copying a training draw into the holdout generally breaks this independence. Independent draws can have the same observed value: for single draws `T` and `V`, `P(T = (1,0), V = (1,0)) = (3/16)² = 9/256`, and conditioning gives `(9/256)/(3/16) = 3/16`, the unchanged marginal probability of `V = (1,0)`. Equality of values alone is not evidence of dependence. If the holdout influences selection, the stated independence premise no longer justifies this proof.
- *Why does the bound hold without the "given"?* The bound is the same number for every training outcome `t`. An average of numbers that are all at most `c` is at most `c`.
- *What does it give you?* An honest estimate of the selected rule's own true risk, with one-rule error `B √(ln(2/δ)/(2m))` at confidence `1 − δ` (for zero-one loss, `B = 1`, this is `√(ln(2/δ)/(2m))`).
- *What does it not give you?* Any statement that the selected rule is close to the best. The holdout measures the rule you have; it does not compare it with rules you do not have.
- *What breaks it?* Using the holdout to choose. If you evaluate 200 rules on the holdout and report the best score, the holdout has become a training set for that choice, and the one-rule bound no longer covers the reported number. A list of `K` candidates fixed before looking at the holdout can be covered by a union bound with `M = K`.

**By hand, every step.** The proof, one operation per step. What is to be shown: `P(|R̂_V(A(T)) − R(A(T))| > ε) ≤ 2 exp(−2mε²/B²)`. What may be assumed: `V` is `m` iid draws from `P`, independent of `T`; `T` takes finitely many values; losses lie in `[0, B]`.

1. Fix one possible training outcome `t` with `P(T = t) > 0`.
2. Given `T = t`, the rule `A(t)` is one fixed rule. (It is a function of `t`, and `t` is fixed.)
3. Given `T = t`, the holdout `V` is still `m` iid draws from `P`. (Independence of `V` and `T`: conditioning on `T` does not change the law of `V`.)
4. Apply one-rule Hoeffding to the fixed rule `A(t)` and the sample `V`: `P(|R̂_V(A(t)) − R(A(t))| > ε | T = t) ≤ 2 exp(−2mε²/B²)`. Call the right side `c`.
5. Law of total probability (lesson 052): `P(event) = Σ_t P(T = t) × P(event | T = t)`.
6. Each conditional probability is at most `c`: `P(event) ≤ Σ_t P(T = t) × c = c × Σ_t P(T = t)`.
7. The probabilities of all training outcomes add to 1: `P(event) ≤ c`.

With numbers: a holdout of `m = 1000`, losses in `[0, 1]`, `δ = 0.05`. The one-rule radius is `√(ln(2/δ)/(2m)) = √(ln 40/2000)`. `ln 40 ≈ 3.688879`. `3.688879/2000 = 0.0018444395` (keep the digits). `√0.0018444395 ≈ 0.042947`. (Rounding to `0.001844` first would give `√0.001844 ≈ 0.042942`, wrong in the fifth place.) So with probability at least 0.95 the holdout error rate is within about 4.3 percentage points of the selected rule's true error rate, whatever procedure selected the rule, as long as the holdout was not involved. Check: with the unrounded radius, `2m × ε² = 2000 × ln(40)/2000 = ln 40`, so the bound is `2 exp(−ln 40) = 2/40 = 0.05`. (With the rounded `0.042947`, `2000 × 0.042947² ≈ 3.68889`, close to `ln 40 ≈ 3.68888` but not equal to it.)

**In Python, line by line.** A simulation in the threshold world, with NumPy. Each trial draws a training sample of 12, selects the ERM winner, and then draws an independent holdout of 50. The random-number generator has a fixed seed, so the output is the same on every run. A sample is drawn as a count table by `rng.multinomial`, and a rule's number of errors is the dot product of the count table with the rule's row of the loss table.

<!-- run:074-09 -->
```python
import numpy as np
from math import exp

rng = np.random.default_rng(0)
# Threshold world. Outcome index 2*(x-1) + y for x in 1..4, y in 0..1.
p = np.array([3, 1, 3, 1, 1, 3, 1, 3]) / 16.0          # clean label is 1 when x >= 3
xs = np.repeat(np.arange(1, 5), 2)
ys = np.tile(np.arange(2), 4)
thresholds = np.arange(1, 6)
loss = (np.where(xs[None, :] >= thresholds[:, None], 1, 0) != ys[None, :]).astype(int)   # shape (5 rules, 8 outcomes)
risk = loss @ p

trials, n_train, m_hold, eps = 20000, 12, 50, 0.15
train_counts = rng.multinomial(n_train, p, size=trials)            # shape (trials, 8)
hold_counts = rng.multinomial(m_hold, p, size=trials)
train_risk = train_counts @ loss.T / n_train                        # shape (trials, 5)
winner = train_risk.argmin(axis=1)                                  # first minimum: the tie rule
rows = np.arange(trials)
true_of_winner = risk[winner]
train_of_winner = train_risk[rows, winner]
hold_errors = (hold_counts @ loss.T)[rows, winner]
hold_of_winner = hold_errors / m_hold
risk_eighths = (8 * true_of_winner).astype(int)  # exact integers: risks are multiples of 1/8
# For m_hold = 50 and eps = 3/20: |k/50 - r8/8| > 3/20 iff |8*k - 50*r8| > 60.
strict_miss = np.abs(8 * hold_errors - m_hold * risk_eighths) > 60

print("true risks:", risk)
print("mean true risk of the selected rule    :", f"{true_of_winner.mean():.4f}")
print("mean training risk of the selected rule:", f"{train_of_winner.mean():.4f}", " (same 12 observations that selected it)")
print("mean holdout risk of the selected rule :", f"{hold_of_winner.mean():.4f}", " (50 fresh observations)")
print("P(|holdout - true| > 0.15), simulated  :", f"{strict_miss.mean():.4f}")
print("one-rule Hoeffding bound, m = 50       :", f"{2 * exp(-2 * m_hold * eps ** 2):.4f}")
```
<!-- out:074-09 -->
```text
true risks: [0.5   0.375 0.25  0.375 0.5  ]
mean true risk of the selected rule    : 0.3176
mean training risk of the selected rule: 0.2183  (same 12 observations that selected it)
mean holdout risk of the selected rule : 0.3180  (50 fresh observations)
P(|holdout - true| > 0.15), simulated  : 0.0162
one-rule Hoeffding bound, m = 50       : 0.2108

```

Line by line:

- `rng = np.random.default_rng(0)` creates NumPy's random generator with seed 0.
- `p` holds the 8 outcome probabilities, in the order `(1,0), (1,1), (2,0), (2,1), (3,0), (3,1), (4,0), (4,1)`.
- `xs` and `ys` are the feature and the label of each of the 8 outcomes. `np.arange(1, 5)` is the array `[1 2 3 4]`; `np.repeat(..., 2)` repeats each entry twice in place, giving `xs = [1 1 2 2 3 3 4 4]`. `np.arange(2)` is `[0 1]`; `np.tile(..., 4)` lays four copies end to end, giving `ys = [0 1 0 1 0 1 0 1]`. Read down the two arrays together and you get the eight outcomes `(1,0), (1,1), …, (4,1)` in the order of `p`.
- `xs[None, :] >= thresholds[:, None]` compares every threshold with every `x` at once. Indexing with `None` adds an axis of length 1: `xs[None, :]` has shape `(1, 8)` (one row) and `thresholds[:, None]` has shape `(5, 1)` (one column). **Broadcasting** (lesson 030, "Broadcasting describes repeated use without a mathematical sum") stretches each axis of length 1 to match the other array, so the comparison is a table of shape `(5, 8)`: row `i`, column `j` holds `xs[j] >= thresholds[i]`. `np.where(condition, 1, 0)` puts 1 where the condition is true and 0 where it is false: the predictions of the five rules, one row each (the row for `θ = 3` is `[0 0 0 0 1 1 1 1]`). `!= ys[None, :]` compares each prediction with the label of its column (broadcast again), and `.astype(int)` turns `True`/`False` into the integers `1`/`0`: the loss table `loss`, one row per rule.
- `risk = loss @ p` is the five true risks. `@` is matrix multiplication (lesson 023): a `(5, 8)` table times a vector of 8 probabilities gives 5 numbers, each a row of losses weighted by the probabilities.
- `rng.multinomial(n_train, p, size=trials)` draws 20000 training count tables, shape `(20000, 8)`; the next line draws 20000 independent holdout count tables.
- `train_counts @ loss.T / n_train` has shape `(20000, 5)`: each rule's empirical risk on each training sample. `loss.T` is the transpose of `loss`, shape `(8, 5)`, so the product is `(20000, 8) @ (8, 5)`: for each sample and each rule, the sum over outcomes of count times loss, which is that rule's number of errors on that sample.
- `winner = train_risk.argmin(axis=1)` is the index of the smallest entry in each row; `argmin` returns the first index in a tie, which is the lesson's tie rule.
- `true_of_winner = risk[winner]` picks, for each trial, the true risk of the rule at index `winner`. `train_risk[rows, winner]` indexes a 2-D array with two integer arrays of the same length: entry `k` of the result is `train_risk[rows[k], winner[k]]`, the selected rule's training risk in trial `k` (`rows = np.arange(trials)` is `0, 1, …, 19999`). `hold_errors` selects the integer error count in the same way; dividing it by `m_hold` gives `hold_of_winner`.
- `risk_eighths` writes each true risk as an integer `r8` divided by 8. To test the strict event, multiply `|k/50 − r8/8| > 3/20` by `8 × 50`: `|8k − 50r8| > 60`. The code compares these integers. The cutoff 60 belongs to this example's holdout size 50 and tolerance `3/20`; changing either requires recomputing it. With 20 errors and true risk `1/4`, the exact gap is `20/50 − 1/4 = 3/20`, so it is excluded. Float subtraction gives `0.15000000000000002` and would wrongly include it. The integer test excludes all 82 such boundary trials and counts 324 strict misses out of 20000.

Read the output. The selected rule's true risk averages `0.3176` (the exact value from the enumeration in the ERM part was `0.317016`). Its training risk averages `0.2183`: too low by about 0.10, the optimism seen before. Its holdout risk averages `0.3180`: it matches the true risk. The holdout estimate of one trial is noisy (it comes from 50 observations), and it is not biased by the selection. The last two lines compare the simulated probability of a holdout miss larger than `0.15`, `0.0162`, with the one-rule Hoeffding bound for `m = 50`, `0.2108`: valid, with the usual looseness.

**Common mistake.** Selecting on the holdout and then reporting the holdout score of the selected rule. In the snippet below there are 200 fixed candidate rules, every one with true risk exactly 1/2, all scored on one holdout of 50, and the best score is reported. Here is a world that makes their error counts independent without giving them different holdouts. An observation has 200 independent fair bits `x_1, …, x_200` and a constant label `y = 0`. Fixed rule `h_i(x)` predicts bit `x_i`, so its zero-one loss is that bit. Each of the 50 holdout rows is a fresh draw of the whole bit vector. Each column sums 50 independent fair bits, and different columns use independent bits, giving 200 independent `Binomial(50, 1/2)` counts. The rules are deterministic functions of the observation; the randomness comes from drawing observations. The code draws the counts directly instead of storing the bit table.

<!-- run:074-14 -->
```python
import numpy as np
from math import exp, log, sqrt

rng = np.random.default_rng(0)
trials, m_hold, candidates = 2000, 50, 200
# Fixed rule i predicts bit i of an observation with 200 independent fair bits and label 0.
# Each count sums one column of the same 50-row holdout; independent columns give binomial counts.
errors = rng.binomial(m_hold, 0.5, size=(trials, candidates))
holdout_risk = errors / m_hold
best = holdout_risk.min(axis=1)                     # the score that gets reported

print("200 candidate rules, each with true risk 0.5, compared on one holdout of 50")
print("mean holdout risk of one fixed rule  :", f"{holdout_risk[:, 0].mean():.4f}")
print("mean holdout risk of the reported one:", f"{best.mean():.4f}")
eps = 0.15
print("P(reported risk is more than 0.15 below the truth):", f"{(0.5 - best > eps).mean():.4f}")
print("wrong bound (one rule)   2 exp(-2 m eps^2)        :", f"{2 * exp(-2 * m_hold * eps ** 2):.4f}")
print("valid bound (200 rules)  min(1, 400 exp(-2 m eps^2)):", f"{min(1.0, 2 * candidates * exp(-2 * m_hold * eps ** 2)):.4f}")
print("radius that covers all 200 at delta = 0.05:", f"{sqrt(log(2 * candidates / 0.05) / (2 * m_hold)):.4f}")
```
<!-- out:074-14 -->
```text
200 candidate rules, each with true risk 0.5, compared on one holdout of 50
mean holdout risk of one fixed rule  : 0.5018
mean holdout risk of the reported one: 0.3079
P(reported risk is more than 0.15 below the truth): 0.9585
wrong bound (one rule)   2 exp(-2 m eps^2)        : 0.2108
valid bound (200 rules)  min(1, 400 exp(-2 m eps^2)): 1.0000
radius that covers all 200 at delta = 0.05: 0.2998

```

One fixed rule averages `0.5018` on the holdout, as it should. The reported best-of-200 averages `0.3079`: a rule that is right half the time is reported as right 69 percent of the time. The reported number is more than `0.15` below the truth in 96 percent of the trials, while the misapplied one-rule bound says at most 21 percent. The valid bound for 200 candidates is 1 (vacuous), and the radius that does cover 200 candidates at `δ = 0.05` with 50 observations is `0.2998`: with so small a holdout, a best-of-200 score of `0.31` is within the noise of rules whose true risk is `0.5`. How to notice: count how many things were compared on the holdout before the reported number was chosen. Repair: declare the candidate list first and pay `ln(2K/δ)`, or keep a second holdout that is used once, for the final report only.

**Why a researcher cares.** This section is the theory behind the three-way split (training, validation, test) used throughout machine learning. The main tutorial states the roles in [Neural-network foundations 3, section 1](../../../tutorial/00_nn_foundations_3_generalization_and_generative_models.md): "Training determines weights; validation chooses a procedure or checkpoint; test estimates the frozen choice." In this repository, [code/lab_gpt/train_gpt.py](../../../code/lab_gpt/train_gpt.py) holds out the last 10 percent of the tokens (lines 51 to 54) and saves `best.pt` when the validation loss reaches a new minimum (lines 227 to 229). By this section, the validation loss of `best.pt` is a best-of-many number and is optimistic as an estimate for that checkpoint; an unbiased figure needs data that took no part in choosing the checkpoint. Two cautions keep the comparison honest: that script's loss is a cross-entropy, which is not bounded, and its validation windows come from one continuous text, so they are not independent draws. The theorem of this section does not apply to it as stated; the selection effect it describes does. Reused public benchmarks are the same problem at the scale of a research community: [Chapter 42, section 42.3](../../../tutorial/42_evaluation.md) treats a benchmark as a protocol for this reason.

## Python: exact count probabilities and ERM selection

This block uses Fraction for the complete finite law and exact event membership. ε=1/4 uses the ≤ uniform event from the proof, so failure means a strict greater-than discrepancy. Float exponentials only display the upper bound.

```python
from fractions import Fraction as F
from math import exp, factorial

p = (F(1,2), F(1,3), F(1,6))
risks = tuple(1-x for x in p)
n, epsilon = 4, F(1,4)
selected = [F(0), F(0), F(0)]
bad_uniform = F(0)
mean_risk = F(0)
for c1 in range(n+1):
    for c2 in range(n-c1+1):
        counts = (c1, c2, n-c1-c2)
        ways = factorial(n)
        for count in counts:
            ways //= factorial(count)
        weight = F(ways)
        for prob, count in zip(p, counts):
            weight *= prob**count
        empirical = tuple(1-F(count,n) for count in counts)
        winner = min(range(3), key=lambda i: (empirical[i], i))
        selected[winner] += weight
        mean_risk += weight*risks[winner]
        if max(abs(a-b) for a, b in zip(empirical, risks)) > epsilon:
            bad_uniform += weight
print("population risks", *(str(x) for x in risks))
print("winner probabilities", *(str(x) for x in selected))
print("total probability", sum(selected))
print("expected selected risk", mean_risk)
print("uniform failure probability", bad_uniform)
print("uniform Hoeffding bound", f"{min(1.0,6*exp(-2*n*float(epsilon**2))):.6f}")
```

Expected output:

```text
population risks 1/2 2/3 5/6
winner probabilities 11/16 13/54 31/432
total probability 1
expected selected risk 731/1296
uniform failure probability 7/18
uniform Hoeffding bound 1.000000
```

The exact failure probability is informative even though the general upper bound is one. Enumeration is possible because this whole law was specified; real learning usually does not have a known small population table to enumerate.

### Step by step: the program for exact count probabilities and ERM selection

The program above computes, for the three-outcome law and `n = 4`, the exact probability that each rule wins, the expected true risk of the winner, and the exact probability that the sample is not good. This part walks its lines, does one pass of its loop by hand, and then extends it to larger `n`, where the exact numbers can be set beside the bound.

**Say it aloud.** `winner = min(range(3), key=lambda i: (empirical[i], i))`: "winner gets the index, among zero, one and two, that minimizes the pair empirical risk, index": ERM with the first-rule tie-break. `if max(abs(a-b) for a, b in zip(empirical, risks)) > epsilon:`: "if the largest absolute difference between an empirical risk and the matching true risk is greater than epsilon": the sample is outside `G_ε`.

**How to think about it.** The program is a weighted sum over all possible samples, grouped by counts. For each count triple it needs three things: the triple's probability (`weight`), what the learner does on it (`winner`), and whether it is good. Every printed quantity is then a sum of weights over the triples with some property. Because the weights are `Fraction`s, the sums are exact, and the printed total `1` is a real check that no triple was missed or double-counted. Note the indices: Python counts from 0, so index 0 is the lesson's `h_1`.

Line by line through the section's program:

- `p = (F(1,2), F(1,3), F(1,6))` is the law. `risks = tuple(1-x for x in p)` is `(1/2, 2/3, 5/6)`.
- `selected = [F(0), F(0), F(0)]` will hold the probability that each rule wins. `bad_uniform` will hold `P(G_εᶜ)`. `mean_risk` will hold the expected true risk of the winner.
- `for c1 in range(n+1):` and `for c2 in range(n-c1+1):` run over every pair of counts; `counts = (c1, c2, n-c1-c2)` makes the third count whatever is left. That visits each of the 15 triples once.
- `ways = factorial(n)` followed by `ways //= factorial(count)` for each count computes `n!/(c₁! c₂! c₃!)`. `//=` is integer division in place.
- `weight = F(ways)` followed by `weight *= prob**count` for each outcome multiplies in `(1/2)^c₁ (1/3)^c₂ (1/6)^c₃`.
- `empirical = tuple(1-F(count,n) for count in counts)` is `1 − c_i/n` for each rule.
- `selected[winner] += weight` and `mean_risk += weight*risks[winner]` accumulate the two sums.
- The `if` adds `weight` to `bad_uniform` when the largest gap exceeds `ε`.
- The last `print` evaluates the bound `min(1, 6 exp(−2nε²))` with floats.

**By hand, every step.** One pass of the loop, `c1 = 1`, `c2 = 3`, so `counts = (1, 3, 0)`.

1. `ways = 4! = 24`. Divide by `1! = 1`: 24. Divide by `3! = 6`: 4. Divide by `0! = 1`: 4.
2. `weight = 4`. Times `(1/2)¹`: 2. Times `(1/3)³ = 1/27`: `2/27`. Times `(1/6)⁰ = 1`: `2/27`.
3. `empirical = (1 − 1/4, 1 − 3/4, 1 − 0) = (3/4, 1/4, 1)`.
4. `winner`: the pairs are `(3/4, 0)`, `(1/4, 1)`, `(1, 2)`; the smallest is `(1/4, 1)`; `winner = 1`, the lesson's `h_2`.
5. `selected[1]` grows by `2/27`. `mean_risk` grows by `2/27 × 2/3 = 4/81`.
6. Largest gap: `max(1/4, 5/12, 1/6) = 5/12 > 1/4`, so `bad_uniform` grows by `2/27`.

Check the printed bound by hand: `2M exp(−2nε²) = 6 exp(−2 × 4 × 1/16) = 6 exp(−0.5) ≈ 6 × 0.606531 ≈ 3.639`, capped to `1.000000`, as printed. Check one printed probability: `h_1` wins on the six triples marked with circles in the picture of the three-outcome part: `1/16 + 1/6 + 1/12 + 1/6 + 1/6 + 1/24`. With denominator 48: `3/48 + 8/48 + 4/48 + 8/48 + 8/48 + 2/48 = 33/48 = 11/16`. That is the first of the printed "winner probabilities".

**In Python, line by line.** The extension below runs the same sums for several sample sizes, with `ε = 1/8` so that the guarantee is "excess at most `α = 1/4`", the section's sample-complexity example. It prints the bound, the exact `P(G_εᶜ)` and the exact probability that the ERM winner's excess is more than `1/4`.

<!-- run:074-10 -->
```python
from fractions import Fraction
from math import exp, factorial

p = (Fraction(1, 2), Fraction(1, 3), Fraction(1, 6))
risks = tuple(1 - x for x in p)
alpha = Fraction(1, 4)             # wanted excess; eps = alpha / 2
eps = alpha / 2

def exact(n):
    """Exact P(not G_eps) and exact P(excess of ERM > alpha), by summing over all count triples."""
    not_good = 0                   # integer weights; probability = weight / 6**n
    excess_big = 0
    for c1 in range(n + 1):
        for c2 in range(n - c1 + 1):
            counts = (c1, c2, n - c1 - c2)
            weight = factorial(n) // (factorial(c1) * factorial(c2) * factorial(counts[2])) * 3 ** c1 * 2 ** c2
            empirical = tuple(1 - Fraction(c, n) for c in counts)
            winner = min(range(3), key=lambda i: (empirical[i], i))
            if max(abs(a - b) for a, b in zip(empirical, risks)) > eps:
                not_good += weight
            if risks[winner] - min(risks) > alpha:
                excess_big += weight
    return not_good / 6 ** n, excess_big / 6 ** n

print("three-outcome law, M = 3, alpha = 1/4, eps = 1/8")
print("    n   bound 6 exp(-n/32)   exact P(not G)   exact P(excess > 1/4)")
for n in (4, 16, 40, 80, 154, 300):
    not_good, excess_big = exact(n)
    bound = min(1.0, 6 * exp(-n / 32))
    print(f"{n:5d}   {bound:.6f}             {not_good:.6f}         {excess_big:.3e}")
```
<!-- out:074-10 -->
```text
three-outcome law, M = 3, alpha = 1/4, eps = 1/8
    n   bound 6 exp(-n/32)   exact P(not G)   exact P(excess > 1/4)
    4   1.000000             0.833333         7.176e-02
   16   1.000000             0.438150         1.357e-02
   40   1.000000             0.158638         8.575e-04
   80   0.492510             0.033005         1.095e-05
  154   0.048765             0.002557         6.455e-09
  300   0.000509             0.000018         3.209e-15
```

Line by line:

- `exact(n)` is the section's double loop. To stay fast for `n` in the hundreds it keeps each weight as a whole number: `(1/2)^c₁ (1/3)^c₂ (1/6)^c₃ = 3^c₁ 2^c₂ / 6^n`, so the numerator is `n!/(c₁!c₂!c₃!) × 3^c₁ × 2^c₂` and the common denominator is `6^n`.
- `if max(...) > eps:` adds the weight to `not_good`; `if risks[winner] - min(risks) > alpha:` adds it to `excess_big`. In this law the possible excesses are `0`, `1/6` and `1/3`, so "excess greater than 1/4" means the winner is `h_3`.
- The loop prints one row per `n`.

Read the row `n = 154`, the sufficient sample size computed by the section. The bound promises a failure probability of at most `0.048765`. The exact probability that the sample is not good is `0.002557`, about 19 times smaller. The exact probability that the excess is more than `1/4` is `6.455e-09`: about 7.6 million times smaller than the bound. Now read upward: at `n = 40` the bound is still vacuous (`1.000000`), and the exact probability of a large excess is already below one in a thousand. So in this world the learner's guarantee that the bound gives at `n = 154`, "the excess is at most `1/4` with probability at least 0.95", is in fact reached, with room to spare, at `n = 40`, and already at `n = 16` (`1.357e-02`, below `0.05`). Keep the two events apart: the bound at `n = 154` also promises `P(not G) ≤ 0.05`, and that promise is *not* yet kept at `n = 40` (`0.158638`); in the table it is first kept at `n = 80` (`0.033005`).

There are two separate sources of looseness, and the columns show both. Bound against exact `P(not G)` is the looseness of Hoeffding plus the union bound. Exact `P(not G)` against exact `P(excess > 1/4)` is the looseness of the containment: most samples outside the good event still pick a good rule.

**Common mistake.** Comparing with `>=` where the event is defined with `>`, or the reverse. The section says: "ε=1/4 uses the ≤ uniform event from the proof, so failure means a strict greater-than discrepancy." In the table of the three-outcome part, the triples `(3, 1, 0)` and `(1, 2, 1)` have a largest gap of exactly `1/4`. With the correct `>`, they are in `G`, and `P(not G) = 7/18 ≈ 0.389`. With `>=` they would be counted as failures, and the result would be `7/18 + 1/6 + 1/9 = 12/18 = 2/3 ≈ 0.667`: a different number from a one-character change. With floats in place of `Fraction`s the comparison at the boundary could go either way through rounding. How to notice: any event defined by a threshold deserves a test case that sits exactly on the threshold. Repair: exact arithmetic for boundary cases, and the same inequality in the code as in the definition.

**Why a researcher cares.** The gap between the bound and the truth here is not a flaw of the example; it is typical. A worst-case bound must hold for every law `P` and every class of the same size, and a particular problem is rarely the worst case. Two readings of such a bound are both wrong: "the bound says we need 154 observations, so with 100 our result is invalid" (the bound is sufficient, not necessary) and "the bound is loose, so it tells us nothing" (it is a true statement that needs no knowledge of `P`, which the exact computation required). The research question that follows, and that occupies much of modern learning theory, is which additional knowledge about the problem or the algorithm closes the gap.

## Python: sufficient counts and a sample event

```python
from fractions import Fraction as F
from math import ceil, exp, log

b, m, alpha, delta = 1.0, 3, F(1,4), F(1,20)
needed = ceil(2*b*b*log(2*m/float(delta))/float(alpha**2))
print("sufficient sample size", needed)
print("excess tail upper bound", f"{2*m*exp(-needed*float(alpha**2)/(2*b*b)):.6f}")
risks = (F(1,2), F(2,3), F(5,6))
for counts in ((1,3,0), (2,2,0)):
    empirical = tuple(1-F(c,4) for c in counts)
    winner = min(range(3), key=lambda i: (empirical[i], i))
    error = max(abs(a-b) for a, b in zip(empirical, risks))
    excess = risks[winner]-min(risks)
    print("counts", counts, "winner", winner+1, "excess", excess)
    print("uniform error", error, "within quarter", error <= F(1,4))
print("zero range: every risk and excess is zero")
print("one hypothesis: class-relative excess is zero")
```

Expected output:

```text
sufficient sample size 154
excess tail upper bound 0.048765
counts (1, 3, 0) winner 2 excess 1/6
uniform error 5/12 within quarter False
counts (2, 2, 0) winner 1 excess 0
uniform error 1/6 within quarter True
zero range: every risk and excess is zero
one hypothesis: class-relative excess is zero
```

The last two lines state proved edge cases, not sampled numerical discoveries. Exact sample risks are rational; the displayed exponential and ceiling calculation use ordinary floating-point logs. The hand sample-size expression is comfortably away from an integer boundary. A near-boundary ceiling for a general contract needs an appropriately controlled log evaluation or explicit verification.

### Step by step: the program for sufficient counts and a sample event

The program above does two things: it evaluates the sample-size formula for the section's example, and it checks two particular count triples against the good event.

**Say it aloud.** `needed = ceil(2*b*b*log(2*m/float(delta))/float(alpha**2))`: "needed gets the ceiling of two b squared times the natural log of two m over delta, divided by alpha squared." `ceil` is "ceiling": the smallest whole number at or above its argument. In Python's `math` module `log` with one argument is the natural logarithm.

**How to think about it.** Two kinds of number appear, and the program keeps them apart on purpose. The sample-size calculation uses floats, because a logarithm is not a fraction. The event checks use `Fraction`, because "is the largest gap at most 1/4?" is a question with an exact answer, and one of the two triples sits exactly at a tie. The section's closing paragraph adds a caution about the float part: a ceiling is sensitive when its argument is close to a whole number. Here `153.1997` is far from one, so the float error (about `10⁻¹⁴`) cannot change the result.

**By hand, every step.**

1. `2*b*b = 2`. `alpha**2 = 1/16`. So the factor in front is `2/(1/16) = 32`.
2. `2*m/delta = 6/(1/20) = 120`.
3. `ln 120`: `120 = 2³ × 3 × 5`, so `ln 120 = 3 ln 2 + ln 3 + ln 5 ≈ 3(0.6931472) + 1.0986123 + 1.6094379 = 2.0794416 + 1.0986123 + 1.6094379 = 4.7874918 ≈ 4.787492`. (Seven places are carried so that the six-place answer is right: with six-place logarithms, `3 × 0.693147 = 2.079441` and the sum is `4.787491`.)
4. `32 × 4.787492 = 153.199744` (the program, with unrounded logarithms, has `153.199736`).
5. Ceiling: `154`.
6. The bound at 154: exponent `−154 × (1/16)/2 = −154/32 = −4.8125`. `exp(−4.8125) ≈ 0.0081275`. Times `2m = 6`: `6 × 0.0081275 = 0.048765`. At most `0.05`.

The two samples. For counts `(2, 2, 0)`: empirical risks `(1 − 2/4, 1 − 2/4, 1 − 0) = (1/2, 1/2, 1)`. Gaps to `(1/2, 2/3, 5/6)`: `0`, `1/6`, `1/6`. Largest gap `1/6 ≤ 1/4`: in `G`. The winner is the first of the tie, `h_1`, with excess `0`. For counts `(1, 3, 0)`: done by hand in the three-outcome part: winner `h_2`, excess `1/6`, largest gap `5/12`, not in `G`.

**In Python, line by line.** The snippet below wraps the formula in a function that handles the edge cases of the subsection "Edge cases and limits" explicitly, shows the scaling asked about in exercise 16, and runs one wrong rounding.

<!-- run:074-11 -->
```python
from math import ceil, exp, log

def sufficient_n(B, M, alpha, delta):
    """A sample size that suffices for P(excess > alpha) <= delta, with the lesson's edge cases."""
    if not (0 < delta < 1):
        raise ValueError("delta must be strictly between 0 and 1")
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    if B == 0:
        return 1, "B = 0: every loss is zero, any n >= 1 works"
    if M == 1:
        return 1, "M = 1: one rule, excess is zero for every sample"
    if alpha >= B:
        return 1, "alpha >= B: excess is at most B for every rule"
    return max(1, ceil((2 * B * B / alpha ** 2) * log(2 * M / delta))), "formula"

for args in ((1.0, 3, 0.25, 0.05), (2.0, 3, 0.25, 0.05), (1.0, 3, 0.125, 0.05), (1.0, 30, 0.25, 0.05),
             (1.0, 3, 0.25, 0.005), (0.0, 3, 0.25, 0.05), (1.0, 1, 0.25, 0.05), (1.0, 3, 1.5, 0.05)):
    n, why = sufficient_n(*args)
    print(f"B = {args[0]}, M = {args[1]}, alpha = {args[2]}, delta = {args[3]}: n = {n}  ({why})")
try:
    sufficient_n(1.0, 3, 0.25, 0.0)
except ValueError as e:
    print("delta = 0:", type(e).__name__, "-", e)

value = 32 * log(120)
for name, n in (("ceil", ceil(value)), ("round", round(value))):
    bound = 6 * exp(-n / 32)
    print(f"{name:<5} of {value:.6f} -> n = {n}: bound {bound:.6f}  at most 0.05: {bound <= 0.05}")
```
<!-- out:074-11 -->
```text
B = 1.0, M = 3, alpha = 0.25, delta = 0.05: n = 154  (formula)
B = 2.0, M = 3, alpha = 0.25, delta = 0.05: n = 613  (formula)
B = 1.0, M = 3, alpha = 0.125, delta = 0.05: n = 613  (formula)
B = 1.0, M = 30, alpha = 0.25, delta = 0.05: n = 227  (formula)
B = 1.0, M = 3, alpha = 0.25, delta = 0.005: n = 227  (formula)
B = 0.0, M = 3, alpha = 0.25, delta = 0.05: n = 1  (B = 0: every loss is zero, any n >= 1 works)
B = 1.0, M = 1, alpha = 0.25, delta = 0.05: n = 1  (M = 1: one rule, excess is zero for every sample)
B = 1.0, M = 3, alpha = 1.5, delta = 0.05: n = 1  (alpha >= B: excess is at most B for every rule)
delta = 0: ValueError - delta must be strictly between 0 and 1
ceil  of 153.199736 -> n = 154: bound 0.048765  at most 0.05: True
round of 153.199736 -> n = 153: bound 0.050313  at most 0.05: False
```

Line by line:

- `sufficient_n(B, M, alpha, delta)` returns a pair: a sample size and the reason.
- `if not (0 < delta < 1): raise ValueError(...)` rejects a failure budget outside the open interval; `raise` stops the function with an error. The same for `alpha <= 0`.
- The three `if` lines return `n = 1` with an explanation in the trivially true cases `B = 0`, `M = 1`, `alpha >= B`.
- The last `return` is the formula, with `max(1, ...)` so that `n` is at least 1.
- `sufficient_n(*args)` calls the function with the four values of the tuple `args` as its four arguments.
- The final loop compares `ceil` with `round` on `153.199736`.

Read the first five lines of output against the first one, `n = 154`. Doubling `B` gives 613, four times as many (613 and not 616 because the ceiling is taken after multiplying: `4 × 153.2 = 612.8`). Halving `α` gives 613 too. Multiplying `M` by ten gives 227, and dividing `δ` by ten gives the same 227: both add `ln 10` inside the logarithm, `32 × ln 10 ≈ 73.7`, and `153.2 + 73.7 = 226.9`. Squared dependence on `B` and `α`; logarithmic dependence on `M` and `δ`. The next three lines are the trivial cases, and `δ = 0` raises the error.

**Common mistake.** Rounding to the nearest whole number where the mathematics needs the ceiling. The last two lines of the output: `ceil` gives `n = 154` with bound `0.048765`, within the budget `0.05`. `round` gives `n = 153`, with bound `0.050313`: above the budget. The inequality `n ≥ 153.199…` is not satisfied by 153. How to notice: substitute the chosen `n` back into the bound. Repair: `ceil`, and for an argument within rounding error of a whole number, the next whole number up.

**Why a researcher cares.** Sample-size calculations of this form are written into experimental plans before data are collected: how many test examples are needed to distinguish two systems, how many human ratings to bound an error rate. The plan is only as good as the function that computes it, and the function has exactly the failure modes shown here: wrong logarithm, wrong rounding, unhandled boundary inputs. The habit to take from this section is the substitution check: after solving a bound for `n`, put `n` back into the bound and print the result beside the budget.

## Python: expose the invalid adaptive singleton

```python
from fractions import Fraction as F
from itertools import product
from math import exp

count, n = 8, 4
total, bad = count**n, 0
risk_sum = F(0)
for sample in product(range(count), repeat=n):
    seen = set(sample)
    # Learner predicts 0 on seen values, 1 on unseen values; all true labels 0.
    risk = F(count-len(seen), count)
    risk_sum += risk
    bad += risk > F(1,2)
print("empirical risk for every sample", 0)
print("expected selected risk", risk_sum/total)
print("actual deviation failure", F(bad,total))
wrong = 2*exp(-2*n*(.5**2))
print("inapplicable singleton bound", f"{wrong:.6f}")
print("actual exceeds wrong bound", float(F(bad,total)) > wrong)
print("actual fixed class size", 2**count)
print("valid full-class bound", f"{min(1.0,2*(2**count)*exp(-2*n*(.5**2))):.6f}")
```

Expected output:

```text
empirical risk for every sample 0
expected selected risk 2401/4096
actual deviation failure 151/256
inapplicable singleton bound 0.270671
actual exceeds wrong bound True
actual fixed class size 256
valid full-class bound 1.000000
```

There is no Monte Carlo uncertainty in this finite enumeration. The counterexample refutes the **incorrect application** to a sample-chosen singleton. It does not contradict the fixed-class theorem or prove that every learner in a large class must fail.

### Step by step: the program that exposes the invalid adaptive singleton

The program above enumerates every training sample of the memorizing learner and compares its actual failure probability with two formulas.

**Say it aloud.** `for sample in product(range(count), repeat=n):`: "for each sample in the product of the range of count with itself n times": every ordered list of `n` feature values. `seen = set(sample)`: "seen gets the set of values in the sample." `risk = F(count-len(seen), count)`: "risk gets the fraction: count minus the number of seen values, over count." `bad += risk > F(1,2)`: "add one to bad when the risk is greater than one half."

**How to think about it.** What does the program not contain? A learner object, a training loop or a loss computation. They are not needed: for this learner the true risk is a function of the set of seen values alone, so the program computes it directly from the sample. What is being compared? Three numbers that all claim to describe the same event, "the true risk exceeds the training risk by more than 1/2": its actual probability; the one-rule formula with `M = 1`; the whole-class formula with `M = 256`. Only the first is a fact about this learner. The second would be a valid bound for a rule fixed in advance. The third is a valid bound for this learner. The section's comment on the output is exact: "The counterexample refutes the incorrect application to a sample-chosen singleton. It does not contradict the fixed-class theorem."

Line by line through the section's program:

- `count, n = 8, 4`: eight feature values, four training observations.
- `total, bad = count**n, 0`: `8⁴ = 4096` samples; a counter starting at 0.
- `risk_sum = F(0)` will add up the true risks, to print their mean.
- The loop body computes `seen`, `risk`, and updates the two totals.
- `print("empirical risk for every sample", 0)` prints the constant 0: the learner is right on every training point by construction.
- `wrong = 2*exp(-2*n*(.5**2))` is the one-rule formula; `min(1.0, 2*(2**count)*exp(...))` is the whole-class bound.

**By hand, every step.** Three samples traced through the loop body.

1. `sample = (3, 3, 3, 3)`: `seen = {3}`, one value. `risk = (8 − 1)/8 = 7/8`. `7/8 > 1/2`, so `bad` grows by 1.
2. `sample = (0, 1, 2, 3)`: `seen = {0, 1, 2, 3}`, four values. `risk = (8 − 4)/8 = 1/2`. `1/2 > 1/2` is false; `bad` does not change.
3. `sample = (0, 1, 2, 2)`: `seen = {0, 1, 2}`, three values. `risk = 5/8 > 1/2`; `bad` grows by 1.

The totals were computed by hand in the earlier part: `bad = 4096 − 1680 = 2416`, and `2416/4096 = 151/256`. The mean risk by the section's argument: each value is missed by all four draws with probability `(7/8)⁴ = 2401/4096`, and the true risk is the average of the eight "missed" indicators, so its mean is `2401/4096 ≈ 0.586182`. Check `7⁴`: `7² = 49`, `49² = 2401`. Check `8⁴`: `8² = 64`, `64² = 4096`.

**In Python, line by line.** The extension runs the same enumeration for training sizes 1 to 7 and prints the three numbers side by side.

<!-- run:074-12 -->
```python
from fractions import Fraction
from itertools import product
from math import exp

values = 8
eps = Fraction(1, 2)
print("memorizer on 8 feature values; event: true risk - training risk > 1/2")
print(" n   actual probability   wrong bound, M = 1   valid bound, M = 256")
for n in range(1, 8):
    bad = 0
    for sample in product(range(values), repeat=n):
        risk = Fraction(values - len(set(sample)), values)
        bad += risk > eps
    actual = Fraction(bad, values ** n)
    wrong = min(1.0, 2 * exp(-2 * n * float(eps) ** 2))
    valid = min(1.0, 2 * 2 ** values * exp(-2 * n * float(eps) ** 2))
    flag = "  <- actual exceeds the wrong bound" if float(actual) > wrong else ""
    print(f"{n:2d}   {float(actual):.6f}             {wrong:.6f}             {valid:.6f}{flag}")
```
<!-- out:074-12 -->
```text
memorizer on 8 feature values; event: true risk - training risk > 1/2
 n   actual probability   wrong bound, M = 1   valid bound, M = 256
 1   1.000000             1.000000             1.000000
 2   1.000000             0.735759             1.000000  <- actual exceeds the wrong bound
 3   1.000000             0.446260             1.000000  <- actual exceeds the wrong bound
 4   0.589844             0.270671             1.000000  <- actual exceeds the wrong bound
 5   0.282227             0.164170             1.000000  <- actual exceeds the wrong bound
 6   0.122009             0.099574             1.000000  <- actual exceeds the wrong bound
 7   0.049911             0.060395             1.000000
```

Line by line:

- `for n in range(1, 8):` tries seven training sizes.
- The inner loop is the section's loop with only the counter kept.
- `wrong` is the `M = 1` formula capped at 1; `valid` is the `M = 2⁸` bound capped at 1.
- `flag` is a marker added to the printed row when the actual probability is larger than the `M = 1` formula.

Read the table. For `n = 1, 2, 3` the actual probability is exactly 1: with three or fewer draws, at least five of the eight values are unseen, so the true risk is at least `5/8`. For `n` from 2 to 6 the actual probability is above the `M = 1` formula, the marked rows; the row `n = 4` is the section's `0.589844` against `0.270671`. At `n = 7` the formula happens to be above the actual value; that does not make it valid, since a bound must hold for every `n` and it fails for five of the seven. The `M = 256` column is `1.000000` in every row: valid and vacuous. (The enumeration for `n = 7` visits `8⁷ = 2,097,152` samples and takes about a second.)

**Common mistake.** Concluding from this program that "Hoeffding's inequality is wrong" or that "large classes cannot generalize". Neither follows. The inequality has a hypothesis, a rule fixed before sampling, and the memorizer violates it; the output shows what a violated hypothesis looks like in numbers. And the class of 256 rules contains the always-zero rule, whose true risk is 0, and a different learner that searched the same class with a preference for simple rules could find it from the same four observations. The failure belongs to this learner and this theorem's way of counting, as the section's last sentence says: it does not "prove that every learner in a large class must fail."

**Why a researcher cares.** The table is a small model of the situation in deep learning. The network's training error is zero or near it; the class of functions the training procedure can reach is astronomically large; the bound of this lesson for that class is vacuous; and yet, unlike the memorizer, trained networks often do generalize. Explaining that difference is an open research problem, and the next section, "Thinking like a researcher", states what the bound of this lesson does and does not say about it.

## Translation practice

Translate “the model generalizes” into a specified loss, law, class, sampling assumptions, accuracy, and failure budget. Translate “95-percent confidence” into a probability over the event across samples. Translate “we selected one rule” into whether the rule or only its containing class was fixed before the evaluation sample. Translate “the optimizer found ERM” into an exact empirical minimum or a justified optimization slack.

Repair “we need independence between all candidate errors”: Hoeffding needs independence across observations for each fixed rule; the union bound needs none between candidate failure events. Repair “the class has size one because one model was reported”: the selection process determines the class covered. Repair “within the uniform bound means the winner is optimal”: it gives an excess tolerance, not necessarily zero. Repair “a fresh holdout proves near-optimality”: its one-rule theorem estimates the selected rule's own risk, and comparison requires additional information.

## Exercises

1. Specify the observation law, hypothesis class, loss table, sampling assumptions, and tie rule needed for the finite ERM theorem. Distinguish R(h), R̂_S(h), and R(ĥ(S)) as deterministic or random quantities before sampling.
2. Reconstruct the fixed-rule exponential Markov proof and optimize its parameter. Why does the finite-valued loss premise matter to the cited Hoeffding lemma?
3. Prove the uniform bound using the exact complement of G_ε. Explain why dependence of two rules' losses does not require a correction beyond the union bound.
4. Write the three-inequality ERM chain and justify every step. Why may the first event bound be applied to a sample-dependent ĥ?
5. Extend the chain to an empirical slack η. What additional evidence must a numerical optimization algorithm supply before claiming that conclusion?
6. Solve for ε_n and the sufficient integer n for excess α. At B=1,M=3,α=1/4,δ=1/20, evaluate the count and check the displayed tail bound.
7. Handle B=0, M=1, ε≥B, α≥B, n=0, and δ=0 separately. Which are trivial guarantees, and which are excluded formula inputs?
8. Derive the exact three-outcome population and empirical risks. For counts (1,3,0), identify winner, excess, and all discrepancies. Is uniform success necessary for this winner's excess to be below 2ε at ε=1/4?
9. For counts (2,2,0), explain the ERM tie and its population risks. Would choosing the second minimizer invalidate the theorem? What changes in the realized outcome?
10. Derive the multinomial count probability and verify one n=4 count probability, for (1,3,0). Explain why exact count enumeration needs no simulation seed.
11. Show the selected excess-failure event is included in uniform failure but need not equal it. Use a specific sample from the hand law.
12. Derive the eight-input adaptive-singleton counterexample's exact failure probability and mean risk. Compare the wrong one-rule bound with the valid whole-class bound.
13. State and prove the independent holdout guarantee by finite conditioning. Why does it evaluate own risk rather than automatically proving near-optimality over the training class?
14. A finite candidate list is formed using training data before an independent holdout. Explain the conditional uniform argument. What changes if holdout labels are used to expand that list without a fixed bound?
15. Explain why a fixed-n theorem does not authorize optional stopping, duplicated examples, or distribution shift. Give the failed premise in each case.
16. For M fixed and 0<α<B, describe the effect of doubling B, halving α, multiplying M by ten, and reducing δ by ten on the sufficient expression. Distinguish squared dependence from logarithmic dependence.
17. Design checks for event threshold equality, ERM ties, class-size changes, B=0, M=1, exact probability normalization, holdout independence semantics, and a vacuous upper bound. What would a passing test still leave unproved?
18. Explain why this finite agnostic PAC result neither assumes nor proves realizability, Bayes-optimality, an infinite-class uniform bound, or correct sampling in a real dataset. Name the comparator actually used.

## Worked solutions

1. Fix finite Z/P, nonempty ordered finite H, a fixed loss table in [0,B], fixed n≥1, iid sampling from P, and first-minimum tie selection before the sample. R(h) is deterministic for each fixed h; R̂_S(h) and the selected rule ĥ(S) are random before sampling; R(ĥ(S)) is a random variable because its index changes with S. After a particular record, empirical risks and the selected index are realized values. A deterministic population risk does not become a posterior random variable from this theorem.

2. For fixed h, centered loss X_j−R(h) has moment bound exp(t²B²/8). Independence factors the n expectations; exponential Markov gives exp(−tnε+nt²B²/8). For B>0 its derivative vanishes at t=4ε/B² and the exponent is −2nε²/B². Repeat the lower tail and add. The cited lemma differentiates finite weighted sums; arbitrary bounded measurable variables need a separate extension proof, which is not supplied merely by writing the same formula.

3. G_εᶜ is {there exists h with deviation>ε}. For each fixed h this event is contained in its ≥ε deviation event, bounded by 2exp(−2nε²/B²). A union of M such events has probability at most their sum, capped at one. No multiplication of candidate probabilities is used, so no independence between rules is needed. Independence across observations remains required for the moment product.

4. On G_ε, population winner risk≤its empirical risk+ε. Exact ERM makes that empirical risk≤the empirical risk of h*. The same event then bounds h*'s empirical risk≤R(h*)+ε. H was fixed, and the event covers every member; the selected index is among those members for each sample. Applying a one-fixed-rule inequality directly to that random index would skip the simultaneous-event proof.

5. Replace the middle inequality by R̂(h̃)≤R̂(h*)+η. The resulting excess≤2ε+η uses a known, nonnegative empirical suboptimality bound. An actual solver needs an exact comparison, certified optimality gap, or other valid bound for its returned member. A small parameter update or fixed iteration count alone does not demonstrate η.

6. Solving 2Mexp(−2nε²/B²)=δ gives ε_n=B√(ln(2M/δ)/(2n)). Setting ε=α/2 yields n≥(2B²/α²)ln(2M/δ). The specified values give 32ln120≈153.199736, hence n=154. Its uncapped excess upper bound is 6exp(−154/32)≈0.048765≤0.05. This proves a sufficient count under the assumptions, not necessity or an exact realized failure probability.

7. B=0 makes all losses/risks/excess zero; no division. With M=1, class-relative excess is zero but empirical evaluation can deviate. If ε≥B, every empirical/population discrepancy≤B, so G holds deterministically. If α≥B, excess≤B guarantees the desired comparison deterministically. n=0 has no defined empirical average here. δ=0 is outside the logarithmic confidence formula; constant-loss cases can have exact guarantees but the nontrivial finite-n bound cannot be made confidence-one by that substitution.

8. R_i=1−P(z_i), yielding (1/2,2/3,5/6). R̂_i=1−c_i/n. At (1,3,0), empirical risks are (3/4,1/4,1), winner h₂, excess 1/6. Discrepancies are (1/4,5/12,1/6); uniform error 5/12 exceeds 1/4. Its excess nevertheless is below 1/2. The event condition is sufficient, not necessary for every realized excess comparison.

9. Empirical h₁/h₂ both have risk 1/2, while h₃ has one. First-order tie chooses h₁ with population risk 1/2 and excess zero. Choosing h₂ is still exact ERM and preserves the theorem's chain, but this sample then has population risk 2/3 and excess 1/6. The theorem does not claim tie choices give the same realized population risk.

10. Choose c₁ positions for outcome1 and c₂ among the remainder for outcome2; the rest give outcome3. This counts n!/(c₁!c₂!c₃!) records, each with product probability ∏p_i^c_i by iid sampling. For (1,3,0), weight=4·(1/2)(1/3)³=2/27. Exact finite rational enumeration adds all those probabilities directly; it is not random simulation and needs no seed. A seed would not validate the model probabilities.

11. The ERM chain holds for every sample in G, so excess>2ε implies not G. Converse fails: at counts (1,3,0) and ε=1/4, uniform failure occurs but excess 1/6 is below 1/2. Thus exact uniform failure can overestimate the learner's actual excess tail even before the Hoeffding upper bound adds looseness.

12. Uniform records on eight values have total 8⁴. Exactly 8·7·6·5 have four distinct values; any repeat makes unseen fraction>1/2, giving probability 151/256. Each input is unseen with probability (7/8)^4; average unseen-indicator expectation gives risk 2401/4096. The wrong singleton tail 2e⁻²≈0.270671 is below the actual 0.589844 because that singleton depends on the sample. The fixed class contains 2⁸=256 rules, and its uniform upper bound min(1,512e⁻²)=1 is valid and vacuous here. Its always-zero member has risk zero, so memorizer risk is also its excess.

13. For each positive-probability training outcome t, A(t) is fixed and the independent holdout remains iid P conditionally. Apply one-rule Hoeffding for m holdout observations, multiply by P(T=t), and sum; normalized training probabilities leave the same bound. It controls |R̂_V(A(T))−R(A(T))|, with no population-optimal comparator in the statement. Near-optimality over a training class needs its own ERM/uniform argument or valid comparison.

14. Given T=t, a finite list formed only from t is fixed before V. If its size is at most a known M, union-bound its holdout deviations conditionally, then average as in the one-rule proof. Holdout-selected winners are covered by that conditional uniform event. Expanding the class adaptively using V breaks the fixed conditional-list step; one needs a bound for a predeclared containing collection or an independent evaluation sample, rather than relabeling the final chosen list as fixed.

15. Optional stopping makes n depend on observed outcomes, so the fixed-n sampling event is no longer the one analyzed. Duplicated rows may violate mutual independence and do not create n iid observations by their count. Distribution shift replaces the evaluated P by another law, so R(h) under deployment is not the expectation bounded by the same-sample theorem. A larger nominal n repairs none of these logical changes without further assumptions.

16. In 2B²ln(2M/δ)/α², doubling B multiplies by four; halving α multiplies by four. Multiplying M by ten adds ln10 inside the log factor, as does dividing δ by ten. Those changes do not multiply the whole expression by ten. The ceiling and deterministic α≥B cases still need their branches. This formula's dependence does not establish an optimal lower bound on required data.

17. Use exact rational threshold samples, both h₁/h₂ tie choices, prefix class sizes1/2/3, a zero-scaled loss table, exact multinomial weights summing to one, and independent heldout conditioning as a stated model assumption. Check exact event probabilities against the analytical bound and display a capped bound1 honestly. Test that M=1 has zero excess but may have evaluation error. Passing a bounded finite harness proves neither the analytical theorem, iid sampling in real data, unrestricted-class generalization, distribution-shift robustness, solver slack, nor sequential validity.

18. The comparator is min_(h∈H)R(h). It can be positive, so realizability is unnecessary. It can exceed a better rule outside H, so Bayes-optimality is not inferred. Finite union over M is not a theorem for an arbitrary infinite collection. The sampling law is a hypothesis that finite execution or training accuracy does not establish. Broader complexity and statistics/data-custody work remain separate tasks.

## Checkpoint

State the whole experiment before reporting a learning bound: fixed class/loss, sample law and independence, n, comparator, accuracy, failure budget, tie or optimization rule. Reconstruct the uniform-event proof and both approximation steps in ERM. Explain how selection is allowed on that event and why reporting one winner afterward cannot shrink the earlier class.

Use the browser's exact small-law panel to contrast an observed count table, a probability over all iid count tables, a loose analytical bound, and an independent heldout evaluation of the selected rule. Predict a tie and a suboptimal winner before changing controls. The recorded stdout (not included in public edition) and [course checker](../../tools/check_course.py) connect the executable examples to isolated replay. This finite lesson does not close general learning theory, sampling-design validation, or the remaining mathematics curriculum.

## Thinking like a researcher

### Questions to ask every time

When a result of the form "with probability at least `1 − δ`, the true error is within `ε` of the measured error" appears in a paper, a lecture or your own notebook, ask these in order.

1. **What is random?** Name the sample whose draws the probability is over. If the answer is "the training set", the statement is about the training procedure across possible training sets, not about the one model in hand.
2. **What was fixed before the sample was drawn?** The class, the loss, the sample size, the tolerance and the tie rule must all be on that list. Anything chosen after looking is part of the procedure and has to be paid for.
3. **Where do the words "for every" sit?** Inside the probability (one good event for all rules) or outside it (a separate event for each rule)? Only the first covers a rule selected from the data.
4. **How many things were compared?** That number is `M`. Count every configuration, checkpoint, metric and subgroup that could have been reported, not the one that was.
5. **What is the comparator?** "Within `2ε` of the best rule in the class" says nothing about how good the best rule in the class is.
6. **Is the bound's number below 1?** Compute it. A bound above 1 is true and says nothing.
7. **How loose is it here?** If the world can be simulated or enumerated, set the bound beside the actual frequency. Sufficient is not necessary.
8. **Which hypothesis could fail?** Independence (copied rows, dependent time series, one text cut into windows), identical distribution (the test population differs from the training population), boundedness (cross-entropy has no upper bound), a sample size fixed in advance (stopping when the result looks good).
9. **Was the evaluation data used for any choice?** If yes, it is training data for that choice.

### Where this lives in real systems

- **Train, validation and test splits.** The roles are stated in the main tutorial's [Neural-network foundations 3, section 1](../../../tutorial/00_nn_foundations_3_generalization_and_generative_models.md): "Training determines weights; validation chooses a procedure or checkpoint; test estimates the frozen choice." The held-out section of this lesson is the proof that the third step works; the uniform bound is the accounting for the second.
- **Checkpoint selection in this repository.** [code/lab_gpt/train_gpt.py](../../../code/lab_gpt/train_gpt.py): `split_data` (lines 51 to 54) keeps the last 10 percent of the tokens for validation, and the training loop (lines 227 to 229) saves `best.pt` when the validation loss is the lowest so far. The number of evaluations is the `M` of that selection.
- **Error bars on benchmark numbers.** [Chapter 42, section 42.1](../../../tutorial/42_evaluation.md), "What are we measuring, and how uncertain is it?", is the practical form of the one-rule bound; section 42.3 treats a benchmark as a protocol, and section 42.4 treats contamination, which is the adaptive-singleton section of this lesson at the scale of a research field.
- **Capacity measures beyond counting.** A finite class is measured by `log M`. For infinite classes the main tutorial introduces VC dimension and Rademacher complexity in [Neural-network foundations 3, section 3](../../../tutorial/00_nn_foundations_3_generalization_and_generative_models.md); they replace `log M` in bounds of the same shape. Sections 4 ("Double descent") and 6 ("Implicit regularization") of the same chapter describe what is observed in networks where these bounds are vacuous.

### A small investigation

**Question.** For the threshold world with `ε = 0.1`: how loose is the uniform bound `10 exp(−0.02 n)`? By what factor does it overstate the probability that the sample is not good, and how does its sufficient sample size (for `δ = 0.05`) compare with the first tested size whose simulated uniform-failure frequency is at most `0.05`?

**Prediction first.** Two steps of the proof lose something. The Hoeffding step: the table in the uniform-convergence part showed that at `n = 200` the one-rule bound `0.0366` overstates the exact one-rule probability by a factor of about 6 (true risk 1/2: `0.00569`) to about 25 (true risk 1/4: `0.00144`). The union step: at `n = 8` the sum of the five probabilities was `0.2865` against an exact union of `0.1732`, a factor of about 1.7. So the prediction is: at `n = 200` the bound is too large by a factor somewhere between 10 and 40. For the sample size: the bound falls by a factor of `e ≈ 2.7` for every 50 observations, so a factor of about 20 is worth about `50 × ln 20 ≈ 150` observations; the prediction is that an `n` of roughly half the bound's 265 is enough.

**Method.** Simulate. For each of nine sample sizes, draw 40000 samples from the threshold world (as count tables, with a fixed seed), compute all five empirical risks for each, and record the fraction of samples on which some rule is off by more than `0.1`, and the fraction on which the ERM winner's excess risk exceeds `0.2`.

**Criterion, decided before running.** The simulation is consistent with the proved bound if the frequency is at or below the bound in every row, allowing for simulation noise. This finite check does not prove the bound or find the exact minimum sufficient sample size. With 40000 trials the **standard error** of a simulated frequency `q` (the standard deviation of a frequency measured on independent trials, lesson 056: `√(q(1 − q)/N)` for `N` trials, the same formula as for an accuracy measured on `N` test items) is `√(q(1 − q)/40000)`, which is `0.0009` at `q = 0.035`; a simulated frequency above the bound by several times that would mean an error in the code or in the theorem's application. The prediction about looseness is confirmed if the ratio at `n = 200` lies between 10 and 40.

**Result.**

<!-- run:074-13 -->
```python
import numpy as np
from math import ceil, exp, log

rng = np.random.default_rng(0)
p = np.array([3, 1, 3, 1, 1, 3, 1, 3]) / 16.0
xs = np.repeat(np.arange(1, 5), 2)
ys = np.tile(np.arange(2), 4)
thresholds = np.arange(1, 6)
loss = (np.where(xs[None, :] >= thresholds[:, None], 1, 0) != ys[None, :]).astype(float)
risk = loss @ p
M, eps, delta, trials = 5, 0.1, 0.05, 40000

def simulate(n):
    counts = rng.multinomial(n, p, size=trials)
    empirical = counts @ loss.T / n
    deviation = np.abs(empirical - risk[None, :]).max(axis=1)
    winner = empirical.argmin(axis=1)
    excess = risk[winner] - risk.min()
    return (deviation > eps + 1e-12).mean(), (excess > 2 * eps + 1e-12).mean()

print("threshold world, M = 5, eps = 0.1; 40000 simulated samples per row")
print("    n   bound 10 exp(-0.02 n)   simulated P(not G)   bound / simulated   simulated P(excess > 0.2)")
smallest_ok = None
for n in (25, 50, 75, 100, 125, 150, 200, 265, 400):
    bound = min(1.0, 2 * M * exp(-2 * n * eps ** 2))
    not_good, excess_big = simulate(n)
    ratio = f"{bound / not_good:8.1f}" if not_good > 0 else "     n/a"
    print(f"{n:5d}   {bound:.6f}                {not_good:.6f}             {ratio}            {excess_big:.6f}")
    if smallest_ok is None and not_good <= delta:
        smallest_ok = n
needed = ceil(log(2 * M / delta) / (2 * eps ** 2))
print("n the bound asks for, so that P(not G) <= 0.05:", needed)
print("smallest n in this table whose simulated P(not G) is at most 0.05:", smallest_ok)
```
<!-- out:074-13 -->
```text
threshold world, M = 5, eps = 0.1; 40000 simulated samples per row
    n   bound 10 exp(-0.02 n)   simulated P(not G)   bound / simulated   simulated P(excess > 0.2)
   25   1.000000                0.647025                  1.5            0.041300
   50   1.000000                0.365750                  2.7            0.006650
   75   1.000000                0.205850                  4.9            0.000775
  100   1.000000                0.107600                  9.3            0.000175
  125   0.820850                0.062250                 13.2            0.000050
  150   0.497871                0.035100                 14.2            0.000000
  200   0.183156                0.009150                 20.0            0.000000
  265   0.049916                0.002475                 20.2            0.000000
  400   0.003355                0.000150                 22.4            0.000000
n the bound asks for, so that P(not G) <= 0.05: 265
smallest n in this table whose simulated P(not G) is at most 0.05: 150
```

Line by line: `simulate(n)` draws the count tables with `rng.multinomial`, computes the `(40000, 5)` table of empirical risks with one matrix product, takes the largest deviation in each row, finds each row's ERM winner with `argmin`, and returns the two frequencies. The loop prints one row per `n`; `needed` is the `n` at which the bound first drops to `0.05`.

Read the table. In every row the simulated frequency is below the bound, consistent with the theorem. For `n ≤ 100` the bound is capped at 1 and says nothing, while the simulated probability falls from `0.647` to `0.108`. At `n = 200` the bound is `0.183` and the simulation gives `0.00915`: a ratio of `20.0`, inside the predicted range. The ratio grows with `n` (13 at `n = 125`, 22 at `n = 400`). The bound supplies `n = 265`. Among the nine tested sizes, 150 is the first whose simulated uniform-failure frequency is at most `0.05`: `2490/40000 = 0.06225` at 125 and `1404/40000 = 0.03510` at 150. The estimated standard error at 150 is `√(0.03510 × 0.96490 / 40000) ≈ 0.00092016`. These estimates suggest a crossing near that range, at roughly half of 265. They do not determine the exact minimum sufficient sample size: we neither sum the whole sampling law nor check every smaller integer, and we have not proved that the true probability decreases at every step. The last column estimates the probability that concerns the learner most, a winner more than `0.2` worse than the best: `0.041` at `n = 25` already, and no such sample in 40000 from `n = 150` on (the column prints `0.000000` from that row down; one sample in 40000 would print `0.000025`).

![Two falling lines against sample size on a logarithmic vertical axis: the uniform bound, flat at one and then a straight falling line, and below it the simulated probability that some rule is misjudged; a dotted horizontal line at 0.05 and a vertical line at n = 265](../../figures/074_bound_vs_simulation.png)

Look at the solid line (the bound) and the dashed line with circles under it (the simulated probability that the sample is not good): the two are roughly parallel once the bound leaves 1, which on a logarithmic axis means the bound is off by a roughly constant factor. Follow the dotted horizontal line at `0.05`: the segment joining the simulated points crosses it between `n = 125` and `n = 150`; the bound reaches it at `n = 265`, marked by the vertical line. The horizontal distance compares the bound's crossing with an interpolation between simulation estimates, not with an exact minimum. At a tested `n`, the vertical distance gives the ratio of the bound to the estimated probability. In the displayed rows from `n = 125` onward, those ratios run from about 13 to 22. The first tested size meeting the frequency criterion, 150, is roughly half of the sufficient 265.

**What would have changed my mind.** A row in which the simulated frequency exceeded the bound by more than simulation noise would have meant a mistake: in the code, or in a hypothesis (for instance a sampling routine whose draws were not independent). A ratio near 1 would have meant the bound is close to exact here, and the "sufficient, not necessary" caution would have little practical weight in this world. A ratio in the thousands would have pointed to a looseness the two-step account above does not explain. None of these happened. One limit of the investigation: it is one world with five rules. The roughly twofold comparison uses the threshold world's tested sizes and simulated frequencies; it is not an exact minimum or a general constant. For the three-outcome law at `ε = 1/8`, the exact table gives `P(not G) = 0.158638` at `n = 40` and `0.033005` at `n = 80` (rounded to six places). Thus 80 is sufficient and 40 is not for `P(not G) ≤ 0.05`; 80 is the first passing size in that table. The sparse table alone does not locate the minimum or prove a single crossing; for the learner's own event, `P(excess > 1/4) ≤ 0.05`, `n = 16` is already enough (`1.357e-02`), about a tenth (the exact table in the step-by-step part of the first Python section).

### What such bounds do and do not explain about large neural networks

This lesson's theorem is the first rung of **statistical learning theory**: the mathematics of when good performance on a sample implies good performance on the law that produced the sample. It is worth saying plainly what the first rung reaches.

**What the bound does explain.** It proves that learning from data is possible in principle: for a class fixed in advance, enough independent data make every rule's training error close to its true error at once, so picking the rule with the lowest training error is safe. It gives the correct shape of the cost: the error bar shrinks like `1/√n`, and comparing `M` things costs `√(log M)`, not `M`. It explains exactly, with numbers, why a held-out test set gives an honest estimate and why choosing on the test set spoils it. These parts are used every day in machine learning, and they are true for neural networks as for anything else: a test-set error bar for a frozen network is the one-rule bound, whatever the network's size.

**What it does not explain.** It does not explain why a large neural network trained on its training set generalizes. To apply the theorem to the training step, the class must be every function the network could compute. A network's parameters are stored as floating-point numbers, so that class is finite, and Shalev-Shwartz and Ben-David describe this as the "discretization trick": with `d` parameters of 64 bits each, the class has "at most 2^{64d}" members (Sources, item 1, Remark 4.1). The snippet below uses 32-bit parameters. Define `C = 2^(32d)`, the number of bit patterns in `d` slots of 32 bits. The number `M` of distinct prediction functions can be smaller: some patterns may not encode valid parameters, and different valid parameters can produce the same function. Thus `M ≤ C` and `ln M ≤ 32d ln 2`. Substituting `C` for `M` gives a valid, possibly looser bound because the bound increases with the class count.

For the row "all rules on 20 binary features", count inputs first. Each of the 20 coordinates has two choices, so there are `2²⁰ = 1,048,576` input vectors. A binary rule chooses one of two outputs separately for each input. Therefore there are `M = 2^(2²⁰)` rules, and `ln M = 2²⁰ ln 2`. This row counts functions exactly; the parameter rows use an upper bound.

<!-- run:074-17 -->
```python
from math import ceil, log

def needed_n(log_count, eps, delta):
    """Use log of the class size, or a valid upper bound on it, to give a sufficient n."""
    return ceil((log(2 / delta) + log_count) / (2 * eps ** 2))

eps, delta = 0.1, 0.05
print("class/count used                        log count     sufficient n for eps = 0.1, delta = 0.05")
for name, log_count in (("5 threshold rules", log(5)),
                    ("all rules on 20 binary features", (2 ** 20) * log(2)),
                    ("1,000 parameters, 32 bits each", 32 * 1_000 * log(2)),
                    ("1,000,000 parameters, 32 bits each", 32 * 1_000_000 * log(2)),
                    ("100,000,000 parameters, 32 bits each", 32 * 100_000_000 * log(2))):
    print(f"{name:<38}  {log_count:>12.4e}  {needed_n(log_count, eps, delta):>14,d}")
```
<!-- out:074-17 -->
```text
class/count used                        log count     sufficient n for eps = 0.1, delta = 0.05
5 threshold rules                         1.6094e+00             265
all rules on 20 binary features           7.2682e+05      36,341,060
1,000 parameters, 32 bits each            2.2181e+04       1,109,220
1,000,000 parameters, 32 bits each        2.2181e+07   1,109,035,674
100,000,000 parameters, 32 bits each      2.2181e+09  110,903,549,075

```

`needed_n` takes the logarithm of the count so that the program need not form the enormous count itself: `ln(2C/δ) = ln(2/δ) + ln C`. For five rules it uses the exact count and returns a sufficient 265. For a million 32-bit parameters it uses `ln C ≈ 2.2 × 10⁷` and returns about 1.1 billion examples; for a hundred million parameters, about 111 billion. These are sufficient sizes from the encoding count, not necessary data requirements. In the last three rows, `ln C = 32d ln 2 ≈ 22.2d`. The uncapped encoding-count bound `2C exp(−2nε²)` is below 1 only when `n > ln(2C)/(2ε²)`, which for `ε < 1` exceeds `11d`. Thus this particular bound is vacuous whenever `d > n/11`. A smaller count of distinct functions could give a tighter bound. The second row uses the exact function count `2^(2²⁰)` and supplies about 36 million examples, although its input space has about a million points; again, sufficient does not mean necessary.

And the difficulty is not only that the count is crude. Three findings from the research literature, each read at its source for this lesson:

- Zhang, Bengio, Hardt, Recht and Vinyals trained standard image classifiers on training sets whose labels had been replaced by random ones, and report that the networks "easily fit a random labeling of the training data", and that this is "qualitatively unaffected by explicit regularization" (Sources, item 3). A network that can fit random labels is in the position of the memorizer of this lesson: its class, as actually searched by training, is rich enough to fit anything, so no bound that depends only on the class can tell the run that generalizes (true labels) from the run that cannot (random labels).
- Nagarajan and Kolter report that existing uniform-convergence bounds for deep networks can in practice "increase with the training dataset size", and give examples of overparameterized models trained by gradient descent in which uniform convergence "provably cannot" explain generalization: applied even to the set of models the algorithm actually outputs, it "will yield only a vacuous generalization guarantee" (Sources, item 4). This is a statement about the proof technique of this lesson, not about one loose constant.
- Belkin, Hsu, Ma and Mandal describe a "double descent" curve in which test performance improves again as model size grows past the point of fitting the training data exactly, a pattern that "subsumes the textbook U-shaped bias-variance trade-off curve" (Sources, item 6). A bound that only grows with the size of the class does not explain the improvement, but it does not contradict it. An upper bound can rise while the quantity it bounds falls: risks `0.20` and `0.10` satisfy bounds `0.30` and `0.40`, respectively, since `0.20 ≤ 0.30` and `0.10 ≤ 0.40`.

**What is being tried in its place.** Bounds that depend on the trained network and the data, not only on the class. Dziugaite and Roy state the standard to be met, "Logically, in order to explain generalization, we need nonvacuous bounds", and obtain bounds below 1 for stochastic versions of trained networks by optimizing a different kind of bound (a PAC-Bayes bound; Sources, item 5). Other approaches use margins, norms of the weights, the stability of the training algorithm, or compression. All of them keep the skeleton of this lesson: a good event, a failure probability `δ`, a deviation term that shrinks with `n`. What they change is what is counted. None of them is, at present, an accepted complete explanation. The main tutorial's [Neural-network foundations 3, section 6](../../../tutorial/00_nn_foundations_3_generalization_and_generative_models.md) puts the caution this way: "“SGD generalizes” is not an explanation until the relevant problem and selection mechanism are identified."

**How to use this in practice.** Trust the parts of the lesson that concern evaluation: fixed lists, held-out data, `√(log M / n)` error bars. Compute a finite-class or parameter-counting bound before quoting it as an explanation of generalization. The encoding-count bound is vacuous for the parameter-to-data ratios described above; that does not show that every bound using a smaller class count must be vacuous. When reading a paper that claims a generalization bound for a deep network, ask whether the number is below 1 for the network that was trained.

### Say it in one minute

"Fix a finite list of M prediction rules and a loss between zero and B, before seeing any data. Draw n independent observations, all from the same law. For any one rule, Hoeffding's inequality says its training error is within epsilon of its true error except with probability at most two e to the minus two n epsilon squared over B squared. The union bound adds the M failure probabilities, so all M rules are within epsilon at the same time, except with probability at most two M times that exponential, or one if that is smaller. On such a good sample, the rule with the lowest training error is at most two epsilon worse than the best rule in the list: one epsilon to pass from its true error to its training error, nothing to pass to the best rule's training error because we minimized, and one more epsilon to reach the best rule's true error. Solving for n: two B squared over alpha squared times the log of two M over delta observations are enough for excess risk alpha with confidence one minus delta. The class size enters only through its logarithm. The bound is sufficient, not necessary; in small examples it overstates the failure probability by a factor of ten or more. It fails if the list of rules was chosen after seeing the data, and for large neural networks, where the list of reachable functions is astronomically large, its number is above one and explains nothing."

## More practice, fully worked

Work each problem on paper before reading its solution. The problems go from routine to hard.

### Problem 1 (routine, by hand)

A class of `M = 10` rules with zero-one loss, fixed in advance. A sample of `n = 500`. Tolerance `ε = 0.1`. Compute the uniform bound, and say in one sentence what it guarantees about the ERM winner.

**Worked solution.**

1. `B = 1` for zero-one loss.
2. `ε² = 0.01`. `2nε² = 2 × 500 × 0.01 = 10`.
3. `exp(−10) ≈ 0.0000454`.
4. `2M = 20`. Bound: `20 × 0.0000454 = 0.000908`. (Unrounded, `20 exp(−10) = 0.00090799…`, which is below `0.000908`, so the rounded value errs on the safe side.)
5. It is below 1, so no cap is needed.

Guarantee: with probability at least `1 − 0.000908 = 0.999092` over the sample, all ten training errors are within `0.1` of the true errors, and so the ERM winner's true error is at most `2ε = 0.2` above the smallest true error in the class.

Check: the exponent can be found another way: `n/50 = 10` "factors of e", since `2ε² = 0.02 = 1/50`. Same exponent.

### Problem 2 (by hand, solve for the sample size)

`M = 20` rules, zero-one loss. You want the ERM winner within `α = 0.1` of the best rule with probability at least `0.99`. How many observations does the bound ask for?

**Worked solution.**

1. `δ = 1 − 0.99 = 0.01`.
2. Formula: `n ≥ (2B²/α²) ln(2M/δ)`.
3. `α² = 0.1 × 0.1 = 0.01`, so `2B²/α² = 2/0.01 = 200`.
4. `2M/δ = 40/0.01 = 4000`. `ln 4000 = ln 4 + ln 1000 ≈ 1.3862944 + 6.9077553 = 8.2940497 ≈ 8.294050`. (Seven places are carried: with six, `1.386294 + 6.907755 = 8.294049`, off in the last place.)
5. `200 × 8.294050 = 1658.81`.
6. Ceiling: `n = 1659`.

Check against the table printed in the sample-complexity part: the row `M = 100`, column `α = 0.1`, `δ = 0.05` shows `1659` as well. That is not a coincidence: `2M/δ = 200/0.05 = 4000` there too. The bound depends on `M` and `δ` only through the ratio `M/δ`.

A different accuracy for comparison: with `α = 0.05`, `2/α² = 800` and `n = ⌈800 × 8.294050⌉ = ⌈6635.24⌉ = 6636`. Halving `α` multiplied the requirement by four.

### Problem 3 (find and repair the error)

A colleague writes this function and reports: "With 100 examples and 5 rules, we are within 10 percent with failure probability zero."

<!-- run:074-20 -->
```python
from math import exp

def failure_bound_broken(n, M, accuracy_percent):
    return 2 * M * exp(-2 * n * accuracy_percent ** 2)

def failure_bound_repaired(n, M, eps):
    if not 0 < eps <= 1:
        raise ValueError("eps is a risk difference on the 0-to-1 scale, got %r" % (eps,))
    return min(1.0, 2 * M * exp(-2 * n * eps ** 2))

print("broken, 'within 10 percent', n = 100, M = 5 :", failure_bound_broken(100, 5, 10))
print("broken, eps = 0.01, n = 100, M = 5          :", f"{failure_bound_broken(100, 5, 0.01):.4f}")
print("repaired, eps = 0.10, n = 100, M = 5        :", f"{failure_bound_repaired(100, 5, 0.10):.4f}")
print("repaired, eps = 0.10, n = 400, M = 5        :", f"{failure_bound_repaired(400, 5, 0.10):.4f}")
try:
    failure_bound_repaired(100, 5, 10)
except ValueError as e:
    print("repaired, eps = 10:", type(e).__name__, "-", e)
```
<!-- out:074-20 -->
```text
broken, 'within 10 percent', n = 100, M = 5 : 0.0
broken, eps = 0.01, n = 100, M = 5          : 9.8020
repaired, eps = 0.10, n = 100, M = 5        : 1.0000
repaired, eps = 0.10, n = 400, M = 5        : 0.0034
repaired, eps = 10: ValueError - eps is a risk difference on the 0-to-1 scale, got 10
```

Find the error, explain how the outputs reveal it, and say what the repaired function does differently.

**Worked solution.** The function is called with `accuracy_percent = 10`: the tolerance was entered as a percentage, while `ε` in the formula is a difference of risks on the 0-to-1 scale. With `ε = 10`, the exponent is `−2 × 100 × 100 = −20000`, and `exp(−20000)` underflows to `0.0`: the first output line. The symptom: a failure probability of exactly zero from 100 examples. The bound `2M exp(−2nε²)` is never zero for a finite `n`, because `exp` of any real number is positive; a printed `0.0` is float underflow (a positive number too small for a float to hold, lesson 063), and here it is a signal to check units. Certainty can still hold for reasons outside the formula, the trivial cases of "Edge cases and limits": with `ε ≥ B`, for instance, `G_ε` contains every sample. That is what the broken call reports by accident: a tolerance of 10 on losses that lie in `[0, 1]` is always met, and it says nothing about the intended tolerance of 10 percentage points. A second symptom of the broken function is in the second line: called with `ε = 0.01` it returns `9.8020`, a "probability" above 1, because it has no cap.

The repaired function (a) names the argument `eps`, (b) rejects values outside `(0, 1]` with a `ValueError` whose message states the scale, and (c) caps the result at 1. With the intended `ε = 0.10` and `n = 100` it returns `1.0000`: this bound supplies no nontrivial guarantee at this tolerance for five rules (`10 exp(−2) ≈ 1.35`, capped). With `n = 400` it returns `0.0034`. The last line shows the error raised for `eps = 10`.

### Problem 4 (explain aloud)

Without writing anything, explain to a classmate: (a) why the ERM guarantee has `2ε` and not `ε`; (b) why the one-rule Hoeffding bound cannot be applied directly to the rule ERM selected.

**Model answer.** "(a) On a good sample every rule's training error is within epsilon of its true error. I use that twice, for two different rules. First for the winner: its true error is at most its training error plus epsilon. Then the winner's training error is at most the best rule's training error, because the winner has the smallest training error; that step costs nothing. Then for the best rule: its training error is at most its true error plus epsilon. Two uses, two epsilons. In the unlucky case the winner looks epsilon better than it is and the best rule looks epsilon worse than it is, and the two errors add.

(b) Hoeffding's inequality is about a rule fixed before the sample is drawn; then its losses on the sample are independent draws. The winner was chosen by looking at the sample, and chosen because its losses there were small, so its losses on that sample are not a fair draw. The repair is to make a statement about all the rules at once: the probability that any rule in the list is off by more than epsilon is at most the sum of the separate probabilities, M times the one-rule bound. Whichever rule ERM picks is in the list, so it is covered."

What makes the answer good: it names the quantifier ("every rule", "at once"), it says which fact is used at each step, and it says why the middle step is free.

### Problem 5 (coding)

Write a program for this question: if `M` rules have *independent* errors, each rule with true risk 1/2, how does the exact probability that some rule is off by more than `ε = 0.1` at `n = 200` compare with the union bound and with the Hoeffding-and-union bound? Check with a simulation.

**Worked solution.** For one rule the number of errors is binomial with `n = 200` and success probability 1/2; its exact two-sided tail `q` is a sum of binomial probabilities. The holdout section constructs such fixed rules: use observations with `M` independent fair bits and label 0, and let rule `i` predict bit `i`. All rules see the same `n` observations; their loss columns are independent. If the `M` bad events are independent, the probability that none happens is `(1 − q)^M`, so the probability that at least one happens is `1 − (1 − q)^M`. The union bound says at most `Mq`. Hoeffding and the union bound say at most `2M exp(−2nε²)`.

<!-- run:074-21 -->
```python
from math import comb, exp
import numpy as np

def one_rule_tail(n, risk, eps):
    """Exact P(|k/n - risk| > eps) for k ~ Binomial(n, risk)."""
    return sum(comb(n, k) * risk ** k * (1 - risk) ** (n - k) for k in range(n + 1) if abs(k / n - risk) > eps + 1e-12)

def uniform_bound(n, M, eps, B=1.0):
    return min(1.0, 2 * M * exp(-2 * n * eps ** 2 / B ** 2))

n, eps, risk = 200, 0.1, 0.5
q = one_rule_tail(n, risk, eps)
print(f"one rule: exact tail q = {q:.6f}   Hoeffding = {2 * exp(-2 * n * eps ** 2):.6f}")
rng = np.random.default_rng(1)
print("   M   exact 1-(1-q)^M   union M q    Hoeffding bound   simulated")
for M in (1, 5, 20, 100):
    exact = 1 - (1 - q) ** M
    errors = rng.binomial(n, risk, size=(20000, M))          # M independent rules, 20000 samples
    simulated = (np.abs(errors / n - risk).max(axis=1) > eps + 1e-12).mean()
    print(f"{M:4d}   {exact:.6f}          {min(1.0, M * q):.6f}     {uniform_bound(n, M, eps):.6f}          {simulated:.6f}")
```
<!-- out:074-21 -->
```text
one rule: exact tail q = 0.003635   Hoeffding = 0.036631
   M   exact 1-(1-q)^M   union M q    Hoeffding bound   simulated
   1   0.003635          0.003635     0.036631          0.003350
   5   0.018043          0.018175     0.183156          0.017900
  20   0.070242          0.072699     0.732626          0.072350
 100   0.305218          0.363495     1.000000          0.308150
```

Line by line: `one_rule_tail` adds the binomial probabilities of the error counts `k` whose fraction `k/n` is more than `ε` from the risk. `uniform_bound` is the lesson's formula. `rng.binomial(n, risk, size=(20000, M))` draws, for each of 20000 simulated samples, the error counts of `M` independent rules; `.max(axis=1)` takes the worst rule of each sample.

Reading the output: `q = 0.003635`, and Hoeffding for one rule is `0.036631`, ten times larger. In the table, the union bound `Mq` is almost exact while the events are rare: `0.018175` against `0.018043` for `M = 5`. It loosens as the total grows: `0.363495` against `0.305218` for `M = 100`. The simulated column agrees with the exact column to within simulation noise (`0.0179`, `0.0724`, `0.3082`). The Hoeffding-and-union column is about ten times the exact one until it is capped. Two conclusions: for rare, independent bad events the union bound loses almost nothing, so most of the looseness of the uniform bound comes from the Hoeffding step; and with independent rules the probability of some bad rule does grow almost in proportion to `M`, which is the situation the union bound is built for. (In the threshold world the rules' errors are strongly dependent, and the union step lost more: a factor of 1.7 at `n = 8`.)

### Problem 6 (connects to machine learning)

A test set has `m = 10000` independent examples, and the loss is zero-one (an error rate). With `δ = 0.05`: (a) what is the confidence radius for one model fixed before the test set was looked at? (b) for the best of `K = 50` checkpoints, all evaluated on this test set? (c) for the best of `K = 1000` hyperparameter configurations? (d) Two of the configurations differ by half a percentage point of test error. Does the bound in (c) support the claim that one is better?

**Worked solution.** The radius for a list of `K` fixed rules is `ε = √(ln(2K/δ)/(2m))`, with `2m = 20000`.

1. (a) `K = 1`: `ln(2/0.05) = ln 40 ≈ 3.688879`. `3.688879/20000 ≈ 0.000184444`. Square root: `≈ 0.013581`. About 1.4 percentage points.
2. (b) `K = 50`: `ln(100/0.05) = ln 2000 ≈ 7.600902`. `/20000 ≈ 0.000380045`. Square root: `≈ 0.019495`. About 1.9 points.
3. (c) `K = 1000`: `ln(2000/0.05) = ln 40000 ≈ 10.596635`. `/20000 ≈ 0.000529832`. Square root: `≈ 0.023018`. About 2.3 points.

(Each `≈` marks a rounding to six significant digits; the square roots computed from the unrounded quotients agree with these to the six places shown.)
4. (d) No. Under (c), each of the two measured error rates is within `0.023` of its true value, so the two true error rates could differ in either direction by up to `2 × 0.023 = 0.046` around the measured difference. A measured difference of `0.005` is far inside that.

What to take from the numbers: going from 1 model to 1000 raised the radius from 1.4 to 2.3 points, a factor of 1.7, not 1000; the logarithm is doing that. And the radii are wide. They are worst-case bounds; the investigation above suggests the truth is tighter by a constant factor, and methods that use the variance of the difference between two models on the same examples do better again ([Chapter 42, section 42.1](../../../tutorial/42_evaluation.md)). The bound is the safe statement that needs no assumptions beyond independence.

### Problem 7 (harder, by hand: every sample of a small world)

For the lesson's three-outcome law (`P(z₁) = 1/2`, `P(z₂) = 1/3`, `P(z₃) = 1/6`; rule `h_i` is right only on `z_i`) and a sample of `n = 2`, find by hand the probability that ERM selects each rule, and the expected true risk of the selected rule. Use the first-rule tie-break.

**Worked solution.** With `n = 2` there are six count triples. For each: number of orderings, probability, and winner (the largest count; first in a tie).

1. `(2, 0, 0)`: 1 ordering. `(1/2)² = 1/4`. Winner `h_1`.
2. `(0, 2, 0)`: 1 ordering. `(1/3)² = 1/9`. Winner `h_2`.
3. `(0, 0, 2)`: 1 ordering. `(1/6)² = 1/36`. Winner `h_3`.
4. `(1, 1, 0)`: 2 orderings. `2 × 1/2 × 1/3 = 1/3`. Tie between `h_1` and `h_2`; winner `h_1`.
5. `(1, 0, 1)`: 2 orderings. `2 × 1/2 × 1/6 = 1/6`. Tie between `h_1` and `h_3`; winner `h_1`.
6. `(0, 1, 1)`: 2 orderings. `2 × 1/3 × 1/6 = 1/9`. Tie between `h_2` and `h_3`; winner `h_2`.

Check that the probabilities add to 1, with denominator 36: `9/36 + 4/36 + 1/36 + 12/36 + 6/36 + 4/36 = 36/36`.

Selection probabilities: `h_1`: `1/4 + 1/3 + 1/6 = 3/12 + 4/12 + 2/12 = 9/12 = 3/4`. `h_2`: `1/9 + 1/9 = 2/9`. `h_3`: `1/36`. Check: `27/36 + 8/36 + 1/36 = 1`.

Expected true risk of the winner, with `R = (1/2, 2/3, 5/6)`: `3/4 × 1/2 + 2/9 × 2/3 + 1/36 × 5/6 = 3/8 + 4/27 + 5/216`. With denominator 216: `81/216 + 32/216 + 5/216 = 118/216 = 59/108 ≈ 0.546`.

The best rule has risk `1/2 = 54/108`, so the expected excess risk at `n = 2` is `5/108 ≈ 0.046`. The section's first Python program, with `n = 2` in place of `4`, prints the same `3/4`, `2/9`, `1/36` and `59/108`. Note how much the tie rule matters at this size: three of the six triples are ties.

### Problem 8 (hard: the discretization count)

A threshold rule on the real line, "predict 1 when `x ≥ θ`", has one real parameter `θ`. Stored as a 64-bit float, `θ` has at most `2⁶⁴` values. (a) Use the finite-class bound to find a sample size sufficient for excess risk `α = 0.1` with `δ = 0.05`. (b) Repeat for a rule with `d = 10` such parameters. (c) State how the answer grows with `d`, and what that implies for a network whose `d` exceeds its number of training examples.

**Worked solution.**

1. (a) Use the upper bound `C = 2⁶⁴` on the number `M` of distinct rules. Then `ln C = 64 ln 2 ≈ 64 × 0.69314718 = 44.36141952 ≈ 44.361420`. (Eight places of `ln 2` are carried because the multiplication by 64 magnifies the rounding: `64 × 0.693147 = 44.361408`, off in the fifth place.)
2. `ln(2C/δ) = ln(2/δ) + ln C = ln 40 + ln C ≈ 3.688879 + 44.361420 = 48.050299`.
3. `2B²/α² = 2/0.01 = 200`.
4. `n ≥ 200 × 48.050299 ≈ 9610.06` (exactly `9610.0598` from the displayed digits). Ceiling: `n = 9611`.
5. (b) Use `C = 2⁶⁴⁰`. `ln C = 640 ln 2 ≈ 640 × 0.693147181 = 443.61419584 ≈ 443.614196` (with six places of `ln 2`, `640 × 0.693147 = 443.614080`, off in the fourth place). `ln(2C/δ) ≈ 3.688879 + 443.614196 = 447.303075`. `n ≥ 200 × 447.303075 = 89460.615`. Ceiling: `n = 89461`.
6. (c) `n ≈ 200 × (3.69 + 44.36 d)`: for large `d` this sufficient size is proportional to `d`, about `8872 d` at this accuracy. In general `n` must exceed `ln(2C)/(2ε²) > 64 d ln 2 / 2 ≈ 22 d` for the bound using `C = 2^(64d)` to be below 1 at any `ε < 1`. This is a restriction of the encoding-count bound, not a lower bound on the data the learner needs. So for a model with more 64-bit parameters than one twenty-second of its training-set size, the discretization bound is vacuous.

Two remarks. First, compare (a) with the threshold world: at the same accuracy `α = 0.1` and `δ = 0.05`, 5 thresholds need 1060 observations by the bound (the table in the sample-complexity part, row `M = 5`, column `α = 0.1`), and the upper count `2⁶⁴` gives a sufficient 9611: increasing the count used in the bound by about `3.7 × 10¹⁸` increases its sufficient sample size about 9 times (`9611/1060 ≈ 9.07`). (Do not compare 9611 with the threshold world's 265: that number is for `α = 0.2`, and a ratio between sample sizes for two different accuracies mixes the factor of four from halving `α` into the effect of the class size.) That is the logarithm at work, and it is why Shalev-Shwartz and Ben-David call the estimate "very good" for practical purposes (Sources, item 1, Remark 4.1) when `d` is small. Second, the count is still crude: it charges for `2⁶⁴` thresholds although on a sample of `n` points at most `n + 1` thresholds behave differently. Replacing the count of rules with the count of distinct behaviours on the sample is the idea behind VC dimension, introduced in the main tutorial's [Neural-network foundations 3, section 3](../../../tutorial/00_nn_foundations_3_generalization_and_generative_models.md).

## Notebook

The companion notebook is [pq074_finite_hypothesis_classes_uniform_convergence_and_erm.ipynb](../../../notebooks/prereq_steps/pq074_finite_hypothesis_classes_uniform_convergence_and_erm.ipynb). It follows this lesson in order. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the label-noise probability of the threshold world, the seed and size of the sample, the tolerance, the class size and failure budget in the sample-size formula, and the number of candidates scored on one holdout. It draws this lesson's figures live, adds a plot of bound against simulation that redraws for the tolerance you choose, and ends with five "Try it" tasks, each with a worked answer in the cell after it. To open it, start Jupyter from the repository root with `.venv/bin/jupyter lab` and open the file under `notebooks/prereq_steps/`. The paired file `pq074_finite_hypothesis_classes_uniform_convergence_and_erm.py` holds the same cells as plain text.

## Sources

Every URL below was opened on 2026-12-08, and the cited statement was read on the page.

**Primary sources**

1. S. Shalev-Shwartz and S. Ben-David, *Understanding Machine Learning: From Theory to Algorithms*, Cambridge University Press, 2014; authors' copy at <https://www.cs.huji.ac.il/~shais/UnderstandingMachineLearning/understanding-machine-learning-theory-algorithms.pdf>, accessed 2026-12-08. Read: Lemma 2.2 (Union Bound), "D(A ∪ B) ≤ D(A) + D(B)"; Definition 4.1 (an ε-representative sample: for every h in the class the empirical and true losses differ by at most ε); Lemma 4.2 (on an ε/2-representative sample any ERM output is within ε of the best true loss in the class); Definition 4.3 (Uniform Convergence); Lemma 4.5 (Hoeffding's Inequality, with the bound `2 exp(−2mε²/(b − a)²)`); Corollary 4.6 (finite classes: `⌈log(2|H|/δ)/(2ε²)⌉` examples suffice for uniform convergence, `⌈2 log(2|H|/δ)/ε²⌉` for agnostic PAC learning with ERM); Remark 4.1 (The "Discretization Trick"), "a hypothesis class of size at most 2^{64d}". The book writes `m` for the sample size and `L` for risk; its good event is this lesson's `G_ε`, and its sample sizes agree with this lesson's formulas for `B = 1`. Used throughout, and for Problem 8.
2. Python Software Foundation, Python 3.13 documentation, accessed 2026-12-08: "`random` — Generate pseudo-random numbers", <https://docs.python.org/3.13/library/random.html> (`choices` returns "a k sized list of elements chosen from the population with replacement", and with weights "selections are made according to the relative weights"; "By reusing a seed value, the same sequence should be reproducible from run to run as long as multiple threads are not running"); "`itertools` — Functions creating iterators for efficient looping", <https://docs.python.org/3.13/library/itertools.html> (`product` is the "Cartesian product of the input iterables", and "`product(A, repeat=4)` means the same as `product(A, A, A, A)`"); "`math` — Mathematical functions", <https://docs.python.org/3.13/library/math.html> (`comb(n, k)` is "the number of ways to choose k items from n items without repetition and without order"; `ceil(x)` is "the smallest integer greater than or equal to x"; `log` "with one argument" returns "the natural logarithm of x (to base e)"); "`fractions` — Rational numbers", <https://docs.python.org/3.13/library/fractions.html> ("The fractions module provides support for rational number arithmetic"). Used in the snippets that sample, enumerate and compute exactly.
3. C. Zhang, S. Bengio, M. Hardt, B. Recht and O. Vinyals, "Understanding deep learning requires rethinking generalization", arXiv:1611.03530, <https://arxiv.org/abs/1611.03530>, accessed 2026-12-08 (abstract read). "state-of-the-art convolutional networks for image classification trained with stochastic gradient methods easily fit a random labeling of the training data"; "This phenomenon is qualitatively unaffected by explicit regularization". Used in the adaptive-singleton part and in "What such bounds do and do not explain".
4. V. Nagarajan and J. Z. Kolter, "Uniform convergence may be unable to explain generalization in deep learning", arXiv:1902.04742, <https://arxiv.org/abs/1902.04742>, accessed 2026-12-08 (abstract read). States that existing bounds "can in practice increase with the training dataset size", presents examples where "uniform convergence provably cannot 'explain generalization'", and that two-sided uniform convergence on the set of classifiers output by gradient descent "will yield only a vacuous generalization guarantee". Used in "What such bounds do and do not explain".
5. G. K. Dziugaite and D. M. Roy, "Computing Nonvacuous Generalization Bounds for Deep (Stochastic) Neural Networks with Many More Parameters than Training Data", arXiv:1703.11008, <https://arxiv.org/abs/1703.11008>, accessed 2026-12-08 (abstract read). "Logically, in order to explain generalization, we need nonvacuous bounds." Reports nonvacuous PAC-Bayes bounds for stochastic neural networks. Used in "What such bounds do and do not explain".
6. M. Belkin, D. Hsu, S. Ma and S. Mandal, "Reconciling modern machine learning practice and the bias-variance trade-off", arXiv:1812.11118, <https://arxiv.org/abs/1812.11118>, accessed 2026-12-08 (abstract read). Describes a "double descent" curve that "subsumes the textbook U-shaped bias-variance trade-off curve". Used in "What such bounds do and do not explain".
7. NumPy Developers, NumPy v2.5 Manual, accessed 2026-12-08: "Random Generator", <https://numpy.org/doc/stable/reference/random/generator.html> (`default_rng`: "Construct a new Generator with the default BitGenerator (PCG64)"; the seed is "a seed to initialize the BitGenerator"); "`numpy.random.Generator.multinomial`", <https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.multinomial.html> ("Draw samples from a multinomial distribution."); "`numpy.random.Generator.binomial`", <https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.binomial.html> ("Draw samples from a binomial distribution."). Used in the simulations (holdout part, the investigation, Problem 5).

**Secondary sources to expand with**

- Chapters 2 to 4 of source 1 are the standard textbook route through this material, in this order: ERM, finite classes, PAC learning, uniform convergence. Chapter 6 continues to VC dimension.
- The repository's own [Neural-network foundations 3](../../../tutorial/00_nn_foundations_3_generalization_and_generative_models.md), sections 1, 3, 4 and 6: population and empirical risk, capacity measures, double descent and implicit regularization for real networks.
- The repository's [Chapter 42](../../../tutorial/42_evaluation.md), sections 42.1, 42.3 and 42.4: uncertainty of a measured number, benchmarks as protocols, contamination.
- Lessons [051](../06_probability/051_sample_spaces_events_and_probability.md), [056](../06_probability/056_bernoulli_binomial_geometric_poisson_and_hypergeometric.md) and [058](../06_probability/058_concentration_and_laws_of_large_numbers.md) of this course: the union bound, the binomial distribution, and Markov's inequality with the exponential-moment lemma that this lesson cites.

**Unverified**

- W. Hoeffding, "Probability Inequalities for Sums of Bounded Random Variables", *Journal of the American Statistical Association* 58 (1963), pages 13 to 30, is the original source of the inequality. The publisher's page was requested on 2026-12-08 and refused the request (HTTP 403), so the paper was not read. The statement used in this lesson was read in source 1, Lemma 4.5, and its proof is the one in this lesson and lesson 058.
- For sources 3 to 6 only the arXiv abstract pages were read, not the full papers. Every quotation from them in this lesson is from the abstract; no number or experimental detail beyond the abstracts is claimed.
- The statements in "What is being tried in its place" that margins, weight norms, algorithmic stability and compression are used as bases for generalization bounds, and that none is an accepted complete explanation, are given as orientation from general knowledge of the field. No source was opened for them on 2026-12-08.
- The line numbers cited for `code/lab_gpt/train_gpt.py` (51 to 54, 227 to 229) were read in the working tree on 2026-12-08 and will drift if that file is edited.
