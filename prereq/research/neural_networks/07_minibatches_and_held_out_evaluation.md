# 07 — Minibatches, model selection, and held-out evaluation

<!-- steps-layer: 2026-12-08 -->

This chapter has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each numbered section is followed by a "Step by step" part that slows the section down: how to say each formula aloud, which questions to ask about it, the arithmetic by hand with one operation per step, the same thing in Python explained line by line, and a picture. The layer builds four things that the original text uses but does not spell out: the whole-dataset gradient as an average of per-example gradients (sections 2 and 3), a minibatch gradient as a noisy estimate with a spread determined by the sampling scheme (section 3), why exact empirical-loss minimisation in a fixed model class gives optimistic training loss on average (section 2), and leakage produced on purpose in three ways and then repaired (section 7). Run every snippet yourself, and write down your prediction of its output before you run it. Each snippet is complete: it can be pasted into an empty file and run alone. Where a snippet re-types a small piece of the chapter's laboratory code, the text names the file it mirrors.

## Prerequisites

Complete chapters 01–06, the probability sequence 051–058, and Python/array lessons 059–064. Read the [Adam tutorial](../../documents/02_adam/TUTORIAL.md) through its update and state-restoration derivations. We use finite probability spaces, conditional probability, Bernoulli indicators, expectation, gradients of sums, float64 arrays, and Adam's two moving averages. No normal approximation, bootstrap, statistical hypothesis test, asymptotic estimator theorem, or Bayesian posterior is assumed.

## Learning goals

Derive the relationship between per-example, minibatch, and whole-dataset mean loss. Explain which data may determine parameters, which data may choose a candidate, and which data may support a final evaluation claim. Build a training procedure that resumes exactly inside an epoch. Interpret a held-out error estimate with an explicitly conditional, fixed-sample bound. Explain what our baselines and one finite synthetic run do and do not establish.

## Mental model

**Three separate jobs.**

Imagine building a measuring instrument. Training adjusts its internal settings. Validation chooses among completed versions. Testing measures the chosen version on observations that did not inform either adjustment or choice. A test result used to change the instrument becomes development information; the original claim of independence no longer describes that workflow.

The analogy has limits. A validation set does not certify a model, and a test set is not the entire world. Both are finite observations under a sampling plan. A statistically careful experiment on a synthetic distribution can still tell us little about another distribution. The code must preserve experimental roles, while the investigator must justify that those roles fit the scientific question.

## 1. Specify a population before drawing a sample

Our **input space** is the set of allowed input pairs. Let

```text
C = {−32,…,−1,1,…,32}/32,
X = (X₁,X₂) ∈ C × C,
Y = 1 if X₁X₂ > 0, and Y = 0 otherwise.
```

There are 64 coordinate values and 4096 input pairs. Every pair has probability 1/4096 in the ideal model. Coordinates are independent and uniform; the target is determined by the pair. There are 32 positive and 32 negative coordinate values, so the positive class contains `32²+32²=2048` pairs. Thus P(Y=1)=1/2. No coordinate is zero, so the rule needs no boundary convention at zero.

This is a **data-generating distribution**: it specifies allowed examples and their probabilities. A **sample** is a finite list of draws from that distribution. A **dataset** is the stored record, including inputs, targets, identities, and provenance. Provenance means where the values came from and how they were produced. A saved seed is part of provenance, not proof that the distribution describes a real application.

The ideal mathematical sampling model draws rows independently with replacement. **With replacement** means a previously drawn input pair remains eligible. Two equal pairs are possible, even across partitions. That does not make independently drawn rows the same observation. Conversely, copying one observed row twice does not create two independent observations merely by assigning two IDs.

The executable uses Python's deterministic pseudorandom generator with declared seeds. Separate streams give a repeatable record and avoid accidentally sharing mutable generator state. They do not prove mathematical independence. The probability argument is conditional on the ideal iid model; the run is a concrete pseudorandom realization used to teach and check that model's workflow.

We reserve these roles before fitting:

| Role | Draw count | Seed | Allowed use |
| --- | ---: | ---: | --- |
| Training | 257 | 1101 | Gradients and baseline fitting |
| Validation | 257 | 2202 | One final-loss comparison among three completed candidates |
| Test | 738 | 3303 | Score the frozen selected classifier and frozen descriptive baselines |

IDs such as `train:0` and `validation:0` identify different draws. The runner checks that all three sets of draw identities are disjoint and records repeated coordinate pairs separately. It delays even generating test rows until selection is sealed. These choices make accidental reuse easier to detect; public seeds and role strings are not access-control secrets.

The original XOR laboratory fitted four fixed rows and measured those same rows. Here magnitudes vary over 4096 pairs, training sees a finite sample, and evaluation uses separate draws. This expands the experiment substantially while retaining a simple known rule. It is still an XOR-like synthetic problem, not evidence about photographs, language, label noise, or a real deployment.

### Step by step: a population, a sample, and three roles

This part slows down five things: the set `C` of coordinate values, the count of 4096 input pairs, the label rule, what "draw with replacement" means, and the three roles in the table.

**Say it aloud.**

- `C = {−32,…,−1,1,…,32}/32`. Symbol by symbol: "C is the set of the integers from minus thirty-two to thirty-two, without zero, each divided by thirty-two." By meaning: "the allowed coordinate values: sixty-four evenly spaced numbers between minus one and one, with zero left out."
- `X = (X₁,X₂) ∈ C × C`. "Capital X is the pair X one, X two, an element of C cross C." By meaning: "one input is a pair of allowed coordinates." `C × C` ("C cross C") is the set of all ordered pairs whose two entries come from `C`. A capital letter marks a random variable (lesson 053): a quantity whose value is decided by the draw.
- `Y = 1 if X₁X₂ > 0`. "Y is one if X one times X two is positive, and zero otherwise." By meaning: "the label is one when the two coordinates have the same sign."
- `P(Y=1)=1/2`. "The probability that Y equals one is one half." This is a statement about the population. Do not say "half of my training rows have label one": that is a statement about a sample, and section 1's own exercise 1 shows it is false for 257 rows.
- "iid" is read letter by letter, "i, i, d", and means "independent and identically distributed": every draw follows the same law, and knowing some draws tells you nothing about the others.

**How to think about it.**

1. What kind of object is each thing? `C` is a set of 64 numbers. `C × C` is a set of 4096 pairs. The **data-generating distribution** is a rule that gives each of the 4096 pairs the probability 1/4096. A **sample** is a list of pairs produced by using that rule several times. A **dataset** is the stored list together with its labels, row identities and the record of how it was made.
2. What is fixed and what varies? The population and the label rule are fixed for the whole chapter. The sample varies: another seed gives another 257 rows.
3. What is the smallest example? Replace `C` by `{−1, 1}`. Then `C × C` has four pairs, `(−1,−1)`, `(−1,1)`, `(1,−1)`, `(1,1)`, with labels 1, 0, 0, 1. That is the XOR table of chapter 01 with the labels of the two classes exchanged. The chapter's population is this table with 32 sizes for each sign.
4. What does "with replacement" allow? The same pair may be drawn twice. Each draw looks at the full population again, as if the pair were put back after being read.
5. What would break the independence? Copying a stored row into another role. The copy is the same observation counted twice, whatever identity string it carries.
6. What is each role allowed to do? Training rows may change parameters. Validation rows may choose among finished models. Test rows may be read once, after the choice is frozen, to measure the chosen model. The order matters: a number computed from test rows must never flow back into a choice.
7. What is it not saying? It does not say the three samples have no pair in common. It says the draws are separate draws.

**By hand, every step.**

Task A: count the population.

1. The integers from −32 to 32 are `32 + 1 + 32 = 65` integers (32 negative, zero, 32 positive).
2. Remove zero: `65 − 1 = 64` coordinate values.
3. A pair has a first and a second coordinate, each with 64 choices: `64 · 64 = 4096` pairs. (Multiplication rule for counting, lesson 019.)
4. Each pair has probability `1/4096`, because all pairs are equally likely and the probabilities sum to one.

Task B: count the pairs with label 1.

1. The product `x₁x₂` is positive in two cases: both positive, or both negative. (Sign rules, lesson 003.)
2. Both positive: 32 choices for each coordinate, `32 · 32 = 1024` pairs.
3. Both negative: `32 · 32 = 1024` pairs.
4. The two cases cannot happen together, so add: `1024 + 1024 = 2048`.
5. `P(Y=1) = 2048/4096 = 1/2`.
6. Check by a different route: the pairs with label 0 have opposite signs: `32 · 32 + 32 · 32 = 2048`, and `2048 + 2048 = 4096` accounts for every pair.

Task C: how many test rows should share an input pair with some training row, if all draws are independent?

1. Fix one test row. One particular training row has the same pair with probability `1/4096`.
2. It has a different pair with probability `1 − 1/4096 = 4095/4096`.
3. All 257 training rows differ from it with probability `(4095/4096)²⁵⁷`, because the draws are independent and probabilities of independent events multiply (lesson 052).
4. So at least one training row matches with probability `1 − (4095/4096)²⁵⁷ ≈ 0.0608`.
5. There are 738 test rows; the expected number of them with a match is `738 · 0.0608 ≈ 44.9`. (Linearity of expectation, lesson 054: the expected count is the sum of the 738 probabilities.)
6. Conclusion: dozens of equal pairs across the two roles are what independent draws produce. Their presence is not evidence of copying.

**In Python, line by line.** First the population, by plain loops with exact fractions.

<!-- run:NN07-01 -->
```python
from fractions import Fraction

C = [Fraction(k, 32) for k in range(-32, 33) if k != 0]
print("coordinate values:", len(C), " smallest:", C[0], " largest:", C[-1])
print("is 0 a coordinate value?", Fraction(0) in C)

pairs = 0
positives = 0
for x1 in C:
    for x2 in C:
        pairs = pairs + 1
        if x1 * x2 > 0:
            positives = positives + 1
print("input pairs:", pairs)
print("pairs with label 1:", positives)
print("P(Y = 1) =", Fraction(positives, pairs))
print("probability of one particular pair:", Fraction(1, pairs))

both_positive = sum(1 for x1 in C for x2 in C if x1 > 0 and x2 > 0)
both_negative = sum(1 for x1 in C for x2 in C if x1 < 0 and x2 < 0)
print("both positive:", both_positive, " both negative:", both_negative)
```

<!-- out:NN07-01 -->
```text
coordinate values: 64  smallest: -1  largest: 1
is 0 a coordinate value? False
input pairs: 4096
pairs with label 1: 2048
P(Y = 1) = 1/2
probability of one particular pair: 1/4096
both positive: 1024  both negative: 1024
```

- `C = [Fraction(k, 32) for k in range(-32, 33) if k != 0]`: `range(-32, 33)` produces the integers −32 to 32 (the end value 33 is not included). The condition `if k != 0` drops zero. Each remaining `k` becomes the exact fraction `k/32`. Say: "C is the list of k over thirty-two, for k in range minus thirty-two to thirty-three, if k is not zero."
- The two nested `for` loops visit every ordered pair. `pairs` counts the passes and `positives` counts the passes whose product is positive.
- `Fraction(positives, pairs)` reduces `2048/4096` to `1/2` exactly. No float is involved, so no rounding.
- The last three lines repeat Task B: 1024 pairs with both coordinates positive and 1024 with both negative.

Now three samples, drawn the way the laboratory draws them. This snippet mirrors `generate` in `generalization/learning.py`: one `random.Random(seed)` generator per role and two `choice` calls per row.

<!-- run:NN07-02 -->
```python
import random

C = [k / 32 for k in range(-32, 33) if k != 0]


def generate(count, seed):
    rng = random.Random(seed)
    rows = []
    for _ in range(count):
        x1 = rng.choice(C)
        x2 = rng.choice(C)
        y = 1 if x1 * x2 > 0 else 0
        rows.append((x1, x2, y))
    return rows


train = generate(257, 1101)
validation = generate(257, 2202)
test = generate(738, 3303)
for name, rows in (("training", train), ("validation", validation), ("test", test)):
    ones = sum(y for _, _, y in rows)
    distinct = len({(x1, x2) for x1, x2, _ in rows})
    print(f"{name:10s} rows {len(rows):3d}  label 1: {ones:3d}  label 0: {len(rows) - ones:3d}"
          f"  distinct input pairs: {distinct}")
print("first two training rows:", train[:2])

train_pairs = {(x1, x2) for x1, x2, _ in train}
test_pairs = {(x1, x2) for x1, x2, _ in test}
print("distinct pairs that occur in both training and test:", len(train_pairs & test_pairs))
matched = sum(1 for x1, x2, _ in test if (x1, x2) in train_pairs)
print("test rows whose pair occurs in training:", matched)
print("expected under independent draws:", round(738 * (1 - (4095 / 4096) ** 257), 1))
q = len(train_pairs) / 4096
print("given these", len(train_pairs), "training pairs: expected", round(738 * q, 1),
      " standard deviation", round((738 * q * (1 - q)) ** 0.5, 1))
```

<!-- out:NN07-02 -->
```text
training   rows 257  label 1: 126  label 0: 131  distinct input pairs: 248
validation rows 257  label 1: 135  label 0: 122  distinct input pairs: 249
test       rows 738  label 1: 378  label 0: 360  distinct input pairs: 679
first two training rows: [(0.4375, 0.65625, 1), (0.46875, -0.15625, 0)]
distinct pairs that occur in both training and test: 54
test rows whose pair occurs in training: 61
expected under independent draws: 44.9
given these 248 training pairs: expected 44.7  standard deviation 6.5
```

- `rng = random.Random(seed)`: a pseudorandom generator of the standard library, started from the integer `seed`. The same seed always gives the same sequence.
- `rng.choice(C)`: one element of `C`, each with the same chance. Calling it again can return the same element: this is drawing with replacement.
- `y = 1 if x1 * x2 > 0 else 0`: the label rule. Say: "y is one if x one times x two is greater than zero, else zero."
- `ones = sum(y for _, _, y in rows)`: adds the labels. The underscores are names for the two values that this line does not use.
- `{(x1, x2) for ...}` builds a **set**, which keeps each pair once. Its length is the number of distinct pairs. The training sample has fewer distinct pairs than rows, so some pair was drawn more than once inside one role.
- `train_pairs & test_pairs` is the intersection of two sets: the pairs present in both.
- What the output shows. The training sample has 126 rows with label 1 and 131 with label 0: not balanced, although the population is. (The laboratory's `results.json` records the same 126.) 54 distinct pairs occur in both training and test, the number that `generalization/REPORT.md` reports. 61 test rows have a pair that also occurs in training. Task C predicted 44.9 on average. The last line gives the spread of that count: once the 248 training pairs are fixed, each test row matches with probability `q = 248/4096`, so the count is binomial (lesson 056) with mean 44.7 and standard deviation `√(738·q·(1−q)) ≈ 6.5`. The observed 61 is about 2.5 standard deviations above the mean: on the high side for one seeded sample, and of the size that independent draws produce (dozens, not zero and not hundreds). Report such a count as it is; do not round it toward the prediction.

**Picture.**

![A square grid of the 4096 input pairs with the first coordinate on the horizontal axis and the second on the vertical axis. The top-right and bottom-left quadrants are shaded and marked "label 1"; the other two are white and marked "label 0". Black dots mark the 257 training draws, scattered over all four quadrants.](../../figures/NN07_population_and_sample.png)

Look first at the four quadrants: shaded means label 1 (same signs), white means label 0 (opposite signs). The horizontal axis is `x₁` and the vertical axis is `x₂`. Then look at the dots: each is one training draw. The sample covers only a small part of the grid (at most 257 of 4096 pairs), and the four quadrants do not hold equal numbers of dots. Conclude: the model is fitted on the dots and will be judged on the grid. That difference is the subject of the whole chapter.

**Common mistake.** Giving two roles the same seed. The role name is only a string; the rows come from the seed. Run it:

<!-- run:NN07-03 -->
```python
import random

C = [k / 32 for k in range(-32, 33) if k != 0]


def generate(count, seed):
    rng = random.Random(seed)
    return [(rng.choice(C), rng.choice(C)) for _ in range(count)]


train = generate(257, 1101)
wrong_validation = generate(257, 1101)
right_validation = generate(257, 2202)
print("same seed:      rows equal in the same position:",
      sum(a == b for a, b in zip(train, wrong_validation)), "of 257")
print("different seed: rows equal in the same position:",
      sum(a == b for a, b in zip(train, right_validation)), "of 257")

rng = random.Random(7)
with_replacement = [rng.choice(range(5)) for _ in range(5)]
without_replacement = rng.sample(range(5), 5)
print("five draws with replacement:   ", with_replacement)
print("five draws without replacement:", without_replacement)
```

<!-- out:NN07-03 -->
```text
same seed:      rows equal in the same position: 257 of 257
different seed: rows equal in the same position: 0 of 257
five draws with replacement:    [2, 1, 3, 0, 0]
five draws without replacement: [4, 0, 1, 3, 2]
```

With the same seed all 257 "validation" rows are the training rows. A model that memorised the training rows would then look perfect on "validation". How to notice: compare the rows of two roles position by position, or compare a hash of each dataset, before any fitting. The repair is one declared seed per role, written in the protocol (the table above: 1101, 2202, 3303). The last two printed lines show the two ways of drawing: `choice` in a loop can repeat a value, and `sample` cannot.

**Why a researcher cares.** Every result you will ever report has this structure: a population you care about, a sample you trained on, and a separate sample you measured on. In this repository, `code/03_train_tiny_gpt.py` lines 104 and 105 make the split for the small GPT: `split = int(0.9 * len(data))`, then `train, val = data[:split], data[split:]`. That is a split by position in one text, not a set of independent draws, so nearby text can be similar on both sides; [Chapter 39](../../../tutorial/39_data_engineering.md) removes exact copies across splits for that reason and says which overlaps it does not detect. [Chapter 42, section 42.4](../../../tutorial/42_evaluation.md) calls the general problem contamination. When this is misunderstood, a paper reports a "test" score that partly measures memory of the training set, and the number does not survive a new test set.

## 2. Empirical loss and population risk are different objects

For a parameter vector θ and an example (x,y), let z_θ(x) be the network logit. The predicted probability is `p_θ(x)=sigmoid(z_θ(x))`. The binary cross-entropy, or BCE, is

```text
ℓ(θ;x,y) = −y ln p_θ(x) − (1−y) ln(1−p_θ(x))
          = max(z,0) − zy + ln(1+exp(−|z|)).
```

The second expression is the stable computational form from earlier chapters. The **logit** z is a real score before the sigmoid. The classifier outputs class 1 when z≥0, including a tie at zero, and class 0 otherwise. BCE depends on confidence; classification error depends only on whether the resulting class matches the label.

For training data D with n rows, the **empirical mean loss** is

```text
L_D(θ) = (1/n) Σᵢ ℓ(θ;xᵢ,yᵢ).
```

“Empirical” means computed from the observed sample. It is a function of θ for that fixed dataset. The **population classification risk** of a fixed classifier h is

```text
R(h) = P(h(X) ≠ Y)
     = (1/4096) Σₓ∈C×C 1{h(x) ≠ y(x)}.
```

The braces in `1{condition}` describe an **indicator**: it equals one when the condition is true and zero otherwise. R(h) averages over the declared distribution; the empirical test error averages over 738 observed draws. Because our population is finite and fully known, we could enumerate exact R(h). This protocol deliberately does not use that extra information for model choice or evaluation; it teaches the held-out workflow needed when full enumeration is unavailable.

The same notation θ may refer to different statuses. Before training, θ is a parameter variable. After a particular run, its value is a fixed array. Across hypothetical training samples, the output of the training algorithm is itself random. Stating which information has already been fixed is essential when deriving an evaluation bound.

### Step by step: a loss on rows you have, a risk on rows you do not have

This part slows down the binary cross-entropy of one example, the empirical mean loss `L_D`, and population averages. Write `𝓛(θ) = E[ℓ(θ;X,Y)]` for the **population mean loss**, read "script L of theta". It averages the same loss as `L_D` over a fresh population draw. `R(h)` above is specifically a classification-error probability. Squared loss and BCE have their own `𝓛`; do not replace them by `R(h)`. Under the conditions below, exact empirical-loss minimisation makes the expected training loss no greater than the expected population loss of the fitted model.

**Say it aloud.**

- `p_θ(x) = sigmoid(z_θ(x))`. "p sub theta of x equals the sigmoid of z sub theta of x." By meaning: "the model's probability for label one is the logit pushed through the sigmoid." The sigmoid of `z` is `1/(1+e^(−z))` (chapter 01).
- `ℓ(θ;x,y) = −y ln p − (1−y) ln(1−p)`. "Ell of theta, for the example x, y, equals minus y times the natural log of p, minus the product of the quantity one minus y and the natural log of the quantity one minus p." By meaning: "the loss is minus the log of the probability that the model gave to the label that occurred." Keep `1−y` together: at `y = 0`, `p = 0.8`, the loss is `−ln(0.2) ≈ 1.609438`, rounded to six decimal places. Reading the second term as `−1−y ln(1−p)` instead gives `−1`, which cannot be a BCE loss.
- `max(z,0) − zy + ln(1+exp(−|z|))`. "The maximum of z and zero, minus z times y, plus the log of one plus e to the minus absolute value of z." This is the same number, arranged so that no large exponential is computed.
- `L_D(θ) = (1/n) Σᵢ ℓ(θ;xᵢ,yᵢ)`. "L sub D of theta equals one over n times the sum over i of the loss of example i." By meaning: "the average loss over the n stored rows."
- `R(h) = P(h(X) ≠ Y)`. "R of h equals the probability that h of X differs from Y." By meaning: "the share of the whole population that the classifier h gets wrong."
- `1{h(x) ≠ y(x)}`. "The indicator of h of x not equal to y of x": one when the classifier is wrong at x, zero when it is right.
- Do not say "the loss" without saying on which rows. "Training loss", "validation loss" and "population risk" are three different numbers.

**How to think about it.**

1. What kind of object is `ℓ`? A function that takes parameters and one labelled example and returns one nonnegative number.
2. What kind of object is `L_D`? A function of `θ` alone, once the dataset `D` is fixed. It is an average of n numbers.
3. What kind of object is `R(h)`? One number between 0 and 1 for a fixed classifier `h`. No sample appears in it.
4. What is random? Before the sample is drawn, `L_D(θ)` for a fixed `θ` is a random variable, and its expected value is the population mean loss (each term has that expected value; linearity of expectation). After fitting, `θ` depends on `D`, so that argument no longer establishes equality. Whether equality holds, and the direction of any bias, depend on the fitting rule. This is the point of the hand calculation below.
5. What would break the comparison between two models? Measuring one on training rows and the other on fresh rows.
6. What is it not saying? Lower BCE can rank two models differently from classification error (section 5). But sufficiently small mean BCE does imply small error on the same rows or distribution. Every wrong prediction gives its true label probability at most `1/2`, so its BCE is at least `ln 2`. Thus `1{wrong} ≤ BCE/ln 2`; average both sides to get `error rate ≤ mean BCE/ln 2`. For mean BCE `0.01`, the bound is `0.01/ln 2 ≈ 0.014427`. The reverse fails: a few very confident errors can make the mean BCE arbitrarily large.

**By hand, every step.**

Task A: the BCE of one example in both forms. Take the logit `z = 2` and the label `y = 1`.

1. `e^(−2) ≈ 0.135335`.
2. `p = 1/(1 + 0.135335) = 1/1.135335 ≈ 0.880797`. (Definition of the sigmoid.)
3. First form: `−y ln p − (1−y) ln(1−p) = −1 · ln 0.880797 − 0 = 0.126928`.
4. Second form: `max(2,0) = 2`; `zy = 2 · 1 = 2`; `|z| = 2`; `ln(1 + e^(−2)) = ln 1.135335 = 0.126928`.
5. Add: `2 − 2 + 0.126928 = 0.126928`. The two forms agree.
6. Same logit, label `y = 0`: second form `2 − 0 + 0.126928 = 2.126928`. A confident wrong prediction costs much more than a confident right one saves.
7. Logit `z = 0`, either label: `0 − 0 + ln(1+1) = ln 2 ≈ 0.693147`. This is the loss of "I do not know".

Task B: the empirical mean loss and the empirical error of four rows. Logits `2, 0, −1, 2` with labels `1, 1, 0, 0`.

1. Row 1: `z=2, y=1`: loss 0.126928 (Task A, step 5).
2. Row 2: `z=0, y=1`: loss 0.693147 (Task A, step 7).
3. Row 3: `z=−1, y=0`: `max(−1,0) = 0`; `zy = 0`; `ln(1+e^(−1)) = ln 1.367879 = 0.313262`. Loss 0.313262.
4. Row 4: `z=2, y=0`: loss 2.126928 (Task A, step 6).
5. Sum: `0.126928 + 0.693147 + 0.313262 + 2.126928 = 3.260265`.
6. Mean: `3.260265 / 4 = 0.815066`. This is `L_D`.
7. Classes: the rule is class 1 when `z ≥ 0`. Predictions: 1, 1, 0, 1. Labels: 1, 1, 0, 0. One row is wrong.
8. Empirical error: `1/4`. The mean loss, 0.815, is above `ln 2` although three of four rows are classified correctly: one confident error dominates the average.

Task C: why the training loss is too small on average. The smallest model that can be fitted: one number `c`, fitted to two draws.

- The world: a random variable `X` that is 0 or 2 with probability 1/2 each (the coin of lesson 055). Its mean is 1 and its variance is 1.
- The loss of a constant prediction `c` on an observation `x`: `(x − c)²`.
- The fitting rule: `c` is the mean of the two training draws. That choice minimises the training loss (lesson 013, completing the square).
- The population mean squared loss of a fixed `c` (also called its squared-loss risk): `𝓛(c) = E[(X − c)²] = ½(0 − c)² + ½(2 − c)² = c² − 2c + 2 = 1 + (c − 1)²`. The best possible value is 1, at `c = 1`.

1. There are four equally likely training samples: `(0,0)`, `(0,2)`, `(2,0)`, `(2,2)`.
2. Sample `(0,0)`: fitted `c = 0`. Training loss: `[(0−0)² + (0−0)²]/2 = 0`. Risk: `1 + (0−1)² = 2`.
3. Sample `(0,2)`: fitted `c = 1`. Training loss: `[(0−1)² + (2−1)²]/2 = 1`. Risk: `1 + 0 = 1`.
4. Sample `(2,0)`: the same as step 3: training loss 1, risk 1.
5. Sample `(2,2)`: fitted `c = 2`. Training loss 0. Risk: `1 + (2−1)² = 2`.
6. Expected training loss: `(0 + 1 + 1 + 0)/4 = 1/2`.
7. Expected risk of the fitted model: `(2 + 1 + 1 + 2)/4 = 3/2`.
8. Put the three numbers in order: `1/2 < 1 < 3/2`. The training loss is on average below the risk of the best possible constant, and the fitted model's risk is on average above it.
9. Where the gap comes from: in steps 2 and 5 the fitted `c` sits exactly on the training values, so the training loss is 0, while fresh draws land 2 away half the time. The fit used up the very deviations that the loss is supposed to measure.

The general statement, with its reason. Fix a model class before sampling, use iid training rows, and use the same loss in `L_D` and `𝓛`, with finite expectations. Suppose `θ̂` is an exact minimiser of `L_D` in that class, and `θ*` minimises `𝓛` there. For every dataset, `L_D(θ̂) ≤ L_D(θ*)`, by minimisation. Taking expectations over datasets gives `E_D[L_D(θ̂)] ≤ 𝓛(θ*)`: `θ*` is fixed independently of the rows. For every fitted `θ̂`, `𝓛(θ*) ≤ 𝓛(θ̂)`, by population minimisation. Taking expectations again gives `E_D[L_D(θ̂)] ≤ 𝓛(θ*) ≤ E_D[𝓛(θ̂)]`. This is downward bias in expectation, possibly zero; it is not an inequality for every realised dataset. **Bias** here is `E_D[L_D(θ̂) − 𝓛(θ̂)]`. Merely choosing parameters from the same rows is insufficient.

For a counterexample, keep Task C's population and samples but choose `c = 2 − mean(sample)`. The four samples give training losses `4, 1, 1, 4` and population squared losses `2, 1, 1, 2`. Their averages are `5/2` and `3/2`: the training loss is biased upward. This rule is not an empirical minimiser. A fresh evaluation sample independent of fitting does have expected mean loss `𝓛(θ̂)`, conditional on the fitted model. Approximate neural-network training is not covered by the exact-minimiser proof; measure its generalisation separately.

**In Python, line by line.** The two forms of BCE, and why the second exists.

<!-- run:NN07-04 -->
```python
import math


def bce_textbook(z, y):
    p = 1 / (1 + math.exp(-z))
    return -y * math.log(p) - (1 - y) * math.log(1 - p)


def bce_stable(z, y):
    return max(z, 0) - z * y + math.log1p(math.exp(-abs(z)))


rows = [(2, 1), (0, 1), (-1, 0), (2, 0)]
total = 0.0
errors = 0
for z, y in rows:
    loss = bce_stable(z, y)
    predicted = 1 if z >= 0 else 0
    total = total + loss
    errors = errors + (predicted != y)
    print(f"z = {z:2d}  y = {y}  textbook {bce_textbook(z, y):.6f}  stable {loss:.6f}  class {predicted}")
print(f"empirical mean loss = {total / len(rows):.6f}")
print("empirical error =", errors, "/", len(rows))

for z in (-800, 800):
    try:
        print("textbook at z =", z, ":", bce_textbook(z, 0))
    except (OverflowError, ValueError) as e:
        print("textbook at z =", z, "->", type(e).__name__ + ":", e)
    print("stable   at z =", z, ":", bce_stable(z, 0))
```

<!-- out:NN07-04 -->
```text
z =  2  y = 1  textbook 0.126928  stable 0.126928  class 1
z =  0  y = 1  textbook 0.693147  stable 0.693147  class 1
z = -1  y = 0  textbook 0.313262  stable 0.313262  class 0
z =  2  y = 0  textbook 2.126928  stable 2.126928  class 1
empirical mean loss = 0.815066
empirical error = 1 / 4
textbook at z = -800 -> OverflowError: math range error
stable   at z = -800 : 0.0
textbook at z = 800 -> ValueError: math domain error
stable   at z = 800 : 800.0
```

- `bce_textbook` computes `p` first and then two logarithms. `bce_stable` is the second expression of the section. `math.log1p(t)` returns `ln(1+t)` accurately when `t` is tiny.
- The loop reproduces Task B row by row. `errors + (predicted != y)` adds `True` as 1 and `False` as 0.
- The last loop shows why the stable form is used. At `z = −800` the textbook form needs `e^800`, which is larger than the largest float, and Python raises `OverflowError`. At `z = 800` the sigmoid rounds to exactly 1.0, `1 − p` is 0.0, and `math.log(0.0)` raises `ValueError`. The stable form returns the correct values, 0 and 800, in both cases.

Task C by exact enumeration, so that no step rests on trust:

<!-- run:NN07-05 -->
```python
from fractions import Fraction
from itertools import product

values = [Fraction(0), Fraction(2)]


def risk(c):
    return sum((x - c) ** 2 for x in values) / len(values)


train_losses = []
risks = []
for sample in product(values, repeat=2):
    c = sum(sample) / len(sample)
    train_loss = sum((x - c) ** 2 for x in sample) / len(sample)
    train_losses.append(train_loss)
    risks.append(risk(c))
    print("sample", tuple(int(x) for x in sample), " fitted c =", c, " training loss =", train_loss,
          " risk of fitted c =", risk(c))
print("expected training loss      =", sum(train_losses) / 4)
print("best possible risk (c = 1)  =", risk(Fraction(1)))
print("expected risk of the fit    =", sum(risks) / 4)
```

<!-- out:NN07-05 -->
```text
sample (0, 0)  fitted c = 0  training loss = 0  risk of fitted c = 2
sample (0, 2)  fitted c = 1  training loss = 1  risk of fitted c = 1
sample (2, 0)  fitted c = 1  training loss = 1  risk of fitted c = 1
sample (2, 2)  fitted c = 2  training loss = 0  risk of fitted c = 2
expected training loss      = 1/2
best possible risk (c = 1)  = 1
expected risk of the fit    = 3/2
```

- `product(values, repeat=2)` yields the four ordered samples `(0,0)`, `(0,2)`, `(2,0)`, `(2,2)`.
- `c = sum(sample) / len(sample)` is the fit: the mean of the two draws, an exact `Fraction`.
- `risk(c)` averages `(x − c)²` over the two population values, each with weight 1/2.
- The three last lines are the ordering `1/2 < 1 < 3/2` of step 8.

Now the same effect in a neural network, produced on purpose. The snippet trains a 2–16–1 tanh network by whole-dataset gradient descent on only 24 rows of the chapter's population. Each label is flipped with probability 0.15, so memorising label noise can harm predictions on fresh rows. This seeded training sample has three flipped labels, at zero-based positions 5, 20 and 21: `3/24 = 1/8 = 0.125`, or 12.5 percent. A flip probability is not an exact sample fraction. The snippet measures the mean BCE on those 24 rows and on 2000 fresh rows drawn with the same flip probability. The forward and reverse formulas are those of `arrays/network.py`, re-typed.

<!-- run:NN07-06 -->
```python
import math
import random

import numpy as np

C = [k / 32 for k in range(-32, 33) if k != 0]


def draw(count, seed, flip):
    rng = random.Random(seed)
    x = np.array([[rng.choice(C), rng.choice(C)] for _ in range(count)])
    y = (x[:, 0] * x[:, 1] > 0).astype(float)
    for i in range(count):
        if rng.random() < flip:
            y[i] = 1 - y[i]
    return x, y


def bce(z, y):
    return np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))


x_train, y_train = draw(24, 1, 0.15)
x_fresh, y_fresh = draw(2000, 2, 0.15)
rng = np.random.default_rng(0)
hidden = 16
W1 = rng.uniform(-1, 1, (2, hidden)) * 2
b1 = np.zeros(hidden)
W2 = rng.uniform(-1, 1, hidden) / math.sqrt(hidden)
b2 = 0.0
rate = 0.5

print(" step  training loss  fresh-row loss  training error  fresh-row error")
for step in range(6001):
    h = np.tanh(x_train @ W1 + b1)
    z = h @ W2 + b2
    if step in (0, 50, 100, 200, 400, 800, 1500, 3000, 6000):
        z_fresh = np.tanh(x_fresh @ W1 + b1) @ W2 + b2
        print(f"{step:5d}  {bce(z, y_train).mean():13.4f}  {bce(z_fresh, y_fresh).mean():14.4f}"
              f"  {((z >= 0) != y_train).mean():14.3f}  {((z_fresh >= 0) != y_fresh).mean():15.3f}")
    d = (1 / (1 + np.exp(-z)) - y_train) / len(y_train)
    grad_W2 = h.T @ d
    grad_b2 = d.sum()
    dh = np.outer(d, W2) * (1 - h * h)
    grad_W1 = x_train.T @ dh
    grad_b1 = dh.sum(axis=0)
    W1 -= rate * grad_W1
    b1 -= rate * grad_b1
    W2 -= rate * grad_W2
    b2 -= rate * grad_b2
```

<!-- out:NN07-06 -->
```text
 step  training loss  fresh-row loss  training error  fresh-row error
    0         0.6847          0.6970           0.417            0.489
   50         0.5861          0.6362           0.292            0.398
  100         0.4271          0.5225           0.125            0.247
  200         0.2706          0.5547           0.125            0.258
  400         0.1725          0.6718           0.083            0.259
  800         0.1074          0.8583           0.083            0.237
 1500         0.0713          1.0642           0.000            0.234
 3000         0.0391          1.3499           0.000            0.259
 6000         0.0096          1.7702           0.000            0.295
```

- `draw` mirrors `generate` and then flips each label with probability `flip`. The flipped labels are noise: no rule can predict them.
- `h = np.tanh(x_train @ W1 + b1)`: the hidden activations, shape `(24, 16)`. `z = h @ W2 + b2`: 24 logits.
- `d = (sigmoid(z) − y) / 24`: the derivative of the mean loss with respect to each logit. The division by the number of rows happens here, once (section 3).
- `grad_W2 = h.T @ d`, `grad_b2 = d.sum()`: the output layer's derivatives. `dh = np.outer(d, W2) * (1 - h * h)`: back through the output weights and the tanh slope `1 − h²`. `grad_W1 = x_train.T @ dh`, `grad_b1 = dh.sum(axis=0)`: the first layer's derivatives.
- The four `-=` lines are one gradient-descent step with rate 0.5.
- What the output shows. The training loss falls at every printed step, from 0.68 to below 0.01, and the training error reaches 0: the network has memorised all 24 rows, flipped labels included. The fresh-row loss falls only until a little after step 100 (0.52) and then rises to 1.77, more than twice its starting value. At the printed checkpoints from step 100 onward, fresh-row error ranges from 0.234 to 0.295. The earlier printed values are 0.489 at step 0 and 0.398 at step 50; the output does not bound unprinted intermediate steps. At step 6000 the training loss says "nearly perfect" and the fresh rows say "worse than at step 100".

**Picture.**

![Two curves against the gradient-descent step on a logarithmic horizontal axis. The solid curve, the loss on the 24 training rows, falls steadily toward zero. The dashed curve, the loss on 2000 fresh rows, falls until about step 120, where a circle marks its minimum, and then rises above its starting value. A dotted horizontal line marks ln 2.](../../figures/NN07_overfit_curves.png)

Look first at the left edge: both curves start near `ln 2 ≈ 0.693` (the dotted line), the loss of a model that knows nothing. Follow the solid curve (training rows): it only goes down. Follow the dashed curve (fresh rows): it goes down, turns at the marked point, and climbs. The horizontal axis is the step on a logarithmic scale and the vertical axis is the mean BCE. Conclude: the vertical distance between the curves is the amount by which the training loss flatters the model, and it grows as training continues. This growing gap is called **overfitting**: the fit follows the particular rows, noise included, at the expense of the population.

**Common mistake.** Reporting the error on the training rows as the model's error. A classifier that stores the training rows and answers from the nearest stored row has training error zero when no identical training inputs have conflicting labels, as in this generated sample:

<!-- run:NN07-07 -->
```python
import numpy as np

rng = np.random.default_rng(0)
x_train = rng.standard_normal((200, 2))
y_train = rng.integers(0, 2, 200)
x_fresh = rng.standard_normal((2000, 2))
y_fresh = rng.integers(0, 2, 2000)


def nearest_row_label(x_known, y_known, x_new):
    squared_distances = ((x_new[:, None, :] - x_known[None, :, :]) ** 2).sum(axis=2)
    return y_known[squared_distances.argmin(axis=1)]


print("labels are coin flips: no rule can do better than error 0.5")
print("error on the training rows:", (nearest_row_label(x_train, y_train, x_train) != y_train).mean())
print("error on fresh rows:       ", (nearest_row_label(x_train, y_train, x_fresh) != y_fresh).mean())

repeated = np.array([[0.0, 0.0], [0.0, 0.0]])
conflicting = np.array([0, 1])
predicted = nearest_row_label(repeated, conflicting, repeated)
print("identical inputs, conflicting labels: predictions", predicted.tolist(),
      "error", (predicted != conflicting).mean())
```

<!-- out:NN07-07 -->
```text
labels are coin flips: no rule can do better than error 0.5
error on the training rows: 0.0
error on fresh rows:        0.5075
identical inputs, conflicting labels: predictions [0, 0] error 0.5
```

The labels in the first experiment are independent fair coin flips, so any classifier fixed before a fresh draw has population error 0.5. In the final two-row example, both queries have distance zero to both stored rows; `argmin` chooses the first, giving predictions `[0, 0]` and error `1/2`. Any deterministic input-only classifier must predict the same label for identical inputs. In the first experiment, the stored-row classifier reports 0.0 on its training rows and about 0.5 on fresh rows. How to notice the mistake in your own work: ask of every reported number "were these rows used to fit or choose anything?". The repair is to measure on rows that were not. (`x_new[:, None, :] - x_known[None, :, :]` subtracts every known row from every new row by broadcasting, lesson 062; the result has shape `(new rows, known rows, 2)`.)

**Why a researcher cares.** `code/03_train_tiny_gpt.py` prints both numbers on one line (line 151: `train {loss.item():.3f}  val {vl:.3f}`), and keeps the parameters with the lowest validation loss (lines 149 to 150, restored at line 154). The gap between the two printed columns is this section's picture. [Chapter 42, section 42.1](../../../tutorial/42_evaluation.md) begins from the same question, "what are we measuring, and how uncertain is it?". A researcher who reads only the training column will keep training a model that is getting worse, and a researcher who reports it will publish a number that nobody can reproduce on new data.

## 3. Derive minibatch normalization before coding it

A **minibatch** B is a subset of training indices used for one gradient update. Its mean loss is

```text
L_B(θ) = (1/|B|) Σᵢ∈B ℓᵢ(θ),
∇L_B(θ) = (1/|B|) Σᵢ∈B ∇ℓᵢ(θ).
```

Here |B| means the number of rows in B. An **epoch** visits every training row once in our without-replacement shuffled schedule. A **step** performs one parameter update. These are different counting units: 257 rows at batch size 32 require eight full batches and one final batch of size one, hence nine updates per epoch and 540 updates in 60 epochs.

Partition a fixed dataset into disjoint nonempty batches B₁,…,B_k. At the same parameter vector θ,

```text
L_D(θ) = Σⱼ (|Bⱼ|/n) L_Bⱼ(θ),
∇L_D(θ) = Σⱼ (|Bⱼ|/n) ∇L_Bⱼ(θ).
```

Proof: substitute each batch mean, cancel |B_j|, and regroup the sum over the complete disjoint index set. Differentiate the finite sum for the second identity. It is the row counts, not the number of batches, that determine weights.

For batch sizes 3,3,1 and batch mean losses 1,2,4, the dataset mean is

```text
(3·1 + 3·2 + 1·4)/7 = 13/7,
```

whereas the unweighted mean of batch means is `(1+2+4)/3=7/3`. The single row would receive one-third of the weight instead of one-seventh. The same error changes gradients. If one gradient coordinate has batch means 1,−1,7, its whole-dataset value is `(3−3+7)/7=1`; the unweighted mean gives 7/3.

For one batch with m rows, the BCE derivative at logits is

```text
∂L_B/∂zᵢ = (sigmoid(zᵢ)−yᵢ)/m.
```

The delivered tape obtains this factor from the mean operation. The bias gradient sums these already divided quantities. Do not divide the bias gradient again. Do not divide a one-row batch by 32. That would silently replace the specified batch mean by another objective scaling.

Every batch mean supplies one Adam update in this protocol. The one-row batch therefore makes a full update, which may be noisy. We do not claim this weighting is optimal. Keeping the final batch exposes the normalization and accounting issues explicitly. Dropping it would change both which examples contribute and the declared update budget.

### Step by step: per-example gradients, their average, and a minibatch as an estimate of it

This is the longest part of the layer. It builds, in order: (a) the gradient of one example; (b) the whole-dataset gradient as the average of the per-example gradients, by hand for four examples; (c) the batch identity of the section, with its proof slowed down; (d) an epoch, a shuffle and a short last batch, traced row by row; (e) a randomly drawn minibatch as an estimate of the whole-dataset gradient: at fixed parameters independent of the sample, its mean is the whole-dataset gradient; independent draws with replacement give spread σ/√m, and a subset needs the finite-population correction; (f) the measurement that confirms (e).

**Say it aloud.**

- `L_B(θ) = (1/|B|) Σᵢ∈B ℓᵢ(θ)`. Symbol by symbol: "L sub B of theta equals one over the size of B times the sum, over i in B, of ell sub i of theta." By meaning: "the batch loss is the average loss of the rows in the batch." `|B|` is read "the size of B" or "the number of rows in B"; the bars here count members of a set and are not an absolute value.
- `∇L_B(θ) = (1/|B|) Σᵢ∈B ∇ℓᵢ(θ)`. "The gradient of L sub B at theta equals one over the size of B times the sum over i in B of the gradient of ell sub i at theta." By meaning: "the batch gradient is the average of the per-example gradients of its rows."
- `L_D(θ) = Σⱼ (|Bⱼ|/n) L_Bⱼ(θ)`. "L sub D of theta equals the sum over j of the size of B sub j over n, times L sub B sub j of theta." By meaning: "the dataset loss is the weighted average of the batch losses, each weighted by its share of the rows."
- `∂L_B/∂zᵢ = (sigmoid(zᵢ)−yᵢ)/m`. "The partial derivative of L sub B with respect to z sub i equals sigmoid of z sub i minus y sub i, over m." By meaning: "the batch loss changes with logit i at the rate probability minus label, divided by the number of rows in this batch."
- Words. A **step** is one parameter update. An **epoch** is one pass in which every training row is used once. Say "nine steps per epoch", not "nine epochs". A **minibatch** (or **batch**) is the group of rows used for one step. **Full batch** means the batch is the whole training set.
- Do not say "the gradient" without saying of which loss: "the gradient of the batch mean" and "the gradient of the dataset mean" are different vectors.

**How to think about it.**

1. What kind of object is `∇ℓᵢ(θ)`? A vector with one entry per parameter: the gradient of example i's loss. Every example has its own.
2. What kind of object is `∇L_D(θ)`? One vector of the same shape: the average of the n per-example vectors.
3. What is fixed and what varies? In every identity of this section the parameters `θ` are fixed. The rows vary.
4. Why use a batch at all? The whole-dataset gradient costs n per-example gradients for one step. A batch of m rows costs m. The question is what is lost, and the answer is in part (e): accuracy of the direction, in a measurable amount.
5. What is random about a minibatch gradient? Only the choice of rows. For a fixed `θ` and a fixed dataset, the per-example gradients are n fixed vectors. Drawing a batch means drawing m of them.
6. What would break "the batch gradient estimates the dataset gradient"? Batches that are not drawn uniformly (for example rows sorted by label, so that a batch holds one class only), or dividing by the wrong count.
7. What is it not saying? It does not say that many small steps equal one large step. Section 4 shows that they differ.

**By hand, every step.**

Task A: per-example gradients for four examples. To keep the arithmetic exact, use the smallest model with a weight and a bias, `z = wx + b` with one input coordinate, at the parameter values `w = 0`, `b = 0`. The four rows `(x, y)` are `(1, 1)`, `(2, 1)`, `(−1, 0)`, `(3, 0)`.

What may be assumed (chapter 02 and chapter 06): for BCE with a sigmoid, `∂ℓ/∂z = p − y`; and `∂z/∂w = x`, `∂z/∂b = 1`. The chain rule (lesson 046) gives `∂ℓ/∂w = (p − y)·x` and `∂ℓ/∂b = (p − y)·1`.

1. Logits: `z = 0·x + 0 = 0` for every row.
2. Probabilities: `p = sigmoid(0) = 1/2` for every row.
3. Row 1, `(1, 1)`: `p − y = 1/2 − 1 = −1/2`. `∂ℓ₁/∂w = (−1/2)·1 = −1/2`. `∂ℓ₁/∂b = −1/2`.
4. Row 2, `(2, 1)`: `p − y = −1/2`. `∂ℓ₂/∂w = (−1/2)·2 = −1`. `∂ℓ₂/∂b = −1/2`.
5. Row 3, `(−1, 0)`: `p − y = 1/2 − 0 = 1/2`. `∂ℓ₃/∂w = (1/2)·(−1) = −1/2`. `∂ℓ₃/∂b = 1/2`.
6. Row 4, `(3, 0)`: `p − y = 1/2`. `∂ℓ₄/∂w = (1/2)·3 = 3/2`. `∂ℓ₄/∂b = 1/2`.
7. The four per-example gradients, as vectors `(∂/∂w, ∂/∂b)`: `(−1/2, −1/2)`, `(−1, −1/2)`, `(−1/2, 1/2)`, `(3/2, 1/2)`.
8. Sum of the weight entries: `−1/2 − 1 − 1/2 + 3/2 = −1/2`.
9. Divide by `n = 4`: `∂L_D/∂w = −1/8`.
10. Sum of the bias entries: `−1/2 − 1/2 + 1/2 + 1/2 = 0`. Divide by 4: `∂L_D/∂b = 0`.
11. The whole-dataset gradient is `(−1/8, 0)`. It is the average of the four vectors of step 7.
12. Check by a different route, the form the code uses: first divide each `p − y` by `n`: `d = (−1/8, −1/8, 1/8, 1/8)`. Then `∂L_D/∂w = Σ dᵢxᵢ = (−1/8)(1) + (−1/8)(2) + (1/8)(−1) + (1/8)(3) = −1/8 − 2/8 − 1/8 + 3/8 = −1/8`, and `∂L_D/∂b = Σ dᵢ = 0`. The same. The division by n was done once, inside `d`, and the bias gradient is a plain sum of `d`: this is the section's warning "do not divide the bias gradient again".

Why the gradient of a mean is the mean of the gradients (used in step 9): the derivative of a finite sum is the sum of the derivatives, and a constant factor `1/n` passes through a derivative (lesson 039). No approximation is involved.

Task B: the batch identity, proof slowed down.

- What is to be shown: `L_D(θ) = Σⱼ (|Bⱼ|/n) L_Bⱼ(θ)` at one fixed `θ`.
- What may be assumed: the batches `B₁,…,B_k` are disjoint (no row in two batches), nonempty, and together contain every row exactly once; the definitions of `L_D` and `L_B`.

1. `L_Bⱼ = (1/|Bⱼ|) Σᵢ∈Bⱼ ℓᵢ`. (Definition of the batch mean.)
2. Multiply both sides by `|Bⱼ|/n`: `(|Bⱼ|/n) L_Bⱼ = (|Bⱼ|/n)(1/|Bⱼ|) Σᵢ∈Bⱼ ℓᵢ`.
3. Cancel `|Bⱼ|`, which is not zero because the batch is nonempty: `(|Bⱼ|/n) L_Bⱼ = (1/n) Σᵢ∈Bⱼ ℓᵢ`.
4. Add over all batches j: `Σⱼ (|Bⱼ|/n) L_Bⱼ = (1/n) Σⱼ Σᵢ∈Bⱼ ℓᵢ`.
5. The double sum visits every row exactly once, because the batches are disjoint and cover the dataset: `Σⱼ Σᵢ∈Bⱼ ℓᵢ = Σᵢ ℓᵢ`.
6. So the right side is `(1/n) Σᵢ ℓᵢ = L_D`. (Definition of the dataset mean.)
7. Differentiate both sides with respect to `θ`: a finite weighted sum of functions has as its gradient the same weighted sum of gradients. This gives the second identity.

Where each hypothesis is used: "nonempty" in step 3; "disjoint and covering" in step 5; "one fixed θ" everywhere, because every `ℓᵢ` is evaluated at the same parameters.

Numbers: batch sizes 3, 3, 1 with batch means 1, 2, 4. Weights `3/7, 3/7, 1/7`. Weighted: `3/7 + 6/7 + 4/7 = 13/7 ≈ 1.857`. Unweighted: `(1 + 2 + 4)/3 = 7/3 ≈ 2.333`. In the unweighted version the single row of the last batch counts as much as three rows.

Task C: count steps. For 257 rows and batch size 32:

1. `257 ÷ 32 = 8` remainder `1`, because `8 · 32 = 256` and `257 − 256 = 1`.
2. Eight full batches use 256 rows. One row remains and forms a ninth batch of size 1.
3. Steps per epoch: `8 + 1 = 9`. In general: the ceiling of `n/m`, the smallest integer that is at least `n/m`. In integer arithmetic: `(n + m − 1) // m = (257 + 31) // 32 = 288 // 32 = 9`.
4. Steps in 60 epochs: `60 · 9 = 540`.
5. Check: rows used in one epoch: `8 · 32 + 1 = 257`. Every row once.

Task D: a random batch as an estimate. Keep the four weight-gradient numbers of Task A: `g₁ = −1/2`, `g₂ = −1`, `g₃ = −1/2`, `g₄ = 3/2`, with average `ḡ = −1/8` (the whole-dataset gradient). Draw a batch of `m = 2` different rows, every pair of rows equally likely. There are `4·3/2 = 6` pairs (lesson 019).

1. Rows 1, 2: batch gradient `(−1/2 − 1)/2 = −3/4`.
2. Rows 1, 3: `(−1/2 − 1/2)/2 = −1/2`.
3. Rows 1, 4: `(−1/2 + 3/2)/2 = 1/2`.
4. Rows 2, 3: `(−1 − 1/2)/2 = −3/4`.
5. Rows 2, 4: `(−1 + 3/2)/2 = 1/4`.
6. Rows 3, 4: `(−1/2 + 3/2)/2 = 1/2`.
7. Average of the six batch gradients: `(−3/4 − 1/2 + 1/2 − 3/4 + 1/4 + 1/2)/6 = (−3/4)/6 = −1/8`.
8. That equals `ḡ`. The batch gradient is wrong every single time (no batch gives −1/8), and right on average. An estimate whose expected value equals the target is called **unbiased**.
9. Spread of one example: deviations from `ḡ`: `−1/2 + 1/8 = −3/8`, `−1 + 1/8 = −7/8`, `−3/8`, `3/2 + 1/8 = 13/8`. Squares: `9/64, 49/64, 9/64, 169/64`. Sum: `236/64`. Mean: `σ² = 236/256 = 59/64`. So `σ = √(59/64) ≈ 0.960`.
10. Spread of the six batch gradients: deviations from `−1/8`: `−5/8, −3/8, 5/8, −5/8, 3/8, 5/8`. Squares: `25/64, 9/64, 25/64, 25/64, 9/64, 25/64`. Sum: `118/64`. Mean: `118/384 = 59/192`. Standard deviation: `√(59/192) ≈ 0.554`.
11. The batch of two has a smaller spread than one example: 0.554 against 0.960.

Task E: derive the rule for the spread. Two sampling schemes must be kept apart.

Scheme 1, **with replacement**: the m rows of a batch are drawn independently, each uniformly from the n rows (a row can appear twice in a batch). Let `I₁,…,I_m` be the drawn indices and `G_k = g_{I_k}` the gradient of the k-th drawn row.

- What is to be shown: `E[batch mean] = ḡ` and `Var(batch mean) = σ²/m`, where `σ² = (1/n)Σᵢ(gᵢ − ḡ)²`.
- What may be assumed: each `I_k` is uniform on the n rows; the draws are independent; linearity of expectation (lesson 054); the variance rules of lesson 055: `Var(aX) = a²Var(X)`, and the variance of a sum of independent variables is the sum of their variances.

1. `E[G_k] = Σᵢ (1/n) gᵢ = ḡ`. (Definition of expectation; each row has probability 1/n.)
2. The batch mean is `M = (1/m)(G₁ + ⋯ + G_m)`.
3. `E[M] = (1/m)(E[G₁] + ⋯ + E[G_m])`. (Linearity. No independence is needed for this step.)
4. `E[M] = (1/m)(m·ḡ) = ḡ`. (Step 1, m times.) The batch gradient is unbiased.
5. `Var(G_k) = Σᵢ (1/n)(gᵢ − ḡ)² = σ²`. (Definition of variance.)
6. `Var(G₁ + ⋯ + G_m) = Var(G₁) + ⋯ + Var(G_m) = mσ²`. (Variances of independent variables add. This is the step that uses independence.)
7. `Var(M) = Var((1/m)(G₁ + ⋯ + G_m)) = (1/m²)·mσ²`. (Scaling rule with `a = 1/m`.)
8. `Var(M) = σ²/m`.
9. Standard deviation of the batch mean: `σ/√m`. (Square root of step 8.)

Read step 9 as a law of cost: to halve the noise of the gradient you need four times the rows per step; to cut it by ten you need a hundred times. This is the "variance of a mean" rule of [lesson 055](../../lessons/06_probability/055_variance_covariance_and_correlation.md) (section "An independent average has a smaller model variance"), applied to gradients; [lesson 058](../../lessons/06_probability/058_concentration_and_laws_of_large_numbers.md) turns it into a statement about probabilities (the weak law of large numbers).

Check with the four numbers: `σ²/m = (59/64)/2 = 59/128`. The snippet below enumerates all `4·4 = 16` ordered pairs drawn with replacement and gets exactly `59/128`.

Scheme 2, **without replacement**: the batch is m different rows (as in Task D and in a shuffled epoch). The draws are then not independent: after row 4 is taken, it cannot be taken again. Step 6 fails, and the covariance terms must be kept.

Assume `n > 1` and `1 ≤ m ≤ n`. View the batch as the first m positions of a uniformly random permutation of all n row indices. Every ordered list of m distinct indices has exactly `(n−m)!` completions to a full permutation, so each list is equally likely. In particular, any two different positions contain each ordered pair of distinct indices with probability `1/[n(n−1)]`. Their joint distribution does not depend on how many later positions we keep. We can therefore find their covariance from the full permutation (`m = n`), then use that same covariance for a smaller batch. For `n = m = 1`, the only row is fixed and the variance is zero; do not use a formula with denominator `n−1` there.

1. For two different positions k and l, let `c = Cov(G_k, G_l)`. By symmetry every pair of positions has the same covariance, because every ordered pair of different rows is equally likely.
2. Take the extreme case `m = n`: the batch is the whole dataset, in some order. Its sum is `g₁ + ⋯ + g_n` whatever the order: a constant. The variance of a constant is 0.
3. Expand that variance with the rule of lesson 055 for a sum of dependent variables: `0 = n·σ² + n(n−1)·c`. (n variances and `n(n−1)` ordered pairs of covariances.)
4. Solve: `c = −σ²/(n−1)`. The covariance is negative: taking a row with a high gradient leaves lower ones behind.
5. For a batch of m: `Var(G₁ + ⋯ + G_m) = mσ² + m(m−1)c = mσ² − m(m−1)σ²/(n−1)`.
6. Factor: `= mσ²·[1 − (m−1)/(n−1)] = mσ²·(n−m)/(n−1)`.
7. Divide by `m²`: `Var(M) = (σ²/m)·(n−m)/(n−1)`.
8. Check with Task D: `(59/64)/2 · (4−2)/(4−1) = (59/128)·(2/3) = 59/192`. This matches step 10 of Task D.
9. Check the two ends: `m = 1` gives `σ²` (one row). `m = n` gives 0 (the full batch has no sampling noise).

The mean is `ḡ` in this scheme too, at a parameter vector fixed independently of the shuffle: linearity applies, and each position of the shuffle is uniform over the rows. This is an expectation before observing the shuffle. After earlier batches have changed the parameters, conditioning on that history also restricts the remaining rows. For two fixed scalar gradients `0, 2`, the next gradient after observing `0` first is certainly `2`, not the whole-dataset mean `1`. Uniform shuffle positions alone do not prove conditional unbiasedness for successive training updates. The factor `(n−m)/(n−1)` is called the finite-population correction. When the batch is a small part of the dataset the correction is close to 1, so `σ/√m` is an approximation. At `m = n`, the correction gives zero noise.

For a gradient vector with several parameters, apply the rule to each coordinate and add: the expected squared distance `E‖M − ḡ‖²` is `(1/m)` times the average squared distance of one per-example gradient from `ḡ` (times the correction factor in scheme 2). The measurement below uses this form.

**In Python, line by line.** Task A, first with exact fractions and a loop, then in NumPy in the form the laboratory's affine baseline uses (`generalization/baselines.py`: `d = (sigmoid(z) − y)/m`, `∇w = Xᵀd`, `∂L/∂b = Σ dᵢ`).

<!-- run:NN07-08 -->
```python
from fractions import Fraction

import numpy as np

rows = [(1, 1), (2, 1), (-1, 0), (3, 0)]
w, b = Fraction(0), Fraction(0)
p = Fraction(1, 2)          # sigmoid(0), exactly

per_example = []
for i, (x, y) in enumerate(rows, start=1):
    z = w * x + b
    assert z == 0
    grad_w = (p - y) * x
    grad_b = (p - y) * 1
    per_example.append((grad_w, grad_b))
    print(f"row {i}: x = {x:2d}  y = {y}  p - y = {str(p - y):>4}  dl/dw = {str(grad_w):>4}  dl/db = {str(grad_b):>4}")
n = len(rows)
full_w = sum(g[0] for g in per_example) / n
full_b = sum(g[1] for g in per_example) / n
print("whole-dataset gradient: dL/dw =", full_w, "  dL/db =", full_b)

X = np.array([[1.0], [2.0], [-1.0], [3.0]])
y = np.array([1.0, 1.0, 0.0, 0.0])
z = X @ np.array([0.0]) + 0.0
d = (1 / (1 + np.exp(-z)) - y) / n
print("d =", d, " shape", d.shape)
print("X.T @ d =", X.T @ d, "  d.sum() =", d.sum())
print("dividing the bias gradient again (wrong):", d.sum() / n, " dividing X.T @ d again (wrong):", (X.T @ d) / n)
```

<!-- out:NN07-08 -->
```text
row 1: x =  1  y = 1  p - y = -1/2  dl/dw = -1/2  dl/db = -1/2
row 2: x =  2  y = 1  p - y = -1/2  dl/dw =   -1  dl/db = -1/2
row 3: x = -1  y = 0  p - y =  1/2  dl/dw = -1/2  dl/db =  1/2
row 4: x =  3  y = 0  p - y =  1/2  dl/dw =  3/2  dl/db =  1/2
whole-dataset gradient: dL/dw = -1/8   dL/db = 0
d = [-0.125 -0.125  0.125  0.125]  shape (4,)
X.T @ d = [-0.125]   d.sum() = 0.0
dividing the bias gradient again (wrong): 0.0  dividing X.T @ d again (wrong): [-0.03125]
```

- `p = Fraction(1, 2)`: the sigmoid of 0, written exactly. The `assert z == 0` line stops the program if the parameters were changed to values where `p` is no longer 1/2.
- `grad_w = (p - y) * x` and `grad_b = (p - y) * 1`: the chain rule for one row. The list `per_example` holds the four pairs of step 7.
- `full_w = sum(...) / n`: the average of the four weight entries, `−1/8`. Say: "full w is the sum of the first entries, over n."
- `X` has shape `(4, 1)`: four rows, one input coordinate. `d` has shape `(4,)`: one number per row, already divided by `n`.
- `X.T @ d` multiplies each `dᵢ` by its `xᵢ` and adds: `−0.125`. `d.sum()` is the bias gradient, `0.0`.
- The last line divides again. The bias gradient happens to be 0 here, so the mistake is invisible for the bias; the weight gradient becomes `−0.03125`, a quarter of the correct value. A mistake that is invisible on one test case is the reason to test with more than one.

Tasks D and E by exact enumeration:

<!-- run:NN07-09 -->
```python
from fractions import Fraction
from itertools import combinations, product

g = [Fraction(-1, 2), Fraction(-1), Fraction(-1, 2), Fraction(3, 2)]
n = len(g)
full = sum(g) / n
sigma2 = sum((v - full) ** 2 for v in g) / n
print("whole-dataset gradient:", full, "  variance of one example:", sigma2)

means = []
for pair in combinations(range(n), 2):
    mean = (g[pair[0]] + g[pair[1]]) / 2
    means.append(mean)
    print("rows", tuple(i + 1 for i in pair), " batch gradient", mean)
average = sum(means) / len(means)
variance = sum((v - average) ** 2 for v in means) / len(means)
print("without replacement: average of the 6 =", average, "  variance =", variance,
      "  formula (sigma2/m)(n-m)/(n-1) =", sigma2 / 2 * Fraction(n - 2, n - 1))

means = [(g[i] + g[j]) / 2 for i, j in product(range(n), repeat=2)]
average = sum(means) / len(means)
variance = sum((v - average) ** 2 for v in means) / len(means)
print("with replacement:    average of the 16 =", average, "  variance =", variance,
      "  formula sigma2/m =", sigma2 / 2)
```

<!-- out:NN07-09 -->
```text
whole-dataset gradient: -1/8   variance of one example: 59/64
rows (1, 2)  batch gradient -3/4
rows (1, 3)  batch gradient -1/2
rows (1, 4)  batch gradient 1/2
rows (2, 3)  batch gradient -3/4
rows (2, 4)  batch gradient 1/4
rows (3, 4)  batch gradient 1/2
without replacement: average of the 6 = -1/8   variance = 59/192   formula (sigma2/m)(n-m)/(n-1) = 59/192
with replacement:    average of the 16 = -1/8   variance = 59/128   formula sigma2/m = 59/128
```

- `combinations(range(n), 2)` yields the six pairs of different row positions, each once. `product(range(n), repeat=2)` yields the sixteen ordered pairs, including a row with itself.
- In both schemes the average of the batch gradients is `−1/8`, the whole-dataset gradient.
- The two variances are `59/192` and `59/128`, and each equals its formula exactly.

An epoch traced on seven rows with batch size three. This mirrors `EpochSampler` in `generalization/learning.py`: shuffle the row numbers at the start of each epoch, then cut the shuffled order into consecutive pieces; the last piece is shorter.

<!-- run:NN07-10 -->
```python
import random

rows, batch_size, epochs = 7, 3, 2
rng = random.Random(5401)
step = 0
for epoch in range(1, epochs + 1):
    order = list(range(rows))
    rng.shuffle(order)
    print(f"epoch {epoch}: shuffled order {order}")
    seen = []
    cursor = 0
    while cursor < rows:
        end = min(rows, cursor + batch_size)
        batch = order[cursor:end]
        step = step + 1
        seen.extend(batch)
        print(f"  step {step}: cursor {cursor} -> {end}  rows {batch}  batch size {len(batch)}")
        cursor = end
    print("  every row exactly once this epoch:", sorted(seen) == list(range(rows)))

steps_per_epoch = (rows + batch_size - 1) // batch_size
print("steps per epoch:", steps_per_epoch, "  total steps:", step)
n, m = 257, 32
print("257 rows, batch 32:", n // m, "full batches, last batch of", n % m, "row,",
      (n + m - 1) // m, "steps per epoch,", 60 * ((n + m - 1) // m), "steps in 60 epochs")
```

<!-- out:NN07-10 -->
```text
epoch 1: shuffled order [5, 6, 0, 2, 4, 3, 1]
  step 1: cursor 0 -> 3  rows [5, 6, 0]  batch size 3
  step 2: cursor 3 -> 6  rows [2, 4, 3]  batch size 3
  step 3: cursor 6 -> 7  rows [1]  batch size 1
  every row exactly once this epoch: True
epoch 2: shuffled order [5, 0, 4, 1, 3, 2, 6]
  step 4: cursor 0 -> 3  rows [5, 0, 4]  batch size 3
  step 5: cursor 3 -> 6  rows [1, 3, 2]  batch size 3
  step 6: cursor 6 -> 7  rows [6]  batch size 1
  every row exactly once this epoch: True
steps per epoch: 3   total steps: 6
257 rows, batch 32: 8 full batches, last batch of 1 row, 9 steps per epoch, 540 steps in 60 epochs
```

- `order = list(range(rows))` is `[0, 1, 2, 3, 4, 5, 6]`; `rng.shuffle(order)` rearranges it in place. A new shuffle happens in each epoch, from the same generator. The two printed epochs have different orders; reshuffling does not guarantee a different order every time.
- `cursor` is the position in the shuffled order where the next batch starts. `end = min(rows, cursor + batch_size)` stops the last batch at the end of the data: the third batch runs from 6 to 7 and has one row.
- `order[cursor:end]` is a slice: the entries from position `cursor` up to, not including, `end`.
- `seen` collects the rows of the epoch; sorting it gives `[0, …, 6]`, which is the check "every row exactly once".
- The last line is Task C: 8 full batches, a last batch of 1 row, 9 steps per epoch, 540 steps.

The batch identity on real gradients, with batches of sizes 3, 3 and 1 at one fixed parameter vector:

<!-- run:NN07-11 -->
```python
import numpy as np

rng = np.random.default_rng(3)
X = rng.uniform(-1, 1, (7, 2))
y = (X[:, 0] * X[:, 1] > 0).astype(float)
w = np.array([0.5, -0.3])
b = 0.1


def loss_and_gradient(Xb, yb):
    z = Xb @ w + b
    loss = (np.maximum(z, 0) - z * yb + np.log1p(np.exp(-np.abs(z)))).mean()
    d = (1 / (1 + np.exp(-z)) - yb) / len(yb)
    return loss, np.append(Xb.T @ d, d.sum())


full_loss, full_grad = loss_and_gradient(X, y)
pieces = [slice(0, 3), slice(3, 6), slice(6, 7)]
weighted_loss, weighted_grad = 0.0, np.zeros(3)
plain_loss, plain_grad = 0.0, np.zeros(3)
for piece in pieces:
    loss, grad = loss_and_gradient(X[piece], y[piece])
    size = len(y[piece])
    print(f"batch of {size}: loss {loss:.6f}  gradient {np.round(grad, 6)}")
    weighted_loss += size / 7 * loss
    weighted_grad += size / 7 * grad
    plain_loss += loss / len(pieces)
    plain_grad += grad / len(pieces)
print(f"whole dataset     : loss {full_loss:.6f}  gradient {np.round(full_grad, 6)}")
print(f"weighted by size  : loss {weighted_loss:.6f}  gradient {np.round(weighted_grad, 6)}")
print(f"unweighted (wrong): loss {plain_loss:.6f}  gradient {np.round(plain_grad, 6)}")
print("weighted equals whole dataset:", np.isclose(weighted_loss, full_loss), np.allclose(weighted_grad, full_grad))
```

<!-- out:NN07-11 -->
```text
batch of 3: loss 0.713937  gradient [ 0.219129  0.097197 -0.505994]
batch of 3: loss 0.753742  gradient [ 0.069846 -0.061305  0.234518]
batch of 1: loss 0.682479  gradient [-0.068628  0.085868  0.494637]
whole dataset     : loss 0.726502  gradient [ 0.114043  0.027649 -0.045684]
weighted by size  : loss 0.726502  gradient [ 0.114043  0.027649 -0.045684]
unweighted (wrong): loss 0.716719  gradient [0.073449 0.040586 0.074387]
weighted equals whole dataset: True True
```

- `loss_and_gradient` returns the mean BCE of the rows it is given and the gradient with respect to `(w₁, w₂, b)`. `len(yb)` is the actual number of rows passed in, so a batch of one row is divided by one.
- `slice(6, 7)` selects the single last row. The loop accumulates two combinations: weights `size/7` and equal weights `1/3`.
- The weighted combination equals the whole-dataset loss and gradient (the two `True` values). The unweighted one does not.

Now the measurement of Task E. The snippet draws 1024 training rows from the chapter's population, fixes the parameters of an affine logistic model, computes all 1024 per-example gradients once, and then draws 5000 random batches for each batch size, with and without replacement.

<!-- run:NN07-12 -->
```python
import math
import random

import numpy as np

C = [k / 32 for k in range(-32, 33) if k != 0]
rng_data = random.Random(1101)
n = 1024
X = np.array([[rng_data.choice(C), rng_data.choice(C)] for _ in range(n)])
y = (X[:, 0] * X[:, 1] > 0).astype(float)
w = np.array([0.5, -0.3])
b = 0.1
p = 1 / (1 + np.exp(-(X @ w + b)))
G = np.column_stack([(p - y) * X[:, 0], (p - y) * X[:, 1], p - y])
full = G.mean(axis=0)
sigma = math.sqrt(((G - full) ** 2).sum(axis=1).mean())
print("per-example gradients: shape", G.shape)
print("whole-dataset gradient:", np.round(full, 5))
print("sigma = RMS distance of one per-example gradient from it:", round(sigma, 5))

rng = np.random.default_rng(0)
batches = 5000
orders = rng.random((batches, n)).argsort(axis=1)
print("   m   with replacement          without replacement       |mean of batch gradients")
print("       measured  sigma/sqrt(m)   measured  with correction | minus whole-dataset gradient|")
for m in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512):
    with_rep = G[rng.integers(0, n, (batches, m))].mean(axis=1)
    without = G[orders[:, :m]].mean(axis=1)
    rms_with = math.sqrt(((with_rep - full) ** 2).sum(axis=1).mean())
    rms_without = math.sqrt(((without - full) ** 2).sum(axis=1).mean())
    predicted = sigma / math.sqrt(m)
    corrected = predicted * math.sqrt((n - m) / (n - 1))
    bias = np.linalg.norm(with_rep.mean(axis=0) - full)
    print(f"{m:4d}   {rms_with:8.5f}  {predicted:13.5f}   {rms_without:8.5f}  {corrected:15.5f} | {bias:.5f}")
```

<!-- out:NN07-12 -->
```text
per-example gradients: shape (1024, 3)
whole-dataset gradient: [ 0.05007 -0.03062  0.01989]
sigma = RMS distance of one per-example gradient from it: 0.66206
   m   with replacement          without replacement       |mean of batch gradients
       measured  sigma/sqrt(m)   measured  with correction | minus whole-dataset gradient|
   1    0.65766        0.66206    0.66264          0.66206 | 0.00797
   2    0.46666        0.46815    0.46603          0.46792 | 0.00744
   4    0.32703        0.33103    0.32599          0.33055 | 0.00276
   8    0.23399        0.23407    0.23198          0.23327 | 0.00093
  16    0.16810        0.16552    0.16479          0.16430 | 0.00057
  32    0.11771        0.11704    0.11479          0.11525 | 0.00080
  64    0.08230        0.08276    0.07983          0.08017 | 0.00199
 128    0.05840        0.05852    0.05449          0.05477 | 0.00067
 256    0.04072        0.04138    0.03571          0.03585 | 0.00080
 512    0.02938        0.02926    0.02078          0.02070 | 0.00050
```

- `G` has shape `(1024, 3)`: row i is the per-example gradient of example i with respect to `(w₁, w₂, b)`. `np.column_stack` puts three one-axis arrays side by side as columns.
- `full = G.mean(axis=0)`: the average down the rows, the whole-dataset gradient.
- `sigma`: for each row, the squared distance from `full` (sum over the three coordinates), then the average over rows, then the square root. This is the vector version of σ.
- `rng.integers(0, n, (batches, m))` is a table of random row numbers, 5000 batches of m numbers, repeats allowed. Indexing `G` with it gives an array of shape `(5000, m, 3)`; `.mean(axis=1)` averages inside each batch and leaves 5000 batch gradients.
- `orders` holds 5000 random orderings of the rows (the positions that would sort 1024 random numbers). The first m entries of an ordering are m different rows: a batch without replacement. The same orderings are reused for every m.
- `rms_with` and `rms_without` are the measured root-mean-square distances between a batch gradient and the whole-dataset gradient. `predicted` is `σ/√m`; `corrected` multiplies by the square root of `(n−m)/(n−1)`.
- What the output shows. Each measured column agrees with its prediction to within a few percent at every batch size. In the with-replacement prediction, going down four rows (m multiplied by 16) divides the spread by 4. The without-replacement prediction has the additional correction. At `m = 512`, half the dataset, the correction matters: 0.021 without replacement against 0.029 with. The last column is the distance between the average of the 5000 batch gradients and the whole-dataset gradient. It is below 0.01 at every m, against a σ of 0.66. It is not exactly zero and it does not fall smoothly, because it is itself an average of 5000 noisy draws: its own spread is about `σ/√(5000·m)`, which is 0.009 at `m = 1`.

**Picture.**

![A number line of the gradient with respect to w. Four dots mark the per-example gradients −1, −1/2 (two examples, drawn one above the other) and 3/2. A vertical line marks their average, −1/8, labelled whole-dataset gradient. Below, six triangles mark the gradients of the six batches of two rows: −3/4 twice, −1/2, 1/4, and 1/2 twice.](../../figures/NN07_per_example_gradients.png)

**Moving picture.** [From per-example arrows to minibatch paths](../../viz/pages/NN07_minibatch_gradients_scatter.html) It draws the four per-example gradients at (w, b) = (0, 0) and their full mean (−1/8, 0), then shows how batch size changes the cloud of batch means. It continues the same model on loss contours and ends with the lesson’s scalar paths to 17/16 and 15/16. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, a batch-size slider, a sampling choice, a Next batch button and a path learning-rate slider, 2 questions to answer before you look, and a Python program that prints the same numbers. First average the weight gradients of rows 1 and 2, then trace the two scalar updates at η = 1/2.

Look first at the vertical line at `−1/8`: the whole-dataset gradient. The round dots on the upper row are the four per-example gradients of Task A; the line is their balance point. The triangles on the lower row are the six batch gradients of Task D. Conclude two things: the triangles are spread around the same line (unbiased), and they are spread less widely than the dots (the batch of two is less noisy than one example).

![Two panels, one per epoch, each a row of seven cells for the positions of the shuffled order. Each cell shows a row number. Cells of the first batch are plain, cells of the second batch are hatched with lines, and the single cell of the third batch is dotted; the step number and batch size are printed under each group.](../../figures/NN07_epoch_trace.png)

Read each panel from left to right: the seven cells are the shuffled order of the seven row numbers, cut into batches of 3, 3 and 1. The fill pattern and the label under the cells tell you the batch. Conclude: every row number appears once in each panel, the order differs between panels, and the last batch has one row in every epoch.

![Log–log plot of the spread of the minibatch gradient against the batch size m from 1 to 512. Round markers (with replacement) lie on a straight solid line labelled sigma over root m with slope minus one half. Square markers (without replacement) follow a dashed curve that bends below the line at large m.](../../figures/NN07_spread_vs_batch.png)

Both axes are logarithmic: equal distances mean equal ratios (lesson 006). On such axes the rule `σ/√m` is a straight line with slope −1/2: moving right by a factor of 4 moves down by a factor of 2. Look first at the round markers (batches drawn with replacement): they sit on the solid line. Then look at the squares (without replacement): they agree for small m and fall below at the right, where the batch is a large part of the 1024 rows, following the dashed curve that includes the correction. Conclude: at fixed parameters, the noise depends on σ, the batch size and the sampling scheme; without replacement it also depends on the dataset size.

**Common mistake.** Dividing by the nominal batch size, 32, for the last batch of one row. The section's exercise 4 has the numbers: `p = 0.8`, `y = 1`.

<!-- run:NN07-13 -->
```python
p, y = 0.8, 1
rows_in_batch = 1
nominal_batch_size = 32
correct = (p - y) / rows_in_batch
wrong = (p - y) / nominal_batch_size
print("correct logit derivative:", round(correct, 6))
print("divided by 32 (wrong):   ", round(wrong, 6))
print("the wrong value is smaller by the factor", round(correct / wrong))
for label, g in (("correct", correct), ("wrong", wrong)):
    update = -0.01 * g / (abs(g) + 1e-8)  # first Adam step from zero moments
    print(f"first Adam parameter increase ({label} gradient): {update:.10f}")

sizes = [3, 3, 1]
means = [1.0, 2.0, 4.0]
print("weighted by rows:", round(sum(s * v for s, v in zip(sizes, means)) / sum(sizes), 6))
print("unweighted (wrong):", round(sum(means) / len(means), 6))
```

<!-- out:NN07-13 -->
```text
correct logit derivative: -0.2
divided by 32 (wrong):    -0.00625
the wrong value is smaller by the factor 32
first Adam parameter increase (correct gradient): 0.0099999995
first Adam parameter increase (wrong gradient): 0.0099999840
weighted by rows: 1.857143
unweighted (wrong): 2.333333
```

The wrong derivative is one thirty-second of the correct derivative. Plain gradient descent scales its update by that same factor. Adam changes both moment estimates, so its update need not shrink by that factor. On its first step from zero moments, bias correction gives `m̂ = g`, `v̂ = g²`; the update is `−ηg/(|g|+ε)`. With `η = 0.01`, `ε = 10⁻⁸`, the two printed increases are nearly equal. Incorrect normalisation still changes the optimisation problem and later moment history. Nothing crashes. How to notice: compare one batch's gradient with a finite-difference estimate of the batch mean loss (chapter 04), and test with a batch whose size is not the nominal one. The repair is to divide by `len(batch)`, the actual number of rows.

**Why a researcher cares.** Every training loop in this repository is a minibatch loop. [Chapter 3, section 3.9](../../../tutorial/03_neural_networks_from_zero.md) defines batch, step and epoch in one paragraph. `code/03_train_tiny_gpt.py` lines 111 to 115 draw each batch with `torch.randint`, which is sampling with replacement (scheme 1): that script has steps and no epochs. Its `val_loss` function (lines 127 to 134) averages eight batches with the comment "average a few batches; one batch is too noisy": that is `σ/√m` used in practice, since eight batches divide the standard deviation by `√8 ≈ 2.8`. [Chapter 10, section 10.7](../../../tutorial/10_training_and_inference.md) quotes the paper's batches of about 25,000 source tokens and says that large batches give stable gradients. For independent draws with replacement at fixed parameters, four times the rows halves the RMS gradient noise. Without replacement use the finite-population correction. Four times the rows means four times the per-row arithmetic, not necessarily four times the elapsed time. When this is misunderstood, people compare two runs "at the same number of epochs" with different batch sizes and attribute the difference to the wrong cause: the runs took different numbers of steps, with different noise in each.

## 4. A weighted identity does not make sequential updates equal

The preceding identities require all losses or gradients to be evaluated at one fixed θ. Actual training changes θ after each batch. A whole-dataset gradient step therefore generally differs from an epoch of minibatch steps, even if learning rates are size-weighted.

Use a scalar θ and two losses `ℓ₁(θ)=θ²/2`, `ℓ₂(θ)=(θ−2)²/2`. At θ=1 their mean gradient is `(1−1)/2=0`; a whole-dataset gradient step stays at 1.

Now make two sequential steps with learning rate η/2 each. The first gives `θ₁=1−η/2`. The second gradient is `θ₁−2=−1−η/2`, so

```text
θ₂ = 1−η/2 − (η/2)(−1−η/2) = 1+η²/4.
```

For positive η this differs from 1. The second gradient was evaluated at the changed parameter. Adam introduces further state dependence through its moments and time counter. A batch partition identity does not establish optimizer-trajectory equivalence.

For the same reason, distinguish two epoch summaries in the implementation:

1. The **online epoch loss** size-weights each pre-update batch mean observed along the changing parameter trajectory.
2. The **end-of-epoch training loss** recomputes every training prediction at the single final parameter vector.

The first describes the values encountered while updating. The second measures one concrete model on the whole training sample. Neither name should be shortened to an ambiguous “the epoch loss” when comparing outputs.

### Step by step: one step on the whole dataset against one step per batch

This part slows down the two-loss example, adds the second order of the two batches, and computes the two epoch summaries that the section names.

**Say it aloud.**

- `ℓ₁(θ) = θ²/2`, `ℓ₂(θ) = (θ−2)²/2`. "Ell one of theta equals theta squared over two; ell two of theta equals theta minus two, squared, over two." By meaning: "the first example wants theta at zero and the second wants it at two."
- `θ₁ = 1 − η/2`. "Theta one equals one minus eta over two." `η` is the Greek letter eta, the learning rate. The subscript counts steps: `θ₁` is the parameter after the first step. (In `ℓ₁` the subscript counts examples. Say "theta after step one" and "the loss of example one" to keep them apart.)
- `θ₂ = 1 + η²/4`. "Theta two equals one plus eta squared over four."
- By meaning: "at fixed parameters, batch gradients combine into the dataset gradient; along a path where the parameters move, they do not."

**How to think about it.**

1. What kind of object is being compared? Two numbers: the parameter after one whole-dataset step, and the parameter after two single-example steps.
2. What is fixed and what varies? The starting point `θ = 1` and the two losses are fixed. The procedure varies.
3. Why does the identity of section 3 not apply? It needs both gradients at the same `θ`. In the sequential procedure, the second gradient is taken at `θ₁`, which the first step has moved.
4. What is the smallest example? This one: one parameter, two examples.
5. What else follows? The order of the batches matters. The by-hand work below shows that exchanging the two examples changes the result. Shuffling draws a random permutation each epoch instead of deliberately retaining one fixed order. A previous order can recur: under independent uniform permutations of seven rows, its probability is `1/7! = 1/5040`. Reshuffling does not guarantee cancellation of order effects.
6. What is it not saying? It does not say minibatch training is wrong. It says that it is a different procedure from whole-dataset gradient descent, with a different path.

**By hand, every step.** Use `η = 1/2`, so the step size per example is `η/2 = 1/4`. (The section's exercise 6 uses `η = 0.2`.)

Derivatives: `ℓ₁′(θ) = θ` and `ℓ₂′(θ) = θ − 2`. (Power rule and chain rule, lessons 039 to 041.)

Procedure 1: one whole-dataset step from `θ = 1`.

1. `ℓ₁′(1) = 1`. `ℓ₂′(1) = 1 − 2 = −1`.
2. Mean gradient: `(1 + (−1))/2 = 0`.
3. Step: `θ = 1 − η·0 = 1`. The parameter does not move.

Procedure 2: example 1 first, then example 2.

1. `ℓ₁′(1) = 1`. Step: `θ₁ = 1 − (1/4)·1 = 3/4`.
2. `ℓ₂′(3/4) = 3/4 − 2 = −5/4`. (The gradient at the new point.)
3. Step: `θ₂ = 3/4 − (1/4)·(−5/4) = 3/4 + 5/16 = 12/16 + 5/16 = 17/16`.
4. Check with the section's formula: `1 + η²/4 = 1 + (1/4)/4 = 1 + 1/16 = 17/16`. The same.

Procedure 3: example 2 first, then example 1.

1. `ℓ₂′(1) = −1`. Step: `θ₁ = 1 − (1/4)·(−1) = 5/4`.
2. `ℓ₁′(5/4) = 5/4`.
3. Step: `θ₂ = 5/4 − (1/4)·(5/4) = 20/16 − 5/16 = 15/16`.
4. This is `1 − η²/4`. The two orders end on opposite sides of 1.

The two epoch summaries for Procedure 2.

1. Online loss: each loss is taken before its own update. `ℓ₁(1) = 1²/2 = 1/2`. `ℓ₂(3/4) = (3/4 − 2)²/2 = (−5/4)²/2 = (25/16)/2 = 25/32`.
2. Online epoch loss: `(1/2 + 25/32)/2 = (16/32 + 25/32)/2 = 41/64 ≈ 0.6406`.
3. End-of-epoch loss: both losses at the final `θ₂ = 17/16`. `ℓ₁(17/16) = (289/256)/2 = 289/512`. `ℓ₂(17/16) = (17/16 − 32/16)²/2 = (225/256)/2 = 225/512`.
4. End-of-epoch training loss: `(289/512 + 225/512)/2 = 514/1024 = 257/512 ≈ 0.5020`.
5. The two summaries differ: 0.6406 against 0.5020. The first averages losses taken at two different parameter values, 1 and 3/4, along the way; the second is the loss of one model, the one at 17/16.

**In Python, line by line.**

<!-- run:NN07-14 -->
```python
from fractions import Fraction


def grad(example, theta):
    return theta if example == 1 else theta - 2


def loss(example, theta):
    return theta ** 2 / 2 if example == 1 else (theta - 2) ** 2 / 2


for eta in (Fraction(1, 2), Fraction(1, 5), Fraction(1, 50)):
    start = Fraction(1)
    whole = start - eta * (grad(1, start) + grad(2, start)) / 2
    results = []
    for order in ((1, 2), (2, 1)):
        theta = start
        online = []
        for example in order:
            online.append(loss(example, theta))
            theta = theta - eta / 2 * grad(example, theta)
        end_loss = (loss(1, theta) + loss(2, theta)) / 2
        results.append((order, theta, sum(online) / 2, end_loss))
    print(f"eta = {eta}: whole-dataset step gives {whole};  1 + eta^2/4 = {1 + eta ** 2 / 4}")
    for order, theta, online_loss, end_loss in results:
        print(f"   order {order}: theta after two steps = {theta}   online epoch loss = {online_loss}"
              f"   end-of-epoch loss = {end_loss}")
```

<!-- out:NN07-14 -->
```text
eta = 1/2: whole-dataset step gives 1;  1 + eta^2/4 = 17/16
   order (1, 2): theta after two steps = 17/16   online epoch loss = 41/64   end-of-epoch loss = 257/512
   order (2, 1): theta after two steps = 15/16   online epoch loss = 41/64   end-of-epoch loss = 257/512
eta = 1/5: whole-dataset step gives 1;  1 + eta^2/4 = 101/100
   order (1, 2): theta after two steps = 101/100   online epoch loss = 221/400   end-of-epoch loss = 10001/20000
   order (2, 1): theta after two steps = 99/100   online epoch loss = 221/400   end-of-epoch loss = 10001/20000
eta = 1/50: whole-dataset step gives 1;  1 + eta^2/4 = 10001/10000
   order (1, 2): theta after two steps = 10001/10000   online epoch loss = 20201/40000   end-of-epoch loss = 100000001/200000000
   order (2, 1): theta after two steps = 9999/10000   online epoch loss = 20201/40000   end-of-epoch loss = 100000001/200000000
```

- `grad` and `loss` return the derivative and the value of example 1 or 2 at `theta`. With `Fraction` inputs every result is exact.
- `whole` is Procedure 1: one step with the mean of the two gradients at the start.
- The inner loop is the sequential procedure: record the loss before the update (`online.append`), then update with step size `eta / 2`. The gradient call uses the current `theta`, which the previous pass has changed.
- `end_loss` evaluates both losses at the final `theta`.
- What the output shows. For `η = 1/2` the two orders give `17/16` and `15/16`, the online loss `41/64` and the end-of-epoch loss `257/512`, as computed by hand. As `η` shrinks, the difference from the whole-dataset step shrinks like `η²/4`: for `η = 1/50` it is `1/10000`. Small steps make the procedures close; they do not make them equal.

**Picture.**

![Top panel: a number line for theta from 0.7 to 1.3. A round dot at 1 is labelled start, and also the whole-dataset step. Solid arrows go from 1 to 3/4 and then to a square at 17/16, labelled example 1 then example 2. Dashed arrows go from 1 to 5/4 and then to a triangle at 15/16, labelled example 2 then example 1. Bottom panel: the distance of the sequential result from 1 against the learning rate eta on log–log axes; the markers lie on the line eta squared over four.](../../figures/NN07_sequential_steps.png)

Top panel first: the round dot at `θ = 1` is both the start and the result of the whole-dataset step. Follow the solid arrows: the first single-example step goes left to `3/4`, and the second comes back past the start to the square at `17/16`. Follow the dashed arrows for the opposite order: right to `5/4`, then back to the triangle at `15/16`. Bottom panel: the distance of the sequential result from 1, against the learning rate, on logarithmic axes; the markers lie on a line of slope 2, which is the statement "the difference is `η²/4`". Conclude: sequential updates differ from the whole-dataset step, the direction of the difference depends on the order, and the size falls with the square of the learning rate.

**Common mistake.** Logging "the epoch loss" as the running average of the batch losses and comparing it with a validation loss computed at the end of the epoch. The first is an online loss over changing parameters; the second belongs to one model. Early in training, when the loss falls quickly, the online training loss can be higher than the validation loss for this reason alone, and people then conclude that "validation is easier than training". How to notice: the names in your log. The repair is the section's: name the two summaries differently, and compare a validation loss only with a training loss recomputed at the same parameters. In the hand example the two numbers were 0.6406 and 0.5020 for the same epoch.

**Why a researcher cares.** The line printed by `code/03_train_tiny_gpt.py` (line 151) pairs `loss.item()`, the loss of one training batch before the update, with a validation loss averaged over eight batches after it: a single-batch online number beside a less noisy one. Read the two columns with that in mind. The same distinction decides what "trained for the same budget" means when two optimisers or two batch sizes are compared: equal epochs, equal steps and equal examples processed are three different budgets.

## 5. Declare the candidate collection and selection rule

Each dense network has architecture 2–8–1: two input coordinates, eight tanh hidden units, and one output logit. Its parameters have shapes

```text
W₁: (8,2), b₁: (1,8), W₂: (8,1), b₂: (1,1).
```

There are `16+8+8+1=33` scalar parameters. The network uses the delivered first-order array tape for every minibatch gradient and the delivered Adam Algorithm 1 update. The three candidates use rates .003, .01, and .03, in that declared order. All start from initialization seed 4301, share shuffle seed 5401, run 60 complete epochs, and use the same batch schedule. There is no early stopping, checkpoint search, regularization, learning-rate schedule, or extra retry after observing a weak outcome.

A **hyperparameter** controls the fitting procedure rather than being updated by its ordinary gradient steps. The learning rate is a hyperparameter here. A **candidate** is a completed fitted model resulting from one declared procedure. A **selection rule** maps validation observations and candidate predictions to one winner.

Our rule computes each candidate's final validation mean BCE and chooses the minimum, resolving exact equality by declaration order. We compare ordinary float64 values; we do not introduce an approximate-tie band. Minimization over a finite ordered list can be written

```text
j* = first index attaining minⱼ L_validation(θⱼ).
```

The selected parameters are θ_j*. Training accuracy and test accuracy do not enter this expression. Validation affects the choice, so the winning validation loss is development evidence, not an untouched final estimate. Repeatedly redesigning candidates after reading it would be a broader adaptive search than this three-candidate experiment.

BCE selection need not choose the best accuracy. For two positive-label validation examples, candidate A might assign probabilities .6,.6 and candidate B .99,.49. A has no class errors and BCE about .510826. B has one class error but BCE about .361700. The very confident correct prediction and slightly wrong prediction yield lower average BCE. Our rule chooses B in this constructed example because it was declared to minimize BCE. Changing the rule after seeing a preferred metric would change the experiment.

### Step by step: candidates, a selection rule, and why BCE and accuracy can disagree

This part slows down the parameter count, the words hyperparameter, candidate and selection rule, the formula for `j*`, and the two-example case in which the lowest BCE and the best accuracy belong to different candidates.

**How to think about it.** The shapes above use the laboratory's hidden-by-input storage: `W₁` has shape `(8,2)`, and a batch `X` of shape `(m,2)` uses `X @ W₁.T`, of shape `(m,8)`. Adding `b₁` of shape `(1,8)` broadcasts one bias per hidden unit across the rows. In snippet NN07-06, `W1` instead has input-by-hidden shape `(2,16)`, and the product is `X @ W1`. The hidden width differs, but the storage distinction is the transpose: at the same width, setting one stored matrix to the other's transpose represents the same map. The later investigation uses input-by-hidden storage again.

**Say it aloud.**

- "Architecture two, eight, one": two inputs, eight hidden units, one output.
- `W₁: (8,2)`. "W one has shape eight by two": one row per hidden unit, one column per input coordinate.
- `j* = first index attaining minⱼ L_validation(θⱼ)`. "j star is the first index j at which the validation loss of theta j is smallest." By meaning: "the winner is the candidate with the lowest validation loss; among equal losses, the one declared first."
- `θ_j*`. "Theta sub j star": the parameters of the winner.
- A **hyperparameter** is a setting of the fitting procedure that gradient steps do not change: here the learning rate. Say "the learning rate is a hyperparameter; the weights are parameters."
- Do not say "the best model" without the rule: "best by validation BCE" and "best by validation accuracy" can name different candidates.

**How to think about it.**

1. What kind of object is a candidate? A finished model: one parameter vector produced by one fully specified procedure (rate, seeds, epochs).
2. What kind of object is a selection rule? A function. Input: the validation rows and the candidates' predictions on them. Output: one index.
3. What is fixed before any number is seen? The list of candidates, their order, the metric, and the tie rule. That is what "declare" means.
4. What does the validation loss of the winner mean after selection? It is the minimum of several noisy numbers, so it is on average too low as a measure of the winner's population loss. The same mechanism as in section 2, now with a choice among three models in place of a fit of parameters. Section 7 measures this effect for a choice among K models.
5. What would break the experiment? Adding a fourth rate after seeing the three losses, or changing the metric to the one under which a preferred candidate wins.
6. What is it not saying? It does not say that BCE is the right metric. It says the metric was fixed in advance.

**By hand, every step.**

Task A: count the parameters of the 2–8–1 network.

1. `W₁` has shape `(8,2)`: `8 · 2 = 16` numbers.
2. `b₁` has shape `(1,8)`: 8 numbers.
3. `W₂` has shape `(8,1)`: 8 numbers.
4. `b₂` has shape `(1,1)`: 1 number.
5. Total: `16 + 8 + 8 + 1 = 33`.

Task B: the two candidates on two validation rows, both with label 1.

1. Candidate A gives probabilities 0.6 and 0.6. Both are at least 0.5, so both predictions are class 1: correct, correct. Accuracy `2/2`.
2. BCE of a label-1 row is `−ln p`. `−ln 0.6 = 0.510826`. Mean over two equal rows: 0.510826.
3. Candidate B gives 0.99 and 0.49. The first is class 1 (correct). The second is below 0.5: class 0 (wrong). Accuracy `1/2`.
4. `−ln 0.99 = 0.010050`. `−ln 0.49 = 0.713350`.
5. Mean: `(0.010050 + 0.713350)/2 = 0.723400/2 = 0.361700`.
6. Compare: B has the lower BCE (0.361700 < 0.510826) and the lower accuracy (1/2 < 2/2).
7. Why: BCE rewards the move from 0.6 to 0.99 by `0.510826 − 0.010050 = 0.500776`, and charges the move from 0.6 to 0.49 only `0.713350 − 0.510826 = 0.202524`. Accuracy sees only that 0.49 crossed the threshold.

Task C: the tie rule. Validation losses in declared order: 0.4, 0.3, 0.3.

1. The minimum value is 0.3.
2. It is attained at positions 2 and 3.
3. The first of these is position 2. The rule chooses the second candidate.

**In Python, line by line.**

<!-- run:NN07-15 -->
```python
import math

shapes = {"W1": (8, 2), "b1": (1, 8), "W2": (8, 1), "b2": (1, 1)}
print("parameters:", sum(rows * columns for rows, columns in shapes.values()))

candidates = {"A": [0.6, 0.6], "B": [0.99, 0.49]}
bce = {}
accuracy = {}
for name, probabilities in candidates.items():
    losses = [-math.log(p) for p in probabilities]          # every label is 1
    bce[name] = sum(losses) / len(losses)
    accuracy[name] = sum(p >= 0.5 for p in probabilities) / len(probabilities)
    print(name, " losses", [round(v, 6) for v in losses], " mean BCE", round(bce[name], 6),
          " accuracy", accuracy[name])
print("chosen by lowest BCE:      ", min(bce, key=bce.get))
print("chosen by highest accuracy:", max(accuracy, key=accuracy.get))


def select(validation_losses):
    best = 0
    for j in range(1, len(validation_losses)):
        if validation_losses[j] < validation_losses[best]:
            best = j
    return best


print("losses [0.4, 0.3, 0.3] -> index", select([0.4, 0.3, 0.3]), "(counting from 0)")
print("losses [0.3000000001, 0.3] -> index", select([0.3000000001, 0.3]))
print("0.1 + 0.2 == 0.3 is", 0.1 + 0.2 == 0.3, "; losses [0.1 + 0.2, 0.3] -> index", select([0.1 + 0.2, 0.3]))
```

<!-- out:NN07-15 -->
```text
parameters: 33
A  losses [0.510826, 0.510826]  mean BCE 0.510826  accuracy 1.0
B  losses [0.01005, 0.71335]  mean BCE 0.3617  accuracy 0.5
chosen by lowest BCE:       B
chosen by highest accuracy: A
losses [0.4, 0.3, 0.3] -> index 1 (counting from 0)
losses [0.3000000001, 0.3] -> index 1
0.1 + 0.2 == 0.3 is False ; losses [0.1 + 0.2, 0.3] -> index 1
```

- `shapes.values()` yields the four shapes; `rows * columns` is the number of entries of each array; the sum is 33.
- `losses = [-math.log(p) for p in probabilities]`: the BCE of each row when the label is 1.
- `sum(p >= 0.5 for p in probabilities)` counts the rows predicted as class 1, which are the correct ones here.
- `min(bce, key=bce.get)` returns the name whose BCE is smallest: B. `max(accuracy, key=accuracy.get)` returns A.
- `select` is the rule `j*`: it starts with index 0 and moves to a later index only when that index is strictly smaller (`<`, not `<=`). So among equal values the first stays. Index 1, counting from 0, is the second candidate.
- The last line is a float fact (lesson 064): `0.1 + 0.2` is stored as `0.30000000000000004`, which is not equal to the stored `0.3`. The rule compares float values exactly, so there is no tie, and the second entry wins.

**Common mistake.** Changing the selection metric after reading the results. In the example above, a person who expected A to win could say "accuracy is what matters in the end" and select A; a person who expected B could keep BCE. Each choice is defensible when it is made before the results. Made after, the experiment has silently become "try two metrics and keep the preferred answer", and the reported validation number is the better of two. How to notice: the protocol file carries a date earlier than the results (the laboratory's `generalization/PROTOCOL.md` exists for this reason). The repair is to report the declared rule's winner, and to mention the other metric as an observation.

**Why a researcher cares.** `code/03_train_tiny_gpt.py` selects among checkpoints by validation loss (line 149, `if vl < best:`), so its final "val loss" is the minimum over all evaluations: a selected number, not an untouched one. [Chapter 42, section 42.4](../../../tutorial/42_evaluation.md) names the general effect after Goodhart: "Repeatedly choosing prompts and checkpoints on a public test makes it a selection signal." A paper's hyperparameter search is a candidate collection, and the honest description says how many candidates there were and on which data the winner was chosen.

## 6. Baselines answer limited, concrete questions

A **baseline** is a specified reference procedure that makes the result easier to interpret. “The model obtains many correct predictions” is weak evidence if nearly all examples share a class. We fit two baselines using training data only and freeze both before reading test rows.

The constant-frequency predictor ignores x. If the training sample contains k positives among n rows, set

```text
p = (k+1)/(n+2),    z = ln(p/(1−p)).
```

The added one count for each class keeps p strictly between zero and one, making BCE finite even for an all-one-class training sample. This is a declared smoothing rule. No Bayesian interpretation is needed or claimed. With our odd training size, thresholding at p≥1/2 predicts the training majority. It checks whether input-dependent learning adds useful information beyond an observed class frequency.

The affine baseline uses `z=x₁w₁+x₂w₂+b`, with three parameters initialized to zero. It uses Adam at rate .01 with the same 60 epochs, batch size, and shuffled row order as the dense candidates. Its parameter count and arithmetic cost differ, so matching update count is not matching total compute.

For a batch with design matrix X and labels y, differentiate the logit:

```text
d = (sigmoid(z)−y)/m,   ∇w = Xᵀd,   ∂L/∂b = Σᵢ dᵢ.
```

These are an affine layer's derivatives with no hidden tanh path. The baseline code implements them independently and checks every parameter against a centered finite difference. Chapter 01's XOR contradiction also applies to four corner points in this population, so an affine decision rule cannot classify every population pair correctly. That representational limitation does not tell us the exact error of the finite-budget fitted baseline. Its measured result remains an observation of this fit.

Baselines are not added to the validation candidate collection, and the runner does not replace the selected dense model with the best test performer. Both baseline results are descriptive comparisons. We do not call a difference statistically significant, derive a confidence interval for the difference, or select a winner among all test-scored models.

### Step by step: two baselines computed by hand

This part slows down the constant-frequency predictor and the affine baseline's gradient.

**Say it aloud.**

- `p = (k+1)/(n+2)`. "p equals k plus one, over n plus two." By meaning: "the share of label-one rows, after adding one imaginary row of each class."
- `z = ln(p/(1−p))`. "z equals the natural log of p over one minus p." By meaning: "the logit whose sigmoid is p." The quantity `p/(1−p)` is called the **odds**, so `z` is the "log-odds".
- `d = (sigmoid(z)−y)/m`, `∇w = Xᵀd`, `∂L/∂b = Σᵢ dᵢ`. "d equals sigmoid of z minus y, over m; the gradient with respect to w equals X transpose times d; the partial derivative of L with respect to b equals the sum of the d sub i."
- A **baseline** is a simple reference procedure. Say "the model made fewer test errors than the constant baseline", not "the model works".

**How to think about it.**

1. What question does the constant baseline answer? "How well can one do without looking at the input at all?" On a population with classes of equal size the answer is an error of 1/2.
2. What question does the affine baseline answer? "How well does a model with no hidden layer do under the same budget?"
3. What kind of object is `d`? A vector with one entry per row of the batch: the derivative of the batch mean loss with respect to each logit.
4. What is fixed? Both baselines are fitted on training rows only and frozen before the test rows exist.
5. What would break the comparison? Tuning the baseline less carefully than the model, or fitting the baseline on different rows.
6. What is it not saying? A model that beats a baseline on one test sample has not been shown to beat it on the population; section 8's bound is for one classifier's error, not for a difference.

**By hand, every step.**

Task A: the constant predictor for the laboratory's training sample. Snippet NN07-02 counted `k = 126` rows with label 1 among `n = 257`.

1. `p = (126 + 1)/(257 + 2) = 127/259 ≈ 0.490347`.
2. `1 − p = 132/259`.
3. Odds: `p/(1−p) = 127/132`.
4. Logit: `z = ln(127/132) ≈ −0.038615`.
5. `p < 1/2`, so the predicted class is 0 for every input. Class 0 is the training majority (131 rows against 126).
6. Population error of "always class 0": the share of the population with label 1, which is `1/2` (section 1).
7. Check of the smoothing at an extreme: `k = 0`, `n = 5` gives `p = 1/7`, not 0, so `ln p` is finite.

Task B: the affine gradient for three rows. Inputs (rows of X): `(1/2, 1)`, `(−1, 1/2)`, `(1, −1)`. Probabilities `0.7, 0.4, 0.2`. Labels `1, 0, 1`. Batch size `m = 3`. (The probabilities and labels are those of the section's exercise 10.)

1. `p − y` for each row: `0.7 − 1 = −0.3`; `0.4 − 0 = 0.4`; `0.2 − 1 = −0.8`.
2. Divide by `m = 3`: `d = (−0.1, 0.4/3, −0.8/3) = (−3/30, 4/30, −8/30)`.
3. Bias gradient: `Σ dᵢ = (−3 + 4 − 8)/30 = −7/30 ≈ −0.233333`.
4. First weight: multiply each `dᵢ` by the first coordinate of row i and add: `(1/2)(−3/30) + (−1)(4/30) + (1)(−8/30) = −1.5/30 − 4/30 − 8/30 = −13.5/30 = −9/20 = −0.45`.
5. Second weight: `(1)(−3/30) + (1/2)(4/30) + (−1)(−8/30) = −3/30 + 2/30 + 8/30 = 7/30 ≈ 0.233333`.
6. Gradient: `∇w = (−0.45, 0.233333)`, `∂L/∂b = −0.233333`.
7. Where the division happened: once, in step 2. Steps 3 to 5 are sums.

**In Python, line by line.** The affine loss and gradient mirror `affine_loss_gradient` in `generalization/baselines.py`; the check is a centered finite difference (chapter 04).

<!-- run:NN07-16 -->
```python
import math
from fractions import Fraction

import numpy as np

k, n = 126, 257
p = Fraction(k + 1, n + 2)
print("constant baseline: p =", p, "=", round(float(p), 6), "  logit =", round(math.log(p / (1 - p)), 6),
      "  predicted class:", int(p >= Fraction(1, 2)))
print("k = 0, n = 5: p =", Fraction(0 + 1, 5 + 2))

X = np.array([[0.5, 1.0], [-1.0, 0.5], [1.0, -1.0]])
y = np.array([1.0, 0.0, 1.0])
probabilities = np.array([0.7, 0.4, 0.2])
d = (probabilities - y) / len(y)
print("d =", np.round(d, 6), "  X.T @ d =", np.round(X.T @ d, 6), "  d.sum() =", round(d.sum(), 6))


def affine_loss_gradient(theta, X, y):
    z = X @ theta[:2] + theta[2]
    loss = (np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))).mean()
    d = (1 / (1 + np.exp(-z)) - y) / len(y)
    return loss, np.append(X.T @ d, d.sum())


theta = np.array([0.3, -0.2, 0.1])
loss, gradient = affine_loss_gradient(theta, X, y)
print("at theta =", theta, ": loss", round(loss, 6))
h = 1e-6
for i, name in enumerate(("w1", "w2", "b")):
    up, down = theta.copy(), theta.copy()
    up[i] += h
    down[i] -= h
    estimate = (affine_loss_gradient(up, X, y)[0] - affine_loss_gradient(down, X, y)[0]) / (2 * h)
    print(f"  dL/d{name}: formula {gradient[i]: .8f}  centered difference {estimate: .8f}")
```

<!-- out:NN07-16 -->
```text
constant baseline: p = 127/259 = 0.490347   logit = -0.038615   predicted class: 0
k = 0, n = 5: p = 1/7
d = [-0.1       0.133333 -0.266667]   X.T @ d = [-0.45      0.233333]   d.sum() = -0.233333
at theta = [ 0.3 -0.2  0.1] : loss 0.553434
  dL/dw1: formula -0.34121749  centered difference -0.34121749
  dL/dw2: formula  0.02653994  centered difference  0.02653994
  dL/db: formula -0.13876294  centered difference -0.13876294
```

- `Fraction(k + 1, n + 2)` is the smoothed frequency, exactly `127/259`. `int(p >= Fraction(1, 2))` is the predicted class.
- `d = (probabilities - y) / len(y)`: Task B, step 2. `X.T @ d` gives both weight derivatives at once: `X.T` has shape `(2, 3)`, `d` has shape `(3,)`, the result has shape `(2,)`.
- `affine_loss_gradient` computes the logits `z = Xw + b`, the stable mean BCE, and the three derivatives. `theta[:2]` is the weight pair and `theta[2]` the bias.
- The loop checks each derivative: move one parameter up by `h` and down by `h`, and divide the change of the loss by `2h`. At this parameter vector, the analytic gradient agrees with the centered-difference estimates to the printed precision. The chain rule establishes the formula; this comparison checks its implementation at these inputs. For example, an incorrect gradient that adds `(θ₁−0.3)²` to the first component would pass here, where `θ₁ = 0.3`, but would be wrong by 1 at `θ₁ = 1.3`.

**Common mistake.** Reading "an affine rule cannot solve this task" as "the affine baseline's error is 1/2". The first is a statement about what can be represented; the second is a measurement of one fitted rule on one sample, and a fitted affine rule can be right on more than half of the rows of a particular sample. Enumerate the population to see what is exactly true for particular rules:

<!-- run:NN07-17 -->
```python
from fractions import Fraction

C = [Fraction(k, 32) for k in range(-32, 33) if k != 0]


def population_error(rule):
    wrong = sum(1 for x1 in C for x2 in C if rule(x1, x2) != (1 if x1 * x2 > 0 else 0))
    return Fraction(wrong, len(C) ** 2)


print("always class 0:        ", population_error(lambda x1, x2: 0))
print("class 1 if x1 >= 0:    ", population_error(lambda x1, x2: int(x1 >= 0)))
print("class 1 if x1 + x2 >= 0:", population_error(lambda x1, x2: int(x1 + x2 >= 0)))
print("class 1 if x1 + x2 >= 1:", population_error(lambda x1, x2: int(x1 + x2 >= 1)),
      "=", round(float(population_error(lambda x1, x2: int(x1 + x2 >= 1))), 4))
print("the true rule:         ", population_error(lambda x1, x2: int(x1 * x2 > 0)))
```

<!-- out:NN07-17 -->
```text
always class 0:         1/2
class 1 if x1 >= 0:     1/2
class 1 if x1 + x2 >= 0: 65/128
class 1 if x1 + x2 >= 1: 1489/4096 = 0.3635
the true rule:          0
```

"Always class 0" and "class 1 if `x₁ ≥ 0`" have population error exactly 1/2. "Class 1 if `x₁ + x₂ ≥ 0`" has `65/128`, slightly worse than 1/2. The rule "class 1 if `x₁ + x₂ ≥ 1`" has `1489/4096 ≈ 0.36`: it answers class 0 almost everywhere, which is right on both opposite-sign quadrants, and it answers class 1 only in the far corner of the both-positive quadrant, where it is right as well. Its errors are the whole both-negative quadrant (1024 pairs) and the rest of the both-positive quadrant (465 pairs). So an affine rule can beat the constant on this population, and chapter 01's argument shows that none can reach zero. The repair for the mistake is to report the measured error of the fitted baseline, as the laboratory's report does, and to keep the representational argument for what it proves.

**Why a researcher cares.** A result without a baseline cannot be interpreted. [Chapter 42, section 42.3](../../../tutorial/42_evaluation.md) treats a named benchmark as a protocol; part of every such protocol is the reference system. In language modelling the constant baseline has a direct counterpart: a constant predictor with training frequencies `q` has training loss `H(q) = −Σ_t q_t ln q_t`, the entropy of those frequencies, with `0 ln 0` defined as 0 for zero-frequency tokens. On validation frequencies `r`, its loss is the cross-entropy `−Σ_t r_t ln q_t`. With `q = (0.9, 0.1)`, training entropy is about `0.325083`; with `r = (0.5, 0.5)`, validation loss is about `1.203973`. These are natural-log units. An unseen validation token with `q_t = 0` makes the unsmoothed loss infinite. Compare both models on the same validation rows. Failure to beat the constant baseline does not prove that the model ignores context; context-dependent predictions can still score worse. When baselines are fitted with less care than the proposed method (fewer steps, no tuning), the reported improvement measures the difference in care.

## 7. Seal selection, then cross the test boundary

**A definition for the text below.** A **training-data fingerprint** is a content identifier used to compare the supplied training dataset with the dataset named in a checkpoint. In this laboratory, `Dataset.record()` records the role, ordered row IDs, input values `x` and labels `y`; the SHA-256 digest of that record's canonical JSON bytes (defined next) is its fingerprint. The row order matters because sampler indices refer to positions. Matching fingerprints checks content identity for this workflow; it does not prove provenance or independence.

`Dataset` stores copied, finite float64 X(N,2) and y(N,1) arrays, binary labels, row IDs, and a role. Public accessors return copies. `Trainer` and `training_batch()` reject validation/test roles. `select_candidate()` requires a validation-role dataset and complete checkpoints belonging to the supplied training fingerprint.

Selection serializes its full checkpoint and decision metadata to **canonical JSON bytes**: a deterministic encoding with sorted keys, fixed separators, and no nonfinite numbers. Its SHA-256 **digest** identifies those exact bytes. Returning a decoded record gives a new object; ordinary caller mutation cannot change the snapshot. The optimizer state includes parameters, moments, time, and hyperparameters.

`TestEvaluator` receives a delayed factory, meaning a callable that can generate test data but has not yet been invoked. Its public `evaluate()` method accepts only a sealed completed selection. A failed unsealed request does not call the factory. An accepted request consumes the gate before calling the factory, so even a failed data read cannot silently lead to repeated attempts. A second request is rejected.

The principal workflow records this order:

```text
complete all training → freeze baseline bytes → seal validation selection
→ generate the test data once → score the fixed selected model and baselines
```

The test report includes the selection digest. The experiment checks factory-call count and assertions at the generation boundary. It generates no principal test data during training or model choice.

These are checks for mistakes inside a trusted program, not a hostile-process security mechanism. A person can read the published seed, construct falsely labeled datasets, edit private state, or change the source. A hash proves byte identity when compared correctly, not authorship, independent review, or the historical time of selection. Real research also needs process discipline and, when warranted, independently controlled held-out data.

**Data leakage** means information that should be unavailable to a fitting or selection decision reaches that decision. Fitting a feature normalization mean on train+test would be leakage even without training on test labels. Trying many architectures until test accuracy rises uses test labels for development. This lab needs no fitted preprocessing: its coordinate scale is part of the declared population. A future learned preprocessing transform must be fitted on training data and then frozen along with the model.

### Step by step: leakage made on purpose, three ways, and repaired each time

The section defines **data leakage**: information that should be unavailable to a fitting or selection decision reaches that decision. This part produces leakage in three ways, measures what it does to the reported number, and repairs each one. It then slows down the two mechanisms the laboratory uses to keep its own boundary: a digest of canonical bytes, and a gate that opens once.

**Say it aloud.**

- "Fit preprocessing on train; choose candidate settings on validation; score once on test." Fit learned means, scales, vocabularies and feature-selection statistics on training rows, then apply each fitted transform unchanged to validation and test rows. Validation may choose among predeclared candidate settings, including a classification threshold if the protocol tunes it. Freeze that choice before reading test rows. For example, declare thresholds 0.5 and 0.35 and choose the lower validation error. With validation probabilities `(0.4, 0.3)` and labels `(1, 0)`, predicting class 1 at or above the threshold gives predictions `(0, 0)` and `(1, 0)`, respectively: errors `1/2` and `0/2`. Choosing 0.35 is validation selection. This chapter's laboratory instead fixes its probability threshold at 0.5.
- "Canonical JSON bytes": one fixed way of writing a record as text, so that the same record always gives the same bytes.
- "SHA-256 digest": read "shah two fifty-six". A function from bytes to 64 hexadecimal characters; changing one byte of the input changes the digest.
- "A sealed selection": the winner's parameters and the decision record, frozen as bytes, with their digest noted, before any test row is read.
- Do not say "we never trained on the test set" as if that settled it. Leakage does not need a gradient step on test rows. It needs only one number that depends on them to reach a decision.

**How to think about it.**

1. What is the claim that a test score supports? "This is how the frozen procedure performs on rows it has had no access to in any form."
2. For every number that enters fitting or selection, ask: which rows was it computed from? Training rows fit each candidate's parameters and preprocessing statistics. Validation rows may choose among the declared candidates, including threshold choices. Test rows may supply the final score after freezing the choice; using them to fit or choose anything is a leak.
3. What are the three common routes? (a) Preprocessing fitted on all rows. (b) The same observation on both sides of the split. (c) Decisions made by looking at the test score.
4. What does a leak do to the number? It makes it describe a situation that will not occur in use. Usually the number becomes too favourable; how much depends on how much the leaked quantity can absorb. The measurements below range from under one point of accuracy to thirty-seven.
5. What is the smallest example? Three numbers: the by-hand task below.
6. What is it not saying? A leak does not always make the model worse or the code wrong. The code runs. Only the meaning of the reported number changes.

**By hand, every step.**

Task A: a normalisation leak with three numbers. Training inputs: 1 and 3. Test input: 8. "Centering" means subtracting a mean.

1. Mean of the training inputs: `(1 + 3)/2 = 2`.
2. Centered with the training mean: training rows `1 − 2 = −1` and `3 − 2 = 1`; test row `8 − 2 = 6`.
3. Mean of all inputs: `(1 + 3 + 8)/3 = 4`.
4. Centered with the all-rows mean: training rows `1 − 4 = −3` and `3 − 4 = −1`; test row `8 − 4 = 4`.
5. Compare the training rows: `(−1, 1)` in step 2 and `(−3, −1)` in step 4. The numbers that the model is fitted on changed because a test row exists.
6. Change the test row from 8 to 20. Step 2 is unchanged. Step 3 becomes `24/3 = 8` and the training rows become `−7` and `−5`.
7. Conclusion: with all-rows statistics the fitted model is a function of the test inputs. That is leakage by the definition, before any accuracy is computed.

Task B: choosing by the test score, in the smallest case. Two candidates. Each has true accuracy 1/2 and they err independently. The test set has two rows.

1. One candidate's test accuracy is 0, 1/2 or 1 (0, 1 or 2 rows right) with probabilities 1/4, 1/2, 1/4. (Binomial with two trials and success probability 1/2, lesson 056.)
2. Its expected test accuracy: `0·(1/4) + (1/2)(1/2) + 1·(1/4) = 1/2`. Unbiased, for one candidate fixed in advance.
3. Now report the larger of the two candidates' test accuracies. `P(max = 0)`: both are 0: `(1/4)(1/4) = 1/16`.
4. `P(max ≤ 1/2)`: both are at most 1/2: `(3/4)(3/4) = 9/16`.
5. `P(max = 1/2) = 9/16 − 1/16 = 8/16`.
6. `P(max = 1) = 1 − 9/16 = 7/16`.
7. Expected reported accuracy: `0·(1/16) + (1/2)(8/16) + 1·(7/16) = 4/16 + 7/16 = 11/16 = 0.6875`.
8. The true accuracy of whichever candidate is reported is 0.5. The report is optimistic by `0.1875`, with no error in any calculation: the maximum of noisy numbers is larger on average than each of them.

**In Python, line by line.**

Leak 1: normalising with statistics of all the data. The first lines repeat Task A. The simulation then measures the effect on a reported accuracy. Each of 2000 repetitions makes a new small problem: 8 training rows and 100 test rows with 10 features, each feature in its own unit (a random scale), and two informative features. The classifier answers with the label of the nearest training row after standardising each feature (subtract a mean, divide by a standard deviation). The only difference between the two pipelines is which rows supply the mean and the standard deviation.

<!-- run:NN07-18 -->
```python
import numpy as np

train = np.array([1.0, 3.0])
for test_value in (8.0, 20.0):
    everything = np.append(train, test_value)
    print(f"test row {test_value:4.0f}: training rows centered with training mean {train - train.mean()}"
          f"   with all-rows mean {train - everything.mean()}")


def nearest_row_accuracy(x_train, y_train, x_test, y_test, reference):
    mean = reference.mean(axis=0)
    std = reference.std(axis=0)
    a = (x_train - mean) / std
    b = (x_test - mean) / std
    squared = ((b[:, None, :] - a[None, :, :]) ** 2).sum(axis=2)
    return (y_train[squared.argmin(axis=1)] == y_test).mean()


rng = np.random.default_rng(0)
repeats, n_train, n_test, features = 2000, 8, 100, 10
leaky = np.empty(repeats)
clean = np.empty(repeats)
for r in range(repeats):
    y = rng.integers(0, 2, n_train + n_test)
    x = rng.standard_normal((n_train + n_test, features))
    x[:, :2] += 2 * y[:, None] - 1
    x *= np.exp(1.5 * rng.standard_normal(features))
    x_train, y_train, x_test, y_test = x[:n_train], y[:n_train], x[n_train:], y[n_train:]
    leaky[r] = nearest_row_accuracy(x_train, y_train, x_test, y_test, reference=x)
    clean[r] = nearest_row_accuracy(x_train, y_train, x_test, y_test, reference=x_train)
difference = leaky - clean
print(f"mean test accuracy, statistics from all rows (leak):   {leaky.mean():.4f}")
print(f"mean test accuracy, statistics from training rows:     {clean.mean():.4f}")
print(f"mean difference: {difference.mean():+.4f}   standard error of that mean: "
      f"{difference.std() / np.sqrt(repeats):.4f}")
```

<!-- out:NN07-18 -->
```text
test row    8: training rows centered with training mean [-1.  1.]   with all-rows mean [-3. -1.]
test row   20: training rows centered with training mean [-1.  1.]   with all-rows mean [-7. -5.]
mean test accuracy, statistics from all rows (leak):   0.6956
mean test accuracy, statistics from training rows:     0.6896
mean difference: +0.0060   standard error of that mean: 0.0014
```

- The first loop prints Task A: with the training mean the training rows are `[-1, 1]` whatever the test row is; with the all-rows mean they are `[-3, -1]` or `[-7, -5]`.
- `nearest_row_accuracy` standardises both sets with the statistics of `reference`, computes every squared distance from a test row to a training row by broadcasting, and takes the label of the closest training row.
- `x[:, :2] += 2 * y[:, None] - 1` shifts the first two features by +1 for label 1 and −1 for label 0: these features carry the signal. `x *= np.exp(...)` gives every feature its own scale.
- `reference=x` is the leak (all 108 rows). `reference=x_train` is the repair (the 8 training rows).
- The shared mean cancels in each coordinate of a nearest-row distance: `(x_test−μ)/s − (x_train−μ)/s = (x_test−x_train)/s`, for nonzero scale `s`. The nearest-row accuracy change here comes from the fitted scales, not the shared centering mean. The earlier centering example establishes that transformed coordinates depend on test inputs; it does not establish a change in these distances.
- `difference.std() / np.sqrt(repeats)` is the standard error of the mean difference: the rule `σ/√m` of section 3, with m = 2000 repetitions.
- What the output shows. The leaky pipeline reports a higher accuracy by 0.6 of a point, about four standard errors from zero. This is an estimated effect in this simulation. Its size depends on this data-generating process and classifier; the count of preprocessing statistics alone does not explain or bound it. The claim attached to the leaky number is still false: it describes a system that saw the test inputs before answering.

The same route with a preprocessing step that can absorb more: choosing which features to keep. Here the labels are coin flips, so a classifier fixed independently of a fresh row has probability 0.5 of predicting its label correctly. The step keeps the 10 features, out of 2000, with the largest absolute label-signed mean. For one feature, let `n₁, n₀` be the class counts, `n = n₁+n₀`, and `μ₁, μ₀` its class means. The score is `|(n₁/n)μ₁ − (n₀/n)μ₀|`: multiply label-1 values by +1 and label-0 values by −1, sum, divide by n, then take the absolute value. With both classes present and balanced, this equals half the absolute difference between their means. With unequal counts it need not rank features by that difference. If a class is absent, compute the signed sum directly; that class's mean is undefined.

<!-- run:NN07-19 -->
```python
import numpy as np

rng = np.random.default_rng(0)
repeats, n_train, n_test, features, keep = 200, 40, 20, 2000, 10
result = {"leak": [], "repaired": []}
for r in range(repeats):
    x = rng.standard_normal((n_train + n_test, features))
    y = rng.integers(0, 2, n_train + n_test)
    x_train, y_train, x_test, y_test = x[:n_train], y[:n_train], x[n_train:], y[n_train:]
    for name, x_select, y_select in (("leak", x, y), ("repaired", x_train, y_train)):
        sign = 2 * y_select - 1
        score = np.abs((x_select * sign[:, None]).mean(axis=0))
        columns = np.argsort(score)[-keep:]
        centre_1 = x_train[y_train == 1][:, columns].mean(axis=0)
        centre_0 = x_train[y_train == 0][:, columns].mean(axis=0)
        to_1 = ((x_test[:, columns] - centre_1) ** 2).sum(axis=1)
        to_0 = ((x_test[:, columns] - centre_0) ** 2).sum(axis=1)
        result[name].append(((to_1 < to_0).astype(int) == y_test).mean())
print("labels are coin flips; the true accuracy of any method is 0.5")
print(f"features selected using all rows (leak):       mean test accuracy {np.mean(result['leak']):.4f}")
print(f"features selected using training rows only:    mean test accuracy {np.mean(result['repaired']):.4f}")
```

<!-- out:NN07-19 -->
```text
labels are coin flips; the true accuracy of any method is 0.5
features selected using all rows (leak):       mean test accuracy 0.8718
features selected using training rows only:    mean test accuracy 0.4953
```

- `score` is the absolute mean of `±x`, with the sign given by the label. For labels `(1,1,1,0)`, a constant feature `(10,10,10,10)` scores `|(30−10)/4| = 5`, although its class means are equal. Feature `(2,2,2,−2)` scores `|(6+2)/4| = 2`, although its class means differ by 4. The code ranks the constant feature higher. With pure noise, the highest scores among 2000 features are high by chance.
- `columns = np.argsort(score)[-keep:]` are the positions of the 10 highest scores.
- The classifier is the same in both pipelines and uses training rows only: the centre of each class, and the nearer centre decides.
- In the leaky pipeline the features were selected for agreeing with the labels of all 60 rows, test rows included. Chance agreements with the test labels were selected in. The reported accuracy is far above 0.5 on data with no signal at all. With selection on the training rows only, the test accuracy returns to about 0.5.

Leak 2: the same observation on both sides of the split. A dataset is built from 200 original rows with noisy labels plus 100 copies of randomly chosen rows (as happens when records are collected twice). It is then split at random.

<!-- run:NN07-20 -->
```python
import numpy as np


def nearest_row_label(x_known, y_known, x_new):
    squared = ((x_new[:, None, :] - x_known[None, :, :]) ** 2).sum(axis=2)
    return y_known[squared.argmin(axis=1)]


rng = np.random.default_rng(1)
with_copies, deduplicated, copies_in_test = [], [], []
for r in range(300):
    x = rng.standard_normal((200, 2))
    y = (x[:, 0] > 0).astype(int)
    y = np.where(rng.random(200) < 0.25, 1 - y, y)          # flip each label with probability 0.25
    picked = rng.integers(0, 200, 100)
    X = np.vstack([x, x[picked]])
    Y = np.concatenate([y, y[picked]])

    order = rng.permutation(len(X))
    train, test = order[:200], order[200:]
    with_copies.append((nearest_row_label(X[train], Y[train], X[test]) == Y[test]).mean())
    train_rows = {tuple(row) for row in X[train]}
    copies_in_test.append(np.mean([tuple(row) in train_rows for row in X[test]]))

    unique_rows, first_position = np.unique(X, axis=0, return_index=True)
    unique_labels = Y[first_position]
    order = rng.permutation(len(unique_rows))
    cut = 2 * len(unique_rows) // 3
    train, test = order[:cut], order[cut:]
    deduplicated.append((nearest_row_label(unique_rows[train], unique_labels[train], unique_rows[test])
                         == unique_labels[test]).mean())
print(f"share of test rows that also sit in training: {np.mean(copies_in_test):.3f}")
print(f"split made with copies present (leak):   mean test accuracy {np.mean(with_copies):.4f}")
print(f"copies removed before the split:         mean test accuracy {np.mean(deduplicated):.4f}")
```

<!-- out:NN07-20 -->
```text
share of test rows that also sit in training: 0.444
split made with copies present (leak):   mean test accuracy 0.7883
copies removed before the split:         mean test accuracy 0.6116
```

- The noiseless rule is "label 1 when the first coordinate is positive"; each label is flipped with probability 0.25. The realised fraction varies between samples. The random flip cannot be predicted from the input.
- `np.vstack([x, x[picked]])` stacks the 200 rows and the 100 copies into one array of 300 rows. `rng.permutation` shuffles the row numbers; the first 200 become training.
- `copies_in_test` records, for each repetition, the share of test rows whose exact values also occur in training.
- The repair: `np.unique(X, axis=0, return_index=True)` keeps one of each distinct row and returns where it first occurred, so the label can be taken from there. The split is made after that.
- What the output shows. With copies present, about 44 percent of the test rows have a twin in training; the nearest stored row is then the twin itself, and its label is right even when it is a flipped one. The reported accuracy is far higher than the accuracy after removing copies. The lower number is the one that describes new observations.

This is a different situation from section 1, where equal input pairs arose from independent draws. There, a repeated pair is a new observation that happens to coincide, with its own label noise if there is any. Here, the copy is the same observation, with the same noise. The repair for copies is to split by observation (or by group: all rows of one patient, one document, one conversation go to the same side), not to delete coincidences from independent draws.

Leak 3: choosing a hyperparameter on the test set. K candidates all have the same true accuracy, 0.70. Each is scored on a validation set and on a test set of 200 rows. Two procedures are compared 20,000 times: report the highest test accuracy (the leak), or choose by validation accuracy and report that candidate's test accuracy (the repair).

This simulation draws independent binomial scores across candidates, repetitions and the validation/test splits. All candidates have the same true accuracy. Real models often make correlated errors on shared items, so the quantitative optimism need not match this model. If all candidates make identical predictions, every score is the same and their maximum is unchanged for every `K`. A realised maximum can also remain below the truth; the figure shows averages.

<!-- run:NN07-21 -->
```python
from fractions import Fraction
from itertools import product

import numpy as np

outcomes = [(Fraction(0), Fraction(1, 4)), (Fraction(1, 2), Fraction(1, 2)), (Fraction(1), Fraction(1, 4))]
expected_max = sum(max(a, b) * pa * pb for (a, pa), (b, pb) in product(outcomes, repeat=2))
print("two candidates, two test rows, true accuracy 1/2: expected best-of-two =", expected_max)

rng = np.random.default_rng(2)
true_accuracy, rows, repeats = 0.70, 200, 20000
print("   K  best test score (leak)  chosen on validation, scored on test  validation score of the winner")
for K in (1, 3, 10, 30, 100):
    test = rng.binomial(rows, true_accuracy, (repeats, K)) / rows
    validation = rng.binomial(rows, true_accuracy, (repeats, K)) / rows
    winner = validation.argmax(axis=1)
    honest = test[np.arange(repeats), winner]
    print(f"{K:4d}  {test.max(axis=1).mean():22.4f}  {honest.mean():36.4f}  {validation.max(axis=1).mean():30.4f}")
```

<!-- out:NN07-21 -->
```text
two candidates, two test rows, true accuracy 1/2: expected best-of-two = 11/16
   K  best test score (leak)  chosen on validation, scored on test  validation score of the winner
   1                  0.7002                                0.7002                          0.6994
   3                  0.7275                                0.7001                          0.7275
  10                  0.7491                                0.7001                          0.7491
  30                  0.7649                                0.6998                          0.7649
 100                  0.7790                                0.6998                          0.7793
```

- The first three lines are Task B by exact enumeration: `11/16`.
- `rng.binomial(rows, true_accuracy, (repeats, K))` draws, for each repetition and each candidate, the number of correct answers among 200 rows when each answer is right with probability 0.70. Dividing by 200 gives an accuracy.
- `test.max(axis=1)` is the best test score among the K candidates of one repetition. `validation.argmax(axis=1)` is the index of the candidate with the best validation score, and `test[np.arange(repeats), winner]` picks that candidate's test score in each repetition.
- What the output shows. With one candidate, both procedures report 0.70. The best-of-K test score rises with K to about 0.78 for K = 100, although no candidate is better than 0.70. The candidate chosen on validation scores 0.70 on the test set for every K: the test set has kept its meaning. The last column is the validation score of the winner, and it is inflated exactly like the leaky column. That is what section 5 meant by "the winning validation loss is development evidence".

Finally, the laboratory's two boundary mechanisms in small. This mirrors `canonical` and `digest` and the one-use rule of `TestEvaluator` in `generalization/learning.py`.

<!-- run:NN07-22 -->
```python
import hashlib
import json


def canonical(record):
    return json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


first = {"winner": "rate_0.03", "validation_bce": 0.25}
same_in_another_order = {"validation_bce": 0.25, "winner": "rate_0.03"}
changed = {"winner": "rate_0.03", "validation_bce": 0.26}
print("canonical bytes:", canonical(first))
print("digest:", hashlib.sha256(canonical(first)).hexdigest()[:16], "...")
print("same record, keys in another order, same digest:",
      hashlib.sha256(canonical(first)).hexdigest() == hashlib.sha256(canonical(same_in_another_order)).hexdigest())
print("one digit changed, same digest:",
      hashlib.sha256(canonical(first)).hexdigest() == hashlib.sha256(canonical(changed)).hexdigest())


class OneUseTestGate:
    def __init__(self, factory):
        self._factory = factory
        self.factory_calls = 0
        self._used = False

    def evaluate(self, sealed_digest):
        if sealed_digest is None:
            raise ValueError("selection is not sealed; the test data was not generated")
        if self._used:
            raise ValueError("the test set was already used once")
        self._used = True
        self.factory_calls += 1
        return len(self._factory())


gate = OneUseTestGate(lambda: ["test row"] * 738)
for attempt in (None, "abc123", "abc123"):
    try:
        print("evaluate ->", gate.evaluate(attempt), "test rows read; factory calls:", gate.factory_calls)
    except ValueError as e:
        print("ValueError:", e, "; factory calls:", gate.factory_calls)
```

<!-- out:NN07-22 -->
```text
canonical bytes: b'{"validation_bce":0.25,"winner":"rate_0.03"}'
digest: 2913f39c1d7ab4b6 ...
same record, keys in another order, same digest: True
one digit changed, same digest: False
ValueError: selection is not sealed; the test data was not generated ; factory calls: 0
evaluate -> 738 test rows read; factory calls: 1
ValueError: the test set was already used once ; factory calls: 1
```

- `json.dumps(..., sort_keys=True, separators=(",", ":"), allow_nan=False)` writes the record with its keys in alphabetical order, no optional spaces, and an error for `nan` or `inf`. `.encode("utf-8")` turns the text into bytes. Two records with equal content give equal bytes.
- `hashlib.sha256(data).hexdigest()` is the digest. The record with keys in another order has the same digest; the record with 0.26 in place of 0.25 has a different one.
- `OneUseTestGate` holds a **factory**: a function that can produce the test rows and has not been called yet. This miniature `evaluate` checks only whether its argument is `None`. Any other value, even an empty string, stands for an already validated seal; this class does not validate one. It demonstrates deferred generation and one-use accounting: reject `None` without calling the factory, accept once, then refuse reuse. The laboratory's actual seal validation is a separate check.
- The gate sets `_used` before it calls the factory, so a failure inside the factory still consumes the single use. This is the behaviour the section describes and exercise 17 asks about.

**Picture.**

![Four pairs of bars showing mean reported accuracy. For each of four cases (normalisation with all-rows statistics, feature selection on all rows, copies across the split, best of 30 on the test set) a hatched bar shows the number reported with the leak and a plain bar the number after the repair, each with its value printed above. A dashed tick on each pair marks the true accuracy where it is known.](../../figures/NN07_leakage_three_ways.png)

Look at one pair of bars at a time. The hatched bar is what the leaky procedure reports; the plain bar is what the repaired procedure reports; the numbers are printed above the bars. The vertical axis is accuracy. The first pair (normalisation) differs by under a point. The second (feature selection on noise) and the third (copies) differ by tens of points. The fourth is the best-of-30 from the last snippet. Conclude: the same category of mistake can cost half a point or thirty points, so the size of the damage cannot be guessed. The rule has to be kept in every case.

![Mean reported accuracy under independent candidate scores, against the number of candidates K on a logarithmic horizontal axis from 1 to 100. Round markers joined by a solid line, the best test score among K, rise from 0.70 to about 0.78. Square markers joined by a dashed line, the test score of the candidate chosen on validation, stay near the horizontal dotted line at the true accuracy 0.70.](../../figures/NN07_test_reuse_optimism.png)

Look first at the dotted horizontal line: the true accuracy, 0.70, of every candidate. The square markers (chosen on validation, then scored once on test) lie near it for every K. The round markers (the best test score) climb as K grows. The horizontal axis is the number of candidates tried, on a logarithmic scale. Conclude: under this simulation's independent candidate-score model, comparing more candidates increases average optimism.

**Common mistake.** Calling `fit` (or computing a mean, a vocabulary, a scale) on the whole table before splitting it, because the split happens later in the file. The code runs and the result looks slightly better. How to notice: for each preprocessing statistic, find the line that computes it and check which rows reach that line. A mechanical test is the one in snippet NN07-18: change a test row and check that nothing computed for training changes. The repair: split first; fit every statistic on the training part; apply it, frozen, to the other parts.

**Why a researcher cares.** [Chapter 42, section 42.4](../../../tutorial/42_evaluation.md) is about this for language models: "Contamination puts evaluation information into training or selection, undermining held-out claims", and "Freeze tests before training." Tokenizers and vocabularies are fitted preprocessing: build them from the training text. Benchmarks that are public for years are leak 3 at the scale of a whole field: thousands of papers choose architectures by the same test set. When you read a result, ask how many candidates were tried and on which data the winner was chosen; when you write one, say so.

## 8. Derive the test error bound with its exact scope

Condition on the training and validation information that fixes the selected classifier h. Under the ideal sampling model, each fresh test draw is independent of that information. Define

```text
Eᵢ = 1{h(Xᵢ) ≠ Yᵢ},   r̂ = (1/n) Σᵢ Eᵢ.
```

The E_i are then iid Bernoulli variables with mean R(h). Lesson 058 proves, for a fixed n and ε>0,

```text
P(|r̂−R(h)| ≥ ε | training and validation information) ≤ 2 exp(−2nε²).
```

Set the right side to δ and solve: take logarithms, rearrange to `2nε²=ln(2/δ)`, and take the positive square root. For δ=.05 and n=738,

```text
ε = sqrt(ln(40)/1476) < .05.
```

The runner reports `[max(0,r̂−ε), min(1,r̂+ε)]`. Clipping to [0,1] cannot exclude a valid probability already inside the un-clipped interval. Under repeated fresh samples with the stipulated independence, the interval procedure covers the fixed risk with probability at least .95. It is not an assertion that this already realized interval gives a .95 posterior probability to a fixed unknown risk.

Selecting on independent validation data does not require replacing n by a union-bound sample size for the three training candidates in this final selected-model statement: after conditioning on train/validation information, one classifier has already been fixed independently of test. If we instead selected using test, that argument would fail. A simultaneous bound for a prespecified collection is possible, as lesson 058 explains, but it would be a different claim and would need its stated multiplicity factor.

We report only this selected classifier's error bound. BCE can be arbitrarily large for confidently wrong logits and is not bounded by one, so the displayed Bernoulli-error formula does not automatically bound mean BCE. Dependence, distribution shift, adaptive test reuse, or stopping sample collection when a favorable interval appears also fall outside this fixed-n argument.

The known synthetic law makes the assumptions explicit. It does not let one infer that a pseudorandom generator proves iid sampling or that a model will have the same risk in the real world.

### Step by step: how uncertain a held-out error is

This part slows down the error indicators, the algebra that turns the bound into a radius ε, and the number 0.05 for 738 rows. It adds the quantity that practitioners quote most often, the binomial standard error of a held-out accuracy, computed for several test sizes, and it checks by simulation both that the bound holds and that it stops holding when the classifier is chosen by looking at the test rows.

**Say it aloud.**

- `Eᵢ = 1{h(Xᵢ) ≠ Yᵢ}`. "E sub i is the indicator that h of X sub i differs from Y sub i." By meaning: "one if the classifier is wrong on test row i, zero if it is right."
- `r̂ = (1/n) Σᵢ Eᵢ`. "r hat equals one over n times the sum of the E sub i." By meaning: "the observed share of test errors." The hat marks a quantity computed from a sample.
- `P(|r̂−R(h)| ≥ ε | training and validation information) ≤ 2 exp(−2nε²)`. "The probability that r hat differs from R of h by at least epsilon, given the training and validation information, is at most two times e to the minus two n epsilon squared." By meaning: "once the classifier is fixed, a large gap between the observed and the true error rate is unlikely, and the bound on its probability shrinks exponentially with the number of test rows."
- `ε` is epsilon, the radius of the interval. `δ` is delta, the allowed probability of failure.
- Let `r = R(h)`, the fixed classifier's population error probability. Then `SE(r̂) = √(r(1−r)/n)`. "The standard error of r hat equals the square root of the quantity r times one minus r, divided by n." By meaning: "the standard deviation of the observed error rate across possible test samples." This true standard error uses the unknown population probability r. Substituting the observed `r̂` gives the plug-in estimate `√(r̂(1−r̂)/n)`.
- How not to say it: "there is a 95 percent probability that the true error is in this interval". The true error is a fixed number; the interval is what varies from sample to sample. Say "the procedure that produced this interval covers the true error in at least 95 percent of samples".

**How to think about it.**

1. What kind of object is `r̂`? Before the test rows are drawn: a random variable, the mean of n indicator variables. After: one number, such as `21/738`.
2. What kind of object is `R(h)`? A fixed number for the fixed classifier. It is unknown in real work (and computable here only because the population is known).
3. What must be true for the bound? The classifier is fixed before the test rows are drawn, and the test rows are independent draws from the population. Then the `Eᵢ` are independent, each equal to 1 with probability `R(h)`: Bernoulli variables (lesson 056).
4. What are the two ways of expressing uncertainty here? The standard error says how large the typical fluctuation is. The Hoeffding bound of [lesson 058](../../lessons/06_probability/058_concentration_and_laws_of_large_numbers.md) gives a guaranteed radius for a chosen failure probability, with no approximation and no knowledge of `R`.
5. What would break it? Choosing the classifier after looking at the test rows (measured below), dependent test rows (copies, or many questions about one document), a test population different from the one the claim is about.
6. What is it not saying? Nothing about BCE (which is not bounded by 1), nothing about another population, nothing about the difference between two models.

**By hand, every step.**

Task A: solve `2 exp(−2nε²) = δ` for ε.

1. Divide both sides by 2: `exp(−2nε²) = δ/2`.
2. Take the natural logarithm of both sides: `−2nε² = ln(δ/2)`. (The logarithm is the inverse of the exponential, lesson 014.)
3. Multiply both sides by −1: `2nε² = −ln(δ/2) = ln(2/δ)`. (`−ln a = ln(1/a)`.)
4. Divide both sides by `2n`, which is positive: `ε² = ln(2/δ)/(2n)`.
5. Take the positive square root, because ε is a radius: `ε = √(ln(2/δ)/(2n))`.

Task B: the numbers for `δ = 0.05`, `n = 738`.

1. `2/δ = 2/0.05 = 40`.
2. `ln 40 ≈ 3.688879`.
3. `2n = 1476`.
4. `3.688879/1476 ≈ 0.00249924`.
5. `ε = √0.00249924 ≈ 0.049992`. This is below 0.05, as the section says.
6. Check by squaring back: `0.049992² ≈ 0.0024992`. Agrees with step 4.

Task C: the interval for the laboratory's recorded result, 21 errors among 738 rows (`generalization/REPORT.md`).

1. `r̂ = 21/738 ≈ 0.028455`.
2. Lower end before clipping: `0.028455 − 0.049992 = −0.021537`. An error rate cannot be negative; clip to 0.
3. Upper end: `0.028455 + 0.049992 = 0.078447`.
4. Interval: `[0, 0.078447]`. The report prints `[0, .078447692]`.

Task D: the binomial standard error.

- What may be assumed: the `Eᵢ` are independent Bernoulli variables with `P(Eᵢ = 1) = R`. Here `R` abbreviates the same population error `R(h) = r`, not the observed `r̂`.

1. `E[Eᵢ] = 1·R + 0·(1−R) = R`.
2. `E[Eᵢ²] = 1²·R + 0²·(1−R) = R`. (An indicator equals its own square.)
3. `Var(Eᵢ) = E[Eᵢ²] − (E[Eᵢ])² = R − R² = R(1−R)`. (Lesson 055.)
4. `Var(r̂) = Var(Eᵢ)/n = R(1−R)/n`. (Variance of a mean of n independent variables: the rule `σ²/m` of section 3, with the same proof. Independence of the test rows is used here.)
5. `SE(r̂) = √(R(1−R)/n)`.
6. `R` is unknown, so the reported standard error substitutes `r̂`: `√(r̂(1−r̂)/n)`.
7. The product `R(1−R)` is largest at `R = 1/2`, where it is `1/4`; so in every case `SE ≤ 1/(2√n)`.

Numbers for an observed error rate of 0.10 (accuracy 0.90), where `r̂(1−r̂) = 0.09` and `√0.09 = 0.3`:

| Test rows n | √n | SE = 0.3/√n | In accuracy points | Worst case 0.5/√n |
| ---: | ---: | ---: | ---: | ---: |
| 100 | 10 | 0.0300 | 3.0 | 0.0500 |
| 400 | 20 | 0.0150 | 1.5 | 0.0250 |
| 738 | 27.166 | 0.0110 | 1.1 | 0.0184 |
| 1,600 | 40 | 0.0075 | 0.75 | 0.0125 |
| 10,000 | 100 | 0.0030 | 0.3 | 0.0050 |

Read the table as uncertainty for one fixed classifier. On 400 iid rows at 90 percent accuracy, its estimated standard error is 1.5 points. Four times the rows halves this standard error. Neither value determines the uncertainty of a difference between two models scored on the same rows.

**Two scores on the same rows.** Let `A_i` and `B_i` be the new and old classifiers' correctness indicators on row `i`. Define `D_i = A_i − B_i`: `+1` for an improvement, `−1` for a regression, and `0` for agreement. The observed accuracy gain is `D̄ = (1/n)Σ_i D_i`. For two classifiers fixed independently of iid evaluation rows,

```text
Var(D̄) = Var(D_i)/n
        = [Var(A_i) + Var(B_i) − 2 Cov(A_i,B_i)]/n.
```

The first equality uses independence between rows, not between models. The second expands a squared difference (lesson 055). The covariance is essential: two marginal accuracies do not say which rows changed. If `u` rows improve and `v` regress, the empirical mean of `D` is `(u−v)/n` and its empirical second moment is `(u+v)/n`. Subtract the squared mean to estimate its variance, then divide by `n` and take the square root for a plug-in paired standard error. This estimate is not a hypothesis test or a guaranteed interval.

<!-- run:NN07-31 -->
```python
import math

n, old_correct, gain = 1319, 1030, 13
p = old_correct / n
print(f"old accuracy SE: {math.sqrt(p * (1 - p) / n):.6f}")
for lost in (0, 200):
    gained = lost + gain
    mean_d = (gained - lost) / n
    second_moment = (gained + lost) / n
    paired_se = math.sqrt((second_moment - mean_d ** 2) / n)
    print(f"improved {gained:3d}, regressed {lost:3d}: gain {mean_d:.6f}, paired SE {paired_se:.6f}")
```

<!-- out:NN07-31 -->
```text
old accuracy SE: 0.011389
improved  13, regressed   0: gain 0.009856, paired SE 0.002720
improved 213, regressed 200: gain 0.009856, paired SE 0.015405
```

Both cases have 1,030 old correct answers and 1,043 new correct answers. In the first, 13 rows change and all improve; in the second, 413 change and the net gain is still 13. The same marginal scores give very different uncertainty for their difference. Keep the paired row outcomes and choose an appropriate inference procedure before making a claim about the gain.

Task E: compare the Hoeffding radius with the standard error.

1. Hoeffding radius at `δ = 0.05`: `ε = √(ln 40/(2n)) = √(ln 40 / 2)/√n ≈ 1.358/√n`.
2. Worst-case standard error: `0.5/√n`.
3. Ratio: `1.358/0.5 ≈ 2.72`. The Hoeffding radius equals 2.72 worst-case standard errors, for every n.
4. For comparison: Chebyshev's inequality (lesson 058) guarantees `P(|r̂ − R| ≥ k·SE) ≤ 1/k²`, which needs `k = √20 ≈ 4.47` standard errors for a failure probability of 0.05. Hoeffding's bound is tighter here. The interval "plus or minus 1.96 standard errors" that [the statistics primer, unit 4B.9](../../../tutorial/00_math_foundations_4b_statistics_for_experiments.md) and [Chapter 42, section 42.1](../../../tutorial/42_evaluation.md) use is narrower still; it rests on a normal approximation, which this chapter does not assume.

**In Python, line by line.**

<!-- run:NN07-23 -->
```python
import math

delta, n = 0.05, 738
epsilon = math.sqrt(math.log(2 / delta) / (2 * n))
print("ln(40) =", round(math.log(40), 6), "  epsilon =", round(epsilon, 6))
errors = 21
r_hat = errors / n
print("r_hat =", round(r_hat, 6), "  interval = [", round(max(0.0, r_hat - epsilon), 6), ",",
      round(min(1.0, r_hat + epsilon), 6), "]")

print("     n   SE at r = 0.10   SE at r = 0.50   Hoeffding radius   radius / worst-case SE")
for size in (100, 400, 738, 1600, 10000):
    se_10 = math.sqrt(0.10 * 0.90 / size)
    se_50 = math.sqrt(0.50 * 0.50 / size)
    radius = math.sqrt(math.log(2 / delta) / (2 * size))
    print(f"{size:6d}   {se_10:14.4f}   {se_50:14.4f}   {radius:16.4f}   {radius / se_50:22.3f}")
print("rows needed for a radius of 0.01:", math.ceil(math.log(2 / delta) / (2 * 0.01 ** 2)))
```

<!-- out:NN07-23 -->
```text
ln(40) = 3.688879   epsilon = 0.049992
r_hat = 0.028455   interval = [ 0.0 , 0.078448 ]
     n   SE at r = 0.10   SE at r = 0.50   Hoeffding radius   radius / worst-case SE
   100           0.0300           0.0500             0.1358                    2.716
   400           0.0150           0.0250             0.0679                    2.716
   738           0.0110           0.0184             0.0500                    2.716
  1600           0.0075           0.0125             0.0340                    2.716
 10000           0.0030           0.0050             0.0136                    2.716
rows needed for a radius of 0.01: 18445
```

- `math.log` is the natural logarithm. `epsilon` is Task A's formula; the printed value is Task B's.
- `max(0.0, …)` and `min(1.0, …)` clip the interval to the range of an error rate.
- The loop prints the two standard-error columns of the table, the Hoeffding radius, and their ratio, which is 2.716 on every line.
- The last line inverts the formula: `n ≥ ln(2/δ)/(2ε²)`. A radius of one point needs more than eighteen thousand test rows. `math.ceil` rounds up to a whole number of rows.

Now check the bound by simulation, and then break its hypothesis on purpose.

The candidate scores in the selection part below are independent binomial draws, including independence between candidates. This models one dependence pattern, not every collection of classifiers evaluated on shared rows.

<!-- run:NN07-24 -->
```python
import math

import numpy as np

rng = np.random.default_rng(0)
n, delta, samples = 738, 0.05, 200000
epsilon = math.sqrt(math.log(2 / delta) / (2 * n))
print("bound on the miss probability:", delta)
for true_error in (0.5, 0.1, 0.03):
    r_hat = rng.binomial(n, true_error, samples) / n
    miss = np.abs(r_hat - true_error) >= epsilon
    print(f"fixed classifier, true error {true_error:4.2f}: SE {math.sqrt(true_error * (1 - true_error) / n):.4f}"
          f"  measured SD of r_hat {r_hat.std():.4f}  miss rate {miss.mean():.5f}")

true_error, samples = 0.30, 20000
for K in (1, 10, 100, 1000):
    r_hat = rng.binomial(n, true_error, (samples, K)) / n
    best = r_hat.min(axis=1)
    miss = np.abs(best - true_error) >= epsilon
    print(f"classifier chosen as the best of {K:4d} on the test rows: mean reported error {best.mean():.4f}"
          f"  miss rate {miss.mean():.4f}")
```

<!-- out:NN07-24 -->
```text
bound on the miss probability: 0.05
fixed classifier, true error 0.50: SE 0.0184  measured SD of r_hat 0.0184  miss rate 0.00720
fixed classifier, true error 0.10: SE 0.0110  measured SD of r_hat 0.0110  miss rate 0.00001
fixed classifier, true error 0.03: SE 0.0063  measured SD of r_hat 0.0063  miss rate 0.00000
classifier chosen as the best of    1 on the test rows: mean reported error 0.3002  miss rate 0.0033
classifier chosen as the best of   10 on the test rows: mean reported error 0.2742  miss rate 0.0127
classifier chosen as the best of  100 on the test rows: mean reported error 0.2582  miss rate 0.1221
classifier chosen as the best of 1000 on the test rows: mean reported error 0.2462  miss rate 0.7369
```

- `rng.binomial(n, true_error, samples) / n` draws 200,000 test sets for one fixed classifier and returns the observed error rate of each.
- `miss` is `True` when the interval `r̂ ± ε` fails to contain the true error. Its mean is the measured miss rate.
- First block: the measured standard deviation of `r̂` equals the formula `√(R(1−R)/n)` in each row, and the miss rate is far below the bound 0.05 (the bound is a guarantee for the worst case, not an estimate).
- Second block: K classifiers, each with true error 0.30, and the one with the lowest test error is reported. For `K = 1` the miss rate is again far below 0.05. For large K it rises above 0.05, and the mean reported error falls below the true 0.30. The same formula, the same n, and the guarantee is gone, because the classifier was not fixed before the test rows were read. This is the sentence of the section: "If we instead selected using test, that argument would fail."

**Picture.**

![Log–log plot against the number of test rows n from 100 to 100,000. Three straight parallel lines of slope minus one half: a solid line for the Hoeffding radius at delta 0.05, a dashed line for the worst-case standard error at error rate 0.5, and a dotted line for the standard error at error rate 0.1. A vertical line marks n = 738, where the Hoeffding radius is 0.05.](../../figures/NN07_se_vs_n.png)

Look first at the vertical line at `n = 738` and where it meets the solid line: the radius 0.05 of this chapter. All three lines are straight and parallel on logarithmic axes, with slope −1/2: each is a constant divided by `√n`. The solid line (the guaranteed radius) is 2.72 times above the dashed line (the worst-case standard error). The horizontal axis is the number of test rows; the vertical axis is an error-rate difference. Conclude: to make any of these three quantities ten times smaller, the test set must be a hundred times larger.

**Common mistake.** Applying the one-classifier bound after the test set has been used to choose. The second block of snippet NN07-24 is the mistake, run. A related one: quoting the error bound for the mean BCE. Run the numbers for one confident error:

<!-- run:NN07-25 -->
```python
import math

for p in (0.49, 0.1, 0.01, 1e-6):
    print(f"label 1, predicted probability {p:<8}: error indicator = {int(p < 0.5)}   BCE = {-math.log(p):.3f}")
losses = [-math.log(0.99)] * 99 + [-math.log(1e-6)]
print("100 rows, 99 at probability 0.99 and one at 0.000001: error rate =", 1 / 100,
      "  mean BCE =", round(sum(losses) / 100, 4))
```

<!-- out:NN07-25 -->
```text
label 1, predicted probability 0.49    : error indicator = 1   BCE = 0.713
label 1, predicted probability 0.1     : error indicator = 1   BCE = 2.303
label 1, predicted probability 0.01    : error indicator = 1   BCE = 4.605
label 1, predicted probability 1e-06   : error indicator = 1   BCE = 13.816
100 rows, 99 at probability 0.99 and one at 0.000001: error rate = 0.01   mean BCE = 0.1481
```

The error indicator of a row is 0 or 1 whatever the confidence. The BCE of one row is unbounded: one row at probability 0.000001 contributes 13.8 and moves the mean of 100 rows from 0.01 to about 0.15. Hoeffding's inequality in the form used here needs each term to lie in an interval of length 1. How to notice the mistake: check that the quantity being averaged is bounded, and by what. The repair: bound the error rate, or use a bound whose hypotheses the loss satisfies.

**Why a researcher cares.** [Chapter 42, section 42.1](../../../tutorial/42_evaluation.md) states the standard error of an accuracy and shows the same halving from 100 to 400 to 1600 items; [the statistics primer, units 4B.6 and 4B.9](../../../tutorial/00_math_foundations_4b_statistics_for_experiments.md) derive `s/√n` and `√(p̂(1−p̂)/n)` by hand and warn to say whether n counts questions or seeds. Many benchmark sets have a few hundred to a few thousand items; on 500 iid items at 80 percent accuracy the estimated standard error of one score is about 1.8 points. A one-point gain needs the paired row outcomes to estimate the uncertainty of the difference; comparison with either marginal standard error cannot settle it. When this is misunderstood, a leaderboard is read to the first decimal although the sampling noise is ten times larger.

## 9. Exact resumption requires the whole transition state

A **checkpoint** is saved state sufficient for a specified continuation. A **resume** reconstructs that state and carries on; it is not simply loading parameters into a new optimizer. To reproduce the next update, save:

| State | Why the next behavior depends on it |
| --- | --- |
| θ, Adam m, v, t, and hyperparameters | Determine the next moment-corrected update |
| Training-data fingerprint | Prevent accidental continuation on different rows or labels |
| Epoch target and batch size | Define remaining work and batch boundaries |
| Current epoch permutation and cursor | Determine the next rows inside this epoch |
| Shuffle generator state | Determines future epoch permutations |
| Partial online loss sum and row count | Continue the reported epoch statistic exactly |

Saving a seed alone cannot recover the generator's current state unless the exact number and sequence of previous random calls is replayed. Saving only the current permutation cannot determine next epoch's permutation. Saving optimizer moments with a reset time changes bias correction. Resetting all optimizer state while keeping an advanced sampler does not reconstruct the same training process.

The checkpoint after update 137 lies inside epoch 16: 15 epochs account for 135 updates, followed by two full 32-row batches. Its cursor is 64 and its partial online count is 64. There are 403 updates remaining. The runner serializes through JSON, restores a fresh trainer, and compares every remaining batch record and the final checkpoint against uninterrupted execution using exact equality.

“Exact” here means the same operations, data, and runtime reproduce the same recorded values. It is a stronger claim than a close final loss for this environment, but not a promise of cross-version or cross-hardware bitwise equality. The source hashes and runtime metadata specify the environment used for the saved record.

`Trainer.step()` computes with temporary sampler and optimizer copies and commits them only after all calculations and accounting checks succeed. A rejected calculation leaves the current trainer state intact. This is **atomicity** at one in-memory update boundary. It does not supply filesystem crash consistency, concurrent writers, or automatic retry after process failure; those mechanisms require additional design.

### Step by step: what a checkpoint must contain

This part slows down the arithmetic of "update 137" and builds a small trainer that is stopped inside an epoch, written to JSON, restored, and compared with an uninterrupted run. Then it breaks the checkpoint in two ways.

**Say it aloud.**

- "Checkpoint": saved state from which a specified continuation can be carried out.
- "Transition state": everything the next update depends on. Say "the next step is a function of the transition state".
- "Cursor": the position in the current epoch's shuffled order where the next batch starts.
- "Generator state": the internal numbers of the pseudorandom generator now, after all calls made so far. It is not the seed. The seed is where the generator started.
- "Adam's m, v and t": the two moving averages and the step counter of the Adam optimiser (the Adam tutorial of this course). "m" and "v" are read as letters.

**How to think about it.**

1. What is the claim? "Stopping and resuming gives exactly the values an uninterrupted run gives."
2. What kind of object must be saved? Every variable that the remaining computation reads and that the code does not recompute from saved things.
3. How to find them all? Walk through one update and list every value it reads: parameters; optimiser memory; which rows come next (the order and the cursor); what the next shuffle will be (the generator state); running sums that will be reported later.
4. What is fixed and may be left out? Anything that is a pure function of saved things, or constant (the data, identified by a fingerprint so that a different file is refused).
5. What is the smallest test of a checkpoint? Run N steps without stopping; run k steps, save, load in a new object, run N − k steps; compare with `==`, not with a tolerance.
6. What is it not saying? Exact equality is claimed for the same code and runtime. It is not a promise across library versions or hardware.

**By hand, every step.** Locate update 137 of the principal experiment (257 rows, batch size 32, 60 epochs).

1. Updates per epoch: 9 (section 3, Task C).
2. Completed epochs: `137 ÷ 9 = 15` remainder `2`, because `15 · 9 = 135` and `137 − 135 = 2`.
3. So 15 epochs are complete, and update 137 is the second update of epoch 16.
4. Rows used in epoch 16 so far: two full batches, `2 · 32 = 64`. The cursor is 64.
5. The partial online loss sum covers those 64 rows.
6. Total updates: `60 · 9 = 540`. Remaining: `540 − 137 = 403`.
7. Check the remaining count another way: the rest of epoch 16 has `9 − 2 = 7` updates, and 44 further epochs have `44 · 9 = 396`. `7 + 396 = 403`.

**In Python, line by line.** The sampler mirrors `EpochSampler` in `generalization/learning.py` (same fields: order, cursor, epoch, generator state). The optimiser is gradient descent with momentum, which has one piece of memory, the velocity; Adam has three (m, v, t), and the lesson is the same. The model is one number `theta` fitted to seven values. Its per-row loss is `ℓᵢ(theta) = (theta−DATA[i])²/2`. Differentiating with `DATA[i]` fixed gives `(1/2)·2(theta−DATA[i])·1 = theta−DATA[i]`. The batch mean gradient is therefore the average of these differences, as `one_step` computes. The factor `1/2` cancels the derivative's factor 2; section 2's unscaled squared loss did not include it.

<!-- run:NN07-26 -->
```python
import json
import random

DATA = [1.0, 4.0, 2.0, 8.0, 5.0, 7.0, 3.0]


class Sampler:
    def __init__(self, rows, batch_size, seed):
        self.rows, self.batch_size, self.epoch, self.cursor = rows, batch_size, 0, 0
        self.rng = random.Random(seed)
        self.order = list(range(rows))
        self.rng.shuffle(self.order)

    def take(self):
        if self.cursor == self.rows:
            self.epoch, self.cursor = self.epoch + 1, 0
            self.order = list(range(self.rows))
            self.rng.shuffle(self.order)
        end = min(self.rows, self.cursor + self.batch_size)
        batch = self.order[self.cursor:end]
        self.cursor = end
        return batch


def one_step(theta, velocity, sampler, rate=0.1, momentum=0.9):
    batch = sampler.take()
    gradient = sum(theta - DATA[i] for i in batch) / len(batch)
    velocity = momentum * velocity + gradient
    return theta - rate * velocity, velocity, batch


def run(theta, velocity, sampler, steps, label):
    for _ in range(steps):
        theta, velocity, batch = one_step(theta, velocity, sampler)
    print(f"{label:46s} final theta = {theta!r}")
    return theta


TOTAL, STOP = 12, 5          # 3 steps per epoch: step 5 is inside epoch 2
reference = run(0.0, 0.0, Sampler(7, 3, 5401), TOTAL, "uninterrupted, 12 steps")

sampler = Sampler(7, 3, 5401)
theta, velocity = 0.0, 0.0
for _ in range(STOP):
    theta, velocity, batch = one_step(theta, velocity, sampler)
state = sampler.rng.getstate()
checkpoint = json.dumps({"theta": theta, "velocity": velocity, "epoch": sampler.epoch, "cursor": sampler.cursor,
                         "order": sampler.order, "rng_state": [state[0], list(state[1]), state[2]]})
print("checkpoint after step 5: epoch index", sampler.epoch, " cursor", sampler.cursor, " order", sampler.order,
      " JSON characters:", len(checkpoint))

saved = json.loads(checkpoint)
restored = Sampler(7, 3, 0)
restored.epoch, restored.cursor, restored.order = saved["epoch"], saved["cursor"], saved["order"]
restored.rng.setstate((saved["rng_state"][0], tuple(saved["rng_state"][1]), saved["rng_state"][2]))
full = run(saved["theta"], saved["velocity"], restored, TOTAL - STOP, "resumed from the full checkpoint")
print("exactly equal to the uninterrupted run:", full == reference)

fresh = run(saved["theta"], saved["velocity"], Sampler(7, 3, 5401), TOTAL - STOP,
            "parameters kept, sampler recreated from seed")
print("exactly equal:", fresh == reference)

restored = Sampler(7, 3, 0)
restored.epoch, restored.cursor, restored.order = saved["epoch"], saved["cursor"], saved["order"]
restored.rng.setstate((saved["rng_state"][0], tuple(saved["rng_state"][1]), saved["rng_state"][2]))
no_memory = run(saved["theta"], 0.0, restored, TOTAL - STOP, "sampler kept, optimiser memory reset")
print("exactly equal:", no_memory == reference)
```

<!-- out:NN07-26 -->
```text
uninterrupted, 12 steps                        final theta = 6.611909723584
checkpoint after step 5: epoch index 1  cursor 6  order [5, 0, 4, 1, 3, 2, 6]  JSON characters: 7485
resumed from the full checkpoint               final theta = 6.611909723584
exactly equal to the uninterrupted run: True
parameters kept, sampler recreated from seed   final theta = 5.890959323584
exactly equal: False
sampler kept, optimiser memory reset           final theta = 4.7693700617919985
exactly equal: False
```

- `Sampler.take` is the epoch logic of section 3: when the cursor has reached the end, start a new epoch with a new shuffle from the same generator; then cut the next batch.
- `one_step` reads four things: `theta`, `velocity`, the sampler (its order, cursor and generator), and the data. Those are the transition state.
- `velocity = momentum * velocity + gradient`: the optimiser's memory. The update uses the velocity, not the gradient alone.
- `sampler.rng.getstate()` returns the generator's internal state: a tuple of a version number, a tuple of 625 integers, and one more value. JSON has no tuples, so the checkpoint stores lists, and the restore converts back with `tuple(...)` before `setstate`.
- `json.dumps` and `json.loads` send the whole checkpoint through text, as a file on disk would. Python writes a float with enough digits to read back the identical float, so `theta` survives exactly.
- `restored = Sampler(7, 3, 0)` creates a sampler with an unrelated seed and then overwrites every field from the checkpoint: nothing of the seed 0 remains.
- `{theta!r}` prints the float's shortest round-tripping decimal representation on this Python runtime, not its full exact decimal expansion. For example, `repr(0.1)` is `'0.1'`, while `Fraction.from_float(0.1)` is `3602879701896397/36028797018963968`. Parsing `'0.1'` rounds back to that same float. Source 7 states that Python can "choose the shortest of these" representations (opened again on 2026-12-08).
- What the output shows. The full checkpoint reproduces the uninterrupted final value exactly (`True`). Recreating the sampler from the seed starts the shuffles again from the first epoch, so the remaining batches are different rows: `False`. Keeping the sampler and resetting the velocity to zero also gives `False`. Each of the two broken resumes still runs and still returns a plausible number, which is why the comparison with `==` is needed.

**Common mistake.** Saving "the model" (the parameters) and the seed, and calling that a checkpoint. The table in the section lists what is lost; the snippet shows two of the losses producing different results. How to notice: the test in point 5 above, run once for every training script you rely on. The repair: save the optimiser's state (`state_dict` in the laboratory and in PyTorch), the sampler's order and cursor, the generator state, and the running statistics; load all of them; test with exact equality.

**Why a researcher cares.** Long runs are interrupted: a job hits its time limit, a machine restarts. If resumption is not exact, an interrupted run and an uninterrupted run are two different experiments, and a comparison between methods is confounded with which runs happened to be interrupted. Resetting Adam's counter `t` while retaining its moments changes the bias correction and breaks exact continuation. It does not guarantee larger steps or a visible loss bump. With `β₁ = 0.9`, `β₂ = 0.999`, settled moments `m = v = 1` and next gradient `1`, the moments stay `1`. At a large correct counter the step magnitude is approximately `η`. Resetting to `t = 1` gives `η · (1/0.1)/(√(1/0.001) + 10⁻⁸) ≈ 0.316228η`, which is smaller. The Adam tutorial derives this update; the saved counter determines which correction is used. `code/03_train_tiny_gpt.py` keeps `best_state` in memory only (line 150) and has no resumable checkpoint; it does not need one for a run of minutes. For anything longer, the checkpoint contract of this section is the standard.

## 10. Read evidence by the question it answers

The [protocol](generalization/PROTOCOL.md) fixes seeds, rows, rates, budgets, comparisons, and controls. The [runner](generalization/verify.py) executes rather than merely reads stored success flags. It checks 24 named unit tests, 11 numerical comparison groups, and eight deliberate defects:

1. Training on validation-role data is rejected.
2. Selecting with test-role data is rejected.
3. Requesting test evaluation before selection is rejected without generating data.
4. Requesting test evaluation twice is rejected without a second generation.
5. Unweighted averaging of unequal-sized batch means is numerically detected for loss and gradients.
6. Dropping the last row fails epoch coverage.
7. Resetting Adam moments/time while retaining an advanced sampler fails state consistency.
8. Resetting shuffle generator state changes a later batch sequence.

The four fixture tape/manual and weighted/full comparisons plus six final-candidate tape/manual comparisons audit the dense gradients. The additional centered-difference group audits all three affine parameters. The inherited engines have their own broader numerical tests. These comparisons answer implementation questions; they do not establish population performance.

Training traces answer what optimization did under a fixed budget. Validation records show exactly how one model was chosen. Test predictions and per-row error booleans support recomputation of the final empirical error. Source hashes identify code and protocol files. The saved report records observations and limitations. Independent review asks whether the mathematics, code, and checks support the stated claims; a successful self-check is not a substitute for that review.

No metric threshold determines whether this lab's scientific workflow passes. A poorly performing selected model is still a valid recorded observation if the declared protocol was followed. Conversely, high accuracy with leakage would not pass the workflow's checks or justify the claimed interpretation.

### Step by step: which evidence answers which question

This section lists the laboratory's checks. There is no new formula. This part gives the way to say and to sort the kinds of evidence, and runs one "deliberate defect" so that the idea of a check that can fail is concrete.

**Say it aloud.**

- "A unit test": a small program that checks one stated behaviour of the code.
- "A deliberate defect" (also called a negative control): the code is broken on purpose in one known way, and the check must report the break. Say "the check was shown to fail when it should".
- "A numerical comparison group": the same quantity computed by two routes (for example the tape and the manual formulas) and compared.
- By meaning: "evidence is sorted by the question it answers: is the code correct, did optimisation make progress, how was the model chosen, how does the chosen model perform on fresh rows."

**How to think about it.**

1. For each piece of evidence ask: which claim does it support? A gradient check supports "the derivative code agrees with an independent numerical estimate at the tested inputs". It does not prove the derivative formula in general and says nothing about the test error.
2. Can the check fail? A check that has never been seen to fail may be checking nothing. Each of the eight defects is a demonstration that one check can fail.
3. What is fixed in advance? The protocol: seeds, rows, rates, budgets, comparisons.
4. What would not count as a failure? A poor test error. The workflow is judged by whether the declared steps were followed, and a poorly performing model honestly measured is a valid result.
5. What is it not saying? Passing all checks does not prove the scientific conclusion. It removes specific ways of being wrong.

| Question | Evidence that answers it | Evidence that does not |
| --- | --- | --- |
| Is the gradient code correct? | Tape against manual formulas; centered differences | A falling training loss |
| Did optimisation make progress under the budget? | Training traces | The test error |
| How was the model chosen? | The sealed validation record and its digest | The training loss |
| How does the chosen model perform on fresh rows? | Test errors row by row, the bound of section 8 | The validation loss of the winner |
| Was the test set used once? | The factory-call count and the access trace | A statement that it was |

**In Python, line by line.** Defect 6 of the list, in small: drop the last short batch and let a coverage check catch it. The check mirrors the idea of `audit_coverage` in `generalization/learning.py`: every row must appear exactly once per epoch.

<!-- run:NN07-27 -->
```python
import random


def epoch_batches(rows, batch_size, rng, drop_last):
    order = list(range(rows))
    rng.shuffle(order)
    batches = [order[start:start + batch_size] for start in range(0, rows, batch_size)]
    if drop_last and len(batches[-1]) < batch_size:
        batches = batches[:-1]
    return batches


def audit_coverage(batches, rows):
    seen = sorted(i for batch in batches for i in batch)
    if seen != list(range(rows)):
        missing = sorted(set(range(rows)) - set(seen))
        raise ValueError(f"epoch does not cover every row exactly once; missing rows {missing}")
    return "coverage ok"


for drop_last in (False, True):
    batches = epoch_batches(257, 32, random.Random(5401), drop_last)
    print("drop_last =", drop_last, " batches:", len(batches), " rows used:", sum(len(b) for b in batches))
    try:
        print("  ", audit_coverage(batches, 257))
    except ValueError as e:
        print("   ValueError:", e)
```

<!-- out:NN07-27 -->
```text
drop_last = False  batches: 9  rows used: 257
   coverage ok
drop_last = True  batches: 8  rows used: 256
   ValueError: epoch does not cover every row exactly once; missing rows [98]
```

- `range(0, rows, batch_size)` yields the starting positions 0, 32, 64, …, 256. The slice `order[start:start + batch_size]` stops at the end of the list, so the last batch has one row.
- With `drop_last=True` the short batch is removed: 8 batches, 256 rows.
- `audit_coverage` flattens the batches, sorts the row numbers, and compares with `0, 1, …, 256`. With the dropped batch it raises `ValueError` and names the missing row.
- The correct version passes and the broken version fails: the check has now been seen to do both.

**Why a researcher cares.** [Chapter 42, section 42.9](../../../tutorial/42_evaluation.md) ends with an "evaluation card" for the same reason: a result is a set of claims, each with its own evidence. A training curve in a paper answers "did optimisation work", and readers routinely take it as an answer to "does the method generalise". Sorting your own evidence by question, before writing, is how you avoid making that substitution yourself.

## Speaking the language

| Notation or term | Spoken reading | Meaning in this experiment |
| --- | --- | --- |
| L_D(θ) | “L sub D of theta” | Mean loss of one parameter vector on the observed dataset D |
| ∇L_B(θ) | “gradient of L sub B at theta” | Parameter derivatives of the batch mean, divided by the actual batch size |
| j* | “j star” | Index chosen by the predeclared validation rule |
| r̂ | “r hat” | Observed proportion of test classification errors |
| R(h) | “R of h” | Error probability of a fixed classifier under the declared population |
| P(A \| D) | “probability of A conditional on D” | Probability after fixing the stated information D |
| iid | “independent and identically distributed” | A joint sampling assumption, not an array format |
| epoch / step | “epoch” / “step” | One full row visit / one optimizer update |
| seal | “freeze a selection snapshot” | Preserve exact selected bytes before test access; not a cryptographic signature |

## Translation practice

Translate “At fixed parameters, weight each batch mean by its fraction of all rows” into both an equation and Python. The example intentionally includes a short batch. Predict both printed values before executing.

```python
sizes = [3, 3, 1]
means = [1.0, 2.0, 4.0]
weighted = sum(size * mean for size, mean in zip(sizes, means)) / sum(sizes)
unweighted = sum(means) / len(means)
print(f"{weighted:.6f}")
print(f"{unweighted:.6f}")
```

The equation is `Σ_j(|B_j|/n)L_B_j(θ)`. The output is `1.857143` followed by `2.333333`. `=` in Python binds a name to a computed value; it does not assert a theorem for every dataset. The list has three batch means, but seven original rows determine the correct weighting.

Repair this sentence: “The test interval says there is a 95-percent probability our model generalizes to real data.” A precise replacement is: “For one classifier fixed independently of 738 fresh iid draws from the declared synthetic population, the stated interval procedure has at least 95-percent coverage for its population classification error.” This describes a procedure under assumptions, not a posterior probability, real-world transfer, or a BCE guarantee.

## Exercises

Work these before reading the solutions. Predict code behavior aloud, then use a boundary example to check your explanation.

1. Count the positive and negative examples in the full population. Explain why 257 observed training rows need not be class-balanced.
2. Two partitions contain the same input pair. Give one process in which this is permitted and another in which it violates the declared independence.
3. At a fixed θ, batches of sizes 4,4,2 have losses 2,1,5. Compute the correct dataset mean and the unweighted batch mean.
4. A final one-row minibatch has p=.8 and y=1. Find its logit derivative. What incorrect value results from dividing by the nominal batch size 32?
5. How many updates occur for 257 rows, batch size 32, and 60 epochs? What changes if the final batch is silently dropped?
6. Reproduce the two-example sequential-gradient calculation at θ=1 with η=.2. Compare it with one whole-dataset step.
7. Validation losses for candidates in declared order are .4,.3,.3. Which is chosen? Would an exact tie occur for .3000000001 versus .3?
8. For positive labels and probabilities .6,.6 versus .99,.49, explain why choosing by accuracy and choosing by BCE disagree.
9. A training dataset has n=5 and k=4 positives. Compute the constant baseline's probability and predicted class. Repeat for k=0.
10. Derive the affine bias gradient for three examples with probabilities .7,.4,.2 and labels 1,0,1. Explain where the division occurs.
11. At update 137 in the principal experiment, give the current epoch number, completed epochs, cursor, and number of updates remaining.
12. You save θ and a shuffle seed, then recreate a fresh Adam optimizer. Identify at least four missing state items that can change continuation.
13. The test set has 74 errors among 738 rows. Give its empirical error and the declared Hoeffding interval to three decimal places. State the interpretation correctly.
14. Why does choosing among three candidates on independent validation data not require a factor of three in the final selected-model test bound? When would that reasoning fail?
15. The selected model's test error is lower than both baselines. State one justified descriptive claim and two unjustified stronger claims.
16. Explain why the error bound cannot be copied onto mean BCE. Give a probability/label pair with BCE greater than one.
17. A test factory raises an exception after the gate accepted a seal. Should the same gate try again automatically under this protocol? Explain the code's attempt count.
18. A program's source hash matches its saved report. Does that prove the report was produced before the programmer viewed test labels? Explain which evidence remains needed.
19. A batch-loss calculation fails after the temporary sampler advanced. What should happen to the trainer's public checkpoint? What stronger form of crash safety is not provided?
20. Design a future experiment about initialization sensitivity without selecting the best seed. State what must be declared, preserved, and kept separate from this existing test record.

## Worked solutions

1. Equal signs give `32·32+32·32=2048` positives; opposite signs give 2048 negatives. Class probability is 1/2, but finite iid class counts vary. A balanced population does not force a balanced sample, and an odd size cannot have equal integer counts.
2. Independent draws with replacement can coincide in value. Copying an observed training record into test creates dependence and reuses that observation. Distinct filenames or IDs alone do not distinguish those generating processes.
3. The correct mean is `(4·2+4·1+2·5)/10=22/10=2.2`. The unweighted mean is `8/3`, about 2.667. The last batch is smaller and must contribute one-fifth, not one-third, of total weight.
4. The correct derivative is `(.8−1)/1=−.2`. Dividing by 32 yields −.00625, which is the derivative of a differently scaled quantity. A negative derivative means increasing the logit locally decreases this positive-label loss.
5. Nine updates per epoch give 540. Dropping the last row gives eight per epoch and 480 updates, with one omitted draw each epoch. The omitted identity may change after shuffling; that does not satisfy “every row once per epoch.”
6. With per-example step size η/2=.1, θ₁=.9 and the second derivative is −1.1, giving θ₂=1.01. The whole-dataset gradient at 1 is zero, so its step stays at 1. This is `1+η²/4`, not an arithmetic disagreement in the fixed-θ identity.
7. The second candidate is chosen: it is the first attaining .3. Values .3000000001 and .3 are unequal under the given comparison, so the smaller .3 wins even if someone would describe them informally as close.
8. A crosses the .5 threshold correctly twice. B misses the second example, but its mean BCE is `−(ln .99+ln .49)/2≈.3617`, smaller than `−ln .6≈.5108`. The selection metric and the classification metric summarize different behavior.
9. With k=4, p=5/7 and class 1. With k=0, p=1/7 and class 0. Both logits are finite because 0<p<1. The smoothing prevents zero assigned probability without changing this sample's majority class.
10. The bias enters each logit with derivative one, so its derivative is `[(.7−1)+(.4−0)+(.2−1)]/3=−.7/3≈−.233333`. Each logit derivative already includes 1/3; summing those three derivatives supplies the bias gradient with no second division.
11. There are 15 completed epochs because `15·9=135`. We are in epoch 16 after two full batches, so cursor=64 and 403 updates remain. The sampler's zero-based internal epoch index is 15; the human-readable trace says 16.
12. Missing items include Adam m, v, t and hyperparameters; the current permutation and cursor; generator state for future shuffles; the epoch target; data identity; and partial epoch loss accounting. Restoring θ alone does not define the same transition state. A seed alone names a generator's initial state, not its current state.
13. `74/738≈.100271`. The radius is about .049992, producing approximately [.050,.150] at three decimals. Under the stated independent sampling assumptions, the interval-producing procedure has at least .95 coverage for the already selected classifier's error probability. This is not a claim about BCE or a .95 posterior probability for this particular interval.
14. Conditional on train/validation information, one selected classifier is fixed independently of the fresh test sample; apply the one-classifier bound to it. If test labels influence selection, early stopping, or redesign, that conditional independence no longer holds. A separate simultaneous or adaptive argument would be needed.
15. Justified: “In this recorded test sample, the selected model made fewer errors than these two fixed baselines.” Unjustified: “It is statistically significantly better” and “It will outperform them on all real datasets.” The protocol has neither an inference procedure for risk differences nor evidence covering other populations.
16. Error indicators lie in [0,1]; BCE is not so bounded. With y=1 and p=.01, BCE is `−ln .01≈4.605`. As p tends to zero it increases without bound. The proof's boundedness assumption cannot be changed merely by renaming the metric.
17. No. The protocol counts an accepted attempt before calling the factory. Failure still leaves `factory_calls=1` and consumes the gate. A second request is rejected without a second call. This makes retries explicit rather than silently permitting repeated looks or replacement test samples.
18. No. A digest identifies content and detects changes relative to that digest; it does not prove a historical sequence or honest behavior. Here execution ordering and counted factory access support a narrower runner claim. Independent audit or externally controlled test access would be needed for stronger process assurance.
19. The public checkpoint should remain exactly unchanged because the step commits temporary state only after success. This does not guarantee on-disk checkpoint durability across power loss, atomic file replacement, concurrent-process safety, or restoration after arbitrary external side effects.
20. Declare a fixed seed list, candidate/rate rule, data policy, per-seed compute budget, aggregation and reporting rule, and evaluation plan before running. Preserve every declared run, including failures, rather than choosing the best seed. If changing the method using this lab's observed test results, treat them as development information and reserve genuinely fresh final evaluation data. Variation across seeds is an observed sensitivity summary; a population inference procedure would need its own assumptions and derivation.

## Checkpoint

Before continuing, explain the fixed-θ batch identity and give a sequential-update counterexample. Trace one checkpoint through a JSON round-trip and identify exactly which state determines the next batch and Adam update. Recompute a selected test error from individual predictions, then state the bound's assumptions without claiming real-world transfer. Deliberately break one normalization rule and one data-role rule and explain which check detects each defect.

Run the [laboratory commands](generalization/README.md), read the observed report (not included in public edition), and distinguish code correctness, deterministic resumption, validation selection, and held-out performance in your own words. This lesson supplies one complete controlled experiment. Initialization variation, regularization, distribution shift, calibration, broader uncertainty methods, real datasets, and advanced architectures remain subsequent work.

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever you train a model in batches or read a reported score.

1. **Population.** Which population is the claim about? How were the rows drawn from it? Are they independent draws, or do some share a source (a document, a patient, a copy)?
2. **Roles.** Which rows fit parameters, which rows choose among models, which rows are read once at the end? Was any row, or any statistic of it, used in more than one role?
3. **Loss on what.** For every loss or accuracy in a log or a table: on which rows, at which parameters (one model, or a running average over changing ones)?
4. **Normalisation.** Is each batch gradient divided by the number of rows actually in the batch, once? Is any average of batch averages weighted by batch size?
5. **Counting units.** Steps, epochs and examples processed: which one is the budget, and is it equal across the things being compared?
6. **Noise.** What is the sampling scheme? At fixed parameters, compare `σ/√m` with the gradient norm for independent draws with replacement; multiply by `√((n−m)/(n−1))` for a uniform subset. Does a changing-parameter training claim require more than this calculation?
7. **Selection.** How many candidates were tried? By which declared rule and on which rows was the winner chosen? Is the reported number the winner's selection score (optimistic) or a fresh measurement?
8. **Uncertainty.** How many independent test rows? For one score, what is the estimated standard error `√(r̂(1−r̂)/n)`? For a difference on shared rows, retain paired outcomes and estimate the difference's uncertainty, including covariance. Was either model chosen using those rows?
9. **Scope.** What does the bound or interval assume (fixed classifier, independent rows, bounded quantity), and does this use satisfy it?
10. **Resumption.** If the run was interrupted, was the full transition state restored, and was that tested with exact equality?

### Where this lives in real systems

Every pointer below was opened and checked on 2026-12-08.

- Batch, step and epoch defined in one paragraph: [Chapter 3, section 3.9](../../../tutorial/03_neural_networks_from_zero.md).
- A minibatch drawn with replacement by `torch.randint`: `code/03_train_tiny_gpt.py` lines 111 to 115. The train and validation split by position: lines 104 and 105. Validation loss averaged over eight batches because "one batch is too noisy": lines 127 to 134. Checkpoint selection by validation loss: lines 149 to 150.
- The paper's batching by token count and the note on gradient accumulation: [Chapter 10, section 10.7](../../../tutorial/10_training_and_inference.md).
- Standard error of an accuracy, the worked example with 100, 400 and 1600 items, and the planning formula for the number of items: [Chapter 42, section 42.1](../../../tutorial/42_evaluation.md).
- Contamination, Goodhart's law and "Freeze tests before training": [Chapter 42, section 42.4](../../../tutorial/42_evaluation.md).
- The standard error of a mean derived by hand, and the proportion as a mean of ones and zeros: [statistics primer, units 4B.6 and 4B.9](../../../tutorial/00_math_foundations_4b_statistics_for_experiments.md).
- The variance of an independent average, `σ²/m`: [lesson 055](../../lessons/06_probability/055_variance_covariance_and_correlation.md). Hoeffding's inequality and the sample size 738: [lesson 058](../../lessons/06_probability/058_concentration_and_laws_of_large_numbers.md).
- The laboratory of this chapter: `generalization/learning.py` (`generate`, `EpochSampler`, `select_candidate`, `hoeffding_error_interval`, `TestEvaluator`), `generalization/baselines.py`, and the recorded result in `generalization/REPORT.md` (21 errors among 738 test rows; interval `[0, .078447692]`).

### A small investigation

Section 3 measured the law `σ/√m` for independent sampling with replacement on an affine model at one arbitrary parameter vector. Two questions remain open. Does the law hold for the chapter's 2–8–1 tanh network, whose per-example gradients have 33 coordinates? And does the amount of noise relative to the gradient stay the same during training?

- **Prediction, written before running.** (1) The slope of log spread against log batch size is −1/2 for the network, both at initialisation and after training, because the derivation used nothing about the model: only that a batch is an average of independently drawn per-example gradients. (2) After training, the whole-dataset gradient is smaller (the loss is closer to a minimum), while individual examples still pull in different directions; so the ratio σ / ‖whole-dataset gradient‖ is larger after training than at initialisation.
- **Method.** The 257 training rows of the laboratory (seed 1101). A 2–8–1 tanh network with weights drawn at the scale of `initial_parameters` in `generalization/learning.py`. Per-example gradients for all 33 parameters, computed with the reverse formulas of chapter 03. For batch sizes 1 to 64, 4000 batches with replacement; the root-mean-square distance from the whole-dataset gradient; a straight line fitted to the logarithms. Then 300 whole-dataset gradient steps with rate 1, and the same measurement again.
- **Criterion, decided before running.** Prediction (1) passes if both fitted slopes lie between −0.55 and −0.45. Prediction (2) passes if the ratio after training is larger than the ratio before.

The code stores `W1` with shape `(2,8)`: inputs index rows and hidden units index columns, so the forward expression is `X @ W1`. The laboratory stores `W₁` with shape `(8,2)` and uses `X @ W₁.T`. These are transposed storage conventions for the same map. Here `b1` has shape `(8,)` and broadcasts over examples; the flattening order of its weight gradient follows this snippet's convention. Snippet NN07-06 uses the same input-by-hidden convention with 16 hidden units.

<!-- run:NN07-28 -->
```python
import math
import random

import numpy as np

C = [k / 32 for k in range(-32, 33) if k != 0]
rng_data = random.Random(1101)
n = 257
X = np.array([[rng_data.choice(C), rng_data.choice(C)] for _ in range(n)])
y = (X[:, 0] * X[:, 1] > 0).astype(float)

rng = np.random.default_rng(4301)
W1 = rng.uniform(-1, 1, (2, 8)) / math.sqrt(2)
b1 = np.zeros(8)
W2 = rng.uniform(-1, 1, 8) / math.sqrt(8)
b2 = 0.0


def per_example_gradients():
    h = np.tanh(X @ W1 + b1)
    z = h @ W2 + b2
    loss = (np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))).mean()
    d = 1 / (1 + np.exp(-z)) - y                       # one number per row, not yet divided by n
    dh = d[:, None] * W2[None, :] * (1 - h * h)        # shape (n, 8)
    g_W1 = X[:, :, None] * dh[:, None, :]              # shape (n, 2, 8)
    g_W2 = d[:, None] * h                              # shape (n, 8)
    return loss, np.concatenate([g_W1.reshape(n, 16), dh, g_W2, d[:, None]], axis=1)


def measure(label):
    loss, G = per_example_gradients()
    full = G.mean(axis=0)
    sigma = math.sqrt(((G - full) ** 2).sum(axis=1).mean())
    sizes = [1, 2, 4, 8, 16, 32, 64]
    spread = []
    for m in sizes:
        batch = G[rng.integers(0, n, (4000, m))].mean(axis=1)
        spread.append(math.sqrt(((batch - full) ** 2).sum(axis=1).mean()))
    slope = np.polyfit(np.log(sizes), np.log(spread), 1)[0]
    ratio = sigma / np.linalg.norm(full)
    print(f"{label}: loss {loss:.4f}  gradient shape {G.shape}  |whole-dataset gradient| {np.linalg.norm(full):.4f}"
          f"  sigma {sigma:.4f}")
    print(f"   fitted slope {slope:.3f}   sigma / |gradient| = {ratio:.1f}"
          f"   with-replacement equality m (rounded): {ratio ** 2:.0f}")
    q = ratio ** 2
    subset_threshold = n * q / (n - 1 + q)
    print(f"   smallest subset with noise <= gradient: {math.ceil(subset_threshold)} distinct rows")
    print(f"   m=32 RMS noise: with replacement {sigma / math.sqrt(32):.9f};"
          f" without replacement {sigma / math.sqrt(32) * math.sqrt((n - 32) / (n - 1)):.9f}")
    return full


full = measure("at initialisation")
for step in range(300):
    loss, G = per_example_gradients()
    g = G.mean(axis=0)
    W1 -= 1.0 * g[:16].reshape(2, 8)
    b1 -= 1.0 * g[16:24]
    W2 -= 1.0 * g[24:32]
    b2 -= 1.0 * g[32]
measure("after 300 steps  ")
```

<!-- out:NN07-28 -->
```text
at initialisation: loss 0.6954  gradient shape (257, 33)  |whole-dataset gradient| 0.0417  sigma 0.7310
   fitted slope -0.500   sigma / |gradient| = 17.5   with-replacement equality m (rounded): 308
   smallest subset with noise <= gradient: 141 distinct rows
   m=32 RMS noise: with replacement 0.129217657; without replacement 0.121141554
after 300 steps  : loss 0.0717  gradient shape (257, 33)  |whole-dataset gradient| 0.0126  sigma 0.6403
   fitted slope -0.497   sigma / |gradient| = 50.7   with-replacement equality m (rounded): 2572
   smallest subset with noise <= gradient: 234 distinct rows
   m=32 RMS noise: with replacement 0.113186877; without replacement 0.106112697
```

How the snippet works. `per_example_gradients` returns an array with one row per training row and 33 columns: 16 for `W1`, 8 for `b1`, 8 for `W2`, 1 for `b2`. It does not divide by `n`, because each row is the gradient of that row's own loss; the whole-dataset gradient is the mean of the rows. `X[:, :, None] * dh[:, None, :]` multiplies each input coordinate of a row by each hidden sensitivity of the same row (broadcasting, lesson 062). `np.polyfit(a, b, 1)` fits the straight line `b ≈ slope·a + intercept` by least squares and returns the slope first. For draws with replacement, the real-valued size at equality is `q = (σ/‖g‖)²`, from `σ/√m = ‖g‖`; a sufficient integer size is `ceil(q)`. For a uniform subset, square the corrected spread and require `q(n−m) ≤ (n−1)m`. Add `qm` to both sides, then divide by `n−1+q > 0`: `m ≥ nq/(n−1+q)`. The code rounds that threshold upward. Both are calculations at fixed parameters independent of the sample.

- **Result.** Both predictions pass. The fitted slopes are −0.500 at initialisation and −0.497 after training, inside the range −0.55 to −0.45. The ratio σ / ‖gradient‖ is 17.5 at initialisation and 50.7 after 300 steps, during which the loss fell from 0.6954 to 0.0717. The norm of the whole-dataset gradient fell from 0.0417 to 0.0126, while σ fell only from 0.731 to 0.640. The equality thresholds of about 308 and 2572 refer to independent draws with replacement; repeats allow more draws than stored rows. After training, `q ≈ 2572.414668`. For a uniform subset of the 257 distinct rows, `m ≥ 257q/(256+q) ≈ 233.738913`, so 234 rows suffice. At `m = 32`, the with-replacement spread is about `0.113186877`; the without-replacement spread is about `0.106112697`, after multiplication by `√(225/256)`. The latter sampling scheme matches the laboratory's subsets, but this fixed-parameter calculation does not describe every conditional update inside a shuffled epoch.
- **What would have changed my mind.** A fitted slope outside the declared range would prompt a check of Monte Carlo variation, sampling and averaging. One finite-sample discrepancy alone would not prove a bug or dependence. A ratio that fell during training would contradict the reasoning in prediction (2).
- **What this shows and does not show.** It shows the square-root law for a nonlinear network at two parameter vectors, and that the noise-to-gradient ratio is not a constant of the problem. It does not show which batch size trains fastest or generalises best: that depends on the optimiser, the learning rate and the budget, and is an experiment with its own protocol. It was measured for one seed.

### Say it in one minute

Practise this aloud until you can say it without reading.

"The training loss is the average of the per-example losses, so its gradient is the average of the per-example gradients. A minibatch gradient averages sampled row gradients. At parameters fixed independently of the sample, independent uniform draws with replacement give an unbiased estimate with RMS spread sigma over square root m: four times the batch, half the noise. A uniform subset of m distinct rows from n greater than one adds the factor square root of (n minus m) over (n minus one). A full subset has no sampling noise. Each batch mean divides by the rows actually in that batch, once; a short last batch divides by its own size, and averages of batch means are weighted by size. An epoch visits every row once in a shuffled order; a step is one update. Steps taken one after another are not the same as one whole-dataset step, because each gradient is taken at parameters the previous step has moved. Exact empirical minimisation in a fixed class gives expected training loss no greater than expected population loss, using the same loss on iid rows. That proof does not cover every fitting rule. I keep three roles: training rows change parameters, validation rows choose among finished candidates by a rule declared in advance, and test rows are read once after the choice is sealed. Leakage is any information crossing those lines: preprocessing fitted on all rows, the same observation on both sides, or choosing by the test score. For a classifier fixed before the test rows are read, the observed error rate has estimated standard error the square root of r hat times one minus r hat over n, and Hoeffding's inequality gives a guaranteed radius, about five points for 738 rows at ninety-five percent. That guarantee is about one fixed classifier on independent rows from the same population, nothing more."

## More practice, fully worked

Work each problem on paper before you read its solution. The problems go from routine to hard.

**Problem 1 (by hand: counting and weighting).** A training set has 1000 rows and the batch size is 64. (a) How many steps does one epoch take, and how large is the last batch? (b) How many steps do 3 epochs take? (c) Start a separate 12-row dataset. In one epoch at fixed parameters, three batches of sizes 5, 5 and 2 have mean losses 2, 1 and 5. Compute the dataset mean loss and the unweighted mean of the batch means.

*Solution.*

1. `1000 ÷ 64 = 15` remainder `40`, because `15 · 64 = 960` and `1000 − 960 = 40`.
2. So there are 15 full batches and one last batch of 40 rows: 16 steps per epoch.
3. Check with the ceiling formula: `(1000 + 63) // 64 = 1063 // 64 = 16`.
4. Three epochs: `3 · 16 = 48` steps.
5. Part (c): total rows `5 + 5 + 2 = 12`.
6. Weighted sum: `5·2 + 5·1 + 2·5 = 10 + 5 + 10 = 25`.
7. Dataset mean: `25/12 ≈ 2.0833`.
8. Unweighted: `(2 + 1 + 5)/3 = 8/3 ≈ 2.6667`.
9. The unweighted value is too high because the two rows of the last batch, which have a high loss, were given a weight of one third when their share of the rows is one sixth.

**Problem 2 (by hand: the spread of a batch gradient).** Four examples have per-example gradients (one coordinate) 2, −2, 4, 0. (a) Find the whole-dataset gradient and the variance σ² of one example. (b) Find the variance and standard deviation of the gradient of a batch of two rows drawn with replacement, and without replacement. (c) With independent draws with replacement from a dataset that has the same σ, how large must a batch be for the standard deviation of its gradient to be at most 0.5?

*Solution.*

1. Whole-dataset gradient: `(2 − 2 + 4 + 0)/4 = 4/4 = 1`.
2. Deviations from 1: `1, −3, 3, −1`.
3. Squares: `1, 9, 9, 1`. Sum 20.
4. `σ² = 20/4 = 5`, `σ = √5 ≈ 2.236`.
5. With replacement, `m = 2`: variance `σ²/m = 5/2`; standard deviation `√2.5 ≈ 1.581`.
6. Without replacement, `n = 4`, `m = 2`: multiply by `(n−m)/(n−1) = 2/3`: variance `(5/2)(2/3) = 5/3`; standard deviation `√(5/3) ≈ 1.291`.
7. Check step 6 by listing the six pairs: batch gradients `(2−2)/2 = 0`, `(2+4)/2 = 3`, `(2+0)/2 = 1`, `(−2+4)/2 = 1`, `(−2+0)/2 = −1`, `(4+0)/2 = 2`. Their mean is `6/6 = 1`. Deviations `−1, 2, 0, 0, −2, 1`; squares `1, 4, 0, 0, 4, 1`; sum 10; variance `10/6 = 5/3`. The same.
8. Part (c): require `σ/√m ≤ 0.5`. Square both sides (both are positive): `σ²/m ≤ 0.25`.
9. `m ≥ 5/0.25 = 20`. A batch of at least 20 rows.

**Problem 3 (find and repair the error).** A training loop logs "epoch loss" like this, for 7 rows with batch size 3. The per-row losses, in the order used, are 1, 1, 1, 2, 2, 2, 9. Find the error, show the two numbers, and repair the code.

```python
batch_losses = []
for batch in batches:
    batch_losses.append(sum(batch) / len(batch))
epoch_loss = sum(batch_losses) / len(batch_losses)
```

*Solution.*

1. The batches are `[1, 1, 1]`, `[2, 2, 2]`, `[9]`, with means 1, 2, 9.
2. The code computes `(1 + 2 + 9)/3 = 4`.
3. The mean loss over the 7 rows is `(1+1+1+2+2+2+9)/7 = 18/7 ≈ 2.571`.
4. The error: the last line gives each batch the same weight, although the last batch has one row. The single row with loss 9 gets weight 1/3 in place of 1/7.
5. The repair: accumulate the sum of the row losses and the count of rows, and divide at the end.

<!-- run:NN07-29 -->
```python
losses = [1, 1, 1, 2, 2, 2, 9]
batches = [losses[0:3], losses[3:6], losses[6:7]]

batch_losses = []
for batch in batches:
    batch_losses.append(sum(batch) / len(batch))
print("as written (wrong):", sum(batch_losses) / len(batch_losses))

total, rows = 0.0, 0
for batch in batches:
    total += sum(batch)
    rows += len(batch)
print("repaired:", round(total / rows, 6), "  direct mean of the 7 rows:", round(sum(losses) / len(losses), 6))
```

<!-- out:NN07-29 -->
```text
as written (wrong): 4.0
repaired: 2.571429   direct mean of the 7 rows: 2.571429
```

6. The repaired value equals the direct mean. Note what this number is: if the parameters changed between batches, it is the online epoch loss of section 4, correctly weighted. It is still not the loss of the final model.

**Problem 4 (explain aloud).** A colleague writes: "Our new model reaches 91.0 percent on the 500-item test set, against 90.2 percent for the old one. We tried eight learning rates and kept the one with the best test score. The new model is better." Explain aloud, in under a minute, what is wrong.

*Model answer.* "Two separate problems. First, the difference. These two marginal accuracies do not determine its uncertainty. Both models answered the same items, so retain the paired correctness indicators and estimate the standard error of their difference as section 8 derives. Comparing the gain with the standard error of one accuracy cannot establish that the test set is too small. Second, the selection. The ninety-one is the best of eight test scores. Selecting on a noisy test score can make it optimistic on average; the amount depends on candidate quality and dependence. It need not exceed truth in every realised run. Choose the learning rate on validation, then score both frozen models on fresh test rows. Declare a paired comparison and a sampling plan appropriate to the gain of interest before examining those outcomes. A small paired standard error would not repair the earlier test-based selection."

Numbers behind the answer: `√(0.9·0.1/500) = √0.00018 ≈ 0.0134`, which is 1.3 points.

**Problem 5 (coding).** Write a generator `batches(n, m, rng)` that yields the batches of one shuffled epoch, including a short last batch. Test that every row appears exactly once, that the number of batches is the ceiling of `n/m`, and that at fixed parameters the size-weighted average of the batch gradients equals the whole-dataset gradient, for `n = 10`, `m = 4` and per-example gradients `g_i = i²`.

*Solution.*

<!-- run:NN07-30 -->
```python
import random
from fractions import Fraction


def batches(n, m, rng):
    order = list(range(n))
    rng.shuffle(order)
    for start in range(0, n, m):
        yield order[start:start + m]


n, m = 10, 4
g = [Fraction(i * i) for i in range(n)]
full = sum(g) / n

epoch = list(batches(n, m, random.Random(0)))
print("batches:", epoch)
print("every row once:", sorted(i for b in epoch for i in b) == list(range(n)))
print("number of batches:", len(epoch), "  ceiling of n/m:", (n + m - 1) // m)

weighted = sum(Fraction(len(b), n) * (sum(g[i] for i in b) / len(b)) for b in epoch)
unweighted = sum(sum(g[i] for i in b) / len(b) for b in epoch) / len(epoch)
print("whole-dataset gradient:", full, "  size-weighted average of batch gradients:", weighted,
      "  unweighted:", unweighted)
```

<!-- out:NN07-30 -->
```text
batches: [[7, 8, 1, 5], [3, 4, 2, 0], [9, 6]]
every row once: True
number of batches: 3   ceiling of n/m: 3
whole-dataset gradient: 57/2   size-weighted average of batch gradients: 57/2   unweighted: 67/2
```

How it works. `range(0, n, m)` gives the starts 0, 4, 8; the slice `order[8:12]` returns the two remaining entries, so the last batch has two rows. `yield` hands out one batch at a time and resumes the loop when the next batch is requested (lesson 059). The size-weighted average equals the whole-dataset gradient exactly; the unweighted one does not, because the batch of two is over-weighted.

**Problem 6 (connects to machine learning: how large must a test set be?).** You expect an accuracy near 90 percent. (a) How many independent test items make the standard error 0.5 points? (b) How many make the Hoeffding radius at δ = 0.05 equal to 1 point? (c) A benchmark has 1,319 items and a model scores 78 percent. Give the standard error and say whether a difference of one point between two models is distinguishable from sampling noise on this ground alone.

*Solution.*

1. Part (a): `SE = √(0.9·0.1/n) ≤ 0.005`.
2. Square: `0.09/n ≤ 0.000025`.
3. `n ≥ 0.09/0.000025 = 3600` items.
4. Part (b): `n ≥ ln(2/δ)/(2ε²) = ln 40/(2·0.0001) = 3.688879/0.0002 = 18444.4`, so 18,445 items (the last line of snippet NN07-23).
5. Part (c): `SE = √(0.78·0.22/1319) = √(0.1716/1319) = √0.00013010 ≈ 0.0114`: 1.1 points.
6. The marginal standard error alone cannot decide whether the difference is distinguishable from sampling noise. For shared items, estimate the variance of paired correctness differences, including their covariance. Section 8 gives the same marginal scores with paired standard errors about 0.002720 and 0.015405. A conclusion about the gain needs a declared inference procedure as well as those outcomes; [unit 4B.15 of the statistics primer](../../../tutorial/00_math_foundations_4b_statistics_for_experiments.md) develops paired comparisons.

**Problem 7 (connects to machine learning: name the leak).** For each pipeline say whether there is leakage, of which of the three kinds, and give the repair. (a) A vocabulary of the 10,000 most frequent words is built from the whole corpus; the corpus is then split into training and test documents. (b) A corpus of news articles is split at random by sentence. (c) Twenty prompt templates are scored on the benchmark's test split; the best one is reported. (d) The learning rate is chosen by validation loss; the chosen model is scored once on the test split. (e) Images are augmented by flipping; originals and flipped copies are then split at random.

*Solution.*

1. (a) Leak of the first kind: preprocessing fitted on all rows. Which words are in the vocabulary depends on the test documents. Repair: split first; build the vocabulary from the training documents.
2. (b) Leak of the second kind: sentences of one article are on both sides, and they share topic, names and phrasing. Repair: split by article (by group).
3. (c) Leak of the third kind: choosing by the test score among twenty candidates. Repair: choose the template on a development split; score the chosen one once on the test split.
4. (d) No leak. The validation loss of the winner is a selected number and is not reported as the final score; the test split is read once.
5. (e) Leak of the second kind: a flipped copy of a training image can land in the test set. Repair: split first; augment the training part only.

**Problem 8 (hard: a proof and its check).** Rows are drawn without replacement from n rows whose values have mean ḡ and variance σ² (divisor n). Prove that the covariance of the values at two different positions is `−σ²/(n−1)`, and verify it by enumeration for the values 0, 3, 6.

*Solution.*

- What is to be shown: `Cov(G₁, G₂) = −σ²/(n−1)`.
- What may be assumed: every ordered pair of different rows is equally likely at positions 1 and 2; the same holds for any two positions (symmetry of a uniformly random order); `Var` of a sum is the sum of all variances and all covariances (lesson 055).

1. Draw all n rows, one after another. The sum `G₁ + ⋯ + G_n` is the sum of all the values, whatever the order: a constant.
2. `Var(G₁ + ⋯ + G_n) = 0`. (A constant has variance zero.)
3. Each `G_k` alone is a uniformly chosen row, so `Var(G_k) = σ²`.
4. By symmetry, `Cov(G_k, G_l)` has one common value `c` for every pair `k ≠ l`.
5. Expand: `Var(G₁ + ⋯ + G_n) = Σ_k Var(G_k) + Σ_{k≠l} Cov(G_k, G_l) = nσ² + n(n−1)c`. (There are `n(n−1)` ordered pairs.)
6. Set equal to zero (step 2): `nσ² + n(n−1)c = 0`.
7. Solve: `c = −σ²/(n−1)`.
8. Numbers: values 0, 3, 6. Mean 3. Deviations `−3, 0, 3`. `σ² = (9 + 0 + 9)/3 = 6`. Formula: `c = −6/2 = −3`.
9. Enumeration: the six ordered pairs of different rows have deviation products `(−3)(0) = 0`, `(−3)(3) = −9`, `(0)(−3) = 0`, `(0)(3) = 0`, `(3)(−3) = −9`, `(3)(0) = 0`. Their mean is `−18/6 = −3`. The same.
10. Where the hypotheses were used: "without replacement" in step 1 (with replacement the sum is not constant); "uniformly random order" in steps 3 and 4.

## Notebook

The companion notebook is [pqNN07_minibatches_and_held_out_evaluation.ipynb](../../../notebooks/prereq_steps/pqNN07_minibatches_and_held_out_evaluation.ipynb) (source of truth: `pqNN07_minibatches_and_held_out_evaluation.py` in the same folder, in Jupytext percent format). It follows this chapter's order: the population and the three samples, the two forms of BCE, the fitted constant whose training loss is too small, the overfitted network, per-example gradients and their average, batches by enumeration, an epoch traced, the spread of the minibatch gradient against batch size, sequential steps, the three leaks and their repairs, and the uncertainty of a held-out error. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the four examples, the batch size, the number of training rows and the probability of flipping each label in the overfitting experiment, the number of candidates in the test-reuse simulation, the test size and the failure probability. The notebook draws this chapter's figures live from `code/prereq_steps/figures/fNN07.py`, adds a spread-against-batch-size plot and a test-reuse plot that redraw for your own settings, and ends with five "Try it" exercises, each with a worked answer cell that runs. Open it with `.venv/bin/jupyter lab notebooks/prereq_steps/pqNN07_minibatches_and_held_out_evaluation.ipynb` from the repository root.

## Sources

The original layer records source checks on 2026-12-08. The first repair reopened primary source 7. The second repair opened primary sources 5 and 9 on 2026-12-08; the other entries retain their earlier source records and are not new checks by the second repair.

**Primary sources**

1. A. Ng, *CS229 Lecture notes, Part VI: Learning Theory*, Stanford University. <https://cs229.stanford.edu/notes2021fall/cs229-notes4.pdf>. Accessed 2026-12-08. Page 3 states the Hoeffding inequality for the mean of n iid Bernoulli variables, `P(|φ − φ̂| > γ) ≤ 2 exp(−2γ²n)`, and defines the training error (empirical risk) as the average of the indicators `1{h(x) ≠ y}`. Used in: section 8 (the bound and the radius), section 2 (empirical error). The course's own proof is in lesson 058.
2. scikit-learn developers, *scikit-learn 1.9.1 documentation*, "Common pitfalls and recommended practices", section on data leakage. <https://scikit-learn.org/stable/common_pitfalls.html>. Accessed 2026-12-08. "Data leakage occurs when information that would not be available at prediction time is used when building the model"; "The general rule is to never call `fit` on the test data"; "Always split the data into train and test subsets first, particularly before any preprocessing steps"; its example of feature selection on random data reports a test accuracy of 0.76 with the leak and 0.5 without. Used in: section 7 (leak 1 and snippet NN07-19, which is an independent re-implementation of the same experiment in NumPy; scikit-learn is not used in this chapter).
3. C. Dwork, V. Feldman, M. Hardt, T. Pitassi, O. Reingold, A. Roth, "Generalization in Adaptive Data Analysis and Holdout Reuse", arXiv:1506.02629 (submitted 8 June 2015, revised 25 September 2015). <https://arxiv.org/abs/1506.02629>. Accessed 2026-12-08. Abstract: "Reusing a holdout set adaptively multiple times can easily lead to overfitting to the holdout set itself." Used in: section 7 (leak 3), section 8 (the second block of snippet NN07-24).
4. PyTorch Contributors, *PyTorch documentation*, version 2.15, `torch.utils.data`. <https://docs.pytorch.org/docs/2.15/data.html>. Accessed 2026-12-08. `shuffle`: "set to True to have the data reshuffled at every epoch (default: False)"; `drop_last`: "set to True to drop the last incomplete batch, if the dataset size is not divisible by the batch size. If False and the size of dataset is not divisible by the batch size, then the last batch will be smaller. (default: False)". Used in: sections 3 and 10 (the short last batch; dropping it).
5. Python Software Foundation, *The Python Standard Library*, version 3.13, "random". <https://docs.python.org/3.13/library/random.html>. Accessed 2026-12-08. `choice`: "Return a random element from the non-empty sequence"; `shuffle`: "Shuffle the sequence x in place"; `sample`: "Used for random sampling without replacement"; `getstate`: "Return an object capturing the current internal state of the generator. This object can be passed to setstate() to restore the state"; "By reusing a seed value, the same sequence should be reproducible from run to run as long as multiple threads are not running." Used in: sections 1, 3 and 9.
6. Python Software Foundation, *The Python Standard Library*, version 3.13, "json". <https://docs.python.org/3.13/library/json.html>. Accessed 2026-12-08. `sort_keys`: "If True, dictionaries will be outputted sorted by key"; `separators`: "For the most compact JSON, specify (',', ':') to eliminate whitespace"; `allow_nan`: "If False, serialization of out-of-range float values (nan, inf, -inf) will result in a ValueError". Used in: sections 7 and 9.
7. Python Software Foundation, *The Python Tutorial*, version 3.13, "Floating-Point Arithmetic: Issues and Limitations". <https://docs.python.org/3.13/tutorial/floatingpoint.html>. Accessed 2026-12-08. The invariant `eval(repr(x)) == x` and "Starting with Python 3.1, Python (on most systems) is now able to choose the shortest of these"; the example `0.1 + 0.1 + 0.1 == 0.3` is `False`. Used in: section 5 (exact float comparison in the tie rule) and section 9 (a float survives the trip through its printed form; that `json` prints floats this way is shown by the snippet's `True`, not by the page).
8. NumPy Developers, *NumPy v2.5 Manual*, `numpy.random.Generator.binomial`. <https://numpy.org/doc/2.5/reference/random/generated/numpy.random.Generator.binomial.html>. Accessed 2026-12-08. "Draw samples from a binomial distribution"; `n` is the number of trials, `p` the probability of success, `size` the output shape. Used in: sections 7 and 8 (simulated test scores).

9. scikit-learn developers, *Tuning the decision threshold for class prediction*, section 3.3.1.2. <https://scikit-learn.org/stable/modules/classification_threshold.html>. Accessed 2026-12-08 in the second repair. It describes choosing a threshold "using a new validation set" for an already trained classifier. Used in: section 7, to distinguish fitting preprocessing statistics from selecting a declared threshold on validation rows.

**Secondary sources to expand with**

- Wikipedia, "Standard error", section on the correction for finite population. <https://en.wikipedia.org/wiki/Standard_error>. Accessed 2026-12-08. States the finite-population correction with the ratio `(N−n)/(N−1)` and that it applies "when sampling without replacement. If sampling with replacement, then FPC does not come into play." The chapter derives the factor itself (section 3, Task E; Problem 8) and checks it by exact enumeration; this page is a pointer for the name and the usual statement.
- The CS229 notes above (primary source 1), the rest of Part VI: the union bound over finitely many classifiers, which is the "different claim" with a multiplicity factor that section 8 mentions.
- [Chapter 42](../../../tutorial/42_evaluation.md) and [the statistics primer 4B](../../../tutorial/00_math_foundations_4b_statistics_for_experiments.md) of this repository: bootstrap intervals, the Wilson interval for proportions near 0 or 1, and McNemar's test. Those inference procedures go beyond the paired-variance calculation introduced here.
- The paper of primary source 3 in full: a method for reusing a holdout set many times with a controlled loss of validity, the constructive answer to leak 3.

**Unverified**

- I. Goodfellow, Y. Bengio, A. Courville, *Deep Learning* (MIT Press, 2016), section 8.1.3 "Batch and Minibatch Algorithms", is the usual textbook reference for "the standard error of a mean of n samples is σ/√n, so larger batches give less than linear returns". The page <https://www.deeplearningbook.org/contents/optimization.html> could not be read by the fetching tool on 2026-12-08, so nothing in this chapter is cited to it; the `σ/√m` rule is derived in section 3 and measured in snippet NN07-12.
- T. Hastie, R. Tibshirani, J. Friedman, *The Elements of Statistical Learning*, section 7.10.2, is the textbook treatment of feature selection before cross-validation. It was not opened; the same experiment is cited from primary source 2.
- That public benchmarks are affected by "leak 3 at the scale of a whole field" is stated in section 7 as a description of the mechanism; no measurement of any particular benchmark was made or cited here.
- The pronunciation "shah two fifty-six" for SHA-256 is the common spoken form; no source was opened for it.
