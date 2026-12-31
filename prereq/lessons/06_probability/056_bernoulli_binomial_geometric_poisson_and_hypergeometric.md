# 056 Bernoulli binomial geometric Poisson and hypergeometric laws

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each formula, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it.

Each of the five families is treated the same way in the added parts: the **story** (the mechanism that produces the number), the **probabilities** computed by hand for a small case and drawn as bars, the **mean and variance** derived step by step, a **simulation** with a fixed random seed that checks the derived values, and the place where the family appears in machine-learning practice. A **simulation** here means: let the computer carry out the story many times with random numbers and count what happens. A simulation does not prove a formula; it is a check that can expose a wrong one.

## Prerequisites

Complete probability lessons 051–055, counting in 019, geometric series in 015, and the exponential construction in 041. We use mass functions, independence, conditional probability, expectation, variance, and nonnegative countable sums. The distributions below are models with assumptions, not names that can be attached to data solely because the observations are integers.

## Learning goals

Derive five useful discrete probability families from counting or normalized weights. Calculate their means and variances, handle parameter boundaries, and distinguish independent sampling from sampling without replacement. Prove a Poisson limit for a fixed count, and explain what that limit does and does not justify for a finite experiment.

## A Bernoulli variable records one binary event

A **Bernoulli variable** with parameter p∈[0,1] takes value one with probability p and zero with probability 1−p. Write X~Bernoulli(p), read “X has a Bernoulli distribution with parameter p.” The symbol ~ here describes a distribution; it does not mean approximate equality.

An indicator 1_A of any event A is Bernoulli with p=P(A). Calling value one a **success** is a coding convention, not a value judgment. A component defect, a correct prediction, or a timeout can each be the event assigned one.

Because X²=X at both possible values,

```text
E[X]=p,   E[X²]=p,   Var(X)=p−p²=p(1−p).
```

At p=0 or p=1 the variable is constant and its variance is zero. Those boundaries are valid models. The expression p^x(1−p)^{1−x} is a compact mass formula for 0<p<1; at endpoints, the two explicit probabilities avoid ambiguous appearances of 0⁰.

### Step by step: the Bernoulli variable

**The story.** One question with two possible answers is asked once. Record 1 if the answer is the one you chose to call "success", and 0 otherwise. That record is a Bernoulli variable. The single number `p` is the probability of recording 1.

**Say it aloud.** Read `X ~ Bernoulli(p)` as "X is distributed Bernoulli p", or "X has the Bernoulli distribution with parameter p". The symbol `~` is read "is distributed as". Do not read it as "is approximately". "Bernoulli" is said "ber-NOO-lee". Read `P(X=1) = p` as "the probability that X equals one is p". Read `E[X] = p` as "the expectation of X is p", and by meaning as "the long-run fraction of ones is p". Read `Var(X) = p(1−p)` as "the variance of X is p times one minus p". A **parameter** is a number that selects one member of a family of distributions; here `p` selects one Bernoulli distribution out of all of them.

**How to think about it.** Ask these questions in order.

1. *What kind of object is X?* A random variable recorded as 0 or 1. Its whole probability table is two rows; at an endpoint one row has probability zero.
2. *What is the input?* One number `p` between 0 and 1, inclusive. The other probability is forced: `P(X=0) = 1 − p`, because the two must add to one.
3. *What is the event behind it?* Any event `A` gives a Bernoulli variable, its **indicator** `1_A` (lesson 053): 1 when `A` happens, 0 when it does not, with `p = P(A)`. So every probability is the mean of a Bernoulli variable.
4. *What makes the algebra short?* `0² = 0` and `1² = 1`, so `X² = X` at every outcome. Every positive integer power of X is X again: for `r = 1, 2, …`, `0ʳ = 0` and `1ʳ = 1`. This does not include exponent zero (Python gives `0 ** 0 = 1`) or negative exponents (zero has no reciprocal).
5. *What are the boundary cases?* `p = 0` (always 0) and `p = 1` (always 1). Both are constants, with variance 0.
6. *What is it not saying?* "Success" is a label for the value 1. It carries no judgement: the event coded as 1 can be a defect or an error.

**By hand, every step.** Take `p = 2/5`. The table is `P(X=0) = 3/5`, `P(X=1) = 2/5`.

1. Check: `3/5 + 2/5 = 1`.
2. Mean: `E[X] = 0 × 3/5 + 1 × 2/5 = 2/5`. (Definition of expectation, lesson 054.)
3. Second moment: `E[X²] = 0² × 3/5 + 1² × 2/5 = 2/5`. (The same as the mean, because `X² = X`.)
4. Variance by the shortcut (lesson 055): `Var(X) = E[X²] − (E[X])² = 2/5 − (2/5)² = 2/5 − 4/25 = 10/25 − 4/25 = 6/25`.
5. Check by the definition. Deviations: `0 − 2/5 = −2/5` and `1 − 2/5 = 3/5`. Squares: `4/25` and `9/25`. Weighted: `4/25 × 3/5 + 9/25 × 2/5 = 12/125 + 18/125 = 30/125 = 6/25`. The two routes agree.
6. Check by the formula: `p(1 − p) = 2/5 × 3/5 = 6/25`.

The general derivation.

1. `E[X] = 0 × (1 − p) + 1 × p = p`. (Definition.)
2. `E[X²] = E[X] = p`. (`X² = X`.)
3. `Var(X) = p − p²`. (Shortcut formula.)
4. `= p(1 − p)`. (Factor out `p`.)

Where is the variance largest? Complete the square (lesson 013):

1. `p(1 − p) = p − p²`.
2. `= 1/4 − (p² − p + 1/4)`. (Add and subtract `1/4`.)
3. `= 1/4 − (p − 1/2)²`. (`p² − p + 1/4 = (p − 1/2)²`.)
4. A square is at least 0, so `p(1 − p) ≤ 1/4`, with equality exactly when `p = 1/2`.

So a Bernoulli variable is most variable when the two answers are equally likely, and its variance is never more than `1/4` (standard deviation never more than `1/2`).

The complement, from exercise 1 of the original text: `1 − X` is 1 exactly when X is 0. So `1 − X ~ Bernoulli(1 − p)`, and its variance is `(1 − p)p`, the same number. Swapping the labels "success" and "failure" does not change the spread.

**Picture.** Look first at the left panel: two bars, at 0 and at 1, whose heights are `1 − p` and `p` and add to one. The dashed line marks the mean `p`; it lies between the two bars, at a value X never takes. Then look at the right panel: the curve is the variance `p(1 − p)` for every `p` from 0 to 1. It is zero at both ends, where X is a constant, and highest, at `1/4`, in the middle. The round marker is the case `p = 0.4` with variance `0.24`. Conclude: for `0 < p < 1`, the mean `p` lies strictly between 0 and 1, so X never takes its mean. At `p = 0` or `p = 1`, the mean equals the constant value of X. In every case the variance is fixed by the mean.

![Left: two bars of heights 0.6 and 0.4 at the values 0 and 1 with a dashed line at the mean 0.4. Right: the curve p times one minus p, zero at p equal to 0 and 1 and reaching its largest value one quarter at p equal to one half](../../figures/056_bernoulli.png)

**In Python, line by line.** First exact arithmetic, then a simulation.

<!-- run:056-01 -->
```python
from fractions import Fraction as F

import numpy as np

p = F(2, 5)
table = {0: 1 - p, 1: p}
mean = sum(x * prob for x, prob in table.items())
second = sum(x**2 * prob for x, prob in table.items())
print("table", {x: str(prob) for x, prob in table.items()})
print("mean", mean, "  second moment", second, "  variance", second - mean**2, "  p(1-p)", p * (1 - p))

print("   p    p(1-p)")
for q in [F(0), F(1, 10), F(1, 4), F(1, 2), F(3, 4), F(9, 10), F(1)]:
    print(f"{str(q):>5} {str(q * (1 - q)):>8}")

rng = np.random.default_rng(0)
draws = rng.random(100000) < float(p)
print("first ten draws:", draws[:10].astype(int))
print(f"simulated: share of ones {draws.mean():.4f} (p = {float(p)}), variance {draws.var():.4f} (p(1-p) = {float(p * (1 - p))})")
```
<!-- out:056-01 -->
```text
table {0: '3/5', 1: '2/5'}
mean 2/5   second moment 2/5   variance 6/25   p(1-p) 6/25
   p    p(1-p)
    0        0
 1/10    9/100
  1/4     3/16
  1/2      1/4
  3/4     3/16
 9/10    9/100
    1        0
first ten draws: [0 1 1 1 0 0 0 0 0 0]
simulated: share of ones 0.3986 (p = 0.4), variance 0.2397 (p(1-p) = 0.24)
```

Line by line:

- `p = F(2, 5)` is the exact fraction 2/5. `table = {0: 1 - p, 1: p}` is the two-row probability table as a dictionary: value, then probability.
- `mean` and `second` are sums over the two rows. The variance printed from the shortcut and the product `p * (1 - p)` are both `6/25`.
- The loop prints `p(1 − p)` for seven values of `p`. Read down the column: 0, then rising to `1/4` at `p = 1/2`, then falling back to 0, and symmetric (`1/10` and `9/10` give the same `9/100`).
- `rng = np.random.default_rng(0)` creates a random number generator with the seed 0, so the same numbers come out on every run.
- `rng.random(100000)` returns 100000 numbers spread evenly between 0 and 1. The comparison `< float(p)` is applied to each one and gives `True` with probability `p`. So `draws` is an array of 100000 independent Bernoulli(2/5) results, stored as `True`/`False`.
- `draws[:10].astype(int)` shows the first ten as 0s and 1s.
- `draws.mean()` treats `True` as 1 and `False` as 0, so it is the share of ones. `draws.var()` is the variance of the 100000 recorded values. Both are close to the derived `0.4` and `0.24`, and not exactly equal, because they are measurements.

**Common mistake.** Using the compact formula `p^x (1−p)^(1−x)` at an endpoint without thinking about `0⁰`. The original text warns about this. In Python, `0 ** 0` is `1`, so the formula happens to return the right answers, but the same convention is not universal: with floating-point logarithms, the **log-likelihood** `x·log(p) + (1−x)·log(1−p)` at `p = 0` and `x = 0` evaluates `0 × log(0)`, which is `0 × (−inf)` and gives `nan`. Two words used here: the **likelihood** of `p` is the probability `p^x (1−p)^(1−x)` that the model assigns to the value `x` actually observed, read as a function of `p`; it lies between 0 and 1. The log-likelihood is its natural logarithm, `log(p^x (1−p)^(1−x)) = x·log(p) + (1−x)·log(1−p)` (the logarithm of a product is the sum of the logarithms, and `log(aᵇ) = b·log(a)`); it lies between `−inf` and 0.

<!-- run:056-02 -->
```python
import math

import numpy as np

print("0 ** 0 =", 0 ** 0, "   0.0 ** 0 =", 0.0 ** 0)
p, x = 0.0, 0
print("compact formula p^x (1-p)^(1-x) at p=0, x=0:", p**x * (1 - p) ** (1 - x))
try:
    math.log(p)
except ValueError as error:
    print("math.log(0.0):", type(error).__name__, "-", error)
with np.errstate(divide="ignore", invalid="ignore"):
    log_likelihood = x * np.log(p) + (1 - x) * np.log(1 - p)
print("x*log(p) + (1-x)*log(1-p) with NumPy:", log_likelihood)
eps = 1e-12
clipped = min(max(p, eps), 1 - eps)
print("after clipping p into [eps, 1-eps]:", x * math.log(clipped) + (1 - x) * math.log(1 - clipped))
```
<!-- out:056-02 -->
```text
0 ** 0 = 1    0.0 ** 0 = 1.0
compact formula p^x (1-p)^(1-x) at p=0, x=0: 1.0
math.log(0.0): ValueError - math domain error
x*log(p) + (1-x)*log(1-p) with NumPy: nan
after clipping p into [eps, 1-eps]: -9.999778782803785e-13
```

The first two lines show Python's convention. `math.log(0.0)` raises an error, and NumPy's `np.log(0.0)` returns `-inf`; multiplying that by `x = 0` gives `nan`, although the true log-probability of observing 0 when `p = 0` is `log(1) = 0`. How to notice: a loss that becomes `nan` exactly when a predicted probability reaches 0 or 1. The repair used in practice is the last two lines: keep `p` a small distance `eps` away from 0 and 1 before taking logarithms. The clipped result printed above is within `10⁻¹²` of the true value 0. `np.errstate(...)` silences NumPy's warnings for the lines inside the `with` block.

**Why a researcher cares.** Bernoulli variables are the atoms of the other four families and of much of machine learning.

- *Dropout.* An **activation** is a neuron's numerical output. During training, the inverted dropout used here draws an independent keep mask `M ~ Bernoulli(q)` for each activation, with keep probability `0 < q ≤ 1`. For a fixed activation `x`, the output is `Y = xM/q`: zero when dropped and `x/q` when kept. Thus `E[Y] = (x/q)E[M] = (x/q)q = x`, and `Var(Y) = (x/q)²Var(M) = (x²/q²)q(1 − q) = x²(1 − q)/q` (lesson 055's scaling rule). For `x = 2`, `q = 1/2`, the outputs are 0 and 4 with equal probabilities, mean 2 and variance 4. Multiplying by M alone would give outputs 0 and 2, mean 1 and variance 1. The main tutorial's [Math foundations 4, section 14, "Bernoulli variables and dropout"](../../../tutorial/00_math_foundations_4_probability_statistics_information.md) and the dropout derivation in [NN foundations 1](../../../tutorial/00_nn_foundations_1_from_neuron_to_deep_mlp.md) ("mask `M ~ Bernoulli(q)`") use exactly the mean and variance derived here. In this repository's Transformer the probability of dropping is the configuration field `dropout: float = 0.1` at [code/transformer.py](../../../code/transformer.py) line 34.
- *A correct-or-wrong indicator.* Whether a model answers one test item correctly is a Bernoulli variable; accuracy is the mean of such indicators. The next part builds on this.
- *Binary labels.* Logistic regression models a 0/1 label as Bernoulli with a probability that depends on the input; its loss is the negative log of the compact formula above. See [Classical ML foundations, section 9, "Logistic regression from Bernoulli likelihood"](../../../tutorial/00_classical_ml_foundations.md).

What goes wrong when it is misunderstood: the variance bound is forgotten. A per-item correctness indicator has standard deviation at most `1/2`. An accuracy measured on `n` independent items is the mean of `n` such indicators, so by Fact M of lesson 055 its variance is `p(1 − p)/n` and its standard deviation (its **standard error**) is `sqrt(p(1 − p)/n)`, which is at most `0.5/sqrt(n)`, with equality at `p = 1/2`; the binomial part below derives the same formula again from the count. So for one accuracy measured on 100 items the standard error is at most `0.5/10 = 0.05`, five points. That is an upper bound, not a floor. It is smaller when `p` is far from `1/2` (at `p = 0.9` and `n = 100` it is `sqrt(0.09/100) = 0.03`). And when two models are compared on the same items, the difference of their accuracies has variance `[Var(X) + Var(Y) − 2Cov(X, Y)]/n` for per-item indicators `X`, `Y` (lesson 055), which is much smaller when the two models are right on mostly the same items. For example, if on each item both are right with probability 0.88, only the first with 0.02, only the second with 0.03, and both wrong with 0.07, then `Var(X) = 0.09`, `Var(Y) = 0.0819`, `Cov(X, Y) = 0.88 − 0.9 × 0.91 = 0.061`, and on 100 items the standard error of the difference is `sqrt(0.0499/100) ≈ 0.022` (three digits kept), against `sqrt(0.1719/100) ≈ 0.041` for two separate test sets. A claimed improvement that is small compared with the right standard error, computed for the design actually used, needs more evidence: a larger test set or a paired comparison on the same items.

## A binomial variable counts independent repeated binary trials

Let X₁,…,X_n be mutually independent Bernoulli variables sharing the same parameter p, with n a nonnegative integer. Their sum S counts successes and has the **binomial distribution**, written S~Binomial(n,p). When n=0, the empty sum is identically zero.

For 0<p<1, a particular binary sequence with k ones has probability pᵏ(1−p)^{n−k} by independence. There are exactly C(n,k) ways to choose the success positions. These sequence events are disjoint, so

```text
P(S=k)=C(n,k)pᵏ(1−p)^{n−k},   k=0,…,n.
```

The binomial theorem makes the masses sum to [p+(1−p)]ⁿ=1. At p=0 the mass is concentrated at zero; at p=1 it is concentrated at n. Values outside the integer range 0,…,n have probability zero.

Linearity of expectation and the independent-sum variance result give

```text
E[S]=np,   Var(S)=np(1−p).
```

The mean calculation uses only the individual expectations. The variance and the mass formula use independence. Having n binary observations with a common success probability does not establish their independence. If all observations copy one Bernoulli result, their sum takes only zero or n and has variance n²p(1−p), not np(1−p).

Independence without a shared parameter is also insufficient for the ordinary binomial formula. Two independent trials with success probabilities 1/4 and 3/4 have probabilities 3/16, 5/8, and 3/16 for zero, one, and two successes. The binomial model with their average p=1/2 would instead give 1/4, 1/2, and 1/4. A later generating-function treatment can handle varying parameters; averaging them does not preserve the full law.

### Step by step: the binomial count

**The story.** Ask the same yes-or-no question `n` times. The trials do not influence one another (they are mutually independent), and each has the same probability `p` of success. Count the successes. That count, a whole number from 0 to `n`, is a Binomial(n, p) variable.

**Say it aloud.** Read `S ~ Binomial(n, p)` as "S is distributed binomial n, p", and by meaning as "S is the number of successes in n independent trials that each succeed with probability p". Say both parameters every time. Read `C(n,k)` as "n choose k": the number of ways to choose which `k` of the `n` trials are the successes (lesson 019). Read `P(S=k) = C(n,k) pᵏ (1−p)^(n−k)` as "the probability that S equals k is n choose k, times p to the k, times one minus p to the n minus k". By meaning: "the number of arrangements with k successes, times the probability of any one such arrangement". Do not say "binomial" for a count only because it is a count of yes/no results: the word asserts independence and a shared `p`.

**How to think about it.** Ask these questions in order.

1. *What kind of object is S?* A sum of `n` Bernoulli variables: `S = X₁ + ⋯ + X_n`, where `X_i` is 1 when trial `i` succeeds. Its possible values are `0, 1, …, n`.
2. *What is the probability of one particular sequence?* By independence, multiply: each success contributes a factor `p` and each failure a factor `1 − p`. A sequence with `k` successes has probability `pᵏ(1−p)^(n−k)`, whatever the order.
3. *How many sequences have exactly k successes?* `C(n, k)`: choose the `k` positions of the successes.
4. *Why may the probabilities be added?* Different sequences are disjoint events (the trials cannot come out two ways at once), and the probability of a union of disjoint events is the sum (lesson 051).
5. *Which results need which assumption?* The mean `np` needs only that each trial has success probability `p` (linearity of expectation). The variance `np(1−p)` and the formula for `P(S=k)` need independence as well.
6. *What would break it?* Dependence between trials, or different success probabilities in different trials. Both are shown below.

**By hand, every step.** Take `n = 4` and `p = 1/3`, so `1 − p = 2/3`.

1. One particular sequence with two successes: success, failure, failure, success. Its probability is `1/3 × 2/3 × 2/3 × 1/3 = 4/81`. (Independence: multiply the four probabilities.)
2. Any other order of two successes and two failures has the same four factors in a different order, so the same product `4/81`. (Multiplication is commutative.)
3. The number of sequences with two successes is `C(4, 2) = 4!/(2! × 2!) = 24/4 = 6`. Listed: SSFF, SFSF, SFFS, FSSF, FSFS, FFSS.
4. `P(S = 2) = 6 × 4/81 = 24/81 = 8/27`. (Add six disjoint events of equal probability.)
5. The other counts, the same way, over the common denominator `3⁴ = 81`:

| `k` | `C(4,k)` | probability of one sequence `(1/3)ᵏ(2/3)^(4−k)` | `P(S = k)` |
|---|---|---|---|
| 0 | 1 | `16/81` | `16/81` |
| 1 | 4 | `8/81` | `32/81` |
| 2 | 6 | `4/81` | `24/81` |
| 3 | 4 | `2/81` | `8/81` |
| 4 | 1 | `1/81` | `1/81` |
| sum | 16 | | `81/81 = 1` |

6. Check that the counts of sequences add to `2⁴ = 16`: `1 + 4 + 6 + 4 + 1 = 16`. Check that the probabilities add to one: `16 + 32 + 24 + 8 + 1 = 81`.
7. Mean from the table: `(0×16 + 1×32 + 2×24 + 3×8 + 4×1)/81 = (0 + 32 + 48 + 24 + 4)/81 = 108/81 = 4/3`.
8. Second moment from the table: `(0×16 + 1×32 + 4×24 + 9×8 + 16×1)/81 = (32 + 96 + 72 + 16)/81 = 216/81 = 8/3`.
9. Variance: `8/3 − (4/3)² = 24/9 − 16/9 = 8/9`.
10. Compare with the formulas: `np = 4 × 1/3 = 4/3` and `np(1 − p) = 4 × 1/3 × 2/3 = 8/9`. They agree.
11. `P(S ≥ 1)` is quicker through the complement: `1 − P(S = 0) = 1 − 16/81 = 65/81`.

Why the probabilities always add to one: the binomial theorem (lesson 019) says `(a + b)ⁿ = Σ_k C(n,k) aᵏ b^(n−k)`. Put `a = p` and `b = 1 − p`: the right side is the sum of all the binomial probabilities, and the left side is `(p + 1 − p)ⁿ = 1ⁿ = 1`.

The mean and the variance, derived without the table.

1. `S = X₁ + ⋯ + X_n` with each `X_i ~ Bernoulli(p)`. (The story.)
2. `E[S] = E[X₁] + ⋯ + E[X_n] = p + ⋯ + p = np`. (Linearity of expectation. No independence is used.)
3. `Var(S) = Var(X₁) + ⋯ + Var(X_n) + 2 Σ_(i<j) Cov(X_i, X_j)`. (Variance of a sum, lesson 055.)
4. `Cov(X_i, X_j) = 0` for `i ≠ j`. (Independent variables have covariance zero. This is where independence is used.)
5. `Var(S) = n × p(1 − p) = np(1 − p)`. (Each Bernoulli variance is `p(1−p)`. This is Fact S of lesson 055's step-by-step part: the variance of a sum of `n` independent terms is `n` times one variance.)
6. `σ_S = sqrt(np(1 − p))`: the standard deviation of the count grows like `sqrt(n)`.

**Picture.** Look first at the left panel. Every one of the 16 possible sequences of 4 trials is drawn as a row of four boxes; a hatched box marked S is a success and a white box marked F is a failure. The sequences are stacked in columns by their number of successes `k`, so the height of each stack is `C(4, k)`: 1, 4, 6, 4, 1. Then look at the right panel: each bar is the stack's count times the probability of one sequence in that stack, written above the bar. The stack for `k = 2` is the tallest, yet the bar for `k = 1` is the highest, because with `p = 1/3` each sequence with one success is twice as probable as each sequence with two. The dashed line is the mean `np = 4/3`. Conclude: a binomial probability is a count of arrangements multiplied by the probability of one arrangement, and both factors change with `k`.

![Left: the sixteen success and failure sequences of four trials stacked in columns by their number of successes, with 1, 4, 6, 4 and 1 sequences. Right: bars of the binomial probabilities for n equal to 4 and p equal to one third, each labelled with the count of sequences times the probability of one](../../figures/056_binomial_sequences.png)

**Moving picture.** [Build a binomial count one trial at a time](../../viz/pages/056_binomial_shape.html) Watch each bar split into a share that stays and a share that moves right, reaching the lesson’s n = 4, p = 1/3 table. The picture marks np and one standard deviation, compares larger counts with a normal approximation, and shows why copying one trial breaks the binomial model. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, sliders for n and p, switches for the normal comparison and copied trials, a replay button, 2 questions to answer before you look, and a Python program that prints the same numbers. First compute C(4,2)(1/3)²(2/3)² by hand.

**In Python, line by line.** The first snippet lists every sequence and adds up the probabilities, with no formula. The second uses the formula and then simulates.

<!-- run:056-03 -->
```python
from fractions import Fraction as F
from itertools import product
from math import comb

n, p = 4, F(1, 3)
by_count = {k: [] for k in range(n + 1)}
masses = {k: F(0) for k in range(n + 1)}
for sequence in product([0, 1], repeat=n):
    probability = F(1)
    for trial in sequence:
        probability = probability * (p if trial == 1 else 1 - p)
    k = sum(sequence)
    by_count[k].append("".join("S" if trial else "F" for trial in sequence))
    masses[k] += probability

for k in range(n + 1):
    formula = comb(n, k) * p**k * (1 - p) ** (n - k)
    print(f"k = {k}: {len(by_count[k])} sequences {by_count[k]}")
    print(f"       added up {masses[k]}   formula {formula}   equal: {masses[k] == formula}")

mean = sum(k * m for k, m in masses.items())
variance = sum((k - mean) ** 2 * m for k, m in masses.items())
print("total", sum(masses.values()), "  mean", mean, "= n p =", n * p, "  variance", variance, "= n p (1-p) =", n * p * (1 - p))
```
<!-- out:056-03 -->
```text
k = 0: 1 sequences ['FFFF']
       added up 16/81   formula 16/81   equal: True
k = 1: 4 sequences ['FFFS', 'FFSF', 'FSFF', 'SFFF']
       added up 32/81   formula 32/81   equal: True
k = 2: 6 sequences ['FFSS', 'FSFS', 'FSSF', 'SFFS', 'SFSF', 'SSFF']
       added up 8/27   formula 8/27   equal: True
k = 3: 4 sequences ['FSSS', 'SFSS', 'SSFS', 'SSSF']
       added up 8/81   formula 8/81   equal: True
k = 4: 1 sequences ['SSSS']
       added up 1/81   formula 1/81   equal: True
total 1   mean 4/3 = n p = 4/3   variance 8/9 = n p (1-p) = 8/9
```

Line by line:

- `product([0, 1], repeat=n)` from `itertools` produces every sequence of `n` zeros and ones: `2⁴ = 16` of them, as tuples such as `(1, 0, 0, 1)`.
- The inner loop multiplies one factor per trial: `p` for a 1, `1 − p` for a 0. `p if trial == 1 else 1 - p` is a **conditional expression**: it has the value `p` when the condition holds and `1 − p` otherwise. After the loop, `probability` is the probability of this one sequence.
- `k = sum(sequence)` counts the ones.
- `"".join("S" if trial else "F" for trial in sequence)` builds the text `SFFS` for display. `masses[k] += probability` adds this sequence's probability to the total for its count.
- The second loop compares each added-up total with the formula `comb(n, k) * p**k * (1 - p)**(n - k)`. `comb` is the standard library's "n choose k". Every line ends in `True`.
- Notice that Python prints `8/27` where the hand table has `24/81`: `Fraction` reduces to lowest terms.
- The last line recomputes the mean and variance from the table and prints them beside `np` and `np(1−p)`.

<!-- run:056-04 -->
```python
import numpy as np

rng = np.random.default_rng(1)
n, p, repeats = 4, 1 / 3, 200000

trials = rng.random((repeats, n)) < p
counts = trials.sum(axis=1)
print("first five experiments (each row is 4 trials):")
print(trials[:5].astype(int), "-> counts", counts[:5])
shares = np.bincount(counts, minlength=n + 1) / repeats
exact = [16 / 81, 32 / 81, 24 / 81, 8 / 81, 1 / 81]
for k in range(n + 1):
    print(f"k = {k}: simulated share {shares[k]:.4f}   exact {exact[k]:.4f}")
print(f"simulated mean {counts.mean():.4f} (n p = {n * p:.4f})   simulated variance {counts.var():.4f} (n p (1-p) = {n * p * (1 - p):.4f})")

direct = rng.binomial(n, p, size=repeats)
print(f"rng.binomial: mean {direct.mean():.4f}   variance {direct.var():.4f}")
```
<!-- out:056-04 -->
```text
first five experiments (each row is 4 trials):
[[0 0 1 0]
 [1 0 0 0]
 [0 1 0 0]
 [1 0 1 0]
 [1 0 1 1]] -> counts [1 1 1 2 3]
k = 0: simulated share 0.1976   exact 0.1975
k = 1: simulated share 0.3934   exact 0.3951
k = 2: simulated share 0.2987   exact 0.2963
k = 3: simulated share 0.0979   exact 0.0988
k = 4: simulated share 0.0125   exact 0.0123
simulated mean 1.3342 (n p = 1.3333)   simulated variance 0.8883 (n p (1-p) = 0.8889)
rng.binomial: mean 1.3348   variance 0.8883
```

Line by line:

- `rng.random((repeats, n)) < p` builds a table of 200000 rows and 4 columns of independent Bernoulli(1/3) results: each row is one experiment of 4 trials. This is the story, carried out literally.
- `trials.sum(axis=1)` counts the successes in each row.
- `np.bincount(counts, minlength=n + 1)` counts how many experiments gave 0, 1, 2, 3, 4 successes; dividing by `repeats` turns counts into shares.
- The simulated shares agree with the exact probabilities to about two or three decimal places, and the simulated mean and variance are close to `4/3 ≈ 1.3333` and `8/9 ≈ 0.8889`.
- `rng.binomial(n, p, size=repeats)` asks NumPy for binomial counts directly. Its mean and variance match the literal simulation: the library routine and the story describe the same distribution.

**Picture.** Three panels show Binomial(20, p) for `p = 0.1`, `0.5` and `0.8`. The bars are the exact probabilities; the diamond on top of each bar is the share of 20000 simulated counts that took that value. The dashed line is the mean `np`, and the thick bar under the axis reaches one standard deviation `sqrt(np(1−p))` to each side of it. Look at where the bars sit (around 2, 10 and 16), then at how wide they spread (widest at `p = 0.5`, as the Bernoulli variance curve predicts), then at the shape (lopsided when `p` is near 0 or 1, symmetric at `p = 0.5`). Conclude: the diamonds sit on the bars, so the simulation agrees with the formula, and the mean and standard deviation summarise where the bars are and how far they spread.

![Three bar charts of the binomial distribution with n equal to 20 for p equal to 0.1, 0.5 and 0.8, with simulated shares marked on top of the exact bars, a dashed line at the mean and a thick bar showing one standard deviation each side](../../figures/056_binomial_bars.png)

**Common mistake.** Calling a count binomial when a hypothesis fails. The original text gives two cases; here they are computed exactly, next to the binomial with the same mean.

<!-- run:056-05 -->
```python
from fractions import Fraction as F
from math import comb


def mean_and_variance(masses):
    mean = sum(k * m for k, m in masses.items())
    return mean, sum((k - mean) ** 2 * m for k, m in masses.items())


def show(name, masses):
    mean, variance = mean_and_variance(masses)
    print(f"{name:34s} masses {[str(m) for m in masses.values()]}  mean {mean}  variance {variance}")


p = F(1, 3)
show("Binomial(4, 1/3)", {k: comb(4, k) * p**k * (1 - p) ** (4 - k) for k in range(5)})
show("4 copies of one Bernoulli(1/3)", {0: 1 - p, 1: F(0), 2: F(0), 3: F(0), 4: p})

a, b = F(1, 4), F(3, 4)
show("independent, p = 1/4 and 3/4", {0: (1 - a) * (1 - b), 1: a * (1 - b) + (1 - a) * b, 2: a * b})
show("Binomial(2, 1/2)", {k: comb(2, k) * F(1, 2) ** 2 for k in range(3)})
```
<!-- out:056-05 -->
```text
Binomial(4, 1/3)                   masses ['16/81', '32/81', '8/27', '8/81', '1/81']  mean 4/3  variance 8/9
4 copies of one Bernoulli(1/3)     masses ['2/3', '0', '0', '0', '1/3']  mean 4/3  variance 32/9
independent, p = 1/4 and 3/4       masses ['3/16', '5/8', '3/16']  mean 1  variance 3/8
Binomial(2, 1/2)                   masses ['1/4', '1/2', '1/4']  mean 1  variance 1/2
```

Read the output in pairs. Rows 1 and 2 have the same mean `4/3`. With four copies of one result the count is 0 or 4 and never 1, 2 or 3, and its variance is `32/9`, four times the binomial's `8/9`: all the covariances are positive. Rows 3 and 4 have the same mean 1. With unequal probabilities the variance is `3/8`, smaller than the binomial's `1/2`. So dependence between trials can inflate the variance, unequal probabilities shrink it, and in both cases the binomial formula gives wrong probabilities. How to notice: ask "are the trials independent?" and "does every trial have the same success probability?" as two separate questions. The repair: when the answer to either is no, compute from the actual mechanism, as the snippet does.

#### The binomial in machine-learning practice: accuracy on n test items

**Say it aloud.** "If the test items are independent draws and the model is correct on each with probability p, the number of correct answers is binomial n, p. The measured accuracy is that count divided by n. Its mean is p and its standard deviation, called the standard error, is the square root of p times one minus p over n."

**How to think about it.** What is random? Which items ended up in the test set. Picture a very large pool of possible items, of which the model answers a fraction `p` correctly. Draw `n` items independently from the pool. For each drawn item the indicator "the model is correct" is Bernoulli(p), so the number correct is `S ~ Binomial(n, p)`. The measured accuracy is `S/n`. The model has not changed; a different draw of items would give a different measured accuracy.

**By hand, every step.**

1. `E[S/n] = (1/n) E[S] = (1/n)(np) = p`. (Linearity. The measured accuracy is right on average.)
2. `Var(S/n) = (1/n)² Var(S) = (1/n²) × np(1 − p) = p(1 − p)/n`. (Scaling rule `Var(aX) = a²Var(X)`, lesson 055.)
3. Standard error: `sqrt(p(1 − p)/n)`.
4. For `p = 0.9` and `n = 100`: `p(1 − p) = 0.09`; `0.09/100 = 0.0009`; `sqrt(0.0009) = 0.03`. Three percentage points.
5. For `n = 1000`: `0.09/1000 = 0.00009`; the square root is about `0.0095`. About one percentage point.
6. For `n = 10000`: `0.09/10000 = 0.000009`; the square root is `0.003`. Three tenths of a point.
7. From step 4 to step 6 the test set grew 100 times and the standard error fell 10 times: `sqrt(100) = 10`.

<!-- run:056-06 -->
```python
import math

import numpy as np

rng = np.random.default_rng(2)
p = 0.9
print("     n   standard error sqrt(p(1-p)/n)   measured std of accuracy   lowest and highest of 20000 test sets")
for n in [100, 1000, 10000]:
    accuracy = rng.binomial(n, p, size=20000) / n
    print(f"{n:6d} {math.sqrt(p * (1 - p) / n):32.4f} {accuracy.std():26.4f} {accuracy.min():22.4f} {accuracy.max():.4f}")

n = 100
two_models = rng.binomial(n, p, size=(20000, 2)) / n
gap = two_models[:, 0] - two_models[:, 1]
print(f"two equally good models, separate test sets of {n} items: share of comparisons where one 'wins' by 3 points or more: {(np.abs(gap) >= 0.03 - 1e-9).mean():.3f}")
```
<!-- out:056-06 -->
```text
     n   standard error sqrt(p(1-p)/n)   measured std of accuracy   lowest and highest of 20000 test sets
   100                           0.0300                     0.0301                 0.7600 0.9900
  1000                           0.0095                     0.0095                 0.8630 0.9390
 10000                           0.0030                     0.0030                 0.8883 0.9119
two equally good models, separate test sets of 100 items: share of comparisons where one 'wins' by 3 points or more: 0.548
```

Line by line:

- `rng.binomial(n, p, size=20000) / n` simulates 20000 test sets of `n` items each and converts each count of correct answers to an accuracy.
- The measured standard deviation of those accuracies matches `sqrt(p(1−p)/n)` on every row.
- The last two columns show the range: with 100 items, a model whose true accuracy is 0.90 was measured anywhere from 0.76 to 0.99 across the 20000 simulated test sets.
- `rng.binomial(n, p, size=(20000, 2))` draws two independent counts per row: two models with the same true accuracy, each measured on its own 100 items. `gap` is the difference of their measured accuracies. `0.03 - 1e-9` guards the comparison against floating-point rounding of values such as `0.93 − 0.90`.
- The last line says how often two equally good models differ by three points or more: about 55 percent of the time.

**Picture.** Left: each row is one test-set size, and each marker is the measured accuracy on one simulated test set of that size, for a model whose true accuracy is 0.9 (the dashed line). The black bar above each row reaches two standard errors to each side. With 100 items the measurements range over several points; with 10000 they are packed within a fraction of a point. Right: the standard deviation of the measured accuracy against the test-set size, both on logarithmic axes; the markers follow the dashed line `sqrt(p(1−p)/n)`, falling by a factor of 10 for each factor of 100 in `n`. Conclude: a measured accuracy is one draw from a distribution whose width you can compute before running anything.

![Left: rows of simulated measured accuracies for test sets of 100, 1000 and 10000 items around the true accuracy 0.9, narrowing as the test set grows. Right: the standard deviation of the measured accuracy against test-set size on logarithmic axes, following the square root of p times one minus p over n](../../figures/056_accuracy_spread.png)

**Why a researcher cares.** The main tutorial's [Chapter 42, section 42.1](../../../tutorial/42_evaluation.md) computes exactly this for `n = 100` and a measured accuracy of 0.5: "the variance estimate is 0.5(1−0.5)/100, its square root is 0.05", calls it "the worst-case scale of binomial sampling uncertainty", and notes that "quadrupling the items halves it". [Math foundations 4, section 16, "Binomial counts"](../../../tutorial/00_math_foundations_4_probability_statistics_information.md) works the same `n = 4`, `p = 1/3` example as this part. Two cautions keep the model honest. First, the binomial model needs independent items; a benchmark built from several questions about each of a few documents has fewer independent units than items, and its real uncertainty is larger (the "copies" case of lesson 055). Second, the binomial describes the randomness of the test-set draw only; it says nothing about the randomness of training (a different seed gives a different model with a different `p`).

## A geometric variable counts the wait to the first success

We use the convention T∈{1,2,…}, counting **trials including the first success**. The parameter range is 0<p≤1. For 0<p<1, let q=1−p and assign

```text
P(T=t)=p q^{t−1},   t≥1.
```

For 0<p<1, the geometric series sums these masses to p/(1−q)=1. At p=1, T=1 with certainty. This defines the law directly on a countable space. It matches the experiment of independent trials with constant success probability p, because the event T=t consists of t−1 failures followed by one success. No claim about an infinite product-space construction is needed to validate the stated countable mass function.

Another convention counts failures before success, G=T−1 with support {0,1,…}. Its expectation differs by one; its variance is the same. Always name the convention. Setting p=0 in the displayed finite-wait masses gives zero everywhere, whose sum is zero, so it does not define a distribution on positive integers. An “infinite wait” would require an additional outcome and a different model.

For 0<p<1, summing the tail gives P(T>s)=qˢ for integers s≥0. Consequently, for those parameters and nonnegative integers s,t,

```text
P(T>s+t | T>s)=q^{s+t}/qˢ=qᵗ=P(T>t).
```

This is **memorylessness**: conditional on still waiting, the remaining wait has the same distribution. It is not a statement that all real waiting mechanisms forget their history. For p=1, only s=0 gives a positive-probability conditioning event; conditioning on T>s for s≥1 is undefined.

### Step by step: the geometric wait

**The story.** Repeat independent trials, each with the same success probability `p`, and stop at the first success. Count the trials used, including the successful one. That count, a whole number 1, 2, 3, …, is the geometric variable `T` of this lesson.

**Say it aloud.** Read `P(T=t) = p q^(t−1)` as "the probability that T equals t is p times q to the t minus one", where `q = 1 − p` is the probability of failure. By meaning: "t minus one failures in a row, then one success". Read `P(T>s) = qˢ` as "the probability that T is greater than s is q to the s", and by meaning as "the first s trials all fail". Always say which convention you use: "trials up to and including the first success" (values 1, 2, 3, …) or "failures before the first success" (values 0, 1, 2, …). Do not say only "geometric": the two conventions differ by one, and so do their means.

**How to think about it.** Ask these questions in order.

1. *What kind of object is T?* A random variable whose possible values are all the positive whole numbers. For `0 < p < 1` there is no largest value: any positive finite wait is possible. At `p = 1`, only the wait 1 has positive probability.
2. *What must happen for `T = t`?* Exactly one sequence: failure on each of the first `t − 1` trials, success on trial `t`. No counting of arrangements is needed, which is why no `C(n, k)` appears.
3. *Why do infinitely many probabilities add to one?* They form a **geometric series** (lesson 015): each term is the previous term times the fixed ratio `q`. For `0 ≤ q < 1` the series `1 + q + q² + ⋯` adds to `1/(1 − q)`.
4. *Which parameter values are allowed?* `0 < p ≤ 1`. At `p = 1` the first trial always succeeds and `T = 1`. At `p = 0` success never comes; the formula gives probability 0 to every finite `t`, the total is 0 and not 1, so it is not a probability distribution.
5. *What is special about this wait?* It is **memoryless**: having already failed `s` times does not change the distribution of the further wait. Independence makes past failures uninformative about future trial outcomes, and the constant success probability makes the future trials have the same law as the first ones.
6. *What is it not saying?* That real waits are memoryless. A machine that wears out, or a learner that improves with practice, has a success probability that changes from trial to trial, and then the geometric model is wrong.

**By hand, every step.** Take `p = 1/4`, so `q = 3/4`.

1. `P(T = 1) = p = 1/4`. (Success at once.)
2. `P(T = 2) = q × p = 3/4 × 1/4 = 3/16`. (One failure, then success; independence: multiply.)
3. `P(T = 3) = q² × p = 9/16 × 1/4 = 9/64`.
4. `P(T = 4) = q³ × p = 27/64 × 1/4 = 27/256`.
5. Each probability is `3/4` of the one before: `3/16 = 3/4 × 1/4`, `9/64 = 3/4 × 3/16`, `27/256 = 3/4 × 9/64`.
6. Add the first four with the denominator 256: `64/256 + 48/256 + 36/256 + 27/256 = 175/256`.
7. The probability of needing more than four trials is the probability that the first four all fail: `P(T > 4) = q⁴ = 81/256`. (Independence.)
8. Check: `175/256 + 81/256 = 256/256 = 1`. The first four probabilities and the tail account for everything.

The sum of all the probabilities, slowly. Write `G_n = 1 + q + q² + ⋯ + q^(n−1)` for the sum of the first `n` powers.

1. `q G_n = q + q² + ⋯ + qⁿ`. (Multiply every term by `q`.)
2. `G_n − q G_n = 1 − qⁿ`. (Subtract: every term from `q` to `q^(n−1)` appears in both and cancels.)
3. `G_n (1 − q) = 1 − qⁿ`, so `G_n = (1 − qⁿ)/(1 − q)`. (Factor; divide by `1 − q`, which is not zero because `q < 1`.)
4. The first `n` probabilities add to `p G_n = p(1 − qⁿ)/(1 − q) = 1 − qⁿ`. (Because `1 − q = p`.)
5. As `n` grows, `qⁿ` tends to 0 for `0 ≤ q < 1` (lesson 037), so the total tends to 1.
6. The same line gives the tail: `P(T > n) = 1 − P(T ≤ n) = 1 − (1 − qⁿ) = qⁿ`.

Memorylessness, with numbers. What is the probability of needing more than 7 trials, given that the first 3 have already failed?

1. `P(T > 7 | T > 3) = P(T > 7 and T > 3)/P(T > 3)`. (Definition of conditional probability, lesson 052.)
2. The event `T > 7` is contained in the event `T > 3`, so "both" is `T > 7`. (If the wait exceeds 7 it exceeds 3.)
3. `= P(T > 7)/P(T > 3) = q⁷/q³ = q⁴`. (Tail formula; subtract exponents.)
4. `q⁴ = (3/4)⁴ = 81/256 = P(T > 4)`. The chance of four more failures is the same as the chance of four failures from a fresh start.

**Picture.** Look first at the left panel: the bars are `P(T = t)` for `p = 0.25`. The tallest bar is at `t = 1`, and each bar is `0.75` times the one before it. The dashed line is the mean wait, 4 trials: the next section derives `E[T] = 1/p`, and `1/0.25 = 4`. Notice that the most likely single value (1) and the mean (4) are far apart: the long right-hand tail pulls the mean up. Then look at the right panel: the tail probability `P(T > s) = qˢ` on a logarithmic vertical axis, where multiplying by a fixed factor is a fixed step down, so the points lie on a straight line. The two dashed arrows span four trials each, one starting at `s = 0` and one at `s = 3`; they have the same slope and the same drop, a factor `q⁴ ≈ 0.316`. Conclude: the straight line is the memoryless property drawn. Wherever you stand on it, the next four trials look the same.

![Left: bars of the geometric probabilities for p equal to 0.25, each 0.75 times the previous, with the mean 4 marked. Right: the tail probability q to the s on a logarithmic axis, a straight line, with two arrows of equal drop over four trials starting at different points](../../figures/056_geometric.png)

**In Python, line by line.**

<!-- run:056-07 -->
```python
from fractions import Fraction as F

p = F(1, 4)
q = 1 - p
running = F(0)
print(" t   P(T=t)    sum so far   tail q^t   sum + tail")
for t in range(1, 9):
    mass = p * q ** (t - 1)
    running += mass
    print(f"{t:2d} {str(mass):>10} {str(running):>12} {str(q**t):>10} {str(running + q**t):>6}")

for t in [10, 20, 40, 80]:
    print(f"after {t} trials the probabilities so far add to {float(1 - q**t):.12f}")

s, more = 3, 4
conditional = q ** (s + more) / q**s
print(f"P(T > {s + more} | T > {s}) = {conditional}   P(T > {more}) = {q**more}   equal: {conditional == q**more}")
```
<!-- out:056-07 -->
```text
 t   P(T=t)    sum so far   tail q^t   sum + tail
 1        1/4          1/4        3/4      1
 2       3/16         7/16       9/16      1
 3       9/64        37/64      27/64      1
 4     27/256      175/256     81/256      1
 5    81/1024     781/1024   243/1024      1
 6   243/4096    3367/4096   729/4096      1
 7  729/16384  14197/16384 2187/16384      1
 8 2187/65536  58975/65536 6561/65536      1
after 10 trials the probabilities so far add to 0.943686485291
after 20 trials the probabilities so far add to 0.996828788061
after 40 trials the probabilities so far add to 0.999989943415
after 80 trials the probabilities so far add to 0.999999999899
P(T > 7 | T > 3) = 81/256   P(T > 4) = 81/256   equal: True
```

Line by line:

- `mass = p * q ** (t - 1)` is the probability of first success on trial `t`. `**` binds tighter than `*`, so this is `p × (q^(t−1))`.
- `running += mass` keeps the total of the probabilities so far; the column "sum so far" is `1 − qᵗ`.
- The last column adds the tail `qᵗ` to the running sum and prints `1` on every row: at every stage, "stopped by now" plus "still waiting" is everything.
- The second loop shows the total approaching 1 as more terms are included; it never exceeds 1.
- The last line checks memorylessness with exact fractions and prints `True`.

**Common mistake.** Mixing the two conventions. NumPy's `rng.geometric` counts trials (smallest value 1). Other libraries and many textbooks count failures (smallest value 0). The snippet shows what the mix-up does to a mean. It compares the simulation with three formulas that the next section derives step by step: the mean `1/p` and the variance `(1 − p)/p²` of the trials convention, and the mean `(1 − p)/p` of the failures convention. Here they are used only as reference values.

<!-- run:056-08 -->
```python
import numpy as np

rng = np.random.default_rng(3)
p = 0.25
trials = rng.geometric(p, size=200000)
failures = trials - 1
print("smallest value drawn by rng.geometric:", trials.min())
print(f"trials convention:   mean {trials.mean():.3f} (1/p = {1 / p})   variance {trials.var():.3f} ((1-p)/p^2 = {(1 - p) / p**2})")
print(f"failures convention: mean {failures.mean():.3f} ((1-p)/p = {(1 - p) / p})   variance {failures.var():.3f}")
print(f"share of waits equal to 1: {(trials == 1).mean():.4f} (p = {p})")
print(f"share of waits above 4: {(trials > 4).mean():.4f} (q^4 = {(1 - p) ** 4:.4f})")
still_waiting = trials[trials > 3]
print(f"among waits above 3, share above 7: {(still_waiting > 7).mean():.4f} (q^4 again)")
```
<!-- out:056-08 -->
```text
smallest value drawn by rng.geometric: 1
trials convention:   mean 4.008 (1/p = 4.0)   variance 11.988 ((1-p)/p^2 = 12.0)
failures convention: mean 3.008 ((1-p)/p = 3.0)   variance 11.988
share of waits equal to 1: 0.2488 (p = 0.25)
share of waits above 4: 0.3180 (q^4 = 0.3164)
among waits above 3, share above 7: 0.3158 (q^4 again)
```

The smallest value drawn is 1, so NumPy uses the trials convention, the same as this lesson. Subtracting 1 from every draw changes the mean from about 4 to about 3 and leaves the variance unchanged (a shift does not change a variance, lesson 055). An analysis that reads "mean wait 3" from one source and "mean wait 4" from another may be comparing the same distribution under two conventions. How to notice: check the smallest possible value. The repair: state the convention next to every geometric mean. `trials[trials > 3]` keeps only the draws greater than 3 (indexing an array with a `True`/`False` array selects the `True` positions); among those, the share above 7 matches `q⁴`, the memoryless property measured.

**Why a researcher cares.** Any "repeat until it works" loop with a constant, independent success chance has a geometric number of rounds.

- *Random search.* If a fraction `p = 0.05` of hyperparameter settings are good and settings are drawn independently, the number of settings tried until the first good one is geometric with mean `1/p = 20` (the mean is derived in the next section). The chance that 20 tries all miss is `q²⁰ = 0.95²⁰ ≈ 0.358`, more than a third: the mean wait is not a budget that guarantees success. For a 95 percent chance of at least one hit you need `qⁿ ≤ 0.05`, which first holds at `n = 59` (`0.95⁵⁹ ≈ 0.0485`). Here is how to find that integer: take the increasing logarithm on both sides to get `n log(0.95) ≤ log(0.05)`. Since `log(0.95) < 0`, dividing reverses the inequality: `n ≥ log(0.05)/log(0.95) ≈ 58.4039748` (seven decimal places). Round up because n counts whole trials. Check both neighbours: `0.95⁵⁸ ≈ 0.05105 > 0.05`, while `0.95⁵⁹ ≈ 0.04849 < 0.05`.
- *Generated length.* A decoding loop that stops when the end-of-sequence token is produced, such as the loop in [code/transformer.py](../../../code/transformer.py) around line 370 (`done |= next_tok == eos_idx`), is a wait for a first success. If the model emitted the end token with the same probability `p` at every step, independently, the length would be geometric with mean `1/p`. Real models do not do that (the probability depends on what has been generated), so the geometric law is a baseline to compare against, not a description.
- *Retries.* A job that fails independently with the same probability `q < 1` each attempt needs a geometric number of attempts; the memoryless property says a job that has already failed three times is no closer to succeeding, under that model. If the remaining-wait distribution changes beyond sampling fluctuation, independence, a constant success probability, or both may fail. For example, independent trials can succeed with probability `1/4` on the first trial and `3/4` thereafter. Then `P(T > 1) = 3/4`, but `P(T > 2 | T > 1) = [(3/4)(1/4)]/(3/4) = 1/4`. The trials are independent and the wait is not memoryless.

## Derive geometric moments without an unjustified infinite differentiation

For 0<q<1, the terms t q^{t−1} and t²q^{t−1} have successive-term ratios tending to q. Choose r with q<r<1. Beyond a finite index each ratio is at most r, so each tail is bounded by a convergent geometric series. This proves both first and second moments are finite before rearranging their equations.

Conditional on T>1, the variable T−1 has the original geometric law, by the mass formula or memorylessness. Write m=E[T] and s=E[T²]. Splitting into the first-trial success and failure events, the conditional-expectation rules give

```text
m = p·1 + q(1+m) = 1+qm,
s = p·1 + q(1+2m+s) = 1+2qm+qs.
```

Solving these finite quantities yields

```text
E[T]=1/p,
E[T²]=(2−p)/p²,
Var(T)=(1−p)/p².
```

The p=1 case follows directly from T=1. The failures convention has E[G]=(1−p)/p. As p decreases toward zero, the finite mean grows without bound. A long realized wait is still not the same object as this expected wait.

### Step by step: the mean and variance of the wait

This part slows the two "first-step" equations down, solves them with every algebraic move shown, checks them against partial sums, and simulates.

**Say it aloud.** Read `E[T] = 1/p` as "the expected wait is one over p", and by meaning as "if one trial in four succeeds on average, the first success takes four trials on average". Read `Var(T) = (1−p)/p²` as "the variance of T is one minus p, over p squared". Read `m = p·1 + q(1+m)` as "m equals p times one, plus q times one plus m", and by meaning as "with probability p the wait is one trial; with probability q one trial has been spent and the wait starts again".

**How to think about it.** The mean of T is the infinite sum `Σ_t t·p·q^(t−1)`. One way to evaluate it is to manipulate the series. The original text chooses a different way that avoids manipulating infinite sums: split on what happens at the first trial.

1. *What are the two cases?* The first trial succeeds (probability `p`), and then `T = 1`. Or it fails (probability `q`), and then one trial has been used and the situation is exactly as at the start, by memorylessness: the remaining wait `T − 1` has the same distribution as `T`.
2. *Which rule combines the cases?* The law of total expectation (lesson 054): `E[T] = P(A) E[T | A] + P(not A) E[T | not A]`.
3. *Why must finiteness be checked first?* The equation `m = 1 + qm` is solved by subtracting `qm` from both sides. If `m` were infinite, `∞ − ∞` would be meaningless. The original text's ratio argument shows `m` and `s = E[T²]` are finite, and only then is the algebra allowed.
4. *What is fixed and what varies?* `p` is fixed. `m` and `s` are two unknown fixed numbers; the equations determine them.

**By hand, every step.** First the original text's finiteness argument, with the ratios written out. To show: `Σ_t t q^(t−1)` and `Σ_t t² q^(t−1)` are finite for `0 < q < 1` (multiplying by `p` then gives finite `m` and `s`). Write `a_t = t q^(t−1)` and `b_t = t² q^(t−1)`.

1. `a_(t+1)/a_t = [(t + 1) qᵗ]/[t q^(t−1)] = ((t + 1)/t) × q`. (Divide; `qᵗ/q^(t−1) = q`.)
2. `b_(t+1)/b_t = [(t + 1)² qᵗ]/[t² q^(t−1)] = ((t + 1)/t)² × q`. (The same steps.)
3. As `t` grows, `(t + 1)/t = 1 + 1/t` tends to 1, so both ratios tend to `q`. (Lesson 037: `1/t → 0`.)
4. Choose a number `r` with `q < r < 1`. Because the ratios tend to `q`, which is below `r`, there is an index `t₀` from which on every ratio is at most `r`. (Definition of the limit, with the distance `r − q`.)
5. Then `b_(t₀+1) ≤ r b_(t₀)`, `b_(t₀+2) ≤ r b_(t₀+1) ≤ r² b_(t₀)`, and in general `b_(t₀+j) ≤ rʲ b_(t₀)`. (Apply step 4 `j` times.)
6. So the tail `b_(t₀) + b_(t₀+1) + ⋯ ≤ b_(t₀)(1 + r + r² + ⋯) = b_(t₀)/(1 − r)`, a finite number. (Compare term by term with a geometric series with ratio `r < 1`, lesson 015.)
7. The terms before `t₀` are finitely many finite numbers. Adding them to the finite tail gives a finite total. The same steps work for `a_t`.

Numbers for `p = 1/4`, `q = 3/4`, with `r = 7/8`. The ratio `((t + 1)/t) × 3/4` is at most `7/8` exactly when `(t + 1)/t ≤ 7/6`, that is `t ≥ 6`. The ratio `((t + 1)/t)² × 3/4` is `0.880` at `t = 12` (above `7/8 = 0.875`) and `0.870` at `t = 13`, so `t₀ = 13` works for `b_t` (three digits kept). Then the tail of `Σ t² q^(t−1) p` from `t = 13` on is at most `b₁₃ p/(1 − 7/8) ≈ 1.338 × 8 ≈ 10.71`. After deriving the moments below, we calculate the actual tail to check this bound.

**By hand, every step.** The mean.

1. `E[T | first trial succeeds] = 1`. (Then `T = 1`.)
2. `E[T | first trial fails] = E[1 + T'] = 1 + m`, where `T'` is the further wait, with the same distribution as `T`. (Memorylessness; linearity.)
3. `m = p × 1 + q × (1 + m)`. (Total expectation.)
4. `m = p + q + qm`. (Distribute `q`.)
5. `m = 1 + qm`. (`p + q = 1`.)
6. `m − qm = 1`. (Subtract `qm` from both sides; allowed because `m` is finite.)
7. `m(1 − q) = 1`. (Factor out `m`.)
8. `m p = 1`, so `m = 1/p`. (`1 − q = p`; divide by `p > 0`.)

The second moment.

1. `E[T² | first trial succeeds] = 1² = 1`.
2. `E[T² | first trial fails] = E[(1 + T')²] = E[1 + 2T' + T'²] = 1 + 2m + s`. (Expand the square; linearity; `E[T'] = m`, `E[T'²] = s`.)
3. `s = p × 1 + q(1 + 2m + s)`. (Total expectation.)
4. `s = p + q + 2qm + qs = 1 + 2qm + qs`. (Distribute; `p + q = 1`.)
5. `s − qs = 1 + 2qm`, so `s p = 1 + 2qm`. (Subtract `qs`; factor; `1 − q = p`.)
6. Substitute `m = 1/p`: `s p = 1 + 2q/p = (p + 2q)/p`. (Common denominator `p`.)
7. `p + 2q = p + 2(1 − p) = 2 − p`. So `s p = (2 − p)/p` and `s = (2 − p)/p²`.

The variance.

1. `Var(T) = s − m² = (2 − p)/p² − 1/p²`. (Shortcut formula.)
2. `= (2 − p − 1)/p² = (1 − p)/p²`.

Numbers for `p = 1/4`.

1. `m = 1/(1/4) = 4`.
2. Check the mean equation: `1 + qm = 1 + (3/4)(4) = 1 + 3 = 4`. It holds.
3. `s = (2 − 1/4)/(1/16) = (7/4) × 16 = 28`.
4. Check the second equation: `1 + 2qm + qs = 1 + 2(3/4)(4) + (3/4)(28) = 1 + 6 + 21 = 28`. It holds.
5. `Var(T) = 28 − 16 = 12`, and the formula gives `(3/4)/(1/16) = 12`. Standard deviation `sqrt(12) ≈ 3.46`.
6. Failures convention: `G = T − 1` has mean `4 − 1 = 3 = (1 − p)/p` and the same variance 12.

Now check the tail from `t = 13`. Given `T > 12`, memorylessness gives `T = 12 + T'`, where the further wait has `E[T'] = 4` and `E[T'²] = 28`. The indicator `1_(T>12)` is 1 only for those waits. Therefore:

1. `E[T² 1_(T>12)] = P(T > 12) E[T² | T > 12]`. (Split by the event.)
2. `= (3/4)¹² E[(12 + T')²]`. (Tail probability and memorylessness.)
3. `= (3/4)¹²(144 + 24E[T'] + E[T'²])`. (Expand the square and use linearity.)
4. `= (3/4)¹²(144 + 24 × 4 + 28) = 35606547/4194304 ≈ 8.49`. (Substitute; round to two decimal places.)

This is below the bound `10.71`. Snippet 056-09 also checks it by subtracting the first twelve terms from 28.

Notice how large the spread is for this `p = 1/4`: the standard deviation (about 3.46) is almost as large as the mean (4). A geometric wait is poorly summarised by its mean alone.

**In Python, line by line.** The partial sums of the two series approach the derived values from below, and the first-step equations are checked exactly.

<!-- run:056-09 -->
```python
from fractions import Fraction as F

p = F(1, 4)
q = 1 - p
m = 1 / p
s = (2 - p) / p**2
print("derived: m =", m, "  s =", s, "  variance =", s - m**2, "  (1-p)/p^2 =", (1 - p) / p**2)
print("first-step equation for m holds:", m == p * 1 + q * (1 + m))
print("first-step equation for s holds:", s == p * 1 + q * (1 + 2 * m + s))

print("terms   partial sum of t*P(T=t)   partial sum of t^2*P(T=t)")
partial_m = partial_s = 0.0
for t in range(1, 121):
    mass = float(p * q ** (t - 1))
    partial_m += t * mass
    partial_s += t * t * mass
    if t in (5, 10, 20, 40, 80, 120):
        print(f"{t:5d} {partial_m:25.6f} {partial_s:27.6f}")

for prob in [F(1, 2), F(1, 4), F(1, 10), F(1, 100)]:
    print(f"p = {str(prob):>5}: mean {str(1 / prob):>3}, variance {str((1 - prob) / prob**2):>4}, std {float((1 - prob) / prob**2) ** 0.5:.2f}")

tail_by_memorylessness = q**12 * (12**2 + 2 * 12 * m + s)
tail_by_subtraction = s - sum(t**2 * p * q**(t - 1) for t in range(1, 13))
print("tail from t=13:", tail_by_memorylessness, "  subtract first 12:", tail_by_subtraction)
print(f"tail {float(tail_by_memorylessness):.6f}  bound {float(13**2 * q**12 * p / (1 - F(7, 8))):.6f}")
```
<!-- out:056-09 -->
```text
derived: m = 4   s = 28   variance = 12   (1-p)/p^2 = 12
first-step equation for m holds: True
first-step equation for s holds: True
terms   partial sum of t*P(T=t)   partial sum of t^2*P(T=t)
    5                  1.864258                    5.930664
   10                  3.211611                   16.286789
   20                  3.923891                   26.135327
   40                  3.999558                   27.980410
   80                  4.000000                   27.999999
  120                  4.000000                   28.000000
p =   1/2: mean   2, variance    2, std 1.41
p =   1/4: mean   4, variance   12, std 3.46
p =  1/10: mean  10, variance   90, std 9.49
p = 1/100: mean 100, variance 9900, std 99.50
tail from t=13: 35606547/4194304   subtract first 12: 35606547/4194304
tail 8.489262  bound 10.706607
```

Line by line:

- `m = 1 / p` and `s = (2 - p) / p**2` are the derived values as exact fractions: 4 and 28.
- The two `==` lines substitute them back into the first-step equations; both print `True`.
- `partial_m = partial_s = 0.0` binds both names to zero. The loop adds one term of each series per pass; `partial_m += t * mass` adds `t × P(T = t)`.
- The `if t in (...)` line prints at six checkpoints. The partial sums rise toward 4 and 28 and never pass them, because every term is positive. After 120 terms they agree with the limits to six decimal places.
- The loop over `prob` tabulates the mean, variance and standard deviation for four values of `p`. As `p` shrinks, the standard deviation stays close to the mean: for `p = 1/100`, mean 100 and standard deviation 99.5.

The last two lines of snippet 056-09 compare the tail obtained from memorylessness with the full second moment minus its first twelve terms. Both give the same exact fraction; the decimal is below the bound.

The simulation in snippet 056-08 above already measured the mean (about 4) and the variance (about 12) for `p = 0.25` from 200000 draws.

**Why a researcher cares.** Two uses. First, the numbers: under independent trials with constant success probability `0 < p ≤ 1`, a retry loop, random search or sampling procedure costs `1/p` rounds on average. Its standard deviation is `sqrt(1 − p)/p`, so the ratio of standard deviation to mean is `sqrt(1 − p)`. This is close to 1 when p is small, as in the random-search example. At `p = 0.99`, the mean is about `1.0101`, the standard deviation about `0.1010`, and their ratio is only `0.1`; at `p = 1`, the wait is constant and its standard deviation is zero. Second, the method: "condition on what happens first, then notice that the rest is a fresh copy of the same problem" turns an infinite sum into one equation in one unknown. The same move gives the expected length of any process that takes a step and then continues with the same probability `q < 1`, independently of what happened before: counting the stopping step, the expected number of steps solves `m = 1 + qm`, so `m = 1/(1 − q)`, and a continuation probability of 0.99 means 100 steps on average. Counting only the continuations before the stop (the failures convention), the equation is `m = q(1 + m)` and the mean is `q/(1 − q)`, which is 99 for `q = 0.99`. Name the convention, as for the geometric wait itself. Recursive equations of this kind are how expected totals over an open-ended future are computed without summing the future term by term.

## Poisson masses describe a particular unbounded count law

For λ>0, the **Poisson distribution** on k=0,1,… has masses

```text
P(K=k)=exp(−λ) λᵏ/k!.
```

The factorial k! counts ordered arrangements and grows fast enough for the exponential series. Lesson 041 established Σ_{k≥0} λᵏ/k!=exp(λ), so the displayed masses are nonnegative and sum to one. At λ=0 define K=0 with certainty.

Shift nonnegative convergent sums to compute moments. For λ>0,

```text
E[K] = exp(−λ) Σ_{k≥1} k λᵏ/k!
     = λ exp(−λ) Σ_{j≥0} λʲ/j! = λ.

E[K(K−1)] = λ² exp(−λ) Σ_{j≥0} λʲ/j! = λ².
```

Since K²=K(K−1)+K, we get E[K²]=λ²+λ and Var(K)=λ. The mean and variance equality is a property of this distribution, not a property of all count data. Bursts, exclusions, shared causes, or changing rates can produce a different law.

If λ is the expected count in a declared interval, it is dimensionless as a count parameter. A rate r with units events per time gives λ=rτ for an interval of duration τ only when the model specifies that relationship. A Poisson count law alone does not establish a complete time-process model or independence of counts in disjoint intervals; a Poisson process requires additional assumptions taught later.

**Reading ahead.** The next paragraph uses **convolution**: add the probabilities of all pairs of counts whose sum is the requested total. The [step-by-step derivation below](#step-by-step-the-poisson-count) explains why independence turns each pair's probability into a product.

For independent K₁~Poisson(λ₁) and K₂~Poisson(λ₂), convolution gives a Poisson sum. At integer k≥0,

```text
P(K₁+K₂=k)
 = exp(−λ₁−λ₂) Σ_{j=0}^k λ₁ʲ λ₂^{k−j}/[j!(k−j)!]
 = exp(−λ₁−λ₂)(λ₁+λ₂)ᵏ/k!.
```

The second equality is the binomial theorem. A zero parameter can be handled as a deterministic zero summand. Dependent Poisson marginals do not justify the convolution product.

### Step by step: the Poisson count

**The story.** Count how many times something happens when there are very many opportunities, each with a very small chance, and the expected total is a moderate number `λ`. The next section makes "very many, very small" precise as a limit of binomial counts. This section takes the resulting formula as the definition and works out its properties.

**Say it aloud.** Read `P(K=k) = exp(−λ) λᵏ/k!` as "the probability that K equals k is e to the minus lambda, times lambda to the k, over k factorial". `λ` is the Greek letter lambda, said "LAM-duh". `exp(−λ)` is the exponential function at `−λ`, also written `e^(−λ)` (lesson 041). `k!` is "k factorial", the product `1 × 2 × ⋯ × k`, with `0! = 1`. "Poisson" is said "pwah-SOHN". By meaning: "lambda is the expected count; the formula gives the chance of seeing exactly k". Say "Poisson with mean two", not "Poisson two" alone, the first time, so the listener knows what the parameter measures.

**How to think about it.** Ask these questions in order.

1. *What kind of object is K?* A count with no upper limit: possible values 0, 1, 2, …
2. *What is the input?* One number `λ ≥ 0`. It is both the mean and the variance.
3. *Where does each factor come from?* `λᵏ/k!` are the terms of the exponential series: `exp(λ) = 1 + λ + λ²/2! + λ³/3! + ⋯` (lesson 041). They are positive and add to `exp(λ)`. Multiplying every term by `exp(−λ) = 1/exp(λ)` rescales them to add to one. So the Poisson probabilities are the exponential series, normalised.
4. *What is the fastest check on a claimed Poisson model?* Mean equals variance. If the true variance differs from the true mean, the count law is not Poisson. For observed counts, first allow for sampling fluctuation and check that the observations are meant to share one parameter. Bursts, exclusions or changing rates can produce a mismatch; the mismatch alone does not identify its cause.
5. *What is it not saying?* The formula describes one count. It does not by itself say that counts in different time windows are independent, or that events arrive at a steady rate; those are extra assumptions of a "Poisson process".

**By hand, every step.** Take `λ = 2`. A calculator gives `exp(−2) ≈ 0.135335`.

1. `P(K=0) = exp(−2) × 2⁰/0! = exp(−2) × 1/1 ≈ 0.1353`.
2. `P(K=1) = exp(−2) × 2¹/1! = 2 exp(−2) ≈ 0.2707`.
3. `P(K=2) = exp(−2) × 2²/2! = exp(−2) × 4/2 = 2 exp(−2) ≈ 0.2707`.
4. `P(K=3) = exp(−2) × 2³/3! = exp(−2) × 8/6 = (4/3) exp(−2) ≈ 0.1804`.
5. `P(K=4) = exp(−2) × 2⁴/4! = exp(−2) × 16/24 = (2/3) exp(−2) ≈ 0.0902`.
6. A quicker route from one probability to the next: `P(K=k) = P(K=k−1) × λ/k`. (Going from `k−1` to `k` multiplies the numerator by `λ` and the denominator by `k`.) So multiply by `2/1`, then `2/2`, then `2/3`, then `2/4`: the probabilities rise while `k < λ` and fall once `k > λ`.
7. The first five add to `(1 + 2 + 2 + 4/3 + 2/3) exp(−2) = 7 exp(−2) ≈ 0.9473`. The remaining `0.0527` belongs to counts of 5 and more.

The mean, with the index shift written out. To show: `E[K] = λ`.

1. `E[K] = Σ_(k≥0) k × exp(−λ) λᵏ/k!`. (Definition of expectation for a countable table.)
2. The `k = 0` term is `0 × (…) = 0`, so the sum may start at `k = 1`. (Drop a zero term.)
3. For `k ≥ 1`, `k/k! = k/(k × (k−1)!) = 1/(k−1)!`. (Definition of factorial; cancel `k`.)
4. `E[K] = exp(−λ) Σ_(k≥1) λᵏ/(k−1)!`. (Step 3; the constant `exp(−λ)` moves outside.)
5. `λᵏ = λ × λ^(k−1)`. So `E[K] = λ exp(−λ) Σ_(k≥1) λ^(k−1)/(k−1)!`. (Factor one `λ` out.)
6. Rename `j = k − 1`. When `k = 1`, `j = 0`; as `k` runs over 1, 2, 3, …, `j` runs over 0, 1, 2, … So the sum is `Σ_(j≥0) λʲ/j!`. (Change of index: the same terms under a new label.)
7. `Σ_(j≥0) λʲ/j! = exp(λ)`. (The exponential series, lesson 041.)
8. `E[K] = λ exp(−λ) exp(λ) = λ`. (`exp(−λ) exp(λ) = 1`.)

All terms are nonnegative, so regrouping and renaming are allowed (lesson 053's treatment of nonnegative sums).

The variance, by the same shift done twice.

1. `E[K(K−1)] = Σ_(k≥2) k(k−1) exp(−λ) λᵏ/k!`. (The `k = 0` and `k = 1` terms are zero.)
2. `k(k−1)/k! = 1/(k−2)!` for `k ≥ 2`. (Cancel two factors.)
3. `E[K(K−1)] = λ² exp(−λ) Σ_(k≥2) λ^(k−2)/(k−2)! = λ² exp(−λ) exp(λ) = λ²`. (Factor `λ²`; rename `j = k − 2`.)
4. `K² = K(K−1) + K`. (Expand: `K² − K + K`.)
5. `E[K²] = E[K(K−1)] + E[K] = λ² + λ`. (Linearity.)
6. `Var(K) = E[K²] − (E[K])² = λ² + λ − λ² = λ`.

For `λ = 2`: mean 2, `E[K²] = 6`, variance 2, standard deviation `sqrt(2) ≈ 1.41`.

Why use `K(K−1)` and not `K²` directly? Because `k(k−1)` cancels cleanly against `k!`, while `k²` does not. Choosing the quantity that cancels is the step an experienced person does silently.

The sum of two independent Poisson counts, the original text's last display, slowed down. The word **convolution** there names this rule: for two independent counts, the probability that their sum equals `k` is the sum, over every split of `k` into `j` and `k − j`, of the product of the two probabilities, `P(K₁ + K₂ = k) = Σ_(j=0)^k P(K₁ = j) P(K₂ = k − j)`. The events `{K₁ = j, K₂ = k − j}` for different `j` are disjoint and together make up `{K₁ + K₂ = k}` (add), and independence turns each joint probability into a product (multiply). To show: the result is the Poisson(`λ₁ + λ₂`) probability.

1. `P(K₁ + K₂ = k) = Σ_(j=0)^k [exp(−λ₁) λ₁ʲ/j!] × [exp(−λ₂) λ₂^(k−j)/(k − j)!]`. (Convolution; the two Poisson formulas.)
2. `= exp(−λ₁ − λ₂) Σ_(j=0)^k λ₁ʲ λ₂^(k−j)/[j!(k − j)!]`. (`exp(−λ₁) exp(−λ₂) = exp(−λ₁ − λ₂)` does not depend on `j` and moves outside the sum.) This is the first line of the original display.
3. `= exp(−λ₁ − λ₂) × (1/k!) × Σ_(j=0)^k [k!/(j!(k − j)!)] λ₁ʲ λ₂^(k−j)`. (Multiply and divide by `k!`: `1/[j!(k − j)!] = (1/k!) × k!/[j!(k − j)!]`.)
4. `k!/[j!(k − j)!] = C(k, j)`. (The formula for "k choose j", lesson 019.)
5. `Σ_(j=0)^k C(k, j) λ₁ʲ λ₂^(k−j) = (λ₁ + λ₂)ᵏ`. (The binomial theorem, the same theorem that made the binomial probabilities add to one.)
6. `P(K₁ + K₂ = k) = exp(−λ₁ − λ₂)(λ₁ + λ₂)ᵏ/k!`, the Poisson(`λ₁ + λ₂`) probability.

Numbers for `λ₁ = 2`, `λ₂ = 3`, `k = 3`: the sum in step 2 is `3³/(0!3!) + 2·3²/(1!2!) + 2²·3/(2!1!) + 2³/(3!0!) = 27/6 + 9 + 6 + 8/6 = 125/6`, and `(2 + 3)³/3! = 125/6`. They agree; snippet 056-10 below checks the full probabilities.

**Picture.** Three panels: Poisson bars for `λ = 0.5`, `2` and `6`. The dashed line marks the mean `λ`, and the thick bar under the axis reaches one standard deviation `sqrt(λ)` to each side. Look first at the bar at `k = 0`: its height is `exp(−λ)`, the probability that nothing happens, printed in each title (0.607, 0.135, 0.002). Then look at the shape: for small `λ` the bars are piled at 0 and fall quickly; for larger `λ` the pile moves right to around `λ` and widens. Conclude: one number controls the position and the width together. The mean is `λ` and the standard deviation is `sqrt(λ)`, so a Poisson count with a larger mean is more spread out in absolute terms and less spread out relative to its mean (`sqrt(λ)/λ = 1/sqrt(λ)`).

![Three bar charts of Poisson distributions with lambda equal to 0.5, 2 and 6, each with a dashed line at the mean and a thick bar showing one standard deviation, the bars moving right and widening as lambda grows](../../figures/056_poisson.png)

**In Python, line by line.** The first snippet builds the probabilities with the step rule `× λ/k`, checks the totals with truncated sums, and checks the sum rule for two independent Poisson counts. The second simulates.

<!-- run:056-10 -->
```python
import math

lam = 2.0
mass = math.exp(-lam)
total = mean = second = 0.0
print(" k    P(K=k)   sum so far")
for k in range(0, 31):
    if k > 0:
        mass = mass * lam / k
    total += mass
    mean += k * mass
    second += k * k * mass
    if k <= 6 or k == 30:
        print(f"{k:2d} {mass:9.6f} {total:12.9f}")
print(f"from the first 31 terms: total {total:.12f}, mean {mean:.9f}, E[K^2] {second:.9f}, variance {second - mean**2:.9f}")


def poisson(k, rate):
    return math.exp(-rate) * rate**k / math.factorial(k)


for k in [0, 1, 3]:
    convolution = sum(poisson(j, 2.0) * poisson(k - j, 3.0) for j in range(k + 1))
    print(f"P(K1 + K2 = {k}) by adding products: {convolution:.9f}   Poisson(5) formula: {poisson(k, 5.0):.9f}")
```
<!-- out:056-10 -->
```text
 k    P(K=k)   sum so far
 0  0.135335  0.135335283
 1  0.270671  0.406005850
 2  0.270671  0.676676416
 3  0.180447  0.857123460
 4  0.090224  0.947346983
 5  0.036089  0.983436392
 6  0.012030  0.995466194
30  0.000000  1.000000000
from the first 31 terms: total 1.000000000000, mean 2.000000000, E[K^2] 6.000000000, variance 2.000000000
P(K1 + K2 = 0) by adding products: 0.006737947   Poisson(5) formula: 0.006737947
P(K1 + K2 = 1) by adding products: 0.033689735   Poisson(5) formula: 0.033689735
P(K1 + K2 = 3) by adding products: 0.140373896   Poisson(5) formula: 0.140373896
```

Line by line:

- `mass = math.exp(-lam)` starts with `P(K=0) = exp(−2)`.
- Inside the loop, `mass = mass * lam / k` (for `k > 0`) is the step rule: each probability is the previous one times `λ/k`. No factorial is computed.
- `total`, `mean` and `second` accumulate `P`, `k·P` and `k²·P`.
- After 31 terms the total is 1 to twelve decimal places, the mean is 2, `E[K²]` is 6 and the variance is 2. The terms beyond `k = 30` are too small to change the printed digits. This is a numerical check with a truncated sum, not a proof; the proof is the index shift above.
- `poisson(k, rate)` is the formula written directly, with `math.factorial`.
- The last loop computes `P(K₁ + K₂ = k)` for independent `K₁ ~ Poisson(2)` and `K₂ ~ Poisson(3)` by adding, over every way to split `k` into `j` and `k − j`, the product of the two probabilities (independence: multiply; disjoint cases: add). The result matches the Poisson(5) formula. The sum of independent Poisson counts is Poisson with the means added.

<!-- run:056-11 -->
```python
import math

import numpy as np

rng = np.random.default_rng(4)
for lam in [0.5, 2.0, 6.0]:
    counts = rng.poisson(lam, size=200000)
    print(f"lambda = {lam}: simulated mean {counts.mean():.4f}, variance {counts.var():.4f}, "
          f"share of zeros {(counts == 0).mean():.4f} (exp(-lambda) = {math.exp(-lam):.4f}), largest count {counts.max()}")

both = rng.poisson(2.0, size=200000) + rng.poisson(3.0, size=200000)
print(f"Poisson(2) + Poisson(3), independent: mean {both.mean():.4f}, variance {both.var():.4f}")

same = rng.poisson(2.0, size=200000)
doubled = same + same
print(f"Poisson(2) added to itself:           mean {doubled.mean():.4f}, variance {doubled.var():.4f}, odd values seen: {bool((doubled % 2 == 1).any())}")
```
<!-- out:056-11 -->
```text
lambda = 0.5: simulated mean 0.5007, variance 0.5004, share of zeros 0.6062 (exp(-lambda) = 0.6065), largest count 6
lambda = 2.0: simulated mean 2.0067, variance 2.0096, share of zeros 0.1343 (exp(-lambda) = 0.1353), largest count 12
lambda = 6.0: simulated mean 5.9999, variance 5.9831, share of zeros 0.0025 (exp(-lambda) = 0.0025), largest count 19
Poisson(2) + Poisson(3), independent: mean 4.9977, variance 4.9856
Poisson(2) added to itself:           mean 3.9914, variance 7.9987, odd values seen: False
```

Line by line:

- `rng.poisson(lam, size=200000)` draws 200000 Poisson counts. For each `λ`, the simulated mean and variance are both close to `λ`, and the share of zeros is close to `exp(−λ)`.
- `both` adds two independent sets of draws. Its mean and variance are both close to 5, as Poisson(5) requires.
- `doubled = same + same` adds a Poisson(2) count to itself: the two summands are completely dependent. Its mean is about 4 and its variance about 8 (`Var(2K) = 4 Var(K)`), so mean and variance differ, and it takes only even values. It is not Poisson. Independence was needed for the sum rule.

**Common mistake.** Computing `λᵏ/k!` directly for large `k`. Both `λᵏ` and `k!` become enormous while their ratio stays small, and the direct computation fails before the division happens.

<!-- run:056-12 -->
```python
import math

lam, k = 50.0, 200
try:
    direct = math.exp(-lam) * lam**k / math.factorial(k)
    print("direct:", direct)
except OverflowError as error:
    print("direct formula:", type(error).__name__, "-", error)

mass = math.exp(-lam)
for j in range(1, k + 1):
    mass = mass * lam / j
print("step rule:      ", mass)

log_mass = -lam + k * math.log(lam) - math.lgamma(k + 1)
print("with logarithms:", math.exp(log_mass), "  log of the probability:", round(log_mass, 4))

lam, k = 1000.0, 1000
mass = math.exp(-lam)
for j in range(1, k + 1):
    mass = mass * lam / j
log_mass = -lam + k * math.log(lam) - math.lgamma(k + 1)
print("lambda=1000: starting mass", math.exp(-lam), "  step rule at k=1000", mass)
print(f"lambda=1000: logarithmic formula at k=1000 {math.exp(log_mass):.11f}")
```
<!-- out:056-12 -->
```text
direct formula: OverflowError - (34, 'Numerical result out of range')
step rule:       1.521907061062771e-57
with logarithms: 1.5219070610628614e-57   log of the probability: -130.8274
lambda=1000: starting mass 0.0   step rule at k=1000 0.0
lambda=1000: logarithmic formula at k=1000 0.01261461135
```

The direct formula raises `OverflowError`: `50.0**200` is about `10^340`, beyond the largest 64-bit float (about `1.8 × 10^308`). For `λ = 50`, the two repairs agree with each other. The step rule multiplies by `λ/j` one factor at a time, so no intermediate value is huge. The logarithmic form computes `log P = −λ + k log λ − log(k!)`, using `math.lgamma(k + 1)`, which returns `log(k!)` without forming `k!`. Why that name and why `k + 1`: the **Gamma function** `Γ` (capital gamma) is a function defined for real numbers that, at whole numbers, agrees with the factorial shifted by one, `Γ(n) = (n − 1)!` for every positive integer `n` (see Sources); so `Γ(k + 1) = k!`, and `math.lgamma(x)` returns the natural logarithm of `|Γ(x)|`. Calling `math.lgamma(k)` would give `log((k − 1)!)`, the wrong term. A quick check: `math.lgamma(6)` and `math.log(math.factorial(5))` are both `4.78749174278204…`, and `math.gamma(6)` is `120.0 = 5!`. Machine-learning code works with log-probabilities for the same reason. How to notice: an `OverflowError`, an `inf` or a `nan` from a formula that mixes powers and factorials. The step rule works here because its starting mass is representable. It fails if `exp(−λ)` rounds to zero: every later multiplication still gives zero. The added `λ = 1000`, `k = 1000` check above shows that failure, while the logarithmic formula gives about `0.01261461135`. Use the logarithmic form in that case. It still uses floating-point arithmetic: an extremely small final probability can itself round to zero, and extreme inputs can lose precision.

**Why a researcher cares.**

- *Rare-event counts.* The number of times a rare token appears in a corpus, the number of out-of-memory failures in a week of jobs, the number of label errors in a batch: each is a count over many opportunities with a small chance each, and the Poisson model gives a first estimate of the fluctuation to expect, `sqrt(λ)`. A token expected twice in a corpus is absent with probability `exp(−2) ≈ 13.5` percent. So "this token never appears in the training data" is unsurprising for a token expected twice and is strong evidence of a difference for a token expected twenty times (`exp(−20)` is about `2 × 10⁻⁹`).
- *Count regression.* When the target is a count, the Poisson model supplies the loss: the main tutorial's [Classical ML foundations, section 10, "Generalized linear models"](../../../tutorial/00_classical_ml_foundations.md) works an example that begins "For Poisson counts", and lists among its common mistakes "Using a Poisson variance assumption without checking dispersion".
- *The check.* Real count data often has variance much larger than its mean, because events come in bursts or share causes. Computing the mean and variance of your counts, as the simulation above does, is the first test of whether the Poisson model is usable.

## A fixed-count Poisson limit follows from binomial probabilities

Fix λ>0 and a nonnegative integer k. For integer n sufficiently large, let S_n~Binomial(n,λ/n), with n>λ and n≥k. The expected count is always λ. Its kth mass can be written

```text
P(S_n=k)
 = [λᵏ/k!] [∏_{j=0}^{k−1}(1−j/n)]
   (1−λ/n)ⁿ (1−λ/n)^{−k}.
```

The finite product and the last factor tend to one. To evaluate the middle factor, use the derivative of ln at one: ln(1+u)/u→1 as u→0. Hence

```text
n ln(1−λ/n)=−λ [ln(1−λ/n)/(−λ/n)] → −λ,
```

and continuity of the exponential gives (1−λ/n)ⁿ→exp(−λ). Thus P(S_n=k) tends to the Poisson kth mass. Empty products equal one, so this also covers k=0. At λ=0 every S_n is identically zero and the limit is immediate.

This proves convergence for each fixed count, and therefore for any fixed finite collection of counts by adding finitely many limits. It does not give an error bound for a chosen finite n, or justify using Poisson probabilities whenever someone calls an event “rare.” The trial assumptions, the actual parameter sizes, and the desired event accuracy still matter.

### Step by step: from binomial to Poisson

This part rewrites one binomial probability as a product of four factors, watches each factor as `n` grows, and states exactly what the limit proves.

**The story.** Hold the expected count fixed at `λ` and split the opportunity into more and more, smaller and smaller, independent chances: `n` trials, each with success probability `λ/n`. For every `n` the count is Binomial(n, λ/n) with mean `n × λ/n = λ`. As `n` grows, the probability of each particular count `k` settles to the Poisson value.

**Say it aloud.** Read `P(S_n = k) → exp(−λ) λᵏ/k!` as "the probability that S n equals k tends to e to the minus lambda, lambda to the k, over k factorial, as n tends to infinity". The arrow is read "tends to" or "converges to". Say the quantifiers: "for each fixed k, as n grows". Read `(1 − λ/n)ⁿ → exp(−λ)` as "one minus lambda over n, to the power n, tends to e to the minus lambda". Read `∏_(j=0)^(k−1) (1 − j/n)` as "the product, for j from zero to k minus one, of one minus j over n"; the symbol `∏` (capital pi) means "multiply the terms", as `Σ` means "add the terms". Do not say "a binomial with small p is a Poisson": for every finite `n` they are different distributions (a binomial count cannot exceed `n`); the statement is about a limit.

**How to think about it.** Ask these questions in order.

1. *What is fixed and what varies?* `λ` and `k` are fixed. `n` grows, and with it the success probability `λ/n` shrinks.
2. *What is the plan?* Write the binomial probability as (the Poisson-looking factor `λᵏ/k!`) × (three other factors), then show each of the three tends to a limit: 1, `exp(−λ)` and 1.
3. *Which factor does the real work?* `(1 − λ/n)ⁿ`. It is the probability that all `n` trials fail, and its limit `exp(−λ)` is where the exponential enters.
4. *What does the limit prove?* For each fixed `k`, convergence of one probability. Adding finitely many such limits gives convergence for any fixed finite set of counts.
5. *What does it not prove?* How close the two are for a particular `n`. That needs an error bound, which is a separate theorem. One is cited at the end of this part.

**By hand, every step.** First with numbers: `λ = 2`, `k = 2`.

1. `P(S_n = 2) = C(n, 2) (2/n)² (1 − 2/n)^(n−2)`. (Binomial formula with `p = 2/n`.)
2. `C(n, 2) = n(n − 1)/2`. (Lesson 019.)
3. `C(n, 2) × (2/n)² = [n(n − 1)/2] × [2²/n²] = [2²/2] × [n(n − 1)/n²]`. (Regroup the factors.)
4. `n(n − 1)/n² = (n/n) × ((n − 1)/n) = 1 × (1 − 1/n)`. (Split the fraction.)
5. `(1 − 2/n)^(n−2) = (1 − 2/n)ⁿ × (1 − 2/n)^(−2)`. (Rule of exponents: `a^(n−2) = aⁿ × a^(−2)`.)
6. Together: `P(S_n = 2) = [2²/2!] × [1 × (1 − 1/n)] × (1 − 2/n)ⁿ × (1 − 2/n)^(−2)`.
7. For `n = 10`: the four factors are `2`, `0.9`, `0.8¹⁰ ≈ 0.107374` and `0.8^(−2) = 1/0.64 = 1.5625`. Their product is about `0.30199`.
8. Check with the formula directly: `C(10, 2) × 0.2² × 0.8⁸ = 45 × 0.04 × 0.16777216 ≈ 0.30199`. They agree.
9. The Poisson value is `exp(−2) × 2²/2! = 2 exp(−2) ≈ 0.27067`. At `n = 10` the binomial value is about 12 percent too large. The snippet below continues to `n = 10000`.

The general factorisation, for any fixed `k`.

1. `C(n, k) = n(n − 1)(n − 2)⋯(n − k + 1)/k!`. (`k` factors on top, lesson 019.)
2. `C(n, k) × (λ/n)ᵏ = [λᵏ/k!] × [n(n − 1)⋯(n − k + 1)/nᵏ]`. (Regroup.)
3. `n(n − 1)⋯(n − k + 1)/nᵏ = (n/n)((n − 1)/n)⋯((n − k + 1)/n) = ∏_(j=0)^(k−1) (1 − j/n)`. (One factor of `n` in the denominator for each of the `k` factors on top.)
4. `(1 − λ/n)^(n−k) = (1 − λ/n)ⁿ × (1 − λ/n)^(−k)`. (Rule of exponents.)
5. `P(S_n = k) = [λᵏ/k!] × [∏_(j=0)^(k−1) (1 − j/n)] × (1 − λ/n)ⁿ × (1 − λ/n)^(−k)`.

The limit of each factor as `n → ∞`, with `k` and `λ` fixed.

1. `λᵏ/k!` does not contain `n`. It stays.
2. `∏_(j=0)^(k−1) (1 − j/n)`: a product of a fixed number `k` of factors, each tending to 1 because `j/n → 0`. A product of finitely many factors that each tend to 1 tends to 1. (For `k = 0` the product is empty, and an empty product is 1.)
3. `(1 − λ/n)^(−k)`: the base tends to 1 and the exponent `−k` is fixed, so it tends to `1^(−k) = 1`.
4. `(1 − λ/n)ⁿ`: here the base tends to 1 while the exponent grows, so neither "it tends to 1" nor "it tends to 0" can be concluded by inspection. Take the logarithm: `ln[(1 − λ/n)ⁿ] = n ln(1 − λ/n)`. (Logarithm of a power.)
5. Write `u = −λ/n`, so `u → 0` and `n = −λ/u`. Then `n ln(1 − λ/n) = (−λ/u) ln(1 + u) = −λ × [ln(1 + u)/u]`. (Substitute.)
6. `ln(1 + u)/u → 1` as `u → 0`. (This ratio is `[ln(1 + u) − ln(1)]/u`, the difference quotient of `ln` at 1, and the derivative of `ln` at 1 is `1/1 = 1`, lesson 041.)
7. So `n ln(1 − λ/n) → −λ`, and because the exponential function is continuous (lesson 038), `(1 − λ/n)ⁿ = exp(n ln(1 − λ/n)) → exp(−λ)`.
8. Multiply the four limits: `P(S_n = k) → [λᵏ/k!] × 1 × exp(−λ) × 1 = exp(−λ) λᵏ/k!`.

Where each hypothesis was used: `k` fixed makes the product in step 2 finite; `n > λ` keeps `1 − λ/n` positive so that its logarithm exists; `n ≥ k` makes the binomial coefficient meaningful.

**In Python, line by line.**

<!-- run:056-13 -->
```python
import math

lam, k = 2.0, 2
poisson = math.exp(-lam) * lam**k / math.factorial(k)
print("        n   lam^k/k!   product   (1-lam/n)^n   (1-lam/n)^-k   all four   binomial   Poisson")
for n in [10, 100, 1000, 10000, 100000]:
    first = lam**k / math.factorial(k)
    second = math.prod(1 - j / n for j in range(k))
    third = (1 - lam / n) ** n
    fourth = (1 - lam / n) ** (-k)
    binomial = math.comb(n, k) * (lam / n) ** k * (1 - lam / n) ** (n - k)
    print(f"{n:9d} {first:10.4f} {second:9.5f} {third:13.6f} {fourth:14.6f} {first * second * third * fourth:10.6f} {binomial:10.6f} {poisson:9.6f}")
print(f"exp(-lam) = {math.exp(-lam):.6f}")

print("largest gap |binomial - Poisson| over k = 0..10:")
for n in [10, 100, 1000, 10000]:
    gap = max(abs(math.comb(n, j) * (lam / n) ** j * (1 - lam / n) ** (n - j) - math.exp(-lam) * lam**j / math.factorial(j))
              for j in range(11))
    print(f"  n = {n:6d}: {gap:.6f}")
```
<!-- out:056-13 -->
```text
        n   lam^k/k!   product   (1-lam/n)^n   (1-lam/n)^-k   all four   binomial   Poisson
       10     2.0000   0.90000      0.107374       1.562500   0.301990   0.301990  0.270671
      100     2.0000   0.99000      0.132620       1.041233   0.273414   0.273414  0.270671
     1000     2.0000   0.99900      0.135065       1.004012   0.270942   0.270942  0.270671
    10000     2.0000   0.99990      0.135308       1.000400   0.270698   0.270698  0.270671
   100000     2.0000   0.99999      0.135333       1.000040   0.270673   0.270673  0.270671
exp(-lam) = 0.135335
largest gap |binomial - Poisson| over k = 0..10:
  n =     10: 0.031319
  n =    100: 0.002743
  n =   1000: 0.000271
  n =  10000: 0.000027
```

Line by line:

- `poisson` is the limit value for `k = 2`.
- Inside the loop, `first` to `fourth` are the four factors. `math.prod(...)` multiplies the values it is given; `1 - j / n for j in range(k)` produces `1 − 0/n` and `1 − 1/n` for `k = 2`.
- `binomial` is the probability computed directly from the formula. The column "all four" (the product of the four factors) equals it on every row, which confirms the factorisation.
- Read the columns downward. `product` climbs to 1. `(1-lam/n)^n` climbs to `exp(−2) ≈ 0.135335` (six decimals kept). `(1-lam/n)^-k` falls to 1. The binomial column approaches the Poisson column: `0.301990`, then `0.273414`, and closer with each row.
- The second table takes the largest difference over the counts 0 to 10. It falls by about a factor of 10 each time `n` is multiplied by 10.

**Picture.** Left: for each count `k`, three bars stand side by side, Binomial(5, 2/5), Binomial(20, 2/20) and Binomial(100, 2/100), all with mean 2; the black diamonds are the Poisson(2) probabilities. The bars for `n = 5` miss the diamonds by a visible amount (and there is no bar beyond `k = 5`, because 5 trials cannot give 6 successes); the bars for `n = 100` nearly touch them. Right: the total distance between the two distributions (half the sum over all `k` of the absolute differences, a quantity called the **total variation distance**) against `n`, on logarithmic axes. The markers fall on a line of slope −1: ten times the trials, one tenth of the distance. The dashed line is the bound `λ²/n` from the theorem cited below; the measured distances lie below it. Conclude: the limit is approached at the rate `1/n`, and for a given `n` the size of the error can be bounded, not only guessed.

![Left: grouped bars of binomial probabilities with mean 2 for 5, 20 and 100 trials beside black diamonds for the Poisson probabilities, the bars approaching the diamonds as the number of trials grows. Right: the total variation distance between binomial and Poisson falling in proportion to one over n on logarithmic axes, below the dashed bound lambda squared over n](../../figures/056_poisson_limit.png)

**Common mistake.** Treating "rare" as enough. The limit needs `n` large with `np` held fixed, and independent trials. The approximation is poor when `n` is small (the `n = 10` row above is 12 percent off at `k = 2`), and dependence can invalidate it: shared causes can add positive covariance terms to the count variance. For indicators with common success probability p, `Var(S) = np(1 − p) + 2 Σ_(i<j) Cov(X_i, X_j)`. Since `E[S] = np`, the variance exceeds the mean only if `2 Σ_(i<j) Cov(X_i, X_j) > np²`. For example, let `X₁ = X₂ = X ~ Bernoulli(0.9)`. The failures occur together, but `E[2X] = 1.8` and `Var(2X) = 4 × 0.9 × 0.1 = 0.36`, below the mean. How to notice: compare the observed variance with the model variance, allowing for sampling fluctuation; this is a model check, not a diagnosis of the cause. The repair: check the story (many independent chances, each small) before using the formula, and when accuracy matters, compute the binomial probability itself, which the snippet does in one line.

**A finite-n statement.** The original text says its proof gives no error bound for a chosen `n`. A separate result does. Le Cam's theorem states that for independent Bernoulli variables with success probabilities `p₁, …, p_n` and `λ_n = p₁ + ⋯ + p_n`, the total variation distance between the distribution of their sum and Poisson(`λ_n`) is less than `p₁² + ⋯ + p_n²`. The strict "less than" needs at least one `p_i > 0`: when every `p_i` is 0, the sum is always 0, `λ_n = 0`, Poisson(0) is also always 0, and both sides are 0, so the safe reading for all cases is "at most". With every `p_i = λ/n` the bound is `n × (λ/n)² = λ²/n`. This is the dashed line in the picture. The theorem is quoted here from its reference page (see Sources) and is not proved in this course.

**By hand, every step.** Why does total variation bound an event probability? Write `d_k = P(k) − Q(k)` for two probability tables. Their totals are both 1, so `Σ_k d_k = 0`. Let `D₊` be the sum of the positive differences and `D₋` the absolute sum of the negative ones. Then `D₊ = D₋`, and `D₊ + D₋ = Σ_k |d_k|`. Each is therefore half the absolute sum, the total variation distance. For any event A (any set of counts), adding only the differences in A gives a number between `−D₋` and `D₊`. Thus `|P(A) − Q(A)| ≤ (1/2) Σ_k |P(k) − Q(k)|`. Say: "total variation bounds the probability error for every event, including a tail such as at least three occurrences." For example, tables `(1/2, 1/3, 1/6)` and `(1/3, 1/3, 1/3)` differ by `(1/6, 0, −1/6)`. Their total variation is `1/6`; the event containing only the first value attains that error.

**Why a researcher cares.** For `n = 100000` independent token positions with a common token probability `p = 0.00002`, the count is modelled as Binomial(100000, 0.00002), and the Poisson(2) approximation is off by less than `λ²/n = 4/100000 = 0.00004` in total variation. The binomial coefficient `C(100000, k)` is awkward to work with; `exp(−2) 2ᵏ/k!` is not. That is the practical value of the limit: when the trials are many, independent and individually unlikely, one parameter (the expected count) is enough. The condition that fails most often in practice is independence: occurrences of a word cluster within documents, so real word counts are more variable than this model says.

## Sampling without replacement produces a hypergeometric law

Take a population of N≥1 distinct items, K of which are marked, where 0≤K≤N. Choose a subset of size n uniformly among all C(N,n) subsets, with 0≤n≤N. The count H of marked sampled items has the **hypergeometric distribution**.

To get H=k, choose k of the K marked items and n−k of the N−K unmarked items. These choices determine a unique sample, so

```text
P(H=k)=C(K,k)C(N−K,n−k)/C(N,n)
```

for max(0,n−(N−K))≤k≤min(n,K), and zero otherwise. Summing the numerators counts every size-n subset exactly once, proving normalization combinatorially. This is sampling without replacement; the sample's members are distinct.

To derive moments, consider an equivalent procedure: uniformly order the sampled items. Every subset has n! orders, so forgetting order recovers the same uniform-subset model. Let I_i indicate whether draw position i is marked and put p=K/N. Symmetry gives E[I_i]=p and hence E[H]=np, without needing independence.

For N>1 and distinct positions i,j, ordered counting gives

```text
E[I_i I_j]=K(K−1)/[N(N−1)],
Cov(I_i,I_j)=−p(1−p)/(N−1).
```

The second identity follows by subtracting p² and simplifying. When 0<K<N, seeing one marked item reduces the fraction remaining, producing negative dependence. Use the variance-of-sum formula, including all n(n−1) ordered off-diagonal covariance terms:

```text
Var(H)=np(1−p)+n(n−1)[−p(1−p)/(N−1)]
      = np(1−p)(N−n)/(N−1).
```

For n=0 or n=1 the pair contribution is empty and the same formula applies when N>1. If N=1, all allowed sample counts are deterministic, so the variance is zero; do not evaluate the formula's zero denominator. Sampling the entire population n=N also gives zero variance. The factor (N−n)/(N−1) is a **finite-population correction** relative to independent Bernoulli sampling of the same size and success proportion.

### Step by step: sampling without replacement

**The story.** A population has `N` items, of which `K` are marked. Take `n` of them at once, every set of `n` equally likely, and count the marked items in the sample. No item can be taken twice. That count is the hypergeometric variable `H`.

**Say it aloud.** Read `P(H=k) = C(K,k) C(N−K,n−k)/C(N,n)` as "the probability that H equals k is K choose k, times N minus K choose n minus k, over N choose n". By meaning: "the number of samples with exactly k marked items, divided by the number of all samples". Say the three parameters in a fixed order with their roles: "population N, marked K, sample size n". "Hypergeometric" is said "hy-per-jee-oh-MET-rik". Say "without replacement" for this model and "with replacement" for the binomial: with replacement, put the item back, then choose each next item independently and uniformly from the whole population. Those assumptions give independent Bernoulli(K/N) indicators and a binomial count. Replacement alone does not give independence. From two items, one marked, choose the first uniformly, replace it, and deliberately choose that same item again. Then the count probabilities for 0, 1, 2 are `1/2, 0, 1/2`, whereas Binomial(2, 1/2) gives `1/4, 1/2, 1/4`.

**How to think about it.** Ask these questions in order.

1. *What kind of object is H?* A count from 0 to `n`, further limited by how many marked and unmarked items exist.
2. *What is the sample space?* All subsets of size `n` of the `N` items: `C(N, n)` of them, equally likely. So every probability is a count divided by `C(N, n)` (lesson 051, equally likely outcomes).
3. *How do you count the favourable samples?* A sample with `k` marked items is built by two independent choices: which `k` of the `K` marked items, and which `n − k` of the `N − K` unmarked items. By the product rule of counting (lesson 019) there are `C(K, k) × C(N − K, n − k)`.
4. *Which values of k are possible?* You cannot take more marked items than exist or than the sample holds: `k ≤ min(n, K)`. You cannot take more unmarked items than exist: `n − k ≤ N − K`, that is `k ≥ n − (N − K)`. And `k ≥ 0`.
5. *How does it differ from the binomial?* The draws are dependent. Taking a marked item leaves fewer marked items for the later draws, so two draws are negatively correlated. The mean is the same as the binomial's; the variance is smaller.
6. *What would break it?* A sample that is not uniform over subsets (for example, items chosen by a rule that favours some), or sampling with replacement.

**By hand, every step.** `N = 10` items, `K = 4` marked, sample of `n = 3`.

1. Number of samples: `C(10, 3) = (10 × 9 × 8)/(3 × 2 × 1) = 720/6 = 120`.
2. `k = 0`: `C(4, 0) × C(6, 3) = 1 × 20 = 20`. Probability `20/120 = 1/6`.
3. `k = 1`: `C(4, 1) × C(6, 2) = 4 × 15 = 60`. Probability `60/120 = 1/2`.
4. `k = 2`: `C(4, 2) × C(6, 1) = 6 × 6 = 36`. Probability `36/120 = 3/10`.
5. `k = 3`: `C(4, 3) × C(6, 0) = 4 × 1 = 4`. Probability `4/120 = 1/30`.
6. Check: `20 + 60 + 36 + 4 = 120`. Every sample has been counted exactly once.
7. Mean: `(0 × 20 + 1 × 60 + 2 × 36 + 3 × 4)/120 = (60 + 72 + 12)/120 = 144/120 = 6/5`.
8. Second moment: `(0 × 20 + 1 × 60 + 4 × 36 + 9 × 4)/120 = (60 + 144 + 36)/120 = 240/120 = 2`.
9. Variance: `2 − (6/5)² = 50/25 − 36/25 = 14/25`.
10. Compare with the formulas, `p = K/N = 2/5`: mean `np = 3 × 2/5 = 6/5`; variance `np(1 − p)(N − n)/(N − 1) = 3 × 2/5 × 3/5 × 7/9 = (18/25)(7/9) = 126/225 = 14/25`. They agree.
11. The binomial with the same `n` and `p` has variance `3 × 2/5 × 3/5 = 18/25`. The hypergeometric variance is `7/9` of that.

The support, for exercise 11 of the original text: `N = 8`, `K = 3`, `n = 6`. Upper limit `min(n, K) = min(6, 3) = 3`. Lower limit `n − (N − K) = 6 − 5 = 1`. So `k` is 1, 2 or 3: there are only 5 unmarked items, so a sample of 6 must contain at least one marked item.

The mean, by indicators. Imagine the sample drawn one item at a time, and let `I_i` be 1 when the `i`-th item drawn is marked. Then `H = I₁ + ⋯ + I_n`.

1. `P(I₁ = 1) = K/N = 4/10`. (The first item is equally likely to be any of the 10.)
2. `P(I₂ = 1) = P(I₁ = 1) P(I₂ = 1 | I₁ = 1) + P(I₁ = 0) P(I₂ = 1 | I₁ = 0)`. (Law of total probability, lesson 052.)
3. `= (4/10)(3/9) + (6/10)(4/9) = 12/90 + 24/90 = 36/90 = 4/10`. (After a marked item is removed, 3 marked remain among 9; after an unmarked one, 4 among 9.)
4. So the second draw is marked with the same probability `K/N` as the first, when nothing is known about the first. This is the symmetry the original text uses: every position of a uniformly random order is equally likely to hold any item.
5. `E[H] = E[I₁] + ⋯ + E[I_n] = n × K/N = np`. (Linearity of expectation. The draws are dependent, and linearity does not care.)

The variance, by the variance-of-a-sum formula with its covariance terms (lesson 055).

1. `Var(I_i) = p(1 − p) = (2/5)(3/5) = 6/25`. (Each `I_i` is Bernoulli(p).)
2. `E[I₁ I₂] = P(both marked) = (4/10)(3/9) = 12/90 = 2/15`. (The product of two indicators is 1 exactly when both are 1.) In general `K(K − 1)/[N(N − 1)]`.
3. `Cov(I₁, I₂) = E[I₁ I₂] − E[I₁]E[I₂] = 2/15 − (2/5)² = 2/15 − 4/25 = 10/75 − 12/75 = −2/75`. (Shortcut formula.)
4. Compare with the general expression `−p(1 − p)/(N − 1) = −(6/25)/9 = −6/225 = −2/75`. They agree. The covariance is negative: a marked first draw makes a marked second draw less likely.
5. `Var(H) = Σ_i Var(I_i) + Σ_(i≠j) Cov(I_i, I_j)`. There are `n = 3` variances and `n(n − 1) = 6` ordered pairs of different positions, all with the same covariance by symmetry.
6. `Var(H) = 3 × 6/25 + 6 × (−2/75) = 18/25 − 12/75 = 54/75 − 12/75 = 42/75 = 14/25`. The same value as from the table.
7. In symbols: `Var(H) = np(1 − p) − n(n − 1)p(1 − p)/(N − 1) = np(1 − p)[1 − (n − 1)/(N − 1)] = np(1 − p)(N − n)/(N − 1)`. (Factor out `np(1 − p)`; `1 − (n − 1)/(N − 1) = (N − 1 − n + 1)/(N − 1) = (N − n)/(N − 1)`.)

The simplification in step 4, in general: `K(K − 1)/[N(N − 1)] − (K/N)² = (K/N) × [(K − 1)/(N − 1) − K/N] = (K/N) × [N(K − 1) − K(N − 1)]/[N(N − 1)] = (K/N) × (K − N)/[N(N − 1)] = −p(1 − p)/(N − 1)`, because `(N − K)/N = 1 − p`.

**Picture.** Left: for each count `k`, two bars: the hatched bar is the hypergeometric probability (sampling 3 of 10 without replacement, 4 marked) and the dotted bar is the binomial probability with the same `n = 3` and `p = 0.4` (with replacement). The numbers are printed above the bars. The hypergeometric bars are higher in the middle (`k = 1`, `k = 2`) and lower at the extremes (`k = 0`, `k = 3`): without replacement the sample is pulled toward the population's own proportion. Right: the factor `(N − n)/(N − 1)` by which the variance is reduced, against the sample size, for `N = 10`. It is 1 for a single draw (one draw cannot tell the two schemes apart), `7/9 ≈ 0.778` at `n = 3` (the square marker), and 0 when the whole population is taken, because then the count is exactly `K` with no randomness left. Conclude: the two models share a mean; sampling without replacement is the less variable of the two, and the difference matters when the sample is a noticeable fraction of the population.

![Left: paired bars comparing the hypergeometric probabilities for a sample of 3 from 10 items with 4 marked against binomial probabilities with n equal to 3 and p equal to 0.4. Right: the finite-population variance factor falling in a straight line from 1 at sample size 1 to 0 at sample size 10](../../figures/056_hypergeometric.png)

**In Python, line by line.** The first snippet lists all 120 samples and counts. The second checks the indicator covariance by listing ordered pairs, then simulates.

<!-- run:056-14 -->
```python
from fractions import Fraction as F
from itertools import combinations
from math import comb

N, K, n = 10, 4, 3
items = ["marked"] * K + ["plain"] * (N - K)
tally = {k: 0 for k in range(n + 1)}
samples = 0
for chosen in combinations(range(N), n):
    k = sum(1 for position in chosen if items[position] == "marked")
    tally[k] += 1
    samples += 1
print("number of samples:", samples, "= C(10,3) =", comb(N, n))

masses = {}
for k in range(n + 1):
    masses[k] = F(tally[k], samples)
    formula = F(comb(K, k) * comb(N - K, n - k), comb(N, n))
    print(f"k = {k}: {tally[k]:3d} samples, probability {str(masses[k]):>4}, formula {str(formula):>4}, equal: {masses[k] == formula}")

p = F(K, N)
mean = sum(k * m for k, m in masses.items())
variance = sum((k - mean) ** 2 * m for k, m in masses.items())
print("mean", mean, "= n p =", n * p)
print("variance", variance, "= n p (1-p) (N-n)/(N-1) =", n * p * (1 - p) * F(N - n, N - 1), "  binomial variance n p (1-p) =", n * p * (1 - p))
print("support for N=8, K=3, n=6:", [k for k in range(7) if comb(3, k) * comb(5, 6 - k) > 0])
```
<!-- out:056-14 -->
```text
number of samples: 120 = C(10,3) = 120
k = 0:  20 samples, probability  1/6, formula  1/6, equal: True
k = 1:  60 samples, probability  1/2, formula  1/2, equal: True
k = 2:  36 samples, probability 3/10, formula 3/10, equal: True
k = 3:   4 samples, probability 1/30, formula 1/30, equal: True
mean 6/5 = n p = 6/5
variance 14/25 = n p (1-p) (N-n)/(N-1) = 14/25   binomial variance n p (1-p) = 18/25
support for N=8, K=3, n=6: [1, 2, 3]
```

Line by line:

- `items = ["marked"] * K + ["plain"] * (N - K)` builds a list of 10 labels: the first 4 are marked. Multiplying a list by a number repeats it; `+` joins two lists.
- `combinations(range(N), n)` from `itertools` produces every set of 3 positions out of 10, each once, as tuples such as `(0, 4, 7)`. There are 120.
- `k = sum(1 for position in chosen if items[position] == "marked")` counts how many of the chosen positions hold a marked item.
- `tally[k] += 1` adds one to the count of samples with that `k`.
- The second loop turns the tallies into exact probabilities and compares them with the formula; every line ends in `True`.
- The mean and variance from the table equal `np` and `np(1−p)(N−n)/(N−1)`; the binomial variance `18/25` is printed beside them for comparison.
- The last line finds the possible counts for `N = 8`, `K = 3`, `n = 6` by testing which numerators are nonzero. `math.comb` returns 0 when asked to choose more items than exist, so impossible counts drop out without a special rule.

<!-- run:056-15 -->
```python
from fractions import Fraction as F
from itertools import permutations

import numpy as np

N, K, n = 10, 4, 3
marked = set(range(K))
pairs = list(permutations(range(N), 2))
first = F(sum(1 for a, b in pairs if a in marked), len(pairs))
second = F(sum(1 for a, b in pairs if b in marked), len(pairs))
both = F(sum(1 for a, b in pairs if a in marked and b in marked), len(pairs))
p = F(K, N)
print(len(pairs), "ordered pairs of different items")
print("P(first marked) =", first, "  P(second marked) =", second, "  P(both marked) =", both)
print("Cov(I1, I2) =", both - first * second, "  -p(1-p)/(N-1) =", -p * (1 - p) / (N - 1))
print("Var(H) = n p(1-p) + n(n-1) Cov =", n * p * (1 - p) + n * (n - 1) * (both - first * second))

rng = np.random.default_rng(5)
without = rng.hypergeometric(K, N - K, n, size=200000)
with_replacement = rng.binomial(n, K / N, size=200000)
print(f"simulated without replacement: mean {without.mean():.4f}, variance {without.var():.4f} (14/25 = {14 / 25})")
print(f"simulated with replacement:    mean {with_replacement.mean():.4f}, variance {with_replacement.var():.4f} (18/25 = {18 / 25})")

population = np.array([1] * K + [0] * (N - K))
literal = np.array([rng.choice(population, size=n, replace=False).sum() for _ in range(20000)])
print(f"drawing 3 of the 10 items directly, 20000 times: mean {literal.mean():.4f}, variance {literal.var():.4f}")
```
<!-- out:056-15 -->
```text
90 ordered pairs of different items
P(first marked) = 2/5   P(second marked) = 2/5   P(both marked) = 2/15
Cov(I1, I2) = -2/75   -p(1-p)/(N-1) = -2/75
Var(H) = n p(1-p) + n(n-1) Cov = 14/25
simulated without replacement: mean 1.2004, variance 0.5580 (14/25 = 0.56)
simulated with replacement:    mean 1.2019, variance 0.7187 (18/25 = 0.72)
drawing 3 of the 10 items directly, 20000 times: mean 1.1909, variance 0.5617
```

Line by line:

- `permutations(range(N), 2)` produces every ordered pair of two different items: `10 × 9 = 90` pairs, standing for "first draw, second draw", all equally likely.
- `first`, `second` and `both` are exact probabilities obtained by counting pairs. The first and second draws are marked with the same probability `2/5`; both are marked with probability `2/15`.
- The covariance `−2/75` matches the general expression, and the variance assembled from 3 variances and 6 covariances is `14/25`.
- `rng.hypergeometric(K, N - K, n, size=200000)` draws hypergeometric counts; NumPy's parameters are the number of marked items ("good"), the number of unmarked items ("bad") and the sample size. `rng.binomial(n, K / N, ...)` draws the with-replacement counts.
- The two simulated means are both near `1.2`; the simulated variances are near `0.56` and `0.72`.
- The last block carries out the story literally: `rng.choice(population, size=n, replace=False)` draws 3 different items from an array of four 1s and six 0s, and `.sum()` counts the marked ones. The `for _ in range(20000)` inside the square brackets repeats this 20000 times (the name `_` is used for a loop variable that is not needed). Its mean and variance agree with the hypergeometric routine.

**Common mistake.** Using the binomial variance for a sample taken without replacement, or the reverse. For `N = 10`, `K = 4`, `n = 3` the error is `18/25` against `14/25`, a factor of `9/7 ≈ 1.29`. In the other direction, NumPy's `rng.choice(..., replace=True)` is the default: forgetting `replace=False` silently samples with replacement, and a "sample of 3 different items" may contain the same item twice. How to notice: ask whether the same item can be drawn twice, and compare `n` with `N`. When `n` is a small fraction of `N` the two models nearly coincide (the factor `(N − n)/(N − 1)` is close to 1); when `n` is a large fraction they differ greatly. The repair: match the formula to the sampling mechanism, and pass `replace=` explicitly.

**Why a researcher cares.** If a fixed-size test set is chosen uniformly from all subsets of that size, its count of members of a fixed class is hypergeometric. Randomness and sampling without replacement alone do not imply uniformity: a stratified split is a counterexample, as Problem 6 shows.

- *A rare class in a test split.* A dataset has `N = 1000` examples, of which `K = 50` (5 percent) belong to a rare class. A uniformly chosen test set of `n = 100` contains a hypergeometric number of rare examples with mean `np = 5` and variance `100 × 0.05 × 0.95 × 900/999 ≈ 4.28`, standard deviation about 2.07. Test sets with 2 or with 8 rare examples are ordinary, and a metric computed on the rare class then rests on a handful of items. This is the reason for **stratified** splitting, which fixes the number taken from each class and removes this source of variation. Problem 6 below computes the probabilities.
- *Minibatches within an epoch.* When an epoch visits every example exactly once in a uniformly random permutation, a fixed-size minibatch at a fixed position in that order is a uniform sample without replacement. Its count of any fixed class is hypergeometric. The derivation of minibatch gradient noise in lesson 055 assumed independent draws (with replacement); for sampling without replacement the same finite-population factor `(N − n)/(N − 1)` multiplies the variance, which is close to 1 when the batch is a small part of the dataset.
- *Where a split appears in the main tutorial.* [Classical ML foundations, section 32](../../../tutorial/00_classical_ml_foundations.md) reports "The split contains 426 development and 143 test rows": 143 rows taken from 569 without replacement.

## Mental model

Match the sampling mechanism before choosing the formula. Bernoulli records one event; binomial counts a fixed number of independent equal-probability trials; geometric counts a wait under a constant independent-trial mechanism; Poisson supplies a normalized unbounded count law and a particular binomial limit; hypergeometric counts marked items in a uniform sample without replacement. Similar-looking integer observations can arise from different mechanisms.

## Speaking the language

Say “trials through the first success” or “failures before success,” not merely “geometric.” Read S~Binomial(n,p) as a distributional statement with both parameters specified. Say “mutually independent trials with the same parameter,” “uniform among size-n subsets,” and “a limit for fixed k.” Distinguish a probability mass from a count, and an observed sample variance from a model variance.

## Translation practice

Use exact enumeration to compare a binomial model and a hypergeometric model. In each case, compute the mean and variance from the mass table before comparing with the derived formulas. Predict every probability below.

```python
from fractions import Fraction as F
from math import comb

binomial = {k: F(comb(4, k)) * F(1, 3)**k * F(2, 3)**(4-k)
            for k in range(5)}
hypergeometric = {k: F(comb(4, k) * comb(6, 3-k), comb(10, 3))
                  for k in range(4)}
for name, masses in (("binomial", binomial), ("hypergeometric", hypergeometric)):
    mean = sum(value * weight for value, weight in masses.items())
    variance = sum((value-mean)**2 * weight for value, weight in masses.items())
    print(name, [(value, str(weight)) for value, weight in masses.items()])
    print("total mean variance", sum(masses.values()), mean, variance)
```

Expected output:

```text
binomial [(0, '16/81'), (1, '32/81'), (2, '8/27'), (3, '8/81'), (4, '1/81')]
total mean variance 1 4/3 8/9
hypergeometric [(0, '1/6'), (1, '1/2'), (2, '3/10'), (3, '1/30')]
total mean variance 1 6/5 14/25
```

The dictionary maps each possible count to its exact mass. `comb` performs finite counting; the comprehensions instantiate the stated parameter values. None of these lines estimates a probability by simulation. Repair “the histogram looks binomial, so the trials were independent”: a visual resemblance neither establishes the mechanism nor verifies a joint distribution.

## Exercises

1. For X~Bernoulli(2/5), find its mean, second moment, variance, and the distribution of 1−X.
2. For S~Binomial(4,1/3), calculate P(S=2), P(S≥1), its mean, and its variance.
3. Let all four trial indicators equal one shared Bernoulli(1/3) variable. Find the resulting count's mass function and variance. Why is it not the model in exercise 2?
4. For two independent Bernoulli trials with parameters 1/4 and 3/4, calculate the count's mean and variance and compare them with Binomial(2,1/2).
5. With trials-until-success T~Geometric(1/4), find P(T=3), P(T>4), E[T], Var(T), and the mean number of failures before success.
6. For that geometric model, find P(T>7 | T>3). Would conditioning on T>3 be valid at p=1?
7. For K~Poisson(2), calculate P(K=0), P(K=2), E[K], E[K²], and Var(K), keeping exponential expressions exact.
8. Independent Poisson counts have parameters two and three. Find their sum's distribution and probability of total count one. What assumption permits multiplying the component masses?
9. State precisely what has been proved when Binomial(n,3/n) approaches a Poisson law. Does it certify a particular accuracy at n=100?
10. From ten items, four marked, choose three uniformly without replacement. Find P(H=2), its mean and variance. Compare the variance with three independent Bernoulli trials with p=2/5.
11. In a hypergeometric model with N=8,K=3,n=6, list the allowed success counts. Explain the lower support boundary.
12. Handle these boundaries without undefined powers or divisions: Binomial(0,p), Geometric(1), Poisson(0), and sampling all items in a hypergeometric model. Why does Geometric(0) need a different outcome space?

## Worked solutions

1. The mean and second moment are both 2/5; the variance is (2/5)(3/5)=6/25. The complement indicator is Bernoulli(3/5), because it equals one exactly when X=0.
2. P(S=2)=C(4,2)(1/3)²(2/3)²=8/27. P(S≥1)=1−(2/3)⁴=65/81. Its mean is 4/3 and variance 4(1/3)(2/3)=8/9.
3. The count is zero with probability 2/3 and four with probability 1/3. Scaling the shared indicator by four gives variance 16(1/3)(2/3)=32/9. It has the same mean 4/3 but a different law and variance; the trial indicators are not independent.
4. The count probabilities are 3/16, 5/8, 3/16. Its mean is 1/4+3/4=1, and variance is 3/16+3/16=3/8. Binomial(2,1/2) also has mean one but variance 1/2. Equal mean does not determine the count distribution.
5. P(T=3)=(3/4)²(1/4)=9/64 and P(T>4)=(3/4)⁴=81/256. The mean is four, variance (3/4)/(1/16)=12, and failures-before-success mean is three.
6. Memorylessness gives (3/4)⁴=81/256. At p=1, T=1, so P(T>3)=0 and that conditional probability is undefined.
7. The masses are exp(−2) and 2 exp(−2), respectively. E[K]=2, E[K²]=2²+2=6, and Var(K)=2.
8. The sum is Poisson(5); probability of one is 5 exp(−5). Independence gives the product joint masses used in convolution. The marginal family names alone do not supply it.
9. For every fixed nonnegative integer k, the binomial kth probability tends to exp(−3)3ᵏ/k! as n→∞, with n>3 eventually. Finite sums of such masses converge too. This proof supplies no finite-n error guarantee at n=100.
10. P(H=2)=C(4,2)C(6,1)/C(10,3)=3/10. E[H]=3·4/10=6/5, and Var(H)=3(2/5)(3/5)(7/9)=14/25. The independent-trial variance is 3(2/5)(3/5)=18/25, larger because it lacks the negative covariances from sampling without replacement.
11. The support is {1,2,3}. At most five unmarked items exist, so a six-item sample must contain at least one marked item. It cannot contain more than the population's three marked items.
12. Binomial(0,p) is identically zero; Geometric(1) is identically one under this convention; Poisson(0) is identically zero. Sampling all N items gives the fixed marked count K. At p=0, a finite first success never occurs, and all positive-integer masses in the proposed geometric formula are zero rather than summing to one; an infinite-wait outcome must be introduced if that case is to be modeled.

## Checkpoint

Derive a mass function from the mechanism rather than selecting a name from the data's appearance. Prove each stated normalization and moment identity, including the dependence correction for sampling without replacement. Explain the geometric convention and parameter boundaries. Keep exact identities, asymptotic limits, finite-n approximations, and empirical model checks separate.

[Previous lesson](055_variance_covariance_and_correlation.md) · [Next lesson](057_continuous_laws_densities_and_transformations.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever a count appears in a paper, a log or your own experiment and someone (possibly you) is about to attach a distribution's name to it.

1. **What exactly is counted?** Successes in a fixed number of trials (binomial), trials until the first success (geometric), events among very many small chances (Poisson), or marked items in a fixed-size uniform sample taken without replacement (hypergeometric)?
2. **Are the trials independent?** What mechanism would make one trial's result informative about another's? Shared documents, shared seeds, shared hardware and copied examples all create dependence.
3. **Is the success probability the same for every trial?** If it varies, the binomial formula for the probabilities is wrong even when the mean is right.
4. **With or without replacement, and how large is the sample relative to the population?** First ask whether all subsets of the declared size are equally likely. Under that uniform sampling rule, if the same item cannot be drawn twice and `n` is a noticeable fraction of `N ≥ 2`, the hypergeometric variance factor `(N − n)/(N − 1)` matters.
5. **Which convention and which parameters?** Trials or failures for the geometric; which of `N`, `K`, `n` a library expects and in what order.
6. **Do the data's mean and variance fit the family?** Binomial: variance `np(1 − p)`, smaller than the mean `np` by `np²` whenever `n ≥ 1` and `p > 0` (both are 0 when `n = 0` or `p = 0`). Poisson: variance equal to the mean. Geometric: variance `(1 − p)/p²`. Measured means and variances generally fluctuate around the model values (snippet 056-11 gives examples). Exact agreement can occur: two independent Bernoulli(1/2) draws give one zero and one one with probability `2 × (1/2)² = 1/2`. That sample has mean `1/2` and variance `[(0 − 1/2)² + (1 − 1/2)²]/2 = 1/4` using NumPy's default division by the sample size. Both equal the model values. Deterministic boundary models always agree. A mismatch much larger than the fluctuation expected for the model and sample size argues against the model; a match does not prove it.
7. **Is the statement exact, a limit, or an approximation at finite n?** Say which.
8. **What happens at the boundaries?** `p = 0`, `p = 1`, `n = 0`, `λ = 0`, `n = N`.

The five families side by side. In each row the mean and variance were derived above.

| family | the story | possible values | probability of the value `k` (or `t`) | mean | variance |
|---|---|---|---|---|---|
| Bernoulli(p) | one yes/no trial | 0, 1 | `p` for 1, `1 − p` for 0 | `p` | `p(1 − p)` |
| Binomial(n, p) | successes in `n` independent trials with the same `p` | 0, …, n | `C(n,k) pᵏ (1−p)^(n−k)` | `np` | `np(1 − p)` |
| Geometric(p), trials convention | trials up to and including the first success | 1, 2, 3, … | `p (1−p)^(t−1)` | `1/p` | `(1 − p)/p²` |
| Poisson(λ) | events among many small independent chances | 0, 1, 2, … | `exp(−λ) λᵏ/k!` | `λ` | `λ` |
| Hypergeometric(N, K, n) | marked items in a uniform sample of `n` from `N`, `K` marked, without replacement | `max(0, n−(N−K))`, …, `min(n, K)` | `C(K,k) C(N−K,n−k)/C(N,n)` | `nK/N` | `n (K/N)(1 − K/N)(N − n)/(N − 1)` for `N ≥ 2`; 0 for `N = 1` |

### Where this lives in real systems

Each pointer below was checked by opening the file.

- **Bernoulli: dropout.** [code/transformer.py](../../../code/transformer.py), line 34: `dropout: float = 0.1` (the probability of dropping a unit), and line 92: `self.dropout = nn.Dropout(dropout)`. The mean and variance of the masked activation are derived in [Math foundations 4, section 14](../../../tutorial/00_math_foundations_4_probability_statistics_information.md) and in [NN foundations 1](../../../tutorial/00_nn_foundations_1_from_neuron_to_deep_mlp.md) ("Derivation: dropout").
- **Bernoulli: binary labels.** [Classical ML foundations, section 9](../../../tutorial/00_classical_ml_foundations.md), "Logistic regression from Bernoulli likelihood".
- **Binomial: accuracy and its standard error.** [Chapter 42, section 42.1](../../../tutorial/42_evaluation.md): "the worst-case scale of binomial sampling uncertainty". [Math foundations 4, section 16](../../../tutorial/00_math_foundations_4_probability_statistics_information.md), "Binomial counts".
- **Geometric: a loop that waits for a first event.** [code/transformer.py](../../../code/transformer.py), `greedy_decode` (line 356): the loop marks a sequence finished at line 370, `done |= next_tok == eos_idx`.
- **Poisson: count targets.** [Classical ML foundations, section 10](../../../tutorial/00_classical_ml_foundations.md), "Generalized linear models", the worked example "For Poisson counts".
- **Hypergeometric: a split.** [Classical ML foundations, section 32](../../../tutorial/00_classical_ml_foundations.md): "The split contains 426 development and 143 test rows".

### A small investigation

**Question.** The limit theorem says Binomial(n, λ/n) approaches Poisson(λ) and gives no rate. How fast does the distance between them shrink as `n` grows, and does the bound `λ²/n` from Le Cam's theorem hold in practice?

**Prediction, written before running.** The total variation distance (half the sum over all `k` of the absolute differences of the two probabilities) will be roughly proportional to `1/n`: each doubling of `n` will halve it. Reason: the second and fourth factors of the factorisation differ from 1 by amounts of order `1/n`, and `(1 − λ/n)ⁿ` differs from `exp(−λ)` by an amount of order `1/n` as well (the table in snippet 056-13 showed gaps falling tenfold when `n` rose tenfold). The distance will be below `λ²/n` for every `n`.

**Method.** For `λ = 2` and `n = 10, 20, 40, …, 5120`, compute both sets of probabilities for `k = 0` to `60` (beyond 60 both are smaller than `10⁻⁵⁰`) and add half the absolute differences. No random numbers are involved: the computation is exact up to floating-point rounding.

**Criterion, decided before running.** The prediction is supported if the ratio of the distance at `n` to the distance at `2n` lies between 1.9 and 2.1 for every `n ≥ 80`, and if every distance is below `λ²/n`. It is refuted if the ratios settle near a different number (near 1.41 would mean a rate of `1/sqrt(n)`; near 4 would mean `1/n²`).

<!-- run:056-16 -->
```python
import math

lam = 2.0
top = 60
poisson = [math.exp(-lam) * lam**k / math.factorial(k) for k in range(top + 1)]

previous = None
print("     n   total variation distance   bound lam^2/n   distance x n   ratio to previous n")
for n in [10, 20, 40, 80, 160, 320, 640, 1280, 2560, 5120]:
    p = lam / n
    binomial = [math.comb(n, k) * p**k * (1 - p) ** (n - k) if k <= n else 0.0 for k in range(top + 1)]
    distance = 0.5 * sum(abs(b - q) for b, q in zip(binomial, poisson))
    ratio = "" if previous is None else f"{previous / distance:.3f}"
    print(f"{n:6d} {distance:26.8f} {lam**2 / n:15.6f} {distance * n:14.4f} {ratio:>21}")
    previous = distance
```
<!-- out:056-16 -->
```text
     n   total variation distance   bound lam^2/n   distance x n   ratio to previous n
    10                 0.05219887        0.400000         0.5220                      
    20                 0.02418207        0.200000         0.4836                 2.159
    40                 0.01166855        0.100000         0.4667                 2.072
    80                 0.00573475        0.050000         0.4588                 2.035
   160                 0.00284320        0.025000         0.4549                 2.017
   320                 0.00141564        0.012500         0.4530                 2.008
   640                 0.00070634        0.006250         0.4521                 2.004
  1280                 0.00035280        0.003125         0.4516                 2.002
  2560                 0.00017631        0.001563         0.4514                 2.001
  5120                 0.00008813        0.000781         0.4512                 2.001
```

**Result.** The last column (distance at the previous `n` divided by the distance at this `n`) is within 1.9 to 2.1 on every row from `n = 80` onward, and tends to 2. The column "distance × n" settles near a constant, about 0.45, which is the same statement: the distance is about `0.45/n`. Every distance is below the bound `λ²/n = 4/n`, by a factor of about 9. The criterion is met: the rate is `1/n`. In the code, `math.comb(n, k) * p**k * (1 - p) ** (n - k) if k <= n else 0.0` gives probability 0 to counts larger than `n`, which a binomial cannot produce, and `zip(binomial, poisson)` pairs the two lists entry by entry.

**What would have changed my mind.** Ratios near 1.41 would have shown that the error shrinks only like `1/sqrt(n)`, the rate of sampling noise, and the reasoning about the factors would have been wrong. A distance above `4/n` on any row would have contradicted the cited theorem, which would point to a bug in the computation. Truncating the sum too early is not such a bug: every term `|b − q|` is at least 0, so dropping terms can only make the computed distance smaller (at `n = 80`, keeping only `k = 0` to 3 gives 0.00458 instead of 0.00573). A bug that can push it above the bound is pairing the two lists out of step, for example comparing the binomial probability of `k` with the Poisson probability of `k + 1`; at `n = 80` that gives 0.206, against the bound 0.05.

**Why it matters.** A limit theorem tells you an approximation exists; a rate tells you whether it is good enough for your `n`. For `λ = 2`, the total error is about `0.45/n` once `n` is large: at `n = 100` about half a percent of probability is misplaced, and at `n = 10` (where the table shows 0.052) about five percent.

### Say it in one minute

"A Bernoulli variable records one yes-or-no trial as one or zero; its mean is p and its variance is p times one minus p, at most a quarter. Add n independent Bernoullis with the same p and you get a binomial count: the probability of k successes is n choose k, the number of arrangements, times p to the k times one minus p to the n minus k, the probability of one arrangement. Its mean is n p by linearity, and its variance is n p times one minus p because independent variances add. Accuracy on n independent test items is a binomial count over n, so its standard error is the square root of p times one minus p over n. Wait for the first success instead, and the number of trials is geometric: one minus p, to the t minus one, times p, with mean one over p, variance one minus p over p squared, and no memory of past failures. Let n grow and p shrink with n p fixed at lambda, and the binomial probabilities tend to the Poisson ones, e to the minus lambda times lambda to the k over k factorial, whose mean and variance both equal lambda. Choose uniformly among all size-n subsets of N items of which K are marked, and the count of marked items is hypergeometric: K choose k times N minus K choose n minus k, over N choose n; the mean is the same n K over N as with replacement, and for N greater than one its variance is the independent-draw variance times N minus n over N minus one. When both classes are present, different draw positions are negatively correlated. For N equal to one the count is constant. Before using any of these names I check the mechanism: independent or not, same p or not, with or without replacement, and whether the data's variance matches what the family predicts."

## More practice, fully worked

Work each problem on paper before reading its solution.

### Problem 1 (routine, by hand)

`S ~ Binomial(5, 1/2)`. Find `P(S = 2)`, `P(S ≥ 4)`, the mean and the variance.

**Solution.**

1. Every sequence of 5 trials has probability `(1/2)⁵ = 1/32`, whatever its number of successes, because `p = 1 − p = 1/2`.
2. `C(5, 2) = (5 × 4)/(2 × 1) = 10`. So `P(S = 2) = 10/32 = 5/16`.
3. `C(5, 4) = 5` and `C(5, 5) = 1`. So `P(S ≥ 4) = P(S = 4) + P(S = 5) = 5/32 + 1/32 = 6/32 = 3/16`. (Disjoint events: add.)
4. Mean: `np = 5 × 1/2 = 5/2`.
5. Variance: `np(1 − p) = 5 × 1/2 × 1/2 = 5/4`.
6. Check the total: `C(5,0) + ⋯ + C(5,5) = 1 + 5 + 10 + 10 + 5 + 1 = 32`, so the six probabilities add to `32/32 = 1`.

### Problem 2 (by hand, a wait)

Each attempt succeeds independently with probability `p = 1/5`. Let `T` be the number of attempts up to and including the first success. Find `P(T = 3)`, `P(T > 5)`, `E[T]`, `Var(T)` and `P(T > 8 | T > 3)`.

**Solution.**

1. `q = 1 − p = 4/5`.
2. `P(T = 3) = q² p = (16/25)(1/5) = 16/125`. (Two failures, then a success.)
3. `P(T > 5) = q⁵ = 4⁵/5⁵ = 1024/3125 ≈ 0.328`. (Five failures in a row.)
4. `E[T] = 1/p = 5`.
5. `Var(T) = (1 − p)/p² = (4/5)/(1/25) = (4/5) × 25 = 20`. Standard deviation `sqrt(20) ≈ 4.47`.
6. `P(T > 8 | T > 3) = q⁸/q³ = q⁵ = 1024/3125`. (Memorylessness: five more failures, the same as step 3.)

Almost a third of the time the wait exceeds the mean of 5 attempts.

### Problem 3 (find and repair the error)

A report says: "The model answered 360 of 400 test items correctly, an accuracy of 0.90. The standard error of the accuracy is `sqrt(0.9 × 0.1)/400 = 0.00075`. The number of correct answers has variance `np = 360`." Find every error and give the correct values.

**Solution.** There are two formula errors and a missing distinction between an estimate and a true model value. Assume independent test items with a common, unknown correctness probability p. The observed fraction `p_hat = 360/400 = 0.9` estimates p; it does not establish that p equals 0.9.

1. *The standard error.* Under those assumptions it is `sqrt(p(1 − p)/n)`: n belongs inside the square root. Substituting `p_hat` gives the **estimated** standard error `sqrt(0.09/400) = sqrt(0.000225) = 0.015`. Equivalently `sqrt(0.09)/sqrt(400) = 0.3/20 = 0.015`. The report divided by 400 instead of 20, making its estimate twenty times too small: 0.075 percentage points instead of the corrected estimate of 1.5 points.
2. *The variance of the count.* The formula is `np(1 − p)`. Its estimate is `400 × 0.9 × 0.1 = 36`, with estimated standard deviation `sqrt(36) = 6` correct answers. "Variance equals mean" is the Poisson property; for a binomial with positive mean it is a close approximation only when p is small. The estimate `p_hat = 0.9` does not suggest that regime.
3. *Estimate versus truth.* The true quantities still depend on p. For example, `p = 0.8` also assigns positive probability to 360 correct answers, but gives true standard error `sqrt(0.8 × 0.2/400) = 0.02` and true count variance `400 × 0.8 × 0.2 = 64`. One observed count does not identify p exactly.

Check the two corrected estimates against each other: the estimated standard deviation of the count divided by n is `6/400 = 0.015`, the estimated standard error of the accuracy.

How to catch the arithmetic error without redoing everything: with 400 items the standard error formula is `sqrt(p(1 − p))/20`. For p between 0.1 and 0.9 this lies between 0.015 and 0.025. The same range applies to the estimate when the substituted `p_hat` is in that interval. It does not prove that the unknown true p lies there.

### Problem 4 (explain aloud)

Without notes, explain to a colleague when the Poisson distribution is a reasonable model for a count and how you would check it on data. Speak for about one minute, then compare with the model answer.

**Model answer.** "The Poisson distribution is the limit of a binomial count when there are very many independent trials, each with a very small success probability, and the expected count stays at a fixed moderate value lambda. So it is reasonable when the thing I am counting has that structure: many separate opportunities, each unlikely, none influencing the others. Its probabilities are e to the minus lambda times lambda to the k over k factorial, and its mean and its variance are both lambda. That gives me the check: on data, I compute the mean and the variance of the counts. If the variance is close to the mean, the Poisson model is not ruled out. If the variance is much larger after allowing for sampling fluctuation, that argues against one common-mean Poisson model. Possible causes include dependence or different expected counts across observations; the mismatch does not identify which. I would also compare the observed share of zeros with e to the minus the mean. Passing these checks does not prove the model, and the limit theorem alone does not tell me the error at my actual n; for that there is a bound, lambda squared over n in total variation for equal probabilities, or I compute the binomial directly."

A counterexample to diagnosing dependence from this check: counts in separate windows can be independent, with half the windows having Poisson mean 1 and half mean 9. For a uniformly selected window, the pooled mean is `(1 + 9)/2 = 5`. Since a Poisson count has second moment `λ² + λ`, the pooled second moment is `[(1² + 1) + (9² + 9)]/2 = 46`. Its variance is `46 − 5² = 21`, above its mean despite independence across windows. The shared-parameter assumption failed.

Check your own version against four points: you named the mechanism (many, independent, individually unlikely); you stated mean equals variance; you gave a check that can fail; you separated "limit" from "accurate at this n".

### Problem 5 (coding)

Write one function per family that returns the probability of a given value, refusing invalid parameters. Use real numeric inputs (`int`, `float` or `Fraction`). Count parameters must have integer values; an integer-valued float such as `5.0` is allowed, but `2.5` is not. A noninteger requested outcome has mass zero. Validate parameters before the outcome so that an impossible outcome cannot hide an invalid model. The Poisson parameter must be finite and nonnegative. These teaching functions use floating-point arithmetic for Poisson masses and do not promise accuracy for arbitrarily large inputs. Then verify each by adding up its probabilities and computing its mean and variance from them, comparing with the derived formulas. For the two families with infinitely many values, add enough terms that the remainder is negligible and say how many you used.

**Solution.**

<!-- run:056-17 -->
```python
import math
from fractions import Fraction as F


def bernoulli(x, p):
    if not 0 <= p <= 1:
        raise ValueError("p must be between 0 and 1")
    return p if x == 1 else 1 - p if x == 0 else 0


def integer_value(value):
    # Return the exact integer value, or None when value is not an integer.
    try:
        whole = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return whole if value == whole else None


def binomial(k, n, p):
    n = integer_value(n)
    if n is None or n < 0 or not 0 <= p <= 1:
        raise ValueError("need integer n >= 0 and 0 <= p <= 1")
    k = integer_value(k)
    if k is None or not 0 <= k <= n:
        return 0
    return math.comb(n, k) * p**k * (1 - p) ** (n - k)


def geometric(t, p):
    if not 0 < p <= 1:
        raise ValueError("need 0 < p <= 1 (p = 0 gives no distribution)")
    t = integer_value(t)
    return p * (1 - p) ** (t - 1) if t is not None and t >= 1 else 0


def poisson(k, lam):
    if not math.isfinite(lam) or lam < 0:
        raise ValueError("need finite lambda >= 0")
    k = integer_value(k)
    if k is None or k < 0:
        return 0
    if lam == 0:
        return 1.0 if k == 0 else 0.0
    return math.exp(-lam + k * math.log(lam) - math.lgamma(k + 1))


def hypergeometric(k, N, K, n):
    N, K, n = integer_value(N), integer_value(K), integer_value(n)
    if (N is None or K is None or n is None
            or not (N >= 1 and 0 <= K <= N and 0 <= n <= N)):
        raise ValueError("need integers N >= 1, 0 <= K <= N and 0 <= n <= N")
    k = integer_value(k)
    if k is None or not max(0, n - (N - K)) <= k <= min(n, K):
        return 0
    return F(math.comb(K, k) * math.comb(N - K, n - k), math.comb(N, n))


def check(name, values, mass, mean_formula, variance_formula):
    masses = [mass(v) for v in values]
    total = sum(masses)
    mean = sum(v * m for v, m in zip(values, masses))
    variance = sum((v - mean) ** 2 * m for v, m in zip(values, masses))
    print(f"{name:28s} total {float(total):.10f}  mean {float(mean):.6f} (formula {float(mean_formula):.6f})"
          f"  variance {float(variance):.6f} (formula {float(variance_formula):.6f})")


p = F(2, 5)
check("Bernoulli(2/5)", [0, 1], lambda x: bernoulli(x, p), p, p * (1 - p))
check("Binomial(12, 2/5)", range(13), lambda k: binomial(k, 12, p), 12 * p, 12 * p * (1 - p))
check("Geometric(0.2), 200 terms", range(1, 201), lambda t: geometric(t, 0.2), 1 / 0.2, 0.8 / 0.2**2)
check("Poisson(3.5), 60 terms", range(60), lambda k: poisson(k, 3.5), 3.5, 3.5)
check("Hypergeometric(20, 8, 5)", range(6), lambda k: hypergeometric(k, 20, 8, 5), F(5 * 8, 20), 5 * F(8, 20) * F(12, 20) * F(15, 19))

print("noninteger outcomes:", bernoulli(0.5, 0.5), binomial(0.5, 5, 0.5),
      geometric(1.5, 0.5), poisson(0.5, 2), hypergeometric(0.5, 10, 4, 3))
print("integer-valued inputs:", binomial(2.0, 5.0, F(1, 2)),
      geometric(2.0, F(1, 2)), hypergeometric(2.0, 10.0, 4.0, 3.0))
print("boundary masses:", binomial(0, 0, F(1, 2)), geometric(1, 1),
      poisson(0, 0), poisson(1, 0), hypergeometric(1, 1, 1, 1),
      hypergeometric(0, 8, 3, 6))
print(f"Poisson(50), k=200: {poisson(200, 50.0):.12e}")
print(f"Poisson(1000), k=1000: {poisson(1000, 1000.0):.11f}")

attempts = [
    lambda: geometric(3, 0.0),
    lambda: binomial(2, 5, 1.2),
    lambda: hypergeometric(1, 5, 7, 2),
    lambda: hypergeometric(0, 0, 0, 0),
    lambda: binomial(7, 2.5, 0.5),
    lambda: hypergeometric(2, 1.5, 1, 1),
    lambda: hypergeometric(0, 10, 1.5, 2),
    lambda: hypergeometric(0, 10, 4, 2.5),
    lambda: poisson(0, float("inf")),
    lambda: poisson(0, float("nan")),
]
for attempt in attempts:
    try:
        attempt()
    except ValueError as error:
        print("refused:", error)
```
<!-- out:056-17 -->
```text
Bernoulli(2/5)               total 1.0000000000  mean 0.400000 (formula 0.400000)  variance 0.240000 (formula 0.240000)
Binomial(12, 2/5)            total 1.0000000000  mean 4.800000 (formula 4.800000)  variance 2.880000 (formula 2.880000)
Geometric(0.2), 200 terms    total 1.0000000000  mean 5.000000 (formula 5.000000)  variance 20.000000 (formula 20.000000)
Poisson(3.5), 60 terms       total 1.0000000000  mean 3.500000 (formula 3.500000)  variance 3.500000 (formula 3.500000)
Hypergeometric(20, 8, 5)     total 1.0000000000  mean 2.000000 (formula 2.000000)  variance 0.947368 (formula 0.947368)
noninteger outcomes: 0 0 0 0 0
integer-valued inputs: 5/16 1/4 3/10
boundary masses: 1 1 1.0 0.0 1 0
Poisson(50), k=200: 1.521907061063e-57
Poisson(1000), k=1000: 0.01261461135
refused: need 0 < p <= 1 (p = 0 gives no distribution)
refused: need integer n >= 0 and 0 <= p <= 1
refused: need integers N >= 1, 0 <= K <= N and 0 <= n <= N
refused: need integers N >= 1, 0 <= K <= N and 0 <= n <= N
refused: need integer n >= 0 and 0 <= p <= 1
refused: need integers N >= 1, 0 <= K <= N and 0 <= n <= N
refused: need integers N >= 1, 0 <= K <= N and 0 <= n <= N
refused: need integers N >= 1, 0 <= K <= N and 0 <= n <= N
refused: need finite lambda >= 0
refused: need finite lambda >= 0
```

Reading the solution. Each function checks its parameters first and raises `ValueError` with a message when they are outside the family's allowed range; the last ten lines of output show the refusals. The fourth, `hypergeometric(0, 0, 0, 0)`, is refused because the original text requires a population of `N ≥ 1` items; without the test `N >= 1` the function would return `1` for an empty population. `lambda x: bernoulli(x, p)` is a **lambda expression**: a function with no name, written in one line, whose parameter is `x` and whose result is `bernoulli(x, p)`. It turns the two-argument `bernoulli` into the one-argument function that `check` expects. The Python keyword `lambda` has nothing to do with the Poisson parameter `λ`; because `lambda` is reserved (`lambda = 2` is a `SyntaxError`), the code names that parameter `lam`. `lambda: geometric(3, 0.0)` has no parameter at all: it is a function that, when called, makes the call `geometric(3, 0.0)`. Storing these functions in a list and calling each with `attempt()` inside `try` lets each error be caught and printed in turn. The helper `integer_value` first tries `int(value)`, then checks that the result equals the input; conversion alone would silently truncate `1.5` to `1`. It returns `None` when conversion fails or the value is not an integer. The count parameters are checked before the outcome. `math.isfinite(lam)` rejects infinity and NaN before the Poisson formula runs. At `lam == 0`, a separate branch returns the deterministic zero-count law; for positive lambda, the logarithmic calculation from snippet 056-12 avoids the direct power overflow. Values outside the integer support return 0 and are not errors: asking for the probability of 7 successes in 5 trials is a legitimate question with the answer 0. So is asking for 1.5 trials until success. The added output lines check all five families on noninteger outcomes, normalize integer-valued inputs, exercise boundaries, and repeat both Poisson numerical examples. `check` takes the function as an argument (`mass`) so that one routine tests all five. The totals print as 1 to ten decimal places. For the geometric family 200 terms were used: the remainder is `0.8²⁰⁰`, about `4 × 10⁻²⁰`. For the Poisson family 60 terms were used: the terms beyond `k = 59` for `λ = 3.5` are smaller than `10⁻⁴⁰`. The Bernoulli, binomial and hypergeometric checks use exact fractions and involve no truncation. `p if x == 1 else 1 - p if x == 0 else 0` chains two conditional expressions: `p` when `x` is 1; otherwise `1 − p` when `x` is 0; otherwise 0.

### Problem 6 (connects to machine learning)

A dataset has `N = 1000` examples, `K = 50` of them from a rare class. A test set of `n = 100` examples is chosen uniformly at random without replacement. (a) By hand, find the mean and standard deviation of the number `H` of rare examples in the test set. (b) Compute `P(H = 0)`, `P(H ≤ 2)` and `P(H ≥ 9)`, and compare with the binomial model. (c) What does a stratified split change?

**Solution.**

(a)

1. `p = K/N = 50/1000 = 0.05`.
2. Mean: `np = 100 × 0.05 = 5`.
3. Binomial part of the variance: `np(1 − p) = 100 × 0.05 × 0.95 = 4.75`.
4. Finite-population factor: `(N − n)/(N − 1) = 900/999 ≈ 0.9009`.
5. Variance: `4.75 × 900/999 ≈ 4.279`. Standard deviation: `sqrt(4.279) ≈ 2.07`.

(b)

<!-- run:056-18 -->
```python
from math import comb

import numpy as np

N, K, n = 1000, 50, 100
hyper = [comb(K, k) * comb(N - K, n - k) / comb(N, n) for k in range(K + 1)]
binom = [comb(n, k) * 0.05**k * 0.95 ** (n - k) for k in range(n + 1)]
mean = sum(k * m for k, m in enumerate(hyper))
variance = sum((k - mean) ** 2 * m for k, m in enumerate(hyper))
print(f"hypergeometric: total {sum(hyper):.10f}, mean {mean:.4f}, variance {variance:.4f}, std {variance ** 0.5:.4f}")
print("                      without replacement   with replacement (binomial)")
print(f"P(H = 0)              {hyper[0]:19.4f} {binom[0]:29.4f}")
print(f"P(H <= 2)             {sum(hyper[:3]):19.4f} {sum(binom[:3]):29.4f}")
print(f"P(3 <= H <= 8)        {sum(hyper[3:9]):19.4f} {sum(binom[3:9]):29.4f}")
print(f"P(H >= 9)             {sum(hyper[9:]):19.4f} {sum(binom[9:]):29.4f}")

rng = np.random.default_rng(6)
labels = np.array([1] * K + [0] * (N - K))
counts = np.array([labels[rng.permutation(N)[:n]].sum() for _ in range(20000)])
print(f"20000 simulated random splits: mean {counts.mean():.4f}, variance {counts.var():.4f}, "
      f"share with H <= 2: {(counts <= 2).mean():.4f}, smallest {counts.min()}, largest {counts.max()}")
```
<!-- out:056-18 -->
```text
hypergeometric: total 1.0000000000, mean 5.0000, variance 4.2793, std 2.0686
                      without replacement   with replacement (binomial)
P(H = 0)                           0.0045                        0.0059
P(H <= 2)                          0.1056                        0.1183
P(3 <= H <= 8)                     0.8412                        0.8186
P(H >= 9)                          0.0531                        0.0631
20000 simulated random splits: mean 4.9916, variance 4.2336, share with H <= 2: 0.1049, smallest 0, largest 15
```

Reading the output. The exact mean and variance match part (a). About one random split in ten has two or fewer rare examples in the test set, and about one in twenty has nine or more: a per-class metric on the rare class would then be computed on anywhere from 0 to more than 10 items depending on the luck of the split. The binomial column is close to the hypergeometric one because the test set is only a tenth of the data (factor 0.9009); its tails are slightly heavier, as the larger variance predicts. In the code, the hypergeometric list runs over `k = 0` to `K = 50`, because no sample holds more marked items than exist, and the binomial list runs over `k = 0` to `n = 100`, because with replacement all 100 draws can hit the rare class (`P(S > 50)` is about `4 × 10⁻³⁹`, so the printed digits are the same either way). `comb(K, k) * comb(N - K, n - k) / comb(N, n)` divides two exact integers and gives a float; `enumerate(hyper)` pairs each probability with its position `k`; `rng.permutation(N)[:n]` shuffles the positions 0 to 999 and keeps the first 100, which is a uniform sample without replacement, and `labels[...]` looks up their class labels.

(c) A **stratified** split chooses the test examples separately within each class in proportion to the class sizes: here exactly `100 × 50/1000 = 5` rare examples and 95 others. `H` is then the constant 5, with variance 0. The split is still random (which 5 rare examples), and the randomness of the count has been removed. The price is nothing; the benefit is that a rare-class metric is always computed on the same number of items.

### Problem 7 (hard: the binomial variance by an index shift)

Derive `Var(S) = np(1 − p)` for `S ~ Binomial(n, p)` directly from the probabilities, without using independence of indicators, by computing `E[S(S − 1)]` with the same index shift that worked for the Poisson distribution. Check the result for `n = 4`, `p = 1/3`.

**Solution.** Write `q = 1 − p`. First the small cases, where the factorial `(n − 2)!` used below does not exist. For `n = 0` or `n = 1`, `S` takes only the values 0 and 1, and `S(S − 1)` is `0 × (−1) = 0` or `1 × 0 = 0`, so `E[S(S − 1)] = 0 = n(n − 1)p²`, the same formula as step 8 below; steps 9 and 10 then apply unchanged. From here on `n ≥ 2`.

1. `E[S(S − 1)] = Σ_(k=0)^n k(k − 1) C(n, k) pᵏ q^(n−k)`. (Definition of expectation.)
2. The terms `k = 0` and `k = 1` are zero, so the sum starts at `k = 2`.
3. For `k ≥ 2`: `k(k − 1) C(n, k) = k(k − 1) × n!/[k!(n − k)!] = n!/[(k − 2)!(n − k)!]`. (Cancel `k(k − 1)` against the first two factors of `k!`.)
4. `n! = n(n − 1) × (n − 2)!`, so `n!/[(k − 2)!(n − k)!] = n(n − 1) × (n − 2)!/[(k − 2)!(n − k)!] = n(n − 1) C(n − 2, k − 2)`. (Because `(n − 2) − (k − 2) = n − k`.)
5. `pᵏ = p² × p^(k−2)`. So `E[S(S − 1)] = n(n − 1)p² Σ_(k=2)^n C(n − 2, k − 2) p^(k−2) q^(n−k)`.
6. Rename `j = k − 2`: `j` runs from 0 to `n − 2`, and `n − k = (n − 2) − j`. The sum becomes `Σ_(j=0)^(n−2) C(n − 2, j) pʲ q^((n−2)−j)`.
7. That sum is the total of all Binomial(n − 2, p) probabilities, which is 1. (Binomial theorem.)
8. `E[S(S − 1)] = n(n − 1)p²`.
9. `E[S²] = E[S(S − 1)] + E[S] = n(n − 1)p² + np`. (`S² = S(S − 1) + S`; linearity.)
10. `Var(S) = n(n − 1)p² + np − (np)² = n²p² − np² + np − n²p² = np − np² = np(1 − p)`.

Check for `n = 4`, `p = 1/3`: `E[S(S − 1)] = 4 × 3 × 1/9 = 12/9 = 4/3`; `E[S²] = 4/3 + 4/3 = 8/3`, the value found from the table in the binomial part; `Var(S) = 8/3 − 16/9 = 8/9`.

The method is worth keeping: for a count whose probabilities contain a factorial or a binomial coefficient, compute `E[K(K − 1)]`, because `k(k − 1)` cancels cleanly, and recover `E[K²]` by adding `E[K]`. The same route gives the hypergeometric variance from `E[H(H − 1)] = n(n − 1)K(K − 1)/[N(N − 1)]` for `N ≥ 2` (for `N = 1` the sample size is 0 or 1, `H(H − 1) = 0`, and the formula's denominator is 0, so it is not used), which is the indicator calculation `n(n − 1) E[I₁I₂]` of the last part in different words.

## Notebook

The companion notebook is [pq056_bernoulli_binomial_geometric_poisson_and_hypergeometric.ipynb](../../../notebooks/prereq_steps/pq056_bernoulli_binomial_geometric_poisson_and_hypergeometric.ipynb). It follows this lesson in order. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the Bernoulli probability, the binomial `n` and `p`, the true accuracy and test-set sizes, the geometric `p`, the Poisson `λ`, the list of `n` in the Poisson limit, and the hypergeometric `N`, `K`, `n`. It draws this lesson's eight figures from your numbers, adds a plot that overlays the exact bars of any of the five families with a simulation whose seed and size you choose, and ends with five "Try it" exercises, each with a worked answer cell that runs. The source of truth is the paired file `pq056_bernoulli_binomial_geometric_poisson_and_hypergeometric.py` in the same folder.

## Sources

The original source list records pages opened on 2026-12-08. The second repair rechecked Python's `math` page and opened the two additional official sources listed below; the other entries retain their earlier access records.

**Primary sources**

1. NumPy Developers, "`numpy.random.Generator.binomial`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.binomial.html>, accessed 2026-12-08. States "Samples are drawn from a binomial distribution with specified parameters, n trials and p probability of success" and gives the probability mass function `P(N) = C(n,N) p^N (1−p)^(n−N)`. Used in snippets 056-04, 056-06 and 056-15.
2. NumPy Developers, "`numpy.random.Generator.geometric`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.geometric.html>, accessed 2026-12-08. States "The geometric distribution models the number of trials that must be run in order to achieve success. It is therefore supported on the positive integers, k = 1, 2, ..." and gives `f(k) = (1 − p)^(k−1) p`. Used for the convention in "Step by step: the geometric wait", snippet 056-08.
3. NumPy Developers, "`numpy.random.Generator.poisson`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.poisson.html>, accessed 2026-12-08. States "The Poisson distribution is the limit of the binomial distribution for large N", describes `lam` as the "Expected number of events occurring in a fixed-time interval", and gives `f(k; λ) = λ^k e^(−λ)/k!`. Used in snippet 056-11.
4. NumPy Developers, "`numpy.random.Generator.hypergeometric`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.hypergeometric.html>, accessed 2026-12-08. Describes the parameters `ngood`, `nbad` and `nsample`, and states "samples are drawn without replacement, whereas in the Binomial case samples are drawn with replacement (or the sample space is infinite)". Used in snippet 056-15.
5. NumPy Developers, "Random Generator", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/random/generator.html>, accessed 2026-12-08. States that `default_rng` will "Construct a new Generator with the default BitGenerator (PCG64)" and that the seed is "A seed to initialize the BitGenerator"; lists `choice` ("Generates a random sample from a given array") and `integers`. Used in every snippet that draws random numbers. That `choice` has the default `replace=True` was read from the function's own signature in the installed NumPy 2.5.4 (`choice(a, size=None, replace=True, p=None, axis=0, shuffle=True)`).
6. Python Software Foundation, "`math` — Mathematical functions", Python 3.13 documentation, <https://docs.python.org/3.13/library/math.html>, accessed 2026-12-08. States that `math.comb(n, k)` will "Return the number of ways to choose k items from n items without repetition and without order" and "evaluates to zero when k > n"; that `math.lgamma(x)` will "Return the natural logarithm of the absolute value of the Gamma function at x"; and that the module raises `OverflowError` for results that overflow. Used in snippets 056-03, 056-12, 056-14 and 056-17.
7. Python Software Foundation, "`itertools` — Functions creating iterators for efficient looping", Python 3.13 documentation, <https://docs.python.org/3.13/library/itertools.html>, accessed 2026-12-08. Describes `product` ("Cartesian product of the input iterables"), `combinations` ("Return r length subsequences of elements from the input iterable") and `permutations` ("Return successive r length permutations of elements from the iterable"). Used in snippets 056-03, 056-14 and 056-15.
8. Python Software Foundation, "`fractions` — Rational numbers", Python 3.13 documentation, <https://docs.python.org/3.13/library/fractions.html>, accessed 2026-12-08. States that `Fraction(numerator, denominator)` "returns a new Fraction instance with a value equal to numerator/denominator" with the denominator "in lowest terms". Used in every exact snippet.
9. Wikipedia, "Le Cam's theorem", <https://en.wikipedia.org/wiki/Le_Cam%27s_theorem>, accessed 2026-12-08. States, for independent Bernoulli variables with `Pr(X_i = 1) = p_i`, `λ_n = p_1 + ⋯ + p_n` and `S_n = X_1 + ⋯ + X_n`, the inequality `(1/2) Σ_k |Pr(S_n = k) − λ_n^k e^(−λ_n)/k!| < Σ_i p_i²`, and that "By setting p_i = λ_n/n, we see that this generalizes the usual Poisson limit theorem." Used for the finite-`n` bound `λ²/n` in "Step by step: from binomial to Poisson" and in the investigation. A reference page, not the original paper; see Unverified.
10. Nitish Srivastava, Geoffrey Hinton, Alex Krizhevsky, Ilya Sutskever and Ruslan Salakhutdinov, "Dropout: A Simple Way to Prevent Neural Networks from Overfitting", Journal of Machine Learning Research 15:1929-1958, 2014, <https://jmlr.org/papers/v15/srivastava14a.html>, accessed 2026-12-08. The abstract states "The key idea is to randomly drop units (along with their connections) from the neural network during training." Used for dropout as the machine-learning instance of a Bernoulli variable.
11. Wikipedia, "Gamma function", <https://en.wikipedia.org/wiki/Gamma_function>, accessed 2026-12-08 (the page that the Python `math.gamma` documentation links for the name). Its lead states that the Gamma function "satisfies Γ(n)=(n−1)! for every positive integer n." Used for the explanation of `math.lgamma(k + 1)` after snippet 056-12. A reference page; the snippet's output and the check `math.lgamma(6) = log(5!)` are consistent with it.

12. PyTorch Contributors, "Dropout", PyTorch 2.14 documentation, <https://docs.pytorch.org/docs/2.14/generated/torch.nn.Dropout.html>, accessed 2026-12-08. The page says "the outputs are scaled by a factor of" `1/(1-p)` during training, where its p is the drop probability. Used for the inverted-dropout example: this lesson's keep probability is `q = 1 − p`, so the scale is `1/q`.
13. Python Software Foundation, "Built-in Types", Python 3.13 documentation, <https://docs.python.org/3.13/library/stdtypes.html#numeric-types-int-float-complex>, accessed 2026-12-08. Conversion from float to int "truncates, discarding the fractional part"; the page also specifies `0 ** 0 = 1`. Used for the positive-power qualification and the equality check after integer conversion in snippet 056-17. The rechecked `math` page (source 6) describes a finite value as "neither an infinity nor a NaN"; this is the Poisson parameter check.

**Secondary sources to expand with**

- Wikipedia, "Geometric distribution", <https://en.wikipedia.org/wiki/Geometric_distribution>: states both conventions side by side ("the number X of Bernoulli trials needed to get one success" and "the number Y = X − 1 of failures before the first success"), with the mean and variance of each, and that "The geometric distribution is the only memoryless discrete probability distribution."
- Wikipedia, "Hypergeometric distribution", <https://en.wikipedia.org/wiki/Hypergeometric_distribution>: the same probability formula, mean `nK/N` and variance `n (K/N)((N−K)/N)((N−n)/(N−1))` as this lesson, with applications and the relation to the binomial.
- Charles M. Grinstead and J. Laurie Snell, *Introduction to Probability*, section 6.2 "Variance of Discrete Random Variables", <https://stats.libretexts.org/Bookshelves/Probability_Theory/Introductory_Probability_(Grinstead_and_Snell)/06%3A_Expected_Value_and_Variance/6.02%3A_Variance_of_Discrete_Random_Variables>: a free textbook; this section proves that variances of mutually independent variables add, the step that gives the binomial variance, with exercises on the families of this lesson.
- MIT OpenCourseWare, 18.05 "Introduction to Probability and Statistics" (Jeremy Orloff and Jennifer French Kamrin, Spring 2022), <https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/>: a full course whose description lists random variables and probability distributions, for further practice.

**Unverified**

- Le Cam's original paper was not opened; the inequality is cited from its Wikipedia page, and the investigation's exact computation is consistent with it for `λ = 2` and `n` from 10 to 5120.
- The class counts of the dataset behind the main tutorial's 426/143 split were not checked, so the lesson uses its own numbers (`N = 1000`, `K = 50`, `n = 100`) for the split example.

[Previous lesson](055_variance_covariance_and_correlation.md) · [Next lesson](057_continuous_laws_densities_and_transformations.md) · [Course map](../../COURSE_MAP.md)
