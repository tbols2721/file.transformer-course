# 058 Concentration and laws of large numbers

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each formula, how to think about it, the calculation by hand with no step skipped, the same thing in Python line by line, and a picture. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it.

## Prerequisites

Complete probability 051–057, exponential/logarithmic derivatives, Taylor's theorem, and the convexity lesson 048. We use independence, expectation, variance, event limits, and countable unions. The weak law below applies to discrete variables with finite variance; the exponential concentration and strong-law proof are for finite-valued bounded variables. General measure-theoretic expectation, continuous joint laws, and broader limit theorems remain later work.

## Learning goals

Derive Markov, Chebyshev, and finite-valued Hoeffding bounds, stating their different assumptions. Prove a weak law of large numbers and a bounded finite-valued strong law. Distinguish convergence in probability from almost-sure convergence, and interpret a finite-sample evaluation bound without ignoring model selection or data reuse.

## A random average is different from its realized value

Let X₁,…,X_n be observations modeled as random variables on a common probability space. The **sample average** is the random variable `bar_X_n=(X₁+⋯+X_n)/n`. After observation, its realized value is one number. Before observation, its variability is described by the joint model.

Variables are **identically distributed** when their individual laws agree. They are **independent and identically distributed**, abbreviated **iid**, when they are mutually independent as well. For an infinite sequence, independence means every finite subcollection is mutually independent. Neither repeated measurement nor use of the same file format establishes those assumptions.

For iid variables with mean μ and finite variance σ², lesson 055 gives

```text
E[bar_X_n]=μ,   Var(bar_X_n)=σ²/n.
```

The standard deviation is therefore σ/√n. It describes a distribution of possible averages, not the exact error in a particular record. To turn moment information into a probability statement about that error, we need an inequality.

### Step by step: the average before you look, and the average after

This part slows the section above down to four ideas: what the symbol `bar_X_n` names, what "iid" promises, where the two formulas `E[bar_X_n]=μ` and `Var(bar_X_n)=σ²/n` come from, and what the standard deviation `σ/√n` does and does not tell you.

The running example for this part is a test question that a model answers correctly with probability `p = 3/10`. Write `X_i = 1` when answer number `i` is right and `X_i = 0` when it is wrong. Lesson 056 called such a variable **Bernoulli** with parameter `p`. Its mean is `μ = p = 3/10` and its variance is `σ² = p(1 − p) = 21/100`.

**Say it aloud.** Read `bar_X_n = (X₁+⋯+X_n)/n` as "X bar sub n equals the sum of X one through X n, divided by n". By meaning: "the average of the first n observations". The bar over the letter is the usual sign for an average. Read `E[bar_X_n] = μ` as "the expectation of X bar n equals mu": if you could repeat the whole experiment of n observations many times, the averages would centre on `μ`. Read `Var(bar_X_n) = σ²/n` as "the variance of X bar n equals sigma squared over n". Read `σ/√n` as "sigma over root n". Say "iid" as three letters, "eye eye dee", and by meaning "independent, and all with the same law".

**How to think about it.** Ask these questions in order.

1. *What kind of object is `bar_X_n`?* Before the data arrive it is a random variable: a rule that turns the outcome of the experiment into a number. It has a law, a mean and a variance of its own. After the data arrive it is one number, such as `0.25`. The section's title is this distinction. The same symbol is used for both, so you must decide from the sentence which one is meant.
2. *What is fixed and what varies?* The model's `μ` and `σ²` are fixed numbers. The number of observations `n` is chosen by you. The observations, and so the average, vary from one repetition of the experiment to the next.
3. *What does "iid" promise?* Two separate things. "Identically distributed": every `X_i` has the same law, so the same `μ` and the same `σ²`. "Independent": learning the value of some of the observations does not change the probabilities of the others (lesson 052). Both are assumptions about how the data were produced. Neither can be read off the file format.
4. *What is the smallest example?* `n = 2`. The average of two answers can be `0`, `1/2` or `1`. The hand calculation below finds its whole law.
5. *What would break the formulas?* Dependence can change the variance formula. With common variance `σ²`, the general rule is `Var(bar_X_n) = σ²/n + (2/n²) Σ_{i<j} Cov(X_i, X_j)` (lesson 055). Zero covariance between distinct observations suffices for `σ²/n`; independence is sufficient, not necessary. The weak-law section shows copies as an extreme failure case. A different mean for different observations breaks the mean formula. An infinite variance (lesson 057, last section) removes the formula's content.
6. *What is it not saying?* `σ/√n` is not the error of your average. It is the typical size of the error over many repetitions. Your own record's error is one unknown number, which may be smaller or larger.

**By hand, every step.** First the two formulas, with a reason on every line. Then the smallest example, as a check.

The mean of the average:

1. `E[bar_X_n] = E[(X₁+⋯+X_n)/n]`. (Definition of the average.)
2. `= (1/n) E[X₁+⋯+X_n]`. (A constant factor comes out of an expectation; lesson 054.)
3. `= (1/n) (E[X₁]+⋯+E[X_n])`. (The expectation of a sum is the sum of the expectations; lesson 054. This step needs no independence.)
4. `= (1/n)(μ+⋯+μ)`, with `n` terms. (Identically distributed: every mean is `μ`.)
5. `= (1/n)(nμ) = μ`. (Add `n` equal terms; cancel `n`.)

The variance of the average:

1. `Var(bar_X_n) = Var((X₁+⋯+X_n)/n)`. (Definition.)
2. `= (1/n²) Var(X₁+⋯+X_n)`. (A constant factor `c` comes out of a variance as `c²`, because variance is an average of squares; lesson 055. Here `c = 1/n`.)
3. `= (1/n²)(Var(X₁)+⋯+Var(X_n))`. (For independent variables the variance of a sum is the sum of the variances; lesson 055. Independence makes every covariance zero; zero covariance between distinct variables also suffices for this step.)
4. `= (1/n²)(nσ²)`. (Identically distributed: every variance is `σ²`.)
5. `= σ²/n`. (Cancel one `n`.)

The standard deviation is the square root of the variance: `√(σ²/n) = σ/√n`.

Now the check with `n = 2` and `p = 3/10`. List every record of two answers with its probability (independent, so multiply):

| record | probability | average |
|---|---|---|
| wrong, wrong | `7/10 × 7/10 = 49/100` | `0` |
| wrong, right | `7/10 × 3/10 = 21/100` | `1/2` |
| right, wrong | `3/10 × 7/10 = 21/100` | `1/2` |
| right, right | `3/10 × 3/10 = 9/100` | `1` |

1. Law of the average: `P(0) = 49/100`, `P(1/2) = 21/100 + 21/100 = 42/100`, `P(1) = 9/100`. Sum: `49 + 42 + 9 = 100` hundredths. (Add the records that give the same average.)
2. Mean: `0 × 49/100 + (1/2) × 42/100 + 1 × 9/100 = 21/100 + 9/100 = 30/100 = 3/10`. (Value times probability, added.) The formula said `μ = 3/10`. Agreed.
3. Mean of the square: `0² × 49/100 + (1/2)² × 42/100 + 1² × 9/100 = (1/4)(42/100) + 9/100 = 10.5/100 + 9/100 = 19.5/100 = 39/200`.
4. Variance: mean of the square minus the square of the mean, `39/200 − (3/10)² = 39/200 − 9/100 = 39/200 − 18/200 = 21/200`. (Lesson 055.)
5. The formula said `σ²/n = (21/100)/2 = 21/200`. Agreed.

**In Python, line by line.** The first program computes the exact law of the average for `n = 1, 2, 4` and then draws three records of four answers. It uses `Fraction` for exact arithmetic and `comb(n, k)`, the number of ways to choose which `k` of the `n` answers are right (lesson 019).

<!-- run:058-01 -->
```python
import random
from fractions import Fraction
from math import comb

p = Fraction(3, 10)
for n in [1, 2, 4]:
    print("n =", n)
    mean = Fraction(0)
    second = Fraction(0)
    for successes in range(n + 1):
        value = Fraction(successes, n)
        probability = comb(n, successes) * p ** successes * (1 - p) ** (n - successes)
        mean = mean + value * probability
        second = second + value ** 2 * probability
        print("   average", value, " probability", probability)
    variance = second - mean ** 2
    print("   E[average] =", mean, "  Var(average) =", variance, "  p(1-p)/n =", p * (1 - p) / n)

random.seed(58)
for record in range(3):
    sample = [1 if random.random() < 0.3 else 0 for _ in range(4)]
    print("observed record", sample, " realised average", Fraction(sum(sample), 4))
```
<!-- out:058-01 -->
```text
n = 1
   average 0  probability 7/10
   average 1  probability 3/10
   E[average] = 3/10   Var(average) = 21/100   p(1-p)/n = 21/100
n = 2
   average 0  probability 49/100
   average 1/2  probability 21/50
   average 1  probability 9/100
   E[average] = 3/10   Var(average) = 21/200   p(1-p)/n = 21/200
n = 4
   average 0  probability 2401/10000
   average 1/4  probability 1029/2500
   average 1/2  probability 1323/5000
   average 3/4  probability 189/2500
   average 1  probability 81/10000
   E[average] = 3/10   Var(average) = 21/400   p(1-p)/n = 21/400
observed record [0, 1, 0, 0]  realised average 1/4
observed record [1, 0, 0, 1]  realised average 1/2
observed record [0, 0, 0, 0]  realised average 0
```

Line by line:

- `p = Fraction(3, 10)` stores the success probability exactly.
- `for n in [1, 2, 4]:` repeats the block for three sample sizes.
- `for successes in range(n + 1):` goes through every possible number of right answers, from `0` to `n`.
- `value = Fraction(successes, n)` is the average when that many answers are right.
- `probability = comb(n, successes) * p ** successes * (1 - p) ** (n - successes)` is the binomial probability from lesson 056: the number of records with that many right answers, times the probability of one such record.
- `mean = mean + value * probability` and the line after it accumulate the mean and the mean of the square.
- `variance = second - mean ** 2` is the variance. The `print` shows it beside `p * (1 - p) / n`.
- `random.seed(58)` fixes the random numbers so that your run prints the same three records. `random.random() < 0.3` is `True` with probability `0.3`.

Read the output. For `n = 2` the three probabilities are `49/100`, `21/50` (which is `42/100`) and `9/100`, as in the hand table. The mean is `3/10` for every `n`. The variance is `21/100`, then `21/200`, then `21/400`: halved each time `n` doubles. The last three lines are realised values: `1/4`, `1/2` and `0`. None of them equals `3/10`. With four answers the average cannot equal `3/10` at all, since its only possible values are `0, 1/4, 1/2, 3/4, 1`.

The second program does the same thing by simulation for larger `n`, where listing every record is impossible. It uses NumPy, the array library taught in lessons 061 onward. The three facts needed here: `rng.random((rows, columns))` makes a table of random numbers between 0 and 1; comparing a table with `< p` gives a table of `True`/`False`; `.mean(axis=1)` averages along each row.

<!-- run:058-02 -->
```python
import numpy as np

rng = np.random.default_rng(58)
p = 0.3
sigma = (p * (1 - p)) ** 0.5
print("sigma of one observation:", round(sigma, 4))
for n in [4, 16, 64, 256, 1024]:
    records = rng.random((20_000, n)) < p
    averages = records.mean(axis=1)
    print(f"n = {n:>4}  mean of the averages {averages.mean():.4f}  sd of the averages {averages.std():.4f}  sigma / sqrt(n) {sigma / n ** 0.5:.4f}")
```
<!-- out:058-02 -->
```text
sigma of one observation: 0.4583
n =    4  mean of the averages 0.3023  sd of the averages 0.2302  sigma / sqrt(n) 0.2291
n =   16  mean of the averages 0.2987  sd of the averages 0.1148  sigma / sqrt(n) 0.1146
n =   64  mean of the averages 0.3003  sd of the averages 0.0567  sigma / sqrt(n) 0.0573
n =  256  mean of the averages 0.3001  sd of the averages 0.0287  sigma / sqrt(n) 0.0286
n = 1024  mean of the averages 0.3000  sd of the averages 0.0143  sigma / sqrt(n) 0.0143
```

- `rng = np.random.default_rng(58)` makes a random number generator with seed 58.
- `records = rng.random((20_000, n)) < p` makes 20,000 records, each with `n` answers.
- `averages = records.mean(axis=1)` is one average per record: 20,000 realised values of `bar_X_n`.
- `averages.mean()` and `averages.std()` are the mean and the standard deviation of those 20,000 averages.

The middle column stays near `0.3`. The standard deviation of the averages matches `σ/√n` to about three decimals at every `n`: `0.2302` against `0.2291`, down to `0.0143` against `0.0143`. Each time `n` is multiplied by 4 the standard deviation halves.

**Picture.** Four panels, for `n = 1, 4, 16, 64`. In each, the horizontal axis is a possible value of the average and the height of a bar is its probability. Look first at the dashed vertical line at `0.3`: it does not move. Then look at the bars: with `n = 1` there are two, far from the line; by `n = 64` they crowd around it. The double-headed arrow spans one standard deviation each side of the mean, and the box gives its size. For `n = 1` its left end is at `0.3 − 0.458 = −0.158`, a value the average can never take: a standard deviation is a length that measures spread, not a range of possible values. The vertical scales differ between panels because more bars share the same total probability of one. Conclude: collecting more observations does not move the centre of the law of the average; it narrows the law.

![Four bar charts of the law of the average of n Bernoulli observations with success probability 0.3, for n equal to 1, 4, 16 and 64; the bars crowd around 0.3 and the standard deviation shrinks from 0.458 to 0.057](../../figures/058_sampling_distribution.png)

**Common mistake.** Reading `σ/√n` as "my average is within `σ/√n` of the truth". The run above shows why this is wrong: with `n = 4` the standard deviation is `0.229`, and one of the three records gave the average `0`, which is `0.3` away. The standard deviation describes the spread of all the averages you could have obtained. The repair is to say "the standard deviation of the average is …" or "the typical error is …", and to keep statements about one record for the inequalities that follow, which bound how probable a large error is.

**Why a researcher cares.** Every number in a results table is a realised value of a random average: an accuracy is the average of right/wrong marks over test questions, and a reported loss is an average over examples. Two runs of the same code with different seeds give different numbers for this reason alone. The main tutorial's [Math 4B, unit 4B.6](../../../tutorial/00_math_foundations_4b_statistics_for_experiments.md#u-standard-error) calls `σ/√n`, with `σ` replaced by the measured standard deviation `s`, the **standard error** of the mean, and insists on saying which quantity a "plus or minus" refers to. This lesson supplies what that unit uses: where the `√n` comes from, and which assumption (independence) it depends on.

## Markov bounds a nonnegative variable by its mean

Let Z≥0 have finite expectation, and let a>0. On the event {Z≥a}, the variable contributes at least a per unit probability. Thus the pointwise inequality Z≥a·1_{Z≥a}, followed by monotonicity of expectation, gives

```text
P(Z≥a) ≤ E[Z]/a.
```

This is **Markov's inequality**. In a countable model it follows directly by retaining only the terms at least a in the nonnegative expectation sum. The result needs nonnegativity; a signed variable can have a small mean due to cancellation while frequently having large positive values.

For example, a nonnegative work count with mean two satisfies P(Z≥10)≤1/5. This is an upper bound, not a claim that the actual probability equals 1/5. Always combine a bound with the universal upper bound one if the expression exceeds one. The inequality uses only the mean, so models sharing that mean can have different tail probabilities.

### Step by step: Markov's inequality, derived one line at a time

This part derives Markov's inequality slowly, shows in a table why the pointwise inequality holds, and then shows the two things the section warns about: the bound is not the probability, and it fails for a variable that can be negative.

**Say it aloud.** Read `P(Z≥a) ≤ E[Z]/a` as "the probability that Z is at least a is at most the expectation of Z divided by a". By meaning: "a nonnegative quantity cannot be large very often without having a large mean". Read `1_{Z≥a}` as "the indicator of the event Z at least a". An **indicator** is a variable that equals 1 when the event happens and 0 when it does not (lessons 053 and 054). Read `Z ≥ a·1_{Z≥a}` as "Z is at least a times the indicator". "Pointwise" means: for every single outcome, not only on average. The section's last sentence speaks of **tail probabilities**: probabilities of events far from the centre of the law, such as `P(Z ≥ 10)` here. Two laws with the same mean can put very different probability in such a tail, and Markov's bound must hold for all of them.

**How to think about it.**

1. *What is given and what is wanted?* Given: `Z` is never negative, and its mean `E[Z]` is known. Wanted: a ceiling on the probability of the event `{Z ≥ a}`, without knowing the law of `Z`.
2. *What kind of object is each side?* The left side is a probability, a number between 0 and 1. The right side is a ratio of two numbers with the same units as `Z`, so it has no unit. It can be larger than 1, and then it says nothing.
3. *What is the idea of the proof?* Replace `Z` by something smaller that is easier to average. Whenever `Z` is at least `a`, lower it to exactly `a`. Whenever `Z` is below `a`, lower it to `0`. The lowered variable is `a·1_{Z≥a}`. Lowering every value cannot raise the mean.
4. *Where is nonnegativity used?* In the second case: lowering `Z` to `0` is a lowering only if `Z` was at least `0`.
5. *What is the smallest example?* A variable with a few values, treated in a table below.
6. *What is it not saying?* It gives no lower limit on the probability. The probability may be far below the bound, or zero.

**By hand, every step.** The proof, for a variable with finitely or countably many values.

1. Fix `a > 0`. For each outcome, compare `Z` with `a·1_{Z≥a}`. If `Z ≥ a`, the indicator is 1 and the comparison reads `Z ≥ a`, which is true in this case. If `Z < a`, the indicator is 0 and the comparison reads `Z ≥ 0`, which is true because `Z` is nonnegative. So `Z ≥ a·1_{Z≥a}` for every outcome. (Two cases.)
2. `E[Z] ≥ E[a·1_{Z≥a}]`. (Monotonicity of expectation, lesson 054: if one variable is at least another for every outcome, its expectation is at least the other's.)
3. `E[a·1_{Z≥a}] = a·E[1_{Z≥a}]`. (Constant factor.)
4. `E[1_{Z≥a}] = 1 × P(Z≥a) + 0 × P(Z<a) = P(Z≥a)`. (The indicator takes the value 1 with probability `P(Z≥a)` and the value 0 otherwise.)
5. So `E[Z] ≥ a·P(Z≥a)`. (Steps 2 to 4.)
6. Divide both sides by `a`. Because `a > 0`, the direction of the inequality is kept (lesson 007): `P(Z≥a) ≤ E[Z]/a`.

Now a table. Let `Z` be the number of retries a job needs, with law `P(Z=0) = 1/4`, `P(Z=1) = 3/10`, `P(Z=2) = 7/20`, `P(Z=10) = 1/10`. The probabilities are `5/20 + 6/20 + 7/20 + 2/20 = 20/20 = 1`. The mean is `0 × 1/4 + 1 × 3/10 + 2 × 7/20 + 10 × 1/10 = 0 + 3/10 + 7/10 + 1 = 2`. This is "a nonnegative work count with mean two", the section's example. Take `a = 10`.

| value `z` | `P(Z=z)` | `a·1_{z≥a}` | is `z ≥ a·1_{z≥a}`? |
|---|---|---|---|
| 0 | 1/4 | 0 | yes, `0 ≥ 0` |
| 1 | 3/10 | 0 | yes, `1 ≥ 0` |
| 2 | 7/20 | 0 | yes, `2 ≥ 0` |
| 10 | 1/10 | 10 | yes, `10 ≥ 10` |

The mean of the third column is `10 × 1/10 = 1`, which is `a·P(Z≥10)`. The mean of the first column is `2`. So `2 ≥ 10·P(Z≥10)`, that is `P(Z≥10) ≤ 2/10 = 1/5`. The exact value, read from the law, is `1/10`. The bound `1/5` is true and is twice the truth.

Check by a different route, the one the section mentions ("retaining only the terms at least a"): `E[Z] = Σ z·P(Z=z)`. Throw away the terms with `z < 10`; they are not negative, so the sum cannot grow: `2 ≥ 10 × 1/10`. In the kept term replace `z` by the smaller number `a = 10`: nothing changes here because `z` is exactly 10. Same conclusion.

**In Python, line by line.**

<!-- run:058-03 -->
```python
from fractions import Fraction

values = [0, 1, 2, 10]
probs = [Fraction(1, 4), Fraction(3, 10), Fraction(7, 20), Fraction(1, 10)]
mean = sum(z * q for z, q in zip(values, probs))
print("total probability:", sum(probs), "  E[Z] =", mean)

a = 10
print("z   P(Z=z)   a*indicator(z >= a)   is z >= a*indicator?")
for z, q in zip(values, probs):
    floor_value = a if z >= a else 0
    print(f"{z:<3} {str(q):<8} {floor_value:<21} {z >= floor_value}")
print("E[a*indicator] = a * P(Z >= a) =", a * sum(q for z, q in zip(values, probs) if z >= a))

for a in [1, 2, 4, 10, 20]:
    exact = sum(q for z, q in zip(values, probs) if z >= a)
    bound = min(Fraction(1), mean / a)
    print(f"a = {a:<3} exact P(Z >= a) = {str(exact):<6} Markov bound = {str(mean / a):<5} capped at one: {bound}")

extreme = {0: Fraction(4, 5), 10: Fraction(1, 5)}
print("extreme law: mean", sum(z * q for z, q in extreme.items()), " P(Z >= 10) =", extreme[10], " bound", Fraction(2, 10))

signed = {-18: Fraction(1, 2), 22: Fraction(1, 2)}
signed_mean = sum(z * q for z, q in signed.items())
print("signed law: mean", signed_mean, " P(Z >= 10) =", signed[22], " mean/10 =", signed_mean / 10)
```
<!-- out:058-03 -->
```text
total probability: 1   E[Z] = 2
z   P(Z=z)   a*indicator(z >= a)   is z >= a*indicator?
0   1/4      0                     True
1   3/10     0                     True
2   7/20     0                     True
10  1/10     10                    True
E[a*indicator] = a * P(Z >= a) = 1
a = 1   exact P(Z >= a) = 3/4    Markov bound = 2     capped at one: 1
a = 2   exact P(Z >= a) = 9/20   Markov bound = 1     capped at one: 1
a = 4   exact P(Z >= a) = 1/10   Markov bound = 1/2   capped at one: 1/2
a = 10  exact P(Z >= a) = 1/10   Markov bound = 1/5   capped at one: 1/5
a = 20  exact P(Z >= a) = 0      Markov bound = 1/10  capped at one: 1/10
extreme law: mean 2  P(Z >= 10) = 1/5  bound 1/5
signed law: mean 2  P(Z >= 10) = 1/2  mean/10 = 1/5
```

- `values` and `probs` hold the law. `zip(values, probs)` pairs each value with its probability.
- `mean = sum(z * q for z, q in zip(values, probs))` is the expectation: value times probability, added.
- Inside the first loop, `floor_value = a if z >= a else 0` is `a·1_{z≥a}` for that value, and `z >= floor_value` is the pointwise comparison. It prints `True` on every row.
- The second loop tries five thresholds. `exact` adds the probabilities of the values at least `a`. `mean / a` is Markov's bound, and `min(Fraction(1), mean / a)` caps it at one.
- `extreme` is a second law with the same mean 2: `0` with probability `4/5` and `10` with probability `1/5`.
- `signed` is a law that takes the negative value `−18`.

Read the output. At `a = 1` and `a = 2` the raw bound is `2` and `1`: it says nothing, and the cap makes that visible. At `a = 4` the bound is `1/2` and the truth is `1/10`. At `a = 20` the bound is `1/10` and the truth is `0`. The "extreme law" line shows a law with mean 2 for which `P(Z ≥ 10)` equals the bound `1/5` exactly: so the bound cannot be improved using the mean alone. This is what the section means by "models sharing that mean can have different tail probabilities": `1/10` for one law, `1/5` for another, both with mean 2. The last line is the signed variable: its mean is also 2, `mean/10` is `1/5`, and yet `P(Z ≥ 10) = 1/2`. The inequality is false for it, because step 1 of the proof fails at the value `−18`: `−18 ≥ 0` is not true.

**Picture.** Left panel: the horizontal axis is a possible value `z`. The solid line is `z` itself. The dashed step is `a·1_{z≥a}` with `a = 10`: zero up to 10, then 10. The dotted region between them is the gap, and it is never negative; that is step 1 of the proof. The circles sit at the four values of the example law, with larger circles for larger probabilities. Right panel: the horizontal axis is the threshold `a`. The solid staircase is the exact `P(Z ≥ a)` for the example law; the dashed curve is the capped Markov bound `min(1, 2/a)`. The curve is on or above the staircase everywhere, touches nowhere here, and is flat at 1 for `a ≤ 2`. Conclude: the bound is a ceiling that holds for every nonnegative law with that mean, which is why it is far above any particular one.

![Left: the line z and the step function a times the indicator of z at least a, with the gap between them shaded. Right: the exact tail probability as a staircase below the Markov bound two over a, capped at one](../../figures/058_markov.png)

**Common mistake.** Two, both named in the section. First, reporting the bound as the probability: "the chance of ten or more retries is 20 percent". The run shows the truth for this law is 10 percent, and it could be anything from 0 to 20 percent. Say "at most 20 percent". Second, applying the inequality to a quantity that can be negative, such as a change in a score or a centred error `X − μ`. Notice it by asking, before using Markov, "can this variable be negative?". The repair is to apply Markov to a nonnegative function of the variable, such as its absolute value, its square or an exponential. Chebyshev's inequality (next section) and Hoeffding's inequality (later in this lesson) do exactly this.

**Why a researcher cares.** Markov's inequality is the cheapest guarantee available when all you have is an average. If the mean latency of a service is 2 seconds, at most one request in five takes 10 seconds or more, whatever the distribution. If a per-example loss that is never negative (a cross-entropy over discrete labels, a squared error) has mean `0.1`, at most 10 percent of examples have loss `1` or more. The word "never negative" is the hypothesis: a negative log-density of continuous data can be below zero (lesson 057 showed a log-density of `1.3836`, so its negative is `−1.3836`), and then this sentence has no basis. It is also the engine inside the two stronger results of this lesson: Chebyshev is Markov applied to a square, and Hoeffding is Markov applied to an exponential.

## Chebyshev bounds deviations using variance

For a variable X with mean μ and finite variance σ², apply Markov to the nonnegative variable (X−μ)² with threshold ε², where ε>0:

```text
P(|X−μ|≥ε) ≤ σ²/ε².
```

This is **Chebyshev's inequality**. It does not require a normal distribution or bounded support. It does require the stated finite second moment. A finite record cannot by itself establish that the population variance is finite.

For the iid average,

```text
P(|bar_X_n−μ|≥ε) ≤ σ²/(n ε²).
```

Consequently, to make this upper bound at most δ>0, it suffices to choose integer n≥σ²/(δ ε²), using a valid known variance or variance upper bound. Replacing σ² by a noisy sample variance does not preserve this exact guarantee automatically. Estimating the variance inside an uncertainty procedure requires an additional argument.

### Step by step: Chebyshev's inequality and the first sample-size formula

This part derives Chebyshev's inequality from Markov's with every step written, applies it to an average, and solves for the sample size `n`.

**Say it aloud.** Read `P(|X−μ|≥ε) ≤ σ²/ε²` as "the probability that X is at least epsilon away from its mean is at most sigma squared over epsilon squared". The bars `| |` are the absolute value: `|X − μ|` is the distance from `X` to `μ`, with the sign dropped. `ε` is the Greek letter epsilon; here it is a tolerance you choose, the size of error you care about. `δ` is the Greek letter delta; here it is the failure probability you are willing to accept. Read `n ≥ σ²/(δ ε²)` as "n at least sigma squared over delta epsilon squared".

**How to think about it.**

1. *What is given and what is wanted?* Given: the mean `μ` and the variance `σ²`, nothing else about the law. Wanted: a ceiling on the probability of an error of size `ε` or more, in either direction.
2. *Why can Markov not be used on `X − μ` directly?* Because `X − μ` can be negative. Its square cannot.
3. *How do the two events relate?* `|X − μ| ≥ ε` and `(X − μ)² ≥ ε²` are the same event, because squaring keeps the order of nonnegative numbers.
4. *What are the units?* `σ²` and `ε²` are both in squared units of `X`, so the ratio has no unit, as a probability must.
5. *What is the smallest example?* One roll of a fair die.
6. *What is it not saying?* It does not say the errors follow a bell curve. It does not need the values to be bounded: in the section's words it needs no **bounded support**, meaning the values need not be confined to a finite interval (the support of a law is the set of values it can take, lesson 053 and, for densities, lesson 057). It does need the variance to be a finite number that you know, or a ceiling on it that you know. The section calls this a finite **second moment**: the second moment is `E[X²]`, and a finite `E[X²]` is the same as a finite mean together with a finite variance, since `Var(X) = E[X²] − (E[X])²` (lesson 055).

**By hand, every step.** The derivation.

1. Let `W = (X − μ)²`. Then `W ≥ 0` for every outcome. (A square is never negative.)
2. `E[W] = E[(X − μ)²] = σ²`. (Definition of variance, lesson 055.)
3. For `ε > 0`: the event `{|X − μ| ≥ ε}` is the same as the event `{W ≥ ε²}`. (If two nonnegative numbers satisfy `u ≥ v` then `u² ≥ v²`, and the other way round.)
4. `P(W ≥ ε²) ≤ E[W]/ε²`. (Markov's inequality with `Z = W` and `a = ε²`.)
5. So `P(|X − μ| ≥ ε) ≤ σ²/ε²`. (Steps 2, 3, 4.)

For the average of `n` iid observations, replace `X` by `bar_X_n`. Its mean is `μ` and its variance is `σ²/n` (first section). Step 5 becomes `P(|bar_X_n − μ| ≥ ε) ≤ (σ²/n)/ε² = σ²/(nε²)`.

Solving for `n`. You want the bound to be at most `δ`:

1. `σ²/(nε²) ≤ δ`. (The requirement.)
2. Multiply both sides by `n`, which is positive: `σ²/ε² ≤ δn`.
3. Divide both sides by `δ`, which is positive: `σ²/(δε²) ≤ n`.

The smallest positive integer sample size supplied by this rule is `max(1, ceil(σ²/(δε²)))`. Here `ceil` means round up. If `σ² = 0`, the raw expression is zero, but an average requires at least one observation. Chebyshev then bounds every positive-sized deviation by zero: one observation already equals its mean almost surely.

Now numbers. One roll `X` of a fair die has `μ = 7/2` and `σ² = 35/12` (the run below recomputes both from the six faces). Take `ε = 2`.

1. Which faces are at distance at least 2 from `7/2`? The distances are `5/2, 3/2, 1/2, 1/2, 3/2, 5/2` for faces 1 to 6. Only faces 1 and 6 qualify. Exact probability: `2/6 = 1/3`.
2. Chebyshev: `σ²/ε² = (35/12)/4 = 35/48`, about `0.729`.
3. Compare: `1/3 ≤ 35/48`, since `16/48 ≤ 35/48`. The bound holds and is more than twice the truth.

Exercise 3, in the same steps: variance at most 4, `ε = 1/2`, `δ = 1/20`. `σ²/(δε²) = 4/((1/20)(1/4)) = 4/(1/80) = 320`. So `n = 320` suffices.

**In Python, line by line.**

<!-- run:058-04 -->
```python
from fractions import Fraction

faces = [1, 2, 3, 4, 5, 6]
q = Fraction(1, 6)
mu = sum(x * q for x in faces)
var = sum((x - mu) ** 2 * q for x in faces)
print("mean", mu, " variance", var)

print("x   (x - mu)^2")
for x in faces:
    print(f"{x}   {(x - mu) ** 2}")
print("E[(X - mu)^2] =", var, " (a nonnegative variable with this mean)")

for eps in [Fraction(1), Fraction(2), Fraction(5, 2), Fraction(3)]:
    exact = sum(q for x in faces if abs(x - mu) >= eps)
    bound = var / eps ** 2
    print(f"eps = {str(eps):<4} exact P(|X - mu| >= eps) = {str(exact):<4} Chebyshev = {str(bound):<7} capped: {min(Fraction(1), bound)}")

three = {-2: Fraction(1, 8), 0: Fraction(3, 4), 2: Fraction(1, 8)}
m3 = sum(x * w for x, w in three.items())
v3 = sum((x - m3) ** 2 * w for x, w in three.items())
print("three-point law: mean", m3, " variance", v3, " P(|X| >= 2) =", three[-2] + three[2], " bound", v3 / 4)
```
<!-- out:058-04 -->
```text
mean 7/2  variance 35/12
x   (x - mu)^2
1   25/4
2   9/4
3   1/4
4   1/4
5   9/4
6   25/4
E[(X - mu)^2] = 35/12  (a nonnegative variable with this mean)
eps = 1    exact P(|X - mu| >= eps) = 2/3  Chebyshev = 35/12   capped: 1
eps = 2    exact P(|X - mu| >= eps) = 1/3  Chebyshev = 35/48   capped: 35/48
eps = 5/2  exact P(|X - mu| >= eps) = 1/3  Chebyshev = 7/15    capped: 7/15
eps = 3    exact P(|X - mu| >= eps) = 0    Chebyshev = 35/108  capped: 35/108
three-point law: mean 0  variance 1  P(|X| >= 2) = 1/4  bound 1/4
```

- `mu` and `var` are computed from the six faces with exact fractions; the output confirms `7/2` and `35/12`.
- The first loop prints `(x − mu)²` for each face: the nonnegative variable `W`. Its mean is the variance.
- The second loop tries four tolerances. `exact` adds `1/6` for every face whose distance from the mean is at least `eps`; `bound` is `var / eps ** 2`.
- `three` is a law built to make the bound exact: `−2` and `2` with probability `1/8` each, `0` with probability `3/4`.

At `ε = 1` the bound is `35/12`, above one, and says nothing. At `ε = 2` it is `35/48` against the exact `1/3`. At `ε = 3` the exact probability is `0` (no face is 3 away from `7/2`) while the bound is still `35/108`. The three-point law has variance 1 and `P(|X| ≥ 2) = 1/4`, equal to the bound `1/4`: with only the variance known, Chebyshev cannot be improved.

<!-- run:058-05 -->
```python
import math
from fractions import Fraction
from math import comb

def exact_tail(n, eps):
    total = sum(comb(n, k) for k in range(n + 1) if abs(Fraction(k, n) - Fraction(1, 2)) >= eps)
    return Fraction(total, 2 ** n)

eps = Fraction(1, 10)
variance = Fraction(1, 4)
for n in [10, 100, 400, 1000]:
    exact = exact_tail(n, eps)
    bound = variance / (n * eps ** 2)
    print(f"n = {n:<5} Var(average) = {str(variance / n):<7} exact tail = {float(exact):.6f}   Chebyshev bound = {str(bound):<5} = {float(bound):.4f}")

def chebyshev_n(variance_bound, eps, delta):
    return max(1, math.ceil(variance_bound / (delta * eps ** 2)))

print("exercise 3: variance at most 4, eps 1/2, delta 1/20 -> n =", chebyshev_n(Fraction(4), Fraction(1, 2), Fraction(1, 20)))
print("accuracy: variance at most 1/4, eps 1/20, delta 1/20 -> n =", chebyshev_n(Fraction(1, 4), Fraction(1, 20), Fraction(1, 20)))
print("halve eps to 1/40 -> n =", chebyshev_n(Fraction(1, 4), Fraction(1, 40), Fraction(1, 20)))
print("halve delta to 1/40 -> n =", chebyshev_n(Fraction(1, 4), Fraction(1, 20), Fraction(1, 40)))
print("zero variance -> n =", chebyshev_n(Fraction(0), Fraction(1, 20), Fraction(1, 20)))
```
<!-- out:058-05 -->
```text
n = 10    Var(average) = 1/40    exact tail = 0.753906   Chebyshev bound = 5/2   = 2.5000
n = 100   Var(average) = 1/400   exact tail = 0.056888   Chebyshev bound = 1/4   = 0.2500
n = 400   Var(average) = 1/1600  exact tail = 0.000074   Chebyshev bound = 1/16  = 0.0625
n = 1000  Var(average) = 1/4000  exact tail = 0.000000   Chebyshev bound = 1/40  = 0.0250
exercise 3: variance at most 4, eps 1/2, delta 1/20 -> n = 320
accuracy: variance at most 1/4, eps 1/20, delta 1/20 -> n = 2000
halve eps to 1/40 -> n = 8000
halve delta to 1/40 -> n = 4000
zero variance -> n = 1
```

- `exact_tail(n, eps)` adds the binomial counts `comb(n, k)` for every `k` whose average `k/n` is at least `eps` away from `1/2`, and divides by `2 ** n`, the number of equally likely records of `n` fair flips.
- The loop compares that exact probability with the Chebyshev bound `variance / (n * eps ** 2)` for an error of `1/10`.
- `chebyshev_n` rounds the sample-size formula up with `math.ceil`, then enforces at least one observation. The final line checks zero variance and returns `1`.

For `n = 10` the bound is `5/2`: useless. For `n = 100` it is `1/4` while the truth is `0.0569`. For `n = 1000` it is `1/40` while the truth is below one in a million. The next four lines are sample sizes: `320` for exercise 3; `2000` test questions to have an accuracy within `1/20` with failure probability at most `1/20`, using only that the variance of a right/wrong mark is at most `1/4`; `8000` when the tolerance is halved (four times as many); `4000` when the failure probability is halved (twice as many).

**Picture.** Left panel: the six faces of the die, each with probability `1/6`. The dashed line is the mean `3.5`, and the arrow marks `ε = 2` each side. The hatched bars, faces 1 and 6, are the event `|X − μ| ≥ ε`. Right panel: the solid step is the indicator of that event, 1 on it and 0 off it. The dashed parabola is `(x − μ)²/ε²`. The parabola is never below the step: it is at least 1 wherever the step is 1, and at least 0 everywhere. Taking the expectation of both gives Chebyshev: the probability (the mean of the step) is at most `σ²/ε²` (the mean of the parabola). The circles show the parabola at the six faces; averaging those six heights gives `0.729`.

![Left: bar chart of a fair die with faces 1 and 6 hatched as the event at distance at least 2 from the mean 3.5. Right: the indicator of that event as a step function lying under the parabola x minus mu squared over epsilon squared](../../figures/058_chebyshev.png)

**Common mistake.** Putting a variance estimated from the same small sample into the formula and calling the result a guarantee. The section warns that this "does not preserve this exact guarantee automatically": the sample variance is itself a random number and can be far too small. For right/wrong marks there is a safe way out, used above: `p(1 − p)` is at most `1/4` for every `p`, so `1/4` is a valid ceiling that needs no data. A second mistake is to forget the cap: a "probability" of `5/2` is the sign that the bound has nothing to say at that `n`.

**Why a researcher cares.** Chebyshev is the inequality behind the phrase "the error falls like one over root n". Read `σ²/(nε²) ≤ δ` the other way: with failure probability at most `δ`, the error is below `ε = σ/√(δn)`. To halve that error you need four times the data. It also shows what the cost of confidence is under this bound: `n` is proportional to `1/δ`, so ten times fewer failures costs ten times the data. Later in this lesson, Hoeffding's inequality replaces this `1/δ` by `ln(1/δ)` for bounded variables, which is a far better price.

## The weak law is a statement about probabilities

A sequence Y_n **converges in probability** to Y when, for every ε>0, `P(|Y_n−Y|≥ε)→0`. This definition controls the probability of a fixed-size error as n grows. It does not claim that every observed error decreases with each new datum.

For an iid discrete sequence with finite variance, Chebyshev makes σ²/(nε²) tend to zero for every fixed ε>0. Therefore bar_X_n converges in probability to μ. This proves the **weak law of large numbers** under the stated assumptions. The sequence and its common probability space are hypotheses; this argument does not construct an infinite product space from scratch.

Independence matters to the variance calculation. If every X_i equals the same Bernoulli(1/2) variable B, then bar_X_n=B for every n. For any 0<ε<1/2, its distance from μ=1/2 exceeds ε with probability one. All individual laws are identical, yet collecting more copies supplies no averaging benefit.

Zero covariance between distinct observations gives Var(bar_X_n)=Σ_i Var(X_i)/n². If they have a common mean μ and variances bounded by one finite C, this is at most C/n and the same Chebyshev argument proves convergence in probability to μ. Equality σ²/n additionally requires their variances to share the value σ². Full independence is a sufficient assumption, not the weakest possible one. It becomes important again in the exponential argument below.

### Step by step: the law of large numbers, watched over many seeds

This part takes the weak law apart into four ideas: what "converges in probability" says and does not say; what the fan of running averages over many seeds looks like; the square-root law on logarithmic axes; and what happens when independence fails.

#### Idea 1: convergence in probability is about the probability of a fixed-size error

**Say it aloud.** Read `P(|Y_n−Y|≥ε)→0` as "the probability that Y n is at least epsilon away from Y tends to zero as n grows". Read "for every ε>0" as "whichever tolerance you pick, however small". By meaning: "pick the size of error you care about; the chance of an error that large can be made as small as you like by taking n large enough". Say "the weak law of large numbers" for the statement that the average of iid observations with finite variance converges in probability to the mean.

**How to think about it.**

1. *What is the order of the choices?* First `ε` is fixed. Then `n` grows. The statement is about a sequence of probabilities, one for each `n`: `P(|bar_X_1 − μ| ≥ ε)`, `P(|bar_X_2 − μ| ≥ ε)`, and so on. It says this sequence of numbers has limit zero (lesson 037).
2. *What kind of object is each probability?* A number computed over all the records that could have occurred. It is not a property of the one record you have.
3. *Why is it true here?* Chebyshev gives `P(|bar_X_n − μ| ≥ ε) ≤ σ²/(nε²)`. For fixed `σ²` and `ε`, the right side is a constant divided by `n`, which tends to zero. A probability is at least zero. A sequence trapped between zero and something tending to zero tends to zero.
4. *What is it not saying?* It does not say the error of your record shrinks at every step. It does not say the error is ever exactly zero. It does not say how fast the probability shrinks; that is the job of the bound.
5. *What would break it?* Two different things must be kept apart: what breaks the law, and what breaks this proof of it. Dependence can break the law itself: for copies of one flip (Idea 4) the average never settles. Nonzero covariance alone does not imply failure; its contribution to the average can still tend to zero. (Dependence alone is not enough: the original text's last paragraph proves the same conclusion for uncorrelated observations.) A missing mean breaks the law too: the Cauchy law (density `1/(π(1 + x²))` on the whole line) has no expectation, and its averages do not settle. An infinite variance with a finite mean breaks only this proof, because Chebyshev needs `σ²`. A more general weak law, not proved in this course, needs only a finite mean (Khinchin's weak law; the Wikipedia page "Law of large numbers" states that "it suffices that the expected value exists"). Lesson 057's heavy-tailed density `1/(1 + x)²`, whose running means did not settle, had an infinite *mean*, not only an infinite variance.

**By hand, every step.** Fair coin flips, `μ = 1/2`, `σ² = 1/4`, tolerance `ε = 1/20`. Find an `n` beyond which the probability of an error of at least `1/20` is at most `1/100`.

1. Chebyshev: `P(|bar_X_n − 1/2| ≥ 1/20) ≤ (1/4)/(n × (1/20)²)`.
2. `(1/20)² = 1/400`. So the bound is `(1/4)/(n/400) = (1/4) × (400/n) = 100/n`.
3. Require `100/n ≤ 1/100`. Multiply both sides by `n` and by `100`: `10000 ≤ n`.
4. For every `n ≥ 10000` the probability is at most `1/100`. This is what "tends to zero" means, made concrete: for the target `1/100` a suitable `n` exists. For any other target, replace `1/100` and repeat.

**In Python, line by line.** The program has two halves, to keep the two kinds of statement apart. The first half follows one record. The second half computes probabilities over all records, exactly, from the binomial law.

<!-- run:058-06 -->
```python
import random
from fractions import Fraction
from math import comb

random.seed(58)
total = 0
print("one record of fair coin flips:")
previous = None
for n in range(1, 2001):
    total = total + (1 if random.random() < 0.5 else 0)
    if n in (10, 20, 50, 100, 200, 500, 1000, 2000):
        error = abs(total / n - 0.5)
        note = "" if previous is None else ("  larger than the line above" if error > previous else "  smaller than the line above")
        print(f"  n = {n:<5} running average {total / n:.4f}  error {error:.4f}{note}")
        previous = error

eps = Fraction(1, 20)
print("probability, over all records, of an error of at least 1/20:")
for n in [100, 400, 1600, 6400]:
    count = sum(comb(n, k) for k in range(n + 1) if abs(Fraction(k, n) - Fraction(1, 2)) >= eps)
    exact = float(Fraction(count, 2 ** n))
    bound = float(Fraction(1, 4) / (n * eps ** 2))
    print(f"  n = {n:<5} exact {exact:.6f}   Chebyshev bound {min(1.0, bound):.6f}")
```
<!-- out:058-06 -->
```text
one record of fair coin flips:
  n = 10    running average 0.5000  error 0.0000
  n = 20    running average 0.6000  error 0.1000  larger than the line above
  n = 50    running average 0.5600  error 0.0600  smaller than the line above
  n = 100   running average 0.5300  error 0.0300  smaller than the line above
  n = 200   running average 0.5450  error 0.0450  larger than the line above
  n = 500   running average 0.5100  error 0.0100  smaller than the line above
  n = 1000  running average 0.4800  error 0.0200  larger than the line above
  n = 2000  running average 0.4935  error 0.0065  smaller than the line above
probability, over all records, of an error of at least 1/20:
  n = 100   exact 0.368202   Chebyshev bound 1.000000
  n = 400   exact 0.051040   Chebyshev bound 0.250000
  n = 1600  exact 0.000069   Chebyshev bound 0.062500
  n = 6400  exact 0.000000   Chebyshev bound 0.015625
```

- `random.seed(58)` fixes the record. `total` counts heads so far.
- `total = total + (1 if random.random() < 0.5 else 0)` adds one flip.
- At the listed values of `n` the program prints the running average `total / n`, its error, and whether that error is larger or smaller than at the previous listed `n`.
- In the second half, `count` adds `comb(n, k)` over every `k` whose average is at least `1/20` from `1/2`; dividing by `2 ** n` gives the exact probability.

Read the first half. The error of this one record goes `0.0000`, `0.1000`, `0.0600`, `0.0300`, `0.0450`, `0.0100`, `0.0200`, `0.0065`. Three of the seven changes are increases. The record at `n = 10` happened to be exactly right, and then got worse. Now read the second half. The probability of an error of at least `1/20` falls at every step: `0.368`, `0.051`, `0.000069`, then below one in a million. The Chebyshev bound also falls (`1`, `0.25`, `0.0625`, `0.0156`) and is always above the exact value. The weak law is a statement about the second table, not the first.

**Common mistake.** Saying "the law of large numbers means the average gets closer to the truth with every new observation". The first table refutes it. A related mistake is the "law of averages": believing that after a run of heads, tails become more likely "to even things out". Independence says the next flip has probability `1/2` whatever came before. The average recovers because the early surplus is divided by a growing `n`, not because later flips compensate.

#### Idea 2: many seeds, one picture

**Say it aloud.** A **running average** is the average of the first `n` observations, recomputed as `n` grows. A **seed** is the number that starts a random number generator; each seed gives a different record. Read `np.cumsum(x)` as "the cumulative sum of x": its entry number `n` is the sum of the first `n` entries of `x`.

**How to think about it.** One record shows one path. To see a probability you need many records side by side. Take 200 seeds. At each `n`, the 200 running averages are 200 realised values of `bar_X_n`. The share of them that lie outside the band `μ ± ε` estimates `P(|bar_X_n − μ| ≥ ε)`. The weak law predicts that share falls toward zero. The variance formula predicts more: the spread of the 200 values at each `n` should be close to `σ/√n`.

**In Python, line by line.**

<!-- run:058-13 -->
```python
import numpy as np

rng = np.random.default_rng(58)
p = 0.3
sigma = (p * (1 - p)) ** 0.5
flips = rng.random((200, 10_000)) < p
counts = np.cumsum(flips, axis=1)
running = counts / np.arange(1, 10_001)
print("shape of the table of running averages:", running.shape)
print("      n   lowest   highest   share within 0.05 of p   sd across seeds   sigma/sqrt(n)")
for n in [10, 100, 1000, 10_000]:
    column = running[:, n - 1]
    inside = float(np.mean(np.abs(20 * counts[:, n - 1] - 6 * n) < n))
    print(f"{n:>7}   {column.min():.4f}   {column.max():.4f}    {inside:.3f}                     {column.std():.4f}            {sigma / n ** 0.5:.4f}")

path = running[0]
print("seed row 0, error of the running average:")
for n in [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10_000]:
    print(f"   n = {n:<6} average {path[n - 1]:.4f}   error {abs(path[n - 1] - p):.4f}")
```
<!-- out:058-13 -->
```text
shape of the table of running averages: (200, 10000)
      n   lowest   highest   share within 0.05 of p   sd across seeds   sigma/sqrt(n)
     10   0.0000   0.7000    0.195                     0.1485            0.1449
    100   0.1900   0.4400    0.670                     0.0468            0.0458
   1000   0.2610   0.3430    1.000                     0.0136            0.0145
  10000   0.2886   0.3114    1.000                     0.0045            0.0046
seed row 0, error of the running average:
   n = 10     average 0.4000   error 0.1000
   n = 20     average 0.3500   error 0.0500
   n = 50     average 0.3400   error 0.0400
   n = 100    average 0.3100   error 0.0100
   n = 200    average 0.3050   error 0.0050
   n = 500    average 0.3100   error 0.0100
   n = 1000   average 0.2940   error 0.0060
   n = 2000   average 0.2870   error 0.0130
   n = 5000   average 0.2964   error 0.0036
   n = 10000  average 0.3057   error 0.0057
```

- `flips = rng.random((200, 10_000)) < p` is a table with 200 rows (seeds) and 10,000 columns (observations). The program calls the generator once, with the single seed 58; "200 seeds" here is short for 200 independent simulated records, one per row, as if each row came from its own run with its own seed. Each entry is `True` with probability `0.3`.
- `counts = np.cumsum(flips, axis=1)` keeps integer cumulative counts along each row: column `n − 1` holds the number of successes among the first `n` observations of that row. `True` counts as 1.
- `np.arange(1, 10_001)` is the array `1, 2, …, 10000`. Dividing the cumulative sums by it gives the running averages. NumPy divides each row by the same array of `n` values.
- `column = running[:, n - 1]` takes the 200 running averages at one `n`. Python counts from zero, so observation number `n` is column `n − 1`.
- `inside` is the share strictly within `0.05` of `p`. Write a count as `k`. The event is `|k/n − 3/10| < 1/20`. Multiplying by the positive integer `20n` gives `|20k − 6n| < n`. This integer test excludes the boundary exactly. At `n = 100`, counts `25` and `35` are exactly `1/20` away; floating point subtraction instead gives `0.04999999999999999` for both and would include them. `column.std()` measures spread using the floating point averages.

Read the table. At `n = 10` the 200 averages range from `0.0` to `0.7` and only `19.5` percent are within `0.05` of `0.3`. At `n = 100`, `67.0` percent are strictly inside. At `n = 1000`, all 200, and at `n = 10000` again all 200. The table checks only these four values of `n`; it says nothing about the sizes in between or beyond `10000`. The standard deviation across seeds is `0.1485`, `0.0468`, `0.0136`, `0.0045`, beside the predicted `0.1449`, `0.0458`, `0.0145`, `0.0046`. Then the single seed in row 0: its error is `0.0050` at `n = 200`, then `0.0100`, `0.0060`, `0.0130`: it more than doubles between `n = 200` and `n = 2000`. One path wanders while the fan narrows.

**Picture.** The horizontal axis is `n`, on a logarithmic scale so that 1 to 10 takes as much room as 1000 to 10000. The vertical axis is the running average. Each thin grey line is one seed. Look first at the left edge: the lines start at 0 or 1 and are spread across the whole height. The vertical axis stops at `0.75`, so a line that starts at 1 enters from above the top edge. The lower dashed curve is held at 0 up to `n = 9`, because there `p − 2σ/√n` is negative (it is below zero while `√n < 2σ/p ≈ 3.06`) and an average of 0/1 marks cannot be. Follow them right: the bundle narrows around the black horizontal line at `0.3`. The two dashed curves are `p ± 2σ/√n`; most of the bundle stays between them at every `n`, which shows the rate of narrowing. The dotted horizontal lines are the fixed band `p ± 0.05`: the weak law says the share of lines outside this band tends to zero, and by `n = 1000` none is outside. The thick line is the seed of row 0: it crosses the mean several times and does not approach it steadily. Conclude: the law of large numbers is a statement about the bundle.

![A fan of 200 running averages against the number of observations on a logarithmic axis, narrowing around 0.3, with dashed curves at plus and minus two sigma over root n and one seed drawn thick](../../figures/058_running_means_fan.png)

**Moving picture.** [Watch the sample mean concentrate](../../viz/pages/058_sample_mean_concentrates.html) For the same Bernoulli(0.3) model, a fixed simulation shows a histogram of averages narrowing as n grows from 1 to 200. A switch changes to √n(X̄ₙ − μ)/σ and compares the resulting shape with the standard normal density, connecting to “the central limit theorem, stated and tested” below. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, a slider for n and a switch for the standardized axis, 2 questions to answer before you look, and a Python program that prints the same numbers. First compute σ² = 0.3 × 0.7 and σ/√100 by hand.

#### Idea 3: the square-root law is a straight line of slope minus one half

**Say it aloud.** Read `σ/√n` as "sigma over root n", and call the rule "the square-root law": the typical error of an average falls in proportion to one over the square root of the number of observations. "Log–log axes" means both axes are logarithmic. "Root-mean-square error" (RMS error) means: square each error, average the squares, take the square root. It estimates the standard deviation of the average.

**How to think about it.**

1. *Why take logarithms?* On ordinary axes `σ/√n` is a curve that hugs the axis, and it is hard to tell from `1/n` or `1/n^(1/3)` by eye. A logarithm turns a power into a multiple (lesson 014): `log(σ/√n) = log σ − (1/2) log n`.
2. *What does that equation describe?* A straight line. Write `y = log(error)` and `x = log n`. Then `y = log σ − (1/2)x`: slope `−1/2`, intercept `log σ` (lesson 008).
3. *What does the slope mean in plain terms?* Moving two decades right (multiplying `n` by 100) moves one decade down (dividing the error by 10).
4. *What would a different slope mean?* Slope `−1` would be error proportional to `1/n`, which independent noise does not give. Slope `0` would be no improvement at all, which is what copies give (Idea 4).

**By hand, every step.** Predict the error at two sample sizes and the slope between them. `p = 0.3`, so `σ = √0.21`. The program prints `σ = 0.4583`.

1. At `n = 100`: `σ/√100 ≈ 0.4583/10 = 0.04583`, with `σ` kept to four decimals.
2. At `n = 10000`: `σ/√10000 ≈ 0.4583/100 = 0.004583`.
3. Slope on log–log axes: change in `log₁₀(error)` divided by change in `log₁₀(n)`. `log₁₀(0.004583) − log₁₀(0.04583) = log₁₀(0.004583/0.04583) = log₁₀(1/10) = −1`. And `log₁₀(10000) − log₁₀(100) = 4 − 2 = 2`. Slope: `−1/2`.

**In Python, line by line.**

<!-- run:058-14 -->
```python
import math
import numpy as np

rng = np.random.default_rng(58)
p = 0.3
sigma = math.sqrt(p * (1 - p))
ns = [10, 100, 1000, 10_000, 100_000, 1_000_000]
log_n = []
log_error = []
print("        n   rms error over 5000 seeds   sigma/sqrt(n)   ratio")
for n in ns:
    averages = rng.binomial(n, p, size=5000) / n
    rms = math.sqrt(float(np.mean((averages - p) ** 2)))
    print(f"{n:>9}   {rms:.6f}                    {sigma / math.sqrt(n):.6f}        {rms / (sigma / math.sqrt(n)):.3f}")
    log_n.append(math.log10(n))
    log_error.append(math.log10(rms))

mean_x = sum(log_n) / len(log_n)
mean_y = sum(log_error) / len(log_error)
slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(log_n, log_error)) / sum((x - mean_x) ** 2 for x in log_n)
intercept = mean_y - slope * mean_x
print("least-squares slope of log10(error) against log10(n):", round(slope, 4))
print("intercept:", round(intercept, 4), "  log10(sigma) =", round(math.log10(sigma), 4))
print("numpy.polyfit gives:", [round(float(v), 4) for v in np.polyfit(log_n, log_error, 1)])
print("to halve the error multiply n by", 2 ** 2, "; to divide it by 10 multiply n by", 10 ** 2)
```
<!-- out:058-14 -->
```text
        n   rms error over 5000 seeds   sigma/sqrt(n)   ratio
       10   0.142787                    0.144914        0.985
      100   0.046524                    0.045826        1.015
     1000   0.014540                    0.014491        1.003
    10000   0.004578                    0.004583        0.999
   100000   0.001460                    0.001449        1.008
  1000000   0.000457                    0.000458        0.998
least-squares slope of log10(error) against log10(n): -0.4995
intercept: -0.3399   log10(sigma) = -0.3389
numpy.polyfit gives: [-0.4995, -0.3399]
to halve the error multiply n by 4 ; to divide it by 10 multiply n by 100
```

- `rng.binomial(n, p, size=5000)` draws 5,000 counts of successes in `n` trials: 5,000 seeds at once, without storing a million flips for each. Dividing by `n` gives 5,000 averages.
- `rms` is the root-mean-square error of those averages around the true `p`.
- `log_n` and `log_error` collect the base-ten logarithms.
- The four lines after the loop compute the least-squares line through the six points (least squares is the subject of lesson 027). For a line with one input, the slope equals the sum of products of deviations divided by the sum of squared deviations of `x`.
- `np.polyfit(log_n, log_error, 1)` asks NumPy for the same line (degree 1); it returns the slope first, then the intercept.

The ratio column stays within about `1.5` percent of 1 across five decades of `n`. The fitted slope is `−0.4995`, against the predicted `−0.5`. The intercept is `−0.3399`, against `log₁₀ σ = −0.3389`. The hand-written formula and `np.polyfit` agree. The last line is the rule to remember: 4 times the data halves the error; 100 times the data divides it by 10.

**Picture.** Both axes are logarithmic. The circles are the measured RMS errors at six sample sizes from 10 to a million. The dashed line is the theory `σ/√n`; the thin solid line is the line fitted to the circles. They lie on top of each other. The black corner drawn above the line is a "slope triangle": its horizontal side covers two decades of `n`, its vertical side one decade of error. Conclude: independent averaging buys one digit of precision for every factor of 100 in data.

![Root-mean-square error of an average against n on log-log axes: six measured points on a straight line of fitted slope minus 0.4995, with a slope triangle showing two decades across for one decade down](../../figures/058_sqrt_law_loglog.png)

#### Idea 4: without independence, more rows are not more information

**Say it aloud.** Read "every X_i equals the same Bernoulli(1/2) variable B" as "every observation is a copy of one coin flip". Read `Var(bar_X_n) = Σ_i Var(X_i)/n²` as "the variance of the average equals the sum of the individual variances divided by n squared", valid when distinct observations have zero covariance.

**How to think about it.** Go back to step 3 of the variance derivation in the first section: "the variance of a sum is the sum of the variances". Lesson 055 gave the general rule: the variance of a sum is the sum of the variances plus all the covariances between different terms. Independence makes every covariance zero. Copies make every covariance as large as it can be.

**By hand, every step.** Exercise 4: every `X_i = B`.

1. `bar_X_n = (B + B + ⋯ + B)/n = nB/n = B`. (`n` equal terms.)
2. `Var(bar_X_n) = Var(B) = (1/2)(1/2) = 1/4`, for every `n`. (Variance of a Bernoulli variable.)
3. `B` is 0 or 1, so `|B − 1/2| = 1/2` always. Hence `P(|bar_X_n − 1/2| ≥ 1/4) = 1`. (`1/2 ≥ 1/4`.)
4. Compare with independent flips at `n = 100`: variance `(1/4)/100 = 1/400`, and Chebyshev gives `P(error ≥ 1/4) ≤ (1/400)/(1/16) = 16/400 = 1/25`.

**In Python, line by line.**

<!-- run:058-07 -->
```python
import numpy as np

rng = np.random.default_rng(58)
sigma = 0.5
print("   n   sd of the average, independent   sigma/sqrt(n)   sd of the average, n copies of one flip")
for n in [1, 10, 100, 1000]:
    independent = (rng.random((20_000, n)) < 0.5).mean(axis=1)
    one_flip = (rng.random(20_000) < 0.5).astype(float)
    copies = np.repeat(one_flip[:, None], n, axis=1)
    copied_average = copies.mean(axis=1)
    print(f"{n:>4}   {independent.std():.4f}                           {sigma / n ** 0.5:.4f}          {copied_average.std():.4f}")

far = float(np.mean(np.abs(copied_average - 0.5) >= 0.25))
print("copies, n = 1000: share of records with error at least 1/4:", far)

n, k = 1000, 10
unique = (rng.random((20_000, n // k)) < 0.5).astype(float)
duplicated = np.repeat(unique, k, axis=1)
print("rows in each duplicated record:", duplicated.shape[1], " independent rows among them:", unique.shape[1])
print(f"sd of the average {duplicated.mean(axis=1).std():.4f}   sigma/sqrt(1000) {sigma / 1000 ** 0.5:.4f}   sigma/sqrt(100) {sigma / 100 ** 0.5:.4f}")
```
<!-- out:058-07 -->
```text
   n   sd of the average, independent   sigma/sqrt(n)   sd of the average, n copies of one flip
   1   0.5000                           0.5000          0.5000
  10   0.1575                           0.1581          0.5000
 100   0.0496                           0.0500          0.5000
1000   0.0158                           0.0158          0.5000
copies, n = 1000: share of records with error at least 1/4: 1.0
rows in each duplicated record: 1000  independent rows among them: 100
sd of the average 0.0499   sigma/sqrt(1000) 0.0158   sigma/sqrt(100) 0.0500
```

- `independent` holds 20,000 averages of `n` independent flips.
- `one_flip` holds one flip for each of 20,000 records; `np.repeat(one_flip[:, None], n, axis=1)` copies that flip `n` times along the row. `one_flip[:, None]` turns the list of 20,000 numbers into a table with one column so that it can be repeated sideways.
- The last block makes records of 1,000 rows that contain only 100 independent flips, each repeated 10 times.

The independent column follows `σ/√n`: `0.5`, `0.158`, `0.050`, `0.016`. The copies column stays at `0.5000` for every `n`, and every one of the 20,000 copied records has an error of at least `1/4`. The duplicated records have 1,000 rows, and the standard deviation of their average is `0.0499`: the value for 100 observations (`0.0500`), not for 1,000 (`0.0158`).

**Picture.** Left panel: 30 records of independent flips; the running averages close in on `1/2`. Right panel: 30 records in which every observation repeats the first flip; each running average is a flat line at 0 or at 1, and none approaches `1/2`. The lines in the right panel are spread slightly apart so that they can be counted; solid lines sit at 1 and dashed lines at 0. Conclude: identical laws are not enough. Independence is sufficient to make averaging work here; the zero-covariance case in the original text also works.

![Left: thirty running averages of independent fair flips closing in on one half. Right: thirty records made of copies of a single flip, flat at zero or one](../../figures/058_copies.png)

**Common mistake.** Counting rows instead of independent units. A test set with each question paraphrased ten times, a dataset with the same document scraped from ten sites, ten "seeds" that share one data order: in each case the nominal `n` overstates the information. Notice it by asking "what is one independent unit here?" before dividing by `√n`. The repair is to count the independent units (100 above, not 1,000) or to remove the duplicates.

**Why a researcher cares.** The main tutorial's [Math 4, item 19, "The law of large numbers"](../../../tutorial/00_math_foundations_4_probability_statistics_information.md#lln) states this weak law and proves it by the same Markov-then-Chebyshev route, with the worked value `1/4` for `n = 100` and `ε = 0.1`, which the program for the Chebyshev section also printed. Its block ["Do: Measure the square-root law, then break its assumption"](../../../tutorial/00_math_foundations_4_probability_statistics_information.md#do) is the experiment of Ideas 3 and 4 run at larger scale. In practice the square-root law sets the price of every measurement: a minibatch gradient is an average over the batch, so quadrupling the batch size halves its noise; a test accuracy is an average over questions, so one more reliable digit costs a hundred times more questions.

## A bounded variable has a useful variance bound

If a≤X≤b, let c=(a+b)/2. Expanding around the mean gives

```text
Var(X)=E[(X−c)²]−(E[X]−c)²
      ≤ E[(X−c)²] ≤ (b−a)²/4.
```

The last step uses |X−c|≤(b−a)/2. This bound holds for every probability weighting of values within that interval. It will let us control the curvature of a logarithm of a weighted exponential sum.

### Step by step: why a variable trapped in an interval cannot have a large variance

This part expands the two-line calculation in the section, with every algebra step, and tests it on five laws.

**Say it aloud.** Read `a≤X≤b` as "X always lies between a and b". Read `c=(a+b)/2` as "c is the midpoint of the interval". Read `Var(X)=E[(X−c)²]−(E[X]−c)²` as "the variance of X equals the mean squared distance from c, minus the squared distance between the mean and c". Read `Var(X) ≤ (b−a)²/4` as "the variance is at most the squared length of the interval, divided by four".

**How to think about it.**

1. *What is given and what is wanted?* Given: only the two ends `a` and `b`. Wanted: a ceiling on the variance that holds for every law on that interval.
2. *What is the idea?* Variance is the mean squared distance from the mean. Measuring squared distance from any other point `c` gives a larger number (lesson 055: the mean is the point that minimises mean squared distance). So measure from the midpoint instead, where every distance is at most half the length.
3. *What are the units?* `(b − a)²` is in squared units of `X`, the same as a variance.
4. *What is the extreme case?* Half the probability at each end. Then every value is exactly half the length from the midpoint, and the midpoint is the mean.
5. *What is it not saying?* It is a ceiling, not an estimate. A variable that is concentrated near one value has a variance far below it.

**By hand, every step.** Write `m = E[X]` for the mean.

1. `X − c = (X − m) + (m − c)`. (Add and subtract `m`.)
2. `(X − c)² = (X − m)² + 2(X − m)(m − c) + (m − c)²`. (Square of a sum, lesson 011. Here `m − c` is a fixed number.)
3. Take expectations of both sides: `E[(X − c)²] = E[(X − m)²] + 2(m − c)E[X − m] + (m − c)²`. (Linearity; constants come out.)
4. `E[X − m] = E[X] − m = 0`. (Definition of `m`.) So the middle term vanishes.
5. `E[(X − c)²] = Var(X) + (m − c)²`. (Definition of variance.)
6. Rearranged: `Var(X) = E[(X − c)²] − (m − c)²`. This is the first line of the section's display.
7. `(m − c)² ≥ 0`, so `Var(X) ≤ E[(X − c)²]`. (Dropping a subtracted nonnegative number cannot decrease the result.)
8. Because `a ≤ X ≤ b` and `c` is the midpoint, `X − c` lies between `a − c = −(b − a)/2` and `b − c = (b − a)/2`. So `|X − c| ≤ (b − a)/2` and `(X − c)² ≤ (b − a)²/4`, for every outcome.
9. An average of numbers that are each at most `(b − a)²/4` is at most `(b − a)²/4`. (Monotonicity of expectation.) So `E[(X − c)²] ≤ (b − a)²/4`.
10. Steps 7 and 9 together: `Var(X) ≤ (b − a)²/4`.

Numbers: `a = 2`, `b = 5`, so `c = 7/2` and the ceiling is `(5 − 2)²/4 = 9/4`. Take the law with `P(X=2) = 9/10` and `P(X=5) = 1/10`.

1. Mean: `2 × 9/10 + 5 × 1/10 = 18/10 + 5/10 = 23/10`.
2. Variance directly: the deviations are `2 − 2.3 = −0.3` and `5 − 2.3 = 2.7`. `0.9 × 0.09 + 0.1 × 7.29 = 0.081 + 0.729 = 0.81 = 81/100`.
3. By the identity: `E[(X − 7/2)²] = 0.9 × (−3/2)² + 0.1 × (3/2)² = (9/4)(0.9 + 0.1) = 9/4`. `(m − c)² = (2.3 − 3.5)² = 1.44 = 36/25`. Difference: `2.25 − 1.44 = 0.81`. The two routes agree.
4. `81/100 ≤ 9/4`. The ceiling holds, with room to spare.

For a right/wrong mark, `a = 0` and `b = 1`, the ceiling is `1/4`. That is the number used in the Chebyshev sample sizes above: `p(1 − p) ≤ 1/4` for every `p`.

**In Python, line by line.**

<!-- run:058-08 -->
```python
from fractions import Fraction

a, b = Fraction(2), Fraction(5)
c = (a + b) / 2
bound = (b - a) ** 2 / 4
laws = {
    "half at 2, half at 5": {2: Fraction(1, 2), 5: Fraction(1, 2)},
    "9/10 at 2, 1/10 at 5": {2: Fraction(9, 10), 5: Fraction(1, 10)},
    "equal on 2, 3, 4, 5": {2: Fraction(1, 4), 3: Fraction(1, 4), 4: Fraction(1, 4), 5: Fraction(1, 4)},
    "all at 3": {3: Fraction(1)},
    "half at 3, half at 4": {3: Fraction(1, 2), 4: Fraction(1, 2)},
}
print("midpoint c =", c, "  bound (b - a)^2 / 4 =", bound)
for name, law in laws.items():
    mean = sum(x * w for x, w in law.items())
    var = sum((x - mean) ** 2 * w for x, w in law.items())
    around_c = sum((x - c) ** 2 * w for x, w in law.items())
    shift = (mean - c) ** 2
    print(f"{name:<22} mean {str(mean):<5} Var {str(var):<6} E[(X-c)^2] {str(around_c):<5} (E[X]-c)^2 {str(shift):<7} identity holds: {var == around_c - shift}  Var <= bound: {var <= bound}")
```
<!-- out:058-08 -->
```text
midpoint c = 7/2   bound (b - a)^2 / 4 = 9/4
half at 2, half at 5   mean 7/2   Var 9/4    E[(X-c)^2] 9/4   (E[X]-c)^2 0       identity holds: True  Var <= bound: True
9/10 at 2, 1/10 at 5   mean 23/10 Var 81/100 E[(X-c)^2] 9/4   (E[X]-c)^2 36/25   identity holds: True  Var <= bound: True
equal on 2, 3, 4, 5    mean 7/2   Var 5/4    E[(X-c)^2] 5/4   (E[X]-c)^2 0       identity holds: True  Var <= bound: True
all at 3               mean 3     Var 0      E[(X-c)^2] 1/4   (E[X]-c)^2 1/4     identity holds: True  Var <= bound: True
half at 3, half at 4   mean 7/2   Var 1/4    E[(X-c)^2] 1/4   (E[X]-c)^2 0       identity holds: True  Var <= bound: True
```

- `laws` is a dictionary: each name maps to a law, itself a dictionary from value to probability.
- For each law the loop computes the mean, the variance, the mean squared distance from the midpoint `c`, and `(mean − c)²`.
- `var == around_c - shift` tests the identity of step 6 exactly (the numbers are fractions, so `==` is safe). `var <= bound` tests the ceiling.

Every row prints `True` twice. Only the first law, half at each end, reaches the ceiling `9/4`. Putting `9/10` of the weight on one end gives `81/100`, as computed by hand. Spreading the weight evenly over `2, 3, 4, 5` gives `5/4`. A constant has variance 0, and for it the identity reads `0 = 1/4 − 1/4`.

**Picture.** The curve is the variance of every law that puts all its weight on the two ends 2 and 5, plotted against where its mean sits between the ends (0 at the left end, 1 at the right end). It is an upside-down parabola that touches the dashed ceiling `9/4` only at the middle. The three markers are laws that use interior values; they lie below the curve. Conclude: to make the variance large, push the weight to the ends and balance it; nothing on the interval does better than `(b − a)²/4`.

![The variance of two-point laws on the ends 2 and 5 as an arch reaching the bound 2.25 only at the centre, with three other laws marked below it](../../figures/058_variance_bound.png)

**Common mistake.** Reading the ceiling as the variance. A classifier with accuracy `0.95` has mark variance `0.95 × 0.05 = 0.0475`, about a fifth of `1/4`. Sample sizes computed from the ceiling are safe and can be several times larger than needed; a later run in this lesson measures by how much. The opposite mistake is to use the ceiling for a variable that is not bounded: a loss such as cross-entropy has no upper end `b`, so this section does not apply to it.

**Why a researcher cares.** This small fact is what makes guarantees for accuracy possible before any data are seen: a right/wrong mark lies in `[0, 1]`, so its variance is at most `1/4` whatever the model. The next section uses the same fact in a less expected place, to bound the curvature of a function, and that is the step on which Hoeffding's inequality rests.

## Prove the finite-valued exponential moment bound

For this section, X has a finite set of possible values in [a,b]. Let Z=X−E[X], so E[Z]=0. Define its **moment-generating function** M(t)=E[exp(tZ)] for real t. Because the sum has finitely many finite terms, M is positive and differentiable to every order; differentiating it term by term needs no interchange theorem for infinite sums. Put ψ(t)=ln M(t).

For each t, define a new probability weighting of the values z by

```text
q_t(z)=P(Z=z) exp(tz)/M(t).
```

These weights are nonnegative and sum to one. Direct differentiation using the quotient rule gives

```text
ψ′(t)=M′(t)/M(t)=Σ_z z q_t(z),
ψ″(t)=Σ_z z²q_t(z)−[Σ_z zq_t(z)]².
```

The second expression is the variance of Z under the new weights. The possible z values still lie in an interval of length b−a, so the preceding variance bound gives ψ″(t)≤(b−a)²/4 for every real t. Also ψ(0)=0 and ψ′(0)=E[Z]=0.

Taylor's theorem between zero and t therefore yields

```text
ψ(t) ≤ t²(b−a)²/8,
E[exp(t(X−E[X]))] ≤ exp(t²(b−a)²/8).
```

The proof handles negative t as well because the quadratic bound uses t². This is the finite-valued form of **Hoeffding's lemma**. We have proved it for finite sums; an extension to arbitrary bounded measurable variables requires a justified approximation or expectation-interchange argument. We do not silently claim that extension here.

### Step by step: Hoeffding's lemma, with every derivative written out

This is the hardest section of the lesson. It proves one inequality, `E[exp(t(X−E[X]))] ≤ exp(t²(b−a)²/8)`, and it does so in five moves. This part names the moves first, then does each one slowly, with one small example carried through all of them.

The five moves:

1. Centre the variable: `Z = X − E[X]`.
2. Define two functions of a real number `t`: `M(t) = E[exp(tZ)]` and `ψ(t) = ln M(t)`.
3. Show that the first derivative `ψ′(t)` is a mean and the second derivative `ψ″(t)` is a variance, both taken under new weights `q_t`.
4. Bound that variance with the previous section: `ψ″(t) ≤ (b−a)²/4`.
5. Use Taylor's theorem to turn a bound on the second derivative into a bound on `ψ` itself.

The example: `X` takes the value `0` with probability `1/2`, the value `1` with probability `1/3`, and the value `3` with probability `1/6`. So `a = 0`, `b = 3`, and `b − a = 3`.

**Say it aloud.** Read `M(t) = E[exp(tZ)]` as "M of t equals the expectation of e to the t Z". `exp(u)` is another way to write `e^u` (lesson 014). `M` is called the **moment-generating function** of `Z`; for this lesson it is only a name for this particular average. Read `ψ(t) = ln M(t)` as "psi of t equals the natural logarithm of M of t"; `ψ` is the Greek letter psi. Read `q_t(z) = P(Z=z) exp(tz)/M(t)` as "q sub t of z equals the probability of z, times e to the t z, divided by M of t". Read `ψ″(t)` as "psi double prime of t", the second derivative. Read the result as "the expectation of e to the power of t times the centred variable is at most e to the power of: t squared, times the quantity b minus a, squared, all over eight". Say "the quantity b minus a, squared" and not "b minus a squared", which a listener hears as `b − a²`; and say "e to the power of:" before an exponent with several terms, so that the whole exponent is heard as one thing.

**How to think about it.**

1. *Why an exponential at all?* Markov's inequality needs a nonnegative variable. `Z` can be negative; `exp(tZ)` cannot. And an exponential of a sum is a product of exponentials, which the next section will combine with independence. So the plan is to apply Markov to `exp(t × sum)`, and for that a ceiling on `E[exp(tZ)]` is needed. This section builds that ceiling.
2. *What kind of object is `t`?* A free real number that you may choose. It is not random and it is not part of the model. Every value of `t` gives a true inequality; the next section picks the most useful one.
3. *Why take the logarithm?* Because the target is of the form `exp(something)`. Taking logarithms of both sides, the target becomes `ψ(t) ≤ t²(b−a)²/8`: a curve lying under a parabola. Curves are compared through their derivatives.
4. *What are the new weights `q_t`?* The original probabilities, each multiplied by `exp(tz)` and then divided by their total so that they add to one again. For `t > 0` large values of `z` gain weight; for `t < 0` small values gain weight; at `t = 0` nothing changes. This is called **tilting** the law. It moves weight between the same values. It never creates a new value.
5. *What is the smallest check?* At `t = 0`: `M(0) = E[exp(0)] = E[1] = 1`, so `ψ(0) = ln 1 = 0`. Both sides of the target are 0.
6. *What is it not saying?* The lemma is not a tail bound yet. It bounds an average of exponentials. The probability statement comes in the next section.

**By hand, every step.**

Move 1, centre. `E[X] = 0 × 1/2 + 1 × 1/3 + 3 × 1/6 = 1/3 + 1/2 = 5/6`. The centred values are `z = x − 5/6`: `−5/6`, `1/6`, `13/6`, with the same probabilities `1/2`, `1/3`, `1/6`. Check that the mean is zero: `(−5/6)(1/2) + (1/6)(1/3) + (13/6)(1/6) = −15/36 + 2/36 + 13/36 = 0`.

Move 2, the two functions. Write `p(z)` for `P(Z = z)`. Then `M(t) = Σ_z p(z) exp(tz)`, a sum of three terms here. Each term is positive, so `M(t) > 0` and its logarithm exists.

Move 3, the derivatives. Differentiate with respect to `t`; the `z` values and the `p(z)` are constants.

1. `M′(t) = Σ_z p(z) · z · exp(tz)`. (The derivative of `exp(tz)` with respect to `t` is `z·exp(tz)`; chain rule, lesson 040. A finite sum is differentiated term by term.)
2. `M″(t) = Σ_z p(z) · z² · exp(tz)`. (Differentiate once more: another factor `z`.)
3. `ψ′(t) = M′(t)/M(t)`. (The derivative of `ln u` is `u′/u`; chain rule with lesson 041.)
4. Substitute step 1: `ψ′(t) = Σ_z z · [p(z) exp(tz)/M(t)] = Σ_z z · q_t(z)`. (The bracket is the definition of `q_t(z)`.) So `ψ′(t)` is the mean of `z` under the weights `q_t`.
5. Check that `q_t` is a set of weights: each `q_t(z) ≥ 0`, and `Σ_z q_t(z) = [Σ_z p(z) exp(tz)]/M(t) = M(t)/M(t) = 1`.
6. `ψ″(t)` is the derivative of the quotient `M′/M`. Quotient rule (lesson 040): `ψ″ = (M″·M − M′·M′)/M² = M″/M − (M′/M)²`.
7. `M″(t)/M(t) = Σ_z z² q_t(z)`, by the same substitution as step 4. And `M′/M = Σ_z z q_t(z)`.
8. So `ψ″(t) = Σ_z z² q_t(z) − [Σ_z z q_t(z)]²`: the mean of the square minus the square of the mean, under the weights `q_t`. That is the variance of `Z` under `q_t` (lesson 055).

Move 4, bound the variance. Under `q_t` the variable still takes only the values `−5/6`, `1/6`, `13/6`. They lie in an interval of length `13/6 − (−5/6) = 18/6 = 3 = b − a`. Centring shifted the interval; it did not change its length. The previous section holds "for every probability weighting of values within that interval", and `q_t` is such a weighting. So `ψ″(t) ≤ (b − a)²/4 = 9/4`, for every real `t`.

Move 5, Taylor. Lesson 042's theorem, to second order, around the point `0`: for every `t` there is a number `ξ` ("xi") between `0` and `t` with

```text
ψ(t) = ψ(0) + ψ′(0)·t + ψ″(ξ)·t²/2.
```

1. `ψ(0) = ln M(0) = ln 1 = 0`. (Smallest check above.)
2. `ψ′(0) = Σ_z z · q_0(z) = Σ_z z · p(z) = E[Z] = 0`. (At `t = 0` the weights are the original probabilities, and `Z` is centred. This is why the variable was centred in move 1.)
3. So `ψ(t) = ψ″(ξ)·t²/2`. (Two terms vanish.)
4. `ψ″(ξ) ≤ (b − a)²/4` (move 4), and `t²/2 ≥ 0`, so `ψ(t) ≤ [(b − a)²/4]·t²/2 = t²(b − a)²/8`.
5. Apply the increasing function `exp` to both sides: `M(t) = exp(ψ(t)) ≤ exp(t²(b − a)²/8)`.

The `8` is `4 × 2`: the 4 from the variance ceiling, the 2 from the Taylor term `t²/2`. The argument used `t²`, so it holds for negative `t` as well.

A hand check at `t = 0` for the example: `ψ″(0)` is the ordinary variance of `X`. `E[X²] = 0 + 1 × 1/3 + 9 × 1/6 = 1/3 + 3/2 = 11/6`. `Var(X) = 11/6 − (5/6)² = 66/36 − 25/36 = 41/36`, about `1.1389`. The ceiling is `9/4 = 2.25`. The program prints `1.1389` in the row `t = 0.0`.

**In Python, line by line.**

<!-- run:058-09 -->
```python
import math

xs = [0.0, 1.0, 3.0]
ps = [1 / 2, 1 / 3, 1 / 6]
mean = sum(x * p for x, p in zip(xs, ps))
zs = [x - mean for x in xs]
a, b = 0.0, 3.0
print("E[X] =", round(mean, 6), "  centred values z:", [round(z, 4) for z in zs], "  range length b - a =", b - a)

def M(t):
    return sum(p * math.exp(t * z) for z, p in zip(zs, ps))

def psi(t):
    return math.log(M(t))

def tilted(t):
    weights = [p * math.exp(t * z) / M(t) for z, p in zip(zs, ps)]
    m = sum(z * w for z, w in zip(zs, weights))
    v = sum(z * z * w for z, w in zip(zs, weights)) - m * m
    return weights, m, v

print("variance bound (b - a)^2 / 4 =", (b - a) ** 2 / 4)
print("    t   weights q_t                 psi'(t)    by difference   psi''(t)   psi(t)    t^2 (b-a)^2 / 8")
h = 1e-5
for t in [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]:
    weights, m, v = tilted(t)
    slope = (psi(t + h) - psi(t - h)) / (2 * h)
    shown = "[" + ", ".join(f"{w:.3f}" for w in weights) + "]"
    print(f"{t:5.1f}   {shown:<26}  {m:8.4f}   {slope:8.4f}        {v:7.4f}   {psi(t):7.4f}   {t * t * (b - a) ** 2 / 8:7.4f}")
```
<!-- out:058-09 -->
```text
E[X] = 0.833333   centred values z: [-0.8333, 0.1667, 2.1667]   range length b - a = 3.0
variance bound (b - a)^2 / 4 = 2.25
    t   weights q_t                 psi'(t)    by difference   psi''(t)   psi(t)    t^2 (b-a)^2 / 8
 -2.0   [0.917, 0.083, 0.001]        -0.7484    -0.7484         0.0823    1.0607    4.5000
 -1.0   [0.792, 0.194, 0.013]        -0.5995    -0.5995         0.2581    0.3728    1.1250
 -0.5   [0.676, 0.273, 0.050]        -0.4090    -0.4090         0.5461    0.1147    0.2812
  0.0   [0.500, 0.333, 0.167]         0.0000     0.0000         1.1389    0.0000    0.0000
  0.5   [0.278, 0.306, 0.416]         0.7199     0.7199         1.6353    0.1692    0.2812
  1.0   [0.105, 0.191, 0.704]         1.4699     1.4699         1.2236    0.7256    1.1250
  2.0   [0.007, 0.035, 0.958]         2.0751     2.0751         0.1961    2.5847    4.5000
```

- `xs`, `ps` are the example law; `zs` are the centred values.
- `M(t)` is the sum `Σ p·exp(t·z)`, and `psi(t)` is its logarithm.
- `tilted(t)` returns the weights `q_t`, their mean `m` and their variance `v`. By the derivation, `m` should equal `ψ′(t)` and `v` should equal `ψ″(t)`.
- `slope = (psi(t + h) - psi(t - h)) / (2 * h)` estimates `ψ′(t)` a second way, with no formula: a central difference (lesson 039), the change in `ψ` over a small step `2h`.

Read the columns. The weights at `t = 0` are `[0.500, 0.333, 0.167]`, the original law. At `t = 2` they are `[0.007, 0.035, 0.958]`: almost all weight has moved to the largest value. At `t = −2`, `[0.917, 0.083, 0.001]`: almost all to the smallest. The column `psi'(t)` (the tilted mean) and the column `by difference` agree to four decimals in every row, which confirms step 4 of move 3. The column `psi''(t)` (the tilted variance) is largest in the row `t = 0.5`, where it is `1.6353`, and never reaches `2.25`. The last two columns are the lemma: `ψ(t)` is below `t²(b−a)²/8` in every row, for example `0.7256` against `1.1250` at `t = 1`, and equal to it only at `t = 0`.

**Picture.** Three panels. Left: the solid curve is `ψ(t)`; the dashed curve is the parabola `t²(b−a)²/8`. They touch at `t = 0` and the parabola is above everywhere else. This is the lemma. Middle: the solid curve is `ψ″(t)`, the variance under the tilted weights; the dashed horizontal line is the ceiling `2.25`. The curve rises to a peak and falls, and stays under the line. This is move 4. Right: the weights `q_t` on the three values for `t = −1`, `0` and `1`, drawn with different hatching. Negative `t` piles weight on `x = 0`; positive `t` piles it on `x = 3`. The three values on the horizontal axis never change. Conclude: the lemma is the statement "a curve whose curvature is at most `K`, which starts at height 0 with slope 0, stays under the parabola `K t²/2`".

![Three panels: psi of t under the parabola t squared times b minus a squared over eight; the second derivative of psi under the horizontal bound 2.25; bar chart of the tilted weights on the values 0, 1 and 3 for t equal to minus one, zero and one](../../figures/058_hoeffding_lemma.png)

**Common mistake.** Forgetting to centre. Without `Z = X − E[X]`, the slope `ψ′(0)` equals `E[X]`, the linear Taylor term does not vanish, and the bound is false as stated. A second mistake is to think tilting changes the range: it changes probabilities only, which is exactly why the same `(b − a)²/4` still applies. A third is to read the lemma as proved for every bounded variable. The section is explicit that the proof given covers variables with finitely many values, where every sum is finite and can be differentiated term by term.

**Why a researcher cares.** The function `ψ` is a log-sum-exp, and the weights `q_t` are a softmax. A **logit** is a real-valued score assigned to an output label before normalization. Logits need not be probabilities or sum to one. Softmax exponentiates these scores and divides each exponential by their sum to obtain probabilities. Three zero logits give three equal probabilities, `exp(0)/(3exp(0)) = 1/3`. For a model with logits `u_z`, `Σ_z exp(u_z)` is the normaliser of the softmax (the softmax probability of `z` is `q_z = exp(u_z)/Σ_y exp(u_y)`), and `L(u) = ln Σ_z exp(u_z)` is its logarithm, the log-normaliser. Its partial derivative with respect to one logit `u_i` is the softmax probability `q_i` (the same step as move 3, item 3). The mean and the variance appear when `L` is moved along one direction `v`: for `f(t) = ln Σ_z exp(u_z + t v_z)`, the first derivative at `t = 0` is the mean `Σ_z v_z q_z` and the second is the variance of `v` under the probabilities `q`, which is never negative. This is exactly move 3 with `z` replaced by `v_z` and the original probabilities replaced by the softmax at `t = 0`. (Check with `u = (1, 0, −1)` and `v = (2, −1, 0.5)`: a central difference gives `f′(0) = 1.13077` and `Σ_z v_z q_z = 1.13077`; `f″(0) = 1.64956` and the variance is `1.64956`.) The cross-entropy loss used to train language models has exactly this structure. Seeing here that "the first derivative of log-sum-exp is a mean, and the second is a variance, hence never negative" explains why that loss is convex in the logits (lesson 048), and the parameter `t` plays the role of an inverse temperature: large `|t|` concentrates the weights on one value, as a low sampling temperature does.

## Independence converts moment bounds into a tail bound

Let X₁,…,X_n be independent finite-valued variables, with a_i≤X_i≤b_i, and set Z_i=X_i−E[X_i]. Identical distributions are not required. Independence of the transformed variables and the product-expectation rule give

```text
E[exp(t Σ_i Z_i)]=∏_i E[exp(tZ_i)]
                ≤ exp(t² V/8),
V=Σ_i (b_i−a_i)².
```

For t>0 and s>0, Markov applied to the positive exponential gives

```text
P(Σ_i Z_i≥s) ≤ exp(−ts) E[exp(tΣ_i Z_i)]
             ≤ exp(−ts+t²V/8).
```

If V>0, the quadratic exponent is minimized at t=4s/V, giving the upper-tail bound exp(−2s²/V). Apply the same argument to −Z_i for the lower tail and use the union bound:

```text
P(|Σ_i Z_i|≥s) ≤ 2 exp(−2s²/V).
```

If V=0, every variable is constant and the centered sum is zero, so the event has probability zero for s>0. Handle that case directly instead of dividing by zero.

For iid finite-valued X_i∈[a,b] with b>a, choose s=nε and V=n(b−a)² to get **Hoeffding's inequality**:

```text
P(|bar_X_n−μ|≥ε) ≤ 2 exp(−2nε²/(b−a)²).
```

This decays exponentially in n for fixed ε. Chebyshev uses weaker moment assumptions and can be looser, but neither bound is guaranteed to be the smallest numerical bound for every parameter value. Both should be capped at one. Neither is usually an exact tail probability.

### Step by step: from the lemma to Hoeffding's inequality, and all three bounds against the truth

This part does three things: it turns the lemma into a probability bound, with the minimisation over `t` written out; it specialises to an average; and it puts Markov, Chebyshev and Hoeffding on one plot beside the exact and the simulated tail probability.

#### Idea 1: the upper-tail bound

**Say it aloud.** Read `∏_i` as "the product over i", the multiplication counterpart of `Σ`. Read `E[exp(t Σ_i Z_i)] = ∏_i E[exp(tZ_i)]` as "the expectation of e to the t times the sum equals the product of the expectations of e to the t Z i". Read `P(Σ_i Z_i ≥ s) ≤ exp(−ts + t²V/8)` as "the probability that the centred sum is at least s is at most e to the power of: minus t s, plus t squared V over eight". Read `2 exp(−2nε²/(b−a)²)` as "two times e to the power of: minus two n epsilon squared, divided by the quantity b minus a, squared". The words "to the power of:" and "the quantity" carry the brackets: without them the first is heard as `e^(−ts) + t²V/8` and the second as `2e^(−2nε²)/(b − a)²`.

**How to think about it.**

1. *What is given and what is wanted?* Given: independent variables, each trapped in its own interval `[a_i, b_i]`. Wanted: a ceiling on the probability that their sum is `s` or more above its mean.
2. *What are the three ingredients?* (a) An exponential of a sum is a product of exponentials. (b) For independent variables, the expectation of a product is the product of the expectations (lesson 054). (c) The lemma bounds each factor.
3. *How does a probability appear?* Through Markov, applied to the positive variable `exp(t × sum)`. For `t > 0` the events `{sum ≥ s}` and `{exp(t·sum) ≥ exp(ts)}` are the same, because `u ↦ exp(tu)` is increasing.
4. *What is free?* The number `t > 0`. The bound holds for every such `t`, so it holds for the `t` that makes it smallest.
5. *What is `V`?* The sum of the squared interval lengths, `V = Σ_i (b_i − a_i)²`. For `n` variables in the same interval, `V = n(b − a)²`.
6. *What is it not saying?* It is an upper bound that holds for every law in those intervals, so for any one law it can be far above the true probability.

**By hand, every step.** Write `S = Σ_i Z_i` for the centred sum.

1. `exp(tS) = exp(tZ₁ + ⋯ + tZ_n) = exp(tZ₁) × ⋯ × exp(tZ_n)`. (`e^(u+v) = e^u e^v`, lesson 014.)
2. `E[exp(tS)] = E[exp(tZ₁)] × ⋯ × E[exp(tZ_n)]`. (Independence: functions of independent variables are independent, and the expectation of a product of independent variables is the product of their expectations.)
3. Each factor is at most `exp(t²(b_i − a_i)²/8)`. (The lemma.) All factors are positive, so the product of the ceilings is a ceiling for the product: `E[exp(tS)] ≤ exp(t²(b₁−a₁)²/8) × ⋯ × exp(t²(b_n−a_n)²/8) = exp(t²V/8)`. (Product of exponentials is the exponential of the sum.)
4. For `t > 0` and `s > 0`: `P(S ≥ s) = P(exp(tS) ≥ exp(ts))`. (Same event.)
5. `P(exp(tS) ≥ exp(ts)) ≤ E[exp(tS)]/exp(ts)`. (Markov with `Z = exp(tS)` and `a = exp(ts)`.)
6. `= exp(−ts)·E[exp(tS)] ≤ exp(−ts)·exp(t²V/8) = exp(−ts + t²V/8)`. (Step 3.)

Now choose `t`. The exponent is `g(t) = −ts + t²V/8`, a quadratic in `t` that opens upward (`V > 0`). The smaller the exponent, the smaller the bound.

1. `g′(t) = −s + 2tV/8 = −s + tV/4`. (Power rule.)
2. Set `g′(t) = 0`: `tV/4 = s`, so `t = 4s/V`. This `t` is positive, as required. (An upward parabola has its minimum where the derivative is zero, lesson 013.)
3. Substitute: `g(4s/V) = −(4s/V)s + (4s/V)²·V/8 = −4s²/V + (16s²/V²)(V/8) = −4s²/V + 2s²/V = −2s²/V`.
4. So `P(S ≥ s) ≤ exp(−2s²/V)`.

The lower tail. Apply the same argument to the variables `−Z_i`. They are independent and centred, and each lies in an interval of the same length, so `P(−S ≥ s) ≤ exp(−2s²/V)`, that is, `P(S ≤ −s) ≤ exp(−2s²/V)`. The event `{|S| ≥ s}` is the union of `{S ≥ s}` and `{S ≤ −s}`. The probability of a union is at most the sum of the probabilities (the union bound, lesson 051). Hence `P(|S| ≥ s) ≤ 2exp(−2s²/V)`.

For an average of `n` iid variables in `[a, b]`:

1. `bar_X_n − μ = S/n`. So `|bar_X_n − μ| ≥ ε` is the same event as `|S| ≥ nε`. Take `s = nε`.
2. `V = n(b − a)²`.
3. `2s²/V = 2n²ε²/(n(b − a)²) = 2nε²/(b − a)²`. (One `n` cancels.)
4. `P(|bar_X_n − μ| ≥ ε) ≤ 2exp(−2nε²/(b − a)²)`.

Numbers: right/wrong marks (`b − a = 1`), `n = 100`, `ε = 1/10`. `2nε² = 2 × 100 × 1/100 = 2`. The bound is `2exp(−2)`. The program prints `0.270671`. Chebyshev at the same `n` and `ε`, with the variance ceiling `1/4`, gave `(1/4)/(100 × 1/100) = 1/4 = 0.25`. So at `n = 100` Chebyshev's number is the smaller one. The section's sentence "neither bound is guaranteed to be the smallest numerical bound for every parameter value" is this observation.

**In Python, line by line.**

<!-- run:058-10 -->
```python
import math

zs = [-0.5, 0.5]
ps = [0.5, 0.5]
t = 0.4
single = sum(p * math.exp(t * z) for z, p in zip(zs, ps))
joint = 0.0
for z1, p1 in zip(zs, ps):
    for z2, p2 in zip(zs, ps):
        joint = joint + p1 * p2 * math.exp(t * (z1 + z2))
print("E[exp(t Z1)] =", round(single, 6), "  product of two =", round(single * single, 6), "  E[exp(t (Z1 + Z2))] by enumeration =", round(joint, 6))
print("Hoeffding lemma bound for one variable, exp(t^2 / 8) =", round(math.exp(t * t / 8), 6))

n, eps = 100, 0.1
s = n * eps
V = n * 1.0
print("n =", n, " s = n * eps =", s, " V = n * (b - a)^2 =", V)
print("    t    exponent -t*s + t^2*V/8    bound exp(exponent)")
for t in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8]:
    exponent = -t * s + t * t * V / 8
    print(f"  {t:.1f}    {exponent:8.4f}                   {math.exp(exponent):.6f}")
best_t = 4 * s / V
print("formula: best t = 4 s / V =", best_t, "  exponent there = -2 s^2 / V =", -2 * s * s / V)
print("one-sided bound exp(-2):", round(math.exp(-2), 6), "  two-sided bound 2 exp(-2):", round(2 * math.exp(-2), 6))
```
<!-- out:058-10 -->
```text
E[exp(t Z1)] = 1.020067   product of two = 1.040536   E[exp(t (Z1 + Z2))] by enumeration = 1.040536
Hoeffding lemma bound for one variable, exp(t^2 / 8) = 1.020201
n = 100  s = n * eps = 10.0  V = n * (b - a)^2 = 100.0
    t    exponent -t*s + t^2*V/8    bound exp(exponent)
  0.1     -0.8750                   0.416862
  0.2     -1.5000                   0.223130
  0.3     -1.8750                   0.153355
  0.4     -2.0000                   0.135335
  0.5     -1.8750                   0.153355
  0.6     -1.5000                   0.223130
  0.8      0.0000                   1.000000
formula: best t = 4 s / V = 0.4   exponent there = -2 s^2 / V = -2.0
one-sided bound exp(-2): 0.135335   two-sided bound 2 exp(-2): 0.270671
```

- The first block checks step 2 of the derivation on the smallest case: two independent centred fair flips, values `−1/2` and `1/2`. `single` is `E[exp(tZ)]` for one of them. `joint` is `E[exp(t(Z₁+Z₂))]`, computed by going through all four pairs of values and multiplying their probabilities.
- The second block fixes `n = 100`, `ε = 0.1` and tabulates the bound `exp(−ts + t²V/8)` for seven values of `t`.
- `best_t = 4 * s / V` is the formula from the minimisation.

The product of two single expectations and the joint expectation agree: `1.040536` both ways. The lemma's ceiling for one variable, `1.020201`, is above the actual `1.020067`. In the table, the exponent falls to `−2.0000` at `t = 0.4` and rises again; at `t = 0.8` the bound is back to `1`, which says nothing. The formula gives `t = 0.4` and `−2s²/V = −2`, in agreement with the table. Every row of the table is a true bound; the row `t = 0.4` is the best one.

**Picture.** The horizontal axis is the free number `t`. The curve is the bound `exp(−ts + t²V/8)` for `n = 100` and `ε = 0.1`. It starts at 1 for `t = 0`, falls to its lowest point `0.1353` at `t = 0.4` (the dot and the dashed vertical line), and climbs back to 1 at `t = 0.8`. The dotted horizontal line at 1 marks where a bound stops saying anything. Conclude: the minimisation over `t` is not a trick; it is choosing the best of a family of true statements.

![The bound exp of minus t s plus t squared V over eight as a function of t for n equal to 100 and epsilon 0.1, a U-shaped curve with minimum 0.1353 at t equal to 0.4](../../figures/058_tail_optimise.png)

#### Idea 2: Markov, Chebyshev and Hoeffding against the truth

**Say it aloud.** "Tail probability" means the probability of the event far from the mean, here `P(|bar_X_n − μ| ≥ ε)`. Say "the exact tail", "the simulated tail" and "an upper bound on the tail" as three different things.

**How to think about it.** For fair coin flips the exact tail can be computed: `bar_X_n` is `k/n` where `k` is binomial, so add the binomial probabilities of every `k` with `|k/n − 1/2| ≥ ε`. Each of the three inequalities gives a ceiling on that same number, from different information:

- **Markov**, applied to the nonnegative variable "distance of the average from `μ`": it uses the mean absolute error `E[distance]` and gives the bound `E[distance]/ε`.
- **Chebyshev**: it uses the variance `σ²` and gives the bound `σ²/(nε²)`.
- **Hoeffding**: it uses the interval `[a, b]` and independence and gives the bound `2exp(−2nε²/(b−a)²)`.

A simulation gives a fourth number: the share of 20,000 simulated records with an error of at least `ε`. It estimates the exact tail and is itself noisy.

**By hand, every step.** One row of the comparison, `n = 100` and `ε = 1/10`, for fair flips.

1. Chebyshev: `(1/4)/(100 × 1/100) = 1/4 = 0.25`.
2. Hoeffding: `2exp(−2 × 100 × 1/100) = 2exp(−2)`, which the previous program printed as `0.270671`.
3. Order of the two: `0.25 < 0.270671`, so Chebyshev's number is smaller here.
4. At `n = 200`: Chebyshev `(1/4)/(200/100) = 1/8 = 0.125`. Hoeffding `2exp(−4)`; the program below prints `0.036631`. Now Hoeffding's is smaller. The order has reversed between `n = 100` and `n = 200`.

**In Python, line by line.**

<!-- run:058-11 -->
```python
import math
from fractions import Fraction
from math import comb

import numpy as np

eps = Fraction(1, 10)
half = Fraction(1, 2)
rng = np.random.default_rng(58)
print("    n     exact  simulated     Markov  Chebyshev  Hoeffding")
for n in [10, 20, 50, 100, 200, 500, 1000]:
    weights = [comb(n, k) for k in range(n + 1)]
    exact = Fraction(sum(w for k, w in enumerate(weights) if abs(Fraction(k, n) - half) >= eps), 2 ** n)
    mean_abs = Fraction(sum(w * abs(Fraction(k, n) - half) for k, w in enumerate(weights)), 2 ** n)
    counts = rng.binomial(n, 0.5, size=20_000)
    simulated = float(np.mean(np.abs(10 * counts - 5 * n) >= n))
    markov = min(1.0, float(mean_abs / eps))
    chebyshev = min(1.0, float(Fraction(1, 4) / (n * eps ** 2)))
    hoeffding = min(1.0, 2 * math.exp(-2 * n * float(eps) ** 2))
    print(f"{n:>5}  {float(exact):.6f}   {simulated:.6f}   {markov:.6f}   {chebyshev:.6f}   {hoeffding:.6f}")
```
<!-- out:058-11 -->
```text
    n     exact  simulated     Markov  Chebyshev  Hoeffding
   10  0.753906   0.753300   1.000000   1.000000   1.000000
   20  0.503445   0.507400   0.880985   1.000000   1.000000
   50  0.202639   0.203250   0.561376   0.500000   0.735759
  100  0.056888   0.056400   0.397946   0.250000   0.270671
  200  0.005685   0.005900   0.281742   0.125000   0.036631
  500  0.000009   0.000050   0.178323   0.050000   0.000091
 1000  0.000000   0.000000   0.126125   0.025000   0.000000
```

- `weights = [comb(n, k) for k in range(n + 1)]` are the binomial counts; dividing by `2 ** n` turns them into probabilities.
- `exact` adds the weights of every `k` with `|k/n − 1/2| ≥ 1/10`, using fractions so that the comparison at the boundary is exact.
- `mean_abs` is `E|bar_X_n − 1/2|`, the weighted average of the distances. Markov's bound is `mean_abs / eps`.
- `counts = rng.binomial(n, 0.5, size=20_000)` simulates 20,000 records. The test `np.abs(10 * counts - 5 * n) >= n` is `|k/n − 1/2| ≥ 1/10` multiplied through by `10n`, so that it is done in whole numbers with no rounding.
- Each bound is capped at one with `min(1.0, …)`.

Read across a row and then down a column. In every row, each of the three bounds is at least the exact value: for `n = 200`, `0.2817`, `0.1250` and `0.0366` against `0.0057`. The simulated column tracks the exact one to about two decimals; at `n = 500` it shows `0.000050`, which is one record in 20,000, while the exact value is `0.000009`: a simulation cannot resolve probabilities much smaller than one over the number of repeats. Down the columns: Markov's bound falls slowly (it behaves like a constant over `√n`), Chebyshev's falls like `1/n`, Hoeffding's falls exponentially. For `n ≤ 20` all are at or near 1. At `n = 50` and `n = 100` Chebyshev's is the smallest of the three. From `n = 200` on Hoeffding's is, and by `n = 1000` it is below one in a million while Chebyshev's is still `0.025`.

**Picture.** One plot, both axes logarithmic. The horizontal axis is `n`; the vertical axis is the probability of an error of at least `0.1`. Find the solid line with circles first: the exact tail. The crosses are the simulated shares, drawn where they are above zero. Up to `n = 200` they sit on the circles. At `n = 500` the cross is far above its circle (`0.000050` against `0.000009`, more than five times higher), because one record in 20,000 is the smallest nonzero share 20,000 records can show; at `n = 1000` the simulation saw no failure and no cross is drawn. The three other lines are the bounds: dotted with triangles for Markov, dashed with squares for Chebyshev, dash-dotted with diamonds for Hoeffding. All three are above the exact line at every `n`. For the smallest `n` the bounds are held at 1 by the cap (Markov at `n = 10`, Chebyshev at `n = 10` and `20`, Hoeffding at `n = 10` and `20`), so those points are flat. Below the cap, Chebyshev's bound is a straight line on these axes (a power of `n`, `1/n`) and Markov's is close to one (it behaves like a constant over `√n` for large `n`, but not exactly), while Hoeffding's bends downward more and more steeply (an exponential), crossing below Chebyshev's between `n = 100` and `n = 200`. Conclude: a bound that uses more information (boundedness and independence, not only a variance) is far sharper for large `n`, and none of the bounds is the truth.

![Markov, Chebyshev and Hoeffding bounds, the exact binomial tail and the simulated share, plotted against n on log-log axes for an error of at least 0.1 in the average of fair coin flips; all bounds lie above the exact curve and the Hoeffding bound drops fastest](../../figures/058_bounds_vs_truth.png)

**Common mistake.** Quoting a bound as if it were the probability: "with 100 examples there is a 27 percent chance of being off by 10 points". The exact figure for fair flips is `5.7` percent. Say "at most 27 percent, by Hoeffding". The second mistake is the belief that the exponential bound is always the better one. The table shows Chebyshev's number smaller at `n = 50` and `n = 100`, and the original text's Translation practice shows the same at `n = 10` for `ε = 3/10`. Compute both and use the smaller: each is a true ceiling, so their minimum is one too. The third mistake is to drop the independence check: step 2 of the derivation is false for dependent variables, and for 1,000 copies of one flip the bound `2exp(−2 × 1000 × 1/16)` is astronomically small while the true probability of an error of `1/4` is one.

**Why a researcher cares.** Hoeffding's inequality is the standard first tool for the question "how far can a measured accuracy be from the true one?". The main tutorial states it for a test set in [NN 3, item 1, "Generalization: a population claim needs a population"](../../../tutorial/00_nn_foundations_3_generalization_and_generative_models.md#generalization) as `Pr(|R̂ − R| ≥ ε) ≤ 2e^(−2nε²)` for zero-one loss, and points to a "concentration prerequisite for the proof"; this lesson is where the course proves it. The assumptions it lists there are sufficient hypotheses used here: independent, bounded observations, and a predictor fixed independently of the test data.

## Turn a tail bound into a declared sample-size choice

For a fixed model's zero/one correctness indicators on iid test examples, μ is its success probability and the sample average is test accuracy. The model and its decision rule must be fixed independently of this test sample. With 0<δ<1 and ε>0, the finite-valued Hoeffding bound is at most δ when

```text
n ≥ ln(2/δ)/(2ε²).
```

For ε=1/20 and δ=1/20, n≥200 ln 40, so n=738 is sufficient. This statement is over possible test samples under the assumed law. It is not a declaration that, after observing a particular sample, a fixed unknown μ has a new 95-percent probability of lying in an interval. Later inference lessons will make coverage statements and Bayesian parameter probabilities distinct.

If M candidate models are fixed independently of the test sample, apply the union bound to their M error events. The predictions of different models on the same example may be dependent; the union bound does not need independence between model-error events. A sufficient sample size for all M empirical accuracies to lie within ε of their own true accuracies, with failure probability at most δ, is

```text
n ≥ ln(2M/δ)/(2ε²).
```

Selecting the best empirical candidate does not invalidate an already-proved simultaneous bound over that fixed collection. It does invalidate pretending that selection from M models was the same experiment as evaluating one prespecified model. An unrestricted adaptive search using test labels is not covered by declaring one final winner afterward. The collection, data dependence, and sampling plan determine which guarantee applies.

Likewise, the fixed-n result does not automatically justify repeatedly peeking and stopping when a desired answer appears. One can sometimes use a union bound over a declared finite collection of sample sizes, but sequentially valid procedures need their own analysis. None of these inequalities repairs distribution shift or dependent duplicated examples.

### Step by step: solving for n, and what the guarantee covers

This part solves Hoeffding's bound for the sample size with every algebra step, reproduces the section's `738` and `1199`, and then runs the experiment behind the section's warning about selecting the best of many models.

#### Idea 1: from a bound to a sample size

**Say it aloud.** Read `n ≥ ln(2/δ)/(2ε²)` as "n at least the natural log of two over delta, divided by two epsilon squared". By meaning: "this many independent test examples are enough for the measured accuracy to be within epsilon of the true accuracy, except with probability at most delta". Say "sufficient", not "necessary": fewer may also do. Read `n ≥ ln(2M/δ)/(2ε²)` as the same with "two M over delta", for `M` models at once. Call `ε` the tolerance (or radius) and `δ` the failure probability.

**How to think about it.**

1. *What is the random object?* The test sample. The statement is made before the sample is drawn: "of all the test samples I could draw, at most a share `δ` give an accuracy off by `ε` or more".
2. *What must be fixed beforehand?* The model, its decision rule, `n`, `ε` and `δ`. "Fixed independently of this test sample" means none of them was chosen by looking at these test examples.
3. *What are the units?* `ε` is in the units of accuracy: `0.05` is five accuracy points. `δ` is a probability. `n` is a count of examples.
4. *How does `n` respond to each input?* `ε` enters as `1/ε²`: half the tolerance costs four times the examples. `δ` enters through a logarithm: ten times fewer failures costs only a fixed additional number of examples.
5. *What is the smallest check?* Put `n = 738` back into `2exp(−2nε²)` and see that the result is at most `0.05`.
6. *What is it not saying?* It is not the statement "given my observed accuracy, the true accuracy is in this interval with 95 percent probability". The true accuracy is a fixed number; the sample is what is random. The section defers that distinction to later lessons, and the main tutorial treats it in [Math 4B, unit 4B.7](../../../tutorial/00_math_foundations_4b_statistics_for_experiments.md#u-interval).

**By hand, every step.** Right/wrong marks lie in `[0, 1]`, so `b − a = 1` and the bound is `2exp(−2nε²)`.

1. Require `2exp(−2nε²) ≤ δ`. (The bound must be at most the accepted failure probability.)
2. Divide by 2: `exp(−2nε²) ≤ δ/2`.
3. Take natural logarithms. `ln` is increasing, so the direction is kept: `−2nε² ≤ ln(δ/2)`.
4. Multiply by `−1`. Multiplying an inequality by a negative number reverses it (lesson 007): `2nε² ≥ −ln(δ/2)`.
5. `−ln(δ/2) = ln(2/δ)`. (`−ln u = ln(1/u)`, lesson 014.) So `2nε² ≥ ln(2/δ)`.
6. Divide by `2ε²`, which is positive: `n ≥ ln(2/δ)/(2ε²)`.

With `ε = 1/20` and `δ = 1/20`:

1. `2/δ = 2 × 20 = 40`.
2. `2ε² = 2 × 1/400 = 1/200`. Dividing by `1/200` is multiplying by 200.
3. `n ≥ 200 ln 40`. The program prints `200 × ln 40 = 737.776`.
4. `n` is a whole number, so round up: `n = 738`.

For `M` fixed models at once. Let `A_j` be the event "model `j`'s measured accuracy is off by at least `ε`". Each has `P(A_j) ≤ 2exp(−2nε²)`. The event "at least one model is off" is the union of the `A_j`.

1. `P(A₁ ∪ ⋯ ∪ A_M) ≤ P(A₁) + ⋯ + P(A_M)`. (Union bound, lesson 051. It needs no independence between the events, which matters because all models are scored on the same examples.)
2. `≤ M × 2exp(−2nε²)`.
3. Require `2M exp(−2nε²) ≤ δ` and repeat the six algebra steps with `2M` in place of `2`: `n ≥ ln(2M/δ)/(2ε²)`.
4. With `M = 10`: `2M/δ = 400`, so `n ≥ 200 ln 400`; the program prints `1198.293`, so `n = 1199`.

**In Python, line by line.**

<!-- run:058-12 -->
```python
import math

def hoeffding_n(eps, delta, models=1):
    return math.ceil(math.log(2 * models / delta) / (2 * eps ** 2))

def chebyshev_n(eps, delta):
    return math.ceil(0.25 / (delta * eps ** 2))

print("200 * ln(40) =", round(200 * math.log(40), 3), "-> n =", hoeffding_n(0.05, 0.05))
print("200 * ln(400) =", round(200 * math.log(400), 3), "-> n for 10 fixed models =", hoeffding_n(0.05, 0.05, models=10))
print("  eps    delta   Hoeffding n   Chebyshev n")
for eps, delta in [(0.10, 0.05), (0.05, 0.05), (0.025, 0.05), (0.01, 0.05), (0.05, 0.005), (0.05, 0.0005)]:
    print(f"{eps:6.3f}  {delta:6.4f}   {hoeffding_n(eps, delta):>9}   {chebyshev_n(eps, delta):>10}")
print("models   Hoeffding n at eps 0.05, delta 0.05")
for models in [1, 10, 100, 1000, 1_000_000]:
    print(f"{models:>7}   {hoeffding_n(0.05, 0.05, models)}")
```
<!-- out:058-12 -->
```text
200 * ln(40) = 737.776 -> n = 738
200 * ln(400) = 1198.293 -> n for 10 fixed models = 1199
  eps    delta   Hoeffding n   Chebyshev n
 0.100  0.0500         185          500
 0.050  0.0500         738         2000
 0.025  0.0500        2952         8000
 0.010  0.0500       18445        50000
 0.050  0.0050        1199        20000
 0.050  0.0005        1659       200000
models   Hoeffding n at eps 0.05, delta 0.05
      1   738
     10   1199
    100   1659
   1000   2120
1000000   3501
```

- `hoeffding_n(eps, delta, models=1)` is the formula, rounded up with `math.ceil`. `models=1` is a default: leave the argument out and one model is assumed.
- `chebyshev_n(eps, delta)` is the Chebyshev sample size with the variance ceiling `1/4`: `0.25/(δε²)`.
- The first table varies `ε` and `δ`. The second varies the number of models.

The first two lines reproduce the section: `738` and `1199`. In the table, halving `ε` from `0.05` to `0.025` multiplies Hoeffding's `n` by four (`738` to `2952`), and one accuracy point (`ε = 0.01`) needs `18445` examples. Dividing `δ` by ten, from `0.05` to `0.005`, raises Hoeffding's `n` from `738` to `1199`, while Chebyshev's goes from `2000` to `20000`. In the second table, each factor of ten in the number of models adds about 460 examples (`738`, `1199`, `1659`, `2120`), and a million fixed models need `3501`, less than five times the requirement for one.

**Picture.** Both axes are logarithmic. The horizontal axis is the tolerance `ε`; the vertical axis is the sufficient number of test examples. The four lines are parallel with slope `−2`: each halving of `ε` moves up by a factor of 4. The solid line is Hoeffding for one fixed model, with the dot at `ε = 0.05`, `n = 738`. The dash-dotted line is ten models and the dotted line a million models: more models shift the line up by a modest factor. The dashed line is Chebyshev for one model; it lies above Hoeffding for ten models. Conclude: precision is expensive (the slope), confidence and the number of prespecified candidates are cheap (the small vertical shifts).

![Sufficient test-set size against tolerance on log-log axes: four parallel lines of slope minus two for Hoeffding with one, ten and a million fixed models and for Chebyshev, with the point epsilon 0.05, n 738 marked](../../figures/058_sample_size.png)

#### Idea 2: selecting a winner is a different experiment

**Say it aloud.** "A simultaneous bound over M candidates" means one statement that covers all `M` measured accuracies at once. "Fixed independently of the test sample" is the condition to say aloud every time. "Selection" means choosing which model to report after seeing the scores.

**How to think about it.** Suppose 50 models all have the same true accuracy, `0.70`. Score each on the same 200 test questions and report the best score. Each individual score is an honest average, centred on `0.70`. The largest of 50 honest averages is not centred on `0.70`: taking a maximum picks out whichever model was luckiest. The one-model guarantee was a statement about a model named in advance. The winner was named by the data. The simultaneous guarantee for all 50 still holds, because it covers every model, whichever one wins.

**By hand, every step.** The two radii for `n = 200` and `δ = 0.05`, solving the bound for `ε` instead of `n`.

1. From `2M exp(−2nε²) = δ`: `exp(−2nε²) = δ/(2M)`, so `2nε² = ln(2M/δ)` and `ε = √(ln(2M/δ)/(2n))`. (Same steps as before, then a square root.)
2. One model: `ε = √(ln(40)/400)`. The program prints `0.096`.
3. Fifty models: `ε = √(ln(2000)/400)`. The program prints `0.1378`.
4. So the honest statement for the best of 50 prespecified models on 200 questions is "every one of the 50 measured accuracies is within `0.138` of its true value, except with probability at most `0.05`". It is wider than `0.096`, and it is the one that is true.

**In Python, line by line.**

<!-- run:058-16 -->
```python
import math
import numpy as np

rng = np.random.default_rng(58)
true_accuracy, n, models, repeats = 0.70, 200, 50, 4000
scores = rng.binomial(n, true_accuracy, size=(repeats, models)) / n
best = scores.max(axis=1)
first = scores[:, 0]
print("one prespecified model: mean observed accuracy", round(float(first.mean()), 4), " share of repeats at 0.75 or more:", round(float(np.mean(first >= 0.75)), 4))
print("best of 50 models:      mean observed accuracy", round(float(best.mean()), 4), " share of repeats at 0.75 or more:", round(float(np.mean(best >= 0.75)), 4))
print("true accuracy of every model:", true_accuracy)

delta = 0.05
one = math.sqrt(math.log(2 / delta) / (2 * n))
all_models = math.sqrt(math.log(2 * models / delta) / (2 * n))
print("Hoeffding radius for one fixed model:", round(one, 4), "  simultaneous radius for 50 fixed models:", round(all_models, 4))
print("share of repeats where the best score is outside the one-model radius:", round(float(np.mean(np.abs(best - true_accuracy) >= one)), 4))
print("share of repeats where any score is outside the simultaneous radius:", round(float(np.mean(np.abs(scores - true_accuracy).max(axis=1) >= all_models)), 4))
```
<!-- out:058-16 -->
```text
one prespecified model: mean observed accuracy 0.7008  share of repeats at 0.75 or more: 0.076
best of 50 models:      mean observed accuracy 0.7712  share of repeats at 0.75 or more: 0.9667
true accuracy of every model: 0.7
Hoeffding radius for one fixed model: 0.096   simultaneous radius for 50 fixed models: 0.1378
share of repeats where the best score is outside the one-model radius: 0.0442
share of repeats where any score is outside the simultaneous radius: 0.0013
```

- `scores = rng.binomial(n, true_accuracy, size=(repeats, models)) / n` is a table with 4,000 rows (repeats of the whole experiment) and 50 columns (models). Each entry is a measured accuracy on 200 questions for a model whose true accuracy is `0.70`. The 50 columns are drawn independently, so the simulation models 50 classifiers whose right/wrong marks are independent of one another, as if each had its own 200 questions. Scores on shared questions can have positive, zero or negative covariance. Their joint law determines the selection effect; independence does not give the largest possible effect. If all scores are identical, selection adds no excess. The simultaneous radius holds regardless of dependence between the model scores: the union bound needs no independence between their error events.
- `best = scores.max(axis=1)` is the winner's score in each repeat. `first = scores[:, 0]` is the score of one model named in advance (column 0).
- The last two lines count how often a score falls outside each radius.

The prespecified model averages `0.7008` and reaches `0.75` in `7.6` percent of repeats. The best of 50 averages `0.7712`, and reaches `0.75` in `96.7` percent of repeats, although no model is better than `0.70`. The winner's score is, on average, seven points too high. The simultaneous radius `0.1378` did its job: some score was outside it in only `0.13` percent of repeats, far below the allowed 5 percent. The line before it shows the best score outside the one-model radius `0.096` in `4.4` percent of repeats. That happens to be under 5 percent here, because Hoeffding's radius is generous for an accuracy of `0.70`; it is not a guarantee, since the one-model bound was never proved for a model chosen by the data. With more models or a smaller test set the winner's score drifts further.

**Picture.** Two histograms over the same horizontal axis, the measured accuracy on 200 questions. The plain bars are the scores of the model named in advance: centred on the dashed vertical line at the true accuracy `0.70`. The hatched bars are the highest score among 50 models: the whole histogram sits to the right, centred near `0.77`, and almost none of it is at or below `0.70`. Conclude: the reported score of a selected winner is biased upward by the selection, even when every single measurement is unbiased.

![Two histograms of measured accuracy: one model chosen before the test, centred on the true accuracy 0.70, and the highest of fifty equally good models, centred near 0.77](../../figures/058_best_of_many.png)

**Common mistake.** Applying the one-model formula to a model chosen with the test set, which is exercise 12. Notice it by asking "at what moment was this model fixed, and had anyone looked at these test examples by then?". The repairs are the ones the section lists: declare the finite set of candidates in advance and use `ln(2M/δ)`; or keep a second, untouched test sample for the final report. A second mistake is repeated peeking: checking the accuracy after every hundred examples and stopping when it looks good is a selection over sample sizes, and the fixed-`n` formula does not cover it. A third is to forget what `n` counts: duplicated examples and a test set drawn from a different population than deployment violate the assumptions, and no value of `n` in the formula repairs that.

**Why a researcher cares.** Hyperparameter search, checkpoint selection and leaderboard submissions are all "best of `M`" experiments. This is why practice keeps three splits: training data to fit, validation data to choose, and test data touched once to report. The repository's own demo of this bound is in `code/nn/nn3.py`: the entry `'hoeffding_radius_n1000': math.sqrt(math.log(40)/2000)` on line 79 is step 1 above with `M = 1`, `n = 1000`, `δ = 0.05`. The main tutorial's [Chapter 61, section 61.2](../../../tutorial/61_eval_and_test_infrastructure.md) uses the same radius, in the form `w√(log(2/α)/(2n))` for scores in an interval of width `w`, to decide whether a new model may be released, and its section 61.7 splits the failure probability over several looks at the data with a union bound, the technique of step 1 for `M` models.

## Summable failure probabilities give an almost-sure conclusion

An event occurs **almost surely** when it has probability one. A sequence Y_n converges **almost surely** to Y when the set of outcomes on which its numerical values converge to Y has probability one. This is a statement about entire sample paths, stronger in form than controlling one error probability at each n.

We need a simple event theorem. Suppose Σ_{n≥1}P(A_n)<∞. Let B_N=∪_{n≥N}A_n, the event that at least one failure occurs from N onward. The countable union bound follows from the finite bound and continuity from below, so

```text
P(B_N) ≤ Σ_{n≥N}P(A_n) → 0.
```

The event that infinitely many A_n occur is ∩_N B_N. The B_N decrease, so probability continuity from above gives probability zero to that intersection. Thus, almost surely, only finitely many A_n occur. This is the **first Borel–Cantelli lemma**, proved here without requiring the A_n to be independent.

Now assume an iid sequence of finite-valued variables in [a,b], b>a. For any fixed ε>0, Hoeffding makes the sum of the failure probabilities `P(|bar_X_n−μ|≥ε)` finite: it is bounded by a geometric series with ratio exp(−2ε²/(b−a)²)<1. Hence, almost surely, only finitely many such errors occur.

Apply this separately to the countable thresholds ε=1,1/2,1/3,… . Each has a probability-zero exceptional event. Their countable union still has probability zero. Outside that union, for every m the average is eventually within 1/m of μ. Given any ε>0, choose m with 1/m<ε; this is precisely convergence of the average to μ along that path.

We have proved the **strong law of large numbers for iid finite-valued bounded variables**. If a=b, the variables are constant and the result is immediate. We have not proved every version of the strong law for arbitrary integrable variables. Nor does almost-sure convergence mean every logically describable infinite record obeys the limit. For Bernoulli trials with 0<p<1, the event of all first n successes has probability pⁿ; its decreasing intersection, the event of all successes forever, has probability zero.

Almost-sure convergence implies convergence in probability: for a fixed ε, the events of at least one error ≥ε after N decrease to a probability-zero event when convergence holds almost surely. Their probabilities tend to zero and bound every later individual error probability. This argument explains the implication without confusing the two quantifier orders.

### Step by step: from "unlikely at each n" to "eventually never"

This part separates the two kinds of convergence, proves the Borel–Cantelli step with the series written out, and then watches 300 records to see each one have a last failure: a last `n` at which its error is at least the tolerance.

**Say it aloud.** Read "almost surely" as "with probability one". Read `Σ_{n≥1}P(A_n)<∞` as "the sum of the probabilities of the events A n, over all n, is finite". Read `B_N=∪_{n≥N}A_n` as "B sub N is the union of the A n for n at least N": the event that at least one failure happens at step `N` or later. Read `∩_N B_N` as "the intersection over all N of B N": the event that, however far out you go, a failure still lies ahead, which is the same as "infinitely many failures". A **sample path** is one whole infinite record `X₁, X₂, X₃, …`, and with it the whole sequence of running averages. Say "Borel–Cantelli" as "bo-REL kan-TELL-ee".

**How to think about it.**

1. *What is the difference between the two laws?* The weak law looks at one `n` at a time: for each `n`, the share of records that are in error at that `n` is small. The strong law looks at one record at a time: for (almost) every record, the errors stop for good after some point. The order of "for every record" and "for every large n" is swapped.
2. *Why is the second stronger in form?* A record could, in principle, be in error at rare, ever more widely spaced times for ever. At each single `n` few records would be in error (the weak law is satisfied), yet no record would ever settle. The strong law rules this out.
3. *What is the tool?* If the failure probabilities are small enough that their sum is finite, then the chance of any failure at all after step `N` is at most the tail of that sum, which shrinks to zero as `N` grows.
4. *Why does Chebyshev not suffice here?* Its bound is `σ²/(nε²)`, a constant times `1/n`, and the sum of `1/n` over all `n` is infinite (the harmonic series, lesson 037). Hoeffding's bound is a constant times `rⁿ` with `r < 1`, a geometric series, whose sum is finite (lesson 015). This is one place where the exponential bound is needed and the polynomial one fails.
5. *What is the smallest example?* Fair flips, `ε = 1/10`, worked below.
6. *What is it not saying?* "Probability one" is not "every conceivable record". The record of heads for ever is conceivable and has probability zero. The theorem also gives no single `N` that works for all records: each record has its own last failure time.

**By hand, every step.** The event theorem first.

1. Suppose `Σ_{n≥1}P(A_n)` is a finite number. Then the tail sums `Σ_{n≥N}P(A_n)` tend to zero as `N` grows. (A convergent series: the part not yet added shrinks to zero; lesson 037.)
2. `P(B_N) = P(A_N ∪ A_{N+1} ∪ ⋯) ≤ Σ_{n≥N}P(A_n)`. (Union bound for countably many events, lesson 051.)
3. The events `B_N` decrease: `B_1 ⊇ B_2 ⊇ ⋯`, because "a failure at step 2 or later" implies "a failure at step 1 or later". (Fewer steps to choose from.)
4. The event "infinitely many `A_n` occur" is contained in every `B_N`, so its probability is at most `P(B_N)` for every `N`. (A smaller event has a smaller or equal probability.)
5. A fixed number that is at most a sequence tending to zero, and that is not negative, is zero. So `P(infinitely many A_n occur) = 0`.

Now the series for fair flips with `ε = 1/10`. `A_n` is the event `|bar_X_n − 1/2| ≥ 1/10`.

1. Hoeffding: `P(A_n) ≤ 2exp(−2n/100) = 2rⁿ` with `r = exp(−2/100) = exp(−0.02)`. The program prints `r = 0.980199`. (`exp(−cn) = (exp(−c))ⁿ`.)
2. Geometric series (lesson 015): `Σ_{n≥1} rⁿ = r/(1 − r)` when `0 < r < 1`.
3. So `Σ_{n≥1}P(A_n) ≤ 2r/(1 − r)`, which the program prints as `99.003`. The number is far above 1, and that does not matter: the lemma needs the sum to be finite, not small.
4. The tail from `N` on: `Σ_{n≥N} 2rⁿ = 2r^N/(1 − r)`. For `N = 300` the program prints `0.250362`; for `N = 500`, `0.004586`.
5. Reading of step 4: the probability that a record of fair flips has any error of at least `1/10` at step 500 or later is at most `0.0046`.

Then the countable family of tolerances. The argument above gives, for the tolerance `1/m`, an exceptional event `E_m` of probability zero outside which the errors of size `1/m` stop. The union `E_1 ∪ E_2 ∪ ⋯` has probability at most `0 + 0 + ⋯ = 0` (union bound again; this is where "countable" is used). Outside that union, for every `m` the running average is eventually within `1/m` of `μ`. Given any `ε > 0`, pick a whole number `m > 1/ε`; then `1/m < ε` and the average is eventually within `ε`. That is the definition of a limit (lesson 037), for that path.

**In Python, line by line.**

<!-- run:058-15 -->
```python
import math
import numpy as np

eps = 0.1
ratio = math.exp(-2 * eps ** 2)
print("ratio of the geometric series:", round(ratio, 6))
print("sum over all n of 2 * ratio**n =", round(2 * ratio / (1 - ratio), 3))
for start in [1, 100, 300, 500, 1000]:
    tail = 2 * ratio ** start / (1 - ratio)
    print(f"sum of the bounds from n = {start:<5} onward: {tail:.6f}")

rng = np.random.default_rng(58)
flips = rng.random((300, 5000)) < 0.5
n = np.arange(1, 5001)
counts = np.cumsum(flips, axis=1)
failure = np.abs(10 * counts - 5 * n) >= n
last = []
for row in failure:
    where = np.nonzero(row)[0]
    last.append(int(where[-1]) + 1 if len(where) else 0)
last = np.array(last)
print("records:", len(last), "  observations in each:", failure.shape[1])
print("records with no failure at all:", int(np.sum(last == 0)))
print("largest n at which any record had an error of at least 0.1:", int(last.max()))
print("records with a failure after n = 300:", int(np.sum(last > 300)), "  after n = 500:", int(np.sum(last > 500)))
print("median of the last failure time:", int(np.median(last)))
```
<!-- out:058-15 -->
```text
ratio of the geometric series: 0.980199
sum over all n of 2 * ratio**n = 99.003
sum of the bounds from n = 1     onward: 99.003333
sum of the bounds from n = 100   onward: 13.669315
sum of the bounds from n = 300   onward: 0.250362
sum of the bounds from n = 500   onward: 0.004586
sum of the bounds from n = 1000  onward: 0.000000
records: 300   observations in each: 5000
records with no failure at all: 0
largest n at which any record had an error of at least 0.1: 215
records with a failure after n = 300: 0   after n = 500: 0
median of the last failure time: 28
```

- The first block computes the ratio `r`, the whole sum and five tail sums by the geometric-series formula.
- `flips = rng.random((300, 5000)) < 0.5` makes 300 records of 5,000 fair flips. `counts = np.cumsum(flips, axis=1)` is the running number of heads in each record.
- `failure = np.abs(10 * counts - 5 * n) >= n` is the test `|counts/n − 1/2| ≥ 1/10`, multiplied through by `10n` so that it is done in whole numbers.
- For each record, `np.nonzero(row)[0]` lists the positions where a failure occurred; the last one, plus 1 because Python counts from zero, is the record's last failure time. A record with no failure gets 0.

Every one of the 300 records has at least one failure (with one flip the average is 0 or 1, an error of `1/2`). The median record's last failure, the last `n` at which it is on or outside the band `1/2 ± 0.1`, is at `n = 28`; from `n = 29` on it stays strictly inside, as far as the simulation goes. The latest last failure among all 300 is at `n = 215`. No record fails after `n = 300`, in line with the tail bound `0.25` on the probability of that for one record, and none after `n = 500`. A simulation of 5,000 flips cannot show "for ever"; it shows the pattern the theorem asserts: failures, then a last one, then none.

**Picture.** Left panel: four records' running averages on a logarithmic `n` axis, with different line styles, and the band `1/2 ± 0.1` between the two dashed lines. Each triangle marks the last time that record is on or outside the band. To the right of its triangle, each record stays inside. Right panel: a histogram of the last failure time (the last `n` on or outside the band) over all 300 records, also on a logarithmic axis. Most last failures happen before `n = 100`; the dashed vertical line marks the latest, `n = 215`. Conclude: almost-sure convergence is a statement about each path having a last failure, and the last-failure time differs from path to path.

![Left: four running averages with a band of half-width 0.1 around one half and a triangle at the last time each record is on or outside the band. Right: histogram of that last failure time for 300 records, the latest at n equal to 215](../../figures/058_last_failure.png)

**Common mistake.** Treating "probability zero" as "impossible" and "probability one" as "every record". The section's own example is the repair: the record of successes for ever is a perfectly describable record, and its probability is the limit of `pⁿ`, which is zero. A second mistake is to merge the two laws: "the average converges" can mean convergence in probability (a statement about each `n`) or almost-sure convergence (a statement about each path). Say which. A third is to believe that the strong law tells you when to stop: it promises a last failure and gives no way to recognise it from inside one record.

**Why a researcher cares.** The strong law is the licence for a habit every practitioner has: running one long simulation, or one long evaluation, and trusting where its running average settles. Monte Carlo estimates of an expected loss, of a gradient or of an integral are all single long paths, and the statement "this path converges to the right value, with probability one" is the strong law. The weak law alone would only say that at each fixed length most paths are close. The main tutorial's [Math 4, "Monte Carlo"](../../../tutorial/00_math_foundations_4_probability_statistics_information.md#monte_carlo) estimates an expectation by such an average of iid draws. The caution from this section carries over: the theorem proved here assumes iid, bounded, finite-valued observations. Successive training losses depend on shared, changing weights, so they need not be independent or identically distributed. Boundedness and the number of possible values are separate questions. For example, zero-one loss averaged over a fixed set of `m` examples belongs to `{0, 1/m, 2/m, …, 1}`, even when successive losses are dependent.

## Mental model

A concentration inequality limits the probability weight assigned to a deviation. It does not force an observed trajectory to move smoothly toward its mean. Independence can let averaging reduce variability; boundedness permits stronger exponential bounds. Summing sufficiently small failure probabilities controls what happens infinitely often. Every conclusion remains conditional on the sampling model and the finite- or infinite-sequence assumptions stated.

## Speaking the language

Read P(|bar_X_n−μ|≥ε)≤δ as “the probability of an average error at least epsilon is at most delta.” Say “a sufficient sample size,” “fixed independently of the test sample,” “a simultaneous bound over M candidates,” and “convergence on a probability-one set of paths.” Distinguish an exact binomial tail, an upper bound on it, an asymptotic convergence theorem, and a claim about one observed record.

**A correction to the text above.** The first reading, "the probability of an average error at least epsilon", can be heard as the average of the individual errors, `(1/n) Σ |X_i − μ|`. That is a different quantity: for fair coin flips every individual error `|X_i − 1/2|` is exactly `1/2`, so their average is `1/2` for every `n`, while the error of the sample average, `|bar_X_n − 1/2|`, shrinks toward 0 (snippet 058-06). Read `P(|bar_X_n−μ|≥ε)≤δ` as "the probability that the error of the sample average is at least epsilon is at most delta".

## Translation practice

For iid Bernoulli(1/2) observations, compute the exact probability of an average error at least 3/10 and compare it with both bounds. The calculation sums a finite binomial law; it does not simulate trials. Predict the exact fractions and bound ordering before execution.

```python
from fractions import Fraction as F
from math import comb, exp

epsilon = F(3, 10)
for count in (10, 20):
    exact = sum((F(comb(count, successes), 2**count)
                 for successes in range(count+1)
                 if abs(F(successes, count)-F(1, 2)) >= epsilon), F(0))
    chebyshev = min(F(1), F(1, 4)/(count*epsilon**2))
    hoeffding = min(1.0, 2*exp(-2*count*float(epsilon**2)))
    print(count, exact, chebyshev, f"{hoeffding:.6f}")
```

Expected output:

```text
10 7/64 5/18 0.330598
20 1549/131072 5/36 0.054647
```

At n=10, this Chebyshev bound is smaller than this Hoeffding bound, even though Hoeffding decays faster as n grows. At n=20 their order reverses. Neither equals the exact probability. The code keeps event membership exact with `Fraction` before converting the exponential bound to a displayed float. Repair “the inequality says our observed error is below epsilon”: it bounds the probability of failure across samples, not a deterministic error in the realized sample.

## Exercises

1. A nonnegative variable has mean three. What does Markov imply about P(Z≥12)? Why can the same argument fail for a signed variable with mean three?
2. A variable has mean two and variance nine. Bound P(|X−2|≥6). Which distribution family was assumed?
3. Iid observations have variance at most four. Using Chebyshev, give a sufficient integer sample size for average error at least 1/2 to have probability at most 1/20.
4. Let every X_i equal the same Bernoulli(1/2) variable. Calculate Var(bar_X_n) and P(|bar_X_n−1/2|≥1/4). Which weak-law hypothesis fails?
5. Prove Var(X)≤(b−a)²/4 for a bounded finite-valued variable without assuming a uniform distribution.
6. In the logarithmic moment proof, explain why ψ″(t) is a variance and why the original range length still bounds it after the weights change.
7. Independent finite-valued variables satisfy X_i∈[−1,1], each with the same mean μ. For ε>0 and 0<δ<1, give a Hoeffding bound for their average's error at least ε, and a sufficient sample size for failure probability at most δ.
8. For one prespecified binary classifier, find the sufficient Hoeffding sample size at ε=1/20, δ=1/20. If there are ten fixed candidates and a simultaneous guarantee is required, how does the answer change?
9. Explain why exact tail 7/64, Chebyshev bound 5/18, and Hoeffding bound about 0.330598 at n=10 are consistent. Does an exponential-in-n bound have to be smaller at every n?
10. Prove that if Σ_nP(A_n)<∞, infinitely many A_n occur with probability zero. Was independence of these failure events needed?
11. Why does proving eventual accuracy separately for thresholds 1/m suffice for almost-sure convergence? Why use a countable collection rather than claiming an arbitrary uncountable union of null events has probability zero?
12. A researcher tunes a classifier repeatedly using one test set, then applies the one-prespecified-model sample-size formula to the winner. Identify the unsupported step. Also identify a sampling flaw that a larger nominal n cannot fix by these formulas alone.

## Worked solutions

1. P(Z≥12)≤3/12=1/4. For a signed variable, negative values can cancel positive contributions in E[Z], so Z≥12·1_{Z≥12} need not hold on the complement. The nonnegative premise is part of the proof.
2. Chebyshev gives at most 9/36=1/4. No named family was assumed, only the stated finite mean and variance.
3. Require 4/[n(1/2)²]≤1/20, giving n≥320. This uses a valid population-variance upper bound, not an unverified substitution of a sample variance.
4. The average equals that one Bernoulli variable, so its variance remains 1/4 and the indicated error probability is one. Identical laws hold, but independence fails. Repetition has not created additional independent information.
5. Set c=(a+b)/2. Expanding shows Var(X)=E[(X−c)²]−(E[X]−c)²≤E[(X−c)²]. Since every squared deviation from c is at most (b−a)²/4, its weighted average is too.
6. Normalized weights q_t(z)=p(z)exp(tz)/M(t) sum to one, and differentiation gives ψ″=Σz²q_t−(Σzq_t)². This is the variance under those weights. Tilting changes weights but adds no new possible values, so the same range-length bound applies.
7. Each range length is two, so V=4n. Setting s=nε gives probability at most 2exp(−nε²/2), capped at one. A sufficient sample size is n≥2ln(2/δ)/ε². The finite-valued hypothesis used in this lesson's proof must also hold; boundedness alone is not the full stated theorem here.
8. For one model, n≥200ln40, so 738 suffices. For ten fixed candidates, n≥200ln400, so 1199 suffices. The simultaneous guarantee uses a union bound; it does not assume the models' errors are mutually independent.
9. The exact probability is about 0.109375, below both upper bounds. A smaller Chebyshev value at this n violates no theorem. Asymptotic decay rate does not determine the ordering at every finite n or the constants multiplying it.
10. Set B_N=∪_{n≥N}A_n. Its probability is at most the tail sum, which tends to zero. The B_N decrease to the event of infinitely many occurrences, so continuity from above gives probability zero. The proof uses no independence of the A_n.
11. Outside the countable union of exceptional null events, each threshold 1/m is eventually respected. For any positive ε choose m with 1/m<ε, giving the definition of convergence. Probability axioms control countable unions; replacing the countable family with an arbitrary uncountable family would require a different argument and need not preserve probability zero.
12. The final model depends on the test data, so it was not fixed independently of that sample as the one-model bound requires. A prespecified finite candidate collection can instead receive the stated simultaneous bound; an unrestricted adaptive search needs further analysis or an independent evaluation sample. Duplicated/dependent examples or a changed deployment distribution also violate the assumptions, regardless of a large recorded row count.

**A correction to the text above.** Solution 9 says "The exact probability is about 0.109375". The value is exact, not approximate: `7/64 = 109375/1000000 = 0.109375`, because `64 = 2⁶` divides `10⁶ = 2⁶ × 5⁶` and `7 × 5⁶ = 7 × 15625 = 109375`. Only the Hoeffding value `0.330598` in the same exercise is rounded.

## Checkpoint

Derive each inequality from its preceding assumptions and specify when its bound is informative. Prove the finite-variance weak law, then reconstruct the finite-valued exponential argument and its strong-law consequence. Explain why model selection and sampling design are part of the probability claim, and why these results do not yet provide a central limit theorem or a general inference procedure.

The checkpoint concerns the proved results above. The added [CLT part below](#step-by-step-the-central-limit-theorem-stated-and-tested) supplies the theorem's statement and numerical tests. It does not derive the theorem from these inequalities.

Use the [probability-core assessment](../../assessments/06_probability_core.md) to test the cumulative assumptions and derivations of this stage.

[Previous lesson](057_continuous_laws_densities_and_transformations.md) · [Next main lesson](../07_scientific_python/059_iterators_generators_and_batching.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

When a result is an average, or a claim rests on one, ask these in order.

1. What is one independent unit here: a test question, a document, a seed, a user? How many of those are there, as opposed to rows?
2. Is the quantity bounded (a right/wrong mark, a score in a fixed range), or can it be arbitrarily large (a loss, a latency)? Bounded allows Hoeffding. Unbounded with a known finite variance allows Chebyshev. Neither known: no guarantee from this lesson.
3. Was everything that defines the measurement (model, prompt, scoring rule, sample size, the tolerance) fixed before these data were looked at? If a choice was made using the data, how many candidates were there?
4. Is the number I am looking at an exact probability, an upper bound, a simulated estimate, or a property of one record? Say which.
5. What tolerance `ε` matters for the decision, and what failure probability `δ` is acceptable? Write both down before computing `n`.
6. Does the claimed difference exceed the noise? Compare it with `σ/√n` for the relevant unit, and for a difference of two independent averages (individual-observation standard deviations `σ₁`, `σ₂`, sample sizes `n₁`, `n₂`; the averages have standard deviations `σ₁/√n₁`, `σ₂/√n₂`) with `√(σ₁²/n₁ + σ₂²/n₂)`. If the two averages come from the same test questions or paired seeds, do not assume they are independent: `Var(bar_A − bar_B) = Var(bar_A) + Var(bar_B) − 2 Cov(bar_A, bar_B)`, and the paired analysis of the next subsection is the right one.
7. If the answer depends on "the average settles", is it a statement about most records at a given `n` (weak law) or about this one long record (strong law)?
8. What would make the assumptions false here: duplicates, shared data order between seeds, a test set from a different population, peeking?

### Where this lives in real systems

- **Evaluation gates.** The repository's demo dictionary in `code/nn/nn3.py` (line 79) stores `'hoeffding_radius_n1000': math.sqrt(math.log(40)/2000)`: the radius `√(ln(2/δ)/(2n))` at `n = 1000`, `δ = 0.05`. Problem 5 below recomputes it. The main tutorial's [Chapter 61, section 61.2](../../../tutorial/61_eval_and_test_infrastructure.md) builds a release gate from the same radius and calls the bound "deliberately conservative"; this lesson measures how conservative.
- **Generalisation from a test set.** [NN 3, item 1](../../../tutorial/00_nn_foundations_3_generalization_and_generative_models.md#generalization) states Hoeffding's bound for a predictor "fixed independently of iid test observations" and warns that it "does not apply unchanged to unbounded cross-entropy or shifted data". Those are this lesson's hypotheses: bounded, independent, fixed in advance.
- **Standard errors in results tables.** [Math 4B, unit 4B.6](../../../tutorial/00_math_foundations_4b_statistics_for_experiments.md#u-standard-error) (the standard error `s/√n` over seeds) and [unit 4B.9](../../../tutorial/00_math_foundations_4b_statistics_for_experiments.md#u-proportion) (the standard error `√(p̂(1−p̂)/n)` of an accuracy over questions) are the first section's `σ/√n` with the unknown `σ` estimated from the data.
- **Minibatch training.** A minibatch gradient is the average of per-example gradients over the batch. By the first section, its noise falls like one over the square root of the batch size, when the examples in the batch are drawn independently.
- **Monte Carlo.** [Math 4, item 33](../../../tutorial/00_math_foundations_4_probability_statistics_information.md#monte_carlo) estimates an expectation by an average of iid draws and states its variance as `Var(f(X))/n`, the first section's formula.

### Step by step: the central limit theorem, stated and tested

The first section gave the mean and variance of an average. Those two numbers describe its centre and spread. They do not specify its whole law. We now ask what shape remains when we subtract the centre and divide by the spread. This part supplies the theorem needed by the planning formulas immediately after it. The same theorem appears in [Math 4, item 20](../../../tutorial/00_math_foundations_4_probability_statistics_information.md#clt).

#### Idea 1: the law of a standardized average

For this part, take iid observations with common mean `μ` and common variance `0 < σ² < ∞`. These assumptions give `Var(bar_X_n) = σ²/n`, as proved in the first section. Zero covariance between distinct observations with these same moments would suffice for that variance identity; the CLT stated next assumes full independence and identical laws.

**Say it aloud.** A **standardized average** is an average with its population mean subtracted, then divided by its own standard deviation. Read `Z_n = (bar_X_n − μ)/(σ/√n)` as “Z sub n equals the quantity X bar sub n minus mu, divided by the quantity sigma over root n.” By meaning: “measure the error of the average in units of the average's standard deviation.” Do not say “divide by the variance,” or “divide by the standard deviation of one observation.” Those are different denominators.

The **law** of a random variable assigns probabilities to events, such as being at or below a threshold. Thus “the law of the standardized average” gives probabilities such as `P(Z_n ≤ z)` across repetitions of the whole experiment. For a discrete law we can list the probabilities of its possible values. For a law with a density, each individual value has probability zero; interval probabilities describe its spread. One record gives one realized value of `Z_n`. It does not give a law. The **standard error** of an average is the standard deviation of that random average: under the assumptions above, `SE = σ/√n`. In this part `μ` and `σ` are known properties of our model, not estimates from a record.

**How to think about it.** Fix a model and a positive integer `n`. Draw `n` observations and average them. Repeat that entire procedure. Each repetition supplies another point from the law of `bar_X_n`. Subtracting `μ` centres those possible averages at zero. Dividing by their standard deviation rescales their spread to one. Both numerator and denominator have the units of an observation, so `Z_n` has no unit. The standardization is defined only when `0 < σ² < ∞`.

Start with the lesson's right/wrong marks, but set `p = 1/2` so that every fraction is small. Four independent fair marks give an average whose standard deviation is `1/4`. Multiplying its error by four produces `Z_4`. This changes the horizontal coordinates of its law; the probability on each coordinate stays the same.

**By hand, every step.** Use the concrete record `(1, 1, 1, 0)` first.

1. `μ = p = 1/2`. (Mean of a Bernoulli mark, lesson 056.)
2. `1 − p = 1/2`. (Subtract from one.)
3. `σ² = (1/2)(1/2) = 1/4`. (Bernoulli variance.)
4. `Var(bar_X_4) = (1/4)/4 = 1/16`. (The independent-average variance formula proved earlier in this lesson.)
5. `SE = √(1/16) = 1/4`. (Definition of standard deviation; take the positive root.)
6. The record contains `1 + 1 + 1 + 0 = 3` successes. (Add.)
7. Its realized average is `3/4`. (Divide the sum by four.)
8. Its error is `3/4 − 1/2 = 1/4`. (Subtract the model mean.)
9. Its standardized error is `(1/4)/(1/4) = 1`. (Divide by the average's standard deviation.)

Check by the sum route. The sum has mean `4 × (1/2) = 2`. Its variance is `4 × (1/4) = 1`, so its standard deviation is `1`. Its standardized error is `(3 − 2)/1 = 1`. Both routes agree.

Now obtain the whole law instead of one record. Let `K` count successes. For four fair marks each of the `2⁴ = 16` records has probability `1/16`. The count probabilities are `comb(4,k)/16`, by lesson 056. For each count, first divide by four, then subtract `1/2`, then divide by `1/4`:

| `k` | average `k/4` | error `k/4 − 1/2` | standardized error | probability |
|---|---|---|---|---|
| 0 | 0 | −1/2 | −2 | 1/16 |
| 1 | 1/4 | −1/4 | −1 | 4/16 |
| 2 | 1/2 | 0 | 0 | 6/16 |
| 3 | 3/4 | 1/4 | 1 | 4/16 |
| 4 | 1 | 1/2 | 2 | 1/16 |

Check the table independently: the five masses sum to `16/16 = 1`; paired terms at opposite values cancel in the mean. For the mean square, multiply each squared standardized value by its record count, then divide by 16: `((−2)² × 1 + (−1)² × 4 + 0² × 6 + 1² × 4 + 2² × 1)/16 = (4 + 4 + 0 + 4 + 4)/16 = 16/16 = 1`. This is the variance because the mean is zero.

**In Python, line by line.** This is plain Python with exact fractions. Predict the standardized value of the record before running.

[run here]

<!-- run:058-23 -->
```python
from fractions import Fraction as F
from math import comb

n, p = 4, F(1, 2)
var_x = p * (1 - p)
var_average = var_x / n
sd_average = F(1, 4)
assert sd_average ** 2 == var_average
print("mean:", p, "Var(X):", var_x, "Var(average):", var_average, "sd(average):", sd_average)
law = {}
for k in range(n + 1):
    average = F(k, n)
    z = (average - p) / sd_average
    mass = F(comb(n, k), 2 ** n)
    law[z] = mass
    print("k =", k, "average =", average, "Z_4 =", z, "probability =", mass)
print("total mass:", sum(law.values()))
print("E[Z_4]:", sum(z * q for z, q in law.items()))
print("Var(Z_4):", sum(z * z * q for z, q in law.items()))
record_average = F(sum([1, 1, 1, 0]), n)
print("one record: average", record_average, "standardized", (record_average - p) / sd_average)
print("wrong: divide by sd of one flip:", (record_average - p) / F(1, 2))
```
<!-- out:058-23 -->
```text
mean: 1/2 Var(X): 1/4 Var(average): 1/16 sd(average): 1/4
k = 0 average = 0 Z_4 = -2 probability = 1/16
k = 1 average = 1/4 Z_4 = -1 probability = 1/4
k = 2 average = 1/2 Z_4 = 0 probability = 3/8
k = 3 average = 3/4 Z_4 = 1 probability = 1/4
k = 4 average = 1 Z_4 = 2 probability = 1/16
total mass: 1
E[Z_4]: 0
Var(Z_4): 1
one record: average 3/4 standardized 1
wrong: divide by sd of one flip: 1/2
```

- `n, p` fix the count and the law. `var_x` is the variance of one mark. `var_average` divides that variance by `n`.
- `sd_average` stores the exact square root in this example. The assertion checks its square against `var_average`.
- `law = {}` starts a dictionary from standardized values to probabilities.
- The loop visits every possible count. `average`, `z`, and `mass` hold the average, standardized-error and probability columns of the hand calculation. The error column is computed as `average - p` inside the expression for `z`. Say `z = (average - p) / sd_average` as “subtract the centre, then divide by the spread of the average.”
- `law[z] = mass` records each probability. The next three prints check total mass, mean and variance by summation over the law.
- `record_average` uses only the chosen record. The last print deliberately divides by `1/2`, the spread of one flip. It prints the wrong standardized value `1/2` instead of `1`.

**Picture.** The top panels show the same five masses before and after standardization. The horizontal axes change from an average to an error in standard-error units. The vertical axes show probability, not density. Match the orange hatched bar for three successes across the two panels: it moves from `3/4` to `1` without changing height. The lower panels compare CDFs; we read those next.

![Top: exact masses of a four-flip average and its standardized version, with three successes highlighted. Bottom: exact standardized binomial CDFs for n equal to 5, 30 and 200 compared with the standard normal CDF](../../figures/058_clt_standardized.png)

**Common mistake.** The wrong result `1/2` above comes from using `σ` where `σ/√n` belongs. It would give a variable with variance `1/n`, still narrowing as `n` grows. Check the denominator by asking “whose standard deviation is this?” The repair is to standardize the random object you are studying: the average.

**Why a researcher cares.** A Transformer benchmark accuracy averages right/wrong marks. The noise in that average differs from the noise in one mark. [Math 4, item 20](../../../tutorial/00_math_foundations_4_probability_statistics_information.md#clt) uses exactly this standardization before constructing a normal error band. Using the wrong spread changes the required test-set size.

#### Idea 2: state the theorem as a limit of distribution functions

**Say it aloud.** Define `F_n(z) = P(Z_n ≤ z)`. Say “F sub n of z is the probability that the standardized average is at most z.” This is a **cumulative distribution function**, or CDF, as in lessons 053 and 057. Its input is a threshold; its output is a probability. Write `Φ(z) = P(Z ≤ z)` for the standard normal CDF, where `Z` has the normal law with mean zero and variance one. Say “capital phi of z.” Lowercase `φ` denotes the normal density; a CDF height is a probability and a density height is not.

The conclusion `lim as n→∞ F_n(z) = Φ(z)` reads “for each fixed real threshold z, F sub n of z tends to capital phi of z as n tends to infinity.” By meaning: the cumulative probabilities of the standardized averages approach those of a standard normal variable. Do not read it as “one sample turns into a normal curve” or “Z sub n tends to zero.”

**How to think about it.** **The iid central limit theorem [from docs, stated here, not proved]:** let `X₁, X₂, …` be an infinite sequence of real-valued random variables on one probability space. Assume:

1. They are **independent**: every finite collection is mutually independent. Independence of pairs alone is not the hypothesis of this theorem.
2. They are **identically distributed**: every observation has the same law, and that law stays fixed as `n` grows.
3. Their common mean `μ = E[X_i]` is finite and their common variance satisfies `0 < σ² = E[(X_i − μ)²] < ∞`. The strict positivity permits division by `σ`. Finiteness supplies the scale used by this theorem.

Then, with `Z_n = (bar_X_n − μ)/(σ/√n)`,

```text
for every real z:     lim as n→∞ P(Z_n ≤ z) = Φ(z).
```

This conclusion is called **convergence in distribution**. It concerns a sequence of CDFs. The input law can be discrete, continuous, or mixed. The [statement in Pishro-Nik, §7.1.2](https://www.probabilitycourse.com/chapter7/7_1_2_central_limit_theorem.php) gives these conditions and this CDF conclusion. [MIT lecture 19, slides 3–5](https://ocw.mit.edu/courses/res-6-012-introduction-to-probability-spring-2018/e813264f9fc161fe2146e0cf552d75c4_MITRES_6_012S18_L19AS.pdf) also separates the CDF statement from stronger assertions about densities or masses.

The theorem is **stated and tested, not proved** in this lesson. A proof for every finite-variance law needs tools the course does not teach before this point, such as characteristic functions and a theorem connecting their limits to CDF limits. A characteristic function is a transform that encodes a law through expectations of complex exponentials; that description names the missing tool, not a prerequisite for using the statement. No earlier lesson provides that proof. The finite exponential sums used to prove Hoeffding's lemma do not supply it for arbitrary finite-variance laws. We therefore give no pretend proof by a histogram or by matching two moments.

**By hand, every step.** First see why the four-flip calculation is compatible with this statement.

1. `Z_4 ≤ 0` includes counts `k = 0, 1, 2`. (Read the table.)
2. Add their record counts: `1 + 4 + 6 = 11`. (Addition.)
3. Divide by the total: `F_4(0) = 11/16`. (Probability of equally likely records.)
4. `Φ(0) = 1/2`. (Symmetry of the standard normal density and total area one.)
5. `11/16 − 1/2 = 3/16`. (Subtract with denominator 16.) The finite-`n` CDF differs from the limiting CDF.

Check by another route: the law is symmetric, and `P(Z_4 = 0) = 6/16 = 3/8`. Half the remaining mass is below zero. Thus `P(Z_4 ≤ 0) = (1 − 3/8)/2 + 3/8 = 11/16`.

Now justify the scaling for general `n`, using only the results already proved:

1. `E[bar_X_n − μ] = E[bar_X_n] − μ`. (Linearity.)
2. This equals `μ − μ = 0`. (Mean formula.)
3. Divide by the positive constant `σ/√n`: `E[Z_n] = 0`. (Constant factor in expectation.)
4. Subtracting a constant does not change variance, so `Var(bar_X_n − μ) = σ²/n`. (Variance translation rule.)
5. Dividing by `σ/√n` divides variance by `(σ/√n)² = σ²/n`. (Variance scaling rule.)
6. Therefore `Var(Z_n) = (σ²/n)/(σ²/n) = 1`. (Cancel a nonzero factor.)

The table of `Z_4` checks these identities by enumeration. These steps prove its mean and variance, not its limiting shape. Many laws have mean zero and variance one.

**In Python, line by line.** This checks two CDF heights and the zero-variance boundary. The next idea explains the `erf` calculation inherited from lesson 057.

[run here]

<!-- run:058-24 -->
```python
from fractions import Fraction as F
from math import comb, erf, sqrt

def Phi(z):
    return (1 + erf(z / sqrt(2))) / 2

law = {k - 2: F(comb(4, k), 16) for k in range(5)}
for threshold in (0, 1):
    exact = sum(q for z, q in law.items() if z <= threshold)
    print("z =", threshold, "F_4(z) =", exact, "Phi(z) =", f"{Phi(threshold):.6f}")
print("mass at zero:", law[0], "standard normal mass at zero:", 0)
try:
    constant_standardized = (1.0 - 1.0) / sqrt(0.0 / 4)
except ZeroDivisionError as error:
    print(type(error).__name__ + ":", error)
```
<!-- out:058-24 -->
```text
z = 0 F_4(z) = 11/16 Phi(z) = 0.500000
z = 1 F_4(z) = 15/16 Phi(z) = 0.841345
mass at zero: 3/8 standard normal mass at zero: 0
ZeroDivisionError: float division by zero
```

- `Phi` implements the normal CDF. Its return value is an approximate floating point evaluation, not an exact rational probability.
- `law` rebuilds the four-flip distribution. The comprehension uses `k - 2`, which equals the standardized error from the table.
- For each `threshold`, `exact` adds precisely the masses at or below it. The two columns compare CDFs at the same threshold.
- `law[0]` is a point mass. A standard normal variable has zero mass at any single point. A discrete `Z_n` need not have a density for its CDF to converge.
- The `try` block attempts to standardize a constant with variance zero. It catches and prints the division error. The mathematical repair is to report a constant average, not to apply this positive-variance theorem.

**Picture.** Return to the lower panels of the previous figure. Each horizontal axis is the fixed threshold `z`; each vertical axis is `P(Z_n ≤ z)`. The blue staircase is the exact binomial CDF and the black dashed curve is `Φ`. Increasing `n` makes the staircase a closer match in these panels. The statement is about these heights. It does not equate a probability mass with a density height.

**Common mistake.** “Mean zero and variance one imply standard normal.” The computed `F_4(0) = 11/16`, instead of `1/2`, refutes that claim. So does its mass `3/8` at zero. The repair is to separate the identities for moments, which hold for every `n`, from the extra limiting theorem.

**Why a researcher cares.** [Math 4, item 20](../../../tutorial/00_math_foundations_4_probability_statistics_information.md#clt) uses the limit to motivate an approximate coverage statement across possible evaluations. It cannot turn the one score you observed into a probability distribution for a fixed unknown accuracy. The planning calculation below keeps the population parameters fixed and varies the sampled test set.

#### Idea 3: obtain 1.96 and 0.84 from the normal CDF

**Say it aloud.** For `0 < q < 1`, the **q-quantile** of a continuous, strictly increasing CDF `F` is the threshold `z_q` satisfying `F(z_q) = q`. Here `F = Φ`, the standard normal CDF. Say “the q quantile is the point with probability q to its left.” It is a location, not a probability. For `c ≥ 0`, read `P(−c ≤ Z ≤ c) = 2Φ(c) − 1` as “the probability in the central interval from minus c to c equals twice capital phi of c minus one.” Do not say “phi of c is the central probability”: it includes everything to the left of `c`, including the left tail.

**How to think about it.** A central probability of `0.95` leaves `0.05` outside. Symmetry splits that into `0.025` on either side. The right endpoint therefore has `0.975` to its left. Its quantile rounds to `1.96`. The other number, `0.84`, rounds the quantile with `0.80` to its left. Neither is a universal multiplier for every law.

Python's [`math.erf` documentation](https://docs.python.org/3.13/library/math.html#math.erf) supplies `Φ(z) = (1 + erf(z/√2))/2`. The **error function** `erf(u)`, defined in [NIST DLMF §7.2.1](https://dlmf.nist.gov/7.2.E1), is the scaled integral `(2/√π) ∫ from 0 to u of exp(−t²) dt`; it is a function name, not an error message. The library evaluates it numerically. We derive the relation to the normal CDF, then invert that CDF by repeatedly halving a bracket.

**By hand, every step.** First derive the error-function formula. Keep the threshold `z` fixed; use `x` for the integration variable.

1. `Φ(z) = 1/2 + ∫₀ᶻ (1/√(2π)) exp(−x²/2) dx`. (Split the normal CDF integral at zero; symmetry puts half the area to the left of zero.)
2. Substitute `t = x/√2`, so `x = √2 t`. (Change of variable, lesson 044.)
3. Differentiate: `dx = √2 dt`. (Constant scaling.)
4. The lower endpoint `x = 0` becomes `t = 0`; the upper endpoint `x = z` becomes `t = z/√2`. (Substitute each endpoint.)
5. The exponent becomes `−(√2 t)²/2 = −t²`. (Square and cancel two.)
6. The coefficient becomes `√2/√(2π) = 1/√π`. (Cancel the square-root factor.) Thus the integral equals `(1/√π) ∫₀^{z/√2} exp(−t²) dt`.
7. This is `(1/2) erf(z/√2)`. (The defining coefficient of `erf` is `2/√π`.)
8. Substitute into step 1: `Φ(z) = 1/2 + (1/2) erf(z/√2) = (1 + erf(z/√2))/2`. (Factor out one half.)

The `1/2` is the area left of zero, not an arbitrary offset. For negative `z`, the integral from zero to `z` is negative, so the same formula subtracts area from one half.

Now the central area, using CDF subtraction and symmetry.

1. For `c ≥ 0`, `P(−c ≤ Z ≤ c) = Φ(c) − Φ(−c)`. (The endpoints are in order; subtract CDFs; endpoints have zero mass.)
2. `Φ(−c) = 1 − Φ(c)`. (Reflect the normal density about zero.)
3. Substitute: `Φ(c) − (1 − Φ(c))`. (Use step 2.)
4. Expand: `2Φ(c) − 1`. (Distributive law.)
5. Set `2Φ(c) − 1 = 0.95`. (Desired central area.)
6. Add one: `2Φ(c) = 1.95`. (Preserve equality.)
7. Divide by two: `Φ(c) = 0.975`. (Preserve equality.)

We can also compute the central area directly with `erf`. For `c ≥ 0`, substitute the CDF formula: `2Φ(c) − 1 = 2 × (1 + erf(c/√2))/2 − 1 = (1 + erf(c/√2)) − 1 = erf(c/√2)`. This is the expression used in Idea 6. If `c < 0`, the interval event is empty and its probability is zero; the formula above does not apply. Likewise a finite standard normal quantile requires `0 < q < 1`: the CDF approaches zero and one only at infinite endpoints.

Now evaluate the candidates. The next run supplies the intermediate values; keep full precision in code and use the displayed values only to check the arithmetic.

1. At `z = 1.96`, divide by `√2`: `u ≈ 1.385929`.
2. Evaluate the special function: `erf(u) ≈ 0.950004`.
3. Add one: `1 + erf(u) ≈ 1.950004`.
4. Divide by two: `Φ(1.96) ≈ 0.975002`.
5. Double this CDF value: approximately `1.950004`.
6. Subtract one: the central probability is approximately `0.950004`.
7. At `z = 0.84`, divide by `√2`: `u ≈ 0.593970`.
8. Evaluate `erf(u) ≈ 0.599092`.
9. Add one: approximately `1.599092`.
10. Divide by two: `Φ(0.84) ≈ 0.799546`.

Check by a different route: solve `Φ(z) = q` numerically instead of guessing `z`. Start with `lo = 0`, `hi = 3`, whose CDF values bracket both targets. Take their midpoint. If its CDF is below `q`, replace `lo` by the midpoint; otherwise replace `hi`. Monotonicity keeps the desired point in the bracket. Repeat. The code obtains `1.959964` and `0.841621` to six decimals. Their two-decimal versions are the planning constants.

**In Python, line by line.**

[run here]

<!-- run:058-25 -->
```python
import math

def Phi(z):
    return (1 + math.erf(z / math.sqrt(2))) / 2

def quantile(q):
    lo, hi = 0.0, 3.0
    assert Phi(lo) < q < Phi(hi)
    for _ in range(40):
        mid = (lo + hi) / 2
        if Phi(mid) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2

for z in (1.96, 0.84):
    u = z / math.sqrt(2)
    e = math.erf(u)
    print(f"z={z:.2f}: z/sqrt(2)={u:.6f}, erf={e:.6f}, Phi={Phi(z):.6f}")
print(f"central area at 1.96: {Phi(1.96) - Phi(-1.96):.6f}")
print(f"wrong central area (one CDF value): {Phi(1.96):.6f}")
for q in (0.975, 0.8):
    z = quantile(q)
    print(f"q={q:.3f}: quantile={z:.6f}, CDF error < 1e-10: {abs(Phi(z) - q) < 1e-10}")
print(f"P(Z > -0.84): {1 - Phi(-0.84):.6f}")
```
<!-- out:058-25 -->
```text
z=1.96: z/sqrt(2)=1.385929, erf=0.950004, Phi=0.975002
z=0.84: z/sqrt(2)=0.593970, erf=0.599092, Phi=0.799546
central area at 1.96: 0.950004
wrong central area (one CDF value): 0.975002
q=0.975: quantile=1.959964, CDF error < 1e-10: True
q=0.800: quantile=0.841621, CDF error < 1e-10: True
P(Z > -0.84): 0.799546
```

- `Phi` divides its input by `sqrt(2)`, calls `erf`, adds one, then halves the result.
- `quantile(q)` keeps two endpoints around the desired CDF height. The assertion checks that the initial bracket contains the target.
- Each iteration computes one midpoint and replaces the appropriate endpoint. Forty halvings are a chosen numerical procedure, not a theorem about sample size.
- The first loop prints each intermediate value in the hand computation. The next two prints distinguish a central area from one CDF value.
- The last loop checks the recovered quantiles by putting them back into `Phi`. It prints whether the CDF error is below `1e-10`, rather than exposing tiny processor-dependent residuals.
- The final print computes `P(Z > −0.84)` by the complement rule, `1 − Φ(−0.84)`. Compare it with the earlier `Φ(0.84)` output: both round to `0.799546`, as symmetry predicts. This is why the later detection calculation adds `0.84` to its threshold `1.96`.

**Picture.** The left panel shades the central normal area between `−1.96` and `1.96`. The right shades the area to the left of `0.84`. Horizontal axes are standardized values; vertical axes are densities. The hatching marks areas, not heights. The two panels show different events even though both use the same normal law.

![Standard normal density with its central area between minus 1.96 and 1.96 shaded on the left, and its cumulative area below 0.84 shaded on the right](../../figures/058_clt_normal_areas.png)

**Common mistake.** The wrong central probability printed above is `0.975002`. That is `P(Z ≤ 1.96)`, with the left tail included. The repair is to subtract `Φ(−1.96)`. Also keep `≈`: `0.84` is rounded and its CDF is `0.799546`, not exactly `0.80`.

**Why a researcher cares.** The next planning formulas use these locations to turn a standard error into a target radius or detection probability. [Math 4B's power unit](../../../tutorial/00_math_foundations_4b_statistics_for_experiments.md#u-power) concerns the same experimental-design question. The constants describe normal areas; using them for a Transformer evaluation needs an argument that its standardized average is well approximated by that law.

#### Idea 4: compare exact binomial probabilities, then simulate three laws

**Say it aloud.** Read `P(|Z_n| ≤ 1.96)` as “the probability that the standardized error lies within one point nine six of zero.” Read `P(Z_n ≥ 3)` as “the right-tail probability at or beyond three standard errors.” Say “exact binomial probability” for the rational sums below and “normal approximation” for the CDF calculation. Do not call a simulated fraction exact.

**How to think about it.** Test the central event and a tail event separately. Fix `p` while increasing `n` through `5, 30, 200`. Then repeat for another `p`. With `p = 1/20`, successes are rare and the law is **skewed**: its long side points toward the infrequent positive counts. A central match may hide a poor tail match. We keep every binomial mass and every event comparison exact, converting to a decimal only for display. We use the direct normal approximation, with no adjustment to account for the gaps between integer counts.

**By hand, every step.** For fair marks at `n = 5`:

1. The sum `K` has mean `5 × (1/2) = 5/2`. (Add means.)
2. Its variance is `5 × (1/4) = 5/4`. (Add independent variances.)
3. Start with the average: `Z_5 = (K/5 − 1/2)/√((1/4)/5) = (K/5 − 1/2)/√(1/20)`. (Definition of standardization.)
4. Multiply numerator and denominator by five: `Z_5 = (K − 5/2)/(5√(1/20))`. (Multiplying a fraction by `5/5` preserves its value.)
5. `5√(1/20) = √(25/20) = √(5/4)`. (Bring the positive factor inside the square root.) This is the standard deviation of the sum from step 2.
6. The central event is `|(K − 5/2)/√(5/4)| ≤ 49/25`. (Write `1.96` as an exact fraction.)
7. Multiply by the positive denominator: `|K − 5/2| ≤ (49/25)√(5/4)`. (Preserve the inequality.)
8. Square both nonnegative sides: `(K − 5/2)² ≤ (49/25)²(5/4)`. (Equivalent event.)
9. Evaluate the right side: `(49/25)²(5/4) = (2401/625)(5/4) = 2401/500 = 4.802`. (Square, multiply, then cancel a factor of five.)
10. Check every possible count against this cutoff:

| `k` | `k − 5/2` | `(k − 5/2)²` | At most `4.802`? |
|---|---|---|---|
| 0 | −5/2 | `25/4 = 6.25` | No |
| 1 | −3/2 | `9/4 = 2.25` | Yes |
| 2 | −1/2 | `1/4 = 0.25` | Yes |
| 3 | 1/2 | `1/4 = 0.25` | Yes |
| 4 | 3/2 | `9/4 = 2.25` | Yes |
| 5 | 5/2 | `25/4 = 6.25` | No |

11. The passing counts are `1, 2, 3, 4`. Add their numbers of records: `5 + 10 + 10 + 5 = 30`. (Binomial counts.)
12. Divide by `2⁵ = 32`: the probability is `30/32 = 15/16`. (Equally likely records.)

Check by complement: only all failures and all successes are outside, each with probability `1/32`. Thus the answer is `1 − 2/32 = 15/16`. The normal central probability is approximately `0.950004`; the exact fraction is `0.937500` as a decimal. The difference is approximation error, not simulation noise.

For general `p`, the same arithmetic uses `K − np` and `np(1−p)`. The binomial mass of `k` is `comb(n,k) p^k (1−p)^(n−k)`. The tail event `Z_n ≥ 3` is equivalent to **both** `K−np ≥ 0` and `(K−np)² ≥ 9np(1−p)`. Keeping the sign condition prevents squaring from adding the left tail.

**In Python, line by line.** Predict which setting will have the largest relative tail error before running this exact calculation.

[run here]

<!-- run:058-26 -->
```python
from fractions import Fraction as F
from math import comb, erf, sqrt

def Phi(z):
    return (1 + erf(z / sqrt(2))) / 2

normal_centre = Phi(1.96) - Phi(-1.96)
normal_tail = 1 - Phi(3)
print(f"normal central={normal_centre:.6f}, normal right tail={normal_tail:.6f}")
print("p     n   exact central   abs central error   exact right tail   tail/normal   total mass")
for p in (F(1, 2), F(1, 20)):
    for n in (5, 30, 200):
        masses = [comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n + 1)]
        variance_sum = n * p * (1 - p)
        central = F(0)
        tail = F(0)
        for k, mass in enumerate(masses):
            centred_sum = k - n * p
            if centred_sum ** 2 <= F(49, 25) ** 2 * variance_sum:
                central += mass
            if centred_sum >= 0 and centred_sum ** 2 >= 9 * variance_sum:
                tail += mass
        assert sum(masses) == 1
        central_error = abs(float(central) - normal_centre)
        print(f"{str(p):<4} {n:>3}   {float(central):.6f}        {central_error:.6f}            {float(tail):.6f}           {float(tail) / normal_tail:5.2f}         {sum(masses)}")
        if n == 5:
            print("  exact fractions:", central, tail)
```
<!-- out:058-26 -->
```text
normal central=0.950004, normal right tail=0.001350
p     n   exact central   abs central error   exact right tail   tail/normal   total mass
1/2    5   0.937500        0.012504            0.000000            0.00         1
  exact fractions: 15/16 0
1/2   30   0.957226        0.007222            0.000715            0.53         1
1/2  200   0.944034        0.005970            0.001140            0.84         1
1/20   5   0.977407        0.027403            0.022593           16.74         1
  exact fractions: 390963/400000 9037/400000
1/20  30   0.939228        0.010776            0.003282            2.43         1
1/20 200   0.967152        0.017148            0.002665            1.97         1
```

- `F` is a short name for `Fraction`; `p` and every binomial mass are exact rational numbers.
- `normal_centre` and `normal_tail` are the two fixed normal probabilities. They do not depend on `n`.
- The outer loop selects the Bernoulli law; the inner loop changes sample size within that law.
- `masses` lists the entire count distribution. `variance_sum` is the variance of `K`, so standardizing `K` gives the same variable as standardizing `K/n`.
- The two `if` statements implement the squared comparisons derived above. No floating point square root decides whether a count belongs to an event.
- `central` and `tail` accumulate exact probabilities. The assertion checks total mass. At `n = 5` the program also prints the exact fractions, so the decimal column is visibly a display of rational arithmetic.
- `central_error` subtracts the unrounded normal probability from the exact central probability converted to a float, then takes the absolute value. The printed error is rounded to six decimal places; it measures closeness regardless of which probability is larger.
- `tail/normal` compares probabilities of the same right-tail event. A value near one is agreement; a large value means the normal estimate is too small.

For `p = 1/20`, `n = 5`, the tail is approximately `0.022593`, about `16.74` times the normal estimate. At `n = 200` the ratio is still about `1.97`. The central approximation need not improve at every increase of `n`: for `p = 1/20`, its absolute error rises from approximately `0.010776` at `n = 30` to `0.017148` at `n = 200`. These are six-decimal displays of errors computed before rounding. For fair marks, the errors instead decrease across all three sizes: approximately `0.012504`, `0.007222`, `0.005970`. Switching from above the normal probability to below it does not by itself mean the approximation worsened. Which integer counts fall in the interval changes with `n`.

Now test laws with quite different shapes. Lesson 057 derived mean `1/2` and variance `1/12` for `Uniform(0,1)`, and mean and variance `1` for an exponential variable of rate `1`. Lesson 056 gave mean `3/10` and variance `21/100` for `Bernoulli(3/10)`. Each meets the stated CLT hypotheses when sampled independently. The exponential observations remain skewed and the Bernoulli observations remain zero or one, however many observations we average.

The simulation uses NumPy. A table of shape `(repeats, n)` contains one independent record per row. `.mean(axis=1)` averages across the observations in each row. Comparing the resulting standardized values with a threshold gives one `True` or `False` per record. The mean of those Boolean values is the fraction of records that passed. This previews only the array operations needed here; the scientific-Python lessons follow next.

Why use `20_003` repeats instead of `20_000`? A simulated share is an integer count divided by `repeats`. With 20,000 repeats it can land exactly halfway between two three-decimal displays: `10010/20000 = 0.5005`. A tiny floating point change could then change the printed rounding. An odd denominator such as `20_003` cannot equal such a halfway value, which has the form `(2j+1)/2000` for an integer `j`. Primality is not needed. The Cauchy run below uses `5003` for the same reason. The `1e-8` check measures distance from a rounding boundary; it does not bound simulation noise or prove that every processor will generate identical samples.

[run here]

<!-- run:058-27 -->
```python
import math
import numpy as np

def Phi(z):
    return (1 + math.erf(z / math.sqrt(2))) / 2

rng = np.random.default_rng(580)
repeats = 20_003
rounding_margins = []
print(f"normal targets: F(1)={Phi(1):.3f}, central={Phi(1.96) - Phi(-1.96):.3f}")
print("law          n   share Z_n <= 1   share |Z_n| <= 1.96")
for name, mu, variance in (("uniform", 0.5, 1 / 12), ("exponential", 1.0, 1.0), ("Bernoulli", 0.3, 0.21)):
    for n in (5, 30, 200):
        if name == "uniform":
            draws = rng.uniform(0.0, 1.0, size=(repeats, n))
        elif name == "exponential":
            draws = rng.exponential(scale=1.0, size=(repeats, n))
        else:
            draws = rng.binomial(1, 0.3, size=(repeats, n))
        averages = draws.mean(axis=1)
        z = (averages - mu) / math.sqrt(variance / n)
        shares = [float(np.mean(z <= 1)), float(np.mean(np.abs(z) <= 1.96))]
        for share in shares:
            rounding_margins.append(abs(share - (math.floor(1000 * share) + 0.5) / 1000))
        print(f"{name:<11} {n:>3}        {shares[0]:.3f}                {shares[1]:.3f}")
print("every share is > 1e-8 from a three-decimal rounding boundary:", min(rounding_margins) > 1e-8)
```
<!-- out:058-27 -->
```text
normal targets: F(1)=0.841, central=0.950
law          n   share Z_n <= 1   share |Z_n| <= 1.96
uniform       5        0.836                0.952
uniform      30        0.841                0.951
uniform     200        0.843                0.952
exponential   5        0.846                0.956
exponential  30        0.842                0.952
exponential 200        0.841                0.950
Bernoulli     5        0.838                0.969
Bernoulli    30        0.841                0.930
Bernoulli   200        0.843                0.949
every share is > 1e-8 from a three-decimal rounding boundary: True
```

- `default_rng(580)` fixes the generator. `repeats` counts experiments, not observations within one experiment.
- The tuple for each law supplies its population `mu` and `variance`. The sampler branch creates the table. `exponential(scale=1.0)` takes the reciprocal of the rate; the [NumPy documentation](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.exponential.html) specifies that convention. `binomial(1, 0.3)` gives individual Bernoulli marks.
- `averages = draws.mean(axis=1)` gives one average per row. `z` subtracts the population mean and divides by `sqrt(variance/n)` entry by entry.
- `shares` estimates a CDF height and a central probability. Its values are rounded to three decimals. For each value the distance to the nearest three-decimal rounding boundary is measured by `rounding_margins`; the final line confirms that every distance exceeds `1e-8`. This is a numerical display check, not a bound on sampling error.
- `floor(1000 * share) + 0.5` locates the halfway point between the two adjacent three-decimal displays. Dividing by `1000` puts it back in probability units.

At `n = 200`, all three measured CDF heights at `1` are near `0.841`, and the central fractions are near `0.950`. The finite simulation checks those events at those sizes. It proves neither the theorem nor a uniform accuracy guarantee over every threshold. More repeats reduce simulation noise; increasing `n` changes the actual law of the average. Those are different experiments.

**Picture.** Each row belongs to one input law, and the columns increase `n`. The horizontal axis is the standardized threshold; the vertical axis is cumulative probability. The solid coloured curve is the empirical CDF: the fraction of simulated standardized means at or below each threshold. The black dashed curve is the standard normal CDF. Look at the exponential row near zero and the jumps in the Bernoulli row at small `n`. These features become less pronounced in the displayed larger samples. This picture tests the CDF conclusion directly, without mistaking a mass for a density.

![Nine CDF panels: standardized means of uniform, exponential and Bernoulli variables at sample sizes 5, 30 and 200, compared with the dashed standard normal CDF](../../figures/058_clt_three_laws.png)

**Common mistake.** Claiming “the approximation is good because the central area looks right.” The exact rare-success tail differs by a factor `1.97` even at `n = 200`. The repair is to test the event your decision actually uses. Likewise, increasing the number of simulated repeats cannot repair an inaccurate normal approximation at a fixed `n`.

**Why a researcher cares.** [Math 4, item 20](../../../tutorial/00_math_foundations_4_probability_statistics_information.md#clt) checks a normal band for a Bernoulli average and observes imperfect coverage. Rare errors in a Transformer evaluation are Bernoulli events with a small probability. A normal approximation suitable near the middle of a score distribution can misrepresent the chance of a rare failure.

#### Idea 5: no finite-sample rate, and a failure without finite variance

**Say it aloud.** A **rate of approach** would bound how far `F_n(z)` is from `Φ(z)` as a function of `n`, under specified assumptions. Say “the CLT gives a limit; this statement supplies no rate.” Do not say “thirty observations are enough.” A **tail** here means values far from the centre, where probabilities are small. An error small in absolute probability can be large relative to the tail probability itself.

**How to think about it.** Small `n`, a skewed law and a tail event all call for checking the approximation, as the exact table did. Even finite variance does not supply one universal sample-size cutoff or accuracy tolerance through this theorem alone. We state no quantitative bound on the CDF error as a function of `n` here. Also, the CDF conclusion fixes `z` first. A decision threshold that moves farther into the standardized tail as `n` grows requires its own analysis; the displayed limit alone does not give a relative-error guarantee there.

Drop the finite-moment condition entirely. The **standard Cauchy law** has density `f(x) = 1/[π(1+x²)]` on the real line. Its centre of symmetry is zero, but it has no finite mean or variance. [NIST's Cauchy reference](https://www.itl.nist.gov/div898/handbook/eda/section3/eda3663.htm) gives the density, CDF and undefined moments. We cannot form the CLT's `μ` and `σ` for it.

A stronger fact explains the experiment: an average of independent standard Cauchy variables has the **same standard Cauchy law for every positive integer n**. This is stated here from [Siegrist's Cauchy chapter, “Related Distributions”](https://www.randomservices.org/random/special/Cauchy.html), not proved here; its proof uses characteristic functions. Thus these averages do not concentrate at zero or at any other fixed value. The missing hypothesis can invalidate the conclusion. This is a counterexample, not a claim that every law with infinite variance behaves in exactly this way.

**By hand, every step.** Check why symmetry cannot provide a Cauchy mean.

1. For `x ≥ 1`, `1 + x² ≤ 2x²`. (Replace `1` by the larger `x²`.)
2. Take positive reciprocals: `1/(1+x²) ≥ 1/(2x²)`. (Reciprocation reverses the inequality.)
3. Multiply by `x/π > 0`: `x f(x) ≥ 1/(2πx)`. (Preserve the inequality.)
4. Integrate from `1` to `R`: `∫ x f(x) dx ≥ ln(R)/(2π)`. (Monotonicity of integration and the antiderivative of `1/x`.)
5. Let `R` grow. The lower bound diverges. (The logarithm is unbounded.)
6. Reflection gives an infinite absolute contribution on the negative side too. (Symmetry.) Positive and negative infinite parts cannot cancel to define an expectation, by lesson 057's expectation convention.
7. For the second moment, multiply the inequality in step 2 by `x²/π`: `x² f(x) ≥ 1/(2π)` for `x ≥ 1`.
8. The integral of this positive constant from `1` to `R` is `(R−1)/(2π)`, which diverges. (Integrate; then take the limit.) A finite second moment is absent too.

For an independent check of what the spread should look like, use the CDF `F(x) = 1/2 + arctan(x)/π`. `arctan` is the inverse tangent with values between `−π/2` and `π/2`. Verify the connection to the density before using its values:

1. Let `y = arctan(x)`, so `tan(y) = x`. (Inverse definition.)
2. Differentiate: `(1 + tan²(y)) y′ = 1`. (Tangent derivative and chain rule.)
3. Substitute `tan(y) = x`, then divide by `1 + x² > 0`: `y′ = 1/(1 + x²)`.
4. Thus `F′(x) = (1/π)/(1 + x²) = f(x)`. (Constant and scaling rules.)
5. As `x` tends to negative or positive infinity, `arctan(x)` tends to `−π/2` or `π/2`, respectively. Thus `F` tends to zero or one. (Limits of the inverse tangent.) Together with step 4, this recovers the density's cumulative integral.
6. `tan(π/4) = 1` and `π/4` lies in the inverse's range, so `arctan(1) = π/4`. (Equal sine and cosine at this angle.) Therefore `F(1) = 1/2 + 1/4 = 3/4`.
7. Odd symmetry gives `arctan(−1) = −π/4`, so `F(−1) = 1/2 − 1/4 = 1/4`.
8. Subtract: `P(|X| ≤ 1) = F(1) − F(−1) = 3/4 − 1/4 = 1/2`. (CDF subtraction; there are no endpoint masses.)

The stated same-law property makes this probability `1/2` for the average too, for every `n`. This checks a probability without inventing a nonexistent variance. Python calls the inverse tangent [`math.atan`](https://docs.python.org/3.13/library/math.html#math.atan); its output angle is in radians.

**In Python, line by line.** Predict whether the fraction inside `[-1,1]` will approach one. The sampler's [official documentation](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.standard_cauchy.html) specifies standard Cauchy draws.

[run here]

<!-- run:058-28 -->
```python
import math
import numpy as np

rng = np.random.default_rng(581)
repeats = 5003
rounding_margins = []
print("     n   Cauchy share |average| <= 1")
for n in (1, 5, 30, 200, 2000):
    averages = rng.standard_cauchy(size=(repeats, n)).mean(axis=1)
    share = float(np.mean(np.abs(averages) <= 1))
    rounding_margins.append(abs(share - (math.floor(1000 * share) + 0.5) / 1000))
    print(f"{n:>6}                 {share:.3f}")
path = np.random.default_rng(58).standard_cauchy(10_000)
running = np.cumsum(path) / np.arange(1, len(path) + 1)
print("one Cauchy record, running averages:")
for n in (5, 30, 200, 2000, 10_000):
    value = float(running[n - 1])
    rounding_margins.append(abs(value - (math.floor(100 * value) + 0.5) / 100))
    print(f"n={n:>5}: {value:.2f}")
print("every printed simulation value is > 1e-8 from its rounding boundary:", min(rounding_margins) > 1e-8)
print("Cauchy P(|X| <= 1):", (0.5 + math.atan(1) / math.pi) - (0.5 + math.atan(-1) / math.pi))
```
<!-- out:058-28 -->
```text
     n   Cauchy share |average| <= 1
     1                 0.495
     5                 0.497
    30                 0.497
   200                 0.485
  2000                 0.502
one Cauchy record, running averages:
n=    5: 1.31
n=   30: 0.32
n=  200: 0.10
n= 2000: 1.05
n=10000: 0.27
every printed simulation value is > 1e-8 from its rounding boundary: True
Cauchy P(|X| <= 1): 0.5
```

- Each call to `standard_cauchy` generates independent simulated records of the requested length. `.mean(axis=1)` gives the average of each finite record. Finite arithmetic averages exist even though the population mean does not.
- The first loop counts averages inside `[-1,1]`. It prints a probability estimate rather than a sample standard deviation whose population counterpart does not exist.
- `path` generates one additional record. `cumsum(path)` stores its successive sums; dividing by `arange(1, len(path)+1)` turns them into running averages.
- The second loop prints selected entries of that one path, indexed by `n-1`. It reaches `0.10` at `n=200` and later returns to `1.05` at `n=2000`. An apparent calm interval did not establish convergence.
- The `5003` repeats avoid exact halfway rounding of shares, for the reason given before snippet 058-27. The rounding check uses three decimal places for fractions and two for the path values. Each displayed value is more than `1e-8` from its rounding boundary. The final line checks the CDF subtraction using `math.atan`, Python's name for `arctan`.

The repeated-experiment fractions stay near one half, not one. These finite observations support the stated Cauchy property; they cannot prove a claim about all future `n`. The missing moments and the cited same-law result explain why taking more observations does not repair this example.

**Picture.** The left panel shows several Cauchy running averages against `n` on a logarithmic horizontal axis. The vertical axis uses a symmetric logarithmic scale: it is linear near zero and compresses large positive and negative excursions. This keeps large jumps visible without clipping them. The right panel shows the measured fraction of averages inside `[-1,1]` at each size from the snippet. The horizontal dashed line at one half is the stated exact probability. Compare that persistent width with the earlier fan of Bernoulli averages.

![Cauchy running averages with repeated jumps on the left, and the fraction of Cauchy averages within minus one to one staying near one half as sample size grows on the right](../../figures/058_clt_cauchy.png)

**Common mistake.** Calling zero “the Cauchy mean” because the density is symmetric. The integral comparison shows why the mean is undefined, and the run shows why sample averages do not settle around the symmetry centre. Use “median” or “centre of symmetry” for zero. Do not divide Cauchy averages by a purported population standard error.

**Why a researcher cares.** [Math 4, item 20](../../../tutorial/00_math_foundations_4_probability_statistics_information.md#clt) warns against inferring finite variance from a finite record. A nonempty finite record of finite Transformer losses has a finite mean squared deviation from its average in exact arithmetic. That does not establish a moment assumption for the population of losses. The Bernoulli accuracy model has bounded values; an unbounded loss needs a separate check.

#### Idea 6: separate the CLT, laws of large numbers and concentration

**Say it aloud.** “The weak law controls the probability of a fixed-sized error of the average. The CLT describes the limiting CDF of the error after standardization. A concentration inequality gives an upper bound at each finite sample size.” Do not say “the law of large numbers makes a bell curve.” The strong law, proved above under its bounded finite-valued assumptions, speaks about almost every entire path eventually staying within each fixed tolerance.

**How to think about it.** There are two different rulers. The weak law keeps an error tolerance `ε` fixed in the original units. The CLT keeps a threshold `z` fixed in standard-error units; its corresponding raw error `zσ/√n` shrinks with `n`. Chebyshev and Hoeffding bound error probabilities for every positive integer `n` under their respective hypotheses. They are finite-sample bounds; neither needs a normal approximation.

| Result | Quantity controlled | What it gives here |
|---|---|---|
| Weak law | `P(|bar_X_n−μ| ≥ ε)` for fixed `ε>0` | Limit zero; proved earlier from Chebyshev for the stated discrete finite-variance setting |
| Strong law | The sequence of averages along a sample path | Convergence to `μ` with probability one; proved here for iid bounded finite-valued variables |
| CLT | `P((bar_X_n−μ)/(σ/√n) ≤ z)` for fixed real `z` | Limit `Φ(z)` under iid, finite positive variance; stated and tested here |
| Chebyshev | The fixed-`n` probability of error at least `ε>0` | At most `σ²/(nε²)`, capped at one, for independent (or pairwise uncorrelated) observations with common mean `μ` and variances bounded by a known finite `σ²` |
| Hoeffding as proved here | The fixed-`n` probability of error at least `ε` | At most `2exp(−2nε²/(b−a)²)`, capped at one, for the stated independent finite-valued bounded model |

**By hand, every step.** For fair marks, take the fixed tolerance `ε = 1/10` at `n = 200`.

1. `Var(bar_X_200) = (1/4)/200 = 1/800`. (Average variance.)
2. `ε² = 1/100`. (Square the tolerance.)
3. Chebyshev gives `(1/800)/(1/100) = 1/8`. (Divide by `ε²`.)
4. Hoeffding's exponent is `−2 × 200 × (1/100) = −4`. (Substitute the width one.)
5. Its bound is `2exp(−4)`, displayed below as `0.036631`. (Evaluate.)
6. The CLT's central interval instead uses raw radius `1.96√(1/800)`. (Convert standard-error units to raw units.) This is a different event from error at least `1/10`.

Check independently by adding binomial masses for the fixed-error event. The next program gives `0.005685` at `n = 200`, below both bounds. For the CLT's central event, snippet 058-26 gave `0.944034`, near but not equal to its normal approximation `0.950004`. Those two checks answer different questions.

**In Python, line by line.**

[run here]

<!-- run:058-29 -->
```python
from fractions import Fraction as F
from math import comb, erf, exp, sqrt

p, eps = F(1, 2), F(1, 10)
print("n   sd(average)^2   exact fixed-error tail   Chebyshev   Hoeffding   normal at 1.96 SE")
for n in (5, 30, 200):
    variance = p * (1 - p) / n
    exact = sum((F(comb(n, k), 2 ** n) for k in range(n + 1) if abs(F(k, n) - p) >= eps), F(0))
    chebyshev = min(F(1), variance / eps ** 2)
    hoeffding = min(1.0, 2 * exp(-2 * n * float(eps ** 2)))
    print(f"{n:<3} {str(variance):>10}            {float(exact):.6f}           {float(chebyshev):.6f}    {hoeffding:.6f}       {erf(1.96 / sqrt(2)):.6f}")
    assert exact <= chebyshev
    assert float(exact) <= hoeffding
```
<!-- out:058-29 -->
```text
n   sd(average)^2   exact fixed-error tail   Chebyshev   Hoeffding   normal at 1.96 SE
5         1/20            1.000000           1.000000    1.000000       0.950004
30       1/120            0.361595           0.833333    1.000000       0.950004
200      1/800            0.005685           0.125000    0.036631       0.950004
```

- `eps` stays fixed as the loop changes `n`. `variance` is the variance of the average.
- `exact` includes counts whose raw average is at least `eps` from `p`. Fractions keep inclusion at the boundary exact.
- `chebyshev` and `hoeffding` apply the proved inequalities, with the cap at one. The assertions verify that both bound the exact probabilities in these cases.
- The last column uses `erf(1.96 / sqrt(2))`, the central-area identity derived in Idea 3: for `c ≥ 0`, `P(−c ≤ Z ≤ c) = 2Φ(c) − 1 = erf(c/√2)`. It gives the normal prediction for a radius of `1.96` standard errors. Its constant value is intentional: the raw radius shrinks. It is not a competing bound on the fixed-error tail in the preceding columns.

**Picture.** Compare the earlier [fan of running averages](../../figures/058_running_means_fan.png) with the new standardized CDF panels. The fan narrows in raw accuracy units. Standardization expands that shrinking spread back to unit variance so we can inspect its shape. Neither view means that an individual path's error must decrease at every step.

**Common mistake.** Reading the last column as a `0.950004` guarantee for each `n`. The four-flip CDF and the exact binomial table already show finite-`n` discrepancies. Keep “at most” for a proved upper bound and “approximately” for a normal probability used at a finite `n`.

**Why a researcher cares.** The next subsection offers both sufficient sample sizes from concentration and smaller planning estimates from a normal approximation. [Math 4, items 19 and 20](../../../tutorial/00_math_foundations_4_probability_statistics_information.md#lln) makes the same distinction. A Transformer evaluation should say which kind of statement supports its sample size, which independent unit it counts, and which event it aims to control.


### How many test examples, how many seeds

This subsection answers, with computed numbers, the question a researcher meets every week: is the difference I see larger than the noise, and if not, how much more data would make it so? The main tutorial treats the same question in [Math 4B, "Statistics for experiments"](../../../tutorial/00_math_foundations_4b_statistics_for_experiments.md): [unit 4B.9](../../../tutorial/00_math_foundations_4b_statistics_for_experiments.md#u-proportion) for the uncertainty of one accuracy, [unit 4B.13](../../../tutorial/00_math_foundations_4b_statistics_for_experiments.md#u-paired) for comparing two methods, and [unit 4B.20, "Power: how many seeds are enough"](../../../tutorial/00_math_foundations_4b_statistics_for_experiments.md#u-power) for the number of seeds. That lesson measures; this one derives where the numbers come from.

There are three levels of answer, and it matters which one you are giving.

- **A guarantee.** Hoeffding (bounded data) or Chebyshev (known variance ceiling). True for every law that meets the assumptions. Usually asks for more data than needed.
- **A normal approximation.** Use the [CLT statement and tests immediately above](#step-by-step-the-central-limit-theorem-stated-and-tested): for iid observations with finite positive variance, the standardized average has a CDF that approaches the standard normal CDF. At a finite `n` this gives a planning approximation, whose accuracy must be checked for the law and event at hand. Idea 3 computed the normal areas with `math.erf`: `P(|Z| ≤ 1.96) ≈ 0.95` and `P(Z ≤ 0.84) ≈ 0.7995` (four decimals). The formulas below use those rounded quantiles. They are not finite-sample guarantees.
- **A probability calculation from a known law**, such as an exact binomial sum. A finite simulation instead estimates probabilities with sampling error. Summing binomial terms in floating point, as below, also introduces numerical rounding, but no sampling error.

**One accuracy, to within `ε`.** How many test questions for the measured accuracy to be within `0.05` of the true accuracy with probability at least `0.95`?

1. Guarantee: `n ≥ ln(2/δ)/(2ε²)`, which gave `738`, for every true accuracy.
2. Normal approximation: the error is about `σ/√n` times a standard normal variable, with `σ² = p(1 − p)`. Require `1.96 σ/√n ≤ ε`. Square both sides: `1.96² σ²/n ≤ ε²`. Solve: `n ≥ 1.96² p(1 − p)/ε²`. For `p = 1/2`: `3.8416 × 0.25/0.0025 = 384.16`.
3. Exact: add binomial probabilities and find the smallest `n` from which the error probability stays at most `0.05`.

<!-- run:058-19 -->
```python
import math
import numpy as np

LIMIT = 1500
log_factorial = np.array([math.lgamma(k + 1) for k in range(LIMIT + 1)])

def exact_tail(n, percent, eps_percent=5):
    k = np.arange(n + 1)
    p = percent / 100
    log_pmf = log_factorial[n] - log_factorial[k] - log_factorial[n - k] + k * math.log(p) + (n - k) * math.log(1 - p)
    outside = np.abs(100 * k - percent * n) >= eps_percent * n
    return float(np.exp(log_pmf[outside]).sum())

hoeffding = math.ceil(math.log(2 / 0.05) / (2 * 0.05 ** 2))
print("Hoeffding sufficient n for every accuracy:", hoeffding)
print("accuracy   variance p(1-p)   predicted n = 1.96^2 p(1-p)/eps^2   smallest n that works from there on   Hoeffding / that n")
for percent in [50, 80, 95]:
    p = percent / 100
    predicted = 1.96 ** 2 * p * (1 - p) / 0.05 ** 2
    last_bad = 0
    for n in range(1, LIMIT + 1):
        if exact_tail(n, percent) > 0.05:
            last_bad = n
    needed = last_bad + 1
    print(f"  {p:.2f}       {p * (1 - p):.4f}           {predicted:7.1f}                              {needed:>5}                               {hoeffding / needed:.1f}")
print("exact tail at n = 738 for accuracy 0.50:", round(exact_tail(738, 50), 5), "  for accuracy 0.95:", f"{exact_tail(738, 95):.2e}")
```
<!-- out:058-19 -->
```text
Hoeffding sufficient n for every accuracy: 738
accuracy   variance p(1-p)   predicted n = 1.96^2 p(1-p)/eps^2   smallest n that works from there on   Hoeffding / that n
  0.50       0.2500             384.2                                401                               1.8
  0.80       0.1600             245.9                                261                               2.8
  0.95       0.0475              73.0                                 81                               9.1
exact tail at n = 738 for accuracy 0.50: 0.00717   for accuracy 0.95: 1.87e-08
```

- `log_factorial` stores `ln(k!)` for `k` up to 1500, using `math.lgamma(k + 1)`, which equals `ln(k!)`. Working with logarithms avoids the enormous numbers `comb(1500, 750)` would produce as floats.
- `exact_tail(n, percent)` builds the logarithm of each binomial probability, selects the counts `k` with `|k/n − p| ≥ 0.05` (the test is done in whole numbers, with `p` given in percent), and adds their probabilities. The event membership is exact; the logarithms, exponentials and sum are evaluated in floating point. Here “exact tail” means the binomial law rather than a normal approximation or simulation; the displayed decimal still has numerical rounding.
- The inner loop records the last `n` at which the exact error probability is above `0.05`; one more than that is the smallest `n` that works from there on. The loop checks every positive `n` through `1500`. To cover every unchecked size, use the earlier Hoeffding guarantee: at `n = 738`, `2exp(−2n(0.05)²) ≈ 0.049944 < 0.05`, and this bound decreases with `n`. Thus no `n > 1500` can fail. The finite search and this bound together justify “from there on”. The exact binomial probability need not decrease at every step, because the average can only take the values `k/n`.

For a true accuracy of `0.50` the exact requirement is `401` questions; the normal approximation said `384`; Hoeffding's guarantee asks for `738`, a factor `1.8` more. For accuracy `0.80`: `261` exact, `246` approximate, and the guarantee is `2.8` times the exact need. For accuracy `0.95`: `81` exact, `73` approximate, and the guarantee is `9.1` times the need. The guarantee is conservative because it must cover the worst case (`p = 1/2`, variance `1/4`) and still has slack there. The last line shows the same thing from the other side: at `n = 738` the true error probability is `0.007` for `p = 0.5` and about two in a hundred million for `p = 0.95`, where the guarantee promised only "at most `0.05`".

For the `1.96` and `0.84` in the next derivation, return to [Idea 3 of the CLT part](#idea-3-obtain-196-and-084-from-the-normal-cdf). To apply the theorem to a difference, group each independent pair of marks into `W_i = B_i − A_i`. Then `D` is the average of the iid bounded `W_i`, and its standardization uses the variance calculated below.

**A difference between two models.** Model A has true accuracy `p₁`, model B has `p₂ = p₁ + d`. Each is scored on `n` independent test questions (two separate test sets, to keep the algebra short). The observed difference is `D = bar_B − bar_A`.

1. `E[D] = p₂ − p₁ = d`. (Linearity.)
2. `Var(D) = Var(bar_B) + Var(bar_A) = p₂(1−p₂)/n + p₁(1−p₁)/n`. (The two averages are independent; the variance of a difference of independent variables is the sum of the variances, lesson 055.)
3. The standard deviation of `D`, its **standard error**, is `SE = √((p₁(1−p₁) + p₂(1−p₂))/n)`.
4. The difference stands out from the noise when `d` is a few times `SE`. Setting `d = 2·SE` and solving: `d² = 4(p₁(1−p₁) + p₂(1−p₂))/n`, so `n = 4(p₁(1−p₁) + p₂(1−p₂))/d²`.
5. At that `n`, the observed difference exceeds `2·SE` only about half the time, because `D` is centred on `d = 2·SE` and falls on either side equally often. To exceed the threshold `1.96·SE` in about 80 percent of experiments, `d` must be `1.96 + 0.84 = 2.8` standard errors: `n = 2.8²(p₁(1−p₁) + p₂(1−p₂))/d²`. The `0.84` is the point with `P(Z ≤ 0.84) ≈ 0.80`. Where the two numbers come from, step by step:
   1. The threshold changes from `2` to `1.96` because `1.96` is the usual two-sided 95-percent point: `P(|Z| ≤ 1.96) ≈ 0.95`. The value `2` of step 4 is its round version; the investigation below keeps `2` and says what that changes.
   2. Under the normal approximation, `D ≈ d + SE·Z` with `Z` standard normal. (`D` has mean `d` and standard deviation `SE`; lesson 057's affine rule `X = μ + σZ`.)
   3. `D > 1.96·SE` is the same as `d + SE·Z > 1.96·SE`, that is `Z > 1.96 − d/SE`. (Subtract `d`, divide by the positive `SE`.)
   4. Detection in 80 percent of experiments means `P(Z > 1.96 − d/SE) = 0.80`.
   5. By the symmetry of the normal density, `P(Z > −0.84) = P(Z < 0.84) ≈ 0.80`. So the condition holds when `1.96 − d/SE = −0.84`. (Compare the two thresholds.)
   6. Solve: `d/SE = 1.96 + 0.84 = 2.8`. Square `d = 2.8·SE` and substitute `SE² = (p₁(1−p₁) + p₂(1−p₂))/n`: `n = 2.8²(p₁(1−p₁) + p₂(1−p₂))/d²`. (Same algebra as step 4.)
6. Guarantee: pair the examples in order and let `W_i` be B's mark minus A's mark on pair `i`. The `W_i` are independent, lie in `[−1, 1]` (an interval of length 2) and have mean `d`. Hoeffding with `(b − a)² = 4`: `P(|bar_W − d| ≥ d) ≤ 2exp(−2nd²/4) = 2exp(−nd²/2)`. If the error of `bar_W` is below `d`, then `bar_W > 0` and the ranking is right. Requiring the bound to be at most `δ` gives `n ≥ 2 ln(2/δ)/d²`.

If both models answer the same questions, subtract their marks question by question. Then `Var(W_i) = p₁(1−p₁) + p₂(1−p₂) − 2 Cov(A_i, B_i)`. Positive covariance lowers the variance relative to step 2; negative covariance raises it. Shared questions alone do not determine its sign. Assume the question pairs are independent across `i`. This is the paired comparison of [unit 4B.13](../../../tutorial/00_math_foundations_4b_statistics_for_experiments.md#u-paired), and step 6 applies to it unchanged.

The investigation below computes steps 4 to 6 and tests them by simulation.

**A difference between two training methods, over seeds.** Each seed gives one score. Assume the scores within each method are iid with standard deviation `σ > 0`, and the two methods' samples are independent. Method B is truly better by `d > 0`. With `n` seeds per method:

1. `Var(mean of B − mean of A) = σ²/n + σ²/n = 2σ²/n`, so `SE = σ√(2/n)`.
2. `d = 2·SE` gives `d² = 8σ²/n`, so `n = 8σ²/d²`. Only the ratio `d/σ` matters.
3. About 80 percent detection: `n = 2 × 2.8² σ²/d² = 15.68 σ²/d²`.
4. Guarantee without a normal assumption: Chebyshev on the difference of means, `P(|D − d| ≥ d) ≤ (2σ²/n)/d²`, at most `δ` when `n ≥ 2σ²/(δd²)`. (Seed scores are not confined to a known short interval in general, so Chebyshev is the available tool; it needs a valid ceiling on `σ²`.)

For paired seeds instead, assume the pairs are independent across `i` and write `c = Cov(A_i, B_i)` for the covariance within each pair. Then `Var(D) = (σ² + σ² − 2c)/n = 2(σ² − c)/n`. Use this variance in the planning calculation; pairing alone does not make `c` positive.

<!-- run:058-18 -->
```python
import math
import numpy as np

def seeds_two_se(d, sigma):
    return math.ceil(8 * sigma ** 2 / d ** 2)

def seeds_power80(d, sigma):
    return math.ceil(2 * (1.96 + 0.84) ** 2 * sigma ** 2 / d ** 2)

def seeds_chebyshev(d, sigma, delta=0.05):
    return math.ceil(2 * sigma ** 2 / (delta * d ** 2))

print("d / sigma   seeds for d = 2 SE   seeds for 80% detection   seeds guaranteed by Chebyshev")
for ratio in [2.0, 1.0, 0.5, 0.25]:
    print(f"  {ratio:5.2f}       {seeds_two_se(ratio, 1.0):>6}               {seeds_power80(ratio, 1.0):>6}                    {seeds_chebyshev(ratio, 1.0):>6}")

rng = np.random.default_rng(58)
sigma, d, repeats = 1.0, 1.0, 20_000
print("simulation: seed-to-seed sd 1.0 point, true difference 1.0 point, 20000 repeats for each n")
print("seeds per method   SE of the difference   wrong direction   detected (difference > 2 SE)")
for n in [3, 5, 8, 16, 40]:
    a = rng.normal(70.0, sigma, size=(repeats, n)).mean(axis=1)
    b = rng.normal(70.0 + d, sigma, size=(repeats, n)).mean(axis=1)
    diff = b - a
    se = sigma * math.sqrt(2 / n)
    print(f"{n:>9}          {se:.4f}                 {float(np.mean(diff <= 0)):.4f}            {float(np.mean(diff > 2 * se)):.4f}")
```
<!-- out:058-18 -->
```text
d / sigma   seeds for d = 2 SE   seeds for 80% detection   seeds guaranteed by Chebyshev
   2.00            2                    4                        10
   1.00            8                   16                        40
   0.50           32                   63                       160
   0.25          128                  251                       640
simulation: seed-to-seed sd 1.0 point, true difference 1.0 point, 20000 repeats for each n
seeds per method   SE of the difference   wrong direction   detected (difference > 2 SE)
        3          0.8165                 0.1106            0.2152
        5          0.6325                 0.0559            0.3380
        8          0.5000                 0.0220            0.5017
       16          0.3536                 0.0032            0.7962
       40          0.2236                 0.0000            0.9929
```

- The three functions are steps 2, 3 and 4.
- In the simulation, `rng.normal(70.0, sigma, size=(repeats, n))` draws `n` seed scores for method A in each of 20,000 repeats, from a normal law with mean 70 and standard deviation 1; method B's scores have mean 71. `.mean(axis=1)` averages over seeds.
- `diff <= 0` counts the repeats in which the worse method came out ahead or level. `diff > 2 * se` counts the repeats in which the difference stood two standard errors clear of zero. The detection count uses the threshold `2`, while `seeds_power80` was derived for the threshold `1.96`. At 16 seeds, `d/SE = 1/√(2/16) = √8 ≈ 2.828`, so the predicted detection rate with the threshold `2` is `P(Z > 2 − 2.828) = P(Z > −0.828) ≈ 0.796`, a little below the `0.8074` that the threshold `1.96` gives at 16 seeds. The `0.7995` target uses the unrounded ratio `d/SE = 2.8`; rounding the seed count up makes that ratio `√8`. The simulation uses the true `σ` in `se`; with real data `σ` is estimated from the same few seeds, which adds noise that this run does not include.

Read the first table by rows. To see a difference equal to the seed-to-seed standard deviation (`d/σ = 1`): 8 seeds per method for `d = 2·SE`, 16 for about 80 percent detection, 40 for the Chebyshev guarantee. The last column answers a different question from the second: with `δ = 0.05` (the default in `seeds_chebyshev`), it guarantees that the observed difference misses `d` by `d` or more (an event that contains every wrong-direction or tied result) with probability at most `0.05`; it does not promise 80 percent detection of a difference above `2·SE`. To see half a standard deviation: 32, 63 and 160. To see a quarter: 128, 251 and 640. With `σ` fixed, halving the effect quadruples each unrounded requirement. The integer counts are about four times as large: for example, `16` becomes `63` after rounding up. The simulation confirms the two approximate columns for `d/σ = 1`: with 8 seeds the difference clears two standard errors in `50.2` percent of repeats, and with 16 seeds in `79.6` percent. With 3 seeds, a common choice, the worse method comes out ahead in `11.1` percent of repeats and the difference is detected in `21.5` percent. This agrees in kind with what [unit 4B.20](../../../tutorial/00_math_foundations_4b_statistics_for_experiments.md#u-power) measured on 3,200 real training runs: a real effect, and a power of `0.04` with 8 seeds, rising to `0.54` with 64.

![Left: share of repeats in which a two-point accuracy difference is detected, and in which the direction is wrong, against test-set size. Right: the same two shares against the number of seeds per method for a difference of one standard deviation](../../figures/058_how_many.png)

How to read the picture. Both panels have a logarithmic horizontal axis and the same vertical axis, a share of repeats. The solid line with circles is the detection rate; the dashed line with squares is the rate of getting the direction wrong. The dotted vertical line is the `d = 2·SE` sample size, where detection passes through one half. The dash-dotted horizontal line is 80 percent. Left: two models with true accuracies `0.80` and `0.82`. Right: two methods one standard deviation apart. In both, the wrong-direction rate becomes negligible well before detection becomes reliable.

### A small investigation

**Question.** Two models have true accuracies `0.80` and `0.82`. How many test questions per model are needed before the two-point difference can be told from noise?

**Prediction, written before running.** Use steps 3 to 6 above with `p₁ = 0.80`, `p₂ = 0.82`, `d = 0.02`.

1. Variances of one mark: `0.80 × 0.20 = 0.16` and `0.82 × 0.18 = 0.1476`. Sum: `0.3076`.
2. `d = 2·SE` at `n = 4 × 0.3076/0.02² = 1.2304/0.0004 = 3076`.
3. At `n = 3076`: `SE = √(0.3076/3076) = √0.0001 = 0.01`. Predicted detection rate (difference above `2·SE`): one half. Predicted wrong-direction rate: the difference must fall two standard errors below its mean, `P(Z > 2) ≈ 0.023`.
4. About 80 percent detection at `n = 2.8² × 0.3076/0.0004 = 7.84 × 769 = 6028.96`, rounded up to `6029`. Because the simulation's threshold is `2·SE` and not `1.96·SE`, the predicted rate there is `P(Z > 2 − 2.8) = P(Z > −0.8)`, which the program prints as `0.7881`.
5. Guarantee, at `δ = 0.05` (so `2/δ = 40`): `2 ln(40)/0.0004 = 5000 ln 40 ≈ 18444.40`, rounded up to `18445`.
6. At `n = 500`, the size of many benchmark test sets: `SE = √(0.3076/500) ≈ 0.0248`, larger than the difference itself, so the direction should be wrong in a large share of experiments, `P(Z > 0.02/0.0248) ≈ P(Z > 0.81)`, roughly one in five.

**Method.** For each of five sample sizes, simulate 20,000 experiments: draw the number of right answers of each model from the binomial law, form the difference of the two accuracies, and count (a) how often it is zero or negative and (b) how often it exceeds `2·SE`.

**Criterion, decided before running.** The prediction is confirmed if the detection rate is within `0.02` of `0.50` at `n = 3076` and within `0.02` of `0.788` at `n = 6029`, the wrong-direction rate at `n = 3076` is between `0.015` and `0.035`, and the wrong-direction rate at `n = 500` is between `0.15` and `0.25`. Any one failure refutes it.

<!-- run:058-17 -->
```python
import math
import numpy as np

def n_two_se(p1, p2):
    d = abs(p2 - p1)
    return math.ceil(4 * (p1 * (1 - p1) + p2 * (1 - p2)) / d ** 2 - 1e-6)

def n_power80(p1, p2):
    d = abs(p2 - p1)
    return math.ceil((1.96 + 0.84) ** 2 * (p1 * (1 - p1) + p2 * (1 - p2)) / d ** 2 - 1e-6)

def n_hoeffding(d, delta=0.05):
    return math.ceil(2 * math.log(2 / delta) / d ** 2)

def Phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))

print("standard normal: P(|Z| <= 1.96) =", round(Phi(1.96) - Phi(-1.96), 4), "  P(Z <= 0.84) =", round(Phi(0.84), 4), "  P(Z > 2) =", round(1 - Phi(2), 4), "  P(Z > 2 - 2.8) =", round(1 - Phi(2 - 2.8), 4))
print("difference   n for d = 2 SE   n for 80% detection   n guaranteed by Hoeffding")
for d in [0.10, 0.05, 0.02, 0.01]:
    print(f"   {d:.2f}       {n_two_se(0.80, 0.80 + d):>8}          {n_power80(0.80, 0.80 + d):>8}                {n_hoeffding(d):>8}")

rng = np.random.default_rng(58)
p1, p2, repeats = 0.80, 0.82, 20_000
print("simulation: true accuracies 0.80 and 0.82, 20000 repeats for each n")
print("      n   SE of the difference   wrong or tied direction   detected (difference > 2 SE)")
for n in [500, 2000, n_two_se(p1, p2), n_power80(p1, p2), n_hoeffding(0.02)]:
    a = rng.binomial(n, p1, size=repeats) / n
    b = rng.binomial(n, p2, size=repeats) / n
    diff = b - a
    se = math.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n)
    print(f"{n:>7}   {se:.5f}                {float(np.mean(diff <= 0)):.4f}                    {float(np.mean(diff > 2 * se)):.4f}")
```
<!-- out:058-17 -->
```text
standard normal: P(|Z| <= 1.96) = 0.95   P(Z <= 0.84) = 0.7995   P(Z > 2) = 0.0228   P(Z > 2 - 2.8) = 0.7881
difference   n for d = 2 SE   n for 80% detection   n guaranteed by Hoeffding
   0.10            100               196                     738
   0.05            460               902                    2952
   0.02           3076              6029                   18445
   0.01          12556             24610                   73778
simulation: true accuracies 0.80 and 0.82, 20000 repeats for each n
      n   SE of the difference   wrong or tied direction   detected (difference > 2 SE)
    500   0.02480                0.2174                    0.1196
   2000   0.01240                0.0573                    0.3500
   3076   0.01000                0.0246                    0.4991
   6029   0.00714                0.0027                    0.7827
  18445   0.00408                0.0000                    0.9978
```

Two details of the code. `Phi(x)` is the standard normal CDF `P(Z ≤ x)`, built from `math.erf` as in lesson 057. The `- 1e-6` inside `math.ceil` guards against rounding in floating point. For `d = 0.10` the exact requirement is `4 × 0.25/0.01 = 100`, but in floats `0.80 + 0.10` is `0.9`, the difference `0.9 − 0.8` is `0.09999999999999998`, and the computed value is `100.00000000000003`: a hair above `100`, so `math.ceil` alone would return `101` (and `197` in place of `196` in the next column). Subtracting one millionth removes such a hair and does not change an honest non-integer result such as `6028.96`.

**Result.** All four conditions hold. Detection is `0.4991` at `n = 3076` and `0.7827` at `n = 6029`. The direction is wrong or tied in `2.46` percent of experiments at `n = 3076` and in `21.7` percent at `n = 500`. With 500 questions per model, a two-point improvement is detected in only `12` percent of experiments. At the guaranteed size `18445` the direction was never wrong in 20,000 experiments and detection is `99.8` percent: the guarantee holds and costs three times the 80-percent size. The first table gives the general pattern: a ten-point difference needs about 100 to 200 questions, a five-point difference about 460 to 900, a two-point difference about 3,000 to 6,000, and a one-point difference about 12,500 to 25,000. In the Hoeffding column, which does not depend on the accuracies, each halving of the difference multiplies the unrounded requirement by exactly four. The integer counts are approximately four times as large (`738` to `2952`, `18445` to `73778`): `4 × 18445 = 73780`, while rounding `4 × 18444.39727…` up gives `73778`. In the first two columns the factor is above four (`100` to `460` is `4.6`, `3076` to `12556` is about `4.08`), because the second accuracy `0.80 + d` moves toward `0.80` as `d` shrinks and the variance sum `p₁(1 − p₁) + p₂(1 − p₂)` grows: `0.25` at `d = 0.10`, `0.2875` at `d = 0.05`, and `4 × 0.2875/0.25 = 4.6`.

**What would have changed my mind.** A detection rate at `n = 3076` far from one half would have meant the standard error formula was wrong, most likely a lost term in the variance of the difference. A wrong-direction rate at `n = 500` near zero would have meant the noise was overestimated. Agreement at `n = 3076` and disagreement at `n = 500` would have pointed at the normal approximation failing for small samples, which the exact binomial computation of the previous subsection could then settle.

### Say it in one minute

"An average of iid observations with finite variance is itself random, with the same mean and a standard deviation of sigma over root n. Three inequalities turn that into probability statements. Markov uses only the mean of a nonnegative quantity. Chebyshev applies Markov to the squared deviation and uses the variance; it gives the weak law of large numbers: the chance of an error of any fixed size goes to zero. Hoeffding applies Markov to an exponential, uses boundedness and independence, and decays exponentially in n; it gives a sample size of log of two over delta, divided by two epsilon squared, and, because its failure probabilities add up to a finite sum, the strong law for iid bounded finite-valued variables: almost every path stops making errors of a given size. All three give upper bounds. Markov requires a nonnegative variable with finite expectation; Chebyshev requires finite variance. Neither requires independent observations. Independence supplies the averaging variance formula and the Hoeffding proof used here. Fixing the predictor independently of its test sample supplies the stated evaluation model. For planning with fixed variances and the same criterion, halving a difference multiplies the unrounded sample requirement by four; integer counts are approximately four times as large."

## More practice, fully worked

Work each problem on paper before reading its solution.

### Problem 1 (routine, by hand)

(a) The mean response time of a service is 2 seconds, and a response time is never negative. Bound the probability of a response taking 30 seconds or more. (b) A score has mean 50 and standard deviation 5. Bound the probability that it is 15 or more away from 50. (c) How many iid observations with variance at most 9 are enough for the average to be within 1 of its mean, with failure probability at most `1/10`, by Chebyshev?

**Solution.**

1. (a) Markov, with `E[Z] = 2`, `a = 30`: `P(Z ≥ 30) ≤ 2/30 = 1/15`.
2. (b) Chebyshev, with `σ² = 25`, `ε = 15`: `P(|X − 50| ≥ 15) ≤ 25/225 = 1/9`.
3. (c) `n ≥ σ²/(δε²) = 9/((1/10) × 1) = 90`.

Check of (c) by substituting back: with `n = 90`, `σ²/(nε²) = 9/90 = 1/10`. The requirement is met with equality.

### Problem 2 (by hand, then by program)

Five fair coin flips. (a) Find the exact probability that the average is at least `3/10` away from `1/2`. (b) Compute the Chebyshev and Hoeffding bounds. (c) Which bound is smaller? Is the smaller one always Chebyshev's?

**Solution.**

1. (a) The average is `k/5` with `k` the number of heads. `|k/5 − 1/2| ≥ 3/10` means `|2k − 5| ≥ 3` (multiply by 10), that is `2k ≤ 2` or `2k ≥ 8`: `k ∈ {0, 1, 4, 5}`.
2. Counts: `comb(5,0) + comb(5,1) + comb(5,4) + comb(5,5) = 1 + 5 + 5 + 1 = 12`. Total records: `2⁵ = 32`. Probability: `12/32 = 3/8 = 0.375`.
3. (b) Chebyshev: `(1/4)/(5 × 9/100) = (1/4)/(9/20) = 20/36 = 5/9 ≈ 0.5556`.
4. Hoeffding: `2exp(−2 × 5 × 9/100) = 2exp(−0.9)`; the program prints `0.813139`.
5. (c) Chebyshev's is smaller at `n = 5`. Not always: see the table.

<!-- run:058-22 -->
```python
import math
from fractions import Fraction
from math import comb

eps = Fraction(3, 10)
print("  n     exact        Chebyshev    Hoeffding    smaller bound")
for n in [5, 10, 13, 14, 15, 20, 40]:
    exact = Fraction(sum(comb(n, k) for k in range(n + 1) if abs(Fraction(k, n) - Fraction(1, 2)) >= eps), 2 ** n)
    chebyshev = min(1.0, float(Fraction(1, 4) / (n * eps ** 2)))
    hoeffding = min(1.0, 2 * math.exp(-2 * n * float(eps) ** 2))
    smaller = "Chebyshev" if chebyshev < hoeffding else "Hoeffding"
    print(f"{n:>3}   {float(exact):.8f}   {chebyshev:.6f}     {hoeffding:.6f}     {smaller}")
```
<!-- out:058-22 -->
```text
  n     exact        Chebyshev    Hoeffding    smaller bound
  5   0.37500000   0.555556     0.813139     Chebyshev
 10   0.10937500   0.277778     0.330598     Chebyshev
 13   0.02246094   0.213675     0.192655     Hoeffding
 14   0.01293945   0.198413     0.160919     Hoeffding
 15   0.03515625   0.185185     0.134411     Hoeffding
 20   0.01181793   0.138889     0.054647     Hoeffding
 40   0.00018217   0.069444     0.001493     Hoeffding
```

The row `n = 5` confirms the hand values. Chebyshev's bound is the smaller one in the rows `n = 5` and `n = 10`, and Hoeffding's in every row from `n = 13` on. Look also at the exact column between `n = 14` and `n = 15`: it rises, from `0.0129` to `0.0352`. With 15 flips the count `k = 3` gives an average of exactly `0.2`, on the boundary of the event, and is included; with 14 flips no count lands on the boundary. Exact tail probabilities of a discrete average need not fall at every step, while both bounds do.

### Problem 3 (find and repair the error)

A report says: "We want the accuracy within 5 percentage points with failure probability 0.05. By Hoeffding, `n ≥ ln(2/0.05)/(2 × 5²) ≈ 3.689/50 ≈ 0.074`, so a single test example is enough."

**Solution.** The error is in the units of `ε`. A right/wrong mark lies in `[0, 1]`, and the bound `2exp(−2nε²)` was derived for that scale, so the tolerance must be on the same scale: five percentage points is `ε = 0.05`, not `5`. With `ε = 5` the event "error of at least 5" is impossible for an average between 0 and 1, which is why the formula returns a meaningless `n`. Repair: `n ≥ ln(40)/(2 × 0.0025) = 200 ln 40 ≈ 737.78`, so `n = 738`. Two ways to notice such an error: the answer fails a plausibility check (one example cannot fix an accuracy to five points), and the units do not match (a tolerance of 5 on a quantity that never exceeds 1). If the marks were recorded as 0 and 100 instead, the interval would have length 100 and the formula `2exp(−2nε²/(b−a)²)` with `ε = 5`, `b − a = 100` gives the same `738`.

### Problem 4 (explain aloud)

Explain to a colleague, in about six sentences and without symbols, the difference between "the weak law" and "the strong law", and why a bound is not a probability.

**Model answer.** "Both laws are about the average of more and more independent observations. The weak law fixes a sample size and looks across all the records you might have drawn: the share of records whose average is off by more than a chosen amount shrinks to zero as the sample size grows. The strong law fixes one record and follows it for ever: with probability one, that record's average stops being off by more than the chosen amount after some point. The strong law is the stronger statement, because a record that kept having rare relapses for ever would satisfy the first description and not the second. The inequalities we use to prove these, Chebyshev and Hoeffding, give ceilings on the probability of a large error. A ceiling is true for every situation that meets the assumptions, so in any one situation the real probability is usually much lower, and I should say 'at most' when I quote it."

### Problem 5 (coding)

Write `hoeffding_radius(n, delta, width=1.0)`, the tolerance guaranteed by `n` independent observations in an interval of length `width`, and `hoeffding_n(eps, delta, width=1.0)`, the sample size that supplies a requested radius. Reproduce the repository's value `sqrt(ln(40)/2000)`. What happens for `n = 0`?

**Solution.** For `w > 0`, solve `2exp(−2nε²/w²) = δ` for `ε`: `ε = w√(ln(2/δ)/(2n))`. Solve it for `n`: the real-valued threshold is `w² ln(2/δ)/(2ε²)`. Round up and require at least one observation. Use `ε > 0`, `0 < δ < 1` and `w ≥ 0`. Handle width zero separately: it describes a constant, for which one observation suffices.

<!-- run:058-20 -->
```python
import math

def hoeffding_radius(n, delta, width=1.0):
    return width * math.sqrt(math.log(2 / delta) / (2 * n))

def hoeffding_n(eps, delta, width=1.0):
    return max(1, math.ceil(width ** 2 * math.log(2 / delta) / (2 * eps ** 2)))

print("radius at n = 1000, delta = 0.05:", round(hoeffding_radius(1000, 0.05), 6))
print("the repository's value sqrt(ln(40) / 2000):", round(math.sqrt(math.log(40) / 2000), 6))
for n in [100, 400, 1600, 6400]:
    print(f"n = {n:<5} radius {hoeffding_radius(n, 0.05):.4f}")
eps = hoeffding_radius(738, 0.05)
print("radius at n = 738:", round(eps, 5), "  n needed for radius 0.05:", hoeffding_n(0.05, 0.05))
print("scores in [-1, 1] (width 2), radius 0.05:", hoeffding_n(0.05, 0.05, width=2.0))
print("constant scores (width 0), radius 0.05:", hoeffding_n(0.05, 0.05, width=0.0))
try:
    hoeffding_radius(0, 0.05)
except ZeroDivisionError as e:
    print(type(e).__name__ + ":", e)
```
<!-- out:058-20 -->
```text
radius at n = 1000, delta = 0.05: 0.042947
the repository's value sqrt(ln(40) / 2000): 0.042947
n = 100   radius 0.1358
n = 400   radius 0.0679
n = 1600  radius 0.0340
n = 6400  radius 0.0170
radius at n = 738: 0.04999   n needed for radius 0.05: 738
scores in [-1, 1] (width 2), radius 0.05: 2952
constant scores (width 0), radius 0.05: 1
ZeroDivisionError: float division by zero
```

The radius at `n = 1000` is `0.042947`, equal to the value stored in `code/nn/nn3.py`. Quadrupling `n` halves the radius: `0.1358`, `0.0679`, `0.0340`, `0.0170`. The two functions solve the same bound in opposite directions. They are not exact inverses after rounding: a requested radius of `0.05` gives `738` examples, whose radius is approximately `0.04999240765`, smaller than requested. Rounding `n` up gives a radius no larger than the requested one. For scores in `[−1, 1]` the width is 2 and the requirement is four times larger, `2952`, which is exercise 7's formula `2ln(2/δ)/ε²`. With `n = 0` the function divides by zero and Python raises `ZeroDivisionError`, which is the right behaviour: no observations give no guarantee, and a silent infinite or zero radius would hide the problem.

### Problem 6 (connects to machine learning)

A paper reports that model B reaches `72.1` percent on a benchmark of 1,000 test questions, and the baseline A reaches `71.3` percent, and concludes that B is better. Assume, to keep the arithmetic short, that the two accuracies were measured on independent sets of 1,000 questions. (a) How large is the difference in units of its standard error? (b) Do the two Hoeffding intervals overlap? (c) How many questions would the difference need?

**Solution.**

1. (a) Difference: `0.721 − 0.713 = 0.008`, which is 8 questions out of 1,000.
2. Standard error of each accuracy, with the observed accuracy standing in for the unknown true one: `√(0.713 × 0.287/1000)` and `√(0.721 × 0.279/1000)`; the program prints `0.0143` and `0.0142`.
3. Standard error of the difference: use the unrounded variances, `SE = √((0.713 × 0.287 + 0.721 × 0.279)/1000) = √0.00040579 ≈ 0.02014423`. The program displays `0.0201`.
4. The difference is `0.008/0.0201 ≈ 0.4` standard errors. Under a normal approximation with equal true accuracies, using this estimated standard error, a difference at least this large in absolute value occurs in about 69 percent of experiments. The unrounded ratio is `z ≈ 0.397136`; the two-sided probability is `2(1 − Φ(z)) ≈ 0.691267`. Differences no larger than this instead occur about 31 percent of the time.
5. (b) Simultaneous Hoeffding radius for two fixed models at `δ = 0.05`: `√(ln(4/0.05)/2000)`, printed as `0.0468`. The intervals `0.713 ± 0.047` and `0.721 ± 0.047` overlap almost entirely.
6. (c) For planning, assume the true accuracies equal the observed `0.713` and `0.721`, so the true effect is `d = 0.008`. Under that assumption the investigation's formulas give about `25,000` questions per model for the effect to equal two standard errors, and about `50,000` for 80 percent detection. These are conditional planning estimates; this noisy observed difference does not establish the true effect.

<!-- run:058-21 -->
```python
import math

n = 1000
acc_a, acc_b = 0.713, 0.721
diff = acc_b - acc_a
se_a = math.sqrt(acc_a * (1 - acc_a) / n)
se_b = math.sqrt(acc_b * (1 - acc_b) / n)
se_diff = math.sqrt(se_a ** 2 + se_b ** 2)
print("observed difference:", round(diff, 4), "=", round(100 * diff, 1), "accuracy points =", round(diff * n), "questions of", n)
print("standard error of each accuracy:", round(se_a, 4), round(se_b, 4))
print("standard error of the difference (independent test sets):", round(se_diff, 4))
print("difference in units of its standard error:", round(diff / se_diff, 2))
null_tail = 1.0 - math.erf(abs(diff) / (se_diff * math.sqrt(2)))
print("normal null estimate, absolute difference at least this large:", round(null_tail, 4))
radius = math.sqrt(math.log(4 / 0.05) / (2 * n))
print("simultaneous Hoeffding radius for two fixed models:", round(radius, 4), " so the intervals overlap:", acc_a + radius > acc_b - radius)
variance_sum = acc_a * (1 - acc_a) + acc_b * (1 - acc_b)
print("planning assumption: true accuracies equal the observed accuracies")
print("n for the difference to equal 2 SE:", math.ceil(4 * variance_sum / diff ** 2))
print("n for about 80% detection:", math.ceil((1.96 + 0.84) ** 2 * variance_sum / diff ** 2))
```
<!-- out:058-21 -->
```text
observed difference: 0.008 = 0.8 accuracy points = 8 questions of 1000
standard error of each accuracy: 0.0143 0.0142
standard error of the difference (independent test sets): 0.0201
difference in units of its standard error: 0.4
normal null estimate, absolute difference at least this large: 0.6913
simultaneous Hoeffding radius for two fixed models: 0.0468  so the intervals overlap: True
planning assumption: true accuracies equal the observed accuracies
n for the difference to equal 2 SE: 25362
n for about 80% detection: 49710
```

`null_tail` uses the central-area identity from the CLT part: `P(−z ≤ Z ≤ z) = erf(z/√2)`. Subtracting from one gives the probability of a difference at least as large in absolute value. The standard error is estimated here, so this is a normal approximation, not an exact guarantee.

The honest sentence is: "B scored 0.8 points higher than A on 1,000 questions; the standard error of that difference is about 2 points, so this evaluation cannot distinguish the two models." If both models answered the same 1,000 questions, the right analysis is the paired one of [Math 4B, unit 4B.15](../../../tutorial/00_math_foundations_4b_statistics_for_experiments.md#u-mcnemar), which looks only at the questions where the two models disagree, and can be sharper than the calculation here. If B was also the best of several variants tried on this benchmark, the selection effect of this lesson applies on top.

### Problem 7 (hard: different ranges, and which bound to quote)

A total score `S` is the sum of three independent parts, each with finitely many possible values (the hypothesis under which this lesson proved Hoeffding's lemma). Part 1 lies in `[0, 1]`. Parts 2 and 3 each lie in `[0, 2]`. Nothing else is known. (a) Bound `P(S − E[S] ≥ 3)` by Hoeffding. (b) Bound `P(|S − E[S]| ≥ 3)` by Hoeffding and by Chebyshev, using the variance ceiling for bounded variables. (c) Which should be quoted?

**Solution.**

1. (a) `V = Σ(b_i − a_i)² = 1² + 2² + 2² = 9`. With `s = 3`: `exp(−2s²/V) = exp(−2 × 9/9) = exp(−2)`, which an earlier run printed as `0.135335`.
2. (b) Two-sided Hoeffding: `2exp(−2) ≈ 0.270671`.
3. Chebyshev needs `Var(S)`. The parts are independent, so `Var(S)` is the sum of the three variances. Each is at most `(b_i − a_i)²/4`: `1/4`, `1`, `1`. So `Var(S) ≤ 9/4`.
4. `P(|S − E[S]| ≥ 3) ≤ (9/4)/3² = (9/4)/9 = 1/4 = 0.25`.
5. (c) Both are true ceilings, so the smaller, `0.25`, may be quoted for the two-sided event. For the one-sided event, Hoeffding's `0.1353` is available, and the two-sided Chebyshev bound `0.25` also covers it; `0.1353` is smaller.

Check of step 1 by the general formula's own minimisation: the exponent `−ts + t²V/8` at `t = 4s/V = 12/9 = 4/3` is `−(4/3)(3) + (16/9)(9)/8 = −4 + 2 = −2`. Agreed. The lesson of the problem is the one in the section's closing sentences: with few terms, the exponential bound is not automatically the smaller one, so compute both.

### Problem 8 (by hand: one standardized score and its law)

Nine independent fair marks contain six successes. Find the realized average, its population standard error and its standardized error. Then find the exact probability that a new nine-mark record has standardized error at most one. Explain why that probability need not equal `Φ(1)`.

**Solution.** Keep the observed count separate from the possible counts of a new record.

1. A mark has mean `1/2`. (Bernoulli mean.)
2. Its variance is `(1/2)(1−1/2) = 1/4`. (Bernoulli variance.)
3. The average has variance `(1/4)/9 = 1/36`. (Independent-average formula.)
4. Its standard error is `√(1/36) = 1/6`. (Positive square root.)
5. The observed average is `6/9 = 2/3`. (Definition of average.)
6. Its deviation is `2/3 − 1/2 = 1/6`. (Common denominator six.)
7. Its standardized error is `(1/6)/(1/6) = 1`. (Divide by the standard error.)
8. For a new record with success count `K`, `Z_9 = (K/9−1/2)/(1/6)`. The event `Z_9 ≤ 1` becomes `K/9−1/2 ≤ 1/6`. (Multiply by a positive number.)
9. Add `1/2`: `K/9 ≤ 2/3`. (Preserve inequality.)
10. Multiply by nine: `K ≤ 6`. (Preserve inequality.)
11. Count the qualifying records: `comb(9,0)+…+comb(9,6) = 1+9+36+84+126+126+84 = 466`. (Binomial counts.)
12. Divide by all `2⁹ = 512` records: `466/512 = 233/256`. (Equally likely records.)

Check the score by the sum route: the sum's mean is `9/2`; its standard deviation is `√(9/4) = 3/2`; `(6−9/2)/(3/2) = 1`. Check the probability by complement: counts seven, eight and nine have `36+9+1 = 46` records; `(512−46)/512 = 233/256`. These are finite binomial calculations. The CLT's CDF equality is a limit as `n` grows, so it does not require the nine-mark probability to equal `Φ(1)`.

The following exact calculation checks the hand work. `sd_average` is the population standard error, not the sample spread estimated from the nine observations. `exact` adds the count masses. The final sum adds the complementary event and must be one.

[run here]

<!-- run:058-30 -->
```python
from fractions import Fraction as F
from math import comb

n, p, k = 9, F(1, 2), 6
variance = p * (1 - p)
sd_average = F(1, 6)
assert sd_average ** 2 == variance / n
average = F(k, n)
z = (average - p) / sd_average
print("variance:", variance, "variance of average:", variance / n, "sd of average:", sd_average)
print("average:", average, "deviation:", average - p, "standardized:", z)
print("sum route:", (k - n * p) / (n * sd_average))
exact = F(sum(comb(n, j) for j in range(k + 1)), 2 ** n)
print("P(Z_9 <= 1) = P(K <= 6):", exact)
print("complement check:", exact + F(sum(comb(n, j) for j in range(k + 1, n + 1)), 2 ** n))
```
<!-- out:058-30 -->
```text
variance: 1/4 variance of average: 1/36 sd of average: 1/6
average: 2/3 deviation: 1/6 standardized: 1
sum route: 1
P(Z_9 <= 1) = P(K <= 6): 233/256
complement check: 1
```

### Problem 9 (code: audit a rare-event normal approximation)

Write a function that returns `P(K ≤ cutoff)` exactly for `K` binomial with rational success probability `p`. Use `p = 1/20` and `n = 5, 30, 200`. Compare the exact probability of **no successes** with the direct normal approximation. Include checks at impossible and certain cutoffs. Predict whether a larger `n` must improve the relative error for this event before you run the solution.

**Solution.**

1. There are `comb(n,k)` records with `k` successes. Each has probability `p^k(1−p)^(n−k)`. (Independent Bernoulli model.)
2. Multiply these two factors to obtain the count mass. (Add equal record probabilities.)
3. Sum the masses with `k ≤ cutoff`. Initialize that sum with `Fraction(0)` so even an empty sum is rational. (Definition of a CDF.)
4. At cutoff zero only `k = 0` qualifies. Its probability is `(1−p)^n`. This gives an independent product check: all `n` marks must fail.
5. Standardize the cutoff by subtracting `np` and dividing by `√(np(1−p))`. (Mean and variance of the sum.)
6. Evaluate `Φ` at that standardized cutoff. This is the direct approximation with no integer-boundary adjustment.
7. Divide the approximate probability by the exact probability. A ratio near one means good relative agreement; this is not a difference of probabilities.
8. Check cutoff `−1`: no nonnegative count qualifies, so the answer is zero. Check cutoff `n`: every count qualifies, so the answer is one.

[run here]

<!-- run:058-31 -->
```python
from fractions import Fraction as F
from math import comb, erf, sqrt

def binomial_cdf(n, p, cutoff):
    return sum((comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n + 1) if k <= cutoff), F(0))

def Phi(z):
    return (1 + erf(z / sqrt(2))) / 2

p = F(1, 20)
for n in (5, 30, 200):
    cutoff = 0
    exact = binomial_cdf(n, p, cutoff)
    assert exact == (1 - p) ** n
    z = float(cutoff - n * p) / sqrt(float(n * p * (1 - p)))
    normal = Phi(z)
    print(f"n={n:>3}: exact P(K=0)={float(exact):.6f}, normal={normal:.6f}, normal/exact={normal / float(exact):.3f}")
    assert binomial_cdf(n, p, -1) == 0
    assert binomial_cdf(n, p, n) == 1
print("endpoint checks and all-failures product checks:", True)
```
<!-- out:058-31 -->
```text
n=  5: exact P(K=0)=0.773781, normal=0.303979, normal/exact=0.393
n= 30: exact P(K=0)=0.214639, normal=0.104456, normal/exact=0.487
n=200: exact P(K=0)=0.000035, normal=0.000588, normal/exact=16.787
endpoint checks and all-failures product checks: True
```

`binomial_cdf` is pure Python: `comb`, integer powers and `Fraction` preserve exact arithmetic. The `if` filters counts before the sum. The normal side uses floating point arithmetic through `float`, `sqrt` and `erf`. Each `assert` tests a second route to a probability or a boundary of the function's input.

At `n = 200`, the normal answer is about `16.787` times the exact probability. There is no contradiction with the CLT: cutoff zero becomes `z_n = −np/√(np(1−p)) = −√(np/(1−p))`, which moves farther into the left tail as `n` grows. The theorem fixes its standardized threshold before taking the limit and supplies no relative tail-error guarantee. Use the exact binomial answer for this known model.

## Notebook

The companion notebook is [pq058_concentration_and_laws_of_large_numbers.ipynb](../../../notebooks/prereq_steps/pq058_concentration_and_laws_of_large_numbers.ipynb). It follows this lesson in order. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the success probability and sample sizes of the average, the law and threshold for Markov, the tolerance for Chebyshev, the number of seeds and the length of the running averages, the three-valued law of the Hoeffding lemma, the tolerance and failure probability of the sample-size formula, the number of candidate models, and the two accuracies and the seed-to-seed spread of the planning experiment. The notebook draws this lesson's figures live from your numbers and adds CLT steps 14A–14G before planning, draws four new CLT figures, and ends with six "Try it" exercises with worked answers that run. Its source of truth is the paired file `notebooks/prereq_steps/pq058_concentration_and_laws_of_large_numbers.py`; open either one in Jupyter.

## Sources

Every URL below was opened on 2026-12-08, and the cited statement was read on the page.

**Primary sources**

1. Python Software Foundation, "`math` — Mathematical functions", Python 3.13 documentation, <https://docs.python.org/3.13/library/math.html>, accessed 2026-12-08. States that `comb(n, k)` returns "the number of ways to choose k items from n items without repetition and without order", that `ceil(x)` returns "the smallest integer greater than or equal to x", that `lgamma(x)` returns "the natural logarithm of the absolute value of the Gamma function at x", and gives the standard normal CDF through `erf`. Used in the exact binomial sums, the sample-size rounding and the planning runs.
2. Python Software Foundation, "`fractions` — Rational numbers", Python 3.13 documentation, <https://docs.python.org/3.13/library/fractions.html>, accessed 2026-12-08. States that `Fraction(numerator, denominator)` returns a value equal to numerator/denominator. Used wherever a probability is kept exact.
3. Python Software Foundation, "`random` — Generate pseudo-random numbers", Python 3.13 documentation, <https://docs.python.org/3.13/library/random.html>, accessed 2026-12-08. States that `random()` returns a float in the range `0.0 <= X < 1.0` and that reusing a seed reproduces the sequence. Used in the single-record runs.
4. NumPy Developers, "Random Generator", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/random/generator.html>, accessed 2026-12-08. States that `default_rng` constructs a Generator with the default BitGenerator (PCG64) and that Generator gives no version compatibility guarantee for its bit stream, which is why the printed simulation numbers are tied to the NumPy version named in this lesson's notes.
5. NumPy Developers, "`numpy.random.Generator.binomial`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.binomial.html>, accessed 2026-12-08. States "Draw samples from a binomial distribution" with `n` the number of trials and `p` the success probability. Used to simulate many seeds at once.
6. NumPy Developers, "`numpy.random.Generator.random`" and "`numpy.random.Generator.normal`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.random.html> and <https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.normal.html>, accessed 2026-12-08. State that `random` returns floats in the half-open interval `[0.0, 1.0)` and that `scale` in `normal` is the standard deviation.
7. NumPy Developers, "`numpy.cumsum`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.cumsum.html>, accessed 2026-12-08. States "Return the cumulative sum of the elements along a given axis". Used for every running average.
8. NumPy Developers, "`numpy.polyfit`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.polyfit.html>, accessed 2026-12-08. States "Least squares polynomial fit" and returns coefficients with the highest power first. Used to fit the slope on log–log axes.
9. D. Card, P. Henderson, U. Khandelwal, R. Jia, K. Mahowald and D. Jurafsky, "With Little Power Comes Great Responsibility", arXiv:2010.06595, <https://arxiv.org/abs/2010.06595>, accessed 2026-12-08. The abstract states that "underpowered experiments are common in the NLP literature". Cited for the practical importance of the planning question.
10. Wikipedia, "Law of large numbers", <https://en.wikipedia.org/wiki/Law_of_large_numbers>, accessed 2026-12-08. States that, for iid variables, "it suffices that the expected value exists for the weak law of large numbers to be true" (Khinchin), that "Large or infinite variance will make the convergence slower, but the law of large numbers holds anyway", and that "the Cauchy distribution does not have an expectation". Used in the weak-law part, Idea 1, "What would break it?".

11. H. Pishro-Nik, *Introduction to Probability, Statistics, and Random Processes*, §7.1.2, [Central Limit Theorem](https://www.probabilitycourse.com/chapter7/7_1_2_central_limit_theorem.php), accessed 2026-12-08. The displayed theorem assumes iid observations and `0 < Var(X_i) = σ² < ∞`; its conclusion is a CDF limit for every real threshold. The text says “CDF (not the PDF)”. Used for the new CLT statement and its interpretation.
12. J. Tsitsiklis, MIT OpenCourseWare, RES.6-012, [Lecture 19: The Central Limit Theorem](https://ocw.mit.edu/courses/res-6-012-introduction-to-probability-spring-2018/e813264f9fc161fe2146e0cf552d75c4_MITRES_6_012S18_L19AS.pdf), slides 3–5, accessed 2026-12-08. The slides specify iid variables with finite mean and variance, and convergence of the standardized sum's CDF to the normal integral. They distinguish CDF convergence from claims about densities and masses. Used in CLT Idea 2.
13. NIST, *Digital Library of Mathematical Functions*, [§7.2.1](https://dlmf.nist.gov/7.2.E1), accessed 2026-12-08. Equation 7.2.1 defines `erf(z)` as `2/√π` times the integral of `exp(−t²)` from zero to `z`. Used in CLT Idea 3; Python source 1 above was reopened and its `phi` example confirms the normal-CDF implementation.
14. NIST/SEMATECH, *e-Handbook of Statistical Methods*, [Cauchy Distribution](https://www.itl.nist.gov/div898/handbook/eda/section3/eda3663.htm), accessed 2026-12-08. Gives the standard density and `0.5 + arctan(x)/π` CDF; states “The mean is undefined” and “The standard deviation is undefined.” Used for the Cauchy counterexample and interval calculation.
15. K. Siegrist, *Probability, Mathematical Statistics, and Stochastic Processes*, [The Cauchy Distribution, Related Distributions](https://www.randomservices.org/random/special/Cauchy.html), accessed 2026-12-08. States that if the iid draws have Cauchy parameters `(a,b)`, then their sample mean also has parameters `(a,b)`; the sample-mean proposition says it “also has the Cauchy distribution” with the same parameters. Its proof uses characteristic functions. Used as a stated result in CLT Idea 5, not as a proof supplied here.
16. NumPy Developers, NumPy v2.5 Manual, [Generator.uniform](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.uniform.html), [Generator.exponential](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.exponential.html), and [Generator.standard_cauchy](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.standard_cauchy.html), accessed 2026-12-08. Respectively specify a uniform interval, exponential scale as the reciprocal of rate, and standard Cauchy draws with mode zero. All define `size` as the output shape. Used by snippets 058-27 and 058-28 and their figures. Source 5 was reopened for Bernoulli draws as `binomial(1,p)`.
17. NumPy Developers, NumPy v2.5 Manual, [numpy.mean](https://numpy.org/doc/stable/reference/generated/numpy.mean.html), accessed 2026-12-08. “Compute the arithmetic mean along the specified axis.” Used for one record per row in the CLT simulations. Sources 4 and 7 were reopened for seeded generators and cumulative sums; source 2 was reopened for exact rational binomial calculations.

**Secondary sources to expand with**

- J. Duchi, "CS229 Supplemental Lecture notes: Hoeffding's inequality", Stanford University, <https://cs229.stanford.edu/extra-notes/hoeffding.pdf>: nine pages that follow the same route as this lesson, with Markov's inequality (its Proposition 1), Chebyshev's (Proposition 2), the exponential-moment method (Proposition 3, "Chernoff bounds"), Hoeffding's lemma with the constant 8 (Lemma 5) and Hoeffding's inequality `exp(−2nt²/(b−a)²)` for each tail (Theorem 4). It proves the lemma with a constant 2 by a different argument, a useful comparison with the curvature proof given here.
- H. Pishro-Nik, *Introduction to Probability, Statistics, and Random Processes*, section 6.2.2 "Markov and Chebyshev Inequalities", <https://www.probabilitycourse.com/chapter6/6_2_2_markov_chebyshev_inequalities.php>: states Markov's inequality for "any nonnegative random variable" and Chebyshev's inequality, with solved problems.
- H. Pishro-Nik, same book, section 7.1.1 "Law of Large Numbers", <https://www.probabilitycourse.com/chapter7/7_1_1_law_of_large_numbers.php>, and section 7.2.7 "Almost Sure Convergence", <https://www.probabilitycourse.com/chapter7/7_2_7_almost_sure_convergence.php>: the weak law proved through Chebyshev under a finite variance; the definition of almost-sure convergence; the sufficient condition that the probabilities `P(|X_n − X| > ε)` have a finite sum for every `ε`; and the strong law stated for iid variables with a finite mean, a more general version than the one proved in this lesson.
- Wikipedia, "Hoeffding's inequality", <https://en.wikipedia.org/wiki/Hoeffding%27s_inequality>: the two-sided statement, the lemma with the constant 8, and the reference to Hoeffding's 1963 paper.
- Wikipedia, "Borel–Cantelli lemma", <https://en.wikipedia.org/wiki/Borel%E2%80%93Cantelli_lemma>: the first lemma, with the remark "no assumption of independence is required".
- The main tutorial's [Math 4B, "Statistics for experiments"](../../../tutorial/00_math_foundations_4b_statistics_for_experiments.md): standard errors, intervals, paired comparisons and power, measured on real training runs.

**Unverified**

- W. Hoeffding, "Probability inequalities for sums of bounded random variables", *Journal of the American Statistical Association* 58(301):13–30, 1963, DOI 10.1080/01621459.1963.10500830. The publisher's page returned HTTP 403 to the fetch tool, so the original paper was not opened; the bibliographic details are taken from the Wikipedia page above and the statement of the inequality was checked in the Duchi notes.
- The [CLT part](#step-by-step-the-central-limit-theorem-stated-and-tested) now states the source-verified iid finite-variance theorem, computes `1.96` and `0.84`, and tests its use. It does not prove the theorem. The accuracy of the planning approximation for other finite sample sizes, laws, tail events or real evaluation data remains unverified. No rate of convergence is asserted. The Cauchy same-law result is also sourced and stated, not proved; its finite simulations are checks.
- The remarks that a three-seed comparison is "a common choice" and that many benchmark test sets have about 500 questions are offered as motivation from general experience, not as measured facts about the literature.

[Previous lesson](057_continuous_laws_densities_and_transformations.md) · [Next main lesson](../07_scientific_python/059_iterators_generators_and_batching.md) · [Course map](../../COURSE_MAP.md)
