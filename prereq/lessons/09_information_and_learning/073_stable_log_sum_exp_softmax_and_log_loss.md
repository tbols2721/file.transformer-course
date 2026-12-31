# 073 Stable log-sum-exp, softmax, and finite-logit log loss

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each content section is followed by a "Step by step" part that slows it down: how to say each formula, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it. Three snippets use PyTorch (`torch`), a library for arrays with automatic derivatives; every other snippet uses plain Python or NumPy. In this lesson `log` always means the natural logarithm, the one whose base is e ≈ 2.718282, and `exp(x)` means e raised to the power x.

## Prerequisites

Read [014 on exponentials and logarithms](../02_algebra/014_exponentials_and_logarithms.md),
[041 on elementary derivatives](../05_calculus/041_elementary_and_inverse_derivatives.md),
[046 on the multivariable chain rule](../05_calculus/046_multivariable_chain_rule_and_reverse_mode.md),
[048 on convexity and smoothness](../05_calculus/048_convexity_smoothness_and_gradient_descent.md),
and [063](../07_scientific_python/063_floating_point_rounding_and_error.md)–[064](../07_scientific_python/064_numpy_dtypes_ownership_and_numerical_contracts.md)
on represented numbers and numerical interfaces. Read [072 on finite entropy, cross-entropy and KL divergence](072_finite_entropy_cross_entropy_and_kl_divergence.md) for probability support and loss decomposition. The finite-dimensional definitions and proofs needed for this lesson are also supplied locally.

## Learning goals

Turn arbitrary finite scores into a probability vector. Derive the common
shift identity, log probabilities, log-loss gradient and Hessian. Prove
convexity, identify the null direction, and distinguish smoothness from
strong convexity. Determine when a target has a finite logit optimizer and
when only an unattained boundary infimum exists. Compute stable log
probabilities without taking the logarithm of an underflowed probability.
Distinguish exact real identities, stored inputs and rounded outputs.

## Mental model

A **logit** is an unconstrained real score assigned to a class. Only score
differences affect the normalized probabilities. Adding the same number
to all scores changes their common reference level, not their mathematical
relative preference. Exponentiation converts score differences to positive
ratios; normalization makes those positive numbers sum to one.

A **target** is a fixed probability vector describing the desired class
weights. A one-hot target puts weight one on one class and zero on the rest.
A soft target can put positive weight on several classes. Log loss is the
target-weighted negative log probability. A tiny predicted probability for
a positive-target class receives a large penalty.

The exact normalization and the numerical representation are separate.
Finite real logits predict every class with positive probability. A computer
can store a tiny positive probability as zero; that is information loss,
not a proof that the exact model excluded the class. A flat computed tail
does not prove that an exact loss attained its infimum.

## Speaking the language

| Symbol or term | Read aloud | Meaning |
| --- | --- | --- |
| K≥2 | “K at least two” | Number of classes in this lesson |
| z∈ℝ^K | “z in real K-space” | Column vector of finite real logits |
| A(z) | “A of z” | Log-sum-exp, the logarithm of the exponential normalizer |
| p_i(z) | “p sub i of z” | Probability assigned to class i |
| ℓ_i(z) | “ell sub i of z” | Log probability of class i |
| t_i | “t sub i” | Nonnegative target weight, with total one |
| S={i:t_i>0} | “S is the support of t” | Classes with positive target weight |
| 1 | “the all-ones vector” | Column vector with every entry one |
| δ_ij | “Kronecker delta i j” | One when i=j, zero otherwise |
| ∇L, H | “gradient of L, Hessian” | First-derivative vector and second-derivative matrix |
| span{1} | “span of ones” | All common-shift directions c1 |
| 1⊥ | “ones perpendicular” | Vectors with coordinate sum zero |
| infimum | “infimum” | Greatest lower bound; it need not be reached |
| gauge | “gauge” | A chosen reference representative of a common-shift class |

Every vector here is a column unless a transpose is shown. Products such
as tᵀz are scalars. The Hessian has shape(K,K); its nullspace concerns
directions in logit space. These shape statements precede implementation.

## Normalize scores and recover log ratios

For finite real z define

```text
A(z) = log(Σ_i exp(z_i))
p_i(z) = exp(z_i)/Σ_j exp(z_j) = exp(z_i−A(z))
ℓ_i(z) = log p_i(z) = z_i−A(z).
```

Every exponential is positive, so p_i>0 and Σ_i p_i=1. Thus p lies in the
strictly positive interior of the probability simplex. Its **log odds**
obey log(p_i/p_j)=z_i−z_j. This explains which part of the scores matters.
For z=(log 2,0,0), the exponential weights are(2,1,1), so
p=(1/2,1/4,1/4). The raw scores need not themselves be probabilities.

For any real c, exp(z_i+c)=exp(c)exp(z_i). The normalizer gains a common
factor exp(c), hence

```text
A(z+c1)=A(z)+c
p(z+c1)=p(z)
ℓ(z+c1)=ℓ(z).
```

These are identities in real arithmetic. Computing z+c in float64 is an
additional operation which can change stored differences. Its limitations
do not contradict the identities.

### Step by step: normalize scores and recover log ratios

The section above defines three things in three lines and proves one fact in one line. This part takes them one at a time. The running example is three scores, `z = (2, 1, 0)`, one score for each of three classes. A **class** is one of the possible answers (for a language model, one token of the vocabulary). A **score**, also called a **logit**, is the number a model gives a class before anything is normalized. A score can be any real number: positive, negative or zero.

The **probability simplex**, defined in lesson 072, is the set of vectors with nonnegative entries that add to one. Its **relative interior** consists of those with every entry positive. "Relative" means inside the plane `Σ_i p_i = 1`, where probabilities must stay. For two classes the simplex is the line segment from `(1, 0)` to `(0, 1)`; its relative interior leaves out both endpoints. It has no interior in the whole two-dimensional plane: even a tiny move that changes the sum leaves the simplex. The original section's "strictly positive interior" means this relative interior.

#### Idea 1: softmax is "exponentiate each score, then divide by the sum"

The function that sends the scores `z` to the probabilities `p(z)` is called **softmax**. The section writes it as `p_i(z) = exp(z_i)/Σ_j exp(z_j)`.

**Say it aloud.** Symbol by symbol: "p sub i of z equals e to the z sub i, divided by the sum over j of e to the z sub j." By meaning: "the probability of class i is its exponentiated score as a share of all the exponentiated scores." The letter `j` in the bottom is a second index that runs over every class, including class `i` itself. Do not say "p i equals z i over the sum of z": that drops the exponential, and the result is not softmax (the Common mistake below runs it). Do not say "the soft maximum of z": softmax does not return the largest score. It returns a whole probability vector in which the largest score gets the largest share.

**How to think about it.** Ask the standard questions in order.

- *What kind of object goes in?* A vector of `K` real numbers, the scores. Here `K = 3`.
- *What kind of object comes out?* A vector of `K` numbers that are all greater than zero and add to one. Such a vector is called a **probability vector**.
- *Why exponentiate?* A probability cannot be negative, and scores can be. `exp(x)` is greater than zero for every real `x` (lesson 014), so exponentiating turns any score into a positive weight. It also keeps the order: a larger score gives a larger weight, because `exp` is increasing.
- *Why divide by the sum?* The positive weights do not add to one yet. Dividing every weight by their total rescales them so that they do (lesson 005: a part divided by the whole is a share).
- *What is fixed and what varies?* The number of classes `K` is fixed. The scores vary. Every output depends on every input, because every score enters the sum in the bottom.
- *What would break it?* In real-number arithmetic, nothing: the sum of positive numbers is positive, so the division is always allowed. In computer arithmetic, a very large score makes `exp` too large to store. That failure is the subject of the section "Compute centered log probabilities directly".
- *What is it NOT saying?* It does not say the scores are probabilities, and it does not say the output is exactly 0 or 1 for any class. Every class gets a share greater than zero.

**By hand, every step.** Compute `p(z)` for `z = (2, 1, 0)`. The value `e ≈ 2.718282` is rounded to six decimal places, and so is every number below.

1. Exponentiate the first score: `exp(2) = e × e ≈ 7.389056`. (Definition of a power. Multiplying the rounded value `2.718282` by itself gives `7.389057`; the last digit differs because the input was already rounded. Use a calculator's `exp` key, which works from the unrounded `e`.)
2. Exponentiate the second score: `exp(1) = e ≈ 2.718282`. (Any number to the power 1 is itself.)
3. Exponentiate the third score: `exp(0) = 1`. (Any nonzero number to the power 0 is 1.)
4. Add the first two weights: `7.389056 + 2.718282 = 10.107338`. (Addition.)
5. Add the third weight: `10.107338 + 1 = 11.107338`. This total is the **normalizer**, the number everything is divided by.
6. Divide the first weight by the normalizer: `7.389056 / 11.107338 ≈ 0.665241`.
7. Divide the second weight by the normalizer: `2.718282 / 11.107338 ≈ 0.244728`.
8. Divide the third weight by the normalizer: `1 / 11.107338 ≈ 0.090031`.
9. State the result: `p ≈ (0.665241, 0.244728, 0.090031)`.

Check by a different route: the three shares must add to one. `0.665241 + 0.244728 = 0.909969`, and `0.909969 + 0.090031 = 1.000000`. The check agrees. A second check: the order of the probabilities (first largest, third smallest) matches the order of the scores.

**In Python, line by line.** This snippet is plain Python: a loop and the `math` module from the standard library. It prints every intermediate value of the nine hand steps.

<!-- run:073-01 -->
```python
import math

scores = [2.0, 1.0, 0.0]

weights = []
for z in scores:
    w = math.exp(z)
    weights.append(w)
    print(f"exp({z}) = {w:.6f}")

total = 0.0
for w in weights:
    total = total + w
    print(f"running total after adding {w:.6f}: {total:.6f}")

probs = []
for w in weights:
    p = w / total
    probs.append(p)
    print(f"{w:.6f} / {total:.6f} = {p:.6f}")

print("probabilities add to", f"{sum(probs):.6f}")
i = scores.index(max(scores))
assert probs[i] == max(probs)
print("largest score", max(scores), "has largest probability", f"{max(probs):.6f}")
```
<!-- out:073-01 -->
```text
exp(2.0) = 7.389056
exp(1.0) = 2.718282
exp(0.0) = 1.000000
running total after adding 7.389056: 7.389056
running total after adding 2.718282: 10.107338
running total after adding 1.000000: 11.107338
7.389056 / 11.107338 = 0.665241
2.718282 / 11.107338 = 0.244728
1.000000 / 11.107338 = 0.090031
probabilities add to 1.000000
largest score 2.0 has largest probability 0.665241

```

Line by line:

- `import math` makes the standard `math` module available. Say: "import math".
- `scores = [2.0, 1.0, 0.0]` binds the name `scores` to a list of three floats. Say: "scores gets the list two, one, zero".
- `weights = []` starts an empty list that will hold the exponentials.
- `for z in scores:` runs the indented block three times; `z` is `2.0`, then `1.0`, then `0.0`.
- `w = math.exp(z)` computes e to the power `z`. Say: "w gets exp of z". On the first pass `w` holds about `7.389056`.
- `weights.append(w)` adds `w` to the end of the list. After the loop `weights` holds three positive numbers.
- `total = 0.0` and the second loop add the weights one at a time. The printed running total shows steps 4 and 5 of the hand calculation. After the loop `total` holds about `11.107338`.
- `p = w / total` is one division, steps 6 to 8. Say: "p gets w divided by total".
- The probability-sum line displays the total to six places. `i = scores.index(max(scores))` finds the index of a largest score; `assert probs[i] == max(probs)` checks that this same class has a largest probability. The last line displays the two maxima. Printing the maxima alone would not check their class indices: reversing `probs` would preserve both maxima but fail the assertion here.

**Picture.**

![Three bar charts side by side: the scores 2, 1 and 0; their exponentials 7.3891, 2.7183 and 1.0000 with sum 11.1073; and the probabilities 0.6652, 0.2447 and 0.0900](../../figures/073_softmax_by_hand.png)

Look at the middle panel first. Its three bars are the exponentials, and their heights differ much more than the heights of the scores on the left: a score gap of 1 became a ratio of about 2.72. The right panel has the same shape as the middle one, because dividing by one number rescales every bar by the same factor; only the vertical axis changes, and the bars now add to one. In all three panels the horizontal axis lists the classes and the bar pattern (stripes, dots, crosses) marks the stage. Conclude: softmax has two operations, and only the first one changes the relative sizes.

#### Idea 2: log-sum-exp `A(z)` and the log-probabilities

The section defines `A(z) = log(Σ_i exp(z_i))` and then writes `ℓ_i(z) = log p_i(z) = z_i − A(z)`.

**Say it aloud.** "A of z equals the log of the sum over i of e to the z sub i." By meaning: "A is the logarithm of the normalizer." Its usual name is **log-sum-exp**, which reads the formula from the outside in: log of the sum of the exponentials. "Ell sub i of z equals log p sub i of z equals z sub i minus A of z": "the log-probability of class i is its score minus the log of the normalizer." Do not read `log Σ exp(z_i)` as "the sum of the scores": `log` and `exp` undo each other only when nothing stands between them, and here a sum stands between them.

**How to think about it.** `A(z)` is one real number computed from the whole score vector. It measures how large the scores are together, on the same scale as the scores themselves. Subtracting it from every score is the normalization, done in "log space": instead of dividing weights by the normalizer, subtract the log of the normalizer from each score. A **log-probability** is the logarithm of a positive probability. Because a positive probability is at most 1, its logarithm is negative or zero. (A probability of exactly 0 has no logarithm; softmax never produces one in exact arithmetic, and with `K ≥ 2` classes every softmax probability is strictly between 0 and 1, so its logarithm is strictly negative.) A log-probability of 0 means probability 1; a very negative log-probability means a probability close to 0.

**By hand, every step.** Derive `log p_i = z_i − A(z)` from the definition.

1. Start from the definition: `p_i = exp(z_i) / Σ_j exp(z_j)`.
2. Take the logarithm of both sides: `log p_i = log( exp(z_i) / Σ_j exp(z_j) )`. (Both sides are positive, so the logarithm exists.)
3. Use the quotient rule for logarithms, `log(a/b) = log a − log b` (lesson 014): `log p_i = log(exp(z_i)) − log(Σ_j exp(z_j))`.
4. Use `log(exp(x)) = x` (the logarithm undoes the exponential) on the first term: `log p_i = z_i − log(Σ_j exp(z_j))`.
5. Recognize the second term as the definition of `A(z)`: `log p_i = z_i − A(z)`.

Now with numbers, for `z = (2, 1, 0)`. The normalizer is approximately `11.107338` from Idea 1. Keep its unrounded expression `exp(2) + exp(1) + 1`; the following displays round to six places.

1. `A(z) = log(exp(2) + exp(1) + 1) ≈ 2.407606`.
2. `log p_1 = 2 − A(z) ≈ 2 − 2.407606 = −0.407606`.
3. `log p_2 = 1 − A(z) ≈ 1 − 2.407606 = −1.407606`.
4. `log p_3 = −A(z) ≈ 0 − 2.407606 = −2.407606`.

Check by a different route: exponentiate the first one. `exp(−0.407606) ≈ 0.665241`, which is `p_1` from Idea 1. The check agrees.

The section's own example, `z = (log 2, 0, 0)`, is chosen so that no rounding is needed: `exp(log 2) = 2`, `exp(0) = 1`, the normalizer is `2 + 1 + 1 = 4`, and `p = (2/4, 1/4, 1/4) = (1/2, 1/4, 1/4)`.

**In Python, line by line.** The first half uses `fractions.Fraction`, which stores a ratio of two integers exactly, so the probabilities print as fractions. The second half uses floats from `math`.

<!-- run:073-02 -->
```python
from fractions import Fraction
import math

# The lesson's exact example: z = (log 2, 0, 0), so exp(z) = (2, 1, 1) with no rounding.
weights = [Fraction(2), Fraction(1), Fraction(1)]
total = sum(weights)
probs = [w / total for w in weights]
print("weights", [str(w) for w in weights], "total", total)
print("probabilities", [str(p) for p in probs], "sum", sum(probs))

# Log odds: log(p_i / p_j) should equal z_i - z_j.
z = [math.log(2), 0.0, 0.0]
ratio = probs[0] / probs[1]
print("p_1 / p_2 =", ratio)
print("log(p_1 / p_2) =", f"{math.log(ratio):.6f}", " z_1 - z_2 =", f"{z[0] - z[1]:.6f}")

# A(z) = log of the total, and log p_i = z_i - A(z).
A = math.log(total)
print("A(z) = log 4 =", f"{A:.6f}")
for i in range(3):
    print(f"z_{i+1} - A = {z[i] - A:.6f}   log p_{i+1} = {math.log(probs[i]):.6f}")
```
<!-- out:073-02 -->
```text
weights ['2', '1', '1'] total 4
probabilities ['1/2', '1/4', '1/4'] sum 1
p_1 / p_2 = 2
log(p_1 / p_2) = 0.693147  z_1 - z_2 = 0.693147
A(z) = log 4 = 1.386294
z_1 - A = -0.693147   log p_1 = -0.693147
z_2 - A = -1.386294   log p_2 = -1.386294
z_3 - A = -1.386294   log p_3 = -1.386294
```

Line by line:

- `weights = [Fraction(2), Fraction(1), Fraction(1)]` holds the exponentials of `(log 2, 0, 0)` as exact numbers. They were worked out by hand: `exp(log 2) = 2`.
- `total = sum(weights)` is the exact normalizer, `4`.
- `probs = [w / total for w in weights]` is a **list comprehension**: it builds a list by dividing each `w` in `weights` by `total`. `probs` holds `1/2`, `1/4`, `1/4`.
- `ratio = probs[0] / probs[1]` divides the first probability by the second. Python counts list positions from 0, so `probs[0]` is the mathematical `p_1`. The ratio is exactly `2`.
- `math.log(ratio)` and `z[0] - z[1]` print the same number, `0.693147`. That is the log-odds identity of Idea 3.
- `A = math.log(total)` is `log 4`, about `1.386294`.
- The loop prints `z_i − A` beside `log p_i` for each class. The two columns are equal, which is the identity `log p_i = z_i − A(z)`.

#### Idea 3: the log odds are score differences

The section states `log(p_i/p_j) = z_i − z_j`.

**Say it aloud.** "The log of p sub i over p sub j equals z sub i minus z sub j." By meaning: "the difference of two scores is the logarithm of the ratio of their two probabilities." The ratio `p_i/p_j` is called the **odds** of class `i` against class `j`; its logarithm is the **log odds**.

**How to think about it.** This is the sentence that tells you what a score means. One score alone means nothing. A difference of two scores means "how many times more probable", on a logarithmic scale. A difference of `log 2 ≈ 0.693` means twice as probable. A difference of 1 means `e ≈ 2.72` times as probable. A difference of 0 means equally probable.

**By hand, every step.**

1. Write both probabilities with the same normalizer `N = Σ_k exp(z_k)`: `p_i = exp(z_i)/N` and `p_j = exp(z_j)/N`.
2. Divide: `p_i/p_j = (exp(z_i)/N) / (exp(z_j)/N)`.
3. Cancel the common nonzero factor `1/N`: `p_i/p_j = exp(z_i)/exp(z_j)`. (The normalizer is positive, so it can be cancelled.)
4. Use the rule `exp(a)/exp(b) = exp(a − b)` (lesson 014): `p_i/p_j = exp(z_i − z_j)`.
5. Take the logarithm of both sides: `log(p_i/p_j) = z_i − z_j`.

With numbers, for `z = (2, 1, 0)`: `p_1/p_2 ≈ 0.665241/0.244728 ≈ 2.71829`, which is `e ≈ 2.71828` to the digits that six-digit inputs allow, and `log e = 1 = z_1 − z_2`. The check agrees.

#### Idea 4: adding the same constant to every score changes nothing

The section proves `A(z + c1) = A(z) + c` and `p(z + c1) = p(z)`. Here `1` is the vector whose entries are all one, so `z + c1` means "add the number `c` to every score".

**Say it aloud.** "A of z plus c times the ones vector equals A of z, plus c." "p of z plus c ones equals p of z." By meaning: "raising every score by the same amount raises the log-normalizer by that amount and leaves every probability where it was." The property is called **shift invariance**: the probabilities are invariant (unchanged) under a common shift.

**How to think about it.** By Idea 3, probabilities depend on score differences. Adding `c` to both `z_i` and `z_j` leaves `z_i − z_j` unchanged. So nothing can change. The proof below says the same thing through the normalizer. Keep one more question in mind: is the statement about real numbers or about stored floats? It is about real numbers. The section's last paragraph warns that computing `z + c` on a computer is a separate operation with its own rounding.

**By hand, every step.** What is to be shown: for every real number `c`, `p_i(z + c1) = p_i(z)` for every class `i`. What may be assumed: the definition of `p_i` and the rule `exp(a + b) = exp(a) exp(b)`.

1. Write the shifted probability from the definition: `p_i(z + c1) = exp(z_i + c) / Σ_j exp(z_j + c)`.
2. Split the top with `exp(a + b) = exp(a) exp(b)`: the top is `exp(c) exp(z_i)`.
3. Split every term of the bottom the same way: the bottom is `Σ_j exp(c) exp(z_j)`.
4. Factor `exp(c)` out of the sum: the bottom is `exp(c) Σ_j exp(z_j)`. (Distributive law: a common factor of every term can be taken outside the sum.)
5. Cancel the common factor `exp(c)` from top and bottom. It is not zero, because `exp` is never zero. What is left is `exp(z_i) / Σ_j exp(z_j)`.
6. That is `p_i(z)`. So `p_i(z + c1) = p_i(z)`.

For `A`: from step 4, the shifted normalizer is `exp(c)` times the old one. Take the logarithm and use `log(ab) = log a + log b`: `A(z + c1) = log(exp(c)) + A(z) = c + A(z)`.

Now use it. The scores `(2, 1, 0)` and the scores `(102, 101, 100)` differ by the constant 100, so they give the same probabilities, and no new calculation is needed. The same holds for `(1, 0, −1)`, which is `(2, 1, 0)` shifted by `−1`. Check by a different route: compute `(1, 0, −1)` directly. `exp(1) ≈ 2.718282`, `exp(0) = 1`, `exp(−1) ≈ 0.367879`; the sum of these six-place displays is `4.086161`; `2.718282/4.086161 ≈ 0.665241`. It is the same first probability.

**In Python, line by line.**

<!-- run:073-03 -->
```python
import math

def softmax(scores):
    weights = [math.exp(z) for z in scores]
    total = sum(weights)
    return [w / total for w in weights]

base = [2.0, 1.0, 0.0]
for c in [0.0, 5.0, -3.0, 100.0]:
    shifted = [z + c for z in base]
    weights = [math.exp(z) for z in shifted]
    probs = softmax(shifted)
    print(f"c = {c:6.1f}  scores {shifted}")
    print(f"            exp of first score {weights[0]:.6e}   sum of exps {sum(weights):.6e}")
    print("            probabilities", [f"{p:.6f}" for p in probs])

print("factor check: exp(2 + 5) / exp(2) =", f"{math.exp(7.0) / math.exp(2.0):.6f}", " exp(5) =", f"{math.exp(5.0):.6f}")
```
<!-- out:073-03 -->
```text
c =    0.0  scores [2.0, 1.0, 0.0]
            exp of first score 7.389056e+00   sum of exps 1.110734e+01
            probabilities ['0.665241', '0.244728', '0.090031']
c =    5.0  scores [7.0, 6.0, 5.0]
            exp of first score 1.096633e+03   sum of exps 1.648475e+03
            probabilities ['0.665241', '0.244728', '0.090031']
c =   -3.0  scores [-1.0, -2.0, -3.0]
            exp of first score 3.678794e-01   sum of exps 5.530018e-01
            probabilities ['0.665241', '0.244728', '0.090031']
c =  100.0  scores [102.0, 101.0, 100.0]
            exp of first score 1.986265e+44   sum of exps 2.985783e+44
            probabilities ['0.665241', '0.244728', '0.090031']
factor check: exp(2 + 5) / exp(2) = 148.413159  exp(5) = 148.413159
```

Line by line:

- `def softmax(scores):` defines a function with the two operations of Idea 1. `return` hands the list of probabilities back to the caller.
- `for c in [0.0, 5.0, -3.0, 100.0]:` tries four shifts.
- `shifted = [z + c for z in base]` adds `c` to every score.
- The second printed line of each group shows what does change: the first exponential and the sum of exponentials. With `c = 100` the sum is about `2.99 × 10^44`.
- The third printed line shows what does not change: the probabilities are the same six digits in all four groups.
- The last line checks the factor: `exp(7)/exp(2)` equals `exp(5)`, which is step 2 of the proof with `z_i = 2` and `c = 5`.

The exponentials grew by a factor of `exp(100) ≈ 2.7 × 10^43` and the answer did not move. A shift is free in real arithmetic. The stable algorithm later in this lesson uses that freedom: it chooses the shift that keeps the exponentials small.

#### Idea 5: temperature divides the scores

The original section does not use temperature. It is added here because it is the second operation applied to scores before a softmax, and it is often confused with a shift.

A **temperature** is a positive number `T`. "Softmax with temperature T" means: divide every score by `T`, then apply softmax. In symbols, `p_i(z; T) = exp(z_i/T) / Σ_j exp(z_j/T)`.

**Say it aloud.** "p sub i of z at temperature T equals e to the z sub i over T, divided by the sum over j of e to the z sub j over T." By meaning: "shrink or stretch all the score differences by the factor one over T, then normalize." Say "temperature two" for `T = 2`. Do not say "add temperature": temperature divides, it does not add.

**How to think about it.**

- *What does dividing do to the differences?* It divides them: `(z_i − z_j)/T`. By Idea 3 the log odds become `(z_i − z_j)/T`. A shift leaves differences alone; a temperature rescales them. That is the whole distinction.
- *What happens for `T = 1`?* Nothing: ordinary softmax.
- *What happens for large `T`?* All differences shrink toward zero, all log odds go to zero, and the probabilities approach the **uniform** distribution, `1/K` for each class.
- *What happens for small `T`, close to zero?* All differences are stretched, and the largest score takes nearly all the probability. If two scores tie for largest, they share it.
- *What would break it?* `T = 0` is division by zero, and a negative `T` reverses the order of the classes. So `T > 0` is required.
- *What does not change?* The order of the classes. For every `T > 0` the largest score keeps the largest probability.

**By hand, every step.** Compute the distribution for `z = (2, 1, 0)` at `T = 2`.

1. Divide each score by 2: `(2/2, 1/2, 0/2) = (1, 0.5, 0)`.
2. Exponentiate: `exp(1) ≈ 2.718282`, `exp(0.5) ≈ 1.648721`, `exp(0) = 1`. (`exp(0.5)` is the square root of `e`.)
3. Add: `2.718282 + 1.648721 = 4.367003`, then `4.367003 + 1 = 5.367003`.
4. Divide: `2.718282/5.367003 ≈ 0.506480`, `1.648721/5.367003 ≈ 0.307196`, `1/5.367003 ≈ 0.186324`.

Check by a different route: the odds of class 1 against class 2 should be `exp((2 − 1)/2) = exp(0.5) ≈ 1.648721`. And `0.506480/0.307196 ≈ 1.648719`, which agrees to the five decimal places that six-digit inputs allow. At `T = 1` the same odds were `e ≈ 2.718282`. The higher temperature moved the two classes closer together.

**In Python, line by line.** The function `softmax` here already subtracts the largest score before exponentiating. By Idea 4 that shift changes nothing; the reason for it comes later in the lesson. The function `entropy` computes `−Σ p_i log p_i` from lesson 072: it is 0 when one class has all the probability and `log K` when the distribution is uniform.

<!-- run:073-04 -->
```python
import math

def softmax(scores):
    m = max(scores)
    weights = [math.exp(z - m) for z in scores]
    total = sum(weights)
    return [w / total for w in weights]

def entropy(probs):
    return -sum(p * math.log(p) for p in probs if p > 0.0)

scores = [2.0, 1.0, 0.0]
print("T      scaled scores           probabilities                   entropy")
for T in [0.25, 0.5, 1.0, 2.0, 10.0]:
    scaled = [z / T for z in scores]
    probs = softmax(scaled)
    shown_scores = "[" + ", ".join(f"{s:5.2f}" for s in scaled) + "]"
    shown_probs = "[" + ", ".join(f"{p:.6f}" for p in probs) + "]"
    print(f"{T:<5}  {shown_scores:<22}  {shown_probs}  {entropy(probs):.6f}")
print("uniform entropy log 3 =", f"{math.log(3):.6f}")
```
<!-- out:073-04 -->
```text
T      scaled scores           probabilities                   entropy
0.25   [ 8.00,  4.00,  0.00]   [0.981690, 0.017980, 0.000329]  0.093035
0.5    [ 4.00,  2.00,  0.00]   [0.866813, 0.117310, 0.015876]  0.441057
1.0    [ 2.00,  1.00,  0.00]   [0.665241, 0.244728, 0.090031]  0.832396
2.0    [ 1.00,  0.50,  0.00]   [0.506480, 0.307196, 0.186324]  1.020191
10.0   [ 0.20,  0.10,  0.00]   [0.367165, 0.332225, 0.300610]  1.095287
uniform entropy log 3 = 1.098612
```

Line by line:

- `for T in [0.25, 0.5, 1.0, 2.0, 10.0]:` tries five temperatures.
- `scaled = [z / T for z in scores]` is the one new operation. For `T = 0.25` the scores become `(8, 4, 0)`: dividing by a quarter multiplies by four.
- `probs = softmax(scaled)` normalizes the scaled scores.
- The two `shown_...` lines only build text for printing; `", ".join(...)` puts the formatted numbers into one string separated by commas.
- `entropy(probs)` is printed in the last column.

Read the output down the first probability column: `0.98`, `0.87`, `0.67`, `0.51`, `0.37`. As the temperature rises, the leading class gives up probability. Read the entropy column: it climbs from `0.09` toward `log 3 ≈ 1.0986`, the entropy of the uniform distribution on three classes. The row `T = 2.0` matches the hand calculation.

**Picture.**

![Grouped bar chart of the three class probabilities at temperatures 0.25, 0.5, 1, 2 and 10, with a dashed line at one third](../../figures/073_temperature.png)

**Moving picture.** [Shift the logits, change the temperature](../../viz/pages/073_softmax_temperature.html) Start with z = (2, 1, 0) and add the same constant to every score without moving the probabilities. Lower T to 0.25, raise it to 10, and locate log-sum-exp between the maximum score and that maximum plus ln 3. Open the file in a browser (double-click it; it needs no server and no internet). It has 7 steps with a line to say aloud at each, sliders for temperature and shift and a selector for the two lesson examples, 2 questions to answer before you look, and a Python program that prints the same numbers. First calculate the probabilities at T = 1 and T = 2 by hand.

Look first at the group on the far left, `T = 0.25`: one tall bar near 0.98 and two bars that are almost invisible. Then move right, one group at a time. The tall bar comes down and the short bars come up, and at `T = 10` all three stand close to the dashed line at one third, the uniform value. The horizontal axis is the temperature; the vertical axis is probability; each class keeps its own colour and its own hatch pattern (stripes, dots, crosses) in every group. Conclude: temperature moves the distribution between "all on the best class" and "uniform" without ever changing which class is first.

**Common mistake.** Treating the scores as if they were already weights, and "normalizing" by dividing each score by the sum of the scores. The snippet runs that wrong rule.

<!-- run:073-05 -->
```python
scores = [2.0, 1.0, 0.0]
total = sum(scores)
print("wrong: divide each score by the sum of scores ->", [round(z / total, 6) for z in scores])

shifted = [z + 10.0 for z in scores]
total = sum(shifted)
print("same scores plus 10, same wrong rule ->", [round(z / total, 6) for z in shifted])

signed = [1.0, -1.0, 0.0]
try:
    print([z / sum(signed) for z in signed])
except ZeroDivisionError as e:
    print("scores (1, -1, 0):", type(e).__name__, "-", e)

signed = [1.0, -2.0, 0.0]
print("scores (1, -2, 0) ->", [z / sum(signed) for z in signed])
```
<!-- out:073-05 -->
```text
wrong: divide each score by the sum of scores -> [0.666667, 0.333333, 0.0]
same scores plus 10, same wrong rule -> [0.363636, 0.333333, 0.30303]
scores (1, -1, 0): ZeroDivisionError - float division by zero
scores (1, -2, 0) -> [-1.0, 2.0, -0.0]
```

The first line looks plausible, which is why the mistake survives: `(0.667, 0.333, 0)` adds to one. Three things show it is wrong. First, the third class has probability exactly 0, and softmax never gives 0. Second, adding 10 to every score changes the answer to `(0.364, 0.333, 0.303)`, so the rule is not shift invariant, although scores carry meaning only through differences. Third, with scores `(1, −1, 0)` the sum is zero and Python raises `ZeroDivisionError`, and with `(1, −2, 0)` the "probabilities" are `−1`, `2` and `−0`: a negative probability and one larger than 1. How to notice: any normalization of scores that has no `exp` in it is suspect, and a test with a negative score exposes it at once. The repair is the definition: exponentiate first.

**Why a researcher cares.** Softmax is the last step of every Transformer and the middle step of every attention layer. In this repository, [code/transformer.py](../../../code/transformer.py) line 64 is `attn = scores.softmax(dim=-1)`: each row of attention scores becomes a row of weights that add to one. Line 342 is `logp = logits.log_softmax(dim=-1).view(-1, V)`: the model's output scores become log-probabilities for the training loss. Line 394 uses `log_softmax` again to score candidate continuations during beam search. The main tutorial walks line 64 in [Transformer line by line, part 2, section L2.6](../../../tutorial/00_transformer_line_by_line_2_attention_and_masks.md). Temperature appears in generation: [part 7, section T7.23](../../../tutorial/00_transformer_line_by_line_7_greedy_and_beam_decoding.md) divides the logits by a temperature before sampling a token. When this section is misunderstood, the usual research errors are: reading a single logit as a confidence (only differences mean anything); comparing logits between two models whose outputs differ by a constant per row and concluding the models disagree; and reporting results "at temperature 0.7" for one system and "at temperature 1" for another as if the two distributions were comparable.

## Derive the gradient and Hessian before naming the loss

Differentiate the exponential sum and then the logarithm:
∂A/∂z_i=exp(z_i)/Σ_j exp(z_j)=p_i. Differentiating
p_i=exp(z_i−A(z)) gives

```text
∂p_i/∂z_j = p_i(δ_ij−p_j).
```

The Kronecker delta comes from ∂z_i/∂z_j. In matrix form the derivative
of p, which is also the Hessian of A, is

```text
H(z)=diag(p)−ppᵀ.
```

Now fix t_i≥0 and Σ_i t_i=1. Define log loss (cross-entropy with this fixed
target) by

```text
L_t(z)=−Σ_i t_i log p_i(z)=A(z)−tᵀz
∇L_t(z)=p(z)−t
H_L(z)=diag(p)−ppᵀ.
```

A zero target weight contributes zero because each finite-logit log p_i
is finite. The target is fixed during differentiation. Since Σp_i=Σt_i=1,
the gradient sums to zero. Since H1=p−p(Σp_i)=0, common shifts form a
null direction. Also L_t(z+c1)=L_t(z); the target unit sum is essential.
Changing t into arbitrary weights of a different total changes this formula.

For a fixed feature vector x∈ℝ^d and scores z=Wᵀx+b with W of shape(d,K),
the chain rule gives ∇_W L=x(p−t)ᵀ and ∇_b L=p−t. This is a derivative
for fixed features and this affine score map. It does not claim that a
network with trainable nonlinear features is a convex optimization problem,
or that every collection of targets can be fit by one such W.

### Step by step: derive the gradient and Hessian before naming the loss

**A correction to the text above.** The phrase "the target unit sum is essential" applies to the expression `A(z) − tᵀz`, not to shift invariance of the weighted loss. For any fixed weights with total `s = Σ_i t_i`, substituting `log p_i = z_i − A(z)` gives `−Σ_i t_i log p_i = sA(z) − tᵀz`. A common shift changes this by `sc − cΣ_i t_i = 0`. Unit mass is needed to replace `sA` by `A`. With total 2, the weighted loss is `2A − tᵀz` and stays invariant, while `A − tᵀz` changes by `−c`. Read exercise 2 below as asking which target premise is needed for the expression `A − tᵀz`; its worked solution already makes this distinction.

The section above differentiates three functions in about ten lines. This part does each derivative one entry at a time, with the numbers of the running example `z = (2, 1, 0)`, `p ≈ (0.665241, 0.244728, 0.090031)`, and then checks every result against a numerical slope.

Two words first. A **partial derivative** `∂f/∂z_j` is the rate at which `f` changes when the single input `z_j` changes and every other input is held still (lesson 045). The **gradient** `∇f` is the vector that lists all the partial derivatives, one per input.

#### Idea 1: the derivative of log-sum-exp is softmax

The section states `∂A/∂z_i = exp(z_i)/Σ_j exp(z_j) = p_i`.

**Say it aloud.** "The partial derivative of A with respect to z sub i equals p sub i." By meaning: "if score i goes up by a small amount, the log-normalizer goes up by that amount times the probability of class i." Do not say "the derivative of A is one": that would be true if `A` were the plain sum of the scores, and it is not.

**How to think about it.** `A` is a chain of three operations: exponentiate each score, add, take the logarithm. The chain rule (lesson 040) says: differentiate the outside operation, then multiply by the derivative of what is inside. Ask which terms of the inside sum contain `z_i`. Only one does: `exp(z_i)`. Every other term is a constant when `z_i` alone moves.

**By hand, every step.** Take `K = 3` and differentiate with respect to `z_1`. Write `N = exp(z_1) + exp(z_2) + exp(z_3)` for the normalizer, so `A = log N`.

1. Outside function: the derivative of `log N` with respect to `N` is `1/N`. (Derivative of the logarithm, lesson 041.)
2. Inside function: differentiate `N` with respect to `z_1`, term by term. (Sum rule.)
3. The first term gives `exp(z_1)`. (The derivative of `exp(x)` is `exp(x)`.)
4. The second term, `exp(z_2)`, does not contain `z_1`. Its derivative is 0. (Derivative of a constant.)
5. The third term, `exp(z_3)`, does not contain `z_1`. Its derivative is 0.
6. So `∂N/∂z_1 = exp(z_1) + 0 + 0 = exp(z_1)`.
7. Chain rule: `∂A/∂z_1 = (1/N) × exp(z_1) = exp(z_1)/N`.
8. Recognize the definition of softmax: `exp(z_1)/N = p_1`.

The same eight steps with `z_2` or `z_3` in place of `z_1` give `p_2` and `p_3`. So the gradient of `A` is the whole probability vector: `∇A(z) = p(z)`.

With numbers: `∂A/∂z_1 ≈ 7.389056/11.107338 ≈ 0.665241`. Check by a different route, a small actual change: raise `z_1` from 2 to 2.01. The new normalizer is `exp(2.01) + exp(1) + exp(0) ≈ 7.463317 + 2.718282 + 1 = 11.181599`, and `log(11.181599) ≈ 2.414269`. `A` rose by `2.414269 − 2.407606 = 0.006663`. The derivative predicts a rise of `0.665241 × 0.01 ≈ 0.006652`. The two agree to about one part in a thousand of the step, which is what a first-order prediction with a step of 0.01 should give.

#### Idea 2: how each probability responds to each score

The section states `∂p_i/∂z_j = p_i(δ_ij − p_j)`.

**Say it aloud.** "The partial derivative of p sub i with respect to z sub j equals p sub i times the quantity delta i j minus p sub j." The symbol `δ_ij` is the **Kronecker delta**: it is 1 when the two indices are the same number and 0 when they differ. Say "delta i j". It is a way to write two cases in one formula:

- same index, `i = j`: `∂p_i/∂z_i = p_i(1 − p_i)`. "Raising a class's own score raises its probability, at the rate p times one minus p."
- different indices, `i ≠ j`: `∂p_i/∂z_j = −p_i p_j`. "Raising another class's score lowers this class's probability, at the rate p i times p j."

**How to think about it.** There are `K` outputs and `K` inputs, so there are `K × K` partial derivatives. Arrange them in a table with one row per output `i` and one column per input `j`. That table is called the **Jacobian** of softmax. What kind of numbers should it hold? The diagonal should be positive (own score up, own probability up). Everything off the diagonal should be negative (the probabilities compete for a total of one). Each row should add to zero, because adding the same small amount to every score changes no probability (Idea 4 of the previous part). Each column should add to zero too, because the probabilities always add to one, so their changes must cancel.

**By hand, every step.** Use the form `p_i = exp(z_i − A(z))` from the section.

1. Outside function: the derivative of `exp(u)` with respect to `u` is `exp(u)`. Here `u = z_i − A(z)`, and `exp(u) = p_i`.
2. Inside function: `∂u/∂z_j = ∂z_i/∂z_j − ∂A/∂z_j`. (Difference rule.)
3. `∂z_i/∂z_j` is 1 if `i` and `j` are the same input and 0 if not. That is `δ_ij`.
4. `∂A/∂z_j = p_j`. (Idea 1.)
5. So `∂u/∂z_j = δ_ij − p_j`.
6. Chain rule: `∂p_i/∂z_j = p_i × (δ_ij − p_j)`.

With the exact probabilities `p = (1/2, 1/4, 1/4)`:

- `∂p_1/∂z_1 = (1/2)(1 − 1/2) = 1/4`.
- `∂p_1/∂z_2 = (1/2)(0 − 1/4) = −1/8`.
- `∂p_1/∂z_3 = (1/2)(0 − 1/4) = −1/8`.

Check by a different route: the row must add to zero. `1/4 − 1/8 − 1/8 = 0`. It does. These three numbers are the first row of the Hessian that the section "Worked exact derivative example" prints.

The matrix form `H = diag(p) − ppᵀ` says the same thing. `diag(p)` is the square table with the entries of `p` on the diagonal and zeros elsewhere: it holds the `p_i δ_ij` part. `ppᵀ` is the table whose entry in row `i`, column `j` is `p_i p_j` (the **outer product** of `p` with itself): it holds the `p_i p_j` part.

**In Python, line by line.** The snippet checks both formulas with a **central finite difference**. For a function `f` of one number, the central difference with step `h` is `(f(x + h) − f(x − h)) / (2h)`: the slope of the straight line through the two points on either side of `x`. For small `h` it is close to the derivative. This is a numerical check, not a proof; its value is that it does not use the formula being checked.

<!-- run:073-06 -->
```python
import math

def softmax(scores):
    m = max(scores)
    weights = [math.exp(z - m) for z in scores]
    total = sum(weights)
    return [w / total for w in weights]

def log_sum_exp(scores):
    m = max(scores)
    return m + math.log(sum(math.exp(z - m) for z in scores))

scores = [2.0, 1.0, 0.0]
p = softmax(scores)
h = 1e-6

print("dA/dz_j by central differences, beside p_j")
for j in range(3):
    up = list(scores)
    up[j] = up[j] + h
    down = list(scores)
    down[j] = down[j] - h
    slope = (log_sum_exp(up) - log_sum_exp(down)) / (2 * h)
    print(f"  j={j + 1}: finite difference {slope:.6f}   p_j {p[j]:.6f}")

print("dp_i/dz_j by central differences, beside p_i (delta_ij - p_j)")
for i in range(3):
    row_fd = []
    row_formula = []
    for j in range(3):
        up = list(scores)
        up[j] = up[j] + h
        down = list(scores)
        down[j] = down[j] - h
        row_fd.append((softmax(up)[i] - softmax(down)[i]) / (2 * h))
        delta = 1.0 if i == j else 0.0
        row_formula.append(p[i] * (delta - p[j]))
    print("  i=%d  finite " % (i + 1) + " ".join(f"{x:9.6f}" for x in row_fd))
    print("       formula " + " ".join(f"{x:9.6f}" for x in row_formula))
    print("       row sum of formula " + f"{abs(sum(row_formula)):.6f}")
```
<!-- out:073-06 -->
```text
dA/dz_j by central differences, beside p_j
  j=1: finite difference 0.665241   p_j 0.665241
  j=2: finite difference 0.244728   p_j 0.244728
  j=3: finite difference 0.090031   p_j 0.090031
dp_i/dz_j by central differences, beside p_i (delta_ij - p_j)
  i=1  finite  0.222695 -0.162803 -0.059892
       formula  0.222695 -0.162803 -0.059892
       row sum of formula 0.000000
  i=2  finite -0.162803  0.184836 -0.022033
       formula -0.162803  0.184836 -0.022033
       row sum of formula 0.000000
  i=3  finite -0.059892 -0.022033  0.081925
       formula -0.059892 -0.022033  0.081925
       row sum of formula 0.000000
```

Line by line:

- `softmax` and `log_sum_exp` both subtract the maximum `m`. This leaves softmax unchanged, but changes log-sum-exp from `A(z)` to `A(z) − m`. The return statement of `log_sum_exp` adds `m` back. For `(2, 1, 0)`, the original and centered log-sum-exp values are about `2.407606` and `0.407606`.
- `h = 1e-6` is the step, one millionth.
- `up = list(scores)` makes a copy of the list, so that changing `up` does not change `scores`. `up[j] = up[j] + h` raises one score. `down` lowers the same score.
- `slope = (log_sum_exp(up) - log_sum_exp(down)) / (2 * h)` is the central difference for `A`. The three printed slopes equal `p_1`, `p_2`, `p_3` to six places.
- The double loop builds one row of the Jacobian at a time. `row_fd` holds the finite differences; `row_formula` holds `p_i(δ_ij − p_j)`, where `delta = 1.0 if i == j else 0.0` is the Kronecker delta written as a Python conditional expression.
- `abs(sum(row_formula))` prints the size of the row sum; it is zero to six places in every row.

Read the table. The diagonal entries `0.222695`, `0.184836`, `0.081925` are positive. Every other entry is negative. The table is symmetric: the entry in row 1, column 2 equals the entry in row 2, column 1 (`−0.162803`), because `p_1 p_2 = p_2 p_1`.

#### Idea 3: the log loss, and why it equals `A(z) − tᵀz`

The section defines `L_t(z) = −Σ_i t_i log p_i(z)` and rewrites it as `A(z) − tᵀz`.

**Say it aloud.** "L sub t of z equals minus the sum over i of t sub i times log p sub i of z." By meaning: "the loss is the average, weighted by the target, of how surprising each class was to the model." `tᵀz` is "t transpose z", the dot product `t_1 z_1 + … + t_K z_K`, one number. The loss has several names for the same formula: **log loss**, **cross-entropy loss**, and **negative log-likelihood** when the target is one-hot. Many texts write `y` for the target; this lesson's section writes `t`. The gradient below is `p − t` here and `p − y` there, and they are the same statement.

**How to think about it.** For a **one-hot** target (weight 1 on the true class `c`, weight 0 on every other class) the sum has one surviving term, and the loss is `−log p_c`: minus the log-probability the model gave to the true class. What values can it take? If the model gave the true class probability 1, the loss is `−log 1 = 0`, the best possible. If the model gave it probability `1/K` (no preference), the loss is `log K`. As the probability of the true class approaches 0, the loss grows without bound. So the loss is a number from 0 upward, small when the model was right and confident, large when it was wrong and confident.

**By hand, every step.** Derive `L_t(z) = A(z) − tᵀz`. What may be assumed: `log p_i = z_i − A(z)` (previous part, Idea 2) and `Σ_i t_i = 1`.

1. Start: `L_t(z) = −Σ_i t_i log p_i`.
2. Substitute `log p_i = z_i − A`: `L_t(z) = −Σ_i t_i (z_i − A)`.
3. Distribute `t_i` and split the sum: `L_t(z) = −Σ_i t_i z_i + Σ_i t_i A`. (Distributive law; the minus sign turns `−A` into `+A`.)
4. `A` does not depend on `i`, so take it outside the second sum: `Σ_i t_i A = A Σ_i t_i`.
5. Use the hypothesis `Σ_i t_i = 1`: the second sum is `A`. This is the one place where the unit total of the target is used. If the target added to 2, this term would be `2A` (the section's exercise 2).
6. Recognize the first sum as the dot product: `Σ_i t_i z_i = tᵀz`.
7. Result: `L_t(z) = A(z) − tᵀz`.

With numbers: `z = (2, 1, 0)` and the one-hot target `t = (0, 1, 0)` (the second class is the true one). `A ≈ 2.407606` to six places. `tᵀz = 0×2 + 1×1 + 0×0 = 1`. Thus `L = A − 1 ≈ 2.407606 − 1 = 1.407606`. Check by a different route, keeping the unrounded probability: `p_2 = exp(1)/(exp(2) + exp(1) + 1)` and `−log p_2 ≈ 1.407606` to six places. If instead you use the displayed rounded probability, `−log(0.244728) ≈ 1.407608`. That last-digit difference comes from rounding the input before taking its logarithm.

#### Idea 4: the gradient of the log loss is `p − t`, entry by entry

**Say it aloud.** "The gradient of L sub t with respect to z equals p of z minus t." By meaning: "the direction in which the loss rises fastest is the prediction minus the target; each entry says how much too much probability that class has." Do not say "the gradient is the error rate" or "the gradient is p": the target must be subtracted.

**How to think about it.** The gradient is a vector with one entry per class. Each entry is a difference of two numbers between 0 and 1, so each entry lies between −1 and 1. For a one-hot target the entry of the true class is `p_c − 1`, which is negative: raising the true class's score lowers the loss. Every other entry is `p_j − 0 = p_j`, which is positive: raising a wrong class's score raises the loss. When is the gradient zero? Exactly when `p = t`, the prediction equals the target. The entries always add to zero, because `p` and `t` each add to one. What is held fixed? The target. It is data, not something the derivative moves.

**By hand, every step.** Differentiate `L_t(z) = A(z) − (t_1 z_1 + t_2 z_2 + t_3 z_3)` with respect to each score in turn.

Entry 1, `∂L/∂z_1`:

1. `∂A/∂z_1 = p_1`. (Idea 1.)
2. `∂(t_1 z_1)/∂z_1 = t_1`. (Derivative of a constant times the variable.)
3. `∂(t_2 z_2)/∂z_1 = 0` and `∂(t_3 z_3)/∂z_1 = 0`. (Those terms do not contain `z_1`.)
4. Combine: `∂L/∂z_1 = p_1 − t_1`.

Entry 2, `∂L/∂z_2`: the same four steps with the roles changed give `p_2 − t_2`.

Entry 3, `∂L/∂z_3`: the same four steps give `p_3 − t_3`.

With numbers, for `p ≈ (0.665241, 0.244728, 0.090031)` and `t = (0, 1, 0)`:

- entry 1: `0.665241 − 0 = 0.665241`,
- entry 2: `0.244728 − 1 = −0.755272`,
- entry 3: `0.090031 − 0 = 0.090031`.

Check by a different route: the entries must add to zero. `0.665241 + 0.090031 = 0.755272`, and `0.755272 − 0.755272 = 0`. They do.

A second derivation, which does not go through `A`, shows where the off-diagonal terms of Idea 2 are needed. Start from `L = −log p_2` (one-hot target on class 2). By the chain rule `∂L/∂z_j = −(1/p_2) ∂p_2/∂z_j`. For `j = 2`: `−(1/p_2) p_2 (1 − p_2) = −(1 − p_2) = p_2 − 1`. For `j = 1`: `−(1/p_2)(−p_2 p_1) = p_1`. For `j = 3`: `−(1/p_2)(−p_2 p_3) = p_3`. The same three entries.

**In Python, line by line.** This snippet uses NumPy, the array library. `np.array` builds an array, and arithmetic on arrays works entry by entry.

<!-- run:073-07 -->
```python
import numpy as np

def log_loss(z, y):
    m = z.max()
    d = z - m
    log_s = np.log(np.exp(d).sum())
    return log_s - (y * d).sum()

def softmax(z):
    w = np.exp(z - z.max())
    return w / w.sum()

z = np.array([2.0, 1.0, 0.0])
y = np.array([0.0, 1.0, 0.0])
p = softmax(z)
print("p      ", np.round(p, 6))
print("y      ", y)
print("p - y  ", np.round(p - y, 6), " sum", f"{abs((p - y).sum()):.6f}")
print("loss   ", f"{log_loss(z, y):.6f}", " -log p_2", f"{-np.log(p[1]):.6f}")

h = 1e-6
numeric = np.zeros(3)
for j in range(3):
    e = np.zeros(3)
    e[j] = 1.0
    numeric[j] = (log_loss(z + h * e, y) - log_loss(z - h * e, y)) / (2 * h)
    print(f"entry {j + 1}: loss(z + h e) = {log_loss(z + h * e, y):.9f}  loss(z - h e) = {log_loss(z - h * e, y):.9f}  slope = {numeric[j]:.6f}")
print("largest difference between finite differences and p - y is below 1e-8:", bool(np.abs(numeric - (p - y)).max() < 1e-8))

print("step size h against error of the first entry")
for h in [1e-1, 1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12]:
    e = np.array([1.0, 0.0, 0.0])
    slope = (log_loss(z + h * e, y) - log_loss(z - h * e, y)) / (2 * h)
    print(f"  h = {h:.0e}   error = {abs(slope - (p[0] - y[0])):.1e}")
```
<!-- out:073-07 -->
```text
p       [0.665241 0.244728 0.090031]
y       [0. 1. 0.]
p - y   [ 0.665241 -0.755272  0.090031]  sum 0.000000
loss    1.407606  -log p_2 1.407606
entry 1: loss(z + h e) = 1.407606630  loss(z - h e) = 1.407605299  slope = 0.665241
entry 2: loss(z + h e) = 1.407605209  loss(z - h e) = 1.407606720  slope = -0.755272
entry 3: loss(z + h e) = 1.407606054  loss(z - h e) = 1.407605874  slope = 0.090031
largest difference between finite differences and p - y is below 1e-8: True
step size h against error of the first entry
  h = 1e-01   error = 1.2e-04
  h = 1e-02   error = 1.2e-06
  h = 1e-04   error = 1.2e-10
  h = 1e-06   error = 8.7e-12
  h = 1e-08   error = 4.6e-09
  h = 1e-10   error = 2.4e-07
  h = 1e-12   error = 1.2e-04
```

Line by line:

- `log_loss(z, y)` computes the loss in the stable form the lesson derives later: `log s − Σ y_i d_i` with `d = z − max(z)`. The name `y` is the target, the section's `t`.
- `p - y` is entry-by-entry subtraction; the printed vector is the gradient formula.
- In the loop, `e` is a vector with a single 1 in position `j` and zeros elsewhere, so `z + h * e` raises only score `j`.
- `numeric[j] = (log_loss(z + h * e, y) - log_loss(z - h * e, y)) / (2 * h)` is the central difference for entry `j`. The printed line shows both loss values, so the subtraction can be done by hand: for entry 1, `1.407606630 − 1.407605299 = 0.000001331`, and dividing by `2 × 10⁻⁶` gives `0.6655`, which is `0.665241` once more digits of the two losses are kept.
- The last loop repeats the check for the first entry with seven step sizes and prints the error each time.

Read the last table. From `h = 1e-01` down to `h = 1e-06` the error falls: a smaller step makes the straight line a better stand-in for the curve. Below `1e-06` the error rises again. The cause is rounding: the two loss values agree in more and more of their leading digits, their difference keeps fewer and fewer correct digits, and dividing by a tiny `2h` magnifies what is wrong (lesson 063 calls this cancellation). The digits of the rows from `1e-06` down are rounding noise and can differ slightly on another machine; the shape, down and then up, does not.

**Picture.**

![Left: bars of the prediction p, the one-hot target y and their difference p minus y for three classes. Right: finite-difference error against step size on logarithmic axes, a V shape with its lowest point near a step of one hundred-thousandth](../../figures/073_gradient.png)

Look at the left panel first. For each class there are three bars: the prediction `p` (stripes), the target `y` (dots) and the gradient `p − y` (crosses). Only the true class, class 2, has a gradient bar that points down, to `−0.755`; the two wrong classes have gradient bars equal to their predictions. The three gradient bars add to zero. Then look at the right panel. The horizontal axis is the step `h`, smaller to the right; the vertical axis is the error of the finite difference; both axes are logarithmic. The points fall along the dashed guide (error proportional to `h²`), reach a lowest point near `h = 10⁻⁵`, and then climb. Conclude: `p − y` is the gradient, and a finite-difference check needs a middle-sized step, not the smallest one available.

#### Idea 5: from scores to weights, `∇_W L = x(p − t)ᵀ`

The section's last paragraph takes scores that come from a linear layer, `z = Wᵀx + b`.

**Say it aloud.** "The gradient of L with respect to W equals x times the transpose of p minus t." By meaning: "each weight's derivative is the input feature it multiplies, times the prediction error of the class it feeds."

**How to think about it.** Shapes first. `x` has `d` entries (the features). `W` has shape `(d, K)`: entry `W_ij` connects feature `i` to class `j`. `Wᵀx` has `K` entries, one score per class. `p − t` has `K` entries. The product `x(p − t)ᵀ` is a column of `d` entries times a row of `K` entries, an outer product, of shape `(d, K)`: the same shape as `W`, as a gradient with respect to `W` must be. The paragraph also says what the formula does not claim: it holds for fixed features `x`. In a deep network `x` itself depends on earlier weights, and the whole problem is not convex.

**By hand, every step.** One entry, `∂L/∂W_ij`.

1. Score `j` is `z_j = Σ_r W_rj x_r + b_j`. (Definition of `Wᵀx + b`, written out for one entry. The summation letter is `r`, not `i`, because `i` is already fixed as the row of the one weight being differentiated.)
2. In that sum, only the term `r = i` contains `W_ij`, and there it is multiplied by `x_i`; scores `k ≠ j` use column `k` of `W` and do not contain `W_ij` at all. So `∂z_j/∂W_ij = x_i`, and `∂z_k/∂W_ij = 0` for every other score `k`.
3. Chain rule: `∂L/∂W_ij = Σ_k (∂L/∂z_k)(∂z_k/∂W_ij)`. Only the term `k = j` is not zero.
4. `∂L/∂z_j = p_j − t_j`. (Idea 4.)
5. Result: `∂L/∂W_ij = x_i (p_j − t_j)`.

The snippet for this formula is in "More practice, fully worked", Problem 6; it checks all six entries of a `2 × 3` weight table by finite differences.

**Common mistake.** Differentiating `−log p_c` as if the true class's probability depended only on the true class's score. The wrong reasoning: "`L = −log p_c`, and `p_c` is the softmax entry for class `c`, so only `z_c` matters; the gradient is `−(1 − p_c)` at the true class and 0 elsewhere." It forgets that every score enters the normalizer, so every score moves `p_c`.

<!-- run:073-19 -->
```python
import math

def softmax(scores):
    m = max(scores)
    weights = [math.exp(z - m) for z in scores]
    total = sum(weights)
    return [w / total for w in weights]

def loss(scores, true_class):
    return -math.log(softmax(scores)[true_class])

scores = [2.0, 1.0, 0.0]
true_class = 1
p = softmax(scores)
h = 1e-6

print("entry  wrong rule   right rule   finite difference")
for j in range(3):
    # Wrong: treat p_true as depending on z_j only when j is the true class.
    wrong = -(1.0 - p[j]) if j == true_class else 0.0
    right = p[j] - (1.0 if j == true_class else 0.0)
    up = list(scores)
    up[j] += h
    down = list(scores)
    down[j] -= h
    numeric = (loss(up, true_class) - loss(down, true_class)) / (2 * h)
    print(f"  {j + 1}    {wrong:9.6f}    {right:9.6f}    {numeric:9.6f}")
```
<!-- out:073-19 -->
```text
entry  wrong rule   right rule   finite difference
  1     0.000000     0.665241     0.665241
  2    -0.755272    -0.755272    -0.755272
  3     0.000000     0.090031     0.090031
```

The true-class entry is right by accident, and the other two entries are 0 where the correct values are `0.665241` and `0.090031`. How to notice: the wrong gradient does not add to zero (`−0.755272`), and it disagrees with the finite-difference column. A training loop with this gradient would raise the true class's score and never lower the scores of the wrong classes. The repair is Idea 2: keep the off-diagonal terms `−p_i p_j`.

**Why a researcher cares.** `p − t` is the signal that starts backpropagation in every classifier and every language model. The main tutorial derives the same formula with an average over counted tokens in [Chapter 15, section 15.9 (j)](../../../tutorial/15_backprop_by_hand.md), using the same scores `[2, 1, 0]`, and section 15.10 of that chapter makes the finite-difference check a routine. In [code/transformer.py](../../../code/transformer.py) lines 342 to 349, `label_smoothed_loss` computes `−Σ t_i log p_i` with a soft target `true_dist`; its gradient with respect to the logits is `p − true_dist` divided by the number of counted tokens. Three consequences matter in research. The gradient entries are bounded by 1 in size, so a single example cannot produce an unbounded gradient at the logits. The gradient is zero only when `p = t`, so with one-hot targets it never reaches zero (the section on optimizers below). And a gradient check with a step that is too small reports a "bug" in correct code; the V-shaped curve above is the reason.

## The Hessian is a variance and the shift is its only exact null direction

For v∈ℝ^K put a=Σ_i p_i v_i. Expand the quadratic form:

```text
vᵀHv = Σ_i p_i v_i² − (Σ_i p_i v_i)²
      = Σ_i p_i(v_i−a)² ≥ 0.
```

It is the variance of the coordinate values v_i under weights p_i.
Therefore H is positive semidefinite and L is convex. Because every exact
p_i>0, the sum vanishes exactly when all v_i=a: v is constant. Thus the
nullspace is precisely span{1}. A full-space positive-definite claim would
contradict the shift identity.

Choose the gauge 1ᵀz=0 by subtracting the real arithmetic mean. On the
subspace 1⊥, every nonzero direction has positive curvature. Along any
nonconstant segment in that subspace the second derivative is positive,
so the restriction is strictly convex. This removes the shift ambiguity;
it does not supply a global positive curvature lower bound.

Indeed, with p_min=min_i p_i and 1ᵀv=0,

```text
vᵀHv ≥ p_min Σ_i(v_i−a)²
      = p_min(‖v‖²+K a²) ≥ p_min‖v‖².
```

If |z_i|≤M, each numerator is at least exp(−M) and the denominator is at
most K exp(M), so p_min≥exp(−2M)/K. This supplies a positive lower bound
on that bounded convex domain within the gauge. It becomes arbitrarily
small as logits separate without bound. For binary probabilities tending
to(1,0), H tends to zero, even on the remaining one-dimensional gauge.
Strict convexity on the gauge is compatible with no global strong convexity.

For every fixed K≥2, make that failure explicit with the mean-zero path
z(a)=a(e₁−(1/K)1), where e_i is the coordinate unit vector and a→∞.
Its first probability is exp(a)/(exp(a)+K−1), and every other probability
is 1/(exp(a)+K−1). Thus p(z(a))→e₁ and
H(z(a))=diag(p(z(a)))−p(z(a))p(z(a))ᵀ→0 entry by entry. The fixed unit
vector v=(e₁−e₂)/√2 lies in 1⊥, so vᵀH(z(a))v→0. Any uniform positive
gauge curvature bound μ would require this quantity to be at least μ for
all a, a contradiction. This proves the failure for each K, rather than
only the binary special case.

There is, however, a global upper curvature bound. Row i of H has absolute
sum p_i(1−p_i)+Σ_{j≠i}p_i p_j=2p_i(1−p_i)≤1/2. For an eigenpair Hv=λv,
choose a coordinate r with |v_r| maximal and nonzero. Then
|λ||v_r|≤Σ_j |H_rj||v_j|≤(1/2)|v_r|. Hence all eigenvalues lie in[0,1/2]
and ‖H‖₂≤1/2. Integrating the Hessian along a segment gives
‖∇L(y)−∇L(x)‖≤(1/2)‖y−x‖. This is a global smoothness bound, not a
global strong-convexity bound. Binary p=(1/2,1/2) attains curvature 1/2.

### Step by step: the Hessian is a variance and the shift is its only exact null direction

This section of the lesson is the densest. It answers one question: what is the shape of the loss surface over the scores? The answers are: it curves upward or is flat in every direction (convex); it is exactly flat along one direction, the common shift; in every other direction it curves upward, but the curvature can be as small as you like; and the curvature along a direction of length one is never larger than 1/2. (Here the curvature along a direction `v` is the number `vᵀHv` defined below; it grows with the square of the length of `v`, so the bounds are stated for directions of length one.)

Words used below, each with its one-line meaning. The **Hessian** `H` is the square table of second partial derivatives (lesson 047); here `H = diag(p) − ppᵀ`. For a direction `v`, the number `vᵀHv` is the **quadratic form**: the second derivative of the loss along the straight line through `z` in the direction `v`, a positive value meaning the surface bends upward along that line. A matrix is **positive semidefinite** when `vᵀHv ≥ 0` for every `v`. A function whose Hessian is positive semidefinite everywhere is **convex** (lesson 048). The **nullspace** of `H` is the set of directions `v` with `Hv = 0` (lesson 025).

#### Idea 1: `vᵀHv` is the variance of the entries of `v` under the weights `p`

**Say it aloud.** "v transpose H v equals the sum over i of p sub i times v sub i squared, minus the square of the sum over i of p sub i times v sub i." By meaning: "the curvature in direction v is the mean of the squares minus the square of the mean, where the entries of v are averaged with the probabilities as weights." That is the variance formula of lesson 055. Do not say "H is the variance": `H` is a matrix; the variance is the number `vᵀHv`, and it depends on the direction.

**How to think about it.** Imagine a random draw that returns the number `v_i` with probability `p_i`. Its mean is `a = Σ p_i v_i`. Its variance is the weighted average of the squared distances `(v_i − a)²`. A variance is a sum of squares with positive weights, so it cannot be negative: that is why the loss is convex. When is a variance zero? Only when every value the draw can return equals the mean, which means all the `v_i` are the same number. A vector whose entries are all equal is a multiple of the ones vector: the common shift. So the only flat direction is the shift. Where is the hypothesis `p_i > 0` used? In "every value the draw can return": if some `p_i` were zero, `v_i` could differ from the mean at no cost, and there would be more flat directions. Finite scores give `p_i > 0` for every class, so this does not happen in exact arithmetic.

**By hand, every step.** First the general identity. What is to be shown: `vᵀHv = Σ_i p_i (v_i − a)²` with `a = Σ_i p_i v_i`. What may be assumed: `H = diag(p) − ppᵀ` and `Σ_i p_i = 1`.

1. Split the quadratic form: `vᵀHv = vᵀ diag(p) v − vᵀ p pᵀ v`. (Distributive law for matrices.)
2. First term: `diag(p) v` is the vector with entries `p_i v_i`. Its dot product with `v` is `Σ_i p_i v_i²`.
3. Second term: `pᵀv` is the number `Σ_i p_i v_i = a`, and `vᵀp` is the same number. So `vᵀ p pᵀ v = a × a = a²`.
4. So `vᵀHv = Σ_i p_i v_i² − a²`.
5. Now expand the claimed right side: `Σ_i p_i (v_i − a)² = Σ_i p_i (v_i² − 2a v_i + a²)`. (Square of a difference.)
6. Split into three sums: `Σ_i p_i v_i² − 2a Σ_i p_i v_i + a² Σ_i p_i`.
7. The middle sum is `a` by definition, so the middle term is `−2a²`. The last sum is 1 (this is where `Σ p_i = 1` is used), so the last term is `a²`.
8. Combine: `Σ_i p_i v_i² − 2a² + a² = Σ_i p_i v_i² − a²`. This equals step 4. The identity is proved.

Now with numbers: `p = (1/2, 1/4, 1/4)` and `v = (1, −1, 0)`.

1. Weighted mean: `a = (1/2)(1) + (1/4)(−1) + (1/4)(0) = 1/2 − 1/4 = 1/4`.
2. Weighted mean of squares: `(1/2)(1) + (1/4)(1) + (1/4)(0) = 3/4`.
3. Mean of squares minus square of mean: `3/4 − (1/4)² = 3/4 − 1/16 = 12/16 − 1/16 = 11/16`.

Check by a different route, the centered form. `v_1 − a = 3/4`, squared `9/16`, times `1/2` gives `9/32 = 18/64`. `v_2 − a = −5/4`, squared `25/16`, times `1/4` gives `25/64`. `v_3 − a = −1/4`, squared `1/16`, times `1/4` gives `1/64`. Total: `(18 + 25 + 1)/64 = 44/64 = 11/16`. The check agrees, and `11/16` is the "curvature" the section "Worked exact derivative example" prints.

#### Idea 2: the common shift is a null direction, and the only one

**Say it aloud.** "H times the ones vector equals the zero vector." By meaning: "the gradient does not change when all scores move together." "The nullspace of H is the span of the ones vector": "the flat directions are exactly the common shifts and nothing else."

**How to think about it.** There are two separate claims. *The shift is flat*: this is shift invariance again, now seen in the second derivative. *Nothing else is flat*: this needs the variance argument and `p_i > 0`. The section then says "a full-space positive-definite claim would contradict the shift identity". **Positive definite** means `vᵀHv > 0` for every nonzero `v`; the shift direction gives `vᵀHv = 0`, so `H` is not positive definite. It is only positive semidefinite.

**By hand, every step.** Show `H1 = 0` one entry at a time. Entry `i` of `H1` is the sum of row `i` of `H`.

1. Row `i` of `diag(p)` has the single nonzero entry `p_i`. Its sum is `p_i`.
2. Row `i` of `ppᵀ` has entries `p_i p_1, p_i p_2, …, p_i p_K`. Its sum is `p_i (p_1 + … + p_K) = p_i × 1 = p_i`. (Common factor; `Σ p_j = 1`.)
3. Row `i` of `H` sums to `p_i − p_i = 0`.

With `p = (1/2, 1/4, 1/4)`, row 1 of `H` is `(1/4, −1/8, −1/8)` and `1/4 − 1/8 − 1/8 = 0`.

**A gauge.** Because shifting changes nothing, each probability vector comes from infinitely many score vectors. A **gauge** is a rule that picks one of them. The section's rule is "the scores add to zero", written `1ᵀz = 0`. To put any score vector into that gauge, subtract the mean of its entries from each entry. For `z = (2, 1, 0)` the mean is 1 and the gauge representative is `(1, 0, −1)`. The set of all vectors whose entries add to zero is written `1⊥` ("ones perp"): the directions perpendicular to the ones vector.

#### Idea 3: curvature has no positive floor

The section proves two things about how small the curvature can be. On a bounded set of scores it stays above a positive number. Over all scores it does not.

**Say it aloud.** "v transpose H v is at least p min times the squared length of v, for v in ones perp": "in the gauge, along a direction of length one, the curvature is at least the smallest probability." Do not drop "of length one": `vᵀHv` grows with the square of the length of `v`, so a short vector in `1⊥` can have a curvature far below `p_min`. For `p = (1/2, 1/4, 1/4)` and `v = (0.1, −0.1, 0)`, `vᵀHv = 0.01 × 11/16 = 0.006875`, below `p_min = 0.25`, and the bound still holds because `p_min ‖v‖² = 0.25 × 0.02 = 0.005`. "If every score is at most M in absolute value, p min is at least e to the minus two M, over K."

**How to think about it.** **Strictly convex** means: along every straight line (in the gauge) the function bends upward, with no flat stretch. **Strongly convex** means more: there is one positive number `μ` such that the curvature is at least `μ` everywhere along every unit direction in the domain (lesson 048). The loss here is strictly convex in the gauge and not globally strongly convex there. With a suitable step size, smooth strongly convex functions have a geometric convergence guarantee: the error bound shrinks by a fixed factor per step. Smooth convex functions with a finite minimizer still have a sublinear function-value guarantee without a positive global curvature floor. An unattained infimum needs separate analysis.

For this loss, the ceiling `1/2` proved in Idea 4 makes rate-1 gradient descent satisfy `L(z_k) − L(z*) ≤ ‖z_0 − z*‖²/(2k)` for `k ≥ 1`, provided a finite minimizer `z*` exists (Sources, item 13). Here `z_k` is the score vector after `k` steps. To see why, put `g_j = ∇L(z_j)` and `z_{j+1} = z_j − g_j`. Smoothness gives a decrease of at least `‖g_j‖²/2`; convexity gives `L(z_j) − L(z*) ≤ g_jᵀ(z_j − z*)`. Combining them bounds the next loss gap by `g_jᵀ(z_j − z*) − ‖g_j‖²/2`. Expanding the square shows that this equals `(‖z_j − z*‖² − ‖z_{j+1} − z*‖²)/2`. Add over `j = 0, …, k−1`: intermediate squared distances cancel. Since the losses decrease, the sum of those `k` gaps is at least `k` times the last gap. Divide by `k` to obtain the bound. No positive curvature floor was used.

**By hand, every step.** First the section's chain `vᵀHv ≥ p_min Σ_i(v_i − a)² = p_min(‖v‖² + K a²) ≥ p_min‖v‖²`. What may be assumed: Idea 1 (`vᵀHv = Σ_i p_i (v_i − a)²` with `a = Σ_i p_i v_i`), `p_i ≥ p_min` for every `i`, and `1ᵀv = Σ_i v_i = 0` (`v` is in the gauge). `‖v‖² = Σ_i v_i²` is the squared length of `v` (lesson 022). Note that `a` is the weighted mean of the entries of `v`; it need not be zero even though the plain sum of the entries is.

1. Each term `p_i (v_i − a)²` is at least `p_min (v_i − a)²`, because `p_i ≥ p_min` and `(v_i − a)² ≥ 0` (multiplying a nonnegative number by a larger factor cannot make it smaller).
2. Add over `i` and take the common factor `p_min` outside the sum: `vᵀHv ≥ p_min Σ_i (v_i − a)²`.
3. Expand each square: `(v_i − a)² = v_i² − 2a v_i + a²`. (Square of a difference.)
4. Split the sum into three: `Σ_i (v_i − a)² = Σ_i v_i² − 2a Σ_i v_i + Σ_i a²`. (The sum of a sum is the sum of the sums; `a` is the same number in every term, so `2a` comes outside.)
5. The first sum is `‖v‖²` by definition.
6. The middle sum is `Σ_i v_i = 1ᵀv = 0`. This is where the gauge condition is used: the cross term vanishes.
7. The last sum adds the same number `a²` once for each of the `K` classes: `K a²`.
8. So `Σ_i (v_i − a)² = ‖v‖² + K a²`, and `vᵀHv ≥ p_min(‖v‖² + K a²)`.
9. `K a² ≥ 0`, so dropping it can only make the right side smaller: `vᵀHv ≥ p_min ‖v‖²`.

With numbers: `p = (1/2, 1/4, 1/4)`, so `p_min = 1/4`, and `v = (1, −1, 0)`, whose entries add to zero. From Idea 1, `a = 1/4` and `vᵀHv = 11/16 = 44/64`. Directly, `Σ_i (v_i − a)² = (3/4)² + (−5/4)² + (−1/4)² = 9/16 + 25/16 + 1/16 = 35/16`. By step 8, `‖v‖² + K a² = 2 + 3 × 1/16 = 35/16`. The two routes agree. The chain reads `44/64 ≥ (1/4)(35/16) = 35/64 ≥ (1/4)(2) = 32/64`, true at each step. Without the gauge condition step 6 fails: for `v = (1, 1, 1)`, the shift direction, `a = 1` and `Σ_i v_i = 3`, so the middle term is `−2 × 1 × 3 = −6`, which cancels `‖v‖² + K a² = 3 + 3 = 6`, and `Σ_i (v_i − a)² = 0`. The final bound would claim `vᵀHv ≥ (1/4) × 3 = 3/4`, but `vᵀHv = 0` there.

Next, why `p_min ≥ exp(−2M)/K` when every `|z_i| ≤ M`.

1. The top of `p_i` is `exp(z_i)`. Since `z_i ≥ −M` and `exp` is increasing, `exp(z_i) ≥ exp(−M)`.
2. The bottom is a sum of `K` terms, each `exp(z_j) ≤ exp(M)` because `z_j ≤ M`. So the bottom is at most `K exp(M)`.
3. A fraction with a smaller top or a larger bottom is smaller, so `p_i ≥ exp(−M) / (K exp(M))`.
4. `exp(−M)/exp(M) = exp(−2M)`. So `p_i ≥ exp(−2M)/K`.

With numbers: `K = 3`, `M = 2`. The bound is `exp(−4)/3 ≈ 0.018316/3 ≈ 0.006105`. For `z = (2, 1, 0)` the smallest probability is `0.090031`, which is above the bound, as it must be. For `M = 20` the bound is `exp(−40)/3 ≈ 1.4 × 10⁻¹⁸`: still positive, and useless in practice. That is the meaning of "it becomes arbitrarily small as logits separate without bound".

The path that shows there is no floor: `z(a) = a(e₁ − (1/K)1)`. For `K = 3` this is `z(a) = (2a/3, −a/3, −a/3)`: the first score is pushed up, the others down, and the entries add to zero for every `a`. The snippet below prints the curvature along a fixed direction as `a` grows.

#### Idea 4: curvature has the ceiling 1/2

**Say it aloud.** "The two-norm of H is at most one half": "in no direction of length one is the curvature more than one half." The **eigenvalues** of `H` (lesson 026) are the curvatures along its special perpendicular directions; all of them lie between 0 and 1/2.

**How to think about it.** A ceiling on curvature is called **smoothness** (lesson 048): the gradient cannot change faster than `1/2` times the distance moved. It is the property that makes a fixed step size safe for gradient descent. Notice that a ceiling and a floor are independent facts: this loss has a ceiling of 1/2 and no positive floor.

**By hand, every step.** The absolute row sum of row `i`.

1. The diagonal entry is `p_i − p_i² = p_i(1 − p_i)`, which is positive.
2. Each off-diagonal entry is `−p_i p_j`, with absolute value `p_i p_j`.
3. The sum of the off-diagonal absolute values is `p_i Σ_{j≠i} p_j = p_i (1 − p_i)`. (The other probabilities add to `1 − p_i`.)
4. Total: `p_i(1 − p_i) + p_i(1 − p_i) = 2p_i(1 − p_i)`.
5. The product `p(1 − p)` for `p` between 0 and 1 is largest at `p = 1/2`, where it is `1/4`. (It is a downward parabola with roots 0 and 1; its peak is midway, lesson 013.) So the total is at most `2 × 1/4 = 1/2`.

With `p = (1/2, 1/4, 1/4)`: row 1 gives `2 × 1/2 × 1/2 = 1/2`; rows 2 and 3 give `2 × 1/4 × 3/4 = 3/8`. Check against the actual row 1, `(1/4, −1/8, −1/8)`: the absolute values add to `1/4 + 1/8 + 1/8 = 1/2`. The check agrees.

The section then uses a standard argument: an eigenvalue cannot be larger in size than the largest absolute row sum. Its steps, written out. What may be assumed: `Hv = λv` with `v` not the zero vector, and every absolute row sum of `H` is at most `1/2` (steps 1 to 5 above).

1. Choose a coordinate `r` where `|v_r|` is largest. Because `v` is not zero, `|v_r| > 0`.
2. Read row `r` of `Hv = λv`: `λ v_r = Σ_j H_rj v_j`. (Entry `r` of a matrix times a vector is the dot product of row `r` with the vector.)
3. Take absolute values: `|λ| |v_r| = |Σ_j H_rj v_j| ≤ Σ_j |H_rj| |v_j|`. (`|xy| = |x||y|`, and the triangle inequality: the size of a sum is at most the sum of the sizes.)
4. Every `|v_j| ≤ |v_r|` by the choice of `r`, so `Σ_j |H_rj| |v_j| ≤ (Σ_j |H_rj|) |v_r| ≤ (1/2) |v_r|`.
5. Divide both ends by the positive number `|v_r|`: `|λ| ≤ 1/2`. With `vᵀHv ≥ 0` (Idea 1), every eigenvalue lies in `[0, 1/2]`.

From eigenvalues to `‖H‖₂`. The **two-norm** (operator norm) of a matrix, `‖H‖₂`, is the largest factor by which it can lengthen a vector: the largest `‖Hv‖` over vectors with `‖v‖ = 1` (lesson 029). For a general matrix it is the largest singular value, which can exceed the largest eigenvalue. Here `H` is **symmetric**: `H_ij = p_i δ_ij − p_i p_j` does not change when `i` and `j` are swapped. For a symmetric matrix the singular values are the absolute values of the eigenvalues (lesson 028, spectral theorem), so `‖H‖₂ = largest |λ| ≤ 1/2`. Symmetry is also what makes the spoken reading above right: for a symmetric positive semidefinite `H`, the largest `vᵀHv` over unit vectors `v` equals the largest eigenvalue.

From `‖H‖₂ ≤ 1/2` to the smoothness bound `‖∇L(y) − ∇L(x)‖ ≤ (1/2)‖y − x‖`. Walk along the segment `x + s(y − x)` for `s` from 0 to 1. The rate of change of the gradient along it is `H(x + s(y − x)) (y − x)` (chain rule, lesson 046), so by the fundamental theorem of calculus applied to each entry (lesson 044), `∇L(y) − ∇L(x) = ∫₀¹ H(x + s(y − x)) (y − x) ds`. The length of an integral is at most the integral of the length, and each integrand has length at most `‖H‖₂ ‖y − x‖ ≤ (1/2)‖y − x‖`; an interval of length 1 gives the bound.

**In Python, line by line.** NumPy. `np.diag(p)` builds the diagonal table, `np.outer(p, p)` builds the table of products `p_i p_j`, `@` is matrix multiplication, and `np.linalg.eigvalsh` returns the eigenvalues of a symmetric matrix in increasing order.

<!-- run:073-08 -->
```python
import numpy as np

def softmax(z):
    w = np.exp(z - z.max())
    return w / w.sum()

z = np.array([2.0, 1.0, 0.0])
p = softmax(z)
H = np.diag(p) - np.outer(p, p)
print("H = diag(p) - p p^T")
print(np.round(H, 6))
print("H times ones:", np.round(np.abs(H @ np.ones(3)), 12))

v = np.array([1.0, -1.0, 0.0])
quadratic = v @ H @ v
a = (p * v).sum()
variance = (p * (v - a) ** 2).sum()
print("weighted mean a =", f"{a:.6f}")
print("v^T H v       =", f"{quadratic:.6f}")
print("variance route =", f"{variance:.6f}")

eigenvalues = np.linalg.eigvalsh(H)
print("eigenvalues:", np.round(np.abs(eigenvalues), 6))
print("largest eigenvalue <= 1/2:", bool(eigenvalues.max() <= 0.5))

print("curvature along the path z(a) = a (e_1 - ones/3), direction (e_1 - e_2)/sqrt(2)")
u = np.array([1.0, -1.0, 0.0]) / np.sqrt(2.0)
for a in [0.0, 1.0, 2.0, 5.0, 10.0, 20.0]:
    za = a * (np.array([1.0, 0.0, 0.0]) - np.ones(3) / 3.0)
    pa = softmax(za)
    Ha = np.diag(pa) - np.outer(pa, pa)
    print(f"  a = {a:4.1f}   p_1 = {pa[0]:.9f}   u^T H u = {u @ Ha @ u:.3e}")
```
<!-- out:073-08 -->
```text
H = diag(p) - p p^T
[[ 0.222695 -0.162803 -0.059892]
 [-0.162803  0.184836 -0.022033]
 [-0.059892 -0.022033  0.081925]]
H times ones: [0. 0. 0.]
weighted mean a = 0.420512
v^T H v       = 0.733139
variance route = 0.733139
eigenvalues: [0.       0.118553 0.370904]
largest eigenvalue <= 1/2: True
curvature along the path z(a) = a (e_1 - ones/3), direction (e_1 - e_2)/sqrt(2)
  a =  0.0   p_1 = 0.333333333   u^T H u = 3.333e-01
  a =  1.0   p_1 = 0.576116885   u^T H u = 3.277e-01
  a =  2.0   p_1 = 0.786986042   u^T H u = 2.152e-01
  a =  5.0   p_1 = 0.986703291   u^T H u = 1.642e-02
  a = 10.0   p_1 = 0.999909208   u^T H u = 1.135e-04
  a = 20.0   p_1 = 0.999999996   u^T H u = 5.153e-09
```

Line by line:

- `H = np.diag(p) - np.outer(p, p)` is the Hessian at `z = (2, 1, 0)`. It is the same table the finite differences produced in the previous part.
- `H @ np.ones(3)` multiplies `H` by the ones vector. The result is the zero vector: the shift is a null direction.
- `quadratic = v @ H @ v` is `vᵀHv` for `v = (1, −1, 0)`.
- `a = (p * v).sum()` is the weighted mean, and `variance = (p * (v - a) ** 2).sum()` is the centered form. The two routes print the same `0.733139`.
- `np.linalg.eigvalsh(H)` gives three eigenvalues: `0`, `0.118553`, `0.370904`. One is zero (the shift). The largest is below `0.5` (the ceiling).
- The last loop walks along the path `z(a)`. `u` is the fixed direction `(1, −1, 0)/√2`, which has length one and entries adding to zero.

Read the last six lines. As `a` goes from 0 to 20, `p_1` goes from `1/3` to `0.999999996`, and the curvature `uᵀHu` falls from `0.333` to `5 × 10⁻⁹`. It is positive in every row, and it is below any positive floor you might name if `a` is taken large enough.

**Picture.**

![A bell-shaped curve of curvature against score difference for two classes, peaking at one half when the difference is zero and falling toward zero on both sides, with a dashed line at one half](../../figures/073_curvature.png)

This picture is the two-class case, where everything fits on one axis. Look first at the peak: when the two scores are equal, `p = (1/2, 1/2)`, the curvature along the gauge direction touches the dashed line at 1/2, the ceiling. Then follow the curve outward. The horizontal axis is the score difference `z_1 − z_2`; the vertical axis is the second derivative of the loss along the direction `(1, −1)/√2`, which works out to `2p(1 − p)`. At a difference of 8 (square markers) the curvature is about `0.00067`: still positive, almost flat. Conclude: a ceiling at 1/2, reached at one point; no floor above zero.

**Common mistake.** Reading "the loss is convex" as "the Hessian can be inverted", and solving `H step = −gradient` for a Newton step.

A **Newton step** comes from approximating the gradient near the current scores. For a small vector `step`, the first-order approximation is `∇L(z + step) ≈ ∇L(z) + H(z) step`: the Hessian is the derivative of the gradient. At a stationary point the gradient is zero. Set the approximation to zero and subtract `∇L(z)` to obtain `H(z) step = −∇L(z)`. Say: "choose a step that would cancel the gradient in this local linear approximation." It need not cancel the true nonlinear gradient after a full step, and the equation does not imply that `H` is invertible.

<!-- run:073-20 -->
```python
import numpy as np

p = np.array([0.5, 0.25, 0.25])
H = np.diag(p) - np.outer(p, p)
grad = p - np.array([0.0, 1.0, 0.0])

print("rank of H:", np.linalg.matrix_rank(H), "of", H.shape[0])
print("determinant of H:", np.linalg.det(H))
try:
    step = np.linalg.solve(H, -grad)
    print("solve returned", step)
except np.linalg.LinAlgError as e:
    print("np.linalg.solve(H, -grad):", type(e).__name__, "-", e)

# Repair: the pseudoinverse inverts H on the mean-zero directions and ignores the null direction.
step = -np.linalg.pinv(H) @ grad
print("step from the pseudoinverse:", np.round(step, 6), " entries add to", f"{abs(step.sum()):.6f}")
print("H step + grad (should be zero):", np.round(np.abs(H @ step + grad), 12))
```
<!-- out:073-20 -->
```text
rank of H: 2 of 3
determinant of H: 0.0
np.linalg.solve(H, -grad): LinAlgError - Singular matrix
step from the pseudoinverse: [-1.333333  2.666667 -1.333333]  entries add to 0.000000
H step + grad (should be zero): [0. 0. 0.]
```

Three words from lessons 025 and 026. The **rank** of a matrix is the number of independent directions among its columns; `np.linalg.matrix_rank` decides it numerically, with a tolerance. The **determinant** of a square matrix is the single number that is zero exactly when the matrix squashes some nonzero vector to zero. A **singular** matrix is a square matrix with no inverse: its rank is below its size and its determinant is 0. Here `H1 = 0` (Idea 2) puts the ones vector in the nullspace, so `H` is singular by construction.

The rank of `H` is 2, not 3, its determinant is `0.0`, and `np.linalg.solve` raises `LinAlgError: Singular matrix`. With other probabilities, rounding can hide the exact zero, and the solve then returns a step with enormous entries along the ones direction instead of raising an error; that is worse, because nothing stops the program. How to notice: check `H @ ones` before inverting; if it is zero, the matrix is singular by construction. The repair shown is the **pseudoinverse** `np.linalg.pinv`, which inverts `H` on the mean-zero directions and returns zero along the null direction. The step it gives has entries that add to zero, so it stays in the gauge, and it solves the equation exactly: `H step + grad` is the zero vector.

**Why a researcher cares.** Three places. First, saturation: when one attention score is far above the rest, the softmax weights stop responding to the scores, and the gradient through that softmax is close to zero. The main tutorial measures this in [Transformer line by line, part 2, section L2.4.6](../../../tutorial/00_transformer_line_by_line_2_attention_and_masks.md), and it is the stated reason for dividing by `√d_k` on line 57 of [code/transformer.py](../../../code/transformer.py). The fading curvature in the output above is the same fact for the loss. Second, the null direction: the output layer of a classifier has a direction in parameter space (adding a constant to every class's bias) that changes nothing. Second-order methods and curvature measurements at the logits must handle it, or they report a singular matrix. Third, `1/2` bounds curvature when optimizing the logits themselves. For the linear classifier `z = Wᵀx + b` with fixed `x` and `b`, a change `U` in the weights changes the scores by `Uᵀx`. The weight-space curvature in that direction is therefore `(Uᵀx)ᵀH(Uᵀx) ≤ (1/2)‖Uᵀx‖² ≤ (‖x‖²/2)‖U‖_F²`, by the chain rule and Cauchy–Schwarz applied to each column of `U`. The Frobenius norm `‖U‖_F` is the square root of the sum of all squared entries. Thus feature size enters the step-size bound. For scalar `x = 10` and equal binary probabilities, the largest weight curvature is `10²/2 = 50`. With target `(1/2, 1/2)` and weights `(0.01, −0.01)`, a rate-1 weight step raises the loss from about `0.698139` to `4.883457`. The rate safe for logits cannot be copied to weights without this factor. Claiming "the loss is strongly convex, so training converges at a linear rate" from convexity alone is the error this section is written to prevent.

## Positive targets have finite optimizers; target zeros have only an infimum

If every t_i>0, choose z_i=log t_i+c. Since Σt_i=1, normalization yields
p=t, so ∇L=0. Convexity makes it a global minimizer. Conversely any finite
minimizer has zero gradient, so p=t and z_i=log t_i+c. These are exactly
the finite minimizers; choosing a gauge makes the representative unique.
The minimum is H(t)=−Σ_i t_i log t_i.

Now suppose some target entries are zero. A finite real logit still has
p_i>0 there, so p=t cannot hold. The differentiable convex function has
no stationary point and no finite minimizer. We must still determine its
infimum; absence of a stationary point alone does not determine its value.

Let S={i:t_i>0}, a nonempty proper subset. Define H(t) using the convention
0 log 0=0. For u>0, log u≤u−1: the derivative of u−1−log u is 1−1/u,
negative below 1, positive above 1, and the minimum at 1 is 0. Apply this with
u=p_i/t_i on S:

```text
L_t(z)−H(t) = Σ_{i∈S} t_i log(t_i/p_i)
           ≥ Σ_{i∈S}(t_i−p_i)
           = 1−Σ_{i∈S}p_i > 0.
```

The strict inequality uses positive probability outside S. For the reverse
approximation choose z_i=log t_i on S and z_i=−a outside S, where a grows
to infinity. If r=|Sᶜ|, its normalizer is 1+r exp(−a) and

```text
L_t(z)=H(t)+log(1+r exp(−a)) → H(t).
```

Therefore the infimum is H(t), and every finite logit loss is strictly
above it. The missing optimizer would require excluded-class logits to
separate infinitely from the supported ones. Changing the reference gauge
does not make those relative differences finite.

For t=(1/2,1/2,0), z=(0,0,−a) gives
L=log(2+exp(−a))>log 2 for every finite a. Its loss gap is
log(1+exp(−a)/2), a form which can be computed with log1p. For a binary
one-hot target t=(1,0), z=(0,−a) gives L=log(1+exp(−a))>0, tending to zero.
The broader closed-simplex entropy/KL interpretation belongs to 072;
finite logits specifically describe its strictly positive interior.

### Step by step: positive targets have finite optimizers; target zeros have only an infimum

The question of this section: for a fixed target `t`, which scores make the loss as small as possible, and how small is that? The answer depends on whether the target has a zero entry.

Three words. A **minimizer** is an input at which a function takes its smallest value. A **minimum** is that smallest value, and it exists only if some input reaches it. An **infimum** is the greatest lower bound of the values: the largest number that no value goes below. Every minimum is an infimum. An infimum that no input reaches is not a minimum. The standard example: the function `1/x` for `x > 0` has infimum 0 and no minimum, because `1/x` is positive for every `x` and gets as close to 0 as you like.

#### Idea 1: if every target weight is positive, `z = log t` (plus any constant) minimizes the loss

**Say it aloud.** "If every t sub i is greater than zero, the minimizers are z sub i equals log t sub i plus c, for any real c." By meaning: "to make the prediction equal the target, use the logarithms of the target weights as scores; any common shift of them works too." "The minimum is H of t": "the smallest possible loss is the entropy of the target." Here `H(t) = −Σ t_i log t_i` is the entropy from lesson 072. This `H` is a different object from the Hessian matrix `H` of the previous section; the section's text uses the same letter for both, and the argument in parentheses tells them apart: `H(t)` with a probability vector inside is entropy.

**How to think about it.** The gradient is `p − t`. A convex function is at its lowest wherever the gradient is zero (lesson 048). So ask: can `p(z) = t` be solved for `z`? Softmax outputs are all positive, so a solution needs every `t_i > 0`. If that holds, `log t_i` exists and is the natural candidate, because softmax exponentiates and `exp(log t_i) = t_i`. How many solutions? One for each constant `c`, a whole line of them; in the gauge "entries add to zero" there is exactly one.

**By hand, every step.** Take `t = (1/2, 1/4, 1/4)`.

1. Candidate scores: `z = (log(1/2), log(1/4), log(1/4))`.
2. Exponentiate each: `exp(log(1/2)) = 1/2`, `exp(log(1/4)) = 1/4`, `exp(log(1/4)) = 1/4`. (`exp` undoes `log`.)
3. Normalizer: `1/2 + 1/4 + 1/4 = 1`. (This is where `Σ t_i = 1` is used: the weights are already normalized.)
4. Divide each weight by 1: `p = (1/2, 1/4, 1/4) = t`.
5. Gradient: `p − t = (0, 0, 0)`. The candidate is a minimizer.
6. The minimum value is `L = −Σ t_i log p_i` with `p = t`: `−(1/2)log(1/2) − (1/4)log(1/4) − (1/4)log(1/4)`.
7. Use `log(1/2) = −log 2` and `log(1/4) = −2 log 2`: `(1/2)log 2 + (1/4)(2 log 2) + (1/4)(2 log 2) = (1/2 + 1/2 + 1/2) log 2 = (3/2) log 2`.
8. Numerically, with `log 2 ≈ 0.6931472` (seven decimal places): `(3/2) × 0.6931472 = 1.0397208`, so `(3/2) log 2 ≈ 1.039721` to six places. (Starting from the six-place value instead gives `(3/2) × 0.693147 = 1.0397205` exactly, which sits halfway between `1.039720` and `1.039721`; one more digit of `log 2` is needed to decide the sixth place.)

The mean-zero representative: the three candidate scores are `(−log 2, −2 log 2, −2 log 2)`. Their mean is `−(5/3) log 2`. Subtracting the mean gives `((2/3) log 2, −(1/3) log 2, −(1/3) log 2) ≈ (0.462098, −0.231049, −0.231049)`. Check: the three entries add to `(2/3 − 1/3 − 1/3) log 2 = 0`.

The converse, "any finite minimizer has the form `z_i = log t_i + c`", in steps. What may be assumed: `z` is a finite minimizer and every `t_i > 0`.

1. At a minimizer of a differentiable function the gradient is zero (lesson 048), so `p(z) − t = 0`, that is `p_i(z) = t_i` for every `i`.
2. Take the logarithm of both sides (both are positive): `log p_i(z) = log t_i`.
3. By Idea 2 of the first part, `log p_i(z) = z_i − A(z)`. So `z_i − A(z) = log t_i`.
4. Add `A(z)` to both sides: `z_i = log t_i + A(z)`.
5. `A(z)` is one number, the same for every `i`. Name it `c`. Then `z_i = log t_i + c` for every `i`, which is the claimed form.
6. Uniqueness in the gauge: if the entries of `z` add to zero, then adding the equations of step 5 over `i` gives `0 = Σ_i log t_i + K c`, so `c = −(1/K) Σ_i log t_i` is fixed, and with it every `z_i`. For `t = (1/2, 1/4, 1/4)`: `c = −(1/3)(−log 2 − 2 log 2 − 2 log 2) = (5/3) log 2`, which gives the mean-zero representative above.

**In Python, line by line.** The snippet does not use the formula. It starts from scores `(0, 0, 0)` and repeats the gradient-descent step of lesson 048, "new scores = old scores − rate × gradient", with the gradient `p − t`.

<!-- run:073-09 -->
```python
import math

def softmax(scores):
    m = max(scores)
    weights = [math.exp(z - m) for z in scores]
    total = sum(weights)
    return [w / total for w in weights]

def loss(scores, target):
    m = max(scores)
    d = [z - m for z in scores]
    log_s = math.log(sum(math.exp(x) for x in d))
    return log_s - sum(t * x for t, x in zip(target, d))

target = [0.5, 0.25, 0.25]
entropy = -sum(t * math.log(t) for t in target)
print("entropy of target, (3/2) log 2 =", f"{entropy:.6f}", f"{1.5 * math.log(2):.6f}")

z = [0.0, 0.0, 0.0]
rate = 1.0
for step in range(0, 201):
    p = softmax(z)
    grad = [pi - ti for pi, ti in zip(p, target)]
    if step in (0, 1, 2, 5, 20, 200):
        print(f"step {step:3d}  z = [{z[0]:9.6f}, {z[1]:9.6f}, {z[2]:9.6f}]  loss = {loss(z, target):.9f}  largest |grad| below 1e-4: {max(abs(g) for g in grad) < 1e-4}")
    z = [zi - rate * gi for zi, gi in zip(z, grad)]

print("z_1 - z_2 =", f"{z[0] - z[1]:.6f}", "  log(t_1 / t_2) = log 2 =", f"{math.log(2):.6f}")
print("mean-zero representative from the formula:", [f"{x:.6f}" for x in (2 * math.log(2) / 3, -math.log(2) / 3, -math.log(2) / 3)])
print("sum of the final scores:", f"{abs(sum(z)):.6f}")

other = [math.log(t) + 7.0 for t in target]
print("another minimizer, log t + 7:", [f"{x:.6f}" for x in other], " loss =", f"{loss(other, target):.9f}")
```
<!-- out:073-09 -->
```text
entropy of target, (3/2) log 2 = 1.039721 1.039721
step   0  z = [ 0.000000,  0.000000,  0.000000]  loss = 1.098612289  largest |grad| below 1e-4: False
step   1  z = [ 0.166667, -0.083333, -0.083333]  loss = 1.064069931  largest |grad| below 1e-4: False
step   2  z = [ 0.275675, -0.137838, -0.137838]  loss = 1.049463497  largest |grad| below 1e-4: False
step   5  z = [ 0.416311, -0.208155, -0.208155]  loss = 1.040310297  largest |grad| below 1e-4: False
step  20  z = [ 0.462058, -0.231029, -0.231029]  loss = 1.039720771  largest |grad| below 1e-4: True
step 200  z = [ 0.462098, -0.231049, -0.231049]  loss = 1.039720771  largest |grad| below 1e-4: True
z_1 - z_2 = 0.693147   log(t_1 / t_2) = log 2 = 0.693147
mean-zero representative from the formula: ['0.462098', '-0.231049', '-0.231049']
sum of the final scores: 0.000000
another minimizer, log t + 7: ['6.306853', '5.613706', '5.613706']  loss = 1.039720771
```

Line by line:

- `loss(scores, target)` is the stable loss, `log s − Σ t_i d_i`.
- `entropy = -sum(t * math.log(t) for t in target)` is `H(t)`; the first printed line confirms it equals `(3/2) log 2 ≈ 1.039721` to six places.
- `z = [0.0, 0.0, 0.0]` is the starting point, and `rate = 1.0` is the step size. (The curvature ceiling 1/2 from the previous section is why a rate of 1 is safe here.)
- Inside the loop, `grad = [pi - ti for pi, ti in zip(p, target)]` is `p − t`; `zip` pairs the two lists entry by entry.
- `z = [zi - rate * gi for zi, gi in zip(z, grad)]` is one descent step.
- The `if step in (...)` line prints a few chosen steps.

Read the output. The loss falls from `log 3 ≈ 1.098612` to `1.039720771` and stays there: the entropy of the target. The final scores are `(0.462098, −0.231049, −0.231049)`, the mean-zero representative found by hand. They add to zero because the start `(0, 0, 0)` adds to zero and every gradient adds to zero, so no step ever leaves the gauge. The last line evaluates a different minimizer, `log t + 7`: other scores, the same loss.

#### Idea 2: with a zero in the target, the loss has an infimum that no finite scores reach

**Say it aloud.** "For every finite z, L sub t of z is strictly greater than H of t, and the infimum of L sub t is H of t." By meaning: "you can get as close to the entropy of the target as you like, and you never arrive." Do not say "the minimum is H of t" when the target has a zero entry: there is no minimum.

**How to think about it.** Why can `p = t` not hold? Because finite scores give every class a positive probability, and the target asks for probability exactly zero on some class. What would it take to reach it? A score of minus infinity on that class, or equivalently plus infinity on the others, and infinity is not a real number. Is the lower bound `H(t)` tight? Two things have to be proved, and the section proves both: (a) no finite scores give a loss of `H(t)` or less; (b) some sequence of finite scores gives losses that approach `H(t)`. One-hot targets are the most common case in practice, and for them `H(t) = 0`: the loss can be pushed toward zero, and it is never zero.

**By hand, every step.** First the tool the section uses: `log u ≤ u − 1` for every `u > 0`.

1. Define `g(u) = u − 1 − log u` for `u > 0`. The claim is `g(u) ≥ 0`.
2. `g(1) = 1 − 1 − log 1 = 0`.
3. `g′(u) = 1 − 1/u`. (Derivative of `u` is 1; of a constant is 0; of `log u` is `1/u`.)
4. For `u < 1`: `1/u > 1`, so `g′(u) < 0`, and `g` is decreasing as `u` rises toward 1. So `g(u) > g(1) = 0` to the left of 1.
5. For `u > 1`: `1/u < 1`, so `g′(u) > 0`, and `g` is increasing. So `g(u) > g(1) = 0` to the right of 1.
6. So `g(u) ≥ 0` everywhere, with equality only at `u = 1`. That is `log u ≤ u − 1`.

A number check: `u = 2` gives `log 2 ≈ 0.693 < 1`; `u = 1/2` gives `log(1/2) ≈ −0.693 < −1/2` (three-place displays).

Now part (a), with the section's example `t = (1/2, 1/2, 0)`. The support is `S = {1, 2}` (the classes with positive target weight), and `H(t) = −(1/2)log(1/2) − (1/2)log(1/2) = log 2`.

1. `L_t(z) − H(t) = −Σ_{i∈S} t_i log p_i + Σ_{i∈S} t_i log t_i = Σ_{i∈S} t_i log(t_i/p_i)`. (Combine the two sums; `log a − log b = log(a/b)`.)
2. Apply the tool with `u = p_i/t_i`: `log(p_i/t_i) ≤ p_i/t_i − 1`. Multiply by `−1`, which reverses the inequality: `log(t_i/p_i) ≥ 1 − p_i/t_i`.
3. Multiply by `t_i > 0`: `t_i log(t_i/p_i) ≥ t_i − p_i`.
4. Add over `i` in `S`: `L_t(z) − H(t) ≥ Σ_{i∈S} t_i − Σ_{i∈S} p_i = 1 − (p_1 + p_2)`. (The target's weights on its support add to 1.)
5. `p_1 + p_2 = 1 − p_3`, and `p_3 > 0` for finite scores. So `1 − (p_1 + p_2) = p_3 > 0`.
6. Result: `L_t(z) > H(t)` for every finite `z`. This is where "finite scores give positive probabilities" is used.

Part (b), the approaching family `z = (0, 0, −a)`:

1. Exponentials: `exp(0) = 1`, `exp(0) = 1`, `exp(−a)`.
2. Normalizer: `2 + exp(−a)`.
3. `p_1 = p_2 = 1/(2 + exp(−a))`.
4. Loss: `−(1/2)log p_1 − (1/2)log p_2 − 0 × log p_3 = −log p_1 = log(2 + exp(−a))`.
5. Factor 2 inside the logarithm: `log(2(1 + exp(−a)/2)) = log 2 + log(1 + exp(−a)/2)`.
6. The gap above the infimum is `log(1 + exp(−a)/2)`. It is positive for every `a`, and as `a` grows, `exp(−a)` goes to 0 and the gap goes to `log 1 = 0`.

With numbers, keeping unrounded exponentials and rounding only the final results to six places: `a = 0` gives `log 3 ≈ 1.098612`, gap about `0.405465`. At `a = 5`, the loss is `log(2 + exp(−5)) ≈ 0.696510` and the gap is about `0.003363`. Rounding `exp(−5)` first gives `log(2.006738) ≈ 0.696511`, a different sixth decimal place. Keep the exponential in the calculator until the logarithm is taken.

Part (b) for a general target, as the section writes it. Two pieces of notation from lesson 009. `Sᶜ` ("S complement") is the complement of `S` inside the set of classes `{1, …, K}`: the classes with `t_i = 0`, the ones the target excludes. `|Sᶜ|` ("the cardinality of S complement") is the number of its members; the section names it `r`. In the example `t = (1/2, 1/2, 0)`, `Sᶜ = {3}` and `r = 1`. The family is `z_i = log t_i` for `i` in `S` and `z_i = −a` for `i` in `Sᶜ`.

1. Exponentials: `exp(log t_i) = t_i` for `i` in `S`, and `exp(−a)` for each of the `r` classes in `Sᶜ`.
2. Normalizer: `Σ_{i∈S} t_i + r exp(−a) = 1 + r exp(−a)`. (The target's weights on `S` add to 1, because the weights outside `S` are 0.)
3. Log-probability of a class `i` in `S`: `log p_i = z_i − log(normalizer) = log t_i − log(1 + r exp(−a))`. (Idea 2 of the first part.)
4. Loss: only classes in `S` have nonzero target weight, so `L_t(z) = −Σ_{i∈S} t_i log p_i = −Σ_{i∈S} t_i log t_i + (Σ_{i∈S} t_i) log(1 + r exp(−a))`.
5. The first sum is `H(t)` (with `0 log 0 = 0`, the classes outside `S` add nothing), and `Σ_{i∈S} t_i = 1`. So `L_t(z) = H(t) + log(1 + r exp(−a))`.
6. As `a` grows, `r exp(−a)` goes to 0 and `log(1 + r exp(−a))` goes to `log 1 = 0`. So `L_t(z) → H(t)`.

Check against the example: `r = 1` and `H(t) = log 2` give `log 2 + log(1 + exp(−a))`. That is not the same family as `z = (0, 0, −a)`, whose gap is `log(1 + exp(−a)/2)`: the section's general choice uses `z_i = log(1/2)` on `S`, which is the example shifted by `−log 2`, and the excluded score `−a` is not shifted with it. Both families have a gap that is positive and goes to 0, which is all that part (b) needs.

**In Python, line by line.** The function `math.log1p(x)` computes `log(1 + x)` accurately when `x` is tiny. The snippet prints the gap two ways: by subtracting `log 2` from the computed loss, and by `log1p`.

<!-- run:073-10 -->
```python
import math

log2 = math.log(2.0)
print("target (1/2, 1/2, 0); scores (0, 0, -a); infimum log 2 =", f"{log2:.15f}")
print("   a   p_3            loss = log(2 + exp(-a))   naive gap     log1p gap")
for a in [0.0, 1.0, 5.0, 10.0, 20.0, 40.0, 100.0]:
    small = math.exp(-a)
    p3 = small / (2.0 + small)
    loss = math.log(2.0 + small)
    naive_gap = loss - log2
    stable_gap = math.log1p(small / 2.0)
    print(f"{a:5.1f}  {p3:.6e}   {loss:.15f}        {naive_gap:.6e}  {stable_gap:.6e}")
```
<!-- out:073-10 -->
```text
target (1/2, 1/2, 0); scores (0, 0, -a); infimum log 2 = 0.693147180559945
   a   p_3            loss = log(2 + exp(-a))   naive gap     log1p gap
  0.0  3.333333e-01   1.098612288668110        4.054651e-01  4.054651e-01
  1.0  1.553624e-01   0.861994804058251        1.688476e-01  1.688476e-01
  5.0  3.357662e-03   0.696510491782079        3.363311e-03  3.363311e-03
 10.0  2.269945e-05   0.693169880267186        2.269971e-05  2.269971e-05
 20.0  1.030577e-09   0.693147181590522        1.030577e-09  1.030577e-09
 40.0  2.124177e-18   0.693147180559945        0.000000e+00  2.124177e-18
100.0  1.860038e-44   0.693147180559945        0.000000e+00  1.860038e-44
```

Line by line:

- `small = math.exp(-a)` is the third exponential.
- `p3 = small / (2.0 + small)` is the probability the model still gives the class that the target excludes.
- `loss = math.log(2.0 + small)` is the loss from step 4.
- `naive_gap = loss - log2` subtracts two nearly equal numbers.
- `stable_gap = math.log1p(small / 2.0)` computes the same gap from step 6 without that subtraction.

Read down the `p_3` column: it shrinks from `0.33` to `2 × 10⁻⁴⁴` and is never zero. Read the two gap columns: they agree down to `a = 20`. At `a = 40` the subtraction prints `0.000000e+00` while `log1p` prints `2.124177e-18`. The second column retains an accurate nonzero approximation to the exact gap here. The stored loss at `a = 40` is the same float as `log 2`, because `2 + exp(−40)` rounds to `2.0`.

**Picture.**

![Left: the loss curve falling toward a dashed horizontal line at log 2. Right: the gap above the infimum on a logarithmic axis, an approximately straight falling curve for the log1p formula and crosses for the subtraction formula that stop near a equals 36](../../figures/073_infimum.png)

Look at the left panel first: the solid curve is the loss as the third score is pushed down, and the dashed line is `log 2`. The curve approaches the line and, drawn at this scale, seems to merge with it by `a = 8`. The right panel shows what the left one cannot: the gap between curve and line, on a logarithmic vertical axis. The circles (`log1p`) form an approximately straight line for large positive `a`: the exact gap `log(1 + exp(−a)/2)` is then approximately `exp(−a)/2`. The factor per unit of `a` is not exactly constant: the ratios `g(1)/g(0) ≈ 0.416429` and `g(2)/g(1) ≈ 0.387785` differ. The exact gap stays positive for every finite real `a`. The computed formula has finite range: at `a = 745`, `math.exp(-745.0)` returns `5e-324`, dividing it by 2 rounds to zero, and `log1p` then returns `0.0`. The crosses (the subtraction) follow the circles, wobble near `10⁻¹⁶`, and stop at the dotted vertical line, after which the subtraction returns exactly zero. Conclude: "the curve looks flat" and "the computed gap is zero" are statements about a picture and about rounding; the theorem says the gap is positive.

**Common mistake.** Concluding from a computed zero that the minimum was reached: "the gap is `0.0` at `a = 40`, so the loss attains `log 2` there." The row `a = 40` of the output above shows the wrong evidence (`naive gap 0.000000e+00`) beside the more accurate approximation (`2.124177e-18`). How to notice: `p_3` on the same row is `2.1 × 10⁻¹⁸`, not zero, and part (a) proves the gap is at least `p_3`. The repair is to compute small differences with a formula that does not subtract nearly equal numbers (`log1p` here), and to take the question "is the minimum attained?" to the theorem, not to a printout.

**Why a researcher cares.** Language models and classifiers often use one-hot targets, which have zeros. For one fixed target with freely adjustable logits, no finite scores minimize the loss. Increasing the true class's score relative to the others always lowers it. A training objective shares parameters across examples, so its attainable scores matter too. For example, two identical inputs with opposite binary labels must share one score vector `z`. Their mean loss is `A(z) − (z_1 + z_2)/2`, the loss for target `(1/2, 1/2)`. At `z = (0, 0)`, `p = (1/2, 1/2)` and the mean gradient is zero. Convexity makes this a finite global minimizer, with loss `log 2`, although each individual target has a zero. **Label smoothing** gives every target class positive weight, making `z = log t + c` a finite minimizer for each freely adjustable row. Whether one shared model realizes all those row optima is a separate question. In this repository, `label_smoothed_loss` in [code/transformer.py](../../../code/transformer.py) (lines 336 to 349) gives the true token weight `1 − eps` and shares `eps = 0.1` among the other tokens, following section 5.4 of the Transformer paper; the main tutorial covers it in [Chapter 10](../../../tutorial/10_training_and_inference.md). The second consequence concerns reading logs: a training loss printed as `0.0000` is a rounded display or an underflow, never an attained minimum, and a computed zero of the whole logit gradient for an individual one-hot target does not prove a finite minimizer. For a positive target, `p = t` gives an exactly zero logit gradient; gradients with respect to shared parameters can also cancel across examples.

## Worked exact derivative example

Use rational probabilities to inspect derivatives without rounding them.
These correspond to z=(log 2,0,0). Predict the null residual and curvature
in direction v=(1,−1,0) before running.

```python
from fractions import Fraction as F

p = [F(1, 2), F(1, 4), F(1, 4)]
h = [[(p[i] if i == j else F(0)) - p[i] * p[j]
      for j in range(3)] for i in range(3)]
v = [1, -1, 0]
print("probabilities", [str(x) for x in p])
print("Hessian first row", [str(x) for x in h[0]])
print("ones residual", [str(sum(row)) for row in h])
print("curvature", sum(v[i] * h[i][j] * v[j]
                       for i in range(3) for j in range(3)))
```

Expected output:

```text
probabilities ['1/2', '1/4', '1/4']
Hessian first row ['1/4', '-1/8', '-1/8']
ones residual ['0', '0', '0']
curvature 11/16
```

The curvature is(1/2+1/4)−(1/2−1/4)²=11/16. The direction has squared
norm 2, so its Rayleigh quotient is 11/32, within the upper bound 1/2.

### Step by step: the worked exact derivative example

The section's program prints four lines. This part computes every entry of the Hessian by hand, explains each line of the program, and reaches the printed `11/16` by three routes.

**Say it aloud.** `h[i][j] = (p[i] if i == j else F(0)) - p[i] * p[j]` reads: "h i j gets p i if i equals j, otherwise zero; minus p i times p j." By meaning: "entry i, j of the Hessian is the diagonal part minus the product part", the formula `H_ij = p_i δ_ij − p_i p_j`. "Curvature" in the output means the number `vᵀHv`. "Ones residual" means the vector `H1`, which the theory says is zero. "Rayleigh quotient" (in the sentence after the output) is `vᵀHv` divided by `vᵀv`: the curvature per unit of squared length, the number to compare with the ceiling 1/2.

**How to think about it.** Why fractions? Because the claims being tested are exact: a row sum of exactly zero, a curvature of exactly `11/16`. With floats the row sum could print as `2.7e-17`, and the reader would have to decide whether that is "zero". With `Fraction` there is nothing to decide. What does the direction `v = (1, −1, 0)` mean? Raise the first score and lower the second by the same amount, leaving the third alone. Its entries add to zero, so it lies in the gauge. Predict before computing: the row sums must be 0 (null direction); the curvature must be positive (the direction is not a shift); and the Rayleigh quotient must be at most 1/2.

**By hand, every step.** `p = (1/2, 1/4, 1/4)`.

1. `H_11 = p_1 − p_1 p_1 = 1/2 − 1/4 = 1/4`.
2. `H_12 = −p_1 p_2 = −(1/2)(1/4) = −1/8`.
3. `H_13 = −p_1 p_3 = −(1/2)(1/4) = −1/8`.
4. `H_21 = −p_2 p_1 = −1/8`. (Equal to `H_12`: the table is symmetric.)
5. `H_22 = p_2 − p_2 p_2 = 1/4 − 1/16 = 4/16 − 1/16 = 3/16`.
6. `H_23 = −p_2 p_3 = −(1/4)(1/4) = −1/16`.
7. `H_31 = −1/8`, `H_32 = −1/16`, `H_33 = 1/4 − 1/16 = 3/16`. (Class 3 has the same probability as class 2.)
8. Row sums: `1/4 − 1/8 − 1/8 = 0`; `−1/8 + 3/16 − 1/16 = −2/16 + 3/16 − 1/16 = 0`; the third row is the same as the second with two entries exchanged, so it is 0 too.

Now the curvature for `v = (1, −1, 0)`. First `Hv`, one entry per row: multiply each row by `v` entry by entry and add.

1. Row 1: `(1/4)(1) + (−1/8)(−1) + (−1/8)(0) = 1/4 + 1/8 = 3/8`.
2. Row 2: `(−1/8)(1) + (3/16)(−1) + (−1/16)(0) = −2/16 − 3/16 = −5/16`.
3. Row 3: `(−1/8)(1) + (−1/16)(−1) + (3/16)(0) = −2/16 + 1/16 = −1/16`.
4. `vᵀ(Hv) = (1)(3/8) + (−1)(−5/16) + (0)(−1/16) = 6/16 + 5/16 = 11/16`.

Check by a second route, the section's own sentence: `(1/2 + 1/4) − (1/2 − 1/4)² = 3/4 − 1/16 = 11/16`. That is "mean of squares minus square of mean" from the previous part. Check by a third route: because `v` has only the entries `1, −1, 0`, the double sum reduces to `H_11 − 2H_12 + H_22 = 1/4 + 2/8 + 3/16 = 4/16 + 4/16 + 3/16 = 11/16`. Three routes, one answer.

The Rayleigh quotient: `vᵀv = 1 + 1 + 0 = 2`, and `(11/16)/2 = 11/32 ≈ 0.344`, which is below `1/2 = 16/32`.

**In Python, line by line.** The snippet extends the section's program: it prints every row, the intermediate vector `Hv`, and the two variance routes.

<!-- run:073-11 -->
```python
from fractions import Fraction as F

p = [F(1, 2), F(1, 4), F(1, 4)]
H = [[(p[i] if i == j else F(0)) - p[i] * p[j] for j in range(3)] for i in range(3)]
for i in range(3):
    print(f"row {i + 1}:", [str(x) for x in H[i]], " row sum", sum(H[i]))

v = [F(1), F(-1), F(0)]
Hv = [sum(H[i][j] * v[j] for j in range(3)) for i in range(3)]
print("H v =", [str(x) for x in Hv])
curvature = sum(v[i] * Hv[i] for i in range(3))
print("v^T (H v) =", curvature)

a = sum(p[i] * v[i] for i in range(3))
second_moment = sum(p[i] * v[i] ** 2 for i in range(3))
print("weighted mean a =", a, "  weighted mean of squares =", second_moment)
print("variance route: mean of squares - a^2 =", second_moment - a ** 2)
print("centered route:", sum(p[i] * (v[i] - a) ** 2 for i in range(3)))

norm_squared = sum(x * x for x in v)
print("squared length of v =", norm_squared, "  Rayleigh quotient =", curvature / norm_squared, "  at most 1/2:", curvature / norm_squared <= F(1, 2))
```
<!-- out:073-11 -->
```text
row 1: ['1/4', '-1/8', '-1/8']  row sum 0
row 2: ['-1/8', '3/16', '-1/16']  row sum 0
row 3: ['-1/8', '-1/16', '3/16']  row sum 0
H v = ['3/8', '-5/16', '-1/16']
v^T (H v) = 11/16
weighted mean a = 1/4   weighted mean of squares = 3/4
variance route: mean of squares - a^2 = 11/16
centered route: 11/16
squared length of v = 2   Rayleigh quotient = 11/32   at most 1/2: True
```

Line by line:

- `from fractions import Fraction as F` imports the exact-fraction type under the short name `F`. `F(1, 2)` is one half.
- `H = [[... for j in range(3)] for i in range(3)]` is a list comprehension inside a list comprehension: the outer one runs over rows `i`, the inner one over columns `j`. `H[i][j]` is then row `i`, column `j` (counting from 0).
- `sum(H[i])` adds one row; all three print `0`.
- `Hv = [sum(H[i][j] * v[j] for j in range(3)) for i in range(3)]` is the matrix-vector product written out: for each row, multiply entry by entry with `v` and add. It prints `3/8, −5/16, −1/16`, the hand values.
- `curvature = sum(v[i] * Hv[i] for i in range(3))` is the dot product of `v` with `Hv`.
- `a` and `second_moment` are the weighted mean `1/4` and the weighted mean of squares `3/4`; the next two lines print the variance by both formulas.
- The last line prints the squared length 2, the Rayleigh quotient `11/32`, and the comparison with `1/2`, which is `True`.

The section's original program computes the curvature with one double sum, `sum(v[i] * h[i][j] * v[j] for i in range(3) for j in range(3))`. That expression has nine terms, one for each pair `(i, j)`; the version here groups the same nine terms row by row.

## Compute centered log probabilities directly

Let m=max_i z_i, d_i=z_i−m and s=Σ_i exp(d_i). In exact arithmetic
d_i≤0, at least one d_i=0, and 1≤s≤K. Thus

```text
A(z)=m+log s
log p_i=d_i−log s
L_t=log s−Σ_i t_i d_i.
```

Subtract the maximum before exponentiating. To compute log probabilities,
keep the centered expression; forming a large A and then subtracting it
from each large z can lose the small log normalization. Do not instead
compute log of stored softmax probabilities: those can underflow to zero.

The following scalar example uses the centered formula and shows the
represented-input distinction without claiming rigorous machine bounds.

```python
import math

def log_probs(z):
    d = [x - max(z) for x in z]
    if not all(math.isfinite(x) for x in d):
        raise ValueError("unsupported difference range")
    log_s = math.log(math.fsum(math.exp(x) for x in d))
    return [x - log_s for x in d]

base = log_probs([0.0, 1.0, 2.0])
shifted = log_probs([1000.0, 1001.0, 1002.0])
print("log probabilities", [f"{x:.6f}" for x in shifted])
print("moderate shift identical", base == shifted)
tiny = math.exp(-1000.0)
print("stored tiny probability", tiny)
print("stable target loss", f"{-log_probs([0.0, -1000.0])[1]:.6f}")
try:
    math.log(tiny)
except ValueError:
    print("log of stored zero rejected")
stored = [x + 1e16 for x in [0.0, 1.0, 2.0]]
print("stored relative differences", [x - stored[0] for x in stored])
print("tied huge log probabilities", [f"{x:.6f}" for x in log_probs([1e308, 1e308])])
try:
    log_probs([1e308, -1e308])
except ValueError:
    print("opposite extreme range rejected")
```

Expected output:

```text
log probabilities ['-2.407606', '-1.407606', '-0.407606']
moderate shift identical True
stored tiny probability 0.0
stable target loss 1000.000000
log of stored zero rejected
stored relative differences [0.0, 0.0, 2.0]
tied huge log probabilities ['-0.693147', '-0.693147']
opposite extreme range rejected
```

Several boundaries remain despite the stabilization:

- Direct exp(1000) overflows in binary64. Centered exp(−2),exp(−1),1
  remain representable and give the same stored differences as the unshifted
  example.
- At z=(0,−1000), the exact second probability is positive but its stored
  value is zero. Its log probability is near −1000 and its classification
  loss near 1000. Computing log(stored0) cannot recover that finite value.
- At z=(10^308,10^308), centered log probabilities remain−log 2. The
  rounded A=m+log 2 can equal m, so z−A returns 0 and incorrectly predicts
  log probabilities of zero for both classes.
- At opposite extremes, z−max(z) itself overflows. Finite input does not
  imply finite intermediates; the helper rejects this unsupported range.
- At offset 10^16, forming z+c has already erased the middle increment.
  The centered formula correctly normalizes the stored logits, whose relative
  differences are(0,0,2). It cannot restore the intended differences(0,1,2).

For a one-hot target and a sufficiently separated finite logit, computed
p can be exactly one-hot and the computed gradient/Hessian can vanish.
The exact loss still has no finite minimizer. Similarly, a rounded loss
gap can become zero. Underflow changes what the computer can distinguish,
not the support or attainment theorem.

### Step by step: compute centered log probabilities directly

Everything before this section was real-number mathematics. This section is about the computer. Its message in one sentence: the formulas `p_i = exp(z_i)/Σ exp(z_j)` and `log p_i = log(p_i)` are correct and, typed as written, fail for scores that real models produce; the repair is one subtraction, justified by shift invariance.

Four words from lesson 063. A **float64** (also "binary64", Python's `float`) stores a number in 64 bits; it has a largest finite value, about `1.8 × 10^308`, and a smallest positive value, about `4.9 × 10^-324`. **Overflow** is a result too large to store. **Underflow** occurs for very small results near the lower end of the format. It can produce a rounded nonzero **subnormal**, stored with fewer significant bits than a normal float, or zero. **Underflow to zero** names the latter case (Sources, item 12). For example, NumPy reports underflow for `np.exp(np.float64(-710))` with `under="raise"`; with `under="ignore"` it returns the nonzero subnormal `4.47628622567513e-309`. **inf** is the special value "infinity" that many libraries return on overflow, and **NaN** ("not a number") is the special value returned by operations with no meaningful result, such as `inf / inf`.

#### Idea 1: the overflow and the underflow, produced for real

**Say it aloud.** "e to the 1000 overflows": "the exact value is a finite real number with 435 digits, and float64 has no way to store it." "e to the minus 1000 underflows to zero": "the exact value is positive, and the nearest float64 is 0.0." Do not say "e to the minus 1000 is zero". It is stored as zero.

**How to think about it.** Where is the edge? `exp(z)` fits when it is at most the largest float64, so when `z ≤ log(1.8 × 10^308) ≈ 709.78`. It is stored as a nonzero number when `z` is above about `−745`. So `exp` has a working range of roughly `−745 ≤ z ≤ 709`. Scores of size 1000 are outside it on both sides. What goes wrong next? On overflow, plain Python's `math.exp` raises an error and the program stops. NumPy and PyTorch return `inf` and continue, and then `inf / inf` gives `NaN`. In the very negative example below, all exponentials underflow to zero without raising an error, their sum is `0.0`, and the division is `0/0`. Underflow need not make every exponential zero. The two failures look different and have the same cause.

**By hand, every step.** How many digits does `exp(1000)` have?

1. `exp(1000) = 10^(1000 × log₁₀ e)`. (Change of base, lesson 014: `e = 10^(log₁₀ e)`.)
2. `log₁₀ e ≈ 0.434294`.
3. `1000 × 0.434294 = 434.294`.
4. So `exp(1000) ≈ 10^434.294 = 10^0.294 × 10^434 ≈ 1.97 × 10^434`.
5. The largest float64 is about `1.8 × 10^308`. Since `434 > 308`, `exp(1000)` cannot be stored.

The same steps with `−1000`: `exp(−1000) ≈ 10^−434.294 ≈ 5.1 × 10^−435`, far below the smallest positive float64, `4.9 × 10^−324`. And the edge: `log(1.7976931348623157 × 10^308) ≈ 308.2547 × log 10 ≈ 308.2547 × 2.302585 ≈ 709.78`.

**In Python, line by line.** The snippet makes each failure happen. Where Python would stop with an error, the snippet catches the error with `try` / `except` and prints its type and message, so that the program runs to the end.

<!-- run:073-12 -->
```python
import math
import sys
import numpy as np

print("largest float64:", sys.float_info.max)
print("log of it:", f"{math.log(sys.float_info.max):.6f}")
print("exp(709) =", math.exp(709.0))
try:
    math.exp(710.0)
except OverflowError as e:
    print("math.exp(710):", type(e).__name__, "-", e)

scores = [1000.0, 1001.0, 1002.0]
try:
    weights = [math.exp(z) for z in scores]
except OverflowError as e:
    print("plain Python naive softmax of", scores, "->", type(e).__name__, "-", e)

with np.errstate(over="ignore", invalid="ignore"):
    z = np.array(scores)
    weights = np.exp(z)
    total = weights.sum()
    probs = weights / total
print("NumPy exp:", weights, " sum:", total, " ratio:", probs)

print("smallest positive float64 (subnormal):", 5e-324)
print("exp(-745) =", math.exp(-745.0), "  exp(-746) =", math.exp(-746.0))
low = [-1000.0, -1001.0, -1002.0]
weights = [math.exp(z) for z in low]
print("naive exps of", low, "->", weights, " sum:", sum(weights))
try:
    print([w / sum(weights) for w in weights])
except ZeroDivisionError as e:
    print("dividing by that sum:", type(e).__name__, "-", e)

tiny = math.exp(-1000.0)
try:
    math.log(tiny)
except ValueError as e:
    print("math.log(exp(-1000)):", type(e).__name__, "-", e)
with np.errstate(divide="ignore"):
    print("np.log of the stored zero:", np.log(np.float64(tiny)))
```
<!-- out:073-12 -->
```text
largest float64: 1.7976931348623157e+308
log of it: 709.782713
exp(709) = 8.218407461554972e+307
math.exp(710): OverflowError - math range error
plain Python naive softmax of [1000.0, 1001.0, 1002.0] -> OverflowError - math range error
NumPy exp: [inf inf inf]  sum: inf  ratio: [nan nan nan]
smallest positive float64 (subnormal): 5e-324
exp(-745) = 5e-324   exp(-746) = 0.0
naive exps of [-1000.0, -1001.0, -1002.0] -> [0.0, 0.0, 0.0]  sum: 0.0
dividing by that sum: ZeroDivisionError - float division by zero
math.log(exp(-1000)): ValueError - math domain error
np.log of the stored zero: -inf
```

Line by line:

- `sys.float_info.max` is the largest float64. Its logarithm, `709.782713`, is the edge computed by hand.
- `math.exp(709.0)` works and prints about `8.2 × 10^307`. `math.exp(710.0)` raises `OverflowError` with the message `math range error`.
- `try:` starts a block whose errors are caught. `except OverflowError as e:` runs when that error occurs and binds it to the name `e`. `type(e).__name__` is the error's class name as text.
- The naive softmax in plain Python stops on its first exponential, `math.exp(1000.0)`.
- `with np.errstate(over="ignore", invalid="ignore"):` tells NumPy not to print its warnings inside the block. NumPy does not raise an error on overflow: `np.exp(z)` returns `[inf inf inf]`, the sum is `inf`, and `inf / inf` is `nan` three times. The program would continue with those values.
- `print(..., 5e-324)` prints the smallest positive float64. Its exact value is `2⁻¹⁰⁷⁴ = 4.9406564584124654… × 10⁻³²⁴`, the `4.9 × 10⁻³²⁴` of the prose above. Python prints `5e-324` because it shows the shortest decimal text that converts back to the same float (Sources, item 11), and no float64 other than `2⁻¹⁰⁷⁴` is closer to `5 × 10⁻³²⁴`; the two numbers name one float. The label **subnormal** (lesson 063) means that this float is below the smallest float64 with a full 53-bit significand, about `2.2 × 10⁻³⁰⁸`, and is stored with fewer significant bits; `2⁻¹⁰⁷⁴` has only one.
- `math.exp(-745.0)` is `5e-324`, that smallest positive float64; `math.exp(-746.0)` is `0.0`. That is the lower edge.
- For the scores `(−1000, −1001, −1002)` every exponential is `0.0`, the sum is `0.0`, and the division raises `ZeroDivisionError`.
- `math.log(tiny)` with `tiny = 0.0` raises `ValueError: math domain error`; NumPy returns `-inf`.

The message for the reader of logs: `nan` in a loss can come from scores that are too large, and `inf` or a domain error in a loss can come from a probability that underflowed. Neither means the mathematics failed. Each means an intermediate number left the range of the float type.

**Picture.**

![A straight line showing the size of e to the z in powers of ten against the score z, a shaded band of scores whose exponentials round to nonzero finite float64 values, with approximate edges near minus 745.13 and 709.78, three crosses at scores near 1000 above the band, and an arrow moving them to circles at scores near zero](../../figures/073_exp_range.png)

Look first at the shaded band. The horizontal axis is the score `z`; the vertical axis is the size of `exp(z)` as a power of ten. The solid line is `exp(z)` in real arithmetic. The dashed horizontal line marks the largest finite float64. The dotted line marks half the smallest positive subnormal, `2⁻¹⁰⁷⁵`, the zero-rounding boundary under round-to-nearest, ties-to-even. A positive exact result at or below that boundary rounds to zero. Between it and `2⁻¹⁰⁷⁴`, results round up to the smallest positive float; for example, `exp(−745)` does. The band shows the approximate score range for nonzero finite rounded exponentials, not exact representation of every real value. The crosses are the raw scores `(1000, 1001, 1002)`: above the dashed line, so their exponentials overflow. The arrow shows the repair: subtract the maximum, and the three scores land at `(−2, −1, 0)`, the circles, in the middle of the band. Conclude: subtracting the maximum prevents exponential overflow and preserves at least one term equal to 1. Other exponentials can still underflow: centering `(0, −1000)` leaves it unchanged, and its second exponential is stored as zero.

#### Idea 2: the log-sum-exp identity, derived and built line by line

The section sets `m = max_i z_i`, `d_i = z_i − m`, `s = Σ_i exp(d_i)` and states `A(z) = m + log s`.

**Say it aloud.** "A of z equals m plus the log of s, where m is the largest score, d sub i is z sub i minus m, and s is the sum of e to the d sub i." By meaning: "the log-normalizer is the largest score plus a small correction, and the correction is the log of a number between 1 and K." The `d_i` are the **centered** scores: the scores measured downward from the largest one.

**How to think about it.** Shift invariance says `A(z + c1) = A(z) + c` for any `c`. Which `c` is the best one for a computer? Choose `c = −m`. Then the largest shifted score is exactly 0 and all others are negative. What does that guarantee? (1) No overflow: every exponent `d_i ≤ 0`, so every `exp(d_i) ≤ 1`. (2) No total underflow: the largest score has `d = 0` and contributes `exp(0) = 1`, so `s ≥ 1` and `log s` is a harmless number. (3) `s ≤ K`, because it is a sum of `K` terms that are each at most 1. So `0 ≤ log s ≤ log K`. Individual small terms may still underflow to zero, and that is harmless here: a term that small does not change a sum that is at least 1.

**By hand, every step.** What is to be shown: `log Σ_i exp(z_i) = m + log Σ_i exp(z_i − m)` for any real number `m`. (The proof works for any `m`; the choice `m = max` is what makes it useful.)

1. Write each score as `z_i = m + (z_i − m)`. (Add and subtract `m`.)
2. So `exp(z_i) = exp(m + (z_i − m)) = exp(m) × exp(z_i − m)`. (Rule `exp(a + b) = exp(a) exp(b)`.)
3. Sum over `i`: `Σ_i exp(z_i) = Σ_i exp(m) exp(z_i − m)`.
4. Factor the common `exp(m)` out of the sum: `= exp(m) × Σ_i exp(z_i − m)`. (Distributive law.)
5. Take the logarithm: `log Σ_i exp(z_i) = log( exp(m) × Σ_i exp(z_i − m) )`.
6. Use `log(ab) = log a + log b`: `= log(exp(m)) + log Σ_i exp(z_i − m)`.
7. Use `log(exp(m)) = m`: `= m + log Σ_i exp(z_i − m)`.
8. With the names `d_i = z_i − m` and `s = Σ_i exp(d_i)`: `A(z) = m + log s`.

With numbers: `z = (1002, 1001, 1000)`, for which the direct formula overflows.

1. `m = max(1002, 1001, 1000) = 1002`.
2. `d = (1002 − 1002, 1001 − 1002, 1000 − 1002) = (0, −1, −2)`.
3. `exp(0) = 1`, `exp(−1) ≈ 0.367879`, `exp(−2) ≈ 0.135335`.
4. Keep the unrounded exponentials: `s = 1 + exp(−1) + exp(−2) ≈ 1.503214724408` (twelve decimal places). Adding the six-place displays instead gives `1.503214`, whose logarithm rounds to `0.407605`; that is a different calculation.
5. Taking the logarithm of the unrounded sum gives `log s ≈ 0.407605964444` (twelve places), or `0.407606` to six places.
6. `A = 1002 + log s ≈ 1002 + 0.407606 = 1002.407606`.

Check by a different route: the scores `(2, 1, 0)` are these scores minus 1000, and their `A` was approximately `2.407606` in the first part. By the shift identity, adding 1000 gives approximately `2.407606 + 1000 = 1002.407606`. The check agrees.

**In Python, line by line.** Two functions: the formula as written, and the stable version built one line per hand step. `math.fsum` adds a list of floats with an accurately rounded result (the section's program uses it too).

<!-- run:073-13 -->
```python
import math

def lse_naive(scores):
    total = 0.0
    for z in scores:
        total = total + math.exp(z)
    return math.log(total)

def lse_stable(scores, show=False):
    m = max(scores)
    d = [z - m for z in scores]
    terms = [math.exp(x) for x in d]
    s = math.fsum(terms)
    if show:
        print("    m =", m)
        print("    d =", d)
        print("    exp(d) =", [f"{t:.6f}" for t in terms])
        print("    s =", f"{s:.6f}", "  log s =", f"{math.log(s):.6f}")
    return m + math.log(s)

for scores in ([2.0, 1.0, 0.0], [1002.0, 1001.0, 1000.0], [-1000.0, -1001.0, -1002.0]):
    print("scores", scores)
    try:
        print("  naive :", f"{lse_naive(scores):.6f}")
    except (OverflowError, ValueError) as e:
        print("  naive :", type(e).__name__, "-", e)
    print("  stable:", f"{lse_stable(scores, show=True):.6f}")
```
<!-- out:073-13 -->
```text
scores [2.0, 1.0, 0.0]
  naive : 2.407606
    m = 2.0
    d = [0.0, -1.0, -2.0]
    exp(d) = ['1.000000', '0.367879', '0.135335']
    s = 1.503215   log s = 0.407606
  stable: 2.407606
scores [1002.0, 1001.0, 1000.0]
  naive : OverflowError - math range error
    m = 1002.0
    d = [0.0, -1.0, -2.0]
    exp(d) = ['1.000000', '0.367879', '0.135335']
    s = 1.503215   log s = 0.407606
  stable: 1002.407606
scores [-1000.0, -1001.0, -1002.0]
  naive : ValueError - math domain error
    m = -1000.0
    d = [0.0, -1.0, -2.0]
    exp(d) = ['1.000000', '0.367879', '0.135335']
    s = 1.503215   log s = 0.407606
  stable: -999.592394
```

Line by line:

- `lse_naive` adds `math.exp(z)` for each score and takes the logarithm of the total: the definition, typed directly.
- In `lse_stable`: `m = max(scores)` is hand step 1. `d = [z - m for z in scores]` is step 2. `terms = [math.exp(x) for x in d]` is step 3. `s = math.fsum(terms)` is step 4. `m + math.log(s)` is steps 5 and 6.
- `show=False` in the `def` line is a **default argument**: the caller may leave it out, and then it is `False`. With `show=True` the function prints its intermediate values.
- The loop tries three score vectors. `except (OverflowError, ValueError) as e:` catches either of the two errors.

Read the three groups. For `(2, 1, 0)` both functions print `2.407606`. For `(1002, 1001, 1000)` the naive function raises `OverflowError` and the stable one prints `1002.407606`. For `(−1000, −1001, −1002)` the naive function raises `ValueError` (the sum underflowed to `0.0`, and the logarithm of zero does not exist) and the stable one prints `−999.592394`, which is `−1000 + 0.407606`. In all three groups the intermediate values `d`, `exp(d)`, `s` and `log s` are identical. The three problems differ only by a shift, and the stable function removes the shift before doing anything else.

#### Idea 3: log-probabilities and the log loss, without ever forming a probability

The section states `log p_i = d_i − log s` and `L_t = log s − Σ_i t_i d_i`.

**Say it aloud.** "Log p sub i equals d sub i minus log s": "a class's log-probability is how far its score sits below the largest score, minus the small correction." "L sub t equals log s minus the sum over i of t sub i times d sub i." For a one-hot target on class `c`: "the loss equals log s minus d sub c."

**How to think about it.** The order of operations is the whole point. Route A: compute probabilities, then take logarithms. Route B: compute log-probabilities directly from centered scores. In real arithmetic they agree. On a computer, route A passes through a probability that may be stored as `0.0`, and the logarithm of that is `−inf` or an error; the information was lost one step before the logarithm was taken. Route B never stores a probability. Its intermediate numbers are `d_i` (a score difference, of moderate size) and `log s` (between 0 and `log K`). The section adds a third, subtler warning: do not compute `A = m + log s` and then `z_i − A` either, when `m` is huge. Subtract first (`d_i = z_i − m`), then apply the small correction.

**By hand, every step.** Derive `log p_i = d_i − log s`.

1. `log p_i = z_i − A(z)`. (First part, Idea 2.)
2. Substitute `A(z) = m + log s`: `log p_i = z_i − m − log s`.
3. Recognize `z_i − m = d_i`: `log p_i = d_i − log s`.

Derive the loss.

1. `L_t = −Σ_i t_i log p_i = −Σ_i t_i (d_i − log s)`.
2. Distribute: `= −Σ_i t_i d_i + log s × Σ_i t_i`.
3. Use `Σ_i t_i = 1`: `L_t = log s − Σ_i t_i d_i`.

With numbers: `z = (1002, 1001, 1000)`, true class 2.

1. `d = (0, −1, −2)` and `log s ≈ 0.407606` to six places from Idea 2.
2. `log p ≈ (0 − 0.407606, −1 − 0.407606, −2 − 0.407606) = (−0.407606, −1.407606, −2.407606)`.
3. Loss for true class 2: `−log p_2 ≈ 1.407606`. By the second formula: `log s − d_2 ≈ 0.407606 − (−1) = 1.407606`.

Check by a different route: these are the log-probabilities of `(2, 1, 0)` from the first part, as shift invariance requires, and `1.407606` is the loss computed there.

**In Python, line by line.** The first half is the hand-built version in plain Python. The second half gives the same numbers to PyTorch. Three PyTorch names appear. A **tensor** is PyTorch's array type. `torch.log_softmax(z, dim=-1)` computes log-probabilities along the last axis. `torch.nn.functional.cross_entropy(z, target)`, imported here as `F.cross_entropy`, takes raw scores and the index of the true class and returns the log loss; it applies a log-softmax internally, so it must be given scores, not probabilities. `requires_grad=True` asks PyTorch to record the operations done on `z`, and `loss.backward()` then computes the gradient of the loss with respect to `z` automatically and stores it in `z.grad`.

<!-- run:073-14 -->
```python
import math
import torch
import torch.nn.functional as F

def log_softmax_by_hand(scores):
    m = max(scores)
    d = [z - m for z in scores]
    log_s = math.log(math.fsum(math.exp(x) for x in d))
    return [x - log_s for x in d]

scores = [1002.0, 1001.0, 1000.0]
true_class = 1          # Python index 1 is the second class

ours = log_softmax_by_hand(scores)
print("by hand   log-probabilities:", [f"{x:.6f}" for x in ours])
print("by hand   log loss:", f"{-ours[true_class]:.6f}")

z = torch.tensor([scores], dtype=torch.float64, requires_grad=True)   # shape (1, 3): one example, three classes
target = torch.tensor([true_class])                                   # shape (1,)
theirs = torch.log_softmax(z, dim=-1)
print("torch     log-probabilities:", [f"{x:.6f}" for x in theirs[0].tolist()])
loss = F.cross_entropy(z, target)
print("torch     cross_entropy:", f"{loss.item():.6f}")
print("largest difference below 1e-12:", max(abs(a - b) for a, b in zip(ours, theirs[0].tolist())) < 1e-12)

loss.backward()
p = [math.exp(x) for x in ours]
y = [0.0, 1.0, 0.0]
print("torch gradient with respect to the scores:", [f"{g:.6f}" for g in z.grad[0].tolist()])
print("p - y by hand:                            ", [f"{a - b:.6f}" for a, b in zip(p, y)])

naive = torch.log(torch.softmax(torch.tensor([0.0, -1000.0], dtype=torch.float64), dim=-1))
print("log(softmax([0, -1000])) :", naive.tolist())
print("log_softmax([0, -1000])  :", torch.log_softmax(torch.tensor([0.0, -1000.0], dtype=torch.float64), dim=-1).tolist())
```
<!-- out:073-14 -->
```text
by hand   log-probabilities: ['-0.407606', '-1.407606', '-2.407606']
by hand   log loss: 1.407606
torch     log-probabilities: ['-0.407606', '-1.407606', '-2.407606']
torch     cross_entropy: 1.407606
largest difference below 1e-12: True
torch gradient with respect to the scores: ['0.665241', '-0.755272', '0.090031']
p - y by hand:                             ['0.665241', '-0.755272', '0.090031']
log(softmax([0, -1000])) : [0.0, -inf]
log_softmax([0, -1000])  : [0.0, -1000.0]
```

Line by line:

- `log_softmax_by_hand` is the section's centered formula: `m`, `d`, `log_s`, then `x - log_s` for each centered score.
- `true_class = 1` is the Python index of the second class. `-ours[true_class]` is the loss.
- `z = torch.tensor([scores], dtype=torch.float64, requires_grad=True)` builds a tensor of shape `(1, 3)`: one example, three classes. The extra pair of brackets creates the first axis. `dtype=torch.float64` selects the same number type as Python's `float`.
- `target = torch.tensor([true_class])` has shape `(1,)`: one class index for the one example.
- `theirs = torch.log_softmax(z, dim=-1)`; `dim=-1` means "along the last axis", the axis of the classes.
- `loss = F.cross_entropy(z, target)` is the library's loss. `loss.item()` converts the one-element tensor to a Python float.
- `loss.backward()` fills `z.grad`. The printed gradient is `(0.665241, −0.755272, 0.090031)`.
- `p = [math.exp(x) for x in ours]` recovers the probabilities from the hand-built log-probabilities, and the next line prints `p − y`.
- The last two lines compute the log-probabilities of `(0, −1000)` by route A (`torch.log(torch.softmax(...))`) and by route B (`torch.log_softmax`).

Read the output. The hand-built log-probabilities and PyTorch's agree, and so do the two losses, `1.407606`, even though the scores are near 1000. PyTorch's automatic gradient equals `p − y` from the second part. In the last two lines, route A prints `[0.0, -inf]` and route B prints `[0.0, -1000.0]`. The exact second log-probability is `−1000 − log(1 + exp(−1000))`, which differs from `−1000` by less than `10⁻⁴³⁴`; route B is right and route A lost it.

The section's own program, above this part, contains four more experiments. Its line `stored = [x + 1e16 for x in [0.0, 1.0, 2.0]]` and its lines with `1e308` are walked in the Common mistake below.

#### Idea 4: masking with a very negative score is this lesson in action

An attention layer must sometimes forbid a position: a padding position, or a later word that the model is not allowed to see. The method is to replace the forbidden position's score, before the softmax, by a very negative number. This is called **masking**.

**Say it aloud.** "Masked fill, then softmax": "set the blocked scores far below the kept maximum so their centered exponentials round to zero, and let softmax share the probability among the kept positions." This requires at least one kept position.

**How to think about it.** Why change the score and not the weight? If a weight were set to zero after the softmax, the remaining weights would no longer add to one. A fill sufficiently below the kept maximum gives a centered exponential of zero in float arithmetic, and softmax renormalizes the kept positions. The absolute value of the fill alone does not establish that condition. How negative? Three candidates: `−∞`, a large constant such as `−10⁹`, or the most negative number of the float type. What would break each? A row in which every position is blocked. With `−∞`, the centered scores are `−∞ − (−∞)`, which is NaN. With a finite fill, the row has equal scores, and the softmax is uniform. That row still mixes all blocked values. It must be discarded or explicitly zeroed before it can affect a retained output or loss.

**In Python, line by line.** The snippet repeats lines 63 and 64 of `code/transformer.py` on a two-row example. Row 0 blocks its third position. Row 1 blocks every position.

<!-- run:073-15 -->
```python
import torch

scores = torch.tensor([[2.0, 1.0, 0.0],
                       [2.0, 1.0, 0.0]])            # shape (2, 3): two query rows, three keys
mask = torch.tensor([[True, True, False],
                     [False, False, False]])        # True = keep, False = block

lowest = torch.finfo(scores.dtype).min
print("torch.finfo(float32).min =", lowest)
for name, fill in [("-1e9", -1e9), ("-inf", float("-inf")), ("finfo.min", lowest)]:
    filled = scores.masked_fill(~mask, fill)
    weights = filled.softmax(dim=-1)
    print(f"fill = {name:<9}  row 0 -> {[round(w, 6) for w in weights[0].tolist()]}   row 1 -> {[round(w, 6) for w in weights[1].tolist()]}")

two = torch.tensor([2.0, 1.0]).softmax(dim=-1)
print("softmax of the two kept scores alone:", [round(w, 6) for w in two.tolist()])
print("exp(finfo.min - kept maximum) in float32:", torch.tensor(lowest - 2.0).exp().item())
bad = torch.tensor([-1e10, -1e10, -1e9])
print("kept scores -1e10, fill -1e9:", bad.softmax(dim=-1).tolist())
tied = torch.full((3,), lowest)
print("kept scores equal finfo.min:", [round(w, 6) for w in tied.softmax(dim=-1).tolist()])
uniform = torch.zeros(3).softmax(dim=-1)
for values in ([1.0, 2.0, 3.0], [1.0, 2.0, 6.0]):
    print("fully masked row mixes", values, "->", (uniform @ torch.tensor(values)).item())
```
<!-- out:073-15 -->
```text
torch.finfo(float32).min = -3.4028234663852886e+38
fill = -1e9       row 0 -> [0.731059, 0.268941, 0.0]   row 1 -> [0.333333, 0.333333, 0.333333]
fill = -inf       row 0 -> [0.731059, 0.268941, 0.0]   row 1 -> [nan, nan, nan]
fill = finfo.min  row 0 -> [0.731059, 0.268941, 0.0]   row 1 -> [0.333333, 0.333333, 0.333333]
softmax of the two kept scores alone: [0.731059, 0.268941]
exp(finfo.min - kept maximum) in float32: 0.0
kept scores -1e10, fill -1e9: [0.0, 0.0, 1.0]
kept scores equal finfo.min: [0.333333, 0.333333, 0.333333]
fully masked row mixes [1.0, 2.0, 3.0] -> 2.0
fully masked row mixes [1.0, 2.0, 6.0] -> 3.0

```

Line by line:

- `scores` has shape `(2, 3)`: two rows of three scores, the lesson's `(2, 1, 0)` twice. PyTorch's default float type is `float32`, a 32-bit float whose largest value is about `3.4 × 10^38`.
- `mask` holds `True` where a position may be used and `False` where it is blocked.
- `torch.finfo(scores.dtype).min` is the most negative finite number of the tensor's float type, about `−3.4 × 10^38`.
- `scores.masked_fill(~mask, fill)` returns a copy of `scores` in which every position where `~mask` is `True` is replaced by `fill`. The operator `~` flips each `True` to `False` and each `False` to `True`, so `~mask` marks the blocked positions.
- `filled.softmax(dim=-1)` applies softmax along each row.

Read the output. In row 0 all three fills give `(0.731059, 0.268941, 0.0)`: the blocked position has weight exactly `0.0`, and the other two weights are the softmax of `(2, 1)` alone, as the line labelled `softmax of the two kept scores alone` confirms. In row 1 the fill `−inf` gives `[nan, nan, nan]`, and the two finite fills give the uniform row `(1/3, 1/3, 1/3)`. The centered-exponential check uses the kept maximum, 2: `exp(fill − 2)` rounds to zero here. The later lines show why a finite fill is not a universal mask. Kept scores `−10¹⁰` with fill `−10⁹` put all weight on the blocked position; kept scores already equal to `finfo.min` tie with that fill. The last two lines show a fully masked uniform row mixing values: changing a blocked value changes the result from 2 to 3. Avoiding NaNs alone does not exclude blocked values.

**Common mistake.** Three related errors, all in the section's bullet list; the snippet runs two of them.

<!-- run:073-21 -->
```python
import math

def log_probs_centered(z):
    m = max(z)
    d = [x - m for x in z]
    log_s = math.log(math.fsum(math.exp(x) for x in d))
    return [x - log_s for x in d]

def log_probs_via_A(z):
    m = max(z)
    A = m + math.log(math.fsum(math.exp(x - m) for x in z))
    return [x - A for x in z]

for z in ([2.0, 2.0], [1e308, 1e308]):
    print("scores", z)
    print("   centered d - log s :", [f"{x:.6f}" for x in log_probs_centered(z)])
    print("   z - A              :", [f"{x:.6f}" for x in log_probs_via_A(z)])

m = 1e308
print("1e308 + log 2 == 1e308:", m + math.log(2.0) == m)
print("gap between 1e308 and the next float64 above it:", math.ulp(m))

stored = [x + 1e16 for x in [0.0, 1.0, 2.0]]
print("0, 1, 2 plus 1e16 are stored as:", stored)
print("gap between neighbouring float64 values near 1e16:", math.ulp(1e16))
print("log-probabilities of the stored scores:", [f"{x:.6f}" for x in log_probs_centered(stored)])
print("log-probabilities of the intended (0, 1, 2):", [f"{x:.6f}" for x in log_probs_centered([0.0, 1.0, 2.0])])
```
<!-- out:073-21 -->
```text
scores [2.0, 2.0]
   centered d - log s : ['-0.693147', '-0.693147']
   z - A              : ['-0.693147', '-0.693147']
scores [1e+308, 1e+308]
   centered d - log s : ['-0.693147', '-0.693147']
   z - A              : ['0.000000', '0.000000']
1e308 + log 2 == 1e308: True
gap between 1e308 and the next float64 above it: 1.99584030953472e+292
0, 1, 2 plus 1e16 are stored as: [1e+16, 1e+16, 1.0000000000000002e+16]
gap between neighbouring float64 values near 1e16: 2.0
log-probabilities of the stored scores: ['-2.239545', '-2.239545', '-0.239545']
log-probabilities of the intended (0, 1, 2): ['-2.407606', '-1.407606', '-0.407606']
```

One function in the snippet is new to this lesson: `math.ulp(x)` (lesson 063) returns the value of the least significant bit of the float `x`, which for a positive `x` is the gap between `x` and the next float64 above it. So `math.ulp(1e308)` and `math.ulp(1e16)` print the spacing of the stored numbers near those two sizes.

*Mistake 1: forming `A` and then subtracting it.* For the scores `(1e308, 1e308)` the centered route gives `−0.693147` for both classes, which is `−log 2`: two equal scores share the probability. The route `z − A` gives `0.000000` for both, claiming each class has probability `exp(0) = 1`. The cause is on the next two lines: `1e308 + log 2 == 1e308` is `True`, because near `10^308` neighbouring float64 values are about `2 × 10^292` apart, and `0.69` is far below that spacing. `A` was rounded to `m`, and the correction was lost. How to notice: probabilities that add to 2. Repair: subtract the maximum first, as the centered formula does.

*Mistake 2: expecting the stable formula to repair the inputs.* Adding `10^16` to `(0, 1, 2)` stores `(1e16, 1e16, 1.0000000000000002e16)`: near `10^16` neighbouring floats are `2.0` apart, so the middle value `10^16 + 1` cannot be stored and is rounded to `10^16`. The stable formula then normalizes what it was given, scores with differences `(0, 0, 2)`, and correctly returns `(−2.239545, −2.239545, −0.239545)`. Those are not the log-probabilities of the intended `(0, 1, 2)`. The algorithm is right; the information was lost before it ran. Repair: keep scores at a moderate magnitude where they are produced; no downstream function can restore erased differences.

*Mistake 3: `log(softmax(z))`.* Snippet 073-14 ran it: `[0.0, -inf]` in place of `[0.0, -1000.0]`. A loss built this way prints `inf`, and its gradient is NaN: run with the PyTorch installed here, backpropagating through `-torch.log(torch.softmax(z, -1))[1]` at `z = (0, −1000)` gives the gradient `[nan, nan]`, where `log_softmax` gives the correct `[1.0, -1.0]`. Repair: `log_softmax`, or a loss function that takes scores.

**Why a researcher cares.** Every part of this section is a line in real code. [code/transformer.py](../../../code/transformer.py) line 63 is `scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)`, and its comment on lines 59 to 62 gives the reason run above: "We use the dtype's most negative number instead of -inf so that a fully-masked row gives a uniform distribution rather than NaN." Line 342 uses `log_softmax` on the logits, never `log(softmax(...))`. The main tutorial treats the mask in [Transformer line by line, part 2, section L2.5](../../../tutorial/00_transformer_line_by_line_2_attention_and_masks.md) (including why the constant `−1e9` fails in 16-bit floats) and the subtraction of the maximum in section L2.6.4 of the same file. [Chapter 40, section 40.2](../../../tutorial/40_numerics_and_mixed_precision.md) reproduces the naive softmax failure in 32-bit arithmetic with logits `[100, 101]`, and its section 40.9 says where to look when a training step first shows a nonfinite value: the unmasked attention scores, fully masked rows, and any loss computed from probabilities and not from logits. With 16-bit floats, which mixed-precision training uses, the overflow edge of `exp` is near 11, not near 709 (the investigation at the end of this lesson measures it), so these failures appear at ordinary score sizes. A researcher who knows only the formula will see `nan` in a loss and suspect the learning rate; one who knows this section checks the range of the scores first.

## A deliberate runnable numerical interface

The [float64 helper](../../projects/09_stable_logits/stable_logits.py) implements the centered formula
without calling a library softmax or optimizer. Its accepted logits are
ordinary base np.ndarray vectors of native float64, length at least 2,
finite entries; it owns returned storage and preserves caller values.
Read-only and noncontiguous ordinary arrays are accepted. Lists, wrong
dtypes/shapes, ndarray subclasses and nonfinite input are rejected.

For cross_entropy, the stored target entries must be finite, nonnegative,
same shape and sum to one **exactly as binary rational numbers**. It checks
that sum with Fraction; it does not silently renormalize. For example,
(1/2,1/4,1/4) is accepted, while three stored copies of float64(1/3) are
excluded by this deliberately strict teaching policy. This is an API choice,
not a claim that ordinary numerical classification libraries must use it.
The exact mathematical uniform target is valid, and one-hot/half/quarter
fixtures meet this representation policy. Approximate soft labels and
smoothing remain valid mathematical ideas; a reusable multiclass API needs
its own declared normalization/mass policy.

Nonfinite centered differences, log probabilities, aggregates or loss
reject. Negative exponential/division underflow is permitted and counted
separately. Exact finite-logit support stays full. Returned derivatives are
rounded quantities, and the target-based finite-minimizer-exists flag says
whether this fixed-target objective has some finite optimizer; it does not
say that the supplied logits already minimize it. A frozen dataclass does
not make its contained arrays immutable or create a security boundary.

### Step by step: a deliberate runnable numerical interface

This section describes a helper program in the course's `projects` folder. It contains no new mathematics. Its subject is a question every numerical function must answer before it computes anything: which inputs does it accept, and what does it promise about the outputs? That set of promises is called the function's **contract** or **interface**.

**Say it aloud.** "The stored target entries must sum to one exactly as binary rational numbers." By meaning: "take the floats that are in memory, treat each as the exact fraction it stores, add those fractions with no rounding, and require the total to be exactly one." A **binary rational** is a fraction whose denominator is a power of two; every float64 is one (lesson 063). "It does not silently renormalize": "if the target does not add to one, the function refuses; it does not quietly divide by the total and continue."

**How to think about it.** Ask of any numerical function:

- *What types and shapes does it accept?* Here: a plain NumPy array of float64, length at least 2, finite entries.
- *What does it do with an input outside that set?* Here: it rejects it with an error. The alternative, guessing what the caller meant, hides mistakes.
- *Which hypothesis of the mathematics does each check protect?* The loss formula `L = A − tᵀz` used `Σ t_i = 1` (second part, Idea 3, step 5). A target that adds to something else makes that formula compute a different quantity.
- *Why is "sums to one" hard to check?* Because a float sum is rounded. Three stored copies of `1/3` add, in float arithmetic, to exactly `1.0`, although the three stored numbers add to slightly less than one. The float test passes for a target that is not exactly normalized.
- *What is it NOT saying?* The section says so itself: this strict rule is a teaching choice. It does not claim that the uniform target `(1/3, 1/3, 1/3)` is invalid mathematics, or that real libraries behave this way.

**By hand, every step.** Why `(1/2, 1/4, 1/4)` passes and three thirds do not.

1. `1/2 = 1/2¹` and `1/4 = 1/2²` have denominators that are powers of two. A float64 stores them exactly.
2. Their exact sum is `1/2 + 1/4 + 1/4 = 1`. Accepted.
3. `1/3` has denominator 3, which is not a power of two. No float64 equals `1/3`. The nearest float64 is `6004799503160661/18014398509481984`, and `18014398509481984 = 2⁵⁴`.
4. Three times that numerator: `3 × 6004799503160661 = 18014398509481983`.
5. The exact sum of the three stored values is `18014398509481983/18014398509481984`, which is `1 − 1/2⁵⁴`. It is not 1. Rejected.

Check: `2⁵⁴ = 18014398509481984` and `18014398509481984 − 18014398509481983 = 1`, so the shortfall is exactly `1/2⁵⁴ ≈ 5.55 × 10⁻¹⁷`.

**In Python, line by line.** The snippet is a small stand-alone version of the target check (the project's helper has more checks; this is not its code). `Fraction(x)` applied to a float returns the exact fraction that the float stores.

<!-- run:073-16 -->
```python
from fractions import Fraction
import math

def check_target(target):
    if not all(math.isfinite(t) for t in target):
        return "rejected: nonfinite entry"
    if any(t < 0.0 for t in target):
        return "rejected: negative entry"
    exact_sum = sum(Fraction(t) for t in target)
    if exact_sum != 1:
        return f"rejected: stored values sum to 1 + ({float(exact_sum - 1):.3e}), not to 1"
    return "accepted"

print("Fraction(0.25) =", Fraction(0.25))
print("Fraction(1/3)  =", Fraction(1 / 3))
print("three stored thirds add to", sum(Fraction(1 / 3) for _ in range(3)))
print("float sum of three thirds == 1.0:", 1 / 3 + 1 / 3 + 1 / 3 == 1.0)
for target in ([0.5, 0.25, 0.25], [1 / 3, 1 / 3, 1 / 3], [0.0, 1.0, 0.0], [0.9, 0.05, 0.05], [1.5, -0.5, 0.0], [float("nan"), 0.5, 0.5]):
    print(target, "->", check_target(target))
```
<!-- out:073-16 -->
```text
Fraction(0.25) = 1/4
Fraction(1/3)  = 6004799503160661/18014398509481984
three stored thirds add to 18014398509481983/18014398509481984
float sum of three thirds == 1.0: True
[0.5, 0.25, 0.25] -> accepted
[0.1234567890053333, 0.1234567890053333, 0.1234567890053333] -> rejected: stored values sum to 1 + (-5.551e-17), not to 1
[0.0, 1.0, 0.0] -> accepted
[0.9, 0.05, 0.05] -> rejected: stored values sum to 1 + (2.776e-17), not to 1
[1.5, -0.5, 0.0] -> rejected: negative entry
[nan, 0.5, 0.5] -> rejected: nonfinite entry
```

Line by line:

- `math.isfinite(t)` is `False` for `inf` and `nan`. `all(...)` is `True` when every entry passes.
- `any(t < 0.0 for t in target)` is `True` when at least one entry is negative.
- `exact_sum = sum(Fraction(t) for t in target)` converts each stored float to its exact fraction and adds without rounding.
- `if exact_sum != 1:` compares the exact total with the integer one.
- The first four printed lines show the facts used by hand: `Fraction(0.25)` is `1/4`; `Fraction(1/3)` is the long fraction of step 3; the three stored thirds add to `18014398509481983/18014398509481984`; and the float sum `1/3 + 1/3 + 1/3 == 1.0` is `True`.
- The loop tries six targets.

Read the six results. `(0.5, 0.25, 0.25)` and the one-hot `(0, 1, 0)` are accepted. The three thirds are rejected with a shortfall of `−5.551e-17`, which is the `−1/2⁵⁴` computed by hand. `(0.9, 0.05, 0.05)` is rejected with an excess of `2.776e-17`: none of those three decimals is a binary rational. The last two are rejected for a negative entry and a nonfinite entry.

**Common mistake.** Assuming a library checks the target for you. PyTorch's `cross_entropy` accepts class probabilities as a target, and it does not test that they add to one.

<!-- run:073-26 -->
```python
import torch
import torch.nn.functional as F

z = torch.tensor([[2.0, 1.0, 0.0]], dtype=torch.float64)
by_index = F.cross_entropy(z, torch.tensor([1]))
one_hot = F.cross_entropy(z, torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float64))
soft = F.cross_entropy(z, torch.tensor([[0.5, 0.25, 0.25]], dtype=torch.float64))
doubled = F.cross_entropy(z, torch.tensor([[1.0, 0.5, 0.5]], dtype=torch.float64))
print("class index 1:           ", f"{by_index.item():.6f}")
print("one-hot probabilities:   ", f"{one_hot.item():.6f}")
print("soft target (1/2,1/4,1/4):", f"{soft.item():.6f}")
print("target that sums to 2:   ", f"{doubled.item():.6f}", "(no error raised)")
log_p = torch.log_softmax(z, dim=-1)[0]
print("by hand, -sum t_i log p_i for the soft target:", f"{-(torch.tensor([0.5, 0.25, 0.25]) * log_p).sum().item():.6f}")
```
<!-- out:073-26 -->
```text
class index 1:            1.407606
one-hot probabilities:    1.407606
soft target (1/2,1/4,1/4): 1.157606
target that sums to 2:    2.315212 (no error raised)
by hand, -sum t_i log p_i for the soft target: 1.157606
```

The first two lines agree: a class index and the matching one-hot row give the same loss, `1.407606`. The third line is the soft target `(1/2, 1/4, 1/4)`, and the last line confirms its value by hand as `−Σ t_i log p_i ≈ 1.157606` to six places. The fourth line passes a "target" that adds to 2. No error is raised, and the result is `2.315212`, exactly twice the third line: the function computed `−Σ t_i log p_i` for whatever weights it was given. How to notice: nothing in the output warns you; you have to check the row sums of soft targets yourself. Repair: assert that each row of a soft target adds to one (to a stated tolerance) at the place where the target is built.

**Why a researcher cares.** Soft targets are common in research code: label smoothing, knowledge distillation (training a small model on a large model's output probabilities), and mixtures of two examples' labels. Each builds a target by arithmetic, and a bug in that arithmetic gives rows that add to 0.9 or 1.1. The loss still decreases and the model still trains; the reported loss values are scaled, and comparisons with other runs are wrong. In this repository the smoothed target is built in [code/transformer.py](../../../code/transformer.py) lines 344 to 346 (`torch.full_like(logp, eps / (V - 1))`, then `scatter_` writes `1.0 - eps` at the true token): the `V − 1` other entries get `eps/(V − 1)` each, so each row adds to `(V − 1) × eps/(V − 1) + (1 − eps) = 1`. That one-line check, done by hand above, is the contract of this section applied to real code. The docstring on lines 337 to 340 notes that PyTorch's built-in `label_smoothing` option spreads `eps` over all `V` tokens instead: a different target, also normalized, and a reason two "label smoothing 0.1" losses can differ slightly.

## Translation practice

Translate “only score differences matter” into log(p_i/p_j)=z_i−z_j and
p(z+c1)=p(z). Translate “the common reference is redundant” into H1=0.
Translate “the loss is convex but full-space curvature is singular” into
vᵀHv≥0 with equality on span{1}. Translate “target zero” into no finite
logit minimizer, rather than into permission to declare an exact predicted
probability zero from a stored underflow. Translate “stable” into this
specific finite-range/intermediate/underflow contract, not exact arithmetic.

## Exercises

1. Normalize z=(log 3,log 2,0). Recover the score difference from p₁/p₂.
2. Prove all four common-shift identities, including the target premise
   required for loss invariance. What happens if the target total is2?
3. Derive the softmax Jacobian and log-loss gradient entry by entry. State
   their shapes and show the gradient coordinate sum.
4. At p=(1/2,1/4,1/4), compute the full Hessian and its curvature on
   v=(1,−1,0). Explain why the all-ones direction has zero curvature.
5. Prove the variance identity, characterize every exact null vector,
   and explain strict convexity on the mean-zero gauge.
6. Establish the bounded-logit lower curvature bound and the global
   1/2 upper bound. Why does the latter not imply global strong convexity?
7. For t=(1/2,1/4,1/4), find every finite optimizer, its gauge-fixed
   representative and minimum loss.
8. For t=(1/2,1/2,0), prove no finite optimizer exists and compute its
   infimum using z=(0,0,−a). Express the loss gap with log1p.
9. At z=(0,−1000), t=(0,1), explain why log(stored softmax) can fail
   while a centered log loss remains finite. Does the exact support change?
10. Analyze both z=(10^308,10^308) and z=(10^308,−10^308). Which
    failure is cancellation and which is unsupported difference range?
11. Analyze the stored inputs produced by adding 10^16 to(0,1,2).
    Decide which reference probabilities a correct numerical test must use.
12. For z=Wᵀx+b derive the weight/bias gradients. Explain why a computed
    zero gradient under underflow does not prove finite attainment. Apply
    the exact target-support theorem separately and name the helper's
    target-sum policy.

## Worked solutions

1. Exponential weights are(3,2,1), total6, so p=(1/2,1/3,1/6).
   p₁/p₂=3/2 and log(p₁/p₂)=log 3−log 2=z₁−z₂.
2. Factor exp(c) from the normalizer to get A(z+c1)=A(z)+c. It cancels
   in p, and subtracting shifted A from shifted z gives identical log p.
   L=A−tᵀz changes by c(1−Σt_i); it is invariant for unit-sum t.
   If total 2, that expression changes by −c. The original weighted loss
   −Σt_i log p_i remains invariant, but its correct algebraic expression
   is 2A−tᵀz, not A−tᵀz. The unit-sum premise prevents that mismatch.
3. ∂A/∂z_j=p_j. Thus ∂p_i/∂z_j=p_i(δ_ij−p_j). The Jacobian is
   shape(K,K); ∂L/∂z_j=p_j−t_j is a shape(K,) coordinate vector.
   Its sum is1−1=0. Its derivative is diag(p)−ppᵀ because t is fixed.
4. H rows are(1/4,−1/8,−1/8), (−1/8,3/16,−1/16),
   (−1/8,−1/16,3/16). Each row sums to zero. The curvature is
   1/4+3/16−2(−1/8)=11/16. The weighted variance of constant ones
   is zero, agreeing with H1=0.
5. Expand Σp_i(v_i−a)² using Σp_i=1 and a=Σp_i v_i to recover
   Σp_i v_i²−a²=vᵀHv. Every coefficient p_i is positive, so equality
   requires every v_i=a. A nonzero mean-zero vector cannot be constant.
   Along each nonconstant mean-zero segment the scalar second derivative
   is therefore positive, establishing strict convexity of the restriction.
6. For mean-zero v, Σ(v_i−a)²=‖v‖²+K a². Multiplying by p_min
   yields the lower bound; |z_i|≤M gives p_min≥exp(−2M)/K.
   Each Hessian absolute row sum is2p_i(1−p_i)≤1/2; selecting a maximal
   coordinate of an eigenvector bounds every eigenvalue by 1/2. Integrating
   H along segments yields a 1/2-Lipschitz gradient. For each fixed K≥2,
   the mean-zero path z(a)=a(e₁−(1/K)1) gives p→e₁ and H→0 as a→∞.
   Its curvature on the fixed unit gauge vector (e₁−e₂)/√2 tends to zero,
   ruling out every uniform positive lower bound on the unbounded gauge.
7. All finite optimizers are z=(log(1/2),log(1/4),log(1/4))+c1.
   Their mean-zero representative is(2log 2/3,−log 2/3,−log 2/3).
   The minimum is(1/2)log 2+(1/2)log 4=(3/2)log 2. There is a
   unique representative after fixing the gauge, not a unique full vector.
8. A finite p₃ is positive while t₃=0, so stationarity p=t is impossible.
   Along the stated family p₁=p₂=1/(2+exp(−a)), and
   L=log(2+exp(−a))=log 2+log1p(exp(−a)/2). The last term is positive
   for every finite real a and tends to zero. The support lower-bound proof
   establishes log 2 as the infimum over all logits, not merely this family.
9. The exact second probability is exp(−1000)/(1+exp(−1000))>0.
   Its stored value underflows to zero, making log(stored p₂) invalid or−∞.
   Centered log p₂=−1000−log(1+exp(−1000)) remains near −1000,
   giving finite loss near 1000. Exact support still contains both classes.
10. For the tied vector d=(0,0), log probabilities are−log 2.
    Forming rounded A≈10^308 then subtracting it loses this normalization;
    that is cancellation of huge nearly equal represented quantities.
    For opposite extremes, the second centered difference is−2·10^308,
    outside finite float64 range. The deliberate helper rejects it rather
    than pretending that all finite input logits have supported differences.
11. The stored vector is(10^16,10^16,10^16+2). Relative to its first
    entry it has differences(0,0,2), and centered differences(−2,−2,0).
    A reference for the actual input normalizes those stored differences.
    The intended real shift preserves(0,1,2), but that middle increment was
    lost before normalization. Testing against that unavailable intended
    vector would misattribute input representation loss to the algorithm.
12. Since ∂z_j/∂W_ij=x_i, ∂L/∂W_ij=x_i(p_j−t_j), hence
    ∇_W L=x(p−t)ᵀ of shape(d,K) and ∇_b L=p−t of shape(K,).
    Underflow can make stored p equal a one-hot target, giving computed
    gradient0, while exact finite p still has every entry positive. The
    exact zero-target objective has no finite minimizer. The helper accepts
    only nonnegative targets whose stored float64 values sum to one exactly
    as binary rationals; it rejects approximate thirds and does not silently
    normalize them. These are representation and attainment statements,
    not conclusions inferred from a small computed gradient.

## Checkpoint

Explain why all finite exact logits have full support, why a common shift
is a null direction, why the gauge is strictly convex without global strong
convexity, and why positive and zero targets have different optimizer
boundaries. Predict which finite-input cases overflow, underflow or erase
differences before running. Use log probabilities directly, retain the
finite-range rejection and underflow diagnostics, and interpret a computed
zero tail through the exact theorem rather than as proof of attainment.

Use the [runnable project and CLI](../../projects/09_stable_logits/README.md)
for complete commands and imports.

The fixed [numerical protocol](../../projects/09_stable_logits/PROTOCOL.md) declares the runnable helper
and interaction's evidence scope. Follow the source-hashed replay (not included in public edition),
saved results (not included in this public edition) and observed limits (not included in public edition) to connect
the formulas with code and execution. The separate entropy/support chapter 072 provides the broader probability interpretation.

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever scores, a softmax, a log-probability or a classification loss appears in a paper, a log or your own code.

1. **Are these scores, probabilities or log-probabilities?** Scores can be any real number. Probabilities are between 0 and 1 and add to one. Log-probabilities are zero or negative. A function that expects one and receives another gives no error and wrong numbers.
2. **Along which axis is the softmax taken?** The axis of the classes (or, in attention, of the keys). Check that the output adds to one along that axis.
3. **Which differences matter?** Only differences between scores in the same row. A constant added to a whole row is invisible in the output.
4. **Is anything dividing or multiplying the scores before the softmax?** A temperature, or the `1/√d_k` of attention. That rescales the differences and changes the distribution.
5. **How large can the scores get, and in which float type?** `exp` overflows above about 709 in float64, about 88 in float32 and about 11 in float16, and the sum of `K` exponentials can overflow up to `log K` earlier (the investigation below finds float16 failing at 11). Is the maximum subtracted before any `exp`?
6. **Is a logarithm ever applied to a stored probability?** If so, that probability can be a stored zero. Use a log-softmax or a loss that takes scores.
7. **What is the target, and does each row of it add to one?** A class index, a one-hot row or a soft row. Does it contain zeros? If yes, that fixed-target loss has no finite minimizer over freely adjustable logits. A shared model may still have a finite minimizer, as the identical-input, opposite-label example above shows. Check which scores its parameters can realize.
8. **What is the gradient at the scores?** It should be `p − t` (divided by the number of counted examples when the loss is a mean). Its entries add to zero in each row. Check one row with a finite difference at a middle-sized step.
9. **Is a printed zero exact?** With finite real scores, at least two classes and a unit-sum nonnegative target, exact probabilities lie strictly between 0 and 1 and exact loss is positive. Printed endpoints or zero loss therefore reflect rounding. A zero gradient needs a separate check: the whole logit gradient is exactly zero when `p = t` for a positive target, and individual entries can be zero whenever `p_i = t_i`. A target containing a zero prevents a whole zero logit gradient for that one row. Shared-parameter gradients can vanish by cancellation.

### Where this lives in real systems

Each pointer below was checked by opening the file.

- **Softmax over attention scores.** [code/transformer.py](../../../code/transformer.py), line 64: `attn = scores.softmax(dim=-1)`. The scores are divided by `math.sqrt(d_k)` on line 57, the rescaling of question 4.
- **The mask is a very negative score.** The same file, line 63: `scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)`, with the comment on lines 59 to 62 that explains the choice over `-inf`. The main tutorial walks these lines in [Transformer line by line, part 2, section L2.5](../../../tutorial/00_transformer_line_by_line_2_attention_and_masks.md) and derives the subtraction of the maximum in section L2.6.4.
- **Log-softmax for the loss, never log of softmax.** The same file, line 342: `logp = logits.log_softmax(dim=-1).view(-1, V)`, inside `label_smoothed_loss` (lines 336 to 349), which then computes `-(true_dist * logp).sum(dim=-1)`: the formula `−Σ t_i log p_i` of this lesson with a soft target.
- **Log-probabilities added along a sequence.** The same file, line 394: `logp = model.generator(out[:, -1]).log_softmax(-1)`; the next line adds these to each beam's running total. Adding log-probabilities replaces multiplying probabilities, which would underflow for long sequences.
- **The naive failure measured in 32-bit arithmetic.** [Chapter 40, section 40.2](../../../tutorial/40_numerics_and_mixed_precision.md) prints `softmax logits= [100.0, 101.0] naive= [nan, nan]` beside the stable result, and section 40.9 lists attention scores and losses as the first places to look for a nonfinite value.
- **The gradient `p − y` in a full backward pass.** [Chapter 15, section 15.9 (j)](../../../tutorial/15_backprop_by_hand.md) uses it with an average over counted tokens.
- **Temperature at generation time.** [Transformer line by line, part 7, section T7.23](../../../tutorial/00_transformer_line_by_line_7_greedy_and_beam_decoding.md).

### A small investigation

**Question.** At which score size does the naive softmax first fail, and does the answer depend on the float type in the way the theory says?

**Prediction, written before running.** The naive softmax computes `exp(z)` for the largest score. That overflows when `z` is above the logarithm of the largest finite number of the float type. So for scores `(top, top − 1, top − 2)` with integer `top`, the first failing `top` should be the first integer above `log(largest value)`: `floor(log(max)) + 1`. From the largest values of the three types (about `6.55 × 10^4`, `3.40 × 10^38`, `1.80 × 10^308`) that predicts 12 for float16, 89 for float32 and 710 for float64. The stable softmax should give `(0.6652, 0.2447, 0.0900)` at every one of those sizes and far beyond, because it only ever sees the centered scores `(0, −1, −2)`.

**Method.** For each float type, raise `top` from 1 upward and record the first value where the naive softmax returns something that is not a probability vector: an entry that is not finite, or entries that do not add to one (the test allows a difference of up to 0.01 from one, far more than rounding produces). Record also the first value where an entry is not finite. Compare with the prediction. Then evaluate the stable softmax at the failure point and at a much larger score.

**Criterion, decided before running.** The prediction is confirmed if the measured first failure equals `floor(log(max)) + 1` for all three types, and the stable softmax returns `(0.6652, 0.2447, 0.0900)` to four places in every case tried. Any mismatch refutes it.

<!-- run:073-17 -->
```python
import math
import numpy as np

def naive_softmax(z):
    with np.errstate(over="ignore", invalid="ignore"):
        w = np.exp(z)
        return w / w.sum()

def stable_softmax(z):
    w = np.exp(z - z.max())
    return w / w.sum()

def is_probability_vector(p):
    p64 = p.astype(np.float64)
    return bool(np.all(np.isfinite(p64)) and abs(p64.sum() - 1.0) < 0.01)

extra = math.log(1 + math.exp(-1) + math.exp(-2))
print("log(1 + exp(-1) + exp(-2)) =", f"{extra:.4f}")
for dtype in (np.float16, np.float32, np.float64):
    biggest = float(np.finfo(dtype).max)
    predicted = math.floor(math.log(biggest)) + 1
    sum_predicted = math.floor(math.log(biggest) - extra) + 1
    first_bad = None
    first_nonfinite = None
    for top in range(1, 2000):
        z = np.array([top, top - 1, top - 2], dtype=dtype)
        p = naive_softmax(z)
        if first_bad is None and not is_probability_vector(p):
            first_bad = top
        if not np.all(np.isfinite(p)):
            first_nonfinite = top
            break
    z = np.array([first_bad, first_bad - 1, first_bad - 2], dtype=dtype)
    with np.errstate(over="ignore"):
        w = np.exp(z)
        total = w.sum()
    print(f"{dtype.__name__}: largest value {biggest:.4e}, log of it {math.log(biggest):.4f}")
    print(f"   predicted first failing top score {predicted}, measured {first_bad} (first non-finite output at {first_nonfinite})")
    print(f"   first top at which the sum of the three exps overflows, floor(log(max) - {extra:.4f}) + 1: {sum_predicted}")
    print(f"   at {first_bad}: exps {w}  sum {total}")
    print(f"   naive at {first_bad}: {naive_softmax(z)}   stable at {first_bad}: {np.round(stable_softmax(z).astype(np.float64), 4)}")
    big = np.array([10000, 9999, 9998], dtype=dtype) if dtype is not np.float16 else np.array([60000, 59999, 59998], dtype=dtype)
    print(f"   stable at top score {int(big[0])}: {np.round(stable_softmax(big).astype(np.float64), 4)}")
```
<!-- out:073-17 -->
```text
log(1 + exp(-1) + exp(-2)) = 0.4076
float16: largest value 6.5504e+04, log of it 11.0899
   predicted first failing top score 12, measured 11 (first non-finite output at 12)
   first top at which the sum of the three exps overflows, floor(log(max) - 0.4076) + 1: 11
   at 11: exps [5.987e+04 2.203e+04 8.104e+03]  sum inf
   naive at 11: [0. 0. 0.]   stable at 11: [0.6655 0.2448 0.0901]
   stable at top score 60000: [0.3333 0.3333 0.3333]
float32: largest value 3.4028e+38, log of it 88.7228
   predicted first failing top score 89, measured 89 (first non-finite output at 89)
   first top at which the sum of the three exps overflows, floor(log(max) - 0.4076) + 1: 89
   at 89: exps [          inf 1.6516363e+38 6.0760298e+37]  sum inf
   naive at 89: [nan  0.  0.]   stable at 89: [0.6652 0.2447 0.09  ]
   stable at top score 10000: [0.6652 0.2447 0.09  ]
float64: largest value 1.7977e+308, log of it 709.7827
   predicted first failing top score 710, measured 710 (first non-finite output at 710)
   first top at which the sum of the three exps overflows, floor(log(max) - 0.4076) + 1: 710
   at 710: exps [            inf 8.21840746e+307 3.02338314e+307]  sum inf
   naive at 710: [nan  0.  0.]   stable at 710: [0.6652 0.2447 0.09  ]
   stable at top score 10000: [0.6652 0.2447 0.09  ]
```

**Result.** The first part of the prediction holds for float32 and float64 (measured 89 and 710, equal to the predicted values) and fails for float16: the naive softmax already fails at 11, not 12. At 89 and 710 the naive output is `[nan, 0, 0]`: the largest exponential is `inf`, the sum is `inf`, `inf/inf` is `nan`, and the two finite exponentials divided by `inf` are 0.

The float16 failure at 11 has a different cause, and the printed line `at 11` shows it. Every exponential fits: `exp(11) ≈ 59874` is stored as `59872`, `exp(10) ≈ 22026` as `22032`, `exp(9) ≈ 8103` as `8104`, all below the largest float16, `65504`. Their sum is `59872 + 22032 + 8104 = 90008`, which is above `65504`, so the sum overflows to `inf`. Each finite exponential divided by `inf` is `0`, and the output `[0, 0, 0]` is finite, so a test for "not finite" alone would have missed it; the first non-finite output comes one step later, at 12. My prediction looked only at the largest exponential. The correct condition looks at the sum: `exp(top)(1 + exp(−1) + exp(−2))` overflows when `top > log(max) − log(1 + exp(−1) + exp(−2)) ≈ log(max) − 0.4076` (four-place display). For float16 that is `11.0899 − 0.4076 = 10.6823`, so the first failing integer is 11. For float32 (`88.7228 − 0.4076 = 88.3152`) and float64 (`709.7827 − 0.4076 = 709.3751`) the corrected rule gives the same 89 and 710 as the first rule, which is why only float16 showed the difference. In general, a sum of `K` exponentials can overflow up to `log K` below the point where the largest one does.

The second part of the prediction fails in both float16 cases, and both failures are instructive. At the failure point, 11, float16 prints `(0.6655, 0.2448, 0.0901)` instead of `(0.6652, 0.2447, 0.0900)`: off by `0.0003`, `0.0001` and `0.0001` in the fourth place, so the four-place criterion is not met. The stable formula worked as designed; the shortfall is the precision of float16 itself. Its neighbouring numbers between 0.5 and 1 are `2⁻¹¹ ≈ 0.00049` apart, so no float16 result near `0.665` can be trusted to the fourth decimal place. In float16 at a top score of 60000 the stable softmax returns `(0.3333, 0.3333, 0.3333)`, not `(0.6652, 0.2447, 0.0900)`. The algorithm is not at fault. Near 60000, neighbouring float16 values are 32 apart, so `59999` and `59998` cannot be stored and both round to `60000`. The stable softmax received three equal scores and correctly returned the uniform distribution. This is the lesson's `10^16` example at a smaller scale: differences erased when the scores were stored cannot be restored by any formula applied afterwards.

**What would have changed my mind.** A measured failure point different from `floor(log(max)) + 1` would have meant that something other than the overflow of the largest `exp` causes the failure. That happened in float16, and the other cause is the overflow of the sum. A wrong stable result at a score size where the three scores are stored exactly, in a type with enough digits for the four-place test (as at 10000 in float32 and float64), would have meant the centered formula has a flaw. That did not happen. What I had not predicted, and should have, are the two float16 rows: the overflow of the sum before the overflow of any single term, and the scores at 60000 that cannot be stored. My prediction said "at every size", and the correct statement is "at every size at which the scores themselves are stored exactly, to the precision of the float type".

### Say it in one minute

"Softmax turns a row of scores into probabilities: exponentiate each score, then divide by the sum. Only differences between scores matter, because a constant added to every score multiplies top and bottom by the same factor and cancels. The log of the sum of the exponentials is called log-sum-exp; a log-probability is the score minus log-sum-exp. The log loss is minus the log-probability of the true class, or in general minus the target-weighted sum of log-probabilities. Its gradient with respect to the scores is prediction minus target, p minus y: every entry between minus one and one, the entries adding to zero. The loss is convex in the scores, flat along the common shift, and its curvature along any direction of length one is never more than one half and can be arbitrarily small. With one-hot targets no finite scores reach the infimum, zero, and there is no minimum; the loss only approaches zero. On a computer, e to the thousand overflows and e to the minus thousand is stored as zero, so I never exponentiate raw scores: I subtract the maximum first, which the shift invariance allows, and I compute log-probabilities directly as the centered score minus the log of the sum of the exponentials of the centered scores. I never take the log of a stored probability. Masking in attention uses underflow on purpose: a score far below the kept maximum has a centered exponential that rounds to zero. A fully masked row needs explicit handling."

## More practice, fully worked

Work each problem on paper before reading its solution.

### Problem 1 (routine, by hand)

Two classes have scores `z = (3, 1)`. Compute the two probabilities. Then show that `p_1` depends only on the difference `z_1 − z_2 = 2`.

**Worked solution.**

1. `exp(3) ≈ 20.085537` and `exp(1) ≈ 2.718282`.
2. Normalizer: `20.085537 + 2.718282 = 22.803819`.
3. `p_1 ≈ 20.085537/22.803819 ≈ 0.880797`. `p_2 ≈ 2.718282/22.803819 ≈ 0.119203`.
4. Check: `0.880797 + 0.119203 = 1.000000`.
5. For the second part, divide the top and bottom of `p_1 = exp(z_1)/(exp(z_1) + exp(z_2))` by `exp(z_1)`: `p_1 = 1/(1 + exp(z_2 − z_1)) = 1/(1 + exp(−(z_1 − z_2)))`.
6. With difference 2: `exp(−2) ≈ 0.135335`, and `1/1.135335 ≈ 0.880797`. The same value, from the difference alone.

The function `1/(1 + exp(−x))` is called the **logistic sigmoid**. Step 5 shows that a two-class softmax is the sigmoid of the score difference.

### Problem 2 (by hand, the stable route)

Compute `A(z)` for `z = (−500, −501)` without ever writing a number smaller than 0.1 or larger than 1000 in size. Then give both log-probabilities.

**Worked solution.**

1. `m = max(−500, −501) = −500`.
2. Centered scores: `d = (−500 − (−500), −501 − (−500)) = (0, −1)`.
3. `exp(0) = 1` and `exp(−1) ≈ 0.367879`.
4. Keep `s = 1 + exp(−1) ≈ 1.367879441171` (twelve decimal places). The six-place sum `1.367879` would instead give `log(1.367879) ≈ 0.313261`.
5. For the unrounded sum, `log s ≈ 0.313261687518` (twelve places), or `0.313262` to six places.
6. `A = m + log s ≈ −500 + 0.313262 = −499.686738`.
7. Log-probabilities: `log p_1 = −log s ≈ −0.313262` and `log p_2 = −1 − log s ≈ −1.313262` (six places).
8. Check using the unrounded log-probabilities: `exp(−log s) = 1/s ≈ 0.731059` and `exp(−1 − log s) = exp(−1)/s ≈ 0.268941` (six places). Their displayed sum is `1.000000`. Exponentiating the six-place log-probability instead gives `exp(−0.313262) ≈ 0.731058`; keep the unrounded value for the check. These are also the two kept weights in snippet 073-15, where the score difference was 1.

The direct route would need `exp(−500) ≈ 7 × 10^−218`. It happens to be storable in float64 and would not be in float32; the centered route does not depend on that.

### Problem 3 (find and repair the error)

A colleague's loss function works in testing and returns `inf` in training. Find the error and repair it.

<!-- run:073-22 -->
```python
import numpy as np

def loss_broken(z, true_class):
    with np.errstate(divide="ignore"):
        p = np.exp(z) / np.exp(z).sum()
        return -np.log(p[true_class])

def loss_repaired(z, true_class):
    d = z - z.max()
    return np.log(np.exp(d).sum()) - d[true_class]

for z in (np.array([0.0, -5.0]), np.array([0.0, -800.0])):
    print("scores", z, " broken:", loss_broken(z, 1), " repaired:", loss_repaired(z, 1))
```
<!-- out:073-22 -->
```text
scores [ 0. -5.]  broken: 5.006715348489118  repaired: 5.006715348489118
scores [   0. -800.]  broken: inf  repaired: 800.0
```

**Worked solution.** `loss_broken` forms the probabilities and then takes a logarithm. For scores `(0, −5)` nothing goes wrong, which is why testing passed. For `(0, −800)`: `exp(−800)` underflows to `0.0`, so the stored `p[1]` is `0.0`, and `−log(0.0)` is `inf`. (The `np.errstate` line only hides NumPy's warning; without it the warning "divide by zero encountered in log" is the first clue.) The exact loss is `800 + log(1 + exp(−800))`, which is `800` to every digit a float64 holds. `loss_repaired` uses the centered formula of this lesson, `log s − d_c`: `d = (0, −800)`, `s = 1 + 0 = 1`, `log s = 0`, and the loss is `0 − (−800) = 800.0`. The repair removed the stored probability from the computation; it did not add a small constant inside the logarithm, a common patch that changes the loss for every input.

### Problem 4 (explain aloud)

Explain to a colleague, in under a minute and without writing anything, why an attention mask is applied to the scores before the softmax and not to the weights after it, and why this repository fills with the most negative finite number and not with minus infinity.

**Model answer.** "For a row with at least one allowed position, the weights should add to one. Zeroing blocked weights after softmax requires renormalizing the remaining weights. Masking scores lets softmax do that normalization, provided each fill is far enough below the kept maximum for its centered exponential to round to zero. Minus infinity works for a nonempty kept set. A finite fill needs a check against the kept scores; a negative absolute value alone is not enough. If every position is blocked, minus infinity gives NaNs in this centered computation. A finite fill gives uniform weights and avoids NaNs, but those weights still mix the blocked values. Discard or zero that row before it affects a retained output or loss. For values `(1, 2, 3)` the uniform row returns 2; changing the last blocked value to 6 makes it return 3. The repository uses the float type's most negative finite value, which fits that type. It still needs this policy for fully masked rows."

### Problem 5 (coding)

Write a NumPy function that computes log-softmax for a whole batch: an array of shape `(N, K)` with one row of scores per example. It must be stable for scores near 1000 and near −2000. Use it to compute the mean log loss for given true classes.

**Worked solution.** The one new point compared with the single-row version is the axis. `z.max(axis=-1)` takes the maximum along the last axis and returns shape `(N,)`. Subtracting that from an `(N, K)` array fails, or silently lines up the wrong axes when `N = K`. `keepdims=True` keeps the reduced axis as a length-1 axis, shape `(N, 1)`, and NumPy then subtracts each row's maximum from that row (broadcasting, lesson 062).

<!-- run:073-23 -->
```python
import numpy as np

np.set_printoptions(suppress=True)

def log_softmax(z, axis=-1):
    m = z.max(axis=axis, keepdims=True)
    d = z - m
    log_s = np.log(np.exp(d).sum(axis=axis, keepdims=True))
    return d - log_s

Z = np.array([[2.0, 1.0, 0.0],
              [1002.0, 1001.0, 1000.0],
              [0.0, -1000.0, -2000.0],
              [5.0, 5.0, 5.0]])
targets = np.array([1, 1, 0, 2])

L = log_softmax(Z)
print("shape in", Z.shape, " shape of the row maxima", Z.max(axis=-1, keepdims=True).shape, " shape out", L.shape)
print(np.round(L, 6))
print("each row of exp(L) adds to:", np.round(np.exp(L).sum(axis=-1), 12))
per_example = np.abs(L[np.arange(4), targets])
print("loss per example:", np.round(per_example, 6))
print("mean loss:", f"{per_example.mean():.6f}")

try:
    wrong = Z - Z.max(axis=-1)
except ValueError as e:
    print("without keepdims:", type(e).__name__, "-", e)
```
<!-- out:073-23 -->
```text
shape in (4, 3)  shape of the row maxima (4, 1)  shape out (4, 3)
[[   -0.407606    -1.407606    -2.407606]
 [   -0.407606    -1.407606    -2.407606]
 [    0.       -1000.       -2000.      ]
 [   -1.098612    -1.098612    -1.098612]]
each row of exp(L) adds to: [1. 1. 1. 1.]
loss per example: [1.407606 1.407606 0.       1.098612]
mean loss: 0.978456
without keepdims: ValueError - operands could not be broadcast together with shapes (4,3) (4,)
```

Line by line:

- `np.set_printoptions(suppress=True)` makes NumPy print small and large numbers in fixed notation.
- `m = z.max(axis=axis, keepdims=True)` holds one maximum per row, shape `(4, 1)`.
- `d = z - m` centers each row; every row of `d` has a 0 in the position of its largest score.
- `log_s = np.log(np.exp(d).sum(axis=axis, keepdims=True))` is `log s` for each row, shape `(4, 1)`.
- `return d - log_s` is the centered formula for all rows at once.
- `L[np.arange(4), targets]` picks, from row `n`, the entry in column `targets[n]`: the log-probability of each example's true class. `np.abs` turns these nonpositive numbers into losses and avoids printing a negative zero.
- The `try` block shows the error without `keepdims`: shapes `(4,3)` and `(4,)` cannot be broadcast together.

Read the output. Rows 1 and 2 are the same up to a shift of 1000 and have identical log-probabilities. Row 3, `(0, −1000, −2000)`, gives `(0, −1000, −2000)`: `log s` is `log(1 + 0 + 0) = 0`. Row 4, three equal scores, gives `−log 3 ≈ −1.098612` three times. Each row of `exp(L)` adds to one. The losses are `1.407606, 1.407606, 0, 1.098612`, with mean `(1.407606 + 1.407606 + 0 + 1.098612)/4 = 3.913824/4 = 0.978456`.

### Problem 6 (connects to machine learning)

(a) A language model with a vocabulary of `V` tokens is initialized so that all its output scores are equal. What loss should the first training step print, and what is the gradient at the scores? Evaluate for `V = 37000`, about the vocabulary size of the English-German model in the Transformer paper. (b) For a linear layer `z = Wᵀx + b`, check the formula `∇_W L = x(p − t)ᵀ` numerically.

**Worked solution.** (a) Equal scores give equal probabilities, `p_i = 1/V` for every token (softmax of a constant vector; shift it to all zeros, every exponential is 1, the normalizer is `V`). The loss is `−log(1/V) = log V`. For `V = 37000`: `log 37000 ≈ 10.5187`. The gradient is `p − t`: `1/V − 1` at the true token and `1/V` at each other token; for `V = 37000`, `1/V ≈ 2.7 × 10⁻⁵`.

<!-- run:073-24 -->
```python
import math
import numpy as np

for V in (3, 50, 37000):
    z = np.zeros(V)
    d = z - z.max()
    log_p = d - np.log(np.exp(d).sum())
    loss = -log_p[0]
    p = np.exp(log_p)
    grad = p.copy()
    grad[0] -= 1.0
    print(f"V = {V:>5}: loss {loss:.6f}  log V {math.log(V):.6f}  gradient on the true class {grad[0]:.6f}  on each other class {grad[1]:.3e}")
```
<!-- out:073-24 -->
```text
V =     3: loss 1.098612  log V 1.098612  gradient on the true class -0.666667  on each other class 3.333e-01
V =    50: loss 3.912023  log V 3.912023  gradient on the true class -0.980000  on each other class 2.000e-02
V = 37000: loss 10.518673  log V 10.518673  gradient on the true class -0.999973  on each other class 2.703e-05
```

The printed loss equals `log V` in all three rows. This checks the equal-score assumption of the exercise. A different loss under that assumption calls for investigating the scores, targets and loss calculation. Nonuniform initial predictions can give a loss above or below `log V` without a bug or leakage. For binary scores `(2, 0)` and equally frequent labels, the mean loss is about `1.126928`, above `log 2 ≈ 0.693147`. Predictions `(0.9, 0.1)` matching legitimate class frequencies give mean loss about `0.325083`, below `log 2`. Compute the reference from the actual predictions and targets before drawing a conclusion. The main tutorial quotes the same reference value, `ln 37000 ≈ 10.5`, in [Chapter 10](../../../tutorial/10_training_and_inference.md).

(b) The snippet uses two features and three classes, with weights chosen so that the scores are the lesson's `(2, 1, 0)`.

<!-- run:073-18 -->
```python
import numpy as np

def softmax(z):
    w = np.exp(z - z.max())
    return w / w.sum()

def loss_from_weights(W, b, x, t):
    z = W.T @ x + b
    d = z - z.max()
    return np.log(np.exp(d).sum()) - (t * d).sum()

x = np.array([1.0, 2.0])                       # d = 2 features
W = np.array([[0.5, 0.0, -0.5],
              [0.75, 0.5, 0.25]])              # shape (d, K) = (2, 3)
b = np.zeros(3)
t = np.array([0.0, 1.0, 0.0])

z = W.T @ x + b
p = softmax(z)
print("scores z = W^T x + b:", z)
print("p - t:", np.round(p - t, 6))
grad_W = np.outer(x, p - t)
print("x (p - t)^T, shape", grad_W.shape)
print(np.round(grad_W, 6))

h = 1e-6
numeric = np.zeros_like(W)
for i in range(2):
    for j in range(3):
        E = np.zeros_like(W)
        E[i, j] = 1.0
        numeric[i, j] = (loss_from_weights(W + h * E, b, x, t) - loss_from_weights(W - h * E, b, x, t)) / (2 * h)
print("finite differences")
print(np.round(numeric, 6))
print("agree to 1e-8:", bool(np.abs(numeric - grad_W).max() < 1e-8))
```
<!-- out:073-18 -->
```text
scores z = W^T x + b: [2. 1. 0.]
p - t: [ 0.665241 -0.755272  0.090031]
x (p - t)^T, shape (2, 3)
[[ 0.665241 -0.755272  0.090031]
 [ 1.330482 -1.510543  0.180061]]
finite differences
[[ 0.665241 -0.755272  0.090031]
 [ 1.330482 -1.510543  0.180061]]
agree to 1e-8: True
```

`W.T @ x + b` gives the scores `(2, 1, 0)`. `np.outer(x, p - t)` is the outer product `x(p − t)ᵀ`: its first row is `1 × (p − t)` and its second row is `2 × (p − t)`, because `x = (1, 2)`. The double loop perturbs one weight at a time and computes a central difference; the two tables agree to `10⁻⁸`. Every column of the gradient is a multiple of `x`: the update to the weights of class `j` moves them along the input, by an amount set by that class's error `p_j − t_j`.

### Problem 7 (harder: temperature and the gradient)

The loss is computed from scores divided by a temperature `T`: `L(z) = −Σ t_i log p_i(z/T)`. Find the gradient with respect to the original scores `z`, and check it numerically.

**Worked solution.**

1. Name the scaled scores `u = z/T`, so `u_j = z_j/T`.
2. By Idea 4 of the gradient part, `∂L/∂u_j = p_j(u) − t_j`.
3. `∂u_j/∂z_j = 1/T`, and `u_j` does not depend on any other `z_k`.
4. Chain rule: `∂L/∂z_j = (p_j(u) − t_j) × (1/T)`.
5. Result: `∇_z L = (p(z/T) − t)/T`.

<!-- run:073-25 -->
```python
import math

def softmax(scores):
    m = max(scores)
    weights = [math.exp(z - m) for z in scores]
    total = sum(weights)
    return [w / total for w in weights]

def loss_T(scores, target, T):
    scaled = [z / T for z in scores]
    m = max(scaled)
    d = [z - m for z in scaled]
    return math.log(sum(math.exp(x) for x in d)) - sum(t * x for t, x in zip(target, d))

scores = [2.0, 1.0, 0.0]
target = [0.0, 1.0, 0.0]
h = 1e-6
for T in (0.5, 1.0, 2.0):
    p = softmax([z / T for z in scores])
    formula = [(pi - ti) / T for pi, ti in zip(p, target)]
    numeric = []
    for j in range(3):
        up = list(scores)
        up[j] += h
        down = list(scores)
        down[j] -= h
        numeric.append((loss_T(up, target, T) - loss_T(down, target, T)) / (2 * h))
    print(f"T = {T}: (p - t)/T = {[f'{g:.6f}' for g in formula]}")
    print(f"         finite    = {[f'{g:.6f}' for g in numeric]}")
```
<!-- out:073-25 -->
```text
T = 0.5: (p - t)/T = ['1.733627', '-1.765379', '0.031752']
         finite    = ['1.733627', '-1.765379', '0.031752']
T = 1.0: (p - t)/T = ['0.665241', '-0.755272', '0.090031']
         finite    = ['0.665241', '-0.755272', '0.090031']
T = 2.0: (p - t)/T = ['0.253240', '-0.346402', '0.093162']
         finite    = ['0.253240', '-0.346402', '0.093162']
```

The formula and the finite differences agree at all three temperatures, and the row `T = 1.0` is the familiar `(0.665241, −0.755272, 0.090031)`. Two effects act together: the temperature changes `p`, and it also scales the whole gradient by `1/T`. At `T = 2` the two largest gradient entries are less than half their size at `T = 1` (`0.253240/0.665241 ≈ 0.381` and `0.346402/0.755272 ≈ 0.459`), while the third entry rises slightly, from `0.090031` to `0.093162`: going from `T = 1` to `T = 2` more than doubles `p_3`, from `0.090031` to `0.186324` (snippet 073-04), and `0.186324/2 = 0.093162`. So the factor `1/T` does not shrink every entry; the change in `p` can outweigh it for a class whose probability grows. Hinton, Vinyals and Dean's distillation paper (Sources, item 9) trains with a temperature above 1 for this kind of loss, and anyone who does so must account for that factor when choosing a learning rate.

### Problem 8 (hard: what label smoothing does to the optimizer)

Three classes, true class 2, label smoothing with `eps = 0.1` in the style of `code/transformer.py`: the true class gets `1 − eps` and the other two share `eps`. (a) Write the target. (b) Does the loss have a finite minimizer? If so, find the score gap between the true class and each other class at the minimizer. (c) What is the minimum loss? (d) Compare with the one-hot target.

**Worked solution.**

1. (a) The other `V − 1 = 2` classes get `eps/(V − 1) = 0.1/2 = 0.05` each. The target is `t = (0.05, 0.9, 0.05)`. Check: `0.05 + 0.9 + 0.05 = 1`.
2. (b) Every `t_i > 0`, so by the section "Positive targets have finite optimizers" the minimizers are `z_i = log t_i + c`.
3. The gap is `z_2 − z_1 = log t_2 − log t_1 = log(0.9/0.05) = log 18 ≈ 2.890372`. The same for `z_2 − z_3`.
4. (c) The minimum is the entropy of the target: `−(0.9 log 0.9 + 0.05 log 0.05 + 0.05 log 0.05) = −(0.9 log 0.9 + 0.1 log 0.05)`. With the logarithms rounded to seven decimal places, `log 0.9 ≈ −0.1053605` and `log 0.05 ≈ −2.9957323`, this is `≈ 0.9 × 0.1053605 + 0.1 × 2.9957323 = 0.09482445 + 0.29957323 = 0.39439768 ≈ 0.394398` (six places). With full-precision logarithms the two terms are approximately `0.09482446409` and `0.29957322736`, and the sum is approximately `0.39439769145` (eleven decimal places), the same to six places.
5. (d) With the one-hot target `(0, 1, 0)` there is no finite minimizer: the infimum is 0 and the gap `z_2 − z_1` must grow without bound to approach it. With smoothing, the best possible gap is the finite number `log 18 ≈ 2.89`, and the best possible loss is `0.394`, not 0.

Check by a different route: at the minimizer `p = t`, so the gradient `p − t` is zero, and pushing the true score higher than a gap of `log 18` raises the loss again. This is why a model trained with label smoothing shows a training loss that levels off well above zero; the floor is the entropy of the smoothed target, not a failure to learn.

## Notebook

The companion notebook is [pq073_stable_log_sum_exp_softmax_and_log_loss.ipynb](../../../notebooks/prereq_steps/pq073_stable_log_sum_exp_softmax_and_log_loss.ipynb). It follows this lesson in order. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the scores, the shift, the list of temperatures, the true class, the finite-difference step, the target and the size of the scores that overflow. It draws this lesson's figures live from your numbers, adds a plot of the probabilities against temperature that you can change, and ends with five "Try it" exercises with worked answers that run. It uses only the standard library, NumPy and Matplotlib (no PyTorch), so the PyTorch comparisons stay in this lesson's snippets 073-14, 073-15 and 073-26. Its source of truth is the paired file `notebooks/prereq_steps/pq073_stable_log_sum_exp_softmax_and_log_loss.py`.

## Sources

Every URL below was opened on 2026-12-08, and the cited statement was read on the page.

**Primary sources**

1. Python Software Foundation, "`math` — Mathematical functions", Python 3.13 documentation, <https://docs.python.org/3.13/library/math.html>, accessed 2026-12-08. States that `math.exp(x)` returns "e raised to the power x", that `math.log1p(x)` is "calculated in a way which is accurate for x near zero", that `math.fsum` returns "an accurate floating-point sum", that `math.ulp(x)` returns "the value of the least significant bit of the float x", and, in its implementation note, that the current implementation raises `ValueError` for `log(0.0)` and `OverflowError` "for results that overflow (for example, `exp(1000.0)`)". Used in "Step by step: compute centered log probabilities directly" (snippets 073-12, 073-13, 073-21) and for `log1p` in snippet 073-10.
2. Python Software Foundation, "`sys` — System-specific parameters and functions: `sys.float_info`", Python 3.13 documentation, <https://docs.python.org/3.13/library/sys.html>, accessed 2026-12-08. Describes `float_info.max` as "the maximum representable positive finite float" and points to `math.ulp(0.0)` for "the smallest positive denormalized representable float". Used in snippet 073-12.
3. Python Software Foundation, "`fractions` — Rational numbers", Python 3.13 documentation, <https://docs.python.org/3.13/library/fractions.html>, accessed 2026-12-08. States that a `Fraction` built from a `float` has "exactly the same value" and that `Fraction(1.1)` is therefore not `Fraction(11, 10)`. Used in "Step by step: a deliberate runnable numerical interface" (snippet 073-16).
4. NumPy Developers, "`numpy.errstate`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.errstate.html>, accessed 2026-12-08. "Context manager for floating-point error handling." Used in snippets 073-12, 073-17 and 073-22.
5. PyTorch Contributors, "`torch.nn.functional.log_softmax`", PyTorch 2.15 documentation, <https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.log_softmax.html>, accessed 2026-12-08. States: "While mathematically equivalent to log(softmax(x)), doing these two operations separately is slower and numerically unstable." Used in snippet 073-14 and in Mistake 3 of the centered-log-probabilities part.
6. PyTorch Contributors, "`CrossEntropyLoss`", PyTorch 2.15 documentation, <https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html>, accessed 2026-12-08. States that "the input is expected to contain the unnormalized logits for each class", that the target contains either class indices or "probabilities for each class", and that the class-index case "is equivalent to applying LogSoftmax on an input, followed by NLLLoss". Used in snippets 073-14 and 073-26. The page does not say whether probability targets are checked for a unit sum; the lesson's statement that they are not rests on the run in snippet 073-26, with PyTorch 2.15.0 installed here.
7. PyTorch Contributors, "`torch.Tensor.masked_fill_`" and "Type Info: `torch.finfo`", PyTorch 2.15 documentation, <https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.masked_fill_.html> and <https://docs.pytorch.org/docs/2.15/type_info.html>, accessed 2026-12-08. "Fills elements of self tensor with value where mask is True"; `finfo.min` is "the smallest representable number (typically -max)". Used in snippet 073-15.
8. A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser and I. Polosukhin, "Attention Is All You Need", arXiv:1706.03762, <https://arxiv.org/html/1706.03762v7>, accessed 2026-12-08. Section 3.2.3: "masking out (setting to −∞) all values in the input of the softmax"; section 5.1: "a shared source-target vocabulary of about 37000 tokens"; section 5.4: "label smoothing of value ε_ls = 0.1"; section 3.2.1: "We suspect that for large values of d_k, the dot products grow large in magnitude". Used for masking, for Problem 6, for label smoothing and for the `1/√d_k` remark.
9. G. Hinton, O. Vinyals and J. Dean, "Distilling the Knowledge in a Neural Network", arXiv:1503.02531, 2015, <https://arxiv.org/abs/1503.02531> (PDF opened), accessed 2026-12-08. After its equation (1), the softmax with scores divided by `T`: "where T is a temperature that is normally set to 1. Using a higher value for T produces a softer probability distribution over classes." Used for the definition of temperature (first part, Idea 5) and in Problem 7.
10. P. Blanchard, D. J. Higham and N. J. Higham, "Accurate Computation of the Log-Sum-Exp and Softmax Functions", arXiv:1909.03469, 2019, <https://arxiv.org/abs/1909.03469>, accessed 2026-12-08 (abstract read). States that because of the exponentials "the evaluation is prone to overflow and underflow, especially in low precision arithmetic", that software uses "alternative formulas that avoid overflow" by "employing a shift", and that the analysis finds "the shifted formulas are of similar accuracy to the unshifted ones". Used as the reference for the shifted (centered) formulas of "Compute centered log probabilities directly".
11. Python Software Foundation, "Floating-Point Arithmetic: Issues and Limitations", Python 3.13 tutorial, <https://docs.python.org/3.13/tutorial/floatingpoint.html>, accessed 2026-12-08. "Starting with Python 3.1, Python (on most systems) is now able to choose the shortest of these and simply display `0.1`", where "these" are the decimal values that share one float approximation, and any of which "could be displayed while still preserving the invariant `eval(repr(x)) == x`". Used for why the smallest positive float64, `2⁻¹⁰⁷⁴ ≈ 4.94 × 10⁻³²⁴`, prints as `5e-324` (snippet 073-12).

12. NumPy Developers, "`numpy.finfo`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.finfo.html>, accessed 2026-12-08 in this repair job. The Notes say "subnormal numbers to fill the gap between 0 and `smallest_normal`" and "subnormal numbers may have significantly reduced precision". Used for the underflow definition and range figure; the NumPy underflow example was also run locally.
13. Ryan Tibshirani, lecture; Micol Marchetti-Bowick, scribe, "Lecture 6: Gradient Descent: Convergence Analysis", CMU 10-725, Fall 2013, <https://www.stat.cmu.edu/~ryantibs/convexopt-F13/scribes/lec6.pdf>, accessed 2026-12-08 in this repair job. Theorem 6.1 assumes "convex and differentiable" and a gradient "Lipschitz continuous with constant L"; equation (6.1) bounds the gap by the initial squared distance divided by `2tk`. Used for the convergence distinction in the Hessian part, which also derives the rate-1 case locally.

**Secondary sources to expand with**

- SciPy Developers, "`scipy.special.logsumexp`", SciPy 1.18 Manual, <https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.logsumexp.html>: the library function for `A(z)`, described there as `np.log(np.sum(np.exp(a)))` "calculated in a numerically more stable way". SciPy is not used in this lesson's snippets.
- The repository's own [Chapter 40](../../../tutorial/40_numerics_and_mixed_precision.md) of the main tutorial: the same failures in float32, float16 and lower-precision formats, measured on the DGX Spark.
- The repository's [Transformer line by line, part 2](../../../tutorial/00_transformer_line_by_line_2_attention_and_masks.md), sections L2.5 and L2.6: the mask and the softmax in the attention function, at the same pace as this layer.
- Lesson [072](072_finite_entropy_cross_entropy_and_kl_divergence.md) of this course: entropy, cross-entropy and KL divergence, the probability-side reading of the loss that this lesson treats from the score side.

**Unverified**

- I. Goodfellow, Y. Bengio and A. Courville, *Deep Learning* (MIT Press, 2016), section 4.1 "Overflow and Underflow", is the textbook treatment usually cited for stabilizing softmax. The page <https://www.deeplearningbook.org/contents/numerical.html> was requested on 2026-12-08, and the text of section 4.1 could not be read from the response, so nothing in this lesson rests on it.
- The published journal version of source 10 (IMA Journal of Numerical Analysis) was not opened; only the arXiv abstract page was read. The lesson cites the arXiv version.
- The fixed-target optimizer theorem does not establish the behavior of shared-parameter training. No trained-network trajectory was measured for this lesson.
