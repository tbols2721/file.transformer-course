# 055 Variance covariance and correlation

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each formula, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it.

Two small tables are used again and again in the added parts, so that every new formula is tried on numbers you already know.

- **Table A (one variable).** `X` takes the value 1 with probability 1/4, the value 2 with probability 1/2 and the value 4 with probability 1/4.
- **Table B (two variables).** `X` takes the values 0, 1, 2 and `Y` takes the values 1, 3. The six joint probabilities are `P(X=0,Y=1)=3/10`, `P(X=0,Y=3)=1/10`, `P(X=1,Y=1)=1/10`, `P(X=1,Y=3)=1/10`, `P(X=2,Y=1)=1/10`, `P(X=2,Y=3)=3/10`.

## Prerequisites

Complete lessons 051–054, including joint distributions, independence, expectation, and its product and linearity rules. Use quadratic forms and positive-semidefinite matrices from linear algebra 028. Python examples use Fraction, lists, comprehensions, and sum. The arguments concern finite or countably valued random variables; finite second moments are stated when the support is infinite.

## Learning goals

Derive variance and covariance identities rather than memorize denominator rules. Prove the covariance Cauchy–Schwarz bound and identify when correlation is undefined. Explain why uncorrelated variables may still be dependent. Prove that covariance matrices are positive semidefinite. Derive the variance of an independent sample mean and the m−1 sample-variance correction, while distinguishing model expectations from summaries of one realized dataset.

## Variance measures squared deviations from a model mean

Let X have a **finite second moment**, E[X²]<∞. This ensures a finite mean μ=E[X], since |x|≤1+x² gives E[|X|]≤1+E[X²]. Define its **variance** and **standard deviation** by

```text
Var(X) = E[(X−μ)²],
σ_X = sqrt(Var(X)).
```

Every squared deviation is nonnegative, so variance is nonnegative. If X is measured in seconds, variance is in square seconds and standard deviation in seconds. Standard deviation is a spread measure with the original units; it is not an average signed deviation, which would be E[X−μ]=0.

Expanding the square and using linearity gives

`Var(X)=E[X²]−2μE[X]+μ²=E[X²]−μ²`.

This is a mathematical identity under finite moments. The centered-square definition makes nonnegativity evident. In floating-point arithmetic, subtracting two large nearby quantities in the alternative expression can lose accuracy or produce a small negative computed result. Such a result is not a negative mathematical variance. Our exact Fraction example avoids that numerical issue without solving general numerical stability.

For X taking zero and two with equal probabilities, μ=1 and Var(X)=1. For any constant a,

`E[(X−a)²]=Var(X)+(μ−a)²`.

To prove it, write X−a=(X−μ)+(μ−a), expand, and use E[X−μ]=0 to remove the cross term. Thus μ uniquely minimizes expected squared error among constant real predictions. This is a claim about a known model objective, not a method for discovering an unknown population mean from one observation.

### Step by step: variance from a table, by both formulas

This part takes the section above one idea at a time: what a deviation is, why it is squared, how to compute a variance from a probability table by the definition, how to compute it again by the shortcut formula, what the standard deviation adds, why the shortcut can fail in floating-point arithmetic, and why the mean is the best constant guess under squared error.

#### Idea 1: deviation, squared deviation, variance

A **deviation** is the signed distance of one value from the mean: `x − μ`. It is negative when the value is below the mean and positive when it is above. A **squared deviation** is `(x − μ)²`. It is never negative. The **variance** is the expectation of the squared deviation: each squared deviation is multiplied by the probability of its value, and the products are added. The word **moment** in the original text names an expectation of a power: `E[X]` is the first moment and `E[X²]` is the second moment.

**Say it aloud.** Read `Var(X) = E[(X−μ)²]` symbol by symbol as "var of X equals E of, open square bracket, open parenthesis, X minus mu, close parenthesis, squared, close square bracket". Say both pairs of brackets: the square sits inside the expectation, so each deviation is squared first and the squares are averaged afterwards. If the listener hears only one pair, "E of X minus mu, squared" can be heard as `(E[X − μ])²`, which is `0² = 0` for every X. Read it by meaning as "the variance of X is the expected squared deviation of X from its mean". Read `μ` as "mu"; it is the Greek letter used for a mean. Read `σ_X = sqrt(Var(X))` as "sigma sub X equals the square root of the variance of X", and by meaning as "the standard deviation of X is the square root of its variance". Do not say "the variance is the average distance from the mean": the variance averages squared distances, and its unit is the square of the unit of X. Do not say "the variance of the data" when a probability table is meant: this section's variance belongs to a model (a table of values and probabilities), not to a list of observed numbers. Lists of observed numbers come later in this lesson.

**How to think about it.** Ask these questions in order.

1. *What kind of object is this?* `X` is a random variable (lesson 053): a rule that gives a number for each outcome. `μ = E[X]` is one fixed number. `Var(X)` is one fixed number. Neither `μ` nor `Var(X)` is random.
2. *What are the inputs?* The table of values and probabilities. Nothing else. Two random variables with the same table have the same variance.
3. *What is the unit?* If X is in seconds, `x − μ` is in seconds, `(x − μ)²` is in square seconds, and probabilities have no unit. So `Var(X)` is in square seconds and `σ_X` is in seconds.
4. *Why square?* The plain deviations always average to zero, because the values below the mean cancel the values above it: `E[X − μ] = E[X] − μ = μ − μ = 0`. Squaring removes the sign, so nothing cancels.
5. *What is the smallest example?* A constant. If X is always 5, every deviation is 0 and the variance is 0.
6. *What would break it?* An infinite second moment. On a finite table every sum is finite, so nothing breaks. The hypothesis `E[X²] < ∞` matters only when the table has infinitely many rows.
7. *What is it not saying?* It does not say how far a typical value is from the mean in the original unit; the standard deviation is the quantity in the original unit. It does not say anything about the shape of the table beyond one number.

**By hand, every step.** Compute `μ`, `Var(X)` and `σ_X` for Table A: `P(X=1)=1/4`, `P(X=2)=1/2`, `P(X=4)=1/4`.

1. Check that the probabilities add to one: `1/4 + 1/2 + 1/4 = 1/4 + 2/4 + 1/4 = 4/4 = 1`. (Common denominator 4.)
2. Multiply each value by its probability: `1 × 1/4 = 1/4`, `2 × 1/2 = 1`, `4 × 1/4 = 1`. (Definition of expectation, lesson 054.)
3. Add the products: `μ = 1/4 + 1 + 1 = 9/4`. (As a decimal, 2.25.)
4. Subtract the mean from each value, using quarters: `1 − 9/4 = 4/4 − 9/4 = −5/4`; `2 − 9/4 = 8/4 − 9/4 = −1/4`; `4 − 9/4 = 16/4 − 9/4 = 7/4`. (These are the three deviations.)
5. Check the deviations: their probability-weighted sum must be zero. `(−5/4)(1/4) + (−1/4)(1/2) + (7/4)(1/4) = −5/16 − 2/16 + 7/16 = 0`. (Fact from question 4 above.)
6. Square each deviation: `(−5/4)² = 25/16`; `(−1/4)² = 1/16`; `(7/4)² = 49/16`. (A negative number squared is positive.)
7. Multiply each squared deviation by its probability: `25/16 × 1/4 = 25/64`; `1/16 × 1/2 = 1/32 = 2/64`; `49/16 × 1/4 = 49/64`. (Definition of expectation applied to the new variable `(X−μ)²`.)
8. Add: `25/64 + 2/64 + 49/64 = 76/64`. Divide numerator and denominator by 4: `Var(X) = 19/16`. (As a decimal, 1.1875.)
9. Take the square root: `σ_X = sqrt(19/16) = sqrt(19)/4`. Since `4² = 16 < 19 < 25 = 5²`, `sqrt(19)` is between 4 and 5, so `σ_X` is between 1 and 1.25. A calculator gives about 1.0897.

Check by a different route: Idea 2 below computes the same variance from `E[X²]` and gets `19/16` again.

The same calculation as a table. Each row is one possible value; the last column is what that row adds to the variance.

| value `x` | probability `p` | `x·p` | deviation `x − μ` | squared deviation | `p ×` squared deviation |
|---|---|---|---|---|---|
| 1 | 1/4 | 1/4 | −5/4 | 25/16 | 25/64 |
| 2 | 1/2 | 1 | −1/4 | 1/16 | 2/64 |
| 4 | 1/4 | 1 | 7/4 | 49/16 | 49/64 |
| sum | 1 | μ = 9/4 | | | Var = 76/64 = 19/16 |

**Picture.** Look first at the left panel. The three blue sticks are the probability table: a stick at each value, as tall as its probability. The dashed line is the mean, 9/4. Each arrow under the axis starts at the mean and ends at a value; its length is the deviation, and the label gives its signed size. Then look at the right panel. Each coloured, hatched piece is one row's contribution `p × (x − μ)²`, and the pieces are laid end to end. Their total length is the variance, 19/16. Conclude two things. The value 4 is the farthest from the mean, and it supplies 49 of the 76 sixty-fourths, about 64 percent of the variance, with only a quarter of the probability: squaring makes far values count heavily. The value 2 is the most probable and supplies almost nothing, because it sits close to the mean.

![Left: sticks for the probabilities of the values 1, 2 and 4 with the mean 9/4 marked and an arrow from the mean to each value. Right: a bar cut into three pieces of lengths 25/64, 1/32 and 49/64 that add to the variance 19/16](../../figures/055_variance_squares.png)

**In Python, line by line.** This snippet is plain Python with `fractions.Fraction`, so every number is exact. It prints the table above one row at a time.

<!-- run:055-01 -->
```python
from fractions import Fraction as F

values = [F(1), F(2), F(4)]
probs = [F(1, 4), F(1, 2), F(1, 4)]

print("probabilities add to", sum(probs))

mean = F(0)
for x, p in zip(values, probs):
    mean = mean + x * p
    print(f"value {x}: x*p = {x * p}, running mean = {mean}")

variance = F(0)
for x, p in zip(values, probs):
    deviation = x - mean
    squared = deviation ** 2
    term = p * squared
    variance = variance + term
    print(f"value {x}: deviation {deviation}, squared {squared}, p*squared {term}, running sum {variance}")

print("mean", mean)
print("variance", variance)
print("standard deviation", float(variance) ** 0.5)
print("weighted sum of deviations", sum(p * (x - mean) for x, p in zip(values, probs)))
```
<!-- out:055-01 -->
```text
probabilities add to 1
value 1: x*p = 1/4, running mean = 1/4
value 2: x*p = 1, running mean = 5/4
value 4: x*p = 1, running mean = 9/4
value 1: deviation -5/4, squared 25/16, p*squared 25/64, running sum 25/64
value 2: deviation -1/4, squared 1/16, p*squared 1/32, running sum 27/64
value 4: deviation 7/4, squared 49/16, p*squared 49/64, running sum 19/16
mean 9/4
variance 19/16
standard deviation 1.0897247358851685
weighted sum of deviations 0
```

Line by line:

- `from fractions import Fraction as F` makes the exact-fraction type available under the short name `F`. Say: "from fractions import Fraction as F".
- `values = [F(1), F(2), F(4)]` builds a list of the three values. `probs = [...]` builds the list of their probabilities in the same order. Position 0 of one list belongs with position 0 of the other.
- `sum(probs)` adds the probabilities. It prints `1`; a table whose probabilities do not add to one is not a probability table, and every later number would be meaningless.
- `mean = F(0)` starts a running total at exact zero. Say: "mean gets zero".
- `for x, p in zip(values, probs):` walks through the two lists together. `zip` pairs position 0 with position 0, position 1 with position 1 and so on. On the first pass `x` is 1 and `p` is 1/4. Say: "for x and p in the pairs of values and probs".
- `mean = mean + x * p` adds this row's product to the running total. After the three passes `mean` holds `9/4`.
- `deviation = x - mean` is the signed distance from the mean; `squared = deviation ** 2` squares it (`**` is the power operator); `term = p * squared` weights it by the probability; `variance = variance + term` adds it to the running total. After the three passes `variance` holds `19/16`.
- `float(variance) ** 0.5` converts the exact fraction to a float and raises it to the power one half, which is the square root. The result `1.0897...` is an approximation: `sqrt(19)` is not a fraction.
- The last line recomputes the weighted sum of the plain deviations with a **generator expression** inside `sum`: `p * (x - mean)` is produced for each pair and the results are added. It prints `0`, which is step 5 of the hand calculation.

Notice that Python prints `1/32` for the middle term, where the hand table wrote `2/64`. `Fraction` always reduces to lowest terms; the two are the same number.

#### Idea 2: the shortcut formula `Var(X) = E[X²] − μ²`

**Say it aloud.** Read `Var(X) = E[X²] − μ²` as "var of X equals E of X squared, minus mu squared". By meaning: "the variance is the mean of the square minus the square of the mean". Say the two halves slowly, because the common error is to swap them or to merge them. `E[X²]` squares each value first and averages afterwards. `μ² = (E[X])²` averages first and squares afterwards. They are different numbers whenever X is not constant, and their difference is exactly the variance.

**How to think about it.** This is an **identity**: a statement that two expressions are equal for every random variable with a finite second moment. It is not a second definition and not an approximation. Ask "which rule justifies each step of the derivation?" The answer is: algebra for the expansion, then linearity of expectation (lesson 054), then the fact that the expectation of a constant is that constant. Nothing about independence is used, because only one variable is present.

**By hand, every step.** First the derivation in symbols. To show: `E[(X−μ)²] = E[X²] − μ²`. Allowed: `E[X²]` is finite, `μ = E[X]` is a fixed number, and expectation is linear.

1. `(X−μ)² = X² − 2μX + μ²`. (Expand the square: `(a−b)² = a² − 2ab + b²`, with `a = X` and `b = μ`. This holds at every outcome.)
2. `E[(X−μ)²] = E[X² − 2μX + μ²]`. (Equal random variables have equal expectations.)
3. `= E[X²] + E[−2μX] + E[μ²]`. (Linearity: the expectation of a sum is the sum of the expectations.)
4. `= E[X²] − 2μ E[X] + E[μ²]`. (Linearity: the constant factor `−2μ` moves outside. `μ` is a constant because it is a fixed number, not a random quantity.)
5. `= E[X²] − 2μ E[X] + μ²`. (The expectation of the constant `μ²` is `μ²`.)
6. `= E[X²] − 2μ·μ + μ²`. (Replace `E[X]` by its name `μ`.)
7. `= E[X²] − 2μ² + μ²`. (`μ·μ = μ²`.)
8. `= E[X²] − μ²`. (Collect: `−2μ² + μ² = −μ²`.)

Now the numbers for Table A.

1. Square each value: `1² = 1`, `2² = 4`, `4² = 16`.
2. Multiply each square by its probability: `1 × 1/4 = 1/4`; `4 × 1/2 = 2`; `16 × 1/4 = 4`.
3. Add: `E[X²] = 1/4 + 2 + 4 = 25/4`.
4. Square the mean: `μ² = (9/4)² = 81/16`.
5. Subtract with the common denominator 16: `25/4 = 100/16`, so `E[X²] − μ² = 100/16 − 81/16 = 19/16`.

Check: this equals the value from the definition in Idea 1. The two routes agree.

A consequence worth saying aloud: because a variance is never negative, `E[X²] ≥ (E[X])²` always. Here `25/4 = 6.25` and `81/16 = 5.0625`.

**In Python, line by line.**

<!-- run:055-02 -->
```python
from fractions import Fraction as F

values = [F(1), F(2), F(4)]
probs = [F(1, 4), F(1, 2), F(1, 4)]

mean = sum(x * p for x, p in zip(values, probs))
second_moment = sum(x**2 * p for x, p in zip(values, probs))
by_definition = sum((x - mean)**2 * p for x, p in zip(values, probs))
by_shortcut = second_moment - mean**2

print("E[X]        ", mean)
print("E[X^2]      ", second_moment)
print("(E[X])^2    ", mean**2)
print("definition  ", by_definition)
print("shortcut    ", by_shortcut)
print("same number?", by_definition == by_shortcut)
```
<!-- out:055-02 -->
```text
E[X]         9/4
E[X^2]       25/4
(E[X])^2     81/16
definition   19/16
shortcut     19/16
same number? True
```

Line by line:

- `mean = sum(x * p for x, p in zip(values, probs))` is the whole expectation in one line: for each pair, produce `x * p`; add them. `mean` holds `9/4`. Say: "mean gets the sum of x times p over the pairs".
- `second_moment = sum(x**2 * p ...)` squares each value before weighting. `**` binds tighter than `*`, so `x**2 * p` means `(x**2) * p`. It holds `25/4`.
- `by_definition` uses centred squares; `by_shortcut` subtracts `mean**2` from the second moment. Both hold `19/16`.
- `by_definition == by_shortcut` is a comparison, and with exact fractions it is a real test of equality. It prints `True`.

**Common mistake.** Using the shortcut in floating-point arithmetic when the values are large and close together. Take three equally likely values `100000000`, `100000001` and `100000002`. Their mean is `100000001`, the deviations are −1, 0, 1, and the variance is `(1 + 0 + 1)/3 = 2/3`. The snippet computes it four ways.

<!-- run:055-03 -->
```python
from fractions import Fraction as F
import numpy as np

values = [100000000.0, 100000001.0, 100000002.0]
n = len(values)
mean = sum(values) / n

shortcut = sum(v * v for v in values) / n - mean * mean
centred = sum((v - mean) ** 2 for v in values) / n
exact = sum(F(v) ** 2 for v in values) / n - (sum(F(v) for v in values) / n) ** 2

print("float64 shortcut:", shortcut)
print("float64 centred: ", centred)
print("exact shortcut:  ", exact)

small = np.array([10000.1, 10000.2, 10000.3], dtype=np.float32)
print("float32 shortcut:", (small * small).mean() - small.mean() ** 2)
print("float32 centred: ", ((small - small.mean()) ** 2).mean())
```
<!-- out:055-03 -->
```text
float64 shortcut: 2.0
float64 centred:  0.6666666666666666
exact shortcut:   2/3
float32 shortcut: -8.0
float32 centred:  0.006679853
```

The float64 shortcut prints `2.0` where the true value is `0.666...`: three times too large. The reason is that `v * v` is about `10^16`, and a 64-bit float holds about 16 significant decimal digits, so the digits that carry the variance are rounded away before the subtraction happens. The centred form subtracts first, while the numbers are still small enough to be exact, and prints the right answer. The last two lines repeat the experiment with 32-bit floats, the type most neural-network code uses: the shortcut prints a negative number, which no variance can be, and the centred form prints a value near the true `0.00667`. That value belongs to the intended decimal inputs of `small`, before float32 storage, not to the first list: the mean of `10000.1`, `10000.2`, `10000.3` is `10000.2`, the deviations are `−0.1`, `0`, `0.1`, the squared deviations are `0.01`, `0`, `0.01`, and the variance is `(0.01 + 0 + 0.01)/3 = 0.02/3 = 1/150 ≈ 0.006667` (four significant digits kept). The printed `0.006679853` first differs from `1/150 = 0.006666…` at the third significant digit: the sequences start `6, 6, 7` and `6, 6, 6`. There are three rounding steps to separate. First, float32 values near 10000 are spaced `2⁻¹⁰ ≈ 0.001` apart (one significant digit kept), so the array stores `10000.099609375`, `10000.2001953125` and `10000.2998046875`. Their exact variance is `31519/4718592 ≈ 0.00667974684` (nine significant digits kept). Second, `small.mean()` exceeds their exact mean by `1/3072`. The squared-error identity in Idea 3 below shows that centring on this rounded mean adds `(1/3072)²`, giving `21013/3145728 ≈ 0.00667985280` (nine significant digits kept). Third, rounding that average to float32 gives the displayed `0.006679853`. The centred form is much closer than the shortcut, but it is still rounded. How to notice: a variance that is negative, exactly zero, or a suspiciously round number when the data are large. The repair: subtract the mean first, then square (the definition), or use a library routine that does so. `F(v)` in the snippet converts a float to the exact fraction it stores, which is why the "exact shortcut" line is right: the identity is true; only the rounding breaks it.

`import numpy as np` loads NumPy, the array library, under the name `np`. `np.array([...], dtype=np.float32)` builds an array of 32-bit floats; `small * small` multiplies element by element; `.mean()` averages the elements.

**In Python, line by line.** This exact-fraction check separates stored inputs from the rounded mean.

<!-- run:055-21 -->
```python
from fractions import Fraction as F
import numpy as np

small = np.array([10000.1, 10000.2, 10000.3], dtype=np.float32)
stored = [F(float(x)) for x in small]
exact_mean = sum(stored) / len(stored)
rounded_mean = F(float(small.mean()))
exact_variance = sum((x - exact_mean)**2 for x in stored) / len(stored)
rounded_centre = sum((x - rounded_mean)**2 for x in stored) / len(stored)
print("stored fractions:", [str(x) for x in stored])
print("exact mean:", exact_mean)
print("rounded mean:", rounded_mean, "  error:", rounded_mean - exact_mean)
print("exact variance:", exact_variance, "  decimal:", float(exact_variance))
print("about rounded mean:", rounded_centre, "  decimal:", float(rounded_centre))
print("extra equals squared mean error:", rounded_centre - exact_variance == (rounded_mean - exact_mean)**2)
print("float32 centred:", ((small - small.mean())**2).mean())
```
<!-- out:055-21 -->
```text
stored fractions: ['5120051/512', '10240205/1024', '10240307/1024']
exact mean: 15360307/1536
rounded mean: 10240205/1024   error: 1/3072
exact variance: 31519/4718592   decimal: 0.0066797468397352434
about rounded mean: 21013/3145728   decimal: 0.006679852803548177
extra equals squared mean error: True
float32 centred: 0.006679853
```

`float(x)` preserves each float32 value exactly in a Python float; `F(...)` then records that value as a fraction. `exact_mean` averages those fractions without rounding. `rounded_mean` records the value returned by `small.mean()`. The next two sums use the two different centres. Their difference equals the squared error of the rounded mean. Only the final line repeats the float32 computation. [NumPy’s mean documentation](https://numpy.org/doc/stable/reference/generated/numpy.mean.html) states: "for floating-point input, the mean is computed using the same precision the input has" (opened 2026-12-08).

#### Idea 3: the mean is the best constant guess under squared error

**Say it aloud.** Read `E[(X−a)²] = Var(X) + (μ−a)²` as "E of, open square bracket, open parenthesis, X minus a, close parenthesis, squared, close square bracket, equals var of X plus, open parenthesis, mu minus a, close parenthesis, squared". As in Idea 1, the square on the left is inside the expectation. By meaning: "the expected squared error of guessing the constant a equals the variance plus the squared distance from a to the mean".

**How to think about it.** `a` is any fixed number: a guess that does not look at the outcome. The left side is the average penalty for that guess when the penalty is the squared error. The right side splits the penalty into a part you cannot remove (the variance, which does not contain `a`) and a part you can (the squared offset `(μ−a)²`, which is zero exactly when `a = μ`). So the minimum over all constant guesses is `Var(X)`, reached only at `a = μ`. What is fixed: the table. What varies: the guess `a`.

**By hand, every step.** To show: `E[(X−a)²] = Var(X) + (μ−a)²`.

1. `X − a = (X − μ) + (μ − a)`. (Add and subtract `μ`: `−μ + μ = 0`.)
2. `(X − a)² = (X − μ)² + 2(X − μ)(μ − a) + (μ − a)²`. (Expand `(u + c)² = u² + 2uc + c²` with `u = X − μ` and `c = μ − a`.)
3. `E[(X − a)²] = E[(X − μ)²] + 2(μ − a) E[X − μ] + (μ − a)²`. (Linearity. `2(μ − a)` is a constant and moves outside; `(μ − a)²` is a constant and is its own expectation.)
4. `E[X − μ] = E[X] − μ = 0`. (Linearity, then the definition of `μ`. This is where the choice of `μ` as the centre is used.)
5. `E[(X − a)²] = Var(X) + 0 + (μ − a)²`. (Definition of variance for the first term; step 4 for the middle term.)

Numbers for Table A with the guess `a = 2`:

1. Right side: `Var(X) + (μ − a)² = 19/16 + (9/4 − 2)² = 19/16 + (1/4)² = 19/16 + 1/16 = 20/16 = 5/4`.
2. Left side, directly: the errors are `1 − 2 = −1`, `2 − 2 = 0`, `4 − 2 = 2`; their squares are 1, 0, 4; weighted: `1 × 1/4 + 0 × 1/2 + 4 × 1/4 = 1/4 + 0 + 1 = 5/4`.

The two sides agree. With the guess `a = 3`: right side `19/16 + (9/4 − 3)² = 19/16 + 9/16 = 28/16 = 7/4`; left side `4 × 1/4 + 1 × 1/2 + 1 × 1/4 = 1 + 1/2 + 1/4 = 7/4`.

**In Python, line by line.**

<!-- run:055-04 -->
```python
from fractions import Fraction as F

values = [F(1), F(2), F(4)]
probs = [F(1, 4), F(1, 2), F(1, 4)]
mean = sum(x * p for x, p in zip(values, probs))
variance = sum((x - mean)**2 * p for x, p in zip(values, probs))

for a in [F(1), F(2), mean, F(5, 2), F(3), F(4)]:
    direct = sum((x - a)**2 * p for x, p in zip(values, probs))
    split = variance + (mean - a)**2
    print(f"guess a = {str(a):>3}: E[(X-a)^2] = {str(direct):>5}   Var + (mean-a)^2 = {str(split):>5}   extra = {(mean - a)**2}")
```
<!-- out:055-04 -->
```text
guess a =   1: E[(X-a)^2] =  11/4   Var + (mean-a)^2 =  11/4   extra = 25/16
guess a =   2: E[(X-a)^2] =   5/4   Var + (mean-a)^2 =   5/4   extra = 1/16
guess a = 9/4: E[(X-a)^2] = 19/16   Var + (mean-a)^2 = 19/16   extra = 0
guess a = 5/2: E[(X-a)^2] =   5/4   Var + (mean-a)^2 =   5/4   extra = 1/16
guess a =   3: E[(X-a)^2] =   7/4   Var + (mean-a)^2 =   7/4   extra = 9/16
guess a =   4: E[(X-a)^2] =  17/4   Var + (mean-a)^2 =  17/4   extra = 49/16
```

Line by line:

- The `for a in [...]` loop tries six guesses; the third is the mean itself.
- `direct` computes the expected squared error from the table. `split` computes variance plus squared offset. The two printed columns agree on every row.
- `str(a)` turns a fraction into text, and `:>3` inside the f-string pads the text on the left to a width of three so that the columns line up.
- Read the last column: the extra penalty is zero only on the row where the guess is `9/4`.

**Why a researcher cares.** Three places.

- *Mean squared error.* A model trained with squared error and given no input can do no better than predict the mean of the targets, and its best possible loss is then the variance of the targets. This gives a baseline for regression. For an input-dependent model, matching that loss means it has not improved on the constant baseline under squared error. It does not mean the prediction contains no information about the target. For example, let the input and target both be a fair sign X. The predictors 0 and 2X both have loss `E[X²] = 1`, but the second determines X exactly by division by 2.
- *The attention derivation.* The main tutorial's proof that the attention scores need the divisor `sqrt(d_k)` starts with exactly the shortcut formula. Open [Transformer line by line, part 2, section L2.4.5](../../../tutorial/00_transformer_line_by_line_2_attention_and_masks.md): its paragraph "A formula for the variance" derives `Var(X) = E[X²] − (E[X])²` with the same expansion as Idea 2 here, and then uses "when the mean is zero, the variance is `E[X²]`".
- *Numerical safety.* Normalisation layers compute a variance of activations on every forward pass, often in 16-bit or 32-bit floats. Subtracting the mean before squaring avoids the large-number subtraction illustrated in snippet 055-03. Adding a small positive epsilon before the square root serves a different purpose: it keeps the denominator positive at zero variance and limits amplification when the variance is small. Epsilon does not undo cancellation: adding `0.00001` to the incorrect variance `−8` still gives `−7.99999`, whose real square root is undefined. In this repository's hand-written layer normalisation, [code/transformer_lbl/part10.py](../../../code/transformer_lbl/part10.py) line 114 computes `std = math.sqrt(var + eps)`.

## Scaling and zero variance have precise meanings

For constants a,b, the mean of aX+b is aμ+b. Subtracting it leaves a(X−μ), so

`Var(aX+b)=a²Var(X)`, `σ_(aX+b)=|a|σ_X`.

Adding an offset changes the mean but not the spread. Changing units multiplies standard deviation by the conversion magnitude and variance by its square. For example, converting seconds to milliseconds multiplies variance by 10⁶, not 1000.

Variance is zero exactly when X=μ almost surely. On a countable model, the sum of nonnegative terms `(x−μ)²p_X(x)` can be zero only if each positive-probability value has zero squared deviation. The converse is immediate. “Almost surely” allows different listed values on a zero-probability event. It need not mean the random-variable function is literally constant at every point of Ω.

### Step by step: scaling, shifting and zero variance

This part slows down three facts: adding a constant leaves the variance alone, multiplying by a constant multiplies the variance by the square of that constant, and a variance of zero means "constant, except possibly on outcomes of probability zero".

#### Idea 1: `Var(aX + b) = a² Var(X)`

**Say it aloud.** Read `Var(aX+b) = a²Var(X)` as "var of a X plus b equals a squared times var of X". By meaning: "shifting does nothing to the spread; rescaling by a multiplies the variance by a squared". Read `σ_(aX+b) = |a|σ_X` as "sigma of a X plus b equals the absolute value of a, times sigma of X". The absolute value is there because a standard deviation is never negative, and `a` may be. Do not say "the variance scales by a": that is the standard deviation's rule (with `|a|`), not the variance's.

**How to think about it.** Ask these questions in order.

1. *What kind of object is `aX + b`?* A new random variable: at each outcome, take the value of X, multiply by the fixed number `a`, add the fixed number `b`. Its table has the same probabilities and transformed values.
2. *What does the shift `b` do to the picture?* It slides every stick, and the mean, by the same amount. Every arrow from the mean to a value keeps its length. So no deviation changes.
3. *What does the scale `a` do?* It stretches every arrow by the factor `a` (and flips it when `a` is negative). Each squared deviation is multiplied by `a²`.
4. *What is the unit check?* If X is in seconds and Y is the same duration in milliseconds, `Y = 1000 X`. Variance is in squared units, and one square second is `1000 × 1000 = 1,000,000` square milliseconds. So the variance must be multiplied by `10⁶`. The rule agrees with the units.
5. *What is it not saying?* It says nothing about nonlinear changes. `Var(X²)` is not `Var(X)²`, and `Var(1/X)` has no rule of this kind.

**By hand, every step.** To show: `Var(aX + b) = a² Var(X)`. Allowed: linearity of expectation; `a` and `b` are constants.

1. `E[aX + b] = aE[X] + b = aμ + b`. (Linearity; the expectation of the constant `b` is `b`.)
2. `(aX + b) − (aμ + b) = aX + b − aμ − b`. (Remove the brackets; the minus sign reaches both terms.)
3. `= aX − aμ`. (`b − b = 0`. This is where the shift disappears.)
4. `= a(X − μ)`. (Factor out `a`: distributive law read from right to left.)
5. `[a(X − μ)]² = a²(X − μ)²`. (A product squared is the product of the squares.)
6. `Var(aX + b) = E[a²(X − μ)²]`. (Definition of variance applied to `aX + b`, with steps 2 to 5.)
7. `= a² E[(X − μ)²]`. (Linearity: the constant `a²` moves outside.)
8. `= a² Var(X)`. (Definition of `Var(X)`.)
9. `σ_(aX+b) = sqrt(a² Var(X)) = sqrt(a²) sqrt(Var(X)) = |a| σ_X`. (`sqrt(a²) = |a|`, not `a`: for `a = −3`, `sqrt(9) = 3`.)

Numbers. Take Table A and `Y = 3X − 4`, so `a = 3` and `b = −4`.

1. The values of Y: `3×1 − 4 = −1`; `3×2 − 4 = 2`; `3×4 − 4 = 8`. The probabilities stay `1/4, 1/2, 1/4`.
2. By the rule: `E[Y] = 3 × 9/4 − 4 = 27/4 − 16/4 = 11/4` and `Var(Y) = 3² × 19/16 = 171/16`.
3. Check from Y's own table. `E[Y] = (−1)(1/4) + 2(1/2) + 8(1/4) = −1/4 + 1 + 2 = 11/4`. `E[Y²] = 1(1/4) + 4(1/2) + 64(1/4) = 1/4 + 2 + 16 = 73/4`. `Var(Y) = 73/4 − (11/4)² = 292/16 − 121/16 = 171/16`.

The rule and the direct calculation agree.

**In Python, line by line.**

<!-- run:055-05 -->
```python
from fractions import Fraction as F


def mean_and_variance(values, probs):
    mean = sum(x * p for x, p in zip(values, probs))
    variance = sum((x - mean)**2 * p for x, p in zip(values, probs))
    return mean, variance


values = [F(1), F(2), F(4)]
probs = [F(1, 4), F(1, 2), F(1, 4)]
mean_x, var_x = mean_and_variance(values, probs)
print("X:         mean", mean_x, " variance", var_x)

for a, b in [(1, 10), (3, -4), (-3, 0), (1000, 0)]:
    new_values = [a * x + b for x in values]
    mean_y, var_y = mean_and_variance(new_values, probs)
    print(f"{a}X + {b}: values {[str(v) for v in new_values]}  mean {mean_y}  variance {var_y}  "
          f"a^2 Var(X) = {a**2 * var_x}  ratio {var_y / var_x}")
```
<!-- out:055-05 -->
```text
X:         mean 9/4  variance 19/16
1X + 10: values ['11', '12', '14']  mean 49/4  variance 19/16  a^2 Var(X) = 19/16  ratio 1
3X + -4: values ['-1', '2', '8']  mean 11/4  variance 171/16  a^2 Var(X) = 171/16  ratio 9
-3X + 0: values ['-3', '-6', '-12']  mean -27/4  variance 171/16  a^2 Var(X) = 171/16  ratio 9
1000X + 0: values ['1000', '2000', '4000']  mean 2250  variance 1187500  a^2 Var(X) = 1187500  ratio 1000000
```

Line by line:

- `def mean_and_variance(values, probs):` defines a function with two parameters. Its body computes the mean and the centred-square variance, and `return mean, variance` hands back both as a pair.
- `mean_x, var_x = mean_and_variance(values, probs)` calls the function and **unpacks** the pair into two names.
- `for a, b in [(1, 10), (3, -4), (-3, 0), (1000, 0)]:` tries four transformations: a pure shift, the example `3X − 4`, a negative scale, and a change of unit from seconds to milliseconds.
- `new_values = [a * x + b for x in values]` is a **list comprehension**: for each `x` in `values`, compute `a * x + b`, and collect the results in a new list. The probabilities are reused unchanged.
- The last printed column is `var_y / var_x`. Read it down: `1` for the shift, `9` for `a = 3`, `9` again for `a = −3`, and `1000000` for the unit change.

**Common mistake.** Three versions of one error, each with the number it produces for Table A.

- Writing `Var(3X) = 3 Var(X) = 57/16`. The correct value is `9 × 19/16 = 171/16`. The factor is squared because a variance is an average of squares.
- Writing `Var(−3X) = −3 Var(X)` or `−9 Var(X)`. A variance cannot be negative. The correct value is `(−3)² × 19/16 = 171/16`, the same as for `3X`: flipping the sign of every value mirrors the table and leaves the spread alone.
- Converting a variance from square seconds to square milliseconds by multiplying by 1000. The correct factor is `10⁶`, the last row of the output above. The standard deviation, which is in plain seconds, is the quantity that converts with 1000.

How to notice: check the unit of your answer. A variance must come out in the square of the variable's unit.

#### Idea 2: zero variance means constant almost surely

**Say it aloud.** Read "X = μ almost surely" as "X equals mu almost surely", and by meaning as "the outcomes where X differs from mu have total probability zero". Do not shorten it to "X is constant" unless the function really takes one value at every outcome.

**How to think about it.** A sum of terms that are each zero or positive can equal zero only when every term is zero. Each term here is `(x − μ)² × p(x)`. A term is zero when the squared deviation is zero or when the probability is zero. So every value with positive probability must equal `μ`; values with probability zero may be anything. The phrase "almost surely" records exactly that allowance.

**By hand, every step.** Take the two-outcome space `Ω = {a, b}` with `P(a) = 1`, `P(b) = 0`, and the random variable `X(a) = 3`, `X(b) = 99`.

1. `μ = 3 × 1 + 99 × 0 = 3`. (Definition of expectation; the second product is zero.)
2. Deviations: `3 − 3 = 0` at `a`; `99 − 3 = 96` at `b`.
3. Squared deviations: `0` and `96² = 9216`.
4. Weighted: `0 × 1 + 9216 × 0 = 0`. So `Var(X) = 0`.
5. Yet X is not literally constant: it takes two different listed values. The event `{X ≠ 3}` is `{b}`, and `P({b}) = 0`. So `X = 3` almost surely.

The converse, in one line: if every value with positive probability equals `μ`, every term `(x − μ)² p(x)` is zero, so the variance is zero.

**Why a researcher cares.** Dividing by a standard deviation is everywhere: standardising a feature, a correlation (later in this lesson), layer normalisation. Each of these divides by zero when the quantity being normalised is constant. A feature column that holds the same number in every row has variance zero, and "standardise every column" then produces `nan` (not a number) or `inf` for that column. The repairs are to drop constant columns or to add a small positive constant to the variance before the square root. The main tutorial's [Chapter 8, section 8.10](../../../tutorial/08_math_deep_dive.md) states for layer normalisation that positive-scale invariance "is exact only at ε=0 (with nonzero variance)": the nonzero-variance condition there is this section's boundary case.

## Covariance measures aligned centered changes

For X,Y with finite second moments, define

`Cov(X,Y)=E[(X−E[X])(Y−E[Y])]`.

The product is integrable: `2|UV|≤U²+V²` follows from `(|U|−|V|)²≥0`, and applies to their centered variables U,V. This justifies the signed expectation even on countable spaces. Covariance has the product of the two variables' units. Its sign compares centered movements: positive products come from deviations with matching signs, negative products from opposite signs.

Expanding the product gives `Cov(X,Y)=E[XY]−E[X]E[Y]`. Symmetry follows because XY=YX. A constant has zero covariance with every variable. Centering a linear combination is linear, so for constants a,b,c,d,

`Cov(aX+bY,cZ+dW)=ac Cov(X,Z)+ad Cov(X,W)+bc Cov(Y,Z)+bd Cov(Y,W)`

whenever the indicated second moments are finite. This is **bilinearity**: linearity in each argument separately. It is not a claim that covariance ignores dependence. Each individual covariance already encodes part of the joint law.

Also Cov(X,X)=Var(X). Applying bilinearity to X+Y in both positions yields

`Var(X+Y)=Var(X)+Var(Y)+2Cov(X,Y)`.

The coefficient two counts the X,Y and Y,X cross terms. More generally,

`Var(Σ_i a_i X_i)=Σ_i a_i²Var(X_i)+2Σ_(i<j) a_i a_j Cov(X_i,X_j)`.

These are finite sums, with no independence assumption. Variables with covariance zero are called **uncorrelated**. If X and Y are independent, the expectation product identity makes them uncorrelated. Removing a covariance term requires a reason; it is not part of the definition of a sum.

### Step by step: covariance from a joint table, and the variance of a sum

This part computes a covariance cell by cell from Table B, computes it again by the shortcut, shows what bilinearity allows, and then derives and checks the variance of a sum with the covariance term and without it.

#### Idea 1: covariance, cell by cell

A **joint table** (lesson 053) gives one probability for each pair of values `(x, y)`. A **centred** variable is the variable minus its mean: `X − E[X]`. The **covariance** is the expectation of the product of the two centred variables.

**Say it aloud.** Read `Cov(X,Y) = E[(X−E[X])(Y−E[Y])]` as "cov of X and Y equals E of, X minus E of X, times, Y minus E of Y". By meaning: "the covariance of X and Y is the expected product of their two deviations". Do not say "the covariance of X" (it needs two variables), and do not say "X and Y are correlated by 2/5" for a covariance of 2/5: covariance carries units (unit of X times unit of Y), and its size alone does not say whether the association is strong. Correlation, later in this lesson, is the unit-free version.

**How to think about it.** Ask these questions in order.

1. *What kind of object is it?* One fixed number, computed from the joint table. The two marginal tables are not enough: the same marginals can give different covariances (the snippet under Idea 3 shows it).
2. *What does one cell contribute?* Probability × (deviation of x) × (deviation of y). The product of two deviations is positive when both are above their means or both are below, and negative when one is above and the other below.
3. *What does the sign of the total mean?* Positive: the probability-weighted positive products outweigh the magnitudes of the probability-weighted negative products. Negative: the negative contributions outweigh the positive ones. Zero: those contributions balance exactly. Probability alone does not decide the sign; product magnitudes matter too. For example, give `(10,10)`, `(−10,−10)`, `(1,−1)`, `(−1,1)` probabilities `1/20`, `1/20`, `9/20`, `9/20`. Both means are zero. Opposite signs carry `18/20 = 90%` of the probability, yet the covariance is `100/20 + 100/20 − 9/20 − 9/20 = 91/10 > 0`. Zero does not mean "no relation" (see the section on zero correlation below).
4. *What is the smallest example?* `Cov(X, X)`: the product of deviations is the squared deviation, so `Cov(X, X) = Var(X)`.
5. *What would break it?* Nothing on a finite table. With infinitely many values, the centred product must be integrable: `E[|UV|] < ∞`. Finite second moments are sufficient, not necessary, for this. To complete the original text’s argument, divide `2|UV| ≤ U² + V²` by 2 and take expectations: `E[|UV|] ≤ (E[U²] + E[V²])/2 = (Var(X) + Var(Y))/2 < ∞`. The first inequality uses nonnegative weights; the equality uses the definitions of the centred variables. This guarantees absolute convergence of the covariance sum.

**By hand, every step.** Table B, written as a grid. Rows are values of X, columns are values of Y; the margins are the row and column sums.

| | `Y = 1` | `Y = 3` | row sum `P(X = x)` |
|---|---|---|---|
| `X = 0` | 3/10 | 1/10 | 4/10 |
| `X = 1` | 1/10 | 1/10 | 2/10 |
| `X = 2` | 1/10 | 3/10 | 4/10 |
| column sum `P(Y = y)` | 5/10 | 5/10 | 1 |

1. Marginal of X: add each row. `3/10 + 1/10 = 4/10`; `1/10 + 1/10 = 2/10`; `1/10 + 3/10 = 4/10`. (Lesson 053: a marginal probability is the sum of the joint probabilities over the other variable.)
2. Marginal of Y: add each column. `3/10 + 1/10 + 1/10 = 5/10` and `1/10 + 1/10 + 3/10 = 5/10`.
3. `E[X] = 0 × 4/10 + 1 × 2/10 + 2 × 4/10 = 0 + 2/10 + 8/10 = 1`.
4. `E[Y] = 1 × 5/10 + 3 × 5/10 = 5/10 + 15/10 = 2`.
5. Deviations of X: `0 − 1 = −1`, `1 − 1 = 0`, `2 − 1 = 1`. Deviations of Y: `1 − 2 = −1`, `3 − 2 = 1`.
6. For each of the six cells, multiply the two deviations, then multiply by the cell's probability:

| cell `(x, y)` | probability | `x − 1` | `y − 2` | product of deviations | probability × product |
|---|---|---|---|---|---|
| (0, 1) | 3/10 | −1 | −1 | 1 | 3/10 |
| (0, 3) | 1/10 | −1 | 1 | −1 | −1/10 |
| (1, 1) | 1/10 | 0 | −1 | 0 | 0 |
| (1, 3) | 1/10 | 0 | 1 | 0 | 0 |
| (2, 1) | 1/10 | 1 | −1 | −1 | −1/10 |
| (2, 3) | 3/10 | 1 | 1 | 1 | 3/10 |

7. Add the last column: `3/10 − 1/10 + 0 + 0 − 1/10 + 3/10 = 4/10 = 2/5`. So `Cov(X, Y) = 2/5`.

Check by a different route, the shortcut `Cov(X,Y) = E[XY] − E[X]E[Y]`:

1. `E[XY]`: multiply `x × y × probability` in each cell. `0×1×3/10 = 0`; `0×3×1/10 = 0`; `1×1×1/10 = 1/10`; `1×3×1/10 = 3/10`; `2×1×1/10 = 2/10`; `2×3×3/10 = 18/10`. Sum: `24/10 = 12/5`.
2. `E[X]E[Y] = 1 × 2 = 2 = 10/5`.
3. `12/5 − 10/5 = 2/5`. The two routes agree.

The shortcut's derivation, with each step named. Write `μ_X = E[X]` and `μ_Y = E[Y]`.

1. `(X − μ_X)(Y − μ_Y) = XY − μ_Y X − μ_X Y + μ_X μ_Y`. (Multiply out: each term of the first bracket times each term of the second.)
2. `E[...] = E[XY] − μ_Y E[X] − μ_X E[Y] + μ_X μ_Y`. (Linearity; the constants move outside.)
3. `= E[XY] − μ_Y μ_X − μ_X μ_Y + μ_X μ_Y`. (Replace `E[X]` and `E[Y]` by their names.)
4. `= E[XY] − μ_X μ_Y`. (Two of the three equal terms cancel: `−1 − 1 + 1 = −1`.)

**Picture.** Look first at the two dashed lines: the vertical one is `E[X] = 1` and the horizontal one is `E[Y] = 2`. They cut the plane into four quadrants. In the upper-right and lower-left quadrants both deviations have the same sign, so the product is positive (shaded with a plus pattern, marked "product +"). In the other two the product is negative (minus pattern, "product −"). Each cell of the table is a marker whose area is its probability: circles are cells with a positive product, squares are cells with a negative product, diamonds sit on a mean line and have product zero. Here all nonzero products have magnitude 1, so comparing marker areas is enough: the two circles hold probability `3/10` each and the two squares `1/10` each, giving covariance `2/5`. For another table, multiply each probability by its signed product before adding; marker areas alone may not decide the sign.

![A grid of six markers for the cells of the joint table, with dashed lines at the two means dividing the plane into quadrants labelled product plus and product minus; the two large circles lie in the plus quadrants and the two small squares in the minus quadrants](../../figures/055_joint_quadrants.png)

**Moving picture.** [Covariance from signed rectangles](../../viz/pages/055_covariance_and_correlation.html) Grow a signed rectangle from the mean point (1, 2) to each cell of Table B and weight its area by the cell probability. The average is 2/5; dividing by the standard deviations gives correlation 1/√5, while the lesson’s Y = X² example has zero correlation with dependence. Open the file in a browser (double-click it; it needs no server and no internet). It has 7 steps with a line to say aloud at each, a fixed-cloud correlation slider and a data choice, 2 questions to answer before you look, and a Python program that prints the same numbers. Compute the signed areas and probability-weighted contributions of (0, 1) and (0, 3) by hand first.

**In Python, line by line.** The joint table is stored in a **dictionary**: a collection of `key: value` pairs. Here each key is a pair `(x, y)` and each value is that cell's probability.

<!-- run:055-06 -->
```python
from fractions import Fraction as F

joint = {(0, 1): F(3, 10), (0, 3): F(1, 10),
         (1, 1): F(1, 10), (1, 3): F(1, 10),
         (2, 1): F(1, 10), (2, 3): F(3, 10)}

print("total probability", sum(joint.values()))

p_x = {}
p_y = {}
for (x, y), p in joint.items():
    p_x[x] = p_x.get(x, 0) + p
    p_y[y] = p_y.get(y, 0) + p
print("marginal of X", {x: str(p) for x, p in p_x.items()})
print("marginal of Y", {y: str(p) for y, p in p_y.items()})

mean_x = sum(x * p for x, p in p_x.items())
mean_y = sum(y * p for y, p in p_y.items())
print("E[X] =", mean_x, "  E[Y] =", mean_y)

covariance = F(0)
for (x, y), p in joint.items():
    product = (x - mean_x) * (y - mean_y)
    covariance = covariance + p * product
    print(f"cell {(x, y)}: p = {str(p):>4}, product of deviations = {str(product):>2}, p*product = {str(p * product):>5}")
print("Cov(X,Y) by definition:", covariance)

e_xy = sum(x * y * p for (x, y), p in joint.items())
print("E[XY] =", e_xy, "  shortcut E[XY] - E[X]E[Y] =", e_xy - mean_x * mean_y)
```
<!-- out:055-06 -->
```text
total probability 1
marginal of X {0: '2/5', 1: '1/5', 2: '2/5'}
marginal of Y {1: '1/2', 3: '1/2'}
E[X] = 1   E[Y] = 2
cell (0, 1): p = 3/10, product of deviations =  1, p*product =  3/10
cell (0, 3): p = 1/10, product of deviations = -1, p*product = -1/10
cell (1, 1): p = 1/10, product of deviations =  0, p*product =     0
cell (1, 3): p = 1/10, product of deviations =  0, p*product =     0
cell (2, 1): p = 1/10, product of deviations = -1, p*product = -1/10
cell (2, 3): p = 3/10, product of deviations =  1, p*product =  3/10
Cov(X,Y) by definition: 2/5
E[XY] = 12/5   shortcut E[XY] - E[X]E[Y] = 2/5
```

Line by line:

- `joint = {(0, 1): F(3, 10), ...}` builds the dictionary. `joint[(2, 3)]` would return `3/10`.
- `sum(joint.values())` adds the six probabilities; `.values()` gives the values without the keys.
- `p_x = {}` starts an empty dictionary for the marginal of X.
- `for (x, y), p in joint.items():` walks through the cells. `.items()` gives each key with its value, and `(x, y), p` unpacks the key into `x` and `y` and the value into `p`. Say: "for each cell x, y with probability p".
- `p_x[x] = p_x.get(x, 0) + p` adds this cell's probability to the running total for its row. `p_x.get(x, 0)` returns the total so far, or `0` when `x` has not been seen. This line is "add each row" from the hand calculation.
- The marginals print as `2/5, 1/5, 2/5` and `1/2, 1/2`: `Fraction` reduces `4/10` to `2/5` and `5/10` to `1/2`. They are the row and column sums of the hand table.
- `mean_x = sum(x * p for x, p in p_x.items())` is the expectation of X from its marginal.
- Inside the second loop, `product` is the product of the two deviations for one cell and `p * product` is the cell's contribution. `covariance` accumulates them.
- `e_xy = sum(x * y * p ...)` is `E[XY]`, taken over the joint table. The last line applies the shortcut.

#### Idea 2: bilinearity, tried on numbers

**Say it aloud.** Read `Cov(aX+bY, cZ+dW) = ac Cov(X,Z) + ad Cov(X,W) + bc Cov(Y,Z) + bd Cov(Y,W)` as "the covariance of a X plus b Y with c Z plus d W equals a c times the covariance of X and Z, plus a d times the covariance of X and W, plus b c times the covariance of Y and Z, plus b d times the covariance of Y and W". By meaning: "covariance multiplies out like a product of two brackets: every term on the left pairs with every term on the right, and constants come out as factors". **Bilinear** means linear in the first slot when the second is held fixed, and linear in the second slot when the first is held fixed.

**How to think about it.** Treat `Cov( , )` like multiplication of two brackets, with three reminders. First, added constants vanish: `Cov(X + 5, Y) = Cov(X, Y)`, because centring removes the 5. Second, `Cov(X, X)` is `Var(X)`, the analogue of a square. Third, the order of the two slots does not matter: `Cov(X, Y) = Cov(Y, X)`.

**By hand, every step.** Compute `Cov(2X + 1, 3Y)` for Table B from `Cov(X, Y) = 2/5`.

1. `Cov(2X + 1, 3Y) = Cov(2X, 3Y) + Cov(1, 3Y)`. (Linearity in the first slot.)
2. `Cov(1, 3Y) = 0`. (A constant has deviation zero at every outcome, so every product of deviations is zero.)
3. `Cov(2X, 3Y) = 2 × 3 × Cov(X, Y)`. (A constant factor comes out of each slot.)
4. `= 6 × 2/5 = 12/5`.

The snippet under Idea 3 confirms `12/5` from the transformed table.

#### Idea 3: the variance of a sum, with and without the covariance term

**Say it aloud.** Read `Var(X+Y) = Var(X) + Var(Y) + 2Cov(X,Y)` as "var of X plus Y equals var of X plus var of Y plus two times cov of X and Y". By meaning: "the spread of a sum is the two separate spreads plus twice the covariance". Do not say "variances add" without the condition. Say "variances add when the covariance is zero", or "variances of independent variables add".

**How to think about it.** This is `(u + v)² = u² + v² + 2uv` for centred variables, averaged. The cross term `2uv` averages to `2 Cov(X, Y)`. Ask every time a variance of a sum appears: "what are the covariances, and what reason do I have for the value I am using?" Independence is a reason for zero (lesson 054: independent variables satisfy `E[XY] = E[X]E[Y]`, so the shortcut gives covariance zero). "I forgot about it" is not a reason.

**By hand, every step.** Derivation. Write `U = X − E[X]` and `V = Y − E[Y]`.

1. `E[X + Y] = E[X] + E[Y]`. (Linearity; no independence needed.)
2. `(X + Y) − E[X + Y] = (X − E[X]) + (Y − E[Y]) = U + V`. (Regroup.)
3. `(U + V)² = U² + 2UV + V²`. (Expand the square.)
4. `Var(X + Y) = E[(U + V)²] = E[U²] + 2E[UV] + E[V²]`. (Definition of variance; linearity.)
5. `= Var(X) + 2Cov(X, Y) + Var(Y)`. (Definitions: `E[U²] = Var(X)`, `E[UV] = Cov(X, Y)`, `E[V²] = Var(Y)`.)

The same result from bilinearity: `Var(X+Y) = Cov(X+Y, X+Y) = Cov(X,X) + Cov(X,Y) + Cov(Y,X) + Cov(Y,Y)`. The two middle terms are equal, which is where the 2 comes from.

Numbers for Table B.

1. `Var(X)`: `E[X²] = 0² × 4/10 + 1² × 2/10 + 2² × 4/10 = 0 + 2/10 + 16/10 = 18/10 = 9/5`. `Var(X) = 9/5 − 1² = 4/5`.
2. `Var(Y)`: `E[Y²] = 1² × 5/10 + 3² × 5/10 = 5/10 + 45/10 = 5`. `Var(Y) = 5 − 2² = 1`.
3. With the covariance term: `Var(X + Y) = 4/5 + 1 + 2 × 2/5 = 4/5 + 5/5 + 4/5 = 13/5`.
4. Without it (the wrong formula for this table): `4/5 + 1 = 9/5`.

Check by a different route: build the table of the sum `S = X + Y` and compute its variance directly.

1. Each cell gives one value of S: `(0,1) → 1`, `(0,3) → 3`, `(1,1) → 2`, `(1,3) → 4`, `(2,1) → 3`, `(2,3) → 5`.
2. Collect equal values: `P(S=1) = 3/10`; `P(S=2) = 1/10`; `P(S=3) = 1/10 + 1/10 = 2/10`; `P(S=4) = 1/10`; `P(S=5) = 3/10`.
3. `E[S] = (1×3 + 2×1 + 3×2 + 4×1 + 5×3)/10 = (3 + 2 + 6 + 4 + 15)/10 = 30/10 = 3`. (This equals `E[X] + E[Y] = 1 + 2`.)
4. `E[S²] = (1×3 + 4×1 + 9×2 + 16×1 + 25×3)/10 = (3 + 4 + 18 + 16 + 75)/10 = 116/10 = 58/5`.
5. `Var(S) = 58/5 − 3² = 58/5 − 45/5 = 13/5`.

The direct value is `13/5`. The formula with the covariance term is right; the formula without it, `9/5`, is wrong for this table.

For a difference the sign of the cross term flips: `Var(X − Y) = Var(X) + Var(Y) − 2Cov(X, Y) = 4/5 + 1 − 4/5 = 1`. Notice the plus sign in front of `Var(Y)`: `Var(−Y) = (−1)² Var(Y) = Var(Y)`.

The general formula `Var(Σ_i a_i X_i) = Σ_i a_i² Var(X_i) + 2 Σ_(i<j) a_i a_j Cov(X_i, X_j)` is the same expansion with more terms. Read `Σ_(i<j)` as "the sum over all pairs of different indices, each pair counted once". For three variables with all `a_i = 1` the pairs are (1,2), (1,3), (2,3): three variances and three doubled covariances.

For three or more terms, nonzero covariances can cancel. Let U and V be independent fair signs, and take `X₁ = U`, `X₂ = V`, `X₃ = U − V`. Their variances are `1, 1, 2` and their pairwise covariances are `0, 1, −1`. The covariances sum to zero. Their sum is `2U`, whose variance is `4 = 1 + 1 + 2`. Thus making every covariance zero is sufficient for additivity, but is stronger than necessary.

**In Python, line by line.**

<!-- run:055-07 -->
```python
from fractions import Fraction as F

joint = {(0, 1): F(3, 10), (0, 3): F(1, 10),
         (1, 1): F(1, 10), (1, 3): F(1, 10),
         (2, 1): F(1, 10), (2, 3): F(3, 10)}


def expect(g, table):
    return sum(g(x, y) * p for (x, y), p in table.items())


def var(g, table):
    mean = expect(g, table)
    return expect(lambda x, y: (g(x, y) - mean)**2, table)


def cov(g, h, table):
    mean_g, mean_h = expect(g, table), expect(h, table)
    return expect(lambda x, y: (g(x, y) - mean_g) * (h(x, y) - mean_h), table)


X = lambda x, y: x
Y = lambda x, y: y

var_x, var_y, cov_xy = var(X, joint), var(Y, joint), cov(X, Y, joint)
print("Var(X) =", var_x, "  Var(Y) =", var_y, "  Cov(X,Y) =", cov_xy)
print("Var(X+Y) from the table of the sum:", var(lambda x, y: x + y, joint))
print("Var(X) + Var(Y) + 2 Cov(X,Y):      ", var_x + var_y + 2 * cov_xy)
print("Var(X) + Var(Y), covariance left out:", var_x + var_y)
print("Var(X-Y) from the table:", var(lambda x, y: x - y, joint), "  formula:", var_x + var_y - 2 * cov_xy)
print("Cov(2X+1, 3Y) from the table:", cov(lambda x, y: 2 * x + 1, lambda x, y: 3 * y, joint), "  6 Cov(X,Y):", 6 * cov_xy)

p_x = {0: F(4, 10), 1: F(2, 10), 2: F(4, 10)}
p_y = {1: F(1, 2), 3: F(1, 2)}
independent = {(x, y): p_x[x] * p_y[y] for x in p_x for y in p_y}
print("same marginals, independent: Cov =", cov(X, Y, independent),
      "  Var(X+Y) =", var(lambda x, y: x + y, independent))
```
<!-- out:055-07 -->
```text
Var(X) = 4/5   Var(Y) = 1   Cov(X,Y) = 2/5
Var(X+Y) from the table of the sum: 13/5
Var(X) + Var(Y) + 2 Cov(X,Y):       13/5
Var(X) + Var(Y), covariance left out: 9/5
Var(X-Y) from the table: 1   formula: 1
Cov(2X+1, 3Y) from the table: 12/5   6 Cov(X,Y): 12/5
same marginals, independent: Cov = 0   Var(X+Y) = 9/5
```

Line by line:

- `def expect(g, table):` takes a function `g` of two arguments and a joint table, and returns `E[g(X, Y)]`: for each cell, `g(x, y)` times the cell's probability, summed. Passing a function as an argument lets one routine compute the expectation of anything.
- `var(g, table)` computes the mean of `g`, then the expectation of the squared deviation. `lambda x, y: (g(x, y) - mean)**2` is a small unnamed function; `lambda` is Python's keyword for writing a function inline. Say: "lambda x, y: ..." as "the function that sends x and y to ...".
- `cov(g, h, table)` is the definition of covariance for two functions of the cell.
- `X = lambda x, y: x` is the function that picks the first coordinate; `Y` picks the second. So `var(X, joint)` is `Var(X)`.
- The printed lines compare each formula with a direct calculation from the table: `13/5` twice, then the wrong `9/5`, then `1` twice, then `12/5` twice.
- `independent = {(x, y): p_x[x] * p_y[y] for x in p_x for y in p_y}` is a **dictionary comprehension** that builds a different joint table with the same two marginals, by multiplying them (lesson 053: independence means the joint probability is the product of the marginals). Its covariance is `0` and its `Var(X+Y)` is `9/5`. So `9/5` is the right answer for the independent table and the wrong answer for Table B. The marginals are identical; only the joint table differs.

**Common mistake.** Adding variances without checking the covariance. For Table B this gives `9/5 = 1.8` where the true value is `13/5 = 2.6`: the variance of the sum is understated by 31 percent. With a negative covariance the error goes the other way. How to notice: ask whether the two quantities share a cause. Two measurements on the same example, two losses computed from the same minibatch, and two metrics from the same random seed all share a cause. This is a reason to check their covariance, not a way to determine its sign or rule out zero. The repair: keep the term `2Cov(X, Y)` in the formula until you have a stated reason to set it to zero.

**Why a researcher cares.** When you compare two models on the same test set, the quantity of interest is the difference of their scores, and `Var(A − B) = Var(A) + Var(B) − 2Cov(A, B)`. Using the same items permits a paired comparison. If the per-item scores have positive covariance, the variance of the difference is smaller than the independent calculation; if their covariance is negative, it is larger. For example, equally likely score pairs `(1,0)` and `(0,1)` give both means `1/2`, both variances `1/4`, and covariance `−1/4`. Thus `Var(A − B) = 1/4 + 1/4 − 2(−1/4) = 1`, while discarding covariance gives `1/2`. A paired analysis on per-item differences retains this dependence. The main tutorial's [Chapter 42, section 42.1](../../../tutorial/42_evaluation.md) states it for the paired bootstrap: "compare models on the same questions and resample per-question score differences. Resampling models separately loses their shared question difficulty." Shared difficulty can produce positive covariance; using the same questions alone does not guarantee it.

## An independent average has a smaller model variance

Let X₁,…,X_m be **independent and identically distributed**, abbreviated iid: their joint law factors, and every coordinate has the same probability law. Assume their common mean is μ and common variance is a finite σ². The **sample mean**, before observing values, is the random variable

`bar_X=(1/m)Σ_(i=1)^m X_i`, with m≥1.

Linearity gives E[bar_X]=μ. Independence makes every distinct-coordinate covariance zero, giving

`Var(bar_X)=(1/m²) mσ²=σ²/m`.

In fact pairwise zero covariance and common means and variances suffice for these identities; iid is a familiar sufficient sampling model. We have derived a variance formula, not a confidence interval or a claim that the next average equals μ. Concentration and limit theorems will supply different statements later.

Contrast X₁=⋯=X_m=Z, repeated uses of one random variable with variance σ². Their average equals Z, so its variance remains σ². Every pairwise covariance is σ²; the cross terms supply the difference. Copying a record m times does not create m independent observations or produce the independent-average variance reduction.

### Step by step: sums grow like n, means shrink like 1/n

The section above proves one formula, `Var(bar_X) = σ²/m`. Two facts sit inside its proof, and almost every variance argument in deep learning uses one or the other:

- **Fact S (sums).** The variance of a sum of `n` independent terms, each with variance `σ²`, is `nσ²`. The standard deviation is `σ·sqrt(n)`.
- **Fact M (means).** The variance of the mean of `n` independent terms, each with variance `σ²`, is `σ²/n`. The standard deviation is `σ/sqrt(n)`.

This part derives each by hand, measures each with a fixed random seed, and then follows Fact S into attention and weight initialisation and Fact M into minibatch gradients. The original text writes the number of terms as `m`; this part writes `n` where it follows the usage of the papers it leads to. The letter does not matter.

#### Idea 1: Fact S, the variance of a sum of n independent terms is nσ²

**Say it aloud.** Read `Var(X₁ + ⋯ + X_n) = nσ²` as "the variance of X one plus dot dot dot plus X n equals n sigma squared". By meaning: "add n independent quantities of equal spread, and the variance is n times one variance". Then say the consequence for the standard deviation: "the standard deviation of the sum, its spread around its mean, grows like the square root of n". Do not say "the sum of n things is n times as spread out": the variance is n times larger; the standard deviation, which is the spread in the original unit, is only `sqrt(n)` times larger.

**How to think about it.** Ask these questions in order.

1. *What kind of object is the sum?* A new random variable `S_n = X₁ + ⋯ + X_n`. If each term has mean `μ`, its mean is `nμ` by linearity, with no assumption about dependence. Its standard deviation measures spread around `nμ`. Its root-mean-square magnitude, defined as `sqrt(E[S_n²])`, is `sqrt(nσ² + n²μ²)` under these variance assumptions. Only when `μ = 0` does that magnitude equal `σ·sqrt(n)`.
2. *What is assumed for the variance?* That every covariance between two different terms is zero. Independence gives this. Identical distribution is not needed for additivity or for the expression `nσ²`; equal variances suffice for the latter. For example, a fair sign and an independent variable taking `−2, 0, 2` with probabilities `1/8, 3/4, 1/8` have different distributions but both have variance 1. Their sum has variance 2.
3. *Why not n²?* If the terms were all the same variable, `S_n = nX₁` and `Var(S_n) = n²σ²` by the scaling rule. Independent terms partly cancel: some are above their mean while others are below. The cancellation is the difference between `n²` and `n`.
4. *What is the smallest example?* `n = 2`: `Var(X₁ + X₂) = σ² + σ² + 2·0 = 2σ²`.
5. *What would break it?* Positive covariance between terms (the variance is then larger than `nσ²`), or negative covariance (smaller). The investigation near the end of this lesson measures the first case.

**By hand, every step.** First with numbers. Let each `X_i` be a **fair step**: `+1` with probability 1/2 and `−1` with probability 1/2, with different steps independent.

1. One step: `E[X] = (+1)(1/2) + (−1)(1/2) = 0`. `E[X²] = (1)(1/2) + (1)(1/2) = 1`. `Var(X) = 1 − 0² = 1`. So `σ² = 1`.
2. Two steps. The four equally likely pairs `(+,+), (+,−), (−,+), (−,−)` each have probability `1/2 × 1/2 = 1/4` (independence: multiply). Their sums are `2, 0, 0, −2`. So `P(S₂=2) = 1/4`, `P(S₂=0) = 2/4`, `P(S₂=−2) = 1/4`.
3. `E[S₂] = 2(1/4) + 0(1/2) + (−2)(1/4) = 0`. `E[S₂²] = 4(1/4) + 0(1/2) + 4(1/4) = 2`. `Var(S₂) = 2`. Fact S predicts `2 × 1 = 2`.
4. Three steps. There are `2³ = 8` equally likely sequences, each with probability 1/8. The sum is `3` for one sequence (`+++`), `1` for three (`++−, +−+, −++`), `−1` for three and `−3` for one.
5. `E[S₃] = 0` by the symmetry of the table. `E[S₃²] = 9(1/8) + 1(3/8) + 1(3/8) + 9(1/8) = 24/8 = 3`. `Var(S₃) = 3`. Fact S predicts `3 × 1 = 3`.

Now the general derivation. To show: if `X₁, …, X_n` have the same variance `σ²` and `Cov(X_i, X_j) = 0` whenever `i ≠ j`, then `Var(X₁ + ⋯ + X_n) = nσ²`.

1. `Var(S_n) = Cov(S_n, S_n)`. (The variance of a variable is its covariance with itself.)
2. `= Cov(Σ_i X_i, Σ_j X_j)`. (Write the sum twice, with two different index letters, so that the two slots can be expanded separately.)
3. `= Σ_i Σ_j Cov(X_i, X_j)`. (Bilinearity: every term of the first slot pairs with every term of the second. There are `n × n = n²` pairs `(i, j)`.)
4. Split the `n²` pairs into the `n` pairs with `i = j` and the `n² − n = n(n − 1)` pairs with `i ≠ j`. (Counting.)
5. Each pair with `i = j` contributes `Cov(X_i, X_i) = Var(X_i) = σ²`. Together: `nσ²`. (Hypothesis of equal variances.)
6. Each pair with `i ≠ j` contributes `0`. Together: `0`. (Hypothesis of zero covariance. This is the only place where independence is used.)
7. `Var(S_n) = nσ² + 0 = nσ²`, and `σ_(S_n) = sqrt(nσ²) = σ·sqrt(n)`.

For the square grid of pairs with `n = 3`, the diagonal cells are the variances and the off-diagonal cells are the covariances:

| | `X₁` | `X₂` | `X₃` |
|---|---|---|---|
| `X₁` | `σ²` | 0 | 0 |
| `X₂` | 0 | `σ²` | 0 |
| `X₃` | 0 | 0 | `σ²` |

The variance of the sum is the total of all nine cells. With independence only the diagonal survives: `3σ²`. If the three variables were the same variable, every cell would hold `σ²` and the total would be `9σ² = n²σ²`.

**In Python, line by line.** The snippet computes the exact table of the sum of `n` fair dice for `n = 1` to `5`, and from it the exact variance. A fair die has `σ² = 35/12` (the snippet prints this on its first row).

<!-- run:055-08 -->
```python
from fractions import Fraction as F

die = {face: F(1, 6) for face in range(1, 7)}


def add_independent(a, b):
    out = {}
    for x, p in a.items():
        for y, q in b.items():
            out[x + y] = out.get(x + y, 0) + p * q
    return out


def mean_and_variance(table):
    mean = sum(x * p for x, p in table.items())
    return mean, sum((x - mean)**2 * p for x, p in table.items())


total = {0: F(1)}
for n in range(1, 6):
    total = add_independent(total, die)
    mean, variance = mean_and_variance(total)
    print(f"n = {n}: sum ranges {min(total)}..{max(total)}, mean {str(mean):>4}, variance {str(variance):>6}, "
          f"variance/n = {variance / n}, std = {float(variance) ** 0.5:.4f}")
```
<!-- out:055-08 -->
```text
n = 1: sum ranges 1..6, mean  7/2, variance  35/12, variance/n = 35/12, std = 1.7078
n = 2: sum ranges 2..12, mean    7, variance   35/6, variance/n = 35/12, std = 2.4152
n = 3: sum ranges 3..18, mean 21/2, variance   35/4, variance/n = 35/12, std = 2.9580
n = 4: sum ranges 4..24, mean   14, variance   35/3, variance/n = 35/12, std = 3.4157
n = 5: sum ranges 5..30, mean 35/2, variance 175/12, variance/n = 35/12, std = 3.8188
```

Line by line:

- `die = {face: F(1, 6) for face in range(1, 7)}` is the table of one die: faces 1 to 6, each with probability 1/6.
- `add_independent(a, b)` builds the table of the sum of two independent variables with tables `a` and `b`. The two nested loops visit every pair of values; independence means the pair's probability is the product `p * q`; `out[x + y] = out.get(x + y, 0) + p * q` adds that product to the entry for the sum. Different pairs with the same sum (for example 1+4 and 2+3) accumulate in one entry.
- `total = {0: F(1)}` is the table of the constant 0, the sum of no dice.
- Each pass of the loop adds one more independent die to `total`, so after pass `n`, `total` is the exact table of the sum of `n` dice.
- Read the `variance/n` column: `35/12` on every row. That is Fact S, exactly, with no simulation. Read the `std` column: from `n = 1` to `n = 4` it doubles (1.7078 to 3.4157), because `sqrt(4) = 2`.

#### Idea 2: Fact S in attention, the reason for the divisor sqrt(d_k)

Attention (main tutorial, Chapter 6) scores how well a **query** vector `q` matches a **key** vector `k` by their **dot product**: `q·k = q₁k₁ + q₂k₂ + ⋯ + q_d k_d` (lesson 021), where `d` is the number of coordinates. The paper "Attention Is All You Need" writes this width as `d_k`. The dot product is a sum of `d_k` terms, so Fact S applies to it.

**Say it aloud.** Read `Var(q·k) = d_k` as "the variance of q dot k equals d sub k". By meaning: "a dot product of two random vectors with independent, mean-zero, variance-one coordinates has variance equal to the number of coordinates". Read `q·k / sqrt(d_k)` as "q dot k over the square root of d k". Say the conclusion: "dividing by the square root of the width brings the variance back to one".

**How to think about it.** Name the term: `T_i = q_i k_i`. The dot product is `T₁ + ⋯ + T_d`. Three questions decide everything. What is the mean of one term? What is the variance of one term? Are different terms uncorrelated? Then Fact S finishes. The assumption, taken from the paper's footnote 4, is that all `2d` numbers `q₁, …, q_d, k₁, …, k_d` are independent, each with mean 0 and variance 1. This is a model of the vectors at the start of training, not a property of a trained network.

**By hand, every step.**

1. `E[q_i²] = Var(q_i) + (E[q_i])² = 1 + 0 = 1`. (Shortcut formula rearranged: `E[X²] = Var(X) + μ²`. The same holds for `k_i`.)
2. `E[T_i] = E[q_i k_i] = E[q_i] E[k_i] = 0 × 0 = 0`. (Product rule for independent variables, lesson 054.)
3. `Var(T_i) = E[T_i²] − (E[T_i])² = E[q_i² k_i²] − 0`. (Shortcut formula; `(q_i k_i)² = q_i² k_i²`.)
4. `E[q_i² k_i²] = E[q_i²] E[k_i²] = 1 × 1 = 1`. (`q_i²` is a function of `q_i` alone and `k_i²` is a function of `k_i` alone; functions of independent variables are independent, lesson 053 exercise 12; then the product rule.) So `Var(T_i) = 1`.
5. For `i ≠ j`, `T_i = q_i k_i` and `T_j = q_j k_j` are functions of two separate groups of independent variables, so `T_i` and `T_j` are independent and `Cov(T_i, T_j) = 0`.
6. `Var(q·k) = Var(T₁ + ⋯ + T_d) = d × 1 = d`. (Fact S with `n = d` and `σ² = 1`.)
7. `σ_(q·k) = sqrt(d)`. For `d = 64` this is 8; for `d = 512` it is about 22.6.
8. `Var(q·k / sqrt(d)) = (1/sqrt(d))² × Var(q·k) = (1/d) × d = 1`. (Scaling rule `Var(aX) = a²Var(X)` with `a = 1/sqrt(d)`.)

Step 8 also answers "why the square root and not `d` itself?" Dividing by `d` would give variance `(1/d²) × d = 1/d`, which shrinks toward zero as the width grows. The square root is the divisor that makes the result independent of the width.

**In Python, line by line.** From here on the snippets that draw random numbers use NumPy. `np.random.default_rng(0)` creates a random number generator with the **seed** 0; a seed fixes the sequence of numbers, so the output is the same on every run.

<!-- run:055-09 -->
```python
import numpy as np

rng = np.random.default_rng(0)
draws = 20000
print("  d_k   mean of q.k   var of q.k   std of q.k   sqrt(d_k)   var of q.k/sqrt(d_k)")
for d_k in [1, 4, 16, 64, 256]:
    q = rng.standard_normal((draws, d_k))
    k = rng.standard_normal((draws, d_k))
    dots = (q * k).sum(axis=1)
    scaled = dots / np.sqrt(d_k)
    print(f"{d_k:5d} {dots.mean():13.3f} {dots.var():12.2f} {dots.std():12.2f} {np.sqrt(d_k):11.2f} {scaled.var():22.3f}")
```
<!-- out:055-09 -->
```text
  d_k   mean of q.k   var of q.k   std of q.k   sqrt(d_k)   var of q.k/sqrt(d_k)
    1         0.003         1.01         1.00        1.00                  1.009
    4         0.002         3.99         2.00        2.00                  0.998
   16         0.000        16.19         4.02        4.00                  1.012
   64         0.003        63.27         7.95        8.00                  0.989
  256        -0.100       255.13        15.97       16.00                  0.997
```

Line by line:

- `rng.standard_normal((draws, d_k))` returns an array with `draws` rows and `d_k` columns, filled with independent draws from the **standard normal** distribution: a bell-shaped distribution with mean 0 and variance 1 (lesson 057 treats it). Only its mean, its variance and the independence of the entries matter here. Each row of `q` is one random query vector.
- `q * k` multiplies the two arrays entry by entry: row `r`, column `i` holds `q_i k_i` for experiment `r`. This is the array of terms `T_i`.
- `.sum(axis=1)` adds along each row, giving one dot product per experiment: an array of 20000 numbers. `axis=1` means "collapse the columns".
- `dots.mean()`, `dots.var()` and `dots.std()` are the mean, the variance (dividing by the number of values) and the standard deviation of those 20000 numbers. They are measurements, so they are close to the model values and not equal to them.
- `scaled = dots / np.sqrt(d_k)` divides every dot product by the square root of the width.
- Read the table. The variance column tracks `d_k` (about 1, 4, 16, 64, 256). The standard-deviation column tracks `sqrt(d_k)` (1, 2, 4, 8, 16). The last column stays near 1 for every width.

**Picture.** Look first at the left panel. The horizontal axis is the number of terms `n` (the width `d_k`), and both axes are logarithmic with base 2, so each grid step is a doubling. The round blue markers are the measured variances; they lie on the dashed line "variance = n". The square orange markers are the measured standard deviations; they lie on the dotted line "standard deviation = sqrt(n)", which climbs half as steeply. Then look at the right panel: the green diamonds are the variances after dividing by `sqrt(n)`, and they sit on the dashed line at 1 for every width. Conclude: without the divisor, wider keys give larger scores; with it, the scale of the scores does not depend on the width.

![Left: on doubling axes, measured variance of the dot product rises along the line variance equals n and measured standard deviation along the line square root of n. Right: after dividing by the square root of n the variance stays at 1 for every n](../../figures/055_sum_grows.png)

**Why a researcher cares.** Each pointer below was checked by opening the file.

- The main tutorial's [Chapter 8, section 8.2](../../../tutorial/08_math_deep_dive.md) gives this derivation in three lines and states what large scores do: the softmax (the function that turns scores into attention weights that add to one) becomes "winner-take-all", and its slope becomes almost zero, so training signals stop passing through it.
- [Transformer line by line, part 2, section L2.4.5](../../../tutorial/00_transformer_line_by_line_2_attention_and_masks.md) gives the same derivation in four numbered steps and then measures it.
- The line of code is [code/transformer.py](../../../code/transformer.py) line 57: `scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)`.
- The repository tests the fact: [code/test_transformer.py](../../../code/test_transformer.py), `test_scaling_keeps_unit_variance` (line 46), draws 20000 pairs with `d_k = 256` and asserts that the variance of the dot products divided by `d_k` is within 0.05 of 1.

What goes wrong when this is misunderstood: a researcher changes the head width (for example, fewer and wider attention heads) in an implementation that forgot the divisor, sees training stall, and blames the architecture change. The cause is the score scale, which grew with the width.

#### Idea 3: Fact S in weight initialisation, the reason for 1/sqrt(fan-in)

A **linear layer** computes each output as a weighted sum of its inputs: `z = w₁x₁ + w₂x₂ + ⋯ + w_n x_n`. The number of inputs `n` that feed one output is called the **fan-in**. **Initialisation** is the choice of the random distribution of the weights `w_i` before training starts.

**Say it aloud.** The formula below uses two names. `v` is the variance of one weight. `s` is the second moment of one input, `s = E[x_i²]`, and the derivation assumes that every input `x₁, …, x_n` has this same second moment (read `E[x_i²]` as "E of x sub i squared"). Read `Var(z) = n·v·s` as "the variance of z equals n times v times s". By meaning: "one output of a linear layer is a sum of fan-in many terms, so its variance is fan-in times the variance of one term". Say the design rule: "choose the weight variance as one over the fan-in, which is a weight standard deviation of one over the square root of the fan-in, and the layer passes the size of its input through unchanged".

**How to think about it.** What is random here? At initialisation, the weights. Model them as independent, with mean 0 and variance `v`, and independent of the inputs. The inputs `x_i` may depend on each other in any way; assume only that each has the same second moment `E[x_i²] = s`. Then ask the same three questions as for attention: mean of one term, variance of one term, covariance of two different terms.

**By hand, every step.**

1. `E[w_i x_i] = E[w_i] E[x_i] = 0 × E[x_i] = 0`. (Independence of `w_i` from `x_i`; the weight has mean 0.)
2. `Var(w_i x_i) = E[w_i² x_i²] − 0² = E[w_i²] E[x_i²] = v × s`. (Shortcut formula; independence; `E[w_i²] = Var(w_i) + 0² = v`.)
3. For `i ≠ j`: `Cov(w_i x_i, w_j x_j) = E[w_i x_i w_j x_j] − 0 × 0`. (Shortcut formula for covariance; both means are 0 by step 1.)
4. `E[w_i x_i w_j x_j] = E[w_i] × E[w_j x_i x_j] = 0`. (`w_i` is independent of the other three factors taken together, and has mean 0. The inputs `x_i` and `x_j` were not assumed independent, and they did not need to be.)
5. `Var(z) = n × v × s`. (Fact S: `n` terms, each of variance `vs`, all pairwise covariances zero.)
6. Choose `v = 1/n`. Then `Var(z) = n × (1/n) × s = s`. To compare the output with the inputs, which were described by their second moment `s`, turn this variance into a second moment. By step 1 and linearity, `E[z] = E[w₁x₁] + ⋯ + E[w_n x_n] = 0 + ⋯ + 0 = 0`. The shortcut formula of the first section, rearranged, gives `E[z²] = Var(z) + (E[z])² = s + 0² = s`. So the output has the same second moment as one input (and, unlike the inputs, it is known to have mean 0). The weight standard deviation is `sqrt(1/n) = 1/sqrt(n)`.
7. Choose instead `v = 1` and stack `L` layers of the same width `n`: each layer multiplies the second moment by `n`, so after `L` layers it is `n^L` times larger. With `n = 256` and `L = 6` that is `256⁶ = 2⁴⁸`, about `2.8 × 10¹⁴`.

The derivation covers a layer with no activation function. ReLU sets negative values to zero. If the preactivation z has a distribution symmetric about zero, equal positive and negative contributions to `E[z²]` pair up, and ReLU keeps one of each pair. Thus `E[ReLU(z)²] = E[z²]/2 = nvs/2`; choosing weight variance `v = 2/n` preserves the input second moment `s`. Zero mean alone does not imply this symmetry. With `n = 1`, input `x = 1`, and weight 2 with probability `1/3` or −1 with probability `2/3`, the weight mean is 0 and variance is 2, yet `E[ReLU(wx)²] = 4/3`, not 1. The main tutorial states the symmetry assumption and derives the factor 2 in [NN foundations 1, section 3.1](../../../tutorial/00_nn_foundations_1_from_neuron_to_deep_mlp.md) ("He fan-in initialization"). The published rules are cited in this lesson's Sources.

**In Python, line by line.**

<!-- run:055-10 -->
```python
import numpy as np

rng = np.random.default_rng(1)
print("one layer: variance of z = w.x over 5000 random draws of the weights and the input")
for fan_in in [16, 256, 1024]:
    x = rng.standard_normal((5000, fan_in))
    w = rng.standard_normal((5000, fan_in))
    z_plain = (w * x).sum(axis=1)
    z_scaled = (w / np.sqrt(fan_in) * x).sum(axis=1)
    print(f"  fan-in {fan_in:5d}: weight std 1 -> {z_plain.var():8.1f}    weight std 1/sqrt(fan-in) -> {z_scaled.var():.3f}")

print("six stacked layers of width 256: variance of the signal after each layer")
width = 256
for label, scale in [("weight std 1            ", 1.0), ("weight std 1/sqrt(fan-in)", 1 / np.sqrt(width))]:
    h = rng.standard_normal((1000, width))
    seen = []
    for layer in range(6):
        weights = rng.standard_normal((width, width)) * scale
        h = h @ weights
        seen.append(f"{h.var():.3g}")
    print(" ", label, seen)
```
<!-- out:055-10 -->
```text
one layer: variance of z = w.x over 5000 random draws of the weights and the input
  fan-in    16: weight std 1 ->     15.8    weight std 1/sqrt(fan-in) -> 0.987
  fan-in   256: weight std 1 ->    264.9    weight std 1/sqrt(fan-in) -> 1.035
  fan-in  1024: weight std 1 ->   1017.4    weight std 1/sqrt(fan-in) -> 0.994
six stacked layers of width 256: variance of the signal after each layer
  weight std 1             ['254', '6.58e+04', '1.68e+07', '4.29e+09', '1.1e+12', '2.77e+14']
  weight std 1/sqrt(fan-in) ['0.997', '1', '1', '1.01', '1.01', '1.01']
```

Line by line:

- In the first loop, `x` holds 5000 random input vectors and `w` holds 5000 random weight vectors, one per row. `(w * x).sum(axis=1)` is one output `z` per row. With weight standard deviation 1 the measured variance is close to the fan-in; after dividing the weights by `sqrt(fan_in)` it is close to 1.
- `w / np.sqrt(fan_in) * x` is evaluated left to right: divide the weights, then multiply by the inputs.
- In the second part, `h` is a batch of 1000 signals of width 256. `weights = rng.standard_normal((width, width)) * scale` draws a square weight matrix and rescales it. `h = h @ weights` is a matrix product (lesson 023): every output coordinate is a sum of 256 terms `h_i × weight`. The name `h` is rebound to the output, which becomes the next layer's input.
- `f"{h.var():.3g}"` formats the variance with three significant digits.
- Read the two printed lists. With weight standard deviation 1 the variance is multiplied by about 256 at every layer and reaches `2.77e+14`, about `2.8 × 10¹⁴`, after six, close to the model value `256⁶ ≈ 2.81 × 10¹⁴` of step 7. With `1/sqrt(fan-in)` it stays at about 1.

**Picture.** The vertical axis is logarithmic: each grid line is a factor of 100. The round markers joined by a solid line are the signal variances with unscaled weights; they climb in a straight line, which on a logarithmic axis means multiplication by the same factor (256) at every layer. The square markers joined by a dashed line are the variances with weights scaled by `1/sqrt(fan-in)`; they stay at 1. Conclude: Fact S applied once per layer compounds, and the weight scale is what stops it.

![Signal variance after each of six linear layers on a logarithmic axis: with weight standard deviation 1 it rises by a factor of 256 per layer to about 2.8 times ten to the fourteenth; with weight standard deviation one over the square root of the fan-in it stays at 1](../../figures/055_depth_signal.png)

**Why a researcher cares.** A network whose signals grow by a large factor per layer overflows to `inf` in a few dozen layers, and one whose signals shrink by a large factor per layer delivers numbers indistinguishable from zero; in both cases the gradients are useless and the loss does not move. In this repository's Transformer, [code/transformer.py](../../../code/transformer.py) lines 290 to 298 initialise every weight matrix with `nn.init.xavier_uniform_(p)` and the embedding tables with `nn.init.normal_(p, mean=0.0, std=self.cfg.d_model ** -0.5)`; the comment above those lines gives the reason for the second choice in this section's terms: "so that after the sqrt(D) scaling they have unit variance". A standard deviation of `d_model ** -0.5` is `1/sqrt(d_model)`.

#### Idea 4: Fact M, the variance of a mean of n independent terms is σ²/n

**Say it aloud.** Read `Var(bar_X) = σ²/n` as "the variance of X bar equals sigma squared over n". By meaning: "averaging n independent observations divides the variance by n". Then the standard deviation: "the noise of an average falls like one over the square root of n". Do not say "four times the data gives a quarter of the noise" when noise means standard deviation: four times the data gives a quarter of the variance and half of the standard deviation.

**How to think about it.** A mean is a sum multiplied by the constant `1/n`. So Fact M is Fact S followed by the scaling rule, and the two `n`s fight: the sum's variance grows by `n`, the factor `(1/n)²` shrinks it by `n²`, and `n/n² = 1/n` remains. Ask the same questions as for Fact S; the assumption is again zero covariance between different terms.

**By hand, every step.**

1. `bar_X = (1/n) S_n`, where `S_n = X₁ + ⋯ + X_n`. (Definition of the mean.)
2. `E[bar_X] = (1/n) E[S_n] = (1/n)(nμ) = μ`. (Linearity. No independence is used: the mean of the average is right for any dependence.)
3. `Var(bar_X) = (1/n)² Var(S_n)`. (Scaling rule with `a = 1/n`.)
4. `= (1/n²)(nσ²)`. (Fact S. This is the step that uses zero covariance.)
5. `= σ²/n`. (Cancel one factor of `n`.)
6. `σ_(bar_X) = sqrt(σ²/n) = σ/sqrt(n)`.

Numbers, with the fair steps of Idea 1 (`σ² = 1`) and `n = 2`: the mean of two steps takes the values `1, 0, −1` with probabilities `1/4, 1/2, 1/4`. Its variance is `1(1/4) + 0(1/2) + 1(1/4) = 1/2`. Fact M predicts `1/2`.

The contrast in the original text, by the same grid. Let all `n` variables be one variable `Z` with variance `σ²`. Every one of the `n²` cells of the covariance grid holds `σ²`, so `Var(S_n) = n²σ²` and `Var(bar_X) = (1/n²)(n²σ²) = σ²`. No reduction.

**In Python, line by line.**

<!-- run:055-11 -->
```python
from fractions import Fraction as F
import numpy as np

die = {face: F(1, 6) for face in range(1, 7)}
total = {0: F(1)}
print("exact, from the table of the sum of n dice:")
for n in range(1, 5):
    new = {}
    for x, p in total.items():
        for y, q in die.items():
            new[x + y] = new.get(x + y, 0) + p * q
    total = new
    mean_table = {F(s, n): p for s, p in total.items()}
    mean = sum(x * p for x, p in mean_table.items())
    variance = sum((x - mean)**2 * p for x, p in mean_table.items())
    print(f"  n = {n}: mean of the mean {mean}, variance of the mean {variance} = (35/12)/{n}? {variance == F(35, 12) / n}")

rng = np.random.default_rng(3)
print("measured, 20000 repeated experiments for each n:")
print("     n   independent rolls   theory 35/(12n)   std of the mean   one roll copied n times")
for n in [1, 4, 16, 64, 256]:
    rolls = rng.integers(1, 7, size=(20000, n))
    means = rolls.mean(axis=1)
    copies = np.repeat(rolls[:, :1], n, axis=1)
    print(f"{n:6d} {means.var():19.4f} {35 / 12 / n:17.4f} {means.std():17.4f} {copies.mean(axis=1).var():25.4f}")
```
<!-- out:055-11 -->
```text
exact, from the table of the sum of n dice:
  n = 1: mean of the mean 7/2, variance of the mean 35/12 = (35/12)/1? True
  n = 2: mean of the mean 7/2, variance of the mean 35/24 = (35/12)/2? True
  n = 3: mean of the mean 7/2, variance of the mean 35/36 = (35/12)/3? True
  n = 4: mean of the mean 7/2, variance of the mean 35/48 = (35/12)/4? True
measured, 20000 repeated experiments for each n:
     n   independent rolls   theory 35/(12n)   std of the mean   one roll copied n times
     1              2.9321            2.9167            1.7123                    2.9321
     4              0.7257            0.7292            0.8519                    2.9122
    16              0.1800            0.1823            0.4243                    2.9012
    64              0.0453            0.0456            0.2129                    2.9507
   256              0.0113            0.0114            0.1061                    2.9022
```

Line by line:

- The first loop rebuilds the exact table of the sum of `n` dice, as in snippet 055-08.
- `mean_table = {F(s, n): p for s, p in total.items()}` divides every possible sum by `n`, keeping the probabilities. That is the exact table of the mean of `n` dice.
- The exact variance of the mean is compared with `F(35, 12) / n`, and `True` is printed for each `n`.
- `rng.integers(1, 7, size=(20000, n))` draws an array of whole numbers from 1 up to but not including 7, that is, die faces. Each row is one experiment of `n` rolls.
- `rolls.mean(axis=1)` averages each row: 20000 sample means. `means.var()` is the measured variance of the mean.
- `rolls[:, :1]` keeps all rows and only the first column (one roll per experiment), and `np.repeat(..., n, axis=1)` copies that column `n` times. Each row of `copies` is one roll repeated `n` times.
- Read the measured table. The "independent rolls" column follows the theory column. The standard deviation halves each time `n` is multiplied by 4 (1.71, 0.85, 0.42, 0.21, 0.11). The last column does not fall: it stays near `35/12 ≈ 2.92` for every `n`.

**Picture.** Look first at the left panel. Each row shows 150 repeated experiments for one value of `n`: every marker is the mean of `n` die rolls. The dashed vertical line is the model mean 3.5, and the black bar above each row reaches one standard deviation to each side of it. From the bottom row (`n = 1`, means are the faces 1 to 6) to the top row (`n = 64`) the markers pull in toward 3.5 and the bar halves at each step, because `n` is multiplied by 4 at each step. Then look at the right panel, on doubling axes: the round markers (independent rolls) fall along the dashed line `(35/12)/n`, and the square markers (one roll copied `n` times) stay level. Conclude: the centre of the average does not move; its standard deviation is `σ/sqrt(n)` when the observations have common variance `σ²` and distinct observations have zero covariance. Independence is sufficient for those zero covariances. It is not necessary.

![Left: four rows of 150 sample means of n die rolls for n equal to 1, 4, 16 and 64, clustering more tightly around 3.5 as n grows. Right: variance of the mean against n on doubling axes, falling along the line 35 over 12n for independent rolls and staying flat for one roll copied n times](../../figures/055_mean_shrinks.png)

**Common mistake.** Counting copies as observations. The last column of the measured table is what happens: averaging 256 copies of one roll has variance 2.9, the same as one roll, where 256 independent rolls give 0.011. In practice the copies are less visible than this: a dataset with duplicated rows, many augmented versions of the same image, several windows cut from the same document, evaluation prompts that are paraphrases of one another. These records need not supply `n` independent pieces of information. When their pairwise covariances sum to a positive number, using `σ/sqrt(n)` understates the standard deviation of the average; dependence alone does not determine that sum. How to notice: ask what the independent unit is (the document, the user, the seed) and count those. The repair: compute the variance over independent units, or keep the covariance terms.

A second version of the mistake: expecting the noise to halve when the data doubles. Doubling `n` multiplies the standard deviation by `1/sqrt(2) ≈ 0.71`. Halving the noise costs four times the data; one more decimal digit of precision costs one hundred times the data.

#### Idea 5: Fact M in training, why minibatch gradients are noisy

Training by **stochastic gradient descent** does not compute the gradient of the loss over the whole dataset at each step. It draws a small random set of examples, a **minibatch** of size `B`, and averages the per-example gradients over that set. (A gradient is the list of slopes of the loss with respect to the parameters, lesson 045; for one parameter it is one number.) The minibatch gradient is therefore a sample mean, and Fact M applies to it.

**Say it aloud.** Read `Var(g_B) = σ_g²/B` as "the variance of g sub B equals sigma g squared over B". By meaning: "with independent draws, the minibatch gradient is an average of B per-example gradients, so its variance is the per-example gradient variance divided by the batch size". And the consequence: "the gradient noise falls like one over the square root of the batch size".

**How to think about it.** What is random? The choice of which examples enter the batch; the parameters and the dataset are fixed. What is the mean of the minibatch gradient? The full-dataset gradient, by step 2 of Fact M: the minibatch gradient is right on average. What is its variance? `σ_g²/B`, when the `B` examples are drawn independently (each draw uniform over the dataset, with replacement). What is it not saying? It does not say a large batch is better: a batch four times larger costs four times the computation and only halves the noise.

**In Python, line by line.** The snippet builds a small dataset, computes the per-example gradient of a squared-error loss for a one-parameter model `prediction = w × x` at `w = 0`, and measures the variance of the minibatch gradient for several batch sizes. For the loss `(w x − y)²` the slope with respect to `w` is `2 (w x − y) x` (chain rule, lesson 040).

<!-- run:055-12 -->
```python
import numpy as np

rng = np.random.default_rng(4)
N = 10000
x = rng.standard_normal(N)
y = 3 * x + rng.standard_normal(N)

w = 0.0
per_example = 2 * (w * x - y) * x
full_gradient = per_example.mean()
sigma2 = per_example.var()
print(f"full-dataset gradient {full_gradient:.3f}, variance of one per-example gradient {sigma2:.2f}")

print("   B   mean of g_B   var of g_B   sigma^2/B   std of g_B")
for B in [1, 4, 16, 64, 256]:
    chosen = rng.integers(0, N, size=(20000, B))
    g_B = per_example[chosen].mean(axis=1)
    print(f"{B:4d} {g_B.mean():13.3f} {g_B.var():12.3f} {sigma2 / B:11.3f} {g_B.std():12.3f}")
```
<!-- out:055-12 -->
```text
full-dataset gradient -5.922, variance of one per-example gradient 75.89
   B   mean of g_B   var of g_B   sigma^2/B   std of g_B
   1        -5.947       74.790      75.894        8.648
   4        -5.921       19.154      18.974        4.377
  16        -5.934        4.762       4.743        2.182
  64        -5.924        1.190       1.186        1.091
 256        -5.919        0.297       0.296        0.545
```

Line by line:

- `x` holds 10000 inputs and `y = 3 * x + noise` holds the targets: the data follow a line of slope 3 with added noise.
- `per_example = 2 * (w * x - y) * x` computes all 10000 per-example gradients at once; arithmetic on arrays works entry by entry.
- `full_gradient = per_example.mean()` is the gradient of the average loss over the whole dataset. `sigma2 = per_example.var()` is the variance of the per-example gradients across the dataset: the `σ_g²` of the formula.
- `chosen = rng.integers(0, N, size=(20000, B))` draws 20000 minibatches; each row holds `B` independently chosen example positions between 0 and `N − 1`.
- `per_example[chosen]` looks up the gradient at every chosen position (indexing an array with an array of positions returns an array of the same shape as the positions), and `.mean(axis=1)` averages each row: 20000 minibatch gradients.
- Read the table. The mean of `g_B` is close to the full gradient for every `B`: the estimate is right on average. Its variance follows `σ²/B`. Its standard deviation halves each time `B` is multiplied by 4. At `B = 1` the standard deviation (about 8.6) is larger than the size of the gradient itself (about 5.9): a single-example step frequently points the wrong way.

**Why a researcher cares.** The main tutorial's [Math foundations 3, section 30, "Stochastic gradient descent and batch size"](../../../tutorial/00_math_foundations_3_calculus_optimization.md) defines the minibatch gradient `g_B` as this average and describes the trade as "A batch buys a cheaper, noisy direction." Consequences that appear in real work: two training runs that differ only in the random seed give different loss curves, and the size of that difference must be measured before a small improvement is believed; a learning rate that is stable at batch size 256 can be unstable at batch size 16, because the steps are four times noisier in standard deviation; and dependence within a batch changes the noise according to the covariance terms. For one gradient coordinate with common per-example variance `σ_g²`, `Var(g_B) = σ_g²/B + (2/B²)Σ_(i<j) Cov(g_i,g_j)`. A positive covariance sum increases the variance; a negative sum reduces it. For two contributions G and −G, their average is always zero, so its variance is zero even if `Var(G) > 0`.

## Bound covariance and define correlation

Put U=X−E[X] and V=Y−E[Y], and first assume Var(Y)>0. For every real t,

`0≤E[(U−tV)²]=Var(X)−2t Cov(X,Y)+t²Var(Y)`.

Choose `t=Cov(X,Y)/Var(Y)`. Substitution gives

`Cov(X,Y)²≤Var(X)Var(Y)`.

If Var(Y)=0, V=0 almost surely, so covariance is zero and the same inequality holds. This proves the covariance form of **Cauchy–Schwarz**, including its boundary case, directly from a nonnegative square.

When both standard deviations are positive, define the **correlation coefficient**

`ρ_(X,Y)=Cov(X,Y)/(σ_X σ_Y)`.

It is dimensionless, and the proved inequality gives −1≤ρ≤1. If either variance is zero, this formula divides by zero and correlation is undefined. Reporting zero in that case would conflate no defined scale with a defined zero linear association.

With both variances positive, equality |ρ|=1 occurs exactly when `U=tV` almost surely for some nonzero real t. In the preceding proof, equality forces E[(U−tV)²]=0, hence zero residual almost surely; the converse follows by substitution. Its sign is the sign of t. Thus perfect correlation characterizes an almost-sure affine relation here, with the sign specifying its orientation. It is stronger than merely observing several points near a line.

### Step by step: the covariance bound and correlation

This part slows the proof of `Cov(X,Y)² ≤ Var(X)Var(Y)` down to one move per step, runs it on Table B, and then builds the correlation coefficient from it.

#### Idea 1: the bound `Cov(X,Y)² ≤ Var(X) Var(Y)`

**Say it aloud.** Read `Cov(X,Y)² ≤ Var(X)Var(Y)` as "cov of X and Y, squared, is less than or equal to var of X times var of Y". By meaning: "a covariance can never be larger in size than the product of the two standard deviations". Taking square roots of both sides gives the form to remember: `|Cov(X,Y)| ≤ σ_X σ_Y`. The name of the inequality is said "KOH-shee SHVARTS".

**How to think about it.** The proof has one idea: an expectation of a square is never negative. Build a square that contains a free number `t`, expand it, and the fact that it is never negative for any `t` forces a relation among its coefficients. Ask at each step "what is fixed and what varies?" The joint table is fixed, so `Var(X)`, `Var(Y)` and `Cov(X,Y)` are three fixed numbers. Only `t` varies. In words, `U − tV` is what is left of the centred X after subtracting `t` times the centred Y: a **residual**. The proof says the residual's mean square cannot be negative, and then picks the `t` that makes it as small as possible.

**By hand, every step.** To show: `Cov(X,Y)² ≤ Var(X)Var(Y)`. Allowed: finite second moments; linearity of expectation. Write `U = X − E[X]`, `V = Y − E[Y]`, and for short `A = Var(X) = E[U²]`, `B = Var(Y) = E[V²]`, `C = Cov(X,Y) = E[UV]`.

1. For every real number `t`, `(U − tV)² ≥ 0` at every outcome. (A square of a real number is never negative.)
2. `E[(U − tV)²] ≥ 0`. (An expectation of a variable that is never negative is never negative: it is a sum of nonnegative values times nonnegative probabilities.)
3. `(U − tV)² = U² − 2tUV + t²V²`. (Expand the square.)
4. `E[(U − tV)²] = E[U²] − 2tE[UV] + t²E[V²] = A − 2tC + t²B`. (Linearity; `t` is a constant.)
5. So `A − 2tC + t²B ≥ 0` for every real `t`. (Steps 2 and 4.)
6. Case `B > 0`. Choose `t = C/B`. (Allowed because step 5 holds for every `t`, and dividing by `B` is allowed because `B ≠ 0`. This choice is the `t` that minimises the left side: it is the vertex of a parabola in `t`, lesson 013.)
7. Substitute: `A − 2(C/B)C + (C/B)²B = A − 2C²/B + C²/B = A − C²/B`. (`(C/B)²B = C²/B`; then `−2 + 1 = −1`.)
8. `A − C²/B ≥ 0`, so `C²/B ≤ A`, so `C² ≤ AB`. (Add `C²/B` to both sides; multiply both sides by the positive number `B`, which keeps the direction of the inequality.)
9. Case `B = 0`. Then `Var(Y) = 0`, so `V = 0` almost surely (zero-variance section above), so `UV = 0` almost surely and `C = E[UV] = 0`. The claim reads `0 ≤ A × 0`, which is true.

Where each hypothesis was used: finite second moments make `A`, `B`, `C` finite numbers (step 4); `B > 0` permits the division (step 6); the case `B = 0` needs its own argument (step 9).

Numbers for Table B: `A = 4/5`, `B = 1`, `C = 2/5`.

1. The function of `t` is `4/5 − 2t(2/5) + t²(1) = 4/5 − (4/5)t + t²`.
2. At `t = 0` it is `4/5`. At `t = 1` it is `4/5 − 4/5 + 1 = 1`. Both are positive.
3. The best `t` is `C/B = (2/5)/1 = 2/5`. There the value is `4/5 − (4/5)(2/5) + (2/5)² = 20/25 − 8/25 + 4/25 = 16/25`.
4. By step 7 the same value is `A − C²/B = 4/5 − (4/25)/1 = 20/25 − 4/25 = 16/25`. The two agree, and `16/25 ≥ 0`.
5. The bound: `C² = 4/25` and `AB = 4/5 = 20/25`. Indeed `4/25 ≤ 20/25`.

The number `16/25` has a meaning: it is the variance that remains in X after the best multiple of the centred Y has been subtracted.

#### Idea 2: the correlation coefficient

**Say it aloud.** Read `ρ_(X,Y) = Cov(X,Y)/(σ_X σ_Y)` as "rho sub X Y equals cov of X and Y over sigma X times sigma Y". `ρ` is the Greek letter rho, said "roe". By meaning: "the correlation is the covariance measured in units of the two standard deviations". Say "the correlation of X and Y is undefined" when either standard deviation is zero. Do not say "the correlation is zero" in that case, and do not say "X and Y are 45 percent related" for `ρ = 0.45`: a correlation is not a percentage of anything.

**How to think about it.** Ask these questions in order.

1. *What kind of object is it?* One number with no unit: the units of the covariance (unit of X times unit of Y) are cancelled by the units of the two standard deviations.
2. *What range can it take?* From −1 to 1. This is the bound of Idea 1 divided by `σ_X σ_Y`: `|Cov| ≤ σ_X σ_Y` becomes `|ρ| ≤ 1`.
3. *What does not change it?* Shifting either variable, or rescaling either by a positive constant: `ρ(aX + b, Y) = ρ(X, Y)` for `a > 0`. A negative `a` flips the sign. So the correlation of a temperature with anything is the same in Celsius and in Fahrenheit.
4. *What do the extreme values mean?* `|ρ| = 1` exactly when the residual of Idea 1 has variance zero, that is, when the centred X is an exact nonzero multiple of the centred Y almost surely. Expand `U = tV` as `X − E[X] = t(Y − E[Y])`. Distribute t, then add `E[X]` to both sides: `X = tY + (E[X] − tE[Y])`. This is an **affine relation**: a linear term plus a constant offset. All the probability lies on that straight line; its slope has the sign of `ρ`.
5. *What would break it?* A zero standard deviation: the formula divides by zero.
6. *What is it not saying?* It measures closeness to a straight line. It does not measure the slope of the line (a steep and a shallow exact line both have `|ρ| = 1`), and a value of 0 does not mean the variables are unrelated (next section).

**By hand, every step.** Table B.

1. `σ_X = sqrt(4/5)` and `σ_Y = sqrt(1) = 1`. (Square roots of the variances.)
2. `ρ = (2/5)/(sqrt(4/5) × 1)`. (Definition.)
3. `sqrt(4/5) = 2/sqrt(5)`. (`sqrt(4) = 2`; the square root of a quotient is the quotient of the square roots.)
4. `ρ = (2/5) ÷ (2/sqrt(5)) = (2/5) × (sqrt(5)/2) = sqrt(5)/5 = 1/sqrt(5)`. (Divide by a fraction: multiply by its reciprocal. The 2s cancel. `sqrt(5)/5 = 1/sqrt(5)` because `5 = sqrt(5) × sqrt(5)`.)
5. `sqrt(5) ≈ 2.2361`, so `ρ ≈ 0.4472`.
6. Check with the residual of Idea 1: `ρ² = 1/5`, and the fraction of X's variance that remains after the best multiple of Y is removed is `(16/25)/(4/5) = (16/25)(5/4) = 4/5 = 1 − ρ²`. The two numbers add to one.

Step 6 is general: the remaining variance is `A − C²/B = A(1 − C²/(AB)) = Var(X)(1 − ρ²)`. So `ρ²` is the fraction of the variance of X that a straight-line function of Y accounts for.

Invariance, checked on `X' = 3X − 4`: `Cov(X', Y) = 3 × 2/5 = 6/5` (bilinearity), `σ_(X') = 3 σ_X` (scaling rule), so `ρ(X', Y) = (6/5)/(3 σ_X σ_Y) = (2/5)/(σ_X σ_Y) = ρ(X, Y)`. The 3 cancels.

**In Python, line by line.**

<!-- run:055-13 -->
```python
import math
import warnings
from fractions import Fraction as F

import numpy as np

A, B, C = F(4, 5), F(1), F(2, 5)
for t in [F(0), F(1, 5), F(2, 5), F(3, 5), F(1)]:
    print(f"t = {str(t):>3}: E[(U - tV)^2] = A - 2tC + t^2 B = {A - 2 * t * C + t**2 * B}")
print("smallest value A - C^2/B =", A - C**2 / B, "  C^2 =", C**2, "  A*B =", A * B, "  bound holds:", C**2 <= A * B)

rho = float(C) / (math.sqrt(A) * math.sqrt(B))
print(f"rho = {rho:.4f}   1/sqrt(5) = {1 / math.sqrt(5):.4f}   rho^2 = {rho**2:.4f}")

cells = [(0, 1), (0, 3), (1, 1), (1, 3), (2, 1), (2, 3)]
probs = [0.3, 0.1, 0.1, 0.1, 0.1, 0.3]
rng = np.random.default_rng(5)
picked = rng.choice(len(cells), size=100000, p=probs)
x = np.array([cells[i][0] for i in picked])
y = np.array([cells[i][1] for i in picked])
print(f"sample of 100000 pairs: np.corrcoef gives {np.corrcoef(x, y)[0, 1]:.4f}")
print(f"after x -> 3x - 4:      np.corrcoef gives {np.corrcoef(3 * x - 4, y)[0, 1]:.4f}")
print(f"after x -> -x:          np.corrcoef gives {np.corrcoef(-x, y)[0, 1]:.4f}")

constant = np.full(100000, 7.0)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    value = np.corrcoef(constant, y)[0, 1]
print("correlation with a constant column:", value, "  warnings raised:", len(caught) > 0)
```
<!-- out:055-13 -->
```text
t =   0: E[(U - tV)^2] = A - 2tC + t^2 B = 4/5
t = 1/5: E[(U - tV)^2] = A - 2tC + t^2 B = 17/25
t = 2/5: E[(U - tV)^2] = A - 2tC + t^2 B = 16/25
t = 3/5: E[(U - tV)^2] = A - 2tC + t^2 B = 17/25
t =   1: E[(U - tV)^2] = A - 2tC + t^2 B = 1
smallest value A - C^2/B = 16/25   C^2 = 4/25   A*B = 4/5   bound holds: True
rho = 0.4472   1/sqrt(5) = 0.4472   rho^2 = 0.2000
sample of 100000 pairs: np.corrcoef gives 0.4459
after x -> 3x - 4:      np.corrcoef gives 0.4459
after x -> -x:          np.corrcoef gives -0.4459
correlation with a constant column: nan   warnings raised: True
```

Line by line:

- The first loop evaluates the quadratic `A − 2tC + t²B` at five values of `t`. Every value is positive and the smallest, `16/25`, is at `t = 2/5`.
- `C**2 <= A * B` is the bound as a comparison; it prints `True`.
- `math.sqrt(A)` accepts a `Fraction` and returns a float. `rho` is the model correlation, about `0.4472`.
- `rng.choice(len(cells), size=100000, p=probs)` draws 100000 cell positions (0 to 5), each with the probability listed in `probs`. This samples pairs from Table B.
- `x = np.array([cells[i][0] for i in picked])` collects the X value of each sampled cell; `cells[i]` is a pair and `[0]` takes its first entry.
- `np.corrcoef(x, y)` returns a 2-by-2 array of correlations; entry `[0, 1]` is the correlation of `x` with `y`. It is a **sample correlation**, computed from the 100000 pairs, so it is close to `0.4472` and not equal to it.
- The next two lines show the invariance: `3x − 4` gives the same correlation, and `−x` gives its negative.
- `np.full(100000, 7.0)` is an array of 100000 sevens. Its standard deviation is zero, so the correlation divides zero by zero. NumPy returns `nan` and issues a warning. The `with warnings.catch_warnings(record=True) as caught:` block collects the warning in the list `caught` so that the program can report it. `nan` means "not a number": the honest output for an undefined quantity.

**Picture.** Six panels of 300 sampled points each. The title of each of the first five panels gives the model correlation and the sample correlation of its points; the title of the sixth gives its curve and its sample correlation. Look at them in order. At −1.0 every point lies on one falling line. At −0.6 the cloud is a falling oval. At 0.0 it is a round cloud with no direction. At +0.6 it is a rising oval, and at +1.0 a rising line. Then look at the last panel, drawn with square markers: every point lies exactly on the curve `y = x² − 1`, so y is completely determined by x, and yet the sample correlation is close to zero, because a rising straight line fits the curve no better than a falling one. Conclude: correlation tells you how close the cloud is to one straight line and which way the line slopes. Correlation can miss curved dependence, as in this symmetric parabola. Other curved relations can have large nonzero correlation. With X uniform on `0, 1, 2` and `Y = X²`, the means are 1 and `5/3`, the variances are `2/3` and `26/9`, and `Cov(X,Y) = 3 − 5/3 = 4/3`. Therefore `ρ² = (4/3)²/[(2/3)(26/9)] = 12/13` and `ρ ≈ 0.96077` (five decimal places kept), although the three points are not collinear.

![Six scatter plots: model correlations minus 1, minus 0.6, 0, plus 0.6 and plus 1 shown as a falling line, a falling oval, a round cloud, a rising oval and a rising line, and a sixth panel where the points lie on a parabola and the sample correlation is near zero](../../figures/055_correlation_panels.png)

**Common mistake.** Reporting a correlation of 0 for a constant column, or letting a `nan` pass silently into a table of results. The output above shows what the library does: `nan`, with a warning. Code that replaces `nan` by 0 (for example with `np.nan_to_num`) turns "undefined" into "no linear association", which is a different claim. How to notice: check the standard deviation of each column before correlating. The repair: report the correlation as undefined for that column, and say why.

**Why a researcher cares.** Correlations are reported throughout machine-learning evaluation: between an automatic metric and human judgements, between a model's confidence and its correctness, between the activations of two units. Three checks follow from this section. The number is unit-free, so it can be compared across metrics with different scales. A value near 0 rules out a straight-line relation only. And `ρ²`, not `ρ`, is the fraction of variance accounted for: Table B's correlation, about 0.45 (exactly `1/sqrt(5)`, so `ρ² = 1/5`), leaves `1 − 1/5 = 4/5` of the variance unexplained.

## Zero correlation does not establish independence

Let X be uniform on {−1,0,1}, and let Y=X². Symmetry gives E[X]=0, while E[Y]=2/3. Since XY=X³ also averages to zero, Cov(X,Y)=0. Their variances are `Var(X)=2/3` and `Var(Y)=2/3−(2/3)²=2/9`, both positive, so correlation is zero.

Yet Y is determined by X. In particular, P(Y=0)=1/3 but P(Y=0|X=0)=1. Equivalently the joint probability P(X=0,Y=0)=1/3 differs from the product 1/9. They are dependent. Covariance detects a particular centered linear association, not every possible pattern of dependence.

This example also limits interpretation of data summaries. A sample correlation of zero does not establish that the model's correlation is zero, and even model correlation zero does not establish independence. A statistical argument about the first inference would require a sampling model and uncertainty analysis; the second inference is mathematically false in general.

### Step by step: zero covariance with complete dependence

This part works the original example in full: every expectation term by term, then the test of independence from lesson 052.

**Say it aloud.** Say the two statements separately, because they are different claims. "X and Y are uncorrelated" means `Cov(X,Y) = 0`: one number computed from the joint table is zero. "X and Y are independent" means `P(X=x, Y=y) = P(X=x) P(Y=y)` for every pair of values: every cell of the joint table is the product of its margins. Independence implies uncorrelated (given finite second moments). The reverse implication is false. Do not say "uncorrelated, so unrelated".

**How to think about it.** To show that an implication is false, one counterexample is enough. Look for the smallest one: a variable `X` that is symmetric around zero, and `Y = X²`. Y is a function of X, which is as dependent as two variables can be; yet the positive and negative values of X pull the covariance in opposite directions and cancel. Ask "which way would a straight line through these points slope?" When the answer is "neither way", the covariance is zero whatever else is going on.

**By hand, every step.** X takes −1, 0, 1 with probability 1/3 each, and `Y = X²`.

1. The values of Y: `(−1)² = 1`, `0² = 0`, `1² = 1`. So the pair `(X, Y)` takes the values `(−1, 1)`, `(0, 0)`, `(1, 1)`, each with probability 1/3.
2. `E[X] = (−1)(1/3) + 0(1/3) + 1(1/3) = 0`.
3. `E[Y] = 1(1/3) + 0(1/3) + 1(1/3) = 2/3`.
4. `E[XY]`: the products `x × y` are `(−1)(1) = −1`, `0 × 0 = 0`, `1 × 1 = 1`. So `E[XY] = (−1)(1/3) + 0 + 1(1/3) = 0`.
5. `Cov(X, Y) = E[XY] − E[X]E[Y] = 0 − 0 × 2/3 = 0`. (Shortcut formula.)
6. `Var(X) = E[X²] − 0² = E[Y] = 2/3`. (Here `X² = Y`.) It is positive.
7. `Var(Y) = E[Y²] − (2/3)²`. `Y² = Y` because Y is 0 or 1, so `E[Y²] = 2/3`. `Var(Y) = 2/3 − 4/9 = 6/9 − 4/9 = 2/9`. It is positive.
8. Both variances are positive, so the correlation is defined: `ρ = 0/(σ_X σ_Y) = 0`.
9. Test independence at one cell. `P(X=0, Y=0) = 1/3` (the pair `(0,0)` has probability 1/3). `P(X=0) = 1/3`. `P(Y=0) = 1/3` (Y is 0 only when X is 0). The product is `1/3 × 1/3 = 1/9`.
10. `1/3 ≠ 1/9`. One cell fails the product rule, so X and Y are not independent.

Check by a different route, with conditional probability (lesson 052): `P(Y=0 | X=0) = P(X=0, Y=0)/P(X=0) = (1/3)/(1/3) = 1`, while `P(Y=0) = 1/3`. Learning that X is 0 changes the probability that Y is 0 from 1/3 to 1. That is dependence.

**In Python, line by line.**

<!-- run:055-14 -->
```python
from fractions import Fraction as F

joint = {(x, x**2): F(1, 3) for x in [-1, 0, 1]}
print("cells:", {cell: str(p) for cell, p in joint.items()})

e_x = sum(x * p for (x, y), p in joint.items())
e_y = sum(y * p for (x, y), p in joint.items())
e_xy = sum(x * y * p for (x, y), p in joint.items())
print("E[X] =", e_x, "  E[Y] =", e_y, "  E[XY] =", e_xy, "  Cov =", e_xy - e_x * e_y)

p_x, p_y = {}, {}
for (x, y), p in joint.items():
    p_x[x] = p_x.get(x, 0) + p
    p_y[y] = p_y.get(y, 0) + p

print("cell      joint   product of margins   equal?")
for x in sorted(p_x):
    for y in sorted(p_y):
        cell = joint.get((x, y), F(0))
        product = p_x[x] * p_y[y]
        print(f"({x:2d}, {y})   {str(cell):>5}   {str(product):>18}   {cell == product}")
```
<!-- out:055-14 -->
```text
cells: {(-1, 1): '1/3', (0, 0): '1/3', (1, 1): '1/3'}
E[X] = 0   E[Y] = 2/3   E[XY] = 0   Cov = 0
cell      joint   product of margins   equal?
(-1, 0)       0                  1/9   False
(-1, 1)     1/3                  2/9   False
( 0, 0)     1/3                  1/9   False
( 0, 1)       0                  2/9   False
( 1, 0)       0                  1/9   False
( 1, 1)     1/3                  2/9   False
```

Line by line:

- `joint = {(x, x**2): F(1, 3) for x in [-1, 0, 1]}` builds the three cells: the key is the pair `(x, x²)`.
- The three sums are `E[X]`, `E[Y]` and `E[XY]`; the covariance printed is `0`.
- The loop builds the two marginals, as in snippet 055-06.
- The nested loops visit all `3 × 2 = 6` combinations of an X value with a Y value, including the three that never occur. `joint.get((x, y), F(0))` returns the cell's probability, or 0 for a combination that is not in the table.
- Read the last column: it says `False` on every row. Independence needs `True` on every row; here no cell is the product of its margins.

**Common mistake.** Concluding "no relationship" from a correlation near zero. The table above is the exact version; the sixth panel of the correlation figure is the sampled version, where the sample correlation of points on a parabola is near zero. How to notice: plot the points. A correlation is a one-number summary of a picture, and the picture can show a curve, clusters or a single extreme point that the number hides. The repair: say "no linear association was found", and look at the scatter plot or at a measure of dependence that is not restricted to straight lines.

**Why a researcher cares.** Two real cases. First, the dot-product derivation in Fact S needed the terms `q_i k_i` to be uncorrelated, and it obtained that from independence; the reverse direction is never available, so "these activations are uncorrelated" does not license a later step that needs independence. Second, a learned representation can carry information about a property in a form that no straight-line readout finds; a correlation of zero between one unit and a label says only that a straight-line fit from that one unit fails.

## Covariance matrices are positive semidefinite

For a vector X=(X₁,…,X_d) with finite coordinate second moments, its **covariance matrix** has entries `Σ_jk=Cov(X_j,X_k)`. Here capital sigma Σ names a matrix; a summation sign with indices names an operation. The matrix is symmetric because covariance is symmetric.

For any real coefficient vector c, expand the quadratic form using bilinearity:

`cᵀΣc=Σ_j Σ_k c_j c_k Cov(X_j,X_k)=Var(Σ_j c_j X_j)≥0`.

Therefore Σ is **positive semidefinite**, or PSD. It need not be positive definite. If Z has variance one and X=(Z,2Z), then `Σ=[[1,2],[2,4]]`. The nonzero vector c=(2,−1) produces the constant zero combination, so cᵀΣc=0. Singularity reflects a direction with zero random spread; it does not invalidate the covariance matrix.

The formula assumes numerical coordinates and their stated units. If different coordinates have different physical units, coefficients in a meaningful linear combination must compensate appropriately. An unqualified geometric comparison of mixed-unit coordinates is not justified merely by writing a matrix.

### Step by step: the covariance matrix and why it is positive semidefinite

This part builds a covariance matrix from Table B, evaluates its quadratic form by hand, and follows the proof that the result is a variance and so cannot be negative.

**Say it aloud.** Read `Σ_jk = Cov(X_j, X_k)` as "sigma sub j k equals the covariance of X j and X k". Here capital sigma is the name of a matrix (a grid of numbers, lesson 023); it is not a summation sign. Say "the covariance matrix sigma" to keep them apart. Read `cᵀΣc` as "c transpose sigma c". By meaning: "the variance of the combination c one X one plus c two X two and so on". Read "Σ is positive semidefinite" as "sigma is positive semidefinite", and by meaning as "c transpose sigma c is at least zero for every vector c". Say "PSD" as three letters. Do not say "positive" alone: a positive semidefinite matrix may have negative entries, and a matrix whose entries are all positive may fail to be positive semidefinite (an example is below).

**How to think about it.** Ask these questions in order.

1. *What kind of object is it?* A square grid with one row and one column per variable. The entry in row `j`, column `k` is the covariance of variable `j` with variable `k`. The diagonal entries are variances, because `Cov(X_j, X_j) = Var(X_j)`.
2. *Why is it symmetric?* `Cov(X_j, X_k) = Cov(X_k, X_j)`, so the entry in row `j`, column `k` equals the entry in row `k`, column `j`.
3. *What does `cᵀΣc` compute?* The grid of pairs from Fact S, with weights: it adds `c_j c_k Cov(X_j, X_k)` over all cells. By bilinearity that total is `Cov(Σ_j c_j X_j, Σ_k c_k X_k)`, the variance of one combined variable.
4. *Why can it not be negative?* Because it is a variance, and a variance is an average of squares.
5. *When is it exactly zero for a nonzero coefficient vector `c`?* When the combination `Σ_j c_j X_j` is constant almost surely: there is a direction in which the random vector does not vary at all. Then the matrix is **singular** (it sends a nonzero vector to zero, lesson 025) and is semidefinite without being definite. The step from "`cᵀΣc = 0`" to "`Σc = 0`" needs a reason, because for a general matrix it is false: `M = [[1, 0], [0, −1]]` is invertible and yet `(1, 1)ᵀ M (1, 1) = 1 − 1 = 0`. For a covariance matrix the reason is this. Entry `k` of the vector `Σc` is `(Σc)_k = Σ_j Σ_kj c_j = Σ_j c_j Cov(X_k, X_j)` (definition of the matrix-vector product, then of the entries), which by bilinearity is `Cov(X_k, Σ_j c_j X_j)`. The combination `Σ_j c_j X_j` is constant almost surely, so its deviation from its mean is 0 with probability one, every product of deviations in the covariance is 0 with probability one, and its covariance with every variable is 0. So every entry of `Σc` is 0. A nonzero `c` with `Σc = 0` is exactly what singular means. The zero coefficient vector gives a constant combination for every matrix, including the identity, so it cannot establish singularity.
6. *What is it not saying?* It does not say the entries are positive, and it does not describe dependence beyond pairwise covariances.

**By hand, every step.** The covariance matrix of the pair `(X, Y)` of Table B. From earlier parts: `Var(X) = 4/5`, `Var(Y) = 1`, `Cov(X, Y) = 2/5`.

```text
Σ = [ 4/5  2/5 ]
    [ 2/5   1  ]
```

For a vector `c = (c₁, c₂)`, the quadratic form written out (lesson 028) is `cᵀΣc = c₁²(4/5) + c₁c₂(2/5) + c₂c₁(2/5) + c₂²(1) = (4/5)c₁² + (4/5)c₁c₂ + c₂²`.

1. `c = (1, 1)`: `4/5 + 4/5 + 1 = 13/5`. This is `Var(X + Y)`, computed three ways already.
2. `c = (1, −1)`: `4/5 − 4/5 + 1 = 1`. This is `Var(X − Y)`.
3. `c = (3, 0)`: `(4/5)(9) + 0 + 0 = 36/5`. This is `Var(3X) = 9 × 4/5`.
4. `c = (2, −1)`, the vector used below for the singular example: `(4/5)(2²) + (4/5)(2)(−1) + (−1)² = 16/5 − 8/5 + 5/5 = 13/5`. This is `Var(2X − Y)`. For Table B this direction is not special.
5. Every one of these is a variance of a combination, and every one is at least zero.

The proof, slowed down. To show: `cᵀΣc ≥ 0` for every real vector `c`.

1. `cᵀΣc = Σ_j Σ_k c_j Σ_jk c_k`. (Definition of the matrix products: a row vector times a matrix times a column vector is the sum over all cells of coefficient × entry × coefficient.)
2. `= Σ_j Σ_k c_j c_k Cov(X_j, X_k)`. (Definition of the entries.)
3. `= Σ_j Σ_k Cov(c_j X_j, c_k X_k)`. (A constant factor moves into each slot of a covariance.)
4. `= Cov(Σ_j c_j X_j, Σ_k c_k X_k)`. (Bilinearity, read from right to left: the double sum of covariances is the covariance of the two sums.)
5. `= Var(Σ_j c_j X_j)`. (The two slots hold the same variable; the covariance of a variable with itself is its variance.)
6. `≥ 0`. (A variance is an expectation of a square.)

The singular example of the original text. Let Z have variance 1 and let the vector be `(Z, 2Z)`.

1. `Var(Z) = 1`. `Var(2Z) = 2² × 1 = 4`. `Cov(Z, 2Z) = 2 Cov(Z, Z) = 2`. So `Σ = [[1, 2], [2, 4]]`.
2. `c = (2, −1)`: `cᵀΣc = (2)(2)(1) + (2)(−1)(2) + (−1)(2)(2) + (−1)(−1)(4) = 4 − 4 − 4 + 4 = 0`.
3. Check directly: the combination is `2 × Z + (−1) × 2Z = 2Z − 2Z = 0`, a constant, with variance 0.

A matrix that is symmetric with positive entries and is not a covariance matrix: `M = [[1, 2], [2, 1]]`.

1. `c = (1, −1)`: `cᵀMc = (1)(1)(1) + (1)(−1)(2) + (−1)(1)(2) + (−1)(−1)(1) = 1 − 2 − 2 + 1 = −2`.
2. If `M` were the covariance matrix of `(X₁, X₂)`, this would say `Var(X₁ − X₂) = −2`. No variance is negative, so no pair of random variables has this covariance matrix.
3. The same conclusion from the bound of the previous section: it would need `Cov² = 4 ≤ Var(X₁)Var(X₂) = 1`, which is false.

**Picture.** The horizontal axis is the direction of a coefficient vector of length one, `c = (cos θ, sin θ)`, given by its angle in degrees. The axis stops at 180 degrees because turning `c` by 180 degrees gives `−c`, and `(−c)ᵀS(−c) = (−1)(−1)cᵀSc = cᵀSc`: every value from 180 to 360 degrees repeats a value from 0 to 180. The vertical axis is `cᵀSc` for three symmetric matrices. The solid line belongs to a positive definite matrix: it stays above zero for every direction. The dashed line belongs to `[[1, 2], [2, 4]]`: it comes down to touch zero at one angle and never crosses. To find the touching angle, expand the quadratic form: `cos²θ + 4cos θ sin θ + 4sin²θ = (cos θ + 2sin θ)²`. It is zero exactly when `cos θ + 2sin θ = 0`. Here `cos θ ≠ 0` (otherwise the unit vector has `sin θ = ±1` and the equation fails), so divide by `cos θ` to get `1 + 2tan θ = 0`, then `tan θ = −1/2`. In the plotted interval from 0 to 180 degrees, `θ = 180° − arctan(1/2) ≈ 153.435°` (three decimal places kept). This is about 153.4 degrees, where `cos θ = −2/sqrt(5) ≈ −0.894` and `sin θ = 1/sqrt(5) ≈ 0.447` (three digits kept), the direction of `(−2, 1)`; that vector is `−1` times the `(2, −1)` of the hand calculation, so it gives the same value 0. The dotted line belongs to `[[1, 2], [2, 1]]`: it dips into the shaded region below zero, lowest at 135 degrees, the direction of `(−1, 1)`, which is `−1` times the `(1, −1)` of the hand calculation; there the unit vector `(−1/sqrt(2), 1/sqrt(2))` gives `(1 − 2 − 2 + 1)/2 = −1`, the bottom of the curve. Conclude: a covariance matrix is one whose curve never enters the shaded region; touching zero is allowed and marks a direction with no random spread.

![The quadratic form of three symmetric matrices plotted against the angle of a unit coefficient vector: one curve stays positive, one touches zero at a single angle, and one dips below zero into a shaded forbidden region](../../figures/055_direction_variance.png)

**In Python, line by line.**

<!-- run:055-15 -->
```python
from fractions import Fraction as F

import numpy as np


def quadratic_form(c, S):
    return sum(c[j] * S[j][k] * c[k] for j in range(len(c)) for k in range(len(c)))


table_b = [[F(4, 5), F(2, 5)], [F(2, 5), F(1)]]
for c in [(1, 1), (1, -1), (3, 0), (2, -1)]:
    print(f"Table B, c = {c}: c^T S c = {quadratic_form(c, table_b)}")
print("(Z, 2Z),  c = (2, -1):", quadratic_form((2, -1), [[1, 2], [2, 4]]))
print("[[1,2],[2,1]], c = (1, -1):", quadratic_form((1, -1), [[1, 2], [2, 1]]))

for name, S in [("Table B      ", [[0.8, 0.4], [0.4, 1.0]]), ("(Z, 2Z)      ", [[1, 2], [2, 4]]), ("[[1,2],[2,1]]", [[1, 2], [2, 1]])]:
    print(name, "eigenvalues:", np.round(np.linalg.eigvalsh(np.array(S, dtype=float)), 4))

rng = np.random.default_rng(8)
z = rng.standard_normal(1000)
data = np.column_stack([z, 2 * z, rng.standard_normal(1000)])
print("data shape:", data.shape)
print("np.cov(data) shape:              ", np.cov(data).shape)
print("np.cov(data, rowvar=False) shape:", np.cov(data, rowvar=False).shape)
print(np.round(np.cov(data, rowvar=False), 3))
```
<!-- out:055-15 -->
```text
Table B, c = (1, 1): c^T S c = 13/5
Table B, c = (1, -1): c^T S c = 1
Table B, c = (3, 0): c^T S c = 36/5
Table B, c = (2, -1): c^T S c = 13/5
(Z, 2Z),  c = (2, -1): 0
[[1,2],[2,1]], c = (1, -1): -2
Table B       eigenvalues: [0.4877 1.3123]
(Z, 2Z)       eigenvalues: [0. 5.]
[[1,2],[2,1]] eigenvalues: [-1.  3.]
data shape: (1000, 3)
np.cov(data) shape:               (1000, 1000)
np.cov(data, rowvar=False) shape: (3, 3)
[[ 1.03   2.06  -0.04 ]
 [ 2.06   4.119 -0.081]
 [-0.04  -0.081  1.034]]
```

Line by line:

- `quadratic_form(c, S)` is step 1 of the proof as code: for every pair of positions `j`, `k`, multiply `c[j]`, the matrix entry `S[j][k]` and `c[k]`, and add. `S[j][k]` indexes a list of lists: row `j`, then column `k`.
- The first loop prints the four hand values for Table B (steps 1 to 4 of the hand calculation): `13/5`, `1`, `36/5` and, for `c = (2, −1)`, `13/5` again.
- The next two lines print `0` for the singular example and `−2` for the matrix that is not a covariance matrix.
- `np.linalg.eigvalsh` returns the **eigenvalues** of a symmetric matrix (lesson 028). A symmetric matrix is positive semidefinite exactly when none of its eigenvalues is negative. Table B has two positive eigenvalues; `(Z, 2Z)` has the eigenvalues 0 and 5; the third matrix has the eigenvalue −1, which is the failure. `np.round(..., 4)` rounds for printing; the 0 may print as `0.` or `-0.`, which are the same number.
- `np.column_stack([...])` places three arrays of length 1000 side by side as the columns of an array with shape `(1000, 3)`: 1000 observations of 3 variables. The second column is exactly twice the first.
- `np.cov(data)` has shape `(1000, 1000)`: by default NumPy treats each row as a variable. `np.cov(data, rowvar=False)` treats each column as a variable and returns the 3-by-3 matrix that was meant. In it, the top-left 2-by-2 block has the pattern `v, 2v, 2v, 4v`, the sampled version of `[[1, 2], [2, 4]]`.

**Common mistake.** Calling `np.cov(data)` on an array with observations in rows. The output above shows the symptom: a 1000-by-1000 matrix where a 3-by-3 was expected. No error is raised, and later code may run for a long time or exhaust memory on real data. How to notice: print the shape of every covariance matrix; it must be (number of variables) by (number of variables). The repair: `np.cov(data, rowvar=False)`, or pass `data.T`.

**Why a researcher cares.** Covariance matrices of activations, gradients and embeddings are everyday objects: principal component analysis diagonalises one, whitening divides by its square root, and a multivariate normal distribution is specified by one. Each of these needs positive semidefiniteness. A matrix assembled entry by entry from separate estimates (for example, correlations computed on different subsets of the data) can fail it, and then a square root or a sampling routine fails or returns complex numbers. A singular covariance matrix is not an error: in a Transformer, layer normalisation subtracts the mean of each activation vector, so the coordinates of the normalised vector (before the layer's learned scale and shift are applied) add to zero. Their sum, the combination with `c = (1, …, 1)`, is a constant, so `cᵀΣc = 0` for that `c`: the covariance matrix of the output is singular. The main tutorial's [Chapter 8, section 8.10](../../../tutorial/08_math_deep_dive.md) states the matching fact about the layer's Jacobian: it "removes the mean direction exactly".

## A realized data summary is not a population moment

For observed numbers x₁,…,x_m, their arithmetic mean `bar_x=(1/m)Σ_i x_i` is now one number. Giving each observation weight 1/m defines an empirical distribution. Its variance is

`v_emp=(1/m)Σ_i (x_i−bar_x)²`.

This is the exact variance of that empirical distribution. It needs no claim that the data are iid or representative. If observations are `(1,2,4)`, their mean is 7/3 and their centered squared sum is 14/3, giving empirical variance 14/9.

A different quantity, traditionally called the **sample variance**, uses `s²=(1/(m−1))Σ_i (x_i−bar_x)²` for m≥2. For the same record it is 7/3. Which denominator to use depends on the defined target: the empirical distribution's variance or an estimator designed for a model parameter. There is no universal instruction to replace every variance denominator by m−1.

### Step by step: summarising one list of numbers

Up to here every variance belonged to a model: a table of values and probabilities. This part computes the two summaries of a list of observed numbers, and shows which library function computes which.

**Say it aloud.** Read `bar_x = (1/m)Σ_i x_i` as "x bar equals one over m times the sum over i of x sub i"; by meaning, "the arithmetic mean of the m observations". Lower-case `x_i` are numbers already observed. Read `v_emp = (1/m)Σ_i (x_i − bar_x)²` as "v emp equals one over m times the sum of the squared deviations from x bar"; by meaning, "the variance of the empirical distribution". Read `s² = (1/(m−1))Σ_i (x_i − bar_x)²` as "s squared equals one over m minus one times the sum of the squared deviations"; by meaning, "the sample variance". When you report a number, say which one it is: "variance, dividing by m" or "variance, dividing by m minus one". Do not say "the variance of the data" and leave the denominator unstated.

**How to think about it.** Ask these questions in order.

1. *What kind of object is the list?* Fixed numbers. Nothing is random any more.
2. *What is the empirical distribution?* The probability table that puts weight `1/m` on each observation. It is a real probability table, so everything in the first part of this lesson applies to it, and `v_emp` is its variance exactly, by the definition.
3. *What is `s²` then?* The same sum of squared deviations with a different divisor. It is not the variance of the empirical distribution. It is the value of an estimator that is designed for a different target: the variance of a model from which the observations are assumed to be independent draws. The next section derives why `m − 1` is the right divisor for that target.
4. *How are the two related?* `s² = v_emp × m/(m − 1)`. For `m = 3` the factor is `3/2`; for `m = 1000` it is `1000/999 ≈ 1.001` (four significant digits kept).
5. *What would break it?* `m = 0` for either; `m = 1` for `s²` (division by zero).

**By hand, every step.** The record `(1, 2, 4)`, so `m = 3`.

1. Sum: `1 + 2 + 4 = 7`. Mean: `bar_x = 7/3`.
2. Deviations, in thirds: `1 − 7/3 = 3/3 − 7/3 = −4/3`; `2 − 7/3 = 6/3 − 7/3 = −1/3`; `4 − 7/3 = 12/3 − 7/3 = 5/3`.
3. Check: the deviations add to zero. `−4/3 − 1/3 + 5/3 = 0`. (Deviations from the arithmetic mean always add to zero.)
4. Squares: `16/9`, `1/9`, `25/9`.
5. Sum of squares: `(16 + 1 + 25)/9 = 42/9 = 14/3`.
6. Divide by `m = 3`: `v_emp = (14/3)/3 = 14/9 ≈ 1.556`.
7. Divide by `m − 1 = 2`: `s² = (14/3)/2 = 14/6 = 7/3 ≈ 2.333`.
8. Check the relation: `v_emp × m/(m−1) = 14/9 × 3/2 = 42/18 = 7/3`.

Compare with Table A at the top of the lesson: it has the same three values, with probabilities `1/4, 1/2, 1/4`, and variance `19/16`. The empirical distribution of the record has probabilities `1/3, 1/3, 1/3` and variance `14/9`. Same values, different weights, different variance: a variance always belongs to a table of weights.

**In Python, line by line.** Three libraries, two denominators.

<!-- run:055-16 -->
```python
import statistics
from fractions import Fraction as F

import numpy as np

record = [F(1), F(2), F(4)]
m = len(record)
mean = sum(record) / m
centred_sum = sum((x - mean)**2 for x in record)
print("mean", mean, "  centred sum of squares", centred_sum)
print("divide by m:    ", centred_sum / m)
print("divide by m - 1:", centred_sum / (m - 1))

print("statistics.pvariance:", statistics.pvariance(record))
print("statistics.variance: ", statistics.variance(record))

array = np.array([1.0, 2.0, 4.0])
print("np.var(array):        ", round(float(np.var(array)), 6))
print("np.var(array, ddof=1):", round(float(np.var(array, ddof=1)), 6))
print("np.cov(array):        ", round(float(np.cov(array)), 6))

try:
    statistics.variance([F(5)])
except statistics.StatisticsError as error:
    print("one observation:", type(error).__name__, "-", error)
```
<!-- out:055-16 -->
```text
mean 7/3   centred sum of squares 14/3
divide by m:     14/9
divide by m - 1: 7/3
statistics.pvariance: 14/9
statistics.variance:  7/3
np.var(array):         1.555556
np.var(array, ddof=1): 2.333333
np.cov(array):         2.333333
one observation: StatisticsError - variance requires at least two data points
```

Line by line:

- The first block repeats the hand calculation with exact fractions: `7/3`, `14/3`, then `14/9` and `7/3`.
- `statistics.pvariance` is the standard library's "population variance": it divides by `m`. `statistics.variance` is its "sample variance": it divides by `m − 1`. Both accept fractions and return exact fractions.
- `np.var(array)` divides by `m`. `np.var(array, ddof=1)` divides by `m − 1`; `ddof` stands for "delta degrees of freedom", the number subtracted from `m` in the divisor.
- `np.cov(array)` divides by `m − 1` by default. So within one library, `np.var` and `np.cov` use different default denominators.
- `float(...)` converts NumPy's number type to a plain Python float, and `round(..., 6)` keeps six decimal places for printing.
- The `try` block asks for the sample variance of one observation. The library raises a `StatisticsError`; the `except` line catches it and prints its type and message. One observation is insufficient for the `m − 1` sample-variance formula. This does not imply that it contains no information about model spread: if the model mean μ is known, `(X − μ)²` is an unbiased variance estimator because its expectation is `σ²`. The next section explains the known-mean case.

**Common mistake.** Comparing two variances that were computed with different denominators. The output above shows the gap for three observations: `1.555556` against `2.333333`, a factor of `3/2`. PyTorch's `torch.var` divides by `m − 1` by default (its `correction` argument defaults to 1), while `np.var` divides by `m`. So the same three numbers give 2.33 in one library and 1.56 in the other. How to notice: a variance that changes when code is ported between libraries, by a factor close to 1 for large `m`. The repair: pass the denominator explicitly every time (`ddof=` in NumPy, `correction=` in PyTorch) and state it in the report.

**Why a researcher cares.** Results tables report "mean ± standard deviation over seeds", often with three or five seeds. With `m = 3` the two denominators differ by the factor `sqrt(3/2) ≈ 1.22` in the standard deviation, which is enough to change whether two error bars overlap. A reader cannot interpret the number without knowing the denominator, and a writer who does not know which one the code used cannot say. The main tutorial treats this in [Math foundations 4, section 22, "Estimation, bias and n−1"](../../../tutorial/00_math_foundations_4_probability_statistics_information.md).

## Derive the m−1 correction under a sampling model

Return to random variables X₁,…,X_m under the iid finite-variance model, with m≥2. Define the random estimator `S²=(1/(m−1))Σ_i (X_i−bar_X)²`. A **statistic** is a function of observations; an **estimator** is a statistic used to estimate a model quantity. Before data arrive it is random; afterward it has one realized value.

The following identity holds for each possible sample:

```text
Σ_i (X_i−bar_X)²
 = Σ_i (X_i−μ)² − m(bar_X−μ)².
```

To derive it, write X_i−μ=(X_i−bar_X)+(bar_X−μ), square, and sum. The cross term vanishes because `Σ_i(X_i−bar_X)=0`. The remaining repeated constant square occurs m times. Now take expectations. Each term in the first sum has expectation σ²; the last expectation is `m Var(bar_X)=σ²`, since E[bar_X]=μ. Hence

`E[Σ_i (X_i−bar_X)²]=mσ²−σ²=(m−1)σ²`,

and therefore `E[S²]=σ²`.

This property is **unbiasedness**: the estimator's model expectation equals its target. The denominator change is often called **Bessel's correction**. The derivation states why it works and which assumptions support it. Unbiasedness does not mean every realized estimate equals σ², is closest to σ², or supplies an uncertainty interval. It does not imply that sqrt(S²) is an unbiased standard-deviation estimator, because expectation does not generally commute with a square root.

Using denominator m after estimating the center from these same observations gives expectation `(m−1)σ²/m`. If the true mean μ were known and used instead, `(1/m)Σ_i(X_i−μ)²` would already have expectation σ². Estimating the center changes the identity. For m=1 the centered empirical variance is zero, while the m−1 estimator is undefined; one observation does not reveal a population variance of zero. Dependent or differently centered observations also require new calculations rather than automatic reuse of the iid result.

### Step by step: where the m − 1 comes from

This part checks the samplewise identity on numbers, derives it one step at a time, lists every possible sample of a tiny model to see the average of each divisor, and then follows the expectation argument.

#### Idea 1: the samplewise identity

**Say it aloud.** Read `Σ_i (X_i − bar_X)² = Σ_i (X_i − μ)² − m(bar_X − μ)²` as "the sum of squared deviations from the sample mean equals the sum of squared deviations from mu, minus m times the squared distance from the sample mean to mu". By meaning: "measuring spread around the sample's own mean always gives a smaller total than measuring it around the true mean, and the shortfall is m times the squared error of the sample mean".

**How to think about it.** This is an algebraic identity: it holds for any numbers `X₁, …, X_m` and any number `μ`, with no probability in it. It is the squared-error decomposition from the first section (`E[(X−a)²] = Var(X) + (μ−a)²`) applied to the empirical distribution, with the guess `a = μ`. The sample mean is the centre that makes the sum of squares smallest; any other centre, including the true mean `μ`, gives a larger sum. That is the whole reason a correction is needed: by centring on `bar_X`, the calculation uses the best-fitting centre for this particular sample and so understates the spread around the true centre.

**By hand, every step.** Numbers first: the record `(1, 2, 4)` with `bar_x = 7/3`, and suppose the true mean is `μ = 2`.

1. Left side: `Σ_i (x_i − bar_x)² = 14/3`. (Computed in the previous part.)
2. Deviations from `μ = 2`: `1 − 2 = −1`, `2 − 2 = 0`, `4 − 2 = 2`. Squares: `1, 0, 4`. Sum: `5`.
3. `bar_x − μ = 7/3 − 2 = 1/3`. Squared: `1/9`. Times `m = 3`: `3/9 = 1/3`.
4. Right side: `5 − 1/3 = 15/3 − 1/3 = 14/3`. The two sides agree.

The derivation. To show: `Σ_i (X_i − μ)² = Σ_i (X_i − bar_X)² + m(bar_X − μ)²`, which is the identity with one term moved across.

1. `X_i − μ = (X_i − bar_X) + (bar_X − μ)`. (Add and subtract `bar_X`.)
2. `(X_i − μ)² = (X_i − bar_X)² + 2(X_i − bar_X)(bar_X − μ) + (bar_X − μ)²`. (Expand the square.)
3. Sum over `i` from 1 to `m`: `Σ_i (X_i − μ)² = Σ_i (X_i − bar_X)² + 2(bar_X − μ) Σ_i (X_i − bar_X) + Σ_i (bar_X − μ)²`. (The factor `2(bar_X − μ)` does not depend on `i`, so it moves outside the sum.)
4. `Σ_i (X_i − bar_X) = Σ_i X_i − m·bar_X = m·bar_X − m·bar_X = 0`. (Definition of the sample mean: `Σ_i X_i = m·bar_X`. So the middle term is zero.)
5. `Σ_i (bar_X − μ)² = m(bar_X − μ)²`. (The same number added `m` times.)
6. `Σ_i (X_i − μ)² = Σ_i (X_i − bar_X)² + m(bar_X − μ)²`. (Steps 3, 4, 5.) Subtract `m(bar_X − μ)²` from both sides to get the form in the text.

#### Idea 2: taking expectations

**Say it aloud.** Read `E[S²] = σ²` as "the expectation of S squared equals sigma squared", and by meaning as "S squared is an unbiased estimator of the model variance: averaged over all the samples the model could produce, it equals the target". Capital `S²` is the random estimator, before the data are seen; lower-case `s²` is its value on one observed sample. Do not say "s squared is the true variance" or "dividing by m minus one makes this sample's variance correct": unbiasedness is a statement about the average over all possible samples, not about any one of them.

**How to think about it.** Now probability enters. What is random? The sample `X₁, …, X_m`, drawn independently from one model with mean `μ` and variance `σ²`. What is the target? The fixed number `σ²`. What is being asked? Whether the average of the estimator over all possible samples equals the target. Three facts are needed, all from earlier in this lesson: `E[(X_i − μ)²] = σ²` (definition of variance), `E[bar_X] = μ`, and `Var(bar_X) = σ²/m` (Fact M, which is where independence is used).

**By hand, every step.**

1. Take the expectation of both sides of the identity: `E[Σ_i (X_i − bar_X)²] = E[Σ_i (X_i − μ)²] − m E[(bar_X − μ)²]`. (Linearity.)
2. `E[Σ_i (X_i − μ)²] = Σ_i E[(X_i − μ)²] = mσ²`. (Linearity; each term is the variance `σ²`, by identical distribution.)
3. `E[(bar_X − μ)²] = Var(bar_X)`. (Definition of variance, because `E[bar_X] = μ`.)
4. `Var(bar_X) = σ²/m`. (Fact M; uses independence.)
5. `E[Σ_i (X_i − bar_X)²] = mσ² − m(σ²/m) = mσ² − σ² = (m − 1)σ²`. (Substitute; cancel `m`.)
6. Divide by `m − 1`: `E[S²] = σ²`. Divide by `m` instead: the expectation is `(m − 1)σ²/m`, which is smaller than `σ²`.

Now a complete example small enough to list. The model: a fair coin recorded as 0 or 1, so `μ = 1/2` and `σ² = 1/2 − 1/4 = 1/4`. Samples of size `m = 2`: four equally likely samples.

| sample | `bar_x` | sum of squared deviations from `bar_x` | divided by `m = 2` | divided by `m − 1 = 1` |
|---|---|---|---|---|
| (0, 0) | 0 | 0 | 0 | 0 |
| (0, 1) | 1/2 | 1/4 + 1/4 = 1/2 | 1/4 | 1/2 |
| (1, 0) | 1/2 | 1/4 + 1/4 = 1/2 | 1/4 | 1/2 |
| (1, 1) | 1 | 0 | 0 | 0 |
| average over the four samples | 1/2 | 1/4 | 1/8 | 1/4 |

1. The average of the sums of squares is `(0 + 1/2 + 1/2 + 0)/4 = 1/4`. The formula `(m − 1)σ² = 1 × 1/4` agrees.
2. Dividing by `m`: the average is `1/8`, half the true variance `1/4`. The formula `(m − 1)σ²/m = (1/2)(1/4)` agrees.
3. Dividing by `m − 1`: the average is `1/4`, the true variance.
4. Not one of the four samples gives `1/4`: the values are `0, 1/2, 1/2, 0`. The estimator is right on average and wrong on every sample. That is what unbiased means and all it means.
5. The square root is biased: `sqrt(s²)` takes the values `0, sqrt(1/2), sqrt(1/2), 0`, with average `sqrt(1/2)/2 ≈ 0.354`, while `σ = 1/2`. Expectation and square root do not commute.

**In Python, line by line.** The snippet lists every possible sample of `m` rolls of a fair die, for `m = 2, 3, 4`, and averages the two summaries exactly.

<!-- run:055-17 -->
```python
from fractions import Fraction as F
from itertools import product

faces = [1, 2, 3, 4, 5, 6]
sigma2 = F(35, 12)
print("model variance of one roll:", sigma2)

for m in [2, 3, 4]:
    total_ss = F(0)
    total_root = 0.0
    count = 0
    for sample in product(faces, repeat=m):
        mean = F(sum(sample), m)
        ss = sum((x - mean)**2 for x in sample)
        total_ss += ss
        total_root += float(ss / (m - 1)) ** 0.5
        count += 1
    average_ss = total_ss / count
    print(f"m = {m}: {count} samples, average sum of squares {average_ss} = (m-1)*sigma^2? {average_ss == (m - 1) * sigma2}")
    print(f"       average of ss/m = {average_ss / m}   average of ss/(m-1) = {average_ss / (m - 1)}"
          f"   average of sqrt(ss/(m-1)) = {total_root / count:.4f} (sigma = {float(sigma2) ** 0.5:.4f})")
```
<!-- out:055-17 -->
```text
model variance of one roll: 35/12
m = 2: 36 samples, average sum of squares 35/12 = (m-1)*sigma^2? True
       average of ss/m = 35/24   average of ss/(m-1) = 35/12   average of sqrt(ss/(m-1)) = 1.3749 (sigma = 1.7078)
m = 3: 216 samples, average sum of squares 35/6 = (m-1)*sigma^2? True
       average of ss/m = 35/18   average of ss/(m-1) = 35/12   average of sqrt(ss/(m-1)) = 1.5562 (sigma = 1.7078)
m = 4: 1296 samples, average sum of squares 35/4 = (m-1)*sigma^2? True
       average of ss/m = 35/16   average of ss/(m-1) = 35/12   average of sqrt(ss/(m-1)) = 1.6181 (sigma = 1.7078)
```

Line by line:

- `product(faces, repeat=m)` from `itertools` produces every sequence of `m` faces: `6² = 36` for `m = 2`, `216` for `m = 3`, `1296` for `m = 4`. Each sequence is equally likely for independent fair rolls, so a plain average over the sequences is the expectation.
- `mean = F(sum(sample), m)` is the exact sample mean; `ss` is the sum of squared deviations from it.
- `total_ss += ss` is shorthand for `total_ss = total_ss + ss`.
- `total_root` accumulates the square root of the `m − 1` version, as a float.
- Read the output. The average sum of squares equals `(m − 1) × 35/12` exactly for every `m`. Dividing by `m − 1` gives `35/12` on average; dividing by `m` gives `35/24`, `35/18`, `35/16`, all too small. The numbers after `average of sqrt(ss/(m-1)) =` are `1.3749`, `1.5562` and `1.6181`. Each is below the final parenthesized model value `sigma = 1.7078`, representing `σ = sqrt(35/12)` rounded to four decimal places: the standard deviation estimate is biased low even when the variance estimate is unbiased.

**Picture.** The horizontal axis is the sample size `m`; the vertical axis is the average, over 40000 simulated samples of die rolls, of each summary. The dashed line is the model variance `35/12`. The round markers (divide by `m − 1`) sit on it for every `m`. The square markers (divide by `m`) sit below it, on the dotted curve `(m − 1)/m × 35/12`: at `m = 2` they are at half the true value, and they approach the line as `m` grows. Conclude: the divisor matters for small samples and hardly at all for large ones, and the size of the shortfall is exactly the factor `(m − 1)/m`.

![Average over many samples of the sum of squares divided by m and by m minus 1, against sample size: the m minus 1 version stays on the model variance 35 over 12, and the m version lies below it along the curve m minus 1 over m times 35 over 12](../../figures/055_bessel.png)

**Common mistake.** Applying the `m − 1` rule where its assumptions fail. Exercise 12 of the original text is the example: two independent observations with the same variance 1 and different means (0 and 2) give `E[S²] = 3`, three times the common variance, because the estimator absorbs the squared difference of the means. In practice this happens when a "sample" pools observations from different conditions (different datasets, different checkpoints) and the pooled standard deviation is reported as noise. How to notice: ask whether every observation has the same model mean. The repair: compute the variance within each condition.

**Why a researcher cares.** The standard deviation over random seeds is the usual measure of training noise, and `m` is small (3 to 5). Three facts from this section apply directly. Use `m − 1` when the target is the variance of the seed-to-seed distribution. Expect the estimate itself to be noisy: with the fair-coin table above, the estimate was `0` or `1/2` when the truth was `1/4`. And remember that the seeds must be independent runs: five evaluations of one trained model are closer to the "copies" case of Fact M than to five seeds.

## Mental model

Variance averages squared distances from the model center; covariance averages products of two centered deviations. A covariance matrix describes spread of every linear combination. This picture does not capture every dependence pattern, choose a sampling model, or turn an observed spread into a known population parameter. The denominator belongs to the specific definition and target.

## Speaking the language

Read Var(X) as “the expected squared deviation of X from its mean.” Read Cov(X,Y) as “the expected product of centered X and centered Y.” Say “correlation is undefined for a constant variable,” “zero covariance,” and “independent variables” as different statements. Distinguish the random sample mean bar_X from its realized value bar_x, and an unbiased estimator S² from a particular estimate s².

## Translation practice

Translate “summarize this three-number record” into exact empirical arithmetic before discussing its possible sampling model. Predict the six printed quantities below. The second calculation checks a model with zero covariance and explicit dependence.

```python
from fractions import Fraction as F

sample = [F(1), F(2), F(4)]
count = len(sample)
mean = sum(sample) / count
centered_sum = sum((x - mean)**2 for x in sample)
empirical_variance = centered_sum / count
sample_variance = centered_sum / (count - 1)
print("sample mean", mean)
print("centered sum", centered_sum)
print("empirical variance", empirical_variance)
print("sample variance", sample_variance)

x_values = [F(-1), F(0), F(1)]
y_values = [x**2 for x in x_values]
weight = F(1, 3)
mean_x = sum(weight * x for x in x_values)
mean_y = sum(weight * y for y in y_values)
covariance = sum(weight * (x - mean_x) * (y - mean_y)
                 for x, y in zip(x_values, y_values))
variance_y = sum(weight * (y - mean_y)**2 for y in y_values)
print("model covariance", covariance)
print("model variance of Y", variance_y)
```

Expected output:

```text
sample mean 7/3
centered sum 14/3
empirical variance 14/9
sample variance 7/3
model covariance 0
model variance of Y 2/9
```

Each generator supplies one summand to sum. The three fixed observations make both sample denominators valid; a general summary function must reject an empty record and require at least two entries for the m−1 quantity. The separate `x_values` and `y_values` lists describe paired model values, with weight 1/3 per pair. Their exact zero covariance does not make Y independent of X. Repair “changing the denominator makes this record unbiased”: unbiasedness concerns a random estimator across its specified model, not a property certified from one list.

## Exercises

1. X takes −1 with probability 2/3 and two with probability 1/3. Find its mean, variance, and standard deviation.
2. For that X, let Y=3X−4. Find E[Y], Var(Y), and σ_Y. Explain the different effects of scaling and translation.
3. For the same X, calculate E[(X−5)²] using the squared-error decomposition.
4. Suppose Var(X)=4, Var(Y)=9, and Cov(X,Y)=−3. Find Var(2X+Y) and the correlation. Which independence claim would be false?
5. Twenty-five iid observations have common mean μ and variance sixteen. Find the mean and variance of their sample mean, and its standard deviation. Does this determine the next realized average?
6. Instead take all twenty-five observations to equal the same random variable Z of variance sixteen. Find the average's variance and identify the terms missing from an independence calculation.
7. X is uniform on {−2,0,2} and Y=X². Show that they have zero covariance and positive variances but are dependent.
8. Ω={a,b} has probabilities one and zero, and X(a)=3,X(b)=99. What is Var(X)? Is X literally constant? Is its correlation with another variable necessarily zero?
9. Could `[[1,2],[2,1]]` be a covariance matrix? Test the quadratic form at c=(1,−1).
10. For the record (0,2,5), calculate its mean, centered squared sum, empirical variance, and m−1 sample variance. Which is the variance of the uniform empirical distribution on the three observations?
11. Four iid observations have model variance nine. Find the expectations of the centered squared sum, its division by four, and its division by three. If the true μ is known, what denominator makes Σ_i(X_i−μ)² unbiased for variance?
12. Let X₁ take −1 or one equally, and independently let X₂ take one or three equally. Both have variance one, but their means differ. Calculate the expectation of the m−1 sample variance for m=2. Does the iid proof apply?

## Worked solutions

1. μ=−2/3+2/3=0. The second moment is 2/3+4/3=2, so variance is two and standard deviation √2.
2. E[Y]=3μ−4=−4. Variance is 3²×2=18, and standard deviation 3√2. Translation cancels when centering; scaling multiplies every centered deviation and hence its square.
3. The identity gives Var(X)+(μ−5)²=2+25=27. The mean minimizes this expected squared error; choosing five adds an avoidable squared offset of twenty-five.
4. `Var(2X+Y)=4Var(X)+Var(Y)+4Cov(X,Y)=16+9−12=13`. Correlation is −3/(2×3)=−1/2. They cannot be independent because independence with finite moments would imply zero covariance.
5. E[bar_X]=μ, Var(bar_X)=16/25, and σ_(bar_X)=4/5. These are model quantities. They do not specify one realized average or provide a probability interval without another argument.
6. The average is Z itself, so variance stays sixteen. All distinct-coordinate covariances are sixteen; discarding those cross terms incorrectly assumes the copies supply independent information.
7. E[X]=0, E[Y]=8/3, and E[XY]=E[X³]=0, so covariance is zero. Var(X)=8/3 and `Var(Y)=32/3−64/9=32/9`, both positive. But P(X=0,Y=0)=1/3 differs from P(X=0)P(Y=0)=1/9, so independence fails.
8. The mean is three and variance zero because b has zero weight. The function takes two different listed values, so it is only almost surely constant. Correlation involving X is undefined because its standard deviation is zero; it is not assigned a correlation of zero.
9. The form is `1+1−2×2=−2`, contradicting positive semidefiniteness. Equivalently it would make Var(X₁−X₂) negative. Symmetry and positive diagonal entries alone do not suffice.
10. The mean is 7/3. Squared deviations sum to `(49+1+64)/9=38/3`. Dividing by three gives empirical variance 38/9; dividing by two gives sample variance 19/3. The former is the variance under equal weight on each observed entry. A population-estimation interpretation needs a sampling model.
11. The centered sum has expectation (4−1)9=27. Division by four gives expectation 27/4; division by three gives nine. If μ is known, each true-centered square has expectation nine, so dividing their sum by four is unbiased for variance. Which center was used matters.
12. For two observations, `S²=(X₁−X₂)²/2`. Their mean difference is −2 and, by independence, its variance is two. Thus E[(X₁−X₂)²]=2+4=6 and E[S²]=3. Their distributions and means differ, so the iid assumption fails. A common variance alone does not justify expecting the sample variance to equal that common variance.

**Worked solution 12, slowed down.** The solution above states `S² = (X₁ − X₂)²/2` without the algebra. Here `S²` is the `m − 1` sample variance with `m = 2`.

1. `bar_X = (X₁ + X₂)/2`. (Definition of the mean of two numbers.)
2. `X₁ − bar_X = 2X₁/2 − (X₁ + X₂)/2 = (X₁ − X₂)/2`. (Common denominator 2; `2X₁ − X₁ − X₂ = X₁ − X₂`.)
3. `X₂ − bar_X = 2X₂/2 − (X₁ + X₂)/2 = (X₂ − X₁)/2 = −(X₁ − X₂)/2`. (The same steps; the two deviations are negatives of each other, as they must be, since deviations from the mean add to zero.)
4. `(X₁ − bar_X)² = (X₁ − X₂)²/4` and `(X₂ − bar_X)² = (X₁ − X₂)²/4`. (Square a quotient by squaring top and bottom; the minus sign disappears when squared.)
5. `(X₁ − bar_X)² + (X₂ − bar_X)² = 2(X₁ − X₂)²/4 = (X₁ − X₂)²/2`. (Add the two equal terms.)
6. `S² = [(X₁ − X₂)²/2]/(m − 1) = [(X₁ − X₂)²/2]/1 = (X₁ − X₂)²/2`. (Divide by `m − 1 = 1`.)
7. `E[X₁ − X₂] = E[X₁] − E[X₂] = 0 − 2 = −2`. (Linearity; `X₁` has mean `(−1 + 1)/2 = 0` and `X₂` has mean `(1 + 3)/2 = 2`.)
8. `Var(X₁ − X₂) = Var(X₁) + Var(X₂) = 1 + 1 = 2`. (Variance of a sum with coefficients `1` and `−1`, whose squares are 1; the covariance term is 0 because the two are independent.)
9. `E[(X₁ − X₂)²] = Var(X₁ − X₂) + (E[X₁ − X₂])² = 2 + (−2)² = 6`. (The shortcut formula rearranged.)
10. `E[S²] = 6/2 = 3`. (Linearity, with step 6.)

Check by a different route: the four equally likely pairs `(X₁, X₂)` are `(−1, 1)`, `(−1, 3)`, `(1, 1)`, `(1, 3)`, with differences `−2`, `−4`, `0`, `−2` and squared differences 4, 16, 0, 4. Their average is `24/4 = 6`, as in step 9.

## Checkpoint

Derive the variance-of-a-sum identity with its covariance terms intact. Prove the correlation bound and handle a zero-variance variable. Give a dependent uncorrelated example, and explain why covariance matrices must be PSD. Finally derive Bessel's correction from its samplewise identity and sampling assumptions, then interpret an actual finite record without claiming an inference result. Distribution families, continuous moments, concentration, and statistical estimation theory will build on these foundations.

[Previous lesson](054_expectation_and_conditional_expectation.md) · [Next lesson](056_bernoulli_binomial_geometric_poisson_and_hypergeometric.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever a variance, a standard deviation, a covariance, a correlation or an error bar appears in a paper, a log or your own code.

1. **Model or data?** Is this the variance of a probability model (a fixed number computed from a table or a distribution) or a summary of observed numbers (which changes when the data change)?
2. **Which centre and which denominator?** Deviations from which mean, and divided by `m` or by `m − 1`? Write it next to the number.
3. **What unit?** A variance is in squared units. If the number is compared with the quantity itself, it must be a standard deviation.
4. **Sum or mean?** For `n` independent terms with common variance `σ²`, the sum has variance `nσ²`; the mean has `σ²/n`. Decide which one you are looking at before reasoning about how it changes with `n`.
5. **Where are the covariance terms?** For every "variances add" step, justify why the sum of the pairwise covariance terms vanishes. Setting each covariance to zero is sufficient. If the terms share a cause, check the covariances; a shared cause alone does not determine them. The lesson’s example `Y = X²` with X uniform on `−1, 0, 1` is dependent but has covariance zero.
6. **What is the independent unit?** Count independent units (seeds, documents, users), not rows.
7. **Is the correlation defined, and what does it not see?** Check both standard deviations are positive. Remember it measures straight-line association only.
8. **Is the computation safe in floating point?** Subtract the mean before squaring; add a small constant before dividing by a standard deviation that may be zero.

### Where this lives in real systems

Each pointer below was checked by opening the file.

- **The divisor in attention.** [code/transformer.py](../../../code/transformer.py), line 57: `scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)`. The reason is Fact S applied to the dot product: [Chapter 8, section 8.2](../../../tutorial/08_math_deep_dive.md) and [Transformer line by line, part 2, section L2.4.5](../../../tutorial/00_transformer_line_by_line_2_attention_and_masks.md).
- **A test of that fact.** [code/test_transformer.py](../../../code/test_transformer.py), line 46, `test_scaling_keeps_unit_variance`.
- **A measurement of that fact.** [code/transformer_lbl/part2.py](../../../code/transformer_lbl/part2.py), line 155, `variance_table`: the sample variance of `q·k` and of `q·k/sqrt(d_k)` for widths from 1 to 1024.
- **Weight scale at initialisation.** [code/transformer.py](../../../code/transformer.py), lines 290 to 298: `nn.init.xavier_uniform_(p)` for matrices and `std=self.cfg.d_model ** -0.5` for embeddings. The derivation for a ReLU network is in [NN foundations 1, section 3.1](../../../tutorial/00_nn_foundations_1_from_neuron_to_deep_mlp.md).
- **Subtract the mean, then square, then add ε.** [code/transformer_lbl/part10.py](../../../code/transformer_lbl/part10.py), lines 112 to 114, the hand-written layer normalisation: `var = sum((v - mean) ** 2 for v in x) / len(x)` and `std = math.sqrt(var + eps)`. The divisor is `len(x)`: the empirical variance, dividing by `m`.
- **Minibatch noise.** [Math foundations 3, section 30](../../../tutorial/00_math_foundations_3_calculus_optimization.md), "Stochastic gradient descent and batch size".
- **The two denominators.** [Math foundations 4, section 22](../../../tutorial/00_math_foundations_4_probability_statistics_information.md), "Estimation, bias and n−1".
- **Paired comparisons use the covariance.** [Chapter 42, section 42.1](../../../tutorial/42_evaluation.md), the paragraph on the paired bootstrap.

### A small investigation

**Question.** Fact M says the variance of a mean of `n` independent terms falls like `1/n`, without limit. What happens when the terms are slightly correlated: every pair has correlation 0.1?

**Prediction, written before running.** The variance of the mean will not go to zero. Reason, from the grid of pairs: with every variance equal to 1 and every covariance between different terms equal to `ρ`, the grid has `n` diagonal cells holding 1 and `n(n − 1)` off-diagonal cells holding `ρ`, so `Var(S_n) = n + n(n − 1)ρ`. Dividing by `n²`: `Var(bar_X) = 1/n + (n − 1)ρ/n = ρ + (1 − ρ)/n`. As `n` grows this approaches `ρ = 0.1`, not 0. And the variance of the sum will grow like `n²`, not `n`.

**Method.** Build correlated terms from a shared part and a private part: `X_i = sqrt(ρ)·Z + sqrt(1 − ρ)·E_i`, where `Z` and all the `E_i` are independent with mean 0 and variance 1. Then `Var(X_i) = ρ + (1 − ρ) = 1` (the two parts are independent, so their variances add, each scaled by the square of its coefficient), and for `i ≠ j`, `Cov(X_i, X_j) = sqrt(ρ)·sqrt(ρ)·Var(Z) = ρ` (bilinearity; every other pairing of parts is independent and contributes 0). Measure the variance of the sum and of the mean over 20000 repeated draws for several `n`.

**Criterion, decided before running.** The prediction is supported if, for every `n` tried, the measured variance of the mean is within 5 percent of `ρ + (1 − ρ)/n`, and if at `n = 1024` it is more than 50 times the independent-terms value `1/1024`. It is refuted if the measured variance keeps falling in proportion to `1/n`.

<!-- run:055-18 -->
```python
import numpy as np

rng = np.random.default_rng(5)
rho = 0.1
draws = 20000
print("     n   var of sum   n + n(n-1)rho   var of mean   rho + (1-rho)/n   ratio   1/n (independent)")
for n in [1, 4, 16, 64, 256, 1024]:
    shared = rng.standard_normal((draws, 1))
    private = rng.standard_normal((draws, n))
    x = np.sqrt(rho) * shared + np.sqrt(1 - rho) * private
    var_sum = x.sum(axis=1).var()
    var_mean = x.mean(axis=1).var()
    predicted = rho + (1 - rho) / n
    print(f"{n:6d} {var_sum:12.1f} {n + n * (n - 1) * rho:15.1f} {var_mean:13.4f} {predicted:17.4f} {var_mean / predicted:7.3f} {1 / n:19.4f}")
```
<!-- out:055-18 -->
```text
     n   var of sum   n + n(n-1)rho   var of mean   rho + (1-rho)/n   ratio   1/n (independent)
     1          1.0             1.0        0.9907            1.0000   0.991              1.0000
     4          5.2             5.2        0.3258            0.3250   1.002              0.2500
    16         40.2            40.0        0.1570            0.1562   1.005              0.0625
    64        465.3           467.2        0.1136            0.1141   0.996              0.0156
   256       6862.8          6784.0        0.1047            0.1035   1.012              0.0039
  1024     108257.2        105779.2        0.1032            0.1009   1.023              0.0010
```

**Result.** The "ratio" column (measured over predicted) is within 5 percent of 1 on every row, and at `n = 1024` the measured variance of the mean is about 0.103, roughly one hundred times the independent value 0.001. The criterion is met. `shared` has one column and `private` has `n` columns; adding them uses NumPy **broadcasting**: the single column is repeated across all `n` columns, which is exactly "every term shares the same Z".

**What would have changed my mind.** A variance of the mean that kept falling below 0.1 as `n` grew would have meant the construction did not produce the intended correlation (for example, if `shared` had been drawn with `n` columns, the terms would have been independent). The check for that is to measure the correlation of two columns directly.

**Why it matters.** Under this additive model with a positive shared component, this is the shape of "more data stopped helping": when observations share that source of variation (the same annotator, the same document, the same pretrained checkpoint), averaging removes the private part and leaves the shared part. No amount of data from the same source reduces it; only more independent sources do.

### Say it in one minute

"Variance is the expected squared deviation from the mean; equivalently, the mean of the square minus the square of the mean. Its unit is the square of the variable's unit, and its square root, the standard deviation, is in the variable's own unit. Shifting a variable leaves the variance alone, and scaling by a multiplies it by a squared. Covariance is the expected product of two deviations; it is positive when the weighted positive products outweigh the magnitudes of the weighted negative products. The variance of a sum is the sum of the variances plus twice every covariance, so variances add when the pairwise covariance terms sum to zero. Making each covariance zero is sufficient, and independence guarantees that. From that: a sum of n independent terms of common variance sigma squared has variance n sigma squared, so its standard deviation around its mean grows like root n. That is why attention divides the dot product by the square root of the key width and why weights are initialised with standard deviation one over root fan-in. And the mean of those n terms has variance sigma squared over n, so its noise falls like one over root n. That is why minibatch gradients are noisy and why four times the batch only halves the noise. Correlation is covariance divided by both standard deviations; it lies between minus one and one, is undefined when a variable is constant, and measures straight-line association only, so zero correlation does not mean independence. A covariance matrix is positive semidefinite because its quadratic form is the variance of a combination. For data, dividing the sum of squared deviations by m gives the variance of the empirical distribution; dividing by m minus one gives an estimator that is unbiased for the model variance when the observations are independent draws from one model."

## More practice, fully worked

Work each problem on paper before reading its solution.

### Problem 1 (routine, by hand)

X takes the value 0 with probability 1/2, the value 3 with probability 1/3 and the value 6 with probability 1/6. Find the mean, the variance by the definition, the variance by the shortcut, and the standard deviation.

**Solution.**

1. Probabilities: `1/2 + 1/3 + 1/6 = 3/6 + 2/6 + 1/6 = 1`.
2. Mean: `0 × 1/2 + 3 × 1/3 + 6 × 1/6 = 0 + 1 + 1 = 2`.
3. Deviations: `0 − 2 = −2`, `3 − 2 = 1`, `6 − 2 = 4`. Check: `(−2)(1/2) + (1)(1/3) + (4)(1/6) = −1 + 1/3 + 2/3 = 0`.
4. Squared deviations: `4, 1, 16`.
5. Weighted: `4 × 1/2 = 2`; `1 × 1/3 = 1/3`; `16 × 1/6 = 8/3`. Sum: `2 + 1/3 + 8/3 = 2 + 3 = 5`. So `Var(X) = 5` by the definition.
6. Shortcut: `E[X²] = 0 × 1/2 + 9 × 1/3 + 36 × 1/6 = 0 + 3 + 6 = 9`. `μ² = 4`. `9 − 4 = 5`. The two routes agree.
7. Standard deviation: `sqrt(5) ≈ 2.236`.

### Problem 2 (by hand, a joint table)

X and Y each take the values 0 and 1. The joint probabilities are `P(0,0) = 2/5`, `P(0,1) = 1/10`, `P(1,0) = 1/10`, `P(1,1) = 2/5`. Find `Cov(X,Y)`, the correlation, `Var(X+Y)` and `Var(X−Y)`, and check the last one directly.

**Solution.**

1. Marginals: `P(X=1) = 1/10 + 2/5 = 1/2`, so `P(X=0) = 1/2`. By the symmetry of the table, the same for Y.
2. `E[X] = 1/2`, `E[Y] = 1/2`.
3. `E[XY]`: the product `xy` is 1 only in the cell `(1,1)`, so `E[XY] = 2/5`.
4. `Cov(X,Y) = 2/5 − (1/2)(1/2) = 8/20 − 5/20 = 3/20`.
5. `Var(X) = E[X²] − (1/2)² = 1/2 − 1/4 = 1/4` (since `X² = X` for a variable that is 0 or 1). The same for Y.
6. `ρ = (3/20)/(sqrt(1/4) × sqrt(1/4)) = (3/20)/(1/4) = 12/20 = 3/5`.
7. `Var(X+Y) = 1/4 + 1/4 + 2(3/20) = 5/20 + 5/20 + 6/20 = 16/20 = 4/5`.
8. `Var(X−Y) = 1/4 + 1/4 − 2(3/20) = 10/20 − 6/20 = 4/20 = 1/5`.
9. Direct check of step 8: `X − Y` is `−1` in cell `(0,1)` (probability 1/10), `1` in cell `(1,0)` (probability 1/10), and `0` otherwise (probability 4/5). Its mean is `−1/10 + 1/10 = 0`; its second moment is `1/10 + 1/10 = 1/5`; its variance is `1/5`. Agreed.

Positive covariance makes the sum more variable (4/5 against 1/2 for independent variables) and the difference less variable (1/5 against 1/2).

### Problem 3 (find and repair the error)

A notebook contains this calculation. Given `Var(X) = 4`, `Var(Y) = 9` and `Cov(X,Y) = −3`:

"`Var(2X − Y) = 2Var(X) − Var(Y) = 8 − 9 = −1`."

Find every error and give the correct value.

**Solution.** The result is negative, and no variance is negative, so something is wrong before any rule is checked. There are three errors.

1. The coefficient 2 must be squared: `Var(2X) = 2² Var(X) = 16`, not 8. (Scaling rule.)
2. The coefficient of Y is `−1`, and `(−1)² = 1`: the variance of Y is added, not subtracted. (Scaling rule.)
3. The covariance term is missing. For `aX + bY` it is `2ab Cov(X,Y)`, here `2 × 2 × (−1) × (−3) = 12`. (Bilinearity.)

Correct calculation: `Var(2X − Y) = 4 × 4 + 1 × 9 + 2(2)(−1)(−3) = 16 + 9 + 12 = 37`.

Check with the quadratic form `cᵀΣc`, `c = (2, −1)`, `Σ = [[4, −3], [−3, 9]]`: `(2)(2)(4) + (2)(−1)(−3) + (−1)(2)(−3) + (−1)(−1)(9) = 16 + 6 + 6 + 9 = 37`.

### Problem 4 (explain aloud)

Without notes, explain to a colleague why scaled dot-product attention divides by `sqrt(d_k)` and not by `d_k`. Speak for about one minute, then compare with the model answer.

**Model answer.** "The attention score is a dot product of a query and a key, which is a sum of d k products, one per coordinate. Model the coordinates at initialisation as independent with mean zero and variance one. Each product then has mean zero, because the expectation of a product of independent variables is the product of the expectations, and variance one, because its second moment is one times one. Different products are independent, so their covariances are zero and the variances add: the dot product has variance d k and standard deviation root d k. So the scores get larger as the keys get wider, and large scores push the softmax toward putting all its weight on one key, where its gradient is nearly zero. To undo the growth I divide by a constant a, and the variance is divided by a squared, because dividing by a is multiplying by one over a, and the scaling rule squares that factor. Dividing by root d k multiplies the variance by one over d k and brings it back to one for every width. Dividing by d k would multiply the variance by one over d k squared, leaving one over d k, which shrinks to zero as the width grows: the scores would all be nearly equal and the attention nearly uniform. The square root is the divisor that makes the score scale independent of the width. The assumption is about initialisation; a trained model can still learn large scores where it needs sharp attention."

Check your own version against four points: you said "sum of d k terms"; you named the independence assumption and where it is used; you distinguished variance (grows like `d_k`) from standard deviation (grows like `sqrt(d_k)`); you said what dividing by `d_k` would do.

### Problem 5 (coding)

Write a function `summarise(joint)` that takes a finite joint table as a dictionary `{(x, y): probability}`, with integer or `Fraction` coordinates and exact `Fraction` probabilities, and returns the two means, the two variances, the covariance, and the correlation, with `None` for the correlation when it is undefined. It must refuse negative probabilities and a total other than one. Test it on Table B, on an independent table, and on a table where Y is constant.

**Solution.**

<!-- run:055-19 -->
```python
import math
from fractions import Fraction as F


def summarise(joint):
    if any(p < 0 for p in joint.values()):
        raise ValueError("probabilities must be nonnegative")
    total = sum(joint.values())
    if total != 1:
        raise ValueError(f"probabilities add to {total}, not 1")
    mean_x = sum(x * p for (x, y), p in joint.items())
    mean_y = sum(y * p for (x, y), p in joint.items())
    var_x = sum((x - mean_x)**2 * p for (x, y), p in joint.items())
    var_y = sum((y - mean_y)**2 * p for (x, y), p in joint.items())
    cov = sum((x - mean_x) * (y - mean_y) * p for (x, y), p in joint.items())
    if var_x == 0 or var_y == 0:
        rho = None
    else:
        rho = float(cov) / math.sqrt(var_x * var_y)
    return mean_x, mean_y, var_x, var_y, cov, rho


tables = {
    "Table B": {(0, 1): F(3, 10), (0, 3): F(1, 10), (1, 1): F(1, 10),
                (1, 3): F(1, 10), (2, 1): F(1, 10), (2, 3): F(3, 10)},
    "independent": {(x, y): px * py for x, px in [(0, F(1, 2)), (1, F(1, 2))] for y, py in [(5, F(1, 4)), (9, F(3, 4))]},
    "Y constant": {(0, 7): F(1, 3), (1, 7): F(2, 3)},
}
for name, table in tables.items():
    mean_x, mean_y, var_x, var_y, cov, rho = summarise(table)
    shown = "undefined" if rho is None else f"{rho:.4f}"
    print(f"{name:12s} E[X]={mean_x} E[Y]={mean_y} Var(X)={var_x} Var(Y)={var_y} Cov={cov} rho={shown}")

try:
    summarise({(0, 0): F(1, 2), (1, 1): F(1, 3)})
except ValueError as error:
    print("bad table:", type(error).__name__, "-", error)

try:
    summarise({(0, 0): F(-1), (1, 1): F(2)})
except ValueError as error:
    print("negative weight:", type(error).__name__, "-", error)
```
<!-- out:055-19 -->
```text
Table B      E[X]=1 E[Y]=2 Var(X)=4/5 Var(Y)=1 Cov=2/5 rho=0.4472
independent  E[X]=1/2 E[Y]=8 Var(X)=1/4 Var(Y)=3 Cov=0 rho=0.0000
Y constant   E[X]=2/3 E[Y]=7 Var(X)=2/9 Var(Y)=0 Cov=0 rho=undefined
bad table: ValueError - probabilities add to 5/6, not 1
negative weight: ValueError - probabilities must be nonnegative
```

Reading the solution: `any(p < 0 for p in joint.values())` rejects negative weights, then `total != 1` rejects a total other than one. Both checks run before the moments are computed; with the stated exact rational inputs, they establish valid probability weights. The total check alone would accept weights −1 and 2: they add to 1 but give means 2 and variances −2 for the last test table. The means are taken over the joint table directly (each cell contributes its `x` times its probability), which gives the same result as building the marginals first. The correlation is returned as `None` when either variance is zero, and the caller decides how to display it; returning `0.0` there would be the mistake discussed in the correlation section. `raise ValueError(...)` stops the function with an error that carries a message; the two `try`/`except` blocks show rejection of a total of `5/6` and of a negative weight even when the total is 1.

### Problem 6 (connects to machine learning)

Part (a), by hand. At some point in training, the per-example gradient of one parameter has standard deviation 9 across the dataset, and the full-dataset gradient is 6. Examples are drawn independently. How large must the batch size `B` be for the standard deviation of the minibatch gradient to be at most 10 percent of the size of the full gradient? By what factor does the required batch grow if the target is 5 percent?

Part (b), measured. For key width `d_k = 64` and 8 keys, compare the largest attention weight with and without the divisor `sqrt(d_k)`. The **softmax** of scores `s₁, …, s_m` is the list of weights `exp(s_j) / (exp(s₁) + ⋯ + exp(s_m))`: positive numbers that add to one, with larger scores receiving larger weights.

**Solution.**

Part (a).

1. The minibatch gradient is a mean of `B` independent per-example gradients, so its standard deviation is `9/sqrt(B)`. (Fact M.)
2. The target is `9/sqrt(B) ≤ 0.10 × 6 = 0.6`.
3. Multiply both sides by `sqrt(B)` and divide by `0.6` (both positive, so the direction is kept): `sqrt(B) ≥ 9/0.6 = 15`.
4. Square both sides (both nonnegative): `B ≥ 225`.
5. For 5 percent the target is `0.3`: `sqrt(B) ≥ 30`, `B ≥ 900`. Halving the target noise multiplies the batch by 4.

Part (b).

<!-- run:055-20 -->
```python
import numpy as np

rng = np.random.default_rng(9)
d_k, keys, draws = 64, 8, 5000
q = rng.standard_normal((draws, 1, d_k))
k = rng.standard_normal((draws, keys, d_k))
scores = (q * k).sum(axis=2)


def softmax(s):
    s = s - s.max(axis=1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(axis=1, keepdims=True)


for label, s in [("unscaled        ", scores), ("divided by sqrt ", scores / np.sqrt(d_k)), ("divided by d_k  ", scores / d_k)]:
    weights = softmax(s)
    print(f"{label} std of scores {s.std():6.3f}   mean largest weight {weights.max(axis=1).mean():.3f}"
          f"   draws with largest weight > 0.99: {(weights.max(axis=1) > 0.99).sum()} of {draws}")
print("uniform attention over 8 keys would give largest weight", 1 / keys)
```
<!-- out:055-20 -->
```text
unscaled         std of scores  8.036   mean largest weight 0.876   draws with largest weight > 0.99: 1908 of 5000
divided by sqrt  std of scores  1.004   mean largest weight 0.361   draws with largest weight > 0.99: 0 of 5000
divided by d_k   std of scores  0.126   mean largest weight 0.149   draws with largest weight > 0.99: 0 of 5000
uniform attention over 8 keys would give largest weight 0.125
```

Reading the output. Without the divisor the scores have standard deviation about 8, and the largest of the 8 weights averages about 0.88: in 1908 of the 5000 draws (about 38 percent) one key takes more than 99 percent of the attention, although the vectors are random and no key deserves it. With the divisor `sqrt(d_k)` the scores have standard deviation about 1, the largest weight averages about 0.36, and none of the 5000 draws puts more than 99 percent on one key (the count printed is 0; it is printed as a whole number so that "none" can be read off the output, where a share rounded to three decimals would print `0.000` for any count from 0 to 2). Dividing by `d_k` overshoots: the scores have standard deviation about `1/8`, and the largest weight averages about 0.15, close to the uniform value `0.125`, so the attention barely distinguishes the keys. In the code, `q` has shape `(draws, 1, d_k)` and `k` has shape `(draws, keys, d_k)`, so `q * k` broadcasts the one query against all 8 keys and `.sum(axis=2)` gives one score per key. Inside `softmax`, subtracting the row maximum first changes nothing in the result (the factor cancels in the ratio) and prevents `exp` from overflowing on large scores. `s` has shape `(5000, 8)`, one row of 8 scores per draw. `s.max(axis=1)` alone would return shape `(5000,)`, one number per row with the column axis removed; `keepdims=True` keeps that axis with length 1, giving shape `(5000, 1)`. A `(5000, 1)` array broadcasts against `(5000, 8)` by repeating its one column across the 8 columns, so each row's maximum is subtracted from that row's own scores. Without `keepdims=True`, NumPy would try to line up the `(5000,)` array with the last axis of length 8 and stop with a `ValueError` ("operands could not be broadcast together"). The same holds for `e.sum(axis=1, keepdims=True)`, which divides each row by its own total. Finally, `weights.max(axis=1) > 0.99` is an array of `True`/`False`, one per draw, and `.sum()` counts the `True` values, because NumPy adds `True` as 1 and `False` as 0.

### Problem 7 (hard: equal correlation, and a limit on negative correlation)

`X₁, …, X_n`, with `n ≥ 2` (so that there is at least one pair), each have variance `σ² > 0`, and every pair of different variables has the same covariance `c`. (a) Find `Var(X₁ + ⋯ + X_n)`. (b) Show that `c ≥ −σ²/(n − 1)`. (c) For `n = 3` and `σ² = 1`, what is the most negative possible correlation, and what does the sum look like when it is attained?

**Solution.**

(a)

1. `Var(S_n) = Σ_i Σ_j Cov(X_i, X_j)`. (Bilinearity; the grid of pairs.)
2. The grid has `n` diagonal cells, each `σ²`, and `n² − n = n(n − 1)` off-diagonal cells, each `c`.
3. `Var(S_n) = nσ² + n(n − 1)c`.

(b)

1. A variance is never negative: `nσ² + n(n − 1)c ≥ 0`.
2. Divide by the positive number `n`: `σ² + (n − 1)c ≥ 0`.
3. Subtract `σ²`: `(n − 1)c ≥ −σ²`.
4. Because `n ≥ 2`, `n − 1` is positive; divide by it: `c ≥ −σ²/(n − 1)`.

This is the positive-semidefinite condition for the covariance matrix, tested with one coefficient vector, `u = (1, …, 1)`. (It is called `u` here because `c` already names the common covariance in this problem.) Step 1 is `uᵀΣu ≥ 0`, since `uᵀΣu` adds every entry of `Σ` and equals `Var(S_n)`.

(c)

1. With `σ² = 1` the correlation equals the covariance: `ρ = c/(1 × 1) = c`.
2. The bound for `n = 3` is `ρ ≥ −1/(3 − 1) = −1/2`.
3. At `ρ = −1/2`: `Var(S₃) = 3 + 3 × 2 × (−1/2) = 3 − 3 = 0`. The sum is constant almost surely. This value is attainable. Choose `(U₁,U₂,U₃)` uniformly from the six permutations of `(−1,0,1)`, and set `X_i = sqrt(3/2) U_i`. Each U has mean 0 and variance `2/3`. For any pair, the six products are `0, −1, 0, −1, 0, 0`, in some order, so their mean is `−1/3`. Scaling both variables multiplies covariance by `3/2`: each X has variance 1 and each pair has covariance, hence correlation, `−1/2`. Every tuple sums to zero. This constructs the claimed minimum.
4. So three variables that each have variance 1 (the setting of part (c)) are pairwise correlated at `−1/2` exactly when `X₁ + X₂ + X₃` is constant almost surely. The forward direction is step 3. For the reverse, if the sum is constant almost surely, then `Var(S₃) = 3 + 2(c₁₂ + c₁₃ + c₂₃) = 0` (with `c_ij = Cov(X_i, X_j)`), and `X₃ = constant − X₁ − X₂` gives `1 = Var(X₃) = 1 + 1 + 2c₁₂`, so `c₁₂ = −1/2`, and likewise for the other two pairs. The equal variances are needed. Without them the statement is false in both directions: `(U₁, 2U₂, 3U₃)`, with `U₁, U₂, U₃` of variance 1 and pairwise correlation `−1/2`, keeps every correlation at `−1/2` (positive scaling does not change a correlation), yet its sum has variance `1 + 4 + 9 + 2(1·2 + 1·3 + 2·3)(−1/2) = 14 − 11 = 3`, not 0; and `(Z, Z, −2Z)` with `Var(Z) = 1` has sum 0, yet its correlations are `+1`, `−1`, `−1`. For unequal variances the correct statement uses the standardized variables: the three correlations are all `−1/2` exactly when `X₁/σ₁ + X₂/σ₂ + X₃/σ₃` is constant almost surely. Two variables can have correlation `−1`; three cannot all be pairwise at `−1`, because if `X₂` moves against `X₁` and `X₃` moves against `X₁`, then `X₂` and `X₃` move together.

**In Python, line by line.** Check the construction using exact rational arithmetic.

<!-- run:055-22 -->
```python
from fractions import Fraction as F
from itertools import permutations

rows = list(permutations((-1, 0, 1)))
means = [sum(F(row[i], len(rows)) for row in rows) for i in range(3)]
cov_u = [[sum((row[i] - means[i]) * (row[j] - means[j]) for row in rows) / len(rows)
          for j in range(3)] for i in range(3)]
# X_i = sqrt(3/2) * U_i: products of the scales equal exactly 3/2.
cov_x = [[F(3, 2) * entry for entry in row] for row in cov_u]
print("means of U:", [str(m) for m in means])
print("covariance matrix of X:")
for row in cov_x:
    print([str(entry) for entry in row])
print("every sum is zero:", all(sum(row) == 0 for row in rows))
```
<!-- out:055-22 -->
```text
means of U: ['0', '0', '0']
covariance matrix of X:
['1', '-1/2', '-1/2']
['-1/2', '1', '-1/2']
['-1/2', '-1/2', '1']
every sum is zero: True
```

`permutations` lists the six equally likely tuples. `means` averages each coordinate; `cov_u` averages each product of centred coordinates. `cov_x` multiplies every entry by `3/2`, the product of the two scaling factors. The diagonal entries are 1 and every off-diagonal entry is `−1/2`, so the off-diagonal entries are also the correlations. The last line checks the constant-sum constraint on every outcome.

A machine-learning instance: the three outputs of a softmax over three classes add to one, a constraint of exactly this form, so their covariance matrix is singular in the direction `(1, 1, 1)`.

## Notebook

The companion notebook is [pq055_variance_covariance_and_correlation.ipynb](../../../notebooks/prereq_steps/pq055_variance_covariance_and_correlation.ipynb). It follows this lesson in order. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the values and probabilities of the one-variable table, the six joint probabilities, the scale and shift, the list of widths for the dot-product experiment, the fan-in and depth for the initialisation experiment, the batch sizes, the shared correlation in the investigation, and the sample size for the `m − 1` experiment. It draws this lesson's eight figures from your numbers, adds a plot of the correlation against a mixing weight that you can change, and ends with five "Try it" exercises, each with a worked answer cell that runs. The source of truth is the paired file `pq055_variance_covariance_and_correlation.py` in the same folder.

## Sources

Every URL below was opened on 2026-12-08, and the cited statement was read on the page.

**Primary sources**

1. Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser and Illia Polosukhin, "Attention Is All You Need", arXiv:1706.03762, submitted 12 June 2017, <https://arxiv.org/abs/1706.03762> (text read at <https://arxiv.org/html/1706.03762v7>), accessed 2026-12-08. Section 3.2.1 states "We suspect that for large values of d_k, the dot products grow large in magnitude, pushing the softmax function into regions where it has extremely small gradients. To counteract this effect, we scale the dot products by 1/√d_k." Its footnote states "assume that the components of q and k are independent random variables with mean 0 and variance 1. Then their dot product, q·k = Σ q_i k_i, has mean 0 and variance d_k." (The footnote is numbered 4 in the PDF, which is how the main tutorial cites it, and 1 in the HTML rendering.) Used in "Step by step: sums grow like n, means shrink like 1/n", Idea 2, and Problems 4 and 6.
2. Xavier Glorot and Yoshua Bengio, "Understanding the difficulty of training deep feedforward neural networks", Proceedings of the Thirteenth International Conference on Artificial Intelligence and Statistics, PMLR 9:249-256, 2010, <https://proceedings.mlr.press/v9/glorot10a.html>, accessed 2026-12-08. The abstract states "we propose a new initialization scheme that brings substantially faster convergence." This is the paper behind the name "Xavier/Glorot" in `nn.init.xavier_uniform_`. Used in Idea 3 of the same part. The derivation given in this lesson (weight variance one over the fan-in for a layer without activation) is this lesson's own, from Fact S; the paper's exact formula was not read on the abstract page and is listed under Unverified.
3. Kaiming He, Xiangyu Zhang, Shaoqing Ren and Jian Sun, "Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification", arXiv:1502.01852, submitted 6 February 2015, <https://arxiv.org/abs/1502.01852>, accessed 2026-12-08. The abstract states "we derive a robust initialization method that particularly considers the rectifier nonlinearities." Used in Idea 3 for the name "He initialization"; the factor 2 is cited to the main tutorial's own derivation.
4. NumPy Developers, "`numpy.var`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.var.html>, accessed 2026-12-08. States "the divisor used in the calculation is `N - ddof`, where `N` represents the number of elements. By default ddof is zero", and that the use of `N − 1` "is often called 'Bessel's correction'". Used in "Step by step: summarising one list of numbers", snippet 055-16.
5. NumPy Developers, "`numpy.cov`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.cov.html>, accessed 2026-12-08. States "If rowvar is True (default), then each row represents a variable, with observations in the columns" and "Default normalization (False) is by `(N - 1)`". Used in snippets 055-15 and 055-16.
6. NumPy Developers, "`numpy.corrcoef`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.corrcoef.html>, accessed 2026-12-08. States "Return Pearson product-moment correlation coefficients" and gives `R_ij = C_ij / sqrt(C_ii C_jj)`. Used in snippet 055-13.
7. NumPy Developers, "Random Generator", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/random/generator.html>, accessed 2026-12-08. States that `default_rng` will "Construct a new Generator with the default BitGenerator (PCG64)", that the seed is "A seed to initialize the BitGenerator", and describes `standard_normal` ("mean=0, stdev=1"), `integers` ("from low (inclusive) to high (exclusive)") and `choice`. Used in every snippet that draws random numbers.
8. Python Software Foundation, "`statistics` — Mathematical statistics functions", Python 3.13 documentation, <https://docs.python.org/3.13/library/statistics.html>, accessed 2026-12-08. States that `pvariance` returns "the population variance of data", that `variance` returns "the sample variance of data, an iterable of at least two real-valued numbers" and "Raises StatisticsError if data has fewer than two values", and that "Decimal and Fraction values are supported". Used in snippet 055-16.
9. Python Software Foundation, "`fractions` — Rational numbers", Python 3.13 documentation, <https://docs.python.org/3.13/library/fractions.html>, accessed 2026-12-08. States that `Fraction(numerator, denominator)` "returns a new Fraction instance with a value equal to numerator/denominator", that the stored denominator is "in lowest terms", and that a float is converted to a fraction "with exactly the same value". Used in every exact snippet and in snippet 055-03.
10. PyTorch Contributors, "`torch.var`", PyTorch documentation, <https://docs.pytorch.org/docs/2.15/generated/torch.var.html>, accessed 2026-12-08. States that `correction` is the "difference between the sample size and sample degrees of freedom. Defaults to Bessel's correction, correction=1." Used for the comparison of library defaults in "Step by step: summarising one list of numbers".

**Secondary sources to expand with**

- Charles M. Grinstead and J. Laurie Snell, *Introduction to Probability*, section 6.2 "Variance of Discrete Random Variables", <https://stats.libretexts.org/Bookshelves/Probability_Theory/Introductory_Probability_(Grinstead_and_Snell)/06%3A_Expected_Value_and_Variance/6.02%3A_Variance_of_Discrete_Random_Variables>: a free textbook treatment of the same finite-table variance, with the theorems that the variance of a sum of mutually independent variables is the sum of the variances and that the average of `n` independent trials has variance `σ²/n`, and many exercises.
- Wikipedia, "Variance", <https://en.wikipedia.org/wiki/Variance>: a reference page; it gives the name "Bienaymé formula" for the statement that "the variance of the sum (or the difference) of uncorrelated random variables is the sum of their variances", which is this lesson's Fact S.
- Wikipedia, "Bessel's correction", <https://en.wikipedia.org/wiki/Bessel%27s_correction>: several proofs of the `n − 1` divisor and the statement that the square root "is a biased estimate of the population standard deviation".
- Wikipedia, "Pearson correlation coefficient", <https://en.wikipedia.org/wiki/Pearson_correlation_coefficient>: the correlation as "the ratio between the covariance of two variables and the product of their standard deviations", its invariance "under separate changes in location and scale in the two variables", and worked interpretations.
- MIT OpenCourseWare, 18.05 "Introduction to Probability and Statistics" (Jeremy Orloff and Jennifer French Kamrin, Spring 2022), <https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/>: a full course with readings and problem sets on random variables and probability distributions, for more practice at this level.

**Unverified**

- The exact weight-variance formulas printed in the Glorot and Bengio paper and in the He et al. paper were not read in the papers themselves on 2026-12-08 (only their abstract pages were opened). The lesson therefore derives the one-over-fan-in rule itself and cites the main tutorial for the ReLU factor 2.
- The Harvard Statistics 110 course page (<https://projects.iq.harvard.edu/stat110/home>) returned an access error when opened and is not cited.

[Previous lesson](054_expectation_and_conditional_expectation.md) · [Next lesson](056_bernoulli_binomial_geometric_poisson_and_hypergeometric.md) · [Course map](../../COURSE_MAP.md)
