# ML01 Supervised tasks, finite risk, baselines and splits

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. After each section there is a "Step by step" part that slows the section down: how to say each formula aloud, which questions to ask about it, the arithmetic and each proof by hand with one operation per step, the same calculation in Python explained line by line (plain Python and `fractions.Fraction` first, then NumPy), and a picture. Run every snippet yourself and predict its output before you run it. Most examples use one small world, the six-point law of worked example 1 (`X` is 0, 1 or 2; `Y=1+X−1` or `Y=1+X+1`), and one data set small enough to write on a page: the five rows `(0,2), (1,1), (1,3), (2,2), (2,4)`.

Read the mathematics before the browser companion. The retained first study
and complete learner package are separate from the illustrative browser calculations. The [project protocol](../projects/01_finite_regression/PROTOCOL.md)
separates hand calculations from the retained, independently accepted study.

## Prerequisites

Read [013 squared objectives](../../../lessons/02_algebra/013_quadratics_and_completing_the_square.md),
[051 finite probability](../../../lessons/06_probability/051_sample_spaces_events_and_probability.md),
[052 conditioning](../../../lessons/06_probability/052_conditional_probability_bayes_and_independence.md),
[053 joint laws](../../../lessons/06_probability/053_random_variables_joint_and_marginal_laws.md),
[054 expectation](../../../lessons/06_probability/054_expectation_and_conditional_expectation.md)
and [055 variance](../../../lessons/06_probability/055_variance_covariance_and_correlation.md).
Read [058 concentration](../../../lessons/06_probability/058_concentration_and_laws_of_large_numbers.md)
before the final test-bound section. Python 036 and numerical 063/064 supply
data contracts; this chapter explains the new task vocabulary locally.

## Learning goals

Specify a supervised prediction task and its population law. Calculate empirical
and finite-population squared risk, prove the conditional-mean decomposition,
and handle zero-mass inputs without dividing by zero. Derive a constant baseline.
Separate fitting, selection and held-out evaluation, and state exactly which
bounded risk a fixed-predictor Hoeffding calculation could cover.

## A task needs a prediction moment, target and loss

A **feature** is an input value available when a prediction is made. A **target**
is the quantity to predict. In this finite regression task the feature X is one
number and the target Y is a numerical response. **Regression** predicts a
number; binary classification instead selects between two labels. The word
regression does not assert causality or that a line is an appropriate model.

A **predictor** g maps an input x to a predicted number. Its **parameters** are
the numbers adjusted by fitting, such as an intercept and slope. A **model
family** G is the set of permitted predictors. A **loss** measures one
prediction's error according to a chosen rule, here ℓ(g(x),y)=(g(x)−y)².
Units are squared target units. Different losses describe different tasks or
preferences; a loss is not a universal measure of usefulness.

A **population law** specifies how (X,Y) is sampled. A **dataset** is a finite
collection of observed rows. The population law is usually unknown; our first
synthetic project stipulates it so every expectation can be inspected. An
**estimand** is the precise quantity we want to measure, such as the population
mean squared loss of a particular fitted predictor under a particular law.

For m observed rows, empirical risk is

`Rhat_D(g)=(1/m) Σ_(i=1)^m (g(x_i)−y_i)²`.

For a finite joint law p(x,y), population risk is

`R(g)=Σ_(x,y) p(x,y)(g(x)−y)²`.

The first weights observed rows equally; the second weights possible outcomes
by their stipulated probabilities. Duplicate feature values can be legitimate
separate draws. A small training risk is a fact about those training rows, not
proof that the population risk is small. Fitting chooses parameters using a
training objective; evaluating a fixed predictor makes no parameter change.

### Step by step: a task is inputs, targets, a rule and a loss

In the parameter example above, `g(x)=a+bx` is an **affine rule**: a constant plus a multiple of x. Its **intercept** a is the prediction at x=0. Its **slope** b is the change in prediction when x increases by one: `g(x+1)−g(x)=b`. Say "a plus b times x".

This part slows down the four pieces of a supervised task, the loss of one prediction, the empirical risk `Rhat_D(g)`, the population risk `R(g)`, why one average over a sample only estimates `R(g)`, and the difference between regression and classification losses.

**Say it aloud.** Read the three formulas of this section in two ways each.

- `ℓ(g(x),y)=(g(x)−y)²`. Symbol by symbol: "ell of g of x comma y equals, open bracket, g of x minus y, close bracket, squared." By meaning: "the loss of one prediction is the square of how far the prediction lies from the target." The letter ℓ is a script lower-case L, read "ell"; it names the loss function.
- `Rhat_D(g)=(1/m) Σ_(i=1)^m (g(x_i)−y_i)²`. Symbol by symbol: "R hat sub D of g equals one over m times the sum, for i from one to m, of g of x sub i minus y sub i, squared." By meaning: "the empirical risk of the rule g on the data set D is the average of its squared errors over the m rows of D." The hat is the usual mark for "computed from data"; the subscript D says which data.
- `R(g)=Σ_(x,y) p(x,y)(g(x)−y)²`. Symbol by symbol: "R of g equals the sum, over all pairs x comma y, of p of x comma y times g of x minus y, squared." By meaning: "the population risk of g is its squared error averaged over every possible outcome, each weighted by how likely it is": the expected loss on one fresh draw.
- Say "the risk of g", not "the risk of the data": the risk is a property of a rule under a law. Do not say "the error" for `Rhat_D(g)` without saying "on D": the same rule can have different empirical risks on different data sets. Distinct data sets can also give the same value; for `g(x)=1+x` every supported row has loss 1.
- `g(x)−y` is read "g of x minus y", the **error** of the prediction (prediction minus target). ML02 will use the opposite sign, `y−g(x)`, called the **residual**. The square is the same for both.

**How to think about it.**

1. What kind of object is each thing? A **feature** value x is a number (here 0, 1 or 2). A **target** y is a number. The **predictor** g is a function: one input in, one number out. The loss ℓ is a function of two numbers that returns one number that is never negative. `Rhat_D(g)` and `R(g)` are numbers.
2. What are the units? If y is measured in degrees, then g(x) is in degrees, the error is in degrees and the squared loss is in square degrees. The risk has the units of the loss.
3. What is fixed and what varies? In `Rhat_D(g)` the rule g and the rows of D are fixed; the index i runs over the rows. In `R(g)` the rule g and the law p are fixed; the sum runs over every possible pair. Neither formula changes g: that is what "evaluating" means.
4. What would break it? `Rhat_D(g)` needs m ≥ 1 (one over zero is undefined). `R(g)` needs masses that are not negative and add to one. Both need g to give a number for every input that can occur.
5. What is the smallest example? One row `(2,4)` and the rule g(x)=2: the error is `2−4=−2`, the loss is 4, and the empirical risk on that one-row data set is 4.
6. What is it NOT saying? A small `Rhat_D(g)` does not say that `R(g)` is small: D is one sample. The loss does not say whether the prediction is useful for a purpose; it is a chosen rule for counting error.

**By hand, every step.** Use the one-page data set `D = (0,2), (1,1), (1,3), (2,2), (2,4)` and the rule g(x)=2 for every x.

Task A: write the task as four pieces.

1. Inputs: the feature values `x₁,…,x₅ = 0, 1, 1, 2, 2`.
2. Targets: `y₁,…,y₅ = 2, 1, 3, 2, 4`.
3. Rule: g(x)=2. It has one parameter, the constant 2, and here nobody fitted it: it is fixed in advance.
4. Loss: squared error, `ℓ(g(x),y)=(g(x)−y)²`.

Task B: the loss of one prediction, row 5.

1. Read the row: `x₅=2`, `y₅=4`.
2. Predict: `g(2)=2`. (The rule gives 2 for every input.)
3. Error: `g(x₅)−y₅=2−4=−2`. (Prediction minus target.)
4. Square: `(−2)²=(−2)·(−2)=4`. (A negative times a negative is positive.)
5. The loss of this one prediction is 4 square target units.

Task C: the empirical risk, the average over all five rows.

1. Row 1: `g(0)−2=2−2=0`; square 0.
2. Row 2: `g(1)−1=2−1=1`; square 1.
3. Row 3: `g(1)−3=2−3=−1`; square 1.
4. Row 4: `g(2)−2=2−2=0`; square 0.
5. Row 5: `g(2)−4=−2`; square 4 (Task B).
6. Add the five losses: `0+1=1`, `1+1=2`, `2+0=2`, `2+4=6`.
7. Divide by the number of rows, m=5: `6/5=1.2`.
8. So `Rhat_D(g)=6/5`.
9. Check by a different route: group equal losses. Two rows have loss 0, two have loss 1, one has loss 4: `(2·0+2·1+1·4)/5=6/5`. The same.

Task D: the population risk of the same rule under the six-point law (each of the six outcomes has mass 1/6).

1. Outcome (0,0): `(2−0)²=4`.
2. Outcome (0,2): `(2−2)²=0`.
3. Outcome (1,1): `(2−1)²=1`.
4. Outcome (1,3): `(2−3)²=1`.
5. Outcome (2,2): `(2−2)²=0`.
6. Outcome (2,4): `(2−4)²=4`.
7. Weight each by its mass and add: `(1/6)(4+0+1+1+0+4)=(1/6)·10=10/6`. (Distributive law: the common factor 1/6 comes out of the sum.)
8. Reduce: `10/6=5/3≈1.6667`. (Divide top and bottom by 2.)
9. So `R(g)=5/3`, while the five rows gave `Rhat_D(g)=6/5=1.2`. The sample average missed the population value by `5/3−6/5=25/15−18/15=7/15`.

Task E: why a sample average estimates the risk, and how far it typically misses. Here the rows are random: before we draw them, row i is a random pair `(X_i,Y_i)` with the law p, and its loss `L_i=(g(X_i)−Y_i)²` is a random number.

- What is to be shown: (a) the expected value of `Rhat_D(g)` over all possible data sets is exactly `R(g)`; (b) if the rows are also independent, its standard deviation is `sd(L)/√m`.
- What may be assumed: each row has the law p (identically distributed); for (b), the rows are independent; linearity of expectation (lesson 054); the variance of an independent average (lesson 055).

1. `Rhat_D(g)=(1/m)(L₁+⋯+L_m)`. (Definition.)
2. `E[Rhat_D(g)]=(1/m)(E[L₁]+⋯+E[L_m])`. (Linearity of expectation: the expectation of a sum is the sum of the expectations, and a constant factor comes out. Independence is not needed for this step.)
3. Each `E[L_i]=Σ_(x,y) p(x,y)(g(x)−y)²=R(g)`. (Row i has the law p: this is where "identically distributed" is used.)
4. So `E[Rhat_D(g)]=(1/m)·m·R(g)=R(g)`. The estimate is right on average: it is **unbiased**.
5. For the spread, compute the variance of one loss for g=2. The loss takes the values 4, 0, 1, 1, 0, 4, each with mass 1/6. Its mean is `5/3` (Task D).
6. Mean of the squared loss: `(16+0+1+1+0+16)/6=34/6=17/3`.
7. Variance: `E[L²]−(E[L])²=17/3−25/9=51/9−25/9=26/9`. (The shortcut formula of lesson 055.)
8. Standard deviation of one loss: `√(26/9)=√26/3≈5.0990/3≈1.6997`.
9. With independent rows, `Var(Rhat_D(g))=Var(L)/m`, so `sd(Rhat_D(g))=√(26/9)/√m≈1.6997/√m`. (Lesson 055: an independent average of m copies has 1/m of the variance.)
10. Numbers: m=5 gives `1.6997/2.2361≈0.7601`; m=20 gives 0.3801; m=80 gives 0.1900; m=320 gives 0.0950. Each time m is multiplied by 4, √m is multiplied by 2, and the spread halves.

Where each hypothesis is used: "same law for every row" in step 3; "independent rows" only in step 9. If the rows were five copies of one draw, step 4 would still hold and step 9 would fail: the spread would not shrink at all.

**In Python, line by line.** First the loss of one prediction and the running total for the empirical risk, in plain Python.

<!-- run:ML01-01 -->
```python
from fractions import Fraction

# A data set small enough to write on one page: five observed rows (x, y).
rows = [(0, 2), (1, 1), (1, 3), (2, 2), (2, 4)]


def g(x):
    """The rule: predict the constant 2 for every input."""
    return 2


def squared_loss(prediction, target):
    """The loss of one prediction: (prediction - target) squared."""
    return (prediction - target) ** 2


x5, y5 = rows[4]
print("one prediction: x =", x5, " y =", y5, " g(x) =", g(x5),
      " error =", g(x5) - y5, " loss =", squared_loss(g(x5), y5))

total = 0
for i, (x, y) in enumerate(rows, start=1):
    loss = squared_loss(g(x), y)
    total = total + loss
    print("row", i, ": x =", x, " y =", y, " g(x) =", g(x), " loss =", loss, " running total =", total)
m = len(rows)
print("empirical risk =", total, "/", m, "=", Fraction(total, m), "=", total / m)
```

<!-- out:ML01-01 -->
```text
one prediction: x = 2  y = 4  g(x) = 2  error = -2  loss = 4
row 1 : x = 0  y = 2  g(x) = 2  loss = 0  running total = 0
row 2 : x = 1  y = 1  g(x) = 2  loss = 1  running total = 1
row 3 : x = 1  y = 3  g(x) = 2  loss = 1  running total = 2
row 4 : x = 2  y = 2  g(x) = 2  loss = 0  running total = 2
row 5 : x = 2  y = 4  g(x) = 2  loss = 4  running total = 6
empirical risk = 6 / 5 = 6/5 = 1.2
```

- Line 4: `rows` is a list of five tuples. Each tuple is one row `(x, y)`. Say: "rows is the list of pairs zero two, one one, one three, two two, two four."
- Lines 7 to 9: the rule g as a Python function. It ignores its input and returns 2. The rule is a function, not a number.
- Lines 12 to 14: the loss of one prediction. `**` is the power operator; `** 2` squares.
- Line 17: `rows[4]` is the fifth row (Python counts from 0), and `x5, y5 = ...` unpacks the tuple into two names. After it, `x5` holds 2 and `y5` holds 4.
- Lines 18 and 19: Task B. The error is −2 and the loss is 4.
- Line 21: `total` starts at 0, the number that changes nothing when added.
- Line 22: `enumerate(rows, start=1)` gives the pairs `(1, (0, 2))`, `(2, (1, 1))` and so on, so `i` is the row number as people count and `(x, y)` is the row. Say: "for i and the pair x, y in rows, numbered from one."
- Lines 23 and 24: the loss of this row is added to the running total. Compare the printed running totals 0, 1, 2, 2, 6 with step 6 of Task C.
- Line 26: `m` is 5.
- Line 27: `Fraction(total, m)` is the exact fraction 6/5; `total / m` is the float 1.2. Both are the empirical risk.

Now the population risk, by enumerating the law, next to the empirical risk on the five rows. The function names say which is which.

<!-- run:ML01-02 -->
```python
from fractions import Fraction

# The population law of the lesson: six (x, y) outcomes, each with mass 1/6.
law = [(x, 1 + x + e, Fraction(1, 6)) for x in (0, 1, 2) for e in (-1, 1)]
print("outcomes (x, y, mass):", [(x, y, str(p)) for x, y, p in law])
print("masses add to", sum(p for _, _, p in law))


def population_risk(g):
    """R(g) = sum over outcomes of p(x, y) * (g(x) - y)**2."""
    return sum(p * (g(x) - y) ** 2 for x, y, p in law)


def empirical_risk(g, rows):
    """Rhat_D(g) = (1/m) * sum over rows of (g(x_i) - y_i)**2."""
    return Fraction(sum((g(x) - y) ** 2 for x, y in rows), len(rows))


rows = [(0, 2), (1, 1), (1, 3), (2, 2), (2, 4)]
constant_two = lambda x: 2
line = lambda x: 1 + x
for name, g in (("g(x) = 2", constant_two), ("g(x) = 1 + x", line)):
    print(f"{name:13s} population risk R = {str(population_risk(g)):4s}"
          f" empirical risk on the five rows = {empirical_risk(g, rows)}")
```

<!-- out:ML01-02 -->
```text
outcomes (x, y, mass): [(0, 0, '1/6'), (0, 2, '1/6'), (1, 1, '1/6'), (1, 3, '1/6'), (2, 2, '1/6'), (2, 4, '1/6')]
masses add to 1
g(x) = 2      population risk R = 5/3  empirical risk on the five rows = 6/5
g(x) = 1 + x  population risk R = 1    empirical risk on the five rows = 1
```

- Line 4: a list comprehension builds the six outcomes. For each x in 0, 1, 2 and each noise value e in −1, +1 it makes the triple `(x, 1 + x + e, 1/6)`. Say: "law is the list of x, one plus x plus e, one sixth, for x in zero one two, for e in minus one, one."
- Line 6: the masses add to exactly 1, a check that the law is a law.
- Lines 9 to 11: `population_risk` is the formula for `R(g)` with the sum over outcomes written as a generator expression.
- Lines 14 to 16: `empirical_risk` is the formula for `Rhat_D(g)`: the sum of squared errors over rows, divided by the number of rows.
- Lines 20 and 21: `lambda x: 2` is a one-line function; `constant_two` and `line` are two rules.
- The output: for g=2 the population risk is 5/3 and the empirical risk on these five rows is 6/5, Task D's two numbers. For g(x)=1+x both are 1. That second rule is special: its error is always +1 or −1, so every loss is 1 and every sample, of any size, gives exactly 1. Its loss has variance zero, and step 9 of Task E then gives a spread of zero.

Finally the simulation that shows "estimate": draw many samples from the law, compute the empirical risk of g=2 on each, and look at the spread. This is NumPy: `default_rng(0)` is a random number generator started from the seed 0, so the run repeats exactly.

<!-- run:ML01-03 -->
```python
import numpy as np

rng = np.random.default_rng(0)
true_risk = 5 / 3                      # R(g) for g(x) = 2, from the exact enumeration


def draw_rows(m):
    """m independent draws from the six-point law: X uniform on {0,1,2}, E = -1 or +1."""
    x = rng.integers(0, 3, size=m)                 # 0, 1 or 2, each with probability 1/3
    e = rng.choice([-1, 1], size=m)                # -1 or +1, each with probability 1/2
    return x, 1 + x + e


x, y = draw_rows(5)
print("one sample of m = 5 rows: x =", x, " y =", y)
print("its losses:", (2 - y) ** 2, " its empirical risk:", np.mean((2 - y) ** 2))

repeats = 2000
print("   m  mean of the 2000 estimates  std of the estimates  1.6997/sqrt(m)")
for m in (5, 20, 80, 320):
    estimates = np.empty(repeats)
    for r in range(repeats):
        x, y = draw_rows(m)
        estimates[r] = np.mean((2 - y) ** 2)
    print(f"{m:4d} {estimates.mean():27.4f} {estimates.std():21.4f} {1.6997 / np.sqrt(m):15.4f}")
print("true risk R(g) =", round(true_risk, 4))
```

<!-- out:ML01-03 -->
```text
one sample of m = 5 rows: x = [2 1 1 0 0]  y = [2 1 1 0 2]
its losses: [0 1 1 4 0]  its empirical risk: 1.2
   m  mean of the 2000 estimates  std of the estimates  1.6997/sqrt(m)
   5                      1.6555                0.7605          0.7601
  20                      1.6762                0.3849          0.3801
  80                      1.6622                0.1893          0.1900
 320                      1.6672                0.0950          0.0950
true risk R(g) = 1.6667
```

- Line 3: `rng` is the generator. Every call below takes the next numbers from it.
- Lines 7 to 11: `draw_rows(m)` returns two arrays of shape `(m,)`. `rng.integers(0, 3, size=m)` draws m integers from 0 up to but not including 3. `rng.choice([-1, 1], size=m)` picks −1 or +1 m times with equal probability. `1 + x + e` is computed position by position.
- Lines 14 to 16: one sample of five rows and its empirical risk. Each loss is `(2 − y)²`; `np.mean` averages them. This particular sample gives 1.2, not 5/3.
- Lines 18 to 25: for each m, 2000 samples. `estimates` is an array of 2000 empirical risks. `.mean()` is their average and `.std()` their standard deviation.
- Read the table column by column. The mean of the estimates sits near 1.6667 for every m: unbiased, as Task E step 4 says. The standard deviation falls 0.76, 0.38, 0.19, 0.095, matching `1.6997/√m` from Task E step 10 to two decimals. Each estimate is one sample's guess; a bigger sample guesses closer.

**Picture.**

![Five black points at (0,2), (1,1), (1,3), (2,2), (2,4) and a horizontal blue line at height 2 for the rule g(x)=2. From each point a vertical orange segment reaches the line, and a hatched square with that segment as its side is labelled with its loss: 0, 1, 1, 0 and 4. The title says the areas add to 6 and the empirical risk is 6/5.](../../../figures/ML01_one_page_losses.png)

Look first at the blue line: it is the rule, the same prediction 2 at every x. Then look at each black point: the vertical orange segment is the error, and the hatched square built on it has area equal to the squared loss (the axes use the same scale, so a square looks square). Row 5 at (2,4) is 2 units from the line, so its square has area 4; rows 1 and 4 sit on the line and have no square. Conclude: the empirical risk is the total hatched area divided by the number of points, `6/5`, and one far point contributes more than the two near points together.

![Left: for each sample size m = 5, 20, 80, 320, a vertical cloud of 2000 blue dots, each the empirical risk of g(x)=2 on one sample, with a black square and bar for their mean and standard deviation and a dashed orange line at the true risk 5/3. The clouds narrow as m grows. Right: the standard deviations on log-log axes fall on a green line of slope minus one half.](../../../figures/ML01_risk_estimates.png)

Read the left panel from left to right. Each dot is one possible data set's empirical risk. At m=5 the dots spread from 0 to 4 and sit in bands, because an average of five numbers from {0, 1, 4} can take only a few values. The dashed line, the true risk 5/3, runs through the middle of every cloud: on average the estimate is right. The clouds narrow as m grows. The right panel plots the measured spreads against m on logarithmic axes: they fall on the line `√(26/9)/√m`. Conclude: an empirical risk is one draw from a cloud centred on the population risk, and its typical miss shrinks like one over the square root of the number of rows.

Regression against classification, each with three examples. In **regression** the target is a number and the prediction is a number. In **binary classification** the target is one of two labels, written 0 and 1, and many models first output p, a probability that the label is 1, then turn it into a label with a **decision rule** such as "predict 1 when p ≥ 0.5".

**Say it aloud.**

- Absolute loss `|g(x)−y|`: "the absolute value of g of x minus y": the distance from prediction to target, without squaring.
- **Zero-one loss** `1[label ≠ y]`: "one if the predicted label is not y, zero otherwise." The bracket `1[...]` is read "indicator of": it is 1 when the statement inside is true and 0 when it is false. Its average over rows is the **error rate**; one minus it is the **accuracy**.
- **Log loss** `−ln p_y`: "minus the natural log of p sub y", where `p_y` is the probability the model gave to the label that actually occurred. For a label-1 row `p_y=p`; for a label-0 row `p_y=1−p`. This is the binary case of the **cross-entropy** loss that trains language models. Lesson 014 defined the natural logarithm ln; its unit here is the nat.

**By hand, every step.**

Task F (regression): targets `y = 3, 5, 2`, predictions `5/2, 5, 4`.

1. Errors, prediction minus target: `5/2−3=5/2−6/2=−1/2`; `5−5=0`; `4−2=2`.
2. Squares: `(−1/2)²=1/4`; `0²=0`; `2²=4`.
3. Sum of squares: `1/4+0+4=1/4+16/4=17/4`.
4. Mean squared error: `(17/4)/3=17/12≈1.4167`.
5. Absolute values: `1/2`, `0`, `2`.
6. Sum: `1/2+0+2=5/2`. Mean absolute error: `(5/2)/3=5/6≈0.8333`.
7. Compare: row 3's error of 2 contributes 4 of the 17/4 to the squared sum (94 percent), but 2 of the 5/2 to the absolute sum (80 percent). Squaring makes the large error dominate.

Task G (classification): labels `y = 1, 0, 1`, model probabilities of label 1 `p = 0.8, 0.3, 0.4`, decision rule "label 1 when p ≥ 0.5".

1. Row 1: p=0.8 ≥ 0.5, predicted label 1; true label 1; zero-one loss 0. Probability given to the true label: `p_y=0.8`. Log loss: `−ln 0.8≈0.2231`.
2. Row 2: p=0.3 < 0.5, predicted label 0; true label 0; zero-one loss 0. `p_y=1−0.3=0.7`. Log loss: `−ln 0.7≈0.3567`.
3. Row 3: p=0.4 < 0.5, predicted label 0; true label 1; zero-one loss 1. `p_y=0.4`. Log loss: `−ln 0.4≈0.9163`.
4. Error rate: `(0+0+1)/3=1/3`. Accuracy: `2/3`.
5. Mean log loss: `−[ln(0.8)+ln(0.7)+ln(0.4)]/3≈0.4987` nats, rounded to four decimals after averaging. Averaging the separately rounded costs gives `(0.2231+0.3567+0.9163)/3=1.4961/3=0.4987`, the same four-decimal result here.
6. Compare rows 1 and 2: both are correct, so their zero-one losses are equal (0), but their log losses differ, because row 2 was less sure (0.7 against 0.8). The zero-one loss sees only the label; the log loss sees the confidence.
7. Check row 1 by a different route: `e^(−0.2231)≈0.8000`, so `−ln 0.8≈0.2231` is right.

**In Python, line by line.**

<!-- run:ML01-04 -->
```python
import math
from fractions import Fraction

# Regression: the target is a number, the prediction is a number.
targets = [3, 5, 2]
predictions = [Fraction(5, 2), 5, 4]
print("regression")
for y, yhat in zip(targets, predictions):
    print(f"  y = {y}  prediction = {str(yhat):3s}  error = {str(yhat - y):4s}"
          f"  squared = {str((yhat - y) ** 2):4s}  absolute = {abs(yhat - y)}")
mse = sum((yhat - y) ** 2 for y, yhat in zip(targets, predictions)) / 3
mae = sum(abs(yhat - y) for y, yhat in zip(targets, predictions)) / 3
print("  mean squared error =", mse, "approximately", round(float(mse), 4))
print("  mean absolute error =", mae, "approximately", round(float(mae), 4))

# Binary classification: the target is a label 0 or 1; the model gives p = probability of label 1.
labels = [1, 0, 1]
probabilities = [0.8, 0.3, 0.4]
print("classification")
zero_one, log_losses = [], []
for y, p in zip(labels, probabilities):
    label = 1 if p >= 0.5 else 0                       # decision rule: threshold 0.5
    zero_one.append(0 if label == y else 1)            # zero-one loss: 1 for a wrong label
    p_true = p if y == 1 else 1 - p                    # probability given to the true label
    log_losses.append(-math.log(p_true))               # log loss: minus natural log of that
    print(f"  y = {y}  p = {p}  predicted label = {label}  zero-one loss = {zero_one[-1]}"
          f"  p(true label) = {p_true:.1f}  log loss = {log_losses[-1]:.4f}")
print("  error rate (mean zero-one loss) =", Fraction(sum(zero_one), 3))
print("  mean log loss =", round(sum(log_losses) / 3, 4))
```

<!-- out:ML01-04 -->
```text
regression
  y = 3  prediction = 5/2  error = -1/2  squared = 1/4   absolute = 1/2
  y = 5  prediction = 5    error = 0     squared = 0     absolute = 0
  y = 2  prediction = 4    error = 2     squared = 4     absolute = 2
  mean squared error = 17/12 approximately 1.4167
  mean absolute error = 5/6 approximately 0.8333
classification
  y = 1  p = 0.8  predicted label = 1  zero-one loss = 0  p(true label) = 0.8  log loss = 0.2231
  y = 0  p = 0.3  predicted label = 0  zero-one loss = 0  p(true label) = 0.7  log loss = 0.3567
  y = 1  p = 0.4  predicted label = 0  zero-one loss = 1  p(true label) = 0.4  log loss = 0.9163
  error rate (mean zero-one loss) = 1/3
  mean log loss = 0.4987

```

- Line 6: one prediction is the exact fraction 5/2, so every printed error and square stays exact.
- Line 8: `zip(targets, predictions)` pairs the k-th target with the k-th prediction. Say: "for y and y hat in zip of targets and predictions."
- Lines 9 and 10: an f-string prints each value; `:3s` pads a string to three characters so the columns line up.
- Lines 11 and 12: the two averages of Task F, exactly 17/12 and 5/6.
- Line 22: the decision rule, written as a conditional expression: "label is one if p is at least one half, else zero."
- Line 23: the zero-one loss of the row.
- Line 24: the probability the model gave to the label that occurred.
- Line 25: `math.log` is the natural logarithm (base e). The minus sign makes the loss positive, because the log of a number below 1 is negative.
- The output repeats Task G: zero-one losses 0, 0, 1; log losses 0.2231, 0.3567, 0.9163; mean log loss 0.4987.

**Picture.**

![Left: squared loss (blue parabola) and absolute loss (orange dashed V) against the error from −2.5 to 2.5, with the three regression rows marked at errors −1/2, 0 and 2. Right: log loss −ln p (blue curve) and zero-one loss (orange dashed step, 1 below 0.5 and 0 above) against the probability given to the true label, with the three classification rows marked at 0.8, 0.7 and 0.4.](../../../figures/ML01_losses.png)

In the left panel the horizontal axis is the error, prediction minus target, in target units, and the vertical axis is the loss of one prediction. Write the error as e. For `0<|e|<1`, `e²<|e|`, so the parabola lies below the V; for `|e|>1`, it lies above the V. The two losses are equal at `e=−1,0,1`. Compare the square with the absolute error: at row 1, `e=−1/2` gives `e²=1/4<|e|=1/2`, although `1/4>−1/2`. At row 3's error of 2 the losses are 4 and 2. In the right panel the horizontal axis is the probability the model gave to the label that occurred. The zero-one step is flat on each side of 0.5: it cannot tell 0.7 from 0.8. The log-loss curve falls smoothly and rises without limit as that probability approaches 0. (For a label-0 row with p exactly 0.5 the rule predicts 1, a wrong label, although the probability of the true label is 0.5; the step drawn here ignores that single boundary point.) Conclude: the loss is a choice that decides which mistakes count most.

**Common mistake.** Squaring the average error instead of averaging the squared errors. Positive and negative errors cancel before the square is taken.

<!-- run:ML01-05 -->
```python
from fractions import Fraction

rows = [(0, 2), (1, 1), (1, 3), (2, 2), (2, 4)]
for name, g in (("g(x) = 2", lambda x: 2), ("g(x) = 1 + x", lambda x: 1 + x)):
    errors = [g(x) - y for x, y in rows]
    mean_error = Fraction(sum(errors), len(errors))
    wrong = mean_error ** 2                                       # square of the average error
    right = Fraction(sum(e * e for e in errors), len(errors))     # average of the squared errors
    print(f"{name:13s} errors {errors}  (mean error)^2 = {str(wrong):5s}  mean of squared errors = {right}")
```

<!-- out:ML01-05 -->
```text
g(x) = 2      errors [0, 1, -1, 0, -2]  (mean error)^2 = 4/25   mean of squared errors = 6/5
g(x) = 1 + x  errors [-1, 1, -1, 1, -1]  (mean error)^2 = 1/25   mean of squared errors = 1
```

How to notice it: the wrong number is far too small (4/25 instead of 6/5), and for a rule whose errors are +1 and −1 it is almost zero although no prediction is exact. Write the formula with the square inside the sum, `(1/m)Σ(g(x_i)−y_i)²`, and check one row by hand. The square of the average error has its own name, the squared **bias** of the rule on these rows; it measures a systematic shift, not the size of the errors.

**Why a researcher cares.** Every training loss you will watch is an empirical risk. In `code/01_first_taste.py` line 234, `loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())` is the mean log loss over the tokens of one batch: the classification loss of Task G, with one class per vocabulary entry ([Math 4A, section 4A.24](../../../../tutorial/00_math_foundations_4a_chance_to_cross_entropy.md) builds cross-entropy by hand; [Chapter 10, section 10.2](../../../../tutorial/10_training_and_inference.md) gives it for the Transformer). In `code/03_train_tiny_gpt.py` lines 128 to 134 the validation loss averages eight batches, and the comment on line 133 says why: "one batch is too noisy". That is Task E: one batch is a small sample, and its average scatters around the risk. [Chapter 42, section 42.1](../../../../tutorial/42_evaluation.md) says the same for evaluation scores: a score "estimates a property of a request population", and its standard error shrinks like `1/√n`. A researcher who reads one batch's loss, or one small evaluation, as the model's quality will report noise as a finding.

## Glossary and spoken notation

| Symbol/term | Read aloud | Exact role |
| --- | --- | --- |
| p(x,y) | “joint mass at x and y” | Probability of that finite outcome |
| q(x)=Σ_y p(x,y) | “marginal mass at x” | Probability of the input value |
| μ(x)=E[Y given X=x] | “conditional mean at x” | Mean response when q(x)>0 |
| v(x)=Var(Y given X=x) | “conditional variance at x” | Squared response spread around μ(x) |
| R(g), Rhat_D(g) | “risk of g”, “empirical risk of g on D” | Population quantity versus observed mean |
| Baseline | “reference predictor” | A simple, explicitly fitted comparison, not necessarily a lower bound |
| Hyperparameter | “setting outside the parameter fit” | A model/algorithm choice, possibly selected on validation |
| Leakage | “information crosses a forbidden role boundary” | Evaluation information changes a fit or selection |
| Seal | “freeze the selected computation” | Immutable bytes/hash of complete model and fit/selection metadata |

A conditional mean at zero marginal mass is not uniquely determined by the
joint law. Do not read a stored display convention as a scientific estimate.

### Step by step: the symbols of the table, computed on the six-point law

This part takes each row of the table and computes it for the six-point law, plus an input x=3 that has zero mass, so that every symbol has a number attached before the proof uses it.

**Say it aloud.**

- `q(x)=Σ_y p(x,y)`: "q of x equals the sum over y of p of x comma y." By meaning: "the probability that the input takes the value x, whatever the target is." It is called the **marginal** mass because it was once written in the margin of a table of joint masses.
- `p(x,y)/q(x)`: "p of x comma y over q of x", the **conditional mass** of y given x: "among the outcomes with input x, the share that has target y." Write it only when `q(x)>0`.
- `μ(x)=E[Y given X=x]`: "mu of x equals the expected value of Y given that X equals x." By meaning: "the average target among outcomes with input x, weighted by the conditional masses." The Greek letter μ is read "mu".
- `v(x)=Var(Y given X=x)`: "v of x equals the variance of Y given X equals x": "the average squared distance of the target from μ(x), among outcomes with input x."
- Do not say "q of x is the probability of x and y". It sums over y; y is gone.
- **Hyperparameter**, **leakage** and **seal** are defined in later sections where they are used; here, note that "baseline" in the table means a simple rule fitted by an explicit procedure, so it can be beaten, and nothing guarantees that it is the worst possible rule.

**How to think about it.**

1. What kind of object is each? `p` is a function of two values that returns a probability. `q`, `μ` and `v` are functions of the input only. Each returns one number for each x.
2. What is fixed and what varies? Inside `q(x)` the input x is fixed and y runs over its possible values. The same in `μ(x)` and `v(x)`.
3. What would break it? `q(x)=0`: then `p(x,y)/q(x)` is zero divided by zero, which has no value. `μ(x)` and `v(x)` are not defined there; the lesson stores 0 as a labelled display convention.
4. What is the smallest example? One input with two equally likely targets 0 and 2: `q=1`, conditional masses 1/2 and 1/2, `μ=1`, `v=1`.
5. What is it NOT saying? `μ(x)` is not a prediction that any one outcome will equal; at x=0 the target is 0 or 2, never 1. It is the best constant guess under squared loss, which the next section proves.

**By hand, every step.** The joint masses are `p(x,y)=1/6` for the six pairs `(0,0), (0,2), (1,1), (1,3), (2,2), (2,4)`, and `p(3,0)=0`.

Task A: the marginal masses.

1. `q(0)=p(0,0)+p(0,2)=1/6+1/6=2/6=1/3`.
2. `q(1)=p(1,1)+p(1,3)=1/3`. (Same arithmetic.)
3. `q(2)=p(2,2)+p(2,4)=1/3`.
4. `q(3)=p(3,0)=0`.
5. Check: `1/3+1/3+1/3+0=1`. The marginal masses form a law on the inputs.

Task B: conditional masses, mean and variance at x=0.

1. Conditional mass of y=0: `p(0,0)/q(0)=(1/6)/(1/3)=(1/6)·3=1/2`. (Dividing by a fraction multiplies by its reciprocal.)
2. Conditional mass of y=2: `(1/6)/(1/3)=1/2`.
3. Check: `1/2+1/2=1`. The conditional masses add to one; this is the fact that the proof of the next section uses.
4. `μ(0)=0·(1/2)+2·(1/2)=0+1=1`.
5. Deviations from μ(0): `0−1=−1` and `2−1=1`.
6. Squared deviations: `1` and `1`.
7. `v(0)=1·(1/2)+1·(1/2)=1`.
8. In the same way `μ(1)=(1+3)/2=2`, `v(1)=1`, `μ(2)=(2+4)/2=3`, `v(2)=1`. So `μ(x)=1+x` and `v(x)=1` at every input with positive mass.
9. Check by a different route: the target is `1+x+E` with `E=±1`. The mean of E is 0, so `μ(x)=1+x+0`; the variance of E is `(1+1)/2=1`, and adding the constant `1+x` does not change a variance (lesson 055), so `v(x)=1`.

Task C: x=3. `q(3)=0`, so the conditional mass `p(3,0)/q(3)=0/0` has no value. No `μ(3)` or `v(3)` exists. The display convention writes `μ(3)=v(3)=0` with the label "arbitrary zero-mass convention".

**In Python, line by line.**

<!-- run:ML01-06 -->
```python
from fractions import Fraction

# Joint masses p(x, y) of the six-point law, plus an input x = 3 that has zero total mass.
p = {(0, 0): Fraction(1, 6), (0, 2): Fraction(1, 6),
     (1, 1): Fraction(1, 6), (1, 3): Fraction(1, 6),
     (2, 2): Fraction(1, 6), (2, 4): Fraction(1, 6),
     (3, 0): Fraction(0)}

for x in sorted({x for x, _ in p}):
    outcomes = [(y, mass) for (xx, y), mass in p.items() if xx == x]
    q = sum(mass for _, mass in outcomes)                 # marginal mass q(x) = sum over y of p(x, y)
    if q == 0:
        print(f"x = {x}: q(x) = 0, conditional law undefined; display mu = v = 0 by convention")
        continue
    conditional = [(y, mass / q) for y, mass in outcomes]   # p(x, y) / q(x)
    mu = sum(y * w for y, w in conditional)                 # conditional mean
    v = sum((y - mu) ** 2 * w for y, w in conditional)      # conditional variance
    shown = ", ".join(f"P(Y={y} | X={x}) = {w}" for y, w in conditional)
    print(f"x = {x}: q(x) = {q}; {shown}; mu(x) = {mu}; v(x) = {v}")
```

<!-- out:ML01-06 -->
```text
x = 0: q(x) = 1/3; P(Y=0 | X=0) = 1/2, P(Y=2 | X=0) = 1/2; mu(x) = 1; v(x) = 1
x = 1: q(x) = 1/3; P(Y=1 | X=1) = 1/2, P(Y=3 | X=1) = 1/2; mu(x) = 2; v(x) = 1
x = 2: q(x) = 1/3; P(Y=2 | X=2) = 1/2, P(Y=4 | X=2) = 1/2; mu(x) = 3; v(x) = 1
x = 3: q(x) = 0, conditional law undefined; display mu = v = 0 by convention
```

- Lines 4 to 7: `p` is a dictionary. Each key is a pair `(x, y)`; each value is its mass as an exact fraction. Say: "p maps the pair zero zero to one sixth, …".
- Line 9: `{x for x, _ in p}` is a set of the inputs that appear (a set drops repeats); `sorted` puts them in order 0, 1, 2, 3. The underscore `_` is a name for a value we do not use.
- Line 10: `outcomes` collects the `(y, mass)` pairs whose input is x. `p.items()` gives each key and value.
- Line 11: Task A, the marginal mass.
- Lines 12 to 14: the zero-mass test comes BEFORE any division. `continue` skips to the next x.
- Line 15: Task B steps 1 and 2: each conditional mass is the joint mass divided by q.
- Lines 16 and 17: Task B steps 4 to 7.
- The output gives `q=1/3`, conditional masses 1/2, `μ(x)=1+x` and `v(x)=1` for x = 0, 1, 2, and the undefined case for x=3.

**Picture.**

![A grid with input value x from 0 to 3 across and target value y from 0 to 4 up. Six filled blue circles mark the outcomes (0,0), (0,2), (1,1), (1,3), (2,2), (2,4), each labelled p = 1/6. Orange diamonds mark mu(0)=1, mu(1)=2, mu(2)=3 halfway between each pair, with green dashed bars from mu(x)−1 to mu(x)+1. At x=3 a hollow grey circle at y=0 is labelled p = 0, and the text says no conditional mean exists. Under each column q(x) is written: 1/3, 1/3, 1/3, 0.](../../../figures/ML01_joint_law.png)

Look first at the columns: each column is one input value, and the number under it is `q(x)`, the total mass in that column. Then look within a column: the two filled circles are the possible targets, and the orange diamond halfway between them is `μ(x)`, the conditional mean. The green dashed bar runs one unit above and below the diamond: every target lies exactly 1 from `μ(x)`, so the squared deviation is always 1 and `v(x)=1`. The fourth column has a hollow circle with mass 0: there is nothing to average. Conclude: `q`, `μ` and `v` are column summaries of the joint table, and a column with no mass has no summary.

**Why a researcher cares.** A language model's softmax output is an estimate of a conditional law: the probability of each next token given the context, the analogue of `p(x,y)/q(x)` with the context as x ([Math 4A, section 4A.9](../../../../tutorial/00_math_foundations_4a_chance_to_cross_entropy.md) computes conditional probabilities from a count table). A context absent from a finite training sample has no directly observed continuation there. It need not have zero population mass: here `q(2)=1/3`, yet m iid training rows omit x=2 with probability `(2/3)^m`. Predictions there can depend on parameters learned from other inputs. For example, the affine rule through `(0,0),(1,1)` predicts 2 at x=2, while the rule through `(0,0),(1,3)` predicts 6 there. Neither sample contains x=2. The stipulated zero-mass input x=3 is a different case.

## Why the conditional mean minimizes finite squared risk

Fix an input x with q(x)>0. Its conditional masses are p(x,y)/q(x). Define
μ(x) as their weighted mean and v(x) as their weighted squared deviation.
Expand the error around that mean:

```text
g(x)−y = (g(x)−μ(x)) + (μ(x)−y)
(g(x)−y)² = (g(x)−μ(x))² + (μ(x)−y)²
             + 2(g(x)−μ(x))(μ(x)−y).
```

The conditional mean of μ(x)−Y is zero, because Σ_y p(x,y)/q(x)=1 and
Σ_y y p(x,y)/q(x)=μ(x). The cross term therefore vanishes. Multiply by q(x)
and sum inputs to obtain the finite identity

`R(g)=Σ_x q(x)v(x)+Σ_x q(x)(g(x)−μ(x))²`.

The first term is response variability that this feature cannot predict under
the stipulated law. The second is nonnegative, and is zero for g=μ on all
positive-mass inputs. This proves conditional-mean optimality among unrestricted
finite-valued predictors for this finite squared-loss task. It does not prove
that a chosen model family contains μ or that a fitting algorithm will find it.

At q(x)=0, nonnegative joint masses imply every p(x,y)=0. No division is made.
Our display stores μ(x)=v(x)=0, labels them **arbitrary zero-mass conventions**,
and assigns zero contribution to both terms. All contributions at that input
are zero whatever finite value g(x) has. If a future shifted law gives the input
positive mass, a conditional response model must be supplied; the old convention
provides no prediction guarantee. Implementations skip zero masses before
squaring, rather than computing zero times an undefined or overflowing quantity.

For a family G the best possible squared approximation term is an infimum over
g in G. An infimum need not be attained. Splitting a fitted model's remaining
error into estimation and optimization terms requires additional definitions;
the finite identity alone does not supply every learning-theory decomposition.

### Step by step: the proof that the conditional mean is the best squared-loss rule

This part slows down the add-and-subtract expansion, the vanishing cross term, the identity `R(g)=Σ_x q(x)v(x)+Σ_x q(x)(g(x)−μ(x))²`, the zero-mass rule, and what "infimum" means.

**Say it aloud.**

- `g(x)−y = (g(x)−μ(x)) + (μ(x)−y)`: "g of x minus y equals, g of x minus mu of x, plus, mu of x minus y." By meaning: "the error splits into how far the prediction is from the conditional mean, plus how far the conditional mean is from the target." Nothing has changed: μ(x) was added and subtracted.
- "The cross term" is `2(g(x)−μ(x))(μ(x)−y)`: "two times g of x minus mu of x times mu of x minus y." It is called cross because it multiplies one part by the other.
- `R(g)=Σ_x q(x)v(x)+Σ_x q(x)(g(x)−μ(x))²`: "R of g equals the sum over x of q of x times v of x, plus the sum over x of q of x times g of x minus mu of x, squared." By meaning: "the risk of any rule is the noise that no rule can remove, plus the mass-weighted squared distance of the rule from the conditional mean."
- **Infimum**, written inf: "the greatest lower bound." For a set of numbers, the infimum is the largest number that no member of the set goes below. It need not belong to the set: the numbers `1, 1/2, 1/3, …` have infimum 0 and none of them equals 0. That is what "an infimum need not be attained" means.

**How to think about it.**

1. What is to be shown? An identity between two numbers, `R(g)` on the left and noise plus approximation on the right, for every rule g that gives a finite number at every input.
2. What is the trick? Adding and subtracting the same number, μ(x), changes nothing, and it turns one square into two squares plus a cross term that averages to zero.
3. What is fixed and what varies? In steps 1 to 9 below the input x is fixed, so `c=g(x)` is one number and `μ(x)` is one number; only y varies.
4. Which hypotheses are used where? `q(x)>0` to divide by it; masses that are not negative to handle `q(x)=0`; finiteness of the law to regroup the sum.
5. What does it NOT say? It does not say that a line, or any chosen family of rules, can equal μ; it does not say that fitting on data finds μ; and it is about squared loss only (see the counterexample below).

**By hand, every step.**

Task A: the identity at one input with numbers. Take x=0, where the targets 0 and 2 each have conditional mass 1/2, so `μ(0)=1` and `v(0)=1`. Take the prediction `c=g(0)=2`.

1. Direct: the expected squared loss at x=0 is `(1/2)(2−0)²+(1/2)(2−2)²=(1/2)·4+(1/2)·0=2`.
2. Decomposition: `v(0)+(c−μ(0))²=1+(2−1)²=1+1=2`.
3. Both are 2.
4. The best c at x=0 is `μ(0)=1`, with value `v(0)+0=1`. Direct check: `(1/2)(1−0)²+(1/2)(1−2)²=1/2+1/2=1`.

Task B: the proof, slowed down.

- What is to be shown: for every finite-valued g, `R(g)=Σ_x q(x)v(x)+Σ_x q(x)(g(x)−μ(x))²`, where both sums run over the inputs with `q(x)>0`; and `R(g) ≥ R(μ)`.
- What may be assumed: the law is finite, its masses are not negative and add to 1; the definitions of q, μ and v; the algebra rule `(a+b)²=a²+2ab+b²`; a finite sum may be split, regrouped and have a common factor taken out.

1. Fix an input x with `q(x)>0`. Write `c=g(x)`, `μ=μ(x)`, and `w_y=p(x,y)/q(x)` for the conditional mass of y. (Notation only.)
2. `c−y=(c−μ)+(μ−y)`. (Add and subtract μ.)
3. `(c−y)²=(c−μ)²+2(c−μ)(μ−y)+(μ−y)²`. (The rule `(a+b)²=a²+2ab+b²` with `a=c−μ`, `b=μ−y`.)
4. Multiply both sides by `w_y` and add over y: `Σ_y w_y(c−y)² = (c−μ)²Σ_y w_y + 2(c−μ)Σ_y w_y(μ−y) + Σ_y w_y(μ−y)²`. (Distributive law; `c−μ` does not depend on y, so it comes out of each sum.)
5. `Σ_y w_y = Σ_y p(x,y)/q(x) = q(x)/q(x) = 1`. (Definition of q; division allowed because `q(x)>0`. This is where that hypothesis is used.)
6. `Σ_y w_y(μ−y) = μΣ_y w_y − Σ_y w_y y = μ·1 − μ = 0`. (Split the sum; step 5; the definition `μ=Σ_y w_y y`.) The cross term is zero.
7. `Σ_y w_y(μ−y)² = v(x)`. (Definition of the conditional variance.)
8. Substitute steps 5, 6 and 7 into step 4: `Σ_y w_y(c−y)² = (c−μ)² + v(x)`.
9. Multiply by `q(x)`, using `q(x)w_y=p(x,y)`: `Σ_y p(x,y)(g(x)−y)² = q(x)v(x) + q(x)(g(x)−μ(x))²`.
10. Now an input with `q(x)=0`. The masses `p(x,y)` are not negative and add to 0, so each is 0 (a sum of numbers that are not negative is zero only when each is zero). So `Σ_y p(x,y)(g(x)−y)²=0` for any finite `g(x)`, and the convention gives that input zero contribution on the right. No division happens.
11. Add step 9 over all inputs with positive mass and step 10 over the others. The left sides add up to `Σ_(x,y) p(x,y)(g(x)−y)² = R(g)`. (Regrouping a finite sum by its x value; this is where finiteness is used.)
12. Therefore `R(g)=Σ_x q(x)v(x)+Σ_x q(x)(g(x)−μ(x))²`.
13. Each term of the second sum is a mass that is not negative times a square, so the second sum is ≥ 0. It equals 0 when `g(x)=μ(x)` at every input with positive mass. So `R(g) ≥ Σ_x q(x)v(x) = R(μ)`, for every g.

Where each hypothesis is used: `q(x)>0` in step 5; masses that are not negative in steps 10 and 13; finiteness in step 11; squared loss in step 3. Check the identity with the six-point law and g=2: noise `(1/3)(1+1+1)=1`, approximation `(1/3)[(2−1)²+(2−2)²+(2−3)²]=2/3`, total `5/3`, the direct value of the previous part.

Task C: the counterexample when the loss is not squared. Let the target at one input be 0, 0 or 3, each with mass 1/3, and use the absolute loss `|c−Y|`.

1. The mean is `(0+0+3)/3=1`.
2. Expected absolute loss at c=1: `(1/3)(|1−0|+|1−0|+|1−3|)=(1/3)(1+1+2)=4/3`.
3. At c=0, the **median** (the middle value when the targets are sorted: 0, 0, 3): `(1/3)(0+0+3)=1`.
4. `1<4/3`, so the mean is not the best constant under absolute loss. The proof used the square in step 3; a different loss has a different best rule.
5. To find the minimum over every real c, write `A(c)=(2|c|+|c−3|)/3`. Split at 0 and 3, where an absolute value changes its formula.
6. If `c≤0`, then `|c|=−c` and `|c−3|=3−c`. Thus `A(c)=(−2c+3−c)/3=1−c`, which decreases to 1 as c reaches 0.
7. If `0≤c≤3`, then `|c|=c` and `|c−3|=3−c`. Thus `A(c)=(2c+3−c)/3=1+c/3`, which increases from 1.
8. If `c≥3`, then `A(c)=(2c+c−3)/3=c−1≥2`. Therefore the unique global minimum is `A(0)=1`. This checks the values between and beyond the grid points below.

For any equally weighted finite sample, a median minimizes absolute loss. To see why, sort the targets and pair the smallest with the largest, then the next smallest with the next largest. For a pair `u≤v`, the triangle inequality gives `|c−u|+|c−v|≥v−u`, with equality exactly for `u≤c≤v`. Every such interval contains the middle target (odd sample size) or the interval between the two middle targets (even sample size). Choosing c there minimizes every pair. With an odd sample, it also makes the unpaired middle target's loss zero. Dividing the sum by the sample size preserves the minimum.

**In Python, line by line.** SymPy (the symbolic algebra library) can expand and compare expressions with a letter in them, so it checks the algebra of Task B for every value of c at once.

<!-- run:ML01-07 -->
```python
import sympy as sp

c = sp.symbols("c", real=True)                 # the prediction g(x) at the fixed input x = 0
ys = [0, 2]                                    # the two targets possible at x = 0
w = [sp.Rational(1, 2), sp.Rational(1, 2)]     # their conditional masses p(0, y) / q(0)

mu = sum(wi * yi for wi, yi in zip(w, ys))
v = sum(wi * (yi - mu) ** 2 for wi, yi in zip(w, ys))
conditional_risk = sum(wi * (c - yi) ** 2 for wi, yi in zip(w, ys))
print("mu =", mu, " v =", v)
print("E[(c - Y)^2 | X = 0] expanded:", sp.expand(conditional_risk))
print("v + (c - mu)^2 expanded:      ", sp.expand(v + (c - mu) ** 2))
print("difference simplifies to:", sp.simplify(conditional_risk - (v + (c - mu) ** 2)))
cross = sum(wi * 2 * (c - mu) * (mu - yi) for wi, yi in zip(w, ys))
print("cross term 2 E[(c - mu)(mu - Y) | X = 0] =", sp.simplify(cross))
print("best c:", sp.solve(sp.diff(conditional_risk, c), c), " smallest value:", conditional_risk.subs(c, mu))

# The same identity for any two targets y1, y2 with masses w1 and 1 - w1.
y1, y2, w1 = sp.symbols("y1 y2 w1", real=True)
mu_g = w1 * y1 + (1 - w1) * y2
left = w1 * (c - y1) ** 2 + (1 - w1) * (c - y2) ** 2
right = w1 * (y1 - mu_g) ** 2 + (1 - w1) * (y2 - mu_g) ** 2 + (c - mu_g) ** 2
print("general two-outcome identity holds:", sp.expand(left - right) == 0)
```

<!-- out:ML01-07 -->
```text
mu = 1  v = 1
E[(c - Y)^2 | X = 0] expanded: c**2 - 2*c + 2
v + (c - mu)^2 expanded:       c**2 - 2*c + 2
difference simplifies to: 0
cross term 2 E[(c - mu)(mu - Y) | X = 0] = 0
best c: [1]  smallest value: 1
general two-outcome identity holds: True
```

- Line 3: `c` is a symbol, a letter SymPy keeps unevaluated. `real=True` says it stands for a real number.
- Line 5: `sp.Rational(1, 2)` is SymPy's exact one half (like `Fraction`).
- Lines 7 to 9: μ, v and the expected squared loss at x=0 as expressions. Only the last one contains c.
- Lines 11 and 12: `sp.expand` multiplies out the brackets. Both sides become `c**2 - 2*c + 2`: the identity of step 8 at x=0.
- Line 13: the difference simplifies to 0 for every c.
- Lines 14 and 15: the cross term of step 6 is 0.
- Line 16: `sp.diff(..., c)` is the derivative in c (lesson 039); setting it to zero and solving gives c=1, the conditional mean, and the smallest value is 1, the noise v.
- Lines 19 to 23: the same identity with letters for the two targets and their masses; `expand(left - right) == 0` is `True`, so it holds for every two-outcome conditional law, not only this one.

The counterexample of Task C, by enumeration over a grid of constants:

<!-- run:ML01-08 -->
```python
from fractions import Fraction

targets = [0, 0, 3]                                  # equally likely targets at one input
mean = Fraction(sum(targets), 3)
grid = [Fraction(k, 4) for k in range(0, 13)]        # constants 0, 1/4, ..., 3


def expected_abs(c):
    return sum(abs(c - y) for y in targets) / 3


def expected_sq(c):
    return sum((c - y) ** 2 for y in targets) / 3


best_abs = min(grid, key=expected_abs)
best_sq = min(grid, key=expected_sq)
print("mean =", mean, " median =", sorted(targets)[1])
print("absolute loss: at the mean", expected_abs(mean), "; best on the grid c =", best_abs,
      "with", expected_abs(best_abs))
print("squared loss:  at the mean", expected_sq(mean), "; best on the grid c =", best_sq,
      "with", expected_sq(best_sq))
```

<!-- out:ML01-08 -->
```text
mean = 1  median = 0
absolute loss: at the mean 4/3 ; best on the grid c = 0 with 1
squared loss:  at the mean 2 ; best on the grid c = 1 with 2
```

- Line 5: a grid of 13 constants, 0 to 3 in steps of 1/4.
- Lines 16 and 17: `min(grid, key=f)` returns the grid value with the smallest `f`. Say: "the minimum over the grid, judged by expected absolute loss."
- The output: on this grid the best constant under absolute loss is 0 (the median); Task C proves it is also the minimum over all real constants, with expected loss 1, below the mean's 4/3. Under squared loss the best constant is 1, the mean.

**Picture.**

![A blue parabola of the expected squared loss at x = 0, 1 + (c − 1)², against the prediction c from −1 to 3. A green dashed horizontal line at height 1 is labelled noise floor v(0) = 1. An orange diamond marks the minimum at c = 1, value 1. At c = 2 an orange vertical segment from height 1 to the curve at height 2 is labelled (c − mu)² = 1.](../../../figures/ML01_conditional_parabola.png)

The horizontal axis is the prediction c made at the input x=0; the vertical axis is the expected squared loss there. Look first at the green dashed line at height 1: no prediction goes below it, because the target is 0 or 2 and no single number is close to both. Then look at the diamond: the curve touches that floor only at c=1, the conditional mean. At c=2 the orange segment between the floor and the curve has length `(2−1)²=1`, the approximation term. Conclude: at each input the loss is "noise plus the squared distance from μ(x)", and the proof adds these curves over the inputs, weighted by `q(x)`.

**Common mistake.** Dividing by a zero marginal mass. The code below computes a conditional mean at an input with `q(x)=0`.

<!-- run:ML01-09 -->
```python
p = {(3, 0): 0.0}                              # input x = 3 has zero total mass
q = sum(mass for (x, y), mass in p.items() if x == 3)
print("q(3) =", q)
try:
    mu = sum(y * mass / q for (x, y), mass in p.items() if x == 3)
except ZeroDivisionError as e:
    print(type(e).__name__ + ":", e)

# The repair: test the mass first, and give the zero-mass input zero contribution.
if q == 0:
    contribution = 0.0
    print("zero mass: no division; contribution to both risk terms =", contribution)
```

<!-- out:ML01-09 -->
```text
q(3) = 0.0
ZeroDivisionError: float division by zero
zero mass: no division; contribution to both risk terms = 0.0
```

How to notice it: Python stops with `ZeroDivisionError`. NumPy arrays are worse: they return `nan` (not a number) with only a warning, and the `nan` then spreads through every sum it enters. The repair is the one in `risk.py` lines 64 to 69: test `q == 0` before dividing and record the zero-mass convention.

**Why a researcher cares.** The decomposition gives every regression experiment a floor. With squared loss, no predictor using only X can have population risk below the noise term `Σ_x q(x)v(x)`. An independent held-out mean can fall below it by sampling variation; that alone does not establish leakage. For example, fix g=2 before drawing one test row. The event Y=2 has probability `1/6+1/6=1/3`; its test loss is 0, although `R(g)=5/3` and the noise floor is 1. Language models have the same structure with log loss: [Math 4A, section 4A.26](../../../../tutorial/00_math_foundations_4a_chance_to_cross_entropy.md) shows that the average cross-entropy for a context is smallest when the model's probabilities match the frequencies of what follows, so the irreducible part of a language model's loss is the uncertainty of the text itself. When a loss curve flattens, the first question is: is this the noise floor, or the approximation term of a family that is too small?

## Worked example 1: six outcomes and an inspectable risk

Let X be uniform on {0,1,2}; independently let E be −1 or +1, each with
probability 1/2 in the mathematical sampling model. Define Y=1+X+E. The six pairs are:

| x | y at E=−1 | y at E=+1 | Each joint mass | μ(x) | v(x) |
| --- | --- | --- | --- | --- | --- |
| 0 | 0 | 2 | 1/6 | 1 | 1 |
| 1 | 1 | 3 | 1/6 | 2 | 1 |
| 2 | 2 | 4 | 1/6 | 3 | 1 |

For g(x)=1+x, the two errors at each input are +1 and −1, whose squares are
both one. Directly averaging six ones gives R(g)=1. The decomposition gives
noise=(1/3)(1+1+1)=1 and approximation term zero, the same exact result.

For the fixed constant g=2, the squared errors in the six rows are
4,0,1,1,0,4. Their mean is 10/6=5/3. The decomposition instead gives noise 1
plus `(1/3)[(2−1)²+(2−2)²+(2−3)²]=2/3`. The agreement is an algebraic
consequence of the proof, not a claim that six empirical rows estimate every
real population. This example completely enumerates a stipulated finite law.

Add an input x=3 with total mass zero. Store its conditional display mean and
variance as arbitrary zeros; changing g(3) from 0 to 100 changes neither risk.
Adding positive mass there changes the law and requires new conditional data.

### Step by step: worked example 1, every row of the table

This part redoes worked example 1 row by row for both rules, then checks each result through the decomposition, then shows that the zero-mass input changes nothing.

**Say it aloud.** "Y equals one plus X plus E" with "X uniform on zero, one, two": X takes each of the three values with probability one third. "E is minus one or plus one, each with probability one half, independently": knowing X tells you nothing about E. "Each joint mass is one sixth": `P(X=x and E=e)=(1/3)·(1/2)=1/6`, because for independent variables the joint mass is the product (lesson 053).

**How to think about it.**

1. What is the object? A complete list of the six possible outcomes with their masses. Nothing is sampled: every expectation is a finite weighted sum we can write down.
2. What is fixed? The two rules g(x)=1+x and g=2, chosen before looking at any data.
3. What is the smallest check? One row: at (2,4), the rule 1+x predicts 3; error −1; loss 1.
4. What is it NOT? An estimate. The text says it plainly: "This example completely enumerates a stipulated finite law."

**By hand, every step.**

Task A: the rule g(x)=1+x.

1. (0,0): prediction `1+0=1`; error `1−0=1`; loss 1.
2. (0,2): prediction 1; error `1−2=−1`; loss 1.
3. (1,1): prediction 2; error 1; loss 1.
4. (1,3): prediction 2; error −1; loss 1.
5. (2,2): prediction 3; error 1; loss 1.
6. (2,4): prediction 3; error −1; loss 1.
7. Risk: `(1/6)(1+1+1+1+1+1)=1`.
8. Decomposition: `g(x)=1+x=μ(x)` at every input, so the approximation term is `(1/3)(0+0+0)=0`; noise `(1/3)(1+1+1)=1`; total 1. The same.

Task B: the rule g=2.

1. (0,0): error `2−0=2`; loss 4.
2. (0,2): error 0; loss 0.
3. (1,1): error 1; loss 1.
4. (1,3): error −1; loss 1.
5. (2,2): error 0; loss 0.
6. (2,4): error −2; loss 4.
7. Sum `4+0+1+1+0+4=10`; risk `10/6=5/3`.
8. Decomposition: approximation `(1/3)[(2−1)²+(2−2)²+(2−3)²]=(1/3)(1+0+1)=2/3`; noise 1; total `1+2/3=5/3`. The same.
9. The difference between the two rules, `5/3−1=2/3`, is exactly the approximation term of g=2: both rules pay the same noise.

Task C: the zero-mass input x=3 with mass `p(3,0)=0`.

1. Its contribution to the direct risk is `p(3,0)(g(3)−0)²=0·(g(3))²`.
2. With g(3)=0: `0·0=0`. With g(3)=100: `0·10000=0`.
3. The risk stays 5/3 for the constant rule elsewhere, whatever g(3) is.

**In Python, line by line.** The function below mirrors `risk_decomposition` in [risk.py](../projects/01_finite_regression/risk.py) (lines 54 to 86), with exact fractions instead of floats and without that file's input validation.

<!-- run:ML01-10 -->
```python
from fractions import Fraction

law = [(x, 1 + x + e, Fraction(1, 6)) for x in (0, 1, 2) for e in (-1, 1)] + [(3, 0, Fraction(0))]


def decomposition(g):
    """Direct risk and noise + approximation, in the manner of risk.py's risk_decomposition."""
    direct = noise = approximation = Fraction(0)
    for x in sorted({x for x, _, _ in law}):
        outcomes = [(y, m) for xx, y, m in law if xx == x]
        q = sum(m for _, m in outcomes)
        if q == 0:
            continue                                     # zero mass: no division, no contribution
        mu = sum(y * m / q for y, m in outcomes)
        v = sum((y - mu) ** 2 * m / q for y, m in outcomes)
        direct += sum(m * (g(x) - y) ** 2 for y, m in outcomes)
        noise += q * v
        approximation += q * (g(x) - mu) ** 2
    return direct, noise, approximation


for name, g in (("g(x) = 1 + x", lambda x: 1 + x), ("g(x) = 2", lambda x: 2)):
    print(name)
    for x, y, m in law[:6]:
        print(f"   x = {x}  y = {y}  g(x) = {g(x)}  squared error = {(g(x) - y) ** 2}")
    d, n, a = decomposition(g)
    print(f"   direct risk = {d}   noise = {n}   approximation = {a}   noise + approximation = {n + a}")

for g3 in (0, 100):
    g = lambda x, g3=g3: g3 if x == 3 else 2
    print(f"g(3) = {g3:3d}: direct risk of the constant-2 rule elsewhere = {decomposition(g)[0]}")
```

<!-- out:ML01-10 -->
```text
g(x) = 1 + x
   x = 0  y = 0  g(x) = 1  squared error = 1
   x = 0  y = 2  g(x) = 1  squared error = 1
   x = 1  y = 1  g(x) = 2  squared error = 1
   x = 1  y = 3  g(x) = 2  squared error = 1
   x = 2  y = 2  g(x) = 3  squared error = 1
   x = 2  y = 4  g(x) = 3  squared error = 1
   direct risk = 1   noise = 1   approximation = 0   noise + approximation = 1
g(x) = 2
   x = 0  y = 0  g(x) = 2  squared error = 4
   x = 0  y = 2  g(x) = 2  squared error = 0
   x = 1  y = 1  g(x) = 2  squared error = 1
   x = 1  y = 3  g(x) = 2  squared error = 1
   x = 2  y = 2  g(x) = 2  squared error = 0
   x = 2  y = 4  g(x) = 2  squared error = 4
   direct risk = 5/3   noise = 1   approximation = 2/3   noise + approximation = 5/3
g(3) =   0: direct risk of the constant-2 rule elsewhere = 5/3
g(3) = 100: direct risk of the constant-2 rule elsewhere = 5/3
```

- Line 3: the six outcomes plus the zero-mass outcome `(3, 0, 0)`.
- Line 8: three running totals, all starting at the exact zero.
- Lines 12 and 13: the zero-mass input is skipped before any division, as in `risk.py` line 65.
- Line 16: the direct risk adds `mass × squared error` over the outcomes at this x.
- Lines 17 and 18: the two terms of the identity, `q(x)v(x)` and `q(x)(g(x)−μ(x))²`.
- Lines 29 and 30: a rule that predicts 2 everywhere except `g3` at x=3. The `g3=g3` default argument freezes the current value of the loop variable inside the lambda.
- The output reproduces Tasks A, B and C: risks 1 and 5/3, both equal to noise plus approximation, and the same 5/3 for g(3)=0 and g(3)=100.

**Why a researcher cares.** Enumerating a stipulated law is how you test an evaluation pipeline before trusting it on real data: build a world whose true risk you know exactly, run the pipeline, and compare. The project's [preflight.py](../projects/01_finite_regression/preflight.py) uses such hand oracles. The same move appears in [the classical-ML chapter, section 1](../../../../tutorial/00_classical_ml_foundations.md), which repeats this example by hand.

## Worked example 2: fit a constant before adding a line

For observations y=[1,2,2], fit a constant c. Expanding around the sample mean
ybar gives

`Σ_i(c−y_i)² = m(c−ybar)² + Σ_i(ybar−y_i)²`,

because Σ_i(ybar−y_i)=0. Therefore the unique minimizing constant is
c=ybar=5/3. Errors c−y are [2/3,−1/3,−1/3], squared-error sum 2/3 and
mean 2/9. This is a fitted empirical baseline. The earlier fixed constant 2
was a population example; the two roles must not be confused.

On the same three hand rows, ML02 will derive a line with training MSE 1/18.
Lower error on these rows proves only the more flexible fit's observed training
advantage. It does not select a model for a fresh population. A training constant
mean and a line can both lose on held-out data under a different law or sample.

### Step by step: fitting a constant, and the two standard baselines

**A correction to the text above.** "The same three hand rows" omits the inputs needed for the line fit. The intended pairs are `(0,1),(1,2),(2,2)`, the algebraic hand fixture in ML02, not draws from the six-point law. ML02 derives `g(x)=7/6+x/2`. Its predictions are `7/6,5/3,13/6`; subtracting the targets gives errors `1/6,−1/3,1/6`. Squaring and adding gives `1/36+1/9+1/36=1/6`; dividing by three gives MSE `1/18`. The inputs matter: the same targets at inputs `0,1,1` lie exactly on `g(x)=1+x`, with MSE 0.

This part slows down the completed-square identity for a constant fit, checks it at five constants, proves it, and then computes the two baselines every experiment should report first: predict the training mean (regression) and predict the majority label (classification).

**Say it aloud.**

- `ybar`: "y bar", the sample mean `(1/m)Σ_i y_i`. The bar is the usual mark for an average over observed rows.
- `Σ_i(c−y_i)² = m(c−ybar)² + Σ_i(ybar−y_i)²`: "the sum over i of c minus y sub i, squared, equals m times c minus y bar, squared, plus the sum over i of y bar minus y sub i, squared." By meaning: "the training error of any constant is the error of the mean plus m times the squared distance of the constant from the mean."
- A **baseline** is "a reference rule, fitted by a simple declared procedure, that every proposed model must be compared with." Say "the mean baseline" and "the majority baseline".
- Do not say "the baseline is the worst model". A baseline can win, as it did in this project's retained study.

**How to think about it.**

1. What kind of object is being chosen? One number c, the constant prediction. The family G is "all constant rules".
2. What is fixed? The three training targets 1, 2, 2.
3. Which earlier argument does this repeat? Pool the targets into a law with one artificial input value: give each observed target mass `1/m`, adding the masses of repeated targets. This discards the original inputs because a constant rule predicts the same c everywhere. For targets `1,2,2`, the pooled masses are `P(Y=1)=1/3` and `P(Y=2)=2/3`; its single conditional mean is `μ=5/3=ybar`. Its variance `Σ(ybar−y_i)²/m` is the unavoidable loss for a constant under this empirical law. If we kept the original pairs `(0,1),(1,2),(2,2)`, their empirical conditional means would instead be 1, 2 and 2 at the three inputs. Pooling is what lets the earlier one-input proof apply to the constant fit.
4. What would change the answer? A different loss: absolute loss is minimized by a median, as the sorted-pair argument in the previous section proves.
5. What does it NOT say? That the training mean equals the population mean: here `ybar=5/3`, while the six-point law has `E[Y]=2`.

**By hand, every step.**

Task A: the training sum of squared errors `SSE(c)=(c−1)²+(c−2)²+(c−2)²` at five constants, then the same through the identity.

1. c=1: `0²+(−1)²+(−1)²=0+1+1=2`.
2. c=3/2: `(1/2)²+(−1/2)²+(−1/2)²=1/4+1/4+1/4=3/4`.
3. c=5/3: `(2/3)²+(−1/3)²+(−1/3)²=4/9+1/9+1/9=6/9=2/3`.
4. c=2: `1²+0²+0²=1`.
5. c=5/2: `(3/2)²+(1/2)²+(1/2)²=9/4+1/4+1/4=11/4`.
6. Through the identity with m=3, ybar=5/3, `SSE(ybar)=2/3`. At c=1: `3(1−5/3)²+2/3=3·(4/9)+2/3=4/3+2/3=2`. The same as step 1.
7. At c=2: `3(1/3)²+2/3=3/9+2/3=1/3+2/3=1`. The same as step 4.
8. The smallest of the five is at c=5/3, and the identity says no other c can do better.

Task B: the proof of the identity, slowed down.

- What is to be shown: for every real c, `Σ_i(c−y_i)²=m(c−ybar)²+Σ_i(ybar−y_i)²`, and the unique minimizer is `c=ybar`.
- What may be assumed: `m ≥ 1`; `ybar=(1/m)Σ_i y_i`; the rule `(a+b)²=a²+2ab+b²`; finite sums may be split.

1. `c−y_i=(c−ybar)+(ybar−y_i)`. (Add and subtract ybar.)
2. `(c−y_i)²=(c−ybar)²+2(c−ybar)(ybar−y_i)+(ybar−y_i)²`. (The square rule.)
3. Add over i: `Σ_i(c−y_i)² = Σ_i(c−ybar)² + 2(c−ybar)Σ_i(ybar−y_i) + Σ_i(ybar−y_i)²`. (`c−ybar` does not depend on i, so it comes out of the middle sum.)
4. `Σ_i(c−ybar)²=m(c−ybar)²`: m equal terms.
5. `Σ_i(ybar−y_i)=m·ybar−Σ_i y_i=Σ_i y_i−Σ_i y_i=0`. (Definition of ybar: `m·ybar=Σ_i y_i`.) The cross term vanishes, exactly as in the population proof.
6. So `Σ_i(c−y_i)²=m(c−ybar)²+Σ_i(ybar−y_i)²`.
7. The second term does not contain c. The first is `m` times a square: zero at `c=ybar` and positive at any other c, because m ≥ 1. So `c=ybar` is the unique minimizer.

Task C: the errors and the training MSE at `c=5/3`.

1. Errors `c−y_i`: `5/3−1=2/3`, `5/3−2=−1/3`, `5/3−2=−1/3`.
2. Their sum: `2/3−1/3−1/3=0`. (Step 5 of Task B, on numbers.)
3. Squares: `4/9`, `1/9`, `1/9`; sum `6/9=2/3`; mean `2/9`.

Task D: the majority baseline for classification. Training labels: `1, 0, 1, 1, 0, 1, 1`.

1. Count label 1: positions 1, 3, 4, 6, 7, so 5.
2. Count label 0: positions 2, 5, so 2. Check: `5+2=7` rows.
3. The majority label is 1. The majority baseline predicts 1 for every row.
4. It is wrong on the two label-0 rows: error rate `2/7`, accuracy `5/7≈0.714`.
5. A model with 70 percent accuracy on such data is worse than the rule that ignores the input. That is the point of reporting the baseline.
6. For a constant probability p of label 1, the training mean log loss is `C(p)=−(5/7)ln p−(2/7)ln(1−p)`, for `0<p<1`. The counts supply its weights.
7. Differentiate (the log derivative from calculus lesson 041): `C′(p)=−5/(7p)+2/[7(1−p)]`. Put both terms over `7p(1−p)`: `C′(p)=(−5+5p+2p)/[7p(1−p)]=(7p−5)/[7p(1−p)]`.
8. The denominator is positive inside `(0,1)`. The derivative is negative below `p=5/7` and positive above it. At either endpoint an observed label receives probability zero, and its log loss tends to infinity. Hence `p=5/7` uniquely minimizes the training log loss among constant probabilities. Say "the training frequency is the fitted probability baseline".
9. Evaluate without rounding the intermediate logs: `C(5/7)=−(5/7)ln(5/7)−(2/7)ln(2/7)≈0.2403373119+0.3579322767≈0.5982695886≈0.5983` nats. The terms are shown to ten decimals; the final value is rounded to four. Adding the four-decimal terms instead gives `0.2403+0.3579=0.5982`, which loses a digit.

**In Python, line by line.**

<!-- run:ML01-11 -->
```python
from collections import Counter
from fractions import Fraction

ys = [1, 2, 2]
m = len(ys)
ybar = Fraction(sum(ys), m)
print("ybar =", ybar)


def sse(c):
    return sum((c - y) ** 2 for y in ys)


print("  c     SSE(c)   m(c - ybar)^2 + SSE(ybar)")
for c in (Fraction(1), Fraction(3, 2), ybar, Fraction(2), Fraction(5, 2)):
    print(f"  {str(c):4s}  {str(sse(c)):7s}  {m * (c - ybar) ** 2 + sse(ybar)}")
print("errors at c = ybar:", [str(ybar - y) for y in ys], " sum of errors:", sum(ybar - y for y in ys))
print("training MSE of the mean baseline:", sse(ybar) / m)

# Classification baseline: predict the most frequent training label for every row.
labels = [1, 0, 1, 1, 0, 1, 1]
counts = Counter(labels)
majority = counts.most_common(1)[0][0]
errors = sum(1 for y in labels if y != majority)
print("label counts:", dict(sorted(counts.items())), " majority label:", majority)
print("majority baseline: accuracy =", Fraction(len(labels) - errors, len(labels)),
      " error rate =", Fraction(errors, len(labels)))
```

<!-- out:ML01-11 -->
```text
ybar = 5/3
  c     SSE(c)   m(c - ybar)^2 + SSE(ybar)
  1     2        2
  3/2   3/4      3/4
  5/3   2/3      2/3
  2     1        1
  5/2   11/4     11/4
errors at c = ybar: ['2/3', '-1/3', '-1/3']  sum of errors: 0
training MSE of the mean baseline: 2/9
label counts: {0: 2, 1: 5}  majority label: 1
majority baseline: accuracy = 5/7  error rate = 2/7
```

- Line 6: the exact mean 5/3.
- Lines 10 and 11: `sse(c)` is the training sum of squared errors of the constant c.
- Lines 15 and 16: Task A. The two columns agree at every c: the identity, checked at five points.
- Line 17: Task C. The errors are 2/3, −1/3, −1/3 and add to 0.
- Line 22: `Counter(labels)` counts how often each label occurs. Say: "counts is a counter of labels."
- Line 23: `most_common(1)` returns a list holding the single most frequent `(label, count)` pair; `[0][0]` takes the label.
- Line 24: counts the rows where the baseline is wrong.
- The output reproduces Task D: counts `{0: 2, 1: 5}`, accuracy 5/7, error rate 2/7.

**Picture.**

![A blue parabola of the training sum of squared errors SSE(c) for y = [1, 2, 2], against the constant c from 0.5 to 3. Black dots mark c = 1 (SSE 2), c = 3/2 (SSE 3/4), c = 2 (SSE 1) and c = 5/2 (SSE 11/4). An orange diamond marks the minimum at c = ybar = 5/3 with SSE 2/3 and MSE 2/9, on a green dashed line at height 2/3.](../../../figures/ML01_constant_fit.png)

The horizontal axis is the constant prediction c, and the vertical axis is its training sum of squared errors on the three rows. Find the black dots first: they are the five constants of Task A (four dots plus the diamond). The curve is the parabola `3(c−5/3)²+2/3`: its lowest point is the diamond at the mean, and the green dashed line marks the part of the error that no constant can remove. Conclude: the mean baseline is the bottom of this curve, found by algebra, with no search.

**Common mistake.** Reporting a probability baseline that is fully sure. "Predict the majority label" gives probability 1 to label 1 and 0 to label 0. Under log loss, a label-0 row then costs `−ln 0`, which does not exist.

<!-- run:ML01-12 -->
```python
import math

labels = [1, 0, 1, 1, 0, 1, 1]
for name, p1 in (("always p = 1 (the majority label, fully sure)", 1.0),
                 ("p = frequency of label 1 in training", 5 / 7)):
    try:
        losses = [-math.log(p1 if y == 1 else 1 - p1) for y in labels]
        print(name, "-> mean log loss =", round(sum(losses) / len(losses), 4))
    except ValueError as e:
        print(name, "->", type(e).__name__ + ":", e)
print("check: -(5/7) ln(5/7) - (2/7) ln(2/7) approximately",
      round(-(5 / 7) * math.log(5 / 7) - (2 / 7) * math.log(2 / 7), 4))
```

<!-- out:ML01-12 -->
```text
always p = 1 (the majority label, fully sure) -> ValueError: math domain error
p = frequency of label 1 in training -> mean log loss = 0.5983
check: -(5/7) ln(5/7) - (2/7) ln(2/7) approximately 0.5983

```

How to notice it: `math.log(0)` raises `ValueError: math domain error`; NumPy instead returns `-inf` with a warning, so the mean log loss becomes `inf`. The repair is to use the training frequency of each label as the baseline's probability, which gives 0.5983 nats, Task D steps 6 to 9. A label decision and a probability are different outputs, and each needs its own baseline.

**Why a researcher cares.** [The classical-ML chapter, Chapter H](../../../../tutorial/00_classical_ml_foundations.md) treats baselines as scientific instruments: a new model earns its complexity only by beating them under the same protocol. In this project's retained study the constant baseline beat the line on validation (REPORT.md (not included in public edition), validation clipped normalized means 0.06265625 against 0.06401483106437314), although the line had lower training error. For a language model, the analogue of the frequency baseline is a model that predicts each token with its frequency in the training text, ignoring the context; a Transformer that does not beat it on the same held-out rows has not demonstrated a log-loss advantage under that protocol. This does not prove it learned no context dependence: a model can use context to choose labels well but assign excessively confident probabilities. For example, accuracy 0.9 with probability 0.9999 on each preferred label gives mean log loss `−0.9 ln(0.9999)−0.1 ln(0.0001)≈0.9211`, worse than a balanced binary frequency baseline's `ln 2≈0.6931`.

## Fitting, selecting and testing have different authority

The **training split** supplies targets to parameter fitting. The **validation
split** selects among completed, predeclared candidates. The **test split**
evaluates the sealed selected predictor once. A transform such as centering
also has fitted state and must use training data only. This first module has
no fitted preprocessing, feature search or retraining after selection.

Consider this tiny development example: train rows (0,0),(1,1),(2,2) fit
constant 1 and line g=x. Validation rows (0,2),(2,2) give constant MSE 1 and line
MSE 2. A prescribed minimum-validation-loss rule selects the constant even
though the line fitted training perfectly. These are small hand-controlled
records, not the principal streams or evidence of a population advantage.

The sealed record must retain both fitted candidates, training fingerprint,
validation outcomes and tie rule, selected parameters, solver/rank policy,
prediction clipping/loss definition, source/runtime identity and any randomness
that fixed the computation. Only afterward may the test factory be invoked.
Public role guards are workflow checks, not a security boundary against someone
reading public seeds or directly bypassing the API.

Disjoint row **identities** are mandatory. Equal feature/target values across
independent draws are allowed. For repeated measurements of one entity or
time-dependent observations, row-level random splits may leak information;
group/time custody needs a different protocol. Do not delete legitimate
duplicates merely to make an overlap count zero.

### Step by step: splitting rows, selecting on validation, and why the test set must not choose

The sealed record above names a **solver**, the algorithm that computes the fitted coefficients, and a **rank policy**, the numerical rule for accepting or rejecting a design whose feature columns may be dependent. Dependent columns let different coefficient vectors give the same fitted values. [ML02, the QR and rank-policy sections](ml02_linear_regression_with_qr.md) defines these terms and the rejection rule in detail. Record both choices because they can change which fit is produced.

This part makes a split by hand with a seeded shuffle and then by code, redoes the tiny selection example, and then produces, for real, the optimistic bias that appears when the test set influences a choice.

**Say it aloud.**

- **Training split**: "the rows whose targets the fitting procedure may read." **Validation split**: "the rows used to choose among finished candidates." **Test split**: "the rows read once, after everything is frozen, to measure the chosen rule."
- **Hyperparameter**: "a setting chosen outside the parameter fit", for example the choice between the constant family and the line family, or a polynomial degree. Validation chooses hyperparameters; training chooses parameters.
- **Leakage**: "information from a role crosses into a step it must not influence", for example test targets changing a fit or a choice.
- **Seal**: "freeze the selected computation into bytes and record their hash, before the test is opened." A **hash** (here SHA-256) is a 256-bit fingerprint computed from bytes. A changed digest detects changed bytes, but matching digests are not a mathematical proof of identical bytes. There are `256^33=2^264` possible 33-byte strings and only `2^256` digests, so different strings must sometimes share a digest; this is a **collision**.
- "Disjoint row identities": "no row identifier appears in two roles." Say "identity", not "value": two rows can hold the same numbers and still be different draws.
- A **seeded shuffle**: "a reordering produced by a pseudo-random generator started from a recorded number, the seed, so the same seed gives the same order."

**How to think about it.**

1. What is the object? A partition of row identities into three groups, plus a rule for which computation may read which group.
2. What is fixed before any target is seen? The split rule (seed and sizes), the candidate list, the selection rule and its tie rule, the loss.
3. Why must the test set not influence any choice? Because the test score is meant to estimate the risk of one fixed rule. If the score helped choose the rule, then the rule was chosen partly for having a lucky score on these rows, and the score is no longer guaranteed to be an unbiased estimate of its risk. Task C below makes this exact.
4. What would break a random row split? Rows that are not independent: several measurements of one patient, or consecutive pieces of one text. Then a random split puts near-copies in different roles.
5. What is the smallest example? Two rows, one train and one test, and one candidate: no selection, so no selection bias.
6. What is it NOT saying? That validation scores are unbiased. The validation score of the chosen candidate can also be optimistic on average, for the same reason as Task C; that is why the test set exists.

**By hand, every step.**

Task A: a seeded split of eight rows. The rows have identities r0 to r7 and values `r0=(0,0)`, `r1=(0,2)`, `r2=(1,1)`, `r3=(1,3)`, `r4=(2,2)`, `r5=(2,4)`, `r6=(1,1)`, `r7=(0,2)`. Rows r6 and r2 hold equal values, and so do r7 and r1: they are separate draws, which the lesson says is legitimate. The plan: shuffle, then positions 0 to 3 are train, 4 and 5 validation, 6 and 7 test.

The shuffle is the **Fisher–Yates** method: for i from the last position down to 1, draw a whole number j from 0 to i, every value equally likely, and swap the entries at positions i and j. A generator seeded with 3 gives the draws j = 3, 4, 4, 1, 2, 2, 1 (the Python snippet below prints them). With those draws the shuffle is pure bookkeeping:

1. Start: `r0 r1 r2 r3 r4 r5 r6 r7` (positions 0 to 7).
2. i=7, j=3: swap positions 7 and 3: `r0 r1 r2 r7 r4 r5 r6 r3`.
3. i=6, j=4: swap positions 6 and 4: `r0 r1 r2 r7 r6 r5 r4 r3`.
4. i=5, j=4: swap positions 5 and 4: `r0 r1 r2 r7 r5 r6 r4 r3`.
5. i=4, j=1: swap positions 4 and 1: `r0 r5 r2 r7 r1 r6 r4 r3`.
6. i=3, j=2: swap positions 3 and 2: `r0 r5 r7 r2 r1 r6 r4 r3`.
7. i=2, j=2: j equals i, so nothing moves.
8. i=1, j=1: nothing moves.
9. Cut: train = positions 0 to 3 = `r0, r5, r7, r2`; validation = positions 4 and 5 = `r1, r6`; test = positions 6 and 7 = `r4, r3`.
10. Check: eight identities, each exactly once; no identity in two roles. The values `(0,2)` and `(1,1)` appear in both train and validation, under different identities. That is not leakage.

Task B: the tiny selection example of this section. Train rows `(0,0), (1,1), (2,2)`; validation rows `(0,2), (2,2)`.

1. Fit the constant: the training mean `(0+1+2)/3=1`.
2. Fit the line: the three training points lie on `g(x)=x`, so the least-squares line is `g(x)=x` with training error 0. (ML02 derives line fits.)
3. Constant on validation: errors `1−2=−1` and `1−2=−1`; squares 1 and 1; MSE `(1+1)/2=1`.
4. Line on validation: errors `0−2=−2` and `2−2=0`; squares 4 and 0; MSE `(4+0)/2=2`.
5. Rule declared in advance: the smallest validation MSE wins; a tie goes to the constant.
6. `1<2`, so the constant is selected, although the line fitted the training rows perfectly.

Task C: an exact case of the test set choosing. Take two rules with the same true risk: `g_low(x)=x` and `g_high(x)=x+2`. Under the six-point law the target is x or x+2.

1. True risk of `g_low`: the error is 0 when y=x and −2 when y=x+2, each with probability 1/2. Risk `(1/2)·0+(1/2)·4=2`.
2. True risk of `g_high`: by the same steps, 2.
3. Use a test set of one row. If the row has y=x, the test losses are 0 for `g_low` and 4 for `g_high`.
4. If the row has y=x+2, they are 4 for `g_low` and 0 for `g_high`.
5. Each rule's test loss alone is 0 or 4 with probability 1/2: on average 2, the true risk. One fixed rule, honestly tested, is unbiased.
6. Now choose the rule with the smaller test loss and report its test loss. In case 3 the winner is `g_low` with loss 0; in case 4 it is `g_high` with loss 0.
7. The reported test loss is 0 in every case, while the chosen rule's true risk is 2. The bias is `0−2=−2`: the whole risk.
8. Why: the reported number is the minimum of two noisy estimates, and a minimum picks whichever estimate happened to be low. Lesson 058 states the general fact: choosing among M candidates on one test set is a different experiment from evaluating one prespecified model.

**In Python, line by line.** The split, first written out, then with the library.

<!-- run:ML01-13 -->
```python
import random

import numpy as np

# Eight rows with identities. r6 repeats the values of r2 and r7 those of r1: separate draws, allowed.
data = {"r0": (0, 0), "r1": (0, 2), "r2": (1, 1), "r3": (1, 3),
        "r4": (2, 2), "r5": (2, 4), "r6": (1, 1), "r7": (0, 2)}
ids = list(data)

# Fisher-Yates shuffle written out: from the last position down to position 1,
# draw j uniformly from 0..i and swap positions i and j.
order = ids[:]
rng = random.Random(3)
for i in range(len(order) - 1, 0, -1):
    j = rng.randrange(i + 1)
    order[i], order[j] = order[j], order[i]
    print(f"i = {i}  j = {j}  after the swap: {' '.join(order)}")

# The library shuffle with the same seed.
library = ids[:]
random.Random(3).shuffle(library)
print("random.shuffle, seed 3:", " ".join(library), " same as the loop:", library == order)

train, validation, test = order[:4], order[4:6], order[6:]
for role, members in (("train", train), ("validation", validation), ("test", test)):
    print(f"{role:10s}:", ", ".join(f"{k}={data[k]}" for k in members))
print("identities disjoint:", not (set(train) & set(validation) or set(train) & set(test)
                                   or set(validation) & set(test)),
      " every row used once:", sorted(train + validation + test) == sorted(ids))

perm = np.random.default_rng(3).permutation(len(ids))
print("NumPy permutation, seed 3:", perm, "->", " ".join(ids[k] for k in perm))
```

<!-- out:ML01-13 -->
```text
i = 7  j = 3  after the swap: r0 r1 r2 r7 r4 r5 r6 r3
i = 6  j = 4  after the swap: r0 r1 r2 r7 r6 r5 r4 r3
i = 5  j = 4  after the swap: r0 r1 r2 r7 r5 r6 r4 r3
i = 4  j = 1  after the swap: r0 r5 r2 r7 r1 r6 r4 r3
i = 3  j = 2  after the swap: r0 r5 r7 r2 r1 r6 r4 r3
i = 2  j = 2  after the swap: r0 r5 r7 r2 r1 r6 r4 r3
i = 1  j = 1  after the swap: r0 r5 r7 r2 r1 r6 r4 r3
random.shuffle, seed 3: r0 r5 r7 r2 r1 r6 r4 r3  same as the loop: True
train     : r0=(0, 0), r5=(2, 4), r7=(0, 2), r2=(1, 1)
validation: r1=(0, 2), r6=(1, 1)
test      : r4=(2, 2), r3=(1, 3)
identities disjoint: True  every row used once: True
NumPy permutation, seed 3: [6 7 2 1 4 5 3 0] -> r6 r7 r2 r1 r4 r5 r3 r0
```

- Lines 6 to 8: a dictionary from identity to values; `list(data)` gives the identities in insertion order, r0 to r7.
- Line 12: `ids[:]` is a copy, so shuffling `order` leaves `ids` unchanged.
- Line 13: `random.Random(3)` is a generator of the standard library seeded with 3, separate from any other generator.
- Line 14: `range(7, 0, -1)` gives i = 7, 6, …, 1. Say: "for i from seven down to one."
- Line 15: `randrange(i + 1)` draws a whole number from 0 to i inclusive.
- Line 16: the swap. Python evaluates the right side first, then assigns both positions, so no temporary name is needed.
- Lines 20 to 22: `random.Random(3).shuffle` gives the same order. That agreement is a check of our loop against the library on this Python version (3.13); the documentation promises reproducibility for a fixed seed, but it does not promise that the library uses exactly this loop.
- Line 24: slices cut the order into the three roles: `order[:4]` is positions 0 to 3, `order[4:6]` positions 4 and 5, `order[6:]` positions 6 and 7.
- Lines 27 to 29: the two checks of Task A step 10, with sets. `&` is set intersection; an empty set counts as false.
- Line 31: NumPy's generator gives a different order for the same seed number. Both are valid shuffles; a seed is meaningful only together with the generator that used it, so record both.

The selection example of Task B, then the exact case of Task C and a simulation of selecting among many random rules on one test set.

<!-- run:ML01-14 -->
```python
from fractions import Fraction

train = [(0, 0), (1, 1), (2, 2)]
validation = [(0, 2), (2, 2)]

# Fitting uses training targets only.
constant = Fraction(sum(y for _, y in train), len(train))          # the training mean
candidates = {"constant": lambda x: constant, "line g(x) = x": lambda x: x}


def mse(g, rows):
    return Fraction(sum((g(x) - y) ** 2 for x, y in rows), len(rows))


for name, g in candidates.items():
    errors = [g(x) - y for x, y in validation]
    print(f"{name:14s} training MSE = {str(mse(g, train)):3s} validation errors = {[str(e) for e in errors]}"
          f" validation MSE = {mse(g, validation)}")
# Selection rule declared in advance: smallest validation MSE; a tie goes to the first candidate.
names = list(candidates)
chosen = min(names, key=lambda n: (mse(candidates[n], validation), names.index(n)))
print("selected:", chosen)
```

<!-- out:ML01-14 -->
```text
constant       training MSE = 2/3 validation errors = ['-1', '-1'] validation MSE = 1
line g(x) = x  training MSE = 0   validation errors = ['-2', '0'] validation MSE = 2
selected: constant
```

- Line 7: the constant is fitted from training targets only.
- Line 8: the line `g(x)=x` is written down directly here; it is the least-squares line for these three training rows.
- Line 21: the selection rule as code. The key is a pair `(validation MSE, position in the list)`; Python compares pairs by their first entry and uses the second only for a tie, so an exact tie goes to the candidate declared first. This mirrors `workflow.py` line 59.

<!-- run:ML01-15 -->
```python
from fractions import Fraction

import numpy as np

# Exact case: two rules with the same true risk, judged on a one-row test set.
outcomes = [(x, 1 + x + e) for x in (0, 1, 2) for e in (-1, 1)]       # each has mass 1/6
low, high = (lambda x: x), (lambda x: x + 2)
print("true risks:", sum(Fraction(1, 6) * (low(x) - y) ** 2 for x, y in outcomes),
      sum(Fraction(1, 6) * (high(x) - y) ** 2 for x, y in outcomes))
for x, y in outcomes:
    a, b = (low(x) - y) ** 2, (high(x) - y) ** 2
    print(f"test row ({x}, {y}): loss of x = {a}, loss of x + 2 = {b}, loss of the test winner = {min(a, b)}")

# Simulation: K random affine rules, one test set of 30 rows, report the winner's test MSE.
rng = np.random.default_rng(1)


def draw_rows(m):
    x = rng.integers(0, 3, size=m)
    return x, 1 + x + rng.choice([-1, 1], size=m)


def true_risk(a, b):
    """Exact R for g(x) = a + b x under the six-point law: 1 + mean over x of (a + b x - (1 + x))**2."""
    return 1 + sum((a + b * x - (1 + x)) ** 2 for x in (0, 1, 2)) / 3


n_test, repeats = 30, 1000
print("   K  test MSE of winner  true risk of winner  fresh-test MSE of winner  test - true  its std error")
for K in (1, 10, 100, 1000):
    chosen_test, chosen_true, chosen_fresh = [], [], []
    for _ in range(repeats):
        a = rng.uniform(0.0, 3.0, size=K)                  # K random intercepts
        b = rng.uniform(-0.5, 1.5, size=K)                 # K random slopes
        x, y = draw_rows(n_test)                           # one test set of 30 rows
        test_mse = ((a[:, None] + b[:, None] * x[None, :] - y[None, :]) ** 2).mean(axis=1)
        k = int(np.argmin(test_mse))                       # the model that looks best on test
        xf, yf = draw_rows(n_test)                         # a fresh test set, never used to choose
        chosen_test.append(test_mse[k])
        chosen_true.append(true_risk(a[k], b[k]))
        chosen_fresh.append(np.mean((a[k] + b[k] * xf - yf) ** 2))
    gaps = np.array(chosen_test) - np.array(chosen_true)
    t, r, f = np.mean(chosen_test), np.mean(chosen_true), np.mean(chosen_fresh)
    print(f"{K:4d} {t:19.4f} {r:20.4f} {f:25.4f} {gaps.mean():12.4f} {gaps.std() / np.sqrt(repeats):14.4f}")
print("lowest risk any rule can have (g = 1 + x): 1")
```

<!-- out:ML01-15 -->
```text
true risks: 2 2
test row (0, 0): loss of x = 0, loss of x + 2 = 4, loss of the test winner = 0
test row (0, 2): loss of x = 4, loss of x + 2 = 0, loss of the test winner = 0
test row (1, 1): loss of x = 0, loss of x + 2 = 4, loss of the test winner = 0
test row (1, 3): loss of x = 4, loss of x + 2 = 0, loss of the test winner = 0
test row (2, 2): loss of x = 0, loss of x + 2 = 4, loss of the test winner = 0
test row (2, 4): loss of x = 4, loss of x + 2 = 0, loss of the test winner = 0
   K  test MSE of winner  true risk of winner  fresh-test MSE of winner  test - true  its std error
   1              2.4130               2.4418                    2.4542      -0.0288         0.0165
  10              1.0951               1.2132                    1.2289      -0.1181         0.0061
 100              0.9513               1.0836                    1.0838      -0.1323         0.0042
1000              0.9370               1.0680                    1.0696      -0.1311         0.0040
lowest risk any rule can have (g = 1 + x): 1
```

- Lines 6 to 12: Task C. Both true risks are 2; the test winner's loss is 0 on every possible test row.
- Lines 23 to 25: the exact risk of a line `a + b x` under the law, from the decomposition: noise 1 plus the average squared distance from `μ(x)=1+x`.
- Lines 33 and 34: K random rules: intercepts uniform between 0 and 3, slopes uniform between −0.5 and 1.5.
- Line 36: `a[:, None]` has shape `(K, 1)` and `x[None, :]` has shape `(1, 30)`; broadcasting (lesson 062) gives a `(K, 30)` table of predictions, one row per rule. `.mean(axis=1)` averages each row: K test MSEs.
- Line 37: `np.argmin` is the position of the smallest test MSE: the rule chosen by looking at the test set.
- Lines 38 to 41: the winner's test MSE, its exact true risk, and its MSE on a fresh test set that played no part in the choice.
- Line 42: the gap, test MSE minus true risk, for each of the 1000 repetitions.
- Line 44: `gaps.std()` measures the spread of individual gaps. Dividing it by `sqrt(repeats)` estimates the **standard error of their mean**: the spread we would see in that average across independent repetitions of the entire simulation. The variance-of-an-average rule from Task E gives this division. NumPy defaults to `ddof=0`, dividing squared deviations by the number of gaps; here this is a plug-in estimate, not an exactly unbiased estimate of the variance. It describes simulation uncertainty in the average gap, not the error of one test score.
- Read the table. For K=1 there is no choice, and the gap −0.0288 is within two standard errors (0.0165 each) of 0: noise. For K=10 the reported test MSE is 1.0951 while the winner's true risk is 1.2132; the gap is −0.1181, nineteen standard errors from 0. For K=100 and K=1000 the reported test MSE, about 0.95 and 0.94, is below 1, the smallest population risk. Such a test average is possible even without leakage. Evidence of optimism here is the negative average of test MSE minus the chosen rule's exact risk across repetitions, together with the known use of test rows to choose. The fresh-test column agrees with the true-risk column at every K: a test set that did not choose tells the truth on average.

**Picture.**

![A grid of boxes. The top row holds r0 to r7 in positions 0 to 7. Each of the next seven rows shows one Fisher–Yates step, labelled i = 7, j = 3 down to i = 1, j = 1, with the two swapped boxes hatched in orange; the last two rows are marked j = i: no change. The bottom row holds the final order r0 r5 r7 r2 r1 r6 r4 r3, the first four shaded as train, the next two dotted as validation, the last two cross-hatched as test.](../../../figures/ML01_split.png)

Read the picture from top to bottom. Each row is the order after one step; the hatched boxes are the two positions that were swapped, and in the last two steps j equals i, so nothing moves. Only positions not yet fixed take part in each swap: after the step with i = 7, position 7 never changes again. The bottom row cuts the final order into roles, with a different fill pattern and a printed role name for each. Conclude: a seeded shuffle is a finite sequence of recorded swaps, and anyone with the same seed and the same generator reproduces the split exactly.

![Three curves against the number K of random models compared on the same 30 test rows, K from 1 to 1000 on a logarithmic axis. Orange circles: the test MSE of the winner, falling from about 2.4 to about 0.94. Blue squares, dashed: the true risk of the winner, falling from about 2.4 to about 1.07. Green triangles, dotted: the winner's MSE on a fresh test set, on top of the blue curve. A black dash-dot line at 1 marks the lowest risk any rule can have.](../../../figures/ML01_selection_bias.png)

**Moving picture.** [Validation chooses; test reports](../../../viz/pages/ML01_validation_chooses_test_reports.html) It moves the constant toward the mean 5/3 on the hand rows, then fits and selects candidates on the lesson’s eight-row split. A separate six-outcome example exposes test selection, and a clipped-loss band shows how the Hoeffding radius changes with the row count. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, sliders for the constant, test outcome, raw prediction and row count, switches for absolute loss and test selection, 2 questions to answer before you look, and a Python program that prints the same numbers. Find the constant mean and the two rules’ true risks by hand first.

Find the black dash-dot line first: no rule has risk below 1, the noise of the law. The blue squares are the true risks of the chosen rules; they fall as K grows, because more candidates include better ones, but they stay above 1. The green triangles, the fresh-test scores, sit on the blue curve. The orange circles, the scores on the test set that did the choosing, fall well below the blue curve from K=3 on and are below the black line by K=30. Conclude: the gap between the orange and blue curves is the optimism created by choosing on the test set in this experiment. An independent fresh sample gives an unbiased empirical risk for the selected rule under this law.

**Common mistake.** Fitting a preprocessing step, here centering (subtracting a mean from every input), on all rows before splitting. The test rows then change the transform that the training rows pass through.

<!-- run:ML01-16 -->
```python
train_x = [0.0, 1.0, 2.0]
test_x = [10.0]

train_mean = sum(train_x) / len(train_x)                      # fitted state from training rows only
all_mean = sum(train_x + test_x) / len(train_x + test_x)      # leaks: the test row changes it
print("centering mean from training rows:", train_mean)
print("centering mean from all rows     :", all_mean)
print("centered training inputs, owned :", [x - train_mean for x in train_x])
print("centered training inputs, leaked:", [x - all_mean for x in train_x])
print("centered test input, owned      :", [x - train_mean for x in test_x])
print("centered test input, leaked     :", [x - all_mean for x in test_x])
```

<!-- out:ML01-16 -->
```text
centering mean from training rows: 1.0
centering mean from all rows     : 3.25
centered training inputs, owned : [-1.0, 0.0, 1.0]
centered training inputs, leaked: [-3.25, -2.25, -1.25]
centered test input, owned      : [9.0]
centered test input, leaked     : [6.75]
```

How to notice it: ask of every number that a fit uses, "which rows was it computed from?" Here the centering mean moves from 1.0 to 3.25 because of one test row, and the training inputs the model sees change from `[-1, 0, 1]` to `[-3.25, -2.25, -1.25]`. The test row has influenced the fit before the test. The repair: compute the mean from the training rows only, store it as fitted state, and apply that stored number to validation and test rows. ML03 builds this as an owned pipeline.

**Why a researcher cares.** In `code/03_train_tiny_gpt.py` lines 104 and 105 the text is split by position, `train, val = data[:split], data[split:]`, not by a random shuffle: neighbouring characters are not independent rows, and a random split would put near-copies of training text into validation. Lines 147 to 155 keep the checkpoint with the best validation loss and print "restored best checkpoint: val loss …"; by Task C that selection can make the printed number optimistic on average for the checkpoint it chose ([Chapter 10, section 10.10](../../../../tutorial/10_training_and_inference.md) describes this as early stopping). At the scale of the field, [Chapter 42, section 42.4](../../../../tutorial/42_evaluation.md) warns that "Repeatedly choosing prompts and checkpoints on a public test makes it a selection signal", and [Math 4B, section 4B.17](../../../../tutorial/00_math_foundations_4b_statistics_for_experiments.md) computes how many false alarms many comparisons produce. Repeatedly choosing on a benchmark can create the average gap between the orange and blue curves; it does not determine the error of one realized score.

## A bounded evaluation rule needs its own estimand

In the stipulated study, every true target lies in [0,4]. Define the evaluated
prediction g(x)=clip(raw(x),0,4), and normalized loss `(g(x)−y)²/16`.
Validate finite targets in [0,4] and **finite raw predictions before clipping**.
Then |g−y|≤4 proves loss in [0,1]. A target 5 and prediction 0 would violate
that range; predictor clipping alone does not bound arbitrary labels.
Principal data validation must also enforce the six allowed (x,y) pairs,
not just the interval. Infinity clipped to 4 must be rejected as a failed raw
computation, not accepted as a valid prediction.

Projection onto [0,4] cannot increase squared error for y in [0,4]: if raw is
inside, it is unchanged; if below 0, moving it to 0 reduces its distance to y;
if above 4, moving it to 4 reduces its distance to y. This justifies the stated
decision rule, but it changes the predictor being evaluated. Its **clipped
normalized squared risk** is not the unrestricted raw model's MSE.

After conditioning on **all** fitting, preprocessing, validation, model selection,
parameters, solver settings and fit/selection randomness, the loss function is
fixed. Under fresh independent iid test draws from the unchanged finite law,
Hoeffding gives a two-sided radius `sqrt(log(2/δ)/(2n))` for its empirical mean.
With n=738, δ=.05, that radius is about .0499924; clip interval endpoints to
[0,1]. The loss has finite support after conditioning, matching 058's scope.

This is fixed-sample coverage over repeated ideal test draws, not a posterior
probability that one realized interval contains the risk. It covers one sealed
predictor, not a post-test choice, several models simultaneously, a risk difference,
unbounded raw MSE, dependent/shifted data or continuous-class training PAC.
Deterministic PRNG replay records computation; it does not prove iid sampling.

### Step by step: clipping, a loss bounded in [0, 1], and the Hoeffding radius

This part slows down the clipped prediction, the proof that the normalized loss lies in [0, 1], the proof that clipping cannot increase the error, the radius `sqrt(log(2/δ)/(2n))` at n=738, and what its 95 percent promise means, checked by simulation.

**Say it aloud.**

- `g(x)=clip(raw(x),0,4)`: "g of x equals raw of x clipped to the interval from zero to four." By meaning: "if the raw prediction is below 0, use 0; if above 4, use 4; otherwise keep it." In Python: `min(4.0, max(0.0, raw))`.
- `(g(x)−y)²/16`: "g of x minus y, squared, over sixteen", the **normalized loss**: the squared error divided by its largest possible value, so the loss lies between 0 and 1.
- `sqrt(log(2/δ)/(2n))`: "the square root of, log of two over delta, divided by two n." δ is the Greek letter delta, here the allowed failure probability 0.05; log is the natural logarithm; n is the number of test rows.
- **iid**: "independent and identically distributed": every test row is a fresh draw from the same law, and no row tells you anything about another.
- **Coverage**: "the fraction of repeated experiments in which the interval contains the true value." Say "the procedure covers with probability at least 95 percent", not "the risk is in this interval with probability 95 percent".
- **PAC** (in the text): "probably approximately correct", the name of a family of learning-theory guarantees about training; this lesson does not use it.

**How to think about it.**

1. What kind of object is the radius? A number that depends only on n and δ, not on the data or the model.
2. What is fixed? Everything that chose the predictor: the fit, the validation choice, the coefficients, the clipping rule. Only the test rows are random.
3. What does the bound need? A loss that always lies in [0, 1], and test rows that are iid draws from the law, drawn after the predictor was fixed.
4. What can invalidate this coverage argument? A target outside [0, 4] (the loss could exceed 1); a nonfinite raw prediction silently turned into 0 or 4; using test rows to choose the evaluated rule (Task C of the previous part); dependent rows. Losing a premise removes this theorem's guarantee; it does not prove that coverage fails in every such case.
5. What is the smallest example? n=1: at δ=0.05 the radius is `sqrt(ln(40)/2)≈1.36`, larger than the whole range [0, 1]: one row says almost nothing.
6. What is it NOT saying? That this one realized interval contains the risk with probability 0.95. After the data are drawn, the interval either contains the fixed risk or it does not; the 95 percent describes the procedure over repeated test sets.

**By hand, every step.**

Task A: three raw predictions for the target y=1.

1. raw = −2: below 0, so clipped to 0. Normalized loss `(0−1)²/16=1/16=0.0625`. Raw squared error `(−2−1)²=9`.
2. raw = 2.5: inside [0, 4], unchanged. Normalized loss `(2.5−1)²/16=2.25/16=0.140625`. Raw squared error 2.25.
3. raw = 6: above 4, so clipped to 4. Normalized loss `(4−1)²/16=9/16=0.5625`. Raw squared error `(6−1)²=25`.

Task B: why the normalized loss lies in [0, 1] when y is in [0, 4].

1. After clipping, `0 ≤ g ≤ 4`. (Definition of clip.)
2. By the target check, `0 ≤ y ≤ 4`.
3. The largest possible `g−y` is `4−0=4`; the smallest is `0−4=−4`. So `−4 ≤ g−y ≤ 4`, that is `|g−y| ≤ 4`.
4. Square: `(g−y)² ≤ 16`. (Squaring is increasing for numbers that are not negative, applied to `|g−y|`.)
5. Divide by 16: `0 ≤ (g−y)²/16 ≤ 1`.
6. Where the target check is used: step 2. With target 5 and prediction 0, `(0−5)²/16=25/16>1`. Clipping the prediction alone does not bound the loss.

Task C: clipping cannot increase the squared error when y is in [0, 4]. Three cases.

1. raw inside [0, 4]: g = raw, the error is unchanged.
2. raw < 0: g = 0. Since `raw < 0 ≤ y`, the distance from raw to y is `y−raw`, and the distance from 0 to y is `y−0`. Because `raw<0`, `y−raw > y`. So clipping made the distance smaller. Example: raw −2, y 1: distances 3 and 1.
3. raw > 4: g = 4. Since `y ≤ 4 < raw`, the distances are `raw−y` and `4−y`, and `4−y < raw−y`. Example: raw 6, y 1: distances 5 and 3.

Task D: where the radius comes from, and its value at n=738.

1. Hoeffding's inequality (lesson 058) for n iid losses in [0, 1] with mean R: `P(|Rhat−R| ≥ ε) ≤ 2exp(−2nε²)`. (Here `b−a=1`.)
2. Set the right side equal to δ: `2exp(−2nε²)=δ`.
3. Divide by 2: `exp(−2nε²)=δ/2`.
4. Take the natural log of both sides: `−2nε²=ln(δ/2)`.
5. Multiply by −1: `2nε²=−ln(δ/2)=ln(2/δ)`. (`−ln a = ln(1/a)`.)
6. Divide by 2n: `ε²=ln(2/δ)/(2n)`.
7. Take the square root, ε > 0: `ε=sqrt(ln(2/δ)/(2n))`.
8. Numbers: `2/δ=2/0.05=40`; `ln 40≈3.688879`.
9. `2n=2·738=1476`.
10. `ε²=ln(40)/1476≈0.0024992408225704175`. The decimal is for display; keep the unrounded ratio for the next step.
11. `ε=sqrt(ln(40)/1476)≈0.0499924`, rounded to seven decimal places. Taking the square root of the already rounded `0.0024992` would instead give `0.0499920` at seven decimal places.
12. Check by a different route: lesson 058 found n=738 sufficient for ε=δ=1/20, from `n ≥ ln(40)/(2·(1/20)²)=200 ln 40≈737.8`. A radius slightly under 0.05 at n=738 is that same statement read backwards.

Task E: the retained interval. The study's selected constant had test clipped normalized mean 0.10541200880758807 (REPORT.md (not included in public edition)).

1. Lower end: `0.105412−0.049992≈0.055420`; it is above 0, so the clip to [0, 1] changes nothing.
2. Upper end: `0.105412+0.049992≈0.155404`; below 1, unchanged.
3. The interval is about [0.0554, 0.1554], the report's retained interval.

**In Python, line by line.**

<!-- run:ML01-17 -->
```python
import math

target = 1.0
print(" raw   clipped  normalized loss  raw squared error")
for raw in (-2.0, 2.5, 6.0):
    clipped = min(4.0, max(0.0, raw))                 # project onto the interval [0, 4]
    loss = (clipped - target) ** 2 / 16.0             # normalized: the largest possible value is 1
    print(f"{raw:4.1f}  {clipped:7.1f}  {loss:15.4f}  {(raw - target) ** 2:17.2f}")

delta = 0.05
print("   n   log(2/delta)   2n     ratio      radius")
for n in (60, 738, 2952):
    ratio = math.log(2 / delta) / (2 * n)
    print(f"{n:4d}  {math.log(2 / delta):12.6f}  {2 * n:4d}  {ratio:.7f}  {math.sqrt(ratio):.7f}")
```

<!-- out:ML01-17 -->
```text
 raw   clipped  normalized loss  raw squared error
-2.0      0.0           0.0625               9.00
 2.5      2.5           0.1406               2.25
 6.0      4.0           0.5625              25.00
   n   log(2/delta)   2n     ratio      radius
  60      3.688879   120  0.0307407  0.1753302
 738      3.688879  1476  0.0024992  0.0499924
2952      3.688879  5904  0.0006248  0.0249962
```

- Line 6: `max(0.0, raw)` raises anything below 0 to 0; `min(4.0, …)` lowers anything above 4 to 4. Say: "clipped is the minimum of four and the maximum of zero and raw."
- Line 7: the normalized loss.
- Lines 12 to 14: Task D steps 8 to 11 for three sizes. The printed ratio and radius are rounded independently; `math.sqrt(ratio)` uses the unrounded stored ratio. n=60 is the size of this study's validation set: radius approximately 0.1753, or 17.5% of the unit loss range. The full interval width before clipping is approximately 0.3507, or 35.1% of that range. Four times 738 rows, 2952, halves the radius to 0.025.

Now the meaning of "95 percent": fix one predictor, draw many test sets of 738 iid rows from the law, build the interval each time, and count how often it contains the true clipped normalized risk.

<!-- run:ML01-18 -->
```python
import math
from fractions import Fraction

import numpy as np

c = 2.15                                       # one fixed, sealed predictor: the constant 2.15
support = [(x, 1 + x + e) for x in (0, 1, 2) for e in (-1, 1)]
true = sum(Fraction(1, 6) * (Fraction(43, 20) - y) ** 2 / 16 for _, y in support)
print("true clipped normalized risk of c = 43/20:", true, "approximately", round(float(true), 6))

n, delta, repeats = 738, 0.05, 2000
radius = math.sqrt(math.log(2 / delta) / (2 * n))
rng = np.random.default_rng(7)
covered = 0
for _ in range(repeats):
    y = rng.integers(0, 3, size=n) + 1 + rng.choice([-1, 1], size=n)    # fresh iid test targets
    mean = np.mean((min(4.0, max(0.0, c)) - y) ** 2 / 16)
    covered += (mean - radius <= float(true) <= mean + radius)
print("radius:", round(radius, 7), " intervals containing the true risk:", covered, "of", repeats)
print("expected number covered is at least", int((1 - delta) * repeats), "(not a guaranteed count)")

report_mean = 0.10541200880758807               # the retained study's test mean (REPORT.md)
print("retained interval:", round(max(0.0, report_mean - radius), 7), "to", round(min(1.0, report_mean + radius), 7))
```

<!-- out:ML01-18 -->
```text
true clipped normalized risk of c = 43/20: 2027/19200 approximately 0.105573
radius: 0.0499924  intervals containing the true risk: 2000 of 2000
expected number covered is at least 1900 (not a guaranteed count)
retained interval: 0.0554196 to 0.1554044

```

- Line 8: the exact risk of the constant 43/20 under the law: the average of the six normalized losses. It equals `2027/19200`, the report's value.
- Line 16: one fresh test set: n inputs, then n targets `1 + x + e`.
- Line 17: the predictor is fixed; only the rows change from one repetition to the next.
- Line 18: a comparison chain `a <= b <= c` is true when both comparisons hold; adding `True` to an integer adds 1.
- The output: all 2000 intervals contain the true risk in this simulation. The bound guarantees coverage probability at least 0.95 for each repetition, so the expected number covered is at least `2000·0.95=1900`. It does not guarantee that every batch covers at least 1900 times. If independent repetitions had coverage exactly 0.95, the count would have variance `2000·0.95·0.05=95`, not zero. The coverage probability is "at least 95 percent", and Hoeffding's radius is built from the range [0, 1] alone; these losses spread much less than the range allows (their standard deviation is about 0.1), so the radius is generous. A bound is allowed to be loose; it is not allowed to be wrong.
- The last line reproduces Task E.

**Picture.**

![Left: for target y = 1, the clipped normalized loss (solid blue) against the raw prediction from −3 to 7: flat at 1/16 below 0, a parabola between 0 and 4 with minimum 0 at 1, flat at 9/16 above 4; a grey dotted curve shows the unclipped raw squared error over 16, which leaves the plot; a dash-dot line marks the largest allowed loss 1; orange dots mark raw −2 and raw 6. Right: the Hoeffding radius against n on log-log axes, a straight line through n = 60 (0.1753), n = 738 (0.0500) and n = 2952 (0.0250).](../../../figures/ML01_clip_and_radius.png)

In the left panel the horizontal axis is the raw prediction and the vertical axis the loss for target 1. Inside the shaded band [0, 4] the two curves agree. Outside it the grey dotted raw curve keeps rising, while the blue clipped curve stays flat and below the dash-dot line at 1. In the right panel both axes are logarithmic, so the rule "radius proportional to `1/√n`" draws a straight line; the three marked sizes are the snippet's rows. Conclude: clipping turns an unbounded loss into one that lies in [0, 1], which is what the Hoeffding bound needs, and after that the only lever on the radius is the number of fresh test rows.

**Common mistake.** Letting `min` and `max` clip a nonfinite raw prediction. Python's `max(0.0, nan)` returns 0.0, because its ordering comparison `nan > 0.0` is false, so a failed computation becomes a perfectly ordinary prediction. Ordered comparisons with float NaN are false, and equality is false, but `nan != 0.0` and `nan != nan` are true. Argument order matters: `max(nan, 0.0)` retains NaN instead.

<!-- run:ML01-19 -->
```python
import math

for raw in (float("nan"), float("inf"), float("-inf")):
    print(f"raw = {raw!s:5s} -> min(4, max(0, raw)) = {min(4.0, max(0.0, raw))}")


def checked_clip(raw):
    """Refuse a nonfinite raw prediction before clipping, as data.number does in the project."""
    if type(raw) not in (int, float) or not math.isfinite(raw):
        raise ValueError(f"raw prediction must be a finite real number, got {raw!r}")
    return min(4.0, max(0.0, float(raw)))


for raw in (6.0, float("nan"), float("inf")):
    try:
        print("checked_clip(", raw, ") =", checked_clip(raw))
    except ValueError as e:
        print(type(e).__name__ + ":", e)
```

<!-- out:ML01-19 -->
```text
raw = nan   -> min(4, max(0, raw)) = 0.0
raw = inf   -> min(4, max(0, raw)) = 4.0
raw = -inf  -> min(4, max(0, raw)) = 0.0
checked_clip( 6.0 ) = 4.0
ValueError: raw prediction must be a finite real number, got nan
ValueError: raw prediction must be a finite real number, got inf
```

How to notice it: no error appears; the loss is small and plausible. Only a check of the raw value finds it. The repair is the project's order of operations: `risk.py` line 25 passes the raw prediction through `number` (in `data.py`, lines 26 to 35), which refuses anything that is not a finite real number, and only then clips on line 28.

**Why a researcher cares.** A benchmark interval needs a coverage argument for its sampling and selection procedure. [Chapter 42, section 42.1](../../../../tutorial/42_evaluation.md) builds standard errors and confidence intervals for accuracy, and states that a confidence interval "is an interval-building procedure with stated coverage across repeated samples under its assumptions"; [Math 4B, sections 4B.7 and 4B.8](../../../../tutorial/00_math_foundations_4b_statistics_for_experiments.md) check that coverage by simulation, as ML01-18 did. Training overlap or selection on test items can invalidate the stated argument. The observed average still describes those items; a coverage claim needs assumptions that match the actual computation. This does not prove coverage must fail. For example, let two candidates agree with `1+x` at x=0,1,2 and differ only at the zero-mass input x=3. Test information may choose the candidate's name, but every supported row still has normalized loss `1/16`, and both population risks are `1/16`. Every nonempty test mean equals that risk, so its Hoeffding interval contains it with probability 1. The general protocol still freezes the choice before testing; this special case explains why a protocol violation alone is not proof of miscoverage.

## Python translation and development evidence

Read [risk.py](../projects/01_finite_regression/risk.py) for validated finite sums,
[data.py](../projects/01_finite_regression/data.py) for owned role-tagged records,
and [workflow.py](../projects/01_finite_regression/workflow.py) for sealed selection.
The [preflight](../projects/01_finite_regression/preflight.py) uses hand oracles
and tiny labeled controls only. It neither generates the 60/60/738 streams nor
unlocks them. [Tests](../projects/01_finite_regression/test_project.py) exercise
the actual guards and count test-factory calls. Browser controls illustrate
finite calculations separately; they do not execute Python or saved evidence.
The accepted retained report (not included in public edition) and
results record (not included in this public edition) are available;
use the protocol and report to distinguish the retained study from hand calculations.

For an exact calculation, Python's `Fraction` makes the sample mean argument
inspectable without rounding:

```python
from fractions import Fraction
ys = [Fraction(1), Fraction(2), Fraction(2)]
mean = sum(ys) / len(ys)
mse = sum((mean-y)**2 for y in ys) / len(ys)
print(mean, mse)
```

Expected: `5/3 2/9`. This verifies that exact hand fixture, not population
generalization or an arbitrary numeric implementation.

### Step by step: the Fraction snippet, and what a seal does in code

This part walks the five-line `Fraction` program above line by line, compares it with floats, and then shows in a few lines what the project's seal does: turn the selected model into fixed bytes and a hash, so that later bytes can be checked against the recorded digest, subject to the collision limit explained above.

**Say it aloud.**

- `mean = sum(ys) / len(ys)`: "mean is assigned the sum of ys divided by the length of ys." The `=` is assignment, not equality.
- `mse = sum((mean-y)**2 for y in ys) / len(ys)`: "mse is assigned the sum of mean minus y, squared, for y in ys, divided by the length of ys": the formula `(1/m)Σ_i(c−y_i)²` with `c` = the mean.
- `hashlib.sha256(blob).hexdigest()`: "the hexadecimal digest of the SHA-256 hash of blob": a 64-character fingerprint of the bytes.

**How to think about it.**

1. What does each name hold after each line? Trace it (below).
2. Why `Fraction`? Because `5/3` has no finite binary expansion; a float stores a nearby number. `Fraction` keeps the exact rational, so the printed result can be compared with the hand result character for character.
3. What does a seal protect against? An honest mistake as much as a dishonest one: someone (often yourself, weeks later) edits a coefficient or a setting after seeing the test, and the record no longer says which computation was tested.
4. What does it NOT protect against? The text says it: "Public role guards are workflow checks, not a security boundary." A changed hash shows that bytes changed; it does not stop anyone from reading the test data.

**By hand, every step.** Trace the original snippet.

1. `ys = [Fraction(1), Fraction(2), Fraction(2)]`: ys holds three exact numbers 1, 2, 2.
2. `sum(ys)`: `1+2=3`, `3+2=5`. `len(ys)`: 3.
3. `mean = 5/3`, kept as the exact fraction 5/3.
4. The generator `(mean-y)**2 for y in ys` produces `(5/3−1)²=(2/3)²=4/9`, then `(5/3−2)²=(−1/3)²=1/9`, then `1/9`.
5. `sum(...)`: `4/9+1/9+1/9=6/9`, which `Fraction` stores in lowest terms as 2/3.
6. Divide by 3: `(2/3)/3=2/9`.
7. `print(mean, mse)` prints `5/3 2/9`: worked example 2's numbers.

**In Python, line by line.** The same program with every intermediate value printed, and the float version beside it.

<!-- run:ML01-20 -->
```python
from fractions import Fraction

ys = [Fraction(1), Fraction(2), Fraction(2)]
mean = sum(ys) / len(ys)
squared = [(mean - y) ** 2 for y in ys]
mse = sum(squared) / len(ys)
print("sum(ys) =", sum(ys), " len(ys) =", len(ys))
print("mean =", mean)
print("squared errors =", [str(s) for s in squared])
print(mean, mse)

float_mean = sum([1.0, 2.0, 2.0]) / 3
print("float version:", float_mean, sum((float_mean - y) ** 2 for y in [1.0, 2.0, 2.0]) / 3)
```

<!-- out:ML01-20 -->
```text
sum(ys) = 5  len(ys) = 3
mean = 5/3
squared errors = ['4/9', '1/9', '1/9']
5/3 2/9
float version: 1.6666666666666667 0.1234567890032222
```

- Line 5: the list of squared errors, kept so it can be printed: 4/9, 1/9, 1/9 (step 4).
- Line 10: the original program's output line, `5/3 2/9`.
- Lines 12 and 13: floats print `1.6666666666666667` and `0.1234567890032222`: close to 5/3 and 2/9, not equal to them. For a hand check, compare fractions; for a numerical program, compare floats with a tolerance.

Now the seal. The function `canonical` below is re-typed from `data.py` lines 38 and 39; the hash is the one `digest` computes on lines 42 and 43, and `workflow.py` line 68 applies them to the whole selection record.

<!-- run:ML01-21 -->
```python
import hashlib
import json


def canonical(value):
    """One fixed byte string for a record, as data.py's canonical does: sorted keys, no spaces."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


selected = {"kind": "affine", "coefficients": [1.0, 0.5], "tie": "constant first", "clip": [0.0, 4.0]}
blob = canonical(selected)
seal = hashlib.sha256(blob).hexdigest()
print("bytes:", blob.decode())
print("sha256:", seal[:16], "...")

# After the seal, someone changes the slope by one thousandth.
edited = dict(selected, coefficients=[1.0, 0.501])
print("edited sha256:", hashlib.sha256(canonical(edited)).hexdigest()[:16], "...")
print("seal still matches:", hashlib.sha256(canonical(edited)).hexdigest() == seal)
try:
    canonical({"coefficients": [float("nan"), 0.5]})
except ValueError as e:
    print(type(e).__name__ + ":", e)
```

<!-- out:ML01-21 -->
```text
bytes: {"clip":[0.0,4.0],"coefficients":[1.0,0.5],"kind":"affine","tie":"constant first"}
sha256: 4295d89409f8abf6 ...
edited sha256: 284a6cc243ed79a1 ...
seal still matches: False
ValueError: Out of range float values are not JSON compliant: nan
```

- Line 7: `json.dumps` writes the record as text. `sort_keys=True` fixes the key order, and `separators=(",", ":")` removes spaces, so the same record always gives the same bytes. `allow_nan=False` refuses `nan` and infinities. `.encode("utf-8")` turns the text into bytes.
- Line 10: a toy selection record (the real one also holds the data fingerprints, metrics, sources and runtime).
- Line 12: the SHA-256 hash as 64 hexadecimal characters; the print shows the first 16.
- Lines 17 to 19: a change of one thousandth in the slope gives an unrelated hash, and the comparison with the stored seal is `False`.
- Lines 20 to 23: a record holding `nan` is refused before it can be sealed.

**Why a researcher cares.** Saying exactly which model produced a number is the first requirement of a reproducible result. [Chapter 42, section 42.4](../../../../tutorial/42_evaluation.md) asks you to "Record sources, dates and hashes" and to freeze tests before training. In this project the seal of the selection (SHA-256 `f578c572…`) was recorded before the delayed test was opened (REPORT.md (not included in public edition)), so anyone can check that the tested model is the selected one.

## Mental model and translation practice

A predictor is a rule; fitting selects its parameters; risk averages a chosen
loss under a chosen weighting law. Say which of those you are changing.
“Hold the predictor fixed and change population masses” is different from
“refit on a new sample.” “Seal before testing” translates into immutable
selected-model bytes, a digest check and a delayed one-use test factory.
Repair “zero mass means mean zero”: zero is our arbitrary display convention,
not a uniquely defined conditional response. Repair “a low test value proves
generalization”: it is an observation with a sampling/conditioning contract.

### Step by step: the two sentences that are easy to confuse

This part turns the section's two contrasted sentences into numbers: "hold the predictor fixed and change the population masses" and "refit on a new sample".

**Say it aloud.**

- "Hold the predictor fixed and change population masses": "keep the rule g, change the law p, and compute R(g) again." Only the weights in `Σ p(x,y)(g(x)−y)²` change.
- "Refit on a new sample": "draw new rows, run the fitting procedure again, and get a new rule." The rule changes; the law does not.
- "Seal before testing": "write the chosen computation to bytes and record their hash before the test rows are read."

**How to think about it.**

1. Which of the three things is changing: the rule, the law, or the data? Name it before computing anything.
2. If the law changes (for example, inputs near 1 become more common after deployment), a fixed rule's risk can change, with no training at all. This is called **distribution shift**.
3. If the training sample changes, the fitted rule can change even though the law is the same. Measuring that variation requires repeated fits. Conditional on one realized fitted rule g, an independent test mean estimates `R(g)` with variance `Var_test(ℓ(g(X),Y))/n`. Here only the test rows vary; one test does not measure the spread of rules across training samples.

**By hand, every step.** The fixed rule g=2. At each input the target is x or x+2 with probability 1/2.

1. Expected loss at x=0: `(1/2)(2−0)²+(1/2)(2−2)²=2`.
2. At x=1: `(1/2)(2−1)²+(1/2)(2−3)²=1`.
3. At x=2: `(1/2)(2−2)²+(1/2)(2−4)²=2`.
4. Uniform input masses 1/3 each: `R=(1/3)(2+1+2)=5/3`.
5. Shifted input masses 1/6, 2/3, 1/6: `R=(1/6)·2+(2/3)·1+(1/6)·2=1/3+2/3+1/3=4/3`.
6. Same rule, different law, different risk: `5/3` against `4/3`.

**In Python, line by line.**

<!-- run:ML01-22 -->
```python
from fractions import Fraction

import numpy as np

g = lambda x: 2                                           # one fixed predictor


def risk(g, masses):
    """Population risk when input x has mass masses[x] and Y is x or x + 2, each with probability 1/2."""
    return sum(masses[x] * Fraction(1, 2) * ((g(x) - x) ** 2 + (g(x) - (x + 2)) ** 2) for x in masses)


uniform = {0: Fraction(1, 3), 1: Fraction(1, 3), 2: Fraction(1, 3)}
shifted = {0: Fraction(1, 6), 1: Fraction(2, 3), 2: Fraction(1, 6)}
print("fixed g = 2, uniform input masses:", risk(g, uniform))
print("fixed g = 2, shifted input masses:", risk(g, shifted))

rng = np.random.default_rng(0)
for sample in range(3):
    x = rng.integers(0, 3, size=10)
    y = 1 + x + rng.choice([-1, 1], size=10)
    print(f"refit on new sample {sample}: fitted constant = {y.mean():.1f}")
```

<!-- out:ML01-22 -->
```text
fixed g = 2, uniform input masses: 5/3
fixed g = 2, shifted input masses: 4/3
refit on new sample 0: fitted constant = 2.6
refit on new sample 1: fitted constant = 1.8
refit on new sample 2: fitted constant = 2.0
```

- Line 5: the rule is fixed once and never refitted in the first half.
- Lines 8 to 10: the risk as a function of the input masses; the conditional law of Y given x stays the same.
- Lines 15 and 16: steps 4 and 5: 5/3 and 4/3.
- Lines 18 to 22: three new samples of 10 rows from the same law; refitting the constant (the sample mean) gives three different rules.

**Why a researcher cares.** A model deployed on traffic that differs from its test data is the "fixed predictor, changed masses" case: its risk changes although nobody touched it. A paper that reports one training run is the "one sample" case: a second run on fresh data, or with a different seed, can give a different fitted model. [Chapter 42, section 42.1](../../../../tutorial/42_evaluation.md) puts both in its mental model: a score belongs to "one configured system on one set of items".

**Vocabulary for exercise 12.** A **hypothesis class** is a model family G. **Empirical risk minimization (ERM)** means choosing a member of G with the smallest training empirical risk, if a minimum exists. The affine family `{x↦a+bx: a,b∈ℝ}` contains infinitely many predictors: fixing b=0 and varying a already gives infinitely many constants. The number of test rows does not change that family. PAC was expanded in the bounded-evaluation section.

## Exercises

1. List a feature, target, parameter and estimand for the finite regression task.
2. For y=[0,4], derive the optimal constant and its empirical MSE.
3. In the six-point population, compute raw risk of g=0 directly and by decomposition.
4. Let g(x)=1+x+d. Derive its population squared risk as a function of d.
5. Add a zero-mass input with g=100. What changes? What if it acquires positive mass?
6. For x=0 give mass 1/2 each to y=0,2; for x=1 give zero total mass. Derive μ,v and the risk of g(0)=3,g(1)=100.
7. Why can the line in the tiny validation example lose despite zero training error?
8. Compute clipped normalized loss for raw predictions −2 and 6 with target 1. Compare raw squared errors.
9. Can target 5 enter that evaluator? Can raw Infinity be silently clipped?
10. A selected model's test loss led to changing its slope. Which inferential premise was broken?
11. Two roles contain equal x,y values but different draw IDs. Is that automatically leakage? Contrast repeated entity data.
12. Does a finite test sample make the family of all affine coefficients a finite hypothesis class?

## Worked solutions

1. Feature x; response target y; fitted intercept/slope; estimand the selected clipped predictor's normalized squared risk under the stipulated six-point law. Input values are data, not parameters.
2. Mean 2. Complete the square: `(c²+(c−4)²)/2=(c−2)²+4`, uniquely minimized at 2, empirical MSE 4.
3. Squared targets 0,4,1,9,4,16 sum 34, risk 17/3. Noise 1 plus average squared conditional means `(1+4+9)/3=14/3` gives 17/3.
4. Approximation error is d at each positive-mass input, so risk 1+d². The minimum is at d=0; this is a population identity, not a guarantee that training recovers that parameter.
5. Risk contributions remain zero. Positive mass changes the law and requires a conditional target law; the old display mean 0 cannot be reused as a fact about it.
6. q(0)=1, μ(0)=1, v(0)=1. q(1)=0, with arbitrary stored mean/variance 0. Direct risk `[(3−0)²+(3−2)²]/2=5`; decomposition `1+(3−1)²=5`. The g(1) value contributes nothing.
7. Validation is a different set of observed errors: constant errors −1,−1 give MSE 1; line errors −2,0 give MSE 2. Training flexibility alone is not a selection criterion under the declared validation rule.
8. Clip −2 to 0: loss 1/16 versus raw squared error 9. Clip 6 to 4: loss 9/16 versus raw squared error 25. Only the clipped losses have the stated normalization/range.
9. No to both: target violates the interval/support contract; Infinity violates the raw computation contract before clipping.
10. The loss function was not fixed independently of the test sample after conditioning on fitting/selection. The original one-predictor bound cannot justify the modified selected result.
11. Independent draws may repeat values and remain valid. Repeated measurements of the same entity can be dependent or share information, requiring a group-level split and its own sampling assumptions.
12. No. The fitted predictor can be conditioned on for a fresh independent test bound, but its coefficient family is continuous, not finite-class ERM/PAC.

## Checkpoint

Derive the risk decomposition with its zero-mass convention, fit a constant
by completing the square, and explain a role-boundary failure. Define the
clipped estimand and all fixed-predictor uncertainty premises without implying
a principal experiment ran. Continue to [ML02](ml02_linear_regression_with_qr.md).

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever a paper, a script or a colleague reports how well a model does.

1. **Task.** What are the inputs, the target, the rule and the loss? Is it regression (a number) or classification (a label), and does the model output a label or a probability?
2. **Estimand.** Which risk is meant: the expected loss of which fixed rule, under which law? Raw or clipped, normalized or not?
3. **Empirical or population.** Is the number an average over observed rows? Over how many? How large is its typical sampling miss (`sd/√n`, or a stated interval with its assumptions)?
4. **Roles.** Which rows fitted the parameters, which chose among candidates, which measured the final rule? Were the identities disjoint? Did any preprocessing see validation or test rows?
5. **Choices.** How many candidates, settings, seeds or prompts were tried before this number was reported, and on which rows were they compared? If the test rows helped choose, the score can be optimistic on average; neither the sign of one realized gap nor strict bias is guaranteed.
6. **Baseline.** What do the mean baseline (regression) and the majority or frequency baseline (classification) score under the same protocol?
7. **Floor.** What is the smallest risk possible (the noise term)? Does the reported test mean fall below it? Sampling variation alone can do that; inspect the protocol and quantify uncertainty before attributing the result to leakage.
8. **Independence.** Are the rows independent draws? Repeated entities or neighbouring pieces of one sequence need group or time splits.
9. **Claim.** Does the sentence claim more than the evidence: "generalizes" from one test set, "better" from one seed, "the model is good" from a training loss?

### Where this lives in real systems

Every pointer below was opened and checked on 2026-12-08.

- Training loss as an empirical risk with log loss: `code/01_first_taste.py` line 234, `loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())`. Cross-entropy by hand: [Math 4A, sections 4A.24 to 4A.26](../../../../tutorial/00_math_foundations_4a_chance_to_cross_entropy.md); for the Transformer: [Chapter 10, section 10.2](../../../../tutorial/10_training_and_inference.md).
- A noisy validation estimate, averaged on purpose: `code/03_train_tiny_gpt.py` lines 128 to 134 ("average a few batches; one batch is too noisy").
- A split by position for dependent rows, and selection on validation: `code/03_train_tiny_gpt.py` lines 104 and 105 (split) and 147 to 155 (keep the best validation checkpoint); [Chapter 10, section 10.10](../../../../tutorial/10_training_and_inference.md).
- Uncertainty of an evaluation score and what a confidence interval promises: [Chapter 42, section 42.1](../../../../tutorial/42_evaluation.md); selection pressure on public tests: [section 42.4](../../../../tutorial/42_evaluation.md); simulation checks of coverage and of many comparisons: [Math 4B, sections 4B.6 to 4B.8 and 4B.17](../../../../tutorial/00_math_foundations_4b_statistics_for_experiments.md).
- Splits, leakage and nested selection in a classical setting: [the classical-ML chapter, sections 2 and 26](../../../../tutorial/00_classical_ml_foundations.md), and `code/ml/ml1.py` line 274 (`nested_selection`: an inner search for the setting inside untouched outer folds).
- This lesson's project: [risk.py](../projects/01_finite_regression/risk.py) (bounded loss line 24, decomposition line 54, Hoeffding interval line 96), [data.py](../projects/01_finite_regression/data.py) (finite-number check line 26, canonical bytes line 38), [workflow.py](../projects/01_finite_regression/workflow.py) (selection with tie rule line 59, seal line 68, one-use test gate line 91).

### A small investigation

The retained study (REPORT.md (not included in public edition)) fitted a constant and a line on 60 training rows, compared them on 60 validation rows, and validation chose the constant, although the law's conditional mean is the line `1+x`. Question: under the stipulated law with truly iid rows, how often does a 60/60 study choose the constant?

- **Prediction, written before running.** The population rule `1+x` has lower risk than any constant, but a fitted line can differ from it; the fitted candidates' ranking can change with the training rows. My prediction was that validation picks the constant in roughly 10 to 30 percent of replications, based on the radius at n=60 being about 0.175 on a loss whose typical size is 0.1. The result below tests that prediction.
- **Method.** Repeat the study 10,000 times with NumPy's generator, seed 2026: draw 60 training and 60 validation rows from the six-point law; fit the constant (the training mean) and the line (least squares, with `np.linalg.lstsq` as a tool that ML02 explains); compare their clipped normalized validation means, ties to the constant, as in the study; and compute each candidate's exact population clipped normalized risk.
- **Criterion, decided before running.** The prediction passes if the fraction of replications that pick the constant lies between 0.10 and 0.30.

<!-- run:ML01-23 -->
```python
import numpy as np

rng = np.random.default_rng(2026)
SUPPORT = [(x, 1 + x + e) for x in (0, 1, 2) for e in (-1, 1)]     # six outcomes, mass 1/6 each


def draw_rows(m):
    x = rng.integers(0, 3, size=m)
    return x, 1 + x + rng.choice([-1, 1], size=m)


def clipped_loss(raw, y):
    return (np.clip(raw, 0.0, 4.0) - y) ** 2 / 16.0


def population_clipped_risk(a, b):
    """Exact clipped normalized risk of g(x) = a + b x: the average over the six equally likely outcomes."""
    return np.mean([clipped_loss(a + b * x, y) for x, y in SUPPORT])


replications = 10000
picked_constant = wrong_pick = 0
risk_constant, risk_affine, differences = [], [], []
for _ in range(replications):
    xt, yt = draw_rows(60)                                    # training rows
    xv, yv = draw_rows(60)                                    # validation rows
    c = yt.mean()                                             # constant candidate: the training mean
    A = np.column_stack([np.ones(60), xt])
    a, b = np.linalg.lstsq(A, yt, rcond=None)[0]              # affine candidate (ML02 derives this)
    val_constant = clipped_loss(c, yv).mean()
    val_affine = clipped_loss(a + b * xv, yv).mean()
    differences.append(val_constant - val_affine)
    chose_constant = val_constant <= val_affine               # ties go to the constant, as in the study
    pc, pa = population_clipped_risk(c, 0.0), population_clipped_risk(a, b)
    risk_constant.append(pc)
    risk_affine.append(pa)
    picked_constant += chose_constant
    wrong_pick += (pc > pa) if chose_constant else (pa > pc)
print("replications:", replications)
print("validation picked the constant:", picked_constant, f"({picked_constant / replications:.4f})")
print("picked the candidate with the higher population risk:", wrong_pick,
      f"({wrong_pick / replications:.4f})")
print("mean population risk, constant:", round(float(np.mean(risk_constant)), 4),
      " affine:", round(float(np.mean(risk_affine)), 4))
print("affine better in population in", int(np.sum(np.array(risk_affine) < np.array(risk_constant))), "replications")
print("validation mean of constant minus affine: average", round(float(np.mean(differences)), 4),
      " standard deviation", round(float(np.std(differences)), 4))
```

<!-- out:ML01-23 -->
```text
replications: 10000
validation picked the constant: 14 (0.0014)
picked the candidate with the higher population risk: 14 (0.0014)
mean population risk, constant: 0.1059  affine: 0.0646
affine better in population in 10000 replications
validation mean of constant minus affine: average 0.0413  standard deviation 0.0141
```

How the snippet works: `np.column_stack([np.ones(60), xt])` builds the 60-by-2 table whose rows are `[1, x_i]`. `np.linalg.lstsq(A, yt, rcond=None)` returns a tuple of four results. The first is the fitted coefficient array; the other three are diagnostics of the fit. `[0]` selects that first result, then `a, b = ...` unpacks its two entries into the intercept a and slope b, in the design's column order. Say "take the coefficient array, then assign its first entry to a and its second to b". ML02 derives the line fit. `np.clip` is the array version of `min(4, max(0, raw))`. The exact population risk averages the clipped normalized loss over the six outcomes, each with mass 1/6. `wrong_pick` counts choices whose exact risk is strictly higher than the alternative's; a tie in population risk is not a wrong pick.

- **Result.** Validation picked the constant in 14 of 10,000 replications (0.0014), far below my predicted range: the prediction fails. In every replication the fitted line had the lower population risk (mean 0.0646 against 0.1059), so each of those 14 picks was a wrong pick.
- **Why my prediction was wrong.** I compared the radius 0.175 with the gap between the candidates, but the Hoeffding radius is a worst case for any loss that can be anywhere in [0, 1]. These losses spread much less. The last line of the output measures the real noise: the difference of the two validation means averages 0.0413 with a standard deviation of only 0.0141, so the constant wins only when the difference falls about three standard deviations (0.0413/0.0141≈2.9) below its average. A worst-case bound is a poor guide to how often a comparison goes wrong; the measured spread of the quantity you compare is the right one.
- **What it says about the study.** Under ideal iid sampling, the retained outcome is a rare event, about one study in seven hundred. Its validation counts were unusual: at x=2, 17 rows had y=2 and only 6 had y=4 (REPORT.md (not included in public edition), table of counts), which favours low predictions there. This investigation cannot tell whether the study met a rare sample or whether its seeded generator departs from the ideal law; the report itself says that seeded rows "do not prove iid". It does show that one selection outcome is weak evidence about which family is better, and that the protocol was right to report the selection as it happened rather than rerun it.
- **What would have changed my mind.** A constant-selection fraction near 0.5 would mean that validation selected each candidate about half the time. It would not establish that validation cannot distinguish them: refitting can change which candidate has lower population risk. I would compare the selected candidate's exact risk with the alternative's, using `wrong_pick`, before judging selection quality. A fraction in my predicted range would have supported my prediction about how often the constant is selected.

### Say it in one minute

Practise this aloud until you can say it without reading.

"A supervised task has four pieces: inputs, a target, a rule that maps inputs to predictions, and a loss that scores one prediction. Squared error suits numbers; zero-one loss and log loss suit labels. The risk of a rule is its expected loss on a fresh draw from the population. The empirical risk is the average loss on observed rows; for iid rows independent of the fixed rule it is unbiased, and its typical miss shrinks like one over the square root of the number of rows. Under squared loss the best possible rule is the conditional mean, and every rule's risk is the noise plus its squared distance from that mean, so no predictor using only these features has population risk below the noise floor. A fitted constant is the training mean; it is the first baseline, with the majority label for classification. Training rows fit parameters, validation rows choose among finished candidates, and test rows measure the one sealed choice once. If the test rows help choose, the reported score can be optimistic on average. A single test mean below the population noise floor can also arise without leakage. A Hoeffding interval for a bounded loss covers the risk of one fixed rule over repeated fresh test sets; using those rows to choose a rule needs a separate coverage argument."

## More practice, fully worked

Work each problem on paper before you read its solution. The problems go from routine to hard.

**Problem 1 (by hand).** For the rule `g(x)=x+1/2`, compute the empirical risk on the five rows `(0,2), (1,1), (1,3), (2,2), (2,4)` and the population risk under the six-point law. Check the population risk with the decomposition.

*Solution.*

1. Row (0,2): prediction `1/2`; error `1/2−2=−3/2`; loss `9/4`.
2. Row (1,1): prediction `3/2`; error `1/2`; loss `1/4`.
3. Row (1,3): prediction `3/2`; error `−3/2`; loss `9/4`.
4. Row (2,2): prediction `5/2`; error `1/2`; loss `1/4`.
5. Row (2,4): prediction `5/2`; error `−3/2`; loss `9/4`.
6. Sum: `3·(9/4)+2·(1/4)=27/4+2/4=29/4`. Empirical risk: `(29/4)/5=29/20=1.45`.
7. Population: at each x the targets are x and x+2. Errors `x+1/2−x=1/2` and `x+1/2−(x+2)=−3/2`; losses `1/4` and `9/4`; their average `(1/4+9/4)/2=10/8=5/4`. The same at every x, so `R=5/4`.
8. Decomposition: `g(x)−μ(x)=x+1/2−(1+x)=−1/2` at every x, so the approximation term is `1/4`; noise 1; total `5/4`. The same.
9. The sample of five rows overestimates the risk (1.45 against 1.25) because it holds three rows with y=x+2 and only two with y=x.

**Problem 2 (find and repair the error).** A student computes the population risk of g=2 as `sum(p * (g(x) - y) for x, y, p in law) ** 2` and gets 0. Find the error, show why the result is 0, and repair it.

*Solution.*

1. The square is outside the sum: the code computes `(E[g(X)−Y])²`, the square of the average error, not `E[(g(X)−Y)²]`.
2. Why 0: the errors of g=2 on the six outcomes are 2, 0, 1, −1, 0, −2. Their mass-weighted sum is `(1/6)(2+0+1−1+0−2)=0`. Zero squared is 0.
3. Repair: `sum(p * (g(x) - y) ** 2 for x, y, p in law)`, which gives `(1/6)(4+0+1+1+0+4)=5/3`.
4. How a check would catch it: a risk of 0 means every prediction is exact, and the rule g=2 is visibly wrong at (0,0). Any risk of 0 deserves a hand check of one row.

**Problem 3 (explain aloud).** A colleague says: "I tried 40 learning rates and kept the one with the best test accuracy, 91.2 percent, so the model's accuracy is 91.2 percent." Explain aloud, in under a minute, what is wrong and what to do.

*Model answer.* "The test set chose the learning rate, so it is no longer an independent measurement. Each of the 40 test accuracies is a noisy estimate of its run's true accuracy, and taking the best of 40 can favour a run whose score error happened to be positive. This selection can make the reported score optimistic on average; one observed score need not overestimate accuracy. The size of the optimism depends on the candidates' true performance and on how their score errors move together. Adding a candidate need not increase it. The repair is to choose the learning rate on a validation split, freeze that choice, and then measure once on a test set that played no part. If the data are scarce, use nested cross-validation, where the choice is made inside each outer fold. And report how many settings were tried."

For a counterexample to "more candidates always means more bias", use this lesson's one-row test and rules `g₁(x)=x−2`, `g₂(x)=x+4`. Each has population risk `(4+16)/2=10`. Whichever row appears, the test winner scores 4, so its score-minus-risk gap is −6. Add `g₃(x)=1+x`: it always scores 1, always wins and has risk 1. The gap becomes 0. More candidates improved true performance enough to remove this bias.

**Problem 4 (coding).** Use the eight-row split of the section on fitting, selecting and testing (train `r0, r5, r7, r2`; validation `r1, r6`; test `r4, r3`). Fit the mean baseline on the training rows, compare it on validation with the fixed rule `1+x`, read the test set once for the chosen rule only, and print the population risks of both candidates for comparison.

*Solution.*

<!-- run:ML01-24 -->
```python
from fractions import Fraction

data = {"r0": (0, 0), "r1": (0, 2), "r2": (1, 1), "r3": (1, 3),
        "r4": (2, 2), "r5": (2, 4), "r6": (1, 1), "r7": (0, 2)}
roles = {"train": ["r0", "r5", "r7", "r2"], "validation": ["r1", "r6"], "test": ["r4", "r3"]}


def rows(role):
    return [data[k] for k in roles[role]]


def mse(rule, role):
    rs = rows(role)
    return Fraction(sum((rule(x) - y) ** 2 for x, y in rs), len(rs))


def population_risk(rule):
    return sum(Fraction(1, 6) * (rule(x) - (1 + x + e)) ** 2 for x in (0, 1, 2) for e in (-1, 1))


train_mean = Fraction(sum(y for _, y in rows("train")), len(rows("train")))
candidates = [("mean baseline", lambda x: train_mean), ("rule 1 + x", lambda x: 1 + x)]
print("training mean:", train_mean)
for name, rule in candidates:
    print(f"{name:13s} validation MSE = {mse(rule, 'validation')}")
name, rule = min(candidates, key=lambda c: mse(c[1], "validation"))
print("selected on validation:", name)
print("its test MSE (read once):", mse(rule, "test"))
print("population risks, for comparison:", {n: str(population_risk(r)) for n, r in candidates})
```

<!-- out:ML01-24 -->
```text
training mean: 7/4
mean baseline validation MSE = 5/16
rule 1 + x    validation MSE = 1
selected on validation: mean baseline
its test MSE (read once): 13/16
population risks, for comparison: {'mean baseline': '83/48', 'rule 1 + x': '1'}
```

How it works. The training targets are 0, 4, 2, 1, so the mean baseline predicts `7/4`. On validation, `(0,2)` and `(1,1)`, the baseline's squared errors are `(7/4−2)²=1/16` and `(7/4−1)²=9/16`, mean `5/16`; the rule `1+x` has errors −1 and +1, mean 1. Validation picks the baseline. Its single test reading is `[(7/4−2)²+(7/4−3)²]/2=(1/16+25/16)/2=13/16`. Its population risk follows the decomposition: `1+[(7/4−1)²+(7/4−2)²+(7/4−3)²]/3=1+(9+1+25)/48=83/48≈1.73`, worse than the rule's 1. With these two validation rows, selection chose the worse population rule, and the test value 13/16 is one noisy reading. It is below the population noise floor 1 even though the test did not choose the rule. The protocol was followed; the sample sizes were too small for it to choose well.

**Problem 5 (connects to machine learning).** A toy language model predicts the next token from a vocabulary of four tokens a, b, c, d. In the training text the counts are a: 4, b: 2, c: 1, d: 1. Compute the mean log loss on that text of (a) the uniform baseline, which gives every token probability 1/4, and (b) the frequency baseline, which gives each token its training frequency. What must a model that uses context achieve?

*Solution.*

1. Uniform: every token gets probability 1/4, so every position costs `−ln(1/4)=ln 4≈1.3863` nats. Mean 1.3863.
2. Frequencies: `4/8=1/2`, `2/8=1/4`, `1/8`, `1/8`.
3. Costs per occurrence: a: `ln 2≈0.6931`; b: `ln 4≈1.3863`; c and d: `ln 8≈2.0794`.
4. Keep the logs exact until the final rounding: `[4 ln 2+2 ln 4+2 ln 8]/8=(4+4+6)ln 2/8=(7/4)ln 2≈1.213007566≈1.2130` nats. The final value is rounded to four decimals.
5. Check by a different route: the weighted average is `(7/4)ln 2≈1.2130`, because the costs are 1, 2 and 3 times `ln 2` with weights 1/2, 1/4 and 1/4: `1/2+2/4+3/4=7/4`.
6. To demonstrate a held-out log-loss advantage, freeze the probabilities `(1/2,1/4,1/8,1/8)` learned from training and evaluate both models on the same held-out text. With held-out counts `n_a,n_b,n_c,n_d` and total `N>0`, the baseline mean is `[n_a ln 2+n_b ln 4+(n_c+n_d)ln 8]/N`. If every held-out token is d, its loss is `ln 8≈2.0794`, not 1.2130. The training loss is not a fixed held-out benchmark.

**Problem 6 (hard: a proof).** Let `L_a` and `L_b` be the test losses of two fixed rules on the same random test set. Prove that `E[min(L_a, L_b)] ≤ min(E[L_a], E[L_b])`, and say what this means for reporting the winner's test score. When does equality hold?

*Solution.*

- What is to be shown: an inequality between two numbers.
- What may be assumed: expectation is monotone (if `U ≤ V` on every outcome, then `E[U] ≤ E[V]`), from lesson 054.

1. On every outcome, `min(L_a, L_b) ≤ L_a`. (A minimum is at most each of its arguments.)
2. So `E[min(L_a, L_b)] ≤ E[L_a]`. (Monotonicity.)
3. In the same way, `E[min(L_a, L_b)] ≤ E[L_b]`.
4. A number at most both `E[L_a]` and `E[L_b]` is at most the smaller of them: `E[min(L_a, L_b)] ≤ min(E[L_a], E[L_b])`.
5. Meaning: the expected reported score of the test winner is at most the better of the two true risks; reporting the winner's score is optimistic on average, even when both rules are equally good.
6. For these finite losses, equality holds if `L_a≤L_b` with probability one, or if `L_b≤L_a` with probability one. In either case the no-worse rule equals the minimum on every positive-probability outcome, so its expectation is both sides of the inequality. Ties are allowed.
7. If both `P(L_a<L_b)>0` and `P(L_b<L_a)>0`, then each of steps 2 and 3 is strict: the nonnegative difference from each rule is positive on at least one positive-probability outcome. This is exactly the strict case, since otherwise one rule is always no worse.
8. A changing winner caused only by tie-breaking is not enough. Let `(L_a,L_b)` be `(0,0)` or `(1,2)`, each with probability 1/2, and let ties choose b. The selected name changes, but `E[min]=1/2=min(1/2,1)`.

**Problem 7 (hard: planning).** How many fresh iid test rows does the Hoeffding radius need, at δ=0.05, to be at most 0.01 for a loss in [0, 1]? What does quadrupling a radius-0.05 test buy?

*Solution.*

1. Require `sqrt(ln(2/δ)/(2n)) ≤ 0.01`.
2. Square both sides (both are positive): `ln 40/(2n) ≤ 0.0001`.
3. Rearrange: `n ≥ ln 40/(2·0.0001)≈18444.4`.
4. n is a whole number, so `n=18445`. Check: `sqrt(ln(40)/36890)≈0.0099998`, slightly under 0.01.
5. Quadrupling n from 738 to 2952 halves the radius from 0.0500 to 0.0250 (ML01-17). Going from 0.05 to 0.01 divides the radius by 5 and so multiplies n by 25: `738·25=18450`, close to the exact 18445.

## Notebook

The companion notebook is [pqML01_supervised_tasks_risk_and_splits.ipynb](../../../../notebooks/prereq_steps/pqML01_supervised_tasks_risk_and_splits.ipynb) (source of truth: `pqML01_supervised_tasks_risk_and_splits.py` in the same folder, in Jupytext percent format). It follows this lesson's order: the task and one loss, empirical against population risk, the sampling cloud of an empirical risk, regression and classification losses, the conditional-mean decomposition, the constant fit and the baselines, the seeded split, the selection bias of choosing on the test set, clipping and the Hoeffding radius, and the investigation. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the rows, the rule, the sample sizes, the seeds, the number K of candidates and the test size. The notebook draws this lesson's nine figures live from `code/prereq_steps/figures/fML01.py`, redraws the sampling cloud and the selection-bias curve for your own settings, and ends with five "Try it" exercises, each with a worked answer cell that runs. Open it with `.venv/bin/jupyter lab notebooks/prereq_steps/pqML01_supervised_tasks_risk_and_splits.ipynb` from the repository root.

## Sources

The original source-check record is `runs/prereq_steps_20261208/ML01_sources_checked.md`. The first repair reopened the Python `hashlib` page and opened the comparison and NumPy standard-deviation pages below on 2026-12-08; its evidence is recorded in `runs/prereq_steps_20261208/neon_review/ML01_disposition.md`. The second review's checks of `numpy.linalg.lstsq` and Python unpacking are recorded in `runs/prereq_steps_20261208/second_pass/ML01_disposition.md`.

**Primary sources**

1. G. James, D. Witten, T. Hastie, R. Tibshirani and J. Taylor, *An Introduction to Statistical Learning with Applications in Python* (2023), free PDF from <https://www.statlearning.com/>. Accessed 2026-12-08. Section 2.1.5: problems "with a quantitative response" are regression problems and those with "a qualitative response" classification problems. Section 2.2.1: "there is no guarantee that the method with the lowest training MSE will also have the lowest test MSE". Section 2.2.3: the training error rate as the average of an indicator "that equals 1 if" the predicted label differs. Section 5.1.1: the validation set approach "involves randomly dividing the available set of observations into two parts, a training set and a validation set or hold-out set". Used in: the step-by-step parts on the task and losses, on baselines, and on splitting.
2. G. C. Cawley and N. L. C. Talbot, "On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation", *Journal of Machine Learning Research* 11 (2010), 2079–2107. <https://jmlr.org/papers/v11/cawley10a.html>. Accessed 2026-12-08. The abstract states that "some common performance evaluation practices are susceptible to a form of selection bias" caused by over-fitting in model selection. Used in: the selection-bias demonstration and Problem 3.
3. Hoeffding's inequality, as stated in the Wikipedia article "Hoeffding's inequality", <https://en.wikipedia.org/wiki/Hoeffding%27s_inequality>. Accessed 2026-12-08. The two-sided bound `P(|S_n−E[S_n]| ≥ t) ≤ 2exp(−2t²/Σ(b_i−a_i)²)` for independent bounded variables, and the citation of W. Hoeffding, "Probability inequalities for sums of bounded random variables", *Journal of the American Statistical Association* 58(301): 13–30 (1963). The course's own proof is in lesson 058. Used in: the step-by-step part on the bounded evaluation rule and Problem 7. (The publisher's page for the 1963 paper refused automated access; see Unverified.)
4. Fisher–Yates shuffle, Wikipedia article, <https://en.wikipedia.org/wiki/Fisher%E2%80%93Yates_shuffle>. Accessed 2026-12-08. The modern version: "for i from n − 1 down to 1 do j ← random integer such that 0 ≤ j ≤ i; exchange a[j] and a[i]"; introduced by Durstenfeld (1964) and popularized by Knuth as "Algorithm P (Shuffling)". Used in: Task A of the splitting part.
5. Python Software Foundation, *The Python Standard Library*, version 3.13, "random". <https://docs.python.org/3.13/library/random.html>. Accessed 2026-12-08. "By reusing a seed value, the same sequence should be reproducible from run to run"; "Most of the random module's algorithms and seeding functions are subject to change across Python versions"; `shuffle`: "Shuffle the sequence x in place"; `randrange`: "Return a randomly selected element from range(start, stop, step)". Used in: ML01-13.
6. Python Software Foundation, version 3.13, "math". <https://docs.python.org/3.13/library/math.html>. Accessed 2026-12-08. `math.log` with one argument returns "the natural logarithm of x (to base e)"; `math.isfinite`: "Return True if x is neither an infinity nor a NaN"; the implementation note that CPython raises `ValueError` "for invalid operations like sqrt(-1.0) or log(0.0)". Used in: ML01-04, ML01-12, ML01-17, ML01-19.
7. Python Software Foundation, version 3.13, "fractions". <https://docs.python.org/3.13/library/fractions.html>. Accessed 2026-12-08. "The fractions module provides support for rational number arithmetic." Used in: every exact snippet.
8. Python Software Foundation, version 3.13, "json". <https://docs.python.org/3.13/library/json.html>. Accessed 2026-12-08. `allow_nan`: "If False, serialization of out-of-range float values (nan, inf, -inf) will result in a ValueError"; `sort_keys`: "dictionaries will be outputted sorted by key"; "For the most compact JSON, specify (',', ':') to eliminate whitespace". Used in: ML01-21.
9. Python Software Foundation, version 3.13, "hashlib". <https://docs.python.org/3.13/library/hashlib.html>. Accessed 2026-12-08. "use sha256() to create a SHA-256 hash object"; `hexdigest` returns the digest "as a string object of double length, containing only hexadecimal digits". Used in: ML01-21.
10. NumPy Developers, *NumPy v2.5 Manual*, "Random Generator". <https://numpy.org/doc/2.5/reference/random/generator.html>. Accessed 2026-12-08. `default_rng`: "Construct a new Generator with the default BitGenerator (PCG64)"; `integers`: "Return random integers from low (inclusive) to high (exclusive)"; `choice`, `permutation`, `uniform`; the example "Here we specify a seed so that we have reproducible results"; and "No Compatibility Guarantee … as better algorithms evolve the bit stream may change". Used in: ML01-03, ML01-13, ML01-15, ML01-18, ML01-22, ML01-23.

11. Python Software Foundation, *Python 3.13 Language Reference*, "Value comparisons", <https://docs.python.org/3.13/reference/expressions.html#value-comparisons>. Opened 2026-12-08: "Any ordered comparison of a number to a not-a-number value is false"; "`x != x` is true". Used in: the NaN explanation before ML01-19.
12. NumPy Developers, *NumPy v2.5 Manual*, `numpy.std`, <https://numpy.org/doc/2.5/reference/generated/numpy.std.html>. Opened 2026-12-08: "The divisor used in calculations is `N - ddof`"; "By default ddof is zero." Used in: the standard-error explanation after ML01-15.
13. NumPy Developers, *NumPy v2.5 Manual*, `numpy.linalg.lstsq`, <https://numpy.org/doc/2.5/reference/generated/numpy.linalg.lstsq.html>. Opened 2026-12-08 for the second review. Documents the four returned results and the coefficient array selected by `[0]`. Used in: the explanation after ML01-23.
14. Python Software Foundation, *Python 3.13 Language Reference*, "Assignment statements", <https://docs.python.org/3.13/reference/simple_stmts.html#assignment-statements>. Opened 2026-12-08 for the second review. Defines assignment to a list of names in item order. Used in: unpacking the coefficient array after ML01-23.

**Secondary sources to expand with**

- T. Hastie, R. Tibshirani and J. Friedman, *The Elements of Statistical Learning*, second edition (2009), book page <https://hastie.su.domains/ElemStatLearn/> with a free PDF. Accessed 2026-12-08 (the page was opened; the PDF is served through a file-hosting redirect that was not followed). The standard graduate text on statistical learning; use it after this course for model assessment and selection in depth.
- The *Introduction to Statistical Learning* book above (primary source 1), chapter 5, for cross-validation and the bootstrap with worked labs, the natural next step after a single validation split.
- [Math 4B](../../../../tutorial/00_math_foundations_4b_statistics_for_experiments.md) in this repository, for standard errors, coverage by simulation, paired comparisons and multiple testing, each in the same one-step-at-a-time style.

**Unverified**

- The 1963 Hoeffding paper itself was not opened: the publisher's page (doi 10.1080/01621459.1963.10500830) returned HTTP 403. Its bibliographic details are taken from the Wikipedia article above.
- That `random.Random(seed).shuffle` performs exactly the written-out Fisher–Yates loop with `randrange(i + 1)` is observed in ML01-13 on Python 3.13.5; the documentation does not promise it.
- That `max(0.0, nan)` returns 0.0 is observed in ML01-19; the Python documentation of `max` does not describe comparisons with NaN.
