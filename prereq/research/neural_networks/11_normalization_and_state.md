# Normalization: groups, derivatives and complete state

<!-- steps-layer: 2026-12-08 -->

This chapter has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each numbered section is followed by a "Step by step" part that slows it down: how to say each formula aloud, which questions to ask about it, the arithmetic by hand with one operation per step, the same thing in Python line by line (plain Python first, then NumPy, then PyTorch), and a picture. Run every snippet yourself and predict its output before you run it. One small table of numbers is used from start to finish: a batch of three examples with two features, `X = [[1, 4], [3, 2], [5, 9]]`. You will normalise it by hand down its columns (batch normalisation), then across its rows (layer normalisation), follow the state that batch normalisation stores, produce its three classic bugs for real, and then see why a Transformer block uses layer normalisation. Chapter [NN12](12_residual_connections_and_path_sums.md) gives the second idea that makes a Transformer block trainable, the residual connection.


> **NN11 normalization and state.** Read the declared groups, complete reverse rule and state conventions, then use the four designed desktop panels. The linked standalone Python core has bounded implementation evidence; the panels evaluate hand-sized JavaScript examples and perform no Python fitting, training or study.

[NN11 chapter](11_normalization_and_state.md) · [Code guide](normalization_mechanisms/README.md) · [Ten worked examples](normalization_mechanisms/HAND_EXAMPLES.md) · [24 exercises](normalization_mechanisms/EXERCISES.md) · [Full solutions](normalization_mechanisms/SOLUTIONS.md) · [Book contents](#contents)

[NN09 forward/reverse](09_trainable_deep_dense_networks.md) · [NN10 regularization](10_regularization_dropout_and_stopping.md) · Actual generic Python core (not included in public edition)

<details><summary>Historical source and evidence</summary>

<a data-original-source href="../staging/nn11_normalization_planning/TUTORIAL.md.txt">Exact historical source</a> · <a data-original-source href="../staging/nn11_normalization_ui/UI_HANDOFF.json">Historical staged UI handoff (preserved snapshot)</a>

</details>

Read the declared reduction groups, full reverse rule and complete state convention before using the panels. Designed hand values below are not NN09/Transformer observations. The source/scope note (not included in public edition) records the primary formulas and inspected code.

## Prerequisites

Use [variance and covariance](../../lessons/06_probability/055_variance_covariance_and_correlation.md), [multivariable derivatives/Jacobians](../../lessons/05_calculus/045_multivariable_derivatives_and_jacobians.md), [reverse mode](../../lessons/05_calculus/046_multivariable_chain_rule_and_reverse_mode.md), [logical array coordinates](../../lessons/07_scientific_python/061_array_storage_shapes_strides_and_indexing.md), [broadcasting/reductions](../../lessons/07_scientific_python/062_broadcasting_reductions_and_matrix_derivatives.md), [floating-point error](../../lessons/07_scientific_python/063_floating_point_rounding_and_error.md) and [numerical ownership/contracts](../../lessons/07_scientific_python/064_numpy_dtypes_ownership_and_numerical_contracts.md). We state real finite group sizes and positive epsilon before differentiating.

[NN08 signal propagation](08_initialization_and_signal_propagation.md) distinguishes second moments, centered variance and directional gains. [NN09](09_trainable_deep_dense_networks.md) teaches forward/reverse, parameter sharing and complete training state; [NN10](10_regularization_dropout_and_stopping.md) teaches regularization mechanisms. Read [NN07 evaluation boundaries](07_minibatches_and_held_out_evaluation.md) before interpreting training versus held-out normalization state.

<details><summary>Earlier prerequisite snapshots</summary>

The NN09 source snapshot (not included in public edition) and NN10 source snapshot (not included in public edition) are retained as dated history.

</details>

## Learning goals

Specify exactly which entries share a mean and variance. Derive a forward normalization, its full Jacobian and reverse rule, including both statistical paths. Derive learned gain/shift gradients from their coordinate reuse. Explain epsilon's units, why normalized variance is generally less than one, and why positive epsilon changes scale invariance. Distinguish a constant group from a singleton group. Show how batch dependence changes predictions/gradients, while fixed inference statistics define another map. Explain running-state ownership and why normalization does not imply whitening, useful information or successful training.

## Mental model

Normalization compares each entry with a declared group of entries. First subtract that group's mean; then divide by a scale computed from that group's centered squares plus epsilon. Learned affine parameters subsequently choose output scales and offsets. Changing a group changes the function. Differentiating through the comparison changes entries together; treating the statistics as constants differentiates a different map.

Two readers can use identical arithmetic while grouping the same table differently. Batch normalization groups cases for each feature. Layer normalization groups features within each case or token. The names do not specify every tensor layout, estimator, mask or running-state convention. Those choices must be written down.

## Speaking the language

An **axis** is one indexed dimension of a tensor. A **reduction** combines entries along specified axes. A **normalization group** is the nonempty set of entries sharing one computed mean/variance. **Centering** subtracts that mean. **Empirical group variance** here divides centered squared deviations by the group's entry count n; it is not automatically an unbiased estimator of an unknown probability-law variance. **Standard deviation** is the square root of variance. **Epsilon** is a positive added squared scale, not an optimizer epsilon or a number whose placement is arbitrary.

| Symbol | Meaning and domain |
| --- | --- |
| `x∈R^n` | One finite nonempty real group, n>=1 |
| `mu=mean(x)` | Scalar empirical group mean |
| `c=x−mu*1` | Centered vector; 1 is the length-n all-ones vector |
| `v=mean(c^2)` | Divisor-n empirical group variance |
| `epsilon>0`, `s=sqrt(v+epsilon)` | Stabilizing squared scale and positive denominator |
| `h=c/s` | Normalized group before learned affine parameters |
| `gamma`, `beta` | Learned gain and shift with declared shared coordinate layout |
| `y=gamma⊙h+beta` | Affine output, where ⊙ is entrywise multiplication |
| `g=dY`, `u=g⊙gamma` | Reverse adjoint at y, then at h |
| `J=∂h/∂x` | n-by-n normalized-group Jacobian, output rows/input columns |
| `delta x`, `J delta x` | Forward perturbation and Jacobian-vector product (JVP) |
| `J^T u` | Column reverse adjoint; conventional row VJP is `u^T J` |
| running mean/variance | Non-gradient state estimated from accepted training calls |

`dX`, `dGamma` and `dBeta` abbreviate entrywise partial derivatives of a scalar objective. They are reverse adjoints, not perturbations. Read `∂h_i/∂x_j` as “the derivative of normalized output coordinate i with respect to input coordinate j.” In a table X, sample i and feature j are different axes. Neither a subscript nor the word “mean” chooses an axis for you.

## 1. Derive the finite-group forward function

For n>=1 and finite real entries define

```text
mu = (1/n) sum_i x_i,
c_i = x_i-mu,
v = (1/n) sum_i c_i^2,
s = sqrt(v+epsilon),
h_i = c_i/s,
y_i = gamma_i h_i + beta_i.
```

Within the group, `sum_i c_i=0`, so mean(h)=0. Its divisor-n variance is

```text
mean(h^2) = v/(v+epsilon).
```

It is zero for v=0, strictly between zero and one for positive finite v and epsilon, and tends toward one when epsilon is negligible relative to v. “Normalization always produces variance one” is false under a fixed positive epsilon. Learned coordinate-dependent gamma/beta can change means and variances again; they are not decorative parameters.

**Hand example 1.** With x=`(1,3)`, mu=2, c=`(−1,1)`, v=1 and epsilon=3, denominator is two and h=`(−1/2,1/2)`. Its variance is 1/4, agreeing with `1/(1+3)`. Choose gamma=`(2,−1)`, beta=`(1,3)`; y=`(0,5/2)`, mean `5/4` and centered variance `25/16`. The normalized internal group has zero mean; the affine output need not.

Epsilon must carry the units of x squared, because it is added to v. If x is measured in meters, epsilon is in square meters and s in meters; h is dimensionless. Changing units by positive factor a requires converting epsilon by `a^2` to preserve this same dimensionless mathematical function. Keeping its numeric value fixed implements a changed relative stabilizer.

Gamma and beta then carry the chosen output units: a gain multiplies dimensionless h into output units, and a shift is added in those same units. These finite empirical moments require only finite entries and a nonempty group. Expectations over a probability law are different objects and additionally need the relevant finite moments; only section 8's estimator argument invokes an iid finite-variance law.

The [BN primary Algorithm 1](https://proceedings.mlr.press/v37/ioffe15.pdf#page=4) motivates this divisor-n/inside-root rule. The [LN primary equation 3](https://arxiv.org/pdf/1607.06450#page=2) motivates a different grouping. Positive epsilon here is an explicit local convention; source equations and implementation choices are not interchangeable.

### Step by step: the forward function of one group

This part slows down the six lines that define the function, the two facts `mean(h)=0` and `mean(h²)=v/(v+epsilon)`, Hand example 1, and the remark that epsilon carries squared units. The group used here is feature 0 of the three examples of this lesson's table: the numbers 1, 3 and 5. Section 2 handles the whole table.

First, three words that the rest of the chapter uses without stopping.

- A **batch** is the set of examples that a network processes together in one step. Here the batch has three examples. The **batch size** is written `B`, so `B=3`.
- A **feature** is one coordinate of an example. Each example here has two features, so the width is `D=2`. The table `X` has shape `(B, D) = (3, 2)`: one row per example, one column per feature.
- To **normalise** a group of numbers is to shift them so that their mean is 0 and then rescale them so that their spread is about 1. "About", because of epsilon; you will compute exactly how far from 1.

**Say it aloud.** Read each of the six lines in two ways.

- `mu = (1/n) sum_i x_i`. Symbols: "mu equals one over n times the sum, over i, of x sub i." Meaning: "mu is the mean of the group: add the n numbers, divide by n."
- `c_i = x_i − mu`. Symbols: "c sub i equals x sub i minus mu." Meaning: "c is the centred group: each number's signed distance from the mean."
- `v = (1/n) sum_i c_i^2`. Symbols: "v equals one over n times the sum of c sub i squared." Meaning: "v is the variance of the group: the mean of the squared distances from the mean." Say "divided by n". Do not say "the sample variance": in statistics that phrase usually means division by `n−1`, which is a different number (section 8).
- `s = sqrt(v + epsilon)`. Symbols: "s equals the square root of v plus epsilon." Meaning: "s is the scale we divide by: the standard deviation, made a little larger so that it can never be zero." Say "epsilon inside the root". `sqrt(v) + epsilon` is a different function (the Common mistake below).
- `h_i = c_i / s`. Symbols: "h sub i equals c sub i over s." Meaning: "h is the normalised group: distances from the mean, measured in units of s."
- `y_i = gamma_i h_i + beta_i`. Symbols: "y sub i equals gamma sub i times h sub i, plus beta sub i." Meaning: "the output: the normalised value, stretched by a learned gain and moved by a learned shift." Greek letters: `mu` is "mew", `gamma` is "gamma", `beta` is "bay-ta" (or "bee-ta"), `epsilon` is "ep-si-lon".
- `mean(h²) = v/(v+epsilon)`. "The mean of h squared equals v over v plus epsilon." Meaning: "the variance of h is v divided by v plus epsilon; it can range from zero to just below one."

**How to think about it.**

1. What kind of object is this? A function from a list of n real numbers to a list of n real numbers. It is not a function of one number: you cannot normalise the value 5 without saying which group it belongs to.
2. What are the inputs? The group `x`, and three settings: epsilon (fixed by the designer), and gamma and beta (learned by training, like weights).
3. What is fixed and what varies? Within one call, `mu`, `v` and `s` are single numbers shared by the whole group. They vary from group to group and from batch to batch. That sharing is why every output depends on every input of the group.
4. What are the units? If x is in metres, `mu` and `c` are in metres, `v` and epsilon are in square metres, `s` is in metres, and `h` has no unit (metres divided by metres). So `h` answers "how many s away from the group mean is this entry?".
5. What would break it? An empty group (no mean). A group of equal numbers with epsilon zero (division by zero). Section 6 treats both.
6. What is the smallest example? One number: `n=1`. Then `c=0`, `v=0`, `h=0`, and the output is `beta` whatever the input was. All information about the input is gone. Keep this case in mind; it is the "batch of one" bug of section 6.
7. What is it not saying? It does not say the output has variance exactly one. It does not say the output `y` has mean zero (gamma and beta move it). It does not say anything about other groups.

**By hand, every step.** The group is `x = (1, 3, 5)`, so `n=3`. Use `epsilon = 0.00001` (the default of PyTorch), `gamma = 2` and `beta = 1` for this feature.

1. Add the entries: `1+3=4`, then `4+5=9`. (Definition of the sum.)
2. Divide by n: `mu = 9/3 = 3`. (Definition of the mean.)
3. Subtract the mean from each entry: `c = (1−3, 3−3, 5−3) = (−2, 0, 2)`. (Definition of c.)
4. Check the centring: `−2+0+2 = 0`. The centred values always sum to zero; step 12 proves it.
5. Square each centred value: `((−2)², 0², 2²) = (4, 0, 4)`.
6. Add the squares: `4+0+4 = 8`.
7. Divide by n: `v = 8/3 ≈ 2.66666667`. Keep the fraction for later operations; decimals here are rounded displays. (Definition of the variance with divisor n.)
8. Add epsilon: `v + epsilon = 8/3 + 1/100000 = 800003/300000 ≈ 2.66667667`.
9. Take the square root: `s = sqrt(800003/300000) ≈ 1.63299622`. Without epsilon it would be `sqrt(8/3) ≈ 1.63299316`. Epsilon changed the sixth decimal place.
10. Divide each centred value by s: `h = (−2/s, 0, 2/s) ≈ (−1.22474258, 0, 1.22474258)`.
11. Scale and shift: `y = (1−4/s, 1, 1+4/s) ≈ (−1.44948515, 1, 3.44948515)`.

Now the two facts, proved for any group, with each step named.

12. Claim: `sum_i c_i = 0`. Proof: `sum_i c_i = sum_i (x_i − mu)` (definition of c) `= sum_i x_i − n·mu` (a sum of n copies of mu is n·mu) `= sum_i x_i − sum_i x_i` (definition of mu, multiplied by n) `= 0`.
13. Claim: `mean(h) = 0`. Proof: `mean(h) = (1/n) sum_i c_i/s` (definition of h) `= (1/(n s)) sum_i c_i` (s is the same for every i, so it comes out of the sum; s is not zero because epsilon is positive) `= 0` (step 12).
14. Claim: `mean(h²) = v/(v+epsilon)`. Proof: `mean(h²) = (1/n) sum_i c_i²/s²` (definition of h, squared) `= (1/s²)·(1/n) sum_i c_i²` (s² comes out of the sum) `= v/s²` (definition of v) `= v/(v+epsilon)` (definition of s, squared). The hypothesis `epsilon>0` is used once: it makes `s²` nonzero even when `v=0`.
15. Check the claims with the numbers: `mean(h) = (−1.22474258+0+1.22474258)/3 = 0`. Each nonzero square is `4/(8/3+1/100000) = 1200000/800003 ≈ 1.499994375021`. Thus `mean(h²) = (2/3)·1200000/800003 = 800000/800003 ≈ 0.99999625`. It is below 1. The ratio `v/epsilon` is about 266,667.

Hand example 1 of the chapter, with every step: `x = (1, 3)`, `epsilon = 3`, `gamma = (2, −1)`, `beta = (1, 3)`.

1. `mu = (1+3)/2 = 2`.
2. `c = (1−2, 3−2) = (−1, 1)`.
3. `v = ((−1)²+1²)/2 = 2/2 = 1`.
4. `v + epsilon = 1+3 = 4`, and `s = sqrt(4) = 2`. The large epsilon was chosen so that the root is a whole number.
5. `h = (−1/2, 1/2)`.
6. `mean(h²) = (1/4+1/4)/2 = 1/4`, and `v/(v+epsilon) = 1/4`. They agree, as step 14 says.
7. `y = (2·(−1/2)+1, (−1)·(1/2)+3) = (0, 5/2)`.
8. Mean of y: `(0+5/2)/2 = 5/4`. Not zero.
9. Centred y: `(0−5/4, 5/2−5/4) = (−5/4, 5/4)`. Variance of y: `((25/16)+(25/16))/2 = 25/16`. Not 1/4 and not 1.

The units remark, with numbers. Suppose the two inputs are measured in a unit half as large, so every number doubles: `x′ = (2, 6)`.

1. `mu′ = 4`, `c′ = (−2, 2)`, `v′ = (4+4)/2 = 4`. The variance was multiplied by `2² = 4`, because it is built from squares.
2. Keep `epsilon = 3`: `s′ = sqrt(4+3) = sqrt(7)`, so `h′ = (−2/sqrt(7), 2/sqrt(7)) ≈ (−0.756, 0.756)`. This is not `(−1/2, 1/2)`. The same physical quantities gave a different output.
3. Convert epsilon the way a squared unit converts, `epsilon′ = 2²·3 = 12`: `s′ = sqrt(4+12) = 4`, so `h′ = (−2/4, 2/4) = (−1/2, 1/2)`. The original output returns.
4. The rule: if the inputs are multiplied by a, the same function needs epsilon multiplied by `a²`.

**In Python, line by line.** Plain Python with exact fractions for the mean and variance, so that you can see `8/3` and not only `2.6666…`. The square root is not a fraction, so from that line on the numbers are floats.

<!-- run:NN11-01 -->
```python
from fractions import Fraction
import math

x = [Fraction(1), Fraction(3), Fraction(5)]      # one group: feature 0 of the three examples
eps = Fraction(1, 100000)                        # 0.00001, the default of PyTorch
gamma, beta = Fraction(2), Fraction(1)           # gain and shift of feature 0
n = len(x)

total = Fraction(0)
for value in x:
    total = total + value
mu = total / n
print("n =", n, "  sum =", total, "  mu = sum / n =", mu)

c = [value - mu for value in x]
print("c = x - mu      =", [str(ci) for ci in c], "  sum of c =", sum(c))

squares = [ci * ci for ci in c]
v = sum(squares) / n
print("c squared       =", [str(q) for q in squares], "  v = mean of c squared =", v, "=", float(v))

inside = v + eps
s = math.sqrt(inside)
print("v + eps         =", inside, "=", float(inside))
print("s = sqrt(v+eps) =", f"{s:.8f}", "   (without eps:", f"{math.sqrt(v):.8f})")

h = [float(ci) / s for ci in c]
print("h = c / s       =", [f"{hi:+.8f}" for hi in h])

y = [float(gamma) * hi + float(beta) for hi in h]
print("y = 2 h + 1     =", [f"{yi:+.8f}" for yi in y])

mean_h = sum(h) / n
mean_h2 = sum(hi * hi for hi in h) / n
print("check 1: mean of h         =", f"{mean_h:.1e}")
print("check 2: mean of h squared =", f"{mean_h2:.8f}", "  v / (v + eps) =", f"{float(v / inside):.8f}")
```

<!-- out:NN11-01 -->
```text
n = 3   sum = 9   mu = sum / n = 3
c = x - mu      = ['-2', '0', '2']   sum of c = 0
c squared       = ['4', '0', '4']   v = mean of c squared = 8/3 = 2.6666666666666665
v + eps         = 800003/300000 = 2.6666766666666666
s = sqrt(v+eps) = 1.63299622    (without eps: 1.63299316)
h = c / s       = ['-1.22474258', '+0.00000000', '+1.22474258']
y = 2 h + 1     = ['-1.44948515', '+1.00000000', '+3.44948515']
check 1: mean of h         = 0.0e+00
check 2: mean of h squared = 0.99999625   v / (v + eps) = 0.99999625
```

- `from fractions import Fraction` gives exact rational arithmetic (lesson 004). `import math` gives `math.sqrt`.
- `x = [Fraction(1), Fraction(3), Fraction(5)]`: a list of three exact numbers. Say: "x is the list one, three, five."
- `eps = Fraction(1, 100000)`: exactly one hundred-thousandth. `gamma, beta = Fraction(2), Fraction(1)` assigns two names at once.
- The `for` loop adds the entries one at a time into `total`. After it, `total` is 9. `mu = total / n` is `Fraction(3, 1)`, printed as `3`.
- `c = [value - mu for value in x]` is a list comprehension: "c is the list of value minus mu, for each value in x." It holds `−2, 0, 2`. `sum(c)` prints `0`: step 4.
- `squares = [ci * ci for ci in c]` holds `4, 0, 4`. `v = sum(squares) / n` is the exact fraction `8/3`. `float(v)` shows its decimal form.
- `inside = v + eps` is exact: `800003/300000`. `s = math.sqrt(inside)` converts to a float and takes the root: `1.63299622`. The line also prints the root without epsilon, `1.63299316`, so that you see which digit epsilon moved.
- `h = [float(ci) / s for ci in c]`: "h is c sub i over s, for each c sub i." `y` applies gain 2 and shift 1.
- The last three lines are the checks of steps 13 to 15. `mean_h` prints `0.0e+00`. `mean_h2` prints `0.99999625`, equal to `v/(v+eps)`.

The second snippet repeats Hand example 1 and the change of units with exact fractions only. It can stay exact because `v+epsilon` was chosen to be a perfect square; the `assert` lines check that the root typed by hand is correct.

<!-- run:NN11-02 -->
```python
from fractions import Fraction as Fr


def group_stats(x):
    """Return the mean, the centred values and the divisor-n variance of one group, exactly."""
    n = len(x)
    mu = sum(x) / n
    c = [xi - mu for xi in x]
    v = sum(ci * ci for ci in c) / n
    return mu, c, v


def mean(values):
    return sum(values) / len(values)


x = [Fr(1), Fr(3)]
eps = Fr(3)
mu, c, v = group_stats(x)
s = Fr(2)                                  # sqrt(v + eps) = sqrt(1 + 3) = 2, an exact root
assert s * s == v + eps
h = [ci / s for ci in c]
print("mu =", mu, " c =", [str(t) for t in c], " v =", v, " v + eps =", v + eps, " s =", s)
print("h =", [str(t) for t in h], " mean(h) =", mean(h), " mean(h^2) =", mean([t * t for t in h]),
      " v/(v+eps) =", v / (v + eps))

gamma, beta = [Fr(2), Fr(-1)], [Fr(1), Fr(3)]
y = [gamma[i] * h[i] + beta[i] for i in range(2)]
my = mean(y)
vy = mean([(t - my) ** 2 for t in y])
print("y =", [str(t) for t in y], " mean(y) =", my, " centred variance of y =", vy)

# Change of units: every input is doubled (say, half-metres instead of metres).
x2 = [2 * t for t in x]
mu2, c2, v2 = group_stats(x2)
print("doubled input: v =", v2, "  v + 3 =", v2 + 3, "(not a perfect square)", "  v + 12 =", v2 + 12)
s2 = Fr(4)                                 # sqrt(4 + 12) = 4
assert s2 * s2 == v2 + 4 * eps
print("with eps converted to 4 * 3 = 12: h =", [str(ci / s2) for ci in c2], "(the same h)")
print("with eps kept at 3: h squared =", [str(ci * ci / (v2 + 3)) for ci in c2], "so h = -2/sqrt(7), +2/sqrt(7)")
```

<!-- out:NN11-02 -->
```text
mu = 2  c = ['-1', '1']  v = 1  v + eps = 4  s = 2
h = ['-1/2', '1/2']  mean(h) = 0  mean(h^2) = 1/4  v/(v+eps) = 1/4
y = ['0', '5/2']  mean(y) = 5/4  centred variance of y = 25/16
doubled input: v = 4   v + 3 = 7 (not a perfect square)   v + 12 = 16
with eps converted to 4 * 3 = 12: h = ['-1/2', '1/2'] (the same h)
with eps kept at 3: h squared = ['4/7', '4/7'] so h = -2/sqrt(7), +2/sqrt(7)
```

- `def group_stats(x)` returns three things as a tuple: the mean, the centred list and the variance. `mu, c, v = group_stats(x)` unpacks them.
- `s = Fr(2)` is typed by hand, and `assert s * s == v + eps` proves that 2 is the exact square root of `v+eps = 4`. If an edit makes `v + eps` differ from 4, the assertion fails. A shift from `(1, 3)` to `(2, 4)` keeps variance 1, so it still passes. It checks the root, not whether x was edited.
- `y = [gamma[i] * h[i] + beta[i] for i in range(2)]` applies a different gain and shift to each coordinate: `0` and `5/2`.
- `my = mean(y)` is `5/4`; `vy` is `25/16`. These are steps 8 and 9.
- The last block doubles the inputs. `v2` is 4. With epsilon kept at 3, `v2 + 3 = 7` has no whole-number root, and the squared outputs are `4/7`. With epsilon converted to 12, the root is 4 and `h` is again `−1/2, 1/2`.

**Picture.**

![A curve of the mean of h squared against the ratio of the group variance to epsilon, on a logarithmic horizontal axis. The curve rises from 0 at small ratios through 1/2 at ratio 1 and flattens slightly under a dashed line at 1. Three marked points: hand example 1 at ratio 1/3 with value 1/4, hand example 5 at ratio 2 with value 2/3, and this lesson's batch at ratio 266667 with value 0.99999625.](../../figures/NN11_epsilon_variance.png)

Look first at the dashed line at height 1: that is the "variance one" that people quote. The solid curve is the true value `v/(v+epsilon)`. The horizontal axis is `v/epsilon`, the group's variance measured in units of epsilon, on a logarithmic scale (each tick is ten times the previous one). The three dots are three groups from this chapter. Conclude: the output variance is close to 1 only on the right, where the variance is thousands of times larger than epsilon. A group whose variance is comparable to epsilon (the middle) is squashed, and a group with variance far below epsilon (the left) is sent almost to zero.

**Common mistake.** Putting epsilon outside the square root: `c/(sqrt(v)+epsilon)`. For ordinary groups the two give almost the same numbers, so the mistake survives testing. They separate when the variance is small.

<!-- run:NN11-03 -->
```python
import math

eps = 1e-5
print("     v        correct c/sqrt(v+eps)   wrong c/(sqrt(v)+eps)   mean(h^2) correct   mean(h^2) wrong")
for d in (2.0, 0.01, 0.001, 0.0):
    x = [3.0 - d, 3.0, 3.0 + d]
    n = len(x)
    mu = sum(x) / n
    c = [xi - mu for xi in x]
    v = sum(ci * ci for ci in c) / n
    right = [ci / math.sqrt(v + eps) for ci in c]
    wrong = [ci / (math.sqrt(v) + eps) for ci in c]
    m_right = sum(t * t for t in right) / n
    m_wrong = sum(t * t for t in wrong) / n
    print(f"{v:10.3e}   {right[2]:+.8f}             {wrong[2]:+.8f}            {m_right:.6f}            {m_wrong:.6f}")
```

<!-- out:NN11-03 -->
```text
     v        correct c/sqrt(v+eps)   wrong c/(sqrt(v)+eps)   mean(h^2) correct   mean(h^2) wrong
 2.667e+00   +1.22474258             +1.22473737            0.999996            0.999988
 6.667e-05   +1.14208048             +1.22324671            0.869565            0.997555
 6.667e-07   +0.30618622             +1.20992636            0.062500            0.975948
 0.000e+00   +0.00000000             +0.00000000            0.000000            0.000000
```

Read the rows from top to bottom: the same three numbers `3−d, 3, 3+d` with a smaller and smaller spread d. In the first row the two formulas agree to four decimal places. In the third row (variance `6.7e-07`, below epsilon) the correct formula gives `+0.306` with `mean(h²) = 0.0625`: the group is mostly suppressed, as the curve above says it must be. The wrong formula gives `+1.210` with `mean(h²) ≈ 0.976`: it stretches a group that is constant up to tiny differences back to nearly full size. The largest factor by which the correct formula can multiply a centred value is `1/sqrt(epsilon) ≈ 316`; for the wrong formula it is `1/epsilon = 100,000`. How to notice: compute `mean(h²)` and compare it with `v/(v+epsilon)`; the last two columns disagree. The repair: epsilon is added to the variance, under the root, as in Algorithm 1 of the batch normalisation paper ("normalize": `(x_i − μ_B)/sqrt(σ_B² + ε)`) and in the PyTorch formula. A second, related mistake is to say "normalisation makes the variance one" as a fact; the first row shows 0.999996, the third row 0.0625.

**Why a researcher cares.** These six lines are, character for character, the layer normalisation inside every Transformer block: [The Transformer, line by line 4, section 4.8](../../../tutorial/00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md) derives the same three formulas for line 136 of `code/transformer.py`, `self.norm = nn.LayerNorm(d_model)`, and says the two details to state when you explain it: the variance divides by D, and epsilon is inside the root. The same file's function `layer_norm_by_hand` (`code/transformer_lbl/part4.py`, line 105) is the plain-Python version of the first snippet above. When this is misunderstood in research, the usual damage is a re-implementation that differs from the reference in the fifth decimal (epsilon outside the root, or divisor `n−1`), which makes a ported checkpoint give slightly different outputs, and a week is lost finding out why.

## 2. Specify groups and parameter sharing by coordinates

For dense X of shape `(B,D)`, **training batch normalization** computes one group of B entries for each feature j:

```text
mu_j = (1/B) sum_i X_ij,
v_j = (1/B) sum_i (X_ij-mu_j)^2.
```

Reduction axis is 0. Means/variances retained as shape `(1,D)` broadcast along B. Gamma/beta have shape `(D,)` and are shared by all rows. The group size is B, even when a final batch is short. It is not a planned maximum batch size or the number of features.

For **layer normalization** on shape `(B,D)`, group each row's D entries: mu_i and v_i reduce axis 1, retained shape `(B,1)`. Gamma/beta still have shape `(D,)`, shared across rows while possibly varying within each normalized group. On Transformer shape `(B,T,D)`, reduce last axis D separately for every `(b,t)`; moments have shape `(B,T,1)` and affine parameters remain `(D,)`.

No mask participates in the first scope's reductions. A token may be masked from a later loss, but LN still normalizes all D features at its position. Do not pool token/batch axes because an array happened to be reshaped. A separate masked BN variant would need its own count, zero-group policy and state convention. Convolutional batch/spatial pooling and other normalized axis sets are future topics, not inferred from these dense equations.

**Hand example 2.** Let X=`[[1,3],[5,7]]` and use epsilon zero only for this nonconstant analytic comparison. Column groups have means `(3,5)`, variances `(4,4)` and BN normalized output `[[-1,-1],[1,1]]`. Row groups have means `(2,6)`, variances `(1,1)` and LN output `[[-1,1],[-1,1]]`. A global four-entry group instead has mean four, variance five and output `[[-3,-1],[1,3]]/sqrt(5)`. These are three functions, not equivalent broadcasting choices.

<!-- Proposed mechanism placement: reduction groups and affine reuse, after section 2. No helper or UI exists. -->

### Step by step: which entries share a mean, batch normalisation and layer normalisation on one table

This part slows down the two grouping rules, the shapes of the statistics and of gamma and beta, and Hand example 2. It computes batch normalisation of the whole table `X = [[1, 4], [3, 2], [5, 9]]` by hand, then layer normalisation of the same table by hand, then both in NumPy, then both in PyTorch, digit for digit.

**Say it aloud.**

- `mu_j = (1/B) sum_i X_ij`. Symbols: "mu sub j equals one over B times the sum, over i, of X sub i j." Meaning: "for feature j, average down the batch: one mean per column." The index that is summed away (i, the example) disappears; the index that stays (j, the feature) labels the result.
- `v_j = (1/B) sum_i (X_ij − mu_j)^2`. "v sub j equals one over B times the sum over i of X i j minus mu j, squared": one variance per column.
- For layer normalisation, `mu_i = (1/D) sum_j X_ij`: "for example i, average across its features: one mean per row."
- "Reduce axis 0" means "apply the operation along the first axis, the one that counts examples, and remove that axis". For a `(3, 2)` table it leaves 2 numbers. "Reduce axis 1" leaves 3 numbers.
- Batch normalisation is abbreviated BN and layer normalisation LN. Say "batch norm" and "layer norm". Do not say "BN normalises the batch" without saying per feature, and do not say "LN normalises the layer" without saying per example: the names do not tell you the axis.
- `(B, T, D)`: "B by T by D", batch size by sequence length by model width. In a Transformer every position of every sentence holds one vector of D numbers.

**How to think about it.**

1. What is the question? Before any arithmetic: "which entries share one mean and one variance?" Draw the table and circle the groups.
2. For BN on `(B, D)`: one group per column. There are D groups, each with B entries. An entry is compared with the same feature of the other examples.
3. For LN on `(B, D)`: one group per row. There are B groups, each with D entries. An entry is compared with the other features of its own example.
4. What is fixed and what varies? The arithmetic inside a group is the six lines of section 1 in both cases. Only the grouping differs.
5. Where do gamma and beta live? In both cases they have shape `(D,)`: one gain and one shift per feature. For BN, gamma is constant inside a group (a group is one feature). For LN, gamma varies inside a group (a group contains all features). Same shape, different relation to the groups.
6. What would break it? BN with `B=1`: each group has one entry. LN with `D=1`: the same. A group of one always outputs beta (section 6).
7. What is it not saying? Neither rule mixes columns with rows. A third rule, one group for the whole table, is a different function again (Hand example 2).

**Picture.**

![Two copies of the table with rows example 0, 1, 2 and columns feature 0, 1 holding the numbers 1 4, 3 2, 5 9. Left, batch normalisation: the two columns are outlined and hatched as two groups, with mean 3 and variance 8/3 under the first column and mean 5 and variance 26/3 under the second. Right, layer normalisation: the three rows are outlined and hatched as three groups, with mean 2.5 and variance 9/4, mean 2.5 and variance 1/4, and mean 7 and variance 4 written beside them.](../../figures/NN11_groups_grid.png)

**Moving picture.** [Which entries share a mean?](../../viz/pages/NN11_which_entries_share_a_mean.html) It uses X = [[1, 4], [3, 2], [5, 9]] to compare column groups with row groups and follows centring, division by √(v + 0.00001), gain and shift. It then changes another example and replays the two running-state updates with momentum 0.1 before evaluation. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, a grouping choice, sliders for the changed entry and accepted-update count, and an evaluation switch, 2 questions to answer before you look, and a Python program that prints the same numbers. Compute the first column’s mean 3 and variance 8/3, then the first running mean 0.3, by hand first.

Look at the thick outlines first. Cells inside one outline, with the same hatching, are averaged together. On the left the outlines are the two columns: the 1 of example 0 is averaged with the 3 and the 5 of the other examples. On the right the outlines are the three rows: the 1 of example 0 is averaged only with the 4 beside it. The numbers under and beside the outlines are the mean and the variance of each group, computed below. Conclude: the same table and the same six lines give two different functions, and only the left one makes an example's output depend on other examples.

**By hand, every step.** Batch normalisation of the whole table, with `epsilon = 0.00001`, `gamma = (2, 0.5)`, `beta = (1, −1)`.

Feature 0 (first column: 1, 3, 5) was done in section 1: `mu_0 = 3`, `v_0 = 8/3`, `s_0 ≈ 1.63299622`, `h ≈ (−1.22474258, 0, 1.22474258)`, `y ≈ (−1.44948515, 1, 3.44948515)`.

Feature 1 (second column: 4, 2, 9):

1. Sum: `4+2+9 = 15`.
2. Mean: `mu_1 = 15/3 = 5`.
3. Centre: `c = (4−5, 2−5, 9−5) = (−1, −3, 4)`. Check: `−1−3+4 = 0`.
4. Square: `(1, 9, 16)`.
5. Sum of squares: `1+9+16 = 26`.
6. Variance: `v_1 = 26/3 ≈ 8.66666667`.
7. Add epsilon: `26/3+1/100000 ≈ 8.66667667`.
8. Root: `s_1 = sqrt(26/3+1/100000) ≈ 2.94392199`.
9. Divide: `h = (−1,−3,4)/s_1 ≈ (−0.33968291, −1.01904874, 1.35873166)`.
10. Scale by `gamma_1 = 0.5`: `gamma_1 h ≈ (−0.16984146, −0.50952437, 0.67936583)`.
11. Shift by `beta_1 = −1`: `y ≈ (−1.16984146, −1.50952437, −0.32063417)`. Carry the unrounded s through these steps; displayed decimals keep eight places.

Put the two columns side by side, rounding to eight decimal places:

```text
H_BN ≈ [[-1.22474258, -0.33968291],        Y_BN ≈ [[-1.44948515, -1.16984146],
        [ 0.        , -1.01904874],                [ 1.        , -1.50952437],
        [ 1.22474258,  1.35873166]]                [ 3.44948515, -0.32063417]]
```

Check by a different route: each column of `H_BN` sums to zero (`−1.22474258+0+1.22474258 = 0`; `−0.33968291−1.01904874+1.35873166 = 0.00000001`, the last digit is rounding).

Layer normalisation of the same table, same epsilon, same gamma and beta. Now each row is a group of `n = D = 2` numbers.

Example 0 (row 1, 4):

1. Mean: `(1+4)/2 = 2.5`.
2. Centre: `(1−2.5, 4−2.5) = (−1.5, 1.5)`.
3. Variance: `(2.25+2.25)/2 = 2.25`.
4. Root with epsilon: `s = sqrt(2.25001) ≈ 1.50000333`.
5. Divide: `h = (−1.5,1.5)/s ≈ (−0.99999778, 0.99999778)`.
6. Gain and shift: `y = (1−3/s, 0.75/s−1) ≈ (−0.99999556, −0.50000111)`.

Example 1 (row 3, 2): mean `2.5`; centred `(0.5, −0.5)`; variance `0.25`; root `sqrt(0.25001) ≈ 0.50001`; `h ≈ (0.99998, −0.99998)`; `y ≈ (2.99996, −1.49999)`, rounded to five places after the unrounded calculation.

Example 2 (row 5, 9): mean `7`; centred `(−2, 2)`; variance `4`; root `sqrt(4.00001) ≈ 2.00000250`; `h ≈ (−0.99999875, 0.99999875)`; `y ≈ (−0.99999750, −0.50000062)`, rounded to eight places.

```text
H_LN ≈ [[-0.99999778,  0.99999778],        Y_LN ≈ [[-0.99999556, -0.50000111],
        [ 0.99998   , -0.99998   ],                [ 2.99996   , -1.49999   ],
        [-0.99999875,  0.99999875]]                [-0.9999975 , -0.50000062]]
```

Stop and look at `H_LN`. Each row is close to `(−1, 1)` or `(1, −1)` because its variance is large compared with epsilon. For two entries `a, b`, put `t = (b−a)/2`. The centred values are `(−t, t)`, the variance is `t²`, and the core output is `h = (−t, t)/sqrt(t²+epsilon)`. Only when `epsilon=0` and `t≠0` does this reduce exactly to the sign pattern: then the magnitude of the difference is lost. With fixed positive epsilon the magnitude still changes the output. For `epsilon=1`, `(0, 2)` gives `h = (−1, 1)/sqrt(2)`, while `(0, 4)` gives `h = (−2, 2)/sqrt(5)`. Section 5 proves that the positive-epsilon core has rank `D−1`, not `D−2`. A large variance makes its scale signal weak; that is different from erasing it exactly.

Hand example 2 of the chapter, every step. `X = [[1, 3], [5, 7]]`, epsilon zero (allowed here because no group is constant).

1. Columns (BN). Column 0 is `(1, 5)`: mean 3, centred `(−2, 2)`, variance `(4+4)/2 = 4`, root 2, normalised `(−1, 1)`. Column 1 is `(3, 7)`: mean 5, centred `(−2, 2)`, variance 4, root 2, normalised `(−1, 1)`. So `H = [[−1, −1], [1, 1]]`.
2. Rows (LN). Row 0 is `(1, 3)`: mean 2, centred `(−1, 1)`, variance 1, root 1, normalised `(−1, 1)`. Row 1 is `(5, 7)`: mean 6, centred `(−1, 1)`, normalised `(−1, 1)`. So `H = [[−1, 1], [−1, 1]]`.
3. One group of four. Sum `1+3+5+7 = 16`, mean 4, centred `(−3, −1, 1, 3)`, squares `(9, 1, 1, 9)`, sum 20, variance `20/4 = 5`, root `sqrt(5) ≈ 2.236068`. So `H = [[−3, −1], [1, 3]]/sqrt(5) ≈ [[−1.341641, −0.447214], [0.447214, 1.341641]]`, rounded to six places.
4. Three different tables from one input. The top-left entry alone is `−1`, `−1` and `−1.341641`; the top-right entry is `−1`, `+1` and `−0.447214`.

**In Python, line by line.** NumPy first. The only new idea is the pair `axis=...` and `keepdims=True`.

<!-- run:NN11-04 -->
```python
import numpy as np

np.set_printoptions(precision=8, suppress=True)
X = np.array([[1.0, 4.0],
              [3.0, 2.0],
              [5.0, 9.0]])                 # shape (B, D) = (3, 2): 3 examples, 2 features
eps = 1e-5
gamma = np.array([2.0, 0.5])
beta = np.array([1.0, -1.0])
print("X.shape =", X.shape)

# Batch normalisation: one group per feature (per column). Reduce axis 0.
mu_b = X.mean(axis=0, keepdims=True)
v_b = ((X - mu_b) ** 2).mean(axis=0, keepdims=True)
s_b = np.sqrt(v_b + eps)
H_b = (X - mu_b) / s_b
Y_b = gamma * H_b + beta
print("BN  mu", mu_b, "shape", mu_b.shape)
print("BN  v ", v_b)
print("BN  s ", s_b)
print("BN  H\n", H_b)
print("BN  Y\n", Y_b)
print("BN  column means of H", H_b.mean(axis=0) + 0.0, " column mean squares", (H_b ** 2).mean(axis=0))

# Layer normalisation: one group per example (per row). Reduce axis 1 (the last axis).
mu_l = X.mean(axis=-1, keepdims=True)
v_l = ((X - mu_l) ** 2).mean(axis=-1, keepdims=True)
s_l = np.sqrt(v_l + eps)
H_l = (X - mu_l) / s_l
Y_l = gamma * H_l + beta
print("LN  mu", mu_l.ravel(), "shape", mu_l.shape)
print("LN  v ", v_l.ravel())
print("LN  s ", s_l.ravel())
print("LN  H\n", H_l)
print("LN  Y\n", Y_l)
```

<!-- out:NN11-04 -->
```text
X.shape = (3, 2)
BN  mu [[3. 5.]] shape (1, 2)
BN  v  [[2.66666667 8.66666667]]
BN  s  [[1.63299622 2.94392199]]
BN  H
 [[-1.22474258 -0.33968291]
 [ 0.         -1.01904874]
 [ 1.22474258  1.35873166]]
BN  Y
 [[-1.44948515 -1.16984146]
 [ 1.         -1.50952437]
 [ 3.44948515 -0.32063417]]
BN  column means of H [0. 0.]  column mean squares [0.99999625 0.99999885]
LN  mu [2.5 2.5 7. ] shape (3, 1)
LN  v  [2.25 0.25 4.  ]
LN  s  [1.50000333 0.50001    2.0000025 ]
LN  H
 [[-0.99999778  0.99999778]
 [ 0.99998    -0.99998   ]
 [-0.99999875  0.99999875]]
LN  Y
 [[-0.99999556 -0.50000111]
 [ 2.99996    -1.49999   ]
 [-0.9999975  -0.50000062]]
```

- `X = np.array([[1.0, 4.0], [3.0, 2.0], [5.0, 9.0]])` is a NumPy array of shape `(3, 2)`. `X.shape` prints `(3, 2)`: "three by two".
- `mu_b = X.mean(axis=0, keepdims=True)`: "mu b is the mean of X along axis zero, keeping the dimension." `axis=0` averages down the rows, so one number per column remains. `keepdims=True` keeps the reduced axis with length 1, so the shape is `(1, 2)` and not `(2,)`. The output shows `[[3. 5.]]` with two brackets: a table with one row.
- `v_b = ((X - mu_b) ** 2).mean(axis=0, keepdims=True)`: `X - mu_b` subtracts the `(1, 2)` row of means from each of the three rows of X. NumPy stretches the single row to three rows; this is **broadcasting** (lesson 062). Then square, then average down the batch. It prints `[[2.66666667 8.66666667]]`, the `8/3` and `26/3` of the hand calculation.
- `s_b = np.sqrt(v_b + eps)` prints `[[1.63299622 2.94392199]]`. `H_b = (X - mu_b) / s_b` and `Y_b = gamma * H_b + beta` broadcast in the same way; `gamma` has shape `(2,)`, which NumPy treats as one row.
- The printed `BN H` and `BN Y` are the hand tables. The line after them is the check: column means 0, column mean squares `0.99999625` and `0.99999885`.
- For layer normalisation only the axis changes: `axis=-1` means "the last axis", here axis 1. `mu_l` has shape `(3, 1)`: a table with one column, which broadcasts across the two columns of X. `.ravel()` flattens it for printing: `[2.5 2.5 7. ]`.
- `LN H` and `LN Y` are the hand tables, including the `±1` pattern.

Now PyTorch. Two modules, `torch.nn.BatchNorm1d` and `torch.nn.LayerNorm`, given the same gamma and beta.

<!-- run:NN11-05 -->
```python
import numpy as np
import torch

np.set_printoptions(precision=8, suppress=True)
X = np.array([[1.0, 4.0], [3.0, 2.0], [5.0, 9.0]])
eps = 1e-5
gamma = np.array([2.0, 0.5])
beta = np.array([1.0, -1.0])
Xt = torch.tensor(X, dtype=torch.float64)

bn = torch.nn.BatchNorm1d(num_features=2, eps=eps, dtype=torch.float64)
ln = torch.nn.LayerNorm(normalized_shape=2, eps=eps, dtype=torch.float64)
with torch.no_grad():
    for layer in (bn, ln):
        layer.weight.copy_(torch.tensor(gamma))
        layer.bias.copy_(torch.tensor(beta))
print("bn.training =", bn.training, "  ln.training =", ln.training)

Y_bn_torch = bn(Xt).detach().numpy()
Y_ln_torch = ln(Xt).detach().numpy()

mu = X.mean(axis=0)
Y_bn_numpy = gamma * (X - mu) / np.sqrt(X.var(axis=0, ddof=0) + eps) + beta
Y_bn_ddof1 = gamma * (X - mu) / np.sqrt(X.var(axis=0, ddof=1) + eps) + beta
mu_r = X.mean(axis=1, keepdims=True)
Y_ln_numpy = gamma * (X - mu_r) / np.sqrt(X.var(axis=1, ddof=0, keepdims=True) + eps) + beta

print("torch BatchNorm1d (train mode)\n", Y_bn_torch)
print("NumPy, divide by B (ddof=0)\n", Y_bn_numpy)
print("largest difference below 1e-12:", bool(np.abs(Y_bn_torch - Y_bn_numpy).max() < 1e-12))
print("NumPy, divide by B-1 (ddof=1): largest difference from torch:", f"{np.abs(Y_bn_torch - Y_bn_ddof1).max():.4f}")
print("torch LayerNorm\n", Y_ln_torch)
print("NumPy rows, divide by D (ddof=0): largest difference below 1e-12:", bool(np.abs(Y_ln_torch - Y_ln_numpy).max() < 1e-12))
print("variance of feature 0: ddof=0 ->", f"{X[:, 0].var(ddof=0):.8f}", "  ddof=1 ->", f"{X[:, 0].var(ddof=1):.8f}")
print("stored running_var after this one call:", bn.running_var.numpy(), "= 0.9 * 1 + 0.1 * [4, 13]")
```

<!-- out:NN11-05 -->
```text
bn.training = True   ln.training = True
torch BatchNorm1d (train mode)
 [[-1.44948515 -1.16984146]
 [ 1.         -1.50952437]
 [ 3.44948515 -0.32063417]]
NumPy, divide by B (ddof=0)
 [[-1.44948515 -1.16984146]
 [ 1.         -1.50952437]
 [ 3.44948515 -0.32063417]]
largest difference below 1e-12: True
NumPy, divide by B-1 (ddof=1): largest difference from torch: 0.4495
torch LayerNorm
 [[-0.99999556 -0.50000111]
 [ 2.99996    -1.49999   ]
 [-0.9999975  -0.50000062]]
NumPy rows, divide by D (ddof=0): largest difference below 1e-12: True
variance of feature 0: ddof=0 -> 2.66666667   ddof=1 -> 4.00000000
stored running_var after this one call: [1.3 2.2] = 0.9 * 1 + 0.1 * [4, 13]
```

- `torch.tensor(X, dtype=torch.float64)` converts the array to a PyTorch tensor of 64-bit floats, the same precision as NumPy, so that digits can be compared.
- `torch.nn.BatchNorm1d(num_features=2, eps=eps, dtype=torch.float64)` creates the layer for inputs of shape `(B, 2)`. It owns `weight` (gamma, initial value 1) and `bias` (beta, initial value 0). `torch.nn.LayerNorm(normalized_shape=2, ...)` normalises over the last axis of length 2.
- `with torch.no_grad():` switches off gradient recording while `copy_` writes our gamma and beta into both layers.
- `bn.training` prints `True`: a new module is in **train mode**. In train mode `BatchNorm1d` uses the statistics of the batch it is given. Section 7 explains the other mode.
- `bn(Xt)` calls the layer. `.detach().numpy()` drops the gradient record and converts to NumPy for printing.
- The NumPy line uses `X.var(axis=0, ddof=0)`. `ddof` is "delta degrees of freedom": NumPy divides by `N − ddof`. `ddof=0` divides by `B=3`.
- Result: the PyTorch table and the `ddof=0` table agree to better than `1e-12` (the remaining difference is rounding in the sixteenth digit). The `ddof=1` table (divide by `B−1=2`) differs by `0.4495`. So **the forward pass of `BatchNorm1d` in train mode uses the variance with divisor B**. The PyTorch documentation says the same: "the variance is calculated via the biased estimator, equivalent to torch.var(input, correction=0)".
- `LayerNorm` agrees with the row calculation to the same tolerance; its documentation also states the biased estimator.
- The last two lines prepare section 8: feature 0's variance is `2.66666667` with divisor 3 and `4` with divisor 2, and the value that `BatchNorm1d` **stored** after this call is `[1.3 2.2]`, built from the divisor-`B−1` numbers 4 and 13. One layer, two variance estimates: divisor B to normalise the batch, divisor `B−1` for the stored state.

**Common mistake.** Reducing the wrong axis, or dropping `keepdims`.

<!-- run:NN11-06 -->
```python
import numpy as np

np.set_printoptions(precision=6, suppress=True)
X = np.array([[1.0, 3.0], [5.0, 7.0]])       # Hand example 2 of the chapter, epsilon = 0


def normalise(X, axis):
    mu = X.mean(axis=axis, keepdims=True)
    v = ((X - mu) ** 2).mean(axis=axis, keepdims=True)
    return (X - mu) / np.sqrt(v), mu, v


for name, axis in (("columns, axis=0 (batch norm)", 0), ("rows, axis=1 (layer norm)", 1), ("all four entries, axis=None", None)):
    H, mu, v = normalise(X, axis)
    print(name, " means", mu.ravel(), " variances", v.ravel())
    print(H)
print("-3/sqrt(5) =", f"{-3 / np.sqrt(5):.6f}", "  -1/sqrt(5) =", f"{-1 / np.sqrt(5):.6f}")

# The mistake: forget keepdims on the row statistics of a (3, 2) table.
T = np.array([[1.0, 4.0], [3.0, 2.0], [5.0, 9.0]])
mu_rows = T.mean(axis=1)
print("row means without keepdims have shape", mu_rows.shape)
try:
    T - mu_rows
except ValueError as e:
    print(type(e).__name__, ":", e)

# The worse case: a square table. No error, wrong numbers.
mu_rows = X.mean(axis=1)
print("square table, row means", mu_rows, "subtracted without keepdims:")
print(X - mu_rows)
print("with keepdims:")
print(X - X.mean(axis=1, keepdims=True))

# Transformer shape: (B, T, D). Layer normalisation reduces only the last axis.
A = np.arange(24, dtype=float).reshape(2, 3, 4) ** 1.5
mu = A.mean(axis=-1, keepdims=True)
print("activations", A.shape, " statistics", mu.shape, " number of groups", mu.size)
```

<!-- out:NN11-06 -->
```text
columns, axis=0 (batch norm)  means [3. 5.]  variances [4. 4.]
[[-1. -1.]
 [ 1.  1.]]
rows, axis=1 (layer norm)  means [2. 6.]  variances [1. 1.]
[[-1.  1.]
 [-1.  1.]]
all four entries, axis=None  means [4.]  variances [5.]
[[-1.341641 -0.447214]
 [ 0.447214  1.341641]]
-3/sqrt(5) = -1.341641   -1/sqrt(5) = -0.447214
row means without keepdims have shape (3,)
ValueError : operands could not be broadcast together with shapes (3,2) (3,)
square table, row means [2. 6.] subtracted without keepdims:
[[-1. -3.]
 [ 3.  1.]]
with keepdims:
[[-1.  1.]
 [-1.  1.]]
activations (2, 3, 4)  statistics (2, 3, 1)  number of groups 6
```

The first block is Hand example 2: `axis=0`, `axis=1` and `axis=None` give the three tables of the hand calculation (the last one shows `−1.341641 ≈ −3/sqrt(5)`). The second block shows the lucky version of the `keepdims` mistake: on a `(3, 2)` table, row means of shape `(3,)` cannot be subtracted, and NumPy raises `ValueError: operands could not be broadcast together with shapes (3,2) (3,)`. The third block shows the unlucky version: on a square `(2, 2)` table the same code runs, because a `(2,)` array is treated as a row and lined up with the columns. It subtracts the mean of row 0 from column 0 and the mean of row 1 from column 1, and prints `[[−1, −3], [3, 1]]` where the correct centred table is `[[−1, 1], [−1, 1]]`. No error and no warning. How to notice: print the shape of every statistic (`(3, 1)` or `(1, 2)`, never `(3,)`), and check that every group of the output sums to zero. The repair: always pass `keepdims=True` when a statistic will be combined with the array it came from. The last line is the Transformer case: activations of shape `(2, 3, 4)` have statistics of shape `(2, 3, 1)`, one group for each of the 6 positions.

**Why a researcher cares.** The axis is the whole difference between the two methods. Ba, Kiros and Hinton introduced layer normalisation with the sentence "we transpose batch normalization into layer normalization by computing the mean and variance used for normalization from all of the summed inputs to the neurons in a layer on a single training case", and state its consequence: "Unlike batch normalization, layer normalization performs exactly the same computation at training and test times." In the Transformer the tensor is `(B, T, D)` and the normalisation in `code/transformer.py` line 136 reduces only D; [The Transformer, line by line 4, section 4.8](../../../tutorial/00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md) states it as "each position of each sentence is normalised by its own D numbers, and no other position or sentence is consulted". A reduction over the wrong axis in a research codebase does not crash. It trains, a little worse, and makes padding tokens and other sentences leak into each prediction.

## 3. Derive every normalization path in reverse

Start before affine parameters. Let u be the upstream adjoint at h. Define mean-removal projection `P=I−(1/n)11^T`, so c=Px and P is symmetric. For a perturbation delta x,

```text
delta c = P delta x,
delta v = (2/n) c^T delta c = (2/n)c^T delta x,
delta s = delta v/(2s),
delta h = delta c/s - c*delta s/s^2
        = (1/s)[P - cc^T/(n s^2)] delta x.
```

The step `c^T P=c^T` uses the exact centered sum zero. The full Jacobian is therefore

```text
J = (1/s)[I - 11^T/n - cc^T/(n s^2)].
```

It is symmetric for the normalized core. With affine output, first form `u=g⊙gamma`; the full output Jacobian is `diag(gamma)J`, which is generally not symmetric for coordinate-varying gains. Transpose order matters in reverse.

For dense BN, this n-by-n core applies down each feature column with n=B: samples within that feature are coupled, while different feature columns are separate core groups. For LN it applies across each row/token with n=D: features within that position are coupled, while different leading positions are separate groups. Reshape only after specifying these indexed blocks; a flattened formula with the wrong n is another function's derivative.

Multiplying J^T by u gives the reusable compact rule

```text
dx = (1/s)[u - mean(u)*1 - h*mean(u⊙h)].
```

Every mean is over the same declared normalization group. The first removed term is the mean path; the second is the variance-denominator path. No extra batch mean should be applied if g already carries a scalar mean-loss denominator. Ignoring either path computes a different derivative.

To see the intermediate reverse graph, set `ds=−sum_i u_i c_i/s^2`, `dv=ds/(2s)`, preliminary `dc_i=u_i/s+2c_i dv/n`, then `dx_i=dc_i−mean(dc)`. Substituting and centering yields the compact formula. These intermediates make a line-by-line reconstruction possible; the result is not a formula to import without understanding the mean and variance dependencies.

**Hand example 3.** Reuse x=`(1,3)`, epsilon=3, gamma=`(2,−1)`, g=`(3,4)`. Then u=`(6,−4)`, mean(u)=1 and mean(u*h)=`−5/2`. Thus dx=`(15/8,−15/8)`. The core Jacobian is `(3/16)[[1,-1],[-1,1]]`; its transpose times u gives the same result. Detaching all statistics gives `(3,−2)`; differentiating the mean but detaching the denominator gives `(5/2,−5/2)`. Both are meaningful wrong witnesses.

### Step by step: the backward pass through a normalisation, three terms

**A correction to the text above.** The `delta` equations describe the first-order part of an infinitesimal perturbation. For a finite change, `c_new = c + P delta x` exactly, but `v_new − v = (2/n)cᵀ delta x + mean((P delta x)²)`. The last term is quadratic, so it disappears from the derivative as the step tends to zero. The square-root and quotient lines also give first-order changes, not exact finite differences.

This part slows down the derivation of the Jacobian `J`, the compact rule `dx = (1/s)[u − mean(u)·1 − h·mean(u⊙h)]`, the intermediate reverse graph, and Hand example 3. It derives the three terms on a group of three numbers, checks them by finite differences, and then produces the two wrong answers of Hand example 3 for real.

Words first.

- The **forward pass** computes outputs from inputs. The **backward pass** (the chapter says "reverse") computes, for a scalar objective `L` (the loss), the derivative of `L` with respect to every intermediate quantity, moving from the output back to the input (lesson 046).
- An **adjoint** is one of those derivatives. The chapter writes `u` for the adjoint at `h`: `u_i = ∂L/∂h_i`, "how much the loss changes per unit change of `h_i`". The backward pass is given `u` and must return `dx`, with `dx_j = ∂L/∂x_j`.
- A **Jacobian** is the table of all partial derivatives of a vector function: `J_ij = ∂h_i/∂x_j` (lesson 045). Row i is an output, column j is an input.
- `diag(gamma)`, read "the diagonal matrix of gamma", has `gamma_i` in diagonal entry `(i,i)` and zero elsewhere. Left multiplication scales output row i: `(diag(gamma)J)_ij = gamma_i J_ij`, since every other term in the matrix-product sum is zero. For Hand example 3, `diag(2,−1)=[[2,0],[0,−1]]` turns `J=(3/16)[[1,−1],[−1,1]]` into `[[3/8,−3/8],[3/16,−3/16]]`. It scales rows, not input columns.

**Say it aloud.**

- `J = (1/s)[I − 11ᵀ/n − ccᵀ/(n s²)]`. Symbols: "J equals one over s times the bracket: identity, minus one one-transpose over n, minus c c-transpose over n s squared." Meaning: "three effects of moving one input: it moves its own output (identity); it moves the mean, which moves every output the opposite way by one n-th (the all-ones term); it changes the spread, which rescales every output in proportion to how far it is from the mean (the c c-transpose term)."
- `11ᵀ` is "one one-transpose": the n-by-n table whose every entry is 1. `ccᵀ` is "c c-transpose": the table whose entry in row i, column j is `c_i c_j`. Each is an **outer product**: a column times a row gives a table. Do not read `ccᵀ` as "c dot c", which is the number `cᵀc`.
- `dx = (1/s)[u − mean(u)·1 − h·mean(u⊙h)]`. Symbols: "d x equals one over s times the bracket: u, minus the mean of u times the all-ones vector, minus h times the mean of u times h entrywise." Meaning: "the gradient that arrives, minus its average, minus a variance-path term along h; all divided by s."
- `⊙` is entrywise multiplication: `(u⊙h)_i = u_i h_i`.
- `P = I − (1/n)11ᵀ`: "P is the identity minus the averaging matrix"; `Px` is x with its mean removed.

For nonzero h, the full projection of u onto h is `h(u·h)/(h·h)`. Our variance-path term is `h(u·h)/n`. Since `h·h/n = v/(v+epsilon)`, this term is only the fraction `v/(v+epsilon)` of that projection. With positive epsilon it does not remove the whole component. In Hand example 3, `u·h=−5` and `h·h=1/2`, so the full projection is `(5,−5)`, but the subtracted term is `(5/4,−5/4)`. After mean removal the bracket is `(15/4,−15/4)`, and division by `s=2` leaves `dx=(15/8,−15/8)`. At h=0 the variance-path term is zero; the projection formula would divide by zero and is not used.

**How to think about it.**

1. What is being asked? One input `x_j` reaches the loss by three routes, because it appears in three places: directly in `c_j = x_j − mu`, inside `mu` (which enters every `c_i`), and inside `s` (which divides every `c_i`). The multivariable chain rule says: add the contributions of all routes.
2. What kind of object is `dx`? A vector with the same shape as `x`. Every adjoint has the shape of the thing it is the adjoint of.
3. What is fixed? During the derivation, `u` is given. Epsilon, gamma and beta are constants.
4. What checks does the answer have to pass? (a) `dx` must sum to zero: adding the same number to every input changes nothing in `h` (the mean is subtracted), so the loss cannot change along the all-ones direction. (b) With epsilon zero, `dx` must have zero dot product with `c`: scaling the group changes nothing. With positive epsilon the dot product is the small number `(epsilon/s³)·(u·c)`.
5. What is the smallest example? `n=1`: then `c=0`, `h=0`, and `dx=0`. `n=2`: Hand example 3.
6. What would be a different function? Treating `mu` and `s` as constants ("detaching" them) when differentiating. The forward numbers are identical; the derivative is wrong. That is the Common mistake below.
7. What is it not saying? The formula is for one group. For BN it is applied down each column with `n=B`; for LN across each row with `n=D`.

**By hand, every step.** The tiny case: `x = (1, 2, 3)`, `epsilon = 1/3`, and upstream adjoint `u = (1, 2, 6)`. Think of the loss as `L = 1·h_0 + 2·h_1 + 6·h_2`, whose derivative with respect to `h` is exactly `u`.

Forward first:

1. `mu = (1+2+3)/3 = 2`.
2. `c = (−1, 0, 1)`.
3. `v = (1+0+1)/3 = 2/3`.
4. `v + epsilon = 2/3 + 1/3 = 1`, so `s = 1`.
5. `h = c/s = (−1, 0, 1)`.

Backward, one node at a time, from `h` back to `x`. The forward graph is `x → c` (subtract the mean), `c → v → s` (the scale), and `(c, s) → h` (divide).

6. Through the division `h_i = c_i/s`, towards `s`. `∂h_i/∂s = −c_i/s²` (derivative of `1/s` is `−1/s²`). All three `h_i` depend on `s`, so add: `ds = sum_i u_i·(−c_i/s²) = −(1·(−1) + 2·0 + 6·1)/1 = −5`.
7. Through the root `s = sqrt(v+epsilon)`. `∂s/∂v = 1/(2s)` (derivative of a square root). `dv = ds·1/(2s) = −5/2`.
8. Through the division, towards `c`, and through the variance `v = (1/n) sum c_i²`, towards `c`. Each `c_i` is used twice: in `h_i` (`∂h_i/∂c_i = 1/s`) and in `v` (`∂v/∂c_i = 2c_i/n`). Add the two: `dc_i = u_i/s + dv·2c_i/n`. So `dc_0 = 1 + (−5/2)(2)(−1)/3 = 1 + 5/3 = 8/3`; `dc_1 = 2 + 0 = 2`; `dc_2 = 6 + (−5/2)(2)(1)/3 = 6 − 5/3 = 13/3`.
9. Through the centring `c_i = x_i − mu`, with `mu = (1/n) sum x_j`. Input `x_j` appears in `c_j` with coefficient 1 and in every `c_i` (through `mu`) with coefficient `−1/n`. So `dx_j = dc_j − (1/n) sum_i dc_i = dc_j − mean(dc)`. `mean(dc) = (8/3 + 2 + 13/3)/3 = 9/3 = 3`.
10. `dx = (8/3 − 3, 2 − 3, 13/3 − 3) = (−1/3, −1, 4/3)`.

The same answer from the compact rule, so that you see which numbers are the "three terms":

11. `mean(u) = (1+2+6)/3 = 3`.
12. `u⊙h = (1·(−1), 2·0, 6·1) = (−1, 0, 6)`, and `mean(u⊙h) = 5/3`.
13. Term 1, the direct route: `u/s = (1, 2, 6)`.
14. Term 2, the route through the mean: `−mean(u)/s = (−3, −3, −3)`. The same for every coordinate.
15. Term 3, the route through the variance: `−h·mean(u⊙h)/s = (5/3, 0, −5/3)`. Proportional to `h`.
16. Add: `dx = (1−3+5/3, 2−3+0, 6−3−5/3) = (−1/3, −1, 4/3)`. The same as step 10.

Why the compact rule equals the graph, in symbols. Substitute step 7 into step 8: `dv = −(sum_i u_i c_i)/(2s³)`, so `dc_i = u_i/s − c_i (sum_k u_k c_k)/(n s³) = (1/s)[u_i − h_i·mean(u⊙h)]`, using `c = s h` twice. Then step 9 subtracts the mean of `dc`. The mean of `h_i·mean(u⊙h)` is `mean(h)·mean(u⊙h) = 0`, because `mean(h)=0` (section 1, step 13). So `mean(dc) = mean(u)/s`, and `dx_i = (1/s)[u_i − mean(u) − h_i·mean(u⊙h)]`. The hypothesis "the centred values sum to zero" is used exactly there.

Checks by a different route:

17. Sum: `−1/3 − 1 + 4/3 = 0`. Check (a) passes.
18. Dot product with c: `(−1/3)(−1) + (−1)(0) + (4/3)(1) = 5/3`, and `(epsilon/s³)(u·c) = (1/3)(5) = 5/3`. Check (b) passes.
19. Finite differences: move `x_0` to `1.000001` and to `0.999999`, recompute `L` each time, and divide the difference by `0.000002`. The snippet below does this for each coordinate and prints `−0.33333333, −1.00000000, +1.33333333`.

Hand example 3 of the chapter, every step. `x = (1, 3)`, `epsilon = 3`, `gamma = (2, −1)`, and the adjoint at the output `y` is `g = (3, 4)`. From Hand example 1: `h = (−1/2, 1/2)`, `s = 2`.

1. First go back through `y_i = gamma_i h_i + beta_i`: `u_i = g_i·gamma_i`, so `u = (3·2, 4·(−1)) = (6, −4)`.
2. `mean(u) = (6−4)/2 = 1`.
3. `u⊙h = (6·(−1/2), (−4)·(1/2)) = (−3, −2)`, `mean(u⊙h) = −5/2`.
4. `dx_0 = (1/2)[6 − 1 − (−1/2)(−5/2)] = (1/2)[5 − 5/4] = (1/2)(15/4) = 15/8`.
5. `dx_1 = (1/2)[−4 − 1 − (1/2)(−5/2)] = (1/2)[−5 + 5/4] = −15/8`.
6. Wrong witness A, both statistics treated as constants: only term 1 remains, `dx = u/s = (3, −2)`.
7. Wrong witness B, the mean differentiated but `s` treated as a constant: terms 1 and 2, `dx = (u − mean(u))/s = ((6−1)/2, (−4−1)/2) = (5/2, −5/2)`.
8. The correct `(15/8, −15/8) = (1.875, −1.875)` is smaller than both: the variance route cancels part of the signal.

**In Python, line by line.** The tiny case in exact fractions, both ways, then finite differences in floats.

<!-- run:NN11-07 -->
```python
from fractions import Fraction as Fr

x = [Fr(1), Fr(2), Fr(3)]
eps = Fr(1, 3)
u = [Fr(1), Fr(2), Fr(6)]            # upstream adjoint at h: u_i = dL/dh_i
n = len(x)

# Forward, exact. v + eps = 2/3 + 1/3 = 1, so s = 1.
mu = sum(x) / n
c = [xi - mu for xi in x]
v = sum(ci * ci for ci in c) / n
s = Fr(1)
assert s * s == v + eps
h = [ci / s for ci in c]
print("forward: mu =", mu, " c =", [str(t) for t in c], " v =", v, " s =", s, " h =", [str(t) for t in h])

# Reverse through the graph, one node at a time.
ds = -sum(u[i] * c[i] for i in range(n)) / (s * s)
dv = ds / (2 * s)
dc = [u[i] / s + 2 * c[i] * dv / n for i in range(n)]
mean_dc = sum(dc) / n
dx = [dci - mean_dc for dci in dc]
print("ds =", ds, "  dv =", dv, "  dc =", [str(t) for t in dc], "  mean(dc) =", mean_dc)
print("dx by the graph      =", [str(t) for t in dx])

# The compact three-term formula.
mean_u = sum(u) / n
mean_uh = sum(u[i] * h[i] for i in range(n)) / n
term1 = [u[i] / s for i in range(n)]
term2 = [-mean_u / s for i in range(n)]
term3 = [-h[i] * mean_uh / s for i in range(n)]
print("mean(u) =", mean_u, "  mean(u*h) =", mean_uh)
print("term 1  u/s            =", [str(t) for t in term1])
print("term 2  -mean(u)/s     =", [str(t) for t in term2])
print("term 3  -h mean(u*h)/s =", [str(t) for t in term3])
print("dx = sum of the terms  =", [str(term1[i] + term2[i] + term3[i]) for i in range(n)])
print("sum of dx =", sum(dx), "  dx . c =", sum(dx[i] * c[i] for i in range(n)), "  (eps/s^3) u . c =", eps * sum(u[i] * c[i] for i in range(n)))


# Check by a different route: finite differences on the scalar L = sum_i u_i h_i(x).
def loss(xs):
    m = sum(xs) / len(xs)
    cs = [t - m for t in xs]
    var = sum(t * t for t in cs) / len(xs)
    root = (var + 1 / 3) ** 0.5
    return sum(float(u[i]) * cs[i] / root for i in range(len(xs)))


step = 1e-6
base = [float(t) for t in x]
for j in range(n):
    plus = list(base)
    minus = list(base)
    plus[j] += step
    minus[j] -= step
    fd = (loss(plus) - loss(minus)) / (2 * step)
    print(f"finite difference dL/dx_{j} = {fd:+.8f}   formula = {float(dx[j]):+.8f}")
```

<!-- out:NN11-07 -->
```text
forward: mu = 2  c = ['-1', '0', '1']  v = 2/3  s = 1  h = ['-1', '0', '1']
ds = -5   dv = -5/2   dc = ['8/3', '2', '13/3']   mean(dc) = 3
dx by the graph      = ['-1/3', '-1', '4/3']
mean(u) = 3   mean(u*h) = 5/3
term 1  u/s            = ['1', '2', '6']
term 2  -mean(u)/s     = ['-3', '-3', '-3']
term 3  -h mean(u*h)/s = ['5/3', '0', '-5/3']
dx = sum of the terms  = ['-1/3', '-1', '4/3']
sum of dx = 0   dx . c = 5/3   (eps/s^3) u . c = 5/3
finite difference dL/dx_0 = -0.33333333   formula = -0.33333333
finite difference dL/dx_1 = -1.00000000   formula = -1.00000000
finite difference dL/dx_2 = +1.33333333   formula = +1.33333333
```

- The forward block repeats steps 1 to 5. `assert s * s == v + eps` proves that `s = 1` is the exact root.
- `ds = -sum(u[i] * c[i] for i in range(n)) / (s * s)`: step 6. "d s is minus the sum of u i times c i, over s squared." It prints `−5`.
- `dv = ds / (2 * s)`: step 7, `−5/2`.
- `dc = [u[i] / s + 2 * c[i] * dv / n for i in range(n)]`: step 8, `8/3, 2, 13/3`.
- `mean_dc` is 3 and `dx = [dci - mean_dc for dci in dc]` is step 10: `−1/3, −1, 4/3`.
- `term1`, `term2`, `term3` are the three lists of steps 13 to 15, and their sum prints the same `dx`.
- The line `sum of dx = 0   dx . c = 5/3   (eps/s^3) u . c = 5/3` is checks (a) and (b).
- `def loss(xs)` recomputes the whole forward pass in floats for any input list and returns `sum_i u_i h_i`. Nothing inside it knows any derivative formula.
- In the loop, `plus` and `minus` are copies of the input with coordinate j moved up and down by `step = 1e-6`. `(loss(plus) - loss(minus)) / (2 * step)` is the **central difference**: the change of L divided by the change of `x_j`, taken symmetrically on both sides of the point. It estimates `∂L/∂x_j` without any formula ([NN04](04_gradient_audits_and_numerical_failures.md) is the chapter on such checks). The three printed estimates equal the formula to eight decimals.

Hand example 3 with PyTorch's automatic differentiation, including the two wrong witnesses. `.detach()` tells PyTorch to treat a value as a constant when differentiating.

<!-- run:NN11-08 -->
```python
import torch

x = torch.tensor([1.0, 3.0], dtype=torch.float64, requires_grad=True)
gamma = torch.tensor([2.0, -1.0], dtype=torch.float64)
beta = torch.tensor([1.0, 3.0], dtype=torch.float64)
g = torch.tensor([3.0, 4.0], dtype=torch.float64)      # upstream adjoint at y
eps = 3.0


def forward(x, detach_mean=False, detach_scale=False):
    mu = x.mean()
    if detach_mean:
        mu = mu.detach()
    c = x - mu
    s = torch.sqrt((c * c).mean() + eps)
    if detach_scale:
        s = s.detach()
    return gamma * (c / s) + beta


def grad_of(**kwargs):
    y = forward(x, **kwargs)
    loss = (g * y).sum()               # its gradient with respect to y is exactly g
    (dx,) = torch.autograd.grad(loss, x)
    return dx.tolist()


print("full graph (correct)                 :", grad_of())
print("mean kept, denominator detached      :", grad_of(detach_scale=True))
print("mean detached, denominator detached  :", grad_of(detach_mean=True, detach_scale=True))

# The same by the formulas of the chapter.
h = torch.tensor([-0.5, 0.5], dtype=torch.float64)
u = g * gamma
s = 2.0
print("u = g * gamma =", u.tolist(), "  mean(u) =", u.mean().item(), "  mean(u*h) =", (u * h).mean().item())
print("three-term formula:", ((u - u.mean() - h * (u * h).mean()) / s).tolist())
J = (torch.eye(2, dtype=torch.float64) - 0.5 * torch.ones(2, 2, dtype=torch.float64) - torch.outer(h, h) * 4 / (2 * 4)) / s
print("core Jacobian J =", J.tolist(), "  3/16 =", 3 / 16)
print("J^T u =", (J.T @ u).tolist(), "  15/8 =", 15 / 8)
```

<!-- out:NN11-08 -->
```text
full graph (correct)                 : [1.875, -1.875]
mean kept, denominator detached      : [2.5, -2.5]
mean detached, denominator detached  : [3.0, -2.0]
u = g * gamma = [6.0, -4.0]   mean(u) = 1.0   mean(u*h) = -2.5
three-term formula: [1.875, -1.875]
core Jacobian J = [[0.1875, -0.1875], [-0.1875, 0.1875]]   3/16 = 0.1875
J^T u = [1.875, -1.875]   15/8 = 1.875
```

- `x = torch.tensor([1.0, 3.0], ..., requires_grad=True)` asks PyTorch to record every operation on x so that it can differentiate.
- `forward(x, detach_mean, detach_scale)` writes the six lines. `mu.detach()` and `s.detach()` return the same numbers, cut off from the record. The forward output is identical in all three variants.
- `loss = (g * y).sum()` builds a scalar whose derivative with respect to `y` is `g`. `torch.autograd.grad(loss, x)` returns `∂loss/∂x`. The trailing comma in `(dx,) = ...` unpacks a tuple of one element.
- The three printed lines are `[1.875, −1.875]` (correct, `15/8`), `[2.5, −2.5]` (witness B) and `[3.0, −2.0]` (witness A): the hand values.
- The last block evaluates the chapter's formulas: `u = (6, −4)`, `mean(u) = 1`, `mean(u*h) = −2.5`; the three-term formula; and the core Jacobian `(3/16)[[1, −1], [−1, 1]]`, built from `(1/s)[I − 11ᵀ/n − hhᵀ/n]` (the same as the chapter's bracket, because `ccᵀ/(n s²) = hhᵀ/n`). `J.T @ u` gives `[1.875, −1.875]` again.

**Picture.**

![Grouped bars for the three coordinates of the tiny case. For each coordinate four bars: term 1 equal to u over s (1, 2, 6), term 2 equal to minus the mean of u over s (minus 3 each time), term 3 equal to minus h times the mean of u h over s (plus 1.67, 0, minus 1.67), and a dark bar for their sum dx (minus 0.33, minus 1, plus 1.33).](../../figures/NN11_three_terms.png)

Each cluster is one coordinate of `x = (1, 2, 3)`. Within a cluster the first bar (diagonal hatching) is the gradient that arrives, `u/s`. The second (dots) is the mean route: it is `−3` in every cluster, the same for all coordinates. The third (crosses) is the variance route: it has the sign opposite to `h` and is zero for the middle coordinate, whose `h` is 0. The dark bar is the sum, the true `dx`. Conclude: the bar that arrives (`+6` at coordinate 2) is far from the answer (`+1.33`); and the three dark bars add to zero, which is check (a).

**Common mistake.** Detaching the statistics, or hand-writing a backward pass with only term 1. The snippet above produced both wrong answers: `(3, −2)` and `(2.5, −2.5)` in place of `(1.875, −1.875)`. The forward outputs are the same, so no forward test catches it. How to notice: (1) the wrong `(3, −2)` does not sum to zero, and a correct `dx` for a normalised group always does; (2) a finite-difference check fails. The repair: differentiate through `mu` and `s`. A related silent error is to apply the formula with the wrong n after reshaping, for example flattening `(B, T, D)` and using `n = T·D`: that is the derivative of a different function.

**Why a researcher cares.** This backward rule is line 198 of `code/09_transformer_numpy_backprop.py`, `return rstd * (g - g.mean(axis=-1, keepdims=True) - xhat * (g * xhat).mean(axis=-1, keepdims=True))`, and [The Transformer, line by line 9, section 9.5](../../../tutorial/00_transformer_line_by_line_9_backward_pass_part_2.md) derives it in four stages and forms the Jacobian once. Ioffe and Szegedy make the point of the Common mistake in section 2 of their paper: for a normalisation `Norm(x, X)` backpropagation needs both Jacobians, with respect to `x` and with respect to the set `X` that the statistics come from, and "ignoring the latter term would lead to the explosion" they describe, a bias that grows without limit while the loss stays fixed. In research code the mistake appears as a deliberate "stop gradient" on the statistics that someone added for speed; it changes what is being optimised.

## 4. Derive learned gain and shift gradients

For an output entry `Y_ij=gamma_j H_ij+beta_j`, the local partials are H_ij and one. Sharing parameters across rows forces

```text
dgamma_j = sum_i g_ij H_ij,
dbeta_j = sum_i g_ij.
```

For `(B,T,D)` LN, sum `(b,t)` instead of merely B. These are sums over parameter reuse; normalization of an objective is already inside g. The group-size division in input normalization and reuse summation for parameters are different operations.

**Hand example 4.** X=`[[1,3],[5,7]]`, LN epsilon=3, gamma=`(2,−1)`, g=`[[1,2],[3,4]]`. Both normalized rows are `(-1/2,1/2)`. Affine gradients are dgamma=`(−2,3)`, dbeta=`(4,6)`. The two independent input-group reverses yield `(3/4,−3/4)` and `(15/8,−15/8)`. They sum to zero within each row. Neither parameter derivative is divided by B a second time.

A zero gain can suppress an input adjoint while still receiving a nonzero gain derivative, because `dgamma` depends on h and g, not gamma. Learned affine output can also restore or discard scale/offset information. It does not restore every lost per-group statistic automatically.

### Step by step: the gradients of gamma and beta

**A correction to the text above.** The phrase "depends on h and g, not gamma" describes the formula with h and g held fixed. In a complete network, g can depend on gamma through the output and loss. Also, learned gains and shifts choose output scales and offsets; they cannot recover distinctions erased by the core. For `(1,3)` and `(5,7)` with epsilon 3, the means are 2 and 6 but both centred rows are `(−1,1)`. Both have variance 1, scale 2 and `h=(−1/2,1/2)`. The same `gamma=(2,−1)` and `beta=(1,3)` therefore give `y=(0,5/2)` for both. No fixed affine map of these identical h vectors can recover their different means. Zero gains can discard further information.

This part slows down `dgamma_j = sum_i g_ij H_ij`, `dbeta_j = sum_i g_ij`, Hand example 4, and the remark that a zero gain can still receive a nonzero gradient.

**Say it aloud.**

- `Y_ij = gamma_j H_ij + beta_j`. "Y i j equals gamma j times H i j, plus beta j." Notice which index gamma carries: j, the feature. It has no i. The same `gamma_j` is used in every row.
- `dgamma_j = sum_i g_ij H_ij`. Symbols: "d gamma j equals the sum over i of g i j times H i j." Meaning: "the gradient of one shared gain is the total, over every place the gain was used, of (the gradient arriving there) times (the normalised value it multiplied there)."
- `dbeta_j = sum_i g_ij`. "d beta j equals the sum over i of g i j": "the gradient of one shared shift is the total of the gradients arriving at every place it was added."
- `g_ij` is `∂L/∂Y_ij`, the adjoint at the output. Say "g i j". Do not say "the gradient of gamma is g times H" without "summed over the uses": without the sum the shape is wrong.

**How to think about it.**

1. What kind of object is `dgamma`? A vector of shape `(D,)`, the shape of gamma. The table `g⊙H` has shape `(B, D)`. To get from `(B, D)` to `(D,)` one axis must be summed away: the axis along which the parameter was reused.
2. Why a sum and not a mean? The rule for a quantity that is used in several places is: add the contributions of all uses (lesson 046, the multivariable chain rule). If the loss is a mean over the batch, its `1/B` is already inside `g`. Dividing again counts it twice.
3. What is the local derivative? `∂Y_ij/∂gamma_j = H_ij` and `∂Y_ij/∂beta_j = 1`. With H and the incoming adjoint g held fixed, `dgamma_j = sum_i g_ij H_ij` has no explicit gamma factor. But g can change with gamma. For one row `H=(−1/2,1/2)`, beta zero and `L=(Y_0²+Y_1²)/2`, we have `Y_0=−gamma_0/2`, then `g_0=Y_0`, then `dgamma_0=g_0 H_0=gamma_0/4`. It is 0 at `gamma_0=0` and 1/2 at `gamma_0=2`. The formula does not guarantee a nonzero gain gradient at zero.
4. What follows from that? If `gamma_j = 0`, output coordinate j ignores `H_j` and the corresponding upstream coordinate `u_j = g_j gamma_j` is zero. This does not make the whole vector u zero. In layer normalisation, input coordinate j also changes the other outputs through their shared statistics. For `x=(1,3)`, `epsilon=3`, `gamma=(0,1)` and `g=(1,2)`, we have `u=(0,2)` and `J=(3/16)[[1,−1],[−1,1]]`. Thus `dx=Jᵀu=(−3/8,3/8)`: the first input still receives a gradient. In dense BN, separate feature columns are separate groups, so a zero shared gain does suppress that whole feature column's input adjoint. In either layout, `dgamma_j = sum_i g_ij H_ij` can remain nonzero. A gain at zero can still learn.
5. Do not confuse two operations that both look like "average over the batch": the division by the group size inside the normalisation statistics, and the sum over reuse for parameters. They are different axes of thought even when the axis number is the same.
6. For the Transformer shape `(B, T, D)`: gamma is reused at every position of every sentence, so sum over both leading axes.

**By hand, every step.** Hand example 4: `X = [[1, 3], [5, 7]]`, layer normalisation with `epsilon = 3`, `gamma = (2, −1)`, `g = [[1, 2], [3, 4]]`.

1. Row 0 is `(1, 3)`: mean 2, centred `(−1, 1)`, variance 1, `s = sqrt(1+3) = 2`, `h = (−1/2, 1/2)`.
2. Row 1 is `(5, 7)`: mean 6, centred `(−1, 1)`, variance 1, `s = 2`, `h = (−1/2, 1/2)`.
3. `H = [[−1/2, 1/2], [−1/2, 1/2]]`.
4. `dgamma_0 = g_00 H_00 + g_10 H_10 = 1·(−1/2) + 3·(−1/2) = −2`.
5. `dgamma_1 = g_01 H_01 + g_11 H_11 = 2·(1/2) + 4·(1/2) = 3`.
6. `dbeta_0 = g_00 + g_10 = 1+3 = 4`. `dbeta_1 = g_01 + g_11 = 2+4 = 6`.
7. Input gradient, row 0, with the three-term rule and `n = 2`: `u = g⊙gamma = (1·2, 2·(−1)) = (2, −2)`; `mean(u) = 0`; `u⊙h = (−1, −1)`, mean `−1`; `dx = (1/2)[(2, −2) − 0 − (−1/2, 1/2)(−1)] = (1/2)(2 − 1/2, −2 + 1/2) = (3/4, −3/4)`.
8. Input gradient, row 1: `u = (3·2, 4·(−1)) = (6, −4)`; this is Hand example 3, so `dx = (15/8, −15/8)`.
9. Checks: each row of `dX` sums to zero. `dgamma` and `dbeta` have shape `(2,)`, the shape of gamma and beta.
10. The wrong rule "divide by B again" gives `dgamma = (−1, 3/2)`: half the true value. With plain gradient descent that is the same as halving the learning rate of gamma and beta only, which no one asked for.

**In Python, line by line.**

<!-- run:NN11-09 -->
```python
from fractions import Fraction as Fr

import torch

# Hand example 4: layer normalisation of the rows of X, eps = 3, exact.
X = [[Fr(1), Fr(3)], [Fr(5), Fr(7)]]
gamma = [Fr(2), Fr(-1)]
G = [[Fr(1), Fr(2)], [Fr(3), Fr(4)]]            # upstream adjoint, already includes any 1/B
H = []
for row in X:
    mu = sum(row) / 2
    c = [t - mu for t in row]
    v = sum(t * t for t in c) / 2
    assert v + 3 == 4                           # so s = 2 for both rows
    H.append([t / 2 for t in c])
print("H =", [[str(t) for t in row] for row in H])

dgamma = [sum(G[i][j] * H[i][j] for i in range(2)) for j in range(2)]
dbeta = [sum(G[i][j] for i in range(2)) for j in range(2)]
print("dgamma_j = sum over rows of G_ij * H_ij =", [str(t) for t in dgamma])
print("dbeta_j  = sum over rows of G_ij        =", [str(t) for t in dbeta])

for i in range(2):
    u = [G[i][j] * gamma[j] for j in range(2)]
    mean_u = sum(u) / 2
    mean_uh = sum(u[j] * H[i][j] for j in range(2)) / 2
    dx = [(u[j] - mean_u - H[i][j] * mean_uh) / 2 for j in range(2)]
    print("row", i, " u =", [str(t) for t in u], " dX row =", [str(t) for t in dx], " sum =", sum(dx))

# The same numbers from PyTorch's automatic differentiation.
Xt = torch.tensor([[1.0, 3.0], [5.0, 7.0]], dtype=torch.float64, requires_grad=True)
ln = torch.nn.LayerNorm(2, eps=3.0, dtype=torch.float64)
with torch.no_grad():
    ln.weight.copy_(torch.tensor([2.0, -1.0]))
loss = (torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float64) * ln(Xt)).sum()
loss.backward()
print("torch dgamma =", ln.weight.grad.tolist(), " dbeta =", ln.bias.grad.tolist())
print("torch dX     =", Xt.grad.tolist())

# The wrong rule: divide the parameter gradient by the number of rows a second time.
print("wrong dgamma (divided by B = 2 again) =", [str(t / 2) for t in dgamma])

# A quadratic loss changes the incoming adjoint when gamma changes.
h_quad = torch.tensor([-0.5, 0.5], dtype=torch.float64)
for gamma0 in (0.0, 2.0):
    gain = torch.tensor([gamma0, 1.0], dtype=torch.float64, requires_grad=True)
    y_quad = gain * h_quad                     # beta = 0
    loss_quad = (y_quad * y_quad).sum() / 2
    (dgain,) = torch.autograd.grad(loss_quad, gain)
    print("quadratic loss: gamma_0 =", gamma0, " g_0 =", y_quad[0].item() + 0.0,
          " dgamma_0 =", dgain[0].item() + 0.0)
```

<!-- out:NN11-09 -->
```text
H = [['-1/2', '1/2'], ['-1/2', '1/2']]
dgamma_j = sum over rows of G_ij * H_ij = ['-2', '3']
dbeta_j  = sum over rows of G_ij        = ['4', '6']
row 0  u = ['2', '-2']  dX row = ['3/4', '-3/4']  sum = 0
row 1  u = ['6', '-4']  dX row = ['15/8', '-15/8']  sum = 0
torch dgamma = [-2.0, 3.0]  dbeta = [4.0, 6.0]
torch dX     = [[0.75, -0.75], [1.875, -1.875]]
wrong dgamma (divided by B = 2 again) = ['-1', '3/2']
quadratic loss: gamma_0 = 0.0  g_0 = 0.0  dgamma_0 = 0.0
quadratic loss: gamma_0 = 2.0  g_0 = -1.0  dgamma_0 = 0.5
```

- The first block computes `H` with exact fractions. The `assert v + 3 == 4` line proves that `s = 2` for both rows.
- `dgamma = [sum(G[i][j] * H[i][j] for i in range(2)) for j in range(2)]`: for each feature j (outer list), sum over the rows i (inner `sum`). "d gamma j is the sum, over i, of G i j times H i j." It prints `−2, 3`.
- `dbeta` sums `G[i][j]` over i: `4, 6`.
- The `for i in range(2)` loop applies the three-term rule to each row separately and prints `3/4, −3/4` and `15/8, −15/8`, each with sum 0.
- The PyTorch block builds `torch.nn.LayerNorm(2, eps=3.0)`, writes gamma into `ln.weight`, forms the scalar `sum(G * ln(Xt))` whose gradient with respect to the output is `G`, and calls `loss.backward()`. After that, `ln.weight.grad` is `dgamma`, `ln.bias.grad` is `dbeta` and `Xt.grad` is `dX`. All three equal the hand values: `[−2, 3]`, `[4, 6]`, `[[0.75, −0.75], [1.875, −1.875]]`.
- The line beginning `wrong dgamma` prints the wrong gradient of step 10.
- The final loop changes `gain[0]` while holding `h_quad` fixed. Multiplication forms `y_quad`; squaring and summing forms the quadratic loss. `torch.autograd.grad` gives the gain gradient. Here the incoming adjoint is `g=y_quad`, so changing gamma changes g and the printed `dgamma_0`, from 0 to 1/2.

**Why a researcher cares.** In a Transformer with `(B, T, D)` activations the two lines are 193 and 194 of `code/09_transformer_numpy_backprop.py`: `self.grads["gamma"] += (dy * xhat).reshape(-1, xhat.shape[-1]).sum(axis=0)` and the same for beta without `xhat`. The `reshape(-1, D)` turns all positions of all sentences into rows, and `.sum(axis=0)` adds over them: the reuse sum over `(B, T)`. When a paper reports that some parameters "did not train", one of the first things to check is whether a zero-initialised gain or a shared parameter received the sum over all its uses.

## 5. Invariances, rank and epsilon-sensitive directions

Adding one scalar b to every group entry leaves c and v unchanged, hence h unchanged: shift invariance is exact in real arithmetic even with positive epsilon. In floating computation, cancellations and rounding need explicit tolerances; a proof is not a guarantee of bitwise identity for huge offsets.

For scale a!=0, centered values become ac, variance a^2 v, so

```text
h(ax+b*1) = a c/sqrt(a^2 v+epsilon).
```

With epsilon zero and v>0, positive a leaves h unchanged; negative a flips its sign. With fixed positive epsilon, exact positive scale invariance generally fails. Converting epsilon to a^2 epsilon recovers the appropriate positive-scale equivalence. It is misleading to quote an ideal source invariance without these hypotheses.

From J, `J1=0`. For nonzero centered c, `Jc=(epsilon/s^3)c`. Any vector w orthogonal to both 1 and c has `Jw=w/s`. Thus positive epsilon preserves radial centered sensitivity rather than removing it. For n>=2 and epsilon>0, core rank is n−1, including at constant groups; mean direction is lost. With epsilon=0 and nonconstant input, rank is n−2: both mean and radial directions are lost. Coordinate-varying or zero learned gains can further change output rank; do not attribute the bare core's spectrum to `diag(gamma)J` without calculation.

**Hand example 5.** x=`(1,2,3)`, c=`(-1,0,1)`, v=`2/3`, epsilon=`1/3`, s=1. Then

```text
J = [[1/3,-1/3,0],[-1/3,2/3,-1/3],[0,-1/3,1/3]].
```

It kills `(1,1,1)`, maps c to c/3, and maps `(1,−2,1)` to itself. Those independent directions give eigenvalues 0,1/3,1 and rank two. Positive epsilon has not made every direction contractive: in general `1/s` can exceed one. Normalization does not promise stable complete-network Jacobian products.

Comparisons of numerical derivative gains with one assume fixed chosen coordinate units. Since h is dimensionless and x may carry units, the core derivative carries inverse-input units. Rescaling inputs and epsilon together changes its numerical derivative scale consistently; it does not contradict the same dimensionless normalized forward function.

<!-- Proposed mechanism placement: group reverse and directional Jacobian, after section 5. -->

### Step by step: what normalisation ignores, what it keeps, and RMSNorm

This part slows down shift invariance, scale behaviour with and without epsilon, the three special directions of `J` and Hand example 5. It ends with RMSNorm, the variant used by many current language models, which is one of these invariances removed on purpose.

A function is **invariant** to a change of its input when the output does not change. "Shift invariant" here means: adding the same number b to every entry of the group leaves `h` unchanged.

**Say it aloud.**

- `h(ax + b·1) = a c / sqrt(a² v + epsilon)`. Symbols: "h of a x plus b times the all-ones vector equals a c over the square root of a squared v plus epsilon." Meaning: "shift the group by b and scale it by a: the shift vanishes completely; the scale survives only through its competition with epsilon."
- `J1 = 0`: "J times the all-ones vector is the zero vector": moving all inputs up together changes no output.
- `Jc = (epsilon/s³) c`: "J times c equals epsilon over s cubed, times c": stretching the group away from its mean has derivative gain `epsilon/s³`. It is small relative to `1/s` when `v` is large relative to epsilon; it need not be small in absolute size.
- `Jw = w/s` for w orthogonal to both `1` and `c`: every other direction passes through, divided by s.
- An **eigenvalue** λ of a matrix K with **eigenvector** v satisfies `Kv = λv` (lesson 026): K stretches v by λ without turning it. The three statements above say that `1`, `c` and `w` are eigenvectors of J with eigenvalues `0`, `epsilon/s³` and `1/s`.
- The **rank** of a matrix is the number of independent directions of its output (lesson 025). Say "J has rank n minus one", not "J is invertible".

**How to think about it.**

1. What does the function throw away? Ask what you can change in the input without changing the output. Answer: the group's mean exactly. With epsilon zero and a nonconstant group, its positive scale is also lost. With fixed positive epsilon the scale is retained, though its effect becomes weak when variance is large relative to epsilon.
2. What does it keep? The pattern: which entries are above the mean, which below, and in what proportions.
3. What is the role of epsilon here? It breaks exact scale invariance. A group scaled by 3 has variance 9v, and `9v + epsilon` is not `9(v + epsilon)`. When v is large relative to epsilon the break may be small; the row below still changes some six-decimal displays. If v is comparable to epsilon it is large.
4. What about a negative scale? `a<0` flips every sign of `h`. The function is not invariant to that.
5. What kind of object is J? An n-by-n matrix. For the core (before gamma) it is symmetric, so its eigenvectors can be chosen orthogonal and its eigenvalues tell the whole story of what it stretches.
6. What would mislead you? Saying "normalisation makes gradients well behaved". `1/s` can be larger than one: a group with small spread has a large derivative. Hand example 6 in the next section has a factor of 2.
7. What is it not saying? The core spectrum does not describe `diag(gamma) J` automatically. A zero gain removes one output coordinate, but the remaining coordinates may carry all of the core's output directions. For the two-entry `J=(3/16)[[1,−1],[−1,1]]`, both J and `diag(0,1)J` have rank 1. More zero gains can reduce rank; calculate it for the actual gains.

**Why the rank count covers every direction.** If `c≠0`, its entries sum to zero, so `c` and the all-ones vector are nonzero orthogonal vectors. Every input perturbation can be split uniquely into a multiple of `1`, a multiple of c, and a vector perpendicular to both. The last space has dimension `n−2`. J has eigenvalue 0 on the first direction, `epsilon/s³` on the second, and `1/s` on each of the remaining directions. Positive epsilon therefore gives `1+(n−2)=n−1` nonzero eigenvalues. With epsilon zero and nonconstant input, only the last `n−2` remain. At a constant group, `c=0` is not an eigenvector: instead `J=P/sqrt(epsilon)` has eigenvalue 0 on `1` and `1/sqrt(epsilon)` on its entire `(n−1)`-dimensional perpendicular space.

**Can the scale really be recovered?** For the core with known positive epsilon, set `q=mean(h²)`. Since `q=v/(v+epsilon)<1`, multiplication gives `q epsilon = v(1−q)`, hence `v=epsilon q/(1−q)`. Therefore `c=h sqrt(epsilon/(1−q))`: in exact arithmetic h determines the whole centred input. Only the mean is lost. If q is extremely close to 1, rounding makes this recovery sensitive; an exact rank statement is not a promise of stable recovery.

**By hand, every step.** The row `x = (2, 4, 4, 10)` with `epsilon = 0.00001`. Carry exact values through the root and division, then round to the displayed six or eight decimal places.

1. Mean: `(2+4+4+10)/4 = 5`. Centred: `(−3, −1, −1, 5)`. Squares: `(9, 1, 1, 25)`, sum 36, variance `36/4 = 9`, root `sqrt(9.00001) ≈ 3.00000167`. With s kept unrounded, `h ≈ (−0.999999, −0.333333, −0.333333, 1.666666)`, to six places.
2. Shift by 100: `x + 100 = (102, 104, 104, 110)`. Mean 105. Centred: `(−3, −1, −1, 5)`, the same as before. Everything after the centring is therefore the same. `h` is unchanged.
3. Scale by 3: `3x = (6, 12, 12, 30)`. Mean 15, centred `(−9, −3, −3, 15)`, variance `81`, root `sqrt(81.00001) ≈ 9.00000056`, `h ≈ (−1.000000, −0.333333, −0.333333, 1.666667)`. The first and fourth coordinates already differ at six decimal places. The largest absolute change is about `8.23e−7`, because `81 + 0.00001` is not `9·(9 + 0.00001)`.
4. Now a large epsilon, 3, to see the break. Original: root `sqrt(9+3) = sqrt(12) ≈ 3.464102`, `h ≈ (−0.866025, −0.288675, −0.288675, 1.443376)`. Scaled by 3 with the same epsilon: root `sqrt(81+3) = sqrt(84) ≈ 9.165151`, `h ≈ (−0.981981, −0.327327, −0.327327, 1.636634)`. Different.
5. Convert epsilon by `3² = 9`: epsilon 27, root `sqrt(81+27) = sqrt(108) ≈ 10.392305`, `h ≈ (−0.866025, …)`. Recovered. This is the units rule of section 1.

Hand example 5: `x = (1, 2, 3)`, `epsilon = 1/3`. From section 3: `c = (−1, 0, 1)`, `s = 1`, `n = 3`.

6. `I` is the 3-by-3 identity. `11ᵀ/n` is the table with every entry `1/3`. `ccᵀ` has entry `c_i c_j`: rows `(1, 0, −1)`, `(0, 0, 0)`, `(−1, 0, 1)`; divided by `n s² = 3` it has rows `(1/3, 0, −1/3)`, `(0, 0, 0)`, `(−1/3, 0, 1/3)`.
7. Subtract entry by entry. Row 0: `(1 − 1/3 − 1/3, 0 − 1/3 − 0, 0 − 1/3 + 1/3) = (1/3, −1/3, 0)`. Row 1: `(0 − 1/3 − 0, 1 − 1/3 − 0, 0 − 1/3 − 0) = (−1/3, 2/3, −1/3)`. Row 2: `(0 − 1/3 + 1/3, 0 − 1/3 − 0, 1 − 1/3 − 1/3) = (0, −1/3, 1/3)`. Divide by `s = 1`. This is the chapter's J.
8. `J·(1, 1, 1)`: row 0 gives `1/3 − 1/3 + 0 = 0`; row 1 gives `−1/3 + 2/3 − 1/3 = 0`; row 2 gives 0. The all-ones direction is killed. Eigenvalue 0.
9. `J·c` with `c = (−1, 0, 1)`: row 0 gives `−1/3`; row 1 gives `1/3 − 1/3 = 0`; row 2 gives `1/3`. The result is `(−1/3, 0, 1/3) = c/3`, and `epsilon/s³ = 1/3`. Eigenvalue `1/3`.
10. `J·w` with `w = (1, −2, 1)`: row 0 gives `1/3 + 2/3 = 1`; row 1 gives `−1/3 − 4/3 − 1/3 = −2`; row 2 gives `2/3 + 1/3 = 1`. The result is w. Eigenvalue `1/s = 1`. (Check that w is orthogonal to both: `w·1 = 1−2+1 = 0`, `w·c = −1+0+1 = 0`.)
11. Three independent directions, eigenvalues `0, 1/3, 1`. Two are nonzero, so the rank is 2, which is `n−1`.
12. With epsilon exactly zero the middle eigenvalue would be 0 as well and the rank would be `n−2 = 1`: both the mean direction and the "stretch" direction would be lost.

**In Python, line by line.**

<!-- run:NN11-10 -->
```python
import numpy as np
import torch

np.set_printoptions(precision=6, suppress=True)


def core(x, eps):
    c = x - x.mean()
    return c / np.sqrt((c * c).mean() + eps)


x = np.array([2.0, 4.0, 4.0, 10.0])
print("h(x)            eps=1e-5:", core(x, 1e-5))
print("h(x + 100)      eps=1e-5:", core(x + 100.0, 1e-5), " shift: unchanged")
print("h(3 x)          eps=1e-5:", core(3.0 * x, 1e-5), " scale by 3: small change, visible at 6 places")
print("h(x)            eps=3   :", core(x, 3.0))
print("h(3 x)          eps=3   :", core(3.0 * x, 3.0), " scale by 3: changed")
print("h(3 x)          eps=27  :", core(3.0 * x, 27.0), " eps converted by 3 squared: recovered")
print("h(-x)           eps=1e-5:", core(-x, 1e-5), " negative scale: sign flips")

# Hand example 5: the Jacobian and its three special directions.
x5 = np.array([1.0, 2.0, 3.0])
eps5 = 1.0 / 3.0
c = x5 - x5.mean()
s = np.sqrt((c * c).mean() + eps5)
n = 3
J = (np.eye(n) - np.ones((n, n)) / n - np.outer(c, c) / (n * s * s)) / s
print("s =", s)
print("J =\n", J)
print("J @ (1,1,1)  =", J @ np.ones(3) + 0.0)
print("J @ c        =", J @ c, "  (eps / s^3) c =", eps5 / s ** 3 * c)
w = np.array([1.0, -2.0, 1.0])
print("J @ (1,-2,1) =", J @ w, "  w / s =", w / s)
print("eigenvalues  =", np.sort(np.linalg.eigvalsh(J)) + 0.0, "  rank =", np.linalg.matrix_rank(J))

# RMSNorm also has only approximate scale invariance with fixed positive epsilon.
rms = torch.nn.RMSNorm(4, eps=1e-5, dtype=torch.float64)
xt = torch.tensor(x)
by_hand = x / np.sqrt((x * x).mean() + 1e-5)
print("RMSNorm torch  :", rms(xt).detach().numpy())
print("RMSNorm by hand:", by_hand)
print("RMSNorm(x+100) :", rms(xt + 100.0).detach().numpy(), " shift: changed")
print("RMSNorm(3 x)   :", rms(3.0 * xt).detach().numpy(), " scale: unchanged to 6 places")
```

<!-- out:NN11-10 -->
```text
h(x)            eps=1e-5: [-0.999999 -0.333333 -0.333333  1.666666]
h(x + 100)      eps=1e-5: [-0.999999 -0.333333 -0.333333  1.666666]  shift: unchanged
h(3 x)          eps=1e-5: [-1.       -0.333333 -0.333333  1.666667]  scale by 3: small change, visible at 6 places
h(x)            eps=3   : [-0.866025 -0.288675 -0.288675  1.443376]
h(3 x)          eps=3   : [-0.981981 -0.327327 -0.327327  1.636634]  scale by 3: changed
h(3 x)          eps=27  : [-0.866025 -0.288675 -0.288675  1.443376]  eps converted by 3 squared: recovered
h(-x)           eps=1e-5: [ 0.999999  0.333333  0.333333 -1.666666]  negative scale: sign flips
s = 1.0
J =
 [[ 0.333333 -0.333333  0.      ]
 [-0.333333  0.666667 -0.333333]
 [ 0.       -0.333333  0.333333]]
J @ (1,1,1)  = [0. 0. 0.]
J @ c        = [-0.333333  0.        0.333333]   (eps / s^3) c = [-0.333333  0.        0.333333]
J @ (1,-2,1) = [ 1. -2.  1.]   w / s = [ 1. -2.  1.]
eigenvalues  = [0.       0.333333 1.      ]   rank = 2
RMSNorm torch  : [0.342997 0.685994 0.685994 1.714986]
RMSNorm by hand: [0.342997 0.685994 0.685994 1.714986]
RMSNorm(x+100) : [0.971032 0.990072 0.990072 1.047192]  shift: changed
RMSNorm(3 x)   : [0.342997 0.685994 0.685994 1.714986]  scale: unchanged to 6 places
```

- `core(x, eps)` is the normalised group before gamma and beta: centre, divide by `sqrt(mean of squares + eps)`.
- The first seven printed lines are steps 1 to 5 and the negative scale: shift unchanged; scale by 3 changes some six-decimal entries with the small epsilon; changed with `eps=3`; recovered with `eps=27`; signs flipped for `−x`.
- `J = (np.eye(n) - np.ones((n, n)) / n - np.outer(c, c) / (n * s * s)) / s` is the chapter's formula. `np.eye(n)` is the identity, `np.ones((n, n)) / n` is `11ᵀ/n`, and `np.outer(c, c)` is `ccᵀ`. `@` is matrix multiplication.
- `J @ np.ones(3)` prints zeros (the `+ 0.0` only turns a printed `-0.` into `0.`). `J @ c` equals `(eps/s³) c`. `J @ w` equals `w/s`.
- `np.linalg.eigvalsh(J)` returns the eigenvalues of a symmetric matrix: `0, 0.333333, 1`. `np.linalg.matrix_rank(J)` prints 2.
- The last block is RMSNorm, explained next.

RMSNorm, in one careful paragraph. **RMS** means root mean square: square every entry, average, take the root: `RMS(x) = sqrt((1/n) sum_i x_i²)`. RMSNorm (Zhang and Sennrich, 2019) is `y_i = (x_i / RMS(x))·g_i`: divide the group by its RMS and multiply by a learned gain; there is no subtraction of the mean and no shift beta. Compare with the six lines of section 1: delete the line `c = x − mu`, use `x` where `c` stood, and delete beta. PyTorch's `torch.nn.RMSNorm` puts an epsilon inside the root, `sqrt(epsilon + mean(x²))`, as this lesson does. Three consequences follow from the algebra. First, if the group already has mean zero, `mean(x²)` equals the variance and RMSNorm equals layer normalisation (with beta zero); the authors state "When the mean of summed inputs is zero, RMSNorm is exactly equal to LayerNorm". Second, exact positive-scale cancellation holds for the epsilon-zero formula: `RMS(a x) = |a|·RMS(x)`. With fixed positive epsilon the actual denominator is `sqrt(a² mean(x²)+epsilon)`, so cancellation is generally only approximate. For gains 1, `x=(1,1)` and `epsilon=1` give `(1,1)/sqrt(2)`; doubling x gives `(2,2)/sqrt(5)`, a different result. Scaling epsilon by `a²` restores equality for positive a. The last printed line happens to round to the same six-decimal RMSNorm values; it does not prove exact invariance. Third, shift invariance is given up: the line `RMSNorm(x+100)` prints `(0.971, 0.990, 0.990, 1.047)`, nearly the constant vector, where layer normalisation printed the unchanged pattern. In terms of the Jacobian, the all-ones direction is no longer killed. The authors' hypothesis is "that re-centering invariance in LayerNorm is dispensable", and they report "comparable performance against LayerNorm" with running time reduced "by 7%∼64% on different models"; those are their measurements on their tasks, not something this lesson reproduces. The main tutorial meets RMSNorm in [Chapter 12, section 12.4](../../../tutorial/12_after_the_paper.md), and `code/07_modern_blocks.py` line 37 implements it as `x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight`.

**Common mistake.** Quoting "layer normalisation is invariant to the scale of its input" for a real implementation without the condition "when the variance is much larger than epsilon". The snippet shows the failure: with `eps=3` the scaled group gives `−0.981981` where the unscaled gives `−0.866025`. In real networks this matters when activations are tiny, for example right after an initialisation with a very small standard deviation or in half-precision arithmetic with a large epsilon: the normaliser then approximately acts as a centring followed by multiplication by `1/sqrt(epsilon)`, so most input-scale changes pass through. How to notice: print `v/epsilon` for a few groups. The repair is not to shrink epsilon blindly (section 6 shows what a tiny epsilon does to the derivative) but to know the scale of your activations.

**Why a researcher cares.** These invariances are how papers argue about normalisers. Table 1 of the layer normalisation paper lists, for batch, weight and layer normalisation, which re-scalings and re-centrings of weights and data leave the output unchanged, and the RMSNorm paper extends the same table with a row in which only the re-centring entry changes. The rank statement has a direct consequence for the Transformer: the output of a layer normalisation cannot carry information in the direction the normaliser kills, so a post-norm block (section 10) has a Jacobian of rank at most `D−1`.

## 6. Constant, singleton, empty and zero cases

If every input in a group equals k, c=0, v=0 and epsilon>0 gives h=0. Affine output is beta. The core derivative is `J=P/sqrt(epsilon)`, not generally zero. A small nonuniform perturbation changes normalized output to first order even though the value at the constant point is zero.

**Hand example 6.** x=`(7,7,7)`, epsilon=`1/4`, unit gains and g=`(1,2,6)`. Mean(g)=3, so dx=`2(g−3*1)=(-4,-2,6)`. dgamma=0 at this point, while dbeta is the shared-reuse sum of g in the appropriate layout. For one LN group with separate per-feature beta, dbeta is `(1,2,6)`. Constant forward output does not imply a zero input Jacobian.

For a singleton, P=0, so h=0 and input derivative zero for every epsilon>0. Gain derivative is zero; shift derivative can remain nonzero. Dense training BN with B=1 has one singleton per feature; width-one LN has one singleton per row. They can collapse input information while shift still receives training signal. BN inference with frozen statistics is a different map and need not collapse a one-row query.

If epsilon=0, constant groups—including all singleton groups—have a zero denominator and are undefined. Empty groups have no mean and are rejected even with epsilon. Zero entries in a wider nonconstant group are ordinary valid values; “zero input” and “zero variance” are not synonyms.

Our future robust convention is positive finite epsilon and finite nonempty real groups. Mathematical finiteness does not make every float64 square or inverse safe: huge centered values can overflow, tiny epsilon can magnify derivatives, and naive second-moment subtraction can cancel. A later numerical implementation must detect failures, not silently clip a negative computed variance or claim epsilon prevents all numerical errors.

### Step by step: constant groups, groups of one, and the batch of one

This part slows down the four special cases: a constant group, a singleton group, an empty group and a group that merely contains zeros. It produces the classic "batch of one" bug for real.

**Say it aloud.**

- "A constant group": every entry equals the same number k. Then `c = 0` and `v = 0`.
- "A singleton group": a group with one entry, `n = 1`. It is always a constant group.
- `J = P/sqrt(epsilon)` at a constant group: "J equals P over the square root of epsilon", where `P = I − (1/n)11ᵀ` removes the mean. Meaning: "at a constant group the output is zero, but the output's sensitivity to a non-uniform nudge is as large as it can be."
- Do not say "zero input" when you mean "zero variance". The group `(0, 0, 3)` contains zeros and has variance 2. The group `(7, 7, 7)` contains no zero and has variance 0.

**How to think about it.**

1. What is the value at a constant group? `h = 0/sqrt(0 + epsilon) = 0` for every entry. The output is `beta`.
2. What is the derivative there? Not zero. Value and slope are different questions: the function `t ↦ t` has value 0 and slope 1 at `t = 0`. Here the slope is `1/sqrt(epsilon)` in every centred direction. With `epsilon = 0.00001` that is about 316.
3. Why is a singleton worse than a constant group? For `n = 1` the mean-removing matrix `P` is the 1-by-1 matrix `1 − 1/1 = 0`. So value zero and derivative zero: whatever the input, the output is beta, and no gradient reaches the input. The layer has erased its input.
4. Where do singletons occur? Dense training batch normalisation on shape `(1,D)` has one entry per feature group. Layer normalisation with one feature (`D=1`) also has singleton groups. For convolutional or temporal BN, count every pooled axis: `(N,C,L)` has `N·L` entries per channel, so `N=1` alone does not imply a singleton.
5. What does epsilon do here? With `epsilon = 0`, a constant group gives `0/0`, which is undefined. In floating point it gives `nan` ("not a number"), which then spreads to everything it touches.
6. What is still not safe with positive epsilon? A very small epsilon makes `1/sqrt(epsilon)` very large; finite inputs can still overflow when squared. Epsilon prevents one failure, division by zero, and no other.

**By hand, every step.** Hand example 6: `x = (7, 7, 7)`, `epsilon = 1/4`, gains 1, upstream adjoint `g = (1, 2, 6)`.

1. `mu = 21/3 = 7`. `c = (0, 0, 0)`. `v = 0`.
2. `s = sqrt(0 + 1/4) = 1/2`.
3. `h = (0, 0, 0)`. The output is `beta`.
4. With gains 1, `u = g = (1, 2, 6)`. `mean(u) = 9/3 = 3`.
5. `u⊙h = (0, 0, 0)`, so `mean(u⊙h) = 0`. Term 3 vanishes.
6. `dx = (1/s)[u − mean(u)] = 2·(1−3, 2−3, 6−3) = (−4, −2, 6)`.
7. Check: the sum is `−4−2+6 = 0`. And the factor in front is `1/s = 2`, larger than 1: this normalisation amplified the centred gradient.
8. `dgamma_i = g_i h_i = 0` at this point (h is zero), while `dbeta = g = (1, 2, 6)` for separate per-feature shifts.

The batch of one, by hand. Take the single example `(5, −3)` with `gamma = (2, 0.5)`, `beta = (1, −1)`, batch normalisation, `epsilon = 0.00001`.

1. Feature 0's group is the one number 5. Mean 5. Centred value `5 − 5 = 0`. Variance 0. Root `s = sqrt(0.00001) ≈ 0.00316`. `h = 0/s = 0`. Output `2·0 + 1 = 1`.
2. Feature 1's group is the one number −3. Mean −3. Centred 0. `h = 0`. Output `0.5·0 − 1 = −1`.
3. The output is `(1, −1) = beta`.
4. Repeat with the example `(−40, 900)`: the centred values are again 0 and 0, and the output is again `(1, −1)`.
5. Two different inputs, one output. A network with this layer in train mode cannot tell any two single examples apart.

**In Python, line by line.**

<!-- run:NN11-11 -->
```python
import numpy as np
import torch

np.set_printoptions(precision=6, suppress=True)


def group(x, eps):
    c = x - x.mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        return c / np.sqrt((c * c).mean() + eps)


print("constant group (7,7,7), eps=0.25 :", group(np.array([7.0, 7.0, 7.0]), 0.25) + 0.0)
print("constant group (7,7,7), eps=0    :", group(np.array([7.0, 7.0, 7.0]), 0.0))
print("singleton group (7,),   eps=0.25 :", group(np.array([7.0]), 0.25) + 0.0)
print("singleton group (123,), eps=0.25 :", group(np.array([123.0]), 0.25) + 0.0)
print("a group with zeros (0,0,3), eps=1e-5:", group(np.array([0.0, 0.0, 3.0]), 1e-5))

# Hand example 6: the derivative at a constant group is not zero.
g = np.array([1.0, 2.0, 6.0])
eps = 0.25
dx = (g - g.mean()) / np.sqrt(eps)
print("constant group, g =", g, " dx = (g - mean(g)) / sqrt(eps) =", dx)
step = 1e-6
x0 = np.array([7.0, 7.0, 7.0])
fd = [((g * group(x0 + step * e, eps)).sum() - (g * group(x0 - step * e, eps)).sum()) / (2 * step) for e in np.eye(3)]
print("finite differences                               =", np.round(fd, 6))

# The batch of one, in PyTorch.
bn = torch.nn.BatchNorm1d(2)
one = torch.tensor([[5.0, -3.0]])
try:
    bn(one)                                      # train mode is the default
except ValueError as e:
    print("train mode, batch of one ->", type(e).__name__, ":", e)
bn.eval()
print("eval mode, batch of one  ->", bn(one).detach().numpy(), " (running mean 0, running variance 1)")

# The same batch of one through the plain formula: every input gives beta.
beta = np.array([1.0, -1.0])
gamma = np.array([2.0, 0.5])
for row in (np.array([[5.0, -3.0]]), np.array([[-40.0, 900.0]])):
    mu = row.mean(axis=0)
    v = row.var(axis=0)
    print("by hand, batch of one", row.ravel(), "->", gamma * (row - mu) / np.sqrt(v + 1e-5) + beta)

ln = torch.nn.LayerNorm(2)
print("LayerNorm, batch of one  ->", ln(one).detach().numpy())

# One example can still have two entries in its reduction group.
temporal = torch.nn.BatchNorm1d(1, dtype=torch.float64)
two_positions = torch.tensor([[[1.0, 3.0]]], dtype=torch.float64)
print("train mode, shape (1,1,2) ->", temporal(two_positions).detach().numpy())
```

<!-- out:NN11-11 -->
```text
constant group (7,7,7), eps=0.25 : [0. 0. 0.]
constant group (7,7,7), eps=0    : [nan nan nan]
singleton group (7,),   eps=0.25 : [0.]
singleton group (123,), eps=0.25 : [0.]
a group with zeros (0,0,3), eps=1e-5: [-0.707105 -0.707105  1.41421 ]
constant group, g = [1. 2. 6.]  dx = (g - mean(g)) / sqrt(eps) = [-4. -2.  6.]
finite differences                               = [-4. -2.  6.]
train mode, batch of one -> ValueError : Expected more than 1 value per channel when training, got input size torch.Size([1, 2])
eval mode, batch of one  -> [[ 4.999975 -2.999985]]  (running mean 0, running variance 1)
by hand, batch of one [ 5. -3.] -> [[ 1. -1.]]
by hand, batch of one [-40. 900.] -> [[ 1. -1.]]
LayerNorm, batch of one  -> [[ 1. -1.]]
train mode, shape (1,1,2) -> [[[-0.999995  0.999995]]]
```

- `group(x, eps)` is the normalised group. `with np.errstate(divide="ignore", invalid="ignore"):` silences NumPy's warning for `0/0` so that the snippet prints only what we ask for; the `nan` result is still produced.
- Line 1: the constant group with `eps=0.25` gives zeros. Line 2: with `eps=0` it gives `[nan nan nan]`. Lines 3 and 4: singletons give `[0.]`, for the input 7 and for the input 123 alike. Line 5: a group with zeros and nonzero variance is ordinary.
- `dx = (g - g.mean()) / np.sqrt(eps)` is step 6: `[−4, −2, 6]`. The list `fd` is a central-difference check: for each unit vector `e` (the rows of `np.eye(3)`), move the constant input by `±step·e`, evaluate `sum(g * group(...))`, and divide the difference by `2·step`. It prints the same `[−4, −2, 6]`. So the derivative at a constant group really is nonzero.
- `torch.nn.BatchNorm1d(2)` in its default train mode, given one example, raises `ValueError: Expected more than 1 value per channel when training, got input size torch.Size([1, 2])`. PyTorch refuses to compute the degenerate result. The `try`/`except` catches the error and prints it.
- `bn.eval()` switches to evaluation mode, where stored statistics are used (section 7). The same single example now gives `[4.999975, −2.999985]`: `(x − 0)/sqrt(1 + 0.00001)` with the initial stored mean 0 and variance 1.
- The plain-formula loop is steps 1 to 5: both single examples give `[1, −1]`.
- `LayerNorm` accepts a batch of one because its group is the row. Here its values round to `(1, −1)` at six decimal places. The final block shows train-mode BN on shape `(1,1,2)`: one example, two positions per channel, and a nonconstant output.

**Common mistake.** Passing a singleton reduction group to training-mode batch normalisation. It happens without anyone choosing it: a data set of 1001 examples with batch size 100 ends with a batch of 1; a distributed job splits a batch of 8 over 8 devices. PyTorch's `BatchNorm1d` raises the `ValueError` above for a `(1, D)` input in train mode, and that error is the lucky case. The plain formula on a singleton group returns beta, as the two "by hand, batch of one" lines show. Other pooled axes can prevent this collapse. For example, `BatchNorm1d(1)` on input `[[[1,3]]]` has shape `(1,1,2)`: its one group has two entries, and with default epsilon and unit gain its output is approximately `[[[−0.999995,0.999995]]]`. Frozen-statistics eval mode also accepts `(1,D)`; the snippet above demonstrates it. How to notice: log the shape of every batch; test the layer on two different single examples and compare the outputs. The repair: arrange training batches so every BN reduction group has at least two entries, or use a normaliser with suitable groups. Dropping a last singleton is one option. Padding changes the statistics unless it is explicitly handled. For inference, use eval mode with stored statistics.

**Why a researcher cares.** Layer normalisation avoids a dependence on training mini-batch size. Its groups use a single example's features, so it can train with one example if the feature group is suitable. This is useful for sequence models. Generation with one sequence does not itself rule out batch normalisation: frozen-statistics BN inference supports a singleton, as the snippet shows. The relevant differences are training batch dependence, sequence grouping, and the extra inference state in sections 7 and 8.

## 7. Batch dependence and a different inference function

Training BN's statistics depend on every row in its batch. Changing a companion row can change a fixed row's normalized value and derivative. LN groups features within that row, so changing another row does not change the LN core output for the fixed row. This is a property of the normalization primitive; surrounding model operations may introduce other dependencies.

**Hand example 7.** For feature value one, training batches `(1,3)` and `(1,7)` with epsilon=3 give first outputs `−1/2` and `−sqrt(3)/2`. The first input is unchanged; its comparison group changed. LN row `(1,3)` keeps output `(-1/2,1/2)` regardless of another row in the batch.

At BN inference, choose fixed stored mu_run and var_run rather than current-batch reductions:

```text
h_ij = (X_ij-mu_run,j)/sqrt(var_run,j+epsilon).
```

Then each row is independent of its companion rows through this layer. If statistics are held constant, input reverse is simply `dx=g⊙gamma/s_run`, without subtracting group means or variance paths. This is correct for that inference map; using it in training would be a detached-statistics error. Gain/shift still have shared-reuse sums.

With stored mean two and variance one, epsilon three, x=one gives `−1/2` and input derivative `gamma/2`. The training two-entry core has the coupled `(3/16)[[1,-1],[-1,1]]` Jacobian. Mode changes the function; it is not merely a performance flag.

With stored moments fixed, affine inference can be written `y=a⊙x+d`, where `a=gamma/s_run` and `d=beta−gamma⊙mu_run/s_run`. This algebra explains why a fixed-statistics normalizer can sometimes be absorbed into an adjacent affine computation. It does not permit replacing training's batch-context function by a fixed affine map or commuting it through arbitrary nonlinearities. The present packet implements neither folding nor a new inference engine.

A mean training loss with BN is a loss of the entire batch-context function. It need not equal a mean of independent row-function losses at fixed parameters. The ordinary per-example stochastic-gradient interpretation from an unnormalized model therefore needs revisiting rather than being transferred by name. Validation/test evaluation should use frozen training-derived state under the proposed local protocol. Updating state from held rows, or using their batch statistics, changes both the predictor and its independence premises.

### Step by step: train mode, evaluation mode, and statistics that leak between examples

This part slows down the batch dependence of training-mode batch normalisation, Hand example 7, the inference formula with stored statistics, and the affine form `y = a⊙x + d`. It produces two classic bugs for real: an example's output changing because of its batch-mates, and a test set evaluated in train mode.

Words first. These BN mode statements use PyTorch's default `track_running_stats=True`. With `False`, BN uses current-batch statistics in eval mode too; `.eval()` alone then does not remove batch dependence.

- **Training** is the phase in which parameters are updated. **Inference** (or **evaluation**) is the phase in which a finished or frozen model is used to make predictions and nothing is updated.
- A PyTorch module has a flag, `module.training`. `module.train()` sets it to `True` (**train mode**) and `module.eval()` sets it to `False` (**eval mode**). The flag does not train or evaluate anything by itself; it only tells layers whose behaviour differs between the two phases which behaviour to use. Batch normalisation and dropout (NN10) are such layers.
- In train mode, `BatchNorm1d` normalises with the mean and variance of the current batch. In eval mode it normalises with two stored vectors, the **running mean** `mu_run` and the **running variance** `var_run`, which were collected during training (section 8 shows how).

**Say it aloud.**

- `h_ij = (X_ij − mu_run,j)/sqrt(var_run,j + epsilon)`. Symbols: "h i j equals X i j minus the running mean of feature j, over the square root of the running variance of feature j plus epsilon." Meaning: "at inference, compare each entry with stored numbers, not with its batch-mates."
- `y = a⊙x + d` with `a = gamma/s_run` and `d = beta − gamma⊙mu_run/s_run`: "with frozen statistics the whole layer is one multiplication and one addition per feature."
- "The statistics leak between examples": in train mode, example 0's output is a function of examples 1 and 2 as well.
- Do not say "eval mode is the same computation, only faster". It is a different function of the input.

**How to think about it.**

1. Is the output for one example a function of that example alone? For LN: yes, always. For BN in eval mode: yes. For BN in train mode: no. It is a function of the whole batch.
2. What follows for the loss? With BN in train mode, the loss of a batch is not a sum of independent per-example losses. Shuffling which examples share a batch can change an example's loss; unchanged statistics or other symmetries can leave it unchanged.
3. What follows for the gradient? `∂(output of example 0)/∂(input of example 2)` can be nonzero. Individual cross-example entries can also cancel: Hand example 5 has `J[0,2]=−1/3+1/3=0`. The claim is structural coupling, not that every entry is nonzero at every input. In section 3's terms, the Jacobian couples the examples of a column.
4. Why have two modes at all? At inference we want "the output to depend only on the input, deterministically" (Ioffe and Szegedy, section 3.1): a prediction for one user must not depend on which other requests arrived in the same batch.
5. What is the cost of two modes? The model you train and the model you deploy are two different functions that share parameters. Every evaluation must make sure it runs the intended one.
6. What would break it? Evaluating in train mode. The numbers still look reasonable, which is why the bug survives.
7. What is it not saying? The affine form does not mean BN is "just an affine layer" during training; it holds only when the statistics are frozen.

**By hand, every step.** Hand example 7: one feature, `epsilon = 3`, the value 1 in two different batches of two.

1. Batch `(1, 3)`: mean 2, centred `(−1, 1)`, variance 1, `s = sqrt(1+3) = 2`. Output for the value 1: `−1/2`.
2. Batch `(1, 7)`: mean 4, centred `(−3, 3)`, variance `(9+9)/2 = 9`, `s = sqrt(9+3) = sqrt(12) = 2·sqrt(3)`. Output for the value 1: `−3/(2·sqrt(3)) = −sqrt(3)/2 ≈ −0.8660254`.
3. The input 1 did not change. Its output moved from `−0.5` to `−0.866` because its companion changed.
4. Layer normalisation of the row `(1, 3)` gives `(−1/2, 1/2)` (Hand example 1) whatever the other rows are: no other row enters the calculation.
5. Inference with stored mean 2 and stored variance 1: `(1 − 2)/sqrt(1 + 3) = −1/2`, for every companion.

The same on this lesson's table. Batch A is `[[1, 4], [3, 2], [5, 9]]`. Batch B replaces only the third example by `(50, −9)`.

6. Feature 0 in batch A: `(1, 3, 5)`, output for example 0 is `−1.224743` (section 1).
7. Feature 0 in batch B: `(1, 3, 50)`. Mean `54/3 = 18`. Centred `(−17, −15, 32)`. Squares `(289, 225, 1024)`, sum 1538, variance `512.6667`, root `22.642`. Output for example 0: `−17/sqrt(1538/3+0.00001) ≈ −0.750812`.
8. Feature 1 in batch B: `(4, 2, −9)`. Mean `−1`. Centred `(5, 3, −8)`. Squares `(25, 9, 64)`, sum 98, variance `32.6667`, root `5.71548`. Output for example 0: `5/sqrt(98/3+0.00001) ≈ 0.874818`. In batch A it was `−0.339683`: the sign changed.
9. Example 0's input is `(1, 4)` in both batches. Its normalised output is `(−1.224743, −0.339683)` in A and `(−0.750812, 0.874818)` in B.

The affine form, derived. Start from `y = gamma·(x − mu_run)/s_run + beta` with `s_run = sqrt(var_run + epsilon)`.

10. Distribute the division: `y = (gamma/s_run)·x − gamma·mu_run/s_run + beta`. (Distributive law.)
11. Name the two constants: `a = gamma/s_run` and `d = beta − gamma·mu_run/s_run`. Then `y = a·x + d`.
12. Its derivative with respect to x is `a`: no mean term, no variance term. In section 3's formula only term 1 remains, and that is correct here because the statistics really are constants.

**In Python, line by line.**

<!-- run:NN11-12 -->
```python
import numpy as np
import torch

np.set_printoptions(precision=6, suppress=True)
eps = 1e-5
A = torch.tensor([[1.0, 4.0], [3.0, 2.0], [5.0, 9.0]], dtype=torch.float64)
B = A.clone()
B[2] = torch.tensor([50.0, -9.0])                # only example 2 (the third row) is changed

bn = torch.nn.BatchNorm1d(2, eps=eps, dtype=torch.float64)
ln = torch.nn.LayerNorm(2, eps=eps, dtype=torch.float64)

print("output for example 0, whose input (1, 4) is the same in both batches")
print("  batch norm, train mode, batch A:", bn(A)[0].detach().numpy())
print("  batch norm, train mode, batch B:", bn(B)[0].detach().numpy())
print("  layer norm,             batch A:", ln(A)[0].detach().numpy())
print("  layer norm,             batch B:", ln(B)[0].detach().numpy())
bn.eval()
print("  batch norm, eval mode,  batch A:", bn(A)[0].detach().numpy())
print("  batch norm, eval mode,  batch B:", bn(B)[0].detach().numpy())

# The leak as a derivative: how does the output of example 0 move when the input of example 2 moves?
bn.train()
for name, layer in (("batch norm, train", bn), ("layer norm       ", ln)):
    X = A.clone().requires_grad_(True)
    out = layer(X)[0, 0]                         # one number: feature 0 of example 0
    (grad,) = torch.autograd.grad(out, X)
    print(name, ": d out[0,0] / d X =", grad.numpy().round(6).tolist())
bn.eval()
X = A.clone().requires_grad_(True)
(grad,) = torch.autograd.grad(bn(X)[0, 0], X)
print("batch norm, eval  : d out[0,0] / d X =", grad.numpy().round(6).tolist())

# Hand example 7 of the chapter: batches (1, 3) and (1, 7), eps = 3.
for batch in ([1.0, 3.0], [1.0, 7.0]):
    x = np.array(batch)
    c = x - x.mean()
    print("batch", batch, "-> output for the value 1:", f"{(c / np.sqrt((c * c).mean() + 3.0))[0]:.8f}")
print("-sqrt(3)/2 =", f"{-np.sqrt(3) / 2:.8f}")
```

<!-- out:NN11-12 -->
```text
output for example 0, whose input (1, 4) is the same in both batches
  batch norm, train mode, batch A: [-1.224743 -0.339683]
  batch norm, train mode, batch B: [-0.750812  0.874818]
  layer norm,             batch A: [-0.999998  0.999998]
  layer norm,             batch B: [-0.999998  0.999998]
  batch norm, eval mode,  batch A: [-0.121099  1.391548]
  batch norm, eval mode,  batch B: [-0.121099  1.391548]
batch norm, train : d out[0,0] / d X = [[0.102063, 0.0], [-0.204124, 0.0], [0.102061, 0.0]]
layer norm        : d out[0,0] / d X = [[1e-06, -1e-06], [0.0, 0.0], [0.0, 0.0]]
batch norm, eval  : d out[0,0] / d X = [[0.118961, 0.0], [0.0, 0.0], [0.0, 0.0]]
batch [1.0, 3.0] -> output for the value 1: -0.50000000
batch [1.0, 7.0] -> output for the value 1: -0.86602540
-sqrt(3)/2 = -0.86602540
```

- `B = A.clone()` copies the tensor; `B[2] = ...` overwrites the third row only.
- A new `BatchNorm1d` is in train mode. `bn(A)[0]` is the output row for example 0. The first two printed rows are steps 6 to 9: `[−1.224743, −0.339683]` and `[−0.750812, 0.874818]`.
- `LayerNorm` gives the same row for example 0 in both batches.
- `bn.eval()` switches to stored statistics. Both batches give `[−0.121099, 1.391548]` for example 0. (These particular numbers come from the running statistics after the two train-mode calls above; section 8 explains the update.)
- The second block asks for a derivative. `layer(X)[0, 0]` is one number, feature 0 of example 0. `torch.autograd.grad(out, X)` returns its derivative with respect to all six inputs, as a 3-by-2 table.
- For BN in train mode the first column is `[0.102063, −0.204124, 0.102061]`: the output of example 0 changes when the inputs of examples 1 and 2 change. The entry `−0.204124` is larger in size than example 0's own `0.102063`. That is the leak, measured.
- For LN, only row 0 is nonzero (and tiny here, because with `D=2` and variance much larger than epsilon the output is close to `±1`). For BN in eval mode only the entry `[0, 0]` is nonzero: `0.118961`, the constant `a` of step 11.
- The last block is Hand example 7: `−0.5` and `−0.86602540 ≈ −sqrt(3)/2`.

**Picture.**

![A graph of the normalised output for a fixed example with value 1 against the value t of its one batch-mate, from minus 6 to 10. A solid S-shaped curve for batch normalisation in train mode falls from about 0.9 through 0 at t equal to 1 to about minus 0.93, with marked points at t equal to 3 (output minus one half) and t equal to 7 (output minus 0.866). A dashed flat line at minus one half for batch normalisation in eval mode, and a dotted flat line slightly below it for layer normalisation.](../../figures/NN11_batch_dependence.png)

The horizontal axis is not the example's own value. It is the value `t` of the other example in a batch of two; the example we are watching always holds the value 1. The solid curve is train-mode batch normalisation: the answer for the fixed example slides from `+0.9` to `−0.93` as its companion moves, and passes through 0 where the companion equals 1 (a constant group). The two dots are Hand example 7. The dashed line (eval mode with stored mean 2 and variance 1) and the dotted line (layer normalisation of the row `(1, 3)`) are flat: they do not depend on the companion. The dotted line is drawn slightly lower only so that both flat lines are visible; both are at `−1/2`. Conclude: in train mode the "meaning" of an activation of 1 is relative to whoever else is in the batch.

**Common mistake.** Evaluating in train mode. The snippet below builds the situation where it hurts most. A feature separates two classes: class 0 has values around 8, class 1 around 12. A `BatchNorm1d` layer sees 40 mixed training batches and stores a running mean near 10. The classifier is "class 1 if the normalised feature is positive". The test set is stored sorted by class, as many files are.

<!-- run:NN11-13 -->
```python
import numpy as np
import torch

rng = np.random.default_rng(0)
# Two classes that differ only in the mean of one feature: class 0 around -2, class 1 around +2.
labels_train = rng.integers(0, 2, size=2000)
x_train = (rng.standard_normal(2000) + 4.0 * labels_train - 2.0 + 10.0).reshape(-1, 1)   # centred at 10
labels_test = np.repeat([0, 1], 100)             # the test set is stored sorted by class
x_test = (rng.standard_normal(200) + 4.0 * labels_test - 2.0 + 10.0).reshape(-1, 1)

bn = torch.nn.BatchNorm1d(1, dtype=torch.float64)
bn.train()
with torch.no_grad():
    for start in range(0, 2000, 50):             # 40 training batches of 50 mixed examples
        bn(torch.tensor(x_train[start:start + 50]))
print("running mean", f"{bn.running_mean.item():.4f}", " running variance", f"{bn.running_var.item():.4f}",
      " batches seen", bn.num_batches_tracked.item())


def accuracy(batch_size):
    """Classify by the sign of the normalised feature; return accuracy on the sorted test set."""
    correct = 0
    with torch.no_grad():
        for start in range(0, 200, batch_size):
            out = bn(torch.tensor(x_test[start:start + batch_size])).numpy().ravel()
            correct += int(((out > 0).astype(int) == labels_test[start:start + batch_size]).sum())
    return correct / 200


above = [int((batch > batch.mean()).sum()) for batch in np.split(x_test.ravel(), 2)]
print("above each class mean:", above, " correct:", 100 - above[0] + above[1])

saved = {k: v.clone() for k, v in bn.state_dict().items()}
for mode in ("eval", "train"):
    for batch_size in (200, 100, 20):
        bn.load_state_dict(saved)
        bn.train(mode == "train")
        acc = accuracy(batch_size)
        print(f"{mode:5s} mode, test batches of {batch_size:3d}: accuracy {acc:.3f}"
              f"   running mean afterwards {bn.running_mean.item():.4f}")

# With frozen statistics the layer is one affine map a * x + d.
bn.load_state_dict(saved)
bn.eval()
a = (bn.weight / torch.sqrt(bn.running_var + bn.eps)).item()
d = (bn.bias - bn.weight * bn.running_mean / torch.sqrt(bn.running_var + bn.eps)).item()
x = torch.tensor([[9.0], [12.5]], dtype=torch.float64)
print("eval output      :", bn(x).detach().numpy().ravel().round(6).tolist())
print("a * x + d        :", (a * x + d).numpy().ravel().round(6).tolist(), f"  a = {a:.6f}, d = {d:.6f}")
```

<!-- out:NN11-13 -->
```text
running mean 9.8935  running variance 4.9958  batches seen 40
above each class mean: [55, 54]  correct: 99
eval  mode, test batches of 200: accuracy 0.950   running mean afterwards 9.8935
eval  mode, test batches of 100: accuracy 0.950   running mean afterwards 9.8935
eval  mode, test batches of  20: accuracy 0.950   running mean afterwards 9.8935
train mode, test batches of 200: accuracy 0.935   running mean afterwards 9.9062
train mode, test batches of 100: accuracy 0.495   running mean afterwards 9.9375
train mode, test batches of  20: accuracy 0.490   running mean afterwards 10.3111
eval output      : [-0.399766, 1.166133]
a * x + d        : [-0.399766, 1.166133]   a = 0.447400, d = -4.426364
```

- The first lines build 2000 training values and 200 test values. `np.repeat([0, 1], 100)` makes the test labels: 100 zeros, then 100 ones.
- The extra count line reports 55 and 54 entries above the two class means, giving 99 correct predictions for one-class batches.
- The training loop only calls `bn(...)` in train mode, which updates the running statistics. They end at mean `9.8935` and variance `4.9958`, after 40 batches.
- `accuracy(batch_size)` walks through the sorted test set in batches and counts correct signs.
- `saved = {...}` copies the layer's state; `bn.load_state_dict(saved)` restores it before each experiment, so that each row starts from the same state. `bn.train(mode == "train")` sets train mode when its argument is `True` and eval mode when it is `False`.
- Eval mode: accuracy `0.950` for every batch size, and the running mean stays `9.8935`. The prediction for an example does not depend on how the test set is cut into batches.
- Train mode with one batch of 200 (both classes together): `0.935`. Close, by luck: the batch mean of a balanced batch is near the stored mean.
- Train mode with batches of 100: `0.495`. Each batch holds one class only. The batch mean is that class's mean, but a mean need not split a batch in half. Here 55 values of class 0 and 54 of class 1 lie above their respective means. The correct count is `(100−55)+54=99`, giving `99/200=0.495`. For a simpler counterexample, `(0,0,9)` has mean 3 and only one of its three values above it. The class information was in the mean, and the mean was subtracted. Batches of 20: `0.490`.
- The last column is the second half of the bug: evaluating in train mode also **changed the stored state** (`9.9062`, `9.9375`, `10.3111`). Test data has now leaked into the model's statistics, and later evaluations will differ from earlier ones.
- The final lines check the affine form with unrounded coefficients: `a ≈ 0.447400`, `d ≈ −4.426364`. The two outputs agree at the displayed six-decimal precision, `[−0.399766, 1.166133]`.

How to notice: evaluate the same test set with two different batch sizes, or in two different orders. A change is a diagnostic clue, not a unique diagnosis of batch statistics. Dropout, numerical rounding, or incorrect aggregation can also change a metric. For example, per-example losses `(0,0,6)` average to 2, but equally averaging the two batch means for batches `(0,0)` and `(6)` gives 3. Compare per-example outputs, check child modules' mode flags and BN buffers, disable stochastic layers, and aggregate metric totals with their sample counts. Call `model.eval()` before evaluation and `model.train()` before training resumes. Also check `track_running_stats`: BN configured with `False` still uses batch statistics in eval mode.

**Why a researcher cares.** This is the second reason the Transformer uses layer normalisation: there is no second mode to forget. The PyTorch documentation says of `LayerNorm`: "This layer uses statistics computed from input data in both training and evaluation modes", and the layer normalisation paper says it "performs exactly the same computation at training and test times". In a Transformer the batch dependence would be worse than in the snippet: sentences in a batch have different lengths and are padded, and a decoder at generation time sees one growing sequence, so current-batch statistics can mix padding and other sentences unless the grouping handles them. Frozen-statistics BN inference avoids that particular dependence, at the cost of relying on its stored estimates. The remaining difference between train and eval mode in `code/transformer.py` is dropout (line 137), not normalisation. More generally, any claim of the form "model A beats model B by 0.3 points" is only as good as the evaluation protocol, and any dependence on how evaluation examples are batched needs an explicit explanation.

## 8. State convention: forward divisor versus running estimator

Divisor-n group variance defines the forward function. Under iid sampling from one fixed law with finite variance, its expectation is `(n−1)/n` times population variance. Multiplying by n/(n−1) for n>1 yields the usual unbiased sample-variance statistic. Neither label means that replacing the forward divisor is an equivalent normalization; it changes outputs and derivatives.

The [BN primary inference discussion](https://proceedings.mlr.press/v37/ioffe15.pdf#page=4) distinguishes minibatch forward variance from a corrected population estimate. Running-state details remain explicit local conventions here. We propose, only for a later stateful mechanism implementation:

```text
rho = fraction of old state retained, 0<=rho<1;
mu_proposed = rho*mu_old + (1-rho)*mu_batch;
var_proposed = rho*var_old + (1-rho)*(B/(B-1))*v_batch;
count_proposed = count_old+1.
```

Initial mean is zero, variance one and count zero. Stateful training updates require B>=2; reject a singleton update before any mutation. The singleton functional forward remains defined. Inference requires count>=1 and uses frozen stored statistics. No bias correction, adaptive calibration or held-out update is silently added. Rho is old-statistic retention, not optimizer momentum; libraries can define oppositely named coefficients or different estimators. The [NumPy variance API](https://numpy.org/doc/stable/reference/generated/numpy.var.html) documents ddof rather than deciding our model semantics.

**Hand example 8.** Set rho=1/2. Batch `(1,3)` has mean two, divisor-two variance one and corrected variance two. From `(mu,var,count)=(0,1,0)`, proposed state is `(1,3/2,1)`. Batch `(5,9)` has mean seven, divisor-two variance four, corrected variance eight; next state is `(4,19/4,2)`. With inference epsilon 1/2, input five normalizes to `2/sqrt(21)`. Tracking uncorrected forward variances instead would give stored variance 5/2 and output `1/sqrt(3)`, a different declared convention.

EMA values mix earlier activation distributions as model parameters change; do not claim they exactly equal a current population mean/variance or are unbiased for a drifting law. Group/sample estimator arithmetic and online tracking are separate claims.

Propose new buffers without mutating them during forward. Commit them only with an accepted training transition, alongside optimizer, parameters and sampler state. Diagnostics/inference never advance count. A rejected gradient/update retains proposed observations and last committed state separately. Exact continuation needs per-layer means/variances/counts, rho/epsilon/mode conventions and affine layout, in addition to the existing optimizer/sampler state. This is a proposed transaction contract, not a new NN09 API.

<!-- Proposed mechanism placement: batch context and running-state modes, after section 8. -->

### Step by step: the state batch normalisation carries, updated twice by hand

**Two state contracts.** The paragraph above proposes a future transaction: calculate candidate buffers, then commit them only if the training transition is accepted. The PyTorch examples below use a different contract: a train-mode forward call updates running buffers immediately, even without backward or an optimiser step. A later rejected gradient does not undo that update. Matching PyTorch's EMA arithmetic therefore does not implement the proposed transaction. To obtain that contract, stage buffer changes or restore a saved state on rejection; these teaching classes do neither.

This part slows down the two variance conventions (divisor n for the forward pass, corrected for the stored estimate), the update rule with retention `rho`, Hand example 8, and the custody rules for the stored numbers. It performs two updates by hand on this lesson's table and matches `torch.nn.BatchNorm1d` digit for digit.

Words first.

- **State** is anything a layer remembers from one call to the next that is not a trained parameter. Gamma and beta are **parameters**: the optimiser changes them using gradients. The running mean and running variance are state: the forward pass itself overwrites them, and no gradient is involved. PyTorch calls such tensors **buffers**.
- An **exponential moving average** (EMA) is a running summary that, at each step, keeps a fraction of its old value and mixes in a fraction of the new observation: `new = rho·old + (1 − rho)·observation`. Old observations fade by a factor rho at every step.
- An **estimator** is a rule that turns a sample into a guess of an unknown quantity. It is **unbiased** if its average over many samples equals the quantity. Dividing the sum of squared deviations by `n−1` gives an unbiased estimator of a population variance; dividing by n gives one that is too small on average by the factor `(n−1)/n` (lesson 055 and the probability lessons).

**Say it aloud.**

- `mu_proposed = rho·mu_old + (1 − rho)·mu_batch`. Symbols: "the proposed mean equals rho times the old mean, plus one minus rho, times the batch mean." Meaning: "keep the fraction rho of what you remembered, and replace the rest by what you just saw."
- `var_proposed = rho·var_old + (1 − rho)·(B/(B−1))·v_batch`. "…plus one minus rho times B over B minus one times the batch variance." The factor `B/(B−1)` converts the divisor-B variance into the divisor-`(B−1)` variance: `(B/(B−1))·(1/B)·sum = (1/(B−1))·sum`.
- PyTorch writes the same rule as `x_new = (1 − momentum)·x_old + momentum·x_observed`, with `momentum = 0.1` by default. So **PyTorch's momentum is `1 − rho`**: it is the weight of the new observation. Say "momentum zero point one means keep ninety per cent". Do not carry over the meaning of "momentum" from optimisers, where 0.9 is typical and means the opposite thing; the documentation itself warns: "This momentum argument is different from one used in optimizer classes and the conventional notion of momentum."

**How to think about it.**

1. Why store anything? Because eval mode needs a mean and a variance that do not come from the current batch (section 7).
2. Where do the stored values start? PyTorch: running mean 0, running variance 1, and a counter `num_batches_tracked` at 0. With these, an untrained layer in eval mode is almost the identity: `(x − 0)/sqrt(1 + epsilon)`.
3. Which variance observation enters the running update? The corrected one (divisor `B−1`); the buffer stores its moving average with earlier state. Which variance normalises the current batch? The plain one (divisor B). Section 2's feature 0 uses `8/3 ≈ 2.6667` in the forward pass. Its corrected observation is `8/(3−1)=4`, and its first stored running variance is `0.9·1+0.1·4=1.3`.
4. When is the state updated? At every forward call in train mode, including a call made "just to look". Never in eval mode.
5. How fast does the state forget its starting value? After k updates the starting value has weight `rho^k`. With `rho = 0.9`: after 2 updates `0.81`, after 22 updates about `0.1`, after 44 about `0.01`. The initial contribution is largest at the first few steps; it is about `0.349` after 10 updates and `0.122` after 20. This weight alone does not say how close the current state is to 0 or 1.
6. What can go wrong? (a) Evaluating before the state has caught up. (b) Updating the state with data it should not see (section 7). (c) Saving the parameters without the buffers, then loading: gamma and beta are restored, the statistics are back at 0 and 1.
7. What is it not saying? The stored values are not "the true mean and variance of the activations". They mix statistics from earlier steps, when the weights were different.

**By hand, every step.** PyTorch's convention: momentum `0.1`, so `rho = 0.9`. Start: `run_mean = (0, 0)`, `run_var = (1, 1)`.

Update 1, with the batch `X1 = [[1, 4], [3, 2], [5, 9]]`, `B = 3`.

1. Batch means: `(3, 5)` (section 2).
2. Divisor-B variances: `(8/3, 26/3)`. These normalise this batch.
3. Corrected variances: multiply by `B/(B−1) = 3/2`: `(8/3·3/2, 26/3·3/2) = (4, 13)`. Equivalently, sums of squares 8 and 26 divided by 2.
4. New running mean: `0.9·(0, 0) + 0.1·(3, 5) = (0.3, 0.5)`.
5. New running variance: `0.9·(1, 1) + 0.1·(4, 13) = (0.9 + 0.4, 0.9 + 1.3) = (1.3, 2.2)`.
6. Counter: 1.

Update 2, with the batch `X2 = [[2, 0], [4, 4], [9, 2]]`.

7. Feature 0 is `(2, 4, 9)`: sum 15, mean 5, centred `(−3, −1, 4)`, squares `(9, 1, 16)`, sum 26. Divisor-3 variance `26/3`; corrected `26/2 = 13`.
8. Feature 1 is `(0, 4, 2)`: sum 6, mean 2, centred `(−2, 2, 0)`, squares `(4, 4, 0)`, sum 8. Divisor-3 variance `8/3`; corrected `8/2 = 4`.
9. New running mean: `0.9·(0.3, 0.5) + 0.1·(5, 2) = (0.27 + 0.5, 0.45 + 0.2) = (0.77, 0.65)`.
10. New running variance: `0.9·(1.3, 2.2) + 0.1·(13, 4) = (1.17 + 1.3, 1.98 + 0.4) = (2.47, 2.38)`.
11. Counter: 2.

Use the state. In eval mode, the value 1 of example 0, feature 0, with gamma 1 and beta 0:

12. `(1 − 0.77)/sqrt(2.47 + 0.00001) = 0.23/sqrt(2.47001) ≈ 0.146345`.
13. In train mode the same entry gave `−1.224743`. After two updates the two modes disagree completely, because the state still carries `0.81` of its starting values: `0.77` is far from the batch means 3 and 5.

Hand example 8 of the chapter: one feature, `rho = 1/2`.

14. Batch `(1, 3)`: mean 2; divisor-2 variance 1; corrected `1·2/1 = 2`. State from `(0, 1)`: mean `(1/2)·0 + (1/2)·2 = 1`; variance `(1/2)·1 + (1/2)·2 = 3/2`.
15. Batch `(5, 9)`: mean 7; centred `(−2, 2)`; divisor-2 variance 4; corrected 8. Mean `(1/2)·1 + (1/2)·7 = 4`; variance `(1/2)(3/2) + (1/2)·8 = 3/4 + 4 = 19/4`.
16. Inference on 5 with `epsilon = 1/2`: `(5 − 4)/sqrt(19/4 + 2/4) = 1/sqrt(21/4) = 2/sqrt(21) ≈ 0.43643578`, rounded to eight places.
17. The other convention, for comparison: store the uncorrected variances 1 and 4. First update: `(1/2)·1 + (1/2)·1 = 1`. Second update: `(1/2)·1 + (1/2)·4 = 5/2`. Inference on 5: `(5 − 4)/sqrt(5/2 + 1/2) = 1/sqrt(3) ≈ 0.577`. A different convention gives a different model from the same data.

**In Python, line by line.**

<!-- run:NN11-14 -->
```python
import numpy as np
import torch

np.set_printoptions(precision=6, suppress=True)
X1 = np.array([[1.0, 4.0], [3.0, 2.0], [5.0, 9.0]])
X2 = np.array([[2.0, 0.0], [4.0, 4.0], [9.0, 2.0]])
momentum = 0.1

# By hand: start at mean 0 and variance 1, then two updates.
run_mean = np.zeros(2)
run_var = np.ones(2)
for step, X in enumerate((X1, X2), start=1):
    B = X.shape[0]
    batch_mean = X.mean(axis=0)
    batch_var_biased = X.var(axis=0, ddof=0)             # used to normalise this batch
    batch_var_unbiased = X.var(axis=0, ddof=1)           # observation for EMA: biased * B / (B - 1)
    run_mean = (1 - momentum) * run_mean + momentum * batch_mean
    run_var = (1 - momentum) * run_var + momentum * batch_var_unbiased
    print(f"update {step}: batch mean {batch_mean}  biased var {batch_var_biased}  unbiased var {batch_var_unbiased}")
    print(f"          running mean {run_mean}  running var {run_var}")

bn = torch.nn.BatchNorm1d(2, momentum=momentum, dtype=torch.float64)
print("torch start :", bn.running_mean.numpy(), bn.running_var.numpy(), int(bn.num_batches_tracked))
bn(torch.tensor(X1))
print("torch after 1:", bn.running_mean.numpy(), bn.running_var.numpy(), int(bn.num_batches_tracked))
bn(torch.tensor(X2))
print("torch after 2:", bn.running_mean.numpy(), bn.running_var.numpy(), int(bn.num_batches_tracked))

bn.eval()
before = bn.running_mean.clone()
out = bn(torch.tensor(X1))
print("eval mode output for X1:\n", out.detach().numpy())
print("eval mode changed the state:", not torch.equal(before, bn.running_mean), " batches counted:", int(bn.num_batches_tracked))
print("by hand, (x - 0.77) / sqrt(2.47 + 1e-5) for x = 1:", f"{(1 - 0.77) / np.sqrt(2.47 + 1e-5):.6f}")
print("state_dict keys:", list(bn.state_dict().keys()))
print("parameters (trained by the optimiser):", [name for name, _ in bn.named_parameters()])
print("buffers (state, not trained)         :", [name for name, _ in bn.named_buffers()])

# Hand example 8 of the chapter: retention rho = 1/2 is momentum = 1 - rho = 1/2 here.
b8 = torch.nn.BatchNorm1d(1, momentum=0.5, dtype=torch.float64)
b8(torch.tensor([[1.0], [3.0]], dtype=torch.float64))
print("example 8 after batch (1,3):", b8.running_mean.item(), b8.running_var.item())
b8(torch.tensor([[5.0], [9.0]], dtype=torch.float64))
print("example 8 after batch (5,9):", b8.running_mean.item(), b8.running_var.item(), " 19/4 =", 19 / 4)
b8.eval()
b8.eps = 0.5
print("inference on x = 5:", f"{b8(torch.tensor([[5.0]], dtype=torch.float64)).item():.8f}", "  2/sqrt(21) =", f"{2 / np.sqrt(21):.8f}")
```

<!-- out:NN11-14 -->
```text
update 1: batch mean [3. 5.]  biased var [2.666667 8.666667]  unbiased var [ 4. 13.]
          running mean [0.3 0.5]  running var [1.3 2.2]
update 2: batch mean [5. 2.]  biased var [8.666667 2.666667]  unbiased var [13.  4.]
          running mean [0.77 0.65]  running var [2.47 2.38]
torch start : [0. 0.] [1. 1.] 0
torch after 1: [0.3 0.5] [1.3 2.2] 1
torch after 2: [0.77 0.65] [2.47 2.38] 2
eval mode output for X1:
 [[0.146345 2.171478]
 [1.418912 0.875073]
 [2.691479 5.41249 ]]
eval mode changed the state: False  batches counted: 2
by hand, (x - 0.77) / sqrt(2.47 + 1e-5) for x = 1: 0.146345
state_dict keys: ['weight', 'bias', 'running_mean', 'running_var', 'num_batches_tracked']
parameters (trained by the optimiser): ['weight', 'bias']
buffers (state, not trained)         : ['running_mean', 'running_var', 'num_batches_tracked']
example 8 after batch (1,3): 1.0 1.5
example 8 after batch (5,9): 4.0 4.75  19/4 = 4.75
inference on x = 5: 0.43643578   2/sqrt(21) = 0.43643578
```

- The loop is steps 1 to 11. `X.var(axis=0, ddof=0)` is the divisor-B variance; `X.var(axis=0, ddof=1)` is the corrected one. The two update lines are the EMA rule. The printed running values are `[0.3 0.5]`, `[1.3 2.2]`, then `[0.77 0.65]`, `[2.47 2.38]`.
- `torch.nn.BatchNorm1d(2, momentum=momentum, ...)` starts at `[0. 0.] [1. 1.] 0`. Each call `bn(torch.tensor(X1))` in train mode updates the buffers. After two calls PyTorch holds exactly the hand values, and the counter is 2. The PyTorch documentation states both facts used here: batch statistics in training use the biased estimator, and "the value stored in the moving average of the variance is calculated via the unbiased estimator".
- `bn.eval()` then `bn(torch.tensor(X1))`: the output uses the stored state. Its top-left entry `0.146345` is step 12. The next line confirms that eval mode did not change the state and did not advance the counter.
- `bn.state_dict().keys()` lists five entries. `named_parameters()` lists two (`weight`, `bias`); `named_buffers()` lists three (`running_mean`, `running_var`, `num_batches_tracked`). A checkpoint that saves only parameters loses the last three.
- The final block is Hand example 8 with `momentum = 0.5`: state `(1.0, 1.5)`, then `(4.0, 4.75)`, and inference `0.43643578 ≈ 2/sqrt(21)`. The EMA arithmetic agrees with the proposed convention, including the corrected variance. PyTorch still commits during forward, unlike the proposed transaction.

**Picture.**

![Two panels over 60 training batches. Left: the running mean starting at 0 and approaching the population mean 3, a smooth solid line with round markers for momentum 0.1 that needs about 30 batches, and a jagged dashed line with square markers for momentum 0.5 that arrives within 5 batches and then fluctuates between 2 and 4. Right: the running variance starting at 1 and approaching the population variance 4, with the same two lines; the momentum 0.5 line swings between 2 and 8.](../../figures/NN11_running_state.png)

Each panel follows one stored number while 60 batches of 8 examples arrive from a population with mean 3 and variance 4 (the dotted lines). Left is the running mean, right the running variance. The solid line with round markers is momentum 0.1 (keep 90 per cent): it climbs slowly from its starting value and is smooth. The dashed line with square markers is momentum 0.5 (keep half): it arrives within a few batches and then jumps with every batch. Conclude: momentum trades speed of forgetting against noise, and momentum 0.1 retains initial-state weight `0.9^k` after k updates. At 20 updates this weight is about 0.122. For stationary batches with mean 3 and unbiased variance estimate of 4, the expected stored mean is `3(1−0.9^20)≈2.6353` and the expected stored variance is `4−3·0.9^20≈3.6353`. They have moved far from 0 and 1. A particular run also reflects sampling noise, as the curves show.

**Common mistake.** Three versions of mishandling the state, all seen in real projects.

1. Reading "momentum 0.1" as "keep 10 per cent", or porting a model between libraries whose coefficient means the opposite. The numbers above settle it for PyTorch: `0.3 = 0.9·0 + 0.1·3`.
2. Calling the model in train mode on validation or test data (section 7's snippet): the last column there showed the running mean moving from `9.8935` to `10.3111`.
3. Mixing the forward variance with the corrected observation used in the running update. The observation has the factor `B/(B−1)`, `3/2` here: `4` against `8/3 ≈ 2.6667`. The stored buffer is an EMA; it is `1.3` after the first call, not `4`.

How to notice: print the buffers before and after the code in question; assert they are unchanged by evaluation. The repair for 2 is `model.eval()`; for 1 and 3, write down the convention (coefficient meaning, divisor) next to the code.

**Why a researcher cares.** Complete state is what makes a result reproducible. To continue a training run exactly you need parameters, optimiser state, random-number state and, with batch normalisation, these buffers. The Transformer avoids the whole topic: `torch.nn.LayerNorm` has no buffers (section 10 prints the empty list), so a Transformer checkpoint's normalisation layers consist of gamma and beta only. When you read a paper that fine-tunes a batch-normalised vision model, look for the sentence that says whether the running statistics were frozen, updated, or re-estimated on the new data; Ioffe and Szegedy themselves raise "a recomputation of the population means and variances" as a way to adapt to new data. The answer changes the results.

## 9. Normalization is not whitening or restored information

Centering and rescaling each feature do not remove covariance between features. In example 2's BN output, both columns equal `(-1,1)`, so divisor-two covariance matrix is `[[1,1],[1,1]]`, not identity. The columns are perfectly correlated and rank one. Epsilon-positive scaling changes its size, not the dependence. Full whitening requires a separate covariance transformation and conditions; [PCA/frozen-transform teaching](../../lessons/08_deeper_linear_algebra/071_general_pca_frozen_transforms_and_bounded_model_uncertainty.md) supplies that different context.

Layer-normalized rows of example 2 both become `(-1,1)`. Pooled coordinate variance is one in the epsilon-zero analytic case, while each coordinate's variance over the two examples is zero. Variation across units can coexist with absent variation across examples. This is the same distinction emphasized by NN08; a normalization summary is not proof of usable task signal.

No local hand example verifies faster training, improved generalization, avoided saturation or a causal explanation for an accepted study's failures. Learned gain/shift and downstream nonlinearities can move operating points again. Initialization, regularization, normalization and selection affect different objects even when combined in one network.

### Step by step: normalised is not decorrelated, and not informative

This part slows down the claim that per-feature normalisation leaves the relation between features untouched, and the claim that variation across features is not variation across examples.

Words first.

- The **covariance** of two features measures whether they move together across the examples: the mean of the product of their centred values (lesson 055). The **covariance matrix** holds every pair; its diagonal holds the variances.
- The **correlation** is the covariance divided by the two standard deviations, when both are positive; it lies between −1 and 1. If either feature has zero variance, the denominator is zero and its correlation is undefined.
- **Whitening** is a transformation after which the covariance matrix is the identity: every feature has variance 1 and every pair of different features has covariance 0. It needs the whole covariance matrix (lesson 071 gives the context).

**Say it aloud.**

- "Before learned gain and shift, training batch normalisation gives each feature mean zero and variance v over v plus epsilon; it does not whiten." Variance one is exact only for an epsilon-zero, nonconstant core. Learned affine parameters can change the statistics again.
- "In Hand example 2, with epsilon zero and before gain and shift, the covariance matrix is `[[1, 1], [1, 1]]`": variances one on the diagonal, and covariance one off the diagonal, so the two features are the same list.
- Do not say "after normalisation the features are independent" or "uncorrelated". Nothing in the six lines looks at two features at once.

**How to think about it.**

1. What does the training BN core change about one feature? Its mean becomes 0 and its variance becomes `v/(v+epsilon)`. For `(1,3)` with epsilon 3, this variance is `1/4`, as section 1 shows. It approaches 1 only when v is large relative to epsilon.
2. What does it change about a pair of features? Before the affine step, the covariance is divided by the two scales. With epsilon zero and nonzero variances, this is the input correlation; with positive epsilon it differs by the corresponding scale factors. The correlation itself is unchanged, because correlation does not depend on shifts or positive rescalings.
3. So what is the covariance matrix of the training BN core? With epsilon zero and nonconstant features, it is the input correlation matrix. With positive epsilon its diagonal is below 1, so even uncorrelated inputs do not give the identity exactly.
4. What about the LN core? It gives each row mean 0 and variance `v/(v+epsilon)` across its features. That says nothing about how a given feature varies from example to example. In the extreme case all rows become the same vector.
5. What is the smallest example? Hand example 2: both statements show on a 2-by-2 table.
6. What is it not saying? It does not say normalisation is useless. It says that "the activations are normalised" is not evidence that they are diverse, decorrelated or useful. Ioffe and Szegedy chose per-feature normalisation knowingly, as the first of "two necessary simplifications", because full whitening "is costly".

**By hand, every step.** Hand example 2 again, `X = [[1, 3], [5, 7]]`, epsilon zero.

1. BN output (section 2): `H = [[−1, −1], [1, 1]]`. Column 0 is `(−1, 1)`. Column 1 is `(−1, 1)`.
2. Both columns already have mean 0, so they are their own centred versions.
3. Variance of column 0: `((−1)² + 1²)/2 = 1`. Variance of column 1: 1.
4. Covariance of the two columns: `((−1)(−1) + (1)(1))/2 = 2/2 = 1`.
5. Covariance matrix: `[[1, 1], [1, 1]]`. Not the identity. Its two rows are equal, so its rank is 1: the two features carry one number between them.
6. LN output (section 2): `H = [[−1, 1], [−1, 1]]`. Both rows are `(−1, 1)`.
7. Across the two examples, feature 0 takes the values `(−1, −1)`: variance 0. Feature 1 takes `(1, 1)`: variance 0.
8. Within each row the values `(−1, 1)` have variance 1. So "variance one" is true along one axis and "variance zero" along the other, on the same table. The two examples `(1, 3)` and `(5, 7)` have become indistinguishable.

**In Python, line by line.**

<!-- run:NN11-15 -->
```python
import numpy as np

np.set_printoptions(precision=4, suppress=True)


def batch_norm(X, eps=0.0):
    mu = X.mean(axis=0)
    return (X - mu) / np.sqrt(X.var(axis=0) + eps)


def layer_norm(X, eps=0.0):
    mu = X.mean(axis=1, keepdims=True)
    return (X - mu) / np.sqrt(X.var(axis=1, keepdims=True) + eps)


def cov(H):
    """Divisor-B covariance matrix of the columns of H."""
    C = H - H.mean(axis=0)
    return C.T @ C / H.shape[0]


X = np.array([[1.0, 3.0], [5.0, 7.0]])           # Hand example 2
H = batch_norm(X)
print("batch-normalised H =\n", H)
print("covariance of its columns =\n", cov(H), " rank", np.linalg.matrix_rank(cov(H)))

rng = np.random.default_rng(0)
a = rng.standard_normal(5000)
Z = np.stack([3.0 * a + 1.0, -2.0 * a + 0.5 * rng.standard_normal(5000) + 7.0], axis=1)
print("raw data:        column variances", Z.var(axis=0), " correlation", f"{np.corrcoef(Z.T)[0, 1]:+.4f}")
Hz = batch_norm(Z)
print("batch-normalised: column variances", Hz.var(axis=0), " correlation", f"{np.corrcoef(Hz.T)[0, 1]:+.4f}")
print("covariance after batch norm =\n", cov(Hz))

L = layer_norm(X)
print("layer-normalised rows of example 2 =\n", L)
print("variance of each column across the two examples:", L.var(axis=0))
T = np.array([[1.0, 4.0], [3.0, 2.0], [5.0, 9.0], [-8.0, 100.0], [0.3, 0.2]])
print("layer norm with D = 2, five different rows:\n", layer_norm(T))
```

<!-- out:NN11-15 -->
```text
batch-normalised H =
 [[-1. -1.]
 [ 1.  1.]]
covariance of its columns =
 [[1. 1.]
 [1. 1.]]  rank 1
raw data:        column variances [8.9173 4.1855]  correlation -0.9696
batch-normalised: column variances [1. 1.]  correlation -0.9696
covariance after batch norm =
 [[ 1.     -0.9696]
 [-0.9696  1.    ]]
layer-normalised rows of example 2 =
 [[-1.  1.]
 [-1.  1.]]
variance of each column across the two examples: [0. 0.]
layer norm with D = 2, five different rows:
 [[-1.  1.]
 [ 1. -1.]
 [-1.  1.]
 [-1.  1.]
 [ 1. -1.]]
```

- `batch_norm` and `layer_norm` are the two reductions, with epsilon 0 by default. `cov(H)` centres the columns and returns `CᵀC/B`, the divisor-B covariance matrix.
- The first block is steps 1 to 5: covariance `[[1, 1], [1, 1]]`, rank 1.
- The second block uses 5000 examples of two strongly related features (`Z[:, 1]` is roughly `−2/3` times `Z[:, 0]` plus noise). Raw variances are `8.9173` and `4.1855`; the correlation is `−0.9696`.
- After batch normalisation the variances are `1` and `1`, and the correlation is still `−0.9696`. The covariance matrix is `[[1, −0.9696], [−0.9696, 1]]`: step 3 of "How to think".
- The third block is steps 6 to 8: both rows `(−1, 1)`, per-feature variance across examples `[0, 0]`.
- The last block uses epsilon zero and passes five very different nonconstant rows through layer normalisation with `D=2`. Every output is `(−1, 1)` or `(1, −1)`: the epsilon-zero case from section 2.

**Common mistake.** Reading a normalisation statistic as a health check. "The activations after the norm layer have mean 0 and standard deviation 1, so the representation is fine" is the wrong inference: the snippet's epsilon-zero last block has perfect per-row statistics and has lost everything except one bit per row. Positive epsilon preserves a scale signal, though it may be weak. How to notice: measure what you care about directly. For diversity across examples, compute the per-feature variance across the batch (axis 0) after a layer norm. Flag zero-variance columns before computing correlations: their correlations are undefined, not zero. Compute a correlation matrix only on the positive-variance columns. If none remain, report that there are no defined feature correlations. The covariance matrix still exists; for the repeated LN rows `[[−1,1],[−1,1]]` it is the zero matrix with rank 0. For numerical data, state a tolerance when treating very small variances or singular values as zero. The repair is to stop using "normalised" as a synonym for "well conditioned".

**Why a researcher cares.** [The Transformer, line by line 4, section 4.12](../../../tutorial/00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md) measures the root mean square of the activations through twelve layers: `1.000` at the displayed precision after every layer with layer normalisation, and growing to several hundred times the input without it. That measurement shows what normalisation controls: the scale. It is not, by itself, evidence that the twelve layers compute anything useful. Step 8 is the reason: if the tokens of a deep network became nearly the same vector, every per-token mean and variance would still look perfect.

## 10. Read actual Transformer equations and residual order

The existing [Transformer model](../../documents/03_transformer/model.py) centers with `mean(axis=-1,keepdims=True)`, computes a centered-square mean on that axis, adds epsilon inside the root and returns normalized/gain/scale cache fields. Its reverse first multiplies dout by gain, then applies the two-path group rule. Gain/bias derivatives sum all leading axes. The [notebook-derived reference](../../documents/03_transformer/notebooks/reference.py) exposes corresponding visible teaching equations; [notebook 04](../../documents/03_transformer/notebooks/04_residual_ffn_postnorm_dropout.ipynb) supplies the residual context.

The original educational Transformer uses post-normalization. For F:R^D→R^D and norm N, a post-normalized block `N(x+F(x))` has Jacobian `J_N(x+F(x)) [I+J_F(x)]`. A conceptual pre-normalized block `x+F(N(x))` instead has `I+J_F(N(x)) J_N(x)`. Normalizer/input points and matrix order differ. The accepted source is not rewritten to implement the second arrangement, and neither expression guarantees a globally well-conditioned depth product.

The current model warns against modifying primitive inputs/parameters between forward and matching reverse; its cache does not promise owned gain copies. A future general primitive should freeze/copy relevant cache data and version state explicitly, but that is a proposed new contract, not a retroactive claim about existing code. No BN implementation or running statistics exist in this Transformer primitive.

<!-- Proposed mechanism placement: code reconstruction and evidence limits, after section 10. -->

### Step by step: layer normalisation in the Transformer, line by line, and where it sits

This part slows down how the chapter reads the Transformer's normalisation code and the two block arrangements, post-normalisation and pre-normalisation. It re-types a `LayerNorm` class and compares it with `torch.nn.LayerNorm` line by line, states why the Transformer uses layer normalisation, and computes both block Jacobians.

Which code is being read. Three implementations of the same six lines exist in this repository, and each was opened for this part.

- `code/transformer.py` does not define its own class. Line 136 is `self.norm = nn.LayerNorm(d_model)`: it uses PyTorch's. Lines 142 and 143 place it: `return x + self.dropout(sublayer(self.norm(x)))` (pre) and `return self.norm(x + self.dropout(sublayer(x)))` (post, the paper's order and the default).
- `code/09_transformer_numpy_backprop.py` lines 177 to 199 define `class LayerNorm(Module)` in NumPy with a hand-written backward pass. This is the class compared line by line below.
- `prereq/documents/03_transformer/model.py`, the file the chapter's text refers to, has `layer_norm_forward` (line 158) and `layer_norm_backward` (line 172) with the same mathematics.

**Say it aloud.**

- `N(x + F(x))`: "N of x plus F of x": add the branch to the input, then normalise the sum. This is **post-norm** (post-LN): the normalisation comes after the addition.
- `x + F(N(x))`: "x plus F of N of x": normalise a copy of the input, send it through the branch, add the result to the untouched input. This is **pre-norm** (pre-LN): the normalisation comes before the branch, inside it.
- `K_post = J_N(x+F(x)) [I + J_F(x)]`: "the post-norm Jacobian is the normaliser's Jacobian, evaluated at the sum, times identity plus the branch Jacobian." The normaliser multiplies everything, including the identity.
- `K_pre = I + J_F(N(x)) J_N(x)`: "the pre-norm Jacobian is identity, plus the branch Jacobian times the normaliser's Jacobian." The identity stands alone.
- `mean(axis=-1, keepdims=True)`: "mean along the last axis, keeping the dimension."

**How to think about it.**

1. Which axis? The last one, D. For activations of shape `(B, T, D)` there are `B·T` groups of D numbers: each token of each sentence is normalised by its own vector.
2. Why layer normalisation and not batch normalisation in a Transformer? Collect the reasons from sections 6 to 8. (a) No dependence on the batch: a token's output does not change with the other sentences, with padding, or with batch size, and batch size 1 works. (b) One behaviour: training and inference compute the same function, so there is no mode to set wrongly. (c) No state: nothing but gamma and beta to save. The original paper states only the choice, "We employ a residual connection around each of the two sub-layers, followed by layer normalization", with the output of each sub-layer being "LayerNorm(x + Sublayer(x))"; the reasons are those of the layer normalisation paper.
3. In a block, what does the normaliser sit on? In post-norm, on the main line: every signal and every gradient that passes the block passes through `J_N`. In pre-norm, on the side branch only: the main line is a bare addition.
4. Which way does the derivative act? A forward perturbation follows `delta y=J_N delta z`; a reverse adjoint follows `g_z=J_Nᵀ g_y`. For the bare core (or unit gains), J is symmetric and section 5's directions describe both. With unequal gains, `J_N=diag(gamma)J` and `J_Nᵀ=J diag(gamma)`: reverse first multiplies by gamma, then applies the core. The core kills the all-ones direction and has radial gain `epsilon/s³`, small relative to `1/s` only when variance dominates epsilon. In post-norm the direct reverse path includes this transpose; in pre-norm it is an identity.
5. What does that not prove? It does not prove that pre-norm trains better. It is a statement about one block's local derivative. The evidence about training is empirical (see "Why a researcher cares").
6. What must a reverse pass do, in order? Post-norm: first go back through N, then split into the direct copy and the branch copy. Pre-norm: split first; only the branch copy goes back through F and then N.

**By hand, every step.** The class, line by line, on one position. Take the position vector `x = (2, 4, 4, 10)` with `epsilon = 0.00001`, gamma all ones and beta all zeros (the initial values).

1. `mu = x.mean(axis=-1, keepdims=True)`: `(2+4+4+10)/4 = 5`.
2. `var = x.var(axis=-1, keepdims=True)`: centred `(−3, −1, −1, 5)`, squares `(9, 1, 1, 25)`, sum 36, divided by `D = 4`: 9. NumPy's `var` divides by D by default (`ddof=0`), which is the divisor this chapter requires.
3. `self.rstd = 1.0 / np.sqrt(var + self.eps)`: `1/sqrt(9.00001) ≈ 0.33333315`. The class stores the reciprocal of s, "r-s-t-d", because both passes multiply by it.
4. `self.xhat = (x - mu) * self.rstd`: `(−3, −1, −1, 5)/sqrt(9.00001) ≈ (−0.99999944, −0.33333315, −0.33333315, 1.66666574)`. This is `h`.
5. `return gamma * self.xhat + beta`: with ones and zeros, the same vector.
6. Check: the entries sum to `−0.99999944 − 0.33333315 − 0.33333315 + 1.66666574 = 0`; the mean of their squares is `9/9.00001 ≈ 0.9999989`.

The backward lines, in the notation of sections 3 and 4:

7. `self.grads["gamma"] += (dy * xhat).reshape(-1, D).sum(axis=0)`: `dgamma_j = sum over all positions of g·h`. Section 4.
8. `self.grads["beta"] += dy.reshape(-1, D).sum(axis=0)`: `dbeta_j = sum over all positions of g`.
9. `g = dy * self.params["gamma"]`: `u = g⊙gamma`, the adjoint at `h`. (The class calls it `g`; this chapter calls it `u`.)
10. `return rstd * (g - g.mean(axis=-1, keepdims=True) - xhat * (g * xhat).mean(axis=-1, keepdims=True))`: `dx = (1/s)[u − mean(u) − h·mean(u⊙h)]`. The three terms of section 3, with every mean along the last axis.

The two arrangements as vector equations. A branch can turn a direction, so one scalar slope cannot describe its passage through both functions. The products below describe first-order perturbations.

11. Post-norm: `z=x+F(x)`, `y=N(z)`. First `delta z=[I+J_F(x)] delta x`; then `delta y=J_N(z)[I+J_F(x)] delta x`. Both the direct copy and the branch result pass through the normaliser, after the branch has acted.
12. Pre-norm: `u=N(x)`, `y=x+F(u)`. First `delta u=J_N(x) delta x`; then `delta y=delta x+J_F(u)J_N(x) delta x`. The direct term is exactly `delta x`.
13. Stack L blocks by multiplying their Jacobians in order. Expanding the pre-norm product starts with `I`: choose the identity at every layer. Every term in the post-norm product contains normaliser factors. Other terms can add to or cancel the identity; it is not a bound on the full product. NN12 studies these path sums.
14. For the all-ones input direction, `J_N(x)1=0`, even with learned gains, so `K_pre 1=1`. But `K_post 1=J_N(z)J_F(x)1` need not vanish: the branch may turn `1` into a direction that N passes. With unit gains the output-side statement is `1ᵀK_post=0`, since the normalised output always sums to zero. Input directions and output constraints are different claims.

**In Python, line by line.** The class re-typed, on a `(2, 3, 4)` tensor, against `torch.nn.LayerNorm` and PyTorch's automatic differentiation.

<!-- run:NN11-16 -->
```python
import numpy as np
import torch


class LayerNorm:
    """Re-typed from code/09_transformer_numpy_backprop.py lines 177-199 (parameters held as attributes)."""

    def __init__(self, d, eps=1e-5):
        self.gamma = np.ones(d)
        self.beta = np.zeros(d)
        self.dgamma = np.zeros(d)
        self.dbeta = np.zeros(d)
        self.eps = eps

    def forward(self, x):                                   # x (..., D)
        mu = x.mean(axis=-1, keepdims=True)                 # (..., 1)
        var = x.var(axis=-1, keepdims=True)                 # (..., 1)  biased (1/d)
        self.rstd = 1.0 / np.sqrt(var + self.eps)           # (..., 1)  1/sigma
        self.xhat = (x - mu) * self.rstd                    # (..., D)  normalized
        return self.gamma * self.xhat + self.beta

    def backward(self, dy):                                 # dy (..., D)
        xhat, rstd = self.xhat, self.rstd
        self.dgamma += (dy * xhat).reshape(-1, xhat.shape[-1]).sum(axis=0)
        self.dbeta += dy.reshape(-1, xhat.shape[-1]).sum(axis=0)
        g = dy * self.gamma                                 # (..., D)  d loss / d xhat
        return rstd * (g - g.mean(axis=-1, keepdims=True)
                       - xhat * (g * xhat).mean(axis=-1, keepdims=True))


rng = np.random.default_rng(0)
x = rng.standard_normal((2, 3, 4))                          # (B, T, D): 2 sentences, 3 positions, 4 features
dy = rng.standard_normal((2, 3, 4))                         # an upstream gradient of the same shape
mine = LayerNorm(4)
mine.gamma = np.array([1.5, -0.5, 2.0, 1.0])
mine.beta = np.array([0.1, 0.2, -0.3, 0.0])
y = mine.forward(x)
dx = mine.backward(dy)

ref = torch.nn.LayerNorm(4, eps=1e-5, dtype=torch.float64)
with torch.no_grad():
    ref.weight.copy_(torch.tensor(mine.gamma))
    ref.bias.copy_(torch.tensor(mine.beta))
xt = torch.tensor(x, requires_grad=True)
yt = ref(xt)
(torch.tensor(dy) * yt).sum().backward()

print("statistics shape:", mine.rstd.shape, "  output shape:", y.shape)
print("position [0, 0]: input ", np.round(x[0, 0], 4).tolist())
print("position [0, 0]: output", np.round(y[0, 0], 4).tolist())
print("forward  difference from torch.nn.LayerNorm below 1e-12:", bool(np.abs(y - yt.detach().numpy()).max() < 1e-12))
print("backward difference in dx     below 1e-12:", bool(np.abs(dx - xt.grad.numpy()).max() < 1e-12))
print("backward difference in dgamma below 1e-12:", bool(np.abs(mine.dgamma - ref.weight.grad.numpy()).max() < 1e-12))
print("backward difference in dbeta  below 1e-12:", bool(np.abs(mine.dbeta - ref.bias.grad.numpy()).max() < 1e-12))
print("each position's dx sums to zero (below 1e-12):", bool(np.abs(dx.sum(axis=-1)).max() < 1e-12))

ref.train()
train_out = ref(xt).detach().clone()
ref.eval()
eval_out = ref(xt).detach().clone()
print("train mode and eval mode give the same output:", torch.equal(train_out, eval_out))
print("buffers of LayerNorm:", [name for name, _ in ref.named_buffers()])
alone = ref(xt[:1, :1]).detach().numpy()
print("position [0, 0] computed alone equals its value in the batch:", np.allclose(alone[0, 0], y[0, 0], atol=1e-12, rtol=0))
```

<!-- out:NN11-16 -->
```text
statistics shape: (2, 3, 1)   output shape: (2, 3, 4)
position [0, 0]: input  [0.1257, -0.1321, 0.6404, 0.1049]
position [0, 0]: output [-0.2139, 0.7619, 2.9326, -0.2832]
forward  difference from torch.nn.LayerNorm below 1e-12: True
backward difference in dx     below 1e-12: True
backward difference in dgamma below 1e-12: True
backward difference in dbeta  below 1e-12: True
each position's dx sums to zero (below 1e-12): True
train mode and eval mode give the same output: True
buffers of LayerNorm: []
position [0, 0] computed alone equals its value in the batch: True
```

- The class body is the same as lines 177 to 199 of `code/09_transformer_numpy_backprop.py`, except that gamma, beta and their gradients are plain attributes here (the original keeps them in dictionaries of a `Module` base class).
- `x = rng.standard_normal((2, 3, 4))`: 2 sentences, 3 positions, 4 features. `dy` is a made-up upstream gradient of the same shape.
- `mine.forward(x)` and `mine.backward(dy)` run the hand-written passes. `mine.rstd.shape` is `(2, 3, 1)`: one scale per position.
- `ref = torch.nn.LayerNorm(4, eps=1e-5, dtype=torch.float64)` with the same gamma and beta. `(torch.tensor(dy) * yt).sum().backward()` makes PyTorch compute the gradients for the same upstream `dy`.
- The four "difference" lines all print `True`: forward, `dx`, `dgamma` and `dbeta` agree to better than `1e-12`. The hand-written three-term backward equals automatic differentiation.
- "each position's dx sums to zero": check (a) of section 3, at all six positions.
- `ref.train()` and `ref.eval()` give the same output: `True`. `named_buffers()` is the empty list `[]`: no state.
- The last line computes position `[0, 0]` alone, as a batch of one sentence with one token, and gets the same vector as inside the batch. No leak.

The comparison, line by line, of the class with `torch.nn.LayerNorm`, from the PyTorch documentation and the run above. The documentation's D counts trailing axes: it is the length of `normalized_shape`. This lesson's D counts features. With feature width `D=4`, `normalized_shape=(4,)` has length 1, so only the last axis is reduced. Passing the integer `4` means the same one-axis shape.

| The NumPy class | `torch.nn.LayerNorm(D)` |
|---|---|
| `mu = x.mean(axis=-1, keepdims=True)` | Reduces the trailing axes listed in `normalized_shape`; `(4,)` means one axis of width 4 |
| `var = x.var(axis=-1, keepdims=True)`, divisor D | "The variance is calculated via the biased estimator, equivalent to torch.var(input, correction=0)" |
| `1.0 / np.sqrt(var + self.eps)`, `eps=1e-5` | epsilon "added to the denominator for numerical stability. Default: 1e-5", inside the root in the formula |
| `gamma` ones, `beta` zeros, shape `(D,)` | `weight` "initialized to 1", `bias` "initialized to 0", when `elementwise_affine=True` |
| no mode, no stored statistics | "This layer uses statistics computed from input data in both training and evaluation modes" |
| `backward` written by hand | derivative produced by automatic differentiation; equal to better than `1e-12` above |

Now the two block Jacobians, for a small differentiable branch `F(v) = tanh(vW)` in four dimensions.

<!-- run:NN11-17 -->
```python
import numpy as np
import torch

torch.manual_seed(0)
np.set_printoptions(precision=4, suppress=True)
d = 4
W = 0.5 * torch.randn(d, d, dtype=torch.float64)
norm = torch.nn.LayerNorm(d, eps=1e-5, dtype=torch.float64)


def F(v):
    return torch.tanh(v @ W)                 # a small differentiable branch R^4 -> R^4


def post(x):
    return norm(x + F(x))                    # the paper's order: add, then normalise


def pre(x):
    return x + F(norm(x))                    # the later order: normalise inside the branch


def jac(f, at):
    return torch.autograd.functional.jacobian(f, at).detach()


x = torch.tensor([0.5, -1.0, 2.0, 0.3], dtype=torch.float64)
I = torch.eye(d, dtype=torch.float64)
K_post = jac(post, x)
K_pre = jac(pre, x)

z = x + F(x)
u = norm(x).detach()
formula_post = jac(norm, z) @ (I + jac(F, x))
formula_pre = I + jac(F, u) @ jac(norm, x)
print("post: autograd equals J_N(z)(I + J_F(x)) to 1e-12:", bool((K_post - formula_post).abs().max() < 1e-12))
print("pre : autograd equals I + J_F(u) J_N(x) to 1e-12:", bool((K_pre - formula_pre).abs().max() < 1e-12))

ones = torch.ones(d, dtype=torch.float64)
print("J_N(x) @ ones =", (jac(norm, x) @ ones).numpy().round(8) + 0.0)
print("K_pre  @ ones =", (K_pre @ ones).numpy().round(8))
print("K_post @ ones =", (K_post @ ones).numpy().round(4))
print("rank of K_pre =", int(torch.linalg.matrix_rank(K_pre)), "  rank of K_post =", int(torch.linalg.matrix_rank(K_post)))
sv_pre = torch.linalg.svdvals(K_pre).tolist()
sv_post = torch.linalg.svdvals(K_post).tolist()
s_z = torch.sqrt(z.var(correction=0) + norm.eps)
print("bare normaliser radial eigenvalue:", f"{norm.eps / s_z ** 3:.9e}")
print("full block third singular value  :", f"{sv_post[2]:.9e}")
print("singular values of K_pre :", [f"{t:.4f}" for t in sv_pre])
print("singular values of K_post:", [f"{t:.4f}" for t in sv_post[:2]], f"then {sv_post[2]:.1e}, then below 1e-12:", sv_post[3] < 1e-12)
print("ones^T K_post =", (ones @ K_post).numpy().round(8) + 0.0, " (the output of a layer norm with gain 1 cannot move along ones)")
```

<!-- out:NN11-17 -->
```text
post: autograd equals J_N(z)(I + J_F(x)) to 1e-12: True
pre : autograd equals I + J_F(u) J_N(x) to 1e-12: True
J_N(x) @ ones = [0. 0. 0. 0.]
K_pre  @ ones = [1. 1. 1. 1.]
K_post @ ones = [-0.2415  0.1444 -0.1902  0.2873]
rank of K_pre = 4   rank of K_post = 3
bare normaliser radial eigenvalue: 7.788961754e-06
full block third singular value  : 9.029399018e-06
singular values of K_pre : ['1.2850', '1.1132', '0.9948', '0.3250']
singular values of K_post: ['0.9865', '0.7463'] then 9.0e-06, then below 1e-12: True
ones^T K_post = [0. 0. 0. 0.]  (the output of a layer norm with gain 1 cannot move along ones)
```

- `post(x)` and `pre(x)` are the two equations. `torch.autograd.functional.jacobian(f, at)` returns the full Jacobian matrix of `f` at the point `at`.
- `formula_post = jac(norm, z) @ (I + jac(F, x))` builds the chapter's `K_post` from its parts: the normaliser's Jacobian at the sum `z`, the branch's Jacobian at `x`. `formula_pre = I + jac(F, u) @ jac(norm, x)` builds `K_pre`: the branch's Jacobian at the normalised point `u`, the normaliser's at `x`. Both agree with the direct Jacobian (the two `True` lines). Note the different evaluation points: that is the chapter's sentence "Normalizer/input points and matrix order differ".
- `J_N(x) @ ones` is zero: the normaliser kills the all-ones direction. So `K_pre @ ones = ones`: step 14. `K_post @ ones` is some other vector, `(−0.2415, 0.1444, −0.1902, 0.2873)`: the branch turned the all-ones input direction into something the normaliser lets through.
- Ranks: `K_pre` has rank 4. `K_post` has measured rank 3. The rank-3 left factor bounds the product rank above by 3; it does not force equality for every branch.
- Singular values (the stretch factors of a matrix, lesson 028): `K_pre` has `1.285, 1.113, 0.995, 0.325`, all of ordinary size. `K_post` has `0.9865, 0.7463`, then `9.0e-06`, then a value below `1e-12`. The last corresponds to a null input direction of the block; its left null direction is the all-ones output direction for unit gains. The third is small but nonzero: the measured product has rank 3. The bare normaliser's radial eigenvalue here is about `7.789e−6`, while the full block's third singular value is about `9.029e−6`. Multiplication by `I+J_F` changes the directions and stretch factors, so that block singular value is not `epsilon/s³`. This block has two ordinary-size singular values, one weak one, and one zero. In width 512, a positive-epsilon post-norm block has rank at most 511; the branch and gains determine the actual rank and sizes.
- The final line is the output-side statement: `onesᵀ K_post = 0`. With gain 1 the output of a layer normalisation sums to zero whatever the input, so no input change can move the output along the all-ones direction.

**Picture.** The grid picture of section 2 is the picture for this section too: read its right panel with "example" replaced by "token position". In a Transformer the table has one row per position of each sentence and D columns, and each row is its own group. The left panel, column groups, is what the Transformer avoids.

**Common mistake.** Describing pre-norm as "the same block with the norm moved", as if it were an algebraic rearrangement. The two are different functions with different Jacobians (`rank 3` against `rank 4` above) and different evaluation points. This repository's pre-norm architecture includes a final normalisation to control its output scale. `code/transformer.py` line 168 declares it: `self.norm = nn.LayerNorm(cfg.d_model) if cfg.pre_norm else nn.Identity()`. Omitting it changes that architecture. Pre-norm placement alone does not force growth with depth: if every branch is `F(v)=0`, then `x_next=x+0=x` and `x_L=x_0` at every depth. For `x_0=(2,4,4,10)`, the RMS stays `sqrt((4+16+16+100)/4)=sqrt(34)`. Xiong et al.'s Lemma 2 instead bounds the expected squared hidden-state norm between quantities linear in depth under their simplified model and initialization assumptions. It does not state linear growth of the norm itself. How to notice an unintended architecture change: check for the final layer and measure the hidden-state RMS across depths. When reproducing this architecture, include its final `LayerNorm`.

**Why a researcher cares.** The placement of this one layer decided how deep Transformers could be trained without tricks. The original paper is post-norm and trains with a learning-rate warm-up. Xiong and co-authors (2020) analyse both at initialisation: for post-norm "the expected gradients of the parameters near the output layer are large", so a large learning rate is unstable; with the normalisation "inside the residual blocks" (pre-norm) "the gradients are well-behaved at initialization", and they train pre-norm models without warm-up. The main tutorial measures the same contrast on this repository's model in [The Transformer, line by line 4, section 4.11](../../../tutorial/00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md) (decoder-stack gradient ratio of layer 6 to layer 1: 6.84 to 7.69 for post-norm, 0.65 to 0.78 for pre-norm, five seeds), discusses it in [Chapter 7, section 7.12](../../../tutorial/07_transformer_architecture.md), and follows it to current models in [Chapter 12, section 12.4](../../../tutorial/12_after_the_paper.md). The backward lines of this section are derived a second time, in four stages, in [The Transformer, line by line 9, sections 9.4 and 9.5](../../../tutorial/00_transformer_line_by_line_9_backward_pass_part_2.md). [NN12](12_residual_connections_and_path_sums.md) takes the "1" of step 12 and follows it through many layers.

## Translation practice

1. “Normalize features in each token.” On `(B,T,D)`, reduce only D; keep moments `(B,T,1)` and affine parameters `(D,)`. Do not flatten B/T into the group.
2. “The variance is biased.” Name the target: divisor-n empirical variance is the chosen forward statistic; estimating an unknown iid law's variance introduces a different expectation and correction.
3. “Epsilon makes the layer invariant to scale.” Repair it: fixed positive epsilon generally breaks exact positive-scale invariance, and has squared-input units.
4. “Constant output has zero derivative.” A constant group yields h=0, but `P/sqrt(epsilon)` responds to centered perturbations unless n=1.
5. “Use the same backward at inference.” Repair it: fixed-statistics inference is a different map with a diagonal input derivative, while training differentiates group statistics.
6. “Save model weights and continue exactly.” Add normalization buffers/counts, their update convention and fixed mode, plus optimizer/sampler state; no existing new implementation is implied.

## Exercises

Work [all 24 exercises](normalization_mechanisms/EXERCISES.md), including the full group reverse, constant/singleton cases, exact axes, rank, batch context, state correction and residual order. The [ten complete hand examples](normalization_mechanisms/HAND_EXAMPLES.md) include additional scalar/parameter/covariance calculations independently derived by this author from equations, not executed against a numerical implementation.

## Worked solutions

[Complete solutions](normalization_mechanisms/SOLUTIONS.md) derive every answer and its assumptions. Use the four designed desktop panels after their derivations to compare groups, complete reverse paths, buffer proposals and layer placement. The original desktop specifications (not included in public edition) and scope/API boundary (not included in public edition) retain the design and declared limits.

## Checkpoint

Given a tensor shape, list each group and the affine reuse axes. Derive dx without detaching mean or variance, and derive dgamma/dbeta without dividing an objective twice. Explain epsilon units, rank/shift/scale properties and constant versus singleton behavior. Describe a fixed inference map and its state custody separately from a training batch-context map. State what normalized moments cannot establish about covariance, example variation or learning. No numerical execution, study result or canonical implementation is claimed by this chapter.

## Thinking like a researcher

**A correction to the text above.** The checkpoint's final sentence describes the original hand-derived chapter. This added layer now contains executed numerical snippets and comparisons with PyTorch, with recorded outputs below each snippet. Those local checks verify the displayed calculations. They do not establish a training result, a benchmark reproduction, or a new canonical implementation.

### Questions to ask every time

Use this list, in this order, whenever a normalisation layer appears in a paper, a model card or a code base.

1. **Groups.** Which entries share one mean and one variance? State the tensor shape and the reduced axes. Draw the grid if in doubt.
2. **Group size.** How many entries are in a group in the worst case (last short batch, batch of one, width one)? What does the layer do then?
3. **Statistic.** Which divisor does the variance use in the forward pass (n or `n−1`)? Where is epsilon (inside the root)? How large is epsilon compared with the typical variance?
4. **Dependence.** Does one example's output depend on other examples? On padding? On batch size?
5. **Modes.** Is there a second function for inference? Which flag selects it, and does every evaluation path set it?
6. **State.** Does the layer store anything that is not a parameter? What is its initial value, its update rule (which coefficient, which variance), and who is allowed to update it? Is it in the checkpoint?
7. **Parameters.** What shape do gamma and beta have, and over which axes are their gradients summed?
8. **Backward.** Are the statistics differentiated (three terms) or held fixed (one term)? Is that the intended function?
9. **Placement.** Where is the layer relative to the residual addition: on the main line (post) or inside the branch (pre)? Is there a final normalisation?
10. **Claim.** Is a normalisation statistic being offered as evidence of something it cannot show (decorrelation, useful signal, successful training)?

### Where this lives in real systems

Every pointer below was opened and checked on 2026-12-08.

- The Transformer's normalisation: `code/transformer.py` line 136, `self.norm = nn.LayerNorm(d_model)`, inside `SublayerConnection`; line 143 is the paper's post-norm order and line 142 the pre-norm order, selected by `pre_norm` (line 37); line 168 adds the final normalisation used by this pre-norm architecture. Explained line by line in [The Transformer, line by line 4, sections 4.7 to 4.12 and 4.18](../../../tutorial/00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md).
- A NumPy layer normalisation with a hand-written backward pass: `code/09_transformer_numpy_backprop.py` lines 177 to 199 (`class LayerNorm`), used twice in the pre-norm `Block` (lines 337 and 338 forward; 342 and 344 backward). Derived in [The Transformer, line by line 9, sections 9.4 and 9.5](../../../tutorial/00_transformer_line_by_line_9_backward_pass_part_2.md).
- One position normalised with plain Python arithmetic: `layer_norm_by_hand` in `code/transformer_lbl/part4.py`, line 105.
- The architecture view, "Add & Norm" after every sub-layer: [Chapter 7, sections 7.5, 7.6 and 7.12](../../../tutorial/07_transformer_architecture.md).
- RMSNorm and pre-norm in current models: [Chapter 12, sections 12.3 and 12.4](../../../tutorial/12_after_the_paper.md); `class RMSNorm` at line 30 of `code/07_modern_blocks.py`.
- The companion educational Transformer this chapter's text reads: `prereq/documents/03_transformer/model.py`, `layer_norm_forward` (line 158) and `layer_norm_backward` (line 172).
- Batch normalisation does not appear in any of these Transformer files. It lives in convolutional vision models, which the course reaches in [NN13](13_convolutions_shared_weights_and_pooling.md).

### A small investigation

Question: in train mode, how noisy is batch normalisation's answer for one fixed example, as a function of the batch size?

- **Prediction, written before running.** Fix one example with feature value 1 and draw its batch-mates from a standard normal population (mean 0, variance 1). Its normalised value is `(1 − batch mean)/sqrt(batch variance + epsilon)`. The batch mean and batch variance are averages over B numbers, and the noise of an average of B independent numbers falls like `1/sqrt(B)` (the probability lessons). So I predict that the standard deviation of the normalised value, across random batch-mates, falls like `1/sqrt(B)`: multiplying B by 4 halves it. I also predict that its average is close to 1, the value that the true statistics would give.
- **The missing step in that prediction.** Write the nonlinear output as `f(mu,v)=(1−mu)(v+epsilon)^(−1/2)`. First hold v fixed and differentiate `1−mu`: `∂f/∂mu=−(v+epsilon)^(−1/2)`. Next hold mu fixed and use the power rule: `∂f/∂v=−(1−mu)/[2(v+epsilon)^(3/2)]`. At `(mu,v)=(0,1)` these become `−1/sqrt(1+epsilon)` and `−1/[2(1+epsilon)^(3/2)]`. Multiply each coefficient by its input change and add: `delta h ≈ −delta mu/sqrt(1+epsilon) − delta v/[2(1+epsilon)^(3/2)]`. Say: "the change in h is approximately the mean sensitivity times the mean change, plus the variance sensitivity times the variance change." For independent normal batch-mates, both mean and variance fluctuations have standard deviations of order `1/sqrt(B)`; the variance statement uses a finite fourth moment. Their covariance affects the constant. Thus this linear approximation predicts the same order for h at large B, provided the denominator stays away from zero. The fixed example also contributes to its own statistics; its influence shrinks with B. At small B the nonlinear remainder can matter, so the ratio is a prediction to test, not an exact law.
- **Method.** For each B in 4, 16, 64, 256, 1024: build 20,000 batches, each containing the fixed value 1 and `B−1` random values (NumPy generator, seed 0); normalise; record the fixed example's value; report the mean and the standard deviation over the 20,000 batches, and the ratio of consecutive standard deviations.
- **Criterion, decided before running.** The prediction passes if every ratio std(B)/std(4B) is between 1.6 and 2.4. A ratio outside that range counts against the `1/sqrt(B)` law.

<!-- run:NN11-18 -->
```python
import numpy as np

rng = np.random.default_rng(0)
x0 = 1.0                       # the fixed example's feature value; the population is standard normal
eps = 1e-5
trials = 20000
print("batch size B   mean of h   std of h over batch-mates   std(B/4) / std(B)")
stds = {}
for B in (4, 16, 64, 256, 1024):
    mates = rng.standard_normal((trials, B - 1))
    batch = np.concatenate([np.full((trials, 1), x0), mates], axis=1)
    mu = batch.mean(axis=1)
    v = batch.var(axis=1)
    h0 = (x0 - mu) / np.sqrt(v + eps)
    stds[B] = h0.std()
    print(f"{B:10d}   {h0.mean():+.4f}     {h0.std():.4f}", end="")
    if B // 4 in stds:
        print(f"                      {stds[B // 4] / stds[B]:.3f}", end="")
    print()
print("fixed statistics (eval mode): h =", (x0 - 0.0) / np.sqrt(1.0 + eps), "for every batch, std 0")
```

<!-- out:NN11-18 -->
```text
batch size B   mean of h   std of h over batch-mates   std(B/4) / std(B)
         4   +0.9485     0.5030
        16   +1.0092     0.3057                      1.645
        64   +1.0040     0.1536                      1.990
       256   +1.0016     0.0764                      2.010
      1024   +1.0001     0.0383                      1.995
fixed statistics (eval mode): h = 0.9999950000374997 for every batch, std 0
```

- **Result.** The four ratios are `1.645, 1.990, 2.010, 1.995`. All are inside the range, so the prediction passes by the criterion. The mean is `1.0092, 1.0040, 1.0016, 1.0001` for B from 16 up: close to 1.
- **What the criterion nearly hid.** The first ratio, `1.645`, is visibly lower than the others, and at `B=4` the mean is `0.9485`, not 1. A criterion of "between 1.8 and 2.2" would have failed. One influence is visible in the formula: in a batch of 4, the fixed example contributes a quarter of its own statistics, pulling the mean towards itself and reducing the numerator in expectation. The denominator also fluctuates, so this alone does not establish the bias of the whole ratio. The fixed example's influence decreases with B; it does not become exactly independent of its statistics at any finite B. Fluctuations of the denominator and the nonlinear remainder also affect the small-B result, so the mean-pulling argument alone does not determine its magnitude or sign.
- **What the numbers mean.** At `B=16` the same input is read as `1.0 ± 0.31` depending on its batch-mates; at `B=256` as `1.0 ± 0.08`. This noise is the regularising effect that Ioffe and Szegedy describe ("a training example is seen in conjunction with other examples in the mini-batch") and also the reason small batches hurt batch normalisation. In eval mode the noise is exactly zero.
- **What would have changed my mind.** Ratios near 4 (noise falling like `1/B`), or ratios near 1 (noise not falling), or a mean that stayed far from 1 at large B.
- **What it does not show.** One population (normal), one fixed value, one feature. It says nothing about whether this noise helps or hurts a trained network's accuracy.

### Say it in one minute

"Normalisation takes a group of numbers, subtracts the group's mean and divides by the square root of the group's variance plus a small epsilon, then applies a learned gain and shift. The group is the first design choice; epsilon, affine parameters and state conventions also matter. Batch norm groups one feature across the examples of a batch, so in training an example's output depends on its batch-mates; for inference it switches to a stored running mean and variance, updated during training as an exponential moving average. That gives it two modes and extra state, and the classic bugs: evaluating in train mode, a batch of one, and statistics leaking between examples. Layer norm groups the features of one token, so it needs no batch, has no state and computes the same thing in training and inference, which is why the Transformer uses it. The backward pass has three terms, because each input also moves the mean and the variance; dropping the last two is a silent error. The variance of h, before learned gain and shift, is v over v plus epsilon, not one; the affine output y need not have that variance, and normalising does not decorrelate features. In a block, post-norm puts the normaliser on the main line and pre-norm puts it inside the branch, which leaves the identity path clean."

## More practice, fully worked

**Problem 1 (by hand, routine).** One feature, a batch of two: `x = (0, 6)`. Use `epsilon = 7`, `gamma = 2`, `beta = 1`. Compute the batch-normalised output and the variance of `h`.

Solution.

1. Mean: `(0+6)/2 = 3`.
2. Centred: `(0−3, 6−3) = (−3, 3)`.
3. Variance, divisor 2: `(9+9)/2 = 9`.
4. Add epsilon: `9+7 = 16`. Root: `s = 4`.
5. `h = (−3/4, 3/4)`.
6. `y = (2·(−3/4)+1, 2·(3/4)+1) = (−1/2, 5/2)`.
7. Variance of h: `(9/16+9/16)/2 = 9/16`. Check with the formula: `v/(v+epsilon) = 9/16`. It agrees.

**Problem 2 (by hand, routine).** One token has the vector `x = (1, 1, 1, 5)`. (a) Layer-normalise it with `epsilon = 1`, `gamma = (1, 2, 0, −1)`, `beta = (0, 0, 5, 1)`. (b) Apply RMSNorm with `epsilon = 2` inside the root and gains 1. (c) Which of the two outputs changes if 10 is added to every entry of x?

Solution.

1. (a) Mean: `(1+1+1+5)/4 = 2`. Centred: `(−1, −1, −1, 3)`. Squares: `(1, 1, 1, 9)`, sum 12, variance `12/4 = 3`. Root: `sqrt(3+1) = 2`. `h = (−1/2, −1/2, −1/2, 3/2)`.
2. `y = (1·(−1/2)+0, 2·(−1/2)+0, 0·(−1/2)+5, (−1)·(3/2)+1) = (−1/2, −1, 5, −1/2)`. The third output is 5 whatever the input: its gain is zero.
3. (b) Mean of squares: `(1+1+1+25)/4 = 7`. Root: `sqrt(7+2) = 3`. Output: `(1/3, 1/3, 1/3, 5/3)`.
4. (c) Adding 10 to every entry leaves the centred values `(−1, −1, −1, 3)` unchanged, so the layer-normalised output does not change. For RMSNorm the entries become `(11, 11, 11, 15)`, the mean of squares becomes `(121·3+225)/4 = 147`, and the output becomes `(11, 11, 11, 15)/sqrt(149) ≈ (0.901, 0.901, 0.901, 1.229)`. RMSNorm changes: it is not shift invariant.

**Problem 3 (by hand, the state).** A `BatchNorm1d` layer for one feature has momentum 0.2 and starts at running mean 0 and running variance 1. In train mode it sees the batch `(4, 8)` and then the batch `(1, 3)`. Give the stored state after each batch, and the eval-mode normalised value of the input 3 (take epsilon as 0 for this last step).

Solution.

1. Batch `(4, 8)`: mean 6. Centred `(−2, 2)`. Sum of squares 8. The corrected observation for the running update uses divisor `B−1 = 1`: 8. The divisor-2 variance, 4, normalises this batch. The next step mixes the corrected observation with the old buffer.
2. Running mean: `0.8·0 + 0.2·6 = 1.2`. Running variance: `0.8·1 + 0.2·8 = 2.4`.
3. Batch `(1, 3)`: mean 2. Centred `(−1, 1)`. Sum of squares 2; divisor 1 gives 2.
4. Running mean: `0.8·1.2 + 0.2·2 = 0.96 + 0.4 = 1.36`. Running variance: `0.8·2.4 + 0.2·2 = 1.92 + 0.4 = 2.32`.
5. Eval mode on 3: `(3 − 1.36)/sqrt(2.32) = 1.64/sqrt(2.32) ≈ 1.0767`.
6. Check of reasonableness: both batches have means (6 and 2) far above the stored 1.36, because after two updates the state still holds `0.8² = 0.64` of its initial value 0.

**Problem 4 (find and repair the error).** A colleague's batch normalisation for a `(B, D)` input gives outputs that do not match PyTorch. Find the three errors in `batch_norm_buggy` and repair them.

<!-- run:NN11-19 -->
```python
import numpy as np
import torch

X = np.array([[1.0, 4.0], [3.0, 2.0], [5.0, 9.0]])
gamma = np.array([2.0, 0.5])
beta = np.array([1.0, -1.0])
eps = 1e-5


def batch_norm_buggy(X):
    mu = X.mean(axis=1, keepdims=True)        # bug 1: the mean of each row, not of each column
    var = X.var(axis=0, ddof=1)               # bug 2: divisor B - 1 in the forward pass
    return gamma * (X - mu) / (np.sqrt(var) + eps) + beta      # bug 3: eps outside the root


def batch_norm_fixed(X):
    mu = X.mean(axis=0, keepdims=True)        # one mean per feature, shape (1, D)
    var = X.var(axis=0, ddof=0, keepdims=True)    # divisor B
    return gamma * (X - mu) / np.sqrt(var + eps) + beta


bn = torch.nn.BatchNorm1d(2, eps=eps, dtype=torch.float64)
with torch.no_grad():
    bn.weight.copy_(torch.tensor(gamma))
    bn.bias.copy_(torch.tensor(beta))
reference = bn(torch.tensor(X)).detach().numpy()

np.set_printoptions(precision=6, suppress=True)
print("buggy\n", batch_norm_buggy(X))
print("fixed\n", batch_norm_fixed(X))
print("buggy: largest difference from torch:", f"{np.abs(batch_norm_buggy(X) - reference).max():.4f}")
print("fixed: equal to torch within 1e-12:", bool(np.abs(batch_norm_fixed(X) - reference).max() < 1e-12))
print("column sums of (buggy - beta) / gamma:", ((batch_norm_buggy(X) - beta) / gamma).sum(axis=0).round(6))
print("column sums of (fixed - beta) / gamma:", ((batch_norm_fixed(X) - beta) / gamma).sum(axis=0).round(6) + 0.0)
```

<!-- out:NN11-19 -->
```text
buggy
 [[-0.499993 -0.791988]
 [ 1.499998 -1.069337]
 [-0.99999  -0.722651]]
fixed
 [[-1.449485 -1.169841]
 [ 1.       -1.509524]
 [ 3.449485 -0.320634]]
buggy: largest difference from torch: 4.4495
fixed: equal to torch within 1e-12: True
column sums of (buggy - beta) / gamma: [-1.499993  0.832048]
column sums of (fixed - beta) / gamma: [0. 0.]
```

Solution. Bug 1: `X.mean(axis=1, keepdims=True)` is the mean of each row (each example). Batch normalisation needs the mean of each column: `axis=0`. The code runs because a `(3, 1)` array broadcasts against `(3, 2)`. Bug 2: `ddof=1` divides by `B−1`; the forward pass uses divisor B (`ddof=0`). Bug 3: epsilon is added after the root. The repaired function matches PyTorch within `1e-12`. The last two lines show a test that needs no reference implementation: undo gamma and beta, and each column must sum to zero. The buggy version gives `−1.499993` and `0.832048`; the repaired version gives `0` and `0`.

**Problem 5 (explain aloud).** A colleague asks: "Batch norm works so well for image models. Why does the Transformer use layer norm?" Answer in under a minute, without formulas.

Model answer. "Both do the same arithmetic: subtract a mean, divide by a standard deviation, apply a learned gain and shift. They differ in which numbers are pooled. Batch norm pools one feature over all the examples in the batch. So during training an example's output depends on the other examples, the layer needs a reasonably large batch, and for inference it must switch to stored running averages, which means two modes and extra state to keep correct. For language models, varying sequence lengths and padding require care: training statistics may mix positions and padding unless grouping is designed for them. Frozen-statistics BN can still perform singleton inference; generation batch size alone does not rule it out. Layer norm pools the features of a single token. Nothing outside that token is consulted, so batch size, padding and the other sentences cannot matter, training and inference compute the same function, and there is nothing to store except the gain and shift. The original Transformer applies it after each residual addition; most later models apply it before each sub-layer."

**Problem 6 (by hand, the backward pass).** A group `x = (0, 2)` with `epsilon = 3` and upstream adjoint at h `u = (4, 0)`. Compute `dx`. Then give the wrong answer obtained by treating the statistics as constants, and name a test that distinguishes them.

Solution.

1. Forward: mean 1, centred `(−1, 1)`, variance 1, `s = sqrt(1+3) = 2`, `h = (−1/2, 1/2)`.
2. `mean(u) = (4+0)/2 = 2`.
3. `u⊙h = (4·(−1/2), 0·(1/2)) = (−2, 0)`, so `mean(u⊙h) = −1`.
4. Bracket, coordinate 0: `u_0 − mean(u) − h_0·mean(u⊙h) = 4 − 2 − (−1/2)(−1) = 2 − 1/2 = 3/2`.
5. Bracket, coordinate 1: `0 − 2 − (1/2)(−1) = −2 + 1/2 = −3/2`.
6. Divide by `s = 2`: `dx = (3/4, −3/4)`.
7. Check: the sum is 0.
8. With the statistics treated as constants only `u/s` remains: `(2, 0)`. Its sum is 2, not 0. Test: a correct `dx` for a normalised group sums to zero; or compare with a central difference.
9. Notice that coordinate 1 received no upstream gradient (`u_1 = 0`) and still has `dx_1 = −3/4`: it influences the loss through the shared mean and variance.

**Problem 7 (coding).** Write a batch normalisation class for `(B, D)` inputs with PyTorch's conventions: train and eval behaviour, running statistics with momentum, the corrected stored variance, and a refusal of a batch of one in train mode. Test it against `torch.nn.BatchNorm1d` over several batches.

<!-- run:NN11-20 -->
```python
import numpy as np
import torch


class BatchNorm:
    """Batch normalisation for inputs of shape (B, D), with PyTorch's conventions."""

    def __init__(self, d, eps=1e-5, momentum=0.1):
        self.gamma = np.ones(d)
        self.beta = np.zeros(d)
        self.running_mean = np.zeros(d)
        self.running_var = np.ones(d)
        self.eps = eps
        self.momentum = momentum
        self.training = True

    def __call__(self, X):
        if self.training:
            B = X.shape[0]
            if B < 2:
                raise ValueError(f"train mode needs at least 2 examples, got {B}")
            mean = X.mean(axis=0)
            var = X.var(axis=0, ddof=0)                       # divisor B: used now
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * mean
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * var * B / (B - 1)
        else:
            mean, var = self.running_mean, self.running_var   # stored: used at inference
        return self.gamma * (X - mean) / np.sqrt(var + self.eps) + self.beta


rng = np.random.default_rng(1)
mine = BatchNorm(3)
ref = torch.nn.BatchNorm1d(3, dtype=torch.float64)
ok = True
for step in range(5):
    X = 2.0 * rng.standard_normal((6, 3)) + np.array([1.0, -2.0, 0.5])
    ok = ok and np.allclose(mine(X), ref(torch.tensor(X)).detach().numpy(), atol=1e-12, rtol=0)
print("train mode, 5 batches: outputs equal:", ok)
print("running mean equal:", np.allclose(mine.running_mean, ref.running_mean.numpy(), atol=1e-12, rtol=0),
      " running var equal:", np.allclose(mine.running_var, ref.running_var.numpy(), atol=1e-12, rtol=0))
print("running mean:", mine.running_mean.round(4), " running var:", mine.running_var.round(4))

mine.training = False
ref.eval()
one = np.array([[0.0, 0.0, 0.0]])
print("eval mode, one example: equal:", np.allclose(mine(one), ref(torch.tensor(one)).detach().numpy(), atol=1e-12, rtol=0),
      " output:", mine(one).round(4))
before = mine.running_mean.copy()
mine(rng.standard_normal((6, 3)))
print("eval mode leaves the state unchanged:", np.array_equal(before, mine.running_mean))
mine.training = True
try:
    mine(one)
except ValueError as e:
    print("train mode, one example ->", type(e).__name__, ":", e)
```

<!-- out:NN11-20 -->
```text
train mode, 5 batches: outputs equal: True
running mean equal: True  running var equal: True
running mean: [ 0.4071 -0.8699  0.0777]  running var: [2.1227 2.0944 1.383 ]
eval mode, one example: equal: True  output: [[-0.2794  0.6011 -0.0661]]
eval mode leaves the state unchanged: True
train mode, one example -> ValueError : train mode needs at least 2 examples, got 1
```

Solution notes. The class keeps two kinds of numbers apart: parameters (`gamma`, `beta`) and state (`running_mean`, `running_var`, `training`). In train mode it computes the batch mean and the divisor-B variance, updates the state with `(1 − momentum)·old + momentum·new`, using `var·B/(B−1)` for the stored variance, and normalises with the batch statistics. In eval mode it reads the state and writes nothing. The test runs five batches through both implementations: outputs and both running statistics agree. Then it checks eval mode on one example, checks that eval mode leaves the state unchanged, and checks that train mode refuses a single example with a `ValueError`.

**Problem 8 (machine learning connection).** At inference a batch normalisation that follows a linear layer can be removed by changing the linear layer's weights. Derive the new weights and verify numerically. Why is this impossible during training?

Solution.

1. The linear layer computes `z = Wx + b` (one row of W per output feature j). Eval-mode batch normalisation computes `y_j = a_j z_j + d_j` with `a_j = gamma_j/s_run,j` and `d_j = beta_j − gamma_j·mu_run,j/s_run,j` (section 7).
2. Substitute: `y_j = a_j (W_j·x + b_j) + d_j = (a_j W_j)·x + (a_j b_j + d_j)`.
3. So the folded layer has weights `W′ = diag(a) W` (row j of W multiplied by `a_j`) and bias `b′ = a⊙b + d`.

<!-- run:NN11-21 -->
```python
import numpy as np
import torch

torch.manual_seed(0)
linear = torch.nn.Linear(4, 3, dtype=torch.float64)
bn = torch.nn.BatchNorm1d(3, dtype=torch.float64)
with torch.no_grad():
    bn.weight.copy_(torch.tensor([1.5, -0.5, 2.0]))
    bn.bias.copy_(torch.tensor([0.1, 0.2, -0.3]))
    for _ in range(20):                                  # collect running statistics
        bn(linear(torch.randn(16, 4, dtype=torch.float64) * 2 + 1))
bn.eval()

# Fold: y = a * (W x + b) + d  =  (a W) x + (a b + d), with a and d from the frozen statistics.
with torch.no_grad():
    s_run = torch.sqrt(bn.running_var + bn.eps)
    a = bn.weight / s_run
    d = bn.bias - bn.weight * bn.running_mean / s_run
    folded = torch.nn.Linear(4, 3, dtype=torch.float64)
    folded.weight.copy_(a[:, None] * linear.weight)      # scale row j of W by a_j
    folded.bias.copy_(a * linear.bias + d)

    x = torch.randn(5, 4, dtype=torch.float64)
    two_layers = bn(linear(x))
    one_layer = folded(x)
    print("eval mode: folded layer equals linear + batch norm within 1e-12:",
          bool((two_layers - one_layer).abs().max() < 1e-12))
    print("a =", a.numpy().round(4), " d =", d.numpy().round(4))

    bn.train()
    in_train_mode = bn(linear(x))
    print("train mode: largest difference from the folded layer:", f"{(in_train_mode - one_layer).abs().max().item():.4f}")
```

<!-- out:NN11-21 -->
```text
eval mode: folded layer equals linear + batch norm within 1e-12: True
a = [ 1.1424 -0.5446  2.2738]  d = [-0.8876  0.286   0.7536]
train mode: largest difference from the folded layer: 2.4986
```

4. In eval mode the folded layer equals the two-layer computation within `1e-12`. One matrix multiplication replaces a multiplication and a normalisation, which is why deployed vision models "fold" their batch normalisations. Algorithm 2 of the batch normalisation paper ends with this replacement.
5. In train mode it fails (difference `2.4986` here): the batch statistics depend on the current batch, so there are no fixed `a` and `d` to fold.
6. The same folding does not apply to layer normalisation: its mean and scale depend on each input vector, in training and at inference alike, so it never becomes a fixed affine map.

**Problem 9 (hard).** Prove that for a group of two with epsilon zero, the normalised output is `(−1, 1)` or `(1, −1)` and the Jacobian `J` is the zero matrix. What does that say about a layer normalisation over `D = 2` features?

Solution.

1. Let `x = (a, b)` with `a ≠ b` (a constant group is excluded when epsilon is zero). Mean: `(a+b)/2`.
2. Centred: `c = ((a−b)/2, (b−a)/2) = (−t, t)` with `t = (b−a)/2 ≠ 0`.
3. Variance: `(t² + t²)/2 = t²`. Root: `s = |t|`.
4. `h = (−t/|t|, t/|t|)`: `(−1, 1)` if `t > 0` (that is, `b > a`), and `(1, −1)` if `t < 0`.
5. Jacobian: `J = (1/s)[I − 11ᵀ/2 − ccᵀ/(2s²)]`. The middle term: `I − 11ᵀ/2 = [[1/2, −1/2], [−1/2, 1/2]]`.
6. `ccᵀ = [[t², −t²], [−t², t²]]`, and `ccᵀ/(2s²) = [[1/2, −1/2], [−1/2, 1/2]]`.
7. The two are equal, so the bracket is the zero matrix and `J = 0`.
8. Check against section 5: with epsilon zero the rank is `n−2 = 0`. A 2-by-2 matrix of rank 0 is the zero matrix.
9. Meaning: the output is piecewise constant, so no gradient passes through such a layer. Section 7's snippet showed the trace of this with a small positive epsilon: the layer norm derivative was `1e-06`. For epsilon zero and a nonconstant width-D group, the core loses two directions. With positive epsilon it loses only the mean direction, giving rank `D−1`: width 2 still has one nonzero derivative direction, of gain `epsilon/s³`. When variance greatly exceeds epsilon that gain is weak relative to `1/s`. Width alone is not the complete condition.

## Notebook

The companion notebook is [pqNN11_normalization_and_state.ipynb](../../../notebooks/prereq_steps/pqNN11_normalization_and_state.ipynb) (source of truth: `pqNN11_normalization_and_state.py` in the same folder, in Jupytext percent format). It follows this chapter's order with NumPy only: one group by hand, the table normalised down its columns and across its rows, the grid picture, the three-term backward pass with a finite-difference check, a small batch normalisation class with running state, the train-mode and eval-mode bugs, the special directions of the Jacobian, RMSNorm, and the two block Jacobians. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the table, epsilon, the momentum, the batch-mate of the fixed example. It redraws this chapter's figures from the figure script and adds a plot you can change (the running statistics for your own momentum and batch size). It ends with five "Try it" exercises, each with a worked answer cell that runs.

## Sources

Every URL below was opened on 2026-12-08 and the cited statement was found in the text.

**Primary sources**

1. S. Ioffe and C. Szegedy, "Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift", arXiv:1502.03167 (version 3, 2 March 2015; ICML 2015). <https://arxiv.org/abs/1502.03167>. Accessed 2026-12-08. Algorithm 1 (mini-batch mean, mini-batch variance with divisor m, "normalize" with epsilon inside the root, "scale and shift"); section 2 (both Jacobians are needed; "ignoring the latter term would lead to the explosion described above"); section 3 ("two necessary simplifications"; gamma and beta "restore the representation power of the network"); section 3.1 ("we want the output to depend only on the input, deterministically"; "the unbiased variance estimate Var[x] = m/(m−1)·E_B[σ_B²]"; moving averages; Algorithm 2's replacement of the transform by one linear map); section 3.4 ("a training example is seen in conjunction with other examples in the mini-batch"). Used in: sections 1, 3, 7, 8, 9, the investigation and Problem 8.
2. J. L. Ba, J. R. Kiros and G. E. Hinton, "Layer Normalization", arXiv:1607.06450 (21 July 2016). <https://arxiv.org/abs/1607.06450>. Accessed 2026-12-08. Abstract ("we transpose batch normalization into layer normalization by computing the mean and variance used for normalization from all of the summed inputs to the neurons in a layer on a single training case"; "performs exactly the same computation at training and test times"; "the effect of batch normalization is dependent on the mini-batch size"); equation 3 (statistics over the H hidden units of a layer); section 3 ("does not impose any constraint on the size of a mini-batch and it can be used in the pure online regime with batch size 1"); Table 1 (invariance properties). Used in: sections 2, 5, 6, 7, 10.
3. A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser and I. Polosukhin, "Attention Is All You Need", arXiv:1706.03762 (first version 12 June 2017; version 7, 2 August 2023). <https://arxiv.org/abs/1706.03762v7>, text read at <https://arxiv.org/html/1706.03762v7>. Accessed 2026-12-08. Section 3.1: "We employ a residual connection around each of the two sub-layers, followed by layer normalization"; "the output of each sub-layer is LayerNorm(x + Sublayer(x))". Used in: section 10.
4. R. Xiong, Y. Yang, D. He, K. Zheng, S. Zheng, C. Xing, H. Zhang, Y. Lan, L. Wang and T.-Y. Liu, "On Layer Normalization in the Transformer Architecture", arXiv:2002.04745 (version 2, 29 June 2020; ICML 2020). <https://arxiv.org/abs/2002.04745>. Accessed 2026-12-08. Abstract (post-norm: "the expected gradients of the parameters near the output layer are large"; pre-norm: "the gradients are well-behaved at initialization"; warm-up removed for pre-norm); section 3.3 (pre-norm "puts the layer normalization inside the residual connection" and "uses a final layer normalization right before the prediction"); Lemma 2 in the [publisher PDF](https://proceedings.mlr.press/v119/xiong20b/xiong20b.pdf#page=6) bounds the expected squared hidden-state norm between `(1+l/2)d` and `(1+3l/2)d` at initialization, under the simplified model assumptions of section 3.3. Its expectation includes random inputs and initialization. The root mean square norm is the square root of that expected squared norm, so these bounds imply square-root-order, not linear-order, growth for it. Publisher PDF accessed 2026-12-08. Used in: section 10.
5. B. Zhang and R. Sennrich, "Root Mean Square Layer Normalization", arXiv:1910.07467 (16 October 2019; NeurIPS 2019). <https://arxiv.org/abs/1910.07467>. Accessed 2026-12-08. Equation 4 (`ā_i = a_i/RMS(a)·g_i`, `RMS(a) = sqrt((1/n) Σ a_i²)`); "When the mean of summed inputs is zero, RMSNorm is exactly equal to LayerNorm"; abstract ("we hypothesize that re-centering invariance in LayerNorm is dispensable"; "comparable performance against LayerNorm but reduces the running time by 7%∼64% on different models"); Table 1. Used in: section 5.
6. PyTorch Contributors, *PyTorch documentation*, version 2.15 (the installed version is torch 2.15.0), `torch.nn.BatchNorm1d`. <https://docs.pytorch.org/docs/2.15/generated/torch.nn.BatchNorm1d.html>. Accessed 2026-12-08. "the variance is calculated via the biased estimator, equivalent to torch.var(input, correction=0)"; "the value stored in the moving average of the variance is calculated via the unbiased estimator"; "The running estimates are kept with a default momentum of 0.1"; the update rule `x_new = (1 − momentum)·x + momentum·x_t`; "This momentum argument is different from one used in optimizer classes and the conventional notion of momentum"; gamma set to 1 and beta to 0 by default; `eps` default `1e-5`. Used in: sections 2, 6, 7, 8.
7. PyTorch Contributors, *PyTorch documentation*, version 2.15, `torch.nn.LayerNorm`. <https://docs.pytorch.org/docs/2.15/generated/torch.nn.LayerNorm.html>. Accessed 2026-12-08. The trailing-axis count is the length of `normalized_shape`, distinct from this lesson's feature width D; "The variance is calculated via the biased estimator, equivalent to torch.var(input, correction=0)"; "This layer uses statistics computed from input data in both training and evaluation modes"; weights initialised to 1 and biases to 0. Used in: sections 2, 7, 10.
8. PyTorch Contributors, *PyTorch documentation*, version 2.15, `torch.nn.RMSNorm`. <https://docs.pytorch.org/docs/2.15/generated/torch.nn.RMSNorm.html>. Accessed 2026-12-08. `y_i = x_i/RMS(x)·γ_i` with `RMS(x) = sqrt(ε + (1/n) Σ x_i²)`; "The RMS is taken over the last D dimensions". Used in: section 5.
9. NumPy Developers, *NumPy v2.5 Manual*, `numpy.var`. <https://numpy.org/doc/2.5/reference/generated/numpy.var.html>. Accessed 2026-12-08. "the divisor used in the calculation is N - ddof"; "By default ddof is zero"; with `ddof=1` the calculation "provides an unbiased estimate of the variance of the population". Used in: sections 2 and 8 and Problem 4.

**Secondary sources to expand with**

- A. Zhang, Z. C. Lipton, M. Li and A. J. Smola, *Dive into Deep Learning*, the section on batch normalization. <https://d2l.ai/chapter_convolutional-modern/batch-norm.html>. Accessed 2026-12-08. A from-scratch implementation with running statistics, applied to a small convolutional network, and a short part on layer normalisation; it states that batch normalisation "behaves differently during training and evaluation".
- S. Santurkar, D. Tsipras, A. Ilyas and A. Madry, "How Does Batch Normalization Help Optimization?", arXiv:1805.11604 (2018). <https://arxiv.org/abs/1805.11604>. Accessed 2026-12-08. Argues that the stability of layer input distributions "has little to do with the success of BatchNorm" and that it makes "the optimization landscape significantly smoother". Read it after the original paper, as an example of an explanation being tested and revised.
- Y. Wu and K. He, "Group Normalization", arXiv:1803.08494 (2018). <https://arxiv.org/abs/1803.08494>. Accessed 2026-12-08. A normaliser whose "computation is independent of batch sizes", motivated by the observation that "BN's error increases rapidly when the batch size becomes smaller". It adds the image-model view of the grouping question of section 2.
- The main tutorial's own treatments, listed under "Where this lives in real systems" above, which give the same mathematics on the repository's Transformer with measurements.

**Unverified**

- The pronunciation hints for the Greek letters are the usual English ones; no source was opened for them.
- The statements about where a batch of one arises in practice (a short last batch; a batch split over devices) are from general experience, not from a cited source.
- The remark that deployed vision models fold their batch normalisations rests on Algorithm 2 of source 1 for the mathematics; no deployment documentation was opened.
