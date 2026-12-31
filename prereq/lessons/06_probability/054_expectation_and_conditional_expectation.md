# 054 Expectation and conditional expectation

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each formula, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it.

## Prerequisites

Complete probability 051–053. Use finite probability weights, random variables, joint and marginal probability mass functions, conditional probabilities with positive denominators, and the countable regrouping result in 053. Lessons 015 and 037 supply geometric series and sequence limits; absolute convergence of weighted sums is introduced below. Python 031–036 supplies tuples, comprehensions, loops, and Fraction arithmetic. We first work on a finite sample space. Countable extensions and their additional assumptions are stated separately.

## Learning goals

Define expectation as a weighted sum and derive its basic rules. Explain why sums need no independence assumption but products generally do. Treat a conditional expectation as a random variable that is constant within the information groups. Prove the tower and cell-weighting identities. Distinguish an infinite nonnegative expectation from a signed expression that has no defined expectation, and distinguish a model mean from an observed average.

## A probability-weighted value is a model quantity

Let X:Ω→ℝ be a real random variable on a finite probability space. Define its **expectation**, or **mean**, by

```text
E[X] = Σ_(ω∈Ω) X(ω)p(ω).
```

The symbol E denotes an operation on random variables, not a new random outcome. Each outcome's value is multiplied by that outcome's probability, then the products are added. Probabilities are dimensionless, so expectation has the same units as X. Zero-probability outcomes contribute zero, even when their listed X values differ from all the others.

Consider four outcomes with weights `(1/8,3/8,1/4,1/4)` and X values `(0,2,4,8)` seconds. Their mean is `0+3/4+1+2=15/4` seconds. No outcome has value 15/4. A mean need not be a possible observation, a most likely value, or a promised result of the next trial.

Because the weights are nonnegative and total one, the mean lies between the smallest and largest values on the positive-probability outcomes. Multiply each lower or upper bound by its weight and sum to prove this. The argument describes a weighted balance point; it does not say how frequently a finite observed record will resemble that balance. Sampling convergence requires later theorems.

### Step by step: expectation as a weighted sum, one term at a time

This part takes the section above one idea at a time: the definition as a sum of products, what the units and the zero-probability outcomes do, why the mean lies between the smallest and largest values, and what a mean does not tell you.

#### Idea 1: the definition, term by term

**Say it aloud.** Read `E[X] = Σ_(ω∈Ω) X(ω)p(ω)` symbol by symbol as "E of X equals the sum, over omega in capital omega, of X of omega times p of omega". By meaning: "go through the outcomes; for each one multiply its value by its probability; add the products". Say "the expectation of X", "the expected value of X" or "the mean of X"; the three names are one thing. Do not read `E[X]` as "the value we expect to see": in the example below the expectation is a value that can never be seen. The square brackets are the usual way to write the input of `E`; they mean the same as round ones.

**How to think about it.** Ask these questions in order.

1. *What kind of object is `E[X]`?* One number. `X` is a function on outcomes (lesson 053); `E` takes that whole function, together with the probability model, and returns a single number.
2. *What are the inputs?* Two lists that line up: the value of `X` at each outcome and the probability of each outcome. Position `k` of one list must belong to the same outcome as position `k` of the other.
3. *What is fixed and what varies?* Inside the sum, `ω` varies over the outcomes. Once the sum is finished nothing varies: `E[X]` has no `ω` in it.
4. *What is the unit?* The unit of `X`. A probability is a pure number, so "seconds times probability" is seconds.
5. *What is the smallest example?* A constant: `X(ω)=c` for every outcome gives `E[X]=c`. Next smallest: a fair coin with `X(H)=1`, `X(T)=0`: `E[X]=1×1/2+0×1/2=1/2`.
6. *What would break it?* Weights that do not total one (then it is not a probability model), or lists that are out of step.
7. *What is it not saying?* It is not the most likely value, not the middle value, and not a forecast of the next observation.

**By hand, every step.** Four outcomes `ω1`, `ω2`, `ω3`, `ω4` with weights `1/8`, `3/8`, `1/4`, `1/4` and values `0`, `2`, `4`, `8` seconds.

1. Check the model: `1/8+3/8+1/4+1/4=1/8+3/8+2/8+2/8=8/8=1`. (Weights of a probability model total one.)
2. Product for `ω1`: `0×1/8=0`. (Value times weight.)
3. Product for `ω2`: `2×3/8=6/8=3/4`.
4. Product for `ω3`: `4×1/4=1`.
5. Product for `ω4`: `8×1/4=2`.
6. Add the products: `0+3/4+1+2=15/4`. (Definition of `E[X]`.)
7. As a decimal: `15/4=3.75` seconds.

Check by a different route: write every weight in eighths, `1/8, 3/8, 2/8, 2/8`, and compute `(1×0+3×2+2×4+2×8)/8=(0+6+8+16)/8=30/8=15/4`. This is the same sum with the common denominator taken out, and it is how a weighted average was computed in lesson 005. The check agrees.

| outcome | weight p(ω) | value X(ω) | product X(ω)p(ω) |
| --- | ---: | ---: | ---: |
| ω1 | 1/8 | 0 | 0 |
| ω2 | 3/8 | 2 | 3/4 |
| ω3 | 1/4 | 4 | 1 |
| ω4 | 1/4 | 8 | 2 |
| total | 1 | | 15/4 |

**Picture.** Look first at the horizontal line: it is the number line of values, with the four values 0, 2, 4, 8 marked. On each value stands a block whose height is that value's weight. Under each value the product "value × weight" is written; the four products total `15/4`. The triangle under the line marks `15/4=3.75`. If the line were a rigid beam and the blocks were real weights, the beam would balance on the triangle. Conclude: the mean is pulled toward heavy blocks and toward far-away blocks, and here it sits at a place where no block stands.

![A number line with four hatched blocks at 0, 2, 4 and 8 whose heights are the weights one eighth, three eighths, one quarter and one quarter, the products value times weight written under each, and a triangle at 15/4 marking the balance point](../../figures/054_balance_point.png)

**Moving picture.** [Expectation as a balance point](../../viz/pages/054_expectation_as_balance_point.html) Balance the weights 1/8, 3/8, 1/4, 1/4 at 0, 2, 4, 8 to find E[X] = 15/4. Compare E[X²] = 43/2 with (E[X])² = 225/16, then balance the joint table’s conditional means to recover E[Y] = 1. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, a weight slider, a function choice and a conditioning-row slider, 2 questions to answer before you look, and a Python program that prints the same numbers. Multiply each of the four values by its weight and add the products before opening the picture.

**In Python, line by line.** Plain Python with exact fractions first.

<!-- run:054-01 -->
```python
from fractions import Fraction as F

weights = (F(1, 8), F(3, 8), F(1, 4), F(1, 4))
values = (F(0), F(2), F(4), F(8))

print("weights total:", sum(weights))
mean = F(0)
for k, (p, x) in enumerate(zip(weights, values), start=1):
    product = p * x
    mean = mean + product
    print(f"outcome {k}: value {x} times weight {p} = {str(product):>3}   running total {mean}")
print("E[X] =", mean, "=", float(mean), "seconds")
print("smallest value", min(values), " largest value", max(values), " mean between them:", min(values) <= mean <= max(values))
print("is the mean one of the values?", mean in values)
```
<!-- out:054-01 -->
```text
weights total: 1
outcome 1: value 0 times weight 1/8 =   0   running total 0
outcome 2: value 2 times weight 3/8 = 3/4   running total 3/4
outcome 3: value 4 times weight 1/4 =   1   running total 7/4
outcome 4: value 8 times weight 1/4 =   2   running total 15/4
E[X] = 15/4 = 3.75 seconds
smallest value 0  largest value 8  mean between them: True
is the mean one of the values? False
```

- `weights` and `values` are tuples (fixed lists, lesson 033) in the same order: position 0 of each belongs to `ω1`.
- `zip(weights, values)` walks the two tuples in parallel and yields the pairs `(p, x)`: first `(1/8, 0)`, then `(3/8, 2)`, and so on. Say: "for each weight p with its value x".
- `enumerate(..., start=1)` adds a counter `k` that starts at 1, used only for printing.
- `product = p * x` is one term of the sum. `mean = mean + product` adds it to the running total. After the loop `mean` holds `15/4`.
- The last two lines test two facts from the section: the mean lies between the smallest and largest values, and it is not one of the possible values.

The same sum with NumPy. For two one-dimensional arrays, `np.dot(a, b)` multiplies matching positions and adds the products (lesson 021 called this the dot product of two vectors).

<!-- run:054-02 -->
```python
import numpy as np

weights = np.array([1 / 8, 3 / 8, 1 / 4, 1 / 4])
values = np.array([0.0, 2.0, 4.0, 8.0])
print("products:", weights * values)
print("sum of products:", (weights * values).sum())
print("np.dot(weights, values):", np.dot(weights, values))
print("values.mean() (equal weights):", values.mean())
```
<!-- out:054-02 -->
```text
products: [0.   0.75 1.   2.  ]
sum of products: 3.75
np.dot(weights, values): 3.75
values.mean() (equal weights): 3.5
```

- `weights * values` multiplies position by position and gives the array of the four products.
- `.sum()` adds them: `3.75`.
- `np.dot(weights, values)` does both steps at once.
- `values.mean()` adds the values and divides by how many there are. It gives `3.5`, not `3.75`. Equal weights `1/4` make this plain average the expectation. Unequal weights can give the same number for a particular list: weights `1/8, 1/2, 1/8, 1/4` total one and give `0+1+1/2+2=7/2=3.5`. The weights in this model give `3.75`, so use the model's weights rather than relying on a coincidence.

**Common mistake.** Averaging the values without their weights, or with the weights out of step. The plain average of the four values is `(0+2+4+8)/4=7/2=3.5`, which is the last line printed above. The model's mean is `15/4=3.75`. The plain average silently replaces the weights `1/8, 3/8, 1/4, 1/4` by `1/4, 1/4, 1/4, 1/4`. The second form of the mistake keeps the weights and sorts one list only:

<!-- run:054-03 -->
```python
from fractions import Fraction as F

weights = (F(1, 8), F(3, 8), F(1, 4), F(1, 4))
values = (F(0), F(2), F(4), F(8))
right = sum(p * x for p, x in zip(weights, values))
shuffled = sorted(weights)
wrong = sum(p * x for p, x in zip(shuffled, values))
print("weights in model order:", [str(p) for p in weights], "-> mean", right)
print("weights sorted alone  :", [str(p) for p in shuffled], "-> mean", wrong)
```
<!-- out:054-03 -->
```text
weights in model order: ['1/8', '3/8', '1/4', '1/4'] -> mean 15/4
weights sorted alone  : ['1/8', '1/4', '1/4', '3/8'] -> mean 9/2
```

Sorting the weights moved `3/8` from the value 2 to the value 8 and `1/4` from the value 8 to the value 2, and the "mean" changed from `15/4` to `9/2`. No error is raised: both lists still have four entries and the weights still total one. How to notice: print the pairs side by side, as the loop in snippet 054-01 does, and check one pair against the model. The repair: keep each value and its weight together from the start (a list of pairs, or a dictionary from value to mass), and never sort or filter one list without the other.

#### Idea 2: zero-probability outcomes and units

**How to think about it.** Add a fifth outcome with value 1000 seconds and probability 0. Its product is `1000×0=0`, so the sum does not change. The value can be anything finite; it is multiplied by zero. This is the first appearance of an idea the lesson uses later under the name "almost surely": changing a variable on outcomes of total probability zero changes no expectation.

For units, read the sum with them: `2 seconds × 3/8 = 3/4 second`. Each product is in seconds, so the total is in seconds. If someone reports a mean loss, a mean latency or a mean count, the unit is the unit of the thing averaged.

#### Idea 3: the mean lies between the smallest and largest values

**Say it aloud.** "If every value is at least m and at most M, then the expectation is at least m and at most M."

**By hand, every step.** *To show:* `m≤E[X]≤M`, where `m` is the smallest and `M` the largest value on the outcomes of positive probability. *May assume:* `p(ω)≥0` for every outcome and `Σ_ω p(ω)=1`.

1. For each outcome with positive probability, `m≤X(ω)`. (Definition of `m` as the smallest value.)
2. Multiply both sides by `p(ω)`: `m p(ω)≤X(ω)p(ω)`. (Multiplying an inequality by a nonnegative number keeps its direction, lesson 007. The hypothesis `p(ω)≥0` is used here.)
3. For an outcome with probability zero both sides are zero, so the inequality `m p(ω)≤X(ω)p(ω)` holds for it too.
4. Add the inequalities over all outcomes: `Σ_ω m p(ω)≤Σ_ω X(ω)p(ω)`. (Adding inequalities that point the same way.)
5. Left side: `Σ_ω m p(ω)=m Σ_ω p(ω)=m×1=m`. (Factor out the constant `m`; the weights total one. The second hypothesis is used here.)
6. Right side: `E[X]`. (Definition.) So `m≤E[X]`.
7. The same six steps with `X(ω)≤M` give `E[X]≤M`.

With the numbers: `m=0`, `M=8`, and `0≤15/4≤8`. A tighter check of step 5: `Σ 0×p=0` and `Σ 8×p=8(1/8+3/8+1/4+1/4)=8`.

What breaks without the hypotheses: with a negative "weight" the claim fails. Weights `3/2` and `−1/2` total one; with values 0 and 8 the weighted sum is `0×3/2+8×(−1/2)=−4`, which is below the smallest value.

#### Idea 4: what a mean does not tell you

**How to think about it.** Four separate things are easy to run together.

1. *The mean of the model*, `E[X]=15/4`: a number computed from weights and values. No data are involved.
2. *The most likely value*: the value with the largest mass. Here it is 2 (mass `3/8`). It is not `15/4`.
3. *An observed value*: what one run produces. It is one of 0, 2, 4, 8, never `15/4`.
4. *An observed average*: the sum of many observed values divided by how many. It varies from record to record. Lesson 058 proves when and how it comes close to `E[X]`; nothing in this lesson promises that.

**Why a researcher cares.** The quantity a model is trained to make small is an expectation: the mean of a loss over the data. The main tutorial writes it in [Chapter 16, section 16.2](../../../tutorial/16_probability_and_information_theory.md) as `E_{x∼p}[f(x)] = Σ_x p(x) f(x)` with the example `0.5 + 0.6 + 0.6 = 1.7`, and says "Almost every quantity in this chapter is an expectation of a logarithm". Section 16.6 of that chapter defines cross-entropy as `E_{x∼p}[−log q(x)]`. The snippet computes a loss as an expectation over data in two ways: from a table of kinds of example with their probabilities, and from a list of examples in which each kind appears as often as its probability says.

<!-- run:054-04 -->
```python
from fractions import Fraction as F

kinds = {"short": (F(1, 2), F(1, 5)), "medium": (F(1, 4), F(9, 10)), "long": (F(1, 8), F(12, 5)), "rare": (F(1, 8), F(4))}
expected_loss = F(0)
for name, (probability, loss) in kinds.items():
    expected_loss += probability * loss
    print(f"{name:>6}: probability {str(probability):>3} times loss {str(loss):>4} = {str(probability * loss):>4}")
print("expected loss over the data distribution:", expected_loss, "=", float(expected_loss))

dataset = ["short"] * 4 + ["medium"] * 2 + ["long"] + ["rare"]
losses = [kinds[name][1] for name in dataset]
print("dataset of", len(dataset), "examples; mean of the listed losses:", sum(losses) / len(losses))
print("share of the expected loss that comes from the rare kind:", (kinds["rare"][0] * kinds["rare"][1]) / expected_loss)
```
<!-- out:054-04 -->
```text
 short: probability 1/2 times loss  1/5 = 1/10
medium: probability 1/4 times loss 9/10 = 9/40
  long: probability 1/8 times loss 12/5 = 3/10
  rare: probability 1/8 times loss    4 =  1/2
expected loss over the data distribution: 9/8 = 1.125
dataset of 8 examples; mean of the listed losses: 9/8
share of the expected loss that comes from the rare kind: 4/9
```

- `kinds` maps each kind of example to a pair (probability, loss). The losses are in some loss unit; lesson 072 and tutorial chapter 16 use nats.
- The loop is the definition: probability times loss, added up.
- `["short"] * 4` is a list with four copies. The dataset has 8 examples in which each kind's share equals its probability (`4/8`, `2/8`, `1/8`, `1/8`), so the plain mean of the 8 listed losses equals the expectation. A plain mean over a dataset is an expectation in which every listed example has weight `1/8`.
- The last line shows that the rare kind, one example in eight, contributes `4/9` of the expected loss: more than any other kind, including the kind that makes up half of the data.

In real code the plain mean is one line: [code/transformer.py](../../../code/transformer.py) line 349 is `return loss[keep].mean()`, the mean of the per-token losses over the kept (non-padding) tokens, each with equal weight. When this idea is misunderstood, two reported "mean losses" are compared although they weight the examples differently (per token against per sentence, for example), or a mean is read as a typical value when a few rare examples carry most of it.

## Group outcomes before or after applying a function

If X has mass function p_X(x)=P(X=x), outcomes with the same value can be grouped:

```text
E[X] = Σ_x x p_X(x),
E[g(X)] = Σ_x g(x)p_X(x).
```

The second identity is the **grouped-function rule**. To prove it, split Ω into the disjoint events {X=x}. Inside each event g(X(ω)) is the same number g(x), so factor it from that event's weighted sum. The remaining weight is p_X(x). A separate probability table for g(X) is unnecessary, although constructing one gives the same answer by regrouping again.

For the four-outcome example, `E[X²]=0+4(3/8)+16(1/4)+64(1/4)=43/2` square seconds. But `(E[X])²=225/16` square seconds. These are different operations: first square each outcome and average, or first average and then square. A nonlinear function cannot generally be moved outside expectation. Even their units agreeing does not make the quantities equal.

For a constant c, E[c]=c because the weights total one. If X≤Y at every positive-probability outcome, then E[X]≤E[Y] by summing the nonnegative differences. Applying this to −|X|≤X≤|X| gives `|E[X]|≤E[|X|]`. These inequalities follow from positive weights, not from independence.

### Step by step: grouping, and why E[g(X)] is not g(E[X])

This part proves the grouped formula slowly, computes one expectation by three routes, puts `E[X²]` beside `(E[X])²`, and slows down the three small facts at the end of the section.

#### Idea 1: group the outcomes that share a value

**Say it aloud.** Read `E[X] = Σ_x x p_X(x)` as "E of X equals the sum over the values x of x times the mass of X at x". By meaning: "each possible value, weighted by how much probability sits on it". Read `E[g(X)] = Σ_x g(x)p_X(x)` as "E of g of X equals the sum over x of g of x times the mass at x": "apply g to each value, then weight by the mass of the original value". Note which letter is which: capital `X` is the variable, small `x` is a value it can take, and `p_X` is the mass function of lesson 053.

**How to think about it.**

1. *What is new compared with the definition?* The definition sums over outcomes. This formula sums over values. Several outcomes may share a value; grouping them replaces their separate weights by one mass.
2. *Why is it allowed?* A finite sum can be added in any grouping (commutative and associative laws). For countable ranges, lesson 053's regrouping fact does the same job when the terms are nonnegative.
3. *What does the second formula save?* To average `g(X)` you do not need the law of `g(X)`. The law of `X` is enough.
4. *What is fixed and what varies?* `g` and the law are fixed; `x` runs over the values of `X`.
5. *What is it not saying?* It does not say `E[g(X)]=g(E[X])`. Idea 2.

**By hand, every step.** The proof of `E[g(X)]=Σ_x g(x)p_X(x)`.

1. `E[g(X)]=Σ_ω g(X(ω))p(ω)`. (Definition of expectation, applied to the variable `g(X)`.)
2. Sort the outcomes into the events `{X=x}`, one event per value `x`. Every outcome is in exactly one of them. (`X` is a function; lesson 053.)
3. `Σ_ω g(X(ω))p(ω)=Σ_x [Σ_(ω∈{X=x}) g(X(ω))p(ω)]`. (A finite sum may be grouped.)
4. Inside the event `{X=x}`, `X(ω)=x`, so `g(X(ω))=g(x)`, the same number for every outcome of the event. (Definition of the event.)
5. `Σ_(ω∈{X=x}) g(x)p(ω)=g(x) Σ_(ω∈{X=x}) p(ω)`. (Factor out the common factor `g(x)`: distributive law.)
6. `Σ_(ω∈{X=x}) p(ω)=P(X=x)=p_X(x)`. (Additivity; definition of the PMF.)
7. So `E[g(X)]=Σ_x g(x)p_X(x)`.

Taking `g(x)=x` gives the first formula.

Now numbers. Use the four-outcome model and `g(x)=(x−4)²`, the squared distance from 4. The values of `X` are 0, 2, 4, 8, all different, so `p_X(0)=1/8`, `p_X(2)=3/8`, `p_X(4)=1/4`, `p_X(8)=1/4`.

Route A, over outcomes with `g` applied first:

1. `g(0)=(0−4)²=16`. `g(2)=(2−4)²=4`. `g(4)=0`. `g(8)=(8−4)²=16`.
2. Products: `16×1/8=2`. `4×3/8=3/2`. `0×1/4=0`. `16×1/4=4`.
3. Sum: `2+3/2+0+4=15/2`.

Route B, through the law of `W=g(X)` (lesson 053's pushforward):

4. `W` takes the value 16 at `ω1` and `ω4`: mass `1/8+1/4=3/8`. It takes 4 at `ω2`: mass `3/8`. It takes 0 at `ω3`: mass `1/4`. Check: `3/8+3/8+1/4=1`.
5. `E[W]=16×3/8+4×3/8+0×1/4=6+3/2+0=15/2`.

Both routes give `15/2`. Route B merged the two outcomes with `g=16` before multiplying; Route A multiplied first. That is "group before or after applying a function", the section's title.

**In Python, line by line.**

<!-- run:054-05 -->
```python
from fractions import Fraction as F

p_X = {0: F(1, 8), 2: F(3, 8), 4: F(1, 4), 8: F(1, 4)}

def g(x):
    return (x - 4) ** 2

route_a = F(0)
for x, mass in p_X.items():
    route_a += g(x) * mass
    print(f"x = {x}: g(x) = {g(x):>2}, mass {mass}, product {str(g(x) * mass):>3}")
print("route A, sum of g(x) p_X(x):", route_a)

p_W = {}
for x, mass in p_X.items():
    p_W[g(x)] = p_W.get(g(x), F(0)) + mass
print("law of W = g(X):", {w: str(m) for w, m in sorted(p_W.items())})
route_b = sum(w * mass for w, mass in p_W.items())
print("route B, sum of w p_W(w):", route_b)
print("equal:", route_a == route_b)
```
<!-- out:054-05 -->
```text
x = 0: g(x) = 16, mass 1/8, product   2
x = 2: g(x) =  4, mass 3/8, product 3/2
x = 4: g(x) =  0, mass 1/4, product   0
x = 8: g(x) = 16, mass 1/4, product   4
route A, sum of g(x) p_X(x): 15/2
law of W = g(X): {0: '1/4', 4: '3/8', 16: '3/8'}
route B, sum of w p_W(w): 15/2
equal: True
```

- `p_X` is the law of `X` as a dictionary from value to mass.
- The first loop is the grouped-function rule: `g(x) * mass` for each value.
- The second loop builds the law of `W=g(X)` by the pushforward of lesson 053: the mass of `x` is added at the label `g(x)`. The two values 0 and 8 both land on 16.
- `route_b` is the plain expectation of `W` from its own law.

#### Idea 2: square-then-average is not average-then-square

**Say it aloud.** `E[X²]` is "the expectation of X squared": square every value, then average. `(E[X])²` is "the square of the expectation of X": average, then square the one number. Say the order of the two operations aloud; the notation hides it in the placement of one small `2`.

**How to think about it.**

1. *What kind of objects?* Both are numbers, both in square seconds here. Equal units do not make them equal.
2. *Which is larger?* For squaring, `E[X²]≥(E[X])²` always. The difference is the average squared distance from the mean; lesson 055 names it the variance and proves that it cannot be negative.
3. *When are they equal?* When `X` takes one value with probability one.
4. *What is the general rule?* For a nonlinear `g`, `E[g(X)]` and `g(E[X])` generally differ. For `g(x)=ax+b` they agree; that is linearity, the next section.

**By hand, every step.**

1. Squares of the values: `0²=0`, `2²=4`, `4²=16`, `8²=64`.
2. Products with the masses: `0×1/8=0`. `4×3/8=12/8=3/2`. `16×1/4=4`. `64×1/4=16`.
3. `E[X²]=0+3/2+4+16=43/2`. (Grouped-function rule with `g(x)=x²`.)
4. `(E[X])²=(15/4)²=225/16`. (Square numerator and denominator.)
5. Compare over the denominator 16: `43/2=344/16`. `344/16≠225/16`.
6. The gap: `344/16−225/16=119/16`, about `7.44` square seconds.

Check by a different route: the average squared distance from the mean. Distances from `15/4`: `0−15/4=−15/4`, `2−15/4=−7/4`, `4−15/4=1/4`, `8−15/4=17/4`. Squares: `225/16`, `49/16`, `1/16`, `289/16`. Weighted: `(225/16)(1/8)+(49/16)(3/8)+(1/16)(1/4)+(289/16)(1/4)=225/128+147/128+2/128+578/128=952/128=119/16`. The check agrees with the gap in step 6.

**Picture.** Look first at the grey curve: it is `g(x)=x²`. The four circles sit on the curve at the four values of `X`; a larger circle means a larger weight. The dashed horizontal line is at height `E[X²]=21.5`: the weighted average of the circles' heights. The square marker is on the curve above `E[X]=3.75`, at height `(E[X])²≈14.06`. The double arrow on the left shows the gap `119/16`. Conclude: averaging the heights of points on a curved graph does not land on the curve; for a curve that bends upward it lands above.

![The parabola y equals x squared with four circles at x equal to 0, 2, 4 and 8, a dashed horizontal line at 21.5 for the mean of the squares, and a square marker on the curve at x equal to 3.75 for the square of the mean](../../figures/054_square_then_average.png)

**In Python, line by line.**

<!-- run:054-06 -->
```python
import math
from fractions import Fraction as F

import numpy as np

p_X = {0: F(1, 8), 2: F(3, 8), 4: F(1, 4), 8: F(1, 4)}
mean = sum(x * m for x, m in p_X.items())
second = sum(x * x * m for x, m in p_X.items())
print("E[X] =", mean, "  E[X^2] =", second, "  (E[X])^2 =", mean ** 2, "  gap =", second - mean ** 2)

values = np.array([0.0, 2.0, 4.0, 8.0])
masses = np.array([1 / 8, 3 / 8, 1 / 4, 1 / 4])
print("NumPy: E[X^2] =", np.dot(masses, values ** 2), "  (E[X])^2 =", np.dot(masses, values) ** 2)

q = [0.6, 0.3, 0.1]
weight = [0.5, 0.25, 0.25]
mean_of_losses = sum(w * -math.log(p) for w, p in zip(weight, q))
loss_of_mean = -math.log(sum(w * p for w, p in zip(weight, q)))
print(f"average of -ln q: {mean_of_losses:.4f}   -ln of the average q: {loss_of_mean:.4f}")
```
<!-- out:054-06 -->
```text
E[X] = 15/4   E[X^2] = 43/2   (E[X])^2 = 225/16   gap = 119/16
NumPy: E[X^2] = 21.5   (E[X])^2 = 14.0625
average of -ln q: 1.1321   -ln of the average q: 0.9163
```

- `second = sum(x * x * m ...)` squares each value before weighting. `mean ** 2` squares after.
- `values ** 2` squares every entry of the array; `np.dot(masses, values ** 2)` is `E[X²]`.
- The last five lines repeat the comparison for a different nonlinear function, `g(q)=−ln q`, the loss of a model that gave probability `q` to the token that occurred (`math.log` is the natural logarithm, lesson 014). Three probabilities `0.6, 0.3, 0.1` occur with weights `1/2, 1/4, 1/4`. The average loss is `1.1321`; the loss of the average probability is `0.9163`.

**Common mistake.** Moving a nonlinear function through an average. Writing `E[X²]=(E[X])²` gives `225/16≈14.06` where the true value is `43/2=21.5`. In machine-learning code the same slip is "average the probabilities, then take the logarithm" in place of "take the logarithm of each, then average": `0.9163` in place of `1.1321` in the output above. How to notice: ask which operation is done first, and test on two unequal values. The repair: apply `g` to each value first, then weight and add.

#### Idea 3: three small facts and where each comes from

**By hand, every step.**

*`E[c]=c` for a constant `c`.*

1. `E[c]=Σ_ω c p(ω)`. (Definition, with `X(ω)=c` for all `ω`.)
2. `=c Σ_ω p(ω)`. (Factor out `c`.)
3. `=c×1=c`. (Weights total one.)

*If `X≤Y` at every outcome of positive probability, then `E[X]≤E[Y]`.*

1. `Y(ω)−X(ω)≥0` at those outcomes. (Hypothesis.)
2. `(Y(ω)−X(ω))p(ω)≥0` at every outcome. (Nonnegative times nonnegative; at zero-probability outcomes the product is zero.)
3. `Σ_ω (Y(ω)−X(ω))p(ω)≥0`. (A sum of nonnegative terms is nonnegative.)
4. `Σ_ω Y(ω)p(ω)−Σ_ω X(ω)p(ω)≥0`. (Split the finite sum.)
5. `E[Y]−E[X]≥0`, that is `E[X]≤E[Y]`.

*`|E[X]|≤E[|X|]`.*

1. For every real number, `−|x|≤x≤|x|`. (Lesson 003: a number lies between minus its magnitude and its magnitude.)
2. So `−|X|≤X≤|X|` at every outcome.
3. Apply the previous fact twice: `E[−|X|]≤E[X]≤E[|X|]`.
4. `E[−|X|]=−E[|X|]`. (Factor out `−1`.)
5. `−E[|X|]≤E[X]≤E[|X|]`, which says `|E[X]|≤E[|X|]`.

With numbers, take `D=X−4`, with values `−4, −2, 0, 4`. `E[D]=−4/8−6/8+0+4/4=−1/2−3/4+1=−1/4`. `E[|D|]=4/8+6/8+0+1=9/4`. And `|−1/4|=1/4≤9/4`. The left side is small because negative and positive values cancel inside `E[D]`; inside `E[|D|]` nothing cancels.

**Why a researcher cares.** Perplexity is the standard example of order of operations. [Chapter 16, section 16.7](../../../tutorial/16_probability_and_information_theory.md) defines it as the exponential of the mean loss, `PPL = exp(CE)`, and its worked line is `CE = 1.7678 nats -> PPL = exp(CE) = 5.858`. Averaging first and then exponentiating is not the same as exponentiating each token's loss and then averaging; the exponential is nonlinear, as squaring is. A reported number can change by a large factor depending on which was done, and a paper's table is only comparable with yours if both used the same order. The inequality `|E[X]|≤E[|X|]` is the reason a mean error near zero says little: positive and negative errors cancel in the mean and do not cancel in the mean absolute error.

## Linearity describes simultaneous variables without assuming independence

For constants a,b and random variables X,Y on the same finite space,

```text
E[aX+bY] = aE[X]+bE[Y].
```

Expand the definition: `Σ_ω [aX(ω)+bY(ω)]p(ω)`. Distribute each product and split the finite sum. This proof has used only algebra. X and Y may be independent, dependent, equal, or negatives of one another.

For a charge C=3+2X in currency units with X counted in hours and coefficient two currency units per hour, `E[C]=3+2E[X]`. Interpret the coefficient's units before adding the two terms. In the four-outcome numerical example, the corresponding affine expression 3+2X has mean 21/2.

Dependence matters for the full distribution of a sum, but not for this identity. If Y=−X, their sum is identically zero and E[X+Y]=E[X]−E[X]=0. No attempt to separate their joint probabilities was needed. The same finite-sum reasoning proves `E[Σ_i X_i]=Σ_i E[X_i]` for any fixed finite number of variables.

### Step by step: linearity, proved slowly and tested on dependent variables

**A correction to the text above.** The phrase "affine expression" needs its meaning stated here. An **affine expression** is a constant plus a constant multiple of a variable: `a+bX`, as in [lesson 012](../02_algebra/012_simultaneous_equations.md). In `3+2X`, the constant is `a=3` and the multiplier is `b=2`. Its expectation is `a+bE[X]`; for this example, `3+2(15/4)=3+15/2=21/2`, as the original calculation says.

This part proves `E[aX+bY]=aE[X]+bE[Y]` one algebra step at a time, points at the place where independence would have been used if it were needed (there is none), tests the identity on a table of dependent variables, and uses it for a real estimate: the mean loss of a minibatch.

#### Idea 1: the proof, with every step named

**Say it aloud.** Read `E[aX+bY] = aE[X]+bE[Y]` as "the expectation of a X plus b Y equals a times the expectation of X plus b times the expectation of Y". By meaning: "constants come out, and the mean of a sum is the sum of the means". The property is called **linearity of expectation**. Say "for any X and Y on the same finite probability space", and do not add "independent": the statement has no such hypothesis.

**How to think about it.**

1. *What kind of statement is it?* An identity: true for all constants `a`, `b` and all random variables `X`, `Y` defined on one finite probability space.
2. *What does "on the same space" do?* It makes `aX+bY` meaningful: at each outcome `ω` there is one number `X(ω)` and one number `Y(ω)`, and the new variable has the value `aX(ω)+bY(ω)` there.
3. *What is fixed and what varies?* `a`, `b`, `X`, `Y` are fixed. Inside the sums `ω` varies.
4. *What would have to be true for independence to matter?* The proof would have to use the joint law of `X` and `Y` somewhere. Watch for it. It never appears: the proof only handles one outcome at a time.
5. *What is the smallest example?* `Y=−X`. Then `X+Y` is the constant 0 and `E[X]+E[−X]=E[X]−E[X]=0`. The two variables are as dependent as two variables can be.
6. *What is it not saying?* It says nothing about the law of `X+Y` beyond its mean, and nothing about `E[XY]` or `E[(X+Y)²]`.

**By hand, every step.** *To show:* `E[aX+bY]=aE[X]+bE[Y]`. *May assume:* the definition of `E`, and the laws of arithmetic for finite sums.

1. `E[aX+bY]=Σ_ω [aX(ω)+bY(ω)] p(ω)`. (Definition of expectation for the variable `aX+bY`.)
2. `=Σ_ω [aX(ω)p(ω)+bY(ω)p(ω)]`. (Distributive law inside each term: `(u+v)p=up+vp`.)
3. `=Σ_ω aX(ω)p(ω)+Σ_ω bY(ω)p(ω)`. (A finite sum of sums may be split: commutative and associative laws of addition.)
4. `=a Σ_ω X(ω)p(ω)+b Σ_ω Y(ω)p(ω)`. (A constant factor comes out of a finite sum: distributive law.)
5. `=aE[X]+bE[Y]`. (Definition of expectation, twice.)

Each step used only arithmetic on the numbers `X(ω)`, `Y(ω)`, `p(ω)` at one outcome, or the rearrangement of a finite sum. No step multiplied probabilities of different events, and no step used `P(X=x,Y=y)`. That is why the relation between `X` and `Y` is irrelevant.

Now with numbers: the four-outcome model with weights `1/8, 3/8, 1/4, 1/4`, `X=(0,2,4,8)`, and a second variable `Y=(1,0,5,2)` chosen arbitrarily. Take `a=2`, `b=3`.

1. `E[X]=15/4`. (Earlier part.)
2. `E[Y]=1×1/8+0×3/8+5×1/4+2×1/4=1/8+0+10/8+4/8=15/8`.
3. Right side: `2×15/4+3×15/8=30/4+45/8=60/8+45/8=105/8`.
4. Left side, outcome by outcome: `2X+3Y` has the values `2×0+3×1=3`, `2×2+3×0=4`, `2×4+3×5=23`, `2×8+3×2=22`.
5. `E[2X+3Y]=3×1/8+4×3/8+23×1/4+22×1/4=3/8+12/8+46/8+44/8=105/8`.
6. Both sides are `105/8`.

The section's affine example: `E[3+2X]`. The constant 3 is a random variable with `E[3]=3`, so `E[3+2X]=3+2E[X]=3+2×15/4=3+15/2=21/2`. Check from the values `3, 7, 11, 19`: `3/8+21/8+11/4+19/4=3/8+21/8+22/8+38/8=84/8=21/2`.

For any fixed finite number of variables the same proof gives `E[Σ_i X_i]=Σ_i E[X_i]`: apply the two-variable case to `(X_1+…+X_{n−1})+X_n` and repeat (induction, lesson 010).

**In Python, line by line.**

<!-- run:054-07 -->
```python
from fractions import Fraction as F

weights = (F(1, 8), F(3, 8), F(1, 4), F(1, 4))
X = (F(0), F(2), F(4), F(8))
Y = (F(1), F(0), F(5), F(2))
a, b = 2, 3

def E(variable):
    return sum(p * v for p, v in zip(weights, variable))

combined = tuple(a * x + b * y for x, y in zip(X, Y))
print("values of 2X + 3Y, outcome by outcome:", [str(v) for v in combined])
print("left side  E[2X + 3Y]    =", E(combined))
print("right side 2 E[X] + 3 E[Y] =", a * E(X), "+", b * E(Y), "=", a * E(X) + b * E(Y))

negative = tuple(-x for x in X)
total = tuple(x + n for x, n in zip(X, negative))
print("Y = -X: values of X + Y:", [str(v) for v in total], " E[X + Y] =", E(total), " E[X] + E[Y] =", E(X) + E(negative))
print("E[3 + 2X] =", E(tuple(3 + 2 * x for x in X)), " 3 + 2 E[X] =", 3 + 2 * E(X))
```
<!-- out:054-07 -->
```text
values of 2X + 3Y, outcome by outcome: ['3', '4', '23', '22']
left side  E[2X + 3Y]    = 105/8
right side 2 E[X] + 3 E[Y] = 15/2 + 45/8 = 105/8
Y = -X: values of X + Y: ['0', '0', '0', '0']  E[X + Y] = 0  E[X] + E[Y] = 0
E[3 + 2X] = 21/2  3 + 2 E[X] = 21/2
```

- `def E(variable):` is the definition of expectation for a variable given as a tuple of values in outcome order.
- `combined = tuple(a * x + b * y for x, y in zip(X, Y))` builds the new variable `2X+3Y` outcome by outcome. This is what "on the same space" means in code: `x` and `y` come from the same position.
- `negative` is the variable `−X`; `total` is `X+(−X)`, which is 0 at every outcome.

#### Idea 2: the test on a dependent joint table, against the product rule

**How to think about it.** A stronger test uses variables given by a joint table (lesson 053) in which the dependence is visible. This table is used for the rest of the lesson. `X` and `Y` each take the values 0, 1, 2; the cells are in tenths.

| X \ Y | Y=0 | Y=1 | Y=2 | p_X(x) |
| --- | ---: | ---: | ---: | ---: |
| X=0 | 2/10 | 1/10 | 0 | 3/10 |
| X=1 | 1/10 | 2/10 | 1/10 | 4/10 |
| X=2 | 0 | 1/10 | 2/10 | 3/10 |
| p_Y(y) | 3/10 | 4/10 | 3/10 | 1 |

The cell `(0,2)` is 0 while `p_X(0)p_Y(2)=(3/10)(3/10)=9/100`, so `X` and `Y` are dependent (lesson 053: a zero cell with positive margins). Large `X` tends to come with large `Y`.

**By hand, every step.**

1. `E[X]=0×3/10+1×4/10+2×3/10=0+4/10+6/10=1`. (From the margin `p_X`.)
2. `E[Y]=0×3/10+1×4/10+2×3/10=1`. (From the margin `p_Y`.)
3. So linearity predicts `E[X+Y]=1+1=2`.
4. Compute `E[X+Y]` directly from the joint table, cell by cell, value `x+y` times mass:
   `(0+0)×2/10=0`; `(0+1)×1/10=1/10`; `(0+2)×0=0`;
   `(1+0)×1/10=1/10`; `(1+1)×2/10=4/10`; `(1+2)×1/10=3/10`;
   `(2+0)×0=0`; `(2+1)×1/10=3/10`; `(2+2)×2/10=8/10`.
5. Sum: `(0+1+0+1+4+3+0+3+8)/10=20/10=2`. Linearity holds, as it must.
6. Now the product. `E[X]E[Y]=1×1=1`.
7. `E[XY]` from the table, value `xy` times mass; only cells with both `x` and `y` nonzero contribute:
   `(1×1)×2/10=2/10`; `(1×2)×1/10=2/10`; `(2×1)×1/10=2/10`; `(2×2)×2/10=8/10`.
8. Sum: `14/10=7/5`. And `7/5≠1`. The product rule fails for this dependent pair.

So on one table: the sum needs only the margins; the product needs the cells. The section after next treats the product.

**Common mistake.** Using linearity for something that is not linear. `E[(X+Y)²]` is not `E[X²]+E[Y²]`. On the table: `E[X²]=0×3/10+1×4/10+4×3/10=16/10=8/5`, and `E[Y²]=8/5` the same way, so the wrong answer is `16/5`. The right answer expands the square first: `(X+Y)²=X²+2XY+Y²`, and then linearity applies to the three terms: `E[(X+Y)²]=E[X²]+2E[XY]+E[Y²]=8/5+14/5+8/5=30/5=6`. The cross term `2E[XY]` is the part the mistake drops. The snippet checks the value 6 directly from the cells.

<!-- run:054-08 -->
```python
from fractions import Fraction as F

joint = {(0, 0): F(2, 10), (0, 1): F(1, 10), (0, 2): F(0),
         (1, 0): F(1, 10), (1, 1): F(2, 10), (1, 2): F(1, 10),
         (2, 0): F(0),     (2, 1): F(1, 10), (2, 2): F(2, 10)}

def E(g):
    return sum(g(x, y) * mass for (x, y), mass in joint.items())

EX, EY = E(lambda x, y: x), E(lambda x, y: y)
print("E[X] =", EX, "  E[Y] =", EY)
print("E[X + Y] from the cells =", E(lambda x, y: x + y), "   E[X] + E[Y] =", EX + EY)
print("E[2X + 3Y] from the cells =", E(lambda x, y: 2 * x + 3 * y), "   2 E[X] + 3 E[Y] =", 2 * EX + 3 * EY)
print("E[XY] from the cells =", E(lambda x, y: x * y), "   E[X] E[Y] =", EX * EY)
print("E[(X + Y)^2] from the cells =", E(lambda x, y: (x + y) ** 2),
      "   wrong: E[X^2] + E[Y^2] =", E(lambda x, y: x * x) + E(lambda x, y: y * y))
```
<!-- out:054-08 -->
```text
E[X] = 1   E[Y] = 1
E[X + Y] from the cells = 2    E[X] + E[Y] = 2
E[2X + 3Y] from the cells = 5    2 E[X] + 3 E[Y] = 5
E[XY] from the cells = 7/5    E[X] E[Y] = 1
E[(X + Y)^2] from the cells = 6    wrong: E[X^2] + E[Y^2] = 16/5
```

- `def E(g):` takes a function `g` of the two values and returns `Σ g(x,y)·p(x,y)` over the cells. This is the grouped-function rule for a pair of variables.
- `lambda x, y: x` is the function that keeps `x` and ignores `y`; its expectation is `E[X]`. (`lambda` writes a small function in one expression: inputs before the colon, result after it.)
- Each later line calls `E` with a different function and prints the direct value beside the value built from simpler expectations.

#### Idea 3: linearity at work: a minibatch mean estimates the full mean

**Say it aloud.** "For a batch chosen uniformly at random, the expectation of the batch mean equals the full-data mean." An estimate with this property is called **unbiased**: its expectation equals the quantity it estimates.

**How to think about it.** A dataset holds `n` examples with losses `ℓ_1,…,ℓ_n`. Its full mean is `μ=(ℓ_1+…+ℓ_n)/n`. A **minibatch** is a small selection of `B` examples chosen uniformly at random: each draw is equally likely to be any example (with replacement), or each set of `B` different examples is equally likely (without replacement, which needs `B≤n`); its mean loss is what one training step computes. Ask: what is random (the selection), what is fixed (the losses, at fixed model parameters), and what is the expectation of the batch mean over all possible selections?

**By hand, every step.** Let `L_1,…,L_B` be the losses of the examples drawn into the batch, in the order drawn.

1. Each single draw is equally likely to be any of the `n` examples, so `E[L_i]=Σ_j ℓ_j×(1/n)=μ`. (Definition of expectation with equal weights. This holds for every position `i`, whether the batch is drawn with replacement or without: by symmetry no example is favoured at any position.)
   - *The symmetry, with `n=3` and `B=2` without replacement.* Call the examples `a`, `b`, `c`. The ordered batches are `ab, ac, ba, bc, ca, cb`: six, each with probability `1/6`. The second draw is `a` in `ba` and `ca`, so `P(second draw is a)=2/6=1/3`, and the same count gives `1/3` for `b` and for `c`. So the second draw, on its own, is equally likely to be any example, which is all step 1 needs. What changes is the conditional law: given that the first draw was `a`, the second draw is `a` with probability 0 and `b` or `c` with probability `1/2` each. Step 1 uses the unconditional (marginal) law of each draw, not the conditional one.
   - *Why "uniformly" matters.* If the draws favour some examples, step 1 fails. With losses `1, 2, 6` (so `μ=3`), a draw that picks the first example with probability `1/2` and each other one with probability `1/4` has `E[L_i]=(1/2)(1)+(1/4)(2)+(1/4)(6)=5/2`, not 3. Oversampling some examples without reweighting their losses biases the batch mean.
2. The batch mean is `M=(1/B)(L_1+…+L_B)`.
3. `E[M]=(1/B)(E[L_1]+…+E[L_B])`. (Linearity. The draws inside a batch drawn without replacement are dependent: the second cannot repeat the first. Linearity does not care.)
4. `=(1/B)(B×μ)=μ`. (Step 1, used `B` times.)

So the batch mean is unbiased for any batch size, even `B=1`. What the batch size changes is the **spread**: how far a typical batch mean lies from `μ`. The measure of spread used below is the **standard deviation** of a list of numbers: subtract the list's mean from each number, square the differences, average the squares, take the square root. Lesson 055 studies it; here it is only measured.

**In Python, line by line.** The snippet builds a small world with a known answer. Contexts and next tokens come from a two-context table (used again later in this lesson); a fixed model gives each next token a probability `q`, and the loss of an example is `−ln q`. It draws 1,200 examples, then 2,000 batches of each size.

<!-- run:054-09 -->
```python
import math
import random

context_prob = {"the": 2 / 3, "cat": 1 / 3}
true_next = {"the": {"cat": 0.5, "mat": 0.25, "rat": 0.25}, "cat": {"sat": 0.5, "ate": 0.5}}
model_next = {"the": {"cat": 0.6, "mat": 0.3, "rat": 0.1}, "cat": {"sat": 0.8, "ate": 0.2}}

rng = random.Random(0)
losses = []
for _ in range(1200):
    c = rng.choices(list(context_prob), weights=list(context_prob.values()), k=1)[0]
    nxt = rng.choices(list(true_next[c]), weights=list(true_next[c].values()), k=1)[0]
    losses.append(-math.log(model_next[c][nxt]))
full_mean = sum(losses) / len(losses)
print(f"dataset: {len(losses)} examples, {len(set(losses))} distinct loss values, full mean {full_mean:.4f}")

rng = random.Random(0)
for size in (4, 16, 64):
    means = [sum(rng.sample(losses, size)) / size for _ in range(2000)]
    centre = sum(means) / len(means)
    spread = math.sqrt(sum((m - centre) ** 2 for m in means) / len(means))
    print(f"batch size {size:>2}: mean of 2000 batch means {centre:.4f}   spread {spread:.4f}"
          f"   smallest {min(means):.3f}   largest {max(means):.3f}")
```
<!-- out:054-09 -->
```text
dataset: 1200 examples, 5 distinct loss values, full mean 1.0521
batch size  4: mean of 2000 batch means 1.0679   spread 0.3669   smallest 0.223   largest 2.303
batch size 16: mean of 2000 batch means 1.0516   spread 0.1862   smallest 0.515   largest 1.768
batch size 64: mean of 2000 batch means 1.0527   spread 0.0884   smallest 0.786   largest 1.382
```

- `rng.choices(population, weights=..., k=1)` draws `k` items from `population`, with replacement, where item `i` is chosen with probability proportional to `weights[i]`. It needs sequences that it can match by position, so `list(context_prob)` turns the dictionary's keys into the list `["the", "cat"]` and `list(context_prob.values())` turns its values into the matching list `[2/3, 1/3]` (a dictionary keeps its keys in insertion order, so the two lists line up). `choices` always returns a list, here of length `k=1`, such as `["the"]`; the `[0]` at the end takes its single item, the string itself. Say the line as "draw one context with these weights and keep the word".
- The first loop draws one example at a time: a context `c` with the context probabilities, then a next token with the true conditional law for that context (lesson 053: a draw from a conditional PMF). The example's loss is `−ln` of the probability the model gave to that next token.
- `full_mean` is the plain mean of the 1,200 losses: the quantity every batch tries to estimate.
- `rng.sample(losses, size)` draws `size` different positions of the list, without replacement. Its mean is one batch mean.
- `centre` is the mean of the 2,000 batch means. `spread` is their standard deviation, computed exactly as described above.

Read the output. The centre is close to the full mean `1.0521` at every batch size: that is unbiasedness, seen in a simulation. The largest difference is at batch size 4, `1.0679` against `1.0521`, a difference of `0.016`. A mean of 2,000 batch means is itself a random quantity; with a spread of `0.37` per batch its own spread is about `0.37/√2000≈0.008` (the rule behind this division is in lesson 055), so a difference of `0.016` is within what chance produces. The spread shrinks as the batch grows: each time the batch is four times larger, the spread is about half. With batches of 4, single batch means range widely around the full mean; a single small batch is a poor estimate even though it is unbiased.

**Picture.** Each panel is a histogram of 2,000 batch means for one batch size; the horizontal axis is the batch mean in nats and the vertical axis counts batches. The dashed vertical line is the full-data mean. The panels share both axes, so their widths can be compared. Look at the dashed line first: every histogram is centred on it. Then compare widths from left to right. Conclude: batch size does not move the centre; it narrows the spread.

![Three histograms of minibatch mean loss for batch sizes 4, 16 and 64, each centred on the same dashed vertical line at the full-data mean, the histogram becoming narrower as the batch size grows](../../figures/054_minibatch_spread.png)

**Why a researcher cares.** The main tutorial's [calculus and optimization foundations, section 30 "Stochastic gradient descent and batch size"](../../../tutorial/00_math_foundations_3_calculus_optimization.md#sgd) defines the minibatch gradient as an average over a random batch and says: "Expectation is the probability-weighted average over possible batch choices, at fixed parameters." The unbiasedness of that gradient is the four-step argument above, applied to gradients in place of losses. In code, [code/10_information_theory.py](../../../code/10_information_theory.py) line 204 draws the batch positions with `torch.randint(len(train) - block - 1, (batch,), generator=gen)`, and [code/train_gpu.py](../../../code/train_gpu.py) line 72 does the same for a multi-GPU run. Two things go wrong when this is misunderstood. One: a single noisy batch loss is read as "the loss went up", when its spread at that batch size is larger than the change. Two: linearity is trusted for the spread as well as for the centre; the spread does depend on how the examples in a batch are related, and the investigation at the end of this lesson measures that.

## Indicators turn counts into sums

For an event A, define its **indicator** 1_A to equal one on A and zero elsewhere. Its expectation is P(A): the sum keeps exactly the weights of A. Read 1_A as “the indicator of A,” not as one divided by A.

If C counts how many of events A₁,…,A_m occur, then `C=Σ_i 1_(A_i)` pointwise. Linearity gives

`E[C]=Σ_i P(A_i)`.

No independence is required. If ten trials each have a modeled success event of probability 1/5, their expected success count is two, even if the successes are dependent. Dependence changes which counts can occur and with what probabilities. For example, if all ten indicators are copies of the same indicator, the count is either zero or ten, although its mean is two.

An observed count c is a number obtained after observation. The random variable C is a function defined before observation, and E[C] is a number calculated from its model. Keeping those three objects separate prevents “expected two” from becoming a claim that every record contains two successes.

### Step by step: indicators and counts

This part shows why the expectation of an indicator is a probability, writes a count as a sum of indicators outcome by outcome, and computes the same mean count under two very different dependence structures.

#### Idea 1: the expectation of an indicator is a probability

**Say it aloud.** Read `1_A` as "the indicator of A": "the variable that is one when A occurs and zero when it does not". Read `E[1_A]=P(A)` as "the expectation of the indicator of A equals the probability of A". Do not read `1_A` as "one sub A" with no meaning attached, and never as "one over A".

**How to think about it.**

1. *What kind of object is `1_A`?* A random variable (a function on outcomes) with only two possible values, 0 and 1. `A` is an event (a set of outcomes).
2. *What does it do?* It turns a yes-or-no question about the outcome into a number that can be added and averaged.
3. *Why is its mean a probability?* In the sum `Σ_ω 1_A(ω)p(ω)`, outcomes in `A` contribute `1×p(ω)` and the others contribute `0×p(ω)=0`. What is left is the total weight of `A`.
4. *What is the smallest example?* A fair coin and `A={H}`: `E[1_A]=1×1/2+0×1/2=1/2`.

**By hand, every step.** Four outcomes with weights `1/8, 3/8, 1/4, 1/4`, and `A={ω1,ω2}`.

1. `1_A(ω1)=1`, `1_A(ω2)=1`, `1_A(ω3)=0`, `1_A(ω4)=0`. (Definition of the indicator.)
2. `E[1_A]=1×1/8+1×3/8+0×1/4+0×1/4`. (Definition of expectation.)
3. `=1/8+3/8=4/8=1/2`.
4. `P(A)=p(ω1)+p(ω2)=1/8+3/8=1/2`. (Additivity.) The same.

#### Idea 2: a count is a sum of indicators

**Say it aloud.** Read `C=Σ_i 1_(A_i)` as "C equals the sum over i of the indicator of A sub i": "at each outcome, C is the number of the events A one to A m that occur". Read `E[C]=Σ_i P(A_i)` as "the expected count is the sum of the probabilities". Say "pointwise" for "at each outcome separately": the equation `C=Σ_i 1_(A_i)` holds pointwise.

**How to think about it.**

1. *What is the trick?* A count can have a complicated law. Its mean does not need the law: write the count as a sum of indicators, use linearity, and use `E[1_A]=P(A)` on each term.
2. *Where is independence used?* Nowhere. Linearity needs none.
3. *What does dependence change?* The law of the count: which counts are possible and how likely. Not its mean.
4. *What is it not saying?* "Expected count two" does not say that a count of two is likely, or even possible.

**By hand, every step.** Three events on the same four outcomes: `A_1={ω1,ω2}`, `A_2={ω2,ω3}`, `A_3={ω2,ω4}`. `C` counts how many occur.

1. At `ω1`: only `A_1` contains it. `C(ω1)=1+0+0=1`.
2. At `ω2`: all three contain it. `C(ω2)=1+1+1=3`.
3. At `ω3`: only `A_2`. `C(ω3)=1`.
4. At `ω4`: only `A_3`. `C(ω4)=1`.
5. Direct mean: `E[C]=1×1/8+3×3/8+1×1/4+1×1/4=1/8+9/8+2/8+2/8=14/8=7/4`.
6. By indicators: `P(A_1)=1/8+3/8=1/2`. `P(A_2)=3/8+1/4=5/8`. `P(A_3)=3/8+1/4=5/8`.
7. `P(A_1)+P(A_2)+P(A_3)=4/8+5/8+5/8=14/8=7/4`. The same.

These events are dependent: `A_1∩A_2={ω2}`, so `P(A_1∩A_2)=3/8=6/16`, while `P(A_1)P(A_2)=(1/2)(5/8)=5/16`. One failed factorization disproves independence. The two routes to the expected count still agree. Overlap alone does not prove dependence: for two independent fair coins, the events "first coin is heads" and "second coin is heads" share `HH`, but their intersection has probability `1/4=(1/2)(1/2)`.

The section's example, ten trials each with success probability `1/5`: `E[C]=10×1/5=2` whatever the dependence. Two extreme cases:

- *Ten copies of one indicator.* All ten trials succeed together (probability `1/5`) or fail together (probability `4/5`). The count is 10 or 0. Mean: `10×1/5+0×4/5=2`.
- *Ten independent trials.* The count can be anything from 0 to 10. Its law is the law of a sum of ten independent copies of the two-point law `(4/5, 1/5)` (lesson 053: the law of a sum of independent variables is a convolution). Count the convolutions carefully: one trial needs none, and each further trial adds one, so ten trials take nine convolutions of `(4/5, 1/5)` with itself. Equivalently, as the snippet does, start from the zero-trial law "count 0 with probability 1" and convolve with `(4/5, 1/5)` ten times. Its mean is again 2.

**In Python, line by line.**

<!-- run:054-10 -->
```python
from fractions import Fraction as F

weights = {"w1": F(1, 8), "w2": F(3, 8), "w3": F(1, 4), "w4": F(1, 4)}
events = {"A1": {"w1", "w2"}, "A2": {"w2", "w3"}, "A3": {"w2", "w4"}}

count = {w: sum(1 for A in events.values() if w in A) for w in weights}
print("count at each outcome:", count)
print("E[C] directly:", sum(count[w] * weights[w] for w in weights))
probabilities = {name: sum(weights[w] for w in A) for name, A in events.items()}
print("P(A_i):", {k: str(v) for k, v in probabilities.items()}, " sum:", sum(probabilities.values()))

one_trial = {0: F(4, 5), 1: F(1, 5)}
law = {0: F(1)}
for _ in range(10):
    new = {}
    for c, mass in law.items():
        for step, q in one_trial.items():
            new[c + step] = new.get(c + step, F(0)) + mass * q
    law = new
copies = {0: F(4, 5), 10: F(1, 5)}
for name, pmf in (("ten independent trials", law), ("ten copies of one trial", copies)):
    mean = sum(c * m for c, m in pmf.items())
    print(f"{name}: mean count {mean}, P(count = 2) = {float(pmf.get(2, F(0))):.4f}, "
          f"P(count = 0) = {float(pmf.get(0, F(0))):.4f}, P(count = 10) = {float(pmf.get(10, F(0))):.7f}")
```
<!-- out:054-10 -->
```text
count at each outcome: {'w1': 1, 'w2': 3, 'w3': 1, 'w4': 1}
E[C] directly: 7/4
P(A_i): {'A1': '1/2', 'A2': '5/8', 'A3': '5/8'}  sum: 7/4
ten independent trials: mean count 2, P(count = 2) = 0.3020, P(count = 0) = 0.1074, P(count = 10) = 0.0000001
ten copies of one trial: mean count 2, P(count = 2) = 0.0000, P(count = 0) = 0.8000, P(count = 10) = 0.2000000
```

- `count = {w: sum(1 for A in events.values() if w in A) for w in weights}` computes, for each outcome `w`, how many of the events contain it. `sum(1 for ... if ...)` counts the items that pass a test.
- `probabilities` holds `P(A_i)` for each event; their sum is the indicator route to `E[C]`.
- The loop `for _ in range(10):` starts from the law "count 0 with probability 1" and adds one independent trial ten times; each pass is one convolution with `one_trial`.
- `copies` is the law of the count when all ten trials are the same trial.

**Common mistake.** Reading an expected count as a typical count. Both laws above have mean 2. With independent trials a count of exactly 2 has probability about `0.30`, so even there it happens less than a third of the time. With ten copies a count of 2 has probability 0: it never happens. How to notice: ask for the law, or at least for the smallest and largest possible counts, before describing a mean as "what happens". The repair is the section's three-way separation: the random variable `C` (a function, defined before observing), an observed count `c` (a number, after observing), and `E[C]` (a number computed from the model).

**Why a researcher cares.** Accuracy is a mean of indicators. For each test item `i`, let `A_i` be the event "the model answers item `i` correctly"; the number correct is `Σ_i 1_(A_i)` and its expectation is `Σ_i P(A_i)`, whether or not the items are related. [Chapter 42, section 42.1](../../../tutorial/42_evaluation.md) writes the observed accuracy as `p̂ = (1/n) Σ y_i` with `y_i` equal to one for correct and zero for incorrect, and gives its standard error under the words "independently sampled items". The mean needs only each item's success probability; the uncertainty also needs information about how their outcomes vary together. Holding each item's success probability fixed preserves the expected score. Positive dependence can increase its spread, as in the ten-copies example, while other dependence can reduce it. For example, let `I_1` be 0 or 1 with equal probabilities and set `I_2=1−I_1`. Both success probabilities are `1/2`, but accuracy `(I_1+I_2)/2=1/2` always, so its variance (expected squared distance from its mean) is 0. Independent indicators with those same probabilities give accuracies `0, 1/2, 1` with probabilities `1/4, 1/2, 1/4`; their variance is `(1/4)(0−1/2)²+(1/2)(1/2−1/2)²+(1/4)(1−1/2)²=1/8`. Here dependence reduces the spread.

## Independent products require the joint law

For two finite-valued random variables, grouping by their joint values gives

`E[XY]=Σ_x Σ_y xy p_(X,Y)(x,y)`.

If X and Y are independent, their joint mass factors into p_X(x)p_Y(y). Finite distributivity then gives

```text
E[XY] = Σ_x Σ_y [x p_X(x)][y p_Y(y)]
      = (Σ_x x p_X(x))(Σ_y y p_Y(y))
      = E[X]E[Y].
```

The factorization is where independence entered. If X takes −1 and one with equal probabilities and Y=X, both means are zero, while XY=1 always. Thus E[XY]=1 differs from E[X]E[Y]=0. Substituting marginal means for a joint calculation without justification can erase a real dependence.

Independence is sufficient for this product identity, not necessary. The next lesson constructs dependent variables for which it still holds. Also, independence does not justify `E[g(X)]=g(E[X])` for a nonlinear g: that statement concerns one variable and an entirely different operation.

### Step by step: products, and the one place where independence enters

This part computes `E[XY]` from a joint table cell by cell, proves the product rule for independent variables with the factorization step marked, and then runs four cases: independent, dependent with the rule failing, the extreme case `Y=X`, and a dependent table on which the rule happens to hold.

#### Idea 1: `E[XY]` is a sum over the cells of the joint table

**Say it aloud.** Read `E[XY]=Σ_x Σ_y xy p_(X,Y)(x,y)` as "the expectation of X times Y equals the sum over x and over y of x times y times the joint mass at x, y". By meaning: "for each cell of the joint table, multiply the product of its two values by its mass; add over all cells".

**How to think about it.**

1. *What kind of object is `XY`?* A random variable: at each outcome, the product of the two recorded numbers. It is a function of the pair `(X,Y)`, so the grouped-function rule applies with the joint law in place of a single law.
2. *What information does it need?* The joint table. The margins are not enough: lesson 053 showed two tables with the same margins and different cells.
3. *What condition lets the margins suffice?* Independence is sufficient: every cell is then the product of its margins. Case 4 below shows that the product of the means can also be right for a dependent pair, but the margins alone cannot establish that.

**By hand, every step.** The section's exercise 5: `X` is 0 or 2 with probability `1/2` each; `Y` is 1 with probability `3/4` or 4 with probability `1/4`; they are independent.

1. Build the joint table by multiplying margins (independence, lesson 053): `P(X=0,Y=1)=(1/2)(3/4)=3/8`. `P(X=0,Y=4)=(1/2)(1/4)=1/8`. `P(X=2,Y=1)=3/8`. `P(X=2,Y=4)=1/8`. Check: `3/8+1/8+3/8+1/8=1`.
2. Products of values: `0×1=0`, `0×4=0`, `2×1=2`, `2×4=8`.
3. Value times mass: `0×3/8=0`, `0×1/8=0`, `2×3/8=3/4`, `8×1/8=1`.
4. `E[XY]=0+0+3/4+1=7/4`.
5. By the margins: `E[X]=0×1/2+2×1/2=1`. `E[Y]=1×3/4+4×1/4=3/4+1=7/4`. `E[X]E[Y]=7/4`.
6. Equal, as the product rule says for independent variables.

#### Idea 2: the proof, with the independence step marked

**By hand, every step.** *To show:* `E[XY]=E[X]E[Y]`. *May assume:* `X` and `Y` are finite-valued and independent, so `p_(X,Y)(x,y)=p_X(x)p_Y(y)` for every pair.

1. `E[XY]=Σ_x Σ_y xy p_(X,Y)(x,y)`. (Grouped-function rule for the pair, `g(x,y)=xy`. True for every joint law.)
2. `=Σ_x Σ_y xy p_X(x)p_Y(y)`. (**Independence**: each joint mass replaced by the product of the marginal masses. This is the only step that uses the hypothesis.)
3. `=Σ_x Σ_y [x p_X(x)][y p_Y(y)]`. (Reorder the four factors: commutative law of multiplication.)
4. `=Σ_x [x p_X(x)] × (Σ_y y p_Y(y))`. (For a fixed `x`, the factor `x p_X(x)` does not depend on `y`; take it out of the inner sum: distributive law.)
5. `=(Σ_y y p_Y(y)) × (Σ_x x p_X(x))`. (The inner sum does not depend on `x`; take it out of the outer sum: distributive law again.)
6. `=E[Y]E[X]`. (Grouped formula for each mean.)

Compare with the proof of linearity. There, every step worked one outcome at a time. Here, step 2 replaces a joint mass by a product of two marginal masses. Without that replacement the double sum cannot be pulled apart into two single sums.

#### Idea 3: four cases side by side

**How to think about it.** For each case ask two questions: are the variables independent, and is `E[XY]` equal to `E[X]E[Y]`? The answers do not always match.

**By hand, every step.**

*Case 1: independent.* The exercise above: both `7/4`. Independent, and equal.

*Case 2: the dependent tenths table of the previous part.* `E[XY]=7/5` and `E[X]E[Y]=1`. Dependent, and not equal. The gap is `2/5`.

*Case 3: `Y=X`, with `X` equal to `−1` or `1` with probability `1/2` each.*

1. `E[X]=(−1)(1/2)+(1)(1/2)=0`, and `E[Y]=0`.
2. `XY=X²`, which is `(−1)²=1` or `1²=1`: the constant 1. `E[XY]=1`.
3. `E[X]E[Y]=0`. Not equal.
4. The joint table has mass `1/2` at `(−1,−1)` and at `(1,1)` and mass 0 at `(−1,1)` and `(1,−1)`. The product of margins would put `1/4` in every cell. Dependent.

*Case 4: lesson 053's six-cell table* (`X` in `{0,1}`, `Y` in `{0,1,2}`; cells in twelfths `2,1,3` and `1,3,2`). Lesson 053 showed it is dependent: the cell `(0,0)` is `1/6` and the product of margins is `1/8`.

1. `E[X]=0×1/2+1×1/2=1/2`.
2. `E[Y]=0×1/4+1×1/3+2×5/12=4/12+10/12=14/12=7/6`.
3. `E[X]E[Y]=(1/2)(7/6)=7/12`.
4. `E[XY]`: only the cells with `x=1` and `y≠0` contribute: `(1×1)×3/12+(1×2)×2/12=3/12+4/12=7/12`.
5. Equal, although the variables are dependent.

Case 4 is the content of the sentence "Independence is sufficient for this product identity, not necessary." Why it happens here: the conditional mean of `Y` is the same in both rows, although the two conditional laws differ. (The conditional mean is defined in the next section; here it is the mean of `Y` computed with the conditional law of lesson 053.) Row `X=0` holds `2/12, 1/12, 3/12`; dividing by its total `6/12` gives the conditional law `2/6, 1/6, 3/6`, and the mean with these weights is `0×2/6+1×1/6+2×3/6=7/6`. Row `X=1` holds `1/12, 3/12, 2/12`; dividing by `6/12` gives `1/6, 3/6, 2/6`, and the mean is `0×1/6+1×3/6+2×2/6=7/6`. (Dividing each twelfth by `6/12` turns it into a sixth, which is why the shorthand `(0×2+1×1+2×3)/6` gives the same number.) Lesson 055 calls such a pair uncorrelated.

| case | independent? | E[XY] | E[X]E[Y] | equal? |
| --- | --- | ---: | ---: | --- |
| 1: X in {0,2}, Y in {1,4}, independent | yes | 7/4 | 7/4 | yes |
| 2: the tenths table | no | 7/5 | 1 | no |
| 3: Y = X, values ±1 | no | 1 | 0 | no |
| 4: lesson 053's twelfths table | no | 7/12 | 7/12 | yes |

**Picture.** Left panel: the tenths table as a heatmap, with `p_X` in the hatched column and `p_Y` in the dotted row. The mass sits along the diagonal from top left to bottom right: large `x` with large `y`. Right panel: four bars. The first two (blue) are `E[X+Y]` computed from the cells and `E[X]+E[Y]` computed from the margins; both are 2. The last two (orange) are `E[XY]` from the cells, `7/5`, and `E[X]E[Y]` from the margins, 1. Conclude: for the sum the margins are enough; for the product they are not.

![Left: a three-by-three heatmap of the dependent joint table in tenths with its marginals. Right: four bars, two equal bars of height 2 for the sum and two unequal bars of heights seven fifths and 1 for the product](../../figures/054_linearity_vs_product.png)

**In Python, line by line.**

<!-- run:054-11 -->
```python
from fractions import Fraction as F

def report(name, joint):
    EX = sum(x * m for (x, y), m in joint.items())
    EY = sum(y * m for (x, y), m in joint.items())
    EXY = sum(x * y * m for (x, y), m in joint.items())
    p_X, p_Y = {}, {}
    for (x, y), m in joint.items():
        p_X[x] = p_X.get(x, F(0)) + m
        p_Y[y] = p_Y.get(y, F(0)) + m
    independent = all(joint.get((x, y), F(0)) == p_X[x] * p_Y[y] for x in p_X for y in p_Y)
    print(f"{name}: independent {str(independent):>5}   E[XY] = {str(EXY):>4}   E[X]E[Y] = {str(EX * EY):>4}"
          f"   equal {EXY == EX * EY}")

case1 = {(x, y): px * py for x, px in {0: F(1, 2), 2: F(1, 2)}.items() for y, py in {1: F(3, 4), 4: F(1, 4)}.items()}
case2 = {(0, 0): F(2, 10), (0, 1): F(1, 10), (0, 2): F(0), (1, 0): F(1, 10), (1, 1): F(2, 10), (1, 2): F(1, 10),
         (2, 0): F(0), (2, 1): F(1, 10), (2, 2): F(2, 10)}
case3 = {(-1, -1): F(1, 2), (1, 1): F(1, 2)}
case4 = {(0, 0): F(2, 12), (0, 1): F(1, 12), (0, 2): F(3, 12), (1, 0): F(1, 12), (1, 1): F(3, 12), (1, 2): F(2, 12)}
report("case 1", case1)
report("case 2", case2)
report("case 3", case3)
report("case 4", case4)
```
<!-- out:054-11 -->
```text
case 1: independent  True   E[XY] =  7/4   E[X]E[Y] =  7/4   equal True
case 2: independent False   E[XY] =  7/5   E[X]E[Y] =    1   equal False
case 3: independent False   E[XY] =    1   E[X]E[Y] =    0   equal False
case 4: independent False   E[XY] = 7/12   E[X]E[Y] = 7/12   equal True
```

- `report` computes `E[X]`, `E[Y]` and `E[XY]` straight from the cells, rebuilds the margins, runs lesson 053's full factorization test, and prints one line.
- `case1` is built as a product of margins by a dictionary comprehension with two `for` parts: every pair of an `X` value and a `Y` value.
- `case3` lists only the two cells with positive mass. `joint.get((x, y), F(0))` in the independence test supplies the zero cells.

**Common mistake.** Replacing `E[XY]` by `E[X]E[Y]` without justification, such as independence or a direct check of the identity. On the tenths table this gives 1 where the truth is `7/5`. The special case `Y=X` is the mistake `E[X²]=(E[X])²` from the grouping part: a variable is never independent of itself unless it takes one value with probability one (it is constant almost surely, the term defined in the next section). A variable equal to `c` on outcomes of total probability 1 and to another value on an outcome of probability 0 is independent of itself: every cell of its joint table with itself equals the product of the margins (`1=1×1` at `(c,c)`, `0` in every other cell). How to notice: ask "which step lets me factor the joint mass?"; if the answer is not a design fact or a verified factorization, compute from the joint table. The opposite error also occurs: concluding independence from `E[XY]=E[X]E[Y]`. Case 4 refutes that.

**Why a researcher cares.** The gap `E[XY]−E[X]E[Y]` is the covariance of lesson 055, and it decides how the spread of an average behaves. Suppose each loss `L_i` has the same finite variance `σ²`. Write `U_i=L_i−E[L_i]` for its centered value. Write `Var(M)=E[(M−E[M])²]` for the variance of the batch mean `M=(1/B)Σ_i L_i`. Expanding the square and using linearity gives `Var(M)=(1/B²)[Σ_i E[U_i²]+2Σ_(i<j) E[U_iU_j]]`. Each diagonal term is `σ²`; each cross term is the covariance of one distinct pair. If every cross term is zero, `Var(M)=(Bσ²)/B²=σ²/B`, and its square root, the standard deviation, is `σ/√B`. Independence makes those cross terms zero, but pairwise zero covariance is enough; full independence is not necessary. Lesson 055 develops these definitions and the expansion. [Chapter 42, section 42.1](../../../tutorial/42_evaluation.md) states the condition in one sentence: "Independence divides mean variance by n". When examples in a batch or items in a test set are positively related, the cross terms are positive, the true spread is larger than the formula says, and a difference between two models can be declared real when it is noise.

## Conditional means retain only the information in a partition

For an event A with P(A)>0, define the numerical **conditional mean**

`E[X|A]=Σ_(ω∈A) X(ω)p(ω)/P(A)`.

This averages with the renormalized conditional weights. Now let 𝒫={A₁,…,A_k} be a finite partition. Imagine observing which cell contains the outcome, while forgetting distinctions within that cell. Define `Z=E[X|𝒫]` by setting Z(ω)=E[X|A_j] for ω∈A_j whenever P(A_j)>0. Thus Z is a random variable, not merely one conditional number.

If a cell has probability zero, division by its probability is undefined. Assign Z any finite value on that cell; all expectation identities below ignore it because it has zero weight. Different such assignments describe the same random variable **almost surely**, meaning they agree outside an event of probability zero. This term refers to probability, not logical equality at every listed outcome.

In the four-outcome example, let A contain the first two outcomes and B the last two. Both have probability 1/2. Their conditional means are `(3/4)/(1/2)=3/2` and `3/(1/2)=6`. Z therefore has values `(3/2,3/2,6,6)` on the original outcomes. It is the group-level prediction available after seeing A or B, rather than the original X values.

If Y is a finite-valued random variable, its events {Y=y} form the information groups. The notation `E[X|Y]` means the resulting random variable, whose value when Y=y is `Σ_x x p_(X|Y)(x|y)` for p_Y(y)>0. A value with p_Y(y)=0 remains outside this finite conditional formula.

### Step by step: conditional means, first as numbers, then as a random variable, then as a function

This part computes `E[X|A]` by "pick the outcomes, renormalise the weights, average", builds the random variable `E[X|𝒫]` outcome by outcome, handles a cell of probability zero, and then computes `E[Y|X=x]` for every `x` of a joint table and draws it as a function of `x`.

#### Idea 1: the conditional mean given an event is a number

**Say it aloud.** Read `E[X|A]=Σ_(ω∈A) X(ω)p(ω)/P(A)` as "the expectation of X given A equals the sum over the outcomes in A of X of omega times p of omega, divided by the probability of A". By meaning: "the mean of X when only the outcomes in A are kept and their weights are rescaled to total one". The bar is said "given". The division by `P(A)` applies to the whole sum.

**How to think about it.**

1. *What kind of object is `E[X|A]`?* One number, for one fixed event `A` with `P(A)>0`.
2. *How is it computed?* The same two moves as a conditional law in lesson 053, then one more. Pick: keep the outcomes in `A`. Renormalise: divide their weights by `P(A)`. Average: value times new weight, added up.
3. *Equivalent order:* add value times old weight over `A`, then divide once by `P(A)`. The formula in the section is written this way.
4. *What would break it?* `P(A)=0`: division by zero.
5. *What is it not?* It is not `Σ_(ω∈A) X(ω)p(ω)` without the division. That partial sum is `E[X 1_A]`, a different quantity.

**By hand, every step.** The four-outcome model, `A={ω1,ω2}` and `B={ω3,ω4}`.

1. `P(A)=1/8+3/8=1/2`. (Additivity.)
2. Renormalised weights inside `A`: `(1/8)/(1/2)=1/4` for `ω1` and `(3/8)/(1/2)=3/4` for `ω2`. Check: `1/4+3/4=1`.
3. `E[X|A]=0×1/4+2×3/4=3/2`. (Average with the new weights.)
4. The other order: `Σ_(ω∈A) X(ω)p(ω)=0×1/8+2×3/8=3/4`, then `(3/4)/(1/2)=3/2`. The same.
5. `P(B)=1/4+1/4=1/2`. Renormalised weights: `1/2` and `1/2`.
6. `E[X|B]=4×1/2+8×1/2=6`. Other order: `(4×1/4+8×1/4)/(1/2)=3/(1/2)=6`.

Check by a different route: a conditional mean lies between the smallest and largest values in its cell (it is a mean with weights that total one). `0≤3/2≤2` and `4≤6≤8`. Both hold.

#### Idea 2: the conditional mean given a partition is a random variable

**Say it aloud.** Read `Z=E[X|𝒫]` as "Z equals the conditional expectation of X given the partition P". By meaning: "the variable whose value at each outcome is the mean of X over the cell that contains that outcome". The script letter `𝒫` names a partition: a list of disjoint events (cells) that together cover `Ω` (lesson 052).

**How to think about it.**

1. *What kind of object is `Z`?* A random variable: a function on the same outcomes as `X`. It has a value at every `ω`.
2. *How is its value at `ω` found?* Find the cell that contains `ω`. Use that cell's conditional mean.
3. *What does it look like?* Constant inside each cell. It can change only when the cell changes.
4. *What is it for?* It is what can be said about `X` by someone who learns which cell occurred and nothing more.
5. *What is fixed and what varies?* The partition and `X` are fixed. The outcome varies; with it the cell, and with the cell the value of `Z`.
6. *What about a cell of probability zero?* Its conditional mean is `0/0`. Put any finite number there. No expectation can see the choice, because that cell's outcomes have total weight zero. Two versions of `Z` that differ only there are called equal **almost surely**.

**By hand, every step.** Partition `𝒫={A,B}` as above.

1. `ω1` is in `A`. `Z(ω1)=E[X|A]=3/2`.
2. `ω2` is in `A`. `Z(ω2)=3/2`.
3. `ω3` is in `B`. `Z(ω3)=E[X|B]=6`.
4. `ω4` is in `B`. `Z(ω4)=6`.

| outcome | ω1 | ω2 | ω3 | ω4 |
| --- | ---: | ---: | ---: | ---: |
| weight | 1/8 | 3/8 | 1/4 | 1/4 |
| X | 0 | 2 | 4 | 8 |
| cell | A | A | B | B |
| Z = E[X \| 𝒫] | 3/2 | 3/2 | 6 | 6 |

`X` has four different values; `Z` has two. `Z` is a blurred copy of `X`: inside each cell the values of `X` are replaced by their weighted mean.

**In Python, line by line.**

<!-- run:054-12 -->
```python
from fractions import Fraction as F

weights = (F(1, 8), F(3, 8), F(1, 4), F(1, 4))
X = (F(0), F(2), F(4), F(8))
cells = {"A": (0, 1), "B": (2, 3)}

Z = [None] * len(X)
for name, members in cells.items():
    mass = sum(weights[i] for i in members)
    partial = sum(X[i] * weights[i] for i in members)
    print(f"cell {name}: outcomes {members}, P = {mass}, sum of X*p = {partial}, conditional mean = {partial / mass}")
    for i in members:
        Z[i] = partial / mass
print("Z, outcome by outcome:", [str(z) for z in Z])

weights5 = weights + (F(0),)
X5 = X + (F(1000),)
for filler in (F(0), F(-7), F(10**6)):
    Z5 = Z + [filler]
    print(f"zero-probability cell filled with {filler}: E[Z] = {sum(p * z for p, z in zip(weights5, Z5))}")
print("E[X] with the extra outcome:", sum(p * x for p, x in zip(weights5, X5)))
```
<!-- out:054-12 -->
```text
cell A: outcomes (0, 1), P = 1/2, sum of X*p = 3/4, conditional mean = 3/2
cell B: outcomes (2, 3), P = 1/2, sum of X*p = 3, conditional mean = 6
Z, outcome by outcome: ['3/2', '3/2', '6', '6']
zero-probability cell filled with 0: E[Z] = 15/4
zero-probability cell filled with -7: E[Z] = 15/4
zero-probability cell filled with 1000000: E[Z] = 15/4
E[X] with the extra outcome: 15/4
```

- `cells` names each cell and lists the positions of its outcomes (positions count from 0, so `(0, 1)` is `ω1, ω2`).
- `mass` is the cell's probability; `partial` is the sum of value times weight over the cell; their quotient is the cell's conditional mean.
- `Z = [None] * len(X)` makes a list with four empty slots; the inner loop writes the cell's mean into the slot of each of its outcomes. After the loops `Z` is the random variable, in outcome order.
- The second half adds a fifth outcome of probability 0 that forms its own cell. `weights + (F(0),)` makes a new tuple with one more entry. Three different fillers are tried for `Z` on that cell; `E[Z]` is `15/4` each time.

**Common mistake.** Forgetting to renormalise. Writing `E[X|A]=0×1/8+2×3/8=3/4` uses the original weights, which total `1/2` inside `A`, not 1. The value `3/4` is below every value of `X` in the cell except 0 and is half the correct `3/2`. How to notice: the weights used in a conditional mean must total one; add them. A second sign: if `X` were the constant 2 on `A`, the conditional mean would have to be 2, and the unrenormalised sum would give `2×1/2=1`. The repair: divide by `P(A)`. The printed line for cell A above shows both numbers: the partial sum `3/4` and the conditional mean `3/2`.

#### Idea 3: `E[Y|X=x]` is a function of `x`, and `E[Y|X]` is that function applied to `X`

**Say it aloud.** Read `E[Y|X=x]` as "the expectation of Y given that X equals x": a number, one for each value `x` with `p_X(x)>0`. Read `E[Y|X]` as "the conditional expectation of Y given X": a random variable. The difference in the notation is small (`=x` or nothing) and the difference in meaning is the difference between a number and a function. Do not say "the expectation of Y divided by X".

**How to think about it.**

1. *The partition here* is made by the variable `X`: the cells are the events `{X=0}`, `{X=1}`, `{X=2}`.
2. *Define a function* `m(x)=E[Y|X=x]=Σ_y y p_(Y|X=x)(y)`: the mean of the conditional law of `Y` in the row `x` (lesson 053: pick the row, renormalise).
3. *Then* `E[Y|X]` is the random variable `m(X)`: at an outcome where `X=x`, its value is `m(x)`. It is a function of `X`, so it is constant on each cell `{X=x}`.
4. *What kind of thing is `m`?* A table with one entry per value of `X`, or a graph with one point per value of `X`.
5. *What is it not?* It is not a single number, and it is not the law of `Y`. It keeps one number per row: the row's mean.

**By hand, every step.** The tenths table (`X` and `Y` in `{0,1,2}`).

Row `X=0`: cells `2/10, 1/10, 0`.

1. Row total: `p_X(0)=3/10`.
2. Renormalise: `(2/10)/(3/10)=2/3`, `(1/10)/(3/10)=1/3`, `0/(3/10)=0`. Check: `2/3+1/3+0=1`.
3. Mean: `m(0)=0×2/3+1×1/3+2×0=1/3`.

Row `X=1`: cells `1/10, 2/10, 1/10`.

4. Row total: `4/10`. Renormalise: `1/4, 2/4, 1/4`. Check: total 1.
5. Mean: `m(1)=0×1/4+1×1/2+2×1/4=1/2+1/2=1`.

Row `X=2`: cells `0, 1/10, 2/10`.

6. Row total: `3/10`. Renormalise: `0, 1/3, 2/3`.
7. Mean: `m(2)=0×0+1×1/3+2×2/3=1/3+4/3=5/3`.

| x | conditional law of Y given X=x (at y = 0, 1, 2) | m(x) = E[Y \| X=x] | p_X(x) |
| ---: | --- | ---: | ---: |
| 0 | 2/3, 1/3, 0 | 1/3 | 3/10 |
| 1 | 1/4, 1/2, 1/4 | 1 | 4/10 |
| 2 | 0, 1/3, 2/3 | 5/3 | 3/10 |

So the random variable `E[Y|X]` takes the value `1/3` with probability `3/10`, the value `1` with probability `4/10`, and the value `5/3` with probability `3/10`. It has its own law, and the next section takes its mean.

**Picture.** Left panel: each row is one conditional law `p(y|x)`, shown as a heatmap with the fractions written in; each row totals one. The boxed column holds that row's mean, `m(x)`, and the last column the probability `p_X(x)` of being in that row. Right panel: the horizontal axis is the conditioning value `x` and the vertical axis is the value `y`. Circles mark the possible `y` in each column; a larger circle means a larger conditional mass (written beside it). The diamonds, joined by a line, are `m(x)`: one number for each `x`. The dashed horizontal line is `E[Y]=1`. Conclude: the conditional mean is a function of `x` (here it rises from `1/3` to `5/3`), and the diamonds, weighted by `p_X`, average to the dashed line.

![Left: a heatmap whose three rows are the conditional laws of Y given X equal to 0, 1 and 2, with a boxed column of conditional means one third, 1 and five thirds. Right: a plot of those conditional means against x as diamonds joined by a line, with circles for the conditional masses and a dashed line at the overall mean 1](../../figures/054_conditional_mean_function.png)

**In Python, line by line.** Plain Python with exact fractions, then NumPy.

<!-- run:054-13 -->
```python
from fractions import Fraction as F

import numpy as np

joint = {(0, 0): F(2, 10), (0, 1): F(1, 10), (0, 2): F(0),
         (1, 0): F(1, 10), (1, 1): F(2, 10), (1, 2): F(1, 10),
         (2, 0): F(0),     (2, 1): F(1, 10), (2, 2): F(2, 10)}

def conditional_mean_of_y(joint, x):
    row = {y: mass for (xx, y), mass in joint.items() if xx == x}
    total = sum(row.values())
    if total == 0:
        raise ValueError(f"X={x} has probability zero: the conditional mean is undefined")
    law = {y: mass / total for y, mass in row.items()}
    mean = sum(y * q for y, q in law.items())
    print(f"x = {x}: row total {total}, conditional law {[str(q) for q in law.values()]}, mean {mean}")
    return mean

m = {x: conditional_mean_of_y(joint, x) for x in (0, 1, 2)}
print("the function m:", {x: str(v) for x, v in m.items()})

table = np.array([[2, 1, 0], [1, 2, 1], [0, 1, 2]]) / 10
y_values = np.array([0, 1, 2])
row_sums = table.sum(axis=1, keepdims=True)
conditional = table / row_sums
print("NumPy, conditional laws (rows):")
print(conditional.round(4))
print("NumPy, m(x) = conditional @ y_values:", (conditional @ y_values).round(4))
```
<!-- out:054-13 -->
```text
x = 0: row total 3/10, conditional law ['2/3', '1/3', '0'], mean 1/3
x = 1: row total 2/5, conditional law ['1/4', '1/2', '1/4'], mean 1
x = 2: row total 3/10, conditional law ['0', '1/3', '2/3'], mean 5/3
the function m: {0: '1/3', 1: '1', 2: '5/3'}
NumPy, conditional laws (rows):
[[0.6667 0.3333 0.    ]
 [0.25   0.5    0.25  ]
 [0.     0.3333 0.6667]]
NumPy, m(x) = conditional @ y_values: [0.3333 1.     1.6667]
```

- `row = {y: mass for (xx, y), mass in joint.items() if xx == x}` picks the row `X=x`.
- `law = {y: mass / total ...}` renormalises it. `mean = sum(y * q ...)` is the weighted sum for that row.
- `m = {x: conditional_mean_of_y(joint, x) for x in (0, 1, 2)}` stores the function `m` as a dictionary from `x` to `m(x)`. The dictionary is the function.
- In the NumPy part, `table.sum(axis=1, keepdims=True)` holds the row sums as a column, and `table / row_sums` divides each row by its own sum (lesson 053).
- `conditional @ y_values` uses `@`, the operator for a matrix times a vector (the operation of lesson 023): for each row it multiplies the row's entries by the values `0, 1, 2` and adds. The result has one number per row: `m(0), m(1), m(2)`.

**Why a researcher cares.** A next-token model's loss has a conditional mean for each context: the average loss over the next tokens that can follow that context, weighted by how often they do. Take two contexts, "the" and "cat", with the true next-token laws from lesson 053's corpus (`1/2, 1/4, 1/4` on "cat", "mat", "rat" after "the"; `1/2, 1/2` on "sat", "ate" after "cat") and a model that predicts `0.6, 0.3, 0.1` and `0.8, 0.2`. The loss for one (context, next token) pair is `−ln q`, where `q` is the model's probability for the token that occurred.

<!-- run:054-14 -->
```python
import math

true_next = {"the": {"cat": 0.5, "mat": 0.25, "rat": 0.25}, "cat": {"sat": 0.5, "ate": 0.5}}
model_next = {"the": {"cat": 0.6, "mat": 0.3, "rat": 0.1}, "cat": {"sat": 0.8, "ate": 0.2}}

conditional_loss = {}
for context, law in true_next.items():
    total = 0.0
    for token, p in law.items():
        loss = -math.log(model_next[context][token])
        total += p * loss
        print(f"given {context}: next {token}, true p {p:.2f}, model q {model_next[context][token]:.2f}, "
              f"loss {loss:.4f}, p * loss {p * loss:.4f}")
    conditional_loss[context] = total
    print(f"   E[loss | context = {context}] = {total:.4f}")
    floor = sum(p * -math.log(p) for p in law.values())
    print(f"   minimum {floor:.4f}, excess above minimum {total - floor:.4f}")
```
<!-- out:054-14 -->
```text
given the: next cat, true p 0.50, model q 0.60, loss 0.5108, p * loss 0.2554
given the: next mat, true p 0.25, model q 0.30, loss 1.2040, p * loss 0.3010
given the: next rat, true p 0.25, model q 0.10, loss 2.3026, p * loss 0.5756
   E[loss | context = the] = 1.1321
   minimum 1.0397, excess above minimum 0.0923
given cat: next sat, true p 0.50, model q 0.80, loss 0.2231, p * loss 0.1116
given cat: next ate, true p 0.50, model q 0.20, loss 1.6094, p * loss 0.8047
   E[loss | context = cat] = 0.9163
   minimum 0.6931, excess above minimum 0.2231
```

`conditional_loss` is the function `m` for this problem: its input is a context and its output is the expected loss given that context. The expected loss is higher after "the", but that context also has a higher minimum possible loss: about `1.0397` nats against `0.6931` after "cat". The **excess loss** is the model's expected loss minus that context's minimum. Using the unrounded values, it is about `0.0923` nats after "the" and `0.2231` after "cat". By this measure the model's probabilities fit "cat" worse. The probability `0.1` assigned to "rat" does hurt the fit after "the", but the higher raw loss does not by itself identify the worse fit. [Chapter 16, section 16.6](../../../tutorial/16_probability_and_information_theory.md) defines this per-context quantity as the cross-entropy `CE(p, q) = E_{x∼p}[−log q(x)]` between the true next-token law `p` and the model's law `q`. Reading a single overall loss hides differences between contexts. Compare each conditional loss with its own minimum to distinguish predictable model error from uncertainty in the true next token.

Why is the minimum attained when `q=p`? For the positive probabilities in these tables, subtracting the loss at `q=p` gives `Σ_t p_t ln(p_t/q_t)`. For `r>0`, `r−1−ln r` has derivative `1−1/r`: negative below 1 and positive above 1, so its minimum is 0 at 1. Thus `−ln r≥1−r`. Apply this one token at a time:

1. Substitute `r=q_t/p_t`: `−ln(q_t/p_t)≥1−q_t/p_t`. Both probabilities are positive here, so the ratio and its logarithm are defined.
2. Multiply both sides by the positive number `p_t`: `−p_t ln(q_t/p_t)≥p_t(1−q_t/p_t)`. The inequality keeps its direction.
3. Rewrite the left side: `−p_t ln(q_t/p_t)=p_t ln(p_t/q_t)`. The logarithm of a reciprocal is the negative of the original logarithm (lesson 014).
4. Distribute on the right: `p_t(1−q_t/p_t)=p_t−p_t(q_t/p_t)=p_t−q_t`. The last step cancels the nonzero `p_t`.
5. Add over tokens: `Σ_t p_t ln(p_t/q_t)≥Σ_t(p_t−q_t)`. Each term obeys the inequality, so their finite sums do too.
6. Each probability row totals one: `Σ_t(p_t−q_t)=Σ_t p_t−Σ_t q_t=1−1=0`. Thus the loss at `q` is at least the loss at `p`.

Equality holds at `q=p`. A zero model probability on one of these positive-probability tokens gives infinite loss instead. The snippet computes the minimum with `−Σ_t p_t ln p_t` and subtracts it before rounding. The later tower-rule picture shows these minima as the white bars.

## Prove averaging and weighting identities

For each positive-probability cell, its mean m_j satisfies `m_j P(A_j)=Σ_(ω∈A_j) X(ω)p(ω)`. Summing the equalities over all cells gives the **tower identity**

`E[E[X|𝒫]]=E[X]`.

For our example, the left side is `(1/2)(3/2)+(1/2)6=15/4`. Grouping and renormalizing has changed the random variable's values but preserves its unconditional mean. This statement needs the outer average to weight cells by their probabilities; an unweighted average of group means is generally different.

More generally, if H is constant on each cell, say H=h_j on A_j, then

`E[H E[X|𝒫]]=Σ_j h_j m_j P(A_j)=E[HX]`.

Such an H uses only the information available from the partition. It could be the indicator of B; both sides then equal three in our example. It cannot be an arbitrary varying function within a cell. The constancy hypothesis is what allowed h_j to be factored outside that cell's sum.

A refinement 𝒬 contains smaller cells, each lying inside one cell of 𝒫. Applying the same calculation within each coarse cell proves

`E[E[X|𝒬]|𝒫]=E[X|𝒫]` almost surely.

Specifically, the fine-cell means multiplied by their original probabilities sum to the original X-weighted total in the coarse cell; dividing by the coarse probability produces its mean. This is the nested version of the tower property. It formalizes forgetting some information after computing more detailed group predictions. General conditional expectation on arbitrary event families requires later measure theory; these finite partition formulas do not silently construct it.

### Step by step: the tower identity and the weighting identity, proved and checked on tables

This part proves `E[E[X|𝒫]]=E[X]` from one line per cell, checks it on the four-outcome example and on the joint table, shows the unweighted-average error with real numbers, proves the weighting identity with the constancy hypothesis marked, breaks that identity by dropping the hypothesis, and checks the nested version on the lesson's exercise.

#### Idea 1: the tower identity

**Say it aloud.** Read `E[E[X|𝒫]]=E[X]` as "the expectation of the conditional expectation of X given the partition equals the expectation of X". By meaning: "average within each cell, then average the cell means with the cells' probabilities as weights, and you get the overall average". Other names for the same identity are the **tower rule**, the **law of total expectation** and the **law of iterated expectations**. For a partition made by a variable `Y` it reads `E[E[X|Y]]=E[X]`.

**How to think about it.**

1. *What kind of statement?* An identity between two numbers. The inner `E[X|𝒫]` is a random variable `Z`; the outer `E` takes its mean.
2. *What are the weights of the outer average?* Each cell `A_j` contributes `m_j P(A_j)`, so `E[Z]=Σ_j m_j P(A_j)`. Several cells can share the same mean `m`. Their probabilities add: `P(Z=m)=Σ_(j:m_j=m) P(A_j)`. For example, both rows of Case 4's twelfths table have mean `7/6` and probability `1/2`. Thus `E[Y|X]` equals `7/6` with probability `1/2+1/2=1`, and its expectation is still `(7/6)(1/2)+(7/6)(1/2)=7/6`. Cells are the groups being averaged; they need not give distinct values of `Z`.
3. *Why should it be true?* `m_j P(A_j)` undoes the division that defined `m_j`: it gives back the cell's share `Σ_(ω∈A_j) X(ω)p(ω)` of the full sum. Adding the shares of all cells gives the full sum.
4. *What would break it?* Cells that overlap or do not cover `Ω` (not a partition), or outer weights other than the cell probabilities.
5. *Smallest example:* one cell, `𝒫={Ω}`. Then `Z` is the constant `E[X]`, and `E[Z]=E[X]`.

**By hand, every step.** *To show:* `E[Z]=E[X]` for `Z=E[X|𝒫]`. *May assume:* `𝒫={A_1,…,A_k}` is a partition; `m_j=E[X|A_j]` on cells with `P(A_j)>0`; on cells with `P(A_j)=0`, `Z` has some finite value `m_j`.

1. For a cell with `P(A_j)>0`: `m_j=Σ_(ω∈A_j) X(ω)p(ω)/P(A_j)`. (Definition of the conditional mean.)
2. Multiply both sides by `P(A_j)`: `m_j P(A_j)=Σ_(ω∈A_j) X(ω)p(ω)`. (Multiply both sides of an equation by the same number.)
3. For a cell with `P(A_j)=0`: every outcome in it has `p(ω)=0`, so `Σ_(ω∈A_j) X(ω)p(ω)=0`, and `m_j P(A_j)=m_j×0=0`. The equation of step 2 holds there too, whatever finite `m_j` was chosen.
4. `E[Z]=Σ_ω Z(ω)p(ω)=Σ_j Σ_(ω∈A_j) m_j p(ω)`. (Definition of `E`; group the outcomes by cell; `Z=m_j` on `A_j`.)
5. `=Σ_j m_j P(A_j)`. (Factor `m_j` out of the inner sum; the inner sum of weights is `P(A_j)`.)
6. `=Σ_j Σ_(ω∈A_j) X(ω)p(ω)`. (Steps 2 and 3, once per cell.)
7. `=Σ_ω X(ω)p(ω)=E[X]`. (The cells are disjoint and cover `Ω`, so the double sum visits every outcome exactly once. The partition hypothesis is used here.)

With the four-outcome numbers:

1. `m_A P(A)=(3/2)(1/2)=3/4`, and the cell's share is `0×1/8+2×3/8=3/4`. Equal.
2. `m_B P(B)=6×1/2=3`, and the share is `4×1/4+8×1/4=3`. Equal.
3. `E[Z]=3/4+3=15/4=E[X]`.

On the tenths table, with the function `m(x)=E[Y|X=x]` from the previous part:

1. `E[E[Y|X]]=m(0)p_X(0)+m(1)p_X(1)+m(2)p_X(2)`. (Outer average with the weights `p_X`.)
2. `=(1/3)(3/10)+(1)(4/10)+(5/3)(3/10)`.
3. `=1/10+4/10+5/10=10/10=1`.
4. `E[Y]=1` from the margin `p_Y` (computed in the linearity part). Equal.

**Picture.** The horizontal axis is cumulative probability: each outcome owns a strip whose width is its probability, so the four strips have widths `1/8, 3/8, 1/4, 1/4` and fill the interval from 0 to 1. The height of each hatched bar is the value of `X` on that outcome, so the area of a bar is value times probability, and the total hatched area is `E[X]=15/4`. The dotted vertical lines separate the cells `A` and `B`. The thick horizontal lines show `Z`: inside each cell, `X` is replaced by the cell's mean. Inside each cell the area under the thick line equals the hatched area of that cell (`3/4` in `A`, `3` in `B`). Conclude: levelling the bars inside each cell moves area around within the cell and does not change the total.

![Four hatched bars whose widths are the outcome probabilities and whose heights are the values 0, 2, 4 and 8, with a thick horizontal line at height three halves across the first two bars and at height 6 across the last two, and a dashed line at the overall mean 15/4](../../figures/054_tower_cells.png)

**Common mistake.** Averaging the cell means without the cell probabilities. With the cells `A`, `B` above both probabilities are `1/2`, so the plain average `(3/2+6)/2=15/4` happens to be right, and the mistake stays hidden. Change the partition to `C={ω1}` and `D={ω2,ω3,ω4}`:

1. `P(C)=1/8`, `E[X|C]=0`.
2. `P(D)=7/8`. `Σ_(ω∈D) X(ω)p(ω)=3/4+1+2=15/4`. `E[X|D]=(15/4)/(7/8)=(15/4)(8/7)=30/7`.
3. Weighted: `0×1/8+(30/7)(7/8)=30/8=15/4`. Correct.
4. Unweighted: `(0+30/7)/2=15/7`. Wrong: `15/7≈2.14` against `15/4=3.75`.

How to notice: ask what the outer weights are; if the groups have unequal probabilities (or unequal sizes in data), a plain mean of group means is a different quantity. This is the "mean of group rates against pooled rate" of lesson 005, now with its general statement. The repair: weight each cell mean by the cell's probability.

**In Python, line by line.**

<!-- run:054-15 -->
```python
from fractions import Fraction as F

weights = (F(1, 8), F(3, 8), F(1, 4), F(1, 4))
X = (F(0), F(2), F(4), F(8))
EX = sum(p * x for p, x in zip(weights, X))

def cell_means(partition):
    out = []
    for members in partition:
        mass = sum(weights[i] for i in members)
        mean = sum(weights[i] * X[i] for i in members) / mass
        out.append((mass, mean))
    return out

for name, partition in (("A, B", ((0, 1), (2, 3))), ("C, D", ((0,), (1, 2, 3)))):
    pairs = cell_means(partition)
    weighted = sum(mass * mean for mass, mean in pairs)
    unweighted = sum(mean for mass, mean in pairs) / len(pairs)
    print(f"partition {name}: (P(cell), cell mean) = {[(str(a), str(b)) for a, b in pairs]}")
    print(f"   weighted by P(cell): {weighted}   unweighted: {unweighted}   E[X] = {EX}")

joint = {(0, 0): F(2, 10), (0, 1): F(1, 10), (0, 2): F(0), (1, 0): F(1, 10), (1, 1): F(2, 10), (1, 2): F(1, 10),
         (2, 0): F(0), (2, 1): F(1, 10), (2, 2): F(2, 10)}
tower = F(0)
for x in (0, 1, 2):
    p_x = sum(m for (xx, y), m in joint.items() if xx == x)
    m_x = sum(y * m for (xx, y), m in joint.items() if xx == x) / p_x
    tower += p_x * m_x
    print(f"x = {x}: p_X = {p_x}, E[Y | X = x] = {m_x}, product {p_x * m_x}")
print("E[E[Y | X]] =", tower, "   E[Y] =", sum(y * m for (x, y), m in joint.items()))
```
<!-- out:054-15 -->
```text
partition A, B: (P(cell), cell mean) = [('1/2', '3/2'), ('1/2', '6')]
   weighted by P(cell): 15/4   unweighted: 15/4   E[X] = 15/4
partition C, D: (P(cell), cell mean) = [('1/8', '0'), ('7/8', '30/7')]
   weighted by P(cell): 15/4   unweighted: 15/7   E[X] = 15/4
x = 0: p_X = 3/10, E[Y | X = x] = 1/3, product 1/10
x = 1: p_X = 2/5, E[Y | X = x] = 1, product 2/5
x = 2: p_X = 3/10, E[Y | X = x] = 5/3, product 1/2
E[E[Y | X]] = 1    E[Y] = 1
```

- `cell_means(partition)` returns, for each cell, the pair (probability of the cell, conditional mean in the cell).
- `weighted` is the outer average with the cell probabilities as weights: the tower identity's left side. `unweighted` is the plain mean of the cell means: the mistake.
- The second half does the same on the tenths table, with the cells `{X=0}`, `{X=1}`, `{X=2}`.

#### Idea 2: the weighting identity, and why `H` must be constant on cells

**Say it aloud.** Read `E[H E[X|𝒫]]=E[HX]` as "the expectation of H times the conditional expectation of X given the partition P equals the expectation of H times X", and add the hypothesis aloud: "for every H that is constant on each cell of P".

**How to think about it.**

1. *What is `H`?* Any random variable that uses only the information "which cell": its value is some number `h_j` on the whole cell `A_j`. Examples: a constant; the indicator of a cell; any function of `Y` when the partition is made by `Y`.
2. *What does the identity say?* For averaging against such an `H`, `X` may be replaced by its blurred copy `Z`.
3. *Why the hypothesis?* The proof pulls `h_j` out of the cell's sum. A factor that varies inside the cell cannot be pulled out.
4. *The tower identity is the special case* `H=1`.

**By hand, every step.** *To show:* `E[HZ]=E[HX]`. *May assume:* `H=h_j` on `A_j` for every `j`.

1. `E[HX]=Σ_j Σ_(ω∈A_j) H(ω)X(ω)p(ω)`. (Definition; group by cell.)
2. `=Σ_j h_j Σ_(ω∈A_j) X(ω)p(ω)`. (Inside `A_j`, `H(ω)=h_j`; factor it out. **The constancy hypothesis is used here.**)
3. `=Σ_j h_j m_j P(A_j)`. (The cell-share equation `m_j P(A_j)=Σ_(ω∈A_j) X(ω)p(ω)` from the tower proof.)
4. `E[HZ]=Σ_j Σ_(ω∈A_j) h_j m_j p(ω)=Σ_j h_j m_j P(A_j)`. (On `A_j` both `H` and `Z` are constant.)
5. Steps 3 and 4 give the same number.

With numbers, `H=1_B` (1 on `ω3, ω4`, 0 on `ω1, ω2`):

1. `E[HZ]=0×(3/2)×1/8+0×(3/2)×3/8+1×6×1/4+1×6×1/4=3/2+3/2=3`.
2. `E[HX]=0+0+1×4×1/4+1×8×1/4=1+2=3`. Equal.

Now drop the hypothesis: `H=X`, which is not constant on the cells.

1. `E[XZ]=0×(3/2)×1/8+2×(3/2)×3/8+4×6×1/4+8×6×1/4=0+9/8+6+12=153/8`.
2. `E[X·X]=E[X²]=43/2=172/8`.
3. `153/8≠172/8`. The identity fails, as exercise 12 shows on a smaller example.

#### Idea 3: nested partitions

**Say it aloud.** Read `E[E[X|𝒬]|𝒫]=E[X|𝒫]` almost surely as "the conditional expectation, given the coarse partition P, of the conditional expectation of X given the fine partition Q, equals the conditional expectation of X given the coarse partition P, almost surely". Keep "almost surely": the two sides may differ on a coarse cell of probability zero, where each side holds an arbitrary finite value (the proof below shows where). By meaning: "averaging in small groups and then averaging those results in large groups gives the same as averaging in large groups directly". `𝒬` is a **refinement** of `𝒫`: every cell of `𝒬` lies inside one cell of `𝒫`.

**By hand, every step.** Exercise 9: four equally weighted outcomes, `X=(1,3,5,11)`. Coarse cells: `{ω1,ω2}`, `{ω3,ω4}`. Fine cells: `{ω1}`, `{ω2}`, `{ω3,ω4}`.

1. Coarse means: `(1+3)/2=2` and `(5+11)/2=8`. So `E[X|𝒫]=(2,2,8,8)`.
2. Fine means: `1`, `3`, and `(5+11)/2=8`. So `W=E[X|𝒬]=(1,3,8,8)`.
3. Now condition `W` on the coarse partition. First coarse cell: `(1+3)/2=2`. Second: `(8+8)/2=8`.
4. `E[W|𝒫]=(2,2,8,8)`. This equals `E[X|𝒫]` from step 1.
5. All unconditional means agree: `(1+3+5+11)/4=5`, `(2+2+8+8)/4=5`, `(1+3+8+8)/4=5`.

Why it holds in general: inside one coarse cell, apply the tower identity to the fine cells contained in it, using the conditional weights of that coarse cell. That is the section's sentence "applying the same calculation within each coarse cell". The same argument, one step at a time.

*To show:* `E[W|𝒫]=E[X|𝒫]` almost surely, where `W=E[X|𝒬]`. *May assume:* `𝒫` and `𝒬` are finite partitions, and every cell of `𝒬` lies inside one cell of `𝒫`.

1. Fix a coarse cell `A` with `P(A)>0`. The fine cells that lie inside `A`, call them `B_1,…,B_r`, are disjoint and together make up `A`. (Each outcome of `A` is in exactly one fine cell, because `𝒬` is a partition, and that fine cell lies inside one coarse cell, which must be `A`, because it contains an outcome of `A`. This is where the refinement hypothesis is used.)
2. `W` is constant on each `B_i`; call its value there `w_i`. If `P(B_i)>0`, `w_i` is the fine-cell mean; if `P(B_i)=0`, `w_i` is the arbitrary finite value chosen for that cell.
3. `E[W|A]=Σ_(ω∈A) W(ω)p(ω)/P(A)`. (Definition of the conditional mean given an event of positive probability.)
4. `=Σ_i w_i P(B_i)/P(A)`. (Group the outcomes of `A` by fine cell, as in step 4 of the tower proof; factor `w_i` out of each group.)
5. `=Σ_i Σ_(ω∈B_i) X(ω)p(ω)/P(A)`. (The cell-share equation `w_i P(B_i)=Σ_(ω∈B_i) X(ω)p(ω)` of steps 2 and 3 of the tower proof, once per fine cell; for a zero-probability fine cell both sides are 0.)
6. `=Σ_(ω∈A) X(ω)p(ω)/P(A)=E[X|A]`. (The `B_i` are disjoint and make up `A`, so the double sum visits every outcome of `A` once.)
7. So at every outcome of a coarse cell with positive probability, `E[W|𝒫]` and `E[X|𝒫]` take the same value.
8. On a coarse cell with `P(A)=0`, neither side is computed: each was given an arbitrary finite value there, and the two choices may differ. All such cells together have probability 0 (a finite sum of zeros). So the two random variables agree outside an event of probability zero, which is the meaning of "almost surely" given in the conditional-mean section.

With exercise 9: the coarse cell `{ω3,ω4}` holds the single fine cell `{ω3,ω4}`, so step 5 is `8×(1/2)/(1/2)=8`; the coarse cell `{ω1,ω2}` holds `{ω1}` and `{ω2}`, and steps 4 to 6 give `(1×1/4+3×1/4)/(1/2)=1×1/2+3×1/2=2`. Both match step 3 above.

<!-- run:054-16 -->
```python
from fractions import Fraction as F

def conditional(values, weights, partition):
    out = [None] * len(values)
    for members in partition:
        mass = sum(weights[i] for i in members)
        mean = sum(weights[i] * values[i] for i in members) / mass
        for i in members:
            out[i] = mean
    return out

def E(values, weights):
    return sum(p * v for p, v in zip(weights, values))

w4 = (F(1, 8), F(3, 8), F(1, 4), F(1, 4))
X = (F(0), F(2), F(4), F(8))
Z = conditional(X, w4, ((0, 1), (2, 3)))
H = (0, 0, 1, 1)
print("H = indicator of B:  E[H Z] =", E([h * z for h, z in zip(H, Z)], w4), "  E[H X] =", E([h * x for h, x in zip(H, X)], w4))
print("H = X (not allowed): E[X Z] =", E([x * z for x, z in zip(X, Z)], w4), "  E[X X] =", E([x * x for x in X], w4))

equal = (F(1, 4),) * 4
X9 = (F(1), F(3), F(5), F(11))
coarse = ((0, 1), (2, 3))
fine = ((0,), (1,), (2, 3))
given_coarse = conditional(X9, equal, coarse)
given_fine = conditional(X9, equal, fine)
fine_then_coarse = conditional(given_fine, equal, coarse)
print("E[X | coarse]            :", [str(v) for v in given_coarse])
print("E[X | fine]              :", [str(v) for v in given_fine])
print("E[ E[X | fine] | coarse ]:", [str(v) for v in fine_then_coarse], " equal to E[X | coarse]:", fine_then_coarse == given_coarse)
```
<!-- out:054-16 -->
```text
H = indicator of B:  E[H Z] = 3   E[H X] = 3
H = X (not allowed): E[X Z] = 153/8   E[X X] = 43/2
E[X | coarse]            : ['2', '2', '8', '8']
E[X | fine]              : ['1', '3', '8', '8']
E[ E[X | fine] | coarse ]: ['2', '2', '8', '8']  equal to E[X | coarse]: True
```

- `conditional(values, weights, partition)` returns the conditional-expectation random variable as a list in outcome order: the cell mean written into every position of the cell.
- `H = (0, 0, 1, 1)` is the indicator of `B`. The first printed line shows the weighting identity holding (`3` and `3`); the second shows it failing for `H=X` (`153/8` and `43/2`).
- `conditional(given_fine, equal, coarse)` conditions the already-conditioned variable on the coarse partition: the nested version.

#### Idea 4: the tower rule on a next-token table

**How to think about it.** The expected loss of a next-token model over all (context, next token) pairs is `E[loss]`. The previous part computed `E[loss | context]` for each context. The tower rule says `E[loss]=Σ_context P(context)×E[loss | context]`. Suppose "the" is the context with probability `2/3` and "cat" with probability `1/3` (in lesson 053's pair table, "the" was the previous word 4 times and "cat" 2 times; keeping only these two contexts gives `4/6` and `2/6`).

**By hand, every step.**

1. `E[loss | the]=1.1321` and `E[loss | cat]=0.9163`. (Previous part, snippet 054-14, rounded to four places.)
2. `E[loss]=(2/3)(1.1321)+(1/3)(0.9163)`. (Tower rule, weights `P(context)`.)
3. `≈0.75473+0.30543=1.06016`, about `1.0602` from these four-digit inputs. Carrying full precision instead (the run below does), `E[loss | the]=1.132052…` and `E[loss | cat]=0.916291…`, so `(2/3)(1.132052)+(1/3)(0.916291)≈0.754702+0.305430=1.060132≈1.0601` nats per token. The last digit differs because the four-digit inputs were already rounded; `1.0601` is the correct four-place value.
4. The unweighted mean of the two conditional losses would be `(1.1321+0.9163)/2=1.0242`: the common mistake of Idea 1, here an error of `0.036` nats.

<!-- run:054-17 -->
```python
import math

context_prob = {"the": 2 / 3, "cat": 1 / 3}
true_next = {"the": {"cat": 0.5, "mat": 0.25, "rat": 0.25}, "cat": {"sat": 0.5, "ate": 0.5}}
model_next = {"the": {"cat": 0.6, "mat": 0.3, "rat": 0.1}, "cat": {"sat": 0.8, "ate": 0.2}}

def expected_loss(model):
    per_context = {c: sum(p * -math.log(model[c][t]) for t, p in law.items()) for c, law in true_next.items()}
    overall = sum(context_prob[c] * per_context[c] for c in per_context)
    return per_context, overall

per_context, overall = expected_loss(model_next)
direct = sum(context_prob[c] * p * -math.log(model_next[c][t]) for c, law in true_next.items() for t, p in law.items())
print("E[loss | context]:", {c: round(v, 4) for c, v in per_context.items()})
print(f"tower rule, weighted by P(context): {overall:.4f}")
print(f"direct sum over all five joint cells: {direct:.4f}")
print(f"unweighted mean of the two conditional losses (wrong): {sum(per_context.values()) / 2:.4f}")

best_per_context, best = expected_loss(true_next)
print("best possible, model equal to the true table:", {c: round(v, 4) for c, v in best_per_context.items()}, f"overall {best:.4f}")
```
<!-- out:054-17 -->
```text
E[loss | context]: {'the': 1.1321, 'cat': 0.9163}
tower rule, weighted by P(context): 1.0601
direct sum over all five joint cells: 1.0601
unweighted mean of the two conditional losses (wrong): 1.0242
best possible, model equal to the true table: {'the': 1.0397, 'cat': 0.6931} overall 0.9242
```

- `expected_loss(model)` returns the per-context conditional expected losses and their `P(context)`-weighted mean.
- `direct` computes the same expectation without conditioning: it runs over the five joint cells (context, next token), each with joint mass `P(context)×p(token | context)` (lesson 053: joint equals marginal times conditional), and adds mass times loss. It agrees with the tower-rule value.
- The last line evaluates a model whose table equals the true table. Its expected loss, `0.9242`, is lower than this model's `1.0601`, and no model can go lower on this data.

**Picture.** Left: the table of all five (context, next token) pairs, with the true conditional probability, the model's probability, the loss `−ln q`, and the product `p × loss`. Adding the last column within one context gives that context's expected loss. Right: for each context and for the whole, the hatched bar is this model's expected loss and the white bar is the best possible value, reached when the model's table equals the true one. The "overall" bars are the `P(context)`-weighted means of the bars to their left: the tower rule. Conclude: the overall loss is not a plain average of the per-context losses, and part of every bar (the white part) cannot be removed by any model.

![Left: a table of the five context and next-token pairs with true probability, model probability, loss and their product. Right: grouped bars of expected loss given the, given cat and overall, each beside a white bar for the best possible value](../../figures/054_next_token_loss.png)

**Why a researcher cares.** The tower rule is how a training loss is assembled: a mean over positions of a per-position expected loss, each position weighted by how often its context occurs. [code/transformer.py](../../../code/transformer.py) line 349, `return loss[keep].mean()`, takes the outer average with equal weight per kept token, so contexts that occur often count in proportion. The white bars are the floor of [Chapter 16, section 16.6](../../../tutorial/16_probability_and_information_theory.md): "Expected cross-entropy under the true conditional data distribution cannot fall below its conditional entropy." For this table that floor is `0.9242` nats per token. A researcher who does not separate the floor from the excess may spend effort on a loss that cannot fall further, or may average per-task or per-length losses with equal weights and report a number that no longer equals the token-level loss.

## Countable sums need an integrability rule

For a nonnegative countably valued variable, define expectation as the sum of its nonnegative value-weight products, allowing the value +∞. Lesson 053's finite-subsum argument makes such sums independent of enumeration and permits regrouping. A finite expected value is an additional property, not a consequence of probabilities summing to one.

For a signed variable define `X⁺=max(X,0)` and `X⁻=max(−X,0)`. Then X=X⁺−X⁻ and |X|=X⁺+X⁻. Call X **integrable** when `E[|X|]<∞`. In that case both nonnegative expectations are finite, and

`E[X]=E[X⁺]−E[X⁻]`

is a finite number. Equivalently its value-weight series converges absolutely. Outside a sufficiently large finite collection, the sum of absolute contributions is arbitrarily small; every grouping of that tail has magnitude no larger. This explains why grouping and rearranging an integrable expectation preserves the answer.

Linearity extends to integrable countable variables: `|aX+bY|≤|a||X|+|b||Y|` first guarantees integrability, then absolutely convergent sums may be split. For independent integrable X,Y, nonnegative regrouping gives `E[|XY|]=E[|X|]E[|Y|]<∞`; factoring finite rectangles and controlling absolute tails then justifies `E[XY]=E[X]E[Y]`. Independence alone does not supply those finite moments.

The finite-partition conditional formulas also extend to an integrable countably valued X. Write the cell formula as `E[X|A]=Σ_x x P({X=x}∩A)/P(A)`, summing over values rather than requiring an enumeration of the underlying outcomes. On a cell A of positive probability, `E[|X|1_A]≤E[|X|]<∞`, so its conditional weighted sum converges absolutely and its absolute conditional mean is at most E[|X|]/P(A). There are only finitely many cells, so the resulting group-constant variable is integrable. Regrouping the absolutely convergent contributions proves the same tower and cell-weighting identities, including nested finite partitions. This permits conditioning an unbounded integrable variable on a finite question; it does not construct conditional expectation for arbitrary information families. Establish integrability before applying these finite-mean identities.

Consider the model P(N=n)=2⁻ⁿ for n≥1 and X=2ᴺ. The probabilities sum to one, but the first M expected-value contributions each equal one, so their sum is M. Thus E[X]=+∞. It is a defined nonnegative extended expectation, not a finite mean.

For a signed example, give each pair (sign,n), with sign ±1 and n≥1, probability 2⁻⁽ⁿ⁺¹⁾, and set X=sign×2ⁿ. The total probability is Σ_n 2⁻ⁿ=1. Each positive contribution is 1/2 and each negative magnitude contribution 1/2, so E[X⁺]=E[X⁻]=+∞. Pairing opposite terms to display zero would conceal the undefined subtraction ∞−∞. This variable has no expectation under the signed expectation definition; symmetry does not manufacture one. If exactly one side is infinite, one can define the corresponding signed extended expectation, but it is not an integrable finite mean used by our algebraic identities.

### Step by step: countable sums, infinite means and means that do not exist

This part computes one finite mean of a countably-valued variable term by term, one infinite mean, and one signed example whose "mean" changes with the order of addition. It then slows down the definition of integrable and shows in a simulation what a sample average does in each case.

#### Idea 1: a nonnegative countable expectation is a supremum of partial sums, and it may be `+∞`

**Say it aloud.** For a nonnegative variable with countably many values, read `E[X]=Σ_x x p_X(x)` as before, and add: "the sum of nonnegative terms, which is either a finite number or plus infinity". The heading's word **supremum** means "least upper bound" (lessons 037 and 038; lesson 053 used it to define a countable sum of nonnegative terms): the supremum of the partial sums is the smallest number that is at least as large as every partial sum, and it is `+∞` when no number is. For nonnegative terms the partial sums never decrease, so their supremum is also their limit. Say "the expectation is plus infinity" or "the mean is infinite". Do not say "the mean does not exist" for this case: for a nonnegative variable the expectation is defined; it is `+∞`.

**How to think about it.**

1. *What kind of object?* A number in `[0,+∞]`: a nonnegative real number or the symbol `+∞`.
2. *Why is the order of the terms irrelevant?* The terms `x p_X(x)` are nonnegative, so lesson 053's regrouping fact applies: every order and every grouping gives the same total.
3. *Do the probabilities totalling one keep the mean finite?* No. The masses shrink, but the values can grow as fast as the masses shrink.
4. *Smallest example of each kind,* with the law `P(N=n)=2^(−n)` for `n=1,2,3,…`: the variable `N` has mean 2; the variable `X=2^N` has mean `+∞`.

**By hand, every step.** First `E[N]=Σ_n n 2^(−n)`.

1. Terms: `1×1/2=1/2`, `2×1/4=1/2`, `3×1/8=3/8`, `4×1/16=1/4`, `5×1/32=5/32`.
2. Partial sums: `1/2`; `1/2+1/2=1`; `1+3/8=11/8`; `11/8+1/4=13/8`; `13/8+5/32=57/32`.
3. As decimals: `0.5, 1, 1.375, 1.625, 1.78125`. They rise and slow down.
4. The exact total, by the regrouping of exercise 10. Write `n` as a sum of `n` ones: `n=Σ_(k=1)^n 1`. Then `Σ_n n 2^(−n)=Σ_n Σ_(k≤n) 2^(−n)`.
5. Swap the order of the two sums: the pairs `(n,k)` with `1≤k≤n` are the same pairs as those with `k≥1` and `n≥k`. So the double sum equals `Σ_(k≥1) Σ_(n≥k) 2^(−n)`. (Regrouping of nonnegative terms, lesson 053. This is where nonnegativity is used.)
6. Inner sum: `Σ_(n≥k) 2^(−n)=2^(−k)+2^(−k−1)+…`, a geometric series with first term `2^(−k)` and ratio `1/2`: `2^(−k)/(1−1/2)=2^(1−k)`. (Lesson 015.)
7. Outer sum: `Σ_(k≥1) 2^(1−k)=1+1/2+1/4+…=1/(1−1/2)=2`.
8. So `E[N]=2`. The inner sum in step 6 is `P(N≥k)`, so the computation also shows `E[N]=Σ_(k≥1) P(N≥k)`.

Now `X=2^N`.

1. Terms: `2^1×2^(−1)=1`, `2^2×2^(−2)=1`, `2^3×2^(−3)=1`. Every term is `2^n×2^(−n)=1`. (Exponent law: `2^n×2^(−n)=2^0=1`, lesson 006.)
2. The sum of the first `M` terms is `M`.
3. For any number `K`, however large, the partial sum exceeds `K` once `M>K`. The partial sums have no upper bound.
4. So `E[X]=+∞`.

The masses still total one: `Σ_n 2^(−n)=1`. A valid probability model can have an infinite mean.

#### Idea 2: signed variables, positive and negative parts, and "integrable"

**Say it aloud.** Read `X⁺=max(X,0)` as "X plus equals the larger of X and zero": the **positive part**. Read `X⁻=max(−X,0)` as "X minus equals the larger of minus X and zero": the **negative part**. Both are nonnegative variables; the negative part is not negative. Read `E[|X|]<∞` as "the expectation of the absolute value of X is finite"; a variable with this property is called **integrable**. Read `E[X]=E[X⁺]−E[X⁻]` as "the expectation of X equals the expectation of X plus minus the expectation of X minus": the total of the positive part minus the total of the negative part.

**How to think about it.**

1. *Why split?* A sum with mixed signs can depend on the order of its terms (lesson 053's rearranged series). The two parts are each nonnegative, so each has an order-free total. The mean is then defined as the difference of the two totals.
2. *Check the split at a number.* For `x=5`: `x⁺=5`, `x⁻=0`, `x⁺−x⁻=5`, `x⁺+x⁻=5=|5|`. For `x=−3`: `x⁺=0`, `x⁻=3`, `x⁺−x⁻=−3`, `x⁺+x⁻=3=|−3|`. So `X=X⁺−X⁻` and `|X|=X⁺+X⁻` at every outcome.
3. *Four cases.* Both totals finite: `X` is integrable and `E[X]` is a finite number. Only `E[X⁺]` infinite: `E[X]=+∞`. Only `E[X⁻]` infinite: `E[X]=−∞`. Both infinite: the difference is `∞−∞`, which has no value; `E[X]` is undefined.
4. *Which case do the lesson's identities need?* The first. Linearity, the product rule and the tower identity were proved for finite sums; they extend to integrable variables, and they can fail outside that case.

**By hand, every step.** The section's signed example: pairs `(sign, n)` with sign `+1` or `−1` and `n≥1`, each with probability `2^(−(n+1))`, and `X=sign×2^n`.

1. Check the total probability: for each `n` there are two pairs, total `2×2^(−(n+1))=2^(−n)`; summing over `n` gives 1.
2. Positive part: the pair `(+1,n)` contributes `2^n×2^(−(n+1))=2^(−1)=1/2`. There is one such term for every `n`, so `E[X⁺]=1/2+1/2+1/2+…=+∞`.
3. Negative part: the pair `(−1,n)` contributes magnitude `2^n×2^(−(n+1))=1/2`. So `E[X⁻]=+∞`.
4. `E[X]=E[X⁺]−E[X⁻]` would be `∞−∞`. Undefined.
5. What pairing does: adding the terms in the order `+1/2, −1/2, +1/2, −1/2, …` gives partial sums `1/2, 0, 1/2, 0, …`, which do not settle. Grouping them in pairs `(+1/2−1/2)+(+1/2−1/2)+…` gives `0+0+…=0`. Taking two positive terms for each negative term, `+1/2+1/2−1/2, +1/2+1/2−1/2, …`, gives group totals `1/2` each and partial sums that grow without bound. Three procedures, three behaviours. There is no number that deserves the name "the mean".

Why linearity extends to integrable variables, slowly:

1. For any two real numbers, `|u+v|≤|u|+|v|`. (Triangle inequality, lesson 003.) So `|aX+bY|≤|a||X|+|b||Y|` at every outcome.
2. Taking expectations of nonnegative variables keeps the inequality, so `E[|aX+bY|]≤|a|E[|X|]+|b|E[|Y|]<∞`. (Monotonicity; linearity for nonnegative sums by regrouping.) So `aX+bY` is integrable.
3. An absolutely convergent sum may be split and regrouped (its positive and negative parts are each finite nonnegative sums). So the finite proof's steps "split the sum" and "factor out a constant" remain valid.

Step 3 in detail. The definition is `E[U]=E[U⁺]−E[U⁻]`, and the positive part of a sum is not the sum of the positive parts: with `X=−1`, `Y=3` at one outcome, `(X+Y)⁺=2` while `X⁺+Y⁺=0+3=3`. So the proof goes through an identity in which every term is nonnegative. Take `X`, `Y` integrable and `U=X+Y` (integrable by step 2).

4. At every outcome, `U⁺−U⁻=U=X+Y=X⁺−X⁻+Y⁺−Y⁻`. (`V=V⁺−V⁻` for each of the three variables.)
5. Add `U⁻+X⁻+Y⁻` to both sides: `U⁺+X⁻+Y⁻=U⁻+X⁺+Y⁺` at every outcome. Both sides are sums of nonnegative variables.
6. Take expectations. For nonnegative variables the expectation of a sum is the sum of the expectations, because all the value-weight terms are nonnegative and may be split and regrouped (lesson 053). So `E[U⁺]+E[X⁻]+E[Y⁻]=E[U⁻]+E[X⁺]+E[Y⁺]`.
7. All six numbers are finite (integrability of `U`, `X`, `Y`), so finite subtraction is allowed: `E[U⁺]−E[U⁻]=(E[X⁺]−E[X⁻])+(E[Y⁺]−E[Y⁻])`, that is, `E[X+Y]=E[X]+E[Y]`. Without finiteness this step would subtract infinities, which is the `∞−∞` of the signed example.
8. Constants. For `a≥0`: `(aX)⁺=aX⁺` and `(aX)⁻=aX⁻`, so `E[aX]=aE[X⁺]−aE[X⁻]=aE[X]` (a nonnegative constant comes out of a nonnegative sum). For `a<0`: multiplying by a negative number swaps the parts, `(aX)⁺=(−a)X⁻` and `(aX)⁻=(−a)X⁺`, so `E[aX]=(−a)E[X⁻]−(−a)E[X⁺]=a(E[X⁺]−E[X⁻])=aE[X]`.
9. Steps 7 and 8 together give `E[aX+bY]=aE[X]+bE[Y]`.

With numbers: two outcomes of weight `1/2`, `X=(−1, 2)`, `Y=(3, −5)`, so `U=(2, −3)`. Step 5 at the two outcomes: `2+1+0=3=0+0+3` and `0+0+5=5=3+2+0`. Step 6: `1+1/2+5/2=4=3/2+1+3/2`. Step 7: `E[U]=1−3/2=−1/2`, and `E[X]+E[Y]=(1−1/2)+(3/2−5/2)=1/2−1=−1/2`.

The product rule and the conditional formulas for countable variables, which the section states in two sentences each, slowly. First a word the section uses: a **moment** of `X` is an expectation of a power of `X`; `E[X]` is the first moment and `E[X²]` the second (the translation-practice section uses "second moment"). "Those finite moments" in the section means the finite absolute first moments `E[|X|]<∞` and `E[|Y|]<∞`, that is, integrability of `X` and of `Y`.

*The product rule.* *To show:* if `X`, `Y` are independent and integrable, then `XY` is integrable and `E[XY]=E[X]E[Y]`. Number the values of `X` as `x_1, x_2, …` and those of `Y` as `y_1, y_2, …`.

1. `E[|XY|]=Σ_i Σ_j |x_i||y_j| p_X(x_i)p_Y(y_j)`. (Grouped rule for the pair, with the independence factorization in every cell.)
2. The terms are nonnegative, so the double sum may be taken row by row, and in each row the constant `|x_i|p_X(x_i)` comes out: `=Σ_i |x_i|p_X(x_i)×Σ_j |y_j|p_Y(y_j)=E[|X|]E[|Y|]`. (Regrouping nonnegative terms, lesson 053.) This is finite, so `XY` is integrable.
3. For each `K`, take the finite rectangle of cells `(x_i, y_j)` with `i≤K` and `j≤K`. On it, finite distributivity (the finite proof above) gives `Σ_(i≤K) Σ_(j≤K) x_i y_j p_X(x_i)p_Y(y_j)=(Σ_(i≤K) x_i p_X(x_i))×(Σ_(j≤K) y_j p_Y(y_j))`.
4. As `K` grows, the right side tends to `E[X]E[Y]`: each factor tends to its full sum (each converges absolutely, by integrability), and the limit of a product is the product of the limits (lesson 037).
5. The left side differs from `E[XY]` by the sum over the cells outside the rectangle. Its magnitude is at most the sum of `|x_i||y_j|p_X(x_i)p_Y(y_j)` over those cells, which is `E[|XY|]` minus the same absolute sum over the rectangle. By step 2 and lesson 053 (the rectangles eventually contain every cell), the rectangle's absolute sums increase to `E[|XY|]`, so this difference tends to 0. This is the section's "controlling absolute tails".
6. So the left side of step 3 tends to `E[XY]` and the right side to `E[X]E[Y]`. They are equal for every `K`, so the limits are equal.

Why independence alone is not enough: let `X` and `Y` be independent, each with the law of `2^N` from Idea 1. Then `E[|X|]=+∞`, step 2 gives `E[|XY|]=(+∞)(+∞)=+∞`, and step 4 has no finite limits to multiply. The product rule is a statement about finite numbers, and integrability is what supplies them.

*Conditioning on a finite partition.* Take `X=N` with `P(N=n)=2^(−n)` and the partition `A={N odd}`, `Aᶜ={N even}`, with `P(A)=2/3` and `P(Aᶜ)=1/3` (lesson 053's odd and even groups).

1. `E[N|A]=Σ_(n odd) n 2^(−n)/P(A)`, the section's formula `Σ_x x P({X=x}∩A)/P(A)`. The numerator is a sum of nonnegative terms at most `E[N]=2`, so it converges. Evaluate the even contribution first, then subtract it from 2:
   - Write `2k 2^(−2k)=2k 4^(−k)`. (Exponent law.)
   - Write `k=Σ_(j=1)^k 1`. Then `Σ_(k≥1) 2k 4^(−k)=2Σ_(k≥1)Σ_(j=1)^k 4^(−k)`. (Expand `k` as a count of ones.)
   - Regroup the nonnegative terms: `=2Σ_(j≥1)Σ_(k≥j)4^(−k)`. (Lesson 053; each pair `1≤j≤k` appears once.)
   - Each inner geometric tail is `4^(−j)/(1−1/4)=(4/3)4^(−j)`. (Lesson 015, ratio `1/4`.)
   - The total is therefore `(8/3)Σ_(j≥1)4^(−j)=(8/3)[(1/4)/(1−1/4)]=(8/3)(1/3)=8/9`.
   - The odd contribution is `2−8/9=10/9`. Divide by `P(A)=2/3`: `E[N|A]=(10/9)/(2/3)=5/3`.
2. `E[N|Aᶜ]=(8/9)/(1/3)=8/3`.
3. The section's bound: `|E[X|A]|≤E[|X|]/P(A)`, here `5/3≤2/(2/3)=3`. The bound holds because the numerator is a part of the full absolute sum `E[|X|]`.
4. Tower identity: `(2/3)(5/3)+(1/3)(8/3)=10/9+8/9=2=E[N]`. The proof of Idea 1 of the tower part goes through with countable sums, because every regrouping is of an absolutely convergent sum.

**In Python, line by line.**

<!-- run:054-18 -->
```python
from fractions import Fraction as F

partial_n = F(0)
partial_x = F(0)
for n in range(1, 41):
    mass = F(1, 2**n)
    partial_n += n * mass
    partial_x += 2**n * mass
    if n in (1, 2, 3, 4, 5, 10, 20, 40):
        print(f"first {n:>2} terms: E[N] partial sum {float(partial_n):.6f}   E[2^N] partial sum {partial_x}")

terms = []
for n in range(1, 13):
    terms.append(F(2**n, 2**(n + 1)))
    terms.append(-F(2**n, 2**(n + 1)))
alternating, running = [], F(0)
for t in terms:
    running += t
    alternating.append(str(running))
positives = [t for t in terms if t > 0]
negatives = [t for t in terms if t < 0]
two_for_one, running = [], F(0)
for k in range(len(negatives) // 2):
    running += positives[2 * k] + positives[2 * k + 1] + negatives[k]
    two_for_one.append(str(running))
print("signed example, order + - + - ...   partial sums:", alternating[:8])
print("signed example, order + + - ...     partial sums after each group:", two_for_one)
```
<!-- out:054-18 -->
```text
first  1 terms: E[N] partial sum 0.500000   E[2^N] partial sum 1
first  2 terms: E[N] partial sum 1.000000   E[2^N] partial sum 2
first  3 terms: E[N] partial sum 1.375000   E[2^N] partial sum 3
first  4 terms: E[N] partial sum 1.625000   E[2^N] partial sum 4
first  5 terms: E[N] partial sum 1.781250   E[2^N] partial sum 5
first 10 terms: E[N] partial sum 1.988281   E[2^N] partial sum 10
first 20 terms: E[N] partial sum 1.999979   E[2^N] partial sum 20
first 40 terms: E[N] partial sum 2.000000   E[2^N] partial sum 40
signed example, order + - + - ...   partial sums: ['1/2', '0', '1/2', '0', '1/2', '0', '1/2', '0']
signed example, order + + - ...     partial sums after each group: ['1/2', '1', '3/2', '2', '5/2', '3']
```

- The first loop adds the terms `n·2^(−n)` and `2^n·2^(−n)` for `n=1` to 40 with exact fractions and prints selected partial sums. The first column approaches 2; the second equals the number of terms.
- `terms` holds the signed example's contributions, `+1/2` and `−1/2` for each `n` up to 12.
- The second loop adds them in the listed order (`+ − + − …`) and records the partial sums.
- The third loop adds two positive terms and one negative term per group and records the total after each group.
- Why the third loop uses 12 positive terms and only 6 negative ones. It prints the start of a rearrangement of the infinite series: group `k` (counting from 0) takes the positive terms number `2k` and `2k+1` and the negative term number `k`. In the infinite listing every term appears exactly once: the negative term number `k` in group `k`, and the positive term number `k` in group `⌊k/2⌋`. The 6 printed groups are the first 6 groups of that infinite listing; the negative terms numbered 6 to 11 belong to groups 6 to 11, which come later. So the snippet does not drop terms of a finite sum; it shows a prefix of a reordering of the infinite one. (Only the first 12 positive terms were stored, which is why it stops after 6 groups.)

The two orders of the same contributions give partial sums that oscillate between `1/2` and `0` in one case and climb in the other.

#### Idea 3: what a sample average does in each case

**How to think about it.** A sample average of a finite record is always a finite number, so a record cannot display "the mean is infinite" as a value. A finite record may show large jumps or may look stable; neither appearance establishes whether the model has a finite expectation. Here `Σ_n 2^n 2^(−n)=Σ_n 1=+∞` proves the infinite mean. The simulation illustrates one finite record. For any finite length `M`, independent draws can all have `N=1`, with probability `(1/2)^M>0`; then every running average of `2^N` in that record is 2, despite the infinite model mean. The snippet draws 20,000 values of `N` (toss a fair coin until the first tail; `N` is the number of tosses, so `P(N=n)=2^(−n)`) and tracks the running average of `N` and of `2^N` on the same draws.

<!-- run:054-19 -->
```python
import random

rng = random.Random(0)
draws = []
for _ in range(20000):
    n = 1
    while rng.random() < 0.5:
        n += 1
    draws.append(n)

total_n, total_x = 0, 0
for i, n in enumerate(draws, start=1):
    total_n += n
    total_x += 2 ** n
    if i in (10, 100, 1000, 10000, 20000):
        print(f"after {i:>5} draws: average of N = {total_n / i:.4f}   average of 2^N = {total_x / i:8.3f}"
              f"   largest N so far = {max(draws[:i])}")
```
<!-- out:054-19 -->
```text
after    10 draws: average of N = 1.7000   average of 2^N =    3.800   largest N so far = 3
after   100 draws: average of N = 1.8200   average of 2^N =    5.280   largest N so far = 6
after  1000 draws: average of N = 1.9970   average of 2^N =    8.614   largest N so far = 9
after 10000 draws: average of N = 1.9848   average of 2^N =   12.668   largest N so far = 13
after 20000 draws: average of N = 1.9945   average of 2^N =   11.985   largest N so far = 13
```

- `rng.random()` returns a float between 0 and 1; `rng.random() < 0.5` is true with probability one half. The `while` loop adds one to `n` for each "head" and stops at the first "tail".
- `total_n` and `total_x` are running totals of `N` and `2^N`; dividing by the number of draws so far gives the running averages.

In this run the average of `N` stays near 2 at the later printed checkpoints. The average of `2^N` changes from `3.8` at 10 draws to about `12.7` at 10,000, then about `12.0` at 20,000. A new largest `N` makes a value `2^N` larger than every previous value, so adding it raises the average. Other draws can move the average up or down. These are observations about this finite record. The earlier series calculation establishes `E[2^N]=+∞`; the record does not establish an infinite-sequence limit.

**Picture.** Both panels use the same 20,000 draws, and the horizontal axis (number of draws so far) is on a logarithmic scale so that early and late behaviour are both visible. Left: the running average of `N`, with a dashed line at `E[N]=2`; the later part of this record stays close to the line. Right: the running average of `2^N`, on a logarithmic vertical axis; this record has large upward jumps and intervals of decline. The two model expectations were established by the series calculations, not by the shapes of these curves. A different finite record may look different. A claim about convergence over infinitely many draws needs a theorem and a sampling assumption; lesson 058 takes up convergence.

![One finite record: the running average of N approaches the dashed line at 2 over the shown draws, while the running average of two to the power N has large jumps on logarithmic axes](../../figures/054_running_means.png)

**Common mistake.** Arguing "the law is symmetric about zero, so the mean is zero" without checking integrability. For the signed example the positive and negative contributions each total `+∞`, and the partial sums printed above show two different behaviours for two orders. A related mistake in practice: computing a sample average of a heavy-tailed quantity and reporting it as an estimate of "the mean"; the output above gives an average of `2^N` that depends on how many draws were made. How to notice: before using any identity of this lesson on a countable or unbounded variable, compute or bound `E[|X|]`; in data, watch whether the running average is driven by its few largest values. The repair: establish integrability first; if it fails, report a different summary (a median, or the mean of a capped variable, saying what the cap `c` is). Choose a finite cap `c≥0`. For a nonnegative variable the cap `min(X, c)` lies between 0 and `c`. For a signed variable such as the example above, `min(X, c)` caps only the large positive values and leaves the negative values unbounded: its negative part is still `X⁻`, with expectation `+∞`, so its mean is `−∞`. Cap both sides instead, `max(−c, min(X, c))`, which lies between `−c` and `c`.

**Why a researcher cares.** Loss values and gradient norms in training can have rare, very large values. Such values can cause large changes in a sample average, as the right panel illustrates; that behaviour alone does not establish an infinite mean. The practical tools are caps: gradient clipping caps the length of the gradient before the update ([Chapter 18, section 18.6](../../../tutorial/18_optimization_deep_dive.md) "Gradient clipping"; in code, [code/01_first_taste.py](../../../code/01_first_taste.py) line 236 calls `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)`), and a variable whose magnitude is capped (as a gradient's length is by clipping, or `max(−c, min(X, c))`, or `min(X, c)` for a nonnegative `X`) is integrable for a finite cap `c≥0`: `|Y|≤c` at every outcome gives `E[|Y|]≤E[c]=c<∞`. The same reasoning says where a cross-entropy can become infinite: if a model gives probability 0 to a token that occurs with positive probability, the loss `−ln 0` is `+∞` on an event of positive probability and the expected loss is `+∞`. That is the reason count-based models add a small constant to every count (lesson 053's `alpha`).

## Mental model

Expectation combines outcome values with their model weights. Conditional expectation first combines them within information groups, producing a new group-constant random variable. This picture explains the finite formulas and tower identity. It does not predict an individual observation, justify the model weights, or allow cancellation of two infinite totals.

## Speaking the language

Read E[X] as “the expectation of X,” meaning its probability-weighted value. Read E[g(X)] as “average the transformed values,” and distinguish it from g(E[X]). Read E[X|A] as “the mean of X conditional on the positive-probability event A.” Read E[X|Y] as “a random variable giving the conditional mean associated with the observed value of Y.” Say “integrable,” “absolute contributions,” and “equal almost surely” with their precise conditions.

## Translation practice

“Weight each possible duration by its probability” becomes `sum(p*x for p,x in ...)`. The pairs must align probabilities with their own values; reordering only one list changes the model. Predict every line before executing this exact finite calculation.

```python
from fractions import Fraction as F

weights = (F(1, 8), F(3, 8), F(1, 4), F(1, 4))
values = (F(0), F(2), F(4), F(8))
groups = ((0, 1), (2, 3))
if any(p < 0 for p in weights) or sum(weights) != 1:
    raise ValueError("invalid probability weights")
mean = sum(p * x for p, x in zip(weights, values))
second = sum(p * x**2 for p, x in zip(weights, values))
group_weights = []
group_means = []
for indices in groups:
    mass = sum(weights[i] for i in indices)
    if mass == 0:
        raise ValueError("this conditional mean requires positive mass")
    total = sum(weights[i] * values[i] for i in indices)
    group_weights.append(mass)
    group_means.append(total / mass)
tower = sum(p * m for p, m in zip(group_weights, group_means))
event_probability = sum(p for p, x in zip(weights, values) if x >= 4)
print("mean", mean)
print("second moment", second)
print("conditional means", [str(m) for m in group_means])
print("tower", tower)
print("event probability", event_probability)
```

Expected output:

```text
mean 15/4
second moment 43/2
conditional means ['3/2', '6']
tower 15/4
event probability 1/2
```

Here **second moment** means E[X²]. `zip` matches entries by position; `indices` lists the outcome positions in one group. `append` adds each calculated number to its output list. `str` converts the final Fractions to readable text without altering the calculations. This fixed example checks its weights and conditioning denominators; it is not a general parser for arbitrary malformed models. Repair “the program discovered the true average duration”: it calculated the expectation under the supplied finite model.

## Exercises

1. X takes −2,1,5 with probabilities 1/4,1/2,1/4. Find E[X] and E[X²]. Is the mean a possible value?
2. For that X, find E[3X−4]. Compare E[X²] with (E[X])² and explain the order of operations.
3. Let Y=−X. Prove E[X+Y]=0 without independence. Does the product identity follow as well?
4. Two events have probabilities 3/10 and 2/5. Find the expected number that occur. Does this determine the probability both occur?
5. Independent X takes 0 or 2 equally, and Y takes 1 with probability 3/4 or 4 with probability 1/4. Calculate E[XY] by factoring and by a joint sum.
6. X is equally likely −1 or one and Y=X. Calculate E[X], E[Y], and E[XY], identifying the failed factorization hypothesis.
7. X is uniform on {1,…,6}. Condition on the partition into odd and even values. Give the conditional-mean random variable, its expectation, and E[X 1_even].
8. A partition cell has probability zero. Why is its conditional mean formula undefined, and why can a finite assigned value there leave the tower identity unchanged?
9. Four equally weighted outcomes have X values 1,3,5,11. The coarse cells are the first two and last two; the fine cells separate the first two but retain the last two together. Compute both conditional variables and verify the nested tower property.
10. Under P(N=n)=2⁻ⁿ, use `n=Σ_(k=1)^n 1` and nonnegative regrouping to prove E[N]=2 without differentiating an infinite series.
11. In the same model, let X(n)=(−1)ⁿ2ⁿ. Determine E[X⁺], E[X⁻], and whether E[X] exists. Why do alternating signs not justify a mean of zero?
12. May the cell-weighting identity always use H=X? Test the claim when X is uniform on {0,2} and the partition has only the cell Ω.

## Worked solutions

1. E[X]=−2/4+1/2+5/4=5/4. E[X²]=4/4+1/2+25/4=31/4. The mean 5/4 is not one of the three possible values.
2. Linearity gives 3(5/4)−4=−1/4. The second moment is 31/4, whereas the squared mean is 25/16. The first averages outcome squares; the second squares one already averaged number.
3. X+Y=0 at every outcome, so its expectation is zero; linearity also gives E[X]−E[X]. For products, XY=−X², which generally differs in expectation from −(E[X])². Dependence has not obstructed addition but prevents automatic factorization.
4. The count is the sum of two indicators, giving expectation 3/10+2/5=7/10. The overlap probability is not determined by those marginals; linearity did not require or supply a joint independence model.
5. E[X]=1 and E[Y]=7/4, so the product mean is 7/4. The four joint probabilities are 3/8,1/8,3/8,1/8 for (0,1),(0,4),(2,1),(2,4). Their product contributions are 0,0,3/4,1, which sum to 7/4.
6. The marginal means are zero, while XY=1 gives E[XY]=1. The joint law puts no mass on unequal signs, so it does not factor into the two uniform marginals; X and Y are not independent.
7. Odd values average (1+3+5)/3=3; even values average (2+4+6)/3=4. The conditional variable is three on odd outcomes and four on even outcomes. Both cells have probability 1/2, so its mean is 7/2=E[X]. The even weighted contribution is (2+4+6)/6=2, also (1/2)4.
8. The formula divides by P(A)=0. Nevertheless all outcomes in that cell have zero total weight, so any finite assignment contributes zero to an unconditional weighted sum. This is an almost-sure definition, not a valid division by zero.
9. The coarse conditional values are (2,2,8,8); the fine values are (1,3,8,8). Averaging the fine values within the coarse cells gives (2,2,8,8) again. Their unconditional means all equal (1+3+5+11)/4=5.
10. Regroup the nonnegative terms: `Σ_n n2⁻ⁿ=Σ_(k≥1)Σ_(n≥k)2⁻ⁿ=Σ_(k≥1)2^(1−k)=2`. The geometric tails and nonnegative regrouping justify each step. The resulting finite value establishes integrability of this nonnegative N.
11. Each even n contributes one positively, giving E[X⁺]=+∞; each odd n contributes one in negative magnitude, giving E[X⁻]=+∞. Thus the signed expectation is undefined. The naturally ordered signed partial sums even oscillate, and regrouping divergent positive and negative totals cannot define the missing expectation.
12. Here Z=E[X|𝒫]=1 everywhere. Taking H=X gives E[HZ]=E[X]=1, while E[HX]=E[X²]=2. X is not constant within the only cell, so the weighting theorem's hypothesis fails. If H were cell-constant, the proved identity would apply.

## Checkpoint

Derive the grouped-function and linearity identities from outcome sums. Explain precisely where independence enters a product calculation. Construct a conditional-mean random variable, prove its tower identity with weighted cells, and handle a zero-probability cell. Before manipulating a countable expectation, decide whether it is nonnegative, integrable, or undefined as a difference of infinite totals. Model validation and sampling inference remain distinct tasks.

[Previous lesson](053_random_variables_joint_and_marginal_laws.md) · [Next lesson](055_variance_covariance_and_correlation.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever a mean, an "expected" quantity or an average loss appears in a paper, a log or your own code.

1. **The mean of what, over what?** Name the random variable (a loss, a count, a time) and the thing that is random (which example, which batch, which seed, which next token).
2. **What are the weights?** Equal weight per token, per example, per batch, per context? A probability from a model? Two means with different weights are different quantities.
3. **Is it a model quantity or an observed average?** An expectation is computed from a law. An average is computed from a record and varies from record to record.
4. **Is a function applied before or after the average?** `E[g(X)]` or `g(E[X])`: mean of logs or log of the mean, mean of squares or square of the mean, mean of exponentials or exponential of the mean.
5. **Is the step I am using linear?** For finite-valued or integrable variables, sums and constant factors pass through `E` without an independence assumption. Products, squares and ratios need separate justification. The integrability condition matters: with `P(N=n)=2^(−n)`, let `X=2^N` and `Y=−X`. Each contribution to `E[X]` is `2^n 2^(−n)=1`, so `E[X]=+∞`; similarly `E[Y]=−∞`. Yet `X+Y=0` at every outcome, so `E[X+Y]=0`, while `E[X]+E[Y]` is undefined.
6. **What justifies a product or a spread formula?** For finite-valued or integrable variables, linearity needs no independence. For such variables, independence is sufficient for `E[XY]=E[X]E[Y]`; Case 4 shows that a dependent pair can also satisfy it. For losses with the same finite variance `σ²`, zero covariance between every distinct pair is sufficient for their batch mean to have variance `σ²/B` and standard deviation `σ/√B`. Check the joint model or the cross terms before using those formulas.
7. **Conditional on what, and is that a number or a function?** `E[Y|X=x]` is a number for one `x`. `E[Y|X]` is a function of `X`. Its outer average uses the weights `p_X(x)`.
8. **Could the mean be infinite or undefined?** Unbounded values with slowly shrinking probabilities; a loss that can be `−ln 0`. Check `E[|X|]` before using any identity.
9. **Does a second route give the same number?** Sum over outcomes against sum over values; tower rule against direct sum; a mean that lies between the smallest and largest value.

### Where this lives in real systems

Each pointer below was checked by opening the file.

- **Expectation as a weighted sum.** [Chapter 16, section 16.2](../../../tutorial/16_probability_and_information_theory.md) of the main tutorial: `E_{x∼p}[f(x)] = Σ_x p(x) f(x)`, with the example `0.5 + 0.6 + 0.6 = 1.7`.
- **A loss as an expectation, and its floor.** The same chapter, section 16.5 (entropy as "the average surprise", `H(p) = E_{x∼p}[−log p(x)]`) and section 16.6 (`CE(p, q) = E_{x∼p}[−log q(x)]`, and "Expected cross-entropy under the true conditional data distribution cannot fall below its conditional entropy").
- **The outer average over tokens.** [code/transformer.py](../../../code/transformer.py), line 349: `return loss[keep].mean()`. Equal weight per kept token.
- **A function applied after the average.** [Chapter 16, section 16.7](../../../tutorial/16_probability_and_information_theory.md): `PPL = exp(CE)`, the exponential of the mean loss.
- **A minibatch as a random selection.** [code/10_information_theory.py](../../../code/10_information_theory.py), line 204: `ix = torch.randint(len(train) - block - 1, (batch,), generator=gen)`; [code/train_gpu.py](../../../code/train_gpu.py), line 72, the same draw for a multi-GPU step. The statement that the expectation is "over possible batch choices, at fixed parameters" is in [section 30 of the calculus and optimization foundations](../../../tutorial/00_math_foundations_3_calculus_optimization.md#sgd).
- **A mean of indicators, and the independence its error bar assumes.** [Chapter 42, section 42.1](../../../tutorial/42_evaluation.md): `p̂ = (1/n) Σ y_i`, and "Independence divides mean variance by n".
- **A cap that keeps averages stable.** [Chapter 18, section 18.6](../../../tutorial/18_optimization_deep_dive.md) and [code/01_first_taste.py](../../../code/01_first_taste.py), line 236: `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)`.

### A small investigation

**Question.** A batch mean is unbiased whatever the dependence inside the batch (linearity). Does the dependence inside the batch change the spread of the batch mean?

**Prediction, written before running.** Take a sequence of 4,096 per-example losses that drifts slowly along the sequence (neighbouring examples have similar losses, as neighbouring passages of one document do). Compare two ways to form batches of 32: (a) 32 positions chosen at random; (b) 32 consecutive positions, one batch starting at every position, wrapping around the end. Prediction 1: the mean of the batch means equals the full mean in both cases; for (b) exactly, because every example lies in exactly 32 of the 4,096 windows. Prediction 2: the spread of the consecutive-batch means is at least twice the spread of the random-batch means, because a consecutive batch sits in one part of the drift and its 32 losses rise and fall together.

**Method.** Build the losses as `1 + 0.5·sin(2π·i/1024)` plus uniform noise between `−0.3` and `0.3`, with a fixed seed. Compute the full mean. Form 2,000 random batches with `random.sample`, and all 4,096 wrapped consecutive windows. For each kind record the mean and the standard deviation of the batch means.

**Criterion, decided before running.** The prediction is confirmed if (a) the consecutive centre differs from the full mean by less than `1e-9`; (b) the random centre differs from the full mean by less than three times (random spread divided by `√2000`); (c) the ratio of the consecutive spread to the random spread is above 2. Any one failure refutes it.

<!-- run:054-20 -->
```python
import math
import random

rng = random.Random(0)
n, size = 4096, 32
losses = [1 + 0.5 * math.sin(2 * math.pi * i / 1024) + rng.uniform(-0.3, 0.3) for i in range(n)]
full_mean = sum(losses) / n

def centre_and_spread(means):
    centre = sum(means) / len(means)
    return centre, math.sqrt(sum((m - centre) ** 2 for m in means) / len(means))

random_means = [sum(rng.sample(losses, size)) / size for _ in range(2000)]
window_means = [sum(losses[(start + k) % n] for k in range(size)) / size for start in range(n)]
rc, rs = centre_and_spread(random_means)
wc, ws = centre_and_spread(window_means)

print(f"full mean of the {n} losses: {full_mean:.6f}")
print(f"random batches     : centre {rc:.6f}   spread {rs:.4f}")
print(f"consecutive batches: centre {wc:.6f}   spread {ws:.4f}")
print("(a) consecutive centre equals the full mean:", abs(wc - full_mean) < 1e-9)
print(f"(b) random centre within 3 * spread / sqrt(2000) = {3 * rs / math.sqrt(2000):.4f}:",
      abs(rc - full_mean) < 3 * rs / math.sqrt(2000))
print(f"(c) spread ratio consecutive / random = {ws / rs:.2f}; above 2:", ws / rs > 2)
```
<!-- out:054-20 -->
```text
full mean of the 4096 losses: 1.003332
random batches     : centre 1.002659   spread 0.0679
consecutive batches: centre 1.003332   spread 0.3557
(a) consecutive centre equals the full mean: True
(b) random centre within 3 * spread / sqrt(2000) = 0.0046: True
(c) spread ratio consecutive / random = 5.24; above 2: True
```

**Result.** All three parts of the criterion hold. Both centres agree with the full mean, the consecutive one to the last printed digit. The spreads differ by a large factor: a batch of 32 neighbouring examples gives a much noisier estimate of the full mean than a batch of 32 examples spread over the data.

**What would have changed my mind.** A consecutive centre different from the full mean would have contradicted linearity, and I would have looked for a bug in the wrap-around indexing. A spread ratio near 1 would have shown that the drift in this sequence was too weak to matter at this batch size. What this investigation does not show: how large the effect is in real text, where the dependence between neighbouring examples has a different form; and it says nothing about which batching trains a model better. It shows only that "unbiased" and "low spread" are separate properties, and that the second one depends on dependence while the first does not. This is one reason training code draws batch positions at random.

### Say it in one minute

"The expectation of a random variable is a weighted sum: each value times its probability, added up. It's a property of the model, not a prediction of the next observation, and it has the units of the variable. If I apply a function first, I average the function's values with the original probabilities; in general the mean of g of X is not g of the mean, so the order of 'apply' and 'average' matters. For finite-valued or integrable variables on the same space, expectation is linear: constants come out and the mean of a sum is the sum of the means, dependent or not. The proof rearranges a finite or absolutely convergent sum. That's why an expected count is a sum of probabilities and why a minibatch mean is unbiased. Products are different: the mean of X times Y needs the joint law, and it factors into the product of the means when the variables are independent. A conditional expectation given an event is a mean with the weights renormalised inside the event. Given a partition, or given another variable, it becomes a random variable: constant on each cell, a function of the conditioning value. Averaging it with the cells' probabilities gives back the overall mean; that's the tower rule, and it's how a loss over all contexts is built from the loss in each context. For variables with infinitely many values I first check that the mean of the absolute value is finite. If it isn't, the mean may be infinite or may not exist. A finite record can still look stable, so I cannot decide this from the appearance of its sample average."

## More practice, fully worked

Work each problem on paper before reading its solution.

### Problem 1 (routine, by hand)

`X` takes the values 1, 2, 6 with probabilities `1/2`, `1/3`, `1/6`. Find `E[X]`, `E[X²]`, `(E[X])²` and `E[2X+1]`.

**Solution.**

1. Check: `1/2+1/3+1/6=3/6+2/6+1/6=1`.
2. Products for the mean: `1×1/2=1/2`, `2×1/3=2/3`, `6×1/6=1`.
3. `E[X]=1/2+2/3+1=3/6+4/6+6/6=13/6`. (Weighted sum.)
4. Squares: `1, 4, 36`. Products: `1×1/2=1/2`, `4×1/3=4/3`, `36×1/6=6`.
5. `E[X²]=1/2+4/3+6=3/6+8/6+36/6=47/6`. (Grouped-function rule.)
6. `(E[X])²=(13/6)²=169/36`. Compare: `47/6=282/36`. They differ by `113/36`.
7. `E[2X+1]=2E[X]+1=26/6+1=32/6=16/3`. (Linearity.)
8. Check of step 7 from the values `3, 5, 13`: `3×1/2+5×1/3+13×1/6=9/6+10/6+13/6=32/6=16/3`.
9. Check of step 3: the mean `13/6≈2.17` lies between the smallest value 1 and the largest value 6.

### Problem 2 (by hand, conditional expectation and the tower rule)

A joint table has `P(X=0,Y=1)=1/8`, `P(X=0,Y=3)=3/8`, `P(X=1,Y=1)=2/8`, `P(X=1,Y=3)=2/8`. Find `E[Y|X=0]`, `E[Y|X=1]`, the law of the random variable `E[Y|X]`, and check the tower rule.

**Solution.**

1. Row `X=0`: cells `1/8, 3/8`; total `p_X(0)=4/8=1/2`.
2. Renormalise: `(1/8)/(4/8)=1/4` and `(3/8)/(4/8)=3/4`. Check: total 1.
3. `E[Y|X=0]=1×1/4+3×3/4=1/4+9/4=10/4=5/2`.
4. Row `X=1`: cells `2/8, 2/8`; total `1/2`. Renormalise: `1/2, 1/2`.
5. `E[Y|X=1]=1×1/2+3×1/2=2`.
6. `E[Y|X]` takes the value `5/2` with probability `p_X(0)=1/2` and the value `2` with probability `p_X(1)=1/2`.
7. Tower: `E[E[Y|X]]=(5/2)(1/2)+(2)(1/2)=5/4+1=9/4`.
8. Direct: `p_Y(1)=1/8+2/8=3/8`, `p_Y(3)=3/8+2/8=5/8`. `E[Y]=1×3/8+3×5/8=3/8+15/8=18/8=9/4`. Equal.

### Problem 3 (find and repair the error)

A report says: "Class A has 30 students with mean score 70. Class B has 10 students with mean score 90. So the mean score of all students is (70 + 90)/2 = 80." Find the error, say what was computed, and give the correct mean.

**Solution.**

1. Pick a student uniformly from the 40. The partition is {in A, in B}, with `P(A)=30/40=3/4` and `P(B)=10/40=1/4`.
2. The cell means are `E[score|A]=70` and `E[score|B]=90`.
3. Tower rule: `E[score]=70×3/4+90×1/4=52.5+22.5=75`.
4. The report used the weights `1/2` and `1/2`. That computes the mean of the two class means, which is the mean score of a student picked by first choosing a class with equal chances, then choosing a student uniformly within that class. The second step makes the conditional expected score equal to the listed class mean. Each student in A then has probability `(1/2)(1/30)=1/60`; each in B has probability `(1/2)(1/10)=1/20`. The students do not have equal weights under this sampling rule.
5. Check by totals: total points `30×70+10×90=2100+900=3000`; `3000/40=75`.
6. The repair in words: weight each group mean by the group's share of what is being averaged over.

### Problem 4 (explain aloud)

Explain to a colleague, in under a minute and without writing, why `E[X+Y]=E[X]+E[Y]` holds for dependent variables while `E[XY]=E[X]E[Y]` can fail.

**Model answer.** "Both variables are functions on the same finite list of outcomes. To get the mean of X plus Y, I go down the list: at each outcome I take X's value plus Y's value, times that outcome's probability. I can split each of those terms into an X part and a Y part, and then collect all the X parts and all the Y parts. That's the mean of X plus the mean of Y. I never needed to know how X and Y relate; I only did arithmetic at one outcome at a time. For the product, the term at each outcome is X's value times Y's value times the probability. There's nothing to split: the two values are multiplied together inside every term. Independence supplies one way to separate the sum: each joint probability factors into an X probability and a Y probability. A dependent pair can also satisfy the expectation identity, as Case 4 shows, but its joint model needs a separate check. The smallest counterexample is Y equal to X, with X plus or minus one, half each: both means are zero, but X times X is always one, so the mean of the product is one, not zero."

### Problem 5 (coding)

Two fair dice are rolled independently. Let `D` be the first die, `S` the sum and `H` the larger of the two numbers. Write a function that takes a list of outcomes with weights, a function giving the variable of interest and a function giving the conditioning variable, and returns the conditional expectation as a dictionary. Use it to find `E[S|D=d]` and `E[H|D=d]` for `d=1,…,6`, and check the tower rule for both.

**Solution.** Plan: group the outcomes by the conditioning value; in each group keep two running totals, the probability and the sum of value times probability; divide. Independence gives each pair probability `(1/6)(1/6)=1/36`. Given `D=d`, each second-die value has conditional probability `(1/36)/(1/6)=1/6`. Fairness alone would not justify either step: if the second die always equalled the first, both would be fair, but `E[S|D=d]=2d` and `E[H|D=d]=d`.

<!-- run:054-21 -->
```python
from fractions import Fraction as F

outcomes = [((first, second), F(1, 36)) for first in range(1, 7) for second in range(1, 7)]

def conditional_expectation(outcomes, value, given):
    mass, partial = {}, {}
    for outcome, p in outcomes:
        key = given(outcome)
        mass[key] = mass.get(key, F(0)) + p
        partial[key] = partial.get(key, F(0)) + value(outcome) * p
    return {key: partial[key] / mass[key] for key in sorted(mass)}, mass

first_die = lambda o: o[0]
for name, value in (("S = sum", lambda o: o[0] + o[1]), ("H = larger", lambda o: max(o))):
    m, mass = conditional_expectation(outcomes, value, first_die)
    tower = sum(m[d] * mass[d] for d in m)
    direct = sum(value(o) * p for o, p in outcomes)
    print(f"{name}: E[. | D = d] for d = 1..6: {[str(m[d]) for d in m]}")
    print(f"   tower rule: {tower}   direct: {direct}   equal: {tower == direct}")
```
<!-- out:054-21 -->
```text
S = sum: E[. | D = d] for d = 1..6: ['9/2', '11/2', '13/2', '15/2', '17/2', '19/2']
   tower rule: 7   direct: 7   equal: True
H = larger: E[. | D = d] for d = 1..6: ['7/2', '11/3', '4', '9/2', '31/6', '6']
   tower rule: 161/36   direct: 161/36   equal: True
```

Reading the output. `E[S|D=d]=d+7/2`: given the first die, the sum is that number plus the second die, whose mean is `7/2`; the conditional mean rises by one for each step of `d`. `E[H|D=d]` rises more slowly at first: given `D=1` the larger number is the second die (mean `7/2`), and given `D=6` it is 6. Work one intermediate maximum by hand. Given `D=2`, the second die is 1, 2, 3, 4, 5 or 6, each with probability `1/6`.

1. Take the larger number in each pair: `max(2,1)=2`, `max(2,2)=2`, `max(2,3)=3`, `max(2,4)=4`, `max(2,5)=5`, `max(2,6)=6`.
2. Weight each by `1/6`: `E[H|D=2]=(2+2+3+4+5+6)/6`.
3. Add the numerator: `2+2=4`, `4+3=7`, `7+4=11`, `11+5=16`, `16+6=22`.
4. Divide and reduce: `22/6=11/3`, which matches the second entry printed for `H`.

The other intermediate rows use the same six-outcome calculation: `E[H|D=3]=(3+3+3+4+5+6)/6=24/6=4`; `E[H|D=4]=(4+4+4+4+5+6)/6=27/6=9/2`; `E[H|D=5]=(5+5+5+5+5+6)/6=31/6`. In both cases the conditional expectation is a function of `d`, and its `P(D=d)`-weighted mean equals the direct expectation (`7` and `161/36`). `mass.get(key, F(0)) + p` and `partial.get(key, F(0)) + value(outcome) * p` are the accumulate-by-key pattern of lesson 053.

### Problem 6 (connects to machine learning)

Use the two-context next-token world of this lesson: contexts "the" (probability `2/3`) and "cat" (probability `1/3`); true next-token laws `1/2, 1/4, 1/4` on "cat", "mat", "rat" and `1/2, 1/2` on "sat", "ate". Model 1 predicts `0.6, 0.3, 0.1` and `0.8, 0.2`. Model 2 predicts `0.5, 0.25, 0.25` (exactly right after "the") and `0.95, 0.05` (overconfident after "cat"). Which model has the lower expected loss overall? Which is better in each context?

**Solution.**

1. Model 1, from the lesson: `E[loss|the]=1.1321`, `E[loss|cat]=0.9163`, overall `(2/3)(1.132052)+(1/3)(0.916291)≈0.754702+0.305430=1.060132≈1.0601` (six-digit inputs, as in Idea 4 of the tower part; the four-digit inputs would give `1.0602`).
2. Model 2 after "the": its table equals the true one, so its conditional loss is the floor for that context: `0.5×(−ln 0.5)+0.25×(−ln 0.25)+0.25×(−ln 0.25)≈0.346574+0.346574+0.346574=1.039722≈1.0397` (six digits kept in each term; with four-digit terms, `0.3466×3=1.0398`, which is off in the last place). Exactly, each term is `(1/2)ln 2`, so the total is `(3/2)ln 2`.
3. Model 2 after "cat": `0.5×(−ln 0.95)+0.5×(−ln 0.05)≈0.5×0.051293+0.5×2.995732≈0.025647+1.497866=1.523513≈1.5235` (six digits kept at each step).
4. Model 2 overall, by the tower rule: `(2/3)(1.039721)+(1/3)(1.523513)≈0.693147+0.507838=1.200985≈1.2010` (six digits kept; the four-digit terms `0.6931+0.5078` add to `1.2009`).
5. Model 1 is better overall (`1.0601<1.2010`). Model 2 is better after "the" (`1.0397<1.1321`) and much worse after "cat" (`1.5235>0.9163`).
6. Why the overall order follows the worse context although "cat" has only a third of the weight: the gap after "cat" is `1.523513−0.916291=0.607222≈0.6072` and the gap after "the" is `1.132052−1.039721=0.092331≈0.0923` (subtracting the rounded four-digit values would give `0.0924`); weighted, `0.607222/3≈0.2024` against `0.092331×2/3≈0.0616`.

<!-- run:054-22 -->
```python
import math

context_prob = {"the": 2 / 3, "cat": 1 / 3}
true_next = {"the": {"cat": 0.5, "mat": 0.25, "rat": 0.25}, "cat": {"sat": 0.5, "ate": 0.5}}
models = {
    "model 1": {"the": {"cat": 0.6, "mat": 0.3, "rat": 0.1}, "cat": {"sat": 0.8, "ate": 0.2}},
    "model 2": {"the": {"cat": 0.5, "mat": 0.25, "rat": 0.25}, "cat": {"sat": 0.95, "ate": 0.05}},
    "true table": true_next,
}
for name, model in models.items():
    per = {c: sum(p * -math.log(model[c][t]) for t, p in law.items()) for c, law in true_next.items()}
    overall = sum(context_prob[c] * per[c] for c in per)
    print(f"{name:>10}: given the {per['the']:.4f}   given cat {per['cat']:.4f}   overall {overall:.4f}")
```
<!-- out:054-22 -->
```text
   model 1: given the 1.1321   given cat 0.9163   overall 1.0601
   model 2: given the 1.0397   given cat 1.5235   overall 1.2010
true table: given the 1.0397   given cat 0.6931   overall 0.9242
```

The third row is the floor: no model has a lower expected loss than the true table in any context. A single overall number hides that model 2 is exactly right in the more frequent context. Reporting the conditional expectations beside the overall one is what shows where each model loses.

### Problem 7 (hard: a count with strong dependence)

For a positive integer `n`, put `n` letters at random into `n` addressed envelopes, one letter per envelope, every arrangement equally likely. Let `C` be the number of letters in their correct envelope. Find `E[C]`. Are the events "letter `i` is correct" independent?

**Solution.**

1. Let `A_i` be the event "letter `i` is in envelope `i`". Then `C=1_(A_1)+…+1_(A_n)` pointwise.
2. `P(A_i)=1/n`: letter `i` is equally likely to be in each of the `n` envelopes. (Symmetry of a uniformly random arrangement.)
3. `E[C]=Σ_i P(A_i)=n×(1/n)=1`. (Linearity and `E[1_A]=P(A)`.) The answer is 1 for every `n`.
4. For every `n≥2`, choose distinct letters `i,j`. Given `A_i`, letter `j` is equally likely to occupy any of the remaining `n−1` envelopes, so `P(A_j|A_i)=1/(n−1)`. The multiplication rule gives `P(A_i∩A_j)=(1/n)(1/(n−1))`. The product of the marginal probabilities is `1/n²`. Their difference is `1/[n(n−1)]−1/n²=1/[n²(n−1)]>0`, so the events are dependent. For `n=2` these probabilities are `1/2` and `1/4`. For `n=1`, `A_1` is certain and there is no pair to test; the one-event family is independent.
5. The dependence shows in the law: `C=n−1` is impossible (if `n−1` letters are correct, the last one is too). Linearity gave the mean without the law.

The check below lists all arrangements for `n` up to 6 with `itertools.permutations`, which yields every ordering of a list.

<!-- run:054-23 -->
```python
from fractions import Fraction as F
from itertools import permutations

for n in range(1, 7):
    law = {}
    total = 0
    for arrangement in permutations(range(n)):
        correct = sum(1 for position, letter in enumerate(arrangement) if position == letter)
        law[correct] = law.get(correct, 0) + 1
        total += 1
    mean = F(sum(c * count for c, count in law.items()), total)
    print(f"n = {n}: {total:>3} arrangements, E[C] = {mean}, counts by number correct: {dict(sorted(law.items()))}")
```
<!-- out:054-23 -->
```text
n = 1:   1 arrangements, E[C] = 1, counts by number correct: {1: 1}
n = 2:   2 arrangements, E[C] = 1, counts by number correct: {0: 1, 2: 1}
n = 3:   6 arrangements, E[C] = 1, counts by number correct: {0: 2, 1: 3, 3: 1}
n = 4:  24 arrangements, E[C] = 1, counts by number correct: {0: 9, 1: 8, 2: 6, 4: 1}
n = 5: 120 arrangements, E[C] = 1, counts by number correct: {0: 44, 1: 45, 2: 20, 3: 10, 5: 1}
n = 6: 720 arrangements, E[C] = 1, counts by number correct: {0: 265, 1: 264, 2: 135, 3: 40, 4: 15, 6: 1}
```

For every `n` the mean is 1, and the key `n−1` is missing from every law (for `n=1` the only key is 1).

### Problem 8 (hard: a capped variable with a finite mean)

With `P(N=n)=2^(−n)` for `n≥1` and a fixed whole number `k≥1`, let `X_k=min(2^N, 2^k)`: the variable `2^N` capped at `2^k`. Find `E[X_k]`. What happens as `k` grows?

**Solution.**

1. For `n≤k`: `2^n≤2^k`, so `X_k=2^n`, and the term is `2^n×2^(−n)=1`. There are `k` such terms: total `k`.
2. For `n>k`: `X_k=2^k`. These outcomes have total probability `P(N>k)=2^(−(k+1))+2^(−(k+2))+…=2^(−k)`. (Geometric series with first term `2^(−(k+1))` and ratio `1/2`.)
3. Their contribution: `2^k×2^(−k)=1`.
4. `E[X_k]=k+1`. (Add the two groups; the terms are nonnegative, so grouping is allowed.)
5. Check with `k=1`: `X_1=2` always, so `E[X_1]=2=1+1`. Check with `k=2`: `X_2` is 2 with probability `1/2` and 4 with probability `1/2`: `1+2=3=2+1`.
6. As `k` grows, `E[X_k]=k+1` grows without bound, which agrees with `E[2^N]=+∞`. Each cap gives a finite mean; the mean depends on the cap, and doubling the cap adds only 1. A reported "mean of a capped quantity" must state the cap.

## Notebook

The companion notebook is [pq054_expectation_and_conditional_expectation.ipynb](../../../notebooks/prereq_steps/pq054_expectation_and_conditional_expectation.ipynb). It follows this lesson in order. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the four weights and values, the function `g`, the cells of the joint table, the partition, the model's next-token table, the batch sizes and the number of draws. The notebook draws this lesson's figures live from your numbers, adds a plot you can change (the spread of a minibatch mean against the batch size), and ends with five "Try it" exercises with worked answers that run. Its source of truth is the paired file `notebooks/prereq_steps/pq054_expectation_and_conditional_expectation.py`.

## Sources

Every URL below was opened on 2026-12-08, and the cited statement was read on the page.

**Primary sources**

1. Hossein Pishro-Nik, *Introduction to Probability, Statistics, and Random Processes* (online edition), section 3.2.2 "Expectation", <https://www.probabilitycourse.com/chapter3/3_2_2_expectation.php>, accessed 2026-12-08. Defines `EX = Σ x_k P(X=x_k)` and states `E[aX+b]=aEX+b` and `E[X_1+…+X_n]=EX_1+…+EX_n` "for any set of random variables". Used in the sections on the weighted value and on linearity.
2. The same book, section 3.2.3 "Functions of Random Variables", <https://www.probabilitycourse.com/chapter3/3_2_3_functions_random_var.php>, accessed 2026-12-08. Gives `E[g(X)]=Σ g(x_k)P_X(x_k)` (the "law of the unconscious statistician"). Used in "Group outcomes before or after applying a function".
3. The same book, section 5.1.5 "Conditional Expectation", <https://www.probabilitycourse.com/chapter5/5_1_5_conditional_expectation.php>, accessed 2026-12-08. Defines `E[X|Y=y]=Σ x_i P_{X|Y}(x_i|y)`, states that "E[X|Y] is also a random variable", gives the "Law of Iterated Expectations: E[X]=E[E[X|Y]]", and for independent variables `E[g(X)h(Y)]=E[g(X)]E[h(Y)]`. Used in the sections on conditional means, the tower identity and products.
4. Wikipedia, "Expected value", <https://en.wikipedia.org/wiki/Expected_value>, accessed 2026-12-08. Defines the general expectation through the positive and negative parts, with the cases finite, `+∞`, `−∞` and undefined; gives the example `x_i = 2^i`, `p_i = 2^−i` with expected value `+∞`; states `|E[X]| ≤ E|X|`; states that for dependent variables the product rule generally fails "although in special cases of dependency the equality may hold". Used in "Countable sums need an integrability rule" and in the four-case comparison of products.
5. Wikipedia, "Law of total expectation", <https://en.wikipedia.org/wiki/Law_of_total_expectation>, accessed 2026-12-08. States `E(X) = E(E(X|Y))`, the partition form `E(X) = Σ_i E(X|A_i) Pr(A_i)`, and the names "law of iterated expectations", "Adam's law" and "the tower rule". Used for the names in "Prove averaging and weighting identities".
6. Python Software Foundation, "Built-in Functions", Python 3.13 documentation, <https://docs.python.org/3.13/library/functions.html>, accessed 2026-12-08. `zip`: "Iterate over several iterables in parallel, producing tuples with an item from each one"; `sum`: "Sums start and the items of an iterable from left to right and returns the total". Used in every snippet that pairs weights with values.
7. Python Software Foundation, "`random` — Generate pseudo-random numbers", Python 3.13 documentation, <https://docs.python.org/3.13/library/random.html>, accessed 2026-12-08. `sample` is "Used for random sampling without replacement"; `choices` returns elements "chosen from the population with replacement"; a reused seed reproduces the sequence. Used in snippets 054-09, 054-19 and 054-20.
8. Python Software Foundation, "`math`" and "`itertools`", Python 3.13 documentation, <https://docs.python.org/3.13/library/math.html> and <https://docs.python.org/3.13/library/itertools.html>, accessed 2026-12-08. `math.log` with one argument is the natural logarithm; `math.sqrt` returns the square root. `itertools.permutations` is used in snippet 054-23 (see "Unverified" for its documentation).
9. NumPy Developers, "`numpy.dot`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.dot.html>, accessed 2026-12-08. "If both a and b are 1-D arrays, it is inner product of vectors". Used in snippets 054-02 and 054-06.
10. NumPy Developers, "`numpy.std`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.std.html>, accessed 2026-12-08. "Compute the standard deviation along the specified axis"; the divisor is `N - ddof` and "By default ddof is zero". The lesson's snippets compute the standard deviation by hand with the divisor `N`, which matches this default; the notebook uses `numpy.std`.

**Secondary sources to expand with**

- Hossein Pishro-Nik, *Introduction to Probability, Statistics, and Random Processes*, sections 3.2 and 5.1, <https://www.probabilitycourse.com/>: the same identities with many solved problems, including conditional expectation on joint tables.
- Wikipedia, "Law of total expectation" (link above): a short proof in the finite and countable cases and a worked example with two factories.
- Wikipedia, "Expected value" (link above): the history of the idea, the table of standard properties, and the general definition this lesson's finite and countable cases belong to.
- This repository, [tutorial Chapter 16](../../../tutorial/16_probability_and_information_theory.md): entropy, cross-entropy and perplexity as expectations of logarithms, measured on real text.

**Unverified**

- The documentation page for `itertools.permutations` was opened (the `itertools` page above) for `itertools.product` only; the behaviour of `permutations` used in snippet 054-23 ("every ordering of a list") is confirmed by the run itself (it yields 1, 2, 6, 24, 120, 720 arrangements for `n` from 1 to 6), not by a quoted sentence.
- The claim in "Why a researcher cares" under the last section that loss values and gradient norms in real training "can have rare, very large values" rests on the main tutorial's Chapter 18, section 18.6 (opened; it reports a gradient-norm distribution with a body around 1 and a tail), not on an external source.

[Previous lesson](053_random_variables_joint_and_marginal_laws.md) · [Next lesson](055_variance_covariance_and_correlation.md) · [Course map](../../COURSE_MAP.md)
