# 040 Product, quotient, and chain rules

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each formula, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it.

## Prerequisites

Complete [lesson 039](039_derivatives_as_local_linear_maps.md), including the derivative as a limit, differentiability implying continuity, and the local linear remainder. You need polynomial algebra, function composition, limits, and domain restrictions. Python examples use the foundations from lessons 031–036. No differentiation rule in this lesson should be treated as an unexplained symbol-moving recipe.

## Learning goals

Derive the sum, product, reciprocal, quotient, and chain rules from limits. Apply them to complete expressions while retaining their domains. Explain why the chain rule still holds when the inner increment vanishes. Distinguish an identity between derivative functions from a numerical check at a selected point.

## Rules describe derivatives under hypotheses

Suppose f and g are real functions differentiable at an interior point c of their domains, and that the expressions under discussion are defined on a neighborhood of c. Their derivatives are limits of difference quotients. A rule must therefore establish both that the relevant limit exists and what it equals.

For constants A and B, distribute the difference quotient:

```text
[(Af+Bg)(c+h)−(Af+Bg)(c)]/h
= A[f(c+h)−f(c)]/h + B[g(c+h)−g(c)]/h.
```

The limit laws give `(Af+Bg)′(c)=Af′(c)+Bg′(c)`. A constant function has derivative zero because its numerator is zero. This proves the **sum rule** and **constant multiple rule**. The coefficients must be constant with respect to the differentiation variable; a factor named A is not automatically constant merely because its letter is capitalized.

For example, differentiating `4x²−3x+7` gives `8x−3`, using the already derived derivative of x² and the derivative one of x. The seven contributes no change. These rules also apply to a finite sum with many terms, by repeated application; an infinite sum requires additional justification and cannot be handled by this argument alone.

### Step by step: what a rule is, and the rule for sums and constant multiples

This part says what kind of statement a differentiation rule is, then proves the first rule one line at a time, with numbers first and symbols second.

Three reminders from [lesson 039](039_derivatives_as_local_linear_maps.md). The **difference quotient** of `f` at the base point `c` with the nonzero increment `h` is `[f(c+h) − f(c)]/h`. The **derivative** `f′(c)` is the limit of that quotient as `h → 0`, when the limit exists and is finite. An **interior point** of a domain is a point with some room on both sides: a small enough interval around it lies inside the domain.

#### Idea 1: a rule is a theorem with hypotheses and two conclusions

**Say it aloud.** Read `(Af+Bg)′(c) = Af′(c)+Bg′(c)` symbol by symbol as "the derivative of A f plus B g, at c, equals A times f prime of c, plus B times g prime of c". By meaning: "to differentiate a weighted sum of two functions, take the same weighted sum of their derivatives". The function `Af+Bg` is the one that sends `x` to `A·f(x) + B·g(x)`. Do not say "the derivative distributes" without naming over what: it passes through sums and constant multiples, and it does not pass through products or quotients in that way.

**How to think about it.**

1. *What kind of statement is a differentiation rule?* A theorem: "if these hypotheses hold, then this limit exists, and it equals this expression". There are two conclusions, existence and value. A rule that only gave a formula would be useless at a point where the limit does not exist.
2. *What are the hypotheses here?* `f` and `g` are both differentiable at the same point `c`; `c` is an interior point of both domains; `A` and `B` are constants.
3. *What does "constant" mean?* A number that does not change when the differentiation variable `x` changes. The letter used does not decide this. `A = 4` is constant. `A = x` is not.
4. *What is the smallest example?* `f(x) = x²`, `g(x) = x`, `A = 4`, `B = −3`: the function `4x² − 3x`.
5. *What would break it?* A point where `f` or `g` has no derivative; a coefficient that depends on `x`; a sum with infinitely many terms.
6. *What is it not saying?* It is not a statement about symbols on a page. It is a statement about limits of difference quotients, and its proof is a calculation with those quotients.

**By hand, every step.** First with numbers. Take `f(x) = x²`, `g(x) = x`, `A = 4`, `B = −3`, `c = 2`, `h = 1/2`. The combined function is `k(x) = 4x² − 3x`.

1. `k(c + h) = k(5/2) = 4·(25/4) − 3·(5/2) = 25 − 15/2 = 50/2 − 15/2 = 35/2`.
2. `k(c) = k(2) = 4·4 − 3·2 = 16 − 6 = 10 = 20/2`.
3. Change: `35/2 − 20/2 = 15/2`.
4. Quotient of `k`: `(15/2) ÷ (1/2) = 15`.
5. Now the pieces. Quotient of `f`: `[(5/2)² − 2²]/(1/2) = [25/4 − 16/4]·2 = (9/4)·2 = 9/2`.
6. Quotient of `g`: `[5/2 − 2]/(1/2) = (1/2)·2 = 1`.
7. Weighted sum of the two quotients: `4·(9/2) + (−3)·1 = 18 − 3 = 15`.
8. Steps 4 and 7 agree: 15 and 15. The quotient of the combination is the combination of the quotients, at this finite `h`, exactly.

Now with symbols. What is to be shown: `(Af + Bg)′(c)` exists and equals `Af′(c) + Bg′(c)`. What may be assumed: the quotients of `f` and `g` at `c` have the limits `f′(c)` and `g′(c)`.

1. Write the numerator of the quotient of `Af + Bg`: `[Af(c+h) + Bg(c+h)] − [Af(c) + Bg(c)]`. (Definition of the function `Af + Bg`, used at `c + h` and at `c`.)
2. Remove the brackets: `Af(c+h) + Bg(c+h) − Af(c) − Bg(c)`. (Subtracting a bracket changes the sign of each term in it.)
3. Reorder the terms: `Af(c+h) − Af(c) + Bg(c+h) − Bg(c)`. (Addition is commutative.)
4. Factor `A` from the first two terms and `B` from the last two: `A[f(c+h) − f(c)] + B[g(c+h) − g(c)]`. (Distributive law, read from right to left.)
5. Divide by `h ≠ 0`, term by term: `A·[f(c+h) − f(c)]/h + B·[g(c+h) − g(c)]/h`. (A sum divided by `h` is the sum of the parts divided by `h`.)
6. This is an identity for every allowed nonzero `h`: quotient of the combination equals `A` times the quotient of `f` plus `B` times the quotient of `g`. No limit has been taken yet.
7. Take the limit as `h → 0`. The quotient of `f` has limit `f′(c)` and the quotient of `g` has limit `g′(c)`. (The hypotheses, used here.) A constant times a function with a limit has the constant times that limit, and a sum of functions with limits has the sum of the limits. (Limit laws, lesson 038.) These laws also give existence: the limit of the right side exists.
8. So the quotient of `Af + Bg` has the limit `Af′(c) + Bg′(c)`. Both conclusions hold: the derivative exists, and it has this value.

Where "constant" was used: in step 4, `A` was factored out of `Af(c+h) − Af(c)`. If the coefficient changed with the input, the two terms would carry different coefficients, `A(c+h)f(c+h) − A(c)f(c)`, and nothing could be factored. That case is a product of two functions and belongs to the next section.

Special cases. With `A = 1`, `B = 1`: `(f + g)′ = f′ + g′`, the **sum rule**. With `B = 0`: `(Af)′ = Af′`, the **constant multiple rule**. With `A = 1`, `B = −1`: `(f − g)′ = f′ − g′`.

Now the lesson's example, `4x² − 3x + 7`, at a general point `x`, one rule per step.

1. `x²` has derivative `2x`. (Lesson 039, by expanding `(x+h)²`.)
2. `4x²` has derivative `4·2x = 8x`. (Constant multiple rule.)
3. `x` has derivative 1. (Lesson 039: every quotient of the identity is 1.)
4. `−3x` has derivative `−3·1 = −3`. (Constant multiple rule.)
5. `7` has derivative 0. (Lesson 039: every quotient of a constant function is `0/h = 0`.)
6. The sum of three functions is `(4x² + (−3x)) + 7`: apply the sum rule to the inner pair, then to the result and 7. The derivative is `8x − 3 + 0 = 8x − 3`.

Check by a different route: at `x = 2` the formula gives `8·2 − 3 = 13`. The quotient of `4x² − 3x` at 2 was 15 for `h = 1/2`. From lesson 039 the quotient of `x²` at 2 is `4 + h`, so the quotient of `4x² − 3x` is `4(4 + h) − 3 = 13 + 4h`, which is 15 at `h = 1/2` and tends to 13. The check agrees.

Why "finite sum" matters. A sum of 100 functions is handled by applying the two-function rule 99 times. A sum of infinitely many functions is a limit of finite sums, and the derivative is another limit; exchanging two limits needs a separate theorem. This proof does not supply it.

**In Python, line by line.** Plain Python with exact fractions.

<!-- run:040-01 -->
```python
from fractions import Fraction

def f(x):
    return x * x

def g(x):
    return x

A, B = 4, -3

def combination(x):
    return A * f(x) + B * g(x)

def quotient(function, c, h):
    return (function(c + h) - function(c)) / h

c = Fraction(2)
print("      h     Q of f  Q of g  A*Qf + B*Qg  Q of (Af+Bg)")
for h in [Fraction(1, 2), Fraction(1, 10), Fraction(1, 1000), Fraction(-1, 1000)]:
    qf = quotient(f, c, h)
    qg = quotient(g, c, h)
    print(f"{str(h):>7}  {str(qf):>9}  {str(qg):>6}  {str(A * qf + B * qg):>11}  {str(quotient(combination, c, h)):>12}")
print("A*f'(c) + B*g'(c) =", A * (2 * c) + B * 1)
```
<!-- out:040-01 -->
```text
      h     Q of f  Q of g  A*Qf + B*Qg  Q of (Af+Bg)
    1/2        9/2       1           15            15
   1/10      41/10       1         67/5          67/5
 1/1000  4001/1000       1     3251/250      3251/250
-1/1000  3999/1000       1     3249/250      3249/250
A*f'(c) + B*g'(c) = 13

```

- `def f(x)` and `def g(x)` define the two functions; `A, B = 4, -3` binds the two constants in one line.
- `def combination(x)` is the function `Af + Bg`. Say: "combination of x returns A times f of x plus B times g of x".
- `def quotient(function, c, h)` takes a function as its first argument and returns its difference quotient at `c` with increment `h`. A Python function can be passed to another function like any other value.
- The loop takes four increments, the last one negative. `qf` and `qg` hold the two separate quotients.
- The `print` shows `A * qf + B * qg` beside the quotient of the combined function. They are computed by two different routes.
- The last line prints the value the rule predicts for the limit.

Read across each row: the last two columns are equal, at every `h`, as step 6 of the proof says. Read down: `13 + 4h` goes `15, 67/5, 3251/250, 3249/250`, toward 13 from both sides.

**Picture.** Look first at the three black dots, all at `x = 2`. The top panel shows `4x²` with its tangent line of slope 16. The middle panel shows `−3x + 7`, a straight line of slope −3; a line is its own tangent. The bottom panel shows the sum `4x² − 3x + 7` with its tangent line of slope 13. Each panel states its slope in its legend, in the upper left corner. Conclude: at one input, the slope of the sum is the sum of the slopes, `16 + (−3) = 13`, and the constant 7 moved the middle graph up without changing any slope.

![Three stacked panels: 4x squared with tangent slope 16 at x equals 2, the line minus 3x plus 7 with slope minus 3, and their sum with tangent slope 13](../../figures/040_slopes_add.png)

**Common mistake.** The wrong move is to treat a factor as a constant because it "looks like a coefficient". Take `x·x²` and treat the first `x` as the constant `A`:

<!-- run:040-02 -->
```python
from fractions import Fraction

def k(x):
    return x * x ** 2

c = Fraction(2)
wrong = c * (2 * c)          # "A times the derivative of x^2", with A = x frozen
right = 3 * c ** 2           # the derivative of x^3
print("wrong value:", wrong, "  right value:", right)
for h in [Fraction(1, 10), Fraction(1, 1000)]:
    print(f"  difference quotient at h = {h}: {(k(c + h) - k(c)) / h} = {float((k(c + h) - k(c)) / h):.6f}")
```
<!-- out:040-02 -->
```text
wrong value: 8   right value: 12
  difference quotient at h = 1/10: 1261/100 = 12.610000
  difference quotient at h = 1/1000: 12006001/1000000 = 12.006001

```

The frozen-coefficient answer is 8; the quotients approach 12. How to notice the mistake: ask of every factor "does it change when x changes?". If it does, it is not a constant, and the constant multiple rule does not apply. The repair: use the product rule of the next section, or multiply out first (`x·x² = x³`).

**Why a researcher cares.** A training loss is a sum: one term per example in a batch, often divided by the number of terms. Because differentiation passes through finite sums and constant factors, the gradient of the batch loss is the same sum (or mean) of the per-example gradients. That one fact is why gradients can be accumulated: [Chapter 15, section 15.2](../../../tutorial/15_backprop_by_hand.md) states the rule "`backward` adds into `grads` with `+=`", and in [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py) line 152 reads `self.grads["W"] += X.T @ dY`: contributions are added into the stored gradient. The hypothesis "finite" matters in research too: exchanging a derivative with an infinite sum or an expectation is a separate theorem, and papers that differentiate under an expectation rely on it.

## The product rule accounts for two changing factors

The change in a product is not the product of the changes. Add and subtract `f(c+h)g(c)` to separate the two contributions:

```text
f(c+h)g(c+h)−f(c)g(c)
= f(c+h)[g(c+h)−g(c)] + g(c)[f(c+h)−f(c)].
```

Divide by h. Differentiability of f implies `f(c+h)→f(c)`, and the two difference quotients have their derivative limits. Therefore:

```text
(fg)′(c) = f(c)g′(c)+g(c)f′(c).
```

Read this as “first factor times the derivative of the second, plus second factor times the derivative of the first.” The proof explains the sum: each factor can change the product while the other supplies a multiplier. The often guessed formula `(fg)′=f′g′` fails even for f(x)=g(x)=x; it would give one instead of 2x.

The local linear model provides another view. If f changes by approximately f′(c)h and g by approximately g′(c)h, multiplication gives first-order change `[f′(c)g(c)+f(c)g′(c)]h`. The product of the two changes is proportional to h² and vanishes after division by h in the limit. That interpretation is useful, but the preceding exact decomposition supplies the proof without discarding a term informally.

Differentiate `p(x)=(x²+1)(3x−2)`:

```text
p′(x)=2x(3x−2)+3(x²+1)=9x²−4x+3.
```

Expanding first gives `p(x)=3x³−2x²+3x−2`, whose derivative will agree with the power rule derived below. Choosing a convenient representation can simplify a calculation without changing its domain or meaning.

### Step by step: the product rule, from one added and subtracted term

This part shows with numbers that changes do not multiply, splits the change of a product into two parts, takes the limit of each part, and then reads the same result from a rectangle and from a graph with two paths.

#### Idea 1: the change of a product is not the product of the changes

**Say it aloud.** Read `(fg)′(c) = f(c)g′(c)+g(c)f′(c)` symbol by symbol as "the derivative of f g at c equals f of c times g prime of c, plus g of c times f prime of c". By meaning: "each factor changes while the other one stands still as a multiplier, and the two effects add". The function `fg` sends `x` to `f(x)·g(x)`. Do not say "the derivative of a product is the product of the derivatives". That sentence is false.

**How to think about it.**

1. *What kind of object is `fg`?* A function: at each input, multiply the two outputs.
2. *What changes when the input moves?* Both factors, at the same time.
3. *What is the smallest example?* Numbers, with no functions: a factor goes from 5 to 6 and the other from 4 to 7. The product goes from 20 to 42, a change of 22. The two changes are 1 and 3, and their product is 3. So "change of the product = product of the changes" is false: 22 is not 3.
4. *Where does 22 come from?* Old first factor times the second's change, `5·3 = 15`; old second factor times the first's change, `4·1 = 4`; and the product of the changes, `1·3 = 3`. `15 + 4 + 3 = 22`.
5. *Which of the three parts survives in a derivative?* The first two are proportional to one small change each. The third is a product of two small changes, so it is of second order, like the `h²` corner in lesson 039.

**By hand, every step.** With numbers. Take `f(x) = x² + 1` and `g(x) = 3x − 2`, base point `c = 2`, increment `h = 1/2`.

1. `f(c) = f(2) = 4 + 1 = 5`. `g(c) = g(2) = 6 − 2 = 4`. Product: `20`.
2. `f(c+h) = f(5/2) = 25/4 + 4/4 = 29/4`. `g(c+h) = g(5/2) = 15/2 − 4/2 = 11/2`. Product: `(29·11)/(4·2) = 319/8`.
3. Change of the product: `319/8 − 160/8 = 159/8`. (`20 = 160/8`.)
4. The lesson's trick: add and subtract the mixed term `f(c+h)g(c) = (29/4)·4 = 29`. Adding and subtracting the same number changes nothing: `319/8 − 29 + 29 − 20`.
5. First pair: `319/8 − 29 = f(c+h)g(c+h) − f(c+h)g(c) = f(c+h)[g(c+h) − g(c)] = (29/4)·(11/2 − 4) = (29/4)·(3/2) = 87/8`.
6. Second pair: `29 − 20 = f(c+h)g(c) − f(c)g(c) = g(c)[f(c+h) − f(c)] = 4·(29/4 − 5) = 4·(9/4) = 9 = 72/8`.
7. Sum of the two parts: `87/8 + 72/8 = 159/8`. It equals step 3.
8. Divide by `h = 1/2`: the quotient is `159/4`, and its two parts are `87/4` and `18`.

Now with symbols. What is to be shown: `(fg)′(c)` exists and equals `f(c)g′(c) + g(c)f′(c)`. What may be assumed: `f` and `g` are differentiable at `c`.

1. Numerator: `f(c+h)g(c+h) − f(c)g(c)`.
2. Add and subtract `f(c+h)g(c)`: `f(c+h)g(c+h) − f(c+h)g(c) + f(c+h)g(c) − f(c)g(c)`. (The inserted pair sums to zero.)
3. Factor `f(c+h)` from the first two terms: `f(c+h)[g(c+h) − g(c)]`. (Distributive law.)
4. Factor `g(c)` from the last two terms: `g(c)[f(c+h) − f(c)]`. (Distributive law.)
5. So the numerator is `f(c+h)[g(c+h) − g(c)] + g(c)[f(c+h) − f(c)]`. This is exact for every allowed `h`.
6. Divide by `h ≠ 0`: `f(c+h)·[g(c+h) − g(c)]/h + g(c)·[f(c+h) − f(c)]/h`.
7. Limit of the second part: `g(c)` is a fixed number, and the quotient of `f` tends to `f′(c)`. (Hypothesis on `f`.) So the second part tends to `g(c)f′(c)`.
8. Limit of the first part. The quotient of `g` tends to `g′(c)`. (Hypothesis on `g`.) The factor `f(c+h)` is not fixed: it depends on `h`. It tends to `f(c)` because `f` is continuous at `c`, and `f` is continuous at `c` because it is differentiable there. (Lesson 039, "Differentiability forces continuity". This is the second use of the hypothesis on `f`.) By the product law for limits, the first part tends to `f(c)g′(c)`.
9. By the sum law, the whole quotient tends to `f(c)g′(c) + g(c)f′(c)`. The limit exists and has this value.

Check with the numbers. `f′(x) = 2x` and `g′(x) = 3`, so at `c = 2`: `f(c)g′(c) + g(c)f′(c) = 5·3 + 4·4 = 15 + 16 = 31`. The quotient at `h = 1/2` was `159/4 = 39.75`, with parts `87/4 = 21.75` (which tends to 15) and `18` (which tends to 16). The snippet below shows the approach.

Why the mixed term was `f(c+h)g(c)` and not `f(c)g(c+h)`: either choice works. The other choice gives `g(c+h)[f(c+h) − f(c)] + f(c)[g(c+h) − g(c)]`, and then the continuity of `g` is the fact that is needed. The result is the same.

#### Idea 2: the same rule from two local linear models

**How to think about it.** Lesson 039 wrote a differentiable function as value, plus derivative times increment, plus a little-o remainder. Multiply two such descriptions and sort the terms by how many factors of `h` they carry.

**By hand, every step.** Write `f(c+h) = f(c) + f′(c)h + r₁(h)` and `g(c+h) = g(c) + g′(c)h + r₂(h)`, with both remainders `o(h)`.

1. Multiply the leading parts: `[f(c) + f′(c)h]·[g(c) + g′(c)h]`.
2. Distribute: `f(c)g(c) + f(c)g′(c)h + f′(c)g(c)h + f′(c)g′(c)h²`.
3. Collect the terms with one factor of `h`: `[f(c)g′(c) + g(c)f′(c)]h`. This is the predicted first-order change.
4. The term `f′(c)g′(c)h²` has two factors of `h`. Divided by `h` it is `f′(c)g′(c)h`, which tends to 0.
5. Include every remainder term. Distributing all three terms in each factor gives the exact expansion:

   ```text
   f(c+h)g(c+h)
   = f(c)g(c) + f(c)g′(c)h + f′(c)g(c)h + f′(c)g′(c)h²
     + f(c)r₂(h) + g(c)r₁(h)
     + f′(c)h r₂(h) + g′(c)h r₁(h) + r₁(h)r₂(h).
   ```

6. For each remainder, `rᵢ(h)/h → 0` by the definition of `o(h)`. For `h ≠ 0`, write `rᵢ(h) = h·[rᵢ(h)/h]`. Both factors tend to 0, so `rᵢ(h) → 0` by the product law for limits. Here `i` is 1 or 2.
7. Divide each remainder term by `h`. The first two give `f(c)[r₂(h)/h] → 0` and `g(c)[r₁(h)/h] → 0`, since the values at `c` are fixed. The next two give `f′(c)r₂(h) → 0` and `g′(c)r₁(h) → 0`, using step 6. The last gives `[r₁(h)/h]r₂(h) → 0·0 = 0`. Thus every term beyond the constant and first-order terms has quotient by `h` tending to 0.

So the coefficient of `h` in the product is `f(c)g′(c) + g(c)f′(c)`, and by the uniqueness of that coefficient (lesson 039) it is the derivative. The lesson calls this view "useful" and the add-and-subtract argument "the proof"; with steps 5–7 written out, this second route is also a proof. The guessed rule `f′g′` is the coefficient of `h²` in step 2: a real term, in the wrong place.

**Picture.** Look first at the large blue rectangle. Its width is `f(c) = 5` and its height is `g(c) = 4`, so its area is the old product, 20. When the input moves by `h`, the width grows by `Δf` and the height grows by `Δg`. The Greek capital letter Δ, read "delta", means "change in": `Δf = f(c+h) − f(c)` and `Δg = g(c+h) − g(c)`, the `change_f` and `change_g` of snippet 040-03. The picture uses `h = 1/2`, so `Δf = 9/4` and `Δg = 3/2`. Three pieces are added. The orange hatched strip on top has area `f(c)·Δg`. The green dotted strip on the right has area `g(c)·Δf`. The small red corner has area `Δf·Δg`. Conclude: the change of a product is two strips plus a corner. Each strip is one factor's change times the other factor's old value. When `h` is halved, each strip roughly halves and the corner is roughly quartered, so in the limit the corner's share vanishes and the two strips are the product rule.

![A rectangle of width f and height g with two added strips, f times the change in g and g times the change in f, and a small corner of area change in f times change in g](../../figures/040_product_rectangle.png)

#### Idea 3: the worked example, two ways

**By hand, every step.** `p(x) = (x² + 1)(3x − 2)`.

Route A, product rule.

1. Name the factors: `f(x) = x² + 1`, `g(x) = 3x − 2`.
2. `f′(x) = 2x + 0 = 2x`. (Sum rule; power result for `x²`; constant.)
3. `g′(x) = 3·1 − 0 = 3`. (Constant multiple; identity; constant.)
4. Product rule: `p′(x) = f′(x)g(x) + g′(x)f(x) = 2x(3x − 2) + 3(x² + 1)`.
5. Distribute the first term: `2x·3x − 2x·2 = 6x² − 4x`.
6. Distribute the second term: `3x² + 3`.
7. Add: `6x² − 4x + 3x² + 3 = 9x² − 4x + 3`.

Route B, expand first.

1. `(x² + 1)(3x − 2) = x²·3x + x²·(−2) + 1·3x + 1·(−2)`. (Distribute each term of the first bracket over the second.)
2. `= 3x³ − 2x² + 3x − 2`.
3. Differentiate term by term with the power rule `(xⁿ)′ = n·xⁿ⁻¹` (lesson 039 proved it from an identity; the next section proves it again from the product rule): `3·3x² − 2·2x + 3·1 − 0 = 9x² − 4x + 3`.

The two routes agree. At `x = 2`: `9·4 − 4·2 + 3 = 36 − 8 + 3 = 31`, the value found above.

**In Python, line by line.**

<!-- run:040-03 -->
```python
from fractions import Fraction

def f(x):
    return x * x + 1

def g(x):
    return 3 * x - 2

c = Fraction(2)
print("       h | f(c+h)*Qg     g(c)*Qf   their sum | Q of fg   | (change f)*(change g)/h")
for h in [Fraction(1, 2), Fraction(1, 10), Fraction(1, 100), Fraction(-1, 100)]:
    change_f = f(c + h) - f(c)
    change_g = g(c + h) - g(c)
    part_one = f(c + h) * change_g / h
    part_two = g(c) * change_f / h
    whole = (f(c + h) * g(c + h) - f(c) * g(c)) / h
    corner = change_f * change_g / h
    print(f"{str(h):>8} | {float(part_one):>10.4f}  {float(part_two):>10.4f}  {float(part_one + part_two):>10.4f} |"
          f" {float(whole):>9.4f} | {float(corner):>9.4f}   exact match: {part_one + part_two == whole}")
print("f(c)g'(c) =", f(c) * 3, "  g(c)f'(c) =", g(c) * 2 * c, "  sum =", f(c) * 3 + g(c) * 2 * c)
print("wrong rule f'(c)g'(c) =", 2 * c * 3)
```
<!-- out:040-03 -->
```text
       h | f(c+h)*Qg     g(c)*Qf   their sum | Q of fg   | (change f)*(change g)/h
     1/2 |    21.7500     18.0000     39.7500 |   39.7500 |    6.7500   exact match: True
    1/10 |    16.2300     16.4000     32.6300 |   32.6300 |    1.2300   exact match: True
   1/100 |    15.1203     16.0400     31.1603 |   31.1603 |    0.1203   exact match: True
  -1/100 |    14.8803     15.9600     30.8403 |   30.8403 |   -0.1197   exact match: True
f(c)g'(c) = 15   g(c)f'(c) = 16   sum = 31
wrong rule f'(c)g'(c) = 12

```

- `change_f` and `change_g` hold the two changes `f(c+h) − f(c)` and `g(c+h) − g(c)`.
- `part_one` is `f(c+h)` times the quotient of `g`; `part_two` is `g(c)` times the quotient of `f`. These are the two parts of step 6 of the proof.
- `whole` is the difference quotient of the product, computed directly.
- `corner` is the product of the two changes divided by `h`: the piece that the wrong rule is about.
- The comparison `part_one + part_two == whole` is done on exact fractions before any conversion to float, so `True` means exact equality. The floats are only for display.
- The last two lines print the two limits, their sum, and what the guessed rule `f′g′` would give.

Read the output. In every row the two parts add up exactly to the quotient of the product. The first part goes `21.75, 16.23, 15.1203` toward 15; the second goes `18, 16.4, 16.04` toward 16; the whole goes toward 31. The corner column goes `6.75, 1.23, 0.1203`: it shrinks roughly in proportion to `h`, toward 0. Exactly, it is `(4h + h²)(3h)/h = 12h + 3h²`, so corner divided by `h` is `13.5, 12.3, 12.03` in the three rows: not constant, but approaching 12 as the `3h²` part fades. The guessed rule gives 12, which is far from 31.

**Picture.** Look first at the node `x` on the left. Two arrows leave it: one to `f` and one to `g`. Both `f` and `g` then feed the node `p = f·g`. So there are two paths from `x` to `p`. Each arrow carries a **local derivative**: the derivative of the node at its head with respect to the node at its tail, with everything else held fixed. On the arrow from `x` to `f` it is `f′ = 4`; from `x` to `g` it is `g′ = 3`. The figure writes these two with the other notation of lesson 039, `df/dx` ("d f d x", the derivative of `f` with respect to `x`): its label `df/dx = 2x = 4` is `f′(2) = 4`, and `dg/dx = 3` is `g′(2) = 3`. On the arrow from `f` to `p` it is `g = 4`, because `p = f·g` changes by `g` per unit of `f` when `g` is held still; on the arrow from `g` to `p` it is `f = 5`. Multiply along each path: `4·4 = 16` through `f`, and `3·5 = 15` through `g`. Add the two paths: `31`. Conclude: the product rule is "multiply along each path, add over paths". The same picture, with more nodes, is how the last sections of this lesson handle long compositions.

![A graph with node x feeding nodes f and g, which both feed the product node p; each arrow is labelled with its local derivative, and the two path products 16 and 15 add to 31](../../figures/040_product_two_paths.png)

**Common mistake.** The wrong move is "differentiate each factor and multiply": `(fg)′ = f′g′`. The smallest counterexample is `f(x) = g(x) = x`:

<!-- run:040-04 -->
```python
from fractions import Fraction

def product(x):
    return x * x

for c in [Fraction(1), Fraction(3)]:
    guessed = 1 * 1                      # f'(c) * g'(c) with f(x) = g(x) = x
    rule = c * 1 + c * 1                 # f(c)g'(c) + g(c)f'(c)
    h = Fraction(1, 1000)
    quotient = (product(c + h) - product(c)) / h
    print(f"c = {c}: guessed rule {guessed}, product rule {rule}, quotient at h = 1/1000: {quotient}")
```
<!-- out:040-04 -->
```text
c = 1: guessed rule 1, product rule 2, quotient at h = 1/1000: 2001/1000
c = 3: guessed rule 1, product rule 6, quotient at h = 1/1000: 6001/1000

```

The guessed rule gives 1 at every point. The product rule gives `2c`: 2 at 1 and 6 at 3, and the quotients `2001/1000` and `6001/1000` are beside those. How to notice the mistake: test any proposed rule on `x·x`, whose derivative `2x` is known from lesson 039. The repair: say the rule aloud in full, "first times the derivative of the second, plus second times the derivative of the first", and count two terms.

**Why a researcher cares.** Multiplication is everywhere in a network: a weight times an input, a query times a key, a gate times a signal. In each, both factors can depend on the parameters, and the gradient reaches each factor with the other factor as its multiplier. Here a **loss** `L` is the scalar output being differentiated. The notation `dY`, `dW` and `dX` names arrays of derivatives of `L` with respect to the entries of `Y`, `W` and `X`; these are gradients, not changes in those arrays. Each entry measures the rate when that one entry varies and the other entries of the same array stay fixed. Each gradient has the shape of its array. The matrix form of this is the pair of formulas `dW = Xᵀ dY` and `dX = dY Wᵀ` for `Y = XW`, quoted in [Chapter 15, section 15.1](../../../tutorial/15_backprop_by_hand.md) and implemented in [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), lines 152 and 155: the gradient for `W` is built from `X`, and the gradient for `X` is built from `W`. This is why the forward pass must store its inputs: the backward formula for one factor needs the value of the other. A researcher who believes `f′g′` will write a backward pass that needs no stored values, and it will be wrong.

## Integer powers follow from repeated products

For a positive integer n, induction proves `(x^n)′=n x^(n−1)`. The base n=1 follows from the difference quotient of x. If the formula holds for n, apply the product rule to `x^(n+1)=x^n x`:

```text
(x^(n+1))′ = n x^(n−1)x + x^n = (n+1)x^n.
```

For n=1, the derivative is the constant one, including at x=0; no ambiguous use of `0^0` is needed to define that constant function. The derivative of the constant one is zero. Negative integer powers will follow from the reciprocal rule on x≠0. Noninteger powers need a domain and an additional argument, supplied in the next lesson.

This induction also explains repeated derivatives of polynomials. Differentiating x³ once gives 3x², twice gives 6x, and three times gives six. The fourth derivative is zero. A prime is a derivative operation, not a multiplication mark: f″ means differentiate f twice, not square f′.

### Step by step: the power rule by induction, and repeated derivatives

This part recalls how a proof by induction works, runs the first steps by hand, writes the general step, and then differentiates a polynomial more than once.

A proof by **induction** (lesson 010) shows a statement for every positive integer `n` in two parts. The **base case** proves it for `n = 1`. The **inductive step** proves: if it holds for some `n`, then it holds for `n + 1`. Together they reach every positive integer, one step at a time.

#### Idea 1: from `xⁿ` to `xⁿ⁺¹` by one use of the product rule

**Say it aloud.** Read `(x^(n+1))′ = n x^(n−1)x + x^n = (n+1)x^n` as "the derivative of x to the power n plus one equals n times x to the power n minus one, times x, plus x to the n, which equals the quantity n plus one, times x to the n". The words "to the power" and "the quantity" mark the groups: without them, "n plus one times x to the n" is heard as `n + 1·xⁿ = n + xⁿ`, which at `n = 2`, `x = 3` is 11, not `(n + 1)xⁿ = 27`. By meaning: "split off one factor of x, apply the product rule, and the two terms combine".

**How to think about it.**

1. *What is being proved?* For every positive integer `n` and every real `x`: the derivative of `xⁿ` at `x` is `n·xⁿ⁻¹`.
2. *Was it not proved already?* Lesson 039 proved it from the identity for `uⁿ − vⁿ`. This is a second proof, by a different method. Two independent proofs of one fact are a check on both.
3. *What is assumed at the inductive step?* The formula for one particular `n`. It is called the **induction hypothesis**. It is not assumed for `n + 1`; that is what the step proves.
4. *Which earlier results are used?* The derivative of `x` is 1 (lesson 039), and the product rule (previous section).

**By hand, every step.** First the concrete steps.

1. `n = 1`: `x¹ = x`. Its quotient is `[(x + h) − x]/h = h/h = 1` for every `h ≠ 0`, so its derivative is 1. The formula says `1·x⁰ = 1`. Here `x⁰` means the constant function 1, at every `x` including 0; the derivative of `x` was computed directly, so nothing rests on a meaning of `0⁰`. Base case done.
2. `n = 2`: write `x² = x·x`. Product rule with `f = x`, `g = x`: `f′g + g′f = 1·x + 1·x = 2x`. The formula says `2·x¹ = 2x`. Agreed.
3. `n = 3`: write `x³ = x²·x`. Product rule with `f = x²`, `g = x`, using step 2 for `f′`: `2x·x + 1·x² = 2x² + x² = 3x²`. The formula says `3x²`. Agreed.
4. `n = 4`: write `x⁴ = x³·x`. Product rule with step 3: `3x²·x + 1·x³ = 3x³ + x³ = 4x³`. Agreed.

Each step used the result of the step before it. The general step does the same with a letter.

1. Induction hypothesis: for this `n`, `(xⁿ)′ = n·xⁿ⁻¹` at every real `x`.
2. Write `xⁿ⁺¹ = xⁿ·x`. (Definition of a power: one more factor.)
3. Both factors are differentiable at every `x`: `xⁿ` by the hypothesis, `x` by the base case. So the product rule applies.
4. Product rule: `(xⁿ·x)′ = (xⁿ)′·x + xⁿ·(x)′`.
5. Substitute the two known derivatives: `n·xⁿ⁻¹·x + xⁿ·1`.
6. Simplify the first term: `xⁿ⁻¹·x = xⁿ`. (Add exponents: `(n − 1) + 1 = n`.) So the first term is `n·xⁿ`.
7. Add: `n·xⁿ + xⁿ = (n + 1)·xⁿ`. (Factor out `xⁿ`.)
8. That is the formula with `n + 1` in place of `n`: `(n + 1)·x^((n+1)−1)`. The step is complete, and by induction the formula holds for every positive integer `n`.

Check by a different route: lesson 039's proof gave the same formula; and a number: for `n = 4` at `x = 2`, `4·2³ = 32`, which is the value snippet 039-12 found as the limit of four terms that each tend to 8.

#### Idea 2: differentiating again

**Say it aloud.** Read `f″` as "f double prime" and by meaning as "the derivative of the derivative of f", or "the second derivative". Read `f‴` as "f triple prime". Do not read `f″` as "f prime squared". The marks count how many times the operation was applied; they are not exponents.

**By hand, every step.** `f(x) = x³`.

1. First derivative: `f′(x) = 3x²`. (Power rule, `n = 3`.)
2. Second derivative: differentiate `3x²`. `3·(2x) = 6x`. (Constant multiple; power rule, `n = 2`.) `f″(x) = 6x`.
3. Third derivative: differentiate `6x`. `6·1 = 6`. `f‴(x) = 6`.
4. Fourth derivative: differentiate the constant 6. It is 0.
5. Every later derivative is 0.

At `x = 2`: `f′(2) = 12`, `f″(2) = 12`, `f‴(2) = 6`. For comparison, `(f′(2))² = 144`. So `f″(2) = 12` and `(f′(2))² = 144` are different numbers; the notation `f″` never means the square.

The pattern for `xⁿ`: each differentiation brings down the current exponent and lowers it by one. After `n` differentiations the result is the constant `n·(n−1)·…·2·1 = n!`, and after `n + 1` it is 0. For `x³`: `3·2·1 = 6`.

**In Python, line by line.** A polynomial is stored as the list of its coefficients, lowest power first: `[−2, 3, −2, 3]` means `−2 + 3x − 2x² + 3x³`. The snippet builds the derivative of `xⁿ` by the inductive step itself, using only the product rule and the derivative of `x`.

<!-- run:040-05 -->
```python
def multiply(p, q):
    result = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            result[i + j] += a * b
    return result

def add(p, q):
    length = max(len(p), len(q))
    p = p + [0] * (length - len(p))
    q = q + [0] * (length - len(q))
    return [a + b for a, b in zip(p, q)]

X = [0, 1]                 # the polynomial x
ONE = [1]                  # its derivative, the constant 1

power, derivative = X, ONE            # base case: n = 1
for n in range(1, 7):
    expected = [0] * (n - 1) + [n]    # n * x^(n-1)
    print(f"n = {n}: derivative of x^{n} from the product rule {derivative}, formula {expected}, equal: {derivative == expected}")
    # inductive step: (x^n * x)' = (x^n)' * x + x^n * 1
    derivative = add(multiply(derivative, X), multiply(power, ONE))
    power = multiply(power, X)

def differentiate(p):
    return [k * p[k] for k in range(1, len(p))] or [0]

p = [0, 0, 0, 1]                      # x^3
for order in range(1, 5):
    p = differentiate(p)
    print(f"derivative number {order} of x^3: coefficients {p}")
```
<!-- out:040-05 -->
```text
n = 1: derivative of x^1 from the product rule [1], formula [1], equal: True
n = 2: derivative of x^2 from the product rule [0, 2], formula [0, 2], equal: True
n = 3: derivative of x^3 from the product rule [0, 0, 3], formula [0, 0, 3], equal: True
n = 4: derivative of x^4 from the product rule [0, 0, 0, 4], formula [0, 0, 0, 4], equal: True
n = 5: derivative of x^5 from the product rule [0, 0, 0, 0, 5], formula [0, 0, 0, 0, 5], equal: True
n = 6: derivative of x^6 from the product rule [0, 0, 0, 0, 0, 6], formula [0, 0, 0, 0, 0, 6], equal: True
derivative number 1 of x^3: coefficients [0, 0, 3]
derivative number 2 of x^3: coefficients [0, 6]
derivative number 3 of x^3: coefficients [6]
derivative number 4 of x^3: coefficients [0]

```

- `def multiply(p, q)` multiplies two coefficient lists. The coefficient of `x^i` in `p` times the coefficient of `x^j` in `q` contributes to `x^(i+j)`; `enumerate` supplies each index with its value, and `result[i + j] += a * b` adds the contribution.
- `def add(p, q)` pads the shorter list with zeros and adds entry by entry.
- `X = [0, 1]` is the polynomial `x` (zero constant term, coefficient 1 on `x`). `ONE = [1]` is the constant 1.
- `power, derivative = X, ONE` sets the base case: the current power is `x¹` and its derivative is 1.
- Inside the loop, `expected` is the coefficient list of `n·xⁿ⁻¹`: `n − 1` zeros and then `n`. The `print` compares it with the derivative that was built.
- `derivative = add(multiply(derivative, X), multiply(power, ONE))` is the inductive step: old derivative times `x`, plus old power times 1. Say: "the new derivative is the old derivative times x, plus the old power".
- `power = multiply(power, X)` raises the power by one for the next pass.
- `def differentiate(p)` applies the proved formula to each term: the coefficient of `x^k` becomes `k` times itself and moves down one place. `or [0]` returns `[0]` when the list would be empty.
- The last loop differentiates `x³` four times.

Read the output. For `n = 1` to `6` the derivative produced by repeated use of the product rule equals the formula. The four derivatives of `x³` are `[0, 0, 3]` (that is `3x²`), `[0, 6]` (`6x`), `[6]` and `[0]`.

**Common mistake.** The wrong move is to read `f″` as `(f′)²`. For `f(x) = x³` at `x = 2` the second derivative is `6·2 = 12` and the square of the first derivative is `12² = 144`, as computed above. How to notice it: the units differ. If `x` is in seconds and `f` in metres, `f″` is in metres per second squared, and `(f′)²` is in metres squared per second squared. The repair: read the prime marks as a count of operations, "differentiate twice".

**Why a researcher cares.** Second derivatives measure how fast a slope changes, which is curvature. Lesson 039's Problem 6 showed a gradient step failing when the remainder `4h²` was large; that coefficient is half of the second derivative of the loss. In several variables the second derivatives form a matrix, the Hessian (lesson [047](047_hessians_extrema_and_the_spectral_theorem.md)), and the largest safe learning rate is set by it (lesson [048](048_convexity_smoothness_and_gradient_descent.md)). The induction itself is also a model: software that differentiates programs does not store a table of formulas for every expression; it stores one rule per elementary operation and applies them repeatedly, as this proof applies the product rule `n − 1` times.

## Reciprocal and quotient rules preserve exclusions

Assume g is differentiable at c and g(c)≠0. Continuity provides a neighborhood where g remains nonzero: require `|g(c+h)−g(c)|<|g(c)|/2`, which keeps g(c+h) separated from zero. Now compute:

```text
[1/g(c+h)−1/g(c)]/h
= −[g(c+h)−g(c)]/[h g(c+h)g(c)].
```

Taking limits gives `(1/g)′(c)=−g′(c)/g(c)²`. The nonzero denominator is an essential hypothesis. Apply the product rule to `f/g=f(1/g)` to obtain the **quotient rule**:

```text
(f/g)′ = (f′g−fg′)/g², wherever g≠0.
```

For `r(x)=(x²+1)/(x−1)`, the original domain excludes one. The derivative is

```text
r′(x)=[2x(x−1)−(x²+1)]/(x−1)²
     =(x²−2x−1)/(x−1)².
```

Polynomial division rewrites r as `x+1+2/(x−1)`, so another route gives `1−2/(x−1)²`. The two derivative formulas agree after putting them over the common denominator. At x=1 neither r nor its derivative exists as a value of this original function.

For n=−m with positive integer m, write `x^n=1/x^m`. The reciprocal rule gives `−m x^(m−1)/x^(2m)=n x^(n−1)` for x≠0. Thus the integer power rule extends to negative powers on the appropriate punctured domain.

Cancellation does not restore an original missing input. The function `(x²−1)/(x−1)` equals x+1 only for x≠1 and has derivative one there. Assigning the value two at x=1 produces a new, continuously extended function, whose derivative at one is also one. That derivative belongs to the extension; an undefined original value cannot satisfy the derivative definition.

### Step by step: the reciprocal rule, the quotient rule, and the inputs that stay excluded

This part proves that a nonzero denominator stays nonzero nearby, computes the quotient of a reciprocal by hand, builds the quotient rule from two earlier rules, works the lesson's example by two routes, and looks at what cancellation does and does not do to a domain.

The **reciprocal** of a nonzero number `y` is `1/y`. The function `1/g` sends `x` to `1/g(x)`, and its domain is the set of `x` in the domain of `g` at which `g(x) ≠ 0`.

#### Idea 1: if `g(c) ≠ 0`, then `g` is nonzero near `c`

**Say it aloud.** Read `|g(c+h)−g(c)| < |g(c)|/2` as "the absolute value of g of c plus h minus g of c is less than half the absolute value of g of c". By meaning: "g of c plus h is closer to g of c than half of g of c's own distance from zero, so it cannot have reached zero".

**How to think about it.** The quotient `[1/g(c+h) − 1/g(c)]/h` contains `1/g(c+h)`. Before any algebra, that expression must have a value for all small `h`. That needs `g(c+h) ≠ 0` near `c`, not only at `c`. The hypothesis gives `g(c) ≠ 0` at the one point; continuity carries it to a neighbourhood.

**By hand, every step.**

1. `g` is differentiable at `c`, so `g` is continuous at `c`. (Lesson 039.)
2. `|g(c)|/2` is a positive number, because `g(c) ≠ 0`. (This is where the hypothesis `g(c) ≠ 0` is first used.)
3. Apply the definition of continuity with the tolerance `ε = |g(c)|/2`: there is a `δ > 0` such that `|h| < δ` implies `|g(c+h) − g(c)| < |g(c)|/2`.
4. Write `g(c) = g(c+h) + (g(c) − g(c+h))`. By the triangle inequality of lesson 037, `|u + v| ≤ |u| + |v|`, applied with `u = g(c+h)` and `v = g(c) − g(c+h)`: `|g(c)| ≤ |g(c+h)| + |g(c) − g(c+h)|`.
5. Rearrange. First, `|g(c) − g(c+h)| = |g(c+h) − g(c)|`, because a number and its negative have the same absolute value. Then subtract that term from both sides of step 4: `|g(c+h)| ≥ |g(c)| − |g(c+h) − g(c)|`.
6. Insert step 3: `|g(c+h)| > |g(c)| − |g(c)|/2 = |g(c)|/2`.
7. So for `|h| < δ`: `|g(c+h)| > |g(c)|/2 > 0`. In particular `g(c+h) ≠ 0`, and `1/g(c+h)` exists.

With numbers: `g(x) = x − 1` at `c = 3`. `g(3) = 2`, half of it is 1. `|g(3+h) − g(3)| = |h|`, which is below 1 when `|h| < 1`. For those `h`, `g(3+h) = 2 + h` lies between 1 and 3, away from zero.

#### Idea 2: the quotient of a reciprocal

**Say it aloud.** Read `(1/g)′(c) = −g′(c)/g(c)²` as "the derivative of one over g at c equals minus g prime of c, divided by g of c squared". By meaning: "a nonzero derivative reverses sign, and its magnitude is multiplied by one over the square of the absolute value of g". Say the minus sign; it is the part most often lost. The factor `1/|g(c)|²` increases the magnitude when `0 < |g(c)| < 1`, leaves it unchanged when `|g(c)| = 1`, and decreases it when `|g(c)| > 1`. For `g(x) = x` at `c = 1/2`, the derivative of `g` is 1 and the reciprocal derivative is `−1/(1/2)² = −4`.

**By hand, every step.** With numbers first: `g(x) = x − 1`, `c = 3`, `h = 1/2`.

1. `1/g(c+h) = 1/g(7/2) = 1/(5/2) = 2/5`.
2. `1/g(c) = 1/g(3) = 1/2`.
3. Change: `2/5 − 1/2 = 4/10 − 5/10 = −1/10`. The denominator `g` went up (from 2 to 5/2), and the reciprocal went down.
4. Quotient: `(−1/10) ÷ (1/2) = −2/10 = −1/5`.
5. The lesson's formula for the same quotient: `−[g(c+h) − g(c)]/[h·g(c+h)·g(c)] = −(1/2)/[(1/2)·(5/2)·2] = −(1/2)/(5/2) = −(1/2)·(2/5) = −1/5`. The same.

Now with symbols. Assumed: `g` differentiable at `c`, `g(c) ≠ 0`, and `h` small enough that `g(c+h) ≠ 0` (Idea 1).

1. Numerator: `1/g(c+h) − 1/g(c)`.
2. Common denominator `g(c+h)·g(c)`: `1/g(c+h) = g(c)/[g(c+h)g(c)]` and `1/g(c) = g(c+h)/[g(c+h)g(c)]`. (Multiply the top and bottom of each fraction by the other denominator; both are nonzero.)
3. Subtract: `[g(c) − g(c+h)]/[g(c+h)g(c)]`.
4. Pull out a minus sign so that the bracket is a change of `g` in the usual order: `−[g(c+h) − g(c)]/[g(c+h)g(c)]`.
5. Divide by `h ≠ 0`: `−{[g(c+h) − g(c)]/h}·{1/[g(c+h)g(c)]}`. (The quotient of `g` appears as one factor.)
6. Limits. The quotient of `g` tends to `g′(c)`. (Differentiability of `g`.) `g(c+h)` tends to `g(c)`. (Continuity of `g`.) So `g(c+h)g(c)` tends to `g(c)²`, which is not zero, and by the quotient law for limits `1/[g(c+h)g(c)]` tends to `1/g(c)²`. (Hypothesis `g(c) ≠ 0`, used a second time.)
7. By the product law: the whole expression tends to `−g′(c)/g(c)²`.

Check with the numbers: `g′ = 1`, `g(3) = 2`, so the rule gives `−1/4`. The quotient at `h = 1/2` was `−1/5`; at `h = 1/10` it is `−1/[(21/10)·2] = −5/21`, about `−0.238`; the values approach `−0.25`.

#### Idea 3: the quotient rule is the product rule applied to `f · (1/g)`

**Say it aloud.** Read `(f/g)′ = (f′g−fg′)/g², wherever g≠0` as "the derivative of f over g equals f prime times g, minus f times g prime, all over g squared, wherever g is not zero". By meaning: "the numerator contributes f prime over g, and the denominator contributes minus f times g prime over g squared; their directions depend on the signs of these expressions". Say the condition "wherever g is not zero" as part of the rule.

**By hand, every step.**

1. Write `f/g = f·(1/g)`. (Dividing is multiplying by the reciprocal.)
2. Both factors are differentiable at `c`: `f` by hypothesis, `1/g` by the reciprocal rule, which needs `g(c) ≠ 0`.
3. Product rule: `(f·(1/g))′ = f′·(1/g) + f·(1/g)′`.
4. Insert the reciprocal rule: `= f′/g + f·(−g′/g²) = f′/g − fg′/g²`.
5. Common denominator `g²`: `f′/g = f′g/g²`. (Multiply top and bottom by `g`.)
6. Combine: `(f′g − fg′)/g²`.

The order in the numerator matters, because of the minus sign: the term with the derivative of the numerator, `f′g`, comes first with a plus sign; its numerical value need not be positive. For `f(x) = x` and constant `g = −1`, the quotient is `−x` and its derivative is −1 although the numerator increases. For constant `f = −1` and `g(x) = x`, the quotient derivative at 1 is `−(−1)·1/1² = 1` although the denominator increases.

#### Idea 4: the lesson's example by two routes

**By hand, every step.** `r(x) = (x² + 1)/(x − 1)`, domain `x ≠ 1`.

Route A, quotient rule.

1. `f(x) = x² + 1`, `f′(x) = 2x`. `g(x) = x − 1`, `g′(x) = 1`.
2. `f′g = 2x(x − 1) = 2x² − 2x`.
3. `fg′ = (x² + 1)·1 = x² + 1`.
4. Numerator: `2x² − 2x − (x² + 1) = 2x² − 2x − x² − 1 = x² − 2x − 1`.
5. `r′(x) = (x² − 2x − 1)/(x − 1)²`, for `x ≠ 1`.

Route B, divide first. Polynomial division asks: `x² + 1` equals `(x − 1)` times what, plus what remainder?

1. `x²` divided by the leading term `x` gives `x`. Multiply back: `x·(x − 1) = x² − x`. Subtract from `x² + 1`: `x² + 1 − (x² − x) = x² + 1 − x² + x = x + 1`. (Subtracting a bracket changes the sign of each term inside it, so `−(−x)` is `+x`.)
2. `x` divided by `x` gives `1`. Multiply back: `1·(x − 1) = x − 1`. Subtract from `x + 1`: `x + 1 − (x − 1) = x + 1 − x + 1 = 2`. (Again each sign inside the bracket flips: `−(−1)` is `+1`.)
3. So `x² + 1 = (x − 1)(x + 1) + 2`. Check: `(x − 1)(x + 1) = x² − 1`, and `x² − 1 + 2 = x² + 1`.
4. Divide by `x − 1`: `r(x) = x + 1 + 2/(x − 1)`, for `x ≠ 1`.
5. Differentiate term by term: `(x)′ = 1`; `(1)′ = 0`; and `2/(x − 1)` is `2` times a reciprocal, so its derivative is `2·(−1/(x − 1)²)`. (Constant multiple and reciprocal rules.)
6. `r′(x) = 1 − 2/(x − 1)²`.

Do the routes agree?

1. Put Route B over the denominator `(x − 1)²`: `1 = (x − 1)²/(x − 1)²`.
2. `(x − 1)² = x² − 2x + 1`.
3. `[x² − 2x + 1 − 2]/(x − 1)² = (x² − 2x − 1)/(x − 1)²`. That is Route A.

A number: at `x = 3`, Route A gives `(9 − 6 − 1)/4 = 2/4 = 1/2`, and Route B gives `1 − 2/4 = 1/2`.

At `x = 1` nothing has a value: `r(1)` is `2/0`, and the derivative definition needs `r(1)` in its numerator. The exclusion is in the function, and the derivative inherits it.

#### Idea 5: negative integer powers

The original text says the rule extends "on the appropriate punctured domain". Lesson 038 called a window with its centre removed a punctured window; in the same way, a **punctured domain** is a set of real numbers with one point taken out. Here it is all real numbers except 0, written `x ≠ 0`, because `1/xᵐ` has no value at 0.

**By hand, every step.** Take `n = −m` with `m` a positive integer, and `x ≠ 0`. Then `xⁿ = 1/xᵐ`.

1. `g(x) = xᵐ` has `g′(x) = m·xᵐ⁻¹`. (Power rule for positive integers.)
2. `g(x) ≠ 0` because `x ≠ 0`.
3. Reciprocal rule: `(1/xᵐ)′ = −m·xᵐ⁻¹/(xᵐ)² = −m·xᵐ⁻¹/x²ᵐ`.
4. Subtract exponents: `xᵐ⁻¹/x²ᵐ = x^(m−1−2m) = x^(−m−1)`.
5. So the derivative is `−m·x^(−m−1)`. With `n = −m` this is `n·x^(n−1)`: the same formula as for positive powers.

With numbers, `m = 2`, `x = 2`: `(1/x²)′ = −2x/x⁴ = −2/x³ = −2/8 = −1/4`. The formula: `n·x^(n−1) = −2·2⁻³ = −2/8 = −1/4`.

#### Idea 6: cancelling does not put a missing input back

**How to think about it.** `q(x) = (x² − 1)/(x − 1)` and `e(x) = x + 1` are two different functions. They agree at every `x ≠ 1`. They differ in their domains: `q` has no value at 1, and `e(1) = 2`. A function is its rule together with its domain (lesson 008). The step "cancel `x − 1`" is a division by `x − 1`, which is allowed only where `x − 1 ≠ 0`. So it proves `q(x) = e(x)` on the domain of `q` and says nothing at 1.

For derivatives: at any `c ≠ 1`, `q` and `e` agree on a whole interval around `c`, so their difference quotients agree for small `h`, and `q′(c) = e′(c) = 1`. At `c = 1`, `q′(1)` would need `q(1)`, which does not exist. The function `e` is called a **continuous extension** of `q`: a new function, with one more input.

**In Python, line by line.**

<!-- run:040-06 -->
```python
from fractions import Fraction

def r(x):
    return (x * x + 1) / (x - 1)

def route_a(x):
    return (x * x - 2 * x - 1) / (x - 1) ** 2

def route_b(x):
    return 1 - 2 / (x - 1) ** 2

print("  x     r(x)  quotient rule  divide first  quotient at h=1/1000")
for x in [Fraction(3), Fraction(2), Fraction(0), Fraction(-1), Fraction(3, 2)]:
    h = Fraction(1, 1000)
    numeric = (r(x + h) - r(x)) / h
    print(f"{str(x):>3}  {str(r(x)):>7}  {str(route_a(x)):>13}  {str(route_b(x)):>12}  {float(numeric):>20.6f}")

for name, function in [("r", r), ("route_a", route_a), ("route_b", route_b)]:
    try:
        function(Fraction(1))
    except ZeroDivisionError as error:
        print(f"{name}(1): {type(error).__name__}")

def q(x):
    return (x * x - 1) / (x - 1)

print("q(x) and x + 1 at x = 1/2, 2, 5:", [(str(q(Fraction(v))), str(Fraction(v) + 1)) for v in ("1/2", "2", "5")])
try:
    q(Fraction(1))
except ZeroDivisionError as error:
    print("q(1):", type(error).__name__, "  while 1 + 1 =", 1 + 1)
```
<!-- out:040-06 -->
```text
  x     r(x)  quotient rule  divide first  quotient at h=1/1000
  3        5            1/2           1/2              0.500250
  2        5             -1            -1             -0.998002
  0       -1             -1            -1             -1.002002
 -1       -1            1/2           1/2              0.499750
3/2     13/2             -7            -7             -6.984032
r(1): ZeroDivisionError
route_a(1): ZeroDivisionError
route_b(1): ZeroDivisionError
q(x) and x + 1 at x = 1/2, 2, 5: [('3/2', '3/2'), ('3', '3'), ('6', '6')]
q(1): ZeroDivisionError   while 1 + 1 = 2

```

- `r`, `route_a` and `route_b` are the function and the two derivative formulas. With `Fraction` inputs every division is exact.
- The first loop evaluates all three at five inputs and adds a difference quotient with `h = 1/1000` as an independent estimate.
- The second loop calls each function at `x = 1` inside `try`, and reports the error type when the division by zero happens.
- `q` is the function of Idea 6. `Fraction("1/2")` builds a fraction from text. The list shows `q(x)` and `x + 1` side by side at three inputs.
- The last `try` evaluates `q(1)`.

Read the output. In every row the two derivative formulas give the same exact value (`1/2`, `−1`, `−1`, `1/2`, `−7`), and the numerical quotient is close to it. At `x = 1` all three functions raise `ZeroDivisionError`. `q` agrees with `x + 1` at `1/2`, `2` and `5`, and has no value at 1, where `x + 1` equals 2.

**Picture.** Look at the left panel first. The blue curve is `r(x) = (x² + 1)/(x − 1)`. The vertical dashed line at `x = 1` is not part of the graph: it marks the excluded input, and the curve runs off the panel on both sides of it. The black dot is at `(3, 5)`, and the orange line through it is the tangent, with slope `r′(3) = 1/2`. The second dot, at `(0, −1)`, has a tangent of slope `r′(0) = −1`. Now the right panel: `q(x) = (x² − 1)/(x − 1)` is the straight line `x + 1` with one point missing, drawn as an open circle at `(1, 2)`. Its slope is 1 everywhere it exists. Conclude: an excluded input can be a place where the function blows up (left) or a single missing point on an otherwise ordinary graph (right). In both cases there is no derivative there, because there is no function value there.

![Left: the graph of r with a vertical dashed line at the excluded input x equals 1 and tangent lines at x equals 3 and x equals 0. Right: the line x plus 1 with an open circle at (1, 2)](../../figures/040_quotient_domain.png)

**Common mistake.** The wrong move is to write the numerator of the quotient rule in the other order, `(fg′ − f′g)/g²`. This negates every derivative value; a zero derivative stays zero:

<!-- run:040-07 -->
```python
from fractions import Fraction

def ratio(x):
    return x / (x + 1)

x = Fraction(2)
right = (1 * (x + 1) - x * 1) / (x + 1) ** 2      # (f'g - fg') / g^2
wrong = (x * 1 - 1 * (x + 1)) / (x + 1) ** 2      # (fg' - f'g) / g^2
print("right order:", right, "  wrong order:", wrong)
print("values of x/(x+1) at x = 2, 2.1, 2.2:", ratio(Fraction(2)), ratio(Fraction(21, 10)), ratio(Fraction(22, 10)))
print("difference quotient at h = 1/1000:", float((ratio(x + Fraction(1, 1000)) - ratio(x)) / Fraction(1, 1000)))
```
<!-- out:040-07 -->
```text
right order: 1/9   wrong order: -1/9
values of x/(x+1) at x = 2, 2.1, 2.2: 2/3 21/31 11/16
difference quotient at h = 1/1000: 0.11107408641563923

```

The right order gives `1/9` and the wrong order `−1/9`. The three sampled function values `2/3`, `21/31`, `11/16` increase. The positive difference quotient, about `0.1111`, is consistent with `1/9`. These finite checks do not prove the derivative's sign. To prove it by another route, write `x/(x+1) = 1 − 1/(x+1)`. The reciprocal rule gives `0 − [−1/(x+1)²] = 1/(x+1)² > 0` for `x ≠ −1`, hence `1/9` at 2. How to notice the mistake: compare the sign with this independently derived formula. The repair: derive the rule from `f·(1/g)` once (Idea 3), so that the term with a plus sign is remembered as "derivative of the top, times the bottom".

**Why a researcher cares.** Normalisation layers and probability outputs are quotients. Layer normalisation divides by a standard deviation; softmax divides by a sum of exponentials. The hypothesis `g ≠ 0` is a practical matter: if the denominator can reach zero, the forward pass divides by zero and the derivative has a `g²` in its denominator. That is the reason for the small constant in `LayerNorm.forward` in [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), line 187: `self.rstd = 1.0 / np.sqrt(var + self.eps)`, with `eps=1e-5` set on line 178. It keeps the denominator away from zero when all entries of a row are equal. [Chapter 15, section 15.5](../../../tutorial/15_backprop_by_hand.md) derives the full gradient of that layer by differentiating the quotient `(xᵢ − μ)/σ`; in its formula for the derivative of one normalised entry, the first term has the shape `f′/g` and the second term, with `σ²` in its denominator, has the shape `−fg′/g²`. A researcher who drops the hypothesis sees `nan` values in training and does not know where to look.

## The chain rule follows composition without dividing by zero

Let u be differentiable at c and f differentiable at a=u(c). Assume the composition is defined near c. The **chain rule** states:

```text
(f∘u)′(c)=f′(u(c))u′(c).
```

The symbol `f∘u` means apply u first and f second. It is tempting to divide the outer change by the inner change and cancel that inner change. But `u(c+h)−u(c)` can be zero for nonzero h, so that quotient may be undefined. A proof must cover those increments too.

Use the local remainder from lesson 039. There is a function ε(s), tending to zero as s→0, such that

```text
f(a+s)=f(a)+f′(a)s+s ε(s).
```

Define ε(0)=0. The displayed identity then holds also at s=0. Set `δ(h)=u(c+h)−u(c)`. Since u is continuous at c, δ(h)→0. Substitution and division only by the nonzero original h give

```text
[f(u(c+h))−f(u(c))]/h
= [f′(a)+ε(δ(h))] δ(h)/h.
```

The first factor tends to f′(a), and the second tends to u′(c). This proves the rule. When δ(h)=0, the same expression remains meaningful because ε(0) was defined; there was no division by δ. The small remainder factor and the bounded convergent quotient supply the necessary control.

For a concrete zero-increment case, let u(x)=0 for x≥0 and u(x)=x² for x<0. At zero its derivative is zero: the difference quotient is zero on the right and h on the left. Compose with f(v)=v². Every positive h gives a zero inner increment, yet the chain rule correctly gives derivative zero for the composition. Its left side is x⁴ and its right side zero.

### Step by step: the chain rule and its proof, with the zero increment in view

This part states the rule and reads every symbol in it, shows where the tempting "cancel the inner change" argument breaks, rebuilds the remainder form from lesson 039 in the shape the proof needs, and then goes through the proof one step at a time. It ends with the lesson's example in which the inner increment is zero.

**Composition** (lesson 008) means applying one function and then another. `(f∘u)(x) = f(u(x))`: apply `u` first, then apply `f` to the result. `u` is the **inner** function and `f` is the **outer** function.

#### Idea 1: the statement

**Say it aloud.** Read `(f∘u)′(c) = f′(u(c))u′(c)` symbol by symbol as "the derivative of f composed with u, at c, equals f prime of u of c, times u prime of c". By meaning: "the rate of the whole chain at c is the rate of the outer function, measured at the point where the inner function delivers its output, times the rate of the inner function at c". Read `f∘u` as "f composed with u" or "f after u". Do not read `f′(u(c))u′(c)` as "f prime of u, of c times u prime": the outer derivative is evaluated at the number `u(c)`, and then multiplied by the number `u′(c)`. Do not read `f∘u` as "f times u"; the small circle is not a multiplication dot.

**How to think about it.**

1. *What kinds of object are in the formula?* Three numbers. `u′(c)`: how fast the inner output moves per unit of `x`, at `x = c`. `f′(u(c))`: how fast the outer output moves per unit of its own input, at the input value `a = u(c)`. Their product: how fast the final output moves per unit of `x`.
2. *Where is each derivative evaluated?* `u′` at `c`. `f′` at `u(c)`, not at `c`. These are usually different numbers, and they can have different units.
3. *What are the hypotheses?* `u` is differentiable at `c`. `f` is differentiable at `a = u(c)`. The composition `f(u(x))` is defined for `x` near `c`.
4. *What is the smallest example?* Two straight lines. `u(x) = 3x` and `f(v) = 2v`. Then `f(u(x)) = 6x`, with slope 6, and `f′·u′ = 2·3 = 6`. A step of 1 in `x` is a step of 3 in `u`, and a step of 3 in `u` is a step of 6 in `f`. Rates multiply.
5. *What is it not saying?* It does not say `(f∘u)′ = f′∘u′`, and it does not say `(f∘u)′(c) = f′(c)·u′(c)`.

#### Idea 2: the tempting argument, and where it breaks

**How to think about it.** Write `Δu = u(c+h) − u(c)` for the inner change and `Δf = f(u(c+h)) − f(u(c))` for the outer change. (The Greek capital letter Δ, "delta", is the usual sign for "change in".) For `h ≠ 0` one would like to write

```text
Δf / h = (Δf / Δu) · (Δu / h)
```

and say: the second factor tends to `u′(c)`, and the first tends to `f′(u(c))`. The first factor divides by `Δu`. Nothing in the hypotheses prevents `Δu = 0` for some nonzero `h`, or for infinitely many `h` arbitrarily close to 0. At those increments `Δf/Δu` is `0/0` and the displayed identity has no meaning. A constant inner function is the plainest case: `Δu = 0` for every `h`. A proof has to work for those increments too. The lesson's proof never divides by `Δu`.

#### Idea 3: the remainder, rewritten as `s·ε(s)`

**Say it aloud.** Read `f(a+s) = f(a)+f′(a)s+s ε(s)` as "f of a plus s equals f of a, plus f prime of a times s, plus s times epsilon of s". By meaning: "the outer function near a is its value, plus its rate times the step, plus the step times a correction to the rate that fades as the step shrinks". Here ε is the name of a function, not a tolerance.

**How to think about it.** Lesson 039 wrote `f(a+s) = f(a) + f′(a)s + r(s)` with `r(s)/s → 0`. Name that ratio: `ε(s) = r(s)/s` for `s ≠ 0`. Then `r(s) = s·ε(s)` and `ε(s) → 0` as `s → 0`. The ratio has no value at `s = 0`. The lesson assigns one: `ε(0) = 0`. Two things follow. The displayed equation is true at `s = 0` as well: both sides are `f(a)`. And "`ε(s)` is small whenever `|s|` is small" now holds for every small `s`, zero included. Read `f′(a) + ε(s)` as "the average rate of `f` over the step `s`": it is the difference quotient of `f` at `a` when `s ≠ 0`, and it is `f′(a)` itself when `s = 0`.

**By hand, every step.** A concrete `ε`. Take `f(v) = v²` and `a = 2`, so `f′(a) = 4`.

1. `f(2 + s) = 4 + 4s + s²`. (Square expansion.)
2. Compare with `f(a) + f′(a)s + s·ε(s) = 4 + 4s + s·ε(s)`.
3. So `s·ε(s) = s²`, and for `s ≠ 0`, `ε(s) = s`.
4. The assigned value `ε(0) = 0` fits the same formula. For this `f`, `ε(s) = s` for every `s`.

#### Idea 4: the proof

**By hand, every step.** What is to be shown: the difference quotient of `f∘u` at `c` has the limit `f′(a)·u′(c)`, where `a = u(c)`. What may be assumed: the three hypotheses of Idea 1.

1. Because `f` is differentiable at `a`, there is a function `ε` with `ε(s) → 0` as `s → 0`, `ε(0) = 0`, and `f(a + s) = f(a) + f′(a)s + s·ε(s)` for every allowed `s`. (Idea 3. This is the hypothesis on `f`.)
2. Define the inner increment `δ(h) = u(c+h) − u(c)`. Then `u(c+h) = a + δ(h)`. (Here δ is the name of a function of `h`, not a tolerance.)
3. Put `s = δ(h)` in step 1: `f(u(c+h)) = f(a + δ(h)) = f(a) + f′(a)δ(h) + δ(h)·ε(δ(h))`. (Substitution. Allowed for every `h` near 0, whether `δ(h)` is zero or not.)
4. Subtract `f(a) = f(u(c))`: `f(u(c+h)) − f(u(c)) = f′(a)δ(h) + δ(h)·ε(δ(h))`.
5. Factor `δ(h)`: `= [f′(a) + ε(δ(h))]·δ(h)`. (Distributive law.)
6. Divide by `h ≠ 0`: `[f(u(c+h)) − f(u(c))]/h = [f′(a) + ε(δ(h))]·δ(h)/h`. (The only division in the proof, and it is by the original increment `h`.)
7. Second factor: `δ(h)/h = [u(c+h) − u(c)]/h` is the difference quotient of `u` at `c`. It tends to `u′(c)`. (The hypothesis on `u`.)
8. First factor, part one: `δ(h) → 0` as `h → 0`, because `u` is continuous at `c`. (Lesson 039: differentiable implies continuous. Second use of the hypothesis on `u`.)
9. First factor, part two: `ε(δ(h)) → 0` as `h → 0`. Reason. Let a tolerance `η > 0` be given (η is the Greek letter eta). Because `ε(s) → 0`, there is a `σ > 0` (σ is the Greek letter sigma) with `|ε(s)| < η` for every `s` with `0 < |s| < σ`. The definition of a limit says nothing about `s = 0` itself; there `|ε(0)| = 0 < η` because the lesson assigned `ε(0) = 0`. So the bound holds for every `s` with `|s| < σ`, including `s = 0`. Because `δ(h) → 0`, there is a `ρ > 0` (ρ is the Greek letter rho) with `|δ(h)| < σ` whenever `0 < |h| < ρ`. For those `h`, `|ε(δ(h))| < η`. (This is the step that needs `ε(0) = 0`: without it, an `h` with `δ(h) = 0` would hand `ε` an input at which it promised nothing.)
10. So the first factor tends to `f′(a) + 0 = f′(a)`.
11. By the product law for limits, the quotient tends to `f′(a)·u′(c) = f′(u(c))·u′(c)`. The limit exists and has this value.

Where each hypothesis was used: `f` differentiable at `a` in step 1; `u` differentiable at `c` in steps 7 and 8; the composition defined near `c` in step 3, so that `f(u(c+h))` has a value.

Now the proof's objects with numbers. `f(v) = v²`, `u(x) = 3x² − 1`, `c = 1`. Then `a = u(1) = 2`, `f′(a) = 4`, `ε(s) = s`.

1. `δ(h) = u(1+h) − u(1) = 3(1 + 2h + h²) − 1 − 2 = 6h + 3h²`.
2. Second factor: `δ(h)/h = 6 + 3h`, which tends to `u′(1) = 6`.
3. First factor: `f′(a) + ε(δ(h)) = 4 + 6h + 3h²`, which tends to 4.
4. Product: `(4 + 6h + 3h²)(6 + 3h)`, which tends to `4·6 = 24`.
5. Check by a different route: `f(u(x)) = (3x² − 1)² = 9x⁴ − 6x² + 1`, with derivative `36x³ − 12x`, which is `36 − 12 = 24` at `x = 1`.

At `h = 1/100`: `δ = 6/100 + 3/10000 = 603/10000`; the second factor is `603/100 = 6.03`; the first factor is `4 + 603/10000 = 4.0603`; the product is `24.483609`.

**In Python, line by line.**

<!-- run:040-08 -->
```python
from fractions import Fraction

def u(x):
    return 3 * x * x - 1

def f(v):
    return v * v

c = Fraction(1)
a = u(c)
f_prime_at_a = 2 * a

def epsilon(s):
    if s == 0:
        return Fraction(0)
    return (f(a + s) - f(a) - f_prime_at_a * s) / s

print("a = u(c) =", a, "  f'(a) =", f_prime_at_a)
print("       h    delta(h)  eps(delta)  f'(a)+eps  delta/h    product     direct quotient")
for h in [Fraction(1, 10), Fraction(1, 100), Fraction(1, 1000), Fraction(-1, 1000)]:
    delta = u(c + h) - u(c)
    first = f_prime_at_a + epsilon(delta)
    second = delta / h
    direct = (f(u(c + h)) - f(u(c))) / h
    print(f"{str(h):>8}  {float(delta):>10.6f}  {float(epsilon(delta)):>10.6f}  {float(first):>9.6f}  {float(second):>7.4f}"
          f"  {float(first * second):>10.6f}  {float(direct):>10.6f}  equal: {first * second == direct}")
print("f'(u(c)) * u'(c) =", f_prime_at_a * 6 * c)
```
<!-- out:040-08 -->
```text
a = u(c) = 2   f'(a) = 4
       h    delta(h)  eps(delta)  f'(a)+eps  delta/h    product     direct quotient
    1/10    0.630000    0.630000   4.630000   6.3000   29.169000   29.169000  equal: True
   1/100    0.060300    0.060300   4.060300   6.0300   24.483609   24.483609  equal: True
  1/1000    0.006003    0.006003   4.006003   6.0030   24.048036   24.048036  equal: True
 -1/1000   -0.005997   -0.005997   3.994003   5.9970   23.952036   23.952036  equal: True
f'(u(c)) * u'(c) = 24

```

- `u` and `f` are the inner and outer functions. `a = u(c)` is the point where the outer function is used; `f_prime_at_a = 2 * a` is `f′(a)` for `f(v) = v²`.
- `def epsilon(s)` is the function of Idea 3: the remainder divided by `s`, with the assigned value 0 at `s = 0`. The `if` handles `s = 0` before any division.
- In the loop, `delta` is the inner increment `δ(h)`; `first` is `f′(a) + ε(δ(h))`; `second` is `δ(h)/h`.
- `direct` is the difference quotient of the composition computed straight from its definition.
- `first * second == direct` compares exact fractions: `True` confirms the identity of step 6 at this `h`.

Read the output. The row `h = 1/100` shows the hand values `0.0603`, `4.0603`, `6.03` and `24.483609`. In every row the product of the two factors equals the direct quotient exactly. The first factor approaches 4 and the second approaches 6; the product approaches 24.

**Picture.** Look at the three horizontal number lines from top to bottom. The top line is the input `x`: the thick segment runs from `c = 1` to `c + h = 1.01`, so its length is `h = 0.01`. The middle line is the inner output `u`: the segment runs from `u(1) = 2` to `u(1.01) = 2.0603`. Its length is `0.0603`, which is `6.03` times the first; the box at the right, between the two lines, is labelled with that factor and with its limit, 6. The bottom line is the final output `y = f(u)`: the segment runs from 4 to `2.0603² = 4.24483609`. Its length, `0.24483609`, is `4.0603` times the middle one, with limit 4. Each line is drawn at its own scale, so read the lengths from the printed numbers, not from the drawing. Conclude: each function stretches a small interval by its own local factor, and the factors multiply: `6.03 × 4.0603 = 24.483609`, with limit `6 × 4 = 24`.

![Three number lines for x, u and y; a small interval on the first is stretched by about 6 onto the second and by about 4 onto the third, for a total factor of about 24](../../figures/040_chain_stretch.png)

**Moving picture.** [Two local rates multiply](../../viz/pages/040_chain_rule.html) Follow the interval through u(x) = 3x² − 1 and f(v) = v² at c = 1. Shrink h to compare the measured ratio with the derivative product 6 × 4 = 24, then inspect the zero inner increment. Open the file in a browser (double-click it; it needs no server and no internet). It has 7 steps with a line to say aloud at each, a slider for h, a choice of inner function, a switch for derivative predictions, 2 questions to answer before you look, and a Python program that prints the same numbers. Compute u(1), u′(1) and f′(u(1)) by hand first.

#### Idea 5: an inner increment that is zero

**By hand, every step.** The lesson's example: `u(x) = 0` for `x ≥ 0` and `u(x) = x²` for `x < 0`; `f(v) = v²`; base point `c = 0`.

1. `a = u(0) = 0`.
2. `u′(0)`: for `h > 0` the quotient is `(0 − 0)/h = 0`. For `h < 0` it is `(h² − 0)/h = h`, which tends to 0. Both one-sided limits are 0, so `u′(0) = 0`.
3. `f′(v) = 2v`, so `f′(a) = f′(0) = 0`.
4. The chain rule predicts `(f∘u)′(0) = f′(0)·u′(0) = 0·0 = 0`.
5. Directly: `f(u(x)) = 0` for `x ≥ 0` and `(x²)² = x⁴` for `x < 0`. The quotient at 0 is 0 for `h > 0` and `h⁴/h = h³` for `h < 0`, which tends to 0. So the derivative of the composition at 0 is 0. The prediction is right.
6. Now try the tempting argument with `h = 1/10`. `Δu = u(1/10) − u(0) = 0 − 0 = 0`. `Δf = 0`. `Δf/Δu = 0/0`: no value. It fails for every positive `h`.
7. The proof's formula at the same `h`: `[f′(a) + ε(δ(h))]·δ(h)/h = [0 + ε(0)]·0/h = [0 + 0]·0 = 0`. It has a value, because `ε(0)` was defined.

**In Python, line by line.**

<!-- run:040-09 -->
```python
from fractions import Fraction

def u(x):
    return Fraction(0) if x >= 0 else x * x

def f(v):
    return v * v

def epsilon(s):                       # for f(v) = v*v at a = 0: f(s) = 0 + 0*s + s*s, so eps(s) = s
    return s

c = Fraction(0)
for h in [Fraction(1, 10), Fraction(1, 1000), Fraction(-1, 1000), Fraction(-1, 10)]:
    delta_u = u(c + h) - u(c)
    delta_f = f(u(c + h)) - f(u(c))
    try:
        naive = str(delta_f / delta_u * (delta_u / h))
    except ZeroDivisionError:
        naive = "ZeroDivisionError"
    proof_form = (0 + epsilon(delta_u)) * (delta_u / h)
    direct = delta_f / h
    print(f"h = {str(h):>7}: inner change {str(delta_u):>9}, naive (df/du)*(du/dh): {naive:>17},"
          f" proof formula: {str(proof_form):>13}, direct: {str(direct):>13}")
```
<!-- out:040-09 -->
```text
h =    1/10: inner change         0, naive (df/du)*(du/dh): ZeroDivisionError, proof formula:             0, direct:             0
h =  1/1000: inner change         0, naive (df/du)*(du/dh): ZeroDivisionError, proof formula:             0, direct:             0
h = -1/1000: inner change 1/1000000, naive (df/du)*(du/dh):     -1/1000000000, proof formula: -1/1000000000, direct: -1/1000000000
h =   -1/10: inner change     1/100, naive (df/du)*(du/dh):           -1/1000, proof formula:       -1/1000, direct:       -1/1000

```

- `u` is the piecewise inner function: `Fraction(0) if x >= 0 else x * x`.
- `epsilon(s)` returns `s`. The comment gives the reason: at `a = 0`, `f(0 + s) = s²` is `f(0) + f′(0)s + s·s`, so the correction to the rate is `s`, and the formula gives 0 at `s = 0` without any special case.
- `delta_u` and `delta_f` are the inner and outer changes.
- The `try` block computes the tempting product `(Δf/Δu)·(Δu/h)`; when `Δu` is zero the division raises `ZeroDivisionError` and the text of the error name is stored instead.
- `proof_form` is `[f′(a) + ε(δ(h))]·δ(h)/h` with `f′(a) = 0`.
- `direct` is the difference quotient of the composition.

Read the output. For both positive increments the inner change is 0, the naive product raises `ZeroDivisionError`, and the proof formula gives 0, equal to the direct quotient. For the negative increments the inner change is not zero, and all three agree: `−1/1000000000` at `h = −1/1000`, which is `h³`.

**Picture.** Look at the left panel: the inner function `u`. To the right of zero it is flat at height 0 (the thick orange segment); to the left it is the parabola `x²`. The black dot marks the base point. Any step to the right from the dot changes `u` by exactly zero. The right panel shows the composition `f(u(x))`: flat at 0 on the right and `x⁴` on the left. Both graphs have a horizontal tangent at the dot. Conclude: an inner function can stand still on a whole side of the base point. A proof of the chain rule that divides by the inner change cannot handle this picture; the remainder proof handles it without a special case.

![Left: an inner function that equals x squared for negative x and is flat at zero for nonnegative x. Right: its composition with squaring, x to the fourth for negative x and flat at zero otherwise](../../figures/040_zero_inner_increment.png)

**Common mistake.** The wrong move is to evaluate the outer derivative at `c` instead of at `u(c)`: writing `f′(c)·u′(c)`. For `f(v) = v²`, `u(x) = 3x² − 1`, `c = 1`:

<!-- run:040-10 -->
```python
from fractions import Fraction

def composed(x):
    return (3 * x * x - 1) ** 2

c = Fraction(1)
inner_value = 3 * c * c - 1
wrong = (2 * c) * (6 * c)                 # f'(c) * u'(c): outer derivative at the wrong place
right = (2 * inner_value) * (6 * c)       # f'(u(c)) * u'(c)
h = Fraction(1, 1000)
print("u(c) =", inner_value)
print("wrong:", wrong, "  right:", right, "  quotient at h = 1/1000:", float((composed(c + h) - composed(c)) / h))
```
<!-- out:040-10 -->
```text
u(c) = 2
wrong: 12   right: 24   quotient at h = 1/1000: 24.048036009

```

The wrong value is 12, the right value is 24, and the difference quotient is about 24.048 (printed `24.048036009`). In general `f′(c)·u′(c)` and `f′(u(c))·u′(c)` are equal only when `u′(c) = 0` or `f′(u(c)) = f′(c)`, for example when `u(c) = c`; either is a coincidence of the particular functions and point. For these two functions, `f′(c)u′(c) = 12c²` and `f′(u(c))u′(c) = 12c(3c² − 1)`, and they agree at `c = 0` (where `u′(0) = 0` and `u(0) = −1 ≠ 0`) and at the two roots of `3c² − 1 = c`, where `u(c) = c`. At every other point the wrong formula gives a wrong number. How to notice the mistake: name the intermediate quantity. With `u = 2` written on paper, `f′(u) = 2u = 4` has only one reading. The repair: compute and write down `u(c)` first, then evaluate the outer derivative at that number.

**Why a researcher cares.** A neural network is a long composition, and its training signal is a derivative of that composition. [Chapter 2, section 2.10](../../../tutorial/02_math_from_zero.md) of the main tutorial calls the chain rule "the engine of deep learning", and [Chapter 15, section 15.1](../../../tutorial/15_backprop_by_hand.md) describes the whole backward pass as "the chain rule …, one link per module". The zero-increment case is not exotic there. The activation function ReLU is flat on a whole side of zero, like the `u` of Idea 5. A unit whose input is negative passes on an inner change of exactly zero, for every small change of the parameters before it. The chain rule still holds and gives a gradient of zero through that unit; the name for a unit stuck in that state is a "dead ReLU". The evaluation point matters as much: the outer derivative must be taken at the value that the forward pass produced, which is why every `forward` in [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py) stores what its `backward` will need (for ReLU, line 165: `self.mask = x > 0`). A backward pass that uses cached values from a different input evaluates local derivatives at stale intermediate values and generally gives the wrong derivative for the current input. This differs from feeding `c` directly into the outer derivative. For the functions above at `c = 1`, the correct value is `2·u(1)·6 = 24`. Reusing both cached inputs from `x = 2` gives `2·u(2)·12 = 264`, whereas `f′(1)u′(1) = 12`.

## Work from the outside inward, then multiply rates

For `F(x)=(3x²−1)^4`, identify inner quantity `u(x)=3x²−1` and outer function `f(u)=u⁴`. The derivative is

```text
F′(x)=4(3x²−1)³(6x)=24x(3x²−1)³.
```

Leaving out 6x differentiates with respect to u, not with respect to x. Writing an intermediate name on paper helps keep those two questions distinct.

For `G(x)=1/(x²+1)`, the denominator is positive for every real x, so the reciprocal rule yields `G′(x)=−2x/(x²+1)²` everywhere. For `H(x)=1/(x²−1)`, the same structure produces `H′(x)=−2x/(x²−1)²`, but both function and derivative exclude ±1. A similar-looking derivative formula does not erase the domain difference.

Composition also carries units. If u(t) is a position in meters for time t in seconds, and f(u) is energy in joules, then f′ has units joules per meter and u′ meters per second. Their product has units joules per second, matching the composite rate. Units do not prove the chain rule, but they can expose a missing factor or a mistaken independent variable.

### Step by step: the chain rule as a procedure on a graph of small steps

This part turns the chain rule into a routine that can be carried out without cleverness: break the expression into small steps, draw them as a graph, run the values forward, write one local derivative on each arrow, and multiply along the path. It then does one two-step and one three-step composition entirely by hand, checks them three ways, and finishes with domains and units.

A **computation graph** is a drawing of a calculation: one node for the input, one node for each intermediate result, one node for the output, and an arrow from each quantity to the quantity computed from it. A **local derivative** is the derivative of one node with respect to the node directly before it.

#### Idea 1: the procedure

**Say it aloud.** Read `F′(x) = 4(3x²−1)³(6x)` as "F prime of x equals four times the quantity three x squared minus one, cubed, times six x". By meaning: "the outer power rule, evaluated at the inner quantity, times the derivative of the inner quantity". In the notation with intermediate names, read `dF/dx = (dF/du)·(du/dx)` as "d F d x equals d F d u times d u d x": "the rate of F with respect to x is the rate of F with respect to u, times the rate of u with respect to x". Do not justify it by "the du's cancel"; they are not numbers. The justification is the proof in the previous section.

**How to think about it.** Five questions, in this order, for any composition.

1. *What are the steps?* Read the expression the way a calculator would evaluate it, innermost operation first, and give every intermediate result a name.
2. *What is the value at every node, for the given input?* Compute forward, left to right. This is the **forward pass**.
3. *What is the local derivative on every arrow?* Differentiate each step with respect to the quantity directly before it, using a rule that is already proved, and evaluate it at the value from the forward pass.
4. *What is the product along the path?* Multiply the numbers on the arrows from the input to the output.
5. *Does a second route agree?* A difference quotient at a small step, an expansion, or a symbolic tool.

**By hand, every step.** `F(x) = (3x² − 1)⁴` at `x = 1`. First with two steps, as the lesson does.

1. Steps: `u = 3x² − 1` (inner), `F = u⁴` (outer).
2. Forward pass: `u = 3·1 − 1 = 2`. `F = 2⁴ = 16`.
3. Local derivative of the inner step: `du/dx = 6x`. (Constant multiple and power rule for `3x²`; the constant −1 contributes 0.) At `x = 1` it is 6.
4. Local derivative of the outer step: `dF/du = 4u³`. (Power rule, `n = 4`.) At `u = 2` it is `4·8 = 32`.
5. Product along the path: `32·6 = 192`.
6. As a formula in `x`: `F′(x) = 4(3x² − 1)³·6x = 24x(3x² − 1)³`. At `x = 1`: `24·1·2³ = 24·8 = 192`.

Now with smaller steps: one arithmetic operation per node.

1. Steps: `s = x²`; `t = 3s`; `u = t − 1`; `F = u⁴`.
2. Forward pass at `x = 1`: `s = 1`; `t = 3`; `u = 2`; `F = 16`.
3. Local derivatives: `ds/dx = 2x = 2`; `dt/ds = 3`; `du/dt = 1`; `dF/du = 4u³ = 32`.
4. Product along the path: `2·3·1·32 = 192`.

The same answer. The finer graph needs only the simplest rules (a power, a constant multiple, an added constant), one per arrow. The coarse graph's inner derivative `6x` is the product of the first three arrows: `2x·3·1 = 6x`.

Why the product of four numbers is justified: the chain rule for two functions, applied three times. Separate the functions from their numerical outputs. Define `S(z) = z²`, `T(z) = 3z`, `U(z) = z − 1` and `P(z) = z⁴`; `z` stands for each function's own input. The node values are `s = S(x)`, `t = T(s)`, `u = U(t)` and `F(x) = P(u)`. Thus `t` as a function of `x` is `(T∘S)(x)`, with derivative `T′(S(x))S′(x)`, written on the graph as `(dt/ds)·(ds/dx)`. The next composition is `U∘T∘S`, whose derivative adds the factor `U′(t) = du/dt`. Finally `F = P∘U∘T∘S` adds `P′(u) = dF/du`. The circle composes functions, never the numerical node values. Each application needs its two functions to be differentiable at the points in question; here every step is a polynomial, differentiable everywhere.

**Picture.** Look at the top row first: the two-step graph. Each box is a node with its name or formula on the first line and its value at `x = 1` on the second. Each arrow carries the local derivative as a formula and as a number. Multiply the numbers on the arrows: `6 × 32 = 192`, printed at the right. The bottom row is the same calculation cut into four steps; its arrows carry `2`, `3`, `1` and `32`, with the same product. Conclude: differentiating a composition is a bookkeeping task. Values travel left to right; one local derivative sits on each arrow; the derivative of the output with respect to the input is the product along the path. Cutting the steps finer changes the number of arrows, not the product.

![Two computation graphs for F equals (3x squared minus 1) to the fourth at x equals 1: a two-step graph with local derivatives 6 and 32, and a four-step graph with local derivatives 2, 3, 1 and 32; both products are 192](../../figures/040_chain_graph.png)

#### Idea 2: a two-step composition, entirely by hand

**By hand, every step.** `F(x) = (2x³ + 1)²`. Find `F′(x)` and `F′(1)`.

1. Identify the last operation performed: squaring. So the outer function is `f(u) = u²` and the inner quantity is `u = 2x³ + 1`.
2. Domain: `2x³ + 1` is defined for every real `x`, and squaring accepts every real number. The domain is all real numbers.
3. Inner derivative: `(2x³)′ = 2·3x² = 6x²` (constant multiple, power rule); `(1)′ = 0`. So `du/dx = 6x²`. (Sum rule.)
4. Outer derivative, with respect to `u`: `df/du = 2u`. (Power rule, `n = 2`.)
5. Hypotheses of the chain rule: `u` is differentiable at every `x` (polynomial), and `f` is differentiable at every value of `u` (polynomial). Both hold.
6. Chain rule: `F′(x) = f′(u(x))·u′(x) = 2(2x³ + 1)·6x²`.
7. Simplify: `12x²(2x³ + 1) = 24x⁵ + 12x²`.
8. At `x = 1`. Forward pass: `u = 2 + 1 = 3`; `F = 9`. Local derivatives: `du/dx = 6·1 = 6`; `df/du = 2·3 = 6`. Product: `36`. From the formula: `24 + 12 = 36`.

Check by a different route: expand before differentiating.

1. `(2x³ + 1)² = (2x³)² + 2·(2x³)·1 + 1² = 4x⁶ + 4x³ + 1`. (Square of a sum: `(p + q)² = p² + 2pq + q²`.)
2. Term by term: `4·6x⁵ + 4·3x² + 0 = 24x⁵ + 12x²`. The same polynomial as step 7.

Check by a third route: a difference quotient with exact fractions, `h = 1/10`, symmetric about 1.

1. `F(11/10)`: `(11/10)³ = 1331/1000`; `2·1331/1000 + 1 = 3662/1000`; squared: `13410244/1000000`.
2. `F(9/10)`: `(9/10)³ = 729/1000`; `2·729/1000 + 1 = 2458/1000`; squared: `6041764/1000000`.
3. Difference: `7368480/1000000`. Divide by `2h = 2/10`: `36.8424`.
4. That is near 36 and not equal to it: a finite step. The snippet below repeats it with smaller steps.

#### Idea 3: a three-step composition, entirely by hand

**By hand, every step.** `K(x) = 1/(2x + 1)³`. Find `K′(x)` and `K′(1/2)`.

1. Steps, innermost first: `u = 2x + 1`; `v = u³`; `y = 1/v`. Name the functions `U(x) = 2x + 1`, `V(u) = u³`, `Y(v) = 1/v`. Then `K = Y∘V∘U`; the lower-case names `u`, `v` and `y` remain node values.
2. Domain: the reciprocal needs `v ≠ 0`, that is `u³ ≠ 0`, that is `u ≠ 0`, that is `x ≠ −1/2`. The domain is all real `x` except `−1/2`.
3. Local derivative of step one: `du/dx = 2`. (Affine function, lesson 039.)
4. Local derivative of step two: `dv/du = 3u²`. (Power rule, `n = 3`.)
5. Local derivative of step three: `dy/dv = −1/v²`. (Reciprocal rule with `g(v) = v`, `g′ = 1`; valid because `v ≠ 0`.)
6. Chain rule, first use: the function `W = V∘U` has `W′(x) = V′(U(x))·U′(x) = 3u²·2 = 6u²`, where `u = U(x)`.
7. Chain rule, second use: `K = Y∘W` has `K′(x) = Y′(W(x))·W′(x) = (−1/v²)·6u²`, where `v = W(x)`.
8. Substitute `v = u³`: `−6u²/u⁶ = −6/u⁴`. (Subtract exponents.)
9. Substitute `u = 2x + 1`: `K′(x) = −6/(2x + 1)⁴`, for `x ≠ −1/2`.
10. At `x = 1/2`. Forward pass: `u = 2·(1/2) + 1 = 2`; `v = 2³ = 8`; `y = 1/8`. Local derivatives: `du/dx = 2`; `dv/du = 3·4 = 12`; `dy/dv = −1/64`. Product: `2·12·(−1/64) = −24/64 = −3/8`. From the formula: `−6/2⁴ = −6/16 = −3/8`.

Check by a different route: `K(x) = (2x + 1)⁻³` is a two-step composition with outer function `u⁻³`. The negative power rule from the reciprocal section gives `−3u⁻⁴`, and the inner derivative is 2: `K′(x) = −3(2x + 1)⁻⁴·2 = −6/(2x + 1)⁴`. The same.

For three differentiable functions in general: `(Y∘V∘U)′(x) = Y′(V(U(x)))·V′(U(x))·U′(x)`. Each derivative is evaluated at the value that arrives at its step in the forward pass, and the three are multiplied.

**Picture.** Look at the boxes from left to right: `x = 1/2`, `u = 2`, `v = 8`, `y = 1/8`. Under each arrow is the rule that gives the local derivative, and on the arrow is its value: `2`, `12`, `−1/64`. The line at the bottom multiplies them: `2 × 12 × (−1/64) = −3/8`. Conclude: three steps need three local derivatives and two multiplications; the negative sign enters once, on the reciprocal arrow, and stays in the product.

![A computation graph with nodes x equals one half, u equals 2, v equals 8 and y equals one eighth, with local derivatives 2, 12 and minus one sixty-fourth on the arrows and the product minus three eighths](../../figures/040_chain_three_steps.png)

**In Python, line by line.** The snippet carries out the procedure of Idea 1 for any list of steps, then checks the result against a symmetric difference quotient and against SymPy, the symbolic algebra library used in lesson 039.

<!-- run:040-11 -->
```python
from fractions import Fraction
import sympy

def run_chain(steps, x):
    """Forward pass through the steps; return the output and the product of the local derivatives."""
    value = x
    product = Fraction(1)
    for name, function, local_derivative in steps:
        slope = local_derivative(value)          # evaluated at the value that arrives at this step
        value = function(value)
        product = product * slope
        print(f"    {name:<12} value {str(value):>5}   local derivative {str(slope):>6}   product so far {str(product):>6}")
    return value, product

def check(label, steps, x, formula):
    print(label, "at x =", x)
    value, derivative = run_chain(steps, x)
    def whole(t):
        for _, function, _ in steps:
            t = function(t)
        return t
    h = Fraction(1, 1000)
    central = (whole(x + h) - whole(x - h)) / (2 * h)
    symbol = sympy.Symbol("x")
    symbolic = sympy.diff(formula(symbol), symbol).subs(symbol, sympy.Rational(x.numerator, x.denominator))
    print(f"    chain product {derivative} = {float(derivative):.6f};  central difference, h = 1/1000: {float(central):.6f};  SymPy: {symbolic}")

check("F = (3x^2 - 1)^4, two steps",
      [("u = 3x^2 - 1", lambda x: 3 * x * x - 1, lambda x: 6 * x),
       ("F = u^4", lambda u: u ** 4, lambda u: 4 * u ** 3)],
      Fraction(1), lambda x: (3 * x ** 2 - 1) ** 4)
check("F = (3x^2 - 1)^4, four steps",
      [("s = x^2", lambda x: x * x, lambda x: 2 * x),
       ("t = 3s", lambda s: 3 * s, lambda s: Fraction(3)),
       ("u = t - 1", lambda t: t - 1, lambda t: Fraction(1)),
       ("F = u^4", lambda u: u ** 4, lambda u: 4 * u ** 3)],
      Fraction(1), lambda x: (3 * x ** 2 - 1) ** 4)
check("F = (2x^3 + 1)^2, two steps",
      [("u = 2x^3 + 1", lambda x: 2 * x ** 3 + 1, lambda x: 6 * x * x),
       ("F = u^2", lambda u: u * u, lambda u: 2 * u)],
      Fraction(1), lambda x: (2 * x ** 3 + 1) ** 2)
check("K = 1/(2x + 1)^3, three steps",
      [("u = 2x + 1", lambda x: 2 * x + 1, lambda x: Fraction(2)),
       ("v = u^3", lambda u: u ** 3, lambda u: 3 * u * u),
       ("y = 1/v", lambda v: 1 / v, lambda v: -1 / (v * v))],
      Fraction(1, 2), lambda x: 1 / (2 * x + 1) ** 3)
```
<!-- out:040-11 -->
```text
F = (3x^2 - 1)^4, two steps at x = 1
    u = 3x^2 - 1 value     2   local derivative      6   product so far      6
    F = u^4      value    16   local derivative     32   product so far    192
    chain product 192 = 192.000000;  central difference, h = 1/1000: 192.002592;  SymPy: 192
F = (3x^2 - 1)^4, four steps at x = 1
    s = x^2      value     1   local derivative      2   product so far      2
    t = 3s       value     3   local derivative      3   product so far      6
    u = t - 1    value     2   local derivative      1   product so far      6
    F = u^4      value    16   local derivative     32   product so far    192
    chain product 192 = 192.000000;  central difference, h = 1/1000: 192.002592;  SymPy: 192
F = (2x^3 + 1)^2, two steps at x = 1
    u = 2x^3 + 1 value     3   local derivative      6   product so far      6
    F = u^2      value     9   local derivative      6   product so far     36
    chain product 36 = 36.000000;  central difference, h = 1/1000: 36.000084;  SymPy: 36
K = 1/(2x + 1)^3, three steps at x = 1/2
    u = 2x + 1   value     2   local derivative      2   product so far      2
    v = u^3      value     8   local derivative     12   product so far     24
    y = 1/v      value   1/8   local derivative  -1/64   product so far   -3/8
    chain product -3/8 = -0.375000;  central difference, h = 1/1000: -0.375001;  SymPy: -3/8

```

- `def run_chain(steps, x)` receives a list of steps and an input. Each step is a tuple of three things: a label, the function for that step, and the function that gives its local derivative.
- `value = x` starts the forward pass at the input; `product = Fraction(1)` starts the running product at 1, the number that changes nothing under multiplication.
- Inside the loop, `slope = local_derivative(value)` evaluates the local derivative at the value that arrives at this step. This line must come before `value = function(value)`, which replaces the arriving value by the step's output. Say: "the slope is the local derivative at the incoming value; then the value moves forward".
- `product = product * slope` multiplies the new local derivative into the running product.
- The `print` shows the node's value, the arrow's local derivative and the product so far.
- `def check(...)` runs the chain and then computes two independent answers. The inner function `whole(t)` applies all the steps in order, so `whole` is the composed function. `central` is the symmetric difference quotient with `h = 1/1000`, exact because everything is a `Fraction`.
- `sympy.Symbol("x")` creates a symbol; `formula(symbol)` builds the expression in that symbol; `sympy.diff(..., symbol)` differentiates it symbolically; `.subs(symbol, sympy.Rational(...))` substitutes the exact input. `sympy.Rational` is SymPy's exact fraction.
- The four `check` calls are the lesson's `F` in two and in four steps, the two-step example and the three-step example.

Read the output. For `(3x² − 1)⁴`, both graphs end with product 192; the central difference prints `192.002592` and SymPy prints `192`. For `(2x³ + 1)²` the product is 36, the central difference `36.000084`, SymPy `36`. For `1/(2x + 1)³` the local derivatives are `2`, `12`, `−1/64`, the product is `−3/8 = −0.375`, the central difference is `−0.375001`, and SymPy prints `-3/8`. The chain product and SymPy agree exactly at these points. For these functions, inputs and step, the central differences are close but unequal to the derivatives. A finite difference can equal a derivative exactly: for `p(x) = x²` and `h ≠ 0`, `[(c+h)² − (c−h)²]/(2h) = 4ch/(2h) = 2c = p′(c)`. The quadratic loss in `w2` in Problem 6 gives another exact match.

#### Idea 4: the product can be accumulated from either end

**How to think about it.** A product of several numbers can be multiplied in any grouping. Two groupings have names and different uses.

- *From the input side.* Keep, at each node, the derivative of that node with respect to the input `x`. Moving one step forward multiplies it by the next local derivative. This is what `run_chain` did. It is called **forward mode**.
- *From the output side.* Keep, at each node, the derivative of the final output with respect to that node. Start at the output with 1 (the output changes by 1 per unit of itself). Moving one step backward multiplies by the local derivative of the arrow being crossed. It is called **reverse mode**, and for neural networks it is called **backpropagation**.

For a single chain both give the same number. The reverse order matters when one output (a loss) depends on very many inputs (the parameters): one backward sweep gives the derivative of the output with respect to every node at once. Lesson [046](046_multivariable_chain_rule_and_reverse_mode.md) develops this with several variables.

**By hand, every step.** `F = (3x² − 1)⁴` in four steps at `x = 1`, with local derivatives `2, 3, 1, 32`.

Forward, keeping "derivative of this node with respect to `x`":

1. `ds/dx = 2`.
2. `dt/dx = (dt/ds)·(ds/dx) = 3·2 = 6`.
3. `du/dx = (du/dt)·(dt/dx) = 1·6 = 6`.
4. `dF/dx = (dF/du)·(du/dx) = 32·6 = 192`.

Backward, keeping "derivative of `F` with respect to this node":

1. `dF/dF = 1`.
2. `dF/du = 1·32 = 32`.
3. `dF/dt = (dF/du)·(du/dt) = 32·1 = 32`.
4. `dF/ds = (dF/dt)·(dt/ds) = 32·3 = 96`.
5. `dF/dx = (dF/ds)·(ds/dx) = 96·2 = 192`.

The intermediate numbers differ (`2, 6, 6, 192` against `1, 32, 32, 96, 192`) and each has its own meaning. `dF/dt = 32` says: if the node `t` alone were nudged by a small amount, `F` would change by 32 times that amount.

<!-- run:040-12 -->
```python
from fractions import Fraction

names = ["x", "s = x^2", "t = 3s", "u = t - 1", "F = u^4"]
functions = [lambda x: x * x, lambda s: 3 * s, lambda t: t - 1, lambda u: u ** 4]
locals_ = [lambda x: 2 * x, lambda s: Fraction(3), lambda t: Fraction(1), lambda u: 4 * u ** 3]

values = [Fraction(1)]
for function in functions:
    values.append(function(values[-1]))
slopes = [local(value) for local, value in zip(locals_, values)]
print("values:           ", dict(zip(names, map(str, values))))
print("local derivatives:", list(map(str, slopes)))

forward = [Fraction(1)]
for slope in slopes:
    forward.append(forward[-1] * slope)
print("forward  (d node / d x):", dict(zip(names, map(str, forward))))

backward = [Fraction(1)]
for slope in reversed(slopes):
    backward.append(backward[-1] * slope)
backward.reverse()
print("backward (d F / d node):", dict(zip(names, map(str, backward))))

h = Fraction(1, 1000)
nudged_t = values[2] + h
print("nudge t alone by 1/1000: F changes by", float(((nudged_t - 1) ** 4 - values[4]) / h), "per unit; backward value at t:", backward[2])
```
<!-- out:040-12 -->
```text
values:            {'x': '1', 's = x^2': '1', 't = 3s': '3', 'u = t - 1': '2', 'F = u^4': '16'}
local derivatives: ['2', '3', '1', '32']
forward  (d node / d x): {'x': '1', 's = x^2': '2', 't = 3s': '6', 'u = t - 1': '6', 'F = u^4': '192'}
backward (d F / d node): {'x': '192', 's = x^2': '96', 't = 3s': '32', 'u = t - 1': '32', 'F = u^4': '1'}
nudge t alone by 1/1000: F changes by 32.024008001 per unit; backward value at t: 32

```

Line by line: `values` starts with the input and each pass of the first loop appends the next node's value (`values[-1]` is the last entry). `slopes` evaluates each local derivative at the value before its arrow. `zip(locals_, values)` pairs the two lists entry by entry, and `zip` stops at the end of the shorter list: `locals_` has 4 entries (one per arrow) and `values` has 5 (one per node), so the last value, `F = 16`, is left unpaired. That is intended: the output node has no arrow leaving it, so no local derivative is evaluated there. `forward` starts at 1 (`dx/dx = 1`) and multiplies in the slopes from first to last. `backward` starts at 1 (`dF/dF = 1`), multiplies in the slopes from last to first (`reversed`), and is then reversed so that its entries line up with the node names. The final lines test the meaning of one backward entry: change the node `t` alone, recompute only the steps after it, and form a difference quotient.

Read the output: the forward list is `1, 2, 6, 6, 192`, the backward list is `192, 96, 32, 32, 1`, and both contain `192` as the derivative of `F` with respect to `x`. Nudging `t` alone changes `F` at a rate of about `32.024`, beside the backward value 32.

#### Idea 5: the same formula with different domains, and units

**By hand, every step.** `G(x) = 1/(x² + 1)` and `H(x) = 1/(x² − 1)`.

1. For `G`: the denominator is `g(x) = x² + 1`. Since `x² ≥ 0` for every real `x`, `g(x) ≥ 1 > 0`. The denominator is never zero. The domain is all real numbers.
2. `g′(x) = 2x`. Reciprocal rule: `G′(x) = −2x/(x² + 1)²`, valid at every real `x`.
3. For `H`: the denominator is `x² − 1 = (x − 1)(x + 1)`, zero at `x = 1` and `x = −1`. The domain excludes both.
4. Its derivative is `2x` again. Reciprocal rule: `H′(x) = −2x/(x² − 1)²`, valid for `x ≠ ±1`.
5. Compare at `x = 2`: `G′(2) = −4/25` and `H′(2) = −4/9`. At `x = 1`: `G′(1) = −2/4 = −1/2`, and `H′(1)` does not exist, because `H(1)` does not exist.

The two formulas differ by one sign inside the bracket. The domains differ by two points. A derivative formula is always read together with the domain of the function it came from.

Units. Let `u(t)` be a position in metres at time `t` in seconds, and `f(u)` an energy in joules at position `u`. Then `u′` is in metres per second and `f′` is in joules per metre.

1. Suppose `u′ = 2 m/s` and `f′ = 5 J/m` at the moment and place in question.
2. Chain rule: `(f∘u)′ = f′·u′ = (5 J/m)·(2 m/s)`.
3. Multiply the numbers: 10. Multiply the units: `(J/m)·(m/s) = J/s`. The metres cancel.
4. The composite rate is 10 joules per second.
5. Check with a small step: in `0.1 s` the position changes by about `2·0.1 = 0.2 m`, and the energy by about `5·0.2 = 1 J`. One joule in a tenth of a second is 10 joules per second.

If the inner factor were left out, the answer "5" would have units joules per metre: an energy rate with respect to position, not time. The units reveal the missing factor.

**Common mistake.** The wrong move is to stop after the outer derivative: `d/dx (3x² − 1)⁴ = 4(3x² − 1)³`. That is `dF/du`, the rate with respect to the inner quantity.

<!-- run:040-13 -->
```python
from fractions import Fraction

def F(x):
    return (3 * x * x - 1) ** 4

print("    x   outer only   outer times inner   central difference (h = 1/1000)")
for x in [Fraction(1), Fraction(1, 2), Fraction(1, 6), Fraction(0)]:
    outer_only = 4 * (3 * x * x - 1) ** 3
    full = outer_only * 6 * x
    h = Fraction(1, 1000)
    central = (F(x + h) - F(x - h)) / (2 * h)
    print(f"{str(x):>5}  {float(outer_only):>11.6f}  {float(full):>18.6f}  {float(central):>19.6f}")
```
<!-- out:040-13 -->
```text
    x   outer only   outer times inner   central difference (h = 1/1000)
    1    32.000000          192.000000           192.002592
  1/2    -0.062500           -0.187500            -0.187520
  1/6    -3.081019           -3.081019            -3.080992
    0    -4.000000            0.000000             0.000000

```

At `x = 1` the outer-only value is 32 and the true derivative is 192: wrong by the factor `6x = 6`. At `x = 1/2` the two differ by the factor 3. At `x = 0` the true derivative is 0 and the outer-only value is −4. At `x = 1/6` the two columns agree, because there `6x = 1`: a check at that one point would pass the wrong formula. How to notice the mistake: the units (the answer is a rate with respect to `u`), or a difference quotient at two or three points that are not special. The repair: write the intermediate name `u` on paper, and after differentiating with respect to `u`, ask "and how fast does `u` move with `x`?".

**Why a researcher cares.** This procedure is backpropagation in one variable. [Chapter 3, section 3.8](../../../tutorial/03_neural_networks_from_zero.md) of the main tutorial carries it out for a tiny network "really, every number": a forward pass that records each value, then local derivatives multiplied from the loss backward. [Chapter 15, section 15.1](../../../tutorial/15_backprop_by_hand.md) scales it to a Transformer: every module has a `forward` that computes its output and caches what the derivative needs, and a `backward` that receives the derivative of the loss with respect to its output and returns the derivative with respect to its input, which is one multiplication by a local derivative. In [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py) the smallest example is `ReLU.backward`, line 169: `return dy * self.mask`. The incoming `dy` is the derivative of the loss with respect to the output of this step. ReLU is `R(x) = max(0, x)`. Its derivative is 1 for `x > 0` and 0 for `x < 0`, so away from zero `self.mask` is the local derivative and the product is the derivative of the loss with respect to the input. At zero, `[R(h) − R(0)]/h` is 0 for `h < 0` and 1 for `h > 0`; the two limits disagree, so no derivative exists there. The code chooses a backward value of 0 at zero because `x > 0` is false. This choice does not satisfy the ordinary chain rule's differentiability hypothesis at that point. Software libraries automate exactly this bookkeeping. A researcher who can draw the graph and multiply along it by hand can debug the cases in which the library's answer is surprising, and can derive the backward pass of a new layer before writing it.

## Python checks are finite observations

The following independent block compares the product-rule value at x=2 with symmetric finite differences. Predict the numbers using the expanded cubic before running it.

```python
def product(value):
    return (value**2 + 1) * (3 * value - 2)

center = 2.0
analytic = 9 * center**2 - 4 * center + 3
print(analytic)
for step in (0.25, 0.125):
    estimate = (product(center + step) - product(center - step)) / (2 * step)
    print(estimate)
```

Expect `31.0`, `31.1875`, and `31.046875`. Expanding the numerator shows that this cubic's central difference equals its derivative plus `3 step²`. The finite estimates therefore need not exactly equal 31, even with correctly implemented differentiation. These particular binary fractions are represented exactly in the small calculations. Smaller arbitrary steps can eventually suffer floating-point cancellation; an execution check supplements rather than replaces the derivation.

### Step by step: what a numerical check shows, and what it cannot show

This part reads the lesson's code block line by line, derives by hand the exact amount by which its estimates miss, explains why these particular float results are exact, and separates two claims: "these two numbers agree at this input" and "these two functions are equal".

The quotient in the block is the **central difference** (the symmetric quotient of lesson 039): `[p(c + s) − p(c − s)]/(2s)`, where `s` is a positive step.

#### Idea 1: what the block computes

**Say it aloud.** Read `(product(center + step) - product(center - step)) / (2 * step)` as "product of centre plus step, minus product of centre minus step, all divided by two times step". By meaning: "the slope of the secant line through the two graph points one step to the right and one step to the left of the centre".

**How to think about it.**

1. *What kind of object is `analytic`?* One number: the value at 2 of the derivative formula `9x² − 4x + 3` that was proved with the product rule.
2. *What kind of object is `estimate`?* One number for each step: a difference quotient. It is not a derivative.
3. *What would agreement show?* That the formula's value at 2 is consistent with the function's behaviour near 2. It would not show that the formula is right at other inputs.
4. *How close should they be?* That can be computed in advance, and it is the next idea. A check is informative only when you know how large a disagreement to expect.

**By hand, every step.** The line-by-line reading of the lesson's block (the block itself is above, unchanged).

1. `def product(value): return (value**2 + 1) * (3 * value - 2)` defines `p`. After it, the name `product` holds a function.
2. `center = 2.0` binds the base point as a float.
3. `analytic = 9 * center**2 - 4 * center + 3` evaluates the derivative formula: `9·4 − 8 + 3 = 31.0`.
4. `print(analytic)` writes `31.0`.
5. `for step in (0.25, 0.125):` runs the next two lines twice, with `step` equal to one quarter and then one eighth.
6. `estimate = (product(center + step) - product(center - step)) / (2 * step)` forms the central difference.
7. `print(estimate)` writes `31.1875` and then `31.046875`.

Now those two numbers by hand, for `step = 1/4`.

1. `p(9/4)`: `(9/4)² + 1 = 81/16 + 16/16 = 97/16`. `3·(9/4) − 2 = 27/4 − 8/4 = 19/4`. Product: `(97·19)/(16·4) = 1843/64`.
2. `p(7/4)`: `(7/4)² + 1 = 49/16 + 16/16 = 65/16`. `3·(7/4) − 2 = 21/4 − 8/4 = 13/4`. Product: `(65·13)/64 = 845/64`.
3. Difference: `1843/64 − 845/64 = 998/64`.
4. Divide by `2·step = 1/2`: `998/32 = 499/16`.
5. As a decimal: `499/16 = 31 + 3/16 = 31.1875`.

#### Idea 2: the exact error of the central difference for this cubic

**Say it aloud.** "This cubic's central difference equals its derivative plus three step squared" reads in symbols `[p(c+s) − p(c−s)]/(2s) = p′(c) + 3s²`, "the central difference of p at c with step s equals p prime of c plus three s squared".

**By hand, every step.** Use the expanded form `p(x) = 3x³ − 2x² + 3x − 2` and treat each power separately.

1. Cubes: `(c + s)³ = c³ + 3c²s + 3cs² + s³` and `(c − s)³ = c³ − 3c²s + 3cs² − s³`. (The second is the first with `−s` in place of `s`: odd powers of `s` change sign.)
2. Subtract: `(c + s)³ − (c − s)³ = 6c²s + 2s³`. (The terms `c³` and `3cs²` cancel; the others double.)
3. Squares: `(c + s)² − (c − s)² = (c² + 2cs + s²) − (c² − 2cs + s²) = 4cs`.
4. First powers: `(c + s) − (c − s) = 2s`.
5. Constants: `−2 − (−2) = 0`.
6. Combine with the coefficients `3, −2, 3`: `p(c+s) − p(c−s) = 3(6c²s + 2s³) − 2(4cs) + 3(2s) = 18c²s + 6s³ − 8cs + 6s`.
7. Divide by `2s`: `9c² + 3s² − 4c + 3`.
8. Recognise `9c² − 4c + 3 = p′(c)`. So the central difference is `p′(c) + 3s²`, exactly, for every `c` and every `s ≠ 0`.

At `c = 2`: `31 + 3s²`. With `s = 1/4`: `31 + 3/16 = 31.1875`. With `s = 1/8`: `31 + 3/64 = 31.046875`. These are the lesson's two numbers. Halving the step divides the error by four: `3/16` to `3/64`. On log–log axes this error has slope 2. (A log–log plot, from lesson 039, puts the base-ten logarithm of the step across and the base-ten logarithm of the error up. Take `log₁₀` of `error = 3s²`: `log₁₀(error) = log₁₀ 3 + log₁₀(s²) = log₁₀ 3 + 2·log₁₀ s`, by the product law and the power law of logarithms from lesson 014. That is a straight line in `log₁₀ s` with slope 2.)

The error has no term proportional to `s`. That is the general advantage of the central difference: in step 2 the even powers of `s` cancelled. The one-sided quotient `[p(c+s) − p(c)]/s` keeps them and has an error proportional to `s`.

#### Idea 3: why these float results are exact, and when floats stop being exact

**How to think about it.** A float is a binary fraction with 53 binary digits (lesson 039). `0.25 = 1/4` and `0.125 = 1/8` are binary fractions, so they are stored exactly; so are `2.25`, `1.75`, `2.125` and `1.875`. Every intermediate result in the block is a fraction whose denominator is a small power of two and whose numerator is a small integer (for example `1843/64`), so each one fits in 53 binary digits and no operation rounds. The printed `31.1875` is exactly `499/16`. A step such as `0.1` is not a binary fraction; it is stored as the nearest one, and from then on small rounding errors appear. With a very small step the rounding error, divided by the tiny `2s`, grows and takes over, as lesson 039 measured.

**In Python, line by line.**

<!-- run:040-14 -->
```python
from fractions import Fraction

def product(value):
    return (value ** 2 + 1) * (3 * value - 2)

def central(center, step):
    return (product(center + step) - product(center - step)) / (2 * step)

print("exact fractions: central difference, and its error against 3*step^2")
for step in [Fraction(1, 4), Fraction(1, 8), Fraction(1, 10), Fraction(1, 1000)]:
    estimate = central(Fraction(2), step)
    print(f"  step {str(step):>6}: estimate {str(estimate):>16}, error {str(estimate - 31):>9}, 3*step^2 {str(3 * step ** 2):>9}")

print("floats")
for step in [0.25, 0.125, 0.1, 1e-3, 1e-6, 1e-9, 1e-12]:
    estimate = central(2.0, step)
    print(f"  step {step:>6}: estimate {estimate!r:>20}, error {estimate - 31.0:>10.3e}, 3*step^2 {3 * step ** 2:>9.3e}")
print("float result equals the exact fraction for step 0.25:", central(2.0, 0.25) == Fraction(499, 16))
```
<!-- out:040-14 -->
```text
exact fractions: central difference, and its error against 3*step^2
  step    1/4: estimate           499/16, error      3/16, 3*step^2      3/16
  step    1/8: estimate          1987/64, error      3/64, 3*step^2      3/64
  step   1/10: estimate         3103/100, error     3/100, 3*step^2     3/100
  step 1/1000: estimate 31000003/1000000, error 3/1000000, 3*step^2 3/1000000
floats
  step   0.25: estimate              31.1875, error  1.875e-01, 3*step^2 1.875e-01
  step  0.125: estimate            31.046875, error  4.688e-02, 3*step^2 4.688e-02
  step    0.1: estimate    31.03000000000005, error  3.000e-02, 3*step^2 3.000e-02
  step  0.001: estimate   31.000002999997278, error  3.000e-06, 3*step^2 3.000e-06
  step  1e-06: estimate   30.999999999892225, error -1.078e-10, 3*step^2 3.000e-12
  step  1e-09: estimate   31.000002564951497, error  2.565e-06, 3*step^2 3.000e-18
  step  1e-12: estimate    31.00275591805257, error  2.756e-03, 3*step^2 3.000e-24
float result equals the exact fraction for step 0.25: True

```

- `product` is the lesson's function; `central` is the central difference written once as a function of the centre and the step.
- The first loop uses `Fraction` steps. `estimate - 31` is the exact error and `3 * step ** 2` is the predicted error.
- The second loop repeats the computation with floats, for the two binary steps, then `0.1`, then smaller and smaller steps. `!r` prints the float with all the digits needed to identify it; `:>10.3e` prints the error in scientific notation.
- The last line compares a float with an exact fraction. Python can compare them exactly: `True` means the float holds precisely `499/16`.

Read the exact block: the error equals `3·step²` in every row (`3/16`, `3/64`, `3/100`, `3/1000000`). Read the float block. For `0.25` and `0.125` the estimates are `31.1875` and `31.046875`, exact. For `0.1` the estimate is `31.03000000000005`: the error `3.000e-02` is right to many digits, with rounding visible in the last places. For `1e-3` the error is `3.000e-06`, still the predicted `3·step²`. For `1e-6` the predicted error is `3e-12` and the observed error is about `−1.08e-10`: smaller than at `1e-3`, but about 36 times the prediction (`1.078e-10/3e-12 ≈ 35.9`), so rounding now dominates and the error no longer follows `3·step²`. This is near the best step; below it the error grows. For `1e-9` the error is `2.565e-06`, and for `1e-12` it is `2.756e-03`: a smaller step, a worse answer.

**Picture.** Look first at the grey dashed line: it is the predicted error `3·step²`, a straight line of slope 2 on these logarithmic axes. The horizontal axis is the step, smaller to the left; the vertical axis is the absolute error of the central difference of `p` at 2, computed in floats. From the right edge down to a step near `3 × 10⁻⁵`, the blue circles sit on the dashed line: there the error is **truncation error**, the gap between the finite difference and the derivative that exists even in exact arithmetic because the step is not zero (lesson 039's name for it), and here it is known exactly, `3·step²`. Around `10⁻⁵` the circles pull above the line while still falling, to their lowest point at `10⁻⁶` (the error `−1.078e-10` in the table). To the left of `10⁻⁶` they climb: **rounding error**, the error from storing each float to 53 binary digits, divided by the tiny `2·step`, grows as the step shrinks. The two steps of the lesson's block, `0.25` and `0.125`, are marked with orange squares at the far right. Conclude: the block's estimates miss 31 by a known amount, for a known reason; and a check with a much smaller step would miss by an unpredictable amount, for a different reason.

![Log-log plot of the error of the central difference of p at 2 against the step: the points follow the line 3 times step squared for larger steps and rise because of rounding for very small steps](../../figures/040_central_error.png)

#### Idea 4: an identity between functions against a check at one point

**Say it aloud.** "Distinguish an identity between derivative functions from a numerical check at a selected point" reads by meaning: "the product rule proves p prime of x equals nine x squared minus four x plus three for every real x; the program observes that two numbers are close at x equals two".

**How to think about it.** An **identity** between two functions says their values are equal at every input in a stated domain; it needs a proof. A check compares two numbers at one input. A wrong formula can pass a check at one input by coincidence. Two different polynomials can agree at a few points and still be different polynomials. Finitely many numerical checks do not by themselves prove an identity on an infinite domain. Additional structure can make finitely many exact checks sufficient. For example, suppose both functions are known to be polynomials of degree at most two, and their values agree exactly at 0, 1 and 2.

1. Their difference has the form `Ax² + Bx + C`.
2. Equality at 0 gives `C = 0`.
3. Equality at 1 then gives `A + B = 0`; equality at 2 gives `4A + 2B = 0`.
4. Subtract twice `A + B = 0` from `4A + 2B = 0`: `2A = 0`, so `A = 0`. Then `B = 0` and `C = 0`.
5. The difference is zero for every real input, which proves the identity. This argument needs both the known degree bound and exact equality; approximate agreement with finite differences supplies neither by itself.

**Common mistake.** The wrong move is to accept a derivative formula because it passed a check at one input. Here is a wrong formula for `p′` that passes at `x = 2`:

<!-- run:040-15 -->
```python
from fractions import Fraction

def product(value):
    return (value ** 2 + 1) * (3 * value - 2)

def right_formula(x):
    return 9 * x * x - 4 * x + 3

def wrong_formula(x):
    return 8 * x * x - 4 * x + 7

step = Fraction(1, 1000)
print("   x  right formula  wrong formula  central difference")
for x in [Fraction(2), Fraction(1), Fraction(0), Fraction(-3)]:
    central = (product(x + step) - product(x - step)) / (2 * step)
    print(f"{str(x):>4}  {str(right_formula(x)):>13}  {str(wrong_formula(x)):>13}  {float(central):>18.6f}")
```
<!-- out:040-15 -->
```text
   x  right formula  wrong formula  central difference
   2             31             31           31.000003
   1              8             11            8.000003
   0              3              7            3.000003
  -3             96             91           96.000003

```

At `x = 2` both formulas give 31, and the central difference is `31.000003`. At `x = 1` the wrong formula gives 11 against 8; at `x = 0`, 7 against 3; at `x = −3`, 91 against 96. The wrong formula differs from the right one by `4 − x²`, which is zero at `x = 2` and at `x = −2` and nowhere else. How to notice the mistake: only one input was tested, and it was a round number. The repair: test at several inputs that were not chosen for convenience, and keep the derivation, which is what covers every input.

**Why a researcher cares.** A gradient check is the evidence that a backward pass is right, and it is finite evidence. [Chapter 15, section 15.10](../../../tutorial/15_backprop_by_hand.md) handles both issues of this section. It states the expected size of the disagreement before looking ("A correct implementation gives 10⁻¹⁰ to 10⁻⁷"), and when the whole-model check shows `2·10⁻⁷` it explains that number as truncation error by changing the step and watching the error scale with its square. And it does not test one number: the whole-model check visits 1,240 parameters "one by one", at random inputs. The comparison is done by `rel_error` in [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), line 473. A researcher who treats a passing check at one convenient point as proof will ship the formula that is right only at that point.

## Mental model

A compound expression has a dependency structure. Sums add sensitivities, products combine two changing factors, reciprocals account for an inverse scale, and composition multiplies rates along successive dependencies. The picture of canceling differential symbols can suggest the chain rule but cannot justify division by a zero inner increment. The local remainder proof is what covers that case.

## Speaking the language

Say “differentiate with respect to x,” naming the independent variable. Read `(f/g)′=(f′g−fg′)/g²` as a rule on points where the denominator is nonzero. Read `f′(u(c))` as “the derivative of the outer function evaluated at the inner function's output.” Distinguish a derivative function from its value at one point.

## Translation practice

“The rate of the squared intermediate output” becomes `d[u(x)²]/dx=2u(x)u′(x)`, then a Python expression `2 * inner_value * inner_derivative` when those quantities have been evaluated at the same x. Repair “differentiate each factor and multiply”: the product rule contains a sum of two contributions. Repair “canceling the denominator makes the original domain all real”: cancellations preserve equivalence only on the original allowed inputs.

## Exercises

1. Derive the derivative of `5x³−2x²+4x−9` using the proved rules.
2. Differentiate `(x²−3)(x³+1)` in factored and expanded forms; check agreement.
3. Differentiate `(2x+1)/(x−2)` and state the domain.
4. Differentiate `(x²+2)^3` and name the inner and outer derivatives.
5. Differentiate `x^(-3)` and state why x=0 remains excluded.
6. For `(x²−4)/(x−2)`, find its derivative and explain whether that original derivative is defined at two.
7. Explain the chain-rule proof when `u(c+h)=u(c)` on some nonzero increments. Which quotient is never formed?
8. A position u(t) has rate three meters per second, and energy changes with position at four joules per meter. Give the composite rate and its units.
9. At x=1, compare the actual derivative of x·x with the incorrect product of individual derivatives. Why is this a useful counterexample?

## Worked solutions

1. `15x²−4x+4`. Each term has its own derivative, and the constant −9 contributes zero. This holds for all real x.
2. `2x(x³+1)+3x²(x²−3)=5x⁴−9x²+2x`. Expanding the original gives `x⁵−3x³+x²−3`, whose termwise polynomial derivative agrees.
3. `[2(x−2)−(2x+1)]/(x−2)²=−5/(x−2)²`, for x≠2. The original denominator must be nonzero before applying the rule.
4. Inner derivative 2x; outer derivative 3u². Their product is `6x(x²+2)²`, defined for every real x.
5. `−3x^(-4)=−3/x⁴` for x≠0. The reciprocal defining x⁻³ is already undefined at zero.
6. The function equals x+2 for x≠2, so its derivative is one on that domain. It has no derivative at two as originally defined. An extension assigning four there is a different function.
7. The remainder factor ε is defined at zero, so the proof uses `δ(h)/h` but never divides by δ(h). A zero inner increment then simply contributes zero to the exact quotient identity.
8. Twelve joules per second. The meter unit cancels between the outer rate and the inner rate, matching a change in energy per time.
9. The actual derivative is two at x=1; the guessed product is `1×1=1`. One allowed input with unequal results refutes the proposed universal rule.

## Checkpoint

Differentiate `F(x)=[(x²+1)/(x−1)]²` with its original domain. With r denoting the quotient, `F′=2r r′`, so the result is `2(x²+1)(x²−2x−1)/(x−1)³`, for x≠1. Explain every factor, identify where each rule's hypotheses are used, and distinguish a check at x=2 from the proof across the domain.

[Previous lesson](039_derivatives_as_local_linear_maps.md) · [Next lesson](041_elementary_and_inverse_derivatives.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever you differentiate an expression by rule, or read a derivative that someone else derived.

1. **With respect to which variable, and what is constant?** Name the differentiation variable. Ask of every other symbol whether it changes when that variable changes.
2. **What is the structure?** Read the expression from the outside in: is the last operation a sum, a product, a quotient or a composition? That decides the first rule. Then repeat inside each part.
3. **What is the domain?** Mark every input excluded by a zero denominator, before and after simplifying. The derivative lives on that domain or a smaller one.
4. **Does each rule's hypothesis hold at this point?** Each function differentiable where it is used; the denominator nonzero; the outer function differentiable at the inner function's output.
5. **Where is each derivative evaluated?** In a composition, the outer derivative is evaluated at the inner value. Write the intermediate values down.
6. **Can I draw it?** A graph of small steps, the value at every node, a local derivative on every arrow. Multiply along each path; add over paths.
7. **Do the units come out right?** The product of the local rates must have the units of "output per input".
8. **Does a second route agree?** Expand and differentiate term by term; a difference quotient at two or three inputs that are not special; a symbolic tool. Know in advance how large a disagreement to expect.
9. **Is this a proof for all inputs or a check at some?** Keep the two kinds of evidence apart when you report.

### Where this lives in real systems

Each pointer below was checked by opening the file.

- **The chain rule as the plan of a whole program.** [Chapter 15, section 15.1](../../../tutorial/15_backprop_by_hand.md): every module has `forward` and `backward`; "run every `forward` left to right, run every `backward` right to left, feeding each one's return value to the next. That is the chain rule …, one link per module."
- **One multiplication by a local derivative.** [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), line 169: `return dy * self.mask` (ReLU: derivative 1 for positive input, 0 for negative input; at zero no derivative exists and the code chooses backward value 0). Line 155: `return dy @ self.params["W"].T` (linear layer: the local derivative is the weight matrix).
- **The product rule's "other factor as multiplier".** The same file, line 152: `self.grads["W"] += X.T @ dY`. The gradient for the weights is built from the stored input `X`.
- **Sums over paths.** [Chapter 15, section 15.2](../../../tutorial/15_backprop_by_hand.md), rule 1: "`backward` adds into `grads` with `+=`", because a quantity that is used twice receives the sum of two contributions; section 15.8 (i) applies it to a residual connection `y = x + f(x)`.
- **A quotient with a guarded denominator.** The same code file, line 187: `self.rstd = 1.0 / np.sqrt(var + self.eps)`; [Chapter 15, section 15.5](../../../tutorial/15_backprop_by_hand.md) differentiates the quotient.
- **The numerical check and its scope.** The same code file, lines 457 to 470 (`numerical_gradient`, central differences) and line 473 (`rel_error`); [Chapter 15, section 15.10](../../../tutorial/15_backprop_by_hand.md).
- **The same rule at a gentler pace.** [Chapter 2, section 2.10](../../../tutorial/02_math_from_zero.md), "The chain rule: the engine of deep learning", with the worked example `y = (3x + 1)²` at `x = 2`; [Chapter 3, section 3.8](../../../tutorial/03_neural_networks_from_zero.md), "Backpropagation by hand (really, every number)". For rates of one variable and the step from one input to two, [Math 3A](../../../tutorial/00_math_foundations_3a_change_to_gradient.md), sections B.7 (the limiting rate by expansion) and B.10 to B.11 (holding one input fixed; collecting rates).
- **Where one variable becomes many.** Lessons [045](045_multivariable_derivatives_and_jacobians.md) and [046](046_multivariable_chain_rule_and_reverse_mode.md) of this course: the local derivatives become matrices, and the backward sweep becomes reverse mode.

### A small investigation

**Question.** How well does a numerical check tell a wrong derivative formula from the right one, and how does that depend on which inputs are tested?

**Prediction, written before running.** Take `F(x) = (3x² − 1)⁴`, the right formula `24x(3x² − 1)³`, and the wrong formula with the inner factor left out, `4(3x² − 1)³`. Their difference is `4(3x² − 1)³(1 − 6x)`, which is zero only where `x = 1/6` or `3x² = 1`. So: (a) at 20 inputs drawn at random from the interval from −2 to 2, the right formula should pass a central-difference check at all 20, and the wrong one should fail at all 20; (b) among the five "convenient" inputs `0, 1/6, 1/2, 1, 2`, the wrong formula should pass at exactly one, `x = 1/6`.

**Method.** Central difference with step `10⁻⁵` in floats. Compare by relative error `|a − n|/(|a| + |n|)`, where `a` is the formula's value and `n` the numerical estimate; when `|a| + |n|` is below `10⁻¹²` the relative error is reported as 0 (this is a chosen absolute tolerance: the checker accepts both as sufficiently small, even if their relative disagreement is large; it is not a limit of float representation). A check passes when the relative error is below `10⁻⁶`. The random inputs come from Python's generator with seed 0, so the run repeats exactly.

**Criterion, decided before running.** The prediction is confirmed if the counts are 20 of 20 for the right formula, 0 of 20 for the wrong one, and the wrong formula's passes among the five convenient inputs are exactly `[1/6]`. Any other count refutes it.

<!-- run:040-16 -->
```python
import random

def F(x):
    return (3 * x * x - 1) ** 4

def right(x):
    return 24 * x * (3 * x * x - 1) ** 3

def wrong(x):
    return 4 * (3 * x * x - 1) ** 3

def central(x, step=1e-5):
    return (F(x + step) - F(x - step)) / (2 * step)

def relative_error(a, n):
    size = abs(a) + abs(n)
    return 0.0 if size < 1e-12 else abs(a - n) / size

def passes(formula, x):
    return relative_error(formula(x), central(x)) < 1e-6

random.seed(0)
points = [random.uniform(-2.0, 2.0) for _ in range(20)]
print("random inputs: right formula passes", sum(passes(right, x) for x in points), "of 20;",
      "wrong formula passes", sum(passes(wrong, x) for x in points), "of 20")
print("largest relative error of the right formula:", f"{max(relative_error(right(x), central(x)) for x in points):.1e}")
print("smallest relative error of the wrong formula:", f"{min(relative_error(wrong(x), central(x)) for x in points):.2f}")
convenient = [("0", 0.0), ("1/6", 1 / 6), ("1/2", 0.5), ("1", 1.0), ("2", 2.0)]
print("convenient inputs where the right formula passes:", [name for name, x in convenient if passes(right, x)])
print("convenient inputs where the wrong formula passes:", [name for name, x in convenient if passes(wrong, x)])
```
<!-- out:040-16 -->
```text
random inputs: right formula passes 20 of 20; wrong formula passes 0 of 20
largest relative error of the right formula: 2.4e-09
smallest relative error of the wrong formula: 0.33
convenient inputs where the right formula passes: ['0', '1/6', '1/2', '1', '2']
convenient inputs where the wrong formula passes: ['1/6']

```

**Result.** All parts of the criterion hold. At the 20 random inputs the right formula passes 20 times, with a largest relative error of `2.4e-09`, and the wrong formula passes 0 times, with a smallest relative error of 0.33. Among the convenient inputs the right formula passes at all five and the wrong formula passes at `1/6` only.

**By hand, every step.** To reproduce the passing-window estimates, first separate the two ways the test can accept a wrong answer. Away from a zero, it compares relative error with `10⁻⁶`. Near `x = ±1/√3`, it can instead accept because `|a| + |n| < 10⁻¹²`. This branch reports zero error without measuring relative agreement. For example, `a = 10⁻¹³` and `n = −10⁻¹³` are distinct nonzero floats. Their size sum is `2 × 10⁻¹³`; their unmodified relative error is 1, but the branch returns `0.0`.

**In Python, line by line.** The program below repeats the same test and scans near each zero. It estimates widths from a finite grid; it does not prove that every point between samples passes, or that no other passing points exist.

<!-- run:040-19 -->
```python
from math import sqrt

def F(x):
    return (3 * x * x - 1) ** 4

def wrong(x):
    return 4 * (3 * x * x - 1) ** 3

def central(x, step=1e-5):
    return (F(x + step) - F(x - step)) / (2 * step)

def passes(x):
    a, n = wrong(x), central(x)
    size = abs(a) + abs(n)
    error = 0.0 if size < 1e-12 else abs(a - n) / size
    return error < 1e-6

settings = [("1/6", 1 / 6, 2e-12, 200000),
            ("-1/sqrt(3)", -1 / sqrt(3), 5e-11, 200000),
            ("+1/sqrt(3)", 1 / sqrt(3), 5e-11, 200000)]
total = 0.0
for label, center, spacing, radius in settings:
    hits = [i for i in range(-radius, radius + 1) if passes(center + i * spacing)]
    first, last = hits[0], hits[-1]
    assert -radius < first <= last < radius
    assert len(hits) == last - first + 1
    width = (last - first) * spacing
    total += width
    print(f"{label}: offsets {first * spacing:.3e} to {last * spacing:.3e}; width {width:.3e}; grid {spacing:.1e}")
print(f"total sampled width: {total:.3e}")
p = total / 4
print(f"estimated probability, one uniform draw: {p:.2e}")
print(f"estimated probability, at least one of 20 independent draws: {1 - (1 - p) ** 20:.2e}")
```
<!-- out:040-19 -->
```text
1/6: offsets -3.332e-07 to 3.335e-07; width 6.667e-07; grid 2.0e-12
-1/sqrt(3): offsets -8.744e-06 to 8.745e-06; width 1.749e-05; grid 5.0e-11
+1/sqrt(3): offsets -8.745e-06 to 8.744e-06; width 1.749e-05; grid 5.0e-11
total sampled width: 3.564e-05
estimated probability, one uniform draw: 8.91e-06
estimated probability, at least one of 20 independent draws: 1.78e-04
```

- `F`, `wrong`, `central` and `passes` repeat the function, wrong formula and acceptance test from snippet 040-16. Both the finite-difference step and the tolerances stay the same.
- Each entry in `settings` gives a printed name, a centre, a grid spacing and the number of grid steps to inspect on each side. `sqrt(3)` computes the square root of 3. `center + i * spacing` is one tested input; the printed offsets are measured from that centre.
- `hits` keeps the integer grid indices that pass. `first` and `last` are the outermost passing indices. The first assertion checks that neither lies at the edge of the scanned range, so the samples immediately outside them fail. The second checks that all grid indices between them pass.
- `width = (last - first) * spacing` estimates the interval width. The unknown boundary on each side lies between adjacent samples if that boundary is a single transition; the grid does not resolve what happens inside a gap.
- `total` adds the three widths. For a uniform draw on `[−2, 2]`, divide by the full interval length, 4, to estimate the probability `p` of landing in these windows. For 20 independent draws, the probability that all miss is `(1 − p)²⁰`; subtract it from 1 to estimate the probability that at least one hits. These estimates treat the sampled spans as intervals and assume no other passing regions.

The scan gives widths about `6.667 × 10⁻⁷` at `1/6` and `1.749 × 10⁻⁵` at each of `±1/√3`, totalling about `3.564 × 10⁻⁵`. The corresponding probability estimates are about `8.91 × 10⁻⁶` for one draw and `1.78 × 10⁻⁴` for at least one of 20. This explains why a wrong formula can occasionally pass a random check even though it disagrees with the derivative at that input.

**What would have changed my mind.** A failure of the right formula at a random input would have meant that the tolerance or the step was badly chosen (or that the formula was wrong). A pass of the wrong formula near one of the three scanned zeros would be consistent with the tolerance accepting it. A pass outside the sampled windows would call for checking the scan's coverage and the numerical error; it would not contradict the exact algebra by itself. What this investigation does not show: that random testing proves a formula, or that this finite grid locates every passing input. It shows that this wrong formula fails at all 20 seeded random inputs, while a convenient input hides the missing factor. The derivation is what establishes the derivative on its full domain.

### Say it in one minute

"Differentiation rules are theorems about limits of difference quotients; each has hypotheses and says the derivative exists and what it equals. Sums and constant multiples pass straight through, because the quotient of a combination is the same combination of quotients. For a product, I add and subtract one mixed term and get two parts: first factor times the second's quotient, plus second factor times the first's quotient; so the derivative is f times g prime plus g times f prime. It is not f prime times g prime. For a reciprocal the derivative is minus g prime over g squared, wherever g is not zero, and the quotient rule follows from the product rule: f prime g minus f g prime, over g squared. For a composition, f after u, the derivative at c is f prime evaluated at u of c, times u prime at c. I cannot prove that by cancelling the inner change, because the inner change can be zero; the proof writes the outer function as its linear part plus a remainder that is defined even for a zero step, and divides only by h. In practice I draw the computation as a graph of small steps, run the values forward, put a local derivative on each arrow, and multiply along the path; where two paths meet, I add. Multiplying from the output backward is backpropagation. Then I check against a difference quotient at a few ordinary inputs, knowing that a check is evidence at those inputs and the derivation is what holds everywhere."

## More practice, fully worked

Try each problem on paper before reading its solution.

### Problem 1 (routine, by hand)

Differentiate `p(x) = (2x + 3)(x² − 1)` with the product rule, evaluate at `x = 2`, and confirm by expanding first.

**Solution.**

1. Factors: `f(x) = 2x + 3`, `g(x) = x² − 1`.
2. `f′(x) = 2`. (Constant multiple of the identity; the constant 3 contributes 0.)
3. `g′(x) = 2x`. (Power rule; the constant −1 contributes 0.)
4. Product rule: `p′(x) = f′g + g′f = 2(x² − 1) + 2x(2x + 3)`.
5. Distribute: `2x² − 2 + 4x² + 6x`.
6. Collect: `p′(x) = 6x² + 6x − 2`.
7. At `x = 2`, from the unsimplified form: `f(2) = 7`, `g(2) = 3`, `f′(2) = 2`, `g′(2) = 4`; `2·3 + 4·7 = 6 + 28 = 34`. From the simplified form: `24 + 12 − 2 = 34`.

Check by expanding: `(2x + 3)(x² − 1) = 2x³ − 2x + 3x² − 3 = 2x³ + 3x² − 2x − 3`. Term by term: `6x² + 6x − 2`. The same polynomial. Both functions are polynomials, so the result holds for every real `x`.

### Problem 2 (by hand, a quotient with no excluded input)

Differentiate `q(x) = 3x/(x² + 1)`, state the domain, and find every `x` at which `q′(x) = 0`.

**Solution.**

1. Domain: `x² + 1 ≥ 1 > 0` for every real `x`, so the denominator is never zero. The domain is all real numbers.
2. `f(x) = 3x`, `f′(x) = 3`. `g(x) = x² + 1`, `g′(x) = 2x`.
3. Quotient rule: `q′(x) = (f′g − fg′)/g² = [3(x² + 1) − 3x·2x]/(x² + 1)²`.
4. Numerator: `3x² + 3 − 6x² = 3 − 3x²`.
5. `q′(x) = (3 − 3x²)/(x² + 1)²`.
6. A fraction is zero exactly when its numerator is zero and its denominator is not. `3 − 3x² = 0` gives `x² = 1`, so `x = 1` or `x = −1`. The denominator is positive there.
7. At `x = 2`: `(3 − 12)/25 = −9/25`.

Check by a different route, at `x = 2` with a difference quotient: `q(2) = 6/5`; `q(21/10) = (63/10)/(541/100) = 630/541`. The quotient is `(630/541 − 6/5)·10 = [(3150 − 3246)/2705]·10 = −960/2705`, about `−0.355`. The formula gives `−9/25 = −0.36`. Close, with a step of `1/10`. To find the sign on whole intervals, use the formula: `(x² + 1)² > 0`, so `q′(x)` has the sign of `3(1 − x²)`. The inequality `1 − x² > 0` means `x² < 1`, hence `−1 < x < 1`. Thus the derivative is positive there, zero at both `−1` and `1`, and negative for `x < −1` or `x > 1`.

We can also prove the rise and fall directly, without assuming the later mean value theorem. For `a < b`, put `q(b) − q(a)` over a common denominator:

1. Its numerator is `3b(a² + 1) − 3a(b² + 1) = 3[ab(a − b) + (b − a)] = 3(b − a)(1 − ab)`.
2. Its denominator is `(a² + 1)(b² + 1) > 0`, and `b − a > 0`.
3. Within `−1 < a < b < 1`, `ab < 1`, so the change is positive. Within either `a < b < −1` or `1 < a < b`, `ab > 1`, so it is negative.

So `q` falls on `x < −1`, rises on `−1 < x < 1`, and falls on `x > 1`, with a horizontal tangent at each of `−1` and `1`.

### Problem 3 (find and repair the error)

A student writes: "The derivative of `x² + 1` is `2x`. So the derivative of `1/(x² + 1)` is `1/(2x)`."

Find the error, give the correct derivative, and show a check that exposes the error.

**Solution.** The error is the unstated rule "the derivative of a reciprocal is the reciprocal of the derivative". No such rule exists. The reciprocal rule is `(1/g)′ = −g′/g²`.

1. `g(x) = x² + 1`, `g′(x) = 2x`, `g(x) ≠ 0` everywhere.
2. `(1/g)′(x) = −2x/(x² + 1)²`.
3. At `x = 1`: the correct value is `−2/4 = −1/2`. The student's value is `1/(2·1) = +1/2`.

Three checks expose the error. Sign: for `x > 0`, the numerator `−2x` is negative and the denominator `(x² + 1)²` is positive, so the proved derivative is negative; the student's is positive. A decrease in sampled function values alone would not prove a strictly negative derivative. Domain: `1/(x² + 1)` is defined and smooth at `x = 0`, and the student's formula `1/(2x)` has no value there. Numbers: the values of `1/(x² + 1)` at `x = 1` and `x = 11/10` are `1/2` and `100/221`; the quotient is `(100/221 − 1/2)·10 = (−21/442)·10 = −210/442`, about `−0.475`, near `−1/2` and far from `+1/2`. The habit to keep: a rule is something that was proved. If you cannot say which proved rule a step uses, test the step on a case you can compute directly.

### Problem 4 (explain aloud)

Explain aloud, in about a minute, why "the du's cancel" is not a proof of the chain rule, and what the proof does instead.

**Model answer.** "The idea is to write the change in f over h as the change in f over the change in u, times the change in u over h, and let h go to zero. The trouble is the first fraction. Its denominator is the inner change, u of c plus h minus u of c, and that can be exactly zero for a nonzero h; for a constant inner function it is zero for every h. Then the fraction is zero over zero and the equation means nothing. The proof avoids that fraction. From the definition of the derivative of the outer function f at a equals u of c, I write f of a plus s equals f of a, plus f prime of a times s, plus s times epsilon of s, where epsilon of s goes to zero with s, and I define epsilon of zero to be zero so the equation also holds at s equals zero. I substitute the inner change for s, subtract, and divide by h only. That gives the quantity f prime of a plus epsilon of the inner change, times the inner change over h. The first factor goes to f prime of a, because the inner change goes to zero by continuity of u. The second factor goes to u prime of c. So the limit is f prime at u of c, times u prime at c, and a zero inner change causes no difficulty."

### Problem 5 (coding)

Write a function that differentiates a chain of steps by the backward sweep (start with 1 at the output, multiply by local derivatives from the last step to the first), and test it against central differences at several inputs. Then put a deliberate error into one local derivative and show that the test catches it.

**Solution.**

<!-- run:040-17 -->
```python
from fractions import Fraction

def backward_derivative(steps, x):
    values = [x]
    for function, _ in steps:                       # forward pass: store every value
        values.append(function(values[-1]))
    sensitivity = Fraction(1)                       # d output / d output
    for (_, local), value in zip(reversed(steps), reversed(values[:-1])):
        sensitivity = sensitivity * local(value)    # cross one arrow, from its head to its tail
    return values[-1], sensitivity

def compose(steps, x):
    for function, _ in steps:
        x = function(x)
    return x

def largest_gap(steps, inputs):
    h = Fraction(1, 10 ** 6)
    gaps = []
    for x in inputs:
        _, derivative = backward_derivative(steps, x)
        central = (compose(steps, x + h) - compose(steps, x - h)) / (2 * h)
        gaps.append(abs(derivative - central))
    return float(max(gaps))

inputs = [Fraction(-7, 5), Fraction(-1, 3), Fraction(2, 7), Fraction(9, 10), Fraction(8, 5)]
good = [(lambda x: x * x + 2, lambda x: 2 * x),            # u = x^2 + 2
        (lambda u: u ** 3, lambda u: 3 * u * u),           # v = u^3
        (lambda v: 1 / v, lambda v: -1 / (v * v))]         # y = 1/v
bad = [good[0],
       (lambda u: u ** 3, lambda u: 3 * u),                # wrong: exponent not handled correctly
       good[2]]
print("value and derivative at x = 1:", [str(t) for t in backward_derivative(good, Fraction(1))])
print("largest gap to the central difference, correct local derivatives:", f"{largest_gap(good, inputs):.2e}")
print("largest gap to the central difference, one wrong local derivative:", f"{largest_gap(bad, inputs):.2e}")
```
<!-- out:040-17 -->
```text
value and derivative at x = 1: ['1/27', '-2/27']
largest gap to the central difference, correct local derivatives: 1.57e-13
largest gap to the central difference, one wrong local derivative: 5.58e-02

```

Line by line. `backward_derivative` first runs the forward pass and keeps every value in the list `values`, because each local derivative must be evaluated at the value that arrived at its step. `sensitivity` starts at 1: the output changes by 1 per unit of itself. The second loop walks the steps in reverse; `values[:-1]` is every value except the final output, so reversing it pairs each step with the value at its tail. Each pass multiplies by one local derivative. `compose` applies all steps in order. `largest_gap` compares the backward result with an exact central difference (step `10⁻⁶`, `Fraction` arithmetic) at five inputs and returns the largest absolute difference.

The chain is `y = 1/(x² + 2)³`. By hand at `x = 1`: `u = 3`, `v = 27`, `y = 1/27`; local derivatives `2`, `27`, `−1/729`; product `−54/729 = −2/27`. The first output line shows `1/27` and `-2/27`. With correct local derivatives the largest gap over the five inputs is `1.57e-13`: truncation error of the central difference, which is of the size `h²` with `h = 10⁻⁶`. With the wrong local derivative `3u` in place of `3u²` the largest gap is `5.58e-02`: more than eleven orders of magnitude larger. The test separates the two cases at these inputs. It would not catch an error that happens to vanish at all five inputs, which is why the inputs were chosen without a pattern.

### Problem 6 (connects to machine learning)

A tiny network has one input, two parameters and a squared-error loss:

```text
a = w1 · x        h = a²        ŷ = w2 · h        e = ŷ − t        L = e²
```

with `x = 2`, target `t = 3`, `w1 = 1/2`, `w2 = 2`. (The squaring step stands in for an activation function; `ŷ` is read "y hat" and is the model's prediction. In this problem `h` names the hidden node `h = a²`, as is usual for a hidden activation; it is not the increment `h` of the rest of the lesson. The snippet below calls its increment `step` to keep the two apart.) Find `dL/dw2` and `dL/dw1` by a backward sweep on the graph, and check both.

**Solution.** Forward pass, left to right.

1. `a = w1·x = (1/2)·2 = 1`.
2. `h = a² = 1`.
3. `ŷ = w2·h = 2·1 = 2`.
4. `e = ŷ − t = 2 − 3 = −1`.
5. `L = e² = 1`.

Local derivatives, one per arrow, evaluated at these values.

1. `dL/de = 2e = −2`. (Power rule.)
2. `de/dŷ = 1`. (Subtracting the constant `t`.)
3. `dŷ/dw2 = h = 1` and `dŷ/dh = w2 = 2`. (The node `ŷ = w2·h` is a product of two quantities. With respect to `w2`, the multiplier is `h`; with respect to `h`, the multiplier is `w2`. This is the product rule's "other factor".)
4. `dh/da = 2a = 2`. (Power rule.)
5. `da/dw1 = x = 2`. (`a = w1·x` with `x` fixed.)

Backward sweep, right to left, keeping "derivative of `L` with respect to this node".

1. `dL/dL = 1`.
2. `dL/de = −2`.
3. `dL/dŷ = (dL/de)·(de/dŷ) = −2·1 = −2`.
4. `dL/dw2 = (dL/dŷ)·(dŷ/dw2) = −2·1 = −2`. First answer.
5. `dL/dh = (dL/dŷ)·(dŷ/dh) = −2·2 = −4`.
6. `dL/da = (dL/dh)·(dh/da) = −4·2 = −8`.
7. `dL/dw1 = (dL/da)·(da/dw1) = −8·2 = −16`. Second answer.

Step 3's value `dL/dŷ = −2` was computed once and used twice, in steps 4 and 5. That reuse is the efficiency of the backward sweep: with millions of parameters, the shared factors near the output are computed once.

Check by a different route: substitute and differentiate one variable at a time. With `w2 = 2` fixed, `L = (2·(2w1)² − 3)² = (8w1² − 3)²`, a two-step composition: outer `u²`, inner `u = 8w1² − 3`. `dL/dw1 = 2(8w1² − 3)·16w1`. At `w1 = 1/2`: `2·(2 − 3)·8 = −16`. With `w1 = 1/2` fixed, `h = 1` and `L = (w2 − 3)²`, so `dL/dw2 = 2(w2 − 3) = −2`. Both agree.

<!-- run:040-18 -->
```python
from fractions import Fraction

def loss(w1, w2, x=Fraction(2), t=Fraction(3)):
    return (w2 * (w1 * x) ** 2 - t) ** 2

x, t = Fraction(2), Fraction(3)
w1, w2 = Fraction(1, 2), Fraction(2)

a = w1 * x
h = a * a
y_hat = w2 * h
e = y_hat - t
L = e * e
print("forward:  a =", a, " h =", h, " y_hat =", y_hat, " e =", e, " L =", L)

dL_de = 2 * e
dL_dy = dL_de * 1
dL_dw2 = dL_dy * h
dL_dh = dL_dy * w2
dL_da = dL_dh * 2 * a
dL_dw1 = dL_da * x
print("backward: dL/de =", dL_de, " dL/dy_hat =", dL_dy, " dL/dw2 =", dL_dw2, " dL/dh =", dL_dh, " dL/da =", dL_da, " dL/dw1 =", dL_dw1)

step = Fraction(1, 1000)
print("central difference in w1:", float((loss(w1 + step, w2) - loss(w1 - step, w2)) / (2 * step)))
print("central difference in w2:", float((loss(w1, w2 + step) - loss(w1, w2 - step)) / (2 * step)))
for rate in [Fraction(1, 128), Fraction(1, 64)]:
    new_loss = loss(w1 - rate * dL_dw1, w2 - rate * dL_dw2)
    print(f"after one step with learning rate {rate}: loss {float(new_loss):.4f} (was {float(L):.4f})")
```
<!-- out:040-18 -->
```text
forward:  a = 1  h = 1  y_hat = 2  e = -1  L = 1
backward: dL/de = -2  dL/dy_hat = -2  dL/dw2 = -2  dL/dh = -4  dL/da = -8  dL/dw1 = -16
central difference in w1: -15.999872
central difference in w2: -2.0
after one step with learning rate 1/128: loss 0.0223 (was 1.0000)
after one step with learning rate 1/64: loss 2.4659 (was 1.0000)

```

The forward line and the backward line reproduce the hand values. The central differences are `−15.999872` in `w1` and exactly `−2.0` in `w2` (the loss is a quadratic in `w2`, and lesson 039 showed that a central difference of a quadratic has no truncation error). The last two lines take one gradient step, `w1 ← w1 − η·dL/dw1` and `w2 ← w2 − η·dL/dw2`. With the learning rate `η = 1/128` the loss falls from 1 to `0.0223`. With `η = 1/64` it rises to `2.4659`: the gradient was the same and correct, and the step was too long for the linear prediction, as in Problem 6 of lesson 039. [Chapter 3, section 3.8](../../../tutorial/03_neural_networks_from_zero.md) does the same calculation for a network with a ReLU and biases; the structure is identical.

### Problem 7 (hard: an induction that uses only the product rule)

Let `f` be differentiable at `c`. Prove, without the chain rule, that for every positive integer `n` the function `fⁿ` (the `n`-th power of `f`) is differentiable at `c` with `(fⁿ)′(c) = n·f(c)ⁿ⁻¹·f′(c)`. Then say what the chain rule gives for the same function.

**Solution.** What may be assumed: `f′(c)` exists; the product rule. Proof by induction on `n`.

1. Base case, `n = 1`: `f¹ = f`, which is differentiable at `c` with derivative `f′(c)`. The formula gives `1·f(c)⁰·f′(c) = f′(c)`, with `f(c)⁰` read as 1. True.
2. Induction hypothesis: for some `n ≥ 1`, `fⁿ` is differentiable at `c` and `(fⁿ)′(c) = n·f(c)ⁿ⁻¹·f′(c)`.
3. Write `fⁿ⁺¹ = fⁿ·f`. (One more factor.)
4. Both factors are differentiable at `c`: `fⁿ` by the induction hypothesis, `f` by assumption. So the product rule applies, and `fⁿ⁺¹` is differentiable at `c`.
5. Product rule: `(fⁿ·f)′(c) = (fⁿ)′(c)·f(c) + fⁿ(c)·f′(c)`.
6. Insert the hypothesis: `= n·f(c)ⁿ⁻¹·f′(c)·f(c) + f(c)ⁿ·f′(c)`.
7. Simplify the first term: `f(c)ⁿ⁻¹·f(c) = f(c)ⁿ`. So it is `n·f(c)ⁿ·f′(c)`.
8. Add: `n·f(c)ⁿ·f′(c) + f(c)ⁿ·f′(c) = (n + 1)·f(c)ⁿ·f′(c)`.
9. That is the formula for `n + 1`. By induction it holds for every positive integer `n`.

The chain rule gives the same result in one line: `fⁿ` is the composition of the outer function `uⁿ`, with derivative `n·uⁿ⁻¹`, after the inner function `f`; so `(fⁿ)′(c) = n·f(c)ⁿ⁻¹·f′(c)`. Two proofs by different methods agree. The induction shows something more: for integer powers the chain rule's "extra factor" `f′(c)` is the product rule applied `n − 1` times, each application contributing one copy of `f′(c)` multiplied by the remaining `n − 1` factors of `f(c)`.

A number to test it: `f(x) = 3x² − 1`, `n = 4`, `c = 1`. `f(1) = 2`, `f′(1) = 6`. The formula gives `4·2³·6 = 192`, the value found for `(3x² − 1)⁴` throughout this lesson.

## Notebook

The companion notebook is [pq040_product_quotient_and_chain_rules.ipynb](../../../notebooks/prereq_steps/pq040_product_quotient_and_chain_rules.ipynb). It follows this lesson in order. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the two factors and the base point of the product rule, the quotient and its test inputs, the steps of a chain and its input, the step of a numerical check. The notebook draws this lesson's figures live, adds a plot of the two parts of the product rule that you can change, and ends with five "Try it" exercises with worked answers that run. Its source of truth is the paired file `notebooks/prereq_steps/pq040_product_quotient_and_chain_rules.py`.

## Sources

Every URL below was opened on 2026-12-08, and the cited statement was read on the page.

**Primary sources**

1. OpenStax, *Calculus Volume 1*, section 3.3 "Differentiation Rules", <https://openstax.org/books/calculus-volume-1/pages/3-3-differentiation-rules>, accessed 2026-12-08. States the sum, difference and constant multiple rules, the power rule for a positive integer `n`, the product rule `j′(x) = f′(x)g(x) + g′(x)f(x)` and the quotient rule `[f′(x)g(x) − g′(x)f(x)]/[g(x)]²`; its proof of the product rule proceeds "By adding and subtracting f(x)g(x+h) in the numerator". Used in the first four content sections and their step-by-step parts.
2. OpenStax, *Calculus Volume 1*, section 3.6 "The Chain Rule", <https://openstax.org/books/calculus-volume-1/pages/3-6-the-chain-rule>, accessed 2026-12-08. States `h′(x) = f′(g(x))g′(x)` and `dy/dx = dy/du · du/dx`; gives the rule for a composition of three functions, `k′(x) = h′(f(g(x)))f′(g(x))g′(x)`, with the remark "we are applying the chain rule twice"; and labels its own argument "a very informal proof" that assumes `g(x) ≠ g(a)` near `a`. Used in the two chain-rule sections; the last point is the gap that this lesson's proof closes.
3. Wikipedia, "Chain rule", <https://en.wikipedia.org/wiki/Chain_rule>, accessed 2026-12-08. States the rule for real functions of one variable; notes that it may happen that "no matter how close one gets to a, there is always an even closer x such that" `g(x) = g(a)`; gives a second proof from the characterisation of differentiability by an error function that tends to zero, in which a value at zero is assigned ("If we set η(0) = 0, then η is continuous at 0"); and states "The chain rule forms the basis of the backpropagation algorithm". Used in "The chain rule follows composition without dividing by zero" and its step-by-step part.
4. Atilim Gunes Baydin, Barak A. Pearlmutter, Alexey Andreyevich Radul and Jeffrey Mark Siskind, "Automatic differentiation in machine learning: a survey", arXiv:1502.05767, <https://arxiv.org/abs/1502.05767>, accessed 2026-12-08 (abstract page). Describes automatic differentiation as "a family of techniques similar to but more general than backpropagation" for computing derivatives of programs. Used for the terms forward mode and reverse mode in "Step by step: the chain rule as a procedure on a graph of small steps".
5. Wikipedia, "Numerical differentiation", <https://en.wikipedia.org/wiki/Numerical_differentiation>, accessed 2026-12-08. States that in the symmetric difference quotient "the first-order errors cancel" and that "as h is reduced, the roundoff error" increases. Used in "Python checks are finite observations" and its step-by-step part.
6. Python Software Foundation, "`fractions` — Rational numbers", Python 3.13 documentation, <https://docs.python.org/3.13/library/fractions.html>, accessed 2026-12-08. States that the module "provides support for rational number arithmetic", that a zero denominator "raises a ZeroDivisionError", and that a `Fraction` can be built from a string. Used in every snippet that builds a `Fraction`, and in snippets 040-06 and 040-09.
7. Python Software Foundation, "Floating-Point Arithmetic: Issues and Limitations", Python 3.13 tutorial, <https://docs.python.org/3.13/tutorial/floatingpoint.html>, accessed 2026-12-08. States that "most decimal fractions cannot be represented exactly as binary fractions" and that binary64 values "contain 53 bits of precision". Used in snippet 040-14.
8. SymPy Development Team, "Calculus", SymPy 1.14.0 introductory tutorial, <https://docs.sympy.org/latest/tutorials/intro-tutorial/calculus.html>, accessed 2026-12-08. "To take derivatives, use the diff() function". Used in snippet 040-11.

**Secondary sources to expand with**

- Stanford CS231n course notes, "Backpropagation, Intuitions", <https://cs231n.github.io/optimization-2/>: backpropagation as "a way of computing gradients of expressions through recursive application of chain rule"; every gate computes its output and "the local gradient of its output with respect to its inputs"; and at a branch the gradients that flow back "will add". The same graph procedure as this lesson, with more than one input.
- Stanford CS231n course notes, "Neural Networks Part 3", section "Gradient Checks", <https://cs231n.github.io/neural-networks-3/>: practical rules for numerical checks (centered formula, double precision, step size, kinks).
- 3Blue1Brown (Grant Sanderson), "Visualizing the chain rule and product rule", Calculus series, chapter 5, <https://www.3blue1brown.com/lessons/chain-rule-and-product-rule>: the product rule as a growing rectangle and the chain rule on number lines, the two pictures this lesson draws.
- MIT OpenCourseWare, 18.01SC *Single Variable Calculus* (David Jerison), <https://ocw.mit.edu/courses/18-01sc-single-variable-calculus-fall-2010/>: lectures and problem sets on the differentiation rules, for more routine practice.

**Unverified**

- The statement that software libraries for automatic differentiation store one rule per elementary operation is made from general knowledge of how such libraries are built and from the abstract of source 4; no library's documentation was opened for it.
- The term "dead ReLU" is used as common vocabulary; no source was opened for the term itself. The mathematical content (a flat inner function passes on a zero increment, and the chain rule then gives zero) is proved in the lesson.

[Previous lesson](039_derivatives_as_local_linear_maps.md) · [Next lesson](041_elementary_and_inverse_derivatives.md) · [Course map](../../COURSE_MAP.md)
