# 048 Convexity smoothness and gradient descent

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each formula, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it.

## Prerequisites

Complete lessons 037–047 and the linear algebra sequence. We use gradients, Hessians, the fundamental theorem of calculus, the mean value theorem, and the real spectral theorem. A Euclidean norm fixes how we measure parameter changes. Every result below states whether it needs convexity, a bound on gradient variation, or an attained minimizer; these are distinct assumptions.

## Learning goals

Translate convexity between chords, first-order inequalities, and Hessian signs. Derive the descent lemma and a justified step-size range. Prove an objective-error bound for convex gradient descent and a geometric bound under strong convexity. Analyze exact quadratic trajectories, including overshoot and divergence, without extending those guarantees to arbitrary training objectives.

## Convexity compares the function along every segment

A set D⊆ℝⁿ is **convex** if it contains `(1−t)x+ty` whenever x,y∈D and 0≤t≤1. A function f:D→ℝ is **convex** when D is convex and

```text
f((1−t)x+ty) ≤ (1−t)f(x)+t f(y)
```

for every such pair and t. The graph lies at or below the chord between its endpoint values. “Every” matters: checking a few plotted segments is insufficient. A function is **strictly convex** if the inequality is strict whenever x≠y and 0<t<1. A function is **concave** when −f is convex.

For f(x)=x², subtracting the segment value from the chord value gives `t(1−t)(x−y)²≥0`, proving convexity directly. Affine functions have equality for every chord. Convexity does not require positive function values: adding or subtracting a constant changes neither side's comparison.

### Step by step: convexity compares the function along every segment

This part takes the chord inequality apart: what the point `(1−t)x + ty` is, what each side of the inequality measures, a full calculation for x², and a function that passes many chord checks and still is not convex.

#### Idea 1: the point (1−t)x + ty walks along the segment from x to y

**Say it aloud.** Read `(1−t)x + ty` as "the quantity one minus t, multiplied by x, plus t multiplied by y". Group one minus t before multiplying; otherwise the reading can mean `1 − tx + ty`. By meaning: "the point a fraction t of the way from x to y". At t = 0 it is x. At t = 1 it is y. At t = 1/2 it is the midpoint. Read `D ⊆ ℝⁿ` as "D is a subset of R n". Say "D is convex" for "whenever two points are in D, the whole straight segment between them is in D".

**How to think about it.** Ask these questions in order.

1. *What kind of object is `(1−t)x + ty`?* A point of the same kind as x and y: a number if they are numbers, a vector if they are vectors. The two weights 1 − t and t are nonnegative and add to 1, so it is a weighted mean of x and y (lesson 005).
2. *What varies?* x and y are fixed first; t then runs from 0 to 1 and the point slides from x to y. Rewrite it as `x + t(y − x)` to see this: start at x, add a fraction t of the displacement y − x.
3. *Why does a function's domain have to be a convex set?* The chord inequality evaluates f at the sliding point. If the segment left the domain, the left side would be undefined.
4. *What is the smallest example of a set that is not convex?* Two separate intervals, such as the numbers below −1 together with the numbers above 1. The points −2 and 2 are in the set; their midpoint 0 is not.

**By hand, every step.** Take x = 1, y = 3 on the number line.

1. t = 0: `(1 − 0)·1 + 0·3 = 1`. The point is x.
2. t = 1/4: `(3/4)·1 + (1/4)·3 = 3/4 + 3/4 = 3/2`. A quarter of the way from 1 to 3: `1 + (1/4)·2 = 3/2`. The two forms agree.
3. t = 1/2: `(1/2)·1 + (1/2)·3 = 2`. The midpoint.
4. t = 1: `0·1 + 1·3 = 3`. The point is y.

In the plane, with x = (2, 0) and y = (0, 2) and t = 1/4: `(3/4)(2, 0) + (1/4)(0, 2) = (3/2, 0) + (0, 1/2) = (3/2, 1/2)`.

#### Idea 2: the chord inequality

**Say it aloud.** Read `f((1−t)x + ty) ≤ (1−t)f(x) + t f(y)` as "f of the quantity one minus t, times x, plus t times y, is at most the quantity one minus t, times f of x, plus t times f of y". Say "the quantity" and pause after "one minus t": read without them, "f of one minus t x plus t y" sounds like f(1 − tx + ty), a different input. By meaning: "the function's value at a point of the segment is at most the same weighted mean of the two endpoint values". Shorter: "the graph lies on or below the chord". The **chord** is the straight line segment joining the two points (x, f(x)) and (y, f(y)) of the graph. Do not say "the function curves upward" as the definition: the definition uses no derivative, and it applies to functions with corners such as |x|.

**How to think about it.** Ask these questions in order.

1. *What are the two sides?* The left side applies f after mixing the inputs: mix, then evaluate. The right side mixes the outputs: evaluate, then mix. Convexity says "mix then evaluate" never exceeds "evaluate then mix".
2. *Which quantifier?* For every pair x, y in D and every t in [0, 1]. One failing triple (x, y, t) disproves convexity. No finite list of passing triples proves it.
3. *What is the boundary case?* Affine functions `f(x) = ax + b` give equality for every chord. They are convex and concave at once.
4. *What is it not saying?* Nothing about the sign of f, nothing about a minimum existing, and nothing about how fast f grows.

**By hand, every step.** For f(x) = x² with x = 1, y = 3, t = 1/4:

1. The segment point is 3/2 (from Idea 1). Left side: `f(3/2) = 9/4`.
2. Endpoint values: `f(1) = 1`, `f(3) = 9`.
3. Right side: `(3/4)·1 + (1/4)·9 = 3/4 + 9/4 = 12/4 = 3`.
4. Compare: `9/4 ≤ 3`. True. The chord is above the graph by `3 − 9/4 = 3/4`.

Now every chord at once. Compute "chord value minus graph value" for f(x) = x² with general x, y, t.

1. `(1−t)x² + ty² − ((1−t)x + ty)²`. (The difference to be shown nonnegative.)
2. Expand the square: `((1−t)x + ty)² = (1−t)²x² + 2t(1−t)xy + t²y²`. (Square of a sum.)
3. Subtract term by term: `[(1−t) − (1−t)²]x² − 2t(1−t)xy + [t − t²]y²`.
4. Simplify the first bracket: `(1−t) − (1−t)² = (1−t)[1 − (1−t)] = (1−t)·t`. (Factor out 1 − t.)
5. Simplify the last bracket: `t − t² = t(1−t)`. (Factor out t.)
6. All three terms now have the factor t(1−t): `t(1−t)[x² − 2xy + y²]`.
7. Recognize the square: `t(1−t)(x − y)²`.
8. For 0 ≤ t ≤ 1 both t and 1 − t are nonnegative, and a square is nonnegative. So the difference is ≥ 0 for every x, y, t. This proves convexity of x².

Check with the numbers: `t(1−t)(x − y)² = (1/4)(3/4)(1 − 3)² = (3/16)·4 = 3/4`. It agrees with step 4 of the previous list. The formula also shows strict convexity: for x ≠ y and 0 < t < 1 all three factors are positive.

**In Python, line by line.** Plain Python with exact fractions. The snippet checks the chord inequality on a grid of triples for three functions, and reports the first failing triple.

<!-- run:048-01 -->
```python
from fractions import Fraction


def chord_gap(f, x, y, t):
    """Chord value minus graph value at the point (1 - t) x + t y."""
    return (1 - t) * f(x) + t * f(y) - f((1 - t) * x + t * y)


def first_failure(f, points, weights):
    checked = 0
    for x in points:
        for y in points:
            for t in weights:
                checked += 1
                if chord_gap(f, x, y, t) < 0:
                    return checked, (x, y, t)
    return checked, None


weights = [Fraction(k, 8) for k in range(9)]
everywhere = [Fraction(k, 2) for k in range(-6, 7)]
nonnegative = [p for p in everywhere if p >= 0]

print("x^2, one triple:", chord_gap(lambda x: x * x, Fraction(1), Fraction(3), Fraction(1, 4)))
for name, f in (("x^2", lambda x: x * x), ("|x|", abs), ("x^3", lambda x: x**3)):
    for label, points in (("points >= 0 only", nonnegative), ("all points", everywhere)):
        checked, failure = first_failure(f, points, weights)
        shown = "none" if failure is None else "x = %s, y = %s, t = %s" % failure
        print(f"{name:4s} {label:17s} triples checked before stopping: {checked:5d}   first failure: {shown}")
```
<!-- out:048-01 -->
```text
x^2, one triple: 3/4
x^2  points >= 0 only  triples checked before stopping:   441   first failure: none
x^2  all points        triples checked before stopping:  1521   first failure: none
|x|  points >= 0 only  triples checked before stopping:   441   first failure: none
|x|  all points        triples checked before stopping:  1521   first failure: none
x^3  points >= 0 only  triples checked before stopping:   441   first failure: none
x^3  all points        triples checked before stopping:    11   first failure: x = -3, y = -5/2, t = 1/8
```

- `chord_gap(f, x, y, t)` returns the right side minus the left side of the chord inequality. Convexity says this is never negative.
- `first_failure` runs three nested loops over x, y and t, counts the triples, and stops at the first negative gap. It returns the count and the failing triple, or `None`.
- `weights` holds t = 0, 1/8, …, 1. `everywhere` holds −3, −5/2, …, 3. `nonnegative` keeps those that are ≥ 0.
- `lambda x: x * x` is a function written in one line: "the function that sends x to x times x". `abs` is Python's absolute value.
- The first `print` shows 3/4, the hand result.
- For x² and |x| no triple fails, on either set of points. That is evidence, not proof; the proof for x² is the algebra above.
- For x³ no triple fails when all points are ≥ 0, and a triple fails as soon as negative points are allowed. On the half-line x ≥ 0 the function x³ is in fact convex; on all of ℝ it is not.

**Picture.** Look first at the left panel. The curve is x². The straight segment joining the points at x = 1 and x = 3 is the chord, and it lies above the curve between them. The vertical dotted line at 3/2 marks the gap computed by hand, 3/4. The dashed line touching the curve at x = 1 is the tangent line there; it lies below the curve everywhere. (The tangent statement is the subject of the next section.) Then look at the right panel: the curve is x³, and the chord from x = −2 to x = 0 lies below the curve, which convexity forbids. The horizontal axis is the input and the vertical axis is the function value in both panels. Conclude that a convex function is trapped between its chords (above) and its tangents (below), and that one chord below the graph is enough to refute convexity.

![Left: the parabola x squared with a chord from x equals 1 to 3 lying above the curve and a tangent line at x equals 1 lying below it. Right: the cubic x cubed with a chord from minus 2 to 0 lying below the curve](../../figures/048_chord.png)

**Common mistake.** The wrong move is to test a few chords, see them pass, and write "the function is convex". The snippet shows the trap with x³: 441 triples with nonnegative points all pass. The failure appears only when the tested region is widened. You notice the mistake by asking "which set did I test, and is it the set I am making a claim about?" The repair is to prove the inequality for all triples (as for x²), or to use the derivative tests of the next two sections, or to claim convexity only on the region where it holds.

**Why a researcher cares.** For a convex function every chord lies above the graph, so the function has no separate valleys: the next section shows that any point with zero gradient is a global minimizer. A neural-network loss need not be convex in its parameters. A small example can be checked by hand. Take a "network" with two weights that predicts `w₁·w₂` and should output 1: the loss is `(w₁w₂ − 1)²`. The points (1, 1) and (−1, −1) both have loss 0. Their midpoint is (0, 0), with loss `(0 − 1)² = 1`. The chord between the two endpoint losses is at height 0, and the graph at the midpoint is at height 1, above the chord. So this loss is not convex. The failed midpoint inequality proves nonconvexity here. Equivalent weight settings alone do not: the loss `(w₁ + w₂ − 1)²` is convex, since its constant Hessian `[[2, 2], [2, 2]]` has eigenvalues 0 and 4. Its settings (1, 0), (0, 1), and their midpoint (1/2, 1/2) all give prediction 1 and loss 0. Exchanging hidden units can produce equivalent settings in a network, but a convexity claim still needs its own proof or counterexample. The theorems that assume convexity cannot be applied to arbitrary network training without checking that assumption. [Chapter 18, section 18.1](../../../tutorial/18_optimization_deep_dive.md) describes what is minimized in practice.

## First-order supporting inequalities characterize differentiable convexity

Suppose f is differentiable on a convex open domain D. Then f is convex exactly when

```text
f(y) ≥ f(x)+∇f(x)ᵀ(y−x)       for all x,y∈D.
```

The affine tangent prediction at any point is a global lower bound within D. To derive this from convexity, put d=y−x and use 0<t≤1. The chord inequality gives `[f(x+td)−f(x)]/t≤f(y)−f(x)`. Let t decrease to zero. Differentiability makes the left side tend to ∇f(x)ᵀd, proving the lower bound.

Conversely, assume the displayed first-order inequality. For 0<t<1 put z=(1−t)x+ty. Apply the inequality based at z separately to x and y, multiply the results by 1−t and t, and add. The gradient terms cancel because `(1−t)(x−z)+t(y−z)=0`. The result is precisely the convex chord inequality. The cases t=0 and t=1 are equalities.

Consequently a zero gradient of a differentiable convex function is sufficient for a global minimum: put ∇f(x)=0 in the lower bound. On an open domain it is also necessary at a minimum by Fermat's theorem. This does not prove that a minimizer exists. For example, e^x is positive everywhere and tends to zero as x→−∞, so its infimum zero is never attained on ℝ.

### Step by step: first-order supporting inequalities

This part reads the tangent lower bound with numbers in one and two variables, slows both directions of the proof, and shows what "zero gradient means global minimum" needs.

#### Idea 1: the tangent prediction is a lower bound everywhere

**Say it aloud.** Read `f(y) ≥ f(x) + ∇f(x)ᵀ(y − x)` as "f of y is at least f of x plus the gradient of f at x, transposed, times the quantity y minus x". By meaning: "stand at x, predict the value at y with the first-order model built at x; for a convex function the true value is never below the prediction". The right side, as a function of y with x fixed, is called the tangent line (one variable) or tangent plane (several variables) at x. Do not read `∇f(x)ᵀ(y − x)` as "the gradient at y minus x": the gradient is taken at x, and it is multiplied by the displacement y − x.

**How to think about it.** Ask these questions in order.

1. *Which point is the base and which is the target?* x is the base: the value and the gradient are taken there. y is the target: any point of D, near or far.
2. *What is new compared with lesson 045?* There the first-order model was accurate near x, with an error small compared with ‖y − x‖. Here there is an inequality valid at every distance. A local object (the gradient at one point) gives global information. That is the special strength of convexity.
3. *What is the smallest example?* f(x) = x² at base 1: `y² ≥ 1 + 2(y − 1)`.
4. *What would break it?* A domain that is not convex or a function that is not convex. For x³ at base −2 the tangent line lies above the graph for y < −2: the tangent is `−8 + 12(y + 2)`, which at y = −4 equals −32, while `(−4)³ = −64 < −32`.

**By hand, every step.** One variable: f(x) = x² at base x = 1.

1. `f(1) = 1`, `f′(1) = 2`. (f′(x) = 2x.)
2. The bound reads `y² ≥ 1 + 2(y − 1)`.
3. Simplify the right side: `1 + 2y − 2 = 2y − 1`.
4. Move everything to the left: `y² − 2y + 1 ≥ 0`.
5. Recognize the square: `(y − 1)² ≥ 0`. True for every y, with equality only at y = 1.

Two variables: `f(x, y) = 3x² + 2xy + 3y²` from lesson 047, at the base point (1, 0). To avoid a clash of letters, call the base point a = (1, 0) and the target point b.

1. `f(a) = 3·1 + 0 + 0 = 3`.
2. Gradient formula from lesson 047: `(6x + 2y, 2x + 6y)`. At a: `(6, 2)`.
3. Take the target b = (0, 0). Displacement `b − a = (−1, 0)`.
4. Tangent prediction: `3 + (6, 2)·(−1, 0) = 3 − 6 = −3`.
5. True value: `f(0, 0) = 0`. And `0 ≥ −3`. The bound holds, with a gap of 3.
6. Where the gap comes from: for a quadratic, lesson 047's Taylor formula is exact, and the gap is `(1/2)(b − a)ᵀH(b − a) = (1/2)·6·(−1)² = 3`. It is nonnegative for every b because H = [[6, 2], [2, 6]] is positive definite.

#### Idea 2: the two directions of the proof

**How to think about it.** "Exactly when" is two claims. For each, write what is assumed, what is to be shown, and where the assumption enters.

*Direction 1. Assume the chord inequality. Show the tangent bound.* Put d = y − x and take 0 < t ≤ 1.

1. Chord inequality at the point x + td = (1 − t)x + ty: `f(x + td) ≤ (1 − t)f(x) + t f(y)`.
2. Subtract f(x) from both sides: `f(x + td) − f(x) ≤ t[f(y) − f(x)]`. (On the right, (1 − t)f(x) − f(x) = −t f(x).)
3. Divide by the positive number t: `[f(x + td) − f(x)]/t ≤ f(y) − f(x)`. (Dividing by a positive number keeps the direction of an inequality.)
4. Let t decrease to 0. The left side is the difference quotient of f along the direction d, and differentiability makes it tend to `∇f(x)ᵀd` (lesson 045). The right side does not depend on t.
5. A limit of numbers that are all ≤ a fixed number is ≤ that number: `∇f(x)ᵀd ≤ f(y) − f(x)`. Rearranged, this is the tangent bound. *Convexity was used in step 1; differentiability in step 4.*

*Direction 2. Assume the tangent bound at every base point. Show the chord inequality.* Fix x, y, 0 < t < 1, and let z = (1 − t)x + ty.

1. Tangent bound with base z and target x: `f(x) ≥ f(z) + ∇f(z)ᵀ(x − z)`.
2. Tangent bound with base z and target y: `f(y) ≥ f(z) + ∇f(z)ᵀ(y − z)`.
3. Multiply the first by 1 − t and the second by t (both positive) and add: `(1 − t)f(x) + t f(y) ≥ f(z) + ∇f(z)ᵀ[(1 − t)(x − z) + t(y − z)]`. (The weights add to 1, so the two f(z) terms combine to one f(z).)
4. The bracket: `(1 − t)x + ty − [(1 − t) + t]z = z − z = 0`.
5. So `(1 − t)f(x) + t f(y) ≥ f(z)`, the chord inequality. *The assumption was used twice, at the same base z, which is why it must hold at every base point.*

Numbers for direction 2 with f(x) = x², x = 1, y = 3, t = 1/4, so z = 3/2 and f′(z) = 3. Step 1: `1 ≥ 9/4 + 3·(1 − 3/2) = 9/4 − 3/2 = 3/4`. True. Step 2: `9 ≥ 9/4 + 3·(3 − 3/2) = 9/4 + 9/2 = 27/4`. True. Step 3: `(3/4)·1 + (1/4)·9 = 3 ≥ (3/4)(3/4) + (1/4)(27/4) = 9/16 + 27/16 = 36/16 = 9/4`. The right side is exactly f(z) = 9/4, as step 4 promises.

#### Idea 3: zero gradient and global minimum

**Say it aloud.** Say "for a differentiable convex function, a zero gradient is sufficient for a global minimum" and then add "if such a point exists". By meaning: put `∇f(x) = 0` into the tangent bound and it reads `f(y) ≥ f(x)` for every y.

**By hand, every step.** For `f(x, y) = 3x² + 2xy + 3y²`:

1. Set the gradient to zero: `6x + 2y = 0` and `2x + 6y = 0`.
2. From the first equation, y = −3x. Substitute in the second: `2x − 18x = −16x = 0`, so x = 0, then y = 0.
3. The only critical point is (0, 0), with value 0.
4. f is convex (its Hessian is positive definite everywhere; next section). So (0, 0) is a global minimizer: f ≥ 0 everywhere.
5. Check by a different route: lesson 047 completed the square, `f = 2(x + y)² + (x − y)²`, which is ≥ 0 with equality only at the origin.

For f(x) = e^x the derivative e^x is never zero. There is no critical point, so the statement has nothing to apply to. The values approach 0 as x → −∞ and no input gives 0. The **infimum** (greatest lower bound, lesson 037) is 0 and it is not attained.

**In Python, line by line.** Plain Python. The snippet checks the tangent bound on a grid for the quadratic, shows it failing for a non-convex function, and prints values of e^x far to the left.

<!-- run:048-02 -->
```python
import math
from fractions import Fraction


def f(p):
    x, y = p
    return 3 * x * x + 2 * x * y + 3 * y * y


def grad_f(p):
    x, y = p
    return (6 * x + 2 * y, 2 * x + 6 * y)


def tangent_gap(func, grad, a, b):
    """True value at b minus the tangent prediction built at a."""
    g = grad(a)
    return func(b) - (func(a) + g[0] * (b[0] - a[0]) + g[1] * (b[1] - a[1]))


grid = [(Fraction(i, 2), Fraction(j, 2)) for i in range(-4, 5) for j in range(-4, 5)]
print("one pair, base (1, 0), target (0, 0): gap =", tangent_gap(f, grad_f, (1, 0), (0, 0)))
gaps = [tangent_gap(f, grad_f, a, b) for a in grid for b in grid]
print("quadratic: pairs checked", len(gaps), " smallest gap", min(gaps), " largest gap", max(gaps))


def loss(p):
    return (p[0] * p[1] - 1) ** 2


def grad_loss(p):
    r = p[0] * p[1] - 1
    return (2 * r * p[1], 2 * r * p[0])


print("(w1 w2 - 1)^2: gradient at (0, 0) =", grad_loss((0, 0)), " loss there =", loss((0, 0)), " loss at (1, 1) =", loss((1, 1)))
print("(w1 w2 - 1)^2: gap with base (0, 0), target (1, 1) =", tangent_gap(loss, grad_loss, (0, 0), (1, 1)))

print("e^x at -1, -10, -100:", [f"{math.exp(x):.3e}" for x in (-1, -10, -100)])
```
<!-- out:048-02 -->
```text
one pair, base (1, 0), target (0, 0): gap = 3
quadratic: pairs checked 6561  smallest gap 0  largest gap 128
(w1 w2 - 1)^2: gradient at (0, 0) = (0, 0)  loss there = 1  loss at (1, 1) = 0
(w1 w2 - 1)^2: gap with base (0, 0), target (1, 1) = -1
e^x at -1, -10, -100: ['3.679e-01', '4.540e-05', '3.720e-44']
```

- `f` and `grad_f` are the quadratic and its hand-derived gradient. `x, y = p` unpacks a pair into two names.
- `tangent_gap(func, grad, a, b)` computes the left side minus the right side of the tangent bound, with base a and target b. For a convex function it is never negative.
- `grid` holds the 81 points with coordinates −2, −3/2, …, 2. The list `gaps` has one entry for each of the 81 × 81 = 6561 ordered pairs.
- The smallest gap is 0 (when target and base coincide) and no gap is negative. The largest, 128, occurs between opposite corners.
- `loss` and `grad_loss` are the two-weight example `(w₁w₂ − 1)²`. At (0, 0) the gradient is (0, 0) and the loss is 1, while the loss at (1, 1) is 0. The tangent gap with base (0, 0) and target (1, 1) is −1: the true value lies below the tangent prediction, which a convex function never allows.
- The last line prints e^x at three points: positive, shrinking toward 0, never 0.

**Common mistake.** The wrong move is "the gradient is zero here, so this is the minimum" without checking convexity. The output shows the counterexample: for `(w₁w₂ − 1)²` the gradient at (0, 0) is exactly zero and the loss there is 1, yet the loss at (1, 1) is 0. Lesson 047 identifies the origin as a saddle: the Hessian there is `[[0, −2], [−2, 0]]` with eigenvalues 2 and −2. You notice the mistake by asking "which theorem turns a zero gradient into a minimum, and does its hypothesis hold?" The repair is to state the hypothesis: "f is convex and differentiable, so a zero gradient gives a global minimum." Without convexity, use lesson 047's Hessian test, and expect only a local verdict.

**Why a researcher cares.** Plain gradient descent remains at a point where the gradient is exactly zero. An optimizer that keeps past gradients, such as momentum below, can still move there. For a convex problem (least squares, logistic regression) that is the answer: the tangent bound certifies it. For a network it certifies nothing, and gradient descent started exactly at the origin of the example above never moves, as the original text's exercise 9 notes for −x². In the two-weight example the all-zero starting point is such a place: the gradient there is zero, the loss is 1, and the update (each step subtracts a multiple of the gradient; the rule is defined in the step-size section below) subtracts zero forever. The tangent bound is also the first step of the convergence proof later in this lesson. Take the base to be any point x and the target to be a minimizer x* (a point where f takes its smallest value f(x*)). The bound then reads `f(x*) ≥ f(x) + ∇f(x)ᵀ(x* − x)`, and rearranged, `f(x) − f(x*) ≤ ∇f(x)ᵀ(x − x*)`: how far f(x) is above the minimum is at most the dot product of the gradient with the displacement x − x*. That is a dot product, not "gradient size times distance", although by Cauchy–Schwarz it is at most ‖∇f(x)‖·‖x − x*‖. The convergence section writes the same inequality with its own names, `f(x_k) − f* ≤ g_kᵀ(x_k − x*)`, and defines them there.

### Step by step: subgradients, for convex functions with corners

The tangent lower bound above needs a derivative. A convex function can have a corner where that derivative does not exist. We now keep the lower-bound idea and allow several supporting slopes. All domains in this part are the whole real line or the whole finite-dimensional space. The variables have no physical units. This avoids boundary constraints, which lesson 049 treats separately.

#### Idea 1: a corner has two one-sided slopes and no derivative

**Say it aloud.** Read `f(x) = |x|` as "f of x equals the absolute value of x"; by meaning, "the output is the distance from x to zero." A **corner** here is a point where the left and right slopes exist but differ. Read `[f(0 + h) − f(0)]/h` as "f of zero plus h, minus f of zero, all divided by h"; by meaning, "output change divided by signed input change." Do not say "divide by the distance": the denominator is negative when the increment is negative. Read `h → 0⁻` as "h tends to zero from below" and `h → 0⁺` as "h tends to zero from above."

**How to think about it.** First identify the object: f is a function, and a difference quotient is a number. Fix the base point at zero and vary a nonzero increment. The absolute value function is convex: the triangle inequality gives `|(1−t)a + tb| ≤ (1−t)|a| + t|b|` for `0 ≤ t ≤ 1`, since both coefficients are nonnegative. Convexity does not remove its corner. An ordinary derivative requires the same limiting quotient from both sides, as in lesson 039. Test those sides separately before averaging anything.

**By hand, every step.** Start with a left increment of −1/2.

1. The new input is `0 + (−1/2) = −1/2`. (Addition.)
2. Its value is `|−1/2| = 1/2`. (Definition of absolute value.)
3. The base value is `|0| = 0`. (Definition of absolute value.)
4. The output change is `1/2 − 0 = 1/2`. (Subtraction.)
5. The quotient is `(1/2)/(−1/2) = −1`. (Division by the signed increment.)

Now take a right increment of 1/2.

1. The new input is `0 + 1/2 = 1/2`. (Addition.)
2. Its value is `|1/2| = 1/2`. (Definition of absolute value.)
3. The output change is `1/2 − 0 = 1/2`. (Subtraction.)
4. The quotient is `(1/2)/(1/2) = 1`. (Division.)

To prove the limiting statement, let r be any positive number. The left increment is −r. Its quotient is `(|−r| − 0)/(−r) = r/(−r) = −1`. The right increment is r. Its quotient is `(|r| − 0)/r = r/r = 1`. These quotients are constant as r tends to zero. Their limits differ, so f has **no derivative at zero**. Check by another route: on the negative half-line the formula is −x, with slope −1; on the positive half-line it is x, with slope 1.

**In Python, line by line.** [run here] This uses plain Python and exact `Fraction` arithmetic. The **central difference** at zero is `[f(h)−f(−h)]/(2h)` for h > 0: the slope between inputs −h and h. Read it as "f of h minus f of minus h, all divided by two h." It compares two endpoints, rather than the base point with one endpoint. Predict it as well as the two one-sided quotients.

<!-- run:048-18 -->
```python
from fractions import Fraction

for h in (Fraction(1, 2), Fraction(1, 4), Fraction(1, 8)):
    left = (abs(-h) - abs(0)) / (-h)
    right = (abs(h) - abs(0)) / h
    central = (abs(h) - abs(-h)) / (2 * h)
    print(f"h={h}: left={left}, right={right}, central={central}")
print(f"at h={h}, one-sided quotients agree:", left == right)
```
<!-- out:048-18 -->
```text
h=1/2: left=-1, right=1, central=0
h=1/4: left=-1, right=1, central=0
h=1/8: left=-1, right=1, central=0
at h=1/8, one-sided quotients agree: False
```

- `from fractions import Fraction` imports exact rational numbers. Read `Fraction(1, 2)` as "one half," not "the float one divided by two."
- The `for` line assigns three positive widths to `h`. The left increment is `-h`.
- `left` divides the output change by `-h`. It holds −1 on each pass.
- `right` uses `h` as the denominator. It holds 1.
- `central` compares the two endpoints and divides by their separation `2*h`. It holds 0 because their heights are equal.
- Each `print` displays the quotients. The final comparison reports `False` for the last width, h = 1/8, because −1 and 1 differ. It compares finite quotients; the constant-quotient proof above establishes their limits.

**Picture.** Look at the left panel of the supporting-line figure below. The black V is |x|, with horizontal input and vertical function value. Its left arm falls with slope −1; its right arm rises with slope 1. A line through the corner cannot match both arms. The dashed blue line will be a valid lower bound, even though it is not an ordinary tangent.

**Common mistake.** The wrong conclusion is "the central difference is 0, so f′(0) = 0." Snippet 048-18 produces that zero for every tested width, while the two one-sided quotients still disagree. A symmetric quotient can hide a corner. Repair the calculation by checking each side before asserting differentiability.

**Why a researcher cares.** A numerical gradient check can give a convincing but misleading answer at a corner. [Chapter 3](../../../tutorial/03_neural_networks_from_zero.md) defines the ReLU activation as `max(0, z)`. Its two branches also meet with different slopes. The [automatic differentiation tutorial](../../documents/01_automatic_differentiation/TUTORIAL.md) uses this distinction when discussing backward values at exactly zero.

#### Idea 2: replace the tangent slope by a global supporting slope

**Say it aloud.** For a convex function f, a number g is a **subgradient** at x when

$$f(y) \ge f(x) + g(y-x) \quad\text{for every real }y.$$

Read this as "f of y is at least f of x plus g times the quantity y minus x, for every y." By meaning: "the line through the graph at x, with slope g, never rises above the graph." Call this a **supporting line**. The **subdifferential**, written `∂f(x)`, is the set of all such g. Read it as "the subdifferential of f at x," not "the partial derivative of f at x." One subgradient is a number; the subdifferential is a set. These definitions agree with source 8 below.

**How to think about it.** Fix x and a candidate slope g. Let y range over the entire domain. The expression `f(x) + g(y−x)` is a function of y. It equals f(x) at y = x automatically. The test is whether it stays at or below f at every other y. Equality away from the base is allowed: for |x| at base zero, g = 1 gives line height 2 at target y = 2, equal to the graph height 2. One failing target disproves the candidate. Several passing targets do not prove it. A slope in this definition has the same units as a derivative: output per input.

**By hand, every step.** First test `g = 1/2` for |x| at base x = 0. At target y = 2:

1. The base height is `f(0) = 0`. (Absolute value.)
2. The displacement is `2 − 0 = 2`. (Subtraction.)
3. The slope times displacement is `(1/2)·2 = 1`. (Multiplication.)
4. The line height is `0 + 1 = 1`. (Addition.)
5. The graph height is `|2| = 2`. (Absolute value.)
6. The gap is `2 − 1 = 1`, which is nonnegative. (Subtraction and comparison.)

Now prove this same g works for **every** target.

1. At y ≥ 0, the graph is y. (Definition of absolute value.)
2. Subtract the line: `y − y/2 = y/2`. (Collect like terms.)
3. This gap is nonnegative because y ≥ 0. (Multiplication by a positive number.)
4. At y < 0, the graph is −y. (Definition of absolute value.)
5. Subtract the line: `−y − y/2 = −3y/2`. (Collect like terms.)
6. This gap is positive because y is negative. (Sign rule.)

The two cases cover every real y, so 1/2 is a subgradient. Check the negative side independently at y = −2: the line is −1 and the graph is 2, leaving gap 3.

Refute `g = 3/2` with one target, y = 2.

1. Its line height is `(3/2)·2 = 3`. (Multiplication; base height is zero.)
2. The graph height is 2. (Absolute value.)
3. The required comparison is `2 ≥ 3`, which is false. (Order.)

The line crosses above the graph. As a separate check, the gap is `2 − 3 = −1`, so it fails the nonnegative-gap test.

Find **all** supporting slopes, keeping the same base zero.

1. The definition reduces to `|y| ≥ gy` for every y. (Substitute x = 0.)
2. For y > 0 it reads `y ≥ gy`. (Positive branch of absolute value.)
3. Divide by positive y: `1 ≥ g`. (Division preserves order.)
4. For y < 0 it reads `−y ≥ gy`. (Negative branch.)
5. Divide by negative y: `−1 ≤ g`. (Division reverses order.)
6. At y = 0 it reads `0 ≥ 0`, with no extra restriction. (Substitution.)
7. Both restrictions together give `−1 ≤ g ≤ 1`. Conversely, these restrictions make both branch inequalities hold. Thus `∂f(0) = [−1, 1]` for f(x) = |x|. (Necessary and sufficient conditions.)

Read `[−1, 1]` as "the closed interval from minus one to one": it includes the endpoints and every number between them. It is not a choice between only −1 and 1.

At a differentiable point of a convex function on an open domain, the only subgradient is the derivative: `∂f(x) = {f′(x)}`. Braces denote a set; here `{f′(x)}` has the single member f′(x). The earlier first-order theorem assumed differentiability throughout its convex open domain. Direction 1 of its proof needs differentiability only at the base point x. Here is that step with its assumptions exposed:

1. Fix any target y in the domain, put d = y−x, and choose 0 < t ≤ 1. The segment remains in the domain. (Convex domain.)
2. Convexity gives `f(x+td) ≤ (1−t)f(x) + t f(y)`. (Chord inequality.)
3. Subtract f(x), then divide by positive t: `[f(x+td)−f(x)]/t ≤ f(y)−f(x)`. (Order preserved.)
4. Let t approach zero from above. Differentiability at x gives the left limit `f′(x)d`; no derivative at y or any other point is needed. (Derivative along a fixed direction.)
5. Rearrange: `f(y) ≥ f(x) + f′(x)(y−x)`. (Add f(x).)

Taking g = f′(x) therefore meets the global support definition even if f has corners elsewhere. For example, |x| is differentiable at x = 1. Its slope 1 gives the line `1 + (y−1) = y`, and `|y| ≥ y` for every y, including the corner y = 0.

For completeness, uniqueness in one variable also uses tools already taught. If g is any subgradient, substitute y = x+h into its inequality and subtract f(x). For h > 0, division gives `[f(x+h)−f(x)]/h ≥ g`. Let h approach zero from above to get f′(x) ≥ g. For h < 0 the division reverses the inequality. The limit from below gives f′(x) ≤ g. Thus g = f′(x). The open domain allows both signs of h. Check on f(x) = x² at x = 2: its supporting slope is 4, and the gap at any target y is `(y−2)²`, nonnegative. At y = 3 that gap is 1.

**In Python, line by line.** [run here] The code checks the specific targets in the hand calculations. The proof above, rather than this finite list, establishes the whole interval.

<!-- run:048-19 -->
```python
from fractions import Fraction

for g in (Fraction(1, 2), Fraction(3, 2)):
    for y in (Fraction(-2), Fraction(0), Fraction(2)):
        height = abs(y)
        line = g * y
        print(f"g={g}, y={y}: graph={height}, line={line}, gap={height - line}, holds={height >= line}")
print("smooth check at x=2, target=3: gap =", 3**2 - (2**2 + 4 * (3 - 2)))
```
<!-- out:048-19 -->
```text
g=1/2, y=-2: graph=2, line=-1, gap=3, holds=True
g=1/2, y=0: graph=0, line=0, gap=0, holds=True
g=1/2, y=2: graph=2, line=1, gap=1, holds=True
g=3/2, y=-2: graph=2, line=-3, gap=5, holds=True
g=3/2, y=0: graph=0, line=0, gap=0, holds=True
g=3/2, y=2: graph=2, line=3, gap=-1, holds=False
smooth check at x=2, target=3: gap = 1
```

- The outer loop fixes a slope g, first 1/2 and then 3/2.
- The inner loop assigns −2, 0, and 2 to the target `y`.
- `height = abs(y)` evaluates the graph. `line = g*y` evaluates the supporting-line candidate at base zero.
- The print line displays both heights, their difference, and the comparison. Say `height >= line` as "the graph is at least the line."
- The last line checks the smooth example with the already computed slope 4. It gives the same gap as the completed square.

**Picture.** In the left panel, the blue dashed line with slope 1/2 stays at or below the black graph. The red dotted line with slope 3/2 rises above it on the right. The grey horizontal line is another valid support, with slope 0. All meet at the same base point. Line style and labels distinguish the candidates as well as colour.

![Supporting lines for absolute value at zero, ReLU at zero, and the positive-label hinge at score one; absolute value shows a valid slope one half and an invalid slope three halves](../../figures/048_subgradient_support.png)

**Common mistake.** Accepting g = 3/2 because it passes at y = −2. Snippet 048-19 prints `holds=True` there, then `holds=False` at y = 2. Repair the quantifier: a subgradient must support every target, not one chosen side.

**Why a researcher cares.** A supporting line gives a global lower bound for a convex loss even at a corner. That is the meaning of "subgradient choice" in the [perceptron tutorial](../../documents/06_perceptron/TUTORIAL.md). Choosing a value from an interval is additional information about the algorithm; the loss alone does not select that value.

#### Idea 3: ReLU, the hinge, a tie between branches, and vectors

**Say it aloud.** Define the **rectified linear unit**, or **ReLU**, by `r(x) = max(0, x)`: "r of x is the larger of zero and x." Define the **hinge loss** by `ℓ(s) = max(0, 1−ys)`: "ell of s is the larger of zero and one minus y times s." Here s is a real-valued **score**, a model's numerical prediction before a class decision; y is a fixed class **label**, either −1 or +1. The product ys is the **margin**, a signed score that is positive when the score agrees with the label. This y is a label, not the varying target from Idea 2. Do not read `max` as "add," or `1−ys` as `(1−y)s`.

**How to think about it.** Ask which input varies and where the two formulas tie, meaning that they have equal value. ReLU changes branch at x = 0. The hinge changes branch where ys = 1. At fixed y, both are maxima of affine functions, hence convex; we justify the maximum rule below. The **perceptron criterion** is `max(0, −ys)`. Its two branches tie when −ys = 0, so its corner is at margin 0; the hinge ties when 1−ys = 0, at margin 1. In several variables a slope becomes a vector and a line becomes a plane; the same global lower-bound test will decide validity.

**By hand, every step.** For ReLU at zero, take width h = 1/2.

1. At the left point, `r(−1/2) = 0`. (Maximum of zero and a negative number.)
2. Subtract r(0) = 0: the output change is 0. (Subtraction.)
3. Divide by −1/2: the left quotient is 0. (Division.)
4. At the right point, `r(1/2) = 1/2`. (Maximum.)
5. Subtract r(0): the output change is 1/2. (Subtraction.)
6. Divide by 1/2: the right quotient is 1. (Division.)

The same calculation holds for every positive h. There is no ordinary derivative at zero. Let t be any target input and g a candidate support at base zero. The definition reads `r(t) ≥ r(0) + g(t−0)`. Since r(0) = 0, it reduces to `r(t) ≥ gt`. Negative targets t < 0 have r(t) = 0, so they require `0 ≥ gt`; dividing by t < 0 gives g ≥ 0. Positive targets require `t ≥ gt`; dividing by t > 0 gives g ≤ 1. Zero adds no restriction. Therefore `∂r(0) = [0, 1]`. Check by another route: for any g in that interval, gt ≤ 0 when t ≤ 0 and gt ≤ t when t ≥ 0. Both are at most r(t).

For the hinge, first fix label y = +1, so `ℓ(s) = max(0, 1−s)`.

1. At score 0 the loss is `max(0, 1) = 1`. (Substitution and maximum.)
2. At score 1 the loss is `max(0, 0) = 0`. (Substitution.)
3. At score 2 the loss is `max(0, −1) = 0`. (Substitution.)
4. For scores below 1, the formula 1−s has slope −1. (Derivative of an affine function.)
5. Above 1, the constant formula 0 has slope 0. (Derivative of a constant.)
6. Let d be the displacement from base score 1, so the target score is `1+d`. (Define the target.)
7. The target's affine branch is `1−(1+d) = 1−1−d = −d`, so `ℓ(1+d) = max(0, −d)`. (Distribute the minus sign, then cancel.)
8. The supporting line there is `ℓ(1) + g((1+d)−1)`. Substitute ℓ(1) = 0 to get `0 + g((1+d)−1)`. (Base value.)
9. Cancel the ones in the displacement: the line height is `0 + gd = gd`. (Additive inverses.)
10. Thus the support condition is `max(0, −d) ≥ gd` for every d. (Compare graph and line.)
11. For d < 0, divide `−d ≥ gd` by d: g ≥ −1. (Reverse order.)
12. For d > 0, divide `0 ≥ gd` by d: g ≤ 0. (Preserve order.)
13. At d = 0 the comparison is `0 ≥ 0`. Thus the allowable slopes at score 1 form `[−1, 0]`. Each slope in this interval satisfies both sign cases, so the conditions are also sufficient.

For example g = −1/2 predicts line heights 1/2, 0, −1/2 at scores 0, 1, 2; the graph heights above are 1, 0, 0. The direct support comparisons check the slope independently of the branch derivatives. If y = −1 instead, the formula is `max(0, 1+s)`. Its corner is at s = −1, and its slopes go from 0 to 1, giving `[0, 1]`. The same two-sign argument proves this interval.

To write the full rule, let θ (theta) range from zero to one. **Set-builder notation** `{expression : condition}` means the set of all values of the expression satisfying the condition; read the colon as "such that." Thus `{−θy : 0 ≤ θ ≤ 1}` contains all values −θy as θ runs over [0,1]. For y = +1 this is [−1,0]; for y = −1 it is [0,1]. Braces do not restrict the number of members. For either fixed label, the full rule is

$$\partial\ell(s)=
\begin{cases}
\{-y\},&ys<1,\\
\{-\theta y:0\le\theta\le1\},&ys=1,\\
\{0\},&ys>1.
\end{cases}$$

Say "below margin one, the only slope is minus y; at margin one, every weighted choice between minus y and zero is allowed; above margin one, the only slope is zero." The letter θ (theta) is a mixing weight between zero and one. The middle line names a set; it does not pick θ for you.

Here is the general **maximum rule** for two differentiable convex functions a and b on ℝ. Let m(t) = max(a(t), b(t)). A branch is **active** at x if its value equals m(x). If a(x) > b(x), differentiability makes both branches continuous at x. Their positive difference therefore stays positive on a small open interval around x. On that interval m equals a, so m′(x) = a′(x). Since m is convex, as proved below, Idea 2 gives `∂m(x) = {a′(x)}`. A different branch may win far away without changing this local derivative. Interchange a and b for the other strict inequality. At a tie a(x) = b(x),

$$\partial m(x)=\{\theta a'(x)+(1-\theta)b'(x):0\le\theta\le1\}.$$

Read this as "all weighted means of the two branch slopes, with nonnegative weights adding to one." This set is the interval between the slopes, including both ends. Do not say "the derivative is their average": a tie permits every such weight and may have no derivative. Source 8, §3.4, states the full rule. We prove that every displayed choice is valid; the general claim that there are no additional choices is stated here. The direct sign arguments above already prove completeness for ReLU and the scalar hinge.

First check that a maximum of convex functions is convex. Fix endpoints u, v and a weight 0 ≤ τ ≤ 1; read τ as "tau." Name the segment point p = (1−τ)u + τv.

1. Convexity of a gives `a(p) ≤ (1−τ)a(u) + τa(v)`. (Chord inequality.)
2. The maximum gives `a(u) ≤ m(u)` and `a(v) ≤ m(v)`. Multiply these by nonnegative 1−τ and τ, then add: `(1−τ)a(u) + τa(v) ≤ (1−τ)m(u) + τm(v)`. (Order preserved.)
3. Combine the bounds: `a(p) ≤ (1−τ)a(u) + τa(v) ≤ (1−τ)m(u) + τm(v)`. (Transitivity.)
4. The same steps for b give `b(p) ≤ (1−τ)b(u) + τb(v) ≤ (1−τ)m(u) + τm(v)`. (Convexity of b and the maximum.)
5. Both a(p) and b(p) are at most that last number. Their maximum is also at most it: `m((1−τ)u + τv) ≤ (1−τ)m(u) + τm(v)`. This is convexity of m. (Definition of maximum.)

To prove a mixed slope is valid at a tie:

1. The preceding section gives `a(t) ≥ a(x) + a′(x)(t−x)`. (First-order inequality for convex a.)
2. Since m(t) ≥ a(t) and a(x) = m(x), obtain `m(t) ≥ m(x) + a′(x)(t−x)`. (Order and the tie.)
3. Applying the same argument to b gives `m(t) ≥ m(x) + b′(x)(t−x)`. (First-order inequality for convex b.)
4. Multiply the first bound by θ ≥ 0 and the second by 1−θ ≥ 0. (Nonnegative scaling.)
5. Add them. (Addition of inequalities.)
6. The left side becomes m(t), since the weights add to one. The right side becomes `m(x) + θa′(x)+(1−θ)b′(x) (not included in public edition)`. (Collect terms.)

This is the subgradient definition. As a check, branches 0 and x have slopes 0 and 1, whose weighted means give the already proved interval [0, 1]. Branches x and −x give [−1, 1] for |x|.

In several variables, define a **subgradient vector** g at vector x by

$$f(z)\ge f(x)+g^\top(z-x)\quad\text{for every vector }z\in\mathbb R^n.$$

Read "f of z is at least f of x plus g dotted with the displacement z minus x, for every vector z in R n." By meaning: a plane through the graph stays at or below it everywhere. The dot product multiplies matching coordinates and adds them, as in lesson 022. It produces one number, not a vector of separate comparisons.

At a differentiable point of convex f, `∂f(x) = {∇f(x)}`. The chord-limit argument in Idea 2 works with vectors and gives ∇f(x) as a support using differentiability only at x. To prove that any other support g must equal it, vary one coordinate at a time:

1. Fix a coordinate i. Let eᵢ be the vector with 1 in coordinate i and 0 in every other coordinate. For example, e₂ = (0,1) in two dimensions. (Coordinate vector.)
2. Choose target `z = x + h eᵢ` for nonzero h. Only coordinate i changes, by h, so `gᵀ(z−x) = gᵀ(h eᵢ) = h gᵢ`. (Dot product.)
3. The support inequality gives `f(x+h eᵢ)−f(x) ≥ h gᵢ`. (Subtract f(x).)
4. For h > 0, divide to obtain `[f(x+h eᵢ)−f(x)]/h ≥ gᵢ`. Let h tend to zero from above: `∂f/∂xᵢ(x) ≥ gᵢ`. (Order preserved and the partial derivative.)
5. For h < 0, division reverses the inequality. Let h tend to zero from below: `∂f/∂xᵢ(x) ≤ gᵢ`. (Order reversed and the same partial derivative.)
6. Both bounds force `gᵢ = ∂f/∂xᵢ(x)`. This holds for every coordinate i, so `g = ∇f(x)`. (Coordinatewise equality.)

Here `∂f/∂xᵢ` means a partial derivative; the whole expression `∂f(x)` means the set of subgradients. The quotient notation distinguishes them. Both signs of h are allowed because x is interior.

At a tie between two differentiable convex branches, replace a′ and b′ in the maximum rule by their gradients. The weighted vectors form the line segment between those gradients, called their **convex hull**. The validity proof above works word for word with dot products. The exhaustive general rule is again the statement in source 8.

For a concrete vector example, let `f(u,v) = max(u,v)` at (0,0). Both branches have value zero, and their gradients are (1,0) and (0,1).

1. Choose θ = 1/4 and weight the first gradient: `(1/4)(1,0) = (1/4,0)`. (Scalar multiplication.)
2. Weight the second gradient by 3/4: `(3/4)(0,1) = (0,3/4)`. (Scalar multiplication.)
3. Add: g = (1/4,3/4). (Vector addition.)
4. At target z = (2,−1), the displacement from the base is (2,−1). (Vector subtraction.)
5. The first dot-product term is `(1/4)·2 = 1/2`. (Multiplication.)
6. The second term is `(3/4)·(−1) = −3/4`. (Multiplication.)
7. Add them: the supporting plane has height `1/2 − 3/4 = −1/4`. (Addition.)
8. The graph has height `max(2,−1) = 2`, which exceeds −1/4. (Maximum and comparison.)

Check globally by another route: the larger of u and v is at least every nonnegative weighted mean of u and v. In particular `max(u,v) ≥ u/4 + 3v/4` for every pair. That is this plane's support inequality, not merely a grid check.

**In Python, line by line.** [run here] The snippet checks ReLU quotients, both label signs for the hinge, and the vector example.

<!-- run:048-20 -->
```python
from fractions import Fraction

for h in (Fraction(1, 2), Fraction(1, 4)):
    left = (max(0, -h) - max(0, 0)) / (-h)
    right = (max(0, h) - max(0, 0)) / h
    print(f"ReLU h={h}: left={left}, right={right}")

for label in (1, -1):
    corner = Fraction(label)
    slope = -Fraction(label, 2)
    for score in (corner - 1, corner, corner + 1):
        loss = max(0, 1 - label * score)
        line = slope * (score - corner)
        print(f"hinge y={label}, s={score}, g={slope}: loss={loss}, line={line}, holds={loss >= line}")

theta = Fraction(1, 4)
g = (theta, 1 - theta)
target = (Fraction(2), Fraction(-1))
plane = g[0] * target[0] + g[1] * target[1]
print("max(u,v) at (0,0): g =", tuple(str(c) for c in g))
print("target (2,-1): graph =", max(target), "plane =", plane)
```
<!-- out:048-20 -->
```text
ReLU h=1/2: left=0, right=1
ReLU h=1/4: left=0, right=1
hinge y=1, s=0, g=-1/2: loss=1, line=1/2, holds=True
hinge y=1, s=1, g=-1/2: loss=0, line=0, holds=True
hinge y=1, s=2, g=-1/2: loss=0, line=-1/2, holds=True
hinge y=-1, s=-2, g=1/2: loss=0, line=-1/2, holds=True
hinge y=-1, s=-1, g=1/2: loss=0, line=0, holds=True
hinge y=-1, s=0, g=1/2: loss=1, line=1/2, holds=True
max(u,v) at (0,0): g = ('1/4', '3/4')
target (2,-1): graph = 2 plane = -1/4
```

- The first loop evaluates `max(0, input)` at each side of zero and divides by the signed increment. It prints slopes 0 and 1.
- `label` holds y, first 1 and then −1. `corner = Fraction(label)` solves ys = 1 because y² = 1 for these two labels.
- `slope = -Fraction(label, 2)` selects the middle of the allowable interval. It is a deliberate choice, not a unique derivative.
- The `score` loop evaluates one point below the corner, the corner, and one above it. `loss` is the graph height. `line` is the selected slope times displacement from the corner, where the loss is zero.
- `theta` and `g` form the two-coordinate mixed gradient. `target` holds the test point. The two products in `plane` implement the dot product without an array library.
- The last prints expose each component of g and the checked plane height. Say `tuple(str(c) for c in g)` as "display each exact component as text."

**Picture.** Return to the middle and right panels of the supporting-line figure. The middle panel shows ReLU's slopes 0 and 1 with a dashed support of slope 1/2. The right panel uses score s horizontally and hinge loss vertically, with label y = +1. Its corner is at s = 1, and the dashed support has slope −1/2. The grey horizontal dash-dot line supports each function at its zero-valued corner. Compare the location of a corner before comparing any slopes.

**Common mistake.** Reusing the negative hinge slope −1 when the label switches from +1 to −1. For y = −1 the allowable slopes at the corner are nonnegative, because that hinge rises to the right. Problem 9 below runs the wrong choice g = −1 and prints a failed support inequality. Repair the sign by differentiating with respect to s while keeping y fixed: the active affine branch has slope −y.

**Why a researcher cares.** In the [perceptron tutorial](../../documents/06_perceptron/TUTORIAL.md), hold the example vector x and label y fixed and let weights w vary. The hinge `max(0, 1−y(w·x))` has branch gradients 0 and −yx. At margin 1 its subdifferential is the segment `{−θyx: 0 ≤ θ ≤ 1}`. The perceptron criterion `max(0, −y(w·x))` has the same branch gradients, but they tie at margin 0. The tutorial's choice −yx there selects θ = 1. This statement uses the maximum rule for affine functions of w; it does not assume that every network loss is convex.

#### Idea 4: zero in the subdifferential certifies a minimum

**Say it aloud.** Read `0 ∈ ∂f(x)` as "zero belongs to the subdifferential of f at x." By meaning: "a horizontal line through this graph point is a global lower bound." A **global minimizer** x has `f(z) ≥ f(x)` for every allowed z. Say "zero is one of the subgradients," not "every subgradient is zero."

**How to think about it.** We want an equivalence, meaning two implications: zero is a subgradient exactly when x is a minimizer. We do not need differentiability. For |x| at zero, the interval [−1,1] contains zero and the minimum value is zero. It also contains nonzero values. For ReLU every input x ≤ 0 minimizes it, so the test does not promise uniqueness. We use the global definition throughout; a local backward value in a network will need separate care in Idea 7.

**By hand, every step.** The proof takes two lines, directly from the definition:

1. If `0 ∈ ∂f(x)`, then `f(z) ≥ f(x) + 0ᵀ(z−x) = f(x)` for every z; thus x is a minimizer. (Subgradient definition and the zero dot product.)
2. If x is a minimizer, then `f(z) ≥ f(x) = f(x) + 0ᵀ(z−x)` for every z; thus `0 ∈ ∂f(x)`. (Definition of a minimizer, then definition of a subgradient.)

In one variable replace the dot product by ordinary multiplication. Check |x| independently: |z| ≥ 0 for all z, and |0| = 0. At base x = 1, however, a slope-zero line has height 1. At target z = 0 the graph is 0, below that line, so zero is not a subgradient there. Source 8, §2.3, states the same equivalence.

**In Python, line by line.** [run here] The first row is an illustration of the valid support; the second is a counterexample to the invalid one.

<!-- run:048-21 -->
```python
from fractions import Fraction

for base in (Fraction(0), Fraction(1)):
    target = Fraction(0)
    lower_model = abs(base) + 0 * (target - base)
    print(f"abs base={base}, g=0, target=0: graph={abs(target)}, line={lower_model}, holds={abs(target) >= lower_model}")
print("abs at 0, g=1: support holds at targets -2 and 2:", abs(-2) >= 1 * (-2) and abs(2) >= 1 * 2)
```
<!-- out:048-21 -->
```text
abs base=0, g=0, target=0: graph=0, line=0, holds=True
abs base=1, g=0, target=0: graph=0, line=1, holds=False
abs at 0, g=1: support holds at targets -2 and 2: True
```

- `base` takes the two values whose optimality we compare. `target` is fixed at zero.
- `lower_model` is the candidate horizontal line's height, including the zero-times-displacement term explicitly.
- The print line compares the graph at the target with that height.
- The final line checks the two sample targets for the nonzero slope 1 at base zero. Its validity for every target was proved in Idea 2.

**Picture.** The grey horizontal support in the absolute-value panel touches the bottom of the V. Raising that line to height 1 makes it cross above the graph near zero. The difference between these two pictures is exactly the difference between the two printed rows.

**Common mistake.** "I selected g = 1 at zero, so zero cannot minimize |x|." The last output is `True`: g = 1 is a permitted choice at a point that also has g = 0. The criterion asks whether the set contains zero. It does not require every algorithmic selection to be zero. Check the whole set before drawing an optimality conclusion.

**Why a researcher cares.** This is a stopping certificate for a convex objective with corners when a global supporting subgradient is known. A nonzero selected subgradient can persist at a minimizer. A training script's field named `grad` is not by itself such a certificate; Idea 7 checks a concrete ReLU loss where its zero value has a different meaning.

#### Idea 5: a subgradient update can cross the corner or go uphill

**Say it aloud.** An **iterate** is a point produced by an algorithm. A **subgradient method** selects a subgradient g at the current point and updates `x_new = x − αg`, with positive **step size** α. Say "subtract alpha times the selected subgradient," not "take a guaranteed downhill step." In the run below x₀ is the start and update k uses αₖ = 1/k for k = 1, 2, …. Read "alpha sub k equals one over k": the steps shrink; there is no division by zero. Source 9 describes this method and its lack of a per-step descent guarantee.

**How to think about it.** For f(x) = |x|, choose g = 1 when x > 0, g = −1 when x < 0, and g = 0 at x = 0. The first two are forced by differentiability; the last is our choice from [−1,1]. Away from zero the magnitude of g stays 1 even very near the minimum. A fixed positive step can therefore jump over zero. Reducing a step when k grows can reduce those jumps. A finite trace shows behaviour; an infinite-convergence claim still needs a proof.

**By hand, every step.** Start at x₀ = 3/4 and fix α = 1/2.

1. At 3/4 the selected g is 1. (Positive branch.)
2. Multiply by α: αg = 1/2. (Multiplication.)
3. Subtract: `x₁ = 3/4 − 1/2 = 1/4`. (Common denominator.)
4. At 1/4 the selected g is still 1. (Positive branch.)
5. Subtract the same 1/2: `x₂ = 1/4 − 1/2 = −1/4`. (Subtraction.)
6. At −1/4 the selected g is −1. (Negative branch.)
7. Multiply: αg = −1/2. (Multiplication.)
8. Subtract: `x₃ = −1/4 − (−1/2) = 1/4`. (Subtracting a negative.)

We are back at exactly the same state as x₁, with the same rule. The pair ±1/4 repeats forever. The iterates do not converge and the loss stays at 1/4 after the first step. Check by another route: the positive and negative subsequences have different constant values, so the whole sequence cannot have one limit. This is a counterexample to a fixed-step convergence guarantee, not a claim that every start fails. A start at 1/2 reaches zero and stays there with our g(0) = 0.

Now use αₖ = 1/k from the same x₀.

1. At update 1, α₁ = 1 and g = 1. (Step rule and positive branch.)
2. Subtract: `x₁ = 3/4 − 1 = −1/4`. (Common denominator.)
3. At update 2, α₂ = 1/2 and g = −1. (Step rule and negative branch.)
4. Multiply: α₂g = −1/2. (Multiplication.)
5. Subtract: `x₂ = −1/4 − (−1/2) = 1/4`. (Subtraction.)
6. At update 3, α₃ = 1/3 and g = 1. (Step rule.)
7. Subtract: `x₃ = 1/4 − 1/3 = −1/12`. (Common denominator 12.)
8. At update 4, α₄ = 1/4 and g = −1. (Step rule.)
9. Subtract: `x₄ = −1/12 − (−1/4) = 1/6`. (Common denominator 12.)

Check distances by a separate recurrence: away from zero, `|x_k| = ||x_{k−1}| − α_k|`. For update 4 it gives `|1/12 − 1/4| = 1/6`, agreeing with the direct update. The loss increased from 1/12 to 1/6 on that step. Shrinking steps do not imply decreasing losses at every step.

Here is a proof that the 1/k rule with this sign selection converges to zero for |x|, from any finite start.

1. If a point reaches zero, our choice g(0) = 0 keeps it there. (Update rule.)
2. Otherwise the sign cannot stay positive forever: the successive subtractions have total `Σ 1/k`, which is unbounded. The same argument with additions rules out staying negative forever. (Update rule.)
3. To justify that sum without assuming a series theorem, let j = 0, 1, 2, … label groups. Group j contains the terms with `2ʲ+1 ≤ k ≤ 2ʲ⁺¹`. For j = 0 this is k = 2; for j = 1 it is k = 3, 4. The inclusive count is `2ʲ⁺¹ − (2ʲ+1) + 1 = 2·2ʲ − 2ʲ − 1 + 1 = 2ʲ`. Each term 1/k is at least `1/2ʲ⁺¹`, since its positive denominator is at most 2ʲ⁺¹. The group sum is therefore at least `2ʲ·(1/2ʲ⁺¹) = 2ʲ/(2·2ʲ) = 1/2`. After any M complete groups the sum is at least M/2, which exceeds any fixed bound for large enough M. Removing finitely many initial terms still leaves arbitrarily many whole groups. (Counting and a lower bound.)
4. At a crossing on update k, the old distance is less than the step 1/k. The new distance is `1/k − |x_{k−1}|`, hence less than 1/k. (Subtraction across zero.)
5. Fix any desired distance ε > 0. Choose an integer N large enough that 1/N < ε. There is either a hit at zero or a crossing with k ≥ N, by steps 1–3. (The step sizes tend to zero.)
6. After that crossing, a step that does not cross reduces the distance. A step that crosses leaves distance less than its step size, which is at most 1/N < ε. Thus every later point stays within ε of zero. (The two cases.)
7. Every positive ε has such a tail. This proves xₖ → 0, and therefore |xₖ| → 0. (Definition of convergence.)

This proof concerns |x| and the stated selection. It is not a convergence theorem for arbitrary neural-network training.

**In Python, line by line.** [run here] All iterates printed below are exact fractions. There is no rounding edge and no random seed is needed. The last comparison uses the exact bound 1/1000, not a near-zero floating-point printout.

<!-- run:048-22 -->
```python
from fractions import Fraction

def subgradient(x):
    if x > 0:
        return 1
    if x < 0:
        return -1
    return 0

for mode in ("fixed 1/2", "1/k"):
    x = Fraction(3, 4)
    print(mode, "k=0 x=", x)
    for k in range(1, 13):
        alpha = Fraction(1, 2) if mode == "fixed 1/2" else Fraction(1, k)
        g = subgradient(x)
        x = x - alpha * g
        print(f"k={k:2d} alpha={alpha} g={g:+d} x={x} f={abs(x)}")
    if mode == "1/k":
        for k in range(13, 1001):
            x = x - Fraction(1, k) * subgradient(x)
        print("after 1000 steps: abs(x) < 1/1000:", abs(x) < Fraction(1, 1000))
```
<!-- out:048-22 -->
```text
fixed 1/2 k=0 x= 3/4
k= 1 alpha=1/2 g=+1 x=1/4 f=1/4
k= 2 alpha=1/2 g=+1 x=-1/4 f=1/4
k= 3 alpha=1/2 g=-1 x=1/4 f=1/4
k= 4 alpha=1/2 g=+1 x=-1/4 f=1/4
k= 5 alpha=1/2 g=-1 x=1/4 f=1/4
k= 6 alpha=1/2 g=+1 x=-1/4 f=1/4
k= 7 alpha=1/2 g=-1 x=1/4 f=1/4
k= 8 alpha=1/2 g=+1 x=-1/4 f=1/4
k= 9 alpha=1/2 g=-1 x=1/4 f=1/4
k=10 alpha=1/2 g=+1 x=-1/4 f=1/4
k=11 alpha=1/2 g=-1 x=1/4 f=1/4
k=12 alpha=1/2 g=+1 x=-1/4 f=1/4
1/k k=0 x= 3/4
k= 1 alpha=1 g=+1 x=-1/4 f=1/4
k= 2 alpha=1/2 g=-1 x=1/4 f=1/4
k= 3 alpha=1/3 g=+1 x=-1/12 f=1/12
k= 4 alpha=1/4 g=-1 x=1/6 f=1/6
k= 5 alpha=1/5 g=+1 x=-1/30 f=1/30
k= 6 alpha=1/6 g=-1 x=2/15 f=2/15
k= 7 alpha=1/7 g=+1 x=-1/105 f=1/105
k= 8 alpha=1/8 g=-1 x=97/840 f=97/840
k= 9 alpha=1/9 g=+1 x=11/2520 f=11/2520
k=10 alpha=1/10 g=+1 x=-241/2520 f=241/2520
k=11 alpha=1/11 g=-1 x=-131/27720 f=131/27720
k=12 alpha=1/12 g=-1 x=2179/27720 f=2179/27720
after 1000 steps: abs(x) < 1/1000: True
```

- `subgradient(x)` implements the three choices. Each `return` supplies an integer g; it does not change x.
- `mode` selects a schedule. `x = Fraction(3, 4)` restarts each run from the same exact point.
- `range(1, 13)` counts updates 1 through 12. `alpha` holds either 1/2 or the exact fraction 1/k.
- `g = subgradient(x)` reads the old point. `x = x - alpha*g` then replaces it with the new point. Say "assign the updated value to x."
- The print shows k, the used step, the selected g, the new iterate, and its absolute value. `+d` prints the sign on the integer g.
- The final loop continues only the diminishing-step run through update 1000. Its Boolean comparison is a finite check. The proof above establishes the infinite limit.

**Picture.** The left panel plots the first iterates against update number k, including k = 0. Blue circles use step 1/2 and settle into a fixed jump across zero. Orange squares use 1/k and have smaller later jumps. The right panel plots the absolute values farther into the run. The horizontal line for the fixed schedule stays above zero; the diminishing schedule approaches zero. Both axes are linear. The plotted trajectories illustrate the proofs rather than replace them.

![Subgradient iterates for absolute value from three quarters: a fixed half step alternates between plus and minus one quarter, while one-over-k steps produce diminishing distances from zero](../../figures/048_subgradient_steps.png)

**Common mistake.** "A subgradient always points uphill, so its negative points downhill for small enough steps." Even this local directional claim can fail in two variables. Take `F(u,v) = max(u, −2u+v)` at (0,0). This convex function is the maximum of two affine branches. Their gradients are (1,0) and (−2,1). The first branch is active, so g = (1,0) is a subgradient. Direct verification needs no rule: `F(u,v) ≥ u = F(0,0) + (1,0)·(u,v)` everywhere.

For any α > 0, a negative-subgradient step gives `(0,0) − α(1,0) = (−α,0)`. The first branch there is −α. The second branch there is 2α. Their maximum is 2α, strictly above the starting value 0. Thus **every positive step along this selected negative subgradient increases the function**. The base is not a minimum: at (−1,−4), the branches are −1 and −2, so F = −1. A different direction can decrease it. This function is unbounded below; the example proves failure of descent, not a convergence result.

The following additional [run here] snippet checks the counterexample at three step sizes.

<!-- run:048-23 -->
```python
from fractions import Fraction

def f(u, v):
    return max(u, -2 * u + v)

for alpha in (Fraction(1, 2), Fraction(1, 10), Fraction(1, 100)):
    u, v = -alpha, Fraction(0)
    print(f"alpha={alpha}: point=({u},{v}), f={f(u, v)}, above f(0,0)={f(u, v) > f(0, 0)}")
print("another direction: f(-1,-4) =", f(-1, -4))
```
<!-- out:048-23 -->
```text
alpha=1/2: point=(-1/2,0), f=1, above f(0,0)=True
alpha=1/10: point=(-1/10,0), f=1/5, above f(0,0)=True
alpha=1/100: point=(-1/100,0), f=1/50, above f(0,0)=True
another direction: f(-1,-4) = -1
```

Here `f` evaluates the two branches and returns the larger. Each `alpha` is positive and exact. Assigning `u, v = -alpha, Fraction(0)` forms the negative-subgradient step. The print compares its value with `f(0, 0)`. The last line verifies a lower value in a different direction. Repair the mistake by remembering the direction of the support inequality: it bounds the graph **below**, and does not upper-bound the value reached by a step.

**Why a researcher cares.** A rising loss after a subgradient step does not by itself identify an implementation bug. Source 9, §2.1, explicitly treats this behaviour. In research runs, record the selected subgradient and step rule as well as the objective. The fixed-step trace above and the two-variable counterexample fail descent for different reasons: overshooting in the first, a non-descent direction in the second.

#### Idea 6: what a library returns at exactly zero

**Say it aloud.** A **backward value** is the number a differentiation library supplies for propagating a sensitivity through an operation. At a differentiable point it uses the derivative. At a corner it needs a convention. Read "minimum-norm subgradient" as "a permitted subgradient with smallest norm." For one number g the norm is |g|, its distance from zero. Do not say "minimum subgradient": the smallest number in [−1,1] is −1, but its smallest-norm member is 0.

**How to think about it.** Keep three objects separate: the set of mathematically valid supports, the selection made by the library for this operation, and the ordinary derivative, which need not exist. PyTorch's [Autograd mechanics, “Gradients for non-differentiable functions”](https://docs.pytorch.org/docs/2.15/notes/autograd.html#gradients-for-non-differentiable-functions) says [from docs]:

> “If the function is convex (at least locally), use a subgradient of minimum norm.”

This is rule 2, after using the ordinary derivative when it exists. The documentation was opened on 2026-12-08. It describes elementary operations, such as one call to ReLU. “Locally convex” means convex on a neighbourhood of the input. It does not claim that chaining those choices minimizes the norm of a subgradient of an entire network. We check `torch.relu` and `torch.abs` themselves, with an exactly representable zero input.

**By hand, every step.**

1. For |x| at zero, the permitted set is [−1,1]. (Idea 2.)
2. Zero is in that set and has norm |0| = 0. (Membership and absolute value.)
3. Every nonzero member has positive norm. (Absolute value.)
4. Thus the minimum-norm choice is 0. (Minimum comparison.)
5. For ReLU at zero, the set is [0,1]. (Idea 3.)
6. The same norm comparison selects 0. (Repeat steps 2–4.)

As an independent mathematical check, the selected slope gives the horizontal line 0, which lies at or below both nonnegative graphs. This establishes support, not differentiability. The one-sided quotients remain unequal.

**In Python, line by line.** [run here] This snippet uses PyTorch, not NumPy. A **tensor** stores numerical data with a shape, the list of axis lengths. A scalar tensor stores one number with no axes, so its shape is the empty tuple `()`. A one-element vector instead has one axis of length one, shape `(1,)`. The argument `dtype=torch.float64` selects a 64-bit binary floating-point representation (source 11); it represents zero exactly. `requires_grad=True` asks the library to record operations for a backward calculation. The code compares its results with zero directly, so no rounding in a printed decimal can hide a nonzero result. No model, data, training loop, GPU, or random draw is needed.

<!-- run:048-24 -->
```python
import torch

for name, operation in (("relu", torch.relu), ("abs", torch.abs)):
    x = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    value = operation(x)
    value.backward()
    print(f"{name}(0): value == 0: {value.item() == 0.0}, gradient == 0: {x.grad.item() == 0.0}")
```
<!-- out:048-24 -->
```text
relu(0): value == 0: True, gradient == 0: True
abs(0): value == 0: True, gradient == 0: True
```

- `import torch` loads the installed tensor and automatic differentiation library.
- The loop pairs a printable name with a callable operation.
- `torch.tensor(0.0, dtype=torch.float64, requires_grad=True)` makes a scalar tensor (shape `()`) holding exactly zero. `requires_grad=True` asks PyTorch to record operations for a later backward calculation.
- `value = operation(x)` computes a scalar output (shape `()`).
- `value.backward()` propagates an output sensitivity of one and stores the resulting input sensitivity in `x.grad` (shape `()`). This is the scalar backward use of the chain rule from lesson 046, with the operation's corner convention.
- `.item()` extracts a Python number. Each `== 0.0` tests equality with zero before printing `True` or `False`. A one-decimal display alone would not do this: both 0.0 and 0.01 format as `0.0`. The direct comparisons establish exact zeros in these stored results; they do not establish differentiability.
- A fresh tensor is created on each pass, so gradients from the two operations do not accumulate into the same input.

**Picture.** In the support figure, the grey horizontal dash-dot lines in the first two panels are the returned choices. Compare them with the other valid lines: the library returns one value, not the whole set. Neither black graph becomes differentiable because the horizontal line was selected.

**Common mistake.** "PyTorch returned exactly zero, so the derivative exists and equals zero." Compare snippet 048-24 with the unequal slopes in snippets 048-18 and 048-20. The output agrees with the documented convention and disagrees with the assertion of an ordinary derivative. Repair the statement: "The backward rule returns zero at this corner."

**Why a researcher cares.** The [automatic differentiation tutorial](../../documents/01_automatic_differentiation/TUTORIAL.md) quotes this minimum-norm convention. [Chapter 3's feed-forward layer](../../../tutorial/03_neural_networks_from_zero.md) uses ReLU between affine maps, and `PositionwiseFeedForward.forward` in [the Transformer implementation](../../../code/transformer.py) calls `F.relu` at line 123. A **preactivation** is the input to the activation, before applying ReLU. A zero preactivation therefore has a specific backward rule. That local rule is the connection to the tutorial, not a proof about the full training loss.

#### Idea 7: a ReLU network does not inherit convex optimality

**Say it aloud.** Say "ReLU is convex as a function of its scalar input; a general ReLU network and its training objective need not be convex." A **network** composes parameterized functions such as affine maps and activations. A **training objective** assigns a loss to its predictions. Do not say "all the activations are convex, so the network loss is convex." The first clause alone does not imply the second.

**How to think about it.** Ask which variable the claim concerns. Even as a function of its input, a network can negate a ReLU output: `−max(0,x)` has a downward corner and fails convexity. For optimization, the variable of interest is the parameter. Take one training input fixed at 1, one weight w, prediction `max(0,w)`, and target 1. Its squared loss is `L(w) = (max(0,w)−1)²`. This small example has a corner and lets us test the full claim directly.

**By hand, every step.** Check the convex chord inequality for this loss at endpoints −1 and 1.

1. At w = −1 the prediction is 0. (ReLU.)
2. Subtract target 1: the error is −1. (Subtraction.)
3. Square the error: L(−1) = 1. (Squaring.)
4. At w = 1 the prediction is 1. (ReLU.)
5. Subtract target 1: the error is 0. (Subtraction.)
6. Square: L(1) = 0. (Squaring.)
7. Average the endpoints: the midpoint weight is 0. (Arithmetic mean.)
8. At that weight the prediction is 0, so L(0) = 1 by the same subtraction and square as steps 2–3.
9. Average the endpoint losses: the chord height is `(1+0)/2 = 1/2`. (Arithmetic mean.)
10. Convexity would require `1 ≤ 1/2`, which is false. (Chord inequality.)

Check by a different route whether the library's zero backward value at w = 0 could be a global support. At target w = 1 it would require `L(1) ≥ L(0) + 0·(1−0)`, or `0 ≥ 1`. That fails. The zero returned at this corner is therefore **not a subgradient of the full loss under the global definition used here**.

There is a useful logical distinction. The two-line equivalence in Idea 4 follows from a global support inequality; its algebra remains true even if one extends that definition to nonconvex functions. What fails for a general ReLU network is the premise that a library backward value is such a global supporting subgradient. Consequently the usable guarantee "this computed zero certifies a global minimum" does not transfer. Here zero from ReLU's local backward rule is multiplied by the outer loss slope −2, giving zero, while a strictly lower loss exists at w = 1.

**In Python, line by line.** [run here] The first half evaluates the mathematical loss directly. The second asks PyTorch for its backward value at the corner.

<!-- run:048-25 -->
```python
import torch

def loss(w):
    return (max(0, w) - 1) ** 2

left, right = -1, 1
midpoint = (left + right) / 2
chord = (loss(left) + loss(right)) / 2
print("endpoint losses:", loss(left), loss(right))
print("midpoint loss:", loss(midpoint), "chord height:", chord)
print("convex chord inequality holds:", loss(midpoint) <= chord)
w = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
value = (torch.relu(w) - 1) ** 2
value.backward()
print("at w=0: backward value =", w.grad.item(), "loss =", value.item())
print("at w=1: loss =", loss(1))
print("zero global support inequality holds at target 1:", loss(1) >= loss(0))
```
<!-- out:048-25 -->
```text
endpoint losses: 1 0
midpoint loss: 1 chord height: 0.5
convex chord inequality holds: False
at w=0: backward value = 0.0 loss = 1.0
at w=1: loss = 0
zero global support inequality holds at target 1: False
```

- `loss(w)` defines the whole loss using plain Python. Its argument is the weight; the training input and target are fixed.
- `left`, `right`, `midpoint`, and `chord` form a single convexity test. All arithmetic in this test is exactly representable in binary floating point.
- The first three prints expose the two endpoint losses, midpoint loss, chord height, and failed comparison.
- `w` is a fresh scalar tensor (shape `()`) with recording enabled. `value` is the same scalar loss expressed with `torch.relu`.
- `value.backward()` applies the recorded backward rules. The zero input sensitivity is printed alongside loss 1, then compared with loss 0 at weight 1.
- The last comparison explicitly rejects the proposed global support. The one counterexample proves failure; no training run is being inferred.

**Picture.** In the left panel below, the horizontal axis is the step size along the chosen direction for F from Idea 5; the increasing line shows F(−α,0) = 2α. In the right panel, the horizontal axis is weight w and the black curve is L(w). The midpoint marker lies above the dashed chord joining w = −1 and w = 1. The dotted horizontal line is the false global support from a returned zero. It crosses above the curve to the right of zero. These panels show two distinct limitations: a valid subgradient need not give descent, and a network's backward value need not be a global support.

![Left: a selected negative subgradient makes a convex two-variable function increase for every positive step size. Right: a one-ReLU squared loss violates the convex chord inequality, and the zero backward value at its corner does not support the full graph](../../figures/048_subgradient_limits.png)

**Common mistake.** "The backward value is zero at w = 0, so training found a global minimum." Snippet 048-25 prints backward value 0.0 with loss 1.0, then a lower loss 0 at w = 1. Repair the reasoning by identifying the whole objective and checking the hypothesis of a global support. An elementary operation's convention is insufficient.

**Why a researcher cares.** Use the [perceptron tutorial](../../documents/06_perceptron/TUTORIAL.md) to see a chosen subgradient for a convex maximum of affine functions of the weights. Use the [automatic differentiation tutorial](../../documents/01_automatic_differentiation/TUTORIAL.md) to see how a library handles a corner in a computation. Both uses are valid, with different conclusions. For the ReLU feed-forward layer in [Chapter 3](../../../tutorial/03_neural_networks_from_zero.md), the library's local choice still applies; a global minimum certificate for the network loss requires additional mathematics that this choice does not supply.


## For C² functions convexity is equivalent to positive-semidefinite Hessians

Keep D open and convex, and assume f is C² there. If f is convex, the first-order bound at a gives

```text
f(a+tv)−f(a)−t∇f(a)ᵀv ≥ 0.
```

Taylor expansion, division by t² for nonzero t, and the limit t→0 give `(1/2)vᵀH_f(a)v≥0`. Every direction v is allowed for sufficiently small t because a is interior. Thus the Hessian is positive semidefinite at every point.

Conversely suppose every Hessian is positive semidefinite. For x,y∈D set d=y−x and g(t)=f(x+td). The segment lies in D, and `g″(t)=dᵀH_f(x+td)d≥0`. The mean value theorem makes g′ nondecreasing. Another application gives `g(1)−g(0)=g′(θ)≥g′(0)` for some 0<θ<1, unless d=0 when the desired inequality is immediate. This is the first-order supporting inequality, so f is convex.

The condition concerns the entire domain, not only one candidate minimum. Positive diagonal entries alone are insufficient: [[2,4],[4,2]] has a negative eigenvalue, despite its positive diagonal. A zero Hessian eigenvalue does not by itself violate convexity; affine functions have zero Hessians everywhere.

### Step by step: convexity and positive-semidefinite Hessians

This part turns the theorem into a test you can run: compute the Hessian at every point of the domain and check that no eigenvalue is negative anywhere. It works the test by hand on three functions and slows both directions of the proof.

#### Idea 1: the test, and the word "everywhere"

**Say it aloud.** Read `vᵀH_f(a)v ≥ 0` as "v transpose, the Hessian of f at a, v, is at least zero". By meaning: "the second derivative of f along the line through a in the direction v is not negative". Say "the Hessian is positive semidefinite at every point of the domain" in full. The words "at every point" are part of the statement. Positive semidefinite means all eigenvalues are ≥ 0 (lesson 047).

**How to think about it.** Ask these questions in order.

1. *How does this differ from lesson 047's test?* There the Hessian was examined at one critical point and the verdict was local. Here the Hessian is examined at every point of the domain, critical or not, and the verdict is global: convex or not convex on D.
2. *What must be checked?* For each point a of D, the eigenvalues of H_f(a). For a quadratic function the Hessian is one constant matrix, so one eigenvalue calculation settles it. For other functions the Hessian depends on a and the check is over all a.
3. *Are zero eigenvalues allowed?* Yes. An affine function has the zero Hessian everywhere and is convex. A zero Hessian eigenvalue does not rule out strict convexity or a strict minimum. For example, f(x) = x⁴ has f″(0) = 0, but f(x) > f(0) for every x ≠ 0. Its tangent gap is `y⁴ − x⁴ − 4x³(y − x) = (y − x)²[(y + x)² + 2x²]`, strictly positive when y ≠ x. The strict version of the two-support proof is worked below. A zero Hessian eigenvalue does rule out a positive strong-convexity constant on an open region containing that point: the later strong-convexity test requires every eigenvalue there to be at least μ > 0.
4. *What refutes convexity?* One point and one direction with vᵀH_f(a)v < 0.

**By hand, every step.** Why does the quartic's strict tangent inequality give strict convexity?

1. When y ≠ x, `(y − x)² > 0`. The other factor `(y + x)² + 2x²` is positive too: if it were zero, both squares would be zero, forcing x = 0 and y = 0, contrary to y ≠ x. Thus the tangent gap is positive at every distinct base and target. (Squares and their equality cases.)
2. Fix distinct endpoints x, y and 0 < t < 1. Put `z = (1 − t)x + ty`. Then `z − x = t(y − x) ≠ 0` and `z − y = (1 − t)(x − y) ≠ 0`, so z differs from both endpoints. (Subtract and factor.)
3. Use the strict tangent bound with base z and target x: `f(x) > f(z) + f′(z)(x − z)`. Use it again with the same base and target y: `f(y) > f(z) + f′(z)(y − z)`. (Step 1.)
4. Multiply these inequalities by 1 − t and t respectively. Both weights are positive, so both inequalities remain strict. Add them to get `(1 − t)f(x) + t f(y) > f(z) + f′(z)[(1 − t)(x − z) + t(y − z)]`. (Positive scaling and addition.)
5. The bracket is `(1 − t)x + ty − z = z − z = 0`. The result is `f(z) < (1 − t)f(x) + t f(y)`, the strict chord inequality. (Cancellation and the definition of strict convexity.)

Check with x = 0, y = 2, t = 1/2: z = 1, the two tangent gaps at base z are 3 and 11, and their weighted sum is `(3 + 11)/2 = 7`. Directly, the chord gap is `(0 + 16)/2 − 1 = 7`. Say the conclusion as "at every interior point between distinct endpoints, the graph lies strictly below the chord."

**By hand, every step.** Three functions.

*Function 1:* `f(x, y) = 3x² + 2xy + 3y²` on ℝ².

1. Hessian `[[6, 2], [2, 6]]` at every point (lesson 047).
2. Eigenvalues 8 and 4 (lesson 047). Both positive.
3. Positive definite at every point, so positive semidefinite at every point. f is convex on ℝ².

*Function 2:* `f(x, y) = x² + 4xy + y²` on ℝ².

1. Hessian `[[2, 4], [4, 2]]` at every point. This is the original text's example of positive diagonal entries.
2. Determinant `4 − 16 = −12 < 0`, so the eigenvalues have opposite signs; they are 6 and −2 (lesson 047).
3. Direction with negative form: the eigenvector (1, −1). `vᵀHv = (1, −1)·(2 − 4, 4 − 2) = (1, −1)·(−2, 2) = −4 < 0`.
4. Not positive semidefinite. f is not convex. A failing chord, to confirm: the points (1, −1) and (−1, 1) have `f = 1 − 4 + 1 = −2` each, and their midpoint (0, 0) has f = 0, above the chord height −2.

*Function 3:* `f(w₁, w₂) = (w₁w₂ − 1)²` on ℝ².

1. Write r = w₁w₂ − 1. `∂f/∂w₁ = 2r·w₂` and `∂f/∂w₂ = 2r·w₁`. (Chain rule: the derivative of r² is 2r times the derivative of r.)
2. `∂²f/∂w₁² = 2w₂·w₂ = 2w₂²`. (Differentiate 2(w₁w₂ − 1)w₂ in w₁: the factor w₂ is constant, and r gives w₂.)
3. `∂²f/∂w₁∂w₂ = 2w₁·w₂ + 2r = 4w₁w₂ − 2`. (Product rule on 2r·w₂ in w₂: r gives w₁, times w₂; plus r times 1; then substitute r = w₁w₂ − 1.)
4. `∂²f/∂w₂² = 2w₁²`.
5. Hessian: `[[2w₂², 4w₁w₂ − 2], [4w₁w₂ − 2, 2w₁²]]`. It changes from point to point.
6. At (1, 1): `[[2, 2], [2, 2]]`, eigenvalues 4 and 0. Positive semidefinite at this point.
7. At (0, 0): `[[0, −2], [−2, 0]]`, eigenvalues 2 and −2. Not positive semidefinite at this point.
8. One point with a negative eigenvalue is enough: f is not convex on ℝ². The Hessian at the minimizer (1, 1) gave no warning of this. That is the difference between "at one point" and "everywhere".

#### Idea 2: the proof in both directions

**How to think about it.** Both directions pass through the one-variable restriction of lesson 047: fix a line, look at f along it, and use one-variable calculus.

*Direction 1. Assume f is convex and C². Show every Hessian is positive semidefinite.* Fix a point a and a direction v.

1. Tangent bound at base a, target a + tv: `f(a + tv) − f(a) − t∇f(a)ᵀv ≥ 0`. *Uses convexity (previous section). The target is in D for small t because D is open: every point of D has a neighbourhood inside D.*
2. Lesson 047's Taylor formula with h = tv: `f(a + tv) = f(a) + t∇f(a)ᵀv + (t²/2)vᵀH_f(a)v + R(tv)`, where `R(tv)/t² → 0`. *Uses C².*
3. Substitute step 2 into step 1: `(t²/2)vᵀH_f(a)v + R(tv) ≥ 0`.
4. Divide by t² > 0: `(1/2)vᵀH_f(a)v + R(tv)/t² ≥ 0`.
5. Let t → 0: the second term tends to 0, so `(1/2)vᵀH_f(a)v ≥ 0`.

*Direction 2. Assume every Hessian is positive semidefinite. Show the tangent bound, hence convexity.* Fix x, y in D with d = y − x ≠ 0, and let φ(t) = f(x + td) for 0 ≤ t ≤ 1. (The original text calls this function g.)

1. The segment is in D. *Uses convexity of the set D.*
2. `φ″(t) = dᵀH_f(x + td)d ≥ 0` for every t in [0, 1]. *Uses lesson 047's formula and the assumption, at every point of the segment. This is why the assumption is needed everywhere and not at one point.*
3. A function whose derivative is ≥ 0 on an interval is nondecreasing there (lesson 042, from the mean value theorem). Applied to φ′, whose derivative is φ″: φ′ is nondecreasing.
4. Mean value theorem for φ on [0, 1]: `φ(1) − φ(0) = φ′(θ)·(1 − 0)` for some θ strictly between 0 and 1.
5. φ′ is nondecreasing and θ > 0: `φ′(θ) ≥ φ′(0)`.
6. Translate: `φ(1) = f(y)`, `φ(0) = f(x)`, `φ′(0) = ∇f(x)ᵀd`. So `f(y) − f(x) ≥ ∇f(x)ᵀ(y − x)`: the tangent bound. The previous section showed that the tangent bound at every base point gives convexity.

**In Python, line by line.** The snippet uses NumPy to compute the smallest Hessian eigenvalue over a grid of points for the three functions. `numpy.linalg.eigvalsh` returns the eigenvalues of a symmetric matrix in ascending order, so entry 0 is the smallest.

<!-- run:048-03 -->
```python
import numpy as np


def hessian_bowl(x, y):
    return np.array([[6.0, 2.0], [2.0, 6.0]])


def hessian_saddle(x, y):
    return np.array([[2.0, 4.0], [4.0, 2.0]])


def hessian_product(w1, w2):
    return np.array([[2 * w2 * w2, 4 * w1 * w2 - 2], [4 * w1 * w2 - 2, 2 * w1 * w1]])


points = [(i / 2, j / 2) for i in range(-4, 5) for j in range(-4, 5)]
for name, hessian in (("3x^2 + 2xy + 3y^2", hessian_bowl), ("x^2 + 4xy + y^2", hessian_saddle),
                      ("(w1 w2 - 1)^2", hessian_product)):
    smallest = [(np.linalg.eigvalsh(hessian(a, b))[0], (a, b)) for a, b in points]
    value, where = min(smallest)
    negative = sum(1 for v, _ in smallest if v < -1e-12)
    print(f"{name:18s} smallest eigenvalue over {len(points)} points: {value + 0.0:8.4f} at {where}"
          f"   points with a negative eigenvalue: {negative}")

for w in [(1.0, 1.0), (0.0, 0.0), (2.0, 0.5)]:
    print("(w1 w2 - 1)^2 at", w, "eigenvalues", np.round(np.linalg.eigvalsh(hessian_product(*w)), 4) + 0.0)
```
<!-- out:048-03 -->
```text
3x^2 + 2xy + 3y^2  smallest eigenvalue over 81 points:   4.0000 at (-2.0, -2.0)   points with a negative eigenvalue: 0
x^2 + 4xy + y^2    smallest eigenvalue over 81 points:  -2.0000 at (-2.0, -2.0)   points with a negative eigenvalue: 81
(w1 w2 - 1)^2      smallest eigenvalue over 81 points: -10.0000 at (-2.0, 2.0)   points with a negative eigenvalue: 67
(w1 w2 - 1)^2 at (1.0, 1.0) eigenvalues [0. 4.]
(w1 w2 - 1)^2 at (0.0, 0.0) eigenvalues [-2.  2.]
(w1 w2 - 1)^2 at (2.0, 0.5) eigenvalues [0.  8.5]
```

- Each `hessian_...` function returns the 2 × 2 Hessian at a point as a NumPy array. The first two ignore the point, because those Hessians are constant.
- `points` holds 81 grid points with coordinates from −2 to 2.
- `smallest = [(eigenvalue, point), ...]` pairs the smallest eigenvalue at each point with the point. `min(smallest)` compares the pairs by their first entry, so it finds the most negative curvature on the grid and where it occurs.
- `negative` counts the grid points where the smallest eigenvalue is below zero (below −10⁻¹², to ignore rounding).
- Reading the output: the bowl has smallest eigenvalue 4 at every point, and no negative ones: convex. The saddle has −2 at every point: not convex. The product loss has negative curvature at most grid points; the grid's most negative value is at a corner.
- The last loop prints the eigenvalues of the product loss at three points: (1, 1) and (2, 0.5) are minimizers with one zero eigenvalue each (4 and 8.5 are the others), and (0, 0) has eigenvalues −2 and 2.

A grid can refute convexity with one negative value. It cannot prove convexity, because it visits finitely many points. For the bowl the proof is that the Hessian is the same matrix everywhere.

**Common mistake.** The wrong move is to check the Hessian only at the minimizer and conclude "the loss is convex". For `(w₁w₂ − 1)²` the Hessian at the minimizer (1, 1) has eigenvalues 0 and 4, with no negative one, and the function is still not convex: the snippet reports a negative eigenvalue at most grid points. You notice the mistake by the words: "positive semidefinite at the minimum" is a statement about one point. The repair is to state the region: "the Hessian is positive semidefinite at every point of D", and to check it over D.

**Why a researcher cares.** This test is how convexity is established for the classical losses. For least squares the Hessian is XᵀX at every point (lesson 047, Problem 6), and `vᵀXᵀXv = ‖Xv‖² ≥ 0`, so the loss is convex whatever the data. A network loss can have negative Hessian eigenvalues in parts of parameter space. The two-weight example has one at the origin, which rules out global convexity for that loss. What survives is local: near a minimizer where the Hessian is positive definite, the loss behaves like a convex quadratic, and the quadratic analysis at the end of this lesson describes gradient descent there. [Chapter 18, section 18.2](../../../tutorial/18_optimization_deep_dive.md) studies such a quadratic for that reason.

## A Lipschitz gradient controls the approximation error

The gradient is **L-Lipschitz** on D if one finite L satisfies

```text
‖∇f(y)−∇f(x)‖ ≤ L‖y−x‖       for all x,y∈D.
```

We use a positive valid bound L when dividing by it. This assumption is often called **L-smoothness** in optimization. Here “smooth” names this specific inequality, rather than meaning infinitely differentiable. Convexity alone does not supply such a global bound. For e^x, the gradient change from x to x+1 is (e−1)e^x, unbounded as x grows.

Assume the segment from x to y lies in D and put d=y−x. Gradient Lipschitzness implies gradient continuity. The chain rule and fundamental theorem therefore give

```text
f(y)−f(x)−∇f(x)ᵀd
 = ∫_0^1 [∇f(x+td)−∇f(x)]ᵀd dt.
```

Cauchy–Schwarz bounds the integrand's absolute value by Lt‖d‖². Integrating yields the **descent lemma**:

```text
|f(y)−f(x)−∇f(x)ᵀd| ≤ (L/2)‖d‖².
```

In particular the tangent prediction plus `(L/2)‖d‖²` is an upper bound. Convexity was not used in this derivation. The segment and the same L must remain valid throughout the proposed move.

### Step by step: a Lipschitz gradient and the descent lemma

This part finds the Lipschitz constant of a gradient by hand for the quadratic, slows the integral proof of the descent lemma, and shows a function whose gradient has no such constant.

#### Idea 1: the gradient cannot change faster than L per unit distance

**Say it aloud.** Read `‖∇f(y) − ∇f(x)‖ ≤ L‖y − x‖` as "the norm of the gradient at y minus the gradient at x is at most L times the norm of y minus x". By meaning: "moving the point by a distance changes the gradient by at most L times that distance". Say "the gradient is L-Lipschitz" (pronounced "LIP-shits") or "f is L-smooth". Read `∇f(y) − ∇f(x)` as a change in gradients. Do not read it as the gradient at y − x: for most functions `∇f(y) − ∇f(x)` and `∇f(y − x)` are different vectors.

**How to think about it.** Ask these questions in order.

1. *What kind of object is L?* One nonnegative number that works for every pair of points in D. If L works, every larger number works too. The smallest valid L is the most informative.
2. *What are its units?* Gradient change per distance: the units of a second derivative. L is a bound on curvature.
3. *How is it found for a C² function?* The gradient's rate of change is the Hessian. If D is open and convex and every eigenvalue of every Hessian on D lies between −L and L, then L is valid (proved below after the quadratic example). Convexity of D is needed because the argument follows the straight segment from x to y, and every point of that segment must be in D, where the Hessian bound holds. Without it the claim fails: on D = (−2, −1) ∪ (1, 2) take f(x) = 0 for x < 0 and f(x) = 10x for x > 0. Then f″ = 0 everywhere on D, so every eigenvalue lies in [−1, 1], yet `|f′(1.1) − f′(−1.1)| = |10 − 0| = 10`, which is larger than `1·|1.1 − (−1.1)| = 2.2`. The gradient jumps across the gap, where no Hessian is checked.
4. *What is the smallest example?* f(x) = (λ/2)x²: the gradient is λx, the change is λ(y − x), and L = |λ|.
5. *What is it not saying?* "Smooth" here does not mean "has derivatives of all orders". e^x has derivatives of all orders and no global L. And L-smoothness says nothing about convexity: −x² is 2-smooth.

**By hand, every step.** For `f = 3x² + 2xy + 3y²` the gradient is `(6x + 2y, 2x + 6y)`, which is the matrix H = [[6, 2], [2, 6]] applied to the point. So `∇f(b) − ∇f(a) = H(b − a)`. Take a = (0, 0) and three targets.

1. b = (1, 1): gradient change `H(1, 1) = (8, 8)`, norm `8√2`. Distance `‖(1, 1)‖ = √2`. Ratio 8.
2. b = (1, −1): gradient change `H(1, −1) = (4, −4)`, norm `4√2`. Distance √2. Ratio 4.
3. b = (1, 0): gradient change `H(1, 0) = (6, 2)`, norm `√(36 + 4) = √40 ≈ 6.325`. Distance 1. Ratio 6.325.
4. The largest ratio found is 8, along the eigenvector with the largest eigenvalue.
5. No direction does worse. Write d = b − a in eigenvector coordinates (z₁, z₂) from lesson 047: `d = z₁q₁ + z₂q₂` with the unit eigenvectors `q₁ = (1, 1)/√2` and `q₂ = (1, −1)/√2`. These two are orthonormal (each has length 1 and they are perpendicular), so `‖d‖² = dᵀd = z₁²q₁ᵀq₁ + 2z₁z₂q₁ᵀq₂ + z₂²q₂ᵀq₂ = z₁²·1 + 2z₁z₂·0 + z₂²·1 = z₁² + z₂²`. With the unnormalized vectors (1, 1) and (1, −1) this would fail: `‖a(1, 1) + b(1, −1)‖² = (a + b)² + (a − b)² = 2a² + 2b²`. In the orthonormal coordinates, `Hd = 8z₁q₁ + 4z₂q₂` has coordinates (8z₁, 4z₂), so `‖Hd‖² = 64z₁² + 16z₂² ≤ 64(z₁² + z₂²) = 64‖d‖²`. Taking square roots, `‖Hd‖ ≤ 8‖d‖`.
6. So L = 8 is valid, and no smaller number is (step 1 attains it). For a quadratic with positive semidefinite Hessian, the smallest Lipschitz constant of the gradient is the largest eigenvalue.

**By hand, every step.** Now allow the Hessian to change along the segment. Assume f is C² on the open convex domain D and every Hessian eigenvalue has absolute value at most L ≥ 0. Fix x, y in D and put d = y − x. If d = 0, both sides of the Lipschitz inequality are zero. Otherwise:

1. Parametrize the segment by `p(t) = x + td`, for 0 ≤ t ≤ 1. Every p(t) is in D. (Convexity of D.)
2. Let `G_i(t) = ∂f/∂x_i(p(t))`, the i-th gradient component along the segment. The chain rule gives `G_i′(t) = Σ_j (H_f(p(t)))_{ij} d_j`: row i of the Hessian dotted with d. (The Hessian is the derivative of the gradient, lesson 047.)
3. The Hessian entries are continuous because f is C². Apply the fundamental theorem of calculus to each G_i and collect the coordinates: `∇f(y) − ∇f(x) = ∫₀¹ H_f(x + td)d dt`. The integral of a vector means integrate each coordinate. (Lesson 044.)
4. Fix one t. Its Hessian is real symmetric, so lesson 047 supplies an orthonormal eigenbasis q₁, …, q_n with eigenvalues λ₁, …, λ_n. Write `d = Σ_i c_i q_i`. Then `H_f(p(t))d = Σ_i λ_i c_i q_i`. This basis may change with t; we only use it at this one point. (Spectral theorem.)
5. Orthonormality gives `‖H_f(p(t))d‖² = Σ_i λ_i²c_i² ≤ L²Σ_i c_i² = L²‖d‖²`. Taking nonnegative square roots gives `‖H_f(p(t))d‖ ≤ L‖d‖`. (The eigenvalue bound and norm preservation.)
6. A vector integral satisfies `‖∫₀¹ v(t) dt‖ ≤ ∫₀¹ ‖v(t)‖ dt`. To see why, name the integral w. If w = 0 the inequality holds. Otherwise put u = w/‖w‖. Then `‖w‖ = uᵀw = ∫₀¹ uᵀv(t) dt ≤ ∫₀¹ ‖v(t)‖ dt`, because ‖u‖ = 1. (Linearity and Cauchy–Schwarz.)
7. Apply step 6 to step 3, then use step 5 at every t: `‖∇f(y) − ∇f(x)‖ ≤ ∫₀¹ ‖H_f(x + td)d‖ dt ≤ ∫₀¹ L‖d‖ dt = L‖d‖ = L‖y − x‖`. (Integrate a constant over an interval of length one.)

This proves the claimed Lipschitz bound. Convexity of the function was not assumed; convexity of its domain kept the whole segment inside the bound. For the earlier quadratic the Hessian is constant, so the integral in step 3 reduces to H d, agreeing with the direct calculation. Source 2's Lemma 2.6 states the corresponding result for a differentiable vector map on all of ℝⁿ.

**Say it aloud.** Read the identity in step 3 as "the gradient at y minus the gradient at x equals the integral from zero to one of the Hessian at x plus t times d, applied to d, with respect to t." By meaning: "add the changes of the gradient along the whole segment." A Hessian bound only at the starting point cannot bound that integral.

For f(x) = e^x: the gradient is e^x. Between x and x + 1 it changes by `e^(x+1) − e^x = (e − 1)e^x`, over a distance of 1. At x = 0 the ratio is about 1.718; at x = 5 about 255; at x = 10 about 37,848 (`(e − 1)e¹⁰ ≈ 37,847.68`, rounded to the nearest whole number). Any finite list of these ratios has a finite bound. No single L bounds the ratios for all x, because `(e − 1)e^x → ∞` as x → ∞.

#### Idea 2: the descent lemma, proved slowly

**Say it aloud.** Read `|f(y) − f(x) − ∇f(x)ᵀd| ≤ (L/2)‖d‖²` as "the absolute value of f of y minus f of x minus the gradient at x dotted with d is at most L over two times the squared norm of d". By meaning: "the error of the first-order model at distance ‖d‖ is at most half of L times the distance squared". The useful half for optimization is the upper bound: `f(y) ≤ f(x) + ∇f(x)ᵀd + (L/2)‖d‖²`.

**How to think about it.** Lesson 047 gave the error of the first-order model as `(1/2)dᵀHd` at an intermediate point. If no Hessian has an eigenvalue larger than L in size, that is at most (L/2)‖d‖². The lemma states the same conclusion without assuming second derivatives exist: it needs only the Lipschitz inequality. The proof replaces "Taylor with a Hessian" by "an integral of the gradient's change".

**By hand, every step.** Assume the segment from x to y lies in D, d = y − x, and φ(t) = f(x + td).

1. `φ′(t) = ∇f(x + td)ᵀd`. (Chain rule, lesson 046.)
2. `f(y) − f(x) = φ(1) − φ(0) = ∫₀¹ φ′(t) dt = ∫₀¹ ∇f(x + td)ᵀd dt`. (Fundamental theorem of calculus, lesson 044. It needs φ′ continuous, which holds because a Lipschitz gradient is continuous.)
3. The number `∇f(x)ᵀd` does not depend on t, so it equals `∫₀¹ ∇f(x)ᵀd dt`. (The integral of a constant over an interval of length 1 is the constant.)
4. Subtract step 3 from step 2: `f(y) − f(x) − ∇f(x)ᵀd = ∫₀¹ [∇f(x + td) − ∇f(x)]ᵀd dt`. (Linearity of the integral.)
5. Bound the integrand: `|[∇f(x + td) − ∇f(x)]ᵀd| ≤ ‖∇f(x + td) − ∇f(x)‖·‖d‖`. (Cauchy–Schwarz, lesson 022.)
6. `‖∇f(x + td) − ∇f(x)‖ ≤ L‖(x + td) − x‖ = L·t·‖d‖`. (The Lipschitz inequality, applied to the points x + td and x. *This is where the hypothesis is used, once for each t.*)
7. So the integrand is at most `L t ‖d‖²` in absolute value.
8. `|∫₀¹ (integrand) dt| ≤ ∫₀¹ L t ‖d‖² dt = L‖d‖² ∫₀¹ t dt = L‖d‖²·(1/2)`. (The absolute value of an integral is at most the integral of the absolute value; and ∫₀¹ t dt = 1/2.)
9. Conclusion: `|f(y) − f(x) − ∇f(x)ᵀd| ≤ (L/2)‖d‖²`. Convexity was not used anywhere.

Numbers for the quadratic with L = 8, base a = (1, 0), target b = (0, 0), d = (−1, 0). The previous section found `f(b) − f(a) − ∇f(a)ᵀd = 0 − 3 − (−6) = 3`. The lemma's bound is `(8/2)·‖d‖² = 4·1 = 4`. And 3 ≤ 4. With d along the top eigenvector the bound is attained: base (0, 0), target (1, 1): the error is `f(1, 1) − 0 − 0 = 8`, and the bound is `4·2 = 8`.

**In Python, line by line.** The snippet estimates L by sampling pairs of points, checks the lemma on the same pairs, and repeats the ratio calculation for e^x. It uses the standard library's `random` module with a fixed seed, so the sample is the same on every run.

<!-- run:048-04 -->
```python
import math
import random


def f(p):
    return 3 * p[0] ** 2 + 2 * p[0] * p[1] + 3 * p[1] ** 2


def grad(p):
    return (6 * p[0] + 2 * p[1], 2 * p[0] + 6 * p[1])


def norm(v):
    return math.sqrt(v[0] ** 2 + v[1] ** 2)


random.seed(0)
largest_ratio = 0.0
largest_lemma_ratio = 0.0
for _ in range(20000):
    a = (random.uniform(-3, 3), random.uniform(-3, 3))
    b = (random.uniform(-3, 3), random.uniform(-3, 3))
    d = (b[0] - a[0], b[1] - a[1])
    ga, gb = grad(a), grad(b)
    ratio = norm((gb[0] - ga[0], gb[1] - ga[1])) / norm(d)
    model_error = abs(f(b) - f(a) - (ga[0] * d[0] + ga[1] * d[1]))
    largest_ratio = max(largest_ratio, ratio)
    largest_lemma_ratio = max(largest_lemma_ratio, model_error / norm(d) ** 2)
print("largest gradient-change ratio in 20000 pairs:", round(largest_ratio, 4), " (L = 8)")
print("largest model error / |d|^2:", round(largest_lemma_ratio, 4), " (L / 2 = 4)")

for x in (0, 5, 10, 20):
    print(f"e^x: gradient change from {x} to {x + 1} over distance 1 = {math.exp(x + 1) - math.exp(x):.4g}")
print("e^3 - e^2 =", round(math.exp(3) - math.exp(2), 4), "  but e^(3 - 2) =", round(math.exp(1), 4))
```
<!-- out:048-04 -->
```text
largest gradient-change ratio in 20000 pairs: 8.0  (L = 8)
largest model error / |d|^2: 4.0  (L / 2 = 4)
e^x: gradient change from 0 to 1 over distance 1 = 1.718
e^x: gradient change from 5 to 6 over distance 1 = 255
e^x: gradient change from 10 to 11 over distance 1 = 3.785e+04
e^x: gradient change from 20 to 21 over distance 1 = 8.337e+08
e^3 - e^2 = 12.6965   but e^(3 - 2) = 2.7183
```

- `random.seed(0)` fixes the random sequence. `random.uniform(-3, 3)` returns a float between −3 and 3.
- Each pass of the loop draws two points a and b, forms d = b − a, and computes two ratios. `ratio` is the size of the gradient change divided by the distance: the quantity the Lipschitz inequality bounds by L. `model_error / norm(d) ** 2` is the first-order model's error divided by the squared distance: the quantity the descent lemma bounds by L/2.
- `max(largest_ratio, ratio)` keeps the largest value seen so far.
- Reading the output: the largest sampled ratios print as 8.0 and 4.0 after rounding to four decimals. Among 20,000 pairs some lie almost exactly along the top eigenvector, so the samples come very close to the bounds L = 8 and L/2 = 4. They approach the bounds from below; the hand argument shows that no pair can pass them.
- The loop shows increasing gradient changes at x = 0, 5, 10, 20. Unboundedness follows from `(e − 1)e^x → ∞` as x → ∞: the fixed factor e − 1 is positive. Four printed values alone do not prove that limit.
- The last line shows the misreading named in "Say it aloud": the change in gradients `e³ − e²` is about 12.7, while the gradient at the difference, `e^(3−2)`, is about 2.718.

**By hand, every step.** Before reading the picture, check its new function `f(x) = √(1 + x²)` on ℝ.

1. Rewrite the square root as `(1 + x²)^(1/2)`. (Power notation.)
2. Differentiate the outer power and then the inside: `f′(x) = (1/2)(1 + x²)^(−1/2)·2x = x(1 + x²)^(−1/2)`. (Chain rule.)
3. Differentiate this product: `f″(x) = (1 + x²)^(−1/2) − x²(1 + x²)^(−3/2)`. (Product and chain rules.)
4. Factor `(1 + x²)^(−3/2)`: the remaining factor is `(1 + x²) − x² = 1`. Thus `f″(x) = (1 + x²)^(−3/2)`. (Factoring and cancellation.)
5. Since 1 + x² ≥ 1, we have `0 < f″(x) ≤ 1` everywhere. The Hessian test gives convexity; the absolute curvature bound gives L = 1 on all of ℝ. (The two tests above.)
6. At x = 2, `f′(2) = 2/√5`. The step with α = 1 is `2 − 2/√5 ≈ 1.105573` (six decimal places). (Substitution into the update.)
7. Name the upper model `U(s) = f(2) + f′(2)(s − 2) + (1/2)(s − 2)²`. The descent lemma with L = 1 gives f(s) ≤ U(s) for every s. (Upper bound with base 2.)
8. At the proposed new point `s = 2 − f′(2)`, the displacement is `s − 2 = −f′(2)`. Substitute into the model: `U(2 − f′(2)) = f(2) − [f′(2)]² + (1/2)[f′(2)]² = f(2) − [f′(2)]²/2`. (Substitution and collection of square terms.)
9. Therefore `f(2) − f(2 − f′(2)) ≥ f(2) − U(2 − f′(2)) = [f′(2)]²/2 = (2/√5)²/2 = (4/5)/2 = 2/5`. This is a guaranteed decrease, not an equality for the actual function decrease. (Subtract an upper bound, then evaluate.)
10. Check the location independently: `U′(s) = f′(2) + (s − 2)` and `U″(s) = 1`. Setting U′(s) = 0 gives s = 2 − f′(2), the same point, and positive second derivative makes it the model's minimum. (Differentiate the quadratic model.)

Say `f″(x) = (1 + x²)^(−3/2)` as "f double prime of x equals the quantity one plus x squared raised to minus three halves": the positive curvature never exceeds one.

**Picture.** Look first at the solid curve: a convex function of one variable, `f(x) = √(1 + x²)`, whose second derivative is at most 1, so L = 1. The round marker is the current point x = 2. Two models are built there. The dashed straight line is the tangent: by convexity the curve lies above it. The dash-dot parabola is the descent lemma's upper bound, `f(2) + f′(2)(x − 2) + (L/2)(x − 2)²`: the curve lies below it. The function is sandwiched in the shaded band between the two. The square marker is the lowest point of the parabola, at `x = 2 − f′(2)/L`: that is one gradient step with step size 1/L. The vertical arrow shows the decrease the lemma guarantees, `f′(2)²/(2L)`; the curve at that x is lower still. The horizontal axis is x and the vertical axis is the function value. Conclude that a gradient step with step size 1/L minimizes a quadratic model that is known to lie above the function, and that is why it must go down.

![A convex curve with a marked point at x equals 2, its tangent line below the curve, a parabola above the curve touching it at the marked point, the band between them shaded, and the lowest point of the parabola marked as the gradient step of size one over L](../../figures/048_upper_lower.png)

**Common mistake.** The wrong move is to use a Lipschitz constant measured in one region for a step that leaves the region. For e^x on the interval [0, 1] the constant L = e ≈ 2.718 is valid (the second derivative e^x is at most e there). A step that lands at x = 5 has left the interval: there the second derivative is `e⁵ ≈ 148.4`, more than fifty times the constant 2.718, and over the unit interval [5, 6] the gradient changes by `e⁶ − e⁵ ≈ 255` (snippet 048-04). The lemma's last sentence in the original text says it: "The segment and the same L must remain valid throughout the proposed move." You notice the mistake when a guaranteed decrease fails to appear. The repair is to state the region with the constant ("L = e ≈ 2.718 on [0, 1]"; the rounded number 2.718 itself is slightly below e and so is not a valid constant) and to check that the step stays inside.

**Why a researcher cares.** L is the number that limits the learning rate: the next section shows that a step size below 2/L is guaranteed to decrease the loss. A nonconvex loss may or may not have a global L. The product loss `(w₁w₂ − 1)²` has none: its Hessian entry 2w₁² grows without limit. The nonconvex example `cos x + x²/20` below does have a global L = 1.1. The largest algebraic Hessian eigenvalue at the current parameters is often called the **sharpness**. It is not generally a Lipschitz bound: negative eigenvalues may have greater absolute value, and a value at one point need not bound a whole step. For example, `u²/2 − 5v²` has eigenvalues 1 and −10, so its gradient changes by 10 times the distance along v, not 1. Even for x⁴, f″(1) = 12 while the gradient-change ratio from 1 to 2 is `(32 − 4)/(2 − 1) = 28`. For a C² function, bounding the absolute values of all Hessian eigenvalues by L throughout a convex region supplies a valid Lipschitz bound there. Cohen and co-authors (source 3) measured sharpness during full-batch gradient descent on neural networks and report that it rises until it stays slightly above 2 divided by the step size: the boundary for contraction of that direction in a positive-curvature quadratic model. This is an empirical observation about their runs, not a descent guarantee based on one measured eigenvalue. A learning-rate schedule such as `noam_lr` in `code/transformer.py` (line 318) changes the step size over training; assessing that schedule also needs curvature over the moves and the optimizer's update rule.

## A step-size bound gives actual descent

**Gradient descent** updates `x_{k+1}=x_k−α∇f(x_k)`, where the positive scalar α is the **step size** and k counts updates. The gradient is a derivative; this update rule is an additional algorithmic choice. With g=∇f(x) and y=x−αg, the descent lemma gives

```text
f(y) ≤ f(x) − α(1−Lα/2)‖g‖².
```

For 0<α<2/L this guarantees strict decrease whenever g≠0 and the segment stays in D. Choosing α=1/L gives `f(y)≤f(x)−‖g‖²/(2L)`. At α=2/L the bound permits equality. Above that threshold the inequality no longer guarantees descent; it does not assert that every function must increase.

On a restricted domain an unconstrained step may leave the allowed set. Neither the update formula nor convexity prevents that. The convergence results below avoid this issue by assuming D=ℝⁿ. Constraints require a different treatment.

If the objective is bounded below by f_low and these steps use α=1/L, summing the decrease inequality over k=0,…,K−1 gives `Σ_k ‖∇f(x_k)‖²≤2L(f(x_0)−f_low)`. Thus the smallest squared gradient among those K states is at most `2L(f(x_0)−f_low)/K`. This nonconvex statement concerns small gradients, not global optimality. For −x² at zero the gradient is exactly zero at a maximum.

### Step by step: a step-size bound gives actual descent

This part derives the decrease inequality by substitution, solves for the step sizes that guarantee descent, finds the step size with the best guarantee, checks all of it with numbers on the quadratic, and then follows the non-convex statement about small gradients on a function with several valleys.

#### Idea 1: the update rule

**Say it aloud.** Read `x_{k+1} = x_k − α∇f(x_k)` as "x sub k plus one equals x sub k minus alpha times the gradient of f at x sub k". By meaning: "the next point is the current point, moved against the gradient by the step size times the gradient". The Greek letter α (alpha) is the **step size**; machine-learning code calls it the **learning rate** and often writes η (eta) or `lr`. k counts updates, starting at 0.

**How to think about it.** Ask these questions in order.

1. *What kind of object is each symbol?* x_k is a point (a vector of parameters). ∇f(x_k) is a vector of the same shape. α is one positive number. The update is a vector subtraction.
2. *Why minus?* The gradient points in the direction in which f increases fastest (lesson 045). Subtracting it moves toward lower values, at least for a short step.
3. *How far does the point move?* By `α‖∇f(x_k)‖`. The distance depends on the gradient's size as well as on α: the same α gives long steps where the function is steep and short steps where it is nearly flat.
4. *What is it not saying?* The rule does not say the function decreases. That needs the inequality below and a condition on α.

#### Idea 2: the decrease inequality and the range 0 < α < 2/L

**Say it aloud.** Read `f(y) ≤ f(x) − α(1 − Lα/2)‖g‖²` as "f of y is at most f of x minus alpha times the quantity one minus L alpha over two, times the squared norm of g". The words "the quantity" mark the bracket: the factor is α(1 − (Lα)/2), not α·1 − Lα/2 and not α(1 − Lα)/2. By meaning: "one step lowers the function by at least alpha times the quantity one minus L alpha over two, times the squared gradient size".

**By hand, every step.** Start from the descent lemma's upper bound `f(y) ≤ f(x) + ∇f(x)ᵀd + (L/2)‖d‖²` and substitute the step.

1. The step is `d = y − x = −αg`, with g = ∇f(x).
2. Linear term: `∇f(x)ᵀd = gᵀ(−αg) = −α gᵀg = −α‖g‖²`.
3. Quadratic term: `(L/2)‖d‖² = (L/2)‖−αg‖² = (L/2)α²‖g‖²`. (A scalar comes out of a squared norm squared.)
4. Add: `f(y) ≤ f(x) − α‖g‖² + (L/2)α²‖g‖²`.
5. Factor `α‖g‖²` out of the last two terms: `f(y) ≤ f(x) − α(1 − Lα/2)‖g‖²`.

When is the decrease guaranteed? The subtracted quantity `α(1 − Lα/2)‖g‖²` must be positive.

1. `‖g‖² > 0` when g ≠ 0, and α > 0. So the sign is the sign of `1 − Lα/2`.
2. `1 − Lα/2 > 0`.
3. Add Lα/2 to both sides: `1 > Lα/2`.
4. Multiply both sides by the positive number 2/L: `2/L > α`.
5. So strict decrease is guaranteed for `0 < α < 2/L`.

Which α gives the largest guaranteed decrease? Maximize `c(α) = α(1 − Lα/2) = α − (L/2)α²`.

1. `c′(α) = 1 − Lα`. (Power rule.)
2. `c′(α) = 0` at `α = 1/L`.
3. `c″(α) = −L < 0`, so this is a maximum (lesson 042).
4. `c(1/L) = (1/L)(1 − 1/2) = 1/(2L)`.
5. So with α = 1/L: `f(y) ≤ f(x) − ‖g‖²/(2L)`.

Numbers. `f = 3x² + 2xy + 3y²`, L = 8, at the point (2, 0): `f = 12`, `g = (12, 4)`, `‖g‖² = 144 + 16 = 160`.

1. α = 1/8 (which is 1/L). Guarantee: `f(y) ≤ 12 − 160/16 = 2`. Actual: `y = (2, 0) − (1/8)(12, 4) = (1/2, −1/2)`, and `f(1/2, −1/2) = 3/4 − 1/2 + 3/4 = 1`. And 1 ≤ 2.
2. α = 1/4 (which is 2/L). Guarantee: `c = (1/4)(1 − 1) = 0`, so only `f(y) ≤ 12`. Actual: `y = (2 − 3, 0 − 1) = (−1, −1)`, `f = 3 + 2 + 3 = 8`. The function decreased here, but the inequality did not promise it.
3. α = 5/16 (above 2/L). `c = (5/16)(1 − 5/4) = −5/64`, so the inequality allows an increase of up to `(5/64)·160 = 12.5`: `f(y) ≤ 24.5`. Actual: `y = (2 − 15/4, −5/4) = (−7/4, −5/4)`, `f = 3·(49/16) + 2·(35/16) + 3·(25/16) = (147 + 70 + 75)/16 = 292/16 = 18.25`. The function increased from 12 to 18.25.

**In Python, line by line.** Plain Python with exact fractions: one step from (2, 0) for a range of step sizes, with the guaranteed bound beside the actual value.

<!-- run:048-05 -->
```python
from fractions import Fraction


def f(p):
    return 3 * p[0] ** 2 + 2 * p[0] * p[1] + 3 * p[1] ** 2


def grad(p):
    return (6 * p[0] + 2 * p[1], 2 * p[0] + 6 * p[1])


L = 8
x = (Fraction(2), Fraction(0))
g = grad(x)
g_squared = g[0] ** 2 + g[1] ** 2
print("start", [str(c) for c in x], " f =", f(x), " gradient", [str(c) for c in g], " squared norm", g_squared)
print("alpha   guaranteed f(y) <=   actual f(y)   decreased?   guarantee holds?")
for alpha in (Fraction(1, 32), Fraction(1, 16), Fraction(1, 8), Fraction(3, 16), Fraction(1, 4), Fraction(5, 16)):
    y = (x[0] - alpha * g[0], x[1] - alpha * g[1])
    bound = f(x) - alpha * (1 - L * alpha / 2) * g_squared
    print(f"{str(alpha):5s}   {str(bound):>18s}   {str(f(y)):>11s}   {str(f(y) < f(x)):>10s}   {str(f(y) <= bound):>16s}")
```
<!-- out:048-05 -->
```text
start ['2', '0']  f = 12  gradient ['12', '4']  squared norm 160
alpha   guaranteed f(y) <=   actual f(y)   decreased?   guarantee holds?
1/32                  61/8        121/16         True               True
1/16                   9/2          17/4         True               True
1/8                      2             1         True               True
3/16                   9/2           9/4         True               True
1/4                     12             8         True               True
5/16                  49/2          73/4        False               True
```

- `x = (Fraction(2), Fraction(0))` is the starting point, exact. `g = grad(x)` holds (12, 4) and `g_squared` holds 160.
- In the loop, `y = (...)` is one gradient step with the step size `alpha`: each coordinate of x minus alpha times the matching coordinate of g.
- `bound = f(x) - alpha * (1 - L * alpha / 2) * g_squared` is the right side of the decrease inequality.
- The last two columns are comparisons: did f decrease, and is the actual value at or below the bound.
- Reading the output: the guarantee holds on every line, including the last, because it is a true inequality for every α. It stops being useful at α = 1/4, where the bound equals the starting value 12. At α = 5/16 the bound is 49/2 = 24.5, the actual value is 73/4 = 18.25, and the function went up. The best guaranteed value, 2, is at α = 1/8; the best actual value among these step sizes is also at α = 1/8.

**Common mistake.** The wrong move is to read "the guarantee needs α < 2/L" as "every α ≥ 2/L makes the function increase". The original text warns against it: above the threshold the inequality "no longer guarantees descent; it does not assert that every function must increase". The output shows a case: at α = 1/4 = 2/L the function fell from 12 to 8. The opposite error is as common: treating 2/L as safe when L was measured somewhere else (previous section). You notice the first error by running the step; you avoid the second by naming the region where L is valid.

#### Idea 3: without convexity, the gradients become small, and that is all

**Say it aloud.** Read `Σ_k ‖∇f(x_k)‖² ≤ 2L(f(x_0) − f_low)` as "the sum over k of the squared gradient norms is at most two times L times the quantity starting value minus lower bound". The subtraction belongs inside the quantity multiplied by 2L. By meaning: "the total of all squared gradients along the run is limited by how far the function can fall". Then: "so the smallest squared gradient among the first K points is at most that limit divided by K".

**By hand, every step.** With α = 1/L each step gives `f(x_{k+1}) ≤ f(x_k) − ‖g_k‖²/(2L)`.

1. Rearrange one step: `‖g_k‖²/(2L) ≤ f(x_k) − f(x_{k+1})`.
2. Add these for k = 0, 1, …, K − 1. On the right the sum **telescopes**: `[f(x_0) − f(x_1)] + [f(x_1) − f(x_2)] + … + [f(x_{K−1}) − f(x_K)] = f(x_0) − f(x_K)`. Every intermediate value appears once with a plus sign and once with a minus sign and cancels (lesson 015).
3. `f(x_K) ≥ f_low`, so `f(x_0) − f(x_K) ≤ f(x_0) − f_low`.
4. Multiply by 2L: `Σ_k ‖g_k‖² ≤ 2L(f(x_0) − f_low)`.
5. A sum of K nonnegative numbers is at least K times the smallest of them. So `K·min_k ‖g_k‖² ≤ 2L(f(x_0) − f_low)`, and dividing by K gives the stated bound.

Nothing in these five steps used convexity. And nothing in them says where the small gradient is: at a global minimum, a local minimum, a saddle or a maximum.

**In Python, line by line.** The function `f(x) = cos x + x²/20` is not convex. Its second derivative is `−cos x + 1/10`, which lies between −0.9 and 1.1, so L = 1.1 is valid on all of ℝ. It is bounded below: cos x ≥ −1 and x² ≥ 0 give f ≥ −1, so f_low = −1 may be used. The snippet runs gradient descent with α = 1/L from three starting points.

<!-- run:048-06 -->
```python
import math


def f(x):
    return math.cos(x) + x * x / 20


def df(x):
    return -math.sin(x) + x / 10


L = 1.1
f_low = -1.0
for start in (9.5, 5.0, 0.0):
    x = start
    total = 0.0
    smallest = float("inf")
    for k in range(200):
        g = df(x)
        total += g * g
        smallest = min(smallest, g * g)
        x = x - g / L
    budget = 2 * L * (f(start) - f_low)
    print(f"start {start:4.1f}: ends at x = {x:7.4f}, f = {f(x):7.4f}, sum of g^2 = {total:.4f} <= {budget:.4f},"
          f" smallest g^2 = {smallest:.1e} <= {budget / 200:.4f}")
```
<!-- out:048-06 -->
```text
start  9.5: ends at x =  8.4232, f =  3.0085, sum of g^2 = 1.0626 <= 9.9337, smallest g^2 = 1.2e-32 <= 0.0497
start  5.0: ends at x =  2.8523, f = -0.5517, sum of g^2 = 2.8944 <= 5.5741, smallest g^2 = 1.2e-32 <= 0.0279
start  0.0: ends at x =  0.0000, f =  1.0000, sum of g^2 = 0.0000 <= 4.4000, smallest g^2 = 0.0e+00 <= 0.0220
```

- `f` and `df` are the function and its derivative. `L = 1.1` and `f_low = -1.0` are the two constants of the bound.
- For each starting point the inner loop performs 200 updates `x = x - g / L`, which is the update rule with α = 1/L. `total` accumulates the squared gradients and `smallest` keeps the smallest one.
- `budget` is the right side `2L(f(x_0) − f_low)`.
- Reading the output: in all three runs the sum of squared gradients is below the budget, and the smallest squared gradient is far below budget/200. The bound holds.
- The three runs end in three different places. From 9.5 the run ends near x = 8.42 with f ≈ 3.01. From 5.0 it ends near x = 2.85 with f ≈ −0.55, the lowest endpoint value among these three runs. From 0.0 it never moves: the derivative at 0 is exactly 0, and 0 is a local maximum (f″(0) = −0.9). All three have a tiny gradient. The finite runs alone do not establish which endpoint is near a global minimizer; the argument below does.

**By hand, every step.** Prove the global claim for `f(x) = cos x + x²/20`, instead of inferring it from the three runs. Let r denote the positive solution of `sin r = r/10` in (0, π).

1. The function is even: `f(−x) = f(x)`. It suffices to minimize it for x ≥ 0, then reflect the answer. (Cosine and a square are even.)
2. For x ≥ π, `f(x) ≥ −1 + x²/20 ≥ −1 + π²/20 = f(π)`. So no point outside [−π, π] beats f(π). (Cos x ≥ −1 and order of squares.)
3. On (0, π), define `s(x) = sin x / x`. Its endpoint limits are 1 and 0. (The sine limit at zero and sin π = 0.)
4. Differentiate: `s′(x) = (x cos x − sin x)/x²`. To find its sign, put `h(x) = sin x − x cos x`. Then h(0) = 0 and `h′(x) = x sin x > 0` on (0, π). Thus h(x) > 0 there and s′(x) < 0. (Quotient rule, product rule, and the mean value theorem.)
5. A continuous strictly decreasing s goes from 1 to 0, so it equals 1/10 at exactly one r. (Intermediate value theorem and strict monotonicity.)
6. `f′(x) = −sin x + x/10 = x(1/10 − s(x))`. This is negative before r and positive after r up to π. Hence f decreases to r and increases from r to π. In particular f(r) < f(π). (Factor x; then the derivative sign test.)
7. Combine steps 2 and 6: r minimizes f on x ≥ 0, and −r is the other global minimizer. Numerically r ≈ 2.852342 and f(r) ≈ −0.551665 (six decimal places), consistent with the run from 5.0. The proof establishes globality; the finite run supplies an approximate location.

As an independent sign check, `f″(0) = −9/10` rules out a minimum at zero, as the third run illustrates. Say "the two global minimizers are plus and minus r"; do not call the rounded endpoint an exact minimizer.

**Why a researcher cares.** This is the honest statement available for network training: under a smoothness assumption, gradient descent with a small enough step finds points with small gradient. It does not say the loss there is small. So "the gradient norm went to zero" is not evidence that training succeeded; compare the loss with a reference value. [Chapter 18, section 18.4](../../../tutorial/18_optimization_deep_dive.md) shows a real case: a Transformer trained without warmup settles at loss 2.440 with a small gradient norm, and the chapter identifies that value as the loss of a model that ignores its input (2.447), not as a good solution. The step-size range 0 < α < 2/L is the reason the first response to a diverging run in [section 18.10](../../../tutorial/18_optimization_deep_dive.md) is "lower the peak learning rate".

## Convex descent has an explicit objective-error bound

Now suppose f is differentiable and convex on ℝⁿ, its gradient is globally L-Lipschitz, and a minimizer x* exists. Set f*=f(x*) and use α=1/L. The first-order inequality gives `f(x_k)−f*≤g_kᵀ(x_k−x*)`. Combining it with descent gives

```text
f(x_{k+1})−f*
 ≤ g_kᵀ(x_k−x*) − ‖g_k‖²/(2L)
 = (L/2)(‖x_k−x*‖²−‖x_{k+1}−x*‖²).
```

The equality follows by expanding the square after substituting `x_{k+1}=x_k−g_k/L`. Sum for k=0,…,K−1. Intermediate squared distances cancel, leaving a bound of `(L/2)‖x_0−x*‖²` after dropping the nonpositive final-distance term. The objective values are nonincreasing, and every gap is nonnegative. Therefore each gap in that sum is at least the final gap, giving

```text
f(x_K)−f* ≤ L‖x_0−x*‖²/(2K),       K≥1.
```

This is an **O(1/K) objective-error guarantee**: a fixed constant divided by the number of updates bounds the error. It is not an equality predicting every observed run. The displayed result alone does not bound parameter distance or select a unique minimizer; a convex function may have a whole set of minimizers.

### Step by step: the O(1/K) objective-error bound

This part lists the three hypotheses, proves the one-step inequality with every expansion written out, shows the telescoping sum with three terms, and then measures two real runs against the bound.

#### Idea 1: what is assumed and what is promised

**Say it aloud.** Read `f(x_K) − f* ≤ L‖x_0 − x*‖²/(2K)` as "f at x sub K minus f star is at most L times the squared distance from x zero to x star, divided by two K". By meaning: "after K steps of size one over L, the objective gap is at most a fixed constant divided by K". Say "f star" for the minimum value `f* = f(x*)` and "x star" for a minimizer. The quantity `f(x_K) − f*` is the **objective gap**. "O of one over K" (read "big O of one over K") means "at most a constant times 1/K".

**How to think about it.** Ask these questions in order.

1. *What is assumed?* Three things: f is convex and differentiable on all of ℝⁿ; its gradient is L-Lipschitz on all of ℝⁿ; a minimizer x* exists. And one choice: α = 1/L.
2. *What is promised?* A bound on the objective gap after K steps. Not on the distance to x*, and not on the gradient.
3. *What kind of statement is a bound?* An inequality that holds for every function meeting the hypotheses, including the hardest ones. A particular run may be much faster. The bound cannot be used to predict a run; it can be used to rule out a claim ("after 100 steps the gap cannot exceed this").
4. *How does the bound scale?* Halving the gap bound needs twice as many steps. To make the bound ten times smaller needs ten times as many steps.

#### Idea 2: the one-step inequality

**By hand, every step.** Write g = ∇f(x_k), x⁺ = x_{k+1} = x_k − g/L, and e = x_k − x* for the current error vector. The claim is `f(x⁺) − f* ≤ (L/2)(‖e‖² − ‖x⁺ − x*‖²)`.

1. Tangent bound with base x_k and target x*: `f* ≥ f(x_k) + gᵀ(x* − x_k)`. *Uses convexity.*
2. Rearrange: `f(x_k) − f* ≤ gᵀ(x_k − x*) = gᵀe`.
3. Descent with α = 1/L: `f(x⁺) ≤ f(x_k) − ‖g‖²/(2L)`. *Uses the Lipschitz gradient (previous section).*
4. Subtract f* from both sides of step 3 and use step 2: `f(x⁺) − f* ≤ gᵀe − ‖g‖²/(2L)`.
5. Now the algebra that turns the right side into a difference of squared distances. The new error is `x⁺ − x* = e − g/L`.
6. Expand its squared norm: `‖e − g/L‖² = ‖e‖² − (2/L)gᵀe + ‖g‖²/L²`. (Square of a difference, with the dot product as the cross term.)
7. Subtract from ‖e‖²: `‖e‖² − ‖e − g/L‖² = (2/L)gᵀe − ‖g‖²/L²`.
8. Multiply by L/2: `(L/2)(‖e‖² − ‖x⁺ − x*‖²) = gᵀe − ‖g‖²/(2L)`.
9. The right side of step 8 is the right side of step 4. So `f(x⁺) − f* ≤ (L/2)(‖x_k − x*‖² − ‖x_{k+1} − x*‖²)`.

Numbers. `f = 3x² + 2xy + 3y²`, L = 8, x* = (0, 0), f* = 0, x_0 = (2, 0), g = (12, 4), x_1 = (1/2, −1/2).

1. Left side: `f(x_1) − f* = 1`.
2. `‖x_0 − x*‖² = 4`. `‖x_1 − x*‖² = 1/4 + 1/4 = 1/2`.
3. Right side: `(8/2)(4 − 1/2) = 4·(7/2) = 14`.
4. Check step 8 separately: `gᵀe − ‖g‖²/(2L) = (12·2 + 4·0) − 160/16 = 24 − 10 = 14`. It agrees.
5. `1 ≤ 14`. The inequality holds, with room to spare.

#### Idea 3: the telescoping sum

**By hand, every step.** Write `D_k = ‖x_k − x*‖²` and `gap_k = f(x_k) − f*`. The one-step inequality is `gap_{k+1} ≤ (L/2)(D_k − D_{k+1})`.

1. Write it for k = 0, 1, 2: `gap_1 ≤ (L/2)(D_0 − D_1)`, `gap_2 ≤ (L/2)(D_1 − D_2)`, `gap_3 ≤ (L/2)(D_2 − D_3)`.
2. Add: `gap_1 + gap_2 + gap_3 ≤ (L/2)(D_0 − D_1 + D_1 − D_2 + D_2 − D_3) = (L/2)(D_0 − D_3)`. (D_1 and D_2 cancel.)
3. `D_3 ≥ 0`, so `(L/2)(D_0 − D_3) ≤ (L/2)D_0`.
4. The gaps do not increase from step to step (the descent inequality) and none is negative (f* is the minimum). So each of gap_1, gap_2, gap_3 is at least gap_3, and their sum is at least `3·gap_3`.
5. `3·gap_3 ≤ (L/2)D_0`, so `gap_3 ≤ L·D_0/(2·3)`.
6. With K in place of 3: `gap_K ≤ L‖x_0 − x*‖²/(2K)`.

For the quadratic run: `L·D_0/2 = 8·4/2 = 16`, so the bound is 16/K: 16, 8, 16/3 for K = 1, 2, 3. The actual gaps (computed by hand in the last section of this lesson) are 1, 1/4, 1/16. The bound holds and is far from tight for this function.

**In Python, line by line.** Two runs. The first is the quadratic. The second is a convex function that is flat near its minimum, where gradient descent is slow: `h(x) = x⁴/4` for |x| ≤ 1 and `h(x) = |x| − 3/4` for |x| > 1. Its derivative is x³ inside and ±1 outside, which match at |x| = 1, so h′ is continuous everywhere. The second derivative is 3x² inside and 0 outside, and it does not exist at x = ±1: approaching 1 from the left, h″ tends to 3·1² = 3; from the right it is 0. So h is not C², and the C² tests of this lesson do not apply to it as they stand. Both facts still hold, by the mean value theorem applied piece by piece:

1. *Convex.* h′ is nondecreasing: x³ increases from −1 to 1 on [−1, 1], and h′ is constant (−1 or 1) outside. For any x and y, the mean value theorem gives `h(y) − h(x) = h′(θ)(y − x)` for some θ between x and y. If y > x then θ > x, so h′(θ) ≥ h′(x) and `h(y) − h(x) ≥ h′(x)(y − x)`. If y < x then θ < x, so h′(θ) ≤ h′(x), and multiplying by the negative number y − x reverses this: again `h(y) − h(x) ≥ h′(x)(y − x)`. That is the tangent bound at every base point, which the first-order section showed is convexity.
2. *L = 3.* On each of the three open pieces, |h″| ≤ 3, so the mean value theorem applied to h′ gives `|h′(v) − h′(u)| ≤ 3|v − u|` for u, v in the same piece, and by continuity of h′ also when u or v is a break point ±1. For x < y in different pieces, cut [x, y] at the break points between them, apply the bound on each part, and add (triangle inequality): the lengths of the parts add up to y − x, so `|h′(y) − h′(x)| ≤ 3(y − x)`.

The minimizer is 0, with h* = 0.

<!-- run:048-07 -->
```python
import math


def run(grad, value, start, L, steps, report):
    x = list(start)
    distance_squared = sum(c * c for c in x)
    rows = []
    for k in range(1, steps + 1):
        g = grad(x)
        x = [c - gc / L for c, gc in zip(x, g)]
        if k in report:
            rows.append((k, value(x), L * distance_squared / (2 * k)))
    return rows


def quad_value(p):
    return 3 * p[0] ** 2 + 2 * p[0] * p[1] + 3 * p[1] ** 2


def quad_grad(p):
    return [6 * p[0] + 2 * p[1], 2 * p[0] + 6 * p[1]]


def flat_value(p):
    x = p[0]
    return x**4 / 4 if abs(x) <= 1 else abs(x) - 0.75


def flat_grad(p):
    x = p[0]
    return [x**3 if abs(x) <= 1 else math.copysign(1.0, x)]


report = (1, 2, 3, 10, 100, 1000)
print("quadratic 3x^2 + 2xy + 3y^2 from (2, 0), L = 8")
for k, gap, bound in run(quad_grad, quad_value, (2.0, 0.0), 8.0, 1000, report):
    print(f"  K = {k:4d}   gap = {gap:.3e}   bound = {bound:.3e}   gap <= bound: {gap <= bound}")
print("flat-bottomed convex function from x = 2, L = 3")
for k, gap, bound in run(flat_grad, flat_value, (2.0,), 3.0, 1000, report):
    print(f"  K = {k:4d}   gap = {gap:.3e}   bound = {bound:.3e}   gap <= bound: {gap <= bound}   gap * K^2 = {gap * k * k:.3f}")
```
<!-- out:048-07 -->
```text
quadratic 3x^2 + 2xy + 3y^2 from (2, 0), L = 8
  K =    1   gap = 1.000e+00   bound = 1.600e+01   gap <= bound: True
  K =    2   gap = 2.500e-01   bound = 8.000e+00   gap <= bound: True
  K =    3   gap = 6.250e-02   bound = 5.333e+00   gap <= bound: True
  K =   10   gap = 3.815e-06   bound = 1.600e+00   gap <= bound: True
  K =  100   gap = 2.489e-60   bound = 1.600e-01   gap <= bound: True
  K = 1000   gap = 0.000e+00   bound = 1.600e-02   gap <= bound: True
flat-bottomed convex function from x = 2, L = 3
  K =    1   gap = 9.167e-01   bound = 6.000e+00   gap <= bound: True   gap * K^2 = 0.917
  K =    2   gap = 5.833e-01   bound = 3.000e+00   gap <= bound: True   gap * K^2 = 2.333
  K =    3   gap = 2.500e-01   bound = 2.000e+00   gap <= bound: True   gap * K^2 = 2.250
  K =   10   gap = 5.311e-03   bound = 6.000e-01   gap <= bound: True   gap * K^2 = 0.531
  K =  100   gap = 5.402e-05   bound = 6.000e-02   gap <= bound: True   gap * K^2 = 0.540
  K = 1000   gap = 5.583e-07   bound = 6.000e-03   gap <= bound: True   gap * K^2 = 0.558
```

- `run(grad, value, start, L, steps, report)` performs gradient descent with α = 1/L. `x` is a list of coordinates so the same code serves one or two variables. `distance_squared` is ‖x_0 − x*‖², computed once at the start; both functions have x* at the origin.
- The line `x = [c - gc / L for c, gc in zip(x, g)]` is the update: `zip` pairs each coordinate with its gradient component, and each coordinate moves by the gradient component divided by L.
- For the step numbers listed in `report`, the function stores K, the gap (the value itself, since f* = 0) and the bound.
- `math.copysign(1.0, x)` returns 1.0 with the sign of x: the derivative of |x| − 3/4.
- Reading the output, quadratic: the gap falls by a factor of 4 per step. At K = 100 it is about 2.5 × 10⁻⁶⁰, and by K = 1000 it is smaller than the smallest positive float and prints as 0. The bound falls like 1/K. The bound is true and very loose here, because this function is strongly convex (next section).
- Reading the output, flat-bottomed function: the gap falls much more slowly. In the displayed rows K = 10, 100, 1000, the last column, gap times K², stays between 0.53 and 0.56. These measurements are consistent with approximately constant-over-K² decay in that range. That is slower than any geometric decay and still faster than the 1/K bound. No inequality is violated: the bound is a worst case over all convex L-smooth functions.

**Picture.** Look first at the left panel: the gap of the flat-bottomed function (circles) and the bound 6/K (dashed line) against the step count K, both axes logarithmic. The circles lie below the line at every plotted K and approach slope −2 in the plotted range, while the line has slope −1. Then look at the right panel, for the quadratic: here the vertical axis is logarithmic and the horizontal axis is not. The squares are the measured gap, and they fall on a straight line: geometric decay. The dashed curve is the 1/K bound, which bends and stays far above. The dash-dot line is the geometric bound of the next section, `12·(1/2)^K`, closer but still above. Both examples converge faster than the 1/K guarantee: the flat-bottomed run shows approximately 1/K² decay, and the quadratic has geometric decay. This figure does not show a run that is tight in order for the 1/K bound. Which guarantee applies depends on the hypotheses the function meets.

![Left: log-log plot of the objective gap of a flat-bottomed convex function against step count, below the dashed one-over-K bound. Right: semi-log plot of the quadratic's gap falling on a straight line, far below the one-over-K bound and below the geometric bound](../../figures/048_rates.png)

**Common mistake.** The wrong move is to conclude from "the objective gap tends to zero" that "the iterates approach the minimizer I had in mind". Take `f(x, y) = x²/2`, which does not depend on y. It is convex with L = 1, and every point (0, y) is a minimizer. Gradient descent with α = 1 from (1, 5) moves to (0, 5) in one step and stays. The gap is 0. The distance to the minimizer (0, 0) is still 5. The theorem was not violated: it holds for every x* in the set of minimizers, including (0, 5). You notice the mistake by asking whether the minimizer is unique. The repair is the original text's sentence: the result "alone does not bound parameter distance or select a unique minimizer".

**Why a researcher cares.** Convergence theorems in optimization papers have this shape: hypotheses, a step-size rule, and a bound in terms of K. The convex and smooth bound here appears with the same constant as Theorem 3.4 of the handbook by Garrigos and Gower (source 2), which writes the step size as γ and the bound as `‖x_0 − x*‖²/(2γt)`; with γ = 1/L that is this lesson's `L‖x_0 − x*‖²/(2K)`. When reading such a theorem, find the three items first, then ask whether the experiment meets the hypotheses. A general network loss is not guaranteed to meet these hypotheses. Check convexity, global smoothness, and attainment separately before applying this global theorem. A local application would also require every iterate and every segment used by the proof to remain in a region where the hypotheses hold.

## Strong convexity yields a geometric bound

For μ>0, a differentiable function f on a convex open domain is **μ-strongly convex** if

```text
f(y) ≥ f(x)+∇f(x)ᵀ(y−x)+(μ/2)‖y−x‖²
```

for all x,y in its convex domain. Equivalently, `f(x)−(μ/2)‖x‖²` is convex: its first-order inequality reduces to the displayed one by expanding ‖y−x‖². For C² functions, the Hessian characterization already proved makes this equivalent to `vᵀH_f(x)v≥μ‖v‖²` everywhere.

Assume again ℝⁿ, a globally L-Lipschitz gradient, and an attained minimizer x*. Since ∇f(x*)=0, strong convexity gives `f(x)−f*≥(μ/2)‖x−x*‖²`, establishing uniqueness. Comparing the strong lower bound with the descent lemma's upper bound for any distinct pair also gives μ≤L.

At an arbitrary x, apply strong convexity with y=x* and complete a square:

```text
f* ≥ f(x)+gᵀ(x*−x)+(μ/2)‖x*−x‖²
   ≥ f(x)−‖g‖²/(2μ).
```

Hence `‖g‖²≥2μ(f(x)−f*)`. Combining this with the descent bound at α=1/L yields

```text
f(x_{k+1})−f* ≤ (1−μ/L)(f(x_k)−f*).
```

Induction gives a geometric bound `(1−μ/L)^K(f(x_0)−f*)` after K≥1 updates. If μ=L, the first update has zero objective gap. Otherwise the factor lies strictly between zero and one. The earlier strong lower bound also supplies `‖x_K−x*‖²≤2(f(x_K)−f*)/μ`. These conclusions rely on the global hypotheses just stated; local positive curvature at one point does not supply them.

### Step by step: strong convexity and the geometric bound

This part reads the strong-convexity inequality as "a parabola below the function", completes the square that gives the gradient lower bound, combines it with descent, and measures the per-step ratio on two quadratics.

#### Idea 1: a quadratic lower bound

**Say it aloud.** Read `f(y) ≥ f(x) + ∇f(x)ᵀ(y − x) + (μ/2)‖y − x‖²` as "f of y is at least f of x plus the gradient at x dotted with y minus x, plus mu over two times the squared norm of y minus x". By meaning: "the function lies above its tangent by at least a parabola of curvature mu". The Greek letter μ (mu) is the strong-convexity constant. Say "f is mu-strongly convex".

**How to think about it.** Ask these questions in order.

1. *How does this compare with plain convexity?* Plain convexity is the case μ = 0: above the tangent. Strong convexity adds a margin that grows with the square of the distance.
2. *How does it compare with L-smoothness?* The descent lemma is the mirror image: the function lies below its tangent plus a parabola of curvature L. Together: `(μ/2)‖d‖² ≤ f(y) − f(x) − ∇f(x)ᵀd ≤ (L/2)‖d‖²`. So μ ≤ L, and the pair (μ, L) brackets the curvature from below and above.
3. *How is μ found for a C² function?* It is a lower bound on every eigenvalue of every Hessian on the domain: `vᵀH_f(x)v ≥ μ‖v‖²`. For a quadratic with constant positive definite Hessian, the best μ is the smallest eigenvalue and the best L is the largest.
4. *What is it not saying?* A positive definite Hessian at one point does not give strong convexity. e^x has positive second derivative everywhere, yet no μ > 0 works on all of ℝ, because e^x tends to 0 as x → −∞.

**By hand, every step.** For `f = 3x² + 2xy + 3y²`: eigenvalues 4 and 8, so μ = 4 and L = 8. Check both bounds with base a = (1, 0) and target b = (0, 0), d = (−1, 0), where the model error was 3:

1. Lower: `(μ/2)‖d‖² = 2·1 = 2`.
2. Upper: `(L/2)‖d‖² = 4·1 = 4`.
3. `2 ≤ 3 ≤ 4`. Both hold. The error 3 is `(1/2)dᵀHd = (1/2)·6`, and 6 lies between the eigenvalues 4 and 8, as lesson 047's bounds require.

**By hand, every step.** The original text says "Equivalently, `f(x) − (μ/2)‖x‖²` is convex" and "for C² functions ... `vᵀH_f(x)v ≥ μ‖v‖²`". Here is the expansion it leaves out. Write `q(x) = f(x) − (μ/2)‖x‖²`.

1. Gradient of the subtracted term: `(μ/2)‖x‖² = (μ/2)(x₁² + … + x_n²)`, whose partial derivative in x_i is `(μ/2)·2x_i = μx_i`. So its gradient is μx, and `∇q(x) = ∇f(x) − μx`.
2. The first-order inequality for q (first-order section): `q(y) ≥ q(x) + ∇q(x)ᵀ(y − x)`.
3. Substitute q and ∇q: `f(y) − (μ/2)‖y‖² ≥ f(x) − (μ/2)‖x‖² + ∇f(x)ᵀ(y − x) − μxᵀ(y − x)`.
4. Add `(μ/2)‖y‖²` to both sides and group the μ terms: `f(y) ≥ f(x) + ∇f(x)ᵀ(y − x) + (μ/2)[‖y‖² − ‖x‖² − 2xᵀ(y − x)]`.
5. The bracket: `‖y‖² − ‖x‖² − 2xᵀy + 2xᵀx = ‖y‖² − 2xᵀy + ‖x‖² = ‖y − x‖²`. (xᵀx = ‖x‖²; then the square of a difference.)
6. So the first-order inequality for q is, term for term, the strong-convexity inequality for f. Every step only added the same terms to both sides, so it runs backwards too: q is convex exactly when f is μ-strongly convex.
7. Hessians: the second partial derivatives of `(μ/2)Σx_i²` are μ on the diagonal and 0 off it, so its Hessian is μI and `H_q = H_f − μI`. By the C² test, q is convex exactly when `vᵀ(H_f(x) − μI)v ≥ 0` for every x and v, that is `vᵀH_f(x)v ≥ μvᵀv = μ‖v‖²`.

Check with numbers on `3x² + 2xy + 3y²`: with μ = 4, `H_q = [[2, 2], [2, 2]]`, eigenvalues 4 and 0, positive semidefinite, so μ = 4 works. With μ = 5, `H_q = [[1, 2], [2, 1]]`, eigenvalues 3 and −1, so μ = 5 fails. The best μ is the smallest eigenvalue of H, 4, as item 3 of "How to think" says.

#### Idea 2: the gradient cannot be small while the gap is large

**Say it aloud.** Read `‖g‖² ≥ 2μ(f(x) − f*)` as "the squared norm of the gradient is at least two mu times the objective gap". By meaning: "for a strongly convex function, a small gradient forces a small gap". This is the converse of the worry in the non-convex case, where a small gradient meant nothing.

**By hand, every step.** Start from strong convexity with base x and target y, and ask how low the right side can go over all y. Write d = y − x and g = ∇f(x).

1. `f(y) ≥ f(x) + gᵀd + (μ/2)‖d‖²`.
2. Complete the square in d. Claim: `gᵀd + (μ/2)‖d‖² = (μ/2)‖d + g/μ‖² − ‖g‖²/(2μ)`.
3. Verify the claim by expanding: `(μ/2)‖d + g/μ‖² = (μ/2)[‖d‖² + (2/μ)gᵀd + ‖g‖²/μ²] = (μ/2)‖d‖² + gᵀd + ‖g‖²/(2μ)`. Subtracting `‖g‖²/(2μ)` leaves `(μ/2)‖d‖² + gᵀd`. The claim holds.
4. A squared norm is ≥ 0, so `gᵀd + (μ/2)‖d‖² ≥ −‖g‖²/(2μ)` for every d.
5. So `f(y) ≥ f(x) − ‖g‖²/(2μ)` for every y. Take y = x*: `f* ≥ f(x) − ‖g‖²/(2μ)`.
6. Rearrange: `‖g‖² ≥ 2μ(f(x) − f*)`.

Numbers at (2, 0): `‖g‖² = 160`, and `2μ(f − f*) = 2·4·12 = 96`. `160 ≥ 96`. True.

#### Idea 3: the geometric rate

**Say it aloud.** Read `f(x_{k+1}) − f* ≤ (1 − μ/L)(f(x_k) − f*)` as "the gap after the step is at most the quantity one minus mu over L, multiplied by the gap before". By meaning: "every step removes at least the fraction mu over L of the remaining gap". A sequence in which each term is at most a fixed fraction of the one before decreases **geometrically** (lesson 015); optimization papers call this **linear convergence**. If 0 < μ < L and the starting gap is positive, the logarithm of the geometric upper bound is a straight line: `ln(gap_0) + K ln(1 − μ/L)`. The observed logarithm of a positive gap can curve below that line. For example, snippet 048-08 starts with gaps 12, 1, 1/4: their successive ratios 1/12 and 1/4 differ, although both obey the bound 1/2. A zero gap has no finite logarithm; if μ = L, the theorem gives zero gap after one update.

**By hand, every step.**

1. Descent with α = 1/L: `f(x_{k+1}) ≤ f(x_k) − ‖g_k‖²/(2L)`.
2. Subtract f*: `gap_{k+1} ≤ gap_k − ‖g_k‖²/(2L)`.
3. Idea 2: `‖g_k‖² ≥ 2μ·gap_k`. A larger subtracted term gives a smaller result, so replacing ‖g_k‖² by its lower bound keeps the inequality: `gap_{k+1} ≤ gap_k − 2μ·gap_k/(2L)`.
4. Simplify: `gap_{k+1} ≤ (1 − μ/L)·gap_k`.
5. Apply K times: `gap_K ≤ (1 − μ/L)^K·gap_0`. (Induction: each application multiplies by the same factor.)

Numbers: μ/L = 4/8 = 1/2, so each step at least halves the gap. From (2, 0): gap_0 = 12, and the bound for gap_1 is 6. The actual gap_1 is 1. The ratio μ/L measures how round the bowl is. Its reciprocal L/μ is the **condition number** κ (kappa): 2 for this function, and 100 for the function `(1/2)(x² + 100y²)` of [Chapter 18, section 18.2](../../../tutorial/18_optimization_deep_dive.md), where the bound promises only a factor 0.99 per step.

How many steps for a target? The bound on the gap is `(1 − μ/L)^K·gap_0`, the starting gap times the factor `(1 − μ/L)^K`. Pick a target fraction ε (the Greek letter epsilon, a small positive number such as 10⁻⁶) and ask when the bound is at most ε times the starting gap, that is, when the factor `(1 − μ/L)^K` is at most ε. Take logarithms: `K·ln(1 − μ/L) ≤ ln ε`, and since `ln(1 − μ/L)` is negative, dividing by it reverses the inequality: `K ≥ ln ε / ln(1 − μ/L)`. For ε = 10⁻⁶: with μ/L = 1/2, `K ≥ ln(10⁻⁶)/ln(0.5) ≈ 19.93`, so 20 steps. With μ/L = 1/100, `K ≥ ln(10⁻⁶)/ln(0.99) ≈ 1374.6`, so 1375 steps. The snippet confirms both numbers. These counts shrink the gap bound by a factor of 10⁶; they do not make the gap itself at most 10⁻⁶. For that, ask for `(1/2)^K·12 ≤ 10⁻⁶` on the round bowl from (2, 0): `K ≥ ln(10⁻⁶/12)/ln(0.5) ≈ 23.52`, so 24 steps (with K = 20 the bound is `12/2²⁰ ≈ 1.14 × 10⁻⁵`, still above 10⁻⁶).

**In Python, line by line.** The snippet measures the actual per-step ratio of gaps for the round bowl from three starting points and for the ill-conditioned bowl, and compares with the bound.

<!-- run:048-08 -->
```python
import math


def descend(hessian, start, alpha, steps):
    """Gradient descent on f(p) = (1/2) p^T H p. Returns the list of values f(x_0), f(x_1), ..."""
    (a, b), (_, c) = hessian
    x, y = start
    values = []
    for _ in range(steps + 1):
        values.append(0.5 * (a * x * x + 2 * b * x * y + c * y * y))
        gx, gy = a * x + b * y, b * x + c * y
        x, y = x - alpha * gx, y - alpha * gy
    return values


round_bowl = ((6.0, 2.0), (2.0, 6.0))
for start in [(2.0, 0.0), (1.0, -1.0), (1.0, 1.0)]:
    values = descend(round_bowl, start, 1 / 8, 4)
    ratios = [values[k + 1] / values[k] for k in range(4) if values[k] > 0]
    print(f"round bowl, start {start}: gaps {[round(v, 6) for v in values]}  ratios {[round(r, 4) for r in ratios]}  bound 0.5")

narrow_bowl = ((1.0, 0.0), (0.0, 100.0))
values = descend(narrow_bowl, (-9.0, 1.0), 1 / 100, 400)
print("narrow bowl (1/2)(x^2 + 100 y^2), start (-9, 1), alpha = 1/100:")
print("  gap at steps 0, 1, 2, 100, 400:", [round(values[k], 6) for k in (0, 1, 2, 100, 400)])
print("  ratio of gaps, step 1 to 2:", round(values[2] / values[1], 6), "  step 399 to 400:", round(values[400] / values[399], 6), "  bound 0.99")
print("steps for the factor (1 - mu/L)^K to reach 1e-6:  mu/L = 1/2:", math.ceil(math.log(1e-6) / math.log(0.5)),
      "   mu/L = 1/100:", math.ceil(math.log(1e-6) / math.log(0.99)))
```
<!-- out:048-08 -->
```text
round bowl, start (2.0, 0.0): gaps [12.0, 1.0, 0.25, 0.0625, 0.015625]  ratios [0.0833, 0.25, 0.25, 0.25]  bound 0.5
round bowl, start (1.0, -1.0): gaps [4.0, 1.0, 0.25, 0.0625, 0.015625]  ratios [0.25, 0.25, 0.25, 0.25]  bound 0.5
round bowl, start (1.0, 1.0): gaps [8.0, 0.0, 0.0, 0.0, 0.0]  ratios [0.0]  bound 0.5
narrow bowl (1/2)(x^2 + 100 y^2), start (-9, 1), alpha = 1/100:
  gap at steps 0, 1, 2, 100, 400: [90.5, 39.69405, 38.904138, 5.426177, 0.01305]
  ratio of gaps, step 1 to 2: 0.9801   step 399 to 400: 0.9801   bound 0.99
steps for the factor (1 - mu/L)^K to reach 1e-6:  mu/L = 1/2: 20    mu/L = 1/100: 1375
```

- `descend(hessian, start, alpha, steps)` runs gradient descent on the centred quadratic `(1/2)pᵀHp`, whose minimizer is the origin and whose minimum value is 0. The first line unpacks the three distinct entries a, b, c of the symmetric matrix; the name `_` receives the repeated off-diagonal entry.
- Inside the loop, `values.append(...)` records the current value (which is the gap). `gx, gy` is the gradient Hp. The last line is the update for both coordinates at once.
- `round_bowl` is the Hessian [[6, 2], [2, 6]]; `(1/2)pᵀHp` is then `3x² + 2xy + 3y²`.
- `ratios` divides each gap by the one before. The `if values[k] > 0` skips a division by zero when a run has reached the minimum exactly.
- Reading the output, round bowl: from (2, 0) the first ratio is 1/12 ≈ 0.0833 and the later ratios are 0.25. From (1, −1), the eigenvector with eigenvalue 4, every ratio is 0.25. From (1, 1), the eigenvector with eigenvalue 8, the first step lands on the minimum. All ratios are below the bound 0.5. The measured ratio 0.25 is `(1 − μ/L)² = (1/2)²`: for a quadratic the error is multiplied by 1/2 and the gap, a squared quantity, by 1/4. The theorem's bound is correct and not tight.
- Reading the output, narrow bowl: the first step removes the steep y-part entirely (the gap falls from 90.5 to about 39.7), and from then on the ratio is 0.9801 = 0.99² per step. After 400 steps the gap is still about 0.013. This is the slow crawl along the shallow direction that Chapter 18 describes.
- The last line computes the step counts 20 and 1375 from the logarithm formula.

**Common mistake.** The wrong move is to take μ and L from the Hessian at the minimizer of a function that is not quadratic and to apply the geometric bound from a starting point far away. The theorem needs `vᵀH_f(x)v ≥ μ‖v‖²` at every x and a global L. For the flat-bottomed function of the previous section the second derivative at the minimizer is 0, so no μ > 0 exists, and the measured decay there was like 1/K², not geometric. A curved semi-log plot alone does not refute the claimed rate. To refute the bound for a run, find a gap that exceeds its stated upper bound, with numerical error accounted for. Then check the hypotheses and the implementation. The repair is the original text's closing sentence: "local positive curvature at one point does not supply" the global hypotheses. A local version is true and useful, with every condition stated: suppose there is a convex region that contains a point x̂ with zero gradient (a local minimizer), suppose every Hessian eigenvalue in the region lies between μ and L with μ > 0, and suppose that from some step on the iterates of gradient descent with α = 1/L stay in the region. Then from that step on, the local gap `f(x_k) − f(x̂)` shrinks at least by the factor 1 − μ/L per step. Each condition is used: convexity of the region keeps the segments from x_k to x_{k+1} and from x_k to x̂ inside it, which the descent lemma and the strong-convexity bound need; μ > 0 is what makes the factor less than 1; and the gap is measured to f(x̂), the lowest value in the region, which need not be the global minimum f*.

**Why a researcher cares.** For a μ-strongly convex, L-smooth problem with μ > 0 and step size α = 1/L, the condition number κ = L/μ controls the geometric guarantee. For large κ, the number of steps sufficient for a fixed relative gap bound grows approximately in proportion to κ. This is a bound at that step size, not a measured count for every run or every step size. Adaptive optimizers exist to fight a large κ. [Chapter 18, section 18.3](../../../tutorial/18_optimization_deep_dive.md) derives momentum and Adam, and section 18.2 shows all three optimizers on the κ = 100 bowl: plain gradient descent reaches loss 0.873 after 100 steps where momentum reaches 0.00244. Theorem 3.6 of the handbook (source 2) states the strongly convex result as a bound on the squared distance, `‖x_t − x*‖² ≤ (1 − γμ)^t‖x_0 − x*‖²` for step size γ ≤ 1/L; this lesson's version bounds the objective gap by the same factor. Both are "linear convergence with rate 1 − μ/L" at γ = 1/L.

## Exact quadratic trajectories show overshoot and instability

For `f(x)=(λ/2)(x−x*)²` with λ>0, let e_k=x_k−x*. The update is exactly `e_{k+1}=(1−αλ)e_k`. Thus, for positive step sizes and a nonzero initial error:

- If 0<αλ<1, errors shrink without changing sign.
- If αλ=1, one update reaches the minimum.
- If 1<αλ<2, errors change sign and shrink: **overshoot** can still converge.
- If αλ=2, errors alternate with unchanged magnitude.
- If αλ>2, their magnitudes grow without bound.

Starting exactly at the minimizer stays there in every case. Step size zero produces no motion. In several dimensions, consider the centered quadratic `f(x)=f*+(1/2)(x−x*)ᵀH(x−x*)`. For positive-definite H, spectral coordinates apply the same recurrence separately with each eigenvalue λ_i. Convergence from every initial point requires `0<α<2/λ_max`. An unstable direction matters only when the initial error has a component in it. For positive-semidefinite H in this centered formula, zero eigenvalues leave the corresponding coordinates unchanged. A general quadratic with a linear term in a nullspace direction would be a different case.

### Step by step: exact quadratic trajectories, the step-size threshold, and what changes without convexity

This is the part of the lesson to know by heart. It runs gradient descent by hand on a two-variable quadratic with every number, derives the error recurrence, solves for the stable step sizes, shows that the largest stable step size is two divided by the largest curvature, draws three trajectories, and then repeats the experiment on a loss that is not convex.

#### Idea 1: one variable, the recurrence e_{k+1} = (1 − αλ)e_k

**Say it aloud.** Read `e_{k+1} = (1 − αλ)e_k` as "e sub k plus one equals the quantity one minus alpha lambda, multiplied by e sub k". By meaning: "each step multiplies the error by the same number, one minus step size times curvature". Read `|1 − αλ| < 1` as "the absolute value of one minus alpha lambda is less than one": "the multiplier shrinks the error".

**How to think about it.** Ask these questions in order.

1. *What kind of object is 1 − αλ?* One number, fixed for the whole run, because α and λ are fixed. Call it the **factor**. After k steps the error is `(factor)^k · e_0` (a geometric sequence, lesson 015).
2. *What decides the behaviour?* Only the factor. Its size decides shrinking or growing; its sign decides whether the error keeps its sign or flips each step.
3. *What are the units?* λ is curvature, loss per parameter squared. α has the inverse units. The product αλ is a pure number, which is why the threshold is stated for αλ.
4. *What is it not saying?* It is exact only for a quadratic. For other functions it describes the behaviour near a minimizer, with λ the second derivative there.

**By hand, every step.** Derive the recurrence for `f(x) = (λ/2)(x − x*)²`.

1. `f′(x) = λ(x − x*)`. (Chain rule; the derivative of (x − x*)² is 2(x − x*).)
2. Update: `x_{k+1} = x_k − αλ(x_k − x*)`.
3. Subtract x* from both sides: `x_{k+1} − x* = (x_k − x*) − αλ(x_k − x*)`.
4. Factor: `e_{k+1} = (1 − αλ)e_k`, with `e_k = x_k − x*`.

Solve `|1 − αλ| < 1` for α, with λ > 0.

1. `|u| < 1` means `−1 < u < 1`. So `−1 < 1 − αλ < 1`.
2. Right inequality: `1 − αλ < 1`. Subtract 1: `−αλ < 0`. Multiply by −1, which reverses the inequality: `αλ > 0`. With λ > 0: `α > 0`.
3. Left inequality: `−1 < 1 − αλ`. Add αλ to both sides: `αλ − 1 < 1`. Add 1: `αλ < 2`. Divide by λ > 0: `α < 2/λ`.
4. Together: the error shrinks exactly when `0 < α < 2/λ`.

The five cases of the original text, with λ = 1 and e_0 = 1 (the original's translation-practice code runs four of them):

| αλ | factor 1 − αλ | errors e_0, e_1, e_2, e_3 | behaviour |
|---|---|---|---|
| 1/2 | 1/2 | 1, 1/2, 1/4, 1/8 | shrinks, same sign |
| 1 | 0 | 1, 0, 0, 0 | reaches the minimum in one step |
| 3/2 | −1/2 | 1, −1/2, 1/4, −1/8 | overshoots, flips sign, shrinks |
| 2 | −1 | 1, −1, 1, −1 | flips sign, same size for ever |
| 5/2 | −3/2 | 1, −3/2, 9/4, −27/8 | flips sign, grows |

**Picture.** Look first at the V-shaped curve. The horizontal axis is the product αλ and the vertical axis is the size of the factor, |1 − αλ|. The horizontal dashed line at height 1 is the boundary: below it the error shrinks, above it the error grows. The curve touches zero at αλ = 1 and crosses the dashed line at αλ = 2. The shaded bands and their labels name the regimes: from 0 to 1 the error shrinks without changing sign; from 1 to 2 it overshoots and still shrinks; beyond 2 it diverges. The five markers are the five rows of the table above, each labelled with its factor. Conclude that overshooting and diverging are different regimes with a wide band between them, and that the fastest shrinking is in the middle, at αλ = 1.

![A V-shaped graph of the absolute factor against the product of step size and curvature, touching zero at 1 and crossing height 1 at 2, with bands labelled shrink without sign change, overshoot but converge, and diverge](../../figures/048_scalar_factor.png)

#### Idea 2: two variables by hand, every number

The function is `f(x, y) = 3x² + 2xy + 3y²`, with gradient `(6x + 2y, 2x + 6y)`, minimizer (0, 0) and f* = 0. From lesson 047 its Hessian `[[6, 2], [2, 6]]` has eigenvalue 8 along (1, 1) and eigenvalue 4 along (1, −1). Start at x_0 = (2, 0), where f = 12.

**By hand, every step.** Step size α = 1/8.

1. Step 1. Gradient at (2, 0): `(6·2 + 2·0, 2·2 + 6·0) = (12, 4)`. Scaled: `(1/8)(12, 4) = (3/2, 1/2)`. New point: `(2 − 3/2, 0 − 1/2) = (1/2, −1/2)`. Value: `3·(1/4) + 2·(−1/4) + 3·(1/4) = 3/4 − 1/2 + 3/4 = 1`.
2. Step 2. Gradient at (1/2, −1/2): `(3 − 1, 1 − 3) = (2, −2)`. Scaled: `(1/4, −1/4)`. New point: `(1/2 − 1/4, −1/2 + 1/4) = (1/4, −1/4)`. Value: `3/16 − 2/16 + 3/16 = 4/16 = 1/4`.
3. Step 3. Gradient at (1/4, −1/4): `(3/2 − 1/2, 1/2 − 3/2) = (1, −1)`. Scaled: `(1/8, −1/8)`. New point: `(1/8, −1/8)`. Value: `3/64 − 2/64 + 3/64 = 4/64 = 1/16`.
4. Step 4. Gradient at (1/8, −1/8): `(1/2, −1/2)`. Scaled: `(1/16, −1/16)`. New point: `(1/16, −1/16)`. Value: `4/256 = 1/64`.

The values are 12, 1, 1/4, 1/16, 1/64. After the first step the point lies on the line through (1, −1) and halves at every step.

Now explain every number with the eigenvectors. This is the check by a different route.

1. Split the start along the eigenvectors: `(2, 0) = 1·(1, 1) + 1·(1, −1)`. (Check: 1 + 1 = 2 and 1 − 1 = 0.)
2. Along (1, 1) the curvature is 8, so the factor is `1 − (1/8)·8 = 0`. That part is removed in one step.
3. Along (1, −1) the curvature is 4, so the factor is `1 − (1/8)·4 = 1/2`. That part halves every step.
4. Prediction: `x_k = 0^k·(1, 1) + (1/2)^k·(1, −1)`. For k = 1: `(1/2, −1/2)`. For k = 2: `(1/4, −1/4)`. For k = 4: `(1/16, −1/16)`. All agree with the direct calculation.

**By hand, every step.** Step size α = 3/16, the same start.

1. Factors: along (1, 1), `1 − (3/16)·8 = 1 − 3/2 = −1/2`. Along (1, −1), `1 − (3/16)·4 = 1 − 3/4 = 1/4`.
2. Prediction: `x_k = (−1/2)^k·(1, 1) + (1/4)^k·(1, −1)`.
3. k = 1: `(−1/2 + 1/4, −1/2 − 1/4) = (−1/4, −3/4)`. Direct check: `(2, 0) − (3/16)(12, 4) = (2 − 9/4, −3/4) = (−1/4, −3/4)`. It agrees. Value: `3/16 + 2·(3/16) + 27/16 = 36/16 = 9/4`.
4. k = 2: `(1/4 + 1/16, 1/4 − 1/16) = (5/16, 3/16)`. Value: `(75 + 30 + 27)/256 = 132/256 = 33/64`.
5. k = 3: `(−1/8 + 1/64, −1/8 − 1/64) = (−7/64, −9/64)`.
6. The (1, 1) part changes sign at every step (1, −1/2, 1/4, −1/8): the iterate jumps across the valley floor each time. Its size still halves. The values 12, 9/4, 33/64 decrease. This is overshoot with convergence.

**By hand, every step.** Step size α = 5/16, the same start.

1. Factors: along (1, 1), `1 − (5/16)·8 = 1 − 5/2 = −3/2`. Along (1, −1), `1 − (5/16)·4 = 1 − 5/4 = −1/4`.
2. k = 1: `(−3/2 − 1/4, −3/2 + 1/4) = (−7/4, −5/4)`. Value: `292/16 = 73/4 = 18.25` (computed in the step-size section).
3. k = 2: `(9/4 + 1/16, 9/4 − 1/16) = (37/16, 35/16)`. Value: `3·(1369/256) + 2·(1295/256) + 3·(1225/256) = (4107 + 2590 + 3675)/256 = 10372/256 = 2593/64 ≈ 40.5`.
4. The (1, 1) part grows by a factor 3/2 in size each step: 1, 3/2, 9/4, 27/8, …. The (1, −1) part shrinks. The values 12, 18.25, 40.5 increase. One unstable direction is enough to diverge.

**In Python, line by line.** Plain Python with exact fractions. The snippet repeats the three hand runs and prints every point and value.

<!-- run:048-09 -->
```python
from fractions import Fraction


def f(p):
    return 3 * p[0] ** 2 + 2 * p[0] * p[1] + 3 * p[1] ** 2


def grad(p):
    return (6 * p[0] + 2 * p[1], 2 * p[0] + 6 * p[1])


def show(p):
    return "(" + ", ".join(str(c) for c in p) + ")"


for alpha in (Fraction(1, 8), Fraction(3, 16), Fraction(5, 16)):
    x = (Fraction(2), Fraction(0))
    print(f"alpha = {alpha}:  factors {1 - 8 * alpha} along (1, 1) and {1 - 4 * alpha} along (1, -1)")
    print(f"  k = 0  x = {show(x):14s} f = {f(x)}")
    for k in range(1, 5):
        g = grad(x)
        x = (x[0] - alpha * g[0], x[1] - alpha * g[1])
        along_11 = (x[0] + x[1]) / 2
        along_1m1 = (x[0] - x[1]) / 2
        print(f"  k = {k}  x = {show(x):14s} f = {str(f(x)):9s} = {float(f(x)):9.4f}"
              f"   parts: {along_11} along (1, 1), {along_1m1} along (1, -1)")
```
<!-- out:048-09 -->
```text
alpha = 1/8:  factors 0 along (1, 1) and 1/2 along (1, -1)
  k = 0  x = (2, 0)         f = 12
  k = 1  x = (1/2, -1/2)    f = 1         =    1.0000   parts: 0 along (1, 1), 1/2 along (1, -1)
  k = 2  x = (1/4, -1/4)    f = 1/4       =    0.2500   parts: 0 along (1, 1), 1/4 along (1, -1)
  k = 3  x = (1/8, -1/8)    f = 1/16      =    0.0625   parts: 0 along (1, 1), 1/8 along (1, -1)
  k = 4  x = (1/16, -1/16)  f = 1/64      =    0.0156   parts: 0 along (1, 1), 1/16 along (1, -1)
alpha = 3/16:  factors -1/2 along (1, 1) and 1/4 along (1, -1)
  k = 0  x = (2, 0)         f = 12
  k = 1  x = (-1/4, -3/4)   f = 9/4       =    2.2500   parts: -1/2 along (1, 1), 1/4 along (1, -1)
  k = 2  x = (5/16, 3/16)   f = 33/64     =    0.5156   parts: 1/4 along (1, 1), 1/16 along (1, -1)
  k = 3  x = (-7/64, -9/64) f = 129/1024  =    0.1260   parts: -1/8 along (1, 1), 1/64 along (1, -1)
  k = 4  x = (17/256, 15/256) f = 513/16384 =    0.0313   parts: 1/16 along (1, 1), 1/256 along (1, -1)
alpha = 5/16:  factors -3/2 along (1, 1) and -1/4 along (1, -1)
  k = 0  x = (2, 0)         f = 12
  k = 1  x = (-7/4, -5/4)   f = 73/4      =   18.2500   parts: -3/2 along (1, 1), -1/4 along (1, -1)
  k = 2  x = (37/16, 35/16) f = 2593/64   =   40.5156   parts: 9/4 along (1, 1), 1/16 along (1, -1)
  k = 3  x = (-217/64, -215/64) f = 93313/1024 =   91.1260   parts: -27/8 along (1, 1), -1/64 along (1, -1)
  k = 4  x = (1297/256, 1295/256) f = 3359233/16384 =  205.0313   parts: 81/16 along (1, 1), 1/256 along (1, -1)
```

- `f` and `grad` are the function and its gradient. `show(p)` formats a point as text.
- The outer loop runs the three step sizes. `1 - 8 * alpha` and `1 - 4 * alpha` are the two factors.
- `x = (Fraction(2), Fraction(0))` resets the start for each step size.
- In the inner loop, `g = grad(x)` is the gradient at the current point, and the next line is the update, coordinate by coordinate.
- `along_11 = (x[0] + x[1]) / 2` is the coefficient of (1, 1) when the point is written as a combination of (1, 1) and (1, −1): if `x = a(1, 1) + b(1, −1)` then `x[0] + x[1] = 2a`. Likewise `along_1m1 = (x[0] - x[1]) / 2` is b.
- Reading the output: for α = 1/8 the (1, 1) part is 0 after one step and the other part halves. For α = 3/16 the (1, 1) part alternates in sign and halves; f decreases. For α = 5/16 the (1, 1) part is −3/2, 9/4, −27/8, 81/16 and f increases at every step. Every printed part equals (factor)^k.

#### Idea 3: the threshold, derived: the largest stable step size is 2/λ_max

**Say it aloud.** Read `0 < α < 2/λ_max` as "alpha is between zero and two over lambda max". By meaning: "the step size must be below two divided by the largest curvature". Say it as a rule: "the steepest direction sets the limit".

**How to think about it.** In two variables the gradient mixes the coordinates, so the recurrence is not obvious. The questions: what is the recurrence for the whole error vector; in which coordinates does it separate; and which condition makes every separate piece shrink?

**By hand, every step.** For the centred quadratic `f(x) = f* + (1/2)(x − x*)ᵀH(x − x*)` with H symmetric positive definite.

1. Gradient: `∇f(x) = H(x − x*)`. (For the example: H(x, y) = (6x + 2y, 2x + 6y).)
2. Update: `x_{k+1} = x_k − αH(x_k − x*)`.
3. Subtract x*: `e_{k+1} = e_k − αHe_k = (I − αH)e_k`, where I is the identity matrix.
4. Spectral theorem (lesson 047): `H = QΛQᵀ` with Q orthogonal. Define `z_k = Qᵀe_k`: the error in eigenvector coordinates. Then `e_k = Qz_k`.
5. Substitute: `Qz_{k+1} = (I − αQΛQᵀ)Qz_k = Qz_k − αQΛ(QᵀQ)z_k = Q(I − αΛ)z_k`. (QᵀQ = I.)
6. Multiply by Qᵀ on the left: `z_{k+1} = (I − αΛ)z_k`.
7. `I − αΛ` is diagonal with entries `1 − αλ_i`. So each coordinate obeys the one-variable recurrence with its own eigenvalue: `z_{k+1,i} = (1 − αλ_i)z_{k,i}`.
8. Every coordinate shrinks exactly when `|1 − αλ_i| < 1` for every i, that is `0 < α < 2/λ_i` for every i (Idea 1).
9. The most restrictive of these conditions is the one with the largest eigenvalue. So the error shrinks from every starting point exactly when `0 < α < 2/λ_max`.

For the example: λ_max = 8, so the threshold is `2/8 = 1/4`. The three hand runs used 1/8 and 3/16 (below 1/4: converge) and 5/16 (above 1/4: diverges). At exactly 1/4 the factor along (1, 1) is −1: that part flips sign for ever without shrinking.

Which fixed step size is fastest? The slowest coordinate decides the speed, so minimize the largest of the sizes `|1 − αλ_i|`. Only the two extreme eigenvalues matter. For a fixed α > 0, the factor `1 − αλ` is a decreasing straight-line function of λ, so for every eigenvalue with `λ_min ≤ λ_i ≤ λ_max` the factor lies between `1 − αλ_max` and `1 − αλ_min`. A number between two others has size at most the larger of their two sizes. So the largest size always occurs at λ_min or at λ_max, and the task is to minimize the larger of `|1 − αλ_min|` and `|1 − αλ_max|`.

1. For small α both factors are positive, and the larger one is `1 − αλ_min` (it has shrunk less). Increasing α lowers it.
2. Past `α = 1/λ_max` the other factor is negative and its size `αλ_max − 1` rises with α.
3. The larger of the two is smallest where they are equal in size: `1 − αλ_min = αλ_max − 1`.
4. Solve: `2 = α(λ_min + λ_max)`, so `α = 2/(λ_min + λ_max)`.
5. For the example: `2/(4 + 8) = 1/6`. The factors are `1 − 4/6 = 1/3` and `1 − 8/6 = −1/3`: both of size 1/3, better than the 1/2 obtained with α = 1/8.

**In Python, line by line.** The snippet uses NumPy. It verifies the eigen-coordinate recurrence, then scans step sizes on both sides of the threshold.

<!-- run:048-10 -->
```python
import numpy as np

H = np.array([[6.0, 2.0], [2.0, 6.0]])
eigenvalues, Q = np.linalg.eigh(H)
print("eigenvalues:", eigenvalues, "  threshold 2 / largest =", 2 / eigenvalues[-1])

alpha = 3 / 16
e = np.array([2.0, 0.0])
z0 = Q.T @ e
for k in range(1, 4):
    e = e - alpha * (H @ e)
    predicted = (1 - alpha * eigenvalues) ** k * z0
    actual = Q.T @ e
    signed_match = np.allclose(actual, predicted, rtol=0, atol=1e-12)
    print(f"k = {k}: error {np.round(e, 6)}   |Q^T e| = {np.round(np.abs(actual), 6)}   |(1 - alpha lambda)^k z0| = {np.round(np.abs(predicted), 6)}   signed match: {signed_match}")

print("alpha     factors (lambda = 4, 8)    |error| after 100 steps")
for alpha in (0.02, 0.125, 1 / 6, 0.24, 0.25, 0.26, 0.3125):
    e = np.array([2.0, 0.0])
    for _ in range(100):
        e = e - alpha * (H @ e)
    factors = 1 - alpha * eigenvalues
    print(f"{alpha:7.4f}   {factors[0]:8.4f} {factors[1]:8.4f}      {np.linalg.norm(e):.3e}")
```
<!-- out:048-10 -->
```text
eigenvalues: [4. 8.]   threshold 2 / largest = 0.25
k = 1: error [-0.25 -0.75]   |Q^T e| = [0.353553 0.707107]   |(1 - alpha lambda)^k z0| = [0.353553 0.707107]   signed match: True
k = 2: error [0.3125 0.1875]   |Q^T e| = [0.088388 0.353553]   |(1 - alpha lambda)^k z0| = [0.088388 0.353553]   signed match: True
k = 3: error [-0.109375 -0.140625]   |Q^T e| = [0.022097 0.176777]   |(1 - alpha lambda)^k z0| = [0.022097 0.176777]   signed match: True
alpha     factors (lambda = 4, 8)    |error| after 100 steps
 0.0200     0.9200   0.8400      3.383e-04
 0.1250     0.5000   0.0000      1.116e-30
 0.1667     0.3333  -0.3333      3.881e-48
 0.2400     0.0400  -0.9200      3.383e-04
 0.2500     0.0000  -1.0000      1.414e+00
 0.2600    -0.0400  -1.0800      3.111e+03
 0.3125    -0.2500  -1.5000      5.750e+17
```

- `np.linalg.eigh(H)` returns the eigenvalues in ascending order, [4, 8], and the orthonormal eigenvectors in the columns of Q. `eigenvalues[-1]` is the last entry, the largest.
- `z0 = Q.T @ e` is the starting error in eigenvector coordinates. Each entry has size `√2`, because (2, 0) = √2·(1, 1)/√2 + √2·(1, −1)/√2.
- In the first loop, `e = e - alpha * (H @ e)` is one gradient step written for the error. `(1 - alpha * eigenvalues) ** k * z0` is the prediction of step 7 of the derivation: each coordinate multiplied by its own factor k times. `actual = Q.T @ e` computes the signed coordinates independently. Both use the same Q, so they should agree with their signs included. Flipping an eigenvector's sign changes both corresponding coordinates together.
- `np.allclose(actual, predicted, rtol=0, atol=1e-12)` checks that each signed coordinate differs by at most 10⁻¹²; `rtol=0` turns off relative tolerance (source 12). Say "compare the signed coordinates within an absolute tolerance." All three `signed match` results are `True`. The two magnitude columns are only a display that stays the same if a library flips an eigenvector. They do not check the signs. For q₈ = (1, 1)/√2, the initial coordinate is √2 and its first multiplier is −1/2, so the next coordinate is −√2/2. An incorrect +√2/2 would pass a magnitude comparison. The signed check rejects that error.
- The second loop runs 100 steps for seven step sizes and prints the two factors and the final size of the error.
- Reading the output: at 0.02 the factors are 0.92 and 0.84 and the error after 100 steps is still about 3 × 10⁻⁴: stable but slow. At 1/6 both factors have size 1/3 and the error is smallest. At 0.24 the factor for λ = 8 is −0.92: stable, slow, and flipping sign. At 0.25 that factor is exactly −1 and the error stays at √2 ≈ 1.414, the size of the (1, 1) part. At 0.26 it is −1.08 and the error has grown to about 3 × 10³. At 0.3125 it is −1.5 and the error is about 6 × 10¹⁷. The boundary between shrinking and growing is at 2/8 = 0.25, as derived.

**Picture.** Look first at the level curves, the ellipses of `3x² + 2xy + 3y²`, and the two grey lines through the centre: the eigen-directions, labelled with their curvatures 8 (steep) and 4 (shallow). All three runs start at the black dot (2, 0). The circles joined by a dotted line are the step size 0.02: many small steps that creep toward the centre, 25 of them shown, and they have not arrived. The squares joined by a solid line are the step size 1/6: each step jumps back and forth along the steep direction, crossing the shallow grey line (the valley floor) every time, and lands closer; eight steps are shown, and after them the point is within 0.001 of the centre. (The squares never cross the steep grey line itself: their part along (1, −1) is `(1/3)^k`, which stays positive.) The triangles joined by a dashed line are the step size 0.275: the iterate jumps across the valley along the steep direction (1, 1), and its part along (1, 1) grows by the factor 1.2 in size at every step; five steps are shown. The first triangle, at (−1.3, −1.1), is closer to the centre than the start (distance `√2.9 ≈ 1.70` against 2, value 11.56 against 12), because in that first step the shallow part shrinks from 1 to 0.1 while the steep part grows only from 1 to 1.2. From the second triangle on, the steep part dominates and each triangle lands further out than the one before. The horizontal axis is x and the vertical axis is y. Conclude that the step size is limited by the steep direction, that too small a step is safe and slow, and that the divergence happens along the eigenvector with the largest eigenvalue while the shallow direction is still converging.

![Elliptical level curves with the two eigen-directions marked and three gradient-descent paths from the same start: many small steps for step size 0.02, a fast zigzag to the centre for step size one sixth, and a growing zigzag along the steep direction for step size 0.275](../../figures/048_three_trajectories.png)

**Moving picture.** [Gradient descent: the step size sets the path](../../viz/pages/048_gradient_descent_step_size.html) Follow the iterates of 3x² + 2xy + 3y² from (2, 0) on the surface and on its floor shadow. Hold L = 8 fixed and compare step sizes 0.02, 1/6, 0.24, 0.25 and 0.275 across the threshold 2/L = 0.25. Open the file in a browser (double-click it). The picture is drawn with the three.js library, which the page loads from the internet the first time unless `prereq/viz/vendor/three.min.js` exists; see [the README of the moving pictures](../../viz/README.md). It has 7 steps with a line to say aloud at each, sliders for step size α and update count k plus a replay button, 2 questions to answer before you look, and a Python program that prints the same numbers. First calculate the update from (2, 0) with α = 1/8 and its function value by hand.

**Common mistake.** The wrong move is to compute the threshold from the wrong eigenvalue or from a diagonal entry. For this function a student might use the smallest eigenvalue, 2/4 = 0.5, or the diagonal entry, 2/6 ≈ 0.333, and choose α = 0.3. Run it:

<!-- run:048-11 -->
```python
def grad(p):
    return (6 * p[0] + 2 * p[1], 2 * p[0] + 6 * p[1])


def f(p):
    return 3 * p[0] ** 2 + 2 * p[0] * p[1] + 3 * p[1] ** 2


for alpha, reason in ((0.3, "below 2/4 and below 2/6, above 2/8"), (0.2, "below 2/8")):
    x = (2.0, 0.0)
    values = [f(x)]
    for _ in range(6):
        g = grad(x)
        x = (x[0] - alpha * g[0], x[1] - alpha * g[1])
        values.append(f(x))
    print(f"alpha = {alpha} ({reason}): f = {[round(v, 3) for v in values]}")
```
<!-- out:048-11 -->
```text
alpha = 0.3 (below 2/4 and below 2/6, above 2/8): f = [12.0, 15.84, 30.739, 60.237, 118.063, 231.404, 453.551]
alpha = 0.2 (below 2/8): f = [12.0, 3.04, 1.043, 0.374, 0.134, 0.048, 0.017]
```

With α = 0.3 the values grow at every step: the factor along (1, 1) is `1 − 0.3·8 = −1.4`. With α = 0.2 they shrink. Look at what oscillates. The iterate's part along (1, 1) flips sign at every step and grows by 40 percent in size. The loss does not oscillate: it is a sum of squared parts, `f(x_k) = 8·(1.96)^k + 4·(0.04)^k` here (1.96 = (−1.4)² and 0.04 = (−0.2)²), and squaring removes the sign, so the printed values rise steadily, 12, 15.84, 30.739, …. You notice the mistake when the parameters flip sign with growing swings and the loss rises without bound. The repair is the rule from step 9: the largest eigenvalue of the Hessian sets the limit, and neither the smallest eigenvalue nor any single entry does.

#### Idea 4: what changes for a non-convex loss

**How to think about it.** Take the quadratic analysis and ask which of its ingredients survive when the loss is not a convex quadratic. There are four changes.

1. *The curvature need not be one constant matrix.* For a C² loss, the Hessian can depend on the point. Near a stationary point x̂, differentiating the gradient-descent map `T(x) = x − α∇f(x)` gives `DT(x̂) = I − αH_f(x̂)`. This is the linear approximation to one update, with factors 1 − αλ_i. It describes small perturbations near x̂; a Hessian measured at an arbitrary current point is not a certificate for a full nonlinear step.
2. *There can be several minimizers, with different curvatures.* If a minimizer has an eigenvalue λ > 2/α, its update factor 1 − αλ is less than −1. Small errors in that direction grow in the linear approximation: the fixed point is locally unstable. This does not exclude every trajectory converging to it. In particular, starting exactly at a minimizer gives zero gradient and no motion. Step size affects local stability, but this test alone does not decide reachability.
3. *There are saddles and maxima, where the gradient is zero.* A negative eigenvalue λ gives the factor `1 − αλ > 1`: an error in that direction grows in the linear approximation. This is an escape direction, not a promise that every start leaves the saddle. A start exactly on it never moves; a trajectory confined to other directions can also be exceptional.
4. *A global L is a separate question.* The nonconvex function `cos x + x²/20` has global L = 1.1. The product loss below has no global L because its Hessian is unbounded. A large gradient alone does not disprove smoothness: x² has an unbounded gradient and global L = 2.

**By hand, every step.** The loss `f(w₁, w₂) = (w₁w₂ − 1)²` has the Hessian `[[2w₂², 4w₁w₂ − 2], [4w₁w₂ − 2, 2w₁²]]` (derived in the Hessian section of this lesson). Every point with w₁w₂ = 1 is a minimizer with loss 0. On that curve `4w₁w₂ − 2 = 2`.

Two facts from lesson 026 shorten the eigenvalue work. The **trace** of a matrix is the sum of its diagonal entries, and for a 2 × 2 matrix the two eigenvalues add up to the trace and multiply to the determinant: `λ₁ + λ₂ = trace`, `λ₁λ₂ = det`. So when the determinant is 0, one eigenvalue is 0, and the other is then the whole trace. On the curve w₁w₂ = 1 the determinant is always 0: `2w₂²·2w₁² − 2·2 = 4(w₁w₂)² − 4 = 0`.

The nonzero eigenvalue below measures curvature across the valley. The zero eigenvalue gives update factor 1 along its tangent, so these are contraction ranges for the curved direction of the linear approximation, not attraction guarantees for an individual minimizer. Assume α > 0 in each range.

1. At (1, 1): `[[2, 2], [2, 2]]`. Trace 4, determinant 0: eigenvalues 4 and 0. Largest curvature 4. The curved direction contracts for α < 2/4 = 0.5.
2. At (2, 1/2): `[[1/2, 2], [2, 8]]`. Trace 17/2, determinant `4 − 4 = 0`: eigenvalues 8.5 and 0. The curved direction contracts for α < 2/8.5 ≈ 0.235.
3. At (4, 1/4): `[[1/8, 2], [2, 32]]`. Trace 32.125, determinant 0: eigenvalues 32.125 and 0. The curved direction contracts for α < 2/32.125 ≈ 0.0623.
4. In general at (w₁, 1/w₁): the largest eigenvalue is the trace, `2w₁² + 2/w₁²`. For w₁ ≠ 0, expand `(w₁ − 1/w₁)² = w₁² − 2 + 1/w₁²`. Multiply by 2 and add 4 to obtain `2w₁² + 2/w₁² = 4 + 2(w₁ − 1/w₁)² ≥ 4`. Equality requires w₁ − 1/w₁ = 0, hence w₁² = 1 and w₁ = ±1. This proves the minimum curvature is 4. It grows without limit as |w₁| → ∞ or w₁ → 0 along the curve. The minimizers are all equally good (loss 0) and differ in curvature: (1, 1) is the flattest and the far ends of the curve are sharp.
5. With α = 0.1, the curved direction contracts when `2w₁² + 2/w₁² < 2/0.1 = 20`. At (4, 1/4) its factor is `1 − (1/10)(257/8) = −177/80`, whose magnitude exceeds 1. This minimizer is unstable to perturbations in that direction; it is not unreachable. Starting exactly at (4, 1/4) keeps both gradient components zero and stays there. At equality with 20 the linear factor is −1, so higher-order terms need separate analysis.

**In Python, line by line.** Plain Python. Three runs from the same start (4, 0.3), which is close to the sharp minimizer (4, 1/4), with three step sizes.

<!-- run:048-12 -->
```python
def loss(w):
    return (w[0] * w[1] - 1) ** 2


def grad(w):
    r = w[0] * w[1] - 1
    return (2 * r * w[1], 2 * r * w[0])


def sharpness(w):
    """Largest Hessian eigenvalue at a minimizer on the curve w1 w2 = 1: the trace 2 w1^2 + 2 w2^2."""
    return 2 * w[0] ** 2 + 2 * w[1] ** 2


for alpha in (0.02, 0.1, 0.2):
    w = (4.0, 0.3)
    largest_loss = loss(w)
    status = "settled"
    for k in range(5000):
        g = grad(w)
        w = (w[0] - alpha * g[0], w[1] - alpha * g[1])
        if abs(w[0]) > 1e6 or abs(w[1]) > 1e6:
            status = f"diverged at step {k + 1}"
            break
        largest_loss = max(largest_loss, loss(w))
    if status == "settled":
        print(f"alpha = {alpha}: ends at ({w[0]:.4f}, {w[1]:.4f}), loss {loss(w):.1e}, largest loss on the way {largest_loss:.3f},"
              f" curvature there {sharpness(w):.3f}, limit 2/alpha = {2 / alpha:.1f}")
    else:
        print(f"alpha = {alpha}: {status}")

w = (0.0, 0.0)
print("start exactly at the saddle (0, 0): gradient", tuple(c + 0.0 for c in grad(w)), " loss", loss(w))
```
<!-- out:048-12 -->
```text
alpha = 0.02: ends at (3.9964, 0.2502), loss 1.2e-32, largest loss on the way 0.040, curvature there 32.068, limit 2/alpha = 100.0
alpha = 0.1: ends at (0.7500, 1.3333), loss 1.2e-32, largest loss on the way 32.888, curvature there 4.680, limit 2/alpha = 20.0
alpha = 0.2: diverged at step 7
start exactly at the saddle (0, 0): gradient (0.0, 0.0)  loss 1.0
```

- `loss` and `grad` are the two-weight loss and its hand-derived gradient. `sharpness` is the largest Hessian eigenvalue at a minimizer, from step 4 of the hand list.
- Each run starts at `w = (4.0, 0.3)`, where the loss is `(1.2 − 1)² = 0.04`, and performs up to 5000 updates. `largest_loss` remembers the highest loss seen during the run. The `if` line stops a run whose weights exceed a million in size.
- Reading the output, α = 0.02: the run settles next to its start, at about (3.996, 0.250), a minimizer with curvature about 32.07. The limit 2/α is 100, so the curved direction contracts in the local linear model there. The printed endpoint is an approximation to a minimizer.
- Reading the output, α = 0.1: the limit is 20, below the curvature at (4, 1/4). This particular run leaves that neighbourhood, consistent with the local instability. The loss first rises well above its starting value 0.04, and the run ends at about (0.75, 1.333), a different minimizer with curvature about 4.68, below 20. Same function, same start, different answer.
- Reading the output, α = 0.2: the run diverges within seven steps.
- The last line: at the saddle (0, 0) the gradient is exactly zero, so gradient descent never leaves, with loss 1. (`c + 0.0` turns the float negative zero that the formula produces into `0.0` for printing.)

**Picture.** Look first at the thick curve: the set w₁w₂ = 1 of minimizers in the region shown, where the loss is zero. The thin curves are level curves of the loss; the horizontal axis is w₁ and the vertical axis is w₂. The black dot is the common start (4, 0.3). The circles (step size 0.02) move a short distance and stop on the thick curve near the start, at a place where the valley is narrow. The squares (step size 0.1) bounce from side to side across the narrow valley with growing swings, are thrown toward the middle of the picture, and settle on the thick curve near (0.75, 1.33), where the valley is wide. The labels give the curvature at each end point and the limit 2/α for each run. For this start and these two step sizes, the larger step ends near a minimizer with smaller curvature. The picture illustrates these trajectories and their local stability factors. It does not exclude exceptional trajectories to a sharper minimizer.

![Level curves of the loss w1 w2 minus 1 squared with the curve of minimizers drawn thick, a common starting point, a short path for step size 0.02 ending in a narrow part of the valley, and a bouncing path for step size 0.1 ending in a wide part](../../figures/048_nonconvex.png)

**Why a researcher cares.** The rule "largest stable step size equals two over the largest curvature" is the bridge from this lesson to practice. [Chapter 18, section 18.2](../../../tutorial/18_optimization_deep_dive.md) states it as "SGD is stable only if ηλ < 2 for every direction, so the steepest direction caps the learning rate and the shallow direction pays for it", and its figure shows the zigzag along the steep direction (back and forth across the valley floor) that the squares and triangles show here. Cohen and co-authors (source 3) report an empirical pattern for full-batch gradient descent on neural networks: the largest Hessian eigenvalue rises during training until it stays slightly above 2 divided by the step size, the same boundary as in the two-weight example.

The paper's learning-rate schedule lives in `code/transformer.py`, function `noam_lr` (line 318): the rate rises linearly for `warmup` steps and then decays like one over the square root of the step number. [Line by line 6, section 6.8](../../../tutorial/00_transformer_line_by_line_6_loss_schedule_training_step.md) reads it line by line, and [Chapter 18, section 18.4](../../../tutorial/18_optimization_deep_dive.md) tests what happens without the warmup. Three cautions keep the connection honest. First, that model is trained with Adam, which rescales the step for each parameter, so the literal threshold 2/λ_max of plain gradient descent does not apply to it; what carries over is that a step size has an upper limit set by curvature, and that the limit changes as training moves through parameter space. Second, Chapter 18 presents its explanation of why warmup helps as an interpretation consistent with its runs, not as a proved mechanism, and this lesson adds no proof. Third, training uses gradients computed on small batches of data, which adds noise that this lesson's exact analysis does not include. The snippet below prints the schedule's values so that you can see its shape; the formula is copied from the docstring of `noam_lr`.

<!-- run:048-13 -->
```python
def noam_lr(step, d_model=512, warmup=4000, factor=1.0):
    """lrate = d_model^-0.5 * min(step^-0.5, step * warmup^-1.5)"""
    step = max(step, 1)
    return factor * d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)


peak = noam_lr(4000)
for step in (1, 100, 1000, 2000, 4000, 8000, 16000, 100000):
    rate = noam_lr(step)
    print(f"step {step:6d}   learning rate {rate:.3e}   fraction of the peak {rate / peak:.3f}")
```
<!-- out:048-13 -->
```text
step      1   learning rate 1.747e-07   fraction of the peak 0.000
step    100   learning rate 1.747e-05   fraction of the peak 0.025
step   1000   learning rate 1.747e-04   fraction of the peak 0.250
step   2000   learning rate 3.494e-04   fraction of the peak 0.500
step   4000   learning rate 6.988e-04   fraction of the peak 1.000
step   8000   learning rate 4.941e-04   fraction of the peak 0.707
step  16000   learning rate 3.494e-04   fraction of the peak 0.500
step 100000   learning rate 1.398e-04   fraction of the peak 0.200
```

- `step ** -0.5` is one divided by the square root of the step number, the decaying branch. `step * warmup ** -1.5` is proportional to the step number, the rising branch. `min` takes the smaller, so the rising branch applies before step 4000 and the decaying branch after.
- The rate at step 1 is about 1.7 × 10⁻⁷, four thousand times smaller than the peak of about 7.0 × 10⁻⁴ at step 4000. At step 16,000 it is half the peak, and at step 100,000 one fifth.
- The schedule starts at one four-thousandth of its peak, raises the rate during warmup, and lowers it afterward. These values alone do not establish stability; that needs the objective's curvature and the optimizer's update rule.

## Mental model

Convexity supplies a global lower model; a Lipschitz gradient supplies a quadratic upper model. A permitted gradient step decreases that upper model enough to certify improvement. Strong convexity adds a positive quadratic lower bound. The assumptions concern the objective and domain, not the popularity of an optimizer. A general neural-network objective has not acquired these guarantees merely because its gradients can be computed.

## Speaking the language

Read `∇f(y)−∇f(x)` as a change in gradients, not the gradient at y−x. Say “one Lipschitz constant on this domain,” “attained minimizer,” “objective gap,” and “sufficient descent bound.” Distinguish overshooting a minimum from diverging, and a small gradient from a proved small global objective gap.

## Translation practice

For f(x)=x²/2, “subtract step size times gradient” becomes x_next=x−αx. Predict the four exact trajectories before running. Each history includes the initial state and four updates.

```python
from fractions import Fraction

for step_size in (Fraction(1, 2), Fraction(3, 2),
                  Fraction(2), Fraction(5, 2)):
    x = Fraction(1)
    history = [x]
    for _ in range(4):
        x = x - step_size * x
        history.append(x)
    print(step_size, [str(value) for value in history])
```

Expected output:

```text
1/2 ['1', '1/2', '1/4', '1/8', '1/16']
3/2 ['1', '-1/2', '1/4', '-1/8', '1/16']
2 ['1', '-1', '1', '-1', '1']
5/2 ['1', '-3/2', '9/4', '-27/8', '81/16']
```

`Fraction` prevents rounding in these recurrences. Assignment replaces the state, while appending records the new value. Explain aloud which factor controls each history. Repair “an oscillating iterate must be diverging”: the second history crosses zero repeatedly while its magnitude shrinks. The recurrence proves the infinite behavior; four stored updates merely illustrate it.

## Exercises

1. Expand the chord value minus the segment value for f(x)=x² and prove convexity.
2. Write the first-order lower bound for x² based at three. Verify it at an arbitrary y by completing a square.
3. Is f(x,y)=x²+2xy+3y² convex on ℝ²? Justify the entire-domain claim using its Hessian form.
4. For f(x)=3x², give a Lipschitz constant for its gradient and the step-size range guaranteeing strict descent away from zero. Which step reaches zero immediately?
5. If L=4 and ‖∇f(x)‖=3, what decrease is guaranteed with α=1/L?
6. For λ=2 and α=3/4 in the scalar quadratic, describe the error and objective-gap factors per step.
7. With L=5, ‖x_0−x*‖=2, and K=100, give the convex objective-gap guarantee. Does that bound alone control parameter distance?
8. With μ=1, L=4, and initial gap eight, bound the gap after three steps of size 1/L.
9. Why does a zero gradient at the origin for −x² fail to establish a minimum? What does gradient descent do when initialized there?
10. Explain why convexity of e^x on ℝ does not establish either an attained minimizer or a globally Lipschitz gradient.

## Worked solutions

1. The difference is `(1−t)x²+ty²−((1−t)x+ty)²=t(1−t)(x−y)²≥0` for 0≤t≤1. This checks every chord, not just a plotted example.
2. The bound is y²≥9+6(y−3)=6y−9. Subtracting its right side gives (y−3)²≥0.
3. Its Hessian is [[2,2],[2,6]]. For a direction h its form is `2(h₁+h₂)²+4h₂²`, positive for nonzero h. The constant Hessian is positive semidefinite everywhere, so the C² characterization proves convexity on ℝ².
4. The gradient is 6x, so L=6 works. Strict descent is guaranteed for 0<α<1/3 away from zero. At α=1/6, x_next=x−x=0.
5. The decrease is at least `‖g‖²/(2L)=9/8`, assuming the step's segment satisfies the stated smoothness/domain conditions.
6. The error factor is 1−αλ=−1/2, so it alternates and halves in magnitude. The objective gap, proportional to the error squared, is multiplied by 1/4.
7. The bound is `5·4/(2·100)=1/10`. This theorem bounds objective error; a parameter-distance guarantee needs additional information such as strong convexity.
8. The bound is `8(1−1/4)³=27/8`. It is an upper bound, not a prediction that equality will hold.
9. The origin is a maximum and the function is not convex. The update subtracts zero and remains there. First-order stationarity alone cannot classify a nonconvex point.
10. e^x is strictly positive but approaches zero toward −∞, so no point attains its infimum. Its gradient change across [x,x+1] is (e−1)e^x, unbounded despite the interval length being one. No finite global L satisfies the gradient inequality.

## Checkpoint

Prove the convex first-order characterization and derive the descent lemma from an integral along a segment. Reconstruct the telescoping argument for O(1/K), then identify the extra inequality that yields the strong-convexity rate. Test a proposed step against exact quadratic stability and name every assumption before claiming convergence for an application.

## Thinking like a researcher

### Questions to ask every time

When a step size, a convergence claim or a diverging run is on the table, ask these in order.

1. Which function is being minimized, over which domain? Is the domain all of ℝⁿ, or can a step leave it?
2. Which hypotheses does the function meet: convex? L-smooth, and on which region? Strongly convex? Does a minimizer exist, and is it unique?
3. What does the curvature measurement bound? For a positive definite quadratic, every direction contracts for 0 < α < 2/λ_max. At a stationary point of a C² loss, the same factors describe the linearized update. For a descent guarantee on a nonlinear move, bound the absolute Hessian eigenvalues over a convex region containing the whole move.
4. Is there a positive lower curvature bound μ throughout the region, as well as an upper bound L? Then κ = L/μ enters the strongly convex rate bound for the stated step size. A smallest eigenvalue that is zero or negative does not supply such a μ.
5. Is the quantity that is reported small the gradient, the objective gap, or the distance to a minimizer? For non-convex functions the first does not imply the others.
6. Is a quoted rate a bound or a measurement? A bound holds for the worst function in a class; a measured run can be far faster.
7. When a run diverges: did the parameters flip sign with growing swings along one direction while the loss rose without bound (consistent with an unstable quadratic direction), or did something else fail (bad data, a numerical overflow)? A short rise of the loss alone does not decide it: on a non-convex loss a run can rise and still settle (snippet 048-12, α = 0.1).
8. Which optimizer is used? The threshold 2/λ_max is exact for plain gradient descent on a quadratic. Momentum and Adam have different stability limits.

### Where this lives in real systems

- [Chapter 18, section 18.2](../../../tutorial/18_optimization_deep_dive.md) runs plain gradient descent (called SGD there), momentum and Adam on `f(x, y) = (1/2)(x² + 100y²)`. Its sentence "one SGD step multiplies the coordinate by (1 − ηλ)" is this lesson's recurrence, with η for α. Its step size 0.019 gives the factors `1 − 0.019·1 = 0.981` and `1 − 0.019·100 = −0.90`, as the chapter states; the threshold for that function is 2/100 = 0.02. The same section gives momentum's stability limit as `ηλ < 2(1 + β)`. Here β (beta) is the momentum coefficient, a number between 0 and 1 (Chapter 18 uses β = 0.9): momentum keeps a running sum of past gradients, `v_t = βv_{t−1} + g_t`, and steps by η times that sum instead of η times the current gradient alone (section 18.3 of the chapter derives it). With β = 0.9 the limit is ηλ < 3.8 instead of 2. This shows that the number 2 belongs to plain gradient descent and changes with the optimizer.
- `code/transformer.py`, function `noam_lr` (line 318) and function `make_optimizer_and_scheduler` (line 324): the paper's learning-rate schedule and the Adam optimizer it drives. [Line by line 6, section 6.8](../../../tutorial/00_transformer_line_by_line_6_loss_schedule_training_step.md) explains the schedule and computes its peak, about 0.0006988 for the paper's settings; section 6.9 of the same file derives Adam.
- [Chapter 18, section 18.4](../../../tutorial/18_optimization_deep_dive.md) trains a small Transformer with and without warmup. Without warmup, at a peak rate of 10⁻², the run settles at loss 2.440 and decodes nothing correctly; with warmup it reaches 0.923. That is an experiment about an upper limit on usable step sizes early in training.
- [Chapter 18, section 18.10](../../../tutorial/18_optimization_deep_dive.md) gives the order of responses when training diverges; the first is to lower the peak learning rate by a factor of 3 and add or lengthen warmup.

### A small investigation

**Question.** On the quadratic `3x² + 2xy + 3y²` (μ = 4, L = 8), which fixed step size reaches a small objective gap in the fewest steps: the step size 1/L = 0.125 of the theorems, or the step size 2/(μ + L) = 1/6 derived from the factors?

**Prediction, written first.** The factors are `1 − 4α` and `1 − 8α`. At α = 1/8 they are 1/2 and 0: the slow direction halves each step. At α = 1/6 they are 1/3 and −1/3: both directions shrink by 3 each step. The gap is a squared quantity, so it shrinks by 4 per step at α = 1/8 and by 9 per step at α = 1/6. To reduce the gap from 12 to below 10⁻¹² needs a factor of about 1.2 × 10¹³: with 4 per step, `ln(1.2 × 10¹³)/ln 4 ≈ 21.7`, so 22 steps; with 9 per step, `ln(1.2 × 10¹³)/ln 9 ≈ 13.7`, so 14 steps. Prediction: 1/6 wins, with 14 steps against 22, and step sizes on either side of 1/6 need more.

**Method.** Start at (2, 0). For each step size in a list from 0.05 to 0.24, run gradient descent and count the steps until the value is below 10⁻¹². Use floating point; stop at 10,000 steps.

**Criterion, decided before running.** The prediction is confirmed if α = 1/6 has the smallest count in the list, the count is 14, and α = 1/8 gives 22. It is refuted if another step size in the list needs fewer steps than 1/6.

<!-- run:048-14 -->
```python
def steps_needed(alpha, tolerance=1e-12, limit=10000):
    x, y = 2.0, 0.0
    for k in range(limit + 1):
        if 3 * x * x + 2 * x * y + 3 * y * y < tolerance:
            return k
        x, y = x - alpha * (6 * x + 2 * y), y - alpha * (2 * x + 6 * y)
    return None


print("alpha     factors (lambda = 4, 8)   larger size   steps to reach 1e-12")
for alpha in (0.05, 0.10, 0.125, 0.15, 1 / 6, 0.18, 0.20, 0.22, 0.24):
    a, b = 1 - 4 * alpha, 1 - 8 * alpha
    print(f"{alpha:6.4f}   {a:8.4f} {b:8.4f}      {max(abs(a), abs(b)):6.4f}       {steps_needed(alpha)}")
```
<!-- out:048-14 -->
```text
alpha     factors (lambda = 4, 8)   larger size   steps to reach 1e-12
0.0500     0.8000   0.6000      0.8000       66
0.1000     0.6000   0.2000      0.6000       29
0.1250     0.5000   0.0000      0.5000       21
0.1500     0.4000  -0.2000      0.4000       16
0.1667     0.3333  -0.3333      0.3333       14
0.1800     0.2800  -0.4400      0.4400       19
0.2000     0.2000  -0.6000      0.6000       30
0.2200     0.1200  -0.7600      0.7600       55
0.2400     0.0400  -0.9200      0.9200       179
```

**Reading the result.** `steps_needed` checks the value before each update and returns the number of updates performed when the value first falls below the tolerance. The column "larger size" is the larger of the two factor sizes: the per-step shrink factor of the slowest direction. The step counts follow that column: the smallest count is at α = 1/6, where both factors have size 1/3, and step sizes on either side need more. Step sizes above 1/6 are slowed by the steep direction, whose factor is negative and growing in size; step sizes below 1/6 are slowed by the shallow direction.

Score the prediction against the criterion honestly. The ranking is confirmed: α = 1/6 has the smallest count. The count at 1/6 is 14, as predicted. The count at 1/8 is 21, not the predicted 22. The prediction assumed a factor 4 at every step. At α = 1/8 the first step removes the steep part of the error completely, which reduces the gap from 12 to 1, a factor of 12; only the later steps give a factor 4. So one step fewer is needed: `1·4^−(k−1) < 10⁻¹²` first holds at k = 21. The criterion as written asked for 22, so that part of the prediction failed, by one step, for a reason the eigen-decomposition explains.

**What would have changed my mind.** A smaller count at any other step size in the list. One thing the experiment does not show: the start (2, 0) has equal parts along the two eigenvectors. A start exactly along the steep eigenvector (1, 1) would reach the minimum in one step at α = 1/8 and would favour it. The claim "1/6 is best" is a worst-case claim over starting points, not a claim about every start. Also, 1/L needs only the largest curvature, while 2/(μ + L) needs both extremes, and for a real loss neither is known exactly; that is one reason the theorems are stated with 1/L.

### Say it in one minute

"A function is convex when its graph lies on or below every chord. For a differentiable function that is the same as lying on or above every tangent, and for a twice continuously differentiable function the same as having a positive semidefinite Hessian at every point. For a convex function, a zero gradient means a global minimum. A gradient is L-Lipschitz when it changes by at most L per unit distance; then the function lies below its tangent plus L over two times distance squared. Put a gradient step into that bound and you get a guaranteed decrease for step sizes between zero and two over L, best at one over L. With convexity the objective gap after K steps is at most L times the starting distance squared over two K. With strong convexity, curvature at least mu everywhere, and step size one over L, the gap is multiplied by at most the quantity one minus mu over L per step. On a positive definite quadratic everything is exact: in each eigen-direction the error is multiplied by one minus step size times eigenvalue, so the run converges from every start exactly when the step size is between zero and two over the largest eigenvalue. Without convexity, the small-gradient guarantee still needs a smoothness bound and a lower bound on the objective. Local curvature can change along a run. The step size affects local stability, but instability at a minimizer does not exclude every trajectory reaching it."

## More practice, fully worked

### Problem 1 (routine, by hand)

For `f(x, y) = x² + xy + y²`: (a) find the Hessian and its eigenvalues; (b) give L, μ, the stable range of step sizes and the fastest fixed step size; (c) run two steps of gradient descent from (2, 0) with α = 1/3 and explain the result with the eigenvectors.

**Solution.**

1. Gradient: `(2x + y, x + 2y)`. Hessian: `[[2, 1], [1, 2]]`.
2. Characteristic equation: `(2 − λ)² − 1 = 0`, so `2 − λ = ±1`: λ = 1 and λ = 3. Eigenvectors: for λ = 3, (1, 1); for λ = 1, (1, −1).
3. L = 3 (largest eigenvalue), μ = 1 (smallest).
4. Stable range: `0 < α < 2/3`. Fastest fixed step: `2/(1 + 3) = 1/2`, with factors `1 − 1/2 = 1/2` and `1 − 3/2 = −1/2`.
5. Step 1 with α = 1/3. Gradient at (2, 0): (4, 2). New point: `(2 − 4/3, 0 − 2/3) = (2/3, −2/3)`.
6. Step 2. Gradient at (2/3, −2/3): `(4/3 − 2/3, 2/3 − 4/3) = (2/3, −2/3)`. New point: `(2/3 − 2/9, −2/3 + 2/9) = (4/9, −4/9)`.
7. Explanation: `(2, 0) = 1·(1, 1) + 1·(1, −1)`. With α = 1/3 the factor along (1, 1) is `1 − 3/3 = 0`, so that part vanished in step 1. The factor along (1, −1) is `1 − 1/3 = 2/3`: the remaining part is (2/3)(1, −1), then (4/9)(1, −1). It agrees.
8. Values: `f(2, 0) = 4`, `f(2/3, −2/3) = 4/9 − 4/9 + 4/9 = 4/9`, `f(4/9, −4/9) = 16/81`. The gap ratio after the first step is `(16/81)/(4/9) = 4/9 = (2/3)²`.

### Problem 2 (by hand: the decrease guarantee)

A function has an L-Lipschitz gradient with L = 10. At the current point the gradient has norm 2. For the step sizes 0.05, 0.1, 0.2 and 0.25, compute the guaranteed decrease `α(1 − Lα/2)‖g‖²` and say what it tells you.

**Solution.** `‖g‖² = 4`.

1. α = 0.05: `0.05·(1 − 0.25)·4 = 0.05·0.75·4 = 0.15`. The function falls by at least 0.15.
2. α = 0.1 (this is 1/L): `0.1·(1 − 0.5)·4 = 0.2`. At least 0.2, the best guarantee; it equals `‖g‖²/(2L) = 4/20`.
3. α = 0.2 (this is 2/L): `0.2·(1 − 1)·4 = 0`. The inequality promises only "no increase".
4. α = 0.25: `0.25·(1 − 1.25)·4 = −0.25`. A negative guaranteed decrease: the inequality allows an increase of up to 0.25. It does not say an increase will happen.

### Problem 3 (find and repair the error)

A student writes: "For `f = 3x² + 2xy + 3y²` the smallest Hessian eigenvalue is 4, so gradient descent converges for every step size below 2/4 = 0.5. I will use α = 0.3."

**Solution.** The error is the choice of eigenvalue. Each eigen-direction i needs `α < 2/λ_i`, and all conditions must hold together, so the largest eigenvalue gives the binding condition: `α < 2/8 = 0.25`. With α = 0.3 the factor along (1, 1) is `1 − 0.3·8 = −1.4`, of size above 1: that part of the error grows by 40 percent per step while flipping sign. Snippet 048-11 runs exactly this: the values rise from 12 at every step. Repaired statement: "The largest Hessian eigenvalue is 8, so gradient descent converges from every start exactly for step sizes below 2/8 = 0.25. The slowest direction has the largest multiplier magnitude |1 − αλ_i|, which can occur at either extreme eigenvalue. For α = 1/5, the factors are 1/5 for eigenvalue 4 and −3/5 for eigenvalue 8, so the steep direction is slower. At α = 1/6 the two magnitudes tie at 1/3."

### Problem 4 (explain aloud)

Explain to a colleague the difference between overshooting and diverging, and how to tell them apart from a loss curve.

**Model answer.** "On a convex quadratic, each step multiplies the error in a given direction by one minus step size times curvature. If that product, step size times curvature, is between one and two, the factor is negative with size below one. Negative means the iterate lands on the other side of the minimum: it overshoots. Size below one means it lands closer than it started. So the iterate zigzags across the valley and still converges, and the loss goes down at every step. If the product is above two, the factor is negative with size above one: in that direction the iterate lands on the other side and further away, every step. That is divergence. In one variable the loss then goes up at every step, by a growing amount. In several variables the other directions may still be shrinking, so the loss can fall for a step before the growing direction takes over: on this lesson's bowl with step size 0.275 the loss goes from 12 to 11.56, then to 16.59, and then up at every step. From a loss curve of plain gradient descent on a convex quadratic: a loss that decreases at every step, even while the parameters oscillate, is overshoot at most; a loss that keeps rising without bound is divergence. The boundary is the step size two over the largest curvature. An oscillating iterate is not evidence of divergence. A rise of the loss is not proof of it either: on a non-convex loss a run can rise for a while and still settle, as the two-weight example with step size 0.1 does. The sign of divergence is a loss that grows without bound."

### Problem 5 (coding)

Write gradient descent for a quadratic `(1/2)xᵀHx` with a random symmetric positive definite H, find by bisection the largest step size for which the error does not grow, and compare with `2/λ_max`.

**Solution.** A random positive definite matrix is built as `AᵀA + I` from a random A: `vᵀ(AᵀA + I)v = ‖Av‖² + ‖v‖² > 0` for v ≠ 0. Bisection keeps an interval [low, high] with "stable at low, unstable at high" and halves it repeatedly.

<!-- run:048-15 -->
```python
import numpy as np

rng = np.random.default_rng(0)
A = rng.standard_normal((5, 5))
H = A.T @ A + np.eye(5)
eigenvalues = np.linalg.eigvalsh(H)
start = rng.standard_normal(5)


def grows(alpha, steps=2000):
    """True when the error after many steps is larger than at the start."""
    e = start.copy()
    for _ in range(steps):
        e = e - alpha * (H @ e)
        if np.linalg.norm(e) > 1e6:
            return True
    return bool(np.linalg.norm(e) > np.linalg.norm(start))


low, high = 0.0, 1.0
for _ in range(40):
    middle = (low + high) / 2
    if grows(middle):
        high = middle
    else:
        low = middle

print("eigenvalues of H:", np.round(eigenvalues, 4))
print("largest stable step size found by bisection:", round(low, 6))
print("2 / largest eigenvalue:                     ", round(2 / eigenvalues[-1], 6))
print("2 / smallest eigenvalue (the wrong rule):   ", round(2 / eigenvalues[0], 6))
```
<!-- out:048-15 -->
```text
eigenvalues of H: [1.112  1.2429 4.3676 7.6151 9.0793]
largest stable step size found by bisection: 0.220301
2 / largest eigenvalue:                      0.220281
2 / smallest eigenvalue (the wrong rule):    1.798507
```

`np.random.default_rng(0)` is a random generator with a fixed seed. `grows(alpha)` runs up to 2000 steps and reports whether the error ended larger than it began; it stops early once the error exceeds a million. The bisection loop halves the interval 40 times. The step size it finds, 0.220301, agrees with `2/λ_max ≈ 0.220281` (rounded to six decimals) to four digits, and is far from `2/λ_min`. The bisection's value is slightly larger because a step size a hair above the threshold makes the error grow so slowly that 2000 steps do not yet show it. The experiment found the threshold without being told any eigenvalue: it is a property of the run, and the theory predicted it.

### Problem 6 (connects to machine learning)

A linear model `w₁·a + w₂·b` is fitted by least squares to three examples with features (a, b) = (1, 0), (1, 1), (1, 2) and targets 1, 3, 5. (a) What is the largest stable step size for gradient descent on `L(w) = (1/2)Σ(w₁a_i + w₂b_i − y_i)²`? (b) The second feature is then measured in different units, so that every b is multiplied by 10. What is the largest stable step size now? (c) What does this say about choosing a learning rate?

**Solution.**

1. Lesson 047, Problem 6, differentiated this sum twice. Put the examples as the rows of `X = [[1, 0], [1, 1], [1, 2]]`, one row (a_i, b_i) per example, and write the residual `r_i = w₁a_i + w₂b_i − y_i`. Then `∂²L/∂w₁² = Σa_i²`, `∂²L/∂w₁∂w₂ = Σa_ib_i`, `∂²L/∂w₂² = Σb_i²`, and these three sums are the entries of XᵀX. So the Hessian is `XᵀX = [[3, 3], [3, 5]]` with eigenvalues `4 ± √10`: about 0.838 and 7.162.
2. Largest stable step size: `2/7.162 ≈ 0.2792`. Condition number: `7.162/0.838 ≈ 8.5`.
3. Rescaled features: rows (1, 0), (1, 10), (1, 20). `Σa² = 3`, `Σab = 0 + 10 + 20 = 30`, `Σb² = 0 + 100 + 400 = 500`. `XᵀX = [[3, 30], [30, 500]]`.
4. Eigenvalues: trace 503, determinant `1500 − 900 = 600`. Roots of `λ² − 503λ + 600 = 0`: `λ = (503 ± √(503² − 2400))/2 = (503 ± √250609)/2`. `√250609 ≈ 500.609`. So λ ≈ 501.80 and λ ≈ 1.196.
5. Largest stable step size: `2/501.80 ≈ 0.003986`, seventy times smaller than before. Condition number: `501.80/1.196 ≈ 420`.
6. The data and the model are the same; only the unit of one input changed. The usable learning rate fell by a factor of 70 and the number of steps needed grew with the condition number. The curvature of a loss depends on the scale of the inputs. That is one reason inputs are normalized, why layer normalization is placed inside networks, and why a learning rate copied from another setup need not work.

<!-- run:048-16 -->
```python
import numpy as np

targets = np.array([1.0, 3.0, 5.0])
for name, X in (("b in the original unit", np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])),
                ("b multiplied by 10", np.array([[1.0, 0.0], [1.0, 10.0], [1.0, 20.0]]))):
    H = X.T @ X
    eigenvalues = np.linalg.eigvalsh(H)
    threshold = 2 / eigenvalues[-1]
    print(f"{name}: eigenvalues {np.round(eigenvalues, 3)}  threshold {threshold:.6f}  condition number {eigenvalues[-1] / eigenvalues[0]:.1f}")
    for alpha in (0.9 * threshold, 1.1 * threshold):
        w = np.zeros(2)
        for _ in range(300):
            w = w - alpha * (X.T @ (X @ w - targets))
        loss = 0.5 * np.sum((X @ w - targets) ** 2)
        print(f"   alpha = {alpha:.6f}: loss after 300 steps = {loss:.3e}")
```
<!-- out:048-16 -->
```text
b in the original unit: eigenvalues [0.838 7.162]  threshold 0.279241  condition number 8.5
   alpha = 0.251317: loss after 300 steps = 2.071e-30
   alpha = 0.307165: loss after 300 steps = 5.629e+48
b multiplied by 10: eigenvalues [  1.196 501.804]  threshold 0.003986  condition number 419.7
   alpha = 0.003587: loss after 300 steps = 4.411e-02
   alpha = 0.004384: loss after 300 steps = 5.459e+48
```

The gradient of the loss is `Xᵀ(Xw − y)`, the line inside the inner loop. Where it comes from: the vector `Xw − y` has entries `w₁a_i + w₂b_i − y_i = r_i`, the residuals, so `L(w) = (1/2)Σr_i² = (1/2)‖Xw − y‖²`. Differentiating one term, `∂/∂w₁ (1/2)r_i² = r_i·a_i` (chain rule), so `∂L/∂w₁ = Σr_ia_i` and likewise `∂L/∂w₂ = Σr_ib_i`. Those two sums are the entries of Xᵀr: row 1 of Xᵀ is (a₁, a₂, a₃) and row 2 is (b₁, b₂, b₃). So the gradient is `Xᵀr = Xᵀ(Xw − y)`. At 1.1 times the threshold the loss after 300 steps is astronomically large in both cases. At 0.9 times the threshold the run is stable in both cases: in the original unit the loss is at rounding level, and in the rescaled problem it is still 0.044, because a condition number of 420 makes the shallow direction slow. The targets 1, 3, 5 are fitted exactly by w = (1, 2) in the original unit, so the minimum loss is 0.

### Problem 7 (hard: how the step count depends on the condition number)

For a quadratic with smallest eigenvalue μ and largest L, write κ = L/μ. (a) Show that with the step size 2/(μ + L) the worst factor has size (κ − 1)/(κ + 1). (b) For κ = 100, how many steps reduce the error by a factor of 10⁶ with this step size, and how many with the step size 1/L? (c) What happens to both counts when κ is multiplied by 10?

**Solution.**

1. With `α = 2/(μ + L)` the factor for μ is `1 − 2μ/(μ + L) = (μ + L − 2μ)/(μ + L) = (L − μ)/(L + μ)`.
2. The factor for L is `1 − 2L/(μ + L) = (μ − L)/(μ + L) = −(L − μ)/(L + μ)`. Same size, opposite sign.
3. Every other eigenvalue λ lies between μ and L, and `1 − αλ` is a decreasing function of λ, so its factor lies between these two. The worst size is `(L − μ)/(L + μ)`.
4. Divide numerator and denominator by μ: `(κ − 1)/(κ + 1)`. This answers (a).
5. κ = 100: the worst factor is 99/101. The error is below 10⁻⁶ of its start after k steps when `(99/101)^k ≤ 10⁻⁶`, that is `k ≥ ln(10⁻⁶)/ln(99/101)`. `ln(10⁻⁶) ≈ −13.8155` and `ln(99/101) ≈ −0.0200007` (six significant digits kept). So `k ≥ 690.75…`: 691 steps.
6. With α = 1/L the factors are `1 − λ/L`, between 0 (for λ = L) and `1 − 1/κ` (for λ = μ). Worst factor 0.99. `k ≥ ln(10⁻⁶)/ln(0.99) ≈ −13.8155/(−0.0100503) ≈ 1374.6`: 1375 steps. About twice as many.
7. For large κ, `ln((κ − 1)/(κ + 1)) ≈ −2/κ` and `ln(1 − 1/κ) ≈ −1/κ`. So the counts are about `(κ/2)·13.8` and `κ·13.8`: both proportional to κ. Multiplying κ by 10 multiplies both step counts by about 10: for κ = 1000, about 6,908 and 13,809 steps.
8. Conclusion: for large κ and a fixed relative error target, the worst-case step counts grow approximately in proportion to κ for the two rules α = 1/L and α = 2/(μ + L). The second rule approximately halves the count relative to the first. Other fixed choices can be much slower: on H = diag(1/κ, 1), choosing α = 1/κ makes the shallow factor 1 − 1/κ², giving a count approximately κ² ln(1/ε) for target fraction ε. Reducing κ (normalizing inputs, changing the parametrization) or changing the method (momentum, adaptive step sizes) gains much more, which is the subject of [Chapter 18, section 18.3](../../../tutorial/18_optimization_deep_dive.md).

Step 7 uses a first-order approximation; here is why it applies. Let `g(u) = ln(1 − u)` for u < 1. Then g(0) = 0 and, by the chain rule, `g′(u) = −1/(1 − u)`, so g′(0) = −1. The definition of the derivative gives `ln(1 − u) = −u + r(u)` with `r(u)/u → 0` as u → 0. This is written `ln(1 − u) = −u + o(u)`: say "minus u plus an error whose ratio to u tends to zero." Thus the approximation has vanishing relative error for positive u tending to zero.

For α = 1/L, substitute u = 1/κ to get `ln(1 − 1/κ) ≈ −1/κ`. For the other rule, first subtract and add in the numerator: `(κ − 1)/(κ + 1) = 1 − 2/(κ + 1)`. Substitute u = 2/(κ + 1) to get `ln((κ − 1)/(κ + 1)) ≈ −2/(κ + 1) ≈ −2/κ` for large κ. Dividing the fixed negative number ln ε by these negative logarithms gives counts approximately `κ ln(1/ε)` and `(κ/2) ln(1/ε)`. The actual integer counts use a ceiling, meaning round up, as in the snippet. These logarithms require κ > 1; if κ = 1, both step rules reach the quadratic's minimizer in one update.

<!-- run:048-17 -->
```python
import math

for kappa in (100, 1000):
    best = (kappa - 1) / (kappa + 1)
    plain = 1 - 1 / kappa
    print(f"kappa = {kappa}: factor with 2/(mu+L) = {best:.6f}, steps {math.ceil(math.log(1e-6) / math.log(best))};"
          f"  factor with 1/L = {plain:.6f}, steps {math.ceil(math.log(1e-6) / math.log(plain))}")
```
<!-- out:048-17 -->
```text
kappa = 100: factor with 2/(mu+L) = 0.980198, steps 691;  factor with 1/L = 0.990000, steps 1375
kappa = 1000: factor with 2/(mu+L) = 0.998002, steps 6908;  factor with 1/L = 0.999000, steps 13809
```

### Problem 8 (by hand: a shifted corner and all its supports)

For `q(x) = |2x−4|`, find the subdifferential at x = 2. Prove that g = 1 is valid and refute g = 3. Does zero certify a global minimum there? Work on paper before reading the solution. Say the formula as "the absolute value of the quantity two x minus four," not "twice the absolute value of x, minus four."

**Solution.** Start with the base point and a target displacement.

1. At x = 2, the expression inside the absolute value is `2·2−4 = 0`. (Substitution.)
2. Thus q(2) = 0. (Absolute value.)
3. Name the target t and set d = t−2. Then t = 2+d. (Add 2 to both sides.)
4. Substitute: `2t−4 = 2(2+d)−4`. (Substitution.)
5. Distribute: `2t−4 = 4+2d−4`. (Distributive law.)
6. Cancel: `2t−4 = 2d`. (Additive inverses.)
7. Take absolute values: q(t) = 2|d|. (Absolute value of a product, with 2 positive.)
8. The support condition becomes `2|d| ≥ gd` for every real d. (Definition of a subgradient.)
9. For d > 0, divide `2d ≥ gd` by positive d to get g ≤ 2. (Order preserved.)
10. For d < 0, divide `−2d ≥ gd` by negative d to get g ≥ −2. (Order reversed.)
11. At d = 0 the comparison is equality. Thus `∂q(2) = [−2,2]`. Conversely these bounds make both sign cases hold, proving that every listed slope works.

For g = 1, the gap on d ≥ 0 is `2d−d = d ≥ 0`. On d < 0 it is `−2d−d = −3d > 0`. The support therefore holds everywhere. At target t = 3, d = 1: the graph is `|2·3−4| = |2| = 2`, and for g = 1 the line is `q(2) + 1·(3−2) = 0 + 1 = 1`. Thus `2 ≥ 1` holds. For g = 3, take the same t = 3, so d = 1. The graph is 2, the line is 3, and `2 ≥ 3` fails. Snippet 048-26 checks both target calculations exactly.

Zero belongs to [−2,2], so x = 2 is a global minimizer by the two-line criterion. Check by another route: absolute values are nonnegative, and q(2) = 0 attains that lower bound. For a separate slope check, q(x) = 4−2x on the left of 2 and q(x) = 2x−4 on the right. The two slopes are −2 and 2, the endpoints of the interval we derived without differentiating at the corner.

### Problem 9 (code: choose a hinge subgradient and reject a wrong sign)

Fix label y = −1 and start score s = −1, the hinge corner. Use step size α = 1/2. Predict the next scores and losses for subgradient choices 0, 1/2, and 1. Then test whether g = −1 is a valid subgradient. Make the rejection use a target whose support inequality fails, rather than a check that only compares g with a memorized interval.

**Solution.** Here ℓ(s) = max(0, 1+s), so the corner has the already proved subdifferential [0,1]. Its minimum value is zero.

1. For g = 0, the product αg is 0. (Multiplication.)
2. Subtract it from −1: the next score is −1. (Update rule.)
3. Add 1 to that score: the affine branch is 0. (Addition.)
4. Take the maximum with zero: the loss is 0. (Maximum.)
5. For g = 1/2, the product αg is 1/4. (Multiplication.)
6. Subtract it from −1: the next score is −5/4. (Update rule.)
7. Add 1: the affine branch is −1/4. (Addition.)
8. Take the maximum with zero: the loss is 0. (Maximum.)
9. For g = 1, the product αg is 1/2. (Multiplication.)
10. Subtract it from −1: the next score is −3/2. (Update rule.)
11. Add 1: the affine branch is −1/2. (Addition.)
12. Take the maximum with zero: the loss is 0. (Maximum.)

For the candidate g = −1, use target t = −2.

1. Subtract the base score: `t−s = −2−(−1) = −1`. (Displacement.)
2. Multiply by g: `g(t−s) = (−1)(−1) = 1`. (Multiplication.)
3. Add the base loss zero: the line height is 1. (Addition.)
4. At the target, the affine branch is `1+(−2) = −1`. (Addition.)
5. Take the maximum with zero: the graph height is 0. (Maximum.)
6. Compare: `0 ≥ 1` is false, so this slope is invalid. (Support definition.)

Check the three successful steps by another route: every resulting score is at most −1. Hence 1+s ≤ 0 at each one, so the loss must be zero without evaluating three separate maxima. The invalid slope points outside the allowable set. Run the following [run here] check, which also checks Problem 8's two target calculations.

<!-- run:048-26 -->
```python
from fractions import Fraction

def loss(s):
    return max(0, 1 + s)

start = Fraction(-1)
alpha = Fraction(1, 2)
for g in (Fraction(0), Fraction(1, 2), Fraction(1)):
    new = start - alpha * g
    print(f"g={g}: new score={new}, new loss={loss(new)}")
wrong = Fraction(-1)
target = Fraction(-2)
wrong_line = loss(start) + wrong * (target - start)
print("wrong g=-1 at target -2: graph =", loss(target), "line =", wrong_line,
      "holds:", loss(target) >= wrong_line)

# Check the preceding by-hand problem with exact arithmetic.
def shifted(x):
    return abs(2 * x - 4)

for g in (Fraction(1), Fraction(3)):
    target = Fraction(3)
    line = shifted(2) + g * (target - 2)
    print(f"shifted abs, g={g}, target=3: graph={shifted(target)}, line={line}, holds={shifted(target) >= line}")
```
<!-- out:048-26 -->
```text
g=0: new score=-1, new loss=0
g=1/2: new score=-5/4, new loss=0
g=1: new score=-3/2, new loss=0
wrong g=-1 at target -2: graph = 0 line = 1 holds: False
shifted abs, g=1, target=3: graph=2, line=1, holds=True
shifted abs, g=3, target=3: graph=2, line=3, holds=False
```

`loss` fixes the label in its formula. `start` and `alpha` are exact fractions. Each pass sets a chosen g, subtracts αg from the start, and evaluates the new loss. The wrong-slope block builds the supporting line from the definition; `holds: False` is the desired rejection. The final loop compares graph and candidate line for the shifted absolute value. The output checks these arithmetic examples; the sign-case proofs give the statements for every target.


## Notebook

The companion notebook is [pq048_convexity_smoothness_and_gradient_descent.ipynb](../../../notebooks/prereq_steps/pq048_convexity_smoothness_and_gradient_descent.ipynb). It follows this lesson in order. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the chord's endpoints and weight, the base point of a tangent bound, the step size of a single step, the three step sizes of the trajectory picture, the starting point, and the step sizes on the non-convex loss. The notebook draws this lesson's figures live from your numbers, adds a plot of the loss against the step number for any list of step sizes you type in, and ends with six "Try it" exercises with worked answers that run. Step 2a adds the subgradient workbench in the same order as the new part, with editable supporting slopes and step schedules. Its library-convention cell is a plain-Python norm comparison; run lesson snippets 048-24–25 for the actual PyTorch checks. Its source of truth is the paired file `notebooks/prereq_steps/pq048_convexity_smoothness_and_gradient_descent.py`.

## Sources

Sources 1–11 record checks made on 2026-12-08. Source 2's additional check and source 12 are dated 2026-12-09 below. These dates describe which pages were opened, not a claim that every source was reopened together.

**Primary sources**

1. Stephen Boyd and Lieven Vandenberghe, *Convex Optimization*, Cambridge University Press, book page <https://web.stanford.edu/~boyd/cvxbook/>, accessed 2026-12-08. The page confirms the title, authors and publisher and that the PDF is offered there free of charge. It is the standard reference for the definitions of convex sets and functions and the first- and second-order conditions used in the first three content sections. Only the book's web page was opened, not the PDF; the lesson's proofs are the course's own and do not rest on it.
2. Guillaume Garrigos and Robert M. Gower, "Handbook of Convergence Theorems for (Stochastic) Gradient Methods", arXiv:2301.11235, submitted 26 January 2023, <https://arxiv.org/abs/2301.11235> (PDF <https://arxiv.org/pdf/2301.11235>), accessed 2026-12-08. Definition 2.24 defines L-smooth as a differentiable function whose gradient is L-Lipschitz; Lemma 2.25 is the upper bound `f(y) ≤ f(x) + ⟨∇f(x), y − x⟩ + (L/2)‖y − x‖²`; Lemma 2.28 is the one-step decrease `f(x − γ∇f(x)) − f(x) ≤ −γ(1 − γL/2)‖∇f(x)‖²`; Theorem 3.4 gives, for convex L-smooth f and step size 0 < γ ≤ 1/L, `f(x_t) − inf f ≤ ‖x_0 − x*‖²/(2γt)`; Theorem 3.6 gives, for μ-strongly convex L-smooth f, `‖x_t − x*‖² ≤ (1 − γμ)^t‖x_0 − x*‖²`, and Remark 3.7 names the rate 1 − μ/L at γ = 1/L. Used in the sections on the descent lemma, the step-size bound, the O(1/K) bound and the geometric bound. The handbook's strongly convex theorem bounds the squared distance, while this lesson's original text bounds the objective gap; both are stated above as they appear.
3. Jeremy M. Cohen, Simran Kaur, Yuanzhi Li, J. Zico Kolter and Ameet Talwalkar, "Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability", arXiv:2103.00065, submitted 26 February 2021, <https://arxiv.org/abs/2103.00065>, accessed 2026-12-08. The abstract reports that for full-batch gradient descent on neural network training objectives "the maximum eigenvalue of the training loss Hessian hovers just above the numerical value" of 2 divided by the step size, and that the training loss is non-monotonic over short timescales while decreasing over long ones. Used in "Why a researcher cares" of the Lipschitz section and of the quadratic section. Only the abstract was read.
4. Gabriel Goh, "Why Momentum Really Works", Distill, 4 April 2017, <https://distill.pub/2017/momentum/>, accessed 2026-12-08. For gradient descent on a convex quadratic the article changes to the eigenvector basis, states "In order to converge, each |1-αλ_i| must be strictly less than 1", and gives the optimal step size 2/(λ_1 + λ_n). Used to confirm the threshold and the fastest fixed step derived in "Step by step: exact quadratic trajectories", Idea 3; the derivations in the lesson are written out independently.
5. Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser and Illia Polosukhin, "Attention Is All You Need", arXiv:1706.03762, submitted 12 June 2017, <https://arxiv.org/abs/1706.03762>, accessed 2026-12-08. The source of the learning-rate schedule implemented by `noam_lr`. The abstract page was opened to confirm title, authors and date; the formula in snippet 048-13 is copied from this repository's `code/transformer.py` (lines 318 to 321), whose docstring states it, and from the quotation of the paper's section 5.3 in Line by line 6, section 6.8.
6. NumPy Developers, "`numpy.linalg.eigh`" and "`numpy.linalg.eigvalsh`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigh.html> and <https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigvalsh.html>, accessed 2026-12-08. Both return "the eigenvalues in ascending order". Used in snippets 048-03, 048-10, 048-15 and 048-16.
7. Python Software Foundation, "`fractions` — Rational numbers", Python 3.13 documentation, <https://docs.python.org/3.13/library/fractions.html>, accessed 2026-12-08. Exact rational arithmetic. Used in snippets 048-01, 048-02, 048-05 and 048-09. Also "`random` — Generate pseudo-random numbers", <https://docs.python.org/3.13/library/random.html>, accessed 2026-12-08, for `random.seed` and `random.uniform` in snippet 048-04.

8. Stephen Boyd, John Duchi, Mert Pilanci, and Lieven Vandenberghe, *Subgradients*, EE364b notes, 13 April 2022, <https://web.stanford.edu/class/ee364b/lectures/subgradients_notes.pdf>, accessed 2026-12-08. Opened and read §§1, 2.2–2.3 and 3.4. The relied-on statements are the global support definition, the set `[−1,1]` for absolute value at zero, the gradient being the sole subgradient at a differentiable convex point, zero membership being equivalent to minimization, and the maximum rule: “the convex hull of the union of subdifferentials of the ‘active’ functions”. Used in the added subgradient part, Ideas 1–4, and Problems 8–9. Its own two-line proof also notes that the global support definition makes the zero-membership equivalence valid beyond convex functions; Idea 7 preserves this distinction.
9. Stephen Boyd, with help from Jaehyun Park, *Subgradient Methods*, EE364b notes, May 2014, <https://web.stanford.edu/class/ee364b/lectures/subgrad_method_notes.pdf>, accessed 2026-12-08. Opened and read §§1–2.2. The notes give the negative-subgradient update and state that “the function value can (and often does) increase”. They list a constant step and the diminishing schedule `a/(b+k)`, with a > 0 and b ≥ 0. Used in Idea 5. The proof of convergence here is the elementary argument for |x| and the stated selection; it does not invoke a general convergence theorem from these notes.
10. PyTorch Contributors, *Autograd mechanics*, PyTorch 2.15 documentation, <https://docs.pytorch.org/docs/2.15/notes/autograd.html#gradients-for-non-differentiable-functions>, accessed 2026-12-08. Opened the section “Gradients for non-differentiable functions”. Rule 2 is quoted in Idea 6; the words relied on specify a minimum-norm subgradient for a locally convex elementary operation, after rule 1 uses an existing derivative. The page also explains backward accumulation into `.grad`. Used in snippets 048-24–25; local CPU results are observations, not a theorem about network optimality. Source 7's Python 3.13 `fractions` page was reopened on this date for snippets 048-18–23 and 048-26; it states that the module supports rational-number arithmetic and that the two-integer constructor has value numerator/denominator.

11. PyTorch Contributors, *Tensor Attributes*, PyTorch 2.15 documentation, <https://docs.pytorch.org/docs/2.15/tensor_attributes.html>, accessed 2026-12-08. The dtype table identifies `torch.float64` as 64-bit floating point. Used in the tensor introduction before snippet 048-24; scalar and one-element-vector shapes were also checked in the installed library.

Source 2 was reopened on 2026-12-09 for Lemma 2.6: "A differentiable function is L-Lipschitz if and only if its differential is uniformly bounded by L." Applied to the gradient, this is the Hessian-to-Lipschitz implication proved above. Its proof bounds the derivative over the segment. Lemma 2.26 states the reverse implication for Hessian eigenvalues.

12. NumPy Developers, [`numpy.allclose`](https://numpy.org/doc/stable/reference/generated/numpy.allclose.html), NumPy v2.5 Manual, accessed 2026-12-09. The page says "Returns True if two arrays are element-wise equal within a tolerance." Its Notes give the coordinate test `absolute(a − b) ≤ atol + rtol * absolute(b)`. Used for the signed comparison in snippet 048-10, with rtol = 0 and atol = 10⁻¹².

**Secondary sources to expand with**

- Boyd and Vandenberghe, *Convex Optimization* (source 1), chapters 2, 3 and 9: the full theory of convex sets and functions and a chapter on unconstrained minimization with gradient descent and its convergence for strongly convex functions.
- Garrigos and Gower (source 2): short proofs of every convergence result in this lesson and of their stochastic versions, with the hypotheses stated one by one.
- Gabriel Goh, "Why Momentum Really Works" (source 4): interactive pictures of gradient descent and momentum on a quadratic in eigenvector coordinates; the natural next reading after the quadratic section.
- Cohen and co-authors (source 3): what the threshold 2 over the largest curvature looks like in real network training.

**Unverified**

- The statement that Boyd and Vandenberghe's chapters 2, 3 and 9 cover the topics listed is from the book's table of contents as generally known; the PDF itself was not opened on 2026-12-08.
- No numbered claim in the added text rests on an unopened source.

[Previous lesson](047_hessians_extrema_and_the_spectral_theorem.md) · [Next lesson](049_constraints_and_lagrange_multipliers.md) · [Course map](../../COURSE_MAP.md)
